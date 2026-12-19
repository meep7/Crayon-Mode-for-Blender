"""Core of Crayon Mode: mesh mirror cache, tool registry (text blocks AND .py files on disk), and the local web server."""
import json
import os
import queue
import secrets
import threading
import time
import traceback
import zlib
import inspect
from collections import deque
import webbrowser
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

import bpy
import numpy as np

from http.server import ThreadingHTTPServer

VERSION = "crayon_v3_24"                    # major_minor; tests/fixes_test.py checks it matches bl_info and the manifest
HOST = "127.0.0.1"
PORT = 8765
BODY_NAME = "Deosin_Body"
RIG_NAME = "Deosin_Rig"
PREFIX = "dz_"                  # the body-part slider shape keys
GS_PREFIX = "gs_"               # the group-scale shape keys (gs_<group>__<u|x|y|z>)
CM_PREFIX = "cm_"               # body-composition shape keys (cm_<group>, cm_bones)
TX_PREFIX = "tx_"               # surface-texture shape keys (tx_<layer>)
OWN_PREFIXES = (PREFIX, GS_PREFIX, CM_PREFIX, TX_PREFIX)
NS_KEY = "crayon_mode_instance"
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
OPS = {}                        # command name -> function(msg) run on Blender's main thread
SLIDER_LABELS = {}
EXTRA_TOOL_DIRS = []            # set by the add-on preferences
# ------------------------------------------------------------------ helpers
def ss(a, b, x):
    """smoothstep from a to b (a may be bigger than b)"""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gauss(x, w):
    return np.exp(-(x / w) ** 2)


TARGET = {"name": None}         # the mesh the page works on (set from the page; default Deosin_Body, else the active mesh)
LOG = deque(maxlen=500)         # the page's Terminal: (id, clock time, kind, text); kinds: info, ok, error, slow, file
LOG_N = [0]
LOG_LOCK = threading.Lock()     # log() runs on Blender's thread, /api/log reads on a server thread
MAX_BODY = 1 << 20              # bytes: the largest command the server accepts (commands are small JSON)
SLOW = 0.3                      # seconds: a step on Blender's main thread longer than this is reported as slow


def log(text, kind="info"):
    """a line in the page's Terminal (and Blender's console)"""
    with LOG_LOCK:
        LOG_N[0] += 1
        LOG.append((LOG_N[0], time.strftime("%H:%M:%S"), kind, str(text)))
    print("Crayon Mode [%s] %s" % (kind, text))


def _where(ex):
    """file:line of the add-on code that raised, for the Terminal"""
    tb = traceback.extract_tb(ex.__traceback__)
    own = [f for f in tb if "crayon" in f.filename.lower() or os.path.dirname(f.filename) == os.path.dirname(os.path.abspath(__file__))]
    f = (own or tb or [None])[-1]
    return "" if f is None else " (%s:%d)" % (os.path.basename(f.filename), f.lineno)


PROGRESS = {"on": False, "name": "", "label": "", "frac": None, "text": "", "t0": 0.0, "cancel": False}
# Long commands run in slices so Blender (and the page) stay responsive: a command may return a generator that yields
# (fraction 0..1 or None, text) between slices; its return value is the result. Commands in SLOW_OPS that cannot be sliced get one
# "working" step first, so the page shows a moving bar before Blender goes quiet.
SLOW_OPS = {"sym_check": "Checking symmetry", "sym_snap": "Snapping the sides", "sym_rebuild": "Rebuilding one side",
            "sym_mirror_weights": "Mirroring weights", "dm_add": "Updating the detail map", "dm_delete": "Updating the detail map",
            "dm_clear": "Updating the detail map", "dm_show": "Updating the detail map", "sr_apply": "Applying",
            "wt_normalize": "Normalizing weights", "wt_smooth": "Smoothing weights", "cm_build": "Building body composition",
            "dm_suggest": "Finding detail suggestions"}


def ui_ctx():
    """a window / 3D view context for operators run from Crayon's timer (in Blender's window a timer has no window of its own;
    some operators need one). Empty when Blender runs without a window (tests): the operators then use the plain context."""
    try:
        wm = bpy.context.window_manager
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    region = next((r for r in area.regions if r.type == "WINDOW"), None)
                    out = {"window": win, "screen": win.screen, "area": area}
                    if region is not None:
                        out["region"] = region
                    return out
            return {"window": win, "screen": win.screen}
    except Exception:
        pass
    return {}


def run_sync(r):
    """run a command's result to the end (a generator is stepped through): for scripts and tests"""
    if not inspect.isgenerator(r):
        return r
    try:
        while True:
            next(r)
    except StopIteration as stop:
        return stop.value


def _slow(fn, arg, label):
    yield None, label + "..."
    return fn(arg)


LONG_LABELS = {"sr_analyse": "Shape Reduce: analysing", "sr_pick": "Shape Reduce: preview"}
LOADED = {"on": False}          # no mesh is read until the page's Load button (a big mesh can't freeze Blender just by opening a file)
EVENTS = {"n": 0}               # goes up when Blender reports a change to the loaded mesh, its rig or its shape keys (or a command ran)
BIG = 300000                    # vertices: above this, Load warns that the mirror will be slow


def body():
    """the loaded mesh, or None. Never another mesh: if the loaded one was deleted, commands stop with "target lost"
    instead of running on the Deosin or whatever is active. A rename is followed (the same object under a new name)."""
    if not LOADED["on"] or not TARGET["name"]:
        return None
    ob = bpy.data.objects.get(TARGET["name"])
    if ob is None and TARGET.get("uid"):
        # session_uid is never reused within a session (memory addresses are: a new object can land on a deleted one's)
        ob = next((o for o in bpy.data.objects if o.session_uid == TARGET["uid"] and o.type == "MESH"), None)
        if ob is not None:
            TARGET["name"] = ob.name                      # renamed in Blender: follow it
    if ob is None or ob.type != "MESH":
        TARGET["lost"] = True
        return None
    TARGET["lost"] = False
    TARGET["uid"] = ob.session_uid
    return ob


def rig():
    ob = body()
    r = ob.parent if (ob is not None and ob.parent is not None and ob.parent.type == "ARMATURE") else None
    if r is None:
        for m in (ob.modifiers if ob is not None else []):
            if m.type == "ARMATURE" and m.object is not None:
                r = m.object
                break
    if r is None and ob is not None and ob.name == BODY_NAME:          # the Deosin builder's rig, only for the Deosin itself
        d = bpy.data.objects.get(RIG_NAME)
        r = d if (d is not None and d.type == "ARMATURE") else None
    return r


def set_mode(ob, mode):
    """switch `ob` to an interaction mode ("OBJECT", "EDIT", "WEIGHT_PAINT", ...) safely from Crayon's timer: the operator
    gets a window context (ui_ctx) and `ob` as the active object, so it works with no window of its own and never acts
    on whichever object happened to be active. Back to Object mode, the previously active object is restored; into
    Edit or Weight Paint, `ob` stays active (that is the mesh you work on next). Every module switches modes through this."""
    if ob.mode == mode:
        return
    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = ob                             # mode_set acts on the view layer's active object, override or not
    try:
        with bpy.context.temp_override(**ui_ctx(), object=ob, active_object=ob, selected_objects=[ob]):
            bpy.ops.object.mode_set(mode=mode)
    finally:
        if mode == "OBJECT" and prev is not None and prev is not ob and prev.name in vl.objects:
            vl.objects.active = prev                   # back in Object mode: leave Blender's selection as it was


def need_body():
    """the mesh the page works on, or a plain error when there is none"""
    ob = body()
    if ob is None:
        if LOADED["on"] and TARGET.get("lost"):
            raise RuntimeError("The loaded mesh %s is gone (deleted, or undone past its creation). Nothing was changed: "
                               "select a mesh in Blender and press Load." % TARGET["name"])
        raise RuntimeError("Pick a mesh first: select a mesh object in Blender, or choose one under Target mesh")
    return ob


def need_rig():
    r = rig()
    if r is None:
        raise RuntimeError("%s has no armature: parent it to a rig or give it an Armature modifier" % need_body().name)
    return r


def group(name):
    """vertex-group weights of the body as a numpy array (zeros when the group does not exist)"""
    ob = need_body()
    return group_weights(ob, name)


IDLE_AFTER = 10.0                # seconds without a page asking for the state before the pump idles
IDLE_WAKE = 0.25                 # how often an idle pump still wakes: a command queued while idle waits at most this long

_WT = {"key": None, "W": None, "M": None, "dirty": True, "ver": 0}


def weights_changed(_ob=None):
    """call after changing vertex weights from Python; Blender's own edits are seen by the depsgraph handler"""
    _WT["dirty"] = True


def _read_weights(ob):
    """(vertices x vertex groups) weights, read from Blender. There is no bulk read for vertex-group weights in
    Blender's Python API, so this walks each vertex once, collects flat arrays, and fills the matrix in one step."""
    me = ob.data
    rows, cols, vals = [], [], []
    ra, ca, va = rows.append, cols.append, vals.append
    for v in me.vertices:
        i = v.index
        for ge in v.groups:
            ra(i)
            ca(ge.group)
            va(ge.weight)
    W = np.zeros((len(me.vertices), max(len(ob.vertex_groups), 1)))
    M = np.zeros(W.shape, dtype=bool)                       # in the group at all (a weight of 0 still counts)
    if rows:
        c = np.asarray(cols, dtype=np.int64)
        ok = c < W.shape[1]                                 # a stale group index (group just removed) is ignored
        r = np.asarray(rows, dtype=np.int64)[ok]
        W[r, c[ok]] = np.asarray(vals, dtype=float)[ok]
        M[r, c[ok]] = True
    return W, M


def weight_table(ob):
    """(vertices x vertex groups) array of all weights, read once and kept until the weights change: Blender's own
    weight edits are seen by the depsgraph handler, Crayon's own by weights_changed(), and adding, removing or
    renaming a group changes the key. Callers must not change the array in place (it is shared)."""
    me = ob.data
    key = (ob.name, me.name, len(me.vertices), len(ob.vertex_groups), tuple(g.name for g in ob.vertex_groups))
    if _WT["dirty"] or _WT["key"] != key or _WT["W"] is None:
        W, M = _read_weights(ob)
        old = _WT["W"]
        if old is None or old.shape != W.shape or not np.array_equal(old, W):
            _WT["ver"] += 1
        _WT.update(key=key, W=W, M=M, dirty=False, t=time.time())
    return _WT["W"]


def group_weights(ob, name, default=0.0):
    """one vertex group's weights as a new array (default where a vertex is not in the group, or the group is
    missing). Every module reads single groups through this, so they share the cached table."""
    g = ob.vertex_groups.get(name)
    if g is None:
        return np.full(len(ob.data.vertices), float(default))
    W = weight_table(ob)
    col = W[:, g.index].copy()
    if default != 0.0:
        col[~_WT["M"][:, g.index]] = float(default)
    return col


def weights_version(ob):
    """a number that changes when any weight of the mesh changes (reads the weights again only after a change)"""
    weight_table(ob)
    return _WT["ver"]


def on_depsgraph(scene, depsgraph=None):
    """Blender tags the mesh data when you paint weights or edit the mesh; posing only tags the object.
    Only changes to the loaded mesh, its rig, its shape keys or their data count (and none while Crayon itself is reading the mesh)."""
    if not LOADED["on"] or CACHE.busy:
        return
    ob = body()
    if ob is None:
        return
    r = rig()
    names = {ob.name, ob.data.name}
    if ob.data.shape_keys is not None:
        names.add(ob.data.shape_keys.name)
    if r is not None:
        names.update((r.name, r.data.name))
    try:
        dg = depsgraph or bpy.context.evaluated_depsgraph_get()
        mesh_hit = False
        for u in dg.updates:
            if getattr(u.id, "name", None) in names or getattr(getattr(u.id, "original", None), "name", None) in names:
                EVENTS["n"] += 1
                mesh_hit |= isinstance(u.id, bpy.types.Mesh)
        # A weight edit and a shape key value change (a body slider) both tag the mesh, and with shape keys present Blender
        # tags the Key on any edit. So compare the key values with the last ones seen: if they moved, this was a slider and
        # the weights are untouched; if they didn't, it may be a weight edit, so re-read.
        if mesh_hit:
            keys = ob.data.shape_keys
            kv = tuple(round(kb.value, 6) for kb in keys.key_blocks) if keys is not None else None
            if kv is None or kv == _WT.get("kv"):
                _WT["dirty"] = True
            _WT["kv"] = kv
    except Exception:
        EVENTS["n"] += 1
        _WT["dirty"] = True


def _suggest():
    """the mesh Load would take now (shown on the page's Load button)"""
    try:
        act = bpy.context.view_layer.objects.active
        if act is not None and act.type == "MESH":
            return act.name
        return BODY_NAME if bpy.data.objects.get(BODY_NAME) else ""
    except Exception:
        return ""


def load(name=None):
    """start working on a mesh: the one named, else Deosin_Body, else the active mesh"""
    ob = bpy.data.objects.get(name) if name else None
    if ob is None and not name:
        ob = bpy.data.objects.get(BODY_NAME)
        act = bpy.context.view_layer.objects.active
        if act is not None and act.type == "MESH":
            ob = act                                    # the mesh you selected wins over the Deosin
    if ob is None or ob.type != "MESH":
        raise RuntimeError("select a mesh object in Blender, then press Load")
    TARGET.update(name=ob.name, uid=ob.session_uid, lost=False)
    LOADED["on"] = True
    CACHE.forget()
    CACHE.pending_read = "show"                         # the next pump shows a loading bar, the one after reads the mesh
    _WT["dirty"] = True
    n = len(ob.data.vertices)
    mods = [m.type.title().replace("_", " ") for m in ob.modifiers if m.show_viewport]
    msg = "loaded %s (%s vertices%s)" % (ob.name, format(n, ","), (", modifiers: " + ", ".join(mods)) if mods else "")
    if n > BIG:
        msg += ". It is big: the mirror will be slow, and Shape Reduce on the whole mesh takes a while"
        if any(m.type in ("SUBSURF", "MULTIRES") for m in ob.modifiers if m.show_viewport):
            msg += ". Turning off its Subdivision / Multires in the viewport makes the mirror much faster"
    log(msg, "file")
    return msg


UNLOAD_HOOKS = []                # each tool's "let go of anything pending" (previews put back, state cleared), run by unload()


def unload():
    if PROGRESS["on"]:
        PROGRESS["cancel"] = True                       # a long job stops at its next slice
    for hook in list(UNLOAD_HOOKS):
        try:
            hook()
        except Exception as ex:                          # (after File > Open the old objects may already be gone)
            print("Crayon Mode: unload hook %s: %s" % (getattr(hook, "__module__", "?"), ex))
    LOADED["on"] = False
    TARGET["name"] = None
    CACHE.forget()
    CACHE.pending_read = None                           # a queued first read of the mesh that was let go
    CACHE.status = "no mesh loaded"
    log("unloaded: no mesh is read until you press Load", "file")
    return "unloaded: no mesh is read until you press Load"


def op_load(p):
    return load(p.get("name"))


def op_unload(_p=None):
    return unload()


# ------------------------------------------------------------------ mesh data (read on Blender's main thread only)
class MeshCache:
    """What the browser needs: mixed positions, normals, triangles, bones, slider values, and a signature to see changes."""

    def __init__(self):
        self.topo_key = None
        self.tris = None
        self.edges = None
        self.sig = None
        self.version = 0
        self.mesh_bytes = np.array([0, 0], dtype=np.uint32).tobytes()     # an empty mesh (0 points, 0 triangles) until Load
        self.light_bytes = self.mesh_bytes
        self.payload = (0, self.mesh_bytes, self.light_bytes)
        self.bones = []
        self.bbox = [0, 0, 0, 1, 1, 1]
        self.sliders = []
        self.groups = []
        self.pivots = {}
        self.status = "no mesh loaded"
        self.busy = False           # True while update() reads the mesh (its own depsgraph updates are not changes)
        self.seen = -1              # EVENTS["n"] at the last full read
        self.read_time = 0.0

    def basis_arrays(self, ob):
        me = ob.data
        n = len(me.vertices)
        keys = me.shape_keys
        if keys is None or len(keys.key_blocks) == 0:
            co = np.empty(n * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            return co.reshape(n, 3), co.reshape(n, 3).copy(), []
        kbs = keys.key_blocks
        base = np.empty(n * 3, dtype=np.float32)
        kbs[0].data.foreach_get("co", base)
        base = base.reshape(n, 3)
        mix = base.astype(np.float64).copy()
        info = []
        for kb in kbs[1:]:
            if kb.name.startswith(OWN_PREFIXES):
                info.append(kb)
            if kb.mute or abs(kb.value) < 1e-9:
                continue
            a = np.empty(n * 3, dtype=np.float32)
            kb.data.foreach_get("co", a)
            rel = kb.relative_key
            if rel is not None and rel.name != kbs[0].name:
                r = np.empty(n * 3, dtype=np.float32)
                rel.data.foreach_get("co", r)
                r = r.reshape(n, 3)
            else:
                r = base
            mix += kb.value * (a.reshape(n, 3) - r)
        return base, mix, info

    def forget(self):
        """drop what was read (another mesh, or none): the page clears its mirror"""
        self.sig = None
        self.topo_key = None
        self.seen = -1
        self.version += 1
        self.topo_version = getattr(self, "topo_version", 0) + 1
        empty = np.array([0, 0], dtype=np.uint32).tobytes()
        self.mesh_bytes = self.light_bytes = empty
        self.payload = (self.topo_version, empty, empty)
        self.bones, self.sliders, self.groups, self.pivots = [], [], [], {}
        self.bbox = [-1, -1, -1, 1, 1, 1]

    def update(self):
        if not LOADED["on"]:
            self.status = "no mesh loaded: select a mesh in Blender and press Load"
            return False
        ob = body()
        if ob is None:
            self.status = "the loaded mesh is gone: select a mesh and press Load"
            return False
        me = ob.data
        n = len(me.vertices)
        # reading a big mesh just to see whether it changed froze Blender: read only after Blender reported a change
        # (or a command ran); small meshes also get a 2 s safety net for edits Blender does not report
        if EVENTS["n"] == self.seen and not (n < 150000 and time.time() - self.read_time > 2.0):
            return False
        self.seen = EVENTS["n"]
        self.read_time = time.time()
        self.busy = True
        try:
            return self._update(ob, me, n)
        finally:
            self.busy = False

    def _update(self, ob, me, n):
        base, mix, kbs = self.basis_arrays(ob)
        r = rig()
        pbs = list(r.pose.bones) if r is not None else []
        # exact fingerprints (hashes of the raw numbers): sums could miss edits that cancel out, such as one point
        # moved +0.1 and another -0.1
        bones_sig = 0
        if r is not None:
            heads = np.empty(len(r.data.bones) * 3, dtype=np.float32)
            r.data.bones.foreach_get("head_local", heads)
            bones_sig = zlib.crc32(heads.tobytes())
        posed = False
        pose_sig = 0
        if pbs:
            mats = np.empty(len(pbs) * 16, dtype=np.float32)
            r.pose.bones.foreach_get("matrix_basis", mats)
            mats = mats.reshape(-1, 16)
            posed = bool(np.abs(mats - np.eye(4, dtype=np.float32).ravel()).max() > 1e-6)
            pose_sig = zlib.crc32(mats.tobytes())
        sliders = [(kb.name, round(kb.value, 5)) for kb in kbs]
        gnames = tuple(g.name for g in ob.vertex_groups)
        pivots = ob.get("link_gs_pivots") or "{}"
        ov = (OVERLAY["mode"], OVERLAY["bone"])
        heat_sum = HEAT_SUM_HOOK[0](ob) if (ov[0] != "none" and HEAT_SUM_HOOK[0] is not None) else 0.0   # checksum of weights, so edits show up
        topo = topology_sig(me)
        mods = modifier_sig(ob)
        sig = (gnames, pivots, ob.name, n, zlib.crc32(np.ascontiguousarray(base).tobytes()), tuple(sliders), bones_sig,
               pose_sig, ov, round(heat_sum, 4), tuple(round(v, 6) for row in ob.matrix_world for v in row), topo, mods)
        if sig == self.sig:
            return False
        self.sig = sig
        topo_key = (ob.name, n, len(me.polygons), topo)
        if topo_key != self.topo_key:
            me.calc_loop_triangles()
            t = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", t)
            self.tris = t.reshape(-1, 3)
            ed = np.empty(len(me.edges) * 2, dtype=np.uint32)     # the mesh's real edges, for the page's Wire view (not triangle sides)
            me.edges.foreach_get("vertices", ed)
            self.edge_bytes = ed.tobytes()
            self.topo_key = topo_key
            self.topo_version = getattr(self, "topo_version", 0) + 1
        M = np.array([list(row) for row in ob.matrix_world], dtype=np.float64)
        local = mix
        note = ""
        if posed:                                         # let Blender skin it, so the mirror shows exactly what Blender shows
            try:
                local, note = posed_positions(ob, n, mix)
            except Exception as ex:
                note = "pose preview failed: %s" % ex
        P = local @ M[:3, :3].T + M[:3, 3]
        self.rest_local = mix
        self.posed_local = local
        tri = self.tris
        fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
        N = np.zeros_like(P)
        for c3 in range(3):
            for k in range(3):
                N[:, c3] += np.bincount(tri[:, k], weights=fn[:, c3], minlength=n)
        ln = np.linalg.norm(N, axis=1)
        N = N / np.maximum(ln, 1e-12)[:, None]
        heat = None
        if ov[0] != "none" and HEAT_BUILD_HOOK[0] is not None:
            try:
                heat = HEAT_BUILD_HOOK[0](ob, mix, local, self.tris)
            except Exception as ex:
                self.status = "overlay failed: %s" % ex
        if heat is None:
            heat = np.zeros(n)
        self.bbox = [float(v) for v in list(P.min(axis=0)) + list(P.max(axis=0))]
        head = np.array([n, len(tri)], dtype=np.uint32).tobytes()
        pb, nb, hb = P.astype(np.float32).tobytes(), N.astype(np.float32).tobytes(), np.asarray(heat, dtype=np.float32).tobytes()
        self.mesh_bytes = head + pb + nb + tri.astype(np.uint32).tobytes() + hb
        self.light_bytes = np.array([n, 0], dtype=np.uint32).tobytes() + pb + nb + hb
        self.payload = (self.topo_version, self.mesh_bytes, self.light_bytes)   # one assignment, so the server thread never mixes two updates
        self.bones = []
        if r is not None:
            MR = np.array([list(row) for row in r.matrix_world], dtype=np.float64)
            for pb in pbs:
                h = MR[:3, :3] @ np.array(pb.head) + MR[:3, 3]
                t2 = MR[:3, :3] @ np.array(pb.tail) + MR[:3, 3]
                self.bones.append({"n": pb.name, "h": [float(x) for x in h], "t": [float(x) for x in t2]})
        self.groups = list(gnames)
        try:
            self.pivots = json.loads(pivots)
        except Exception:
            self.pivots = {}
        self.sliders = []
        for kb in kbs:
            self.sliders.append({"name": kb.name, "value": float(kb.value), "min": float(kb.slider_min), "max": float(kb.slider_max)})
        self.version += 1
        self.status = note or "ok"
        return True


def topology_sig(me):
    """changes when faces are rebuilt, even if the vertex and face counts stay the same"""
    nl = len(me.loops)
    if nl == 0:
        return (0, 0)
    a = np.empty(nl, dtype=np.int32)
    me.loops.foreach_get("vertex_index", a)
    w = (np.arange(nl, dtype=np.int64) % 1009) + 1
    return (nl, int((a.astype(np.int64) * w).sum() % 2147483647))


def modifier_sig(ob):
    return tuple((m.name, m.type, bool(m.show_viewport)) for m in ob.modifiers)


def posed_positions(ob, n, rest):
    """the skinned vertex positions Blender shows, with a note when they cannot be had.
    Modifiers after the Armature modifier that add or remove vertices (Subdivision, Mirror...) are switched off just for this
    reading, so the mirror still shows the pose; a modifier before it that changes the vertex count makes the pose unshowable."""
    stack = list(ob.modifiers)
    ai = next((i for i, m in enumerate(stack) if m.type == "ARMATURE" and m.show_viewport), None)
    if ai is None:
        return rest, "pose preview off: %s has no Armature modifier switched on, so the rest pose is shown" % ob.name
    off = [m for m in stack[ai + 1:] if m.show_viewport]
    dg = bpy.context.evaluated_depsgraph_get()

    def read():
        ev = ob.evaluated_get(dg)
        em = ev.to_mesh()
        try:
            if len(em.vertices) != n:
                return None
            co = np.empty(n * 3, dtype=np.float32)
            em.vertices.foreach_get("co", co)
            return co.reshape(n, 3).astype(np.float64)
        finally:
            ev.to_mesh_clear()

    got = read()
    if got is not None:
        return got, ""
    if not off:
        return rest, "pose preview off: a modifier before the Armature modifier changes the vertex count, so the rest pose is shown"
    try:
        for m in off:
            m.show_viewport = False
        dg.update()
        got = read()
    finally:
        for m in off:
            m.show_viewport = True
        dg.update()
    if got is None:
        return rest, "pose preview off: a modifier before the Armature modifier changes the vertex count, so the rest pose is shown"
    return got, ""


STARTER_HOOK = [lambda *a, **k: None]       # set by composition.py
OVERLAY = {"mode": "none", "bone": ""}     # what the colour overlay shows: none | weights | stretch | problems
HEAT_SUM_HOOK = [None]                      # set by weights.py: function(ob) -> checksum of the weights
HEAT_BUILD_HOOK = [None]                    # set by weights.py: function(ob, rest, posed, tris) -> per-vertex 0..1 array
EXTRA_OVERLAYS = {}                         # more overlay modes: name -> {"build": function(ob, rest, posed, tris) -> 0..1 array, "label": function() -> text}
TICKERS = []                                # functions the pump calls every tick (animation playback)
EXTRA_STATE = {}                            # name -> function() returning something JSON-able for the page
PATTERN_HOOK = [lambda *a, **k: None]       # set by texture.py: register_pattern for tool files
WRITE_GROUP_HOOK = [lambda *a, **k: None]   # set by composition.py: write_group(ob, name, weights) for starters in tool files
TOOLS_RELOAD_HOOKS = []                     # functions called before the tool files are loaded again
EXTRA_GET = {}                              # path -> function(query dict) -> (bytes, content type); runs on the web server's thread, so it must not touch Blender's data


# ------------------------------------------------------------------ user tools
TOOLS = {}
state = {"tools_stamp": ()}


def register_tool(id, label, run, params=None, doc="", icon=None):
    """icon: optional name of one of the page's icons (retopo, tidy, shape_reduce, hurtbox, body, tape, pose, uv, ...); tools without one get a generic icon"""
    TOOLS[id] = {"id": id, "label": label, "doc": doc, "params": list(params or []), "run": run, "icon": icon}


class _LinkAPI:
    register_tool = staticmethod(register_tool)
    body = staticmethod(body)
    rig = staticmethod(rig)
    group = staticmethod(group)
    bpy = bpy
    np = np
    register_starter = staticmethod(lambda *a, **k: STARTER_HOOK[0](*a, **k))
    register_pattern = staticmethod(lambda *a, **k: PATTERN_HOOK[0](*a, **k))
    write_group = staticmethod(lambda *a, **k: WRITE_GROUP_HOOK[0](*a, **k))
    need_body = staticmethod(lambda: need_body())
    ss = staticmethod(ss)
    gauss = staticmethod(gauss)


def tool_dirs():
    """folders scanned for tool files: the add-on's own tools/ folder, plus your own (set in the add-on preferences)"""
    dirs = [os.path.join(PKG_DIR, "tools")]
    for d in EXTRA_TOOL_DIRS:
        if d and d not in dirs:
            dirs.append(d)
    return dirs


def _tool_files():
    out = []
    for d in tool_dirs():
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".py") and not fn.startswith("_"):
                    out.append(os.path.join(d, fn))
    return out


def tools_stamp():
    """changes whenever a tool file is added, removed or saved"""
    s = []
    for p in _tool_files():
        try:
            s.append((p, os.path.getmtime(p)))
        except OSError:
            pass
    return tuple(s)


def load_user_tools():
    TOOLS.clear()
    for f in TOOLS_RELOAD_HOOKS:
        f()
    log = []
    env = {"link": _LinkAPI, "crayon": _LinkAPI, "bpy": bpy, "np": np}
    for p in _tool_files():
        try:
            with open(p, "r", encoding="utf-8") as f:
                src = f.read()
            exec(compile(src, p, "exec"), dict(env, __name__="tool_" + os.path.basename(p)[:-3], __file__=p))
            log.append(os.path.basename(p) + " ok")
        except Exception as ex:
            log.append("%s FAILED: %s" % (os.path.basename(p), ex))
            traceback.print_exc()
    texts = [t for t in bpy.data.texts if t.name.startswith("tool_")]
    if texts and not autorun_allowed():
        log.append("%d tool_ text block(s) in this .blend skipped: Auto Run Python Scripts is off (Preferences > Save & Load)" % len(texts))
        texts = []
    for t in texts:
        try:
            exec(compile(t.as_string(), t.name, "exec"), dict(env, __name__=t.name))
            log.append(t.name + " (text block) ok")
        except Exception as ex:
            log.append("%s FAILED: %s" % (t.name, ex))
            traceback.print_exc()
    state["tools_stamp"] = tools_stamp()
    return "tools: " + ("; ".join(log) if log else "none found (put .py files in a tools folder)")


def autorun_allowed():
    """the same rule Blender uses for scripts inside a .blend: Auto Run Python Scripts on, and not blocked for this file"""
    try:
        if bpy.app.autoexec_fail:
            return False
        return bool(bpy.context.preferences.filepaths.use_scripts_auto_execute)
    except Exception:
        return False


def op_reload_tools(_p=None):
    return load_user_tools()


def op_run_tool(p):
    tool = TOOLS.get(p["id"])
    if tool is None:
        raise RuntimeError("unknown tool " + str(p["id"]))
    vals = {}
    for prm in tool["params"]:
        v = p.get("values", {}).get(prm["name"], prm.get("default"))
        vals[prm["name"]] = v
    out = tool["run"](vals)
    UNDO_LABEL["run_tool"] = tool["label"]
    if inspect.isgenerator(out):
        return out
    return str(out) if out is not None else "done"



# ------------------------------------------------------------------ the server
CACHE = MeshCache()


class Job:
    def __init__(self, fn, arg, name=""):
        self.fn, self.arg, self.name = fn, arg, name
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.state = "queued"                   # queued -> running -> done, or queued -> cancelled (timed out before it ran)
        self.lock = threading.Lock()


# undo steps: one after each change from the page (Blender's Ctrl+Z then undoes exactly that change)
QUIET_OPS = {"page_log", "view_snapshot", "pose_speed", "load", "unload"}     # not echoed to the Terminal
NO_UNDO = {"page_log", "load", "unload", "reload_tools", "set_target", "wt_overlay", "wt_check", "pose_play", "pose_speed", "measure", "sym_axis", "view_snapshot",
           "tx_pick_start", "tx_select", "cm_relief_edit", "mypose_save", "mypose_delete", "preset_save", "preset_delete", "rig_map"}
DRAG_OPS = {"set", "pose_bone", "cm_set", "preset_morph", "tx_set"}     # slider drags: one undo step once the slider rests
UNDO_LABEL = {}                                  # op name -> label for its undo step (an op may set its own)
NEEDS_NO_MESH = {"page_log", "load", "unload", "reload_tools", "run_tool", "set_target", "wt_overlay", "pose_play", "pose_speed", "view_snapshot", "rig_map"}
UNDO_PUSHES = []                                 # (time, label) of the steps pushed, for the tests


UNDO_FAIL = [0.0]


def push_undo(label):
    UNDO_PUSHES.append((time.time(), label))
    del UNDO_PUSHES[:-50]
    try:
        bpy.ops.ed.undo_push(message="Crayon: " + label)
    except Exception as ex:
        # Ctrl+Z will not stop at this step: say so (once a minute at most) instead of losing it silently
        now = time.time()
        if now - UNDO_FAIL[0] > 60.0:
            UNDO_FAIL[0] = now
            log("could not add an undo step for %s (%s): Ctrl+Z may undo more than this step" % (label, ex), "error")


class Link:
    def __init__(self):
        self.token = secrets.token_urlsafe(18)
        self.jobs = queue.Queue()
        self.server = None
        self.thread = None
        self.running = False
        self.last_log = ""
        self.last_check = 0.0
        self.last_tools = 0.0
        self.state_body = "{}"                  # the page state as JSON, made on Blender's main thread (bpy is not thread-safe)
        self.state_time = 0.0
        self.drag_undo = None                   # (label, time of the last drag command) while a slider is moving

    # --- main thread
    def pump(self):
        """called by Blender's timer (and by the tests): run queued commands, refresh the cache"""
        t0 = time.time()
        ran = False
        if getattr(self, "gen", None) is not None:
            ran = self._step_gen() or ran
        while getattr(self, "gen", None) is None and not self.jobs.empty() and time.time() - t0 < 0.05:
            job = self.jobs.get()
            with job.lock:
                if job.state == "cancelled":            # the page already gave up on it: don't change the model behind its back
                    continue
                job.state = "running"
            ran = True
            try:
                if job.name == "run_tool":
                    UNDO_LABEL.pop("run_tool", None)
                if job.name not in NEEDS_NO_MESH and body() is None:
                    need_body()
                if job.name not in DRAG_OPS and job.name not in NO_UNDO:
                    weights_changed()                   # a command always works from the weights as they are now (a script may have set them)
                tj = time.time()
                if job.name in SLOW_OPS:
                    r = _slow(job.fn, job.arg, SLOW_OPS[job.name])
                else:
                    r = job.fn(job.arg)
                if inspect.isgenerator(r):              # a long command: step it in slices on the next pumps
                    label = SLOW_OPS.get(job.name) or LONG_LABELS.get(job.name) or job.name.replace("_", " ")
                    if job.name == "run_tool":
                        label = TOOLS.get(job.arg.get("id"), {}).get("label", "tool")
                    PROGRESS.update(on=True, name=job.name, label=label, frac=None, text="starting...", t0=time.time(), cancel=False)
                    self.gen = (job, r, tj)
                    break
                job.result = r
                self.after_change(job.name)
                dt = time.time() - tj
                if job.name not in DRAG_OPS and job.name not in QUIET_OPS:
                    log("%s: %s" % (job.name, job.result if job.result not in (None, "") else "done"), "ok")
                if dt > SLOW:
                    log("Blender was busy %.1f s running %s" % (dt, job.name), "slow")
            except Exception as ex:
                job.error = str(ex)
                log("%s failed: %s%s" % (job.name, ex, _where(ex)), "error")
                traceback.print_exc()
            job.state = "done"
            job.done.set()
        if ran:
            CACHE.sig = None
            EVENTS["n"] += 1
        if self.drag_undo is not None and time.time() - self.drag_undo[1] > 0.5:
            push_undo(self.drag_undo[0])
            self.drag_undo = None
        for tk in list(TICKERS):
            tt = time.time()
            try:
                tk()
            except Exception as ex:
                self.last_log = "error: %s" % ex
                self._once("%s.%s failed: %s%s" % (getattr(tk, "__module__", "?").split(".")[-1], getattr(tk, "__name__", "?"), ex, _where(ex)), "error")
                traceback.print_exc()
            dt = time.time() - tt
            if dt > SLOW:
                self._once("Blender was busy %.1f s in %s.%s" % (dt, getattr(tk, "__module__", "?").split(".")[-1], getattr(tk, "__name__", "?")), "slow", every=10.0)
        if time.time() - self.last_tools > 1.0:
            self.last_tools = time.time()
            try:
                if tools_stamp() != state["tools_stamp"]:
                    self.last_log = load_user_tools()
                    log(self.last_log, "error" if "FAILED" in self.last_log else "info")
            except Exception as ex:
                self.last_log = "tool reload error: %s" % ex
        pend = getattr(CACHE, "pending_read", None)
        busy = ran or pend or getattr(self, "gen", None) is not None or not self.jobs.empty() or PROGRESS["on"]
        if not busy and time.time() - getattr(self, "last_ask", 0.0) > IDLE_AFTER:
            return IDLE_WAKE if self.running else None      # no page has asked for a while: skip the mesh re-read and the state build
        if pend == "show" and not PROGRESS["on"] and LOADED["on"]:
            ob = body()
            PROGRESS.update(on=True, name="load", label="Loading %s" % (ob.name if ob else "the mesh"), frac=None, cancel=False,
                            text="reading %s vertices for the mirror..." % (format(len(ob.data.vertices), ",") if ob else "the"), t0=time.time())
            CACHE.pending_read = "read"
            return 0.05
        if pend == "read" or ran or time.time() - self.last_check > (0.0 if getattr(CACHE, "fast", False) else 0.15):
            self.last_check = time.time()
            tu = time.time()
            try:
                CACHE.update()
            except Exception as ex:
                CACHE.status = "error: %s" % ex
                self._once("reading the mesh failed: %s%s" % (ex, _where(ex)), "error")
            if pend == "read":
                CACHE.pending_read = None
                if PROGRESS.get("name") == "load":
                    PROGRESS.update(on=False, frac=None, text="")
            dt = time.time() - tu
            if dt > SLOW:
                ob = body()
                log("Blender was busy %.1f s reading %s for the mirror (%s vertices)%s" % (
                    dt, ob.name if ob else "the mesh", format(len(ob.data.vertices), ",") if ob else "?",
                    "; " + CACHE.status if CACHE.status not in ("ok", "") else ""), "slow")
        if ran or time.time() - self.state_time > 0.2:
            self.build_state()
        if not self.running:
            return None
        return 0.02 if getattr(self, "gen", None) is not None else 0.05    # a long command: back sooner (the gap lets the page ask)

    def _step_gen(self):
        """run the current long command for one slice (~0.1 s); returns True when it finished"""
        job, g, tj = self.gen
        t = time.time()
        try:
            if PROGRESS["cancel"]:
                g.close()
                raise RuntimeError("cancelled: nothing was changed by the part that did not run")
            while time.time() - t < 0.1:
                f, txt = next(g)
                PROGRESS.update(frac=None if f is None else max(0.0, min(1.0, float(f))), text=str(txt))
            return False
        except StopIteration as stop:
            job.result = stop.value
            try:
                self.after_change(job.name)
            except Exception:
                traceback.print_exc()
            dt = time.time() - tj
            if job.name not in DRAG_OPS and job.name not in QUIET_OPS:
                log("%s: %s (%.1f s)" % (PROGRESS["label"], job.result if job.result not in (None, "") else "done", dt), "ok")
        except Exception as ex:
            job.error = str(ex)
            if PROGRESS["cancel"]:
                log("%s: cancelled after %.1f s; nothing was changed by the part that did not run" % (PROGRESS["label"], time.time() - tj), "info")
            else:
                log("%s failed: %s%s" % (PROGRESS["label"], ex, _where(ex)), "error")
                traceback.print_exc()
        if job.name == "run_tool" and job.error is None:
            job.result = str(job.result) if job.result is not None else "done"
        PROGRESS.update(on=False, frac=None, text="", cancel=False)
        self.gen = None
        job.state = "done"
        job.done.set()
        return True

    def _once(self, text, kind, every=None):
        """log a repeating message only once (or once every `every` seconds), so a broken ticker can't flood the Terminal"""
        seen = self.__dict__.setdefault("_seen", {})
        now = time.time()
        if text in seen and (every is None or now - seen[text] < every):
            return
        seen[text] = now
        log(text, kind)

    def after_change(self, name):
        if name in NO_UNDO:
            return
        label = UNDO_LABEL.get(name, name.replace("_", " "))
        if name in DRAG_OPS:
            if self.drag_undo is not None and self.drag_undo[0] != label:
                push_undo(self.drag_undo[0])
            self.drag_undo = (label, time.time())
            return
        if self.drag_undo is not None:
            push_undo(self.drag_undo[0])
            self.drag_undo = None
        push_undo(label)

    def build_state(self):
        """runs on Blender's main thread; the web server only hands out the copy"""
        self.state_time = time.time()
        try:
            extra = {}
            for k, f in list(EXTRA_STATE.items()):
                try:
                    extra[k] = f()
                except Exception as ex:
                    extra[k] = {"error": str(ex)}
                    self._once("the %s panel's data failed: %s%s" % (k, ex, _where(ex)), "error")
            tools = [{"id": t["id"], "icon": t.get("icon"), "label": t["label"], "doc": t["doc"], "params": t["params"]} for t in TOOLS.values()]
            sl = []
            for s_ in CACHE.sliders:
                d = dict(s_)
                d["label"] = SLIDER_LABELS.get(s_["name"], s_["name"])
                sl.append(d)
            self.state_body = json.dumps({"version": CACHE.version, "topo": getattr(CACHE, "topo_version", 0), "status": CACHE.status,
                                          "bones": CACHE.bones, "bbox": CACHE.bbox, "sliders": sl, "groups": CACHE.groups, "pivots": CACHE.pivots,
                                          "tools": tools, "link": VERSION, "loaded": LOADED["on"], "log_id": LOG_N[0], "suggest": _suggest(), "target": TARGET["name"] if LOADED["on"] else "", "overlay": OVERLAY["mode"], "overlay_bone": OVERLAY["bone"], "extra": extra})
        except Exception as ex:
            traceback.print_exc()
            self.state_body = json.dumps({"version": CACHE.version, "status": "error: %s" % ex, "extra": {}})

    # --- http side
    def call(self, fn, arg, timeout=15.0, name=""):
        self.last_ask = time.time()                     # a command counts as a page being there
        job = Job(fn, arg, name)
        self.jobs.put(job)
        if not job.done.wait(timeout):
            with job.lock:
                if job.state == "queued":
                    job.state = "cancelled"
                    if PROGRESS["on"]:
                        raise RuntimeError("Crayon Mode is busy with %s (see the bar at the top): try again when it finishes. Nothing changed."
                                           % PROGRESS["label"])
                    raise RuntimeError("Blender did not answer (is it busy or in a modal operation?). The command was cancelled, nothing changed.")
            if not job.done.wait(3600.0):
                raise RuntimeError("Blender is still working on it; it will finish, so wait before trying again")
        if job.error:
            raise RuntimeError(job.error)
        return job.result

    def state_json(self):
        """safe on any thread: the state made by build_state, plus the last message"""
        body_ = self.state_body
        if len(body_) < 2 or body_[0] != "{":
            body_ = "{}"
        pr = dict(PROGRESS)
        pr["elapsed"] = (time.time() - pr["t0"]) if pr["on"] else 0.0
        return '{"log": %s, "progress": %s%s%s' % (json.dumps(self.last_log), json.dumps(pr), ", " if len(body_) > 2 else "", body_[1:])

    def start(self, open_browser=True):
        link = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def _ok_origin(self):
                host = (self.headers.get("Host") or "").split(":")[0]
                if host not in ("127.0.0.1", "localhost"):
                    return False
                org = self.headers.get("Origin")
                if org and urlparse(org).hostname not in ("127.0.0.1", "localhost"):
                    return False
                return True

            def _send(self, code, body_, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body_)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body_)

            def _auth(self):
                q = parse_qs(urlparse(self.path).query)
                tok = self.headers.get("X-Token") or (q.get("t") or [""])[0]
                return secrets.compare_digest(tok.encode("utf-8", "replace"), link.token.encode("ascii"))     # bytes: a non-ASCII token is just wrong, not a crash

            def do_GET(self):
                if not self._ok_origin() or not self._auth():
                    return self._send(403, b'{"error":"forbidden"}')
                path = urlparse(self.path).path
                if path == "/":
                    with open(os.path.join(PKG_DIR, "web", "index.html"), "rb") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if path == "/api/state":
                    link.last_ask = time.time()                 # a page is watching: the pump stays at full speed
                    return self._send(200, link.state_json().encode("utf-8"))
                if path == "/api/cancel":                       # answered straight away, even while a long command runs
                    if PROGRESS["on"]:
                        PROGRESS["cancel"] = True
                    return self._send(200, json.dumps({"ok": True, "message": "cancelling" if PROGRESS["on"] else "nothing to cancel"}).encode("utf-8"))
                if path == "/api/edges":                        # the real edges of the mesh on the mirror (for Wire)
                    return self._send(200, getattr(CACHE, "edge_bytes", b""), "application/octet-stream")
                if path == "/api/uv":                           # the UV preview's full data (large: fetched when its version changes)
                    from . import uvpreview
                    return self._send(200, uvpreview.uv_bytes(), "application/octet-stream")
                if path == "/api/log":
                    since = int((parse_qs(urlparse(self.path).query).get("since") or ["0"])[0] or 0)
                    with LOG_LOCK:
                        snap = list(LOG)
                    lines = [list(x) for x in snap if x[0] > since]
                    return self._send(200, json.dumps({"lines": lines, "last": LOG_N[0]}).encode("utf-8"))
                if path == "/api/mesh":
                    q = parse_qs(urlparse(self.path).query)
                    have = (q.get("topo") or [""])[0]
                    topo, mb, light = getattr(CACHE, "payload", None) or (0, CACHE.mesh_bytes, b"")
                    same = have == str(topo) and len(light) > 8
                    self.send_response(200)
                    out = light if same else mb
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(out)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Topo", str(topo))
                    self.send_header("X-Same-Topo", "1" if same else "0")
                    self.end_headers()
                    return self.wfile.write(out)
                if path in EXTRA_GET:
                    try:
                        body_, ctype = EXTRA_GET[path](parse_qs(urlparse(self.path).query))
                    except Exception as ex:
                        return self._send(400, json.dumps({"error": str(ex)}).encode("utf-8"))
                    return self._send(200, body_, ctype)
                self._send(404, b'{"error":"not found"}')

            def do_POST(self):
                if not self._ok_origin() or not self._auth():
                    return self._send(403, b'{"error":"forbidden"}')
                if urlparse(self.path).path != "/api/cmd":
                    return self._send(404, b'{"error":"not found"}')
                try:
                    ln = int(self.headers.get("Content-Length") or 0)
                    if ln < 0 or ln > MAX_BODY:
                        return self._send(413, b'{"error":"command too large"}')
                    msg = json.loads(self.rfile.read(ln).decode("utf-8") or "{}")
                    op = OPS.get(msg.get("op"))
                    if op is None:
                        return self._send(400, b'{"error":"unknown op"}')
                    res = link.call(op, msg, name=msg.get("op"))
                    link.last_log = res or ""
                    return self._send(200, json.dumps({"ok": True, "message": res}).encode("utf-8"))
                except Exception as ex:
                    link.last_log = "error: %s" % ex
                    return self._send(200, json.dumps({"ok": False, "message": str(ex)}).encode("utf-8"))

        last_err = None
        for port in range(PORT, PORT + 20):
            try:
                self.server = ThreadingHTTPServer((HOST, port), H)
                self.port = port
                break
            except OSError as ex:
                last_err = ex
        if self.server is None:
            raise RuntimeError("could not open a port: %s" % last_err)
        self.running = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.last_log = load_user_tools()
        log("Crayon Mode %s started on 127.0.0.1:%d (Blender %s). %s" % (".".join(map(str, VERSION)) if isinstance(VERSION, tuple) else VERSION,
                                                                       self.port, bpy.app.version_string, self.last_log), "info")
        CACHE.sig = None
        self.build_state()
        if not bpy.app.background:
            bpy.app.timers.register(self.pump, first_interval=0.05, persistent=True)
        if open_browser and not bpy.app.background:
            webbrowser.open(self.url())
        return self.url()

    def url(self):
        return "http://%s:%d/?t=%s" % (HOST, self.port, self.token)

    def stop(self):
        self.running = False
        try:
            if bpy.app.timers.is_registered(self.pump):
                bpy.app.timers.unregister(self.pump)
        except Exception:
            pass
        if self.server is not None:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass
        self.server = None


CURRENT = {"link": None}         # the running link. Kept here, not only in driver_namespace, which Blender empties when a file loads


def current():
    lk = CURRENT["link"] or bpy.app.driver_namespace.get(NS_KEY)
    return lk if (lk is not None and lk.running) else None


def stop():
    for lk in (CURRENT["link"], bpy.app.driver_namespace.get(NS_KEY)):
        if lk is not None:
            lk.stop()
    CURRENT["link"] = None


def start(open_browser=True):
    stop()
    lk = Link()
    CURRENT["link"] = lk
    bpy.app.driver_namespace[NS_KEY] = lk
    url = lk.start(open_browser)
    return lk, url


OPS.update({"reload_tools": op_reload_tools, "run_tool": op_run_tool, "load": op_load, "unload": op_unload,
            "page_log": lambda p: log(str(p.get("text", ""))[:500], "page")})
