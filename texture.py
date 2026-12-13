"""Surface textures: scales, bumps (and your own patterns) on the faces you select.

How it works
 * Select faces in Blender's Edit Mode, pick a pattern and press Add. That makes a texture LAYER on those faces.
 * Detail = how many cuts each edge of those faces gets (more cuts = more vertices for the pattern to move).
   Only the selected faces get the new vertices; the faces around them are split into quads and triangles, no n-gons.
 * Scale = the size of one scale or bump (the spacing between them), in metres in the scene.
 * Height = how far they stand out along the surface normal (negative = dents). Falloff = how wide the edge of the
   selection fades to nothing, so a patch blends into the skin around it.
 * The pattern is a shape key named tx_<layer> (value 1 = as set; slide it to fade the layer in or out).
   Changing scale, height, falloff, seed or the pattern's own settings only rewrites that shape key.
 * Changing detail, or removing a layer, rebuilds the mesh from a copy saved when the first layer was added
   (mesh "<name>.crayon_base", kept with a fake user). If you edited the mesh after adding textures (sculpting,
   new shape keys...), that rebuild would lose the edits, so it refuses unless you force it.
   Bake makes the textures part of the mesh and forgets the layers.

Adding a pattern (here or in a tools-folder file with link.register_pattern):
    def my_pattern(ctx):                     # ctx.P: world positions (n, 3), ctx.N: unit normals (n, 3),
        return heights                       # ctx.scale (m), ctx.seed, ctx.params (dict), helpers below
    register_pattern("my_id", "My pattern", my_pattern, params=[{"name": "size", "label": "Size", "min": 0.1,
                     "max": 1.0, "default": 0.5}], doc="...")
A pattern must give each point's height from that point alone (the points are fed in chunks). 1 = full height.
ctx.cells(jitter) gives the scattered feature points around each point (one per grid cell of size ctx.scale).
"""
import json
import math

import bpy
import bmesh
import numpy as np
from mathutils import kdtree

from .core import OPS, EXTRA_STATE, TICKERS, CACHE, TX_PREFIX, OWN_PREFIXES, PATTERN_HOOK, TOOLS_RELOAD_HOOKS, body
from . import weights

PROP = "crayon_textures"         # object property: JSON {"base": mesh name, "sig": [...], "dirty": "", "layers": [...]}
SRC = "crayon_src_face"          # face int attribute: the original face each face came from
MASK = "crayon_texture"          # face int attribute: bit k set = the face belongs to the layer with bit k
MAX_LAYERS = 30
MAX_NEW_VERTS = 1500000          # refuse a detail that would add more vertices than this in one go
CHUNK = 20000

PATTERNS = {}


def register_pattern(id, label, fn, params=None, doc="", builtin=False):
    """add a texture pattern; fn(ctx) returns one height per point (1 = full height)"""
    PATTERNS[id] = {"id": id, "label": label, "fn": fn, "params": list(params or []), "doc": doc, "builtin": builtin}


def clear_user_patterns():
    for k in [k for k, v in PATTERNS.items() if not v["builtin"]]:
        del PATTERNS[k]


# ------------------------------------------------------------------ pattern helpers
_W = (1 << 64) - 1


def _u(x):
    """a Python int as numpy uint64 (wrapped to 64 bits, so numpy never sees an overflowing scalar product)"""
    return np.uint64(x & _W)


def _mix64(x):
    """splitmix64 finaliser on uint64 arrays"""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def cell_random(cells, seed, k):
    """k random numbers in [0, 1) for each integer cell (..., 3) -> (..., k); the same cell always gets the same numbers"""
    c = cells.astype(np.int64).astype(np.uint64)
    h = c[..., 0] * np.uint64(0x9E3779B97F4A7C15) ^ c[..., 1] * np.uint64(0xC2B2AE3D27D4EB4F) ^ c[..., 2] * np.uint64(0x165667B19E3779F9)
    h = _mix64(h ^ _u((seed & 0xFFFFFFFF) * 0xD6E8FEB86659FD93))
    out = []
    for i in range(k):
        h = _mix64(h + _u(0x9E3779B97F4A7C15 * (i + 1)))
        out.append((h >> np.uint64(11)).astype(np.float64) / float(1 << 53))
    return np.stack(out, axis=-1)


_OFFS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.int64)


class Ctx:
    """what a pattern function gets: points P (n, 3) and unit normals N (n, 3) in world space, scale in metres"""

    def __init__(self, P, N, scale, seed, params):
        self.P, self.N, self.scale, self.seed, self.params = P, N, float(scale), int(seed), params

    def cells(self, jitter=1.0, extra=3):
        """the feature points around each point: one per grid cell (cell size = scale), moved randomly inside its cell.
        returns points (n, 27, 3) and random numbers (n, 27, extra) that belong to each feature point"""
        s = self.scale
        base = np.floor(self.P / s).astype(np.int64)
        cells = base[:, None, :] + _OFFS[None, :, :]
        r = cell_random(cells, self.seed, 3 + extra)
        pts = (cells + 0.5 + (r[..., :3] - 0.5) * float(jitter)) * s
        return pts, r[..., 3:]

    def tangent(self, direction):
        """a unit vector along the surface pointing as close to `direction` (world) as the surface allows"""
        d = np.asarray(direction, dtype=np.float64)
        t = d[None, :] - (self.N @ d)[:, None] * self.N
        ln = np.linalg.norm(t, axis=1)
        bad = ln < 1e-3                                    # surface faces straight along the direction: pick another
        if bad.any():
            alt = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            t2 = alt[None, :] - (self.N[bad] @ alt)[:, None] * self.N[bad]
            t[bad] = t2
            ln[bad] = np.linalg.norm(t2, axis=1)
        return t / np.maximum(ln, 1e-12)[:, None]


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------------ built-in patterns
def pattern_bumps(ctx):
    """round bumps scattered over the surface"""
    size = float(ctx.params.get("size", 0.45))
    vary = float(ctx.params.get("vary", 0.3))
    shape = float(ctx.params.get("shape", 0.5))
    pts, rnd = ctx.cells(jitter=float(ctx.params.get("randomness", 0.8)))
    r = size * ctx.scale * (1.0 - vary * rnd[..., 0])
    d = np.linalg.norm(ctx.P[:, None, :] - pts, axis=2)
    x = np.clip(d / np.maximum(r, 1e-12), 0.0, 1.0)
    prof = (1.0 - x * x) ** (2.0 - 1.5 * shape)            # shape 0 = soft dome, 1 = round bead
    return prof.max(axis=1)


DIRECTIONS = {"down": (0, 0, -1), "up": (0, 0, 1), "+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0)}


def pattern_scales(ctx):
    """overlapping scales: each one is attached at its back and lifts toward its free tip, which lies over the next scale.
    The tips point along `direction` (projected onto the surface)."""
    p = ctx.params
    length, width = float(p.get("length", 1.1)), float(p.get("width", 0.8))
    lift = float(p.get("lift", 0.7))
    vary = float(p.get("vary", 0.2))
    edge = max(0.02, float(p.get("edge", 0.12)))
    t = ctx.tangent(DIRECTIONS.get(str(p.get("direction", "down")), (0, 0, -1)))
    b = np.cross(ctx.N, t)
    pts, rnd = ctx.cells(jitter=float(p.get("randomness", 0.6)))
    v = ctx.P[:, None, :] - pts
    a = np.einsum("nkj,nj->nk", v, t)                    # along the tip direction
    c = np.einsum("nkj,nj->nk", v, b)                    # across
    nn = np.einsum("nkj,nj->nk", v, ctx.N)               # off the surface
    k = 1.0 - vary * (rnd[..., 0] - 0.5) * 2.0
    Ra = 0.5 * length * ctx.scale * k
    Rc = 0.5 * width * ctx.scale * k
    a_shift = a + 0.25 * Ra                               # the scale reaches further toward its tip than its back
    e = np.sqrt((a_shift / (1.25 * Ra)) ** 2 + (c / Rc) ** 2 + (nn / (0.6 * ctx.scale)) ** 2)
    order = np.where(e < 1.0, a / Ra, -np.inf)            # where scales overlap, the one whose tip this is lies on top
    w = order.argmax(axis=1)
    idx = np.arange(len(w))
    ew, uw = e[idx, w], order[idx, w]
    covered = np.isfinite(uw)
    u = np.clip((np.where(covered, uw, -1.0) + 1.25) / 2.5, 0.0, 1.0)   # 0 at the attached back, 1 at the tip
    h = (1.0 - lift) + lift * u
    h = h * (1.0 - _smoothstep(1.0 - edge, 1.0, ew))       # round the rim so gaps between scales sink in
    return np.where(covered, h, 0.0)


_JITTER = {"name": "randomness", "label": "Randomness", "min": 0.0, "max": 1.0, "step": 0.05}
register_pattern("bumps", "Bumps", pattern_bumps, builtin=True, params=[
    {"name": "size", "label": "Bump size", "min": 0.1, "max": 1.0, "step": 0.05, "default": 0.5,
     "doc": "radius of a bump compared with the spacing (Scale); about 0.5 and up and they touch"},
    {"name": "shape", "label": "Roundness", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5,
     "doc": "0 = soft domes that melt into the skin, 1 = round beads"},
    {"name": "vary", "label": "Size variety", "min": 0.0, "max": 0.9, "step": 0.05, "default": 0.3},
    dict(_JITTER, default=0.8)],
    doc="Round bumps scattered over the surface, like toad skin, goosebumps or pebbled leather.")
register_pattern("scales", "Scales", pattern_scales, builtin=True, params=[
    {"name": "direction", "label": "Tips point", "options": list(DIRECTIONS), "default": "down",
     "doc": "which way the free tips of the scales point, along the surface"},
    {"name": "length", "label": "Scale length", "min": 0.5, "max": 3.0, "step": 0.05, "default": 1.6,
     "doc": "length of one scale compared with the spacing (Scale); above 1 they overlap"},
    {"name": "width", "label": "Scale width", "min": 0.4, "max": 2.5, "step": 0.05, "default": 1.2},
    {"name": "lift", "label": "Tip lift", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.7,
     "doc": "0 = flat plates, 1 = the back of each scale sits at the skin and the tip stands out"},
    {"name": "edge", "label": "Rim softness", "min": 0.02, "max": 0.6, "step": 0.02, "default": 0.12},
    {"name": "vary", "label": "Size variety", "min": 0.0, "max": 0.6, "step": 0.05, "default": 0.2},
    dict(_JITTER, default=0.6)],
    doc="Overlapping scales, like a reptile or fish. Each scale lifts toward its tip, which lies over the next one.")


def run_pattern(pid, P, N, scale, seed, params):
    pat = PATTERNS.get(pid)
    if pat is None:
        raise RuntimeError("unknown pattern '%s' (was it in a tools file that is gone?)" % pid)
    full = {q["name"]: q.get("default") for q in pat["params"]}
    full.update(params or {})
    out = np.zeros(len(P))
    for s in range(0, len(P), CHUNK):
        h = pat["fn"](Ctx(P[s:s + CHUNK], N[s:s + CHUNK], scale, seed, full))
        h = np.asarray(h, dtype=np.float64).reshape(-1)
        if len(h) != len(P[s:s + CHUNK]):
            raise RuntimeError("pattern '%s' gave %d heights for %d points" % (pid, len(h), len(P[s:s + CHUNK])))
        out[s:s + CHUNK] = h
    return np.nan_to_num(out)


# ------------------------------------------------------------------ stored layers
def get_data(ob):
    try:
        d = json.loads(ob.get(PROP) or "{}")
    except Exception:
        d = {}
    if not isinstance(d, dict):
        d = {}
    d.setdefault("layers", [])
    return d


def _store(ob, d):
    ob[PROP] = json.dumps(d)


def find_layer(d, name):
    for i, ly in enumerate(d["layers"]):
        if ly["name"] == name:
            return i, ly
    raise RuntimeError("no texture layer named '%s'" % name)


def _need_mesh():
    ob = body()
    if ob is None:
        raise RuntimeError("pick a mesh first (Target, or select one in Blender)")
    return ob


def _keys(me):
    return me.shape_keys.key_blocks if me.shape_keys is not None else []


def basis_co(me):
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    kbs = _keys(me)
    if len(kbs):
        kbs[0].data.foreach_get("co", co)
    else:
        me.vertices.foreach_get("co", co)
    return co.reshape(n, 3).astype(np.float64)


def signature(me):
    """changes when the mesh's own shape changes (not slider values): vertices, faces, basis and the other shape keys"""
    s = [len(me.vertices), len(me.polygons), round(float(basis_co(me).sum()), 4)]
    n = len(me.vertices)
    for kb in list(_keys(me))[1:]:
        if kb.name.startswith(TX_PREFIX):
            continue
        a = np.empty(n * 3, dtype=np.float32)
        kb.data.foreach_get("co", a)
        s += [kb.name, round(float(a.sum()), 4), round(float(np.abs(a).sum()), 3)]
    return s


def face_ints(me, name):
    """an int face attribute as a numpy array (zeros when it doesn't exist)"""
    n = len(me.polygons)
    out = np.zeros(n, dtype=np.int64)
    attrs = getattr(me, "attributes", None)
    if attrs is not None:
        a = attrs.get(name)
        if a is None:
            return out
        tmp = np.empty(n, dtype=np.int32)
        a.data.foreach_get("value", tmp)
        return tmp.astype(np.int64)
    bm = bmesh.new()                                   # Blender before 2.91: no attribute API
    bm.from_mesh(me)
    lay = bm.faces.layers.int.get(name)
    if lay is not None:
        bm.faces.ensure_lookup_table()
        out[:] = [f[lay] for f in bm.faces]
    bm.free()
    return out


def face_verts(me):
    """(face of each corner, vertex of each corner)"""
    nl = len(me.loops)
    lv = np.empty(nl, dtype=np.int32)
    me.loops.foreach_get("vertex_index", lv)
    ls = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_total", lt)
    return np.repeat(np.arange(len(me.polygons)), lt), lv


def vertex_normals(P, me):
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    t = t.reshape(-1, 3)
    fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    N = np.zeros_like(P)
    for c in range(3):
        for k in range(3):
            N[:, c] += np.bincount(t[:, k], weights=fn[:, c], minlength=len(P))
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


def selected_faces(ob):
    me = ob.data
    if ob.mode == "EDIT":
        ob.update_from_editmode()
    s = np.zeros(len(me.polygons), dtype=bool)
    me.polygons.foreach_get("select", s)
    return np.where(s)[0]


def _world(ob):
    M = np.array([list(r) for r in ob.matrix_world], dtype=np.float64)
    return M[:3, :3], M[:3, 3]


def default_scale(ob):
    """a starting scale: about 2.5% of the object's biggest size, rounded"""
    dims = max(ob.dimensions) or 1.0
    s = 0.025 * dims
    e = 10 ** math.floor(math.log10(s))
    return round(s / e) * e


def edge_length(ob, faces, me=None):
    """the mean world length of the edges of these faces (of the object's mesh, or of `me` placed like the object)"""
    me = me if me is not None else ob.data
    if len(faces) == 0:
        return 0.0
    fi, lv = face_verts(me)
    keep = np.isin(fi, faces)
    R, T = _world(ob)
    P = basis_co(me) @ R.T
    ls = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_total", lt)
    nxt = np.arange(len(lv)) + 1
    ends = ls + lt
    nxt[ends - 1] = ls                                    # the last corner of each face wraps to its first
    a, b = lv[keep], lv[nxt[keep]]
    return float(np.linalg.norm(P[a] - P[b], axis=1).mean())


def suggest_detail(edge, scale, per_feature=10.0):
    """cuts per edge so that one scale or bump spans about `per_feature` edges"""
    if edge <= 0 or scale <= 0:
        return 0
    return int(max(0, min(16, math.ceil(edge * per_feature / scale - 1.0))))


# ------------------------------------------------------------------ building
def _ensure_src(me):
    """give every face its own index in the SRC attribute (only the first time)"""
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.faces.layers.int.get(SRC) or bm.faces.layers.int.new(SRC)
    bm.faces.layers.int.get(MASK) or bm.faces.layers.int.new(MASK)
    for f in bm.faces:
        f[lay] = f.index
    bm.to_mesh(me)
    bm.free()


def _subdivide(bm, layer):
    """mark the layer's faces (all faces that came from its original faces) and cut their edges"""
    src = bm.faces.layers.int.get(SRC)
    mask = bm.faces.layers.int.get(MASK) or bm.faces.layers.int.new(MASK)
    want = set(layer["faces"])
    bit = 1 << int(layer["bit"])
    faces = [f for f in bm.faces if f[src] in want]
    for f in faces:
        f[mask] = f[mask] | bit
    cuts = int(layer.get("detail", 0))
    if cuts > 0 and faces:
        edges = list({e for f in faces for e in f.edges})
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=cuts, use_grid_fill=True, smooth=float(layer.get("smooth", 0.0)),
                                  quad_corner_type="INNER_VERT", use_single_edge=True)
    return len(faces)


def _estimate_new(me, faces_count, cuts):
    return int(faces_count * ((cuts + 1) ** 2 - 1))


def _layer_region(me, layer):
    """vertex indices of the layer, and which of them sit on its border with faces outside it"""
    fi, lv = face_verts(me)
    m = (face_ints(me, MASK) >> int(layer["bit"])) & 1
    inside = m[fi].astype(bool)
    n = len(me.vertices)
    vin = np.zeros(n, dtype=bool)
    vin[lv[inside]] = True
    vout = np.zeros(n, dtype=bool)
    vout[lv[~inside]] = True
    verts = np.where(vin)[0]
    border = np.where(vin & vout)[0]
    return verts, border


def compute_offsets(ob, layer):
    """the layer's displacement of every vertex, in the mesh's own (local) space"""
    me = ob.data
    B = basis_co(me)
    n = len(B)
    verts, border = _layer_region(me, layer)
    off = np.zeros((n, 3))
    if len(verts) == 0:
        return off, 0
    R, T = _world(ob)
    Pw = B @ R.T + T
    try:
        Rinv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        raise RuntimeError("the object's scale is zero on some axis")
    Nl = vertex_normals(B, me)
    Nw = Nl @ Rinv                                       # normals go by the inverse transpose
    Nw /= np.maximum(np.linalg.norm(Nw, axis=1), 1e-12)[:, None]
    scale = max(float(layer["scale"]), 1e-6)
    h = run_pattern(layer["pattern"], Pw[verts], Nw[verts], scale, int(layer.get("seed", 0)), layer.get("params", {}))
    fall = float(layer.get("falloff", 0.0))
    if len(border):
        kd = kdtree.KDTree(len(border))
        for i, vi in enumerate(border):
            kd.insert(Pw[vi], i)
        kd.balance()
        dist = np.array([kd.find(Pw[vi])[2] for vi in verts])
        fade = _smoothstep(0.0, fall, dist) if fall > 0 else (dist > 1e-9).astype(np.float64)
    else:
        fade = np.ones(len(verts))
    dw = (float(layer["height"]) * h * fade)[:, None] * Nw[verts]
    off[verts] = dw @ Rinv.T
    return off, len(verts)


def write_key(ob, layer, off):
    me = ob.data
    name = TX_PREFIX + layer["name"]
    if me.shape_keys is None:
        ob.shape_key_add(name="Basis", from_mix=False)
    kb = me.shape_keys.key_blocks.get(name)
    if kb is None:
        kb = ob.shape_key_add(name=name, from_mix=False)
        kb.slider_min = -1.0
        kb.slider_max = 2.0
        kb.value = 1.0
    kb.relative_key = me.shape_keys.key_blocks[0]
    kb.data.foreach_set("co", (basis_co(me) + off).astype(np.float32).ravel())
    return kb


def update_keys(ob, d, only=None):
    out = []
    for ly in d["layers"]:
        if only is not None and ly["name"] != only:
            continue
        off, nv = compute_offsets(ob, ly)
        write_key(ob, ly, off)
        ly["verts"] = int(nv)
        out.append(ly["name"])
    ob.data.update()
    CACHE.sig = None
    return out


def _remove_tx_keys(ob, keep=()):
    me = ob.data
    for kb in list(_keys(me))[1:]:
        if kb.name.startswith(TX_PREFIX) and kb.name[len(TX_PREFIX):] not in keep:
            ob.shape_key_remove(kb)


def _finish_build(ob, d):
    update_keys(ob, d)
    d["sig"] = signature(ob.data)
    _store(ob, d)


def rebuild(ob, d, force=False):
    """make the mesh again from the saved copy, then subdivide every layer in order"""
    me = ob.data
    if not force:
        why = edited_since(ob, d)
        if why:
            raise RuntimeError(why + " Rebuilding starts again from the mesh as it was before the first texture, so that change "
                               "would be lost. Tick 'force' to rebuild anyway, or Bake the textures to keep everything as it is.")
    base = bpy.data.meshes.get(d.get("base", ""))
    if base is None:
        raise RuntimeError("the saved copy of the mesh before texturing is gone, so the detail can't change any more (Bake to keep it as it is)")
    values = {kb.name: (kb.value, kb.mute) for kb in _keys(me)}
    active = ob.active_shape_key_index
    ob.shape_key_clear()                              # the copy brings its own shape keys back
    bm = bmesh.new()
    bm.from_mesh(base)
    for ly in d["layers"]:
        _subdivide(bm, ly)
    if base.shape_keys is not None:                   # to_mesh only writes shape keys into a mesh that has them
        ob.shape_key_add(name=base.shape_keys.key_blocks[0].name, from_mix=False)
        for kb in base.shape_keys.key_blocks[1:]:
            k = ob.shape_key_add(name=kb.name, from_mix=False)
            k.slider_min, k.slider_max = kb.slider_min, kb.slider_max
            k.vertex_group = kb.vertex_group
            k.interpolation = kb.interpolation
        for kb, src in zip(list(me.shape_keys.key_blocks)[1:], list(base.shape_keys.key_blocks)[1:]):
            rel = me.shape_keys.key_blocks.get(src.relative_key.name) if src.relative_key is not None else None
            if rel is not None:
                kb.relative_key = rel
    bm.to_mesh(me)
    bm.free()
    me.update()
    for kb in _keys(me):
        if kb.name in values:
            kb.value, kb.mute = values[kb.name]
    _finish_build(ob, d)
    for kb in _keys(me):                              # the tx keys were made again: put their values back too
        if kb.name in values:
            kb.value, kb.mute = values[kb.name]
    ob.active_shape_key_index = min(active, max(0, len(_keys(me)) - 1))
    me.update()


def edited_since(ob, d):
    """a sentence when the mesh changed after the textures were built, else ''"""
    if d.get("dirty"):
        return d["dirty"]
    if d.get("sig") and list(d["sig"]) != signature(ob.data):
        return "The mesh changed after the textures were added (edits, sculpting or new shape keys)."
    return ""


def forget(ob):
    """drop the layer records, the saved copy and the face attributes (the mesh itself stays as it is)"""
    d = get_data(ob)
    base = bpy.data.meshes.get(d.get("base", "")) if d.get("base") else None
    if base is not None and base.users <= 1:          # only the fake user
        bpy.data.meshes.remove(base)
    if PROP in ob:
        del ob[PROP]
    attrs = getattr(ob.data, "attributes", None)
    if attrs is not None:
        for nm in (SRC, MASK):
            a = attrs.get(nm)
            if a is not None:
                attrs.remove(a)


# ------------------------------------------------------------------ the commands
FIELDS = ("pattern", "detail", "scale", "height", "falloff", "seed", "smooth")


def _clean_name(s):
    s = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in str(s).strip())[:40]
    return s.strip("_")


def _new_name(d, pattern):
    have = {ly["name"] for ly in d["layers"]}
    i = 1
    while True:
        nm = pattern if i == 1 else "%s_%d" % (pattern, i)
        if nm not in have:
            return nm
        i += 1


def _params_from(p, pid, old=None):
    pat = PATTERNS.get(pid)
    if pat is None:
        raise RuntimeError("unknown pattern '%s'" % pid)
    out = dict(old or {})
    given = p.get("params") or {}
    for q in pat["params"]:
        nm = q["name"]
        if nm in given:
            v = given[nm]
            if "options" in q:
                if v not in q["options"]:
                    raise RuntimeError("%s must be one of %s" % (q["label"], ", ".join(q["options"])))
            else:
                v = float(v)
            out[nm] = v
        elif nm not in out:
            out[nm] = q.get("default")
    return out


def _undo(p, msg):
    if p.get("_undo", True):                          # Blender's own operators make their undo step themselves
        weights._undo(msg)


def add_layer(ob, p):
    """p: pattern, detail (cuts per edge, or "auto"), scale (m), height (m), falloff (m), seed, smooth, params {}, name, faces (optional list)"""
    me = ob.data
    if me.users > 1:
        raise RuntimeError("this mesh is shared with other objects; make it single-user first (Object > Relations)")
    weights._need_object_mode(ob)
    faces = np.asarray(p["faces"], dtype=np.int64) if p.get("faces") is not None else selected_faces(ob)
    if len(faces) == 0:
        raise RuntimeError("no faces selected: select the faces to texture in Blender's Edit Mode first")
    if len(faces) and (faces.min() < 0 or faces.max() >= len(me.polygons)):
        raise RuntimeError("face index out of range")
    pid = str(p.get("pattern", "scales"))
    params = _params_from(p, pid)
    d = get_data(ob)
    if len(d["layers"]) >= MAX_LAYERS:
        raise RuntimeError("at most %d texture layers per mesh" % MAX_LAYERS)
    scale = float(p.get("scale") or default_scale(ob))
    if scale <= 0:
        raise RuntimeError("scale must be more than 0")
    detail = p.get("detail", "auto")
    if detail in (None, "auto", -1):
        detail = suggest_detail(edge_length(ob, faces), scale)
    detail = int(max(0, min(16, int(detail))))
    first = not d["layers"]
    if first:
        src_ids = np.unique(faces)
        new_faces = len(src_ids)
    else:
        src_all = face_ints(me, SRC)
        src_ids = np.unique(src_all[faces])
        new_faces = int(np.isin(src_all, src_ids).sum())
    est = _estimate_new(me, new_faces, detail)
    if est > MAX_NEW_VERTS:
        raise RuntimeError("that detail would add about %d vertices; lower the detail or select fewer faces" % est)
    name = _clean_name(p.get("name") or "") or _new_name(d, pid)
    if any(ly["name"] == name for ly in d["layers"]):
        raise RuntimeError("there is already a texture layer named " + name)
    _undo(p, "add texture")
    why = "" if first else edited_since(ob, d)
    if first:
        _ensure_src(me)
        base = me.copy()
        base.name = me.name + ".crayon_base"
        base.use_fake_user = True
        d.update(base=base.name, sig=None, dirty="")
    used = {ly["bit"] for ly in d["layers"]}
    layer = {"name": name, "pattern": pid, "detail": detail, "scale": scale,
             "height": float(p["height"]) if p.get("height") is not None else 0.25 * scale,
             "falloff": float(p["falloff"]) if p.get("falloff") is not None else scale,
             "seed": int(p.get("seed", 0)), "smooth": float(p.get("smooth", 0.0)), "params": params,
             "bit": min(set(range(MAX_LAYERS)) - used), "faces": [int(x) for x in src_ids]}
    nv0 = len(me.vertices)
    bm = bmesh.new()
    bm.from_mesh(me)
    _subdivide(bm, layer)
    bm.to_mesh(me)
    bm.free()
    me.update()
    d["layers"].append(layer)
    _finish_build(ob, d)
    if why:                                           # the copy no longer matches what was there before this layer
        d["dirty"] = why
        _store(ob, d)
    added = len(me.vertices) - nv0
    return "added %s '%s' on %d faces: detail %d (%d new vertices), scale %s, height %s" % (
        PATTERNS[pid]["label"].lower(), name, len(faces), detail, added, _len(scale), _len(layer["height"]))


def set_layer(ob, p):
    """p: name, and any of pattern, detail ("auto" too), scale, height, falloff, seed, smooth, params {}, new_name, force"""
    weights._need_object_mode(ob)
    d = get_data(ob)
    i, ly = find_layer(d, str(p.get("name")))
    old = json.loads(json.dumps(ly))
    if "pattern" in p and p["pattern"] != ly["pattern"]:
        if p["pattern"] not in PATTERNS:
            raise RuntimeError("unknown pattern '%s'" % p["pattern"])
        ly["pattern"] = p["pattern"]
        ly["params"] = _params_from({}, ly["pattern"])
    if "params" in p:
        ly["params"] = _params_from(p, ly["pattern"], ly["params"])
    for k in ("scale", "height", "falloff", "smooth"):
        if k in p and p[k] is not None:
            ly[k] = float(p[k])
    if ly["scale"] <= 0:
        ly.update(old)
        raise RuntimeError("scale must be more than 0")
    if "seed" in p:
        ly["seed"] = int(p["seed"])
    if "detail" in p:
        det = p["detail"]
        if det in ("auto", -1, None):
            faces = np.where(((face_ints(ob.data, MASK) >> ly["bit"]) & 1).astype(bool))[0]
            det = suggest_detail(_orig_edge(ob, d, ly) or edge_length(ob, faces), ly["scale"])
        ly["detail"] = int(max(0, min(16, int(det))))
    new_name = _clean_name(p.get("new_name") or "")
    if new_name and new_name != ly["name"]:
        if any(x["name"] == new_name for x in d["layers"]):
            ly.update(old)
            raise RuntimeError("there is already a texture layer named " + new_name)
        kb = ob.data.shape_keys.key_blocks.get(TX_PREFIX + ly["name"]) if ob.data.shape_keys else None
        if kb is not None:
            kb.name = TX_PREFIX + new_name
        ly["name"] = new_name
    topo = ly["detail"] != old["detail"] or ly.get("smooth", 0.0) != old.get("smooth", 0.0)
    try:
        if topo:
            _undo(p, "texture detail")
            base = bpy.data.meshes.get(d.get("base", ""))
            if base is not None:
                est = _estimate_new(base, len(ly["faces"]), ly["detail"])
                if est > MAX_NEW_VERTS:
                    raise RuntimeError("that detail would add about %d vertices; lower it" % est)
            rebuild(ob, d, force=bool(p.get("force")))
            d["dirty"] = ""
            _store(ob, d)
            return "rebuilt '%s' with detail %d: the mesh has %d vertices" % (ly["name"], ly["detail"], len(ob.data.vertices))
        _undo(p, "texture")
        update_keys(ob, d, only=ly["name"])
        _store(ob, d)
        return "updated '%s'" % ly["name"]
    except Exception:
        d["layers"][i] = old                            # keep the record in step with the mesh
        _store(ob, d)
        raise


def _orig_edge(ob, d, ly):
    """mean edge length of the layer's original faces (from the saved copy), in world units"""
    base = bpy.data.meshes.get(d.get("base", ""))
    if base is None:
        return 0.0
    return edge_length(ob, np.asarray(ly["faces"], dtype=np.int64), me=base)


def remove_layer(ob, p):
    """p: name, force. Removes the layer and (when the mesh wasn't edited since) the vertices it added."""
    weights._need_object_mode(ob)
    d = get_data(ob)
    i, ly = find_layer(d, str(p.get("name")))
    _undo(p, "remove texture")
    why = edited_since(ob, d)
    if why and not p.get("force"):
        kb = ob.data.shape_keys.key_blocks.get(TX_PREFIX + ly["name"]) if ob.data.shape_keys else None
        if kb is not None:
            ob.shape_key_remove(kb)
        d["layers"].pop(i)
        if not d["layers"]:
            d["dirty"] = ""
            _store(ob, d)
            forget(ob)
        else:
            _store(ob, d)
        ob.data.update()
        CACHE.sig = None
        return "removed '%s'. Its added vertices stay, because the mesh changed after texturing (force removes them and the change)" % ly["name"]
    d["layers"].pop(i)
    rebuild(ob, d, force=True)
    d["dirty"] = ""
    _store(ob, d)
    if not d["layers"]:
        forget(ob)
        me = ob.data
        if me.shape_keys is not None and len(me.shape_keys.key_blocks) == 1:
            ob.shape_key_clear()
    CACHE.sig = None
    return "removed '%s': the mesh has %d vertices again" % (ly["name"], len(ob.data.vertices))


def bake(ob, p=None):
    """make every texture part of the mesh (at its current strength) and forget the layers"""
    p = p or {}
    weights._need_object_mode(ob)
    d = get_data(ob)
    me = ob.data
    if not d["layers"]:
        raise RuntimeError("there are no textures to bake")
    _undo(p, "bake textures")
    kbs = list(_keys(me))
    n = len(me.vertices)
    B = basis_co(me)
    delta = np.zeros((n, 3))
    for kb in kbs[1:]:
        if kb.name.startswith(TX_PREFIX) and not kb.mute:
            a = np.empty(n * 3, dtype=np.float32)
            kb.data.foreach_get("co", a)
            delta += kb.value * (a.reshape(n, 3) - B)
    _remove_tx_keys(ob)
    kbs = list(_keys(me))
    for kb in kbs:                                     # move every remaining key by the same amount, so they keep their shapes
        a = np.empty(n * 3, dtype=np.float32)
        kb.data.foreach_get("co", a)
        kb.data.foreach_set("co", (a.reshape(n, 3) + delta).astype(np.float32).ravel())
    if len(kbs) == 1:
        ob.shape_key_clear()
    me.vertices.foreach_set("co", (B + delta).astype(np.float32).ravel())
    me.update()
    names = [ly["name"] for ly in d["layers"]]
    forget(ob)
    CACHE.sig = None
    return "baked %s into the mesh (%d vertices)" % (", ".join(names), n)


def select_layer(ob, p):
    """select the layer's faces in the mesh (Tab into Edit Mode to see them)"""
    weights._need_object_mode(ob)
    d = get_data(ob)
    _i, ly = find_layer(d, str(p.get("name")))
    me = ob.data
    m = ((face_ints(me, MASK) >> ly["bit"]) & 1).astype(bool)
    me.polygons.foreach_set("select", m)
    fi, lv = face_verts(me)
    vs = np.zeros(len(me.vertices), dtype=bool)
    vs[lv[m[fi]]] = True
    me.vertices.foreach_set("select", vs)
    es = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", es)
    es = es.reshape(-1, 2)
    me.edges.foreach_set("select", vs[es[:, 0]] & vs[es[:, 1]])
    me.update()
    return "selected the %d faces of '%s' (Tab into Edit Mode to see them)" % (int(m.sum()), ly["name"])


def _len(v):
    v = float(v)
    return "%.1f mm" % (v * 1000) if abs(v) < 0.1 else "%.2f cm" % (v * 100) if abs(v) < 1 else "%.3f m" % v


# ------------------------------------------------------------------ state for the page (copied on the main thread)
CACHED = {"last": 0.0, "data": {}}


def summary(ob):
    if ob is None or ob.type != "MESH":
        return {"target": "", "layers": [], "selected": 0, "mode": "", "default_scale": 0.0, "edited": ""}
    d = get_data(ob)
    me = ob.data
    if ob.mode == "EDIT":
        sel = int(getattr(me, "total_face_sel", 0))
    else:
        s = np.zeros(len(me.polygons), dtype=bool)
        me.polygons.foreach_get("select", s)
        sel = int(s.sum())
    layers = []
    for ly in d["layers"]:
        kb = me.shape_keys.key_blocks.get(TX_PREFIX + ly["name"]) if me.shape_keys else None
        x = {k: ly.get(k) for k in ("name", "pattern", "detail", "scale", "height", "falloff", "seed", "smooth", "params", "verts")}
        x["faces"] = len(ly["faces"])
        x["strength"] = float(kb.value) if kb is not None else None
        layers.append(x)
    return {"target": ob.name, "layers": layers, "selected": sel, "mode": ob.mode, "verts": len(me.vertices),
            "default_scale": default_scale(ob), "edited": edited_since(ob, d) if d["layers"] else "", "base": d.get("base", "")}


def refresh():
    import time
    now = time.time()
    if now - CACHED["last"] < 0.4:
        return
    CACHED["last"] = now
    try:
        CACHED["data"] = summary(body())
    except Exception as ex:
        CACHED["data"] = {"error": str(ex), "layers": []}


def patterns_info():
    return [{"id": v["id"], "label": v["label"], "doc": v["doc"], "params": v["params"]} for v in PATTERNS.values()]


PATTERN_HOOK[0] = register_pattern
TOOLS_RELOAD_HOOKS.append(clear_user_patterns)
TICKERS.append(refresh)
EXTRA_STATE["texture"] = lambda: dict(CACHED["data"], patterns=patterns_info())
def op_add(p):
    return add_layer(_need_mesh(), p)


def op_set(p):
    return set_layer(_need_mesh(), p)


def op_remove(p):
    return remove_layer(_need_mesh(), p)


def op_bake(p=None):
    return bake(_need_mesh(), p)


def op_select(p):
    return select_layer(_need_mesh(), p)


OPS.update({"tx_add": op_add, "tx_set": op_set, "tx_remove": op_remove, "tx_bake": op_bake, "tx_select": op_select})
assert TX_PREFIX in OWN_PREFIXES
