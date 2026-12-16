"""UV preview: see a mesh's UV map with a placeholder colour per face, on a flat UV view in the page and on the 3D mirror.

Colours: by FACE (each face its own colour), by ISLAND (each separate piece of the map one colour), or by STRETCH (blue = squashed in
the map, green = even, red = stretched, compared with the face's size on the mesh). Source: the mesh's own UV map, or an UNWRAP PREVIEW
made on a temporary copy with Blender's Smart UV Project (the mesh itself is not changed).
"""
import colorsys

import bmesh
import bpy
import zlib

import numpy as np

from . import core
from .core import OPS, EXTRA_STATE, need_body

UV = {"on": False}
VER = [0]                       # goes up with every preview (UV is cleared each time, so the counter lives here)


def _palette(i):
    """a bright, distinct colour for index i (golden-ratio hues, alternating lightness)"""
    h = (i * 0.618033988749895) % 1.0
    s = 0.55 + 0.25 * ((i // 7) % 2)
    v = 0.95 - 0.2 * ((i // 3) % 2)
    return colorsys.hsv_to_rgb(h, s, v)


def _read_uvs(me, layer):
    """per face: its UV corner coordinates (as [[u, v], ...]); and the mesh's own vertex indices per corner"""
    n_loops = len(me.loops)
    uv = np.empty(n_loops * 2)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    starts = np.empty(len(me.polygons), dtype=np.int64)
    counts = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", starts)
    me.polygons.foreach_get("loop_total", counts)
    lv = np.empty(n_loops, dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    return uv, starts, counts, lv


def _next_loop(starts, counts):
    """for every corner (loop), the next corner of the same face"""
    nl = int(counts.sum())
    face = np.repeat(np.arange(len(starts)), counts)
    pos = np.arange(nl) - starts[face]
    return np.where(pos == counts[face] - 1, starts[face], np.arange(nl) + 1), face


def _islands(me, uv, starts, counts, lv):
    """island number per face: faces joined by an edge whose two corners have the same UVs on both faces (all at once, in numpy)"""
    nf = len(starts)
    if nf == 0:
        return np.zeros(0, dtype=np.int64)
    nxt, face = _next_loop(starts, counts)
    a, b = lv, lv[nxt]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    q = np.round(uv * 1e5).astype(np.int64)                   # UVs to 5 decimals, as integers
    ua, ub = q, q[nxt]
    swap = a > b                                               # the corner at the lower vertex first
    u1 = np.where(swap[:, None], ub, ua)
    u2 = np.where(swap[:, None], ua, ub)
    key = np.stack([lo, hi, u1[:, 0], u1[:, 1], u2[:, 0], u2[:, 1]], axis=1)
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)                   # the same edge with the same UVs on both sides: joined
    fa, fb = face[order][:-1][same], face[order][1:][same]
    label = np.arange(nf)
    for _ in range(200):                                       # spread the smallest label across joined faces until it settles
        m = np.minimum(label[fa], label[fb])
        new = label.copy()
        np.minimum.at(new, fa, m)
        np.minimum.at(new, fb, m)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    _u, out = np.unique(label, return_inverse=True)
    return out.astype(np.int64)


def _uv_areas(uv, starts, counts):
    nxt, face = _next_loop(starts, counts)
    cr = uv[:, 0] * uv[nxt, 1] - uv[:, 1] * uv[nxt, 0]
    return 0.5 * np.abs(np.bincount(face, weights=cr, minlength=len(starts)))


def _stretch(me, uv, starts, counts, lv):
    """per face: log2 of (its share of the UV area) / (its share of the mesh area); 0 = even"""
    nf = len(starts)
    a3 = np.empty(nf)
    me.polygons.foreach_get("area", a3)
    a2 = _uv_areas(uv, starts, counts)
    t3, t2 = a3.sum(), a2.sum()
    if t3 <= 0 or t2 <= 0:
        return np.zeros(nf)
    r = (a2 / t2) / np.maximum(a3 / t3, 1e-12)
    return np.log2(np.maximum(r, 1e-6))


def _unwrap_copy(ob):
    """UVs from Smart UV Project on a temporary copy (the real mesh is untouched)"""
    me = ob.data.copy()
    tmp = bpy.data.objects.new("crayon_uv_preview", me)
    bpy.context.scene.collection.objects.link(tmp)
    prev_active = bpy.context.view_layer.objects.active
    prev_sel = [o for o in bpy.context.view_layer.objects if o.select_get()]
    try:
        for o in prev_sel:
            o.select_set(False)
        tmp.select_set(True)
        bpy.context.view_layer.objects.active = tmp
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        core.set_mode(tmp, "EDIT")
        with bpy.context.temp_override(**core.ui_ctx(), object=tmp, active_object=tmp, edit_object=tmp, selected_objects=[tmp]):
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=np.radians(66.0), island_margin=0.02)
        core.set_mode(tmp, "OBJECT")
        data = _read_uvs(me, me.uv_layers.active)
        return data, me
    finally:
        if tmp.mode != "OBJECT":
            core.set_mode(tmp, "OBJECT")
        bpy.data.objects.remove(tmp)
        for o in prev_sel:
            o.select_set(True)
        bpy.context.view_layer.objects.active = prev_active


def op_preview(p):
    ob = need_body()
    if ob.mode == "EDIT":
        core.set_mode(ob, "OBJECT")
    me = ob.data
    source = p.get("source", "current")
    color = p.get("color", "face")
    unwrap_me = None
    if source == "unwrap":
        (uv, starts, counts, lv), unwrap_me = _unwrap_copy(ob)
        src_name = "unwrap preview (Smart UV Project on a copy; your mesh is unchanged)"
    else:
        layer = me.uv_layers.active
        if layer is None:
            raise RuntimeError("this mesh has no UV map: press Unwrap preview to see what Smart UV Project would make")
        uv, starts, counts, lv = _read_uvs(me, layer)
        src_name = "UV map " + layer.name
    try:
        isl = _islands(unwrap_me or me, uv, starts, counts, lv)
        st = _stretch(unwrap_me or me, uv, starts, counts, lv)
    finally:
        if unwrap_me is not None:
            bpy.data.meshes.remove(unwrap_me)
    nf = len(starts)
    if color == "island":
        pal = np.array([_palette(i) for i in range(int(isl.max()) + 1 if nf else 0)])
        cols = pal[isl] if nf else np.zeros((0, 3))
    elif color == "stretch":
        tt = np.clip(st, -1.0, 1.0)                            # -1 = half the size, +1 = double
        cols = np.stack([0.2 + 0.8 * np.maximum(tt, 0), 0.85 - 0.6 * np.abs(tt), 0.2 + 0.8 * np.maximum(-tt, 0)], axis=1)
    else:
        k = np.arange(nf)
        hue = (k * 0.618033988749895) % 1.0                   # the same golden-ratio palette, for every face at once
        sat = 0.55 + 0.25 * ((k // 7) % 2)
        val = 0.95 - 0.2 * ((k // 3) % 2)
        cols = _hsv(hue, sat, val)
    me.calc_loop_triangles()
    tf = np.empty(len(me.loop_triangles), dtype=np.int64)
    me.loop_triangles.foreach_get("polygon_index", tf)
    used = float(np.clip(_uv_areas(uv, starts, counts).sum(), 0, 1))
    outside = int(((uv < -1e-4) | (uv > 1 + 1e-4)).any(axis=1).sum())
    bad = int((np.abs(st) > 1.0).sum())
    VER[0] += 1
    UV.clear()
    UV.update(on=True, ver=VER[0], color=color, source=source, key=_mesh_key(ob), uv=uv.astype(np.float32), starts=starts.astype(np.uint32),
              counts=counts.astype(np.uint32), cols=np.clip(np.asarray(cols) * 255, 0, 255).astype(np.uint8), tri_face=tf.astype(np.uint32),
              islands=int(isl.max()) + 1 if nf else 0, used=used, outside=outside, stretched=bad, faces=nf, name=src_name)
    BLOB[0] = _build_bytes()                                   # built here, on Blender's thread; the server only reads BLOB[0]
    msg = ("%s: %s faces in %d islands; %.0f%% of the square used; %d corners outside 0-1; %d faces stretched or squashed more than 2x"
           % (src_name, format(nf, ","), UV["islands"], used * 100, outside, bad))
    core.log("UV preview: " + msg, "info")
    return msg


def op_off(_p=None):
    BLOB[0] = EMPTY
    UV.clear()
    UV["on"] = False
    return "UV preview off"


def _mesh_key(ob):
    """what the preview was made from: the mesh, its counts, the active UV map's name and an exact fingerprint of its
    coordinates (so moving or re-unwrapping UVs marks the preview out of date). The counts are checked every time; the
    fingerprint is recomputed only when Blender reports a change or the counts move."""
    me = ob.data
    lay = me.uv_layers.active
    cheap = (ob.name, me.name, len(me.vertices), len(me.polygons), len(me.loops), lay.name if lay else "")
    tag = (cheap, core.EVENTS["n"])
    if KEY_CACHE[0] != tag:
        fp = 0
        if lay is not None and len(me.loops):
            a = np.empty(len(me.loops) * 2, dtype=np.float32)
            lay.data.foreach_get("uv", a)
            fp = zlib.crc32(a.tobytes())
        KEY_CACHE[0], KEY_CACHE[1] = tag, fp
    return cheap + (KEY_CACHE[1],)


KEY_CACHE = [None, None]


def _state():
    if not UV.get("on"):
        return {"on": False}
    out = {k: UV[k] for k in ("on", "ver", "color", "source", "islands", "used", "outside", "stretched", "faces", "name")}
    ob = core.body()
    out["stale"] = ob is None or _mesh_key(ob) != UV.get("key")          # the mesh changed since this preview was made
    return out


EMPTY = np.zeros(4, dtype=np.uint32).tobytes()
BLOB = [EMPTY]


def uv_bytes():
    """the UV data for the page (called on a server thread): the bytes published by the last preview, never half-built"""
    return BLOB[0]


def _build_bytes():
    """the full UV data for the page, binary (fetched once per version): uint32 header [ver, faces, loops, triangles], then
    uv float32 (loops x 2), starts uint32, counts uint32, tri_face uint32, colours uint8 (faces x 3)"""
    if not UV.get("on"):
        return EMPTY
    nf, nl, nt = len(UV["starts"]), len(UV["uv"]), len(UV["tri_face"])
    head = np.array([UV["ver"], nf, nl, nt], dtype=np.uint32).tobytes()
    return head + UV["uv"].tobytes() + UV["starts"].tobytes() + UV["counts"].tobytes() + UV["tri_face"].tobytes() + UV["cols"].tobytes()


def _hsv(h, s, v):
    """hsv to rgb for arrays"""
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t2 = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r = np.choose(i, [v, q, p, p, t2, v])
    g = np.choose(i, [t2, v, v, q, p, p])
    b = np.choose(i, [p, p, t2, v, v, q])
    return np.stack([r, g, b], axis=1)


EXTRA_STATE["uv"] = _state
OPS.update({"uv_preview": op_preview, "uv_off": op_off})
core.NEEDS_NO_MESH.add("uv_off")
core.NO_UNDO.update({"uv_preview", "uv_off"})
core.SLOW_OPS["uv_preview"] = "Building the UV preview"


core.UNLOAD_HOOKS.append(op_off)
