"""UV preview: see a mesh's UV map with a placeholder colour per face, on a flat UV view in the page and on the 3D mirror.

Colours: by FACE (each face its own colour), by ISLAND (each separate piece of the map one colour), or by STRETCH (blue = squashed in
the map, green = even, red = stretched, compared with the face's size on the mesh). Source: the mesh's own UV map, or an UNWRAP PREVIEW
made on a temporary copy with Blender's Smart UV Project (the mesh itself is not changed).
"""
import colorsys

import bmesh
import bpy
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


def _islands(me, uv, starts, counts, lv):
    """island number per face: faces joined by an edge whose two corners have the same UVs on both faces"""
    nf = len(starts)
    parent = list(range(nf))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    seen = {}
    for f in range(nf):
        s, c = int(starts[f]), int(counts[f])
        for k in range(c):
            a, b = s + k, s + (k + 1) % c
            va, vb = int(lv[a]), int(lv[b])
            key = (min(va, vb), max(va, vb))
            ua = (round(float(uv[a, 0]), 5), round(float(uv[a, 1]), 5))
            ub = (round(float(uv[b, 0]), 5), round(float(uv[b, 1]), 5))
            sig = (ua, ub) if va < vb else (ub, ua)
            if key in seen:
                g, sg = seen[key]
                if sg == sig:
                    ra, rb = find(f), find(g)
                    if ra != rb:
                        parent[ra] = rb
            else:
                seen[key] = (f, sig)
    roots = {}
    out = np.empty(nf, dtype=np.int64)
    for f in range(nf):
        out[f] = roots.setdefault(find(f), len(roots))
    return out


def _stretch(me, uv, starts, counts, lv):
    """per face: log2 of (its share of the UV area) / (its share of the mesh area); 0 = even"""
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    nf = len(starts)
    a3 = np.empty(nf)
    me.polygons.foreach_get("area", a3)
    a2 = np.zeros(nf)
    for f in range(nf):
        s, c = int(starts[f]), int(counts[f])
        p = uv[s:s + c]
        x, y = p[:, 0], p[:, 1]
        a2[f] = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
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
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=np.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")
        data = _read_uvs(me, me.uv_layers.active)
        return data, me
    finally:
        if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.data.objects.remove(tmp)
        for o in prev_sel:
            o.select_set(True)
        bpy.context.view_layer.objects.active = prev_active


def op_preview(p):
    ob = need_body()
    if ob.mode == "EDIT":
        bpy.ops.object.mode_set(mode="OBJECT")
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
        cols = [_palette(int(i)) for i in isl]
    elif color == "stretch":
        cols = []
        for s in st:
            t = max(-1.0, min(1.0, float(s)))                  # -1 = half the size, +1 = double
            cols.append((0.2 + 0.8 * max(t, 0), 0.85 - 0.6 * abs(t), 0.2 + 0.8 * max(-t, 0)))
    else:
        cols = [_palette(f) for f in range(nf)]
    me.calc_loop_triangles()
    tf = np.empty(len(me.loop_triangles), dtype=np.int64)
    me.loop_triangles.foreach_get("polygon_index", tf)
    used = float(np.clip(_area_used(uv, starts, counts), 0, 1))
    outside = int(((uv < -1e-4) | (uv > 1 + 1e-4)).any(axis=1).sum())
    bad = int((np.abs(st) > 1.0).sum())
    VER[0] += 1
    UV.clear()
    UV.update(on=True, ver=VER[0], color=color, source=source, uv=np.round(uv, 5).ravel().tolist(),
              starts=starts.tolist(), counts=counts.tolist(), cols=[round(c, 3) for col in cols for c in col], tri_face=tf.tolist(),
              islands=int(isl.max()) + 1 if nf else 0, used=used, outside=outside, stretched=bad, faces=nf, name=src_name)
    msg = ("%s: %s faces in %d islands; %.0f%% of the square used; %d corners outside 0-1; %d faces stretched or squashed more than 2x"
           % (src_name, format(nf, ","), UV["islands"], used * 100, outside, bad))
    core.log("UV preview: " + msg, "info")
    return msg


def _area_used(uv, starts, counts):
    tot = 0.0
    for f in range(len(starts)):
        s, c = int(starts[f]), int(counts[f])
        p = uv[s:s + c]
        tot += 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))
    return tot


def op_off(_p=None):
    UV.clear()
    UV["on"] = False
    return "UV preview off"


def _state():
    if not UV.get("on"):
        return {"on": False}
    return {k: UV[k] for k in ("on", "ver", "color", "source", "islands", "used", "outside", "stretched", "faces", "name")}


def uv_json():
    """the full UV data for the page (fetched once per version, not in every state message)"""
    import json
    if not UV.get("on"):
        return json.dumps({"on": False})
    return json.dumps({k: UV[k] for k in ("on", "ver", "uv", "starts", "counts", "cols", "tri_face", "color")})


EXTRA_STATE["uv"] = _state
OPS.update({"uv_preview": op_preview, "uv_off": op_off})
core.NEEDS_NO_MESH.add("uv_off")
core.NO_UNDO.update({"uv_preview", "uv_off"})
core.SLOW_OPS["uv_preview"] = "Building the UV preview"
