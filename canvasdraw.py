"""Canvas Draw, step 1: draw a flat shape on a canvas in the page, then build it as a mesh in Blender.

Design: the Canvas Draw design doc (Dec 18). The page keeps each piece (a pencil stroke, a preset circle, triangle or rectangle,
a filled area) on its own pixel layer, so Fill, Erase and later Cut are simple pixel operations. To build, the page sends the
canvas's solid pixels; this module traces their outlines (holes included), smooths the pixel steps away, fills between the
outlines, and puts the result on the chosen axis plane (top = XY, front = XZ, side = YZ), centred on the origin.

The page's own data for the canvas (its pieces) is stored on the object as JSON in the "crayon_canvas" property, so a canvas can be
loaded back into the page and built again. Later steps (wall strips, surfaces) build on these objects.
"""
import base64
import json
import zlib

import bmesh
import bpy

import numpy as np

from . import core
from .core import OPS, EXTRA_STATE

PROP = "crayon_canvas"
SIG = "crayon_canvas_built"     # a fingerprint of the mesh as Build made it, to spot edits made since
PLANES = ("top", "front", "side")
RES_MAX = 1024
SMOOTH = 1.0            # outline smoothing, in canvas pixels (Ramer-Douglas-Peucker tolerance): removes the pixel staircase


# ------------------------------------------------------------------ pixels -> outlines

def decode_mask(b64, res):
    raw = zlib.decompress(base64.b64decode(b64))
    if len(raw) != res * res:
        raise RuntimeError("the canvas data is %d pixels, expected %d" % (len(raw), res * res))
    return np.frombuffer(raw, dtype=np.uint8).reshape(res, res) > 0


def trace(mask):
    """the outlines of the solid pixels, as closed loops of pixel-corner points (x right, y down). Each boundary edge is directed so
    solid lies on its left: outer outlines run one way and holes the other. Where two solid pixels touch
    only at a corner, the loops turn so the pixels count as separate. A loop that still passes one corner twice (a hole that
    touches the outside at a corner) is split there into simple loops, so no loop visits a point twice."""
    h, w = mask.shape
    m = np.zeros((h + 2, w + 2), dtype=bool)
    m[1:-1, 1:-1] = mask
    nxt = {}
    # one directed edge per side of a solid pixel that faces an empty one; corners are (x, y) in pixel-corner coordinates
    ys, xs = np.nonzero(m[1:-1, 1:-1])
    for y, x in zip(ys.tolist(), xs.tolist()):
        my, mx = y + 1, x + 1
        if not m[my - 1, mx]:
            nxt.setdefault((x + 1, y), []).append((x, y))            # top edge, right to left
        if not m[my + 1, mx]:
            nxt.setdefault((x, y + 1), []).append((x + 1, y + 1))    # bottom edge, left to right
        if not m[my, mx - 1]:
            nxt.setdefault((x, y), []).append((x, y + 1))            # left edge, downward
        if not m[my, mx + 1]:
            nxt.setdefault((x + 1, y + 1), []).append((x + 1, y))    # right edge, upward
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        cur = start
        prev_dir = None
        while True:
            outs = nxt.get(cur)
            if not outs:
                break
            if len(outs) == 1:
                q = outs.pop()
            else:                                                    # a corner touch: take the sharpest turn that keeps the loop simple
                q = _pick_turn(cur, prev_dir, outs)
                outs.remove(q)
            if not outs:
                del nxt[cur]
            prev_dir = (q[0] - cur[0], q[1] - cur[1])
            cur = q
            if cur == start:
                break
            loop.append(cur)
        for part in split_pinches(loop):
            if len(part) >= 3:
                loops.append(part)
    return loops


def split_pinches(loop):
    """cut a closed loop that visits some point twice into loops that each visit every point once"""
    out = []
    stack = []
    where = {}
    for pt in loop:
        if pt in where:
            k = where[pt]
            part = stack[k:]                      # the stretch since the first visit closes on itself
            out.append(part)
            for q in part[1:]:
                where.pop(q, None)
            del stack[k + 1:]
        else:
            where[pt] = len(stack)
            stack.append(pt)
    out.append(stack)
    return out


def _pick_turn(cur, d, outs):
    if d is None:
        return outs[0]
    # solid lies on the left of travel: at a corner touch, turning back toward the solid we came along keeps the loop on its own
    # pixel, so pixels that touch only at a corner make separate outlines
    back = (d[1], -d[0])
    for q in outs:
        if (q[0] - cur[0], q[1] - cur[1]) == back:
            return q
    return outs[0]


def simplify(loop, tol=SMOOTH):
    """Ramer-Douglas-Peucker on a closed loop: keeps the points that matter, drops the pixel staircase"""
    pts = np.asarray(loop, dtype=float)
    n = len(pts)
    if n <= 4:
        return pts
    # split the loop at two far-apart points and simplify both halves as open lines
    a = 0
    b = int(np.argmax(((pts - pts[0]) ** 2).sum(1)))
    if b == 0:
        return pts
    first = _rdp(pts[a:b + 1], tol)
    second = _rdp(np.vstack([pts[b:], pts[:1]]), tol)
    out = np.vstack([first[:-1], second[:-1]])
    return out if len(out) >= 3 else pts


def _rdp(p, tol):
    keep = np.zeros(len(p), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = p[i], p[j]
        ab = b - a
        L = np.hypot(*ab)
        seg = p[i + 1:j]
        if L < 1e-9:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return p[keep]


def signed_area(loop):
    p = np.asarray(loop, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ------------------------------------------------------------------ building the mesh

def to_world(pts, res, size, plane):
    u = (pts[:, 0] / res - 0.5) * size
    v = (0.5 - pts[:, 1] / res) * size
    z = np.zeros_like(u)
    if plane == "top":
        return np.stack([u, v, z], 1)
    if plane == "front":
        return np.stack([u, z, v], 1)
    return np.stack([z, u, v], 1)          # side: looking along X, right = +Y


def build_mesh(me, loops, res, size, plane):
    """fill between the outlines (outer outlines and holes) and write the flat mesh into `me`; returns (faces, outer, holes)"""
    bm = bmesh.new()
    edges = []
    outer = holes = 0
    for lp in loops:
        if signed_area(lp) < 0:      # trace() runs outer outlines with negative shoelace area in pixel space, holes positive
            outer += 1
        else:
            holes += 1
        co = to_world(np.asarray(lp, dtype=float), res, size, plane)
        vs = [bm.verts.new(tuple(c)) for c in co]
        for i in range(len(vs)):
            edges.append(bm.edges.new((vs[i], vs[(i + 1) % len(vs)])))
    bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=edges)
    normal = {"top": (0, 0, 1), "front": (0, -1, 0), "side": (1, 0, 0)}[plane]
    for f in bm.faces:
        f.normal_update()
        if f.normal.dot(normal) < 0:
            f.normal_flip()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    n = len(bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return n, outer, holes


def mesh_sig(me):
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return "%d:%d:%d" % (len(me.vertices), len(me.polygons), zlib.crc32(co.tobytes()))


def canvas_objects():
    return [o for o in bpy.data.objects if o.type == "MESH" and PROP in o.keys()]


def op_build(p):
    name = str(p.get("name") or "").strip()[:60] or "Canvas"
    plane = p.get("plane", "top")
    if plane not in PLANES:
        raise RuntimeError("unknown plane %r (top, front or side)" % plane)
    res = int(p.get("res", 256))
    if not 16 <= res <= RES_MAX:
        raise RuntimeError("canvas resolution must be 16 to %d" % RES_MAX)
    size = float(p.get("size", 2.0))
    if not 0.01 <= size <= 1000:
        raise RuntimeError("canvas size must be 0.01 to 1000 metres")
    mask = decode_mask(p.get("solid", ""), res)
    if not mask.any():
        raise RuntimeError("nothing is filled in yet: draw a closed outline and use Fill Space inside it")
    loops = [simplify(lp) for lp in trace(mask)]
    loops = [lp for lp in loops if len(lp) >= 3 and abs(signed_area(lp)) >= 1.0]
    ob = bpy.data.objects.get(name)
    if ob is not None and (ob.type != "MESH" or PROP not in ob.keys()):
        raise RuntimeError("an object called %r already exists and isn't a canvas: rename the canvas" % name)
    if ob is not None and ob.mode != "OBJECT":
        core.set_mode(ob, "OBJECT")              # Edit Mode would write its own copy back over the rebuild
    if ob is not None and SIG in ob.keys() and ob[SIG] != mesh_sig(ob.data) and not p.get("replace_edits"):
        raise RuntimeError("%r was changed after it was built (for example by Shape Reduce or in Edit Mode). Tick 'Replace my edits' "
                           "to rebuild it anyway, or give the canvas a new name to build a second object." % name)
    if ob is None:
        me = bpy.data.meshes.new(name)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
    n, outer, holes = build_mesh(ob.data, loops, res, size, plane)
    ob[SIG] = mesh_sig(ob.data)
    if n == 0:
        raise RuntimeError("the filled area is too thin to make faces")
    ob[PROP] = json.dumps({"version": 1, "name": name, "plane": plane, "size": size, "res": res,
                           "pieces": p.get("pieces", [])})
    return "built %r on the %s plane: %d outline%s%s, %d triangles, %.2f m across" % (
        name, plane, outer, "" if outer == 1 else "s",
        (" with %d hole%s" % (holes, "" if holes == 1 else "s")) if holes else "", n, size)


def op_get(p):
    """the page's data for a canvas built before (to load it back into the page), as a JSON string"""
    ob = bpy.data.objects.get(str(p.get("name", "")))
    if ob is None or PROP not in ob.keys():
        raise RuntimeError("no canvas called %r" % p.get("name"))
    return str(ob[PROP])


def _state():
    return {"names": sorted(o.name for o in canvas_objects())}


OPS.update({"canvas_build": op_build, "canvas_get": op_get})
EXTRA_STATE["canvas"] = _state
core.NEEDS_NO_MESH.update({"canvas_build", "canvas_get"})
core.NO_UNDO.add("canvas_get")
core.SLOW_OPS["canvas_build"] = "Building the canvas"
