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


# ------------------------------------------------------------------ outlines for the page, and walls

STRIP_N = 512           # samples along a wall strip, from its start round the loop


def canonical(loops):
    """the traced outlines in a fixed order with fixed starts, shared by the page and the build: outer outlines first (by their
    leftmost point), each starting at its leftmost point (topmost of those) and running the way trace() runs it; then holes, each
    tagged with the outer outline that contains it."""
    out = []
    for lp in loops:
        p = np.asarray(lp, dtype=float)
        k = int(np.lexsort((p[:, 1], p[:, 0]))[0])
        p = np.roll(p, -k, axis=0)
        out.append({"pts": p, "outer": signed_area(p) < 0})
    outers = sorted([o for o in out if o["outer"]], key=lambda o: (o["pts"][0][0], o["pts"][0][1]))
    holes = sorted([o for o in out if not o["outer"]], key=lambda o: (o["pts"][0][0], o["pts"][0][1]))
    for h in holes:
        h["in"] = next((i for i, o in enumerate(outers) if _inside(h["pts"][0], o["pts"])), 0)
    return outers, holes


def _inside(pt, poly):
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
    hit = ((ys > y) != (y2 > y)) & (x < (x2 - xs) * (y - ys) / np.where(y2 - ys == 0, 1e-12, y2 - ys) + xs)
    return bool(np.count_nonzero(hit) % 2)


def resample(pts, n):
    """n points evenly spaced along a closed loop, and the loop's length"""
    q = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(q, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = cum[-1]
    t = np.arange(n) * (L / n)
    x = np.interp(t, cum, q[:, 0])
    y = np.interp(t, cum, q[:, 1])
    return np.stack([x, y], 1), L


def op_outline(p):
    """the canvas's outlines for the page (JSON): each outer outline as points from its start round the loop, and its holes"""
    res = int(p.get("res", 256))
    mask = decode_mask(p.get("solid", ""), res)
    loops = [simplify(lp, 0.5) for lp in trace(mask)]
    loops = [lp for lp in loops if len(lp) >= 3 and abs(signed_area(lp)) >= 1.0]
    outers, holes = canonical(loops)
    return json.dumps({"outers": [np.round(o["pts"], 2).tolist() for o in outers],
                       "holes": [{"pts": np.round(h["pts"], 2).tolist(), "in": h["in"]} for h in holes]})


def strip_height(strip, frac, flat):
    """the wall height at a fraction round the loop: the drawn strip (None = not drawn: `flat`, a number or a function of the
    fraction), linear between samples"""
    def under(f):
        return flat(f) if callable(flat) else flat
    if not strip:
        return under(frac)
    n = len(strip)
    x = (frac % 1.0) * n
    i = int(x) % n
    j = (i + 1) % n
    a = strip[i] if strip[i] is not None else under(i / n)
    b = strip[j] if strip[j] is not None else under(j / n)
    return a + (b - a) * (x - int(x))


GRID = 3                # px between the surface's inner points (more points means finer painted detail)


def decode_paint(b64, res):
    """a painted surface from the page: int8 per pixel, -127..127 = -1..1 of Strip top (darker lowers, brighter raises)"""
    if not b64:
        return None
    raw = zlib.decompress(base64.b64decode(b64))
    if len(raw) != res * res:
        raise RuntimeError("the painted surface is %d pixels, expected %d" % (len(raw), res * res))
    return np.frombuffer(raw, dtype=np.int8).reshape(res, res).astype(np.float64) / 127.0


def blend(points, bpts, bh):
    """the height between the walls at each point: every wall point around it counts, weighted by 1 / distance squared
    (the design's rule; the page's height map view uses the same)"""
    out = np.empty(len(points))
    for k in range(0, len(points), 2048):
        P = points[k:k + 2048]
        d2 = ((P[:, None, :] - bpts[None, :, :]) ** 2).sum(-1) + 1e-6
        w = 1.0 / d2
        out[k:k + 2048] = (w * bh[None, :]).sum(1) / w.sum(1)
    return out


def sample_paint(paint, pts):
    if paint is None:
        return np.zeros(len(pts))
    r = paint.shape[0]
    x = np.clip(pts[:, 0].astype(int), 0, r - 1)
    y = np.clip(pts[:, 1].astype(int), 0, r - 1)
    return paint[y, x]


def inside_triangles(fo, orig_v, edges):
    """the triangles of a full triangulation that lie inside the shape, found exactly: walk from the triangulation's rim
    (outside) across shared edges, flipping inside/outside each time an outline edge is crossed. (Testing each triangle's
    centre against the outlines misjudges slivers that hug an outline.)"""
    cons = {tuple(sorted(e)) for e in edges}
    tris = []
    for f in fo:
        ids = [orig_v[k][0] if orig_v[k] else None for k in f]
        tris.append(ids if None not in ids and len(ids) == 3 else None)
    by_edge = {}
    for t, ids in enumerate(tris):
        if ids:
            for k in range(3):
                by_edge.setdefault(tuple(sorted((ids[k], ids[(k + 1) % 3]))), []).append(t)
    side = [None] * len(tris)
    queue = []
    for e, ts in by_edge.items():
        if len(ts) == 1 and side[ts[0]] is None:            # on the rim: outside, unless the rim edge is itself an outline
            side[ts[0]] = 1 if e in cons else 0
            queue.append(ts[0])
    while queue:
        t = queue.pop()
        ids = tris[t]
        for k in range(3):
            e = tuple(sorted((ids[k], ids[(k + 1) % 3])))
            for u in by_edge[e]:
                if u != t and side[u] is None:
                    side[u] = side[t] ^ (1 if e in cons else 0)
                    queue.append(u)
    return [tris[t] for t in range(len(tris)) if side[t] == 1]


def build_walls(me, loops, res, size, plane, walls, mask=None, paint_top=None, paint_bottom=None):
    """a closed solid: walls round every outline up to each point's height, a top surface between them and a bottom.
    Outer outlines take their strip's heights (key "0", "1", ...). A hole takes its own strip (key "h0", "h1", ... in canonical
    order); wherever its strip isn't drawn it copies its outer outline's height at the same fraction round, as the design says.
    The top's inner points (every GRID px inside the shape) get the walls' blend plus the top painting; the bottom's get the
    bottom painting, downward. Without painting both stay as the blend and flat."""
    from mathutils import geometry, Vector
    outers, holes = canonical(loops)
    flat = float(walls.get("flat", 0.3))
    top = float(walls.get("top", 1.0))
    strips = walls.get("strips") or {}
    eps = 0.001
    nrm = np.asarray({"top": (0, 0, 1), "front": (0, -1, 0), "side": (1, 0, 0)}[plane], dtype=float)
    rings = []                                         # (boundary px points, heights in m)
    for idx, lp in enumerate(outers + holes):
        outer = idx < len(outers)
        owner = strips.get(str(idx if outer else lp["in"]))
        own = owner if outer else strips.get("h%d" % (idx - len(outers)))

        def outer_frac(f, owner=owner):
            return strip_height(owner, f, flat / top)
        _, L = resample(lp["pts"], 8)
        n = max(32, min(2048, int(L * res / 256 * 1.5)))
        pts, _ = resample(lp["pts"], n)
        under = (flat / top) if outer else outer_frac
        hs = np.array([max(eps, strip_height(own, i / n, under) * top) for i in range(n)])
        rings.append((pts, hs))
    bpts = np.vstack([r[0] for r in rings])
    bh = np.concatenate([r[1] for r in rings])
    # inner points: on a grid, inside the shape, not too close to an outline
    inner = np.zeros((0, 2))
    if mask is not None:
        ys, xs = np.nonzero(mask[::GRID, ::GRID])
        cand = np.stack([xs * GRID + GRID / 2.0, ys * GRID + GRID / 2.0], 1)
        cand = cand[mask[np.clip(cand[:, 1].astype(int), 0, res - 1), np.clip(cand[:, 0].astype(int), 0, res - 1)]]
        if len(cand):
            near = np.full(len(cand), np.inf)
            for k in range(0, len(bpts), 1024):
                d2 = ((cand[:, None, :] - bpts[None, k:k + 1024, :]) ** 2).sum(-1)
                near = np.minimum(near, d2.min(1))
            inner = cand[near > (GRID * 0.75) ** 2]
    top_in = blend(inner, bpts, bh) + sample_paint(paint_top, inner) * top if len(inner) else np.zeros(0)
    top_in = np.maximum(top_in, eps)
    bot_in = -np.maximum(0.0, sample_paint(paint_bottom, inner)) * top if len(inner) else np.zeros(0)
    # one triangulation of the outline plus the inner points, used for the top and (reversed) the bottom
    allpts = np.vstack([bpts, inner]) if len(inner) else bpts
    edges = []
    base = 0
    for pts, _ in rings:
        n = len(pts)
        edges += [(base + i, base + (i + 1) % n) for i in range(n)]
        base += n
    vo, _, fo, orig_v, _, _ = geometry.delaunay_2d_cdt([Vector((float(x), float(y))) for x, y in allpts], edges, [], 0, 1e-6)
    keep = inside_triangles(fo, orig_v, edges)
    world = to_world(allpts, res, size, plane)
    nb = len(bpts)
    h_top = np.concatenate([bh, top_in])
    h_bot = np.concatenate([np.zeros(nb), bot_in])
    bm = bmesh.new()
    lo = [bm.verts.new(tuple(world[i] + nrm * h_bot[i])) for i in range(len(allpts))]
    hi = [bm.verts.new(tuple(world[i] + nrm * h_top[i])) for i in range(len(allpts))]
    base = 0
    for pts, _ in rings:
        n = len(pts)
        for i in range(n):
            a, b = base + i, base + (i + 1) % n
            bm.faces.new((lo[a], lo[b], hi[b], hi[a]))
        base += n
    for ids in keep:
        try:
            bm.faces.new([hi[i] for i in ids])
            bm.faces.new([lo[i] for i in reversed(ids)])
        except ValueError:
            pass
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    nf = len(bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return nf, len(outers), len(holes)


# ------------------------------------------------------------------ fewer faces (step 6)

def reduce_mesh(me, tol, quads):
    """the fewest faces that stay within `tol` metres of the built shape: Shape Reduce's simplifier (quadric error, every merge
    recorded) run on the whole canvas mesh, then the deepest checkpoint whose worst distance from the original is within tol.
    Shape Reduce stops at 10% of a part's faces; a canvas build starts far denser than it needs, so it may go down to 1%.
    quads: join the triangles into quads afterwards where they make flat, well-shaped pairs (Tidy's quad join), keeping
    sharp edges such as a rim. Returns (faces before, faces after)."""
    from . import shapereduce as sr
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    co = np.array([v.co[:] for v in bm.verts], dtype=float)
    tris = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    before = len(me.polygons)
    floor0 = sr.FLOOR
    sr.FLOOR = 0.01
    try:
        gen = sr._simplify(co, tris, set(), set())       # a long-op generator (it yields progress): run it to the end
        while True:
            try:
                next(gen)
            except StopIteration as done:
                merges, checks = done.value
                break
    finally:
        sr.FLOOR = floor0
    verts0 = sorted({v for t in tris for v in t})
    pre = sr._deviation_pre(co, tris, verts0, None)

    def worst(k):
        co1, t1 = sr._replay_positions(co, tris, merges, k)
        return sr._deviation(co, tris, co1, t1, verts0, pre=pre)[0]
    ks = [c[0] for c in checks]
    lo, hi = -1, len(ks) - 1                 # binary search: the deepest checkpoint still within tol
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if worst(ks[mid]) <= tol:
            lo = mid
        else:
            hi = mid - 1
    k = ks[lo] if lo >= 0 else 0
    co1, t1 = sr._replay_positions(co, tris, merges, k)
    bm = bmesh.new()
    used = sorted({v for t in t1 for v in t})
    vmap = {v: bm.verts.new(tuple(co1[v])) for v in used}
    for t in t1:
        try:
            bm.faces.new([vmap[v] for v in t])
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])      # the quad join compares normals: work them out first
    if quads:
        ang = np.radians(60.0)           # looser joins make more quads but badly shaped ones (worse for rigging)
        bmesh.ops.join_triangles(bm, faces=bm.faces[:], angle_face_threshold=ang, angle_shape_threshold=ang,
                                 cmp_seam=False, cmp_sharp=False, cmp_uvs=False, cmp_vcols=False, cmp_materials=False)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    return before, len(me.polygons)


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
    walls = p.get("walls") or {}
    use_walls = bool(walls.get("on"))
    if use_walls:
        top = float(walls.get("top", 1.0))
        flat = float(walls.get("flat", 0.3))
        if not (0.001 <= top <= 1000 and 0 <= flat <= 1000):
            raise RuntimeError("wall heights must be 0 to 1000 m (the strip's top above 0)")
        raw = [simplify(lp, 0.5) for lp in trace(mask)]
        raw = [lp for lp in raw if len(lp) >= 3 and abs(signed_area(lp)) >= 1.0]
        surf = p.get("surfaces") or {}
        n, outer, holes = build_walls(ob.data, raw, res, size, plane, walls, mask,
                                      decode_paint(surf.get("top"), res), decode_paint(surf.get("bottom"), res))
    else:
        n, outer, holes = build_mesh(ob.data, loops, res, size, plane)
    if n == 0:
        raise RuntimeError("the filled area is too thin to make faces")
    faces = p.get("faces") or {}
    reduced = ""
    if faces.get("reduce", False) or faces.get("quads", False):
        detail = float(faces.get("detail", 0.3))               # percent of the canvas size
        if not 0.01 <= detail <= 10:
            raise RuntimeError("Detail must be 0.01 to 10%")
        b4, n = reduce_mesh(ob.data, size * detail / 100.0, bool(faces.get("quads")))
        reduced = ", reduced from %d to %d %s (within %.1f mm)" % (b4, n, "faces, quads where they fit" if faces.get("quads") else "triangles",
                                                                     size * detail * 10)
    ob[SIG] = mesh_sig(ob.data)                  # after any reduce: the fingerprint is of the mesh as Build leaves it
    ob[PROP] = json.dumps({"version": 2, "name": name, "plane": plane, "size": size, "res": res,
                           "pieces": p.get("pieces", []), "walls": walls, "surfaces": p.get("surfaces") or {},
                           "faces": p.get("faces") or {}})
    return "built %r on the %s plane: %d outline%s%s, %d %s, %.2f m across%s" % (
        name, plane, outer, "" if outer == 1 else "s",
        (" with %d hole%s" % (holes, "" if holes == 1 else "s")) if holes else "", n, "faces" if use_walls else "triangles", size,
        (", with walls (flat parts %.2f m)" % float(walls.get("flat", 0.3))) if use_walls else "") + reduced


def op_get(p):
    """the page's data for a canvas built before (to load it back into the page), as a JSON string"""
    ob = bpy.data.objects.get(str(p.get("name", "")))
    if ob is None or PROP not in ob.keys():
        raise RuntimeError("no canvas called %r" % p.get("name"))
    return str(ob[PROP])


def _state():
    return {"names": sorted(o.name for o in canvas_objects())}


OPS.update({"canvas_build": op_build, "canvas_get": op_get, "canvas_outline": op_outline})
EXTRA_STATE["canvas"] = _state
core.NEEDS_NO_MESH.update({"canvas_build", "canvas_get", "canvas_outline"})
core.NO_UNDO.update({"canvas_get", "canvas_outline"})
core.QUIET_OPS.add("canvas_outline")         # the page asks for it after each change to the drawing
core.SLOW_OPS["canvas_build"] = "Building the canvas"
