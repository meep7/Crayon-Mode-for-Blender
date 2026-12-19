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


def inward_normals(pts, mask, res, span_px=6.0):
    """unit normals at each point of a loop, pointing into the shape (checked against the canvas pixels). span_px: how far along
    the loop the direction is averaged; the curved walls pass their inset distance, so the rim stays as smooth as it is far in"""
    # directions from a wide window, then averaged along the loop: the outline keeps small pixel steps (at 45 degrees most of
    # all), and a direction that swings at each step would kink an inset rim over itself
    seg = np.hypot(*(np.roll(pts, -1, axis=0) - pts).T).mean() + 1e-9
    w = int(min(len(pts) // 6, max(6, span_px / seg)))
    t = np.roll(pts, -w, axis=0) - np.roll(pts, w, axis=0)
    t = sum(np.roll(t, k, axis=0) for k in range(-w, w + 1))
    L = np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9
    nrm = np.stack([-t[:, 1], t[:, 0]], 1) / L
    if mask is None:
        return nrm
    q = pts + nrm * 1.5
    qi = np.clip(q.astype(int), 0, res - 1)
    inside = mask[qi[:, 1], qi[:, 0]]
    # a loop has the shape on the same side all the way round: decide that side once, by majority (single points at pixel
    # corners can read the wrong side and would fold the curved rim over itself)
    return nrm if inside.mean() >= 0.5 else -nrm


def inner_points(mask, bpts, res):
    """surface points every GRID px inside the shape, kept clear of the outline"""
    if mask is None:
        return np.zeros((0, 2))
    ys, xs = np.nonzero(mask[::GRID, ::GRID])
    cand = np.stack([xs * GRID + GRID / 2.0, ys * GRID + GRID / 2.0], 1)
    cand = cand[mask[np.clip(cand[:, 1].astype(int), 0, res - 1), np.clip(cand[:, 0].astype(int), 0, res - 1)]]
    if not len(cand):
        return np.zeros((0, 2))
    near = np.full(len(cand), np.inf)
    for k in range(0, len(bpts), 1024):
        d2 = ((cand[:, None, :] - bpts[None, k:k + 1024, :]) ** 2).sum(-1)
        near = np.minimum(near, d2.min(1))
    return cand[near > (GRID * 0.75) ** 2]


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
    # the wall shape (step 7): one profile for the walls, the inset (toward the inside of the shape, as a fraction of `depth`)
    # at each height from the bottom (0) to the top (1); the wall is built as rings at several heights following it
    shape = walls.get("shape") or {}
    prof = shape.get("profile")
    depth_px = float(shape.get("depth", 0.0)) / size * res
    apply_to = shape.get("apply", "all")
    curved = bool(prof) and depth_px > 0
    levels = 8 if curved else 1
    ts = np.linspace(0.0, 1.0, levels + 1)

    def prof_at(t):
        return float(np.interp(t, np.linspace(0.0, 1.0, len(prof)), prof)) if curved else 0.0
    level_pts = []                                     # per ring: [positions at each level], heights per level
    for idx, (pts, hs) in enumerate(rings):
        outer = idx < len(outers)
        uses = curved and (apply_to == "all" or (apply_to == "outer") == outer)
        inw = inward_normals(pts, mask, res, max(6.0, depth_px)) if uses else np.zeros_like(pts)
        level_pts.append([pts + inw * depth_px * prof_at(t) for t in ts])
    if curved:                       # deeper than the shape is wide: a rim turns inside out, or a hole's rim passes the outer one
        for j, t in enumerate(ts):
            bad = any(np.sign(signed_area(lv[j])) != np.sign(signed_area(rings[i][0])) for i, lv in enumerate(level_pts))
            for hi, h in enumerate(holes):
                own = level_pts[h["in"]][j]
                bad = bad or not all(_inside(q, own) for q in level_pts[len(outers) + hi][j][::max(1, len(level_pts[len(outers) + hi][j]) // 16)])
            if bad:
                raise RuntimeError("Curve depth %.2f m is too deep for this shape: the curved walls would cross each other. "
                                   "Lower Curve depth, or apply the shape to fewer walls." % float(shape.get("depth", 0)))
    bot_b = np.vstack([lv[0] for lv in level_pts])
    top_b = np.vstack([lv[-1] for lv in level_pts])
    bh = np.concatenate([r[1] for r in rings])
    edges = []
    base = 0
    for pts, _ in rings:
        n = len(pts)
        edges += [(base + i, base + (i + 1) % n) for i in range(n)]
        base += n
    top_inner = inner_points(mask, top_b, res)
    bot_inner = top_inner if not curved else inner_points(mask, bot_b, res)
    top_in = blend(top_inner, top_b, bh) + sample_paint(paint_top, top_inner) * top if len(top_inner) else np.zeros(0)
    top_in = np.maximum(top_in, eps)
    bot_in = -np.maximum(0.0, sample_paint(paint_bottom, bot_inner)) * top if len(bot_inner) else np.zeros(0)
    bm = bmesh.new()

    def vert(px, h):
        return bm.verts.new(tuple(to_world(np.asarray([px], dtype=float), res, size, plane)[0] + nrm * h))
    rv = []                                            # per ring, per level, per point: the wall's vertices
    for (pts, hs), lv in zip(rings, level_pts):
        rv.append([[vert(lv[j][i], hs[i] * ts[j]) for i in range(len(pts))] for j in range(levels + 1)])
    for ring in rv:
        n = len(ring[0])
        for j in range(levels):
            for i in range(n):
                k = (i + 1) % n
                bm.faces.new((ring[j][i], ring[j][k], ring[j + 1][k], ring[j + 1][i]))
    nb = len(bh)
    for level, inner, hin, flip in ((levels, top_inner, top_in, False), (0, bot_inner, bot_in, True)):
        bnd = top_b if level == levels else bot_b
        allpts = np.vstack([bnd, inner]) if len(inner) else bnd
        _, _, fo, orig_v, _, _ = geometry.delaunay_2d_cdt([Vector((float(x), float(y))) for x, y in allpts], edges, [], 0, 1e-6)
        if any(not o for o in orig_v[:len(allpts) + 1000]) and curved:
            bm.free()
            raise RuntimeError("Curve depth %.2f m is too deep for this shape: the curved walls would cross each other at the %s. "
                               "Lower Curve depth, or apply the shape to fewer walls." % (float(shape.get("depth", 0)),
                                                                                         "top" if level == levels else "bottom"))
        keep = inside_triangles(fo, orig_v, edges)
        bverts = [v for ring in rv for v in ring[level]]
        iverts = [vert(inner[i], hin[i]) for i in range(len(inner))]
        allv = bverts + iverts
        for ids in keep:
            try:
                bm.faces.new([allv[i] for i in (reversed(ids) if flip else ids)])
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


# ------------------------------------------------------------------ canvases on an existing model (step 9)

AXES = {   # plane: (u axis, v axis, outward normal): the canvas's right, its up, and the side the viewer looks from
    "top": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "front": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "side": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
}
LIFT = 0.0005           # m: built shapes sit this far off the model's surface, so the two don't flicker through each other


def _model(name):
    ob = bpy.data.objects.get(str(name or ""))
    if ob is None or ob.type != "MESH" or PROP in ob.keys():
        raise RuntimeError("no model called %r (pick a mesh that isn't a canvas)" % name)
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        mw = np.array(ob.matrix_world)
        co = np.array([v.co[:] for v in me.vertices], dtype=float)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        polys = [tuple(pl.vertices) for pl in me.polygons]
    finally:
        ev.to_mesh_clear()
    if not polys:
        raise RuntimeError("%r has no faces to draw on" % ob.name)
    return ob, co, BVHTree.FromPolygons(co.tolist(), polys)


def model_frame(co, plane):
    """the canvas square that fits the model seen from that side: its centre and size (10% margin)"""
    u, v, n = (np.asarray(a, dtype=float) for a in AXES[plane])
    pu, pv = co @ u, co @ v
    size = max(pu.max() - pu.min(), pv.max() - pv.min()) * 1.1 or 1.0
    centre = u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2 + n * float((co @ n).min())
    return centre, float(size)


def surface_at(tree, co, plane, centre, size, uv):
    """where a ray from outside the model, straight in from the canvas side, first meets it, for canvas-plane offsets uv (m);
    None where it misses"""
    u, v, n = (np.asarray(a, dtype=float) for a in AXES[plane])
    top = float((co @ n).max()) + 1.0
    from mathutils import Vector
    out = []
    for a, b in uv:
        o = centre + u * a + v * b
        o = o + n * (top - float(o @ n))
        hit = tree.ray_cast(Vector(o.tolist()), Vector((-n).tolist()))
        out.append(None if hit[0] is None else np.array(hit[0][:]))
    return out


def op_model_view(p):
    """the model seen from the canvas side, for the page's background: a shade per canvas pixel (0 = the model isn't there),
    and the frame (centre, size) the canvas takes on it"""
    plane = p.get("plane", "top")
    if plane not in PLANES:
        raise RuntimeError("unknown plane %r" % plane)
    res = int(p.get("res", 256))
    ob, co, tree = _model(p.get("name"))
    centre, size = model_frame(co, plane)
    u, v, n = (np.asarray(a, dtype=float) for a in AXES[plane])
    from mathutils import Vector
    top = float((co @ n).max()) + 1.0
    img = np.zeros((res, res), dtype=np.uint8)
    nv = Vector((-n).tolist())
    for y in range(res):
        b = (0.5 - (y + 0.5) / res) * size
        for x in range(res):
            a = ((x + 0.5) / res - 0.5) * size
            o = centre + u * a + v * b
            o = o + n * (top - float(o @ n))
            hit = tree.ray_cast(Vector(o.tolist()), nv)
            if hit[0] is not None:
                facing = abs(float(np.dot(np.array(hit[1][:]), n)))
                img[y, x] = int(60 + 190 * facing)
    return json.dumps({"name": ob.name, "plane": plane, "size": size, "centre": centre.tolist(), "res": res,
                       "img": base64.b64encode(zlib.compress(img.tobytes())).decode()})


def conform(me, model, plane, size, res):
    """move a canvas mesh built on the plane onto the model's surface: each point keeps its place on the canvas, its base goes to
    where a ray straight in from the canvas side meets the model, and its height above the canvas becomes height above the
    surface. Points over a gap in the model take the nearest surface point. Returns how many missed."""
    ob, co, tree = _model(model.get("name"))
    centre = np.asarray(model.get("centre"), dtype=float)
    u, v, n = (np.asarray(a, dtype=float) for a in AXES[plane])
    vs = np.array([vv.co[:] for vv in me.vertices], dtype=float)
    uv = np.stack([vs @ u, vs @ v], 1)
    h = vs @ n
    hits = surface_at(tree, co, plane, centre, size, uv.tolist())
    from mathutils import Vector
    missed = 0
    out = np.empty_like(vs)
    for i, (hp, (a, b)) in enumerate(zip(hits, uv)):
        if hp is None:
            missed += 1
            q = centre + u * a + v * b
            hp = np.array(tree.find_nearest(Vector(q.tolist()))[0][:])
        out[i] = hp + n * (h[i] + LIFT)
    me.vertices.foreach_set("co", out.ravel().astype(np.float32))
    me.update()
    return missed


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
    model = p.get("model") or None
    on_model = ""
    if model:
        missed = conform(ob.data, model, plane, size, res)
        on_model = " on %s%s" % (model.get("name"), (" (%d points over gaps went to the nearest surface)" % missed) if missed else "")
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
                           "faces": p.get("faces") or {}, "model": model})
    return "built %r on the %s plane: %d outline%s%s, %d %s, %.2f m across%s" % (
        name, plane, outer, "" if outer == 1 else "s",
        (" with %d hole%s" % (holes, "" if holes == 1 else "s")) if holes else "", n, "faces" if use_walls else "triangles", size,
        (", with walls (flat parts %.2f m)" % float(walls.get("flat", 0.3))) if use_walls else "") + on_model + reduced


def op_get(p):
    """the page's data for a canvas built before (to load it back into the page), as a JSON string"""
    ob = bpy.data.objects.get(str(p.get("name", "")))
    if ob is None or PROP not in ob.keys():
        raise RuntimeError("no canvas called %r" % p.get("name"))
    return str(ob[PROP])


def _state():
    return {"names": sorted(o.name for o in canvas_objects()),
            "models": sorted(o.name for o in bpy.data.objects if o.type == "MESH" and PROP not in o.keys())[:300]}


OPS.update({"canvas_build": op_build, "canvas_get": op_get, "canvas_outline": op_outline, "canvas_model_view": op_model_view})
EXTRA_STATE["canvas"] = _state
core.NEEDS_NO_MESH.update({"canvas_build", "canvas_get", "canvas_outline", "canvas_model_view"})
core.NO_UNDO.update({"canvas_get", "canvas_outline", "canvas_model_view"})
core.QUIET_OPS.add("canvas_outline")         # the page asks for it after each change to the drawing
core.SLOW_OPS["canvas_build"] = "Building the canvas"
