"""Shape Reduce (v1): fewer vertices in one part of the mesh, changing its shape as little as possible.

Pick a region (the faces selected in Blender, or a vertex group), press Analyse, then drag "Similarity" to choose how close to the original
the part must stay (99% = no point moves more than 1% of the part's size). The mesh shows the result straight away; Apply keeps it,
Cancel puts the mesh back exactly as it was. Plan: claude/crayon_shape_reduce_plan.md in the Purgatory Project.

How: the part is split into triangles and simplified all the way down once, always merging the pair of points whose merge changes the
surface least (quadric error). Every merge is recorded, and the similarity is measured at checkpoints on the way, which gives the curve
"faces left vs. similarity". Picking a similarity replays the first N merges from the untouched mesh.

Borders: where the part meets the rest of the mesh, or touches another piece lying against it, nothing moves (0%), so there are no
cracks. Open edges (nothing on the other side) may move within the same margin as everything else, but only along their own outline.
v1 measures the shape at rest; pose-aware scoring, joint protection and symmetry are v2.
"""

import heapq

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import core
from .core import EXTRA_OVERLAYS, OVERLAY, need_body

FLOOR = 0.10            # simplify down to 10% of the part's faces
CHECKPOINTS = 32        # similarity measured this many times on the way down
TOUCH = 0.001           # an open-border point closer than this share of the part's size to another piece counts as touching it
BOUNDARY_W = 4.0        # how strongly open borders keep their outline (weight of their side planes)
CORNER_DEG = 30.0      # an open outline turning more than this at a point is a corner and is kept
SHOW_AT = 0.02          # overlay: red = moved 2% of the part's size or more

S = {}                  # the current analysis (see op_analyse); empty when there is none


# ------------------------------------------------------------------ region and triangles
def _region_faces(ob, region):
    me = ob.data
    n = len(me.polygons)
    if region == "Selected faces":
        sel = np.zeros(n, dtype=bool)
        me.polygons.foreach_get("select", sel)
        faces = np.nonzero(sel)[0]
        if not len(faces):
            raise RuntimeError("no faces selected: select a part in Edit Mode (or pick a vertex group), then Analyse")
        return faces
    vg = ob.vertex_groups.get(region)
    if vg is None:
        raise RuntimeError("no vertex group named " + region)
    inside = np.zeros(len(me.vertices), dtype=bool)
    gi = vg.index
    for v in me.vertices:
        for g in v.groups:
            if g.group == gi and g.weight >= 0.5:
                inside[v.index] = True
    faces = [p.index for p in me.polygons if all(inside[i] for i in p.vertices)]
    if not faces:
        raise RuntimeError("vertex group %s has no faces with weight 0.5 or more" % region)
    return np.array(faces)


def _triangulated(me, faces):
    """bmesh of the mesh with the region's faces split into triangles (the same way every time). Vertex indices are unchanged."""
    bm = bmesh.new()
    bm.from_mesh(me)
    tag = bm.faces.layers.int.get("sr_region") or bm.faces.layers.int.new("sr_region")   # (adding a layer invalidates face refs: first)
    bm.faces.ensure_lookup_table()
    fs = [bm.faces[i] for i in faces]
    for f in bm.faces:
        f[tag] = 0
    for f in fs:
        f[tag] = 1
    bmesh.ops.triangulate(bm, faces=fs, quad_method="FIXED", ngon_method="EAR_CLIP")
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    return bm, tag


# ------------------------------------------------------------------ quadric error simplification
def _plane_q(a, b, c):
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n)
    if area2 < 1e-20:
        return None, 0.0
    n = n / area2
    p = np.append(n, -n.dot(a))
    return np.outer(p, p) * (area2 * 0.5), area2


def _simplify(co, tris, locked, border_edges, mfac=None, mp=None, ax=0):
    """co: (n,3) positions; tris: list of [a,b,c] (region triangles, mesh vertex indices); locked: set of vertices that never move;
    border_edges: set of open-border edges (a<b). Returns the merges [(keep, gone, position)] and checkpoints [(merges, faces left)]."""
    co = co.copy()
    Q = {}
    vt = {}                         # vertex -> set of triangle ids
    T = [list(t) for t in tris]
    alive = [True] * len(T)
    for ti, (a, b, c) in enumerate(T):
        q, _ = _plane_q(co[a], co[b], co[c])
        if q is not None and mfac is not None:          # detail map: moving the surface here costs (1 / allowed movement)^2 more
            q = q / float(np.mean(mfac[[a, b, c]])) ** 2
        for v in (a, b, c):
            vt.setdefault(v, set()).add(ti)
            if q is not None:
                Q[v] = Q.get(v, 0) + q
    on_border = set()
    for (a, b) in border_edges:     # side planes keep an open outline where it is
        on_border.update((a, b))
        tri = next(iter(vt[a] & vt[b]))
        a_, b_, c_ = T[tri]
        n = np.cross(co[b_] - co[a_], co[c_] - co[a_])
        side = np.cross(co[b] - co[a], n)
        ln = np.linalg.norm(side)
        if ln < 1e-20:
            continue
        side /= ln
        p = np.append(side, -side.dot(co[a]))
        w = BOUNDARY_W * float(np.sum((co[b] - co[a]) ** 2))
        if mfac is not None:
            w /= float((mfac[a] + mfac[b]) * 0.5) ** 2
        for v in (a, b):
            Q[v] = Q.get(v, 0) + np.outer(p, p) * w
    for v in vt:
        Q.setdefault(v, np.zeros((4, 4)))

    def qcost(q, x):                                    # x^T Q x for the point (x, 1), without building 4-vectors
        a, b, c = float(x[0]), float(x[1]), float(x[2])
        return (q[0, 0] * a * a + q[1, 1] * b * b + q[2, 2] * c * c + 2.0 * (q[0, 1] * a * b + q[0, 2] * a * c + q[1, 2] * b * c)
                + 2.0 * (q[0, 3] * a + q[1, 3] * b + q[2, 3] * c) + q[3, 3])

    def best(u, v):
        if u in on_border and v in on_border and (min(u, v), max(u, v)) not in border_edges:
            return None             # two outline points across the surface: would cut the outline short
        q = Q[u] + Q[v]
        if u in on_border and v not in on_border:
            cands = [co[u]]         # an inside point slides onto the outline, never the other way
        elif v in on_border and u not in on_border:
            cands = [co[v]]
        else:
            mid = (co[u] + co[v]) * 0.5
            cands = [co[u], co[v], mid]
            A = q[:3, :3]
            det = float(np.linalg.det(A))
            if abs(det) > 1e-12:
                x = np.linalg.solve(A, -q[:3, 3])
                dx = x - mid
                du = co[u] - co[v]
                if float(dx @ dx) < 4.0 * float(du @ du):
                    cands.append(x)
        costs = [qcost(q, x) for x in cands]
        i = min(range(len(costs)), key=costs.__getitem__)
        return max(costs[i], 0.0), np.array(cands[i])

    cl = [tuple(map(float, p)) for p in co]     # the same positions as plain floats (fast to read in ok())
    heap = []
    stamp = {}

    def push(u, v):
        key = (min(u, v), max(u, v))
        if u in locked or v in locked:
            return
        stamp[key] = stamp.get(key, 0) + 1     # (first: an older entry for this pair is stale even if the pair is no longer allowed)
        r = best(*key)
        if r is None:
            return
        heapq.heappush(heap, (r[0], key, stamp[key], r[1]))

    edges = set()
    for a, b, c in T:
        for e in ((a, b), (b, c), (c, a)):
            edges.add((min(e), max(e)))
    for u, v in edges:
        push(u, v)

    faces_left = len(T)
    floor = max(4, int(len(T) * FLOOR))
    targets = list(np.linspace(len(T), floor, CHECKPOINTS + 1)[1:])
    merges = []
    checks = [(0, faces_left)]

    def ok(u, v, x):
        shared = vt[u] & vt[v]
        nu = {w for t in vt[u] for w in T[t]} - {u}
        nv = {w for t in vt[v] for w in T[t]} - {v}
        if len(nu & nv) != len(shared):       # link condition: merging would pinch the surface
            return False
        xx, xy, xz = float(x[0]), float(x[1]), float(x[2])
        for w in (u, v):
            for t in vt[w] - shared:
                tri = T[t]
                i = tri.index(w)
                p = [cl[tri[0]], cl[tri[1]], cl[tri[2]]]
                ax_, ay_, az_ = p[0]; bx_, by_, bz_ = p[1]; cx_, cy_, cz_ = p[2]
                n0 = ((by_ - ay_) * (cz_ - az_) - (bz_ - az_) * (cy_ - ay_), (bz_ - az_) * (cx_ - ax_) - (bx_ - ax_) * (cz_ - az_),
                      (bx_ - ax_) * (cy_ - ay_) - (by_ - ay_) * (cx_ - ax_))
                p[i] = (xx, xy, xz)
                ax_, ay_, az_ = p[0]; bx_, by_, bz_ = p[1]; cx_, cy_, cz_ = p[2]
                n1 = ((by_ - ay_) * (cz_ - az_) - (bz_ - az_) * (cy_ - ay_), (bz_ - az_) * (cx_ - ax_) - (bx_ - ax_) * (cz_ - az_),
                      (bx_ - ax_) * (cy_ - ay_) - (by_ - ay_) * (cx_ - ax_))
                l0 = (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]) ** 0.5
                l1 = (n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]) ** 0.5
                if l1 < 1e-14 or n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] <= 0.2 * l0 * l1:
                    return False             # the triangle would flip or fold
        return True

    fl = [faces_left]

    def merge(keep, gone, x):
        for t in vt[keep] & vt[gone]:
            alive[t] = False
            fl[0] -= 1
            for w in T[t]:
                if w not in (keep, gone):
                    vt[w].discard(t)
        for t in vt[gone] - vt[keep]:
            T[t][T[t].index(gone)] = keep
            vt[keep].add(t)
        vt[keep] = {t for t in vt[keep] if alive[t]}
        del vt[gone]
        co[keep] = x
        cl[keep] = (float(x[0]), float(x[1]), float(x[2]))
        Q[keep] = Q[keep] + Q[gone]
        if gone in on_border:
            on_border.add(keep)
            for e in list(border_edges):
                if gone in e:
                    other = e[0] if e[1] == gone else e[1]
                    border_edges.discard(e)
                    if other != keep:
                        border_edges.add((min(other, keep), max(other, keep)))
        merges.append((keep, gone, np.array(x, dtype=float).copy()))

    def roles(u, v):
        return (v, u) if (u in on_border and v not in on_border) else (u, v)

    def on_mid(x):
        x = np.array(x, dtype=float).copy()
        x[ax] = 0.0
        return x

    def flip(x):
        x = np.array(x, dtype=float).copy()
        x[ax] *= -1.0
        return x

    f_start, steps = fl[0], 0
    while heap and fl[0] > floor:
        steps += 1
        if steps % 300 == 0:
            yield 0.65 * (f_start - fl[0]) / max(f_start - floor, 1), "simplifying: %s of %s faces left" % (format(fl[0], ","), format(f_start, ","))
        cost, (u, v), st, x = heapq.heappop(heap)
        if stamp.get((u, v)) != st or u not in vt or v not in vt:
            continue
        if mp is None:                                          # plain
            if not ok(u, v, x):
                continue
            keep, gone = roles(u, v)
            merge(keep, gone, x)
            touched = [keep]
        else:                                                   # symmetric: the same merge on the mirrored pair, the middle stays put
            mu, mv = mp[u], mp[v]
            if (mu == u and mv == v) or mu == v:                # along the middle, or straight across it: one merge, onto the middle
                x = on_mid(x)
                if not ok(u, v, x):
                    continue
                keep, gone = roles(u, v)
                merge(keep, gone, x)
                mp[keep] = keep
                mp.pop(gone, None)
                touched = [keep]
            else:
                if mu == u or mv == v:                          # one end on the middle: keep that end, on the middle
                    keep, gone = (u, v) if mu == u else (v, u)
                    x = on_mid(x)
                    k2, g2, x2 = keep, mp[gone], x
                else:
                    keep, gone = roles(u, v)
                    k2, g2, x2 = mp[keep], mp[gone], flip(x)
                if k2 in locked or g2 in locked or g2 not in vt or k2 not in vt or not (vt[k2] & vt[g2]):
                    continue
                if not ok(keep, gone, x) or not ok(k2, g2, x2):
                    continue
                merge(keep, gone, x)
                if g2 not in vt or k2 not in vt or not (vt[k2] & vt[g2]):
                    touched = [keep]                            # (cannot happen for a symmetric mesh; keeps going if it does)
                else:
                    merge(k2, g2, x2)
                    touched = [keep, k2]
                mp.pop(gone, None)
                mp.pop(g2, None)
        for a in touched:
            nb = {w for t in vt.get(a, ()) for w in T[t]} - {a}
            for w in nb:
                push(a, w)
        while targets and fl[0] <= targets[0]:
            targets.pop(0)
            checks.append((len(merges), fl[0]))
    faces_left = fl[0]
    if checks[-1][0] != len(merges):
        checks.append((len(merges), faces_left))
    return merges, checks


def _replay_positions(co, tris, merges, k):
    """positions and alive triangles after the first k merges (numbers only, for measuring)"""
    co = co.copy()
    rep = np.arange(len(co))
    for keep, gone, x in merges[:k]:
        rep[gone] = keep
        co[keep] = x
    def root(i):
        while rep[i] != i:
            i = rep[i]
        return i
    out = []
    for a, b, c in tris:
        t = (root(a), root(b), root(c))
        if len(set(t)) == 3:
            out.append(t)
    return co, out


def _deviation(co0, tris0, co1, tris1, verts0, mfac=None, pre=None):
    """worst and average distance between the original part and the reduced one (both ways). With a detail map (mfac = allowed
    movement per vertex, as a multiple of the margin) each distance is divided by the allowed movement where it is measured.
    Returns (worst, average, plain worst). `pre` holds what doesn't change between checkpoints (see _deviation_pre)."""
    pre = pre or _deviation_pre(co0, tris0, verts0, mfac)
    b0 = pre["b0"]
    used1 = sorted({v for t in tris1 for v in t})
    b1 = BVHTree.FromPolygons(co1.tolist(), [tuple(t) for t in tris1])
    fn1 = b1.find_nearest
    d1 = [fn1(p) for p in pre["probe"]]                 # original points and triangle centres to the reduced surface
    da = np.fromiter(((h[3] if h[0] is not None else 0.0) for h in d1), dtype=float, count=len(d1))
    fn0 = b0.find_nearest
    h0 = [fn0(p) for p in co1[used1].tolist()]          # reduced points back to the original surface
    db = np.fromiter(((h[3] if h[0] is not None else 0.0) for h in h0), dtype=float, count=len(h0))
    if mfac is None:
        d = np.concatenate([da, db])
        return float(d.max()) if len(d) else 0.0, float(d.mean()) if len(d) else 0.0, float(d.max()) if len(d) else 0.0
    tri_m = pre["tri_m"]
    mb = np.fromiter(((tri_m[h[2]] if h[0] is not None else 1.0) for h in h0), dtype=float, count=len(h0))
    d = np.concatenate([da, db])
    w = d / np.concatenate([pre["probe_m"], mb])
    return float(w.max()), float(w.mean()), float(d.max())


def _deviation_pre(co0, tris0, verts0, mfac):
    """the original part's surface, the points measured from it, and the allowed movement at each (built once per analysis)"""
    T0 = np.asarray(tris0, dtype=np.int64)
    cent = co0[T0].mean(axis=1)
    probe = np.concatenate([co0[np.asarray(verts0, dtype=np.int64)], cent])
    out = {"b0": BVHTree.FromPolygons(co0.tolist(), [tuple(t) for t in tris0]), "probe": probe.tolist()}
    if mfac is not None:
        tri_m = mfac[T0].mean(axis=1)
        out["tri_m"] = tri_m.tolist()
        out["probe_m"] = np.concatenate([mfac[np.asarray(verts0, dtype=np.int64)], tri_m])
    return out


# ------------------------------------------------------------------ commands
def _restore(ob):
    bm = bmesh.new()
    bm.from_mesh(S["orig"])
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _replay_mesh(ob, k):
    core.run_sync(_replay_steps(ob, k))


def _replay_steps(ob, k):
    """put the original back, then apply the first k merges to it in Blender (weights carried over).
    The merges are worked out first (which points end up together, where, and the average of their weights), then welded in one go:
    one weld per merge took 88 s on the whole Deosin."""
    me = ob.data
    yield 0.0, "building the preview: reading the mesh..."
    bm, _tag = _triangulated(S["orig"], S["faces"])
    dl = bm.verts.layers.deform.active
    vs = list(bm.verts)
    parent = {}
    pos = {}
    for n_done, (keep, gone, x) in enumerate(S["merges"][:k]):
        parent[gone] = keep
        pos[keep] = x
    def root(i):
        r = i
        while r in parent:
            r = parent[r]
        while i in parent and parent[i] != r:          # shorten the path for next time
            parent[i], i = r, parent[i]
        return r
    members = {}
    for g in parent:
        members.setdefault(root(g), []).append(g)
    for r, ms in members.items():
        if r not in ms:
            ms.append(r)
    yield 0.4, "building the preview: carrying weights over (%s groups of points)..." % format(len(members), ",")
    if dl is not None:
        for r, ms in members.items():                   # the merged point gets the average of its points' weights
            mix = {}
            for m in ms:
                for g, w in vs[m][dl].items():
                    mix[g] = mix.get(g, 0.0) + w
            d = vs[r][dl]
            for g in list(d.keys()):
                del d[g]
            n = float(len(ms))
            for g, w in mix.items():
                d[g] = w / n
    yield 0.7, "building the preview: welding %s points..." % format(len(parent), ",")
    tm = {vs[g]: vs[root(g)] for g in parent}
    for r in members:
        vs[r].co = pos.get(r, vs[r].co)
    if tm:
        bmesh.ops.weld_verts(bm, targetmap=tm)
    bm.to_mesh(me)
    bm.free()
    me.update()


def _summary():
    rows = S["curve"]
    f0 = rows[0][1]
    bend = S.get("bend")
    parts = []
    for target in (0.99, 0.98, 0.95, 0.90):
        i = _pick_index(target)
        parts.append("%d%%: %d faces" % (round(target * 100), rows[i][1]))
    txt = "%s: %d faces%s. %s." % (S["region"], f0, " (similarity weighted by the detail map)" if S.get("detail") else "", ", ".join(parts))
    if bend is not None:
        txt += " Best trade (where it bends): %.1f%% similar at %d faces." % (rows[bend][2] * 100, rows[bend][1])
    return txt


def _pick_index(target):
    """the deepest checkpoint such that it and every one before it are at least `target` similar"""
    i = 0
    for j, row in enumerate(S["curve"]):
        if row[2] + 1e-9 < target:
            break
        i = j
    return i


def op_analyse(p):
    """Analyse, run to the end (scripts and tests; the page runs analyse_steps in slices with a progress bar)"""
    return core.run_sync(analyse_steps(p))


def analyse_steps(p):
    yield None, "reading the part..."
    ob = need_body()
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    me = ob.data
    if me.shape_keys is not None:
        raise RuntimeError("this mesh has shape keys (sliders, fat / muscle): apply or remove them first (Body shape > Apply to mesh), "
                           "reduce, then rebuild the sliders")
    if S:
        op_cancel()
    region = p.get("region") or "Selected faces"
    faces = _region_faces(ob, region)
    bm, tag = _triangulated(me, faces)
    co = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    tris = [[v.index for v in f.verts] for f in bm.faces if f[tag] == 1]
    in_region = set(v for t in tris for v in t)
    locked = set()
    border_edges = set()
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        if a not in in_region and b not in in_region:
            continue
        lf = e.link_faces
        inside = [f for f in lf if f[tag] == 1]
        if len(lf) > 2:
            locked.update((a, b))                       # a non-manifold edge: leave it alone
        elif len(lf) == 2 and len(inside) == 1:
            locked.update((a, b))                       # shared with the rest of the mesh: 0% movement
        elif len(lf) == 1 and inside:
            border_edges.add((min(a, b), max(a, b)))    # an open edge: may move within the margin
    for v in bm.verts:                                  # points also used by faces outside the part
        if v.index in in_region and any(f[tag] != 1 for f in v.link_faces):
            locked.add(v.index)
    lo, hi = co[list(in_region)].min(axis=0), co[list(in_region)].max(axis=0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    others = [[v.index for v in f.verts] for f in bm.faces if f[tag] != 1]
    if others:                                          # open-border points lying against another piece count as shared
        bo = BVHTree.FromPolygons([tuple(c) for c in co], others)
        for a, b in list(border_edges):
            for v in (a, b):
                hit = bo.find_nearest(co[v])
                if hit[0] is not None and hit[3] < TOUCH * diag:
                    locked.add(v)
        border_edges = {e for e in border_edges if not (e[0] in locked and e[1] in locked)}
    ends = {}                                           # open-outline corners and ends stay put: cutting a corner moves the outline
    for a, b in border_edges:
        ends.setdefault(a, []).append(b)
        ends.setdefault(b, []).append(a)
    for v, nb in ends.items():
        if len(nb) != 2:
            locked.add(v)
            continue
        d1, d2 = co[v] - co[nb[0]], co[nb[1]] - co[v]
        if np.dot(d1, d2) < np.cos(np.radians(CORNER_DEG)) * np.linalg.norm(d1) * np.linalg.norm(d2):
            locked.add(v)
    bm.free()
    mfac = None
    used_detail = False
    if p.get("use_detail", True):
        from . import detailmap
        dvals = detailmap.read(ob)
        if dvals is not None:
            mfac = detailmap.factor(dvals, float(p.get("detail_strength", 1.0)))
            used_detail = True
    mp, sym_note = None, ""
    co_s = co                                                   # what the simplifier works on (middle points snapped in symmetric mode)
    if p.get("symmetric", True):
        from . import symmetry, symrepair
        ax = symmetry.pick_axis(co)
        mate, middle, _d = symrepair.pairs(co, ax, 0.002 * diag)
        reg = sorted(in_region)
        bad = [v for v in reg if mate[v] < 0 or (mate[v] != v and mate[v] not in in_region) or (mate[v] in locked) != (v in locked)]
        if bad:
            sym_note = " (not symmetric: %d points have no mirror partner in the part, so left and right are reduced separately; Symmetry > Check / Rebuild fixes that)" % len(bad)
            core.log("Shape Reduce: %d points of %s have no mirror partner: reducing without the symmetric mode" % (len(bad), region), "slow")
        else:
            mp = {v: int(mate[v]) for v in reg}
            co_s = co.copy()
            for v in reg:                                       # middle points exactly on the middle, so every merge there stays on it
                if mate[v] == v:
                    co_s[v, ax] = 0.0
            sym_note = " (symmetric: left and right reduced together)"
    else:
        ax = 0
    merges, checks = yield from _simplify(co_s, tris, locked, set(border_edges), mfac, mp, ax)
    verts0 = sorted(in_region)
    curve = []
    pre = _deviation_pre(co, tris, verts0, mfac)
    T0 = np.asarray(tris, dtype=np.int64)
    rp = np.arange(len(co))                                 # merges applied so far, kept from one checkpoint to the next
    co_r = co.copy()
    done = 0
    for ci, (k, nf) in enumerate(checks):
        yield 0.65 + 0.35 * ci / max(len(checks), 1), "measuring similarity: checkpoint %d of %d" % (ci + 1, len(checks))
        if k == 0:
            curve.append((0, nf, 1.0, 0.0, 0.0, 1.0))
            continue
        for keep, gone, x in merges[done:k]:
            rp[gone] = keep
            co_r[keep] = x
        done = k
        while True:                                          # every point straight to the point it ended up in
            nxt = rp[rp]
            if np.array_equal(nxt, rp):
                break
            rp = nxt
        T1 = rp[T0]
        live = (T1[:, 0] != T1[:, 1]) & (T1[:, 1] != T1[:, 2]) & (T1[:, 0] != T1[:, 2])
        co1, tris1 = co_r, T1[live].tolist()
        worst, avg, plain = _deviation(co, tris, co1, tris1, verts0, mfac, pre)
        curve.append((k, nf, 1.0 - worst / diag, worst / diag, avg / diag, 1.0 - plain / diag))
    orig = me.copy()
    orig.use_fake_user = False
    S.clear()
    S.update({"ob": ob.name, "orig": orig, "faces": faces, "merges": merges, "curve": curve, "diag": diag, "region": region,
              "picked": 0, "locked": len(locked), "co0": co, "tris0": tris, "detail": used_detail, "sym_note": sym_note})
    S["bend"] = _bend()
    return _summary() + sym_note


def _bend():
    """the checkpoint after which each removed face starts costing much more shape (the elbow of the curve)"""
    c = S["curve"]
    if len(c) < 4:
        return None
    f0 = c[0][1]
    x = np.array([(f0 - r[1]) / max(f0, 1) for r in c])
    y = np.array([r[3] for r in c])
    if y.max() <= 0:
        return len(c) - 1
    y = y / y.max()
    return int(np.argmax(x - y))                        # farthest above the straight line from start to end


def _need_analysis():
    if not S:
        raise RuntimeError("press Analyse first")
    ob = bpy.data.objects.get(S["ob"])
    if ob is None:
        S.clear()
        raise RuntimeError("the mesh that was analysed is gone: Analyse again")
    return ob


def op_pick(p):
    return core.run_sync(pick_steps(p))


def pick_steps(p):
    ob = _need_analysis()
    if "faces" in p and p.get("faces") is not None:
        want = int(p["faces"])
        i = min(range(len(S["curve"])), key=lambda j: abs(S["curve"][j][1] - want))
    elif p.get("bend") and S.get("bend") is not None:
        i = S["bend"]
    else:
        i = _pick_index(float(p.get("similarity", 0.99)))
    k, nf, sim, worst, avg, plain = S["curve"][i]
    yield from _replay_steps(ob, k)
    S["picked"] = i
    OVERLAY["mode"] = "shape_reduce"
    if S.get("detail"):
        return ("preview: %d of %d faces (%.0f%% fewer), %.2f%% similar weighted by the detail map (plain: %.2f%%; worst %.2f%% of what "
                "each area may move). Apply to keep it." % (nf, S["curve"][0][1], 100.0 * (1 - nf / max(S["curve"][0][1], 1)), sim * 100, plain * 100, worst * 100))
    return "preview: %d of %d faces (%.0f%% fewer), %.2f%% similar (worst %.2f%%, average %.3f%% of the part's size). Apply to keep it." % (
        nf, S["curve"][0][1], 100.0 * (1 - nf / max(S["curve"][0][1], 1)), sim * 100, worst * 100, avg * 100)


def op_apply(_p=None):
    ob = _need_analysis()
    if S["picked"] == 0:
        raise RuntimeError("nothing to apply: pick a similarity below 100% first")
    nf = S["curve"][S["picked"]][1]
    f0 = S["curve"][0][1]
    orig = S["orig"]
    S.clear()
    bpy.data.meshes.remove(orig)
    if OVERLAY["mode"] == "shape_reduce":
        OVERLAY["mode"] = "none"
    msg = "applied: the part of %s now has %d faces in place of %d" % (ob.name, nf, f0)
    try:
        from . import weights
        weights.op_normalize({})
        weights.op_limit({"max": 4})
        msg += "; weights normalized and limited to 4 bones"
    except Exception as ex:                             # a mesh with no skin weights
        msg += " (weights not touched: %s)" % ex
    return msg


def op_cancel(_p=None):
    if not S:
        return "nothing to cancel"
    ob = bpy.data.objects.get(S["ob"])
    if ob is not None:
        _restore(ob)
    bpy.data.meshes.remove(S["orig"])
    S.clear()
    if OVERLAY["mode"] == "shape_reduce":
        OVERLAY["mode"] = "none"
    return "cancelled: the mesh is back as it was"


# ------------------------------------------------------------------ overlay: how far each point moved
def _heat(ob, rest, posed, tris):
    if not S or ob.name != S["ob"]:
        return np.zeros(len(rest))
    b0 = S.get("bvh0")
    if b0 is None:
        b0 = S["bvh0"] = BVHTree.FromPolygons([tuple(p) for p in S["co0"]], [tuple(t) for t in S["tris0"]])
    out = np.zeros(len(rest))
    lim = SHOW_AT * S["diag"]
    for i, p in enumerate(rest):
        hit = b0.find_nearest(p, lim * 4)
        if hit[0] is not None:
            out[i] = min(hit[3] / lim, 1.0)
    return out


EXTRA_OVERLAYS["shape_reduce"] = {"build": _heat, "label": lambda: "shape reduce: blue = unchanged, red = moved %d%% of the part's size or more" % round(SHOW_AT * 100)}


# ------------------------------------------------------------------ in the page: a tool card
def _regions():
    names = ["Selected faces"]
    try:
        ob = core.body()
    except AttributeError:          # while Blender enables the add-on, bpy.data is off limits ('_RestrictData'): groups come later
        ob = None
    if ob is not None:
        names += [g.name for g in ob.vertex_groups if not g.name.startswith("crayon_")]   # (Crayon's own groups aren't body parts)
    return names


def _run(p):
    if p.get("cancel"):
        return op_cancel()
    if p.get("apply"):
        return op_apply()
    if p.get("analyse") or not S:
        return _card_analyse({"region": p.get("region"), "use_detail": p.get("use_detail", True), "symmetric": p.get("symmetric", True),
                              "detail_strength": p.get("detail_strength", 1.0)})
    if p.get("bend"):
        return pick_steps({"bend": True})
    return pick_steps({"similarity": float(p.get("similarity", 99)) / 100.0})


def _card_analyse(p):
    r = yield from analyse_steps(p)
    return r + " Drag Similarity to preview."


def _card():
    return [   # (the part list starts with only "Selected faces"; _refresh_card adds the mesh's groups once Blender is running)
        {"name": "region", "type": "choice", "label": "Part", "options": ["Selected faces"], "default": "Selected faces"},
        {"name": "symmetric", "type": "bool", "label": "Keep left and right matched", "default": True},
        {"name": "use_detail", "type": "bool", "label": "Use detail map", "default": True},
        {"name": "detail_strength", "type": "float", "label": "How much the map counts", "min": 0.0, "max": 1.0, "step": 0.05, "default": 1.0},
        {"name": "analyse", "type": "button", "label": "Analyse"},
        {"name": "similarity", "type": "float", "label": "Similarity %", "min": 80.0, "max": 100.0, "step": 0.1, "default": 99.0, "live": True},
        {"name": "bend", "type": "button", "label": "Best trade"},
        {"name": "apply", "type": "button", "label": "Apply"},
        {"name": "cancel", "type": "button", "label": "Cancel"},
    ]


def _refresh_card():
    t = core.TOOLS.get("shape_reduce")
    if t is not None:
        opts = _regions()
        if t["params"][0]["options"] != opts:
            t["params"][0]["options"] = opts


def _sr_state():
    if not S:
        return {"on": False}
    rows = [[int(r[1]), round(float(r[2]), 5), round(float(r[5]), 5)] for r in S["curve"]]
    return {"on": True, "rows": rows, "picked": S.get("picked", 0), "bend": S.get("bend"), "region": S.get("region"), "detail": bool(S.get("detail"))}


core.EXTRA_STATE["sreduce"] = _sr_state


def _register_card():
    core.register_tool("shape_reduce", "Shape Reduce", _run, _card(),
                       "Fewer vertices in one part, keeping its shape. Pick a part, Analyse, drag Similarity (99% = nothing moves more than "
                       "1% of the part's size), then Apply or Cancel. Borders shared with the rest of the mesh never move. Needs no shape keys.")


_register_card()
core.TOOLS_RELOAD_HOOKS.append(_register_card)     # reloading the tools folder clears the tool list
core.TICKERS.append(_refresh_card)
core.OPS.update({"sr_analyse": analyse_steps, "sr_pick": pick_steps, "sr_apply": op_apply, "sr_cancel": op_cancel})


def _on_unload():
    if S:
        try:
            op_cancel()
        except Exception:
            S.clear()


core.UNLOAD_HOOKS.append(_on_unload)
