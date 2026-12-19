"""Weight copy: carry the body's skin weights onto another mesh (armour, clothes, hair, a second character).

Robust skin weight transfer (Rinat Abdrashitov, Kim Raichstat, Jared Monsen, David Hill: "Robust Skin Weights Transfer via
Weight Inpainting", SIGGRAPH Asia 2023 Technical Communications), in two steps:
  1. matching    each target point takes the weights of the closest point of the body's surface (interpolated across its
                 triangle), but only when that point is near (under a distance: 5% of the body's height by default) and faces
                 the same way (normals less than 30 degrees apart by default)
  2. inpainting  the points that found no match (armpits, between the legs, a cape away from the body) get weights from a smooth
                 solve over the target mesh, the matched points held fixed. The energy is the paper's: Q = -L + L M^-1 L, built
                 from the cotangent Laplacian L (twice libigl's cotmatrix, as the reference code) and the lumped mass matrix M
then optional smoothing passes over the inpainted points only, normalized to 1 and limited to the largest influences (4 by
default: what Godot's skinning uses).

Solved with NumPy only: Blender's Python has no SciPy, so the system is solved by a Jacobi-preconditioned conjugate gradient,
on the unknown points and the two rings of points around them (all Q needs), not the whole mesh.

A part of the target with no matched point at all (a loose cape, a separate piece far from the body) would have nothing to
inpaint from, so its points nearest the body (the nearest 10%) are seeded with the weights of the closest body point; the rest
of that part is inpainted from them. Seeded points count as inpainted, not matched.

Preview computes everything and shows it (matched points green, inpainted orange, drawn over the mirror; the body is coloured
red where the matched points took their weights from); nothing is written. Apply writes the target's vertex groups (one per
deforming bone) and adds an Armature modifier if it has none: one undo step. Cancel drops the preview.

Matching, inpainting and smoothing follow the paper's reference code, https://github.com/rin-23/RobustSkinWeightsTransferCode,
re-written here for Blender and NumPy. Its licence:

    MIT License

    Copyright (c) 2024 Rinat Abdrashitov

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

The rest of Crayon Mode is GPL-3.0-or-later; this file is too, with the notice above kept for the parts that follow that code.
"""
import time

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import core
from .core import EXTRA_GET, EXTRA_OVERLAYS, EXTRA_STATE, OVERLAY

NONE = "(no other mesh)"
DEFAULTS = {"distance": 5.0, "angle": 30.0, "max_bones": 4, "smooth": 2}
SEED_SHARE = 0.10              # a part with no match: its nearest 10% of points (at least 3) are seeded from the body
CG_TOL = 1e-6                  # conjugate gradient: stop when every column's residual is this small next to its start
CG_MAX = 4000                  # ... or after this many steps (the result is used as it stands, and the log says so)
VIEW_MAX = 15000               # at most this many points are sent to the page for the preview colours

S = {}                         # the preview: what Apply writes (nothing is written before Apply)
VIEW = {"ver": 0, "bytes": b""}


# ------------------------------------------------------------------ mesh helpers
def _world(ob, P):
    M = np.array(ob.matrix_world, dtype=np.float64)
    return np.asarray(P, dtype=np.float64) @ M[:3, :3].T + M[:3, 3]


def _coords(me):
    P = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", P)
    return P.reshape(-1, 3)


def _tris(me):
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", T)
    return T.reshape(-1, 3).astype(np.int64)


def _edges(me):
    E = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", E)
    return E.reshape(-1, 2).astype(np.int64)


def _scatter(idx, vals, n):
    """sum of vals (rows) at idx: a fast np.add.at"""
    if vals.ndim == 1:
        return np.bincount(idx, weights=vals, minlength=n)
    return np.stack([np.bincount(idx, weights=vals[:, k], minlength=n) for k in range(vals.shape[1])], axis=1)


def _vertex_normals(P, T):
    """area-weighted vertex normals (from the positions given, so shape keys and the object's scale are included)"""
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = sum(_scatter(T[:, k], fn, len(P)) for k in range(3))
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-20)[:, None]


def _neighbour_avg(E, W, n):
    """average of each point's neighbours (edges), and how many it has"""
    s = _scatter(E[:, 0], W[E[:, 1]], n) + _scatter(E[:, 1], W[E[:, 0]], n)
    c = np.bincount(E[:, 0], minlength=n) + np.bincount(E[:, 1], minlength=n)
    return s / np.maximum(c, 1)[:, None], c


def _components(E, n):
    """connected parts: a label per point (the smallest point index in its part)"""
    lab = np.arange(n)
    if len(E) == 0:
        return lab
    while True:
        m = np.minimum(lab[E[:, 0]], lab[E[:, 1]])
        new = lab.copy()
        np.minimum.at(new, E[:, 0], m)
        np.minimum.at(new, E[:, 1], m)
        new = new[new]                                  # jump to the label's own label: few rounds even on long chains
        if np.array_equal(new, lab):
            return lab
        lab = new


# ------------------------------------------------------------------ sparse matrices with NumPy (no SciPy in Blender)
class _Sparse:
    """rows x cols matrix from (row, col, value) triplets, duplicates summed; only what the solve needs: A @ X"""

    def __init__(self, r, c, v, nrows, ncols):
        key = r * ncols + c
        order = np.argsort(key, kind="stable")
        key = key[order]
        uk, start = np.unique(key, return_index=True)
        self.v = np.add.reduceat(v[order], start) if len(v) else v
        self.r = uk // ncols
        self.c = uk % ncols
        self.nrows, self.ncols = nrows, ncols
        ur, self.rstart = np.unique(self.r, return_index=True)
        self.urows = ur

    def sub(self, rmap, cmap, nrows, ncols):
        """the entries whose row and column are both kept; rmap / cmap: old index -> new index, or -1 for dropped"""
        rr, cc = rmap[self.r], cmap[self.c]
        keep = (rr >= 0) & (cc >= 0)
        return _Sparse(rr[keep], cc[keep], self.v[keep], nrows, ncols)

    def dot(self, X):
        out = np.zeros((self.nrows, X.shape[1]))
        if len(self.v):
            out[self.urows] = np.add.reduceat(self.v[:, None] * X[self.c], self.rstart, axis=0)
        return out


def _laplacian(P, T, n):
    """K = -L, L twice libigl's cotangent Laplacian (as the reference code), and the lumped (barycentric) mass of each point"""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    ok = area2 > 1e-14 * max(float(np.max(area2)) if len(area2) else 1.0, 1e-30)
    T, a, b, c, area2 = T[ok], a[ok], b[ok], c[ok], area2[ok]
    rows, cols, vals = [], [], []
    for (i, j, k), (pi, pj, pk) in (((0, 1, 2), (a, b, c)), ((1, 2, 0), (b, c, a)), ((2, 0, 1), (c, a, b))):
        u, v = pi - pk, pj - pk                             # the corner at k faces the edge (i, j)
        cot = np.clip((u * v).sum(axis=1) / area2, -1e4, 1e4)
        I, J = T[:, i], T[:, j]
        rows += [I, J, I, J]
        cols += [J, I, I, J]
        vals += [-cot, -cot, cot, cot]
    K = _Sparse(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), n, n) if rows else _Sparse(
        np.zeros(0, int), np.zeros(0, int), np.zeros(0), n, n)
    mass = _scatter(np.concatenate([T[:, 0], T[:, 1], T[:, 2]]), np.tile(area2 / 6.0, 3), n)
    mass = np.maximum(mass, 1e-6 * max(float(mass.mean()) if n else 1.0, 1e-30))
    return K, mass


# ------------------------------------------------------------------ the copy
def _source(body):
    """the body as the page has it (shape keys mixed in), in world space, with its skin weights (deforming bones)"""
    from . import weights
    _base, mix, _kb = core.CACHE.basis_arrays(body)
    P = _world(body, mix)
    T = _tris(body.data)
    W, cols = weights.bone_weights(body)
    if len(cols) == 0:
        raise RuntimeError("%s has no skin weights to copy (no vertex groups named after its rig's bones)" % body.name)
    names = [body.vertex_groups[int(c)].name for c in cols]
    return P, T, _vertex_normals(P, T), np.asarray(W, dtype=np.float64), names


def deform_bones(r):
    if r is None:
        return []
    names = [b.name for b in r.data.bones if b.use_deform]
    return names or [b.name for b in r.data.bones]


def check_target(name, body):
    """the target object, or a plain error"""
    if not name or name == NONE:
        raise RuntimeError("pick a target mesh: another mesh in the scene (armour, clothes, hair, a second character)")
    ob = bpy.data.objects.get(name)
    if ob is None or ob.type != "MESH":
        raise RuntimeError("the target %s is not a mesh in this file any more: pick another one" % name)
    if ob == body or ob.data == body.data:
        raise RuntimeError("the target is the body itself: pick another mesh (the body is where the weights come from)")
    if ob.data.shape_keys is not None:
        raise RuntimeError("%s has shape keys: apply or remove them first (the weights must match the mesh they are written to). "
                           "Nothing was changed." % ob.name)
    if len(ob.data.vertices) == 0:
        raise RuntimeError("%s has no points" % ob.name)
    return ob


def _key(ob, body, p):
    """what a preview depends on: if any of it changed, Apply works it out again"""
    me = ob.data

    def mat(o):
        return tuple(round(v, 6) for row in o.matrix_world for v in row)

    shape = core.CACHE.basis_arrays(body)[1]
    return (ob.name, ob.session_uid, len(me.vertices), len(me.edges), len(me.polygons), core.topology_sig(me),
            hash(_coords(me).astype(np.float32).tobytes()), mat(ob),
            body.name, core.weights_version(body), mat(body), hash(np.asarray(shape, dtype=np.float32).tobytes()),
            round(float(p["distance"]), 4), round(float(p["angle"]), 4), int(p["max_bones"]), int(p["smooth"]))


def _params(p):
    q = dict(DEFAULTS)
    for k in DEFAULTS:
        if p.get(k) is not None:
            q[k] = p[k]
    q["distance"] = min(max(float(q["distance"]), 0.0), 100.0)
    q["angle"] = min(max(float(q["angle"]), 0.0), 180.0)
    q["max_bones"] = min(max(int(q["max_bones"]), 1), 32)
    q["smooth"] = min(max(int(q["smooth"]), 0), 50)
    return q


def compute(ob, body, p):
    """a generator: yields (fraction, text) as it goes and returns the result dict. Changes nothing in Blender."""
    t0 = time.time()
    yield 0.01, "reading the body and %s..." % ob.name
    Ps, Ts, Ns, Ws, names = _source(body)
    height = float(Ps[:, 2].max() - Ps[:, 2].min()) or float(np.linalg.norm(Ps.max(axis=0) - Ps.min(axis=0))) or 1.0
    dist = p["distance"] / 100.0 * height
    me = ob.data
    n = len(me.vertices)
    P = _world(ob, _coords(me))
    T = _tris(me)
    E = _edges(me)
    N = _vertex_normals(P, T) if len(T) else np.zeros_like(P)
    # 1. matching: the closest point of the body's surface, interpolated across its triangle
    yield 0.03, "finding the closest body point for %s points..." % format(n, ",")
    bvh = BVHTree.FromPolygons(Ps.tolist(), Ts.tolist())
    loc = np.zeros((n, 3))
    fi = np.zeros(n, dtype=np.int64)
    d = np.full(n, np.inf)
    pts = P.tolist()
    step = 2000
    for s0 in range(0, n, step):
        for i in range(s0, min(n, s0 + step)):
            hit = bvh.find_nearest(pts[i])
            if hit[0] is not None:
                loc[i], fi[i], d[i] = hit[0], hit[2], hit[3]
        yield 0.03 + 0.37 * min(n, s0 + step) / n, "matching: %s of %s points..." % (format(min(n, s0 + step), ","), format(n, ","))
    found = np.isfinite(d)
    tri = Ts[fi]
    a, b, c = Ps[tri[:, 0]], Ps[tri[:, 1]], Ps[tri[:, 2]]
    v0, v1, v2 = b - a, c - a, loc - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    safe = np.abs(den) > 1e-30
    wb = np.where(safe, (d11 * d20 - d01 * d21) / np.where(safe, den, 1.0), 1.0 / 3.0)
    wc = np.where(safe, (d00 * d21 - d01 * d20) / np.where(safe, den, 1.0), 1.0 / 3.0)
    bary = np.clip(np.stack([1.0 - wb - wc, wb, wc], axis=1), 0.0, None)
    bary /= np.maximum(bary.sum(axis=1), 1e-12)[:, None]
    Wc = sum(bary[:, k:k + 1] * Ws[tri[:, k]] for k in range(3))          # the closest body point's weights, for every point
    Nc = sum(bary[:, k:k + 1] * Ns[tri[:, k]] for k in range(3))
    Nc /= np.maximum(np.linalg.norm(Nc, axis=1), 1e-20)[:, None]
    ang = np.degrees(np.arccos(np.clip((Nc * N).sum(axis=1), -1.0, 1.0)))
    matched = found & (d <= dist) & (ang <= p["angle"])
    # a part with no match at all: seed its points nearest the body, so the solve has something to start from
    lab = _components(E, n)
    seeded = np.zeros(n, dtype=bool)
    has = np.zeros(n, dtype=bool)
    has[lab[matched]] = True
    lonely = np.nonzero(~has[lab])[0]
    parts = 0
    if len(lonely):
        order = lonely[np.lexsort((d[lonely], lab[lonely]))]           # by part, then nearest first
        lab_s = lab[order]
        starts = np.r_[0, np.nonzero(np.diff(lab_s))[0] + 1]
        ends = np.r_[starts[1:], len(order)]
        for s0, s1 in zip(starts, ends):
            k = min(s1 - s0, max(3, int(np.ceil(SEED_SHARE * (s1 - s0)))))
            seeded[order[s0:s0 + k]] = True
            parts += 1
    fixed = matched | seeded
    free = np.nonzero(~fixed)[0]
    Wfix = np.where(fixed[:, None], Wc, 0.0)
    yield 0.42, "inpainting %s points..." % format(len(free), ",")
    # 2. inpainting
    W = Wfix.copy()
    iters, resid = 0, 0.0
    if len(free):
        gen = _inpaint(P, T, E, n, Wfix, fixed, free)
        try:
            while True:
                f, txt = next(gen)
                yield 0.42 + 0.45 * f, txt
        except StopIteration as stop:
            W, iters, resid = stop.value
    # 3. smoothing over the inpainted points only, then normalize and limit
    yield 0.9, "smoothing and normalizing..."
    soft = ~matched
    for _ in range(int(p["smooth"])):
        avg, cnt = _neighbour_avg(E, W, n)
        upd = soft & (cnt > 0)
        W[upd] = 0.5 * W[upd] + 0.5 * avg[upd]
    W = np.clip(W, 0.0, None)
    W = _normalize(W)
    empty = W.sum(axis=1) < 1e-9                                       # (only if the solve left a point with nothing)
    W[empty] = _normalize(np.clip(Wc[empty], 0.0, None))
    W = _limit(W, int(p["max_bones"]))
    cover = np.zeros(len(Ps), dtype=bool)
    cover[Ts[fi[matched]].ravel()] = True
    out = {"W": W, "names": names, "matched": matched, "seeded": seeded, "parts_seeded": parts, "n": n,
           "n_matched": int(matched.sum()), "n_inpainted": int(n - matched.sum()), "n_seeded": int(seeded.sum()),
           "iters": iters, "resid": resid, "cover": cover, "P": P, "dist": dist, "height": height,
           "seconds": time.time() - t0}
    return out


def _normalize(W):
    s = W.sum(axis=1)
    return np.where(s[:, None] > 1e-12, W / np.maximum(s, 1e-12)[:, None], 0.0)


def _limit(W, k):
    if W.shape[1] > k:
        drop = np.argsort(-W, axis=1)[:, k:]
        W = W.copy()
        W[np.arange(len(W))[:, None], drop] = 0.0
    return _normalize(W)


def _inpaint(P, T, E, n, Wfix, fixed, free):
    """minimize trace(W' Q W), Q = K + K M^-1 K (K = -L), with the fixed points held: Q_FF X = -Q_FK W_K. Only the free points and
    the two rings around them take part. A generator: yields (fraction, text); returns (W, steps, worst relative residual)."""
    K, mass = _laplacian(P, T, n)
    isF = np.zeros(n, dtype=bool)
    isF[free] = True
    nb1 = np.zeros(n, dtype=bool)
    nb1[E[isF[E[:, 0]], 1]] = True
    nb1[E[isF[E[:, 1]], 0]] = True
    nb1 &= ~isF
    inA = isF | nb1
    nb2 = np.zeros(n, dtype=bool)
    nb2[E[nb1[E[:, 0]], 1]] = True
    nb2[E[nb1[E[:, 1]], 0]] = True
    nb2 &= ~inA
    N1, N2 = np.nonzero(nb1)[0], np.nonzero(nb2)[0]
    A = np.concatenate([free, N1])
    B = np.concatenate([A, N2])
    nF, nA, nB = len(free), len(A), len(B)
    mapA = np.full(n, -1)
    mapA[A] = np.arange(nA)
    mapB = np.full(n, -1)
    mapB[B] = np.arange(nB)
    mapF = np.full(n, -1)
    mapF[free] = np.arange(nF)
    K_AB = K.sub(mapA, mapB, nA, nB)
    K_AA = K.sub(mapA, mapA, nA, nA)
    K_FA = K.sub(mapF, mapA, nF, nA)
    minvA = 1.0 / mass[A]
    # only the bones that the fixed points around the free ones carry can be non-zero (the rest stay 0)
    ring = np.concatenate([N1, N2])
    cols = np.nonzero(Wfix[ring].max(axis=0) > 1e-9)[0] if len(ring) else np.zeros(0, dtype=np.int64)
    W = Wfix.copy()
    if len(cols) == 0:
        return W, 0, 0.0
    XB = Wfix[B][:, cols]
    XB[:nF] = 0.0
    t1 = K_AB.dot(XB)
    rhs = -(t1[:nF] + K_FA.dot(minvA[:, None] * t1))
    diag = np.zeros(nF)
    on = (K_FA.r == K_FA.c)                                          # F comes first in A, so (i, i) is the diagonal
    diag += np.bincount(K_FA.r[on], weights=K_FA.v[on], minlength=nF)
    diag += np.bincount(K_FA.r, weights=K_FA.v ** 2 * minvA[K_FA.c], minlength=nF)
    diag = np.maximum(diag, 1e-12)

    def Q(X):
        xp = np.zeros((nA, X.shape[1]))
        xp[:nF] = X
        y1 = K_AA.dot(xp)
        return y1[:nF] + K_FA.dot(minvA[:, None] * y1)

    # a start that's close already: the fixed weights spread out by repeated neighbour averages
    X = _diffuse(E, Wfix[:, cols], fixed, n)[free]
    r = rhs - Q(X)
    z = r / diag[:, None]
    pdir = z.copy()
    rz = (r * z).sum(axis=0)
    b0 = np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)
    rel = np.linalg.norm(r, axis=0) / b0
    it = 0
    worst0 = max(float(rel.max()), 1e-30)
    while it < CG_MAX and rel.max() > CG_TOL:
        Ap = Q(pdir)
        pAp = (pdir * Ap).sum(axis=0)
        alpha = np.where(np.abs(pAp) > 1e-300, rz / np.where(np.abs(pAp) > 1e-300, pAp, 1.0), 0.0)
        X += alpha * pdir
        r -= alpha * Ap
        z = r / diag[:, None]
        rz_new = (r * z).sum(axis=0)
        beta = np.where(np.abs(rz) > 1e-300, rz_new / np.where(np.abs(rz) > 1e-300, rz, 1.0), 0.0)
        pdir = z + beta * pdir
        rz = rz_new
        rel = np.linalg.norm(r, axis=0) / b0
        it += 1
        if it % 25 == 0:
            done = np.log(worst0 / max(float(rel.max()), 1e-30)) / max(np.log(worst0 / CG_TOL), 1e-9)
            yield min(0.99, max(0.0, done)), "inpainting %s points: step %d..." % (format(nF, ","), it)
    if not np.all(np.isfinite(X)):
        X = _diffuse(E, Wfix[:, cols], fixed, n)[free]               # (never seen; a safe answer all the same)
    W[np.ix_(free, cols)] = X
    return W, it, float(rel.max())


def _diffuse(E, Wk, fixed, n, rounds=30):
    """fill the unfixed points by spreading the fixed weights along the edges, then a few averaging rounds"""
    W = np.where(fixed[:, None], Wk, 0.0)
    known = fixed.copy()
    for _ in range(100000):
        if known.all():
            break
        avg_s = _scatter(E[:, 0], (W * known[:, None])[E[:, 1]], n) + _scatter(E[:, 1], (W * known[:, None])[E[:, 0]], n)
        cnt = np.bincount(E[:, 0], weights=known[E[:, 1]].astype(float), minlength=n) + \
            np.bincount(E[:, 1], weights=known[E[:, 0]].astype(float), minlength=n)
        new = (~known) & (cnt > 0)
        if not new.any():
            break
        W[new] = avg_s[new] / cnt[new][:, None]
        known |= new
    for _ in range(rounds):
        avg, cnt = _neighbour_avg(E, W, n)
        upd = (~fixed) & (cnt > 0)
        W[upd] = avg[upd]
    return W


# ------------------------------------------------------------------ writing
def write(ob, body, res):
    """the target's vertex groups (one per deforming bone; values replaced) and an Armature modifier if it has none"""
    r = core.rig()
    bones = deform_bones(r) or list(res["names"])
    col = {nm: i for i, nm in enumerate(res["names"])}
    W = res["W"]
    n = len(ob.data.vertices)
    if W.shape[0] != n:
        raise RuntimeError("%s changed since the preview: press Preview again" % ob.name)
    core.set_mode(ob, "OBJECT") if ob.mode != "OBJECT" else None
    every = list(range(n))
    made = 0
    for nm in bones:
        g = ob.vertex_groups.get(nm)
        if g is None:
            g = ob.vertex_groups.new(name=nm)
            made += 1
        else:
            g.remove(every)                             # overwrite: the old values of this bone go
        if nm not in col:
            continue
        w = W[:, col[nm]]
        idx = np.nonzero(w > 1e-6)[0]
        for i, v in zip(idx.tolist(), w[idx].tolist()):
            g.add([i], v, "REPLACE")
    added = False
    if r is not None and not any(m.type == "ARMATURE" for m in ob.modifiers):
        m = ob.modifiers.new(name="Armature", type="ARMATURE")
        m.object = r
        added = True
    ob.data.update()
    core.weights_changed(ob)
    return made, added, r


# ------------------------------------------------------------------ the card
def _view(res):
    """the target's points for the page: x, y, z and 1 for matched / 0 for inpainted, as float32"""
    P, m = res["P"], res["matched"]
    idx = np.arange(len(P))
    if len(idx) > VIEW_MAX:
        idx = np.linspace(0, len(P) - 1, VIEW_MAX).astype(np.int64)
    A = np.concatenate([P[idx], m[idx, None].astype(np.float64)], axis=1).astype(np.float32)
    VIEW["bytes"] = A.tobytes()
    VIEW["ver"] += 1


def _clear_view():
    if VIEW["bytes"]:
        VIEW["bytes"] = b""
        VIEW["ver"] += 1


def _summary(ob, res):
    n = res["n"]
    s = "%s of %s points matched (%d%%), %s inpainted" % (format(res["n_matched"], ","), format(n, ","),
                                                          round(100.0 * res["n_matched"] / max(n, 1)), format(res["n_inpainted"], ","))
    if res["n_seeded"]:
        s += " (%d part%s with no match were started from %s points nearest the body)" % (
            res["parts_seeded"], "" if res["parts_seeded"] == 1 else "s", format(res["n_seeded"], ","))
    s += ", in %.1f s" % res["seconds"]
    if res["iters"] and res["resid"] > 1e-3:
        s += "; the smooth solve stopped after %d steps short of exact (%.0e): try Smoothing passes, or check the mesh for loose parts" % (
            res["iters"], res["resid"])
    return s


def _restore_overlay():
    if OVERLAY["mode"] == "weight_copy":
        OVERLAY["mode"] = S.get("prev_overlay", "none") or "none"


def op_cancel(_p=None):
    if not S:
        _clear_view()
        return "nothing to cancel"
    name = S.get("target", "")
    _restore_overlay()
    S.clear()
    _clear_view()
    core.CACHE.sig = None
    return "cancelled: %s was not changed" % name


def _steps(p):
    body = core.need_body()
    q = _params(p)
    ob = check_target(p.get("target"), body)
    if core.rig() is None:
        raise RuntimeError("%s has no rig: weights only mean something with an armature (parent the body to it or give it an "
                           "Armature modifier)" % body.name)
    key = _key(ob, body, q)
    res = S.get("res") if S.get("key") == key else None
    if res is None:
        res = yield from compute(ob, body, q)
    return ob, body, key, res


def preview_steps(p):
    ob, body, key, res = yield from _steps(p)
    prev = S.get("prev_overlay", OVERLAY["mode"] if OVERLAY["mode"] != "weight_copy" else "none")
    S.clear()
    S.update(target=ob.name, key=key, res=res, prev_overlay=prev, body_n=len(body.data.vertices))
    _view(res)
    OVERLAY["mode"] = "weight_copy"
    core.CACHE.sig = None
    msg = "preview for %s: %s. Green = matched, orange = inpainted. Apply writes the weights, Cancel leaves %s as it is." % (
        ob.name, _summary(ob, res), ob.name)
    core.log("Weight copy: " + msg, "ok")
    return msg


def apply_steps(p):
    t0 = time.time()
    ob, body, key, res = yield from _steps(p)
    yield 0.95, "writing the weights to %s..." % ob.name          # (the last stop: Cancel after this changes nothing)
    made, added, r = write(ob, body, res)
    _restore_overlay()
    S.clear()
    _clear_view()
    core.CACHE.sig = None
    msg = "applied to %s: %s. Wrote %s groups%s%s; %.1f s in all. Ctrl+Z in Blender undoes it." % (
        ob.name, _summary(ob, res), len(deform_bones(r)), (" (%d new)" % made) if made else "",
        (", added an Armature modifier for %s" % r.name) if added else "", time.time() - t0)
    core.log("Weight copy: " + msg, "ok")
    return msg


def _run(p):
    if p.get("cancel"):
        return op_cancel()
    if p.get("apply"):
        return apply_steps(p)
    return preview_steps(p)


def targets():
    body = core.body()
    out = []
    for o in bpy.context.scene.objects if bpy.context.scene is not None else []:
        if o.type == "MESH" and o != body and (body is None or o.data != body.data):
            out.append(o.name)
    return sorted(out, key=str.lower) or [NONE]


def _card(opts):
    return [
        {"name": "target", "type": "choice", "label": "Target (gets the weights)", "options": opts, "default": opts[0]},
        {"name": "distance", "type": "float", "label": "Match distance (% of the body's height)", "min": 0.1, "max": 25.0, "step": 0.1,
         "default": DEFAULTS["distance"]},
        {"name": "angle", "type": "float", "label": "Match angle (degrees between normals)", "min": 1.0, "max": 90.0, "step": 1.0,
         "default": DEFAULTS["angle"]},
        {"name": "smooth", "type": "int", "label": "Smoothing passes (inpainted points only)", "min": 0, "max": 20, "default": DEFAULTS["smooth"]},
        {"name": "max_bones", "type": "int", "label": "Bones per point (Godot uses 4)", "min": 1, "max": 8, "default": DEFAULTS["max_bones"]},
        {"name": "preview", "type": "button", "label": "Preview"},
        {"name": "apply", "type": "button", "label": "Apply"},
        {"name": "cancel", "type": "button", "label": "Cancel"},
    ]


DOC = ("Copies skin weights from the loaded body onto another mesh: armour, clothes, hair, a second character. Points close to "
       "the body that face the same way take the body's weights (matched, green); the rest are filled by a smooth solve over the "
       "target (inpainted, orange): armpits, between the legs, a cape. Normalized to 1 and limited to the bones per point. Preview "
       "shows it; Apply writes one vertex group per deforming bone (replacing those groups' values) and adds an Armature modifier "
       "if the target has none, as one undo step. Needs a target with no shape keys.")
_OPTS = [None]


def _register_card():
    try:
        opts = targets()
    except Exception:                                   # (while Blender enables the add-on, bpy.data is off limits)
        opts = [NONE]
    _OPTS[0] = tuple(opts)
    core.register_tool("weight_copy", "Weight copy", _run, _card(opts), DOC, icon="weights")


def _refresh_targets():
    """keep the Target list to the scene's other meshes (it's checked a few times a second; rebuilt only when it changes)"""
    t = core.TOOLS.get("weight_copy")
    if t is None:
        return
    now = time.time()
    if now - _LAST[0] < 0.5:
        return
    _LAST[0] = now
    try:
        opts = tuple(targets())
    except Exception:
        return
    if opts != _OPTS[0]:
        _OPTS[0] = opts
        t["params"] = _card(list(opts))


_LAST = [0.0]


def _heat(ob, rest, posed, tris):
    """on the body: red where the target's matched points took their weights from"""
    res = S.get("res")
    n = len(ob.data.vertices)
    if res is None or len(res["cover"]) != n:
        return np.zeros(n)
    return res["cover"].astype(np.float64)


def _state():
    if not S or "res" not in S:
        return {"on": False, "ver": VIEW["ver"]}
    res = S["res"]
    return {"on": True, "ver": VIEW["ver"], "target": S["target"], "matched": res["n_matched"], "inpainted": res["n_inpainted"],
            "seeded": res["n_seeded"], "n": res["n"], "seconds": round(res["seconds"], 2)}


def _points(_q):
    return VIEW["bytes"], "application/octet-stream"


def _on_unload():
    if S:
        op_cancel()
    _clear_view()


_register_card()
core.TOOLS_RELOAD_HOOKS.append(_register_card)
core.TICKERS.append(_refresh_targets)
EXTRA_OVERLAYS["weight_copy"] = {"build": _heat, "label": lambda: (
    "weight copy: target points green = matched, orange = inpainted; body red = where the matched points took their weights from")}
EXTRA_STATE["weight_copy"] = _state
EXTRA_GET["/api/weight_copy.bin"] = _points
core.UNLOAD_HOOKS.append(_on_unload)
