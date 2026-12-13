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


def register_pattern(id, label, fn, params=None, doc="", builtin=False, height=0.25, sites=False, falloff=1.0):
    """add a texture pattern; fn(ctx) returns one height per point (1 = full height), or one offset vector per point
    (n, 3) in world space, in units of the layer's height. height = the starting height as a multiple of the scale.
    sites=True: the pattern always works from placed sites (each feature sits on a vertex and can be picked one by one).
    falloff = the starting edge fade as a multiple of the scale."""
    PATTERNS[id] = {"id": id, "label": label, "fn": fn, "params": list(params or []), "doc": doc, "builtin": builtin,
                    "height": float(height), "sites": bool(sites), "falloff": float(falloff)}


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

    def __init__(self, P, N, scale, seed, params, sites=None):
        self.P, self.N, self.scale, self.seed, self.params = P, N, float(scale), int(seed), params
        self.sites = sites                               # placed sites (rows, spikes) or None for the scattered grid
        self._near = None

    def cells(self, jitter=1.0, extra=3, reach=None):
        """the feature points around each point. Scattered: one per grid cell (cell size = scale), moved randomly inside
        its cell. With placed sites (rows, spikes): the sites within `reach` (metres; default 2 x scale).
        returns points (n, k, 3) and random numbers (n, k, extra) that belong to each feature point"""
        if self.sites is not None:
            idx = self.sites.near(self.P, float(reach or 2.0 * self.scale))
            self._near = idx
            if not len(self.sites.pos):                  # every one removed
                return np.full((len(self.P), 1, 3), 1e9), np.zeros((len(self.P), 1, extra))
            ok = idx >= 0
            j = np.where(ok, idx, 0)
            pts = np.where(ok[..., None], self.sites.pos[j], 1e9)
            rnd = np.where(ok[..., None], self.sites.rnd[j][..., :extra], 0.0)
            return pts, rnd
        s = self.scale
        base = np.floor(self.P / s).astype(np.int64)
        cells = base[:, None, :] + _OFFS[None, :, :]
        r = cell_random(cells, self.seed, 3 + extra)
        pts = (cells + 0.5 + (r[..., :3] - 0.5) * float(jitter)) * s
        return pts, r[..., 3:]

    def site(self, what):
        """per feature point from the last cells() call: "size" and "height" factors (1 = as set), "lean" (degrees,
        added to the pattern's own), "normal" (the surface normal under the site). Scattered: ones, zeros, own normal."""
        if self.sites is None or self._near is None:
            return None
        ok = self._near >= 0
        if not len(self.sites.pos):
            sh = self._near.shape
            return np.tile(self.N[:, None, :], (1, sh[1], 1)) if what == "normal" else (
                np.ones(sh) if what in ("size", "height") else np.zeros(sh))
        j = np.where(ok, self._near, 0)
        if what == "normal":
            return self.sites.nrm[j]
        a = getattr(self.sites, what)[j]
        return np.where(ok, a, 1.0 if what in ("size", "height") else 0.0)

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


# ------------------------------------------------------------------ placed sites: rows, and features you can pick one by one
LAYOUTS = ("scattered", "rows_across", "rows_along")
_LAYOUT_PARAMS = [
    {"name": "layout", "label": "Layout", "options": list(LAYOUTS), "default": "scattered",
     "doc": "scattered = random; rows_across = rows stacked along Direction (rings around an arm pointing that way); "
            "rows_along = rows running along Direction (a ridge down a back)"},
    {"name": "row_gap", "label": "Row spacing", "min": 0.4, "max": 4.0, "step": 0.05, "default": 1.0,
     "doc": "distance between rows compared with the spacing in a row (Scale)"},
    {"name": "stagger", "label": "Stagger", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5,
     "doc": "how far every other row is shifted along itself: 0 = lined up in columns, 0.5 = in the gaps"},
    {"name": "rows", "label": "Number of rows", "min": 0, "max": 60, "step": 1, "default": 0,
     "doc": "0 = fill the selection; 1 or more = that many rows through its middle"},
]


def full_params(pid, params):
    pat = PATTERNS.get(pid)
    full = {q["name"]: q.get("default") for q in (pat["params"] if pat else [])}
    full.update(params or {})
    return full


def uses_sites(pid, params):
    pat = PATTERNS.get(pid)
    return bool(pat and (pat.get("sites") or (params or {}).get("layout", "scattered") not in (None, "scattered")))


class Sites:
    """placed feature points: pos, nrm (world), vid (index into the points they were placed on), rnd (m, 6),
    and per-site size, height, lean from the layer's picks"""

    def __init__(self, pos, nrm, vid, rnd):
        m = len(pos)
        self.pos, self.nrm, self.vid, self.rnd = pos, nrm, vid, rnd
        self.size, self.height, self.lean = np.ones(m), np.ones(m), np.zeros(m)
        self.off = np.zeros(m, dtype=bool)
        self._grids = {}

    def keep(self, mask):
        for k in ("pos", "nrm", "vid", "rnd", "size", "height", "lean", "off"):
            setattr(self, k, getattr(self, k)[mask])
        self._grids = {}

    def _grid(self, c):
        g = self._grids.get(c)
        if g is None:
            key = np.floor(self.pos / c).astype(np.int64)
            lo = key.min(axis=0) - 2 if len(key) else np.zeros(3, dtype=np.int64)
            flat = _flat(key, lo)
            order = np.argsort(flat, kind="stable")
            uk, start, cnt = np.unique(flat[order], return_index=True, return_counts=True)
            mc = int(cnt.max()) if len(cnt) else 1
            table = -np.ones((len(uk), mc), dtype=np.int64)
            for j in range(mc):
                have = cnt > j
                table[have, j] = order[start[have] + j]
            g = (lo, uk, table)
            self._grids[c] = g
        return g

    def near(self, P, reach, keep=12):
        """indices (n, k) of the nearest sites (at most `keep`) in the 27 grid cells (size >= reach) around each point,
        -1 = none"""
        if not len(self.pos):
            return -np.ones((len(P), 1), dtype=np.int64)
        c = max(float(reach), 1e-9)
        lo, uk, table = self._grid(c)
        key = np.floor(P / c).astype(np.int64)
        cols = []
        for o in _OFFS:
            f = _flat(key + o, lo)
            j = np.clip(np.searchsorted(uk, f), 0, len(uk) - 1)
            hit = uk[j] == f
            cols.append(np.where(hit[:, None], table[j], -1))
        idx = np.concatenate(cols, axis=1)
        if idx.shape[1] > keep:                          # only the nearest few matter, and fewer is much faster
            d2 = np.where(idx >= 0, ((self.pos[np.maximum(idx, 0)] - P[:, None, :]) ** 2).sum(axis=2), np.inf)
            part = np.argpartition(d2, keep - 1, axis=1)[:, :keep]
            idx = np.take_along_axis(idx, part, axis=1)
        return idx

    def max_cell(self, reach):
        return self._grid(max(float(reach), 1e-9))[2].shape[1] * 27


def _flat(key, lo):
    k = key - lo
    k = np.clip(k, 0, (1 << 20) - 1)
    return k[:, 0] + (k[:, 1] << 20) + (k[:, 2] << 40)


def _perp(d):
    a = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - (a @ d) * d
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _row_slots(Q, M, ref, spacing, shift, anchor_pt, along_ref):
    """place sites along one row: Q = the row's points (a thin band), M = normal of the row's plane.
    returns indices into Q, about `spacing` apart along the band"""
    n = len(Q)
    if n == 0:
        return []
    if n < 3:
        return [0]
    c = Q.mean(axis=0)
    e1, e2 = _perp(M)
    if ref is not None:                                # keep the angle origin the same in every row (columns line up)
        r = ref - (ref @ M) * M
        if np.linalg.norm(r) > 1e-6:
            e1 = r / np.linalg.norm(r)
            e2 = np.cross(M, e1)
    rel = Q - c
    ang = np.arctan2(rel @ e2, rel @ e1)
    sa = np.sort(ang)
    gaps = np.diff(np.concatenate([sa, [sa[0] + 2 * np.pi]]))
    rad = np.linalg.norm(rel - np.outer(rel @ M, M), axis=1)
    closed = gaps.max() < 1.0 and n >= 8 and rad.min() > 0.25 * rad.max()
    if closed:
        order = np.argsort(ang)
    else:
        w, v = np.linalg.eigh(np.cov((rel - np.outer(rel @ M, M)).T))
        L = v[:, -1]
        if along_ref is not None and L @ along_ref < 0:
            L = -L
        order = np.argsort(rel @ L, kind="stable")
    S = Q[order]
    k = min(5, n)
    cs = np.cumsum(np.vstack([np.zeros((1, 3)), S]), axis=0)
    lo = np.clip(np.arange(n) - k // 2, 0, n - k)
    Sm = (cs[lo + k] - cs[lo]) / k                     # moving average: the band's zigzag doesn't add length
    a = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Sm, axis=0), axis=1))])
    if closed:
        perim = a[-1] + np.linalg.norm(Sm[-1] - Sm[0])
        cnt = max(1, int(round(perim / spacing)))
        step = perim / cnt
        targets = (shift * step + step * np.arange(cnt)) % perim
    else:
        span = a[-1]
        a0 = a[int(np.argmin(np.linalg.norm(S - anchor_pt, axis=1)))]
        lo_k = int(math.floor((0.0 - a0 - shift * spacing) / spacing)) - 1
        hi_k = int(math.ceil((span - a0 - shift * spacing) / spacing)) + 1
        targets = a0 + shift * spacing + spacing * np.arange(lo_k, hi_k + 1)
        margin = min(0.25 * spacing, 0.5 * span)
        targets = targets[(targets >= -margin) & (targets <= span + margin)]
        if not len(targets):
            targets = np.array([a0])
        targets = np.clip(targets, 0.0, span)
    j = np.clip(np.searchsorted(a, targets), 0, n - 1)
    jm = np.clip(j - 1, 0, n - 1)
    j = np.where(np.abs(a[jm] - targets) < np.abs(a[j] - targets), jm, j)
    return list(order[np.unique(j)])


def place_sites(P, N, scale, seed, params, edge, sites_pattern=False, allowed=None):
    """where each feature goes, on the points P (normals N), world space. Each site sits on one of the points
    (only on `allowed` ones when given: not on the selection's border, where it would fade to nothing)."""
    p = params or {}
    layout = p.get("layout", "scattered") or "scattered"
    n = len(P)
    if n == 0:
        return Sites(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros((0, 6)))
    allowed = np.ones(n, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
    edge = max(float(edge or 0.0), 1e-6)
    kd = kdtree.KDTree(n)
    for i in range(n):
        kd.insert(P[i], i)
    kd.balance()
    okd = kdtree.KDTree(max(1, int(allowed.sum())))
    for i in np.where(allowed)[0]:
        okd.insert(P[i], int(i))
    okd.balance()
    vids = []
    if layout == "scattered":
        cells = np.unique(np.floor(P / scale).astype(np.int64), axis=0)
        r = cell_random(cells, seed, 3)
        jit = float(p.get("randomness", 0.8))
        pts = (cells + 0.5 + (r - 0.5) * jit) * scale
        for q in pts:
            _co, i, dist = okd.find(q)
            if i is not None and dist < 0.75 * scale:
                vids.append(i)
        gap = scale
    else:
        D = np.asarray(DIRECTIONS.get(str(p.get("direction", "down")), (0, 0, -1)), dtype=np.float64)
        C = P.mean(axis=0)
        nbar = N.mean(axis=0)
        rs = max(float(p.get("row_gap", 1.0)), 0.05) * scale
        stagger = float(p.get("stagger", 0.5))
        if layout == "rows_across":
            M, ref, along = D, None, None              # rows lie in planes across D, stacked along D
            if np.linalg.norm(nbar) > 1e-3:
                ref = nbar / np.linalg.norm(nbar)
        else:
            X = np.cross(D, nbar)                      # rows run along D, side by side across the surface
            if np.linalg.norm(X) < 1e-3 * max(np.linalg.norm(nbar), 1e-9) or np.linalg.norm(nbar) < 1e-6:
                X = _perp(D)[0]
            M = X / np.linalg.norm(X)
            ref, along = None, D
        t = (P - C) @ M
        half = min(0.75 * edge, 0.45 * rs)
        count = int(round(float(p.get("rows", 0) or 0)))
        if count > 0:
            offs = [((i - (count - 1) / 2.0) * rs, i) for i in range(count)]
        else:
            k0 = int(math.floor(t.min() / rs)) - 1
            k1 = int(math.ceil(t.max() / rs)) + 1
            offs = [(k * rs, k) for k in range(k0, k1 + 1)]
        for off, k in offs:
            band = np.where((np.abs(t - off) < half) & allowed)[0]
            if not len(band):
                continue
            shift = stagger if (k % 2) else 0.0
            for j in _row_slots(P[band], M, ref, scale, shift, C + off * M, along):
                vids.append(int(band[j]))
        gap = min(scale, rs)
    vids = list(dict.fromkeys(vids))                   # unique, in order
    keep = []                                          # two sites closer than half a spacing: keep the first
    kd2 = kdtree.KDTree(len(vids) or 1)
    for i, v in enumerate(vids):
        kd2.insert(P[v], i)
    kd2.balance()
    dropped = set()
    for i, v in enumerate(vids):
        if i in dropped:
            continue
        keep.append(v)
        for _co, j, _d in kd2.find_range(P[v], 0.5 * gap):
            if j > i:
                dropped.add(j)
    vid = np.asarray(keep, dtype=np.int64)
    pos = P[vid]
    nrm = np.empty((len(vid), 3))
    for i, v in enumerate(vid):                        # the mean normal around the site: steady at creases
        near = [j for _co, j, _d in kd.find_range(P[v], 0.35 * scale)] or [v]
        a = N[near].sum(axis=0)
        nrm[i] = a / max(np.linalg.norm(a), 1e-12)
    rnd = cell_random(np.floor(pos / (0.25 * scale)).astype(np.int64), seed, 6)
    st = Sites(pos, nrm, vid, rnd)
    st.gap = gap
    return st


def apply_picks(st, picks, drop=True):
    """picks: [{"p": world position, "size", "height", "lean", "off"}]: change the site nearest each pick"""
    if not picks or not len(st.pos):
        return st
    kd = kdtree.KDTree(len(st.pos))
    for i, q in enumerate(st.pos):
        kd.insert(q, i)
    kd.balance()
    r = 0.45 * getattr(st, "gap", 1.0)
    for pk in picks:
        _co, i, dist = kd.find(pk["p"])
        if i is None or dist > r:
            continue
        st.size[i] = float(pk.get("size", 1.0))
        st.height[i] = float(pk.get("height", 1.0))
        st.lean[i] = float(pk.get("lean", 0.0))
        st.off[i] = bool(pk.get("off", False))
    if drop:
        st.keep(~st.off)
    return st


# ------------------------------------------------------------------ built-in patterns
def _factors(ctx, shape):
    """per feature point: size factor, height factor (1 = as set; picks change them on placed sites)"""
    sz, hf = ctx.site("size"), ctx.site("height")
    return (np.ones(shape) if sz is None else sz), (np.ones(shape) if hf is None else hf)


def pattern_bumps(ctx):
    """round bumps scattered over the surface (or in rows)"""
    size = float(ctx.params.get("size", 0.45))
    vary = float(ctx.params.get("vary", 0.3))
    shape = float(ctx.params.get("shape", 0.5))
    reach = size * ctx.scale * (1.0 + vary) * (ctx.sites.size.max() if ctx.sites is not None and len(ctx.sites.size) else 1.0)
    pts, rnd = ctx.cells(jitter=float(ctx.params.get("randomness", 0.8)), reach=reach)
    sz, hf = _factors(ctx, pts.shape[:2])
    r = size * ctx.scale * (1.0 - vary * rnd[..., 0]) * sz
    d = np.linalg.norm(ctx.P[:, None, :] - pts, axis=2)
    x = np.clip(d / np.maximum(r, 1e-12), 0.0, 1.0)
    prof = (1.0 - x * x) ** (2.0 - 1.5 * shape) * hf      # shape 0 = soft dome, 1 = round bead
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
    big = ctx.sites.size.max() if ctx.sites is not None and len(ctx.sites.size) else 1.0
    reach = 0.8 * max(length, width) * ctx.scale * (1.0 + vary) * big
    pts, rnd = ctx.cells(jitter=float(p.get("randomness", 0.6)), reach=reach)
    sz, hf = _factors(ctx, pts.shape[:2])
    v = ctx.P[:, None, :] - pts
    a = np.einsum("nkj,nj->nk", v, t)                    # along the tip direction
    c = np.einsum("nkj,nj->nk", v, b)                    # across
    nn = np.einsum("nkj,nj->nk", v, ctx.N)               # off the surface
    k = (1.0 - vary * (rnd[..., 0] - 0.5) * 2.0) * sz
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
    return np.where(covered, h * hf[idx, w], 0.0)


def pattern_spikes(ctx):
    """pointed spikes, each one on its own vertex so its tip is sharp. They can lean toward Direction."""
    p = ctx.params
    base = float(p.get("base", 0.6))
    thorn = float(p.get("thorn", 0.4))
    lean = float(p.get("lean", 0.0))
    vary = float(p.get("vary", 0.2))
    big = ctx.sites.size.max() if ctx.sites is not None and len(ctx.sites.size) else 1.0
    pts, rnd = ctx.cells(jitter=float(p.get("randomness", 0.8)), reach=0.5 * base * ctx.scale * (1.0 + vary) * big)
    sz, hf = _factors(ctx, pts.shape[:2])
    R = 0.5 * base * ctx.scale * (1.0 - vary * (rnd[..., 0] - 0.5) * 2.0) * sz
    tall = (1.0 - vary * (rnd[..., 1] - 0.5) * 2.0) * hf
    d = np.linalg.norm(ctx.P[:, None, :] - pts, axis=2)
    x = np.clip(d / np.maximum(R, 1e-12), 0.0, 1.0)
    prof = (1.0 - x) ** (1.0 + 2.0 * thorn)                # 0 = straight cone, 1 = thin curved thorn
    prof = prof * _smoothstep(0.0, 0.15, 1.0 - x) * tall   # soften the crease where the spike meets the skin
    w = prof.argmax(axis=1)
    idx = np.arange(len(w))
    h = prof[idx, w]
    Ns = ctx.site("normal")
    Ns = ctx.N if Ns is None else Ns[idx, w]
    ln = ctx.site("lean")
    ang = np.radians(lean + (0.0 if ln is None else ln[idx, w]))
    D = np.asarray(DIRECTIONS.get(str(p.get("direction", "down")), (0, 0, -1)), dtype=np.float64)
    T = D[None, :] - (Ns @ D)[:, None] * Ns
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
    vec = np.cos(ang)[:, None] * Ns + np.sin(ang)[:, None] * T
    return h[:, None] * vec


_JITTER = {"name": "randomness", "label": "Randomness", "min": 0.0, "max": 1.0, "step": 0.05}
register_pattern("bumps", "Bumps", pattern_bumps, builtin=True, params=[
    {"name": "size", "label": "Bump size", "min": 0.1, "max": 1.0, "step": 0.05, "default": 0.5,
     "doc": "radius of a bump compared with the spacing (Scale); about 0.5 and up and they touch"},
    {"name": "shape", "label": "Roundness", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5,
     "doc": "0 = soft domes that melt into the skin, 1 = round beads"},
    {"name": "vary", "label": "Size variety", "min": 0.0, "max": 0.9, "step": 0.05, "default": 0.3},
    dict(_JITTER, default=0.8),
    {"name": "direction", "label": "Rows point", "options": list(DIRECTIONS), "default": "down",
     "doc": "for rows: the direction the rows are stacked along (rows_across) or run along (rows_along)"}] + _LAYOUT_PARAMS,
    doc="Round bumps scattered over the surface, like toad skin, goosebumps or pebbled leather, or set in rows like studs.")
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
    dict(_JITTER, default=0.6)] + [dict(q, default=0.8) if q["name"] == "row_gap" else q for q in _LAYOUT_PARAMS],
    doc="Overlapping scales, like a reptile or fish. Each scale lifts toward its tip, which lies over the next one. "
        "In rows (rows_across) they sit like a snake's or a fish's.")
register_pattern("spikes", "Spikes", pattern_spikes, builtin=True, height=1.5, sites=True, falloff=0.1, params=[
    {"name": "direction", "label": "Direction", "options": list(DIRECTIONS), "default": "up",
     "doc": "the way the spikes lean, and the direction the rows go"},
    {"name": "base", "label": "Base width", "min": 0.1, "max": 1.5, "step": 0.05, "default": 0.6,
     "doc": "width of a spike's base compared with the spacing (Scale)"},
    {"name": "thorn", "label": "Thorn shape", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.4,
     "doc": "0 = straight cones, 1 = thin curved thorns"},
    {"name": "lean", "label": "Lean", "min": -80.0, "max": 80.0, "step": 1.0, "default": 0.0,
     "doc": "degrees the spikes lean toward Direction (negative = away from it)"},
    {"name": "vary", "label": "Size variety", "min": 0.0, "max": 0.8, "step": 0.05, "default": 0.2},
    dict(_JITTER, default=0.8)] + [dict(q, default="rows_along") if q["name"] == "layout" else q for q in _LAYOUT_PARAMS],
    doc="Pointed spikes, one per vertex so the tips stay sharp, in rows (a ridge down a back, rings around a tail) or "
        "scattered. Select vertices on spikes in Edit Mode to make single ones taller, shorter, wider, lean or go.")


def run_pattern(pid, P, N, scale, seed, params, picks=None, edge=None, allowed=None):
    """heights (n,) or offset vectors (n, 3) for the points P; picks: [{"p": world position, size, height, lean, off}]"""
    pat = PATTERNS.get(pid)
    if pat is None:
        raise RuntimeError("unknown pattern '%s' (was it in a tools file that is gone?)" % pid)
    full = full_params(pid, params)
    sites = None
    chunk = CHUNK
    if uses_sites(pid, full):
        sites = apply_picks(place_sites(P, N, scale, seed, full, edge, pat.get("sites"), allowed), picks)
        chunk = max(500, min(CHUNK, int(3e6 / max(1, sites.max_cell(2.0 * scale)))))
    out = None
    for s in range(0, len(P), chunk):
        e = s + chunk
        h = np.asarray(pat["fn"](Ctx(P[s:e], N[s:e], scale, seed, full, sites)), dtype=np.float64)
        if h.ndim == 2 and h.shape == (len(P[s:e]), 3):
            pass
        else:
            h = h.reshape(-1)
            if len(h) != len(P[s:e]):
                raise RuntimeError("pattern '%s' gave %d heights for %d points" % (pid, len(h), len(P[s:e])))
        if out is None:
            out = np.zeros((len(P),) + h.shape[1:])
        elif out.ndim != h.ndim:
            raise RuntimeError("pattern '%s' mixed heights and offsets" % pid)
        out[s:e] = h
    if out is None:
        out = np.zeros(len(P))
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


def _region_world(ob, layer):
    """the layer's vertices with world positions and normals: (verts, border, Pw (all), Nw (all), R, T, Rinv)"""
    me = ob.data
    B = basis_co(me)
    verts, border = _layer_region(me, layer)
    R, T = _world(ob)
    Pw = B @ R.T + T
    try:
        Rinv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        raise RuntimeError("the object's scale is zero on some axis")
    Nl = vertex_normals(B, me)
    Nw = Nl @ Rinv                                       # normals go by the inverse transpose
    Nw /= np.maximum(np.linalg.norm(Nw, axis=1), 1e-12)[:, None]
    return verts, border, Pw, Nw, R, T, Rinv


def _layer_edge(ob, layer):
    faces = np.where(((face_ints(ob.data, MASK) >> int(layer["bit"])) & 1).astype(bool))[0]
    return edge_length(ob, faces)


def _picks_world(ob, layer):
    R, T = _world(ob)
    out = []
    for pk in layer.get("picks", []):
        q = dict(pk)
        q["p"] = np.asarray(pk["co"], dtype=np.float64) @ R.T + T
        out.append(q)
    return out


def layer_sites(ob, layer, drop=False):
    """the layer's placed sites (world), with its picks applied; vid = mesh vertex index. None if it has none."""
    verts, _border, Pw, Nw, R, T, Rinv = _region_world(ob, layer)
    pid = layer["pattern"]
    pat = PATTERNS.get(pid)
    if pat is None:
        raise RuntimeError("unknown pattern '%s'" % pid)
    full = full_params(pid, layer.get("params", {}))
    if not uses_sites(pid, full):
        return None
    st = place_sites(Pw[verts], Nw[verts], max(float(layer["scale"]), 1e-6), int(layer.get("seed", 0)), full,
                     _layer_edge(ob, layer), pat.get("sites"), allowed=~np.isin(verts, _border))
    apply_picks(st, _picks_world(ob, layer), drop=drop)
    st.vid = verts[st.vid]
    return st


def compute_offsets(ob, layer):
    """the layer's displacement of every vertex, in the mesh's own (local) space"""
    me = ob.data
    n = len(me.vertices)
    off = np.zeros((n, 3))
    verts, border, Pw, Nw, R, T, Rinv = _region_world(ob, layer)
    if len(verts) == 0:
        return off, 0
    scale = max(float(layer["scale"]), 1e-6)
    pid, prm = layer["pattern"], layer.get("params", {})
    picks = _picks_world(ob, layer)
    edge = _layer_edge(ob, layer) if uses_sites(pid, full_params(pid, prm)) else None
    h = run_pattern(pid, Pw[verts], Nw[verts], scale, int(layer.get("seed", 0)), prm, picks=picks, edge=edge,
                    allowed=~np.isin(verts, border))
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
    if h.ndim == 2:
        dw = (float(layer["height"]) * fade)[:, None] * h
    else:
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
             "height": float(p["height"]) if p.get("height") is not None else PATTERNS[pid].get("height", 0.25) * scale,
             "falloff": float(p["falloff"]) if p.get("falloff") is not None else PATTERNS[pid].get("falloff", 1.0) * scale,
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


def _selected_verts(ob):
    me = ob.data
    if ob.mode == "EDIT":
        ob.update_from_editmode()
    s = np.zeros(len(me.vertices), dtype=bool)
    me.vertices.foreach_get("select", s)
    return np.where(s)[0]


PICK_ACTIONS = ("set", "remove", "restore", "clear")


def pick(ob, p):
    """change single features (spikes, or scales and bumps in rows) of a layer: the ones under the selected vertices.
    p: name, action set|remove|restore|clear, and for set any of size, height (factors, 1 = as set), lean (degrees,
    added to the layer's), verts (vertex indices; default: the vertices selected in Edit Mode)"""
    action = str(p.get("action", "set"))
    if action not in PICK_ACTIONS:
        raise RuntimeError("action must be one of " + ", ".join(PICK_ACTIONS))
    was_edit = ob.mode == "EDIT"
    sel = np.asarray(p["verts"], dtype=np.int64) if p.get("verts") is not None else _selected_verts(ob)
    weights._need_object_mode(ob)
    d = get_data(ob)
    _i, ly = find_layer(d, str(p.get("name")))
    me = ob.data
    picks = ly.setdefault("picks", [])
    if action == "clear":
        n_changed = len(picks)
        ly["picks"] = []
    else:
        st = layer_sites(ob, ly, drop=False)
        if st is None:
            raise RuntimeError("'%s' has no single features to pick: use Spikes, or a Layout with rows" % ly["name"])
        if len(sel) and (sel.min() < 0 or sel.max() >= len(me.vertices)):
            raise RuntimeError("vertex index out of range")
        if len(sel) == 0 or len(st.pos) == 0:
            raise RuntimeError("no vertices selected: in Edit Mode, select vertices on the ones to change")
        R, T = _world(ob)
        B = basis_co(me)
        Pw = B[sel] @ R.T + T
        kd = kdtree.KDTree(len(st.pos))
        for i, q in enumerate(st.pos):
            kd.insert(q, i)
        kd.balance()
        reach = 0.6 * st.gap
        hit = sorted({kd.find(q)[1] for q in Pw if kd.find(q)[2] <= reach})
        if not hit:
            raise RuntimeError("the selected vertices are not on any of '%s' (select vertices on or next to them)" % ly["name"])
        wp = [np.asarray(pk["co"], dtype=np.float64) @ R.T + T for pk in picks]
        for i in hit:
            found = None
            for j, q in enumerate(wp):
                if np.linalg.norm(q - st.pos[i]) <= 0.45 * st.gap:
                    found = j
                    break
            if action == "restore":
                if found is not None:
                    picks.pop(found)
                    wp.pop(found)
                continue
            if found is None:
                picks.append({"co": [float(x) for x in B[st.vid[i]]], "size": 1.0, "height": 1.0, "lean": 0.0, "off": False})
                wp.append(st.pos[i])
                found = len(picks) - 1
            pk = picks[found]
            if action == "remove":
                pk["off"] = True
            else:
                for k in ("size", "height", "lean"):
                    if p.get(k) is not None:
                        pk[k] = float(p[k])
                pk["off"] = False
        n_changed = len(hit)
    _undo(p, "texture picks")
    update_keys(ob, d, only=ly["name"])
    _store(ob, d)
    if was_edit and p.get("back_to_edit", True):
        try:
            bpy.ops.object.mode_set(mode="EDIT")
        except Exception:
            pass
    what = {"set": "changed", "remove": "removed", "restore": "restored", "clear": "reset all"}[action]
    return "%s %d of '%s'" % (what, n_changed, ly["name"])


def pick_start(ob, p):
    """show the layer in Edit Mode (its shape key active) with nothing selected, ready to pick single features"""
    weights._need_object_mode(ob)
    d = get_data(ob)
    _i, ly = find_layer(d, str(p.get("name")))
    me = ob.data
    kbs = me.shape_keys.key_blocks if me.shape_keys else None
    if kbs is not None and kbs.get(TX_PREFIX + ly["name"]) is not None:
        ob.active_shape_key_index = list(kbs).index(kbs[TX_PREFIX + ly["name"]])
        ob.show_only_shape_key = False
    for coll in (me.vertices, me.edges, me.polygons):
        coll.foreach_set("select", np.zeros(len(coll), dtype=bool))
    me.update()
    try:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="VERT")
    except Exception:
        pass
    return "Edit Mode with '%s' showing: select vertices on the ones to change, then use the single-feature buttons" % ly["name"]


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
        vsel = int(getattr(me, "total_vert_sel", 0))
    else:
        s = np.zeros(len(me.polygons), dtype=bool)
        me.polygons.foreach_get("select", s)
        sel = int(s.sum())
        s = np.zeros(len(me.vertices), dtype=bool)
        me.vertices.foreach_get("select", s)
        vsel = int(s.sum())
    layers = []
    for ly in d["layers"]:
        kb = me.shape_keys.key_blocks.get(TX_PREFIX + ly["name"]) if me.shape_keys else None
        x = {k: ly.get(k) for k in ("name", "pattern", "detail", "scale", "height", "falloff", "seed", "smooth", "params", "verts")}
        x["picks"] = len(ly.get("picks", []))
        x["sites"] = uses_sites(ly["pattern"], full_params(ly["pattern"], ly.get("params", {})))
        x["faces"] = len(ly["faces"])
        x["strength"] = float(kb.value) if kb is not None else None
        layers.append(x)
    return {"target": ob.name, "layers": layers, "selected": sel, "selected_verts": vsel, "mode": ob.mode, "verts": len(me.vertices),
            "default_scale": default_scale(ob), "edited": edited_since(ob, d) if d["layers"] else "", "base": d.get("base", "")}


def refresh():
    import time
    from . import core
    now = time.time()
    if now - CACHED["last"] < 0.4:
        return
    if CACHED.get("events") == core.EVENTS["n"] and now - CACHED["last"] < 2.0:
        return                      # nothing reported changed: reading a big mesh's selection every 0.4 s froze Blender
    ob = body()
    if CACHED.get("events") == core.EVENTS["n"] and ob is not None and len(ob.data.vertices) > 150000 and ob.mode != "EDIT":
        return
    CACHED["events"] = core.EVENTS["n"]
    CACHED["last"] = now
    try:
        CACHED["data"] = summary(body())
    except Exception as ex:
        CACHED["data"] = {"error": str(ex), "layers": []}


def patterns_info():
    return [{"id": v["id"], "label": v["label"], "doc": v["doc"], "params": v["params"], "height": v.get("height", 0.25),
             "falloff": v.get("falloff", 1.0), "sites": v.get("sites", False)} for v in PATTERNS.values()]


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


def op_pick(p):
    return pick(_need_mesh(), p)


def op_pick_start(p):
    return pick_start(_need_mesh(), p)


OPS.update({"tx_add": op_add, "tx_set": op_set, "tx_remove": op_remove, "tx_bake": op_bake, "tx_select": op_select,
            "tx_pick": op_pick, "tx_pick_start": op_pick_start})
assert TX_PREFIX in OWN_PREFIXES
