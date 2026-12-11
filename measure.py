"""Tape measure: height, width, depth and girths (neck, chest, waist, hips, thigh, calf) of the shaped body, like a tailor's tape.

A girth is measured by slicing the mesh at a height and wrapping a tape around the loop there (its convex outline, which is what a
real tape does over hollows). With a rig, each girth is searched for between the right joints, like a tailor: the chest and hips are the
widest, the waist and neck the narrowest, and skin nearer an arm bone than the spine is left out of torso girths. With no rig, fixed
fractions of the height are used. A custom height (percent of the body's height) can be added.
Measured on the rest pose with all sliders applied (posing doesn't change it), in Blender units shown as cm (1 unit = 1 m).
"""
import time

import numpy as np

from .core import OPS, EXTRA_STATE, TICKERS, CACHE, body, rig
from .symmetry import side_of_name

LEVELS = [("Neck", 0.835), ("Chest", 0.72), ("Waist", 0.615), ("Hips", 0.52), ("Thigh", 0.42), ("Calf", 0.2)]    # used when there's no rig
STATE = {"live": False, "result": {}, "sig": None, "last": 0.0, "custom": None, "error": ""}


def _hull_perimeter(pts):
    """perimeter of the convex outline of 2D points (monotone chain)"""
    pts = sorted(set((round(float(x), 6), round(float(y), 6)) for x, y in pts))
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    return float(np.linalg.norm(hull - np.roll(hull, -1, axis=0), axis=1).sum())


def _loops_at(P, tris, h):
    """slice the triangles at height h; return a list of point arrays, one per connected loop"""
    z = P[:, 2] - h
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)                         # no vertex exactly on the plane
    e = np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=1)    # (T, 3, 2)
    cut = (z[e[:, :, 0]] * z[e[:, :, 1]]) < 0                         # (T, 3)
    tsel = cut.sum(axis=1) == 2
    if not tsel.any():
        return []
    e, cut = e[tsel], cut[tsel]
    a = np.minimum(e[:, :, 0], e[:, :, 1])
    b = np.maximum(e[:, :, 0], e[:, :, 1])
    key = a.astype(np.int64) * (len(P) + 1) + b                     # one id per mesh edge
    ends = np.stack([key[i][cut[i]] for i in range(len(key))])        # (S, 2): the two cut edges of each triangle
    uniq, inv = np.unique(ends, return_inverse=True)
    inv = inv.reshape(-1, 2)
    ea, eb = uniq // (len(P) + 1), uniq % (len(P) + 1)
    t = z[ea] / (z[ea] - z[eb])
    pts = P[ea] + (P[eb] - P[ea]) * t[:, None]
    parent = list(range(len(uniq)))                                   # union-find over the cut points

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in inv:
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[ri] = rj
    groups = {}
    for i in range(len(uniq)):
        groups.setdefault(find(i), []).append(i)
    return [pts[idx][:, :2] for idx in groups.values() if len(idx) >= 3]


def _seg_dist(X, a, b):
    ab = b - a
    t = np.clip(((X - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(X - (a + t[:, None] * ab), axis=1)


def _find(bones, words, side=None):
    """z of the joint of the first bone whose name contains one of the words (and has the right side, if asked)"""
    for w in words:
        for name, h, _t in bones:
            low = name.lower()
            if w in low and (side is None or side_of_name(name) == side) and (side is not None or side_of_name(name) is None):
                return float(h[2])
    return None


def _rig_bones(ob):
    r = rig()
    if r is None:
        return []
    MR = r.matrix_world
    return [(b.name, np.array(MR @ b.head_local), np.array(MR @ b.tail_local)) for b in r.data.bones]


def _girth(P, tris, z, bones, keep):
    """tape length at height z. keep = "torso": only skin nearest a middle bone (so arms hanging close don't count);
    "leg": the biggest loop around one leg; None: the biggest loop"""
    loops = _loops_at(P, tris, z)
    if not loops or not bones or keep is None:
        return max((_hull_perimeter(l) for l in loops), default=0.0)
    best = 0.0
    for l in loops:
        X = np.column_stack([l, np.full(len(l), z)])
        D = np.stack([_seg_dist(X, h, t) for _n, h, t in bones], axis=1)
        near = np.argmin(D, axis=1)
        names = [bones[i][0] for i in near]
        side = [side_of_name(n) for n in names]
        is_leg = [any(w in n.lower() for w in LEG_WORDS) for n in names]
        if keep == "torso":                                          # leave out skin that belongs to an arm (or an ear, a hand...)
            pts = l[[sd is None or lg for sd, lg in zip(side, is_leg)]]
            if len(pts) >= 3:
                best = max(best, _hull_perimeter(pts))
            continue
        for sd in ("L", "R"):                                        # one leg at a time, even where the thighs touch and the loops join
            m = np.array([x == sd for x in side])                    # (a hand hanging next to the thigh still counts as that side)
            if m.sum() >= 3 and np.array(is_leg)[m].mean() > 0.5:
                best = max(best, _hull_perimeter(l[m]))
    return best


LEG_WORDS = ("hip", "thigh", "upleg", "upperleg", "knee", "shin", "calf", "lowerleg", "leg", "ankle", "foot")


def _bands(bones, lo, height):
    """name -> (z from, z to, widest or narrowest, what to keep), from the rig's joints when it has the usual ones"""
    neck = _find(bones, ("neck",))
    head = _find(bones, ("head",))
    chest = _find(bones, ("upperchest", "chest", "spine2", "spine_02", "spine.002"))
    sh = _find(bones, ("shoulder", "clavicle", "upperarm", "upper_arm"), "L") or _find(bones, ("shoulder", "clavicle", "upperarm", "upper_arm"), "R")
    hip = _find(bones, ("hip", "thigh", "upleg", "upperleg", "upper_leg"), "L") or _find(bones, ("hip", "thigh", "upleg", "upperleg"), "R")
    knee = _find(bones, ("knee", "shin", "calf", "lowerleg", "lower_leg"), "L") or _find(bones, ("knee", "shin", "calf", "lowerleg"), "R")
    ankle = _find(bones, ("ankle", "foot"), "L") or _find(bones, ("ankle", "foot"), "R")
    if None in (neck, head, chest, sh, hip, knee, ankle) or not (ankle < knee < hip < chest < sh and neck < head):
        b = {}
        for name, f in LEVELS:                                       # no usable rig: fixed heights for a standing human
            z = lo + f * height
            b[name] = (z, z, "max", None)
        return b
    return {"Neck": (neck, neck + 0.6 * (head - neck), "min", "torso"),
            "Chest": (chest, sh - 0.2 * (sh - chest), "max", "torso"),
            "Waist": (hip + 0.3 * (chest - hip), chest, "min", "torso"),
            "Hips": (hip - 0.15 * (hip - knee), hip + 0.25 * (chest - hip), "max", "torso"),
            "Thigh": (knee + 0.55 * (hip - knee), hip - 0.08 * (hip - knee), "max", "leg"),
            "Calf": (ankle + 0.3 * (knee - ankle), knee - 0.1 * (knee - ankle), "max", "leg")}


def measure(ob, extra_levels=()):
    base, mix, _kb = CACHE.basis_arrays(ob)
    M = np.array([list(r) for r in ob.matrix_world], dtype=np.float64)
    P = mix @ M[:3, :3].T + M[:3, 3]
    me = ob.data
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    tris = t.reshape(-1, 3)
    lo, hi = P.min(axis=0), P.max(axis=0)
    height = float(hi[2] - lo[2])
    out = {"Height": height, "Width (widest)": float(hi[1] - lo[1]), "Depth (front to back)": float(hi[0] - lo[0])}
    if height <= 1e-6:
        return out
    bones = _rig_bones(ob)
    for name, (z0, z1, kind, keep) in _bands(bones, float(lo[2]), height).items():
        vals = [_girth(P, tris, z, bones, keep) for z in np.linspace(z0, z1, 7 if z1 > z0 else 1)]
        vals = [v for v in vals if v > 0]
        if vals:
            out["%s girth" % name] = max(vals) if kind == "max" else min(vals)
    for name, f in extra_levels:
        v = _girth(P, tris, lo[2] + f * height, bones, None)
        if v > 0:
            out["%s girth" % name] = v
    return out


def _sig(ob):
    """changes when the rest shape changes (not when the rig is posed or animated)"""
    sk = ob.data.shape_keys
    vals = tuple(round(kb.value, 5) for kb in sk.key_blocks) if sk is not None else ()
    return (ob.name, len(ob.data.vertices), vals, STATE["custom"], tuple(round(x, 5) for x in ob.matrix_world.to_translation()),
            tuple(round(x, 5) for x in ob.matrix_world.to_scale()))


def _run():
    ob = body()
    if ob is None:
        raise RuntimeError("pick a mesh first (Target, or select one in Blender)")
    extra = [("Custom (%d%%)" % round(STATE["custom"] * 100), STATE["custom"])] if STATE["custom"] else []
    STATE["result"] = {k: round(v * 100, 1) for k, v in measure(ob, extra).items()}    # cm
    STATE["sig"] = _sig(ob)
    STATE["error"] = ""
    return STATE["result"]


def op_measure(p=None):
    p = p or {}
    if "live" in p:
        STATE["live"] = bool(p["live"])
    if "custom" in p:
        c = p["custom"]
        STATE["custom"] = None if c in (None, "", 0) else max(0.01, min(0.99, float(c) / 100.0))
    r = _run()
    return "measured %s: height %.1f cm" % (body().name, r.get("Height", 0))


def tick():
    """live mode: measure again after the body's shape changes (at most twice a second)"""
    if not STATE["live"] or time.time() - STATE["last"] < 0.5:
        return
    STATE["last"] = time.time()
    ob = body()
    if ob is None or _sig(ob) == STATE["sig"]:
        return
    try:
        _run()
    except Exception as ex:
        STATE["error"] = str(ex)
        STATE["sig"] = _sig(ob)


TICKERS.append(tick)
EXTRA_STATE["measure"] = lambda: {"live": STATE["live"], "result": dict(STATE["result"]), "error": STATE["error"],
                                  "custom": round(STATE["custom"] * 100) if STATE["custom"] else 0}
OPS["measure"] = op_measure
