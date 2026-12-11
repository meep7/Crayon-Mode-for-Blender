"""Weight heatmap + weight fixing tools.

Overlay modes (colours on the mirror): weights of one bone, stretch (how much the skin is stretched/squashed in the current pose),
problems (no weights, more than 4 bones, weights not adding up to 1). Fix tools: smooth, normalize, limit to N bones, fill unweighted.
"""
import numpy as np
import bpy

from .core import OVERLAY, HEAT_SUM_HOOK, HEAT_BUILD_HOOK, EXTRA_OVERLAYS, EXTRA_STATE, OPS, CACHE, body

STATS = {"text": "", "unweighted": 0, "over_limit": 0, "not_one": 0, "groups": 0}
_adj = {"key": None, "E": None, "cnt": None}
_last = {"W": None}


def edges_of(ob):
    me = ob.data
    key = (ob.name, len(me.vertices), len(me.edges))
    if _adj["key"] != key:
        e = np.empty(len(me.edges) * 2, dtype=np.int32)
        me.edges.foreach_get("vertices", e)
        E = e.reshape(-1, 2)
        n = len(me.vertices)
        cnt = np.bincount(E[:, 0], minlength=n) + np.bincount(E[:, 1], minlength=n)
        _adj.update(key=key, E=E, cnt=np.maximum(cnt, 1).astype(np.float64))
    return _adj["E"], _adj["cnt"]


def weight_matrix(ob):
    me = ob.data
    n = len(me.vertices)
    G = len(ob.vertex_groups)
    W = np.zeros((n, max(G, 1)))
    for v in me.vertices:
        for ge in v.groups:
            W[v.index, ge.group] = ge.weight
    return W


def neighbor_avg(ob, W):
    E, cnt = edges_of(ob)
    n = W.shape[0]
    out = np.zeros_like(W)
    for g in range(W.shape[1]):
        out[:, g] = np.bincount(E[:, 0], weights=W[E[:, 1], g], minlength=n) + np.bincount(E[:, 1], weights=W[E[:, 0], g], minlength=n)
    return out / cnt[:, None]


def write_weights(ob, Wn, Wo, eps=1e-4):
    """write only the vertices that changed"""
    groups = list(ob.vertex_groups)
    changed = np.where(np.abs(Wn - Wo).max(axis=1) > 1e-6)[0]
    for i in changed:
        i = int(i)
        for g in range(len(groups)):
            new, old = Wn[i, g], Wo[i, g]
            if new > eps:
                groups[g].add([i], float(new), "REPLACE")
            elif old > eps:
                groups[g].remove([i])
    ob.data.update()
    return len(changed)


def checksum(ob):
    if OVERLAY["mode"] not in ("weights", "problems"):
        return 0.0
    W = weight_matrix(ob)
    _last["W"] = W
    n = W.shape[0]
    return float((W * (1.0 + (np.arange(n) % 13)[:, None] * 0.07 + np.arange(W.shape[1])[None, :] * 0.031)).sum())


def analyse(W, limit=4):
    s = W.sum(axis=1)
    unweighted = s < 1e-6
    over = (W > 1e-4).sum(axis=1) > limit
    not_one = (~unweighted) & (np.abs(s - 1.0) > 0.02)
    return unweighted, over, not_one


def heat_build(ob, rest, posed, tris):
    mode = OVERLAY["mode"]
    n = len(ob.data.vertices)
    if mode in EXTRA_OVERLAYS:
        return EXTRA_OVERLAYS[mode]["build"](ob, rest, posed, tris)
    if mode == "stretch":
        E, _cnt = edges_of(ob)
        l0 = np.linalg.norm(rest[E[:, 1]] - rest[E[:, 0]], axis=1)
        l1 = np.linalg.norm(posed[E[:, 1]] - posed[E[:, 0]], axis=1)
        r = np.abs(l1 / np.maximum(l0, 1e-9) - 1.0)
        h = np.zeros(n)
        np.maximum.at(h, E[:, 0], r)
        np.maximum.at(h, E[:, 1], r)
        return np.clip(h / 0.4, 0.0, 1.0)
    W = _last["W"] if _last["W"] is not None and _last["W"].shape[0] == n else weight_matrix(ob)
    if mode == "weights":
        g = ob.vertex_groups.get(OVERLAY["bone"])
        return W[:, g.index].copy() if g is not None else np.zeros(n)
    if mode == "problems":
        un, over, not1 = analyse(W)
        h = np.zeros(n)
        h[not1] = 0.6
        h[over] = 0.8
        h[un] = 1.0
        return h
    return np.zeros(n)


HEAT_SUM_HOOK[0] = checksum
HEAT_BUILD_HOOK[0] = heat_build


def refresh_stats(ob):
    W = weight_matrix(ob)
    un, over, not1 = analyse(W)
    names = {b.name for b in bpy.data.objects[ob.parent.name].data.bones} if (ob.parent is not None and ob.parent.type == "ARMATURE") else set()
    orphan = [g.name for g in ob.vertex_groups if names and g.name not in names]
    STATS.update(unweighted=int(un.sum()), over_limit=int(over.sum()), not_one=int(not1.sum()), groups=len(ob.vertex_groups))
    STATS["text"] = "%d with no weights, %d with more than 4 bones, %d not adding up to 1%s" % (
        STATS["unweighted"], STATS["over_limit"], STATS["not_one"], ("; groups with no bone: " + ", ".join(orphan)) if orphan else "")
    return STATS["text"]


EXTRA_STATE["weights"] = lambda: dict(STATS)


def _need_object_mode(ob):
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _undo(msg):
    try:
        bpy.ops.ed.undo_push(message="Crayon: " + msg)
    except Exception:
        pass


def op_overlay(p):
    mode = p.get("mode", "none")
    if mode not in ("none", "weights", "stretch", "problems") and mode not in EXTRA_OVERLAYS:
        raise RuntimeError("unknown overlay " + str(mode))
    OVERLAY["mode"] = mode
    if p.get("bone"):
        OVERLAY["bone"] = p["bone"]
    ob = body()
    if mode == "problems" and ob is not None:
        return "problems in red/orange: " + refresh_stats(ob)
    if mode in EXTRA_OVERLAYS:
        return EXTRA_OVERLAYS[mode]["label"]()
    return {"none": "overlay off", "weights": "weights of " + OVERLAY["bone"] + " (blue = 0, red = 1)",
            "stretch": "stretch (blue = fine, red = stretched or squashed by 40% or more)"}[mode]


def op_check(_p=None):
    ob = body()
    OVERLAY["mode"] = "problems"
    return "problems in red/orange: " + refresh_stats(ob)


def op_normalize(_p=None):
    ob = body()
    _need_object_mode(ob)
    _undo("normalize weights")
    W = weight_matrix(ob)
    s = W.sum(axis=1)
    Wn = W / np.maximum(s, 1e-9)[:, None]
    Wn[s < 1e-6] = 0.0
    k = write_weights(ob, Wn, W)
    return "normalized: %d vertices changed. %s" % (k, refresh_stats(ob))


def op_limit(p):
    ob = body()
    _need_object_mode(ob)
    _undo("limit weights")
    lim = max(1, int(p.get("max", 4)))
    W = weight_matrix(ob)
    Wn = W.copy()
    order = np.argsort(-Wn, axis=1)
    drop = order[:, lim:]
    rows = np.arange(Wn.shape[0])[:, None]
    Wn[rows, drop] = 0.0
    s = Wn.sum(axis=1)
    Wn = Wn / np.maximum(s, 1e-9)[:, None]
    Wn[s < 1e-6] = 0.0
    k = write_weights(ob, Wn, W)
    return "limited to %d bones per vertex: %d vertices changed. %s" % (lim, k, refresh_stats(ob))


def op_smooth(p):
    ob = body()
    _need_object_mode(ob)
    _undo("smooth weights")
    its = max(1, int(p.get("iterations", 2)))
    st = float(p.get("strength", 0.5))
    bone = p.get("bone") or "*"
    W = weight_matrix(ob)
    Wn = W.copy()
    if bone == "*":
        for _ in range(its):
            Wn = (1.0 - st) * Wn + st * neighbor_avg(ob, Wn)
        s = Wn.sum(axis=1)
        Wn = Wn / np.maximum(s, 1e-9)[:, None]
        Wn[s < 1e-6] = 0.0
    else:
        g = ob.vertex_groups.get(bone)
        if g is None:
            raise RuntimeError("no vertex group " + bone)
        gi = g.index
        for _ in range(its):
            col = Wn[:, gi:gi + 1]
            Wn[:, gi:gi + 1] = (1.0 - st) * col + st * neighbor_avg(ob, col)
        others = np.delete(Wn, gi, axis=1)
        so = others.sum(axis=1)
        target = np.clip(1.0 - Wn[:, gi], 0.0, 1.0)
        scale = np.where(so > 1e-9, target / np.maximum(so, 1e-9), 0.0)
        others = others * scale[:, None]
        col = np.where((so <= 1e-9) & (W[:, gi] > 1e-6), 1.0, Wn[:, gi])     # a vertex that only had this bone keeps full weight
        Wn = np.insert(others, gi, col, axis=1)
    k = write_weights(ob, Wn, W)
    return "smoothed %s: %d vertices changed" % ("all bones" if bone == "*" else bone, k)


def op_fix_unweighted(_p=None):
    ob = body()
    _need_object_mode(ob)
    _undo("fill unweighted")
    W = weight_matrix(ob)
    Wn = W.copy()
    left = Wn.sum(axis=1) < 1e-6
    start = int(left.sum())
    for _ in range(60):
        if not left.any():
            break
        nb = neighbor_avg(ob, Wn * (~left)[:, None])
        got = left & (nb.sum(axis=1) > 1e-9)
        if not got.any():
            break
        s = nb[got].sum(axis=1)
        Wn[got] = nb[got] / s[:, None]
        left = left & ~got
    k = write_weights(ob, Wn, W)
    return "filled %d of %d unweighted vertices. %s" % (start - int(left.sum()), start, refresh_stats(ob))


OPS.update({"wt_overlay": op_overlay, "wt_check": op_check, "wt_normalize": op_normalize, "wt_limit": op_limit,
            "wt_smooth": op_smooth, "wt_fix_unweighted": op_fix_unweighted})
