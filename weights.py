"""Weight heatmap + weight fixing tools.

Overlay modes (colours on the mirror): weights of one bone, stretch (how much the skin is stretched/squashed in the current pose),
problems (no weights, more than 4 bones, weights not adding up to 1). Fix tools: smooth, normalize, limit to N bones, fill unweighted.
"""
import numpy as np
import bpy

from .core import OVERLAY, HEAT_SUM_HOOK, HEAT_BUILD_HOOK, EXTRA_OVERLAYS, EXTRA_STATE, OPS, CACHE, body, need_body, rig, weight_table, weights_version, weights_changed

NOT_BONES = ("fat_", "muscle_", "bone_")       # body-composition groups: painted areas, not skin weights

STATS = {"text": "", "unweighted": 0, "over_limit": 0, "not_one": 0, "groups": 0}
_adj = {"key": None, "E": None, "cnt": None}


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
    """all weights, (vertices x groups); a copy, so callers may change it"""
    return weight_table(ob).copy()


def bone_columns(ob):
    """indices of the vertex groups that are skin weights: groups named after a bone of the mesh's rig
    (deforming bones, if the rig marks any). Without a rig: every group except the body-composition ones."""
    r = rig()
    if r is not None:
        names = {b.name for b in r.data.bones if b.use_deform} or {b.name for b in r.data.bones}
        cols = [g.index for g in ob.vertex_groups if g.name in names]
    else:
        cols = [g.index for g in ob.vertex_groups if not g.name.startswith(NOT_BONES)]
    return np.array(cols, dtype=np.int64)


def bone_weights(ob, W=None):
    W = weight_table(ob) if W is None else W
    cols = bone_columns(ob)
    if len(cols) == 0:
        return np.zeros((W.shape[0], 1)), cols
    return W[:, cols], cols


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
    weights_changed(ob)
    return len(changed)


def checksum(ob):
    if OVERLAY["mode"] not in ("weights", "problems"):
        return 0.0
    return float(weights_version(ob))         # the weights are read again only after they change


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
    W = weight_table(ob)
    if mode == "weights":
        g = ob.vertex_groups.get(OVERLAY["bone"])
        return W[:, g.index].copy() if g is not None else np.zeros(n)
    if mode == "problems":
        un, over, not1 = analyse(bone_weights(ob, W)[0])
        h = np.zeros(n)
        h[not1] = 0.6
        h[over] = 0.8
        h[un] = 1.0
        return h
    return np.zeros(n)


HEAT_SUM_HOOK[0] = checksum
HEAT_BUILD_HOOK[0] = heat_build


def refresh_stats(ob):
    B, cols = bone_weights(ob)
    un, over, not1 = analyse(B)
    r = rig()
    names = {b.name for b in r.data.bones} if r is not None else set()
    orphan = [g.name for g in ob.vertex_groups if names and g.name not in names and not g.name.startswith(NOT_BONES)]
    STATS.update(unweighted=int(un.sum()), over_limit=int(over.sum()), not_one=int(not1.sum()), groups=len(ob.vertex_groups))
    STATS["text"] = "%d with no weights, %d with more than 4 bones, %d not adding up to 1%s" % (
        STATS["unweighted"], STATS["over_limit"], STATS["not_one"], ("; groups with no bone: " + ", ".join(orphan)) if orphan else "")
    return STATS["text"]


EXTRA_STATE["weights"] = lambda: dict(STATS)


def _need_object_mode(ob):
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _undo(msg):
    """kept for tool files that call it; the page's commands get their undo step after the change (core.Link.after_change)"""
    return None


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
    ob = need_body()
    OVERLAY["mode"] = "problems"
    return "problems in red/orange: " + refresh_stats(ob)


def _need_bones(ob, W):
    B, cols = bone_weights(ob, W)
    if len(cols) == 0:
        raise RuntimeError("%s has no skin-weight groups (vertex groups named after the rig's bones)" % ob.name)
    return B, cols


def op_normalize(_p=None):
    ob = need_body()
    _need_object_mode(ob)
    W = weight_matrix(ob)
    B, cols = _need_bones(ob, W)
    s = B.sum(axis=1)
    Bn = B / np.maximum(s, 1e-9)[:, None]
    Bn[s < 1e-6] = 0.0
    Wn = W.copy()
    Wn[:, cols] = Bn
    k = write_weights(ob, Wn, W)
    return "normalized: %d vertices changed. %s" % (k, refresh_stats(ob))


def op_limit(p):
    ob = need_body()
    _need_object_mode(ob)
    lim = max(1, int(p.get("max", 4)))
    W = weight_matrix(ob)
    B, cols = _need_bones(ob, W)
    Bn = B.copy()
    order = np.argsort(-Bn, axis=1)
    drop = order[:, lim:]
    rows = np.arange(Bn.shape[0])[:, None]
    Bn[rows, drop] = 0.0
    s = Bn.sum(axis=1)
    Bn = Bn / np.maximum(s, 1e-9)[:, None]
    Bn[s < 1e-6] = 0.0
    Wn = W.copy()
    Wn[:, cols] = Bn
    k = write_weights(ob, Wn, W)
    return "limited to %d bones per vertex: %d vertices changed. %s" % (lim, k, refresh_stats(ob))


def op_smooth(p):
    ob = need_body()
    _need_object_mode(ob)
    its = max(1, int(p.get("iterations", 2)))
    st = float(p.get("strength", 0.5))
    bone = p.get("bone") or "*"
    W = weight_matrix(ob)
    Wn = W.copy()
    if bone == "*":
        B, cols = _need_bones(ob, W)
        Bn = B.copy()
        for _ in range(its):
            Bn = (1.0 - st) * Bn + st * neighbor_avg(ob, Bn)
        s = Bn.sum(axis=1)
        Bn = Bn / np.maximum(s, 1e-9)[:, None]
        Bn[s < 1e-6] = 0.0
        Wn[:, cols] = Bn
    else:
        g = ob.vertex_groups.get(bone)
        if g is None:
            raise RuntimeError("no vertex group " + bone)
        gi = g.index
        cols = list(bone_columns(ob))
        if gi not in cols:                                   # not a skin-weight group (e.g. fat_belly): smooth just that group
            col = Wn[:, gi:gi + 1]
            for _ in range(its):
                col = (1.0 - st) * col + st * neighbor_avg(ob, col)
            Wn[:, gi:gi + 1] = col
        else:
            B = Wn[:, cols]
            bi = cols.index(gi)
            for _ in range(its):
                c = B[:, bi:bi + 1]
                B[:, bi:bi + 1] = (1.0 - st) * c + st * neighbor_avg(ob, c)
            others = np.delete(B, bi, axis=1)
            so = others.sum(axis=1)
            target = np.clip(1.0 - B[:, bi], 0.0, 1.0)
            scale = np.where(so > 1e-9, target / np.maximum(so, 1e-9), 0.0)
            others = others * scale[:, None]
            c = np.where((so <= 1e-9) & (W[:, gi] > 1e-6), 1.0, B[:, bi])     # a vertex that only had this bone keeps full weight
            Wn[:, cols] = np.insert(others, bi, c, axis=1)
    k = write_weights(ob, Wn, W)
    return "smoothed %s: %d vertices changed" % ("all bones" if bone == "*" else bone, k)


def op_fix_unweighted(_p=None):
    ob = need_body()
    _need_object_mode(ob)
    W = weight_matrix(ob)
    B, cols = _need_bones(ob, W)
    Wn = B.copy()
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
    Wfull = W.copy()
    Wfull[:, cols] = Wn
    write_weights(ob, Wfull, W)
    return "filled %d of %d unweighted vertices. %s" % (start - int(left.sum()), start, refresh_stats(ob))


OPS.update({"wt_overlay": op_overlay, "wt_check": op_check, "wt_normalize": op_normalize, "wt_limit": op_limit,
            "wt_smooth": op_smooth, "wt_fix_unweighted": op_fix_unweighted})
