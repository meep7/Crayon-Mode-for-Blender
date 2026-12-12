"""Symmetry: a colour overlay that shows where the body is lopsided, and a tool that mirrors skin weights from one side to the other.

The mirror plane goes through the mesh object's origin. Deosin's plane is X-Z (left is -Y); a mesh made the Blender way (facing -Y)
mirrors across Y-Z. "auto" picks whichever of the two fits the mesh better.

Mirror weights: every vertex on the side you copy TO takes the weights of the vertex at its mirror position on the other side, with
left/right group names swapped (shoulderL <-> shoulderR, arm.L <-> arm.R, arm_L <-> arm_R, LeftArm <-> RightArm). Vertices with no
partner within the tolerance are skipped and counted. Vertices on the middle line are left alone.
"""
import re

import numpy as np
from mathutils import kdtree

from .core import OPS, EXTRA_STATE, EXTRA_OVERLAYS, CACHE, OVERLAY, body
from . import weights

STATE = {"axis": "auto", "text": "", "used_axis": "", "score": None}
_cache = {"key": None, "heat": None}

_PAIRS = [(r"(?<=[a-z0-9])L$", "L", "R"), (r"(?<=[a-z0-9])R$", "R", "L"),            # Deosin: shoulderL / shoulderR
          (r"([._ -])L$", "L", "R"), (r"([._ -])R$", "R", "L"),                      # arm.L, arm_L, arm L
          (r"([._ -])l$", "l", "r"), (r"([._ -])r$", "r", "l"),
          (r"^L([._ -])", "L", "R"), (r"^R([._ -])", "R", "L"),                      # L_arm
          (r"Left", "Left", "Right"), (r"Right", "Right", "Left"),
          (r"left", "left", "right"), (r"right", "right", "left")]


def mirror_group_name(name):
    """the name of the other side's group, or None for a middle group"""
    for pat, a, b in _PAIRS:
        m = re.search(pat, name)
        if m:
            s, e = m.span()
            part = name[s:e]
            return name[:s] + part.replace(a, b) + name[e:]
    return None


def side_of_name(name):
    for pat, a, _b in _PAIRS:
        if re.search(pat, name):
            return "L" if a.lower().startswith("l") else "R"
    return None


def _positions(ob, mixed=True):
    base, mix, _ = CACHE.basis_arrays(ob)
    return np.asarray(mix if mixed else base, dtype=np.float64)


def _mirror_err(P, axis):
    """distance from each vertex's mirror image to the nearest vertex"""
    kd = kdtree.KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    Q = P.copy()
    Q[:, axis] *= -1.0
    return np.array([kd.find(q)[2] for q in Q])


def pick_axis(P):
    if STATE["axis"] in ("x", "y"):
        return 0 if STATE["axis"] == "x" else 1
    sample = P[:: max(1, len(P) // 1500)]                          # a quick look at a sample decides
    ex, ey = _mirror_err(sample, 0).mean(), _mirror_err(sample, 1).mean()
    return 0 if ex < ey else 1


def symmetry_heat(ob, rest, posed, tris):
    """0 = the vertex has a partner exactly at its mirror position, 1 = off by 2% of the body's height or more (rest shape, sliders on)"""
    P = np.asarray(rest, dtype=np.float64)
    key = (ob.name, len(P), round(float(P.sum()), 5), round(float(np.abs(P).sum()), 4), STATE["axis"])
    if _cache["key"] != key:
        ax = pick_axis(P)
        err = _mirror_err(P, ax)
        h = float(P[:, 2].max() - P[:, 2].min()) or 1.0
        _cache.update(key=key, heat=np.clip(err / (0.02 * h), 0.0, 1.0))
        STATE["used_axis"] = "XYZ"[ax]
        off = int((err > 0.005 * h).sum())
        STATE["score"] = round(100.0 * (1.0 - off / max(len(P), 1)), 1)
        STATE["text"] = "left and right compared across the %s axis: %.1f%% of vertices match their mirror; %d are off by 0.5%% of the height or more" % (
            "XY"[ax], STATE["score"], off)
    return _cache["heat"]


def _label():
    ob = body()
    if ob is not None:                                             # main thread (called from the overlay command): measure now
        symmetry_heat(ob, _positions(ob), None, None)
    return "symmetry (blue = matches its mirror, red = off by 2% of the height or more). " + STATE["text"]


EXTRA_OVERLAYS["symmetry"] = {"build": symmetry_heat, "label": _label}


def _left_sign(ob, P, ax):
    """which way along the axis is the character's left? decided from the left/right vertex groups, else the usual convention"""
    W = None
    votes = 0.0
    for g in ob.vertex_groups:
        s = side_of_name(g.name)
        if s is None:
            continue
        if W is None:
            W = weights.weight_matrix(ob)
        w = W[:, g.index]
        if w.sum() < 1e-9:
            continue
        c = float((P[:, ax] * w).sum() / w.sum())
        votes += c if s == "L" else -c
    if abs(votes) > 1e-9:
        return 1.0 if votes > 0 else -1.0
    return -1.0 if ax == 1 else 1.0                                # Deosin: left is -Y; Blender's default (faces -Y): left is +X


def op_axis(p):
    a = str(p.get("axis", "auto")).lower()
    if a not in ("auto", "x", "y"):
        raise RuntimeError("axis must be auto, x or y")
    STATE["axis"] = a
    _cache["key"] = None
    CACHE.sig = None
    return "mirror axis: " + a


def op_mirror_weights(p):
    """p: to = "right" | "left" (the side that gets overwritten), group = "" (all) or one group name, tol = mm (0 = auto)"""
    ob = body()
    if ob is None:
        raise RuntimeError("pick a mesh first")
    weights._need_object_mode(ob)
    to = str(p.get("to", "right")).lower()
    if to not in ("left", "right"):
        raise RuntimeError("to must be left or right")
    P = _positions(ob, mixed=False)
    ax = pick_axis(P)
    h = float(P[:, 2].max() - P[:, 2].min()) or 1.0
    tol = float(p.get("tol") or 0) / 1000.0 or 0.005 * h
    mid = tol * 0.5
    ls = _left_sign(ob, P, ax)
    side = P[:, ax] * ls                                              # > 0 on the left
    src = np.where(side > mid)[0] if to == "right" else np.where(side < -mid)[0]
    dst = np.where(side < -mid)[0] if to == "right" else np.where(side > mid)[0]
    if len(src) == 0 or len(dst) == 0:
        raise RuntimeError("this mesh doesn't have two sides to mirror")
    weights._undo("mirror weights")
    groups = list(ob.vertex_groups)
    gmap = []                                                          # source group index -> destination group index
    made = []
    for g in groups:
        m = mirror_group_name(g.name)
        if m is None:
            gmap.append(g.index)
            continue
        other = ob.vertex_groups.get(m)
        if other is None:
            other = ob.vertex_groups.new(name=m)
            made.append(m)
        gmap.append(other.index)
    W = weights.weight_matrix(ob)
    if W.shape[1] < len(ob.vertex_groups):                              # new groups were made
        W = np.hstack([W, np.zeros((W.shape[0], len(ob.vertex_groups) - W.shape[1]))])
    kd = kdtree.KDTree(len(src))
    for k, i in enumerate(src):
        kd.insert(P[i], k)
    kd.balance()
    Wn = W.copy()
    only = p.get("group") or ""
    if only:
        g = ob.vertex_groups.get(only)
        if g is None:
            raise RuntimeError("no vertex group " + only)
        cols = [(g.index, gmap[g.index])]
    else:
        cols = [(gi, gmap[gi]) for gi in range(len(groups))]
    skipped = 0
    for i in dst:
        q = P[i].copy()
        q[ax] *= -1.0
        _co, k, d = kd.find(q)
        if k is None or d > tol:
            skipped += 1
            continue
        j = src[k]
        if not only:
            Wn[i, :] = 0.0
        for gs, gd in cols:
            Wn[i, gd] = W[j, gs]
    changed = weights.write_weights(ob, Wn, W)
    CACHE.sig = None
    msg = "copied %s weights to the %s side: %d vertices changed" % ("'%s'" % only if only else "all", to, changed)
    if skipped:
        msg += ", %d skipped (no mirror vertex within %.1f mm)" % (skipped, tol * 1000)
    if made:
        msg += "; made groups " + ", ".join(made[:8]) + (" ..." if len(made) > 8 else "")
    if OVERLAY["mode"] == "problems":
        weights.refresh_stats(ob)
    return msg


EXTRA_STATE["symmetry"] = lambda: {"axis": STATE["axis"], "used_axis": STATE["used_axis"], "score": STATE["score"], "text": STATE["text"]}
OPS.update({"sym_axis": op_axis, "sym_mirror_weights": op_mirror_weights})
