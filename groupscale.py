"""Group scale: scale ANY vertex group of the body, live, non-destructively.

For every group you add, four shape keys are made from the CURRENT mesh:  gs_<group>__u (uniform), __x, __y, __z (Blender axes).
Slider value v means scale factor 1 + v, so the page shows 0.10 ... 3.00 and 1.00 = untouched. The group's vertex weights are the falloff,
so soft edges of the group scale softly. Several groups can be scaled at once; "Apply to mesh" (Body shape panel) bakes everything.
"""
import json

import numpy as np
import bpy

from .core import GS_PREFIX, CACHE, OPS, body, rig

AXES = ("u", "x", "y", "z")
PIVOTS = ("centre", "bone", "base", "top")


def key_name(group, axis):
    return "%s%s__%s" % (GS_PREFIX, group, axis)


def weights_of(ob, gname):
    g = ob.vertex_groups.get(gname)
    w = np.zeros(len(ob.data.vertices))
    if g is None:
        return w
    for v in ob.data.vertices:
        for ge in v.groups:
            if ge.group == g.index:
                w[v.index] = ge.weight
    return w


def pivot_point(ob, gname, w, P, mode):
    sel = w > 1e-6
    if not sel.any():
        raise RuntimeError("the group %s has no vertices" % gname)
    ww = w[sel]
    centre = (P[sel] * ww[:, None]).sum(axis=0) / ww.sum()
    if mode == "bone":
        r = rig()
        b = r.data.bones.get(gname) if r is not None else None
        if b is not None:
            return np.array(ob.matrix_world.inverted() @ (r.matrix_world @ b.head_local), dtype=np.float64)
        mode = "centre"                       # no bone with that name: fall back
    if mode == "base":
        hi = w > 0.5 if (w > 0.5).any() else sel
        return np.array([centre[0], centre[1], P[hi][:, 2].min()])
    if mode == "top":
        hi = w > 0.5 if (w > 0.5).any() else sel
        return np.array([centre[0], centre[1], P[hi][:, 2].max()])
    return centre


def _pivots(ob):
    try:
        return json.loads(ob.get("link_gs_pivots") or "{}")
    except Exception:
        return {}


def op_gs_add(p):
    ob = body()
    if ob is None:
        raise RuntimeError("no mesh object")
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    mode = p.get("pivot", "centre")
    if mode not in PIVOTS:
        mode = "centre"
    names = p.get("groups") or []
    if names == "*" or names == ["*"]:
        names = [g.name for g in ob.vertex_groups]
    me = ob.data
    if me.shape_keys is None:
        ob.shape_key_add(name="Basis", from_mix=False)
    keys = me.shape_keys.key_blocks
    n = len(me.vertices)
    base = np.empty(n * 3, dtype=np.float32)
    keys[0].data.foreach_get("co", base)
    P = base.reshape(n, 3).astype(np.float64)
    piv = _pivots(ob)
    done, skipped = 0, []
    for gname in names:
        if ob.vertex_groups.get(gname) is None:
            skipped.append(gname)
            continue
        w = weights_of(ob, gname)
        if not (w > 1e-6).any():
            skipped.append(gname)
            continue
        c = pivot_point(ob, gname, w, P, mode)
        d = (P - c) * w[:, None]
        for ax in AXES:
            old = keys.get(key_name(gname, ax))
            if old is not None:
                ob.shape_key_remove(old)
        for ax in AXES:
            off = np.zeros_like(d)
            if ax == "u":
                off[:] = d
            else:
                i = "xyz".index(ax)
                off[:, i] = d[:, i]
            kb = ob.shape_key_add(name=key_name(gname, ax), from_mix=False)
            kb.slider_min = -0.9
            kb.slider_max = 2.0
            kb.value = 0.0
            kb.data.foreach_set("co", (P + off).astype(np.float32).ravel())
        piv[gname] = mode
        done += 1
    ob["link_gs_pivots"] = json.dumps(piv)
    me.update()
    msg = "added %d group%s (pivot: %s)" % (done, "" if done == 1 else "s", mode)
    if skipped:
        msg += "; skipped (empty/missing): " + ", ".join(skipped)
    return msg


def op_gs_remove(p):
    ob = body()
    if ob is None or ob.data.shape_keys is None:
        return "nothing to remove"
    g = p["group"]
    for ax in AXES:
        kb = ob.data.shape_keys.key_blocks.get(key_name(g, ax))
        if kb is not None:
            ob.shape_key_remove(kb)
    piv = _pivots(ob)
    piv.pop(g, None)
    ob["link_gs_pivots"] = json.dumps(piv)
    ob.data.update()
    return "removed " + g


def op_gs_reset(_p=None):
    ob = body()
    if ob is None or ob.data.shape_keys is None:
        return "nothing to reset"
    for kb in ob.data.shape_keys.key_blocks:
        if kb.name.startswith(GS_PREFIX):
            kb.value = 0.0
    ob.data.update()
    return "group scales reset to 1.00"


OPS.update({"gs_add": op_gs_add, "gs_remove": op_gs_remove, "gs_reset": op_gs_reset})
