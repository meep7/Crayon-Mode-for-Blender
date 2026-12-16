"""Hurtbox sizes: measure the shaped body standing and crouched, in Purgatory's units.

Purgatory's character data has four hurtbox numbers, in sim units (1,000 per pixel):
  width         along the fight axis, so the body's FRONT-TO-BACK size (fighters face each other)
  depth         across the lane axis (ZY mode), so the body's SIDE-TO-SIDE size
  height        standing
  crawl_height  crawling or ducking
The 3D fighters are drawn at PXM pixels per metre (Char2Actor.PXM = 41.2: 70 px tall = 1.7 m).

These numbers are gameplay: they decide where hits land. So this tool only SHOWS them, next to a JSON snippet to copy;
it never writes Purgatory's files. Changing them means re-recording that fighter's Willow recordings and Rust port fixtures.
"""
import json

import bpy
import numpy as np

from . import core, posing, rigmap

PXM = 41.2                 # Purgatory's pixels per metre (scripts/char2_actor.gd, Char2Actor.PXM)
ROUND = 100                # sim units are rounded to this (0.1 px): finer than any hurtbox needs


def _world_points(ob):
    """the skinned (posed) vertex positions in world space"""
    _base, mix, _kb = core.CACHE.basis_arrays(ob)
    P, _note = core.posed_positions(ob, len(ob.data.vertices), mix)
    M = np.array(ob.matrix_world, dtype=np.float64)
    return P @ M[:3, :3].T + M[:3, 3]


def _axes(ob, r):
    """(forward, side) unit vectors in world space, flat on the ground. Side runs shoulder to shoulder; forward is
    perpendicular to it. Without a rig (or its shoulders), the object's own X is taken as forward."""
    up = np.array([0.0, 0.0, 1.0])
    side = None
    if r is not None:
        m = rigmap.bone_map(r, need_all=False)
        if "shoulderL" in m and "shoulderR" in m:
            W = np.array(r.matrix_world, dtype=np.float64)
            a = W[:3, :3] @ np.array(r.data.bones[m["shoulderL"]].head_local) + W[:3, 3]
            b = W[:3, :3] @ np.array(r.data.bones[m["shoulderR"]].head_local) + W[:3, 3]
            side = a - b
    if side is None:
        M = np.array(ob.matrix_world, dtype=np.float64)
        side = M[:3, 1]                                 # object Y as side, so X is forward
    side = side - up * side.dot(up)
    side /= max(np.linalg.norm(side), 1e-12)
    fwd = np.cross(side, up)
    return fwd, side


def _span(P, axis):
    d = P @ axis
    return float(d.max() - d.min())


def _sim(metres, pxm):
    return int(round(metres * pxm * 1000.0 / ROUND)) * ROUND


def measure(ob, pxm=PXM, crouch="Crouch"):
    """{"standing": metres, "crouched": metres, "sim": {width, depth, height, crawl_height}} for the loaded mesh.
    The current pose is put back afterwards."""
    r = core.rig()
    saved = {pb.name: pb.matrix_basis.copy() for pb in r.pose.bones} if r is not None else {}
    try:
        if r is not None:
            posing.apply_pose({})                               # rest pose: standing
        P = _world_points(ob)
        fwd, side = _axes(ob, r)
        stand = {"front_to_back": _span(P, fwd), "side_to_side": _span(P, side), "height": _span(P, np.array([0.0, 0.0, 1.0]))}
        low = None
        warn = ""
        if r is None:
            warn = "no rig, so the crawl pose can't be set"
        elif crouch in posing.PRESETS:
            spec = posing.to_bones(posing.PRESETS[crouch], r)    # body parts -> this rig's bones; unmatched ones are dropped
            if not spec:
                warn = ("none of this rig's bones match the body parts the %s pose moves (check the rig map), so the crawl pose "
                        "changed nothing" % crouch)
            else:
                posing.apply_pose(spec)
                low = _span(_world_points(ob), np.array([0.0, 0.0, 1.0]))
                if low > 0.95 * stand["height"]:
                    warn = ("the %s pose lowered the body by only %.0f%% (%d bones moved): the rig map may be wrong, so crawl_height "
                            "is left out" % (crouch, 100 * (1 - low / stand["height"]), len(spec)))
                    low = None
    finally:
        if r is not None:
            for name, mb in saved.items():
                r.pose.bones[name].matrix_basis = mb
            bpy.context.view_layer.update()
            core.CACHE.sig = None
    sim = {"width": _sim(stand["front_to_back"], pxm), "depth": _sim(stand["side_to_side"], pxm),
           "height": _sim(stand["height"], pxm)}
    if low is not None:
        sim["crawl_height"] = _sim(low, pxm)
    return {"standing": stand, "crouched": low, "sim": sim, "pxm": pxm, "rigged": r is not None, "warning": warn}


def report(m):
    s, st = m["sim"], m["standing"]
    lines = ["Hurtbox sizes at %.1f px per metre (Purgatory units: 1,000 per pixel):" % m["pxm"],
             "  width  %s  (front to back %.3f m)" % (format(s["width"], ","), st["front_to_back"]),
             "  depth  %s  (side to side %.3f m)" % (format(s["depth"], ","), st["side_to_side"]),
             "  height %s  (standing %.3f m)" % (format(s["height"], ","), st["height"])]
    if "crawl_height" in s:
        lines.append("  crawl_height %s  (crouched %.3f m)" % (format(s["crawl_height"], ","), m["crouched"]))
    else:
        lines.append("  crawl_height: not measured (%s)" % (m.get("warning") or "needs a rig to pose the crouch"))
    lines.append("Copy into the character's JSON (Purgatory/data/characters/...): " + json.dumps(s))
    lines.append("These are the model's own size; Purgatory's current numbers may be padded on purpose for gameplay. "
                 "Changing them changes hits: re-record that fighter's Willow recordings.")
    return "\n".join(lines)


def _run(p):
    ob = core.need_body()
    m = measure(ob, float(p.get("pxm", PXM) or PXM), p.get("crouch") or "Crouch")
    HB["last"] = m
    return report(m)


HB = {"last": None}


def _state():
    m = HB["last"]
    return {"sim": m["sim"], "pxm": m["pxm"]} if m else None


core.EXTRA_STATE["hurtbox"] = _state
core.UNLOAD_HOOKS.append(lambda: HB.update(last=None))
core.register_tool("hurtbox", "Hurtbox sizes", _run, [
    {"name": "pxm", "type": "float", "label": "Purgatory pixels per metre", "min": 5.0, "max": 200.0, "step": 0.1, "default": PXM},
    {"name": "crouch", "type": "choice", "label": "Crawl pose", "options": [k for k in posing.PRESETS if k not in ("Rest",)],
     "default": "Crouch"},
    {"name": "measure", "type": "button", "label": "Measure"},
], "Measures the body standing (rest pose) and crouched, and shows Purgatory's hurtbox numbers: width (front to back, "
   "along the fight axis), depth (side to side), height and crawl_height, in sim units (1,000 per pixel). It only shows "
   "them, with a JSON snippet to copy: hurtbox sizes are gameplay, so changing them means re-recording that fighter's "
   "Willow recordings. Your current pose is put back afterwards.")
