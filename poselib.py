"""My poses and baking: keep the poses you make in the pose tester under a name, and bake a pose or a test animation into a real
Blender action (keyframes on the rig) that you can keep editing in Blender and export to Godot.

Poses are stored on the rig object (custom property "crayon_poses"). Baking makes a new action named "Crayon <name>" with a fake user,
so it is kept in the .blend; the rig's own action is put back afterwards (pass assign=true to leave the new action on the rig).
"""
import json
import time

import bpy

from .core import OPS, EXTRA_STATE, TICKERS, CACHE, rig
from . import posing

PROP = "crayon_poses"
LOOPS = {"Idle breathing": 2.6, "Walk": 1.0, "Punch": 1.2, "Hurt": 1.6}      # seconds per loop at speed 1
CACHED = {"names": [], "baked": [], "last": 0.0}


def _need_rig():
    r = rig()
    if r is None:
        raise RuntimeError("no rig: the mesh needs an armature (parent or Armature modifier)")
    return r


def _all(r):
    try:
        d = json.loads(r.get(PROP) or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _store(r, d):
    r[PROP] = json.dumps(d)
    CACHED["names"] = sorted(d)


def op_save(p):
    r = _need_rig()
    name = str(p.get("name") or "").strip()[:60]
    if not name:
        raise RuntimeError("give the pose a name")
    if not posing.STATE["bones"]:
        raise RuntimeError("the rig is in its rest pose; pose it first")
    d = _all(r)
    d[name] = {k: [round(float(x), 3) for x in v] for k, v in posing.STATE["bones"].items()}
    _store(r, d)
    return "saved pose '%s' (%d bones)" % (name, len(d[name]))


def op_load(p):
    r = _need_rig()
    d = _all(r)
    name = p.get("name")
    if name not in d:
        raise RuntimeError("no pose named %s" % name)
    posing.STATE["anim"] = None
    posing.STATE["preset"] = name
    posing.STATE["bones"] = {k: list(v) for k, v in d[name].items()}
    posing.apply_pose(posing.STATE["bones"])
    return "pose: " + name


def op_delete(p):
    r = _need_rig()
    d = _all(r)
    if d.pop(p.get("name"), None) is None:
        raise RuntimeError("no pose named %s" % p.get("name"))
    _store(r, d)
    return "deleted pose '%s'" % p.get("name")


def _key_pose(r, frame):
    for pb in r.pose.bones:
        pb.keyframe_insert("location", frame=frame, group=pb.name)
        mode = pb.rotation_mode
        path = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(mode, "rotation_euler")
        pb.keyframe_insert(path, frame=frame, group=pb.name)


def bake(what, name=None, speed=None, assign=False):
    """what: "pose" (the current pose tester pose, one frame) or the name of a test animation (one loop)"""
    r = _need_rig()
    scene = bpy.context.scene
    fps = scene.render.fps / max(scene.render.fps_base, 1e-6)
    if what == "pose":
        if not posing.STATE["bones"]:
            raise RuntimeError("the rig is in its rest pose; pose it first")
        frames = [(1, dict(posing.STATE["bones"]))]
        label = name or posing.STATE["preset"] or "pose"
    elif what in posing.ANIMS:
        sp = max(0.05, float(speed if speed is not None else posing.STATE["speed"]))
        length = LOOPS.get(what, 1.0) / sp
        n = max(2, int(round(length * fps)))
        frames = [(1 + i, posing.ANIMS[what](i / fps * sp)) for i in range(n)]
        frames.append((1 + n, posing.ANIMS[what](0.0)))             # last frame = first frame, so it loops cleanly
        label = name or what
    else:
        raise RuntimeError("nothing to bake: %s" % what)
    playing = posing.STATE["anim"]
    posing.STATE["anim"] = None                                     # pause playback while baking
    ad = r.animation_data or r.animation_data_create()
    old = ad.action
    old_slot = getattr(ad, "action_slot", None)
    act = bpy.data.actions.new("Crayon " + str(label)[:50])
    act.use_fake_user = True
    try:
        ad.action = act
        for f, spec in frames:
            posing.apply_pose(spec)
            _key_pose(r, f)
        if len(frames) > 1:
            try:
                act.use_frame_range = True
                act.frame_start, act.frame_end = frames[0][0], frames[-1][0]
                act.use_cyclic = True
            except Exception:
                pass
    finally:
        if not assign:
            ad.action = old
            if old is not None and old_slot is not None:
                try:
                    ad.action_slot = old_slot
                except Exception:
                    pass
        posing.apply_pose(posing.STATE["bones"])                     # back to what the pose tester shows
        posing.STATE["anim"] = playing
        if playing:
            posing.STATE["t0"] = time.time()
        CACHE.sig = None
    CACHED["baked"] = ([act.name] + [b for b in CACHED["baked"] if b != act.name])[:8]
    return act, frames[-1][0]


def op_bake(p):
    act, last = bake(p.get("what", "pose"), p.get("name") or None, p.get("speed"), bool(p.get("assign")))
    return "baked action '%s' (%d frame%s at the scene's frame rate)%s" % (
        act.name, last, "" if last == 1 else "s", ", now on the rig" if p.get("assign") else "; find it in the Action Editor")


def refresh():
    now = time.time()
    if now - CACHED["last"] < 0.3:
        return
    CACHED["last"] = now
    r = rig()
    CACHED["names"] = sorted(_all(r)) if r is not None else []


TICKERS.append(refresh)
EXTRA_STATE["poselib"] = lambda: {"names": list(CACHED["names"]), "baked": list(CACHED["baked"]), "anims": list(LOOPS)}
OPS.update({"mypose_save": op_save, "mypose_load": op_load, "mypose_delete": op_delete, "pose_bake": op_bake})
