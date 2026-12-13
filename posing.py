"""Pose tester: put the rig into test poses, or play looping test animations, and watch the real skinned mesh in the page.

A pose is {bone: [rx, ry, rz, tx, ty, tz]}: degrees about the BODY's axes, as the Deosin stands (X forward, Y sideways, Z up),
applied around the bone's own joint and carried down to its children, plus an optional move in metres (Deosin-sized metres).
The body's axes come from the rig itself (hips, neck, shoulders and feet), so a pose looks the same on a rig that faces another way,
is rotated or scaled in the scene, or is a different size. A key can be a bone name or a body part (shoulderL, kneeR, ...): presets are
written with body parts and land on whatever bones this rig uses for them (see rigmap.py). Left-side poses are mirrored to the right.
Positive Y rotation tips the top of a bone forward; the left side of the body is -Y.
"""
import math
import time

import numpy as np
import bpy
from mathutils import Matrix

from .core import OPS, EXTRA_STATE, TICKERS, CACHE, OVERLAY, rig
from . import rigmap
from .symmetry import mirror_group_name

STATE = {"bones": {}, "preset": "Rest", "anim": None, "speed": 1.0, "t0": 0.0, "fps": 0.0, "last": 0.0}


# ---------------------------------------------------------------- maths
def rot(rx, ry, rz):
    a, b, c = math.radians(rx), math.radians(ry), math.radians(rz)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def trans(t):
    m = np.eye(4)
    m[:3, 3] = t
    return m


def body_axes(r):
    """(Q, s): Q turns the rig's armature-space directions into the body's axes, s its size relative to the Deosin.
    Identity when the rig's hips/neck/shoulders can't be found (then the axes are the armature's own)."""
    m = rigmap.bone_map(r, need_all=False)
    if not all(k in m for k in ("hips", "neck", "shoulderL", "shoulderR")):
        return np.eye(3), 1.0
    bones = r.data.bones
    J = {k: np.array(bones[m[k]].head_local) for k in ("hips", "neck", "shoulderL", "shoulderR")}
    feet = [np.array(bones[m[a]].tail_local) - np.array(bones[m[a]].head_local) for a in ("ankleL", "ankleR") if a in m]
    if feet:
        J["foot"] = sum(feet) / len(feet)
    f = rigmap.Frame(J)
    return f.Q, f.s


def to_bones(spec, r):
    """keys that are body parts -> this rig's bone names (bone names stay as they are)"""
    m = rigmap.bone_map(r, need_all=False)
    names = r.data.bones
    out = {}
    for k, v in spec.items():
        b = k if names.get(k) is not None else m.get(k)
        if b is not None:
            out[b] = list(v)
    return out


def apply_pose(spec):
    """Each bone's local transform is  rest^-1 @ L @ rest , where L is the body-axes rotation about the bone's own joint,
    turned into armature space (Q^T R Q). Because the parent's pose cancels out, this does not depend on Blender's evaluation
    order (children simply inherit)."""
    r = rig()
    if r is None:
        raise RuntimeError("no rig")
    spec = to_bones(spec, r)
    Q, s = body_axes(r)
    for b in r.data.bones:
        v = spec.get(b.name)
        rest = np.array([list(row) for row in b.matrix_local])
        if v:
            v = list(v) + [0.0] * (6 - len(v))
            h = np.array(b.head_local)
            R4 = np.eye(4)
            R4[:3, :3] = Q.T @ rot(v[0], v[1], v[2]) @ Q
            L = trans(Q.T @ np.array(v[3:6], float) / s) @ trans(h) @ R4 @ trans(-h)
            basis = np.linalg.inv(rest) @ L @ rest
        else:
            basis = np.eye(4)
        r.pose.bones[b.name].matrix_basis = Matrix(basis.tolist())
    bpy.context.view_layer.update()
    CACHE.sig = None


def mirror_name(n, names=None):
    """the other side's bone (shoulderL <-> shoulderR, arm.L <-> arm.R, LeftArm <-> RightArm), or None for a middle bone.
    With names given, the other side must be one of them (so a bone that only happens to end in L or R isn't a side)."""
    m = mirror_group_name(n)
    if m is None or m == n or (names is not None and m not in names):
        return None
    return m


def mirror_vals(v):
    v = list(v) + [0.0] * (6 - len(v))
    return [-v[0], v[1], -v[2], v[3], -v[4], v[5]]


def sym(left, centre=None):
    """left = {'shoulderL': (rx,ry,rz)} ; the right side gets the mirrored values"""
    out = {}
    for k, v in left.items():
        out[k] = list(v)
        m = mirror_name(k, rigmap.ROLES)
        if m:
            out[m] = mirror_vals(v)
    for k, v in (centre or {}).items():
        out[k] = list(v)
    return out


# ---------------------------------------------------------------- presets
PRESETS = {
    "Rest": {},
    "T-pose": sym({"shoulderL": (-80, 0, 0)}),
    "Arms up": sym({"shoulderL": (-165, 0, 0)}),
    "Idle": sym({"shoulderL": (-5, 0, 0), "elbowL": (0, -12, 0)}, {"chest": (0, 2, 0), "head": (0, -2, 0)}),
    "Walk A": sym({"hipL": (0, -28, 0), "kneeL": (0, 10, 0), "shoulderL": (0, 25, 0), "elbowL": (0, -10, 0)},
                  {"hipR": (0, 22, 0), "kneeR": (0, 45, 0), "ankleR": (0, -15, 0), "shoulderR": (0, -25, 0), "elbowR": (0, -30, 0),
                   "chest": (0, 3, 6), "hips": (0, 0, -6, 0, 0, -0.02)}),
    "Walk B": sym({"hipR": (0, -28, 0), "kneeR": (0, 10, 0), "shoulderR": (0, 25, 0), "elbowR": (0, -10, 0)},
                  {"hipL": (0, 22, 0), "kneeL": (0, 45, 0), "ankleL": (0, -15, 0), "shoulderL": (0, -25, 0), "elbowL": (0, -30, 0),
                   "chest": (0, 3, -6), "hips": (0, 0, 6, 0, 0, -0.02)}),
    "Punch (right)": {"chest": (0, 6, -28), "head": (0, 0, 20), "hips": (0, 0, -10), "shoulderR": (0, -88, 0), "elbowR": (0, 0, 0),
                      "shoulderL": (-18, -35, 0), "elbowL": (0, -105, 0), "hipL": (0, -12, 0), "hipR": (0, 18, 0), "kneeR": (0, 12, 0)},
    "Hurt (knocked back)": {"chest": (0, -16, 0), "head": (0, -14, 0), "hips": (0, -6, 0, -0.06, 0, -0.03),
                            "shoulderL": (-30, 18, 0), "elbowL": (0, -20, 0), "shoulderR": (30, 18, 0), "elbowR": (0, -20, 0),
                            "hipL": (0, -12, 0), "kneeL": (0, 22, 0), "hipR": (0, 8, 0), "kneeR": (0, 30, 0)},
    "Crouch": sym({"hipL": (0, -80, 0), "kneeL": (0, 125, 0), "ankleL": (0, -45, 0), "shoulderL": (-8, -30, 0), "elbowL": (0, -40, 0)},
                  {"hips": (0, 12, 0, 0, 0, -0.42), "chest": (0, 18, 0), "head": (0, -12, 0)}),
    "Jump tuck": sym({"hipL": (0, -65, 0), "kneeL": (0, 100, 0), "ankleL": (0, -30, 0), "shoulderL": (-35, -20, 0), "elbowL": (0, -45, 0)},
                     {"hips": (0, 0, 0, 0, 0, 0.1), "chest": (0, 8, 0)}),
}


def blend(a, b, t):
    out = {}
    for k in set(a) | set(b):
        va = list(a.get(k, [])) + [0.0] * (6 - len(a.get(k, [])))
        vb = list(b.get(k, [])) + [0.0] * (6 - len(b.get(k, [])))
        out[k] = [x + (y - x) * t for x, y in zip(va, vb)]
    return out


def smooth(t):
    return t * t * (3 - 2 * t)


def anim_idle(t):
    s = math.sin(t * 2 * math.pi / 2.6)
    return sym({"shoulderL": (-5 - 1.5 * s, 0, 0), "elbowL": (0, -12 - 3 * s, 0)}, {"chest": (0, 1.5 + 1.2 * s, 0), "head": (0, -1.5 - 0.8 * s, 0), "hips": (0, 0, 0, 0, 0, 0.004 * s)})


def anim_walk(t):
    ph = 2 * math.pi * t / 1.0
    out = {}
    for side, off in (("L", 0.0), ("R", math.pi)):
        s, c = math.sin(ph + off), math.cos(ph + off)
        out["hip" + side] = [0, -30 * s, 0]
        out["knee" + side] = [0, 8 + 55 * max(0.0, c), 0]
        out["ankle" + side] = [0, -10 * max(0.0, c), 0]
        out["shoulder" + side] = [(-4 if side == "L" else 4), 28 * s, 0]
        out["elbow" + side] = [0, -(18 + 22 * max(0.0, -s)), 0]
    out["chest"] = [0, 3, 7 * math.sin(ph)]
    out["head"] = [0, -1, -4 * math.sin(ph)]
    out["hips"] = [0, 0, -5 * math.sin(ph), 0, 0, 0.025 * math.cos(2 * ph) - 0.02]
    return out


PUNCH_KEYS = [(0.0, "Punch guard"), (0.35, "Punch wind"), (0.5, "Punch (right)"), (0.7, "Punch (right)"), (1.2, "Punch guard")]
PRESETS["Punch guard"] = sym({"shoulderL": (-14, -30, 0), "elbowL": (0, -100, 0)}, {"chest": (0, 5, 8), "hips": (0, 0, 6)})
PRESETS["Punch wind"] = {"chest": (0, 4, 22), "hips": (0, 0, 12), "shoulderR": (14, 30, 0), "elbowR": (0, -110, 0),
                         "shoulderL": (-18, -40, 0), "elbowL": (0, -105, 0)}


def anim_punch(t):
    t = t % 1.2
    for (t0, a), (t1, b) in zip(PUNCH_KEYS, PUNCH_KEYS[1:]):
        if t0 <= t <= t1:
            return blend(PRESETS[a], PRESETS[b], smooth((t - t0) / max(t1 - t0, 1e-6)))
    return PRESETS["Punch guard"]


def anim_hurt(t):
    t = t % 1.6
    up = smooth(min(t / 0.18, 1.0)) * (1 - smooth(max(0.0, min((t - 0.4) / 0.9, 1.0))))
    return blend({}, PRESETS["Hurt (knocked back)"], up)


ANIMS = {"Idle breathing": anim_idle, "Walk": anim_walk, "Punch": anim_punch, "Hurt": anim_hurt}


# ---------------------------------------------------------------- tick (animation playback)
def tick():
    name = STATE["anim"]
    CACHE.fast = bool(name)
    if not name:
        return
    now = time.time()
    if now - STATE["last"] < 0.045:
        return
    dt = now - STATE["last"] if STATE["last"] else 0.05
    STATE["last"] = now
    STATE["fps"] = 0.8 * STATE["fps"] + 0.2 * (1.0 / max(dt, 1e-3))
    t = (now - STATE["t0"]) * STATE["speed"]
    r = rig()
    spec = to_bones(ANIMS[name](t), r) if r is not None else ANIMS[name](t)
    STATE["bones"] = {k: [round(x, 3) for x in v] for k, v in spec.items()}
    apply_pose(spec)


TICKERS.append(tick)


# ---------------------------------------------------------------- commands
def op_pose_preset(p):
    name = p["name"]
    if name not in PRESETS:
        raise RuntimeError("unknown pose " + str(name))
    STATE["anim"] = None
    STATE["preset"] = name
    r = rig()
    STATE["bones"] = to_bones(PRESETS[name], r) if r is not None else {k: list(v) for k, v in PRESETS[name].items()}
    apply_pose(STATE["bones"])
    return "pose: " + name


def op_pose_bone(p):
    STATE["anim"] = None
    STATE["preset"] = "Custom"
    bone = p["bone"]
    vals = list(STATE["bones"].get(bone, [0.0] * 6)) + [0.0] * 6
    vals = vals[:6]
    vals[int(p["i"])] = float(p["value"])
    STATE["bones"][bone] = vals
    if p.get("mirror"):
        r = rig()
        m = mirror_name(bone, set(r.data.bones.keys()) if r is not None else ())
        if m:
            STATE["bones"][m] = mirror_vals(vals)
    apply_pose(STATE["bones"])
    return ""


def op_pose_reset(_p=None):
    STATE["anim"] = None
    STATE["preset"] = "Rest"
    STATE["bones"] = {}
    apply_pose({})
    return "pose reset"


def op_pose_play(p):
    name = p.get("name")
    if not name:
        STATE["anim"] = None
        return "stopped"
    if name not in ANIMS:
        raise RuntimeError("unknown animation " + str(name))
    STATE["anim"] = name
    STATE["preset"] = "Playing " + name
    STATE["speed"] = float(p.get("speed", STATE["speed"]))
    STATE["t0"] = time.time()
    STATE["last"] = 0.0
    return "playing " + name


def op_pose_speed(p):
    STATE["speed"] = max(0.05, float(p["value"]))
    return ""


def pose_state():
    r = rig()
    return {"presets": [k for k in PRESETS if not k.startswith("Punch g") and k != "Punch wind"], "anims": list(ANIMS), "preset": STATE["preset"],
            "anim": STATE["anim"], "speed": STATE["speed"], "bones": STATE["bones"],
            "bone_names": [b.name for b in r.data.bones] if r is not None else [], "fps": round(STATE["fps"], 1)}


EXTRA_STATE["pose"] = pose_state
OPS.update({"pose_preset": op_pose_preset, "pose_bone": op_pose_bone, "pose_reset": op_pose_reset, "pose_play": op_pose_play, "pose_speed": op_pose_speed})
