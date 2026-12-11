"""Pose tester: put the rig into test poses, or play looping test animations, and watch the real skinned mesh in the page.

A pose is {bone: [rx, ry, rz, tx, ty, tz]}: degrees about the WORLD axes (X forward, Y sideways, Z up), applied around the bone's own joint
and carried down to its children, plus an optional move in metres. Left-side poses are mirrored to the right side automatically.
Positive Y rotation tips the top of a bone forward; the left side of the body is -Y.
"""
import math
import time

import numpy as np
import bpy
from mathutils import Matrix

from .core import OPS, EXTRA_STATE, TICKERS, CACHE, OVERLAY, rig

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


def apply_pose(spec):
    """Each bone's local transform is  rest^-1 @ L @ rest , where L is the world-axes rotation about the bone's own joint.
    Because the parent's pose cancels out, this does not depend on Blender's evaluation order (children simply inherit)."""
    r = rig()
    if r is None:
        raise RuntimeError("no rig")
    for b in r.data.bones:
        v = spec.get(b.name)
        rest = np.array([list(row) for row in b.matrix_local])
        if v:
            v = list(v) + [0.0] * (6 - len(v))
            h = np.array(b.head_local)
            R4 = np.eye(4)
            R4[:3, :3] = rot(v[0], v[1], v[2])
            L = trans(v[3:6]) @ trans(h) @ R4 @ trans(-h)
            basis = np.linalg.inv(rest) @ L @ rest
        else:
            basis = np.eye(4)
        r.pose.bones[b.name].matrix_basis = Matrix(basis.tolist())
    bpy.context.view_layer.update()
    CACHE.sig = None


def mirror_name(n):
    if n.endswith("L"):
        return n[:-1] + "R"
    if n.endswith("R"):
        return n[:-1] + "L"
    return None


def mirror_vals(v):
    v = list(v) + [0.0] * (6 - len(v))
    return [-v[0], v[1], -v[2], v[3], -v[4], v[5]]


def sym(left, centre=None):
    """left = {'shoulderL': (rx,ry,rz)} ; the right side gets the mirrored values"""
    out = {}
    for k, v in left.items():
        out[k] = list(v)
        m = mirror_name(k)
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
    spec = ANIMS[name](t)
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
    STATE["bones"] = {k: list(v) for k, v in PRESETS[name].items()}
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
        m = mirror_name(bone)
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
