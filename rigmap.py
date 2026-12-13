"""Bone-name map: which bone of a rig plays each part of the body (hips, chest, left elbow...), so the body sliders and the
Deosin starter work on other humanoid rigs, not only the Deosin_Rig.

Known rigs are recognised by their bone names: the Deosin, Mixamo, Rigify (DEF- bones and the metarig), Unreal's mannequin and
Unity / VRM humanoids. For anything else, set the missing parts yourself (page: Body shape > Rig bones, or
link.set_bone_map(rig, {"elbowL": "my_elbow_bone"})). Your choices are kept on the rig object, so they travel with the .blend.

The sizes the sliders use were made on the Deosin (2.1 m tall, facing +X, left side at -Y). `Frame` maps another body onto
the Deosin's size and facing from its rig, so the same maths works there, and maps the result back.
"""
import json

import numpy as np

from .core import OPS, EXTRA_STATE, rig, need_rig, need_body

ROLES = ("hips", "spine", "chest", "neck", "head",
         "shoulderL", "elbowL", "handL", "hipL", "kneeL", "ankleL",
         "shoulderR", "elbowR", "handR", "hipR", "kneeR", "ankleR")
MAP_KEY = "crayon_bone_map"


def _both(parts, sides):
    """parts: {"shoulder": ["upper_arm{s}"]}, sides: (left text, right text) -> {"shoulderL": [...], "shoulderR": [...]}"""
    out = {}
    for role, pats in parts.items():
        out[role + "L"] = [p.format(s=sides[0]) for p in pats]
        out[role + "R"] = [p.format(s=sides[1]) for p in pats]
    return out


PROFILES = {
    "Deosin": dict({r: [r] for r in ("hips", "spine", "chest", "neck", "head")},
                   **_both({"shoulder": ["shoulder{s}"], "elbow": ["elbow{s}"], "hand": ["hand{s}"], "hip": ["hip{s}"],
                            "knee": ["knee{s}"], "ankle": ["ankle{s}"]}, ("L", "R"))),
    "Mixamo": dict({"hips": ["hips"], "spine": ["spine"], "chest": ["spine2", "spine1"], "neck": ["neck"], "head": ["head"]},
                   **_both({"shoulder": ["{s}arm"], "elbow": ["{s}forearm"], "hand": ["{s}hand"], "hip": ["{s}upleg"],
                            "knee": ["{s}leg"], "ankle": ["{s}foot"]}, ("left", "right"))),
    "Rigify": dict({"hips": ["def-spine"], "spine": ["def-spine.001"], "chest": ["def-spine.003", "def-spine.002"],
                    "neck": ["def-spine.004"], "head": ["def-spine.006", "def-spine.005"]},
                   **_both({"shoulder": ["def-upper_arm{s}"], "elbow": ["def-forearm{s}"], "hand": ["def-hand{s}"],
                            "hip": ["def-thigh{s}"], "knee": ["def-shin{s}"], "ankle": ["def-foot{s}"]}, (".l", ".r"))),
    "Blender metarig": dict({"hips": ["spine"], "spine": ["spine.001"], "chest": ["spine.003", "spine.002"], "neck": ["spine.004"],
                             "head": ["spine.006", "spine.005"]},
                            **_both({"shoulder": ["upper_arm{s}"], "elbow": ["forearm{s}"], "hand": ["hand{s}"], "hip": ["thigh{s}"],
                                     "knee": ["shin{s}"], "ankle": ["foot{s}"]}, (".l", ".r"))),
    "Unreal": dict({"hips": ["pelvis"], "spine": ["spine_01"], "chest": ["spine_03", "spine_02"], "neck": ["neck_01"], "head": ["head"]},
                   **_both({"shoulder": ["upperarm{s}"], "elbow": ["lowerarm{s}"], "hand": ["hand{s}"], "hip": ["thigh{s}"],
                            "knee": ["calf{s}"], "ankle": ["foot{s}"]}, ("_l", "_r"))),
    "Humanoid (Unity / VRM)": dict({"hips": ["hips"], "spine": ["spine"], "chest": ["upperchest", "chest"], "neck": ["neck"], "head": ["head"]},
                                   **_both({"shoulder": ["{s}upperarm"], "elbow": ["{s}lowerarm"], "hand": ["{s}hand"],
                                            "hip": ["{s}upperleg"], "knee": ["{s}lowerleg"], "ankle": ["{s}foot"]}, ("left", "right"))),
}


def _norm(name):
    """compare names without case, a 'mixamorig:' style prefix, or spaces"""
    n = name.lower()
    if ":" in n:
        n = n.split(":")[-1]
    return n.replace(" ", "")


def _index(names):
    out = {}
    for nm in names:
        out.setdefault(_norm(nm), nm)
    return out


def stored(r):
    try:
        d = json.loads(r.get(MAP_KEY) or "{}")
        return {k: v for k, v in d.items() if k in ROLES and isinstance(v, str)}
    except Exception:
        return {}


def detect(r):
    """-> (profile name, {role: bone name}, [missing roles]) for this rig; stored choices win"""
    names = [b.name for b in r.data.bones]
    idx = _index(names)
    best = None
    for prof, roles in PROFILES.items():
        m = {}
        for role in ROLES:
            for cand in roles.get(role, []):
                c = _norm(cand)
                if c in idx:
                    m[role] = idx[c]
                    break
        if best is None or len(m) > len(best[1]):
            best = (prof, m)
    prof, m = best
    if len(m) < 6:
        prof, m = "unknown", {}
    have = set(names)
    for role, nm in stored(r).items():
        if nm in have:
            m[role] = nm
            if prof != "unknown":
                prof += " + your choices"
            elif not prof.endswith("choices"):
                prof = "your choices"
    missing = [role for role in ROLES if role not in m]
    return prof, m, missing


def bone_map(r=None, need_all=True):
    r = r or need_rig()
    prof, m, missing = detect(r)
    if missing and need_all:
        raise RuntimeError("can't tell which bones of %s are the %s. Set them on the page under Body shape > Rig bones (rig looks like: %s)"
                           % (r.name, ", ".join(missing), prof))
    return m


def set_bone_map(r, d):
    cur = stored(r)
    for role, nm in d.items():
        if role not in ROLES:
            raise RuntimeError("unknown body part " + str(role))
        if not nm:
            cur.pop(role, None)
        elif r.data.bones.get(nm) is None:
            raise RuntimeError("%s has no bone named %s" % (r.name, nm))
        else:
            cur[role] = nm
    r[MAP_KEY] = json.dumps(cur)
    return cur


# ------------------------------------------------------------------ fitting a body onto the Deosin's size and facing
# Deosin_Rig joint heads (rig space = Deosin_Body space), from extras/deosin_build_blender.py
DEOSIN = {"hips": (0.011144706048071384, 0.0, 1.1239759922027588), "neck": (0.00794120691716671, 0.0, 1.7380092144012451),
          "shoulderL": (0.016730008646845818, -0.23116247355937958, 1.665781021118164),
          "shoulderR": (0.016730008646845818, 0.23116247355937958, 1.665781021118164), "foot": (0.12, 0.0, 0.0)}


def _axes(hips, neck, shL, shR, foot=None):
    """rows: forward, side, up. Forward is taken from the feet when the rig has foot bones pointing forward, because
    rigs disagree about which side they call left (the Deosin's L bones are at -Y although it faces +X)."""
    side = np.asarray(shR, float) - np.asarray(shL, float)
    up = np.asarray(neck, float) - np.asarray(hips, float)
    length = float(np.linalg.norm(up))
    up /= max(length, 1e-12)
    fwd = np.cross(side, up)
    fwd /= max(np.linalg.norm(fwd), 1e-12)
    if foot is not None:
        f = np.asarray(foot, float)
        f = f - up * (f @ up)
        if np.linalg.norm(f) > 1e-6 and f @ fwd < 0:
            fwd = -fwd
    side = np.cross(up, fwd)
    side /= max(np.linalg.norm(side), 1e-12)
    up = np.cross(fwd, side)
    return np.array([fwd, side, up]), length


class Frame:
    """canonical = c_D + s * Q @ (p - c), where Q turns this body's forward/side/up onto the Deosin's and s scales its
    hips-to-neck length to the Deosin's. On the Deosin itself it is the identity (to rounding)."""

    def __init__(self, joints):
        Fd, ld = _axes(DEOSIN["hips"], DEOSIN["neck"], DEOSIN["shoulderL"], DEOSIN["shoulderR"], DEOSIN["foot"])
        F, l = _axes(joints["hips"], joints["neck"], joints["shoulderL"], joints["shoulderR"], joints.get("foot"))
        self.Q = Fd.T @ F
        self.s = ld / max(l, 1e-12)
        self.c = np.asarray(joints["hips"], float)
        self.cd = np.asarray(DEOSIN["hips"], float)

    def points(self, P):
        return self.cd + self.s * (np.asarray(P, float) - self.c) @ self.Q.T

    def dirs(self, D):
        return np.asarray(D, float) @ self.Q.T

    def offsets_back(self, O):
        """offsets made in canonical space -> this body's local space"""
        return (np.asarray(O, float) @ self.Q) / self.s


# ------------------------------------------------------------------ page
def rig_state():
    r = rig()
    if r is None:
        return {}
    prof, m, missing = detect(r)
    return {"rig": r.name, "profile": prof, "map": m, "missing": missing, "roles": list(ROLES), "bones": [b.name for b in r.data.bones]}


def op_rig_map(p):
    r = need_rig()
    if p.get("role"):
        set_bone_map(r, {p["role"]: p.get("bone") or ""})
    prof, m, missing = detect(r)
    if missing:
        return "rig %s (%s): still missing %s" % (r.name, prof, ", ".join(missing))
    return "rig %s (%s): all %d body parts found" % (r.name, prof, len(ROLES))


EXTRA_STATE["rigmap"] = rig_state
OPS["rig_map"] = op_rig_map
