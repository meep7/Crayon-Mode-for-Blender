"""Starter profile made on the Deosin. It works on any humanoid rig whose bones Crayon Mode can match to body parts
(Deosin, Mixamo, Rigify, the Blender metarig, Unreal, Unity/VRM names, or bones you set under Body shape > Rig bones). It only PAINTS the template groups (fat_*, muscle_*, bone_*) from the rig and the skin weights.
Nothing else in Crayon Mode depends on it: another model gets its own profile (see tools/example_starter.py) or you paint the groups by hand."""
import json

import numpy as np
import bpy

from .core import ss, gauss, rig
from .composition import register_starter, write_group, get_spec, save, TEMPLATE
from .sliders import Region


def paint(ob):
    r = rig()
    if r is None:
        raise RuntimeError("this starter needs a humanoid rig: parent %s to an armature or give it an Armature modifier" % ob.name)
    R = Region(ob, r)                         # body parts by role, positions fitted onto the Deosin's size and facing
    P, N = R.P, R.N
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    ay = np.abs(y)
    zh, zs, zn = R.z_hips, R.z_sh, R.z_neck
    g = R.g
    both = lambda a: g(a + "L") + g(a + "R")
    Wt = np.clip(g("chest") + g("spine") + 0.6 * g("hips"), 0, 1)
    front = ss(0.1, 0.7, N[:, 0])
    back = ss(0.1, -0.6, N[:, 0])
    side = ss(0.45, 0.85, np.abs(N[:, 1]))
    top = ss(0.0, 0.6, N[:, 2])
    legs = np.clip(both("hip") + both("knee") + both("ankle"), 0, 1)
    F = json.loads(bpy.data.texts["deosin_face.json"].as_string()) if "deosin_face.json" in bpy.data.texts else {}
    eye_z, brow_z, chin_z = F.get("eye_z", 1.903), F.get("brow_z", 1.935), F.get("chin_z", 1.692)
    head = g("head")
    face = head * ss(0.15, 0.6, N[:, 0]) * ss(1.66, 1.72, z)

    G = {}
    # ---- fat
    G["fat_belly"] = Wt * front * gauss(z - (zh + 0.14), 0.13) * (1 - ss(0.15, 0.25, ay))
    G["fat_flanks"] = Wt * side * gauss(z - (zh + 0.16), 0.12)
    G["fat_back"] = Wt * back * gauss(z - (zh + 0.30), 0.16)
    G["fat_chest"] = Wt * front * gauss(z - (zs - 0.28), 0.09) * gauss(ay - 0.1, 0.1)
    G["fat_glutes"] = np.clip(g("hips") + both("hip"), 0, 1) * back * gauss(z - (zh - 0.05), 0.13)
    G["fat_thighs"] = np.clip(both("hip"), 0, 1) * gauss(z - (zh - 0.35), 0.3)
    G["fat_arms"] = np.clip(both("shoulder") + 0.7 * both("elbow"), 0, 1) * (gauss(z - 1.5, 0.15) + 0.6 * gauss(z - 1.15, 0.12))
    G["fat_calves"] = np.clip(both("knee"), 0, 1) * gauss(z - 0.35, 0.22)
    G["fat_neck"] = g("neck")
    G["fat_face"] = head * front * gauss(z - 1.78, 0.08) * (1 - ss(0.1, 0.15, ay))
    # ---- muscle
    G["muscle_chest"] = Wt * front * gauss(z - (zs - 0.17), 0.1) * gauss(ay - 0.1, 0.09)
    G["muscle_back"] = Wt * back * gauss(z - (zs - 0.2), 0.2) * ss(0.02, 0.1, ay)
    G["muscle_traps"] = np.clip(g("chest") + g("neck"), 0, 1) * top * gauss(z - (zs + 0.01), 0.1) * ss(0.02, 0.1, ay) * (1 - ss(0.2, 0.32, ay))
    G["muscle_core"] = Wt * front * gauss(z - (zh + 0.15), 0.14) * (1 - ss(0.1, 0.16, ay))
    G["muscle_shoulders"] = np.clip(both("shoulder"), 0, 1) * gauss(z - (zs - 0.04), 0.1)
    G["muscle_arms"] = np.clip(both("shoulder") + both("elbow"), 0, 1) * (gauss(z - 1.5, 0.12) + 0.8 * gauss(z - 1.17, 0.1))
    G["muscle_glutes"] = back * gauss(z - (zh - 0.02), 0.1) * np.clip(g("hips") + both("hip"), 0, 1)
    G["muscle_thighs"] = np.clip(both("hip"), 0, 1) * gauss(z - (zh - 0.33), 0.22)
    G["muscle_calves"] = np.clip(both("knee"), 0, 1) * gauss(z - 0.32, 0.15)
    G["muscle_neck"] = g("neck")
    # ---- bones
    rib_zone = ss(zh + 0.12, zh + 0.22, z) * (1 - ss(zs - 0.2, zs - 0.12, z))
    G["bone_ribs"] = Wt * np.clip(front * 0.85 + side, 0, 1) * rib_zone
    G["bone_sternum"] = Wt * front * gauss(ay, 0.03) * ss(zs - 0.4, zs - 0.34, z) * (1 - ss(zs - 0.02, zs + 0.03, z))
    zline = zs + 0.02 - 0.3 * np.clip(ay - 0.02, 0, 1)               # collarbone line, sloping down towards the shoulder
    d = z - zline
    clav_ok = front * np.clip(g("chest") + g("neck") + 0.5 * both("shoulder"), 0, 1) * (1 - ss(0.2, 0.26, ay))
    G["bone_collar"] = clav_ok * gauss(d, 0.014)
    G["bone_collar_hollow"] = clav_ok * gauss(d - 0.045, 0.02)
    G["bone_spine"] = Wt * back * gauss(ay, 0.015)
    G["bone_shoulderblade"] = Wt * back * gauss(ay - 0.12, 0.045) * gauss(z - (zs - 0.17), 0.09)
    G["bone_pelvis"] = Wt * np.clip(front + side, 0, 1) * gauss(ay - 0.15, 0.035) * gauss(z - (zh + 0.08), 0.04)
    G["bone_cheek"] = face * gauss(ay - 0.085, 0.025) * gauss(z - (eye_z - 0.04), 0.03)
    G["bone_cheek_hollow"] = face * gauss(ay - 0.065, 0.035) * gauss(z - (eye_z - 0.115), 0.04)
    G["bone_temple_hollow"] = head * ss(0.0, 0.4, np.abs(N[:, 1])) * gauss(ay - 0.115, 0.03) * gauss(z - (eye_z + 0.07), 0.04)
    G["bone_brow"] = head * front * gauss(z - brow_z, 0.016) * (1 - ss(0.1, 0.15, ay))
    G["bone_jaw"] = head * (gauss(ay - 0.105, 0.03) * gauss(z - (chin_z + 0.05), 0.035) + front * gauss(ay, 0.03) * gauss(z - chin_z, 0.02))
    joints = np.zeros(len(P))
    for jn in ("kneeL", "kneeR", "elbowL", "elbowR"):
        jp = R.joint[jn]
        joints = np.maximum(joints, gauss(np.linalg.norm(P - jp, axis=1), 0.04))
    G["bone_joints"] = joints
    G["bone_shins"] = np.clip(both("knee"), 0, 1) * (front ** 6) * gauss(z - 0.32, 0.2)

    spec = get_spec(ob)
    radial = {"fat_thighs": "hipL,hipR", "fat_arms": "shoulderL,elbowL,shoulderR,elbowR", "fat_calves": "kneeL,kneeR", "fat_neck": "neck",
              "muscle_shoulders": "shoulderL,shoulderR", "muscle_arms": "shoulderL,elbowL,shoulderR,elbowR", "muscle_thighs": "hipL,hipR",
              "muscle_calves": "kneeL,kneeR", "muscle_neck": "neck"}
    for name, w in G.items():
        write_group(ob, name, w)
        s = spec.get(name, dict(TEMPLATE.get(name, {})))
        if name in radial:                    # the rig's own bone names, so radial pushes follow this rig
            s["dir"] = "radial:" + ",".join(R.bones[role] for role in radial[name].split(","))
        spec[name] = s
    save(ob, "cm_spec", spec)
    return "painted %d groups from the rig %s" % (len(G), r.name)


register_starter("Deosin (21-bone rig)", paint, "Paints fat_*, muscle_* and bone_* groups from the rig and skin weights (made on the Deosin; any humanoid rig)")
