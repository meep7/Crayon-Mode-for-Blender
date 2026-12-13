"""Body-part sliders: shape keys (dz_*) made from the CURRENT mesh, so hand sculpting is kept."""
import numpy as np
import bpy

from .core import PREFIX, OWN_PREFIXES, CACHE, OPS, SLIDER_LABELS, body, need_body, rig, ss, gauss, weight_table
from . import rigmap


# ------------------------------------------------------------------ the body-shape sliders (shape keys made from the CURRENT mesh)
class Region:
    """Where things are on this particular body, found from the rig (so it follows your edits) and the vertex groups.

    The maths below was made on the Deosin (2.1 m, facing +X). Any humanoid rig works: its bones are matched to body parts
    (rigmap.py), and the body is fitted onto the Deosin's size and facing (rigmap.Frame). P, N and joint[...] are in that fitted
    space; P_local is the mesh as it is, and offsets go back with frame.offsets_back."""

    def __init__(self, ob, r):
        if r is None:
            raise RuntimeError("%s has no rig: parent it to an armature or give it an Armature modifier" % ob.name)
        bm = rigmap.bone_map(r)                      # every body part must be found, before anything is changed
        me = ob.data
        n = len(me.vertices)
        keys = me.shape_keys
        co = np.empty(n * 3, dtype=np.float32)
        if keys is not None:
            keys.key_blocks[0].data.foreach_get("co", co)
        else:
            me.vertices.foreach_get("co", co)
        self.P_local = co.reshape(n, 3).astype(np.float64)
        P = self.P_local
        me.calc_loop_triangles()
        t = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", t)
        tri = t.reshape(-1, 3)
        fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
        N = np.zeros_like(P)
        for k in range(3):
            np.add.at(N, tri[:, k], fn)
        N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
        e = np.empty(len(me.edges) * 2, dtype=np.int32)
        me.edges.foreach_get("vertices", e)
        self.E = e.reshape(-1, 2)
        W = weight_table(ob)
        self.groups = {g.name: W[:, g.index] for g in ob.vertex_groups}
        self.bones = dict(bm)                        # body part -> bone name on this rig
        for role, bname in bm.items():               # skin weights by body part too (g("chest") on any rig)
            self.groups.setdefault(role, self.groups.get(bname, np.zeros(n)))
        inv = ob.matrix_world.inverted()
        to_local = lambda v: np.array(inv @ (r.matrix_world @ v))
        local_joint = {role: to_local(r.data.bones[bname].head_local) for role, bname in bm.items()}
        feet = [to_local(r.data.bones[bm[a]].tail_local) - local_joint[a] for a in ("ankleL", "ankleR")]
        local_joint["foot"] = (feet[0] + feet[1]) / 2.0
        self.frame = rigmap.Frame(local_joint)
        self.P = self.frame.points(P)
        Nc = self.frame.dirs(N)
        self.N = Nc / np.maximum(np.linalg.norm(Nc, axis=1), 1e-12)[:, None]
        self.joint = {role: self.frame.points(j[None, :])[0] for role, j in local_joint.items() if role != "foot"}
        self.z_hips = self.joint["hips"][2]
        self.z_neck = self.joint["neck"][2]
        self.z_sh = self.joint["shoulderL"][2]
        self.t = (self.P[:, 2] - self.z_hips) / (self.z_neck - self.z_hips)
        self.front = ss(0.1, 0.7, self.N[:, 0])
        self.back = ss(0.1, -0.6, self.N[:, 0])
        self.top = ss(0.0, 0.6, self.N[:, 2])

    def g(self, name):
        return self.groups.get(name, np.zeros(len(self.P)))

    def torso(self):
        return np.clip(self.g("chest") + self.g("spine"), 0.0, 1.0)

    def smooth(self, off, iters=6):
        """smooth an offset field over the mesh, so a slider never makes ripples"""
        E = self.E
        n = len(self.P)
        cnt = np.zeros(n)
        np.add.at(cnt, E[:, 0], 1.0)
        np.add.at(cnt, E[:, 1], 1.0)
        cnt = np.maximum(cnt, 1.0)
        for _ in range(iters):
            acc = np.zeros_like(off)
            np.add.at(acc, E[:, 0], off[E[:, 1]])
            np.add.at(acc, E[:, 1], off[E[:, 0]])
            off = 0.5 * off + 0.5 * acc / cnt[:, None]
        return off

    def radial(self, gname, a, b, amount, centre, width):
        """thicken a limb: push away from the axis a -> b, most around `centre` (0..1 along the limb) in a bump `width` wide"""
        A, B = self.joint[a], self.joint[b]
        ab = B - A
        tt = np.clip(((self.P - A) @ ab) / float(ab @ ab), 0.0, 1.0)
        axis_pt = A + tt[:, None] * ab
        rad = self.P - axis_pt
        prof = gauss(tt - centre, width)
        return rad * (amount * self.g(gname) * prof)[:, None]


def make_back_width(R):
    m = R.torso() * (1.0 - R.front) * ss(0.0, 0.3, R.t) * (1.0 - ss(0.8, 1.0, R.t))
    off = np.zeros_like(R.P)
    off[:, 1] = R.P[:, 1] * 0.12 * m
    return R.smooth(off)


def make_back_thickness(R):
    m = R.torso() * R.back * ss(0.1, 0.35, R.t) * (1.0 - ss(0.85, 1.0, R.t))
    return R.smooth(R.N * (0.04 * m)[:, None])


def make_traps(R):
    ay = np.abs(R.P[:, 1])
    m = np.clip(R.g("chest") + R.g("neck") * 0.6, 0, 1) * gauss(R.P[:, 2] - (R.z_sh - 0.03), 0.12) * ss(0.02, 0.1, ay) * (1.0 - ss(0.2, 0.32, ay)) * R.top
    return R.smooth(R.N * (0.05 * m)[:, None])


def make_chest_size(R):
    ay = np.abs(R.P[:, 1])
    m = R.torso() * R.front * gauss(R.P[:, 2] - (R.z_sh - 0.17), 0.12) * gauss(ay - 0.1, 0.12)
    d = 0.5 * R.N + np.array([0.5, 0.0, 0.0])
    return R.smooth(d * (0.04 * m)[:, None])


def make_chest_width(R):
    m = R.torso() * R.front * gauss(R.P[:, 2] - (R.z_sh - 0.2), 0.15)
    off = np.zeros_like(R.P)
    off[:, 1] = R.P[:, 1] * 0.08 * m
    return R.smooth(off)


def both(R, fn):
    return fn("L") + fn("R")


def make_upper_arm(R):
    return R.smooth(both(R, lambda s: R.radial("shoulder" + s, "shoulder" + s, "elbow" + s, 0.2, 0.3, 0.3)), 3)


def make_forearm(R):
    return R.smooth(both(R, lambda s: R.radial("elbow" + s, "elbow" + s, "hand" + s, 0.15, 0.3, 0.3)), 3)


def make_thigh(R):
    return R.smooth(both(R, lambda s: R.radial("hip" + s, "hip" + s, "knee" + s, 0.15, 0.4, 0.35)), 3)


def make_calf(R):
    return R.smooth(both(R, lambda s: R.radial("knee" + s, "knee" + s, "ankle" + s, 0.15, 0.3, 0.3)), 3)


def make_neck(R):
    return R.smooth(R.radial("neck", "neck", "head", 0.2, 0.0, 1.0), 3)


def make_waist(R):
    m = np.clip(R.g("spine") + 0.5 * R.g("hips"), 0, 1) * gauss(R.t - 0.1, 0.15)
    off = np.zeros_like(R.P)
    off[:, 1] = -R.P[:, 1] * 0.1 * m
    return R.smooth(off)


SLIDERS = [
    ("back_width", "Back width (lats)", make_back_width),
    ("back_thickness", "Back thickness", make_back_thickness),
    ("traps", "Traps", make_traps),
    ("chest_size", "Chest size", make_chest_size),
    ("chest_width", "Chest width", make_chest_width),
    ("upper_arm", "Upper arm", make_upper_arm),
    ("forearm", "Forearm", make_forearm),
    ("thigh", "Thigh", make_thigh),
    ("calf", "Calf", make_calf),
    ("neck", "Neck", make_neck),
    ("waist", "Waist (narrower)", make_waist),
]
SLIDER_LABELS.update({PREFIX + k: lab for (k, lab, _f) in SLIDERS})


def op_create_sliders(_p=None):
    ob = need_body()
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    me = ob.data
    R = Region(ob, rig())                       # checks the rig first: nothing is changed if this body can't have sliders
    offs = [(key, R.frame.offsets_back(fn(R))) for key, _label, fn in SLIDERS]
    if me.shape_keys is None:
        ob.shape_key_add(name="Basis", from_mix=False)
    for key, _label, fn in SLIDERS:
        name = PREFIX + key
        old = me.shape_keys.key_blocks.get(name)
        if old is not None:
            ob.shape_key_remove(old)
    base = R.P_local
    made = 0
    for key, off in offs:
        kb = ob.shape_key_add(name=PREFIX + key, from_mix=False)
        kb.slider_min = -1.0
        kb.slider_max = 2.0
        kb.value = 0.0
        kb.data.foreach_set("co", (base + off).astype(np.float32).ravel())
        made += 1
    me.update()
    return "made %d sliders from the current mesh" % made


def op_set(p):
    ob = need_body()
    kb = ob.data.shape_keys.key_blocks.get(p["name"]) if ob is not None and ob.data.shape_keys else None
    if kb is None or not kb.name.startswith(OWN_PREFIXES):
        raise RuntimeError("no such slider: %s" % p["name"])
    kb.value = float(p["value"])
    ob.data.update()
    return ""


def op_reset(_p=None):
    ob = body()
    if ob is None or ob.data.shape_keys is None:
        return "nothing to reset"
    for kb in ob.data.shape_keys.key_blocks:
        if kb.name.startswith(PREFIX):
            kb.value = 0.0
    ob.data.update()
    return "sliders reset"


def op_bake(_p=None):
    ob = body()
    if ob is None or ob.data.shape_keys is None:
        raise RuntimeError("there are no sliders to apply")
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    me = ob.data
    kbs = me.shape_keys.key_blocks
    others = [k.name for k in kbs[1:] if not k.name.startswith(OWN_PREFIXES)]
    if others:
        raise RuntimeError("the mesh has other shape keys (%s); apply or delete them first, then try again" % ", ".join(others))
    cache = CACHE
    base, mix, _kb = cache.basis_arrays(ob)
    ob.shape_key_clear()
    for _k in ("link_gs_pivots", "cm_state"):
        if _k in ob:
            del ob[_k]
    from . import texture                      # the textures are part of the mesh now: forget their layers
    texture.forget(ob)
    me.vertices.foreach_set("co", mix.astype(np.float32).ravel())
    me.update()
    return "applied: the sliders are now part of the mesh (and removed). Use Create sliders again for new ones."






OPS.update({"create_sliders": op_create_sliders, "set": op_set, "reset": op_reset, "bake": op_bake})
