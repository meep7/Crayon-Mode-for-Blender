"""Body composition: fat, muscle and showing bones, driven by vertex groups you paint in Blender.

Groups (you can add your own, just follow the names):
  fat_<region>     where fat can build up          (e.g. fat_belly)
  muscle_<region>  where muscle can build up       (e.g. muscle_chest)
  bone_<region>    where bones show through when the body is lean (e.g. bone_ribs)
Weight 1 = full effect. Each fat_/muscle_ group has a thickness (cm) = how far the surface moves at slider 1, along the normal or away from a bone axis.
The result is a set of shape keys on the body: cm_<group> for every fat_/muscle_ group and cm_bones for the lean 'bones showing' relief.
  Fat slider  -1 .. 1 :  -1 removes that fat, 0 = your mesh as it is, +1 adds the full thickness (and softens the muscle detail under it)
  Muscle slider -1 .. 1: same for muscle
  The bones relief fades in as fat (and muscle) go down. It is a shape key you can sculpt yourself (cm_bones).
"""
import json

import numpy as np
import bpy

from .core import OPS, EXTRA_STATE, CM_PREFIX, TARGET, STARTER_HOOK, WRITE_GROUP_HOOK, body, need_body, rig, weights_changed, weight_table
from .weights import weight_matrix, edges_of, neighbor_avg

RELIEF_KEY = CM_PREFIX + "bones"
FAMILIES = ("fat_", "muscle_")
DEFAULT_T = {"fat_": 0.03, "muscle_": 0.025}
DEFAULT_SMOOTH = {"fat_": 0.6, "muscle_": 0.0}


# ------------------------------------------------------------------ stored settings (on the object, so they travel with the .blend)
def load_json(ob, key, default):
    try:
        v = json.loads(ob.get(key) or "")
        return v if isinstance(v, dict) else default
    except Exception:
        return default


def get_spec(ob):
    return load_json(ob, "cm_spec", {})


def get_state(ob):
    st = load_json(ob, "cm_state", {})
    st.setdefault("fat", 0.0)
    st.setdefault("muscle", 0.0)
    st.setdefault("relief", 1.0)
    st.setdefault("mult", {})
    return st


def save(ob, key, d):
    ob[key] = json.dumps(d)


def family(name):
    for f in FAMILIES:
        if name.startswith(f):
            return f
    return None


def spec_for(spec, gname):
    f = family(gname)
    s = dict(spec.get(gname, {}))
    s.setdefault("T", DEFAULT_T.get(f, 0.03))
    s.setdefault("dir", "normal")
    s.setdefault("smooth", DEFAULT_SMOOTH.get(f, 0.0))
    return s


# ------------------------------------------------------------------ geometry helpers
def basis_positions(ob):
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    if me.shape_keys is not None:
        me.shape_keys.key_blocks[0].data.foreach_get("co", co)
    else:
        me.vertices.foreach_get("co", co)
    return co.reshape(n, 3).astype(np.float64)


def vertex_normals(ob, P):
    me = ob.data
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    tri = t.reshape(-1, 3)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    N = np.zeros_like(P)
    n = len(P)
    for c in range(3):
        for k in range(3):
            N[:, c] += np.bincount(tri[:, k], weights=fn[:, c], minlength=n)
    N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    for _ in range(2):                                   # a little smoothing so thickness never makes spikes
        N = 0.5 * N + 0.5 * neighbor_avg(ob, N)
        N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    return N


def bone_segments(ob, names):
    r = rig()
    segs = []
    if r is None:
        return segs
    inv = ob.matrix_world.inverted()
    for nm in names:
        b = r.data.bones.get(nm)
        if b is not None:
            a = np.array(inv @ (r.matrix_world @ b.head_local))
            z = np.array(inv @ (r.matrix_world @ b.tail_local))
            segs.append((a, z))
    return segs


def radial_dirs(P, N, segs):
    """unit vectors pointing away from the nearest of the given bone segments (falls back to the normal)"""
    if not segs:
        return N
    best = np.full(len(P), 1e9)
    out = N.copy()
    for a, z in segs:
        ab = z - a
        t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        c = a + t[:, None] * ab
        d = P - c
        dist = np.linalg.norm(d, axis=1)
        better = dist < best
        best = np.where(better, dist, best)
        u = d / np.maximum(dist, 1e-9)[:, None]
        out[better] = u[better]
    return out


_thick = {"key": None, "t": None}


def local_thickness(ob, P, N, max_d=0.5):
    """how deep the body is under each vertex (ray cast inward until it hits the far side or another part). Thin parts (lips, ears, fingers,
    gaps next to an arm) get a small value, so they can only move a little and never cross through themselves."""
    key = (ob.name, len(P), round(float(P.sum()), 4), round(float(np.abs(P).sum()), 3))
    if _thick["key"] == key:
        return _thick["t"]
    from mathutils.bvhtree import BVHTree
    me = ob.data
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    tri = t.reshape(-1, 3)
    tree = BVHTree.FromPolygons([tuple(v) for v in P.tolist()], [tuple(x) for x in tri.tolist()])
    th = np.full(len(P), max_d)
    for i in range(len(P)):
        d = -N[i]
        o = P[i] + d * 1e-4
        hit = tree.ray_cast(tuple(o), tuple(d), max_d)
        if hit[0] is not None:
            th[i] = hit[3]
    _thick.update(key=key, t=th)
    return th


def smooth_field(ob, d, iters=4):
    """smooth a field of movement vectors over the mesh, so neighbouring vertices move together (this is what stops surfaces folding inside out)"""
    for _ in range(iters):
        d = 0.5 * d + 0.5 * neighbor_avg(ob, d)
    return d


def limit_slope(ob, P, d, ratio=0.3, passes=10):
    """no two neighbouring vertices may move apart by more than `ratio` x their distance. This is the rule that stops a surface folding over itself
    (a ledge, a lip, a crease), so it works on any model."""
    E, _cnt = edges_of(ob)
    n = len(P)
    le = np.maximum(np.linalg.norm(P[E[:, 1]] - P[E[:, 0]], axis=1), 1e-4)
    for _ in range(passes):
        g_e = np.linalg.norm(d[E[:, 1]] - d[E[:, 0]], axis=1) / le
        g = np.zeros(n)
        np.maximum.at(g, E[:, 0], g_e)
        np.maximum.at(g, E[:, 1], g_e)
        sc = np.minimum(1.0, ratio / np.maximum(g, 1e-9))
        if (sc < 0.999).sum() == 0:
            break
        d = d * sc[:, None]
        d = 0.5 * d + 0.5 * neighbor_avg(ob, d)
    return d


def smoothed_surface(ob, P, iters=8):
    S = P.copy()
    for _ in range(iters):
        S = 0.5 * S + 0.5 * neighbor_avg(ob, S)
    return S


# ------------------------------------------------------------------ building the shape keys
def group_names(ob, prefixes):
    return [g.name for g in ob.vertex_groups if g.name.startswith(prefixes)]


def key_for(ob, name):
    sk = ob.data.shape_keys
    return sk.key_blocks.get(name) if sk is not None else None


def make_key(ob, name, positions):
    old = key_for(ob, name)
    keep = None
    if old is not None:
        keep = old.value
        ob.shape_key_remove(old)
    if ob.data.shape_keys is None:
        ob.shape_key_add(name="Basis", from_mix=False)
    kb = ob.shape_key_add(name=name, from_mix=False)
    kb.slider_min = -1.0
    kb.slider_max = 1.5
    kb.value = keep if keep is not None else 0.0
    kb.data.foreach_set("co", positions.astype(np.float32).ravel())
    return kb


def group_delta(ob, gname, w, P, N, spec):
    s = spec_for(spec, gname)
    if s["dir"].startswith("radial:"):
        d = radial_dirs(P, N, bone_segments(ob, [x for x in s["dir"][7:].split(",") if x]))
    else:
        d = N
    return d * (w * s["T"])[:, None], s


def op_build(p=None):
    ob = need_body()
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    W = weight_matrix(ob)
    all_names = group_names(ob, FAMILIES)
    names = [g for g in all_names if (W[:, ob.vertex_groups[g].index] > 1e-4).any()]      # unpainted groups make no keys
    if not names:
        if all_names:
            raise RuntimeError("the fat_* and muscle_* groups are all empty: paint some of them in Blender (Weight Paint), or press 'Make starter groups'")
        raise RuntimeError("no fat_* or muscle_* vertex groups yet. Press 'Make starter groups' or paint some in Blender (e.g. fat_belly, muscle_chest).")
    spec = get_spec(ob)
    P = basis_positions(ob)
    N = vertex_normals(ob, P)
    S = smoothed_surface(ob, P)
    th = local_thickness(ob, P, N)
    deltas = {}
    total = np.zeros(len(P))
    for gname in names:
        w = W[:, ob.vertex_groups[gname].index]
        d, s = group_delta(ob, gname, w, P, N, spec)
        d = limit_slope(ob, P, smooth_field(ob, d, 5))
        deltas[gname] = (d, w, s)
        total += np.linalg.norm(d, axis=1)
    # never move a vertex by more than 40 % of the body depth under it, whatever the groups add up to
    k = np.minimum(1.0, 0.4 * th / np.maximum(total, 1e-9))
    for gname in names:
        d, w, s = deltas[gname]
        make_key(ob, CM_PREFIX + gname, P + d * k[:, None])
        soft = CM_PREFIX + "soft_" + gname
        if s["smooth"] > 0 and family(gname) == "fat_":
            sd = (S - P) * (w * s["smooth"] * k)[:, None]
            sm = np.linalg.norm(sd, axis=1)
            sd = sd * np.minimum(1.0, 0.25 * th / np.maximum(sm, 1e-9))[:, None]
            make_key(ob, soft, P + sd)
        elif key_for(ob, soft) is not None:
            ob.shape_key_remove(key_for(ob, soft))
    sk = ob.data.shape_keys
    if sk is not None:
        for kb in list(sk.key_blocks):
            if kb.name.startswith(CM_PREFIX) and kb.name != RELIEF_KEY:
                base = kb.name[len(CM_PREFIX):]
                if base.startswith("soft_"):
                    base = base[5:]
                if base not in names:
                    ob.shape_key_remove(kb)
    ob.data.update()
    apply_values(ob)
    return "built %d fat/muscle keys from your groups" % len(names)


def lean_of(f, m):
    pos = lambda x: max(0.0, x)
    v = min(1.0, pos(-f) + 0.5 * pos(-m)) * (1.0 - 0.75 * min(1.0, pos(m)))
    return v


def apply_values(ob):
    st = get_state(ob)
    sk = ob.data.shape_keys
    if sk is None:
        return
    for kb in sk.key_blocks:
        if not kb.name.startswith(CM_PREFIX):
            continue
        g = kb.name[len(CM_PREFIX):]
        if g.startswith("soft_"):                    # the 'fat hides muscle definition' smoothing: only when fat is added
            kb.value = max(0.0, st["fat"]) * st["mult"].get(g[5:], 1.0)
            continue
        if kb.name == RELIEF_KEY:
            kb.value = lean_of(st["fat"], st["muscle"]) * st["relief"]
            continue
        f = family(g)
        if f == "fat_":
            kb.value = st["fat"] * st["mult"].get(g, 1.0)
        elif f == "muscle_":
            kb.value = st["muscle"] * st["mult"].get(g, 1.0)
    ob.data.update()


def op_set(p):
    ob = need_body()
    st = get_state(ob)
    for k in ("fat", "muscle", "relief"):
        if k in p:
            st[k] = float(p[k])
    if p.get("group"):
        st["mult"][p["group"]] = float(p.get("mult", 1.0))
    save(ob, "cm_state", st)
    apply_values(ob)
    return ""


def op_T(p):
    ob = need_body()
    spec = get_spec(ob)
    g = p["group"]
    s = spec.get(g, {})
    s["T"] = max(0.0, float(p["cm"]) / 100.0)
    spec[g] = s
    save(ob, "cm_spec", spec)
    op_build()
    return ""


def op_reset(_p=None):
    ob = need_body()
    st = get_state(ob)
    st["fat"] = 0.0
    st["muscle"] = 0.0
    save(ob, "cm_state", st)
    apply_values(ob)
    return "fat and muscle back to your mesh as it is"


def op_remove(_p=None):
    ob = need_body()
    sk = ob.data.shape_keys
    if sk is not None:
        for kb in list(sk.key_blocks):
            if kb.name.startswith(CM_PREFIX):
                ob.shape_key_remove(kb)
    ob.data.update()
    return "removed the composition shape keys (your groups are untouched)"


def op_relief_edit(p):
    ob = need_body()
    kb = key_for(ob, RELIEF_KEY)
    if kb is None:
        raise RuntimeError("there is no bones relief yet (press 'Make starter groups' or 'Rebuild bones relief')")
    sk = ob.data.shape_keys
    if p.get("on", True):
        sk.use_relative = True
        names = [k.name for k in sk.key_blocks]
        ob.active_shape_key_index = names.index(RELIEF_KEY)
        ob.show_only_shape_key = True
        kb.value = 1.0
        return "Sculpt the bones relief now: it is shown alone at full strength. Tab into Sculpt Mode in Blender, then press 'Done' here."
    ob.show_only_shape_key = False
    apply_values(ob)
    return "back to normal view (relief strength follows the sliders again)"


def comp_state():
    ob = body()
    if ob is None:          # no mesh loaded: the same fields, empty (the page's panel reads them all)
        return {"fat": 0.0, "muscle": 0.0, "relief": 0.0, "lean": 0.0, "regions": [], "bones": [], "has_relief": False, "editing": False}
    st = get_state(ob)
    spec = get_spec(ob)
    sk = ob.data.shape_keys
    have = {kb.name for kb in sk.key_blocks} if sk is not None else set()
    regions = []
    for g in group_names(ob, FAMILIES):
        s = spec_for(spec, g)
        regions.append({"name": g, "kind": family(g)[:-1], "cm": round(s["T"] * 100, 2), "mult": st["mult"].get(g, 1.0), "built": (CM_PREFIX + g) in have})
    return {"fat": st["fat"], "muscle": st["muscle"], "relief": st["relief"], "lean": round(lean_of(st["fat"], st["muscle"]), 3),
            "regions": regions, "bones": group_names(ob, ("bone_",)), "has_relief": RELIEF_KEY in have, "editing": bool(ob.show_only_shape_key)}


OPS.update({"cm_build": op_build, "cm_set": op_set, "cm_T": op_T, "cm_reset": op_reset, "cm_remove": op_remove, "cm_relief_edit": op_relief_edit})

# ------------------------------------------------------------------ bones relief (built from the bone_* groups, each with a style)
#   style "bump"   : raise the surface by amp where the group is painted        (cheekbone, collarbone, knuckle...)
#   style "hollow" : sink the surface by amp where it is painted                (cheek hollow, temple...)
#   style "ridges" : parallel ridges along an axis, `wave` metres apart          (ribs, spine bumps)
RELIEF_DEFAULT = {"style": "bump", "amp": 0.004, "wave": 0.04, "axis": "z", "slant": 0.0}


def relief_spec(spec, g):
    d = dict(RELIEF_DEFAULT)
    d.update(spec.get(g, {}))
    return d


def op_relief_build(_p=None):
    ob = need_body()
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    names = group_names(ob, ("bone_",))
    if not names:
        raise RuntimeError("no bone_* vertex groups yet (ribs, cheekbone, collarbone...). Press 'Make template groups' or paint some.")
    W = weight_matrix(ob)
    if not any((W[:, ob.vertex_groups[g].index] > 1e-4).any() for g in names):
        raise RuntimeError("the bone_* groups are all empty: paint some of them in Blender (Weight Paint), or press 'Make starter groups'")
    spec = get_spec(ob)
    P = basis_positions(ob)
    N = vertex_normals(ob, P)
    delta = np.zeros_like(P)
    for g in names:
        s = relief_spec(spec, g)
        w = W[:, ob.vertex_groups[g].index]
        if not (w > 1e-4).any():
            continue
        if s["style"] == "hollow":
            pat = -np.ones(len(P))
        elif s["style"] == "ridges":
            ai = {"x": 0, "y": 1, "z": 2}.get(s["axis"], 2)
            coord = P[:, ai] + s["slant"] * np.abs(P[:, 1])
            pat = np.cos(2 * np.pi * coord / max(s["wave"], 1e-3))
        else:
            pat = np.ones(len(P))
        delta += N * (s["amp"] * w * pat)[:, None]
    th = local_thickness(ob, P, N)
    delta = smooth_field(ob, delta, 1)
    mag = np.linalg.norm(delta, axis=1)
    delta = delta * np.minimum(1.0, 0.4 * th / np.maximum(mag, 1e-9))[:, None]
    make_key(ob, RELIEF_KEY, P + delta)
    ob.data.update()
    apply_values(ob)
    return "bones relief rebuilt from %d bone_ groups (this replaces any sculpting you did on cm_bones)" % len(names)


def op_relief_style(p):
    ob = need_body()
    spec = get_spec(ob)
    g = p["group"]
    s = spec.get(g, {})
    for k in ("style", "axis"):
        if k in p:
            s[k] = p[k]
    for k in ("amp", "wave", "slant"):
        if k in p:
            s[k] = float(p[k])
    spec[g] = s
    save(ob, "cm_spec", spec)
    return ""


# ------------------------------------------------------------------ template groups + starter profiles (for particular models)
TEMPLATE = {
    "fat_belly": {"T": 0.06}, "fat_flanks": {"T": 0.045}, "fat_back": {"T": 0.04}, "fat_chest": {"T": 0.03}, "fat_glutes": {"T": 0.05},
    "fat_thighs": {"T": 0.035}, "fat_arms": {"T": 0.02}, "fat_calves": {"T": 0.012}, "fat_neck": {"T": 0.02}, "fat_face": {"T": 0.014},
    "muscle_chest": {"T": 0.03}, "muscle_back": {"T": 0.03}, "muscle_traps": {"T": 0.035}, "muscle_core": {"T": 0.015},
    "muscle_shoulders": {"T": 0.028}, "muscle_arms": {"T": 0.022}, "muscle_glutes": {"T": 0.03}, "muscle_thighs": {"T": 0.03},
    "muscle_calves": {"T": 0.025}, "muscle_neck": {"T": 0.015},
    "bone_ribs": {"style": "ridges", "amp": 0.010, "wave": 0.05, "axis": "z", "slant": 0.35},
    "bone_sternum": {"style": "bump", "amp": 0.008}, "bone_collar": {"style": "bump", "amp": 0.010},
    "bone_collar_hollow": {"style": "hollow", "amp": 0.010}, "bone_spine": {"style": "ridges", "amp": 0.003, "wave": 0.04, "axis": "z"},
    "bone_shoulderblade": {"style": "bump", "amp": 0.010}, "bone_pelvis": {"style": "bump", "amp": 0.010},
    "bone_cheek": {"style": "bump", "amp": 0.008}, "bone_cheek_hollow": {"style": "hollow", "amp": 0.010},
    "bone_temple_hollow": {"style": "hollow", "amp": 0.005}, "bone_brow": {"style": "bump", "amp": 0.004}, "bone_jaw": {"style": "bump", "amp": 0.005},
    "bone_joints": {"style": "bump", "amp": 0.008}, "bone_shins": {"style": "bump", "amp": 0.004},
}


def op_template(_p=None):
    ob = need_body()
    spec = get_spec(ob)
    made = 0
    for g, s in TEMPLATE.items():
        if ob.vertex_groups.get(g) is None:
            ob.vertex_groups.new(name=g)
            made += 1
        if g not in spec:
            spec[g] = dict(s)
    save(ob, "cm_spec", spec)
    return "made %d empty groups (fat_*, muscle_*, bone_*) ready to paint; existing ones were left alone" % made


STARTERS = {}      # name -> function(ob) that paints the groups for one kind of model. Register your own with link.register_starter(name, fn)


def register_starter(name, fn, doc=""):
    STARTERS[name] = {"fn": fn, "doc": doc}


STARTER_HOOK[0] = register_starter


def write_group(ob, name, w, T=None, spec_extra=None):
    """(re)create a vertex group from a weight array"""
    old = ob.vertex_groups.get(name)
    if old is not None:
        ob.vertex_groups.remove(old)
    g = ob.vertex_groups.new(name=name)
    w = np.clip(w, 0.0, 1.0)
    q = np.round(w * 50).astype(int)
    for level in np.unique(q):
        if level <= 0:
            continue
        idx = np.where(q == level)[0]
        g.add([int(i) for i in idx], float(level) / 50.0, "REPLACE")
    weights_changed(ob)
    return g


WRITE_GROUP_HOOK[0] = write_group


def op_starter(p):
    ob = need_body()
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    name = p["name"]
    if name not in STARTERS:
        raise RuntimeError("unknown starter " + str(name))
    msg = STARTERS[name]["fn"](ob)          # paint first: a starter that can't handle this model stops before anything is made
    op_template()
    W = weight_table(ob)
    painted = lambda pre: any(float(W[:, g.index].max(initial=0.0)) > 1e-4 for g in ob.vertex_groups if g.name.startswith(pre))
    done = []
    if painted(("fat_", "muscle_")):
        op_build()
        done.append("fat, muscle")
    if painted(("bone_",)):
        op_relief_build()
        done.append("bones relief")
    return "%s. %s built." % (msg or name, " and ".join(done).capitalize() if done else "Nothing")


def op_set_target(p):
    ob = bpy.data.objects.get(p.get("name"))
    if ob is None or ob.type != "MESH":
        raise RuntimeError("not a mesh object")
    from . import core
    return core.load(ob.name)


def extra():
    d = comp_state()
    d["starters"] = [{"name": k, "doc": v["doc"]} for k, v in STARTERS.items()]
    d["relief"] = {}
    ob = body()
    if ob is not None:
        spec = get_spec(ob)
        d["relief"] = {g: relief_spec(spec, g) for g in group_names(ob, ("bone_",))}
        for r in d.get("regions", []):
            r["dir"] = spec_for(spec, r["name"])["dir"]
    d["target"] = ob.name if ob is not None else ""
    d["meshes"] = [o.name for o in bpy.data.objects if o.type == "MESH"]
    return d


EXTRA_STATE["comp"] = extra
OPS.update({"cm_relief_build": op_relief_build, "cm_relief_style": op_relief_style, "cm_template": op_template, "cm_starter": op_starter, "set_target": op_set_target})


def op_dir(p):
    ob = need_body()
    spec = get_spec(ob)
    g = p["group"]
    s = spec.get(g, {})
    d = (p.get("dir") or "normal").strip()
    s["dir"] = d if (d == "normal" or d.startswith("radial:")) else "normal"
    spec[g] = s
    save(ob, "cm_spec", spec)
    op_build()
    return ""


OPS["cm_dir"] = op_dir
