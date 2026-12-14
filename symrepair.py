"""Symmetry check and repair (step 2 of claude/crayon_topology_plan.md).

Check:   every point is mirrored across the axis Crayon's Symmetry uses and matched with the nearest point there. Reports points with no
         partner (the sides have different topology; grouped by body part), pairs that are slightly off, points that should sit on the
         middle line but don't, and how much of the edge layout matches across the sides.
Snap:    moves paired points so the sides match: the average of each pair, or one side copied onto the other. Points near the middle go
         exactly onto it.
Rebuild: throws one side away and replaces it with a mirror of the other (cut at the middle, mirror, weld). Weights follow, with
         left/right group names swapped (arm.L <-> arm.R ...), so the result is symmetric in shape, topology and weights.
All three refuse while the mesh has shape keys (moving the base mesh would break them). Each is one undo step and is logged.
"""
import bmesh
import numpy as np
from mathutils import kdtree

from . import core, symmetry
from .core import OPS, EXTRA_STATE, OVERLAY, need_body

STATE = {"text": "", "pct": None}


def _tol(P, p):
    h = float(P[:, 2].max() - P[:, 2].min()) or 1.0
    mm = float(p.get("tol") or 0)
    return (mm / 1000.0) if mm > 0 else 0.001 * h, h


def _coords(ob):
    me = ob.data
    P = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", P)
    return P.reshape(-1, 3)


def pairs(P, ax, tol):
    """partner of every point (-1 = none) and which points are on the middle line; partners are mutual nearest mirrors"""
    n = len(P)
    kd = kdtree.KDTree(n)
    for i, q in enumerate(P):
        kd.insert(q, i)
    kd.balance()
    Q = P.copy()
    Q[:, ax] *= -1.0
    near = np.full(n, -1)
    dist = np.full(n, np.inf)
    for i in range(n):
        _c, j, d = kd.find(Q[i])
        if j is not None:
            near[i], dist[i] = j, d
    middle = np.abs(P[:, ax]) <= tol
    mate = np.full(n, -1)
    for i in range(n):
        j = near[i]
        if middle[i]:
            mate[i] = i
        elif j >= 0 and dist[i] <= tol and near[j] == i and not middle[j]:
            mate[i] = j
    return mate, middle, dist


def _no_keys(ob):
    if ob.data.shape_keys is not None:
        raise RuntimeError("this mesh has shape keys: apply or remove them first (Body shape > Apply to mesh), repair, then rebuild the sliders")
    if ob.mode != "OBJECT":
        import bpy
        bpy.ops.object.mode_set(mode="OBJECT")


def _part_of(ob, idx):
    """the vertex group each point belongs to most (for 'unpaired points: handL 20, ...')"""
    names = {}
    for i in idx:
        gs = [(g.weight, ob.vertex_groups[g.group].name) for g in ob.data.vertices[int(i)].groups
              if not ob.vertex_groups[g.group].name.startswith("crayon_")]
        name = max(gs)[1] if gs else "no group"
        names[name] = names.get(name, 0) + 1
    return ", ".join("%s %d" % kv for kv in sorted(names.items(), key=lambda kv: -kv[1])[:6])


def check(ob, p=None):
    p = p or {}
    P = _coords(ob)
    ax = symmetry.pick_axis(P)
    tol, h = _tol(P, p)
    mate, middle, dist = pairs(P, ax, tol)
    n = len(P)
    unpaired = np.nonzero(mate < 0)[0]
    paired = np.nonzero((mate >= 0) & ~middle)[0]
    off = paired[dist[paired] > 1e-5]
    off_mid = np.nonzero(middle & (np.abs(P[:, ax]) > 1e-6))[0]
    e = np.empty(len(ob.data.edges) * 2, dtype=np.int64)
    ob.data.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    have = {(min(a, b), max(a, b)) for a, b in e}
    ok_e = 0
    for a, b in e:
        ma, mb = mate[a], mate[b]
        if ma >= 0 and mb >= 0 and (min(ma, mb), max(ma, mb)) in have:
            ok_e += 1
    pct = 100.0 * (n - len(unpaired)) / max(n, 1)
    worst = float(dist[paired].max()) if len(paired) else 0.0
    txt = ("across the %s axis (tolerance %.2f mm): %.1f%% of points paired; %d unpaired%s; %d pairs slightly off (worst %.2f mm); "
           "%d points near the middle not exactly on it; %.1f%% of edges have a mirror edge" % (
               "XY"[ax], tol * 1000, pct, len(unpaired), (" (" + _part_of(ob, unpaired) + ")") if len(unpaired) else "",
               len(off), worst * 1000, len(off_mid), 100.0 * ok_e / max(len(e), 1)))
    STATE.update(text=txt, pct=round(pct, 1))
    return {"ax": ax, "tol": tol, "mate": mate, "middle": middle, "unpaired": unpaired, "off": off, "off_mid": off_mid,
            "edges_pct": 100.0 * ok_e / max(len(e), 1), "pct": pct, "text": txt, "P": P}


def op_check(p):
    ob = need_body()
    r = check(ob, p)
    OVERLAY["mode"] = "symmetry"
    symmetry._cache["key"] = None
    core.log("symmetry check: " + r["text"], "error" if len(r["unpaired"]) else "info")
    return "symmetry check: " + r["text"]


def op_snap(p):
    """mode: average | left_to_right | right_to_left"""
    ob = need_body()
    _no_keys(ob)
    r = check(ob, p)
    P, mate, middle, ax = r["P"].copy(), r["mate"], r["middle"], r["ax"]
    mode = p.get("mode", "average")
    ls = symmetry._left_sign(ob, P, ax)
    moved = 0
    for i in np.nonzero((mate >= 0) & ~middle)[0]:
        j = mate[i]
        if j < i:
            continue
        a, b = P[i].copy(), P[j].copy()
        mb = b.copy(); mb[ax] *= -1.0                                     # j seen from i's side
        if mode == "average":
            t = (a + mb) * 0.5
        else:
            left_i = P[i, ax] * ls > 0
            src_is_i = left_i if mode == "left_to_right" else not left_i
            t = a if src_is_i else mb
        ti, tj = t.copy(), t.copy()
        tj[ax] *= -1.0
        if np.abs(ti - P[i]).max() > 0 or np.abs(tj - P[j]).max() > 0:
            moved += 1
        P[i], P[j] = ti, tj
    centred = int((np.abs(P[middle, ax]) > 0).sum())
    P[middle, ax] = 0.0
    ob.data.vertices.foreach_set("co", P.ravel())
    ob.data.update()
    core.CACHE.sig = None
    symmetry._cache["key"] = None
    after = check(ob, p)
    msg = "snapped %d pairs (%s) and put %d points exactly on the middle line; now: %s" % (moved, mode.replace("_", " "), centred, after["text"])
    core.log(msg, "ok")
    return msg


def op_rebuild(p):
    """keep: left | right: that side stays, the other becomes its mirror"""
    import bpy
    ob = need_body()
    _no_keys(ob)
    keep = p.get("keep", "left")
    P = _coords(ob)
    ax = symmetry.pick_axis(P)
    tol, h = _tol(P, p)
    ls = symmetry._left_sign(ob, P, ax)
    keep_sign = ls if keep == "left" else -ls                               # the kept side has coordinate * keep_sign > 0
    n0 = len(P)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for v in bm.verts:                                                     # points within the tolerance of the middle go onto it
        if abs(v.co[ax]) <= tol:
            v.co[ax] = 0.0
    no = [0.0, 0.0, 0.0]
    no[ax] = 1.0
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(bm, geom=geom, dist=tol * 0.01, plane_co=(0, 0, 0), plane_no=no,
                           clear_inner=keep_sign > 0, clear_outer=keep_sign < 0)
    kept = len(bm.verts)
    bm.verts.index_update()
    old = set(bm.verts)
    bmesh.ops.mirror(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], axis="XYZ"[ax], merge_dist=tol * 0.5)
    dl = bm.verts.layers.deform.active
    remap = {}
    for g in ob.vertex_groups:
        m = symmetry.mirror_group_name(g.name)
        other = ob.vertex_groups.get(m) if m else None
        if m and other is None:
            other = ob.vertex_groups.new(name=m)
        remap[g.index] = other.index if other is not None else g.index
    new = [v for v in bm.verts if v not in old]
    if dl is not None:
        for v in new:                                                      # the mirrored copies use the other side's groups
            w = dict(v[dl].items())
            for k in list(v[dl].keys()):
                del v[dl][k]
            for gi, wt in w.items():
                v[dl][remap.get(gi, gi)] = wt
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    core.CACHE.forget()
    core.weights_changed()
    symmetry._cache["key"] = None
    after = check(ob, p)
    msg = "rebuilt the %s side as a mirror of the %s (%d points before, %d kept, %d after); now: %s" % (
        "right" if keep == "left" else "left", keep, n0, kept, len(ob.data.vertices), after["text"])
    core.log(msg, "ok")
    return msg


EXTRA_STATE["symrepair"] = lambda: {"text": STATE["text"], "pct": STATE["pct"]}
OPS.update({"sym_check": op_check, "sym_snap": op_snap, "sym_rebuild": op_rebuild})
