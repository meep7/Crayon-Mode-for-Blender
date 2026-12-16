"""Retopologize (step 5 of claude/crayon_topology_plan.md, version 1): rebuild the whole mesh as clean quads.

Engine: Blender's QuadriFlow remesher, run on a temporary copy. Crayon adds:
  symmetric      left and right come out as exact mirrors (QuadriFlow follows the mesh's mirror setting on the symmetry axis)
  keep shape     every new point is put back onto the original surface
  density        the detail map inflates detailed body parts (through the rig) before remeshing, so they get more faces
  keep UVs       the UV map is carried over, each new face from the island its centre lands in
  aim            optionally, a similarity to aim for: a few runs, keeping the smallest that meets it
  keep skin      bone weights (and every other vertex group) are carried over from the nearest point of the original surface
                 (interpolated across its triangle), then normalized and limited to 4 bones
  score          similarity both ways, as for Shape Reduce: how far the original surface is from the new one, and back
Preview swaps the new mesh in; Apply keeps it, Cancel puts the original back exactly.
Limits of version 1 (found while building it, on the Deosin):
  - whole mesh only: QuadriFlow does not keep an open part's border, and refuses half a mesh
  - QuadriFlow takes no density map; Crayon gets one anyway by inflating each body part through the rig before remeshing (by the
    detail map's average over the points each bone moves) and mapping the result back: per body part, not finer
  - no edge loops at the joints: QuadriFlow's edges spiral around the limbs (no closed loops at elbows or knees) and guide edges
    (marked sharp) either did nothing useful or made it refuse the mesh; joint loops need a remesher steered by the bones
  - UV maps are carried over island by island; faces that sit on a seam may stretch
"""
import time

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import core
from .core import OPS, EXTRA_STATE, need_body

S = {}


def _coords(me):
    P = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", P)
    return P.reshape(-1, 3)


def _transfer_groups(names, src_P, src_tris, W, new_me, new_ob):
    """every vertex group of the original onto the new mesh: nearest point of the original surface, interpolated across its triangle"""
    bvh = BVHTree.FromPolygons(src_P.tolist(), [tuple(t) for t in src_tris])
    newP = _coords(new_me)
    n = len(newP)
    out = np.zeros((n, W.shape[1]))
    for i in range(n):
        loc, _nrm, fi, _d = bvh.find_nearest(newP[i])
        if loc is None:
            continue
        a, b, c = src_tris[fi]
        pa, pb, pc = src_P[a], src_P[b], src_P[c]
        v0, v1, v2 = pb - pa, pc - pa, np.array(loc) - pa          # barycentric weights of the nearest point
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-20:
            wb = wc = 1.0 / 3.0
        else:
            wb = (d11 * d20 - d01 * d21) / den
            wc = (d00 * d21 - d01 * d20) / den
        wa = 1.0 - wb - wc
        w = np.clip(np.array([wa, wb, wc]), 0, None)
        w = w / max(w.sum(), 1e-12)
        out[i] = w[0] * W[a] + w[1] * W[b] + w[2] * W[c]
    for gi, name in enumerate(names):                          # vertex groups live on the mesh (Blender 3.0+): make them again, in order
        g = new_ob.vertex_groups.get(name) or new_ob.vertex_groups.new(name=name)
        col = out[:, gi]
        q = np.round(col * 1000).astype(int)
        for level in np.unique(q[q > 0]):
            idx = np.nonzero(q == level)[0].tolist()
            g.add(idx, float(level) / 1000.0, "REPLACE")
    return out


def _similarity(P0, T0, P1, T1, diag):
    b0 = BVHTree.FromPolygons(P0.tolist(), [tuple(t) for t in T0])
    b1 = BVHTree.FromPolygons(P1.tolist(), [tuple(t) for t in T1])
    cent0 = P0[np.asarray(T0)].mean(axis=1)
    d_old = [b1.find_nearest(p)[3] for p in np.concatenate([P0, cent0]).tolist()]   # the original surface to the new one
    d_new = [b0.find_nearest(p)[3] for p in P1.tolist()]                            # the new points back to the original
    d = np.array(d_old + d_new)
    return 1.0 - float(d.max()) / diag, float(np.max(d_old)) / diag, float(np.mean(d)) / diag, np.array(d_old[:len(P0)]) / diag


def _bary(q, pa, pb, pc):
    v0, v1, v2 = pb - pa, pc - pa, q - pa
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-20:
        return np.array([1 / 3, 1 / 3, 1 / 3])
    wb = (d11 * d20 - d01 * d21) / den
    wc = (d00 * d21 - d01 * d20) / den
    w = np.clip(np.array([1.0 - wb - wc, wb, wc]), 0, None)
    return w / max(w.sum(), 1e-12)


# ------------------------------------------------------------------ density from the detail map: inflate body parts through the rig
def _bone_scales(ob, W, names, strength, symmetric):
    """how much to inflate each bone's part before remeshing: QuadriFlow spreads faces evenly over the surface it gets, so a part
    inflated 2x gets about 4x the faces. From the detail map's average over the points each bone moves (1 / sqrt of the allowed movement)."""
    from . import detailmap
    d = detailmap.read(ob)
    r = core.rig()
    if d is None or r is None:
        return {}
    gi = {n: i for i, n in enumerate(names)}
    out = {}
    for b in r.data.bones:
        if not b.use_deform or b.name not in gi:
            continue
        w = W[:, gi[b.name]]
        if w.sum() <= 0:
            continue
        dm = float((w * d).sum() / w.sum())
        out[b.name] = float(np.clip(1.0 / np.sqrt(detailmap.factor(dm, strength)), 0.5, 2.5))
    if symmetric:
        from . import symmetry
        for n in list(out):
            m = symmetry.mirror_group_name(n)
            if m and m in out:
                out[n] = out[m] = 0.5 * (out[n] + out[m])
    return out


def _warp(ob, W, names, scales):
    """the rest mesh with each bone's part scaled (linear blend skinning with the rig's own weights); the pose is set aside meanwhile"""
    r = core.rig()
    me = ob.data
    P = _coords(me)
    if not scales or r is None:
        return P
    saved = {pb.name: (tuple(pb.location), tuple(pb.rotation_quaternion), tuple(pb.rotation_euler), tuple(pb.rotation_axis_angle),
                       tuple(pb.scale)) for pb in r.pose.bones}
    pos_mode = r.data.pose_position
    try:
        r.data.pose_position = "POSE"
        for pb in r.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.rotation_euler = (0, 0, 0)
            pb.rotation_axis_angle = (0, 0, 1, 0)              # every rotation mode is cleared, whichever the bone uses
            s = scales.get(pb.name, 1.0)
            ps = 1.0
            q = pb.parent
            while q is not None:                               # the parent's scale is inherited: set this bone's own share
                if q.name in scales:
                    ps = scales[q.name]
                    break
                q = q.parent
            pb.scale = (s / ps,) * 3
        bpy.context.view_layer.update()
        A = ob.matrix_world.inverted() @ r.matrix_world
        Ai = A.inverted()
        gi = {n: i for i, n in enumerate(names)}
        bones = [pb for pb in r.pose.bones if pb.bone.use_deform and pb.name in gi]
        Wb = np.stack([W[:, gi[pb.name]] for pb in bones], axis=1) if bones else np.zeros((len(P), 0))
        tot = Wb.sum(axis=1)
        out = np.zeros_like(P)
        Ph = np.concatenate([P, np.ones((len(P), 1))], axis=1)
        for k, pb in enumerate(bones):
            M = np.array(A @ pb.matrix @ pb.bone.matrix_local.inverted() @ Ai)
            out += Wb[:, k:k + 1] * (Ph @ M.T)[:, :3]
        skinned = tot > 1e-9
        out[skinned] /= tot[skinned, None]
        out[~skinned] = P[~skinned]
        return out
    finally:
        for pb in r.pose.bones:
            lo, rq, re, ra, sc = saved[pb.name]
            pb.location, pb.rotation_quaternion, pb.rotation_euler, pb.rotation_axis_angle, pb.scale = lo, rq, re, ra, sc
        r.data.pose_position = pos_mode
        bpy.context.view_layer.update()


def _map_back(Q, Pw, P0, T0):
    """points made on the inflated surface back onto the real one: same triangle, same place within it"""
    if Pw is P0:
        return Q
    bw = BVHTree.FromPolygons(Pw.tolist(), [tuple(t) for t in T0])
    out = np.empty_like(Q)
    for i, q in enumerate(Q):
        loc, _n, fi, _d = bw.find_nearest(q)
        if loc is None:
            out[i] = q
            continue
        a, b, c = T0[fi]
        w = _bary(np.array(loc), Pw[a], Pw[b], Pw[c])
        out[i] = w[0] * P0[a] + w[1] * P0[b] + w[2] * P0[c]
    return out


# ------------------------------------------------------------------ UV map carried over, island by island
def _transfer_uvs(orig, P0, new_me):
    """each new face takes the UVs of the island its centre lands in (so a face never mixes two islands across a seam);
    returns the number of faces whose corners land in a different island (they sit on a seam and may stretch)"""
    layer = orig.uv_layers.active
    if layer is None:
        return None
    from .uvpreview import _read_uvs, _islands
    uv, starts, counts, lv = _read_uvs(orig, layer)
    isl = _islands(orig, uv, starts, counts, lv)
    orig.calc_loop_triangles()
    lt = orig.loop_triangles
    tv = np.array([t.vertices[:] for t in lt], dtype=np.int64)
    tl = np.array([t.loops[:] for t in lt], dtype=np.int64)
    tp = np.array([t.polygon_index for t in lt], dtype=np.int64)
    t_isl = isl[tp]
    ball = BVHTree.FromPolygons(P0.tolist(), [tuple(t) for t in tv])
    per = {}
    for k in np.unique(t_isl):
        ids = np.nonzero(t_isl == k)[0]
        per[int(k)] = (BVHTree.FromPolygons(P0.tolist(), [tuple(tv[i]) for i in ids]), ids)
    out_layer = new_me.uv_layers.new(name=layer.name)
    P1 = _coords(new_me)
    nuv = np.zeros((len(new_me.loops), 2))
    straddle = 0
    for poly in new_me.polygons:
        c = P1[list(poly.vertices)].mean(axis=0)
        hit = ball.find_nearest(c)
        if hit[0] is None:
            continue
        k = int(t_isl[hit[2]])
        bvh_k, ids = per[k]
        crossed = False
        for li, vi in zip(poly.loop_indices, poly.vertices):
            h2 = bvh_k.find_nearest(P1[vi])
            if h2[0] is None:
                continue
            tri = ids[h2[2]]
            w = _bary(np.array(h2[0]), P0[tv[tri, 0]], P0[tv[tri, 1]], P0[tv[tri, 2]])
            nuv[li] = w[0] * uv[tl[tri, 0]] + w[1] * uv[tl[tri, 1]] + w[2] * uv[tl[tri, 2]]
            g = ball.find_nearest(P1[vi])
            if g[0] is not None and int(t_isl[g[2]]) != k:
                crossed = True
        straddle += crossed
    out_layer.data.foreach_set("uv", nuv.ravel())
    return straddle


def quad_equivalent(me):
    """the mesh's size in quads: a quad counts 1, a triangle half, an n-gon (n - 2) / 2. QuadriFlow only makes quads, so
    this is the fair number to compare its result with (a mesh of 10,000 triangles is about 5,000 quads' worth)."""
    n = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_total", n)
    return float(((n - 2) * 0.5).sum())


def _now():
    """the card's "now" line: the loaded mesh's face count and its size in quads"""
    ob = core.body()
    if ob is None or ob.type != "MESH":
        return ""
    me = ob.data
    tag = (ob.name, me.name, len(me.polygons), core.EVENTS["n"])
    if NOW[0] != tag:                                   # counted again only when the mesh changes
        NOW[0], NOW[1] = tag, "now %s faces, about %s quads' worth" % (format(len(me.polygons), ","),
                                                                      format(int(round(quad_equivalent(me))), ","))
    return NOW[1]


NOW = [None, ""]


def _quadriflow(tmp, target, symmetric, seed):
    """QuadriFlow on `tmp`, aiming again (up to twice) while it lands more than 15% off the target; returns (faces, seconds)"""
    t0 = time.time()
    base_me = tmp.data.copy()
    ask = target
    try:
        tries = 3
        for attempt in range(tries):
            prev_active = bpy.context.view_layer.objects.active
            sel = [o for o in bpy.context.view_layer.objects if o.select_get()]
            for o in sel:
                o.select_set(False)
            tmp.select_set(True)
            bpy.context.view_layer.objects.active = tmp
            with bpy.context.temp_override(**core.ui_ctx(), object=tmp, active_object=tmp, selected_objects=[tmp]):
                r = bpy.ops.object.quadriflow_remesh(target_faces=int(ask), use_mesh_symmetry=symmetric, use_preserve_sharp=False,
                                                     use_preserve_boundary=True, seed=seed)
            tmp.select_set(False)
            for o in sel:
                o.select_set(True)
            bpy.context.view_layer.objects.active = prev_active
            got = len(tmp.data.polygons)
            if "FINISHED" not in r or got == 0:
                raise RuntimeError("QuadriFlow refused this mesh. It needs a closed, manifold mesh whose face normals all point outward: in "
                                   "Blender, Edit Mode > Select > Select All by Trait > Non Manifold shows the problem edges, and Mesh > "
                                   "Normals > Recalculate Outside fixes the normals. Very dense meshes (over about 200,000 points) can be "
                                   "refused even when clean: Shape Reduce them first.")
            if abs(got - target) <= 0.15 * target or attempt == tries - 1:
                break
            ask = ask * target / got                            # QuadriFlow lands near, not on, its target: aim again
            used = tmp.data
            tmp.data = base_me.copy()
            bpy.data.meshes.remove(used)
    finally:
        bpy.data.meshes.remove(base_me)
    return len(tmp.data.polygons), time.time() - t0


def retopo_steps(p):
    ob = need_body()
    if ob.data.shape_keys is not None:
        raise RuntimeError("this mesh has shape keys (sliders, fat / muscle): apply or remove them first (Body shape > Apply to mesh), "
                           "retopologize, then rebuild the sliders")
    core.set_mode(ob, "OBJECT")
    if S:
        op_cancel()
    if p.get("percent") is not None and not p.get("faces"):
        target = max(100, int(round(float(p["percent"]) / 100.0 * quad_equivalent(ob.data))))
    else:
        target = int(p.get("faces", 8000))
    symmetric = bool(p.get("symmetric", True))
    aim = float(p.get("aim", 0.0))                              # similarity to aim for (%), 0 = just use the face count
    yield 0.02, "reading the mesh..."
    me0 = ob.data
    P0 = _coords(me0)
    me0.calc_loop_triangles()
    T0 = np.array([t.vertices[:] for t in me0.loop_triangles], dtype=np.int64)
    diag = float(np.linalg.norm(P0.max(axis=0) - P0.min(axis=0))) or 1.0
    names = [g.name for g in ob.vertex_groups]
    W = core.weight_table(ob).copy() if names else np.zeros((len(P0), 0))
    active_group = ob.vertex_groups.active_index
    note = []
    ax = 0
    if symmetric:
        from . import symmetry
        ax = symmetry.pick_axis(P0)
        note.append("symmetric across %s" % "XYZ"[ax])
    scales = {}
    if p.get("use_detail", True) and names:
        scales = _bone_scales(ob, W, names, float(p.get("detail_strength", 1.0)), symmetric)
        if scales and max(abs(s - 1.0) for s in scales.values()) > 0.02:
            big = sorted(scales.items(), key=lambda kv: -kv[1])
            note.append("density from the detail map (%s)" % ", ".join("%s x%.1f" % (n, s * s) for n, s in big[:3]))
        else:
            scales = {}
    yield 0.05, "inflating the detailed parts..." if scales else "preparing..."
    Pw = _warp(ob, W, names, scales) if scales else P0
    bvh0 = BVHTree.FromPolygons(P0.tolist(), [tuple(t) for t in T0])
    tries = []                                                  # (faces, similarity, mesh) for each run
    done = False
    try:
        yield from _runs(ob, p, me0, P0, T0, Pw, bvh0, diag, W, names, active_group, note, ax, symmetric, aim, target, tries)
        done = True
    finally:
        if not done:                                            # cancelled (or failed) mid-way: drop every trial mesh
            for r in tries:
                if r[4].name in bpy.data.meshes and r[4].users == 0:
                    bpy.data.meshes.remove(r[4])
    return S.get("msg", "")


def _runs(ob, p, me0, P0, T0, Pw, bvh0, diag, W, names, active_group, note, ax, symmetric, aim, target, tries):
    want = target
    runs = 3 if aim > 0 else 1
    t_qf = 0.0
    for run in range(runs):
        tmp_me = me0.copy()
        for layer in list(tmp_me.uv_layers):
            tmp_me.uv_layers.remove(layer)
        tmp_me.vertices.foreach_set("co", Pw.ravel())
        tmp_me.update()
        if symmetric:
            setattr(tmp_me, "use_mirror_" + "xyz"[ax], True)
        tmp = bpy.data.objects.new("crayon_retopo_tmp", tmp_me)
        bpy.context.scene.collection.objects.link(tmp)
        try:
            yield 0.1 + 0.6 * run / runs, "QuadriFlow is building about %s quads%s (this step can't show progress)..." % (
                format(int(want), ","), (" (try %d of %d)" % (run + 1, runs)) if runs > 1 else "")
            nf, dt = _quadriflow(tmp, int(want), symmetric, int(p.get("seed", 0)))
            t_qf += dt
            new_me = tmp.data
            tmp.data = bpy.data.meshes.new("crayon_retopo_swap")       # keep new_me when the temporary object goes
        finally:
            old = tmp.data
            bpy.data.objects.remove(tmp)
            if old.users == 0:
                bpy.data.meshes.remove(old)
        Q = _coords(new_me)
        Q = _map_back(Q, Pw, P0, T0)
        for i in range(len(Q)):                                 # exactly onto the original surface
            hit = bvh0.find_nearest(Q[i])
            if hit[0] is not None:
                Q[i] = hit[0]
        if symmetric:
            Q[np.abs(Q[:, ax]) < 1e-5 * diag, ax] = 0.0
        new_me.vertices.foreach_set("co", Q.ravel())
        new_me.update()
        new_me.calc_loop_triangles()
        T1 = np.array([t.vertices[:] for t in new_me.loop_triangles], dtype=np.int64)
        sim, worst_old, avg, _gaps = _similarity(P0, T0, Q, T1, diag)
        tries.append((len(new_me.polygons), sim, worst_old, avg, new_me))
        if aim <= 0:
            break
        goal = 1.0 - aim / 100.0                                # the gap allowed
        gap = 1.0 - sim
        if gap <= goal and run > 0 and gap > 0.7 * goal:
            break                                               # met, and not by a wide margin
        want = max(500, min(60000, len(new_me.polygons) * (gap / max(goal, 1e-6)) ** 2))   # the gap shrinks about as 1/sqrt(faces)
    # the run to keep: with an aim, the smallest that meets it (else the closest); without, the only one
    if aim > 0:
        ok = [r for r in tries if 1.0 - r[1] <= 1.0 - aim / 100.0]
        keep = min(ok, key=lambda r: r[0]) if ok else max(tries, key=lambda r: r[1])
        note.append("aimed for %.1f%% similar in %d tries (%s)" % (aim, len(tries), ", ".join("%s faces: %.2f%%" % (format(r[0], ","), 100 * r[1]) for r in tries)))
    else:
        keep = tries[0]
    for r in tries:
        if r is not keep:
            bpy.data.meshes.remove(r[4])
    tries[:] = [keep]
    n_faces, sim, worst_old, avg, new_me = keep
    yield 0.85, "carrying the weights and UV map over..."
    orig = ob.data
    new_me.name = orig.name + "_retopo"
    have = {m.name for m in new_me.materials if m}
    for mat in orig.materials:
        if mat is not None and mat.name not in have:
            new_me.materials.append(mat)
    straddle = _transfer_uvs(orig, P0, new_me)
    if straddle is None:
        note.append("no UV map to carry over")
    else:
        note.append("UV map carried over (%d faces sit on a seam and may stretch)" % straddle)
    ob.data = new_me
    if names:
        _transfer_groups(names, P0, T0, W, new_me, ob)
        ob.vertex_groups.active_index = max(0, active_group)
        try:
            from . import weights
            weights.op_normalize({})
            weights.op_limit({"max": 4})
        except Exception as ex:
            note.append("weights not normalized (%s)" % ex)
    orig.use_fake_user = True                                  # kept for Cancel
    quads = sum(1 for poly in new_me.polygons if len(poly.vertices) == 4)
    S.update(ob=ob.name, orig=orig.name, new=new_me.name, faces0=len(orig.polygons), faces=n_faces, sim=sim, worst_old=worst_old)
    core.CACHE.forget()
    core.weights_changed()
    msg = ("preview: %s faces (%s quads) in place of %s (about %s quads' worth, so %d%% of it), QuadriFlow %.1f s; %.2f%% similar (the original surface is at most %.2f%% of "
           "the height from the new one, average %.3f%%); %s. Apply keeps it, Cancel puts the original back." % (
               format(n_faces, ","), format(quads, ","), format(len(orig.polygons), ","), format(int(round(quad_equivalent(orig))), ","),
               round(100 * n_faces / max(quad_equivalent(orig), 1)), t_qf, sim * 100, worst_old * 100,
               avg * 100, "; ".join(note) or "plain"))
    core.log("Retopologize: " + msg, "ok")
    S["msg"] = msg
    tries.clear()                                               # handed over: the kept mesh is on the object, the rest removed


def op_retopo(p):
    return core.run_sync(retopo_steps(p))


def preview_alive():
    """the preview is still on the mesh (Ctrl+Z can put the original back behind Crayon's back)"""
    if not S:
        return False
    ob = bpy.data.objects.get(S["ob"])
    return ob is not None and ob.data is not None and ob.data.name == S["new"]


def _forget_undone():
    orig = bpy.data.meshes.get(S.get("orig", ""))
    if orig is not None:
        orig.use_fake_user = False
    S.clear()


def op_apply(_p=None):
    if not S:
        raise RuntimeError("nothing to apply: press Preview first")
    if not preview_alive():
        _forget_undone()
        raise RuntimeError("nothing applied: the preview was undone (Ctrl+Z), so the original mesh is in place. Press Preview again "
                           "to retopologize.")
    orig = bpy.data.meshes.get(S["orig"])
    msg = "applied: %s faces in place of %s" % (format(S["faces"], ","), format(S["faces0"], ","))
    S.clear()
    if orig is not None and orig.users <= 1:
        orig.use_fake_user = False
        if orig.users == 0:
            bpy.data.meshes.remove(orig)
    core.log("Retopologize: " + msg, "ok")
    return msg


def op_cancel(_p=None):
    if not S:
        return "nothing to cancel"
    if not preview_alive():
        _forget_undone()
        return "nothing to cancel: the preview was already undone (Ctrl+Z)"
    ob = bpy.data.objects.get(S["ob"])
    orig = bpy.data.meshes.get(S["orig"])
    new = bpy.data.meshes.get(S["new"])
    if ob is not None and orig is not None:
        ob.data = orig
        orig.use_fake_user = False
    if new is not None and new.users == 0:
        bpy.data.meshes.remove(new)
    S.clear()
    core.CACHE.forget()
    core.weights_changed()
    return "cancelled: the original mesh is back"


def _run(p):
    if p.get("cancel"):
        return op_cancel()
    if p.get("apply"):
        return op_apply()
    return retopo_steps(p)


def _card():
    return [
        {"name": "percent", "type": "int", "label": "Size: % of the mesh now (under 100 = fewer faces)", "min": 5, "max": 150, "default": 60},
        {"name": "aim", "type": "float", "label": "Aim for similarity % (0 = off; above 0 ADDS faces until met)", "min": 0.0, "max": 99.9,
         "step": 0.1, "default": 0.0},
        {"name": "symmetric", "type": "bool", "label": "Keep left and right matched", "default": True},
        {"name": "use_detail", "type": "bool", "label": "Use detail map (more faces where it's high)", "default": True},
        {"name": "detail_strength", "type": "float", "label": "How much the map counts", "min": 0.0, "max": 1.0, "step": 0.05, "default": 1.0},
        {"name": "preview", "type": "button", "label": "Preview"},
        {"name": "apply", "type": "button", "label": "Apply"},
        {"name": "cancel", "type": "button", "label": "Cancel"},
    ]


def _doc():
    try:
        now = _now()
    except Exception:                   # (while Blender enables the add-on, bpy.data is off limits)
        now = ""
    return ("Rebuild the whole mesh as clean quads (Blender's QuadriFlow). Size is a percentage of the mesh you have, counted in quads "
            "(a triangle counts half): 60%% gives about 60%% as many quads%s. Aim for similarity overrides the size and adds faces "
            "until the new surface is that close. The detail map puts more faces where it's high. Points go back onto the original "
            "surface; weights and the UV map are carried over. Preview, then Apply or Cancel. Needs no shape keys." % (
                (" (%s)" % now) if now else ""))


def _register_card():
    core.register_tool("retopo", "Retopologize", _run, _card(), _doc())


_register_card()
core.TOOLS_RELOAD_HOOKS.append(_register_card)


def _refresh_doc():
    """keep the card's text showing the loaded mesh's current size"""
    t = core.TOOLS.get("retopo")
    if t is not None:
        try:
            d = _doc()
        except Exception:
            return
        if t["doc"] != d:
            t["doc"] = d


core.TICKERS.append(_refresh_doc)
core.LONG_LABELS["retopo_preview"] = "Retopologize"
EXTRA_STATE["retopo"] = lambda: {k: S[k] for k in ("faces0", "faces", "sim")} if preview_alive() else {}   # an undone preview is not shown
OPS.update({"retopo_preview": retopo_steps, "retopo_apply": op_apply, "retopo_cancel": op_cancel})


def _on_unload():
    if S:
        try:
            op_cancel()
        except Exception:
            S.clear()


core.UNLOAD_HOOKS.append(_on_unload)
