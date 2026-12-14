"""Retopologize (step 5 of claude/crayon_topology_plan.md, version 1): rebuild the whole mesh as clean quads.

Engine: Blender's QuadriFlow remesher, run on a temporary copy. Crayon adds:
  symmetric      left and right come out as exact mirrors (QuadriFlow follows the mesh's mirror setting on the symmetry axis)
  keep shape     every new point is put back onto the original surface
  keep skin      bone weights (and every other vertex group) are carried over from the nearest point of the original surface
                 (interpolated across its triangle), then normalized and limited to 4 bones
  score          similarity both ways, as for Shape Reduce: how far the original surface is from the new one, and back
Preview swaps the new mesh in; Apply keeps it, Cancel puts the original back exactly.
Limits of version 1 (found while building it, on the Deosin):
  - whole mesh only: QuadriFlow does not keep an open part's border, and refuses half a mesh
  - QuadriFlow spreads faces evenly and takes no density map, so small details (fingers, ears) need a higher face count
    (about 2.7% of the height lost at ~6,000 faces, 1.2% at ~18,000); the detail map does not steer it
  - no edge loops at the joints: QuadriFlow's edges spiral around the limbs (no closed loops at elbows or knees) and guide edges
    (marked sharp) either did nothing useful or made it refuse the mesh; joint loops need a remesher steered by the bones
  - UV maps are not carried over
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
    return 1.0 - float(d.max()) / diag, float(np.max(d_old)) / diag, float(np.mean(d)) / diag


def retopo_steps(p):
    ob = need_body()
    if ob.data.shape_keys is not None:
        raise RuntimeError("this mesh has shape keys (sliders, fat / muscle): apply or remove them first (Body shape > Apply to mesh), "
                           "retopologize, then rebuild the sliders")
    if ob.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    if S:
        op_cancel()
    target = int(p.get("faces", 8000))
    symmetric = bool(p.get("symmetric", True))
    yield 0.02, "copying the mesh..."
    me0 = ob.data
    P0 = _coords(me0)
    me0.calc_loop_triangles()
    T0 = np.array([t.vertices[:] for t in me0.loop_triangles], dtype=np.int64)
    diag = float(np.linalg.norm(P0.max(axis=0) - P0.min(axis=0))) or 1.0
    W = core.weight_table(ob).copy() if len(ob.vertex_groups) else np.zeros((len(P0), 0))
    group_names = [g.name for g in ob.vertex_groups]
    active_group = ob.vertex_groups.active_index
    tmp_me = me0.copy()
    for layer in list(tmp_me.uv_layers):
        tmp_me.uv_layers.remove(layer)
    tmp = bpy.data.objects.new("crayon_retopo_tmp", tmp_me)
    bpy.context.scene.collection.objects.link(tmp)
    note = []
    try:
        if symmetric:
            from . import symmetry
            ax = symmetry.pick_axis(P0)
            setattr(tmp_me, "use_mirror_" + "xyz"[ax], True)
            note.append("symmetric across %s" % "XYZ"[ax])
        yield 0.08, "QuadriFlow is building the quads (this part can't show progress; about %d s)..." % max(2, int(target / 1000))
        prev_active = bpy.context.view_layer.objects.active
        sel = [o for o in bpy.context.view_layer.objects if o.select_get()]
        for o in sel:
            o.select_set(False)
        tmp.select_set(True)
        bpy.context.view_layer.objects.active = tmp
        t0 = time.time()
        base_me = tmp_me.copy()                                 # (for a second try)
        ask = target
        for attempt in range(2):
            r = bpy.ops.object.quadriflow_remesh(target_faces=int(ask), use_mesh_symmetry=symmetric, use_preserve_sharp=False,
                                                 use_preserve_boundary=True, seed=int(p.get("seed", 0)))
            got = len(tmp.data.polygons)
            if "FINISHED" not in r or got == 0 or abs(got - target) <= 0.2 * target or attempt == 1:
                break
            ask = ask * target / got                            # QuadriFlow lands near, not on, its target: aim again
            yield 0.3, "QuadriFlow made %s faces; trying again aiming for %s..." % (format(got, ","), format(target, ","))
            used = tmp.data
            tmp.data = base_me.copy()
            bpy.data.meshes.remove(used)
        bpy.data.meshes.remove(base_me)
        t_qf = time.time() - t0
        tmp.select_set(False)
        for o in sel:
            o.select_set(True)
        bpy.context.view_layer.objects.active = prev_active
        if "FINISHED" not in r or len(tmp.data.polygons) == 0:
            raise RuntimeError("QuadriFlow could not remesh this mesh (it needs a closed, manifold mesh: Tidy > Check, or Blender's "
                               "Mesh > Clean Up, can help)")
        new_me = tmp.data
        yield 0.6, "putting the new points onto the original surface..."
        bvh0 = BVHTree.FromPolygons(P0.tolist(), [tuple(t) for t in T0])
        P1 = _coords(new_me)
        for i in range(len(P1)):
            hit = bvh0.find_nearest(P1[i])
            if hit[0] is not None:
                P1[i] = hit[0]
        if symmetric:
            P1[np.abs(P1[:, ax]) < 1e-5 * diag, ax] = 0.0
        new_me.vertices.foreach_set("co", P1.ravel())
        new_me.update()
        new_me.calc_loop_triangles()
        T1 = np.array([t.vertices[:] for t in new_me.loop_triangles], dtype=np.int64)
        yield 0.75, "measuring similarity..."
        sim, worst_old, avg = _similarity(P0, T0, P1, T1, diag)
        yield 0.85, "carrying the weights over..."
        orig = ob.data
        new_me.name = orig.name + "_retopo"
        for mat in orig.materials:
            if mat is not None and mat.name not in [m.name for m in new_me.materials if m]:
                new_me.materials.append(mat)
        ob.data = new_me                                        # swap in (vertex groups belong to the object; their weights are refilled)
        if W.shape[1]:
            _transfer_groups(group_names, P0, T0, W, new_me, ob)
            ob.vertex_groups.active_index = max(0, active_group)
            try:
                from . import weights
                weights.op_normalize({})
                weights.op_limit({"max": 4})
            except Exception as ex:
                note.append("weights not normalized (%s)" % ex)
    finally:
        bpy.data.objects.remove(tmp)
    orig.use_fake_user = True                                  # kept for Cancel
    quads = sum(1 for poly in new_me.polygons if len(poly.vertices) == 4)
    S.update(ob=ob.name, orig=orig.name, new=new_me.name, faces0=len(orig.polygons), faces=len(new_me.polygons), sim=sim, worst_old=worst_old)
    core.CACHE.forget()
    core.weights_changed()
    msg = ("preview: %s faces (%s quads) in place of %s, in %.1f s; %.2f%% similar (the original surface is at most %.2f%% of the height "
           "from the new one, average %.3f%%); %s. Apply keeps it, Cancel puts the original back. UV maps are not carried over." % (
               format(len(new_me.polygons), ","), format(quads, ","), format(len(orig.polygons), ","), t_qf, sim * 100, worst_old * 100,
               avg * 100, ", ".join(note) or "plain"))
    core.log("Retopologize: " + msg, "ok")
    return msg


def op_retopo(p):
    return core.run_sync(retopo_steps(p))


def op_apply(_p=None):
    if not S:
        raise RuntimeError("nothing to apply: press Preview first")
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
        {"name": "faces", "type": "int", "label": "Faces (about)", "min": 500, "max": 60000, "default": 8000},
        {"name": "symmetric", "type": "bool", "label": "Keep left and right matched", "default": True},
        {"name": "preview", "type": "button", "label": "Preview"},
        {"name": "apply", "type": "button", "label": "Apply"},
        {"name": "cancel", "type": "button", "label": "Cancel"},
    ]


def _register_card():
    core.register_tool("retopo", "Retopologize", _run, _card(),
                       "Rebuild the whole mesh as clean quads (Blender's QuadriFlow) at about the face count you choose; points go back "
                       "onto the original surface, weights are carried over. Small details need more faces. Preview, then Apply or Cancel. "
                       "Needs no shape keys; UV maps are not kept.")


_register_card()
core.TOOLS_RELOAD_HOOKS.append(_register_card)
core.LONG_LABELS["retopo_preview"] = "Retopologize"
EXTRA_STATE["retopo"] = lambda: {k: S[k] for k in ("faces0", "faces", "sim")} if S else {}
OPS.update({"retopo_preview": retopo_steps, "retopo_apply": op_apply, "retopo_cancel": op_cancel})
