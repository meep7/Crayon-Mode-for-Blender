"""Tests Retopologize on the Deosin (pip install bpy==5.3.1 numpy).
Run from the repo:  python tests/retopo_test.py      Ends with "FAILS 0" when every check holds."""
import os, shutil, sys, tempfile, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDONS = tempfile.mkdtemp()
shutil.copytree(REPO, os.path.join(ADDONS, "crayon_mode"), ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", "tests"))
sys.path.insert(0, ADDONS)
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

with open(os.path.join(REPO, "extras", "deosin_build_blender.py")) as f:
    exec(compile(f.read(), "deosin_build", "exec"), {"__name__": "__main__"})
import crayon_mode  # noqa: E402
crayon_mode.register()
from crayon_mode import core, retopo, symrepair, detailmap as dm, uvpreview  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def coords(ob):
    a = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def tris(ob):
    ob.data.calc_loop_triangles()
    return np.array([t.vertices[:] for t in ob.data.loop_triangles], dtype=np.int64)


ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
symrepair.op_snap({"mode": "average"})
P0 = coords(ob).copy()
T0 = tris(ob)
F0 = [tuple(p.vertices) for p in ob.data.polygons]
B0 = BVHTree.FromPolygons(P0.tolist(), [tuple(t) for t in T0])
diag = float(np.linalg.norm(P0.max(0) - P0.min(0)))
rig = core.rig()
bones = {b.name for b in rig.data.bones}
gi = {g.name: g.index for g in ob.vertex_groups}
W = core.weight_table(ob).copy()
hand = np.zeros(len(P0), dtype=bool)
for nme, i in gi.items():
    if nme.lower().startswith(("hand", "finger", "thumb")):
        hand |= W[:, i] > 0.5


def gaps(ob):
    """how far each original point is from the new surface (share of the height)"""
    _s, _w, _a, g = retopo._similarity(P0, T0, coords(ob), tris(ob), diag)
    return g


# 1. plain: clean quads, symmetric, on the surface, weights, UVs, Cancel
t0 = time.time()
msg = retopo.op_retopo({"faces": 8000, "symmetric": True, "use_detail": False})
print("(%.1f s): %s" % (time.time() - t0, msg[:320]))
me = ob.data
n = len(me.polygons)
quads = sum(1 for p in me.polygons if len(p.vertices) == 4)
P1 = coords(ob)
off = max(B0.find_nearest(p)[3] for p in P1) / diag
r = symrepair.check(ob)
nm = {g.index: g.name for g in ob.vertex_groups}
sums = np.array([sum(g.weight for g in v.groups if nm[g.group] in bones) for v in me.vertices])
nb = np.array([sum(1 for g in v.groups if nm[g.group] in bones and g.weight > 0) for v in me.vertices])
check(5000 <= n <= 11000, "about 8,000 faces (%d)" % n)
check(quads / n > 0.97, "all quads (%.1f%%)" % (100 * quads / n))
check(off < 1e-5, "every new point is on the original surface (worst %.5f%%)" % (off * 100))
check(r["pct"] > 99.0, "left and right match (%.1f%% of points paired)" % r["pct"])
check(((sums > 0) & (np.abs(sums - 1) > 1e-3)).sum() == 0 and (sums > 0).mean() > 0.95, "bone weights carried over, adding to 1 (%.1f%% skinned)" % (100 * (sums > 0).mean()))
check(nb.max() <= 4, "at most 4 bones per point (%d)" % nb.max())
uvpreview.op_preview({"source": "current", "color": "island"})
check(me.uv_layers.active is not None and 5 <= uvpreview.UV["islands"] <= 20 and uvpreview.UV["outside"] == 0,
      "the UV map is carried over: %d islands (the original has 9), all inside 0-1" % uvpreview.UV["islands"])
uvpreview.op_off()
retopo.op_cancel({})
check(np.array_equal(coords(ob), P0) and [tuple(p.vertices) for p in ob.data.polygons] == F0, "Cancel puts the original back exactly")

# 2. the detail map: high detail on the hands keeps their shape better, at about the same total
retopo.op_retopo({"faces": 6000, "use_detail": False})
g_plain = gaps(ob)
n_plain = len(ob.data.polygons)
from mathutils.kdtree import KDTree as _KD  # noqa: E402
_kd = _KD(len(P0))
for i, q in enumerate(P0):
    _kd.insert(q, i)
_kd.balance()
share_plain = np.mean([hand[_kd.find(q)[1]] for q in coords(ob)])
retopo.op_cancel({})
s = dm.settings(ob)
hand_idx = np.nonzero(hand)[0]
pts = []
for side in (1, -1):                                            # a point on each hand
    cand = hand_idx[P0[hand_idx, 1] * side > 0]
    c = P0[cand].mean(axis=0)
    v = cand[np.argmin(np.linalg.norm(P0[cand] - c, axis=1))]
    pts.append({"id": len(pts) + 1, "name": "hand", "co": list(P0[v]), "detail": 1.0, "radius": 0.15 * diag, "hardness": 0.5})
s.update(base=0.4, mirror=False, points=pts, next=3)
dm.save(ob, s)
dm.write_group(ob)
msg = retopo.op_retopo({"faces": 6000, "use_detail": True})
k = msg.find("density")
print(msg[k:k + 140])
g_map = gaps(ob)
n_map = len(ob.data.polygons)
print("hands: worst gap %.2f%% without the map, %.2f%% with it; the rest %.2f%% / %.2f%% (faces %d / %d)" % (
    100 * g_plain[hand].max(), 100 * g_map[hand].max(), 100 * g_plain[~hand].max(), 100 * g_map[~hand].max(), n_plain, n_map))
check(k >= 0, "the detail map steers the density")
# What the map promises is more of the faces on the hands. The hands' worst gap usually drops a lot too, but how much depends on
# QuadriFlow's seed and the Blender version (an outside review measured 3 of 4 seeds on 5.3 and 1 of 4 on 4.2), so it is printed,
# not checked.
from mathutils.kdtree import KDTree  # noqa: E402
kd = KDTree(len(P0))
for i, q in enumerate(P0):
    kd.insert(q, i)
kd.balance()
share_map = np.mean([hand[kd.find(q)[1]] for q in coords(ob)])
check(share_map > 1.5 * share_plain, "with high detail on the hands, they get a bigger share of the points (%.1f%% vs %.1f%%)" % (
    100 * share_map, 100 * share_plain))
check(0.7 * n_plain <= n_map <= 1.3 * n_plain, "at about the same total faces (%d vs %d)" % (n_map, n_plain))
check(symrepair.check(ob)["pct"] > 99.0, "still symmetric with the detail map")
check(all(abs(x - 1) < 1e-9 for b in rig.pose.bones for x in b.scale), "the rig's pose is left as it was (no scale left on any bone)")
retopo.op_cancel({})

# 3. aim for a similarity
msg = retopo.op_retopo({"aim": 98.5, "use_detail": True})
k = msg.find("aimed")
print(msg[k:k + 200])
check(retopo.S["sim"] >= 0.985, "aiming for 98.5%% similar gets there (%.2f%%, %d faces)" % (100 * retopo.S["sim"], retopo.S["faces"]))
retopo.op_cancel({})

# 4. Apply keeps the new mesh and lets the old one go; it still bends with the rig
n_me = len(bpy.data.meshes)
retopo.op_retopo({"faces": 6000})
retopo.op_apply({})
check(len(bpy.data.meshes) == n_me and len(ob.data.polygons) < len(F0), "Apply keeps the new mesh (%d faces) and removes the old one" % len(ob.data.polygons))
pb = next(b for b in rig.pose.bones if "elbow" in b.name.lower())
pb.rotation_mode = "XYZ"
pb.rotation_euler[0] = 1.2
bpy.context.view_layer.update()
ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
Pp = np.array([v.co[:] for v in ev.data.vertices])
Pr = coords(ob)
moved = np.linalg.norm(Pp - Pr, axis=1)
check(np.isfinite(Pp).all() and moved.max() > 0.01 and (moved > 1e-4).mean() < 0.5,
      "the new mesh bends with the rig: bending one elbow moves %.0f%% of the points" % (100 * (moved > 1e-4).mean()))
pb.rotation_euler[0] = 0.0
ob.shape_key_add(name="Basis")
try:
    retopo.op_retopo({})
    check(False, "refuses a mesh with shape keys")
except RuntimeError as ex:
    check("shape keys" in str(ex), "refuses a mesh with shape keys")
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
