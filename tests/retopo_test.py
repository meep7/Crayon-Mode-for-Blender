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
from crayon_mode import core, retopo, symrepair  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def coords(ob):
    a = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
symrepair.op_snap({"mode": "average"})
P0 = coords(ob).copy()
F0 = [tuple(p.vertices) for p in ob.data.polygons]
ob.data.calc_loop_triangles()
B0 = BVHTree.FromPolygons(P0.tolist(), [tuple(t.vertices) for t in ob.data.loop_triangles])
diag = float(np.linalg.norm(P0.max(0) - P0.min(0)))
rig = core.rig()
bones = {b.name for b in rig.data.bones}


results = {}
for loops in (False,):
    t0 = time.time()
    msg = retopo.op_retopo({"faces": 8000, "symmetric": True})
    dt = time.time() - t0
    print("(%.1f s): %s" % (dt, msg[:260]))
    me = ob.data
    n = len(me.polygons)
    quads = sum(1 for p in me.polygons if len(p.vertices) == 4)
    P1 = coords(ob)
    off = max(B0.find_nearest(p)[3] for p in P1) / diag
    r = symrepair.check(ob)
    nm = {g.index: g.name for g in ob.vertex_groups}
    sums = np.array([sum(g.weight for g in v.groups if nm[g.group] in bones) for v in me.vertices])
    nb = np.array([sum(1 for g in v.groups if nm[g.group] in bones and g.weight > 0) for v in me.vertices])
    tag = "8,000 faces"
    check(5000 <= n <= 11000, "%s: about 8,000 faces (%d)" % (tag, n))
    check(quads / n > 0.97, "%s: all quads (%.1f%%)" % (tag, 100 * quads / n))
    check(off < 1e-5, "%s: every new point is on the original surface (worst %.5f%%)" % (tag, off * 100))
    check(r["pct"] > 99.0, "%s: left and right match (%.1f%% of points paired)" % (tag, r["pct"]))
    check(((sums > 0) & (np.abs(sums - 1) > 1e-3)).sum() == 0 and (sums > 0).mean() > 0.95, "%s: bone weights carried over, adding to 1 (%.1f%% of points skinned)" % (tag, 100 * (sums > 0).mean()))
    check(nb.max() <= 4, "%s: at most 4 bones per point (%d)" % (tag, nb.max()))
    check(retopo.S.get("sim", 0) > 0.9, "%s: similarity reported (%.2f%%)" % (tag, 100 * retopo.S.get("sim", 0)))
    retopo.op_cancel({})
    check(np.array_equal(coords(ob), P0) and [tuple(p.vertices) for p in ob.data.polygons] == F0, "%s: Cancel puts the original back exactly" % tag)
# Apply keeps the new mesh and lets the old one go
n_me = len(bpy.data.meshes)
retopo.op_retopo({"faces": 6000})
retopo.op_apply({})
check(len(bpy.data.meshes) == n_me and len(ob.data.polygons) < len(F0), "Apply keeps the new mesh (%d faces) and removes the old one" % len(ob.data.polygons))
# the new mesh still bends with the rig
pb = next(b for b in rig.pose.bones if "elbow" in b.name.lower())
pb.rotation_mode = "XYZ"; pb.rotation_euler[0] = 1.2
bpy.context.view_layer.update()
ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
Pp = np.array([v.co[:] for v in ev.data.vertices]); Pr = coords(ob)
moved = np.linalg.norm(Pp - Pr, axis=1)
check(np.isfinite(Pp).all() and moved.max() > 0.01 and (moved > 1e-4).mean() < 0.5,
      "the new mesh bends with the rig: bending one elbow moves %.0f%% of the points, up to %.0f mm" % (100 * (moved > 1e-4).mean(), moved.max() * 1000))
pb.rotation_euler[0] = 0.0
ob.shape_key_add(name="Basis")
try:
    retopo.op_retopo({}); check(False, "refuses a mesh with shape keys")
except RuntimeError as ex:
    check("shape keys" in str(ex), "refuses a mesh with shape keys")
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
