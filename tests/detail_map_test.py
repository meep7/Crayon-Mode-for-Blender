"""Tests the detail map and Shape Reduce's "Use detail map", with Blender's Python module (pip install bpy==5.3.1 numpy).
Run from the repo:  python tests/detail_map_test.py      Ends with "FAILS 0" when every check holds."""
import os, shutil, sys, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDONS = tempfile.mkdtemp()
shutil.copytree(REPO, os.path.join(ADDONS, "crayon_mode"), ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", "tests"))
sys.path.insert(0, ADDONS)
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

with open(os.path.join(REPO, "extras", "deosin_build_blender.py")) as f:
    exec(compile(f.read(), "deosin_build", "exec"), {"__name__": "__main__"})
import crayon_mode  # noqa: E402
crayon_mode.register()
from crayon_mode import core, detailmap as dm, shapereduce as sr  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def coords(ob):
    a = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


# ---------------------------------------------------------------- a folded strip: near in a straight line, far along the surface
bpy.ops.mesh.primitive_grid_add(x_subdivisions=80, y_subdivisions=6, size=2.0)
g = bpy.context.active_object
g.name = "Strip"
for v in g.data.vertices:                       # fold the right half back over the left, 5 cm above it, joined at x = 0
    if v.co.x > 0:
        v.co.x, v.co.z = -v.co.x, 0.05
core.load("Strip")
s = dm.settings(g)
s.update(base=0.5, mode="overlap", mirror=False, points=[{"id": 1, "name": "a", "co": [-0.5, 0.0, 0.0], "detail": 1.0, "radius": 0.3, "hardness": 0.0}], next=2)
dm.save(g, s)
vals = dm.values(g)
co = coords(g)
below = np.argmin(np.linalg.norm(co - [-0.5, 0, 0], axis=1))
above = np.argmin(np.linalg.norm(co - [-0.5, 0, 0.05], axis=1))
check(vals[below] > 0.99, "a point gives full detail at its centre (%.2f)" % vals[below])
check(abs(vals[above] - 0.5) < 1e-6, "the layer 5 cm above, but 1 m away along the surface, stays at the base level (%.2f)" % vals[above])
mid = np.argmin(np.linalg.norm(co - [-0.35, 0, 0], axis=1))
check(0.5 < vals[mid] < 1.0, "half-way out it fades between base and full (%.2f)" % vals[mid])

# two points: overlapping adds up between them, non-overlapping does not
s["points"] = [{"id": 1, "name": "eye L", "co": [-0.6, 0, 0], "detail": 0.8, "radius": 0.25, "hardness": 0.0},
               {"id": 2, "name": "eye R", "co": [-0.4, 0, 0], "detail": 0.8, "radius": 0.25, "hardness": 0.0}]
between = np.argmin(np.linalg.norm(co - [-0.5, 0, 0], axis=1))
dm.save(g, s)
v_over = dm.values(g)[between]
s["mode"] = "nearest"
dm.save(g, s)
v_near = dm.values(g)[between]
check(v_over > 0.8 + 1e-6, "overlapping: between two 80%% points it is more than 80%% (%.2f)" % v_over)
check(v_near <= 0.8 + 1e-9, "non-overlapping: between them it is at most one point's value (%.2f)" % v_near)
check(v_over > v_near, "overlapping gives more between the points than non-overlapping")
vg = dm.write_group(g)
back = dm.read(g)
check(np.abs(back - dm.values(g)).max() <= 0.005 + 1e-9, "the crayon_detail group holds the map (within 0.5%)")
f = dm.factor([0.0, 0.5, 1.0])
check(np.allclose(f, [4.0, 1.0, 0.25]), "allowed movement: 4x at 0, 1x at 0.5, 0.25x at 1")
core.unload()

# ---------------------------------------------------------------- Shape Reduce with the map on the Deosin's chest
ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
group = "chest"
full0 = (coords(ob).copy(), [tuple(p.vertices) for p in ob.data.polygons])
sr.op_analyse({"region": group, "use_detail": False})
co0, tris0, diag = sr.S["co0"], sr.S["tris0"], sr.S["diag"]
region = sorted({v for t in tris0 for v in t})
P = co0[region]
lo, hi = P.min(axis=0), P.max(axis=0)
centre = (lo + hi) / 2
side = 1 if (hi - lo)[1] > (hi - lo)[0] else 0                 # the chest's left-right axis
hot = centre.copy(); hot[side] = lo[side] + 0.2 * (hi - lo)[side]    # one side of the chest
hot = P[np.argmin(np.linalg.norm(P - hot, axis=1))]                 # on the chest's own surface (the box centre is inside the body)
sr.op_cancel({})
s = dm.settings(ob)
s.update(base=0.3, mode="overlap", mirror=False, points=[{"id": 1, "name": "hot", "co": list(hot), "detail": 1.0, "radius": 0.3 * diag, "hardness": 0.3}], next=2)
dm.save(ob, s)
dm.write_group(ob)
d = dm.read(ob)
m = dm.factor(d)
print("detail in the chest: %d of %d points above 0.9, mean %.2f" % ((d[region] > 0.9).sum(), len(region), d[region].mean()))


def count_near(ob, at, r):
    c = coords(ob)
    return int((np.linalg.norm(c - at, axis=1) < r).sum())


r_hot = 0.2 * diag
sr.op_analyse({"region": group, "use_detail": False})
sr.op_pick({"similarity": 0.98})
plain_hot = count_near(ob, hot, r_hot)
plain_faces = len(ob.data.polygons)
sr.op_cancel({})
sr.op_analyse({"region": group, "use_detail": True, "detail_strength": 1.0})
check(sr.S["detail"], "Shape Reduce sees the map")
print(sr.op_pick({"similarity": 0.98}))
map_hot = count_near(ob, hot, r_hot)
check(map_hot > plain_hot, "with the map, more points are kept in the high-detail area (%d vs %d without)" % (map_hot, plain_hot))
co1 = coords(ob)
ob.data.calc_loop_triangles()
b1 = BVHTree.FromPolygons([tuple(p) for p in co1], [tuple(t.vertices) for t in ob.data.loop_triangles])
worst = max(b1.find_nearest(co0[v])[3] / (diag * m[v]) for v in region)
check(worst <= 0.02 + 1e-4, "every original point stays within 2%% x its allowed movement (worst %.3f%%)" % (worst * 100))
sr.op_cancel({})
core.unload()
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
