"""Tests Tidy (check, relax, quads, undo) on the Deosin (pip install bpy==5.3.1 numpy).
Run from the repo:  python tests/tidy_test.py      Ends with "FAILS 0" when every check holds."""
import os, shutil, sys, tempfile, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDONS = tempfile.mkdtemp()
shutil.copytree(REPO, os.path.join(ADDONS, "crayon_mode"), ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", "tests"))
sys.path.insert(0, ADDONS)
import bpy  # noqa: E402
import bmesh  # noqa: E402
import numpy as np  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

with open(os.path.join(REPO, "extras", "deosin_build_blender.py")) as f:
    exec(compile(f.read(), "deosin_build", "exec"), {"__name__": "__main__"})
import crayon_mode  # noqa: E402
crayon_mode.register()
from crayon_mode import core, tidy, symrepair, detailmap as dm  # noqa: E402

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
# start symmetric (Snap) so "kept matched" can be checked exactly
symrepair.op_snap({"mode": "average"})
co_clean = coords(ob).copy()
ob.data.calc_loop_triangles()
surf0 = BVHTree.FromPolygons(co_clean.tolist(), [tuple(t.vertices) for t in ob.data.loop_triangles])
diag = float(np.linalg.norm(co_clean.max(0) - co_clean.min(0)))
print(tidy.op_check({}))
r0 = tidy.S["report"]
check(r0["quads"] > 0, "Check counts the Deosin's faces (%d quads, %d triangles)" % (r0["quads"], r0["tris"]))

# scramble the spacing: slide points along the surface (then back onto it), the same on both sides
rng = np.random.default_rng(5)
lock = tidy._locked(ob, np.arange(len(ob.data.polygons)))
co = co_clean.copy()
mate, middle, _ = symrepair.pairs(co, 1 if np.ptp(co[:, 1]) < np.ptp(co[:, 0]) else 0, 0.001 * diag)
from crayon_mode import symmetry  # noqa: E402
ax = symmetry.pick_axis(co)
mate, middle, _ = symrepair.pairs(co, ax, 0.001 * diag)
ls = symmetry._left_sign(ob, co, ax)
left = np.nonzero((co[:, ax] * ls > 0) & ~middle & ~lock & (mate >= 0))[0]
noise = rng.normal(0, 0.004, size=(len(left), 3))
for k, i in enumerate(left):
    hit = surf0.find_nearest(co[i] + noise[k])
    co[i] = hit[0]
    j = mate[i]
    m = np.array(co[i]); m[ax] *= -1
    co[j] = m
ob.data.vertices.foreach_set("co", co.ravel()); ob.data.update()
print(tidy.op_check({}))
r1 = tidy.S["report"]
check(r1["spread"] > r0["spread"], "scrambling makes the spacing less even (%.1f%% -> %.1f%%)" % (r0["spread"] * 100, r1["spread"] * 100))
before = coords(ob).copy()
surf1 = tidy.S["surf"]                                  # the surface at Check (the scrambled one): Relax keeps points on it
sym_before = symrepair.check(ob)
t0 = time.time()
msg = tidy.op_relax({"iterations": 10, "strength": 0.5})
t_relax = time.time() - t0
print(msg)
r2 = tidy.S["report"]
after = coords(ob)
check(r2["spread"] < r1["spread"] * 0.9, "Relax evens the spacing (%.1f%% -> %.1f%%) in %.1f s" % (r1["spread"] * 100, r2["spread"] * 100, t_relax))
offs = np.array([surf1.find_nearest(p)[3] for p in after]) / diag
off = offs.max()
# (exact mirrors: a non-flat quad is split along opposite diagonals on the two sides, so the sides' surfaces differ very slightly)
check(off < 0.0005, "every point stays on the surface it had at Check, within 0.05%% (worst %.4f%% of the size)" % (off * 100))
lock = tidy.S["lock"]
moved_locked = np.linalg.norm(after[lock] - before[lock], axis=1).max() if lock.any() else 0.0
check(moved_locked < 1e-9, "borders, creases and seams did not move (%d points, max %.1e)" % (lock.sum(), moved_locked))
r = symrepair.check(ob)
check(r["pct"] >= sym_before["pct"] and len(r["off"]) <= len(sym_before["off"]),
      "left and right stay matched: %.1f%% paired, %d pairs off (before Relax: %.1f%%, %d)" % (r["pct"], len(r["off"]), sym_before["pct"], len(sym_before["off"])))

# the detail map: a high-detail spot moves less
print(tidy.op_undo({}))
check(np.array_equal(coords(ob), before), "Undo tidy puts the mesh back exactly")
spot = int(left[len(left) // 2])
s = dm.settings(ob); s.update(base=0.5, mirror=False, points=[{"id": 1, "name": "hot", "co": list(before[spot]), "detail": 1.0, "radius": 0.15 * diag, "hardness": 0.6}], next=2)
dm.save(ob, s); dm.write_group(ob)
d = dm.read(ob)
tidy.op_relax({"iterations": 10, "strength": 0.5, "symmetric": False})
mv = np.linalg.norm(coords(ob) - before, axis=1)
hot, cold = mv[(d > 0.95)].mean(), mv[(d < 0.55) & (d > 0.45) & ~lock].mean()
check(hot < cold * 0.6, "high-detail points move less (%.3f vs %.3f mm on average)" % (hot * 1000, cold * 1000))
tidy.op_undo({})

# triangles -> quads (on the clean Deosin: the scrambled one has irregular triangles that rightly don't join)
ob.data.vertices.foreach_set("co", co_clean.ravel()); ob.data.update()
bm = bmesh.new(); bm.from_mesh(ob.data); bm.faces.ensure_lookup_table()
bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY")
bm.to_mesh(ob.data); bm.free(); ob.data.update()
print(tidy.op_check({}))
rt = tidy.S["report"]
check(rt["quads"] == 0 and rt["tris"] > 0, "a triangulated Deosin: %d triangles, 0 quads" % rt["tris"])
print(tidy.op_quads({"angle": 40}))
rq = tidy.S["report"]
check(rq["tris"] < rt["tris"] * 0.15, "Join turns most triangles back into quads (%d -> %d triangles, %d quads)" % (rt["tris"], rq["tris"], rq["quads"]))
tidy.op_undo({})

ob.shape_key_add(name="Basis")
try:
    tidy.op_check({}); check(False, "refuses a mesh with shape keys")
except RuntimeError as ex:
    check("shape keys" in str(ex), "refuses a mesh with shape keys")
ob.shape_key_clear()
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
