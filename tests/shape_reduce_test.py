"""Tests Shape Reduce on the Deosin and on an open grid, with Blender's Python module (pip install bpy==5.3.1 numpy).
Run from the repo:  python tests/shape_reduce_test.py      Ends with "FAILS 0" when every check holds."""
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
from crayon_mode import shapereduce as sr, core  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def coords(ob):
    me = ob.data
    a = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def snapshot(ob):
    me = ob.data
    return coords(ob).copy(), [tuple(p.vertices) for p in me.polygons]


def worst_dev(co0, tris0, ob, verts0, full0):
    """independent measure: the original part's points to the mesh as it is now, and every point of the mesh now back to the
    original whole mesh (points outside the part are unchanged, so they add 0)"""
    me = ob.data
    co1 = coords(ob)
    me.calc_loop_triangles()
    t1 = [tuple(t.vertices) for t in me.loop_triangles]
    b1 = BVHTree.FromPolygons([tuple(p) for p in co1], t1)
    b0 = BVHTree.FromPolygons([tuple(p) for p in full0[0]], full0[1])
    d = [b1.find_nearest(co0[v])[3] for v in verts0]
    d += [b0.find_nearest(p)[3] for p in co1]
    return max(d)


def select_group_faces(ob, name):
    me = ob.data
    gi = ob.vertex_groups[name].index
    inside = {v.index for v in me.vertices for g in v.groups if g.group == gi and g.weight >= 0.5}
    for p in me.polygons:
        p.select = all(i in inside for i in p.vertices)


# ---------------------------------------------------------------- the Deosin: a body part
ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
core.state  # noqa
before = snapshot(ob)
group = max(("chest", "spine", "head", "shoulderL", "hipL"), key=lambda g: g in ob.vertex_groups)
t0 = time.time()
msg = sr.op_analyse({"region": group})
t_part = time.time() - t0
print("analyse %s: %.1fs. %s" % (group, t_part, msg))
co0, tris0, diag = sr.S["co0"], sr.S["tris0"], sr.S["diag"]
verts0 = sorted({v for t in tris0 for v in t})
curve = sr.S["curve"]
check(curve[-1][1] < curve[0][1] * 0.5, "the curve goes down to under half the faces (%d -> %d)" % (curve[0][1], curve[-1][1]))
locked_pos = None
bm = bmesh.new(); bm.from_mesh(ob.data)
region = set(sr.S["faces"].tolist())
bm.faces.ensure_lookup_table()
shared = {v.index for f in bm.faces if f.index in region for v in f.verts if any(g.index not in region for g in v.link_faces)}
locked_pos = co0[sorted(shared)]
bm.free()
for target in (0.99, 0.95, 0.90):
    m = sr.op_pick({"similarity": target})
    nf = len(ob.data.polygons)
    dev = worst_dev(co0, tris0, ob, verts0, before) / diag
    check(dev <= (1 - target) + 1e-4, "%d%%: worst deviation %.3f%% of the part's size is within %.1f%% (%s)" % (target * 100, dev * 100, (1 - target) * 100, m[:60]))
    c1 = coords(ob)
    b = BVHTree.FromPolygons([tuple(p) for p in c1], [tuple(p.vertices) for p in ob.data.polygons])
    moved = max(b.find_nearest(p)[3] for p in locked_pos) if len(locked_pos) else 0.0
    check(moved < 1e-6, "%d%%: the %d points on the shared border did not move (max %.2e)" % (target * 100, len(locked_pos), moved))
check(len(ob.data.polygons) < len(before[1]), "fewer faces at 90%%: %d -> %d" % (len(before[1]), len(ob.data.polygons)))
sr.op_cancel({})
after = snapshot(ob)
check(np.array_equal(before[0], after[0]) and before[1] == after[1], "Cancel puts the mesh back exactly")

sr.op_analyse({"region": group})
sr.op_pick({"similarity": 0.95})
print(sr.op_apply({}))
W = {}
for v in ob.data.vertices:
    s = sum(g.weight for g in v.groups if ob.vertex_groups[g.group].name in [b.name for b in bpy.data.objects["Deosin_Rig"].data.bones])
    W[v.index] = s
bad = [i for i, s in W.items() if s > 0 and abs(s - 1) > 1e-3]
check(not bad, "after Apply every skinned point's bone weights add up to 1 (%d off)" % len(bad))
check(not sr.S, "Apply clears the analysis")

# whole body, selected faces
for p in ob.data.polygons:
    p.select = True
t0 = time.time()
sr.op_analyse({"region": "Selected faces"})
t_all = time.time() - t0
print("whole body: %d faces, analysed in %.1fs; best trade at %s" % (sr.S["curve"][0][1], t_all, sr.S["curve"][sr.S["bend"]][:3] if sr.S.get("bend") is not None else None))
print(sr.op_pick({"bend": True}))
sr.op_cancel({})

# refuses on shape keys
ob.shape_key_add(name="Basis", from_mix=False)
try:
    sr.op_analyse({"region": group}); check(False, "refuses a mesh with shape keys")
except RuntimeError as ex:
    check("shape keys" in str(ex), "refuses a mesh with shape keys")
ob.shape_key_clear()

# ---------------------------------------------------------------- an open grid with a bump: the open border may move within the margin
bpy.ops.mesh.primitive_grid_add(x_subdivisions=40, y_subdivisions=40, size=2.0)
g = bpy.context.active_object
for v in g.data.vertices:
    x, y = v.co.x, v.co.y
    v.co.z = 0.3 * np.exp(-(x * x + y * y) * 4)
for p in g.data.polygons:
    p.select = True
core.body = lambda: g  # noqa  (point Crayon at the grid)
sr.need_body = lambda: g
co_g = coords(g).copy()
gfull = (co_g, [tuple(p.vertices) for p in g.data.polygons])
border = [i for i, c in enumerate(co_g) if abs(abs(c[0]) - 1) < 1e-6 or abs(abs(c[1]) - 1) < 1e-6]
sr.op_analyse({"region": "Selected faces"})
d0 = sr.S["diag"]
tris_g = sr.S["tris0"]
for target in (0.99, 0.97):
    sr.op_pick({"similarity": target})
    dev = worst_dev(co_g, tris_g, g, list(range(len(co_g))), gfull) / d0
    check(dev <= (1 - target) + 1e-4, "grid %d%%: worst deviation %.3f%% within %.0f%%, %d faces (1600 quads = 3200 triangles before)" % (target * 100, dev * 100, (1 - target) * 100, len(g.data.polygons)))
    check(len(g.data.polygons) < 3200, "grid %d%%: it reduced" % (target * 100))
    b = BVHTree.FromPolygons([tuple(p) for p in coords(g)], [tuple(p.vertices) for p in g.data.polygons])
    out = max(b.find_nearest(co_g[i])[3] for i in border) / d0
    check(out <= (1 - target) + 1e-4, "grid %d%%: the open border stays within the margin (%.3f%%)" % (target * 100, out * 100))
sr.op_cancel({})

print("timing: one part %.1fs, whole Deosin %.1fs" % (t_part, t_all))
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
