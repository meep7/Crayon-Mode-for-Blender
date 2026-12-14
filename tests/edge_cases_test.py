"""Edge cases for the newer tools (pip install bpy==5.3.1 numpy): a moved / rotated / scaled object, a mesh with no rig or groups,
an open mesh, and letting go of the mesh while a long job runs.
Run from the repo:  python tests/edge_cases_test.py      Ends with "FAILS 0" when every check holds."""
import os, shutil, sys, tempfile, traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDONS = tempfile.mkdtemp()
shutil.copytree(REPO, os.path.join(ADDONS, "crayon_mode"), ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", "tests"))
sys.path.insert(0, ADDONS)
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

with open(os.path.join(REPO, "extras", "deosin_build_blender.py")) as f:
    exec(compile(f.read(), "deosin_build", "exec"), {"__name__": "__main__"})
import crayon_mode  # noqa: E402
crayon_mode.register()
from crayon_mode import core, detailmap as dm, symrepair, shapereduce as sr, tidy, uvpreview, retopo  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def attempt(label, fn):
    try:
        return True, fn()
    except Exception as ex:
        print("     %s raised: %s" % (label, ex))
        traceback.print_exc(limit=3)
        return False, str(ex)


# ---------------------------------------------------------------- 1. a moved, rotated and scaled Deosin
ob = bpy.data.objects["Deosin_Body"]
rig = bpy.data.objects["Deosin_Rig"]
rig.location = (3.0, -2.0, 0.5)
rig.rotation_euler = (0.0, 0.0, 0.7)
rig.scale = (1.5, 1.5, 1.5)
bpy.context.view_layer.update()
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
r = symrepair.check(ob)
check(r["pct"] > 99, "moved/rotated/scaled: symmetry still found in the object's own space (%.1f%% paired)" % r["pct"])
v = ob.data.vertices[500]
world = ob.matrix_world @ v.co
ok, msg = attempt("dm_add", lambda: dm.op_add({"co": list(world), "detail": 0.9, "radius": 0.05, "mirror": False}))
s = dm.settings(ob)
pt = s["points"][-1] if s["points"] else None
check(ok and pt is not None and (Vector(pt["co"]) - v.co).length < 1e-4, "moved/rotated/scaled: a point clicked in world space lands on the right spot of the mesh")
ok, msg = attempt("shape reduce", lambda: sr.op_analyse({"region": "chest", "use_detail": True}))
check(ok, "moved/rotated/scaled: Shape Reduce analyses")
if ok:
    sr.op_pick({"similarity": 0.98})
    sr.op_cancel({})
ok, msg = attempt("retopo", lambda: retopo.op_retopo({"faces": 5000, "use_detail": True}))
check(ok and retopo.S.get("sim", 0) > 0.95, "moved/rotated/scaled: Retopologize works (%s)" % (("%.2f%% similar" % (100 * retopo.S["sim"])) if ok else msg[:80]))
if ok:
    check(all(abs(x - 1) < 1e-9 for b in rig.pose.bones for x in b.scale), "moved/rotated/scaled: the rig's pose is left as it was")
    retopo.op_cancel({})
core.unload()

# ---------------------------------------------------------------- 2. a mesh with no rig and no groups (Suzanne, subdivided)
bpy.ops.mesh.primitive_monkey_add()
mk = bpy.context.active_object
mk.name = "Suzanne"
m = mk.modifiers.new("s", "SUBSURF"); m.levels = 1
with bpy.context.temp_override(object=mk):
    bpy.ops.object.modifier_apply(modifier="s")
core.load("Suzanne")
for label, fn in [("detail suggest", lambda: dm.op_suggest({})),
                  ("detail add", lambda: dm.op_add({"co": list(mk.matrix_world @ mk.data.vertices[10].co)})),
                  ("symmetry check", lambda: symrepair.op_check({})),
                  ("tidy check", lambda: tidy.op_check({})),
                  ("tidy relax", lambda: tidy.op_relax({"iterations": 3})),
                  ("uv unwrap preview", lambda: uvpreview.op_preview({"source": "unwrap"})),
                  ("shape reduce", lambda: (sr.op_analyse({"region": "Whole mesh" if False else "Selected faces"}) if any(p.select for p in mk.data.polygons) else "no selection")),
                  ]:
    ok, msg = attempt(label, fn)
    check(ok, "no rig / no groups: %s works (%s)" % (label, str(msg)[:90]))
tidy.op_undo({}) if tidy.S else None
# Suzanne is not closed (eyes are separate pieces with holes): Retopologize should fail cleanly or work, never crash
ok, msg = attempt("retopo", lambda: retopo.op_retopo({"faces": 2000, "use_detail": True}))
check(ok or "QuadriFlow" in str(msg), "no rig / open mesh: Retopologize works or explains (%s)" % str(msg)[:100])
if retopo.S:
    retopo.op_cancel({})
check(len([o for o in bpy.data.objects if o.name.startswith("crayon_")]) == 0, "no temporary objects are left behind")
core.unload()

# ---------------------------------------------------------------- 3. an open grid: Retopologize explains, nothing left behind
bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20)
g = bpy.context.active_object
core.load(g.name)
n_me = len(bpy.data.meshes)
ok, msg = attempt("retopo open grid", lambda: retopo.op_retopo({"faces": 300}))
check(ok or "QuadriFlow" in str(msg), "open grid: Retopologize works or explains (%s)" % str(msg)[:100])
if retopo.S:
    retopo.op_cancel({})
check(len(bpy.data.meshes) == n_me and not [o for o in bpy.data.objects if o.name.startswith("crayon_")], "open grid: no meshes or objects left behind (%d meshes, was %d)" % (len(bpy.data.meshes), n_me))
core.unload()

# ---------------------------------------------------------------- 4. letting go of the mesh (opening a file) while a long job runs
core.start(open_browser=False)
link = core.current()
core.load("Deosin_Body")
for p in ob.data.polygons:
    p.select = True
import threading  # noqa: E402
res = {}


def run():
    try:
        res["r"] = link.call(core.OPS["run_tool"], {"id": "shape_reduce", "values": {"region": "Selected faces", "analyse": True}}, name="run_tool")
    except Exception as ex:
        res["e"] = str(ex)


th = threading.Thread(target=run, daemon=True)
th.start()
import time  # noqa: E402
t0 = time.time()
while time.time() - t0 < 2.0:
    link.pump(); time.sleep(0.02)
check(core.PROGRESS["on"], "a long job is running")
core.unload()                                                   # what opening a file does
t0 = time.time()
while th.is_alive() and time.time() - t0 < 60:
    link.pump(); time.sleep(0.02)
print("     result:", res)
check(not th.is_alive() and not core.PROGRESS["on"], "after letting go of the mesh the job ends (no stuck progress bar)")
check(not sr.S, "and leaves nothing half-done behind")
core.stop()
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
