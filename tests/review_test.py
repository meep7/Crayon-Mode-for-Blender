"""Regression checks for the Dec 16 review of 3.11-3.16 (pip install bpy==5.3.1 numpy). Each check is one finding.
Run from the repo:  python tests/review_test.py      Ends with "FAILS 0"."""
import os, shutil, sys, tempfile, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDONS = tempfile.mkdtemp()
shutil.copytree(REPO, os.path.join(ADDONS, "crayon_mode"), ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", "tests"))
sys.path.insert(0, ADDONS)
import bpy  # noqa: E402
import numpy as np  # noqa: E402

with open(os.path.join(REPO, "extras", "deosin_build_blender.py")) as f:
    exec(compile(f.read(), "deosin_build", "exec"), {"__name__": "__main__"})
import crayon_mode  # noqa: E402
crayon_mode.register()
from crayon_mode import core, retopo, tidy, hurtbox, uvpreview, posing  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def undo():
    with bpy.context.temp_override(**core.ui_ctx()):
        bpy.ops.ed.undo()


def push(msg):
    with bpy.context.temp_override(**core.ui_ctx()):
        bpy.ops.ed.undo_push(message=msg)


ob = bpy.data.objects["Deosin_Body"]
core.load(ob.name)
core.CACHE.update()
r = core.rig()

# 1. a deleted target is never replaced by a new object (Blender reuses memory addresses)
tmp = bpy.data.objects.new("Tmp_T", bpy.data.meshes.new("Tmp_T"))
bpy.context.scene.collection.objects.link(tmp)
core.load("Tmp_T")
bpy.data.objects.remove(tmp)
news = []
for i in range(20):
    o = bpy.data.objects.new("Other_%d" % i, bpy.data.meshes.new("Other_%d" % i))
    bpy.context.scene.collection.objects.link(o)
    news.append(o)
check(core.body() is None, "#1 after the target is deleted, none of 20 new objects is adopted as the target")
for o in news:
    bpy.data.objects.remove(o)
core.load(ob.name)

# 6. a shape-key slider move doesn't re-read the weights
kb = ob.shape_key_add(name="Basis") if ob.data.shape_keys is None else None
k2 = ob.shape_key_add(name="crayon_test_key")
bpy.context.view_layer.update()
core.weight_table(ob)
reads = 0
for v in (0.2, 0.5, 0.8):
    k2.value = v
    bpy.context.view_layer.update()
    core.on_depsgraph(bpy.context.scene)
    reads += int(core._WT["dirty"])
    core.weight_table(ob)
check(reads == 0, "#6 three shape-key value changes caused %d weight re-reads (want 0)" % reads)
g = ob.vertex_groups[0]
g.add([0], 0.37, "REPLACE")
ob.data.update()
bpy.context.view_layer.update()
core.on_depsgraph(bpy.context.scene)
check(core._WT["dirty"], "#6 a real weight edit still marks the weights for re-reading")
ob.shape_key_clear()
core.CACHE.forget()
core.weights_changed()

# 12. an idle pump wakes within 0.25 s
check(core.IDLE_WAKE <= 0.25, "#12 an idle Crayon picks up a queued command within %.2f s" % core.IDLE_WAKE)

# 7. hurtbox on a rig whose bones don't match: no silent crawl height
names = {b.name: b.name for b in r.data.bones}
for b in r.data.bones:
    b.name = "zz_" + b.name
m = hurtbox.measure(ob)
check("crawl_height" not in m["sim"] and m["warning"], "#7 unmatched bones: crawl_height left out, with a warning (%s)" % m["warning"][:60])
for b in r.data.bones:
    b.name = b.name[3:]
m = hurtbox.measure(ob)
check("crawl_height" in m["sim"] and m["sim"]["crawl_height"] < m["sim"]["height"], "#7 matched bones: crawl_height measured as before")

# 5. Retopologize's warp clears axis-angle rotations too
pb = r.pose.bones[next(n for n in posing.to_bones({"elbowL": (0, 0, 0)}, r))]
pb.rotation_mode = "AXIS_ANGLE"
pb.rotation_axis_angle = (1.2, 1, 0, 0)
bpy.context.view_layer.update()
W = core.weight_table(ob).copy()
gn = [x.name for x in ob.vertex_groups]
P0 = retopo._coords(ob.data)
Pw = retopo._warp(ob, W, gn, {pb.name: 1.0001})
check(np.abs(Pw - P0).max() < 1e-3, "#5 a bone posed in axis-angle doesn't bend the warp (moved %.4f m)" % np.abs(Pw - P0).max())
check(abs(pb.rotation_axis_angle[0] - 1.2) < 1e-6, "#5 and its axis-angle pose is put back")
pb.rotation_axis_angle = (0, 0, 1, 0)
pb.rotation_mode = "QUATERNION"
bpy.context.view_layer.update()

# 8. a cancelled Retopologize leaves no meshes behind
before = set(bpy.data.meshes.keys())
gen = retopo.retopo_steps({"faces": 3000, "use_detail": False, "aim": 99.0})
next(gen); next(gen); next(gen)
gen.close()
left = set(bpy.data.meshes.keys()) - before
check(not left, "#8 cancelling mid-run leaves no meshes (%s)" % sorted(left))

# 2. Apply after Ctrl+Z on a preview says it was undone
push("before retopo")
retopo.op_retopo({"faces": 4000, "use_detail": False})
push("retopo preview")
undo()
ob = bpy.data.objects["Deosin_Body"]
core.load(ob.name)
try:
    retopo.op_apply({})
    check(False, "#2 Apply after Ctrl+Z is refused")
except RuntimeError as ex:
    check("undone" in str(ex), "#2 Apply after Ctrl+Z says the preview was undone")
check(not retopo.S, "#2 and the stale preview is forgotten")

# 3. Undo tidy after Ctrl+Z explains instead of a TypeError
push("before tidy")
tidy.op_check({"region": "Whole mesh"})
push("tidy check")
tidy.op_relax({"region": "Whole mesh", "iterations": 1, "strength": 0.3})
push("tidy relax")
undo(); undo()
ob = bpy.data.objects["Deosin_Body"]
core.load(ob.name)
try:
    tidy.op_undo({})
    check(True, "#3 Undo tidy after Ctrl+Z worked (saved copy survived)")
except RuntimeError as ex:
    check("Ctrl+Z" in str(ex), "#3 Undo tidy after Ctrl+Z explains the saved copy is gone")
except Exception as ex:
    check(False, "#3 Undo tidy after Ctrl+Z raised %s: %s" % (type(ex).__name__, ex))

# 9. Relax gives Blender the screen back in slices
n_yields = sum(1 for _ in tidy.relax_steps({"region": "Whole mesh", "iterations": 2, "strength": 0.3})) if tidy.S else 0
if not tidy.S:
    tidy.op_check({"region": "Whole mesh"})
    n_yields = sum(1 for _ in tidy.relax_steps({"region": "Whole mesh", "iterations": 2, "strength": 0.3}))
check(n_yields > 1 + 2, "#9 Relax yields within each pass, every %d points (%d slices for 2 passes)" % (tidy.CHUNK, n_yields))

# 10. the UV preview notices a UV edit
uvpreview.op_preview({"source": "current"})
check(not uvpreview._state()["stale"], "#10 a fresh UV preview is current")
lay = ob.data.uv_layers.active
a = np.empty(len(ob.data.loops) * 2, dtype=np.float32)
lay.data.foreach_get("uv", a)
a[:20] += 0.05
lay.data.foreach_set("uv", a)
ob.data.update()
core.EVENTS["n"] += 1
check(uvpreview._state()["stale"], "#10 after moving some UVs it is marked out of date")

# 16. the server reads bytes published in one piece
b = uvpreview.uv_bytes()
head = np.frombuffer(b[:16], dtype=np.uint32)
check(head[0] == uvpreview.UV["ver"] and len(b) > 16, "#16 the UV bytes are the published ones for this version")
uvpreview.op_off()
check(uvpreview.uv_bytes() == uvpreview.EMPTY, "#16 turning the preview off publishes the empty answer")

# 11. no direct mode_set calls outside core.set_mode
import subprocess  # noqa: E402
out = subprocess.run(["git", "grep", "-n", "mode_set(", "--", "*.py", ":!tests", ":!extras"], cwd=REPO, capture_output=True, text=True).stdout
direct = [ln for ln in out.splitlines() if "def set_mode" not in ln and "bpy.ops.object.mode_set(mode=mode)" not in ln]
check(not direct, "#11 every mode switch goes through core.set_mode (%s)" % direct[:2])

print("FAILS %d" % len(fails))
