"""Weight copy (pip install bpy==5.3.1 numpy). Run from the repo:  python tests/weight_copy_test.py   Ends with "FAILS 0"."""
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
from crayon_mode import core, weightcopy, posing  # noqa: E402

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


def run(target, **values):
    """the card's run, as the page calls it (core.op_run_tool), to the end"""
    v = {"target": target}
    v.update(values)
    return core.run_sync(core.op_run_tool({"id": "weight_copy", "values": v}))


def coords(me):
    P = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", P)
    return P.reshape(-1, 3)


def table(ob, names):
    """the object's weights, one column per name (0 where a group is missing)"""
    W = np.zeros((len(ob.data.vertices), len(names)))
    col = {g.index: names.index(g.name) for g in ob.vertex_groups if g.name in names}
    for v in ob.data.vertices:
        for ge in v.groups:
            if ge.group in col:
                W[v.index, col[ge.group]] = ge.weight
    return W


def posed(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    e = ob.evaluated_get(dg)
    m = e.to_mesh()
    P = coords(m)
    e.to_mesh_clear()
    M = np.array(ob.matrix_world)
    return P @ M[:3, :3].T + M[:3, 3]


ob = bpy.data.objects["Deosin_Body"]
core.load(ob.name)
core.CACHE.update()
r = core.rig()
names = weightcopy.deform_bones(r)
Wsrc = table(ob, names)
P0 = coords(ob.data)
N0 = np.empty(len(P0) * 3)
ob.data.vertices.foreach_get("normal", N0)
N0 = N0.reshape(-1, 3)
height = float(P0[:, 2].max() - P0[:, 2].min())

check("weight_copy" in core.TOOLS and core.TOOLS["weight_copy"]["icon"] == "weights", "the Weight copy card is registered, with the weights icon")


def make_shell(name, push_by=0.01):
    """the body, pushed out along its normals, with no weights, no modifiers and no parent"""
    me = ob.data.copy()
    me.name = name
    s = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(s)
    me.vertices.foreach_set("co", (P0 + push_by * N0).ravel())
    me.update()
    s.vertex_groups.clear()
    return s


# ------------------------------------------------------------------ the target list and refusals
shell = make_shell("Shell")
weightcopy._LAST[0] = 0.0
weightcopy._refresh_targets()
opts = [p for p in core.TOOLS["weight_copy"]["params"] if p["name"] == "target"][0]["options"]
check("Shell" in opts and ob.name not in opts, "Target lists the other meshes and not the body (%s)" % opts)
for bad, why in (({"target": ob.name}, "the body itself"), ({"target": weightcopy.NONE}, "no target")):
    try:
        run(**bad)
        check(False, "refuses %s" % why)
    except RuntimeError as ex:
        check(True, "refuses %s: %s" % (why, ex))
sk = make_shell("Shell_keys")
sk.shape_key_add(name="Basis")
try:
    run("Shell_keys")
    check(False, "refuses a target with shape keys")
except RuntimeError as ex:
    check("shape keys" in str(ex) and len(sk.vertex_groups) == 0, "refuses a target with shape keys: %s" % ex)
bpy.data.objects.remove(sk)

# ------------------------------------------------------------------ the 1 cm shell
t0 = time.time()
msg = run("Shell", apply=True)
secs_shell = time.time() - t0
print("     ", msg)
check(msg.startswith("applied to Shell") and "matched" in msg and "inpainted" in msg and " s" in msg,
      "the message gives matched, inpainted and the time")
n = len(shell.data.vertices)
import re  # noqa: E402
matched = int(re.search(r": ([\d,]+) of ", msg).group(1).replace(",", ""))
pct = 100.0 * matched / n
# where the 1 cm shell is a clean offset of the body (its closest body point is within 2 mm of the point it came from) and
# where it ran into another part of the body (between fingers and toes, in the creases of the face)
bvh = BVHTree.FromPolygons(P0.tolist(), [tuple(p.vertices) for p in ob.data.polygons])
Ps = coords(shell.data)
near = np.array([np.linalg.norm(np.array(bvh.find_nearest(p)[0]) - q) for p, q in zip(Ps.tolist(), P0)])
clean = near < 0.002
# the card's own result, run again as a preview (nothing written): which points matched
run("Shell", preview=True)
m = weightcopy.S["res"]["matched"].copy()
weightcopy.op_cancel()
print("      matched %.1f%% of all %d points; %.1f%% of the shell is a clean 1 cm offset, %.2f%% of those matched" % (
    pct, n, 100 * clean.mean(), 100 * m[clean].mean()))
check(int(m.sum()) == matched, "the preview and Apply agree on what matched")
check(m[clean].mean() >= 0.95, "95%%+ of the shell matches where it is a clean offset of the body (%.2f%%)" % (100 * m[clean].mean()))
check(pct >= 80.0, "80%%+ of the whole shell matches (%.1f%%; the rest is where the 1 cm shell runs into another part of the body)" % pct)

Wt = table(shell, names)
s = Wt.sum(axis=1)
check(np.all(np.isfinite(Wt)) and np.abs(s - 1).max() < 1e-3, "every point's weights add up to 1 (worst %.5f)" % np.abs(s - 1).max())
check(int((Wt > 0).sum(axis=1).max()) <= 4, "at most 4 bones per point (%d)" % int((Wt > 0).sum(axis=1).max()))
check(sorted(g.name for g in shell.vertex_groups) == sorted(names), "one vertex group per deforming bone")
# the body has up to 5 bones per point; the shell is limited to 4, so compare with the body limited the same way
Wlim = weightcopy._limit(Wsrc, 4)
diff = np.abs(Wt - Wlim).max(axis=1)
mc = m & clean
print("      matched points: worst weight difference %.4f, 99th percentile %.4f (clean offset points: worst %.4f)" % (
    diff[m].max(), np.percentile(diff[m], 99), diff[mc].max()))
# the source of a matched point: the body's weights at its closest body point (interpolated across that triangle)
ob.data.calc_loop_triangles()
T = np.array([tuple(lt.vertices) for lt in ob.data.loop_triangles])
bvt = BVHTree.FromPolygons(P0.tolist(), T.tolist())
Wat = np.zeros_like(Wsrc)
for i in np.nonzero(m)[0]:
    q, _nrm, fi, _d = bvt.find_nearest(Ps[i].tolist())
    a, b, c = P0[T[fi]]
    v0, v1, v2 = b - a, c - a, np.array(q) - a
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    wb, wc = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    Wat[i] = (1 - wb - wc) * Wsrc[T[fi][0]] + wb * Wsrc[T[fi][1]] + wc * Wsrc[T[fi][2]]
dsrc = np.abs(Wt - weightcopy._limit(Wat, 4)).max(axis=1)[m]
print("      matched points against their source: worst difference %.4f" % dsrc.max())
check(dsrc.max() <= 0.05, "every matched point's weights are within 0.05 of the source (the body at its closest point; worst %.4f)" % dsrc.max())
check(np.mean(diff[m] <= 0.05) >= 0.99, "and 99%%+ are within 0.05 of the body point they were pushed out from (%.2f%%)" % (100 * np.mean(diff[m] <= 0.05)))
mod = [x for x in shell.modifiers if x.type == "ARMATURE"]
check(len(mod) == 1 and mod[0].object == r, "an Armature modifier pointing at the rig was added")

# posing moves the shell with the body
for preset in ("Punch (right)", "Crouch"):
    posing.op_pose_preset({"name": preset})
    bpy.context.view_layer.update()
    gap = np.linalg.norm(posed(shell) - posed(ob), axis=1)
    print("      %s: gap mean %.4f m, 99th percentile %.4f m" % (preset, gap.mean(), np.percentile(gap, 99)))
    check(gap.mean() < 0.02, "posed (%s), the shell moves with the body: mean gap %.1f cm" % (preset, gap.mean() * 100))
posing.op_pose_reset()
bpy.context.view_layer.update()

# Apply again overwrites (no doubled groups, same result)
run("Shell", apply=True)
check(sorted(g.name for g in shell.vertex_groups) == sorted(names) and np.abs(table(shell, names) - Wt).max() < 1e-4,
      "Apply again overwrites the groups with the same weights")
check(len([x for x in shell.modifiers if x.type == "ARMATURE"]) == 1, "and adds no second Armature modifier")

# ------------------------------------------------------------------ a 20,000-point target, timed
big_src = make_shell("Big_src")
sub = big_src.modifiers.new("s", "SUBSURF")
sub.levels = 1
dec = big_src.modifiers.new("d", "DECIMATE")
dec.ratio = 20000.0 / (4 * len(ob.data.polygons))
dg = bpy.context.evaluated_depsgraph_get()
me_big = bpy.data.meshes.new_from_object(big_src.evaluated_get(dg))
bpy.data.objects.remove(big_src)
big = bpy.data.objects.new("Big", me_big)
bpy.context.scene.collection.objects.link(big)
nb = len(big.data.vertices)
t0 = time.time()
msg = run("Big", apply=True)
secs_big = time.time() - t0
print("     ", msg)
check(abs(nb - 20000) < 1500, "the big target has about 20,000 points (%d)" % nb)
check(secs_big < 10.0, "Weight copy on %d points takes under 10 s (%.1f s)" % (nb, secs_big))
Wb = table(big, names)
check(np.abs(Wb.sum(axis=1) - 1).max() < 1e-3 and int((Wb > 0).sum(axis=1).max()) <= 4, "and its weights add to 1 with at most 4 bones")

# ------------------------------------------------------------------ a loose cape behind the shoulders: all inpainted
back = P0[(P0[:, 2] > 1.2) & (P0[:, 2] < 1.6)]
front_axis = 0 if abs(P0[:, 0]).max() < abs(P0[:, 1]).max() else 1       # the body is wider across (shoulders) than front to back
across = 1 - front_axis
# which way the body faces: the nose is the furthest point forward at nose height
head = P0[(P0[:, 2] > 1.8) & (P0[:, 2] < 1.88)]
facing = 1.0 if head[:, front_axis].max() > -head[:, front_axis].min() else -1.0
behind = (back[:, front_axis] * facing).min() * facing - 0.15 * facing
bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=36, size=1.0)
cape = bpy.context.active_object
cape.name = "Cape"
G = coords(cape.data)
C = np.zeros_like(G)
C[:, across] = G[:, 0] * 0.6
C[:, front_axis] = behind - facing * 0.05 * (G[:, 1] + 0.5)                   # hangs a little away from the back
C[:, 2] = 1.0 + (G[:, 1] + 0.5) * 0.55
cape.data.vertices.foreach_set("co", C.ravel())
cape.data.update()
cape.location = (0, 0, 0)
bpy.context.view_layer.update()
msg = run("Cape", apply=True)
print("     ", msg)
Wc = table(cape, names)
nc = len(cape.data.vertices)
check(msg.split(": ", 1)[1].startswith("0 of"), "the cape is too far to match anywhere: all %d points inpainted" % nc)
check(np.all(np.isfinite(Wc)) and Wc.sum(axis=1).min() > 0.999 and np.abs(Wc.sum(axis=1) - 1).max() < 1e-3,
      "the cape has no NaN and no point without weights")
top = Wc[C[:, 2] > 1.45].sum(axis=0)
check(names[int(np.argmax(top))] in ("chest", "neck", "spine", "shoulderL", "shoulderR"),
      "the cape's top takes its weight from the upper body (%s)" % names[int(np.argmax(top))])

# ------------------------------------------------------------------ Preview, Cancel and undo
plain = make_shell("Plain")
msg = run("Plain", preview=True)
check(msg.startswith("preview for Plain") and core.OVERLAY["mode"] == "weight_copy", "Preview shows the result on the page: %s" % msg[:60])
st = core.EXTRA_STATE["weight_copy"]()
check(st["on"] and st["matched"] + st["inpainted"] == len(plain.data.vertices), "the page gets the matched and inpainted counts")
data, ctype = core.EXTRA_GET["/api/weight_copy.bin"]({})
A = np.frombuffer(data, dtype=np.float32).reshape(-1, 4)
check(len(A) == len(plain.data.vertices) and set(np.unique(A[:, 3])) <= {0.0, 1.0}, "the page gets each point with its matched flag")
heat = core.EXTRA_OVERLAYS["weight_copy"]["build"](ob, None, None, None)
check(len(heat) == len(ob.data.vertices) and heat.max() == 1.0, "the body shows where the matched points took their weights from")
check(len(plain.vertex_groups) == 0 and not plain.modifiers, "Preview writes nothing to the target")
msg = run("Plain", cancel=True)
check("not changed" in msg and len(plain.vertex_groups) == 0 and not weightcopy.S and core.OVERLAY["mode"] != "weight_copy",
      "Cancel drops the preview and leaves the target as it was: %s" % msg)

# Cancel while it runs (the page's Cancel closes the long command between slices): nothing written
gen = core.op_run_tool({"id": "weight_copy", "values": {"target": "Plain", "apply": True}})
k = 0
for f, txt in gen:
    k += 1
    if txt.startswith("writing"):
        break
gen.close()
check(k > 3 and len(plain.vertex_groups) == 0 and not plain.modifiers, "Cancel during the run, even at its last step, leaves the target as it was")

# Ctrl+Z after Apply
push("before weight copy")
run("Plain", apply=True)
core.push_undo("Weight copy")              # what the page does after a tool card runs: one undo step, named after the card
plain = bpy.data.objects["Plain"]
check(len(plain.vertex_groups) == len(names) and len(plain.modifiers) == 1, "Apply wrote the groups and the modifier")
undo()
plain = bpy.data.objects["Plain"]
check(len(plain.vertex_groups) == 0 and not plain.modifiers, "one Ctrl+Z puts the target back as it was")
check(len(bpy.data.objects["Shell"].vertex_groups) == len(names), "and leaves the earlier targets alone")

core.unload()
check(not weightcopy.S, "unloading clears the preview")
print("      times: 1 cm shell (%d points) %.1f s, %d-point target %.1f s" % (n, secs_shell, nb, secs_big))
print("FAILS %d" % len(fails))
