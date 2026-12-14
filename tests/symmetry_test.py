"""Tests symmetry check / snap / rebuild and Shape Reduce's symmetric mode on the Deosin (pip install bpy==5.3.1 numpy).
Run from the repo:  python tests/symmetry_test.py      Ends with "FAILS 0" when every check holds."""
import os, shutil, sys, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDONS = tempfile.mkdtemp()
shutil.copytree(REPO, os.path.join(ADDONS, "crayon_mode"), ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", "tests"))
sys.path.insert(0, ADDONS)
import bpy  # noqa: E402
import bmesh  # noqa: E402
import numpy as np  # noqa: E402

with open(os.path.join(REPO, "extras", "deosin_build_blender.py")) as f:
    exec(compile(f.read(), "deosin_build", "exec"), {"__name__": "__main__"})
import crayon_mode  # noqa: E402
crayon_mode.register()
from crayon_mode import core, symrepair as srp, shapereduce as sr, symmetry  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
r = srp.check(ob)
ax = r["ax"]
print("Deosin as built:", r["text"])
base_pct = r["pct"]
check(r["pct"] > 99.0, "the Deosin as built is (nearly) symmetric: %.1f%% paired" % r["pct"])
if len(r["unpaired"]) or len(r["off_mid"]):
    srp.op_rebuild({"keep": "left"})
    r = srp.check(ob)
check(r["pct"] == 100.0 and r["edges_pct"] > 99.9, "start: every point paired, edges mirrored (%.1f%%, %.1f%%)" % (r["pct"], r["edges_pct"]))

# 1. nudge one side: pairs slightly off -> Snap average fixes it
P = srp._coords(ob)
ls = symmetry._left_sign(ob, P, ax)
right = np.nonzero(P[:, ax] * ls < -0.01)[0]
rng = np.random.default_rng(3)
P2 = P.copy()
P2[right] += rng.normal(0, 0.00005, size=(len(right), 3))         # 0.05 mm of noise on the right side (dense parts are ~1 mm apart)
ob.data.vertices.foreach_set("co", P2.ravel()); ob.data.update()
r = srp.check(ob)
check(len(r["off"]) > 100, "a nudged right side shows pairs slightly off (%d, %s)" % (len(r["off"]), r["text"][:80]))
print(srp.op_snap({"mode": "average"}))
r = srp.check(ob)
P3 = srp._coords(ob)
mate = r["mate"]
idx = np.nonzero(mate >= 0)[0]
M = P3[mate[idx]].copy(); M[:, ax] *= -1
err = np.abs(P3[idx] - M).max()
check(err < 1e-6 and r["pct"] == 100.0, "after Snap: every pair is an exact mirror (max %.2e)" % err)

rig = bpy.data.objects.get("Deosin_Rig")
bones = {b.name for b in rig.data.bones} if rig else set()


def weight_off():
    nm = {g.index: g.name for g in ob.vertex_groups}
    s = np.array([sum(g.weight for g in v.groups if nm[g.group] in bones) for v in ob.data.vertices])
    return int(((np.abs(s - 1) > 1e-3) & (s > 0)).sum())


off_before = weight_off()          # (the Deosin's own weights: some points of the built model don't add up to 1)

# 2. extra cuts on one side: unpaired points named by body part -> Rebuild fixes topology and weights
bm = bmesh.new(); bm.from_mesh(ob.data); bm.verts.ensure_lookup_table()
P = srp._coords(ob)
gi = None
for g in ob.vertex_groups:
    if symmetry.side_of_name(g.name) == "L" and g.name.lower().startswith(("hand", "fore", "elbow")):
        gi = g.index; side_name = g.name; break
inside = {v.index for v in ob.data.vertices for g in v.groups if g.group == gi and g.weight > 0.5}
edges = [e for e in bm.edges if e.verts[0].index in inside and e.verts[1].index in inside][:60]
bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
bm.to_mesh(ob.data); bm.free(); ob.data.update()
r = srp.check(ob)
check(len(r["unpaired"]) > 0, "extra cuts on %s show up as unpaired points: %s" % (side_name, r["text"][:140]))
which = symmetry.side_of_name(side_name)
keep = "right" if which == "L" else "left"                          # keep the clean side
print(srp.op_rebuild({"keep": keep}))
r = srp.check(ob)
check(r["pct"] == 100.0 and r["edges_pct"] > 99.9, "after Rebuild: 100%% paired, %.1f%% of edges mirrored" % r["edges_pct"])
bad = 0
names = {g.index: g.name for g in ob.vertex_groups}
P = srp._coords(ob)
ls = symmetry._left_sign(ob, P, ax)
for v in ob.data.vertices:
    side = "L" if P[v.index, ax] * ls > 0.005 else ("R" if P[v.index, ax] * ls < -0.005 else None)
    for g in v.groups:
        s = symmetry.side_of_name(names[g.group])
        if side and s and s != side and g.weight > 0.01:
            bad += 1
check(bad == 0, "after Rebuild no point uses a group from the other side (%d wrong)" % bad)
off_after = weight_off()
check(off_after <= off_before, "Rebuild doesn't spoil bone weights (points not adding to 1: %d before, %d after)" % (off_before, off_after))

# 3. Shape Reduce: with "Keep left and right matched" the result stays symmetric
for sym in (False, True):
    msg = sr.op_analyse({"region": "chest", "symmetric": sym, "use_detail": False})
    sr.op_pick({"similarity": 0.98})
    r = srp.check(ob)
    print("symmetric=%s: %d faces; %s" % (sym, len(ob.data.polygons), r["text"][:90]))
    if sym:
        check("symmetric: left and right reduced together" in msg, "Shape Reduce runs in symmetric mode")
        check(r["pct"] == 100.0, "symmetric Shape Reduce leaves every point paired (%.1f%%)" % r["pct"])
    else:
        plain_pct = r["pct"]
    sr.op_cancel({})
check(plain_pct < 100.0, "without it, the two sides come out different (%.1f%% paired)" % plain_pct)

# 4. refuses with shape keys
ob.shape_key_add(name="Basis")
try:
    srp.op_snap({"mode": "average"}); check(False, "Snap refuses a mesh with shape keys")
except RuntimeError as ex:
    check("shape keys" in str(ex), "Snap refuses a mesh with shape keys")
ob.shape_key_clear()
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
