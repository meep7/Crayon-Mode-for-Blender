"""Tests detail-point suggestions on the Deosin (pip install bpy==5.3.1 numpy).
Run from the repo:  python tests/detail_suggest_test.py      Ends with "FAILS 0" when every check holds."""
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
from crayon_mode import core, detailmap as dm, symmetry  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
t0 = time.time()
src = dm.sources(ob)
print("sources in %.2f s" % (time.time() - t0))
W = core.weight_table(ob)
gi = {g.name: g.index for g in ob.vertex_groups}


def mean_in(arr, names):
    idx = [gi[n] for n in names if n in gi]
    m = (W[:, idx].max(axis=1) > 0.5) if idx else np.zeros(len(arr), dtype=bool)
    return float(arr[m].mean()) if m.any() else float("nan"), int(m.sum())


groups = [g.name for g in ob.vertex_groups]
hands = [g for g in groups if g.lower().startswith(("hand", "finger", "thumb"))]
head = [g for g in groups if g.lower().startswith(("head", "face", "jaw"))]
back = [g for g in groups if g.lower().startswith(("spine", "chest", "torso", "back"))]
c_h, n_h = mean_in(src["curvature"], hands + head)
c_b, n_b = mean_in(src["curvature"], back)
print("curvature: hands+head %.3f (%d points), back %.3f (%d points)" % (c_h, n_h, c_b, n_b))
check(c_h > c_b, "hands and head are more curved than the back/chest (%.2f vs %.2f)" % (c_h, c_b))
check(src["joints"].max() > 0.5 and (src["joints"] > 0.5).mean() < 0.4, "joints: high only in the bending bands (%.0f%% of points above 0.5)" % (100 * (src["joints"] > 0.5).mean()))
check(0 <= src["silhouette"].min() and src["silhouette"].max() <= 1, "outline score is 0..1")

# default suggestions
pts, score, sym = dm.suggest(ob, {})
n_all = sum(2 if "mirror_co" in q else 1 for q in pts)
print("default: %d points (%d places), mirrored=%s: %s" % (n_all, len(pts), sym, ", ".join(q["name"] for q in pts[:10])))
check(0 < n_all <= 20, "default suggestions: between 1 and 20 points (%d)" % n_all)
check(sym, "the Deosin is treated as symmetric (mirrored pairs)")
co = np.array([v.co[:] for v in ob.data.vertices])
ax = symmetry.pick_axis(co)
bad = 0
for q in pts:
    if "mirror_co" in q:
        a, b = np.array(q["co"]), np.array(q["mirror_co"])
        b2 = b.copy(); b2[ax] *= -1
        if np.linalg.norm(a - b2) > 0.01 * dm._size(ob):
            bad += 1
check(bad == 0, "every suggested pair mirrors (%d off)" % bad)
check(all(0.55 <= q["detail"] <= 1.0 for q in pts), "suggested detail values are 55-100%")

# joints only: every point sits in the middle of a bend (where a bone and its parent share the weight)
pts_j, _s, _y = dm.suggest(ob, {"curvature": 0, "silhouette": 0, "joints": 1, "count": 12})
idx = [int(np.argmin(np.linalg.norm(co - np.array(q["co"]), axis=1))) for q in pts_j]
js = [float(src2) for src2 in dm.sources(ob)["joints"][idx]]
print("joints only: %s; joint score at each: %s" % (", ".join(q["name"] for q in pts_j), ", ".join("%.2f" % j for j in js)))
check(len(pts_j) > 0 and min(js) > 0.6, "joints-only suggestions sit in the middle of a bend (lowest joint score %.2f)" % (min(js) if js else 0))

# the default mix reaches the face and hands, not only joints
kinds = {q["name"].split(":")[0] for q in pts}
check("curvature" in kinds, "the default mix includes curvature points (%s)" % ", ".join(sorted(kinds)))

# preview, add, replace
msg = dm.op_suggest({})
check("suggestions:" in msg and core.OVERLAY["mode"] == "suggest", "Preview shows the suggestion heat map")
s = dm.settings(ob); s["points"] = [{"id": 1, "name": "mine", "co": list(co[0]), "detail": 0.9, "radius": 0.05, "hardness": 0.3}]; s["next"] = 2; dm.save(ob, s)
dm.op_suggest({"apply": "add", "count": 6})
s = dm.settings(ob)
check(any(p["name"] == "mine" for p in s["points"]) and len(s["points"]) > 1, "Add them keeps your points (%d now)" % len(s["points"]))
dm.op_suggest({"apply": "replace", "count": 6})
s = dm.settings(ob)
check(not any(p["name"] == "mine" for p in s["points"]) and 0 < len(s["points"]) <= 6, "Replace with them: only the suggestions (%d)" % len(s["points"]))
check(ob.vertex_groups.get("crayon_detail") is not None, "the map is written to crayon_detail")
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
