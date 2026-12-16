"""Hurtbox sizes (pip install bpy==5.3.1 numpy). Run from the repo:  python tests/hurtbox_test.py   Ends with "FAILS 0"."""
import os, shutil, sys, tempfile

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
from crayon_mode import core, hurtbox, posing  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


ob = bpy.data.objects["Deosin_Body"]
core.load(ob.name)
core.CACHE.update()
r = core.rig()

posing.op_pose_preset({"name": "Punch (right)"})
before = {pb.name: pb.matrix_basis.copy() for pb in r.pose.bones}
m = hurtbox.measure(ob)
s = m["sim"]
print("     ", s, {k: round(v, 3) for k, v in m["standing"].items()}, round(m["crouched"], 3))
check(set(s) == {"width", "depth", "height", "crawl_height"}, "all four Purgatory numbers are given")
check(all(v % 100 == 0 and v > 0 for v in s.values()), "in whole sim units, rounded to 100")
check(abs(s["height"] - m["standing"]["height"] * 41.2 * 1000) <= 50, "height = metres x 41.2 px x 1,000")
check(s["crawl_height"] < s["height"], "crouched is lower than standing (%s < %s)" % (s["crawl_height"], s["height"]))
check(s["depth"] > s["width"], "side to side (shoulders) is wider than front to back for a standing body")
same = all(np.allclose(np.array(before[n]), np.array(pb.matrix_basis)) for n, pb in ((pb.name, pb) for pb in r.pose.bones))
check(same, "the pose you had (Punch) is put back afterwards")

# doubling the scale doubles every number; a rotated character measures the same
m2 = hurtbox.measure(ob, pxm=82.4)
check(all(abs(m2["sim"][k] - 2 * s[k]) <= 200 for k in s), "twice the pixels per metre doubles every number")
r.rotation_euler[2] += 1.1
bpy.context.view_layer.update()
m3 = hurtbox.measure(ob)
check(all(abs(m3["sim"][k] - s[k]) <= 300 for k in s), "turning the character does not change its hurtbox: %s vs %s" % (m3["sim"], s))
r.rotation_euler[2] -= 1.1
bpy.context.view_layer.update()

txt = hurtbox._run({"pxm": 41.2, "crouch": "Crouch"})
check('"crawl_height"' in txt and "re-record" in txt, "the result shows a JSON snippet to copy and the re-record warning")
check("hurtbox" in core.TOOLS, "the Hurtbox sizes card is registered")
core.unload()
check(hurtbox.HB["last"] is None, "unloading clears the last measurement")
print("FAILS %d" % len(fails))
