"""3.17 (pip install bpy==5.3.1 numpy): Shape Reduce "Whole mesh", Retopologize size as a % of the mesh, tool icons.
Run from the repo:  python tests/v317_test.py      Ends with "FAILS 0" when every check holds."""
import os, re, shutil, sys, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDONS = tempfile.mkdtemp()
shutil.copytree(REPO, os.path.join(ADDONS, "crayon_mode"), ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", "tests"))
sys.path.insert(0, ADDONS)
import bpy  # noqa: E402

with open(os.path.join(REPO, "extras", "deosin_build_blender.py")) as f:
    exec(compile(f.read(), "deosin_build", "exec"), {"__name__": "__main__"})
import crayon_mode  # noqa: E402
crayon_mode.register()
from crayon_mode import core, retopo, shapereduce as sr  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
retopo._refresh_doc()
n = len(ob.data.polygons)

# Shape Reduce: Whole mesh
opts = [p for p in core.TOOLS["shape_reduce"]["params"] if p["name"] == "region"][0]
check(opts["options"][0] == "Whole mesh" and opts["default"] == "Whole mesh", "Whole mesh is the first and default Part")
check(len(sr._region_faces(ob, "Whole mesh")) == n, "Whole mesh takes all %d faces" % n)
bpy.ops.object.mode_set(mode="OBJECT")
for p in ob.data.polygons:
    p.select = False
try:
    sr.op_analyse({"region": "Whole mesh", "use_detail": False})
    check(len(sr.S["faces"]) == n, "Analyse on the whole mesh works with nothing selected")
except Exception as e:
    check(False, "Analyse on the whole mesh: %s" % e)
sr.op_cancel()

# Retopologize: % of the mesh, counted in quads
qe = retopo.quad_equivalent(ob.data)
check(abs(qe - sum((len(p.vertices) - 2) / 2 for p in ob.data.polygons)) < 1e-6, "quad_equivalent counts a triangle half (%.0f)" % qe)
names = [p["name"] for p in core.TOOLS["retopo"]["params"]]
check("percent" in names and "faces" not in names, "the card asks for a %, not a face count")
check("now %s faces" % format(n, ",") in core.TOOLS["retopo"]["doc"], "the card says how big the mesh is now")
msg = retopo.op_retopo({"percent": 50, "use_detail": False, "symmetric": True})
got = retopo.S["faces"]
check(0.3 * qe <= got <= 0.6 * qe, "asking 50%% gives about half: %d of %.0f quads' worth" % (got, qe))
check("quads' worth" in msg and "%" in msg, "the preview says what % it gave: " + msg[:120])
retopo.op_cancel()
check(len(ob.data.polygons) == n, "Cancel leaves the mesh as it was")
check(retopo.op_retopo({"faces": 3000, "use_detail": False}) is not None, "an exact face count still works from scripts")
retopo.op_cancel()

# Icons
page = open(os.path.join(REPO, "web", "index.html")).read()
icons = set(re.findall(r"^ (\w+):\['", page, re.M))
for t in core.TOOLS:
    ic = core.TOOLS[t].get("icon") or t
    check(ic in icons, "the %s card has an icon (%s)" % (t, ic))
heads = re.findall(r"<h3([^>]*)>", page)
check(all("data-i" in h for h in heads), "every panel heading has an icon (%d)" % len(heads))
for k in re.findall(r'data-i="(\w+)"', page):
    check(k in icons, "icon %s exists" % k)
core.register_tool("x_test", "Test", lambda p: "", [], "", icon="tape")
check(core.TOOLS["x_test"]["icon"] == "tape", "a tool can choose its icon")

print("FAILS %d" % len(fails))
