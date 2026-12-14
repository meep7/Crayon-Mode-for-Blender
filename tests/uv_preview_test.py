"""Tests the UV preview on the Deosin (pip install bpy==5.3.1 numpy).
Run from the repo:  python tests/uv_preview_test.py      Ends with "FAILS 0" when every check holds."""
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
from crayon_mode import core, uvpreview as uvp  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load("Deosin_Body")
me = ob.data
for color in ("face", "island", "stretch"):
    t0 = time.time()
    msg = uvp.op_preview({"source": "current", "color": color})
    print("%s (%.2f s): %s" % (color, time.time() - t0, msg))
U = uvp.UV
check(U["ver"] >= 3 and U["color"] == "stretch", "each preview gets a new version (%d), so the page fetches the new colours" % U["ver"])
me.calc_loop_triangles()
check(len(U["tri_face"]) == len(me.loop_triangles), "one face number per mirror triangle (%d)" % len(U["tri_face"]))
check(uvp._state()["stale"] is False, "a fresh preview is not stale")
import bmesh as _bm  # noqa: E402
_b = _bm.new(); _b.from_mesh(me); _b.faces.ensure_lookup_table(); _bm.ops.triangulate(_b, faces=_b.faces[:5]); _b.to_mesh(me); _b.free(); me.update()
check(uvp._state()["stale"] is True, "after the mesh changes the preview says it is stale")
uvp.op_preview({"source": "current", "color": "stretch"})
check(len(U["cols"]) == len(me.polygons) and len(U["starts"]) == len(me.polygons), "a colour and UV corners for every face")
check(U["islands"] >= 1 and 0 < U["used"] <= 1.0, "islands counted (%d), share of the square used %.0f%%" % (U["islands"], U["used"] * 100))

# a mesh without a UV map: Show refuses, Unwrap preview works on a copy and leaves the mesh alone
layers_before = len(me.uv_layers)
while me.uv_layers:
    me.uv_layers.remove(me.uv_layers[0])
try:
    uvp.op_preview({"source": "current"}); check(False, "Show UV map refuses a mesh with no UV map")
except RuntimeError as ex:
    check("no UV map" in str(ex), "Show UV map refuses a mesh with no UV map, pointing to Unwrap preview")
n_obj, n_me = len(bpy.data.objects), len(bpy.data.meshes)
t0 = time.time()
msg = uvp.op_preview({"source": "unwrap", "color": "island"})
print("unwrap (%.1f s): %s" % (time.time() - t0, msg))
check(len(me.uv_layers) == 0, "the real mesh still has no UV map after the unwrap preview")
check(len(bpy.data.objects) == n_obj and len(bpy.data.meshes) == n_me, "the temporary copy is removed")
check(uvp.UV["islands"] > 1 and uvp.UV["outside"] == 0, "Smart UV Project made %d islands, all inside 0-1" % uvp.UV["islands"])

# stretch: squash one face's UVs and it is flagged
me.uv_layers.new(name="UVMap")
uvp.op_preview({"source": "unwrap", "color": "face"})
bpy.ops.mesh.primitive_plane_add(size=2)
pl = bpy.context.active_object
core.load(pl.name)
uv = pl.data.uv_layers.active.data
for l in uv:
    l.uv = (l.uv[0] * 0.1, l.uv[1])                     # squash the map 10x in one direction
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.subdivide(number_cuts=3); bpy.ops.object.mode_set(mode="OBJECT")
uvp.op_preview({"source": "current", "color": "stretch"})
check(uvp.UV["stretched"] == 0, "an evenly squashed map is still even relative to itself (%d flagged)" % uvp.UV["stretched"])
pl.data.uv_layers.active.data[0].uv = (pl.data.uv_layers.active.data[0].uv[0] + 0.3, pl.data.uv_layers.active.data[0].uv[1] + 0.3)
uvp.op_preview({"source": "current", "color": "stretch"})
check(uvp.UV["stretched"] >= 1, "a face pulled out of shape is flagged as stretched (%d)" % uvp.UV["stretched"])
print("FAILS", len(fails))
sys.exit(1 if fails else 0)
