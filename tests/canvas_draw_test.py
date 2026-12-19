"""Canvas Draw, step 1 (pip install bpy==5.3.1 numpy playwright, and Chrome): the outline tracing in Blender, then the real page in
headless Chrome driven with the mouse: two circles, Fill Space between them, Erase Space, Undo, moving a piece, renaming, Build
mesh (a donut on the top plane), and loading the canvas back. Ends with "FAILS 0" when every check holds.
Run from the repo:  python tests/canvas_draw_test.py      (SHOTS=<folder> keeps a screenshot of the panel)"""
import base64
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import zlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = tempfile.mkdtemp()
shutil.copytree(REPO, A + "/crayon_mode", ignore=shutil.ignore_patterns(".git", "tests", "dist"))
sys.path.insert(0, A)
import bpy  # noqa: E402
import crayon_mode  # noqa: E402
crayon_mode.register()
from crayon_mode import canvasdraw as cd, core  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def b64(m):
    return base64.b64encode(zlib.compress(m.astype(np.uint8).tobytes())).decode()


# ------------------------------------------------------------------ Blender side
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
res = 128
y, x = np.mgrid[0:res, 0:res]
r = np.hypot(x - 64 + .5, y - 64 + .5)
ring = (r < 50) & (r >= 22)
msg = cd.op_build({"name": "ring", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring)})
ob = bpy.data.objects["ring"]
area = sum(p.area for p in ob.data.polygons)
want = math.pi * ((50 / 64) ** 2 - (22 / 64) ** 2)
check("1 outline with 1 hole" in msg, "a ring traces as one outline and one hole: " + msg)
check(abs(area - want) / want < 0.03, "its area is right (%.3f m2, a true ring %.3f)" % (area, want))
check(all(p.normal.z > 0.99 for p in ob.data.polygons), "top-plane faces point up")
check(len(ob.data.vertices) < 200, "the pixel steps are smoothed away (%d points)" % len(ob.data.vertices))
sq = np.zeros((32, 32), bool)
sq[4:10, 4:10] = True
sq[10:16, 10:16] = True
check(len(cd.trace(sq)) == 2, "squares touching only at a corner make two outlines")
cd.op_build({"name": "front one", "plane": "front", "size": 1.0, "res": 32, "solid": b64(sq)})
co = [v.co for v in bpy.data.objects["front one"].data.vertices]
check(all(abs(c.y) < 1e-6 for c in co) and max(c.z for c in co) > 0.2, "the front plane builds in X and Z")
cd.op_build({"name": "ring", "plane": "side", "size": 2.0, "res": res, "solid": b64(ring)})
co = [v.co for v in bpy.data.objects["ring"].data.vertices]
check(len([o for o in bpy.data.objects if o.name.startswith("ring")]) == 1 and all(abs(c.x) < 1e-6 for c in co),
      "building again under the same name replaces the canvas (now on the side plane)")
bpy.data.meshes.new("x")
bpy.data.objects.new("taken", bpy.data.meshes["x"])
for bad, why in [({"name": "taken"}, "isn't a canvas"), ({"solid": b64(np.zeros((res, res)))}, "nothing is filled"),
                 ({"plane": "diagonal"}, "unknown plane")]:
    p = {"name": "ok", "plane": "top", "size": 1.0, "res": res, "solid": b64(ring)}
    p.update(bad)
    try:
        cd.op_build(p)
        check(False, "refuses: " + why)
    except RuntimeError as e:
        check(why in str(e), "refuses with a clear message: " + str(e))
check(json.loads(cd.op_get({"name": "ring"}))["plane"] == "side", "the canvas keeps its page data on the object")
# pinch points: a hole touching the outside at a corner
pin = np.zeros((40, 40), bool)
pin[5:25, 5:25] = True
pin[5:15, 5:15] = False          # the hole...
pin[4, 4] = False
pin[5, 5] = False                # ...whose corner meets the outside
pin[10:15, 10:15] = False
loops = cd.trace(pin)
check(all(len(set(lp)) == len(lp) for lp in loops), "no traced loop visits a point twice, pinch points included (%d loops)" % len(loops))
m2 = np.zeros((40, 40), bool)
m2[5:25, 5:25] = True
m2[6:12, 6:12] = False
m2[12, 12] = False
m2[12:18, 12:18] = False         # two holes touching at a corner
cd.op_build({"name": "pinch", "plane": "top", "size": 1.0, "res": 40, "solid": b64(m2)})
pa = sum(f.area for f in bpy.data.objects["pinch"].data.polygons)
check(abs(pa - m2.sum() / 1600.0) < 0.01, "a pinched shape builds with the right area (%.4f m2, pixels %.4f)" % (pa, m2.sum() / 1600.0))
# rebuilding over edits
ob = bpy.data.objects["ring"]
ob.data.vertices[0].co.z += 0.3
try:
    cd.op_build({"name": "ring", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring)})
    check(False, "a rebuild over edits is refused")
except RuntimeError as e:
    check("changed after it was built" in str(e), "a rebuild over edits is refused: " + str(e)[:80])
cd.op_build({"name": "ring", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "replace_edits": True})
check(abs(bpy.data.objects["ring"].data.vertices[0].co.z) < 1e-6, "Replace my edits rebuilds anyway")
cd.op_build({"name": "ring", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring)})
check(True, "an unedited canvas rebuilds without the tick")
bpy.context.view_layer.objects.active = bpy.data.objects["ring"]
core.set_mode(bpy.data.objects["ring"], "EDIT")
cd.op_build({"name": "ring", "plane": "front", "size": 2.0, "res": res, "solid": b64(ring)})
r2 = bpy.data.objects["ring"]
check(r2.mode == "OBJECT" and all(abs(v.co.y) < 1e-6 for v in r2.data.vertices), "a canvas in Edit Mode is rebuilt from Object Mode, and the rebuild stays")
# walls (step 3): a closed solid; drawn heights; undrawn parts at the flat height; holes copy the outer strip
import bmesh  # noqa: E402


def solid_check(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    ok = all(len(e.link_faces) == 2 for e in bm.edges)
    v = bm.calc_volume()
    bm.free()
    return ok, v


ring_area = math.pi * ((50 / 64) ** 2 - (22 / 64) ** 2)
cd.op_build({"name": "walled", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "walls": {"on": True, "flat": 0.3, "top": 1.0}})
ok, vol = solid_check(bpy.data.objects["walled"])
check(ok and abs(vol - ring_area * 0.3) / (ring_area * 0.3) < 0.03, "flat walls make a closed solid of the right volume (%.3f m3, want %.3f)" % (vol, ring_area * 0.3))
wave = [0.5 + 0.3 * math.sin(i / 512 * 2 * math.pi * 6) for i in range(512)]
cd.op_build({"name": "walled", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring),
             "walls": {"on": True, "flat": 0.3, "top": 1.0, "strips": {"0": wave}}})
wo = bpy.data.objects["walled"]
ok, vol = solid_check(wo)
zs = [v.co.z for v in wo.data.vertices]
check(ok and abs(max(zs) - 0.8) < 0.01 and abs(vol - ring_area * 0.5) / (ring_area * 0.5) < 0.03,
      "a wavy strip gives wavy walls, still closed (top %.3f m, volume %.3f, want %.3f)" % (max(zs), vol, ring_area * 0.5))
inner = [v.co.z for v in wo.data.vertices if 0.05 < math.hypot(v.co.x, v.co.y) < 0.75 and v.co.z > 0.01]
check(max(inner) > 0.7, "the hole's wall copies the outer strip (its top reaches %.2f m)" % max(inner))
half = [0.8] * 256 + [None] * 256
cd.op_build({"name": "walled", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring),
             "walls": {"on": True, "flat": 0.3, "top": 1.0, "strips": {"0": half}}})
tops = sorted({round(v.co.z, 2) for v in bpy.data.objects["walled"].data.vertices})
check(0.3 in tops and 0.8 in tops, "undrawn parts of a strip stay at the flat height (heights %s ... %s)" % (tops[:2], tops[-2:]))
# step 4: a hole's own strip; undrawn parts of it copy the outer wall
cd.op_build({"name": "walled", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "replace_edits": True,
             "walls": {"on": True, "flat": 0.3, "top": 1.0, "strips": {"h0": [0.9] * 512}}})


def wall_tops(o):
    # the tops of the two walls only (the surface between them has its own points): the hole's wall at r 0.34 m, the outside at 0.78 m
    inner = [v.co.z for v in o.data.vertices if v.co.z > 0.01 and abs(math.hypot(v.co.x, v.co.y) - 22 / 64) < 0.02]
    outer = [v.co.z for v in o.data.vertices if v.co.z > 0.01 and abs(math.hypot(v.co.x, v.co.y) - 50 / 64) < 0.02]
    return inner, outer


inner, outer = wall_tops(bpy.data.objects["walled"])
check(abs(min(inner) - 0.9) < 1e-3 and abs(max(outer) - 0.3) < 1e-3 and solid_check(bpy.data.objects["walled"])[0],
      "a hole's strip sets the wall round the hole on its own (hole %.2f m, outer %.2f m), still closed" % (min(inner), max(outer)))
cd.op_build({"name": "walled", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "replace_edits": True,
             "walls": {"on": True, "flat": 0.3, "top": 1.0, "strips": {"0": [0.6] * 512, "h0": [0.9] * 256 + [None] * 256}}})
inner, outer = wall_tops(bpy.data.objects["walled"])
check({round(z, 2) for z in inner} >= {0.9, 0.6}, "undrawn parts of a hole's strip copy the outer wall (heights %s)" % sorted({round(z, 2) for z in inner})[:4])
# step 5: painted surfaces. A raised patch on the top, a lowered bottom; still closed; heights where they were painted
def paint64(a):
    return base64.b64encode(zlib.compress(np.clip(np.round(a * 127), -127, 127).astype(np.int8).tobytes())).decode()


ptop = np.zeros((res, res))
ptop[(np.hypot(x - 64 - 36 + .5, y - 64 + .5) < 8)] = 0.5          # a bump on the ring's right side
pbot = np.zeros((res, res))
pbot[ring] = 0.2                                                     # the whole bottom pushed 0.2 of Strip top down
cd.op_build({"name": "walled", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "replace_edits": True,
             "walls": {"on": True, "flat": 0.3, "top": 1.0}, "surfaces": {"top": paint64(ptop), "bottom": paint64(pbot)}})
so = bpy.data.objects["walled"]
ok, vol = solid_check(so)
bump = [v.co.z for v in so.data.vertices if math.hypot(v.co.x - 36 / 64, v.co.y) < 0.06 and v.co.z > 0.1]
calm = [v.co.z for v in so.data.vertices if math.hypot(v.co.x + 36 / 64, v.co.y) < 0.06 and v.co.z > 0.1]
low = min(v.co.z for v in so.data.vertices)
check(ok, "a painted solid is still closed")
check(bump and max(bump) > 0.75 and calm and abs(max(calm) - 0.3) < 0.02,
      "a raised patch on the top rises there only (%.2f m there, %.2f m on the far side)" % (max(bump or [0]), max(calm or [0])))
check(abs(low + 0.2) < 0.01, "painting the bottom pushes it down (lowest %.2f m)" % low)
check(abs(vol - ring_area * 0.5) / (ring_area * 0.5) < 0.05, "and the volume grows to match (%.3f m3)" % vol)
check("surfaces" in json.loads(cd.op_get({"name": "walled"})), "the painting is kept with the canvas")
cd.op_build({"name": "walled", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "replace_edits": True,
             "walls": {"on": True, "flat": 0.3, "top": 1.0, "strips": {"0": [0.8] * 512, "h0": [0.2] * 512}}})
mid = [v.co.z for v in bpy.data.objects["walled"].data.vertices if abs(math.hypot(v.co.x, v.co.y) - 36 / 64) < 0.03 and v.co.z > 0.01]
check(mid and 0.25 < min(mid) and max(mid) < 0.75, "unpainted, the top blends between a 0.8 m outer wall and a 0.2 m hole wall (%.2f to %.2f m)" % (min(mid or [0]), max(mid or [0])))
# step 6: the fewest faces that still match, and quads where they fit
from mathutils.bvhtree import BVHTree  # noqa: E402


def bvh(o):
    return BVHTree.FromPolygons([v.co[:] for v in o.data.vertices], [tuple(f.vertices) for f in o.data.polygons])


wv = {"on": True, "flat": 0.3, "top": 1.0, "strips": {"0": wave}}
cd.op_build({"name": "dense", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "walls": wv})
dense = bpy.data.objects["dense"]
msg = cd.op_build({"name": "fewer", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "walls": wv,
                   "faces": {"reduce": True, "detail": 0.3}})
few = bpy.data.objects["fewer"]
ok, vol = solid_check(few)
_, dvol = solid_check(dense)
tree = bvh(dense)
worst = max(tree.find_nearest(v.co)[3] for v in few.data.vertices)
check(ok and len(few.data.polygons) < len(dense.data.polygons) * 0.8, "Fewest triangles cuts the faces and stays closed (%d to %d): %s" % (
    len(dense.data.polygons), len(few.data.polygons), msg[-60:]))
check(worst <= 0.006 + 1e-6 and abs(vol - dvol) / dvol < 0.02, "it stays within Detail (0.3%% of 2 m = 6 mm; worst %.1f mm) and keeps the volume" % (worst * 1000))
try:
    cd.op_build({"name": "fewer", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "walls": wv, "faces": {"reduce": True, "detail": 0.3}})
    check(True, "a reduced canvas rebuilds without the edit guard tripping")
except RuntimeError as e:
    check(False, "a reduced canvas rebuilds without the edit guard tripping: %s" % e)
cd.op_build({"name": "quads", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "walls": wv, "faces": {"quads": True, "detail": 0.3}})
qo = bpy.data.objects["quads"]
nq = sum(1 for f in qo.data.polygons if len(f.vertices) == 4)
check(solid_check(qo)[0] and nq > len(qo.data.polygons) * 0.2, "Quads joins triangles into quads where they fit (%d of %d faces), still closed" % (nq, len(qo.data.polygons)))
for nm in ("dense", "fewer", "quads"):
    bpy.data.objects.remove(bpy.data.objects[nm])
# step 7: wall shape. A round top with 0.1 m of curve: the outer wall's rim leans in 0.1 m, the hole's rim leans out 0.1 m
roundp = [1 - math.sqrt(1 - (i / 31) ** 2) for i in range(32)]


def rim(o, h):          # the walls' top and bottom edges: points at that height on a vertical-ish wall face
    bm = bmesh.new()
    bm.from_mesh(o.data)
    pts = [math.hypot(v.co.x, v.co.y) for v in bm.verts if abs(v.co.z - h) < 1e-4
           and any(abs(f.normal.z) < 0.9 for f in v.link_faces)]
    bm.free()
    return min(pts), max(pts)


for apply_to, want_in, want_out in (("all", 22 / 64 + 0.1, 50 / 64 - 0.1), ("outer", 22 / 64, 50 / 64 - 0.1)):
    cd.op_build({"name": "curved", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "replace_edits": True,
                 "walls": {"on": True, "flat": 0.3, "top": 1.0, "shape": {"profile": roundp, "depth": 0.1, "apply": apply_to}}})
    co = bpy.data.objects["curved"]
    lo_r, hi_r = rim(co, 0.3)
    b_lo, b_hi = rim(co, 0.0)
    check(solid_check(co)[0] and abs(hi_r - want_out) < 0.02 and abs(lo_r - want_in) < 0.02 and abs(b_hi - 50 / 64) < 0.02,
          "Round top, applied to %s walls: the rim is at %.2f to %.2f m (want %.2f to %.2f), the base stays at %.2f m, closed" % (
              apply_to, lo_r, hi_r, want_in, want_out, b_hi))
try:
    cd.op_build({"name": "curved", "plane": "top", "size": 2.0, "res": res, "solid": b64(ring), "replace_edits": True,
                 "walls": {"on": True, "flat": 0.3, "top": 1.0, "shape": {"profile": roundp, "depth": 0.3, "apply": "all"}}})
    check(False, "a curve too deep for the shape is refused")
except RuntimeError as e:
    check("too deep" in str(e), "a curve too deep for the shape is refused: " + str(e)[:90])
bpy.data.objects.remove(bpy.data.objects["curved"])
o2 = json.loads(cd.op_outline({"res": res, "solid": b64(ring)}))
st = o2["outers"][0][0]
check(len(o2["outers"]) == 1 and len(o2["holes"]) == 1 and st[0] == min(q[0] for q in o2["outers"][0]),
      "the outline op gives one outer outline starting at its leftmost point, and its hole")
check(json.loads(cd.op_get({"name": "walled"}))["walls"]["flat"] == 0.3, "the walls are kept with the canvas")
cd.op_build({"name": "walled front", "plane": "front", "size": 2.0, "res": res, "solid": b64(ring), "walls": {"on": True, "flat": 0.4, "top": 1.0}})
ys = [v.co.y for v in bpy.data.objects["walled front"].data.vertices]
check(abs(min(ys) + 0.4) < 1e-4 and abs(max(ys)) < 1e-4, "on the front plane the walls rise toward the viewer (-Y)")
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

# step 9 in Blender: a plate built on a sphere sits on its surface, its walls outward
bme = bmesh.new()
bmesh.ops.create_uvsphere(bme, u_segments=48, v_segments=24, radius=1.0)
bme.to_mesh(bpy.data.meshes.new("ball"))
bme.free()
ball = bpy.data.objects.new("Ball", bpy.data.meshes["ball"])
bpy.context.scene.collection.objects.link(ball)
ball.location = (0.5, 0.0, 0.0)
bpy.context.view_layer.update()
disc = np.hypot(np.mgrid[0:256, 0:256][1] - 128 + .5, np.mgrid[0:256, 0:256][0] - 128 + .5) < 30
for plane, axis, sign in (("top", 2, 1), ("front", 1, -1)):
    view = json.loads(cd.op_model_view({"name": "Ball", "plane": plane, "res": 256}))
    msg = cd.op_build({"name": "plate " + plane, "plane": plane, "size": view["size"], "res": 256, "solid": b64(disc),
                       "walls": {"on": True, "flat": 0.05, "top": 1.0}, "model": {"name": "Ball", "centre": view["centre"]}})
    po = bpy.data.objects["plate " + plane]
    dist = [math.dist(v.co, (0.5, 0, 0)) for v in po.data.vertices]
    check(solid_check(po)[0] and min(dist) > 0.99 and max(dist) < 1.052 and all(v.co[axis] * sign > 0 for v in po.data.vertices),
          "a plate drawn on a sphere from the %s sits on its surface, 5 cm thick, closed (%.3f to %.3f m from its centre): %s" % (
              plane, min(dist), max(dist), msg[-25:]))
    bpy.data.objects.remove(po)
try:
    cd.op_model_view({"name": "nothing here", "plane": "top"})
    check(False, "an unknown model is refused")
except RuntimeError as e:
    check("no model called" in str(e), "an unknown model is refused: " + str(e)[:60])

# ------------------------------------------------------------------ the page, with the mouse
core.start(open_browser=False)
link = core.current()
url = "http://127.0.0.1:%d/?t=%s" % (link.port, link.token)
out = {"errors": []}


def browse():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"),
                               args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page(viewport={"width": 1400, "height": 1000})
        pg.on("pageerror", lambda e: out["errors"].append("pageerror: " + str(e)))
        pg.goto(url)
        time.sleep(2)
        cv = pg.query_selector("#cvCanvas")
        cv.scroll_into_view_if_needed()
        bb = cv.bounding_box()
        R = 256

        def at(gx, gy):                     # measured each time: buttons below the canvas scroll the page when clicked
            cv.scroll_into_view_if_needed()
            b2 = cv.bounding_box()
            return b2["x"] + gx / R * b2["width"], b2["y"] + gy / R * b2["height"]

        def drag(a, c, steps=12):
            pg.mouse.move(*at(*a))
            pg.mouse.down()
            for i in range(1, steps + 1):
                pg.mouse.move(*at(a[0] + (c[0] - a[0]) * i / steps, a[1] + (c[1] - a[1]) * i / steps))
            pg.mouse.up()

        def tool(t):
            pg.click("#cvTools button[data-t=%s]" % t)

        def click(gx, gy):
            pg.mouse.click(*at(gx, gy))

        def n():
            return pg.evaluate("CV.pieces.length")

        def build():                        # press Build mesh and wait for Blender's answer (a reduced build takes seconds)
            before = pg.inner_text("#cvInfo")
            pg.evaluate("$('cvInfo').textContent='(building)'")
            pg.click("#cvBuild")
            for _ in range(240):
                t = pg.inner_text("#cvInfo")
                if t != "(building)" and t != before:
                    break
                time.sleep(0.25)
            time.sleep(0.5)

        tool("circle")
        drag((28, 28), (228, 228))
        drag((88, 88), (168, 168))
        out["circles"] = pg.evaluate("CV.pieces.map(p=>p.kind)")
        tool("fill")
        click(4, 128)
        out["open_msg"] = pg.inner_text("#cvInfo")
        click(128, 46)
        out["after_fill"] = pg.evaluate("CV.pieces.map(p=>p.kind)")
        out["ring_px"] = pg.evaluate("cvSolid().reduce((a,b)=>a+b,0)")
        out["hole_px"] = pg.evaluate("cvSolid()[128*256+128]")
        tool("erase")
        click(128, 46)
        out["after_erase"] = n()
        pg.click("#cvUndo")
        out["after_undo"] = n()
        # select the small circle by its line and drag it, then undo the move
        tool("select")
        out["picked"] = None
        pg.mouse.move(*at(168, 128))
        pg.mouse.down()
        out["picked"] = pg.evaluate("(CV.pieces.find(p=>p.id===CV.sel)||{}).name")
        pg.mouse.move(*at(178, 128))
        pg.mouse.move(*at(188, 128))
        pg.mouse.up()
        out["moved"] = pg.evaluate("(()=>{const p=CV.pieces.find(p=>p.id===CV.sel);return p?Math.round(p.x0):null})()")
        out["fill_followed"] = pg.evaluate("(()=>{const m=cvSolid();return [m[128*256+128+20], m[128*256+80]]})()")
        pg.click("#cvUndo")
        out["unmoved"] = pg.evaluate("Math.round(CV.pieces[1].x0)")
        out["fill_back"] = pg.evaluate("cvSolid()[128*256+128]")
        # delete the big circle: the fill's outline opens, it keeps its shape and the list says so
        pg.evaluate("document.querySelectorAll('#cvPieces button')[0].click()")
        out["open_flag"] = pg.evaluate("[CV.pieces.find(p=>p.kind==='fill').open, document.getElementById('cvPieces').innerText.includes('outline open')]")
        pg.click("#cvUndo")
        # rename the filled area in the list
        pg.evaluate("(()=>{const i=document.querySelectorAll('#cvPieces input')[2];i.value='donut body';i.dispatchEvent(new Event('change'))})()")
        out["names"] = pg.evaluate("CV.pieces.map(p=>p.name)")
        pg.fill("#cvName", "top-down donut")
        build()
        out["build_info"] = pg.inner_text("#cvInfo")
        time.sleep(1)
        # walls: pick the sides on the cube (turning it to reach the hidden ones), then draw a wave on the strip
        time.sleep(0.6)
        out["outline"] = pg.evaluate("CV.out?[CV.out.outers.length,CV.out.holes.length]:null")
        cube = pg.query_selector("#cvCube")
        cube.scroll_into_view_if_needed()
        cb = cube.bounding_box()

        def pick_visible():
            faces = pg.evaluate("cubeFaces().filter(f=>!['top','bottom'].includes(f.k)).map(f=>[f.k,f.pts.reduce((a,p)=>[a[0]+p[0]/4,a[1]+p[1]/4],[0,0])])")
            for k, (fx, fy) in faces:
                if not pg.evaluate("!!CV.walls.sides['%s']" % k):
                    pg.mouse.click(cb["x"] + fx / 300 * cb["width"], cb["y"] + fy / 300 * cb["height"])
        pick_visible()
        pg.mouse.move(cb["x"] + 20, cb["y"] + cb["height"] / 2)
        pg.mouse.down()
        for i in range(1, 11):
            pg.mouse.move(cb["x"] + 20 + i * 15.7, cb["y"] + cb["height"] / 2)
        pg.mouse.up()
        pick_visible()
        out["sides"] = pg.evaluate("Object.keys(CV.walls.sides).filter(k=>CV.walls.sides[k]).sort()")
        strip = pg.query_selector("#cvStrip")
        strip.scroll_into_view_if_needed()
        sb = strip.bounding_box()
        hh = sb["height"] * (320 - 40) / 320
        pg.mouse.move(sb["x"] + 2, sb["y"] + hh * 0.5)
        pg.mouse.down()
        for i in range(1, 61):
            fx = i / 60
            pg.mouse.move(sb["x"] + 2 + fx * (sb["width"] - 4), sb["y"] + hh * (0.5 - 0.3 * math.sin(fx * 2 * math.pi * 3)))
        pg.mouse.up()
        out["strip"] = pg.evaluate("(()=>{const a=CV.walls.strips['0']||[];const d=a.filter(v=>v!=null);return [d.length,Math.max(...d),Math.min(...d)]})()")
        pg.fill("#cvTop", "1.5")
        pg.dispatch_event("#cvTop", "change")
        build()
        out["wall_info"] = pg.inner_text("#cvInfo")
        out["load_opts"] = pg.evaluate("[...$('cvLoad').options].map(o=>o.value)")
        pg.click("#cvClear")
        out["cleared"] = n()
        pg.select_option("#cvLoad", "top-down donut")
        pg.click("#cvLoadBtn")
        time.sleep(1.5)
        out["loaded"] = pg.evaluate("CV.pieces.map(p=>p.name)")
        out["loaded_px"] = pg.evaluate("cvSolid().reduce((a,b)=>a+b,0)")
        out["loaded_walls"] = pg.evaluate("[(CV.walls.strips['0']||[]).filter(v=>v!=null).length, Object.keys(CV.walls.sides).filter(k=>CV.walls.sides[k]).length, CV.walls.top]")
        # step 4 in the page: pick the hole's wall, draw it high, build
        time.sleep(0.8)
        out["loop_opts"] = pg.evaluate("[...$('cvLoop').options].map(o=>o.value)")
        pg.select_option("#cvLoop", "h0")
        strip = pg.query_selector("#cvStrip")
        strip.scroll_into_view_if_needed()
        sb = strip.bounding_box()
        hh = sb["height"] * (320 - 40) / 320
        pg.mouse.move(sb["x"] + 2, sb["y"] + hh * 0.1)
        pg.mouse.down()
        for i in range(1, 41):
            pg.mouse.move(sb["x"] + 2 + i / 40 * (sb["width"] - 4), sb["y"] + hh * 0.1)
        pg.mouse.up()
        if os.environ.get("SHOTS"):
            pg.query_selector("#cvWalls").screenshot(path=os.path.join(os.environ["SHOTS"], "canvas_hole_strip.png"))
        out["hole_strip"] = pg.evaluate("(()=>{const a=CV.walls.strips['h0']||[];const d=a.filter(v=>v!=null);return [d.length,Math.min(...d)]})()")
        build()
        out["hole_build"] = pg.inner_text("#cvInfo")
        # step 7 in the page: Round top with 0.15 m of curve on every wall
        pg.query_selector("#cvProf").scroll_into_view_if_needed()
        pg.click("#cvProfRound")
        pg.fill("#cvDepth", "0.15")
        pg.dispatch_event("#cvDepth", "change")
        out["prof"] = pg.evaluate("(()=>{const f=cvProfFilled();return f?[f[0],f[31]]:null})()")
        if os.environ.get("SHOTS"):
            pg.query_selector("#cvShape").screenshot(path=os.path.join(os.environ["SHOTS"], "canvas_shape.png"))
        build()
        out["curved_info"] = pg.inner_text("#cvInfo")
        out["curved_top"] = None
        # step 5 in the page: paint a raised patch on the top, push the bottom down, build, then check it loads back
        sc = pg.query_selector("#cvSurf")
        sc.scroll_into_view_if_needed()
        out["surf_info0"] = pg.inner_text("#cvSurfInfo")
        sb2 = sc.bounding_box()
        pg.mouse.move(sb2["x"] + sb2["width"] * 200 / 256, sb2["y"] + sb2["height"] * 120 / 256)
        pg.mouse.down()
        for i in range(1, 21):
            pg.mouse.move(sb2["x"] + sb2["width"] * 200 / 256, sb2["y"] + sb2["height"] * (120 + i * 0.8) / 256)
        pg.mouse.up()
        out["surf_info1"] = pg.inner_text("#cvSurfInfo")
        out["painted"] = pg.evaluate("(()=>{const a=CV.surf.top;let n=0,m=0;if(a)for(const v of a){if(v>0.01)n++;m=Math.max(m,v)}return[n,m]})()")
        pg.select_option("#cvSurfSide", "bottom")
        sb2 = sc.bounding_box()
        pg.mouse.move(sb2["x"] + sb2["width"] * 60 / 256, sb2["y"] + sb2["height"] * 128 / 256)
        pg.mouse.down()
        pg.mouse.move(sb2["x"] + sb2["width"] * 62 / 256, sb2["y"] + sb2["height"] * 140 / 256)
        pg.mouse.up()
        if os.environ.get("SHOTS"):
            pg.select_option("#cvSurfSide", "top")
            pg.query_selector("#cvSurfaces").screenshot(path=os.path.join(os.environ["SHOTS"], "canvas_surface.png"))
        build()
        out["surf_build"] = pg.inner_text("#cvInfo")
        pg.click("#cvClear")
        pg.evaluate("CV.surf={top:null,bottom:null}")
        pg.select_option("#cvLoad", "top-down donut")
        pg.click("#cvLoadBtn")
        time.sleep(1.5)
        out["surf_loaded"] = pg.evaluate("[CV.surf.top?CV.surf.top.filter(v=>v>0.01).length:0, CV.surf.bottom?CV.surf.bottom.filter(v=>v>0.01).length:0]")
        # step 9 in the page: pick the sphere, draw a disc on its view, build it onto the surface
        pg.click("#cvClear")
        pg.select_option("#cvModel", "Ball")
        pg.click("#cvModelBtn")
        for _ in range(40):
            if pg.evaluate("!!CV.model"):
                break
            time.sleep(0.25)
        out["model"] = pg.evaluate("CV.model?[CV.model.name,+CV.model.size.toFixed(2),$('cvSize').disabled,cvModelCv.width]:null")
        if os.environ.get("SHOTS"):
            tool("circle")
            drag((98, 98), (158, 158))
            tool("fill")
            click(128, 128)
            pg.query_selector("#cvCanvas").screenshot(path=os.path.join(os.environ["SHOTS"], "canvas_model.png"))
        else:
            tool("circle")
            drag((98, 98), (158, 158))
            tool("fill")
            click(128, 128)
        pg.fill("#cvName", "ball plate")
        build()
        out["model_build"] = pg.inner_text("#cvInfo")
        pg.click("#cvModelBtn")
        out["model_off"] = pg.evaluate("[CV.model, $('cvSize').disabled]")
        # step 8: a disc with a drawn strip and a painted spot, then the circle made bigger, under each choice
        def disc_setup(mode):
            pg.click("#cvClear")
            tool("circle")
            drag((64, 64), (192, 192))
            tool("fill")
            click(128, 128)
            time.sleep(1.2)
            pg.evaluate("""(()=>{CV.walls.strips={'0':new Array(STRIP_N).fill(0.5)};const a=new Float32Array(CV.res*CV.res);
              for(let y=124;y<132;y++)for(let x=146;x<154;x++)a[y*CV.res+x]=0.6;CV.surf={top:a,bottom:null};cvWallsDraw()})()""")
            pg.select_option("#cvFollow", mode)
            tool("select")
            click(192, 128)
            drag((192, 192), (224, 224))
            time.sleep(1.5)
            return pg.evaluate("""(()=>{const a=CV.walls.strips['0'],t=CV.surf.top;let sx=0,n=0;
              if(t)for(let i=0;i<t.length;i++)if(t[i]>0.3){sx+=i%CV.res;n++}
              return [a?a.filter(v=>v!=null).length:0, t?Math.round(sx/Math.max(1,n)):null, CV.pieces[0].x1]})()""")
        out["follow_keep"] = disc_setup("keep")
        out["follow_stretch"] = disc_setup("stretch")
        out["follow_clear"] = disc_setup("clear")
        pg.select_option("#cvFollow", "stretch")
        # step 2: Cut by border, a triangle cut by a circle
        pg.click("#cvClear")
        tool("circle")
        drag((28, 28), (228, 228))
        tool("tri")
        drag((100, 60), (250, 200))
        tool("select")
        click(240, 200)
        out["cut_sel"] = pg.evaluate("(CV.pieces.find(p=>p.id===CV.sel)||{}).kind")
        pg.click("#cvCut")
        click(28, 128)
        out["cut_stage"] = pg.evaluate("CV.cut&&CV.cut.stage")
        if os.environ.get("SHOTS"):
            pg.query_selector("#cvCanvas").screenshot(path=os.path.join(os.environ["SHOTS"], "canvas_cut.png"))
        click(150, 150)
        out["cut"] = pg.evaluate("""(()=>{const p=CV.pieces[1],R=CV.res;let far=0,n=0;
          for(let j=0;j<R*R;j++)if(p.mask&&p.mask[j]){n++;const d=Math.hypot(j%R+.5-128,((j/R)|0)+.5-128);if(d>102)far++}
          return [p.kind,n,far,CV.cut]})()""")
        pg.click("#cvUndo")
        out["cut_undo"] = pg.evaluate("CV.pieces[1].kind")
        pg.click("#cvUndo")
        pg.click("#cvUndo")
        try:
            pg.query_selector("#cvCanvas").scroll_into_view_if_needed()
            shots = os.environ.get("SHOTS")
            if shots:
                pg.query_selector("#cvCanvas").screenshot(path=os.path.join(shots, "canvas_draw.png"))
                pg.query_selector("#cvWalls").screenshot(path=os.path.join(shots, "canvas_walls.png"))
        except Exception as ex:
            out["errors"].append("shot: %s" % ex)
        b.close()


th = threading.Thread(target=browse)
th.start()
while th.is_alive():
    link.pump()
    time.sleep(0.02)
core.stop()

check(out.get("circles") == ["circle", "circle"], "dragging with Circle makes two circle pieces (%s)" % out.get("circles"))
check("isn't closed" in out.get("open_msg", ""), "Fill Space outside every outline says the area isn't closed")
check(out.get("after_fill") == ["circle", "circle", "fill"], "Fill Space between the circles adds a filled piece")
check(out.get("hole_px") == 0 and (out.get("ring_px") or 0) > 20000, "only the ring is filled, not the hole (%s px)" % out.get("ring_px"))
check(out.get("after_erase") == 2 and out.get("after_undo") == 3, "Erase Space empties it, Undo brings it back")
check(out.get("picked") == "Circle 2" and out.get("moved") == 108 and out.get("unmoved") == 88,
      "Select picks a circle by its line, dragging moves it, Undo puts it back (%s, %s, %s)" % (out.get("picked"), out.get("moved"), out.get("unmoved")))
check((out.get("names") or [""])[-1] == "donut body", "a piece can be renamed in the list")
check(out.get("fill_followed") == [0, 1] and out.get("fill_back") == 0,
      "moving the inner circle moves the hole with it, and Undo puts it back (%s, %s)" % (out.get("fill_followed"), out.get("fill_back")))
check(out.get("open_flag") == [True, True], "deleting a fill's outline keeps the fill and marks it 'outline open' (%s)" % out.get("open_flag"))
check("1 outline with 1 hole" in out.get("build_info", ""), "Build mesh makes the donut in Blender: " + out.get("build_info", ""))
check(out.get("outline") == [1, 1], "the page gets the outline from Blender: one outer outline and one hole (%s)" % out.get("outline"))
check(out.get("sides") == ["back", "front", "left", "right"], "clicking the cube's faces, turning it to reach the far ones, picks all four sides (%s)" % out.get("sides"))
st = out.get("strip") or [0, 0, 0]
check(st[0] > 450 and st[1] > 0.7 and st[2] < 0.3, "drawing across the strip sets a wavy height all the way round (%s)" % st)
ob = bpy.data.objects.get("top-down donut")
check(ob is not None and "with walls" in out.get("wall_info", ""), "Build mesh with sides picked builds walls: " + out.get("wall_info", ""))
if ob is not None:
    ok, vol = solid_check(ob)
    zs = [v.co.z for v in ob.data.vertices]
    check(ok and max(zs) > 1.0, "the donut is a closed solid, its walls up to %.2f m (strip top 1.5 m)" % max(zs))
check("top-down donut" in (out.get("load_opts") or []), "the built canvas appears in Load a canvas")
check(out.get("cleared") == 0 and out.get("loaded") == out.get("names") and out.get("loaded_px") == out.get("ring_px"),
      "Load brings back every piece, the fill included")
check(out.get("loop_opts") == ["0", "h0"], "the strip picker offers the outer wall and the wall round the hole (%s)" % out.get("loop_opts"))
hs = out.get("hole_strip") or [0, 0]
check(hs[0] > 450 and hs[1] > 0.8, "drawing on the hole's strip sets its own heights (%s)" % hs)
ob = bpy.data.objects.get("top-down donut")
if ob is not None:
    # (read at the end of the run: by then the page has also curved this wall, so its rim sits up to 0.15 m out from the hole)
    inner = [v.co.z for v in ob.data.vertices if v.co.z > 0.01 and math.hypot(v.co.x, v.co.y) < 40 / 128 + 0.17]
    check(inner and abs(max(inner) - 1.35) < 0.03 and solid_check(ob)[0], "Build gives the hole's wall its drawn height (%.2f m), closed" % max(inner or [0]))
check(out.get("prof") == [0, 1], "Round top sets a profile from straight at the bottom to fully in at the top (%s)" % out.get("prof"))
check("built 'top-down donut'" in out.get("curved_info", ""), "the curved donut builds: " + out.get("curved_info", "")[:90])
check("from 0.30" in out.get("surf_info0", "") or "flat at" in out.get("surf_info0", "") or " to " in out.get("surf_info0", ""),
      "the height map view shows the top's heights before painting: " + out.get("surf_info0", ""))
pt = out.get("painted") or [0, 0]
check(pt[0] > 100 and pt[1] > 0.1, "Raise paints the top (%s): %s" % (pt, out.get("surf_info1")))
ob = bpy.data.objects.get("top-down donut")
if ob is not None:
    zs = [v.co.z for v in ob.data.vertices]
    check(solid_check(ob)[0] and min(zs) < -0.001, "the painted donut builds closed, its bottom pushed down (lowest %.3f m): %s" % (min(zs), out.get("surf_build", "")))
sl = out.get("surf_loaded") or [0, 0]
check(sl[0] > 100 and sl[1] > 10, "Load brings back both painted surfaces (%s)" % sl)
mo = out.get("model") or [None, 0, False, 0]
check(mo[0] == "Ball" and abs(mo[1] - 2.2) < 0.01 and mo[2] and mo[3] == 256,
      "Use it on the sphere loads its view as the background and sets the canvas to fit it (%s)" % mo)
pl = bpy.data.objects.get("ball plate")
if pl is not None:
    dist = [math.dist(v.co, (0.5, 0, 0)) for v in pl.data.vertices]
    check("on Ball" in out.get("model_build", "") and min(dist) > 0.99 and solid_check(pl)[0],
          "Build in the page puts the disc onto the sphere (%.3f to %.3f m from its centre): %s" % (min(dist), max(dist), out.get("model_build", "")[:80]))
else:
    check(False, "Build in the page puts the disc onto the sphere: " + out.get("model_build", ""))
check(out.get("model_off") == [None, False], "Stop goes back to a plain canvas")
fk, fs, fc = out.get("follow_keep") or [0, 0, 0], out.get("follow_stretch") or [0, 0, 0], out.get("follow_clear") or [1, 1, 0]
check(fk[2] > 200 and 350 < fk[0] < 450 and fk[1] == 150,
      "Keep their size: a bigger circle leaves blank wall at the end of the strip (%d of 512 drawn) and the painting in place (x %s)" % (fk[0], fk[1]))
check(fs[0] == 512 and fs[1] is not None and 165 <= fs[1] <= 178,
      "Stretch to fit: the strip still covers the whole wall and the painted spot moves with the shape (x %s, about 171)" % fs[1])
check(fc[0] == 0 and fc[1] is None, "Clear them: the strip and the painting are cleared (%s)" % fc[:2])
check(out.get("cut_sel") == "tri" and out.get("cut_stage") == "keep", "select a triangle, Cut by border, click the circle: the halves are shown (%s, %s)" % (out.get("cut_sel"), out.get("cut_stage")))
c = out.get("cut") or [None, 0, 1, 1]
check(c[0] == "cut" and c[1] > 50 and c[2] == 0 and not c[3], "clicking inside keeps only the part inside the circle (%s)" % c)
check(out.get("cut_undo") == "tri", "Undo brings the whole triangle back")
lw = out.get("loaded_walls") or [0, 0, 0]
check(lw[0] > 450 and lw[1] == 4 and lw[2] == 1.5, "Load brings back the picked sides, the strip and the strip top (%s)" % lw)
check(not out["errors"], "no page errors: %s" % out["errors"][:3])
print("FAILS %d" % len(fails))
sys.exit(1 if fails else 0)
