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
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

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

        def at(gx, gy):
            return bb["x"] + gx / R * bb["width"], bb["y"] + gy / R * bb["height"]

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
        pg.click("#cvBuild")
        time.sleep(3)
        out["build_info"] = pg.inner_text("#cvInfo")
        time.sleep(1)
        out["load_opts"] = pg.evaluate("[...$('cvLoad').options].map(o=>o.value)")
        pg.click("#cvClear")
        out["cleared"] = n()
        pg.select_option("#cvLoad", "top-down donut")
        pg.click("#cvLoadBtn")
        time.sleep(1.5)
        out["loaded"] = pg.evaluate("CV.pieces.map(p=>p.name)")
        out["loaded_px"] = pg.evaluate("cvSolid().reduce((a,b)=>a+b,0)")
        try:
            pg.query_selector("#cvCanvas").scroll_into_view_if_needed()
            shots = os.environ.get("SHOTS")
            if shots:
                pg.screenshot(path=os.path.join(shots, "canvas_draw.png"), clip={"x": bb["x"] - 20, "y": bb["y"] - 330,
                                                                                    "width": bb["width"] + 60, "height": bb["height"] + 520})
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
ob = bpy.data.objects.get("top-down donut")
check(ob is not None and "1 outline with 1 hole" in out.get("build_info", ""), "Build mesh makes the donut in Blender: " + out.get("build_info", ""))
if ob is not None:
    area = sum(p.area for p in ob.data.polygons)
    check(1.0 < area < 2.2 and all(abs(v.co.z) < 1e-6 for v in ob.data.vertices), "it lies flat on the top plane, about the right size (%.2f m2)" % area)
check("top-down donut" in (out.get("load_opts") or []), "the built canvas appears in Load a canvas")
check(out.get("cleared") == 0 and out.get("loaded") == out.get("names") and out.get("loaded_px") == out.get("ring_px"),
      "Load brings back every piece, the fill included")
check(not out["errors"], "no page errors: %s" % out["errors"][:3])
print("FAILS %d" % len(fails))
sys.exit(1 if fails else 0)
