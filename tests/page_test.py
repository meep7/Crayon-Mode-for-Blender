"""Runs Crayon Mode in Blender's Python module and opens the real page in headless Chrome: starts with nothing loaded, Load, a failing
command, Unload. Fails if the page ever says Blender is not answering, if a panel breaks, or if the Terminal misses the failure.
Needs: pip install bpy==5.3.1 numpy playwright, and Chrome (CHROME env var, default /usr/bin/google-chrome).
Run from the repo:  python tests/page_test.py        (add a number, e.g. 3, to load a subdivided ~850k-vertex Deosin instead)"""
import os
import sys, shutil, tempfile, threading, time, asyncio
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIG = sys.argv[1] if len(sys.argv) > 1 else None
A = tempfile.mkdtemp(); shutil.copytree(REPO, A + "/crayon_mode", ignore=shutil.ignore_patterns(".git", "tests", "dist")); sys.path.insert(0, A)
import bpy
with open(REPO + "/extras/deosin_build_blender.py") as f:
    exec(compile(f.read(), "b", "exec"), {"__name__": "__main__"})
if BIG:
    ob = bpy.data.objects["Deosin_Body"]; bpy.context.view_layer.objects.active = ob
    m = ob.modifiers.new("sub", "SUBSURF"); m.levels = int(BIG)
    with bpy.context.temp_override(object=ob): bpy.ops.object.modifier_apply(modifier="sub")
    s = ob.modifiers.new("view_sub", "SUBSURF"); s.levels = 1
    rig = bpy.data.objects["Deosin_Rig"]; rig.pose.bones[3].rotation_mode = "XYZ"; rig.pose.bones[3].rotation_euler[0] = 0.4
import crayon_mode; crayon_mode.register()
from crayon_mode import core
core.start(open_browser=False); link = core.current()
url = "http://127.0.0.1:%d/?t=%s" % (link.port, link.token)
out = {"errors": [], "status": []}
def browse():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"), args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page()
        pg.on("pageerror", lambda e: out["errors"].append("pageerror: " + str(e)))
        pg.on("console", lambda m: out["errors"].append("console %s: %s" % (m.type, m.text)) if m.type in ("error", "warning") else None)
        pg.goto(url)
        for step in out["plan"]:
            time.sleep(step[1])
            if step[0] == "click":
                try:
                    pg.click(step[2], timeout=5000)
                except Exception as ex:
                    out["errors"].append("pageerror: could not click %s (%s)" % (step[2], str(ex).splitlines()[0]))
            if step[0] == "js":
                pg.evaluate(step[2])
            if step[0] == "sample":                 # watch the progress bar for a while
                end = time.time() + step[2]
                while time.time() < end:
                    vis = pg.is_visible("#prog")
                    out.setdefault("bar", []).append((vis, pg.inner_text("#progPct") if vis else "", pg.inner_text("#progText") if vis else "",
                                                      pg.inner_text("#stat")))
                    time.sleep(0.3)
            if step[0] == "shot":                   # a screenshot of the side panel part (for a person to look at)
                try:
                    el = pg.query_selector(step[2])
                    el.scroll_into_view_if_needed()
                    el.screenshot(path=os.path.join(os.environ.get("SHOTS", tempfile.gettempdir()), step[3]))
                except Exception as ex:
                    out["errors"].append("console warning: screenshot %s failed: %s" % (step[3], ex))
            if step[0] == "srclick":                # click the middle of the Shape Reduce chart
                el = pg.query_selector("#srChart svg")
                out["chart"] = el is not None
                if el:
                    bb = el.bounding_box()
                    pg.mouse.click(bb["x"] + bb["width"] * 0.6, bb["y"] + bb["height"] * 0.5)
            if step[0] == "keep":                   # a card keeps its settings when it is rebuilt (its options changed)
                out["kept"] = pg.evaluate("""()=>{const inp=$('t_shape_reduce_detail_strength');if(!inp)return 'no slider';
                  inp.value=0.35;inp.dispatchEvent(new Event('input',{bubbles:true}));
                  const list=JSON.parse(toolSig);list.forEach(x=>{if(x.id==='shape_reduce')x.params[0].options=x.params[0].options.concat(['made up group'])});
                  toolSig='';renderTools(list);return String(+$('t_shape_reduce_detail_strength').value)}""")
            if step[0] == "canvas":                 # a plain left click in the middle of the mirror
                box = pg.query_selector("canvas").bounding_box()
                pg.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] * 0.45)
            out["status"].append((step[0], pg.inner_text("#stat"), pg.get_attribute("#dot", "class")))
        out["term"] = pg.inner_text("#term")
        out["count"] = pg.inner_text("#termCount")
        b.close()
RUN = "()=>{api('run_tool',{id:'shape_reduce',values:{region:'Selected faces',analyse:true,symmetric:true,use_detail:false}});}"   # (don't wait for it)
if not BIG:
    for poly in bpy.data.objects["Deosin_Body"].data.polygons:
        poly.select = True
out["plan"] = [("look", 2.0), ("click", 0.5, "#loadBtn"), ("look", 12.0), ("look", 4.0)] if BIG else [
               ("look", 2.0), ("click", 0.5, "#loadBtn"), ("look", 2.0),
               ("js", 0.2, RUN), ("sample", 0.0, 5.0), ("shot", 0.0, "#prog", "progress.png"), ("shot", 0.0, "#tools", "tool_icons.png"), ("shot", 0.0, "#side", "panel_icons.png"), ("sample", 0.0, 30.0), ("look", 1.0),
               ("shot", 0.5, "#srChart", "chart.png"), ("srclick", 0.2), ("look", 2.0), ("shot", 0.5, "#srChart", "chart_picked.png"),
               ("js", 0.2, RUN), ("sample", 0.0, 2.0), ("click", 0.1, "#progCancel"), ("sample", 0.0, 2.0),("look", 2.0), ("click", 0.5, "#loadBtn"), ("look", 3.0), ("js", 0.2, "api('set',{name:'nope',value:1})"), ("look", 1.5),
               ("click", 0.3, "#dmPlace"), ("canvas", 0.5), ("look", 2.5),
               ("keep", 0.3),
               ("click", 0.5, "#unloadBtn"), ("look", 2.0)]
th = threading.Thread(target=browse); th.start()
while th.is_alive():
    link.pump(); time.sleep(0.02)
for s in out["status"]: print("STATUS", s)
print("TERMINAL (%s problems):" % out.get("count")); print(out.get("term", ""))
seen = set()
for e in out["errors"]:
    if e not in seen: seen.add(e); print(e[:300])
core.stop()
bar = out.get("bar", [])
shown = [b for b in bar if b[0]]
pcts = sorted({int(b[1].rstrip("%")) for b in shown if b[1].endswith("%")})
print("progress bar: shown in %d of %d samples; percentages seen: %s" % (len(shown), len(bar), pcts[:3] + ["..."] + pcts[-3:] if len(pcts) > 6 else pcts))
for b in shown[::max(1, len(shown) // 6)]:
    print("   bar:", b[1], "|", b[2][:70])
fails = [s for s in out["status"] if "not answering" in s[1] or "page problem" in s[1]]
fails += ["page said not answering during a long task: " + b[3] for b in bar if "not answering" in b[3]][:1]
if not BIG and len(pcts) < 4:
    fails.append("the progress bar did not move through several percentages (%s)" % pcts)
if not BIG and str(out.get("kept")) != "0.35":
    fails.append("a rebuilt tool card lost its setting (slider came back as %s, not 0.35)" % out.get("kept"))
if not BIG and not out.get("chart"):
    fails.append("the Shape Reduce chart did not appear after Analyse")
if not BIG and "Shape Reduce: preview: preview:" not in out.get("term", ""):
    fails.append("clicking the chart did not preview a point")
if not BIG and "cancelled after" not in out.get("term", ""):
    fails.append("Cancel did not stop the second run")
fails += [e for e in out["errors"] if e.startswith("pageerror")]
if not BIG and "set failed: no such slider" not in out.get("term", ""):
    fails.append("the Terminal did not show the failed command")
if not BIG and "detail map: added point 1" not in out.get("term", ""):
    fails.append("clicking the mirror in Place points mode did not add a detail point")
print("FAILS", len(fails))
for f in fails: print("  ", f)
sys.exit(1 if fails else 0)
