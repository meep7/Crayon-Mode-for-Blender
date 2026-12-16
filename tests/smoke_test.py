"""Smoke test: builds the Deosin, starts Crayon Mode and runs every main command through the page's own HTTP API.

Needs Blender's Python module, no Blender window:  pip install bpy==5.3.1 numpy   (bpy needs the matching Python, 3.13 for 5.3)
Run from the repo:  python tests/smoke_test.py      Prints OK / ERR per command and "FAILS 0" when everything works."""
import json, os, shutil, sys, tempfile, threading, time, traceback, urllib.request, warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDONS = tempfile.mkdtemp()
shutil.copytree(REPO, os.path.join(ADDONS, "crayon_mode"), ignore=shutil.ignore_patterns(".git", "dist", "__pycache__"))
import bpy  # noqa: E402
warnings.simplefilter("default")
sys.path.insert(0, ADDONS)
# build the Deosin
with open(os.path.join(REPO, "extras", "deosin_build_blender.py")) as f:
    src = f.read()
try:
    exec(compile(src, "deosin_build", "exec"), {"__name__": "__main__"})
    print("BUILD ok:", [o.name for o in bpy.data.objects])
except Exception:
    traceback.print_exc(); print("BUILD FAILED")
import crayon_mode
crayon_mode.register()
print("REGISTER ok")
from crayon_mode import core
core.start(open_browser=False)
link = core.current()
base = "http://127.0.0.1:%d" % link.port
stop = False
def http(method, path, body=None):
    req = urllib.request.Request(base + path + ("&" if "?" in path else "?") + "t=" + link.token, method=method,
        data=None if body is None else json.dumps(body).encode(), headers={"X-Token": link.token, "Content-Type": "application/json", "Origin": base})
    out = {}
    def go():
        try:
            with urllib.request.urlopen(req, timeout=60) as r: out["d"] = r.read()
        except Exception as ex: out["e"] = ex
    th = threading.Thread(target=go); th.start()
    while th.is_alive():
        link.pump(); time.sleep(0.01)
    if "e" in out: raise out["e"]
    return out["d"]
fails = []
def op(_n, **kw):
    name = _n
    try:
        r = json.loads(http("POST", "/api/cmd", dict(kw, op=name)))
        ok = r.get("ok")
        print(("OK  " if ok else "ERR ") + name, "->", str(r.get("message"))[:110])
        if not ok: fails.append((name, r.get("message")))
    except Exception as ex:
        print("EXC", name, ex); fails.append((name, str(ex)))
st0 = json.loads(http("GET", "/api/state"))
print(("OK  " if st0.get("loaded") is False and len(http("GET", "/api/mesh")) == 8 else "ERR ") + "starts with no mesh loaded")
if st0.get("loaded") is not False:
    fails.append(("starts unloaded", st0.get("status")))
op("load")
link.pump()
print("state bytes", len(http("GET", "/api/state")), "mesh bytes", len(http("GET", "/api/mesh")))
st = json.loads(http("GET", "/api/state"))
groups = [g for g in (st.get("groups") or []) if isinstance(g, str)][:2] or ["spine"]
op("create_sliders"); op("set", name="dz_chest_size", value=1.3); op("reset")
op("gs_add", groups=groups[:1], pivot="center"); op("gs_reset")
op("cm_template"); op("cm_starter", name="Deosin (21-bone rig)"); op("cm_build"); op("cm_set", group="fat", mult=1.4); op("cm_relief_build"); op("cm_reset")
for p in ["T-pose", "Arms up", "Idle"]: op("pose_preset", name=p)
op("pose_bone", bone="upper_arm.L", i=0, value=20, mirror=True)
op("mypose_save", name="t1"); op("mypose_load", name="t1"); op("pose_bake", name="t1", what="pose", speed=1, assign=False); op("mypose_delete", name="t1")
op("pose_play", name="Walk", speed=1); op("pose_reset")
op("preset_save", name="a"); op("preset_save", name="b"); op("preset_morph", a="a", b="b", t=0.5); op("preset_variant", a="a", b="b", seed=3, spread=0.2)
op("wt_check"); op("wt_overlay", mode="stretch"); op("wt_normalize"); op("wt_limit", max=4); op("wt_fix_unweighted"); op("wt_smooth", iterations=2, strength=0.5)
op("sym_axis", axis="x"); op("measure", live=False); op("view_snapshot")
op("reload_tools")
names = [x.get("id") for x in json.loads(http("GET", "/api/state")).get("tools", [])]
print(("OK  " if "shape_reduce" in names else "ERR ") + "Shape Reduce card listed after reloading tools")
if "shape_reduce" not in names:
    fails.append(("shape_reduce card", names))
link.pump()
print("FAILS", len(fails))
for f in fails: print(" ", f)
# opening a file keeps the same server and page address, and lets go of the mesh
tok, port = link.token, link.port
bpy.ops.wm.read_homefile(use_empty=True)
for _ in range(5):
    link.pump()
lk = core.current()
same = lk is link and lk.token == tok and lk.port == port and lk.running
print(("OK  " if same else "ERR ") + "after opening a file the same server and page address are kept")
print(("OK  " if not core.LOADED["on"] else "ERR ") + "after opening a file no mesh is loaded")
if not same or core.LOADED["on"]:
    fails.append(("file load keeps the link", same, core.LOADED["on"]))
core.stop(); crayon_mode.unregister(); print("UNREGISTER ok")
sys.exit(1 if fails else 0)
