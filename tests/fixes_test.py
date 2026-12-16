"""Phase 1 fixes 1-3 (pip install bpy==5.3.1 numpy): shared weight reads, the idle pump, and exact change detection.
Run from the repo:  python tests/fixes_test.py      Ends with "FAILS 0" when every check holds."""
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
from crayon_mode import core, detailmap as dm  # noqa: E402

fails = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def slow_group(ob, name, default=0.0):
    """the old per-vertex loop, as the reference"""
    g = ob.vertex_groups[name]
    w = np.full(len(ob.data.vertices), float(default))
    for v in ob.data.vertices:
        for ge in v.groups:
            if ge.group == g.index:
                w[v.index] = ge.weight
    return w


ob = bpy.data.objects["Deosin_Body"]
bpy.context.view_layer.objects.active = ob
core.load(ob.name)
core.CACHE.update()

# ---------------------------------------------------------------- 1. weights: same numbers, read once
names = [g.name for g in ob.vertex_groups][:12]
same = all(np.array_equal(core.group_weights(ob, n), slow_group(ob, n)) for n in names)
check(same, "group_weights matches the old per-vertex loop on %d groups" % len(names))
g = ob.vertex_groups.new(name="half_in")
g.add([0, 1, 2], 0.0, "REPLACE")                     # in the group at weight 0: must stay 0, not the default
g.add([3], 0.8, "REPLACE")
core.weights_changed()
d = core.group_weights(ob, "half_in", default=0.5)
check(d[0] == 0.0 and abs(d[3] - 0.8) < 1e-6 and d[10] == 0.5, "default applies only to points not in the group (0 stays 0)")
check(np.array_equal(d, slow_group(ob, "half_in", default=0.5)), "default-0.5 read matches the old loop exactly")
v0 = core.weights_version(ob)
t = time.time()
for _ in range(20):
    core.weight_table(ob)
check(time.time() - t < 0.05, "the table is not re-read while nothing changed (20 calls took %.3f s)" % (time.time() - t))
time.sleep(2.2)
W1 = core.weight_table(ob)
check(core._WT["W"] is W1 and core.weights_version(ob) == v0, "no re-read after 2 s with no change (the old safety net is gone)")
g.add([5], 0.3, "REPLACE")
core.weights_changed()
check(core.group_weights(ob, "half_in")[5] == np.float64(np.float32(0.3)) or abs(core.group_weights(ob, "half_in")[5] - 0.3) < 1e-6,
      "a weight set from Python shows after weights_changed()")
ob.vertex_groups.remove(g)
check(core.weight_table(ob).shape[1] == len(ob.vertex_groups), "removing a group re-reads the table (key changes)")

# ---------------------------------------------------------------- 2. the idle pump
link = core.Link()                                  # not started: no server, just the pump
link.running = True
core.CACHE.pending_read = None                      # the Load above is finished (a pending read keeps the pump busy, rightly)
link.last_ask = time.time() - 60
t = time.time()
r = link.pump()
check(r == core.IDLE_WAKE, "with no page for a minute the pump waits %s s (got %s)" % (core.IDLE_WAKE, r))
check(time.time() - t < 0.01, "an idle pump does no work (%.4f s)" % (time.time() - t))
link.last_ask = time.time()
r = link.pump()
check(r is not None and r < core.IDLE_WAKE, "with a page watching it is back to full speed (got %s)" % r)
link.last_ask = time.time() - 60
link.jobs.put(core.Job(lambda p: "ran", {}, "page_log"))
link.pump()
check(link.jobs.empty(), "a queued command still runs while idle")

# ---------------------------------------------------------------- 3. exact change detection
core.CACHE.update()
sig0 = core.CACHE.sig
me = ob.data
co = np.empty(len(me.vertices) * 3)
me.vertices.foreach_get("co", co)
co = co.reshape(-1, 3)
co[100, 0] += 0.1
co[200, 0] -= 0.1                                   # the coordinate sum does not change
me.vertices.foreach_set("co", co.ravel())
me.update()
core.EVENTS["n"] += 1
core.CACHE.update()
check(core.CACHE.sig != sig0, "moving one point +0.1 and another -0.1 is seen as a change")
co[100, 0] -= 0.1
co[200, 0] += 0.1
me.vertices.foreach_set("co", co.ravel())
me.update()
core.EVENTS["n"] += 1
core.CACHE.update()
check(core.CACHE.sig == sig0, "putting them back gives the original fingerprint")

print("FAILS %d" % len(fails))
