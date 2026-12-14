"""Detail map: which areas of the mesh deserve the most detail (1 = most, 0 = least, 0.5 = normal).

Made with DETAIL POINTS: each has a detail value, a radius and a hardness. Inside its radius the point's detail fades from full at the
centre to the base level at the edge. Distance is measured along the surface (over the mesh's edges), so a point on the hand does not
leak onto the thigh it hangs next to.
  overlapping       where circles overlap their effects add up (capped), so the space between two eye points is the most detailed
  non-overlapping   each spot takes only the effect of the closest point (closest relative to each point's radius)
A touch-up can be painted in Blender on the vertex group `crayon_detail_paint`: where painted, 0.5 changes nothing, 1 adds 0.5, 0 takes 0.5 away.
The result is written to the vertex group `crayon_detail`, which Shape Reduce (and later tools) read.
Plan: claude/crayon_topology_plan.md in the Purgatory Project.
"""

import heapq
import json

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from . import core
from .core import EXTRA_OVERLAYS, EXTRA_STATE, OPS, OVERLAY, body, need_body

PROP = "crayon_detail"          # settings and points, JSON, on the object
GROUP = "crayon_detail"         # the result, a vertex group every tool reads
PAINT = "crayon_detail_paint"   # optional painted touch-up
DEFAULTS = {"base": 0.5, "mode": "overlap", "mirror": True, "points": [], "next": 1}
CACHE = {"key": None, "vals": None, "graph": None, "graph_key": None, "kd": None}


# ------------------------------------------------------------------ settings on the object
def settings(ob):
    try:
        s = json.loads(ob.get(PROP, "") or "{}")
    except Exception:
        s = {}
    out = dict(DEFAULTS)
    out.update(s)
    out["points"] = [dict(p) for p in out.get("points", [])]
    return out


def save(ob, s):
    ob[PROP] = json.dumps(s)
    CACHE["key"] = None


def _size(ob):
    """the model's height (its largest side), for default radii"""
    d = ob.dimensions
    return max(d.x, d.y, d.z) or 1.0


def _axis(ob):
    """the mirror axis Crayon's symmetry tool uses (0 = X, 1 = Y), in the object's own space"""
    try:
        from . import symmetry
        me = ob.data
        P = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", P)
        return symmetry.pick_axis(P.reshape(-1, 3))
    except Exception:
        return 1


# ------------------------------------------------------------------ distances along the surface
def _graph(ob):
    """the mesh as (neighbour list, edge length) arrays: CSR form, rebuilt when the topology or shape changes"""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    key = (ob.name, n, len(me.edges), core.topology_sig(me), round(float(co.sum()), 5))
    if CACHE["graph_key"] != key:
        e = np.empty(len(me.edges) * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", e)
        e = e.reshape(-1, 2)
        a = np.concatenate([e[:, 0], e[:, 1]])
        b = np.concatenate([e[:, 1], e[:, 0]])
        order = np.argsort(a, kind="stable")
        a, b = a[order], b[order]
        start = np.searchsorted(a, np.arange(n + 1))
        ln = np.linalg.norm(co[a] - co[b], axis=1)
        kd = KDTree(n)
        for i in range(n):
            kd.insert(co[i], i)
        kd.balance()
        CACHE.update(graph=(start, b, ln, co), graph_key=key, kd=kd)
    return CACHE["graph"]


def _surface_dist(ob, centre, radius):
    """{vertex: distance along the surface} for every vertex within `radius` of the surface point nearest `centre` (object space)"""
    start, nb, ln, co = _graph(ob)
    _c, i0, d0 = CACHE["kd"].find(centre)
    if i0 is None:
        return {}
    dist = {i0: float(d0)}
    heap = [(float(d0), i0)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist.get(v, 1e30) or d > radius:
            continue
        for k in range(start[v], start[v + 1]):
            w = int(nb[k])
            nd = d + ln[k]
            if nd <= radius and nd < dist.get(w, 1e30):
                dist[w] = nd
                heapq.heappush(heap, (nd, w))
    return dist


def _fade(t, hard):
    """1 inside the hard core, then a smooth fall to 0 at the edge (t = distance / radius)"""
    if t <= hard:
        return 1.0
    x = min(max((t - hard) / max(1.0 - hard, 1e-6), 0.0), 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def values(ob, s=None):
    """the detail value (0..1) of every vertex"""
    s = s or settings(ob)
    me = ob.data
    n = len(me.vertices)
    key = (ob.name, n, json.dumps(s, sort_keys=True), _paint_sig(ob), CACHE["graph_key"])
    if CACHE["key"] == key and CACHE["vals"] is not None:
        return CACHE["vals"]
    base = float(s["base"])
    vals = np.full(n, base)
    pts = [p for p in s["points"] if not p.get("hidden")]
    if s["mode"] == "overlap":
        add = np.zeros(n)
        for p in pts:
            r = max(float(p["radius"]), 1e-6)
            for v, d in _surface_dist(ob, Vector(p["co"]), r).items():
                add[v] += (float(p["detail"]) - base) * _fade(d / r, float(p.get("hardness", 0.3)))
        vals = vals + add
    else:
        best = np.full(n, np.inf)
        for p in pts:
            r = max(float(p["radius"]), 1e-6)
            for v, d in _surface_dist(ob, Vector(p["co"]), r).items():
                t = d / r
                if t < best[v]:
                    best[v] = t
                    vals[v] = base + (float(p["detail"]) - base) * _fade(t, float(p.get("hardness", 0.3)))
    pg = ob.vertex_groups.get(PAINT)
    if pg is not None:
        gi = pg.index
        for v in me.vertices:
            for g in v.groups:
                if g.group == gi:
                    vals[v.index] += g.weight - 0.5
    vals = np.clip(vals, 0.0, 1.0)
    CACHE.update(key=key, vals=vals)
    return vals


def _paint_sig(ob):
    pg = ob.vertex_groups.get(PAINT)
    return None if pg is None else (pg.index, core.weights_version(ob))


def write_group(ob, vals=None):
    """put the map into the vertex group `crayon_detail` (101 steps, so big meshes are quick)"""
    vals = values(ob) if vals is None else vals
    vg = ob.vertex_groups.get(GROUP) or ob.vertex_groups.new(name=GROUP)
    q = np.round(vals * 100).astype(int)
    for level in np.unique(q):
        idx = np.nonzero(q == level)[0].tolist()
        vg.add(idx, float(level) / 100.0, "REPLACE")
    core.weights_changed()
    return vg


def read(ob):
    """the detail value per vertex as the other tools see it: the vertex group, or None when there is no map"""
    vg = ob.vertex_groups.get(GROUP)
    if vg is None:
        return None
    n = len(ob.data.vertices)
    d = np.full(n, 0.5)
    gi = vg.index
    for v in ob.data.vertices:
        for g in v.groups:
            if g.group == gi:
                d[v.index] = g.weight
    return d


def factor(d, strength=1.0):
    """how far the surface may move at detail d, as a multiple of the tool's margin: 4x looser at 0, 1x at 0.5, 4x stricter at 1"""
    return np.power(4.0, (1.0 - 2.0 * np.asarray(d, dtype=float)) * float(strength))


# ------------------------------------------------------------------ commands
def _update(ob, s, msg, quiet=False):
    save(ob, s)
    vals = values(ob, s)
    write_group(ob, vals)
    OVERLAY["mode"] = "detail"
    if not quiet:                       # (slider drags would flood the Terminal)
        core.log("detail map: %s (%d points, %s; values %.2f-%.2f)" % (msg, len(s["points"]), s["mode"], vals.min(), vals.max()), "info")
    return msg


def _find(s, pid):
    for p in s["points"]:
        if p["id"] == pid:
            return p
    raise RuntimeError("no detail point %s" % pid)


def _mirror_co(ob, co):
    c = list(co)
    c[_axis(ob)] *= -1.0
    return c


def op_add(p):
    ob = need_body()
    s = settings(ob)
    if p.get("co") is not None:                         # a point clicked on the mirror (world space)
        co = ob.matrix_world.inverted() @ Vector(p["co"])
    else:                                               # Blender's 3D cursor
        co = ob.matrix_world.inverted() @ bpy.context.scene.cursor.location
    _graph(ob)
    near, _i, dist = CACHE["kd"].find(co)
    if dist is not None and dist > 0.25 * _size(ob):
        raise RuntimeError("that point is far from the mesh: put Blender's 3D cursor on the surface (or click the mirror)")
    co = list(near)                                      # on the surface
    pt = {"id": s["next"], "name": p.get("name") or "point %d" % s["next"], "co": co,
          "detail": float(p.get("detail", 0.9)), "radius": float(p.get("radius", 0.05 * _size(ob))), "hardness": float(p.get("hardness", 0.3))}
    s["next"] += 1
    s["points"].append(pt)
    msg = "added %s" % pt["name"]
    if s.get("mirror") and p.get("mirror", True):
        mc = _mirror_co(ob, co)
        if np.linalg.norm(np.array(mc) - np.array(co)) > 0.01 * _size(ob):   # not on the middle line
            tw = dict(pt, id=s["next"], name=pt["name"] + " (mirror)", co=list(CACHE["kd"].find(Vector(mc))[0]), twin=pt["id"])
            pt["twin"] = tw["id"]
            s["next"] += 1
            s["points"].append(tw)
            msg += " and its mirror"
    return _update(ob, s, msg)


def op_set(p):
    ob = need_body()
    s = settings(ob)
    pt = _find(s, int(p["id"]))
    fields = {k: p[k] for k in ("detail", "radius", "hardness", "name", "hidden") if k in p}
    pt.update(fields)
    if pt.get("twin") and p.get("linked", True):
        tw = next((q for q in s["points"] if q["id"] == pt["twin"]), None)
        if tw is not None:
            tw.update({k: v for k, v in fields.items() if k != "name"})
    return _update(ob, s, "%s: %s" % (pt["name"], ", ".join("%s %s" % kv for kv in fields.items())), quiet=True)


def op_delete(p):
    ob = need_body()
    s = settings(ob)
    pt = _find(s, int(p["id"]))
    gone = {pt["id"]}
    if pt.get("twin") and p.get("linked", True):
        gone.add(pt["twin"])
    s["points"] = [q for q in s["points"] if q["id"] not in gone]
    for q in s["points"]:
        if q.get("twin") in gone:
            q.pop("twin", None)
    return _update(ob, s, "removed %s" % pt["name"])


def op_settings(p):
    ob = need_body()
    s = settings(ob)
    if "base" in p:
        s["base"] = min(max(float(p["base"]), 0.0), 1.0)
    if p.get("mode") in ("overlap", "nearest"):
        s["mode"] = p["mode"]
    if "mirror" in p:
        s["mirror"] = bool(p["mirror"])
    return _update(ob, s, "base %.0f%%, %s" % (s["base"] * 100, "overlapping" if s["mode"] == "overlap" else "non-overlapping"), quiet="base" in p)


def op_clear(_p=None):
    ob = need_body()
    s = settings(ob)
    s["points"] = []
    return _update(ob, s, "all points removed")


def op_show(_p=None):
    ob = need_body()
    write_group(ob)
    OVERLAY["mode"] = "detail"
    return "showing the detail map (blue = least, red = most)"


def op_paint(_p=None):
    """switch Blender to Weight Paint on the touch-up group"""
    ob = need_body()
    vg = ob.vertex_groups.get(PAINT) or ob.vertex_groups.new(name=PAINT)
    ob.vertex_groups.active_index = vg.index
    bpy.context.view_layer.objects.active = ob
    try:
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    except Exception as ex:
        return "touch-up group %s is ready; switch to Weight Paint in Blender (%s)" % (PAINT, ex)
    return "Weight Paint on %s: 0.5 changes nothing, 1 adds detail, 0 takes it away. Press Show map to see the result" % PAINT


# ------------------------------------------------------------------ overlay and page state
def _heat(ob, rest, posed, tris):
    if len(rest) != len(ob.data.vertices):
        return np.zeros(len(rest))
    try:
        return values(ob)
    except Exception:
        return np.zeros(len(rest))


def _state():
    ob = body()
    if ob is None:
        return {"loaded": False, "points": [], "base": 0.5, "mode": "overlap", "mirror": True}
    s = settings(ob)
    M = ob.matrix_world
    pts = []
    for p in s["points"]:
        w = M @ Vector(p["co"])
        pts.append(dict(p, world=[w.x, w.y, w.z]))
    sug = []
    for q in SUG.get("points", []):
        for c in [q["co"]] + ([q["mirror_co"]] if "mirror_co" in q else []):
            w = M @ Vector(c)
            sug.append([w.x, w.y, w.z])
    return {"loaded": True, "points": pts, "suggest": sug, "base": s["base"], "mode": s["mode"], "mirror": s.get("mirror", True),
            "size": _size(ob), "has_paint": ob.vertex_groups.get(PAINT) is not None, "has_map": ob.vertex_groups.get(GROUP) is not None}


EXTRA_OVERLAYS["detail"] = {"build": _heat, "label": lambda: "detail map: blue = least detail, red = most"}
EXTRA_STATE["detail"] = _state
OPS.update({"dm_add": op_add, "dm_set": op_set, "dm_delete": op_delete, "dm_settings": op_settings, "dm_clear": op_clear,
            "dm_show": op_show, "dm_paint": op_paint})
core.DRAG_OPS.update({"dm_set", "dm_settings"})

# ------------------------------------------------------------------ suggestions (step 3): points proposed from the shape, outline and joints
SUG = {"points": [], "score": None, "key": None}


def _norm(a):
    hi = float(np.percentile(a, 97)) if len(a) else 0.0
    return np.clip(a / hi, 0.0, 1.0) if hi > 0 else np.zeros_like(a)


def _smooth(a, start, nb, times=2):
    deg = np.maximum(np.diff(start), 1)
    for _ in range(times):
        s = np.add.reduceat(a[nb], start[:-1]) if len(nb) else np.zeros_like(a)
        s[np.diff(start) == 0] = 0
        a = 0.5 * a + 0.5 * s / deg
    return a


def sources(ob):
    """each source as a 0..1 value per vertex: curvature, silhouette, joints"""
    start, nb, ln, co = _graph(ob)
    n = len(co)
    deg = np.diff(start)
    safe = np.maximum(deg, 1)
    nbsum = np.add.reduceat(co[nb], start[:-1], axis=0) if len(nb) else np.zeros_like(co)
    nbsum[deg == 0] = 0
    lap = np.linalg.norm(co - nbsum / safe[:, None], axis=1)            # how far a point sits out of its neighbours' average
    el = np.add.reduceat(ln, start[:-1]) if len(ln) else np.zeros(n)
    el[deg == 0] = 0
    el = el / safe
    curv = np.where(el > 0, lap / np.maximum(el, 1e-12), 0.0)
    curv = _norm(_smooth(curv, start, nb))
    me = ob.data
    nrm = np.empty(n * 3)
    me.vertex_normals.foreach_get("vector", nrm)
    nrm = nrm.reshape(n, 3)
    up = int(np.argmax(np.ptp(co, axis=0)))                              # the tall axis; the outline is seen from the other two
    views = [a for a in range(3) if a != up]
    sil = np.zeros(n)
    for a in views:                                                      # facing sideways to a view = on its outline
        sil = np.maximum(sil, np.exp(-(nrm[:, a] / 0.18) ** 2))
    sil = _smooth(sil, start, nb, 1)
    joint = np.zeros(n)
    r = core.rig()
    if r is not None:
        W = core.weight_table(ob)
        gi = {g.name: g.index for g in ob.vertex_groups}
        for b in r.data.bones:
            if b.parent is None or b.name not in gi or b.parent.name not in gi:
                continue
            share = 2.0 * np.minimum(W[:, gi[b.name]], W[:, gi[b.parent.name]])          # shared between a bone and its parent
            joint = np.maximum(joint, share * share)                                     # squared: the middle of the bend, not the whole band
        joint = np.clip(_smooth(joint, start, nb, 1), 0.0, 1.0)
    return {"curvature": curv, "silhouette": sil, "joints": joint}


def _main_group(ob, v):
    gs = [(g.weight, ob.vertex_groups[g.group].name) for g in ob.data.vertices[int(v)].groups
          if not ob.vertex_groups[g.group].name.startswith("crayon_")]
    return max(gs)[1] if gs else ""


def suggest(ob, p):
    """score every point and place suggested detail points on the peaks (one side + mirrors when the mesh is symmetric)"""
    w = {"curvature": float(p.get("curvature", 1.0)), "silhouette": float(p.get("silhouette", 0.3)), "joints": float(p.get("joints", 0.6))}
    src = sources(ob)
    tot = sum(w.values()) or 1.0
    score = sum(src[k] * w[k] for k in w) / tot
    score = np.clip(score / max(float(np.percentile(score, 99.5)), 1e-9), 0.0, 1.0)
    start, nb, ln, co = _graph(ob)
    size = _size(ob)
    radius = float(p.get("size", 0.06)) * size
    count = int(p.get("count", 20))
    thr = float(p.get("threshold", 0.35))
    s = settings(ob)
    # one side of a symmetric mesh only (its mirrors are added as twins)
    sym = False
    try:
        from . import symmetry, symrepair
        ax = symmetry.pick_axis(co)
        mate, middle, _d = symrepair.pairs(co, ax, 0.002 * size)
        if (mate >= 0).mean() > 0.95 and s.get("mirror", True):
            sym = True
            ls = symmetry._left_sign(ob, co, ax)
    except Exception:
        sym = False
    allowed = np.ones(len(co), dtype=bool)
    if sym:
        allowed = (co[:, ax] * ls >= -0.002 * size)
    order = np.argsort(-score)
    taken = np.zeros(len(co), dtype=bool)
    pts = []
    total = 0                                                            # points including mirrors
    for v in order:
        if total >= count:
            break
        v = int(v)
        if score[v] < thr:
            break
        if taken[v] or not allowed[v]:
            continue
        for u in _surface_dist(ob, Vector(co[v]), radius * 0.9):
            taken[u] = True
        contrib = {k: src[k][v] * w[k] for k in w}
        why = max(contrib, key=contrib.get)
        grp = _main_group(ob, v)
        pt = {"co": list(map(float, co[v])), "detail": round(0.55 + 0.45 * float(score[v]), 2), "radius": radius, "hardness": 0.3,
              "name": "%s%s" % (why, (": " + grp) if grp else ""), "score": float(score[v])}
        if sym and abs(co[v, ax]) > 0.01 * size:
            mc = co[v].copy(); mc[ax] *= -1.0
            pt["mirror_co"] = list(CACHE["kd"].find(Vector(mc))[0])
        need = 2 if "mirror_co" in pt else 1
        if total + need > count:
            break
        total += need
        pts.append(pt)
    SUG.update(points=pts, score=score)
    return pts, score, sym


def op_suggest(p):
    ob = need_body()
    pts, score, sym = suggest(ob, p)
    mode = p.get("apply")
    n_all = sum(2 if "mirror_co" in q else 1 for q in pts)
    if not mode:
        OVERLAY["mode"] = "suggest"
        names = ", ".join(q["name"] for q in pts[:8]) + (" ..." if len(pts) > 8 else "")
        msg = "suggestions: %d points%s (%s). Yellow crosses on the mirror; press Add them or Replace with them" % (
            n_all, " (mirrored)" if sym else "", names or "none above the threshold: lower it or raise a source")
        core.log(msg, "info")
        return msg
    s = settings(ob)
    if mode == "replace":
        s["points"] = []
    for q in pts:
        pt = {"id": s["next"], "name": q["name"], "co": q["co"], "detail": q["detail"], "radius": q["radius"], "hardness": q["hardness"]}
        s["next"] += 1
        s["points"].append(pt)
        if "mirror_co" in q:
            tw = dict(pt, id=s["next"], name=q["name"] + " (mirror)", co=q["mirror_co"], twin=pt["id"])
            pt["twin"] = tw["id"]
            s["next"] += 1
            s["points"].append(tw)
    SUG.update(points=[], score=None)
    return _update(ob, s, "%s %d suggested points" % ("replaced the points with" if mode == "replace" else "added", n_all))


def _sug_heat(ob, rest, posed, tris):
    sc = SUG.get("score")
    return sc if (sc is not None and len(sc) == len(rest)) else np.zeros(len(rest))


EXTRA_OVERLAYS["suggest"] = {"build": _sug_heat, "label": lambda: "suggested detail: blue = little, red = a lot (yellow crosses: where points would go)"}
OPS["dm_suggest"] = op_suggest


def _on_unload():
    SUG.update(points=[], score=None)
    CACHE.update(key=None, vals=None, graph=None, graph_key=None, kd=None)


core.UNLOAD_HOOKS.append(_on_unload)
