"""Tidy (step 4 of claude/crayon_topology_plan.md): clean up a mesh's layout without changing its shape.

Check    counts triangles, quads and n-gons, poles (points where 3 or 5+ edges meet in quad areas), long thin faces, and how uneven
         the spacing is (spread of edge lengths); the "tidy" overlay shows where (red = pole, orange = thin face, then unevenness).
Relax    slides points along the surface towards their neighbours' average, then puts them back on the ORIGINAL surface, so the shape
         stays while the spacing evens out. Borders, sharp creases (over 30 degrees) and seams stay put; points on the middle line
         stay on it; the detail map makes high-detail areas move less; left and right stay matched on a symmetric mesh.
Quads    joins triangle pairs into quads (Blender's own join), respecting seams, sharp edges and UVs.
Undo     puts the mesh back as it was at Check.
Every step reports how far the surface moved (as a share of the part's size). Refuses while the mesh has shape keys.
"""
import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import core
from .core import OPS, OVERLAY, EXTRA_OVERLAYS, need_body
from .core import set_mode

S = {}          # from Check: the original mesh copy, the part, the original surface, the report
SHARP_DEG = 30.0
THIN = 4.0      # a face whose longest side is this many times its height is "thin"


def _part(ob, region):
    from .shapereduce import _region_faces
    if region in (None, "", "Whole mesh"):
        return np.arange(len(ob.data.polygons))
    return _region_faces(ob, region)


def _no_keys(ob):
    if ob.data.shape_keys is not None:
        raise RuntimeError("this mesh has shape keys (sliders, fat / muscle): apply or remove them first (Body shape > Apply to mesh), "
                           "tidy, then rebuild the sliders")
    set_mode(ob, "OBJECT")


def _coords(me):
    P = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", P)
    return P.reshape(-1, 3)


def report(ob, faces):
    """counts and per-vertex problem map for the part (all in numpy: a few seconds on a million-point mesh)"""
    me = ob.data
    nv, nf = len(me.vertices), len(me.polygons)
    P = _coords(me)
    starts = np.empty(nf, dtype=np.int64)
    counts = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_start", starts)
    me.polygons.foreach_get("loop_total", counts)
    lv = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    le = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("edge_index", le)
    area = np.empty(nf)
    me.polygons.foreach_get("area", area)
    inpart = np.zeros(nf, dtype=bool)
    inpart[np.asarray(faces, dtype=np.int64)] = True
    face_of = np.repeat(np.arange(nf), counts)
    pos = np.arange(len(lv)) - starts[face_of]
    nxt = np.where(pos == counts[face_of] - 1, starts[face_of], np.arange(len(lv)) + 1)
    sizes = {3: int(((counts == 3) & inpart).sum()), 4: int(((counts == 4) & inpart).sum()), "n": int(((counts > 4) & inpart).sum())}
    # thin faces: longest side much longer than the face is tall
    ln = np.linalg.norm(P[lv[nxt]] - P[lv], axis=1)
    longest = np.zeros(nf)
    np.maximum.at(longest, face_of, ln)
    height = np.where(counts == 3, 2.0 * area, area) / np.maximum(longest, 1e-12)
    thin_f = inpart & (area > 0) & (longest / np.maximum(height, 1e-12) > THIN)
    thin_v = np.zeros(nv, dtype=bool)
    thin_v[lv[thin_f[face_of]]] = True
    # points of the part; the faces around each point; border points (an edge with one face)
    vin = np.zeros(nv, dtype=bool)
    vin[lv[inpart[face_of]]] = True
    e = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    efaces = np.bincount(le, minlength=len(e))
    border_v = np.zeros(nv, dtype=bool)
    border_v[e[efaces == 1].ravel()] = True
    nfaces_v = np.bincount(lv, minlength=nv)
    nquads_v = np.bincount(lv, weights=(counts[face_of] == 4).astype(float), minlength=nv)
    valence = np.bincount(e.ravel(), minlength=nv)
    quad_area = vin & ~border_v & (nfaces_v > 0) & (nquads_v == nfaces_v)     # poles only mean something in quad areas
    pole3 = quad_area & (valence == 3)
    pole5 = quad_area & (valence >= 5)
    # spacing: how different the edges at each point are
    el = np.linalg.norm(P[e[:, 1]] - P[e[:, 0]], axis=1)
    ends = e.ravel()
    l2 = np.repeat(el, 2)
    s1 = np.bincount(ends, weights=l2, minlength=nv)
    s2 = np.bincount(ends, weights=l2 * l2, minlength=nv)
    mean = s1 / np.maximum(valence, 1)
    std = np.sqrt(np.maximum(s2 / np.maximum(valence, 1) - mean * mean, 0.0))
    mx = np.zeros(nv); np.maximum.at(mx, ends, l2)
    mn = np.full(nv, np.inf); np.minimum.at(mn, ends, l2)
    ok = vin & (valence > 1) & (mean > 0)
    uneven = np.zeros(nv)
    uneven[ok] = (mx[ok] - mn[ok]) / mean[ok]
    spread = float((std[ok] / mean[ok]).mean()) if ok.any() else 0.0
    heat = np.clip(uneven / 2.0, 0.0, 0.5)
    heat[thin_v] = np.maximum(heat[thin_v], 0.75)
    heat[pole3 | pole5] = 1.0
    poles3, poles5, n_thin = int(pole3.sum()), int(pole5.sum()), int(thin_v.sum())
    txt = ("%s faces: %d quads, %d triangles, %d n-gons; poles: %d with 3 edges, %d with 5+; %d thin faces' points; "
           "spacing unevenness %.1f%% (how different the edges at each point are, on average)" % (
               format(int(inpart.sum()), ","), sizes[4], sizes[3], sizes["n"], poles3, poles5, n_thin, spread * 100))
    return {"quads": sizes[4], "tris": sizes[3], "ngons": sizes["n"], "poles3": poles3, "poles5": poles5, "thin": n_thin,
            "spread": spread, "heat": heat, "text": txt}


def _need(ob=None):
    ob = ob or need_body()
    if not S or S.get("ob") != ob.name:
        raise RuntimeError("press Check first (it also remembers the mesh, so Undo tidy can put it back)")
    return ob


CHUNK = 4000          # points projected per slice during Relax (a slice is about 0.1 s even on dense meshes)


def _orig():
    """the copy saved at Check, or None when it is gone (Ctrl+Z frees unused meshes, which leaves a dead reference)"""
    m = S.get("orig")
    if m is None:
        return None
    try:
        m.name
        return m
    except ReferenceError:
        S["orig"] = None
        return None


def op_check(p):
    ob = need_body()
    _no_keys(ob)
    if S and S.get("ob") == ob.name and p.get("keep_undo") and _orig() is not None:
        orig = _orig()
    else:
        if _orig() is not None:
            bpy.data.meshes.remove(_orig())
        orig = ob.data.copy()
    faces = _part(ob, p.get("region"))
    r = report(ob, faces)
    me = ob.data
    me.calc_loop_triangles()
    co = _coords(me)
    P_all = co.copy()
    lo, hi = co.min(axis=0), co.max(axis=0)
    S.clear()
    S.update(ob=ob.name, orig=orig, region=p.get("region") or "Whole mesh", report=r, spread0=r["spread"], diag=float(np.linalg.norm(hi - lo)) or 1.0,
             surf=BVHTree.FromPolygons(P_all.tolist(), [tuple(t.vertices) for t in me.loop_triangles]), co0=P_all)
    OVERLAY["mode"] = "tidy"
    core.log("tidy check: " + r["text"], "info")
    return r["text"]


def _graph(me, faces):
    """neighbours of every point (over the mesh's edges), as CSR arrays, and which points belong to the part"""
    e = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    n = len(me.vertices)
    a = np.concatenate([e[:, 0], e[:, 1]])
    b = np.concatenate([e[:, 1], e[:, 0]])
    o = np.argsort(a, kind="stable")
    a, b = a[o], b[o]
    start = np.searchsorted(a, np.arange(n + 1))
    inpart = np.zeros(n, dtype=bool)
    for f in faces:
        for v in me.polygons[int(f)].vertices:
            inpart[v] = True
    return start, b, inpart


def _locked(ob, faces):
    """points that must not slide: borders of the mesh or of the part, sharp creases, seams, marked-sharp edges"""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    fs = set(int(f) for f in faces)
    lock = np.zeros(len(me.vertices), dtype=bool)
    cosmax = np.cos(np.radians(SHARP_DEG))
    for ed in bm.edges:
        lf = ed.link_faces
        inside = [f for f in lf if f.index in fs]
        if not inside:
            continue
        hard = (len(lf) != 2 or len(inside) != len(lf) or ed.seam or not ed.smooth
                or (len(lf) == 2 and lf[0].normal.dot(lf[1].normal) < cosmax))
        if hard:
            lock[ed.verts[0].index] = lock[ed.verts[1].index] = True
    bm.free()
    return lock


def _normals(co, tris):
    fn = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    vn = np.zeros_like(co)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    ln = np.linalg.norm(vn, axis=1)
    return vn / np.maximum(ln, 1e-12)[:, None]


def relax_steps(p):
    """the Relax command, in slices (one per pass)"""
    ob = _need()
    _no_keys(ob)
    me = ob.data
    faces = _part(ob, S["region"])
    passes = int(p.get("iterations", 8))
    strength = float(p.get("strength", 0.5))
    yield 0.0, "reading the mesh..."
    start, nb, inpart = _graph(me, faces)
    lock = _locked(ob, faces)
    move = inpart & ~lock
    deg = np.diff(start)
    move &= deg > 0
    co = _coords(me)
    me.calc_loop_triangles()
    tris = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int64)
    scale = np.ones(len(co))
    if p.get("use_detail", True):
        from . import detailmap
        d = detailmap.read(ob)
        if d is not None:
            scale = np.minimum(1.0, detailmap.factor(d))      # high-detail areas move less (0.25x at detail 1)
    ax, mate, middle = None, None, None
    if p.get("symmetric", True):
        from . import symmetry, symrepair
        ax = symmetry.pick_axis(co)
        mate, middle, _ = symrepair.pairs(co, ax, 0.001 * S["diag"])
        if (mate[inpart] >= 0).mean() < 0.99:
            ax = None                                          # not symmetric enough to keep the sides matched
        else:
            near = middle & (np.abs(co[:, ax]) > 1e-7 * S["diag"])
            mate[near] = -1                                    # near the middle but not on it: just stays on the surface
            middle &= ~near
    surf = S["surf"]
    S["lock"] = lock
    before = co.copy()
    idx = np.nonzero(move)[0]
    for it in range(passes):
        yield it / passes, "relaxing: pass %d of %d" % (it + 1, passes)
        s = np.add.reduceat(co[nb], start[:-1], axis=0)
        s[deg == 0] = 0
        avg = s / np.maximum(deg, 1)[:, None]
        delta = avg - co
        vn = _normals(co, tris)
        delta -= (delta * vn).sum(axis=1)[:, None] * vn          # along the surface only
        new = co.copy()
        new[idx] += (strength * scale[idx])[:, None] * delta[idx]
        proj = surf.find_nearest
        if ax is None:
            for k, i in enumerate(idx):                        # back onto the original surface
                if k and k % CHUNK == 0:                       # give Blender the screen back every few thousand points
                    yield (it + k / len(idx)) / passes, "relaxing: pass %d of %d" % (it + 1, passes)
                hit = proj(new[i])
                if hit[0] is not None:
                    new[i] = hit[0]
        else:
            for k, i in enumerate(idx):
                if k and k % CHUNK == 0:
                    yield (it + k / len(idx)) / passes, "relaxing: pass %d of %d" % (it + 1, passes)
                j = mate[i]
                if middle[i]:                                  # on the middle line: onto the line where the surface meets the middle
                    q = new[i].copy()
                    for _ in range(6):
                        hit = proj(q)
                        if hit[0] is None:
                            break
                        q = np.array(hit[0])
                        q[ax] = 0.0
                    hit = proj(q)
                    if hit[0] is not None and hit[3] <= 1e-6 * S["diag"]:
                        new[i] = q
                    else:
                        new[i] = co[i]                         # can't settle on the line: stay
                    continue
                if j < 0:
                    hit = proj(new[i])
                    if hit[0] is not None:
                        new[i] = hit[0]
                    continue
                if not move[j]:                                # the partner can't move: stay its exact mirror
                    m = co[j].copy(); m[ax] *= -1.0
                    new[i] = m
                    continue
                if j < i:
                    continue                                   # each pair once: the lower index places both
                mj = new[j].copy(); mj[ax] *= -1.0
                hit = proj(0.5 * (new[i] + mj))                # the pair meets half-way, on the surface
                if hit[0] is not None:
                    new[i] = hit[0]
                m = new[i].copy(); m[ax] *= -1.0
                new[j] = m
        co = new
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    core.CACHE.sig = None
    moved = np.linalg.norm(co - before, axis=1)
    worst_off = 0.0
    for i in idx:                                              # how far the surface itself moved (should be ~0: points stay on it)
        hit = surf.find_nearest(co[i])
        if hit[0] is not None:
            worst_off = max(worst_off, hit[3])
    r = report(ob, faces)
    S["report"] = r
    msg = ("relaxed %s points (%d passes): they slid up to %.2f%% of the part's size along the surface; the surface moved at most "
           "%.3f%%. Spacing unevenness %.1f%% (was %.1f%%)%s" % (format(len(idx), ","), passes, 100 * moved.max() / S["diag"],
                                                           100 * worst_off / S["diag"], r["spread"] * 100, S.get("spread0", r["spread"]) * 100,
                                                           "; left and right kept matched" if ax is not None else ""))
    core.log("tidy: " + msg, "ok")
    return msg


def op_relax(p):
    return core.run_sync(relax_steps(p))


def op_quads(p):
    ob = _need()
    _no_keys(ob)
    me = ob.data
    faces = set(int(f) for f in _part(ob, S["region"]))
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    fs = [bm.faces[i] for i in faces if len(bm.faces[i].verts) == 3]
    n0 = len(fs)
    ang = np.radians(float(p.get("angle", 40.0)))
    bmesh.ops.join_triangles(bm, faces=fs, angle_face_threshold=ang, angle_shape_threshold=ang,
                             cmp_seam=True, cmp_sharp=True, cmp_uvs=True, cmp_vcols=False, cmp_materials=True)
    bm.to_mesh(me)
    bm.free()
    me.update()
    core.CACHE.forget()
    core.CACHE.sig = None
    r = report(ob, _part(ob, S["region"]))
    S["report"] = r
    msg = "joined triangles into quads: %d triangles before, %d left (the rest would bend too much or cross a seam / sharp edge). %s" % (
        n0, r["tris"], r["text"])
    core.log("tidy: " + msg, "ok")
    return msg


def op_undo(_p=None):
    ob = _need()
    saved = _orig()
    if saved is None:
        raise RuntimeError("the copy saved at Check is gone (Ctrl+Z removed it), so Undo tidy can't put it back: use Ctrl+Z, "
                           "or press Check again before the next Relax")
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(saved)
    bm.to_mesh(me)
    bm.free()
    me.update()
    core.CACHE.forget()
    core.CACHE.sig = None
    msg = "the mesh is back as it was at Check"
    core.log("tidy: " + msg, "ok")
    return msg


def _heat(ob, rest, posed, tris):
    r = S.get("report")
    if not r or ob.name != S.get("ob") or len(r["heat"]) != len(rest):
        return np.zeros(len(rest))
    return r["heat"]


EXTRA_OVERLAYS["tidy"] = {"build": _heat, "label": lambda: "tidy: red = pole, orange = thin face, then uneven spacing"}


# ------------------------------------------------------------------ the tool card
def _regions():
    names = ["Whole mesh", "Selected faces"]
    try:
        ob = core.body()
    except AttributeError:
        ob = None
    if ob is not None:
        names += [g.name for g in ob.vertex_groups if not g.name.startswith("crayon_")]
    return names


def _run(p):
    if p.get("undo"):
        return op_undo()
    if p.get("quads"):
        return op_quads(p)
    if p.get("relax"):
        return relax_steps(p)
    return op_check(p)


def _card():
    return [
        {"name": "region", "type": "choice", "label": "Part", "options": ["Whole mesh", "Selected faces"], "default": "Whole mesh"},
        {"name": "check", "type": "button", "label": "Check"},
        {"name": "strength", "type": "float", "label": "Relax strength", "min": 0.05, "max": 1.0, "step": 0.05, "default": 0.5},
        {"name": "iterations", "type": "int", "label": "Relax passes", "min": 1, "max": 50, "default": 8},
        {"name": "use_detail", "type": "bool", "label": "Use detail map", "default": True},
        {"name": "symmetric", "type": "bool", "label": "Keep left and right matched", "default": True},
        {"name": "relax", "type": "button", "label": "Relax"},
        {"name": "angle", "type": "float", "label": "Quads: most bend (degrees)", "min": 5.0, "max": 90.0, "step": 1.0, "default": 40.0},
        {"name": "quads", "type": "button", "label": "Join triangles into quads"},
        {"name": "undo", "type": "button", "label": "Undo tidy"},
    ]


def _register_card():
    core.register_tool("tidy", "Tidy", _run, _card(),
                       "Clean the layout without changing the shape. Check counts triangles, poles and thin faces (overlay: red = pole, "
                       "orange = thin face). Relax evens the spacing: points slide along the surface and stay on it. Join makes quads. "
                       "Undo tidy restores the mesh from Check. Needs no shape keys.")


def _refresh_card():
    t = core.TOOLS.get("tidy")
    if t is not None:
        opts = _regions()
        if t["params"][0]["options"] != opts:
            t["params"][0]["options"] = opts


_register_card()
core.TOOLS_RELOAD_HOOKS.append(_register_card)
core.TICKERS.append(_refresh_card)
core.SLOW_OPS.update({"tidy_check": "Checking the layout", "tidy_quads": "Joining triangles into quads", "tidy_undo": "Putting the mesh back"})
core.LONG_LABELS["tidy_relax"] = "Tidy: relaxing"
OPS.update({"tidy_check": op_check, "tidy_relax": relax_steps, "tidy_quads": op_quads, "tidy_undo": op_undo})


def _on_unload():
    if _orig() is not None:
        bpy.data.meshes.remove(_orig())
    S.clear()


core.UNLOAD_HOOKS.append(_on_unload)
