"""Body presets: save the current look (body sliders, group scales, body composition) under a name, load it again,
morph between two presets, and roll random variants between them (for enemy or crowd variety).

Presets are stored on the mesh object (custom property "crayon_presets"), so they travel with the .blend.
A preset only stores slider VALUES, not shapes: it applies to the dz_ / gs_ / cm_ keys that exist when you load it.
"""
import json
import random
import time

from .core import OPS, EXTRA_STATE, TICKERS, PREFIX, GS_PREFIX, CACHE, body
from . import composition

PROP = "crayon_presets"
CACHED = {"names": [], "target": "", "last": 0.0}


def _all(ob):
    try:
        d = json.loads(ob.get(PROP) or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _store(ob, d):
    ob[PROP] = json.dumps(d)
    CACHED["names"] = sorted(d)


def _need_body():
    ob = body()
    if ob is None:
        raise RuntimeError("pick a mesh first (Target, or select one in Blender)")
    return ob


def capture(ob):
    """the current look as a plain dict"""
    keys = {}
    sk = ob.data.shape_keys
    if sk is not None:
        for kb in sk.key_blocks[1:]:
            if kb.name.startswith((PREFIX, GS_PREFIX)):
                keys[kb.name] = round(float(kb.value), 5)
    st = composition.get_state(ob)
    comp = {"fat": st["fat"], "muscle": st["muscle"], "relief": st["relief"], "mult": dict(st["mult"])}
    return {"keys": keys, "comp": comp, "saved": time.strftime("%Y-%m-%d %H:%M")}


def apply(ob, look):
    """set the slider values of a look; keys that don't exist on this mesh are skipped (and counted)"""
    sk = ob.data.shape_keys
    missing = 0
    have = {kb.name: kb for kb in sk.key_blocks} if sk is not None else {}
    for kb in have.values():                              # anything the preset doesn't mention goes back to 0
        if kb.name.startswith((PREFIX, GS_PREFIX)):
            kb.value = 0.0
    for name, v in look.get("keys", {}).items():
        kb = have.get(name)
        if kb is None:
            missing += 1
            continue
        kb.value = float(v)
    c = look.get("comp")
    if c:
        st = composition.get_state(ob)
        for k in ("fat", "muscle", "relief"):
            if k in c:
                st[k] = float(c[k])
        st["mult"] = dict(c.get("mult", {}))
        composition.save(ob, "cm_state", st)
        composition.apply_values(ob)
    ob.data.update()
    CACHE.sig = None
    return missing


def mix(a, b, t):
    """a look between a (t = 0) and b (t = 1)"""
    out = {"keys": {}, "comp": {"mult": {}}}
    for name in set(a.get("keys", {})) | set(b.get("keys", {})):
        va, vb = a.get("keys", {}).get(name, 0.0), b.get("keys", {}).get(name, 0.0)
        out["keys"][name] = va + (vb - va) * t
    ca, cb = a.get("comp", {}), b.get("comp", {})
    for k, dflt in (("fat", 0.0), ("muscle", 0.0), ("relief", 1.0)):
        va, vb = ca.get(k, dflt), cb.get(k, dflt)
        out["comp"][k] = va + (vb - va) * t
    for g in set(ca.get("mult", {})) | set(cb.get("mult", {})):
        va, vb = ca.get("mult", {}).get(g, 1.0), cb.get("mult", {}).get(g, 1.0)
        out["comp"]["mult"][g] = va + (vb - va) * t
    return out


def _clean_name(name):
    name = str(name or "").strip()[:60]
    if not name:
        raise RuntimeError("give the preset a name")
    return name


# ------------------------------------------------------------------ commands
def op_save(p):
    ob = _need_body()
    name = _clean_name(p.get("name"))
    d = _all(ob)
    d[name] = capture(ob)
    _store(ob, d)
    n = len(d[name]["keys"])
    return "saved preset '%s' (%d slider values + body composition)" % (name, n)


def op_load(p):
    ob = _need_body()
    d = _all(ob)
    name = p.get("name")
    if name not in d:
        raise RuntimeError("no preset named %s" % name)
    missing = apply(ob, d[name])
    msg = "loaded preset '%s'" % name
    if missing:
        msg += " (%d of its sliders don't exist on this mesh any more and were skipped)" % missing
    return msg


def op_delete(p):
    ob = _need_body()
    d = _all(ob)
    if d.pop(p.get("name"), None) is None:
        raise RuntimeError("no preset named %s" % p.get("name"))
    _store(ob, d)
    return "deleted preset '%s'" % p.get("name")


def op_morph(p):
    ob = _need_body()
    d = _all(ob)
    a, b = p.get("a"), p.get("b")
    if a not in d or b not in d:
        raise RuntimeError("pick two saved presets to morph between")
    t = max(-0.5, min(1.5, float(p.get("t", 0.5))))
    apply(ob, mix(d[a], d[b], t))
    return ""


def op_variant(p):
    """a random look between two presets; each slider gets its own random amount around the overall mix, so variants differ in shape, not
    only in size. `spread` 0 = all sliders move together, 1 = every slider picks its own point between A and B."""
    ob = _need_body()
    d = _all(ob)
    a, b = p.get("a"), p.get("b")
    if a not in d or b not in d:
        raise RuntimeError("pick two saved presets to make variants between")
    seed = p.get("seed")
    rng = random.Random(seed if seed not in (None, "") else None)
    spread = max(0.0, min(1.0, float(p.get("spread", 0.5))))
    base_t = rng.random()
    A, B = d[a], d[b]
    look = mix(A, B, base_t)
    for name in look["keys"]:
        t = base_t + (rng.random() - base_t) * spread
        look["keys"][name] = mix({"keys": {name: A["keys"].get(name, 0.0)}}, {"keys": {name: B["keys"].get(name, 0.0)}}, t)["keys"][name]
    for k in ("fat", "muscle"):
        t = base_t + (rng.random() - base_t) * spread
        look["comp"][k] = mix(A, B, t)["comp"][k]
    apply(ob, look)
    return "variant %.0f%% of the way from %s to %s (spread %.2f)" % (base_t * 100, a, b, spread)


def refresh():
    """main thread only: keep a copy of the preset names for the page (the page's state request runs on another thread)"""
    now = time.time()
    if now - CACHED["last"] < 0.3:
        return
    CACHED["last"] = now
    ob = body()
    CACHED["target"] = ob.name if ob is not None else ""
    CACHED["names"] = sorted(_all(ob)) if ob is not None else []


TICKERS.append(refresh)
EXTRA_STATE["presets"] = lambda: {"names": list(CACHED["names"]), "target": CACHED["target"]}
OPS.update({"preset_save": op_save, "preset_load": op_load, "preset_delete": op_delete, "preset_morph": op_morph, "preset_variant": op_variant})
