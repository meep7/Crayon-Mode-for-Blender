"""Example tool. Copy this file, rename it, edit it, save: the page reloads it by itself.
Files starting with _ are ignored. `link`, `bpy` and `np` are already available here."""


def widen(p):
    ob = link.body()
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    co[:, 1] *= p["amount"]            # Blender Y = left/right
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    return "widened everything by %.2f" % p["amount"]


link.register_tool(
    id="example_widen", label="Example: widen whole body",
    doc="Demo only. Scales the mesh left/right. Ctrl+Z in Blender undoes it.",
    params=[{"name": "amount", "type": "float", "min": 0.5, "max": 1.5, "default": 1.0}],
    run=widen)
