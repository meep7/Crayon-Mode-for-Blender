"""Surface textures inside Blender: Sidebar (N) > Crayon > Surface textures, and Edit Mode > Face > Add surface texture.

Select faces in Edit Mode, then Add texture. Right after adding, the Adjust Last Operation panel (bottom left, or F9)
changes detail, scale, height and the pattern's settings live. Later, a layer's Adjust button opens the same settings again.
"""
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import texture

_ITEMS = []                                   # Blender needs the enum items kept alive


def _pattern_items(_self, _context):
    _ITEMS[:] = [(k, v["label"], v["doc"] or v["label"]) for k, v in texture.PATTERNS.items()] or [("scales", "Scales", "")]
    return _ITEMS


def _dir_items():
    return [(k, k, "the tips point " + k) for k in texture.DIRECTIONS]


# pattern settings that Blender's panels can show (a pattern from a tools file can use these names; others are page-only)
PARAM_PROPS = ("direction", "size", "shape", "length", "width", "lift", "edge", "vary", "randomness")


def _defaults(pid):
    pat = texture.PATTERNS.get(pid)
    return {q["name"]: q.get("default") for q in (pat["params"] if pat else [])}


def _pattern_changed(self, _context):
    for k, v in _defaults(self.pattern).items():
        if k in PARAM_PROPS and v is not None:
            setattr(self, k, v)


class _TextureProps:
    pattern: EnumProperty(name="Pattern", items=_pattern_items, update=_pattern_changed)
    auto_detail: BoolProperty(name="Auto detail", default=True,
                              description="Pick the detail so that one scale or bump spans about 10 edges")
    detail: IntProperty(name="Detail", default=3, min=0, max=16,
                        description="Cuts per edge of the selected faces: more cuts, more vertices for the pattern")
    scale: FloatProperty(name="Scale", default=0.05, min=0.0005, soft_max=1.0, subtype="DISTANCE", unit="LENGTH",
                         description="Size of one scale or bump (the spacing between them)")
    height: FloatProperty(name="Height", default=0.0125, soft_min=-0.2, soft_max=0.2, subtype="DISTANCE", unit="LENGTH",
                          description="How far they stand out along the surface (negative = dents)")
    falloff: FloatProperty(name="Edge fade", default=0.05, min=0.0, soft_max=0.5, subtype="DISTANCE", unit="LENGTH",
                           description="How wide the border of the selection fades out")
    seed: IntProperty(name="Seed", default=0, min=0, description="Another seed scatters them differently")
    smooth: FloatProperty(name="Round new vertices", default=0.0, min=0.0, max=1.0,
                          description="0 = new vertices lie on the old flat faces, 1 = they follow the curve of the surface")
    direction: EnumProperty(name="Tips point", items=_dir_items(), default="down")
    size: FloatProperty(name="Bump size", default=0.5, min=0.1, max=1.0)
    shape: FloatProperty(name="Roundness", default=0.5, min=0.0, max=1.0)
    length: FloatProperty(name="Scale length", default=1.6, min=0.5, max=3.0)
    width: FloatProperty(name="Scale width", default=1.2, min=0.4, max=2.5)
    lift: FloatProperty(name="Tip lift", default=0.7, min=0.0, max=1.0)
    edge: FloatProperty(name="Rim softness", default=0.12, min=0.02, max=0.6)
    vary: FloatProperty(name="Size variety", default=0.3, min=0.0, max=0.9)
    randomness: FloatProperty(name="Randomness", default=0.8, min=0.0, max=1.0)

    def params(self):
        out = {}
        for q in texture.PATTERNS.get(self.pattern, {"params": []})["params"]:
            if q["name"] in PARAM_PROPS:
                out[q["name"]] = getattr(self, q["name"])
        return out

    def draw_props(self, layout, with_detail=True):
        col = layout.column()
        col.prop(self, "pattern")
        if with_detail:
            row = col.row(align=True)
            row.prop(self, "auto_detail", text="Auto")
            sub = row.row(align=True)
            sub.enabled = not self.auto_detail
            sub.prop(self, "detail")
            col.prop(self, "smooth")
        col.prop(self, "scale")
        col.prop(self, "height")
        col.prop(self, "falloff")
        col.prop(self, "seed")
        for q in texture.PATTERNS.get(self.pattern, {"params": []})["params"]:
            if q["name"] in PARAM_PROPS:
                col.prop(self, q["name"], text=q["label"])

    def fill_defaults(self, ob):
        sc = texture.default_scale(ob)
        self.scale, self.height, self.falloff = sc, 0.25 * sc, sc
        _pattern_changed(self, None)


def _mesh_object(context):
    ob = context.active_object
    return ob if (ob is not None and ob.type == "MESH") else None


class CRAYON_OT_texture_add(_TextureProps, bpy.types.Operator):
    """Add a surface texture (scales, bumps...) to the selected faces"""
    bl_idname = "mesh.crayon_texture_add"
    bl_label = "Add surface texture"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _mesh_object(context) is not None

    def invoke(self, context, _event):
        self.fill_defaults(context.active_object)
        return self.execute(context)

    def draw(self, _context):
        self.draw_props(self.layout)

    def execute(self, context):
        ob = _mesh_object(context)
        try:
            msg = texture.add_layer(ob, {"pattern": self.pattern, "detail": "auto" if self.auto_detail else self.detail,
                                         "scale": self.scale, "height": self.height, "falloff": self.falloff, "seed": self.seed,
                                         "smooth": self.smooth, "params": self.params(), "_undo": False})
        except Exception as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        self.report({"INFO"}, msg[:1].upper() + msg[1:] + ". Back in Object Mode so you can see it.")
        return {"FINISHED"}


class CRAYON_OT_texture_adjust(_TextureProps, bpy.types.Operator):
    """Change a texture layer: detail, scale, height and the pattern's settings"""
    bl_idname = "mesh.crayon_texture_adjust"
    bl_label = "Adjust surface texture"
    bl_options = {"REGISTER", "UNDO"}

    layer: StringProperty(name="Layer")
    force: BoolProperty(name="Rebuild even though the mesh changed", default=False,
                        description="Changing the detail rebuilds the mesh from before the first texture; edits made after it are lost")

    @classmethod
    def poll(cls, context):
        return _mesh_object(context) is not None

    def invoke(self, context, _event):
        ob = _mesh_object(context)
        try:
            _i, ly = texture.find_layer(texture.get_data(ob), self.layer)
        except RuntimeError as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        self.pattern = ly["pattern"]
        self.auto_detail = False
        for k in ("detail", "scale", "height", "falloff", "seed", "smooth"):
            setattr(self, k, ly.get(k, 0))
        for k, v in ly.get("params", {}).items():
            if k in PARAM_PROPS:
                setattr(self, k, v)
        return context.window_manager.invoke_props_popup(self, _event)

    def draw(self, context):
        self.layout.label(text="Layer: " + self.layer)
        self.draw_props(self.layout)
        why = texture.edited_since(context.active_object, texture.get_data(context.active_object))
        if why:
            self.layout.label(text="The mesh changed after texturing: a new detail rebuilds it.", icon="ERROR")
            self.layout.prop(self, "force")

    def execute(self, context):
        ob = _mesh_object(context)
        try:
            msg = texture.set_layer(ob, {"name": self.layer, "pattern": self.pattern, "detail": "auto" if self.auto_detail else self.detail,
                                         "scale": self.scale, "height": self.height, "falloff": self.falloff, "seed": self.seed,
                                         "smooth": self.smooth, "params": self.params(), "force": self.force, "_undo": False})
        except Exception as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class _LayerOp:
    layer: StringProperty(name="Layer")

    @classmethod
    def poll(cls, context):
        return _mesh_object(context) is not None

    def run(self, context, fn, **kw):
        try:
            msg = fn(_mesh_object(context), dict(kw, name=self.layer, _undo=False))
        except Exception as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CRAYON_OT_texture_remove(_LayerOp, bpy.types.Operator):
    """Remove the texture layer, and the vertices it added when the mesh wasn't edited since"""
    bl_idname = "mesh.crayon_texture_remove"
    bl_label = "Remove surface texture"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        return self.run(context, texture.remove_layer)


class CRAYON_OT_texture_select(_LayerOp, bpy.types.Operator):
    """Select the faces of this texture layer"""
    bl_idname = "mesh.crayon_texture_select"
    bl_label = "Select texture faces"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        return self.run(context, texture.select_layer)


class CRAYON_OT_texture_bake(bpy.types.Operator):
    """Make every surface texture part of the mesh and forget the layers (they can't be adjusted after this)"""
    bl_idname = "mesh.crayon_texture_bake"
    bl_label = "Bake surface textures"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        ob = _mesh_object(context)
        return ob is not None and bool(texture.get_data(ob)["layers"])

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        try:
            msg = texture.bake(_mesh_object(context), {"_undo": False})
        except Exception as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CRAYON_PT_textures(bpy.types.Panel):
    bl_label = "Surface textures"
    bl_idname = "CRAYON_PT_textures"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Crayon"

    def draw(self, context):
        lay = self.layout
        ob = _mesh_object(context)
        if ob is None:
            lay.label(text="Select a mesh object")
            return
        me = ob.data
        if ob.mode == "EDIT":
            lay.label(text="%d faces selected" % me.total_face_sel)
        else:
            lay.label(text="Select faces in Edit Mode, then add")
        lay.operator_menu_enum("mesh.crayon_texture_add", "pattern", text="Add texture to selected faces", icon="ADD")
        d = texture.get_data(ob)
        for ly in d["layers"]:
            box = lay.box()
            row = box.row()
            row.label(text="%s  (%s)" % (ly["name"], texture.PATTERNS.get(ly["pattern"], {"label": ly["pattern"]})["label"]))
            row.operator("mesh.crayon_texture_select", text="", icon="RESTRICT_SELECT_OFF").layer = ly["name"]
            row.operator("mesh.crayon_texture_remove", text="", icon="X").layer = ly["name"]
            box.label(text="detail %d   scale %s   height %s" % (ly["detail"], texture._len(ly["scale"]), texture._len(ly["height"])))
            kb = me.shape_keys.key_blocks.get(texture.TX_PREFIX + ly["name"]) if me.shape_keys else None
            if kb is not None:
                box.prop(kb, "value", text="Strength", slider=True)
            box.operator("mesh.crayon_texture_adjust", text="Adjust", icon="PREFERENCES").layer = ly["name"]
        if d["layers"]:
            lay.operator("mesh.crayon_texture_bake", text="Bake textures into the mesh")


def _face_menu(self, _context):
    self.layout.separator()
    self.layout.operator_menu_enum("mesh.crayon_texture_add", "pattern", text="Add surface texture")


CLASSES = (CRAYON_OT_texture_add, CRAYON_OT_texture_adjust, CRAYON_OT_texture_remove, CRAYON_OT_texture_select,
           CRAYON_OT_texture_bake, CRAYON_PT_textures)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    menu = getattr(bpy.types, "VIEW3D_MT_edit_mesh_faces", None)
    if menu is not None:
        menu.append(_face_menu)


def unregister():
    menu = getattr(bpy.types, "VIEW3D_MT_edit_mesh_faces", None)
    if menu is not None:
        try:
            menu.remove(_face_menu)
        except Exception:
            pass
    for c in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
