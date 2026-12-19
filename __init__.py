bl_info = {
    "name": "Crayon Mode (For Blender)",
    "author": "Dom + Claude",
    "version": (3, 22, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > Crayon",
    "description": "Browser page that mirrors Blender and runs your own tools (shape, pose, weights, topology)",
    "category": "Development",
}

import os
import webbrowser

import bpy
from bpy.app.handlers import persistent

from . import core
from . import rigmap  # noqa: F401  (matches any humanoid rig's bones to body parts)
from . import sliders  # noqa: F401  (registers the slider commands)
from . import groupscale  # noqa: F401  (registers the group-scale commands)
from . import weights  # noqa: F401  (weight heatmap and fixes)
from . import posing  # noqa: F401  (pose tester)
from . import composition  # noqa: F401  (fat / muscle / bones from vertex groups; works on any model)
from . import starter_deosin  # noqa: F401  (optional starter profile for the Deosin)
from . import presets  # noqa: F401  (body presets, morphs and random variants)
from . import measure  # noqa: F401  (tape measure)
from . import symmetry  # noqa: F401  (symmetry overlay and mirror weights)
from . import poselib  # noqa: F401  (my poses and baking to actions)
from . import preview  # noqa: F401  (picture view: the mirror drawn as a PNG)
from . import texture  # noqa: F401  (surface textures: scales, bumps and your own patterns on selected faces)
from . import detailmap  # noqa: F401  (detail map: detail points, heat map, the crayon_detail group)
from . import symrepair  # noqa: F401  (symmetry check, snap and rebuild)
from . import uvpreview  # noqa: F401  (UV preview with placeholder colours)
from . import retopo  # noqa: F401  (Retopologize: clean quads with QuadriFlow)
from . import tidy  # noqa: F401  (Tidy: check the layout, relax, join quads)
from . import shapereduce  # noqa: F401  (Shape Reduce: fewer vertices in one part, keeping its shape)
from . import hurtbox  # noqa: F401  (Hurtbox sizes: the body measured in Purgatory units)
from . import weightcopy  # noqa: F401  (Weight copy: the body's skin weights onto another mesh)
from . import canvasdraw  # noqa: F401  (Canvas Draw: draw a shape on a canvas in the page, build it as a mesh)
from . import texture_ui  # (the same textures from Blender's sidebar and Edit Mode's Face menu)


def default_tools_dir():
    return os.path.join(os.path.expanduser("~"), "CrayonMode", "tools")


def prefs():
    ad = bpy.context.preferences.addons.get(__name__)
    return ad.preferences if ad is not None else None


def apply_prefs():
    p = prefs()
    core.EXTRA_TOOL_DIRS[:] = [bpy.path.abspath(p.tools_dir)] if (p is not None and p.tools_dir) else []


class LinkPrefs(bpy.types.AddonPreferences):
    bl_idname = __name__

    tools_dir: bpy.props.StringProperty(
        name="My tools folder", subtype="DIR_PATH", default="",
        description="Every .py file in this folder is loaded as tools and reloaded when you save it")
    autostart: bpy.props.BoolProperty(
        name="Start the link when Blender opens", default=True)
    open_browser: bpy.props.BoolProperty(
        name="Open the browser page automatically", default=True)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "tools_dir")
        if not self.tools_dir:
            col.label(text="Empty = only the add-on's own tools/ folder. Suggested: " + default_tools_dir())
        col.prop(self, "autostart")
        col.prop(self, "open_browser")
        col.label(text="Add-on folder: " + core.PKG_DIR)


def running():
    return core.current()


def start_link(open_browser=True):
    apply_prefs()
    return core.start(open_browser)


class LINK_OT_start(bpy.types.Operator):
    bl_idname = "wm.crayon_mode_start"
    bl_label = "Start / restart the link"

    def execute(self, context):
        p = prefs()
        start_link(True if p is None else p.open_browser)
        return {"FINISHED"}


class LINK_OT_open(bpy.types.Operator):
    bl_idname = "wm.crayon_mode_open"
    bl_label = "Open the page"

    def execute(self, context):
        lk = running()
        if lk is None:
            self.report({"WARNING"}, "The link is not running")
            return {"CANCELLED"}
        webbrowser.open(lk.url())
        return {"FINISHED"}


class LINK_OT_stop(bpy.types.Operator):
    bl_idname = "wm.crayon_mode_stop"
    bl_label = "Stop the link"

    def execute(self, context):
        core.stop()
        return {"FINISHED"}


class LINK_OT_open_folder(bpy.types.Operator):
    bl_idname = "wm.crayon_mode_open_folder"
    bl_label = "Open tools folder"

    def execute(self, context):
        p = prefs()
        d = bpy.path.abspath(p.tools_dir) if (p is not None and p.tools_dir) else os.path.join(core.PKG_DIR, "tools")
        os.makedirs(d, exist_ok=True)
        bpy.ops.wm.path_open(filepath=d)
        return {"FINISHED"}


class LINK_PT_panel(bpy.types.Panel):
    bl_label = "Crayon Mode"
    bl_idname = "LINK_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Crayon"

    def draw(self, context):
        lk = running()
        col = self.layout.column()
        if lk is not None:
            col.label(text="Running on port %d" % lk.port)
            col.operator("wm.crayon_mode_open", text="Open the page")
            col.operator("wm.crayon_mode_stop", text="Stop")
        else:
            col.label(text="Not running")
        col.operator("wm.crayon_mode_start", text="Start / restart")
        col.operator("wm.crayon_mode_open_folder", text="Open tools folder")


CLASSES = (LinkPrefs, LINK_OT_start, LINK_OT_open, LINK_OT_stop, LINK_OT_open_folder, LINK_PT_panel)


def _autostart():
    p = prefs()
    if p is not None and p.autostart and running() is None and not bpy.app.background:
        try:
            start_link(p.open_browser)
        except Exception as ex:
            print("Crayon Mode autostart failed:", ex)
    return None


@persistent
def _on_load_pre(_dummy):
    # Opening a file keeps the server and its page (same address, same tab): only the mesh is let go. Press Load again in the page.
    core.log("opening a file: the mesh is let go (the page stays connected)", "file")
    core.unload()


@persistent
def _on_load(_dummy):
    core.weights_changed()
    core.log("opened %s: select a mesh and press Load" % (bpy.path.basename(bpy.data.filepath) or "a new file"), "file")
    if running() is None:
        bpy.app.timers.register(_autostart, first_interval=1.0)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    texture_ui.register()
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)
    if core.on_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(core.on_depsgraph)
    bpy.app.timers.register(_autostart, first_interval=1.0)


def unregister():
    core.stop()
    for lst, fn in ((bpy.app.handlers.load_post, _on_load), (bpy.app.handlers.load_pre, _on_load_pre),
                    (bpy.app.handlers.depsgraph_update_post, core.on_depsgraph)):
        if fn in lst:
            lst.remove(fn)
    texture_ui.unregister()
    for c in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
