CRAYON MODE (FOR BLENDER)  -  version 3.2
A browser page that mirrors Blender live and lets you shape your model with sliders and your own tools. Blender 2.82 or newer.

INSTALL (once)
 1. Blender > Edit > Preferences > Add-ons > Install... > pick "Crayon Mode (For Blender).zip" > tick "Development: Crayon Mode (For Blender)".
 2. In the add-on's preferences set "My tools folder" (suggested: C:\Users\<you>\CrayonMode\tools). Leave autostart on.
    Blender now starts Crayon Mode by itself and opens the page. Sidebar (N) > Crayon tab: Start / Stop / Open page / Open tools folder.
UPDATE: install the new zip over it, restart Blender.

WHAT YOU GET
 * Live 3D mirror of Deosin_Body / Deosin_Rig (or the active mesh), with Blender's viewport controls:
   middle-drag orbit, Shift+middle pan, Ctrl+middle zoom, wheel zoom, Shift/Ctrl+wheel pan,
   numpad 1/3/7 views (Ctrl = opposite), 2/4/6/8 orbit steps, 5 ortho/persp, Home or . frame the model, Z wireframe. ? shows all.
 * Body shape sliders: back width, back thickness, traps, chest size/width, upper arm, forearm, thigh, calf, neck, waist.
   Built on top of your CURRENT mesh (shape keys dz_*), so hand sculpting is kept. Reset, or "Apply to mesh" to bake.
 * Group scale: pick any vertex group (every group of the model is in the list; "Add all groups" adds all non-empty ones), choose a pivot
   (centre / bone head / bottom / top), scale Uniform or Length / Width / Depth. 1.00 = unchanged. Weights are the falloff. Several at once.
 * Pose tester: ten test poses (T-pose, arms up, idle, walk, punch, hurt, crouch, jump tuck...), looping animations (idle breathing, walk, punch, hurt)
   with a speed slider, and sliders for any bone (swing / tip / twist, plus a move for hips and root). "mirror L/R" copies a bone's values to the other side.
   The mirror shows the real skinned mesh as Blender computes it (same as the Armature modifier), so it exposes bad weights. Reset pose clears it.
   (It only changes the pose of Deosin_Rig; Reset pose, or Alt+R/Alt+G/Alt+S in Blender's pose mode, returns it to rest. Poses are not saved into the file by the add-on.)
 * Weights and skin check: colour overlays on the mirror: Bone weights (pick a bone), Stretch (how much the skin is stretched or squashed in the
   current pose, red = 40% or more), Problems (no weights / more than 4 bones / weights not adding up to 1). Fix buttons: Smooth weights (all bones or one
   bone), Normalize, Limit to 4 bones (what Godot's default skinning handles), Fill unweighted. Each fix is one undo step in Blender.
 * Your own tools: every .py file in your tools folder (and crayon_mode/tools) loads as tools and reloads when you SAVE it. Nothing to paste.
   Start from tools/example_widen.py. Inside a tool: link.register_tool(id, label, params, run, doc), link.body(), link.rig(), link.group(name), bpy, np.
   (`crayon` works as a second name for `link`.) Files starting with _ are ignored; Blender text blocks named tool_* work too.

ALSO IN THIS ZIP
 * extras/deosin_build_blender.py : the self-contained Deosin builder (open in Blender's Text Editor, Alt+P). It replaces Deosin_Body / Deosin_Rig,
   so only run it for a fresh Deosin; it does not touch Crayon Mode.
 * web/index.html : the page itself (re-read every time you refresh the browser).

NOTES
 * Sliders need the Deosin_Rig bone names. Everything runs only on this computer (127.0.0.1) and is protected by a secret token in the page address.
 * Apply to mesh refuses if the mesh has other shape keys; apply or delete those first.


BODY COMPOSITION (v3.2) - works on any model
--------------------------------------------
1. Pick your mesh in "Target mesh".
2. Click "Make template groups" (empty fat_*, muscle_*, bone_* groups) and paint them in Blender,
   or pick a starter profile (e.g. Deosin) and click "Make starter groups".
3. Click "Rebuild from groups", then use Fat / Muscle / Bones-show sliders or the presets.
4. "Rebuild bones relief" regenerates the bones (ribs, collarbone, cheekbones). You can sculpt the
   cm_bones shape key by hand ("Sculpt relief"). Relief strength can go above 1 for more visible bones.
5. "Apply to mesh" bakes the result (only works if no other shape keys exist).
Notes: tested in Blender 5.3 headless only, not in 2.82. Extreme settings can still fold a few
triangles (arm/torso, mouth). Relief amplitudes are first guesses; edit them per group in the table.
