CRAYON MODE (FOR BLENDER)  -  version 3.24
A browser page that mirrors Blender live and lets you shape your model with sliders and your own tools. Blender 4.2 or newer (tested on 5.3).

INSTALL (once)
 0. To make the zip from the repo: python extras/build_zip.py  (writes dist/Crayon Mode (For Blender).zip).
 1. Blender 4.2 or newer (tested on 5.3): drag the zip into Blender, or Edit > Preferences > Get Extensions > the v menu (top right) > Install from Disk...
    It installs as an extension and is enabled straight away (it shows as "Crayon Mode (For Blender)" under Add-ons).
    (Moving from an older install on 4.2+: remove the old "Crayon Mode" in Add-ons first, so there aren't two copies.)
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
   (It only changes the pose of the rig; Reset pose, or Alt+R/Alt+G/Alt+S in Blender's pose mode, returns it to rest. Poses are not saved into the file by the add-on.)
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
 * Sliders, the Deosin starter and test poses work on any humanoid rig whose bones are matched to body parts (Body shape > Rig bones). Everything runs only on this computer (127.0.0.1) and is protected by a secret token in the page address.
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
Notes: tested in Blender 5.3 (headless and the page in a browser). Extreme settings can still fold a few
triangles (arm/torso, mouth). Relief amplitudes are first guesses; edit them per group in the table.

NEW IN 3.24: Canvas Draw on models, curved walls, and outline changes (steps 7 to 9)
 - Draw on a model: pick a mesh under "Draw on a model" and press Use it. The canvas takes the model's frame seen from the
   chosen side (Plane), sets Size to fit, and shows a shaded view of the model behind the drawing. Build then puts the shape
   onto the model's surface: each point keeps its place on the canvas, its base goes to where the model is seen from that
   side, and its height becomes height out from the surface (armour plates, scales, a raised emblem). Points over a gap in
   the model go to the nearest surface, and the message says how many. Stop goes back to a plain canvas.
 - Wall shape: draw the wall's cross-section (up = height, right = how far it leans in toward the inside of the shape),
   or use Straight, Round top (curls the rim over like a real donut) or Slope. Curve depth says how far in metres; Apply to
   chooses all walls, outer walls or hole walls. A curve too deep for the shape is refused rather than built crossed.
 - When the outline changes (moving or resizing a shape after drawing on its strip or painting it): Stretch drawings to fit
   (the default: strips by fraction round the wall, paintings by the shape's bounding box), Keep their size (a longer
   outline gets blank wall at the end; paintings stay where they were), or Clear them. Undo brings back the old outline and
   its drawings together.

NEW IN 3.23: Canvas Draw face count (step 6)
 - Faces, next to Build mesh: "Fewest triangles that match" (the default), "Fewest, joined into quads where they fit", or
   "Every face as built". The first two run Shape Reduce's simplifier on the whole canvas mesh and keep the fewest faces that
   stay within Detail of the built shape (Detail is a % of the canvas size; the page shows it in mm, 6 mm by default on a
   2 m canvas). On a walled donut that is about 15,000 faces down to 4,300 at 0.3%, or 1,200 at 1%, still one closed solid.
   Shape Reduce's own 10% floor is lowered to 1% for this.
 - Quads come from joining pairs of those triangles where the pair is flat and well shaped (Tidy's quad join, 60 degrees);
   expect about a third to half of the faces as quads. Looser joins give more quads but badly shaped ones.
 - A reduced build takes a few seconds. A reduced canvas can still be rebuilt without "Replace my edits".

NEW IN 3.22: Canvas Draw surfaces (step 5)
 - A Surfaces section under the walls: pick the top or the bottom and paint its height with Raise, Lower, Smooth and Erase
   paint (brush size and strength). The height map shows the surface's height as colour, dark blue low to yellow high, with
   the range in metres underneath. Before painting, the top is the walls blended across: every wall point counts, weighted by
   1 / distance squared, so rings, stars and L shapes all blend the same way. The bottom is flat until painted; Raise there
   pushes it further down. Full paint is one Strip top.
 - Build mesh now puts points inside the top and bottom (every 3 canvas pixels), so painted detail shows in the mesh.
   The result is still one closed solid.
 - The painting is kept with the canvas, comes back with Load, and Undo covers it.

NEW IN 3.21: Canvas Draw, Cut by border and a strip for each hole (steps 2 and 4)
 - Cut by border: select a piece, press Cut by border, then click the shape to cut along. The piece shows in two halves,
   green inside that shape and orange outside; click the half to keep and the other is deleted. A pencil line cuts by what
   it encloses. A cut shape becomes a Cut piece (it can still be moved, not resized); a cut fill stops following outlines.
   Undo brings the whole piece back.
 - A strip for each hole: the Outline picker under the cube now lists the outer wall and the wall round each hole. A hole's
   strip has its own heights; wherever it isn't drawn it copies the outer wall at the same point round.

NEW IN 3.20: Canvas Draw walls (step 3)
 - A cube picker under the canvas: drag it to turn it, click a face to pick that side. A side is the part of the outline
   facing that way (on a circle, a quarter of the way round). Picking any side gives the shape walls.
 - The wall strip: the outer outline unrolled, left to right from the start marked on the canvas (its leftmost point),
   with the picked sides bright and the others dimmed. Draw the wall height on it; where strokes overlap the newest wins.
   Undrawn parts stay at Flat height; Strip top says how many metres the top of the strip stands for.
 - Build mesh then makes a closed solid: the outline at the bottom, walls up to the drawn heights, and a top that slopes
   straight between the walls. Holes copy the outer wall's heights until they get strips of their own (step 4).
 - The picked sides, the strips and both heights are kept with the canvas and come back with Load.

NEW IN 3.19: Canvas Draw, step 1
 - A Canvas Draw panel: pick a plane (top, front or side) and a size, draw closed outlines with the pencil or the preset
   circle, triangle and rectangle, then Fill Space inside them (between two circles it fills the ring); Erase Space empties
   a filled area. Every piece stays separate: Select to move it or drag a shape's corner to resize it; rename or delete it
   in the list. Undo and Clear.
 - Build mesh traces the filled area's outlines (holes included), smooths the pixel steps and makes a flat mesh on the plane,
   named after the canvas. The drawing is kept on the object, so Load a canvas brings it back to edit and build again.
 - This is the base of a drawing mode that will also draw on existing models; the next steps (canvases on a model's
   surface, wall strips, surfaces, Triangles or Quads) follow the Canvas Draw design doc.

NEW IN 3.18: Weight copy
 * Weight copy (tool card) copies the skin weights of the loaded body onto another mesh in the scene: armour, clothes,
   hair or a second character. Pick the Target, then Preview, Apply or Cancel.
   1. Matching: each point of the target takes the weights of the closest point on the body's surface, if it is near
      (Match distance, 5% of the body's height by default) and faces the same way (Match angle, 30 degrees by default).
   2. Inpainting: the points that found no match (armpits, between the legs, a cape away from the body) get weights from a
      smooth solve over the target, with the matched points held as they are. A loose part with no match at all (a cape
      that doesn't touch the body) is started from its points nearest the body.
   3. Smoothing passes over the inpainted points only (2 by default), then every point is normalized to 1 and limited to
      the Bones per point (4 by default, what Godot uses).
 * Preview shows the target's points on the mirror, green = matched and orange = inpainted, and colours the body red where
   the matched points took their weights from. Nothing is written until Apply.
 * Apply writes one vertex group per deforming bone of the body's rig (replacing those groups' values; other groups are
   kept) and adds an Armature modifier for the rig if the target has none. One undo step; Cancel (also while it runs) and
   Ctrl+Z leave the target as it was. The message says how many points were matched and inpainted, and the time.
 * It refuses a target with shape keys (apply or remove them first) and the body itself.
 * The method is "Robust Skin Weights Transfer via Weight Inpainting" (Abdrashitov et al., SIGGRAPH Asia 2023), following
   its MIT-licensed reference code (the notice is in weightcopy.py). The solve uses NumPy only, since Blender's Python has
   no SciPy.

NEW IN 3.17
 - Shape Reduce: "Whole mesh" is now a Part (and the default), so you can reduce the whole body without selecting it.
 - Retopologize: the size is now a % of the mesh you have (60 by default), counted in quads: a triangle counts half,
   since QuadriFlow only makes quads. The card shows the mesh's size now, and the preview says what % you got.
   Why the quad count can go UP: the result is all quads. A mesh of 9,754 quads + 2,118 triangles has about 10,800
   quads' worth; asking for 8,000 gives about 7,250 quads, more quads than before but fewer faces and points.
 - Icons on every panel and tool card. Each kind has its own colour and its own look, so a group is told apart at a glance:
   shaping = solid dark shapes on an orange rounded tile, rig and pose = stick lines on a green circle, surface and UV =
   white patterns on a magenta hexagon, topology = cyan wireframe with white points on a dark square, measuring = black
   and red on a yellow tile with ruler ticks, other = grey outline. Your own tools can choose one: register_tool(..., icon="tape").

NEW IN 3.16: Hurtbox sizes
 * Hurtbox sizes (tool card) measures the body standing and in a crawl pose and shows Purgatory's width, depth, height and
   crawl_height in sim units (1,000 per pixel, 41.2 px per metre by default), with a JSON snippet to copy. It only shows them:
   hurtboxes are gameplay. If the rig's bones don't match the crawl pose, crawl_height is left out with a warning.
 * Fixes from the Dec 16 review: a deleted target can't be replaced by a new object (session_uid); Apply or Cancel after Ctrl+Z on a
   Retopologize preview says the preview was undone; Undo tidy after Ctrl+Z explains the saved copy is gone; Retopologize resets
   axis-angle bones and cleans up when cancelled, aims again (up to twice) when more than 15% off the face count, and its error
   says how to find non-manifold edges and wrong normals; Relax gives Blender the screen back every 4,000 points; the UV preview
   notices UV edits; shape-key sliders no longer re-read the weights; an idle Crayon answers a command within 0.25 s.

NEW IN 3.15: faster and safer
 * Weights are read once and shared; Crayon idles when no page is open; edits are noticed exactly (hashes, not sums).
 * Commands never switch to another mesh after Load; mode switches go through one safe helper; names are escaped in the page;
   the local server only runs /api/cmd and refuses bodies over 1 MB.

NEW IN 3.14: Retopologize, improved
 * Retopologize (tool card) rebuilds the whole mesh as clean quads (Blender's QuadriFlow, on a copy): exact mirrors, every new point
   on the original surface, all vertex groups (bone weights too) carried over, normalized, at most 4 bones.
 * Use detail map: more faces where the map is high. QuadriFlow spreads faces evenly over the surface it gets, so Crayon inflates
   each body part through the rig first (by the map's average over that bone's points) and maps the result back. Per body part:
   put detail points on everything you care about (unmarked parts get fewer faces). On the Deosin, high detail on the hands
   reliably gives them a larger share of the faces; how much closer they keep to the original varies with QuadriFlow's run and the
   Blender version (one run on 5.3: worst gap 2.3% -> 0.4% of the height, 8,418 vs 6,004 faces; on 4.2 often little change).
 * Aim for similarity %: a few runs, keeping the smallest mesh that meets it (or the closest).
 * The UV map is carried over, each new face from the island its centre lands in (faces on a seam may stretch).
 * Wire view now draws the mesh's real edges (quads show as quads, not as triangle pairs).
 * Limits: whole mesh only; no edge loops lined up at the joints yet (QuadriFlow's edges spiral around limbs).

NEW IN 3.12: Tidy and UV preview
 * Tidy (tool card): Check counts quads, triangles, n-gons, poles (3 or 5+ edges in quad areas), thin faces and spacing
   unevenness, shown on the "tidy" overlay. Relax evens the spacing: points slide along the surface and stay on it; borders,
   creases, seams and the middle line hold; the detail map makes high-detail areas move less; left and right stay matched.
   Join triangles into quads (respects seams, sharp edges, UVs). Undo tidy puts the mesh back as it was at Check.
 * UV preview panel: the UV map drawn flat with a placeholder colour per face, per island, or by stretch (blue = squashed in the
   map, green = even, red = stretched), and the same colours on the mirror. Scroll to zoom, drag to move, double-click to reset.
   Unwrap preview shows what Smart UV Project would make, on a copy (your mesh is not changed).

NEW IN 3.11: Suggested detail points
 * Detail map > Suggest points: Crayon scores every point of the mesh from Curvature (sharp bends: nose, lips, fingers, toes),
   Outline (surfaces seen edge-on from the front and side) and Joints (the middle of each bend, where a bone and its parent share
   the weight). Sliders set how much each counts, the most points, their size and the lowest score that gets one.
 * Preview suggestions shows the score as a heat map and yellow crosses where points would go; Add them keeps your points, Replace
   with them swaps them out. On a symmetric mesh they come in mirrored pairs. Each point is named after what placed it and where
   ("curvature: handL"), and is an ordinary point you can edit or remove.

NEW IN 3.10: Faster, and easier to use
 * Shape Reduce is much faster: a preview of the whole Deosin went from 88 s to 0.1 s (one weld instead of one per merge), Analyse
   on the whole body from 51 s to about 8-15 s, a body part from 1.9 s to 0.6 s.
 * Shape Reduce card: a chart of faces left (across) against similarity (up), scaled to the curve; yellow = best trade, red ring =
   your preview; click the curve to preview that point. With a detail map, a dashed line shows the plain similarity.
 * The browser tab's title shows a running job's percentage ("45% Shape Reduce"), then "Done" for a few seconds.
 * Esc cancels the running job. The Load button names the mesh it will load ("Load Deosin_Body"), or says Reload.
 * Terminal: "Problems only" hides everything but errors, slow steps, page and connection problems.

NEW IN 3.9.1: Loading bars
 * Long jobs show a bar at the top of the page: what is running, the percentage, the time so far and about how long is left, with a
   Cancel button (what didn't run changes nothing). Shape Reduce's Analyse and preview report real progress; jobs that can't
   report steps (symmetry Check / Snap / Rebuild, Load, Apply, weight jobs) show a moving bar so you know Blender is working.
 * Shape Reduce runs in slices, so Blender and the page stay responsive while it works. A command sent while a long job runs says
   it is busy instead of failing silently.

NEW IN 3.9: Symmetry check and repair
 * Symmetry panel > Check: pairs every point with its mirror; reports points with no partner (by body part), pairs slightly off
   (and by how much), points near the middle that aren't exactly on it, and how many edges have a mirror edge. Also in the Terminal.
 * Snap: average (each pair meets half-way), left to right, or right to left; points near the middle go exactly onto it.
 * Rebuild right from left / left from right: the other side becomes an exact mirror in shape, topology and weights (left/right
   groups swapped). Snap and Rebuild need no shape keys; Ctrl+Z undoes them. "Tolerance in mm" (0 = auto, 0.1% of the height).
 * Shape Reduce: "Keep left and right matched" (on): every merge on one side is made on the mirrored pair too, so a symmetric part
   stays symmetric. If some points have no partner it reduces normally and says so (run Check / Rebuild first).

NEW IN 3.8: Detail map
 * A Detail map panel: mark which areas deserve the most detail (red) and the least (blue). Press "Place points" and click the mirror
   (or put Blender's 3D cursor on the surface and press "Add at 3D cursor"). Each point has Detail %, Radius and Hardness; detail fades
   from the centre to the edge, measured along the surface (a point on the hand doesn't reach the thigh it hangs next to).
 * Where circles overlap: Overlapping adds them up (between two eyes is the most detailed); Non-overlapping uses only the closest point.
   Base level sets everything outside the points. "Mirror new points" adds a linked twin on the other side.
 * Paint touch-up: Weight Paint on crayon_detail_paint (0.5 = no change, 1 = more, 0 = less). The result is the crayon_detail group.
 * Shape Reduce: "Use detail map" (on) and "How much the map counts". Detail 1 allows 4x less movement, 0 allows 4x more, 0.5 normal.
   "99% similar" then means no point moved more than 1% x what its area allows; the preview also shows the plain similarity.

NEW IN 3.7.1: Terminal
 * A Terminal panel at the bottom of the page shows what Crayon Mode and the page report: errors with the file and line (red), steps
   that kept Blender busy and for how long (yellow), page problems and connection trouble (orange), loads and file opens (blue),
   command results (green). Copy all copies it for a bug report. The count next to it is the number of problems.
 * One broken panel no longer makes the whole page say "Blender is not answering": the panel is named in the status line and the
   Terminal. "Not answering" now says why: no reply for 8 s (Blender busy) or no connection (stopped, closed, or a new address).
 * Fixed: with no mesh loaded the page said "Blender is not answering" (the body composition panel failed on empty data).

NEW IN 3.7: Load when you're ready
 * Crayon Mode starts with no mesh. Select a mesh in Blender and press Load at the top of the page (the Deosin is used if no mesh is
   selected); Unload lets it go. The yellow dot means "running, nothing loaded".
 * Opening a .blend keeps the same page and address: only the mesh is let go. Press Load again; no second page opens.
 * Big meshes no longer freeze Blender: Crayon reads the mesh only after Blender reports a change to it, its rig or its shape keys
   (or after a command), not several times a second. A mesh over 300,000 vertices still takes a few seconds to load once.

NEW IN 3.6: Fixes for the 16 known bugs
 * Other rigs: body sliders, the Deosin starter and the test poses now work on any humanoid rig. Bones are matched to body parts by
   name (Deosin, Mixamo, Rigify, Blender metarig, Unreal, Unity/VRM), and the body is fitted to the Deosin's size and facing, so
   the sliders give the same shapes on a turned or smaller model. Set any part it can't find under Body shape > Rig bones (saved in the rig).
   Test poses turn bones about the body's own axes (they used to say world axes but used the rig's). Mirror L/R only pairs a bone with a
   real other-side bone (arm.L / arm.R, LeftArm / RightArm), not any name ending in L or R. A mesh with no rig no longer borrows Deosin_Rig.
 * Weights: Normalize, Limit to 4 bones, Fill unweighted, Smooth, the overlays and the check only count skin-weight (bone) groups;
   fat_*, muscle_* and bone_* groups are left alone. Weights are read once and kept until they change, so big meshes stay quick.
 * File > Open stops the old link first (no more second server). Blender text blocks named tool_* only run when Auto Run Python
   Scripts is on. The page's state is built on Blender's main thread. A command that times out is cancelled if it hasn't started.
 * The mirror follows the object's rotation and scale. The pose preview works with Subdivision or Mirror modifiers after the Armature
   modifier (it turns them off for the preview only and says so if it can't).
 * Undo: one Blender undo step after each change (not before it); a slider drag or pose drag is one step; view-only buttons add none.
 * Failed commands change nothing: Create sliders checks the rig before adding a Basis key, a starter paints before it makes groups,
   Rebuild skips empty groups. With no mesh you get "Pick a mesh first" instead of a Python error.
 * tools/example_starter.py uses link.write_group, so it works whatever folder the add-on is in. extras/build_zip.py makes the zip.
 * Page: triangles are sent only when the mesh's faces change (faster updates); quick Fat/Muscle and group Strength moves are never
   dropped; a token with odd characters gets a plain "forbidden" instead of a dropped connection.

NEW IN 3.5: Spikes, rows and one-by-one changes
 * New "Spikes" texture: sharp spikes that grow from single vertices. Settings: direction they lean toward, base (how wide the
   foot is), thorn (how thin and curved the point is), lean (tilt in degrees), plus vary, randomness and seed. By default they come
   in one row along the selection, so a strip of faces down a spine gives a crest. Spikes start taller than scales or bumps
   (height 1.5 x scale) with a short edge fade so the tips are not faded away.
 * Layouts for spikes, scales and bumps: "Scattered" (as before), "Rows across" (rings or lines across the Direction, like bands
   around an arm) and "Rows along" (lines that follow the Direction, like a crest). Row spacing, stagger (how much every second row
   shifts) and number of rows (0 = fill the selection) are on every layout that uses rows. Scattered bumps look the same as in 3.4.
 * One by one: in a spikes layer, or scales or bumps in rows, each feature sits on a vertex and can be changed on its own.
   Click "Pick single ones" (sidebar or page "Show in Edit Mode"): Blender switches to Edit Mode with that layer showing. Select
   vertices on or near the features you want, then Change (height, width and lean for just those), Remove or Restore them.
   "Reset all one-by-one changes" clears them. Changes follow each feature's position, so they survive changes of scale, height
   and detail, as long as the feature is still there.
 * Speed: spikes on a whole 13,000-face body at detail 3 take about 2 seconds, scales in rows about 6 seconds.
Notes: tested in Blender 5.3 and 4.2 headless and on the page in a test browser, not in the real Blender window yet.

NEW IN 3.4: Surface textures (first version)
 * Scales and bumps on any part of a mesh: select faces in Edit Mode, then pick a texture in the Crayon sidebar tab
   ("Surface textures"), in the Edit Mode Face menu or in the page's "Surface textures" section. Blender goes back to Object Mode
   so you see the result.
 * Detail is how many extra vertices the selected faces get (0 to 16 cuts per edge). "Auto" picks about 10 edges per scale or bump.
   Scale is the size of each scale or bump, height how far they stand out, and edge fade how softly they blend into the faces
   around the selection. Each texture has its own settings (scales: direction, length, width, lift, edge; bumps: size, shape),
   plus vary, randomness and a seed for a different layout.
 * Each texture is a layer kept on its own "tx_" shape key, so its strength slider (below 0 or above 1 works too) changes it
   without rebuilding. Changing scale, height or pattern settings rewrites the key; changing detail rebuilds the mesh from a
   saved copy (kept as "<mesh>.crayon_base"), keeping your other shape keys, vertex groups and the other texture layers.
 * If you edited the mesh by hand after adding a texture, a change of detail is refused so your edits are not lost. Tick "rebuild
   anyway" (page) or "Force" (Adjust popup) to rebuild from the saved copy. Removing a layer then keeps its vertices.
 * Bake applies the textures to the mesh and removes their keys and the saved copy. "Apply to mesh" in the sliders bakes them too.
 * Mesh size is capped: a texture that would add more than 1.5 million vertices is refused before anything changes.
 * For tool makers: link.register_pattern(id, label, fn, params) in your tools file adds your own pattern (see texture.py,
   pattern_bumps). It is cleared and added again when you reload your tools.
Notes: tested in Blender 5.3 and 4.2 headless and on the page in a test browser, not in the real Blender window yet.
Scattered scales still overlap untidily; use a row layout for tidy scales (3.5).

NEW IN 3.3
 * Presets and variants: save the whole look (body sliders, group scales, body composition) under a name, kept on the mesh in the .blend.
   Load it again, morph between two looks (below 0 or above 1 pushes past them), or roll random variants between two looks for
   crowds and enemy types ("Variety" decides how much each slider picks its own point).
 * Tape measure: height, width, depth and neck, chest, waist, hips, thigh and calf girths of the shaped body in its rest pose, in cm or
   inches, like a tailor's tape. With a rig, the chest and hips are the widest and the waist and neck the narrowest between the right
   joints, and arms hanging close to the body are left out. "Live" measures again as you move sliders; "Keep for compare" shows the change.
 * Symmetry colours (Weights and skin check > Symmetry): red where a vertex has no partner at its mirror position.
 * Mirror weights: copy one side's skin weights onto the other side, swapping left and right group names (shoulderL/shoulderR,
   arm.L/arm.R, arm_L/arm_R, LeftArm/RightArm). All groups or one. Ctrl+Z in Blender undoes it.
 * My poses: save a pose you made in the pose tester under a name (kept on the rig) and apply it again.
 * Bake to action: turn the current pose, or one loop of a test animation at the chosen speed, into a real Blender action named
   "Crayon <name>" (kept with a fake user, set to loop) to edit in Blender and export to Godot. Your rig's own action is put back
   unless you tick "put the new action on the rig".
 * Crayon shading (button or C): toon bands, pencil hatching in the shadows and ink outlines on a paper background, to judge the
   silhouette the way the game will show it.
 * Snapshot and Compare: keep a copy of the body, change it, then see the copy as an orange ghost over the body or side by side.
 * Picture view: Blender can draw the view as a picture (PNG) by itself, with no WebGL needed. The Picture button opens the current
   view as a picture to save or share. If the browser has no WebGL, or you add &img=1 to the page address, the whole view is drawn
   this way. The address is /api/view.png?t=<token> with options: view=front|back|right|left|top|bottom|three_quarter (or yaw, pitch,
   dist, tx, ty, tz, ortho=1 for any camera), w and h in pixels (up to 2000), crayon=1, wire=1, bones=0, overlay=0|1 and
   compare=ghost|side (after Snapshot). Scripts and tests can fetch it to check a look without opening a browser.
 * For tool makers: core.EXTRA_OVERLAYS lets a module add its own colour overlay (see symmetry.py).
 * For tool makers: core.EXTRA_GET adds a read-only address to the web server (see preview.py). It runs on the server's thread,
   so it must only read data that the main thread has already copied, never Blender's own data.
