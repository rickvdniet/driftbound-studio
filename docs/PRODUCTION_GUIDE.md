# Production guide

## Stages and gates
`CONCEPT_APPROVED → images → IMAGE_REVIEW → (approve) → masks/effects/layers → BUILDING_MASTERS → PREVIEW_READY →
(approve) → RENDERING → QUALITY_CHECK → FINAL_REVIEW → (approve) → READY_FOR_UPLOAD → UPLOADED_PRIVATE → (approve) →
PUBLISHED / SCHEDULED`.

Each approval stores a hash of the configuration it covers. Changing the image, effects or audio later invalidates the
preview approval and everything after it. A full render then refuses to start until you approve a new preview.
You can rebuild assets on their own: "Rebuild audio only" and "Rebuild visuals only" keep the other part.

## Animation (procedural, default)
The camera stays still. Every effect is **seamless by construction** over the loop length (`render.loop_seconds`, default 60 s, set per project with "loop" in section 3):
- Particles (rain, snow, embers, dust, bubbles) travel a whole number of screen heights per loop. Speeds are rounded to the nearest whole-number value.
- Flicker and twinkle use exactly periodic spectra.
- Slow fields (fog, clouds, caustics, water shimmer, vegetation sway) use *two-phase flow*: two offset copies crossfade with constant contrast, so any slow drift speed loops without a seam and without playing in reverse.

| Effect | Use for | Key params |
|---|---|---|
| `particles` kind `rain` | rain outside windows | count, speed [per s], size, angle, opacity |
| `particles` kind `snow` / `dust` / `embers` / `bubbles` | snow, floating particles, fire embers, underwater | count, speed, size, sway, wind, direction, color, streak (default 0: round; e.g. 1.5 stretches each particle along its velocity into a tail of 1.5 x its speed in px per frame, fading out along the tail; rain keeps its own streaks) |
| `window_droplets` | rain on glass (refraction + sliding drops) | count, sliders, radius, slide_speed |
| `stars` | twinkle of new and existing stars, optional drift | count, twinkle, drift_wraps (0 = still), radius |
| `fog` kind `fog` / `clouds` | mist, slowly moving clouds | density, scale, speed, color |
| `glow` kind `fire` / `candle` / `ambient` | fireplace light, candles, gentle light breathing | amount, radius, color |
| `caustics` | underwater light patterns | strength, scale, speed, sharpness |
| `shimmer` | water reflections (`axis: x`), foliage sway, candle-flame wobble | amplitude and speed as **fractions of the frame width** (`"units": "frac"`; 0.001 ≈ 1.9 px on a 1920-wide frame), scale, axis |
| `sway` | trees, bushes and plants bending in the wind: the crown moves as one piece around its trunk base, tips most, plus a small twig flutter; leans and pulses with the scene wind | pivot [x, y] (trunk base, fractions of the frame), axis [dx, dy] (up the trunk, default [0, -1]), amplitude (tips, default 2.5 px @1920), flutter (0.5 px), period_s (4.5), flutter_period_s (1.0), curve (1.5), edge_soft (3 px), wind ("scene" or "none"), units "frac" |
| `smoke` | chimney smoke: thin wisp that always starts at the source, rises, bends, fades out | source [x,y] (normalized; or bottom-centre of the mask), height, width [base, top], bend, rise, opacity, color, turbulence, wiggle, wavelength, wisps, fade_start |
| `window_lights` | distant house windows lighting up one by one: each separate polygon in the mask gets its own staggered, irregular schedule (never all at once) | rise_s (3), fade_s (4), hold_s [2, 10], events [1, 2] per window per loop, amount (0.35), color |
| `steam` | steam from a mug/teapot: soft short curls from the rim | same as smoke (defaults: shorter, 2 wisps, warm white) |
| `glass_reflection` | a faint mirror image of the room on window glass: the base image flipped horizontally, blurred, screen-blended into the mask; static and always drawn on top of every other effect (pan layers, snow, rain), never attached to a pan layer | radius (blur sigma as a fraction of the frame width, default 0.025 = 48 px @1920), opacity (0.10), tint (optional colour, e.g. "#FFB070"), tint_amount (0.35) |
| `pan_layer` | parallax for window views: a horizontally seamless RGBA strip (far valley, mountains, passing landscape) slides behind a mask such as `window`; imported via "Pan layer" with license | tiles_per_loop (whole number ≥ 1, default 1), direction (+1 = moves right, −1 = left), y_offset (top of the strip) and scale (strip height), both fractions of the frame height, opacity, z (order among pan layers) |
| `video_overlay` | real footage (fire, candles, water) blended into a mask; imported via "Real footage overlay" with license | blend (screen/add/normal), opacity, suppress (dims the painted original), black_point, brightness, crossfade_s |

**Scene wind** (`data.scene.wind`, set via the config API or `python -m app.cli.sway_setup`):
`{"direction": [1, 0], "strength": 0.027, "gusts": {"rate": 0.12, "seed": 1}}`. Strength is a fraction of the
frame width per second (the same unit as particle `wind` in frac). It drives every `sway` (lean downwind, size
scales with strength, pulses with gusts) and every audio `wind` layer with `"gust_source": "scene"`, so a gust you
hear is a gust you see. The gust signal is periodic in the loop length, so loops stay seamless.
Use `shimmer` for water and flames (indoors, no wind) and `sway` for anything that grows. Draw a sway mask with a
small margin of sky around the crown, so the outline can move; pixels outside the mask never move.

**Sizes and speeds are resolution-independent.** For particles (size, speed, sway, wind), sway (amplitude, flutter, edge_soft), fog (speed, speed_y), caustics (speed),
stars (radius), window droplets (radius, slide_speed) and shimmer (amplitude, speed), values with `"units": "frac"` are
fractions of the frame width (e.g. a speed of 0.026 is 50 px/s on a 1920-wide frame). Values without `units` are read as
pixels of a 1920-wide frame. Either way the 960 px frame preview, the half-resolution QA and the 1440p/4K final show the
same motion and sizes. Existing projects were converted automatically using their own render width.

**Pan layers.** The speed is derived, not set: in one loop the strip travels exactly `tiles_per_loop` × its
rendered width, so the end of the loop equals the start. The editor shows the resulting px/s @1920
(e.g. a strip of aspect 6:1 at scale 0.3 is 1944 px wide on a 1920×1080 frame; 1 tile in a 60 s loop = 32.4 px/s).
For a slower layer, use a lower scale or a longer loop; for a faster one, more tiles. The strip wraps around and is
sampled with sub-pixel (cubic) interpolation, so slow layers glide without 1-px steps. Pan layers are drawn right
after the base image (lower `z` first), below every other effect (snow, fog and glows stay in front).
The import checks that the right edge continues into the left edge and warns when it does not.
Strip widths are rounded to whole pixels per resolution, so the preview and the final differ by less than 0.1%
in speed; the motion is otherwise identical.

**Several pan layers on one mask** (e.g. far mountains and nearer hills in the same window): import each strip
into the same mask and give the far layer the lower `z`; layers are drawn lower `z` first, whatever their order
in the list (equal `z` falls back to list order, and the editor warns). Each layer has its own derived speed,
so for parallax let the near layer travel more per loop (more tiles, or a larger scale).

**Attaching effects to a pan layer.** Set `"attach_to": "<pan layer id>"` on another effect (the "attach to"
select in section 3) and it is drawn on the strip, so it moves with it, e.g. `window_lights` in the houses of
a passing village. Its mask is in **strip coordinates**: polygons from 0 to 1 across the strip's width and
height (write them in the mask JSON; the mask editor draws on the frame). Feather stays a fraction of the frame
width. Attached effects get their own QA rows where they apply (e.g. "Lit windows over time").

All effects also take `intensity`, `seed` and `mask`.
**Masks**: draw polygons on the approved image (normalized coordinates, so the mask is independent of resolution), import a PNG
(white = effect), use `rect`, `invert`, and `feather` (fraction of the frame width). Effects refer to masks by name.

The loop check compares the frame-to-frame difference across the loop boundary with the normal difference. A ratio
around 1.0 means seamless. Inspect the boundary yourself in the preview player too, since it loops.

## Real footage, drops, light and camera
All of these are off or unchanged unless you set them, so existing projects keep their hash and approvals.

**Footage overlays (`video_overlay` params).** `crop: [x0, y0, x1, y1]` (fractions of the source clip, applied before
the overlay is fitted into its mask, e.g. to centre a candle flame), `trim: [start_s, end_s]` (use only that part),
`speed` (0.25-4, e.g. 0.8 for a calmer flame), `loop_mode` (`"crossfade"` default, or `"pingpong"`: forward then
backward, seamless by construction) and `fps_mode` (`"blend"`: frames are blended when the clip has another frame
rate, e.g. 25 fps into 30 fps; `"repeat"`: the old behaviour, which repeats frames and stutters). New imports get
`"blend"`. The crossfade period is always chosen so whole cycles fit the loop, so there is no jump at the loop point.

**Flashes and glitches.** Every imported clip is scanned for single frames or short bursts (up to 1 s) that are much
brighter or darker than the second around them, and for hard jumps. The overlay row in section 3 shows them with
their times; "Use clean part" sets `trim` to the longest stretch without them, and qa_auto warns when one is still
inside the part you use. "Scan for flashes" rescans a clip imported before this existed.

**`window_drops`** (on a window mask): drops form at random places, grow, sometimes merge, some trickle down a short
way on a slightly wobbly path with a thin wet trail, then fade. Each drop refracts a blurred, shifted and flipped copy
of what is behind it. Params: `drops_per_minute` (60), `lifetime_s` ([12, 40]), `slide_chance` (0.3), `slide_speed`
([0.004, 0.012] of the frame height per second), `slide_distance` ([0.02, 0.07]), `trail_length` (0.05),
`trail_fade_s` (6), `size` ([0.002, 0.005] of the frame width), `refraction` (0.7), `highlight` (0.5: the glint and the
bright lower edge that makes drops readable on dark night glass). Seamless
(every drop lives on a circle of the loop length) and calm by design.

**Lightning, more natural.** New params on `lightning` (all 0/off by default, old look unchanged):
`shape` (0-1: the flash is brighter towards one side or the top of the window, random per flash), `clouds` (0-1: a
cloud texture that lights up unevenly), `min_pulses` (e.g. 2 or 3: a quick double or triple flicker), `glint` (0-1: a
short highlight on the window drops and glass during the flash) and `spill_mask` (a mask name, e.g. curtains, sill
and floor near the window: the room spill then only lands there, strongest nearest the window, instead of an even glow).

**Light that follows the footage.** On a `glow`: `"follows": "footage_12"` (the id of a `video_overlay`) takes the
flicker from that clip's real brightness, smoothed over `follow_smooth_s` (0.15 s). Linked event bumps
(`link: "log_pop"`) still add on top. Use it for floor, hearth and walls with the fire clip, and table and cup with
the candle clip.

**Dust in the light.** On `particles`: `"lit_by": "<mask name>"` or `"lit_by": "glow"` (the area of all glows) makes
particles bright only where they pass through that light, `lit_min` (0.15) elsewhere.

**Camera drift** (optional, off by default): `animation.camera = {"zoom": 0.012, "focus": [0.4, 0.6], "drift": 0,
"cycles": 1}`. A slow push-in and pull-out of at most 2% (1-1.5% is barely visible), towards `focus`, plus an
optional tiny drift (`drift` 0-1 of the zoom margin). It returns exactly to the start frame at the loop point; qa_auto
checks that (blocking).

**Camera with depth** (parallax). Click "Make depth map" in section 3 (setup: SETUP.md, "Depth maps"), then raise
"depth". Config: `"camera": {"zoom": 0.02, "drift": 0.6, "parallax": 0.6, "depth": "projects/<id>/images/depth/x.png"}`.
Near things make the full move, the far background almost none, so a painting reads as a real space. White = near, and
a hand-made PNG works too. Object edges stretch softly by a few pixels; above ~0.7, check straight lines near big depth
steps. Make a new map after approving another image.

**Check now, undo, duplicate, update (no command line).** "Check now (no build)" in section 5 runs the automatic
picture checks on the current settings in a minute or two, so a loop jump or an invisible effect shows before the
long build; the sound levels are still only checked in a build. "Undo: earlier settings" keeps named snapshots and
automatic ones from before your changes (one per 5 minutes at most, the last 40) and restores them; a restore is a
settings change, so a preview of other settings needs a rebuild. "Duplicate" (top right) makes a copy to experiment
on. The version under the logo has "Check for updates" and "Download update"; restart the studio afterwards.

**Light rays that react to lightning (optional).** Give a `light_rays` effect `"link": "lightning"` (the name of the
flash schedule). The rays then rise softly with each flash and fade in about a second: `flash` is the strength
(default 0.8), `flash_fade_s` the fade (default 1.0). Without `link` nothing changes. The reaction is counted in
the brightness pumping check, so keep it soft.

**Taps on the glass (sound layer `glass_taps`).** Single taps on the window pane on top of the steady rain. Never a
rhythm: moments, level, tone and left/right position differ per tap, and it is new over the whole video, not per
loop. `per_minute` (40), `softness` 0-1 (0.6; higher is duller and quieter), `character` "rain" or "dry_snow",
`position` (-1 left to 1 right, where the window is), `pan_width` (0.35). `"gust_source": "scene"` gives more
taps during the scene's wind gusts. Start around gain -18 dB and listen; it should be barely there.

**A rare living detail (effect `living_detail`).** One small thing that moves only now and then and is exactly
still in between: `kind` "curtain", "lantern" (hanging, swings a little), "page_corner" or "snow_from_branch".
Draw a mask around the thing itself (for snow: the branch tip plus the space below it where the snow falls), set
`pivot` [x, y] to where it hangs or is attached and `axis` to the direction of its free end ([0, 1] hangs down).
`amplitude` (px at 1920 wide, default 5) or `swing_deg` (lantern, default 0.6), `duration_s`, `per_loop` (default 1).
Every moment starts and ends in the resting position and never crosses the loop point. When: its own seeded
moment, `"wind": "gust"` (at the strongest gust of the scene wind) or `"link": "<schedule>"` (a scene event
schedule, also the way to give it a sound). With loop variations it is in the first loop and in about `share`
(default 0.5) of the others, so it does not come back every loop; this needs scene wind or an event schedule,
because only then the loops differ. Not for candles or fires: real flame footage already moves by itself.

**One light for the room (all optional, off by default).** Three settings make the effects share their light.
On rain or dust (`particles`): `"flash": 1.0` lights the particles up during a lightning flash where the flash
reaches (rain in the window is the striking one; 0.5-1.5), and `"light_tint": 0.6` gives them the colour of the
light they are in (dust near the fire turns warm, in the light rays cool). `"lit_by": "lights"` shows dust where
the glows and the light rays fall, not only the glows. On `lightning` with `spill`: `"room_shape": 0.6` makes the
flash light the surfaces that face the window more than those turned away (needs the depth map).

**A night that moves on (sound table, "Later in the night dB").** The picture loops, the sound does not have to.
Give a layer a negative value and it goes down by that much once over the whole video and stays there: thunder
-30 (the storm passes), rain -6 (it thins out), fire -5 (it settles), taps -12. The change runs from 30% to 80% of
the video (`night_from`, `night_until` in the layer) and never starts in the first 15 minutes, so the preview and
the start of the final stay the same. It only ever gets quieter, so the measured loudness is never exceeded.

**Heard through the window (sound table, "Outside").** 0.6-0.8 on rain, wind and thunder outside holds back their
highs, as glass does, while the fire and the taps on the pane stay clear. 0 is unchanged. Together with "in room"
switched off for those layers the room sounds like a room.

**Sound library.** Under the import fields in section 4, "Reuse a recording from another project" lists every
licensed recording and one-off sound you imported before, each file once, with licence and length. "Add to this
project" copies the file and its licence record and adds it as a looping layer or to the occasional sounds. A real
recording of a fire or of rain sounds better than the built-in one: import a good one once and reuse it.

**Weather that differs from loop to loop.** With loop variations (`scene.variations` 2 or more), set
`scene.weather = {"low": 0.4}` (section 3, "Weather between the loops"). The first loop is the weather as you set
it; every other loop gets its own lighter level, down to `low`. Tick "follows the weather" on the rain or snow
(fewer drops in the lighter loops) and "follows weather" on the rain sound (quieter in the same loops). The change
happens in the last 12 seconds of a loop (`change_s`), so every join stays smooth. The picture repeats after all
variations; for a change over the whole night use "Later in the night" and the daylight change below.

**Reflections on a shiny surface (`surface_reflection`).** Draw a mask over a polished floor, a table top or a
wet street and add this effect on it. It mirrors the light that the other effects add above the surface (the
fire's flicker, the flames, a flash in the window) downwards about the far edge of the mask, soft and drawn out
towards you. The painted picture is not changed while nothing moves. `strength` 0.2-0.4 for wood, 0.6-1 for wet
stone; `blur` for a rougher surface; `image` above 0 also mirrors the painting itself (a polished look). The mask's
upper edge must be where the surface ends (where floor meets wall), or set `mirror_y`.

**Daylight over the whole video (section 3).** "Night to dawn" or "dusk to night" changes the picture once, slowly,
near the end of the video (`scene.daylight`: `to`, `strength`, `outside_mask`, `from`, `until`). Choose the mask
through which you see the sky: that part changes most, the room around it a little. The loop is not rendered
again. In the full render the Studio makes one copy of the loop in its end state, fades the loop into it over the
chosen time and joins the parts without re-encoding the rest. The start of the video equals the preview and the
change never starts in the first 15 minutes. It is part of the preview approval: after switching it on, rebuild the
preview (sound only is enough) and look at the sample "start, halfway, end" above the preview. Cost: the minutes
of the change are encoded again, so a 58-minute dawn adds roughly the time of encoding one hour of video. It is a
grade of the finished picture, not new lighting: shadows stay where they are and lamps and fire keep their
brightness. Combine it with "Later in the night" for the sound.

**Make it real (card above "Undo").** Looks at the scene's effects, sounds and masks and lists the realism
settings that fit: rain and thunder heard through the window, a night that moves on, rain lit by the flash, dust in
the colour of the light, a flash that follows the room, light rays that brighten with lightning, and, as extras you
choose yourself, taps on the glass, reflections, a living detail, weather between loops and the dawn. Suggestions
that only connect things the scene already has are ticked; those that add something new are not. They are rules
of thumb from the settings, not a measurement of the picture, so judge the result in the preview. "Apply" makes
one settings change with a snapshot before it ("Undo"); the preview has to be rebuilt and approved again.

**Dawn with a second picture (section 3, Daylight; off by default).** The third daylight option uses a second
image: the same scene in the morning. Import it under "Morning version of the image" (with its own licence) or pick
an image that is already in the project. The Studio resizes it and lines it up with the approved night image, shows
how much of the edges (walls, window, furniture) coincide, and gives a night/morning slider to check by eye. Below
55% the build is blocked, because halfway the change you would see double edges; the score is an estimate, the
slider is the judge. You approve the morning image yourself. The preview build then makes two loops with the same
length, seeds, event moments, camera movement and loop variations: the night loop from the night image and the
morning loop from the morning image. Per effect you can set "morning ×" (0 = off, for example lightning; 0.5 =
half) and for light effects a morning colour; per sound a "morning dB" that is reached while the picture changes.
A loop that is still current is not built again: when only morning settings change, only the morning loop is
rendered. The preview shows the whole change in 30 seconds, stills at 0, 25, 50, 75 and 100%, and checks for
sudden brightness steps and double edges at 50%. The full render copies the night loop without re-encoding,
encodes only the cross-fade (blended in linear light, so the middle is not grey), and copies the morning loop;
afterwards it checks every join for jumps and that picture, sound and the planned length are equal. Start and end
are percentages of the video (default 86 to 98), rounded to whole loops and never in the first 15 minutes.
"Estimate extra time and disk space" measures the cross-fade speed on your computer; do not press it during a
build. A pan layer (the landscape passing behind a window) can get a "morning strip": the same landscape in
daylight, with the same shape as the night strip so it moves at the same speed. Make it as an edit of the night
strip, so hills and trees are in the same place while the two fade. Without one, the night strip is used in the
morning too. Flames from footage are the same frames in both loops, so they cannot look double; a glow that is weaker
in the morning simply fades down. The morning image and all morning settings are part of the preview approval.

**YouTube check.** YouTube re-compresses every upload, and dark scenes with fine rain, dust or grain lose the
most. "YouTube check" in section 5 renders 6 s at full resolution, re-encodes it as VP9 at about the bitrate
YouTube uses for that resolution, and shows per effect how much of its movement is left, how much of the dark
picture went flat, and a side-by-side clip in real pixels. Under 60% left is a warning, under 35% a problem:
make the particles larger or brighter, or render at 1440p, which gets roughly 2.5 times the bitrate. The bitrates
are rough estimates (2.3 Mbit/s at 1080p, 6 at 1440p, 12 at 4K), not YouTube's published numbers, and the encoder
is not YouTube's. The check changes nothing.

**Before/after and close-ups.** Under the frame preview in section 3, "compare with" shows the same frame without
one effect (or without all) behind a divider you can drag. "5 s close-up" on an effect renders five seconds of that
effect's area at full output resolution, with every effect on and no sound, starting at the frame preview's time:
the real size and speed of rain, dust or flames in about a minute. Neither changes anything.

**One-click sound fixes.** When the audio check advises to cut a layer's rumble or to change the level of thunder
or another occasional sound, a small button next to the advice applies exactly that value to that layer (the old
settings stay under "Undo"). Then use "Rebuild audio only". The level advice is a rule of thumb: listen.

**Diagnostic export.** "Diagnostic export" (top right of a project) downloads one zip of under 1 MB: settings, the
stored check results, the image and three composed frames at 1280 px, masks and depth map at 640 px, and 30 s of
the preview sound around its loudest moment. Footage, imported sounds, videos and keys are not in it and folder
names are removed. Upload it in a chat when you want a problem looked at on the real scene.

**Scene recipes.** When a scene works, save it ("Scene recipes" card, above section 3) and start the next video of
that kind from it. A recipe holds the effects with their settings, the look, the camera move, the linked events with
loop variations and the generated sound layers. It does not hold what belongs to one image or one project's files:
mask shapes, footage overlays, pan layers, imported sounds and the depth map; applying keeps those as the project has
them and tells you which masks to draw. Glows that followed a footage clip come back with their own flicker: set
"follows" again after importing a clip. Recipes are files in `workspace/recipes/`, so you can copy or edit them.
Applying is a config change (an approved preview needs a rebuild) and is refused from the final render onwards.

**Light rays.** Effect `light_rays` on a window mask: soft shafts of light falling into the room, streaked like light
in dusty air, breathing slowly. `angle` is where the light travels (90 = straight down, 45 = down and right),
`length` how far (fraction of the width), `strength` 0.1-0.25, `color` (default cool moonlight; `#FFE2B0` for sun).
Give dust `"lit_by": "<the window mask>"` so it sparkles inside the shafts.

The check "Stays inside its mask" does not apply to light rays (they leave the window by design). For a preview
checked before that rule: `cd backend && .venv/bin/python -m app.cli.requalify <project-id>` updates the stored
result without rendering; settings, preview and approvals stay as they are.

**Behind things.** Any effect takes `"behind": 0.6` (needs the depth map): it is drawn only behind what is nearer
than that depth (0 = far, 1 = near), with a soft edge. Dust then drifts behind the armchair and mantel instead of
over them, and fog stays behind the near trees. Find the value by trying 0.4-0.8 in the frame preview.

**Firelight with shape.** On a fire or candle `glow`: `"shape": 0.5` (slider "room shape") lets the depth map shape
the light: surfaces facing the flame get more, surfaces facing away less, so a mantel, chair or book spine reads as
solid. It shapes both the flicker and the light that is always there: surfaces turned towards the flame become up
to 35% brighter (at shape 1), those turned away darker; flat walls stay as painted. Use 0.3-0.6; at higher values,
soft outlines can show where the depth map's edges don't match the artwork exactly. Costs nothing per frame. The depth
map is `animation.depth` (set by the slider).

**Dust that is hard to see.** Two settings take most of the brightness, more than opacity or size: `depth_blur`
(default 1.2) spreads the far half of small motes over several pixels, try 0.3-0.5; and with `lit_by`, `lit_min`
(default 0.15) is how bright dust outside the light is drawn, try 0.25-0.4. The check "Visible" judges lit dust only
where the light falls.

**Look** (finishing pass, off by default): `animation.look = {"bloom": 0.5, "vignette": 0.4, "warmth": 0.25,
"contrast": 0.15}` (also `saturation`, and `bloom_threshold` 0.4: lower = more things glow). It works on the whole
frame, effects included, so fire and candle light spill softly and pulse with the flame. `contrast` also deepens the
dark parts: keep it low in night scenes. Costs ~0.2 s per 1440p frame per worker with everything on.

**Colours.** Masters are encoded and tagged as BT.709 (HD). Masters built before this change used the old SD matrix
without tags, so players showed greens ~10% too dark. They stay as they are until you rebuild their preview.

**Fast preview.** "Fast preview (half res, one loop)" in section 5 builds one whole loop at half resolution with every
effect and the sound, without touching state or approvals. Good enough to judge the look; not approvable.

**Checking a footage loop frame by frame.** `cd backend && .venv/bin/python -m app.cli.overlay_seams <project-id>`
measures every footage overlay over one whole loop in memory (about 15 s): the step at the loop point, at each
pingpong turnaround and at the clip seams inside the loop, against the clip's own median step and spread. A
skipped frame shows as about 2x, a held frame as 0x. Add `--video <preview or master .mp4>` to print the same steps
as they are in the encoded file next to the in-memory ones, around the loop point and each turnaround: equal columns
mean the encoder adds nothing (measured so with libx264; not yet measured with Intel QSV). Grain matters: a frame
that is a blend of two clip frames has softer grain than a whole one, so pingpong plays whole clip frames when the
trip is within 2% of the clip's own speed (a trip a few frames longer than the clip shows that many frames twice),
and with `fps_mode: blend` it starts one frame into the clip. The QA seam check compares the loop point
with the median of 24 frame steps spread over the loop; for real footage it also passes when the loop point lies
within the area's own step range (flames step unevenly; a loop point above 4x the median always fails).

**Trying things on a copy.** `cd backend && .venv/bin/python -m app.cli.copy_project <project-id> [<new-id>]` makes a
copy with the same config, masks, image approval and imported assets, without preview, final or publish approvals.
Add `--dry-run` to see what would be copied.

**Fixing a small detail in the image (inpaint).** Draw a small mask around the detail in section 2, then on the
image: "Fix a detail (inpaint)", choose the mask, describe what should be there, "Redo area". The local ComfyUI
redraws the masked area; only that area (feathered) is taken over. The result is a new candidate (labelled
"inpainted from #id", with the mask file and prompt recorded); the original image stays. Approve the new one if you
like it. Needs `comfyui_inpaint_workflow` (docs/SETUP.md section 5).

## Visual quality: resolution, upscaling, grain
- **Output resolution** (section 3 → "output"): 1080p, **1440p (default for new projects)**, or 4K. YouTube
  serves 1440p/4K uploads with better codecs, so they look sharper even to 1080p viewers. Cost: master build time
  grows with pixels (1440p ≈ 1.8x, 4K ≈ 4x of 1080p). Final assembly time hardly changes (stream copy).
- **Upscale the image first** ("Upscale to 4K" on the image, then approve the upscaled copy). A 1672 px image
  stretched to 2560/3840 px looks soft. Real-ESRGAN gives real detail; the Lanczos fallback only enlarges.
- **Grain against banding** (section 3 → "grain"): dark gradients (night skies, shadows) get "stair steps" after
  YouTube compression. Light grain breaks them up. It costs bits (measured, 8 h at 1080p, calm space scene):

  | grain | bitrate | 8 h file |
  |---|---|---|
  | 0 | 0.9 Mbit/s | ~3 GB |
  | **0.002 (default)** | 1.8 Mbit/s | ~6 GB |
  | 0.003 | 3.5 Mbit/s | ~13 GB |
  | 0.005 | 7.2 Mbit/s | ~26 GB |

  1440p is ~1.5–1.8x these sizes. Peak bitrate is capped per resolution (1080p 8, 1440p 12, 4K 20 Mbit/s).
- **Quick check** (section 5): 10 s at half resolution in about a minute, effects and sound, to iterate before
  the full build. It is not approvable and changes nothing.
- **Parallel rendering**: masters render on all CPU cores but one (limited by free RAM; `render.workers` in
  Settings overrides it). Output is bit-identical to single-core rendering.

## Audio synthesis & mixing
Generators (`backend/app/media/synthesis/generators.py`), each seeded and streamed in 1 s chunks:
`noise` (white/pink/brown), `hum` (drifting harmonics + noise, spaceship/mechanical), `ventilation`, `wind` (sweeping
band-pass + gusts), `ocean` (independent L/R wave envelopes + foam), `drone` (slow breathing partials), `rain` (hiss +
individually synthesized drops), `fire` (roar + crackles; synthetic approximation), `rhythm` (rail-joint clack pairs
with jitter), `thunder` (rare, slow-attack, low-passed: safe for sleep), `underwater` (pressure bed + bubbles).

**Thunder and rumble.** The thunder (and fire) synth is mostly rumble below 30 Hz: nobody hears it, but it fills the
headroom and pushes the whole mix into the limiter. Set "hp" to 40 on that layer in the sound table (new thunder
layers start with it; existing projects keep their sound until you set it). The audio check lists, per layer, the
loudest 3 seconds against the bed (the sound that is always there) and the share of energy below 30 Hz, says in how
many seconds the limiter worked and which layer was loudest then, and warns when an occasional sound is more than
3 dB over the bed or more than 20 dB under it, with a gain suggestion (rules of thumb: listen at the moment it names).

**Room.** `audio.room = {"amount": 0.2, "size": 0.4}` ("room" and "size" above the layer table) puts the sounds in
a room: a soft reverb, size 0 = small study with books and wood (0.3 s), 1 = stone hall (2 s). 0.15-0.3 sounds natural.
Untick "in room" (`"dry": true`) for sounds from outside, like rain behind the window. Adds ~4 min to an 8 h render.
The loudness is measured with the room, so the target stays the same.

**Slow ebb over the hours.** Per layer `arc_db` and `arc_period_min` ("Slow ebb" in the layer table): the layer
slowly drops by up to `arc_db` (at least half of it) and comes back once per period, a different depth each time. Rain with 8 dB over 40 min
eases off and returns, so hour 5 does not sound like hour 1. It starts at full strength, so the preview is the loudest
moment and the final never gets louder than what was measured and approved. Use different periods per layer (rain 40,
wind 25) so they don't move together. Leave thunder and linked crackles at 0: their flashes stay on screen.

Per layer: gain, pan, high-pass, low-pass, slow seeded volume variation (`variation_db`, `variation_period_s`), seed, mute/solo.
Master: profile low-pass, loudness target (sleep ≈ −20 LUFS, focus ≈ −18 LUFS; these are product defaults, not YouTube
rules), soft limiter at the true-peak ceiling, fade in and out.

**Loudness and reproducibility.** The preview job measures the raw mix once, computes a master gain, and caches it per audio-config
hash. The final render uses the same seeds, chunk size and gain, so its first loop (`render.loop_seconds`) is sample-identical to the
approved preview (`test_audio_determinism_and_chunking`).
Procedural layers never repeat, so an 8-hour video has no audible loop. Imported recordings loop with an equal-power
crossfade and a seeded start offset.

Previews: per-layer stems (play together with mute/solo), a mix one loop long, and an optional 10-minute "long audio check".

## Linked events: lightning + thunder, fire flicker, occasional sounds
The picture is one loop (e.g. 180 s) repeated by stream copy; the sound is synthesized over the full length. A visible
event can only stay in sync with its sound if both come from the same schedule. So the scene holds named schedules
(**Linked events** card, stored in `data.scene.events`), and effects and sound layers *follow* one by name:

```json
"scene": {"events": {
  "lightning": {"per_loop": 3, "seed": 1, "distance": "distant"},
  "fire": {"per_loop": 14, "seed": 2},
  "log_pop": {"per_loop": 2, "seed": 1}
}}
```

- A schedule is a seeded list of moments inside one loop. Same seed and loop length, same moments. Moments are spread
  out (no rhythm) and placed so that the event, its delay and its fade end inside the same loop cycle.
- Pictures use the moments directly and repeat them every loop. Linked sounds play at the same moments **in every
  loop cycle**, but each cycle sounds different: level, length, tail, muffling and pan are seeded per (layer seed,
  cycle, event).
- **Lightning** (`lightning` effect on the "window" mask, drawn after the other effects and before glass reflections, `link` = the schedule, default "lightning"): fast rise, slower
  fade, sometimes a double or triple flicker. Screen blend with a soft ceiling (`peak`, default 0.92): dark sky
  brightens a lot, bright areas little, nothing blows out. `spill` (0.1-0.25) adds a soft light on the room.
- **Thunder** layer with "follows: lightning" (`params.link`): one rumble per flash, after the flash's delay. The
  delay comes from `distance`: close 0.6-2 s, near 1.5-4 s, distant 4-9 s, far 7-14 s (or `delay_s: [min, max]`).
  A longer delay also sounds farther away: softer, slower and more muffled. A linked thunder layer only rumbles with
  flashes. Without `link` it works as before (random rumbles, no flash needed).
- **Fire**: a fire layer with "follows: fire" and a glow with `link: "fire"` share one flicker curve (built from the
  schedule's seed), so the roar gets louder when the glow gets brighter. Each scheduled moment is a loud crackle in
  the sound and a short glow bump (`bump`, `bump_fade_s`). The small crackles stay random.
- **Occasional sounds** (sound layer type `sparse`): short licensed one-offs (page turn, log pop, clock tick, creak,
  owl) added with "Add as occasional sound" (under 30 s, with licence metadata like recordings). Without a link they
  play at random moments over the whole length (`per_hour`, or `gap_s: [min, max]`, `min_gap_s`), with random level
  (`gain_db: [min, max]`), speed/pitch (`speed`) and position (`pan`). With "Plays: with linked event X" they play at
  that schedule's moments, so a glow linked to the same name (`link: "fire, log_pop"`) bumps with them. Samples are
  peak-normalised to -6 dBFS on load.
- Changing a schedule changes the preview hash (like any config change), so a preview approval is invalidated.
  Projects without `scene.events` keep their hash and approvals.
- The picture repeats exactly every loop, so 3 flashes per 180 s loop are 3 flashes at the same moments every
  3 minutes. **Loop variations** break that: `scene.variations: 4` ("Loop variations" in the Linked events card)
  builds 4 loops back to back in one master, each with its own event moments (freely placed, so one loop has two
  flashes close together and another a long quiet stretch). Everything else (rain, fire footage, camera) is the same
  in every loop, so the joins are seamless; the loop check measures every join. Thunder and crackles follow the
  variation that is on screen, and the sync check covers all of them. The preview shows all variations and the
  build takes that many times as long (4 variations of a 1 h build: 4 h). The final plays them in order and repeats,
  so events only recur every 4 × 180 s = 12 min. Variation 1 is the schedule the project already had.

**Stereo and positions.** The audio check names the layers that cause a stereo imbalance ("Caused by: 'thunder'
leans 3.7 dB left") and also warns when the mix is balanced but one layer leans more than 2 dB. "Auto centre" in
section 4 sets each layer's pan so it averages to the middle, measured on the stems of the last preview build (it
changes the audio config, so rebuild the preview afterwards). Per occasional sound: `pan` as a number or a range
(`[-0.3, 0.3]`, a new random position per event), or `position: "<mask name>"` to place it where its source is in the
picture (fire left, window right; ±0.1 around it). Thunder takes `params.pan: [a, b]` or `params.position`. Without
these the old pans stay.

**Rare sounds in the preview.** In a preview (and the quick check and fast preview), every occasional sound and every
unlinked thunder layer that would not occur by itself in that length plays at least once, so you can hear and check
it. The audio check lists them ("forced into this preview"). The final render is not affected: it plays sounds only
on their own schedule.

## Licensed recordings
Synthesis is weakest for birdsong, real crackling fire, streams and specific trains. Import recordings with:
license name, creator, title, source URL and evidence. Preferred: your own recordings, CC0, and CC-BY (attribution is added
to the description automatically). **Non-commercial or unclear licenses block final approval.** Never extract audio
from YouTube videos. Freesound and Pixabay assets must be checked one by one; "royalty-free" does not mean unrestricted.

**Cleaning a recording (file layers)**: `params.segments` `[[start_s, end_s], ...]` keeps only the clean parts
(times in the original recording), joined with equal-power crossfades (`segment_crossfade_s`, default 0.5). A third
value per segment, or `params.speed`, plays it at 0.98-1.02x (pitch and tempo together). `params.level_ride_db`
(e.g. 3) evens out slow loudness changes by at most that many dB. Stereo balance: the layer's pan slider.
The audio check lists loud transients (clunks), quiet stretches and a fade-out with their timestamps; with
segments it only reports what is still inside them.

## Rendering
1. Visual master: the approved image plus effects, rendered once (loop length × fps frames) to H.264 with closed GOPs.
2. Final: `ffmpeg -stream_loop -1 -i master.mp4` with **stream copy** for video. Audio is synthesized chunk by chunk and piped into
   AAC 192 kbps, 48 kHz. `-t` sets the exact duration and `+faststart` makes it web-optimized. Memory use stays flat.
3. Disk check before starting: the estimate is master size × repeats + audio bitrate × duration, plus a margin.
Durations offered: 30 s, 1 min, 10 min, 1, 2, 3, 4 and 8 h (YouTube's limit is 12 h; verify yours).

**Loop length.** `render.loop_seconds` (2-600 s, a whole number of frames at the project fps; "loop" in section 3)
is the length of the one visual master. Every effect, the gust signal and the pan layers are periodic in it.
The preview build renders one full loop, muxes a preview of the same length (the loop seam is in what you
approve), runs the loop check over it, and qa_auto samples frames spread over the whole loop (0, 5, 15, 30, 45 and
58 s for 60 s; scaled for other lengths). The audio gain is measured over one loop (at least 60 s). The final
render repeats that master by stream copy, so the 8-hour video uses the same loop. A longer loop (e.g. 180 s)
hides repetition better and takes about 3x as long to build as 60 s. Changing it invalidates an approved
preview, and the old visual master is no longer used: rebuild the visuals (a longer audio mix is fine).

## Automatic preview QA (qa_auto)
Every preview build ends with an automatic check of the rendered frames (before encoding, half resolution,
grain off). Results are in section 5 as a table (check, result, measured, target) with zoom crops per effect.
**Approve preview is disabled while a blocking check fails.**

| Check | Measures | Blocking |
|---|---|---|
| Seamless loop (per effect region) | jump at frame T-1 → 0 vs normal frame steps | ratio > 2 |
| Visible (per effect) | change in the effect's area, effect on vs off; particles: median peak change per particle (sparse snow is not averaged away) | < 0.25 (0-255); particles < 2.0 |
| Stays inside its mask | changed pixels outside the mask (light spill of glow excluded) | > 2% of its area |
| Plume attached / fades out | opacity just above the source in every sampled frame; opacity at the top | < 0.10 / warn |
| Real displacement (shimmer) | measured per-pixel motion (optical flow, 95th pct.), shown in output px and px @1920 | warn outside 0.3-6 px @1920 |
| Sway is coherent | shift along the bend direction of 6 blocks (low/mid/top x left/right of the trunk), each correlated with the tips | mid/top r < 0.8, or tips not moving most |
| Sway follows the wind | mean tip shift has the scene wind's sign (n/a without scene wind) | leans upwind |
| Real displacement (sway) | peak tip shift (outer 15% of the crown) in output px and px @1920 | warn outside 1-4 px @1920 |
| Real displacement (pan_layer) | horizontal speed measured from the rendered strip (phase correlation), px/s @1920, vs the speed the settings imply | sign wrong or off by > 5% |
| Lit windows (window_lights) | number lit over time (also for lights attached to a pan layer) | all lit at once |
| Static areas | change outside all effect areas (frame-wide light and lightning excluded; a fire/candle glow's area includes its light spill, ~3x its radius; a glass reflection never moves, so its area is still checked; a pan layer's area is its mask ∩ strip rows); a failure names the worst area (x/y range, time, nearest effect) and adds a crop | > 1.5 |
| Mask shapes | separate shapes vs polygons (feather merging) | for window_lights |
| Brightness pumping | whole-frame mean range over the loop (lightning excluded: it is checked on its own) | > 3 (warn > 1) |
| Flashes do not blow out the frame (lightning) | at each flash's brightest frame: brightest pixel the flash lit, and pixels it newly pushes to 254-255 | above `peak` or > 0.5% newly clipped |
| Every thunder has its flash / every linked sound has its bump | sound times from the linked layers' schedulers over one loop vs the flash / glow-bump starts read from the drawn curves; the window is the schedule's delay range ± 0.15 s | any sound without its visible cause |
| Audio | loudness, true peak, clipping, LRA, silence, stereo balance per 5 s, layer roles, accent events | errors |

Audio layer roles: set `"role"` on a layer to `bed` (continuous base, e.g. wind or fire), `texture` (hush, room
tone, gusts; should sit under the bed) or `accent` (bells, birds; may peak above the bed). For accent recordings
the check finds where the sound events actually are and warns when the preview has none or the first one falls in
the fade-in (change the layer's seed to move its start point).

Not automatic (phase 2): whether a plume clears a structure above it, window bars, and plausibility rules need
mask roles. Approval, rendering, hand-drawn masks and licensed audio are never changed automatically.

## AI review (Claude in Chrome)
Spec: `docs/AI_REVIEW_INTEGRATION.md` (sections 1-3 built). Prompt template: `docs/prompts/video_review.md`.
- **Copy AI review prompt** (section 5, with a Review/Apply choice) copies the template with this project's facts
  filled in (`GET /api/projects/{pid}/review-prompt?mode=review|apply`). Paste it into Claude in Chrome on the Studio tab.
  The facts also list which Studio features of the spec are not built yet, so the review uses its fallbacks.
- **Effect catalog**: `GET /api/effects` lists every effect type, each parameter (type, default, range, unit), and what
  it does not support. It is built from the `PARAMS` schema on each effect class in `effects.py`; a test checks that
  every parameter the renderer reads is in the schema. Add new parameters there.
- **Config validation**: `PUT /api/projects/{pid}/config` returns 422 for unknown effect types, unknown or misspelled
  parameters (with a "did you mean"), wrong types and out-of-range values. Only problems a save *introduces* are
  rejected: a problem already stored keeps saving and comes back in `config_warnings`. List them for all projects with
  `cd backend` then `python -m app.cli.check_configs` (read-only; safe while a render runs).
- **Frame preview with overrides**: `POST /api/projects/{pid}/frame-preview`
  `{"t": 60, "overrides": {"effects": {"snow": {"streak": 2.0}}, "add_effects": [...], "masks": {...}, "grain": 0},
  "crop": [x0, y0, x1, y1], "scale": 1.0, "format": "png"}` renders one frame with temporary settings and saves nothing.
  `scale` 1.0 is the full output resolution (default: 960 px wide, like the GET); `crop` is in frame fractions.
  Overrides are validated like a config save. The GET `frame-preview?t=` is unchanged.

## Licence evidence per asset
For assets whose rights rest on terms rather than a known licence (e.g. strips or images you made in ChatGPT), record
the evidence with **Edit licence** (project page: Provenance; or the Asset library), `PATCH /api/assets/{id}/license`
`{commercial_ok, source, tool, evidence_text, evidence_url}`, or for several assets at once:
`python -m app.cli.record_license <project> <asset ids> --tool ChatGPT --source user-generated --commercial-ok
--evidence-text "..." --evidence-url https://...` (add `--dry-run` first). The fields are merged into the asset's
licence (an asset without a licence name gets "custom", which needs the evidence), the previous licence is kept in
`meta.license_history`, the rights are evaluated again and, if the project's final QA already ran, its creative QA
is refreshed. No render, metadata or project state changes. Not built yet: inheriting evidence through
`license.derived_from_asset`.

## QA
Technical (blocking unless noted): streams present, H.264/AAC, resolution, 16:9, 48 kHz stereo, duration, A/V stream
alignment, clean decode over a loop boundary, true peak, YouTube size and duration limits, no silence in the first 10 min.
Warnings: loudness target, loudness range, black or frozen frames in the master.
Creative: usage rights for every used asset, loop seamlessness, perceptual-hash similarity to other projects, artwork
reuse, metadata limits and health claims, thumbnail size. Final human approval is always required.

**Builds**: building only "visual" or only "audio" keeps that master even when the other is missing; the job ends
as "master ready, no preview yet" and the next build of the other part makes the preview. One build can wait
behind a running one. Progress shows frames/min, an ETA from the measured speed, and when the worker last reported.

## SEO metadata
Five title candidates and one recommended title (≤100 characters), a description (environment, sounds, use, duration, credits,
AI-assistance note), and tags fitted to the 500-character limit. The playlist comes from the brand settings. Medical-claim words
("cures", "insomnia relief", ...) are flagged. Every edit is stored as a revision.

**Playlists**: metadata suggests a playlist only when it exists on the channel: in Settings → Brand → playlists,
add `"youtube_id": "PL..."` (or `"exists": true`) to it. **Thumbnail text** goes to the calmest corner away from
animated masks ("auto"), or to the position chosen in section 8. **Metadata after final approval**: saving a real
change asks first, because it reopens the final review. **Upload**: the "Upload privately" button only appears
when Providers → `youtube_publisher` is `"youtube"` (see docs/YOUTUBE_SETUP.md); with the mock publisher, upload
the exported package in YouTube Studio.

## Brand
All brand values (names, tagline, palette, channel description, playlists, thumbnail rules, watermark) live in
Settings → Brand. Thumbnails use the palette and Pillow's bundled font (Aileron, CC0). The handle `@DriftboundAmbience`
is **provisional**; availability is not checked by the app.
