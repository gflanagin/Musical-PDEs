# User guide

## Getting started

1. Open `index.html` in a desktop browser, or start the desktop app.
2. Drop an audio file (mp3, wav, ogg, m4a) anywhere on the page. You can also use **Song…** in the
   bottom bar to pick one, or **Demo** to play a demo track. The demo is synthesized unless a
   `demo.mp3` sits next to `index.html` and the page is served over http.
3. Change the settings in the side panel. The **Info** button explains every control.
4. Optionally, drop an image (png, jpg, svg…) on the page or use **Image…** in the bottom bar. See
   [Image](#image) below.

The audio is decoded and analysed in your browser. Playback is delayed by 60 ms, so the visuals line
up with the kicks instead of trailing them.

| Key   | Action                          |
|-------|---------------------------------|
| Space | play / pause                    |
| H     | hide or show the panels         |
| F     | full screen on / off            |
| R     | reseed the pattern (scatter the sand) |
| V     | VJ mode on / off                |
| E     | start / stop recording          |
| Esc   | close the Info dialog           |

## Graphics quality

In Stirred mode, **Cell budget** sets the maximum number of chemistry cells. The readout shows the actual dimensions.
**Auto** estimates the resolution your GPU can handle each time you open the page.
You can choose **256²**, **512²**, **1024²** or **2048²** on WebGPU. Larger grids allow finer patterns.
Switching resamples the live pattern and saves your preference in this browser.
The patterns keep their size in grid cells, so a finer grid shows smaller patterns. On WebGPU,
**Smooth fine grids** (off by default) averages the cells under each screen pixel when the grid is
finer than the screen, which removes the speckle at 1024² and 2048². This setting is also saved.

**Flow grid** (Flow and reaction, WebGPU) sets the flow resolution. Finer flow grids need more time
steps per frame. The percentage beside the menu shows how much of the requested flow speed the GPU
can sustain. It turns amber below 97%. If the flow reacts too slowly to the music, try a coarser grid.

WebGL 2 runs at 512² if WebGPU is unavailable. Losing the WebGPU device restarts the
pattern on WebGL 2 when available. To force WebGL 2, open `index.html?gpu=webgl`.

## Modes

Choose the mode at the top of the panel.

### Stirred reaction–diffusion (default)

Six audio bands (sub, bass, low-mid, mid, presence, air) stir a 2D fluid, each at its own eddy size.
Two chemicals react while the flow carries them.

- **Kinetics**: which reaction runs. Gray–Scott gives spots, labyrinths and waves. Brusselator gives
  Turing spots and stripes. Barkley is excitable: onsets launch waves that the flow tears into
  spirals. Complex Ginzburg–Landau gives spirals that break up into defect turbulence.
- **(F, k)**: the reaction's two parameters. With **Set by music**, brightness and loudness move them
  across the regime map. With **Set manually**, you set them with sliders or preset chips.
- **Pattern persistence** (Gray–Scott, off by default). In **Set by music**, this reduces the
  kill rate as the pattern thins, giving existing filaments a chance to survive a breakdown.
  Leave it off for intentional fades. It adds no seeds of its own.
- **Turing crossing on bass returns** (Brusselator, off by default). In **Set by music**, enable
  it and wait for the detected times to appear. The analysis runs locally. The app briefly
  brings B below the pattern-forming threshold and raises it as bass returns. Some songs
  have no qualifying returns. A bass return can also occur outside a musical drop.
- **Flow and reaction**: how hard the music stirs (stir gain), how fast the flow evolves (flow
  speed), and how fast the reaction runs between kicks (idle reaction). A slow reaction under strong
  stirring looks marbled. A fast one gives crisp, separate blobs.
- **Flow pulse / Reaction pulse**: each kick briefly pushes the stirring or the reaction rate toward
  its "kick" value.
- **Kick shockwaves** (off by default): each kick sends out a ring from a random point. The ring can
  erase or fill in the pattern, push it around, or change the local reaction rate. Turn on **Show
  wavefronts** to draw the rings themselves.
- **Audio bands**: live meters and a gain multiplier for each band. **Only the strongest bands** lets
  only the N loudest bands stir the flow.
- **Vortex scale** in Flow and reaction and **Cluster scale** in Aggregation change the target
  spacing independently. At 2× the target spacing doubles. In **Audio bands**, set each band's
  base wavenumber k. Try sub at 14 and air at 2 to make bass drive fine detail and highs drive
  broad motion. Multiple bands can share a size. Meters show k divided by scale, rounded and
  limited to 1–21 for flow or 1–28 for clusters. These are preferred wavelengths, not exact
  counts of vortices or clusters. Resetting a mapping leaves gains alone. Presets save both maps.
- **View**: show the chemicals, the chemicals over the vorticity, the vorticity alone, or the
  tracers alone. You can also pick a colormap and a zoom (how many tiles of the periodic domain fit
  on screen; the slider is on a log₂ scale, from 1/16× to 4×).
- **Flow tracers** (under View, off by default): particles carried by the same flow as the chemicals,
  and by the wave push, drawn with fading trails. They show the streamlines and the mixing. Each
  lives 2–6 s and then reappears somewhere random. You can set the count, trail length, brightness
  and color (white, by speed, or by vorticity).
- **Geometry** under View applies to all three modes on WebGPU. Choose **Flat** (default),
  **Cylinder**, **Torus**, **Sphere**, **Möbius strip**, **Klein bottle** or **Torus knot**.
  The renderer wraps the shaded simulation grid around the surface, then applies the lens effects.
  Choose **Interior** to travel through the tunnel or look around the sphere. **Exterior** adds
  orbit tilt and camera distance. Set **Speed** to zero to stop the camera, or use negative
  values to reverse it. **Field of view** controls perspective and **Roll** rotates the frame.
  WebGL fallback keeps the flat view.
  - On torus knots, the pattern and interior camera follow distance along the knot's
    centerline. On the Klein bottle they follow a meridian through the neck, body and lip.
    A constant **Speed** gives steady travel along that reference path. The pattern can
    still stretch around wider sections of the bottle and on the outside of bends.
  - Pick a **Preset** for a surface, camera and six audio band assignments. Try **Undertow**
    to tighten the torus bend with the sub band, or **Corkscrew** for a trefoil whose tube
    opens with the bass. Changing presets resets geometry controls, band assignments and
    the free-running camera phase. It leaves the Studio kick bank and lens controls alone.
  - Under **Geometry by audio band**, select one destination per band and enter a signed
    offset in that control's units. A roll offset of -20 means up to 20 degrees clockwise.
    The band envelope includes its shared gain and saturates at full level. Offsets to the
    same control add together before kick curves apply. Uncheck **Enable band modulation**
    to hear the song without those offsets. Assignments for other surfaces stay dormant.
    Lobes, twist counts and repeats round to integers to keep the seams closed.
  - **Path offset** moves the camera along its route, with 360 degrees per lap. **Roll**
    turns the camera around its viewing direction. Try the **Slipstream** kick preset on
    a tunnel or **Orbit recoil** in Exterior. Select a 3D surface before using **Test view**.
  - In WebGPU Stirred mode, **Simulation domain → Automatic rectangle** fits one continuous
    pattern to a torus or knot, or to a Möbius strip or Klein bottle with **Match surface**.
    The aspect estimates the length divided by the width or mean tube circumference.
    **Along path** and **Around tube** repeat the pattern and adjust the automatic aspect.
    In Aggregation and Chladni the same two counts set how many times the square tile repeats
    around a torus, knot, or matched strip or bottle; Zoom is hidden there.
    A reversed seam requires an odd count along the path. The strip has reflecting edges
    and no repeats across its width. The bottle wraps around its tube.
  - **Surface diffusion** is on by default for these four surfaces in automatic and custom
    grids. It uses distances on the base surface for all four Stirred reaction models.
    Switch it off to compare against grid diffusion or to reduce GPU load. Audio, kicks,
    lobes and displacement change the picture while diffusion follows the base settings.
    Set both repeats to one for full support. Repeats that place the same pattern on
    differently curved regions automatically use grid diffusion.
    The readout shows the number of substeps and warns if extreme compression limits diffusion.
  - **Custom aspect** sets width divided by height. **Legacy square** restores square grids
    and whole-copy zoom for tori and knots. Grid dimensions round to 16-cell blocks.
    Audio and kicks can animate the view without reallocating the grid.
    Adjust **Field of view** for continuous magnification. A smaller torus
    **Bend radius** tightens the curve. **Tube radius** changes the width of the knot.
  - For cylinders, tori and knots, raise **Lobe depth** above zero to shape the tunnel.
    **Lobes** counts peaks around each cross-section and **Tube twist** spirals them along the path.
  - **Displacement** deforms the mesh using chemical concentration, crowd density or sand
    coverage, whichever field sets the colors (|vorticity| in the Vorticity view, trails in Tracers
    only). Negative values reverse the effect. The bumps follow the field cell by cell, and the
    mesh gets vertices in proportion to the cells along each direction (renders get up to one
    vertex per cell, live views about twice the plain mesh). **Smoothing** blurs the bumps, not the
    colors: 0 keeps cell-scale relief, 1 blurs about 2 cells, 3 about 14. Where the mesh is coarser than
    the cells, the bumps are also blurred to the vertex spacing, so a live view can look softer than its render.
    A one-sided surface has no outward direction, so the Möbius strip and Klein bottle become a
    sheet whose thickness follows the pattern, bulging equally on both faces; negative values
    thicken the background instead.
  - **Follow strip** rides above the Möbius ribbon. **Follow bottle** traces the Klein
    bottle's neck, body and rolled rim. Both cameras take two laps to return to their
    starting orientation. Choose **Exterior** to see the neck pass through the wall.
  - **Boundaries → Match surface** joins the left and right edges with a vertical flip.
    Top and bottom wrap on the Klein bottle and reflect on the Möbius strip. One full
    chart covers the surface, so use **Field of view** for magnification. The bottle's
    intersecting sheets stay separate in the simulation. Choose **Periodic + mirrored view**
    for the original periodic simulation and mirrored texture mapping.
  - Matched boundaries affect chemistry, waves, tracers and sand. Aggregation averages
    equivalent points on its periodic FFT grid, so switching surfaces can change the pattern.
    With automatic or custom rectangles the flow runs on a rectangle of the same proportions, so
    eddies stay round, and on a matched strip or bottle it runs on a double cover: it crosses the
    twisted seam without a break and slides along the strip's edges. The readout shows the flow
    grid. Changing surface or repeats restarts the flow, which spins up again within a second or two.
    Thin tubes such as knots cannot hold the largest eddies across their width, so the low bands
    drive jets around the tube instead. Legacy square keeps the square flow. Both switches grey out
    when the repeat counts rule them out.
  - **Surface flow** (on by default, with the same availability as surface diffusion) solves the
    flow on the curved surface itself: eddies keep their physical size as they move between the
    outside and inside of a torus or through the bottle's neck, and the surface's curvature enters
    the viscosity. Its readout shows the surface's conformal proportions, the shear of a knot's
    chart and the distortion of the computed map. Switching surfaces takes a moment the first time
    while the chart is computed. Switch it off for the flat flow on the chart.
- **Lens** (under View; in every mode, under that mode's view section): effects that reshape the
  finished picture without touching the simulation, each a switch with its slider on the same line,
  all off by default. The mode's **Zoom** sits at the top of this group.
  **Mirror**: left ↔ right, top ↔ bottom, four-way, or a kaleidoscope with 2–16 **Slices**.
  **Rotate** by a fixed angle and **Spin** in degrees per second (under the mirrors, if on).
  **Twist** swirls the centre (fading toward the edges). **Pinch ↔ bulge** shrinks or magnifies
  the centre, and **Kick pinch ↔ bulge** does it on each kick. Points that fall off the screen show
  a mirrored image in Flat mode. On 3D surfaces, Rotate and Spin turn the camera.
  Twist, Pinch and Kaleidoscope sample a wider view of the same scene. Only the
  Mirror controls deliberately reflect that view. Recordings include the lens.

#### Image

Load an image with **Image…**, by dropping it on the page, or with **Load image…** in the Image
section (under the reaction's settings). The image is used as a map of the reaction: outside it, the
reaction is moved to a setting where no pattern can live, so the pattern grows only inside it.
Inside, the image slows the flow that carries the chemicals and keeps re-seeding the spots the flow
has emptied. The flow drags pattern out at the edges and the kicks tear it, the torn pieces die
outside, and the image fills again. Onset seeds also land inside the image while it is on.

- Images with transparency use their alpha. Otherwise the darker or lighter part, whichever is not
  the background, counts as inside; **Invert** swaps them. The image fills 80% of one tile, so at the
  default zoom it repeats 2×2.
- **Strength** 1 means no pattern at all outside. Lower values let some through.
- **Hold**: how much the image slows the flow inside it (0.8 by default; 1 = the chemicals inside
  stay put). Lower values let the flow smear the image more.
- **Refill**: how often each emptied spot of the image is re-seeded (2 per second by default; 0 =
  leave it to the reaction alone, which in Gray–Scott often means it stays empty).
- **Seed from image** fills the image with fresh pattern at once. Reseeding (R, or starting a
  song) does this too.
- How full the image looks still follows the music. In quiet passages Gray–Scott sits where spots
  die, so the image is faint until the music gets louder. Ginzburg–Landau has no blank state:
  outside the image it turns to smooth phase waves.
- The image is kept in this browser until you press **Clear**.

### Aggregation–diffusion

A density field clusters at the scales of the loudest bands: bass makes large groups and treble makes
small ones. **Speed**, **Threshold** and **Pull** set how fast it evolves, when a band starts forming
clusters, and how strongly. Optional extras: kick pulse, kick shockwaves that sweep the density
along, and a peak cap.

### Chladni plate

A square plate is driven by the music at one point, like a plate on a speaker, and sand on it bounces
where the plate moves and comes to rest on the lines that stay still. Each resonance of the plate
(a set of modes with the same n² + m²) rings at its own frequency, proportional to n² + m², so higher
notes give finer figures: an octave up shrinks the figure by √2.

- **Shells at once**: how many of the strongest resonances drive the plate. 1 gives one crisp
  figure. Resonances are ranked by how far they sit above their own recent level, so the plate follows
  what changes in the music rather than the bass that is always there. A figure stays at least 0.6 s.
- **Pitch scale** moves every resonance in frequency. **Resonance width** is how far off its
  frequency a sound still rings a mode.
- **Bounce** is how hard the sand jumps (louder music bounces it more). **Settle** is how strongly it
  slides toward the still lines; higher gives sharper lines.
- **Kick knock**: a kick knocks the plate, and the sand jumps harder for the kick's length.
  **Kicks move the drive point**: a kick redraws a figure that has stood for 1.5 s by driving the
  plate from a new point.
- **Stir the sand** (off by default): the stirred mode's flow also drags the sand.
- **Scatter sand** spreads the sand evenly (also R). **Sand from image** pours it in the shape of the
  loaded image; the music then shakes it into a figure. With no music playing, it rests for 3 s first.
- **Sand** (top of Plate and sand): the number of grains (65 k – 1 M), their brightness and a short
  trail. **Show vibration** (bottom) adds a faint picture of the plate's motion.
- **View**: the colormap, the zoom and the lens. At zoom 1 one plate fills the screen's height; the
  neighbours are its mirror images.

## Presets

The **Presets** section has 16 slots. Click **Save current settings…**, then a slot. Shift+click a
slot to save straight away. Click a saved slot to glide to it over half a second. A preset stores the
simulation settings but not the mode, kinetics or view. Presets are kept in this browser. MIDI
**Export / Import** carries them to another browser.

## MIDI controllers

Any class-compliant MIDI controller works. DJ controllers get extra support (decks, jog wheels, EQs,
pads, crossfader). Serve the page over http (see the README) or use the desktop app, open the **MIDI controller** section
and press **Connect**.

- **Guided setup** asks you to move each control in turn: jog, jog touch, mode button, page button,
  EQs, trim, filter, pitch fader, five toggle buttons, eight pads, then the crossfader. Use **Skip**
  for anything your controller doesn't have. Keep the controller still for the first second, so
  controls that send on their own (such as motorized platters or noisy faders) can be ignored.
- **Deck modes**: each deck's mode button switches it between **Music**, where the visualizer ignores
  that deck so your DJ software keeps it, and **Visualizer**. Jog wheels swirl the fluid in either mode.
- **One deck on Visualizer**: the page button cycles Main → Bands (pairs, low 3, high 3) → View. The
  EQ knobs control whatever the page shows. Toggles turn effects on and off. Hold a toggle and turn
  an EQ knob to tune that effect. The pitch fader is **drive**, which pushes every intensity toward
  its maximum. Pads recall presets with a tap and save them with a 1 s hold.
- **Both decks on Visualizer**: deck A has Main / View and presets 1–8. Deck B has the band pages and
  presets 9–16. The crossfader morphs between the two decks' presets.
- **Chladni plate mode**: Main is Bounce / Settle / Resonance width and View is Zoom / Colors / Sand
  brightness. Toggle 1 is **Kicks move the drive point** (hold it to tune Kick knock, Stir the sand
  and Pitch scale) and toggle 2 is **Show vibration**.
- **Pickup**: after a page change, a knob does nothing until it passes the current value. This stops
  settings from jumping.
- **Learn** binds any extra control to any panel control. **Export** saves the whole mapping and the
  presets to a JSON file.

## VJ mode

Press **V** or **VJ mode** at the bottom of the panel. The panel is replaced by a small overlay. It
shows the song, the main settings, and each deck's current page, knobs, toggles and pads. A knob that
still waits for pickup shows in orange. Everything in the overlay also works with the mouse.

**Pop out** moves the overlay into its own window, which you may need to allow pop-ups for. Put that
window on your laptop screen and make the main window full screen (F11, or F in the desktop app) on
the projector. Only the
simulation shows there. Keys typed in the pop-out window act on the main window.

## Studio

Press **Studio** in the bottom bar (or **S**) to edit how the visuals follow one song. Studio shows the
song's waveform, the kicks found in it, and any automation lanes. Everything you change is saved for that
song (matched by file name and length) and comes back when you load it again.

- **Song row**: click or drag to seek. Scroll to zoom around the pointer, Shift+scroll to pan; **−**, **+**
  and **Fit** do the same. The view follows the playhead while the song plays.
- **Kicks row**: every bar is a kick; its height is the kick's strength. Click an empty spot to add a kick,
  drag a kick to move it (up and down changes its strength), double-click it to delete it. While **Use
  these kicks** is on, this track drives the kick effects instead of the live detector. **Reset kicks**
  goes back to the kicks as found.
- **Kick editor** lets you draw an independent response for each parameter. Leave **Use these kicks**
  on, choose **+ Parameter**, then enable **Custom envelopes**. Try Flow speed with a target of 3
  and a 180 ms Punch, then add Reaction rate with a target of 0 and a 120 ms Sustain.
  Click to add points, drag to move them, Shift- or Alt-drag a segment to bend it and double-click
  an interior point to remove it. Copy and paste transfer just the shape, preserving the new length.
  Each kick restarts ordinary curves. At 0% the parameter follows its automated base.
  At 100%, Target sets a value, Add applies an offset and Multiply scales the base by the chosen factor.
  Uncheck a parameter to restore its built-in response. Sand motion scales the plate's normal movement.
  Wave emission controls the gate on bass-driven shockwaves and requires waves to be on.
  Curves are saved with the song and included in Studio exports.
- **Test view** plays the selected view curve once, even with the song paused or custom envelopes
  turned off. The readout shows the base value and the value sent to the renderer. If Multiply
  starts from zero, choose Target or Add. **Custom kicks only** keeps your routes active and
  mutes the built-in kick pulses, low-band boost, phase scrambling and plate jumps. The underlying
  simulation, audio bands and automation lanes still run. This switch is saved per song.
- **Kick types** live in nine numbered slots per song. Open **Kick editor** and choose **+ Type**
  for a blank set of envelopes or **Duplicate** for an independent copy. Edit the name and marker
  color next to the type picker. New kicks use the edited type. Changing the picker alone leaves
  existing assignments intact. Deleting a type moves its kicks back to slot 1.
- **Assign kicks** by clicking a marker, Shift-clicking a range or Ctrl-clicking to toggle hits.
  White ticks mark the selection. Use **Select** to pick all kicks of the edited type or every
  second, fourth or eighth kick starting at the anchor. Click a numbered type below the track,
  right-click a selected marker or press **1–9** to assign. Escape clears the selection.
  Each new kick takes over ordinary envelopes. Unassigned parameters use their usual response.
  **Reset kicks** also resets assignments, while keeping the bank.
- **Kick presets** replace the envelopes for the type and scope shown in the editor. Inherited
  settings still apply. **Undo preset** restores the previous settings before further edits.
  Enable **Custom envelopes** to see the responses. Previously saved curves stay as you edited
  them. To use a revised preset, select it again.
  - **Pulse and bass** includes Soft pulse, Punch & freeze, Reverse bass, Double impact, Long sub
    and Rolling bass. At 200 BPM, Reverse bass puts the bass and vortex swell about halfway
    between quarter-note kicks. The timings are fixed in milliseconds. Adjust Length for other tempos.
  - **Color and motion** includes Color drift, Spiral, Quarter turn, Spin burst and Prism steps.
    Prism steps keeps a 60° color shift and a −15° rotation per hit at 100% intensity.
  - **Stirred chemistry** includes Vortex split, Ink tide and Gray-Scott lace. Vortex split
    strengthens the local swing in all four reaction models. Ink tide suppresses it while the
    vortices expand. Gray-Scott lace briefly lowers the kill rate.
  - **Shockwaves** includes Aftershock and Hollow ring. Turn on shockwaves in the main panel.
    Aftershock emits two pulses. Hollow ring pushes the pattern outward and briefly erases
    material at the wavefront in Stirred.
  - **Aggregation and Chladni** includes Sand & clusters, Aggregation · fission and Chladni · rattle.
    Fission favors finer clusters. Rattle shifts the pitch between two knocks.
  - **Stirred · optional layers** includes Tracer ribbons and Stencil break. Enable tracers for
    the first or load an image for the second.
- **Sections** appear between the waveform and kicks. Drag through empty space to draw one, or use
  **+ Add** at the playhead for up to eight seconds. Drag the middle to move it or an edge to
  resize it. Sections cannot overlap. Hold Alt to bypass snapping. Click a section to edit its
  name, color, time bounds or intensity. Intensity scales all types in the section from 0% to
  200% for the parameters supported by the kick editor. Discrete actions like phase changes
  are separate. A kick belongs to the section where it starts, even if its tail crosses the end.
- **Apply to** chooses the whole song, a section, or a single selected hit. For a one-off accent,
  select one marker and choose **Only kick at…**. A white dot above the marker indicates an
  override. A dot in the parameter list marks a local setting. Each parameter uses its individual
  kick setting first, then the section's setting for that type, then the song's type setting.
  **Reset parameter** restores inheritance. **Clear overrides** clears the current scope for the
  edited type or hit. Type names and marker colors are shared across the song.
- **Waveform reference** works after you add a kick parameter. Select one kick marker and choose
  **Wave + envelope** to see the blue waveform and dashed green amplitude behind your editable curve.
  The reference ends at the next kick. **Fit length** sets the parameter duration to the available
  audio, up to five seconds. Use the offset in milliseconds to trim a lead-in or inspect an earlier
  attack. Selecting the marker chooses the audio source. **Apply to** still determines which kicks
  you edit.
- **Import sample** opens a separate audio reference. You can also drop a WAV directly onto the kick
  editor. The song stays loaded. Switch the source back to **Selected kick** to compare it with the mix.
  The sample is temporary. Captured curves are saved with the song and in Studio JSON.
- **Capture** replaces the selected curve with editable points from the normalized amplitude envelope.
  Try Kick body for the punch, Sub + bass for the tail, or Click for the transient. Custom Hz lets
  you enter both cutoffs. Smoothing sets the RMS window and Gain scales the normalized curve.
  Choose the number of points with the detail menu and use **Undo capture** before further edits.
  Ordinary curves end at zero. Accumulate keeps the measured endpoint, which you can drag vertically.
- **Accumulate** is available for Rotate, Twist, Color shift, Spin, Camera roll and Path offset. Kicks overlap. A curve ending
  at 50% keeps half its amount after every hit. For example, set Rotate to 30 degrees with an endpoint
  of 100% to turn another 30 degrees on each kick. Negative amounts reverse direction. Use **Quarter turn**
  for a 90-degree step. Seeking recalculates the offsets from the song start, including section intensity.
- **Spin** controls additional angular speed in degrees per second. Add gives a burst of speed, keeping
  the angle reached at the end. Try **Spin burst**. Accumulate can also keep the extra speed, so a
  5 degree/second increment ending at 100% adds 20 degrees/second over four kicks. Use a small amount
  or a second kick type with a negative amount to keep the picture from spinning too fast.
- **Camera speed** adds a burst of travel in degrees per second. Its integral stays after
  the curve ends. Seek to reconstruct the kick contribution to travel and roll. The base
  speed and band-driven speed run on the animation clock. For motion controlled entirely
  by kick timing, set Speed to zero and clear Camera speed from the band assignments.
- **Band gains** apply before the strongest-band ranking in all three modes. Try boosting sub and
  ducking air on the same kick. In the Vortex and Cluster groups, each band can also move to a new
  wavenumber. Scale divides that number before the solver rounds it to an integer. Smaller k makes
  larger features. The meters show the resulting k. The source sliders keep their original values.
- **Reaction** groups use each model's own units. For Gray–Scott, choose **k swing by ω · GS**
  to vary how strongly local vorticity changes k. Feed and kill also have separate envelopes.
  Those two controls act on the current musical or manual values before persistence and threshold
  adjustments. Large changes can erase a pattern.
- **Shockwaves** must be on in the mode's main panel. Speed and push follow the selected mode's
  base settings in Stirred and Aggregation. Refraction, reaction change and signed erase/fill
  apply to Stirred. With **Custom kicks only**, add Wave emission to generate waves.
- The **Shockwaves** and **Ripples** menus next to Custom envelopes set those panel switches per kick
  type, section or single kick (**Apply to**). **Panel** (**Inherit** in a section or kick) keeps the
  setting from above; **On** and **Off** override it. Ripples holds from a kick until the next one,
  so a type with Ripples on prints its rings as bands while other types fill or erase as usual. It
  applies to Stirred and needs a nonzero Wave erase / fill.
- **Other groups** include Aggregation pull and peak cap strength, Chladni pitch scale, resonance
  width, bounce, settle, stirring and sand appearance, plus tracer and image controls. Turn on
  the relevant feature in the main panel. Zoom is a direct magnification factor, so 1 means 1×.
- **View envelopes** include Color shift (degrees around the neutral color axis), Twist, Rotate,
  Pinch / bulge, Bloom and Relief. Negative bulge pinches. Try a Twist target of −90° with a short
  Punch on one type and a Color shift of 80° with a Swell on another. Target and Add work even
  with the corresponding lens switch off. Multiply needs a nonzero base. Marker colors only affect
  the timeline.
- **Lanes**: **+ Lane…** picks a panel slider to automate. A lane starts flat at the slider's current value.
  Click to add a point, drag points, double-click a point to delete it, and Alt- or Shift-drag between two
  points to bend that segment. The checkbox turns a lane off, **×** removes it. **Copy** puts the lane's curve
  (or its music source) on another slider, scaled from this slider's range to that one's, so the shape is the
  same; a slider that already has a lane asks before it is replaced.
- **Music lanes**: **♪** on a lane opens its source. Pick a feature of the song (loudness, one of the six
  bands, brightness, onsets, or the kick track) and the lane follows it between **Low** and **High**, with
  **Smooth** and **Invert**. The feature is scaled to the song's own quiet and loud parts, so the curve is the
  same wherever you start. Points on a music lane add to the music curve: click to put a handle on the curve,
  drag it up or down to push the curve there. **Bake to points** turns the result into ordinary points.
- Moving an automated slider by hand, by MIDI or with a preset takes it over: its lane dims and stops until
  you press **Back to lane** (or **Back to lanes** for all of them).
- **● Arm** records: while the song plays, moving any panel slider (by hand or MIDI) writes into its lane,
  creating the lane if needed. Recording lasts while the slider moves or is held; about half a second after
  you let go, the lane takes over again with what was there before.
- **Grid**: the tempo and the bar lines are estimated from the kicks. Type a BPM, or press **Tap** on the
  first beat of a bar and keep tapping along (while paused, Tap puts a bar line at the playhead); **◂ ▸**
  move the grid by 10 ms (Shift: one beat), **Auto** goes back to the estimate. **Snap** makes new and dragged
  points and kicks land on the grid; hold Alt to place freely.
- **Export** saves the song's lanes, kicks and grid as a file, with the panel's current settings; **Import**
  loads one, for example on another computer, and applies the settings it carries.

Lanes keep playing while Studio is closed.

## Recording a video

Press **● Rec** in the bottom bar (or **E**, or **Rec** in the VJ overlay) to record the picture
with the song's audio. Press it again to stop, and the file downloads (the desktop app asks where to save it). A song that ends also stops
the recording.

- Only the simulation is recorded. The panels, the bar, the VJ overlay and messages are left out,
  so you can keep changing settings, recalling presets and using a MIDI controller while you record.
  A red edge around the window shows that recording is on. The edge isn't drawn in VJ mode, where
  the window may be on a projector.
- **▾** opens the options. **Frame** picks the window's shape or a centred 16:9, 9:16 (for phone
  video) or 1:1 crop. The rest of the screen is dimmed while the menu is open and while you
  record. **Start the song from the beginning** (on by default) restarts the song when recording
  starts.
- The file is MP4 (H.264 video, AAC audio) in Chrome, Edge and Safari. Browsers that can't write
  MP4, such as Firefox, save WebM.
- The video has the window's resolution and the frame rate your computer manages. Make the window
  large (or full screen) for a sharper video. Keep the tab in front while recording: browsers slow
  down hidden tabs, and the video then has very few frames.

## Rendering an HD video

A render plays the song again offline and saves every frame, at any size, so the video never drops a frame and
the grids can be finer than your computer runs live. It uses everything the page shows (mode, view, settings,
Studio lanes and kicks) and can change the grids and the look for the render only.

Load the song (and its Studio file), open the Rec options (**▾** next to **● Rec**) and press **Render HD…**:

- **From / To**: the range, as m:ss (remembered per song).
- **Size**: 1080 × 1920 (vertical) by default, up to 4K.
- **Chemistry grid / Flow grid**: finer grids show finer detail and take longer. With a 2048² chemistry grid
  and a 512² flow, expect around a second per frame on a laptop GPU, so an hour or more per minute of video.
- **Look**: a surface look for the render, or the current one.
- **Quality**: **High** (the default) keeps the fine texture at constant quality; **Master** is near-lossless
  and about twice the size; **Small** caps the video at 40 Mbit/s, which visibly blurs and blocks dense
  patterns. Fine patterns need a lot of data: High is roughly 3 GB per minute of busy 1080 × 1920 video, less
  while the picture is sparse.
- **Smooth fine grids**: averages the chemistry cells under each pixel, as the panel option does. It starts as
  the panel's setting; off keeps the sharpest detail.
- **Start simulating**: how long before **From** the simulation starts (10 s by default), or at the song's start.
  The pattern needs a few seconds to fill in; starting closer saves time on clips late in the song. Studio lanes
  and kicks pick up wherever it starts. A different start gives a different (equally valid) pattern.
- **Seed**: the random start; the same seed and start give the same video.

Kicks come from your Studio kick track, edited or found by Studio, as they do live; the render waits for Studio
to finish finding them, and each kick lands on the first frame at or after its onset. Only with the kick track off are kicks detected from the audio.

**Start render** asks where to save the file, then writes it as it renders. A bar at the top shows progress
and time left, with **Cancel**. At the end the page comes back while the browser checks and saves the file;
for a file of several GB this can take a few minutes, and the bar shows how long it has been. Keep the window open and visible. The page goes back to its own grids, look and
settings afterwards.

Exporting a Studio file saves the panel's settings in it, and importing that file restores them, so a render
can be repeated from the song and the file alone.

## Troubleshooting

- If neither WebGPU nor WebGL 2 works, check hardware acceleration or try another browser.
- **Low frame rate**: the fluid slows itself down instead of going unstable ("time dilation"). Lower
  the chemistry grid size, stir gain, flow speed or reaction rates, or use a smaller window.
- **No MIDI input**: serve the page over http and press Connect. Check that the controller shows up
  in the operating system without driver warnings, and that no other program holds it exclusively.

### Surface looks

Open **Look** under **View** for chemicals and sand or **Distance and view** for crowd density. The same settings follow you between chemical patterns, crowd density and Chladni sand. Selecting a look while viewing only vorticity or tracers reveals the chemical layer. It leaves the simulation, zoom, lens and MIDI presets alone.

| Look | Effect |
| --- | --- |
| Violet Glass | Fixed lighting, soft green edges and no full-frame onset boost |
| Mercury | Silver reflections under an orbiting light |
| Industrial | Dark steel and orange highlights |
| Acid Bath | Cycling iridescent colors |
| Magma Chamber | Glowing seams in a dark crust |
| Deep Ocean | Luminous blue boundaries |
| Neural Network | Two bright contour lines with spectral drift |
| Cyber Cathedral | Purple chrome with deep relief |
| Liquid Gold | Warm reflections and soft bloom |
| Red Dunes | Matte red ridges with broad slopes |

**Original** resets the surface. **Restore previous settings** returns to the settings before browsing. If you edit a look and then choose another, Restore returns to your edited version. This snapshot lasts for the current session.

### Surface controls

In **View**, try **Aurum + Liquid chrome + Orbit** for metallic ridges or **Abyss + Bioluminescent** for luminous boundaries. Relief scales the apparent slopes. Music + orbit steers the light with spectral brightness and raises relief on kicks. These controls leave the simulation unchanged. On a 3D surface (View → Geometry) the lighting follows the shape: the light stays fixed relative to the camera, reflections and rims move as the surface turns, and displaced bumps are lit by their own slopes.

Colors is shared across modes. Color motion applies to all three surfaces. Original keeps the palette default, Static freezes its hue, Spectral drift rotates hue with brightness and loudness, and Cycle takes 24 seconds per turn. Grays stay neutral. To restore the original surface, choose Shifting hues, Original, Classic, Fixed and 1x relief.

**Broad slopes** adds larger folds to the fine texture. **Curvature** brightens ridges and darkens troughs. **Occlusion** shades valleys between higher neighbors. All three scale with Relief. **Bloom** adds halos to highlights, including overlays in the chemical view. Start around 25% and increase to taste. Set each slider to zero to disable it.
