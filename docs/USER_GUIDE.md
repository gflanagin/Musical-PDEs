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

In Stirred mode, **Chemistry grid** shows which graphics backend and grid size are active.
**Auto** estimates the resolution your GPU can handle each time you open the page.
You can choose **512²**, **1024²** or **2048²** on WebGPU. Larger grids allow finer patterns.
Switching resamples the live pattern and saves your preference in this browser.
The patterns keep their size in grid cells, so a finer grid shows smaller patterns. On WebGPU,
**Smooth fine grids** (off by default) averages the cells under each screen pixel when the grid is
finer than the screen, which removes the speckle at 1024² and 2048². This setting is also saved.

**Flow grid** (Flow and reaction, WebGPU) sets the flow resolution. Finer flow grids need more time
steps per frame. The flow gets as many as fit in its GPU time budget. When that is not enough, a line under
the menu shows how fast the flow is running compared with real time. In that case the flow reacts
to the music more slowly, so pick a coarser flow grid.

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
- **Lens** (under View; in every mode, under that mode's view section): effects that reshape the
  finished picture without touching the simulation, each a switch with its slider on the same line,
  all off by default. The mode's **Zoom** sits at the top of this group.
  **Mirror**: left ↔ right, top ↔ bottom, four-way, or a kaleidoscope with 2–16 **Slices**.
  **Rotate** by a fixed angle and **Spin** in degrees per second (under the mirrors, if on).
  **Twist** swirls the centre (fading toward the edges). **Pinch ↔ bulge** shrinks or magnifies
  the centre, and **Kick pinch ↔ bulge** does it on each kick. Points that fall off the screen show
  it mirrored, so the edges never go black. Recordings include the lens.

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
- **Lanes**: **+ Lane…** picks a panel slider to automate. A lane starts flat at the slider's current value.
  Click to add a point, drag points, double-click a point to delete it, and Alt- or Shift-drag between two
  points to bend that segment. The checkbox turns a lane off, **×** removes it.
- Moving an automated slider by hand, by MIDI or with a preset takes it over: its lane dims and stops until
  you press **Back to lane** (or **Back to lanes** for all of them).
- **Export** saves the song's lanes and kicks as a file; **Import** loads one, for example on another computer.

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

In **View**, try **Aurum + Liquid chrome + Orbit** for metallic ridges or **Abyss + Bioluminescent** for luminous boundaries. Relief scales the apparent slopes. Music + orbit steers the light with spectral brightness and raises relief on kicks. These controls leave the simulation unchanged.

Colors is shared across modes. Color motion applies to all three surfaces. Original keeps the palette default, Static freezes its hue, Spectral drift rotates hue with brightness and loudness, and Cycle takes 24 seconds per turn. Grays stay neutral. To restore the original surface, choose Shifting hues, Original, Classic, Fixed and 1x relief.

**Broad slopes** adds larger folds to the fine texture. **Curvature** brightens ridges and darkens troughs. **Occlusion** shades valleys between higher neighbors. All three scale with Relief. **Bloom** adds halos to highlights, including overlays in the chemical view. Start around 25% and increase to taste. Set each slider to zero to disable it.
