# Architecture

This document covers how the code is organized. For the equations, discretizations and constants,
see [model.tex](model.tex).

## Files

```
src/template.html  page markup and CSS, with a /*MAIN*/ placeholder for the script
src/main.ts        bundle entry (loads everything below)

Self-contained modules (no DOM or app state; the Node tests import them directly):
src/fluid.ts       FFT, FFT2D, SpectralFluid: 2D vorticity Navier–Stokes with audio-band shell forcing
src/fluidgpu.ts    GpuFluid: the same solver as WebGPU compute shaders in float32, with the substep control
                   on the GPU (used by the WebGPU backend), on a square, a periodic rectangle, the double
                   cover of a Möbius or Klein chart, or a (sheared) conformal chart of a curved surface
src/stirgpu.ts     WebGPU frame encoder, stirred passes, plate field, grains, tracers, shared surface and lens
                   rendering. FluidLink adapts GpuFluid to the SpectralFluid interface.
src/aggregationgpu.ts  WebGPU finite-volume drift, workgroup FFT, implicit solve and density reduction
src/rd.ts          reaction kinetics (Gray–Scott, Brusselator, Barkley, complex Ginzburg–Landau):
                   GLSL, WGSL and JS per model, float64 CPU reference RDRef, linearization rdLinear
src/mfg.ts         aggregation–diffusion mode: parameters, CPU reference MFGRef, WebGL solver, shared step control
src/chladni.ts     Chladni plate mode: shells, shell weights from the spectrum, shell selection
                   (ClaPlate), the mode list for the GPU and a CPU evaluation of A² and ∇A²
src/kick.ts        time-domain kick detector (also runs as an AudioWorklet)
src/music.ts       optional analysis worker, section events, Turing schedule and seeded random streams
src/midi.ts        MIDI logic with no DOM: parsing, control classification, mapping, pickup,
                   the deck performance engine (MidiPerform)
src/dawclock.ts    following a DAW's MIDI clock with no DOM: transport, tempo, song position in seconds
src/desktop.ts     the only place the page and the desktop app differ: saving a file (download or Save
                   dialog) and window full screen
src/domain.ts      surface charts: arc-length maps, automatic aspects, chemistry grid sizes, repeats, and
                   the flow domain matched to a chart (flowDomain)
src/metric.ts      corner tensors J g⁻¹ and J of the base surfaces for Laplace–Beltrami diffusion, and the
                   surface metric (E, F, G) in chart coordinates (chartMetric)
src/conformal.ts   ConformalChart: conformal coordinates of a chart (two harmonic functions, Q1 elements,
                   FFT-preconditioned CG), the static fields of the surface flow and the chart resampling table
src/geometry.ts    WGSL of the 3D surfaces (parametrizations, mesh strips) and the lighting and materials
                   shared with the flat draw (surfaceLight)
src/leaf.ts        loads the modules above and puts their exports on the global scope (console, tests)

The app, in load order:
src/config.ts      constants (grid sizes, bands, shells) and helpers ($, clamp, lerp, ema)
src/audio.ts       playback, live and offline input, per-frame audio features (feat)
src/shaders.ts     GLSL sources of all passes, colormaps, surface looks
src/gpu.ts         WebGL2 backend: programs, fields, pass(), particles, image mask, readbacks; routes all
                   modes to the WebGPU backend when it is on
src/state.ts       parameters (P0, prm), per-frame state (sim), fill limiter, CPU fluid solver
src/sim.ts         step(dt): the per-mode simulation steps, kick pulse, shockwaves, mode switching
src/ui.ts          panel and bar: control bindings, meters, map, waveform, song / image loading
src/boot.ts        start-up, the animation loop, window.__viz
src/midiui.ts      Web MIDI ports, MIDI panel, guided setup, learn mode
src/daw.ts         a DAW on one MIDI port: the song follows its transport, its notes are the kicks
src/vj.ts          VJ overlay and pop-out window
src/rec.ts         video recording (live take): canvas crop + audio tap → MediaRecorder
src/trails.ts      feedback trails: fading, turning, growing copies of older frames, drawn after the lens
src/fx.ts          picture effects: flow warp, color split, edge lines, color grading, drawn between the lens and the trails
src/scenery.ts     WGSL of the backgrounds behind a 3D surface, and the ray mesh of the water caustics
src/backdrop.ts    background behind a 3D surface: its passes and parameters (WebGPU)
src/lens.ts        view lens: mirrors, kaleidoscope, rotate/spin, twist, bulge as a last screen pass
src/drag.ts        dragging and scrolling on a 3D surface: moves the camera sliders
src/lab.ts         hidden Stirred comparison harness, timed recording and offline frame capture
src/kickcapture.ts Band-filtered waveform, centered RMS and simplified capture points
src/kickcaptureui.ts Reference audio selection, decoding, overlays and capture controls
src/kickmotion.ts  Cumulative motion and integrated angular speed at a given song time
src/modsource.ts   what can move a slider: sources, oscillators, smoothing, saved routes (no DOM)
src/modulation.ts  slider modulation: live values per frame, the button in each row, the list of sources
src/bands.ts       Shared frequency ranges, shell defaults and wavenumber limits
src/kicktargets.ts Grouped kick targets, bounds, defaults and mode hints
src/kickmod.ts     Song-time trigger lookup, bank validation and envelope math
src/curve.ts       Curves through points: evaluate, split, slide, join (lanes and kick envelopes)
src/kickgraph.ts   Envelope graph: selecting, dragging, stretching and pasting points
src/kickeditor.ts  Parameter routes and the form around the graph
src/kicksections.ts Section timeline, scope selection and local envelope editing
src/kickpresets.ts  Built-in multi-parameter kick presets
src/kickbank.ts    Type management, kick selection and assignment
src/studio.ts      Studio: per-song automation lanes and the editable kick track; panel settings snapshot
src/render.ts      HD render: fixed-step offline re-simulation of the song, WebCodecs encode, seeded
src/clip.ts        clip export: a stretch chosen on the waveform, previewed in its own shape, exported in one step
src/clipmath.ts    clip lengths on bar lines and the drop finder; no DOM, Node-testable
src/mp4.ts         MP4 muxer (H.264 + AAC, samples streamed, moov last); no DOM, Node-testable
src/guide.ts       the user guide in the app: docs/USER_GUIDE.md as pages (##) and tabs (###), opened at the
                   running mode and reaction (matched by heading), with that model's equations
src/scenes.ts      the Scenes strip: applies a complete set of panel settings, with a way back
src/scenelist.ts   the scenes: what each one changes from the page's defaults; previews in src/scenes/

build.py           bundles src/main.ts with esbuild into index.html
package.json       dev tools (esbuild, TypeScript); tsconfig.json: type-check settings
index.html         the built page (generated: do not edit)

src-tauri/         the desktop app (Tauri 2): src/lib.rs (window, pop-out windows, MIDI permission,
                   save_file and fullscreen commands), tauri.conf.json, icons; dist.mjs runs build.py and
                   copies index.html into src-tauri/dist, the app's frontend
```

All source is TypeScript ES modules, bundled by esbuild into one script in `index.html`. Each app module
imports the one before it in the list first, and `src/main.ts` imports the last one, so the modules load in
that order even where an earlier one calls a later one at run time (only after loading). Types are loose for
now (`any` for the DOM lookups and the state objects); `npm run typecheck` must pass.

The TypeScript uses only syntax that can be erased (no enums, namespaces or parameter properties), so Node 24 runs
the `.ts` files directly. Class fields are written as `declare` fields, which add no runtime properties. The kick
worklet and the analysis worker are built from function and class source text (`toString()`), and each one is
bound to its name in that text, because the bundler may emit classes as anonymous `var X = class`.

GPU passes go through `pass(program, params, field, toScreen)` in `src/gpu.ts`: `params` is a plain object of
uniform values (`{ uDt: dt, uSrc: [x, y, a, r] }`: numbers, booleans and arrays), so the simulation code does not
call WebGL itself.

**Graphics startup.** WebGPU is the default in all three modes. Use `?gpu=webgl` to force WebGL2.
The app runs on WebGL2 if available while requesting a device. It transfers the current fluid, chemistry, density, particles and
image mask to WebGPU, then displays `#viewgpu` over the original mouse target. Switching modes keeps the
same GPU device and canvas. WebGL2 remains available if initialization fails or the device is lost.
Device loss reseeds the fallback. Without WebGL2, startup seeds the WebGPU fields directly.

**Chemistry grid.** Auto times three batches of advection and 16 Gray–Scott steps on a warmed
1024² grid. At up to 2 ms per batch it selects 2048², at up to 10 ms it selects 1024²,
otherwise 512². A manual selection persists locally. The URL parameter `?grid=512`, `1024`,
`2048` or `auto` overrides that preference on load. Grid changes resample the periodic field
by bilinear interpolation or block averaging. Seeds, masks and WebGL2 use the 512² reference grid.
Fluid, wave, plate and aggregation resolutions are independent of the chemistry grid.

Grains and tracers share a renderer that accumulates additive points and lines in a floating-point trail
texture. With lens effects or bloom enabled, the scene renders offscreen and a final pass samples it using
mirrored coordinates. Bloom uses up to five downsampling passes. Recording copies the active canvas after
submission. Coverage, density and fluid statistics return asynchronously. Density readbacks are discarded
when a new field has replaced the one measured.

## One frame (stirred mode)

`step(dt)` in `src/sim.ts` runs once per animation frame:

1. **Audio analysis.** FFT spectrum, six band envelopes (sub … air), loudness, brightness (spectral
   centroid), onsets, and kicks from the detector queue. Each kick gets descriptors: distortion,
   decay time, pitch and strength.
2. **Parameters.** Brightness and loudness set the kinetics' two parameters (for Gray–Scott, F and
   k along the saddle-node curve k = √F/2 − F). Kicks drive the reaction pulse and the flow pulse.
3. **Fluid (CPU, 64²).** A pseudo-spectral vorticity equation with 2/3 dealiasing. AB2 handles the
   nonlinear and forcing terms; backward Euler handles viscosity and drag. Band b forces the
   wavenumber shell |k| ≈ 2, 3, 5, 7, 10, 14. Substeps follow a spectral CFL condition, at most 16 per
   frame at 64². On WebGPU the cap grows with the flow grid N (16·N/64). Above 16 it is limited to what
   fits in 8 ms of GPU time (`FLOW_GPU_MS`), measured with timestamp queries; without them the cap stays 16.
   The CPU encodes only the substeps the last read-back u_max calls for, plus a margin. When more would be
   needed, the fluid runs slower than real time for that frame ("time dilation") instead of going
   unstable. The panel shows the resulting speed (`speed` on the solver) when it falls below 97%.
   On WebGPU in Stirred mode, a non-square chemistry chart gets a flow of the same proportions
   (`flowDomain` in `domain.ts`, `syncFlow` in `gpu.ts`): a periodic rectangle of area (2π)², so chemistry
   cells stay square in flow units, on an NX × NY grid of powers of two near the flow grid's cell density.
   A matched Möbius or Klein chart is the first half (Klein) or quarter (Möbius) of a periodic double cover.
   After each substep a spectral projection keeps the vorticity odd under the cover's glide reflection
   (and, for the strip, under the reflection that makes its edges free-slip walls), so the cover holds
   exactly the flows of the surface. Forcing and jog vortices are scaled to make up for the projection.
   With **Surface flow** (on by default where surface diffusion is available) the flow is solved on the
   curved surface itself: `ConformalChart` (`conformal.ts`, built on the CPU once per surface and cached in
   `gpu.ts`) finds conformal coordinates of the chart or its cover, in which the metric is e^{2φ}(dX² + dY²)
   on a periodic lattice, sheared on the knots. The solver's prognostic variable becomes the vorticity
   density q = e^{2φ}ω, so the Poisson solve stays diagonal; the conformal factor, the curvature and their
   gradients enter pointwise as static fields (`rowsInvM`, `colsMidM`). A final pass (`chart`) resamples the
   flow onto a grid of the chemistry chart's cover with Catmull-Rom weights and the chart Jacobian, so the
   passes that read the flow see chart velocities on the rectangle's own layout.
   Changing the chart rebuilds the solver from rest. Other modes and WebGL2 use the square.
4. **Upload.** WebGL2 receives a 64² velocity and vorticity texture. WebGPU reads the GPU fluid buffer directly.
   Every WebGPU pass that reads the flow shares one sampler (`FLOW` in `stirgpu.ts`) whose grid size, the
   chart's share of the flow domain and the displacement scale are pipeline constants. On a twisted chart
   the vorticity's effect on the kinetics fades out over the last six cells before the seam, where its sign
   flips.
5. **Transport (GPU, chemistry grid).** Semi-Lagrangian advection of the chemicals with an RK2 backtrace and
   Catmull–Rom interpolation clamped to the local 2×2 min/max. Bilinear interpolation would add
   numerical diffusion about as large as the chemicals' own and wash out the patterns.
6. **Shockwaves (GPU, 256², optional).** A damped Klein–Gordon equation, stepped with symplectic
   Euler and carried by the flow. The pattern and the vorticity set the local wave speed. Kicks
   launch sources, and the damping follows the kick spacing so rings don't pile up.
7. **Reaction (GPU, chemistry grid).** Explicit steps of the chosen kinetics. Each frame takes a variable
   number of steps, capped at 64. A local reaction clock lets the waves speed the reaction up or
   slow it down. The kill rate (or the model's equivalent) varies with the local vorticity, so the
   pattern takes the shape of the eddies.
   With surface diffusion enabled, `metric.ts` evaluates the base immersion in cell
   coordinates, including the arc-length map, and normalizes the area scale to grid units.
   Each corner stores the three components of the symmetric tensor J g⁻¹ and the
   area density J. The WebGPU reaction kernel combines four corners per cell into
   symmetric edge fluxes and signed diagonal fluxes, divided by the cell's mean J.
   Pure diffusion with a uniform clock conserves area-weighted mass. Source terms,
   spatially varying reaction clocks and clipping can change it.

   The absolute stencil weight bound relative to the flat stencil sets the number of
   Euler substeps. Both diffusion and reaction advance by the reciprocal time fraction.
   Where more than six substeps would be needed, the corner conductances are reduced
   together. This keeps reciprocal fluxes intact. Shockwave grids stay square; the flow follows step 3.
8. **Measure.** Pattern coverage is measured every 8 frames; it feeds the optional fill
   limiter and reseeds a dead canvas. NaN guards in the shaders and a reseed on non-finite means
   keep the simulation running.
9. **Tracers (GPU, optional).** Particles in a float32 texture or storage buffer (position, age, lifetime) take RK2
   midpoint steps through the Catmull–Rom-interpolated velocity texture, plus the wave push, and
   respawn at random when their lifetime ends. They are drawn as line segments from last frame's
   position into a screen-size trail buffer that fades by blending.
10. **Render.** The draw pass shades the chemical as a lit height field with the chosen colormap,
   and composites the trail buffer on top. With "Smooth fine grids" (WebGPU), when a screen pixel covers
   c ≥ √2 cells, the chemistry is first block-averaged by 2^j ≈ c (the grid-resize kernel). The draw then
   shades that copy, with the relief gain divided by 2^j so slopes stay per chemistry cell. Every kinetics' height H is
   linear in the chemicals, so this is the pixel average of H.

With an image loaded, the reaction pass also reads an image mask (R8 on WebGL2, float32 on WebGPU) and moves the kinetics' second
parameter toward the model's "no pattern" value `imgOff` (in `rd.ts`) outside the image, the
advection pass scales the velocity by 1 − hold·mask, and a source pass (`fsImgSeed`) re-seeds empty
sites of a jittered lattice inside the image at the Refill rate. The mask is
made once on load: fit to 80% of the grid, alpha or luminance (inverted if the background is the
lighter side), stretched to [0, 1] and blurred (periodic Gaussian, σ = 3 cells).

In aggregation mode the fluid, chemistry and waves for the stirred mode are not stepped. `mfgStep()`
advances the density instead. Each step is an upwind finite-volume drift followed by a Fourier-space
implicit solve on the GPU. The zero Fourier mode fixes the mean density at one. On WebGPU, each
two-dimensional FFT takes two dispatches. A workgroup processes one row or column in shared memory.
The forward transform packs density and peak pressure together. The inverse packs density and potential.
Both backends share timestep limits, shockwave push caps, stabilization and tone scaling.

In Chladni plate mode `claStep()` runs instead. The audio spectrum goes to `plate.update()`, which
picks the strongest shells and returns their modes. One GPU pass sums the modes into a 512² field
(RGBA16F texture on WebGL2, float32 buffer on WebGPU) holding A² and ∇A² on the torus [0, 2)² (four mirrored plates, linear filtering). The
sand follows Euler–Maruyama steps of the sand SDE, with substeps so the noise
step stays below 0.004 plate units at the antinodes (at most 32). Grains are drawn as points into the
trail buffer, and the draw pass maps the sand density through the colormap. The fluid is stepped only
when **Stir the sand** is on.

## Audio

- **File playback**: the file is decoded with Web Audio and played through a 60 ms delay, which hides
  the detector and analysis latency. The bands come from an `AnalyserNode`.
- **Kick detector** (`src/kick.ts`): band-limited energy envelopes (40–300 Hz against 130 Hz–10 kHz),
  evaluated every 128 samples in an AudioWorklet. A kick is a fast rise in the low band that the rest
  of the spectrum doesn't share. The median latency is about 28 ms. Without AudioWorklet support, an
  FFT-based detector in `src/audio.ts` is used instead.
- **Kick modulation** uses Studio JSON v6 (v7 adds `settings`: see HD render; v8 adds `waves`). Edited hits store onset, rise, optional zero-based
  type slot and optional per-hit routes. Routes always apply (the bank's `enabled` is kept for older versions). The bank stores sorted, nonoverlapping sections with
  half-open onset intervals and sparse routes by type. A kick inside a section uses
  only that section's routes for its type, a kick outside uses the type's own. Per-hit routes override either for each parameter.
  Four route ids are settings of the whole kick rather than envelopes (`isGate`): `waveGate`, `ripGate`, `gain` (its amount scales the
  kick) and, in a section, `restGate`, which fills in what the section does not set from the type's own routes. A bank without `own` is
  from when sections always did that: loading adds `restGate`, and turns a section's old `intensity` into `gain`. Legacy pairs use slot zero. The latest kick at song time minus 28 ms determines which
  routes apply. The simulation and lens use the same per-step response after lane automation. Missing
  routes fall back to the built-in effects. Color shift adds to the surface tint angle.
  Accumulating routes and Spin use a cached timeline with prefix sums for completed envelopes and
  direct evaluation of the most recent five seconds. Spin integrates the exponential segments
  analytically. Captured shapes use the normal route point format. Reference audio stays in memory.
- **Studio picture** (`placePicture`, `src/studio.ts`): while Studio is visible, CSS scales the canvases into the
  space above Studio, at the right. The drawing size stays that of the window, so recordings do not change. From 1100 px of
  window width the panel (`body.cols`) is three columns of at least 250 px: `#pc1` and `#pc2` left of the picture, `#pc3` (view) right of it; `#pcEnd`
  (presets, readout, MIDI) moves into the first. Otherwise the four follow each other in one column.
- **Studio undo**: every edit ends in `save()`, which pushes the previous state (lanes, kicks, bank, grid) as JSON, up to
  100 steps per loaded song. A lane with an empty `id` is waiting for a parameter; a song starts with three. A parameter
  has at most one lane. `SHARED` lists the sliders that several modes have under one name: they are one parameter, whose
  lane writes the same value to each (within each slider's own range). A lane's optional `lo` and `hi` are the values at its bottom and top: changing them
  rescales the points, so the shape stays;
  `h` is its height and `col` its color.
  Points are copied as time from the first one and height in the lane (0–1), so they fit any lane. A pasted section replaces that
  time span and leaves the rest of the curve as it was; `split` adds a point to a segment without changing it.
  A point with `w` `{id, a, b, m, k}` shows part of a sampled curve up to the next point: `m + k·wave` over samples a–b (50 a second, 0–1).
  The samples are saved beside the lanes as `waves` (id → 16-bit base64). `straighten` turns such a segment into a line.
- **Pause with song** (`hooks.idle`, `src/studio.ts`): while Studio is visible and the song is not playing, the frame loop
  skips `step()` and the lens, so the last picture stays. A setting, a Studio edit, a seek, a resize or **Test view** runs it for 2 s;
  recording keeps it running.
- **Studio** (`src/studio.ts`): when a song loads and Studio is open, two workers get the whole file in
  10 s mono chunks. One runs the same kick detector and keeps a peak envelope for the waveform; the other
  computes, every 20 ms, the band levels, loudness, brightness and spectral flux that `feat.update` computes
  live (same 2048-point Blackman spectrum; two real frames per complex FFT). A lane's **Options** smooth or flip it, or sample a feature or another
  lane, over the song or a section. A feature or a smoothed lane becomes a sampled curve; an unsmoothed copy keeps the points. A saved lane with a live music source maps a feature
  through zero-phase smoothing and the song's 5th–95th percentiles to [Low, High] and adds its points as an
  offset. The beat grid is estimated from the kick track (autocorrelation with a prior around 128 BPM, a
  phase-coherence search, then a least-squares fit of kicks near a beat).
  Recording listens to `input` events from the panel sliders (capture phase); the lanes' own writes are
  flagged and ignored. A touch ends 0.5 s after the last move with no pointer held, on a stop or on a seek
  (song time moving unlike the clock), and replaces the lane between its first and last sample. Two hooks in
  `state.ts` connect it to the frame: `hooks.kicks()` (called from `feat.update`) returns the track's kicks
  between the last and the current song time, and replaces the live detector while the kick lane is switched on;
  `hooks.step(dt)` (called at the start of `step`) writes each lane's value at the song time into its slider
  and fires the slider's `input` event, as MIDI does. A slider whose value no longer matches what its lane
  last wrote was moved by hand, MIDI or a preset, and its lane waits until **Back to lane**. Kicks are shown
  at onset (detection time − 28 ms) and fired at the detection time. Seeks and loop wraps fire nothing.

## MIDI and VJ mode

- MIDI writes to panel controls by id and fires the same `input` / `change` / `click` events as the
  mouse. The simulation never sees MIDI directly, so the UI, `prm`, and the readouts stay consistent.
- `midiClassify` works out what kind of control was moved: button, absolute knob, one of several
  relative encodings, a 14-bit pair, or an endless jog position. The mapping is learned from the
  hardware, so there are no per-model tables.
- `MidiPerform` implements the deck layouts: Music / Visualizer deck modes, pages, hold-to-tune
  toggles, pads, and the crossfader morph between presets. The VJ overlay renders `MidiPerform.view()`,
  and its mouse actions call the same methods the controller does.
- `src/daw.ts` gives one port to a DAW. `DawClock` measures the tempo from the clock's arrival times (least
  squares over up to 512 clocks) and turns the start position into seconds; from there song time is real time.
  The song is moved when it is more than 40 ms off, and runs 60 ms ahead of the DAW, which makes up for the
  delay between analysis and picture. Kick notes reach Studio through `hooks.note` and stand in for the kick
  track while the song plays; with Arm on they replace the track over the time they cover. Bindings on this
  port skip knob pickup, and no LED messages go back to it, because a virtual cable would return them.
- Jog wheels add a relaxing Gaussian vortex to the fluid (`SpectralFluid.addVortex`).

## Lens

`src/lens.ts` is a view-only last pass, in every mode. After `step()` draws the frame, the frame loop
calls `lens.apply(dt)` (before `rec.frame()`, so recordings include it). When the lens is on and not the
identity, it blits the canvas into a screen-size RGBA8 texture (linear filtering, mirrored-repeat
wrap) and redraws the screen through a map of points: bulge (a radial power law), twist (a rotation
that fades as e^(−r²)), mirror fold (halves, quadrants, or N dihedral kaleidoscope slices), then
rotation. The controls are one set of DOM elements, moved into the active mode's view section.
Nothing in the simulation reads the lens.

**Picture effects** (`src/fx.ts`) run next, in one pass that is skipped while they are all neutral. Flow warp follows the flow
back from each pixel, dx/dt = −u(x) in 4 steps over a time s ≤ 1.5, and reads the picture there; the flow is laid over the
screen at the picture's zoom (two tiles on the short edge over a 3D surface) and folded and turned as the lens does, so
mirrors stay exact. Color split reads red at p(1 + c) and blue at p(1 − c). Edge lines are a Sobel gradient over the three
channels, drawn over the dimmed picture. Grading is exposure, contrast about 0.3, warmth and saturation. WebGPU reads the
velocity buffer, WebGL2 the velocity texture; α goes through every step.

**Feedback trails** (`src/trails.ts`) run last, inside `lens.apply`, on the finished picture S. A history H (RGBA16F, screen
size, two buffers) is updated as H(p) ← max(S(p), k·H(e^(−g·dt) R(ω·dt) p)), with k = 0.1^(dt/T), and max(S, a·H) is shown.
With trails on, WebGPU draws the lens into a texture instead of the canvas, even when every lens effect is off; WebGL2 copies the
canvas. The history restarts when trails are switched on, on a resize, and at the start of a render.

**Background** (`src/backdrop.ts`, WebGPU, 3D surfaces only). The surface pass writes premultiplied color with alpha α: 1 on the shape, 0 beside it, and
the distance fade in between inside a tube. The lens and the trails (the same max, on all four channels) keep α. When a background B is chosen they draw into an
RGBA8 texture F instead of the canvas, and a last pass shows F + (1 − α)B. B is evaluated at the lens's source point (`lensPoint`, shared with the lens pass), so it
is mirrored with the shape. Bulge, twist, rotation and camera roll are left out unless `bgLens` is on (`behind` in `src/lens.ts`). The live pattern samples the surface's own G-buffer as a flat repeating chart with square cells
(`StirGPU.chartTile`), lit like the flat view; its blur is a mip level read through a cubic B-spline, with σ in short screen edges, up to the last mip level.
Except for colors and gradients, B turns with the camera (`src/orbit.ts`): every frame the change of the camera's axes since the last one slides and turns the
background's plane by what it does to a point infinitely far ahead. Sliding by f·tan of the angle, f the focal length, is exact at the middle of the view.
What B can be is the WGSL function `scenery(q, w)` in `src/scenery.ts`, with its parameters in a second uniform (`BACK`, binding 7). The surface pass has a second version of its shader with the same function, used only while Reflection is above 0:
with Liquid chrome or Obsidian it evaluates B along the reflected ray and mixes it into the studio light (`mirrored`). Deep space and the plane waves are functions of the point and
the background's own clock. The caustics are drawn once a frame into a repeating 1024² r16float tile: a mesh of rays, moved by the gradient of the water's height, with its area ratio
as brightness, blended additively.

## Slider modulation

`src/modsource.ts` holds the sources, oscillators and checks of saved routes; `src/modulation.ts` the per-frame step and the controls.
The live value of a slider is clamp(base + (max − min) Σ amountᵢ·levelᵢ) in slider units (log₂ for zoom). Music levels, ramps and pulses are
in 0–1, the other oscillators and the simulation measurements in ±1. Smoothing is exponential and independent of the frame rate.

- **Slots.** The code that binds a slider registers where it keeps its value (`slot(id, at, parse)`), or `offsetSlot(id)` if its reader adds
  `hooks.mod.offset(id)` (F, k and the geometry sliders, whose stored values also size the simulation grid). A panel slider with a
  slot gets the button; "Around tube" has none, because it changes that grid.
- **Frame.** `step()` calls `hooks.mod.apply` after `feat.update`: live values are written into the slots. `lens.apply` ends with
  `hooks.mod.restore`, so outside a frame only base values exist. Lanes and MIDI move the base, and `response()` (kicks) starts from the modulated value. Lab trials skip it.
- **Time.** Oscillators are functions of song time and Studio's beat grid (120 BPM from 0 without one), so seeks and renders agree. With no song playing they run on a free clock.
- **Measurements** (`Relative`): distance from the running mean over ~20 s in units of twice the spread, with a floor of 4% of the mean. On WebGPU they are a frame or more old.
- **Lanes.** `src/modcurve.ts` works out a modulated slider's course over the song for its Studio lane: Studio's analysed features go through the same
  scoring as `feat.update`, kicks come from the track, oscillators from the time. Measurements and onsets are recorded while the song plays (per song and mode).
  The lane has no points, so it writes nothing, and it is left out of the saved lanes and undo until points are drawn on it.
- **Saved** as `mod` in the panel settings (Studio files, HD render). Settings without `mod` clear it. Preset slots leave it out.

## Recording

`src/rec.ts` records only the simulation canvas. The panel, bar, VJ overlay, toasts, the red edge and
the frame mask are DOM elements over the canvas, so they never reach the video and every control
keeps working while recording.

- **Video.** After each `step()` the frame loop calls `rec.frame()`. It copies a centred crop of the
  active canvas into a 2D canvas of the chosen frame (window, 16:9,
  9:16 or 1:1; even sizes for H.264) and pushes one frame with `requestFrame()` on a
  `captureStream(0)` track. The crop keeps the aspect fixed at the start, so resizing the window
  mid-take doesn't stretch the video.
- **Audio.** `audio.out` (after the 60 ms delay) also feeds a `MediaStreamAudioDestinationNode`, so
  the file has the audio as heard, lined up with the picture the same way the screen is.
- **Encoding.** `MediaRecorder` with the first supported type: H.264 + AAC in MP4, otherwise VP9 or
  VP8 + Opus in WebM. Video bitrate is about 16 Mbit/s at 1080p, scaled by pixel count (6–40 Mbit/s).
- The finished file goes through `saveBlob` (`src/desktop.ts`): a download in a browser, a Save dialog
  in the desktop app, which receives the bytes as one raw IPC message.
- The video gets one frame per animation frame, so it has the real frame rate (no fixed 60 fps), and
  hidden tabs record very few frames. `audio.onEnd` stops a take when a non-looping song ends.

## HD render

`src/render.ts` (the **Render HD…** dialog in the Rec menu, or `__viz.render.run(options)`) re-simulates the loaded song in offline mode and encodes every
frame, so the file has an exact frame rate and any size, whatever the GPU manages in real time.

- **Base settings** are the page's. A Studio file from v7 on carries them (`settings`: every panel input and select
  by id except the grid choices, the look and shape recipes, files and the MIDI, preset and readout sections;
  plus `prm.man`, `prm.kapM` and music/manual), and importing it applies them. The render captures them at
  the start and applies them again at the end.
- **Overrides** for the render only: chemistry and flow grids and smoothing (`setGrids` in `src/gpu.ts`,
  not saved), the surface look, the canvas size (`renderState.on` stops `resize()` and the frame loop).
- **Fresh, seeded start:** `renderState.rng` (the lab's named streams) replaces `Math.random` in
  `randomFor`; features, `sim`, the fluid's band phases, the lens phases and Studio's lane state are reset;
  the chemistry is reseeded. The spectrum is taken of the stereo mix (`offline.mix`), as the AnalyserNode
  hears it.
- **Start:** `warmup` seconds before `from` (null: 0). `offline.seek` starts a fresh kick detector there, so
  the samples before are skipped rather than replayed. Kicks come from Studio's kick track when it is on; the
  render waits for Studio's scan rather than fall back to the detector. Live, a track kick fires `LAT`
  (28 ms) after its onset, as the detector would, and the 60 ms audio delay covers it; in a render
  (`renderState.on`) it fires on the onset, since the audio is written undelayed: the first frame at or after
  it, so 0–1 frame late.
- **Frames:** frame k sets `offline.t = k/fps`, runs `step(1/fps)` and the lens, and, from `from` on, is
  encoded at time k/fps − from. Studio lanes, kick track and bank run through their usual hooks on
  `audio.time` = `offline.t`. The flow has no GPU time limit while rendering (`GpuFluid.unlimited`), so it
  runs at full speed on any grid. One frame is in flight at a time.
- **Encoding:** `VideoEncoder` H.264 High, a key frame every 2 s. With `quantizer` set (the dialog's High and
  Master: 20 and 16), `bitrateMode: 'quantizer'` gives constant quality at level 6.2; otherwise a target
  `bitrate` at the lowest level that fits (`avcCodec`). Smoothing follows the panel unless `smooth` is given; the song's slice through `AudioEncoder` AAC up front, interleaved by time. `Mp4Muxer` writes ftyp,
  a 64-bit mdat and the samples as they come, and moov at the end; the header is patched last. The sink is
  a file handle (`options.file`, streamed) or memory and `saveBlob` (at most 1.5 GB). The page is restored
  before the file handle closes: the browser checks a large file then, which can take minutes.
- **Options** (defaults): `from` 0, `to` the song's end, `width` 1080, `height` 1920, `fps` 60, `chem`
  '2048', `flow` 512, `smooth` true, `look` null, `seed` 1, `bitrate` 40e6, `audioBitrate` 256000,
  `encode` true, `hashes` (frames whose chemistry hash goes into the log).

## Clip export

`src/clip.ts` (the **Clip** button) chooses a stretch of the song and hands it to `render.save`.

- **Shape.** `shape.aspect` (`src/ui.ts`) makes `resize()` size both canvases to the clip's aspect, so every mode frames the
  picture as the export will. The page shows them with `object-fit: contain`. VJ mode closes the clip row.
- **Loop.** `audio.setRange([from, to])` repeats the stretch with the source's own loop points. It applies only when playback is
  inside it, so clicking elsewhere on the waveform plays on normally.
- **Bars.** Starts, ends and lengths follow Studio's beat grid (`hooks.grid`). `findDrops` compares the low end over the 8 s after and before each moment.
- **Export.** The chemistry and flow grids are the ones in use, since the chemistry grid sets the size of the pattern. 30 fps files take two
  simulation steps per frame (`steps`), so they move like the 60 fps picture. `from` and `to` are rounded to frames. Files up to 0.9 GB
  stay in memory and are saved without asking; larger ones ask where to go first.
- **Without WebGPU** it plays the stretch once and records it (`rec.begin({ span })`).

## Persistent state

Everything is stored in `localStorage`:

| Key            | Contents                                   |
|----------------|--------------------------------------------|
| `stp.panel.v2` | which panel sections are open              |
| `stp.map` | whether the (F, L) map is shown              |
| `stp.presets.v1` | the 16 preset slots                      |
| `stp.midi.v1`  | MIDI bindings and roles                    |
| `stp.daw.v1`   | the DAW port and its options               |
| `stp.vj.v1`    | VJ mode on/off and the pads option         |
| `stp.rec.v1`   | recording frame and "start the song" option |
| `stp.img.v1`   | the loaded image's mask (grayscale PNG), its name and Invert |
| `stp.grid.v1`, `stp.flowGrid.v1` | chemistry and flow grid choices (outside presets) |
| `stp.smoothView.v1` | "Smooth fine grids" |
| `stp.studio.v1` | Studio lanes (with music sources), kick bank, edited kicks with optional slot numbers, the kick lane switch and a hand-set grid, per song (name and length) |
| `stp.studioSnap.v1` | Studio's Snap setting |
| `stp.studioSize.v1` | Heights of Studio (with and without the kick editor) and of the song and kick rows; whether a selected point shows its value |
| `stp.studioIdle.v1` | Studio's Pause with song setting (on by default) |
| `stp.clip.v1` | clip shape, length, file type, snap and loop, and the clip per song |
| `stp.render.v1` | Render HD dialog choices, and the range per song |

**Scenes** (`src/scenes.ts`) go through the same snapshot as Studio files (`applySettings` in `src/studio.ts`): the
page's defaults read from the markup (`defaultSettings`), with the scene's own values on top. An unknown control id throws.
The image, the particle counts, the grids and MIDI are left out, and nothing in Studio's data is touched. `studio.quietly` keeps an
armed Studio from recording the change. The settings to go back to are kept for the session only.

The defaults live in `P0` in `src/state.ts`. They must match the `value` / `checked` attributes in the
template. `ui.init` also reads the checkboxes back into `prm`, because browsers can restore form
state on reload.


Surface looks live in surfaceLooks in src/shaders.ts. setMode moves a single control group beside the active palette. Each renderer supplies heightAt to SURFACE_GLSL. surfaceParams (src/sim.ts) gives the shared material and audio parameters. src/lens.ts handles bloom after overlays. The previous look is session-only and independent of MIDI presets.
With a 3D surface (WebGPU) the draw pass writes a G-buffer instead of a lit picture: three rgba16float targets holding the unlit background and overlays with the displacement height, the palette color with its weight, and the relief slopes per picture texel with the material term and palette value (GOut in src/stirgpu.ts). The surface pass (src/geometry.ts) rebuilds the bump normal from the mesh's tangent frame and lights it with the same material code, so light, reflections and rims follow the 3D shape.

Displacement does not read the picture. `StirGPU.relief` redraws the same G-buffer shader (height only, one r16float target) at about one texel per simulation cell, then blurs it with a separable Gaussian whose σ per axis combines Smoothing, 2(2^s − 1) cells, with 0.6·√(Δ² − 1) for a mesh Δ > 1 cells per vertex. The blur samples with the surface's own sampler, so it wraps as the surface does. The mesh (`u.grid`) has vertices in proportion to the cells along each direction, capped by `meshBudget`: 2·10⁵ live and 10⁶ in a render, never below twice the base 384 × 128. Vertices and fragments read that one texture through a cubic B-spline (4 bilinear taps; the fragment's gradient takes 8), so the lighting's displacement slope is the gradient of the height that moved the vertices.
