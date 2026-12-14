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
                   on the GPU (used by the WebGPU backend)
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
src/desktop.ts     the only place the page and the desktop app differ: saving a file (download or Save
                   dialog) and window full screen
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
src/vj.ts          VJ overlay and pop-out window
src/rec.ts         video recording (live take): canvas crop + audio tap → MediaRecorder
src/lens.ts        view lens: mirrors, kaleidoscope, rotate/spin, twist, bulge as a last screen pass
src/lab.ts         hidden Stirred comparison harness, timed recording and offline frame capture
src/studio.ts      Studio: per-song automation lanes and the editable kick track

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
4. **Upload.** WebGL2 receives a 64² velocity and vorticity texture. WebGPU reads the GPU fluid buffer directly.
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
- **Studio** (`src/studio.ts`): when a song loads and Studio is open, a worker runs the same detector over
  the whole file (fed 10 s mono chunks) and keeps a peak envelope for the waveform. Two hooks in
  `state.ts` connect it to the frame: `hooks.kicks()` (called from `feat.update`) returns the track's kicks
  between the last and the current song time, and replaces the live detector while **Use these kicks** is on;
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
- Jog wheels add a relaxing Gaussian vortex to the fluid (`SpectralFluid.addVortex`).

## Lens

`src/lens.ts` is a view-only last pass, in every mode. After `step()` draws the frame, the frame loop
calls `lens.apply(dt)` (before `rec.frame()`, so recordings include it). When the lens is on and not the
identity, it blits the canvas into a screen-size RGBA8 texture (linear filtering, mirrored-repeat
wrap) and redraws the screen through a map of points: bulge (a radial power law), twist (a rotation
that fades as e^(−r²)), mirror fold (halves, quadrants, or N dihedral kaleidoscope slices), then
rotation. The controls are one set of DOM elements, moved into the active mode's view section.
Nothing in the simulation reads the lens.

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

## Persistent state

Everything is stored in `localStorage`:

| Key            | Contents                                   |
|----------------|--------------------------------------------|
| `stp.panel.v2` | which panel sections are open              |
| `stp.presets.v1` | the 16 preset slots                      |
| `stp.midi.v1`  | MIDI bindings and roles                    |
| `stp.vj.v1`    | VJ mode on/off and the pads option         |
| `stp.rec.v1`   | recording frame and "start the song" option |
| `stp.img.v1`   | the loaded image's mask (grayscale PNG), its name and Invert |
| `stp.grid.v1`, `stp.flowGrid.v1` | chemistry and flow grid choices (outside presets) |
| `stp.smoothView.v1` | "Smooth fine grids" |
| `stp.studio.v1` | Studio lanes, edited kicks and "Use these kicks", per song (name and length) |

The defaults live in `P0` in `src/state.ts`. They must match the `value` / `checked` attributes in the
template. `ui.init` also reads the checkboxes back into `prm`, because browsers can restore form
state on reload.


Surface looks live in surfaceLooks in src/shaders.ts. setMode moves a single control group beside the active palette. Each renderer supplies heightAt to SURFACE_GLSL. surfaceParams (src/sim.ts) gives the shared material and audio parameters. src/lens.ts handles bloom after overlays. The previous look is session-only and independent of MIDI presets.
