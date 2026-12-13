# Architecture

This document covers how the code is organized. For the equations, discretizations and constants,
see [model.tex](model.tex).

## Files

```
src/template.html  page markup and CSS, with /*FLUID*/ and /*MAIN*/ placeholders
src/fluid.js       FFT, FFT2D, SpectralFluid: 2D vorticity Navier–Stokes with audio-band shell forcing
src/rd.js          reaction kinetics (Gray–Scott, Brusselator, Barkley, complex Ginzburg–Landau):
                   GLSL + JS per model, float64 CPU reference RDRef, linearization rdLinear
src/mfg.js         aggregation–diffusion mode: parameters, CPU reference MFGRef, GPU solver
src/chladni.js     Chladni plate mode: shells, shell weights from the spectrum, shell selection
                   (ClaPlate), the mode list for the GPU and a CPU evaluation of A² and ∇A²
src/kick.js        time-domain kick detector (also runs as an AudioWorklet)
src/music.js       optional analysis worker, section events, Turing schedule and seeded random streams
src/lab.js         hidden Stirred comparison harness, timed recording and offline frame capture
src/midi.js        MIDI logic with no DOM: parsing, control classification, mapping, pickup,
                   the deck performance engine (MidiPerform)
src/main.js        audio analysis, parameter mapping, WebGL passes, UI, offline mode, window.__viz
src/midiui.js      Web MIDI ports, MIDI panel, guided setup, learn mode
src/vj.js          VJ overlay and pop-out window
src/rec.js         video recording (live take): canvas crop + audio tap → MediaRecorder
src/lens.js        view lens: mirrors, kaleidoscope, rotate/spin, twist, bulge as a last screen pass
build.py           inlines everything into index.html
index.html         the built page (generated: do not edit)
```

`build.py` strips each module's `module.exports` line and pastes the modules into the template.
The pure modules (`fluid`, `mfg`, `chladni`, `rd`, `midi`, `kick`) go in as globals. `main.js` is one block
scope, and `midiui.js`, `vj.js`, `rec.js` and `lens.js` are inserted inside it, so they share its names without putting
them on `window`. The pure modules also load in Node through `module.exports`.

## One frame (stirred mode)

`step(dt)` in `main.js` runs once per animation frame:

1. **Audio analysis.** FFT spectrum, six band envelopes (sub … air), loudness, brightness (spectral
   centroid), onsets, and kicks from the detector queue. Each kick gets descriptors: distortion,
   decay time, pitch and strength.
2. **Parameters.** Brightness and loudness set the kinetics' two parameters (for Gray–Scott, F and
   k along the saddle-node curve k = √F/2 − F). Kicks drive the reaction pulse and the flow pulse.
3. **Fluid (CPU, 64²).** A pseudo-spectral vorticity equation with 2/3 dealiasing. AB2 handles the
   nonlinear and forcing terms; backward Euler handles viscosity and drag. Band b forces the
   wavenumber shell |k| ≈ 2, 3, 5, 7, 10, 14. Substeps follow a spectral CFL condition, at most 16 per
   frame. When more would be needed, the fluid runs slower than real time for that frame ("time
   dilation") instead of going unstable.
4. **Upload.** Velocity and vorticity go to the GPU as a 64² texture.
5. **Transport (GPU, 512²).** Semi-Lagrangian advection of the chemicals with an RK2 backtrace and
   Catmull–Rom interpolation clamped to the local 2×2 min/max. Bilinear interpolation would add
   numerical diffusion about as large as the chemicals' own and wash out the patterns.
6. **Shockwaves (GPU, 256², optional).** A damped Klein–Gordon equation, stepped with symplectic
   Euler and carried by the flow. The pattern and the vorticity set the local wave speed. Kicks
   launch sources, and the damping follows the kick spacing so rings don't pile up.
7. **Reaction (GPU, 512²).** Explicit steps of the chosen kinetics. Each frame takes a variable
   number of steps, capped at 64. A local reaction clock lets the waves speed the reaction up or
   slow it down. The kill rate (or the model's equivalent) varies with the local vorticity, so the
   pattern takes the shape of the eddies.
8. **Measure.** Pattern coverage is measured every 8 frames; it feeds the optional fill
   limiter and reseeds a dead canvas. NaN guards in the shaders and a reseed on non-finite means
   keep the simulation running.
9. **Tracers (GPU, optional).** Particles in an RGBA32F texture (position, age, lifetime) take RK2
   midpoint steps through the Catmull–Rom-interpolated velocity texture, plus the wave push, and
   respawn at random when their lifetime ends. They are drawn as line segments from last frame's
   position into a screen-size trail buffer that fades by blending.
10. **Render.** The draw pass shades the chemical as a lit height field with the chosen colormap,
   and composites the trail buffer on top.

With an image loaded, the reaction pass also reads an R8 mask texture and moves the kinetics' second
parameter toward the model's "no pattern" value `imgOff` (in `rd.js`) outside the image, the
advection pass scales the velocity by 1 − hold·mask, and a source pass (`fsImgSeed`) re-seeds empty
sites of a jittered lattice inside the image at the Refill rate. The mask is
made once on load: fit to 80% of the grid, alpha or luminance (inverted if the background is the
lighter side), stretched to [0, 1] and blurred (periodic Gaussian, σ = 3 cells).

In aggregation mode the fluid, chemistry and waves for the stirred mode are not stepped. `mfgStep()`
advances the density instead. Each step is an upwind finite-volume drift followed by a Fourier-space
implicit solve on the GPU, and mass is conserved exactly.

In Chladni plate mode `claStep()` runs instead. The audio spectrum goes to `plate.update()`, which
picks the strongest shells and returns their modes. One GPU pass sums the modes into a 512² RGBA16F
field texture holding A² and ∇A² on the torus [0, 2)² (four mirrored plates, linear filtering). The
sand is another particle texture: Euler–Maruyama steps of the sand SDE, with substeps so the noise
step stays below 0.004 plate units at the antinodes (at most 32). Grains are drawn as points into the
trail buffer, and the draw pass maps the sand density through the colormap. The fluid is stepped only
when **Stir the sand** is on.

## Audio

- **File playback**: the file is decoded with Web Audio and played through a 60 ms delay, which hides
  the detector and analysis latency. The bands come from an `AnalyserNode`.
- **Kick detector** (`src/kick.js`): band-limited energy envelopes (40–300 Hz against 130 Hz–10 kHz),
  evaluated every 128 samples in an AudioWorklet. A kick is a fast rise in the low band that the rest
  of the spectrum doesn't share. The median latency is about 28 ms. Without AudioWorklet support, an
  FFT-based detector in `main.js` is used instead.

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

`src/lens.js` is a view-only last pass, in every mode. After `step()` draws the frame, the frame loop
calls `lens.apply(dt)` (before `rec.frame()`, so recordings include it). When the lens is on and not the
identity, it blits the canvas into a screen-size RGBA8 texture (linear filtering, mirrored-repeat
wrap) and redraws the screen through a map of points: bulge (a radial power law), twist (a rotation
that fades as e^(−r²)), mirror fold (halves, quadrants, or N dihedral kaleidoscope slices), then
rotation. The controls are one set of DOM elements, moved into the active mode's view section.
Nothing in the simulation reads the lens.

## Recording

`src/rec.js` records only the simulation canvas. The panel, bar, VJ overlay, toasts, the red edge and
the frame mask are DOM elements over the canvas, so they never reach the video and every control
keeps working while recording.

- **Video.** After each `step()` the frame loop calls `rec.frame()`. It copies a centred crop of the
  WebGL canvas (`preserveDrawingBuffer` is on) into a 2D canvas of the chosen frame (window, 16:9,
  9:16 or 1:1; even sizes for H.264) and pushes one frame with `requestFrame()` on a
  `captureStream(0)` track. The crop keeps the aspect fixed at the start, so resizing the window
  mid-take doesn't stretch the video.
- **Audio.** `audio.out` (after the 60 ms delay) also feeds a `MediaStreamAudioDestinationNode`, so
  the file has the audio as heard, lined up with the picture the same way the screen is.
- **Encoding.** `MediaRecorder` with the first supported type: H.264 + AAC in MP4, otherwise VP9 or
  VP8 + Opus in WebM. Video bitrate is about 16 Mbit/s at 1080p, scaled by pixel count (6–40 Mbit/s).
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

The defaults live in `P0` in `main.js`. They must match the `value` / `checked` attributes in the
template. `ui.init` also reads the checkboxes back into `prm`, because browsers can restore form
state on reload.


Surface looks live in surfaceLooks in main.js. setMode moves a single control group beside the active palette. Each renderer supplies heightAt to SURFACE_GLSL. bindSurface uploads shared material and audio parameters. lens.js handles bloom after overlays. The previous look is session-only and independent of MIDI presets.
