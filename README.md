# Musical PDEs

A music visualizer built from partial differential equations. In the first mode (Stirred
reaction–diffusion), frequency bands from a song stir a 2D Navier–Stokes flow, each at its own
vortex size (bass large, treble small), and the flow carries two reacting chemicals. Each kick sends
out a shockwave from a damped wave equation, and the shockwave changes the reaction where it passes. In
the second mode (Aggregation–diffusion), a density pulsates between organized geometric patterns as
it lowers a non-local interaction energy whose length scales are set by the loudest bands. In the
third (Chladni plate), the music rings a vibrating square plate and sand settles on its nodal lines;
higher notes draw finer figures.

You can also load an image or logo: the pattern then grows only inside it, the flow tears it apart
and it grows back. Optional flow tracers show the streamlines that carry the chemicals, and an optional
lens (mirrors, kaleidoscope, twist, bulge) reshapes the picture in every mode.

Everything runs live in the browser, in a single HTML file. The fluid runs on the CPU
(pseudo-spectral, 64²). The chemistry (512²) and the shockwaves (256²) run on the GPU with WebGL 2.

## Run it

Open `index.html` in a recent desktop Chrome, Edge, Firefox or Safari. Then drop an audio file on
the page, or press **Demo**. Drop an image (or use **Image…**) to grow the pattern in its shape. You need WebGL 2 with `EXT_color_buffer_float`.

To use a MIDI controller, serve the page instead of opening the file:

```bash
python3 -m http.server 8765    # then open http://localhost:8765
```

Keys: **Space** play/pause · **H** hide panels · **F** full screen · **R** reseed · **V** VJ mode · **E** record a
video. The **Info** button explains every control.

## Documentation

- [docs/USER_GUIDE.md](docs/USER_GUIDE.md): how to use the visualizer, the modes, presets, MIDI
  controllers, VJ mode and recording a video.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the code is organized, what one frame does, and
  how to build and test it.
- [docs/model.tex](docs/model.tex): the full mathematical model, with equations, discretizations,
  audio feature extraction and every constant.

## Build

`index.html` is generated. Edit the files in `src/` and rebuild:

```bash
python3 build.py    # inlines src/*.js into src/template.html -> index.html
```

## Privacy

The hosted page counts visits with [GoatCounter](https://www.goatcounter.com). It sets no cookies
and stores no IP addresses. It sends only two events: "played the demo" and "played your own file".
Your audio never leaves the browser, and nothing is counted when you open the page locally. To turn
counting off in a fork, set `GC_CODE = ''` in `src/template.html` and rebuild.

## License

MIT, see [LICENSE](LICENSE).
