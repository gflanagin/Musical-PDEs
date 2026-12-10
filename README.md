# Musical PDEs

A music visualizer built from PDEs. A song drives a **Gray–Scott reaction–diffusion** system that is
**advected by a forced 2D Navier–Stokes flow**, with **kick-triggered shockwaves** (a damped wave
equation) that locally speed up the reaction. Everything runs live in the browser: the fluid on the
CPU (pseudo-spectral, 64²), the chemistry (512²) and shockwaves (256²) on the GPU with WebGL 2.

## Run it

```bash
python3 build.py          # inlines src/*.js into src/template.html -> index.html
open index.html           # or double-click; any recent desktop Chrome/Edge/Firefox/Safari
```

Drop an audio file anywhere on the page (or click "Play the demo track": if a `demo.mp3` sits next to
`index.html` and the page is served over http, it plays that; otherwise a synthesized track. `demo.mp3`
is git-ignored, so the song is never committed). Keys: Space play/pause,
H hide panels, R reseed. Needs WebGL 2 with `EXT_color_buffer_float`.

## Layout

```
src/fluid.js       FFT + SpectralFluid (2D vorticity NS, audio-band shell forcing)
src/main.js        audio features, kick tracker, (F,k) mapping, WebGL passes, UI, offline test mode
src/template.html  page markup/CSS with /*FLUID*/ and /*MAIN*/ placeholders
build.py           produces the single-file index.html (what gets published)
index.html         latest build
docs/DESIGN.md     condensed design history, equations, parameters, decisions, ideas
tests/             node + headless-browser + numpy test/calibration scripts (see below)
testaudio/         generated test tracks; put your own songs in testaudio/songs/ (git-ignored)
```

## Tests

```bash
node tests/fluid_test.js                 # FFT round trip, Taylor–Green decay vs exact
node tests/forced.js 4e-3 0.2 1.0 64     # forced fluid: urms/umax per band mix (nu mu gain N)
python3 tests/make_test_audio.py         # synthetic tracks -> testaudio/
python3 tests/kickdet.py                 # kick detector precision/recall on a ground-truth track
python3 tests/smoke.py                   # headless: load page, play demo 15 s, print state + errors
python3 tests/stress.py "<js setup>" 3   # headless offline run of testaudio/lt5.wav, checks for NaN
python3 tests/offline.py testaudio/hardcore.wav "" tag   # offline run, per-frame metrics + screenshots
```

Browser tests use Playwright (`pip install playwright && playwright install chromium`), or set
`CHROME=/path/to/chrome`. Headless WebGL runs on SwiftShader, about 1/15 real time, so keep test
clips short (5–10 s). The page exposes `window.__viz` (state, params, `runOffline(base64wav)` for a
deterministic fixed-60 Hz run that analyses the buffer directly instead of the AnalyserNode).

## Privacy

The hosted page counts visits with [GoatCounter](https://www.goatcounter.com): no cookies, no
stored IP addresses, and only two events ("played the demo", "played your own file"). Your audio
never leaves the browser. Opening `index.html` locally counts nothing. To turn counting off in a fork,
set `GC_CODE = ''` in `src/template.html` and rebuild.

## License

MIT, see [LICENSE](LICENSE).
