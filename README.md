# Musical PDEs

Play a song and watch it stir spots into ribbons, pull clusters together or shake sand into patterns. Drop in a logo to grow a pattern inside it. Use Studio to time changes to a song, then save a video with sound.

| Reaction diffusion | Aggregation | Chladni plate |
| :---: | :---: | :---: |
| ![Copper and silver swirls](docs/reaction-diffusion.jpg) | ![Rows of purple and green clusters](docs/aggregation.jpg) | ![White sand forming a flower on a black background](docs/Industrial-Strength-33s.png) |

## Running the application

Open `index.html` in a recent desktop browser or launch the Windows app. Press **Demo** or drop an audio file onto the page. **Guide** opens the user guide at the mode you are using.

Use HTTPS or localhost for WebGPU and browser MIDI. To run locally, start this command in the project folder and open [localhost](http://localhost:8765).

```bash
python3 -m http.server 8765
```

If WebGPU is unavailable, the app tries WebGL 2 with `EXT_color_buffer_float`. Open `index.html?gpu=webgl` to try that option directly. 3D surfaces need WebGPU.

## Documentation

- [User guide](docs/USER_GUIDE.md) for controls, Studio, MIDI and recording
- [Math notes](docs/model.tex) for the equations and how audio drives them
- [Code overview](docs/ARCHITECTURE.md) for developers

## Build

`index.html` is generated. Edit the files in `src/` and rebuild:

```bash
npm install         # once: esbuild and TypeScript
python3 build.py    # bundles and inlines src/ into src/template.html -> index.html
npm run typecheck   # optional: type-check the TypeScript modules
```

The desktop app (Tauri, in `src-tauri/`) needs Rust and the Visual Studio C++ build tools:

```bash
npx tauri dev       # build the page and run the app
npx tauri build     # installer in src-tauri/target/release/bundle/nsis/
```

## Privacy

The hosted page counts visits with [GoatCounter](https://www.goatcounter.com). It sets no cookies
and stores no IP addresses. It sends only two events, "played the demo" and "played your own file".
Your audio never leaves the browser, and nothing is counted when you open the page locally. To turn
counting off in a fork, set `GC_CODE = ''` in `src/template.html` and rebuild.

## License

MIT, see [LICENSE](LICENSE).
