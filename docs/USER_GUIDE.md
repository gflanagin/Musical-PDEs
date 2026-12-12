# User guide

## Getting started

1. Open `index.html` in a desktop browser. The simulation starts right away, with gentle idle forcing.
2. Drop an audio file (mp3, wav, ogg, m4a) anywhere on the page. You can also use **Song…** in the
   bottom bar to pick one, or **Demo** to play a demo track. The demo is synthesized unless a
   `demo.mp3` sits next to `index.html` and the page is served over http.
3. Change the settings in the side panel. The **Info** button explains every control.

The audio is decoded and analysed in your browser. Playback is delayed by 60 ms, so the visuals line
up with the kicks instead of trailing them.

| Key   | Action                          |
|-------|---------------------------------|
| Space | play / pause                    |
| H     | hide or show the panels         |
| R     | reseed the pattern              |
| V     | VJ mode on / off                |
| Esc   | close the Info dialog           |

## Modes

Choose the mode at the top of the panel.

### Stirred reaction–diffusion (default)

Six audio bands (sub, bass, low-mid, mid, presence, air) stir a 2D fluid, each at its own eddy size.
Two chemicals react while the flow carries them, so the pattern takes the shape of the flow.

- **Kinetics**: which reaction runs. Gray–Scott gives spots, labyrinths and waves. Brusselator gives
  Turing spots and stripes. Barkley is excitable: onsets launch waves that the flow tears into
  spirals. Complex Ginzburg–Landau gives spirals that break up into defect turbulence.
- **(F, k)**: the reaction's two parameters. With **Set by music**, brightness and loudness move them
  across the regime map. With **Set manually**, you set them with sliders or preset chips.
- **Flow and reaction**: how hard the music stirs (stir gain), how fast the flow evolves (flow
  speed), and how fast the reaction runs between kicks (idle reaction). A slow reaction under strong
  stirring looks marbled. A fast one gives crisp, separate blobs.
- **Flow pulse / Reaction pulse**: each kick briefly pushes the stirring or the reaction rate toward
  its "kick" value.
- **Kick shockwaves** (off by default): each kick sends out a ring from a random point. The ring can
  erase or fill in the pattern, push it around, or change the local reaction rate. Turn on **Show
  wavefronts** to draw the rings themselves.
- **Audio bands**: live meters and a forcing gain for each band. **Only the strongest bands** lets
  only the N loudest bands stir the flow.
- **View**: show the chemicals, the chemicals over the vorticity, or the vorticity alone. You can
  also pick a colormap and a zoom (how many tiles of the periodic domain fit on screen).

### Aggregation–diffusion

A density field clusters at the scales of the loudest bands: bass makes large groups and treble makes
small ones. **Speed**, **Threshold** and **Pull** set how fast it evolves, when a band starts forming
clusters, and how strongly. Optional extras: kick pulse, kick shockwaves that sweep the density
along, a peak cap (so clusters inside clusters stay bounded), and a stretched distance that elongates
the clusters along an angle.

## Presets

The **Presets** section has 16 slots. Click **Save current settings…**, then a slot. Shift+click a
slot to save straight away. Click a saved slot to glide to it over half a second. A preset stores the
simulation settings but not the mode, kinetics or view. Presets are kept in this browser. MIDI
**Export / Import** carries them to another browser.

## MIDI controllers

Any class-compliant MIDI controller works. DJ controllers get extra support (decks, jog wheels, EQs,
pads, crossfader). Serve the page over http (see the README), open the **MIDI controller** section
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
- **Pickup**: after a page change, a knob does nothing until it passes the current value. This stops
  settings from jumping.
- **Learn** binds any extra control to any panel control. **Export** saves the whole mapping and the
  presets to a JSON file.

## VJ mode

Press **V** or **VJ mode** at the bottom of the panel. The panel is replaced by a small overlay. It
shows the song, the main settings, and each deck's current page, knobs, toggles and pads. A knob that
still waits for pickup shows in orange. Everything in the overlay also works with the mouse.

**Pop out** moves the overlay into its own window, which you may need to allow pop-ups for. Put that
window on your laptop screen and make the main window full screen (F11) on the projector. Only the
simulation shows there. Keys typed in the pop-out window act on the main window.

## Troubleshooting

- **A message about WebGL 2 and floating-point render targets**: the browser or GPU lacks them. Try
  another browser or update the graphics driver.
- **Low frame rate**: the fluid slows itself down instead of going unstable ("time dilation"). Lower
  the stir gain, flow speed or reaction rates, or use a smaller window.
- **No MIDI input**: serve the page over http and press Connect. Check that the controller shows up
  in the operating system without driver warnings, and that no other program holds it exclusively.
