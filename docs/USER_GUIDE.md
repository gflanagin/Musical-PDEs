# Musical PDEs

Press **Demo** or drop a song onto the page. Switch modes at the top of the panel while the music plays. **Info** gives tips for the current mode.

## Pick a pattern

| Mode | What to try |
| --- | --- |
| Stirred reaction-diffusion | Turn up **Stir gain** to stretch spots into ribbons. Try **Barkley** under **Kinetics** for curling waves. |
| Aggregation-diffusion | Adjust **Cluster scale** to resize the groups. Turn on **Kick pulse** to make them jump on the beat. |
| Chladni plate | Watch sand gather along quiet parts of a vibrating plate. Raise **Pitch scale** for finer lines or **Bounce** for more motion. |

### Keep spots from fading

In **Gray-Scott**, leave **Set by music** on. Brighter sounds change the feed rate **F**. Volume helps set the loss rate **L**. The dot on the map follows both values.

**Pattern persistence** starts on and slows fading when few spots remain. If the screen goes blank, press **R**. If the pattern fills the screen, try **Fill limiter**.

For a steadier look, choose **Set manually** and pick a preset. Raise **L** a little to make spots fade faster. Lower it to help them last. **Loss swing** makes the rate depend on which way a swirl spins.

## Match the music

- Open **Audio bands** and raise one gain to give that part of the song more influence. Try turning down the treble to bring out the bass.
- In Stirred and Aggregation, **k** sets the size of swirls or clusters. Lower values make larger shapes.
- In Stirred, **Flow speed** changes how fast patterns travel. **Idle reaction** changes how fast they grow or fade. Enable **Kick shockwaves** and **Show wavefronts** to see each pulse.

## Change the look

Choose a **Look**, then adjust **Colors**. Raise **Relief** for deeper ridges or **Bloom** for a glow.

In Stirred, drop in a logo to grow patterns inside it. Try **Invert** if the background fills instead. On the plate, use **Sand from image** to start the grains in a shape.

For a 3D view, open **View** and pick a **Surface** under **Geometry**. Try **Torus** with a little **Displacement**. Raise **Smoothing** if the edges look rough. 3D surfaces need WebGPU.

## Save settings and play live

- In **Presets**, choose **Save current settings** and click a slot. Click the slot again to recall it. Pick the mode, kinetics and view separately.
- For MIDI, use the desktop app or serve the page [locally](../README.md#run-it). Choose **Connect**, then **Guided setup**. Use **Learn** for extra knobs. If a knob seems stuck, turn it past the current value.
- **V** opens the VJ controls. Use **Pop out** to keep the controls on your laptop and the picture on a projector.

## Plan changes in Studio

Press **S** with a song loaded. Scroll to zoom and drag on the waveform to seek.

1. Check the kicks. Click to add one, drag to move it or change its strength, and double-click to delete it. **Snap** lines up edits with the beat grid.
2. To shape a kick, enable **Use these kicks**. In the kick editor, add a parameter, turn on **Custom envelopes** and drag the curve to set how long the effect lasts.
3. For a longer change, add a **Lane** and click to place points. To follow the bass, choose it as the lane's music source and set **Low** and **High**.
4. Use **Arm** to record slider moves. If you override a lane by hand, **Back to lane** lets it take over again.

Lanes keep playing when you close Studio. Edits stay in this browser for the song. **Export** saves the lanes, kicks, grid and panel settings. Keep the song with the file so you can load it again before using **Import**.

## Record a video

Press **E** to start and again to stop. The video includes the music and picture without the controls. Check the options beside **Rec** first if you want a vertical crop or want to start partway through the song.

For a smoother export, choose **Render HD** in the recording options. Pick a time range and size, then **Start render**. Try a short clip first. Keep the window visible until saving finishes.

## Shortcuts

| Key | Action |
| --- | --- |
| Space | Play or pause |
| H | Hide or show controls |
| F | Toggle full screen |
| R | Restart the pattern or scatter sand |
| V | Toggle VJ mode |
| S | Toggle Studio |
| E | Start or stop recording |
| Esc | Close Info |

If playback stutters, lower **Flow grid** or **Cell budget** in Stirred. On the plate, try fewer **Sand grains**.

For more detail, see the [math notes](model.tex) or the [code overview](ARCHITECTURE.md). The notes use the traditional letter k for the Gray-Scott loss rate shown as L in the app.
