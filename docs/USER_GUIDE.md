# Musical PDEs

Press **Demo** or drop a song onto the page. Switch modes at the top of the panel while the music plays. **Info** gives tips for the current mode.

## Play on desktop

Drag the divider to resize the sidebar. Double-click it to reset. **H** hides or restores the entire interface.

- Choose **Main**, **Motion**, or **Bands** below the settings. Click a fader label to change its assignment. Moving a motion fader turns on the corresponding lens effect.
- Open **Model** for simulation settings and grid sizes. On the Chladni plate, expand **Stir the sand** to adjust the flow grid.
- Open **Bands** to see the input level under each strength slider.
- Use **Look** for colors and lighting, **View** for geometry and lens effects, and **Tools** for presets, MIDI, and readouts. **Info** includes the equations for the current mode.
- The preview fills the available space and crops the edges as needed. Press **H** to see the full frame.
- The sidebar width and fader assignments are saved on this device. Smaller windows use the compact panel.

## Pick a pattern

| Mode | What to try |
| --- | --- |
| Reaction-Diffusion | Turn up **Stir gain** to stretch spots into ribbons. Use the arrow under the mode name to try **Barkley** for curling waves. |
| Aggregation-diffusion | Adjust **Cluster scale** to resize the groups. Turn on **Kick pulse** to make them jump on the beat. |
| Chladni plate | Watch sand gather along quiet parts of a vibrating plate. Raise **Pitch scale** for finer lines or **Bounce** for more motion. |

### Keep spots from fading

In **Gray-Scott**, leave **Music** on. Brighter sounds change the feed rate **F**. Volume helps set the loss rate **L**. The dot on the map follows both values. Turn off **Show map** to hide it.

**Pattern persistence** starts on and slows fading when few spots remain. If the screen goes blank, press **R**. If the pattern fills the screen, try **Fill limiter**.

For a steadier look, choose **Manual** and pick a preset. Raise **L** a little to make spots fade faster. Lower it to help them last. **Loss swing** makes the rate depend on which way a swirl spins.

## Match the music

- Open **Audio bands** and raise a band's strength to give that part of the song more influence. In Reaction-Diffusion it drives the flow harder, in Aggregation the clusters, and on the plate the resonances in that range. Try turning down the treble to bring out the bass.
- In Reaction-Diffusion and Aggregation, **k** sets the size of swirls or clusters. Lower values make larger shapes.
- In Reaction-Diffusion, **Flow speed** changes how fast patterns travel. **Idle reaction** changes how fast they grow or fade. Enable **Kick shockwaves** and **Show wavefronts** to see each pulse.

## Change the look

On the plate, open **Stir the sand** to adjust the flow. **Sand coupling** sets how closely grains follow it. Find **Sand brightness** and **Trail** in **Look**.

Choose a **Look**, then adjust **Colors**. Raise **Relief** for deeper ridges or **Bloom** for a glow.

In Reaction-Diffusion, drop in a logo to grow patterns inside it. Try **Invert** if the background fills instead. On the plate, use **Sand from image** to start the grains in a shape.

For a 3D view, open **View** and pick a **Surface** under **Geometry**. Try **Torus** with a little **Displacement**. Raise **Smoothing** if the edges look rough. 3D surfaces need WebGPU.

## Save settings and play live

- In **Presets**, choose **Save current settings** and click a slot. Click the slot again to recall it. Pick the mode, kinetics and view separately.
- For MIDI, use the desktop app or serve the page [locally](../README.md#run-it). Choose **Connect**, then **Guided setup**. Use **Learn** for extra knobs. If a knob seems stuck, turn it past the current value.
- **V** opens the VJ controls. Use **Pop out** to keep the controls on your laptop and the picture on a projector.

## Plan changes in Studio

Press **S** with a song loaded. Drag on the waveform to seek. Scroll to move through the lanes. To zoom the timeline, pinch or hold **Ctrl** (**Cmd** on a Mac) and scroll. Hold **Shift** and scroll to move along it. On desktop, Studio puts controls on either side of the full preview. Drag the top edge of the timeline up to see more lanes and spread the settings across more columns. Drag it down to enlarge the preview. Settings share tabs when space is tight. Double-click the edge to reset. Press **H** to hide the interface.

Drag the top edge of Studio, or the bottom edge of a row, to change its height. Double-click the edge to reset it. Drag the four dots on a lane to reorder the lanes. A setting that several modes share, such as **Zoom** or **bass wavenumber**, is one parameter and changes all of them.

Hover over the **i** beside **Kicks**, or the one on the top lane, to see the mouse and keyboard controls.

**Undo** (**Ctrl+Z**) and **Redo** (**Ctrl+Y**) cover lanes, kicks and the beat grid.

With **Pause with song** on, the picture stops computing while the song is paused. It runs for about two seconds when you change a setting or move the playhead.

1. Check the kicks. Click to add one, drag to move it or change its strength, and double-click to delete it. **Shift**-click selects a range and **Ctrl**-click adds single kicks. **Ctrl+C** copies the selected kicks with their spacing and types, and **Ctrl+V** pastes them at the playhead, replacing the kicks there. You can also right-click the lane to paste. **Snap** lines up edits with the beat grid. **Fill kicks** places kicks on the beat or where they are detected in the song. To go back to the detected kicks, pick **Auto detect from song** and turn on **Replace current kicks**.
2. To shape a kick, keep the switch beside **Kicks** on. In the **Kick editor**, add a parameter and shape its curve. Right-click a parameter to remove it. The editor is a window: drag its title bar to move it and its edges to resize it.
   The dots on the curve work like those on a lane (step 3): click to add or select, **Ctrl**-click to select a stretch, **Shift** to bend or slide, **Ctrl+C** and **Ctrl+V** to copy. With nothing selected, **Ctrl+C** copies the whole curve, and you can paste it into another parameter. Hover over the **i** above the graph for the full list.
   Pick a kick type and a section on the left to choose what you edit. **Default** is for kicks outside the sections. A section uses only what you set in it, unless you turn on **Use Default for the rest**. **Intensity** scales everything the kick does, for that type and section. Double-click a type or section to rename it, or right-click it for its color and more. **Copy kick to…** copies all of the kick's settings to other types and sections, and **Clear** removes them.
   While the song plays, the title bar shows the parameter's value now and where its slider is.
   A parameter you add replaces its built-in reaction to kicks. **Mute built-in kick effects** turns off every other built-in reaction, for all kick types and sections: the flow, reaction and Aggregation pulses, shockwaves, the bass boost, the Chladni jump and knock, the lens bulge and the displaced-surface pulse. Shockwaves set to **On** in the editor still play.
   Open **Advanced: match a sound** to see a kick or an imported sample behind the curve. **Fit length** matches its length and **Trace the sound** copies its loudness as the curve.
   Draw sections in the **Sections** row. Double-click a section to edit its kicks, or right-click it to delete it.
3. For a longer change, choose a parameter on one of the lanes and click to place points. The first click sets the value; later ones add a point on the curve without changing its shape. Drag a point to move it, or double-click it to delete it. Hold **Shift** while dragging a point to slide it along the curve without changing the shape. Hold **Shift** and drag between two points to bend the line. You can switch a lane to another parameter later. **Add lane** is below the last lane. Click a point to select it and type its value; click it again to deselect it. Press **Tab** to hide or show the value.
   To select a stretch, click a point and **Ctrl**-click (**Cmd** on a Mac) where it should end. Drag inside the box to move it, or drag an edge or corner to stretch it. Hold **Shift** while dragging to place a copy there and leave the rest of the curve as it was. **Ctrl+C** copies the selected points and **Ctrl+V** pastes them from the selected point on, in any lane. You can also right-click a lane to copy or paste. The two numbers on a lane are the values at its bottom and top. Changing them keeps the shape.
4. Open a lane's **Options** to smooth it or flip it upside down. You can also draw it from the music, such as the bass or the kicks, or from another lane. Pick a section of the song to leave the rest of the lane as it is.
   A curve from the music keeps its full detail between its points. Moving or stretching a selected stretch keeps the curve inside it. Dragging a single point turns the curves on both sides of it into straight lines, and **Shift**-clicking a curve does the same to that curve.
5. Use **Arm** to record slider moves. If you override a lane by hand, **Back to lane** lets it take over again.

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
| R | Restart the pattern or reseed the sand |
| V | Toggle VJ mode |
| S | Toggle Studio |
| Ctrl+Z, Ctrl+Y | Undo, redo in Studio |
| Ctrl+C, Ctrl+V | Copy, paste lane points or kicks in Studio |
| Tab | Show or hide the selected point's value |
| E | Start or stop recording |
| Esc | Close Info |

If playback stutters, lower **Flow grid** or **Cell budget** in Reaction-Diffusion. On the plate, try fewer **Sand grains**.

For more detail, see the [math notes](model.tex) or the [code overview](ARCHITECTURE.md). The notes use the traditional letter k for the Gray-Scott loss rate shown as L in the app.
