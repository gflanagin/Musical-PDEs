# Musical PDEs

The app shows this guide too. Press **Guide** and it opens at the mode you are using.

## Getting started

Press **Demo** or drop a song onto the page. Switch modes at the top while the music plays.

| Mode | What you see |
| --- | --- |
| [Reaction-Diffusion](#reaction-diffusion) | Music stirs spots, stripes and spirals into swirls. It has four reactions to choose from. |
| [Aggregation-diffusion](#aggregation-diffusion) | A crowd gathers into clusters. Each part of the music makes its own size. |
| [Chladni plate](#chladni-plate) | Sand settles along the quiet lines of a vibrating plate. |

Not sure where to start? Press **Scenes** at the top and click a picture. See [Scenes](#scenes).

### Find your way around

- The sidebar on the right holds the settings. **Model** has the simulation itself, **Bands** sets how strongly each part of the music counts, **Look** has colors and lighting, **View** has 3D surfaces and lens effects, and **Tools** has presets, MIDI and readouts.
- The six faders under **Live controls**, at the bottom of the sidebar, are quick copies of sliders from the settings. Three buttons above them choose which six you see. **Main** has the most useful sliders for the current mode. **Motion** has zoom, spin, twist and other camera effects. **Bands** has the strength of each audio band.
- Click the name under a fader to put a different slider there. Moving a **Motion** fader also turns its effect on.
- Drag the divider to resize the sidebar. Double-click it to reset. Its width and your fader choices are saved on this device. Smaller windows use a compact panel without the faders.
- The picture fills the available space and crops the edges as needed. Press **H** to hide the entire interface and see the full frame. Press it again to bring the controls back.
- Press **S** or choose **Studio** at the top to plan changes along a song's timeline. See [Studio](#studio).

If playback stutters, lower **Flow grid** or **Cell budget** in Reaction-Diffusion. On the plate, try fewer **Sand grains**.

## Scenes

A scene is a finished look to start from. It sets the simulation, the surface and camera, the colors and lighting, and how the bands and kicks move the picture, all together.

- Press **Scenes** at the top to open the strip. Rest the pointer on a picture to see it move, and click it to use it. The strip stays open so you can try several.
- After that, change anything you like. A scene only moves the ordinary controls in the sidebar.
- **Back to my settings** returns to what you had before. If you try several scenes in a row, it goes back to before the first one. If you change something by hand in between, it goes back to that.
- The song, a loaded image and everything in Studio stay as they are. Studio lanes keep moving their sliders, and custom kick effects still play on top of the scene.
- To keep a scene you have changed, export the project from Studio. The numbered presets in **Tools** leave out the mode, the surface and the colors.
- Some scenes use a 3D surface, which needs WebGPU. Without it they show as a flat picture.

A scene starts a new pattern, so give it a few seconds to grow.

## Reaction-Diffusion

Two chemicals react and spread while the music stirs them. Bass makes large swirls and treble makes small ones. Use the arrow under the mode name to change the reaction.

- **Stir gain** sets how hard the music drives the flow. Turn it up to stretch spots into ribbons.
- **Flow speed** changes how fast patterns travel. **Idle reaction** changes how fast they grow or fade.
- Turn on **Kick shockwaves** to send a wave out from each kick. It speeds up the reaction and pushes the pattern as it passes.
- Choose **Music** to let the song move the two reaction settings, or **Manual** to pick a preset and move them yourself. The dot on the map shows where you are. Turn off **Show map** to hide it.
- **Onsets drop new seeds** adds small disturbances at random places when a new sound starts, such as a drum hit. Stronger hits add more. They grow into new spots, bumps or waves, depending on the reaction. Turn it off to leave the pattern to itself.
- Turn on **Image** and pick a logo, or drop one onto the page, to grow patterns inside it. Try **Invert** if the background fills instead.

### Gray-Scott

Chemical **b** makes more of itself by using up **a**. **Feed (F)** adds fresh **a**, and **loss (L)** removes **b**. Spots, worms and mazes appear where growth and loss nearly balance.

- With **Music**, brighter sounds lower **F** for finer waves. Louder music lowers **L** to help the pattern fill in.
- For a steadier look, choose **Manual** and pick a preset. Raise **L** a little to make spots fade faster. Lower it to help them last.
- **Loss swing** makes the loss rate depend on which way a swirl spins.
- **Pattern persistence** starts on and slows fading when few spots remain. It works with **Music**. If the screen goes blank, press **R**.
- **Fill limiter** does the opposite. With **Music**, it slowly raises **L** while the pattern covers more than about half the screen, which thins it out. It starts off.

The curve on the map marks where a uniform mix can no longer keep **b** alive. Many of the best patterns sit close to it.

### Brusselator

This reaction can start patterns on its own. The second chemical spreads eight times faster than the first, so small bumps grow into evenly spaced spots and stripes. This is a Turing instability. It starts once **B** passes about 2.9.

- With **Music**, louder music raises **B** and brings the pattern out. Brighter sounds lower **s** for finer detail.
- With **Manual**, start at **spots** and raise **B** slowly to see spots join into a labyrinth.
- **B swing by ω** raises **B** in swirls that spin one way and lowers it in the others. Near the threshold, only some swirls carry a pattern.
- **Turing crossing on bass returns** holds the pattern back just before the bass comes in, then releases it. Load a song and choose **Music** to use it.

The two lines on the map mark where patterns start and where the uniform mix would begin to oscillate.

### Barkley

This is an excitable medium, like heart tissue or a stadium wave. A strong enough push sets off a wave. The medium behind it needs time to recover before it can fire again. A broken wave curls into a spiral.

- With **Music**, louder music lowers the threshold **b** for faster waves and tighter spirals. Brighter sounds lower **a** for thinner bands.
- With **Manual**, compare **spirals** with **fragile**, where waves break easily.

Past the curve on the map, waves die out before they can travel.

### Complex Ginzburg-Landau

Every point swings back and forth like a small pendulum and pulls on its neighbors. Color shows where each point is in its swing. Spirals turn around points where the swing stops.

- With **Music**, quiet passages keep the spirals smooth and loud ones break them into turbulence. Brighter sounds raise **α**.
- With **Manual**, compare **spirals** with **turbulence**. Try **frozen** or **glass** for something calmer.

The curve on the map is where 1 + αβ = 0. Past it, neighbors can no longer stay in step. This is the Benjamin-Feir instability.

## Aggregation-diffusion

A crowd keeps rearranging itself to lower an interaction potential. Each person's potential depends on how everyone else is spread out, so it changes as the crowd moves. The music shapes it. Each audio band rewards clusters of its own size, large for bass and small for treble. Crowding and diffusion push back and keep clusters from collapsing. People only move, so the total never changes.

- Adjust **Cluster scale** to resize the groups.
- **Threshold** sets how strong a band must be before it forms clusters. **Pull** sets how tightly it draws them together.
- **Speed** changes how fast the crowd moves. Turn on **Kick pulse** to give it a burst on each beat.
- **Only the strongest bands** keeps a few cluster sizes at once so the picture stays clear. If clusters become too sharp, turn on **Peak cap**.
- Turn on **Kick shockwaves** to push the crowd outward from each kick.

## Chladni plate

The music makes a square plate vibrate at its natural frequencies. Sand bounces away from the parts that move and collects along the lines that stay still. Each shape rings at its own frequency, and higher notes ring finer shapes.

- **Pitch scale** changes which shape a note rings. Raise it for larger, simpler shapes and lower it for finer ones, the same way **Vortex scale** and **Cluster scale** work.
- Raise **Settle** for clearer lines or **Bounce** for more motion.
- **Shells at once** mixes several resonances. One gives the cleanest shapes.
- With **Kicks move the drive point** on, kicks shake the plate from a new place and change the figure. **Kick knock** makes the grains jump.
- Expand **Stir the sand** to let the music's flow carry the grains. **Sand coupling** sets how closely they follow it.
- Use **Sand from image** to start the grains in a shape.
- Find **Sand brightness** and **Trail** in **Look**. Press **R** to pour the sand again.

## Match the music

The song is split into six bands from **sub** to **air**. In every mode, low bands make large shapes and high bands make small ones.

- Open **Bands** and raise a band's strength to give that part of the song more influence. In Reaction-Diffusion it drives the flow harder, in Aggregation the clusters, and on the plate the resonances in that range. Try turning down the treble to bring out the bass.
- In Reaction-Diffusion and Aggregation, **k** sets the size of swirls or clusters. It is roughly how many fit across the simulation, so lower values make larger shapes.

## Modulate any slider

Any slider can move by itself. Press the small wave at the end of its row, or the one that appears on a live fader, and choose **Add a source**. The handle stays where you put it, and a violet mark shows the value in use right now.

- **Amount** sets how far the source pushes, up to the slider's whole range. Below 0 it pushes the other way. Double-click it for no effect.
- **Music** sources are kicks, onsets, the six bands, loudness and brightness. **Smoothing** makes a band react more slowly, and **Fade** sets how long a kick or onset lasts.
- **Oscillator** repeats by itself. Its length can follow the beat, from a quarter beat to 16 bars, or be set in seconds. **Ramp down** over 1 bar gives a push on the first beat of each bar. **Ramp up** over 16 bars builds slowly. The beat comes from the song, and you can correct it in [Studio](#studio).
- **Simulation** sources measure the picture itself: how much the pattern covers, how fast the fluid flows or spins, how dense the tightest cluster is, or how high the plate rings. They push up when the measurement is above its recent average and down when it is below. Try **Vorticity** on **Relief**, or **Pattern coverage** on **Zoom**.
- A slider can have up to six sources, which add up. The checkbox beside a source switches it off without losing it. **Pause all modulation** stops everything at once.
- With a song loaded, each modulated slider gets a lane in [Studio](#studio). The dashed line is the slider's own value and the solid curve is the value in use. Music and oscillator sources are drawn for the whole song. Simulation sources fill in as the song plays. Press **Modulation** on the lane to change its sources, or **×** to hide the lane.
- You can still move a modulated slider, by hand, MIDI or a Studio lane. Kick effects from the **Kick editor** act on top.

**Export** in Studio saves modulation with the other settings. Preset slots do not include it. Applying a scene replaces it, and reloading the page clears it.

## Change the look

The settings in **Look** and **View** change only how the picture is drawn, except for a few 3D options that say so below. Start with a **Look preset**. It sets the colors, material, light and the sliders under them in one step. Then adjust anything you like. **Restore previous settings** brings back what you had before.

### Look

- **Show** picks what is drawn. In Reaction-Diffusion you can add the flow's rotation as a red and blue tint, show only the rotation, or show only the tracers. In Aggregation you can add the potential.
- **Colors** is the palette. **Color motion** changes it over time: **Static** holds it still, **Spectral drift** follows how bright and loud the music is, and **Cycle** turns through the hues steadily. **Original** lets only the **Shifting hues** palette follow the music.
- **Material** sets how the surface takes light. **Classic** is softly glossy and **Clay** is matte. **Liquid chrome** and **Obsidian** have sharp reflections. **Iridescent** changes color with the angle. **Bioluminescent** glows on steep slopes, **Molten** glows in seams, **Neon contours** draws glowing outlines, and **Acid glass** adds a green rim.
- **Light** stays **Fixed** or moves in an **Orbit**. **Music + orbit** also turns it with the brightness of the sound and deepens the relief on kicks.
- **Relief** sets how deep the pattern's bumps look. At 0 the surface is flat.
- **Broad slopes** adds the larger hills and valleys to the shading, so the picture looks less like fine texture.
- **Curvature** brightens ridges and darkens creases.
- **Occlusion** darkens hollows that are closed in by higher ground.
- **Bloom** makes the bright parts glow into their surroundings.
- On the Chladni plate, **Sand brightness** sets how bright the grains are and **Trail** how long they leave a streak.

### 3D surfaces

These are in **View** under **Geometry** and need WebGPU. Try a **Torus** with a little **Displacement**.

- **Surface** wraps the picture around a shape. **Camera** views it from inside or outside.
- **Speed** moves the camera along the surface from inside, or turns the shape from outside. **Path offset** moves to a fixed place along it. **Field of view** widens the view and **Roll** tilts it sideways.
- **Drag** on the picture to move the camera. From outside, sideways turns the shape and up or down changes **Orbit tilt**. **Scroll** to change **Distance**. From inside, or on the strip, a drag looks around in any direction and **scroll** changes **Field of view**. The **arrow keys** turn the camera too.
- On the strip, the bottle and the knot the view normally turns with the surface. When you look around by hand, that stops (**Free look**) while the camera keeps moving along. **Double click** to go back.
- **Facing** chooses where the inside camera looks: **Along the path**, **Center of the loop** or **Free look**. The choices depend on the shape. On the strip, the strip itself is in the way of the center for part of each lap.
- Hold **Shift** and drag up or down, or press the up and down arrows, to change **Displacement**.
- These move the sliders below, so you can also set them there, or record a drag in Studio with **Arm**.
- **Orbit tilt** and **Distance** place the outside camera. **Look sideways** and **Look up / down** turn the inside one.
- **Displacement** pushes the bright parts of the pattern out of the surface, or into it below 0. The **Möbius strip** and the **Klein bottle** have no inside, so there it starts at 0 and the pattern bulges out of both sides. **Smoothing** rounds off the bumps. Raise it if the edges look rough.
- **Bend radius** sets how wide the torus is. **Knot** picks the kind of knot and **Tube radius** its thickness.
- **Half twists** sets how often the Möbius strip turns over on its way around: 1, 3 or 5 times.
- **Lobes** and **Lobe depth** add ridges around a tube, and **Tube twist** winds them into a spiral.
- **Along path** and **Around tube** set how many times the pattern repeats in each direction.
- **Behind shape**, under **Background**, fills the space around the shape. It also colors the far end of the tunnel when you look from inside. Choose a **Solid color**, a **Gradient**, a **Radial gradient**, the **Live pattern**, which shows the same picture flat behind the shape, or one of the moving backgrounds.
- **Deep space** has drifting stars and clouds. **Water caustics** is the net of light on the floor of a pool: waves on the surface bend the light, and it is brightest where rays cross. **Wave interference** adds up **Plane waves** that cross at even angles and have the same length, so it always solves the Helmholtz equation. With 2 waves you get squares and with 3 a hexagonal pattern. With 4 or more it never repeats.
- These three move on their own and do not follow the music. **Drift speed** sets how fast. To tie them to the music, use the modulation button on their sliders.
- **Use the palette's colors** takes the background's colors from the current palette in place of your own two.
- **Reflection** sets how much the **Liquid chrome** and **Obsidian** materials mirror the background. Only the pattern reflects, not the empty space around it. It is there when one of them is on and you look from outside. It starts at 0, because it slows the picture down a little.
- The live pattern and the moving backgrounds turn with the camera, like something far behind the shape, so it looks like you fly around the shape. **Speed**, **Path offset**, **Orbit tilt** and looking around all do this. Set **Speed** to 0 to stop it. Colors and gradients stay in place.
- The background ignores it when the lens pinches, bulges, twists or turns the shape, or the camera rolls. **Lens effects move the background** makes it follow. **Mirror** always applies to both.
- **Pattern size** scales the live pattern and the moving backgrounds, and **Pattern blur** softens the live pattern. The live pattern is drawn darker than the shape so that the shape stands out. Raise **Brightness** to even them out.
- To make the shape follow the music, press the small wave beside any of these sliders. See [Modulate any slider](#modulate-any-slider).
- **Boundaries**, **Grid shape**, **Surface diffusion** and **Surface flow** change the simulation. They make the pattern spread and flow as it would on the surface itself.

### Lens, effects, trails and tracers

- **Zoom** moves closer to or farther from the picture.
- **Mirror** reflects the picture. **Kaleidoscope** repeats it in **Slices** around the center.
- **Rotate** turns the picture by a fixed angle and **Spin** keeps it turning.
- **Twist** winds up the center.
- **Pinch ↔ bulge** shrinks the center to the left and swells it to the right. **Kick pinch ↔ bulge** does it on each kick.
- **Flow warp** bends the finished picture along the flow, so it swirls when the music pushes and relaxes when it calms. It needs a flow, so it is not in Aggregation, and the Chladni plate needs **Stir the sand**. On 3D surfaces it bends the shape too, so it is gentler there.
- **Color split** pulls red and blue apart toward the corners, like an old lens.
- **Edge lines** draw glowing outlines around the pattern, with any material. **Edge fill** sets how much of the picture stays between them.
- **Color grading** has one switch, beside **Brightness**, for **Brightness**, **Contrast**, **Saturation** and **Warmth**.
- **Feedback trails** leave older frames behind the live picture. **Trail amount** has the on switch and sets how bright they are, and **Trail time** how many seconds they take to fade. **Trail turn** rotates them as they fade, and **Trail growth** makes them spread outward, or inward below 0. They show best on dark looks, because a trail only shows where it is brighter than the picture. Over a **Background** they always show.
- **Flow tracers**, in Reaction-Diffusion, draws small particles carried by the flow. Set how many there are, how long their trails last, and their brightness and color. **Follow the wave push** lets shockwaves move them too.
- **Smooth fine grids** averages the cells under each pixel when the simulation is finer than the screen.

## Presets and live play

- In **Presets**, choose **Save current settings** and click a slot. Click the slot again to recall it. Pick the mode, kinetics and view separately.
- For MIDI, use the desktop app or serve the page [locally](../README.md#running-the-application). Choose **Connect**, then **Guided setup**. Use **Learn** for extra knobs. If a knob seems stuck, turn it past the current value.
- **V** opens the VJ controls. Use **Pop out** to keep the controls on your laptop and the picture on a projector.

### Ableton Live and other DAWs

The picture can follow a DAW on the same computer over MIDI. The DAW plays the sound. This app plays a muted copy of the same song, so that the picture still reacts to the music.

**Set up**

- On Windows, install a virtual MIDI cable such as **loopMIDI** and add a port in it. On a Mac, turn on the **IAC Driver** in **Audio MIDI Setup**.
- In Live, open the MIDI settings. For that port under **Output Ports**, turn on **Sync** to send the transport and **Track** to send notes and knobs. If there is a **MIDI Clock Type**, choose **Song**. Do not turn on anything for the port under **Input Ports**.
- Here, open **MIDI controller** in **Tools**, choose **Connect**, and pick the port under **Ableton Live or another DAW**.

**Follow playback**

- Export the song from bar 1 and load that file here. It then plays, stops and jumps with the DAW, and Studio's lanes play along. If the file starts at a later bar, enter it in **File starts at bar**.
- If the picture comes late, raise **Offset**. If it comes early, lower it.
- Use one tempo and 4/4 where you can. With tempo changes, start from the beginning of the file, because MIDI does not say where earlier changes were.
- **Use tempo for Studio's grid** copies the DAW's tempo to Studio and puts bar 1 at the start of the file.

**Kicks and knobs**

- Send the kick's MIDI notes to the port on a channel of their own, such as 10, and pick that channel in **Kick notes**. They replace the kicks found in the song, and louder notes make stronger kicks. If the channel carries a whole drum kit, enter the kick's number in **Only note**.
- To keep those kicks, press **Arm** in Studio and play the song. When it stops, they are in the kick lane, ready for the kick editor.
- To automate a setting, send a MIDI control change to the port. Choose **Learn**, click the setting, then play the part that moves it. With **Arm** on, the moves are recorded into a lane.

## Studio

Plan changes along a song. Press **S** with a song loaded. Each lane moves one parameter over time, and lanes keep playing when you close Studio.

**Any parameter can follow the music.** Choose it on a lane, open the lane's **Options**, and take the shape from a part of the sound, such as the bass, loudness or brightness. To make a parameter react to kicks, add it in the **Kick editor**.

### Timeline

- Drag on the waveform to seek. Scroll to move through the lanes.
- If the beat grid is off, hold **Shift** and drag the waveform to slide the grid until a bar line sits on the first beat. If it drifts later in the song, go there, hold **Ctrl** (**Cmd** on a Mac) and drag a beat line onto its beat. This stretches or squeezes the grid and changes the **BPM**, while the first bar line stays put.
- To zoom the timeline, pinch or hold **Ctrl** (**Cmd** on a Mac) and scroll. Hold **Shift** and scroll to move along it.
- **Undo** (**Ctrl+Z**) and **Redo** (**Ctrl+Y**) cover lanes, kicks and the beat grid.
- With **Pause with song** on, the picture stops computing while the song is paused. It runs for about two seconds when you change a setting or move the playhead.
- On desktop, Studio puts controls on either side of the full preview. Drag the top edge of the timeline up to see more lanes and spread the settings across more columns. Drag it down to enlarge the preview. Settings share tabs when space is tight.
- Drag the bottom edge of a row to change its height. Double-click an edge to reset it.

### Kicks

Check the kicks first. Hover over the **i** beside **Kicks** to see the mouse and keyboard controls.

- Click to add a kick, drag to move it or change its strength, and double-click to delete it. **Delete** or **Backspace** removes the selected kicks.
- To select several kicks, click the first and **Ctrl**-click (**Cmd** on a Mac) the last, as on a lane. **Shift**-click to add or remove kicks from your selection.
- To give kicks a type, select them and press **1** to **9**, or right-click one and pick from **Set kick type**. A new kick gets the type chosen in the **Kick editor**, where **Add type** makes more. Each type can have its own effect.
- **Ctrl+C** copies the selected kicks with their spacing and types, and **Ctrl+V** pastes them at the playhead, replacing the kicks there. You can also right-click the lane to paste.
- **Snap** lines up edits with the beat grid.
- **Fill kicks** places kicks on the beat or where they are detected in the song. To go back to the detected kicks, pick **Auto detect from song** and turn on **Replace current kicks**.
- Draw sections in the **Sections** row. Double-click a section to edit its kicks. Click it and press **Delete** to remove it.

### Kick editor

Shape what a kick does. Keep the switch beside **Kicks** on. In the **Kick editor**, add a parameter and shape its curve. Right-click a parameter to remove it. Drag the title bar to move the window and its edges to resize it.

- Pick a kick type and a section on the left to choose what you edit. **Default** is for kicks outside the sections. A section uses only what you set in it, unless you turn on **Use Default for the rest**.
- Double-click a type or section to rename it, or right-click it for its color and more.
- The dots on the curve work like those on a lane: click to add or select, **Ctrl**-click to select a stretch, **Shift** to bend or slide, **Ctrl+C** and **Ctrl+V** to copy, **Delete** to remove. With nothing selected, **Ctrl+C** copies the whole curve, and you can paste it into another parameter. Hover over the **i** above the graph for the full list.
- **Intensity** scales everything the kick does, for that type and section. **Copy kick to…** copies all of the kick's settings to other types and sections, and **Clear** removes them.
- While the song plays, the title bar shows the parameter's value now and where its slider is.
- A parameter you add replaces its built-in reaction to kicks. **Mute built-in kick effects** turns off every other built-in reaction, for all kick types and sections: the flow, reaction and Aggregation pulses, shockwaves, the bass boost, the Chladni jump and knock, the lens bulge and the displaced-surface pulse. Shockwaves set to **On** in the editor still play.
- Open **Advanced: match a sound** to see a kick or an imported sample behind the curve. **Fit length** matches its length and **Trace the sound** copies its loudness as the curve.

### Lanes

Use a lane for a longer change. Choose a parameter on it and click to place points. The first click sets the value. Later ones add a point on the curve without changing its shape. Hover over the **i** on the top lane to see the controls.

- Open a lane's **Options** to match it to a feature of the music or to another lane, smooth it, or flip it upside down. Pick a section of the song to leave the rest of the lane as it is.
- Drag a point to move it, or double-click it to delete it. Hold **Shift** while dragging a point to slide it along the curve without changing the shape. Hold **Shift** and drag between two points to bend the line.
- Click a point to select it and type its value. Click it again to deselect it. Press **Tab** to hide or show the value.
- To select a stretch, click a point and **Ctrl**-click (**Cmd** on a Mac) where it should end. Drag inside the box to move it, or drag an edge or corner to stretch it. Hold **Shift** while dragging to place a copy there and leave the rest of the curve as it was.
- **Ctrl+C** copies the selected points and **Ctrl+V** pastes them from the selected point on, in any lane. You can also right-click a lane to copy or paste. **Delete** or **Backspace** removes them.
- A slider you [modulate](#modulate-any-slider) gets its own lane, which shows the value it ends up with. Points you add there move the value it swings around.
- The two numbers on a lane are the values at its bottom and top. Changing them keeps the shape.
- **Add lane** is below the last lane. Drag the four dots on a lane to reorder the lanes. You can switch a lane to another parameter later.
- A setting that several modes share, such as **Zoom** or **bass wavenumber**, is one parameter and changes all of them.
- A curve from the music keeps its full detail between its points. **To move a point without breaking the curve, hold Shift while you drag it.** Without **Shift**, the curves on both sides of the point turn into straight lines. Moving or stretching a selected stretch keeps the curve inside it. **Shift**-clicking a curve turns that curve into a straight line.
- Use **Arm** to record slider moves. If you override a lane by hand, **Back to lane** lets it take over again.

### Save your work

Edits stay in this browser for the song. **Export** saves the lanes, kicks, grid and panel settings. Keep the song with the file so you can load it again before using **Import**.

## Record a video

### Make a clip

For a short video to post, press **Clip** in the bottom bar. The picture takes the shape of the clip, so you see the same framing you will get.

- The yellow box on the waveform is the clip. Drag it to move it, or drag an end to change its length. Drag anywhere else to draw a new one. A plain click moves the playhead.
- **Find a drop** moves the clip so it starts a little before a drop. Press it again for the next drop.
- **Snap to bars** starts and ends the clip on bar lines, so it repeats in time. It uses the beat grid from Studio. Hold **Alt** while dragging to place the clip freely.
- **Loop** repeats the clip while you change settings.
- In Studio, you can also drag the ends of the clip on the song row.

**Export clip** plays that part again in the background and saves every frame. It keeps your settings, lanes and kicks, and starts simulating 15 seconds before the clip. Keep the window visible until it finishes. **Instagram** files are ready to upload. **Editing** files are close to lossless and much larger. **Quick draft** is half the size, for checking a clip first.

### Record live

Press **E** to start and again to stop. The video includes the music and picture without the controls. Check the options beside **Rec** first if you want a vertical crop or want to start partway through the song.

### Render the whole song

For a longer or larger video, choose **Render HD** in the recording options. Pick a time range and size, then **Start render**. Try a short clip first. Keep the window visible until saving finishes.

## Shortcuts

| Key | Action |
| --- | --- |
| Space | Play or pause |
| H | Hide or show controls |
| F | Toggle full screen |
| R | Restart the pattern or reseed the sand |
| Arrow keys | Turn the camera of a 3D surface, when no slider or menu is selected |
| V | Toggle VJ mode |
| S | Toggle Studio |
| Ctrl+Z, Ctrl+Y | Undo, redo in Studio |
| Ctrl+C, Ctrl+V | Copy, paste lane points or kicks in Studio |
| Delete, Backspace | Delete the selected kicks, points or section in Studio |
| Tab | Show or hide the selected point's value |
| E | Start or stop recording |
| Esc | Close the guide |

## Learn more

The [math notes](model.tex) have the full equations and how audio drives them. They use the traditional letter k for the Gray-Scott loss rate shown as L in the app. The [code overview](ARCHITECTURE.md) is for developers.
