// Bundle entry (build.py runs esbuild on this file; the result is the page's one script).
// Load order: every app module imports the one before it first (config → audio → shaders → gpu → state →
// sim → ui → boot → midiui → daw → vj → rec → trails → backdrop → fx → lens → drag → lab → studio → render), so importing the last loads them all in that order,
// even where an earlier module calls into a later one (those calls happen only after loading).
import './leaf.ts';
import './render.ts';
import './contour.ts';
import './modulation.ts';
import './guide.ts';
import './scenes.ts';
import './clip.ts';
