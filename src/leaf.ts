// The self-contained modules (no DOM, no app state; the Node tests import them directly). The app modules
// import what they use; their exports also go on the page's global scope, for the browser console and tests.
import * as fluid from './fluid.ts';
import * as rd from './rd.ts';
import * as mfg from './mfg.ts';
import * as chladni from './chladni.ts';
import * as midi from './midi.ts';
import * as dawclock from './dawclock.ts';
import * as kick from './kick.ts';
import { MusicLab } from './music.ts';
import * as desktop from './desktop.ts';

Object.assign(globalThis, fluid, rd, mfg, chladni, midi, dawclock, kick, { MusicLab, desktop });
