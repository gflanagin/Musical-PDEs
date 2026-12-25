import mercuryStill from './scenes/liquid-mercury.webp';
import mercuryClip from './scenes/liquid-mercury.webm';
import torusStill from './scenes/glass-torus.webp';
import torusClip from './scenes/glass-torus.webm';
import knotStill from './scenes/steel-knot.webp';
import knotClip from './scenes/steel-knot.webm';
import biologyStill from './scenes/alien-biology.webp';
import biologyClip from './scenes/alien-biology.webm';
import stormStill from './scenes/spiral-storm.webp';
import stormClip from './scenes/spiral-storm.webm';
import turbulenceStill from './scenes/turbulence.webp';
import turbulenceClip from './scenes/turbulence.webm';
import horizonStill from './scenes/event-horizon.webp';
import horizonClip from './scenes/event-horizon.webm';
import cathedralStill from './scenes/cathedral.webp';
import cathedralClip from './scenes/cathedral.webm';
import type { Route } from './modsource.ts';

// The ready-made scenes (src/scenes.ts shows and applies them). `look` is a Look preset (src/shaders.ts) and `colors`
// a palette in place of its own; `set` has the other controls by id, where they differ from the page's defaults.
export type Scene = {
  name: string, note: string, mode: 'gs' | 'mfg' | 'cla', kin?: 'gs' | 'bru' | 'bar' | 'cgl', look: string, colors?: string,
  man?: [number, number],   // fixed reaction parameters; without it the music moves them
  swing?: number,
  mod?: Record<string, Partial<Route>[]>,   // modulated sliders (src/modsource.ts)
  set: Record<string, string | number | boolean>, still: string, clip: string,
};

export const list: Scene[] = [
  { name: 'Liquid Mercury', note: 'Chrome ribbons folded by the bass', mode: 'gs', kin: 'gs', look: 'Mercury',
    set: { eddyScale: 1.4, pulse: false, zoom: 0 }, still: mercuryStill, clip: mercuryClip },
  { name: 'Glass Torus', note: 'Inside a violet glass ring that swells with the bass', mode: 'gs', kin: 'gs', look: 'Violet Glass',
    set: { geoShape: 2, geoCamera: 0, geoAim: 1, geoSpeed: 14, geoFov: 125, geoTiles: 6, geoAcross: 2, geoDisplace: -0.25, geoSoft: 3,
      material: 3, stir: 2, pulse: false }, mod: { geoDisplace: [{ src: 'b0', amt: -0.11, ms: 0 }] }, still: torusStill, clip: torusClip },
  { name: 'Steel Knot', note: 'Dark steel with orange heat. Kicks send shockwaves', mode: 'gs', kin: 'gs', look: 'Industrial',
    set: { geoShape: 6, geoCamera: 1, geoSpeed: 16, geoDistance: 1, geoTilt: 25, geoTiles: 12, geoAcross: 2, geoRadius: 0.6, geoDisplace: 0.12, geoSoft: 3,
      waves: true, pulse: false }, still: knotStill, clip: knotClip },
  { name: 'Alien Biology', note: 'Iridescent cells that split and join', mode: 'gs', kin: 'bru', look: 'Acid Bath', colors: 'Alien',
    set: { stir: 1.2, flow: 0.8, stirHi: 2, flowHi: 1.4, zoom: 0.55, turing: true, lnKickOn: true, lnKick: 0.25 }, still: biologyStill, clip: biologyClip },
  { name: 'Spiral Storm', note: 'Colliding spiral waves in neon', mode: 'gs', kin: 'bar', look: 'Original', colors: 'Cyberpunk',
    set: { stir: 0.6, flow: 0.5, stirHi: 1.4, flowHi: 1, zoom: 0.5, relief: 1.8, bloom: 0.35 }, still: stormStill, clip: stormClip },
  { name: 'Turbulence', note: 'Phase waves that break up when it gets loud', mode: 'gs', kin: 'cgl', look: 'Original', colors: 'Plasma',
    set: { stir: 0.8, flow: 0.6, stirHi: 1.5, flowHi: 1.2, zoom: 0.5, relief: 1.6, bloom: 0.15 }, still: turbulenceStill, clip: turbulenceClip },
  { name: 'Event Horizon', note: 'Glowing clusters rushing down a tunnel', mode: 'mfg', look: 'Original', colors: 'Inferno',
    set: { mtau: 11, mon: 0.4, meps: 0.8, mcap: true, geoShape: 1, geoDisplace: -0.3, geoCamera: 0, geoSpeed: 40, geoFov: 100, relief: 2, bloom: 0.5 }, mod: { geoFov: [{ src: 'b1', amt: 0.17, ms: 0 }] }, still: horizonStill, clip: horizonClip },
  { name: 'Cathedral', note: 'Sand on a ringing plate, mirrored into stained glass', mode: 'cla', look: 'Original', colors: 'Aurum',
    set: { lnMirOn: true, lnMir: 4, lnN: 8, csb: 0.7, cN: 2, ckap: 1.5, cchi: 2, bloom: 0.4, lnSpinOn: true, lnSpin: 5 }, still: cathedralStill, clip: cathedralClip },
];
