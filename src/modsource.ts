// What can move a slider (no DOM, no app state; the Node tests import this directly): the list of sources, the
// tempo-synced oscillators, smoothing, and the reading and checking of saved routes. src/modulation.ts connects it
// to the app.
//
// A modulated slider has a base value (the slider's own) and a list of routes. Its live value is
//   clamp(base + (max − min) · Σ amount · level),   amount ∈ [−1, 1],
// so an amount is a share of the slider's range and keeps its meaning when a slider is re-ranged (another reaction).
// A level is 0…1 for the music and for the ramps and pulses, and −1…1 for the other oscillators and the
// measurements, which move the slider both ways around its base.
import { BAND_NAMES } from './bands.ts';

export type Kind = 'level' | 'hit' | 'lfo' | 'sim';
export type Source = { name: string, group: string, kind: Kind, hint: string };
const GROUPS = ['Music', 'Oscillator', 'Simulation'];
const [MUSIC, OSC, SIM] = GROUPS;
const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
export const sources: Record<string, Source> = {
  kick: { name: 'Kick', group: MUSIC, kind: 'hit', hint: 'Jumps on each kick, then fades.' },
  onset: { name: 'Onsets', group: MUSIC, kind: 'hit', hint: 'Jumps when any new sound starts, then fades.' },
  ...Object.fromEntries(BAND_NAMES.map((n, i) => ['b' + i, { name: cap(n), group: MUSIC, kind: 'level' as Kind, hint: 'The level of this band, as its meter shows it.' }])),
  loud: { name: 'Loudness', group: MUSIC, kind: 'level', hint: 'How loud the song is right now, against its recent average.' },
  bright: { name: 'Brightness', group: MUSIC, kind: 'level', hint: 'Low for dull sounds, high for bright ones. Changes slowly.' },
  lfo: { name: 'Oscillator', group: OSC, kind: 'lfo', hint: 'Repeats by itself, with the beat or in seconds.' },
  cover: { name: 'Pattern coverage', group: SIM, kind: 'sim', hint: 'Reaction-Diffusion: how much of the picture the pattern fills.' },
  contrast: { name: 'Pattern contrast', group: SIM, kind: 'sim', hint: 'Reaction-Diffusion: how uneven the chemical is across the picture.' },
  speed: { name: 'Flow speed', group: SIM, kind: 'sim', hint: 'How fast the fluid moves on average. Needs a flow.' },
  vort: { name: 'Vorticity', group: SIM, kind: 'sim', hint: 'How hard the fluid spins on average. Needs a flow.' },
  peak: { name: 'Densest cluster', group: SIM, kind: 'sim', hint: 'Aggregation: the density of the tightest cluster.' },
  ring: { name: 'Plate frequency', group: SIM, kind: 'sim', hint: 'Chladni: how high the ringing shape is.' },
};

export const shapes: Record<string, { name: string, both: boolean }> = {
  sine: { name: 'Sine', both: true }, tri: { name: 'Triangle', both: true },
  up: { name: 'Ramp up', both: false }, down: { name: 'Ramp down', both: false }, pulse: { name: 'On / off', both: false },
  smooth: { name: 'Smooth random', both: true }, hold: { name: 'Random steps', both: true },
};
// periods: [length, unit]. Beats follow the song's grid; a bar is 4 beats.
export type Unit = 'beat' | 's';
export const periods: [number, Unit, string][] = [
  [0.25, 'beat', '1/4 beat'], [0.5, 'beat', '1/2 beat'], [1, 'beat', '1 beat'], [2, 'beat', '2 beats'], [4, 'beat', '1 bar'],
  [8, 'beat', '2 bars'], [16, 'beat', '4 bars'], [32, 'beat', '8 bars'], [64, 'beat', '16 bars'],
  [1, 's', '1 s'], [2, 's', '2 s'], [5, 's', '5 s'], [10, 's', '10 s'], [30, 's', '30 s'], [60, 's', '60 s'],
];

export type Route = { src: string, amt: number, on: boolean, ms: number, shape: string, per: number, unit: Unit };
export const MAX_ROUTES = 6, MS_MAX = 2000;
export const newRoute = (src = 'b1'): Route =>
  ({ src, amt: 0.2, on: true, ms: sources[src].kind === 'hit' ? 200 : sources[src].kind === 'sim' ? 300 : 80, shape: 'sine', per: 4, unit: 'beat' });
const num = (x, lo, hi, d) => (Number.isFinite(x) ? Math.min(hi, Math.max(lo, x)) : d);
// Saved routes, checked: anything unknown is dropped or put back to its default.
export function loadRoutes(list: any): Route[] {
  const out: Route[] = [];
  for (const r of Array.isArray(list) ? list : []) {
    if (out.length >= MAX_ROUTES || typeof r?.src !== 'string' || !Object.hasOwn(sources, r.src)) continue;
    const d = newRoute(r.src), p = periods.some(([n, u]) => n === r.per && u === r.unit);
    out.push({ src: r.src, amt: num(r.amt, -1, 1, d.amt), on: r.on !== false, ms: num(r.ms, 0, MS_MAX, d.ms),
      shape: Object.hasOwn(shapes, r.shape ?? '') ? r.shape : d.shape, per: p ? r.per : d.per, unit: p ? r.unit : d.unit });
  }
  return out;
}

// Files from before modulation had "Geometry by audio band": one destination and offset per band, scaled by the band's
// strength. The same as routes. c: the file's controls; range: a slider's length.
export function geoBandRoutes(c: Record<string, any>, range: (id: string) => number) {
  const out: Record<string, any[]> = {};
  if (c.geoAudio !== false) for (let i = 0; i < 6; i++) {
    const id = c['geoBand' + i], span = id && range(id); if (!span) continue;
    const amt = +(c['geoAmount' + i] ?? NaN) * +(c['g' + i] ?? 1) / span;
    (out[id] ||= []).push({ src: 'b' + i, amt: Number.isFinite(amt) ? amt : 0.1, ms: 0 });   // the oldest files lost the amount
  }
  return out;
}

// ---- oscillators: functions of the phase in periods, so a seek or a render lands on the same value ----
function hash(n: number, seed: number) {   // → [−1, 1)
  let h = Math.imul(n | 0, 0x9e3779b1) ^ Math.imul(seed | 0, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d); h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  return ((h ^ (h >>> 15)) >>> 0) / 2147483648 - 1;
}
export function seedOf(s: string) { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return h | 0; }
export function wave(shape: string, phase: number, seed = 0) {
  const n = Math.floor(phase), u = phase - n;
  switch (shape) {
    case 'tri': return u < 0.25 ? 4 * u : u < 0.75 ? 2 - 4 * u : 4 * u - 4;
    case 'up': return u;
    case 'down': return 1 - u;
    case 'pulse': return u < 0.5 ? 1 : 0;
    case 'hold': return hash(n, seed);
    case 'smooth': { const a = hash(n, seed), b = hash(n + 1, seed); return a + (b - a) * u * u * (3 - 2 * u); }
    default: return Math.sin(2 * Math.PI * u);
  }
}
// The phase (in periods) at song time t: beats count from the grid's first bar line.
export const phaseAt = (r: { per: number, unit: Unit }, t: number, grid: { bpm: number, t0: number }) =>
  (r.unit === 's' ? t : (t - grid.t0) * grid.bpm / 60) / r.per;

// ---- measurements of the simulation have no fixed scale: a level is how far one is above or below its average
// over the last ~20 s, in units of twice its spread. The spread is at least 4% of the average, so a steady
// quantity gives 0 instead of its noise.
export class Relative {
  declare mu: number; declare v: number; declare age: number;
  constructor() { this.reset(); }
  reset() { this.mu = NaN; this.v = 0; this.age = 0; }
  push(x: number, dt: number) {
    if (!Number.isFinite(x)) { this.reset(); return 0; }
    if (Number.isNaN(this.mu)) { this.mu = x; return 0; }
    this.age += dt;
    const k = 1 - Math.exp(-dt / Math.min(20, 1 + this.age));
    this.mu += (x - this.mu) * k; this.v += ((x - this.mu) ** 2 - this.v) * k;
    const sd = Math.max(Math.sqrt(this.v), 0.04 * Math.abs(this.mu), 1e-9);
    return Math.min(1, Math.max(-1, (x - this.mu) / (2 * sd)));
  }
}
// One route's level: hits jump up and fade with time constant ms; everything else but the oscillators is smoothed.
export function follow(kind: Kind, y: number, x: number, dt: number, ms: number) {
  const k = ms > 0 ? Math.exp(-dt * 1000 / ms) : 0;
  return kind === 'lfo' ? x : kind === 'hit' ? Math.max(x, y * k) : x + (y - x) * k;
}

// ---- where a slider keeps its value: filled by the code that binds the panel (ui.ts, lens.ts, midiui.ts) ----
// at(): the object and key the slider sets; parse: slider text → that value. offset: the value is not written; the
// code that uses it adds modulation.offset(id) itself.
export type Slot = { at?: () => [any, any], parse: (s: string) => number, offset?: boolean };
export const slots = new Map<string, Slot>();
export const slot = (id: string, at: Slot['at'], parse: Slot['parse'] = parseFloat) => { slots.set(id, { at, parse }); };
// the on switch of the effect a View slider belongs to (a few effects have several sliders)
export const switchOf = (id: string) => (id === 'lnN' ? 'lnMir' : ['lnFb', 'lnEdge', 'lnGrade'].find((s) => id.startsWith(s)) || id) + 'On';
export const offsetSlot = (id: string) => { slots.set(id, { parse: parseFloat, offset: true }); };
