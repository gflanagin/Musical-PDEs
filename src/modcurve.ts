// The course of a modulated slider over the whole song, for its Studio lane (no DOM, no app state; the Node tests
// import this directly). songLevels() works out what each music source will be, from the features and kicks Studio
// has analysed; oscillators are functions of time; simulation sources are known only where the song has played
// (src/modulation.ts records them). modCurve() smooths and adds them up, as the frame does.
import { FR } from './bands.ts';
import { follow, phaseAt, sources, wave } from './modsource.ts';
import type { Route } from './modsource.ts';

export type Levels = Record<string, Float32Array | null | undefined>;   // FR values a second, before the route's smoothing; NaN: not known
const NB = 6, clamp = (x, a, b) => Math.min(b, Math.max(a, x)), step = (tau: number) => 1 - Math.exp(-1 / (FR * tau));

// feat.update (src/audio.ts) over the analysed features, played from the start. Live values differ a little after a
// seek, because the running averages then start elsewhere. score: feat.score.
export function songLevels(f: Record<string, Float32Array>, score): Levels {
  const n = f.loud.length, out: Record<string, Float32Array> = {}, stat = () => ({ mu: null, v: 36 });
  for (const k of ['b0', 'b1', 'b2', 'b3', 'b4', 'b5', 'loud', 'bright', 'onset']) out[k] = new Float32Array(n);
  const bs = Array.from({ length: NB }, stat), ls = stat(), brs = stat(), env = new Float64Array(NB), dt = 1 / FR;
  const up = step(0.02), down = step(0.25), lUp = step(0.03), lDown = step(0.3), k1 = step(1), k2 = step(2);
  let loud = 0, med = 0.3, bright = 0, mean = 1e-3, last = -1;
  for (let i = 0; i < n; i++) {
    let top = -200; for (const b of bs) if (b.mu !== null) top = Math.max(top, b.mu);
    for (let b = 0; b < NB; b++) {
      const x = score(bs[b], f['b' + b][i], dt, 20, 3, 0.4, 3.5), y = bs[b].mu === null ? 0 : x * clamp(1 - (top - bs[b].mu - 18) / 24, 0, 1);
      out['b' + b][i] = env[b] += (y - env[b]) * (y > env[b] ? up : down);
    }
    const x = score(ls, f.loud[i], dt, 30, 2, 0.5, 2.5);
    out.loud[i] = loud += (x - loud) * (x > loud ? lUp : lDown);
    med += (f.bright[i] - med) * k1;
    out.bright[i] = bright += (score(brs, med, dt, 20, 0.03, 0.5, 2) - bright) * k2;
    mean += (f.flux[i] - mean) * k1;
    const r = f.flux[i] / (mean + 1e-6);
    if (r > 1.6 && i / FR - last > 0.12 && loud > 0.12) { out.onset[i] = Math.min(1, 0.4 + 0.2 * Math.min(3, r - 1)); last = i / FR; }
  }
  return out;
}
export function kickLevel(times: number[], n: number) {
  const a = new Float32Array(n);
  for (const t of times) { const i = Math.round(t * FR); if (i >= 0 && i < n) a[i] = 1; }
  return a;
}

export const CR = 100;   // samples a second: a quarter-beat oscillator still has a dozen per cycle
export type Curve = { sum: Float32Array, known: Uint8Array | null };   // sum: Σ amount · level; known: 0 where a source is missing (null: none is)
export function modCurve(routes: Route[], seed: number, levels: Levels, grid: { bpm: number, t0: number }, duration: number): Curve {
  const n = Math.floor(duration * CR) + 1, sum = new Float32Array(n), two = CR / FR; let known: Uint8Array = null;
  routes.forEach((r, j) => {
    if (!r.on || !r.amt) return;
    const { kind } = sources[r.src], raw = levels[r.src];
    let y = 0;
    for (let i = 0; i < n; i++) {
      const x = kind === 'lfo' ? wave(r.shape, phaseAt(r, i / CR, grid), seed + j) : !raw ? NaN : kind === 'hit' && i % two ? 0 : raw[Math.min(raw.length - 1, Math.floor(i / two))];
      if (Number.isNaN(x)) { y = 0; (known ||= new Uint8Array(n).fill(1))[i] = 0; continue; }
      y = follow(kind, y, x, 1 / CR, r.ms); sum[i] += r.amt * y;
    }
  });
  return { sum, known };
}
// Lowest and highest value, and whether all of it is known, in each of w pixels showing the time t0–t1
export function columns({ sum, known }: Curve, t0: number, t1: number, w: number) {
  const lo = new Float32Array(w), hi = new Float32Array(w), ok = new Uint8Array(w).fill(1), n = sum.length - 1, at = (x: number) => clamp(x, 0, n);
  for (let x = 0; x < w; x++) {
    const a = at((t0 + x / w * (t1 - t0)) * CR), b = at((t0 + (x + 1) / w * (t1 - t0)) * CR), i = Math.floor(a), f = a - i;
    let p = sum[i] + (sum[Math.min(n, i + 1)] - sum[i]) * f, q = p;
    for (let k = i + 1; k <= b; k++) { if (sum[k] < p) p = sum[k]; if (sum[k] > q) q = sum[k]; }
    lo[x] = p; hi[x] = q;
    if (known) for (let k = i; k <= b; k++) if (!known[k]) { ok[x] = 0; break; }
  }
  return { lo, hi, ok };
}
