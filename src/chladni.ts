// ===========================================================================
// Chladni plate mode: a square plate [0, 1]² driven by the music at a point x₀, with sand that bounces where
// the plate moves and comes to rest on its nodal lines.
//
// Plate: u_tt = −D Δ²u − γ u_t + f(t) δ(x − x₀), cosine modes φ_nm = cos(nπx) cos(mπy) (n, m ≥ 0), ω_nm ∝ n² + m².
// Modes with the same s = n² + m² are degenerate: a "shell". Driven by a stationary signal with power
// spectrum S, the time-averaged squared amplitude of lightly damped, well separated shells is
//
//   A²(x) = Σ_s W_s ( Σ_{n²+m²=s} φ_nm(x₀) φ_nm(x) )²,
//
// with W_s ∝ the drive's power near f_s (cross terms between shells average out; inside a shell they don't,
// and that is what draws the figure). f_s = fLo·s/sLo (the plate's dispersion ω ∝ |k|²), so an octave up
// shrinks the figure by √2. Each shell's shape is normalized to plate mean 1 (c_s), and the kept shells'
// weights to sum 1, so the plate mean of A² is 1.
//
// Shell weight from the audio power spectrum P (linear, per FFT bin of width hz): a Lorentzian resonance of
// half width γ (Hz) around f_s, with a pink tilt (f/1 kHz)^tilt so the bass doesn't always win:
//   w_s = Σ_b P_b (f_b/1000)^tilt γ² / ((f_b − f_s)² + γ²)
// Only the N strongest shells (smoothed, with a ranking bonus for shells already on) drive the plate: a sine
// tone drives one shell, music drives hundreds, and their sum would be a blur.
//
// Sand (src/sim.ts, GPU): dX = −χ∇A² dt + √(2κ(A² + ε)) dW (Itô); stationary density ∝ (A² + ε)^−(1+χ/κ),
// so grains pile up on the nodal lines A = 0. Grains live on the torus [0, 2)² (four mirrored plates; the
// cosine modes are even, so A² is 2-periodic and smooth across the plate edges).
// ===========================================================================

import { FFT } from './fluid.ts';

export const CLA = {
  fLo: 40, sLo: 4, sMax: 400,     // f_s = fLo·s/sLo: s = 4 at 40 Hz … s = 400 at 4 kHz
  gam: 12,                        // resonance half width (Hz)
  tilt: 1,                        // (f/1 kHz)^tilt on the power: +3 dB/oct, as the band meters
  topN: 1, maxShells: 8, maxModes: 128,
  tauRaw: 0.12, tauW: 0.15,       // s: smoothing of the raw shell weights, and of the kept shells' weights
  tauRef: 8, refFloor: 0.2,       // whitening: each shell is ranked by w_s / (its own mean over ~tauRef s + refFloor·mean)
  bonus: 1.3, hold: 0.6,          // ranking bonus for shells already on, and the shortest time a shell stays on (s):
                                  // about the sand's settling time (κ₀ below), so a figure can form before the next
  k0: 0.01, sRef: 25,             // κ at Bounce 1 for shell sRef (plate²/s per unit A²); κ_s = k0·sRef/s, so the sand
                                  // settles in the same time (~0.25 s to 85 %, ~0.5 s to 95 %) whatever the wavelength
  jumpAfter: 1.5,                 // a kick moves the drive point only once the figure has stood this long (s)
  wOff: 0.01,                     // a fading shell is dropped below this weight
  eps: 0.01,                      // noise floor in the sand's diffusivity: sets the width of the sand lines
  idleS: 25,                      // shell shown with no song playing (n² + m² = 25: (5,0), (3,4), (4,3), (0,5))
};

// all shells s = n² + m² ≤ sMax with n, m ≥ 0, except s = 0; each with its modes [n, m]
export function claShells(sMax = CLA.sMax) {
  const sh = [];
  for (let s = 1; s <= sMax; s++) {
    const modes = [];
    for (let n = 0; n * n <= s; n++) { const m = Math.round(Math.sqrt(s - n * n)); if (m * m + n * n === s) modes.push([n, m]); }
    if (modes.length) sh.push({ s, f: CLA.fLo * s / CLA.sLo, modes });
  }
  return sh;
}
// plate mean of φ_nm² (1/4, 1/2 if one index is 0)
export const claMu = (n, m) => (n ? 0.5 : 1) * (m ? 0.5 : 1);
// drive amplitudes a_j = φ_j(x₀) of a shell and its normalization c = 1 / Σ a_j² μ_j (mean of the shape = 1);
// c = 0 if x₀ sits on a node of every mode of the shell (it can't be driven from there)
export function claCoef(shell, x0, y0) {
  const a = shell.modes.map(([n, m]) => Math.cos(Math.PI * n * x0) * Math.cos(Math.PI * m * y0));
  let q = 0; shell.modes.forEach(([n, m], j) => (q += a[j] * a[j] * claMu(n, m)));
  return { a, c: q > 1e-6 ? 1 / q : 0 };
}
// raw shell weights from a power spectrum P (linear, bin b at b·hz)
// (fsc scales every shell frequency: the "pitch scale" slider; > 1 maps a note to a lower shell, a larger figure)
export function claWeights(P, hz, shells, gam = CLA.gam, tilt = CLA.tilt, out = new Float64Array(shells.length), fsc = 1) {
  const nb = P.length;
  shells.forEach((sh, i) => {
    const fs = sh.f * fsc, b0 = Math.max(1, Math.floor((fs - 4 * gam) / hz)), b1 = Math.min(nb - 1, Math.ceil((fs + 4 * gam) / hz));
    let w = 0;
    for (let b = b0; b <= b1; b++) { const f = b * hz, d = f - fs; w += P[b] * Math.pow(f / 1000, tilt) * gam * gam / (d * d + gam * gam); }
    out[i] = w;
  });
  return out;
}

// The plate's state: smoothed shell weights, the drive point, and the mode list the GPU sums.
export class ClaPlate {
  declare A2max: any;
  declare age: number;
  declare held: number;
  declare idleI: any;
  declare list: any;
  declare on: Set<any>;
  declare raw: Float64Array;
  declare ref: Float64Array;
  declare shells: any;
  declare tmp: Float64Array;
  declare w: Map<any, any>;
  declare x0: any;
  declare z: Float64Array;
  constructor(sMax = CLA.sMax) {
    this.shells = claShells(sMax);
    const L = this.shells.length;
    this.raw = new Float64Array(L); this.tmp = new Float64Array(L); this.ref = new Float64Array(L); this.z = new Float64Array(L);
    this.w = new Map();            // shell index → smoothed weight (kept or fading)
    this.on = new Set();           // shells in the top N now
    this.x0 = [0.137, 0.311];      // drive point (off the diagonal: n ↔ m asymmetric figures)
    this.idleI = this.shells.findIndex((s) => s.s === CLA.idleS);
    this.reset();
  }
  // forget the song (whitening references, smoothing): called when a song starts
  reset() { this.raw.fill(0); this.ref.fill(0); this.z.fill(0); this.age = 0; this.held = 0; this.idle(); }
  idle() { this.w = new Map([[this.idleI, 1]]); this.on = new Set([this.idleI]); }
  // P: power spectrum (null = no audio: the idle shell); topN shells drive the plate
  update(P, hz, dt, topN = CLA.topN, gam = CLA.gam, fsc = 1, gainAt = null) {
    if (!P) { this.idle(); return this.modes(); }
    claWeights(P, hz, this.shells, gam, CLA.tilt, this.tmp, fsc);
    const ar = 1 - Math.exp(-dt / CLA.tauRaw), af = 1 - Math.exp(-dt / Math.min(CLA.tauRef, 1 + (this.age += dt)));
    let gm = 0;
    for (let i = 0; i < this.raw.length; i++) { this.raw[i] += (this.tmp[i] - this.raw[i]) * ar; this.ref[i] += (this.tmp[i] - this.ref[i]) * af; gm += this.ref[i]; }
    gm /= this.raw.length;
    // whitened: how far each shell sits above its own recent level (the band meters do the same per band), so
    // the loudest-on-average frequencies (the bass) don't always win and the plate follows what changes
    for (let i = 0; i < this.raw.length; i++) this.z[i] = this.raw[i] / (this.ref[i] + CLA.refFloor * gm + 1e-30);
    // Weight after whitening so a sustained gain change survives reference adaptation.
    if (gainAt) for (let i = 0; i < this.z.length; i++) this.z[i] *= gainAt(this.shells[i].f * fsc);
    // rank: the N largest (bonus for shells already on); a shell that is on stays on for at least `hold` s
    this.held += dt;
    const score = (i) => this.z[i] * (this.on.has(i) ? CLA.bonus : 1);
    let best = [];
    for (let i = 0; i < this.raw.length; i++) {
      if (!(this.z[i] > 0)) continue;
      const sc = score(i);
      if (best.length < topN || sc > score(best[best.length - 1])) {
        best.push(i); best.sort((a, b) => score(b) - score(a)); if (best.length > topN) best.pop();
      }
    }
    if (!best.length) {
      if (gainAt && this.raw.some(v => v > 0)) { this.w.clear(); this.on.clear(); }
      return this.modes();
    }
    if (this.held < CLA.hold && this.on.size === topN && [...this.on].every(i => this.z[i] > 0)) best = [...this.on];
    else if (best.some((i) => !this.on.has(i))) this.held = 0;
    let tot = 0; for (const i of best) tot += this.z[i];
    this.on = new Set(best);
    const aw = 1 - Math.exp(-dt / CLA.tauW);
    for (const i of best) if (!this.w.has(i)) this.w.set(i, 0);
    for (const [i, w] of this.w) {
      const tgt = this.on.has(i) ? this.z[i] / tot : 0, nw = w + (tgt - w) * aw;
      if (!this.on.has(i) && nw < CLA.wOff) this.w.delete(i); else this.w.set(i, nw);
    }
    // at most maxShells: drop the weakest fading ones
    if (this.w.size > CLA.maxShells) [...this.w].sort((a, b) => a[1] - b[1]).slice(0, this.w.size - CLA.maxShells).forEach(([i]) => this.w.delete(i));
    return this.modes();
  }
  // weights normalized to sum 1 over the shells present
  // harmonic mean of the shells' s, weighted: settling time ∝ wavelength²/κ ∝ 1/(κ s), so κ, χ ∝ 1/s̄
  sBar() { let r = 0; for (const [i, w] of this.norm()) r += w / this.shells[i].s; return r > 0 ? 1 / r : CLA.sRef; }
  norm() { let t = 0; for (const w of this.w.values()) t += w; return [...this.w].map(([i, w]) => [i, t > 0 ? w / t : 0]); }
  // flat mode list for the GPU: [n, m, coef, slot] with coef = √(Ŵ_s c_s)·a_j; A2max bounds A² (for the step size)
  modes() {
    const out = [], [x0, y0] = this.x0; let slot = 0, A2max = 0;
    for (const [i, w] of this.norm().sort((a, b) => b[1] - a[1])) {
      const sh = this.shells[i], { a, c } = claCoef(sh, x0, y0);
      if (!c || out.length + sh.modes.length > CLA.maxModes) continue;
      const g = Math.sqrt(w * c); let sa = 0;
      sh.modes.forEach(([n, m], j) => { out.push([n, m, g * a[j], slot]); sa += Math.abs(g * a[j]); });
      A2max += sa * sa; slot++;
    }
    this.list = out; this.A2max = A2max;
    return out;
  }
  // A², ∂x A², ∂y A² at (x, y) from the current mode list (the GPU's field pass, for tests)
  field(x, y, list = this.list) {
    let A2 = 0, gx = 0, gy = 0, S = 0, Sx = 0, Sy = 0, cur = -1;
    const flush = () => { A2 += S * S; gx += 2 * S * Sx; gy += 2 * S * Sy; S = Sx = Sy = 0; };
    for (const [n, m, c, sl] of list) {
      if (sl !== cur) { flush(); cur = sl; }
      const cx = Math.cos(Math.PI * n * x), sx = Math.sin(Math.PI * n * x), cy = Math.cos(Math.PI * m * y), sy = Math.sin(Math.PI * m * y);
      S += c * cx * cy; Sx -= c * Math.PI * n * sx * cy; Sy -= c * Math.PI * m * cx * sy;
    }
    flush();
    return [A2, gx, gy];
  }
}

