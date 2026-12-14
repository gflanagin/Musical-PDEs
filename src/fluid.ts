// ---------------------------------------------------------------------------
// 2D incompressible Navier–Stokes, vorticity form, periodic box [0, 2π)^2
//   ω_t + u·∇ω = ν Δω − μ ω + f(x,t),   Δψ = −ω,   u = (ψ_y, −ψ_x)
// Pseudo-spectral, 2/3-rule dealiasing, AB2 on the nonlinear + forcing term,
// backward Euler on the linear (viscous + drag) term.
// Forcing: each audio band b drives a shell of wavevectors |k| ≈ k_b with
// slowly decorrelating random phases.
// ---------------------------------------------------------------------------

export class FFT {
  declare cos: Float64Array;
  declare levels: number;
  declare n: any;
  declare rev: Uint32Array;
  declare sin: Float64Array;
  constructor(n) {
    this.n = n;
    this.levels = Math.log2(n) | 0;
    if (1 << this.levels !== n) throw new Error('FFT size must be a power of 2');
    this.cos = new Float64Array(n / 2);
    this.sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      this.cos[i] = Math.cos((2 * Math.PI * i) / n);
      this.sin[i] = Math.sin((2 * Math.PI * i) / n);
    }
    this.rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < this.levels; b++) r = (r << 1) | ((i >>> b) & 1);
      this.rev[i] = r;
    }
  }
  // in-place complex FFT on (re, im) of length n; sign = -1 forward, +1 inverse (unscaled)
  transform(re, im, sign) {
    const n = this.n, rev = this.rev;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let i = 0; i < n; i += size) {
        for (let j = i, k = 0; j < i + half; j++, k += step) {
          const c = this.cos[k], s = sign * this.sin[k];
          const l = j + half;
          const tre = re[l] * c - im[l] * s;
          const tim = re[l] * s + im[l] * c;
          re[l] = re[j] - tre; im[l] = im[j] - tim;
          re[j] += tre; im[j] += tim;
        }
      }
    }
  }
}

export class FFT2D {
  declare fft: FFT;
  declare n: any;
  declare ti: Float64Array;
  declare tr: Float64Array;
  constructor(n) {
    this.n = n;
    this.fft = new FFT(n);
    this.tr = new Float64Array(n);
    this.ti = new Float64Array(n);
  }
  // row-major data, index = y*n + x
  transform(re, im, sign) {
    const n = this.n, tr = this.tr, ti = this.ti, f = this.fft;
    for (let y = 0; y < n; y++) {
      const o = y * n;
      for (let x = 0; x < n; x++) { tr[x] = re[o + x]; ti[x] = im[o + x]; }
      f.transform(tr, ti, sign);
      for (let x = 0; x < n; x++) { re[o + x] = tr[x]; im[o + x] = ti[x]; }
    }
    for (let x = 0; x < n; x++) {
      for (let y = 0; y < n; y++) { tr[y] = re[y * n + x]; ti[y] = im[y * n + x]; }
      f.transform(tr, ti, sign);
      for (let y = 0; y < n; y++) { re[y * n + x] = tr[y]; im[y * n + x] = ti[y]; }
    }
    if (sign > 0) {
      const s = 1 / (n * n);
      for (let i = 0; i < n * n; i++) { re[i] *= s; im[i] *= s; }
    }
  }
}

export class SpectralFluid {
  declare ai: Float64Array;
  declare ar: Float64Array;
  declare bands: any;
  declare bi: Float64Array;
  declare br: Float64Array;
  declare cfl: any;
  declare ci: Float64Array;
  declare cr: Float64Array;
  declare fft: FFT2D;
  declare hasPrev: boolean;
  declare k2: Float64Array;
  declare kx: Float64Array;
  declare ky: Float64Array;
  declare lastDt: any;
  declare mask: Uint8Array;
  declare mu: any;
  declare n: any;
  declare ni0: Float64Array;
  declare nr0: Float64Array;
  declare nu: any;
  declare phaseRate: any;
  declare rng: any;
  declare shells: any;
  declare u: Float32Array;
  declare uCap: any;
  declare umax: number;
  declare urms: number;
  declare v: Float32Array;
  declare w: Float32Array;
  declare wCap: any;
  declare wi: Float64Array;
  declare wr: Float64Array;
  declare wrms: number;
  declare maxSub: number;
  declare speed: number;
  constructor(opts: any = {}) {
    const n = (this.n = opts.n || 64);
    this.cfl = opts.cfl ?? 0.5;
    this.nu = opts.nu ?? 4e-3;          // viscosity
    this.mu = opts.mu ?? 0.2;          // linear drag (stops inverse-cascade pile-up)
    this.uCap = opts.uCap ?? 1.2;       // soft velocity cap (extra drag above this rms)
    this.wCap = opts.wCap ?? 5.0;       // soft vorticity (strain-rate) cap: limits how fast the flow mixes
    this.shells = opts.shells || [2, 3, 5, 7, 10, 14];
    this.phaseRate = opts.phaseRate ?? 1.2; // phase random-walk rate (rad / sqrt(time))
    this.maxSub = opts.maxSub ?? Math.max(16, 16 * n / 64);   // substep cap: finer grids need more for real time
    this.speed = 1;                     // fluid time advanced / time asked, last frame
    this.rng = opts.rng || Math.random;

    const N2 = n * n;
    this.fft = new FFT2D(n);
    this.wr = new Float64Array(N2); this.wi = new Float64Array(N2); // ω̂
    this.nr0 = new Float64Array(N2); this.ni0 = new Float64Array(N2); // previous RHS
    this.hasPrev = false;
    this.ar = new Float64Array(N2); this.ai = new Float64Array(N2);   // work: u + i v
    this.br = new Float64Array(N2); this.bi = new Float64Array(N2);   // work: ω_x + i ω_y
    this.cr = new Float64Array(N2); this.ci = new Float64Array(N2);   // work: nonlinear term
    this.kx = new Float64Array(N2); this.ky = new Float64Array(N2);
    this.k2 = new Float64Array(N2); this.mask = new Uint8Array(N2);
    const kc = n / 3;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x;
      const kx = x < n / 2 ? x : x - n, ky = y < n / 2 ? y : y - n;
      this.kx[i] = kx; this.ky[i] = ky; this.k2[i] = kx * kx + ky * ky;
      this.mask[i] = Math.abs(kx) < kc && Math.abs(ky) < kc ? 1 : 0;
    }
    // physical-space outputs (float32 for GPU upload): u, v, ω
    this.u = new Float32Array(N2); this.v = new Float32Array(N2); this.w = new Float32Array(N2);
    this.urms = 0;

    this.setShells(this.shells);
  }

  // Retune only changed bands. Keep the velocity field and unaffected phases intact.
  setShells(shells) {
    const n = this.n;
    if (this.bands && shells.every((k, i) => k === this.shells[i]) && shells.length === this.shells.length) return;
    this.shells = shells.slice();
    this.hasPrev = false;
    this.bands = shells.map((kb, b) => {
      if (this.bands?.[b]?.k === kb) return this.bands[b];
      const modes = [];
      for (let ky = 0; ky <= Math.ceil(kb + 1); ky++)
        for (let kx = -Math.ceil(kb + 1); kx <= Math.ceil(kb + 1); kx++) {
          if (ky === 0 && kx <= 0) continue;
          const k = Math.hypot(kx, ky);
          if (k < kb - 0.5 || k >= kb + 0.5) continue;
          const idx = ((ky + n) % n) * n + ((kx + n) % n);
          const cidx = ((-ky + n) % n) * n + ((-kx + n) % n);
          modes.push({ idx, cidx, k, phase: this.rng() * 2 * Math.PI });
        }
      return { k: kb, modes, norm: 1 / Math.sqrt(modes.length) };
    });
  }

  reset() {
    this.wr.fill(0); this.wi.fill(0); this.nr0.fill(0); this.ni0.fill(0);
    this.hasPrev = false; this.umax = 0; this.urms = 0;
  }

  // scramble the phases of one band (used on a bass hit: new eddy configuration)
  kickBand(b) {
    for (const m of this.bands[b].modes) m.phase = this.rng() * 2 * Math.PI;
  }

  // add a Gaussian vortex (minus its mean, since ω̂(0) = 0 on the torus) centred at (x0, y0) ∈ [0, 2π)²:
  // Δω = wpk · exp(−|x − x0|² / 2σ²) − mean, peak wpk (> 0 = counter-clockwise). Used by the MIDI jog wheels.
  // Forward FFT is unnormalised: ω̂(k) += wpk·2πσ²·n²/(4π²) · exp(−σ²|k|²/2 − i k·x0), dealiased modes only.
  addVortex(x0, y0, wpk, sigma) {
    const n = this.n, N2 = n * n, { kx, ky, k2, mask, wr, wi } = this;
    const amp = wpk * sigma * sigma * N2 / (2 * Math.PI), s2 = 0.5 * sigma * sigma;
    for (let i = 1; i < N2; i++) {
      if (!mask[i]) continue;
      const a = amp * Math.exp(-s2 * k2[i]), ph = -(kx[i] * x0 + ky[i] * y0);
      wr[i] += a * Math.cos(ph); wi[i] += a * Math.sin(ph);
    }
    this.umax = (this.umax || 0) + 0.64 * Math.abs(wpk) * sigma;   // peak swirl speed ≈ 0.64 wpk σ: keeps the next CFL estimate honest
  }

  // amps[b] in [0, ~1]; gain scales overall forcing
  step(dt, amps, gain) {
    const n = this.n, N2 = n * n;
    const { wr, wi, ar, ai, br, bi, cr, ci, kx, ky, k2, mask } = this;

    // velocity and vorticity gradient, two real fields per complex IFFT
    for (let i = 0; i < N2; i++) {
      const q = k2[i] > 0 ? 1 / k2[i] : 0;
      const pr = wr[i] * q, pi = wi[i] * q;           // ψ̂
      // û + i v̂ = ψ̂ (kx + i ky)
      ar[i] = pr * kx[i] - pi * ky[i];
      ai[i] = pr * ky[i] + pi * kx[i];
      // ω̂_x + i ω̂_y = ω̂ (i kx − ky)
      br[i] = -wi[i] * kx[i] - wr[i] * ky[i];
      bi[i] = wr[i] * kx[i] - wi[i] * ky[i];
    }
    this.fft.transform(ar, ai, +1);
    this.fft.transform(br, bi, +1);

    let e = 0, um = 0;
    for (let i = 0; i < N2; i++) {
      const u = ar[i], v = ai[i];
      cr[i] = u * br[i] + v * bi[i]; // u·∇ω
      ci[i] = 0;
      const s2 = u * u + v * v;
      e += s2; if (s2 > um) um = s2;
    }
    this.urms = Math.sqrt(e / N2);
    this.umax = Math.sqrt(um);
    this.fft.transform(cr, ci, -1);

    // RHS = −(u·∇ω)^ (dealiased) + f̂
    for (let i = 0; i < N2; i++) {
      if (mask[i]) { cr[i] = -cr[i]; ci[i] = -ci[i]; } else { cr[i] = 0; ci[i] = 0; }
    }
    const sq = Math.sqrt(dt) * this.phaseRate;
    for (let b = 0; b < this.bands.length; b++) {
      const band = this.bands[b];
      const a = (amps[b] || 0) * gain * band.norm * N2;
      for (const m of band.modes) {
        m.phase += sq * gauss(this.rng);
        if (a === 0) continue;
        const fr = a * Math.cos(m.phase), fi = a * Math.sin(m.phase);
        cr[m.idx] += fr; ci[m.idx] += fi;
        cr[m.cidx] += fr; ci[m.cidx] -= fi;
      }
    }

    // soft caps: extra drag when the flow gets too energetic or mixes too fast
    let z = 0; for (let i = 0; i < N2; i++) z += wr[i] * wr[i] + wi[i] * wi[i];
    this.wrms = Math.sqrt(z) / N2;
    const mu = this.mu * (1 + 6 * Math.max(0, this.urms / this.uCap - 1) + 8 * Math.max(0, this.wrms / this.wCap - 1));
    const { nr0, ni0 } = this;
    const c1 = this.hasPrev ? 1.5 : 1, c0 = this.hasPrev ? -0.5 : 0;
    for (let i = 0; i < N2; i++) {
      const L = 1 + dt * (this.nu * k2[i] + mu);
      const rr = cr[i], ri = ci[i];
      wr[i] = (wr[i] + dt * (c1 * rr + c0 * nr0[i])) / L;
      wi[i] = (wi[i] + dt * (c1 * ri + c0 * ni0[i])) / L;
      nr0[i] = rr; ni0[i] = ri;
    }
    wr[0] = 0; wi[0] = 0;
    this.hasPrev = true;
    if (!(this.urms < 25)) this.reset();
  }

  // advance by time T, substepping so the spectral CFL number umax*kmax*dt stays below this.cfl.
  // If that would need more than maxSub substeps (16 at 64²; very slow frame + very strong flow), the fluid
  // advances less than T this frame (runs slow, recorded in this.speed) instead of going unstable.
  advance(T, amps, gain) {
    const kmax = Math.SQRT2 * Math.floor(this.n / 3);
    const safe = (u) => this.cfl / (Math.max(u, 1e-3) * kmax);       // largest stable dt for speed u
    let nsub = Math.ceil(T / safe(1.3 * (this.umax || 0)));          // 1.3: headroom for growth within the frame
    nsub = Math.max(1, Math.min(this.maxSub, nsub));
    let dt = T / nsub;
    if (nsub === this.maxSub) dt = Math.min(dt, safe(1.3 * (this.umax || 0)));
    if (this.lastDt && Math.abs(dt - this.lastDt) > 1e-3 * dt) this.hasPrev = false; // AB2 restart
    this.lastDt = dt;
    let done = 0;
    for (let i = 0; i < nsub; i++) {
      this.step(dt, amps, gain); done += dt;
      if (this.umax * kmax * dt > 1.5 * this.cfl) break;              // flow outran the step: stop for this frame
    }
    this.speed = T > 0 ? Math.min(1, done / T) : 1;
    if (!(this.urms < 25)) this.reset();                               // catches NaN/inf and runaway growth
    return nsub;
  }

  // fill this.u, this.v, this.w (physical space) from current ω̂
  synthesize() {
    const n = this.n, N2 = n * n;
    const { wr, wi, ar, ai, br, bi, kx, ky, k2 } = this;
    for (let i = 0; i < N2; i++) {
      const q = k2[i] > 0 ? 1 / k2[i] : 0;
      const pr = wr[i] * q, pi = wi[i] * q;
      ar[i] = pr * kx[i] - pi * ky[i];
      ai[i] = pr * ky[i] + pi * kx[i];
      br[i] = wr[i]; bi[i] = wi[i];
    }
    this.fft.transform(ar, ai, +1);
    this.fft.transform(br, bi, +1);
    let e = 0, z = 0;
    for (let i = 0; i < N2; i++) {
      this.u[i] = ar[i]; this.v[i] = ai[i]; this.w[i] = br[i];
      e += ar[i] * ar[i] + ai[i] * ai[i]; z += br[i] * br[i];
    }
    this.urms = Math.sqrt(e / N2);
    this.wrms = Math.sqrt(z / N2);
  }
}

export function gauss(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

