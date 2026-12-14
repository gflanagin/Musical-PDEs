// ---------------------------------------------------------------------------
// MFG mode: myopic mean-field crowd (aggregation–diffusion with an audio-shaped kernel)
//   ∂t m = −∇·(m u),  u = −∇(M * W),  W = ν log m + λ m + K(t) * m      on [0,2π)², m̄ = 1
//   K̂(k,t) = −max_b D_b(t) exp(−(|k| − k_b)² / (2 s_b²)),   M̂(k) = (5 / clip(|k|, 2, 20))²
//   (max, not sum: overlapping wells of loud neighbours must not stack past threshold — with a sum,
//   six loud bands made one deep broadband well and the crowd collapsed to points, max m ≈ 300)
//   D_b = T · min(a_b/a_on, 1) + ε_max T · max(0, a_b − a_on)/(1 − a_on),   T = ν + λ
//   (0 for a silent band, threshold at a_on, (1 + ε_max) T at a full envelope)
// Linear theory: σ(k) = −|k|² M̂(k)(T + K̂(k)), so band b clusters iff D_b > T, spacing 2π/k_b,
// and every band forms at the same rate for the same envelope (that is what M̂ is for).
// One step (IMEX):
//   r = m + dt ∇·(m ∇V)                      upwind finite-volume flux (face CFL clamped to 0.5:
//                                            a safety net for stale u_max estimates; dt uses 0.3)
//   m̂' = (r̂ − dt A M̂ Λ m̂) / (1 − dt (ν + A) M̂ Λ),  A = λ max m,  Λ = 5-point Laplacian symbol
//   V̂' = M̂ (λ + K̂) m̂'                       (ν log m enters as the linearized ν M̂ Λ above)
// The GPU does it with 2 complex FFTs: r → r̂, and one inverse of Z = m̂' + i V̂' that returns
// m' (real part) and V' (imaginary part) together, since both spectra are Hermitian.
// Options (MFG.opt, all neutral by default):
//   stretch s, angle θ  anisotropic distance: |x|_G stretches the θ direction by s, so K(x) = K₀(|A x|)
//                       and K̂ is evaluated at A⁻ᵀk, i.e. k_∥ → k_∥/s (exact for a constant metric on T²)
//   lam2                peak cap: W += λ₂ ((m − 1)₊)², zero at linear order about m̄ = 1. It rides in the
//                       imaginary part of the drift FFT (r + i q), so it costs no extra passes.
//   topK                band competition: only the topK loudest bands may go above threshold
// Kick shockwaves (src/sim.ts) add a push velocity u_w = κ∇φ to the drift flux: ∂t m = −∇·(m (u + u_w)).
// ---------------------------------------------------------------------------

import { FFT, FFT2D } from './fluid.ts';

export const MFG = {
  N: 256, nu: 0.01, lam: 0.1,
  shells: [2, 3, 5, 7, 10, 14],
  srel: [0.35, 0.35, 0.15, 0.15, 0.15, 0.15],   // well width / k_b (wide low wells: round bass blobs)
  aOn: 0.5,                                      // envelope at which a band's well reaches threshold
                                                 // (band envelopes have a median ≈ 0.6–0.7 in practice)
  mob: [5, 2, 20],                               // M̂ = (ref / clip(|k|, lo, hi))²
  cfl: 0.3, clampC: 0.5, growthCap: 0.2, maxSub: 16, pushC: 0.2,
  opt: { stretch: 1, angle: 0, lam2: 0, topK: 6 },   // angle in radians
  get T() { return this.nu + this.lam; },
};

export function mfgDepths(a, epsMax, out = new Array(6), aOn = MFG.aOn, topK = 6) {
  const T = MFG.T;
  for (let b = 0; b < 6; b++) { const x = Math.min(1, Math.max(0, a[b])); out[b] = T * Math.min(x / aOn, 1) + epsMax * T * Math.max(0, x - aOn) / (1 - aOn); }
  if (topK < 6) {   // competition: bands outside the topK loudest stay just below threshold (present, no clusters)
    const order = [0, 1, 2, 3, 4, 5].sort((i, j) => a[j] - a[i]);
    for (let r = topK; r < 6; r++) out[order[r]] = Math.min(out[order[r]], 0.9 * T);
  }
  return out;
}
// |A⁻ᵀk| for the anisotropic metric (distances along θ count s× longer)
export function mfgKeff(kx, ky, o = MFG.opt) {
  const c = Math.cos(o.angle), s = Math.sin(o.angle), kp = kx * c + ky * s, kq = -kx * s + ky * c;
  return Math.hypot(kp / o.stretch, kq);
}
export const mfgPress = (m, o = MFG.opt) => { const e = Math.max(m - 1, 0); return o.lam2 * e * e; };
// stabilization constant: bound on the explicit nonlinear diffusion m·W'(m) = λ m + 2λ₂ m (m − 1)₊
export const mfgStab = (mmax, o = MFG.opt) => MFG.lam * mmax + 2 * o.lam2 * mmax * Math.max(mmax - 1, 0);
export function mfgMob(kk) { const c = Math.min(MFG.mob[2], Math.max(MFG.mob[1], kk)); return (MFG.mob[0] / c) ** 2; }
export function mfgKhat(kk, D) {
  let s = 0;
  for (let b = 0; b < 6; b++) if (D[b]) { const w = MFG.srel[b] * MFG.shells[b], d = (kk - MFG.shells[b]) / w; s = Math.min(s, -D[b] * Math.exp(-0.5 * d * d)); }
  return s;
}
export function mfgLap(kx, ky, n) { const dx = 2 * Math.PI / n, sx = Math.sin(kx * dx / 2), sy = Math.sin(ky * dx / 2); return -4 / (dx * dx) * (sx * sx + sy * sy); }
// fastest linear rate of the K-drift, k_b² M̂(k_b) D_b: the explicit part's accuracy cap is growthCap/σ_K
export function mfgSigK(D) { let s = 1e-9; for (let b = 0; b < 6; b++) s = Math.max(s, MFG.shells[b] ** 2 * mfgMob(MFG.shells[b]) * D[b]); return s; }
export const mfgK = (i, n) => (i < n / 2 ? i : i - n);

// ---- CPU reference (tests; same scheme as the GPU, float64) ----------------
export class MFGRef {
  declare A: any;
  declare D: any;
  declare Fx: Float64Array;
  declare Fy: Float64Array;
  declare V: Float64Array;
  declare dx: any;
  declare fft: any;
  declare im: Float64Array;
  declare kk: Float64Array;
  declare kx: Float64Array;
  declare ky: Float64Array;
  declare lap: Float64Array;
  declare m: Float64Array;
  declare mi: Float64Array;
  declare mr: Float64Array;
  declare n: any;
  declare re: Float64Array;
  declare t: number;
  declare zi: Float64Array;
  declare zr: Float64Array;
  constructor(n = 128, FFT2Dc = typeof FFT2D !== 'undefined' ? FFT2D : null) {
    this.n = n; this.dx = 2 * Math.PI / n; this.fft = new FFT2Dc(n);
    const N2 = n * n;
    this.m = new Float64Array(N2); this.V = new Float64Array(N2);
    this.mr = new Float64Array(N2); this.mi = new Float64Array(N2);   // m̂ (unscaled forward FFT)
    this.re = new Float64Array(N2); this.im = new Float64Array(N2);
    this.Fx = new Float64Array(N2); this.Fy = new Float64Array(N2);
    this.lap = new Float64Array(N2); this.kk = new Float64Array(N2); this.kx = new Float64Array(N2); this.ky = new Float64Array(N2);
    this.zr = new Float64Array(N2); this.zi = new Float64Array(N2);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const kx = mfgK(x, n), ky = mfgK(y, n), i = y * n + x;
      this.lap[i] = mfgLap(kx, ky, n); this.kk[i] = Math.hypot(kx, ky); this.kx[i] = kx; this.ky[i] = ky;
    }
    this.t = 0; this.D = [0, 0, 0, 0, 0, 0]; this.A = MFG.lam;
  }
  setField(m) { this.m.set(m); this.re.set(m); this.im.fill(0); this.fft.transform(this.re, this.im, -1); this.solve(0); }
  // (re, im) holds FFT(r + i q): split into r̂, q̂ via the Hermitian symmetry; then m̂', and m, V from
  // one inverse FFT of m̂' + i V̂'
  solve(dt) {
    const n = this.n, N2 = n * n, { re, im, mr, mi, lap, kk, kx, ky, zr, zi } = this, A = this.A;
    zr.set(re); zi.set(im);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x, j = ((n - y) % n) * n + (n - x) % n;
      const rr = 0.5 * (zr[i] + zr[j]), ri = 0.5 * (zi[i] - zi[j]);      // r̂
      const qr = 0.5 * (zi[i] + zi[j]), qi = -0.5 * (zr[i] - zr[j]);     // q̂
      const M = mfgMob(kk[i]), L = lap[i];
      const den = 1 - dt * (MFG.nu + A) * M * L, c = dt * A * M * L;
      let a = (rr - c * mr[i]) / den, b = (ri - c * mi[i]) / den;
      if (i === 0) { a = N2; b = 0; }                              // mass is exactly 1
      mr[i] = a; mi[i] = b;
      const g = MFG.lam + mfgKhat(mfgKeff(kx[i], ky[i]), this.D);
      const vr = M * (g * a + qr), vi = M * (g * b + qi);          // V̂ = M̂ ((λ + K̂) m̂ + q̂)
      re[i] = a - vi; im[i] = b + vr;                              // Z = m̂ + i V̂
    }
    this.fft.transform(re, im, +1);                                // scaled inverse
    this.m.set(re); this.V.set(im);
  }
  step(dt) {
    const n = this.n, dx = this.dx, { m, V, Fx, Fy, re, im } = this, cmax = MFG.clampC * dx / dt;
    let mmax = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x, ix = y * n + (x + 1) % n, iy = ((y + 1) % n) * n + x;
      let u = -(V[ix] - V[i]) / dx; u = Math.max(-cmax, Math.min(cmax, u)); Fx[i] = Math.max(0, u > 0 ? m[i] : m[ix]) * u;
      let v = -(V[iy] - V[i]) / dx; v = Math.max(-cmax, Math.min(cmax, v)); Fy[i] = Math.max(0, v > 0 ? m[i] : m[iy]) * v;
      mmax = Math.max(mmax, m[i]);
    }
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x, jx = y * n + (x + n - 1) % n, jy = ((y + n - 1) % n) * n + x;
      re[i] = m[i] - dt * (Fx[i] - Fx[jx] + Fy[i] - Fy[jy]) / dx; im[i] = mfgPress(m[i]);
    }
    this.A = mfgStab(mmax);
    this.fft.transform(re, im, -1);
    this.solve(dt);
    this.t += dt;
  }
  umax() {
    const n = this.n, V = this.V; let u = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x; u = Math.max(u, Math.abs(V[y * n + (x + 1) % n] - V[i]), Math.abs(V[((y + 1) % n) * n + x] - V[i]));
    }
    return u / this.dx;
  }
  // dt from the same rule the GPU uses (CFL on the drift, accuracy cap on the K growth)
  autoDt() { return Math.min(MFG.cfl * this.dx / Math.max(1e-9, this.umax()), MFG.growthCap / mfgSigK(this.D)); }
}

// ---- GPU -------------------------------------------------------------------
// h = { prog, tex, HEAD } from src/gpu.ts. Textures (RGBA32F, N²): A, B work buffers; X[0..1] spectra
// (rg = m̂, ba = Z). After a step B.ba = (m, V) in real space: the draw and the next drift read it.
// Both GPU backends share the CFL and growth limits, seeding and adaptive tone scale.
export function mfgController(upload, measure, step) {
  const N = MFG.N, NR = N / 8, tmp = new Float32Array(NR * NR);
  const st = { D: [0, 0, 0, 0, 0, 0], A: MFG.lam * 1.3, umax: 0, mmax: 1, mmin: 1, mean: 1, mref: 6,
    dt: 0, n: 0, slow: 0, steps: 0, t: 0, recoveries: 0, frame: 0 };

  const push = { tex: null, k: 0, cap: 0, u: 0 };
  function setPush(tex, k, cap, u) { const on = !!tex && k > 0 && Number.isFinite(k); push.tex = on ? tex : null; push.k = on ? k : 0; push.cap = on ? cap : 0; push.u = on ? u : 0; }
  function reseed(amp = 1e-3, rng = Math.random) {
    const m = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) m[i] = 1 + amp * (rng() * 2 - 1) * 1.732;
    upload(m);
    st.mmax = st.mmin = st.mean = 1; st.umax = 0; st.A = mfgStab(1.3);   // stats of the new field, not the old one
  }
  function updateStats(rbuf, dtReal) {
    let mx = -Infinity, du = 0, sum = 0, mn = Infinity;
    for (let i = 0; i < NR * NR; i++) {
      mx = Math.max(mx, rbuf[4 * i]); du = Math.max(du, rbuf[4 * i + 1]); sum += rbuf[4 * i + 2]; mn = Math.min(mn, rbuf[4 * i + 3]);
      tmp[i] = rbuf[4 * i];
    }
    if (![mx, du, sum, mn].every(Number.isFinite) || mx > 1e4) { st.recoveries++; reseed(); return; }
    st.mmax = mx; st.mmin = mn; st.mean = sum / (NR * NR); st.umax = du / (2 * Math.PI / N);
    st.A = mfgStab(mx * 1.3);
    tmp.sort(); const p97 = tmp[Math.floor(0.97 * (NR * NR - 1))];
    const target = Math.max(4, 1.15 * p97);
    const g = 1 - Math.exp(-dtReal / 1.0);                 // 1 s log-EMA (as ema() in src/config.ts)
    st.mref = Math.exp(Math.log(st.mref) + (Math.log(target) - Math.log(st.mref)) * g);
  }
  // advance by T sim units (τ·frame dt); substeps from the CFL / growth caps, at most maxSub
  function advance(T, D, dtReal) {
    for (let b = 0; b < 6; b++) st.D[b] = D[b];
    if (++st.frame % 4 === 0) measure(4 * dtReal);
    if (!(T > 0)) return;
    const cap = Math.min(MFG.cfl * (2 * Math.PI / N) / Math.max(1e-6, 1.3 * st.umax), MFG.growthCap / mfgSigK(st.D));
    let n = Math.ceil(T / cap - 1e-9);
    st.slow = n > MFG.maxSub ? T / (MFG.maxSub * cap) : 1;
    n = Math.min(n, MFG.maxSub);
    // kick-shockwave push: extra substeps so a full crest moves ≤ pushC cells per substep, but only up to
    // maxSub; the push never slows the dynamics (past that, crests saturate at pushC per substep)
    if (push.u > 0) n = Math.max(n, Math.min(MFG.maxSub, Math.ceil(T * push.u / (MFG.pushC * 2 * Math.PI / N) - 1e-9)));
    const dt = Math.min(T / n, cap);
    for (let i = 0; i < n; i++) step(dt);
    st.dt = dt; st.n = n;
  }
  return { st, push, reseed, advance, setPush, updateStats };
}

export function createMFGGPU(gl, h) {
  const N = MFG.N, NR = N / 8;
  const SYM = `
  uniform float uD[6], uKb[6], uS[6]; uniform float uNu, uLam, uDt, uA; uniform vec3 uMob, uAn;   // uAn = (cos θ, sin θ, 1/s)
  float lapSym(vec2 k){ float dx = 6.283185307/float(NS().x); vec2 s = sin(k*dx*0.5); return -4.0/(dx*dx)*(s.x*s.x + s.y*s.y); }
  float mob(float kk){ float c = clamp(kk, uMob.y, uMob.z); return (uMob.x/c)*(uMob.x/c); }
  float khat(float kk){ float s = 0.0; for (int b = 0; b < 6; b++) { float d = (kk - uKb[b])/uS[b]; s = min(s, -uD[b]*exp(-0.5*d*d)); } return s; }
  vec2 kvec(ivec2 q){ int n = NS().x; return vec2(q.x < n/2 ? q.x : q.x - n, q.y < n/2 ? q.y : q.y - n); }
  float keff(vec2 k){ float kp = dot(k, uAn.xy), kq = dot(k, vec2(-uAn.y, uAn.x)); return length(vec2(kp*uAn.z, kq)); }
  `;
  // radix-2 Stockham pass along one axis (span uP = 1, 2, 4, …), on two complex fields (rg, ba)
  const FS_FFT = h.HEAD + `
  uniform int uP, uAxis; uniform float uSign;
  vec2 cm(vec2 a, vec2 b){ return vec2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
  void main(){
    ivec2 q = ivec2(gl_FragCoord.xy); int n = NS().x;
    int j = uAxis == 0 ? q.x : q.y, r = j % (2*uP), k = r % uP, i = (j/(2*uP))*uP + k;
    ivec2 ia = q, ib = q;
    if (uAxis == 0) { ia.x = i; ib.x = i + n/2; } else { ia.y = i; ib.y = i + n/2; }
    vec4 a = texelFetch(uState, ia, 0), b = texelFetch(uState, ib, 0);
    float th = uSign*3.141592653589793*float(k)/float(uP); vec2 w = vec2(cos(th), sin(th));
    vec4 wb = vec4(cm(w, b.xy), cm(w, b.zw));
    o = r < uP ? a + wb : a - wb;
  }`;
  // r = m + dt ∇·(m∇V) − dt ∇·(m u_w), upwind flux; reads (m, V) from .ba.
  // u_w = kick-shockwave push (src/sim.ts): face velocity uWk·Δφ along +∇φ, each face capped at uWcap and at a
  // push CFL of MFG.pushC = 0.2 (four faces can never take more than 0.8 of a cell: strong crests saturate
  // instead of emptying cells). It rides in the same flux, so mass stays exact.
  const FS_DRIFT = h.HEAD + `
  uniform sampler2D uWave; uniform float uDt, uDx, uClamp, uLam2, uWk, uWcap, uPushC;
  float ph(ivec2 q){ ivec2 n = NS(), m = textureSize(uWave, 0); q = (q%n + n)%n; return texelFetch(uWave, q*m/n, 0).x; }
  float flux(vec2 a, vec2 b, float pa, float pb, float cmax){
    float wc = min(uWcap, uPushC*uDx/uDt), uw = uWk == 0.0 ? 0.0 : clamp(uWk*(pb - pa), -wc, wc); if (isnan(uw) || isinf(uw)) uw = 0.0;
    float u = clamp(-(b.y - a.y)/uDx + uw, -cmax, cmax); return max(u > 0.0 ? a.x : b.x, 0.0)*u; }
  void main(){
    ivec2 p = ivec2(gl_FragCoord.xy); float cmax = uClamp*uDx/uDt;
    vec2 c = F(p).zw, e = F(p+ivec2(1,0)).zw, w = F(p-ivec2(1,0)).zw, nn = F(p+ivec2(0,1)).zw, s = F(p-ivec2(0,1)).zw;
    float pc = 0.0, pe = 0.0, pw = 0.0, pn = 0.0, ps = 0.0;
    if (uWk != 0.0) { pc = ph(p); pe = ph(p+ivec2(1,0)); pw = ph(p-ivec2(1,0)); pn = ph(p+ivec2(0,1)); ps = ph(p-ivec2(0,1)); }
    float div = flux(c, e, pc, pe, cmax) - flux(w, c, pw, pc, cmax) + flux(c, nn, pc, pn, cmax) - flux(s, c, ps, pc, cmax);
    float ex = max(c.x - 1.0, 0.0);
    o = vec4(c.x - uDt*div/uDx, uLam2*ex*ex, 0.0, 0.0);   // (r, q): q = peak-cap pressure, FFT'd with r
  }`;
  // per-mode implicit solve; uState = FFT(r + i q) (rg), uSpec = previous m̂ (rg).
  // r̂ = (Z(k) + conj Z(−k))/2, q̂ = (Z(k) − conj Z(−k))/(2i)
  const FS_SOLVE = h.HEAD + SYM + `
  uniform sampler2D uSpec; uniform float uInvN2;
  void main(){
    ivec2 q = ivec2(gl_FragCoord.xy), n = NS(); vec2 k = kvec(q); float kk = length(k);
    vec2 z = F(q).xy, zm = F((n - q) % n).xy;
    vec2 rh = 0.5*vec2(z.x + zm.x, z.y - zm.y), qh = 0.5*vec2(z.y + zm.y, -(z.x - zm.x));
    float M = mob(kk), L = lapSym(k), den = 1.0 - uDt*(uNu + uA)*M*L, c = uDt*uA*M*L;
    vec2 mh = (rh - c*texelFetch(uSpec, q, 0).xy)/den;
    if (q.x == 0 && q.y == 0) mh = vec2(float(n.x*n.y), 0.0);
    vec2 vh = M*((uLam + khat(keff(k)))*mh + qh);
    o = vec4(mh, vec2(mh.x - vh.y, mh.y + vh.x)*uInvN2);
  }`;
  // 8×8 block stats of (m, V): max m, max face |ΔV|, mean m, min m
  const FS_RED = h.HEAD + `
  void main(){ ivec2 p = ivec2(gl_FragCoord.xy)*8; vec4 s = vec4(-1e30, 0.0, 0.0, 1e30);
    for (int j = 0; j < 8; j++) for (int i = 0; i < 8; i++) {
      vec2 c = F(p+ivec2(i,j)).zw; float vx = F(p+ivec2(i+1,j)).w, vy = F(p+ivec2(i,j+1)).w;
      s.x = max(s.x, c.x); s.y = max(s.y, max(abs(vx - c.y), abs(vy - c.y))); s.z += c.x; s.w = min(s.w, c.x); }
    s.z /= 64.0; o = s; }`;
  const FS_DRAW = h.HEAD + `
  uniform sampler2D uWave; uniform vec2 uRes; uniform float uZoom, uHue, uFlash, uMref, uWaveVis, uE0; uniform int uView;
  float mAt(vec2 pc){ vec2 q = pc - 0.5, fl = floor(q), f = q - fl; ivec2 i = ivec2(fl);
    return mix(mix(F(i).z, F(i+ivec2(1,0)).z, f.x), mix(F(i+ivec2(0,1)).z, F(i+ivec2(1,1)).z, f.x), f.y); }
  float vAt(vec2 pc){ return F(ivec2(pc)).w; }
  float tone(float m){ return log(1.0 + max(m, 0.0))/log(1.0 + uMref); }
  vec3 pal(float t){ return 0.5 + 0.5*cos(6.28318*(vec3(1.0)*t + vec3(0.0,0.12,0.25) + uHue)); }
  ${h.CMAP || 'vec3 cmap(float t){ return pal(0.15 + 0.7*t); }'}
  float heightAt(vec2 p){ return tone(mAt(p)); }
  ${h.surface || `vec3 shadeSurface(vec2 pc,float c,float color,float gain){
    float gx = tone(mAt(pc+vec2(1,0))) - tone(mAt(pc-vec2(1,0))), gy = tone(mAt(pc+vec2(0,1))) - tone(mAt(pc-vec2(0,1)));
    vec3 N = normalize(vec3(-gx*6.0, -gy*6.0, 1.0)), L = normalize(vec3(-0.45,0.55,0.75));
    float dif = max(dot(N,L), 0.0), spec = pow(max(dot(reflect(-L,N), vec3(0,0,1)), 0.0), 28.0);
    vec3 crowd = cmap(clamp(c, 0.0, 1.0))*(0.35 + 0.85*dif) + 0.35*spec*clamp(c, 0.0, 1.0);
    return crowd;
  }`}
  void main(){
    vec2 n = vec2(NS());
    vec2 uv = (gl_FragCoord.xy - 0.5*uRes)/min(uRes.x, uRes.y)/uZoom + 0.5;
    vec2 pc = fract(uv)*n;
    float c = tone(mAt(pc));
    vec3 crowd = shadeSurface(pc,c,clamp(c,0.0,1.0),6.0);
    vec3 bg = vec3(0.025,0.03,0.05);
    if (uView == 1) bg += 0.10*vec3(0.25,0.55,0.95)*(0.5 + 0.5*tanh(-vAt(pc)*4.0));
    vec3 col = mix(bg, crowd, smoothstep(0.08, 0.45, c));
    if (uWaveVis > 0.0) { float ring = min(1.0, sqrt(max(texelFetch(uWave, ivec2(fract(uv)*vec2(textureSize(uWave,0))), 0).z, 0.0)/uE0));
      if (!isnan(ring)) col += uWaveVis*0.28*vec3(0.55,0.85,1.0)*ring*ring; }
    if (any(isnan(col))) col = vec3(0.0);
    col *= 1.0 + uFlash*0.35;
    vec2 v = gl_FragCoord.xy/uRes - 0.5; col *= 1.0 - 0.35*dot(v,v);
    o = vec4(pow(col, vec3(0.9)), 1.0);
  }`;

  const fb = (w) => { const t = h.tex(w, w, gl.RGBA32F, gl.FLOAT, gl.NEAREST), f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f }; };
  const A = fb(N), B = fb(N), X = [fb(N), fb(N)], R = fb(NR);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('MFG framebuffer incomplete');
  const P = { fft: h.prog(FS_FFT), drift: h.prog(FS_DRIFT), solve: h.prog(FS_SOLVE), red: h.prog(FS_RED), draw: h.prog(FS_DRAW) };
  const vao = gl.createVertexArray(), rbuf = new Float32Array(NR * NR * 4);
  let xc = 0;
  const { st, push, reseed, advance, setPush, updateStats } = mfgController(upload, measure, step);
  function run(pr, src, dst, setup?) {
    gl.useProgram(pr.p); gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src.t); gl.uniform1i(pr.u.uState, 0);
    setup && setup(pr.u);
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.f); gl.viewport(0, 0, dst === R ? NR : N, dst === R ? NR : N);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  // 2D FFT of `src` into buffers [b0, b1, b0, …]; 2·log2 N passes (even), so it ends in b1
  function fft(src, b0, b1, sign) {
    let cur = src, i = 0;
    for (const axis of [0, 1]) for (let p = 1; p < N; p <<= 1) {
      const dst = i++ % 2 ? b1 : b0;
      run(P.fft, cur, dst, (u) => { gl.uniform1i(u.uP, p); gl.uniform1i(u.uAxis, axis); gl.uniform1f(u.uSign, sign); });
      cur = dst;
    }
    return cur;
  }
  function symU(u, dt) {
    gl.uniform1fv(u.uD, st.D); gl.uniform1fv(u.uKb, MFG.shells); gl.uniform1fv(u.uS, MFG.srel.map((s, b) => s * MFG.shells[b]));
    gl.uniform1f(u.uNu, MFG.nu); gl.uniform1f(u.uLam, MFG.lam); gl.uniform1f(u.uDt, dt); gl.uniform1f(u.uA, st.A);
    gl.uniform3f(u.uMob, MFG.mob[0], MFG.mob[1], MFG.mob[2]);
    const o = MFG.opt; gl.uniform3f(u.uAn, Math.cos(o.angle), Math.sin(o.angle), 1 / o.stretch);
  }
  // A holds r̂ (after the forward FFT); write X[1−xc] and inverse-transform it into B
  function solveAndInvert(dt) {
    run(P.solve, A, X[1 - xc], (u) => {
      symU(u, dt); gl.uniform1f(u.uInvN2, 1 / (N * N));
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, X[xc].t); gl.uniform1i(u.uSpec, 1);
    });
    xc = 1 - xc;
    fft(X[xc], A, B, +1);
  }
  // kick-shockwave push (set each frame by src/sim.ts): wave texture, face coefficient, face cap, full-crest speed
  function step(dt) {
    run(P.drift, B, A, (u) => { gl.uniform1f(u.uDt, dt); gl.uniform1f(u.uDx, 2 * Math.PI / N); gl.uniform1f(u.uClamp, MFG.clampC); gl.uniform1f(u.uLam2, MFG.opt.lam2);
      gl.uniform1f(u.uWk, push.k); gl.uniform1f(u.uWcap, push.cap); gl.uniform1f(u.uPushC, MFG.pushC);
      if (push.tex) { gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, push.tex); gl.uniform1i(u.uWave, 2); } });
    fft(A, B, A, -1);
    solveAndInvert(dt);
    st.steps++; st.t += dt;
  }
  function upload(m) {   // m: Float32Array N² (row y at offset y·N) → A.r, then m̂, V with dt = 0
    const d = new Float32Array(N * N * 4);
    for (let i = 0; i < N * N; i++) d[4 * i] = m[i];
    gl.bindTexture(gl.TEXTURE_2D, A.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, N, N, 0, gl.RGBA, gl.FLOAT, d);
    gl.bindTexture(gl.TEXTURE_2D, X[xc].t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, N, N, 0, gl.RGBA, gl.FLOAT, new Float32Array(N * N * 4));
    fft(A, B, A, -1);
    solveAndInvert(0);
  }
  function measure(dtReal) {
    run(P.red, B, R);
    gl.readPixels(0, 0, NR, NR, gl.RGBA, gl.FLOAT, rbuf);
    updateStats(rbuf, dtReal);
  }
  function draw(canvas, o) {
    const pr = P.draw, u = pr.u;
    gl.useProgram(pr.p); gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, B.t); gl.uniform1i(u.uState, 0);
    gl.uniform2f(u.uRes, canvas.width, canvas.height); gl.uniform1f(u.uZoom, o.zoom); if (h.bindSurface) h.bindSurface(u,o.hue); else gl.uniform1f(u.uHue, o.hue);
    gl.uniform1f(u.uFlash, o.flash); gl.uniform1f(u.uMref, st.mref); gl.uniform1i(u.uView, o.view);
    if (o.cm && u.uCm) { gl.uniform3fv(u.uCm, o.cm.a); gl.uniform1i(u.uCmN, o.cm.n); }
    gl.uniform1f(u.uWaveVis, o.wave ? 1 : 0); gl.uniform1f(u.uE0, o.e0 || 40);
    if (o.wave) { gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, o.wave); gl.uniform1i(u.uWave, 2); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  function read() {   // (m, V) as two Float32Array N² (for tests)
    gl.bindFramebuffer(gl.FRAMEBUFFER, B.f); const b = new Float32Array(N * N * 4); gl.readPixels(0, 0, N, N, gl.RGBA, gl.FLOAT, b);
    const m = new Float32Array(N * N), V = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) { m[i] = b[4 * i + 2]; V[i] = b[4 * i + 3]; }
    return { m, V };
  }
  reseed();
  return { st, step, advance, reseed, upload, draw, read, measure, setPush, N };
}

