// ===========================================================================
// Reaction kinetics for the stirred mode (the "Kinetics" select). Every model has two fields
// c = (u, v) (the chemistry texture's .xy) stepped by explicit Euler in grid units (cells, steps):
//
//   c ← clamp( c + s(x)·( DL(Δc; p, q') + R(c; p, q') ) ),   q' = q + κ·tanh(ω / 1.5 ω_rms)
//
// Δ is the 5-point Laplacian, s(x) ∈ [0.03, 1] the local reaction clock, (p, q) the two parameters
// the music drives (Gray–Scott: F, k) and κ the "swing by ω" slider. DL is linear in Δc (CGLE mixes
// its two components). The GLSL and JS versions of DL and R must agree (__viz.rdCompare() checks the GPU
// against RDRef).
//
// GLSL each model provides: DL, R, H (display height), COV (pattern indicator for the coverage
// readout), WM (what slows a shockwave: Gray–Scott uses b as before), SPL (a positive onset splat,
// mask m), and HS = (lo, hi, gradient gain) for the display: c = smoothstep(lo, hi, H).
// `wgsl` is the same set for the WebGPU backend (src/stirgpu.ts), HS included; constants typed f32 so
// constant folding rounds as the GLSL does.
// ===========================================================================

export const rdLerp = (a, b, t) => a + (b - a) * t;
export const rdClamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const ksn = (F) => Math.sqrt(F) / 2 - F;   // Gray–Scott saddle-node curve

// Brusselator: A fixed, D_v/D_u = 8 fixed; p = s scales both diffusivities (wavelength ∝ √s at a
// fixed growth rate), q = B. γ converts model time to steps.
export const BRU: { A: number; Du: number; Dv: number; G: number; Bc?: number; BH?: number } = { A: 2, Du: 0.025, Dv: 0.2, G: 0.008 };
BRU.Bc = (1 + BRU.A * Math.sqrt(BRU.Du / BRU.Dv)) ** 2;   // Turing threshold ≈ 2.914
BRU.BH = 1 + BRU.A * BRU.A;                                  // Hopf threshold = 5
// Barkley: ε fixed, τ = model time per step, D_u in cells²/step (grid spacing h = √(τ/D_u) ≈ 0.28)
export const BAR = { eps: 0.02, tau: 0.016, Du: 0.2 };
// complex Ginzburg–Landau A = u + iv: τ = time per step, D = τ/h² (h ≈ 0.58). Explicit Euler on
// (1 + iα)Δ is stable for 8D ≤ 2/(1 + α²), so α ≤ 1.78 at D = 0.06; the α slider stops at 1.6.
export const CGL = { tau: 0.02, D: 0.06 };

// CPU seeds use the same cell identifications as the GPU stencil.
export function seedIndex(x:number,y:number,w:number,h:number,bc:number) {
  const flipX = bc!==0 && (Math.floor(x/w)&1)!==0;
  const flipY = bc===4 && (Math.floor(y/h)&1)!==0;
  const row = ((y%h)+h)%h;
  return (flipX!==flipY ? h-1-row : row)*w + ((x%w)+w)%w;
}

export const RD = {
  gs: {
    name: 'Gray–Scott', P: ['F', 'k'], lbl: ['F (feed)', 'k (kill)'],
    range: [[0.005, 0.09, 0.0005], [0.035, 0.07, 0.0001]], man: [0.0367, 0.0649], fmt: 4,
    swing: [0, 0.006, 0.0001, 0.0025], spd: 1, lo: [0, 0], hi: [1, 1],
    imgOff: 0.1,     // image map: outside the image k → 0.1, far above every pattern region (u = 1 stable; a spot dies in ~20 steps)
    DL: (Lu, Lv) => [0.2097 * Lu, 0.105 * Lv],
    R: (u, v, p, q) => { const uvv = u * v * v; return [-uvv + p * (1 - u), uvv - (p + q) * v]; },
    ss: () => [1, 0],
    // brightness → F (dark = fat coral/worms, bright = fine waves); loudness → k − k_sn(F)
    // (quiet = outside the curve: sparse spots, loud = inside: waves, labyrinths)
    MAP: { Fdark: 0.060, Fbright: 0.010, dQuiet: 0.004, dLoud: -0.004, kMax: 0.0655 },
    audio(br, ld) { const M = this.MAP, F = rdLerp(M.Fdark, M.Fbright, br); return [F, Math.min(M.kMax, ksn(F) + rdLerp(M.dQuiet, M.dLoud, ld))]; },
    dist: { lbl: 'k − k<sub>sn</sub>(F)', f: (p, q) => (q - ksn(p) >= 0 ? '+' : '−') + Math.abs(q - ksn(p)).toFixed(4) },
    presets: [['mitosis', 0.0367, 0.0649], ['coral', 0.0545, 0.062], ['maze', 0.029, 0.057], ['chaos', 0.026, 0.051],
      ['waves', 0.014, 0.045], ['worms', 0.078, 0.061], ['u-skate', 0.062, 0.0609], ['solitons', 0.03, 0.062]],
    map: { x: [0.035, 0.07], y: [0, 0.09], xl: 'k', yl: 'F', dots: true,
      curves: () => [Array.from({ length: 121 }, (_, i) => { const F = 0.0625 * i / 120; return [ksn(F), F]; })],
      labels: [['mitosis', 0.0367, 0.0649], ['coral', 0.0545, 0.062], ['maze', 0.029, 0.057], ['holes', 0.039, 0.058], ['chaos', 0.026, 0.051],
        ['waves', 0.014, 0.045], ['worms', 0.078, 0.061], ['u-skate', 0.062, 0.0609], ['solitons', 0.03, 0.062]] },
    sub: 'Gray–Scott chemicals carried by a 2D Navier–Stokes flow. Audio bands force the flow; loudness and brightness set F and k.',
    eq: 'a<sub>t</sub> + u·∇a = D<sub>a</sub>Δa − ab² + F(1−a)<br>b<sub>t</sub> + u·∇b = D<sub>b</sub>Δb + ab² − (F+k)b',
    music: 'Brightness (spectral centroid) sets the feed rate F; loudness sets how far k sits from the saddle-node curve k = √F/2 − F. The map shows the curve, named regimes and the live point.',
    seed(n, p, q, rnd, h=n, bc=0) {
      const d = new Float32Array(n * h * 4);
      for (let i = 0; i < n * h; i++) { d[4 * i] = 1; d[4 * i + 3] = 1; }
      for (let s = 0; s < 40; s++) {
        const cx = rnd() * n | 0, cy = rnd() * h | 0, r = 3 + rnd() * 8 | 0;
        for (let y = -r; y <= r; y++) for (let x = -r; x <= r; x++) {
          const i = seedIndex((cx+x)|0,(cy+y)|0,n,h,bc);
          d[4 * i] = 0.5 + 0.02 * rnd(); d[4 * i + 1] = 0.25 + 0.02 * rnd();
        }
      }
      return d;
    },
    glsl: `
vec2 DL(vec2 L, float p, float q){ return vec2(0.2097*L.x, 0.105*L.y); }
vec2 R(vec2 c, float p, float q){ float abb = c.x*c.y*c.y; return vec2(-abb + p*(1.0-c.x), abb - (p+q)*c.y); }
float H(vec2 c){ return c.y; }
float COV(vec2 c){ return step(0.1, c.y); }
float WM(vec2 c){ return c.y; }
vec2 SPL(vec2 s, float m, vec2 d){ return vec2(mix(s.x, 0.5, m), max(s.y, 0.25*m)); }`,
    hs: 'const vec3 HS = vec3(0.02, 0.38, 9.0);',
    wgsl: `
const HS = vec3f(0.02, 0.38, 9.0);
fn DL(L: vec2f, p: f32, q: f32) -> vec2f { return vec2f(0.2097*L.x, 0.105*L.y); }
fn R(c: vec2f, p: f32, q: f32) -> vec2f { let abb = c.x*c.y*c.y; return vec2f(-abb + p*(1.0-c.x), abb - (p+q)*c.y); }
fn H(c: vec2f) -> f32 { return c.y; }
fn COV(c: vec2f) -> f32 { return step(0.1, c.y); }
fn WM(c: vec2f) -> f32 { return c.y; }
fn SPL(s: vec2f, m: f32, d: vec2f) -> vec2f { return vec2f(mix(s.x, 0.5, m), max(s.y, 0.25*m)); }`,
  },

  bru: {
    name: 'Brusselator', P: ['s', 'B'], lbl: ['s (length²)', 'B'],
    range: [[0.3, 1, 0.01], [2, 7, 0.01]], man: [0.7, 3.6], fmt: 2,
    swing: [0, 1.5, 0.01, 0.7], spd: 4, lo: [0, 0], hi: [30, 30],
    imgOff: 2,       // image map: outside the image B → 2, below the Turing threshold B_c ≈ 2.91
    DL: (Lu, Lv, p) => [p * BRU.Du * Lu, p * BRU.Dv * Lv],
    R: (u, v, p, q) => { const uuv = u * u * v; return [BRU.G * (BRU.A - (q + 1) * u + uuv), BRU.G * (q * u - uuv)]; },
    ss: (p, q) => [BRU.A, q / BRU.A],
    // brightness → s (dark = wide, bright = fine; wavelength ∝ √s); loudness → B / B_c from just below
    // the Turing threshold (quiet: only eddies that the ω swing lifts past B_c pattern) to just past the
    // Hopf line B_H (loud). A small swing makes loud parts one uniform fine texture.
    // spd 4: at 1 step per reaction step the stirring wins and the chemicals act like a passive scalar.
    MAP: { sDark: 1, sBright: 0.35, rQuiet: 0.95, rLoud: 1.8 },
    audio(br, ld) { const M = this.MAP; return [rdLerp(M.sDark, M.sBright, br), BRU.Bc * rdLerp(M.rQuiet, M.rLoud, ld)]; },
    dist: { lbl: 'B / B<sub>c</sub>', f: (p, q) => (q / BRU.Bc).toFixed(2) },
    presets: [['spots', 0.7, 3.25], ['labyrinth', 0.7, 4.0], ['past Hopf', 0.7, 5.6], ['fine', 0.35, 4.0], ['wide', 1, 4.0]],
    map: { x: [2, 7], y: [0.25, 1.05], xl: 'B', yl: 's',
      curves: () => [[[BRU.Bc, 0.25], [BRU.Bc, 1.05]], [[BRU.BH, 0.25], [BRU.BH, 1.05]]],
      labels: [['uniform', 0.95, 2.1], ['Turing', 0.95, 3.4], ['Hopf-unstable', 0.95, 5.15], ['Bc', 0.3, BRU.Bc], ['BH', 0.3, BRU.BH]] },
    sub: 'Brusselator chemicals carried by a 2D Navier–Stokes flow: Turing spots and stripes that the eddies switch on and off. Loudness sets B, brightness the wavelength.',
    eq: 'u<sub>t</sub> + v·∇u = sD<sub>u</sub>Δu + γ(A − (B+1)u + u²w)<br>w<sub>t</sub> + v·∇w = sD<sub>w</sub>Δw + γ(Bu − u²w)',
    music: 'Loudness sets B from just below the Turing threshold B<sub>c</sub> = (1 + A√(D<sub>u</sub>/D<sub>w</sub>))² (only eddies that the ω swing lifts past it form stripes) to just past the Hopf line B<sub>H</sub> = 1 + A² (dense, high-contrast patterns). Brightness sets the diffusion scale s: the wavelength goes as √s, so bright music gives finer patterns. A = 2, D<sub>w</sub>/D<sub>u</sub> = 8.',
    seed(n, p, q, rnd, h=n, bc=0) {
      const d = new Float32Array(n * h * 4), [u0, v0] = this.ss(p, q);
      for (let i = 0; i < n * h; i++) { d[4 * i] = u0 * (1 + 0.1 * (rnd() - 0.5)); d[4 * i + 1] = v0 * (1 + 0.1 * (rnd() - 0.5)); d[4 * i + 3] = 1; }
      return d;
    },
    glsl: `
const float A = ${BRU.A.toFixed(4)}, Du = ${BRU.Du.toFixed(4)}, Dv = ${BRU.Dv.toFixed(4)}, G = ${BRU.G.toFixed(5)};
vec2 DL(vec2 L, float p, float q){ return p*vec2(Du*L.x, Dv*L.y); }
vec2 R(vec2 c, float p, float q){ float uuv = c.x*c.x*c.y; return G*vec2(A - (q+1.0)*c.x + uuv, q*c.x - uuv); }
float H(vec2 c){ return c.x; }
float COV(vec2 c){ return step(1.25*A, c.x); }
float WM(vec2 c){ return 0.35*smoothstep(HS.x, HS.y, H(c)); }
vec2 SPL(vec2 s, float m, vec2 d){ return vec2(s.x + 1.5*A*m, s.y); }`,
    hs: 'const vec3 HS = vec3(1.2, 4.0, 1.2);',
    wgsl: `
const KA: f32 = ${BRU.A.toFixed(4)}; const KDu: f32 = ${BRU.Du.toFixed(4)}; const KDv: f32 = ${BRU.Dv.toFixed(4)}; const KG: f32 = ${BRU.G.toFixed(5)};
const HS = vec3f(1.2, 4.0, 1.2);
fn DL(L: vec2f, p: f32, q: f32) -> vec2f { return p*vec2f(KDu*L.x, KDv*L.y); }
fn R(c: vec2f, p: f32, q: f32) -> vec2f { let uuv = c.x*c.x*c.y; return KG*vec2f(KA - (q+1.0)*c.x + uuv, q*c.x - uuv); }
fn H(c: vec2f) -> f32 { return c.x; }
fn COV(c: vec2f) -> f32 { return step(1.25*KA, c.x); }
fn WM(c: vec2f) -> f32 { return 0.35*smoothstep(HS.x, HS.y, H(c)); }
fn SPL(s: vec2f, m: f32, d: vec2f) -> vec2f { return vec2f(s.x + 1.5*KA*m, s.y); }`,
  },

  bar: {
    name: 'Barkley (excitable)', P: ['a', 'b'], lbl: ['a', 'b (threshold)'],
    range: [[0.5, 1, 0.01], [0, 0.25, 0.001]], man: [0.75, 0.02], fmt: 3,
    swing: [0, 0.04, 0.001, 0.01], spd: 3, lo: [0, 0], hi: [1, 1.5],
    imgOff: 0.3,     // image map: outside the image b → 0.3, past propagation failure for every a ≤ 1 (no waves)
    DL: (Lu) => [BAR.Du * Lu, 0],
    R: (u, v, p, q) => [BAR.tau / BAR.eps * u * (1 - u) * (u - (v + q) / p), BAR.tau * (u - v)],
    ss: () => [0, 0],
    // brightness → a (dark = wide bands, bright = thin); loudness → b (quiet = high threshold: slow,
    // fragile waves; loud = very excitable: fast waves, tight spirals). Onsets launch waves.
    // b is set as a fraction of the propagation-failure value b_fail(a) (the map's curve)
    MAP: { aDark: 0.9, aBright: 0.6, rQuiet: 0.7, rLoud: 0.1 },
    audio(br, ld) { const M = this.MAP, a = rdLerp(M.aDark, M.aBright, br); return [a, barFail(a) * rdLerp(M.rQuiet, M.rLoud, ld)]; },
    dist: { lbl: 'b / b<sub>fail</sub>(a)', f: (p, q) => (q / barFail(p)).toFixed(2) },
    presets: [['spirals', 0.75, 0.02], ['wide', 0.95, 0.03], ['thin', 0.6, 0.01], ['fragile', 0.7, 0.1]],
    map: { x: [0, 0.26], y: [0.5, 1.0], xl: 'b', yl: 'a', curves: () => [BAR_FAIL.map(([a, b]) => [b, a])],
      labels: [['excitable', 0.92, 0.03], ['no waves', 0.6, 0.17]] },
    sub: 'An excitable medium (Barkley) carried by a 2D Navier–Stokes flow: onsets launch waves, and the flow tears them into spirals. Loudness sets the excitability, brightness the band width.',
    eq: 'u<sub>t</sub> + v·∇u = Δu + ε<sup>−1</sup>u(1−u)(u − (w+b)/a)<br>w<sub>t</sub> + v·∇w = u − w',
    music: 'Loudness lowers the threshold b (more excitable: faster waves, tighter spirals); quiet parts raise it until waves can barely travel. Brightness lowers a: thinner bands. Each onset excites a spot, and the stirring breaks the rings into spirals. The curve is where a pulse stops propagating in this discretization. ε = 0.02.',
    seed(n, p, q, rnd, h=n, bc=0) {
      // a few broken fronts: an excited strip with a refractory strip behind it; the free ends curl into spirals
      const d = new Float32Array(n * h * 4);
      for (let i = 0; i < n * h; i++) d[4 * i + 3] = 1;
      for (let s = 0; s < 8; s++) {
        const cx = rnd() * n, cy = rnd() * h, th = 2 * Math.PI * rnd(), L = 40 + 80 * rnd(), ex = Math.cos(th), ey = Math.sin(th);
        for (let y = -70; y <= 70; y++) for (let x = -70; x <= 70; x++) {
          const al = x * ex + y * ey, pe = -x * ey + y * ex;
          if (Math.abs(al) > L / 2 || pe < -16 || pe > 4) continue;
          const i = seedIndex((cx+x)|0,(cy+y)|0,n,h,bc);
          if (pe >= 0) d[4 * i] = 1; else { d[4 * i] = 0; d[4 * i + 1] = 0.8; }
        }
      }
      return d;
    },
    glsl: `
const float EPS = ${BAR.eps.toFixed(4)}, TAU = ${BAR.tau.toFixed(4)}, Du = ${BAR.Du.toFixed(4)};
vec2 DL(vec2 L, float p, float q){ return vec2(Du*L.x, 0.0); }
vec2 R(vec2 c, float p, float q){ return vec2(TAU/EPS*c.x*(1.0-c.x)*(c.x - (c.y+q)/p), TAU*(c.x - c.y)); }
float H(vec2 c){ return 0.7*c.x + 0.3*c.y; }   // the band brightens toward its back, the refractory tail glows faintly
float COV(vec2 c){ return step(0.5, c.x); }
float WM(vec2 c){ return 0.35*smoothstep(HS.x, HS.y, H(c)); }
vec2 SPL(vec2 s, float m, vec2 d){ return vec2(max(s.x, m), s.y); }`,
    hs: 'const vec3 HS = vec3(0.02, 0.95, 1.0);',
    wgsl: `
const KEPS: f32 = ${BAR.eps.toFixed(4)}; const KTAU: f32 = ${BAR.tau.toFixed(4)}; const KDu: f32 = ${BAR.Du.toFixed(4)};
const HS = vec3f(0.02, 0.95, 1.0);
fn DL(L: vec2f, p: f32, q: f32) -> vec2f { return vec2f(KDu*L.x, 0.0); }
fn R(c: vec2f, p: f32, q: f32) -> vec2f { return vec2f(KTAU/KEPS*c.x*(1.0-c.x)*(c.x - (c.y+q)/p), KTAU*(c.x - c.y)); }
fn H(c: vec2f) -> f32 { return 0.7*c.x + 0.3*c.y; }
fn COV(c: vec2f) -> f32 { return step(0.5, c.x); }
fn WM(c: vec2f) -> f32 { return 0.35*smoothstep(HS.x, HS.y, H(c)); }
fn SPL(s: vec2f, m: f32, d: vec2f) -> vec2f { return vec2f(max(s.x, m), s.y); }`,
  },

  cgl: {
    name: 'Complex Ginzburg–Landau', P: ['α', 'β'], lbl: ['α (dispersion)', 'β (nonlinear)'],
    range: [[0.2, 1.6, 0.01], [-3, 0.5, 0.01]], man: [1, -0.6], fmt: 2,
    swing: [0, 0.5, 0.01, 0.12], spd: 3, lo: [-2, -2], hi: [2, 2],
    imgOff: 0.5,     // image map: outside the image β → 0.5, Benjamin–Feir stable (smooth phase waves; CGLE has no dead state)
    DL: (Lu, Lv, p) => [CGL.D * (Lu - p * Lv), CGL.D * (Lv + p * Lu)],
    R: (u, v, p, q) => { const r2 = u * u + v * v; return [CGL.tau * (u - r2 * (u - q * v)), CGL.tau * (v - r2 * (v + q * u))]; },
    ss: () => [0, 0],
    // brightness → α; loudness → distance across the Benjamin–Feir line 1 + αβ = 0
    // (quiet: stable phase waves and spirals, loud: past it, defect turbulence)
    MAP: { aDark: 0.6, aBright: 1.5, dQuiet: -0.5, dLoud: 0.45 },
    audio(br, ld) { const M = this.MAP, a = rdLerp(M.aDark, M.aBright, br); return [a, -(1 + rdLerp(M.dQuiet, M.dLoud, ld)) / a]; },
    dist: { lbl: '1 + αβ', f: (p, q) => (1 + p * q).toFixed(2) },
    presets: [['spirals', 1, -0.6], ['frozen', 1.5, -0.45], ['turbulence', 1.4, -1.1], ['glass', 0.2, 0]],
    map: { x: [-3, 0.5], y: [0.2, 1.65], xl: 'β', yl: 'α',
      curves: () => [Array.from({ length: 81 }, (_, i) => { const a = 0.34 + (1.65 - 0.34) * i / 80; return [-1 / a, a]; })],
      labels: [['spirals', 0.5, -1.4], ['defect turbulence', 1.5, -2.9]] },
    sub: 'A complex Ginzburg–Landau field carried by a 2D Navier–Stokes flow: rotating spirals that break into defect turbulence on loud parts. Shown is Re A.',
    eq: 'A<sub>t</sub> + v·∇A = A + (1 + iα)ΔA − (1 + iβ)|A|²A',
    music: 'Loudness moves β across the Benjamin–Feir line 1 + αβ = 0: before it, spirals and phase waves; past it, defects multiply into turbulence. Brightness sets α. The colors show Re A, so spiral arms are the phase fronts; onsets drop a pair of phase defects.',
    seed(n, p, q, rnd, h=n, bc=0) {
      // smooth random field (bicubic-ish from a 24² lattice): many defects at once, which then coarsen
      const m = Math.max(2,Math.round(24*Math.sqrt(n/h))), my = Math.max(2,Math.round(24*Math.sqrt(h/n)));
      const cu = new Float64Array(m * my), cv = new Float64Array(m * my), d = new Float32Array(n * h * 4);
      for (let i = 0; i < m * my; i++) { const th = 2 * Math.PI * rnd(); cu[i] = 0.4 * Math.cos(th); cv[i] = 0.4 * Math.sin(th); }
      const at = (a, X, Y) => a[seedIndex(X,Y,m,my,bc)];
      for (let y = 0; y < h; y++) for (let x = 0; x < n; x++) {
        const fx = x * m / n, fy = y * my / h, X = Math.floor(fx), Y = Math.floor(fy);
        const sx = fx - X, sy = fy - Y, wx = sx * sx * (3 - 2 * sx), wy = sy * sy * (3 - 2 * sy), i = 4 * (y * n + x);
        for (const [a, c] of [[cu, 0], [cv, 1]] as [Float64Array, number][])
          d[i + c] = rdLerp(rdLerp(at(a, X, Y), at(a, X + 1, Y), wx), rdLerp(at(a, X, Y + 1), at(a, X + 1, Y + 1), wx), wy);
        d[i + 3] = 1;
      }
      return d;
    },
    glsl: `
const float TAU = ${CGL.tau.toFixed(4)}, Dc = ${CGL.D.toFixed(4)};
vec2 DL(vec2 L, float p, float q){ return Dc*vec2(L.x - p*L.y, L.y + p*L.x); }
vec2 R(vec2 c, float p, float q){ float r2 = dot(c, c); return TAU*vec2(c.x - r2*(c.x - q*c.y), c.y - r2*(c.y + q*c.x)); }
float H(vec2 c){ return 0.5 + 0.5*c.x; }
float COV(vec2 c){ return step(0.25, dot(c, c)); }
float WM(vec2 c){ return 0.35*smoothstep(HS.x, HS.y, H(c)); }
// a phase defect pair: multiply A by mix(1, e^{iθ}, m), which vanishes at the center and at one rim point
vec2 SPL(vec2 s, float m, vec2 d){ vec2 e = d/max(length(d), 1e-3), z = mix(vec2(1.0, 0.0), e, m);
  return vec2(s.x*z.x - s.y*z.y, s.x*z.y + s.y*z.x); }`,
    hs: 'const vec3 HS = vec3(0.05, 0.95, 1.5);',
    wgsl: `
const KTAU: f32 = ${CGL.tau.toFixed(4)}; const KDc: f32 = ${CGL.D.toFixed(4)};
const HS = vec3f(0.05, 0.95, 1.5);
fn DL(L: vec2f, p: f32, q: f32) -> vec2f { return KDc*vec2f(L.x - p*L.y, L.y + p*L.x); }
fn R(c: vec2f, p: f32, q: f32) -> vec2f { let r2 = dot(c, c); return KTAU*vec2f(c.x - r2*(c.x - q*c.y), c.y - r2*(c.y + q*c.x)); }
fn H(c: vec2f) -> f32 { return 0.5 + 0.5*c.x; }
fn COV(c: vec2f) -> f32 { return step(0.25, dot(c, c)); }
fn WM(c: vec2f) -> f32 { return 0.35*smoothstep(HS.x, HS.y, H(c)); }
fn SPL(s: vec2f, m: f32, d: vec2f) -> vec2f { let e = d/max(length(d), 1e-3); let z = mix(vec2f(1.0, 0.0), e, m);
  return vec2f(s.x*z.x - s.y*z.y, s.x*z.y + s.y*z.x); }`,
  },
};
// Barkley propagation-failure curve (a, b): above b a 1D pulse dies with this discretization
// (computed by bisection on a 1D pulse; recompute it if ε, τ or D_u change)
export const BAR_FAIL = [[0.5, 0.0738], [0.55, 0.0896], [0.6, 0.1058], [0.65, 0.1224], [0.7, 0.1395], [0.75, 0.1568], [0.8, 0.1745],
  [0.85, 0.1924], [0.9, 0.2106], [0.95, 0.229], [1, 0.2477]];
export const barFail = (a) => { const t = rdClamp((a - 0.5) / 0.05, 0, 9.999), i = Math.floor(t); return rdLerp(BAR_FAIL[i][1], BAR_FAIL[i + 1][1], t - i); };
export const RD_IDS = ['gs', 'bru', 'bar', 'cgl'];

// float64 reference of one shader step (no flow, no swing, uniform clock s); qmap (optional): q per cell
export class RDRef {
  declare M: any;
  declare n: any;
  declare u: Float64Array;
  declare v: Float64Array;
  constructor(n, id) { this.n = n; this.M = RD[id]; this.u = new Float64Array(n * n); this.v = new Float64Array(n * n); }
  setField(d) { for (let i = 0; i < this.n * this.n; i++) { this.u[i] = d[4 * i]; this.v[i] = d[4 * i + 1]; } }
  step(p, q, s = 1, qmap = null) {
    const { n, M, u, v } = this, u2 = new Float64Array(n * n), v2 = new Float64Array(n * n);
    for (let y = 0; y < n; y++) {
      const yn = ((y + 1) % n) * n, ys = ((y - 1 + n) % n) * n, y0 = y * n;
      for (let x = 0; x < n; x++) {
        const xe = (x + 1) % n, xw = (x - 1 + n) % n, i = y0 + x;
        const Lu = u[y0 + xe] + u[y0 + xw] + u[yn + x] + u[ys + x] - 4 * u[i];
        const Lv = v[y0 + xe] + v[y0 + xw] + v[yn + x] + v[ys + x] - 4 * v[i];
        const qi = qmap ? qmap[i] : q, dl = M.DL(Lu, Lv, p, qi), r = M.R(u[i], v[i], p, qi);
        let a = u[i] + s * (dl[0] + r[0]), b = v[i] + s * (dl[1] + r[1]);
        if (!Number.isFinite(a) || !Number.isFinite(b)) [a, b] = M.ss(p, qi);
        u2[i] = rdClamp(a, M.lo[0], M.hi[0]); v2[i] = rdClamp(b, M.lo[1], M.hi[1]);
      }
    }
    this.u = u2; this.v = v2;
  }
}

// Linearization about the model's steady state for a Fourier mode (kx, ky) in radians/cell:
// one step multiplies the mode by the 2×2 matrix I + J + DL·λ(k), λ = 2cos kx + 2cos ky − 4.
// Returns the eigenvalue of largest modulus as {re, im, mod} and the matrix [a, b, c, d].
export function rdLinear(id, p, q, kx, ky) {
  const M = RD[id], [u0, v0] = M.ss(p, q), h = 1e-6, lam = 2 * Math.cos(kx) + 2 * Math.cos(ky) - 4;
  const r0 = M.R(u0, v0, p, q), ru = M.R(u0 + h, v0, p, q), rv = M.R(u0, v0 + h, p, q);
  const du = M.DL(lam, 0, p, q), dv = M.DL(0, lam, p, q);
  const a = 1 + (ru[0] - r0[0]) / h + du[0], b = (rv[0] - r0[0]) / h + dv[0];
  const c = (ru[1] - r0[1]) / h + du[1], d = 1 + (rv[1] - r0[1]) / h + dv[1];
  const tr = a + d, det = a * d - b * c, disc = tr * tr / 4 - det, mat = [a, b, c, d];
  if (disc >= 0) { const e1 = tr / 2 + Math.sqrt(disc), e2 = tr / 2 - Math.sqrt(disc), e = Math.abs(e1) >= Math.abs(e2) ? e1 : e2; return { re: e, im: 0, mod: Math.abs(e), mat }; }
  return { re: tr / 2, im: Math.sqrt(-disc), mod: Math.sqrt(det), mat };
}

