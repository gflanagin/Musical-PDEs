// ---------------------------------------------------------------------------
// GpuFluid: the SpectralFluid solver of src/fluid.ts on WebGPU, in float32 (same equations, discretization and
// constants; src/fluid.ts stays the float64 reference). Everything runs on the GPU, with no readback inside a frame:
//   frame    one thread: substep count and dt from the last step's umax (the rule of SpectralFluid.advance),
//            AB2 restart when dt changes
//   per substep (as many encoded as the CPU expects to need, at most maxSub = 16·N/64; a substep past nsub,
//            or after the CFL stop, returns at once):
//   force    phase random walk of the forcing modes (hash RNG seeded per frame) → dense forcing spectrum F̂
//   rowsInv  per row: û + i v̂ = ψ̂ (kx + i ky), ω̂_x + i ω̂_y = ω̂ (i kx − ky), inverse FFT; Σ|ω̂|² per row
//   colsMid  per column: inverse FFT → u, v, ω_x, ω_y; u·∇ω, Σ|u|², max |u|²; forward FFT of u·∇ω
//   rowsFwd  per row: forward FFT; soft caps from the reduced urms, wrms; dealias, + F̂; AB2 + backward Euler;
//            blow-up reset; the last workgroup-0 thread records umax and the CFL stop
//   synthesize: rowsSyn, colsSyn → vel (u, v, ω, 0) per cell (row-major, as SpectralFluid.u/v/w), statsSyn
// One row or column per workgroup (NX/2 or NY/2 threads, radix-2 in workgroup memory, twiddles from float64), so
// each side can be any power of two up to 512; the domain is 2π·SX × 2π·SY. A double cover of a Möbius strip or
// Klein bottle adds a spectral projection onto its symmetric fields after each substep (projectSub). The jog-wheel vortex (SpectralFluid.addVortex at the point where it reads ω) runs
// on the GPU too, since it reads ω from the last synthesized field.
// A surface flow (opts.metric, from src/conformal.ts) solves the vorticity equation of a curved surface in a
// conformal chart, possibly sheared (GAM): rowsInvM/colsMidM replace rowsInv/colsMid (the prognostic variable is the
// vorticity density q = e^{2φ}ω, so the Poisson solve stays diagonal), and a last pass (chart) resamples the result
// onto the chemistry chart's cover grid in chart terms (outBuf).
// ---------------------------------------------------------------------------

const WGSL = /* wgsl */ `
override NX: u32 = 64u;           // grid (powers of two, 8..512)
override NY: u32 = 64u;
override LX: u32 = 6u;            // log2 NX, log2 NY
override LY: u32 = 6u;
override HX: u32 = 32u;           // NX/2, NY/2: threads of a row, column workgroup
override HY: u32 = 32u;
override NM: u32 = 64u;           // max(NX, NY), its half: workgroup arrays
override HM: u32 = 32u;
override NN: u32 = 4096u;         // NX·NY
override SX: f32 = 1.0;           // domain lengths / 2π (wavenumber of index i is i/S)
override SY: f32 = 1.0;
override SYM: u32 = 0u;           // 0 none; 1 glide (x+Lx/2, −y); 2 glide (x+Lx/2, Ly/2−y) and walls (x, −y)
override GAM: f32 = 0.0;          // lattice shear: grid row j sits at Y = 2π·SY·j/NY + GAM·X (wavenumber kx − GAM·ky)
override KMX: f32 = 0.0;          // largest kept |k| when sheared (0: from the rectangle)
override NUC: f32 = 1.0;          // surface flow: the implicit viscosity is NUC·ν (NUC = max β), the rest explicit

struct Mode { idx: u32, cidx: u32, band: u32, phase: f32 }
struct Ctrl { umax: f32, lastDt: f32, hasPrev: u32, sub: u32, nsub: u32, dt: f32, stop: u32, act: u32,
              c1: f32, c0: f32, urms: f32, wrms: f32, synU: f32, synW: f32, steps: u32, resets: u32 }
struct Params { amps0: vec4f, amps1: vec4f, T: f32, seed: u32, nu: f32, mu: f32,
                uCap: f32, wCap: f32, cfl: f32, phaseRate: f32, nModes: u32, maxSub: u32, p1: u32, p2: u32 }

// the six spectral arrays in one buffer (WebGPU guarantees only 8 storage buffers per stage): ω̂ (unnormalized
// forward FFT, as the CPU) at 0, the previous RHS (AB2) at NN, work arrays A, B, C at 2NN..4NN, the forcing
// spectrum F̂ (nonzero at the shell modes) at 5NN. Row-major, rows of NX. A surface flow adds its static fields at
// 6NN..9NN: (β, Δβ), (∂Xβ, ∂Yβ), (K, 0), (∂XK, ∂YK), and ω̂ holds the vorticity density q = e^{2φ}ω = −Δψ.
@group(0) @binding(0) var<storage, read_write> S: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> part: array<f32>;     // partial sums: rows (NY), then 4 × columns (NX)
@group(0) @binding(2) var<storage, read> tw: array<vec2f>;           // e^{2πik/NM}, k < NM/2
@group(0) @binding(3) var<storage, read_write> modes: array<Mode>;
@group(0) @binding(4) var<storage, read_write> ctrl: Ctrl;
@group(0) @binding(5) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(6) var<uniform> P: Params;
@group(0) @binding(7) var<uniform> V: array<vec4f, 4>;              // vortices: (x0, y0, target, rate), (σ, count, direct, ·) ×2

var<workgroup> sa: array<vec2f, NM>;
var<workgroup> sb: array<vec2f, NM>;
var<workgroup> sc: array<vec2f, NM>;
var<workgroup> r0: array<f32, HM>;
var<workgroup> r1: array<f32, HM>;
var<workgroup> r2: array<f32, HM>;
var<workgroup> wAct: u32;
var<workgroup> wSub: u32;
var<workgroup> wDt: f32;

fn kof(i: u32, n: u32) -> f32 { return select(f32(i) - f32(n), f32(i), i < n / 2u); }
fn kx(i: u32) -> f32 { return kof(i, NX) / SX; }
fn ky(i: u32) -> f32 { return kof(i, NY) / SY; }
fn kxs(x: u32, qy: f32) -> f32 { return kx(x) - GAM * qy; }
fn kept(x: u32, y: u32) -> bool { return 3.0 * abs(kof(x, NX)) < f32(NX) && 3.0 * abs(kof(y, NY)) < f32(NY); }
fn kmax() -> f32 {   // the square keeps its original expression (bit-identical steps)
  if (KMX > 0.0) { return KMX; }
  if (NX == NY && SX == 1.0 && SY == 1.0) { return sqrt(2.0) * floor(f32(NX) / 3.0); }
  return length(vec2f(floor(f32(NX) / 3.0) / SX, floor(f32(NY) / 3.0) / SY)); }
fn rev(i: u32, lg: u32) -> u32 { return reverseBits(i) >> (32u - lg); }
fn bad(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }   // inf or NaN, without fast-math traps
const P0 = 0u;   // part offsets: Σ|ω̂|² per row; per column Σ|u|², max |u|², synthesized Σ|u|², Σω²
fn P1() -> u32 { return NY; }
fn P2() -> u32 { return NY + NX; }
fn P3() -> u32 { return NY + 2u * NX; }
fn P4() -> u32 { return NY + 3u * NX; }

// radix-2 FFT of the line(s) in sa (and sb) of length n, input in bit-reversed order, n/2 threads;
// dir = −1 forward, +1 inverse (unscaled)
fn fft(t: u32, dir: f32, both: bool, n: u32) {
  var size = 2u;
  loop {
    if (size > n) { break; }
    let half = size >> 1u;
    let j = t % half;
    let i0 = (t / half) * size + j;
    let i1 = i0 + half;
    let w0 = tw[j * (NM / size)];
    let w = vec2f(w0.x, dir * w0.y);
    let a0 = sa[i0]; let a1 = sa[i1];
    let ta = vec2f(a1.x * w.x - a1.y * w.y, a1.x * w.y + a1.y * w.x);
    sa[i0] = a0 + ta; sa[i1] = a0 - ta;
    if (both) {
      let b0 = sb[i0]; let b1 = sb[i1];
      let tb = vec2f(b1.x * w.x - b1.y * w.y, b1.x * w.y + b1.y * w.x);
      sb[i0] = b0 + tb; sb[i1] = b0 - tb;
    }
    workgroupBarrier();
    size = size << 1u;
  }
}
// the same on three lines (sa, sb, sc): the surface flow's inverse transforms
fn fft3(t: u32, dir: f32, n: u32) {
  var size = 2u;
  loop {
    if (size > n) { break; }
    let half = size >> 1u;
    let j = t % half;
    let i0 = (t / half) * size + j;
    let i1 = i0 + half;
    let w0 = tw[j * (NM / size)];
    let w = vec2f(w0.x, dir * w0.y);
    let a0 = sa[i0]; let a1 = sa[i1];
    sa[i0] = a0 + vec2f(a1.x * w.x - a1.y * w.y, a1.x * w.y + a1.y * w.x); sa[i1] = a0 - vec2f(a1.x * w.x - a1.y * w.y, a1.x * w.y + a1.y * w.x);
    let b0 = sb[i0]; let b1 = sb[i1];
    sb[i0] = b0 + vec2f(b1.x * w.x - b1.y * w.y, b1.x * w.y + b1.y * w.x); sb[i1] = b0 - vec2f(b1.x * w.x - b1.y * w.y, b1.x * w.y + b1.y * w.x);
    let c0 = sc[i0]; let c1 = sc[i1];
    sc[i0] = c0 + vec2f(c1.x * w.x - c1.y * w.y, c1.x * w.y + c1.y * w.x); sc[i1] = c0 - vec2f(c1.x * w.x - c1.y * w.y, c1.x * w.y + c1.y * w.x);
    workgroupBarrier();
    size = size << 1u;
  }
}
// tree reductions over a workgroup of h threads (r0, r1: sums; r2: max)
fn reduce3(t: u32, h: u32) {
  var s = h / 2u;
  loop {
    if (s == 0u) { break; }
    if (t < s) { r0[t] += r0[t + s]; r1[t] += r1[t + s]; r2[t] = max(r2[t], r2[t + s]); }
    workgroupBarrier();
    s = s >> 1u;
  }
}
fn activeNow(t: u32) -> bool {
  if (t == 0u) { wAct = ctrl.act; }
  return workgroupUniformLoad(&wAct) == 1u;
}

// ---- once per frame ----
@compute @workgroup_size(1) fn frame() {
  let safe = P.cfl / (max(1.3 * ctrl.umax, 1e-3) * kmax());
  let cap = max(P.maxSub, 1u);
  let nsub = u32(clamp(ceil(P.T / safe), 1.0, f32(cap)));
  var dt = P.T / f32(nsub);
  if (nsub == cap) { dt = min(dt, safe); }
  if (ctrl.lastDt > 0.0 && abs(dt - ctrl.lastDt) > 1e-3 * dt) { ctrl.hasPrev = 0u; }
  ctrl.lastDt = dt; ctrl.nsub = nsub; ctrl.dt = dt; ctrl.sub = 0u; ctrl.stop = 0u;
}

// ---- per substep ----
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn gauss(seed: u32, s: u32, m: u32) -> f32 {
  let h1 = pcg(seed ^ pcg((s * 0x9E3779B9u) ^ pcg(m + 0x632BE5ABu)));
  let h2 = pcg(h1 ^ 0x68E31DA4u);
  let u1 = (f32(h1 >> 8u) + 1.0) / 16777216.0;
  let u2 = f32(h2 >> 8u) / 16777216.0;
  return sqrt(-2.0 * log(u1)) * cos(6.283185307 * u2);
}
fn amp(b: u32) -> f32 { if (b < 4u) { return P.amps0[b]; } return P.amps1[b - 4u]; }

@compute @workgroup_size(256) fn force(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) {
    let s = ctrl.sub;
    var act = 0u;
    if (s < ctrl.nsub && ctrl.stop == 0u) { act = 1u; }
    ctrl.act = act;
    if (act == 1u) {
      ctrl.c1 = select(1.0, 1.5, ctrl.hasPrev == 1u); ctrl.c0 = select(0.0, -0.5, ctrl.hasPrev == 1u);
      ctrl.hasPrev = 1u;
    }
    ctrl.sub = s + 1u;
    wAct = act; wSub = s; wDt = ctrl.dt;
  }
  if (workgroupUniformLoad(&wAct) == 0u) { return; }
  let s = wSub;
  let sq = sqrt(wDt) * P.phaseRate;
  for (var m = t; m < P.nModes; m += 256u) {
    let md = modes[m];
    if (md.idx == 0xffffffffu) { continue; }
    var ph = md.phase + sq * gauss(P.seed, s, m);
    ph = ph - 6.283185307 * floor(ph / 6.283185307);
    modes[m].phase = ph;
    let a = amp(md.band);
    let c = a * cos(ph); let sn = a * sin(ph);
    S[5u * NN + md.idx] = vec2f(c, sn);
    S[5u * NN + md.cidx] = vec2f(c, -sn);
  }
}

@compute @workgroup_size(HX) fn rowsInv(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  if (!activeNow(t)) { return; }
  let y = g.x; let qy = ky(y);
  var z = 0.0;
  for (var e = 0u; e < 2u; e++) {
    let x = t + e * HX; let w = S[y * NX + x];
    let qx = kxs(x, qy); let k2 = qx * qx + qy * qy;
    let q = select(0.0, 1.0 / k2, k2 > 0.0);
    let pr = w.x * q; let pi = w.y * q;
    let r = rev(x, LX);
    sa[r] = vec2f(pr * qx - pi * qy, pr * qy + pi * qx);
    sb[r] = vec2f(-w.y * qx - w.x * qy, w.x * qx - w.y * qy);
    z += dot(w, w);
  }
  r0[t] = z; r1[t] = 0.0; r2[t] = 0.0;
  workgroupBarrier();
  reduce3(t, HX);
  if (t == 0u) { part[P0 + y] = r0[0]; }
  fft(t, 1.0, true, NX);
  for (var e = 0u; e < 2u; e++) { let x = t + e * HX; S[2u * NN + y * NX + x] = sa[x]; S[3u * NN + y * NX + x] = sb[x]; }
}

@compute @workgroup_size(HY) fn colsMid(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  if (!activeNow(t)) { return; }
  let x = g.x;
  for (var e = 0u; e < 2u; e++) { let y = t + e * HY; let r = rev(y, LY); sa[r] = S[2u * NN + y * NX + x]; sb[r] = S[3u * NN + y * NX + x]; }
  workgroupBarrier();
  fft(t, 1.0, true, NY);
  let sc = 1.0 / f32(NN);
  var su = 0.0; var mx = 0.0; var cv: array<f32, 2>;
  for (var e = 0u; e < 2u; e++) {
    let y = t + e * HY; let u = sa[y] * sc; let w = sb[y] * sc;
    cv[e] = u.x * w.x + u.y * w.y;
    let s2 = dot(u, u); su += s2; mx = max(mx, s2);
  }
  r0[t] = su; r1[t] = 0.0; r2[t] = mx;
  workgroupBarrier();
  for (var e = 0u; e < 2u; e++) { sa[rev(t + e * HY, LY)] = vec2f(cv[e], 0.0); }
  reduce3(t, HY);
  if (t == 0u) { part[P1() + x] = r0[0]; part[P2() + x] = r2[0]; }
  fft(t, -1.0, false, NY);
  for (var e = 0u; e < 2u; e++) { let y = t + e * HY; S[4u * NN + y * NX + x] = sa[y]; }
}

@compute @workgroup_size(HX) fn rowsFwd(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  if (!activeNow(t)) { return; }
  let y = g.x; let qy = ky(y);
  for (var e = 0u; e < 2u; e++) { let x = t + e * HX; sa[rev(x, LX)] = S[4u * NN + y * NX + x]; }
  var a = 0.0; var b = 0.0; var c = 0.0;
  for (var i = t; i < NY; i += HX) { a += part[P0 + i]; }
  for (var i = t; i < NX; i += HX) { b += part[P1() + i]; c = max(c, part[P2() + i]); }
  r0[t] = a; r1[t] = b; r2[t] = c;
  workgroupBarrier();
  fft(t, -1.0, false, NX);
  reduce3(t, HX);
  let N2 = f32(NN);
  let urms = sqrt(r1[0] / N2); let umax = sqrt(r2[0]); let wrms = sqrt(r0[0]) / N2;
  let muE = P.mu * (1.0 + 6.0 * max(0.0, urms / P.uCap - 1.0) + 8.0 * max(0.0, wrms / P.wCap - 1.0));
  let blow = bad(urms) || !(urms < 25.0);
  let dt = ctrl.dt; let c1 = ctrl.c1; let c0 = ctrl.c0;
  for (var e = 0u; e < 2u; e++) {
    let x = t + e * HX; let i = y * NX + x;
    let qx = kxs(x, qy); let k2 = qx * qx + qy * qy;
    var r = select(vec2f(0.0), -sa[x], kept(x, y)) + S[5u * NN + i];
    let L = 1.0 + dt * (P.nu * NUC * k2 + muE);
    var w = (S[i] + dt * (c1 * r + c0 * S[NN + i])) / L;
    if (i == 0u) { w = vec2f(0.0); }
    if (blow) { w = vec2f(0.0); r = vec2f(0.0); }
    S[i] = w; S[NN + i] = r;
  }
  if (y == 0u && t == 0u) {
    ctrl.urms = urms; ctrl.wrms = wrms; ctrl.steps = ctrl.steps + 1u;
    if (blow) { ctrl.hasPrev = 0u; ctrl.umax = 0.0; ctrl.resets = ctrl.resets + 1u; }
    else {
      ctrl.umax = umax;
      if (umax * kmax() * dt > 1.5 * P.cfl) { ctrl.stop = 1u; }
    }
  }
}

// ---- symmetry of a double cover: ω̂ ← mean over the group of ±ω̂∘γ (vorticity is odd under reflections).
// The equations commute with every γ, so projecting after each step solves them on the quotient surface.
// Glide (x + Lx/2, −y): ω̂(i, j) → ½(ω̂(i, j) − (−1)^i ω̂(i, −j)).
// Glide (x + Lx/2, Ly/2 − y) with walls (x, −y): ω̂(i, j) → ½(1 + (−1)^{i+j})·½(ω̂(i, j) − ω̂(i, −j)).
// One thread per pair (j, −j), j ≤ NY/2.
fn projectPair(x: u32, y: u32) {
  let m = (NY - y) % NY;
  let i = y * NX + x; let k = m * NX + x;
  let a = S[i]; let b = S[k];
  var pa = a; var pb = b;
  if (SYM == 1u) {
    let s = select(1.0, -1.0, (x & 1u) == 1u);
    pa = 0.5 * (a - s * b); pb = 0.5 * (b - s * a);
  } else {
    let keep = select(0.5, 0.0, ((x + y) & 1u) == 1u);
    pa = keep * (a - b); pb = keep * (b - a);
  }
  S[i] = pa;
  if (k != i) { S[k] = pb; }
}
@compute @workgroup_size(64) fn project(@builtin(global_invocation_id) gid: vec3u) {
  let rows = NY / 2u + 1u;
  if (gid.x >= rows * NX) { return; }
  projectPair(gid.x % NX, gid.x / NX);
}
// the same, gated on the substep being live (after rowsFwd)
@compute @workgroup_size(64) fn projectSub(@builtin(global_invocation_id) gid: vec3u) {
  if (ctrl.act == 0u) { return; }
  let rows = NY / 2u + 1u;
  if (gid.x >= rows * NX) { return; }
  projectPair(gid.x % NX, gid.x / NX);
}

// ---- surface flow (conformal chart, metric e^{2φ}(dX² + dY²), β = e^{−2φ}): the same substep on q = e^{2φ}ω,
//   ∂t q + u·∇ω = ν(Δω + 2Kq + 2(∂XK v − ∂YK u)) − μq + F,   ω = βq,  −Δψ = q,  (u, v) = (ψ_Y, −ψ_X)
// (flat operators of the chart; the viscous term is ν·e^{2φ}(Δ_g ω + 2 curl(K u)), the deformation-tensor
// viscosity of a curved surface). νΔω splits into NUC·νΔq (implicit, in rowsFwd) and the rest (explicit, here).
@compute @workgroup_size(HX) fn rowsInvM(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  if (!activeNow(t)) { return; }
  let y = g.x; let qy = ky(y);
  var z = 0.0;
  for (var e = 0u; e < 2u; e++) {
    let x = t + e * HX; let w = S[y * NX + x];
    let qx = kxs(x, qy); let k2 = qx * qx + qy * qy;
    let q = select(0.0, 1.0 / k2, k2 > 0.0);
    let pr = w.x * q; let pi = w.y * q;
    let r = rev(x, LX);
    sa[r] = vec2f(pr * qx - pi * qy, pr * qy + pi * qx);          // u + iv
    sb[r] = vec2f(-w.y * qx - w.x * qy, w.x * qx - w.y * qy);      // q_X + i q_Y
    sc[r] = vec2f(w.x + k2 * w.y, w.y - k2 * w.x);                 // q + i Δq
    z += dot(w, w);
  }
  r0[t] = z; r1[t] = 0.0; r2[t] = 0.0;
  workgroupBarrier();
  reduce3(t, HX);
  if (t == 0u) { part[P0 + y] = r0[0]; }
  fft3(t, 1.0, NX);
  for (var e = 0u; e < 2u; e++) {
    let x = t + e * HX; let i = y * NX + x;
    S[2u * NN + i] = sa[x]; S[3u * NN + i] = sb[x]; S[4u * NN + i] = sc[x];
  }
}
@compute @workgroup_size(HY) fn colsMidM(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  if (!activeNow(t)) { return; }
  let x = g.x;
  for (var e = 0u; e < 2u; e++) {
    let y = t + e * HY; let r = rev(y, LY); let i = y * NX + x;
    sa[r] = S[2u * NN + i]; sb[r] = S[3u * NN + i]; sc[r] = S[4u * NN + i];
  }
  workgroupBarrier();
  fft3(t, 1.0, NY);
  let sn = 1.0 / f32(NN);
  var su = 0.0; var mx = 0.0; var cv: array<f32, 2>;
  for (var e = 0u; e < 2u; e++) {
    let y = t + e * HY; let i = y * NX + x;
    let u = sa[y] * sn; let gq = sb[y] * sn; let h = sc[y] * sn;
    let c0 = S[6u * NN + i]; let c1 = S[7u * NN + i]; let c2 = S[8u * NN + i]; let c3 = S[9u * NN + i];
    let q = h.x;
    let wg = c0.x * gq + c1 * q;                                   // ∇ω = β∇q + q∇β
    let adv = u.x * wg.x + u.y * wg.y;
    let visc = P.nu * ((c0.x - NUC) * h.y + 2.0 * dot(c1, gq) + q * c0.y + 2.0 * c2.x * q + 2.0 * (c3.x * u.y - c3.y * u.x));
    cv[e] = adv - visc;
    let s2 = dot(u, u); su += s2; mx = max(mx, c0.x * c0.x * s2);  // CFL: chart speed β|u|
  }
  r0[t] = su; r1[t] = 0.0; r2[t] = mx;
  workgroupBarrier();
  for (var e = 0u; e < 2u; e++) { sa[rev(t + e * HY, LY)] = vec2f(cv[e], 0.0); }
  reduce3(t, HY);
  if (t == 0u) { part[P1() + x] = r0[0]; part[P2() + x] = r2[0]; }
  fft(t, -1.0, false, NY);
  for (var e = 0u; e < 2u; e++) { let y = t + e * HY; S[4u * NN + y * NX + x] = sa[y]; }
}

// ---- synthesize: vel = (u, v, ω, 0) ----
@compute @workgroup_size(HX) fn rowsSyn(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  let y = g.x; let qy = ky(y);
  for (var e = 0u; e < 2u; e++) {
    let x = t + e * HX; let w = S[y * NX + x];
    let qx = kxs(x, qy); let k2 = qx * qx + qy * qy;
    let q = select(0.0, 1.0 / k2, k2 > 0.0);
    let pr = w.x * q; let pi = w.y * q;
    let r = rev(x, LX);
    sa[r] = vec2f(pr * qx - pi * qy, pr * qy + pi * qx);
    sb[r] = w;
  }
  workgroupBarrier();
  fft(t, 1.0, true, NX);
  for (var e = 0u; e < 2u; e++) { let x = t + e * HX; S[2u * NN + y * NX + x] = sa[x]; S[3u * NN + y * NX + x] = sb[x]; }
}
@compute @workgroup_size(HY) fn colsSyn(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  let x = g.x;
  for (var e = 0u; e < 2u; e++) { let y = t + e * HY; let r = rev(y, LY); sa[r] = S[2u * NN + y * NX + x]; sb[r] = S[3u * NN + y * NX + x]; }
  workgroupBarrier();
  fft(t, 1.0, true, NY);
  let sc = 1.0 / f32(NN);
  var su = 0.0; var sw = 0.0;
  for (var e = 0u; e < 2u; e++) {
    let y = t + e * HY; let u = sa[y] * sc; let w = sb[y].x * sc;
    vel[y * NX + x] = vec4f(u.x, u.y, w, 0.0);
    su += dot(u, u); sw += w * w;
  }
  r0[t] = su; r1[t] = sw; r2[t] = 0.0;
  workgroupBarrier();
  reduce3(t, HY);
  if (t == 0u) { part[P3() + x] = r0[0]; part[P4() + x] = r1[0]; }
}
@compute @workgroup_size(HX) fn statsSyn(@builtin(local_invocation_index) t: u32) {
  var a = 0.0; var b = 0.0;
  for (var i = t; i < NX; i += HX) { a += part[P3() + i]; b += part[P4() + i]; }
  r0[t] = a; r1[t] = b; r2[t] = 0.0;
  workgroupBarrier();
  reduce3(t, HX);
  if (t == 0u) { let N2 = f32(NN); ctrl.synU = sqrt(r0[0] / N2); ctrl.synW = sqrt(r1[0] / N2); }
}

// ---- jog-wheel vortices: ω̂ += Σ_j wpk_j·2πσ²·NN/(Lx·Ly)·exp(−σ²|k|²/2 − i k·x0_j), wpk_j = (target_j − ω(x0_j))·rate_j,
// or wpk_j = target_j when the vortex is direct (SpectralFluid.addVortex). x0, y0 in [0, 2π) are fractions of
// the domain; a cover scales the peak by its group order (the projection that follows shares it with the images).
@compute @workgroup_size(64) fn vortex(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NN) { return; }
  let cnt = u32(V[1].y);
  let x = i % NX; let y = i / NX;
  let qy = ky(y); let qx = kxs(x, qy); let k2 = qx * qx + qy * qy;
  let order = select(select(4.0, 2.0, SYM == 1u), 1.0, SYM == 0u);
  var dw = vec2f(0.0); var up = 0.0;
  for (var j = 0u; j < cnt; j++) {
    let a = V[2u * j]; let sg = V[2u * j + 1u].x;
    let ix = u32(round(a.x / (6.283185307 / f32(NX)))) % NX; let iy = u32(round(a.y / (6.283185307 / f32(NY)))) % NY;
    let wpk = select((a.z - vel[iy * NX + ix].z) * a.w, a.z, V[2u * j + 1u].z > 0.5);
    up += 0.64 * abs(wpk) * sg;
    let am = order * wpk * sg * sg * f32(NN) / (6.283185307 * SX * SY) * exp(-0.5 * sg * sg * k2);
    // (x0, y0): 2π × index fractions; on a sheared lattice k·x is i·x0 + j·y0
    let ph = select(-(qx * (a.x * SX) + qy * (a.y * SY)), -(kof(x, NX) * a.x + kof(y, NY) * a.y), GAM != 0.0);
    dw += am * vec2f(cos(ph), sin(ph));
  }
  if (i == 0u) { ctrl.umax = ctrl.umax + up; return; }
  if (kept(x, y)) { S[i] = S[i] + dw; }
}
`;

const ENTRIES = ['frame', 'force', 'rowsInv', 'colsMid', 'rowsFwd', 'rowsSyn', 'colsSyn', 'statsSyn', 'vortex', 'project', 'projectSub'];
const METRIC_ENTRIES = ['rowsInvM', 'colsMidM'];
// resampling the surface flow onto the chart (cover) grid: Catmull-Rom in the flow's index space, then the chart
// Jacobian; out = (chart velocity in 2π per chart length, ω = βq)
const CHART_WGSL = /* wgsl */ `
override NX: u32 = 64u; override NY: u32 = 64u; override MN: u32 = 4096u;
@group(0) @binding(0) var<storage, read> vel: array<vec4f>;
@group(0) @binding(1) var<storage, read> map: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4f>;
fn at(q: vec2i) -> vec4f { return vel[u32(q.y & i32(NY - 1u)) * NX + u32(q.x & i32(NX - 1u))]; }
fn cw(x: f32) -> vec4f {   // Catmull-Rom weights
  return vec4f(x*(-0.5+x*(1.0-0.5*x)), 1.0+x*x*(-2.5+1.5*x), x*(0.5+x*(2.0-1.5*x)), x*x*(-0.5+0.5*x)); }
@compute @workgroup_size(64) fn chart(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MN) { return; }
  let m0 = map[2u * i]; let m1 = map[2u * i + 1u];
  let fl = floor(m0.xy); let f = m0.xy - fl; let a = vec2i(fl);
  let wx = cw(f.x); let wy = cw(f.y);
  var v = vec4f(0.0);
  for (var y = 0; y < 4; y++) {
    var row = vec4f(0.0);
    for (var x = 0; x < 4; x++) { row += wx[x] * at(a + vec2i(x - 1, y - 1)); }
    v += wy[y] * row;
  }
  let U = m0.z * v.xy;
  out[i] = vec4f(m1.x * U.x + m1.y * U.y, m1.z * U.x + m1.w * U.y, m0.z * v.z, 0.0);
}`;
const CTRL = { umax: 0, lastDt: 1, hasPrev: 2, sub: 3, nsub: 4, dt: 5, stop: 6, act: 7, c1: 8, c0: 9, urms: 10, wrms: 11,
  synU: 12, synW: 13, steps: 14, resets: 15 };
const CTRL_U32 = new Set(['hasPrev', 'sub', 'nsub', 'stop', 'act', 'steps', 'resets']);
const NOIDX = 0xffffffff;
// substep cap: 16 at 64², growing with N so a finer grid (smaller CFL step) still keeps up with real time
export const maxSubFor = (n: number) => Math.max(16, 16 * n / 64);
// GPU time limit for one frame of the flow (ms, timed with timestamp queries): above 16 substeps the cap is
// whatever fits in it. Without timestamp queries the cap stays at 16 (the solver's original rule).
export const FLOW_GPU_MS = 8;

// A periodic rectangle of 2π·sx × 2π·sy on an nx × ny grid, or a double cover of a nonorientable chart
// (sym 1: Klein bottle, glide (x + Lx/2, −y); sym 2: Möbius strip, glide (x + Lx/2, Ly/2 − y) plus free-slip walls
// at y = 0 and Ly/2 by odd reflection). n is the flow-grid setting: the square side, and the resolution density
// (cells per (2π)²) of a rectangle.
export type FlowShape = { nx: number, ny: number, sx: number, sy: number, sym: number, gam?: number };
export const SQUARE = (n: number): FlowShape => ({ nx: n, ny: n, sx: 1, sy: 1, sym: 0 });
// A surface flow (src/conformal.ts): the domain is a conformal chart of the surface, sheared by gam; coef holds the
// static fields (8 floats a cell, the S layout at 6NN), table the mx × my resampling onto the chemistry chart's
// cover, toIndex the flow index fractions and β of a point given as fractions of that cover.
export type SurfaceFlow = { coef: Float32Array, nuc: number, mx: number, my: number, table: Float32Array,
  toIndex: (u: number, v: number) => { a: number, b: number, beta: number } };
const pow2 = (n: number) => n >= 8 && n <= 512 && (n & (n - 1)) === 0;
// Powers of two nearest an area-preserving grid of a 2π·sx × 2π·sy domain: cells nearly square, each side ≤ 512
export function flowGrid(n: number, sx: number, sy: number): [number, number] {
  const want = n * n * sx * sy;
  let best = Infinity, out: [number, number] = [n, n];
  for (let a = 3; a <= 9; a++) for (let b = 3; b <= 9; b++) {
    const nx = 1 << a, ny = 1 << b;
    const score = Math.abs(Math.log((sx / nx) / (sy / ny))) + 0.5 * Math.abs(Math.log2(nx * ny / want));
    if (score < best - 1e-9) { best = score; out = [nx, ny]; }
  }
  return out;
}

export class GpuFluid {
  declare device: GPUDevice;
  declare n: number;
  declare nx: number; declare ny: number; declare sx: number; declare sy: number; declare sym: number; declare gam: number;
  declare metric: SurfaceFlow | null; declare kmx: number; declare chartPipe: GPUComputePipeline; declare chartGroup: GPUBindGroup;
  declare cfl: number; declare nu: number; declare mu: number; declare uCap: number; declare wCap: number;
  declare phaseRate: number; declare rng: () => number;
  declare shells: number[];
  declare bands: { k: number, modes: { idx: number, cidx: number, k: number, phase: number }[], norm: number }[];
  declare cap: number;
  declare buf: Record<string, GPUBuffer>;
  declare pipe: Record<string, GPUComputePipeline>;
  declare group: GPUBindGroup;
  declare params: ArrayBuffer;
  declare vort: { x0: number, y0: number, target: number, rate: number, sigma: number, direct: boolean }[];
  declare maxSub: number; declare subCap: number; declare umaxHint: number | null; declare nEnc: number;
  declare unlimited: number;   // > 0 (src/render.ts): the substep cap, with no GPU time limit
  declare subMs: number; declare ts: { q: GPUQuerySet, res: GPUBuffer, ring: { b: GPUBuffer, busy: boolean }[], pend: { b: GPUBuffer, busy: boolean, n: number } | null } | null;

  constructor(device: GPUDevice, opts: any = {}) {
    this.device = device;
    const n = (this.n = opts.n || 64);
    if (!pow2(n)) throw new Error('GpuFluid: n must be a power of 2 in 8..512');
    const nx = this.nx = opts.nx ?? n, ny = this.ny = opts.ny ?? n;
    this.sx = opts.sx ?? 1; this.sy = opts.sy ?? 1; this.sym = opts.sym ?? 0; this.gam = opts.gam ?? 0;
    this.metric = opts.metric ?? null;
    if (Math.abs(this.gam) < 1e-12) this.gam = 0;
    if (this.sym && this.gam) throw new Error('GpuFluid: a cover has no shear');
    // largest kept |k| on a sheared lattice: a corner of the kept index box
    const ix = Math.floor(nx / 3), iy = Math.floor(ny / 3);
    this.kmx = this.gam ? Math.max(...[1, -1].map((g) => Math.hypot(ix / this.sx - g * this.gam * iy / this.sy, iy / this.sy))) : 0;
    if (!pow2(nx) || !pow2(ny)) throw new Error('GpuFluid: nx, ny must be powers of 2 in 8..512');
    if (this.sym && !(ny >= 8)) throw new Error('GpuFluid: a cover needs ny ≥ 8');
    this.cfl = opts.cfl ?? 0.5; this.nu = opts.nu ?? 4e-3; this.mu = opts.mu ?? 0.2;
    this.uCap = opts.uCap ?? 1.2; this.wCap = opts.wCap ?? 5.0; this.phaseRate = opts.phaseRate ?? 1.2;
    this.rng = opts.rng || Math.random;
    this.maxSub = opts.maxSub ?? maxSubFor(Math.sqrt(nx * ny / (this.sx * this.sy))); this.umaxHint = null; this.nEnc = this.maxSub; this.subMs = 0; this.unlimited = 0;
    // timed (the app): the cap starts at 16 and follows the measured cost per substep; untimed: 16. Tests that
    // pass opts.maxSub get that cap with no time limit.
    this.ts = opts.maxSub === undefined && device.features.has('timestamp-query') ? {
      q: device.createQuerySet({ type: 'timestamp', count: 2 }),
      res: device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
      ring: [0, 1, 2].map(() => ({ b: device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false })),
      pend: null } : null;
    this.subCap = opts.maxSub !== undefined ? this.maxSub : Math.min(16, this.maxSub);
    // forcing modes per band: half an elliptic annulus of width 1 (index space), radius ≤ n/3 + 1
    this.cap = Math.ceil(1.3 * Math.PI * (n / 3 + 2) * Math.max(1, this.sx * this.sy)) + 32;
    const N2 = nx * ny, NM = Math.max(nx, ny), S = GPUBufferUsage.STORAGE, CS = GPUBufferUsage.COPY_SRC, CD = GPUBufferUsage.COPY_DST;
    const mk = (size, usage = S | CS | CD) => device.createBuffer({ size, usage });
    this.buf = {
      S: mk((this.metric ? 10 : 6) * N2 * 8), part: mk((ny + 4 * nx) * 4), tw: mk(NM / 2 * 8), modes: mk(6 * this.cap * 16), ctrl: mk(64), vel: mk(N2 * 16),
      P: mk(80, GPUBufferUsage.UNIFORM | CD), V: mk(64, GPUBufferUsage.UNIFORM | CD),
    };
    const tw = new Float32Array(NM);
    for (let k = 0; k < NM / 2; k++) { tw[2 * k] = Math.cos(2 * Math.PI * k / NM); tw[2 * k + 1] = Math.sin(2 * Math.PI * k / NM); }
    device.queue.writeBuffer(this.buf.tw, 0, tw);
    const names = ['S', 'part', 'tw', 'modes', 'ctrl', 'vel', 'P', 'V'];
    const layout = device.createBindGroupLayout({ entries: names.map((nm, i) => ({
      binding: i, visibility: GPUShaderStage.COMPUTE,
      buffer: { type: nm === 'P' || nm === 'V' ? 'uniform' : nm === 'tw' ? 'read-only-storage' : 'storage' } as GPUBufferBindingLayout })) });
    this.group = device.createBindGroup({ layout, entries: names.map((nm, i) => ({ binding: i, resource: { buffer: this.buf[nm] } })) });
    const module = device.createShaderModule({ code: WGSL });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.pipe = {};
    const M = this.metric;
    for (const e of M ? [...ENTRIES, ...METRIC_ENTRIES] : ENTRIES)
      this.pipe[e] = device.createComputePipeline({ layout: pl, compute: { module, entryPoint: e, constants: {
        NX: nx, NY: ny, LX: Math.log2(nx), LY: Math.log2(ny), HX: nx / 2, HY: ny / 2, NM, HM: NM / 2, NN: N2,
        SX: this.sx, SY: this.sy, SYM: this.sym, ...(this.gam ? { GAM: this.gam, KMX: this.kmx } : {}), ...(M ? { NUC: M.nuc } : {}) } } });
    if (M) {
      if (M.coef.length !== 8 * N2 || M.table.length !== 8 * M.mx * M.my) throw new Error('GpuFluid: surface flow tables do not fit the grid');
      device.queue.writeBuffer(this.buf.S, 6 * N2 * 8, M.coef);
      this.buf.cmap = mk(M.table.byteLength); this.buf.cvel = mk(M.mx * M.my * 16);
      device.queue.writeBuffer(this.buf.cmap, 0, M.table);
      this.chartPipe = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: CHART_WGSL }),
        entryPoint: 'chart', constants: { NX: nx, NY: ny, MN: M.mx * M.my } } });
      this.chartGroup = device.createBindGroup({ layout: this.chartPipe.getBindGroupLayout(0), entries: ['vel', 'cmap', 'cvel'].map((nm, i) =>
        ({ binding: i, resource: { buffer: this.buf[nm] } })) });
    }
    this.params = new ArrayBuffer(80);
    this.vort = [];
    this.bands = null;
    this.shells = (opts.shells || [2, 3, 5, 7, 10, 14]).slice();
    this.setShells(this.shells, true);
  }

  get shape(): FlowShape { return { nx: this.nx, ny: this.ny, sx: this.sx, sy: this.sy, sym: this.sym, gam: this.gam }; }
  // what the chemistry reads: the flow's own grid, or a surface flow resampled onto the chart's cover
  get outBuf(): GPUBuffer { return this.metric ? this.buf.cvel : this.buf.vel; }
  get ox() { return this.metric ? this.metric.mx : this.nx; }
  get oy() { return this.metric ? this.metric.my : this.ny; }
  // ---- state, as SpectralFluid ----
  // Retune only changed bands; the other bands' modes (and their GPU-side phases) are left alone
  setShells(shells, force = false) {
    if (!force && this.bands && shells.length === this.shells.length && shells.every((k, i) => k === this.shells[i])) return;
    const { nx, ny, sx, sy, gam } = this, old = this.bands;
    this.shells = shells.slice();
    this.bands = shells.map((kb, b) => {
      if (!force && old?.[b]?.k === kb) return old[b];
      const modes = [];
      // index (i, j) has wavenumber (i/sx − gam·j/sy, j/sy); the square (sx = sy = 1) keeps the original mode order
      const my = Math.ceil((kb + 1) * sy), mx = Math.ceil((kb + 1) * sx + Math.abs(gam) * my * sx / sy);
      for (let j = 0; j <= my; j++)
        for (let i = -mx; i <= mx; i++) {
          if (j === 0 && i <= 0) continue;
          if (2 * Math.abs(i) >= nx || 2 * j >= ny) continue;
          const k = Math.hypot(i / sx - gam * j / sy, j / sy);
          if (k < kb - 0.5 || k >= kb + 0.5) continue;
          modes.push({ idx: ((j + ny) % ny) * nx + ((i + nx) % nx), cidx: ((-j + ny) % ny) * nx + ((-i + nx) % nx), k, phase: this.rng() * 2 * Math.PI });
        }
      if (modes.length > this.cap) throw new Error('GpuFluid: too many forcing modes in shell ' + kb);
      this.writeBand(b, modes);
      return { k: kb, modes, norm: modes.length ? 1 / Math.sqrt(modes.length) : 0 };
    });
    this.device.queue.writeBuffer(this.buf.S, 5 * nx * ny * 8, new Float32Array(2 * nx * ny));   // F̂: modes that left a shell stop forcing
    this.setCtrl({ hasPrev: 0 });
  }
  writeBand(b, modes) {
    const a = new ArrayBuffer(this.cap * 16), u = new Uint32Array(a), f = new Float32Array(a);
    for (let m = 0; m < this.cap; m++) {
      const md = modes[m];
      u[4 * m] = md ? md.idx : NOIDX; u[4 * m + 1] = md ? md.cidx : NOIDX; u[4 * m + 2] = b; f[4 * m + 3] = md ? md.phase : 0;
    }
    this.device.queue.writeBuffer(this.buf.modes, b * this.cap * 16, a);
  }
  // scramble the phases of one band (a bass hit: new eddy configuration)
  kickBand(b) {
    for (const m of this.bands[b].modes) m.phase = this.rng() * 2 * Math.PI;
    this.writeBand(b, this.bands[b].modes);
  }
  reset() {
    this.device.queue.writeBuffer(this.buf.S, 0, new Float32Array(4 * this.nx * this.ny));   // ω̂ and the AB2 history
    this.setCtrl({ hasPrev: 0, umax: 0, urms: 0 });
  }
  setCtrl(o) {
    const q = this.device.queue;
    for (const k in o) q.writeBuffer(this.buf.ctrl, 4 * CTRL[k], CTRL_U32.has(k) ? new Uint32Array([o[k]]) : new Float32Array([o[k]]));
  }
  // jog wheels: relax ω at (x0, y0) toward target by the fraction rate this frame, through a Gaussian of width
  // sigma (SpectralFluid.addVortex with wpk = (target − ω(x0, y0))·rate); applied by the next advance()
  addVortexRelax(x0, y0, target, rate, sigma) { this.pushVortex(x0, y0, target, rate, sigma, false); }
  // SpectralFluid.addVortex: a Gaussian vortex of peak vorticity wpk at (x0, y0); applied by the next advance()
  addVortex(x0, y0, wpk, sigma) { this.pushVortex(x0, y0, wpk, 1, sigma, true); }
  // A surface flow takes (x0, y0) as 2π × fractions of the chart's cover, and ω in surface terms: q = ω/β there,
  // and the Gaussian's width in chart coordinates is σ·√β
  pushVortex(x0, y0, target, rate, sigma, direct) {
    if (this.vort.length >= 2) return;
    if (this.metric) {
      const q = this.metric.toIndex(x0 / (2 * Math.PI), y0 / (2 * Math.PI));
      x0 = 2 * Math.PI * (q.a - Math.floor(q.a)); y0 = 2 * Math.PI * (q.b - Math.floor(q.b));
      target /= q.beta; sigma *= Math.sqrt(q.beta);
    }
    this.vort.push({ x0, y0, target, rate, sigma, direct });
  }

  // GPU time limit: map the timestamps of the last timed frame (call after its submit); the cost per encoded
  // substep (smoothed) sets the cap to what fits in FLOW_GPU_MS, never below 16 or above maxSub
  afterSubmit() {
    const ts = this.ts, r = ts?.pend; if (!r) return;
    ts.pend = null;
    r.b.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(r.b.getMappedRange()), ms = Number(t[1] - t[0]) / 1e6;
      r.b.unmap(); r.busy = false;
      if (!(ms > 0 && ms < 1000) || r.n < 4) return;   // skip bogus stamps and near-idle frames (overhead dominates)
      const per = ms / r.n;
      this.subMs = this.subMs ? this.subMs + (per - this.subMs) * 0.2 : per;
      this.subCap = Math.max(16, Math.min(this.maxSub, FLOW_GPU_MS / this.subMs));
    }).catch(() => { r.busy = false; });
  }
  // substeps to encode this frame: the cap, or (given a recent umax read back by FluidLink) what the CFL rule is
  // expected to need plus a margin, so idle substeps don't cost dispatches
  encodeCount(T: number) {
    const cap = this.unlimited && this.umaxHint !== null ? this.unlimited : Math.min(this.maxSub, Math.floor(this.subCap));
    if (this.umaxHint === null) return cap;
    const kmax = this.kmx || (this.nx === this.ny && this.sx === 1 && this.sy === 1 ? Math.SQRT2 * Math.floor(this.nx / 3)
      : Math.hypot(Math.floor(this.nx / 3) / this.sx, Math.floor(this.ny / 3) / this.sy)), safe = this.cfl / (Math.max(1.3 * this.umaxHint, 1e-3) * kmax);
    const need = Math.ceil(T / safe);
    return Math.max(1, Math.min(cap, need + Math.max(2, Math.ceil(need / 4))));
  }

  // ---- one frame: advance by fluid time T (substeps as SpectralFluid.advance), then synthesize vel ----
  // amps[b] in [0, ~1]; gain scales overall forcing. Encodes into `enc` if given (caller submits), else submits.
  advance(T, amps, gain, enc?: GPUCommandEncoder) {
    const dev = this.device, nx = this.nx, ny = this.ny, N2 = nx * ny, own = !enc;
    // a cover's projection keeps 1/order of random forcing's energy: restore its amplitude
    const order = this.sym === 1 ? 2 : this.sym === 2 ? 4 : 1, comp = Math.sqrt(order);
    const pairs = Math.ceil((ny / 2 + 1) * nx / 64);
    enc = enc || dev.createCommandEncoder();
    const f = new Float32Array(this.params), u = new Uint32Array(this.params);
    for (let b = 0; b < 8; b++) f[b] = b < this.bands.length ? (amps[b] || 0) * gain * this.bands[b].norm * N2 * comp : 0;
    f[8] = T; u[9] = (this.rng() * 4294967296) >>> 0; f[10] = this.nu; f[11] = this.mu; f[12] = this.uCap; f[13] = this.wCap;
    f[14] = this.cfl; f[15] = this.phaseRate; u[16] = 6 * this.cap;
    const nEnc = this.nEnc = T > 0 ? this.encodeCount(T) : 0; u[17] = nEnc;
    dev.queue.writeBuffer(this.buf.P, 0, this.params);
    const r = this.ts && nEnc > 0 && !this.ts.pend ? this.ts.ring.find((x) => !x.busy) : null;
    const pass = enc.beginComputePass(r ? { timestampWrites: { querySet: this.ts.q, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
    pass.setBindGroup(0, this.group);
    if (this.vort.length) {
      const v = new Float32Array(16);
      this.vort.forEach((o, j) => { v.set([o.x0, o.y0, o.target, o.rate, o.sigma, 0, o.direct ? 1 : 0, 0], 8 * j); });
      v[5] = this.vort.length;
      dev.queue.writeBuffer(this.buf.V, 0, v);
      pass.setPipeline(this.pipe.vortex); pass.dispatchWorkgroups(Math.ceil(N2 / 64));
      if (this.sym) { pass.setPipeline(this.pipe.project); pass.dispatchWorkgroups(pairs); }
      this.vort = [];
    }
    if (T > 0) {
      pass.setPipeline(this.pipe.frame); pass.dispatchWorkgroups(1);
      for (let s = 0; s < nEnc; s++) {
        pass.setPipeline(this.pipe.force); pass.dispatchWorkgroups(1);
        pass.setPipeline(this.metric ? this.pipe.rowsInvM : this.pipe.rowsInv); pass.dispatchWorkgroups(ny);
        pass.setPipeline(this.metric ? this.pipe.colsMidM : this.pipe.colsMid); pass.dispatchWorkgroups(nx);
        pass.setPipeline(this.pipe.rowsFwd); pass.dispatchWorkgroups(ny);
        if (this.sym) { pass.setPipeline(this.pipe.projectSub); pass.dispatchWorkgroups(pairs); }
      }
    }
    pass.setPipeline(this.pipe.rowsSyn); pass.dispatchWorkgroups(ny);
    pass.setPipeline(this.pipe.colsSyn); pass.dispatchWorkgroups(nx);
    pass.setPipeline(this.pipe.statsSyn); pass.dispatchWorkgroups(1);
    if (this.metric) {
      pass.setBindGroup(0, this.chartGroup); pass.setPipeline(this.chartPipe);
      pass.dispatchWorkgroups(Math.ceil(this.metric.mx * this.metric.my / 64));
    }
    pass.end();
    if (r) {
      enc.resolveQuerySet(this.ts.q, 0, 2, this.ts.res, 0); enc.copyBufferToBuffer(this.ts.res, 0, r.b, 0, 16);
      r.busy = true; this.ts.pend = Object.assign(r, { n: nEnc });
    }
    if (own) { dev.queue.submit([enc.finish()]); this.afterSubmit(); }
  }

  // ---- readback (tests, the readout) ----
  async read(name, bytes?: number, offset = 0) {
    const size = bytes ?? this.buf[name].size, dev = this.device;
    const st = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(this.buf[name], offset, st, 0, size); dev.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ);
    const out = st.getMappedRange().slice(0); st.unmap(); st.destroy();
    return out;
  }
  async stats() {
    const a = await this.read('ctrl'), f = new Float32Array(a), u = new Uint32Array(a), o: any = {};
    for (const k in CTRL) o[k] = CTRL_U32.has(k) ? u[CTRL[k]] : f[CTRL[k]];
    return o;   // urms/wrms: last substep (as SpectralFluid after advance), synU/synW: after synthesize
  }
  async omegaHat() {
    const N2 = this.nx * this.ny, f = new Float32Array(await this.read('S', N2 * 8)), re = new Float64Array(N2), im = new Float64Array(N2);
    for (let i = 0; i < N2; i++) { re[i] = f[2 * i]; im[i] = f[2 * i + 1]; }
    return { re, im };
  }
  async velocity() { return new Float32Array(await this.read('vel')); }
  async chartVelocity() { return new Float32Array(await this.read('cvel')); }
  // tests: set ω̂ (and clear the AB2 history), and copy a SpectralFluid's forcing phases (same mode order)
  setOmegaHat(re, im) {
    const N2 = this.nx * this.ny, f = new Float32Array(2 * N2);
    for (let i = 0; i < N2; i++) { f[2 * i] = re[i]; f[2 * i + 1] = im[i]; }
    this.device.queue.writeBuffer(this.buf.S, 0, f);
    this.device.queue.writeBuffer(this.buf.S, N2 * 8, new Float32Array(2 * N2));   // AB2 history
    this.setCtrl({ hasPrev: 0 });
  }
  copyPhases(cpuBands) {
    cpuBands.forEach((cb, b) => {
      const mine = this.bands[b];
      if (cb.modes.length !== mine.modes.length) throw new Error('band ' + b + ': different mode lists');
      cb.modes.forEach((m, j) => { mine.modes[j].phase = m.phase; });
      this.writeBand(b, mine.modes);
    });
  }
}
