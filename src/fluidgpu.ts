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
// One row or column per workgroup (N/2 threads, radix-2 in workgroup memory, twiddles from float64), so N can be
// any power of two up to 512. The jog-wheel vortex (SpectralFluid.addVortex at the point where it reads ω) runs
// on the GPU too, since it reads ω from the last synthesized field.
// ---------------------------------------------------------------------------

const WGSL = /* wgsl */ `
override N: u32 = 64u;
override LOG: u32 = 6u;
override HALF: u32 = N / 2u;
override NN: u32 = N * N;

struct Mode { idx: u32, cidx: u32, band: u32, phase: f32 }
struct Ctrl { umax: f32, lastDt: f32, hasPrev: u32, sub: u32, nsub: u32, dt: f32, stop: u32, act: u32,
              c1: f32, c0: f32, urms: f32, wrms: f32, synU: f32, synW: f32, steps: u32, resets: u32 }
struct Params { amps0: vec4f, amps1: vec4f, T: f32, seed: u32, nu: f32, mu: f32,
                uCap: f32, wCap: f32, cfl: f32, phaseRate: f32, nModes: u32, maxSub: u32, p1: u32, p2: u32 }

// the six spectral arrays in one buffer (WebGPU guarantees only 8 storage buffers per stage): ω̂ (unnormalized
// forward FFT, as the CPU) at 0, the previous RHS (AB2) at NN, work arrays A, B, C at 2NN..4NN, the forcing
// spectrum F̂ (nonzero at the shell modes) at 5NN
@group(0) @binding(0) var<storage, read_write> S: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> part: array<f32>;     // per row/column partial sums, 5N
@group(0) @binding(2) var<storage, read> tw: array<vec2f>;           // e^{2πik/N}, k < N/2
@group(0) @binding(3) var<storage, read_write> modes: array<Mode>;
@group(0) @binding(4) var<storage, read_write> ctrl: Ctrl;
@group(0) @binding(5) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(6) var<uniform> P: Params;
@group(0) @binding(7) var<uniform> V: array<vec4f, 4>;              // vortices: (x0, y0, target, rate), (σ, count, direct, ·) ×2

var<workgroup> sa: array<vec2f, N>;
var<workgroup> sb: array<vec2f, N>;
var<workgroup> r0: array<f32, HALF>;
var<workgroup> r1: array<f32, HALF>;
var<workgroup> r2: array<f32, HALF>;
var<workgroup> wAct: u32;
var<workgroup> wSub: u32;
var<workgroup> wDt: f32;

fn kof(i: u32) -> f32 { return select(f32(i) - f32(N), f32(i), i < N / 2u); }
fn rev(i: u32) -> u32 { return reverseBits(i) >> (32u - LOG); }
fn bad(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }   // inf or NaN, without fast-math traps

// radix-2 FFT of the line(s) in sa (and sb), input in bit-reversed order; dir = −1 forward, +1 inverse (unscaled)
fn fft(t: u32, dir: f32, both: bool) {
  var size = 2u;
  loop {
    if (size > N) { break; }
    let half = size >> 1u;
    let j = t % half;
    let i0 = (t / half) * size + j;
    let i1 = i0 + half;
    let w0 = tw[j * (N / size)];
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
// tree reductions over the workgroup (r0, r1: sums; r2: max)
fn reduce3(t: u32) {
  var s = HALF / 2u;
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
  let kmax = sqrt(2.0) * floor(f32(N) / 3.0);
  let safe = P.cfl / (max(1.3 * ctrl.umax, 1e-3) * kmax);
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

@compute @workgroup_size(HALF) fn rowsInv(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  if (!activeNow(t)) { return; }
  let y = g.x; let ky = kof(y);
  var z = 0.0;
  for (var e = 0u; e < 2u; e++) {
    let x = t + e * HALF; let w = S[y * N + x];
    let kx = kof(x); let k2 = kx * kx + ky * ky;
    let q = select(0.0, 1.0 / k2, k2 > 0.0);
    let pr = w.x * q; let pi = w.y * q;
    let r = rev(x);
    sa[r] = vec2f(pr * kx - pi * ky, pr * ky + pi * kx);
    sb[r] = vec2f(-w.y * kx - w.x * ky, w.x * kx - w.y * ky);
    z += dot(w, w);
  }
  r0[t] = z; r1[t] = 0.0; r2[t] = 0.0;
  workgroupBarrier();
  reduce3(t);
  if (t == 0u) { part[y] = r0[0]; }
  fft(t, 1.0, true);
  for (var e = 0u; e < 2u; e++) { let x = t + e * HALF; S[2u * NN + y * N + x] = sa[x]; S[3u * NN + y * N + x] = sb[x]; }
}

@compute @workgroup_size(HALF) fn colsMid(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  if (!activeNow(t)) { return; }
  let x = g.x;
  for (var e = 0u; e < 2u; e++) { let y = t + e * HALF; let r = rev(y); sa[r] = S[2u * NN + y * N + x]; sb[r] = S[3u * NN + y * N + x]; }
  workgroupBarrier();
  fft(t, 1.0, true);
  let sc = 1.0 / f32(N * N);
  var su = 0.0; var mx = 0.0; var cv: array<f32, 2>;
  for (var e = 0u; e < 2u; e++) {
    let y = t + e * HALF; let u = sa[y] * sc; let w = sb[y] * sc;
    cv[e] = u.x * w.x + u.y * w.y;
    let s2 = dot(u, u); su += s2; mx = max(mx, s2);
  }
  r0[t] = su; r1[t] = 0.0; r2[t] = mx;
  workgroupBarrier();
  for (var e = 0u; e < 2u; e++) { sa[rev(t + e * HALF)] = vec2f(cv[e], 0.0); }
  reduce3(t);
  if (t == 0u) { part[N + x] = r0[0]; part[2u * N + x] = r2[0]; }
  fft(t, -1.0, false);
  for (var e = 0u; e < 2u; e++) { let y = t + e * HALF; S[4u * NN + y * N + x] = sa[y]; }
}

@compute @workgroup_size(HALF) fn rowsFwd(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  if (!activeNow(t)) { return; }
  let y = g.x; let ky = kof(y);
  for (var e = 0u; e < 2u; e++) { let x = t + e * HALF; sa[rev(x)] = S[4u * NN + y * N + x]; }
  r0[t] = part[t] + part[t + HALF];
  r1[t] = part[N + t] + part[N + t + HALF];
  r2[t] = max(part[2u * N + t], part[2u * N + t + HALF]);
  workgroupBarrier();
  fft(t, -1.0, false);
  reduce3(t);
  let N2 = f32(N * N);
  let urms = sqrt(r1[0] / N2); let umax = sqrt(r2[0]); let wrms = sqrt(r0[0]) / N2;
  let muE = P.mu * (1.0 + 6.0 * max(0.0, urms / P.uCap - 1.0) + 8.0 * max(0.0, wrms / P.wCap - 1.0));
  let blow = bad(urms) || !(urms < 25.0);
  let dt = ctrl.dt; let c1 = ctrl.c1; let c0 = ctrl.c0;
  let kc = f32(N) / 3.0;
  for (var e = 0u; e < 2u; e++) {
    let x = t + e * HALF; let i = y * N + x;
    let kx = kof(x); let k2 = kx * kx + ky * ky;
    var r = select(vec2f(0.0), -sa[x], abs(kx) < kc && abs(ky) < kc) + S[5u * NN + i];
    let L = 1.0 + dt * (P.nu * k2 + muE);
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
      if (umax * sqrt(2.0) * floor(f32(N) / 3.0) * dt > 1.5 * P.cfl) { ctrl.stop = 1u; }
    }
  }
}

// ---- synthesize: vel = (u, v, ω, 0) ----
@compute @workgroup_size(HALF) fn rowsSyn(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  let y = g.x; let ky = kof(y);
  for (var e = 0u; e < 2u; e++) {
    let x = t + e * HALF; let w = S[y * N + x];
    let kx = kof(x); let k2 = kx * kx + ky * ky;
    let q = select(0.0, 1.0 / k2, k2 > 0.0);
    let pr = w.x * q; let pi = w.y * q;
    let r = rev(x);
    sa[r] = vec2f(pr * kx - pi * ky, pr * ky + pi * kx);
    sb[r] = w;
  }
  workgroupBarrier();
  fft(t, 1.0, true);
  for (var e = 0u; e < 2u; e++) { let x = t + e * HALF; S[2u * NN + y * N + x] = sa[x]; S[3u * NN + y * N + x] = sb[x]; }
}
@compute @workgroup_size(HALF) fn colsSyn(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) t: u32) {
  let x = g.x;
  for (var e = 0u; e < 2u; e++) { let y = t + e * HALF; let r = rev(y); sa[r] = S[2u * NN + y * N + x]; sb[r] = S[3u * NN + y * N + x]; }
  workgroupBarrier();
  fft(t, 1.0, true);
  let sc = 1.0 / f32(N * N);
  var su = 0.0; var sw = 0.0;
  for (var e = 0u; e < 2u; e++) {
    let y = t + e * HALF; let u = sa[y] * sc; let w = sb[y].x * sc;
    vel[y * N + x] = vec4f(u.x, u.y, w, 0.0);
    su += dot(u, u); sw += w * w;
  }
  r0[t] = su; r1[t] = sw; r2[t] = 0.0;
  workgroupBarrier();
  reduce3(t);
  if (t == 0u) { part[3u * N + x] = r0[0]; part[4u * N + x] = r1[0]; }
}
@compute @workgroup_size(HALF) fn statsSyn(@builtin(local_invocation_index) t: u32) {
  r0[t] = part[3u * N + t] + part[3u * N + t + HALF];
  r1[t] = part[4u * N + t] + part[4u * N + t + HALF];
  r2[t] = 0.0;
  workgroupBarrier();
  reduce3(t);
  if (t == 0u) { let N2 = f32(N * N); ctrl.synU = sqrt(r0[0] / N2); ctrl.synW = sqrt(r1[0] / N2); }
}

// ---- jog-wheel vortices: ω̂ += Σ_j wpk_j·2πσ²·N²/(4π²)·exp(−σ²|k|²/2 − i k·x0_j), wpk_j = (target_j − ω(x0_j))·rate_j,
// or wpk_j = target_j when the vortex is direct (SpectralFluid.addVortex)
@compute @workgroup_size(64) fn vortex(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N * N) { return; }
  let h = 6.283185307 / f32(N);
  let cnt = u32(V[1].y);
  let x = i % N; let y = i / N;
  let kx = kof(x); let ky = kof(y); let k2 = kx * kx + ky * ky;
  let kc = f32(N) / 3.0;
  var dw = vec2f(0.0); var up = 0.0;
  for (var j = 0u; j < cnt; j++) {
    let a = V[2u * j]; let sg = V[2u * j + 1u].x;
    let ix = u32(round(a.x / h)) % N; let iy = u32(round(a.y / h)) % N;
    let wpk = select((a.z - vel[iy * N + ix].z) * a.w, a.z, V[2u * j + 1u].z > 0.5);
    up += 0.64 * abs(wpk) * sg;
    let am = wpk * sg * sg * f32(N * N) / 6.283185307 * exp(-0.5 * sg * sg * k2);
    let ph = -(kx * a.x + ky * a.y);
    dw += am * vec2f(cos(ph), sin(ph));
  }
  if (i == 0u) { ctrl.umax = ctrl.umax + up; return; }
  if (abs(kx) < kc && abs(ky) < kc) { S[i] = S[i] + dw; }
}
`;

const ENTRIES = ['frame', 'force', 'rowsInv', 'colsMid', 'rowsFwd', 'rowsSyn', 'colsSyn', 'statsSyn', 'vortex'];
const CTRL = { umax: 0, lastDt: 1, hasPrev: 2, sub: 3, nsub: 4, dt: 5, stop: 6, act: 7, c1: 8, c0: 9, urms: 10, wrms: 11,
  synU: 12, synW: 13, steps: 14, resets: 15 };
const CTRL_U32 = new Set(['hasPrev', 'sub', 'nsub', 'stop', 'act', 'steps', 'resets']);
const NOIDX = 0xffffffff;
// substep cap: 16 at 64², growing with N so a finer grid (smaller CFL step) still keeps up with real time
export const maxSubFor = (n: number) => Math.max(16, 16 * n / 64);
// GPU time limit for one frame of the flow (ms, timed with timestamp queries): above 16 substeps the cap is
// whatever fits in it. Without timestamp queries the cap stays at 16 (the solver's original rule).
export const FLOW_GPU_MS = 8;

export class GpuFluid {
  declare device: GPUDevice;
  declare n: number;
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
  declare subMs: number; declare ts: { q: GPUQuerySet, res: GPUBuffer, ring: { b: GPUBuffer, busy: boolean }[], pend: { b: GPUBuffer, busy: boolean, n: number } | null } | null;

  constructor(device: GPUDevice, opts: any = {}) {
    this.device = device;
    const n = (this.n = opts.n || 64);
    if (!(n >= 8 && n <= 512 && (n & (n - 1)) === 0)) throw new Error('GpuFluid: n must be a power of 2 in 8..512');
    this.cfl = opts.cfl ?? 0.5; this.nu = opts.nu ?? 4e-3; this.mu = opts.mu ?? 0.2;
    this.uCap = opts.uCap ?? 1.2; this.wCap = opts.wCap ?? 5.0; this.phaseRate = opts.phaseRate ?? 1.2;
    this.rng = opts.rng || Math.random;
    this.maxSub = opts.maxSub ?? maxSubFor(n); this.umaxHint = null; this.nEnc = this.maxSub; this.subMs = 0;
    // timed (the app): the cap starts at 16 and follows the measured cost per substep; untimed: 16. Tests that
    // pass opts.maxSub get that cap with no time limit.
    this.ts = opts.maxSub === undefined && device.features.has('timestamp-query') ? {
      q: device.createQuerySet({ type: 'timestamp', count: 2 }),
      res: device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
      ring: [0, 1, 2].map(() => ({ b: device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false })),
      pend: null } : null;
    this.subCap = opts.maxSub !== undefined ? this.maxSub : Math.min(16, this.maxSub);
    this.cap = Math.ceil(Math.PI * (n / 3 + 2)) + 16;   // forcing modes per band: a half annulus of width 1, radius ≤ n/3 + 1
    const N2 = n * n, S = GPUBufferUsage.STORAGE, CS = GPUBufferUsage.COPY_SRC, CD = GPUBufferUsage.COPY_DST;
    const mk = (size, usage = S | CS | CD) => device.createBuffer({ size, usage });
    this.buf = {
      S: mk(6 * N2 * 8), part: mk(5 * n * 4), tw: mk(n / 2 * 8), modes: mk(6 * this.cap * 16), ctrl: mk(64), vel: mk(N2 * 16),
      P: mk(80, GPUBufferUsage.UNIFORM | CD), V: mk(64, GPUBufferUsage.UNIFORM | CD),
    };
    const tw = new Float32Array(n);
    for (let k = 0; k < n / 2; k++) { tw[2 * k] = Math.cos(2 * Math.PI * k / n); tw[2 * k + 1] = Math.sin(2 * Math.PI * k / n); }
    device.queue.writeBuffer(this.buf.tw, 0, tw);
    const names = ['S', 'part', 'tw', 'modes', 'ctrl', 'vel', 'P', 'V'];
    const layout = device.createBindGroupLayout({ entries: names.map((nm, i) => ({
      binding: i, visibility: GPUShaderStage.COMPUTE,
      buffer: { type: nm === 'P' || nm === 'V' ? 'uniform' : nm === 'tw' ? 'read-only-storage' : 'storage' } as GPUBufferBindingLayout })) });
    this.group = device.createBindGroup({ layout, entries: names.map((nm, i) => ({ binding: i, resource: { buffer: this.buf[nm] } })) });
    const module = device.createShaderModule({ code: WGSL });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.pipe = {};
    for (const e of ENTRIES)
      this.pipe[e] = device.createComputePipeline({ layout: pl, compute: { module, entryPoint: e, constants: { N: n, LOG: Math.log2(n) } } });
    this.params = new ArrayBuffer(80);
    this.vort = [];
    this.bands = null;
    this.shells = (opts.shells || [2, 3, 5, 7, 10, 14]).slice();
    this.setShells(this.shells, true);
  }

  // ---- state, as SpectralFluid ----
  // Retune only changed bands; the other bands' modes (and their GPU-side phases) are left alone
  setShells(shells, force = false) {
    if (!force && this.bands && shells.length === this.shells.length && shells.every((k, i) => k === this.shells[i])) return;
    const n = this.n, old = this.bands;
    this.shells = shells.slice();
    this.bands = shells.map((kb, b) => {
      if (!force && old?.[b]?.k === kb) return old[b];
      const modes = [];
      for (let ky = 0; ky <= Math.ceil(kb + 1); ky++)
        for (let kx = -Math.ceil(kb + 1); kx <= Math.ceil(kb + 1); kx++) {
          if (ky === 0 && kx <= 0) continue;
          const k = Math.hypot(kx, ky);
          if (k < kb - 0.5 || k >= kb + 0.5) continue;
          modes.push({ idx: ((ky + n) % n) * n + ((kx + n) % n), cidx: ((-ky + n) % n) * n + ((-kx + n) % n), k, phase: this.rng() * 2 * Math.PI });
        }
      if (modes.length > this.cap) throw new Error('GpuFluid: too many forcing modes in shell ' + kb);
      this.writeBand(b, modes);
      return { k: kb, modes, norm: 1 / Math.sqrt(modes.length) };
    });
    this.device.queue.writeBuffer(this.buf.S, 5 * n * n * 8, new Float32Array(2 * n * n));   // F̂: modes that left a shell stop forcing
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
    this.device.queue.writeBuffer(this.buf.S, 0, new Float32Array(4 * this.n * this.n));   // ω̂ and the AB2 history
    this.setCtrl({ hasPrev: 0, umax: 0, urms: 0 });
  }
  setCtrl(o) {
    const q = this.device.queue;
    for (const k in o) q.writeBuffer(this.buf.ctrl, 4 * CTRL[k], CTRL_U32.has(k) ? new Uint32Array([o[k]]) : new Float32Array([o[k]]));
  }
  // jog wheels: relax ω at (x0, y0) toward target by the fraction rate this frame, through a Gaussian of width
  // sigma (SpectralFluid.addVortex with wpk = (target − ω(x0, y0))·rate); applied by the next advance()
  addVortexRelax(x0, y0, target, rate, sigma) { if (this.vort.length < 2) this.vort.push({ x0, y0, target, rate, sigma, direct: false }); }
  // SpectralFluid.addVortex: a Gaussian vortex of peak vorticity wpk at (x0, y0); applied by the next advance()
  addVortex(x0, y0, wpk, sigma) { if (this.vort.length < 2) this.vort.push({ x0, y0, target: wpk, rate: 1, sigma, direct: true }); }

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
    const cap = Math.min(this.maxSub, Math.floor(this.subCap));
    if (this.umaxHint === null) return cap;
    const kmax = Math.SQRT2 * Math.floor(this.n / 3), safe = this.cfl / (Math.max(1.3 * this.umaxHint, 1e-3) * kmax);
    const need = Math.ceil(T / safe);
    return Math.max(1, Math.min(cap, need + Math.max(2, Math.ceil(need / 4))));
  }

  // ---- one frame: advance by fluid time T (substeps as SpectralFluid.advance), then synthesize vel ----
  // amps[b] in [0, ~1]; gain scales overall forcing. Encodes into `enc` if given (caller submits), else submits.
  advance(T, amps, gain, enc?: GPUCommandEncoder) {
    const dev = this.device, n = this.n, N2 = n * n, own = !enc;
    enc = enc || dev.createCommandEncoder();
    const f = new Float32Array(this.params), u = new Uint32Array(this.params);
    for (let b = 0; b < 8; b++) f[b] = b < this.bands.length ? (amps[b] || 0) * gain * this.bands[b].norm * N2 : 0;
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
      this.vort = [];
    }
    if (T > 0) {
      pass.setPipeline(this.pipe.frame); pass.dispatchWorkgroups(1);
      for (let s = 0; s < nEnc; s++) {
        pass.setPipeline(this.pipe.force); pass.dispatchWorkgroups(1);
        pass.setPipeline(this.pipe.rowsInv); pass.dispatchWorkgroups(n);
        pass.setPipeline(this.pipe.colsMid); pass.dispatchWorkgroups(n);
        pass.setPipeline(this.pipe.rowsFwd); pass.dispatchWorkgroups(n);
      }
    }
    pass.setPipeline(this.pipe.rowsSyn); pass.dispatchWorkgroups(n);
    pass.setPipeline(this.pipe.colsSyn); pass.dispatchWorkgroups(n);
    pass.setPipeline(this.pipe.statsSyn); pass.dispatchWorkgroups(1);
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
    const f = new Float32Array(await this.read('S', this.n * this.n * 8)), N2 = this.n * this.n, re = new Float64Array(N2), im = new Float64Array(N2);
    for (let i = 0; i < N2; i++) { re[i] = f[2 * i]; im[i] = f[2 * i + 1]; }
    return { re, im };
  }
  async velocity() { return new Float32Array(await this.read('vel')); }
  // tests: set ω̂ (and clear the AB2 history), and copy a SpectralFluid's forcing phases (same mode order)
  setOmegaHat(re, im) {
    const N2 = this.n * this.n, f = new Float32Array(2 * N2);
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
