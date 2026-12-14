// ---------------------------------------------------------------------------
// StirGPU: the stirred mode's passes on WebGPU (the WebGL2 versions are in src/shaders.ts; same math, same
// parameter names). Pure GPU code: no DOM or app state, so tests can drive it directly.
//   fields   chemistry: two vec2f buffers (ping-pong), NGS²; shockwave: two vec4f buffers (φ, φ_t, e, ·), NW²;
//            velocity: GpuFluid's (u, v, ω, ·) buffer, NFL², read with bilinear interpolation like the WebGL
//            texture; image mask: f32, NGS² (bottom row first)
//   passes   adv (chemistry or waves), splat, rd (several reaction steps per dispatch, tiled in workgroup
//            memory), wave, wfill, iseed, trk, red (8×8 block means for the coverage readout), draw (render pass)
// pass(id, kin, params, field, toScreen) takes the same params object as the WebGL pass() (src/gpu.ts); every
// pass of a frame goes into one command encoder, submitted by draw, the lens or flush(). Uniforms go to a
// per-frame arena (dynamic offsets), written once before the submit.
// Pixel coordinates follow WebGL: cell (x, y) has gl_FragCoord = (x + ½, y + ½), row 0 at the bottom, and the
// buffers are laid out as readPixels returns a texture (row-major from row 0).
// ---------------------------------------------------------------------------
import { RD } from './rd.ts';

// ---- uniform structs: one spec gives the WGSL struct and the packer ----
// types: f, i, u, v2, v3, v4, a4:N (array<vec4f, N> from flat vec4 data), a3:N (array<vec4f, N> from flat vec3 data)
const WT = { f: 'f32', i: 'i32', u: 'u32', v2: 'vec2f', v3: 'vec3f', v4: 'vec4f' };
export function layout(spec: [string, string][]) {
  let off = 0; const fields = [], lines = [];
  for (const [name, t] of spec) {
    const arr = t.startsWith('a'), n = arr ? +t.split(':')[1] : 1;
    const al = arr || t === 'v3' || t === 'v4' ? 16 : t === 'v2' ? 8 : 4;
    const sz = arr ? 16 * n : t === 'v3' ? 12 : t === 'v4' ? 16 : t === 'v2' ? 8 : 4;
    off = Math.ceil(off / al) * al;
    fields.push({ name, t, off, n });
    lines.push(`  ${name}: ${arr ? `array<vec4f, ${n}>` : WT[t]},`);
    off += sz;
  }
  return { fields, size: Math.ceil(off / 16) * 16, wgsl: `struct U {\n${lines.join('\n')}\n};\n@group(0) @binding(0) var<uniform> u: U;\n` };
}
function pack(L, params, f: Float32Array, i: Int32Array, uu: Uint32Array, base) {
  for (const fd of L.fields) {
    const v = params[fd.name]; if (v === undefined) continue;
    const o = (base + fd.off) >> 2;
    switch (fd.t) {
      case 'f': f[o] = +v; break;
      case 'i': i[o] = +v | 0; break;
      case 'u': uu[o] = +v >>> 0; break;
      case 'v2': f[o] = v[0]; f[o + 1] = v[1]; break;
      case 'v3': f[o] = v[0]; f[o + 1] = v[1]; f[o + 2] = v[2]; break;
      case 'v4': f[o] = v[0]; f[o + 1] = v[1]; f[o + 2] = v[2]; f[o + 3] = v[3]; break;
      default: {
        const stride = fd.t.startsWith('a3') ? 3 : 4;
        for (let k = 0; k < fd.n; k++) for (let c = 0; c < stride; c++) f[o + 4 * k + c] = v[stride * k + c] ?? 0;
      }
    }
  }
}
const SPEC = {
  claf: layout([['uM','a4:128'], ['uN','i']]),
  sseed: layout([['uSeed','f'], ['uImgOn','f'], ['uInv','f']]),
  sand: layout([['uDt','f'], ['uKap','f'], ['uChi','f'], ['uEps','f'], ['uSeed','f'], ['uStir','f'], ['uSub','i']]),
  lens: layout([['uRes','v2'], ['uBloom','f'], ['uMir','i'], ['uN','f'], ['uRot','f'], ['uTw','f'], ['uExp','f']]),
  trk: layout([['uH','f'], ['uDt','f'], ['uSeed','f'], ['uNG','f'], ['uPush','v2'], ['uSub','i']]),
  pt: layout([['uRes','v2'], ['uT0','v2'], ['uZoom','f'], ['uWs','f'], ['uUs','f'], ['uA','f'], ['uHue','f'],
    ['uPer','f'], ['uTN','u'], ['uCol','i'], ['uLine','u'], ['uCm','a3:16'], ['uCmN','i']]),
  iseed: layout([['uInv','f'], ['uP','f'], ['uAll','f'], ['uFrame','u']]),
  adv: layout([['uDisp', 'f'], ['uHold', 'f'], ['uInv', 'f'], ['uPush', 'v2']]),
  rd: layout([['uP', 'f'], ['uQ', 'f'], ['uKap', 'f'], ['uWs', 'f'], ['uSg', 'f'], ['uBeta', 'f'], ['uE0', 'f'], ['uImgK', 'f'],
    ['uQoff', 'f'], ['uInv', 'f'], ['uSteps', 'u'], ['uSS', 'v2'], ['uLo', 'v2'], ['uHi', 'v2']]),
  splat: layout([['uS', 'a4:8'], ['uCount', 'i'], ['uSS', 'v2']]),
  wave: layout([['uDt', 'f'], ['uC0', 'f'], ['uGam', 'f'], ['uM2', 'f'], ['uAlpha', 'f'], ['uLam', 'f'], ['uWs', 'f'], ['uSrc', 'v4']]),
  wfill: layout([['uMu', 'f'], ['uDt', 'f'], ['uE0', 'f'], ['uRip', 'f'], ['uSS', 'v2'], ['uLo', 'v2'], ['uHi', 'v2']]),
  red: layout([['uPad', 'f']]),
  draw: layout([['uRes', 'v2'], ['uZoom', 'f'], ['uTrOn', 'f'], ['uFocus', 'f'], ['uHue', 'f'], ['uTint', 'v2'], ['uMaterial', 'i'],
    ['uAngle', 'f'], ['uDetail', 'v3'], ['uRelief', 'f'], ['uFlash', 'f'], ['uView', 'i'], ['uWaveVis', 'f'], ['uE0', 'f'],
    ['uCm', 'a3:16'], ['uCmN', 'i'], ['uVib','f'], ['uFlatSand','i'], ['uMref','f'], ['uCell','f']]),
};
const UBIND = 2304;           // uniform binding size (≥ every struct above)

// ---- shared WGSL ----
// T: the field's element type (vec2f chemistry, vec4f waves); X: the aux field's (the other one)
export const HEADER = (T, X) => `
alias T = ${T};
override NS: i32 = 512;   // this field's side
override NA: i32 = 256;   // aux field's side
override NV: i32 = 64;    // velocity side
override NI: i32 = 512;   // image side
@group(0) @binding(1) var<storage, read> src: array<${T}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${T}>;
@group(0) @binding(3) var<storage, read> vel: array<vec4f>;
@group(0) @binding(4) var<storage, read> aux: array<${X}>;
@group(0) @binding(5) var<storage, read> img: array<f32>;
fn wrap(q: vec2i, n: i32) -> vec2i { return q & vec2i(n - 1); }   // periodic; every side is a power of two
fn fc(q: vec2i) -> T { let w = wrap(q, NS); return src[w.y*NS + w.x]; }
fn ax(q: vec2i) -> ${X} { let w = wrap(q, NA); return aux[w.y*NA + w.x]; }
fn badf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }   // inf or NaN
fn bad2(v: vec2f) -> bool { return badf(v.x) || badf(v.y); }
fn velAt(q: vec2i) -> vec4f { let w = wrap(q, NV); return vel[w.y*NV + w.x]; }
// texture(uVel, uv) with LINEAR filtering and REPEAT wrapping
fn velUV(uv: vec2f) -> vec4f { let t = uv*f32(NV) - 0.5; let fl = floor(t); let f = t - fl; let i = vec2i(fl);
  return mix(mix(velAt(i), velAt(i + vec2i(1, 0)), f.x), mix(velAt(i + vec2i(0, 1)), velAt(i + vec2i(1, 1)), f.x), f.y); }
fn imgAt(q: vec2i) -> f32 { let w = wrap(q, NI); return img[w.y*NI + w.x]; }
fn imgUV(uv: vec2f) -> f32 { let t = uv*f32(NI) - 0.5; let fl = floor(t); let f = t - fl; let i = vec2i(fl);
  return mix(mix(imgAt(i), imgAt(i + vec2i(1, 0)), f.x), mix(imgAt(i + vec2i(0, 1)), imgAt(i + vec2i(1, 1)), f.x), f.y); }
fn th(x: f32) -> f32 { return tanh(clamp(x, -20.0, 20.0)); }   // some backends give NaN for large |x|
`;
export const CELL = `@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= u32(NS) || g.y >= u32(NS)) { return; }
  let p = vec2i(g.xy); let pc = vec2f(g.xy) + 0.5; let ix = g.y*u32(NS) + g.x;`;

// Resizing preserves the torus. Average whole cells on reduction and interpolate
// at the destination cell centres on enlargement. NA is the previous grid side.
const RESAMPLE = `
fn oldCell(q: vec2i) -> vec2f { let w=wrap(q,NA); return src[w.y*NA+w.x]; }
${CELL}
  if (NA > NS) {
    let r = NA/NS;
    var sum = vec2f(0);
    for (var y=0; y<r; y++) { for (var x=0; x<r; x++) {
      sum += oldCell(p*r + vec2i(x,y));
    } }
    dst[ix] = sum / f32(r*r);
  } else {
    let t = pc*(f32(NA)/f32(NS))-0.5;
    let q = vec2i(floor(t)); let f = fract(t);
    dst[ix] = mix(mix(oldCell(q),oldCell(q+vec2i(1,0)),f.x),
                  mix(oldCell(q+vec2i(0,1)),oldCell(q+vec2i(1,1)),f.x),f.y);
  }
}`;

// Periodic jittered lattice. Keep the integer operations in the same order as fsImgSeed.
const IMAGE = `
fn hash01(c: vec2u, salt: u32) -> f32 {
  var v = vec3u(c,salt)*1664525u + 1013904223u;
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y; v ^= v >> vec3u(16u);
  v.x += v.y*v.z; v.y += v.z*v.x;
  return f32(v.x >> 8u)/16777216.0;
}
${CELL}
  var s = src[ix];
  let n = f32(NS); let k = i32(n/12.0 + 0.5); let spacing = n/f32(k);
  let c0 = vec2i(floor(pc/spacing));
  for (var j=-1; j<=1; j++) { for (var i=-1; i<=1; i++) {
    let c = vec2u((c0 + vec2i(i,j) + vec2i(k)) % vec2i(k));
    let center = (vec2f(c)+0.5+0.6*(vec2f(hash01(c,1u),hash01(c,2u))-0.5))*spacing;
    var m = imgUV(center/n);
    if (u.uInv > 0.5) { m = 1.0-m; }
    m = smoothstep(0.4,0.8,m);
    if (m <= 0.0 || hash01(c,u.uFrame+7u) >= u.uP*m) { continue; }
    if (u.uAll < 0.5 && COV(fc(vec2i(center))) > 0.5) { continue; }
    let d = (fract((pc-center)/n+0.5)-0.5)*n;
    let w = 1.0-smoothstep(2.75,5.0,length(d));
    if (w>0.0) { s = SPL(s,w,d); }
  } }
  dst[ix] = s;
}`;

const PUSH = `fn phB(x: vec2f) -> f32 { let y = x - 0.5; let fl = floor(y); let f = y - fl; let i = vec2i(fl);
  return mix(mix(ax(i).x, ax(i + vec2i(1, 0)).x, f.x), mix(ax(i + vec2i(0, 1)).x, ax(i + vec2i(1, 1)).x, f.x), f.y); }
fn push(pc: vec2f) -> vec2f {
  if (u.uPush.x == 0.0) { return vec2f(0.0); }
  let x = pc*f32(NA)/f32(NS);
  let gr = 0.5*vec2f(phB(x + vec2f(1, 0)) - phB(x - vec2f(1, 0)), phB(x + vec2f(0, 1)) - phB(x - vec2f(0, 1)));
  let d = u.uPush.x*gr; let L = length(d); let Lm = u.uPush.y;
  if (badf(L)) { return vec2f(0.0); }
  if (L > Lm) { return d*(Lm/L); }
  return d;
}`;

// RK2 backtrace, image hold, shockwave push and clamped Catmull-Rom resampling.
const ADV = `
fn vel2(pc: vec2f) -> vec2f { var v = velUV(pc/f32(NS) + 0.5/f32(NV)).xy;
  if (u.uHold > 0.0) { var m = imgUV(pc/f32(NS)); if (u.uInv > 0.5) { m = 1.0 - m; } v *= 1.0 - u.uHold*m; }
  return v; }
${PUSH}
fn cr(pc: vec2f) -> T {
  let q = pc - 0.5; let fl = floor(q); let f = q - fl; let i0 = vec2i(fl);
  let wx = vec4f(f.x*(-0.5+f.x*(1.0-0.5*f.x)), 1.0+f.x*f.x*(-2.5+1.5*f.x), f.x*(0.5+f.x*(2.0-1.5*f.x)), f.x*f.x*(-0.5+0.5*f.x));
  let wy = vec4f(f.y*(-0.5+f.y*(1.0-0.5*f.y)), 1.0+f.y*f.y*(-2.5+1.5*f.y), f.y*(0.5+f.y*(2.0-1.5*f.y)), f.y*f.y*(-0.5+0.5*f.y));
  var r = T(0.0);
  for (var j = 0; j < 4; j++) { var row = T(0.0); for (var i = 0; i < 4; i++) { row += wx[i]*fc(i0 + vec2i(i - 1, j - 1)); } r += wy[j]*row; }
  let s0 = fc(i0); let s1 = fc(i0 + vec2i(1, 0)); let s2 = fc(i0 + vec2i(0, 1)); let s3 = fc(i0 + vec2i(1, 1));
  return clamp(r, min(min(s0, s1), min(s2, s3)), max(max(s0, s1), max(s2, s3)));
}
${CELL}
  let pm = pc - 0.5*u.uDisp*vel2(pc);
  dst[ix] = cr(pc - u.uDisp*vel2(pm) - push(pc));
}`;
// onset seeds (fsSplat)
const SPLAT = `${CELL}
  var s = fc(p); let n = vec2f(f32(NS));
  for (var i = 0; i < 8; i++) { if (i >= u.uCount) { break; }
    let S = u.uS[i];
    let d = (fract(pc/n - S.xy + 0.5) - 0.5)*n;
    let m = (1.0 - smoothstep(0.55*S.z, S.z, length(d)))*abs(S.w);
    if (S.w > 0.0) { s = SPL(s, m, d); } else { s = mix(s, u.uSS, m); }
  }
  dst[ix] = s;
}`;
// reaction–diffusion (fsRD), up to KS steps per dispatch: a TS² output tile computed from an SR² = (TS + 2·KS)²
// region in workgroup memory (two copies, ping-pong), the valid region shrinking by one cell per step. Each of the 256
// threads owns the same 4 cells of the region every step, so their local kill rate and reaction clock (which depend
// only on the flow, waves and image, fixed within a frame) are computed once and kept in registers.
const SR = 32, KS = 4, TS = SR - 2 * KS, SR2 = SR * SR;
const RDK = `
const TS = ${TS}; const KS = ${KS}; const SR = ${SR}; const SR2 = ${SR2};
var<workgroup> Tt: array<vec2f, ${2 * SR2}>;
// load cell i of the region; returns its (local kill rate, reaction clock)
fn setup(i: u32, ox: i32, oy: i32) -> vec2f {
  let q = wrap(vec2i(ox + i32(i % u32(SR)), oy + i32(i / u32(SR))), NS);
  Tt[i] = src[q.y*NS + q.x];
  let pc = vec2f(q) + 0.5;
  let w = velUV(pc/f32(NS) + 0.5/f32(NV)).z;
  var ql = u.uQ + u.uKap*th(w*u.uWs);
  if (u.uImgK > 0.0) { var m = imgUV(pc/f32(NS)); if (u.uInv > 0.5) { m = 1.0 - m; } ql = mix(ql, u.uQoff, u.uImgK*(1.0 - m)); }
  var sl = u.uSg;
  if (u.uBeta > 0.0) {
    let e = aux[(q.y*NA/NS)*NA + q.x*NA/NS].z;
    let boost = u.uBeta*min(1.0, sqrt(max(e, 0.0)/u.uE0));
    if (!badf(boost)) { sl = clamp(u.uSg + boost, 0.0, 1.0); }
  }
  return vec2f(ql, sl);
}
// step s for cell i (read half r, write half wo), inside the region still valid after this step
fn cell(i: u32, s: u32, r: u32, wo: u32, k: vec2f) {
  let tx = i % u32(SR); let ty = i / u32(SR);
  if (tx > s && tx < u32(SR) - 1u - s && ty > s && ty < u32(SR) - 1u - s) {
    let c = Tt[r + i];
    let lap = Tt[r + i + 1u] + Tt[r + i - 1u] + Tt[r + i + u32(SR)] + Tt[r + i - u32(SR)] - 4.0*c;
    var n = c + k.y*(DL(lap, u.uP, k.x) + R(c, u.uP, k.x));
    if (bad2(n)) { n = u.uSS; }
    Tt[wo + i] = clamp(n, u.uLo, u.uHi);
  }
}
fn store(i: u32, r: u32, ox: i32, oy: i32) {
  let tx = i32(i % u32(SR)); let ty = i32(i / u32(SR));
  if (tx >= KS && tx < KS + TS && ty >= KS && ty < KS + TS) {
    let gx = ox + tx; let gy = oy + ty;
    if (gx < NS && gy < NS) { dst[gy*NS + gx] = Tt[r + i]; }
  }
}
// each of the 256 threads owns cells li + 256·j, j = 0..3 (written out: no per-thread arrays)
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ox = i32(wg.x)*TS - KS; let oy = i32(wg.y)*TS - KS;
  let k0 = setup(li, ox, oy); let k1 = setup(li + 256u, ox, oy); let k2 = setup(li + 512u, ox, oy); let k3 = setup(li + 768u, ox, oy);
  workgroupBarrier();
  let ns = min(u.uSteps, u32(KS));
  for (var s = 0u; s < ns; s++) {
    let r = (s % 2u)*u32(SR2); let wo = u32(SR2) - r;
    cell(li, s, r, wo, k0); cell(li + 256u, s, r, wo, k1); cell(li + 512u, s, r, wo, k2); cell(li + 768u, s, r, wo, k3);
    workgroupBarrier();
  }
  let r = (ns % 2u)*u32(SR2);
  store(li, r, ox, oy); store(li + 256u, r, ox, oy); store(li + 512u, r, ox, oy); store(li + 768u, r, ox, oy);
}`;
// shockwave (fsWave): this field is the wave (vec4), aux the chemistry (vec2)
const WAVE = `
fn cc(q0: vec2i) -> f32 { let q = wrap(q0, NS);
  let b = WM(aux[(q.y*NA/NS)*NA + q.x*NA/NS]);
  let w = velUV((vec2f(q) + 0.5)/f32(NS) + 0.5/f32(NV)).z;
  return u.uC0*clamp(1.0 - u.uAlpha*(b + u.uLam*th(w*u.uWs)), 0.15, 1.6); }
${CELL}
  let s = fc(p);
  let fE = fc(p + vec2i(1, 0)).x; let fW = fc(p - vec2i(1, 0)).x; let fN = fc(p + vec2i(0, 1)).x; let fS = fc(p - vec2i(0, 1)).x;
  let c = cc(p); let c2 = c*c;
  let cE = cc(p + vec2i(1, 0)); let cW = cc(p - vec2i(1, 0)); let cN = cc(p + vec2i(0, 1)); let cS = cc(p - vec2i(0, 1));
  let lap = 0.5*((cE*cE + c2)*(fE - s.x) + (cW*cW + c2)*(fW - s.x) + (cN*cN + c2)*(fN - s.x) + (cS*cS + c2)*(fS - s.x));
  let n = vec2f(f32(NS)); let d = (fract(pc/n - u.uSrc.xy + 0.5) - 0.5)*n;
  let srcv = u.uSrc.z*exp(-dot(d, d)/(u.uSrc.w*u.uSrc.w));
  var psi = s.y + u.uDt*(lap - u.uGam*s.y - u.uM2*s.x + srcv);
  var phi = s.x + u.uDt*psi;
  let gx = 0.5*(fE - fW); let gy = 0.5*(fN - fS);
  var en = psi*psi + c2*(gx*gx + gy*gy);
  if (badf(en) || badf(phi) || badf(psi) || abs(phi) > 1e4 || abs(psi) > 1e7) { phi = 0.0; psi = 0.0; en = 0.0; }
  dst[ix] = vec4f(phi, psi, en, 1.0);
}`;
// wave → fill (fsWFill): this field the chemistry, aux the wave
const WFILL = `
fn ph(q: vec2i) -> f32 { return ax(q).x; }
${CELL}
  let s = fc(p);
  let q = p*NA/NS; let wv = ax(q);
  var a = min(1.0, sqrt(max(wv.z, 0.0)/u.uE0));
  if (u.uRip > 0.0) { a = clamp(wv.x*u.uRip, -1.0, 1.0); }
  var sg = u.uMu; if (u.uRip > 0.0) { sg = u.uMu*sign(a); }
  let m = 1.0 - exp(-abs(u.uMu*a)*u.uDt);
  if (badf(m) || !(m > 0.0) || m > 1.0) { dst[ix] = s; return; }
  let gr = vec2f(ph(q + vec2i(1, 0)) - ph(q - vec2i(1, 0)), ph(q + vec2i(0, 1)) - ph(q - vec2i(0, 1)));
  var tgt = u.uSS; if (sg >= 0.0) { tgt = SPL(s, 1.0, gr); }
  var n = s + m*(tgt - s);
  if (bad2(n)) { n = s; }
  dst[ix] = clamp(n, u.uLo, u.uHi);
}`;
// 8×8 block means of (H, H², u, COV) (fsRed); dst here is the block buffer (vec4f)
const RED = `
@group(0) @binding(6) var<storage, read_write> blk: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let nb = u32(NS/8); if (g.x >= nb || g.y >= nb) { return; }
  let p = vec2i(g.xy)*8; var s = vec4f(0.0);
  for (var j = 0; j < 8; j++) { for (var i = 0; i < 8; i++) { let c = src[(p.y + j)*NS + p.x + i]; let h = H(c); s += vec4f(h, h*h, c.x, COV(c)); } }
  blk[g.y*nb + g.x] = s/64.0;
}`;
// the picture (fsDraw); tracers (uTrail) are not ported yet
const PARTICLE = `fn rnd(q: vec2u, salt: u32) -> vec2f {
  var v = q ^ vec2u(salt*747796405u, bitcast<u32>(u.uSeed)+salt);
  v = v*1664525u+1013904223u;
  for (var i=0; i<2; i++) { v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> vec2u(16u); }
  return vec2f(v)/4294967296.0;
}
fn weights(x: f32) -> vec4f {
  return vec4f(x*(-0.5+x*(1.0-0.5*x)),1.0+x*x*(-2.5+1.5*x),x*(0.5+x*(2.0-1.5*x)),x*x*(-0.5+0.5*x));
}
fn velocity(x: vec2f) -> vec2f {
  let t = fract(x)*f32(NV); let i0 = vec2i(floor(t)); let f = fract(t);
  let wx = weights(f.x); let wy = weights(f.y); var v = vec2f(0);
  for (var j=0; j<4; j++) { for (var i=0; i<4; i++) {
    v += wx[i]*wy[j]*velAt(i0+vec2i(i-1,j-1)).xy;
  } }
  return v;
}`;

const TRACK = `
${PARTICLE}
${PUSH}
${CELL}
  let s = src[ix]; var x = s.xy; let h = u.uH/f32(u.uSub);
  for (var i=0; i<u.uSub; i++) { x += h*velocity(x+0.5*h*velocity(x)); }
  x += push(fract(x)*f32(NS))/u.uNG;
  var age = s.z + u.uDt; var life = s.w;
  if (age>life || bad2(x) || life<=0.0) {
    x = rnd(g.xy,1u); age = 0.0; life = mix(2.0,6.0,rnd(g.xy,2u).x);
  }
  dst[ix] = vec4f(fract(x),age,life);
}`;

// Plate coordinates repeat every two units. Sum amplitudes within each shell before squaring.
const PLATE = `
${CELL}
  let x = pc*(2.0/f32(NS));
  var total = vec3f(0); var s = vec3f(0); var slot = -1;
  for (var i=0; i<u.uN; i++) {
    let m = u.uM[i]; let sl = i32(m.w+0.5);
    if (sl!=slot) {
      total += s.x*s*vec3f(1,2,2);
      s = vec3f(0); slot = sl;
    }
    let k = 3.14159265359*m.xy;
    let c = cos(k*x); let d = -k*sin(k*x);
    s += m.z*vec3f(c.x*c.y,d.x*c.y,c.x*d.y);
  }
  dst[ix] = vec4f(total+s.x*s*vec3f(1,2,2),1);
}`;

const POUR = `
${PARTICLE}
${CELL}
  var x = 2.0*rnd(g.xy,1u);
  if (u.uImgOn>0.0) {
    for (var k=0u; k<32u; k++) {
      let y = 2.0*rnd(g.xy,5u+k);
      var m = imgUV(fract(y));
      if (u.uInv>0.5) { m = 1.0-m; }
      if (rnd(g.xy,60u+k).x<m) { x=y; break; }
    }
  }
  dst[ix] = vec4f(x,0,1e9);
}`;

const SAND = `
${PARTICLE}
fn samplePlate(x: vec2f) -> vec3f {
  let t = x*(0.5*f32(NA))-0.5; let i = vec2i(floor(t)); let f = fract(t);
  return mix(mix(ax(i),ax(i+vec2i(1,0)),f.x),mix(ax(i+vec2i(0,1)),ax(i+vec2i(1,1)),f.x),f.y).xyz;
}
${CELL}
  let s = src[ix]; var x = s.xy; let h = u.uDt/f32(u.uSub);
  for (var k=0; k<u.uSub; k++) {
    let f = samplePlate(x);
    var dr = -u.uChi*f.yz*h; let l = length(dr);
    if (l>0.005) { dr *= 0.005/l; }
    let z = rnd(g.xy,u32(3+2*k)); let a = 6.2831853*z.y;
    let xi = sqrt(-2.0*log(max(z.x,1e-7)))*vec2f(cos(a),sin(a));
    x += dr + sqrt(2.0*u.uKap*(max(f.x,0.0)+u.uEps)*h)*xi;
  }
  if (u.uStir!=0.0) { x += u.uStir*velocity(x*0.5); }
  if (bad2(x)) { x = 2.0*rnd(g.xy,1u); }
  dst[ix] = vec4f(2.0*fract(x*0.5),s.z+u.uDt,s.w);
}`;

const FULLSCREEN = `@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)); return vec4f(p*2.0 - 1.0, 0.0, 1.0); }`;

const SAMPLE = FULLSCREEN + `
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var linear: sampler;
`;
const DOWNSAMPLE = SAMPLE + `
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let size = max(textureDimensions(picture)/2u,vec2u(1));
  return textureSampleLevel(picture,linear,pos.xy/vec2f(size),0.0);
}`;
const LENS = SAMPLE + SPEC.lens.wgsl + `
fn rot(p: vec2f, a: f32) -> vec2f {
  let c = cos(a); let s = sin(a); return vec2f(c*p.x-s*p.y,s*p.x+c*p.y);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let h = 0.5*min(u.uRes.x,u.uRes.y); let rc = length(0.5*u.uRes)/h;
  var p = (pos.xy-0.5*u.uRes)*vec2f(1,-1)/h;
  let r = length(p);
  if (u.uExp != 1.0 && r>0.0) { p *= pow(r/rc,u.uExp-1.0); }
  if (u.uTw != 0.0) { p = rot(p,u.uTw*exp(-dot(p,p))); }
  if (u.uMir==1) { p.x = -abs(p.x); }
  else if (u.uMir==2) { p.y = abs(p.y); }
  else if (u.uMir==3) { p = vec2f(-abs(p.x),abs(p.y)); }
  else if (u.uMir==4 && r>0.0) {
    let a = 6.2831853/u.uN;
    let t = abs(fract(atan2(p.y,p.x)/a)*a-0.5*a)-0.25*a;
    p = length(p)*vec2f(cos(t),sin(t));
  }
  let uv = 0.5 + rot(p,u.uRot)*vec2f(h,-h)/u.uRes;
  var color = textureSampleLevel(picture,linear,uv,0.0).rgb;
  if (u.uBloom>0.0) {
    var glow = vec3f(0);
    for (var i=0; i<3; i++) {
      let blur = textureSampleLevel(picture,linear,uv,2.0+1.5*f32(i)).rgb;
      glow += blur*smoothstep(0.08,0.65,max(blur.x,max(blur.y,blur.z)));
    }
    color += (1.0-color)*glow*(0.65*u.uBloom);
  }
  return vec4f(color,1);
}`;

const CMAP = `fn pal(t: f32) -> vec3f { return 0.5 + 0.5*cos(6.28318*(vec3f(1.0)*t + vec3f(0.0, 0.12, 0.25) + u.uHue)); }
fn cmap(t: f32) -> vec3f {
  if (u.uCmN < 2) { return pal(0.15 + 0.7*t); }
  let x = (0.1 + 0.9*clamp(t, 0.0, 1.0))*f32(u.uCmN - 1); let i = min(i32(x), u.uCmN - 2);
  return mix(u.uCm[i].xyz, u.uCm[i + 1].xyz, x - f32(i)); }`;

const POINTS = `
${SPEC.pt.wgsl}
${CMAP}
@group(0) @binding(1) var<storage,read> prev: array<vec4f>;
@group(0) @binding(2) var<storage,read> curr: array<vec4f>;
@group(0) @binding(3) var<storage,read> vel: array<vec4f>;
override NV: i32 = 64;
fn velAt(q: vec2i) -> vec4f { let w = q & vec2i(NV-1); return vel[w.y*NV+w.x]; }
fn sampleFlow(x: vec2f) -> vec4f {
  let t=x*f32(NV); let i=vec2i(floor(t)); let f=fract(t);
  return mix(mix(velAt(i),velAt(i+vec2i(1,0)),f.x),mix(velAt(i+vec2i(0,1)),velAt(i+vec2i(1,1)),f.x),f.y);
}
struct Point { @builtin(position) pos: vec4f, @location(0) color: vec3f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) tile: u32) -> Point {
  let id = vi >> u.uLine; let b = curr[id]; var p = b.xy;
  if (u.uLine==1u && (vi & 1u)==0u) {
    let a = prev[id]; let d = a.xy-b.xy;
    if (b.z>=a.z) { p += d-floor(d+0.5); }
  }
  let t = u.uT0+vec2f(f32(tile%u.uTN),f32(tile/u.uTN));
  let xy = (p+t*u.uPer-0.5)*u.uZoom*min(u.uRes.x,u.uRes.y)*2.0/u.uRes;
  var c = vec3f(1);
  if (u.uCol>0) {
    let v = sampleFlow(b.xy);
    c = cmap(select(0.5+0.5*tanh(clamp(v.z*u.uWs,-20.0,20.0)),1.0-exp(-length(v.xy)*u.uUs),u.uCol==1));
  }
  return Point(vec4f(xy,0,1),c*u.uA);
}
@fragment fn fs(v: Point) -> @location(0) vec4f { return vec4f(v.color,1); }`;

const SURFACE = `fn tint(rgb: vec3f) -> vec3f {
  let axis = vec3f(0.577350269);
  return clamp(rgb*u.uTint.x + cross(axis, rgb)*u.uTint.y + axis*dot(axis, rgb)*(1.0 - u.uTint.x), vec3f(0.0), vec3f(1.0)); }
fn shadeSurface(pc: vec2f, b: f32, c: f32, gain: f32, fwc: f32) -> vec3f {
  let xp = heightAt(pc + vec2f(1, 0)); let xm = heightAt(pc - vec2f(1, 0));
  let yp = heightAt(pc + vec2f(0, 1)); let ym = heightAt(pc - vec2f(0, 1));
  let gx = xp - xm; let gy = yp - ym;
  let slope = vec2f(gx, gy)*gain;
  var normalSlope = slope;
  var cavity = 0.0;
  if ((u.uDetail.x > 0.0 || u.uDetail.z > 0.0) && u.uRelief > 0.0) {
    for (var i = 0; i < 2; i++) {
      var d = 16.0; if (i == 0) { d = 4.0; }
      let hi = vec2f(heightAt(pc + vec2f(d, 0)), heightAt(pc + vec2f(0, d)));
      let lo = vec2f(heightAt(pc - vec2f(d, 0)), heightAt(pc - vec2f(0, d)));
      normalSlope += u.uDetail.x*(hi - lo)*gain/d;
      let walls = max(min(hi, lo) - b, vec2f(0.0))*gain*u.uRelief/d;
      cavity += dot(walls, vec2f(1.0));
    }
  }
  let N = normalize(vec3f(-normalSlope*u.uRelief, 1.0));
  let turn = mat2x2f(cos(u.uAngle), sin(u.uAngle), -sin(u.uAngle), cos(u.uAngle));
  let L = normalize(vec3f(turn*vec2f(-0.45, 0.55), 0.75));
  let dif = max(dot(N, L), 0.0); let spec = pow(max(dot(reflect(-L, N), vec3f(0, 0, 1)), 0.0), 28.0);
  let base = tint(cmap(c));
  var col = base*(0.35 + 0.85*dif) + 0.35*spec*c;
  let rim = 1.0 - N.z;
  if (u.uMaterial == 1 || u.uMaterial == 2) {
    let r = reflect(vec3f(0, 0, -1), N);
    let y = dot(r.xy, L.xy) + 0.16*r.z;
    let sky = smoothstep(-0.12, 0.35, y);
    let strips = exp(-70.0*(y - 0.39)*(y - 0.39)) + 0.6*exp(-180.0*(y + 0.28)*(y + 0.28));
    if (u.uMaterial == 1) { col = mix(vec3f(0.86, 0.91, 1.0), base, 0.36)*(0.06 + 0.54*sky + strips) + 0.35*spec; }
    else { col = base*(0.045 + 0.12*dif + rim*0.8) + vec3f(0.82, 0.88, 1.0)*(0.32*strips + spec*spec); }
  } else if (u.uMaterial == 3) {
    let film = 0.5 + 0.5*cos(6.28318*(1.6*rim + 0.28*c) + vec3f(0, 2.1, 4.2));
    col = mix(base, film, 0.72)*(0.28 + 0.85*dif) + 0.45*spec + 0.15*rim;
  } else if (u.uMaterial == 4) {
    let edge = 1.0 - exp(-2.2*length(slope));
    col = base*(0.08 + 0.16*dif + 1.3*edge) + 0.32*edge*edge;
  } else if (u.uMaterial == 5) {
    col = base*(0.14 + 0.92*dif);
  } else if (u.uMaterial == 6) {
    let seam = exp(-45.0*(c - 0.32)*(c - 0.32))*smoothstep(0.015, 0.4, length(slope));
    col = base*(0.035 + 0.12*dif + 1.4*seam) + vec3f(1.0, 0.52, 0.08)*pow(seam, 5.0) + 0.18*spec;
  } else if (u.uMaterial == 7) {
    let d = min(abs(c - 0.38), abs(c - 0.79));
    let width = max(0.012, 0.6*fwc);
    let line = (1.0 - smoothstep(0.0, width, d))*smoothstep(0.0, 0.08, length(slope));
    col = base*(0.025 + 0.45*exp(-20.0*d) + 1.1*line) + 0.32*line;
  } else if (u.uMaterial == 8) {
    let edge = smoothstep(0.0, 1.0, rim);
    col = base*(0.22 + 0.36*dif) + vec3f(0.29, 0.52, 0.10)*edge + 0.12*sqrt(spec);
  }
  if (u.uDetail.y > 0.0) {
    let crest = tanh(clamp((4.0*b - xp - xm - yp - ym)*gain*u.uRelief*2.0, -20.0, 20.0));
    col *= 1.0 + 0.65*u.uDetail.y*crest;
  }
  if (u.uDetail.z > 0.0) { col *= 1.0 - 0.8*u.uDetail.z*(1.0 - exp(-2.0*cavity)); }
  return col;
}`;

const DRAW = (M) => `
override NS: i32 = 512; override NA: i32 = 256; override NV: i32 = 64;
@group(0) @binding(1) var<storage, read> chem: array<vec2f>;
@group(0) @binding(3) var<storage, read> vel: array<vec4f>;
@group(0) @binding(4) var<storage, read> wav: array<vec4f>;
@group(0) @binding(2) var trail: texture_2d<f32>;
${SPEC.draw.wgsl}
${M.wgsl}
fn wrap(q: vec2i, n: i32) -> vec2i { return q & vec2i(n - 1); }   // periodic; every side is a power of two
fn fc(q: vec2i) -> vec2f { let w = wrap(q, NS); return chem[w.y*NS + w.x]; }
fn velAt(q: vec2i) -> vec4f { let w = wrap(q, NV); return vel[w.y*NV + w.x]; }
fn velUV(uv: vec2f) -> vec4f { let t = uv*f32(NV) - 0.5; let fl = floor(t); let f = t - fl; let i = vec2i(fl);
  return mix(mix(velAt(i), velAt(i + vec2i(1, 0)), f.x), mix(velAt(i + vec2i(0, 1)), velAt(i + vec2i(1, 1)), f.x), f.y); }
fn bil(pc: vec2f) -> vec2f { let q = pc - 0.5; let fl = floor(q); let f = q - fl; let i = vec2i(fl);
  return mix(mix(fc(i), fc(i + vec2i(1, 0)), f.x), mix(fc(i + vec2i(0, 1)), fc(i + vec2i(1, 1)), f.x), f.y); }
${CMAP}
fn heightAt(p: vec2f) -> f32 { return H(bil(p)); }
${SURFACE}
${FULLSCREEN}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fcd = vec2f(pos.x, u.uRes.y - pos.y);      // gl_FragCoord (origin bottom left)
  let n = vec2f(f32(NS));
  let uv = (fcd - 0.5*u.uRes)/min(u.uRes.x, u.uRes.y)/u.uZoom + 0.5;
  let pc = fract(uv)*n;
  let b = heightAt(pc);
  let c = smoothstep(HS.x, HS.y, b);
  let fwc = fwidthFine(c);   // (GLSL fwidth: implementation-defined; fine is closer to WebGL here)
  // relief per chemistry cell (a smoothed draw's cell spans uCell of them), so smoothing keeps the slopes
  var chem = vec3f(0.0); if (u.uView < 2) { chem = shadeSurface(pc, b, c, HS.z/max(u.uCell, 1.0), fwc); }
  let w = velUV(fract(uv) + 0.5/f32(NV)).z;
  let tw = tanh(clamp(0.35*w, -20.0, 20.0));
  let flow = mix(vec3f(0.10, 0.55, 0.95), vec3f(0.98, 0.35, 0.30), 0.5 + 0.5*tw)*min(1.0, abs(tw)*1.4);
  var bg = vec3f(0.025, 0.03, 0.05);
  if (u.uView == 1 || u.uView == 2) { bg += 0.22*flow; }
  var col = mix(bg, chem, smoothstep(0.0, 0.35, c));
  if (u.uView == 2) { col = bg*0.4 + 0.9*flow + 0.10*c; }
  if (u.uWaveVis > 0.0) {
    let q = vec2i(fract(uv)*f32(NA)); let e = wav[q.y*NA + q.x].z;
    let ring = min(1.0, sqrt(max(e, 0.0)/u.uE0));
    if (!((bitcast<u32>(ring) & 0x7f800000u) == 0x7f800000u)) { col += u.uWaveVis*0.28*vec3f(0.55, 0.85, 1.0)*ring*ring; }
  }
  if (u.uTrOn > 0.0) {
    let tr = 1.0-exp(-max(textureLoad(trail,vec2i(pos.xy),0).rgb,vec3f(0)));
    col = select(1.0-(1.0-col)*(1.0-tr),bg*0.6+tr,u.uView==3);
  } else if (u.uView == 3) { col = bg*0.6; }
  if (any(col != col)) { col = vec3f(0.0); }
  col *= 1.0 + u.uFlash*0.35;
  if (u.uFocus > 0.0) {
    let d = length(fcd - 0.5*u.uRes)/min(u.uRes.x, u.uRes.y);
    let r = mix(0.5*length(u.uRes)/min(u.uRes.x, u.uRes.y) + 0.15, 0.45, u.uFocus);
    col *= 1.0 - 0.60*smoothstep(r - 0.15, r + 0.15, d);
  }
  let v = fcd/u.uRes - 0.5; col *= 1.0 - 0.35*dot(v, v);
  return vec4f(pow(max(col, vec3f(0.0)), vec3f(0.9)), 1.0);
}`;

// Both additional modes use the same camera, lighting and palette as stirred chemistry.
const FIELD_DRAW = (sand: boolean) => `
override NS: i32 = 256; override NA: i32 = 256; override NV: i32 = 64;
@group(0) @binding(1) var<storage,read> field: array<vec4f>;
@group(0) @binding(2) var trail: texture_2d<f32>;
@group(0) @binding(4) var<storage,read> wav: array<vec4f>;
${SPEC.draw.wgsl}
${CMAP}
fn cellAt(p: vec2i) -> vec4f {
  let q = p & vec2i(NS-1);
  return field[q.y*NS+q.x];
}
fn sampleField(p: vec2f) -> vec4f {
  let t=p-0.5; let i=vec2i(floor(t)); let f=fract(t);
  return mix(mix(cellAt(i),cellAt(i+vec2i(1,0)),f.x),mix(cellAt(i+vec2i(0,1)),cellAt(i+vec2i(1,1)),f.x),f.y);
}
fn heightAt(p: vec2f) -> f32 {
  ${sand ? `let q = clamp(vec2i(p),vec2i(0),vec2i(u.uRes)-1);
  let pixel = vec2i(q.x,i32(u.uRes.y)-1-q.y);
  return 1.0-exp(-max(textureLoad(trail,pixel,0).r,0.0));` :
  `return log(1.0+max(sampleField(p).z,0.0))/log(1.0+u.uMref);`}
}
${SURFACE}
${FULLSCREEN}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fcd = vec2f(pos.x,u.uRes.y-pos.y);
  let uv = (fcd-0.5*u.uRes)/min(u.uRes.x,u.uRes.y)/u.uZoom+0.5;
  ${sand ? `
  var bg = vec3f(0.028,0.03,0.04);
  if (u.uVib>0.0) {
    let a = sampleField(uv*(0.5*f32(NS))).x;
    if (a==a) { bg += u.uVib*0.12*tint(cmap(clamp(0.3*a,0.0,1.0)))*(1.0-exp(-0.7*max(a,0.0))); }
  }
  let t = heightAt(fcd); let c = 0.2+0.8*t; let fw = fwidthFine(c);
  var grains = tint(cmap(c));
  if (u.uFlatSand==0) { grains = shadeSurface(fcd,t,c,2.0,fw); }
  var col = mix(bg,grains,t);
  col *= 1.0+u.uFlash*0.25;` : `
  let pc = fract(uv)*f32(NS);
  let c = heightAt(pc); let tone = clamp(c,0.0,1.0);
  let crowd = shadeSurface(pc,c,tone,6.0,fwidthFine(tone));
  var bg = vec3f(0.025,0.03,0.05);
  if (u.uView==1) { bg += 0.10*vec3f(0.25,0.55,0.95)*(0.5+0.5*tanh(clamp(-4.0*cellAt(vec2i(pc)).w,-20.0,20.0))); }
  var col = mix(bg,crowd,smoothstep(0.08,0.45,c));
  if (u.uWaveVis>0.0) {
    let q = vec2i(fract(uv)*f32(NA));
    let ring = min(1.0,sqrt(max(wav[q.y*NA+q.x].z,0.0)/u.uE0));
    if (ring==ring) { col += u.uWaveVis*0.28*vec3f(0.55,0.85,1.0)*ring*ring; }
  }
  col *= 1.0+u.uFlash*0.35;`}
  if (any(col!=col)) { col = vec3f(0); }
  let v = fcd/u.uRes-0.5;
  return vec4f(pow(max(col*(1.0-0.35*dot(v,v)),vec3f(0)),vec3f(0.9)),1);
}`;

const COMPUTE = new Set(['trk', 'iseed', 'adv', 'splat', 'rd', 'wave', 'wfill']);
export const STIR_PASSES = new Set([...COMPUTE, 'draw', 'claf', 'clad', 'sand', 'sseed']);

export class StirGPU {
  declare dev: GPUDevice;
  declare imageSide: number;
  declare ngs: number; declare nw: number; declare nfl: number;
  declare smooth: boolean; declare disp: GPUBuffer | null;   // "Smooth fine grids": box-filtered copy of the chemistry for the draw
  declare plate: GPUBuffer;
  declare plateSide: number;
  declare particles: { s: GPUBuffer[], cur: number };
  declare side: number;
  declare trail: GPUTexture;
  declare picture: GPUTexture;
  declare levels: GPUTextureView[];
  declare sampler: GPUSampler;
  declare needsLens: () => boolean;
  declare chem: { s: GPUBuffer[], cur: number };
  declare wave: { s: GPUBuffer[], cur: number };
  declare vel: GPUBuffer; declare img: GPUBuffer; declare blk: GPUBuffer;
  declare arena: GPUBuffer; declare arenaData: ArrayBuffer; declare af: Float32Array; declare ai: Int32Array; declare au: Uint32Array; declare aUsed: number;
  declare lc: GPUBindGroupLayout; declare ld: GPUBindGroupLayout;
  declare pipes: Map<string, any>; declare groups: Map<string, GPUBindGroup>;
  declare enc: GPUCommandEncoder; declare cp: GPUComputePassEncoder;
  declare pend: any;
  declare ctx: GPUCanvasContext; declare format: GPUTextureFormat;
  declare redBusy: boolean; declare redStage: GPUBuffer;
  declare after: (() => void)[];
  declare ids: WeakMap<GPUBuffer, number>; declare nid: number;
  declare lost: boolean; declare warned: Set<string>;

  constructor(dev: GPUDevice, o: { ngs: number, imageSide?: number, nw: number, nfl: number, vel: GPUBuffer, ctx?: GPUCanvasContext, format?: GPUTextureFormat }) {
    for (const n of [o.ngs, o.nw, o.nfl]) if (n & (n - 1)) throw new Error('StirGPU: grid sides must be powers of two (periodic wrap is a bitmask)');
    this.dev = dev; this.ngs = o.ngs; this.nw = o.nw; this.nfl = o.nfl; this.vel = o.vel;
    this.ctx = o.ctx || null; this.format = o.format || 'rgba8unorm';
    const S = GPUBufferUsage.STORAGE, CS = GPUBufferUsage.COPY_SRC, CD = GPUBufferUsage.COPY_DST;
    const mk = (size, label, usage = S | CS | CD) => dev.createBuffer({ size, usage, label });
    this.chem = { s: [mk(o.ngs * o.ngs * 8, 'chem0'), mk(o.ngs * o.ngs * 8, 'chem1')], cur: 0 };
    this.wave = { s: [mk(o.nw * o.nw * 16, 'wave0'), mk(o.nw * o.nw * 16, 'wave1')], cur: 0 };
    this.imageSide = o.imageSide || o.ngs;
    this.img = mk(this.imageSide ** 2 * 4, 'img');
    this.blk = mk((o.ngs / 8) ** 2 * 16, 'blk');
    this.redStage = dev.createBuffer({ size: this.blk.size, usage: GPUBufferUsage.MAP_READ | CD });
    this.redBusy = false;
    const AR = 1 << 18;
    this.arena = dev.createBuffer({ size: AR + UBIND, usage: GPUBufferUsage.UNIFORM | CD, label: 'arena' });
    this.arenaData = new ArrayBuffer(AR + UBIND); this.af = new Float32Array(this.arenaData); this.ai = new Int32Array(this.arenaData);
    this.au = new Uint32Array(this.arenaData); this.aUsed = 0;
    const C = GPUShaderStage.COMPUTE, Fr = GPUShaderStage.FRAGMENT;
    const ro = { type: 'read-only-storage' } as GPUBufferBindingLayout, rw = { type: 'storage' } as GPUBufferBindingLayout;
    this.lc = dev.createBindGroupLayout({ entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 0 } },
      { binding: 1, visibility: C, buffer: ro }, { binding: 2, visibility: C, buffer: rw }, { binding: 3, visibility: C, buffer: ro },
      { binding: 4, visibility: C, buffer: ro }, { binding: 5, visibility: C, buffer: ro }, { binding: 6, visibility: C, buffer: rw }] });
    this.trail = this.makeTrail(1, 1);
    this.ld = dev.createBindGroupLayout({ entries: [
      { binding: 2, visibility: Fr, texture: {} },
      { binding: 0, visibility: Fr, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 0 } },
      { binding: 1, visibility: Fr, buffer: ro }, { binding: 3, visibility: Fr, buffer: ro }, { binding: 4, visibility: Fr, buffer: ro }] });
    this.pipes = new Map(); this.groups = new Map();
    this.enc = null; this.cp = null; this.pend = null; this.after = [];
    this.ids = new WeakMap(); this.nid = 0; this.lost = false; this.warned = new Set(); this.smooth = false; this.disp = null;
  }

  // ---- pipelines (compiled on first use, per kinetics) ----
  pipe(id, kin, fmt?: GPUTextureFormat, side = this.ngs) {
    const key = side + ':' + id + ':' + (id === 'trk' ? this.side : kin) + ':' + (fmt || '');
    let p = this.pipes.get(key);
    if (p) return p;
    const M = RD[kin], dev = this.dev, n = { NS: this.ngs, NA: this.nw, NV: this.nfl, NI: this.imageSide };
    if (id === 'draw' || id === 'clad' || id === 'crowd') {
      const module = dev.createShaderModule({ code: id === 'draw' ? DRAW(M) : FIELD_DRAW(id === 'clad'), label: 'draw ' + kin });
      p = dev.createRenderPipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [this.ld] }),
        vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: fmt }], constants: { NS: id === 'draw' ? side : Number(kin), NA: this.nw, NV: this.nfl } },
        primitive: { topology: 'triangle-list' } });
    } else {
      const wave = id === 'wave' || id === 'advw';
      const body = { trk: TRACK, iseed: IMAGE, adv: ADV, advw: ADV, splat: SPLAT, rd: RDK, wave: WAVE, wfill: WFILL, red: RED }[id];
      const L = SPEC[id === 'advw' ? 'adv' : id];
      const code = HEADER(wave || id === 'trk' ? 'vec4f' : 'vec2f', wave ? 'vec2f' : 'vec4f') + L.wgsl + (id === 'adv' || id === 'advw' || id === 'trk' ? '' : M.wgsl) + body;
      const module = dev.createShaderModule({ code, label: id + ' ' + kin });
      const c = id === 'trk' ? { ...n, NS: this.side } : wave ? { NS: this.nw, NA: this.ngs, NV: this.nfl, NI: this.imageSide } : n;
      p = dev.createComputePipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [this.lc] }),
        compute: { module, entryPoint: 'main', constants: c } });
    }
    this.pipes.set(key, p);
    return p;
  }

  // ---- frame encoder, compute pass, uniform arena ----
  encoder() { this.endCompute(); if (!this.enc) this.enc = this.dev.createCommandEncoder(); return this.enc; }
  compute() { if (!this.cp) { this.cp = (this.enc || (this.enc = this.dev.createCommandEncoder())).beginComputePass(); } return this.cp; }
  endCompute() { if (this.cp) { this.cp.end(); this.cp = null; } }
  uni(spec, params, extra?) {
    if (this.aUsed + spec.size > this.arenaData.byteLength - UBIND) this.flush();
    const off = this.aUsed;
    new Uint8Array(this.arenaData, off, spec.size).fill(0);
    pack(spec, params, this.af, this.ai, this.au, off);
    if (extra) pack(spec, extra, this.af, this.ai, this.au, off);
    this.aUsed += Math.ceil(spec.size / 256) * 256;
    return off;
  }
  bid(b) { let i = this.ids.get(b); if (i === undefined) { i = ++this.nid; this.ids.set(b, i); } return i; }
  group(src, dst, aux, blk = this.blk) {
    const key = [src, dst, aux, this.vel, blk].map((b) => this.bid(b)).join(',');
    let g = this.groups.get(key);
    if (!g) {
      g = this.dev.createBindGroup({ layout: this.lc, entries: [
        { binding: 0, resource: { buffer: this.arena, size: UBIND } }, { binding: 1, resource: { buffer: src } }, { binding: 2, resource: { buffer: dst } },
        { binding: 3, resource: { buffer: this.vel } }, { binding: 4, resource: { buffer: aux } }, { binding: 5, resource: { buffer: this.img } },
        { binding: 6, resource: { buffer: blk } }] });
      this.groups.set(key, g);
    }
    return g;
  }
  setVel(b: GPUBuffer) { this.vel = b; this.groups.clear(); }

  // A two-field compute pass with optional auxiliary storage, sharing the frame's uniform arena.
  kernel(name, body, spec, params, src, dst, aux, side, auxSide, gx = side/16, gy = side/16) {
    const key = name + ':' + side + ':' + auxSide;
    if (!this.pipes.has(key)) {
      const module = this.dev.createShaderModule({ label: name, code: HEADER(name === 'resample' ? 'vec2f' : 'vec4f','vec4f') + spec.wgsl + body });
      this.pipes.set(key, this.dev.createComputePipeline({
        layout: this.dev.createPipelineLayout({ bindGroupLayouts: [this.lc] }),
        compute: { module, constants: { NS: side, NA: auxSide, NV: this.nfl, NI: this.imageSide } }
      }));
    }
    const off = this.uni(spec,params);
    const cp = this.compute();
    cp.setPipeline(this.pipes.get(key));
    cp.setBindGroup(0,this.group(src,dst,aux),[off]);
    cp.dispatchWorkgroups(gx,gy);
  }
  vibration(side, modes, count) {
    if (!this.plate) {
      this.plateSide = side;
      this.plate = this.dev.createBuffer({ size: side*side*16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    }
    this.kernel('claf',PLATE,SPEC.claf,{ uM: modes, uN: count },this.wave.s[0],this.plate,this.wave.s[1],side,side);
  }
  // ---- passes ----
  // the WebGL pass() equivalent; consecutive rd passes with the same params object are batched KS per dispatch
  pass(id, kin, params, field = 'chem', toScreen = false) {
    if (this.lost) return;
    if (this.pend && !(id === 'rd' && this.pend.params === params && this.pend.kin === kin)) this.flushRd();
    if (id === 'rd') { if (this.pend) this.pend.n++; else this.pend = { kin, params, n: 1 }; return; }
    if (id === 'draw') return this.draw(kin, params);
    if (id === 'clad') return this.draw(this.plateSide,params,undefined,undefined,'clad',this.plate);
    if (id === 'sand' || id === 'sseed') {
      const f = this.particles;
      this.kernel(id,id === 'sand' ? SAND : POUR,SPEC[id],params,f.s[f.cur],f.s[1-f.cur],
        this.plate || this.wave.s[0],this.side,this.plateSide || this.nw);
      f.cur = 1-f.cur;
      return;
    }
    if (!COMPUTE.has(id)) { if (!this.warned.has(id)) { this.warned.add(id); console.warn('WebGPU backend: pass "' + id + '" is not ported yet; skipped'); } return; }
    const wave = field === 'wave', F = id === 'trk' ? this.particles : wave ? this.wave : this.chem, A = wave ? this.chem : this.wave;
    const pid = id === 'adv' && wave ? 'advw' : id;
    const off = this.uni(SPEC[pid === 'advw' ? 'adv' : id], params);
    const n = id === 'trk' ? this.side : wave ? this.nw : this.ngs;
    const cp = this.compute();
    cp.setPipeline(this.pipe(pid, kin));
    cp.setBindGroup(0, this.group(F.s[F.cur], F.s[1 - F.cur], A.s[A.cur]), [off]);
    cp.dispatchWorkgroups(Math.ceil(n / 16), Math.ceil(n / 16));
    F.cur = 1 - F.cur;
  }
  flushRd() {
    const p = this.pend; this.pend = null; if (!p) return;
    const F = this.chem, A = this.wave, pipe = this.pipe('rd', p.kin);
    for (let left = p.n; left > 0; left -= KS) {
      const off = this.uni(SPEC.rd, p.params, { uSteps: Math.min(KS, left) });
      const cp = this.compute();
      cp.setPipeline(pipe);
      cp.setBindGroup(0, this.group(F.s[F.cur], F.s[1 - F.cur], A.s[A.cur]), [off]);
      cp.dispatchWorkgroups(Math.ceil(this.ngs / TS), Math.ceil(this.ngs / TS));
      F.cur = 1 - F.cur;
    }
  }
  setParticles(side: number, data: Float32Array | null) {
    this.flush();
    for (const b of this.particles?.s || []) b.destroy();
    this.groups.clear();
    this.side = side;
    this.particles = { cur: 0, s: [0,1].map(() => {
      const b = this.dev.createBuffer({ size: side*side*16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      if (data) this.dev.queue.writeBuffer(b, 0, data);
      return b;
    }) };
  }
  makeTrail(w, h) {
    return this.dev.createTexture({ size: [w,h], format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
  }
  trailPipe(kind: 'fade' | 'line-list' | 'point-list') {
    if (!this.pipes.has(kind)) {
      const fade = kind === 'fade';
      const module = this.dev.createShaderModule({ label: kind, code: fade ? FULLSCREEN +
        '@fragment fn fs() -> @location(0) vec4f { return vec4f(0); }' : POINTS });
      const blend: GPUBlendComponent = fade ? { srcFactor: 'zero', dstFactor: 'constant' } : { srcFactor: 'one', dstFactor: 'one' };
      this.pipes.set(kind, this.dev.createRenderPipeline({ layout: 'auto',
        vertex: { module, constants: fade ? {} : { NV: this.nfl } },
        primitive: { topology: fade ? 'triangle-list' : kind },
        fragment: { module, targets: [{ format: 'rgba16float', blend: { color: blend, alpha: blend } }] } }));
    }
    return this.pipes.get(kind);
  }
  fade(w, h, factor) {
    if (this.trail.width !== w || this.trail.height !== h) {
      this.trail.destroy(); this.trail = this.makeTrail(w, h); this.groups.clear(); factor = 0;
    }
    const rp = this.encoder().beginRenderPass({ colorAttachments: [{ view: this.trail.createView(),
      loadOp: factor ? 'load' : 'clear', clearValue: [0,0,0,0], storeOp: 'store' }] });
    if (factor) {
      rp.setPipeline(this.trailPipe('fade')); rp.setBlendConstant([factor,factor,factor,factor]); rp.draw(3);
    }
    rp.end();
  }
  points(params, tiles, lines) {
    const { s, cur } = this.particles;
    const offsets = [this.uni(SPEC.pt, params, { uLine: 0, uPer: params.uPer || 1 })];
    if (lines) offsets.push(this.uni(SPEC.pt, params, { uLine: 1, uPer: params.uPer || 1 }));
    const rp = this.encoder().beginRenderPass({ colorAttachments: [{ view: this.trail.createView(), loadOp: 'load', storeOp: 'store' }] });
    for (let line = lines ? 1 : 0; line >= 0; line--) {
      const pipe = this.trailPipe(line ? 'line-list' : 'point-list');
      const group = this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.arena, offset: offsets[line], size: UBIND } },
        { binding: 1, resource: { buffer: s[1-cur] } }, { binding: 2, resource: { buffer: s[cur] } },
        { binding: 3, resource: { buffer: this.vel } }] });
      rp.setPipeline(pipe); rp.setBindGroup(0, group); rp.draw(this.side*this.side*(line+1), tiles);
    }
    rp.end();
  }

  // Build only the levels read by the three glow taps (2, 3.5, 5).
  lensSource(w, h) {
    if (this.picture?.width !== w || this.picture.height !== h) {
      this.picture?.destroy();
      const mipLevelCount = Math.min(6, 1 + Math.floor(Math.log2(Math.max(w,h))));
      this.picture = this.dev.createTexture({ size: [w,h], mipLevelCount, format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      this.levels = Array.from({ length: mipLevelCount }, (_, baseMipLevel) =>
        this.picture.createView({ baseMipLevel, mipLevelCount: 1 }));
      this.sampler ||= this.dev.createSampler({ addressModeU: 'mirror-repeat', addressModeV: 'mirror-repeat',
        magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
    }
    return this.levels[0];
  }
  screenPass(src: GPUTextureView, view: GPUTextureView, fmt: GPUTextureFormat, params?) {
    const key = params ? 'lens:'+fmt : 'downsample';
    if (!this.pipes.has(key)) {
      const module = this.dev.createShaderModule({ label: key, code: params ? LENS : DOWNSAMPLE });
      this.pipes.set(key, this.dev.createRenderPipeline({ layout: 'auto', vertex: { module },
        fragment: { module, targets: [{ format: fmt }] } }));
    }
    const pipe = this.pipes.get(key);
    const entries: GPUBindGroupEntry[] = [{ binding: 1, resource: src }, { binding: 2, resource: this.sampler }];
    if (params) entries.push({ binding: 0, resource: { buffer: this.arena, offset: this.uni(SPEC.lens, params), size: UBIND } });
    const rp = this.encoder().beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: [0,0,0,1], storeOp: 'store' }] });
    rp.setPipeline(pipe); rp.setBindGroup(0, this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
    rp.draw(3); rp.end();
  }
  lens(params, target?: GPUTextureView) {
    if (!this.picture) return;
    if (params.uBloom) for (let i = 1; i < this.levels.length; i++)
      this.screenPass(this.levels[i-1], this.levels[i], 'rgba8unorm');
    this.screenPass(this.picture.createView(), target || this.ctx.getCurrentTexture().createView(),
      target ? 'rgba8unorm' : this.format, params);
    this.flush();
  }
  // the picture into the canvas (or into `target`, a texture view of format fmt, for tests); ends the frame
  draw(kin, params, target?: GPUTextureView, fmt?: GPUTextureFormat, kind = 'draw', field?: GPUBuffer) {
    this.flushRd();
    if (!target && !this.ctx) { this.flush(); return; }
    const post = !target && this.needsLens?.();
    const view = target || (post ? this.lensSource(params.uRes[0], params.uRes[1]) : this.ctx.getCurrentTexture().createView());
    // smoothing: with more than ~1.4 chemistry cells per screen pixel, draw a 2^j-box-averaged copy
    // (2^j ≈ cells per pixel; every kinetics' H is linear, so this is the pixel average of H)
    let side = this.ngs, cell = 1;
    if (kind === 'draw' && (params.smooth ?? this.smooth)) {
      const k = this.ngs / (params.uZoom * Math.min(params.uRes[0], params.uRes[1]));
      const j = Math.min(Math.log2(this.ngs / 64), Math.max(0, Math.floor(Math.log2(k) + 0.5)));
      if (j >= 1) {
        side = this.ngs >> j; cell = 1 << j;
        const size = (this.ngs / 2) ** 2 * 8;
        if (this.disp?.size !== size) { this.disp?.destroy(); this.disp = this.dev.createBuffer({ label: 'disp', size, usage: GPUBufferUsage.STORAGE }); }
        this.kernel('resample', RESAMPLE, SPEC.red, {}, this.chem.s[this.chem.cur], this.disp, this.wave.s[this.wave.cur], side, this.ngs, Math.ceil(side / 16), Math.ceil(side / 16));
        field = this.disp;
      }
    }
    const pipe = this.pipe(kind, kin, post ? 'rgba8unorm' : fmt || this.format, side);
    const off = this.uni(SPEC.draw, params, { uCell: cell });
    field ||= this.chem.s[this.chem.cur];
    const key = 'draw' + this.bid(field) + ',' + this.bid(this.vel) + ',' + this.bid(this.wave.s[this.wave.cur]);
    let g = this.groups.get(key);
    if (!g) {
      g = this.dev.createBindGroup({ layout: this.ld, entries: [
        { binding: 0, resource: { buffer: this.arena, size: UBIND } }, { binding: 1, resource: { buffer: field } },
        { binding: 2, resource: this.trail.createView() },
        { binding: 3, resource: { buffer: this.vel } }, { binding: 4, resource: { buffer: this.wave.s[this.wave.cur] } }] });
      this.groups.set(key, g);
    }
    const rp = this.encoder().beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    rp.setPipeline(pipe); rp.setBindGroup(0, g, [off]); rp.draw(3); rp.end();
    if (!post) this.flush();
  }
  // submit everything recorded so far (uniforms first), then run the after-submit hooks (readbacks)
  flush() {
    this.flushRd(); this.endCompute();
    if (this.aUsed) { this.dev.queue.writeBuffer(this.arena, 0, this.arenaData, 0, this.aUsed); this.aUsed = 0; }
    if (this.enc) { this.dev.queue.submit([this.enc.finish()]); this.enc = null; }
    const a = this.after; this.after = [];
    for (const f of a) f();
  }

  // ---- coverage readout: block means of (H, H², u, COV) → cb(mean H, mean H², mean COV), a frame or two late ----
  measure(kin, cb) {
    if (this.redBusy || this.lost) return false;
    this.flushRd();
    const off = this.uni(SPEC.red, {}), cp = this.compute(), nb = this.ngs / 8;
    cp.setPipeline(this.pipe('red', kin));
    cp.setBindGroup(0, this.group(this.chem.s[this.chem.cur], this.chem.s[1 - this.chem.cur], this.wave.s[this.wave.cur]), [off]);
    cp.dispatchWorkgroups(Math.ceil(nb / 8), Math.ceil(nb / 8));
    this.encoder().copyBufferToBuffer(this.blk, 0, this.redStage, 0, this.blk.size);
    const stage = this.redStage;
    this.redBusy = true;
    this.after.push(() => {
      stage.mapAsync(GPUMapMode.READ).then(() => {
        if (this.redStage !== stage || this.lost) { stage.unmap(); return; }
        const b = new Float32Array(this.redStage.getMappedRange()), n = nb * nb;
        let m = 0, m2 = 0, cv = 0;
        for (let i = 0; i < n; i++) { m += b[4 * i]; m2 += b[4 * i + 1]; cv += b[4 * i + 3]; }
        this.redStage.unmap(); this.redBusy = false;
        cb(m / n, m2 / n, cv / n);
      }).catch(() => { if (this.redStage === stage) this.redBusy = false; });
    });
    return true;
  }

  // ---- state ----
  private resample(src: GPUBuffer, oldSide: number) {
    this.kernel('resample', RESAMPLE, SPEC.red, {}, src, this.chem.s[0], this.wave.s[0], this.ngs, oldSide);
    this.chem.cur = 0;
    this.flush();
  }

  resizeChem(n: number) {
    if (n === this.ngs || this.lost) return;
    if (![512,1024,2048].includes(n)) throw Error('Unsupported chemistry grid');
    this.flush();
    const { chem, ngs, blk, redStage } = this;
    const make = (size: number, label: string) => this.dev.createBuffer({ label, size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.ngs = n;
    this.chem = { s: [make(n*n*8,'chem0'), make(n*n*8,'chem1')], cur: 0 };
    this.blk = make((n/8)**2*16,'blk');
    this.redStage = this.dev.createBuffer({size:this.blk.size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    this.redBusy = false;
    this.resample(chem.s[chem.cur], ngs);
    this.groups.clear();
    for (const b of [...chem.s, blk, redStage]) b.destroy();
  }

  // chemistry from RGBA float data (as the WebGL texture uploads it: .xy used)
  setChem(rgba: Float32Array) {
    this.flush();
    const n2 = rgba.length / 4, side = Math.sqrt(n2);
    if (!Number.isInteger(side) || side > this.ngs || (side & (side-1))) throw Error('Invalid seed size');
    const d = new Float32Array(2 * n2);
    for (let i = 0; i < n2; i++) { d[2 * i] = rgba[4 * i]; d[2 * i + 1] = rgba[4 * i + 1]; }
    if (side !== this.ngs) {
      this.dev.queue.writeBuffer(this.chem.s[1], 0, d);
      this.resample(this.chem.s[1], side);
    } else for (const b of this.chem.s) this.dev.queue.writeBuffer(b, 0, d);
  }
  setWave(rgba: Float32Array) { for (const b of this.wave.s) this.dev.queue.writeBuffer(b, 0, rgba); }
  clearWave() { const z = new Float32Array(this.nw * this.nw * 4); for (const b of this.wave.s) this.dev.queue.writeBuffer(b, 0, z); }
  setImage(mask: Float32Array) { this.dev.queue.writeBuffer(this.img, 0, mask); }
  async read(buf: GPUBuffer) {
    this.flush();
    const st = this.dev.createBuffer({ size: buf.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = this.dev.createCommandEncoder(); e.copyBufferToBuffer(buf, 0, st, 0, buf.size); this.dev.queue.submit([e.finish()]);
    await st.mapAsync(GPUMapMode.READ); const out = new Float32Array(st.getMappedRange().slice(0)); st.unmap(); st.destroy();
    return out;
  }
  // chemistry as RGBA (z = 0, w = 1, as the WebGL texture after a reaction step) and the wave field (tests)
  async readChem() { this.flushRd(); const n2 = this.ngs * this.ngs, c = await this.read(this.chem.s[this.chem.cur]), o = new Float32Array(4 * n2);
    for (let i = 0; i < n2; i++) { o[4 * i] = c[2 * i]; o[4 * i + 1] = c[2 * i + 1]; o[4 * i + 3] = 1; } return o; }
  async readWave() { this.flushRd(); return this.read(this.wave.s[this.wave.cur]); }   // (flush first: a batch moves .cur)
}

// ---- the GPU fluid behind SpectralFluid's interface (src/state.ts swaps it in for the stirred mode) ----
// advance() records into the frame's encoder and returns the substep count of a recent frame; u, v, w, urms, wrms,
// umax come back asynchronously (one or two frames late) from small readbacks queued after each frame's submit.
export class FluidLink {
  declare gf: any; declare st: StirGPU; declare n: number;
  declare u: Float64Array; declare v: Float64Array; declare w: Float64Array;
  declare urms: number; declare wrms: number; declare umax: number; declare nsub: number;
  declare speed: number; declare lastT: number;
  declare did: boolean; declare ring: { c: GPUBuffer, v: GPUBuffer, busy: boolean }[];
  constructor(gf, st: StirGPU) {
    this.gf = gf; this.st = st; this.n = gf.n;
    const n2 = gf.n * gf.n; this.u = new Float64Array(n2); this.v = new Float64Array(n2); this.w = new Float64Array(n2);
    this.urms = 0; this.wrms = 0; this.umax = 0; this.nsub = 1; this.did = false; this.speed = 1; this.lastT = 0;
    const R = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    this.ring = [0, 1, 2].map(() => ({ c: st.dev.createBuffer({ size: 64, usage: R }), v: st.dev.createBuffer({ size: n2 * 16, usage: R }), busy: false }));
  }
  get shells() { return this.gf.shells; }
  get bands() { return this.gf.bands; }
  setShells(s) { this.gf.setShells(s); }
  kickBand(b) { this.gf.kickBand(b); }
  reset() { this.gf.reset(); this.u.fill(0); this.v.fill(0); this.w.fill(0); this.urms = this.wrms = this.umax = 0; }
  addVortex(x0, y0, wpk, sigma) { this.gf.addVortex(x0, y0, wpk, sigma); }
  advance(T, amps, gain) {
    this.gf.advance(T, amps, gain, this.st.encoder()); this.did = true; this.lastT = T;
    this.st.after.push(() => this.gf.afterSubmit());   // the substep cap's GPU timing
    return this.nsub;
  }
  synthesize() {
    if (!this.did) { this.gf.advance(0, [], 0, this.st.encoder()); this.lastT = 0; }   // applies pending jog vortices, re-synthesizes
    this.did = false;
    const T = this.lastT, gf = this.gf;
    const r = this.ring.find((x) => !x.busy); if (!r) return;
    const e = this.st.encoder();
    e.copyBufferToBuffer(this.gf.buf.ctrl, 0, r.c, 0, 64); e.copyBufferToBuffer(this.gf.buf.vel, 0, r.v, 0, r.v.size);
    r.busy = true;
    this.st.after.push(() => {
      Promise.all([r.c.mapAsync(GPUMapMode.READ), r.v.mapAsync(GPUMapMode.READ)]).then(() => {
        const cb = r.c.getMappedRange(), c = new Float32Array(cb), cu = new Uint32Array(cb), v = new Float32Array(r.v.getMappedRange());
        this.umax = c[0]; this.nsub = cu[4] || 1; this.urms = c[12]; this.wrms = c[13];
        if (this.gf === gf) gf.umaxHint = this.umax;
        // fluid time done / asked (nsub·dt / T; dt < T/nsub only when capped), smoothed over a few frames
        if (T > 0) this.speed += (Math.min(1, (cu[4] || 1) * c[5] / T) - this.speed) * 0.3;
        for (let i = 0; i < this.u.length; i++) { this.u[i] = v[4 * i]; this.v[i] = v[4 * i + 1]; this.w[i] = v[4 * i + 2]; }
        r.c.unmap(); r.v.unmap(); r.busy = false;
      }).catch((e) => { console.warn('FluidLink readback:', e); if (r.c.mapState === 'mapped') r.c.unmap(); if (r.v.mapState === 'mapped') r.v.unmap(); r.busy = false; });
    });
  }
}
