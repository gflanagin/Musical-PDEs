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
import { surfaceShader, mirror, noMirror, surfaceLight, strips, segments } from './geometry.ts';
import { scenery, sceneryFields } from './scenery.ts';
import { uniformPath } from './domain.ts';
import { surfaceMetric, type MetricSettings } from './metric.ts';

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
export const lensFields: [string, string][] = [['uRes','v2'], ['uMir','i'], ['uN','f'], ['uRot','f'], ['uTw','f'], ['uExp','f']];
const SPEC = {
  claf: layout([['uM','a4:128'], ['uN','i']]),
  sseed: layout([['uSeed','f'], ['uImgOn','f'], ['uInv','f']]),
  sand: layout([['uDt','f'], ['uKap','f'], ['uChi','f'], ['uEps','f'], ['uSeed','f'], ['uStir','f'], ['uSub','i']]),
  lens: layout([...lensFields, ['uBloom','f'], ['uSpan','v2'], ['uLayer','i']]),
  surface: layout([['res','v2'], ['shape','i'], ['exterior','i'], ['phase','f'], ['fov','f'], ['roll','f'],
    ['bend','f'], ['tiles','f'], ['tilt','f'], ['distance','f'], ['lobes','f'], ['depth','f'], ['twists','f'],
    ['displace','f'], ['wind','v2'], ['radius','f'], ['copies','f'], ['clipScale','v2'], ['boundary','i'], ['across','f'],
    ['material','i'], ['angle','f'], ['focus','f'], ['grid','v2'], ['turns','f'], ['behind','f'], ['eyeX','v3'], ['eyeY','v3'], ['eyeZ','v3']]),
  blur: layout([['step','v2'], ['sigma','f'], ['taps','i']]),
  trk: layout([['uH','f'], ['uDt','f'], ['uSeed','f'], ['uNG','f'], ['uPush','v2'], ['uSub','i']]),
  pt: layout([['uRes','v2'], ['uT0','v2'], ['uZoom','f'], ['uWs','f'], ['uUs','f'], ['uA','f'], ['uHue','f'],
    ['uPer','f'], ['uTN','u'], ['uCol','i'], ['uLine','u'], ['uCm','a3:16'], ['uCmN','i'], ['uPeriod','f'], ['uBC','i'], ['uStretch','v2']]),
  iseed: layout([['uInv','f'], ['uP','f'], ['uAll','f'], ['uFrame','u']]),
  adv: layout([['uDisp', 'f'], ['uHold', 'f'], ['uInv', 'f'], ['uPush', 'v2']]),
  rd: layout([['uP', 'f'], ['uQ', 'f'], ['uKap', 'f'], ['uWs', 'f'], ['uSg', 'f'], ['uBeta', 'f'], ['uE0', 'f'], ['uImgK', 'f'],
    ['uQoff', 'f'], ['uInv', 'f'], ['uSteps', 'u'], ['uSS', 'v2'], ['uLo', 'v2'], ['uHi', 'v2'], ['uFraction','f']]),
  splat: layout([['uS', 'a4:8'], ['uCount', 'i'], ['uSS', 'v2']]),
  wave: layout([['uDt', 'f'], ['uC0', 'f'], ['uGam', 'f'], ['uM2', 'f'], ['uAlpha', 'f'], ['uLam', 'f'], ['uWs', 'f'], ['uSrc', 'v4']]),
  wfill: layout([['uMu', 'f'], ['uDt', 'f'], ['uE0', 'f'], ['uRip', 'f'], ['uSS', 'v2'], ['uLo', 'v2'], ['uHi', 'v2']]),
  red: layout([['uPad', 'f']]),
  draw: layout([['uRes', 'v2'], ['uZoom', 'f'], ['uTrOn', 'f'], ['uFocus', 'f'], ['uHue', 'f'], ['uTint', 'v2'], ['uMaterial', 'i'],
    ['uAngle', 'f'], ['uDetail', 'v3'], ['uRelief', 'f'], ['uFlash', 'f'], ['uView', 'i'], ['uWaveVis', 'f'], ['uE0', 'f'],
    ['uCm', 'a3:16'], ['uCmN', 'i'], ['uVib','f'], ['uFlatSand','i'], ['uMref','f'], ['uCell','f'], ['uPeriod','f'], ['uGeometry','i']]),
};
const UBIND = 2304;           // uniform binding size (≥ every struct above)

// ---- shared WGSL ----
// T: the field's element type (vec2f chemistry, vec4f waves); X: the aux field's (the other one)
// Cell centres, including negative indices and corners. Crossing a vertical
// seam reflects y. A Möbius edge uses even extension (zero normal flux).
const chart = (bc: number) => `
const BC = ${bc};
// Cell-centred rectangular chart. Quotient parity counts edge crossings,
// including negative indices and backtraces crossing more than one tile.
fn chartCell(q: vec2i, size: vec2i) -> vec2i {
  if (size.x==size.y && (size.x & (size.x-1))==0) { return wrap(q,size.x); }
  if (all(q>=vec2i(0)) && all(q<size)) { return q; }
  var w = ((q%size)+size)%size;
  if (BC!=0) {
    let turns = (q-w)/size;
    if (((turns.x & 1)!=0) != (BC==4 && (turns.y & 1)!=0)) { w.y = size.y-1-w.y; }
  }
  return w;
}
fn wrap(q: vec2i, n: i32) -> vec2i {
  var w = q & vec2i(n-1);
  if (BC!=0) {
    if (((q.x & n)!=0) != (BC==4 && (q.y & n)!=0)) { w.y = n-1-w.y; }
  }
  return w;
}
fn fold(x: vec2f) -> vec2f {
  var y = fract(x);
  if (BC!=0 && ((fract(x.x*0.5)>=0.5) != (BC==4 && fract(x.y*0.5)>=0.5))) { y.y = 1.0-y.y; }
  return y;
}
fn delta(x: vec2f, center: vec2f, extent: vec2f) -> vec2f {
  var d = fract(x-center+0.5)-0.5;
  if (BC!=0) {
    let dx = x.x-center.x;
    d = vec2f(dx,x.y-center.y);
    var other = vec2f(dx-select(-1.0,1.0,dx>=0.0),x.y+center.y-1.0);
    if (BC==5) { d.y = fract(d.y+0.5)-0.5; other.y = fract(other.y+0.5)-0.5; }
    if (dot(other*extent,other*extent)<dot(d*extent,d*extent)) { d = other; }
  }
  return d;
}`;
// Velocity sampling, shared by every pass that reads the flow. The square flow (FCOV = 0) wraps as the chart does,
// mirroring v across a reversed seam. A rectangle or double cover matched to the chart (FCOV = 1) is plainly
// periodic: the chart is its first FX × FY share, so a point past a seam reads the cover's image of it.
const FLOW = `
override NVX: i32 = 64; override NVY: i32 = 64;   // velocity grid
override FX: f32 = 1.0; override FY: f32 = 1.0;    // the chart's share of the flow domain
override VSX: f32 = 1.0; override VSY: f32 = 1.0;  // chart length per flow length, relative to the square chart
override FCOV: i32 = 0;
fn velAt(q: vec2i) -> vec4f {
  if (FCOV!=0) { return vel[(q.y & (NVY-1))*NVX + (q.x & (NVX-1))]; }
  let w = wrap(q,NVX); var v = vel[w.y*NVX+w.x];
  if (BC!=0) {
    if (w.y!=(q.y & (NVX-1))) { v.y = -v.y; }
    if (BC==4) { v.y *= smoothstep(0.0,2.0,f32(min(w.y,NVX-1-w.y))); }
  }
  return v;
}
// bilinear at chart uv, velocity nodes at k/NV (texture(uVel, uv + ½/NV) with LINEAR and REPEAT in WebGL)
fn velC(uv: vec2f) -> vec4f { let t = uv*vec2f(FX*f32(NVX), FY*f32(NVY)); let fl = floor(t); let f = t - fl; let i = vec2i(fl);
  return mix(mix(velAt(i), velAt(i + vec2i(1, 0)), f.x), mix(velAt(i + vec2i(0, 1)), velAt(i + vec2i(1, 1)), f.x), f.y); }`;
export const HEADER = (T, X, bc = 0) => `
alias T = ${T};
override NS: i32 = 512; override NY: i32 = 512;
override NA: i32 = 256; override AY: i32 = 256;
override NI: i32 = 512;   // image side
@group(0) @binding(1) var<storage, read> src: array<${T}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${T}>;
@group(0) @binding(3) var<storage, read> vel: array<vec4f>;
@group(0) @binding(4) var<storage, read> aux: array<${X}>;
@group(0) @binding(5) var<storage, read> img: array<f32>;
${chart(bc)}
fn fc(q: vec2i) -> T { let w = chartCell(q, vec2i(NS,NY)); return src[w.y*NS + w.x]; }
fn ax(q: vec2i) -> ${X} { let w = wrap(q, NA); return aux[w.y*NA + w.x]; }
fn badf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }   // inf or NaN
fn bad2(v: vec2f) -> bool { return badf(v.x) || badf(v.y); }
${FLOW}
// vorticity for the kinetics. It is a pseudoscalar: on a twisted cover its sign flips across the chart seam, so
// fade its effect out over the last few cells before the seam.
fn omegaC(uv: vec2f) -> f32 {
  var w = velC(uv).z;
  if (FCOV!=0 && BC!=0) { let x = fract(uv.x); w *= smoothstep(0.0, 6.0, min(x, 1.0-x)*f32(NS)); }
  return w;
}
fn imgAt(q: vec2i) -> f32 { let w = wrap(q, NI); return img[w.y*NI + w.x]; }
fn imgUV(uv: vec2f) -> f32 { let t = uv*f32(NI) - 0.5; let fl = floor(t); let f = t - fl; let i = vec2i(fl);
  return mix(mix(imgAt(i), imgAt(i + vec2i(1, 0)), f.x), mix(imgAt(i + vec2i(0, 1)), imgAt(i + vec2i(1, 1)), f.x), f.y); }
fn th(x: f32) -> f32 { return tanh(clamp(x, -20.0, 20.0)); }   // some backends give NaN for large |x|
`;
export const CELL = `@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= u32(NS) || g.y >= u32(NY)) { return; }
  let p = vec2i(g.xy); let pc = vec2f(g.xy) + 0.5; let ix = g.y*u32(NS) + g.x;`;

// A separable box at least one source cell wide. Integrating its overlap
// gives linear interpolation on expanding axes and area filtering on shrinking axes.
const RESAMPLE = `
${CELL}
  let ratio = vec2f(f32(NA),f32(AY))/vec2f(f32(NS),f32(NY));
  let width = max(ratio,vec2f(1));
  let lo = pc*ratio-0.5*width; let hi = pc*ratio+0.5*width;
  var sum = vec2f(0);
  for (var y=i32(floor(lo.y)); y<i32(ceil(hi.y)); y++) {
    for (var x=i32(floor(lo.x)); x<i32(ceil(hi.x)); x++) {
      let a = vec2f(f32(x),f32(y));
      let weight = min(a+1.0,hi)-max(a,lo);
      let w = chartCell(vec2i(x,y),vec2i(NA,AY));
      sum += src[w.y*NA+w.x]*(weight.x*weight.y);
    }
  }
  dst[ix] = sum/(width.x*width.y);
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
  let n = vec2f(f32(NS),f32(NY)); let k = vec2i(n/12.0 + 0.5); let spacing = n/vec2f(k);
  let c0 = vec2i(floor(pc/spacing));
  for (var j=-1; j<=1; j++) { for (var i=-1; i<=1; i++) {
    let c = vec2u(chartCell(c0 + vec2i(i,j),k));
    let center = (vec2f(c)+0.5+0.6*(vec2f(hash01(c,1u),hash01(c,2u))-0.5))*spacing;
    var m = imgUV(center/n);
    if (u.uInv > 0.5) { m = 1.0-m; }
    m = smoothstep(0.4,0.8,m);
    if (m <= 0.0 || hash01(c,u.uFrame+7u) >= u.uP*m) { continue; }
    if (u.uAll < 0.5 && COV(fc(vec2i(center))) > 0.5) { continue; }
    let d = delta(pc/n,center/n,n)*n;
    let w = 1.0-smoothstep(2.75,5.0,length(d));
    if (w>0.0) { s = SPL(s,w,d); }
  } }
  dst[ix] = s;
}`;

const PUSH = `fn phB(x: vec2f) -> f32 { let y = x - 0.5; let fl = floor(y); let f = y - fl; let i = vec2i(fl);
  return mix(mix(ax(i).x, ax(i + vec2i(1, 0)).x, f.x), mix(ax(i + vec2i(0, 1)).x, ax(i + vec2i(1, 1)).x, f.x), f.y); }
fn push(pc: vec2f) -> vec2f {
  if (u.uPush.x == 0.0) { return vec2f(0.0); }
  let x = pc*f32(NA)/vec2f(f32(NS),f32(NY));
  let gr = 0.5*vec2f(phB(x + vec2f(1, 0)) - phB(x - vec2f(1, 0)), phB(x + vec2f(0, 1)) - phB(x - vec2f(0, 1)));
  let d = u.uPush.x*gr; let L = length(d); let Lm = u.uPush.y;
  if (badf(L)) { return vec2f(0.0); }
  if (L > Lm) { return d*(Lm/L); }
  return d;
}`;

// RK2 backtrace, image hold, shockwave push and clamped Catmull-Rom resampling.
const ADV = `
fn vel2(pc: vec2f) -> vec2f { let uv=pc/vec2f(f32(NS),f32(NY)); var v = velC(uv).xy;
  if (u.uHold > 0.0) { var m = imgUV(uv); if (u.uInv > 0.5) { m = 1.0 - m; } v *= 1.0 - u.uHold*m; }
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
  let scale = vec2f(f32(NS)*VSX,f32(NY)*VSY)/sqrt(f32(NS*NY));
  let pm = pc - 0.5*u.uDisp*scale*vel2(pc);
  dst[ix] = cr(pc - scale*(u.uDisp*vel2(pm) + push(pc)));
}`;
// onset seeds (fsSplat)
const SPLAT = `${CELL}
  var s = fc(p); let n = vec2f(f32(NS),f32(NY));
  for (var i = 0; i < 8; i++) { if (i >= u.uCount) { break; }
    let S = u.uS[i];
    let d = delta(pc/n,S.xy,n)*n;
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
// Corner quadrature for div(J g^-1 grad)/J. Each corner supplies half
// of two edge fluxes and one signed diagonal flux. Neighbours share the
// same conductance, including across the chart seam. Binding 6 is otherwise
// the reduction scratch buffer, unused during reaction steps.
const METRIC = `
@group(0) @binding(6) var<storage, read_write> metricCorners: array<vec4f>;
struct Rates { kinetics: vec2f, axis: vec4f, diag: vec4f }
fn rates(q: vec2i, raw: vec2i, kinetics: vec2f) -> Rates {
  let row = NS+1;
  let i = q.y*row+q.x;
  let sw = metricCorners[i]; let se = metricCorners[i+1];
  let nw = metricCorners[i+row]; let ne = metricCorners[i+row+1];
  let factor = 2.0/(sw.w+se.w+nw.w+ne.w);
  var axis = factor*vec4f(se.x+ne.x,sw.x+nw.x,nw.y+ne.y,sw.y+se.y);
  var diag = factor*vec4f(ne.z,-nw.z,-se.z,sw.z);
  // Ghost rows run backwards on the other sheet and at a reflecting edge.
  if (BC!=0 && q.y!=((raw.y%NY)+NY)%NY) {
    axis = axis.xywz;
    diag = diag.zwxy;
  }
  return Rates(kinetics,axis,diag);
}`;
const RDK = (metric:boolean) => `
${metric ? METRIC : 'struct Rates { kinetics: vec2f }'}
const TS = ${TS}; const KS = ${KS}; const SR = ${SR}; const SR2 = ${SR2};
var<workgroup> Tt: array<vec2f, ${2 * SR2}>;
// load cell i of the region; returns its (local kill rate, reaction clock)
fn setup(i: u32, ox: i32, oy: i32) -> Rates {
  let raw = vec2i(ox + i32(i % u32(SR)), oy + i32(i / u32(SR)));
  let q = chartCell(raw,vec2i(NS,NY));
  Tt[i] = src[q.y*NS + q.x];
  let pc = vec2f(q) + 0.5;
  let uv = pc/vec2f(f32(NS),f32(NY));
  let w = omegaC(uv);
  var ql = u.uQ + u.uKap*th(w*u.uWs);
  if (u.uImgK > 0.0) { var m = imgUV(uv); if (u.uInv > 0.5) { m = 1.0 - m; } ql = mix(ql, u.uQoff, u.uImgK*(1.0 - m)); }
  var sl = u.uSg;
  if (u.uBeta > 0.0) {
    let e = aux[(q.y*NA/NY)*NA + q.x*NA/NS].z;
    let boost = u.uBeta*min(1.0, sqrt(max(e, 0.0)/u.uE0));
    if (!badf(boost)) { sl = clamp(u.uSg + boost, 0.0, 1.0); }
  }
  return ${metric ? 'rates(q,raw,vec2f(ql,sl*u.uFraction))' : 'Rates(vec2f(ql,sl))'};
}
// step s for cell i (read half r, write half wo), inside the region still valid after this step
fn cell(i: u32, s: u32, r: u32, wo: u32, coeff: Rates) {
  let tx = i % u32(SR); let ty = i / u32(SR);
  if (tx > s && tx < u32(SR) - 1u - s && ty > s && ty < u32(SR) - 1u - s) {
    let c = Tt[r + i];
    let k = coeff.kinetics;
    ${metric ? `
    let p = r+i; let north = p+u32(SR); let south = p-u32(SR);
    let lap = coeff.axis.x*(Tt[p+1u]-c) + coeff.axis.y*(Tt[p-1u]-c)
            + coeff.axis.z*(Tt[north]-c) + coeff.axis.w*(Tt[south]-c)
            + coeff.diag.x*(Tt[north+1u]-c) + coeff.diag.y*(Tt[north-1u]-c)
            + coeff.diag.z*(Tt[south+1u]-c) + coeff.diag.w*(Tt[south-1u]-c);`
    : 'let lap = Tt[r + i + 1u] + Tt[r + i - 1u] + Tt[r + i + u32(SR)] + Tt[r + i - u32(SR)] - 4.0*c;'}
    var n = c + k.y*(DL(lap, u.uP, k.x) + R(c, u.uP, k.x));
    if (bad2(n)) { n = u.uSS; }
    Tt[wo + i] = clamp(n, u.uLo, u.uHi);
  }
}
fn store(i: u32, r: u32, ox: i32, oy: i32) {
  let tx = i32(i % u32(SR)); let ty = i32(i / u32(SR));
  if (tx >= KS && tx < KS + TS && ty >= KS && ty < KS + TS) {
    let gx = ox + tx; let gy = oy + ty;
    if (gx < NS && gy < NY) { dst[gy*NS + gx] = Tt[r + i]; }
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
  let b = WM(aux[(q.y*AY/NS)*NA + q.x*NA/NS]);
  let w = omegaC((vec2f(q) + 0.5)/f32(NS));
  return u.uC0*clamp(1.0 - u.uAlpha*(b + u.uLam*th(w*u.uWs)), 0.15, 1.6); }
${CELL}
  let s = fc(p);
  let fE = fc(p + vec2i(1, 0)).x; let fW = fc(p - vec2i(1, 0)).x; let fN = fc(p + vec2i(0, 1)).x; let fS = fc(p - vec2i(0, 1)).x;
  let c = cc(p); let c2 = c*c;
  let cE = cc(p + vec2i(1, 0)); let cW = cc(p - vec2i(1, 0)); let cN = cc(p + vec2i(0, 1)); let cS = cc(p - vec2i(0, 1));
  let lap = 0.5*((cE*cE + c2)*(fE - s.x) + (cW*cW + c2)*(fW - s.x) + (cN*cN + c2)*(fN - s.x) + (cS*cS + c2)*(fS - s.x));
  let n = vec2f(f32(NS)); let d = delta(pc/n,u.uSrc.xy,n)*n;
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
  let q = p*NA/vec2i(NS,NY); let wv = ax(q);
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
  let nb = u32(NS/8); if (g.x >= nb || g.y >= u32(NY/8)) { return; }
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
  var t = select(fract(x),x,BC!=0)*f32(NVX);
  if (FCOV!=0) { t = x*vec2f(FX*f32(NVX), FY*f32(NVY)); }
  let i0 = vec2i(floor(t)); let f = fract(t);
  let wx = weights(f.x); let wy = weights(f.y); var v = vec2f(0);
  for (var j=0; j<4; j++) { for (var i=0; i<4; i++) {
    v += wx[i]*wy[j]*velAt(i0+vec2i(i-1,j-1)).xy;
  } }
  return v*vec2f(VSX,VSY);
}`;

const TRACK = `
${PARTICLE}
${PUSH}
${CELL}
  let s = src[ix]; var x = s.xy; let h = u.uH/f32(u.uSub);
  for (var i=0; i<u.uSub; i++) { x += h*velocity(x+0.5*h*velocity(x)); }
  x = fold(x);
  x += push(x*f32(NS))/u.uNG;
  var age = s.z + u.uDt; var life = s.w;
  if (age>life || bad2(x) || life<=0.0) {
    x = rnd(g.xy,1u); age = 0.0; life = mix(2.0,6.0,rnd(g.xy,2u).x);
  }
  dst[ix] = vec4f(fold(x),age,life);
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
    if (BC!=0) { x = 2.0*fold(x*0.5); }
  }
  if (u.uStir!=0.0) { x += u.uStir*velocity(x*0.5); }
  if (bad2(x)) { x = 2.0*rnd(g.xy,1u); }
  dst[ix] = vec4f(2.0*fold(x*0.5),s.z+u.uDt,s.w);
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
// One direction of the relief's Gaussian blur: taps texels each side, σ in texels (taps = 0 copies).
// The sampler is the surface's, so the blur wraps the way the surface reads the texture.
const BLUR = SAMPLE + SPEC.blur.wgsl + `
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy/vec2f(textureDimensions(picture));
  var sum = textureSampleLevel(picture,linear,uv,0.0).r;
  var total = 1.0;
  for (var k = 1; k <= u.taps; k++) {
    let x = f32(k);
    let w = exp(-0.5*x*x/(u.sigma*u.sigma));
    sum += w*(textureSampleLevel(picture,linear,uv+x*u.step,0.0).r+textureSampleLevel(picture,linear,uv-x*u.step,0.0).r);
    total += 2.0*w;
  }
  return vec4f(sum/total,0.0,0.0,1.0);
}`;
// The lens's map of screen points (src/lens.ts), up to its rotation: pixel → source point, in half short edges, y up.
export const lensMap = `
fn rot(p: vec2f, a: f32) -> vec2f {
  let c = cos(a); let s = sin(a); return vec2f(c*p.x-s*p.y,s*p.x+c*p.y);
}
fn lensPoint(pos: vec2f) -> vec2f {
  let h = 0.5*min(u.uRes.x,u.uRes.y); let rc = length(0.5*u.uRes)/h;
  var p = (pos-0.5*u.uRes)*vec2f(1,-1)/h;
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
  return p;
}`;
const LENS = SAMPLE + SPEC.lens.wgsl + lensMap + `
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let h = 0.5*min(u.uRes.x,u.uRes.y);
  let uv = 0.5 + rot(lensPoint(pos.xy),u.uRot)*vec2f(h,-h)/u.uSpan;
  let source = textureSampleLevel(picture,linear,uv,0.0);
  var color = source.rgb;
  if (u.uBloom>0.0) {
    var glow = vec3f(0);
    for (var i=0; i<3; i++) {
      let blur = textureSampleLevel(picture,linear,uv,2.0+1.5*f32(i)).rgb;
      glow += blur*smoothstep(0.08,0.65,max(blur.x,max(blur.y,blur.z)));
    }
    color += (1.0-color)*glow*(0.65*u.uBloom);
  }
  // A 3D surface keeps its alpha for the background; a flat picture's alpha is a height.
  return vec4f(color,select(1.0,source.a,u.uLayer!=0));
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
override NVX: i32 = 64; override NVY: i32 = 64; override FX: f32 = 1.0; override FY: f32 = 1.0;
fn velAt(q: vec2i) -> vec4f { return vel[(q.y & (NVY-1))*NVX + (q.x & (NVX-1))]; }
fn sampleFlow(x: vec2f) -> vec4f {
  let t=x*vec2f(FX*f32(NVX), FY*f32(NVY)); let i=vec2i(floor(t)); let f=fract(t);
  return mix(mix(velAt(i),velAt(i+vec2i(1,0)),f.x),mix(velAt(i+vec2i(0,1)),velAt(i+vec2i(1,1)),f.x),f.y);
}
struct Point { @builtin(position) pos: vec4f, @location(0) color: vec3f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) tile: u32) -> Point {
  let id = vi >> u.uLine; let b = curr[id]; var p = b.xy;
  if (u.uLine==1u && (vi & 1u)==0u) {
    let a = prev[id]; let d = a.xy-b.xy;
    if (b.z>=a.z) {
      if (u.uBC==0) { p += d-floor(d+0.5); }
      else if (all(abs(d)<vec2f(0.5))) { p += d; }
    }
  }
  let t = u.uT0+vec2f(f32(tile%u.uTN),f32(tile/u.uTN));
  var xy = (p+t*u.uPer-0.5)*u.uZoom*min(u.uRes.x,u.uRes.y)*2.0/u.uRes*u.uStretch;
  if (u.uPeriod>0.0) { xy = (p+t*u.uPer-0.5)*2.0/u.uPeriod; }
  if (u.uBC!=0) {
    xy = p*2.0/u.uPer-1.0;
    // The two-sheet picture has only half a screen of samples per chart.
    xy.x = (xy.x+1.0)*ceil(0.5*u.uRes.x)/u.uRes.x-1.0;
  }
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
// The relief's slopes (ns lights, slope feeds the materials) and the Curvature and Occlusion factors.
struct Terms { ns: vec2f, slope: vec2f, crest: f32, cavity: f32 }
fn surfaceTerms(pc: vec2f, b: f32, gain: f32) -> Terms {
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
  var crest = 1.0;
  if (u.uDetail.y > 0.0) { crest = 1.0 + 0.65*u.uDetail.y*tanh(clamp((4.0*b - xp - xm - yp - ym)*gain*u.uRelief*2.0, -20.0, 20.0)); }
  var hollow = 1.0;
  if (u.uDetail.z > 0.0) { hollow = 1.0 - 0.8*u.uDetail.z*(1.0 - exp(-2.0*cavity)); }
  return Terms(normalSlope, slope, crest, hollow);
}
${surfaceLight}
fn shadeSurface(pc: vec2f, b: f32, c: f32, gain: f32, fwc: f32) -> vec3f {
  let tm = surfaceTerms(pc, b, gain);
  let N = normalize(vec3f(-tm.ns*u.uRelief, 1.0));
  let turn = mat2x2f(cos(u.uAngle), sin(u.uAngle), -sin(u.uAngle), cos(u.uAngle));
  let L = normalize(vec3f(turn*vec2f(-0.45, 0.55), 0.75));
  var col = lightSurface(tint(cmap(c)), c, N, vec3f(0, 0, 1), L, surfaceAux(u.uMaterial, c, length(tm.slope), fwc), u.uMaterial);
  col *= tm.crest;
  col *= tm.cavity;
  return col;
}
// With a 3D surface the draw pass writes a G-buffer instead of a lit picture; the surface pass lights it
// with the mesh's own normals. Slopes are converted from chemistry cells to picture texels (cpp: cells per
// texel along the texture's u and v axes, signed) with the height in texel units.
struct GOut { @location(0) rest: vec4f, @location(1) paint: vec4f, @location(2) slope: vec4f }
fn texelSlope(ns: vec2f, cpp: vec2f) -> vec2f { return ns*u.uRelief*cpp/sqrt(abs(cpp.x*cpp.y)); }`;

// Draw both sheets side by side. Hardware filtering (including displacement
// mipmaps) then sees the correct neighbours across the reversed seam.
const atlas = `
fn chartUV(p: vec2f) -> vec2f {
  return vec2f(fract(2.0*p.x),select(p.y,1.0-p.y,p.x>=0.5));
}`;
const DRAW_FS = `@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fcd = vec2f(pos.x, u.uRes.y - pos.y);      // gl_FragCoord (origin bottom left)
  let n = vec2f(f32(NS),f32(NY));
  var uv = (fcd - 0.5*u.uRes)/min(u.uRes.x, u.uRes.y)/u.uZoom*(min(n.x,n.y)/n) + 0.5;
  if (u.uPeriod>0.0) { uv = (fcd/u.uRes-0.5)*u.uPeriod+0.5; }
  if (BC!=0) { uv = chartUV(fcd/u.uRes); }
  let pc = fract(uv)*n;
  let b = heightAt(pc);
  let c = smoothstep(HS.x, HS.y, b);
  let fwc = fwidthFine(c);   // (GLSL fwidth: implementation-defined; fine is closer to WebGL here)
  // relief per chemistry cell (a smoothed draw's cell spans uCell of them), so smoothing keeps the slopes
  var chem = vec3f(0.0); if (u.uView < 2) { chem = shadeSurface(pc, b, c, HS.z/max(u.uCell, 1.0), fwc); }
  let w = velC(fract(uv)).z;
  let tw = tanh(clamp(0.35*w, -20.0, 20.0));
  // the 3D surfaces' relief: whatever field sets the palette in this view
  var relief = c;
  if (u.uView == 2) { relief = min(1.0, abs(tw)*1.4); }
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
    let trailRes = vec2f(textureDimensions(trail));
    let pixel = select(pos.xy/u.uRes*trailRes,chartUV(pos.xy/u.uRes)*vec2f(ceil(0.5*trailRes.x),trailRes.y),BC!=0);
    let tr = 1.0-exp(-max(textureLoad(trail,min(vec2i(pixel),vec2i(trailRes)-1),0).rgb,vec3f(0)));
    col = select(1.0-(1.0-col)*(1.0-tr),bg*0.6+tr,u.uView==3);
    if (u.uView == 3) { relief = max(tr.r, max(tr.g, tr.b)); }
  } else if (u.uView == 3) { col = bg*0.6; relief = 0.0; }
  if (any(col != col)) { col = vec3f(0.0); }
  col *= 1.0 + u.uFlash*0.35;
  if (u.uFocus > 0.0) {
    let d = length(fcd - 0.5*u.uRes)/min(u.uRes.x, u.uRes.y);
    let r = mix(0.5*length(u.uRes)/min(u.uRes.x, u.uRes.y) + 0.15, 0.45, u.uFocus);
    col *= 1.0 - 0.60*smoothstep(r - 0.15, r + 0.15, d);
  }
  let v = fcd/u.uRes - 0.5;
  if (u.uPeriod==0.0) { col *= 1.0 - 0.35*dot(v, v); }
  return vec4f(pow(max(col, vec3f(0.0)), vec3f(0.9)), select(1.0,relief,u.uGeometry!=0));
}`;
const DRAW_G = `@fragment fn fs(@builtin(position) pos: vec4f) -> GOut {
  let fcd = vec2f(pos.x, u.uRes.y - pos.y);
  let n = vec2f(f32(NS),f32(NY));
  var uv = (fcd - 0.5*u.uRes)/min(u.uRes.x, u.uRes.y)/u.uZoom*(min(n.x,n.y)/n) + 0.5;
  var cpp = vec2f(1.0, -1.0)*min(n.x,n.y)/(min(u.uRes.x,u.uRes.y)*u.uZoom);
  if (u.uPeriod>0.0) { uv = (fcd/u.uRes-0.5)*u.uPeriod+0.5; cpp = vec2f(1.0, -1.0)*n*u.uPeriod/u.uRes; }
  if (BC!=0) { uv = chartUV(fcd/u.uRes); cpp = vec2f(2.0, select(-1.0, 1.0, fcd.x >= 0.5*u.uRes.x))*n/u.uRes; }
  let pc = fract(uv)*n;
  let b = heightAt(pc);
  let c = smoothstep(HS.x, HS.y, b);
  let fwc = fwidthFine(c);
  let tm = surfaceTerms(pc, b, HS.z/max(u.uCell, 1.0));
  let w = velC(fract(uv)).z;
  let tw = tanh(clamp(0.35*w, -20.0, 20.0));
  let flow = mix(vec3f(0.10, 0.55, 0.95), vec3f(0.98, 0.35, 0.30), 0.5 + 0.5*tw)*min(1.0, abs(tw)*1.4);
  var bg = vec3f(0.025, 0.03, 0.05);
  if (u.uView == 1 || u.uView == 2) { bg += 0.22*flow; }
  // col = rest + weight·(lit palette color); height is what the displacement follows
  var rest = bg*0.6; var weight = 0.0; var height = 0.0;
  if (u.uView < 2) { let k = smoothstep(0.0, 0.35, c); rest = bg*(1.0 - k); weight = k; height = c; }
  else if (u.uView == 2) { rest = bg*0.4 + 0.9*flow + 0.10*c; height = min(1.0, abs(tw)*1.4); }
  if (u.uWaveVis > 0.0) {
    let q = vec2i(fract(uv)*f32(NA)); let e = wav[q.y*NA + q.x].z;
    let ring = min(1.0, sqrt(max(e, 0.0)/u.uE0));
    if (!((bitcast<u32>(ring) & 0x7f800000u) == 0x7f800000u)) { rest += u.uWaveVis*0.28*vec3f(0.55, 0.85, 1.0)*ring*ring; }
  }
  if (u.uTrOn > 0.0) {
    let trailRes = vec2f(textureDimensions(trail));
    let pixel = select(pos.xy/u.uRes*trailRes,chartUV(pos.xy/u.uRes)*vec2f(ceil(0.5*trailRes.x),trailRes.y),BC!=0);
    let tr = 1.0-exp(-max(textureLoad(trail,min(vec2i(pixel),vec2i(trailRes)-1),0).rgb,vec3f(0)));
    if (u.uView == 3) { rest = bg*0.6 + tr; height = max(tr.r, max(tr.g, tr.b)); }
    else { rest = rest*(1.0 - tr) + tr; weight *= 1.0 - (tr.r + tr.g + tr.b)/3.0; }
  }
  if (any(rest != rest)) { rest = vec3f(0.0); }
  var paint = tint(cmap(c));
  if (b != b || any(paint != paint)) { paint = vec3f(0.0); weight = 0.0; height = 0.0; }
  let flash = 1.0 + u.uFlash*0.35;
  return GOut(vec4f(rest*flash, height), vec4f(paint, weight*flash*tm.crest*tm.cavity),
    vec4f(texelSlope(tm.ns, cpp), surfaceAux(u.uMaterial, c, length(tm.slope), fwc), c));
}`;
const DRAW = (M, bc: number, g = false) => `
override NY: i32 = 512;
override NS: i32 = 512; override NA: i32 = 256;
@group(0) @binding(1) var<storage, read> chem: array<vec2f>;
@group(0) @binding(3) var<storage, read> vel: array<vec4f>;
@group(0) @binding(4) var<storage, read> wav: array<vec4f>;
@group(0) @binding(2) var trail: texture_2d<f32>;
${SPEC.draw.wgsl}
${M.wgsl}
${chart(bc)}
${atlas}
fn fc(q: vec2i) -> vec2f { let w = chartCell(q, vec2i(NS,NY)); return chem[w.y*NS + w.x]; }
${FLOW}
fn bil(pc: vec2f) -> vec2f { let q = pc - 0.5; let fl = floor(q); let f = q - fl; let i = vec2i(fl);
  return mix(mix(fc(i), fc(i + vec2i(1, 0)), f.x), mix(fc(i + vec2i(0, 1)), fc(i + vec2i(1, 1)), f.x), f.y); }
${CMAP}
fn heightAt(p: vec2f) -> f32 { return H(bil(p)); }
${SURFACE}
${FULLSCREEN}
${g ? DRAW_G : DRAW_FS}`;

// Both additional modes use the same camera, lighting and palette as stirred chemistry.
const FIELD_FS = (sand: boolean) => `@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  var fcd = vec2f(pos.x,u.uRes.y-pos.y);
  var uv = (fcd-0.5*u.uRes)/min(u.uRes.x,u.uRes.y)/u.uZoom+0.5;
  if (u.uPeriod>0.0) { uv = (fcd/u.uRes-0.5)*u.uPeriod+0.5; }
  if (BC!=0) {
    let sheet = chartUV(fcd/u.uRes);
    fcd = sheet*vec2f(ceil(0.5*u.uRes.x),u.uRes.y);
    uv = ${sand ? 'sheet*2.0' : 'sheet*vec2f(0.5,select(1.0,0.5,BC==4))'};
  }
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
  if (u.uPeriod==0.0) { col *= 1.0-0.35*dot(v,v); }
  return vec4f(pow(max(col,vec3f(0)),vec3f(0.9)),select(1.0,${sand ? 't' : 'tone'},u.uGeometry!=0));
}`;
const FIELD_G = (sand: boolean) => `@fragment fn fs(@builtin(position) pos: vec4f) -> GOut {
  var fcd = vec2f(pos.x,u.uRes.y-pos.y);
  var uv = (fcd-0.5*u.uRes)/min(u.uRes.x,u.uRes.y)/u.uZoom+0.5;
  var cpp = ${sand ? 'vec2f(1.0,-1.0)' : 'vec2f(1.0,-1.0)*f32(NS)/(min(u.uRes.x,u.uRes.y)*u.uZoom)'};
  if (u.uPeriod>0.0) { uv = (fcd/u.uRes-0.5)*u.uPeriod+0.5; ${sand ? '' : 'cpp = vec2f(1.0,-1.0)*f32(NS)*u.uPeriod/u.uRes;'} }
  if (BC!=0) {
    let flip = select(-1.0,1.0,fcd.x>=0.5*u.uRes.x);
    let sheet = chartUV(fcd/u.uRes);
    fcd = sheet*vec2f(ceil(0.5*u.uRes.x),u.uRes.y);
    uv = ${sand ? 'sheet*2.0' : 'sheet*vec2f(0.5,select(1.0,0.5,BC==4))'};
    cpp = ${sand ? 'vec2f(2.0*ceil(0.5*u.uRes.x)/u.uRes.x,flip)' : 'vec2f(f32(NS)/u.uRes.x,f32(NS)*select(1.0,0.5,BC==4)*flip/u.uRes.y)'};
  }
  ${sand ? `
  var bg = vec3f(0.028,0.03,0.04);
  if (u.uVib>0.0) {
    let a = sampleField(uv*(0.5*f32(NS))).x;
    if (a==a) { bg += u.uVib*0.12*tint(cmap(clamp(0.3*a,0.0,1.0)))*(1.0-exp(-0.7*max(a,0.0))); }
  }
  let t = heightAt(fcd); let c = 0.2+0.8*t; let fw = fwidthFine(c);
  let tm = surfaceTerms(fcd,t,2.0);
  var paint = tint(cmap(c));
  var rest = bg*(1.0-t); var weight = t*tm.crest*tm.cavity; let height = t;
  if (u.uFlatSand!=0) { rest += paint*t; weight = 0.0; }
  let flash = 1.0+u.uFlash*0.25;` : `
  let pc = fract(uv)*f32(NS);
  let b = heightAt(pc); let c = clamp(b,0.0,1.0); let fw = fwidthFine(c);
  let tm = surfaceTerms(pc,b,6.0);
  var paint = tint(cmap(c));
  var bg = vec3f(0.025,0.03,0.05);
  if (u.uView==1) { bg += 0.10*vec3f(0.25,0.55,0.95)*(0.5+0.5*tanh(clamp(-4.0*cellAt(vec2i(pc)).w,-20.0,20.0))); }
  let k = smoothstep(0.08,0.45,b);
  var rest = bg*(1.0-k); var weight = k*tm.crest*tm.cavity; let height = c;
  if (u.uWaveVis>0.0) {
    let q = vec2i(fract(uv)*f32(NA));
    let ring = min(1.0,sqrt(max(wav[q.y*NA+q.x].z,0.0)/u.uE0));
    if (ring==ring) { rest += u.uWaveVis*0.28*vec3f(0.55,0.85,1.0)*ring*ring; }
  }
  let flash = 1.0+u.uFlash*0.35;`}
  if (any(rest!=rest)) { rest = vec3f(0); }
  if (any(paint!=paint) || weight!=weight) { paint = vec3f(0); weight = 0.0; }
  return GOut(vec4f(rest*flash,select(height,0.0,height!=height)),vec4f(paint,weight*flash),
    vec4f(texelSlope(tm.ns,cpp),surfaceAux(u.uMaterial,c,length(tm.slope),fw),c));
}`;
const FIELD_DRAW = (sand: boolean, bc: number, g = false) => `
${chart(bc)}
${atlas}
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
  ${sand ? `var q = clamp(vec2i(p),vec2i(0),vec2i(u.uRes)-1);
  if (u.uPeriod>0.0) { q = vec2i(fract(p/u.uRes)*u.uRes)%vec2i(u.uRes); }
  if (BC!=0) {
    let size = vec2f(ceil(0.5*u.uRes.x),u.uRes.y);
    q = min(vec2i(fold((floor(p)+0.5)/size)*size),vec2i(size)-1);
  }
  let pixel = vec2i(q.x,i32(u.uRes.y)-1-q.y);
  return 1.0-exp(-max(textureLoad(trail,pixel,0).r,0.0));` :
  `return log(1.0+max(sampleField(p).z,0.0))/log(1.0+u.uMref);`}
}
${SURFACE}
${FULLSCREEN}
${g ? FIELD_G(sand) : FIELD_FS(sand)}`;

// the draw pass's format for a 3D surface: three rgba16float targets (see GOut)
const GBUF = 'gbuffer';
// the same draw pass writing only the relief height (one r16float target), at about one texel per cell
const HEIGHT = 'height';
function heightOnly(code: string) {
  const entry = '@fragment fn fs(@builtin(position) pos: vec4f) -> GOut';
  if (!code.includes(entry)) throw new Error('heightOnly: no G-buffer entry point');
  return code.replace(entry, 'fn gbufferAt(pos: vec4f) -> GOut') +
    '\n@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f { return vec4f(gbufferAt(pos).rest.a,0.0,0.0,1.0); }';
}
// How many times the picture repeats along and around a surface (as `span` in geometry.ts; the inside of
// the tunnel reaches z = 64, and as far behind the eye when that is in view).
function meshSpan(p, copies: number) {
  let s = [2, 2];
  if (p.shape === 1) s = [(p.exterior === 0 ? p.behind === 0.5 ? 128 : 64 : 6)/(2*Math.PI)*copies, copies];
  if (p.shape === 3) s[1] = 1;
  if (p.shape === 2 || p.shape === 6) s = [p.tiles*copies, (p.across || 1)*copies];
  if (p.boundary) s = [0.5*p.tiles, p.across || 1];
  return s;
}
// The background's parameters (src/scenery.ts), a second uniform next to a pass's own.
const backLayout = layout(sceneryFields);
export const BACK = { ...backLayout, wgsl: backLayout.wgsl.replace('struct U', 'struct Back').replace('@binding(0) var<uniform> u: U', '@binding(7) var<uniform> back: Back') };
const COMPUTE = new Set(['trk', 'iseed', 'adv', 'splat', 'rd', 'wave', 'wfill']);
export const STIR_PASSES = new Set([...COMPUTE, 'draw', 'claf', 'clad', 'sand', 'sseed']);

export class StirGPU {
  declare dev: GPUDevice;
  declare imageSide: number;
  declare ngs: number; declare rows: number; declare nw: number; declare nfl: number;
  // the flow's grid and how the chemistry chart sits in it (pipeline constants of every pass that reads it)
  declare flow: { NVX: number, NVY: number, FX: number, FY: number, VSX: number, VSY: number, FCOV: number };
  declare smooth: boolean; declare disp: GPUBuffer | null;   // "Smooth fine grids": box-filtered copy of the chemistry for the draw
  declare plate: GPUBuffer;
  declare plateSide: number;
  declare particles: { s: GPUBuffer[], cur: number };
  declare side: number;
  declare trail: GPUTexture;
  declare picture: GPUTexture;
  declare back: any;                 // the background's parameters this frame (src/backdrop.ts), null: none
  declare chartSampler: GPUSampler;   // the sampler the last surface read the picture with
  private pathBuffers = new Map<Float32Array,GPUBuffer>();
  private metric: {key:string,buffer:GPUBuffer,substeps:number,limited:boolean} | null = null;
  declare depth: GPUTexture;
  declare projected: GPUTexture;
  declare wideProjected: GPUTexture;
  declare wideDepth: GPUTexture;
  declare clampSampler: GPUSampler;
  declare levels: GPUTextureView[];
  // G-buffer of a 3D surface (textures and their mip views), and the draw parameters its lighting uses
  declare gbuf: { tex: GPUTexture[], levels: GPUTextureView[][] } | null;
  declare look: any;
  // a displaced surface's relief: the last G-buffer draw (redone at about one texel per cell), the raw height,
  // the first blur direction, the blurred height, and a 1×1 stand-in; meshBudget caps the vertices
  declare reliefJob: { kin: any, kind: string, field: GPUBuffer, params: any, period: number } | null;
  declare hraw: GPUTexture | null; declare htmp: GPUTexture | null; declare hsm: GPUTexture | null;
  declare hDummy: GPUTexture | null;
  declare meshBudget: number;
  declare surfaceOn: () => boolean;
  declare sampler: GPUSampler;
  declare needsLens: () => boolean;
  declare surfacePeriod: () => number;
  declare continuous: () => boolean;
  declare tunnel: () => boolean;
  declare outputSize: string;
  declare boundary: () => number;
  declare stripSampler: GPUSampler;
  declare repeatSampler: GPUSampler;
  declare copies: number;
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
    this.dev = dev; this.ngs = this.rows = o.ngs; this.nw = o.nw; this.nfl = o.nfl; this.vel = o.vel;
    this.flow = { NVX: o.nfl, NVY: o.nfl, FX: 1, FY: 1, VSX: 1, VSY: 1, FCOV: 0 };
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
  pipe(id, kin, fmt?: GPUTextureFormat | typeof GBUF | typeof HEIGHT, side = this.ngs, rows = this.rows) {
    const bc = this.boundary?.() || 0;
    const curved = id==='rd' && !!this.metric;
    const key = side + 'x' + rows + ':' + id + ':' + (id === 'trk' ? this.side : kin) + ':' + (fmt || '') + ':' + bc + (curved ? ':surface' : '');
    let p = this.pipes.get(key);
    if (p) return p;
    const M = RD[kin], dev = this.dev, n = { NS: this.ngs, NY: this.rows, AY: this.nw, NA: this.nw, ...this.flow, NI: this.imageSide };
    if (id === 'draw' || id === 'clad' || id === 'crowd') {
      const g = fmt === GBUF || fmt === HEIGHT;
      const code = id === 'draw' ? DRAW(M,bc,g) : FIELD_DRAW(id === 'clad',bc,g);
      const module = dev.createShaderModule({ code: fmt === HEIGHT ? heightOnly(code) : code, label: 'draw ' + kin });
      const targets = fmt === HEIGHT ? [{ format: 'r16float' as GPUTextureFormat }]
        : g ? [0, 1, 2].map(() => ({ format: 'rgba16float' as GPUTextureFormat })) : [{ format: fmt as GPUTextureFormat }];
      p = dev.createRenderPipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [this.ld] }),
        vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets, constants: { ...(id === 'draw' ? { NS:side, NY:rows, ...this.flow } : { NS:Number(kin), NV: this.nfl }), NA: this.nw } },
        primitive: { topology: 'triangle-list' } });
    } else {
      const wave = id === 'wave' || id === 'advw';
      const body = id==='rd' ? RDK(curved) :
        { trk: TRACK, iseed: IMAGE, adv: ADV, advw: ADV, splat: SPLAT, wave: WAVE, wfill: WFILL, red: RED }[id];
      const L = SPEC[id === 'advw' ? 'adv' : id];
      const code = HEADER(wave || id === 'trk' ? 'vec4f' : 'vec2f', wave ? 'vec2f' : 'vec4f',bc) + L.wgsl + (id === 'adv' || id === 'advw' || id === 'trk' ? '' : M.wgsl) + body;
      const module = dev.createShaderModule({ code, label: id + ' ' + kin });
      const c = id === 'trk' ? { ...n, NS: this.side, NY:this.side } : wave ? { NS: this.nw, NY:this.nw, NA: this.ngs, AY:this.rows, ...this.flow, NI: this.imageSide } : n;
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
  // a new flow (grid or chart placement): its constants are compiled into the passes
  setFlow(b: GPUBuffer, flow: StirGPU['flow']) {
    this.flush();
    this.flow = { ...flow }; this.nfl = flow.NVX;
    this.pipes.clear();
    this.setVel(b);
  }

  // A two-field compute pass with optional auxiliary storage, sharing the frame's uniform arena.
  kernel(name, body, spec, params, src, dst, aux, side, auxSide, gx = side/16, gy = side/16, rows = side, auxRows = auxSide) {
    // Spectral kernels keep their periodic indexing on the covering grid.
    const bc = name === 'sand' || name === 'resample' ? this.boundary?.() || 0 : 0;
    const key = name + ':' + side + 'x' + rows + ':' + auxSide + 'x' + auxRows + ':' + bc;
    if (!this.pipes.has(key)) {
      const module = this.dev.createShaderModule({ label: name, code: HEADER(name === 'resample' ? 'vec2f' : 'vec4f','vec4f',bc) + spec.wgsl + body });
      this.pipes.set(key, this.dev.createComputePipeline({
        layout: this.dev.createPipelineLayout({ bindGroupLayouts: [this.lc] }),
        compute: { module, constants: { NS: side, NY:rows, NA: auxSide, AY:auxRows, ...this.flow, NI: this.imageSide } }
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
    cp.dispatchWorkgroups(Math.ceil(n / 16), Math.ceil((wave || id==='trk' ? n : this.rows) / 16));
    F.cur = 1 - F.cur;
  }
  flushRd() {
    const p = this.pend; this.pend = null; if (!p) return;
    const F = this.chem, A = this.wave, pipe = this.pipe('rd', p.kin);
    const substeps = this.metric?.substeps ?? 1;
    for (let left = p.n*substeps; left > 0; left -= KS) {
      const off = this.uni(SPEC.rd, p.params, { uSteps: Math.min(KS, left), uFraction:1/substeps });
      const cp = this.compute();
      cp.setPipeline(pipe);
      cp.setBindGroup(0, this.group(F.s[F.cur], F.s[1 - F.cur], A.s[A.cur],this.metric?.buffer), [off]);
      cp.dispatchWorkgroups(Math.ceil(this.ngs / TS), Math.ceil(this.rows / TS));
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
        vertex: { module, constants: fade ? {} : { NVX: this.flow.NVX, NVY: this.flow.NVY, FX: this.flow.FX, FY: this.flow.FY } },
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
  lensSource(w, h, output = [w,h]) {
    const key = output.join('x');
    if (this.picture?.width !== w || this.picture.height !== h || this.outputSize !== key) {
      this.outputSize = key;
      this.picture?.destroy();
      this.depth?.destroy(); this.depth = null;
      this.projected?.destroy(); this.projected = null;
      this.wideProjected?.destroy(); this.wideProjected = null;
      this.wideDepth?.destroy(); this.wideDepth = null;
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
  // the G-buffer at the picture's size and mip count (lensSource first)
  gbufferViews(w: number, h: number) {
    const t = this.gbuf?.tex[0];
    if (!t || t.width !== w || t.height !== h || t.mipLevelCount !== this.levels.length) {
      this.gbuf?.tex.forEach((x) => x.destroy());
      const tex = [0, 1, 2].map(() => this.dev.createTexture({ size: [w, h], mipLevelCount: this.levels.length, format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }));
      this.gbuf = { tex, levels: tex.map((x) => Array.from({ length: this.levels.length }, (_, baseMipLevel) =>
        x.createView({ baseMipLevel, mipLevelCount: 1 }))) };
    }
    return this.gbuf.levels.map((l) => l[0]);
  }
  screenPass(src: GPUTextureView, view: GPUTextureView, fmt: GPUTextureFormat, params?) {
    const key = (params ? 'lens:' : 'downsample:')+fmt;
    if (!this.pipes.has(key)) {
      const module = this.dev.createShaderModule({ label: key, code: params ? LENS : DOWNSAMPLE });
      this.pipes.set(key, this.dev.createRenderPipeline({ layout: 'auto', vertex: { module },
        fragment: { module, targets: [{ format: fmt }] } }));
    }
    const pipe = this.pipes.get(key);
    this.clampSampler ||= this.dev.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
    const entries: GPUBindGroupEntry[] = [{ binding: 1, resource: src },
      { binding: 2, resource: params?.surface ? this.clampSampler : this.sampler }];
    if (params) entries.push({ binding: 0, resource: { buffer: this.arena,
      offset: this.uni(SPEC.lens, params, { uSpan: params.uSpan || params.uRes, uLayer: params.uLayer || 0 }), size: UBIND } });
    const rp = this.encoder().beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: [0,0,0,1], storeOp: 'store' }] });
    rp.setPipeline(pipe); rp.setBindGroup(0, this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
    rp.draw(3); rp.end();
  }
  surface(params, view: GPUTextureView, fmt: GPUTextureFormat, span = params.res, size = params.res) {
    // Only the outside of a shape in Liquid chrome or Obsidian, before a background, with Reflection above 0, reflects.
    const material = this.look?.uMaterial || 0, inTube = params.exterior === 0 && [1, 2, 6].includes(params.shape);
    const mirrors = !!this.back?.kind && this.back.reflect > 0 && !inTube && (material === 1 || material === 2);
    const key = (mirrors ? 'mirror:' : 'surface:')+fmt;
    if (!this.pipes.has(key)) {
      const module = this.dev.createShaderModule({ label: key, code: SPEC.surface.wgsl + surfaceShader + (mirrors ? BACK.wgsl + mirror + scenery : noMirror) });
      this.pipes.set(key, this.dev.createRenderPipeline({ layout: 'auto', vertex: { module },
        primitive: { topology: 'triangle-strip' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
        fragment: { module, targets: [{ format: fmt }] } }));
    }
    const pipe = this.pipes.get(key);
    const depthKey = span[0] > params.res[0] ? 'wideDepth' : 'depth';
    this[depthKey] ||= this.dev.createTexture({ size, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.repeatSampler ||= this.dev.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat',
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
    this.stripSampler ||= this.dev.createSampler({ addressModeU: 'repeat', addressModeV: 'mirror-repeat',
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
    const periodic = params.shape === 1 || params.shape === 2 || params.shape === 6 || params.boundary === 5;
    const surfaceSampler = periodic ? this.repeatSampler : params.boundary===4 ? this.stripSampler : this.sampler;
    this.chartSampler = surfaceSampler;
    // Displaced: vertices in proportion to the cells along each direction, up to one per cell, within
    // meshBudget, never below twice the base mesh. The height is blurred by Smoothing (σ = 2(2^s − 1) cells)
    // and, where the vertices are Δ > 1 cells apart, by 0.6·√(Δ² − 1) more (in quadrature: the spline already
    // smooths about one cell), so they never sample detail they cannot show; vertices and lighting read the
    // same field.
    const copies = params.continuous ? 1 : this.copies || 1;
    const hsize = params.displace ? this.reliefSize() : null;
    let grid = [segments, strips], height: GPUTexture | null = null;
    if (params.displace) {
      grid = [2*segments, 2*strips];
      if (hsize) {
        const s = meshSpan(params, copies), want = [s[0]*hsize[0], s[1]*hsize[1]];
        const k = Math.min(1, Math.sqrt((params.meshBudget || this.meshBudget || 2e5)/(want[0]*want[1])));
        grid = [Math.max(grid[0], Math.round(want[0]*k)), Math.max(grid[1], Math.round(want[1]*k))];
        const user = 2*(Math.pow(2, Math.max(0, params.softness || 0)) - 1);
        const sigma = want.map((w, i) => Math.hypot(user, 0.6*Math.sqrt(Math.max(0, (w/grid[i])**2 - 1))));
        height = this.relief(hsize, sigma, surfaceSampler);
      }
    }
    this.hDummy ||= this.dev.createTexture({ label: 'no relief', size: [1, 1], format: 'r16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    const path = params.path ?? uniformPath;
    let pathBuffer = this.pathBuffers.get(path);
    if (!pathBuffer) {
      pathBuffer = this.dev.createBuffer({ label:'inverse arc length', size:path.byteLength,
        usage:GPUBufferUsage.STORAGE, mappedAtCreation:true });
      new Float32Array(pathBuffer.getMappedRange()).set(path);
      pathBuffer.unmap();
      this.pathBuffers.set(path,pathBuffer);
    }
    const look = this.look || {};
    const offset = this.uni(SPEC.surface, params, { copies, across:params.across || 1, grid,
      clipScale: [params.res[0]/span[0], params.res[1]/span[1]],
      material: look.uMaterial || 0, angle: look.uAngle || 0, focus: look.uFocus || 0 });
    const rp = this.encoder().beginRenderPass({
      colorAttachments: [{ view, loadOp: 'clear', clearValue: [0,0,0,0], storeOp: 'store' }],
      depthStencilAttachment: { view: this[depthKey].createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' }
    });
    rp.setPipeline(pipe);
    rp.setBindGroup(0, this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.arena, offset, size: UBIND } },
      { binding: 1, resource: this.gbuf.tex[0].createView() }, { binding: 2, resource: surfaceSampler },
      { binding: 3, resource: { buffer:pathBuffer } },
      { binding: 4, resource: this.gbuf.tex[1].createView() }, { binding: 5, resource: this.gbuf.tex[2].createView() },
      { binding: 6, resource: (height || this.hDummy).createView() }, ...(mirrors ? this.backEntries() : [])
    ] }));
    // A displaced Möbius strip or Klein bottle draws both faces of a solid sheet (see geometry.ts).
    const faces = params.displace && (params.shape === 4 || params.shape === 5) ? 2 : 1;
    rp.draw(2*(grid[0]+1), grid[1]*faces); rp.end();
  }
  lens(params, target?: GPUTextureView) {
    if (!this.picture) return;
    const output = target || this.ctx.getCurrentTexture().createView();
    const fmt = target ? 'rgba8unorm' : this.format;
    let source = this.picture;
    if (params.surface && !this.gbuf) { this.flush(); return; }
    if (params.surface) for (const l of this.gbuf.levels) for (let i = 1; i < l.length; i++)
      this.screenPass(l[i-1], l[i], 'rgba16float');
    else if (params.uBloom) for (let i = 1; i < this.levels.length; i++)
      this.screenPass(this.levels[i-1], this.levels[i], 'rgba8unorm');
    if (params.surface) {
      // Lens rotation is an inverse sample transform. Apply its inverse to
      // the camera projection before any mirror folds or radial effects.
      const surface = { ...params.surface, roll: params.surface.roll - params.uRot };
      if (!params.uBloom && !params.uMir && !params.uTw && params.uExp === 1) {
        this.surface(surface, output, fmt);
        this.flush(); return;
      }
      // Twist and kaleidoscope preserve radius. Pinch can increase it only
      // up to the corner radius. Cover that entire disk with real geometry.
      const wide = params.uTw !== 0 || params.uExp < 1 || params.uMir === 4;
      const diameter = Math.ceil(Math.hypot(...params.uRes)) + 2;
      const side = Math.min(diameter, this.dev.limits.maxTextureDimension2D);
      const span = wide ? [diameter, diameter] : surface.res;
      const size = wide ? [side, side] : surface.res;
      const key = wide ? 'wideProjected' : 'projected';
      this[key] ||= this.dev.createTexture({ size, format: 'rgba8unorm',
        mipLevelCount: this.levels.length, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      source = this[key];
      const level = (baseMipLevel: number) => source.createView({ baseMipLevel, mipLevelCount: 1 });
      this.surface(surface, level(0), 'rgba8unorm', span, size);
      params = { ...params, uRot: 0, uSpan: span, uLayer: 1 };
      if (params.uBloom) for (let i = 1; i < this.levels.length; i++)
        this.screenPass(level(i-1), level(i), 'rgba8unorm');
    }
    this.screenPass(source.createView(), output, fmt, params);
    this.flush();
  }
  // the picture into the canvas (or into `target`, a texture view of format fmt, for tests); ends the frame
  draw(kin, params, target?: GPUTextureView, fmt?: GPUTextureFormat, kind = 'draw', field?: GPUBuffer) {
    this.flushRd();
    if (!target && !this.ctx) { this.flush(); return; }
    const post = !target && this.needsLens?.();
    const period = post && this.surfacePeriod?.() || 0;
    // At zoom 1 a cylinder has two periods around it, a torus or a knot one.
    this.copies = period ? Math.max(1, Math.round((this.tunnel?.() ? 2 : 1)/(period*params.uZoom))) : 1;
    // Keep long charts detailed even when the window is much narrower than the field.
    const output = params.uRes;
    if (period && kind==='draw' && this.continuous?.()) {
      const max = this.dev.limits.maxTextureDimension2D;
      const sheets = this.boundary?.() ? 2 : 1;
      params = {...params,uRes:[Math.min(max,Math.max(output[0],this.ngs*sheets)),Math.min(max,Math.max(256,this.rows))]};
    }
    const view = target || (post ? this.lensSource(params.uRes[0], params.uRes[1],output) : this.ctx.getCurrentTexture().createView());
    // A 3D surface is lit in its own pass: write the unlit G-buffer instead of the picture.
    const geometry = !target && post && !!this.surfaceOn?.();
    const gviews = geometry ? this.gbufferViews(params.uRes[0], params.uRes[1]) : null;
    if (geometry) this.look = params;
    this.reliefJob = geometry ? { kin, kind, field: field || this.chem.s[this.chem.cur], params, period } : null;
    // smoothing: with more than ~1.4 chemistry cells per screen pixel, draw a 2^j-box-averaged copy
    // (2^j ≈ cells per pixel; every kinetics' H is linear, so this is the pixel average of H)
    let side = this.ngs, rows = this.rows, cell = 1;
    if (kind === 'draw' && (params.smooth ?? this.smooth)) {
      const k = period ? Math.min(this.ngs/params.uRes[0],this.rows/params.uRes[1])
        : Math.min(this.ngs,this.rows) / (params.uZoom * Math.min(params.uRes[0], params.uRes[1]));
      const j = Math.min(Math.floor(Math.log2(Math.min(this.ngs,this.rows)/64)), Math.round(Math.log2(k)));
      if (j >= 1) {
        side = this.ngs >> j; rows = this.rows >> j; cell = 1 << j;
        const size = this.ngs*this.rows*2;
        if (this.disp?.size !== size) { this.disp?.destroy(); this.disp = this.dev.createBuffer({ label: 'disp', size, usage: GPUBufferUsage.STORAGE }); }
        this.kernel('resample', RESAMPLE, SPEC.red, {}, this.chem.s[this.chem.cur], this.disp, this.wave.s[this.wave.cur], side, this.ngs, Math.ceil(side / 16), Math.ceil(rows / 16), rows, this.rows);
        field = this.disp;
      }
    }
    const pipe = this.pipe(kind, kin, geometry ? GBUF : post ? 'rgba8unorm' : fmt || this.format, side, rows);
    // Only intermediate pictures can use alpha as a height channel.
    const off = this.uni(SPEC.draw, params, { uCell: cell, uPeriod: period, uGeometry: post ? 1 : 0 });
    const g = this.drawGroup(field || this.chem.s[this.chem.cur]);
    const colorAttachments: GPURenderPassColorAttachment[] = gviews ? gviews.map((v) => ({ view: v, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }))
      : [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }];
    const rp = this.encoder().beginRenderPass({ colorAttachments });
    rp.setPipeline(pipe); rp.setBindGroup(0, g, [off]); rp.draw(3); rp.end();
    if (!post) this.flush();
  }
  drawGroup(field: GPUBuffer) {
    const key = 'draw' + this.bid(field) + ',' + this.bid(this.vel) + ',' + this.bid(this.wave.s[this.wave.cur]);
    let g = this.groups.get(key);
    if (!g) {
      g = this.dev.createBindGroup({ layout: this.ld, entries: [
        { binding: 0, resource: { buffer: this.arena, size: UBIND } }, { binding: 1, resource: { buffer: field } },
        { binding: 2, resource: this.trail.createView() },
        { binding: 3, resource: { buffer: this.vel } }, { binding: 4, resource: { buffer: this.wave.s[this.wave.cur] } }] });
      this.groups.set(key, g);
    }
    return g;
  }
  // A displaced surface's height: the last G-buffer draw again at about one texel per simulation cell (the
  // full grid, not the "Smooth fine grids" copy). reliefSize gives its size (null before any draw); relief
  // draws it and blurs it with a Gaussian of σ cells along each axis (see surface()).
  reliefSize() {
    const job = this.reliefJob;
    if (!job) return null;
    const { kin, kind, params, period } = job, res = params.uRes, bc = this.boundary?.() || 0;
    const n = kind === 'draw' ? [this.ngs, this.rows] : [Number(kin), Number(kin)];
    // cells per picture texel, as cpp in DRAW_G / FIELD_G (sand lives in picture pixels)
    let cpt: number[];
    if (kind === 'clad') cpt = [1, 1];
    else if (bc) cpt = kind === 'draw' ? [2*n[0]/res[0], n[1]/res[1]] : [n[0]/res[0], n[1]*(bc === 4 ? 0.5 : 1)/res[1]];
    else if (period) cpt = [n[0]*period/res[0], n[1]*period/res[1]];
    else { const c = Math.min(n[0], n[1])/(Math.min(res[0], res[1])*params.uZoom); cpt = [c, c]; }
    const max = this.dev.limits.maxTextureDimension2D;
    return res.map((r: number, i: number) => Math.max(16, Math.min(max, Math.round(r*cpt[i])))) as number[];
  }
  // The last G-buffer as a flat, repeating picture (src/backdrop.ts): its size in units of its chart's short side,
  // so that cells come out square. chartSampler continues it as the surface does.
  chartTile(): number[] {
    const { kin, kind, params, period } = this.reliefJob, res = params.uRes, bc = this.boundary?.() || 0;
    const n = kind === 'draw' ? [this.ngs, this.rows] : kind === 'clad' ? [1, 1] : [Number(kin), Number(kin)], side = Math.min(n[0], n[1]);
    let tile: number[];
    if (bc) tile = kind === 'draw' ? [2*n[0]/side, n[1]/side] : kind === 'clad' ? [2, 1] : [1, bc === 4 ? 0.5 : 1];
    else if (period) tile = [n[0]*period/side, n[1]*period/side];
    else tile = res.map((r: number) => r/(Math.min(res[0], res[1])*params.uZoom));
    return tile;
  }
  // Bindings of BACK, which the surface and the background pass share. Without a background: zeros and an empty texture.
  backEntries(): GPUBindGroupEntry[] {
    this.hDummy ||= this.dev.createTexture({ label: 'no relief', size: [1, 1], format: 'r16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    this.repeatSampler ||= this.dev.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat',
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
    return [{ binding: 7, resource: { buffer: this.arena, offset: this.uni(BACK, this.back || {}), size: BACK.size } },
      { binding: 8, resource: this.back?.caustic || this.hDummy.createView() }, { binding: 9, resource: this.repeatSampler }];
  }
  relief(size: number[], sigma: number[], sampler: GPUSampler) {
    const { kin, kind, field, params, period } = this.reliefJob;
    if (this.hsm?.width !== size[0] || this.hsm.height !== size[1]) {
      for (const t of [this.hraw, this.htmp, this.hsm]) t?.destroy();
      const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      this.hraw = this.dev.createTexture({ label: 'relief', size, format: 'r16float', usage });
      this.htmp = this.dev.createTexture({ label: 'relief blur', size, format: 'r16float', usage });
      this.hsm = this.dev.createTexture({ label: 'relief smoothed', size, format: 'r16float', usage });
    }
    const pipe = this.pipe(kind, kin, HEIGHT, this.ngs, this.rows);
    const off = this.uni(SPEC.draw, params, { uRes: size, uCell: 1, uPeriod: period, uGeometry: 1 });
    const rp = this.encoder().beginRenderPass({ colorAttachments: [{ view: this.hraw.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
    rp.setPipeline(pipe); rp.setBindGroup(0, this.drawGroup(field), [off]); rp.draw(3); rp.end();
    const taps = (s: number) => s < 0.05 ? 0 : Math.min(48, Math.ceil(3*s));
    this.blurPass(this.hraw.createView(), this.htmp.createView(), sampler, { step: [1/size[0], 0], sigma: sigma[0], taps: taps(sigma[0]) });
    this.blurPass(this.htmp.createView(), this.hsm.createView(), sampler, { step: [0, 1/size[1]], sigma: sigma[1], taps: taps(sigma[1]) });
    return this.hsm;
  }
  blurPass(src: GPUTextureView, view: GPUTextureView, sampler: GPUSampler, params) {
    if (!this.pipes.has('blur')) {
      const module = this.dev.createShaderModule({ label: 'relief blur', code: BLUR });
      this.pipes.set('blur', this.dev.createRenderPipeline({ layout: 'auto', vertex: { module },
        fragment: { module, targets: [{ format: 'r16float' }] } }));
    }
    const pipe = this.pipes.get('blur');
    const rp = this.encoder().beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }] });
    rp.setPipeline(pipe);
    rp.setBindGroup(0, this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.arena, offset: this.uni(SPEC.blur, params), size: UBIND } },
      { binding: 1, resource: src }, { binding: 2, resource: sampler }] }));
    rp.draw(3); rp.end();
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
    const off = this.uni(SPEC.red, {}), cp = this.compute(), nb = this.ngs / 8, nbY = this.rows / 8;
    cp.setPipeline(this.pipe('red', kin));
    cp.setBindGroup(0, this.group(this.chem.s[this.chem.cur], this.chem.s[1 - this.chem.cur], this.wave.s[this.wave.cur]), [off]);
    cp.dispatchWorkgroups(Math.ceil(nb / 8), Math.ceil(nbY / 8));
    this.encoder().copyBufferToBuffer(this.blk, 0, this.redStage, 0, this.blk.size);
    const stage = this.redStage;
    this.redBusy = true;
    this.after.push(() => {
      stage.mapAsync(GPUMapMode.READ).then(() => {
        if (this.redStage !== stage || this.lost) { stage.unmap(); return; }
        const b = new Float32Array(this.redStage.getMappedRange()), n = nb * nbY;
        let m = 0, m2 = 0, cv = 0;
        for (let i = 0; i < n; i++) { m += b[4 * i]; m2 += b[4 * i + 1]; cv += b[4 * i + 3]; }
        this.redStage.unmap(); this.redBusy = false;
        cb(m / n, m2 / n, cv / n);
      }).catch(() => { if (this.redStage === stage) this.redBusy = false; });
    });
    return true;
  }

  // ---- state ----
  private resample(src: GPUBuffer, oldSide: number, oldRows = oldSide) {
    this.kernel('resample', RESAMPLE, SPEC.red, {}, src, this.chem.s[0], this.wave.s[0], this.ngs, oldSide, Math.ceil(this.ngs/16), Math.ceil(this.rows/16), this.rows, oldRows);
    this.chem.cur = 0;
    this.flush();
  }

  setMetric(settings:MetricSettings | null) {
    const key = settings && JSON.stringify([this.ngs,this.rows,settings]);
    if ((this.metric?.key ?? null) === key || this.lost) return this.metric;
    this.flush();
    this.groups.clear();
    this.metric?.buffer.destroy();
    this.metric=null;
    if (settings) {
      const buffer=this.dev.createBuffer({label:'surface metric',size:16*(this.ngs+1)*(this.rows+1),
        usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});
      const {substeps,limited}=surfaceMetric(settings,this.ngs,this.rows,new Float32Array(buffer.getMappedRange()));
      buffer.unmap();
      this.metric={key,buffer,substeps,limited};
    }
    return this.metric;
  }

  resizeChem(n: number, height = n) {
    if ((n === this.ngs && height === this.rows) || this.lost) return;
    if (![n,height].every(x=>Number.isInteger(x) && x>=32 && x%16===0) || n*height>2048**2) throw Error('Unsupported chemistry grid');
    this.flush();
    this.setMetric(null);
    const { chem, ngs, rows, blk, redStage } = this;
    const make = (size: number, label: string) => this.dev.createBuffer({ label, size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.ngs = n; this.rows = height;
    this.disp?.destroy(); this.disp = null;
    if (this.pipes.size > 128) this.pipes.clear();
    this.chem = { s: [make(n*height*8,'chem0'), make(n*height*8,'chem1')], cur: 0 };
    this.blk = make(n*height/4,'blk');
    this.redStage = this.dev.createBuffer({size:this.blk.size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    this.redBusy = false;
    this.resample(chem.s[chem.cur], ngs, rows);
    this.groups.clear();
    for (const b of [...chem.s, blk, redStage]) b.destroy();
  }

  // chemistry from RGBA float data (as the WebGL texture uploads it: .xy used)
  setChem(rgba: Float32Array, width = Math.sqrt(rgba.length/4)) {
    this.flush();
    const n2 = rgba.length / 4, height = n2/width;
    if (!Number.isInteger(width) || !Number.isInteger(height) || width<=0 || height<=0) throw Error('Invalid seed size');
    const d = new Float32Array(2 * n2);
    for (let i = 0; i < n2; i++) { d[2 * i] = rgba[4 * i]; d[2 * i + 1] = rgba[4 * i + 1]; }
    if (width !== this.ngs || height !== this.rows) {
      const temp = d.byteLength > this.chem.s[1].size;
      const src = temp ? this.dev.createBuffer({size:d.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}) : this.chem.s[1];
      this.dev.queue.writeBuffer(src,0,d);
      this.resample(src,width,height);
      if (temp) { src.destroy(); this.groups.clear(); }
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
  async readChem() { this.flushRd(); const n2 = this.ngs * this.rows, c = await this.read(this.chem.s[this.chem.cur]), o = new Float32Array(4 * n2);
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
  declare nx: number; declare ny: number; declare map: [number, number];
  // map: the chemistry chart's share of the flow domain (½ along a cover), for jog positions given in chart terms.
  // u, v, w are what the chemistry reads (a surface flow: resampled onto the chart's cover, ox × oy)
  constructor(gf, st: StirGPU, map: [number, number] = [1, 1]) {
    this.gf = gf; this.st = st; this.n = gf.n; this.nx = gf.ox; this.ny = gf.oy; this.map = map;
    const n2 = gf.ox * gf.oy; this.u = new Float64Array(n2); this.v = new Float64Array(n2); this.w = new Float64Array(n2);
    this.urms = 0; this.wrms = 0; this.umax = 0; this.nsub = 1; this.did = false; this.speed = 1; this.lastT = 0;
    const R = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    this.ring = [0, 1, 2].map(() => ({ c: st.dev.createBuffer({ size: 64, usage: R }), v: st.dev.createBuffer({ size: n2 * 16, usage: R }), busy: false }));
  }
  get shells() { return this.gf.shells; }
  get bands() { return this.gf.bands; }
  setShells(s) { this.gf.setShells(s); }
  kickBand(b) { this.gf.kickBand(b); }
  reset() { this.gf.reset(); this.u.fill(0); this.v.fill(0); this.w.fill(0); this.urms = this.wrms = this.umax = 0; }
  addVortex(x0, y0, wpk, sigma) { this.gf.addVortex(x0 * this.map[0], y0 * this.map[1], wpk, sigma); }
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
    e.copyBufferToBuffer(this.gf.buf.ctrl, 0, r.c, 0, 64); e.copyBufferToBuffer(this.gf.outBuf, 0, r.v, 0, r.v.size);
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
