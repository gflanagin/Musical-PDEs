// WebGL2 backend: context, programs, textures and the simulation fields; pass() runs one full-screen pass with a
// params object { uName: value } (setUniforms sets each by its declared GLSL type); particles, image mask, readbacks.
// With ?gpu=webgpu all modes use WebGPU with the same parameter objects.
import './shaders.ts';   // load order: the previous module first (see src/main.ts)
import { RD } from './rd.ts';
import { createAggregation } from './aggregationgpu.ts';
import { createMFGGPU } from './mfg.ts';
import { GpuFluid, SQUARE, flowGrid as flowCells, type FlowShape, type SurfaceFlow } from './fluidgpu.ts';
import { ConformalChart, coverMetric } from './conformal.ts';
import { chartMetric, type MetricSettings } from './metric.ts';
import { FluidLink, StirGPU } from './stirgpu.ts';
import { flowDomain, gridSize } from './domain.ts';
import { CLA, ClaPlate } from './chladni.ts';
import { $, NFL, NGS, NW, clamp, ema } from './config.ts';
import { CMAP_GLSL, FS_ADV, FS_CLAD, FS_CLAF, FS_PT, FS_SAND, FS_SANDSEED, FS_TRK, FS_WRED, FS_ZERO, HEAD, SURFACE_GLSL, VS, VS_PT, fsDraw, fsImgSeed, fsRD, fsRed, fsSplat, fsWFill, fsWave } from './shaders.ts';
import { WAVE, fluid, prm, randomFor, setFluid, sim } from './state.ts';
import { studioWaves, surfaceParams, chooseFK, reseedAll } from './sim.ts';
import { start } from './ui.ts';

// ---------------------------------------------------------------------------
// WebGL
// ---------------------------------------------------------------------------
export const canvas = $('view');
export const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true });
export let glOK = !!gl && !!gl.getExtension('EXT_color_buffer_float');
if (!glOK) $('nogl').hidden = false;

export function prog(fs, vs = VS) {
  const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {}, t = {}; const cnt = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < cnt; i++) { const info = gl.getActiveUniform(p, i); const name = info.name.replace(/\[0\]$/, ''); u[name] = gl.getUniformLocation(p, info.name); t[name] = info.type; }
  return { p, u, t };
}
// set a pass's parameters { uName: value } by the uniform's declared type; scalars as numbers (booleans → 0/1),
// vectors and arrays as arrays; names the program doesn't use are skipped (as a null location was before)
export function setUniforms(pr, params) {
  for (const name in params) {
    const loc = pr.u[name]; if (!loc) continue;
    const v = params[name];
    switch (pr.t[name]) {
      case gl.FLOAT: gl.uniform1f(loc, +v); break;
      case gl.FLOAT_VEC2: gl.uniform2fv(loc, v); break;
      case gl.FLOAT_VEC3: gl.uniform3fv(loc, v); break;
      case gl.FLOAT_VEC4: gl.uniform4fv(loc, v); break;
      case gl.UNSIGNED_INT: gl.uniform1ui(loc, +v); break;
      default: gl.uniform1i(loc, +v);   // INT, BOOL, samplers
    }
  }
}
export function tex(w, h, ifmt, type, filter, data?) {
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, gl.RGBA, type, data || null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  return t;
}

export let P, state, velTex, vao, mfg = null;
export const chem = { s: null, cur: 0, n: NGS }, wave = { s: null, cur: 0, n: NW };
// particles (tracers or sand): ping-pong state textures, side² particles; kind 'trk' | 'sand'; per = torus period
export const parts = { s: null, cur: 0, n: 0, kind: '', per: 1, fresh: false };
export const trail = { t: null, f: null, w: 0, h: 0 };            // screen-size RGBA16F buffer the particles are drawn into
export const imgS: any = { tex: null, has: false, name: '' };          // the image mask (R8, NGS², row 0 = bottom)
export const claF = { t: null, f: null, n: 512 };                 // plate vibration field (A², ∇A²) on [0,2)²
export const plate = new ClaPlate();
export const claModes = new Float32Array(4 * CLA.maxModes);
export const red = { t: null, f: null, buf: new Float32Array((NGS / 8) ** 2 * 4) };
// GPU resources are (re)built here; also called after the browser restores a lost WebGL context
export function initGL() {
  if (!gl || !gl.getExtension('EXT_color_buffer_float')) { glOK = false; $('nogl').hidden = false; return; }
  glOK = true;
  try {
    chem.cur = 0; wave.cur = 0;
    P = { adv: prog(FS_ADV), wred: prog(FS_WRED), k: {}, trk: prog(FS_TRK), sand: prog(FS_SAND), sseed: prog(FS_SANDSEED),
      claf: prog(FS_CLAF), clad: prog(FS_CLAD), pt: prog(FS_PT, VS_PT), zero: prog(FS_ZERO) };
    for (const key of ['trk','adv','sand','sseed','clad']) P[key].wid = key;   // wid: the WebGPU pass of the same name (src/stirgpu.ts)
    parts.s = null; parts.n = 0; parts.kind = ''; trail.t = null; trail.w = 0;
    imgS.tex = gl.createTexture(); imgUpload(imgS.mask || null);
    claF.t = tex(claF.n, claF.n, gl.RGBA16F, gl.HALF_FLOAT, gl.LINEAR); claF.f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, claF.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, claF.t, 0);
    KP('gs');   // other kinetics compile on first use (this runs before prm exists)
    red.t = tex(NGS / 8, NGS / 8, gl.RGBA32F, gl.FLOAT, gl.NEAREST); red.f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, red.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, red.t, 0);
    state = [0, 1].map(() => { const t = tex(NGS, NGS, gl.RGBA32F, gl.FLOAT, gl.NEAREST); const f = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f }; });
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('float framebuffer incomplete');
    velTex = tex(NFL, NFL, gl.RGBA16F, gl.FLOAT, gl.LINEAR);
    chem.s = state;
    wave.s = [0, 1].map(() => { const t = tex(NW, NW, gl.RGBA32F, gl.FLOAT, gl.NEAREST); const f = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f }; });
    vao = gl.createVertexArray();
    // crowd mode is optional: if it fails, Gray–Scott still runs and the mode selector says so
    try { mfg = createMFGGPU(gl, { prog, tex, HEAD, CMAP: CMAP_GLSL, surface: SURFACE_GLSL, bindSurface }); } catch (e) { console.error('crowd mode unavailable:', e); mfg = null; }
  } catch (e) { console.error(e); glOK = false; $('nogl').hidden = false; }
}
export const wgx: any = { want: !['webgl','webgl2'].includes(new URLSearchParams(location.search).get('gpu')), on: false, st: null, gf: null, link: null, cpu: null, canvas: null };
export const renderReady = () => glOK || wgx.on;
// Equivalent square side keeps normalized advection and seed area independent of aspect.
export const chemSide = () => wgx.on ? Math.sqrt(wgx.st.ngs*wgx.st.rows) : NGS;
const grid = $('chemGrid'), gridKey = 'stp.grid.v1';
let pref = new URLSearchParams(location.search).get('grid');
try { pref ??= localStorage.getItem(gridKey); } catch {}
if (!['256','512','1024','2048'].includes(pref)) pref = 'auto';
// "Smooth fine grids" (WebGPU draw only; like the grid choices, kept outside presets)
const smoothView = $('smoothView'), smoothKey = 'stp.smoothView.v1';
try { smoothView.checked = localStorage.getItem(smoothKey) === '1'; } catch {}
smoothView.addEventListener('change', () => {
  if (wgx.st) wgx.st.smooth = smoothView.checked;
  try { localStorage.setItem(smoothKey, smoothView.checked ? '1' : '0'); } catch {}
});
const flowGrid = $('flowGrid'), flowKey = 'stp.flowGrid.v1';
const flowSizes = [64, 128, 256, 512];
let flowSide = NFL;
try {
  const saved = Number(localStorage.getItem(flowKey));
  if (flowSizes.includes(saved)) flowSide = saved;
} catch {}
// The flow for the current chart (stirred mode only; the other modes and the WebGL page keep the square): a
// periodic rectangle of the chart's aspect, or the double cover of a matched Möbius or Klein chart.
// With "Surface flow", the flow lives on a conformal chart of the surface itself (src/conformal.ts, built once per
// surface and cached) and is resampled onto a grid of the chemistry chart's cover, which the samplers read as the
// rectangle's own grid (velocities already in chart terms: VS = 1).
const charts = new Map<string, ConformalChart>(), surfaceFlows = new Map<string, { metric: SurfaceFlow, shape: FlowShape }>();
function conformalFor(set: MetricSettings, cover: number, ratio: number) {
  const key = JSON.stringify([set.Shape, set.Bend, set.Knot, set.Radius, set.Turns, set.along, cover]);
  let c = charts.get(key);
  if (!c) {
    const { metric, Lx, Ly } = coverMetric(chartMetric(set), cover), aspect = ratio * Lx / Ly;
    // 2¹⁴ nodes: β to ~1e-3, the conformal modulus to ~1e-9, a few hundred ms once per surface
    const lx = Math.min(10, Math.max(4, Math.round(Math.log2(Math.sqrt(16384 * aspect))))), mx = 1 << lx, my = Math.max(16, 16384 / mx);
    c = new ConformalChart(metric, Lx, Ly, mx, my);
    if (charts.size > 8) charts.clear();
    charts.set(key, c);
  }
  return { c, key };
}
function flowFor(plan): { shape: FlowShape, flow: StirGPU['flow'], map: [number, number], metric?: SurfaceFlow, key: string, chart?: ConformalChart } {
  const n = flowSide, ratio = plan?.ratio ?? 1, cover = plan?.cover ?? 0;
  const set: MetricSettings | null = plan ? wgx.flowMetric?.(plan) : null;
  if (!set && (!plan || (Math.abs(ratio - 1) < 1e-6 && !cover)))
    return { shape: SQUARE(n), flow: { NVX: n, NVY: n, FX: 1, FY: 1, VSX: 1, VSY: 1, FCOV: 0 }, map: [1, 1], key: 'square' };
  const d = flowDomain(ratio, cover), [cx, cy] = flowCells(n, d.sx, d.sy);
  if (!set) return { shape: { nx: cx, ny: cy, sx: d.sx, sy: d.sy, sym: cover },
    flow: { NVX: cx, NVY: cy, FX: d.fx, FY: d.fy, VSX: d.vsx, VSY: d.vsy, FCOV: 1 }, map: [d.fx, d.fy], key: 'rect' };
  const { c, key: ck } = conformalFor(set, cover, ratio), key = ck + ':' + n;
  let sf = surfaceFlows.get(key);
  if (!sf) {
    const [nx, ny] = flowCells(n, c.sx, c.sy), F = c.fields(nx, ny);
    sf = { shape: { nx, ny, sx: c.sx, sy: c.sy, sym: cover, gam: c.gam }, metric: { coef: F.coef, nuc: F.nuc, mx: cx, my: cy,
      table: c.table(cx, cy, nx, ny), toIndex: (u, v) => { const q = c.toFlow(u * c.Lx, v * c.Ly); return { a: q.a, b: q.b, beta: q.beta }; } } };
    if (surfaceFlows.size > 8) surfaceFlows.clear();
    surfaceFlows.set(key, sf);
  }
  return { ...sf, flow: { NVX: cx, NVY: cy, FX: d.fx, FY: d.fy, VSX: 1, VSY: 1, FCOV: 1 }, map: [d.fx, d.fy], key, chart: c };
}
const sameShape = (a: FlowShape, b: FlowShape) =>
  a.nx === b.nx && a.ny === b.ny && a.sym === b.sym && Math.abs(a.sx - b.sx) < 1e-9 && Math.abs(a.sy - b.sy) < 1e-9
  && Math.abs((a.gam ?? 0) - (b.gam ?? 0)) < 1e-12;
// Rebuild the GPU fluid when its domain changes. The new flow starts at rest and spins up under the forcing.
function syncFlow(plan) {
  const want = flowFor(plan), { dev, st, gf: old, link: previous } = wgx;
  wgx.surfaceChart = want.chart ?? null;
  if (old.n === flowSide && sameShape(old.shape, want.shape) && (wgx.flowKey ?? 'square') === want.key) {
    const f = st.flow, g = want.flow;
    if (!Object.keys(g).every(k => Math.abs(f[k] - g[k]) < 1e-9)) st.setFlow(old.outBuf, g);
    return;
  }
  st.flush();
  const gf = new GpuFluid(dev, { n: flowSide, ...want.shape, metric: want.metric, shells: old.shells, rng: () => randomFor('fluid') });
  const link = new FluidLink(gf, st, want.map);
  st.setFlow(gf.outBuf, want.flow);
  Object.assign(wgx, { gf, link, flowKey: want.key });
  if (fluid === previous) setFluid(link);
  for (const b of Object.values(old.buf) as GPUBuffer[]) b.destroy();
  if (old.ts) { old.ts.q.destroy(); old.ts.res.destroy(); for (const r of old.ts.ring) if (!r.busy) r.b.destroy(); }
  for (const r of previous.ring) {
    if (!r.busy) { r.c.destroy(); r.v.destroy(); }
  }
}
flowGrid.addEventListener('change', () => {
  const n = Number(flowGrid.value);
  if (!wgx.on || !flowSizes.includes(n) || n === wgx.gf.n) return;
  flowSide = n;
  syncDomain();
  try { localStorage.setItem(flowKey, String(n)); } catch {}
  showGrid();
});
function showGrid() {
  smoothView.disabled = !wgx.on;
  if (wgx.st) wgx.st.smooth = smoothView.checked;
  flowGrid.disabled = !wgx.on;
  flowGrid.value = String(wgx.on ? wgx.gf.n : NFL);
  grid.disabled = !wgx.on;
  grid.value = wgx.on ? pref : String(NGS);
  const dims = wgx.on ? wgx.st.ngs+' × '+wgx.st.rows : NGS+'²';
  $('gridStatus').textContent = renderReady()
    ? (wgx.on ? 'WebGPU' : 'WebGL 2') + ' · ' + dims + (chemSide() > 1536 ? ' · High GPU load' : '')
    : 'Graphics unavailable';
  $('nogl').hidden = renderReady();
}
export function syncDomain() {
  if (!wgx.on) return;
  if (wgx.link) syncFlow(prm.mode==='gs' ? wgx.domain?.() : null);
  if (prm.mode!=='gs') return;
  const plan = wgx.domain?.();
  const budget = pref==='auto' ? wgx.autoGrid : Number(pref);
  const [w,h] = gridSize(budget,plan?.ratio || 1);
  wgx.st.resizeChem(w,h);
  const metric = wgx.st.setMetric(plan ? wgx.metricSettings(plan) : null);
  if (metric) $('metricInfo').textContent =
    'Base surface · '+metric.substeps+' substeps'+(metric.limited ? ' · Diffusion limited in compressed regions' : '');
  const g = wgx.gf;
  $('domainInfo').textContent = w+' × '+h+' cells · '+(w/h).toFixed(2)+':1'+
    (plan?.active ? ' · '+plan.along+' × '+plan.transverse+' repeats' : '')+
    (g.nx!==g.ny || g.sym || g.metric ? ' · flow '+g.nx+' × '+g.ny+(g.sym ? ' double cover' : '') : '');
  const c = wgx.surfaceChart as ConformalChart | null;
  $('flowInfo').textContent = !plan?.active ? '' : c && g.metric
    ? 'Conformal chart · '+(c.sx*c.Ly/(c.sy*c.Lx)).toFixed(2)+':1'+(Math.abs(c.gam) > 1e-6 ? ' · shear '+c.gam.toFixed(2) : '')
      +' · distortion '+((c.distortion-1)*100).toFixed(2)+'%'
    : $('metricFlow').disabled ? 'Flat flow on the chart. Set both repeat counts to 1 for surface flow.' : 'Flat flow on the chart';
  showGrid();
}
// src/render.ts: set the chemistry grid ('auto' or a side), flow grid and smoothing for a render without saving
// them; returns the previous choices, to pass back afterwards
export function setGrids(o: { chem?: string, flow?: number, smooth?: boolean }) {
  const old = { chem: pref, flow: flowSide, smooth: smoothView.checked };
  if (o.chem !== undefined) { if (!['auto','256','512','1024','2048'].includes(o.chem)) throw Error('Chemistry grid: auto, 256, 512, 1024 or 2048'); pref = o.chem; }
  if (o.flow !== undefined) { if (!flowSizes.includes(o.flow)) throw Error('Flow grid: 64, 128, 256 or 512'); flowSide = o.flow; }
  if (o.smooth !== undefined) smoothView.checked = o.smooth;
  syncDomain(); showGrid();
  return old;
}
grid.addEventListener('change', () => {
  if (!wgx.on) return;
  pref = grid.value;
  syncDomain();
  try { localStorage.setItem(gridKey, pref); } catch {}
  showGrid();
});
initGL();
// if the GPU resets (driver timeout, too much load), the canvas goes black: rebuild instead of staying dead
canvas.addEventListener('webglcontextlost', (e: any) => { e.preventDefault(); glOK = false; sim.contextLost = (sim.contextLost || 0) + 1; });
canvas.addEventListener('webglcontextrestored', () => {
  initGL();
  if (wgx.on) { wgx.glCrowd = mfg; wgSync(); }
  WAVE.e0 = 40; reseedAll();
});
// the programs that depend on the kinetics, compiled on first use and cached per model
export function KP(id = prm.kin) {
  if (!glOK) return Object.fromEntries(['rd','splat','draw','red','wave','wfill','iseed'].map(wid => [wid,{wid,kin:id}]));
  if (!P.k[id]) { const M = RD[id]; P.k[id] = { rd: prog(fsRD(M)), splat: prog(fsSplat(M)), draw: prog(fsDraw(M)), red: prog(fsRed(M)), wave: prog(fsWave(M)), wfill: prog(fsWFill(M)), iseed: prog(fsImgSeed(M)) };
    for (const key in P.k[id]) Object.assign(P.k[id][key], { wid: key, kin: id }); }
  return P.k[id];
}
export function rdParams(M, p, q, kap, ws, sg, beta, ss, imgK = 0) {
  return { uImgK: imgK, uQoff: M.imgOff, uInv: prm && prm.imgInv ? 1 : 0, uP: p, uQ: q, uKap: kap, uWs: ws, uSg: sg,
    uBeta: beta, uE0: WAVE.e0, uSS: [ss[0], ss[1]], uLo: [M.lo[0], M.lo[1]], uHi: [M.hi[0], M.hi[1]] };
}
export function bindTex(unit, t, loc) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(loc, unit); }
// run a full-screen pass reading `field` (uState) and writing its other buffer (or the screen); params: setUniforms
export function pass(pr, params, field = chem, toScreen = false) {
  if (pr.wid && wgActive()) { wgx.st.pass(pr.wid, pr.kin || prm.kin, params, field === wave ? 'wave' : 'chem', toScreen); return; }
  gl.useProgram(pr.p); gl.bindVertexArray(vao);
  bindTex(0, field.s[field.cur].t, pr.u.uState);
  if (pr.u.uVel) bindTex(1, velTex, pr.u.uVel);
  if (pr.u.uWave) bindTex(2, wave.s[wave.cur].t, pr.u.uWave);
  if (pr.u.uChem) bindTex(3, chem.s[chem.cur].t, pr.u.uChem);
  if (pr.u.uImg) bindTex(4, imgS.tex, pr.u.uImg);
  if (pr.u.uTrail) bindTex(5, trail.t, pr.u.uTrail);
  if (pr.u.uFld) bindTex(6, claF.t, pr.u.uFld);
  if (pr.u.uVoff) gl.uniform1f(pr.u.uVoff, 0.5 / NFL);
  if (params) setUniforms(pr, params);
  if (toScreen) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height); }
  else { gl.bindFramebuffer(gl.FRAMEBUFFER, field.s[1 - field.cur].f); gl.viewport(0, 0, field.n, field.n); }
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  if (!toScreen) field.cur = 1 - field.cur;
}
export function uploadVel(data) { gl.bindTexture(gl.TEXTURE_2D, velTex); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, NFL, NFL, gl.RGBA, gl.FLOAT, data); }
// src/sim.ts's surfaceParams() set by uniform location, for src/mfg.ts's own programs
export function bindSurface(u, hue) {
  const s = surfaceParams(hue);
  gl.uniform1f(u.uHue, s.uHue); gl.uniform2fv(u.uTint, s.uTint); gl.uniform1i(u.uMaterial, s.uMaterial);
  gl.uniform1f(u.uAngle, s.uAngle); gl.uniform3fv(u.uDetail, s.uDetail); gl.uniform1f(u.uRelief, s.uRelief);
}
export function clearWave() {
  if (wgx.on) wgx.st.clearWave();
  if (!glOK) return;
  const z = new Float32Array(NW * NW * 4);
  for (const w of wave.s) { gl.bindTexture(gl.TEXTURE_2D, w.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NW, NW, 0, gl.RGBA, gl.FLOAT, z); }
}

// ---- particles ----
// (re)allocate side² particles of a kind: tracers start uniform on the tile with random ages and lifetimes;
// sand is poured by FS_SANDSEED (uniform, or from the image)
export function partAlloc(side, kind) {
  for (const p of parts.s || []) { gl.deleteTexture(p.t); gl.deleteFramebuffer(p.f); }
  // The sand seed kernel overwrites every grain. Avoid generating and uploading two unused clouds.
  const d = kind === 'sand' && wgActive() ? null : new Float32Array(side * side * 4);
  if (d) for (let i = 0; i < side * side; i++) { d[4 * i] = randomFor('particles'); d[4 * i + 1] = randomFor('particles'); const life = 2 + 4 * randomFor('particles'); d[4 * i + 2] = life * randomFor('particles'); d[4 * i + 3] = life; }
  if (wgActive()) { wgx.st.setParticles(side, d); parts.s = []; }
  else parts.s = [0, 1].map(() => { const t = tex(side, side, gl.RGBA32F, gl.FLOAT, gl.NEAREST, d); const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f }; });
  parts.n = side; parts.cur = 0; parts.kind = kind; parts.per = kind === 'sand' ? 2 : 1; parts.fresh = true;
  if (kind === 'sand') pourSand($('sandImage').checked);
}
export function pourSand(fromImage) {
  // with no music, a logo of sand rests for 3 s before the idle plate shakes it (it ramps in over the 4th);
  // music shakes it at once
  sim.claRest = fromImage && imgS.has ? 4 : 0;
  pass(P.sseed, { uSeed: randomFor('sand') * 1e4, uImgOn: fromImage && imgS.has ? 1 : 0, uInv: prm.imgInv ? 1 : 0 }, parts);
  // Sand is rendered as points. Its first WebGPU step only reads the freshly poured buffer.
  if (wgActive()) { parts.fresh = true; if (fromImage) wgx.st.flush(); return; }
  // both buffers equal: no streaks on the first frame
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, parts.s[parts.cur].f); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, parts.s[1 - parts.cur].f);
  gl.blitFramebuffer(0, 0, parts.n, parts.n, 0, 0, parts.n, parts.n, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  parts.fresh = true;
}
// the trail buffer fades by e^{−dt/τ} each frame (τ = 0: cleared), then the particles are added to it
export function trailFade(dt, tau) {
  const W = canvas.width, H = canvas.height;
  if (wgActive()) {
    const period = wgx.surfacePeriod?.() || 0;
    const chart = wgx.boundary?.() || period;
    if (wgx.trailPeriod !== chart) parts.fresh = true;
    wgx.trailPeriod = chart;
    return wgx.st.fade(W, H, tau > 0 && !parts.fresh ? Math.exp(-dt / tau) : 0);
  }
  if (!trail.t || trail.w !== W || trail.h !== H) {
    if (trail.t) { gl.deleteTexture(trail.t); gl.deleteFramebuffer(trail.f); }
    trail.t = tex(W, H, gl.RGBA16F, gl.HALF_FLOAT, gl.NEAREST); trail.f = gl.createFramebuffer(); trail.w = W; trail.h = H;
    gl.bindFramebuffer(gl.FRAMEBUFFER, trail.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, trail.t, 0);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, trail.f); gl.viewport(0, 0, W, H);
  if (!(tau > 0) || parts.fresh) { gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); return; }
  gl.useProgram(P.zero.p); gl.bindVertexArray(vao);
  gl.enable(gl.BLEND); gl.blendColor(0, 0, 0, Math.exp(-dt / tau)); gl.blendFunc(gl.ZERO, gl.CONSTANT_ALPHA);
  gl.drawArrays(gl.TRIANGLES, 0, 3); gl.disable(gl.BLEND);
}
// draw the particles into the trail buffer, one copy per tile of period per that the view shows
export function partDraw(o) {
  const W = canvas.width, H = canvas.height, mn = Math.min(W, H), per = parts.per;
  const period = wgActive() && wgx.surfacePeriod?.() || 0;
  const st = wgActive() && prm.mode==='gs' && !period && wgx.st;
  const short = st && Math.min(st.ngs,st.rows);
  const uStretch = st ? [st.ngs/short,st.rows/short] : [1,1];
  const dx = (period || W / mn / o.zoom / uStretch[0]) * .5, dy = (period || H / mn / o.zoom / uStretch[1]) * .5;
  const center = wgActive() && wgx.boundary?.() ? per/2 : .5;
  const x0 = center - dx, x1 = center + dx, y0 = center - dy, y1 = center + dy;
  const i0 = Math.floor(x0 / per), j0 = Math.floor(y0 / per), nx = Math.floor(x1 / per) - i0 + 1, ny = Math.floor(y1 / per) - j0 + 1;
  const uniforms = { uRes: [W, H], uT0: [i0, j0], uZoom: o.zoom, uPer: per, uWs: 1 / (1.5 * (fluid.wrms || 1) + 1e-3), uUs: 1 / (1.5 * (fluid.urms || 1) + 1e-3),
    uA: o.a, uPt: o.pt || 1, uHue: o.hue || 0, uW: parts.n, uTN: nx, uCol: o.col || 0, uCm: sim.cm.a, uCmN: sim.cm.n };
  if (wgActive()) {
    const uBC = wgx.boundary?.() || 0;
    wgx.st.points({ ...uniforms, uPeriod: period, uBC, uStretch }, uBC ? 1 : nx * ny, o.line && !parts.fresh);
    parts.fresh = false; return;
  }
  const pr = P.pt; gl.useProgram(pr.p); gl.bindVertexArray(vao);
  bindTex(0, parts.s[1 - parts.cur].t, pr.u.uP0); bindTex(1, parts.s[parts.cur].t, pr.u.uP1); bindTex(2, velTex, pr.u.uVel);
  const u = pr.u;
  setUniforms(pr, uniforms);
  gl.bindFramebuffer(gl.FRAMEBUFFER, trail.f); gl.viewport(0, 0, W, H);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
  const N = parts.n * parts.n;
  if (o.line && !parts.fresh) { gl.uniform1i(u.uLine, 1); gl.drawArraysInstanced(gl.LINES, 0, 2 * N, nx * ny); }
  gl.uniform1i(u.uLine, 0); gl.drawArraysInstanced(gl.POINTS, 0, N, nx * ny);
  gl.disable(gl.BLEND); parts.fresh = false;
}
// flow tracers for this frame: T = fluid time advanced.
// Brightness is normalized so a uniform cloud has about the same overall light whatever the count, zoom and trail:
// a pixel is crossed ≈ ρ·v·τ times per trail length (ρ tracers per px², v px per frame, τ in frames), so each
// tracer adds trA·1.5/(ρ (1 + v τ)), and the trail sum stays O(trA)
export function tracerStep(dt, T, {zoom, wavePush, push, trailTime, brightness}) {
  const side = prm.trN;
  if (parts.kind !== 'trk' || parts.n !== side || (wgActive() ? wgx.st.side !== side || parts.s.length : !parts.s.length)) partAlloc(side, 'trk');
  const H = T / (2 * Math.PI), umax = fluid.umax || 3 * (fluid.urms || 0);
  const nsub = clamp(Math.ceil(Math.abs(H) * umax * fluid.n), 1, 8);
  const pushK = prm.trPush && (prm.waves || studioWaves()) ? wavePush : 0;
  pass(P.trk, { uH: H, uDt: dt, uSeed: randomFor('tracers') * 1e4, uNG: chemSide(), uPush: [pushK, 3 * push * dt], uSub: nsub }, parts);
  trailFade(dt, trailTime);
  const tilePx = zoom * Math.min(canvas.width, canvas.height), rho = side * side / (tilePx * tilePx);
  const vPx = (fluid.urms || 0.5) * Math.abs(H) * tilePx, tauF = trailTime / Math.max(dt, 1e-3);
  partDraw({ zoom, a: brightness * 1.5 / (rho * (1 + vPx * tauF)), col: prm.trCol, line: true, hue: sim.hue });
}

// ---- image (logo) input: a mask m ∈ [0,1] on the chemistry tile ----
// fit inside the tile with a 10% margin; alpha if the image has transparency, else luminance, inverted when the
// border is lighter than the middle (dark logo on white); stretched to [0,1]; Gaussian blur σ = 3 px so the
// regime boundary is a few cells wide. Returned with row 0 at the top (canvas order).
export function imgMask(src) {
  const n = NGS, cv = document.createElement('canvas'); cv.width = cv.height = n;
  const cx = cv.getContext('2d', { willReadFrequently: true });
  const sc = 0.8 * n / Math.max(src.width, src.height), w = Math.max(1, Math.round(src.width * sc)), h = Math.max(1, Math.round(src.height * sc));
  const ox = (n - w) >> 1, oy = (n - h) >> 1;
  cx.clearRect(0, 0, n, n); cx.drawImage(src, ox, oy, w, h);
  const d = cx.getImageData(0, 0, n, n).data, m = new Float32Array(n * n);
  let transp = 0, ring = 0, nring = 0, mid = 0, nmid = 0;
  for (let y = oy; y < oy + h; y++) for (let x = ox; x < ox + w; x++) if (d[4 * (y * n + x) + 3] < 250) transp++;
  const useA = transp > 0.02 * w * h;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const i = y * n + x, a = d[4 * i + 3] / 255, lum = (0.2126 * d[4 * i] + 0.7152 * d[4 * i + 1] + 0.0722 * d[4 * i + 2]) / 255;
    const inR = x >= ox && x < ox + w && y >= oy && y < oy + h;
    m[i] = useA ? (inR ? a : 0) : inR ? lum : -1;
    if (!useA && inR) { const edge = x < ox + 2 || x >= ox + w - 2 || y < oy + 2 || y >= oy + h - 2; if (edge) { ring += lum; nring++; } else { mid += lum; nmid++; } }
  }
  if (!useA) {
    const bgL = nring ? ring / nring : 1, inv = bgL > (nmid ? mid / nmid : 0.5);
    for (let i = 0; i < n * n; i++) { const v = m[i] < 0 ? bgL : m[i]; m[i] = inv ? 1 - v : v; }
  }
  let lo = Infinity, hi = -Infinity; for (const v of m) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (let i = 0; i < n * n; i++) m[i] = hi > lo ? (m[i] - lo) / (hi - lo) : 0;
  // separable periodic Gaussian blur, σ = 3 px
  const r = 9, k = Array.from({ length: 2 * r + 1 }, (_, j) => Math.exp(-((j - r) ** 2) / 18)), ks = k.reduce((a, b) => a + b);
  const tmp = new Float32Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let s = 0; for (let j = -r; j <= r; j++) s += k[j + r] * m[y * n + ((x + j + n) % n)]; tmp[y * n + x] = s / ks; }
  const out = new Uint8Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let s = 0; for (let j = -r; j <= r; j++) s += k[j + r] * tmp[((y + j + n) % n) * n + x]; out[y * n + x] = Math.round(255 * clamp(s / ks, 0, 1)); }
  return out;
}
// upload the mask (canvas order: flipped so row 0 is the bottom, like the chemistry); null = blank (all 1)
export function imgUpload(mask) {
  const n = mask ? NGS : 1, d = new Uint8Array(n * n);
  if (mask) for (let y = 0; y < n; y++) d.set(mask.subarray((n - 1 - y) * n, (n - y) * n), y * n); else d[0] = 255;
  if (wgx.on) wgx.st.setImage(mask ? Float32Array.from(d, v => v / 255) : new Float32Array(NGS * NGS).fill(1));
  if (!gl || !imgS.tex) return;
  gl.bindTexture(gl.TEXTURE_2D, imgS.tex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, n, n, 0, gl.RED, gl.UNSIGNED_BYTE, d); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
}
// the chemistry from the image: the onset seed inside, the steady state outside
// p = firing probability per site (1 = every site), all = fire whether or not the site still has pattern
export function imgSeed(p = 1, all = true) {
  if (!renderReady() || !imgS.has) return;
  sim.imgFrame = ((sim.imgFrame || 0) + 1) >>> 0;
  pass(KP().iseed, { uInv: prm.imgInv ? 1 : 0, uP: p, uAll: all ? 1 : 0, uFrame: sim.imgFrame });
}

// ---- Chladni plate: field pass ----
export function claField() {
  const L = plate.list || [];
  claModes.fill(0); L.forEach((m, i) => claModes.set(m, 4 * i));
  if (wgActive()) return wgx.st.vibration(claF.n, claModes, L.length);
  const pr = P.claf; gl.useProgram(pr.p); gl.bindVertexArray(vao);
  setUniforms(pr, { uM: claModes, uN: L.length, uRes: claF.n });
  gl.bindFramebuffer(gl.FRAMEBUFFER, claF.f); gl.viewport(0, 0, claF.n, claF.n); gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// pattern health: spatial mean and std of b (patterns ≈ 0.1, uniform field < ~0.015); after() runs once the
// numbers are in (at once on WebGL2, a frame or two later on WebGPU)
export function measure(after?: () => void) {
  if (wgActive()) { wgx.st.measure(prm.kin, (m, m2, cv) => { coverStats(m, m2, cv); if (after) after(); }); return; }
  const pr = KP().red; gl.useProgram(pr.p); gl.bindVertexArray(vao);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, chem.s[chem.cur].t); gl.uniform1i(pr.u.uState, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, red.f); gl.viewport(0, 0, NGS / 8, NGS / 8);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.readPixels(0, 0, NGS / 8, NGS / 8, gl.RGBA, gl.FLOAT, red.buf);
  let m = 0, m2 = 0, cv = 0; const n = (NGS / 8) ** 2;
  for (let i = 0; i < n; i++) { m += red.buf[4 * i]; m2 += red.buf[4 * i + 1]; cv += red.buf[4 * i + 3]; }
  m /= n; m2 /= n;
  coverStats(m, m2, cv / n);
  if (after) after();
}
function coverStats(m, m2, cv) {
  sim.bMean = m; sim.bStd = Math.sqrt(Math.max(0, m2 - m * m)); sim.cover = cv;   // mean/std of H; cover = area fraction with COV (Gray–Scott: b > 0.1)
  if (!Number.isFinite(m)) { sim.recoveries = (sim.recoveries || 0) + 1; reseed(); fluid.reset(); WAVE.e0 = 40; }
}

// adaptive energy scale: e0 tracks the 97th percentile of block-max wave energy, so crests map to ~1
export const wtmp = new Float32Array(64 * 64);
export function measureWave(dt) {
  gl.useProgram(P.wred.p); gl.bindVertexArray(vao);
  bindTex(0, wave.s[wave.cur].t, P.wred.u.uState);
  gl.bindFramebuffer(gl.FRAMEBUFFER, red.f); gl.viewport(0, 0, 64, 64);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.readPixels(0, 0, 64, 64, gl.RGBA, gl.FLOAT, red.buf);
  for (let i = 0; i < 4096; i++) wtmp[i] = red.buf[4 * i];
  wtmp.sort();
  const p97 = wtmp[Math.floor(0.97 * 4095)];
  if (Number.isFinite(p97) && p97 > 1e-6) WAVE.e0 = Math.exp(ema(Math.log(WAVE.e0), Math.log(0.25 * p97), dt, 1.5));
  if (!Number.isFinite(WAVE.e0) || WAVE.e0 <= 0) WAVE.e0 = 40;
}

export function reseed() {
  if (!renderReady()) return;
  const [p, q] = chooseFK(false);
  const [w,h] = wgx.on ? gridSize(NGS,wgx.st.ngs/wgx.st.rows) : [NGS,NGS];
  const d = RD[prm.kin].seed(w, p, q, () => randomFor('reseed'), h, wgx.on ? wgx.boundary?.() || 0 : 0);
  if (glOK && w===NGS && h===NGS) for (const s of state) { gl.bindTexture(gl.TEXTURE_2D, s.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NGS, NGS, 0, gl.RGBA, gl.FLOAT, d); }
  if (wgx.on) wgx.st.setChem(d,w);
  clearWave();
  if (prm.img && imgS.has && prm.mode === 'gs') imgSeed();   // a reseed (R, a new song) redraws the image too
}

// ---- WebGPU backend (default) ----
// WebGL stays available during startup and after device loss. The GPU canvas overlays
// the WebGL canvas, which remains the mouse target. Fluid and crowd swap together.
export const wgActive = () => wgx.on;
export function wgSync() {
  const active = wgActive();
  if (wgx.canvas) wgx.canvas.hidden = !active;
  if (!wgx.link) return;
  if (active) syncDomain();
  mfg = active ? wgx.crowd : wgx.glCrowd;
  const want = active ? wgx.link : wgx.cpu;
  if (fluid !== want) { want.setShells(fluid.shells); setFluid(want); }
}
// Warm the pipelines before timing a batch. Leave headroom for the fluid,
// presentation and audio by budgeting about 10 ms for chemistry at 60 Hz.
async function chooseGrid(st: StirGPU, dev: GPUDevice) {
  const rp = rdParams(RD.gs, .0367, .0649, .0025, .5, 1, 0, [1,0]);
  function sample() {
    st.pass('adv','gs',{uDisp:3,uHold:0,uInv:0,uPush:[0,0]});
    for (let i=0; i<16; i++) st.pass('rd','gs',rp);
    st.flush();
  }
  sample();
  await dev.queue.onSubmittedWorkDone();
  const start = performance.now();
  for (let i=0; i<3; i++) sample();
  await dev.queue.onSubmittedWorkDone();
  wgx.probeMs = (performance.now()-start)/3;
  return wgx.probeMs <= 2 ? 2048 : wgx.probeMs <= 10 ? 1024 : 512;
}
function fallback(reason) {
  console.warn('WebGPU unavailable:', reason);
  if (wgx.on) {
    wgx.st.lost = true;
    wgx.on = false;
    parts.kind = ''; parts.n = 0;
    wgSync();
    if (glOK) reseedAll();
  }
  showGrid();
}
async function initWebGPU() {
  let dev: GPUDevice;
  let failed = false;
  try {
    if (!navigator.gpu) throw new Error('this browser has no WebGPU');
    const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!ad) throw new Error('no WebGPU adapter');
    dev = await ad.requestDevice({ requiredFeatures: ad.features.has('timestamp-query') ? ['timestamp-query'] : [] });   // timing: the flow's substep cap
    const fail = reason => {
      if (failed) return;
      failed = true;
      fallback(reason);
      dev.destroy();
    };
    dev.addEventListener('uncapturederror', e => fail(e.error.message));
    dev.lost.then(info => fail(info.message || info.reason));
    const cv = $('viewgpu'), ctx = cv.getContext('webgpu'), format = navigator.gpu.getPreferredCanvasFormat();
    cv.width = canvas.width; cv.height = canvas.height;
    ctx.configure({ device: dev, format, alphaMode: 'opaque' });
    // the GPU fluid starts from the CPU fluid's state, the chemistry from the WebGL texture
    const gf = new GpuFluid(dev, { n: flowSide, shells: fluid.shells, rng: () => randomFor('fluid') });
    const st = new StirGPU(dev, { ngs: 1024, imageSide: NGS, nw: NW, nfl: flowSide, vel: gf.buf.vel, ctx, format });
    wgx.autoGrid = await chooseGrid(st, dev);
    if (failed) return;
    st.resizeChem(pref === 'auto' ? wgx.autoGrid : Number(pref));
    if (flowSide === NFL) { gf.setOmegaHat(fluid.wr, fluid.wi); gf.copyPhases(fluid.bands); }
    if (glOK) { gl.bindFramebuffer(gl.FRAMEBUFFER, state[chem.cur].f); const b = new Float32Array(NGS * NGS * 4); gl.readPixels(0, 0, NGS, NGS, gl.RGBA, gl.FLOAT, b); st.setChem(b); }
    st.needsLens = () => wgx.needsLens?.();
    st.surfacePeriod = () => wgx.surfacePeriod?.() || 0;
    st.surfaceOn = () => !!wgx.surfaceOn?.();
    st.tunnel = () => !!wgx.tunnel?.();
    st.continuous = () => prm.mode==='gs' && !!wgx.domain?.().active;
    st.boundary = () => wgx.boundary?.() || 0;
    st.clearWave();
    const crowd = createAggregation(st, surfaceParams, mfg?.read().m);  // transfer the current density once
    st.flush();
    if (!glOK) P = Object.fromEntries(['trk','adv','sand','sseed','clad'].map(wid => [wid,{wid}]));
    Object.assign(wgx, { on: true, st, gf, crowd, glCrowd: mfg, link: new FluidLink(gf, st), cpu: fluid, canvas: cv, dev, info: ad.info });
    // Migrate a particle cloud if the user switched modes during adapter startup.
    if (glOK && parts.s?.length) {
      const data = new Float32Array(parts.n * parts.n * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, parts.s[parts.cur].f);
      gl.readPixels(0,0,parts.n,parts.n,gl.RGBA,gl.FLOAT,data);
      st.setParticles(parts.n,data);
      for (const p of parts.s) { gl.deleteTexture(p.t); gl.deleteFramebuffer(p.f); }
      parts.s = []; parts.fresh = true;
    }
    imgUpload(imgS.mask);
    wgSync();
    if (!glOK) reseed();
    showGrid();
    console.info('WebGPU backend on for all modes:', [ad.info?.vendor, ad.info?.architecture].filter(Boolean).join(' '));
  } catch (e) {
    if (!failed) { failed = true; fallback(e?.message || e); dev?.destroy(); }
  }
}
$('nogl').hidden = wgx.want || glOK;
wgx.ready = wgx.want ? initWebGPU() : Promise.resolve(showGrid());
