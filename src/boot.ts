// Start-up and the animation loop; window.__viz (the console and test handle).
import './ui.ts';   // load order: the previous module first (see src/main.ts)
import { FFT2D } from './fluid.ts';
import { RD, RDRef } from './rd.ts';
import { MFG, MFGRef, mfgDepths, mfgStab } from './mfg.ts';
import { CLA } from './chladni.ts';
import { $, MAP, NFL, NGS, NW, ema } from './config.ts';
import { StirGPU } from './stirgpu.ts';
import { audio, feat, offline } from './audio.ts';
import { WAVE, fluid, guard, hooks, prm, renderState, sim, trial, velData } from './state.ts';
import { KP, P, renderReady, canvas, chem, claF, gl, imgMask, imgUpload, imgS, measure, mfg, parts, pass, plate, pourSand, rdParams, reseed, state, uploadVel, wave, wgx } from './gpu.ts';
import { COVER, reseedAll, setMode, step } from './sim.ts';
import { imgRestore, loadDemo, setImage, setKin, start, ui } from './ui.ts';
import { rec } from './rec.ts';
import { lens } from './lens.ts';

ui.init(); reseed(); imgRestore();
export let last = performance.now(), fpsS = 60, cpuMs = 0;
export function loop(now) {
  if (trial?.rendering || renderState.on) { last=now; requestAnimationFrame(loop); return; }
  let dt = Math.min(0.05, Math.max(0, (now - last) / 1000)); last = now;
  if (offline.on) { dt = 1 / 60; offline.t += dt; if (offline.t > offline.buf.duration) offline.on = false; }
  if (dt > 0) fpsS = ema(fpsS, 1 / dt, dt, 0.5);
  const t0 = performance.now();
  let idle = false;   // Studio, with the song paused: keep the last picture
  try {
    if (renderReady()) {
      if (trial) trial.advance(audio.time,now);
      else if (!(idle = !!hooks.idle?.(dt))) { step(dt); lens.apply(dt); }
    }
  } catch (e) { if (trial) trial.error=e; else console.error(e); }   // src/lens.ts: view-only last pass
  if (wgx.on) wgx.st.flush();   // WebGPU: submit anything a frame recorded without drawing
  rec.frame();   // src/rec.ts: one video frame of the picture while recording
  cpuMs = ema(cpuMs, performance.now() - t0, 0.1, 1);
  ui.update(fpsS);
  if (idle) $('fps').textContent = 'paused';
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
window.__viz = { feat, sim, get fluid() { return fluid; }, audio, prm, wgx, loadDemo, MAP, offline, guard, COVER, WAVE, MFG, mfgDepths, setMode, setKin, RD, get mfg() { return mfg; },
  plate, CLA, imgS, setImage, imgMask, pourSand, parts,
  // particle state (x, y, age, life) as a Float32Array side²·4 (tests)
  readParts() {
    if (wgx.on && !parts.s?.length && wgx.st.particles) {
      const {s, cur} = wgx.st.particles;
      return wgx.st.read(s[cur]);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, parts.s[parts.cur].f); const b = new Float32Array(parts.n * parts.n * 4); gl.readPixels(0, 0, parts.n, parts.n, gl.RGBA, gl.FLOAT, b); return b; },
  // the plate field (A², ∂xA², ∂yA²) at texel centres, side claF.n (tests)
  readField() { if (wgx.on && wgx.st.plate) return wgx.st.read(wgx.st.plate);
    gl.bindFramebuffer(gl.FRAMEBUFFER, claF.f); const b = new Float32Array(claF.n * claF.n * 4); gl.readPixels(0, 0, claF.n, claF.n, gl.RGBA, gl.FLOAT, b); return b; },
  // velocity texture contents as uploaded (tests: CPU tracer reference)
  get velData() { return velData; },
  readChem() { if (wgx.on) return wgx.st.readChem();
    gl.bindFramebuffer(gl.FRAMEBUFFER, chem.s[chem.cur].f); const b = new Float32Array(NGS * NGS * 4); gl.readPixels(0, 0, NGS, NGS, gl.RGBA, gl.FLOAT, b); return b; },
  // run n frames of dt without requestAnimationFrame (a hidden browser pane stops rAF entirely)
  advance(n = 60, dt = 1 / 60) { for (let i = 0; i < n; i++) { if (offline.on) { offline.t += dt; if (offline.t > offline.buf.duration) offline.on = false; } step(dt); lens.apply(dt); } ui.update(60); return sim.t; },
  // GPU reaction step vs the float64 CPU reference (RDRef) from the model's seed: max |Δ(u, v)| after
  // `steps` steps at (p, q) (default: the manual values), no flow, no ω swing, full reaction clock
  rdCompare(id = prm.kin, steps = 20, p, q) {
    const M = RD[id], K = KP(id); p = p ?? prm.man[id][0]; q = q ?? prm.man[id][1];
    sim.hold = true;
    let seed = 5; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
    const d = M.seed(NGS, p, q, rnd), ref = new RDRef(NGS, id); ref.setField(d);
    // float32 round trip so both start from the same numbers
    for (let i = 0; i < NGS * NGS; i++) { ref.u[i] = Math.fround(ref.u[i]); ref.v[i] = Math.fround(ref.v[i]); }
    for (const s of state) { gl.bindTexture(gl.TEXTURE_2D, s.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NGS, NGS, 0, gl.RGBA, gl.FLOAT, d); }
    const ss = M.ss(p, q);
    for (let i = 0; i < steps; i++) { pass(K.rd, rdParams(M, p, q, 0, 1, 1, 0, ss)); ref.step(p, q); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, chem.s[chem.cur].f); const b = new Float32Array(NGS * NGS * 4); gl.readPixels(0, 0, NGS, NGS, gl.RGBA, gl.FLOAT, b);
    let e = 0, sc = 0; for (let i = 0; i < NGS * NGS; i++) { e = Math.max(e, Math.abs(b[4 * i] - ref.u[i]), Math.abs(b[4 * i + 1] - ref.v[i])); sc = Math.max(sc, Math.abs(ref.u[i]), Math.abs(ref.v[i])); }
    sim.hold = false; reseed();
    return { maxErr: e, scale: sc, rel: e / sc };
  },
  // GPU step vs the float64 CPU reference (MFGRef) from the same field: max |Δm| / max m after `steps`
  mfgCompare(steps = 30, dt = 0.01, opt = {}) {
    const N = mfg.N, keep = prm.mode, keepOpt = { ...MFG.opt }; prm.mode = 'gs';   // keep the frame loop off the MFG state
    Object.assign(MFG.opt, { stretch: 1, angle: 0, lam2: 0, topK: 6 }, opt);
    let seed = 11; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296 - 0.5);
    const m0 = new Float32Array(N * N);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const X = 2 * Math.PI * x / N, Y = 2 * Math.PI * y / N;
      m0[y * N + x] = 1 + 0.6 * Math.cos(5 * X) * Math.cos(3 * Y) + 0.3 * Math.sin(10 * X + 2 * Y) + 0.05 * rnd(); }
    const D = mfgDepths([0, 0, 1, 0, 1, 0], 0.5), ref = new MFGRef(N, FFT2D);
    ref.D = D.slice(); ref.setField(Float64Array.from(m0)); mfg.st.D = D.slice(); mfg.upload(m0);
    const err = (r, expected) => {
      let e = 0, mm = 0;
      for (let i = 0; i < N*N; i++) { e = Math.max(e, Math.abs(r.m[i] - expected[i])); mm = Math.max(mm, expected[i]); }
      return e/mm;
    };
    // The zero Fourier mode is normalized by both solvers on upload.
    mfg.setPush(null,0,0,0);
    const expected = ref.m.slice();
    const initial = mfg.read();
    for (let s = 0; s < steps; s++) { let mx = 0; for (const q of ref.m) mx = Math.max(mx, q); mfg.st.A = mfgStab(mx); mfg.step(dt); ref.step(dt); }
    const final = mfg.read();
    mfg.reseed(); Object.assign(MFG.opt, keepOpt); prm.mode = keep;
    const report = ([a,b]) => ({ upload: err(a,expected), ['step'+steps]: err(b,ref.m) });
    return wgx.on ? Promise.all([initial,final]).then(report) : report([initial,final]);
  },
  waveStats() {
    if (wgx.on) return wgx.st.readWave().then(b => {
      let emax = 0, phimax = 0;
      for (let i=0; i<b.length; i+=4) { emax=Math.max(emax,b[i+2]); phimax=Math.max(phimax,Math.abs(b[i])); }
      return {emax,phimax};
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, wave.s[wave.cur].f); const b = new Float32Array(NW * NW * 4); gl.readPixels(0, 0, NW, NW, gl.RGBA, gl.FLOAT, b);
    let mx = 0, mp = 0; for (let i = 0; i < NW * NW; i++) { mx = Math.max(mx, b[4 * i + 2]); mp = Math.max(mp, Math.abs(b[4 * i])); } return { emax: mx, phimax: mp }; },
  async runOffline(b64) {
    await audio.init(); const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const buf = await audio.ctx.decodeAudioData(bin.buffer);
    reseedAll(); feat.resetStats();
    offline.buf = buf; offline.t = 0; offline.det = null; offline.on = true; return buf.duration;
  }, get cpu() { return cpuMs; },
  testGPU, wgCompare: (kin?) => wgCompare(kin), wgRdCompare: (id?, steps?) => wgRdCompare(id, steps), wgBench: (o?) => wgBench(o) };

// ---- WebGPU backend checks (open the page with ?gpu=webgpu) ----
// A separate StirGPU instance on the app's device, so the running picture is not disturbed.
const f16 = (Math as any).f16round || ((x) => { const a = Math.abs(x); if (!(a >= 6.103515625e-5)) return Math.sign(x) * Math.round(a * 2 ** 24) / 2 ** 24;
  const s = 2 ** (Math.floor(Math.log2(a)) - 10); return Math.sign(x) * Math.round(a / s) * s; });
function testGPU(ngs = NGS) {
  const st = new StirGPU(wgx.dev, { ngs, nw: NW, nfl: NFL, vel: null });
  const vb = wgx.dev.createBuffer({ size: NFL * NFL * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  st.setVel(vb); return { st, vb };
}
function errs(a, b, comps, inp?) {
  let e = 0, sc = 0, at = 0, nbig = 0; const n = a.length / 4;
  for (let i = 0; i < n; i++) for (const c of comps) { const d = Math.abs(a[4 * i + c] - b[4 * i + c]); if (d > e) { e = d; at = i; } if (d > 1e-4) nbig++; sc = Math.max(sc, Math.abs(a[4 * i + c])); }
  const v = (x) => comps.map((c) => +x[4 * at + c].toPrecision(5));
  return { maxErr: +e.toExponential(2), rel: +(e / (sc || 1)).toExponential(2), over1e4: nbig, at: [at % Math.sqrt(n), Math.floor(at / Math.sqrt(n))], webgl: v(a), webgpu: v(b), ...(inp ? { input: v(inp), passChange: +Math.max(...comps.map((c) => { let m = 0; for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(a[4 * i + c] - inp[4 * i + c])); return m; })).toExponential(2) } : {}) };
}
function glRead(F, n) { gl.bindFramebuffer(gl.FRAMEBUFFER, F.s[F.cur].f); const b = new Float32Array(n * n * 4); gl.readPixels(0, 0, n, n, gl.RGBA, gl.FLOAT, b); return b; }
async function gpuPixels(st, kin, dp, w, h) {
  const dev = wgx.dev, tex = dev.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  st.draw(kin, dp, dp.post ? st.lensSource(w,h) : tex.createView(), 'rgba8unorm');
  if (dp.post) st.lens(dp.post, tex.createView());
  const bpr = Math.ceil(w * 4 / 256) * 256, buf = dev.createBuffer({ size: bpr * h, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const e = dev.createCommandEncoder(); e.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr }, [w, h]); dev.queue.submit([e.finish()]);
  await buf.mapAsync(GPUMapMode.READ); const r = new Uint8Array(buf.getMappedRange()), out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) out.set(r.subarray(y * bpr, y * bpr + w * 4), (h - 1 - y) * w * 4);   // to WebGL's row order (bottom first)
  buf.unmap(); buf.destroy(); tex.destroy(); return out;
}
// every stirred-mode pass on both backends from the same inputs (the live chemistry, the live flow rounded to half
// floats as the WebGL velocity texture holds it, a synthetic wave field): max |Δ| and its ratio to the field's max
async function wgCompare(kin = prm.kin) {
  if (!wgx.on) return 'WebGPU backend is off: open the page with ?gpu=webgpu';
  if (wgx.st.ngs !== NGS || wgx.st.rows !== NGS || wgx.gf.n !== NFL || wgx.gf.nx !== NFL || wgx.gf.ny !== NFL || wgx.gf.metric) return 'Select square 512 chemistry and 64 flow for WebGL parity checks';
  const M = RD[kin], K = KP(kin), [p, q] = prm.man[kin], ss = M.ss(p, q), { st, vb } = testGPU();
  const chemIn = await wgx.st.readChem(), velIn = Float32Array.from(await st.read(wgx.gf.buf.vel), f16);
  wgx.dev.queue.writeBuffer(vb, 0, velIn);
  const waveIn = new Float32Array(NW * NW * 4);
  for (let y = 0; y < NW; y++) for (let x = 0; x < NW; x++) {
    const dx = (x - 0.35 * NW + 1.5 * NW) % NW - NW / 2, dy = (y - 0.6 * NW + 1.5 * NW) % NW - NW / 2, r = Math.hypot(dx, dy), g = Math.exp(-((r - 40) ** 2) / 120);
    const i = 4 * (y * NW + x); waveIn[i] = 0.02 * g * Math.cos(0.5 * r); waveIn[i + 1] = 0.6 * g * Math.sin(0.5 * r); waveIn[i + 2] = 3 * WAVE.e0 * g; waveIn[i + 3] = 1;
  }
  const glSet = () => {
    for (const s of state) { gl.bindTexture(gl.TEXTURE_2D, s.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NGS, NGS, 0, gl.RGBA, gl.FLOAT, chemIn); }
    for (const s of wave.s) { gl.bindTexture(gl.TEXTURE_2D, s.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NW, NW, 0, gl.RGBA, gl.FLOAT, waveIn); }
    uploadVel(velIn);
  };
  const gpuSet = () => { st.setChem(chemIn); st.setWave(waveIn); st.chem.cur = st.wave.cur = 0; };
  const rp = rdParams(M, p, q, 0.06 * Math.abs(q), 0.5, 0.8, 0.6, ss);
  const cases: any[] = [
    ['image hold', P.adv, 'adv', { uDisp: 3, uPush: [0, 0], uHold: 0.8, uInv: 0 }, 'chem', 1],
    ['image reaction', K.rd, 'rd', { ...rp, uImgK: 0.9, uInv: 1 }, 'chem', 4],
    ['image seed', K.iseed, 'iseed', { uAll: 1, uP: 1, uFrame: 17, uInv: 0 }, 'chem', 1],
    ['image refill', K.iseed, 'iseed', { uAll: 0, uP: 0.3, uFrame: 321, uInv: 1 }, 'chem', 1],
    ['adv + push', P.adv, 'adv', { uDisp: 3, uPush: [40, 0.5], uHold: 0, uInv: 0 }, 'chem', 1],
    ['adv waves', P.adv, 'adv', { uDisp: 0.4, uPush: [0, 0], uHold: 0, uInv: 0 }, 'wave', 1],
    ['splat', K.splat, 'splat', { uS: [0.3, 0.4, 20, 1, 0.7, 0.2, 35, 0.6, 0.5, 0.8, 25, -1, ...new Array(20).fill(0)], uCount: 3, uSS: ss }, 'chem', 1],
    ['rd ×1', K.rd, 'rd', rp, 'chem', 1], ['rd ×4', K.rd, 'rd', rp, 'chem', 4], ['rd ×7', K.rd, 'rd', rp, 'chem', 7], ['rd ×40', K.rd, 'rd', rp, 'chem', 40],
    ['wave', K.wave, 'wave', { uDt: 0.004, uC0: 64, uGam: 1, uM2: WAVE.m2, uAlpha: 0.3, uLam: WAVE.lam, uWs: 0.5, uSrc: [0.3, 0.6, WAVE.amp, WAVE.radius] }, 'wave', 1],
    ['wfill', K.wfill, 'wfill', { uMu: 3, uDt: 1 / 60, uE0: WAVE.e0, uRip: 0, uSS: ss, uLo: M.lo, uHi: M.hi }, 'chem', 1],
    ['wfill ripple', K.wfill, 'wfill', { uMu: 3, uDt: 1 / 60, uE0: WAVE.e0, uRip: 30, uSS: ss, uLo: M.lo, uHi: M.hi }, 'chem', 1],
  ];
  const w = canvas.width, h = canvas.height, base = { uRes: [w, h], uZoom: 1.3, uTrOn: 0, uFocus: 0.4, uHue: 0.1, uTint: [0.8, 0.6], uMaterial: 0, uAngle: 0.7,
    uDetail: [0.6, 0.5, 0.5], uRelief: 1, uFlash: 0.3, uView: 0, uWaveVis: 1, uE0: WAVE.e0, uCm: sim.cm.a, uCmN: sim.cm.n, smooth: false };
  const cm = Float32Array.from({ length: 48 }, (_, i) => [0.1, 0.4, 0.9, 0.95, 0.85, 0.2][i % 3 + 3 * ((i / 3 | 0) % 2)] * (0.4 + 0.6 * (i / 48)));   // a test colormap
  const draws: [string, any][] = [...Array(9).keys()].map((m) => ['material ' + m, { ...base, uMaterial: m }] as [string, any])
    .concat([1, 2, 3].map((v) => ['view ' + v, { ...base, uView: v }]), [['colormap', { ...base, uCm: cm, uCmN: 16 }], ['palette', { ...base, uCmN: 0 }]]);
  const post = { uRes: [w,h], uMir: 1, uBloom: 0, uN: 6, uRot: 0, uTw: 0, uExp: 1 };
  draws.push(['mirror', { ...base, post }],
    ['kaleidoscope', { ...base, post: { ...post, uMir: 4, uRot: .72, uTw: .6, uExp: 1.3 } }],
    ['bloom', { ...base, post: { ...post, uMir: 0, uBloom: .8 } }]);
  // WebGL side, all at once (the frame loop is not running in between)
  const gl1 = [], keep = { m: sim.bMean, s: sim.bStd, c: sim.cover }; let glRed, glPx;
  const disc = Uint8Array.from({ length: NGS * NGS }, (_, i) =>
    Math.hypot(i % NGS - NGS * .4, (i / NGS | 0) - NGS * .6) < NGS * .29 ? 255 : 0);
  st.setImage(Float32Array.from(disc, (_, i) => disc[i ^ (NGS * (NGS - 1))] / 255));
  wgx.on = false;
  try {
    imgUpload(disc);
    for (const [, pr, , prm_, field, n] of cases) { glSet(); for (let i = 0; i < n; i++) pass(pr, prm_, field === 'wave' ? wave : chem); gl1.push(field === 'wave' ? glRead(wave, NW) : glRead(chem, NGS)); }
    const kk = prm.kin; prm.kin = kin; glSet(); measure(); prm.kin = kk; glRed = [sim.bMean, sim.bStd, sim.cover];   // measure() reads the app's kinetics
    glPx = draws.map(([, dp]) => { glSet(); pass(K.draw, dp, chem, true); if (dp.post) lens.applyGL(dp.post); const b = new Uint8Array(w * h * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, b); return b; });
  } finally { imgUpload(imgS.mask); wgx.on = true; Object.assign(sim, { bMean: keep.m, bStd: keep.s, cover: keep.c }); }
  const out = {};
  for (let c = 0; c < cases.length; c++) {
    const [name, , id, prm_, field, n] = cases[c];
    gpuSet(); for (let i = 0; i < n; i++) st.pass(id, kin, prm_, field);
    out[name] = errs(gl1[c], field === 'wave' ? await st.readWave() : await st.readChem(), field === 'wave' ? [0, 1, 2] : [0, 1], field === 'wave' ? waveIn : chemIn);
  }
  gpuSet();
  const red: any = await new Promise((res) => { st.measure(kin, (m, m2, cv) => res([m, Math.sqrt(Math.max(0, m2 - m * m)), cv])); st.flush(); });
  out['red (mean, std, cover)'] = { webgl: glRed.map((x) => +x.toPrecision(7)), webgpu: red.map((x) => +x.toPrecision(7)) };
  for (let d = 0; d < draws.length; d++) {
    gpuSet(); const g = await gpuPixels(st, kin, draws[d][1], w, h), a = glPx[d];
    let mx = 0, sum = 0, big = 0;
    for (let i = 0; i < a.length; i++) { if ((i & 3) === 3) continue; const e = Math.abs(a[i] - g[i]); mx = Math.max(mx, e); sum += e; if (e > 3) big++; }
    out['draw ' + draws[d][0]] =
      { maxLevels: mx, meanLevels: +(sum / (0.75 * a.length)).toFixed(3), over3: +(big / (0.75 * a.length)).toExponential(2) };
  }
  vb.destroy();
  glSet(); reseed();   // leave the WebGL fields as a fresh start (as rdCompare does)
  return out;
}
// the WebGPU reaction step vs the float64 CPU reference from the model's seed (as rdCompare), and WebGL's for comparison
async function wgRdCompare(id = prm.kin, steps = 20) {
  if (!wgx.on) return 'WebGPU backend is off: open the page with ?gpu=webgpu';
  const M = RD[id], [p, q] = prm.man[id], ss = M.ss(p, q), { st, vb } = testGPU();
  let seed = 5; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const d = M.seed(NGS, p, q, rnd), ref = new RDRef(NGS, id); ref.setField(d);
  for (let i = 0; i < NGS * NGS; i++) { ref.u[i] = Math.fround(ref.u[i]); ref.v[i] = Math.fround(ref.v[i]); }
  st.setChem(d); const rp = rdParams(M, p, q, 0, 1, 1, 0, ss);
  for (let i = 0; i < steps; i++) { st.pass('rd', id, rp); ref.step(p, q); }
  const b = await st.readChem(); vb.destroy();
  let e = 0, sc = 0; for (let i = 0; i < NGS * NGS; i++) { e = Math.max(e, Math.abs(b[4 * i] - ref.u[i]), Math.abs(b[4 * i + 1] - ref.v[i])); sc = Math.max(sc, Math.abs(ref.u[i]), Math.abs(ref.v[i])); }
  wgx.on = false; let gl1; try { gl1 = (window as any).__viz.rdCompare(id, steps); } finally { wgx.on = true; }
  return { webgpu: { maxErr: e, rel: e / sc }, webgl: gl1 };
}
// GPU time of one stirred-mode frame (flow not included: the GPU fluid has its own benchmark) at chemistry sizes
// 512², 1024², 2048², with nrd reaction steps, drawn at the canvas size; WebGL2 at 512² for comparison
async function wgBench({ sizes = [512, 1024, 2048], nrds = [16, 64], frames = 40, breakdown = false } = {}) {
  if (!wgx.on) return 'WebGPU backend is off: open the page with ?gpu=webgpu';
  const kin = 'gs', M: any = RD.gs, K = KP(kin), [p, q] = prm.man.gs, ss = M.ss(p, q), w = canvas.width, h = canvas.height;
  const rp = rdParams(M, p, q, 0.004, 0.5, 0.8, 0.6, ss), dev = wgx.dev;
  const adv = { uDisp: 3, uPush: [40, 0.5], uHold: 0, uInv: 0 }, advw = { uDisp: 0.4, uPush: [0, 0], uHold: 0, uInv: 0 };
  const spl = { uS: new Array(32).fill(0), uCount: 0, uSS: ss };
  const wp = { uDt: 0.004, uC0: 64, uGam: 1, uM2: WAVE.m2, uAlpha: 0.3, uLam: WAVE.lam, uWs: 0.5, uSrc: [0.3, 0.6, WAVE.amp, WAVE.radius] };
  const wf = { uMu: 3, uDt: 1 / 60, uE0: WAVE.e0, uRip: 0, uSS: ss, uLo: M.lo, uHi: M.hi };
  const dp = { uRes: [w, h], uZoom: 1, uTrOn: 0, uFocus: 0, uHue: 0.1, uTint: [1, 0], uMaterial: 0, uAngle: 0, uDetail: [0, 0, 0], uRelief: 1, uFlash: 0, uView: 0, uWaveVis: 1, uE0: WAVE.e0, uCm: sim.cm.a, uCmN: sim.cm.n };
  const out = { canvas: w + '×' + h };
  sim.hold = true;   // pause the app's frames (and their GPU work) while timing
  try {
    for (const n of sizes) {
      const st = new StirGPU(dev, { ngs: n, nw: NW, nfl: wgx.gf.n, vel: wgx.gf.buf.vel });
      let seed = 3; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
      st.setChem(M.seed(n, p, q, rnd)); st.clearWave();
      const tex = dev.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT }), view = tex.createView();
      if (breakdown) {   // ms per single pass, each repeated 32 times in one submit
        const one = { adv: () => st.pass('adv', kin, adv), splat: () => st.pass('splat', kin, spl), wave: () => st.pass('wave', kin, wp, 'wave'),
          advWave: () => st.pass('adv', kin, advw, 'wave'), rdStep: () => st.pass('rd', kin, rp), wfill: () => st.pass('wfill', kin, wf),
          draw: () => st.draw(kin, dp, view, 'rgba8unorm') };
        const b = {};
        for (const [name, f] of Object.entries(one)) {
          for (let i = 0; i < 4; i++) f(); st.flush(); await dev.queue.onSubmittedWorkDone();
          const t0 = performance.now(); for (let i = 0; i < 32; i++) f(); st.flush(); await dev.queue.onSubmittedWorkDone();
          b[name] = +((performance.now() - t0) / 32).toFixed(3);
        }
        out[`webgpu ${n}² per pass (ms)`] = b;
      }
      for (const nrd of nrds) {
        const frame = () => { st.pass('adv', kin, adv); st.pass('splat', kin, spl); for (let i = 0; i < 4; i++) st.pass('wave', kin, wp, 'wave');
          st.pass('adv', kin, advw, 'wave'); for (let i = 0; i < nrd; i++) st.pass('rd', kin, rp); st.pass('wfill', kin, wf); st.draw(kin, dp, view, 'rgba8unorm'); };
        for (let i = 0; i < 5; i++) frame(); await dev.queue.onSubmittedWorkDone();
        let cpu = 0; const t0 = performance.now();
        for (let i = 0; i < frames; i++) { const c0 = performance.now(); frame(); cpu += performance.now() - c0; }
        await dev.queue.onSubmittedWorkDone();
        out[`webgpu ${n}² nrd ${nrd}`] = { msPerFrame: +((performance.now() - t0) / frames).toFixed(2), encodeMs: +(cpu / frames).toFixed(3) };
      }
      tex.destroy();
    }
    // WebGL2 at 512², same passes into the WebGL canvas
    wgx.on = false;
    const px = new Uint8Array(4), sync = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); };
    for (const nrd of nrds) {
      const frame = () => { pass(P.adv, adv); pass(K.splat, spl); for (let i = 0; i < 4; i++) pass(K.wave, wp, wave); pass(P.adv, advw, wave);
        for (let i = 0; i < nrd; i++) pass(K.rd, rp); pass(K.wfill, wf); pass(K.draw, dp, chem, true); };
      for (let i = 0; i < 5; i++) frame(); sync();
      const t0 = performance.now(); for (let i = 0; i < frames; i++) frame(); sync();
      out[`webgl2 512² nrd ${nrd}`] = { msPerFrame: +((performance.now() - t0) / frames).toFixed(2) };
    }
  } finally { wgx.on = true; sim.hold = false; }
  reseed();
  return out;
}
