// One frame of the simulation: step(dt) and the per-mode steps (stirred flowStep + reaction passes, mfgStep, claStep),
// kick pulse and shockwaves, mode switching.
import './state.ts';   // load order: the previous module first (see src/main.ts)
import { FFT } from './fluid.ts';
import { BRU, RD, ksn } from './rd.ts';
import { MFG, mfgDepths } from './mfg.ts';
import { CLA } from './chladni.ts';
import { MusicLab, crossing, drive } from './music.ts';
import { $, BAND_EDGES, NFL, NGS, NW, SHELLS, clamp, ema, lerp } from './config.ts';
import { audio, feat, offline } from './audio.ts';
import type { Target } from './kickmod.ts';
import { IDLE_AMPS, spatialMaps, WAVE, fluid, guard, hooks, prm, randomFor, sim, trial, velData } from './state.ts';
import { KP, P, canvas, chem, claField, clearWave, gl, renderReady, chemSide, imgS, imgSeed, measure, mfg, partAlloc, partDraw, parts, pass, plate, pourSand, rdParams, reseed, state, tracerStep, trailFade, velTex, wave, uploadVel, wgActive, wgSync } from './gpu.ts';
import { fmtT, start } from './ui.ts';
import { last } from './boot.ts';

export function addSplats(count, rmin, rmax, sign = 1) {
  for (let i = 0; i < count && sim.splats.length < 8; i++) {
    const [x, y] = imgPick();
    sim.splats.push([x, y, rmin + randomFor('splats') * (rmax - rmin), sign]);
  }
}
// a random point of the grid (uv); with an image on, one inside it, so seeds land where pattern can live
// (Gray–Scott's blank state is stable: a letter the flow has emptied only fills again from a seed)
export function imgPick() {
  const on = prm.img && imgS.has && imgS.mask && response('imgK',prm.imgK) > 0;
  for (let t = 0; t < (on ? 40 : 1); t++) {
    const x = randomFor('splats'), y = randomFor('splats');
    if (!on) return [x, y];
    const n = Math.round(Math.sqrt(imgS.mask.length)), m = imgS.mask[(n - 1 - Math.floor(y * n)) * n + Math.floor(x * n)] / 255;
    if ((prm.imgInv ? 1 - m : m) > 0.6) return [x, y];
  }
  return [randomFor('splats'), randomFor('splats')];
}

// Fill limiter (mild). Only acts when b covers more than COVER.ceil of the canvas: then k is
// nudged up slowly (at most +COVER.hi). Otherwise the nudge relaxes back to zero, so normally
// (F, k) is exactly what the music mapping says. Also reseeds a canvas that has died out.
export const COVER = { ceil: 0.55, gain: 0.004, hi: 0.003 };
export function guardStep(dt) {
  const audioDriven = prm.audioFK && (audio.playing || offline.on);
  guard.target = COVER.ceil;
  const over = sim.cover - COVER.ceil;
  if (audioDriven && over > 0) guard.dI = Math.min(COVER.hi, guard.dI + dt * COVER.gain * over);
  else guard.dI = ema(guard.dI, 0, dt, 3);
  const empty = sim.cover < 0.02;
  guard.state = empty ? 'reseeding' : guard.dI > 0.0002 ? 'limiting' : 'idle';
  guard.stir = 1;
  guard.acc += dt;
  if (empty && guard.acc > 0.25) { guard.acc = 0; addSplats(2, 5, 9, 1); }
}

// An active Studio route replaces only this destination's stock pulse.
export function response(id: Target, base: number, fallback = base) {
  if (trial) return fallback;
  let result = hooks.preview || (hooks.custom && (audio.playing || offline.on))
    ? hooks.modulate(id, base, fallback) : fallback;
  if (hooks.motion) {
    if (id==='rotate') result+=hooks.motion.rotate+hooks.motion.angle;
    if (id==='twist' || id==='hue' || id==='geoRoll' || id==='geoTravel') result+=hooks.motion[id];
  }
  if (hooks.monitor === id) hooks.reading = { base, result };
  return result;
}

// ---- kick pulse envelope: jumps to 1 on a kick, then decays with time constant sim.ptau ----
// natural length clamp(1.5 τ10, 0.08, 0.6) s follows how fast the kick dies; "auto" also caps it at a third of
// the kick spacing Δ (median of the last 8 intervals in 0.12–1.5 s), so it falls to e^{-3} ≈ 5% before the
// next kick and fast kicks stay separate pulses.
export function kickPulse(kick, dt) {
  sim.kclock += dt;
  if (kick) {
    const d = sim.kclock - sim.kLast; sim.kLast = sim.kclock;
    if (d >= 0.12 && d <= 1.5) { sim.kIoi.push(d); if (sim.kIoi.length > 8) sim.kIoi.shift(); }
  }
  if (sim.kclock - sim.kLast > 2) sim.kIoi.length = 0;   // the beat stopped
  const so = [...sim.kIoi].sort((a, b) => a - b), n = so.length;
  sim.ioi = n >= 2 ? (n % 2 ? so[n >> 1] : 0.5 * (so[n / 2 - 1] + so[n / 2])) : 0;
  const tNat = clamp(1.5 * feat.kickTau, 0.08, 0.6);
  sim.ptau = sim.ioi ? Math.min(tNat, sim.ioi / 3) : tNat;
  if (kick) sim.pulse = 1;
  sim.pulse = ema(sim.pulse, 0, dt, sim.ptau);
}

// ---- shockwave (both modes): new random source on each kick, emitting while the kick's bass rings.
// on: waves enabled in this mode; alphaMax: refraction (0 in aggregation mode, where nothing refracts them);
// wspeed: screens per second; K: the current kinetics' programs (the wave shader lives with them)
// Keep the field alive across muted hits so existing fronts finish propagating.
export function studioWaves() { return !trial && !!hooks.waveTrack; }
export function waveStep(dt, live, on, alphaMax, wspeed, K) {
  const ring = trial?.ring || 0;
  if (trial?.impact) { sim.src = [0.5, 0.5]; sim.srcPhase = 0; }
  else if (live && feat.kick && on && (trial || !hooks.custom || hooks.emitWave) && !trial?.merge && (!trial || prm.waves)) { sim.src = [randomFor('waves'), randomFor('waves')]; sim.srcPhase = 0; }
  sim.alpha = ema(sim.alpha, alphaMax * feat.kickD, dt, 0.3);
  sim.gam = clamp(0.25 / feat.kickTau, 0.5, 4);           // short clicks fade fast, long boomy kicks travel far
  // ...but a ring is down to ~20% amplitude (e^{-γΔ/2} = 1/5) when the next kick fires; with a fixed pulse
  // length the spacing it implies is Δ = 3·τ
  const spacing = sim.ioi;
  if (spacing > 0) sim.gam = Math.min(30, Math.max(sim.gam, 2 * Math.log(5) / spacing));
  if (on || sim.waveOn) {
    sim.waveOn = on;
    const amp = ring ? WAVE.amp * ring : on && live && (!trial || prm.waves) && !trial?.merge ? WAVE.amp * feat.kickE * response('wave', 0, sim.pulse) : 0;   // emission window = the kick pulse
    const c0 = wspeed * NW;                        // cells/s (wspeed = screens per second)
    const cmax = c0 * Math.min(1.6, 1 + sim.alpha * WAVE.lam);           // eddies can speed waves up by this much
    const nw = Math.min(64, Math.max(1, Math.ceil(dt * cmax / 0.5)));
    const dtw = Math.min(dt / nw, 0.5 / cmax);                            // never exceed c·dt = 0.5 cells (limit ≈ 0.707)
    const fs = feat.kickPitch / 8;                     // ripple frequency: the kick's pitch scaled down 8×
    for (let i = 0; i < nw; i++) { sim.srcPhase = (sim.srcPhase + 2 * Math.PI * fs * dtw) % (2 * Math.PI); pass(K.wave, {
      uDt: dtw, uC0: c0, uGam: sim.gam, uM2: WAVE.m2, uAlpha: sim.alpha, uSrc: [sim.src[0], sim.src[1], amp * Math.sin(sim.srcPhase), WAVE.radius],
      uLam: WAVE.lam, uWs: 1 / (1.5 * (fluid.wrms || 1) + 1e-3),
    }, wave); }
    if (!on) clearWave();
  }
}

// ---- MFG mode: band envelopes → well depths D_b; kick pulse → speed ----
export const MFG_IDLE = [0, 0, 0.85, 0, 0, 0];   // no audio: low-mid clusters, so the page isn't blank
export function mfgStep(dt, live, kick) {
  kickPulse(kick, dt);
  sim.t += dt;
  if (!renderReady() || !mfg) return;
  Object.assign(MFG.opt, { stretch: 1, angle: 0, lam2: prm.mcap ? response('mlam2',prm.mlam2) : 0, topK: prm.mcomp ? prm.mtopk : 6 });
  // Rank before saturation so boosted bands retain their relative order.
  const levels = gains.map((g, i) => g * (live ? feat.env : MFG_IDLE)[i]);
  mfgDepths(levels, response('meps',prm.meps), sim.mD, prm.mon, MFG.opt.topK);
  const speed = drv('mtau');
  const tau = response('aggregation', speed, speed * (prm.mpulse ? lerp(1, 1.5, sim.pulse) : 1));
  // kick shockwaves: the same wave field as the stirred mode (no flow carries it, nothing refracts it); the
  // ring pushes the crowd along ∇φ inside the conservative drift step (mass exact, see src/mfg.ts).
  // mwpush P is in screen/512 per real second at a full crest, as in the stirred mode: u = P·(2π/512)/τ in
  // sim units, and a full crest has |∇φ| ≈ √(e0/2)/c0 per wave cell
  const speedWave = response('wspeed',prm.mwspeed), push = response('wpush',prm.mwpush);
  const wavesOn = prm.mwaves || studioWaves();
  waveStep(dt, live, wavesOn, 0, speedWave, KP());
  const uFull = wavesOn && push && tau > 0 ? push * (2 * Math.PI / 512) / tau : 0;
  const waveSource = wgActive() ? true : wave.s[wave.cur].t;
  mfg.setPush(uFull ? waveSource : null, uFull / (Math.sqrt(WAVE.e0 / 2) / (speedWave * NW) * NW / mfg.N), 3 * uFull, uFull);
  mfg.advance(tau * dt, sim.mD, dt);
  const hue = 0.52 + 0.35 * feat.brightSlow + 0.08 * feat.loudSlow;
  mfg.draw(canvas, { zoom: response('zoom',prm.mzoom), hue, flash: surfaceFlash(), view: prm.mview, cm: sim.cm,
    wave: wavesOn && prm.mwshow ? waveSource : null, e0: WAVE.e0 });
}
// Drive (0..1, default 0; the MIDI pitch fader in src/midiui.ts): pushes stir gain, flow speed and the
// reaction rates (aggregation: its speed) from their slider values toward the slider maxima together,
// x → x + drive·(max − x). Max-everything is the corner the stress checks cover.
export const DRIVE_MAX = { stir: 3, stirHi: 3, flow: 3, flowHi: 3, rLo: 1800, rHi: 2400, mtau: 12 };
export const drv = (k) => lerp(prm[k], DRIVE_MAX[k], prm.drive);

// MIDI jog wheels (src/midiui.ts adds ticks to sim.swirl[0] = left jog, [1] = right jog). The platter drags
// the fluid under it: while it spins, the vorticity at a point 1/3 (left) or 2/3 (right) of the way across
// the screen relaxes (τ = 0.15 s) toward −wmax · swirl gain · r/r_pk through Gaussian vortices of width σ.
// r = platter speed (ticks/s, clockwise > 0); r_pk = the fastest recent spin of that jog (forgets over 30 s,
// at least 150 ticks/s), so a brisk spin is a full swirl whatever the jog's resolution (a 7-bit encoder
// sends ~10× fewer ticks per turn than a 14-bit platter). Once the platter stops the eddy coasts and
// decays with the flow's drag, so spinning can't pile up vorticity without bound.
export const SWIRL = { wmax: 12, sigma: 0.6, tau: 0.15, pk0: 150, forget: 30 };
export function jogSwirl(dt) {
  const W = canvas.width, H = canvas.height, nx = fluid.nx ?? fluid.n, ny = fluid.ny ?? fluid.n;
  for (let j = 0; j < 2; j++) {
    const r = sim.jogV[j] = ema(sim.jogV[j], sim.swirl[j] / Math.max(dt, 1e-3), dt, 0.08); sim.swirl[j] = 0;
    sim.jogPk[j] = Math.max(Math.abs(r), SWIRL.pk0, sim.jogPk[j] * Math.exp(-dt / SWIRL.forget));
    if (Math.abs(r) < 0.02 * sim.jogPk[j]) continue;
    const ux = ((j + 1) / 3 * W - 0.5 * W) / Math.min(W, H) / response('zoom',prm.zoom) + 0.5;   // same map as the draw shader
    const x0 = 2 * Math.PI * (ux - Math.floor(ux)), y0 = Math.PI;
    const mx = fluid.map?.[0] ?? 1, my = fluid.map?.[1] ?? 1;   // chart → flow domain (a cover is larger)
    const here = fluid.w[(Math.round(y0 * my * ny / (2 * Math.PI)) % ny) * nx + (Math.round(x0 * mx * nx / (2 * Math.PI)) % nx)] || 0;
    const target = -SWIRL.wmax * prm.swirl * clamp(r / sim.jogPk[j], -1, 1);
    fluid.addVortex(x0, y0, (target - here) * (1 - Math.exp(-dt / SWIRL.tau)), SWIRL.sigma);
  }
}
export function reseedAll() { reseed(); fluid.reset(); if (mfg && renderReady()) mfg.reseed(1e-3, () => randomFor('mfg')); if (renderReady() && parts.kind === 'sand') pourSand($('sandImage').checked); }
export const MODE_SUB = {
  mfg: 'The loudest sounds set the size of the clusters.',
  cla: 'Music shakes the plate. Sand collects where the plate barely moves.',
};
// Acid glass already has luminous edges. Skip the whole-frame onset boost.
export function surfaceFlash() { return prm.material === 8 ? 0 : feat.flash; }

export function surfaceParams(hue) {
  const phase = (prm.motion === 2 ? hue - 0.52 : prm.motion === 3 ? sim.t / 24 : 0) + response('hue', 0) / 360;
  const angle = prm.lighting === 1 ? sim.t * 0.32 : prm.lighting === 2 ? sim.t * 0.32 + feat.brightSlow * 1.6 : 0;
  return { uHue: prm.motion ? 0.52 : hue, uTint: [Math.cos(2*Math.PI*phase), Math.sin(2*Math.PI*phase)], uMaterial: prm.material,
    uAngle: angle, uDetail: [response('multiScale',prm.multiScale), response('curvature',prm.curvature), response('occlusion',prm.occlusion)], uRelief: response('relief', prm.relief, prm.relief * (prm.lighting === 2 ? 1 + 0.65*sim.pulse : 1)) };
}

export function refreshBandLabels() {
  const m = prm.mode, shells = m === 'mfg' ? MFG.shells : fluid.shells;
  $('gains').querySelectorAll('small').forEach((el, i) => {
    const range = BAND_EDGES[i] + '\u2013' + BAND_EDGES[i + 1] + ' Hz';
    el.textContent = m === 'cla' ? range : 'k=' + shells[i];
    el.parentElement.title = range + ' · k=' + shells[i];
  });
}

// A scale of 2 doubles the target wavelength. Integer shells keep the forcing on the FFT grid.
export function retuneBands({id, mode, max}, modulated = false) {
  const read = (key:string) => modulated ? response(key as Target,prm[key]) : prm[key];
  const scale = read(id + 'Scale');
  const shells = SHELLS.map((_, i) => clamp(Math.round(read(id + 'K' + i) / scale), 1, max));
  const old = mode === 'gs' ? fluid.shells : MFG.shells;
  if (shells.every((k,i) => k === old[i])) return;
  if (mode === 'gs') fluid.setShells(shells);
  else MFG.shells = shells;
  if (prm.mode === mode || (mode === 'gs' && prm.mode === 'cla')) refreshBandLabels();
}

// Resolve shared controls once per frame, before any gain ranking or plate sampling.
// Restore the slider-defined shells on the first frame after custom playback stops.
let gains:number[], bandsActive = false;
export function geometryBand(i:number) {
  return (audio.playing || offline.on) && !hooks.preview ? clamp((gains || prm.gain)[i]*feat.env[i],0,1) : 0;
}
function updateBands(active:boolean) {
  gains = active ? prm.gain.map((g,i) => response(('g'+i) as Target,g)) : prm.gain;
  if (active || bandsActive) for (const map of spatialMaps) retuneBands(map,active);
  bandsActive = active;
}

export function setMode(m) {
  if (!['gs', 'mfg', 'cla'].includes(m)) m = 'gs';
  prm.mode = m; document.body.classList.toggle('mfg', m === 'mfg'); document.body.classList.toggle('cla', m === 'cla');
  $('mode-sel').value = m;
  const palette = $(({mfg:'mcmap-sel', cla:'ccmap-sel'})[m] || 'cmap-sel').parentElement;
  palette.before($('lookControls'));
  palette.after($('surfaceControls'));
  $('sub').textContent = MODE_SUB[m] || RD[prm.kin].sub;
  const host = ({ mfg: $('mMeters'), cla: $('cMeters') }[m] || $('gsMeters'));
  host.appendChild($('bandControls'));
  // Move the original controls so Studio, MIDI and both modes see the same values.
  const flowRows = ['eddyScale','stir','flow'].map(id => $(id).closest('.row'));
  const pulse = $('flowPulse').closest('.sec');
  const gridRow = $('flowGrid').closest('.row');
  if (m === 'cla') {
    $('cFlowControls').append(gridRow, ...flowRows, pulse);
  } else {
    $('chemGrid').closest('.row').after(gridRow);
    $('flowTitle').after(...flowRows, pulse);
  }
  $(m === 'cla' ? 'cMeters' : 'gsMeters').after($('eddyMap'));
  (m === 'cla' ? $('cknock').closest('.row') : $('flow').closest('.row')).after($('flowGate'));
  $('gainLabel').textContent = m === 'cla' ? 'Strength per band (resonance and flow) · shared across modes'
    : m === 'mfg' ? 'Strength per band (clustering) · shared across modes' : 'Strength per band (stirring) · shared across modes';
  refreshBandLabels();
  if (m === 'mfg' && !mfg) $('sub').textContent = 'Aggregation–diffusion could not start on this GPU (details in the browser console).';
  wgSync();
}

// (p, q) of the current kinetics: from the music (Gray–Scott adds the fill limiter's nudge to k) or the sliders
export function chooseFK(live) {
  const M = RD[prm.kin];
  if (live && prm.audioFK) { const [p, q] = M.audio(feat.brightSlow, feat.loudMed); return [p, prm.kin === 'gs' ? q + guard.dI : q]; }
  return prm.man[prm.kin].slice();
}

// ---- fluid (stirred mode, and the Chladni mode's "stir the sand") ----
// band b forces shell b with amplitude g_b · gate_b · env_b^1.5 (g_b = per-band gain slider). With
// "only the strongest bands" on, gate_b → 1 for the top-N bands ranked by g_b · env_b^1.5 and → 0 for
// the rest (τ = 0.1 s; a band that is on gets a 15% ranking bonus so near-ties don't flicker).
// The kick boost to shells 0–1 is scaled by those shells' gains but never gated. Kicks scramble the phases
// of shells 0–1. Uploads the velocity to the GPU; returns the fluid time T advanced this frame.
export function bandDrive(dt, live) {
  const raw = new Array(6);
  for (let b = 0; b < 6; b++) raw[b] = gains[b] * (live ? Math.pow(feat.env[b], 1.5) : IDLE_AMPS[b]);
  const order = [0, 1, 2, 3, 4, 5].sort((i, j) => raw[j] * (sim.bGate[j] > 0.5 ? 1.15 : 1) - raw[i] * (sim.bGate[i] > 0.5 ? 1.15 : 1));
  for (let r = 0; r < 6; r++) { const b = order[r]; sim.bGate[b] = ema(sim.bGate[b], !prm.btop || r < prm.btopk ? 1 : 0, dt, 0.1); }
  return raw;
}
export function flowStep(dt, live, kick, raw = bandDrive(dt, live)) {
  if (kick) {
    if (sim.t - sim.lastScramble > 0.35) { fluid.kickBand(0); fluid.kickBand(1); sim.lastScramble = sim.t; }
    sim.kickEnv = Math.max(sim.kickEnv, 0.5 * Math.min(1.5, kick));   // max, not sum: fast kicks don't pile up
  }
  sim.kickEnv = ema(sim.kickEnv, 0, dt, 0.18);
  const amps = new Array(6);
  for (let b = 0; b < 6; b++) amps[b] = sim.bGate[b] * raw[b];
  amps[0] += gains[0] * sim.kickEnv; amps[1] += 0.6 * gains[1] * sim.kickEnv;
  if (trial?.tension) {
    MusicLab.redistribute(amps,trial.tension);
    trial.forcing.push([trial.time,...amps]);
  }
  // flow pulse: stir gain and flow speed go from their idle values toward their kick values on each kick
  const stirNow = response('stir', drv('stir'), prm.flowPulse ? lerp(drv('stir'), drv('stirHi'), sim.pulse) : drv('stir'));
  const flowNow = response('flow', drv('flow'), prm.flowPulse ? lerp(drv('flow'), drv('flowHi'), sim.pulse) : drv('flow'));
  sim.stirNow = stirNow; sim.flowNow = flowNow;
  const T = dt * flowNow;
  jogSwirl(dt);
  if (T > 0) fluid.advance(T, amps, stirNow * guard.stir);
  fluid.synthesize();
  if (wgActive() && (fluid.n !== NFL || fluid.nx !== NFL || fluid.ny !== NFL)) return T;
  for (let i = 0; i < NFL * NFL; i++) { velData[4 * i] = fluid.u[i]; velData[4 * i + 1] = fluid.v[i]; velData[4 * i + 2] = fluid.w[i]; }
  if (renderReady() && !wgActive()) uploadVel(velData);
  return T;
}

// ---- Chladni plate mode: the spectrum picks the ringing shells, kicks knock the plate (and may move the drive
// point), the sand bounces down to the nodal lines. Sand time is real time.
export const claP = new Float64Array(1024);
export function claStep(dt, live, kick) {
  kickPulse(kick, dt);
  sim.t += dt;
  // a kick redraws a figure that has stood a while (a shell change or an earlier jump restarts the clock)
  if (kick && prm.cjump && plate.held >= CLA.jumpAfter) { plate.x0 = [randomFor('sand'), randomFor('sand')]; plate.held = 0; }
  let spec = null;
  if (live && feat.db) { for (let i = 0; i < claP.length; i++) { const d = feat.db[i]; claP[i] = Number.isFinite(d) ? Math.pow(10, d / 10) : 0; } spec = claP; }
  const raw = bandDrive(dt, live);
  const resonanceGain = (f) => {
    let b = 0;
    while (b < 5 && f >= BAND_EDGES[b + 1]) b++;
    return gains[b] * (sim.bGate[b] < .001 ? 0 : sim.bGate[b]);
  };
  plate.update(spec, feat.hz || 21.5, dt, prm.cN, response('cgam',prm.cgam), response('cfs',prm.cfs), resonanceGain);
  const sandStir = response('cstir',prm.cstir);
  if (!sandStir) sim.kickEnv = 0; // Don't replay an old kick when stirring resumes.
  const T = sandStir > 0 ? flowStep(dt, live, kick, raw) : 0;
  if (!renderReady()) return;
  claField();
  if (parts.kind !== 'sand' || parts.n !== prm.cgr) partAlloc(prm.cgr, 'sand');
  // music level sets how hard the plate rings (how fast the sand moves); a kick knocks it: κ × (1 + knock·pulse)
  const lvl = live ? 0.4 + 0.6 * feat.loudMed : 0.6;
  if (live) sim.claRest = 0; else if (sim.claRest > 0) sim.claRest = Math.max(0, sim.claRest - dt);
  const rest = clamp(1 - (sim.claRest || 0), 0, 1);
  const k0 = CLA.k0 * CLA.sRef / plate.sBar() * response('ckap',prm.ckap) * lvl * rest;
  const kap = k0 * response('sand', 1, 1 + prm.cknock * sim.pulse), chi = k0 * response('cchi',prm.cchi);
  const nsub = clamp(Math.ceil(2 * kap * (plate.A2max + CLA.eps) * dt / 0.004 ** 2), 1, 32);
  sim.claSub = nsub; sim.claLvl = lvl;
  pass(P.sand, { uDt: dt, uKap: kap, uChi: chi, uEps: CLA.eps, uSeed: randomFor('sand') * 1e4, uStir: sandStir * T / Math.PI, uSub: nsub }, parts);
  sim.hue = 0.52 + 0.35 * feat.brightSlow + 0.08 * feat.loudSlow;
  const zoom = response('zoom',prm.czoom), surface = surfaceParams(sim.hue);
  trailFade(dt, response('ctrail',prm.ctrail));
  partDraw({ zoom, a: response('csb',prm.csb), line: false, pt: 1 });
  pass(P.clad, { uRes: [canvas.width, canvas.height], uZoom: zoom, ...surface,
    uFlatSand: !prm.material && !prm.lighting && surface.uRelief === 1 && !surface.uDetail.some(Boolean),
    uFlash: surfaceFlash(), uVib: prm.cvib ? 1 : 0, uCm: sim.cm.a, uCmN: sim.cm.n }, chem, true);
}

// Start analysis only on request. Ignore stale results after changing files.
export let analyzedSong=null, bassReturns=[];
export function forgetCrossings() { analyzedSong=null; bassReturns=[]; }   // the Turing switch turned off
export function fileCrossing() {
  if (analyzedSong && analyzedSong!==audio.buffer) { analyzedSong=null; bassReturns=[]; }
  if (!prm.turing || prm.kin!=='bru' || !prm.audioFK || !audio.buffer || offline.on) return null;
  const song=audio.buffer;
  if (song!==analyzedSong) {
    analyzedSong=song; bassReturns=[];
    $('turingNote').textContent='Finding bass returns…';
    MusicLab.analyzeBuffer(song).then(data=>{
      if (analyzedSong!==song) return;
      bassReturns=data.events.filter((e: any)=>e.kind==='impact');
      $('turingNote').textContent=bassReturns.length ? 'Bass returns: '+bassReturns.map((e: any)=>fmtT(e.t)).join(' · ') : 'No strong bass returns found.';
    }).catch(err=>{
      console.warn(err);
      if (analyzedSong===song) $('turingNote').textContent='Analysis unavailable. Using normal mapping.';
    });
  }
  return audio.playing ? MusicLab.crossing(bassReturns,audio.time,BRU.Bc) : null;
}

export function step(dt) {
  if (sim.hold) return;   // __viz.rdCompare owns the chemistry texture
  if (!trial) hooks.step?.(dt);   // Studio automation lanes (src/studio.ts)
  const live = audio.playing || offline.on || !!trial?.rendering;
  feat.update(dt, live);
  if (trial) trial.tick(trial.time);
  else hooks.mod?.apply(dt, live);   // modulated sliders (src/modulation.ts), until the end of lens.apply
  // a kick from the music, or one triggered by hand (MIDI pad, src/midiui.ts; strength sim.padKick)
  updateBands(!!(!trial && ((live && hooks.custom && !hooks.preview) || hooks.mod?.bands)));
  const isolated = !trial && (hooks.preview || (live && hooks.custom && hooks.only));
  const kick = isolated ? 0 : live && feat.kick ? feat.kick : sim.padKick;
  sim.padKick = 0;
  if (isolated) { sim.pulse = 0; sim.kickEnv = 0; }
  if (prm.mode === 'mfg') return mfgStep(dt, live, kick);
  if (prm.mode === 'cla') return claStep(dt, live, kick);

  // ---- choose (p, q) = (F, k) for Gray–Scott ----
  const M = RD[prm.kin], K = KP();
  let [F, k] = sim.base = chooseFK(live);   // base: before modulation (the sliders show it)
  if (!trial && hooks.mod) { const [a, b] = M.range; F = clamp(F + hooks.mod.offset('fF'), a[0], a[1]); k = clamp(k + hooks.mod.offset('fk'), b[0], b[1]); }
  F = response((prm.kin+'P') as Target,F);
  k = response((prm.kin+'Q') as Target,k);
  const sustain = live && prm.audioFK && prm.kin==='gs' && (prm.persist || trial?.persist);
  if (sustain) {
    // Intervene before the last filaments die. Relax toward the normal map as coverage returns.
    // Estimate imminent loss from the last two coverage samples, including at low display rates.
    const projected=sim.cover+.45*Math.min(0,sim.coverSlope || 0);
    const target=clamp((.22-projected)/.16,0,1);
    sim.support=ema(sim.support || 0,target,dt,target>(sim.support || 0) ? .12 : .45);
    k=lerp(k,Math.min(k,ksn(F)-.0025),sim.support);
  } else sim.support=0;
  const crossing=trial ? trial.crossing : fileCrossing();
  if (crossing) k=lerp(k,crossing.B,crossing.weight);
  sim.F = F; sim.k = k;

  // ---- events ----
  sim.t += dt;
  sim.tokens = Math.min(4, sim.tokens + 4 * dt);           // at most ~4 onset seeds per second
  const onset = trial?.split ? trial.lowHit : feat.onset;
  if (live && prm.splats && onset && sim.tokens >= 1) { const c = Math.min(Math.floor(sim.tokens), 1 + Math.round(onset)); addSplats(c, 4, 9); sim.tokens -= c; if (trial) trial.events.push({kind:"splats",count:c,applied:trial.time}); }
  sim.quiet = onset || trial?.quietBreak ? 0 : sim.quiet + dt;
  if (sim.quiet > 2.0) { if (trial) trial.events.push({kind:'fallback',applied:trial.time}); addSplats(1, 5, 9); sim.quiet = 0; }

  // ---- fluid ----
  kickPulse(kick, dt);
  const T = flowStep(dt, live, kick);
  if (prm.guard && prm.kin === 'gs') guardStep(dt); else { guard.stir = 1; guard.dI = 0; guard.state = 'off'; }
  if (!renderReady()) return;

  // ---- chemistry: advect once per frame, then react–diffuse ----
  const scale = chemSide() / NGS;
  const disp = T * chemSide() / (2 * Math.PI);    // grid cells per unit fluid velocity this frame
  // wave push uses last frame's wave (the waves step after this); Lm in the shader caps it at 3 full crests
  const wavesOn = prm.waves || studioWaves() || !!trial?.propagate;
  const speedWave = response('wspeed',prm.wspeed), push = response('wpush',prm.wpush);
  const pushK = wavesOn && push ? push * dt * speedWave * NW / Math.sqrt(WAVE.e0 / 2) : 0;
  const hold = prm.img && imgS.has ? response('imgH',prm.imgH) : 0;
  if (disp > 0 || pushK) pass(P.adv, { uDisp: disp, uPush: [pushK * scale, 3 * push * dt * scale], uHold: hold, uInv: prm.imgInv ? 1 : 0 });
  if (sim.splats.length) {
    const flat = new Float32Array(32); sim.splats.forEach((s, i) => { flat.set(s, 4 * i); flat[4 * i + 2] *= scale; });
    const ss = M.ss(F, k);
    pass(K.splat, { uS: flat, uCount: sim.splats.length, uSS: [ss[0], ss[1]] });
    sim.splats = [];
  }
  // the image re-ignites its empty sites at prm.imgR per second
  const refill = response('imgR',prm.imgR);
  if (prm.img && imgS.has && refill > 0) imgSeed(1 - Math.exp(-refill * dt), false);
  waveStep(dt, live, wavesOn, response('alphaMax',prm.alphaMax), speedWave, K);
  if (disp > 0 && wavesOn) pass(P.adv, { uDisp: T * NW / (2 * Math.PI), uPush: [0, 0], uHold: 0 }, wave);   // carried by the flow

  // ---- reaction clock: idle rate, pulsed toward the kick rate on each kick (decay follows the kick) ----
  // full-size steps unless shockwaves need per-pixel speed-ups (then run at the kick rate and scale steps down)
  const normalRate = response('reaction', drv('rLo'), prm.pulse ? lerp(drv('rLo'), drv('rHi'), sim.pulse) : drv('rLo'));
  const rNow = crossing ? lerp(normalRate,crossing.rate,crossing.weight) : normalRate;
  const wBeta = wavesOn ? response('beta',prm.beta) : 0;
  const rRun = rNow + Math.max(0, wBeta);
  sim.sg = rRun > 0 ? rNow / rRun : 1;   // kick reaction may be below idle, even 0 (kicks freeze the reaction)
  // wave → reaction (prm.beta, steps/s at a full-strength crest) enters the shader as a fraction of rRun:
  // local rate = max(0, rNow + beta·amplitude). beta > 0 speeds it up, never clipped (rRun includes the boost);
  // beta < 0 slows it, and a crest with beta ≤ −rNow freezes the reaction there.
  const wFrac = rRun > 0 ? wBeta / rRun : 0;
  sim.rdAcc += rRun * M.spd * dt;            // M.spd: steps per "reaction step" of the sliders (Gray–Scott 1)
  const nrd = Math.min(64, Math.floor(sim.rdAcc)); sim.rdAcc -= nrd; if (sim.rdAcc > 4) sim.rdAcc = 0;
  const ws = 1 / (1.5 * (fluid.wrms || 1) + 1e-3), ssv = M.ss(F, k);
  const imgK = prm.img && imgS.has ? response('imgK',prm.imgK) : 0;
  const swing = response((prm.kin+'Swing') as Target,prm.kapM[prm.kin]) * (1-(crossing?.weight || 0));
  if (nrd) { const rp = rdParams(M, F, k, swing, ws, sim.sg, wFrac, ssv, imgK); for (let i = 0; i < nrd; i++) pass(K.rd, rp); }
  // wave → fill (prm.wfill, 1/s at a full-strength crest; < 0 erases, > 0 fills)
  // ripple mode: φ_ref = crest amplitude of a full-strength (e = e0) wave at the source frequency Ω = 2π f_K/8,
  // since a travelling wave has e ≈ 2Ω²φ² at its crests
  const phiRef = Math.sqrt(WAVE.e0 / 2) / (2 * Math.PI * Math.max(20, feat.kickPitch) / 8);
  const fill = response('wfill',prm.wfill);
  const rip = !trial && hooks.ripples != null ? hooks.ripples : prm.wrip;   // a Studio kick type can switch it
  if (wavesOn && fill) pass(K.wfill, { uMu: fill, uDt: dt, uE0: WAVE.e0, uRip: rip ? 1 / phiRef : 0,
    uSS: [ssv[0], ssv[1]], uLo: [M.lo[0], M.lo[1]], uHi: [M.hi[0], M.hi[1]] });

  if (++sim.frame % 8 === 0) {
    const previous=sim.cover, tm=sim.t, tr=trial ? trial.time : 0, support=sim.support;
    measure(() => {   // at once on WebGL2; a frame or two later on WebGPU (the numbers of the frame it was asked in)
      const elapsed=tm-sim.coverTime;
      sim.coverSlope=elapsed>0 && elapsed<1 ? (sim.cover-previous)/elapsed : 0;
      sim.coverTime=tm;
      if (trial) trial.health.push({time:tr,cover:sim.cover,std:sim.bStd,F,k,support,rate:rNow});
    });
  }

  const hue = sim.hue = 0.52 + 0.35 * feat.brightSlow + 0.08 * feat.loudSlow;
  const trk = prm.trk || prm.view === 3;
  const zoom = response('zoom',prm.zoom);
  if (trk) tracerStep(dt, T, {zoom, wavePush:pushK, push, trailTime:response('trTau',prm.trTau), brightness:response('trA',prm.trA)});
  pass(K.draw, { uRes: [canvas.width, canvas.height], uZoom: zoom, uTrOn: trk ? 1 : 0, uFocus: trial?.focus || 0,
    ...surfaceParams(hue), uFlash: prm.view < 2 ? surfaceFlash() : feat.flash, uView: prm.view,
    uWaveVis: (prm.waves || studioWaves()) && prm.showWaves ? 1 : 0, uE0: WAVE.e0, uCm: sim.cm.a, uCmN: sim.cm.n }, chem, true);
}
