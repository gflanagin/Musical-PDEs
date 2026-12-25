import './lab.ts';   // load order: the previous module first (see src/main.ts)
// ---------------------------------------------------------------------------
// Studio: a timeline editor under the picture for the loaded song.
// - Kick track: the song's kicks, found by the same detector as live playback (src/kick.ts) run over the decoded
//   buffer in a worker after the song loads. Kicks can be added, moved (time and strength) and deleted. While
//   the kick lane is switched on and the track is ready, it replaces the live detector (hooks.kicks, src/audio.ts).
// - Automation lanes: breakpoint curves over song time for any preset slider. A lane writes its slider's value
//   before each step (hooks.step, src/sim.ts), the way MIDI does (set the value, fire 'input'). If anything
//   else moves the slider (hand, MIDI, a preset), the lane pauses until "Back to lanes", as in a DAW.
// - A lane's Options smooth or flip it, or draw it from a feature of the song (band levels, loudness, brightness, onsets),
//   computed over the whole file by the same worker and scaled to the song's own 5th–95th percentiles, or from
//   another lane. An audio curve is kept as samples between two points (waves, below), so it can be split, moved and
//   stretched without changing shape. A saved lane may still follow a feature live (src); its points
//   then hold an offset added on top.
// - Recording (Arm): slider moves during playback are written into lanes, touch style: only while the slider
//   moves (or the pointer holds it), then the lane takes over again.
// - Beat grid: tempo and bar start estimated from the kick track (or typed / tapped); optional snapping.
// Lanes, edited kicks and the grid are stored per song (name + duration) in localStorage, and export/import as JSON.
// An exported file (v7 on; v8 adds the audio curves) also carries the panel's settings (every control, the kinetics' (F, k) and ω swing), so
// a render can be reproduced from the file and the song alone; importing it applies them.
// ---------------------------------------------------------------------------
import { $, BAND_EDGES, clamp } from './config.ts';
import { FFT } from './fluid.ts';
import { KickDetector, KICK, kickBiquad } from './kick.ts';
import { audio, feat, offline } from './audio.ts';
import { P0, freshKap, freshMan, hooks, prm, renderState } from './state.ts';
import { studioLayout } from './studioLayout.ts';
import { fillRange, fmtT, ui, waveform } from './ui.ts';
import { rec } from './rec.ts';
import { geoBandRoutes } from './modsource.ts';
import { midi } from './midiui.ts';
import { daw } from './daw.ts';
import { saveBlob } from './desktop.ts';

// The detector reports a kick ~28 ms after its onset (median over 15 songs, src/kick.ts). The track shows
// onsets (where the kick is in the waveform) and fires each one LAT later, as live detection would.
import { FR, curveAt, extent, join, keepWave, makeWave, mapPoint, part, segAt, simplify, slide, split, straighten, stretch, unsplit, waveAt, waves } from './curve.ts';
import { targets } from './kicktargets.ts';
import { switchOf } from './modsource.ts';
import { kickSections } from './kicksections.ts';
import { motionTrack, previewMotion } from './kickmotion.ts';
import { kickBank } from './kickbank.ts';
import { LAT, kickAtTime, resolveKick, slots, slotOf, loadRoutes, loadBank, modulate, valueAt } from './kickmod.ts';
import { kickEditor } from './kickeditor.ts';
import { columns, kickLevel, modCurve, songLevels } from './modcurve.ts';
const LS = 'stp.studio.v1', SNAP_LS = 'stp.studioSnap.v1';
const COLORS = ['#7fe0ff', '#ff8f6b', '#b59cff', '#8fe39a', '#ffd678', '#ff7fb8'];
const ROW = { ruler: 54, kicks: 54, lane: 66 };
// Sliders that several modes have under one name are one lane parameter: it writes the same value to each
// (a slider with a shorter range stops at its own end). Lane id → the other modes' sliders.
const SHARED: Record<string, Record<string, string>> = {
  zoom: { mfg: 'mzoom', cla: 'czoom' }, btopk: { mfg: 'mtopk' }, wpush: { mfg: 'mwpush' }, wspeed: { mfg: 'mwspeed' },
  ...Object.fromEntries([0, 1, 2, 3, 4, 5].map((i) => ['eddyK' + i, { mfg: 'clusterK' + i }])),
};
const OWNER = new Map(Object.entries(SHARED).flatMap(([id, m]) => Object.values(m).map((x) => [x, id] as [string, string])));
const owner = (id: string) => OWNER.get(id) || id;
const PARAM = new Map();
function param(id) {   // a lane parameter: its sliders, their joint range, and the current mode's value
  if (PARAM.has(id)) return PARAM.get(id);
  const e = id && $(id); if (!e) return null;
  const els = [e, ...Object.values(SHARED[id] || {}).map((x) => $(x))];
  const p = { els, step: e.step, get value() { return $(SHARED[id]?.[prm.mode] || id).value; },
    get min() { return Math.min(...els.map((x) => +x.min)); }, get max() { return Math.max(...els.map((x) => +x.max)); } };
  PARAM.set(id, p); return p;
}
const LANE_H: [number, number] = [44, 400];   // limits of a lane's height
const strength = (rk) => Math.min(3, 1 + (rk - KICK.rise) / 6);   // the kick strength the simulation uses (audio.ts)
const FEATS = [
  ['loud', 'Loudness'], ['b0', 'Sub (30–100 Hz)'], ['b1', 'Bass (100–250 Hz)'], ['b2', 'Low-mid (250–600 Hz)'],
  ['b3', 'Mid (0.6–1.5 kHz)'], ['b4', 'Presence (1.5–4 kHz)'], ['b5', 'Air (4–12 kHz)'], ['bright', 'Brightness'],
  ['flux', 'Onsets'], ['kick', 'Kicks (this track)'],
];
// The worker gets the song as mono chunks: the kick detector, a peak envelope for the waveform, and per 20 ms
// frame (2048-point Blackman FFT ending at the frame, as offline.spectrum in audio.ts) the band levels, loudness,
// brightness and spectral flux that feat.update computes live (before its running-score normalisation).
const SCAN_WORKER = `const KICK = ${JSON.stringify(KICK)};
const kickBiquad = ${kickBiquad.toString()};
const KickDetector = ${KickDetector.toString()};
const FFT = ${FFT.toString()};
onmessage = (${createScanner.toString()})(FFT, KickDetector, ${JSON.stringify(BAND_EDGES)}, ${FR}, (msg, transfer) => postMessage(msg, transfer));`;

function createScanner(FFT, KickDetector, EDGES, rate, send) {
  const N = 2048, NB = EDGES.length - 1;
  let mode, det, pk, bin, n, sr, hop, fft, re, im, win, tail, prevLm, F, nf, fi, band;
  // Two real frames go through one complex FFT (a in re, b in im), then split by the conjugate symmetry.
  function frames(buf, base, pa, pb) {
    for (let i = 0; i < N; i++) {
      const ja = pa - N + i - base, jb = pb < 0 ? -1 : pb - N + i - base;
      re[i] = ja >= 0 ? buf[ja] * win[i] : 0; im[i] = jb >= 0 ? buf[jb] * win[i] : 0;
    }
    fft.transform(re, im, -1);
    feats(1); if (pb >= 0) feats(-1);
  }
  function feats(which) {   // which = 1: the frame in re, -1: the frame in im
    const hz = sr / N, E = new Float64Array(NB), cnt = new Float64Array(NB);
    let tot = 0, num = 0, den = 0, flux = 0;
    for (let i = 1; i < N / 2; i++) {
      const xr = re[i], xi = im[i], yr = re[N - i], yi = im[N - i];
      const ar = which > 0 ? xr + yr : xi + yi, ai = which > 0 ? xi - yi : yr - xr;
      const m = Math.sqrt(ar * ar + ai * ai) / (2 * N), q = m * m, f = i * hz;
      tot += q; num += f * m; den += m;
      const b = band[i]; if (b >= 0) { E[b] += q; cnt[b]++; }
      const lm = Math.log1p(1000 * m), d = lm - prevLm[i]; prevLm[i] = lm;
      if (d > 0 && f < 10000) flux += d;
    }
    for (let b = 0; b < NB; b++) { const fc = Math.sqrt(EDGES[b] * EDGES[b + 1]); F['b' + b][fi] = 10 * Math.log10(E[b] / Math.max(1, cnt[b]) + 1e-12) + 10 * Math.log10(fc / 1000); }
    F.loud[fi] = 10 * Math.log10(tot / (N / 2) + 1e-12);
    const cen = den > 0 ? num / den : 300;
    F.bright[fi] = Math.min(1, Math.max(0, Math.log2(cen / 200) / Math.log2(40)));
    F.flux[fi] = flux; fi++;
  }
  return (e) => {
    const d = e.data;
    if (d.sr) {
      mode = d.mode; sr = d.sr; n = d.n;
      if (mode === 'kicks') { det = new KickDetector(sr); bin = d.bin; pk = new Float32Array(Math.ceil(n / bin)); return; }
      hop = Math.round(sr / rate); nf = Math.floor(n / hop) + 1; fi = 0;
      fft = new FFT(N); re = new Float64Array(N); im = new Float64Array(N); prevLm = new Float64Array(N / 2);
      band = new Int8Array(N / 2).fill(-1);
      for (let i = 1; i < N / 2; i++) for (let b = 0; b < NB; b++) if (i * sr / N >= EDGES[b] && i * sr / N < EDGES[b + 1]) { band[i] = b; break; }
      win = Float64Array.from({ length: N }, (_, i) => 0.42 - 0.5 * Math.cos(2 * Math.PI * i / N) + 0.08 * Math.cos(4 * Math.PI * i / N));
      F = {}; for (let b = 0; b < NB; b++) F['b' + b] = new Float32Array(nf);
      F.loud = new Float32Array(nf); F.bright = new Float32Array(nf); F.flux = new Float32Array(nf);
      tail = new Float32Array(0); return;
    }
    if (d.end) {
      if (mode === 'kicks') send({ kicks: det.out, peaks: pk }, [pk.buffer]);
      else { if (fi < nf) frames(tail, n - tail.length, fi * hop, -1); send({ feats: F }, Object.values(F).map((a:Float32Array) => a.buffer)); }
      return;
    }
    const m = d.m;
    if (mode === 'kicks') {
      det.push(m);
      for (let i = 0; i < m.length; i++) { const j = ((d.pos + i) / bin) | 0, a = Math.abs(m[i]); if (a > pk[j]) pk[j] = a; }
      send({ done: (d.pos + m.length) / n }); return;
    }
    const buf = new Float32Array(tail.length + m.length); buf.set(tail); buf.set(m, tail.length);
    const base = d.pos - tail.length, end = d.pos + m.length;
    while (fi + 1 < nf && (fi + 1) * hop <= end) frames(buf, base, fi * hop, (fi + 1) * hop);
    tail = buf.slice(Math.max(0, buf.length - N - hop));   // a frame left over from this chunk still has its whole window
    send({ done: end / n });
  };
}

// ---- pure helpers (also used by the tests through __viz.studio) ----
// zero-phase smoothing (exponential forward then backward: the whole song is known, so no lag)
function smoothArr(a, tau) {
  if (!(tau > 0)) return a;
  const k = 1 - Math.exp(-1 / (FR * tau)), o = Float32Array.from(a);
  for (let i = 1; i < o.length; i++) o[i] = o[i - 1] + k * (o[i] - o[i - 1]);
  for (let i = o.length - 2; i >= 0; i--) o[i] = o[i + 1] + k * (o[i] - o[i + 1]);
  return o;
}
// the song's own 5th–95th percentiles → 0–1
function pnorm(a) {
  const s = Float32Array.from(a).sort(), lo = s[Math.floor(0.05 * (s.length - 1))], hi = s[Math.floor(0.95 * (s.length - 1))];
  const r = Math.max(1e-6, hi - lo);
  return a.map((x) => clamp((x - lo) / r, 0, 1));
}
// Tempo and bar start from the kick track: autocorrelation of the kick train (with a broad prior around
// 128 BPM against octave errors), phase from the weighted circular mean, then a least-squares fit of the
// kicks near a beat. The bar starts on the beat (of 4) that carries the most kick weight.
function estimateGrid(ks, D) {
  if (!ks || ks.length < 8 || !(D > 0)) return null;
  const R = 100, n = Math.ceil(D * R) + 2, x = new Float32Array(n);
  for (const [t, rk] of ks) x[clamp(Math.round(t * R), 0, n - 1)] += strength(rk);
  const sc = new Float64Array(122); let bl = 0;
  for (let lag = 25; lag <= 120; lag++) {   // 240 … 50 BPM
    let s = 0;
    for (let i = 0; i + lag + 1 < n; i++) if (x[i]) s += x[i] * (x[i + lag] + 0.5 * (x[i + lag - 1] + x[i + lag + 1]));
    const bpm = 60 * R / lag;
    sc[lag] = s * Math.exp(-0.5 * (Math.log2(bpm / 128) / 0.6) ** 2);
    if (sc[lag] > sc[bl]) bl = lag;
  }
  if (!bl) return null;
  let lag = bl;
  if (bl > 25 && bl < 120) { const a = sc[bl - 1], b = sc[bl], c = sc[bl + 1], d = a - 2 * b + c; if (d < 0) lag = bl + 0.5 * (a - c) / d; }
  // fine search: the period (within ±1.5% of the coarse one) at which the kicks line up best (phase coherence)
  const coh = (P) => { let sx = 0, sy = 0; for (const [t, rk] of ks) { const w = strength(rk), a = 2 * Math.PI * t / P; sx += w * Math.cos(a); sy += w * Math.sin(a); } return [Math.hypot(sx, sy), Math.atan2(sy, sx)]; };
  let P = lag / R, best = -1;
  for (let i = -150; i <= 150; i++) { const q = lag / R * (1 + i * 1e-4), c = coh(q)[0]; if (c > best) { best = c; P = q; } }
  let ph = coh(P)[1] / (2 * Math.PI) * P;
  for (let it = 0; it < 3; it++) {
    let S = 0, Sn = 0, St = 0, Snn = 0, Snt = 0;
    for (const [t, rk] of ks) {
      const k = Math.round((t - ph) / P); if (Math.abs(t - ph - k * P) > 0.12 * P) continue;
      const w = strength(rk); S += w; Sn += w * k; St += w * t; Snn += w * k * k; Snt += w * k * t;
    }
    const det = S * Snn - Sn * Sn;
    if (S < 4 || Math.abs(det) < 1e-9) break;
    P = (S * Snt - Sn * St) / det; ph = (St - P * Sn) / S;
  }
  const acc = [0, 0, 0, 0];
  for (const [t, rk] of ks) { const k = Math.round((t - ph) / P); if (Math.abs(t - ph - k * P) < 0.12 * P) acc[((k % 4) + 4) % 4] += strength(rk); }
  const o = acc.indexOf(Math.max(...acc));
  return normG({ bpm: +(60 / P).toFixed(2), t0: ph + o * P });
}
function normG(G) { const B = 4 * 60 / G.bpm; return { bpm: G.bpm, t0: ((G.t0 % B) + B) % B }; }

// ---- panel settings snapshot (studio files v7, src/render.ts) ----
// Every input and select of the panel by id, except: the grid choices (kept outside presets; a render sets its
// own), the look and shape recipes (they only set other controls, which are stored themselves), the (F, k) and
// swing sliders (stored per kinetics as prm.man / prm.kapM), files, and the MIDI, preset and readout sections
// (but drive and jog swirl, which are settings).
const SNAP_SKIP = new Set(['chemGrid', 'flowGrid', 'smoothView', 'surfaceLook', 'fkMap', 'fF', 'fk', 'kap', 'seek']);
function settingEls(): any[] {
  return [...document.querySelectorAll('#panel input[id], #panel select[id], #playHeader select[id]')].filter((e: any) =>
    !SNAP_SKIP.has(e.id) && e.type !== 'file' && e.type !== 'button' &&
    (!e.closest('[data-sec="midi"], [data-sec="presets"], [data-sec="readout"]') || e.id === 'drive' || e.id === 'swirl'));
}
export function captureSettings() {
  const controls = {};
  for (const e of settingEls()) controls[e.id] = e.type === 'checkbox' || e.type === 'radio' ? e.checked : e.value;
  return { controls, man: JSON.parse(JSON.stringify(prm.man)), kapM: { ...prm.kapM }, audioFK: prm.audioFK, mod: hooks.mod?.save() ?? {} };
}
// The page's own starting values, from the markup: a scene (src/scenes.ts) says only what it changes from these.
export function defaultSettings() {
  const controls = {};
  for (const e of settingEls()) controls[e.id] = e.type === 'checkbox' || e.type === 'radio' ? e.defaultChecked
    : e.tagName === 'SELECT' ? ([...e.options].find((o: any) => o.defaultSelected) || e.options[0]).value : e.defaultValue;
  return { controls, man: freshMan(), kapM: freshKap(), audioFK: P0.audioFK };
}
// Applies a snapshot the way a hand would (set the value, fire the control's events): mode and kinetics first,
// then selects, switches and sliders, twice, since a select can re-range or reset other controls. Returns the
// ids that still differ (e.g. a control this page doesn't have).
export function applySettings(s) {
  if (!s?.controls) return [];
  const c = { ...s.controls };
  // older files could have a negative displacement on the Möbius strip and the Klein bottle
  if (['4', '5'].includes(String(c.geoShape)) && +c.geoDisplace < 0) c.geoDisplace = String(-c.geoDisplace);
  if ('geoCamera' in c) { c.geoLookX ??= '0'; c.geoLookY ??= '0'; c.geoAim ??= '0'; }   // older files look straight ahead
  const fire = (e, ...evs) => { for (const ev of evs) e.dispatchEvent(new Event(ev, { bubbles: true })); };
  for (const id in s.man || {}) if (prm.man[id] && Array.isArray(s.man[id])) prm.man[id] = s.man[id].slice();
  for (const id in s.kapM || {}) if (id in prm.kapM && Number.isFinite(s.kapM[id])) prm.kapM[id] = s.kapM[id];
  for (const id of ['mode-sel', 'kin-sel']) { const e = $(id); if (e && id in c) { e.value = c[id]; fire(e, 'change'); } }   // always: setKin reloads (F, k)
  const set = (e) => {
    if (!(e.id in c) || e.id === 'mode-sel' || e.id === 'kin-sel') return;
    if (e.type === 'checkbox' || e.type === 'radio') { if (e.checked !== !!c[e.id]) { e.checked = !!c[e.id]; fire(e, 'change'); } }
    else if (String(e.value) !== String(c[e.id])) { e.value = c[e.id]; fire(e, ...(e.tagName === 'SELECT' ? ['change'] : ['input', 'change'])); }
  };
  const order = (e) => e.tagName === 'SELECT' ? 0 : e.type === 'checkbox' || e.type === 'radio' ? 1 : 2;
  for (let pass = 0; pass < 2; pass++) for (const e of settingEls().sort((a, b) => order(a) - order(b))) set(e);
  if (typeof s.audioFK === 'boolean') ui.setFK(s.audioFK);
  const old = geoBandRoutes(c, (id) => +$(id)?.max - +$(id)?.min), mod = { ...s.mod };   // slider modulation; none in older files
  for (const id in old) mod[id] = [...(mod[id] || []), ...old[id]];
  hooks.mod?.load(mod);
  const now = captureSettings().controls, retired = /^(pfix|ptau|geoAudio|geo(Band|Amount)\d)$/;   // settings older files carry
  return Object.keys(c).filter((id) => !retired.test(id) && String(now[id]) !== String(c[id]));
}

export const studio: any = (() => {
  let song = null, key = '';                // the buffer the data below belongs to
  let data = { bank: loadBank(), lanes: [], kicks: null, useKicks: true, grid: null };   // kicks: [[onset, rk, slot?]] once edited, else null; grid: {bpm, t0} if set by hand
  let found = null, scan = null;            // found: the analysed kicks [[onset, rk]]; scan: progress of the pass
  let peaks = null, binHz = 200;            // waveform: max |x| per 5 ms bin
  let feats = null, fscan = null;           // raw music features per 20 ms frame (second worker), keyed as in FEATS; fscan: its progress
  let view = { t0: 0, t1: 1 }, open = false, follow = true;
  let prevT = null;                         // song time of the last kick-track call
  let fillRegion = null, lastRegion = null, lastType = -1;
  let kver = 0;                             // bumped when the kick track changes (kick feature, tempo estimate)
  let est = null, estVer = -1;              // tempo grid estimated from the kicks
  let snap = +(localStorage.getItem(SNAP_LS) || 0);   // grid division in beats (0: off)
  const kicks = () => data.kicks || found;
  // Kick notes from a DAW (src/daw.ts) stand in for the track while the song plays: hits are the ones heard since
  // playback last started or jumped, stored so that they fire at once; taken are those to record, at their onsets.
  let hits = [], taken = [];
  const heard = () => (daw.kicks && audio.playing && !offline.on ? hits : kicks());
  let sayT = 0;
  const say = (s) => {   // a note above Studio, gone after a few seconds
    const m = $('stMsg'); if (!m) return;
    m.textContent = s; clearTimeout(sayT); sayT = window.setTimeout(() => { m.textContent = ''; }, 6000);
  };

  // ---- per-song storage ----
  const all = () => { try { return JSON.parse(localStorage.getItem(LS)) || {}; } catch { return {}; } };
  // lo, hi: the lane's bounds where they differ from the slider's; h: its height; col: its colour
  const laneOut = ({ id, on, pts, src, lo, hi, h, col }) => ({ id, on, pts, col, ...(src && { src }), ...(lo != null && { lo }), ...(hi != null && { hi }), ...(h && { h }) });
  let motion:ReturnType<typeof motionTrack> = null, motionLat = LAT;
  // how long after its onset a kick fires: LAT live (as the detector would, and the 60 ms audio delay covers it),
  // 0 in an HD render (no detector to match, and the audio is written undelayed)
  const fireLat = () => renderState.on ? 0 : LAT;
  function save() {
    motion = null;
    for (const l of data.lanes) if (l.auto && (l.pts.length || l.src)) l.auto = '';   // drawn on: a lane like any other from now on
    if (!key) return;
    record(); wake(); store();
  }
  function usedWaves(lanes) {   // what the lanes need to be drawn again: id → samples
    const o = {}; for (const l of lanes) for (const p of l.pts) if (p.w && waves.has(p.w.id)) o[p.w.id] = waves.get(p.w.id).text;
    return Object.keys(o).length ? { waves: o } : {};
  }
  // A lane that only shows modulation (auto, see modLanes) is not part of the song: what is kept is the empty lane it took, if any.
  const kept = () => data.lanes.filter((l) => l.auto !== 'added').map((l) => laneOut(l.auto ? { ...l, id: '' } : l));
  function store() {
    const a = all();
    const first = data.bank.types.default;
    const customBank = data.bank.only || data.bank.regions.length || first.routes.length || Object.keys(data.bank.types).length > 1 ||
      first.name !== 'Default' || first.color !== '#ffd678';
    const own = kept(), lanes = own.some((l) => l.id) || ![0, LANES].includes(own.length);   // not just the default empty ones
    if (lanes || data.kicks || !data.useKicks || data.grid || customBank)
      a[key] = { lanes: own, kicks: data.kicks, useKicks: data.useKicks, grid: data.grid, bank: data.bank, ...usedWaves(data.lanes) };
    else delete a[key];
    try { localStorage.setItem(LS, JSON.stringify(a)); } catch { say('Could not save: browser storage is full.'); }
  }
  // A lane with no id is unassigned: it waits for a parameter to be chosen.
  const LANES = 3, emptyLane = () => {
    const n = COLORS.map((_, i) => data.lanes.filter((l) => l.col % COLORS.length === i).length);
    return { id: '', on: true, pts: [], held: false, w: null, src: null, lo: null, hi: null, h: null, auto: '', col: n.indexOf(Math.min(...n)) };   // the least used colour
  };
  const num = (x) => (Number.isFinite(x) ? x : null);
  function load(d) {
    for (const [id, text] of Object.entries(d?.waves || {})) try { if (!waves.has(id)) keepWave(text as string); } catch {}   // unreadable: its segments become lines
    const out = {
      bank: loadBank(d?.bank, song?.duration),
      lanes: (d?.lanes || []).map((l) => ({ ...l, id: owner(l.id || '') })).filter((l, i, a) => !l.id || ($(l.id) && a.findIndex((x) => x.id === l.id) === i)).map((l, i) => ({   // one lane per slider
        lo: num(l.lo), hi: num(l.hi), h: num(l.h) && clamp(l.h, ...LANE_H), col: num(l.col) ?? i,
        id: l.id, on: l.on !== false, pts: (l.pts || []).map((p) => (p.w && !waves.has(p.w.id) ? { t: p.t, v: p.v, c: 0 } : p)), held: false, w: null,
        src: l.src && FEATS.some(([f]) => f === l.src.f) ? { f: l.src.f, lo: +l.src.lo, hi: +l.src.hi, sm: +l.src.sm || 0, inv: !!l.src.inv } : null })),
      kicks: d?.kicks || null, useKicks: d?.useKicks !== false, grid: d?.grid && d.grid.bpm > 0 ? normG(d.grid) : null,
    };
    if (out.kicks) {
      for (const k of out.kicks) {
        if (k.length > 2) k[2] = slotOf(out.bank,k);
        if (k.length > 3) k[3] = loadRoutes(k[3]);
      }
      out.kicks.sort((a,b) => a[0]-b[0]);
    }
    return out;
  }
  function adopt(d) {
    fillRegion = lastRegion = null;
    data = load(d);
    while (!data.lanes.length || (!d?.lanes?.length && data.lanes.length < LANES)) data.lanes.push(emptyLane());
    sel = null;
    editor.resetAudio(); motion = null; preview = null; kDrag = null; sections.reset(); bank.reset(); prevT = null; kver++;
    unshown.clear(); placeModLanes();
  }

  // ---- undo / redo: every edit ends in save(), which keeps the state before it as JSON ----
  const HIST = 100;
  let undos: string[] = [], redos: string[] = [], now = '';
  const snapshot = () => JSON.stringify({ lanes: kept(), kicks: data.kicks, useKicks: data.useKicks, grid: data.grid, bank: data.bank });
  function histUI() { $('stUndo').disabled = !undos.length; $('stRedo').disabled = !redos.length; }
  function histReset() { undos = []; redos = []; now = snapshot(); histUI(); }
  function record() {
    const s = snapshot(); if (s === now) return;
    undos.push(now); if (undos.length > HIST) undos.shift();
    redos = []; now = s; histUI();
  }
  function travel(from: string[], to: string[]) {
    if (!song || lDrag || kDrag || dragging || sections.dragging || editor.graph.dragging) return;
    for (const [id, r] of [...touch]) commit(id, r);   // a slider being recorded ends here, as its own step
    if (!from.length) return;
    to.push(now);
    const old = data.lanes, region = sections.index;
    data = load(JSON.parse(from.pop()));
    for (const l of data.lanes) { const o: any = l.id && old.find((x) => x.id === l.id); if (o) l.held = o.held; }   // the history does not hold this
    $('stShape').hidePopover(); $('kpBox').hidePopover();
    if (sel) { const l = data.lanes.find((x) => x.id === sel.l.id), old = sel.l.pts, at = (x) => x && l && (l.pts.length === old.length ? l.pts[old.indexOf(x)] : l.pts.find((q) => q.t === x.t)), p = at(sel.p); sel = p ? { l, p, q: at(sel.q) } : null; }
    motion = null; preview = null; prevT = null; kver++; fillRegion = lastRegion = null;
    sections.reset(); sections.pick(region);
    if (data.bank.types[slots[bank.editing]]) bank.clear(); else bank.reset();
    placeModLanes();
    now = snapshot(); store(); wake(); histUI(); build();
  }
  const undo = () => travel(undos, redos), redo = () => travel(redos, undos);

  // ---- song change: load its data, scan its kicks, peaks and music features ----
  function check() {
    if (audio.buffer === song) return;
    for (const [id, r] of [...touch]) commit(id, r);
    takeHits();
    song = audio.buffer; key = song ? `${audio.name}|${song.duration.toFixed(2)}` : '';
    adopt(all()[key]); histReset(); found = null; peaks = null; feats = null; fscan = null; prevT = null;
    view = { t0: 0, t1: song ? song.duration : 1 };
    if (song) analyse(song);
    build();
  }
  // Two workers built from the detector's and the FFT's own source (as the kick worklet is) run side by side:
  // kicks + waveform peaks (fast), and the music features (slower). The page only mixes each 10 s chunk to
  // mono and hands it to both. Without workers both analyses run here in short slices.
  function analyse(buf) {
    const sr = buf.sampleRate, n = buf.length, ch = Array.from({ length: buf.numberOfChannels }, (_, c) => buf.getChannelData(c));
    const bin = Math.round(sr / binHz), my = scan = { done: 0 }, fmy = fscan = { done: 0 }, chunk = sr * 10;
    const live = () => song === buf && (scan === my || fscan === fmy);
    const finish = (ks, pk) => {
      if (scan !== my || song !== buf) return;
      found = ks.map((k) => [Math.max(0, k.t - LAT), k.rk]); peaks = pk; scan = null; prevT = null; kver++;
      if (open) { build(); draw(); }
    };
    const mix = (a, b) => { const m = new Float32Array(b - a); for (const d of ch) for (let i = a; i < b; i++) m[i - a] += d[i] / ch.length; return m; };
    const mk = () => { try { return new Worker(URL.createObjectURL(new Blob([SCAN_WORKER], { type: 'application/javascript' }))); } catch (e) { return null; } };
    const w = mk(), wf = w && mk();
    if (w) {
      w.onmessage = (e) => {
        if (e.data.done !== undefined) { my.done = e.data.done; return; }
        finish(e.data.kicks, e.data.peaks); w.terminate();
      };
      w.onerror = () => { w.terminate(); if (scan === my) slices('kicks'); };
      w.postMessage({ mode: 'kicks', sr, n, bin });
      if (wf) {
        wf.onmessage = (e) => {
          if (e.data.done !== undefined) { fmy.done = e.data.done; return; }
          wf.terminate(); if (fscan !== fmy || song !== buf) return;
          feats = e.data.feats; fscan = null; if (open) build();
        };
        wf.onerror = () => { wf.terminate(); if (fscan === fmy) slices('feats'); };
        wf.postMessage({ mode: 'feats', sr, n });
      } else slices('feats');
      let pos = 0;
      const feed = () => {
        if (!live()) { w.terminate(); wf?.terminate(); return; }
        for (let k = 0; k < 3 && pos < n; k++) {
          const b = Math.min(n, pos + chunk), m = mix(pos, b);
          if (wf) { const c = m.slice(); wf.postMessage({ pos, m: c }, [c.buffer]); }
          w.postMessage({ pos, m }, [m.buffer]); pos = b;
        }
        if (pos < n) setTimeout(feed, 0); else { w.postMessage({ end: true }); wf?.postMessage({ end: true }); }
      };
      feed();
      return;
    }
    slices('kicks'); slices('feats');
    function slices(mode) {
      const detect = mode === 'kicks', progress = detect ? my : fmy;
      const receive = createScanner(FFT, KickDetector, BAND_EDGES, FR, msg => {
        if (msg.done !== undefined) progress.done = msg.done;
        else if (detect) finish(msg.kicks, msg.peaks);
        else { feats = msg.feats; fscan = null; if (open) build(); }
      });
      receive({data:{mode,sr,n,bin}});
      let pos = 0;
      function work() {
        if (song !== buf || (detect ? scan !== my : fscan !== fmy)) return;
        const start = performance.now();
        do {
          const end = Math.min(n, pos + Math.round(sr / 4));
          receive({data:{pos, m:mix(pos,end)}}); pos = end;
        } while (pos < n && performance.now() - start < 4);
        if (pos < n) setTimeout(work, 0);
        else receive({data:{end:true}});
      }
      setTimeout(work, 0);
    }
  }

  // ---- kick track → simulation (hooks.kicks, called once per step while the song plays) ----
  hooks.kicks = () => {
    check();
    const ks = heard();
    if (!(data.useKicks || ks === hits) || !ks || !song) { prevT = null; return null; }
    const t = audio.time, D = song.duration, out = [];
    if (prevT !== null) {
      const lat = fireLat(), due = (a, b) => { for (const [on, rk] of ks) { const f = on + lat; if (f > a && f <= b) out.push({ t: f, rk }); } };
      if (t >= prevT && t - prevT < 0.25) due(prevT, t);
      else if (audio.loop && t < prevT && t + D - prevT < 0.25) { due(prevT, D); due(-1, t); }   // looped around
    }
    prevT = t;
    return out;
  };
  hooks.note = (s, lead) => {   // a kick note now, of strength 1..3; lead: how far the song is now past the moment the note was heard
    check();
    if (!song || heard() !== hits) return false;
    const rk = KICK.rise + 6 * (s - 1), t = Math.max(audio.time, (prevT ?? -1) + 1e-4, hits.length ? hits[hits.length - 1][0] + LAT + 1e-4 : 0);
    hits.push([t - LAT, rk]); motion = null;
    if (armed && !scan) taken.push([Math.max(0, audio.time - lead), rk]);
    return true;
  };
  // The DAW starts the song at t or jumps there. Told at once, because a kick on that beat comes before the next step.
  let landed = false;
  hooks.jump = (t) => { check(); takeHits(); prevT = t - 1e-3; landed = true; };
  function takeHits() {   // playback stopped or jumped: recorded notes replace the track over the time they cover
    if (hits.length) { hits = []; motion = null; }
    const add = taken; if (!add.length) return;
    taken = [];
    const G = grid(); if (G) data.grid = { ...G };   // as in pasteKicks
    const old = editKicks(), a = add[0][0] - 0.03, b = add[add.length - 1][0] + 0.03, keep = old.filter((k) => k[0] < a || k[0] > b);
    data.kicks = keep.concat(add).sort((x, y) => x[0] - y[0]);
    bank.clear(); kver++; save(); if (open) build();
    say(`Recorded ${add.length} kick${add.length > 1 ? 's' : ''}${old.length > keep.length ? `, replacing ${old.length - keep.length}` : ''}.`);
  }

  // ---- music lanes: feature → smoothed → the song's percentiles → 0–1 (cached per lane) ----
  let kenv = null, kenvVer = -1;
  function kickEnv() {   // the kick track as a pulse: each kick jumps to its strength/3 and decays (150 ms)
    if (kenv && kenvVer === kver) return kenv;
    const ks = kicks() || [], nf = Math.floor(song.duration * FR) + 1, a = new Float32Array(nf), dec = Math.exp(-1 / (FR * 0.15));
    let e = 0, j = 0;
    for (let i = 0; i < nf; i++) { e *= dec; while (j < ks.length && ks[j][0] <= i / FR) { e = Math.max(e, strength(ks[j][1]) / 3); j++; } a[i] = e; }
    kenv = a; kenvVer = kver; return a;
  }
  function musicCurve(l) {
    if (!l.src || !song) return null;
    const s = l.src, raw = s.f === 'kick' ? (!scan && kicks() ? kickEnv() : null) : feats?.[s.f];
    if (!raw) return null;
    const k = `${s.f}|${s.sm}|${s.inv}`;
    if (l.mc && l.mcKey === k && l.mcRaw === raw) return l.mc;
    let a = pnorm(smoothArr(raw, s.sm));
    if (s.inv) a = a.map((x) => 1 - x);
    l.mc = a; l.mcKey = k; l.mcRaw = raw;
    return a;
  }
  function baseAt(l, t) {   // the music part of a lane, in slider units
    const a = musicCurve(l); if (!a) return null;
    if (a.length === 1) return l.src.lo + (l.src.hi-l.src.lo)*a[0];
    const x = clamp(t * FR, 0, a.length - 1), i = Math.min(a.length - 2, Math.floor(x)), f = x - i;
    return l.src.lo + (l.src.hi - l.src.lo) * (a[i] * (1 - f) + a[Math.max(0, i) + 1] * f);
  }
  function range(l): [number, number] {   // the lane's bounds, within the slider's
    const e = param(l.id); return [Math.max(e.min, l.lo ?? -Infinity), Math.min(e.max, l.hi ?? Infinity)];
  }
  const dotAt = (l, p) => (l.src ? laneAt(l, p.t) : clamp(p.v, ...range(l)));   // where a point is drawn (two can share a time)
  function laneAt(l, t) {   // the value a lane writes at song time t (null: nothing to write)
    if (!$(l.id)) return null;
    const v = curveAt(l.pts, t), b = l.src ? baseAt(l, t) : v; if (b == null) return null;
    return clamp(l.src ? b + (v || 0) : b, ...range(l));
  }

  // ---- modulation (src/modulation.ts) in the lanes: a modulated slider gets a lane, which shows the value it ends up
  // with. The lane stays empty, so it writes nothing, until points are drawn on it; they move the base. ----
  const unshown = new Set<string>();   // modulated, but its lane was removed by hand
  const isModded = (id: string) => hooks.mod?.ids.some((x) => owner(x) === id);
  function placeModLanes() {   // → the last lane added
    const ids = song ? [...new Set((hooks.mod?.ids || []).map(owner))] as string[] : [];
    for (const id of unshown) if (!ids.includes(id)) unshown.delete(id);
    data.lanes = data.lanes.filter((l) => {
      if (!l.auto || ids.includes(l.id)) return true;
      if (l.auto === 'added') return false;
      Object.assign(l, { id: '', auto: '', lo: null, hi: null, held: false, w: null }); return true;
    });
    let last = null;
    for (const id of ids) {
      if (unshown.has(id) || data.lanes.some((l) => l.id === id)) continue;
      last = data.lanes.find((l) => !l.id);
      if (last) last.auto = 'slot'; else data.lanes.push(last = { ...emptyLane(), auto: 'added' });
      last.id = id;
    }
    return last;
  }
  // F, k and their swing, the tracers and Drive cannot be automated: their lanes only show the modulation
  const viewOnly = (l) => !!l.id && !paramIds().has(l.id);
  const rowOf = (l) => rows.querySelector(`[data-lane="${data.lanes.indexOf(l)}"]`);
  hooks.modLanes = () => {   // the set of modulated sliders changed
    if (!song || lDrag || order) return;
    const l = placeModLanes();
    if (open) { build(); if (l) rowOf(l)?.scrollIntoView({ block: 'nearest' }); }
  };
  hooks.showModLane = (id: string) => {
    unshown.delete(owner(id)); placeModLanes(); show(true); build();
    rowOf(data.lanes.find((l) => l.id === owner(id)))?.scrollIntoView({ block: 'nearest' });
  };
  let lv = null, lvFeats = null, klv = null, klvKey = '';
  function modLevels() {   // every source's level over the song; missing while it is being analysed
    if (lvFeats !== feats) { lvFeats = feats; lv = feats && songLevels(feats, feat.score); }
    const k = kver + '|' + fireLat(), ks = !scan && kicks();
    if (ks && klvKey !== k) { klvKey = k; klv = kickLevel(ks.map(([t]) => t + fireLat()), Math.floor(song.duration * FR) + 1); }
    const { onset, ...sim } = hooks.mod.heard?.levels || {};
    return { ...lv, ...sim, kick: ks ? klv : null, onset: lv && onset ? lv.onset.map((x, i) => (Number.isNaN(onset[i]) ? x : onset[i])) : lv?.onset };
  }
  // The lane's modulation as shown: the slider of the current mode, its routes' curve, and that curve per pixel
  function modOf(l) {
    const id = SHARED[l.id]?.[prm.mode] || l.id, m = hooks.mod?.get(id); if (!m) return null;
    const G = grid() || { bpm: 120, t0: 0 }, live = m.routes.some((r) => hooks.mod.recorded(r.src));
    const key = [id, JSON.stringify(m.routes), G.bpm, G.t0, kver, !!scan, fireLat(), prm.mode].join('|'), ver = live ? hooks.mod.heard?.ver : 0, c = l.mod, now = performance.now();
    if (!c || c.key !== key || c.feats !== feats || c.song !== song || c.ver !== ver && now - c.t > Math.max(100, 20 * c.cost)) {   // recording: up to ten times a second
      const curve = modCurve(m.routes, m.seed, modLevels(), G, song.duration), t = performance.now();
      l.mod = { key, feats, song, ver, curve, t, cost: t - now, el: $(id), m };
    }
    return Object.assign(l.mod, { m });
  }
  function drawMod(l, g, w, Y, alpha, col) {
    const s = modOf(l); if (!s) return false;
    const { el, curve } = s, min = +el.min, max = +el.max, span = max - min, k = [view.t0, view.t1, w].join();
    if (s.px?.k !== k || s.px.curve !== curve) s.px = { k, curve, ...columns(curve, view.t0, view.t1, w) };
    const { lo, hi, ok } = s.px, own = l.on && !l.held, end = X(song.duration, w);
    const top = new Float32Array(w), low = new Float32Array(w);
    for (let x = 0; x < w; x++) {
      const b = own ? laneAt(l, T(x, w)) ?? +el.value : +el.value;
      top[x] = Y(clamp(b + span * hi[x], min, max)); low[x] = Y(clamp(b + span * lo[x], min, max));
    }
    if (!l.pts.length && !l.src) { g.strokeStyle = col; g.globalAlpha = alpha * 0.6; g.lineWidth = 1; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(0, Y(+el.value)); g.lineTo(end, Y(+el.value)); g.stroke(); g.setLineDash([]); }
    g.strokeStyle = g.fillStyle = col; g.lineWidth = 1.5; g.lineJoin = 'round';
    const paused = hooks.mod.paused ? 0.35 : 1; let gap = null;
    for (let a = 0, b; a < Math.min(w, end); a = b) {   // stretches where every source is known, and where one is not
      for (b = a + 1; b < w && b < end && ok[b] === ok[a]; b++);
      const v = alpha * paused * (ok[a] ? 1 : 0.35); if (!ok[a] && b - a > (gap ? gap[1] - gap[0] : 0)) gap = [a, b];
      g.beginPath(); for (let x = a; x < Math.min(b + 1, w); x++) x > a ? g.lineTo(x, top[x]) : g.moveTo(x, top[x]);
      for (let x = Math.min(b, w - 1); x >= a; x--) g.lineTo(x, low[x]);
      g.closePath(); g.globalAlpha = v * 0.35; g.fill(); g.globalAlpha = v; g.stroke();
    }
    g.globalAlpha = alpha;
    if (gap && gap[1] - gap[0] > 150) {
      const text = scan || fscan ? 'Analysing the song…' : 'Simulation: drawn as the song plays';
      g.font = '11px system-ui,sans-serif'; g.fillStyle = 'rgba(255,255,255,.55)'; g.fillText(text, Math.min(gap[0] + 8, gap[1] - 145), 13);
    }
    if ((audio.playing || offline.on) && !hooks.mod.paused) {   // where it is right now
      const x = X(audio.time, w); if (x >= 0 && x <= w) { g.globalAlpha = 1; g.fillStyle = '#fff'; g.beginPath(); g.arc(x, Y(s.m.now), 3.5, 0, 7); g.fill(); }
    }
    return true;
  }

  // ---- automation lanes → sliders (hooks.step, before each step) ----
  let hasWaveHits = false;
  let writing = false;
  let trigger = kickAtTime(data.bank, [], 0);
  let preview: { route: import('./kickmod.ts').Route, start: number, age: number } = null;
  hooks.modulate = (id, base, fallback) => {
    if (hooks.preview && preview) {
      return id === preview.route.id ? modulate([preview.route], preview.age, id, base, base) : base;
    }
    if (id === 'wave') {
      if (!hooks.emitWave) return 0;
      // Custom-only playback suppresses sim.pulse. Supply a decay for explicit On
      // hits unless a Wave emission envelope replaces it.
      if (hooks.only && hooks.waveGate) fallback = Math.exp(-trigger.age / 100);
      else if (hooks.only) fallback = base;
    } else if (hooks.only) fallback = base;
    return modulate(trigger.routes, trigger.age, id, base, fallback, trigger.intensity);
  };
  // whether any kick setting differs from the built-in response
  const shaped = () => data.bank.only || Object.values(data.bank.types).some((t) => t.routes.length) || data.kicks?.some((k) => k[3]?.length) ||
    data.bank.regions.some((r) => Object.values(r.overrides).some((o) => o.length));
  hooks.step = () => {
    check();
    const active = open && !$('ke').hidden ? editor.current() : null;
    hooks.monitor = active?.id;
    hooks.reading = null;
    if (preview) {
      const now = performance.now();
      preview.start ??= now;
      preview.age = now - preview.start;
      if (offline.on || active?.id !== preview.route.id || preview.age >= preview.route.ms) preview = null;
    }
    hooks.preview = !!preview;
    hooks.only = data.bank.only;
    hooks.custom = !!(song && (data.useKicks || heard() === hits) && heard() && shaped());
    hooks.waveTrack = false;
    hooks.ripples = null;
    if (!song) { hooks.motion = preview ? previewMotion(preview.route,preview.age) : null; return; }
    const t = audio.time;
    if (hooks.custom) {
      trigger = kickAtTime(data.bank, heard(), t, fireLat());
      if (motion && motionLat !== fireLat()) motion = null;
      if (!motion) {
        motion = motionTrack(data.bank,heard(),motionLat = fireLat());
        hasWaveHits = heard().some(k => resolveKick(data.bank,k).routes.some(r => r.id === 'waveGate' && r.on));
      }
      hooks.waveTrack = hasWaveHits && !preview;
      hooks.waveGate = trigger.routes.find(r => r.id === 'waveGate')?.on;
      hooks.ripples = trigger.routes.find(r => r.id === 'ripGate')?.on ?? null;   // null: the panel's Ripples
      hooks.emitWave = hooks.waveGate ?? (prm.mode === 'mfg' ? prm.mwaves : prm.waves);
    }
    hooks.motion = preview ? previewMotion(preview.route,preview.age) : hooks.custom ? motion(t) : null;
    if (active?.id==='spin') hooks.reading={base:0,result:hooks.motion?.spin || 0};
    recStep(t);
    for (const l of data.lanes) {
      const e = param(l.id); if (!e) continue;
      if (!l.on) { l.w = null; continue; }
      if (l.held) continue;
      if (touch.has(l.id)) { l.w = null; continue; }                // being recorded: the hand (or MIDI) has it
      const v = laneAt(l, t); if (v === null) { l.w = null; continue; }
      if (l.w && e.els.some((x, i) => Math.abs(+x.value - l.w[i]) > 1e-9)) { l.held = true; if (open) build(); continue; }   // someone else moved it
      l.w = e.els.map((x) => {
        const before = +x.value; x.value = v;                       // the browser snaps to the slider's step
        if (+x.value !== before) { writing = true; x.dispatchEvent(new Event('input', { bubbles: true })); writing = false; }
        return +x.value;
      });
    }
  };

  // ---- recording (touch): moves of a slider during playback replace its lane over the time they cover ----
  let armed = false;
  const touch = new Map();     // slider id → { lane, s: [[t, value]], last: ms of the last input }
  const lastVal = new Map();   // slider values before a touch (a new lane starts from them)
  const down = new Set();      // sliders held with the pointer
  let pids = null;
  const paramIds = () => pids || (pids = new Set(params().map((p) => p.id)));
  function sample(r, t, v) {
    const s = r.s, q = s[s.length - 1];
    if (q && t - q[0] < 0.05) { if (t >= q[0]) q[1] = v; return; }   // ≤ 20 points a second
    s.push([t, v]);
  }
  function onInput(ev) {
    const e = ev.target;
    if (writing || !armed || !song || !audio.playing || !e?.id || !paramIds().has(owner(e.id))) return;
    const id = owner(e.id);
    let r = touch.get(id);
    if (!r) {
      let l = data.lanes.find((x) => x.id === id);
      if (!l) {
        const before = lastVal.has(id) ? lastVal.get(id) : +e.value;
        l = data.lanes.find((x) => !x.id);   // an empty lane first
        if (!l) data.lanes.push(l = emptyLane());
        Object.assign(l, { id, pts: [{ t: 0, v: before, c: 0 }] }); if (open) build();
      }
      r = { lane: l, s: [], last: 0, e }; touch.set(id, r);
    }
    r.e = e; r.last = performance.now(); r.lane.held = false; r.lane.on = true;
    sample(r, audio.time, +e.value);
  }
  let recPrev = null;   // song and wall-clock time of the last step: a seek is song time moving unlike the clock
  function recStep(t) {
    const now = performance.now(), jumped = !!recPrev && (t < recPrev.t - 0.01 || Math.abs(t - recPrev.t - (now - recPrev.w) / 1000) > 0.25);
    recPrev = audio.playing ? { t, w: now } : null;
    if (!audio.playing || jumped && !landed) takeHits();
    landed = false;
    for (const [id, r] of [...touch]) {
      if (!audio.playing || jumped) { commit(id, r); continue; }   // stopped, or seeked / looped
      if (!down.has(id) && performance.now() - r.last > 500) { commit(id, r); continue; }  // let go
      sample(r, t, +r.e.value);
    }
  }
  function commit(id, r) {
    touch.delete(id);
    const l = r.lane, s = r.s, e = param(id);
    if (e) lastVal.set(id, +r.e.value);
    if (!s.length || !data.lanes.includes(l) || !song || !e) return;
    const old = l.pts.slice(), D = song.duration;
    const oldAt = (t) => (old.length ? curveAt(old, t) : l.src ? 0 : s[0][1]);
    const store = (t, v) => (l.src ? v - (baseAt(l, t) ?? 0) : v);
    const t0 = s[0][0], t1 = s[s.length - 1][0], a = Math.max(0, t0 - 0.02), b = Math.min(D, t1 + 0.25);
    const oldBack = oldAt(b), rec = simplify(s.map(([t, v]) => ({ t, v: store(t, v), c: 0 })), 0.004 * (+e.max - +e.min));
    if (t0 > 0.02) rec.unshift({ t: a, v: oldAt(a), c: 0 });
    if (b < D) rec.push({ t: b, v: oldBack, c: 0 });   // back to what was there, over 0.25 s
    l.pts = join(old, rec, rec[0].t, rec[rec.length - 1].t, 1e-5 * (+e.max - +e.min), song.duration); l.w = null;
    save(); if (open) build();
  }
  function setArm(on) {
    if (!on) { for (const [id, r] of [...touch]) commit(id, r); takeHits(); }
    armed = on;
    $('stArm')?.setAttribute('aria-pressed', String(on));
    if (on) { lastVal.clear(); for (const id of paramIds()) lastVal.set(id, +param(id).value); }
    say(on ? daw.kicks ? 'Armed: slider moves and kick notes are recorded while the song plays.' : 'Armed: slider moves while the song plays are recorded into lanes.' : '');
  }

  // ---- beat grid and snapping ----
  function grid() {
    if (data.grid) return data.grid;
    if (estVer !== kver) { est = song && !scan ? estimateGrid(kicks(), song.duration) : null; estVer = kver; }
    return est;
  }
  hooks.grid = () => song && grid();
  hooks.gridBpm = () => { const G = song && grid(); return G ? G.bpm : null; };
  hooks.setGrid = (bpm, t0) => { if (!song) return; data.grid = normG({ bpm, t0 }); save(); build(); };   // from a DAW (src/daw.ts)
  function moveGrid(t0, commit = true) {
    const G = grid();
    if (!G || !Number.isFinite(t0)) return;
    data.grid = normG({bpm:G.bpm, t0});
    gridUI(); draw();
    if (commit) save();
  }
  // Change the tempo by dragging a beat by dt seconds, with the first bar line fixed.
  function stretchGrid({t0, period, beat}, dt) {
    const bpm = clamp(60 / Math.max(1e-3, period + dt/beat), 40, 250);
    data.grid = normG({bpm:+bpm.toFixed(4), t0});
    gridUI(); draw();
  }
  function fillOptions(region) {
    const scope = $('stFillScope'), type = $('stFillType'), regions = data.bank.regions;
    if (lastRegion !== region || (fillRegion && !regions.includes(fillRegion))) fillRegion = region;
    lastRegion = region;
    const slot = lastType !== bank.editing || !type.value ? bank.editing : +type.value;
    lastType = bank.editing;
    scope.replaceChildren(new Option('Whole song','song'));
    regions.forEach((r,i) => scope.add(new Option(r.name+' · '+r.start.toFixed(2)+' s',String(i))));
    scope.value = fillRegion ? String(regions.indexOf(fillRegion)) : 'song';
    type.replaceChildren();
    slots.forEach((key,i) => {
      const item = data.bank.types[key];
      if (item) type.add(new Option((i+1)+' · '+item.name,String(i)));
    });
    type.value = String(data.bank.types[slots[slot]] ? slot : 0);
  }
  function updateTrack() {
    bank.clear(); kver++; prevT = null;
    save(); build();
  }
  function fillKicks() {
    const G = grid(), info = $('stFillInfo'), auto = $('stFillStep').value === 'auto';
    if (!song || scan || (auto ? !found : !G || !(G.bpm >= 40 && G.bpm <= 250) || !Number.isFinite(G.t0))) return;
    const start = fillRegion?.start ?? 0, end = fillRegion?.end ?? song.duration + (auto ? 1 : 0), slot = +$('stFillType').value;
    const replace = $('stFillReplace').checked, old = kicks() || [];
    const keep = replace ? old.filter(k => k[0] < start || k[0] >= end) : old;
    const added = [];
    let j = 0;
    const place = (t, level, tolerance) => {   // times come in order
      while (j < keep.length && keep[j][0] < t-tolerance) j++;
      if (!replace && j < keep.length && keep[j][0] <= t+tolerance) return;
      added.push([t,level,slot]);
    };
    if (auto) for (const [t, rk] of found) { if (t >= start && t < end) place(t, rk, .03); }
    else {
      const period = 60 / G.bpm * +$('stFillStep').value; if (!(period > 0)) return;
      const levels = old.map(k => k[1]).sort((a,b) => a-b);
      const level = levels[Math.floor(levels.length/2)] ?? KICK.rise + 6;
      // Index from the bar line, using [start,end) so adjoining sections never share a hit.
      for (let i = Math.ceil((start-G.t0)/period - 1e-9); ; i++) {
        const t = Math.max(start, G.t0 + i*period);
        if (t >= end - 1e-9) break;
        place(t, level, Math.min(.03, period * .2));
      }
    }
    if (!added.length) { info.textContent = auto ? 'No new kicks detected in range.' : 'No new grid positions in range.'; return; }
    // Detection over the whole song is the untouched track again.
    data.kicks = auto && replace && !fillRegion && !slot ? null : keep.concat(added).sort((a,b) => a[0]-b[0]);
    if (!auto) data.grid = {...G}; // Pin the alignment even if the new pattern implies a different tempo.
    updateTrack();
    $('stFillBar').hidePopover();
    say(added.length+' kicks added'+(replace ? ', '+(old.length-keep.length)+' removed' : '')+'.');
  }
  function snapT(t, ev) {
    const G = grid(); if (!snap || !G || ev?.altKey) return t;
    const q = 60 / G.bpm * snap;
    return clamp(G.t0 + Math.round((t - G.t0) / q) * q, 0, song.duration);
  }
  let taps = [];
  function tap() {
    if (!song) return;
    const t = audio.time, G = grid() || { bpm: 120, t0: 0 };
    if (!audio.playing) { data.grid = normG({ bpm: G.bpm, t0: t }); taps = []; say('Bar line moved to the playhead.'); save(); build(); return; }
    if (taps.length && (t - taps[taps.length - 1] > 2.5 || t < taps[taps.length - 1])) taps = [];
    taps.push(t);
    if (taps.length < 4) { say(`Tap ${4 - taps.length} more…`); return; }
    const n = taps.length, mi = (n - 1) / 2, mt = taps.reduce((a, b) => a + b) / n;
    let num = 0, den = 0; taps.forEach((x, i) => { num += (i - mi) * (x - mt); den += (i - mi) ** 2; });
    const P = num / den; if (!(P > 0.24 && P < 1.5)) return;
    data.grid = normG({ bpm: +(60 / P).toFixed(2), t0: mt - mi * P });
    say(`${n} taps: ${data.grid.bpm.toFixed(2)} BPM, bar 1 on the first tap.`); save(); build();
  }

  // View controls move between mode panels. Keep their lane groups stable.
  function params() {
    const view = new Set(Array.from(document.querySelectorAll<HTMLInputElement>(
      '#lensSec input[type=range][id], #surfaceControls input[type=range][id]'), e => e.id));
    const list = [...new Set([...midi.params, 'csb', 'ctrail', ...view])].filter((id) => $(id)?.type === 'range' && owner(id) === id).map((id) => {
      const e = $(id), lab = document.querySelector(`label[for="${id}"]`)?.textContent || e.closest('.row')?.querySelector('label')?.textContent || id;
      const sec = e.closest('.sec')?.querySelector('.sec-t span')?.textContent || 'Other';
      return { id, label: /^g\d$/.test(id) ? lab.trim().replace(/\s*k=\d+$/, '') + ' strength' : /^(eddy|cluster)K\d$/.test(id) ? lab.trim() + ' wavenumber' : lab.trim(), sec: view.has(id) ? (id.startsWith('geo') ? 'Geometry' : 'View') : sec.trim() };
    });
    // different settings can still share a name (Aggregation's and Geometry's "Speed"): say which is which
    const count = new Map(); for (const p of list) count.set(p.label, (count.get(p.label) || 0) + 1);
    for (const p of list) if (count.get(p.label) > 1) p.label += p.id.startsWith('geo') ? ' · Geometry' : p.id.startsWith('bg') ? ' · Background' : /^(m|cluster)/.test(p.id) ? ' · Aggregation' : ' · Stirred';
    return list;
  }
  const nameOf = (id) => { const p = params().find((x) => x.id === id); return p ? p.label : id; };

  // ---- DOM ----
  const box = $('studio'), rows = $('stRows');
  const bank = box ? kickBank(() => data.bank, kicks, editKicks, save, () => editor.refresh(), say) : null;

  const capture = (el, ev) => { try { el.setPointerCapture(ev.pointerId); } catch (e) {} };
  // pointer position in the canvas's own CSS pixels (from client coordinates, scaled in case the page is zoomed by CSS)
  const px = (ev) => { const el = ev.currentTarget, r = el.getBoundingClientRect(); return (ev.clientX - r.left) * (el.clientWidth / (r.width || 1)); };
  const py = (ev) => { const el = ev.currentTarget, r = el.getBoundingClientRect(); return (ev.clientY - r.top) * (el.clientHeight / (r.height || 1)); };
  const X = (t, w) => (t - view.t0) / (view.t1 - view.t0) * w;
  const T = (x, w) => view.t0 + x / w * (view.t1 - view.t0);
  const sections = box ? kickSections(() => data.bank, bank, editKicks, save, () => editor.refresh(),
    () => song?.duration || 0, () => audio.time, {X,T,px,snapT,fit,ticks,playhead,wheel,fillOptions}, say) : null;
  function referenceKick() {
    if (!song || bank.selected.size!==1) return null;
    const k=bank.selected.values().next().value, track=kicks(), i=track?.indexOf(k);
    if (!(i>=0)) return null;
    return {buf:song,start:k[0],end:track[i+1]?.[0] ?? song.duration};
  }
  const editor = box ? kickEditor(() => data.bank, bank.current, save, sections, referenceKick, simplify, placeEditor, () => { lastUsed = 'kick'; if (sel) { sel = null; draw(); } }, () => size.values !== false) : null;
  const decimals = (e) => Math.max(0, Math.min(4, -Math.floor(Math.log10(+e.step || 1))));
  // The curve moved from the lane's bounds onto [lo, hi]: same shape, new values (a music lane's points are offsets, so they only scale).
  function rescale(l, lo, hi) {
    const [a, b] = range(l), k = (hi - lo) / ((b - a) || 1), map = (v) => lo + (v - a) * k;
    l.pts = l.pts.map((p) => mapPoint(p, k, l.src ? 0 : lo - a * k));
    if (l.src) l.src = { ...l.src, lo: map(l.src.lo), hi: map(l.src.hi) };
  }
  // a lens slider's lane is no use with the lens off: switch it on
  function switchOn(id) {
    const sw = $(switchOf(id));
    if (id.startsWith('ln') && sw && !sw.checked) sw.click();
  }
  // the lane's parameter: every slider, grouped by section; sliders another lane drives are greyed out
  function paramMenu(l, ps) {
    const sel = document.createElement('select'); sel.className = 'st-param'; sel.disabled = !song;
    sel.setAttribute('aria-label', 'Lane parameter'); sel.title = 'The slider this lane controls';
    if (!l.id || viewOnly(l)) sel.add(new Option(l.id ? hooks.mod.name(l.id) : 'Choose…', l.id));
    const used = new Set(data.lanes.map((x) => x.id)), groups = new Map();
    for (const p of ps) { if (!groups.has(p.sec)) groups.set(p.sec, []); groups.get(p.sec).push(p); }
    for (const [sec, list] of groups) {
      const g = document.createElement('optgroup'); g.label = sec;
      for (const p of list) { const o = new Option(p.label, p.id); o.disabled = p.id !== l.id && used.has(p.id); g.appendChild(o); }
      sel.appendChild(g);
    }
    sel.value = l.id;
    sel.addEventListener('change', () => assign(l, sel.value));
    return sel;
  }
  // An empty lane, or one still flat, starts at the slider's value; a drawn one keeps its shape, scaled to the new range.
  function assign(l, id) {
    const a = param(l.id), b = param(id); if (!b || !song) return;
    if (data.lanes.some((x) => x !== l && x.id === id)) { say(`${nameOf(id)} already has a lane.`); build(); return; }
    if (touch.has(l.id)) commit(l.id, touch.get(l.id));
    switchOn(id);
    if (!a) {
      const t = audio.time; l.pts = [{ t: 0, v: +b.value, c: 0 }];
      if (t > 0.5) l.pts.push({ t, v: +b.value, c: 0 });
    } else if (!l.src && l.pts.every((p) => p.v === l.pts[0].v && !p.w)) l.pts = l.pts.map((p) => ({ ...p, v: +b.value }));
    else rescale(l, b.min, b.max);
    l.lo = l.hi = null;
    l.id = id; l.held = false; l.w = null; l.auto = '';
    save(); build();
  }
  function laneRow(l, i, ps) {
    const e = param(l.id), r = document.createElement('div'); r.className = 'st-row'; r.dataset.lane = String(i);
    r.innerHTML = `<div class="st-head"><div class="st-side"><input type="checkbox" aria-label="Lane on" title="Lane on / off" ${l.on ? 'checked' : ''}><button class="st-x" aria-label="Remove lane" title="Remove lane">×</button>
        <span class="st-grip" title="Drag to reorder"><svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor" aria-hidden="true"><circle cx="2" cy="2" r="1.6"/><circle cx="8" cy="2" r="1.6"/><circle cx="2" cy="8" r="1.6"/><circle cx="8" cy="8" r="1.6"/></svg></span>${i ? '' : '<button class="st-i" data-info="stLaneInfo" aria-label="Lane controls" aria-describedby="stLaneInfo">i</button>'}</div>
      <div class="st-name"><div class="st-bounds"><input type="number" step="any" aria-label="Lower bound" title="Lower bound: the bottom of the lane"><span>to</span><input type="number" step="any" aria-label="Upper bound" title="Upper bound: the top of the lane"></div>
      <div class="st-btns"><button class="st-src" popovertarget="stShape" title="Smooth or flip this lane, or draw it from the music or another lane">Options ▾</button>${isModded(l.id) ? `<button class="st-src st-mod" title="The sources that move this slider">Modulation</button>` : ''}</div>
      <button class="st-back" ${l.held ? '' : 'hidden'} title="This slider was moved by hand. Follow the lane again.">Back to lane</button></div>
      </div><div class="st-cv"><canvas></canvas><input type="number" step="any" class="st-pt" hidden aria-label="Value of the selected point" title="Value at this point"><div class="st-hs" title="Drag to resize · double-click to reset"></div></div>`;
    laneHeight(l, r);
    r.querySelector('.st-grip').addEventListener('pointerdown', (ev) => reorder(ev, l));
    resizer(r.querySelector('.st-hs'), () => l.h || ROW.lane, (h) => { l.h = h && clamp(h, ...LANE_H); laneHeight(l); }, save);
    r.querySelector('.st-name').prepend(paramMenu(l, ps));
    r.querySelector('input').addEventListener('change', (ev: any) => { l.on = ev.target.checked; l.w = null; l.held = false; save(); build(); });
    r.querySelector('.st-back').addEventListener('click', () => { l.held = false; l.w = null; build(); });
    r.querySelector('.st-src').addEventListener('click', (ev) => { shapeLane = l; shapeBtn = ev.currentTarget; });   // before the popover opens
    r.querySelector('.st-mod')?.addEventListener('click', (ev) => hooks.mod.open(SHARED[l.id]?.[prm.mode] || l.id, ev.currentTarget));
    r.querySelector('.st-x').addEventListener('click', () => { if (isModded(l.id)) unshown.add(l.id); data.lanes.splice(i, 1); touch.delete(l.id); save(); build(); });
    const cv = r.querySelector('canvas');
    if (e && !viewOnly(l)) laneInput(cv, l, e);
    else { cv.addEventListener('wheel', wheel, { passive: false }); cv.style.cursor = 'default'; if (e) r.querySelector('.st-btns [popovertarget]').remove(); else r.querySelector('.st-btns').remove(); r.querySelector('.st-bounds').remove(); return r; }
    boundsInput(r, l, e); pointInput(r.querySelector('.st-pt'), l);
    return r;
  }
  function laneHeight(l, r = rows.querySelector(`[data-lane="${data.lanes.indexOf(l)}"]`)) {
    if (!r) return;
    const h = l.h || ROW.lane; r.querySelector('canvas').style.height = h + 'px';
    Object.assign(r.querySelector('.st-head').style, h < ROW.lane ? { maxHeight: h + 'px', overflow: 'hidden' } : { maxHeight: '', overflow: '' });
  }
  function boundsInput(r, l, e) {   // the values at the bottom and top of the lane: the shape stays, its values move; empty: the slider's own
    const [a, b] = r.querySelectorAll('.st-bounds input'), show = () => [a.value, b.value] = range(l).map((v) => String(+v.toFixed(6)));
    show();
    const set = () => {
      const lo = a.value === '' ? +e.min : clamp(+a.value, +e.min, +e.max), hi = b.value === '' ? +e.max : clamp(+b.value, +e.min, +e.max);
      if (!(lo < hi)) { say('The lower bound must be below the upper bound.'); show(); return; }
      const [lo0, hi0] = range(l); if (lo === lo0 && hi === hi0) { show(); return; }
      if (touch.has(l.id)) commit(l.id, touch.get(l.id));
      rescale(l, lo, hi); if (sel?.l === l) sel = null;
      l.lo = lo > +e.min ? lo : null; l.hi = hi < +e.max ? hi : null; l.w = null;
      show(); save(); draw();
    };
    for (const x of [a, b]) { x.addEventListener('change', set); x.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') x.blur(); }); }
  }
  // ---- the selected point: its value sits beside it and can be typed ----
  let sel = null;   // { l, p, q }: q is the other end of a range (Ctrl+click)
  function group(l) {   // the points of the selected range, in order; null: no range
    if (!sel?.q || sel.l !== l) return null;
    const i = l.pts.indexOf(sel.p), j = l.pts.indexOf(sel.q);
    return i < 0 || j < 0 || i === j ? null : l.pts.slice(Math.min(i, j), Math.max(i, j) + 1);
  }
  function pointInput(x, l) {
    x.addEventListener('change', () => {
      if (sel?.l !== l || !l.pts.includes(sel.p) || x.value === '') return;
      const v = clamp(+x.value, ...range(l));
      sel.p.v = l.src ? v - (baseAt(l, sel.p.t) ?? 0) : v; l.w = null;
      straighten(sel.p); straighten(l.pts[l.pts.indexOf(sel.p) - 1]); save(); draw();
    });
    x.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') x.blur(); else if (ev.key === 'Escape') { x.value = ''; x.blur(); sel = null; draw(); } });
  }
  function placePoint(r, l, w, h, Y) {
    const x = r.querySelector('.st-pt'), at = size.values !== false && sel?.l === l && !sel.q && l.pts.includes(sel.p) ? X(sel.p.t, w) : -1, v = at >= 0 && at <= w ? dotAt(l, sel.p) : null;
    if (x.hidden !== (v === null)) x.hidden = v === null;
    if (v === null) return;
    // above or below the point, clear of the curve beside it; in a low lane, to its side
    const y = Y(v), tall = h >= ROW.lane, text = v.toFixed(decimals($(l.id)));
    const left = Math.round(tall ? clamp(at - 30, 0, w - 60) : at + 72 > w ? at - 70 : at + 10) + 'px', top = Math.round(tall ? (y < h / 2 ? y + 10 : y - 30) : clamp(y - 10, 0, h - 20)) + 'px';
    if (x.style.left !== left) x.style.left = left;
    if (x.style.top !== top) x.style.top = top;
    if (document.activeElement !== x && x.value !== text) x.value = text;
  }
  // ---- dragging edges and rows ----
  let dragging = false;
  function drag(ev, move, end) {
    ev.preventDefault(); capture(ev.currentTarget, ev); dragging = true;
    const stop = (e) => {
      removeEventListener('pointermove', move); removeEventListener('pointerup', stop); removeEventListener('pointercancel', stop);
      dragging = false; end(e.type === 'pointerup');
    };
    addEventListener('pointermove', move); addEventListener('pointerup', stop); addEventListener('pointercancel', stop);
  }
  function resizer(el, get, set, done, dir = 1) {   // a draggable edge; double-click: the default height
    el.addEventListener('pointerdown', (ev) => {
      if (ev.button !== 0) return;
      const y0 = ev.clientY, h0 = get(); let moved = false;
      drag(ev, (e) => { if (e.clientY !== y0) moved = true; if (moved) { set(Math.round(h0 + dir * (e.clientY - y0))); draw(); } }, () => { if (moved) done(); });
    });
    el.addEventListener('dblclick', () => { set(null); done(); draw(); });
  }
  let order = null;   // the lane being moved: { l, y, to }
  function reorder(ev, l) {
    if (ev.button !== 0) return;
    order = { l, y: ev.clientY, y0: ev.clientY, to: data.lanes.indexOf(l) };
    drag(ev, (e) => { if (order) { order.y = e.clientY; order.on ||= Math.abs(e.clientY - order.y0) > 3; markOrder(); } }, (ok) => {
      const o = order, from = data.lanes.indexOf(l); order = null;
      if (ok && o.on && from >= 0) { data.lanes.splice(from, 1); data.lanes.splice(o.to > from ? o.to - 1 : o.to, 0, l); save(); }
      build();
    });
  }
  function markOrder() {   // where it would land, as a line between rows
    if (!order?.on) return;
    const rs = [...rows.querySelectorAll('.st-row[data-lane]')], i = data.lanes.indexOf(order.l);
    order.to = rs.filter((r) => { const b = r.getBoundingClientRect(); return b.top + b.height / 2 < order.y; }).length;
    const still = order.to === i || order.to === i + 1;
    rs.forEach((r, j) => {
      r.classList.toggle('st-moving', j === i);
      r.classList.toggle('st-dropb', !still && j === order.to);
      r.classList.toggle('st-dropa', !still && j === rs.length - 1 && order.to === rs.length);
    });
  }
  // The place of the kick editor's window, and the heights of Studio and of the song and kick rows: the same for every song
  const SIZE_LS = 'stp.studioSize.v1';
  let size: any = {}; try { size = JSON.parse(localStorage.getItem(SIZE_LS)) || {}; } catch {}
  const saveSize = () => { try { localStorage.setItem(SIZE_LS, JSON.stringify(size)); } catch {} };
  function applySize() {
    const root = document.documentElement.style;
    if (num(size.studio)) root.setProperty('--studio-base', size.studio + 'px');
    else root.removeProperty('--studio-base');
    $('stRuler').style.height = (num(size.song) ? clamp(size.song, 34, 300) : ROW.ruler) + 'px';
    $('stKicks').style.height = (num(size.kicks) ? clamp(size.kicks, 30, 300) : ROW.kicks) + 'px';
  }
  // ---- the kick editor's window: dragged by its title bar, resized by its edges, always inside the page ----
  const KE_MIN = [420, 300];
  function placeEditor() {
    const m = $('ke'); if (m.hidden) return;
    const { clientWidth: W, clientHeight: H } = document.documentElement, s = size.ke || {}, G = 6;
    const desktop = document.body.classList.contains('contour');
    const top = desktop ? $('playHeader').offsetHeight : 0;
    const stage = box.getBoundingClientRect().top - top;
    // Cover the left settings first. Keep a usable envelope graph on smaller screens.
    const leftSpace = desktop ? studioLayout(W,H,stage).x : 0;
    const defaultWidth = desktop ? clamp(leftSpace - 2 * G, 486, 860) : 860;
    const w = clamp(num(s.w) ?? defaultWidth, Math.min(KE_MIN[0], W - 2 * G), W - 2 * G);
    const h = clamp(num(s.h) ?? Math.min(560, stage - 2 * G), Math.min(KE_MIN[1], H - 2 * G), H - 2 * G);
    Object.assign(m.style, {
      width:w+'px', height:h+'px',
      left:clamp(num(s.x) ?? (desktop ? G : 14), G, W - G - w)+'px',
      top:clamp(num(s.y) ?? Math.min(top + G, top + stage - h - G), G, H - G - h)+'px'
    });
  }
  function editorWindow() {
    const m = $('ke'), move = (ev, x, y) => {   // x, y: the edge that moves (-1, 0, 1); 0, 0 moves the window
      const r = { x: m.offsetLeft, y: m.offsetTop, w: m.offsetWidth, h: m.offsetHeight }, x0 = ev.clientX, y0 = ev.clientY, { clientWidth: W, clientHeight: H } = document.documentElement, G = 6;
      drag(ev, (e) => {
        const dx = e.clientX - x0, dy = e.clientY - y0, s = { ...r };
        if (!x && !y) { s.x = clamp(r.x + dx, G, Math.max(G, W - G - r.w)); s.y = clamp(r.y + dy, G, Math.max(G, H - G - r.h)); }
        if (x > 0) s.w = clamp(r.w + dx, KE_MIN[0], W - G - r.x);
        if (y > 0) s.h = clamp(r.h + dy, KE_MIN[1], H - G - r.y);
        if (x < 0) { s.w = clamp(r.w - dx, KE_MIN[0], r.x + r.w - G); s.x = r.x + r.w - s.w; }
        if (y < 0) { s.h = clamp(r.h - dy, KE_MIN[1], r.y + r.h - G); s.y = r.y + r.h - s.h; }
        size.ke = s; placeEditor();
      }, saveSize);
    };
    $('keTitle').addEventListener('pointerdown', (ev: any) => { if (ev.button === 0 && !ev.target.closest('button')) move(ev, 0, 0); });
    $('keTitle').addEventListener('dblclick', (ev: any) => { if (!ev.target.closest('button')) { delete size.ke; saveSize(); placeEditor(); } });
    for (const [x, y] of [[0, -1], [0, 1], [-1, 0], [1, 0], [-1, -1], [1, 1], [1, -1], [-1, 1]]) {
      const e = document.createElement('div'); e.className = 'ke-edge';
      e.style.cssText = `cursor:${x && y ? (x === y ? 'nwse' : 'nesw') : x ? 'ew' : 'ns'}-resize;` + (x ? `${x < 0 ? 'left' : 'right'}:-5px;width:${y ? 14 : 8}px;` : 'left:9px;right:9px;') + (y ? `${y < 0 ? 'top' : 'bottom'}:-5px;height:${x ? 14 : 8}px` : 'top:9px;bottom:9px');
      e.addEventListener('pointerdown', (ev) => { if (ev.button === 0) move(ev, x, y); }); m.append(e);
    }
    $('keClose').onclick = () => $('stEditKick').click();
    addEventListener('resize', placeEditor);
  }
  // ---- lane options: smooth or flip a lane, or take its curve from the music or another lane, over the song or a section ----
  let shapeLane = null, shapeBtn = null;
  const secs = (t) => String(+t.toFixed(2));
  function shapeOpen() {
    const l = shapeLane, src = $('shSrc'), sec = $('shSec'); if (!l?.id) return;
    src.replaceChildren(new Option('This lane', 'self')); $('shSm').value = 0; $('shInv').checked = false;
    const group = (label, opts) => { if (!opts.length) return; const g = document.createElement('optgroup'); g.label = label; g.append(...opts); src.add(g); };
    group('Music', FEATS.filter(([f]) => f !== 'kick').map(   // 'kick' only plays older saved lanes
      ([f, name]) => new Option(name, f)));
    group('Lanes', data.lanes.flatMap((x, i) => (x.id && x !== l ? [new Option(`Lane ${i + 1} · ${nameOf(x.id)}`, 'lane' + i)] : [])));
    sec.replaceChildren(new Option('Whole song', 'song'), new Option(`In view (${fmtT(view.t0)}–${fmtT(view.t1)})`, 'view'));
    data.bank.regions.forEach((r, i) => sec.add(new Option(`${r.name} (${fmtT(r.start)}–${fmtT(r.end)})`, String(i))));
    sec.add(new Option('From … to …', 'custom'));
    const [lo, hi] = range(l); $('shLo').value = String(+lo.toFixed(6)); $('shHi').value = String(+hi.toFixed(6));
    fillRange($('shSm')); shapeSection(); shapeUI();
  }
  function shapeSection() {   // the From / To boxes follow the chosen section
    const v = $('shSec').value, r = v === 'song' ? { start: 0, end: song.duration } : v === 'view' ? { start: view.t0, end: view.t1 } : data.bank.regions[+v];
    if (r) { $('shFrom').value = secs(r.start); $('shTo').value = secs(Math.min(song.duration, r.end)); }
  }
  function shapeUI(info = '') {
    $('shTimes').hidden = $('shSec').value !== 'custom';
    $('shFit').hidden = $('shSrc').value === 'self';   // this lane keeps its values
    $('shSmv').textContent = (+$('shSm').value).toFixed(2) + ' s';
    $('shInfo').textContent = info;
  }
  function put(l, pts, a, b) {
    const [lo, hi] = range(l); l.pts = join(l.pts, pts, a, b, 1e-5 * (hi - lo), song.duration);
    l.src = null; l.mc = null; l.w = null; l.held = false;
  }
  // ---- copy and paste: points as time from the first one and height in the lane (0–1), so they fit any lane ----
  let clip = null;
  function copyPoints() {
    if (!sel || !data.lanes.includes(sel.l) || !sel.l.pts.includes(sel.p)) return false;
    const l = sel.l, [lo, hi] = range(l), g = group(l) || [sel.p], k = 1 / ((hi - lo) || 1);
    clip = g.map((p) => ({ ...mapPoint(l.src ? { ...p, v: laneAt(l, p.t) } : p, k, -lo * k), t: p.t - g[0].t }));
    delete clip[clip.length - 1].w; lastClip = 'points';
    say(g.length > 1 ? `Copied ${g.length} points. Select a point and press Ctrl+V to paste there.` : 'Copied 1 point.');
    return true;
  }
  // Delete or Backspace: what is selected where the pointer was used last. True: the key was for Studio.
  function removeSelected() {
    const many = (n, what) => { say(`Deleted ${n === 1 ? 'the ' + what : n + ' ' + what + 's'}. Ctrl+Z brings ${n === 1 ? 'it' : 'them'} back.`.replace('Ctrl', /Mac/.test(navigator.platform) ? 'Cmd' : 'Ctrl')); return true; };
    if (lastUsed === 'section') return !!sections.removeChosen() && many(1, 'section');
    if (lastUsed === 'kick') { const n = $('ke').hidden ? 0 : editor.graph.remove(); return !!n && many(n, 'point'); }
    if (lastUsed === 'kicks') {
      if (scan || !bank.selected.size) return false;
      const ks = editKicks(), n = ks.length;
      data.kicks = ks.filter((k) => !bank.selected.has(k));
      bank.clear(); kver++; prevT = null; save(); build();
      return many(n - data.kicks.length, 'kick');
    }
    const l = sel?.l; if (!l || !data.lanes.includes(l) || !l.pts.includes(sel.p)) return false;
    if (touch.has(l.id)) commit(l.id, touch.get(l.id));
    const g = (group(l) || [sel.p]).filter((p) => l.pts.includes(p));
    for (const p of g) unsplit(l.pts, p);
    sel = null; l.w = null; save(); draw();
    return !!g.length && many(g.length, 'point');
  }
  function pastePoints(l, t) {
    if (!clip || !song || !data.lanes.includes(l) || !l.id) return;
    if (touch.has(l.id)) commit(l.id, touch.get(l.id));
    if (l.src && !bake(l)) { say('The song is still being analysed.'); return; }
    const D = song.duration, [lo, hi] = range(l);
    let pts = clip.map((p) => ({ ...mapPoint(p, hi - lo, lo), t: t + p.t })), b = pts[pts.length - 1].t;
    if (b > D) { split(pts, D); pts = pts.filter((p) => p.t <= D); b = D; }
    if (pts.length > 1 && b > t) { put(l, pts, t, b); sel = { l, p: pts[0], q: pts[pts.length - 1] }; }
    else { const p = split(l.pts, t); straighten(p); straighten(l.pts[l.pts.indexOf(p) - 1]); p.v = pts[0].v; l.w = null; l.held = false; sel = { l, p }; }
    save(); build();
  }
  const pasteTime = () => (group(sel.l)?.[0] || sel.p).t;   // the selected point, or the start of the range
  let menuAt = null;   // where the right-click menu pastes: { l, t }
  function laneMenu(ev, l, t) {
    const m = $('stMenu'), { clientWidth: W, clientHeight: H } = document.documentElement; menuAt = { l, t };
    $('stCopy').disabled = !sel; $('stPaste').disabled = !clip;
    if (!m.matches(':popover-open')) m.showPopover();
    m.style.left = Math.min(ev.clientX, W - m.offsetWidth - 6) + 'px'; m.style.top = Math.min(ev.clientY, H - m.offsetHeight - 6) + 'px';
  }
  // the info bubbles: shown while the pointer or the focus is on an (i). The top lane carries the one for every lane.
  function infoBubble(b) {
    for (const m of box.querySelectorAll('.st-info')) if (m.id !== b?.dataset.info && m.matches(':popover-open')) m.hidePopover();
    if (!b) return;
    const m = $(b.dataset.info), r = b.getBoundingClientRect(), { clientWidth: W, clientHeight: H } = document.documentElement;
    if (!m.matches(':popover-open')) m.showPopover();
    m.style.left = Math.max(6, Math.min(r.right + 8, W - m.offsetWidth - 6)) + 'px'; m.style.top = Math.max(6, Math.min(r.top - 12, H - m.offsetHeight - 6)) + 'px';
  }
  function applyShape() {
    const l = shapeLane; if (!song || !data.lanes.includes(l) || !l.id) { $('stShape').hidePopover(); return; }
    const D = song.duration, whole = $('shSec').value === 'song', a = whole ? 0 : clamp(+$('shFrom').value, 0, D), b = whole ? D : clamp(+$('shTo').value, 0, D);
    if (!(b - a >= 0.05)) { shapeUI('The section must end after it starts.'); return; }
    const f = $('shSrc').value, self = f === 'self', sm = +$('shSm').value, inv = $('shInv').checked, from = self ? l : f.startsWith('lane') ? data.lanes[+f.slice(4)] : null;
    if (self && !sm && !inv) { shapeUI('Set Smooth or Flip, or pick another source.'); return; }
    const [lo0, hi0] = range(l), lo = self || $('shLo').value === '' ? lo0 : clamp(+$('shLo').value, lo0, hi0), hi = self || $('shHi').value === '' ? hi0 : clamp(+$('shHi').value, lo0, hi0);
    if (!(lo < hi)) { shapeUI('The first value must be below the second, within the lane\'s bounds.'); return; }
    if (touch.has(l.id)) commit(l.id, touch.get(l.id));
    let pts;   // the shape, 0–1
    if (from && !from.src && !from.pts.length) { shapeUI(self ? 'This lane has no points yet.' : 'That lane has no points yet.'); return; }
    if (from && from.src && !musicCurve(from)) { shapeUI('The song is still being analysed.'); return; }
    if (from && !from.src && !sm) {
      const [p, q] = range(from), k = 1 / ((q - p) || 1); pts = (whole ? from.pts : part(from.pts, a, b)).map((x) => mapPoint(x, k, -p * k));
    } else {
      let arr;
      if (from) {
        const [p, q] = range(from), raw = Float32Array.from({ length: Math.floor(D * FR) + 1 }, (_, i) => (laneAt(from, i / FR) - p) / ((q - p) || 1)), flat = smoothArr(raw, sm);
        // smoothing part of this lane: ease in from the ends of the section, so it still joins the rest
        const ease = clamp(sm, 0.1, (b - a) / 4), w = (t) => (self ? clamp(Math.min(a > 0 ? (t - a) / ease : 1, b < D ? (b - t) / ease : 1), 0, 1) : 1);
        arr = raw.map((v, i) => v + (flat[i] - v) * w(i / FR));
      } else arr = musicCurve({ src: { f, sm, inv: false } });
      if (!arr) { shapeUI('The song is still being analysed.'); return; }
      pts = wavePoints(arr, a, b);
      if (from) for (const t of new Set<number>(from.pts.map((x) => x.t))) if (t > a && t < b) split(pts, t);   // the lane's points stay, on the new curve
    }
    if (!whole && l.src && !bake(l)) { shapeUI('The song is still being analysed.'); return; }
    pts = pts.map((x) => mapPoint(x, inv ? lo - hi : hi - lo, inv ? hi : lo));
    if (whole) { l.pts = pts; l.src = null; l.mc = null; l.w = null; l.held = false; } else put(l, pts, a, b);
    sel = null;
    $('stShape').hidePopover(); save(); build();
  }
  function wavePoints(arr, a, b) {   // a sampled curve as one segment with a point at each end
    const w = { ...makeWave(arr, a, b), m: 0, k: 1 };
    return [{ t: a, v: waveAt(w, w.a), c: 0, w }, { t: b, v: waveAt(w, w.b), c: 0 }];
  }
  function bake(l) {   // a lane that follows the music becomes ordinary points
    if (!param(l.id) || !musicCurve(l)) return false;
    const [lo, hi] = range(l), k = (hi - lo) || 1, arr = Float32Array.from({ length: Math.floor(song.duration * FR) + 1 }, (_, i) => (laneAt(l, i / FR) - lo) / k);
    l.pts = wavePoints(arr, 0, song.duration).map((p) => mapPoint(p, k, lo)); l.src = null; l.mc = null; l.w = null;
    return true;
  }
  function gridUI() {
    const G = grid(), b = $('stBpm');
    if (document.activeElement !== b) b.value = G ? G.bpm.toFixed(2) : '';
    b.placeholder = scan ? '…' : '—';
    for (const id of ['stBpm', 'stTap', 'stNudgeL', 'stNudgeR']) $(id).disabled = !song;
    $('stFillToggle').disabled = !song;
    $('stFill').disabled = !song || !!scan || ($('stFillStep').value === 'auto' ? !found : !G);
    $('stOffset').disabled = $('stOffsetMs').disabled = !G;
    $('stOffset').max = G ? Math.ceil(240000 / G.bpm) - 1 : 2000;
    $('stOffset').value = G ? Math.round(G.t0 * 1000) : 0;
    $('stOffsetMs').value = G ? Math.round(G.t0 * 1000) : '';
    $('stGridAuto').hidden = !data.grid;
    $('stBpm').title = data.grid ? 'Tempo (set by hand)' : 'Tempo (estimated from the kicks; type to change)';
    $('stSnap').value = String(snap);
  }
  function build() {
    if (!box) return;
    $('stKickInfo').textContent = scan ? `Analysing… ${Math.round(100 * scan.done)}%` : '';
    $('stUseKicks').checked = data.useKicks;
    $('stEditKick').disabled = !song;
    if (!song && !$('ke').hidden) $('stEditKick').click();
    bank.render(); editor.refresh();
    const held = data.lanes.filter((l) => l.held).length;
    $('stBackAll').hidden = !held; $('stBackAll').textContent = held > 1 ? `Back to lanes (${held})` : 'Back to lanes';
    gridUI();
    $('stWelcome').hidden = !!song;
    rows.hidden = !song;
    const ps = params(), add = $('stAdd'); add.disabled = !song;
    const top = rows.scrollTop;   // the list is short for a moment, which would scroll it up
    rows.querySelectorAll('.st-row[data-lane]').forEach((r) => r.remove());
    data.lanes.forEach((l, i) => rows.insertBefore(laneRow(l, i, ps), add));
    rows.scrollTop = top;
    $('stEmpty').hidden = !song || data.lanes.some((l) => l.id);
    histUI();
    draw();
  }

  // ---- drawing ----
  // Keep CSS height independent of the pixel buffer on high-DPI displays.
  function fit(cv) {
    const d = Math.min(2, devicePixelRatio || 1), w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) { cv.width = Math.round(w * d); cv.height = Math.round(h * d); }
    const g = cv.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
    return { g, w, h };
  }
  // Beat grid lines (bars brighter); when beats get closer than 7 px only bars, then every 2nd, 4th… bar.
  function gridLines(g, w, h, labels) {
    if (!(w > 0 && view.t1 > view.t0)) return false;
    const G = song && grid(); if (!G) return false;
    const P = 60 / G.bpm, pxb = P * w / (view.t1 - view.t0);
    if (!(pxb > 0 && Number.isFinite(pxb))) return false;
    const unit = pxb >= 7 ? 1 : 4 * Math.pow(2, Math.max(0, Math.ceil(Math.log2(7 / (4 * pxb)))));
    const first = Math.ceil((view.t0 - G.t0) / P / unit);
    g.lineWidth = 1; g.font = '10px Consolas,monospace';
    // Grid lines are at least seven pixels apart. Bound work even with a malformed grid.
    for (let i = 0; i <= Math.ceil(w / 7); i++) {
      const k = (first + i) * unit;
      const t = G.t0 + k * P; if (t > view.t1) break;
      const bar = ((k % 4) + 4) % 4 === 0, x = Math.round(X(t, w)) + 0.5;
      g.strokeStyle = bar ? 'rgba(191,167,233,.23)' : 'rgba(255,255,255,.06)';
      g.beginPath(); g.moveTo(x, labels ? 12 : 0); g.lineTo(x, h); g.stroke();
      if (labels && bar && 4 * pxb >= 34 * unit / 4) { g.fillStyle = 'rgba(208,189,246,.85)'; g.fillText(String(k / 4 + 1), x + 3, h - 3); }
    }
    return true;
  }
  function ticks(g, w, h, label) {
    if (!label && gridLines(g, w, h, false)) return;
    const span = view.t1 - view.t0, steps = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
    const st = steps.find((s) => s * w / span >= 70) || 600;
    g.strokeStyle = 'rgba(255,255,255,.07)'; g.fillStyle = '#bab9c3'; g.font = '10px Consolas,monospace'; g.lineWidth = 1;
    for (let t = Math.ceil(view.t0 / st) * st; t <= view.t1; t += st) {
      const x = Math.round(X(t, w)) + 0.5; g.beginPath(); g.moveTo(x, label ? 12 : 0); g.lineTo(x, label ? 12 : h); g.stroke();
      if (label) g.fillText(st < 1 ? t.toFixed(st < 0.1 ? 2 : 1) + ' s' : fmtT(t), x + 3, 10);
    }
    if (label && !gridLines(g, w, h, true)) for (let t = Math.ceil(view.t0 / st) * st; t <= view.t1; t += st) {
      const x = Math.round(X(t, w)) + 0.5; g.strokeStyle = 'rgba(255,255,255,.07)'; g.beginPath(); g.moveTo(x, 12); g.lineTo(x, h); g.stroke();
    }
  }
  function playhead(g, w, h) { const x = X(audio.time, w); if (x >= 0 && x <= w) { g.fillStyle = '#fff'; g.fillRect(Math.round(x) - 1, 0, 2, h); } }
  let wcache = null, wkey = '';   // the ruler without the playhead, redrawn only when the view changes
  function drawRuler() {
    const cv = $('stRuler'), { g, w, h } = fit(cv), G = song && grid();
    const k = [view.t0, view.t1, cv.width, cv.height, !!peaks, song && audio.name, G ? G.bpm + ',' + G.t0 : ''].join();
    if (k !== wkey) {
      wkey = k; wcache = wcache || document.createElement('canvas');
      wcache.width = cv.width; wcache.height = cv.height;
      const c = wcache.getContext('2d'); c.setTransform(cv.width / w, 0, 0, cv.width / w, 0, 0); c.clearRect(0, 0, w, h);
      paintRuler(c, w, h);
    }
    g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(wcache, 0, 0); g.restore();
    const c = song && hooks.clip?.range();   // the stretch a clip exports (src/clip.ts)
    if (c) {
      const a = X(c[0], w), b = X(c[1], w);
      g.fillStyle = 'rgba(8,9,11,.62)'; g.fillRect(0, 0, a, h); g.fillRect(b, 0, w - b, h);
      g.fillStyle = '#ffd678'; g.fillRect(a - 1, 0, 2, h); g.fillRect(b - 1, 0, 2, h);
    }
    if (song) playhead(g, w, h);
  }
  function paintRuler(g, w, h) {
    ticks(g, w, h, true);
    if (!song) return;
    const mid = 12 + (h - 12) / 2, amp = (h - 14) / 2, n = song.length, sr = song.sampleRate;
    g.fillStyle = 'rgba(193,197,202,.62)';
    const spp = (view.t1 - view.t0) * sr / w;   // samples per pixel
    if (spp >= 600 && !peaks) return;            // zoomed out: wait for the scan's peaks
    if (spp < 600) {   // close in: straight from the samples (mono mix)
      const chs = Array.from({ length: song.numberOfChannels }, (_, c) => song.getChannelData(c));
      for (let x = 0; x < w; x++) {
        const a = Math.max(0, Math.floor(T(x, w) * sr)), b = Math.min(n, Math.ceil(T(x + 1, w) * sr)), st = Math.max(1, Math.floor((b - a) / 300));
        let m = 0; for (let i = a; i < b; i += st) { let s = 0; for (const d of chs) s += d[i]; m = Math.max(m, Math.abs(s / chs.length)); }
        if (m) g.fillRect(x, mid - m * amp, 1, Math.max(1, 2 * m * amp));
      }
    } else {
      let top = 0; for (let i = 0; i < peaks.length; i++) if (peaks[i] > top) top = peaks[i];
      const sc = 1 / Math.max(1e-4, top);
      for (let x = 0; x < w; x++) {
        const a = Math.max(0, Math.floor(T(x, w) * binHz)), b = Math.min(peaks.length, Math.ceil(T(x + 1, w) * binHz));
        let m = 0; for (let i = a; i < b; i++) if (peaks[i] > m) m = peaks[i];
        m *= sc; if (m) g.fillRect(x, mid - m * amp, 1, Math.max(1, 2 * m * amp));
      }
    }
  }
  function drawKicks() {
    const { g, w, h } = fit($('stKicks'));
    ticks(g, w, h, false);
    const ks = heard();
    if (scan) { g.fillStyle = 'rgba(255,214,120,.25)'; g.fillRect(0, h - 3, w * scan.done, 3); }
    if (ks) {
      g.save();
      g.globalAlpha = data.useKicks ? 1 : .4;
      for (const k of ks) {
        const [on,rk] = k;
        const x = X(on, w); if (x < -3 || x > w + 3) continue;
        const bh = (h - 8) * strength(rk) / 3;
        const chosen = bank.selected.has(k);
        g.fillStyle = data.bank.types[slots[slotOf(data.bank,k)]].color;
        g.fillRect(Math.round(x) - (chosen ? 2 : 1), h - 4 - bh, chosen ? 4 : 2, bh);
        if (k[3]?.length) { g.fillStyle = '#fff'; g.fillRect(Math.round(x)-2,h-8-bh,4,3); }
        if (chosen) { g.fillStyle = '#fff'; g.fillRect(Math.round(x)-3, h-4, 6, 3); }
      }
      g.restore();
    }
    playhead(g, w, h);
  }
  function drawLane(r) {
    const l = data.lanes[+r.dataset.lane], e = l && $(l.id), cv = r.querySelector('canvas');
    if (!l) return;
    if (!e) {
      const { g, w, h } = fit(cv); ticks(g, w, h, false);
      g.fillStyle = 'rgba(255,255,255,.35)'; g.font = '11px system-ui,sans-serif'; g.fillText('Choose a parameter for this lane', 8, h / 2 + 4);
      playhead(g, w, h); return;
    }
    const { g, w, h } = fit(cv), [lo, hi] = range(l), P = 6, col = COLORS[l.col % COLORS.length];
    const Y = (v) => P + (1 - (v - lo) / ((hi - lo) || 1)) * (h - 2 * P);
    const alpha = l.on && !l.held ? 1 : 0.4;
    ticks(g, w, h, false);
    const modded = drawMod(l, g, w, Y, alpha, col);   // the result; the lane itself is then its base, faint
    g.globalAlpha = alpha;
    const ready = !l.src || musicCurve(l);
    if (!ready) {
      const busy = l.src.f === 'kick' ? scan : fscan;
      g.fillStyle = 'rgba(255,255,255,.45)'; g.font = '11px system-ui,sans-serif';
      g.fillText(busy ? `Analysing the song… ${Math.round(100 * busy.done)}%` : 'Audio analysis unavailable', 8, h / 2 + 4);
    }
    else if (l.src || l.pts.length) {
      if (l.src) {   // the music alone, faint and dashed; the result (music + your points) solid
        g.beginPath();
        for (let x = 0; x <= w; x += 2) { const y = Y(clamp(baseAt(l, T(x, w)), lo, hi)); x ? g.lineTo(x, y) : g.moveTo(x, y); }
        g.setLineDash([3, 3]); g.strokeStyle = col; g.lineWidth = 1; g.globalAlpha = alpha * 0.5; g.stroke(); g.setLineDash([]); g.globalAlpha = alpha;
      }
      g.beginPath();
      if (l.src) for (let x = 0; x <= w; x += 2) { const y = Y(laneAt(l, T(x, w))); x ? g.lineTo(x, y) : g.moveTo(x, y); }
      else for (let x = 0; x <= w; x++) {   // where a pixel holds more than its ends show, its lowest and highest value too
        const t = T(x, w), u = T(x + 1, w), v = curveAt(l.pts, t), y = Y(clamp(v, lo, hi)); x ? g.lineTo(x, y) : g.moveTo(x, y);
        const [p, q] = extent(l.pts, t, u); if (q - p > Math.abs(curveAt(l.pts, u) - v) + 1e-9) { g.lineTo(x + 0.5, Y(clamp(p, lo, hi))); g.lineTo(x + 0.5, Y(clamp(q, lo, hi))); }
      }
      g.strokeStyle = col; g.lineWidth = modded ? 1 : 2; if (modded) { g.setLineDash([3, 3]); g.globalAlpha = alpha * 0.6; }
      g.stroke(); g.setLineDash([]);
      if (!modded) { g.lineTo(w, h); g.lineTo(0, h); g.closePath(); g.globalAlpha = alpha * 0.15; g.fillStyle = col; g.fill(); }
      g.globalAlpha = alpha;
      const picked = group(l), on = new Set(picked || (sel?.l === l ? [sel.p] : []));
      const b = picked && rangeBox(l, w, h);
      if (b) {
        g.fillStyle = 'rgba(255,255,255,.1)'; g.fillRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
        g.strokeStyle = 'rgba(255,255,255,.55)'; g.lineWidth = 1; g.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
      }
      const vis = l.pts.filter((p) => { const x = X(p.t, w); return x >= -6 && x <= w + 6; });
      for (const p of vis.length <= 300 ? [...vis.filter((q) => !on.has(q)), ...vis.filter((q) => on.has(q))] : []) {   // selected ones on top
        g.beginPath(); g.arc(X(p.t, w), Y(dotAt(l, p)), on.has(p) ? 6 : 4.5, 0, 7);
        g.fillStyle = on.has(p) ? '#fff' : '#10141c'; g.fill(); g.lineWidth = 2; g.strokeStyle = col; g.stroke();
      }
    } else if (!modded) { g.fillStyle = 'rgba(255,255,255,.45)'; g.font = '11px system-ui,sans-serif'; g.fillText('Click to add points', 8, h / 2 + 4); }
    g.globalAlpha = 1;
    if (touch.has(l.id)) { g.fillStyle = '#e74c3c'; g.beginPath(); g.arc(w - 10, 10, 5, 0, 7); g.fill(); }   // recording
    playhead(g, w, h);
    placePoint(r, l, w, h, Y);
  }
  function draw() {
    // H and VJ hide Studio via CSS, leaving it open with zero-width canvases.
    if (!open || !$('stRuler').clientWidth) return;
    if (!$('ke').hidden) {
      const hit = kickAtTime(data.bank, heard() || [], audio.time);
      const route = editor.current();
      const matching = hit.slot === bank.editing && sections.matches(hit);
      const applied = matching && (!route || hit.routes.includes(route) && route.on);
      const playing = hooks.custom && (audio.playing || offline.on);
      editor.draw(preview ? preview.age : playing && applied ? hit.age : Infinity);
      if (route) {
        const meter = $('keValue'), reading = hooks.monitor === route.id && hooks.reading;
        const unit = ['spin','geoSpeed'].includes(route.id) ? '°/s' : ['twist','rotate','hue','geoRoll','geoTravel','geoFov','geoTilt','geoLookX','geoLookY'].includes(route.id) ? '°' : '';
        const fmt = n => (unit ? n.toFixed(1) : String(+n.toPrecision(4))) + unit;
        // what the parameter is now, where its slider is, and why this curve may not be what moves it
        const why = preview ? 'testing' : reading && route.mode === 'multiply' && !reading.base ? 'the slider is at 0, so Multiply does nothing: use Target'
          : playing && !route.on ? '' : playing && !matching ? 'set by another kick type or section' : playing && hit.intensity === 0 ? 'intensity is 0%' : '';
        const value = !preview && !playing ? '' : [targets[route.id].name + ': ' + (reading ? 'now ' + fmt(reading.result) + (route.id === 'spin' ? '' : ' (slider at ' + fmt(reading.base) + ')') : 'not used in this mode'), why].filter(Boolean).join(' · ');
        if (meter.textContent !== value) meter.textContent = value;
      }
      const label = $('kbPlaying'), type = data.bank.types[slots[hit.slot]];
      const text = Number.isFinite(hit.age) ? 'Last kick · '+type.name+(hit.region ? ' / '+hit.region.name : '') : '';
      if (label.textContent !== text) label.textContent = text;
      label.style.color = type.color;
    }
    const clock = $('stClock'), t = audio.time;
    const time = fmtT(t) + '.' + String(Math.floor(t * 100) % 100).padStart(2,'0');
    if(clock.textContent !== time)clock.textContent=time;
    drawRuler(); sections.draw(); drawKicks(); rows.querySelectorAll('.st-row[data-lane]').forEach(drawLane);
  }
  let frameId = 0;
  function frame() {
    if (!open) return;
    check();
    if (song && audio.playing && follow && !lDrag && !kDrag && !sections.dragging) {   // keep the playhead in view
      const t = audio.time, s = view.t1 - view.t0;
      if (t > view.t1 - 0.02 * s || t < view.t0) { view.t0 = clamp(t - 0.05 * s, 0, Math.max(0, song.duration - s)); view.t1 = view.t0 + s; }
    }
    if (scan && $('stKickInfo')) $('stKickInfo').textContent = `Analysing… ${Math.round(100 * scan.done)}%`;
    if (order?.on) {   // near an edge: scroll the lanes along
      const b = rows.getBoundingClientRect();
      rows.scrollTop += order.y < b.top + 24 ? -8 : order.y > b.bottom - 24 ? 8 : 0; markOrder();
    }
    draw();
    frameId = requestAnimationFrame(frame);
  }

  // ---- view: Ctrl/Cmd+wheel (a trackpad pinch arrives as one) zooms around the pointer, Shift+wheel or a
  // horizontal swipe pans, and a plain wheel is left to the browser, which scrolls the lanes ----
  function wheel(ev) {
    const zooming = ev.ctrlKey || ev.metaKey;
    if (!zooming && !ev.shiftKey && Math.abs(ev.deltaX) <= Math.abs(ev.deltaY)) return;
    ev.preventDefault();
    if (!song) return;
    const w = ev.currentTarget.clientWidth, x = px(ev), D = song.duration, s = view.t1 - view.t0;
    if (!zooming) {
      const d = (ev.deltaX || ev.deltaY) / w * s;   // some browsers already turn Shift+wheel into deltaX
      view.t0 = clamp(view.t0 + d, 0, D - s); view.t1 = view.t0 + s;
    } else {
      const tc = T(x, w), f = Math.exp(ev.deltaY * 0.0015), ns = clamp(s * f, 0.5, D);
      view.t0 = clamp(tc - (tc - view.t0) * ns / s, 0, D - ns); view.t1 = view.t0 + ns;
    }
    follow = false; draw();
  }
  function zoom(f) {
    if (!song) return;
    const D = song.duration, s = view.t1 - view.t0, ns = clamp(s * f, 0.5, D), c = audio.time;
    view.t0 = clamp(c - ns / 2, 0, D - ns); view.t1 = view.t0 + ns; follow = true; draw();
  }
  function seek(t) {
    if (!song) return;
    t = clamp(t, 0, song.duration); prevT = null;
    if (audio.playing) audio.play(t); else audio.offset = t;
    waveform.progress(t / song.duration); follow = true; draw();
  }

  // ---- kick editing: click adds, drag moves (sideways: time, up/down: strength), double-click deletes ----
  let kDrag = null;
  function editKicks() {
    if (!data.kicks) {
      data.kicks = (found || []).map(k => k.slice());
      bank.remap(found || [], data.kicks);
    }
    return data.kicks;
  }
  // copy and paste: times from the first copied kick, with strength, type and own settings
  let kclip = null, lastClip = '', lastUsed = 'lane';   // where the pointer was used last (a lane, the kicks or one kick's envelope), so Ctrl+C means its selection
  function copyKicks() {
    const ks = (kicks() || []).filter((k) => bank.selected.has(k)); if (!ks.length) return false;
    kclip = ks.map((k) => ({ t: k[0] - ks[0][0], rk: k[1], slot: slotOf(data.bank, k), own: k[3]?.length ? structuredClone(k[3]) : null })); lastClip = 'kicks';
    say(`Copied ${ks.length} kick${ks.length > 1 ? 's' : ''}. Move the playhead and press Ctrl+V, or right-click the kick lane.`);
    return true;
  }
  function pasteKicks(t) {   // replaces the kicks over the time it covers, so the spacing is the copied one
    if (!kclip || !song || scan) return;
    const add = kclip.filter((q) => t + q.t < song.duration).map((q) => [t + q.t, q.rk, q.slot, ...(q.own ? [structuredClone(q.own)] : [])]); if (!add.length) return;
    for (const k of add) k[2] = slotOf(data.bank, k);   // a type that is gone: the first one
    const G = grid(); if (G) data.grid = { ...G };   // as in Fill kicks: the new pattern does not move the grid
    const old = editKicks(), end = add[add.length - 1][0], keep = old.filter((k) => k[0] < t - 0.03 || k[0] > end + 0.03);
    data.kicks = keep.concat(add).sort((a, b) => a[0] - b[0]);
    bank.pick(add); lastUsed = 'kicks'; kver++; prevT = null; save(); build();
    const gone = old.length - keep.length, cut = kclip.length - add.length;
    say(`Pasted ${add.length} kick${add.length > 1 ? 's' : ''}${gone ? `, replacing ${gone}` : ''}.${cut ? ` ${cut} would be past the end of the song.` : ''}`);
  }
  function kickAt(cv, x) {
    const ks = kicks(); if (!ks) return null;
    let best = null, bd = 6;
    for (const k of ks) { const d = Math.abs(X(k[0], cv.clientWidth) - x); if (d < bd) { bd = d; best = k; } }
    return best;
  }
  const rkFor = (y, h) => KICK.rise + 6 * (clamp((h - 4 - y) / (h - 8) * 3, 1, 3) - 1);
  function kickInput(cv) {
    cv.addEventListener('pointerdown', (ev) => {
      if (!song || scan || ev.button !== 0) return;
      capture(cv, ev); lastUsed = 'kicks';
      const w = cv.clientWidth, h = cv.clientHeight;
      let k = kickAt(cv, px(ev));
      const added = !k;
      if (!k) {
        if (ev.shiftKey || ev.ctrlKey || ev.metaKey) return;
        const ks = editKicks();
        const rks = ks.map((q) => q[1]).sort((a, b) => a - b), med = rks.length ? rks[rks.length >> 1] : KICK.rise + 6;
        k = [snapT(clamp(T(px(ev), w), 0, song.duration), ev), med, bank.editing]; ks.push(k); ks.sort((a, b) => a[0] - b[0]);
      }
      bank.select(k, ev);
      if (ev.shiftKey || ev.ctrlKey || ev.metaKey) return;
      kDrag = { k, added, x0: px(ev), y0: py(ev), t0: k[0], moved: false, h };
      draw();
    });
    cv.addEventListener('pointermove', (ev) => {
      if (!kDrag) return;
      const w = cv.clientWidth, dx = px(ev) - kDrag.x0, dy = py(ev) - kDrag.y0;
      if (!kDrag.moved && Math.hypot(dx, dy) < 3) return;
      if (!kDrag.moved && !data.kicks) {
        const i = kicks().indexOf(kDrag.k);
        kDrag.k = editKicks()[i];
      }
      kDrag.moved = true;
      kDrag.k[0] = snapT(clamp(kDrag.t0 + dx / w * (view.t1 - view.t0), 0, song.duration), ev);
      if (Math.abs(dy) > 4) kDrag.k[1] = rkFor(py(ev), kDrag.h);
      data.kicks.sort((a,b) => a[0]-b[0]);
      draw();
    });
    const end = () => {
      if (!kDrag) return;
      const changed = kDrag.moved || kDrag.added; kDrag = null;
      if (changed) { kver++; save(); build(); }
    };
    cv.addEventListener('contextmenu', ev => {
      ev.preventDefault();
      if (!song || scan) return;
      const k = kickAt(cv, px(ev)), t = k ? k[0] : snapT(clamp(T(px(ev), cv.clientWidth), 0, song.duration), ev); lastUsed = 'kicks';
      bank.context(k, ev, [['Copy', copyKicks, !k && !bank.selected.size, 'Ctrl+C'], ['Paste here', () => pasteKicks(t), !kclip, 'Ctrl+V']]);
    });
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    cv.addEventListener('dblclick', (ev) => {
      if (!song || scan) return;
      const k = kickAt(cv, px(ev)); if (!k) return;
      const i = kicks().indexOf(k);
      editKicks().splice(i,1); bank.clear();
      kver++; save(); build();
    });
    cv.addEventListener('wheel', wheel, { passive: false });
  }

  // ---- lane editing: click adds, drag moves, double-click deletes, Alt/Shift-drag a segment curves it.
  // On a music lane the points hold an offset: a click puts a handle on the curve, dragging pushes it. ----
  let lDrag = null;
  // The box around a selected range, and the part of it under the pointer: x, y = -1, 0, 1 (0, 0: inside). Its edges stretch the range.
  function rangeBox(l, w, h) {
    const g = group(l); if (!g) return null;
    const [lo, hi] = range(l), ys = (l.src ? g.map((p) => laneAt(l, p.t)) : extent(g, g[0].t, g[g.length - 1].t).map((v) => clamp(v, lo, hi))).map((v) => 6 + (1 - (v - lo) / ((hi - lo) || 1)) * (h - 12)), a = X(g[0].t, w), b = X(g[g.length - 1].t, w), top = Math.min(...ys), low = Math.max(...ys);
    return { x0: a < -1 ? a - 7 : Math.max(1, a - 7), x1: b > w + 1 ? b + 7 : Math.min(w - 1, b + 7), y0: Math.max(1, top - 7), y1: Math.min(h - 1, low + 7), wide: b > a, tall: !l.src && low - top > 0.5 };
  }
  function boxPart(l, x, y, w, h) {
    const b = rangeBox(l, w, h), n = 4;
    if (!b || x < b.x0 - n || x > b.x1 + n || y < b.y0 - n || y > b.y1 + n) return null;
    return { x: !b.wide ? 0 : x <= b.x0 + n ? -1 : x >= b.x1 - n ? 1 : 0, y: !b.tall ? 0 : y <= b.y0 + n ? 1 : y >= b.y1 - n ? -1 : 0 };
  }
  function laneInput(cv, l, e) {
    const P = 6;
    const val = (y, h) => { const [lo, hi] = range(l); return clamp(lo + (1 - (y - P) / (h - 2 * P)) * (hi - lo), lo, hi); };
    const hit = (x, y, w, h) => {   // where two points sit on top of each other, a selected one wins
      const [lo, hi] = range(l), near = l.pts.filter((p) => Math.hypot(X(p.t, w) - x, P + (1 - (dotAt(l, p) - lo) / ((hi - lo) || 1)) * (h - 2 * P) - y) < 8), g = group(l);
      return near.find((p) => g ? g.includes(p) : p === sel?.p) || near[0];
    };
    cv.addEventListener('pointerdown', (ev) => {
      if (!song || ev.button !== 0 || (l.src && !musicCurve(l))) return;
      lastUsed = 'lane'; editor.graph.clear();
      capture(cv, ev);
      const w = cv.clientWidth, h = cv.clientHeight, x = px(ev), y = py(ev);
      const pick = ev.ctrlKey || ev.metaKey, bend = !pick && (ev.shiftKey || ev.altKey), z = !pick && !ev.altKey && boxPart(l, x, y, w, h), edge = z && (z.x || z.y);
      let p = edge ? null : hit(x, y, w, h), fresh = false;
      if (!p && bend && !z) {   // drag to bend the segment; an audio one turns into a line first
        const t = T(x, w), i = l.pts.findIndex((a, j) => j < l.pts.length - 1 && t >= a.t && t <= l.pts[j + 1].t), a = l.pts[i];
        if (!a) return;
        straighten(a); l.w = null; lDrag = { seg: a, x0: x, y0: y, c0: a.c || 0, up: l.pts[i + 1].v > a.v }; draw(); return;
      }
      if (!p && !z) {   // a new point goes on the curve, whose shape stays
        const t = snapT(clamp(T(x, w), 0, song.duration), ev), n = l.pts.length;
        if (n || l.src) p = split(l.pts, t); else l.pts.push(p = { t, v: val(y, h), c: 0 });
        fresh = l.pts.length > n;
      }
      const anchor = pick && sel?.l === l && l.pts.includes(sel.p) ? sel.p : null;
      if (p && anchor && anchor !== p) sel = { l, p: anchor, q: p };   // everything between the two
      const g = group(l);
      if (g && (p ? g.includes(p) && !fresh || pick : z)) {
        const i = l.pts.indexOf(g[0]), j = l.pts.indexOf(g[g.length - 1]), same = (a, b) => (a && Math.abs(a.t - b.t) < 1e-3 ? a : null);
        const L = same(l.pts[i - 1], g[0]), R = same(l.pts[j + 1], g[g.length - 1]);   // the other side of a jump goes along
        const A = l.pts[i - (L ? 2 : 1)], B = l.pts[j + (R ? 2 : 1)];
        lDrag = { g: g.map((q) => ({ q, t: q.t, v: q.v, w: q.w })), z: edge ? z : null, L, R, A, B, Aw: A?.w, Rw: R?.w, ext: l.src ? null : extent(g, g[0].t, g[g.length - 1].t),
          p, x0: x, y0: y, keep: pick || edge || bend && !p, flat: bend && !p && !edge ? T(x, w) : null, pts: l.pts, base: l.pts.map((q) => ({ ...q })), t0: A?.t ?? 0, t1: B?.t ?? song.duration };
        l.held = false; l.w = null; draw(); return;
      }
      lDrag = { p, base: l.pts.map((q) => ({ ...q })), n: l.pts.indexOf(p), t0: p.t, v0: p.v, x0: x, y0: y, off: !fresh && sel?.p === p && !sel.q }; sel = { l, p }; l.held = false; l.w = null;
      draw();
    });
    cv.addEventListener('pointermove', (ev) => {
      const w = cv.clientWidth, h = cv.clientHeight;
      if (!lDrag) {
        const x = px(ev), y = py(ev), z = !ev.altKey && !ev.ctrlKey && !ev.metaKey && boxPart(l, x, y, w, h);
        cv.style.cursor = !z ? (ev.shiftKey && hit(x, y, w, h) ? 'ew-resize' : '') : z.x && z.y ? (z.x === z.y ? 'nesw-resize' : 'nwse-resize') : z.x ? 'ew-resize' : z.y ? 'ns-resize' : ev.shiftKey ? 'copy' : 'move'; return;
      }
      // a click only selects; sideways moves keep the value until the pointer also leaves its height
      const dx = px(ev) - lDrag.x0, dy = py(ev) - lDrag.y0;
      if (!lDrag.moved && Math.hypot(dx, dy) < 3) return;
      lDrag.moved = true;
      if (lDrag.seg) { lDrag.seg.c = clamp(lDrag.c0 + dy / 60 * (lDrag.up ? 1 : -1), -0.95, 0.95); draw(); return; }
      lDrag.up ||= Math.abs(dy) > 4;
      if (lDrag.g) {   // a range moves or stretches as one, between the points beside it and within the lane's bounds
        // worked out from the points at the start each time, so Shift can be pressed or released midway
        const { g, z, L, R, A, B, Aw, Rw, base } = lDrag, over = ev.shiftKey, t0 = over ? 0 : lDrag.t0, t1 = over ? song.duration : lDrag.t1, a = g[0], b = g[g.length - 1], [lo, hi] = range(l), [v0, v1] = lDrag.ext || [0, 0];
        const dT = dx / w * (view.t1 - view.t0), dV = -dy / (h - 2 * P) * (hi - lo);
        let ft = (t) => t, fv = (v) => v;
        if (z) {
          const [tf, te] = z.x > 0 ? [a.t, b.t] : [b.t, a.t], [vf, ve] = z.y > 0 ? [v0, v1] : [v1, v0];
          if (z.x) ft = stretch(tf, te, snapT(te + dT, ev), t0, t1, 0.02);
          if (z.y) fv = stretch(vf, ve, ve + dV, Math.min(lo, v0), Math.max(hi, v1), 2 / (h - 2 * P) * (hi - lo));
        } else {
          lDrag.side ||= Math.abs(dx) > 4;
          const at = lDrag.p ? g.find((o) => o.q === lDrag.p).t : a.t;
          const dt = lDrag.side ? clamp(snapT(at + dT, ev) - at, t0 - a.t, t1 - b.t) : 0;
          const dv = !lDrag.up ? 0 : l.src ? dV : clamp(dV, Math.min(0, lo - v0), Math.max(0, hi - v1));
          ft = (t) => t + dt; fv = (v) => v + dv;
        }
        const m = fv(0), k = fv(1) - m;
        if (over) {   // with Shift: as if copied and pasted there, so the curve outside the section stays
          const pts = g.map((o) => ({ ...mapPoint(base[lDrag.pts.indexOf(o.q)], k, m), t: clamp(ft(o.t), t0, t1) })), q = pts[pts.length - 1];
          l.pts = join(base, pts, pts[0].t, q.t, 1e-5 * (hi - lo), song.duration); sel = { l, p: pts[0], q }; l.w = null; draw(); return;
        }
        l.pts = lDrag.pts; l.pts.forEach((q, i) => { delete q.w; Object.assign(q, base[i]); }); sel = { l, p: a.q, q: b.q };
        for (const o of g) { o.q.t = clamp(ft(o.t), t0, t1); o.q.v = fv(o.v); if (o !== b && o.w) o.q.w = mapPoint(o, k, m).w; }
        // the audio beside a jump stays where it is, cut shorter or longer; beside an ordinary end it becomes a line
        if (L) {
          L.t = a.q.t;
          if (Aw && a.t > A.t) { A.w = { ...Aw, b: Aw.b + (a.q.t - a.t) * (Aw.b - Aw.a) / (a.t - A.t) }; L.v = waveAt(A.w, A.w.b); }
        } else straighten(A);
        if (R) {
          R.t = b.q.t;
          if (Rw && B && B.t > b.t) { R.w = { ...Rw, a: Rw.a + (b.q.t - b.t) * (Rw.b - Rw.a) / (B.t - b.t) }; R.v = waveAt(R.w, R.w.a); }
        } else straighten(b.q);
        draw(); return;
      }
      // one point, from where the drag began: with Shift it slides along the curve, whose shape stays
      const i = lDrag.n, to = snapT(lDrag.t0 + dx / w * (view.t1 - view.t0), ev);
      if (ev.shiftKey) { const o = slide(lDrag.base, i, to, song.duration); l.pts = o.q; sel = { l, p: o.p }; l.w = null; draw(); return; }
      l.pts = lDrag.base.map((q) => ({ ...q })); lDrag.p = l.pts[i]; sel = { l, p: lDrag.p };
      const lo = i > 0 ? l.pts[i - 1].t : 0, hi = i < l.pts.length - 1 ? l.pts[i + 1].t : song.duration;
      straighten(lDrag.p); straighten(l.pts[i - 1]);   // audio beside a moved point becomes a line
      const [v0, v1] = range(l), dv = -dy / (h - 2 * P) * (v1 - v0);
      lDrag.p.t = clamp(to, lo, hi);
      if (lDrag.up) lDrag.p.v = l.src ? lDrag.v0 + dv : clamp(lDrag.v0 + dv, v0, v1);
      draw();
    });
    const end = () => {
      if (!lDrag) return;
      const d = lDrag; lDrag = null;
      if (!d.moved && d.flat != null) { straighten(l.pts[segAt(l.pts, d.flat)]); l.w = null; }   // Shift+click on audio inside the box
      if (!d.moved && (d.off || d.g && !d.keep)) sel = d.g && d.p ? { l, p: d.p } : null;   // a click on the selected point or range
      save(); draw();
    };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    cv.addEventListener('contextmenu', (ev) => {
      ev.preventDefault(); if (!song || lDrag) return;
      const w = cv.clientWidth, h = cv.clientHeight, x = px(ev), y = py(ev), p = hit(x, y, w, h), g = group(l);
      if (g && (p ? g.includes(p) : boxPart(l, x, y, w, h))) laneMenu(ev, l, g[0].t);
      else if (p) { sel = { l, p }; draw(); laneMenu(ev, l, p.t); }
      else laneMenu(ev, l, snapT(clamp(T(x, w), 0, song.duration), ev));
    });
    cv.addEventListener('dblclick', (ev) => {
      const p = hit(px(ev), py(ev), cv.clientWidth, cv.clientHeight);
      if (p) { unsplit(l.pts, p); sel = null; l.w = null; save(); draw(); }
    });
    cv.addEventListener('wheel', wheel, { passive: false });
  }

  // ---- export / import ----
  async function exportJSON() {
    if (!song) return;
    const out = { app: 'Musical PDEs studio', v: 8, song: audio.name, duration: +song.duration.toFixed(3),
      lanes: kept().filter((l) => l.id), kicks: data.kicks, useKicks: data.useKicks, grid: data.grid, bank: data.bank, ...usedWaves(data.lanes), settings: captureSettings() };
    const name = (audio.name.replace(/\.[^.]+$/, '') || 'song').replace(/[\\/:*?"<>|]+/g, '_') + ' – studio.json';
    await saveBlob(new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' }), name);
  }
  async function importJSON(file) {
    try {
      const d = JSON.parse(await file.text());
      if (d?.kicks != null && (!Array.isArray(d.kicks) || !d.kicks.every(k => Array.isArray(k) && Number.isFinite(k[0]) && Number.isFinite(k[1])))) throw Error('invalid kick track');
      if (!d || !Array.isArray(d.lanes)) throw Error('not a studio file');
      adopt(d); save(); build();
      const missing = d.settings ? applySettings(d.settings) : [];
      if (song && Math.abs((d.duration || 0) - song.duration) > 1)
        say(`That file was made for a ${fmtT(d.duration)} song; this one is ${fmtT(song.duration)}.`);
      else if (d.settings) say(missing.length ? `Settings applied, except ${missing.join(', ')}.` : 'Lanes, kicks and the file\'s settings loaded.');
    } catch (e) { say('Could not read that file.'); }
  }

  // Desktop Studio arranges its own columns around the preview. In compact Studio, fit the preview
  // alongside or above the floating panel without changing recording resolution.
  let framed = false;
  function placePicture() {
    const { clientWidth: W, clientHeight: H } = document.documentElement;
    framed = box.offsetHeight > 0;
    const compact = framed && !document.body.classList.contains('contour');
    const css = { left: '', top: '', width: '', height: '' };
    if (compact && W && H) {
      const gap = 14, p = $('panel').getBoundingClientRect(), side = p.right < W * .6;
      const w = Math.max(1,W - (side ? p.right : 0) - 2 * gap);
      const h = Math.max(1,Math.min(box.offsetTop, side ? H : p.top) - 2 * gap);
      const scale = Math.min(w/W,h/H);
      Object.assign(css,{left: W - gap - scale*W + 'px', top: gap+'px', width: scale*W+'px',height:scale*H+'px'});
    }
    for (const id of ['view', 'viewgpu']) {
      Object.assign($(id).style,css);
      $(id).classList.toggle('framed',compact);
    }
    placeEditor();
  }

  // "Pause with song": while Studio is on screen and the song is not playing, the frame loop skips the simulation.
  // Anything that can change the picture (a setting, a seek, a resized canvas, a view test) runs it for WAKE seconds.
  const IDLE_LS = 'stp.studioIdle.v1', WAKE = 2;
  let idleOn = localStorage.getItem(IDLE_LS) !== '0', awake = WAKE, idleT = 0;
  const wake = () => { if (!writing) awake = WAKE; };
  hooks.idle = (dt) => {
    const t = audio.time, moved = t !== idleT; idleT = t;
    if (!idleOn || !framed || audio.playing || offline.on || rec.on || preview || moved) { awake = WAKE; return false; }
    return (awake -= dt) <= 0;
  };

  // ---- wiring ----
  function show(on = !open) {
    if (open === on) return;
    open = on; box.hidden = !on; document.body.classList.toggle('studio', on);
    $('studioBtn').setAttribute('aria-pressed', String(on));
    if (on) { check(); build(); frameId = requestAnimationFrame(frame); }
    else {
      cancelAnimationFrame(frameId);
      if (!$('ke').hidden) $('keClose').click();
      if (armed) setArm(false);
    }
  }
  if (box) {
    $('studioBtn').addEventListener('click', () => show());
    $('keTest').onclick = () => {
      const route = editor.viewRoute();
      if (route && !offline.on) preview = {route:{...route,on:true},start:null,age:0};
    };
    $('stClose').addEventListener('click', () => show(false));
    $('stAdd').addEventListener('click', () => {
      if (!song) return;
      data.lanes.push(emptyLane()); save(); build();
      $('stAdd').scrollIntoView({block:'nearest'});
    });
    $('stUndo').addEventListener('click', undo); $('stRedo').addEventListener('click', redo);
    $('stUseKicks').addEventListener('change', (ev: any) => { data.useKicks = ev.target.checked; prevT = null; save(); build(); });
    $('stBackAll').addEventListener('click', () => { for (const l of data.lanes) { l.held = false; l.w = null; } build(); });
    $('stZoomIn').addEventListener('click', () => zoom(0.5));
    $('stZoomOut').addEventListener('click', () => zoom(2));
    $('stFit').addEventListener('click', () => { if (song) { view = { t0: 0, t1: song.duration }; follow = true; draw(); } });
    $('stExport').addEventListener('click', exportJSON);
    $('stImport').addEventListener('click', () => $('stFile').click());
    $('stFile').addEventListener('change', (ev: any) => { const f = ev.target.files[0]; ev.target.value = ''; if (f) importJSON(f); });
    // grid
    $('stBpm').addEventListener('change', (ev: any) => {
      const v = +ev.target.value, G = grid();
      if (v >= 40 && v <= 250) { data.grid = normG({ bpm: +v.toFixed(2), t0: G ? G.t0 : 0 }); save(); }
      build();
    });
    $('stOffset').oninput = e => moveGrid(+e.target.value / 1000, false);
    $('stOffset').onchange = save;
    $('stOffsetMs').onchange = e => moveGrid(+e.target.value / 1000);
    const popover = (pop, btn, opened) => pop.addEventListener('beforetoggle', (ev: any) => {   // a small window just above its button
      if (ev.newState !== 'open') return;
      const r = btn().getBoundingClientRect(), H = document.documentElement.clientHeight, bottom = clamp(H - r.top + 6, 10, Math.max(10, H - 420));
      Object.assign(pop.style, { left: r.left + 'px', bottom: bottom + 'px', maxHeight: H - bottom - 14 + 'px' });
      opened();
    });
    popover($('stFillBar'), () => $('stFillToggle'), () => fillHint());
    popover($('stShape'), () => shapeBtn, shapeOpen);
    $('shSec').onchange = () => { shapeSection(); shapeUI(); };
    $('shSrc').onchange = $('shSm').oninput = () => shapeUI();
    $('shApply').onclick = applyShape;
    // right-click menu of the lanes: closes on a press outside, Escape or a scroll
    if (/Mac/.test(navigator.platform)) for (const k of box.querySelectorAll('.st-info kbd')) k.textContent = k.textContent.replace('Ctrl', 'Cmd');
    for (const type of ['pointerover', 'focusin', 'click']) box.addEventListener(type, (ev: any) => infoBubble(ev.target.closest?.('.st-i')));
    for (const type of ['pointerleave', 'focusout', 'wheel']) box.addEventListener(type, () => infoBubble(null), { passive: true });
    const closeMenu = () => { if ($('stMenu').matches(':popover-open')) $('stMenu').hidePopover(); };
    $('stCopy').onclick = () => { closeMenu(); copyPoints(); };
    $('stPaste').onclick = () => { closeMenu(); if (menuAt) pastePoints(menuAt.l, menuAt.t); };
    addEventListener('pointerdown', (ev: any) => { if (!$('stMenu').contains(ev.target)) closeMenu(); }, true);
    addEventListener('keydown', (ev) => { if (ev.key === 'Escape') closeMenu(); }, true);
    for (const type of ['wheel', 'resize', 'blur']) addEventListener(type, closeMenu, { passive: true });
    const fillHint = () => { gridUI(); $('stFillInfo').textContent = $('stFillStep').value !== 'auto' && !grid() ? 'Set the BPM first, or use auto detect.' : ''; };
    $('stFillStep').onchange = fillHint;
    $('stFillScope').onchange = e => { fillRegion = data.bank.regions[+e.target.value] || null; };
    $('stFill').onclick = fillKicks;
    $('stTap').addEventListener('click', tap);
    const nudge = (dir) => (ev) => {
      const G = grid(); if (!G) return;
      data.grid = normG({ bpm: G.bpm, t0: G.t0 + dir * (ev.shiftKey ? 60 / G.bpm : 0.01) }); save(); build();
    };
    $('stNudgeL').addEventListener('click', nudge(-1)); $('stNudgeR').addEventListener('click', nudge(1));
    $('stGridAuto').addEventListener('click', () => { data.grid = null; estVer = -1; save(); build(); });
    $('stSnap').addEventListener('change', (ev: any) => { snap = +ev.target.value; try { localStorage.setItem(SNAP_LS, String(snap)); } catch (e) {} });
    $('stArm').addEventListener('click', () => setArm(!armed));
    // recording listens to every slider move (capture phase, before the panel's own handlers)
    document.addEventListener('input', onInput, true);
    document.addEventListener('pointerdown', (ev: any) => {
      const e = ev.target; if (!e?.id || e.type !== 'range' || !paramIds().has(owner(e.id))) return;
      const id = owner(e.id);
      if (!touch.has(id)) lastVal.set(id, +e.value);
      down.add(id);
    }, true);
    const up = () => { for (const id of down) { const r = touch.get(id); if (r) r.last = performance.now(); } down.clear(); };
    document.addEventListener('pointerup', up, true); document.addEventListener('pointercancel', up, true);
    const ruler = $('stRuler');
    let scrub = false, slide = null, stretch = null, edge = null;
    const clipEdge = (ev) => {   // the end of the clip under the pointer
      const c = song && hooks.clip?.range(); if (!c) return null;
      const x = px(ev), d = c.map((t) => Math.abs(X(t, ruler.clientWidth) - x)), i = d[1] <= d[0] ? 1 : 0;
      return d[i] <= 6 ? i : null;
    };
    ruler.addEventListener('pointerdown', ev => {
      if (ev.button !== 0 || !song) return;
      capture(ruler, ev);
      if (ev.shiftKey && grid()) {
        slide = {x:px(ev), t0:grid().t0, scale:(view.t1-view.t0)/ruler.clientWidth};
        return;
      }
      if ((ev.ctrlKey || ev.metaKey) && grid()) {
        const G = grid(), period = 60/G.bpm, scale = (view.t1-view.t0)/ruler.clientWidth;
        const beat = Math.max(1, Math.round((T(px(ev), ruler.clientWidth)-G.t0)/period));
        stretch = {x:px(ev), t0:G.t0, period, beat, scale, moved:false};
        return;
      }
      if ((edge = clipEdge(ev)) !== null) return;
      scrub = true; seek(T(px(ev), ruler.clientWidth));
    });
    ruler.addEventListener('pointermove', ev => {
      ruler.style.cursor = edge !== null || !scrub && !slide && !stretch && clipEdge(ev) !== null ? 'ew-resize' : '';
      if (edge !== null) hooks.clip.drag(edge, T(px(ev), ruler.clientWidth), ev.altKey);
      else if (slide) moveGrid(slide.t0 + (px(ev)-slide.x)*slide.scale, false);
      else if (stretch) {
        const dx = px(ev)-stretch.x;
        if (dx || stretch.moved) { stretch.moved = true; stretchGrid(stretch, dx*stretch.scale); }
      }
      else if (scrub) seek(T(px(ev), ruler.clientWidth));
    });
    ruler.addEventListener('lostpointercapture', () => {
      if (slide || stretch?.moved) save();
      if (edge !== null) hooks.clip.done();
      slide = stretch = edge = null; scrub = false;
    });
    ruler.addEventListener('wheel', wheel, { passive: false });
    kickInput($('stKicks'));
    addEventListener('keydown', (ev: any) => {
      if (ev.target.tagName === 'INPUT' && ev.target.type !== 'range' && ev.target.type !== 'checkbox') return;
      if (open && framed && (ev.ctrlKey || ev.metaKey) && !ev.altKey && /^[zy]$/i.test(ev.key)) {
        ev.preventDefault(); if (/y/i.test(ev.key) || ev.shiftKey) redo(); else undo();
        return;
      }
      if (open && framed && song && (ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && !lDrag && !kDrag && !editor.graph.dragging) {   // kicks or points; copying page text still works
        const lane = sel && data.lanes.includes(sel.l);
        const env = lastUsed === 'kick' && !$('ke').hidden;
        if (env && /^c$/i.test(ev.key) && !String(getSelection()) && editor.graph.copy()) { lastClip = 'kick'; ev.preventDefault(); return; }
        if (env && /^v$/i.test(ev.key) && lastClip === 'kick') { ev.preventDefault(); if (!ev.repeat) editor.graph.paste(); return; }
        if (/^c$/i.test(ev.key) && !env && !String(getSelection()) && ((lastUsed === 'kicks' || !lane) && copyKicks() || lane && copyPoints())) { ev.preventDefault(); return; }
        if (/^v$/i.test(ev.key) && !env && (lastClip === 'kicks' ? kclip : clip && lane)) {
          ev.preventDefault(); if (ev.repeat) return;
          if (lastClip === 'kicks') pasteKicks(snapT(audio.time, null)); else pastePoints(sel.l, pasteTime());
          return;
        }
      }
      if (/^(Delete|Backspace)$/.test(ev.key) && open && framed && song && !ev.ctrlKey && !ev.metaKey && !ev.altKey && !lDrag && !kDrag && !dragging && !sections.dragging && !editor.graph.dragging && !document.querySelector(':popover-open:not(#ke, .st-info)')) {
        if (!ev.repeat && removeSelected()) ev.preventDefault();
        return;
      }
      if (ev.target.tagName === 'SELECT' && ev.target.id !== 'kbSelect') return;
      if (open && song && !scan && !ev.ctrlKey && !ev.metaKey && !ev.altKey && !ev.repeat) {
        if (/^[1-9]$/.test(ev.key) && bank.selected.size) { ev.preventDefault(); bank.assign(+ev.key-1); }
        if (ev.key === 'Escape') { sel = null; editor.graph.clear(); bank.clear(); bank.render(); editor.refresh(); }
      }
      if ((ev.key === 's' || ev.key === 'S') && !ev.ctrlKey && !ev.metaKey && !ev.altKey) show();
    });
    // Tab shows or hides the selected point's value (elsewhere it moves the focus as usual)
    addEventListener('keydown', (ev: any) => {
      const box = ev.target.classList?.contains('st-pt'), typing = ev.target.tagName === 'INPUT' && !['range', 'checkbox'].includes(ev.target.type);
      if (ev.key !== 'Tab' || ev.shiftKey || ev.ctrlKey || ev.altKey || ev.metaKey || !open || !framed || !(sel && !sel.q || !$('ke').hidden && editor.graph.single) || (typing && !box) || document.querySelector(':popover-open:not(#ke)')) return;
      ev.preventDefault(); if (ev.repeat) return;
      if (box) ev.target.blur();   // keep what was typed
      size.values = size.values === false; saveSize(); draw();
    }, true);
    addEventListener('resize', draw);
    applySize();
    editorWindow(); popover($('kpBox'), () => $('kpOpen'), sections.pushOpen); $('kbSelect').addEventListener('change', () => { lastUsed = 'kicks'; });
    $('ksTrack').addEventListener('pointerdown', () => { lastUsed = 'section'; }); $('ksList').addEventListener('click', () => { lastUsed = 'section'; });
    const grip = $('stSize');
    function timelineLimits() {
      const desktop = document.body.classList.contains('contour');
      const min = desktop ? parseInt(document.body.style.getPropertyValue('--st-min')) || 164 : 150;
      const reserve = desktop ? $('playHeader').offsetHeight + $('bar').offsetHeight + 230 : 160;
      return { min, max: Math.max(min,document.documentElement.clientHeight - reserve) };
    }
    function resizeTimeline(h:number | null) {
      const {min,max} = timelineLimits();
      size.studio = h === null ? null : clamp(h,min,max);
      applySize();
    }
    resizer(grip, () => box.offsetHeight, resizeTimeline, saveSize, -1);
    grip.onkeydown = ev => {
      const {min,max} = timelineLimits();
      const heights = { ArrowUp: box.offsetHeight + 16, ArrowDown: box.offsetHeight - 16, Home: min, End: max };
      if (!(ev.key in heights)) return;
      ev.preventDefault(); ev.stopPropagation();
      resizeTimeline(heights[ev.key]); saveSize();
    };
    for (const el of rows.querySelectorAll('[data-size]') as any) {
      const k = el.dataset.size; resizer(el, () => el.parentElement.querySelector('canvas').clientHeight, (h) => { size[k] = h && clamp(h, 30, 300); applySize(); }, saveSize);
    }
    // Studio's height changes with its top edge, and is 0 while hidden
    $('stIdle').checked = idleOn;
    $('stIdle').addEventListener('change', (ev: any) => { idleOn = ev.target.checked; try { localStorage.setItem(IDLE_LS, idleOn ? '1' : '0'); } catch {} });
    for (const type of ['input', 'click']) $('panel').addEventListener(type, wake, true);
    for (const type of ['change', 'drop', 'keydown']) document.addEventListener(type, wake, true);
    addEventListener('resize', wake);   // the canvas is cleared
    const ro = new ResizeObserver(() => {
      placePicture();
      if (framed) {
        const {min,max} = timelineLimits();
        grip.setAttribute('aria-valuemin',String(min));
        grip.setAttribute('aria-valuemax',String(max));
        grip.setAttribute('aria-valuenow',String(box.offsetHeight));
      }
    });
    ro.observe(box); ro.observe($('panel'));
    addEventListener('resize', placePicture);
  }
  // src/scenes.ts: many sliders change at once, and none of it is a hand to record while armed
  function quietly(run: () => void) {
    writing = true;
    try { run(); } finally { writing = false; }
    wake();
  }
  // src/render.ts: the song starts over (lanes write again from their first point, the kick track from 0:00)
  function rewind() {
    check();
    for (const l of data.lanes) { l.held = false; l.w = null; }
    prevT = null; motion = null; preview = null; trigger = kickAtTime(data.bank, [], 0);
    hooks.mod?.reset();
    if (open) build();
  }
  return { show, check, rewind, quietly, captureSettings, applySettings, get song() { return song; }, get open() { return open; }, get data() { return data; }, get kicks() { return kicks(); }, get found() { return found; },
    get scanning() { return !!scan; }, get featScanning() { return !!fscan; }, get feats() { return feats; }, get view() { return view; }, get armed() { return armed; },
    grid, valueAt, curveAt, laneAt, baseAt, simplify, estimateGrid, setArm, bake };
})();
window.__viz.studio = studio;
