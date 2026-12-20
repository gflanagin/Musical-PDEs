import './lab.ts';   // load order: the previous module first (see src/main.ts)
// ---------------------------------------------------------------------------
// Studio: a timeline editor under the picture for the loaded song.
// - Kick track: the song's kicks, found by the same detector as live playback (src/kick.ts) run over the decoded
//   buffer in a worker after the song loads. Kicks can be added, moved (time and strength) and deleted. While
//   "Use these kicks" is on and the track is ready, it replaces the live detector (hooks.kicks, src/audio.ts).
// - Automation lanes: breakpoint curves over song time for any preset slider. A lane writes its slider's value
//   before each step (hooks.step, src/sim.ts), the way MIDI does (set the value, fire 'input'). If anything
//   else moves the slider (hand, MIDI, a preset), the lane pauses until "Back to lanes", as in a DAW.
// - Music lanes: a lane can follow a feature of the song (band levels, loudness, brightness, onsets, kicks),
//   computed over the whole file by the same worker and scaled to the song's own 5th–95th percentiles. Its
//   points then hold an offset added on top; "Bake" turns the result into ordinary points.
// - "Copy" puts a lane on another slider, mapped affinely from one slider's range onto the other's.
// - Recording (Arm): slider moves during playback are written into lanes, touch style: only while the slider
//   moves (or the pointer holds it), then the lane takes over again.
// - Beat grid: tempo and bar start estimated from the kick track (or typed / tapped); optional snapping.
// Lanes, edited kicks and the grid are stored per song (name + duration) in localStorage, and export/import as JSON.
// An exported file (v7) also carries the panel's settings (every control, the kinetics' (F, k) and ω swing), so
// a render can be reproduced from the file and the song alone; importing it applies them.
// ---------------------------------------------------------------------------
import { $, BAND_EDGES, clamp } from './config.ts';
import { FFT } from './fluid.ts';
import { KickDetector, KICK, kickBiquad } from './kick.ts';
import { audio, offline } from './audio.ts';
import { hooks, prm, renderState } from './state.ts';
import { fmtT, ui, waveform } from './ui.ts';
import { midi } from './midiui.ts';
import { saveBlob } from './desktop.ts';

// The detector reports a kick ~28 ms after its onset (median over 15 songs, src/kick.ts). The track shows
// onsets (where the kick is in the waveform) and fires each one LAT later, as live detection would.
import { kickSections } from './kicksections.ts';
import { motionTrack, previewMotion } from './kickmotion.ts';
import { kickBank } from './kickbank.ts';
import { LAT, kickAtTime, resolveKick, slots, slotOf, loadRoutes, loadBank, modulate, valueAt } from './kickmod.ts';
import { kickEditor } from './kickeditor.ts';
const LS = 'stp.studio.v1', SNAP_LS = 'stp.studioSnap.v1';
const COLORS = ['#7fe0ff', '#ff8f6b', '#b59cff', '#8fe39a', '#ffd678', '#ff7fb8'];
const ROW = { ruler: 54, kicks: 54, lane: 66 };
const FR = 50;   // music-feature frames per second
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
// Ramer–Douglas–Peucker on a time series, vertical error ≤ tol
function simplify(p, tol) {
  if (p.length < 3) return p.slice();
  const keep = new Uint8Array(p.length), st = [[0, p.length - 1]];
  keep[0] = keep[p.length - 1] = 1;
  while (st.length) {
    const [i, j] = st.pop(); let md = 0, mi = -1;
    for (let k = i + 1; k < j; k++) {
      const u = (p[k].t - p[i].t) / Math.max(1e-9, p[j].t - p[i].t), d = Math.abs(p[i].v + (p[j].v - p[i].v) * u - p[k].v);
      if (d > md) { md = d; mi = k; }
    }
    if (md > tol) { keep[mi] = 1; st.push([i, mi], [mi, j]); }
  }
  return p.filter((_, k) => keep[k]);
}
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
const SNAP_SKIP = new Set(['chemGrid', 'flowGrid', 'smoothView', 'surfaceLook', 'geoPreset', 'fF', 'fk', 'kap', 'seek']);
function settingEls(): any[] {
  return [...document.querySelectorAll('#panel input[id], #panel select[id]')].filter((e: any) =>
    !SNAP_SKIP.has(e.id) && e.type !== 'file' && e.type !== 'button' &&
    (!e.closest('[data-sec="midi"], [data-sec="presets"], [data-sec="readout"]') || e.id === 'drive' || e.id === 'swirl'));
}
export function captureSettings() {
  const controls = {};
  for (const e of settingEls()) controls[e.id] = e.type === 'checkbox' || e.type === 'radio' ? e.checked : e.value;
  return { controls, man: JSON.parse(JSON.stringify(prm.man)), kapM: { ...prm.kapM }, audioFK: prm.audioFK };
}
// Applies a snapshot the way a hand would (set the value, fire the control's events): mode and kinetics first,
// then selects, switches and sliders, twice, since a select can re-range or reset other controls. Returns the
// ids that still differ (e.g. a control this page doesn't have).
export function applySettings(s) {
  if (!s?.controls) return [];
  const c = s.controls, fire = (e, ...evs) => { for (const ev of evs) e.dispatchEvent(new Event(ev, { bubbles: true })); };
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
  const now = captureSettings().controls;
  return Object.keys(c).filter((id) => String(now[id]) !== String(c[id]));
}

export const studio: any = (() => {
  let song = null, key = '';                // the buffer the data below belongs to
  let data = { bank: loadBank(), lanes: [], kicks: null, useKicks: true, grid: null };   // kicks: [[onset, rk, slot?]] once edited, else null; grid: {bpm, t0} if set by hand
  let found = null, scan = null;            // found: the analysed kicks [[onset, rk]]; scan: progress of the pass
  let peaks = null, binHz = 200;            // waveform: max |x| per 5 ms bin
  let feats = null, fscan = null;           // raw music features per 20 ms frame (second worker), keyed as in FEATS; fscan: its progress
  let view = { t0: 0, t1: 1 }, open = false, follow = true;
  let prevT = null;                         // song time of the last kick-track call
  let fillRegion = null, lastRegion = null, lastType = -1, undoFill = null;
  let kver = 0;                             // bumped when the kick track changes (kick feature, tempo estimate)
  let est = null, estVer = -1;              // tempo grid estimated from the kicks
  let snap = +(localStorage.getItem(SNAP_LS) || 0);   // grid division in beats (0: off)
  const kicks = () => data.kicks || found;
  const say = (s) => { const m = $('stMsg'); if (m) m.textContent = s; };

  // ---- per-song storage ----
  const all = () => { try { return JSON.parse(localStorage.getItem(LS)) || {}; } catch { return {}; } };
  const laneOut = ({ id, on, pts, src }) => (src ? { id, on, pts, src } : { id, on, pts });
  let motion:ReturnType<typeof motionTrack> = null, motionLat = LAT;
  // how long after its onset a kick fires: LAT live (as the detector would, and the 60 ms audio delay covers it),
  // 0 in an HD render (no detector to match, and the audio is written undelayed)
  const fireLat = () => renderState.on ? 0 : LAT;
  function save() {
    motion = null;
    if (!key) return;
    const a = all();
    const first = data.bank.types.default;
    const customBank = data.bank.only || data.bank.regions.length || data.bank.enabled || first.routes.length || Object.keys(data.bank.types).length > 1 ||
      first.name !== 'Default' || first.color !== '#ffd678';
    if (data.lanes.length || data.kicks || !data.useKicks || data.grid || customBank)
      a[key] = { lanes: data.lanes.map(laneOut), kicks: data.kicks, useKicks: data.useKicks, grid: data.grid, bank: data.bank };
    else delete a[key];
    try { localStorage.setItem(LS, JSON.stringify(a)); } catch { say('Could not save: browser storage is full.'); }
  }
  function adopt(d) {
    undoFill = null; fillRegion = lastRegion = null;
    $('stFillInfo').textContent = '';
    data = {
      bank: loadBank(d?.bank, song?.duration),
      lanes: (d?.lanes || []).filter((l) => $(l.id)).map((l) => ({ id: l.id, on: l.on !== false, pts: l.pts || [], held: false, w: null,
        src: l.src && FEATS.some(([f]) => f === l.src.f) ? { f: l.src.f, lo: +l.src.lo, hi: +l.src.hi, sm: +l.src.sm || 0, inv: !!l.src.inv } : null })),
      kicks: d?.kicks || null, useKicks: d?.useKicks !== false, grid: d?.grid && d.grid.bpm > 0 ? normG(d.grid) : null,
    };
    if (data.kicks) {
      for (const k of data.kicks) {
        if (k.length > 2) k[2] = slotOf(data.bank,k);
        if (k.length > 3) k[3] = loadRoutes(k[3]);
      }
      data.kicks.sort((a,b) => a[0]-b[0]);
    }
    editor.resetAudio(); motion = null; preview = null; kDrag = null; sections.reset(); bank.reset(); prevT = null; kver++;
  }

  // ---- song change: load its data, scan its kicks, peaks and music features ----
  function check() {
    if (audio.buffer === song) return;
    for (const [id, r] of [...touch]) commit(id, r);
    song = audio.buffer; key = song ? `${audio.name}|${song.duration.toFixed(2)}` : '';
    adopt(all()[key]); found = null; peaks = null; feats = null; fscan = null; prevT = null;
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
    const ks = kicks();
    if (!data.useKicks || !ks || !song) { prevT = null; return null; }
    const t = audio.time, D = song.duration, out = [];
    if (prevT !== null) {
      const lat = fireLat(), due = (a, b) => { for (const [on, rk] of ks) { const f = on + lat; if (f > a && f <= b) out.push({ t: f, rk }); } };
      if (t >= prevT && t - prevT < 0.25) due(prevT, t);
      else if (audio.loop && t < prevT && t + D - prevT < 0.25) { due(prevT, D); due(-1, t); }   // looped around
    }
    prevT = t;
    return out;
  };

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
  function laneAt(l, t) {   // the value a lane writes at song time t (null: nothing to write)
    if (!l.src) return valueAt(l.pts, t);
    const e = $(l.id), b = baseAt(l, t); if (!e || b === null) return null;
    return clamp(b + (valueAt(l.pts, t) || 0), +e.min, +e.max);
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
    hooks.custom = !!(song && data.bank.enabled && data.useKicks && kicks());
    hooks.waveTrack = false;
    hooks.ripples = null;
    if (!song) { hooks.motion = preview ? previewMotion(preview.route,preview.age) : null; return; }
    const t = audio.time;
    if (hooks.custom) {
      trigger = kickAtTime(data.bank, kicks(), t, fireLat());
      if (motion && motionLat !== fireLat()) motion = null;
      if (!motion) {
        motion = motionTrack(data.bank,kicks(),motionLat = fireLat());
        hasWaveHits = kicks().some(k => resolveKick(data.bank,k).routes.some(r => r.id === 'waveGate' && r.on));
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
      const e = $(l.id); if (!e) continue;
      if (!l.on) { l.w = null; continue; }
      if (l.held) continue;
      if (touch.has(l.id)) { l.w = +e.value; continue; }            // being recorded: the hand (or MIDI) has it
      const v = laneAt(l, t); if (v === null) { l.w = null; continue; }
      if (l.w !== null && Math.abs(+e.value - l.w) > 1e-9) { l.held = true; if (open) build(); continue; }   // someone else moved it
      const before = +e.value;
      e.value = v; l.w = +e.value;                                  // the browser snaps to the slider's step
      if (l.w !== before) { writing = true; e.dispatchEvent(new Event('input', { bubbles: true })); writing = false; }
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
    if (writing || !armed || !song || !audio.playing || !e?.id || !paramIds().has(e.id)) return;
    let r = touch.get(e.id);
    if (!r) {
      let l = data.lanes.find((x) => x.id === e.id);
      if (!l) {
        const before = lastVal.has(e.id) ? lastVal.get(e.id) : +e.value;
        l = { id: e.id, on: true, pts: [{ t: 0, v: before, c: 0 }], held: false, w: null, src: null };
        data.lanes.push(l); if (open) build();
      }
      r = { lane: l, s: [], last: 0 }; touch.set(e.id, r);
    }
    r.last = performance.now(); r.lane.held = false; r.lane.on = true;
    sample(r, audio.time, +e.value);
  }
  let recPrev = null;   // song and wall-clock time of the last step: a seek is song time moving unlike the clock
  function recStep(t) {
    const now = performance.now(), jumped = !!recPrev && (t < recPrev.t - 0.01 || Math.abs(t - recPrev.t - (now - recPrev.w) / 1000) > 0.25);
    recPrev = audio.playing ? { t, w: now } : null;
    for (const [id, r] of [...touch]) {
      if (!audio.playing || jumped) { commit(id, r); continue; }   // stopped, or seeked / looped
      if (!down.has(id) && performance.now() - r.last > 500) { commit(id, r); continue; }  // let go
      sample(r, t, +$(id).value);
    }
  }
  function commit(id, r) {
    touch.delete(id);
    const l = r.lane, s = r.s, e = $(id);
    if (e) lastVal.set(id, +e.value);
    if (!s.length || !data.lanes.includes(l) || !song || !e) return;
    const old = l.pts.slice(), D = song.duration;
    const oldAt = (t) => (old.length ? valueAt(old, t) : l.src ? 0 : s[0][1]);
    const store = (t, v) => (l.src ? v - (baseAt(l, t) ?? 0) : v);
    const t0 = s[0][0], t1 = s[s.length - 1][0], a = Math.max(0, t0 - 0.02), b = Math.min(D, t1 + 0.25);
    const rec = simplify(s.map(([t, v]) => ({ t, v: store(t, v), c: 0 })), 0.004 * (+e.max - +e.min));
    const pts = old.filter((p) => p.t < a || p.t > b);
    if (t0 > 0.02) pts.push({ t: a, v: oldAt(a), c: 0 });
    pts.push(...rec);
    if (b < D) pts.push({ t: b, v: oldAt(b), c: 0 });   // back to what was there, over 0.25 s
    l.pts = pts.sort((p, q) => p.t - q.t); l.w = null;
    save(); if (open) build();
  }
  function setArm(on) {
    if (!on) for (const [id, r] of [...touch]) commit(id, r);
    armed = on;
    $('stArm')?.setAttribute('aria-pressed', String(on));
    if (on) { lastVal.clear(); for (const id of paramIds()) lastVal.set(id, +$(id).value); }
    say(on ? 'Armed: slider moves while the song plays are recorded into lanes.' : '');
  }

  // ---- beat grid and snapping ----
  function grid() {
    if (data.grid) return data.grid;
    if (estVer !== kver) { est = song && !scan ? estimateGrid(kicks(), song.duration) : null; estVer = kver; }
    return est;
  }
  function moveGrid(t0, commit = true) {
    const G = grid();
    if (!G || !Number.isFinite(t0)) return;
    data.grid = normG({bpm:G.bpm, t0});
    gridUI(); draw();
    if (commit) save();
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
    const G = grid();
    if (!song || scan || !G || !(G.bpm >= 40 && G.bpm <= 250) || !Number.isFinite(G.t0)) return;
    const start = fillRegion?.start ?? 0, end = fillRegion?.end ?? song.duration;
    const period = 60 / G.bpm * +$('stFillStep').value, slot = +$('stFillType').value;
    if (!(period > 0)) return;
    const replace = $('stFillMode').value === 'replace', old = kicks() || [];
    const levels = old.map(k => k[1]).sort((a,b) => a-b);
    const level = levels[Math.floor(levels.length/2)] ?? KICK.rise + 6;
    const keep = replace ? old.filter(k => k[0] < start || k[0] >= end) : old;
    const added = [], tolerance = Math.min(.03, period * .2);
    // Index from the bar line, using [start,end) so adjoining sections never share a hit.
    const first = Math.ceil((start-G.t0)/period - 1e-9);
    let j = 0;
    for (let i = first; ; i++) {
      const t = Math.max(start, G.t0 + i*period);
      if (t >= end - 1e-9) break;
      while (j < keep.length && keep[j][0] < t-tolerance) j++;
      if (!replace && j < keep.length && keep[j][0] <= t+tolerance) continue;
      added.push([t,level,slot]);
    }
    const info = $('stFillInfo');
    if (!added.length) { info.textContent = 'No new grid positions in range.'; return; }
    const next = keep.concat(added).sort((a,b) => a[0]-b[0]);
    undoFill = {kicks:data.kicks, grid:data.grid, after:JSON.stringify(next)};
    data.kicks = next;
    data.grid = {...G}; // Pin the alignment even if the new pattern implies a different tempo.
    info.textContent = added.length+' added'+(replace ? ', '+(old.length-keep.length)+' removed' : '')+'.';
    updateTrack();
  }
  function undoKickFill() {
    if (!undoFill) return;
    if (JSON.stringify(data.kicks) !== undoFill.after) {
      $('stFillInfo').textContent = 'Kicks have changed since the fill.';
      undoFill = null; gridUI(); return;
    }
    data.kicks = undoFill.kicks;
    if (!undoFill.grid && data.grid?.t0 === est?.t0 && data.grid?.bpm === est?.bpm) data.grid = null;
    undoFill = null; $('stFillInfo').textContent = 'Fill undone.';
    updateTrack();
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
    const zoomNames = {zoom:'Zoom · Stirred', mzoom:'Zoom · Aggregation', czoom:'Zoom · Chladni'};
    return [...new Set([...midi.params, 'csb', 'ctrail', ...view])].filter((id) => $(id)?.type === 'range').map((id) => {
      const e = $(id), lab = document.querySelector(`label[for="${id}"]`)?.textContent || e.closest('.row')?.querySelector('label')?.textContent || id;
      const sec = e.closest('.sec')?.querySelector('.sec-t span')?.textContent || 'Other';
      return { id, label: zoomNames[id] || lab.trim(), sec: view.has(id) ? (id.startsWith('geo') ? 'Geometry' : 'View') : sec.trim() };
    });
  }
  const nameOf = (id) => { const p = params().find((x) => x.id === id); return p ? p.label : id; };

  // ---- DOM ----
  const box = $('studio'), rows = $('stRows');
  const bank = box ? kickBank(() => data.bank, kicks, editKicks, save, () => editor.refresh()) : null;

  const capture = (el, ev) => { try { el.setPointerCapture(ev.pointerId); } catch (e) {} };
  // pointer position in the canvas's own CSS pixels (from client coordinates, scaled in case the page is zoomed by CSS)
  const px = (ev) => { const el = ev.currentTarget, r = el.getBoundingClientRect(); return (ev.clientX - r.left) * (el.clientWidth / (r.width || 1)); };
  const py = (ev) => { const el = ev.currentTarget, r = el.getBoundingClientRect(); return (ev.clientY - r.top) * (el.clientHeight / (r.height || 1)); };
  const X = (t, w) => (t - view.t0) / (view.t1 - view.t0) * w;
  const T = (x, w) => view.t0 + x / w * (view.t1 - view.t0);
  const sections = box ? kickSections(() => data.bank, bank, editKicks, save, () => editor.refresh(),
    () => song?.duration || 0, () => audio.time, {X,T,px,snapT,fit,ticks,playhead,wheel,fillOptions}) : null;
  function referenceKick() {
    if (!song || bank.selected.size!==1) return null;
    const k=bank.selected.values().next().value, track=kicks(), i=track?.indexOf(k);
    if (!(i>=0)) return null;
    return {buf:song,start:k[0],end:track[i+1]?.[0] ?? song.duration};
  }
  const editor = box ? kickEditor(() => data.bank, bank.current, save, sections, referenceKick, simplify) : null;
  const decimals = (e) => Math.max(0, Math.min(4, -Math.floor(Math.log10(+e.step || 1))));
  // "Copy to…" menu of a lane: every other slider, grouped by section; ones that have a lane say so
  function copyMenu(l, ps) {
    const sel = document.createElement('select'); sel.className = 'st-copy';
    sel.setAttribute('aria-label', 'Copy this lane to another slider');
    sel.title = "Copy this lane's curve to another slider, scaled to that slider's range";
    sel.innerHTML = '<option value="" hidden>Copy ▾</option>';   // the closed menu's label, not a choice
    const used = new Set(data.lanes.map((x) => x.id)), groups = new Map();
    for (const p of ps) if (p.id !== l.id) { if (!groups.has(p.sec)) groups.set(p.sec, []); groups.get(p.sec).push(p); }
    for (const [sec, list] of groups) {
      const g = document.createElement('optgroup'); g.label = sec;
      for (const p of list) {
        const o = document.createElement('option'); o.value = p.id;
        o.textContent = p.label + (used.has(p.id) ? ' (replace)' : ''); g.appendChild(o);
      }
      sel.appendChild(g);
    }
    sel.addEventListener('change', () => { const id = sel.value; sel.value = ''; if (id) copyLane(l, id); });
    return sel;
  }
  // A copy keeps the curve's shape: values map affinely from the source slider's range onto the target's
  // (a music lane's points are offsets, so they only scale). It goes right below the source lane, or
  // replaces the target's lane in place.
  function copyLane(l, id) {
    const a = $(l.id), b = $(id); if (!a || !b || !song) return;
    const lo = +a.min, k = (+b.max - +b.min) / ((+a.max - lo) || 1);
    const map = (v) => clamp(+b.min + (v - lo) * k, +b.min, +b.max);
    const j = data.lanes.findIndex((x) => x.id === id);
    if (j >= 0 && !confirm(`Replace the lane of ${nameOf(id)} with a copy of ${nameOf(l.id)}?`)) return;
    switchOn(id);
    const c = { id, on: true, held: false, w: null,
      pts: l.pts.map((p) => ({ t: p.t, v: l.src ? p.v * k : map(p.v), c: p.c || 0 })),
      src: l.src ? { ...l.src, lo: map(l.src.lo), hi: map(l.src.hi) } : null };
    if (j >= 0) { data.lanes[j] = c; touch.delete(id); } else data.lanes.splice(data.lanes.indexOf(l) + 1, 0, c);
    save(); build();
    rows.querySelector(`[data-lane="${data.lanes.indexOf(c)}"]`)?.scrollIntoView({ block: 'nearest' });
    say(`Copied ${nameOf(l.id)} to ${nameOf(id)}, scaled to its range.`);
  }
  // a lens slider's lane is no use with the lens off: switch it on
  function switchOn(id) {
    const sw = $(id === 'lnN' ? 'lnMirOn' : id + 'On');
    if (id.startsWith('ln') && sw && !sw.checked) sw.click();
  }
  function laneRow(l, i, ps) {
    const e = $(l.id), col = COLORS[i % COLORS.length];
    const r = document.createElement('div'); r.className = 'st-row'; r.dataset.lane = String(i);
    r.innerHTML = `<div class="st-head"><label class="st-on"><input type="checkbox" ${l.on ? 'checked' : ''}><span class="st-sw" style="background:${col}"></span></label>
      <div class="st-name"><b></b><span class="st-val"></span>
      <div class="st-btns"><button class="st-src" data-active="${!!l.src}" aria-expanded="${!!l.ui}" aria-label="Lane audio source" title="Choose an audio band, loudness, onsets or kicks"></button></div>
      <button class="st-back" ${l.held ? '' : 'hidden'} title="This slider was moved by hand. Follow the lane again.">Back to lane</button></div>
      <button class="st-x" aria-label="Remove lane" title="Remove lane">×</button></div><canvas height="${ROW.lane}"></canvas>`;
    r.querySelector('b').textContent = nameOf(l.id);
    const source = FEATS.find(([f]) => f === l.src?.f)?.[1].split(' (')[0];
    r.querySelector('.st-src').textContent = (source || 'Audio') + (l.ui ? ' ▴' : ' ▾');
    r.querySelector('.st-btns').appendChild(copyMenu(l, ps));
    (r.querySelector('.st-val') as HTMLElement).dataset.id = l.id;
    r.querySelector('input').addEventListener('change', (ev: any) => { l.on = ev.target.checked; l.w = null; l.held = false; save(); build(); });
    r.querySelector('.st-back').addEventListener('click', () => { l.held = false; l.w = null; build(); });
    r.querySelector('.st-src').addEventListener('click', () => { l.ui = !l.ui; build(); if (l.ui) revealSettings(l); });
    r.querySelector('.st-x').addEventListener('click', () => { data.lanes.splice(i, 1); touch.delete(l.id); save(); build(); });
    const cv = r.querySelector('canvas'); laneInput(cv, l, e);
    if (l.ui) r.appendChild(laneSettings(l, e));
    return r;
  }
  function revealSettings(l) {
    rows.querySelector('[data-lane="'+data.lanes.indexOf(l)+'"] .st-set')?.scrollIntoView({block:'nearest'});
  }
  function laneSettings(l, e) {
    const s = document.createElement('div'); s.className = 'st-set';
    const opts = FEATS.map(([f, name]) => `<option value="${f}" ${l.src?.f === f ? 'selected' : ''}>${name}</option>`).join('');
    const rng = (cls, v) => `<input type="range" class="${cls}" min="${e.min}" max="${e.max}" step="${e.step || 'any'}" value="${v}">`;
    s.innerHTML = `<label>Source <select class="ss-f"><option value="">Drawn</option>${opts}</select></label>` + (l.src
      ? `<label>Low ${rng('ss-lo', l.src.lo)}<output class="o-lo"></output></label><label>High ${rng('ss-hi', l.src.hi)}<output class="o-hi"></output></label>
         <label>Smooth <input type="range" class="ss-sm" min="0" max="4" step="0.05" value="${l.src.sm}"><output class="o-sm"></output></label>
         <label class="st-chk"><input type="checkbox" class="ss-inv" ${l.src.inv ? 'checked' : ''}> Invert</label>
         <button class="ss-bake" title="Turn this lane into ordinary points you can drag (it stops following the music)">Bake to points</button>
         <span class="st-dim">Points on this lane add to the music curve.</span>`
      : '<span class="st-dim">Pick a feature of the song for this lane to follow.</span>');
    const q = (c) => s.querySelector(c) as any;
    const outs = () => {
      if (!l.src) return;
      q('.o-lo').textContent = (+l.src.lo).toFixed(decimals(e)); q('.o-hi').textContent = (+l.src.hi).toFixed(decimals(e));
      q('.o-sm').textContent = `${(+l.src.sm).toFixed(2)} s`;
    };
    outs();
    q('.ss-f').addEventListener('change', (ev: any) => {
      const f = ev.target.value;
      if (f && !l.src) {
        const cur = +e.value, lo0 = +e.min, hi0 = +e.max, h = 0.25 * (hi0 - lo0);
        const st = +e.step || 0, q = (v) => (st ? +(Math.round(v / st) * st).toFixed(6) : v);
        const lo = q(clamp(cur - h, lo0, hi0 - 2 * h)), hi = q(Math.min(hi0, lo + 2 * h));
        l.drawn = l.pts; l.pts = []; l.src = { f, lo, hi, sm: 0.05, inv: false };
      } else if (f) l.src.f = f;
      else { l.pts = l.drawn || [{ t: 0, v: +e.value, c: 0 }]; l.src = null; }
      l.mc = null; l.w = null; l.held = false; save(); build(); revealSettings(l);
    });
    if (!l.src) return s;
    for (const [c, k] of [['.ss-lo', 'lo'], ['.ss-hi', 'hi'], ['.ss-sm', 'sm']]) {
      q(c).addEventListener('input', (ev: any) => { l.src[k] = +ev.target.value; l.w = null; outs(); draw(); });
      q(c).addEventListener('change', save);
    }
    q('.ss-inv').addEventListener('change', (ev: any) => { l.src.inv = ev.target.checked; l.w = null; save(); draw(); });
    q('.ss-bake').addEventListener('click', () => bake(l));
    return s;
  }
  function bake(l) {
    const e = $(l.id); if (!e || !musicCurve(l)) { say('The song analysis is not ready yet.'); return; }
    const D = song.duration, pts = [];
    for (let i = 0; i <= Math.floor(D * FR); i++) { const t = Math.min(D, i / FR); pts.push({ t, v: laneAt(l, t), c: 0 }); }
    let tol = 0.01 * (+e.max - +e.min), out = simplify(pts, tol);
    while (out.length > 1500) { tol *= 1.6; out = simplify(pts, tol); }
    l.src = null; l.pts = out; l.mc = null; l.drawn = null; l.w = null;
    save(); build(); say(`Baked into ${out.length} points.`);
  }
  function gridUI() {
    const G = grid(), b = $('stBpm');
    if (document.activeElement !== b) b.value = G ? G.bpm.toFixed(2) : '';
    b.placeholder = scan ? '…' : '—';
    for (const id of ['stBpm', 'stTap', 'stNudgeL', 'stNudgeR']) $(id).disabled = !song;
    $('stFillToggle').disabled = !song;
    $('stFill').disabled = !song || !!scan || !G;
    $('stOffset').disabled = $('stOffsetMs').disabled = !G;
    $('stOffset').max = G ? Math.ceil(240000 / G.bpm) - 1 : 2000;
    $('stOffset').value = G ? Math.round(G.t0 * 1000) : 0;
    $('stOffsetMs').value = G ? Math.round(G.t0 * 1000) : '';
    $('stFillUndo').hidden = !undoFill;
    $('stGridAuto').hidden = !data.grid;
    $('stBpm').title = data.grid ? 'Tempo (set by hand)' : 'Tempo (estimated from the kicks; type to change)';
    $('stSnap').value = String(snap);
  }
  function build() {
    if (!box) return;
    $('stSong').textContent = song ? audio.name : 'No song loaded';
    const ks = kicks();
    $('stKickInfo').textContent = !song ? '' : scan ? `Analysing… ${Math.round(100 * scan.done)}%` : `${ks ? ks.length : 0} kicks${data.kicks ? ' (edited)' : ''}`;
    $('stUseKicks').checked = data.useKicks;
    $('stEditKick').disabled = !song;
    if (!song && !$('ke').hidden) $('stEditKick').click();
    bank.render(); editor.refresh();
    $('stKickReset').hidden = !data.kicks;
    const held = data.lanes.filter((l) => l.held).length;
    $('stBackAll').hidden = !held; $('stBackAll').textContent = held > 1 ? `Back to lanes (${held})` : 'Back to lanes';
    gridUI();
    // lane picker: sliders without a lane, grouped by section
    const used = new Set(data.lanes.map((l) => l.id)), groups = new Map(), ps = params();
    for (const p of ps) if (!used.has(p.id)) { if (!groups.has(p.sec)) groups.set(p.sec, []); groups.get(p.sec).push(p); }
    const sel = $('stAdd'); sel.innerHTML = '<option value="">+ Lane…</option>';
    for (const [sec, list] of groups) {
      const g = document.createElement('optgroup'); g.label = sec;
      for (const p of list) { const o = document.createElement('option'); o.value = p.id; o.textContent = p.label; g.appendChild(o); }
      sel.appendChild(g);
    }
    sel.disabled = !song;
    rows.querySelectorAll('.st-row[data-lane]').forEach((r) => r.remove());
    data.lanes.forEach((l, i) => rows.appendChild(laneRow(l, i, ps)));
    $('stEmpty').hidden = !!data.lanes.length || !song;
    draw();
  }

  // ---- drawing ----
  function fit(cv) {
    const d = Math.min(2, devicePixelRatio || 1), w = cv.clientWidth, h = +cv.getAttribute('height');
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
    g.lineWidth = 1; g.font = '10px system-ui,sans-serif';
    // Grid lines are at least seven pixels apart. Bound work even with a malformed grid.
    for (let i = 0; i <= Math.ceil(w / 7); i++) {
      const k = (first + i) * unit;
      const t = G.t0 + k * P; if (t > view.t1) break;
      const bar = ((k % 4) + 4) % 4 === 0, x = Math.round(X(t, w)) + 0.5;
      g.strokeStyle = bar ? 'rgba(255,214,120,.18)' : 'rgba(255,255,255,.06)';
      g.beginPath(); g.moveTo(x, labels ? 12 : 0); g.lineTo(x, h); g.stroke();
      if (labels && bar && 4 * pxb >= 34 * unit / 4) { g.fillStyle = 'rgba(255,214,120,.7)'; g.fillText(String(k / 4 + 1), x + 3, h - 3); }
    }
    return true;
  }
  function ticks(g, w, h, label) {
    if (!label && gridLines(g, w, h, false)) return;
    const span = view.t1 - view.t0, steps = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
    const st = steps.find((s) => s * w / span >= 70) || 600;
    g.strokeStyle = 'rgba(255,255,255,.07)'; g.fillStyle = 'rgba(255,255,255,.45)'; g.font = '10px system-ui,sans-serif'; g.lineWidth = 1;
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
    if (song) playhead(g, w, h);
  }
  function paintRuler(g, w, h) {
    ticks(g, w, h, true);
    if (!song) return;
    const mid = 12 + (h - 12) / 2, amp = (h - 14) / 2, n = song.length, sr = song.sampleRate;
    g.fillStyle = 'rgba(170,190,215,.55)';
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
    const ks = kicks();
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
    if (!e) return;
    const { g, w, h } = fit(cv), lo = +e.min, hi = +e.max, P = 6, col = COLORS[+r.dataset.lane % COLORS.length];
    const Y = (v) => P + (1 - (v - lo) / ((hi - lo) || 1)) * (h - 2 * P);
    const alpha = l.on && !l.held ? 1 : 0.4;
    ticks(g, w, h, false);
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
      for (let x = 0; x <= w; x += 2) { const y = Y(laneAt(l, T(x, w))); x ? g.lineTo(x, y) : g.moveTo(x, y); }
      g.strokeStyle = col; g.lineWidth = 2; g.stroke();
      g.lineTo(w, h); g.lineTo(0, h); g.closePath(); g.globalAlpha = alpha * 0.15; g.fillStyle = col; g.fill(); g.globalAlpha = alpha;
      const vis = l.pts.filter((p) => { const x = X(p.t, w); return x >= -6 && x <= w + 6; });
      for (const p of vis.length <= 300 ? vis : []) {
        g.beginPath(); g.arc(X(p.t, w), Y(l.src ? laneAt(l, p.t) : p.v), lDrag && lDrag.p === p ? 6 : 4.5, 0, 7);
        g.fillStyle = '#10141c'; g.fill(); g.lineWidth = 2; g.strokeStyle = col; g.stroke();
      }
    } else { g.fillStyle = 'rgba(255,255,255,.45)'; g.font = '11px system-ui,sans-serif'; g.fillText('Click to add points', 8, h / 2 + 4); }
    g.globalAlpha = 1;
    if (touch.has(l.id)) { g.fillStyle = '#e74c3c'; g.beginPath(); g.arc(w - 10, 10, 5, 0, 7); g.fill(); }   // recording
    playhead(g, w, h);
    r.querySelector('.st-val').textContent = (+e.value).toFixed(decimals(e));
  }
  function draw() {
    // H and VJ hide Studio via CSS, leaving it open with zero-width canvases.
    if (!open || !$('stRuler').clientWidth) return;
    if (!$('ke').hidden) {
      const hit = kickAtTime(data.bank, kicks() || [], audio.time);
      const route = editor.current();
      const matching = hit.slot === bank.editing && sections.matches(hit);
      const applied = matching && (!route || hit.routes.includes(route) && route.on);
      const playing = hooks.custom && (audio.playing || offline.on);
      editor.draw(preview ? preview.age : playing && applied ? hit.age : Infinity);
      if (route) {
        const meter = $('keValue'), reading = hooks.monitor === route.id && hooks.reading;
        const unit = ['spin','geoSpeed'].includes(route.id) ? '°/s' : ['twist','rotate','hue','geoRoll','geoTravel','geoFov','geoTilt'].includes(route.id) ? '°' : '';
        const fmt = n => (+n.toFixed(unit ? 1 : 5)) + unit;
        let status = preview ? 'Test' : !playing ? 'Idle' : !applied ? 'Bypassed' : hit.age < route.ms ? 'Active' : 'Ready';
        if (reading && route.mode === 'multiply' && !reading.base) status = 'Zero base · use Target';
        else if (playing && applied && hit.intensity === 0 && !preview) status = 'Intensity 0%';
        else if (!preview && hooks.motion?.[route.id] && (route.mode==='accumulate'||route.id==='spin')) status='Stacked';
        const value = reading ? status+'  '+fmt(reading.base)+' → '+fmt(reading.result) : playing ? 'Inactive' : status;
        if (meter.textContent !== value) meter.textContent = value;
      }
      const label = $('kbPlaying'), type = data.bank.types[slots[hit.slot]];
      const text = Number.isFinite(hit.age) ? 'Last kick · '+type.name+(hit.region ? ' / '+hit.region.name : '') : '';
      if (label.textContent !== text) label.textContent = text;
      label.style.color = type.color;
    }
    drawRuler(); sections.draw(); drawKicks(); rows.querySelectorAll('.st-row[data-lane]').forEach(drawLane);
  }
  function frame() {
    if (!open) return;
    check();
    if (song && audio.playing && follow && !lDrag && !kDrag && !sections.dragging) {   // keep the playhead in view
      const t = audio.time, s = view.t1 - view.t0;
      if (t > view.t1 - 0.02 * s || t < view.t0) { view.t0 = clamp(t - 0.05 * s, 0, Math.max(0, song.duration - s)); view.t1 = view.t0 + s; }
    }
    if (scan && $('stKickInfo')) $('stKickInfo').textContent = `Analysing… ${Math.round(100 * scan.done)}%`;
    draw();
    requestAnimationFrame(frame);
  }

  // ---- view: wheel zooms around the pointer, Shift+wheel or a horizontal swipe pans ----
  function wheel(ev) {
    if (!song) return;
    ev.preventDefault();
    const w = ev.currentTarget.clientWidth, x = px(ev), D = song.duration, s = view.t1 - view.t0;
    const pan = ev.shiftKey ? ev.deltaY : ev.deltaX;
    if (Math.abs(pan) > Math.abs(ev.shiftKey ? 0 : ev.deltaY)) {
      const d = pan / w * s; view.t0 = clamp(view.t0 + d, 0, D - s); view.t1 = view.t0 + s;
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
      capture(cv, ev);
      const w = cv.clientWidth, h = +cv.getAttribute('height');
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
      const k = kickAt(cv,px(ev)); if (k) bank.context(k,ev);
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
  function laneInput(cv, l, e) {
    const P = 6;
    const val = (y, h) => clamp(+e.min + (1 - (y - P) / (h - 2 * P)) * (+e.max - +e.min), +e.min, +e.max);
    const disp = (p) => (l.src ? laneAt(l, p.t) : p.v);
    const hit = (x, y, w, h) => l.pts.find((p) => Math.hypot(X(p.t, w) - x, P + (1 - (disp(p) - +e.min) / ((+e.max - +e.min) || 1)) * (h - 2 * P) - y) < 8);
    cv.addEventListener('pointerdown', (ev) => {
      if (!song || ev.button !== 0 || (l.src && !musicCurve(l))) return;
      capture(cv, ev);
      const w = cv.clientWidth, h = +cv.getAttribute('height'), x = px(ev), y = py(ev);
      let p = hit(x, y, w, h);
      if (!p && (ev.altKey || ev.shiftKey)) {
        const t = T(x, w), i = l.pts.findIndex((a, j) => j < l.pts.length - 1 && t >= a.t && t <= l.pts[j + 1].t);
        if (i >= 0) lDrag = { seg: l.pts[i], y0: y, c0: l.pts[i].c || 0, up: l.pts[i + 1].v > l.pts[i].v };
        return;
      }
      if (!p) {
        const t = snapT(clamp(T(x, w), 0, song.duration), ev);
        p = { t, v: l.src ? valueAt(l.pts, t) || 0 : val(y, h), c: 0 };
        l.pts.push(p); l.pts.sort((a, b) => a.t - b.t);
      }
      lDrag = { p }; l.held = false; l.w = null;
      draw();
    });
    cv.addEventListener('pointermove', (ev) => {
      if (!lDrag) return;
      const w = cv.clientWidth, h = +cv.getAttribute('height');
      if (lDrag.seg) { lDrag.seg.c = clamp(lDrag.c0 + (py(ev) - lDrag.y0) / 60 * (lDrag.up ? 1 : -1), -0.95, 0.95); draw(); return; }
      const i = l.pts.indexOf(lDrag.p), lo = i > 0 ? l.pts[i - 1].t : 0, hi = i < l.pts.length - 1 ? l.pts[i + 1].t : song.duration;
      const t = clamp(snapT(T(px(ev), w), ev), lo, hi);
      lDrag.p.t = t; lDrag.p.v = l.src ? val(py(ev), h) - (baseAt(l, t) ?? 0) : val(py(ev), h);
      draw();
    });
    const end = () => { if (!lDrag) return; lDrag = null; save(); draw(); };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    cv.addEventListener('dblclick', (ev) => {
      const p = hit(px(ev), py(ev), cv.clientWidth, +cv.getAttribute('height'));
      if (p) { l.pts.splice(l.pts.indexOf(p), 1); save(); draw(); }
    });
    cv.addEventListener('wheel', wheel, { passive: false });
  }

  // ---- export / import ----
  async function exportJSON() {
    if (!song) return;
    const out = { app: 'Musical PDEs studio', v: 7, song: audio.name, duration: +song.duration.toFixed(3),
      lanes: data.lanes.map(laneOut), kicks: data.kicks, useKicks: data.useKicks, grid: data.grid, bank: data.bank, settings: captureSettings() };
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

  // ---- wiring ----
  function show(on = !open) {
    open = on; box.hidden = !on; document.body.classList.toggle('studio', on);
    $('studioBtn').setAttribute('aria-pressed', String(on));
    if (on) { check(); build(); requestAnimationFrame(frame); } else if (armed) setArm(false);
  }
  if (box) {
    $('studioBtn').addEventListener('click', () => show());
    $('keTest').onclick = () => {
      const route = editor.viewRoute();
      if (route && !offline.on) preview = {route:{...route,on:true},start:null,age:0};
    };
    $('stClose').addEventListener('click', () => show(false));
    $('stAdd').addEventListener('change', (ev: any) => {
      const id = ev.target.value; ev.target.value = ''; if (!id || !song) return;
      switchOn(id);
      const e = $(id), t = audio.time;
      data.lanes.push({ id, on: true, pts: [{ t: 0, v: +e.value, c: 0 }], held: false, w: null, src: null });   // starts flat at the current value
      if (t > 0.5) data.lanes[data.lanes.length - 1].pts.push({ t, v: +e.value, c: 0 });
      save(); build();
      rows.lastElementChild?.scrollIntoView({block:'nearest'});
    });
    $('stUseKicks').addEventListener('change', (ev: any) => { data.useKicks = ev.target.checked; prevT = null; save(); build(); });
    $('stKickReset').addEventListener('click', () => { data.kicks = null; bank.clear(); kver++; save(); build(); });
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
    $('stFillToggle').onclick = () => {
      const bar = $('stFillBar');
      bar.hidden = !bar.hidden;
      $('stFillToggle').setAttribute('aria-expanded', String(!bar.hidden));
      if (!bar.hidden && !grid()) say('Set BPM or tap to create a grid.');
    };
    $('stFillScope').onchange = e => { fillRegion = data.bank.regions[+e.target.value] || null; };
    $('stFill').onclick = fillKicks;
    $('stFillUndo').onclick = undoKickFill;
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
      const e = ev.target; if (!e?.id || e.type !== 'range' || !paramIds().has(e.id)) return;
      if (!touch.has(e.id)) lastVal.set(e.id, +e.value);
      down.add(e.id);
    }, true);
    const up = () => { for (const id of down) { const r = touch.get(id); if (r) r.last = performance.now(); } down.clear(); };
    document.addEventListener('pointerup', up, true); document.addEventListener('pointercancel', up, true);
    const ruler = $('stRuler');
    let scrub = false, slide = null;
    ruler.addEventListener('pointerdown', ev => {
      if (ev.button !== 0 || !song) return;
      capture(ruler, ev);
      if (ev.shiftKey && grid()) {
        slide = {x:px(ev), t0:grid().t0, scale:(view.t1-view.t0)/ruler.clientWidth};
        return;
      }
      scrub = true; seek(T(px(ev), ruler.clientWidth));
    });
    ruler.addEventListener('pointermove', ev => {
      if (slide) moveGrid(slide.t0 + (px(ev)-slide.x)*slide.scale, false);
      else if (scrub) seek(T(px(ev), ruler.clientWidth));
    });
    ruler.addEventListener('lostpointercapture', () => {
      if (slide) save();
      slide = null; scrub = false;
    });
    ruler.addEventListener('wheel', wheel, { passive: false });
    kickInput($('stKicks'));
    addEventListener('keydown', (ev: any) => {
      if (ev.target.tagName === 'INPUT' && ev.target.type !== 'range' && ev.target.type !== 'checkbox') return;
      if (ev.target.tagName === 'SELECT' && ev.target.id !== 'kbSelect' && ev.target.id !== 'kbEdit') return;
      if (open && song && !scan && !ev.ctrlKey && !ev.metaKey && !ev.altKey && !ev.repeat) {
        if (/^[1-9]$/.test(ev.key) && bank.selected.size) { ev.preventDefault(); bank.assign(+ev.key-1); }
        if (ev.key === 'Escape') { bank.clear(); bank.render(); editor.refresh(); }
      }
      if ((ev.key === 's' || ev.key === 'S') && !ev.ctrlKey && !ev.metaKey && !ev.altKey) show();
    });
    addEventListener('resize', draw);
  }
  // src/render.ts: the song starts over (lanes write again from their first point, the kick track from 0:00)
  function rewind() {
    check();
    for (const l of data.lanes) { l.held = false; l.w = null; }
    prevT = null; motion = null; preview = null; trigger = kickAtTime(data.bank, [], 0);
    if (open) build();
  }
  return { show, rewind, captureSettings, applySettings, get song() { return song; }, get open() { return open; }, get data() { return data; }, get kicks() { return kicks(); }, get found() { return found; },
    get scanning() { return !!scan; }, get featScanning() { return !!fscan; }, get feats() { return feats; }, get view() { return view; }, get armed() { return armed; },
    grid, valueAt, laneAt, baseAt, simplify, estimateGrid, setArm, bake };
})();
window.__viz.studio = studio;
