import './lab.ts';   // load order: the previous module first (see src/main.ts)
// ---------------------------------------------------------------------------
// Studio: a timeline editor under the picture for the loaded song.
// - Kick track: the song's kicks, found by the same detector as live playback (src/kick.ts) run over the decoded
//   buffer in slices after the song loads. Kicks can be added, moved (time and strength) and deleted. While
//   "Use these kicks" is on and the track is ready, it replaces the live detector (hooks.kicks, src/audio.ts).
// - Automation lanes: breakpoint curves over song time for any preset slider. A lane writes its slider's value
//   before each step (hooks.step, src/sim.ts), the way MIDI does (set the value, fire 'input'). If anything
//   else moves the slider (hand, MIDI, a preset), the lane pauses until "Back to lanes", as in a DAW.
// Lanes and edited kicks are stored per song (name + duration) in localStorage, and export/import as JSON.
// ---------------------------------------------------------------------------
import { $, clamp } from './config.ts';
import { KickDetector, KICK, kickBiquad } from './kick.ts';
import { audio } from './audio.ts';
import { hooks } from './state.ts';
import { fmtT, waveform } from './ui.ts';
import { midi } from './midiui.ts';
import { saveBlob } from './desktop.ts';

// The detector reports a kick ~28 ms after its onset (median over 15 songs, src/kick.ts). The track shows
// onsets (where the kick is in the waveform) and fires each one LAT later, as live detection would.
const LAT = 0.028;
const LS = 'stp.studio.v1';
const COLORS = ['#7fe0ff', '#ff8f6b', '#b59cff', '#8fe39a', '#ffd678', '#ff7fb8'];
const ROW = { ruler: 54, kicks: 54, lane: 66 };
const strength = (rk) => Math.min(3, 1 + (rk - KICK.rise) / 6);   // the kick strength the simulation uses (audio.ts)
const SCAN_WORKER = `const KICK = ${JSON.stringify(KICK)};
const kickBiquad = ${kickBiquad.toString()};
const KickDetector = ${KickDetector.toString()};
let det, pk, bin, n;
onmessage = (e) => {
  const d = e.data;
  if (d.sr) { det = new KickDetector(d.sr); bin = d.bin; n = d.n; pk = new Float32Array(Math.ceil(n / bin)); return; }
  if (d.end) { postMessage({ kicks: det.out, peaks: pk }, [pk.buffer]); return; }
  const m = d.m; det.push(m);
  for (let i = 0; i < m.length; i++) { const j = ((d.pos + i) / bin) | 0, a = Math.abs(m[i]); if (a > pk[j]) pk[j] = a; }
  postMessage({ done: (d.pos + m.length) / n });
};`;

export const studio: any = (() => {
  let song = null, key = '';                // the buffer the data below belongs to
  let data = { lanes: [], kicks: null, useKicks: true };   // kicks: [[onset, rk]] once edited, else null
  let found = null, scan = null;            // found: the analysed kicks [[onset, rk]]; scan: progress of the pass
  let peaks = null, binHz = 200;            // waveform: max |x| per 5 ms bin
  let view = { t0: 0, t1: 1 }, open = false, follow = true;
  let prevT = null;                         // song time of the last kick-track call
  const kicks = () => data.kicks || found;
  const say = (s) => { const m = $('stMsg'); if (m) m.textContent = s; };

  // ---- per-song storage ----
  const all = () => { try { return JSON.parse(localStorage.getItem(LS)) || {}; } catch { return {}; } };
  function save() {
    if (!key) return;
    const a = all();
    if (data.lanes.length || data.kicks || !data.useKicks)
      a[key] = { lanes: data.lanes.map(({ id, on, pts }) => ({ id, on, pts })), kicks: data.kicks, useKicks: data.useKicks };
    else delete a[key];
    try { localStorage.setItem(LS, JSON.stringify(a)); } catch { say('Could not save: browser storage is full.'); }
  }
  function adopt(d) {
    data = { lanes: (d?.lanes || []).filter((l) => $(l.id)).map((l) => ({ id: l.id, on: l.on !== false, pts: l.pts || [], held: false, w: null })),
      kicks: d?.kicks || null, useKicks: d?.useKicks !== false };
  }

  // ---- song change: load its data, scan its kicks and peaks in slices ----
  function check() {
    if (audio.buffer === song) return;
    song = audio.buffer; key = song ? `${audio.name}|${song.duration.toFixed(2)}` : '';
    adopt(all()[key]); found = null; peaks = null; prevT = null;
    view = { t0: 0, t1: song ? song.duration : 1 };
    if (song) analyse(song);
    build();
  }
  // The pass runs in a worker built from the detector's own source (as the kick worklet is); the page only mixes
  // each 10 s chunk to mono and hands it over. Without workers it runs here in ≤ 4 ms slices.
  function analyse(buf) {
    const sr = buf.sampleRate, n = buf.length, ch = Array.from({ length: buf.numberOfChannels }, (_, c) => buf.getChannelData(c));
    const bin = Math.round(sr / binHz), my = scan = { done: 0 }, chunk = sr * 10;
    const finish = (ks, pk) => {
      if (scan !== my || song !== buf) return;
      found = ks.map((k) => [Math.max(0, k.t - LAT), k.rk]); peaks = pk; scan = null; prevT = null;
      if (open) { build(); draw(); }
    };
    const mix = (a, b) => { const m = new Float32Array(b - a); for (const d of ch) for (let i = a; i < b; i++) m[i - a] += d[i] / ch.length; return m; };
    let w = null;
    try { w = new Worker(URL.createObjectURL(new Blob([SCAN_WORKER], { type: 'application/javascript' }))); } catch (e) { w = null; }
    if (w) {
      w.onmessage = (e) => {
        if (e.data.done !== undefined) { my.done = e.data.done; return; }
        finish(e.data.kicks, e.data.peaks); w.terminate();
      };
      w.onerror = () => { w.terminate(); if (scan === my) slices(); };
      w.postMessage({ sr, n, bin });
      let pos = 0;
      const feed = () => {
        if (scan !== my || song !== buf) { w.terminate(); return; }
        for (let k = 0; k < 3 && pos < n; k++) { const b = Math.min(n, pos + chunk), m = mix(pos, b); w.postMessage({ pos, m }, [m.buffer]); pos = b; }
        if (pos < n) setTimeout(feed, 0); else w.postMessage({ end: true });
      };
      feed();
      return;
    }
    slices();
    function slices() {
      const det = new KickDetector(sr), pk = new Float32Array(Math.ceil(n / bin)), slice = Math.round(sr / 4);
      let pos = 0;
      const work = () => {
        if (scan !== my || song !== buf) return;
        const t0 = performance.now();
        while (pos < n && performance.now() - t0 < 4) {
          const b = Math.min(n, pos + slice), m = mix(pos, b);
          det.push(m);
          for (let i = pos; i < b; i++) { const j = (i / bin) | 0, a = Math.abs(m[i - pos]); if (a > pk[j]) pk[j] = a; }
          pos = b;
        }
        my.done = pos / n;
        if (pos < n) setTimeout(work, 0); else finish(det.out, pk);
      };
      work();
    }
  }

  // ---- kick track → simulation (hooks.kicks, called once per step while the song plays) ----
  hooks.kicks = () => {
    check();
    const ks = kicks();
    if (!data.useKicks || !ks || !song) { prevT = null; return null; }
    const t = audio.time, D = song.duration, out = [];
    if (prevT !== null) {
      const due = (a, b) => { for (const [on, rk] of ks) { const f = on + LAT; if (f > a && f <= b) out.push({ t: f, rk }); } };
      if (t >= prevT && t - prevT < 0.25) due(prevT, t);
      else if (audio.loop && t < prevT && t + D - prevT < 0.25) { due(prevT, D); due(-1, t); }   // looped around
    }
    prevT = t;
    return out;
  };

  // ---- automation lanes → sliders (hooks.step, before each step) ----
  const shape = (u, c) => { const k = c * 6; return Math.abs(k) < 1e-3 ? u : (Math.exp(k * u) - 1) / (Math.exp(k) - 1); };
  function valueAt(pts, t) {
    if (!pts.length) return null;
    if (t <= pts[0].t) return pts[0].v;
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1];
      if (t <= b.t) return a.v + (b.v - a.v) * shape((t - a.t) / Math.max(1e-9, b.t - a.t), a.c || 0);
    }
    return pts[pts.length - 1].v;
  }
  hooks.step = () => {
    check();
    if (!song) return;
    const t = audio.time;
    for (const l of data.lanes) {
      if (!l.on || !l.pts.length) { l.w = null; continue; }
      const e = $(l.id); if (!e) continue;
      if (l.held) continue;
      if (l.w !== null && Math.abs(+e.value - l.w) > 1e-9) { l.held = true; if (open) build(); continue; }   // someone else moved it
      const v = valueAt(l.pts, t), before = +e.value;
      e.value = v; l.w = +e.value;                                  // the browser snaps to the slider's step
      if (l.w !== before) e.dispatchEvent(new Event('input', { bubbles: true }));
    }
  };

  // ---- the parameters a lane can drive: the preset sliders, by panel section ----
  function params() {
    return midi.params.filter((id) => $(id)?.type === 'range').map((id) => {
      const e = $(id), lab = document.querySelector(`label[for="${id}"]`)?.textContent || e.closest('.row')?.querySelector('label')?.textContent || id;
      const sec = e.closest('.sec')?.querySelector('.sec-t span')?.textContent || 'Other';
      return { id, label: lab.trim(), sec: sec.trim() };
    });
  }
  const nameOf = (id) => { const p = params().find((x) => x.id === id); return p ? p.label : id; };

  // ---- DOM ----
  const box = $('studio'), rows = $('stRows');
  const capture = (el, ev) => { try { el.setPointerCapture(ev.pointerId); } catch (e) {} };
  // pointer position in the canvas (from client coordinates: works for captured and synthetic events alike)
  const px = (ev) => ev.clientX - ev.currentTarget.getBoundingClientRect().left, py = (ev) => ev.clientY - ev.currentTarget.getBoundingClientRect().top;
  const X = (t, w) => (t - view.t0) / (view.t1 - view.t0) * w;
  const T = (x, w) => view.t0 + x / w * (view.t1 - view.t0);
  function laneRow(l, i) {
    const e = $(l.id), col = COLORS[i % COLORS.length];
    const r = document.createElement('div'); r.className = 'st-row'; r.dataset.lane = String(i);
    r.innerHTML = `<div class="st-head"><label class="st-on"><input type="checkbox" ${l.on ? 'checked' : ''}><span class="st-sw" style="background:${col}"></span></label>
      <div class="st-name"><b></b><span class="st-val"></span>
      <button class="st-back" ${l.held ? '' : 'hidden'} title="This slider was moved by hand. Follow the lane again.">Back to lane</button></div>
      <button class="st-x" aria-label="Remove lane" title="Remove lane">×</button></div><canvas height="${ROW.lane}"></canvas>`;
    r.querySelector('b').textContent = nameOf(l.id);
    (r.querySelector('.st-val') as HTMLElement).dataset.id = l.id;
    r.querySelector('input').addEventListener('change', (ev: any) => { l.on = ev.target.checked; l.w = null; l.held = false; save(); build(); });
    r.querySelector('.st-back').addEventListener('click', () => { l.held = false; l.w = null; build(); });
    r.querySelector('.st-x').addEventListener('click', () => { data.lanes.splice(i, 1); save(); build(); });
    const cv = r.querySelector('canvas'); laneInput(cv, l, e, col);
    return r;
  }
  function build() {
    if (!box) return;
    $('stSong').textContent = song ? audio.name : 'No song loaded'; say('');
    const ks = kicks();
    $('stKickInfo').textContent = !song ? '' : scan ? `Finding kicks… ${Math.round(100 * scan.done)}%` : `${ks ? ks.length : 0} kicks${data.kicks ? ' (edited)' : ''}`;
    $('stUseKicks').checked = data.useKicks;
    $('stKickReset').hidden = !data.kicks;
    const held = data.lanes.filter((l) => l.held).length;
    $('stBackAll').hidden = !held; $('stBackAll').textContent = held > 1 ? `Back to lanes (${held})` : 'Back to lanes';
    // lane picker: sliders without a lane, grouped by section
    const used = new Set(data.lanes.map((l) => l.id)), groups = new Map();
    for (const p of params()) if (!used.has(p.id)) { if (!groups.has(p.sec)) groups.set(p.sec, []); groups.get(p.sec).push(p); }
    const sel = $('stAdd'); sel.innerHTML = '<option value="">+ Lane…</option>';
    for (const [sec, ps] of groups) {
      const g = document.createElement('optgroup'); g.label = sec;
      for (const p of ps) { const o = document.createElement('option'); o.value = p.id; o.textContent = p.label; g.appendChild(o); }
      sel.appendChild(g);
    }
    sel.disabled = !song;
    rows.querySelectorAll('.st-row[data-lane]').forEach((r) => r.remove());
    data.lanes.forEach((l, i) => rows.appendChild(laneRow(l, i)));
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
  function ticks(g, w, h, label) {
    const span = view.t1 - view.t0, steps = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
    const st = steps.find((s) => s * w / span >= 70) || 600;
    g.strokeStyle = 'rgba(255,255,255,.07)'; g.fillStyle = 'rgba(255,255,255,.45)'; g.font = '10px system-ui,sans-serif'; g.lineWidth = 1;
    for (let t = Math.ceil(view.t0 / st) * st; t <= view.t1; t += st) {
      const x = Math.round(X(t, w)) + 0.5; g.beginPath(); g.moveTo(x, label ? 12 : 0); g.lineTo(x, h); g.stroke();
      if (label) g.fillText(st < 1 ? t.toFixed(st < 0.1 ? 2 : 1) + ' s' : fmtT(t), x + 3, 10);
    }
  }
  function playhead(g, w, h) { const x = X(audio.time, w); if (x >= 0 && x <= w) { g.fillStyle = '#fff'; g.fillRect(Math.round(x) - 1, 0, 2, h); } }
  let wcache = null, wkey = '';   // the ruler without the playhead, redrawn only when the view changes
  function drawRuler() {
    const cv = $('stRuler'), { g, w, h } = fit(cv), k = [view.t0, view.t1, cv.width, cv.height, !!peaks, song && audio.name].join();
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
      g.fillStyle = data.useKicks ? '#ffd678' : 'rgba(255,214,120,.4)';
      for (const [on, rk] of ks) {
        const x = X(on, w); if (x < -3 || x > w + 3) continue;
        const bh = (h - 8) * strength(rk) / 3;
        g.fillRect(Math.round(x) - 1, h - 4 - bh, kDrag && kDrag.k[0] === on ? 4 : 2, bh);
      }
    }
    playhead(g, w, h);
  }
  function drawLane(r) {
    const l = data.lanes[+r.dataset.lane], e = $(l.id), cv = r.querySelector('canvas');
    if (!e) return;
    const { g, w, h } = fit(cv), lo = +e.min, hi = +e.max, P = 6, col = COLORS[+r.dataset.lane % COLORS.length];
    const Y = (v) => P + (1 - (v - lo) / ((hi - lo) || 1)) * (h - 2 * P);
    ticks(g, w, h, false);
    g.globalAlpha = l.on && !l.held ? 1 : 0.4;
    if (l.pts.length) {
      g.beginPath();
      for (let x = 0; x <= w; x += 2) { const y = Y(valueAt(l.pts, T(x, w))); x ? g.lineTo(x, y) : g.moveTo(x, y); }
      g.strokeStyle = col; g.lineWidth = 2; g.stroke();
      g.lineTo(w, h); g.lineTo(0, h); g.closePath(); g.globalAlpha *= 0.15; g.fillStyle = col; g.fill(); g.globalAlpha = l.on && !l.held ? 1 : 0.4;
      for (const p of l.pts) {
        const x = X(p.t, w); if (x < -6 || x > w + 6) continue;
        g.beginPath(); g.arc(x, Y(p.v), lDrag && lDrag.p === p ? 6 : 4.5, 0, 7); g.fillStyle = '#10141c'; g.fill(); g.lineWidth = 2; g.strokeStyle = col; g.stroke();
      }
    } else { g.fillStyle = 'rgba(255,255,255,.45)'; g.font = '11px system-ui,sans-serif'; g.fillText('Click to add points', 8, h / 2 + 4); }
    g.globalAlpha = 1;
    playhead(g, w, h);
    const out = r.querySelector('.st-val'); out.textContent = (+e.value).toFixed(Math.max(0, Math.min(4, -Math.floor(Math.log10(+e.step || 1)))));
  }
  function draw() {
    if (!open) return;
    drawRuler(); drawKicks(); rows.querySelectorAll('.st-row[data-lane]').forEach(drawLane);
  }
  function frame() {
    if (!open) return;
    check();
    if (song && audio.playing && follow && !lDrag && !kDrag) {   // keep the playhead in view
      const t = audio.time, s = view.t1 - view.t0;
      if (t > view.t1 - 0.02 * s || t < view.t0) { view.t0 = clamp(t - 0.05 * s, 0, Math.max(0, song.duration - s)); view.t1 = view.t0 + s; }
    }
    if (scan && $('stKickInfo')) $('stKickInfo').textContent = `Finding kicks… ${Math.round(100 * scan.done)}%`;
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
  function editKicks() { if (!data.kicks) data.kicks = (found || []).map((k) => k.slice()); return data.kicks; }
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
      const w = cv.clientWidth, h = +cv.getAttribute('height'), ks = editKicks();
      let k = kickAt(cv, px(ev));
      if (k) k = ks.find((q) => q[0] === k[0] && q[1] === k[1]) || k;
      else {
        const rks = ks.map((q) => q[1]).sort((a, b) => a - b), med = rks.length ? rks[rks.length >> 1] : KICK.rise + 6;
        k = [clamp(T(px(ev), w), 0, song.duration), med]; ks.push(k); ks.sort((a, b) => a[0] - b[0]);
      }
      kDrag = { k, x0: px(ev), y0: py(ev), t0: k[0], moved: false, h };
      draw();
    });
    cv.addEventListener('pointermove', (ev) => {
      if (!kDrag) return;
      const w = cv.clientWidth, dx = px(ev) - kDrag.x0, dy = py(ev) - kDrag.y0;
      if (!kDrag.moved && Math.hypot(dx, dy) < 3) return;
      kDrag.moved = true;
      kDrag.k[0] = clamp(kDrag.t0 + dx / w * (view.t1 - view.t0), 0, song.duration);
      if (Math.abs(dy) > 4) kDrag.k[1] = rkFor(py(ev), kDrag.h);
      draw();
    });
    const end = () => { if (!kDrag) return; data.kicks.sort((a, b) => a[0] - b[0]); kDrag = null; save(); build(); };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    cv.addEventListener('dblclick', (ev) => {
      if (!song || scan) return;
      const k = kickAt(cv, px(ev)); if (!k) return;
      const ks = editKicks(), i = ks.findIndex((q) => q[0] === k[0] && q[1] === k[1]); if (i >= 0) ks.splice(i, 1);
      save(); build();
    });
    cv.addEventListener('wheel', wheel, { passive: false });
  }

  // ---- lane editing: click adds, drag moves, double-click deletes, Alt/Shift-drag a segment curves it ----
  let lDrag = null;
  function laneInput(cv, l, e, col) {
    const P = 6;
    const val = (y, h) => clamp(+e.min + (1 - (y - P) / (h - 2 * P)) * (+e.max - +e.min), +e.min, +e.max);
    const hit = (x, y, w, h) => l.pts.find((p) => Math.hypot(X(p.t, w) - x, P + (1 - (p.v - +e.min) / ((+e.max - +e.min) || 1)) * (h - 2 * P) - y) < 8);
    cv.addEventListener('pointerdown', (ev) => {
      if (!song || ev.button !== 0) return;
      capture(cv, ev);
      const w = cv.clientWidth, h = +cv.getAttribute('height'), x = px(ev), y = py(ev);
      let p = hit(x, y, w, h);
      if (!p && (ev.altKey || ev.shiftKey)) {
        const t = T(x, w), i = l.pts.findIndex((a, j) => j < l.pts.length - 1 && t >= a.t && t <= l.pts[j + 1].t);
        if (i >= 0) lDrag = { seg: l.pts[i], y0: y, c0: l.pts[i].c || 0, up: l.pts[i + 1].v > l.pts[i].v };
        return;
      }
      if (!p) { p = { t: clamp(T(x, w), 0, song.duration), v: val(y, h), c: 0 }; l.pts.push(p); l.pts.sort((a, b) => a.t - b.t); }
      lDrag = { p }; l.held = false; l.w = null;
      draw();
    });
    cv.addEventListener('pointermove', (ev) => {
      if (!lDrag) return;
      const w = cv.clientWidth, h = +cv.getAttribute('height');
      if (lDrag.seg) { lDrag.seg.c = clamp(lDrag.c0 + (py(ev) - lDrag.y0) / 60 * (lDrag.up ? 1 : -1), -0.95, 0.95); draw(); return; }
      const i = l.pts.indexOf(lDrag.p), lo = i > 0 ? l.pts[i - 1].t : 0, hi = i < l.pts.length - 1 ? l.pts[i + 1].t : song.duration;
      lDrag.p.t = clamp(T(px(ev), w), lo, hi); lDrag.p.v = val(py(ev), h);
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
    const out = { app: 'Musical PDEs studio', v: 1, song: audio.name, duration: +song.duration.toFixed(3),
      lanes: data.lanes.map(({ id, on, pts }) => ({ id, on, pts })), kicks: data.kicks, useKicks: data.useKicks };
    const name = (audio.name.replace(/\.[^.]+$/, '') || 'song').replace(/[\\/:*?"<>|]+/g, '_') + ' – studio.json';
    await saveBlob(new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' }), name);
  }
  async function importJSON(file) {
    try {
      const d = JSON.parse(await file.text());
      if (!d || !Array.isArray(d.lanes)) throw Error('not a studio file');
      if (song && Math.abs((d.duration || 0) - song.duration) > 1)
        say(`That file was made for a ${fmtT(d.duration)} song; this one is ${fmtT(song.duration)}.`);
      adopt(d); save(); build();
    } catch (e) { say('Could not read that file.'); }
  }

  // ---- wiring ----
  function show(on = !open) {
    open = on; box.hidden = !on; document.body.classList.toggle('studio', on);
    $('studioBtn').setAttribute('aria-pressed', String(on));
    if (on) { check(); build(); requestAnimationFrame(frame); }
  }
  if (box) {
    $('studioBtn').addEventListener('click', () => show());
    $('stClose').addEventListener('click', () => show(false));
    $('stAdd').addEventListener('change', (ev: any) => {
      const id = ev.target.value; ev.target.value = ''; if (!id || !song) return;
      const e = $(id), t = audio.time;
      data.lanes.push({ id, on: true, pts: [{ t: 0, v: +e.value, c: 0 }], held: false, w: null });   // starts flat at the current value
      if (t > 0.5) data.lanes[data.lanes.length - 1].pts.push({ t, v: +e.value, c: 0 });
      save(); build();
    });
    $('stUseKicks').addEventListener('change', (ev: any) => { data.useKicks = ev.target.checked; prevT = null; save(); build(); });
    $('stKickReset').addEventListener('click', () => { data.kicks = null; save(); build(); });
    $('stBackAll').addEventListener('click', () => { for (const l of data.lanes) { l.held = false; l.w = null; } build(); });
    $('stZoomIn').addEventListener('click', () => zoom(0.5));
    $('stZoomOut').addEventListener('click', () => zoom(2));
    $('stFit').addEventListener('click', () => { if (song) { view = { t0: 0, t1: song.duration }; follow = true; draw(); } });
    $('stExport').addEventListener('click', exportJSON);
    $('stImport').addEventListener('click', () => $('stFile').click());
    $('stFile').addEventListener('change', (ev: any) => { const f = ev.target.files[0]; ev.target.value = ''; if (f) importJSON(f); });
    const ruler = $('stRuler');
    let scrub = false;
    ruler.addEventListener('pointerdown', (ev) => { if (ev.button !== 0) return; scrub = true; capture(ruler, ev); seek(T(px(ev), ruler.clientWidth)); });
    ruler.addEventListener('pointermove', (ev) => { if (scrub) seek(T(px(ev), ruler.clientWidth)); });
    ruler.addEventListener('pointerup', () => { scrub = false; });
    ruler.addEventListener('wheel', wheel, { passive: false });
    kickInput($('stKicks'));
    addEventListener('keydown', (ev: any) => {
      if (ev.target.tagName === 'INPUT' && ev.target.type !== 'range' && ev.target.type !== 'checkbox') return;
      if (ev.target.tagName === 'SELECT') return;
      if ((ev.key === 's' || ev.key === 'S') && !ev.ctrlKey && !ev.metaKey && !ev.altKey) show();
    });
    addEventListener('resize', draw);
  }
  return { show, get open() { return open; }, get data() { return data; }, get kicks() { return kicks(); }, get found() { return found; },
    get scanning() { return !!scan; }, valueAt, get view() { return view; } };
})();
window.__viz.studio = studio;
