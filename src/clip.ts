// Clip export: a stretch of the song, chosen on the waveform, as a short video in the shape of a post. While the row
// is open the picture itself takes that shape (`shape` in src/ui.ts), so the preview is framed as the file will be.
// Export goes through the HD render at the grids in use; without WebGPU it records the stretch live.
import { $, clamp } from './config.ts';
import { audio } from './audio.ts';
import { hooks } from './state.ts';
import { setGrids, wgActive, wgx } from './gpu.ts';
import { fmtT, resize, shape } from './ui.ts';
import { rec } from './rec.ts';
import { studio } from './studio.ts';
import { clipLength, findDrops, snapTo } from './clipmath.ts';

window.__viz.clip = (() => {
  const LS = 'stp.clip.v1', render = window.__viz.render;
  const SIZES = { '9:16': [1080, 1920], '4:5': [1080, 1350], '1:1': [1080, 1080], '16:9': [1920, 1080] };
  // Always 60 simulation steps per second, as on screen. Bitrates: what uploads take without a second heavy squeeze.
  const KINDS = {
    post: { fps: 30, steps: 2, bitrate: 25e6 },
    post60: { fps: 60, steps: 1, bitrate: 40e6 },
    edit: { fps: 60, steps: 1, quantizer: 20 },
    draft: { fps: 30, steps: 2, bitrate: 10e6, scale: .5 },
  };
  const WARMUP = 15;   // seconds simulated before the clip, for the pattern to grow in
  const st = { shape: '9:16', len: 15, kind: 'post', snap: true, loop: true, songs: {} };
  try { Object.assign(st, JSON.parse(localStorage.getItem(LS))); } catch {}
  if (!(st.shape in SIZES)) st.shape = '9:16';
  if (!(st.kind in KINDS)) st.kind = 'post';
  const store = () => { try { localStorage.setItem(LS, JSON.stringify(st)); } catch {} };

  const bar = $('clipBar'), lane = $('clipLane'), sel = $('clipSel'), info = $('clipInfo'), exportBtn = $('clipExport');
  let open = false, song = null, from = 0, to = 0, auto = false, drops = null, nth = -1, held = false, shown = '', recording = false;

  const key = () => `${audio.name}|${song.duration.toFixed(2)}`;
  const barLen = () => { const G = hooks.grid(); return G ? 240 / G.bpm : 0; };
  const snap = (t: number, free = false) => {
    const G = st.snap && !free && hooks.grid();
    return clamp(G ? snapTo(t, G.t0, 240 / G.bpm, song.duration) : t, 0, song.duration);
  };
  const wanted = () => Math.min(song.duration, clipLength(st.len || to - from, st.snap && st.len ? barLen() : 0));

  function loopNow() { audio.setRange(open && song && st.loop && !rec.on ? [from, to] : null); }
  // The clip was placed: hear it from its start unless the playhead is already inside it.
  function settle() {
    loopNow();
    if (audio.time < from || audio.time >= to) { if (audio.playing) audio.play(from); else audio.offset = from; }
    st.songs[key()] = [from, to]; store(); draw();
  }
  function place(t: number, free = false) {   // keep the length, start at t
    const len = wanted();
    from = clamp(snap(t, free), 0, Math.max(0, song.duration - len)); to = from + len;
  }
  function moveEdge(i: number, t: number, free = false) {
    const min = Math.min(1, song.duration);
    if (i) to = clamp(snap(t, free), from + min, song.duration); else from = clamp(snap(t, free), 0, to - min);
    st.len = 0; auto = false; draw();
  }
  function find() {
    if (!drops) {
      const f = studio.feats; if (!f) return false;
      drops = findDrops(f.b0, f.b1, song.duration); nth = -1;
    }
    if (!drops.length) return false;
    nth = (nth + 1) % drops.length;
    if (!st.len) st.len = 15;
    // about a quarter of the clip before the drop
    const lead = wanted() / 4, b = st.snap && barLen();
    place(drops[nth] - (b ? Math.max(1, Math.round(lead / b)) * b : lead));
    return true;
  }

  function draw() {
    const D = song?.duration || 1, busy = render.busy || rec.on;
    const bars = song && barLen() ? (to - from) / barLen() : 0, whole = Math.abs(bars - Math.round(bars)) < .02 && Math.round(bars);
    const text = !song ? 'Load a song first' : `${fmtT(from)}–${fmtT(to)} · ${(to - from).toFixed(1)} s${whole ? ` · ${whole} bar${whole > 1 ? 's' : ''}` : ''}`;
    const next = [from / D, to / D, text, busy, st.len].join();
    if (next === shown) return;
    shown = next;
    (lane.firstElementChild as HTMLElement).style.width = 100 * from / D + '%'; sel.style.width = 100 * (to - from) / D + '%';
    lane.hidden = !song; info.textContent = text; sel.setAttribute('aria-label', 'Clip, ' + text);
    $('clipLen').value = String(st.len);
    exportBtn.disabled = !song || busy; $('clipFind').disabled = !song;
  }
  function tick() {
    if (!open) return;
    if (document.body.classList.contains('vj')) return show(false);   // the projected picture keeps the screen's shape
    if (audio.buffer !== song && !render.busy) {
      song = audio.buffer; drops = null; held = false;
      if (song) {
        studio.check();
        const old = st.songs[key()]; auto = !old;
        if (old) [from, to] = old; else { from = to = 0; if (!st.len) st.len = 15; place(0); }
        loopNow();
      }
    }
    // a new song: go to its biggest drop once it has been analysed, unless a hand was faster
    if (song && auto && !held && studio.feats && !studio.scanning) { auto = false; if (!find()) place(0); settle(); }
    if (recording && !rec.on) { recording = false; settle(); }
    draw();
    requestAnimationFrame(tick);
  }
  function show(on = !open) {
    if (on === open || render.busy) return;
    open = on; bar.hidden = !on; document.body.classList.toggle('clip', on);
    $('clipBtn').setAttribute('aria-pressed', String(on));
    if (on) { song = null; shown = ''; rec.closeMenu(); tick(); } else { lane.hidden = true; loopNow(); }
    reshape();
  }
  function reshape() {
    const [w, h] = SIZES[st.shape];
    shape.aspect = open ? w / h : 0;
    for (const b of $('clipShape').children) b.setAttribute('aria-checked', String(b.dataset.s === st.shape));
    dispatchEvent(new Event('resize'));   // the canvases, Studio's columns and the crop mask follow
  }

  async function exportClip() {
    if (!song || render.busy || rec.on) return;
    const K: any = KINDS[st.kind], scale = K.scale || 1, [w, h] = SIZES[st.shape].map((x) => 2 * Math.round(x * scale / 2));
    const at = (t: number) => Math.round(t * K.fps) / K.fps;   // sound and picture start on the same frame
    const a = at(from), b = Math.min(at(to), Math.floor(song.duration * K.fps) / K.fps);
    if (!wgActive()) {
      recording = true;
      await rec.begin({ span: [a, b] });
      if (!rec.on) recording = false;
      return;
    }
    const base = (audio.name.replace(/\.[^.]+$/, '') || 'song').replace(/[\\/:*?"<>|]+/g, '_');
    const name = `${base} ${fmtT(a).replace(':', '.')} ${st.shape.replace(':', 'x')}${st.kind === 'post' ? '' : ' ' + st.kind}.mp4`;
    const grids = setGrids({});   // the grids in use: another chemistry grid would change the size of the pattern
    const { fps, steps, bitrate = 40e6, quantizer = null } = K;
    const job = render.save({ from: a, to: b, width: w, height: h, fps, steps, bitrate, quantizer, chem: grids.chem, flow: grids.flow, warmup: WARMUP, name });
    draw();
    await job;
    if (open) settle();
  }

  // ---- the clip on the waveform: drag it, drag an end, or drag anywhere else to draw a new one; a click moves the playhead ----
  let drag = null;
  const timeAt = (ev) => { const r = lane.getBoundingClientRect(); return clamp((ev.clientX - r.left) / r.width, 0, 1) * song.duration; };
  lane.addEventListener('pointerdown', (ev: any) => {
    if (ev.button !== 0 || !song || render.busy || rec.on) return;
    const edge = ev.target.dataset.edge, t = timeAt(ev);
    drag = { x: ev.clientX, t, edge: edge === undefined ? null : +edge, grab: sel.contains(ev.target) ? t - from : null, moved: false };
    lane.setPointerCapture(ev.pointerId);
  });
  lane.addEventListener('pointermove', (ev: any) => {
    if (!drag || !drag.moved && Math.abs(ev.clientX - drag.x) < 4) return;
    drag.moved = held = true; auto = false;
    const t = timeAt(ev);
    if (drag.edge !== null) moveEdge(drag.edge, t, ev.altKey);
    else if (drag.grab !== null) place(t - drag.grab, ev.altKey);
    else {
      const a = snap(Math.min(t, drag.t), ev.altKey), b = snap(Math.max(t, drag.t), ev.altKey);
      if (b - a >= Math.min(1, song.duration)) { from = a; to = b; st.len = 0; }
    }
    draw();
  });
  lane.addEventListener('lostpointercapture', () => {
    const d = drag; drag = null;
    if (!d || !song) return;
    if (d.moved) return settle();
    if (d.edge !== null) return;
    if (audio.playing) audio.play(d.t); else audio.offset = d.t;
  });
  sel.addEventListener('keydown', (ev: any) => {
    const s = { ArrowLeft: -1, ArrowRight: 1 }[ev.key];
    if (!s || !song || render.busy || rec.on) return;
    ev.preventDefault(); ev.stopPropagation();
    const by = s * (st.snap && barLen() || .5);
    if (ev.shiftKey) moveEdge(1, to + by); else { auto = false; place(from + by); }
    settle();
  });
  // the same clip on Studio's song row (src/studio.ts)
  hooks.clip = { range: () => open && song ? [from, to] : null, drag: (i, t, free) => { if (!render.busy && !rec.on) moveEdge(i, t, free); }, done: () => { if (!render.busy && !rec.on) settle(); } };

  $('clipBtn').onclick = () => show();
  $('clipClose').onclick = () => { show(false); $('clipBtn').focus(); };
  for (const b of $('clipShape').children) b.onclick = () => { if (render.busy || rec.on) return; st.shape = b.dataset.s; store(); reshape(); };
  $('clipLen').onchange = (ev) => { st.len = +ev.target.value; if (song && st.len) { auto = false; place(from); settle(); } store(); };
  $('clipFor').value = st.kind; $('clipFor').onchange = (ev) => { st.kind = ev.target.value; store(); };
  $('clipSnap').checked = st.snap; $('clipSnap').onchange = (ev) => { st.snap = ev.target.checked; if (song && st.snap) { place(from); settle(); } store(); };
  $('clipLoop').checked = st.loop; $('clipLoop').onchange = (ev) => { st.loop = ev.target.checked; loopNow(); store(); };
  $('clipFind').onclick = () => {
    auto = false;
    if (find()) settle();
    else $('status').textContent = studio.feats ? 'No clear drop in this song: drag the clip where you want it.' : 'Still analysing the song…';
  };
  exportBtn.onclick = exportClip;
  wgx.ready.then(() => { if (!wgActive()) exportBtn.title = 'Plays the clip once and records it live, since this browser has no WebGPU'; });
  return { show, find, place: (t) => { auto = false; place(t); settle(); }, exportClip, get range() { return [from, to]; }, get drops() { return drops; }, st };
})();
