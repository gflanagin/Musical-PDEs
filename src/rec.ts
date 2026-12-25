import './vj.ts';   // load order: the previous module first (see src/main.ts)
import { $ } from './config.ts';
import { audio } from './audio.ts';
import { canvas, state, wgActive, wgx } from './gpu.ts';
import { step } from './sim.ts';
import { fmtT, start, ui } from './ui.ts';
import { loop } from './boot.ts';
import { vj } from './vj.ts';
import { saveBlob } from './desktop.ts';

// ---------------------------------------------------------------------------
// Recording (live take): saves the picture with the song's audio as a video file. Only the simulation
// canvas is recorded, never the panel, bar, VJ overlay, toasts or the frame mask (all DOM on top of it),
// so every control keeps working while recording. After each frame a 2D canvas of the chosen frame
// (window / 16:9 / 9:16 / 1:1) copies a centred crop of the active canvas and pushes it as one video frame;
// the audio is tapped after the 60 ms output delay, as heard. MediaRecorder writes MP4 (H.264 + AAC) where
// the browser can, else WebM. E or the ● Rec button starts and stops; a song that ends stops it.
// src/main.ts loads it after src/vj.ts; it imports the app's names (canvas, audio, start, fmtT, vj, …) from the other modules.
// ---------------------------------------------------------------------------
export const rec = (() => {
  const LS = 'stp.rec.v1', ASPECT = { win: 0, '16:9': 16 / 9, '9:16': 9 / 16, '1:1': 1 };
  const st = { frame: 'win', restart: true };
  try { Object.assign(st, JSON.parse(localStorage.getItem(LS))); } catch (e) {}
  if (!(st.frame in ASPECT)) st.frame = 'win';
  const save = () => { try { localStorage.setItem(LS, JSON.stringify(st)); } catch (e) {} };
  const btn = $('rec'), opt = $('recOpt'), menu = $('recMenu'), mask = $('recMask'), note = $('recNote'), vjB = $('vjRec');
  // first supported wins: H.264 levels 5.1 / 4.2 / 4.0 (1080p60 needs 4.2), then any MP4, then WebM
  const TYPES = ['video/mp4;codecs=avc1.640033,mp4a.40.2', 'video/mp4;codecs=avc1.64002A,mp4a.40.2', 'video/mp4;codecs=avc1.640028,mp4a.40.2',
    'video/mp4;codecs=avc1,mp4a.40.2', 'video/mp4', 'video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm'];
  const mimeType = () => (typeof MediaRecorder === 'undefined' || !HTMLCanvasElement.prototype.captureStream) ? ''
    : TYPES.find((t) => MediaRecorder.isTypeSupported(t)) || '';
  let mr = null, out = null, cx = null, track = null, aDest = null, chunks = [], t0 = 0, timer = 0, aspect = 1, busy = false, endStop = false, stopAt = Infinity;

  // largest centred rectangle of aspect a (width / height) inside the canvas, in canvas pixels, even sizes (H.264)
  function crop(a) {
    const W = canvas.width, H = canvas.height;
    let w = W, h = W / a; if (h > H) { h = H; w = H * a; }
    w = Math.max(2, Math.floor(w / 2) * 2); h = Math.max(2, Math.floor(h / 2) * 2);
    return [Math.floor((W - w) / 2), Math.floor((H - h) / 2), w, h];
  }
  const curAspect = () => (mr ? aspect : ASPECT[st.frame] || canvas.width / canvas.height);

  // dim the screen outside the frame (DOM only: it is never in the recording); not in VJ mode, where the
  // main window is the projected picture
  function placeMask() {
    const show = (!!mr || !menu.hidden) && !document.body.classList.contains('vj');
    const [x, y, w, h] = crop(curAspect());
    const preview = wgActive() ? wgx.canvas : canvas;
    const r = preview.getBoundingClientRect();
    // The preview can fit inside the editor or crop evenly on both sides.
    const fit = getComputedStyle(preview).objectFit;
    const sx = r.width / (canvas.width || 1), sy = r.height / (canvas.height || 1);
    const s = fit === 'cover' ? Math.max(sx,sy) : fit === 'contain' ? Math.min(sx,sy) : sx;
    const left = r.left + (r.width - canvas.width * s) / 2;
    const top = r.top + (r.height - canvas.height * s) / 2;
    const full = w >= canvas.width - 2 && h >= canvas.height - 2;
    mask.hidden = !show || full;
    if (!mask.hidden) Object.assign(mask.style, { left: left + x * s + 'px', top: top + y * s + 'px', width: w * s + 'px', height: h * s + 'px' });
  }
  function describe() {
    const t = mimeType(), [, , w, h] = crop(curAspect());
    note.textContent = !t ? 'This browser cannot record video (no MediaRecorder).'
      : `Saves ${/mp4/.test(t) ? 'MP4 (H.264 + AAC)' : 'WebM: this browser cannot write MP4'} · ${w}×${h} now. ` +
        'Only the picture is recorded: panels, bar and overlays are left out, and every control works while recording.';
  }
  function show() {
    const on = !!mr, s = on ? fmtT((performance.now() - t0) / 1000) : '';
    btn.textContent = on ? '■ Stop ' + s : '● Rec'; btn.classList.toggle('on', on); btn.setAttribute('aria-pressed', String(on));
    btn.title = on ? 'Stop recording (E)' : 'Record the picture and the audio (E)';
    if (vjB) { vjB.textContent = on ? '■ ' + s : 'Rec'; vjB.classList.toggle('on', on); vjB.title = btn.title; }
    document.body.classList.toggle('rec', on);
    placeMask();
  }
  function say(s) { $('status').textContent = s; if (vj.on) vj.say(s); }

  // one video frame: called by the frame loop after step() has drawn
  function frame() {
    if (!mr || !cx || mr.state === 'paused') return;
    if (audio.time >= stopAt) return end();
    const [x, y, w, h] = crop(aspect);
    cx.drawImage(wgActive() ? wgx.canvas : canvas, x, y, w, h, 0, 0, out.width, out.height);
    if (track.requestFrame) track.requestFrame();
  }

  // span: only this stretch of the song, at the picture's own shape (src/clip.ts without WebGPU)
  async function begin({ restart = st.restart, span = null }: { restart?: boolean, span?: [number, number] } = {}) {
    if (mr || busy) return;
    const type = mimeType();
    if (!type) return say('This browser cannot record video. Try Chrome, Edge, Safari or Firefox.');
    busy = true;
    try {
      await audio.init();
      if (span) { audio.setRange(null); audio.play(span[0]); ui.sync(); stopAt = span[1]; }
      else if (restart && audio.buffer) start();   // the song from 0:00, with fresh seeds and statistics
      endStop = !!audio.buffer && audio.playing && !audio.loop;
      aspect = (!span && ASPECT[st.frame]) || canvas.width / canvas.height;
      const [, , w, h] = crop(aspect);
      out = document.createElement('canvas'); out.width = w; out.height = h;
      cx = out.getContext('2d', { alpha: false });
      let vs = out.captureStream(0); track = vs.getVideoTracks()[0];
      if (!track.requestFrame) { track.stop(); vs = out.captureStream(); track = vs.getVideoTracks()[0]; }   // captures on each draw
      if (!aDest) aDest = audio.ctx.createMediaStreamDestination();
      audio.out.connect(aDest);
      const ms = new MediaStream([track, ...aDest.stream.getAudioTracks()]);
      // fine detail everywhere compresses badly: ~16 Mbit/s at 1080p, scaled by pixel count
      const bps = Math.round(Math.min(40e6, Math.max(6e6, 16e6 * w * h / (1920 * 1080))));
      chunks = [];
      const r = new MediaRecorder(ms, { mimeType: type, videoBitsPerSecond: bps, audioBitsPerSecond: 192000 });
      r.ondataavailable = (e: any) => { if (e.data && e.data.size) chunks.push(e.data); };
      r.onstop = () => finish(r, type);
      r.onerror = (e: any) => { console.error(e); say('Recording failed: ' + ((e.error && e.error.message) || 'unknown error')); end(); };
      mr = r; menu.hidden = true;
      frame(); r.start(1000);
      t0 = performance.now(); clearInterval(timer); timer = setInterval(show, 250);
      say('Recording…');
    } catch (e) { console.error(e); say('Could not start recording: ' + e.message); cleanup(); }
    busy = false; show();
  }
  function end() {
    if (!mr) return;
    if (mr.state !== 'inactive') mr.stop(); else finish(mr, mr.mimeType);
  }
  function finish(r, type) {
    const secs = (performance.now() - t0) / 1000, ext = /mp4/.test(type) ? 'mp4' : 'webm';
    const blob = new Blob(chunks, { type: type.split(';')[0] });
    cleanup();
    if (!blob.size) return say('The recording is empty.');
    const base = (audio.buffer ? audio.name.replace(/\.[^.]+$/, '') : 'Musical PDEs').replace(/[\\/:*?"<>|]+/g, '_').trim() || 'Musical PDEs';
    const file = base === 'Musical PDEs' ? base + '.' + ext : `${base} – Musical PDEs.${ext}`;
    const info = `(${fmtT(secs)}, ${(blob.size / 1048576).toFixed(1)} MB)`;
    saveBlob(blob, file).then((path) => say(path === null ? `Recording not saved ${info}.` : `Saved “${path || file}” ${info}.`),
      (e) => say('Could not save the recording: ' + (e?.message || e)));
  }
  function cleanup() {
    clearInterval(timer); timer = 0;
    if (aDest && audio.out) { try { audio.out.disconnect(aDest); } catch (e) {} }
    if (track) track.stop();
    mr = null; out = null; cx = null; track = null; chunks = []; endStop = false; stopAt = Infinity;
    show();
  }
  const toggle = () => (mr ? end() : begin());

  // the song ending stops a recording that started with it playing (not the looping demo, not a pause)
  audio.onEnd = () => { if (mr && endStop) end(); };

  // options menu: frame and restart
  const frameBtns = menu.querySelectorAll('[data-f]');
  const setFrame = (f) => { st.frame = f; save(); frameBtns.forEach((b) => b.setAttribute('aria-checked', String(b.dataset.f === f))); describe(); placeMask(); };
  frameBtns.forEach((b) => b.addEventListener('click', () => { if (!mr) setFrame(b.dataset.f); }));
  const rs = $('recRestart'); rs.checked = st.restart;
  rs.addEventListener('change', () => { st.restart = rs.checked; save(); });
  const openMenu = (on) => { menu.hidden = !on; opt.setAttribute('aria-expanded', String(on)); if (on) describe(); placeMask(); };
  opt.addEventListener('click', () => openMenu(menu.hidden));
  addEventListener('pointerdown', (e: any) => { if (!menu.hidden && !menu.contains(e.target) && e.target !== opt) openMenu(false); });
  btn.addEventListener('click', toggle);
  if (vjB) vjB.addEventListener('click', toggle);
  addEventListener('keydown', (e: any) => {
    if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'e' || e.key === 'E') toggle();
    else if (e.key === 'Escape' && !menu.hidden) openMenu(false);
  });
  addEventListener('resize', () => { describe(); placeMask(); });
  new ResizeObserver(placeMask).observe(canvas);
  new MutationObserver(() => { if (mr || !menu.hidden) placeMask(); }).observe(document.body,{attributes:true,attributeFilter:['class']});
  setFrame(st.frame);
  if (!mimeType()) { btn.disabled = true; btn.title = 'This browser cannot record video'; }
  show();
  return { frame, begin, end, toggle, closeMenu: () => openMenu(false), get on() { return !!mr; }, get state() { return mr ? mr.state : 'off'; }, crop, mimeType, st };
})();
window.__viz.rec = rec;
