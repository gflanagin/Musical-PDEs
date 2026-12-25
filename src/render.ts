import './studio.ts';   // load order: the previous module first (see src/main.ts)
import { $ } from './config.ts';
import { audio, feat, offline } from './audio.ts';
import { fluid, renderState, sim } from './state.ts';
import { canvas, setGrids, wgx } from './gpu.ts';
import { step } from './sim.ts';
import { resetSongState, resize, ui } from './ui.ts';
import { rec } from './rec.ts';
import { lens } from './lens.ts';
import { MusicLab } from './music.ts';
import { studio, captureSettings, applySettings } from './studio.ts';
import { Mp4Muxer } from './mp4.ts';
import { isDesktop, saveBlob } from './desktop.ts';

// ---------------------------------------------------------------------------
// HD render: re-simulates the loaded song offline at a fixed frame rate and encodes every frame (WebCodecs H.264 +
// AAC, src/mp4.ts), at any output size and grid, with no frame ever dropped. The base settings are the page's as
// they are (or as a v7 Studio file set them on import); the Studio lanes, kick track and kick bank play through
// their usual hooks, on song time. Options override the grids and the look for the render only; everything is
// put back afterwards.
// steps: simulation steps per frame, so a 30 fps file moves exactly as the 60 fps picture does.
//   Same song + settings + Studio data + seed → the same frames (on the same machine and browser).
// Timing: frame k shows the state after stepping to song time k/fps (features from the audio up to then), at
// presentation time k/fps − from in the file.
// Console: await __viz.render.run({ to: 100, chem: '2048', flow: 512, look: 'Industrial' })
// ---------------------------------------------------------------------------

// H.264 High: the lowest level whose frame size, macroblock rate and bitrate fit (H.264 Table A-1; High = 1.25 × bitrate)
const LEVELS: [number, number, number, number][] = [   // level, max MBs per frame, max MBs per s, max kbit/s (Main)
  [30, 1620, 40500, 10000], [31, 3600, 108000, 14000], [32, 5120, 216000, 20000], [40, 8192, 245760, 20000],
  [41, 8192, 245760, 50000], [42, 8704, 522240, 50000], [50, 22080, 589824, 135000], [51, 36864, 983040, 240000],
  [52, 36864, 2073600, 240000], [60, 139264, 4177920, 240000], [61, 139264, 8355840, 480000], [62, 139264, 16711680, 800000]];
export function avcCodec(w: number, h: number, fps: number, bitrate: number) {
  const mbs = Math.ceil(w / 16) * Math.ceil(h / 16);
  const L = LEVELS.find(([, f, r, b]) => mbs <= f && mbs * fps <= r && bitrate <= 1.25 * b * 1000);
  if (!L) throw Error(`No H.264 level covers ${w} × ${h} at ${fps} fps and ${Math.round(bitrate / 1e6)} Mbit/s`);
  return 'avc1.6400' + L[0].toString(16).toUpperCase().padStart(2, '0');
}

window.__viz.render = (() => {
  let busy = false, cancel = false, last = null;
  const yieldTask = () => new Promise<void>((resolve) => { const c = new MessageChannel(); c.port1.onmessage = () => resolve(); c.port2.postMessage(0); });

  // the song's audio over [from, to) as AAC chunks (µs from `from`), encoded up front (a few MB)
  async function encodeAudio(buf: AudioBuffer, from: number, to: number, bitrate: number) {
    if (typeof AudioEncoder === 'undefined') return null;
    const sr = buf.sampleRate, ch = Math.min(2, buf.numberOfChannels);
    // the asked bitrate, else the highest an encoder takes (Chrome's AAC on Windows stops at 192 kbit/s)
    let cfg = null;
    for (const br of [bitrate, 192000, 160000, 128000].filter((b, i) => i === 0 || b < bitrate)) {
      const c = { codec: 'mp4a.40.2', sampleRate: sr, numberOfChannels: ch, bitrate: br };
      if ((await AudioEncoder.isConfigSupported(c)).supported) { cfg = c; break; }
    }
    if (!cfg) return null;
    bitrate = cfg.bitrate;
    const chunks: { data: Uint8Array, ts: number }[] = []; let asc: Uint8Array | null = null, err = null;
    const enc = new AudioEncoder({
      output: (c, meta) => {
        const d = new Uint8Array(c.byteLength); c.copyTo(d);
        chunks.push({ data: d, ts: c.timestamp });
        const desc = meta?.decoderConfig?.description;
        if (desc && !asc) asc = new Uint8Array(desc instanceof ArrayBuffer ? desc : (desc as any).buffer.slice((desc as any).byteOffset, (desc as any).byteOffset + (desc as any).byteLength));
      },
      error: (e) => { err = e; },
    });
    enc.configure(cfg);
    const a = Math.floor(from * sr), b = Math.min(buf.length, Math.floor(to * sr)), N = 4096;
    const chans = Array.from({ length: ch }, (_, c) => buf.getChannelData(c));
    for (let i = a; i < b; i += N) {
      const n = Math.min(N, b - i), data = new Float32Array(n * ch);
      for (let c = 0; c < ch; c++) data.set(chans[c].subarray(i, i + n), c * n);
      const ad = new AudioData({ format: 'f32-planar', sampleRate: sr, numberOfFrames: n, numberOfChannels: ch, timestamp: Math.round((i - a) * 1e6 / sr), data });
      enc.encode(ad); ad.close();
      if (enc.encodeQueueSize > 64) await yieldTask();
    }
    await enc.flush(); enc.close();
    if (err) throw err;
    chunks.sort((x, y) => x.ts - y.ts);
    return { chunks, asc, sampleRate: sr, channels: ch, bitrate };
  }

  // a file to stream into: a handle from showSaveFilePicker (needs a click), else memory and a download / Save dialog
  // a file kept in memory: past MEM_MAX the tab runs out of memory or stalls building the Blob at the end
  const MEM_MAX = 1.5e9;
  function memorySink() {
    const parts: Uint8Array[] = [];
    let size = 0;
    return {
      write(b: Uint8Array) {
        size += b.length;
        if (size > MEM_MAX) throw Error('The video is too big to keep in memory: save it to a file, or pick Small or a shorter range');
        parts.push(b);
      },
      async close(header: Uint8Array, moov: Uint8Array, name: string, save = true) {
        parts[0] = header; parts.push(moov);
        const blob = new Blob(parts as BlobPart[], { type: 'video/mp4' });
        return save ? saveBlob(blob, name) : blob;   // save: false (tests) gives the file back
      },
    };
  }
  async function fileSink(handle: any) {
    const w = await handle.createWritable();
    let chain: Promise<unknown> = Promise.resolve(), queued = 0, size = 0;
    return {
      get queued() { return queued; },
      write(b: Uint8Array) { queued += b.length; size += b.length; chain = chain.then(() => w.write(b)).then(() => { queued -= b.length; }); return chain; },
      drain() { return chain; },
      async close(header: Uint8Array, moov: Uint8Array) {
        await chain;
        await w.write({ type: 'write', position: 0, data: header });
        await w.write({ type: 'write', position: size, data: moov });
        await w.close();
        return handle.name;
      },
    };
  }

  function chemistryHash(data: Float32Array) {
    const words = new Uint32Array(data.buffer, data.byteOffset, data.byteLength / 4);
    let h = 2166136261;
    for (const x of words) h = Math.imul(h ^ x, 16777619);
    return (h >>> 0).toString(16).padStart(8, '0');
  }

  // progress line over the picture, with Cancel (DOM: never in the video)
  function overlay() {
    const box = document.createElement('div');
    box.id = 'renderBox';
    box.style.cssText = 'position:fixed;left:50%;top:12px;transform:translateX(-50%);z-index:50;background:rgba(0,0,0,.75);color:#eee;' +
      'font:13px system-ui,sans-serif;padding:8px 12px;border-radius:6px;display:flex;gap:12px;align-items:center';
    box.innerHTML = '<span id="renderMsg">Preparing render…</span><button id="renderCancel" type="button">Cancel</button>';
    document.body.appendChild(box);
    $('renderCancel').addEventListener('click', () => { cancel = true; });
    return { say: (s: string) => { $('renderMsg').textContent = s; }, remove: () => box.remove() };
  }
  const mmss = (s: number) => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
  const fileName = (W: number, H: number) => (audio.name.replace(/\.[^.]+$/, '') || 'song').replace(/[\\/:*?"<>|]+/g, '_') + ` – Musical PDEs ${W}x${H}.mp4`;

  async function run(o: any = {}) {
    if (busy) throw Error('A render is already running');
    const buf: AudioBuffer = audio.buffer;
    if (!buf) throw Error('Load a song first');
    if (!wgx.on) throw Error('The HD render needs the WebGPU renderer');
    if (rec.on || offline.on || window.__viz.lab?.busy) throw Error('Stop recording, the lab or offline mode first');
    if (studio.armed) throw Error('Disarm Studio recording first');
    const D = buf.duration;
    const opt = { from: 0, to: D, width: 1080, height: 1920, fps: 60, steps: 1, chem: '2048', flow: 512, smooth: undefined, look: null, seed: 1,
      bitrate: 40e6, quantizer: null, warmup: null, audioBitrate: 256000, keyframe: 2, file: null, encode: true, save: true, hashes: [], grab: [], onProgress: null, ...o };
    opt.chem = String(opt.chem);
    const { from, to, width: W, height: H, fps } = opt;
    if (!(from >= 0 && to > from && to <= D + 1e-6)) throw Error(`Range must be inside 0–${D.toFixed(2)} s`);
    if (!(W > 0 && H > 0 && W % 2 === 0 && H % 2 === 0)) throw Error('Width and height must be even');
    if (!(Number.isInteger(fps) && fps >= 24 && fps <= 120)) throw Error('fps: an integer in 24–120');
    if (!(Number.isInteger(opt.steps) && opt.steps >= 1 && opt.steps <= 4)) throw Error('steps: an integer in 1–4');
    if (opt.look && ![...$('surfaceLook').options].some((x: any) => x.value === opt.look)) throw Error('Unknown look: ' + opt.look);
    // quantizer (0–51, lower = better): constant quality, no bitrate cap (WebCodecs bitrateMode 'quantizer'). Fine
    // reaction–diffusion texture is close to noise for H.264: at 1080 × 1920 × 60 a faithful copy takes ~350–750
    // Mbit/s, and Chrome's hardware encoder ignores bitrate asks above ~50, so quality needs this mode. Level 6.2
    // allows those rates.
    const q = Number.isFinite(opt.quantizer) ? Math.max(0, Math.min(51, Math.round(opt.quantizer))) : null;
    const codec = avcCodec(W, H, fps, q === null ? opt.bitrate : 1000e6);
    const vcfg: any = { codec, width: W, height: H, framerate: fps, latencyMode: 'quality', avc: { format: 'avc' },
      ...(q === null ? { bitrate: opt.bitrate } : { bitrateMode: 'quantizer' }) };
    if (opt.encode) {
      if (typeof VideoEncoder === 'undefined') throw Error('This browser has no WebCodecs VideoEncoder');
      if (!(await VideoEncoder.isConfigSupported(vcfg)).supported) {
        vcfg.hardwareAcceleration = 'prefer-software';
        if (!(await VideoEncoder.isConfigSupported(vcfg)).supported) throw Error('This browser cannot encode ' + codec + ' at ' + W + ' × ' + H);
      }
    }
    busy = true; cancel = false;
    const ui_ = overlay();
    const log: any = last = { song: audio.name, from, to, width: W, height: H, fps, chem: opt.chem, flow: opt.flow, look: opt.look, seed: opt.seed,
      codec, bitrate: q === null ? opt.bitrate : null, quantizer: q, frames: 0, hashes: {}, minFlowSpeed: 1, settings: captureSettings() };
    const before = log.settings, wasPlaying = audio.playing;
    const styles = [canvas, wgx.canvas].map((c) => c.style.objectFit);
    let grids = null, venc: VideoEncoder | null = null, sink: any = null, failure = null, restored = false;
    const t0 = performance.now();
    try {
      if (wasPlaying) { audio.pause(); ui.sync(); }
      // audio first (fast), so a codec problem shows before the long part
      // Kicks: the Studio kick track (edited, or found by Studio's scan of the song) drives the render, as it does
      // live; the detector runs only when the track is off. Wait for the scan, so a render started right after
      // loading never falls back to detecting.
      studio.rewind();
      if (studio.data.useKicks) {
        while (!studio.kicks) {
          if (cancel) throw Error('Render cancelled');
          if (!studio.scanning) throw Error('Studio has no kick track for this song');
          ui_.say('Waiting for Studio to find the kicks…');
          await new Promise((r) => setTimeout(r, 200));
        }
        log.kicks = { source: studio.data.kicks ? 'edited' : 'studio', count: studio.kicks.length };
      } else log.kicks = { source: 'detector' };
      ui_.say('Encoding audio…');
      const A = opt.encode ? await encodeAudio(buf, from, to, opt.audioBitrate) : null;
      if (opt.encode && !A) log.warning = 'No AAC encoder: the file has no audio';
      // the render's own grids, look and canvas size
      renderState.on = true;
      grids = setGrids({ chem: opt.chem, flow: opt.flow, smooth: opt.smooth });
      if (opt.look) { const s = $('surfaceLook'); s.value = opt.look; s.dispatchEvent(new Event('change')); }
      for (const c of [canvas, wgx.canvas]) { c.width = W; c.height = H; c.style.objectFit = 'contain'; }
      await wgx.dev.queue.onSubmittedWorkDone();
      // a fresh start, seeded (as the lab's paired runs)
      renderState.rng = MusicLab.streams(opt.seed);
      // warm-up: the simulation starts this long before `from` (null: at the song's start). Lanes, kick track
      // and kick moves are functions of song time, so they pick up anywhere; the audio features and the
      // pattern settle during the warm-up.
      const f0 = Math.round(from * fps), f1 = Math.round(to * fps), dt = 1 / fps;
      const k0 = opt.warmup === null || opt.warmup === undefined ? 0 : Math.min(f0, Math.round(Math.max(0, from - Math.max(0, +opt.warmup)) * fps));
      const start = k0 / fps;   // on a frame: the kick detector must never be asked for a time before its start
      log.start = start;
      Object.assign(offline, { buf, t: 0, det: null, pos: 0, mix: true, on: true });
      offline.seek(start);
      feat.env.fill(0);
      Object.assign(feat, { db: null, prev: null, t: 0, lastKick: -1, lastOnset: -1, kh: [], kl: [], kt: null,
        kickTop: null, kickD: .5, kickTau: .18, kickPitch: 60, kickE: 0, kickGain: 1, prevBass: 0, prevHm: 0,
        loud: 0, loudMed: 0, loudSlow: 0, bright: 0, brightSlow: 0, flash: 0, fluxMean: .001, bassFluxMean: .001 });
      Object.assign(sim, { splats: [], quiet: 0, tokens: 4, rdAcc: 0, kickEnv: 0, pulse: 0, kIoi: [], kLast: -9, kclock: 0,
        waveOn: false, swirl: [0, 0], jogV: [0, 0], ioi: 0, cover: .2, bMean: 0, bStd: .1, alpha: 0, src: [.5, .5], padKick: 0, srcPhase: 0,
        lastScramble: -1, t: 0, frame: 0, bGate: [1, 1, 1, 1, 1, 1] });
      resetSongState();
      for (let b = 0; b < fluid.bands.length; b++) fluid.kickBand(b);
      lens.rewind(); studio.rewind();
      // the encoder: the muxer starts with the first chunk (it carries the avcC)
      let mux: Mp4Muxer | null = null, ai = 0, encErr = null;
      const addAudioUpTo = (us: number) => { while (A && ai < A.chunks.length && A.chunks[ai].ts <= us) { mux.addAudio(A.chunks[ai].data, A.chunks[ai].ts); ai++; } };
      if (opt.encode) {
        sink = opt.file ? await fileSink(opt.file) : memorySink();
        venc = new VideoEncoder({
          output: (c, meta) => {
            if (!mux) {
              const d = meta?.decoderConfig?.description as any;
              if (!d) { encErr = Error('The encoder gave no avcC'); return; }
              const avcC = d instanceof ArrayBuffer ? new Uint8Array(d.slice(0)) : new Uint8Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength));
              mux = new Mp4Muxer({ video: { width: W, height: H, fps, avcC },
                audio: A ? { sampleRate: A.sampleRate, channels: A.channels, asc: A.asc, bitrate: A.bitrate } : null, sink: (b) => sink.write(b) });
            }
            const data = new Uint8Array(c.byteLength); c.copyTo(data);
            // a sink error (memory full) surfaces in the frame loop
            try { addAudioUpTo(c.timestamp); mux.addVideo(data, c.timestamp, c.type === 'key'); } catch (e) { encErr ??= e; }
          },
          error: (e) => { encErr = e; },
        });
        venc.configure(vcfg);
      }
      const hashAt = new Set(opt.hashes), reads = [];
      let tPrev = performance.now(), fPrev = k0, rate = 0, maxSub = 0;
      const tLoop = tPrev;
      for (let k = k0; k < f1; k++) {
        if (cancel) throw Error('Render cancelled');
        if (encErr) throw encErr;
        if (!wgx.on) throw Error('The GPU device was lost');
        for (let j = k === k0 ? 0 : opt.steps - 1; j >= 0; j--) {   // the first frame is the start itself
          offline.t = (k * opt.steps - j) / (fps * opt.steps);
          wgx.gf.unlimited = 4 * wgx.gf.maxSub;   // the flow at full speed: no GPU time limit (a domain change rebuilds gf)
          step(dt / opt.steps); lens.apply(dt / opt.steps); wgx.st.flush();
          if (j) { await wgx.dev.queue.onSubmittedWorkDone(); await yieldTask(); }   // the flow's readings arrive between steps, as they do at 60 fps
        }
        if (k >= f0) {
          const i = k - f0;
          if (venc) {
            const frame = new VideoFrame(wgx.canvas, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps) });
            venc.encode(frame, { keyFrame: i % Math.round(opt.keyframe * fps) === 0, ...(q === null ? {} : { avc: { quantizer: q } }) });
            frame.close();
          }
          if (opt.grab.includes(i)) {   // tests: the frame as drawn, before encoding
            const f = new VideoFrame(wgx.canvas, { timestamp: 0 }), c = new OffscreenCanvas(W, H), g = c.getContext('2d');
            g.drawImage(f, 0, 0); f.close(); (log.grabs ??= {})[i] = g.getImageData(0, 0, W, H);
          }
          if (hashAt.has(i)) { const id = i; reads.push(window.__viz.readChem().then((d) => { log.hashes[id] = chemistryHash(d); })); }
          log.frames++;
          log.minFlowSpeed = Math.min(log.minFlowSpeed, wgx.link?.speed ?? 1);
          maxSub = Math.max(maxSub, wgx.link?.nsub ?? 0);
        }
        await wgx.dev.queue.onSubmittedWorkDone();
        while (venc && venc.encodeQueueSize > 4) await yieldTask();
        if (sink?.queued > 64e6) await sink.drain();
        await yieldTask();
        const now = performance.now();
        if (now - tPrev > 1000 || k === f1 - 1) {
          rate = (k - fPrev) / ((now - tPrev) / 1000); tPrev = now; fPrev = k;
          const left = (f1 - 1 - k) / Math.max(rate, 1e-3);
          const msg = k < f0 ? `Simulating up to ${mmss(from)}: ${mmss(k * dt)}` : `Frame ${k - f0 + 1} / ${f1 - f0}`;
          ui_.say(`${msg} · ${rate.toFixed(1)} fps · ${(rate / fps).toFixed(2)}× real time · ${mmss(left)} left · flow ${(100 * (wgx.link?.speed ?? 1)).toFixed(0)}%`);
          opt.onProgress?.({ frame: k, total: f1, rate, left });
        }
      }
      await Promise.all(reads);
      log.msPerFrame = (performance.now() - tLoop) / (f1 - k0); log.maxFlowSubsteps = maxSub;
      if (venc) {
        ui_.say('Finishing the file…');
        await venc.flush();
        if (encErr) throw encErr;
        if (!mux) throw Error('The encoder produced no frames');
        addAudioUpTo(Infinity);
        const { header, moov } = mux.finish();
        log.bytes = mux.pos + moov.length;
        // The page comes back now: closing a large file can take minutes (the browser checks the whole file
        // before it appears), and the render state would hold the page frozen meanwhile.
        restore();
        const tClose = performance.now(), mb = (log.bytes / 1048576).toFixed(0);
        const tick = () => ui_.say(`Saving the file (${mb} MB): the browser checks it before it appears · ${mmss((performance.now() - tClose) / 1000)}`);
        tick(); const timer = setInterval(tick, 1000);
        $('renderCancel').style.display = 'none';
        try { log.saved = await sink.close(header, moov, opt.name || fileName(W, H), opt.save); } finally { clearInterval(timer); }
        log.closeSeconds = (performance.now() - tClose) / 1000;
      }
      log.seconds = (performance.now() - t0) / 1000;
      log.realTime = (to - from) / log.seconds;
      return log;
    } catch (e) {
      failure = e; log.error = String(e?.message || e);
      throw e;
    } finally {
      restore();
      ui_.remove();
      busy = false;
      if (failure) console.warn('Render stopped:', failure);
      else if (!isDesktop && log.saved === '') console.info('Render saved to Downloads:', log);
    }
    // puts the page back (once): grids, look, canvas size, settings, Studio
    function restore() {
      if (restored) return;
      restored = true;
      try { if (venc && venc.state !== 'closed') venc.close(); } catch {}
      renderState.on = false; renderState.rng = null;
      Object.assign(offline, { on: false, mix: false });
      if (wgx.gf) wgx.gf.unlimited = 0;
      [canvas, wgx.canvas].forEach((c, i) => { c.style.objectFit = styles[i]; });
      renderState.on = false; resize();
      if (grids) setGrids(grids);
      const missed = applySettings(before);
      if (missed.length) console.warn('Render: settings not restored:', missed);
      studio.rewind();
    }
  }
  // ---- "Render HD…" dialog (Rec menu) ----
  // Choices are remembered (stp.render.v1), the range per song. Start asks where to save first (the click is
  // what lets the page open the picker), so a long render streams to disk; without a picker the file is kept
  // in memory and saved at the end.
  const LS = 'stp.render.v1', dlg = $('renderDlg'), note = $('rdNote');
  let prefs: any = {}; try { prefs = JSON.parse(localStorage.getItem(LS)) || {}; } catch {}
  prefs.ranges ??= {};
  const songKey = () => audio.buffer ? audio.name + '|' + audio.buffer.duration.toFixed(2) : '';
  const parseT = (s: string) => {
    const m = /^\s*(?:(\d+):)?(\d+(?:\.\d*)?)\s*$/.exec(s || '');
    return m ? (m[1] ? +m[1] * 60 : 0) + +m[2] : NaN;
  };
  const fields = { size: $('rdSize'), chem: $('rdChem'), flow: $('rdFlow'), look: $('rdLook'), quality: $('rdQuality'), warm: $('rdWarm'), seed: $('rdSeed') };
  const defaults = { size: '1080x1920', chem: '2048', flow: '512', look: '', quality: 'q20', warm: '10', seed: '1' };
  // Mbit/s measured at 1080 × 1920 × 60 on dense Industrial frames (size estimates only; it depends on the picture)
  const RATE = { 16: 750, 20: 420 };
  const estimateMB = (o: any) => (o.to - o.from) * ((o.quantizer == null ? o.bitrate : RATE[o.quantizer] * 1e6 * o.width * o.height / (1080 * 1920) * (o.fps || 60) / 60) + 192000) / 8e6;
  function read() {
    const D = audio.buffer?.duration || 0, from = parseT($('rdFrom').value), to = parseT($('rdTo').value);
    const [width, height] = fields.size.value.split('x').map(Number);
    const err = !audio.buffer ? 'Load a song first.' : !wgx.on ? 'The HD render needs WebGPU (Chrome, Edge or the desktop app).'
      : busy ? 'A render is running.' : !(from >= 0 && from < D) ? 'From: a time inside the song, as m:ss.'
      : !(to > from && to <= D + 0.01) ? `To: after From and at most ${mmss(D)}.` : null;
    const qv = fields.quality.value, quantizer = qv[0] === 'q' ? +qv.slice(1) : null;
    return { err, opts: { from, to: Math.min(to, D), width, height, chem: fields.chem.value, flow: +fields.flow.value, look: fields.look.value || null,
      smooth: ($('rdSmooth') as HTMLInputElement).checked, quantizer, bitrate: quantizer === null ? +qv.slice(1) * 1e6 : 40e6,
      warmup: fields.warm.value === 'all' ? null : +fields.warm.value, seed: Math.max(1, Math.round(+fields.seed.value) || 1) } };
  }
  function kickNote() {
    if (!studio.data.useKicks) return 'Kicks: detected from the audio (the Studio kick track is off).';
    const ks = studio.kicks;
    if (!ks) return 'Kicks: your Studio kick track (still being found; the render waits for it).';
    return `Kicks: your Studio kick track (${ks.length}${studio.data.kicks ? ', edited' : ''}).`;
  }
  function describe() {
    const { err, opts } = read();
    if (err) { note.textContent = err; ($('rdStart') as HTMLButtonElement).disabled = true; return; }
    const len = opts.to - opts.from, mb = estimateMB(opts), stream = 'showSaveFilePicker' in window;
    const size = mb > 1500 ? `about ${(mb / 1000).toFixed(1)} GB` : `about ${Math.round(mb)} MB`;
    // without a picker the file is held in memory: refuse what would not fit
    ($('rdStart') as HTMLButtonElement).disabled = !stream && mb * 1e6 > MEM_MAX;
    note.textContent = `${mmss(len)} of video, ${size}${fields.quality.value[0] === 'q' ? ' (depends on the picture)' : ''}. ` +
      (stream ? 'You pick where to save it first; it is written as it renders. '
        : mb * 1e6 > MEM_MAX ? 'Too big to hold in memory here: pick Small or a shorter range. ' : 'It is kept in memory and saved at the end. ') +
      `Simulates from ${mmss(opts.warmup === null ? 0 : Math.max(0, opts.from - opts.warmup))}. ` + kickNote() + ' ' +
      'Much slower than real time with fine grids: keep this window open and visible.';
  }
  function openDlg() {
    rec.closeMenu();
    const look = fields.look;
    if (look.options.length < 2) for (const o of [...$('surfaceLook').options] as HTMLOptionElement[]) if (o.value) look.add(new Option(o.textContent, o.value));
    for (const k in fields) { fields[k].value = prefs[k] ?? defaults[k]; if (fields[k].selectedIndex < 0) fields[k].value = defaults[k]; }
    ($('rdSmooth') as HTMLInputElement).checked = prefs.smooth ?? ($('smoothView') as HTMLInputElement).checked;
    const r = prefs.ranges[songKey()], D = audio.buffer?.duration || 0;
    $('rdFrom').value = mmss(r?.from ?? 0); $('rdTo').value = r ? mmss(r.to) : D ? mmss(D) : '';
    dlg.hidden = false; describe(); $('rdStart').focus();
  }
  const closeDlg = () => { dlg.hidden = true; };
  async function startFromDialog() {
    const { err, opts } = read();
    if (err) return describe();
    for (const k in fields) prefs[k] = fields[k].value;
    prefs.smooth = opts.smooth;
    if (songKey()) prefs.ranges[songKey()] = { from: opts.from, to: opts.to };
    try { localStorage.setItem(LS, JSON.stringify(prefs)); } catch {}
    await save(opts, true);
  }
  // Render to a file. ask: choose where first; otherwise only for a video too big to keep in memory.
  async function save(opts: any, ask = false) {
    const say = (s: string) => { note.textContent = s; $('status').textContent = s; };
    let file = null;
    const picker = (window as any).showSaveFilePicker, big = estimateMB(opts) * 1e6 > .6 * MEM_MAX;
    if (big && !picker && estimateMB(opts) * 1e6 > MEM_MAX) return say('This video is too big to keep in memory. Pick a smaller quality or a shorter range.');
    if (picker && (ask || big)) {
      try { file = await picker({ suggestedName: opts.name || fileName(opts.width, opts.height), types: [{ description: 'MP4 video', accept: { 'video/mp4': ['.mp4'] } }] }); }
      catch (e) {
        if (e?.name === 'AbortError') return;   // cancelled: stay in the dialog
        // refused: keep it in memory, if it fits
        if (estimateMB(opts) * 1e6 > MEM_MAX) return say(`The save window failed (${e?.message || e}), and this video is too big to keep in memory. Pick a smaller quality or a shorter range.`);
      }
    }
    closeDlg();
    const status = $('status');
    status.textContent = 'Rendering…';
    try {
      const l = await run({ ...opts, file });
      const where = l.saved === null ? 'not saved' : l.saved ? `saved “${l.saved}”` : 'saved to Downloads';
      status.textContent = `Render ${where} (${mmss(opts.to - opts.from)}, ${(l.bytes / 1048576).toFixed(0)} MB, took ${mmss(l.seconds)}).` + (l.warning ? ' It has no sound: this browser cannot encode AAC.' : '');
    } catch (e) {
      status.textContent = 'Render stopped: ' + (e?.message || e);
    }
  }
  $('renderOpen').addEventListener('click', openDlg);
  $('rdCancel').addEventListener('click', closeDlg);
  $('rdStart').addEventListener('click', startFromDialog);
  dlg.addEventListener('input', describe); dlg.addEventListener('change', describe);
  // keys typed here are the dialog's, not shortcuts (E, S, Space, …)
  dlg.addEventListener('keydown', (e: any) => { e.stopPropagation(); if (e.key === 'Escape') closeDlg(); if (e.key === 'Enter' && e.target.tagName === 'INPUT') startFromDialog(); });

  return { run, save, estimateMB, cancel() { cancel = true; }, get busy() { return busy; }, get log() { return last; }, open: openDlg };
})();
