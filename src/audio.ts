// Audio: playback and the live / offline input (audio, offline, makeDemo) and the per-frame features (feat: bands, loudness, brightness, kicks, onsets).
import './config.ts';   // load order: the previous module first (see src/main.ts)
import { FFT } from './fluid.ts';
import { KICK, KICK_WORKLET, KickDetector } from './kick.ts';
import { BAND_EDGES, clamp, ema } from './config.ts';
import { hooks, trial } from './state.ts';
import { wave } from './gpu.ts';
import { ui } from './ui.ts';
import { last, loop } from './boot.ts';

// ---------------------------------------------------------------------------
// Audio
// ---------------------------------------------------------------------------
export const audio: any = {
  ctx: null, analyser: null, out: null, src: null, buffer: null,
  playing: false, startedAt: 0, offset: 0, loop: false, name: '',
  // a stretch [from, to) that playback repeats once it is inside it (src/clip.ts); looping: the one the source repeats now
  range: null, looping: null,
  async init() {
    if (!this.ctx) {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 2048;
      this.analyser.smoothingTimeConstant = 0;
      this.out = this.ctx.createGain();
      // audio output delay: kick detection (median ~28 ms, src/kick.ts) + FFT band analysis + one frame and the
      // display pipeline (~20–30 ms) ≈ 60 ms
      this.delay = this.ctx.createDelay(0.5); this.delay.delayTime.value = 0.06;
      this.analyser.connect(this.delay); this.delay.connect(this.out);
      this.monitor = this.ctx.createGain();
      this.out.connect(this.monitor); this.monitor.connect(this.ctx.destination);
      // kick detector on the audio thread; its detections queue up in feat.kickQ until the next frame.
      // Without AudioWorklet the FFT detector (feat.detectKick) runs instead.
      try {
        const url = URL.createObjectURL(new Blob([KICK_WORKLET], { type: 'application/javascript' }));
        await this.ctx.audioWorklet.addModule(url); URL.revokeObjectURL(url);
        const k = new AudioWorkletNode(this.ctx, 'kick-detector', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
        k.port.onmessage = (e: any) => { if (!trial) feat.kickQ.push(e.data); };
        const mute = this.ctx.createGain(); mute.gain.value = 0;   // keeps the node pulled by the graph
        this.analyser.connect(k); k.connect(mute); mute.connect(this.ctx.destination);
        this.kickNode = k;
      } catch (e) { console.warn('AudioWorklet kick detector unavailable; using the FFT detector', e); this.kickNode = null; }
    }
    if (this.ctx.state !== 'running') await this.ctx.resume();
  },
  get duration() { return this.buffer ? this.buffer.duration : 0; },
  get time() {
    if (offline.on) return offline.t;
    if (!this.buffer) return 0;
    const t = this.playing ? this.ctx.currentTime - this.startedAt : this.offset;
    if (this.playing && this.looping) { const [a, b] = this.looping; return t < b ? t : a + (t - a) % (b - a); }
    return this.loop ? t % this.duration : Math.min(t, this.duration);
  },
  play(at) {
    if (!this.buffer) return;
    this.stopSrc();
    if (at !== undefined) this.offset = at;
    if (this.offset >= this.duration) this.offset = 0;
    const src = this.ctx.createBufferSource();
    src.buffer = this.buffer; this.repeat(src, this.offset);
    src.connect(this.analyser);
    src.start(0, this.offset);
    src.onended = () => { if (this.src === src) { this.playing = false; this.offset = 0; this.src = null; ui.sync(); if (this.onEnd) this.onEnd(); } };
    this.src = src; this.startedAt = this.ctx.currentTime - this.offset; this.playing = true;
  },
  repeat(src, t) {
    const r = this.range, on = !!r && t >= r[0] && t < r[1];
    this.looping = on ? r : null;
    src.loopStart = on ? r[0] : 0; src.loopEnd = on ? r[1] : 0; src.loop = on || this.loop;
  },
  setRange(r) {   // also while playing, without a gap
    const t = this.time;
    this.range = r;
    if (this.playing && this.src) { this.startedAt = this.ctx.currentTime - t; this.repeat(this.src, t); }
  },
  pause() { if (!this.playing) return; this.offset = this.time; this.stopSrc(); this.playing = false; },
  stopSrc() { if (this.src) { const s = this.src; this.src = null; s.onended = null; try { s.stop(); } catch (e) {} } },
};

// ---- built-in demo track (synthesized offline, ~48 s at 120 bpm) ----------
export async function makeDemo(sr) {
  const bpm = 120, beat = 60 / bpm, bars = 24, dur = bars * 4 * beat;
  const oc = new OfflineAudioContext(2, Math.ceil(sr * dur), sr);
  const master = oc.createDynamicsCompressor(); master.connect(oc.destination);
  const noise = oc.createBuffer(1, sr, sr);
  { const d = noise.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1; }
  const env = (g, t, a, peak, d) => { g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(peak, t + a); g.gain.exponentialRampToValueAtTime(0.0001, t + a + d); };
  const kick = (t) => { const o = oc.createOscillator(), g = oc.createGain(); o.frequency.setValueAtTime(150, t); o.frequency.exponentialRampToValueAtTime(42, t + 0.13); env(g, t, 0.003, 1.0, 0.4); o.connect(g).connect(master); o.start(t); o.stop(t + 0.5); };
  const noiseHit = (t, type, f, q, peak, d) => { const s = oc.createBufferSource(), fl = oc.createBiquadFilter(), g = oc.createGain(); s.buffer = noise; fl.type = type; fl.frequency.value = f; fl.Q.value = q; env(g, t, 0.002, peak, d); s.connect(fl).connect(g).connect(master); s.start(t, Math.random() * 0.5); s.stop(t + d + 0.05); };
  const snare = (t) => { noiseHit(t, 'bandpass', 1800, 0.8, 0.6, 0.2); const o = oc.createOscillator(), g = oc.createGain(); o.frequency.value = 190; env(g, t, 0.002, 0.3, 0.1); o.connect(g).connect(master); o.start(t); o.stop(t + 0.2); };
  const hat = (t, open) => noiseHit(t, 'highpass', 8000, 0.5, open ? 0.18 : 0.12, open ? 0.25 : 0.05);
  const tone = (t, f, d, type, cutoff, peak, a = 0.01) => { const o = oc.createOscillator(), fl = oc.createBiquadFilter(), g = oc.createGain(); o.type = type; o.frequency.value = f; fl.type = 'lowpass'; fl.frequency.value = cutoff; env(g, t, a, peak, d); o.connect(fl).connect(g).connect(master); o.start(t); o.stop(t + a + d + 0.05); };
  const chords = [[220, 261.6, 329.6], [174.6, 220, 261.6], [261.6, 329.6, 392], [196, 246.9, 293.7]]; // Am F C G
  const roots = [55, 43.65, 65.4, 49];
  for (let bar = 0; bar < bars; bar++) {
    const t0 = bar * 4 * beat, c = bar % 4;
    const sec = bar < 4 ? 'intro' : bar < 12 ? 'groove' : bar < 16 ? 'break' : 'drop';
    const bright = sec === 'intro' ? 500 : sec === 'groove' ? 1200 : sec === 'break' ? 2500 + 400 * (bar - 12) : 4000;
    for (const f of chords[c]) for (const det of [0.997, 1.003]) tone(t0, f * det, 4 * beat - 0.1, 'sawtooth', bright, sec === 'drop' ? 0.05 : 0.07, 0.6);
    for (let b = 0; b < 4; b++) {
      const t = t0 + b * beat;
      if (sec === 'groove' || sec === 'drop') {
        kick(t);
        tone(t + beat / 2, roots[c] * 2, beat * 0.4, 'sawtooth', 380, 0.35);
        hat(t + beat / 2, sec === 'drop' && b === 3);
        if (sec === 'drop' && (b === 1 || b === 3)) snare(t);
        if (sec === 'drop') hat(t, false);
      }
      if (sec === 'break' || sec === 'drop') for (let s = 0; s < 4; s++) {
        const f = chords[c][(b * 4 + s) % 3] * (s % 2 ? 4 : 2);
        tone(t + s * beat / 4, f, 0.1, 'square', sec === 'drop' ? 5000 : 2200, 0.05);
      }
    }
  }
  return oc.startRendering();
}

// ---- offline mode: fixed 60 Hz timestep, spectrum computed from the buffer (mimics AnalyserNode) ----
export const offline = { on: false, t: 0, buf: null, mix: false,   // mix: the spectrum of the stereo mix (as the AnalyserNode hears it), not channel 0
  fft: new FFT(2048), re: new Float64Array(2048), im: new Float64Array(2048),
  win: Float64Array.from({ length: 2048 }, (_, i) => 0.42 - 0.5 * Math.cos(2 * Math.PI * i / 2048) + 0.08 * Math.cos(4 * Math.PI * i / 2048)),
  spectrum(db, buffer=this.buf, time=this.t, mix=false) {
    const ch = buffer.getChannelData(0), N = 2048, end = Math.floor(time * buffer.sampleRate);
    const right = mix && buffer.numberOfChannels>1 ? buffer.getChannelData(1) : null;
    for (let i = 0; i < N; i++) { const j = end - N + i; this.re[i] = (j >= 0 && j < ch.length ? (right ? .5*(ch[j]+right[j]) : ch[j]) : 0) * this.win[i]; this.im[i] = 0; }
    this.fft.transform(this.re, this.im, -1);
    for (let k = 0; k < db.length; k++) db[k] = 20 * Math.log10(Math.hypot(this.re[k], this.im[k]) / N + 1e-20);
  },
  // kick detections in the samples since the last call (mono mix, as the worklet hears it)
  det: null, pos: 0, mono: null,
  // start detecting at song time t (a fresh detector: the samples before t are skipped, not replayed)
  seek(t: number) { const sr = this.buf.sampleRate; this.det = new KickDetector(sr); this.pos = Math.min(Math.floor(t * sr), this.buf.length); this.t = t; },
  kicks() {
    const b = this.buf, sr = b.sampleRate, end = Math.min(Math.floor(this.t * sr), b.length);
    if (!this.det || this.det.sr !== sr || end < this.pos) { this.det = new KickDetector(sr); this.pos = 0; }
    const n = end - this.pos; if (n <= 0) return [];
    if (!this.mono || this.mono.length < n) this.mono = new Float32Array(n);
    const m = this.mono.subarray(0, n); m.fill(0);
    for (let c = 0; c < b.numberOfChannels; c++) { const ch = b.getChannelData(c); for (let i = 0; i < n; i++) m[i] += ch[this.pos + i] / b.numberOfChannels; }
    this.det.push(m); this.pos = end;
    return this.det.out.splice(0);
  },
};

// ---- feature extraction ----------------------------------------------------
export const feat: any = {
  nb: BAND_EDGES.length - 1,
  env: new Float32Array(6),
  loud: 0, loudMed: 0, loudSlow: 0, bright: 0, brightSlow: 0, brightMed: 0.3, bMin: 1, bMax: 0,
  flux: 0, fluxMean: 1e-3, bassFluxMean: 1e-3, lastOnset: -1, lastKick: -1, t: 0,
  onset: 0, kick: 0, flash: 0,
  db: null, td: null, prev: null,
  // ---- kick tracker: how distorted each kick is (D) and how fast it dies (tau10) ----
  // ---- kick detector: src/kick.ts (AudioWorklet live, KickDetector on the buffer offline) fills kickQ.
  // Fallback when AudioWorklet is missing, the FFT detector below (median latency ~56 ms vs ~28 ms).
  kickQ: [],
  // ---- FFT kick detector (40–130 Hz only). A kick must (1) rise ≥ 7 dB above the minimum of the last
  // 100 ms, (2) rise no less than 8 dB below how much the rest of the spectrum rose (so broadband
  // swells, crashes and drops don't count), (3) be within 10 dB of the song's recent (4 s) 80th-percentile
  // low-end level. On a ground-truth test: 69/71 kicks found, 9 false triggers.
  kh: [], kl: [], kickLvl: -100, kickTop: null,
  detectKick(kickP, restP) {
    const t = this.t, Lk = 10 * Math.log10(kickP + 1e-12), Lo = 10 * Math.log10(restP + 1e-12);
    while (this.kh.length && t - this.kh[0][0] > 0.1) this.kh.shift();
    let mk = Lk, mo = Lo; for (const [, a, b] of this.kh) { if (a < mk) mk = a; if (b < mo) mo = b; }
    this.kh.push([t, Lk, Lo]);
    this.kl.push([t, Lk]); while (this.kl.length && t - this.kl[0][0] > 4) this.kl.shift();
    const lv = this.kl.map((x) => x[1]).sort((a, b) => a - b), ref = lv[Math.floor(0.8 * (lv.length - 1))];
    const rk = Lk - mk, ro = Lo - mo;
    if (rk >= 7 && rk >= ro - 8 && Lk >= ref - 10 && Lk > -90 && t - this.lastKick > 0.12) {
      this.kick = Math.min(3, 1 + (rk - 7) / 6); this.lastKick = t;
    }
  },
  kt: null, kickPitch: 60, kickGain: 1, kickD: 0.5, kickR: NaN, kickTau: 0.18, kickE: 0, prevBass: 0, prevHm: 0,
  trackKick(bassP, hmP, lowP) {
    const t = this.t;
    if (this.kick) {
      if (this.kt && !this.kt.tauDone) this.kickTau = 0.6 * this.kickTau + 0.4 * clamp(t - this.kt.tPeak, 0.03, 0.8);
      this.kt = { t0: t, bPre: this.prevBass, hPre: this.prevHm, bMax: 0, hMax: 0, lMax: 0, dDone: false, tauDone: false, peakDb: -300, tPeak: t };
    }
    const k = this.kt;
    if (k) {
      const age = t - k.t0;
      k.bMax = Math.max(k.bMax, bassP); k.hMax = Math.max(k.hMax, hmP); k.lMax = Math.max(k.lMax, lowP);
      if (!k.dDone && age >= 0.08) {
        // distortion: rise in 160–1600 Hz energy vs rise in bass energy over the first 80 ms (dB)
        //   clean 808 ≈ −50, Embrionyc ≈ −8, Lil Texas ≈ −5, gabber ≈ 0   →  D = clamp((r + 18) / 16)
        k.dDone = true;
        const dB = Math.max(k.bMax - k.bPre, 0.3 * k.bMax), dH = Math.max(k.hMax - k.hPre, 0);
        const r = 10 * Math.log10((dH + 1e-6 * k.bMax) / (dB + 1e-20));
        if (r > -40) { this.kickR = r; this.kickD = clamp((r + 18) / 16, 0, 1); }
      }
      // decay: time from the bass peak until it has fallen 10 dB
      const bdb = 10 * Math.log10(bassP + 1e-12);
      if (bdb > k.peakDb) { k.peakDb = bdb; k.tPeak = t; }
      else if (!k.tauDone && bdb < k.peakDb - 10) { k.tauDone = true; this.kickTau = 0.6 * this.kickTau + 0.4 * clamp(t - k.tPeak, 0.03, 0.8); }
      if (!k.tauDone && age > 0.8) { k.tauDone = true; this.kickTau = 0.6 * this.kickTau + 0.4 * 0.8; }
      // emission envelope for the shockwave source: live bass energy relative to this kick's peak
      // strength: the live sub + bass (20–160 Hz) amplitude, relative to the loudest kicks of the song so far
      // (a peak level that forgets 0.3 dB/s). Emission ∝ √(low-end power), so the total wave energy a kick
      // puts out ∝ the low-end energy it actually has, long sub tails included. Loudest kicks peak at 1.
      const Lk = 10 * Math.log10(k.lMax + 1e-12);
      if (this.kickTop === null) this.kickTop = Lk;
      this.kickTop = Math.max(this.kickTop, Lk);
      const ref = Math.pow(10, this.kickTop / 10);
      this.kickGain = clamp(Math.sqrt(k.lMax / ref), 0, 1);
      this.kickE = age < 0.8 ? clamp(Math.sqrt(lowP / ref), 0, 1) : 0;
    } else this.kickE = 0;
    if (this.kickTop !== null) this.kickTop -= 0.3 / 60;
    this.prevBass = bassP; this.prevHm = hmP;
  },
  bs: Array.from({ length: 6 }, () => ({ mu: null, v: 36 })), ls: { mu: null, v: 36 }, brs: { mu: null, v: 36 }, mu: new Array(6).fill(null),
  // running mean/variance of a dB level (gated below −90 dB), returned as a centered score in [0,1]
  score(st, L, dt, tau, sMin, center, width) {
    if (L < -90) return 0;
    if (st.mu === null) { st.mu = L; st.v = 36; st.age = 0; }
    else {
      st.age += dt; const te = Math.min(tau, 1 + st.age);   // growing window while the song warms up
      st.mu = ema(st.mu, L, dt, te); st.v = ema(st.v, (L - st.mu) ** 2, dt, te);
    }
    const sd = Math.max(sMin, Math.sqrt(st.v));
    return clamp(center + (L - st.mu) / (width * sd), 0, 1);
  },
  resetStats() { for (const st of this.bs) { st.mu = null; st.v = 36; } this.ls.mu = null; this.ls.v = 36; this.brs.mu = null; this.brs.v = 36; this.mu.fill(null); },
  update(dt, live) {
    this.t += dt; this.onset = 0; this.kick = 0;
    if (!live) {
      this.kickQ.length = 0;
      for (let b = 0; b < this.nb; b++) this.env[b] = ema(this.env[b], 0, dt, 0.3);
      this.loud = ema(this.loud, 0, dt, 0.3); this.loudMed = ema(this.loudMed, 0, dt, 1);
      this.loudSlow = ema(this.loudSlow, 0, dt, 3); this.flash = ema(this.flash, 0, dt, 0.15);
      return;
    }
    const an = audio.analyser, n = 1024, sr = offline.on ? offline.buf.sampleRate : audio.ctx.sampleRate;
    if (!this.db || this.db.length !== n) { this.db = new Float32Array(n); this.prev = new Float32Array(n); }
    if (trial) offline.spectrum(this.db,audio.buffer,trial.time,true); else if (offline.on) offline.spectrum(this.db,offline.buf,offline.t,offline.mix); else an.getFloatFrequencyData(this.db);
    const hz = this.hz = sr / 2048;
    let flux = 0, bflux = 0, num = 0, den = 0, tot = 0;
    const E = new Float64Array(this.nb), cnt = new Float64Array(this.nb);
    let bassP = 0, hmP = 0, bassF = 0, kickP = 0, restP = 0, lowP = 0;   // 30–160 Hz (kick body) and 160–1600 Hz (where a distorted kick's harmonics land)
    for (let i = 1; i < n; i++) {
      const f = i * hz, m = Number.isFinite(this.db[i]) ? Math.pow(10, this.db[i] / 20) : 0;
      const p = m * m; tot += p; num += f * m; den += m;
      for (let b = 0; b < this.nb; b++) if (f >= BAND_EDGES[b] && f < BAND_EDGES[b + 1]) { E[b] += p; cnt[b]++; break; }
      if (f >= 30 && f < 160) { bassP += p; bassF += f * p; } else if (f >= 160 && f < 1600) hmP += p;
      if (f >= 40 && f < 130) kickP += p; else if (f >= 130 && f < 10000) restP += p;
      if (f >= 20 && f < 160) lowP += p;   // sub + bass: sets how strong the kick's shockwave is
      const lm = Math.log1p(1000 * m), d = lm - this.prev[i]; this.prev[i] = lm;
      if (d > 0 && f < 10000) { flux += d; if (f < 160) bflux += d; }
    }
    // bands → [0,1]. Each band level (dB, pink-tilt compensated) is scored against its own
    // running mean and spread over the last ~20 s, so heavily compressed masters don't sit
    // pinned at the top: x = 0.4 + (L − μ)/(3.5σ). A band also only counts as present if it
    // is within ~18–42 dB of the strongest band.
    const Ls = new Float64Array(this.nb);
    let mmax = -200;
    for (let b = 0; b < this.nb; b++) {
      const fc = Math.sqrt(BAND_EDGES[b] * BAND_EDGES[b + 1]);
      Ls[b] = 10 * Math.log10(E[b] / Math.max(1, cnt[b]) + 1e-12) + 10 * Math.log10(fc / 1000);
      if (this.mu[b] !== null) mmax = Math.max(mmax, this.mu[b]);
    }
    for (let b = 0; b < this.nb; b++) {
      const x = this.score(this.bs[b], Ls[b], dt, 20, 3, 0.4, 3.5);
      this.mu[b] = this.bs[b].mu;
      const pres = this.mu[b] === null ? 0 : clamp(1 - (mmax - this.mu[b] - 18) / 24, 0, 1);
      const y = x * pres;
      this.env[b] = ema(this.env[b], y, dt, y > this.env[b] ? 0.02 : 0.25);
    }
    // overall loudness: same scoring over ~30 s, so verse/chorus contrast survives compression
    const Lt = 10 * Math.log10(tot / n + 1e-12);
    const lx = this.score(this.ls, Lt, dt, 30, 2, 0.5, 2.5);
    this.loud = ema(this.loud, lx, dt, lx > this.loud ? 0.03 : 0.3);
    this.loudMed = ema(this.loudMed, this.loud, dt, 0.8);
    this.loudSlow = ema(this.loudSlow, this.loud, dt, 3);
    const cen = den > 0 ? num / den : 300;
    // brightness: log spectral centroid, then normalized to the range this song has used so far
    this.bright = clamp(Math.log2(cen / 200) / Math.log2(40), 0, 1);
    this.brightMed = ema(this.brightMed, this.bright, dt, 1.0);
    // scored against this song's last ~20 s (±2σ spans 0…1), so every song sweeps the whole F range
    this.brightSlow = ema(this.brightSlow, this.score(this.brs, this.brightMed, dt, 20, 0.03, 0.5, 2.0), dt, 2);
    // onsets: spectral flux against its own running mean
    this.fluxMean = ema(this.fluxMean, flux, dt, 1.0);
    this.bassFluxMean = ema(this.bassFluxMean, bflux, dt, 1.0);
    const r = flux / (this.fluxMean + 1e-6), rb = bflux / (this.bassFluxMean + 1e-6);
    if (r > 1.6 && this.t - this.lastOnset > 0.12 && this.loud > 0.12) { this.onset = Math.min(3, r - 1); this.lastOnset = this.t; }
    const track = trial ? null : hooks.kicks?.();   // the Studio kick track replaces the detector when it is on
    if (track) { this.kickQ.length = 0; if (offline.on) offline.kicks(); }
    const ks = trial ? trial.kicks() : track || (offline.on ? offline.kicks() : audio.kickNode ? this.kickQ.splice(0) : null);
    if (ks) {
      for (const k of ks) this.kick = Math.max(this.kick, Math.min(3, 1 + (k.rk - KICK.rise) / 6));
      if (this.kick) this.lastKick = this.t;
    } else this.detectKick(kickP, restP);
    this.trackKick(bassP, hmP, lowP);
    if (this.kt && bassP > 0) this.kickPitch = ema(this.kickPitch, clamp(bassF / bassP, 35, 160), 1 / 60, 0.05);
    this.flash = ema(Math.max(this.flash, this.onset ? 0.4 + 0.2 * this.onset : 0), 0, dt, 0.15);
  },
};

