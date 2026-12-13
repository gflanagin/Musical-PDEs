{
// ===========================================================================
// Music → (reaction–diffusion ⊕ forced 2D Navier–Stokes)
//   two chemicals on a 512² periodic grid (GPU; kinetics from src/rd.js: Gray–Scott, Brusselator,
//   Barkley, CGLE), advected by the velocity of a 64² pseudo-spectral vorticity solver (CPU) that is
//   forced by audio bands.
// ===========================================================================

const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const ema = (y, x, dt, tau) => y + (x - y) * (1 - Math.exp(-dt / tau));

const NGS = 512;          // chemistry grid
const NFL = 64;           // fluid grid
const NW = 256;           // shockwave grid
const BAND_EDGES = [30, 100, 250, 600, 1500, 4000, 12000];  // Hz → 6 bands
const SHELLS = [2, 3, 5, 7, 10, 14];                         // band b forces |k| ≈ SHELLS[b]
const BAND_NAMES = ['sub', 'bass', 'low-mid', 'mid', 'presence', 'air'];

// Kinetics (src/rd.js, RD): each model maps (brightness, loudness) to its two parameters (p, q).
// Gray–Scott: p = F, q = k on the saddle-node curve k_sn(F) = √F/2 − F (MAP = RD.gs.MAP).
const MAP = RD.gs.MAP;

// ---------------------------------------------------------------------------
// Audio
// ---------------------------------------------------------------------------
const audio = {
  ctx: null, analyser: null, out: null, src: null, buffer: null,
  playing: false, startedAt: 0, offset: 0, loop: false, name: '',
  async init() {
    if (!this.ctx) {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 2048;
      this.analyser.smoothingTimeConstant = 0;
      this.out = this.ctx.createGain();
      // audio output delay: kick detection (median ~28 ms, src/kick.js) + FFT band analysis + one frame and the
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
        k.port.onmessage = (e) => { if (!trial) feat.kickQ.push(e.data); };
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
    return this.loop ? t % this.duration : Math.min(t, this.duration);
  },
  play(at) {
    if (!this.buffer) return;
    this.stopSrc();
    if (at !== undefined) this.offset = at;
    if (this.offset >= this.duration) this.offset = 0;
    const src = this.ctx.createBufferSource();
    src.buffer = this.buffer; src.loop = this.loop;
    src.connect(this.analyser);
    src.start(0, this.offset);
    src.onended = () => { if (this.src === src) { this.playing = false; this.offset = 0; this.src = null; ui.sync(); if (this.onEnd) this.onEnd(); } };
    this.src = src; this.startedAt = this.ctx.currentTime - this.offset; this.playing = true;
  },
  pause() { if (!this.playing) return; this.offset = this.time; this.stopSrc(); this.playing = false; },
  stopSrc() { if (this.src) { const s = this.src; this.src = null; s.onended = null; try { s.stop(); } catch (e) {} } },
};

// ---- built-in demo track (synthesized offline, ~48 s at 120 bpm) ----------
async function makeDemo(sr) {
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
const offline = { on: false, t: 0, buf: null, fft: new FFT(2048), re: new Float64Array(2048), im: new Float64Array(2048),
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
const feat = {
  nb: BAND_EDGES.length - 1,
  env: new Float32Array(6),
  loud: 0, loudMed: 0, loudSlow: 0, bright: 0, brightSlow: 0, brightMed: 0.3, bMin: 1, bMax: 0,
  flux: 0, fluxMean: 1e-3, bassFluxMean: 1e-3, lastOnset: -1, lastKick: -1, t: 0,
  onset: 0, kick: 0, flash: 0,
  db: null, td: null, prev: null,
  // ---- kick tracker: how distorted each kick is (D) and how fast it dies (tau10) ----
  // ---- kick detector: src/kick.js (AudioWorklet live, KickDetector on the buffer offline) fills kickQ.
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
    if (trial) offline.spectrum(this.db,audio.buffer,trial.time,true); else if (offline.on) offline.spectrum(this.db); else an.getFloatFrequencyData(this.db);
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
    const ks = trial ? trial.kicks() : offline.on ? offline.kicks() : audio.kickNode ? this.kickQ.splice(0) : null;
    if (ks) {
      for (const k of ks) this.kick = Math.max(this.kick, Math.min(3, 1 + (k.rk - KICK.rise) / 6));
      if (this.kick) this.lastKick = this.t;
    } else this.detectKick(kickP, restP);
    this.trackKick(bassP, hmP, lowP);
    if (this.kt && bassP > 0) this.kickPitch = ema(this.kickPitch, clamp(bassF / bassP, 35, 160), 1 / 60, 0.05);
    this.flash = ema(Math.max(this.flash, this.onset ? 0.4 + 0.2 * this.onset : 0), 0, dt, 0.15);
  },
};

// ---------------------------------------------------------------------------
// WebGL
// ---------------------------------------------------------------------------
const canvas = $('view');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true });
let glOK = !!gl && !!gl.getExtension('EXT_color_buffer_float');
if (!glOK) $('nogl').hidden = false;

const VS = `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.0-1.0,0.0,1.0); }`;
const HEAD = `#version 300 es
precision highp float; precision highp sampler2D; precision highp int;
uniform sampler2D uState; out vec4 o;
ivec2 NS(){ return textureSize(uState,0); }
vec4 F(ivec2 q){ ivec2 n=NS(); return texelFetch(uState,(q%n+n)%n,0); }
`;
// one reaction–diffusion step of the current kinetics M (src/rd.js supplies DL, R, HS, …)
const fsRD = (M) => HEAD + M.hs + M.glsl + `
uniform float uP, uQ, uKap, uWs, uVoff, uSg, uBeta, uE0, uImgK, uQoff, uInv; uniform vec2 uSS, uLo, uHi; uniform sampler2D uVel, uWave, uImg;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 c = F(p).xy;
  vec2 lap = F(p+ivec2(1,0)).xy + F(p-ivec2(1,0)).xy + F(p+ivec2(0,1)).xy + F(p-ivec2(0,1)).xy - 4.0*c;
  // q varies with the local vorticity (Gray–Scott: the kill rate): eddies of one sign push it up, the
  // other down, so different regions sit in different regimes and the pattern takes on the flow's structure
  float w = texture(uVel, gl_FragCoord.xy/vec2(NS()) + uVoff).z;
  float ql = uQ + uKap*tanh(w*uWs);
  // image as a regime map: outside the image (mask m → 0) q moves toward the model's no-pattern value qOff,
  // inside it keeps the music's value, so the pattern lives only in the image and grows back there after kicks
  if (uImgK > 0.0) { float m = texture(uImg, gl_FragCoord.xy/vec2(NS())).r; if (uInv > 0.5) m = 1.0 - m; ql = mix(ql, uQoff, uImgK*(1.0 - m)); }
  // local reaction clock: global beat-pulse level plus a boost (or a slow-down) wherever a shockwave carries energy
  float sl = uSg;
  if (uBeta > 0.0) {
    float e = texelFetch(uWave, p*textureSize(uWave,0)/NS(), 0).z;
    float boost = uBeta*min(1.0, sqrt(max(e, 0.0)/uE0));        // ∝ local wave amplitude, capped
    if (!isnan(boost) && !isinf(boost)) sl = clamp(uSg + boost, 0.0, 1.0);   // uBeta ≥ 0: uSg + uBeta = 1, never clipped; uBeta < 0 slows
  }
  vec2 n = c + sl*(DL(lap, uP, ql) + R(c, uP, ql));
  if (any(isnan(n)) || any(isinf(n))) n = uSS;
  o = vec4(clamp(n, uLo, uHi), 0.0, 1.0);
}`;
// wave push: the shockwave as a velocity potential, u_w = P·c0·∇φ/√(e0/2) (≈ P cells/s at a full-strength
// crest, in chemistry cells), added to the backtrace; uPush = (P·Δt·c0/√(e0/2), 3·P·Δt): gain on ∇φ (φ per
// wave cell) and the cap on the displacement (3 full-strength crests), 0 = off. φ is
// interpolated bilinearly from the 256² wave lattice so the displacement has no 2×2 steps.
const FS_ADV = HEAD + `
uniform sampler2D uVel, uWave, uImg; uniform float uDisp, uVoff, uHold, uInv; uniform vec2 uPush;
// with an image, the chemicals inside it move with the flow slowed by (1 − hold·m): the image is a sticky region
// the flow drags at, not one it sweeps through (the flow itself is unchanged; the kicks' push is not slowed)
vec2 vel(vec2 pc){ vec2 u = texture(uVel, pc/vec2(NS()) + uVoff).xy;
  if (uHold > 0.0) { float m = texture(uImg, pc/vec2(NS())).r; if (uInv > 0.5) m = 1.0 - m; u *= 1.0 - uHold*m; }
  return u; }
float phW(ivec2 q){ ivec2 n=textureSize(uWave,0); return texelFetch(uWave, (q%n+n)%n, 0).x; }
float phB(vec2 x){ vec2 y = x - 0.5, f = fract(y); ivec2 i = ivec2(floor(y));
  return mix(mix(phW(i), phW(i+ivec2(1,0)), f.x), mix(phW(i+ivec2(0,1)), phW(i+ivec2(1,1)), f.x), f.y); }
vec2 push(vec2 pc){
  if (uPush.x == 0.0) return vec2(0.0);
  vec2 x = pc*vec2(textureSize(uWave,0))/vec2(NS());
  vec2 g = 0.5*vec2(phB(x+vec2(1,0)) - phB(x-vec2(1,0)), phB(x+vec2(0,1)) - phB(x-vec2(0,1)));
  vec2 d = uPush.x*g; float L = length(d), Lm = uPush.y;
  if (isnan(L) || isinf(L)) return vec2(0.0);
  return L > Lm ? d*(Lm/L) : d;
}
vec4 cr(vec2 pc){  // Catmull–Rom, clamped to the local 2×2 range (no new extrema)
  vec2 q = pc - 0.5, fl = floor(q), f = q - fl; ivec2 i0 = ivec2(fl);
  vec4 wx = vec4(f.x*(-0.5+f.x*(1.0-0.5*f.x)), 1.0+f.x*f.x*(-2.5+1.5*f.x), f.x*(0.5+f.x*(2.0-1.5*f.x)), f.x*f.x*(-0.5+0.5*f.x));
  vec4 wy = vec4(f.y*(-0.5+f.y*(1.0-0.5*f.y)), 1.0+f.y*f.y*(-2.5+1.5*f.y), f.y*(0.5+f.y*(2.0-1.5*f.y)), f.y*f.y*(-0.5+0.5*f.y));
  vec4 r = vec4(0.0);
  for(int j=0;j<4;j++){ vec4 row=vec4(0.0); for(int i=0;i<4;i++) row += wx[i]*F(i0+ivec2(i-1,j-1)); r += wy[j]*row; }
  vec4 s0=F(i0), s1=F(i0+ivec2(1,0)), s2=F(i0+ivec2(0,1)), s3=F(i0+ivec2(1,1));
  return clamp(r, min(min(s0,s1),min(s2,s3)), max(max(s0,s1),max(s2,s3)));
}
void main(){
  vec2 p = gl_FragCoord.xy;
  vec2 pm = p - 0.5*uDisp*vel(p);       // midpoint (RK2) backtrace
  o = cr(p - uDisp*vel(pm) - push(p));
}`;
// the image as a source: seed sites on a jittered lattice about one pattern wavelength apart (≈ 12 cells). Each
// frame a site inside the image fires with probability uP (= 1 − e^{−rate·dt}) if the pattern there is gone
// (the model's COV at the site is 0), dropping the model's onset seed SPL in a disc of radius 5. The flow and the
// kicks carry pattern out of the image, where it dies (regime map), and the image keeps re-igniting it: Gray–Scott's
// blank state is stable, so without a source an emptied letter stays empty. uAll = 1 fires every site inside the
// image whatever is there ("Seed from image"): a field of spots in the image's shape, not a solid block (a solid
// block decays in Gray–Scott's sparse-spot regime).
const fsImgSeed = (M) => HEAD + M.hs + M.glsl + `
uniform sampler2D uImg; uniform float uInv, uP, uAll; uniform uint uFrame;
uint hsh(uvec3 v){ v = v*1664525u + 1013904223u; v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y; v ^= v >> 16u;
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y; return v.x; }
float h01(uvec3 v){ return float(hsh(v) >> 8u)/16777216.0; }
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = F(p); vec2 n = vec2(NS());
  int K = int(n.x/12.0 + 0.5); float S = n.x/float(K);           // K sites per side, so the lattice tiles the torus
  ivec2 c0 = ivec2(floor(gl_FragCoord.xy/S));
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    ivec2 c = ((c0 + ivec2(i, j)) % K + K) % K; uvec3 hc = uvec3(uvec2(c), 0u);
    vec2 ctr = (vec2(c) + 0.5 + 0.6*(vec2(h01(hc + uvec3(0,0,1u)), h01(hc + uvec3(0,0,2u))) - 0.5))*S;
    float m = texture(uImg, ctr/n).r; if (uInv > 0.5) m = 1.0 - m;
    m = smoothstep(0.4, 0.8, m);
    if (m <= 0.0 || h01(uvec3(uvec2(c), uFrame + 7u)) >= uP*m) continue;
    if (uAll < 0.5 && COV(F(ivec2(ctr)).xy) > 0.5) continue;
    vec2 d = (fract((gl_FragCoord.xy - ctr)/n + 0.5) - 0.5)*n;
    float w = 1.0 - smoothstep(2.75, 5.0, length(d));
    if (w > 0.0) s.xy = SPL(s.xy, w, d);
  }
  o = s;
}`;
// onset seeds: SPL (per model) inside each disc; a negative strength relaxes toward the steady state
const fsSplat = (M) => HEAD + M.hs + M.glsl + `
uniform vec4 uS[8]; uniform int uCount; uniform vec2 uSS;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = F(p); vec2 n = vec2(NS());
  for(int i=0;i<8;i++){ if(i>=uCount) break;
    vec2 d = (fract(gl_FragCoord.xy/n - uS[i].xy + 0.5) - 0.5)*n;
    float m = (1.0 - smoothstep(0.55*uS[i].z, uS[i].z, length(d))) * abs(uS[i].w);
    if (uS[i].w > 0.0) s.xy = SPL(s.xy, m, d); else s.xy = mix(s.xy, uSS, m);
  }
  o = s;
}`;
// shockwave: damped (Klein–Gordon) wave equation with speed set by the chemicals,
//   φ_tt = ∇·(c²∇φ) − γ φ_t − m² φ + source,   c = c0·clamp(1 − α (b + λ tanh(ω/ω_s)), 0.15, 1.6)
// the medium is the pattern (b, or the model's WM, slows the wave) plus the eddies (one sign of vorticity slows it, the
// other speeds it up), so a ring crumples on blobs and wobbles at the eddy scale; α sets how much
// state = (φ, φ_t, local energy, ·); symplectic Euler; c in cells/s
const fsWave = (M) => HEAD + M.hs + M.glsl + `
uniform sampler2D uChem, uVel; uniform float uDt, uC0, uGam, uM2, uAlpha, uLam, uWs, uVoff; uniform vec4 uSrc;
float cc(ivec2 q){ ivec2 n=NS(); q=(q%n+n)%n;
  float b=WM(texelFetch(uChem, q*textureSize(uChem,0)/n, 0).xy);   // Gray–Scott: b
  float w=texture(uVel, (vec2(q)+0.5)/vec2(n) + uVoff).z;
  return uC0*clamp(1.0-uAlpha*(b + uLam*tanh(w*uWs)), 0.15, 1.6); }
void main(){
  ivec2 p=ivec2(gl_FragCoord.xy); vec4 s=F(p);
  float fE=F(p+ivec2(1,0)).x, fW=F(p-ivec2(1,0)).x, fN=F(p+ivec2(0,1)).x, fS=F(p-ivec2(0,1)).x;
  float c=cc(p), c2=c*c;
  float cE=cc(p+ivec2(1,0)), cW=cc(p-ivec2(1,0)), cN=cc(p+ivec2(0,1)), cS=cc(p-ivec2(0,1));
  float lap = 0.5*((cE*cE+c2)*(fE-s.x) + (cW*cW+c2)*(fW-s.x) + (cN*cN+c2)*(fN-s.x) + (cS*cS+c2)*(fS-s.x));
  vec2 n=vec2(NS()); vec2 d=(fract(gl_FragCoord.xy/n - uSrc.xy + 0.5)-0.5)*n;
  float src = uSrc.z*exp(-dot(d,d)/(uSrc.w*uSrc.w));
  float psi = s.y + uDt*(lap - uGam*s.y - uM2*s.x + src);
  float phi = s.x + uDt*psi;
  float gx=0.5*(fE-fW), gy=0.5*(fN-fS);
  float en = psi*psi + c2*(gx*gx+gy*gy);
  if (isnan(en) || isinf(en) || abs(phi) > 1e4 || abs(psi) > 1e7) { phi = 0.0; psi = 0.0; en = 0.0; }   // never let a blow-up spread
  o = vec4(phi, psi, en, 1.0);
}`;
// block max of the shockwave energy (4×4 → 64²), for normalizing the wave → reaction coupling
const FS_WRED = HEAD + `
void main(){ ivec2 p = ivec2(gl_FragCoord.xy)*4; float m = 0.0;
  for(int j=0;j<4;j++) for(int i=0;i<4;i++) m = max(m, texelFetch(uState, p+ivec2(i,j), 0).z);
  o = vec4(m, 0.0, 0.0, 1.0); }`;
// wave → fill: wherever a shockwave passes, relax the chemicals toward a target state,
//   c ← c + (1 − e^{−|μ| A Δt}) (c* − c),   A = min(1, √(e/e0)),
// c* = the steady state (μ < 0: the ring erases pattern) or the model's onset seed SPL(c, 1, ∇φ) (μ > 0:
// the ring fills). Exact for the linear relaxation, so it can't overshoot or go negative; once per frame.
const fsWFill = (M) => HEAD + M.hs + M.glsl + `
uniform sampler2D uWave; uniform float uMu, uDt, uE0, uRip; uniform vec2 uSS, uLo, uHi;
float ph(ivec2 q){ ivec2 n=textureSize(uWave,0); return texelFetch(uWave, (q%n+n)%n, 0).x; }
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = F(p);
  ivec2 q = p*textureSize(uWave,0)/NS();
  // envelope mode: A = min(1, √(e/e0)), sign of μ picks erase/fill; ripple mode (uRip = 1/φ_ref > 0):
  // A = clamp(φ/φ_ref, −1, 1), so crests fill and troughs erase (μ < 0 flips that) and the ring's oscillation
  // is printed into the pattern as concentric bands
  float a = uRip > 0.0 ? clamp(texelFetch(uWave, q, 0).x*uRip, -1.0, 1.0) : min(1.0, sqrt(max(texelFetch(uWave, q, 0).z, 0.0)/uE0));
  float sg = uMu*(uRip > 0.0 ? sign(a) : 1.0);
  float m = 1.0 - exp(-abs(uMu*a)*uDt);
  if (!(m > 0.0) || m > 1.0) { o = s; return; }        // no wave here (also catches NaN)
  vec2 g = vec2(ph(q+ivec2(1,0)) - ph(q-ivec2(1,0)), ph(q+ivec2(0,1)) - ph(q-ivec2(0,1)));
  vec2 tgt = sg < 0.0 ? uSS : SPL(s.xy, 1.0, g);
  vec2 n = s.xy + m*(tgt - s.xy);
  if (any(isnan(n)) || any(isinf(n))) n = s.xy;
  o = vec4(clamp(n, uLo, uHi), s.zw);
}`;
// 8×8 block means of (H, H², u, COV); Gray–Scott: H = b, COV = [b > 0.1]
const fsRed = (M) => HEAD + M.hs + M.glsl + `
void main(){ ivec2 p = ivec2(gl_FragCoord.xy)*8; vec4 s = vec4(0.0);
  for(int j=0;j<8;j++) for(int i=0;i<8;i++){ vec2 c = texelFetch(uState, p+ivec2(i,j), 0).xy; float h = H(c); s += vec4(h, h*h, c.x, COV(c)); }
  o = s/64.0; }`;
// colormaps: "Shifting hues" (index 0) is the cosine palette whose hue follows brightness/loudness;
// the others are fixed, piecewise-linear through ≤ 16 sRGB stops (10 evenly spaced matplotlib samples)
const COLORMAPS = [
  ['Shifting hues', null],
  ['Viridis', ['440154', '482878', '3e4989', '31688e', '26828e', '1f9e89', '35b779', '6ece58', 'b5de2b', 'fde725']],
  ['Magma', ['000004', '180f3d', '440f76', '721f81', '9e2f7f', 'cd4071', 'f1605d', 'fd9668', 'feca8d', 'fcfdbf']],
  ['Inferno', ['000004', '1b0c41', '4a0c6b', '781c6d', 'a52c60', 'cf4446', 'ed6925', 'fb9b06', 'f7d13d', 'fcffa4']],
  ['Plasma', ['0d0887', '46039f', '7201a8', '9c179e', 'bd3786', 'd8576b', 'ed7953', 'fb9f3a', 'fdca26', 'f0f921']],
  ['Turbo', ['30123b', '4662d7', '36aaf9', '1ae4b6', '72fe5e', 'c8ef34', 'faba39', 'f66b19', 'ca2a04', '7a0403']],
  ['Ice', ['0b1d3a', '1f4e8c', '4a8fd0', '9fd3f2', 'f0fbff']],
  ['Grayscale', ['262626', 'ffffff']],
  ['Abyss', ['010513', '08224b', '005a70', '25dada', 'eaffff']],
  ['Acid', ['050805', '10431c', '62b415', 'c9ff08', 'ffff90']],
  ['Blood Moon', ['090208', '50081e', 'c51b26', 'f48b49', 'fff3cf']],
  ['Cyberpunk', ['070525', '4426ae', 'ff2399', '24d5fc', 'd4ffff']],
  ['Amethyst', ['0b0618', '38116a', '844bca', 'd2aaff', 'f5f5ff']],
  ['Solar Flare', ['080005', '99081b', 'ff5510', 'ffcd22', 'ffffee']],
  ['Toxic', ['140626', '73098d', 'ff24be', '9bea26', 'eeff98']],
  ['Glacier', ['030813', '284668', '629ac8', '96f3ff', 'ffffff']],
  ['Aurum', ['090603', '553417', 'c47c20', 'ffd34c', 'fff5dd']],
  ['Infrared', ['0d123b', '6525ae', 'e42537', 'ffce25', 'ffffff']],
  ['Alien', ['020809', '047873', '22efb7', 'b4f540', 'ffffbe']],
  ['Industrial', ['08090c', '38414a', '939fa6', 'e4e8e6', 'ff5400']],
  ['Psychedelic', ['ff1068', '6725ff', '00e5ff', '70ff19', 'ffd71b', 'ff1068']],
  ['Deep Sea', ['020414', '222063', '006980', '19efbc', 'a4ff91']],
];
// Surface recipes use palette names so adding a palette cannot shift a look.
const surfaceLooks = [
  // name, palette, material, motion, light, relief, broad slopes, curvature, occlusion, bloom
  ['Original', 'Shifting hues', 0, 0, 0, 1, 0, 0, 0, 0],
  ['Violet Glass', 'Amethyst', 8, 1, 0, 1.4, .40, .10, .35, .10],
  ['Mercury', 'Grayscale', 1, 1, 1, 1.8, .75, .15, .40, .10],
  ['Industrial', 'Industrial', 2, 1, 2, 2.7, .35, .75, .80, .15],
  ['Acid Bath', 'Acid', 3, 3, 2, 2.1, .70, .30, .25, .25],
  ['Magma Chamber', 'Solar Flare', 6, 1, 2, 1.6, .35, .35, .20, .65],
  ['Deep Ocean', 'Abyss', 4, 1, 1, 1.3, .30, .20, .45, .55],
  ['Neural Network', 'Alien', 7, 2, 0, 1, 0, 0, 0, .50],
  ['Cyber Cathedral', 'Amethyst', 1, 1, 2, 2.8, .90, .50, .85, .25],
  ['Liquid Gold', 'Aurum', 1, 1, 1, 1.5, .60, .40, .65, .25],
  ['Red Dunes', 'Blood Moon', 5, 1, 1, 1.2, 1, .55, .75, .05],
];

const cmapData = (i) => { const s = COLORMAPS[i] && COLORMAPS[i][1], a = new Float32Array(48);
  if (s) s.forEach((h, j) => { for (let c = 0; c < 3; c++) a[3 * j + c] = parseInt(h.slice(2 * c, 2 * c + 2), 16) / 255; });
  return { a, n: s ? s.length : 0 }; };
// needs pal() defined first; t = 0 → faint edge of a blob, 1 → its core
const CMAP_GLSL = `
uniform vec3 uCm[16]; uniform int uCmN;
vec3 cmap(float t){
  if (uCmN < 2) return pal(0.15 + 0.7*t);
  float x = (0.1 + 0.9*clamp(t, 0.0, 1.0))*float(uCmN - 1); int i = min(int(x), uCmN - 2);
  return mix(uCm[i], uCm[i+1], x - float(i)); }`;
// Each renderer supplies heightAt in its native grid coordinates.
const SURFACE_GLSL = `
uniform int uMaterial;
uniform float uRelief, uAngle;
uniform vec3 uDetail;
uniform vec2 uTint; // cosine and sine of rotation around the neutral RGB axis
vec3 tint(vec3 rgb){
  vec3 axis = vec3(0.577350269);
  return clamp(rgb*uTint.x + cross(axis,rgb)*uTint.y + axis*dot(axis,rgb)*(1.0-uTint.x),0.0,1.0);
}
vec3 shadeSurface(vec2 pc, float b, float c, float gain){
  float xp = heightAt(pc+vec2(1,0)), xm = heightAt(pc-vec2(1,0));
  float yp = heightAt(pc+vec2(0,1)), ym = heightAt(pc-vec2(0,1));
  float gx = xp-xm, gy = yp-ym;
  vec2 slope = vec2(gx,gy)*gain;
  vec2 normalSlope = slope;
  float cavity = 0.0;
  if ((uDetail.x > 0.0 || uDetail.z > 0.0) && uRelief > 0.0) {
    // Opposing samples cancel a planar tilt. Only enclosing pairs cast shade.
    for (int i=0; i<2; ++i) {
      float d = i==0 ? 4.0 : 16.0;
      vec2 hi = vec2(heightAt(pc+vec2(d,0)),heightAt(pc+vec2(0,d)));
      vec2 lo = vec2(heightAt(pc-vec2(d,0)),heightAt(pc-vec2(0,d)));
      normalSlope += uDetail.x*(hi-lo)*gain/d;
      vec2 walls = max(min(hi,lo)-b,0.0)*gain*uRelief/d;
      cavity += dot(walls,vec2(1.0));
    }
  }
  vec3 N = normalize(vec3(-normalSlope*uRelief,1.0));
  mat2 turn = mat2(cos(uAngle),sin(uAngle),-sin(uAngle),cos(uAngle));
  vec3 L = normalize(vec3(turn*vec2(-0.45,0.55),0.75));
  float dif = max(dot(N,L),0.0), spec = pow(max(dot(reflect(-L,N), vec3(0,0,1)),0.0), 28.0);
  vec3 base = tint(cmap(c));
  vec3 chem = base * (0.35 + 0.85*dif) + 0.35*spec*c;
  float rim = 1.0-N.z;
  if (uMaterial == 1 || uMaterial == 2) {
    // Analytic studio reflection: a dark horizon between two broad light strips.
    vec3 r = reflect(vec3(0,0,-1),N);
    float y = dot(r.xy,L.xy) + 0.16*r.z;
    float sky = smoothstep(-0.12,0.35,y);
    float strips = exp(-70.0*(y-0.39)*(y-0.39)) + 0.6*exp(-180.0*(y+0.28)*(y+0.28));
    if (uMaterial == 1)
      chem = mix(vec3(0.86,0.91,1.0),base,0.36)*(0.06+0.54*sky+strips)+0.35*spec;
    else
      chem = base*(0.045+0.12*dif+rim*0.8) + vec3(0.82,0.88,1.0)*(0.32*strips+spec*spec);
  } else if (uMaterial == 3) {
    vec3 film = 0.5+0.5*cos(6.28318*(1.6*rim+0.28*c)+vec3(0,2.1,4.2));
    chem = mix(base,film,0.72)*(0.28+0.85*dif)+0.45*spec+0.15*rim;
  } else if (uMaterial == 4) {
    float edge = 1.0-exp(-2.2*length(slope));
    chem = base*(0.08+0.16*dif+1.3*edge)+0.32*edge*edge;
  } else if (uMaterial == 5) {
    chem = base*(0.14+0.92*dif);
  } else if (uMaterial == 6) {
    // Hot seams follow the lower concentration contour beneath a dark crust.
    float seam = exp(-45.0*(c-0.32)*(c-0.32)) * smoothstep(0.015,0.4,length(slope));
    chem = base*(0.035+0.12*dif+1.4*seam) + vec3(1.0,0.52,0.08)*pow(seam,5.0) + 0.18*spec;
  } else if (uMaterial == 7) {
    // Two antialiased isolines with a softer secondary halo.
    float d = min(abs(c-0.38),abs(c-0.79));
    float width = max(0.012,0.6*fwidth(c));
    float line = (1.0-smoothstep(0.0,width,d))*smoothstep(0.0,0.08,length(slope));
    chem = base*(0.025+0.45*exp(-20.0*d)+1.1*line)+0.32*line;
  } else if (uMaterial == 8) {
    // Broad, dim reflections keep moving Gray-Scott fronts from sparkling.
    float edge = smoothstep(0.0,1.0,rim);
    chem = base*(0.22+0.36*dif)+vec3(0.29,0.52,0.10)*edge+0.12*sqrt(spec);
  }
  // Negative discrete Laplacian is positive on crests.
  if (uDetail.y > 0.0) {
    float crest = tanh((4.0*b-xp-xm-yp-ym)*gain*uRelief*2.0);
    chem *= 1.0 + 0.65*uDetail.y*crest;
  }
  if (uDetail.z > 0.0) chem *= 1.0-0.8*uDetail.z*(1.0-exp(-2.0*cavity));
  return chem;
}`;

// display height H (per model), c = smoothstep(HS.x, HS.y, H), relief from ∇H × HS.z
const fsDraw = (M) => HEAD + M.hs + M.glsl + `
uniform sampler2D uVel, uWave, uTrail; uniform vec2 uRes; uniform float uFocus, uZoom, uHue, uFlash, uVoff, uWaveVis, uE0, uTrOn; uniform int uView;
vec4 bil(vec2 pc){ vec2 q=pc-0.5, fl=floor(q), f=q-fl; ivec2 i=ivec2(fl);
  return mix(mix(F(i),F(i+ivec2(1,0)),f.x), mix(F(i+ivec2(0,1)),F(i+ivec2(1,1)),f.x), f.y); }
vec3 pal(float t){ return 0.5 + 0.5*cos(6.28318*(vec3(1.0,1.0,1.0)*t + vec3(0.0,0.12,0.25) + uHue)); }
${CMAP_GLSL}
float heightAt(vec2 p){ return H(bil(p).xy); }
${SURFACE_GLSL}
void main(){
  vec2 n = vec2(NS());
  vec2 uv = (gl_FragCoord.xy - 0.5*uRes)/min(uRes.x,uRes.y)/uZoom + 0.5;
  vec2 pc = fract(uv)*n;
  float b = heightAt(pc);
  float c = smoothstep(HS.x, HS.y, b);
  vec3 chem = uView < 2 ? shadeSurface(pc,b,c,HS.z) : vec3(0.0);
  float w = texture(uVel, fract(uv) + uVoff).z;
  vec3 flow = mix(vec3(0.10,0.55,0.95), vec3(0.98,0.35,0.30), 0.5+0.5*tanh(0.35*w)) * min(1.0, abs(tanh(0.35*w))*1.4);
  vec3 bg = vec3(0.025,0.03,0.05);
  if(uView==1 || uView==2) bg += 0.22*flow;
  vec3 col = mix(bg, chem, smoothstep(0.0, 0.35, c));
  if(uView==2) col = bg*0.4 + 0.9*flow + 0.10*c;
  if (uWaveVis > 0.0) { float ring = min(1.0, sqrt(max(texelFetch(uWave, ivec2(fract(uv)*vec2(textureSize(uWave,0))), 0).z, 0.0)/uE0));
    if (!isnan(ring)) col += uWaveVis*0.28*vec3(0.55,0.85,1.0)*ring*ring; }
  // flow tracers (screen-space trail buffer): screen blend over the chemicals; "Tracers only" shows them alone
  if (uTrOn > 0.0) { vec3 tr = 1.0 - exp(-max(texelFetch(uTrail, ivec2(gl_FragCoord.xy), 0).rgb, 0.0));
    col = uView == 3 ? bg*0.6 + tr : 1.0 - (1.0 - col)*(1.0 - tr); }
  else if (uView == 3) col = bg*0.6;
  if (any(isnan(col))) col = vec3(0.0);
  col *= 1.0 + uFlash*0.35;
  if (uFocus > 0.0) {
    float d = length(gl_FragCoord.xy - 0.5*uRes)/min(uRes.x,uRes.y);
    float r = mix(0.5*length(uRes)/min(uRes.x,uRes.y)+0.15, 0.45, uFocus);
    col *= 1.0 - 0.60*smoothstep(r-0.15,r+0.15,d);
  }
  vec2 v = gl_FragCoord.xy/uRes - 0.5; col *= 1.0 - 0.35*dot(v,v);
  o = vec4(pow(col, vec3(0.9)), 1.0);
}`;

// ---- particles: flow tracers (stirred mode) and sand (Chladni mode) --------------------------------------
// state texture (x, y, age, lifetime), one texel per particle; random numbers from a hash of the texel and a seed
const PART_GLSL = `
uvec2 pcg2(uvec2 v){ v = v*1664525u + 1013904223u; v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> 16u;
  v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> 16u; return v; }
vec2 rnd2(uint salt){ return vec2(pcg2(uvec2(gl_FragCoord.xy) ^ uvec2(salt*747796405u, floatBitsToUint(uSeed) + salt))) / 4294967296.0; }
vec4 vF(ivec2 q){ ivec2 n = textureSize(uVel,0); return texelFetch(uVel, (q%n+n)%n, 0); }
// fluid velocity at x ∈ [0,1)² (the chemistry tile), Catmull–Rom through the 64² nodes (node i sits at i/64, as
// in the chemistry's bilinear lookup); unclamped: the field is smooth (|k| ≤ 21 after dealiasing)
vec2 vel(vec2 x){
  vec2 g = x*vec2(textureSize(uVel,0)), fl = floor(g), f = g - fl; ivec2 i0 = ivec2(fl);
  vec4 wx = vec4(f.x*(-0.5+f.x*(1.0-0.5*f.x)), 1.0+f.x*f.x*(-2.5+1.5*f.x), f.x*(0.5+f.x*(2.0-1.5*f.x)), f.x*f.x*(-0.5+0.5*f.x));
  vec4 wy = vec4(f.y*(-0.5+f.y*(1.0-0.5*f.y)), 1.0+f.y*f.y*(-2.5+1.5*f.y), f.y*(0.5+f.y*(2.0-1.5*f.y)), f.y*f.y*(-0.5+0.5*f.y));
  vec2 r = vec2(0.0);
  for (int j=0;j<4;j++) for (int i=0;i<4;i++) r += wx[i]*wy[j]*vF(i0+ivec2(i-1,j-1)).xy;
  return r;
}`;
// tracers: dx/dt = u(x) + u_w(x), the chemistry's own transport (RK2 midpoint, uSub substeps, uH = T/2π tile
// units per unit velocity), plus the wave push (same displacement as the chemistry's backtrace, in tile units).
// After its lifetime (2–6 s) a tracer reappears at a uniform random point, which keeps the cloud uniform.
const FS_TRK = HEAD + `
uniform sampler2D uVel, uWave; uniform float uH, uDt, uSeed, uNG; uniform vec2 uPush; uniform int uSub;
${PART_GLSL}
float phW(ivec2 q){ ivec2 n=textureSize(uWave,0); return texelFetch(uWave, (q%n+n)%n, 0).x; }
float phB(vec2 x){ vec2 y = x - 0.5, f = fract(y); ivec2 i = ivec2(floor(y));
  return mix(mix(phW(i), phW(i+ivec2(1,0)), f.x), mix(phW(i+ivec2(0,1)), phW(i+ivec2(1,1)), f.x), f.y); }
vec2 push(vec2 uv){
  if (uPush.x == 0.0) return vec2(0.0);
  vec2 x = uv*vec2(textureSize(uWave,0));
  vec2 g = 0.5*vec2(phB(x+vec2(1,0)) - phB(x-vec2(1,0)), phB(x+vec2(0,1)) - phB(x-vec2(0,1)));
  vec2 d = uPush.x*g; float L = length(d);
  if (isnan(L) || isinf(L)) return vec2(0.0);
  return (L > uPush.y ? d*(uPush.y/L) : d)/uNG;
}
void main(){
  vec4 s = F(ivec2(gl_FragCoord.xy)); vec2 x = s.xy;
  float h = uH/float(uSub);
  for (int k=0;k<8;k++){ if (k >= uSub) break; vec2 xm = x + 0.5*h*vel(fract(x)); x += h*vel(fract(xm)); }
  x += push(fract(x));
  float age = s.z + uDt, life = s.w;
  if (age > life || any(isnan(x)) || any(isinf(x)) || life <= 0.0) { x = rnd2(1u); age = 0.0; life = mix(2.0, 6.0, rnd2(2u).x); }
  o = vec4(fract(x), age, life);
}`;
// sand on the plate torus [0,2)² (four mirrored plates): Euler–Maruyama for dX = −χ∇A² dt + √(2κ(A² + ε)) dW
// (Itô), uSub substeps; the drift is capped at 0.005 plate per substep. Optional stirring by the fluid
// (uStir = gain·T/π: fluid [0,2π)² ↔ plate torus [0,2)²). Grains never respawn.
const FS_SAND = HEAD + `
uniform sampler2D uVel, uFld; uniform float uDt, uKap, uChi, uEps, uSeed, uStir; uniform int uSub;
${PART_GLSL}
void main(){
  vec4 s = F(ivec2(gl_FragCoord.xy)); vec2 x = s.xy;
  float h = uDt/float(uSub);
  for (int k=0;k<32;k++){ if (k >= uSub) break;
    vec3 f = texture(uFld, x*0.5).xyz;
    vec2 dr = -uChi*f.yz*h; float L = length(dr); if (L > 0.005) dr *= 0.005/L;
    vec2 u = rnd2(uint(3 + 2*k)); vec2 xi = sqrt(-2.0*log(max(u.x, 1e-7)))*vec2(cos(6.2831853*u.y), sin(6.2831853*u.y));
    x += dr + sqrt(2.0*uKap*(max(f.x, 0.0) + uEps)*h)*xi;
  }
  if (uStir != 0.0) x += uStir*vel(fract(x*0.5));
  if (any(isnan(x)) || any(isinf(x))) x = 2.0*rnd2(1u);
  o = vec4(mod(x, 2.0), s.z + uDt, s.w);
}`;
// pour the sand: uniform on the torus, or (uImgOn) by rejection sampling of the image mask, one copy per plate
const FS_SANDSEED = HEAD + `
uniform sampler2D uImg; uniform float uSeed, uImgOn, uInv;
uvec2 pcg2(uvec2 v){ v = v*1664525u + 1013904223u; v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> 16u;
  v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> 16u; return v; }
vec2 rnd2(uint salt){ return vec2(pcg2(uvec2(gl_FragCoord.xy) ^ uvec2(salt*747796405u, floatBitsToUint(uSeed) + salt))) / 4294967296.0; }
void main(){
  vec2 x = 2.0*rnd2(1u);
  if (uImgOn > 0.0) for (int k=0;k<32;k++){ vec2 y = 2.0*rnd2(uint(5 + k)); float m = texture(uImg, fract(y)).r; if (uInv > 0.5) m = 1.0 - m;
    if (rnd2(uint(60 + k)).x < m) { x = y; break; } }
  o = vec4(x, 0.0, 1e9);
}`;
// the plate's vibration A²(x) and its gradient on [0,2)² (texel i at x = (i + 0.5)·2/res), summed over the modes
// [n, m, coef, slot] from ClaPlate.modes() (src/chladni.js): A² = Σ_slots (Σ coef·cos(nπx)cos(mπy))²
const FS_CLAF = `#version 300 es
precision highp float; precision highp int; out vec4 o;
uniform vec4 uM[${CLA.maxModes}]; uniform int uN; uniform float uRes;
void main(){
  const float PI = 3.14159265359; vec2 x = gl_FragCoord.xy*(2.0/uRes);
  float A2 = 0.0, gx = 0.0, gy = 0.0, S = 0.0, Sx = 0.0, Sy = 0.0; int cur = -1;
  for (int i=0;i<${CLA.maxModes};i++){ if (i >= uN) break;
    vec4 m = uM[i]; int sl = int(m.w + 0.5);
    if (sl != cur) { A2 += S*S; gx += 2.0*S*Sx; gy += 2.0*S*Sy; S = 0.0; Sx = 0.0; Sy = 0.0; cur = sl; }
    float ax = PI*m.x*x.x, ay = PI*m.y*x.y, cx = cos(ax), sx = sin(ax), cy = cos(ay), sy = sin(ay);
    S += m.z*cx*cy; Sx -= m.z*PI*m.x*sx*cy; Sy -= m.z*PI*m.y*cx*sy;
  }
  A2 += S*S; gx += 2.0*S*Sx; gy += 2.0*S*Sy;
  o = vec4(A2, gx, gy, 1.0);
}`;
// Chladni picture: dark plate (optionally tinted by A²), sand density from the trail buffer through the colormap
const FS_CLAD = `#version 300 es
precision highp float; precision highp sampler2D; precision highp int; out vec4 o;
uniform sampler2D uFld, uTrail; uniform vec2 uRes; uniform float uZoom, uHue, uFlash, uVib;
vec3 pal(float t){ return 0.5 + 0.5*cos(6.28318*(vec3(1.0,1.0,1.0)*t + vec3(0.0,0.12,0.25) + uHue)); }
${CMAP_GLSL}
uniform bool uFlatSand;
float heightAt(vec2 p){
  ivec2 idx = clamp(ivec2(p),ivec2(0),textureSize(uTrail,0)-1);
  return 1.0-exp(-max(texelFetch(uTrail,idx,0).r,0.0));
}
${SURFACE_GLSL}
void main(){
  vec2 uv = (gl_FragCoord.xy - 0.5*uRes)/min(uRes.x,uRes.y)/uZoom + 0.5;   // plate units, plate = [0,1]²
  vec3 bg = vec3(0.028, 0.03, 0.04);
  if (uVib > 0.0) { float a = texture(uFld, uv*0.5).x; if (!isnan(a)) bg += uVib*0.12*tint(cmap(clamp(0.3*a, 0.0, 1.0)))*(1.0 - exp(-0.7*max(a, 0.0))); }
  float t = heightAt(gl_FragCoord.xy), c = 0.2+0.8*t;
  vec3 sand = uFlatSand ? tint(cmap(c)) : shadeSurface(gl_FragCoord.xy,t,c,2.0);
  vec3 col = mix(bg, sand, t);
  if (any(isnan(col))) col = vec3(0.0);
  col *= 1.0 + uFlash*0.25;
  vec2 v = gl_FragCoord.xy/uRes - 0.5; col *= 1.0 - 0.35*dot(v,v);
  o = vec4(pow(col, vec3(0.9)), 1.0);
}`;
// particles drawn into the trail buffer: points (and, with uLine, a segment from last frame's position), one
// copy per visible tile of period uPer; additive. Colour: white, or the colormap by speed / by vorticity
const VS_PT = `#version 300 es
precision highp float; precision highp sampler2D; precision highp int;
uniform sampler2D uP0, uP1, uVel; uniform vec2 uRes, uT0; uniform float uZoom, uPer, uWs, uUs, uA, uPt, uHue; uniform int uW, uTN, uCol, uLine;
out vec3 vC;
vec3 pal(float t){ return 0.5 + 0.5*cos(6.28318*(vec3(1.0,1.0,1.0)*t + vec3(0.0,0.12,0.25) + uHue)); }
${CMAP_GLSL}
void main(){
  int id = uLine == 1 ? gl_VertexID >> 1 : gl_VertexID; ivec2 q = ivec2(id % uW, id / uW);
  vec4 b = texelFetch(uP1, q, 0); vec2 p = b.xy;
  if (uLine == 1 && (gl_VertexID & 1) == 0) { vec4 a = texelFetch(uP0, q, 0); vec2 d = a.xy - b.xy;
    d -= uPer*floor(d/uPer + 0.5);                                     // wrapped across the tile edge: unwrap it
    if (b.z >= a.z) p = b.xy + d; }                                    // respawned (age reset): a point, not a streak
  vec2 t = uT0 + vec2(float(gl_InstanceID % uTN), float(gl_InstanceID / uTN));
  vec2 fr = (p + t*uPer - 0.5)*uZoom*min(uRes.x, uRes.y) + 0.5*uRes;
  gl_Position = vec4(fr/uRes*2.0 - 1.0, 0.0, 1.0); gl_PointSize = uPt;
  vec3 c = vec3(1.0);
  if (uCol > 0) { vec4 v = texture(uVel, b.xy + 0.5/vec2(textureSize(uVel,0)));
    c = cmap(uCol == 1 ? 1.0 - exp(-length(v.xy)*uUs) : 0.5 + 0.5*tanh(v.z*uWs)); }
  vC = c*uA;
}`;
const FS_PT = `#version 300 es
precision mediump float; in vec3 vC; out vec4 o; void main(){ o = vec4(vC, 1.0); }`;
const FS_ZERO = `#version 300 es
precision mediump float; out vec4 o; void main(){ o = vec4(0.0); }`;

function prog(fs, vs = VS) {
  const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {}; const cnt = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < cnt; i++) { const info = gl.getActiveUniform(p, i); const name = info.name.replace(/\[0\]$/, ''); u[name] = gl.getUniformLocation(p, info.name); }
  return { p, u };
}
function tex(w, h, ifmt, type, filter, data) {
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, gl.RGBA, type, data || null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  return t;
}

let P, state, velTex, vao, mfg = null;
const chem = { s: null, cur: 0, n: NGS }, wave = { s: null, cur: 0, n: NW };
// particles (tracers or sand): ping-pong state textures, side² particles; kind 'trk' | 'sand'; per = torus period
const parts = { s: null, cur: 0, n: 0, kind: '', per: 1, fresh: false };
const trail = { t: null, f: null, w: 0, h: 0 };            // screen-size RGBA16F buffer the particles are drawn into
const imgS = { tex: null, has: false, name: '' };          // the image mask (R8, NGS², row 0 = bottom)
const claF = { t: null, f: null, n: 512 };                 // plate vibration field (A², ∇A²) on [0,2)²
const plate = new ClaPlate();
const claModes = new Float32Array(4 * CLA.maxModes);
const red = { t: null, f: null, buf: new Float32Array((NGS / 8) ** 2 * 4) };
// GPU resources are (re)built here; also called after the browser restores a lost WebGL context
function initGL() {
  if (!gl || !gl.getExtension('EXT_color_buffer_float')) { glOK = false; $('nogl').hidden = false; return; }
  glOK = true;
  try {
    chem.cur = 0; wave.cur = 0;
    P = { adv: prog(FS_ADV), wred: prog(FS_WRED), k: {}, trk: prog(FS_TRK), sand: prog(FS_SAND), sseed: prog(FS_SANDSEED),
      claf: prog(FS_CLAF), clad: prog(FS_CLAD), pt: prog(FS_PT, VS_PT), zero: prog(FS_ZERO) };
    parts.s = null; parts.n = 0; trail.t = null; trail.w = 0;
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
initGL();
// if the GPU resets (driver timeout, too much load), the canvas goes black: rebuild instead of staying dead
canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); glOK = false; sim.contextLost = (sim.contextLost || 0) + 1; });
canvas.addEventListener('webglcontextrestored', () => { initGL(); WAVE.e0 = 40; reseedAll(); });
// the programs that depend on the kinetics, compiled on first use and cached per model
function KP(id = prm.kin) {
  if (!P.k[id]) { const M = RD[id]; P.k[id] = { rd: prog(fsRD(M)), splat: prog(fsSplat(M)), draw: prog(fsDraw(M)), red: prog(fsRed(M)), wave: prog(fsWave(M)), wfill: prog(fsWFill(M)), iseed: prog(fsImgSeed(M)) }; }
  return P.k[id];
}
function rdUniforms(u, M, p, q, kap, ws, sg, beta, ss, imgK = 0) {
  gl.uniform1f(u.uImgK, imgK); gl.uniform1f(u.uQoff, M.imgOff); gl.uniform1f(u.uInv, prm && prm.imgInv ? 1 : 0);
  gl.uniform1f(u.uP, p); gl.uniform1f(u.uQ, q); gl.uniform1f(u.uKap, kap); gl.uniform1f(u.uWs, ws); gl.uniform1f(u.uSg, sg);
  gl.uniform1f(u.uBeta, beta); gl.uniform1f(u.uE0, WAVE.e0); gl.uniform2f(u.uSS, ss[0], ss[1]);
  gl.uniform2f(u.uLo, M.lo[0], M.lo[1]); gl.uniform2f(u.uHi, M.hi[0], M.hi[1]);
}
function bindTex(unit, t, loc) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(loc, unit); }
// run a full-screen pass reading `field` (uState) and writing its other buffer (or the screen)
function pass(pr, setup, field = chem, toScreen = false) {
  gl.useProgram(pr.p); gl.bindVertexArray(vao);
  bindTex(0, field.s[field.cur].t, pr.u.uState);
  if (pr.u.uVel) bindTex(1, velTex, pr.u.uVel);
  if (pr.u.uWave) bindTex(2, wave.s[wave.cur].t, pr.u.uWave);
  if (pr.u.uChem) bindTex(3, chem.s[chem.cur].t, pr.u.uChem);
  if (pr.u.uImg) bindTex(4, imgS.tex, pr.u.uImg);
  if (pr.u.uTrail) bindTex(5, trail.t, pr.u.uTrail);
  if (pr.u.uFld) bindTex(6, claF.t, pr.u.uFld);
  if (pr.u.uVoff) gl.uniform1f(pr.u.uVoff, 0.5 / NFL);
  setup && setup(pr.u);
  if (toScreen) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height); }
  else { gl.bindFramebuffer(gl.FRAMEBUFFER, field.s[1 - field.cur].f); gl.viewport(0, 0, field.n, field.n); }
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  if (!toScreen) field.cur = 1 - field.cur;
}
function clearWave() {
  if (!glOK) return;
  const z = new Float32Array(NW * NW * 4);
  for (const w of wave.s) { gl.bindTexture(gl.TEXTURE_2D, w.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NW, NW, 0, gl.RGBA, gl.FLOAT, z); }
}

// ---- particles ----
// (re)allocate side² particles of a kind: tracers start uniform on the tile with random ages and lifetimes;
// sand is poured by FS_SANDSEED (uniform, or from the image)
function partAlloc(side, kind) {
  for (const p of parts.s || []) { gl.deleteTexture(p.t); gl.deleteFramebuffer(p.f); }
  const d = new Float32Array(side * side * 4);
  for (let i = 0; i < side * side; i++) { d[4 * i] = randomFor('particles'); d[4 * i + 1] = randomFor('particles'); const life = 2 + 4 * randomFor('particles'); d[4 * i + 2] = life * randomFor('particles'); d[4 * i + 3] = life; }
  parts.s = [0, 1].map(() => { const t = tex(side, side, gl.RGBA32F, gl.FLOAT, gl.NEAREST, d); const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f }; });
  parts.n = side; parts.cur = 0; parts.kind = kind; parts.per = kind === 'sand' ? 2 : 1; parts.fresh = true;
  if (kind === 'sand') pourSand(false);
}
function pourSand(fromImage) {
  // with no music, a logo of sand rests for 3 s before the idle plate shakes it (it ramps in over the 4th);
  // music shakes it at once
  sim.claRest = fromImage && imgS.has ? 4 : 0;
  pass(P.sseed, (u) => { gl.uniform1f(u.uSeed, randomFor('sand') * 1e4); gl.uniform1f(u.uImgOn, fromImage && imgS.has ? 1 : 0); gl.uniform1f(u.uInv, prm.imgInv ? 1 : 0); }, parts);
  // both buffers equal: no streaks on the first frame
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, parts.s[parts.cur].f); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, parts.s[1 - parts.cur].f);
  gl.blitFramebuffer(0, 0, parts.n, parts.n, 0, 0, parts.n, parts.n, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  parts.fresh = true;
}
// the trail buffer fades by e^{−dt/τ} each frame (τ = 0: cleared), then the particles are added to it
function trailFade(dt, tau) {
  const W = canvas.width, H = canvas.height;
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
function partDraw(o) {
  const W = canvas.width, H = canvas.height, mn = Math.min(W, H), per = parts.per;
  const x0 = 0.5 - 0.5 * W / mn / o.zoom, x1 = 0.5 + 0.5 * W / mn / o.zoom, y0 = 0.5 - 0.5 * H / mn / o.zoom, y1 = 0.5 + 0.5 * H / mn / o.zoom;
  const i0 = Math.floor(x0 / per), j0 = Math.floor(y0 / per), nx = Math.floor(x1 / per) - i0 + 1, ny = Math.floor(y1 / per) - j0 + 1;
  const pr = P.pt; gl.useProgram(pr.p); gl.bindVertexArray(vao);
  bindTex(0, parts.s[1 - parts.cur].t, pr.u.uP0); bindTex(1, parts.s[parts.cur].t, pr.u.uP1); bindTex(2, velTex, pr.u.uVel);
  const u = pr.u;
  gl.uniform2f(u.uRes, W, H); gl.uniform2f(u.uT0, i0, j0); gl.uniform1f(u.uZoom, o.zoom); gl.uniform1f(u.uPer, per);
  gl.uniform1f(u.uWs, 1 / (1.5 * (fluid.wrms || 1) + 1e-3)); gl.uniform1f(u.uUs, 1 / (1.5 * (fluid.urms || 1) + 1e-3));
  gl.uniform1f(u.uA, o.a); gl.uniform1f(u.uPt, o.pt || 1); gl.uniform1f(u.uHue, o.hue || 0);
  gl.uniform1i(u.uW, parts.n); gl.uniform1i(u.uTN, nx); gl.uniform1i(u.uCol, o.col || 0);
  gl.uniform3fv(u.uCm, sim.cm.a); gl.uniform1i(u.uCmN, sim.cm.n);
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
function tracerStep(dt, T) {
  const side = prm.trN;
  if (parts.kind !== 'trk' || parts.n !== side) partAlloc(side, 'trk');
  const H = T / (2 * Math.PI), umax = fluid.umax || 3 * (fluid.urms || 0);
  const nsub = clamp(Math.ceil(Math.abs(H) * umax * NFL), 1, 8);
  const pushK = prm.trPush && prm.waves && prm.wpush ? prm.wpush * dt * prm.wspeed * NW / Math.sqrt(WAVE.e0 / 2) : 0;
  pass(P.trk, (u) => { gl.uniform1f(u.uH, H); gl.uniform1f(u.uDt, dt); gl.uniform1f(u.uSeed, randomFor('tracers') * 1e4); gl.uniform1f(u.uNG, NGS);
    gl.uniform2f(u.uPush, pushK, 3 * prm.wpush * dt); gl.uniform1i(u.uSub, nsub); }, parts);
  trailFade(dt, prm.trTau);
  const tilePx = prm.zoom * Math.min(canvas.width, canvas.height), rho = side * side / (tilePx * tilePx);
  const vPx = (fluid.urms || 0.5) * Math.abs(H) * tilePx, tauF = prm.trTau / Math.max(dt, 1e-3);
  partDraw({ zoom: prm.zoom, a: prm.trA * 1.5 / (rho * (1 + vPx * tauF)), col: prm.trCol, line: true, hue: sim.hue });
}

// ---- image (logo) input: a mask m ∈ [0,1] on the chemistry tile ----
// fit inside the tile with a 10% margin; alpha if the image has transparency, else luminance, inverted when the
// border is lighter than the middle (dark logo on white); stretched to [0,1]; Gaussian blur σ = 3 px so the
// regime boundary is a few cells wide. Returned with row 0 at the top (canvas order).
function imgMask(src) {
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
function imgUpload(mask) {
  if (!gl || !imgS.tex) return;
  const n = mask ? NGS : 1, d = new Uint8Array(n * n);
  if (mask) for (let y = 0; y < n; y++) d.set(mask.subarray((n - 1 - y) * n, (n - y) * n), y * n); else d[0] = 255;
  gl.bindTexture(gl.TEXTURE_2D, imgS.tex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, n, n, 0, gl.RED, gl.UNSIGNED_BYTE, d); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
}
// the chemistry from the image: the onset seed inside, the steady state outside
// p = firing probability per site (1 = every site), all = fire whether or not the site still has pattern
function imgSeed(p = 1, all = true) {
  if (!glOK || !imgS.has) return;
  sim.imgFrame = ((sim.imgFrame || 0) + 1) >>> 0;
  pass(KP().iseed, (u) => { gl.uniform1f(u.uInv, prm.imgInv ? 1 : 0); gl.uniform1f(u.uP, p); gl.uniform1f(u.uAll, all ? 1 : 0); gl.uniform1ui(u.uFrame, sim.imgFrame); });
}

// ---- Chladni plate: field pass ----
function claField() {
  const L = plate.list || [];
  claModes.fill(0); L.forEach((m, i) => claModes.set(m, 4 * i));
  const pr = P.claf; gl.useProgram(pr.p); gl.bindVertexArray(vao);
  gl.uniform4fv(pr.u.uM, claModes); gl.uniform1i(pr.u.uN, L.length); gl.uniform1f(pr.u.uRes, claF.n);
  gl.bindFramebuffer(gl.FRAMEBUFFER, claF.f); gl.viewport(0, 0, claF.n, claF.n); gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// pattern health: spatial mean and std of b (patterns ≈ 0.1, uniform field < ~0.015)
function measure() {
  const pr = KP().red; gl.useProgram(pr.p); gl.bindVertexArray(vao);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, chem.s[chem.cur].t); gl.uniform1i(pr.u.uState, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, red.f); gl.viewport(0, 0, NGS / 8, NGS / 8);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.readPixels(0, 0, NGS / 8, NGS / 8, gl.RGBA, gl.FLOAT, red.buf);
  let m = 0, m2 = 0, cv = 0; const n = (NGS / 8) ** 2;
  for (let i = 0; i < n; i++) { m += red.buf[4 * i]; m2 += red.buf[4 * i + 1]; cv += red.buf[4 * i + 3]; }
  m /= n; m2 /= n;
  sim.bMean = m; sim.bStd = Math.sqrt(Math.max(0, m2 - m * m)); sim.cover = cv / n;   // mean/std of H; cover = area fraction with COV (Gray–Scott: b > 0.1)
  if (!Number.isFinite(m)) { sim.recoveries = (sim.recoveries || 0) + 1; reseed(); fluid.reset(); WAVE.e0 = 40; }
}

// adaptive energy scale: e0 tracks the 97th percentile of block-max wave energy, so crests map to ~1
const wtmp = new Float32Array(64 * 64);
function measureWave(dt) {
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

function reseed() {
  if (!glOK) return;
  const [p, q] = chooseFK(false), d = RD[prm.kin].seed(NGS, p, q, () => randomFor('reseed'));
  for (const s of state) { gl.bindTexture(gl.TEXTURE_2D, s.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NGS, NGS, 0, gl.RGBA, gl.FLOAT, d); }
  clearWave();
  if (prm.img && imgS.has && prm.mode === 'gs') imgSeed();   // a reseed (R, a new song) redraws the image too
}

// ---------------------------------------------------------------------------
// Simulation state + controls
// ---------------------------------------------------------------------------
let trial = null;
const randomFor = name => trial ? trial.random(name) : Math.random();
const fluid = new SpectralFluid({ n: NFL, shells: SHELLS, rng: () => randomFor('fluid') });
const velData = new Float32Array(NFL * NFL * 4);
const spatialMaps = [
  { id: 'eddy', mode: 'gs', label: 'Vortex', max: Math.floor(NFL / 3) },
  { id: 'cluster', mode: 'mfg', label: 'Cluster', max: 28 },
];
const spatialIds = spatialMaps.flatMap(({id}) => [id + 'Scale', ...SHELLS.map((_, i) => id + 'K' + i)]);
const P0 = { stir: 3.0, flow: 2.0, rLo: 60, rHi: 600, pulse: true, flowPulse: true, stirHi: 3.0, flowHi: 3.0, waves: false, showWaves: false, beta: 600, wfill: 12, wrip: false, wpush: 120, pfix: false, ptau: 0.15, mode: 'gs', mtau: 7, meps: 0.5, mon: 0.5, mcomp: true, mtopk: 2, mcap: false, mlam2: 0.005, mpulse: true, mwaves: false, mwshow: false, mwpush: 120, mwspeed: 0.8, mzoom: 0.5, mview: 0, cmap: 0, material: 0, motion: 0, lighting: 0, relief: 1, multiScale: 0, curvature: 0, occlusion: 0, bloom: 0, btop: false, btopk: 2, gain: [1, 1, 1, 1, 1, 1], alphaMax: 1.5, wspeed: 0.8, kap: 0.0025, zoom: 0.5, view: 0, audioFK: true, splats: true, guard: false, persist: false, turing: false, kin: 'gs', swirl: 1, drive: 0,
  trk: false, trN: 256, trTau: 0.4, trA: 0.35, trCol: 0, trPush: true, img: false, imgK: 1, imgR: 2, imgH: 0.8, imgInv: false,
  cN: 1, cfs: 1, cgam: 12, ckap: 1, cchi: 1, cknock: 4, cstir: 0, cjump: true, cvib: false, cgr: 512, csb: 0.35, ctrail: 0.08, czoom: 1 };
// per-kinetics manual (p, q) and ω swing; Gray–Scott: (F, k) = (0.0367, 0.0649), κ = 0.0025
const freshMan = () => Object.fromEntries(RD_IDS.map((id) => [id, RD[id].man.slice()]));
const freshKap = () => Object.fromEntries(RD_IDS.map((id) => [id, RD[id].swing[3]]));
const IDLE_AMPS = [0.3, 0.25, 0.15, 0.08, 0.05, 0.05];   // shell forcing with no audio, so the page isn't still
const WAVE = { amp: 12000, radius: 3, m2: 16, e0: 40, lam: 0.15 };   // source amplitude, radius (cells), mass², fixed energy scale (a full-strength crest ≈ e0)
// pattern guard: watches the spatial contrast of b and steps in when the field goes uniform
const guard = { stir: 1, dI: 0, target: 0.2, state: 'ok', acc: 0 };
for (const {id} of spatialMaps) {
  P0[id + 'Scale'] = 1;
  SHELLS.forEach((k, i) => { P0[id + 'K' + i] = k; });
}
const prm = { ...P0, gain: P0.gain.slice(), man: freshMan(), kapM: freshKap() };
// sim.F, sim.k: the live (p, q) of the current kinetics (Gray–Scott: F, k)
const sim = { cm: cmapData(0), bGate: [1, 1, 1, 1, 1, 1], F: prm.man.gs[0], k: prm.man.gs[1], trail: [], kickEnv: 0, quiet: 0, splats: [], bMean: 0, bStd: 0.1, cover: 0.2, frame: 0, lastScramble: -1, tokens: 4, rdAcc: 0, t: 0, pulse: 0, srcPhase: 0, src: [0.5, 0.5], alpha: 0, gam: 3, sg: 0.2, mD: [0, 0, 0, 0, 0, 0], padKick: 0, kclock: 0, kLast: -9, kIoi: [], ioi: 0, ptau: 0.27, swirl: [0, 0], jogV: [0, 0], jogPk: [150, 150] };

function addSplats(count, rmin, rmax, sign = 1) {
  for (let i = 0; i < count && sim.splats.length < 8; i++) {
    const [x, y] = imgPick();
    sim.splats.push([x, y, rmin + randomFor('splats') * (rmax - rmin), sign]);
  }
}
// a random point of the grid (uv); with an image on, one inside it, so seeds land where pattern can live
// (Gray–Scott's blank state is stable: a letter the flow has emptied only fills again from a seed)
function imgPick() {
  const on = prm.img && imgS.has && imgS.mask && prm.imgK > 0;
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
const COVER = { ceil: 0.55, gain: 0.004, hi: 0.003 };
function guardStep(dt) {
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

// ---- kick pulse envelope: jumps to 1 on a kick, then decays with time constant sim.ptau ----
// natural length clamp(1.5 τ10, 0.08, 0.6) s follows how fast the kick dies; "auto" also caps it at a third of
// the kick spacing Δ (median of the last 8 intervals in 0.12–1.5 s), so it falls to e^{-3} ≈ 5% before the
// next kick and fast kicks stay separate pulses. "Fixed pulse length" (prm.pfix) uses prm.ptau instead.
function kickPulse(kick, dt) {
  sim.kclock += dt;
  if (kick) {
    const d = sim.kclock - sim.kLast; sim.kLast = sim.kclock;
    if (d >= 0.12 && d <= 1.5) { sim.kIoi.push(d); if (sim.kIoi.length > 8) sim.kIoi.shift(); }
  }
  if (sim.kclock - sim.kLast > 2) sim.kIoi.length = 0;   // the beat stopped
  const so = [...sim.kIoi].sort((a, b) => a - b), n = so.length;
  sim.ioi = n >= 2 ? (n % 2 ? so[n >> 1] : 0.5 * (so[n / 2 - 1] + so[n / 2])) : 0;
  const tNat = clamp(1.5 * feat.kickTau, 0.08, 0.6);
  sim.ptau = prm.pfix ? prm.ptau : sim.ioi ? Math.min(tNat, sim.ioi / 3) : tNat;
  if (kick) sim.pulse = 1;
  sim.pulse = ema(sim.pulse, 0, dt, sim.ptau);
}

// ---- shockwave (both modes): new random source on each kick, emitting while the kick's bass rings.
// on: waves enabled in this mode; alphaMax: refraction (0 in aggregation mode, where nothing refracts them);
// wspeed: screens per second; K: the current kinetics' programs (the wave shader lives with them)
function waveStep(dt, live, on, alphaMax, wspeed, K) {
  const ring = trial?.ring || 0;
  if (trial?.impact) { sim.src = [0.5, 0.5]; sim.srcPhase = 0; }
  else if (live && feat.kick && on && !trial?.merge && (!trial || prm.waves)) { sim.src = [randomFor('waves'), randomFor('waves')]; sim.srcPhase = 0; }
  sim.alpha = ema(sim.alpha, alphaMax * feat.kickD, dt, 0.3);
  sim.gam = clamp(0.25 / feat.kickTau, 0.5, 4);           // short clicks fade fast, long boomy kicks travel far
  // ...but a ring is down to ~20% amplitude (e^{-γΔ/2} = 1/5) when the next kick fires; with a fixed pulse
  // length the spacing it implies is Δ = 3·τ
  const spacing = prm.pfix ? 3 * prm.ptau : sim.ioi;
  if (spacing > 0) sim.gam = Math.min(30, Math.max(sim.gam, 2 * Math.log(5) / spacing));
  if (on || sim.waveOn) {
    sim.waveOn = on;
    const amp = ring ? WAVE.amp * ring : on && live && (!trial || prm.waves) && !trial?.merge ? WAVE.amp * feat.kickE * sim.pulse : 0;   // emission window = the kick pulse
    const c0 = wspeed * NW;                        // cells/s (wspeed = screens per second)
    const cmax = c0 * Math.min(1.6, 1 + sim.alpha * WAVE.lam);           // eddies can speed waves up by this much
    const nw = Math.min(64, Math.max(1, Math.ceil(dt * cmax / 0.5)));
    const dtw = Math.min(dt / nw, 0.5 / cmax);                            // never exceed c·dt = 0.5 cells (limit ≈ 0.707)
    const fs = feat.kickPitch / 8;                     // ripple frequency: the kick's pitch scaled down 8×
    for (let i = 0; i < nw; i++) { sim.srcPhase = (sim.srcPhase + 2 * Math.PI * fs * dtw) % (2 * Math.PI); pass(K.wave, (u) => {
      gl.uniform1f(u.uDt, dtw); gl.uniform1f(u.uC0, c0); gl.uniform1f(u.uGam, sim.gam); gl.uniform1f(u.uM2, WAVE.m2);
      gl.uniform1f(u.uAlpha, sim.alpha); gl.uniform4f(u.uSrc, sim.src[0], sim.src[1], amp * Math.sin(sim.srcPhase), WAVE.radius);
      gl.uniform1f(u.uLam, WAVE.lam); gl.uniform1f(u.uWs, 1 / (1.5 * (fluid.wrms || 1) + 1e-3));
    }, wave); }
    if (!on) clearWave();
  }
}

// ---- MFG mode: band envelopes → well depths D_b; kick pulse → speed ----
const MFG_IDLE = [0, 0, 0.85, 0, 0, 0];   // no audio: low-mid clusters, so the page isn't blank
function mfgStep(dt, live, kick) {
  kickPulse(kick, dt);
  sim.t += dt;
  if (!glOK || !mfg) return;
  Object.assign(MFG.opt, { stretch: 1, angle: 0, lam2: prm.mcap ? prm.mlam2 : 0, topK: prm.mcomp ? prm.mtopk : 6 });
  // Rank before saturation so boosted bands retain their relative order.
  const levels = prm.gain.map((g, i) => g * (live ? feat.env : MFG_IDLE)[i]);
  mfgDepths(levels, prm.meps, sim.mD, prm.mon, MFG.opt.topK);
  const tau = drv('mtau') * (prm.mpulse ? lerp(1, 1.5, sim.pulse) : 1);
  // kick shockwaves: the same wave field as the stirred mode (no flow carries it, nothing refracts it); the
  // ring pushes the crowd along ∇φ inside the conservative drift step (mass exact, see src/mfg.js).
  // mwpush P is in screen/512 per real second at a full crest, as in the stirred mode: u = P·(2π/512)/τ in
  // sim units, and a full crest has |∇φ| ≈ √(e0/2)/c0 per wave cell
  waveStep(dt, live, prm.mwaves, 0, prm.mwspeed, KP());
  const uFull = prm.mwaves && prm.mwpush && tau > 0 ? prm.mwpush * (2 * Math.PI / 512) / tau : 0;
  mfg.setPush(uFull ? wave.s[wave.cur].t : null, uFull / (Math.sqrt(WAVE.e0 / 2) / (prm.mwspeed * NW) * NW / mfg.N), 3 * uFull, uFull);
  mfg.advance(tau * dt, sim.mD, dt);
  const hue = 0.52 + 0.35 * feat.brightSlow + 0.08 * feat.loudSlow;
  mfg.draw(canvas, { zoom: prm.mzoom, hue, flash: surfaceFlash(), view: prm.mview, cm: sim.cm,
    wave: prm.mwaves && prm.mwshow ? wave.s[wave.cur].t : null, e0: WAVE.e0 });
}
// Drive (0..1, default 0; the MIDI pitch fader in src/midiui.js): pushes stir gain, flow speed and the
// reaction rates (aggregation: its speed) from their slider values toward the slider maxima together,
// x → x + drive·(max − x). Max-everything is the corner the stress checks cover.
const DRIVE_MAX = { stir: 3, stirHi: 3, flow: 3, flowHi: 3, rLo: 1800, rHi: 2400, mtau: 12 };
const drv = (k) => lerp(prm[k], DRIVE_MAX[k], prm.drive);

// MIDI jog wheels (src/midiui.js adds ticks to sim.swirl[0] = left jog, [1] = right jog). The platter drags
// the fluid under it: while it spins, the vorticity at a point 1/3 (left) or 2/3 (right) of the way across
// the screen relaxes (τ = 0.15 s) toward −wmax · swirl gain · r/r_pk through Gaussian vortices of width σ.
// r = platter speed (ticks/s, clockwise > 0); r_pk = the fastest recent spin of that jog (forgets over 30 s,
// at least 150 ticks/s), so a brisk spin is a full swirl whatever the jog's resolution (a 7-bit encoder
// sends ~10× fewer ticks per turn than a 14-bit platter). Once the platter stops the eddy coasts and
// decays with the flow's drag, so spinning can't pile up vorticity without bound.
const SWIRL = { wmax: 12, sigma: 0.6, tau: 0.15, pk0: 150, forget: 30 };
function jogSwirl(dt) {
  const W = canvas.width, H = canvas.height, n = fluid.n, h = 2 * Math.PI / n;
  for (let j = 0; j < 2; j++) {
    const r = sim.jogV[j] = ema(sim.jogV[j], sim.swirl[j] / Math.max(dt, 1e-3), dt, 0.08); sim.swirl[j] = 0;
    sim.jogPk[j] = Math.max(Math.abs(r), SWIRL.pk0, sim.jogPk[j] * Math.exp(-dt / SWIRL.forget));
    if (Math.abs(r) < 0.02 * sim.jogPk[j]) continue;
    const ux = ((j + 1) / 3 * W - 0.5 * W) / Math.min(W, H) / prm.zoom + 0.5;   // same map as the draw shader
    const x0 = 2 * Math.PI * (ux - Math.floor(ux)), y0 = Math.PI;
    const here = fluid.w[(Math.round(y0 / h) % n) * n + (Math.round(x0 / h) % n)] || 0;
    const target = -SWIRL.wmax * prm.swirl * clamp(r / sim.jogPk[j], -1, 1);
    fluid.addVortex(x0, y0, (target - here) * (1 - Math.exp(-dt / SWIRL.tau)), SWIRL.sigma);
  }
}
function reseedAll() { reseed(); fluid.reset(); if (mfg && glOK) mfg.reseed(1e-3, () => randomFor('mfg')); if (glOK && parts.kind === 'sand') pourSand(false); }
const MODE_SUB = {
  mfg: 'A density that clusters at the scales of the loudest bands: each band adds an attractive well of its own size.',
  cla: 'A square plate driven by the music: each frequency rings its own mode shape, and sand gathers on the lines that stay still.',
};
// Acid glass already has luminous edges. Skip the whole-frame onset boost.
function surfaceFlash() { return prm.material === 8 ? 0 : feat.flash; }

function bindSurface(u, hue) {
  const phase = prm.motion === 2 ? hue - 0.52 : prm.motion === 3 ? sim.t / 24 : 0;
  const angle = prm.lighting === 1 ? sim.t * 0.32 : prm.lighting === 2 ? sim.t * 0.32 + feat.brightSlow * 1.6 : 0;
  gl.uniform1f(u.uHue, prm.motion ? 0.52 : hue);
  gl.uniform2f(u.uTint, Math.cos(2*Math.PI*phase), Math.sin(2*Math.PI*phase));
  gl.uniform1i(u.uMaterial, prm.material);
  gl.uniform1f(u.uAngle, angle);
  gl.uniform3f(u.uDetail, prm.multiScale, prm.curvature, prm.occlusion);
  gl.uniform1f(u.uRelief, prm.relief * (prm.lighting === 2 ? 1 + 0.65*sim.pulse : 1));
}

function refreshBandLabels() {
  const m = prm.mode, shells = m === 'mfg' ? MFG.shells : fluid.shells;
  for (const group of [$('meters'), $('gains')]) {
    group.querySelectorAll('small').forEach((el, i) => {
      const range = BAND_EDGES[i] + '\u2013' + BAND_EDGES[i + 1] + ' Hz';
      el.textContent = m !== 'cla' ? 'k=' + shells[i] : group === $('meters') ? '' : range;
      el.parentElement.title = range;
    });
  }
}

// A scale of 2 doubles the target wavelength. Integer shells keep the forcing on the FFT grid.
function retuneBands({id, mode, max}) {
  const shells = SHELLS.map((_, i) => clamp(Math.round(prm[id + 'K' + i] / prm[id + 'Scale']), 1, max));
  if (mode === 'gs') fluid.setShells(shells);
  else MFG.shells = shells;
  if (prm.mode === mode) refreshBandLabels();
}

function setMode(m) {
  if (!['gs', 'mfg', 'cla'].includes(m)) m = 'gs';
  prm.mode = m; document.body.classList.toggle('mfg', m === 'mfg'); document.body.classList.toggle('cla', m === 'cla');
  $('mode-sel').value = m;
  const palette = $(({mfg:'mcmap-sel', cla:'ccmap-sel'})[m] || 'cmap-sel').parentElement;
  palette.before($('lookControls'));
  palette.after($('surfaceControls'));
  $('sub').textContent = MODE_SUB[m] || RD[prm.kin].sub;
  const host = ({ mfg: $('mMeters'), cla: $('cMeters') }[m] || $('gsMeters'));
  host.appendChild($('bandControls'));
  $(m === 'cla' ? 'cN' : 'ptau').closest('.row').after($('flowGate'));
  $('gainLabel').textContent = m === 'cla' ? 'Resonance gain by pitch · shared across modes'
    : m === 'mfg' ? 'Gain before clustering · shared across modes' : 'Forcing gain per band · shared across modes';
  refreshBandLabels();
  if (m === 'mfg' && !mfg) $('sub').textContent = 'Aggregation–diffusion could not start on this GPU (details in the browser console).';
}

// (p, q) of the current kinetics: from the music (Gray–Scott adds the fill limiter's nudge to k) or the sliders
function chooseFK(live) {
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
function bandDrive(dt, live) {
  const raw = new Array(6);
  for (let b = 0; b < 6; b++) raw[b] = prm.gain[b] * (live ? Math.pow(feat.env[b], 1.5) : IDLE_AMPS[b]);
  const order = [0, 1, 2, 3, 4, 5].sort((i, j) => raw[j] * (sim.bGate[j] > 0.5 ? 1.15 : 1) - raw[i] * (sim.bGate[i] > 0.5 ? 1.15 : 1));
  for (let r = 0; r < 6; r++) { const b = order[r]; sim.bGate[b] = ema(sim.bGate[b], !prm.btop || r < prm.btopk ? 1 : 0, dt, 0.1); }
  return raw;
}
function flowStep(dt, live, kick, raw = bandDrive(dt, live)) {
  if (kick) {
    if (sim.t - sim.lastScramble > 0.35) { fluid.kickBand(0); fluid.kickBand(1); sim.lastScramble = sim.t; }
    sim.kickEnv = Math.max(sim.kickEnv, 0.5 * Math.min(1.5, kick));   // max, not sum: fast kicks don't pile up
  }
  sim.kickEnv = ema(sim.kickEnv, 0, dt, 0.18);
  const amps = new Array(6);
  for (let b = 0; b < 6; b++) amps[b] = sim.bGate[b] * raw[b];
  amps[0] += prm.gain[0] * sim.kickEnv; amps[1] += 0.6 * prm.gain[1] * sim.kickEnv;
  if (trial?.tension) {
    MusicLab.redistribute(amps,trial.tension);
    trial.forcing.push([trial.time,...amps]);
  }
  // flow pulse: stir gain and flow speed go from their idle values toward their kick values on each kick
  const stirNow = prm.flowPulse ? lerp(drv('stir'), drv('stirHi'), sim.pulse) : drv('stir');
  const flowNow = prm.flowPulse ? lerp(drv('flow'), drv('flowHi'), sim.pulse) : drv('flow');
  sim.stirNow = stirNow; sim.flowNow = flowNow;
  const T = dt * flowNow;
  jogSwirl(dt);
  if (T > 0) fluid.advance(T, amps, stirNow * guard.stir);
  fluid.synthesize();
  for (let i = 0; i < NFL * NFL; i++) { velData[4 * i] = fluid.u[i]; velData[4 * i + 1] = fluid.v[i]; velData[4 * i + 2] = fluid.w[i]; }
  if (glOK) { gl.bindTexture(gl.TEXTURE_2D, velTex); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, NFL, NFL, gl.RGBA, gl.FLOAT, velData); }
  return T;
}

// ---- Chladni plate mode: the spectrum picks the ringing shells, kicks knock the plate (and may move the drive
// point), the sand bounces down to the nodal lines. Sand time is real time.
const claP = new Float64Array(1024);
function claStep(dt, live, kick) {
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
    return prm.gain[b] * (sim.bGate[b] < .001 ? 0 : sim.bGate[b]);
  };
  plate.update(spec, feat.hz || 21.5, dt, prm.cN, prm.cgam, prm.cfs, resonanceGain);
  const T = prm.cstir > 0 ? flowStep(dt, live, kick, raw) : 0;
  if (!glOK) return;
  claField();
  if (parts.kind !== 'sand' || parts.n !== prm.cgr) partAlloc(prm.cgr, 'sand');
  // music level sets how hard the plate rings (how fast the sand moves); a kick knocks it: κ × (1 + knock·pulse)
  const lvl = live ? 0.4 + 0.6 * feat.loudMed : 0.6;
  if (live) sim.claRest = 0; else if (sim.claRest > 0) sim.claRest = Math.max(0, sim.claRest - dt);
  const rest = clamp(1 - (sim.claRest || 0), 0, 1);
  const k0 = CLA.k0 * CLA.sRef / plate.sBar() * prm.ckap * lvl * rest;
  const kap = k0 * (1 + prm.cknock * sim.pulse), chi = k0 * prm.cchi;
  const nsub = clamp(Math.ceil(2 * kap * (plate.A2max + CLA.eps) * dt / 0.004 ** 2), 1, 32);
  sim.claSub = nsub; sim.claLvl = lvl;
  pass(P.sand, (u) => { gl.uniform1f(u.uDt, dt); gl.uniform1f(u.uKap, kap); gl.uniform1f(u.uChi, chi); gl.uniform1f(u.uEps, CLA.eps);
    gl.uniform1f(u.uSeed, randomFor('sand') * 1e4); gl.uniform1f(u.uStir, prm.cstir * T / Math.PI); gl.uniform1i(u.uSub, nsub); }, parts);
  sim.hue = 0.52 + 0.35 * feat.brightSlow + 0.08 * feat.loudSlow;
  trailFade(dt, prm.ctrail);
  partDraw({ zoom: prm.czoom, a: prm.csb, line: false, pt: 1 });
  gl.useProgram(P.clad.p); gl.bindVertexArray(vao);
  const u = P.clad.u; bindTex(5, trail.t, u.uTrail); bindTex(6, claF.t, u.uFld);
  gl.uniform2f(u.uRes, canvas.width, canvas.height); gl.uniform1f(u.uZoom, prm.czoom); bindSurface(u, sim.hue);
  gl.uniform1i(u.uFlatSand, !prm.material && !prm.lighting && prm.relief === 1 && !prm.multiScale && !prm.curvature && !prm.occlusion);
  gl.uniform1f(u.uFlash, surfaceFlash()); gl.uniform1f(u.uVib, prm.cvib ? 1 : 0); gl.uniform3fv(u.uCm, sim.cm.a); gl.uniform1i(u.uCmN, sim.cm.n);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height); gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// Start analysis only on request. Ignore stale results after changing files.
let analyzedSong=null, bassReturns=[];
function fileCrossing() {
  if (analyzedSong && analyzedSong!==audio.buffer) { analyzedSong=null; bassReturns=[]; }
  if (!prm.turing || prm.kin!=='bru' || !prm.audioFK || !audio.buffer || offline.on) return null;
  const song=audio.buffer;
  if (song!==analyzedSong) {
    analyzedSong=song; bassReturns=[];
    $('turingNote').textContent='Finding bass returns…';
    MusicLab.analyzeBuffer(song).then(data=>{
      if (analyzedSong!==song) return;
      bassReturns=data.events.filter(e=>e.kind==='impact');
      $('turingNote').textContent=bassReturns.length ? 'Bass returns: '+bassReturns.map(e=>fmtT(e.t)).join(' · ') : 'No strong bass returns found.';
    }).catch(err=>{
      console.warn(err);
      if (analyzedSong===song) $('turingNote').textContent='Analysis unavailable. Using normal mapping.';
    });
  }
  return audio.playing ? MusicLab.crossing(bassReturns,audio.time,BRU.Bc) : null;
}

function step(dt) {
  if (sim.hold) return;   // __viz.rdCompare owns the chemistry texture
  const live = audio.playing || offline.on || !!trial?.rendering;
  feat.update(dt, live);
  if (trial) trial.tick(trial.time);
  // a kick from the music, or one triggered by hand (MIDI pad, src/midiui.js; strength sim.padKick)
  const kick = live && feat.kick ? feat.kick : sim.padKick; sim.padKick = 0;
  if (prm.mode === 'mfg') return mfgStep(dt, live, kick);
  if (prm.mode === 'cla') return claStep(dt, live, kick);

  // ---- choose (p, q) = (F, k) for Gray–Scott ----
  const M = RD[prm.kin], K = KP();
  let [F, k] = chooseFK(live);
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
  if (!glOK) return;

  // ---- chemistry: advect once per frame, then react–diffuse ----
  const disp = T * NGS / (2 * Math.PI);    // grid cells per unit fluid velocity this frame
  // wave push uses last frame's wave (the waves step after this); Lm in the shader caps it at 3 full crests
  const wavesOn = prm.waves || !!trial?.propagate;
  const pushK = wavesOn && prm.wpush ? prm.wpush * dt * prm.wspeed * NW / Math.sqrt(WAVE.e0 / 2) : 0;
  const hold = prm.img && imgS.has ? prm.imgH : 0;
  if (disp > 0 || pushK) pass(P.adv, (u) => { gl.uniform1f(u.uDisp, disp); gl.uniform2f(u.uPush, pushK, 3 * prm.wpush * dt); gl.uniform1f(u.uHold, hold); gl.uniform1f(u.uInv, prm.imgInv ? 1 : 0); });
  if (sim.splats.length) {
    const flat = new Float32Array(32); sim.splats.forEach((s, i) => flat.set(s, 4 * i));
    const ss = M.ss(F, k);
    pass(K.splat, (u) => { gl.uniform4fv(u.uS, flat); gl.uniform1i(u.uCount, sim.splats.length); gl.uniform2f(u.uSS, ss[0], ss[1]); });
    sim.splats = [];
  }
  // the image re-ignites its empty sites at prm.imgR per second
  if (prm.img && imgS.has && prm.imgR > 0) imgSeed(1 - Math.exp(-prm.imgR * dt), false);
  waveStep(dt, live, wavesOn, prm.alphaMax, prm.wspeed, K);
  if (disp > 0 && wavesOn) pass(P.adv, (u) => { gl.uniform1f(u.uDisp, T * NW / (2 * Math.PI)); gl.uniform2f(u.uPush, 0, 0); gl.uniform1f(u.uHold, 0); }, wave);   // carried by the flow

  // ---- reaction clock: idle rate, pulsed toward the kick rate on each kick (decay follows the kick) ----
  // full-size steps unless shockwaves need per-pixel speed-ups (then run at the kick rate and scale steps down)
  const normalRate = prm.pulse ? lerp(drv('rLo'), drv('rHi'), sim.pulse) : drv('rLo');
  const rNow = crossing ? lerp(normalRate,crossing.rate,crossing.weight) : normalRate;
  const wBeta = wavesOn ? prm.beta : 0;
  const rRun = rNow + Math.max(0, wBeta);
  sim.sg = rRun > 0 ? rNow / rRun : 1;   // kick reaction may be below idle, even 0 (kicks freeze the reaction)
  // wave → reaction (prm.beta, steps/s at a full-strength crest) enters the shader as a fraction of rRun:
  // local rate = max(0, rNow + beta·amplitude). beta > 0 speeds it up, never clipped (rRun includes the boost);
  // beta < 0 slows it, and a crest with beta ≤ −rNow freezes the reaction there.
  const wFrac = rRun > 0 ? wBeta / rRun : 0;
  sim.rdAcc += rRun * M.spd * dt;            // M.spd: steps per "reaction step" of the sliders (Gray–Scott 1)
  const nrd = Math.min(64, Math.floor(sim.rdAcc)); sim.rdAcc -= nrd; if (sim.rdAcc > 4) sim.rdAcc = 0;
  const ws = 1 / (1.5 * (fluid.wrms || 1) + 1e-3), ssv = M.ss(F, k);
  const imgK = prm.img && imgS.has ? prm.imgK : 0;
  for (let i = 0; i < nrd; i++) pass(K.rd, (u) => { rdUniforms(u, M, F, k, prm.kapM[prm.kin]*(1-(crossing?.weight || 0)), ws, sim.sg, wFrac, ssv, imgK); });
  // wave → fill (prm.wfill, 1/s at a full-strength crest; < 0 erases, > 0 fills)
  // ripple mode: φ_ref = crest amplitude of a full-strength (e = e0) wave at the source frequency Ω = 2π f_K/8,
  // since a travelling wave has e ≈ 2Ω²φ² at its crests
  const phiRef = Math.sqrt(WAVE.e0 / 2) / (2 * Math.PI * Math.max(20, feat.kickPitch) / 8);
  if (wavesOn && prm.wfill) pass(K.wfill, (u) => { gl.uniform1f(u.uMu, prm.wfill); gl.uniform1f(u.uDt, dt); gl.uniform1f(u.uE0, WAVE.e0);
    gl.uniform1f(u.uRip, prm.wrip ? 1 / phiRef : 0);
    gl.uniform2f(u.uSS, ssv[0], ssv[1]); gl.uniform2f(u.uLo, M.lo[0], M.lo[1]); gl.uniform2f(u.uHi, M.hi[0], M.hi[1]); });

  if (++sim.frame % 8 === 0) {
    const previous=sim.cover;
    measure();
    const elapsed=sim.t-sim.coverTime;
    sim.coverSlope=elapsed>0 && elapsed<1 ? (sim.cover-previous)/elapsed : 0;
    sim.coverTime=sim.t;
    if (trial) trial.health.push({time:trial.time,cover:sim.cover,std:sim.bStd,F,k,support:sim.support,rate:rNow});
  }

  const hue = sim.hue = 0.52 + 0.35 * feat.brightSlow + 0.08 * feat.loudSlow;
  const trk = prm.trk || prm.view === 3;
  if (trk) tracerStep(dt, T);
  pass(K.draw, (u) => {
    gl.uniform2f(u.uRes, canvas.width, canvas.height); gl.uniform1f(u.uZoom, prm.zoom); gl.uniform1f(u.uTrOn, trk ? 1 : 0);
    gl.uniform1f(u.uFocus, trial?.focus || 0);
    bindSurface(u, hue);
    gl.uniform1f(u.uFlash, prm.view < 2 ? surfaceFlash() : feat.flash); gl.uniform1i(u.uView, prm.view);
    gl.uniform1f(u.uWaveVis, prm.waves && prm.showWaves ? 1 : 0); gl.uniform1f(u.uE0, WAVE.e0);
    gl.uniform3fv(u.uCm, sim.cm.a); gl.uniform1i(u.uCmN, sim.cm.n);
  }, chem, true);
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------
const ui = {
  meters: [],
  init() {
    const m = $('meters');
    const nb = (n) => n.replace('-', '‑');   // non-breaking hyphen: labels stay on one line
    m.innerHTML = BAND_NAMES.map((n, i) => `<div class="m"><div class="tr"><i id="mb${i}"></i></div><span>${nb(n)}<br><small>k=${SHELLS[i]}</small></span></div>`).join('');
    this.meters = BAND_NAMES.map((_, i) => $('mb' + i));
    $('gains').innerHTML = BAND_NAMES.map((n, i) => `<div class="row"><label for="g${i}">${nb(n)} <small>k=${SHELLS[i]}</small></label><input type="range" id="g${i}" min="0" max="3" step="0.05" value="${P0.gain[i]}"><output id="g${i}v"></output></div>`).join('');
    // collapsible sections; which ones are open is remembered across visits
    let secOpen = {}; try { secOpen = JSON.parse(localStorage.getItem('stp.panel.v2')) || {}; } catch (e) {}
    document.querySelectorAll('.sec').forEach((s) => {
      const btn = s.querySelector(':scope > .sec-h .sec-t'), id = s.dataset.sec;   // its own header, not a nested one's
      const set = (open) => { s.classList.toggle('closed', !open); btn.setAttribute('aria-expanded', String(open)); };
      if (id in secOpen) set(!!secOpen[id]);
      btn.addEventListener('click', () => { const open = s.classList.contains('closed'); set(open); secOpen[id] = open;
        try { localStorage.setItem('stp.panel.v2', JSON.stringify(secOpen)); } catch (e) {} });
    });
    // zoom sliders are log₂ of the zoom (−4…2: 1/16× to 4×)
    const zfmt = (v) => (v < 0.1 ? v.toFixed(3) : v.toFixed(2)) + '×';
    const bind = (id, key, fmt, parse = parseFloat) => {
      const el = $(id), out = $(id + 'v');
      const set = () => { prm[key] = parse(el.value); if (out) out.textContent = fmt(prm[key]); };
      el.addEventListener('input', set); set();
    };
    for (const map of spatialMaps) {
      const {id, label, max} = map;
      const panel = $(id + 'Map');
      panel.innerHTML = `<p class="sub2">${label} wavenumber per band</p>
        <p class="sub">Lower k makes larger features. Meters show k after scaling (1–${max}).</p>` +
        BAND_NAMES.map((name, i) => {
          const key = id + 'K' + i;
          return `<div class="row"><label for="${key}">${nb(name)}</label><input type="range" id="${key}" aria-label="${label} wavenumber for ${name}" min="1" max="${max}" step="1" value="${SHELLS[i]}"><output id="${key}v"></output></div>`;
        }).join('') + `<div class="chips"><button>Reset ${label.toLowerCase()} scale and bands</button></div>`;
      const keys = [id + 'Scale', ...SHELLS.map((_, i) => id + 'K' + i)];
      keys.forEach((key, i) => {
        bind(key, key, i ? v => 'k=' + v : v => v.toFixed(2) + '×');
        $(key).addEventListener('input', () => retuneBands(map));
      });
      panel.querySelector('button').onclick = () => {
        for (const key of keys) {
          $(key).value = P0[key];
          $(key).dispatchEvent(new Event('input', {bubbles: true}));
        }
      };
    }
    bind('stir', 'stir', (v) => v.toFixed(2)); bind('flow', 'flow', (v) => v.toFixed(2));
    bind('stirHi', 'stirHi', (v) => v.toFixed(2)); bind('flowHi', 'flowHi', (v) => v.toFixed(2));
    $('flowPulse').addEventListener('change', (e) => (prm.flowPulse = e.target.checked));
    bind('rLo', 'rLo', (v) => v + '/s', (s) => parseInt(s, 10)); bind('rHi', 'rHi', (v) => v + '/s', (s) => parseInt(s, 10));
    bind('beta', 'beta', (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v) + '/s', (s) => parseInt(s, 10));
    // wave → reaction = ±idle rate, keeping the slider's sign (+ when it is 0): +idle doubles the idle rate at a
    // crest, −idle freezes the idle reaction there
    $('betaIdle').addEventListener('click', () => { const b = $('beta'); b.value = (prm.beta < 0 ? -1 : 1) * prm.rLo; b.dispatchEvent(new Event('input')); });
    bind('wfill', 'wfill', (v) => (v ? (v < 0 ? '−' : '+') + Math.abs(v) + '/s' : 'off'));   // − erases, + fills
    bind('wpush', 'wpush', (v) => (v ? v + '/s' : 'off'), (s) => parseInt(s, 10));
    bind('ptau', 'ptau', (v) => v.toFixed(2) + 's'); bind('alphaMax', 'alphaMax', (v) => v.toFixed(2)); bind('wspeed', 'wspeed', (v) => v.toFixed(2));
    for (const id of ['pulse', 'waves', 'showWaves', 'pfix', 'wrip']) $(id).addEventListener('change', (e) => (prm[id] = e.target.checked)); bind('zoom', 'zoom', zfmt, (s) => 2 ** parseFloat(s));
    for (let i = 0; i < 6; i++) { const el = $('g' + i), out = $('g' + i + 'v');
      const set = () => { prm.gain[i] = parseFloat(el.value); out.textContent = prm.gain[i].toFixed(2) + '×'; };
      el.addEventListener('input', set); set(); }
    $('gainReset').addEventListener('click', () => { for (let i = 0; i < 6; i++) { $('g' + i).value = P0.gain[i]; $('g' + i).dispatchEvent(new Event('input')); } });
    bind('btopk', 'btopk', (v) => String(v), (s) => parseInt(s, 10));
    $('btop').addEventListener('change', (e) => (prm.btop = e.target.checked));
    // manual (p, q) and the ω swing are kept per kinetics (prm.man, prm.kapM); setKin re-ranges the sliders
    const fmtP = (v) => v.toFixed(RD[prm.kin].fmt);
    for (const [id, j] of [['fF', 0], ['fk', 1]]) $(id).addEventListener('input', () => { if (prm.audioFK && audio.playing) return;
      prm.man[prm.kin][j] = parseFloat($(id).value); $(id + 'v').textContent = fmtP(prm.man[prm.kin][j]); });
    $('kap').addEventListener('input', () => { prm.kapM[prm.kin] = parseFloat($('kap').value); $('kapv').textContent = prm.kapM[prm.kin].toFixed(RD[prm.kin].fmt + 1); });
    $('kin-sel').innerHTML = RD_IDS.map((id) => `<option value="${id}">${RD[id].name}</option>`).join('');
    bind('mtau', 'mtau', (v) => v.toFixed(1) + '/s'); bind('meps', 'meps', (v) => v.toFixed(2)); bind('mon', 'mon', (v) => v.toFixed(2));
    bind('mtopk', 'mtopk', (v) => String(v), (s) => parseInt(s, 10)); bind('mlam2', 'mlam2', (v) => v.toFixed(3));
    for (const id of ['mcomp', 'mcap']) { $(id).addEventListener('change', (e) => (prm[id] = e.target.checked)); prm[id] = $(id).checked; } bind('mzoom', 'mzoom', zfmt, (s) => 2 ** parseFloat(s));
    $('mpulse').addEventListener('change', (e) => (prm.mpulse = e.target.checked)); prm.mpulse = $('mpulse').checked;
    for (const id of ['mwaves', 'mwshow']) { $(id).addEventListener('change', (e) => (prm[id] = e.target.checked)); prm[id] = $(id).checked; }
    bind('mwpush', 'mwpush', (v) => (v ? v + '/s' : 'off'), (s) => parseInt(s, 10)); bind('mwspeed', 'mwspeed', (v) => v.toFixed(2));
    $('mview').addEventListener('change', (e) => (prm.mview = +e.target.value)); prm.mview = +$('mview').value;
    // flow tracers (View section of the stirred mode)
    bind('trTau', 'trTau', (v) => (v ? v.toFixed(2) + 's' : 'off')); bind('trA', 'trA', (v) => v.toFixed(2));
    for (const id of ['trN', 'trCol']) { $(id).addEventListener('change', (e) => (prm[id] = +e.target.value)); prm[id] = +$(id).value; }
    // image (logo): Image… in the bar or the panel loads one; the option row turns its regime map on and off
    bind('imgK', 'imgK', (v) => v.toFixed(2));
    bind('imgH', 'imgH', (v) => v.toFixed(2));
    bind('imgR', 'imgR', (v) => (v > 0 ? v.toFixed(1) + '/s' : 'off'));
    // with no image loaded, a click asks for one; a preset or MIDI turning it on is ignored
    $('img').addEventListener('change', (e) => { prm.img = e.target.checked; if (prm.img && !imgS.has) { if (e.isTrusted) $('imgFile').click(); else imgSync(); } });
    $('imgFile').addEventListener('cancel', imgSync);
    $('imgInv').addEventListener('change', (e) => { prm.imgInv = e.target.checked; imgSave(); });
    for (const id of ['pickImg', 'imgLoad']) $(id).addEventListener('click', () => $('imgFile').click());
    $('imgFile').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadImage(f); else imgSync(); });
    $('imgSeed').addEventListener('click', () => (prm.mode === 'cla' ? glOK && imgS.has && pourSand(true) : imgSeed()));
    $('imgClear').addEventListener('click', imgClear);
    // Chladni plate
    bind('cN', 'cN', (v) => String(v), (x) => parseInt(x, 10)); bind('cfs', 'cfs', (v) => v.toFixed(2) + '×'); bind('cgam', 'cgam', (v) => v.toFixed(0) + ' Hz');
    bind('ckap', 'ckap', (v) => v.toFixed(2)); bind('cchi', 'cchi', (v) => v.toFixed(2)); bind('cknock', 'cknock', (v) => v.toFixed(2));
    bind('cstir', 'cstir', (v) => (v ? v.toFixed(2) : 'off')); bind('csb', 'csb', (v) => v.toFixed(2)); bind('ctrail', 'ctrail', (v) => (v ? v.toFixed(2) + 's' : 'off'));
    bind('czoom', 'czoom', zfmt, (s) => 2 ** parseFloat(s));
    $('cgr').addEventListener('change', (e) => (prm.cgr = +e.target.value)); prm.cgr = +$('cgr').value;
    $('cScatter').addEventListener('click', () => glOK && parts.kind === 'sand' && pourSand(false));
    $('cSandImg').addEventListener('click', () => { if (!imgS.has) { $('imgFile').click(); return; } if (glOK && parts.kind === 'sand') pourSand(true); });
    // colormap: one setting shared by all modes, shown in each mode's view section
    const cmSel = document.querySelectorAll('.cmap-sel');
    const setCmap = (i) => { prm.cmap = i; sim.cm = cmapData(i); cmSel.forEach((s) => (s.value = String(i))); };
    cmSel.forEach((s) => { s.innerHTML = COLORMAPS.map(([n], i) => `<option value="${i}">${n}</option>`).join('');
      s.addEventListener('change', (e) => setCmap(+e.target.value)); });
    setCmap(prm.cmap);
    for (const key of ['material', 'motion', 'lighting']) {
      const el = $(key);
      el.addEventListener('change', () => { prm[key] = +el.value; });
      prm[key] = +el.value;
    }
    for (const key of ['multiScale','curvature','occlusion','bloom'])
      bind(key,key,v => v ? Math.round(100*v)+'%' : 'off');
    bind('relief','relief', v => v.toFixed(1) + 'x');
    // Keep one snapshot across auditions. A manual edit starts a new custom look.
    const look = $('surfaceLook'), restoreRow = $('restoreLookRow');
    const surfaceKeys = ['material','motion','lighting','relief','multiScale','curvature','occlusion','bloom'];
    const recipes = surfaceLooks.map(([name, palette, ...values]) => {
      look.add(new Option(name, name));
      return { name, cmap: COLORMAPS.findIndex(([n]) => n === palette), values };
    });
    let previous = null, applying = false;
    const snapshot = () => ({ cmap: prm.cmap, values: surfaceKeys.map(k => prm[k]), view: +$('view-sel').value });
    const currentRecipe = () => recipes.find(r => r.cmap === prm.cmap && r.values.every((v,i) => v === prm[surfaceKeys[i]]));
    function matchLook() {
      if (applying) return;
      const match = currentRecipe();
      look.value = match ? match.name : '';
    }
    function applyLook({cmap, values, view}) {
      applying = true;
      setCmap(cmap);
      surfaceKeys.forEach((key,i) => {
        const el = $(key);
        el.value = values[i];
        el.dispatchEvent(new Event(el.type === 'range' ? 'input' : 'change'));
      });
      $('view-sel').value = prm.view = view;
      applying = false;
      matchLook();
    }
    cmSel.forEach(el => el.addEventListener('change', matchLook));
    surfaceKeys.forEach(key => {
      const el = $(key);
      el.addEventListener(el.type === 'range' ? 'input' : 'change', matchLook);
    });
    look.addEventListener('change', () => {
      const recipe = recipes.find(r => r.name === look.value);
      if (!recipe) return;
      if (!previous || !currentRecipe()) previous = snapshot();
      restoreRow.hidden = false;
      applyLook({...recipe, view: prm.mode === 'gs' && prm.view > 1 ? 0 : prm.view});
    });
    $('restoreLook').addEventListener('click', () => {
      if (previous) applyLook(previous);
      previous = null;
      restoreRow.hidden = true;
    });
    matchLook();
    $('mode-sel').addEventListener('change', (e) => setMode(e.target.value)); setMode($('mode-sel').value);
    $('kin-sel').addEventListener('change', (e) => setKin(e.target.value));
    $('view-sel').addEventListener('change', (e) => (prm.view = +e.target.value));
    // (F, k): two-way switch; music shows the regime map, manual shows the sliders and presets
    const setFK = (music) => { prm.audioFK = music; $('fkMusic').setAttribute('aria-checked', String(music)); $('fkManual').setAttribute('aria-checked', String(!music));
      $('persist').disabled = $('turing').disabled = !music;
      $('fkb').classList.toggle('man', !music); this.sync(); };
    this.setFK = setFK;
    $('fkMusic').addEventListener('click', () => setFK(true)); $('fkManual').addEventListener('click', () => setFK(false));
    setFK(prm.audioFK);
    // info dialog: the longer explanations of the controls
    const info = $('info'); let infoFrom = null;
    const showInfo = (on) => { info.hidden = !on; if (on) { infoFrom = document.activeElement; $('infoClose').focus(); } else if (infoFrom) infoFrom.focus(); };
    $('infoBtn').addEventListener('click', () => showInfo(true)); $('infoClose').addEventListener('click', () => showInfo(false));
    info.addEventListener('click', (e) => { if (e.target === info) showInfo(false); });
    this.showInfo = showInfo;
    $('splats').addEventListener('change', (e) => (prm.splats = e.target.checked));
    $('turing').addEventListener('change', e => {
      prm.turing=e.target.checked;
      $('turingNote').hidden=!prm.turing;
      if (!prm.turing) {
        analyzedSong=null; bassReturns=[];
        $('turingNote').textContent='Load a song and use music mapping.';
      }
    });
    $('persist').addEventListener('change', e => { prm.persist=e.target.checked; });
    $('guard').addEventListener('change', (e) => (prm.guard = e.target.checked));
    // read toggles back from the DOM (browsers may restore form state on reload)
    for (const id of ['trk', 'trPush', 'cjump', 'cvib']) $(id).addEventListener('change', (e) => (prm[id] = e.target.checked));
    for (const [id, key] of [['pulse', 'pulse'], ['flowPulse', 'flowPulse'], ['waves', 'waves'], ['showWaves', 'showWaves'], ['pfix', 'pfix'], ['wrip', 'wrip'], ['splats', 'splats'], ['guard', 'guard'], ['persist','persist'], ['turing','turing'], ['btop', 'btop'],
      ['trk', 'trk'], ['trPush', 'trPush'], ['img', 'img'], ['imgInv', 'imgInv'], ['cjump', 'cjump'], ['cvib', 'cvib']]) prm[key] = $(id).checked;
    $('turingNote').hidden=!prm.turing;
    prm.view = +$('view-sel').value;
    $('file').addEventListener('change', (e) => e.target.files[0] && loadFile(e.target.files[0]));
    $('demo').addEventListener('click', loadDemo);
    $('pick').addEventListener('click', () => $('file').click());
    $('play').addEventListener('click', togglePlay);
    try { waveform.enabled = localStorage.getItem('stp.wave') !== 'off'; } catch {}
    $('waveToggle').onclick = () => {
      waveform.enabled = !waveform.enabled;
      waveform.sync();
      try { localStorage.setItem('stp.wave', waveform.enabled ? 'on' : 'off'); } catch {}
    };
    waveform.sync();
    $('reseed').addEventListener('click', reseedAll);
    $('hide').addEventListener('click', () => toggleUI());
    $('fullBtn').addEventListener('click', toggleFull);
    addEventListener('fullscreenchange', () => ($('fullBtn').textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen'));
    $('seek').addEventListener('input', (e) => { if (!audio.buffer) return; const t = +e.target.value * audio.duration; audio.playing ? audio.play(t) : (audio.offset = t); });
    $('presets').addEventListener('click', (e) => {
      const b = e.target.closest('.preset'); if (!b) return;
      const r = RD[prm.kin].presets.find((x) => x[0] === b.dataset.r); setFK(false);
      $('fF').value = r[1]; $('fk').value = r[2];
      $('fF').dispatchEvent(new Event('input')); $('fk').dispatchEvent(new Event('input'));
    });
    setKin($('kin-sel').value || prm.kin, true);
    addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
      if (!info.hidden) { if (e.key === 'Escape') showInfo(false); return; }
      if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
      else if (e.key === 'h' || e.key === 'H') toggleUI();
      else if ((e.key === 'f' || e.key === 'F') && !e.ctrlKey && !e.metaKey && !e.altKey) toggleFull();
      else if (e.key === 'r' || e.key === 'R') reseedAll();
    });
    addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('drag'); });
    addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('drag'); });
    addEventListener('drop', (e) => { e.preventDefault(); document.body.classList.remove('drag'); const f = e.dataTransfer.files[0];
      if (f) (/^image\//.test(f.type) ? loadImage(f) : loadFile(f)); });
    document.querySelectorAll('input[type=range]').forEach(fillRange);
    addEventListener('input', (e) => { if (e.target.type === 'range') fillRange(e.target); });
    readMapColors();
    this.sync();
  },
  sync() {
    $('play').textContent = audio.playing ? 'Pause' : 'Play';
    $('play').disabled = !audio.buffer;
    waveform.sync();
    $('track').textContent = audio.buffer ? audio.name : 'No song loaded';
    const auto = prm.audioFK && audio.playing;
    $('fF').disabled = auto; $('fk').disabled = auto;
  },
  frame: 0,
  update(fps) {
    if (++this.frame % 3) return;
    if (audio.buffer) {
      const t = audio.time;
      $('seek').value = t / audio.duration;
      fillRange($('seek'));
      $('time').textContent = fmtT(t) + ' / ' + fmtT(audio.duration);
      if (waveform.enabled) waveform.progress(t / audio.duration);
    }
    if (prm.mode !== 'mfg') for (let b = 0; b < 6; b++) { const mm = this.meters[b].closest('.m'), on = sim.bGate[b] > 0.5;
      mm.classList.toggle('act', prm.btop && on); mm.classList.toggle('off', prm.btop && !on); }
    for (let b = 0; b < 6; b++) this.meters[b].style.height = (100 * feat.env[b]).toFixed(0) + '%';
    if (prm.mode === 'cla') {
      const nw = plate.norm().sort((a, b) => b[1] - a[1]), top = nw.length ? plate.shells[nw[0][0]] : null;
      $('cS').textContent = nw.map(([i]) => plate.shells[i].s).slice(0, 3).join(' · ') || '–';
      $('cF').textContent = top ? (top.f * prm.cfs).toFixed(0) + ' Hz' : '–';
      $('cM').textContent = top ? top.modes.map(([n, m]) => n + ',' + m).slice(0, 4).join(' ') : '–';
      $('cX').textContent = plate.x0.map((v) => v.toFixed(2)).join(', ');
      $('cSub').textContent = sim.claSub || '–'; $('cL').textContent = (sim.claLvl || 0).toFixed(2);
      $('fps').textContent = fps.toFixed(0) + ' fps'; $('dot').style.opacity = feat.flash > 0.05 ? 1 : 0.25;
      return;
    }
    if (prm.mode === 'mfg') {
      let on = 0; for (let b = 0; b < 6; b++) { const a = sim.mD[b] > MFG.T; on += a; const mm = this.meters[b].closest('.m'); mm.classList.toggle('act', a); mm.classList.remove('off'); }
      if (mfg) { const s = mfg.st;
        $('mOn').textContent = on; $('mMax').textContent = s.mmax.toFixed(1); $('mRef').textContent = s.mref.toFixed(1);
        $('mN').textContent = s.n; $('mDt').textContent = s.dt.toFixed(3); $('mSlow').textContent = s.slow > 1 ? (100 / s.slow).toFixed(0) + '%' : '100%'; }
      $('fps').textContent = fps.toFixed(0) + ' fps'; $('dot').style.opacity = feat.flash > 0.05 ? 1 : 0.25;
      return;
    }

    const M = RD[prm.kin];
    $('rF').textContent = sim.F.toFixed(M.fmt); $('rk').textContent = sim.k.toFixed(M.fmt); $('rd').textContent = M.dist.f(sim.F, sim.k);
    $('ru').textContent = fluid.urms.toFixed(2); $('rw').textContent = (fluid.wrms || 0).toFixed(2);
    $('rs').textContent = (100 * sim.cover).toFixed(0) + '%';
    $('kD').textContent = feat.kickD.toFixed(2); $('kT').textContent = (1000 * feat.kickTau).toFixed(0) + ' ms'; $('kA').textContent = sim.alpha.toFixed(2); $('kS').textContent = feat.kickGain.toFixed(2); $('rg').textContent = guard.state;
    $('kI').textContent = sim.ioi ? (1000 * sim.ioi).toFixed(0) + ' ms' : '–'; $('kP').textContent = (1000 * sim.ptau).toFixed(0) + ' ms';
    $('rl').textContent = feat.loudMed.toFixed(2); $('rb').textContent = feat.brightSlow.toFixed(2);
    $('fps').textContent = fps.toFixed(0) + ' fps';
    $('dot').style.opacity = feat.flash > 0.05 ? 1 : 0.25;
    if (prm.audioFK && audio.playing) { $('fF').value = sim.F; $('fk').value = sim.k; fillRange($('fF')); fillRange($('fk')); $('fFv').textContent = sim.F.toFixed(M.fmt); $('fkv').textContent = sim.k.toFixed(M.fmt); }
    drawMap();
  },
};
const fmtT = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
function toggleUI(force) { document.body.classList.toggle('bare', force); }
// browser full screen for the whole page (the panels stay; H hides them)
function toggleFull() {
  if (document.fullscreenElement) document.exitFullscreen?.();
  else document.documentElement.requestFullscreen?.().catch(() => {});
}

// parameter map of the current kinetics (x = q, y = p): its threshold curves, labels and the live point
// (Gray–Scott: the (k, F) plane with the saddle-node curve and the Pearson/Munafo regimes)
const mapC = $('map'), mctx = mapC.getContext('2d');
// map colours follow the panel style (CSS --map-* variables); defaults are the original look
const MAPC = { pt: '#7fe0ff', curve: 'rgba(255,214,120,.65)', trail: 'rgba(120,220,255,.55)' };
function readMapColors() {
  const cs = getComputedStyle(document.body);
  MAPC.pt = cs.getPropertyValue('--map-pt').trim() || '#7fe0ff';
  MAPC.curve = cs.getPropertyValue('--map-curve').trim() || 'rgba(255,214,120,.65)';
  MAPC.trail = cs.getPropertyValue('--map-trail').trim() || 'rgba(120,220,255,.55)';
}
// slider fill: --p = how far the thumb is along the track, for styles that colour the filled part
// Fixed-resolution overview scales with the bar. Only the clip and cursor move during playback.
const waveform = {
  enabled: true, buffer: null,
  sync() {
    $('waveToggle').setAttribute('aria-pressed', String(this.enabled));
    $('timeline').classList.toggle('waves', this.enabled && !!audio.buffer);
    if (this.buffer !== audio.buffer) this.buffer = null;
    if (!this.enabled || !audio.buffer) return;
    if (!this.buffer) {
      $('envelope').setAttribute('d', this.path(audio.buffer));
      this.buffer = audio.buffer;
    }
    this.progress(audio.time / audio.duration);
  },
  progress(fraction) {
    $('playedWave').style.clipPath = 'inset(0 ' + (100 - 100 * fraction) + '% 0 0)';
    $('cursorWave').setAttribute('x', 100 * fraction + '%');
  },
  path(buf) {
    const channels = Array.from({length: buf.numberOfChannels}, (_, c) => buf.getChannelData(c));
    const levels = new Float32Array(1200);
    const span = buf.length / levels.length;
    // Bound work for long mixes. RMS preserves dynamics even when peaks are limited.
    const stride = Math.max(1, Math.ceil(span / 1024));
    for (let x = 0; x < levels.length; x++) {
      const start = Math.floor(x * span), end = Math.min(buf.length, Math.ceil((x + 1) * span));
      let sum = 0, peak = 0, count = 0;
      for (const data of channels) {
        for (let i = start; i < end; i += stride) {
          sum += data[i] * data[i];
          peak = Math.max(peak, Math.abs(data[i]));
          count++;
        }
      }
      levels[x] = Math.sqrt(sum / count) + .2 * peak;
    }
    const scale = 15 / Math.max(.00001, ...levels);
    const top = [], bottom = [];
    levels.forEach((v, x) => {
      const h = Math.max(.6, v * scale);
      top.push(x + ',' + (16 - h).toFixed(1));
      bottom.push(x + ',' + (16 + h).toFixed(1));
    });
    return 'M' + top.join(' ') + ' ' + bottom.reverse().join(' ') + 'Z';
  },
};
const fillRange = (el) => el.style.setProperty('--p', (100 * (el.value - el.min) / ((el.max - el.min) || 1)).toFixed(2) + '%');
const tick = (v) => String(+v.toFixed(3));
function drawMap() {
  const dpr = Math.min(2, devicePixelRatio || 1), W = mapC.clientWidth, H = mapC.clientHeight;
  if (mapC.width !== W * dpr) { mapC.width = W * dpr; mapC.height = H * dpr; }
  sim.trail.push([sim.k, sim.F]); if (sim.trail.length > 120) sim.trail.shift();
  if (!W || !H) return;   // (F, k) section collapsed
  const mp = RD[prm.kin].map, KX = mp.x, FY = mp.y;
  const c = mctx; c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
  const X = (k) => 28 + (W - 36) * (k - KX[0]) / (KX[1] - KX[0]), Y = (F) => H - 18 - (H - 26) * (F - FY[0]) / (FY[1] - FY[0]);
  c.save(); c.beginPath(); c.rect(X(KX[0]), Y(FY[1]), X(KX[1]) - X(KX[0]), Y(FY[0]) - Y(FY[1])); c.clip();
  c.strokeStyle = 'rgba(255,255,255,.14)'; c.lineWidth = 1; c.strokeRect(X(KX[0]), Y(FY[1]), X(KX[1]) - X(KX[0]), Y(FY[0]) - Y(FY[1]));
  for (const cv of mp.curves()) { c.beginPath(); cv.forEach(([k, F], i) => (i ? c.lineTo(X(k), Y(F)) : c.moveTo(X(k), Y(F)))); c.strokeStyle = MAPC.curve; c.lineWidth = 1.5; c.stroke(); }
  c.font = '10px system-ui, sans-serif';
  for (const [n, F, k] of mp.labels) {
    if (mp.dots) { c.fillStyle = 'rgba(255,255,255,.35)'; c.beginPath(); c.arc(X(k), Y(F), 2, 0, 7); c.fill(); c.fillStyle = 'rgba(255,255,255,.5)'; c.fillText(n, X(k) + 4, Y(F) + 3); }
    else { c.fillStyle = 'rgba(255,255,255,.5)'; c.fillText(n, X(k) + 3, Y(F) + 3); }
  }
  c.beginPath(); sim.trail.forEach(([k, F], i) => (i ? c.lineTo(X(k), Y(F)) : c.moveTo(X(k), Y(F))));
  c.strokeStyle = MAPC.trail; c.lineWidth = 2; c.stroke();
  c.fillStyle = MAPC.pt; c.beginPath(); c.arc(X(sim.k), Y(sim.F), 4.5, 0, 7); c.fill();
  c.restore();
  c.fillStyle = 'rgba(255,255,255,.45)'; c.font = '10px system-ui, sans-serif';
  c.fillText(mp.xl + ' →', W - 26, H - 4);
  const ym = 0.5 * (FY[0] + FY[1]);
  c.textAlign = 'center'; c.font = '13px system-ui, sans-serif'; c.fillText('↑', 9, Y(ym) - 6);   // y axis: arrow stacked above the name
  c.font = '10px system-ui, sans-serif'; c.fillText(mp.yl, 9, Y(ym) + 8); c.textAlign = 'start';
  c.fillText(tick(KX[0]), X(KX[0]), H - 4); c.fillText(tick(FY[1]), 2, Y(FY[1]) + 9);
  c.textAlign = 'end'; c.fillText(tick(KX[1]), X(KX[1]) - 30, H - 4); c.textAlign = 'start';
}

// switch the kinetics: slider ranges and labels, presets, equations and help text, then reseed
function setKin(id, first) {
  if (!RD[id]) id = 'gs';
  if (glOK && P) { try { KP(id); } catch (e) { console.error('kinetics unavailable:', id, e); id = 'gs'; } }
  const M = RD[id]; prm.kin = id; $('kin-sel').value = id; document.body.dataset.kin = id;
  $('fkh').textContent = `(${M.P[0]}, ${M.P[1]})`;
  $('fFl').textContent = M.lbl[0]; $('fkl').textContent = M.lbl[1];
  for (const [el, r, v] of [[$('fF'), M.range[0], prm.man[id][0]], [$('fk'), M.range[1], prm.man[id][1]]]) {
    el.min = r[0]; el.max = r[1]; el.step = r[2]; el.value = v; fillRange(el); $(el.id + 'v').textContent = (+v).toFixed(M.fmt); }
  const kp = $('kap'); kp.min = M.swing[0]; kp.max = M.swing[1]; kp.step = M.swing[2]; kp.value = prm.kapM[id]; fillRange(kp);
  $('kapv').textContent = prm.kapM[id].toFixed(M.fmt + 1); $('kapl').textContent = M.P[1] + ' swing by ω';
  $('presets').innerHTML = M.presets.map(([n]) => `<button class="preset" data-r="${n}">${n}</button>`).join('');
  $('rFl').textContent = M.P[0]; $('rkl').textContent = M.P[1]; $('rdl').innerHTML = M.dist.lbl;
  const omega = '<br>ω<sub>t</sub> + u·∇ω = νΔω − μω + Σ<sub>b</sub> A<sub>b</sub>(t) f<sub>b</sub>';
  $('eqRD').innerHTML = M.eq + omega; $('infoEqRD').innerHTML = M.eq + omega;
  $('infoMusic').innerHTML = M.music; $('infoSwingT').textContent = M.P[1] + ' swing by ω';
  $('infoSwing').textContent = `${M.P[1]} varies with the local vorticity, ${M.P[1]} + κ·tanh(ω / 1.5 ω_rms), so eddies of opposite spin sit in different regimes.`;
  mapC.setAttribute('aria-label', `${M.name} parameter map (${M.map.xl} across, ${M.map.yl} up) with its thresholds and the current point`);
  if (prm.mode !== 'mfg') $('sub').textContent = M.sub;
  sim.trail = []; [sim.F, sim.k] = chooseFK(false);
  if (!first) { reseed(); ui.sync(); }
}

// ---- image (logo) files: the processed mask is kept in localStorage (stp.img.v1) as a grey PNG ----
const LSI = 'stp.img.v1';
async function loadImage(file) {
  try {
    const bmp = await createImageBitmap(file);
    setImage(imgMask(bmp), file.name, true);
    $('status').textContent = '';
    if (prm.mode === 'cla') { if (glOK && parts.kind === 'sand') pourSand(true); return; }
    if (!prm.img) { $('img').checked = true; prm.img = true; }
    imgSeed();
  } catch (e) { console.error(e); $('status').textContent = 'Could not read that image. Try a PNG, JPEG, GIF, WebP or SVG.'; imgSync(); }
}
function setImage(mask, name, save) { imgS.mask = mask; imgS.has = true; imgS.name = name; imgUpload(mask); if (save) imgSave(); imgSync(); }
function imgSave() {
  try {
    if (!imgS.has) { localStorage.removeItem(LSI); return; }
    const n = NGS, cv = document.createElement('canvas'); cv.width = cv.height = n;
    const cx = cv.getContext('2d'), id = cx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) { const v = imgS.mask[i]; id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = v; id.data[4 * i + 3] = 255; }
    cx.putImageData(id, 0, 0);
    localStorage.setItem(LSI, JSON.stringify({ png: cv.toDataURL('image/png'), name: imgS.name, inv: prm.imgInv }));
  } catch (e) { console.warn('image not saved', e); }
}
function imgRestore() {
  let st = null; try { st = JSON.parse(localStorage.getItem(LSI)); } catch (e) {}
  if (!st || !st.png) { imgSync(); return; }
  const im = new Image();
  im.onload = () => {
    const n = NGS, cv = document.createElement('canvas'); cv.width = cv.height = n;
    const cx = cv.getContext('2d', { willReadFrequently: true }); cx.drawImage(im, 0, 0, n, n);
    const d = cx.getImageData(0, 0, n, n).data, mask = new Uint8Array(n * n);
    for (let i = 0; i < n * n; i++) mask[i] = d[4 * i];
    prm.imgInv = !!st.inv; $('imgInv').checked = prm.imgInv;
    setImage(mask, st.name || 'image', false);
  };
  im.src = st.png;
}
function imgClear() { imgS.has = false; imgS.mask = null; imgS.name = ''; imgUpload(null); imgSave(); imgSync(); }
function imgSync() {
  $('imgName').textContent = imgS.has ? imgS.name : 'No image loaded.';
  if (!imgS.has) { $('img').checked = false; prm.img = false; }
  $('imgSeed').disabled = $('imgClear').disabled = !imgS.has;
  $('cSandImg').textContent = imgS.has ? 'Sand from image' : 'Sand from image…';
}

async function loadFile(file) {
  try {
    await audio.init(); $('status').textContent = 'Decoding…';
    const buf = await audio.ctx.decodeAudioData(await file.arrayBuffer());
    audio.pause(); audio.buffer = buf; audio.loop = false; audio.name = file.name; audio.offset = 0;
    start(); window.track?.('play-own-file', 'Played own audio file', false);   // every song loaded
  } catch (e) { console.error(e); $('status').textContent = 'Could not decode that file. Try an mp3, wav, ogg or m4a.'; }
}
// Optional local demo song: a demo.mp3 next to index.html (git-ignored, never committed) replaces the
// synthesized track. Needs http(s); from file:// the fetch is skipped and the synth demo plays.
const DEMO_FILE = 'demo.mp3', DEMO_NAME = 'Electrypnose – Awiwi (demo, loops)';
let demoBuf = null, demoName = '';
async function fetchDemoFile() {
  if (location.protocol === 'file:') return null;
  try {
    const r = await fetch(DEMO_FILE);
    if (!r.ok) return null;
    return await audio.ctx.decodeAudioData(await r.arrayBuffer());
  } catch (e) { return null; }
}
async function loadDemo() {
  try {
    await audio.init();
    if (!demoBuf) {
      $('status').textContent = 'Loading demo track…';
      demoBuf = await fetchDemoFile();
      demoName = DEMO_NAME;
      if (!demoBuf) {
        $('status').textContent = 'Synthesizing demo track…';
        demoBuf = await makeDemo(audio.ctx.sampleRate);
        demoName = 'Demo track (intro · groove · breakdown · drop, loops)';
      }
    }
    audio.pause(); audio.buffer = demoBuf; audio.loop = true; audio.name = demoName; audio.offset = 0;
    start(); window.track?.('play-demo', 'Played demo track');
  } catch (e) { console.error(e); $('status').textContent = 'Audio is not available in this browser.'; }
}
function resetSongState() {
  sim.support=0; sim.coverSlope=0; sim.coverTime=undefined;
  $('status').textContent = '';
  reseedAll(); feat.resetStats(); feat.bMin = 1; feat.bMax = 0; feat.brightMed = 0.3; plate.reset();
  audio.kickNode?.port.postMessage('reset'); feat.kickQ.length = 0;
}
function startAt(offset) {
  resetSongState();
  audio.play(offset); ui.sync();
}
function start() { startAt(0); }
async function togglePlay() {
  if (!audio.buffer) return; await audio.init();
  audio.playing ? audio.pause() : audio.play(); ui.sync();
}

function resize() {
  const dpr = Math.min(1.5, devicePixelRatio || 1);
  canvas.width = Math.round(canvas.clientWidth * dpr); canvas.height = Math.round(canvas.clientHeight * dpr);
}
addEventListener('resize', resize); resize();

ui.init(); reseed(); imgRestore();
let last = performance.now(), fpsS = 60, cpuMs = 0;
function loop(now) {
  if (trial?.rendering) { last=now; requestAnimationFrame(loop); return; }
  let dt = Math.min(0.05, Math.max(0, (now - last) / 1000)); last = now;
  if (offline.on) { dt = 1 / 60; offline.t += dt; if (offline.t > offline.buf.duration) offline.on = false; }
  if (dt > 0) fpsS = ema(fpsS, 1 / dt, dt, 0.5);
  const t0 = performance.now();
  try {
    if (!gl.isContextLost()) {
      if (trial) trial.advance(audio.time,now);
      else { step(dt); lens.apply(dt); }
    }
  } catch (e) { if (trial) trial.error=e; else console.error(e); }   // src/lens.js: view-only last pass
  rec.frame();   // src/rec.js: one video frame of the picture while recording
  cpuMs = ema(cpuMs, performance.now() - t0, 0.1, 1);
  ui.update(fpsS);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
window.__viz = { feat, sim, fluid, audio, prm, loadDemo, MAP, offline, guard, COVER, WAVE, MFG, mfgDepths, setMode, setKin, RD, get mfg() { return mfg; },
  plate, CLA, imgS, setImage, imgMask, pourSand, parts,
  // particle state (x, y, age, life) as a Float32Array side²·4 (tests)
  readParts() { gl.bindFramebuffer(gl.FRAMEBUFFER, parts.s[parts.cur].f); const b = new Float32Array(parts.n * parts.n * 4); gl.readPixels(0, 0, parts.n, parts.n, gl.RGBA, gl.FLOAT, b); return b; },
  // the plate field (A², ∂xA², ∂yA²) at texel centres, side claF.n (tests)
  readField() { gl.bindFramebuffer(gl.FRAMEBUFFER, claF.f); const b = new Float32Array(claF.n * claF.n * 4); gl.readPixels(0, 0, claF.n, claF.n, gl.RGBA, gl.FLOAT, b); return b; },
  // velocity texture contents as uploaded (tests: CPU tracer reference)
  get velData() { return velData; },
  readChem() { gl.bindFramebuffer(gl.FRAMEBUFFER, chem.s[chem.cur].f); const b = new Float32Array(NGS * NGS * 4); gl.readPixels(0, 0, NGS, NGS, gl.RGBA, gl.FLOAT, b); return b; },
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
    for (let i = 0; i < steps; i++) { pass(K.rd, (u) => rdUniforms(u, M, p, q, 0, 1, 1, 0, ss)); ref.step(p, q); }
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
    const err = () => { const r = mfg.read(); let e = 0, mm = 0; for (let i = 0; i < N * N; i++) { e = Math.max(e, Math.abs(r.m[i] - ref.m[i])); mm = Math.max(mm, ref.m[i]); } return e / mm; };
    const out = { upload: err() };
    for (let s = 0; s < steps; s++) { let mx = 0; for (const q of ref.m) mx = Math.max(mx, q); mfg.st.A = mfgStab(mx); mfg.step(dt); ref.step(dt); }
    out['step' + steps] = err(); mfg.reseed(); Object.assign(MFG.opt, keepOpt); prm.mode = keep; return out;
  },
  waveStats() { gl.bindFramebuffer(gl.FRAMEBUFFER, wave.s[wave.cur].f); const b = new Float32Array(NW * NW * 4); gl.readPixels(0, 0, NW, NW, gl.RGBA, gl.FLOAT, b);
    let mx = 0, mp = 0; for (let i = 0; i < NW * NW; i++) { mx = Math.max(mx, b[4 * i + 2]); mp = Math.max(mp, Math.abs(b[4 * i])); } return { emax: mx, phimax: mp }; },
  async runOffline(b64) {
    await audio.init(); const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const buf = await audio.ctx.decodeAudioData(bin.buffer);
    reseedAll(); feat.resetStats();
    offline.buf = buf; offline.t = 0; offline.det = null; offline.on = true; return buf.duration;
  }, get cpu() { return cpuMs; } };
}
