// ===========================================================================
// Kick detector, time domain
//   y = HP2(40 Hz)·LP2(300 Hz) of the input (kick body; distorted kicks start their pitch sweep near
//       300 Hz and only fall below 130 Hz ~23 ms later), z = HP2(130 Hz)·LP2(10 kHz) ("the rest").
//   e_y, e_z = one-pole lowpass (τ = 8 ms) of y², z²;  Lk, Lo = their levels in dB at the end of each
//   128-sample block (one AudioWorklet render quantum, 2.9 ms at 44.1 kHz).
//   A kick when, at a block end,
//     (1) Lk rose ≥ 8 dB above its minimum over the previous 100 ms,
//     (2) that rise ≥ the rise of Lo over the same window − 8 dB   (broadband swells, crashes, drops: no),
//     (3) Lk ≥ (80th percentile of Lk over the last 4 s, sampled at ~60 Hz) − 10 dB, and Lk > −90 dB,
//     (4) ≥ 0.12 s since the last kick, and ≥ 200 ms since the start (or a reset).
//   Latency on 15 songs: median 28 ms after the onset.
//   Strength of a detection: rk = the rise in dB (the page maps it to 1 + (rk − 8)/6, capped at 3).
// Runs in an AudioWorklet during playback (KICK_WORKLET, built from this file's own source) and directly
// on the decoded buffer in offline mode.
// ===========================================================================
export const KICK = { lo: 40, hi: 300, rlo: 130, rhi: 10000, tau: 0.008, rise: 8, conc: -8, lvl: 10, refr: 0.12, minwin: 0.1, hist: 4, block: 128 };

// 2nd-order Butterworth biquad (bilinear, prewarped: the same as scipy butter(2, f, type)) → [b0, b1, b2, a1, a2]
export function kickBiquad(type, f, sr) {
  const w = 2 * Math.PI * f / sr, c = Math.cos(w), al = Math.sin(w) / Math.SQRT2, a0 = 1 + al;
  const b = type === 'low' ? [(1 - c) / 2, 1 - c, (1 - c) / 2] : [(1 + c) / 2, -(1 + c), (1 + c) / 2];
  return [b[0] / a0, b[1] / a0, b[2] / a0, -2 * c / a0, (1 - al) / a0];
}

export class KickDetector {
  declare W: number;
  declare a: any;
  declare ey: number;
  declare ez: number;
  declare fy: any;
  declare fz: any;
  declare hist: any;
  declare hlen: number;
  declare hstep: number;
  declare i: number;
  declare last: number;
  declare n: number;
  declare o: any;
  declare out: any;
  declare rc: number;
  declare ref: number;
  declare rk: Float64Array;
  declare ro: Float64Array;
  declare sr: any;
  declare sy: Float64Array;
  declare sz: Float64Array;
  constructor(sr, opt?) {
    const o = this.o = Object.assign({}, KICK, opt); this.sr = sr;
    this.fy = [kickBiquad('high', o.lo, sr), kickBiquad('low', o.hi, sr)];
    this.fz = [kickBiquad('high', o.rlo, sr), kickBiquad('low', Math.min(o.rhi, 0.45 * sr), sr)];
    this.a = 1 - Math.exp(-1 / (o.tau * sr));
    const bdt = o.block / sr;
    this.W = Math.max(1, Math.round(o.minwin / bdt));          // blocks in the 100 ms minimum window
    this.hstep = Math.max(1, Math.round(1 / 60 / bdt));        // percentile history: one sample per ~1/60 s
    this.hlen = Math.round(o.hist * 60);
    this.reset();
  }
  reset() {
    this.sy = new Float64Array(4); this.sz = new Float64Array(4);   // DF2T state, two sections each
    this.ey = 0; this.ez = 0; this.n = 0; this.i = 0;
    this.rk = new Float64Array(this.W); this.ro = new Float64Array(this.W); this.rc = 0;
    this.hist = []; this.ref = -1e9; this.last = -1e9;
    this.out = [];   // detections {t, rk}; t = seconds since the first sample pushed (end of its block)
  }
  push(x) {
    const [y0, y1] = this.fy, [z0, z1] = this.fz, sy = this.sy, sz = this.sz, a = this.a, B = this.o.block;
    for (let j = 0; j < x.length; j++) {
      const v = x[j];
      let u = y0[0] * v + sy[0]; sy[0] = y0[1] * v - y0[3] * u + sy[1]; sy[1] = y0[2] * v - y0[4] * u;
      const y = y1[0] * u + sy[2]; sy[2] = y1[1] * u - y1[3] * y + sy[3]; sy[3] = y1[2] * u - y1[4] * y;
      u = z0[0] * v + sz[0]; sz[0] = z0[1] * v - z0[3] * u + sz[1]; sz[1] = z0[2] * v - z0[4] * u;
      const z = z1[0] * u + sz[2]; sz[2] = z1[1] * u - z1[3] * z + sz[3]; sz[3] = z1[2] * u - z1[4] * z;
      this.ey += a * (y * y - this.ey); this.ez += a * (z * z - this.ez);
      if (++this.n === B) { this.n = 0; this.endBlock(); }
    }
  }
  endBlock() {
    const o = this.o, i = this.i++, W = this.W, t = (i + 1) * o.block / this.sr;
    const Lk = 10 * Math.log10(this.ey + 1e-12), Lo = 10 * Math.log10(this.ez + 1e-12);
    if (i >= 2 * W) {   // 200 ms of history first: no kick from the filters warming up after a reset
      let mk = Infinity, mo = Infinity;
      for (let j = 0, m = Math.min(this.rc, W); j < m; j++) { if (this.rk[j] < mk) mk = this.rk[j]; if (this.ro[j] < mo) mo = this.ro[j]; }
      if (i % this.hstep === 0) {
        this.hist.push(Lk); if (this.hist.length > this.hlen) this.hist.shift();
        const s = Float64Array.from(this.hist).sort(); this.ref = s[Math.floor(0.8 * (s.length - 1))];
      }
      const rk = Lk - mk, ro = Lo - mo;
      if (rk >= o.rise && rk >= ro + o.conc && Lk >= this.ref - o.lvl && Lk > -90 && t - this.last > o.refr) {
        this.out.push({ t, rk }); this.last = t;
      }
    }
    this.rk[this.rc % W] = Lk; this.ro[this.rc % W] = Lo; this.rc++;
  }
}

// AudioWorklet processor (source text: the bundler may emit classes as anonymous `var X = class {…}`, so each
// stringified function or class is bound to its name explicitly): the detector on the mono mix of whatever is connected to it; posts {t, rk}
// with t in AudioContext time (end of the render quantum). Message 'reset' clears its history.
export const KICK_WORKLET = `const KICK = ${JSON.stringify(KICK)};
const kickBiquad = ${kickBiquad.toString()};
const KickDetector = ${KickDetector.toString()};
class KickProc extends AudioWorkletProcessor {
  constructor() { super(); this.d = new KickDetector(sampleRate); this.m = new Float32Array(128);
    this.port.onmessage = (e) => { if (e.data === 'reset') this.d.reset(); }; }
  process(inputs) {
    const ch = inputs[0];
    if (ch && ch.length) {
      let x = ch[0];
      if (ch.length > 1) {
        const n = x.length; if (this.m.length !== n) this.m = new Float32Array(n);
        for (let i = 0; i < n; i++) { let s = 0; for (let c = 0; c < ch.length; c++) s += ch[c][i]; this.m[i] = s / ch.length; }
        x = this.m;
      }
      this.d.push(x);
      for (const k of this.d.out) this.port.postMessage({ t: currentTime + x.length / sampleRate, rk: k.rk });
      this.d.out.length = 0;
    }
    return true;
  }
}
registerProcessor('kick-detector', KickProc);
`;

