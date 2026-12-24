// Following a DAW over standard MIDI: pure logic, no DOM (the glue and the panel are in src/daw.ts).
//
// MIDI clock (F8) comes 24 times a beat. Start (FA) rewinds to the first beat, Continue (FB) resumes where Song
// Position (F2, in sixteenths = 6 clocks) last pointed, Stop (FC) stops. The first clock after Start or Continue
// marks the position itself. Clock carries no tempo and no time, so both are measured from the arrival times.
//
// Song time: the position where playback began, turned into seconds at the measured tempo, plus the real time
// since. The song file runs in real time whatever its tempo does later, so a tempo change after the start needs no
// correction; starting in the middle of a song whose tempo changed earlier does, and MIDI has no way to tell us.
export const CLOCKS = 24;
const LONG = 512, SHORT = 24;   // tempo windows, in clocks

export class DawClock {
  declare running: boolean;
  declare next: number;      // position (clocks from the start of the song) of the next clock
  declare begun: { clock: number, t: number } | null;   // where and when the current run started
  declare waiting: boolean;  // Start / Continue / a jump came; the next clock says when
  declare times: number[];
  declare first: number | null;   // tempo settled on early in the run
  declare fixed: number | null;   // tempo used for the start position once the tempo has moved
  constructor() { this.running = false; this.next = 0; this.begun = null; this.waiting = false; this.times = []; this.first = this.fixed = null; }

  // One raw message at time t (s). Returns what happened: 'play' (started or jumped), 'stop', 'locate' (moved while
  // stopped), 'clock', or null (not a transport message).
  handle(d: ArrayLike<number>, t: number): string | null {
    switch (d[0]) {
      case 0xf8: return this.clock(t);
      case 0xfa: this.next = 0; this.running = this.waiting = true; this.begun = null; return null;
      case 0xfb: this.running = this.waiting = true; this.begun = null; return null;
      case 0xfc: { const was = this.running; this.running = this.waiting = false; this.begun = null; return was ? 'stop' : null; }
      case 0xf2:
        this.next = 6 * (d[1] | (d[2] << 7));
        if (!this.running) return 'locate';
        this.waiting = true; return null;
    }
    return null;
  }
  clock(t: number) {
    const w = this.times, n = w.length;
    if (n && (t < w[n - 1] || t - w[n - 1] > 0.15)) w.length = 0;   // a pause in the clock (or under 17 BPM): measure afresh
    w.push(t); if (w.length > LONG) w.shift();
    if (w.length > 3 * SHORT) {   // the tempo moved: forget the old one
      const a = slope(w.slice(0, -SHORT)), b = slope(w.slice(-SHORT));
      if (Math.abs(b / a - 1) > 0.01) this.times = w.slice(-SHORT - 1);
    }
    if (!this.running) return 'clock';
    const at = this.next++;
    if (this.waiting) { this.waiting = false; this.begun = { clock: at, t }; this.first = this.fixed = null; return 'play'; }
    return 'clock';
  }
  // Measured tempo (BPM), or null before one beat has been heard.
  get bpm() { return this.times.length > SHORT ? 60 / (CLOCKS * slope(this.times)) : null; }
  // The tempo to turn a position into time: the measured one, but a nearby hint (Studio's grid) while the
  // measurement is still short, or before there is any.
  tempo(hint: number | null = null) {
    const m = this.bpm;
    if (m === null) return hint;
    return hint && this.times.length < 200 && Math.abs(hint / m - 1) < 0.01 ? hint : m;
  }
  // Seconds into the song at time t; origin: the clock at which the file starts. null: not known (yet).
  songTime(t: number, hint: number | null = null, origin = 0): number | null {
    const at = this.begun ? this.begun.clock : this.next, gone = this.begun ? t - this.begun.t : 0;
    if (at === origin) return gone;
    let b = this.tempo(hint);
    if (this.begun) {
      if (this.fixed) b = this.fixed;
      else if (b) {
        if (!this.first) { if (gone > 1) this.first = b; }
        else if (Math.abs(b / this.first - 1) > 0.005) b = this.fixed = this.first;
      }
    }
    return b ? (at - origin) * 60 / (CLOCKS * b) + gone : null;
  }
}
// seconds per clock: least-squares slope of the arrival times, which averages out their jitter
function slope(w: number[]) {
  const n = w.length, m = (n - 1) / 2; let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - m) * (w[i] - w[0]); den += (i - m) ** 2; }
  return num / den;
}
// a note's velocity (0..1) as a kick strength, over the detector's range 1..3 (src/audio.ts)
export const noteStrength = (v: number) => 1 + 2 * Math.min(1, Math.max(0, v));
