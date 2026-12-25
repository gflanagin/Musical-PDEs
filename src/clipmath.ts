// Choosing a clip of a song: lengths and starts on bar lines, and where the drops are. No DOM: tested in Node.

// The nearest line t0 + n·step, or the song's own start or end when that line lies outside it.
export function snapTo(t: number, t0: number, step: number, end: number) {
  return Math.min(end, Math.max(0, t0 + Math.round((t - t0) / step) * step));
}

// About `sec` seconds as whole bars, in fours or twos when that stays within a fifth. bar 0: exactly `sec`.
export function clipLength(sec: number, bar: number) {
  if (!bar) return sec;
  for (const m of [4, 2]) {
    const len = m * bar * Math.max(1, Math.round(sec / (m * bar)));
    if (Math.abs(len - sec) <= .2 * sec) return len;
  }
  return bar * Math.max(1, Math.round(sec / bar));
}

// Drops: where the low end (two band levels in dB at an even rate) is much stronger over the next 8 s than over the last 8.
// Times in seconds, the biggest first, at least 12 s apart.
export function findDrops(b0: ArrayLike<number>, b1: ArrayLike<number>, duration: number) {
  const n = b0.length, rate = n / duration, W = Math.round(8 * rate), sum = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) sum[i + 1] = sum[i] + Math.sqrt(10 ** (b0[i] / 10) + 10 ** (b1[i] / 10));
  const mean = (a: number, b: number) => (sum[b] - sum[a]) / Math.max(1, b - a);
  let top = 0; for (let i = 0; i + W <= n; i++) top = Math.max(top, mean(i, i + W));
  const rise: [number, number][] = [];
  // from 4 s in: the song's own start is not a drop
  for (let i = Math.round(4 * rate); i + W / 2 <= n; i++) rise.push([(mean(i, Math.min(n, i + W)) - mean(Math.max(0, i - W), i)) / (top || 1), i / rate]);
  rise.sort((x, y) => y[0] - x[0]);
  const out: number[] = [];
  for (const [r, t] of rise) { if (r < .15 || out.length === 8) break; if (out.every((o) => Math.abs(o - t) >= 12)) out.push(t); }
  return out;
}
