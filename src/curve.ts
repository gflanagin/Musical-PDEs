// Curves drawn through points { t, v, c }: c bends the piece up to the next point. Studio's lanes and the kick
// envelopes both edit them with these functions.
import { clamp } from './config.ts';
import { valueAt } from './kickmod.ts';
export { FR } from './bands.ts';
import { FR } from './bands.ts';

// Ramer–Douglas–Peucker on a time series, vertical error ≤ tol
export function simplify(p, tol) {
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
// ---- waves: sampled curves (FR values a second, 0–1) that lane segments show ----
// A point p with p.w = { id, a, b, m, k } draws the segment after it as m + k·wave, over samples a–b stretched to the
// segment's length. A p.w is replaced, never changed in place. Waves are kept by content for the session (undo and the clipboard
// name them by id) and saved with the lanes that use them, as 16-bit numbers in base64.
export const waves = new Map<string, { y: Float32Array, text: string }>();
export function keepWave(text: string) {
  let h = 5381; for (let i = 0; i < text.length; i++) h = (h * 33 ^ text.charCodeAt(i)) >>> 0;
  const id = h.toString(36) + text.length.toString(36);
  if (!waves.has(id)) {
    const s = atob(text), y = new Float32Array(s.length >> 1); if (!y.length) return '';
    for (let i = 0; i < y.length; i++) y[i] = (s.charCodeAt(2 * i) | s.charCodeAt(2 * i + 1) << 8) / 65535;
    waves.set(id, { y, text });
  }
  return id;
}
export function makeWave(arr, t0, t1) {   // the part t0–t1 (seconds) of a curve over the whole song
  const i = clamp(Math.floor(t0 * FR), 0, arr.length - 1), j = clamp(Math.ceil(t1 * FR), i, arr.length - 1);
  let s = ''; for (let n = i; n <= j; n++) { const v = Math.round(clamp(arr[n], 0, 1) * 65535); s += String.fromCharCode(v & 255, v >> 8); }
  return { id: keepWave(btoa(s)), a: t0 * FR - i, b: t1 * FR - i };
}
export function waveAt(w, x) {   // at sample x
  const y = waves.get(w.id)?.y; if (!y) return w.m;
  x = clamp(x, 0, y.length - 1); const i = Math.min(Math.max(0, y.length - 2), Math.floor(x)), f = x - i;
  return w.m + w.k * (f ? y[i] * (1 - f) + y[i + 1] * f : y[i]);
}
export const segAt = (pts, t) => { let lo = 0, hi = pts.length; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (pts[m].t <= t) lo = m; else hi = m; } return lo; };   // last point at or before t
export function curveAt(pts, t) {   // the value of a lane's curve
  const i = pts.length ? segAt(pts, t) : 0, p = pts[i], q = pts[i + 1];
  return p?.w && q && t >= p.t && q.t > p.t ? waveAt(p.w, p.w.a + (p.w.b - p.w.a) * (t - p.t) / (q.t - p.t)) : p && q ? valueAt([p, q], t) : valueAt(pts, t);
}
export function extent(pts, t0, t1): [number, number] {   // lowest and highest value over t0–t1
  const u = curveAt(pts, t0), v = curveAt(pts, t1); let lo = Math.min(u, v), hi = Math.max(u, v);
  const add = (x) => { if (x < lo) lo = x; if (x > hi) hi = x; };
  for (let i = segAt(pts, t0); i < pts.length && pts[i].t <= t1; i++) {
    const p = pts[i], q = pts[i + 1]; if (p.t >= t0) add(p.v);
    const y = p.w && q && q.t > p.t && waves.get(p.w.id)?.y; if (!y) continue;
    const r = (p.w.b - p.w.a) / (q.t - p.t), a = Math.max(0, Math.ceil(p.w.a + (Math.max(t0, p.t) - p.t) * r)), b = Math.min(y.length - 1, Math.floor(p.w.a + (Math.min(t1, q.t) - p.t) * r));
    for (let n = a; n <= b; n++) add(p.w.m + p.w.k * y[n]);
  }
  return [lo, hi];
}
export const mapPoint = (p, k, m) => ({ ...p, v: m + k * p.v, ...(p.w && { w: { ...p.w, m: m + k * p.w.m, k: k * p.w.k } }) });   // v → m + k·v
export function straighten(p) { if (p?.w) { delete p.w; p.c = 0; } }   // an audio segment becomes a line
// The point of a curve at time t, added if there is none. Part of an exponential bend is an exponential bend, so the curve stays exact.
export function split(pts, t) {
  let i = -1; while (i < pts.length - 1 && pts[i + 1].t <= t) i++;
  const a = pts[i], b = pts[i + 1]; if (a?.t === t) return a;
  const p: any = { t, v: curveAt(pts, t) ?? 0, c: 0 };
  if (a?.w && b) { const x = a.w.a + (a.w.b - a.w.a) * (t - a.t) / (b.t - a.t); p.w = { ...a.w, a: x }; a.w = { ...a.w, b: x }; }
  else if (a && b) { const u = (t - a.t) / (b.t - a.t), k = a.c || 0; a.c = k * u; p.c = k * (1 - u); }
  pts.splice(i + 1, 0, p); return p;
}
export function unsplit(pts, p) {   // take a point out; if it lies on one curve (as split leaves it), that curve stays and the answer is true
  const i = pts.indexOf(p), a = pts[i - 1], b = pts[i + 1]; pts.splice(i, 1);
  if (!a) return !!b && !p.w && b.v === p.v;
  if (!b) { const flat = !a.w && a.v === p.v; straighten(a); return flat; }
  const same = (x, y) => Math.abs(x - y) <= 1e-6 * Math.max(1, Math.abs(x)), T = b.t - a.t;
  if (a.w || p.w) {
    const u = a.w, w = p.w, joins = u && w && u.id === w.id && same(u.m, w.m) && same(u.k, w.k) && same(u.b, w.a) && same((u.b - u.a) * (b.t - p.t), (w.b - w.a) * (p.t - a.t));
    if (joins) a.w = { ...u, b: w.b }; else straighten(a);
    return !!joins;
  } else if (T > 0) {
    const one = { t: a.t, v: a.v, c: (a.c || 0) + (p.c || 0) };
    if ((a.v === b.v || Math.abs((a.c || 0) - one.c * (p.t - a.t) / T) < 1e-6) && Math.abs(valueAt([one, b], p.t) - p.v) < 1e-6 * Math.max(1e-3, Math.abs(b.v - a.v))) { a.c = one.c; return true; }
  }
  return false;
}
export function slide(pts, n, t, D, ends = false) {   // point n moved along the curve to time t (at most D), between its neighbours; a corner keeps a point, and so do the ends if asked
  const copy = () => pts.map((p) => ({ ...p })), p = pts[n], a = pts[n - 1], b = pts[n + 1], e = Math.min(0.005, ((b?.t ?? D) - (a?.t ?? 0)) / 4);
  t = clamp(t, a ? a.t + e : 0, b ? b.t - e : D);
  let q = copy(); if (Math.abs(t - p.t) < e) return { q, p: q[n] };
  if ((ends && !(a && b)) || !unsplit(q, q[n])) q = copy();
  return { p: split(q, t), q };
}
export function part(pts, a, b) {   // the piece of a drawn curve between a and b, with a point at each end
  if (!pts.length || !(b > a)) return [];
  const q = pts.map((p) => ({ ...p })); split(q, a); split(q, b);
  let i = 0; while (q[i + 1].t <= a) i++;
  const out = q.slice(i, q.findIndex((p) => p.t >= b) + 1); delete out[out.length - 1].w; return out;
}
export function join(old, pts, a, b, eps, D) {   // new points over a–b; the rest of the curve keeps its shape, with a jump where the two do not meet
  const near = (p, q) => Math.abs(p.v - q.v) < eps, z = pts[pts.length - 1];
  let before = [], after = [];
  if (old.length) {
    const q = old.map((p) => ({ ...p })); split(q, a); split(q, b);
    if (b < D) { let i = q.length - 1; while (q[i].t !== b) i--; after = q.slice(i).map((p) => ({ ...p })); }
    if (a > 0) { before = q.slice(0, q.findIndex((p) => p.t === a) + 1); const y = before[before.length - 1]; delete y.w; y.c = 0; }
  }
  pts[0].t = a; z.t = b; z.c = 0; delete z.w;
  if (before.length && near(before[before.length - 1], pts[0])) before.pop();
  if (after.length && near(after[0], z)) { const y = after.shift(); z.c = y.c; if (y.w) z.w = y.w; }
  return [...before, ...pts, ...after];
}
// the map that keeps `fixed` and takes `edge` to `to` (within lo–hi, never closer to `fixed` than min)
export function stretch(fixed, edge, to, lo, hi, min) {
  const m = Math.min(min, Math.abs(edge - fixed)), end = edge > fixed ? clamp(to, fixed + m, hi) : clamp(to, lo, fixed - m), k = (end - fixed) / (edge - fixed);
  return (v) => fixed + (v - fixed) * k;
}
