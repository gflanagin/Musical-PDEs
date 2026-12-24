// The envelope graph of the kick editor: a curve over one kick (t and v from 0 to 1), edited like a Studio lane.
import { $, clamp } from './config.ts';
import { join, mapPoint, slide, split, stretch, unsplit } from './curve.ts';
import { valueAt } from './kickmod.ts';
import type { Route } from './kickmod.ts';

const LEFT = 38, TOP = 12;
const copyOf = (pts) => pts.map((p) => ({ ...p }));
// A curve starts at t = 0 and ends at t = 1, at 0 unless the route keeps its final value (hold).
export function tidy(pts, hold: boolean, keep = []) {
  const a = pts[0], z = pts[pts.length - 1];
  if (a.t > 0) pts.unshift({ t: 0, v: a.v, c: 0 });
  if (z.t < 1) { z.c = 0; pts.push({ t: 1, v: hold ? z.v : 0, c: 0 }); }
  else if (!hold && z.v) { z.c = 0; pts.push({ t: 1, v: 0, c: 0 }); }
  return pts.filter((p, i) => !i || i === pts.length - 1 || keep.includes(p) || !(pts[i - 1].t === p.t && pts[i + 1].t === p.t));
}

export function kickGraph(o: { current: () => Route, writable: (r: Route) => Route, key: () => string, commit: () => void, focus: () => void,
  say: (s: string) => void, showValue: () => boolean, menu: (ev: MouseEvent, items: any[]) => void, color: () => string, underlay: (g, w: number, h: number) => void }) {
  const cv = $('keGraph'), box = $('kePoint');
  let sel: { i: number, j: number } = null;   // the selected point, and the other end of a range (or -1)
  let mark = '', clip = null, drag = null;
  const width = () => Math.max(1, cv.clientWidth - LEFT - 28), height = () => Math.max(1, cv.clientHeight - TOP - 24);
  const hold = () => o.current().mode === 'accumulate';
  const pinned = (i) => !hold() && i === o.current().pts.length - 1;   // the last point rests at 0
  const state = () => o.key() + '/' + o.current()?.pts.length;
  const pick = (i: number, j = -1) => { sel = i < 0 ? null : { i, j: j === i ? -1 : j }; mark = state(); };
  const group = () => (sel && sel.j >= 0 ? [Math.min(sel.i, sel.j), Math.max(sel.i, sel.j)] : null);
  const inside = (i) => { const g = group(); return !!g && i >= g[0] && i <= g[1]; };
  const write = (pts) => { o.writable(o.current()).pts = pts; };
  function refresh() { if (sel && mark !== state()) sel = null; }   // another curve, or one that changed elsewhere
  function clear() { sel = null; }

  function at(ev) {
    const r = cv.getBoundingClientRect();
    const x = (ev.clientX - r.left) * cv.clientWidth / (r.width || 1) - LEFT, y = (ev.clientY - r.top) * cv.clientHeight / (r.height || 1) - TOP;
    return { x, y, t: clamp(x / width(), 0, 1) };
  }
  function hit(x, y) {   // where points sit on top of each other, a selected one wins
    const near = [];
    o.current().pts.forEach((p, i) => { if (Math.hypot(p.t * width() - x, (1 - p.v) * height() - y) < 9) near.push(i); });
    return near.find((i) => sel && (i === sel.i || inside(i))) ?? near[0] ?? -1;
  }
  function rangeBox() {
    const g = group(); if (!g) return null;
    const p = o.current().pts.slice(g[0], g[1] + 1), v = p.map((q) => q.v), hi = Math.max(...v), lo = Math.min(...v), a = p[0].t, b = p[p.length - 1].t;
    return { x0: a * width() - 7, x1: b * width() + 7, y0: (1 - hi) * height() - 7, y1: (1 - lo) * height() + 7, wide: b > a, tall: hi - lo > 0.005 };
  }
  function boxPart(x, y) {   // -1, 0, 1 on each axis; 0, 0 is the inside
    const b = rangeBox(), n = 4;
    if (!b || x < b.x0 - n || x > b.x1 + n || y < b.y0 - n || y > b.y1 + n) return null;
    return { x: !b.wide ? 0 : x <= b.x0 + n ? -1 : x >= b.x1 - n ? 1 : 0, y: !b.tall ? 0 : y <= b.y0 + n ? 1 : y >= b.y1 - n ? -1 : 0 };
  }

  cv.onpointerdown = (ev) => {
    if (ev.button || drag || !o.current()) return;
    o.focus();
    const { x, y, t } = at(ev), many = ev.ctrlKey || ev.metaKey, bend = !many && (ev.shiftKey || ev.altKey);
    const z = !many && !ev.altKey && boxPart(x, y), edge = z && (z.x || z.y);
    const pts = copyOf(o.current().pts);
    let i = edge ? -1 : hit(x, y), fresh = false;
    try { cv.setPointerCapture(ev.pointerId); } catch {}
    if (i < 0 && bend && !z) {
      let n = 0; while (n < pts.length - 2 && pts[n + 1].t <= t) n++;
      drag = { id: ev.pointerId, bend: true, n, base: pts, x, y }; return;
    }
    if (i < 0 && !z) {   // a new point goes on the curve, whose shape stays
      const n = pts.length, p = split(pts, t); i = pts.indexOf(p); fresh = pts.length > n;
      if (fresh) { write(pts); if (sel) { if (sel.i >= i) sel.i++; if (sel.j >= i) sel.j++; } }
    }
    if (many && sel && sel.i !== i) pick(sel.i, i);
    const g = group();
    if (g && (i >= 0 ? (inside(i) && !fresh) || many : z)) drag = { id: ev.pointerId, g, z: edge ? z : null, base: pts, i, keep: many || edge || (bend && i < 0), x, y, fresh };
    else { drag = { id: ev.pointerId, i, base: pts, off: !fresh && sel?.i === i && sel.j < 0, x, y, fresh }; pick(i); }
  };
  cv.onpointermove = (ev) => {
    const { x, y } = at(ev);
    if (!drag) {
      const z = o.current() && !ev.altKey && !ev.ctrlKey && !ev.metaKey && boxPart(x, y);
      cv.style.cursor = !z ? (ev.shiftKey && o.current() && hit(x, y) >= 0 ? 'ew-resize' : '') : z.x && z.y ? (z.x === z.y ? 'nesw-resize' : 'nwse-resize') : z.x ? 'ew-resize' : z.y ? 'ns-resize' : ev.shiftKey ? 'copy' : 'move';
      return;
    }
    if (drag.id !== ev.pointerId || !o.current()) return;
    const dx = x - drag.x, dy = y - drag.y; if (!drag.moved && Math.hypot(dx, dy) < 3) return;
    drag.moved = true; drag.up ||= Math.abs(dy) > 4; drag.side ||= Math.abs(dx) > 4;
    const base = drag.base, dT = dx / width(), dV = -dy / height(), stay = hold();
    let q = copyOf(base);
    if (drag.bend) {
      const p = q[drag.n]; p.c = clamp(p.c + 2 * dV * Math.sign(p.v - q[drag.n + 1].v), -1, 1); write(q); return;
    }
    if (drag.g) {   // worked out from the points at the start each time, so Shift can be pressed or released midway
      const [i, j] = drag.g, z = drag.z, over = ev.shiftKey, g = base.slice(i, j + 1), a = g[0], b = g[g.length - 1], rests = !stay && j === base.length - 1;
      const L = base[i - 1]?.t === a.t, R = base[j + 1]?.t === b.t;   // the other side of a jump goes along
      const t0 = over ? 0 : base[i - (L ? 2 : 1)]?.t ?? 0, t1 = over ? 1 : base[j + (R ? 2 : 1)]?.t ?? 1;
      const free = (rests && !z ? g.slice(0, -1) : g).map((p) => p.v), v0 = Math.min(...free), v1 = Math.max(...free);
      let ft = (t) => t, fv = (v) => v;
      if (z) {
        const [tf, te] = z.x > 0 ? [a.t, b.t] : [b.t, a.t], [vf, ve] = z.y > 0 ? [v0, v1] : [v1, v0];
        if (z.x) ft = stretch(tf, te, te + dT, t0, t1, 0.01);
        if (z.y) fv = stretch(vf, ve, ve + dV, 0, 1, 0.01);
      } else {
        const dt = drag.side ? clamp(dT, t0 - a.t, t1 - b.t) : 0, dv = drag.up ? clamp(dV, -v0, 1 - v1) : 0;
        ft = (t) => t + dt; fv = (v) => v + dv;
      }
      const m = fv(0), k = fv(1) - m, move = (p) => { const n = mapPoint(p, k, m); n.t = clamp(ft(p.t), t0, t1); n.v = clamp(n.v, 0, 1); return n; };
      let p, r;
      if (over) {   // as if copied and pasted there: the curve outside the section stays
        const put = g.map(move); p = put[0]; r = put[put.length - 1]; q = join(base, put, p.t, r.t, 1e-5, 1);
      } else {
        for (let n = i; n <= j; n++) { q[n] = move(base[n]); if (rests && n === j) q[n].v = 0; }
        p = q[i]; r = q[j]; if (L) q[i - 1].t = p.t; if (R) q[j + 1].t = r.t;
      }
      q = tidy(q, stay, [p, r]); write(q); pick(q.indexOf(p), q.indexOf(r)); return;
    }
    const n = drag.i, last = n === base.length - 1; let p = q[n];
    if (ev.shiftKey) { const s = slide(base, n, base[n].t + dT, 1, true); p = s.p; q = s.q; }   // along the curve, whose shape stays
    else {
      if (n && !last) p.t = clamp(base[n].t + dT, base[n - 1].t, base[n + 1].t);
      if (drag.up && (stay || !last)) p.v = clamp(base[n].v + dV, 0, 1);
    }
    q = tidy(q, stay, [p]); write(q); pick(q.indexOf(p));
  };
  cv.onlostpointercapture = (ev) => {
    if (!drag || drag.id !== ev.pointerId) return;
    const d = drag; drag = null;
    if (!d.moved && (d.off || (d.g && !d.keep))) pick(d.g && d.i >= 0 ? d.i : -1);   // a click on the selected point or range
    if (d.moved || d.fresh) o.commit();
  };
  cv.ondblclick = (ev) => {
    const { x, y } = at(ev), i = o.current() ? hit(x, y) : -1; if (i < 1 || i >= o.current().pts.length - 1) return;
    const q = copyOf(o.current().pts); unsplit(q, q[i]); write(q); sel = null; o.commit();
  };
  cv.oncontextmenu = (ev) => {
    ev.preventDefault(); if (!o.current() || drag) return;
    o.focus();
    const { x, y, t } = at(ev), i = hit(x, y), g = group();
    let to = t;
    if (g && (i >= 0 ? inside(i) : boxPart(x, y))) to = o.current().pts[g[0]].t;
    else if (i >= 0) { pick(i); to = o.current().pts[i].t; }
    o.menu(ev, [[sel ? 'Copy' : 'Copy whole curve', copy, false, 'Ctrl+C'], ['Paste here', () => paste(to), !clip, 'Ctrl+V']]);
  };

  // points as the part of the kick's length from the first one, so a shape fits any length
  function copy() {
    if (!o.current()) return false;
    const pts = o.current().pts, g = group(), part = g ? pts.slice(g[0], g[1] + 1) : sel ? [pts[sel.i]] : pts;
    clip = part.map((p) => ({ ...p, t: p.t - part[0].t }));
    o.say(!sel ? 'Copied the whole curve.' : part.length > 1 ? `Copied ${part.length} points.` : 'Copied 1 point.');
    return true;
  }
  function paste(t = sel ? o.current().pts[group()?.[0] ?? sel.i].t : 0) {   // with nothing selected: from the start
    if (!clip || !o.current()) return;
    let put = clip.map((p) => ({ ...p, t: t + p.t })), q = copyOf(o.current().pts), p, r = null;
    if (put[put.length - 1].t > 1) { split(put, 1); put = put.filter((x) => x.t <= 1); }
    const end = put[put.length - 1];
    if (put.length > 1 && end.t > t) { p = put[0]; r = end; q = join(q, put, t, end.t, 1e-5, 1); }
    else { p = split(q, t); p.v = put[0].v; }
    q = tidy(q, hold(), r ? [p, r] : [p]); write(q); pick(q.indexOf(p), r ? q.indexOf(r) : -1); o.commit();
  }

  function remove() {   // the selected points → how many went; the curve's two ends stay
    const r = o.current(); if (!sel || !r) return 0;
    const [i, j] = group() || [sel.i, sel.i], q = copyOf(r.pts), gone = q.filter((_, n) => n >= i && n <= j && n && n < q.length - 1);
    if (!gone.length) { o.say('The first and last points of a curve stay.'); return 0; }
    for (const p of gone) unsplit(q, p);
    write(q); sel = null; o.commit(); return gone.length;
  }

  box.onchange = () => {
    if (!sel || sel.j >= 0 || box.value === '' || pinned(sel.i)) return;
    const q = copyOf(o.current().pts); q[sel.i].v = clamp(+box.value / 100, 0, 1); write(q); o.commit();
  };
  box.onkeydown = (ev) => { if (ev.key === 'Enter') box.blur(); else if (ev.key === 'Escape') { box.value = ''; box.blur(); sel = null; } };
  function placeValue() {
    const p = sel && sel.j < 0 && o.showValue() ? o.current().pts[sel.i] : null;
    if (box.hidden !== !p) box.hidden = !p;
    if (!p) return;
    const x = p.t * width(), y = (1 - p.v) * height(), text = String(+(p.v * 100).toFixed(1));
    const left = Math.round(LEFT + clamp(x - 30, 0, width() - 40)) + 'px', top = Math.round(TOP + (y < height() / 2 ? y + 11 : y - 31)) + 'px';
    if (box.style.left !== left) box.style.left = left;
    if (box.style.top !== top) box.style.top = top;
    box.readOnly = pinned(sel.i);
    if (document.activeElement !== box && box.value !== text) box.value = text;
  }

  function draw(age: number) {
    const r = o.current(); if (!r || !cv.clientWidth) return;
    const w = width(), h = height(), d = Math.min(2, devicePixelRatio || 1), W = Math.round(cv.clientWidth * d), H = Math.round(cv.clientHeight * d), color = o.color();
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const g = cv.getContext('2d');
    g.setTransform(d, 0, 0, d, LEFT * d, TOP * d);
    g.clearRect(-LEFT, -TOP, W / d, H / d);
    g.font = '11px system-ui'; g.fillStyle = '#acb8ca'; g.strokeStyle = '#ffffff21';
    g.beginPath();
    for (let i = 0; i <= 4; i++) {
      const x = w * i / 4, y = h * i / 4;
      g.moveTo(x, 0); g.lineTo(x, h); g.moveTo(0, y); g.lineTo(w, y);
      g.textAlign = 'right'; g.fillText((100 - 25 * i) + '%', -6, y + 4);
      g.textAlign = 'center'; g.fillText(Math.round(r.ms * i / 4) + ' ms', x, h + 16);
    }
    g.stroke();
    o.underlay(g, w, h);
    g.beginPath();
    for (let i = 0; i < r.pts.length - 1; i++) {
      const a = r.pts[i], b = r.pts[i + 1], n = a.c ? 80 : 1;
      for (let j = 0; j <= n; j++) g.lineTo((a.t + (b.t - a.t) * j / n) * w, (1 - (j === n ? b.v : valueAt([a, b], a.t + (b.t - a.t) * j / n))) * h);
    }
    g.strokeStyle = color; g.lineWidth = 2; g.stroke(); g.lineWidth = 1;
    g.lineTo(w, h); g.lineTo(0, h); g.fillStyle = color + '1c'; g.fill();
    const b = rangeBox();
    if (b) {
      g.fillStyle = 'rgba(255,255,255,.1)'; g.fillRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
      g.strokeStyle = 'rgba(255,255,255,.55)'; g.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
    }
    const on = (i) => !!sel && (i === sel.i || inside(i));
    for (const top of [false, true]) r.pts.forEach((p, i) => {   // selected ones on top
      if (on(i) !== top) return;
      g.beginPath(); g.arc(p.t * w, (1 - p.v) * h, top ? 6 : 4.5, 0, 7);
      g.fillStyle = top ? '#fff' : '#10141c'; g.fill(); g.lineWidth = 2; g.strokeStyle = color; g.stroke();
    });
    if (age >= 0 && age < r.ms) {
      const t = age / r.ms;
      g.fillStyle = '#7fe0ff'; g.fillRect(t * w, 0, 1.5, h);
      g.beginPath(); g.arc(t * w, (1 - valueAt(r.pts, t)) * h, 5, 0, 7); g.fill();
    }
    placeValue();
  }
  return { draw, refresh, clear, copy, paste, remove, get single() { return !!sel && sel.j < 0; }, get dragging() { return !!drag; } };
}
