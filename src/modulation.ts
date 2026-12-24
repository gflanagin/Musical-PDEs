import './contour.ts';   // load order: the panel must be complete (see src/main.ts)
// ---------------------------------------------------------------------------
// Modulation: any panel slider can follow the music, an oscillator or the simulation. The button at the end of a
// slider's row opens its list of sources (src/modsource.ts: what they are and how they combine).
// The slider itself is never moved. step() calls apply() once the frame's audio features are known: it writes the
// live values where the sliders keep theirs (slots), and lens.apply() ends the frame with restore(), which puts the
// base values back. So outside a frame everything (presets, MIDI, Studio lanes, exports) sees only base values, lanes
// and MIDI move the base, and kick envelopes act on top of the modulated value.
// Routes are part of the panel settings: captureSettings / applySettings (src/studio.ts) store them as `mod`.
// ---------------------------------------------------------------------------
import { $, clamp } from './config.ts';
import { audio, feat, offline } from './audio.ts';
import { fluid, hooks, prm, sim, spatialIds } from './state.ts';
import { mfg, plate } from './gpu.ts';
import { MAX_ROUTES, MS_MAX, Relative, follow, loadRoutes, newRoute, periods, phaseAt, seedOf, shapes, slots, sources, switchOf, wave } from './modsource.ts';
import type { Route } from './modsource.ts';
import { FR } from './curve.ts';
import type { Levels } from './modcurve.ts';

type Mod = { routes: Route[], lev: number[], seed: number, now: number, off: number };
const mods = new Map<string, Mod>();
const targets = new Map<string, HTMLInputElement>();   // the sliders that can be modulated
for (const e of document.querySelectorAll<HTMLInputElement>('#panel input[type=range][id]')) if (slots.has(e.id) && e.closest('.row')) targets.set(e.id, e);

// ---- per frame ----
let paused = false, clock = 0, held: [any, any, number, number][] = [];
const gauges = Object.fromEntries(Object.keys(sources).filter((k) => sources[k].kind === 'sim').map((k) => [k, new Relative()]));
function measured(id: string) {   // NaN: not available in this mode
  const gs = prm.mode === 'gs', flows = gs || (prm.mode === 'cla' && prm.cstir > 0);
  switch (id) {
    case 'cover': return gs ? sim.cover : NaN;
    case 'contrast': return gs ? sim.bStd : NaN;
    case 'speed': return flows ? fluid.urms : NaN;
    case 'vort': return flows ? fluid.wrms : NaN;
    case 'peak': return prm.mode === 'mfg' && mfg ? mfg.st.mmax : NaN;
    default: {   // ring: log frequency, averaged over the ringing shells
      if (prm.mode !== 'cla') return NaN;
      let s = 0; for (const [i, w] of plate.norm()) s += w * Math.log2(plate.shells[i].f);
      return s;
    }
  }
}
function level(src: string, live: boolean) {
  if (src === 'kick') return (live && feat.kick) || sim.padKick ? 1 : 0;
  if (src === 'onset') return live && feat.onset ? Math.min(1, 0.4 + 0.2 * feat.onset) : 0;
  if (src === 'loud') return feat.loud;
  if (src === 'bright') return feat.brightSlow;
  return feat.env[+src[1]];
}
// What the measurements were while the song played, for the lanes in Studio: kept for this song and mode, FR values a
// second, NaN where it has not played yet. Onsets too: which ones are found depends on the frame rate.
let heard: { song: any, mode: string, at: number, ver: number, levels: Levels } = null;
function record(rel: Record<string, number>) {
  if (!audio.buffer) return;
  if (heard?.song !== audio.buffer || heard.mode !== prm.mode) {
    const n = Math.floor(audio.buffer.duration * FR) + 1;
    heard = { song: audio.buffer, mode: prm.mode, at: -1, ver: (heard?.ver || 0) + 1, levels: Object.fromEntries([...Object.keys(gauges), 'onset'].map((id) => [id, new Float32Array(n).fill(NaN)])) };
  }
  const i = Math.floor(clock * FR), gap = i - heard.at, from = gap > 0 && gap <= FR ? heard.at + 1 : i;   // a slow frame fills the samples it skipped
  for (const id in rel) heard.levels[id].fill(rel[id], from, i + 1);
  heard.levels.onset.fill(0, from, i); heard.levels.onset[i] = Math.max(heard.at === i && heard.levels.onset[i] || 0, level('onset', true));
  heard.at = i; heard.ver++;
}
function restore() {
  for (const [o, k, base, live] of held) if (o[k] === live) o[k] = base;
  held = [];
}
const beat = () => hooks.grid?.() || null;   // the song's beat grid (Studio finds it, or it is set by hand)
function apply(dt: number, live: boolean) {
  restore();
  const running = audio.playing || offline.on;
  clock = running ? audio.time : clock + dt;
  if (!mods.size) return;
  const grid = beat() || { bpm: 120, t0: 0 }, rel: Record<string, number> = {};
  for (const id in gauges) rel[id] = gauges[id].push(measured(id), dt);
  if (running) record(rel);
  for (const [id, m] of mods) {
    const e = targets.get(id), s = slots.get(id), lo = +e.min, hi = +e.max, base = +e.value;
    let sum = 0;
    m.routes.forEach((r, i) => {
      const kind = sources[r.src].kind;
      const x = kind === 'lfo' ? wave(r.shape, phaseAt(r, clock, grid), m.seed + i) : kind === 'sim' ? rel[r.src] : level(r.src, live);
      m.lev[i] = follow(kind, m.lev[i] || 0, x, dt, r.ms);
      if (r.on) sum += r.amt * m.lev[i];
    });
    m.now = paused ? base : clamp(base + (hi - lo) * sum, lo, hi); m.off = m.now - base;
    if (s.offset || !m.off) continue;
    const [o, k] = s.at(), v = s.parse(String(+m.now.toFixed(6)));
    held.push([o, k, o[k], v]); o[k] = v;
  }
}
function reset() { restore(); for (const m of mods.values()) m.lev = []; for (const id in gauges) gauges[id].reset(); clock = 0; }

// ---- routes ----
function setRoutes(id: string, routes: Route[]) {
  if (routes.length) mods.set(id, { routes, lev: [], seed: seedOf(id), now: +targets.get(id).value, off: 0 });
  else mods.delete(id);
}
function save() { return Object.fromEntries([...mods].map(([id, m]) => [id, m.routes.map((r) => ({ ...r }))])); }
function load(d: any) {
  restore(); mods.clear();
  for (const id in d || {}) if (targets.has(id)) setRoutes(id, loadRoutes(d[id]));
  if (cur) render();
  marks(); hooks.modLanes?.();
}
hooks.mod = { apply, restore, reset, save, load, offset: (id: string) => mods.get(id)?.off || 0,
  // for the lanes in Studio (src/studio.ts)
  get ids() { return [...mods.keys()]; }, get: (id: string) => mods.get(id), open: (id: string, b: HTMLElement) => (cur === id && !pop.hidden ? close() : open(id, b)),
  get heard() { return heard?.song === audio.buffer && heard.mode === prm.mode ? heard : null; }, get paused() { return paused; }, name: (id: string) => nameOf(id), recorded: (src: string) => src === 'onset' || sources[src].kind === 'sim',
  get bands() { return spatialIds.some((id) => mods.has(id)); } };

// ---- the button in each row, and the live marks ----
const ICON = '<svg viewBox="0 0 14 10" aria-hidden="true"><path d="M1 5C2.5-.5 4.500-.5 7 5s4.500 5.500 6 0" fill="none" stroke="currentColor" stroke-width="1.600" stroke-linecap="round"/></svg>';
const nameOf = (id: string) => {
  const e = targets.get(id), l = e.labels?.[0];
  return (e.getAttribute('aria-label') || l?.firstChild?.textContent || id).trim();
};
const buttons = new Map<string, HTMLButtonElement>();
function button(id: () => string) {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'modBtn'; b.innerHTML = ICON;
  b.setAttribute('aria-haspopup', 'dialog');
  b.onclick = (ev) => { ev.stopPropagation(); cur === id() && !pop.hidden ? close() : open(id(), b); };
  return b;
}
for (const [id, e] of targets) {
  const row = e.closest('.row'), b = button(() => id);
  b.title = 'Modulate: let the music, an oscillator or the simulation move this slider';
  b.setAttribute('aria-label', 'Modulate ' + nameOf(id));
  row.classList.add('modRow'); row.append(b); buttons.set(id, b);
}
// the live faders stand in for sliders: they show the same mark and open the same list
const faders = [...document.querySelectorAll<HTMLElement>('#liveSlots > div')].map((cell) => {
  const pick = cell.querySelector('select'), fader = cell.querySelector('input'), b = button(() => pick.value);
  b.title = 'Modulate this slider'; b.setAttribute('aria-label', 'Modulate this fader');
  cell.append(b);
  return { pick, fader, b };
});
const MARKED = new Set<HTMLElement>();
function mark(e: HTMLInputElement, m?: Mod) {
  const on = !!m && !paused && m.routes.some((r) => r.on);
  if (on) { e.style.setProperty('--m', (100 * (m.now - +e.min) / (+e.max - +e.min || 1)).toFixed(1) + '%'); if (!MARKED.has(e)) { MARKED.add(e); e.classList.add('modded'); } }
  else if (MARKED.delete(e)) e.classList.remove('modded');
}
function marks() {
  for (const [id, e] of targets) { const m = mods.get(id); mark(e, m); buttons.get(id).classList.toggle('on', !!m); }
  for (const f of faders) { const id = f.pick.value, m = mods.get(id); mark(f.fader, m); f.b.classList.toggle('on', !!m); f.b.hidden = !targets.has(id); }
}

// ---- the list of sources ----
const pop = $('modPop') as HTMLElement;
let cur = '', from: HTMLElement = null;
const opts = (list: [string, string][], v: string) => list.map(([k, n]) => `<option value="${k}"${k === v ? ' selected' : ''}>${n}</option>`).join('');
const srcOpts = (v: string) => [...new Set(Object.values(sources).map((s) => s.group))].map((g) =>
  `<optgroup label="${g}">${opts(Object.entries(sources).filter(([, s]) => s.group === g).map(([k, s]) => [k, s.name]), v)}</optgroup>`).join('');
const isZoom = (id: string) => slots.get(id).parse('1') === 2;   // zoom sliders hold log₂ of the zoom
const digits = (id: string) => Math.max(0, (targets.get(id).step.split('.')[1] || '').length);
const show = (id: string, v: number) => (isZoom(id) ? (2 ** v).toFixed(2) + '×' : v.toFixed(digits(id))).replace('-', '−');
function showAmt(id: string, amt: number) {
  const e = targets.get(id), d = amt * (+e.max - +e.min);
  return isZoom(id) ? '×' + (2 ** d).toFixed(2) : (d < 0 ? '−' : '+') + Math.abs(d).toFixed(Math.max(digits(id), Math.abs(+e.max - +e.min) < 20 ? 2 : 0));
}
const showMs = (v: number) => (v >= 1000 ? (v / 1000).toFixed(2) + ' s' : Math.round(v) + ' ms');
function render() {
  const m = mods.get(cur), rs = m?.routes || [], others = [...mods.keys()].filter((id) => id !== cur);
  pop.innerHTML = `<div class="mpHead"><b></b><span class="mpNow"></span><button type="button" data-a="close" aria-label="Close">×</button></div>` +
    rs.map((r, i) => {
      const s = sources[r.src], lfo = s.kind === 'lfo';
      return `<fieldset data-i="${i}" class="${r.on ? '' : 'off'}"><div class="mpSrc"><input type="checkbox" data-f="on" aria-label="Use this source"${r.on ? ' checked' : ''}>` +
        `<select data-f="src" aria-label="Source">${srcOpts(r.src)}</select><button type="button" data-a="del" aria-label="Remove this source" title="Remove">×</button></div>` +
        `<div class="mpLev" aria-hidden="true"><i></i></div><p>${s.hint}</p>` +
        `<label><span>Amount</span><input type="range" data-f="amt" min="-1" max="1" step="0.01" value="${r.amt}"><output>${showAmt(cur, r.amt)}</output></label>` +
        (lfo ? `<div class="mpOsc"><select data-f="shape" aria-label="Shape">${opts(Object.entries(shapes).map(([k, x]) => [k, x.name]), r.shape)}</select>` +
          `<select data-f="per" aria-label="Length of one cycle">${['beat', 's'].map((u) => `<optgroup label="${u === 's' ? 'Seconds' : 'With the beat'}">` +
            opts(periods.filter((p) => p[1] === u).map(([n, , t]) => [n + u, t]), r.per + r.unit) + '</optgroup>').join('')}</select></div>`
          : `<label><span>${s.kind === 'hit' ? 'Fade' : 'Smoothing'}</span><input type="range" data-f="ms" min="0" max="1" step="0.01" value="${Math.sqrt(r.ms / MS_MAX)}"><output>${showMs(r.ms)}</output></label>`) +
        `</fieldset>`;
    }).join('') +
    (rs.length < MAX_ROUTES ? `<button type="button" class="mpAdd" data-a="add">+ Add ${rs.length ? 'another ' : 'a '}source</button>` : '') +
    (rs.length && audio.buffer ? '<button type="button" class="mpAdd" data-a="lane">Show its lane in Studio</button>' : '') +
    (rs.some((r) => r.src === 'lfo' && r.unit === 'beat') ? '<p class="mpBeat"></p>' : '') +
    (mods.size ? `<div class="mpAll"><label><input type="checkbox" data-f="paused"${paused ? ' checked' : ''}> Pause all modulation</label>` +
      (others.length ? '<span>Also modulated:</span>' + others.map((id) => `<button type="button" data-go="${id}"></button>`).join('') : '') + '</div>' : '');
  pop.querySelector('b').textContent = nameOf(cur);
  pop.setAttribute('aria-label', 'Modulation of ' + nameOf(cur));
  for (const b of pop.querySelectorAll<HTMLElement>('[data-go]')) b.textContent = nameOf(b.dataset.go);
  live(); place();
}
let said = '';
function live() {   // the moving parts
  if (!cur) return;
  const m = mods.get(cur), e = targets.get(cur), now = pop.querySelector('.mpNow');
  now.textContent = m ? `${show(cur, +e.value)} → ${show(cur, m.now)}` : show(cur, +e.value);
  pop.querySelectorAll<HTMLElement>('.mpLev i').forEach((bar, i) => {
    const v = m?.lev[i] || 0, r = m?.routes[i]; if (!r) return;
    const both = sources[r.src].kind === 'sim' || (r.src === 'lfo' && shapes[r.shape].both);
    bar.style.left = (both ? 50 + 50 * Math.min(0, v) : 0) + '%'; bar.style.width = (both ? 50 : 100) * Math.abs(v) + '%';
  });
  const p = pop.querySelector('.mpBeat'), g = beat();
  said = g ? `Beat: ${g.bpm.toFixed(1)} BPM, from the song. Studio can correct it.` : 'No beat known, so it runs at 120 BPM.';
  if (p && p.textContent !== said) p.textContent = said;
}
function place() {
  if (!from?.isConnected) return;
  const r = (from.closest('.row, #liveSlots > div') || from).getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
  const left = r.left - w - 24 >= 6 ? r.left - w - 24 : r.right + 12 + w <= innerWidth - 6 ? r.right + 12 : clamp(r.left, 6, Math.max(6, innerWidth - w - 6));
  const beside = left + w <= r.left || left >= r.right;
  const top = beside ? r.top - 12 : r.bottom + h + 6 <= innerHeight ? r.bottom + 4 : r.top - h - 4;
  const floor = document.body.classList.contains('contour') ? $('bar').getBoundingClientRect().top : innerHeight;   // keep the player clear
  pop.style.left = left + 'px'; pop.style.top = clamp(top, 6, Math.max(6, floor - h - 6)) + 'px';
}
function open(id: string, b: HTMLElement) {
  close(); if (!targets.has(id)) return;
  cur = id; from = b; pop.hidden = false; b.setAttribute('aria-expanded', 'true'); render();
}
function close() {
  if (!cur) return;
  const back = pop.contains(document.activeElement);
  cur = ''; pop.hidden = true; from?.removeAttribute('aria-expanded');
  if (back) from?.focus();
}
function add(id: string) {
  const rs = mods.get(id)?.routes || [];
  // a lens effect that is switched off would not show the change: switch it on, as moving its live fader does
  const sw = $(switchOf(id)); if (!rs.length && sw?.type === 'checkbox' && !sw.checked) sw.click();
  setRoutes(id, [...rs, newRoute(rs.length || !audio.playing && !audio.buffer ? 'lfo' : 'b1')]);
}
pop.addEventListener('click', (ev) => {
  const b = (ev.target as HTMLElement).closest('button'); if (!b) return;
  const i = +(b.closest('fieldset') as HTMLElement)?.dataset.i;
  if (b.dataset.go) { cur = b.dataset.go; render(); return; }
  if (b.dataset.a === 'close') { close(); return; }
  if (b.dataset.a === 'lane') { const id = cur; close(); hooks.showModLane(id); return; }
  if (b.dataset.a === 'add') add(cur);
  else setRoutes(cur, mods.get(cur).routes.filter((_, j) => j !== i));
  hooks.modLanes?.();
  render(); marks();
  (pop.querySelector(b.dataset.a === 'add' ? 'fieldset:last-of-type [data-f=src]' : '.mpAdd') as HTMLElement)?.focus();
});
pop.addEventListener('input', (ev) => {
  const e = ev.target as HTMLInputElement, f = e.dataset.f, i = +(e.closest('fieldset') as HTMLElement)?.dataset.i;
  if (f === 'paused') { paused = e.checked; marks(); return; }
  const m = mods.get(cur), r = m?.routes[i]; if (!r) return;
  if (f === 'on') { r.on = e.checked; e.closest('fieldset').classList.toggle('off', !r.on); marks(); }
  else if (f === 'amt') { r.amt = +e.value; e.nextElementSibling.textContent = showAmt(cur, r.amt); }
  else if (f === 'ms') { r.ms = Math.round(MS_MAX * (+e.value) ** 2); e.nextElementSibling.textContent = showMs(r.ms); }
  else if (f === 'shape') r.shape = e.value;
  else if (f === 'per') { const p = periods.find(([n, u]) => n + u === e.value); r.per = p[0]; r.unit = p[1]; render(); (pop.querySelector(`[data-i="${i}"] [data-f=per]`) as HTMLElement).focus(); }
  else if (f === 'src') {
    const kind = sources[r.src].kind; r.src = e.value; m.lev[i] = 0;
    if (sources[r.src].kind !== kind) r.ms = newRoute(r.src).ms;
    render(); (pop.querySelector(`[data-i="${i}"] [data-f=src]`) as HTMLElement).focus();
  }
});
pop.addEventListener('dblclick', (ev) => {   // back to no effect
  const e = ev.target as HTMLInputElement; if (e.dataset.f !== 'amt') return;
  e.value = '0'; e.dispatchEvent(new Event('input', { bubbles: true }));
});
pop.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') close(); ev.stopPropagation(); });   // letters pick from a list here; they are not shortcuts
addEventListener('keydown', (ev) => { if (ev.key === 'Escape') close(); });
addEventListener('pointerdown', (ev) => { const t = ev.target as HTMLElement; if (cur && !t.closest('#modPop, .modBtn, #panel, #liveSlots, #studio .st-mod')) close(); }, true);
new MutationObserver(() => { if (cur && !from.offsetParent) close(); }).observe(document.body, { attributes: true, attributeFilter: ['class'] });
$('panel').addEventListener('scroll', () => { if (cur) place(); }, true);
addEventListener('resize', () => { if (cur) place(); });

let tick = 0;
function frame() {
  if (++tick % 2 === 0 && (mods.size || MARKED.size || cur)) { marks(); live(); }
  requestAnimationFrame(frame);
}
marks(); requestAnimationFrame(frame);
window.__viz.mod = { ...hooks.mod, get mods() { return mods; }, targets, open, close, get paused() { return paused; } };
