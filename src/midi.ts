// MIDI controller mapping: pure logic, no DOM (Web MIDI glue, guided setup and the panel live in
// src/midiui.ts). docs/DESIGN.md §9.
//
// A *binding* ties one physical control (device + channel + CC / note number) to a *target* (a panel
// control id such as "stir" or "g0", or a special action such as "swirlA", "kick", "page:next").
// Bindings live on *pages* of a *zone*. A zone is a name ("Deck A", or "device|channel" for plain learn);
// each zone has its own current page, and a page button switches only its own zone. Zones are not tied
// to MIDI channels: on many controllers a deck's jog is on one channel and its EQ knobs on the mixer's,
// and the guided setup still puts both in "Deck A". A binding with page −1 is active on every page.
//
// Control kinds: 'abs' (knob / fader / pitch bend, 0..1), 'rel' (endless encoder or jog), 'btn' (note
// on/off, or a CC that goes ≥ 64 then 0). Relative encodings: 'twos' (1..63 forward, 127..65 back),
// 'offset' (64 = still), 'sign' (bit 6 = sign), and two absolute-but-endless ones that are differenced
// with wrap-around: 'wrap' (7-bit position, e.g. a platter position that wraps 127 → 0) and 'wrap14'
// (14-bit position from an MSB/LSB pair or pitch bend, as on motorized platters; 64 units = 1 tick).
// Soft takeover ("pickup"): after a page switch, or after the target was changed by something else,
// an absolute knob does nothing until it reaches (or crosses) the target's current value.

export function midiParse(d) {
  const st = d[0] & 0xf0, ch = (d[0] & 0x0f) + 1;
  if (st === 0xb0) return { type: 'cc', ch, num: d[1], raw: d[2], v: d[2] / 127 };
  if (st === 0x90 || st === 0x80) { const raw = st === 0x90 ? d[2] : 0; return { type: 'note', ch, num: d[1], raw, v: raw / 127, on: raw > 0 }; }
  if (st === 0xe0) { const raw = d[1] | (d[2] << 7); return { type: 'pb', ch, num: 0, raw, v: raw / 16383 }; }
  return null;   // clock, sysex, aftertouch, program change: ignored
}
export const midiKey = (dev, m) => `${dev}|${m.type}${m.ch}:${m.num}`;
export const midiZone = (dev, ch) => `${dev}|${ch}`;
export const midiDev = (key) => key.slice(0, key.lastIndexOf('|'));
export const midiPartner = (key, num) => key.replace(/:\d+$/, ':' + num);
export const midiKeyLabel = (key) => { const [, t, ch, n] = key.match(/\|(cc|note|pb)(\d+):(\d+)$/) || []; return t ? `ch${ch} ${t === 'cc' ? 'CC' : t === 'note' ? 'note' : 'bend'}${t === 'pb' ? '' : ' ' + n}` : key; };

// relative encoders: ticks from one CC value
export function midiRel(raw, enc) {
  if (enc === 'offset') return raw - 64;
  if (enc === 'sign') return raw & 64 ? -(raw & 63) : raw;
  return raw < 64 ? raw : raw - 128;                         // 'twos'
}
export const midiWrap = (d, n) => ((d % n) + n + n / 2) % n - n / 2;   // shortest signed difference mod n

// Learn: given the messages received since a target was picked, decide which control the user moved
// and what kind it is, or return null to keep listening. want: 'btn' | 'cont' | 'jog' | 'any'.
// Absolute knobs send each value once, so repeated values in a narrow window mean a relative encoder.
// A 14-bit knob sends its MSB on CC n (repeating while the LSB moves) and the LSB on CC n+32: that pair
// is bound on the MSB with hires = true. For 'jog', anything absolute-looking is an endless position
// ('wrap' / 'wrap14'): a jog has no ends.
export function midiClassify(S, want) {
  const by = new Map();
  for (const s of S) { if (!by.has(s.key)) by.set(s.key, []); by.get(s.key).push(s.m); }
  if (want === 'btn' || want === 'any') for (const [key, ms] of by) {
    if (ms[0].type === 'note' && ms.some((x) => x.on)) return { key, kind: 'btn' };
    if (ms[0].type === 'cc' && ms.length === 2 && ms[0].raw >= (want === 'btn' ? 64 : 127) && ms[1].raw === 0) return { key, kind: 'btn' };   // press + release
  }
  if (want === 'btn') return null;
  const jog = want === 'jog';
  for (const [key, ms] of by) {
    const m0 = ms[0];
    if (m0.type === 'note') continue;
    if (m0.type === 'pb') { if (ms.length >= 3) return jog ? { key, kind: 'rel', enc: 'wrap14' } : { key, kind: 'abs' }; continue; }
    if (m0.num >= 32 && m0.num < 64 && by.has(midiPartner(key, m0.num - 32))) continue;   // LSB half of a 14-bit pair
    if (ms.length < 4) continue;
    if (m0.num < 32 && by.has(midiPartner(key, m0.num + 32))) return jog ? { key, kind: 'rel', enc: 'wrap14', hires: true } : { key, kind: 'abs', hires: true };
    const r = ms.slice(-8).map((x) => x.raw), rep = new Set(r).size < r.length;
    const all = (f) => r.every(f);
    if (rep && all((v) => v >= 49 && v <= 79 && v !== 64)) return { key, kind: 'rel', enc: 'offset' };
    if (rep && all((v) => (v >= 1 && v <= 15) || v >= 113)) return { key, kind: 'rel', enc: 'twos' };
    if (rep && all((v) => (v >= 1 && v <= 15) || (v >= 65 && v <= 79))) return { key, kind: 'rel', enc: 'sign' };
    return jog ? { key, kind: 'rel', enc: 'wrap' } : { key, kind: 'abs' };
  }
  return null;
}

export class MidiMap {
  declare binds: any;
  declare pages: any;
  declare pickup: any;
  declare present: Set<any>;
  declare roles: any;
  declare rt: Map<any, any>;
  declare zonePage: any;
  constructor(o: any = {}) {
    this.pages = (o.pages && o.pages.length ? o.pages : ['Bands', 'Flow', 'Reaction', 'View']).slice(0, 8);
    this.binds = (o.binds || []).map((b) => ({ ...b }));
    this.pickup = o.pickup ?? true;
    this.roles = o.roles || null;   // guided setup: role → control, kept so the layout can be rebuilt
    this.zonePage = {};             // zone → current page index (not saved: every zone starts on page 1)
    this.rt = new Map();            // binding → runtime state (pickup, button edge, 14-bit halves, last position)
    this.present = new Set();       // connected device names (set by the glue)
  }
  static fromJSON(j) { return j && j.v === 1 ? new MidiMap(j) : null; }
  toJSON() { return { v: 1, pages: this.pages, pickup: this.pickup, roles: this.roles, binds: this.binds.map(({ key, zone, page, target, kind, enc, hires }) => ({ key, zone, page, target, kind, enc, hires })) }; }

  page(zone) { return Math.min(this.zonePage[zone] || 0, this.pages.length - 1); }
  setPage(zone, p) {
    const n = this.pages.length; p = ((p % n) + n) % n;
    this.zonePage[zone] = p;
    for (const b of this.binds) if (b.zone === zone && b.kind === 'abs') this.rt.delete(b);   // knobs must be picked up again
    return p;
  }
  // one binding per control per page; a binding on every page (page −1) owns its control
  bind(b) {
    const all = b.page === -1;
    this.binds = this.binds.filter((x) => !(x.key === b.key && (all || x.page === -1 || x.page === b.page)));
    this.binds.push(b); return b;
  }
  unbind(b) { this.binds = this.binds.filter((x) => x !== b); this.rt.delete(b); }
  zones() { return [...new Set(this.binds.map((b) => b.zone))]; }
  matches(b, key) { return midiMatch(b.key, key, this.present); }

  // Route one parsed message. io: get(target) → 0..1 | null, set(target, v) → value actually set (0..1),
  // nudge(target, ticks), press(target), release(target), page(zone, index). Returns the bindings hit.
  // pickup: false for a source whose knobs may jump (a DAW's automation).
  handle(dev, m, io, pickup = this.pickup) {
    const on = (b) => b.page === -1 || b.page === this.page(b.zone);
    const { hits, lsb } = midiHits(this.binds, (b) => b, dev, m, this.present, on);
    for (const b of hits) {
      const rt = this.rt.get(b) || midiState(); this.rt.set(b, rt);
      const dec = midiDecode(b, m, lsb, rt); if (!dec) continue;
      if (b.kind === 'btn') {
        if (dec.press) {
          if (b.target.startsWith('page:')) {
            const a = b.target.slice(5), cur = this.page(b.zone);
            io.page(b.zone, this.setPage(b.zone, a === 'next' ? cur + 1 : a === 'prev' ? cur - 1 : +a));
          } else io.press(b.target);
        } else if (dec.release && !b.target.startsWith('page:')) io.release(b.target);
      } else if (dec.d !== undefined) { if (dec.d) io.nudge(b.target, dec.d); }
      else if (midiPickup(rt, dec.v, pickup ? io.get(b.target) : null)) rt.sent = io.set(b.target, dec.v);
    }
    return hits;
  }
}

// ---- shared decoding ----
// a control matches its own key, or the same channel/number on another port when its own device isn't
// connected (Windows renames ports: "DDJ-400" → "2- DDJ-400"; a map made on one unit works on another)
export function midiMatch(ckey, key, present) {
  if (ckey === key) return true;
  return ckey.endsWith(key.slice(key.lastIndexOf('|'))) && !present.has(midiDev(ckey));
}
// the items of list (ctl(item) = its control {key, hires}) a message is for; a CC 32–63 that matches
// nothing may be the LSB of a 14-bit control on CC n−32 (then lsb = its value)
export function midiHits(list, ctl, dev, m, present, filter: (x: any) => boolean = () => true) {
  const key = midiKey(dev, m);
  let hits = list.filter((x) => midiMatch(ctl(x).key, key, present) && filter(x)), lsb = null;
  if (!hits.length && m.type === 'cc' && m.num >= 32 && m.num < 64) {
    const mk = midiPartner(key, m.num - 32);
    hits = list.filter((x) => ctl(x).hires && midiMatch(ctl(x).key, mk, present) && filter(x));
    lsb = m.raw;
  }
  return { hits, lsb };
}
export const midiState = () => ({ caught: false, last: null, sent: null, down: false, msb: 0, lsb: 0, prev: null });
// one message → { press, release, down } (button) | { d } (ticks) | { v } (0..1) | null (nothing to do)
export function midiDecode(c, m, lsb, rt): any {
  if (c.kind === 'btn') {
    if (lsb !== null) return null;
    const down = m.type === 'note' ? m.on : m.raw >= 64, r = { down, press: down && !rt.down, release: !down && rt.down };
    rt.down = down; return r;
  }
  if (c.kind === 'rel') {
    let d;
    if (c.enc === 'wrap14') {
      let p;
      if (m.type === 'pb') p = m.raw; else { if (lsb === null) rt.msb = m.raw; else rt.lsb = lsb; p = rt.msb * 128 + rt.lsb; }
      d = rt.prev === null ? 0 : midiWrap(p - rt.prev, 16384) / 64; rt.prev = p;   // MSB-then-LSB transients cancel in the sum
    } else if (lsb !== null) return null;                                           // LSB only matters to wrap14
    else if (c.enc === 'wrap') { d = rt.prev === null ? 0 : midiWrap(m.raw - rt.prev, 128); rt.prev = m.raw; }
    else d = midiRel(m.raw, c.enc);
    return { d };
  }
  let v = m.v;
  if (c.hires) { if (lsb === null) rt.msb = m.raw; else rt.lsb = lsb; v = (rt.msb * 128 + rt.lsb) / 16383; }
  else if (lsb !== null) return null;
  return { v };
}
// soft takeover: should knob value v be applied to a target now at cur (null = no pickup)? Caller sets
// st.sent to the value actually set. Released when the target moved by other means since.
export function midiPickup(st, v, cur) {
  if (cur === null || cur === undefined) { st.caught = true; return true; }
  if (st.caught && st.sent !== null && Math.abs(cur - st.sent) > 0.02) st.caught = false;
  if (!st.caught && (Math.abs(v - cur) <= 0.03 || (st.last !== null && (st.last - cur) * (v - cur) <= 0))) st.caught = true;
  st.last = v; return st.caught;
}

// ---------------------------------------------------------------------------
// Performance engine: what each physical role does (roles come from the guided setup: 'A.eqHi' → control).
// Each deck is in Music mode (the visualizer ignores it, except its jog still swirls) or Visualizer mode,
// toggled by its mode button. One deck on Visualizer → the one-deck layout on that deck; both → the
// two-deck layout (deck A: flow and view, deck B: bands; crossfader morphs between the two decks' last
// presets). Targets are panel control ids; 'pair:i' = bands 2i, 2i+1 scaled together; 'swirlA/B',
// 'touchA/B' = jogs; 'drive' = the drive slider; 'fkToggle' = (F, k) set by music ⇄ manually.
// Each entry: targets for the EQ hi / mid / lo knobs per mode (gs: stirred, mfg: aggregation, cla: Chladni plate).
export const PERF_MAIN = { name: 'Main', gs: { hi: 'stir', mid: 'flow', lo: 'rLo' }, mfg: { hi: 'mtau', mid: 'mon', lo: 'meps' }, cla: { hi: 'ckap', mid: 'cchi', lo: 'cgam' } };
export const PERF_VIEW = { name: 'View', gs: { hi: 'zoom', mid: 'cmap-sel', lo: 'view-sel' }, mfg: { hi: 'mzoom', mid: 'mcmap-sel', lo: 'mview' }, cla: { hi: 'czoom', mid: 'ccmap-sel', lo: 'csb' } };
export const PERF_TUNE = { gs: 'tune', mfg: 'mtune', cla: 'ctune' };   // which hold-to-tune set a toggle uses in each mode
export const PERF_ZOOM = { gs: 'zoom', mfg: 'mzoom', cla: 'czoom' };
export const PERF_BANDS = [
  { name: 'Bands: pairs', gs: { hi: 'pair:2', mid: 'pair:1', lo: 'pair:0' } },
  { name: 'Bands: low 3', gs: { hi: 'g2', mid: 'g1', lo: 'g0' } },
  { name: 'Bands: high 3', gs: { hi: 'g5', mid: 'g4', lo: 'g3' } },
];
export const PERF = {
  ONE: [PERF_MAIN, ...PERF_BANDS, PERF_VIEW],
  A2: [PERF_MAIN, PERF_VIEW],
  B2: PERF_BANDS,
  // toggle buttons 1–5: tap = on/off; hold + turn the EQ knobs = tune that option
  TOG: [
    { gs: 'flowPulse', tune: { hi: 'stirHi', mid: 'flowHi' }, mfg: 'mpulse', cla: 'cjump', ctune: { hi: 'cknock', mid: 'cstir', lo: 'cfs' } },
    { gs: 'pulse', tune: { hi: 'rHi' }, mfg: 'mwaves', mtune: { hi: 'mwpush', lo: 'mwspeed' }, cla: 'cvib' },
    { gs: 'waves', tune: { hi: 'beta', mid: 'alphaMax', lo: 'wspeed' }, mfg: 'mcap', mtune: { hi: 'mlam2' } },
    { gs: 'guard' },
    { gs: 'btop', tune: { hi: 'btopk' }, mfg: 'mcomp', mtune: { hi: 'mtopk' } },
  ],
  TOG_B2: ['showWaves', 'splats', 'fkToggle', 'reseed', 'cmap-sel'],   // deck B in the two-deck layout: tap only
  HOLD_SAVE: 1.0,   // s: holding a pad this long saves a preset instead of recalling it
};

export class MidiPerform {
  declare dec: Map<any, any>;
  declare end: any;
  declare hold: any;
  declare io: any;
  declare list: any;
  declare mode: any;
  declare padT: any;
  declare pg: any;
  declare pickup: boolean;
  declare pk: Map<any, any>;
  declare present: any;
  declare roles: any;
  declare xf: number;
  // io: get, set, nudge, press, release (as for MidiMap) + mode() → 'gs' | 'mfg' | 'cla', now() → s, hud(text),
  // save(slot), recall(slot, glide), morph(slotA, slotB, x, glide), has(slot), changed()
  constructor(roles, io, present = new Set()) {
    this.roles = roles || {}; this.io = io; this.present = present; this.pickup = true;
    this.mode = { A: 'music', B: 'music' }; this.pg = { A: 0, B: 0 }; this.hold = { A: null, B: null };
    this.dec = new Map(); this.pk = new Map(); this.padT = {}; this.end = { A: null, B: null }; this.xf = 0.5;
    this.list = Object.entries(this.roles).map(([role, c]) => ({ role, c }));
  }
  vis(d) { return this.mode[d] === 'vis'; }
  two() { return this.vis('A') && this.vis('B'); }
  layout(d) { return this.two() ? (d === 'A' ? 'A2' : 'B2') : 'ONE'; }
  pages(d) { return PERF[this.layout(d)]; }
  pageName(d) { return this.vis(d) ? this.pages(d)[this.pg[d]].name : 'Music'; }
  clearPk(d?) { for (const k of [...this.pk.keys()]) if (!d || k.startsWith(d + '.')) this.pk.delete(k); }
  setMode(d, vis) {
    this.mode[d] = vis ? 'vis' : 'music';
    this.pg = { A: 0, B: 0 }; this.hold = { A: null, B: null }; this.clearPk();   // the layout may have changed for both decks
    if (!this.two()) this.end = { A: null, B: null };
    this.io.hud(`Deck ${d}: ${vis ? 'visualizer' : 'music'}` + (this.two() ? ' (two-deck layout)' : ''));
    this.io.changed();
  }
  // What deck d's mapped controls do right now, for the VJ panel (src/vj.ts). Knobs carry their pickup
  // state: caught true (moves the target), false (waiting: knob = where the knob is, 0..1), null (not
  // touched since the last page switch / hold, so where it sits is unknown). Relative encoders and the
  // drive fader have no pickup. Unmapped roles are left out.
  view(d) {
    const md = PERF_TUNE[this.io.mode()] ? this.io.mode() : 'gs', gs = md === 'gs', R = (r) => this.roles[d + '.' + r];
    const v: any = { deck: d, vis: this.vis(d), mapped: Object.keys(this.roles).some((k) => k[0] === d) };
    if (!v.vis) return v;
    const L = this.layout(d), P = this.pages(d), h = this.hold[d];
    const knob = (r, t, tag = '') => {
      const c = R(r); if (!c) return null;
      const o = { role: r, target: t || null, caught: true, knob: null };
      if (!t || c.kind !== 'abs' || !this.pickup || t === 'drive') return o;
      const st = this.pk.get(d + '.' + r + tag + '|' + t);
      if (!st) { o.caught = null; return o; }
      o.caught = st.caught; o.knob = st.last;
      const cur = this.io.get(t);   // moved by the mouse / a preset since: the next turn needs pickup again
      if (o.caught && st.sent !== null && cur !== null && Math.abs(cur - st.sent) > 0.02) o.caught = false;
      return o;
    };
    const T = h ? PERF.TOG[h.i] : null, tune = T ? T[PERF_TUNE[md]] || {} : null, pg = P[this.pg[d]][md] || {};
    v.layout = L; v.pages = P.map((p) => p.name); v.page = this.pg[d]; v.hold = h ? h.i : null;
    v.knobs = [['eqHi', 'hi'], ['eqMid', 'mid'], ['eqLo', 'lo']].map(([r, s]) => knob(r, (tune || pg)[s], h ? '#' + h.i : '')).filter(Boolean);
    v.extra = [knob('trim', L !== 'B2' && gs ? 'kap' : null), knob('filter', L !== 'B2' ? 'swirl' : null),
      knob('pitch', L === 'B2' ? PERF_ZOOM[md] : 'drive')].filter((k) => k && k.target);
    v.toggles = [1, 2, 3, 4, 5].filter((i) => R('t' + i)).map((i) => {
      if (L === 'B2') return { i: i - 1, target: PERF.TOG_B2[i - 1], tune: false };
      const X = PERF.TOG[i - 1], t = X[md];
      return { i: i - 1, target: t || null, tune: !!X[PERF_TUNE[md]] };
    });
    v.pads = [1, 2, 3, 4, 5, 6, 7, 8].filter((i) => R('p' + i)).map((i) => (L === 'B2' ? 8 : 0) + i - 1);
    return v;
  }
  // the crossfader in the two-deck layout: its position and the preset at each end (null if not picked)
  xfView() { return this.two() && this.roles['M.xfade'] ? { x: this.xf, a: this.end.A, b: this.end.B } : null; }
  handle(dev, m) {
    const { hits, lsb } = midiHits(this.list, (x) => x.c, dev, m, this.present);
    for (const { role, c } of hits) {
      const st = this.dec.get(role) || midiState(); this.dec.set(role, st);
      const dec = midiDecode(c, m, lsb, st);
      if (dec) this.act(role, dec);
    }
    return hits.length > 0;
  }
  // a knob or encoder on a target, with pickup per (role, target)
  cont(role, t, dec) {
    if (!t) return;
    if (dec.d !== undefined) { if (dec.d) this.io.nudge(t, dec.d); return; }
    const k = role + '|' + t, st = this.pk.get(k) || midiState(); this.pk.set(k, st);
    if (midiPickup(st, dec.v, this.pickup ? this.io.get(t) : null)) st.sent = this.io.set(t, dec.v);
  }
  act(role, dec) {
    const io = this.io, d = role[0], r = role.slice(2), md = PERF_TUNE[io.mode()] ? io.mode() : 'gs', gs = md === 'gs';
    if (r === 'jog') { if (dec.d !== undefined) { if (dec.d) io.nudge('swirl' + d, dec.d); } else io.set('swirl' + d, dec.v); return; }   // swirls on Music decks too
    if (r === 'touch') { if (dec.press) io.press('touch' + d); if (dec.release) io.release('touch' + d); return; }
    if (r === 'mode') { if (dec.press) this.setMode(d, !this.vis(d)); return; }
    if (r === 'xfade') { if (dec.v !== undefined) this.xfade(dec.v); return; }
    if (!this.vis(d)) return;                                   // Music deck: the DJ software's
    const L = this.layout(d);
    if (r === 'page') {
      if (dec.press) this.setPage(d, this.pg[d] + 1);
      return;
    }
    if (r === 'eqHi' || r === 'eqMid' || r === 'eqLo') {
      const slot = r.slice(2).toLowerCase(), h = this.hold[d];
      let t;
      if (h) { const T = PERF.TOG[h.i], tune = T[PERF_TUNE[md]]; t = tune && tune[slot]; if (t) h.moved = true; }
      else { const P = this.pages(d)[this.pg[d]]; t = (P[md] || {})[slot]; }
      this.cont(role + (h ? '#' + h.i : ''), t, dec); return;
    }
    if (r === 'trim') { if (L !== 'B2' && gs) this.cont(role, 'kap', dec); return; }
    if (r === 'filter') { if (L !== 'B2') this.cont(role, 'swirl', dec); return; }
    if (r === 'pitch') {
      if (L === 'B2') { this.cont(role, PERF_ZOOM[md], dec); return; }
      // drive: 0 at the pitch fader's centre detent, 1 at either end (2% dead zone)
      if (dec.v !== undefined) io.set('drive', Math.max(0, Math.abs(dec.v - 0.5) * 2 - 0.02) / 0.98);
      return;
    }
    if (/^t[1-5]$/.test(r)) {
      const i = +r[1] - 1;
      if (L === 'B2') { if (dec.press) this.tap(d, i); return; }
      if (dec.press) { this.hold[d] = { i, moved: false }; this.clearPk(d); }
      else if (dec.release) {
        const h = this.hold[d]; this.hold[d] = null; this.clearPk(d);
        if (h && h.i === i && !h.moved) this.tap(d, i);   // tap toggles; hold-and-turn only tunes
      }
      return;
    }
    if (/^p[1-8]$/.test(r)) {
      if (dec.press) { this.padT[role] = io.now(); return; }
      if (!dec.release || this.padT[role] == null) return;
      const held = io.now() - this.padT[role]; this.padT[role] = null;
      this.pad(d, +r[1] - 1, held >= PERF.HOLD_SAVE);
    }
  }
  // Deck actions, shared by the controller and the mouse (VJ panel). They act on Visualizer decks only.
  setPage(d, i) {
    if (!this.vis(d)) return;
    const n = this.pages(d).length; this.pg[d] = ((i % n) + n) % n; this.hold[d] = null; this.clearPk(d);
    this.io.hud(`Deck ${d}: ${this.pageName(d)}`); this.io.changed();
  }
  tap(d, i) {                                                   // toggle button i (0..4) tapped
    if (!this.vis(d)) return;
    const md = PERF_TUNE[this.io.mode()] ? this.io.mode() : 'gs', T = PERF.TOG[i], t = this.layout(d) === 'B2' ? PERF.TOG_B2[i] : T[md];
    if (t) { this.io.press(t); this.io.changed(); }
  }
  pad(d, n, save) {                                             // pad n (0..7): recall, or save its preset
    if (!this.vis(d)) return;
    const io = this.io, slot = (this.layout(d) === 'B2' ? 8 : 0) + n;
    if (save) { io.save(slot); io.hud(`Saved preset ${slot + 1}`); }
    else if (!io.has(slot)) io.hud(`Preset ${slot + 1} is empty: hold the pad ${PERF.HOLD_SAVE} s to save`);
    else if (this.two()) {
      this.end[d] = slot;
      if (this.end.A !== null && this.end.B !== null) { io.morph(this.end.A, this.end.B, this.xf, true); io.hud(`Crossfader: preset ${this.end.A + 1} ⇄ ${this.end.B + 1}`); }
      else { io.recall(slot, true); io.hud(`Preset ${slot + 1} (crossfader side ${d})`); }
    } else { io.recall(slot, true); io.hud(`Preset ${slot + 1}`); }
    io.changed();
  }
  xfade(x) {
    this.xf = x;
    if (this.two() && this.end.A !== null && this.end.B !== null) this.io.morph(this.end.A, this.end.B, x, false);
  }
}

// guided setup shortcut: if deck B's jog is deck A's jog on another channel, deck B is probably a mirror
// of deck A: copy every deck-A role on A's jog channel to deck B's channel (roles already set are kept).
// Returns the roles added.
export function midiMirror(roles) {
  const a = roles['A.jog'], b = roles['B.jog'];
  const parse = (key) => key.match(/^(.*)\|(cc|note|pb)(\d+):(\d+)$/);
  if (!a || !b) return [];
  const pa = parse(a.key), pb = parse(b.key);
  if (!pa || !pb || pa[1] !== pb[1] || pa[2] !== pb[2] || pa[4] !== pb[4] || pa[3] === pb[3]) return [];
  const added = [];
  for (const [role, c] of Object.entries(roles) as [string, any][]) {
    if (role[0] !== 'A' || role === 'A.jog') continue;
    const pc = parse(c.key), rb = 'B' + role.slice(1);
    if (!pc || pc[3] !== pa[3] || roles[rb]) continue;
    roles[rb] = { ...c, key: `${pc[1]}|${pc[2]}${pb[3]}:${pc[4]}` }; added.push(rb);
  }
  return added;
}

