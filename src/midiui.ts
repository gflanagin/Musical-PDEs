import './boot.ts';   // load order: the previous module first (see src/main.ts)
import { MidiMap, MidiPerform, PERF, midiClassify, midiDev, midiKey, midiKeyLabel, midiMirror, midiParse, midiPickup } from './midi.ts';
import { drive, streams } from './music.ts';
import { $, clamp } from './config.ts';
import { guard, prm, sim, spatialIds } from './state.ts';
import { mfg } from './gpu.ts';
import { addSplats, step } from './sim.ts';
import { tick, ui } from './ui.ts';
import { last, loop } from './boot.ts';
import { saveBlob } from './desktop.ts';
import { slot } from './modsource.ts';

// ---------------------------------------------------------------------------
// MIDI controller glue (docs/DESIGN.md §9): Web MIDI ports → src/midi.ts → panel controls.
// Any panel slider, checkbox, select or button with an id is a target: MIDI sets its value and fires the
// same input/change/click events the mouse would, so prm, the readouts and the slider fill stay in sync
// and nothing in the simulation knows about MIDI. Special targets: the jog wheels (swirlA / swirlB →
// sim.swirl, a platter-driven vortex in src/sim.ts) and their touch sensors (touchA / touchB: when bound, a
// jog only swirls while touched, which is what motorized platters need), a hand-triggered kick
// (sim.padKick), seeds, page switching, band pairs ('pair:i'), (F, k) music ⇄ manual ('fkToggle').
// It imports the app's names ($, prm, sim, ui, …) from the other modules; src/main.ts loads it after src/boot.ts.
// Two layers, both active:
// - Guided setup learns what each physical control is (roles: 'A.eqHi' → its MIDI key). MidiPerform
//   (src/midi.ts) turns roles into actions: deck modes Music / Visualizer, one- and two-deck layouts,
//   pages, hold-to-tune toggles, preset pads, drive, crossfader morph.
// - Learn binds any control to any target on a page of a zone (MidiMap), for extras.
// Presets (16 slots) store every panel setting except mode, kinetics and view (show, colors, zoom).
// ---------------------------------------------------------------------------
export const midi = (() => {
  const LS = 'stp.midi.v1', LSP = 'stp.presets.v1';
  let map = null; try { map = MidiMap.fromJSON(JSON.parse(localStorage.getItem(LS))); } catch (e) {}
  if (!map) map = new MidiMap();
  const save = () => { try { localStorage.setItem(LS, JSON.stringify(map)); } catch (e) {} };
  const SPECIAL = { swirlA: 'Swirl left (jog)', swirlB: 'Swirl right (jog)', touchA: 'Jog touch left', touchB: 'Jog touch right',
    kick: 'Kick', seeds: 'Drop seeds', 'page:prev': 'Previous page', 'page:next': 'Next page' };
  const VIRTUAL = { 'pair:0': 'Bands sub + bass', 'pair:1': 'Bands low-mid + mid', 'pair:2': 'Bands presence + air', fkToggle: '(F, k) music ⇄ manual' };
  // guided setup: physical roles, in the order they are asked for
  const TOGGLES = ['flow pulse', 'reaction pulse', 'shockwaves', 'fill limiter', 'only the strongest bands'];
  const deckRoles = (d) => [
    [d + '.jog', `Deck ${d}: spin the jog wheel`, 'jog', 'Motorized platter: switch the motor off first. Turn the platter top, not the outer ring.'],
    [d + '.touch', `Deck ${d}: touch the top of the jog wheel, then let go`, 'btn', 'Skip if the jog has no touch sensor.'],
    [d + '.mode', `Deck ${d}: press the button that switches this deck between music and visualizer`, 'btn', 'Pick one that does nothing harmful on an idle deck in Serato, e.g. key lock.'],
    [d + '.page', `Deck ${d}: press the button that steps through the visualizer pages`, 'btn'],
    [d + '.eqHi', `Deck ${d}: turn the EQ high knob`, 'cont'], [d + '.eqMid', `Deck ${d}: turn the EQ mid knob`, 'cont'],
    [d + '.eqLo', `Deck ${d}: turn the EQ low knob`, 'cont'],
    [d + '.trim', `Deck ${d}: turn the channel gain (trim) knob`, 'cont', 'Skip if there is none.'],
    [d + '.filter', `Deck ${d}: turn the filter knob`, 'cont', 'Skip if there is none.'],
    [d + '.pitch', `Deck ${d}: move the pitch fader`, 'cont'],
    ...TOGGLES.map((n, i) => [`${d}.t${i + 1}`, `Deck ${d}: press toggle button ${i + 1} of 5 (${n})`, 'btn',
      i ? '' : 'The loop buttons work well. Tap toggles; hold one and turn the EQ knobs to tune it.']),
    ...[1, 2, 3, 4, 5, 6, 7, 8].map((i) => [`${d}.p${i}`, `Deck ${d}: press pad ${i} (preset slot)`, 'btn',
      'Tap recalls a preset, holding 1 s saves one. Use “No more pads” if the deck has fewer.']),
  ];
  const ROLES = [...deckRoles('A'), ...deckRoles('B'), ['M.xfade', 'Move the crossfader', 'cont']];
  const devName = (n) => n.replace(/^\d+-\s*/, '');           // Windows prefixes repeated device names with "2- "
  const zoneOf = (key) => key.replace(/\|(?:cc|note|pb)(\d+):\d+$/, '|$1');
  const zoneLabel = (z) => { const i = z.lastIndexOf('|'); return i < 0 ? z : `${z.slice(0, i).slice(0, 18)} · ch${z.slice(i + 1)}`; };
  const pageTarget = (t) => /^page:\d+$/.test(t);
  const jogIdx = (t) => (t === 'swirlA' || t === 'touchA' ? 0 : t === 'swirlB' || t === 'touchB' ? 1 : -1);
  const fire = (e, type) => e.dispatchEvent(new Event(type, { bubbles: true }));
  let access = null, learn = null, wiz: any = null, connText = 'Not connected.';
  const outs = new Map(), acc = {}, absPrev = {}, touch = [false, false], log = [];

  const elOf = (t) => (t in SPECIAL || t in VIRTUAL || t.startsWith('page:')) ? null : $(t);
  function label(t) {
    if (pageTarget(t)) return 'Page: ' + (map.pages[+t.slice(5)] || '?');
    if (SPECIAL[t]) return SPECIAL[t];
    if (VIRTUAL[t]) return VIRTUAL[t];
    const e = $(t); if (!e) return t + ' (missing)';
    const l = document.querySelector(`label[for="${t}"]`) || e.closest('label');
    const s = ((l ? l.textContent : e.getAttribute('aria-label') || e.textContent) || t).replace(/\s+/g, ' ').trim();
    return s + (e.closest('.mfgonly') ? ' (aggregation)' : '');
  }
  function want(t) {
    if (t === 'swirlA' || t === 'swirlB') return 'jog';
    if (t in SPECIAL || t.startsWith('page:') || t === 'fkToggle') return 'btn';
    if (t in VIRTUAL) return 'cont';
    const e = $(t); if (!e) return 'any';
    return e.type === 'range' ? 'cont' : e.tagName === 'SELECT' ? 'any' : 'btn';
  }
  // a jog with a bound touch sensor only swirls while touched (motorized platters stream while they spin)
  const touchGated = (j) => !!(map.roles && map.roles[j ? 'B.touch' : 'A.touch']) ||
    map.binds.some((b) => b.target === (j ? 'touchB' : 'touchA') && (b.page === -1 || b.page === map.page(b.zone)));

  // ---- band pairs: one knob scales bands 2i, 2i+1 together, keeping their ratio ----
  // The ratio is remembered unquantized (sliders step 0.05) and re-read when the gains were moved by
  // something else, so turning a pair down to 0 and back up restores it.
  const pairR = {}, pairLast = {};
  const pairGet = (i) => Math.max(prm.gain[2 * i], prm.gain[2 * i + 1]) / 3;
  function pairSet(i, L) {                                      // L = level of the louder band, 0..3
    const g = [prm.gain[2 * i], prm.gain[2 * i + 1]], last = pairLast[i];
    if (!last || Math.abs(last[0] - g[0]) > 0.03 || Math.abs(last[1] - g[1]) > 0.03 || !pairR[i]) {
      const m = Math.max(g[0], g[1]); pairR[i] = m > 1e-6 ? [g[0] / m, g[1] / m] : [1, 1];
    }
    for (let j = 0; j < 2; j++) { const e = $('g' + (2 * i + j)); e.value = clamp(pairR[i][j] * L, 0, 3); fire(e, 'input'); }
    pairLast[i] = [prm.gain[2 * i], prm.gain[2 * i + 1]];
  }

  // what a binding or role does to its target
  const io = {
    get(t) {
      if (t.startsWith('pair:')) return pairGet(+t[5]);
      const e = elOf(t); if (!e) return null;
      if (e.type === 'range') return (+e.value - +e.min) / (+e.max - +e.min);
      if (e.tagName === 'SELECT') return e.options.length > 1 ? e.selectedIndex / (e.options.length - 1) : 0;
      return null;                                   // checkboxes / buttons: no pickup
    },
    set(t, v) {
      if (t === 'swirlA' || t === 'swirlB') {        // a plain knob on a jog target: its motion counts as ticks
        if (t in absPrev) io.nudge(t, (v - absPrev[t]) * 127);
        absPrev[t] = v; return v;
      }
      if (t.startsWith('pair:')) { pairSet(+t[5], 3 * v); return pairGet(+t[5]); }
      const e = elOf(t); if (!e || e.disabled) return io.get(t);
      if (e.type === 'range') { e.value = +e.min + v * (+e.max - +e.min); fire(e, 'input'); }
      else if (e.tagName === 'SELECT') { const i = Math.round(v * (e.options.length - 1)); if (i !== e.selectedIndex) { e.selectedIndex = i; fire(e, 'change'); } }
      else if (e.type === 'checkbox' && (v > 0.5) !== e.checked) { e.checked = v > 0.5; fire(e, 'change'); }
      return io.get(t);
    },
    nudge(t, d) {
      const j = jogIdx(t);
      if (j >= 0) { if (!touchGated(j) || touch[j]) sim.swirl[j] += d; return; }
      if (t.startsWith('pair:')) { const i = +t[5]; pairSet(i, clamp(3 * pairGet(i) + 0.05 * d, 0, 3)); return; }
      const e = elOf(t); if (!e || e.disabled) return;
      // whole slider steps (14-bit jogs send fractional ticks); selects move 4 ticks per option
      const per = e.tagName === 'SELECT' ? 4 : 1;
      acc[t] = (acc[t] || 0) + d; const s = Math.trunc(acc[t] / per); if (!s) return; acc[t] -= s * per;
      if (e.type === 'range') { e.value = +e.value + s * (+e.step || (+e.max - +e.min) / 200); fire(e, 'input'); }
      else if (e.tagName === 'SELECT') { e.selectedIndex = clamp(e.selectedIndex + s, 0, e.options.length - 1); fire(e, 'change'); }
    },
    press(t) {
      const j = jogIdx(t);
      if (t === 'kick') sim.padKick = 1;
      else if (t === 'seeds') { if (prm.mode === 'gs') addSplats(3, 4, 9); }
      else if (t === 'fkToggle') ui.setFK(!prm.audioFK);
      else if (t === 'touchA' || t === 'touchB') touch[j] = true;
      else if (j >= 0) sim.swirl[j] += 30;
      else { const e = elOf(t); if (!e || e.disabled) return;
        if (e.tagName === 'SELECT') { e.selectedIndex = (e.selectedIndex + 1) % e.options.length; fire(e, 'change'); }
        else if (e.type === 'checkbox') { e.checked = !e.checked; fire(e, 'change'); }
        else if (e.tagName === 'BUTTON') e.click(); }
      leds();
    },
    release(t) { if (t === 'touchA' || t === 'touchB') touch[jogIdx(t)] = false; },
    page(zone, p) { hud(`${zoneLabel(zone)}: ${map.pages[p]}`); renderZones(); leds(); },
  };

  // ---- presets ----
  // numeric sliders and checkboxes by id; (F, k) manual values, the ω swing and music/manual are kept per
  // kinetics, so they are stored with the kinetics and only applied under the same one
  const P_NUM = [...spatialIds, 'stir', 'flow', 'rLo', 'rHi', 'stirHi', 'flowHi', 'beta', 'wfill', 'wpush', 'alphaMax', 'wspeed', 'btopk', 'g0', 'g1', 'g2', 'g3', 'g4', 'g5',
    'swirl', 'mtau', 'mon', 'meps', 'mtopk', 'mlam2', 'mwpush', 'mwspeed', 'imgK', 'imgR', 'imgH', 'cN', 'cfs', 'cgam', 'ckap', 'cchi', 'cknock', 'cstir'];
  const P_BOOL = ['pulse', 'flowPulse', 'waves', 'wrip', 'btop', 'splats', 'guard', 'persist', 'turing', 'mpulse', 'mcap', 'mcomp', 'mwaves', 'mwshow', 'img', 'cjump'];
  const GLIDE = 0.5;   // s
  let presets = []; try { presets = JSON.parse(localStorage.getItem(LSP)) || []; } catch (e) {}
  const savePresets = () => { try { localStorage.setItem(LSP, JSON.stringify(presets)); } catch (e) {} };
  function capture() {
    const num = {}, bool = {};
    for (const id of P_NUM) num[id] = +$(id).value;
    for (const id of P_BOOL) bool[id] = $(id).checked;
    const kin = prm.kin;
    return { num, bool, kin, kap: prm.kapM[kin], F: prm.man[kin][0], k: prm.man[kin][1], audioFK: prm.audioFK };
  }
  function setNum(id, x) {
    const e = $(id); e.value = x; fire(e, 'input');
    if (id === 'fF') prm.man[prm.kin][0] = +e.value;   // the (F, k) sliders ignore input while the music sets them
    if (id === 'fk') prm.man[prm.kin][1] = +e.value;
  }
  let glideT = 0;
  function applyPreset(p, glide) {
    for (const [id, v] of Object.entries(p.bool)) { const e = $(id); if (e && e.checked !== v) { e.checked = v; fire(e, 'change'); } }
    const nums = (Object.entries(p.num) as [string, number][]).filter(([id]) => $(id));
    if (p.kin === prm.kin) {
      nums.push(['kap', p.kap], ['fF', p.F], ['fk', p.k]);
      if (p.audioFK !== prm.audioFK) ui.setFK(p.audioFK);
    }
    clearInterval(glideT);
    if (!glide) { for (const [id, v] of nums) setNum(id, v); leds(); return; }
    const from = nums.map(([id]) => +$(id).value), t0 = performance.now();
    const tick = () => {
      const u = Math.min(1, (performance.now() - t0) / (1000 * GLIDE)), s = u * u * (3 - 2 * u);
      nums.forEach(([id, v], i) => setNum(id, from[i] + (v - from[i]) * s));
      if (u >= 1) clearInterval(glideT);
    };
    glideT = setInterval(tick, 16); tick(); leds();
  }
  // crossfader: numbers interpolate, switches flip at the middle
  function blend(a, b, x) {
    const p: any = { num: {}, bool: {}, kin: a.kin === b.kin ? a.kin : null };
    for (const id of Object.keys(a.num)) p.num[id] = id in b.num ? a.num[id] + (b.num[id] - a.num[id]) * x : a.num[id];
    for (const id of Object.keys(a.bool)) p.bool[id] = x < 0.5 ? a.bool[id] : b.bool[id];
    for (const k of ['kap', 'F', 'k']) p[k] = a[k] + (b[k] - a[k]) * x;
    p.audioFK = x < 0.5 ? a.audioFK : b.audioFK;
    return p;
  }
  const pio = {
    ...io,
    mode: () => prm.mode, now: () => performance.now() / 1000, hud: (s) => hud(s),
    has: (i) => !!presets[i],
    save(i) { presets[i] = capture(); savePresets(); renderPresets(); },
    recall(i, glide) { if (presets[i]) { applyPreset(presets[i], glide); lastP = i; } },
    morph(a, b, x, glide) { if (presets[a] && presets[b]) applyPreset(blend(presets[a], presets[b], x), glide); },
    changed() { renderPerf(); renderPresets(); leds(); },
  };
  let perf = null, lastP = null, hudHook = null;   // lastP: last preset recalled; hudHook: VJ mode takes the toasts
  function buildPerf() { perf = new MidiPerform(map.roles || {}, pio, map.present); perf.pickup = map.pickup; renderPerf(); }

  // ---- ports ----
  let dawDev = '', dawHook = null, onPorts = null;             // src/daw.ts: the port a DAW plays on
  function onMsg(dev, data, t = performance.now()) {
    if (!wiz && !(learn && learn.target) || data[0] >= 0xf0) if (dawHook?.(dev, data, t / 1000)) return;
    const m = midiParse(data); if (!m) return;
    const key = midiKey(dev, m);
    log.push(`${dev.slice(0, 14)} ${midiKeyLabel(key)} = ${m.raw}`); if (log.length > 6) log.shift();
    if (wiz) return wizMsg(key, m);
    if (learn && learn.target) {
      learn.samples.push({ key, m });
      const c = midiClassify(learn.samples, want(learn.target));
      if (c) bindLearned(c);
      return;
    }
    perf.handle(dev, m);
    map.handle(dev, m, io, map.pickup && dev !== dawDev);
  }
  let shown = '';
  setInterval(() => { const s = log.join('\n'); if (s !== shown) { shown = s; $('midiLog').textContent = s; } }, 100);
  async function connect() {
    if (!navigator.requestMIDIAccess) return status('This browser has no Web MIDI (Chrome, Edge and Firefox do; Safari does not). The page also needs https or localhost.');
    status('Asking for MIDI access…');
    try { access = await navigator.requestMIDIAccess({ sysex: false }); }
    catch (e) { return status('MIDI access was refused or failed (' + (e.message || e.name) + ').'); }
    access.onstatechange = ports; ports();
  }
  function ports() {
    outs.clear(); for (const o of access.outputs.values()) outs.set(devName(o.name), o);
    const names = [];
    for (const i of access.inputs.values()) { const dev = devName(i.name); i.onmidimessage = (e: any) => onMsg(dev, e.data, e.timeStamp); if (i.state === 'connected') names.push(dev); }
    map.present = new Set(names); perf.present = map.present; onPorts?.(names);
    // no inputs at all: the OS has no MIDI port for the controller. Usually it is unplugged, its driver isn't
    // installed (many DJ controllers aren't class-compliant on Windows: Device Manager shows it with a warning),
    // or the browser was opened before the driver was installed and needs a restart
    connText = names.length ? 'Connected: ' + names.join(', ')
      : 'MIDI is on, but the browser sees no MIDI input. Check that the controller is plugged in and its driver is installed (Windows: Device Manager should show no warning on it), then restart the browser.';
    if (!learn && !wiz) status(connText);
    $('midiConnect').textContent = 'Reconnect'; leds();
  }
  // LEDs. Learned buttons: page buttons light on their page, checkbox buttons follow the checkbox.
  // Roles: mode buttons light in visualizer mode; on a visualizer deck, toggles follow their option and
  // pads light where a preset is saved.
  function ledOut(key, on) {
    const mm = key.match(/\|(cc|note)(\d+):(\d+)$/), o = outs.get(midiDev(key)) || (outs.size === 1 ? [...outs.values()][0] : null);
    if (o && mm && !(dawDev && devName(o.name) === dawDev)) try { o.send([(mm[1] === 'cc' ? 0xb0 : 0x90) | (mm[2] - 1), +mm[3], on ? 127 : 0]); } catch (e) {}
  }
  function leds() {
    if (!outs.size) return;
    for (const b of map.binds) {
      if (b.kind !== 'btn' || (b.page !== -1 && b.page !== map.page(b.zone))) continue;
      let on = null;
      if (pageTarget(b.target)) on = map.page(b.zone) === +b.target.slice(5);
      else { const e = elOf(b.target); if (e && e.type === 'checkbox') on = e.checked; }
      if (on !== null) ledOut(b.key, on);
    }
    if (!perf) return;
    const md = ['gs', 'mfg', 'cla'].includes(prm.mode) ? prm.mode : 'gs';
    for (const [role, c] of Object.entries(map.roles || {}) as [string, any][]) {
      if (c.kind !== 'btn') continue;
      const d = role[0], r = role.slice(2), vis = perf.vis(d), L = perf.layout(d);
      let on = null;
      if (r === 'mode') on = vis;
      else if (/^t[1-5]$/.test(r)) {
        if (!vis) continue;
        const T = L === 'B2' ? PERF.TOG_B2[+r[1] - 1] : PERF.TOG[+r[1] - 1][md];
        const e = T && $(T); on = !!(e && e.type === 'checkbox' && e.checked);
      } else if (/^p[1-8]$/.test(r)) { if (!vis) continue; on = !!presets[(L === 'B2' ? 8 : 0) + (+r[1] - 1)]; }
      if (on !== null) ledOut(c.key, on);
    }
  }

  // ---- guided setup ----
  function setWiz(on) {
    $('midiWiz').hidden = !on; $('midiSetup').classList.toggle('pri', on);
    if (!on) { wiz = null; status(connText); return; }
    if (learn) setLearn(false);
    if ((map.binds.length || map.roles) && !confirm('Guided setup replaces the current controller setup and learned bindings (presets are kept). Continue?')) {
      $('midiWiz').hidden = true; $('midiSetup').classList.remove('pri'); return;
    }
    // first second: hands off, so anything that streams on its own (a spinning platter, a noisy fader) is ignored
    wiz = { i: -1, got: {}, samples: [], noise: new Set(), mirrored: 0 };
    $('midiWizStep').textContent = 'Hands off the controller for a moment…'; $('midiWizHint').textContent = ''; $('midiWizPads').hidden = true;
    setTimeout(() => { if (wiz && wiz.i < 0) { wiz.i = 0; wizShow(); } }, 1200);
  }
  function wizShow() {
    while (wiz.i < ROLES.length && wiz.got[ROLES[wiz.i][0]]) wiz.i++;   // filled by the deck-B mirror
    if (wiz.i >= ROLES.length) return wizFinish();
    const [role, text, , hint] = ROLES[wiz.i];
    wiz.samples = [];
    $('midiWizStep').textContent = `${wiz.i + 1}/${ROLES.length} · ${text}`;
    $('midiWizHint').textContent = [hint, wiz.mirrored && role[0] === 'B' ? `Deck B mirrors deck A: ${wiz.mirrored} of its controls were copied, so only the rest are asked for.` : '',
      wiz.noise.size ? `(Ignoring ${wiz.noise.size} control${wiz.noise.size > 1 ? 's' : ''} that sent on their own.)` : ''].filter(Boolean).join(' ');
    $('midiWizBack').disabled = wiz.i === 0;
    $('midiWizPads').hidden = !/\.p[1-8]$/.test(role);
  }
  function wizMsg(key, m) {
    if (wiz.i < 0) { wiz.noise.add(key); return; }
    const used = new Set();
    for (const c of Object.values(wiz.got) as any[]) { used.add(c.key); const n = +c.key.split(':').pop(); if (c.hires && n < 32) used.add(c.key.replace(/:\d+$/, ':' + (n + 32))); }
    if (wiz.noise.has(key) || used.has(key)) return;
    wiz.samples.push({ key, m });
    const role = ROLES[wiz.i][0], c = midiClassify(wiz.samples, ROLES[wiz.i][2]);
    if (!c) return;
    wiz.got[role] = c;
    if (role === 'B.jog') wiz.mirrored = midiMirror(wiz.got).length;
    wiz.i++; wizShow();
  }
  function wizFinish() {
    map.binds = []; map.rt.clear(); map.zonePage = {}; map.roles = wiz.got;
    const n = Object.keys(wiz.got).length;
    save(); buildPerf(); renderZones(); renderList(); leds();
    setWiz(false);
    status(`Guided setup done: ${n} controls. Press a deck's mode button to hand that deck to the visualizer; press both for the two-deck layout.`);
  }

  // ---- learn ----
  function setLearn(on) {
    learn = on ? { target: null, samples: [] } : null;
    document.body.classList.toggle('midilearn', on); mark(null);
    $('midiLearn').textContent = on ? 'Done learning' : 'Learn'; $('midiLearn').classList.toggle('pri', on);
    status(on ? 'Learn: click a panel control (or a target below), then move or press a control on the controller. Esc stops.' : connText);
  }
  function mark(e) { document.querySelectorAll('.mlsel').forEach((x) => x.classList.remove('mlsel')); if (e) e.classList.add('mlsel'); }
  function pick(e) {
    if (!learn) return;
    const t = e.target.closest('[data-mt], input[id], select[id], button[id]');
    if (!t || !t.closest('#panel, #bar') || /^midi/.test(t.id) || t.type === 'file' || t.type === 'text') return;
    e.preventDefault(); e.stopPropagation();
    if (e.type !== 'pointerdown') return;            // pick on pointerdown; swallow the mousedown / click that follow
    learn.target = t.dataset.mt || t.id; learn.samples = []; mark(t);
    status(`Learn: now move or press the controller control for “${label(learn.target)}”.`);
  }
  for (const ev of ['pointerdown', 'mousedown', 'click']) document.addEventListener(ev, pick, true);
  function bindLearned(c) {
    const sel = $('midiZoneSel').value, zone = sel === 'auto' ? zoneOf(c.key) : sel;
    const all = learn.target.startsWith('page:') || jogIdx(learn.target) >= 0;   // page buttons, jogs, touches: every page
    const b = map.bind({ key: c.key, zone, page: all ? -1 : map.page(zone), target: learn.target, kind: c.kind, enc: c.enc, hires: c.hires });
    save(); renderList(); renderZones(); leds();
    status(`Bound ${midiKeyLabel(c.key)} → ${label(b.target)} (${zoneLabel(zone)}, ${all ? 'all pages' : 'page “' + map.pages[b.page] + '”'}). Click the next control, or Done.`);
    learn.target = null; learn.samples = []; mark(null);
  }

  // ---- panel ----
  const status = (s) => ($('midiStatus').textContent = s);
  let hudT = 0;
  function hud(s) { if (hudHook && hudHook(s)) return; const h = $('midiHud'); h.textContent = s; h.hidden = false; clearTimeout(hudT); hudT = setTimeout(() => (h.hidden = true), 1400); }
  function renderPerf() {
    if (!perf) return;
    const has = map.roles && Object.keys(map.roles).length;
    $('midiDecks').innerHTML = has ? ['A', 'B'].map((d) => `<div class="md"><span>Deck ${d}</span><div class="seg">` +
      `<button data-dm="${d}" data-v="0" aria-checked="${!perf.vis(d)}">Music</button><button data-dm="${d}" data-v="1" aria-checked="${perf.vis(d)}">Visualizer</button></div>` +
      `<b>${perf.vis(d) ? perf.pageName(d) + (perf.two() && perf.end[d] !== null ? ` · xfade ${d}: preset ${perf.end[d] + 1}` : '') : ''}</b></div>`).join('') +
      (perf.two() ? '<p class="sub2">Two-deck layout: deck A flow and view, deck B bands; the crossfader morphs between the last preset picked on each deck.</p>' : '')
      : '<p class="sub2">Run Guided setup to use deck modes, presets and drive.</p>';
  }
  function renderPresets() {
    const xa = perf && perf.two() ? perf.end.A : null, xb = perf && perf.two() ? perf.end.B : null;
    $('midiPresets').innerHTML = Array.from({ length: 16 }, (_, i) =>
      `<button data-ps="${i}" class="${presets[i] ? 'full' : ''}${i === xa || i === xb ? ' xf' : ''}" aria-label="Preset ${i + 1}${presets[i] ? ' (saved)' : ''}" title="${saveArm ? 'Save here' : 'Click: recall · Shift+click: save'}">${i + 1}</button>`).join('');
  }
  // "Save current settings…" arms saving: the next slot clicked stores the settings (Esc or the button again cancels)
  let saveArm = false;
  function armSave(on) {
    saveArm = on; $('midiPresets').classList.toggle('arm', on);
    $('presetSave').setAttribute('aria-pressed', on); $('presetSave').textContent = on ? 'Cancel' : 'Save current settings…';
    $('presetHint').textContent = on ? 'Click the slot to save into (a saved slot is overwritten).' : 'Click a slot to recall it. Green = saved.';
    renderPresets();
  }
  function renderZones() {
    const zs = map.zones().filter((z) => map.binds.some((b) => b.zone === z && b.page !== -1));   // zones that have paged controls
    $('midiZones').innerHTML = zs.length ? zs.map((z) => `<div class="mz"><span>${zoneLabel(z)}</span><div class="chips">${map.pages.map((n, i) =>
      `<button data-z="${z}" data-p="${i}" class="${map.page(z) === i ? 'pri' : ''}">${n}</button>`).join('')}</div></div>`).join('') : '';
    $('midiTargets').innerHTML = Object.entries(SPECIAL).map(([t, n]) => `<button data-mt="${t}">${n}</button>`).join('') +
      Object.entries(VIRTUAL).map(([t, n]) => `<button data-mt="${t}">${n}</button>`).join('') +
      map.pages.map((n, i) => `<button data-mt="page:${i}">→ ${n}</button>`).join('');
    markBound();
  }
  function markBound() {      // in learn mode, bound targets get a green outline
    document.querySelectorAll('.mbound').forEach((x) => x.classList.remove('mbound'));
    for (const b of map.binds) { const e = elOf(b.target) || document.querySelector(`[data-mt="${b.target}"]`); if (e) e.classList.add('mbound'); }
  }
  const KIND = (b) => b.kind === 'btn' ? 'button' : b.kind === 'rel' ? 'jog ' + b.enc : b.hires ? 'knob 14-bit' : 'knob';
  const CYCLE = [['abs'], ['rel', 'twos'], ['rel', 'offset'], ['rel', 'sign'], ['rel', 'wrap'], ['rel', 'wrap14']];
  function renderList() {
    const bs = map.binds.slice().sort((a, b) => a.zone.localeCompare(b.zone) || a.page - b.page);
    $('midiList').innerHTML = bs.length ? bs.map((b) => `<div class="mb" data-i="${map.binds.indexOf(b)}"><span class="mbw">${zoneLabel(b.zone)} · ${b.page === -1 ? 'all pages' : map.pages[b.page] || 'page ' + (b.page + 1)}<br>
      <b>${midiKeyLabel(b.key)}</b> → ${label(b.target)}</span><button class="mk" title="Change how the control is read">${KIND(b)}</button><button class="mx" title="Remove">×</button></div>`).join('')
      : '<p class="sub2">No learned bindings.</p>';
    markBound();
  }

  function init() {
    buildPerf(); renderZones(); renderList(); renderPresets();
    $('midiPages').value = map.pages.join(', ');
    $('midiPickup').checked = map.pickup;
    $('midiConnect').addEventListener('click', connect);
    $('midiLearn').addEventListener('click', () => { if (wiz) setWiz(false); setLearn(!learn); });
    $('midiSetup').addEventListener('click', () => setWiz(!wiz));
    $('midiWizSkip').addEventListener('click', () => { if (wiz && wiz.i >= 0) { wiz.i++; wizShow(); } });
    $('midiWizPads').addEventListener('click', () => {           // skip the rest of this deck's pads
      if (!wiz || wiz.i < 0) return; const d = ROLES[wiz.i][0][0];
      while (wiz.i < ROLES.length && new RegExp(`^${d}\\.p[1-8]$`).test(ROLES[wiz.i][0])) wiz.i++;
      wizShow();
    });
    $('midiWizBack').addEventListener('click', () => { if (wiz && wiz.i > 0) { wiz.i--; delete wiz.got[ROLES[wiz.i][0]]; wizShow(); } });
    $('midiWizCancel').addEventListener('click', () => setWiz(false));
    $('midiPickup').addEventListener('change', (e: any) => { map.pickup = e.target.checked; perf.pickup = map.pickup; save(); });
    $('midiPages').addEventListener('change', (e: any) => {
      const p = e.target.value.split(',').map((s) => s.trim()).filter(Boolean).slice(0, 8);
      if (p.length) { map.pages = p; save(); } e.target.value = map.pages.join(', '); renderZones(); renderList();
    });
    $('midiDecks').addEventListener('click', (e: any) => { const b = e.target.closest('[data-dm]'); if (b) perf.setMode(b.dataset.dm, b.dataset.v === '1'); });
    $('midiPresets').addEventListener('click', (e: any) => {
      const b = e.target.closest('[data-ps]'); if (!b) return; const i = +b.dataset.ps;
      if (e.shiftKey || saveArm) { pio.save(i); hud(`Saved preset ${i + 1}`); if (saveArm) armSave(false); }
      else if (presets[i]) { pio.recall(i, true); hud(`Preset ${i + 1}`); }
      else hud(`Preset ${i + 1} is empty: use “Save current settings…” or Shift+click`);
    });
    $('presetSave').addEventListener('click', () => armSave(!saveArm));
    $('midiZones').addEventListener('click', (e: any) => { const b = e.target.closest('[data-z]'); if (!b) return; io.page(b.dataset.z, map.setPage(b.dataset.z, +b.dataset.p)); });
    $('midiTargets').addEventListener('click', (e: any) => {            // outside learn: the targets work as buttons
      const b = e.target.closest('[data-mt]'); if (!b || learn) return; const t = b.dataset.mt;
      if (t.startsWith('page:')) for (const z of map.zones()) { const cur = map.page(z), a = t.slice(5);
        io.page(z, map.setPage(z, a === 'next' ? cur + 1 : a === 'prev' ? cur - 1 : +a)); }
      else if (!t.startsWith('touch') && !t.startsWith('pair:')) io.press(t);
    });
    $('midiList').addEventListener('click', (e: any) => {
      const row = e.target.closest('[data-i]'); if (!row) return; const b = map.binds[+row.dataset.i];
      if (e.target.classList.contains('mx')) map.unbind(b);
      else if (e.target.classList.contains('mk') && b.kind !== 'btn') {
        const i = CYCLE.findIndex(([k, enc]) => k === b.kind && (k === 'abs' || enc === b.enc));
        [b.kind, b.enc] = CYCLE[(i + 1) % CYCLE.length]; map.rt.delete(b);
      } else return;
      save(); renderList();
    });
    $('midiExport').addEventListener('click', () => {
      saveBlob(new Blob([JSON.stringify({ ...map.toJSON(), presets }, null, 1)], { type: 'application/json' }), 'musical-pdes-midi.json');
    });
    $('midiImport').addEventListener('click', () => $('midiFile').click());
    $('midiFile').addEventListener('change', async (e: any) => {
      const f = e.target.files[0]; e.target.value = ''; if (!f) return;
      let j = null, m = null; try { j = JSON.parse(await f.text()); m = MidiMap.fromJSON(j); } catch (err) {}
      if (!m) return status('That file is not a Musical PDEs MIDI map.');
      m.present = map.present; map = m; save();
      if (Array.isArray(j.presets)) { presets = j.presets; savePresets(); }
      $('midiPages').value = map.pages.join(', '); $('midiPickup').checked = map.pickup; buildPerf(); renderZones(); renderList(); renderPresets(); leds();
      status(`Loaded ${f.name}: ${Object.keys(map.roles || {}).length} controller roles, ${map.binds.length} learned bindings, ${presets.filter(Boolean).length} presets.`);
    });
    $('midiClear').addEventListener('click', () => {
      if ((!map.binds.length && !map.roles) || !confirm('Remove the controller setup and all learned bindings? (Presets are kept.)')) return;
      map.binds = []; map.roles = null; map.rt.clear(); save(); buildPerf(); renderList(); renderZones();
    });
    for (const [id, key, fmt] of [['swirl', 'swirl', (v) => v.toFixed(2) + '×'], ['drive', 'drive', (v) => v.toFixed(2)]] as [string, string, (v: number) => string][]) {
      slot(id, () => [prm, key]);
      const set = () => { prm[key] = +$(id).value; $(id + 'v').textContent = fmt(prm[key]); };
      $(id).addEventListener('input', set); set();
    }
    addEventListener('change', (e: any) => { if (e.target.type === 'checkbox') leds(); });
    addEventListener('keydown', (e: any) => {
      if (e.key !== 'Escape') return;
      if (saveArm) armSave(false);
      else if (wiz) setWiz(false);
      else if (learn) { if (learn.target) { learn.target = null; mark(null); status('Learn: click a panel control.'); } else setLearn(false); }
    });
    // no auto-connect: MIDI access is requested only when Connect is clicked
    try { localStorage.removeItem(LS + '.on'); } catch (e) {}   // drop the old auto-reconnect flag
  }
  init();
  // testing without hardware: __viz.midi.inject('NS7', [0xb0, 7, 100])
  return { params: P_NUM, get map() { return map; }, get perf() { return perf; }, get presets() { return presets; }, get last() { return lastP; },
    get connected() { return !!access && map.present.size > 0; }, present: (dev) => map.present.has(dev),
    set dawDev(d) { dawDev = d; }, set dawHook(f) { dawHook = f; }, set onPorts(f) { onPorts = f; }, set hudHook(f) { hudHook = f; },
    // presets from elsewhere (VJ panel): same as clicking / Shift+clicking a slot in the Presets section
    savePreset(i) { pio.save(i); hud(`Saved preset ${i + 1}`); },
    recallPreset(i) { if (presets[i]) { pio.recall(i, true); hud(`Preset ${i + 1}`); } else hud(`Preset ${i + 1} is empty`); }, io, inject: onMsg, setLearn, setWiz, connect, get wiz() { return wiz; }, ROLES };
})();
window.__viz.midi = midi;
