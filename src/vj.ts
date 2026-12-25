import './daw.ts';   // load order: the previous module first (see src/main.ts)
import { RD } from './rd.ts';
import { PERF } from './midi.ts';
import { drive } from './music.ts';
import { $, BAND_NAMES } from './config.ts';
import { audio, feat } from './audio.ts';
import { guard, prm } from './state.ts';
import { mfg, plate, reseed } from './gpu.ts';
import { tick, togglePlay } from './ui.ts';
import { midi } from './midiui.ts';

// ---------------------------------------------------------------------------
// VJ mode (docs/DESIGN.md §10): the full panel and the bottom bar are hidden and one small status panel
// shows what is needed to play: mode, song, the main parameters and switches, and, with a set-up MIDI
// controller, each deck's mode, page, what its knobs / toggles / pads do now, knob pickup, the toggle
// being held and the crossfader. V toggles VJ mode; H hides the overlay too (picture only). "Pop out"
// moves the overlay into its own window (for the laptop screen while the main window is fullscreen on a
// projector); MIDI toasts then go to that window instead of the picture.
// src/main.ts loads it after src/midiui.ts; it imports the app's names ($, prm, audio, feat, midi, …) from the other modules.
// ---------------------------------------------------------------------------
export const vj = (() => {
  const LS = 'stp.vj.v1', root = $('vj'), body = $('vjBody'), top = $('vjTop'), toast = $('vjToast');
  const popB = $('vjPop'), padsB = $('vjPads');   // kept: in the pop-out window $() can't find them
  const st = { on: false, pads: true };
  try { Object.assign(st, JSON.parse(localStorage.getItem(LS))); } catch (e) {}
  const save = () => { try { localStorage.setItem(LS, JSON.stringify(st)); } catch (e) {} };
  let pop = null, timer = 0, shown = '', toastT = 0, arm = false;   // arm: the next preset slot clicked is saved

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const NAME = { stir: 'Stir gain', flow: 'Flow speed', rLo: 'Idle reaction', mtau: 'Speed', mon: 'Threshold', meps: 'Pull',
    zoom: 'Zoom', mzoom: 'Zoom', 'cmap-sel': 'Colors', 'mcmap-sel': 'Colors', 'view-sel': 'Show', mview: 'Show',
    kap: 'Loss swing', swirl: 'Jog swirl', drive: 'Drive', stirHi: 'Kick stir', flowHi: 'Kick flow', rHi: 'Kick reaction',
    ckap: 'Bounce', cchi: 'Settle', cgam: 'Res. width', cknock: 'Kick knock', cstir: 'Stir sand', cfs: 'Pitch scale', cN: 'Shells', czoom: 'Zoom', 'ccmap-sel': 'Colors', csb: 'Sand bright.', imgK: 'Image', 
    beta: 'Reaction change', wfill: 'Erase ↔ fill', wpush: 'Wave push', alphaMax: 'α max', wspeed: 'Wave speed', btopk: 'Bands at once', mlam2: 'Cap strength', mtopk: 'Bands at once', mwpush: 'Wave push', mwspeed: 'Wave speed',
    lnMir: 'Mirror', lnN: 'Slices', lnRot: 'Rotate', lnSpin: 'Spin', lnTw: 'Twist', lnBul: 'Bulge', lnKick: 'Kick bulge',
    lnFb: 'Trail amount', lnFbLen: 'Trail time', lnFbRot: 'Trail turn', lnFbZoom: 'Trail growth',
    lnWarp: 'Flow warp', lnSplit: 'Color split', lnEdge: 'Edge lines', lnEdgeFill: 'Edge fill',
    lnGradeBri: 'Brightness', lnGradeCon: 'Contrast', lnGradeSat: 'Saturation', lnGradeWarm: 'Warmth',
    bgKind: 'Background', bgAngle: 'Backgr. angle', bgSize: 'Backgr. size', bgBlur: 'Backgr. blur', bgLight: 'Background', bgSpeed: 'Backgr. speed', bgWaves: 'Plane waves', bgReflect: 'Reflection',
    'pair:0': 'Sub + bass', 'pair:1': 'Low-mid + mid', 'pair:2': 'Pres. + air' };
  BAND_NAMES.forEach((n, i) => (NAME['g' + i] = n[0].toUpperCase() + n.slice(1)));
  const TOG = { flowPulse: 'Flow pulse', pulse: 'React. pulse', waves: 'Shockwaves', guard: 'Fill limiter', btop: 'Top bands',
    mpulse: 'Kick pulse', mwaves: 'Shockwaves', mcap: 'Peak cap', mcomp: 'Top bands', showWaves: 'Wavefronts', splats: 'Onset seeds',
    fkToggle: 'F, k by music', reseed: 'Reseed', 'cmap-sel': 'Next colors', cjump: 'Kick moves x₀', cvib: 'Vibration', img: 'Image', lnMirOn: 'Mirror', lnRotOn: 'Rotate', lnSpinOn: 'Spin', lnTwOn: 'Twist', lnBulOn: 'Bulge', lnKickOn: 'Kick bulge', lnFbOn: 'Trails', lnWarpOn: 'Flow warp', lnSplitOn: 'Color split', lnEdgeOn: 'Edge lines', lnGradeOn: 'Color grading', lnMir: 'Next mirror' };
  const MAIN = { gs: ['stir', 'flow', 'rLo'], mfg: ['mtau', 'mon', 'meps'], cla: ['ckap', 'cchi', 'cgam'] };
  const TOGS = { gs: ['flowPulse', 'pulse', 'waves', 'guard', 'btop'], mfg: ['mpulse', 'mwaves', 'mcap', 'mcomp'], cla: ['cjump', 'cvib'] };
  const TITLE = { mfg: 'Aggregation–diffusion', cla: 'Chladni plate' }, CMAPSEL = { gs: 'cmap-sel', mfg: 'mcmap-sel', cla: 'ccmap-sel' };

  function val(t) {
    if (t.startsWith('pair:')) { const i = +t[5]; return prm.gain[2 * i].toFixed(2) + ' · ' + prm.gain[2 * i + 1].toFixed(2); }
    const e = $(t); if (!e) return '';
    if (e.tagName === 'SELECT') return e.options[e.selectedIndex] ? e.options[e.selectedIndex].textContent : '';
    const o = $(t + 'v'); return o ? o.textContent : e.value;
  }
  const pct = (x) => (100 * Math.max(0, Math.min(1, x || 0))).toFixed(1);
  // one knob: [tag] name value [bar]; waiting for pickup → highlighted, with a tick where the knob is
  function row(tag, k) {
    if (!k.target) return `<div class="k off"><span class="s">${tag}</span><span class="n">—</span><span></span><span></span></div>`;
    const wait = k.caught === false, f = midi.io.get(k.target);
    return `<div class="k${wait ? ' wait' : ''}"${wait ? ' title="Knob not picked up: turn it past the value"' : ''}><span class="s">${tag}</span>` +
      `<span class="n">${esc(NAME[k.target] || k.target)}</span><span class="v">${esc(val(k.target))}</span>` +
      `<span class="bar" data-a="bar" data-t="${k.target}"><i style="width:${pct(f)}%"></i>${wait && k.knob !== null ? `<u style="left:${pct(k.knob)}%"></u>` : ''}</span></div>`;
  }
  function togOn(t) {
    if (t === 'fkToggle') return prm.audioFK;
    const e = $(t); return !!(e && e.type === 'checkbox' && e.checked);
  }
  function deck(v, perf) {
    if (!v.mapped) return '';
    if (!v.vis) return `<div class="dk"><div class="dh"><span class="b" data-a="mode" data-d="${v.deck}" title="Switch to visualizer">Deck ${v.deck}</span><span class="dim">Music · jog swirls</span></div></div>`;
    const held = v.hold !== null ? v.toggles.find((t) => t.i === v.hold) : null;
    const D = `data-d="${v.deck}"`;
    let h = `<div class="dk"><div class="dh"><span><span class="b" data-a="mode" ${D} title="Switch to music">Deck ${v.deck}</span> ` +
      `<em class="b" data-a="page" ${D} data-i="${v.page + 1}" title="Next page">${esc(v.pages[v.page])}</em></span>` +
      `<span class="pg">${v.pages.map((p, i) => `<i class="b${i === v.page ? ' on' : ''}" data-a="page" ${D} data-i="${i}" title="${esc(p)}"></i>`).join('')}</span></div>`;
    if (held) h += `<div class="hold">Holding ${held.i + 1} · ${esc(TOG[held.target] || '—')}: EQs tune it</div>`;
    const tags = { eqHi: 'HI', eqMid: 'MID', eqLo: 'LO', trim: 'TRIM', filter: 'FILT', pitch: 'PITCH' };
    h += v.knobs.map((k) => row(tags[k.role], k)).join('') + v.extra.map((k) => row(tags[k.role], k)).join('');
    if (v.toggles.length) h += '<div class="tg">' + v.toggles.map((t) => {
      const lbl = t.target === 'cmap-sel' ? val('cmap-sel') : TOG[t.target] || '—';
      return `<span class="b${t.target && togOn(t.target) ? ' on' : ''}${t.i === v.hold ? ' held' : ''}${t.target ? '' : ' off'}" data-a="tap" ${D} data-i="${t.i}">${t.i + 1} ${esc(lbl)}</span>`;
    }).join('') + '</div>';
    if (st.pads && v.pads.length) {
      const cur = perf.two() ? perf.end[v.deck] : midi.last;
      h += '<div class="pads" title="Click: recall · hold 1 s or Shift+click: save">' + v.pads.map((s) =>
        `<span class="b${midi.presets[s] ? ' full' : ''}${s === cur ? ' cur' : ''}" data-a="pad" ${D} data-i="${s % 8}">${s + 1}</span>`).join('') + '</div>';
    }
    return h + '</div>';
  }
  function render() {
    const md = MAIN[prm.mode] ? prm.mode : 'gs', gs = md === 'gs', perf = midi.perf;
    top.textContent = (gs ? 'Stirred RD · ' + RD[prm.kin].name : TITLE[md]) + ' · ' + $('fps').textContent;
    let h = `<div class="ln"><span class="dot" style="opacity:${feat.flash > 0.05 ? 1 : 0.2}"></span>` +
      (audio.buffer ? `<span class="b pl" data-a="play" title="Play / pause (Space)">${audio.playing ? '<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-label="Pause"><path d="M2 1h4v12H2zm6 0h4v12H8z"/></svg>' : '▶'}</span><span class="tr">${esc(audio.name)}</span><span class="dim">${esc($('time').textContent)}</span>`
        : '<span class="dim">No song loaded</span>') + '</div>';
    const live = perf && (midi.connected || perf.vis('A') || perf.vis('B'));   // decks can be set from the panel too
    const views = live ? ['A', 'B'].map((d) => perf.view(d)) : [];
    if (!views.some((v) => v.vis)) {            // no deck on the visualizer: the main knobs and switches
      h += '<div class="dk">' + MAIN[md].map((t) => row('', { target: t, caught: true })).join('') +
        '<div class="tg">' + TOGS[md].map((t) => `<span class="b${togOn(t) ? ' on' : ''}" data-a="chk" data-t="${t}">${TOG[t]}</span>`).join('') + '</div></div>';
    }
    if (st.pads && !views.some((v) => v.vis && v.pads.length)) {   // no deck pads on screen: all 16 slots + Save
      h += '<div class="dk"><div class="pads' + (arm ? ' arm' : '') + '" title="Click: recall · Shift+click or hold 1 s: save">' +
        Array.from({ length: 16 }, (_, i) => `<span class="b${midi.presets[i] ? ' full' : ''}${i === midi.last ? ' cur' : ''}" data-a="slot" data-i="${i}">${i + 1}</span>`).join('') +
        `</div><div class="tg"><span class="b${arm ? ' on' : ''}" data-a="arm">${arm ? 'Cancel' : 'Save current settings…'}</span>` +
        (arm ? '<span class="hint">click a slot to save into</span>' : '') + '</div></div>';
    }
    const info = [gs ? 'F, k ' + (prm.audioFK ? 'by music' : 'manual') : null, val(CMAPSEL[md]), prm.drive > 0 ? 'drive ' + prm.drive.toFixed(2) : null];
    h += `<div class="ln dim">${esc(info.filter(Boolean).join(' · '))}</div>`;
    if (live) {
      if (!Object.keys(perf.roles).length) h += '<div class="ln dim">MIDI connected · no guided setup yet</div>';
      h += views.map((v) => deck(v, perf)).join('');
      const x = perf.xfView();
      if (x) h += `<div class="xf" title="Crossfader: drag to morph"><span>${x.a === null ? '–' : x.a + 1}</span><span class="bar" data-a="xf"><u style="left:${pct(x.x)}%"></u></span><span>${x.b === null ? '–' : x.b + 1}</span></div>`;
    }
    if (h !== shown) { shown = h; body.innerHTML = h; }
    if (pop && pop.closed) dock();
  }

  function say(s) { toast.textContent = s; toast.classList.add('on'); clearTimeout(toastT); toastT = setTimeout(() => toast.classList.remove('on'), 2200); }
  function set(on) {
    st.on = on; save();
    document.body.classList.toggle('vj', on);
    if (!on && pop) dock();
    root.hidden = !on;
    clearInterval(timer); timer = 0; shown = '';
    if (on) { timer = setInterval(render, 100); render(); }
    $('midiHud').hidden = true;
    midi.hudHook = on ? (s) => (say(s), true) : null;   // toasts go to the VJ panel, not the picture
  }
  // keys typed in the pop-out window act as if typed in the main one
  function fwd(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Space') e.preventDefault();
    dispatchEvent(new KeyboardEvent('keydown', { key: e.key, code: e.code, shiftKey: e.shiftKey }));
  }
  function popOut() {
    const w = open('', 'musical-pdes-vj', 'popup,width=380,height=680');
    if (!w) return say('The browser blocked the pop-out window: allow pop-ups for this page.');
    const d = w.document;
    d.head.innerHTML = '<meta charset="utf-8"><title>Musical PDEs · VJ</title><style>' + $('vjcss').textContent +
      'body{margin:0;background:#18191c;overflow:auto}#vj{position:static;width:auto;border:0;background:none;font-size:13px}</style>';
    d.body.innerHTML = ''; d.body.appendChild(root);   // the node moves (listeners and refs stay valid)
    w.addEventListener('keydown', fwd);
    pop = w; popB.textContent = 'Dock'; root.hidden = false;
  }
  function dock() {
    const w = pop; pop = null;
    document.body.appendChild(root); popB.textContent = 'Pop out';
    root.hidden = !st.on;
    if (w && !w.closed) w.close();
  }

  // Mouse: everything in the body acts on pointer-down (the body is re-rendered 10 times a second, so a
  // click whose down and up land on different nodes would be lost). Bars drag; pads act on release
  // (held ≥ 1 s or Shift = save, like the controller).
  const drag = (e, el, f) => {
    const r = el.getBoundingClientRect(), doc = root.ownerDocument;
    const at = (ev: any) => f(Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)));
    const mv = (ev: any) => at(ev), up = () => { doc.removeEventListener('pointermove', mv); doc.removeEventListener('pointerup', up); };
    doc.addEventListener('pointermove', mv); doc.addEventListener('pointerup', up); at(e);
  };
  body.addEventListener('pointerdown', (e: any) => {
    const el = e.target.closest('[data-a]'); if (!el || e.button !== 0) return;
    e.preventDefault();
    const a = el.dataset.a, d = el.dataset.d, i = +el.dataset.i, perf = midi.perf;
    if (a === 'bar') { const t = el.dataset.t; drag(e, el, (x) => midi.io.set(t, x)); }
    else if (a === 'xf') drag(e, el, (x) => perf.xfade(x));
    else if (a === 'chk') midi.io.press(el.dataset.t);
    else if (a === 'play') togglePlay();
    else if (a === 'mode') perf.setMode(d, !perf.vis(d));
    else if (a === 'page') perf.setPage(d, i);
    else if (a === 'tap') perf.tap(d, i);
    else if (a === 'arm') arm = !arm;
    else if (a === 'slot') {
      const t0 = performance.now(), sh = e.shiftKey, doc = root.ownerDocument;
      doc.addEventListener('pointerup', () => {
        if (arm || sh || performance.now() - t0 >= 1000 * PERF.HOLD_SAVE) { midi.savePreset(i); arm = false; } else midi.recallPreset(i);
        shown = ''; render();
      }, { once: true });
      return;
    }
    else if (a === 'pad') {
      const t0 = performance.now(), sh = e.shiftKey, doc = root.ownerDocument;
      doc.addEventListener('pointerup', () => perf.pad(d, i, sh || performance.now() - t0 >= 1000 * PERF.HOLD_SAVE), { once: true });
      return;
    }
    shown = ''; render();
  });
  root.addEventListener('click', (e: any) => {
    const b = e.target.closest('button'); if (!b) return;
    if (b === popB) pop ? dock() : popOut();
    else if (b === padsB) { st.pads = !st.pads; save(); b.setAttribute('aria-pressed', st.pads); shown = ''; render(); }
    else if (b.id === 'vjExit') set(false);
  });
  padsB.setAttribute('aria-pressed', st.pads);
  $('vjBtn').addEventListener('click', () => set(true));
  addEventListener('keydown', (e: any) => {
    if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'v' || e.key === 'V') set(!st.on);
    else if (e.key === 'Escape' && arm) { arm = false; shown = ''; render(); }
  });
  addEventListener('pagehide', () => { if (pop && !pop.closed) pop.close(); });
  if (st.on) set(true);
  return { set, get on() { return st.on; }, get popped() { return !!pop; }, popOut, dock, render, say };
})();
window.__viz.vj = vj;
