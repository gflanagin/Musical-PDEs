// The panel and bottom bar: control bindings, meters, the (p, q) map, waveform, song / image / demo loading.
import './sim.ts';   // load order: the previous module first (see src/main.ts)
import { RD, RD_IDS } from './rd.ts';
import { MFG } from './mfg.ts';
import { sections } from './music.ts';
import { $, BAND_NAMES, NGS, SHELLS } from './config.ts';
import { audio, feat, makeDemo } from './audio.ts';
import { COLORMAPS, cmapData, surfaceLooks } from './shaders.ts';
import { P0, fluid, guard, prm, renderState, sim, spatialMaps } from './state.ts';
import { KP, P, canvas, renderReady, imgMask, imgS, imgSeed, imgUpload, mfg, parts, plate, pourSand, reseed, state, trail, wave } from './gpu.ts';
import { analyzedSong, bassReturns, chooseFK, reseedAll, retuneBands, setMode, step, forgetCrossings } from './sim.ts';
import { isDesktop, fullscreen as desktopFullscreen } from './desktop.ts';

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------
export const ui: any = {
  meters: [],
  init() {
    $('gains').innerHTML = BAND_NAMES.map((n, i) => `
      <div class="row m">
        <label for="g${i}">${n} <small>k=${SHELLS[i]}</small></label>
        <input type="range" id="g${i}" min="0" max="3" step="0.05" value="${P0.gain[i]}">
        <output id="g${i}v"></output>
        <div class="tr" aria-hidden="true"><i id="mb${i}"></i></div>
      </div>`).join('');
    this.meters = BAND_NAMES.map((_, i) => $('mb' + i));
    // collapsible sections; which ones are open is remembered across visits
    let secOpen = {}; try { secOpen = JSON.parse(localStorage.getItem('stp.panel.v2')) || {}; } catch (e) {}
    document.querySelectorAll<HTMLElement>('.sec').forEach((s) => {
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
      const hint = `Lower k makes larger shapes. Meters show the final k (1 to ${max}).`;
      const vortex = id === 'eddy';
      const info = vortex ? '<span class="waveHelp" tabindex="0" role="img" aria-label="About vortex wavenumbers" aria-describedby="eddyHint">i</span>' : '';
      panel.innerHTML = `<p class="sub2">${label} wavenumber per band${info}</p>` +
        (vortex ? `<div id="eddyHint" class="st-info" role="tooltip" popover="manual">${hint}</div>` : `<p class="sub">${hint}</p>`) +
        BAND_NAMES.map((name, i) => {
          const key = id + 'K' + i;
          return `<div class="row"><label for="${key}">${name}</label><input type="range" id="${key}" aria-label="${label} wavenumber for ${name}" min="1" max="${max}" step="1" value="${SHELLS[i]}"><output id="${key}v"></output></div>`;
        }).join('') + `<div class="chips"><button>Reset ${label.toLowerCase()} scale and bands</button></div>`;
      if (vortex) {
        const icon = panel.querySelector('.waveHelp'), tip = $('eddyHint');
        const show = () => {
          const r = icon.getBoundingClientRect();
          if (!tip.matches(':popover-open')) tip.showPopover();
          tip.style.left = Math.max(6, Math.min(r.right - tip.offsetWidth, innerWidth - tip.offsetWidth - 6)) + 'px';
          tip.style.top = (r.top > tip.offsetHeight + 12 ? r.top - tip.offsetHeight - 6 : r.bottom + 6) + 'px';
        };
        const hide = () => { if (tip.matches(':popover-open')) tip.hidePopover(); };
        icon.onmouseenter = show;
        icon.onmouseleave = icon.onblur = hide;
        icon.onfocus = () => { if (icon.matches(':focus-visible')) show(); };
        icon.onkeydown = e => { if (e.key === 'Escape') hide(); };
        $('panel').addEventListener('scroll', hide, true);
      }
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
    $('flowPulse').addEventListener('change', (e: any) => (prm.flowPulse = e.target.checked));
    bind('rLo', 'rLo', (v) => v + '/s', (s) => parseInt(s, 10)); bind('rHi', 'rHi', (v) => v + '/s', (s) => parseInt(s, 10));
    bind('beta', 'beta', (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v) + '/s', (s) => parseInt(s, 10));
    // the reaction change adds to the idle rate at a crest, so 0 keeps the idle rate there
    $('betaIdle').addEventListener('click', () => { const b = $('beta'); b.value = 0; b.dispatchEvent(new Event('input')); });
    bind('wfill', 'wfill', (v) => (v ? (v < 0 ? '−' : '+') + Math.abs(v) + '/s' : 'off'));   // − erases, + fills
    bind('wpush', 'wpush', (v) => (v ? v + '/s' : 'off'), (s) => parseInt(s, 10));
    bind('alphaMax', 'alphaMax', (v) => v.toFixed(2)); bind('wspeed', 'wspeed', (v) => v.toFixed(2));
    for (const id of ['pulse', 'waves', 'showWaves', 'wrip']) $(id).addEventListener('change', (e: any) => (prm[id] = e.target.checked)); bind('zoom', 'zoom', zfmt, (s) => 2 ** parseFloat(s));
    for (let i = 0; i < 6; i++) { const el = $('g' + i), out = $('g' + i + 'v');
      const set = () => { prm.gain[i] = parseFloat(el.value); out.textContent = prm.gain[i].toFixed(2) + '×'; };
      el.addEventListener('input', set); set(); }
    $('gainReset').addEventListener('click', () => { for (let i = 0; i < 6; i++) { $('g' + i).value = P0.gain[i]; $('g' + i).dispatchEvent(new Event('input')); } });
    bind('btopk', 'btopk', (v) => String(v), (s) => parseInt(s, 10));
    $('btop').addEventListener('change', (e: any) => (prm.btop = e.target.checked));
    // manual (p, q) and the ω swing are kept per kinetics (prm.man, prm.kapM); setKin re-ranges the sliders
    const fmtP = (v) => v.toFixed(RD[prm.kin].fmt);
    for (const [id, j] of [['fF', 0], ['fk', 1]] as [string, number][]) $(id).addEventListener('input', () => { if (prm.audioFK && audio.playing) return;
      prm.man[prm.kin][j] = parseFloat($(id).value); $(id + 'v').textContent = fmtP(prm.man[prm.kin][j]); });
    $('kap').addEventListener('input', () => { prm.kapM[prm.kin] = parseFloat($('kap').value); $('kapv').textContent = prm.kapM[prm.kin].toFixed(RD[prm.kin].fmt + 1); });
    $('kin-sel').innerHTML = RD_IDS.map((id) => `<option value="${id}">${RD[id].name}</option>`).join('');
    bind('mtau', 'mtau', (v) => v.toFixed(1) + '/s'); bind('meps', 'meps', (v) => v.toFixed(2)); bind('mon', 'mon', (v) => v.toFixed(2));
    bind('mtopk', 'mtopk', (v) => String(v), (s) => parseInt(s, 10)); bind('mlam2', 'mlam2', (v) => v.toFixed(3));
    for (const id of ['mcomp', 'mcap']) { $(id).addEventListener('change', (e: any) => (prm[id] = e.target.checked)); prm[id] = $(id).checked; } bind('mzoom', 'mzoom', zfmt, (s) => 2 ** parseFloat(s));
    $('mpulse').addEventListener('change', (e: any) => (prm.mpulse = e.target.checked)); prm.mpulse = $('mpulse').checked;
    for (const id of ['mwaves', 'mwshow']) { $(id).addEventListener('change', (e: any) => (prm[id] = e.target.checked)); prm[id] = $(id).checked; }
    bind('mwpush', 'mwpush', (v) => (v ? v + '/s' : 'off'), (s) => parseInt(s, 10)); bind('mwspeed', 'mwspeed', (v) => v.toFixed(2));
    $('mview').addEventListener('change', (e: any) => (prm.mview = +e.target.value)); prm.mview = +$('mview').value;
    // flow tracers (View section of the stirred mode)
    bind('trTau', 'trTau', (v) => (v ? v.toFixed(2) + 's' : 'off')); bind('trA', 'trA', (v) => v.toFixed(2));
    for (const id of ['trN', 'trCol']) { $(id).addEventListener('change', (e: any) => (prm[id] = +e.target.value)); prm[id] = +$(id).value; }
    // image (logo): Image… in the bar or the panel loads one; the option row turns its regime map on and off
    bind('imgK', 'imgK', (v) => v.toFixed(2));
    bind('imgH', 'imgH', (v) => v.toFixed(2));
    bind('imgR', 'imgR', (v) => (v > 0 ? v.toFixed(1) + '/s' : 'off'));
    // with no image loaded, a click asks for one; a preset or MIDI turning it on is ignored
    $('img').addEventListener('change', (e: any) => { prm.img = e.target.checked; if (prm.img && !imgS.has) { if (e.isTrusted) $('imgFile').click(); else imgSync(); } });
    $('imgFile').addEventListener('cancel', imgSync);
    $('imgInv').addEventListener('change', (e: any) => { prm.imgInv = e.target.checked; imgSave(); });
    for (const id of ['sandLoad', 'imgLoad']) $(id).addEventListener('click', () => $('imgFile').click());
    $('imgFile').addEventListener('change', (e: any) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadImage(f); else imgSync(); });
    $('imgSeed').addEventListener('click', () => (prm.mode === 'cla' ? renderReady() && imgS.has && pourSand(true) : imgSeed()));
    $('imgClear').addEventListener('click', imgClear);
    // Chladni plate
    bind('cN', 'cN', (v) => String(v), (x) => parseInt(x, 10)); bind('cfs', 'cfs', (v) => v.toFixed(2) + '×'); bind('cgam', 'cgam', (v) => v.toFixed(0) + ' Hz');
    bind('ckap', 'ckap', (v) => v.toFixed(2)); bind('cchi', 'cchi', (v) => v.toFixed(2)); bind('cknock', 'cknock', (v) => v.toFixed(2));
    bind('cstir', 'cstir', (v) => (v ? v.toFixed(2) : 'off')); bind('csb', 'csb', (v) => v.toFixed(2)); bind('ctrail', 'ctrail', (v) => (v ? v.toFixed(2) + 's' : 'off'));
    bind('czoom', 'czoom', zfmt, (s) => 2 ** parseFloat(s));
    $('cgr').addEventListener('change', (e: any) => (prm.cgr = +e.target.value)); prm.cgr = +$('cgr').value;
    const stirSwitch = document.querySelector<HTMLInputElement>('[data-sand-switch]');
    const coupling = $('cstir');
    let lastCoupling = '1';
    coupling.addEventListener('input', () => {
      stirSwitch.checked = +coupling.value > 0;
      if (stirSwitch.checked) lastCoupling = coupling.value;
    });
    stirSwitch.onchange = () => {
      coupling.value = stirSwitch.checked ? lastCoupling : '0';
      coupling.dispatchEvent(new Event('input', {bubbles:true}));
    };
    $('sandClear').onclick = imgClear;
    $('sandImage').onchange = (event) => {
      if ($('sandImage').checked && !imgS.has) { imgSync(); if (event.isTrusted) $('imgFile').click(); return; }
      if (renderReady() && parts.kind === 'sand') pourSand($('sandImage').checked);
    };
    $('cSandImg').onclick = () => {
      $('sandImage').checked = true;
      if (renderReady() && parts.kind === 'sand') pourSand(true);
    };
    // colormap: one setting shared by all modes, shown in each mode's view section
    const cmSel = document.querySelectorAll<HTMLSelectElement>('.cmap-sel');
    const setCmap = (i) => { prm.cmap = i; sim.cm = cmapData(i); cmSel.forEach((s) => (s.value = String(i))); };
    cmSel.forEach((s) => { s.innerHTML = COLORMAPS.map(([n], i) => `<option value="${i}">${n}</option>`).join('');
      s.addEventListener('change', (e: any) => setCmap(+e.target.value)); });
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
    $('mode-sel').addEventListener('change', (e: any) => setMode(e.target.value)); setMode($('mode-sel').value);
    $('kin-sel').addEventListener('change', (e: any) => setKin(e.target.value));
    $('view-sel').addEventListener('change', (e: any) => (prm.view = +e.target.value));
    // (F, k): two-way switch; music shows the regime map, manual shows the sliders and presets
    const setFK = (music) => { prm.audioFK = music; $('fkMusic').setAttribute('aria-checked', String(music)); $('fkManual').setAttribute('aria-checked', String(!music));
      $('persist').disabled = $('turing').disabled = !music;
      $('fkb').classList.toggle('man', !music); this.sync(); };
    this.setFK = setFK;
    const showMap = () => { mapC.hidden = !$('fkMap').checked; };
    try { $('fkMap').checked = localStorage.getItem('stp.map') !== 'off'; } catch {}
    $('fkMap').addEventListener('change', () => { showMap(); try { localStorage.setItem('stp.map', mapC.hidden ? 'off' : 'on'); } catch {} });
    showMap();
    $('fkMusic').addEventListener('click', () => setFK(true)); $('fkManual').addEventListener('click', () => setFK(false));
    setFK(prm.audioFK);
    // info dialog: the longer explanations of the controls
    const info = $('info'); let infoFrom = null;
    const showInfo = (on) => { info.hidden = !on; if (on) { info.querySelector('.card').scrollTop = 0; infoFrom = document.activeElement; $('infoClose').focus(); } else if (infoFrom) infoFrom.focus(); };
    $('infoBtn').addEventListener('click', () => showInfo(true)); $('infoClose').addEventListener('click', () => showInfo(false));
    info.addEventListener('click', (e: any) => { if (e.target === info) showInfo(false); });
    this.showInfo = showInfo;
    $('splats').addEventListener('change', (e: any) => (prm.splats = e.target.checked));
    $('turing').addEventListener('change', (e: any) => {
      prm.turing=e.target.checked;
      $('turingNote').hidden=!prm.turing;
      if (!prm.turing) {
        forgetCrossings();
        $('turingNote').textContent='Load a song and use music mapping.';
      }
    });
    $('persist').addEventListener('change', (e: any) => { prm.persist=e.target.checked; });
    $('guard').addEventListener('change', (e: any) => (prm.guard = e.target.checked));
    // read toggles back from the DOM (browsers may restore form state on reload)
    for (const id of ['trk', 'trPush', 'cjump', 'cvib']) $(id).addEventListener('change', (e: any) => (prm[id] = e.target.checked));
    for (const [id, key] of [['pulse', 'pulse'], ['flowPulse', 'flowPulse'], ['waves', 'waves'], ['showWaves', 'showWaves'], ['wrip', 'wrip'], ['splats', 'splats'], ['guard', 'guard'], ['persist','persist'], ['turing','turing'], ['btop', 'btop'],
      ['trk', 'trk'], ['trPush', 'trPush'], ['img', 'img'], ['imgInv', 'imgInv'], ['cjump', 'cjump'], ['cvib', 'cvib']]) prm[key] = $(id).checked;
    $('turingNote').hidden=!prm.turing;
    prm.view = +$('view-sel').value;
    $('file').addEventListener('change', (e: any) => e.target.files[0] && loadFile(e.target.files[0]));
    $('demo').addEventListener('click', loadDemo);
    $('pick').addEventListener('click', () => $('file').click());
    $('play').addEventListener('click', togglePlay);
    waveform.sync();
    $('reseed').addEventListener('click', reseedAll);
    $('hide').addEventListener('click', () => toggleUI());
    $('fullBtn').addEventListener('click', () => toggleFull());
    addEventListener('fullscreenchange', () => syncFull(!!document.fullscreenElement));
    if (isDesktop) addEventListener('resize', () => desktopFullscreen().then(syncFull, () => {}));
    $('seek').addEventListener('input', (e: any) => { if (!audio.buffer) return; const t = +e.target.value * audio.duration; audio.playing ? audio.play(t) : (audio.offset = t); });
    $('presets').addEventListener('click', (e: any) => {
      const b = e.target.closest('.preset'); if (!b) return;
      const r = RD[prm.kin].presets.find((x) => x[0] === b.dataset.r); setFK(false);
      $('fF').value = r[1]; $('fk').value = r[2];
      $('fF').dispatchEvent(new Event('input')); $('fk').dispatchEvent(new Event('input'));
    });
    setKin($('kin-sel').value || prm.kin, true);
    addEventListener('keydown', (e: any) => {
      if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
      if (!info.hidden) { if (e.key === 'Escape') showInfo(false); return; }
      if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
      else if (e.key === 'h' || e.key === 'H') toggleUI();
      else if ((e.key === 'f' || e.key === 'F') && !e.ctrlKey && !e.metaKey && !e.altKey) toggleFull();
      else if (e.key === 'r' || e.key === 'R') reseedAll();
      else if (e.key === 'Escape' && isDesktop && isFull) toggleFull(false);   // as a browser's full screen does
    });
    addEventListener('dragover', (e: any) => { e.preventDefault(); document.body.classList.add('drag'); });
    addEventListener('dragleave', (e: any) => { if (!e.relatedTarget) document.body.classList.remove('drag'); });
    addEventListener('drop', (e: any) => { e.preventDefault(); document.body.classList.remove('drag'); const f = e.dataTransfer.files[0];
      if (f) (/^image\//.test(f.type) ? loadImage(f) : loadFile(f)); });
    document.querySelectorAll('input[type=range]').forEach(fillRange);
    addEventListener('input', (e: any) => { if (e.target.type === 'range') fillRange(e.target); });
    readMapColors();
    this.sync();
  },
  sync() {
    $('play').setAttribute('aria-label', audio.playing ? 'Pause' : 'Play');
    $('play').title = audio.playing ? 'Pause (Space)' : 'Play (Space)';
    $('play').disabled = !audio.buffer;
    waveform.sync();
    $('track').textContent = audio.buffer ? audio.name : 'No song loaded';
    const auto = prm.audioFK && audio.playing;
    $('fF').disabled = auto; $('fk').disabled = auto;
  },
  frame: 0,
  update(fps) {
    if (++this.frame % 3) return;
    this.syncFaders?.();
    if (audio.buffer) {
      const t = audio.time;
      $('seek').value = t / audio.duration;
      fillRange($('seek'));
      $('time').textContent = fmtT(t) + ' / ' + fmtT(audio.duration);
      waveform.progress(t / audio.duration);
    }
    if (prm.mode !== 'mfg') for (let b = 0; b < 6; b++) { const mm = this.meters[b].closest('.m'), on = sim.bGate[b] > 0.5;
      mm.classList.toggle('act', prm.btop && on); mm.classList.toggle('off', prm.btop && !on); }
    for (let b = 0; b < 6; b++) this.meters[b].style.width = (100 * feat.env[b]).toFixed(0) + '%';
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
      let on = 0; for (let b = 0; b < 6; b++) { const a = sim.mD[b] > MFG.T; on += +a; const mm = this.meters[b].closest('.m'); mm.classList.toggle('act', a); mm.classList.remove('off'); }
      if (mfg) { const s = mfg.st;
        $('mOn').textContent = on; $('mMax').textContent = s.mmax.toFixed(1); $('mRef').textContent = s.mref.toFixed(1);
        $('mN').textContent = s.n; $('mDt').textContent = s.dt.toFixed(3); $('mSlow').textContent = s.slow > 1 ? (100 / s.slow).toFixed(0) + '%' : '100%'; }
      $('fps').textContent = fps.toFixed(0) + ' fps'; $('dot').style.opacity = feat.flash > 0.05 ? 1 : 0.25;
      return;
    }

    const M = RD[prm.kin];
    $('rF').textContent = sim.F.toFixed(M.fmt); $('rk').textContent = sim.k.toFixed(M.fmt); $('rd').textContent = M.dist.f(sim.F, sim.k);
    const sp = fluid.speed ?? 1, fs = $('flowStatus');
    const speed = (100 * sp).toFixed(0) + '%';
    if (fs.textContent !== speed) fs.textContent = speed;
    if (fs.classList.contains('slow') !== (sp < 0.97)) {
      fs.classList.toggle('slow', sp < 0.97);
      fs.title = sp < 0.97 ? 'Flow is running below the requested speed. Choose a smaller grid to reduce GPU load.'
        : 'Percentage of requested flow speed';
    }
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
export const fmtT = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
export function toggleUI(force?) { document.body.classList.toggle('bare', force); }
// browser full screen for the whole page (the panels stay; H hides them); in the desktop app the window itself
let isFull = false;
function syncFull(on) { isFull = on; $('fullBtn').textContent = on ? 'Exit full screen' : 'Full screen'; }
export function toggleFull(on = !isFull) {
  if (isDesktop) desktopFullscreen(on).then(syncFull, () => {});
  else if (!on) document.exitFullscreen?.().catch(() => {});
  else document.documentElement.requestFullscreen?.().catch(() => {});
}

// parameter map of the current kinetics (x = q, y = p): its threshold curves, labels and the live point
// (Gray–Scott: the (k, F) plane with the saddle-node curve and the Pearson/Munafo regimes)
export const mapC = $('map'), mctx = mapC.getContext('2d');
// map colours follow the panel style (CSS --map-* variables); defaults are the original look
export const MAPC = { pt: '#7fe0ff', curve: 'rgba(255,214,120,.65)', trail: 'rgba(120,220,255,.55)' };
export function readMapColors() {
  const cs = getComputedStyle(document.body);
  MAPC.pt = cs.getPropertyValue('--map-pt').trim() || '#7fe0ff';
  MAPC.curve = cs.getPropertyValue('--map-curve').trim() || 'rgba(255,214,120,.65)';
  MAPC.trail = cs.getPropertyValue('--map-trail').trim() || 'rgba(120,220,255,.55)';
}
// slider fill: --p = how far the thumb is along the track, for styles that colour the filled part
// Fixed-resolution overview scales with the bar. Only the clip and cursor move during playback.
export const waveform = {
  buffer: null,
  sync() {
    $('timeline').classList.toggle('waves', !!audio.buffer);
    if (this.buffer !== audio.buffer) this.buffer = null;
    if (!audio.buffer) return;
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
export const fillRange = (el) => el.style.setProperty('--p', (100 * (el.value - el.min) / ((el.max - el.min) || 1)).toFixed(2) + '%');
export const tick = (v) => String(+v.toFixed(3));
export function drawMap() {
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
export function setKin(id, first?) {
  if (!RD[id]) id = 'gs';
  if (renderReady() && P) { try { KP(id); } catch (e) { console.error('kinetics unavailable:', id, e); id = 'gs'; } }
  const M = RD[id]; prm.kin = id; $('kin-sel').value = id; document.body.dataset.kin = id;
  $('fkh').textContent = id === 'gs' ? 'Feed (F) and loss (L)' : `(${M.P[0]}, ${M.P[1]})`;
  $('fFl').textContent = M.lbl[0]; $('fkl').textContent = M.lbl[1];
  for (const [el, r, v] of [[$('fF'), M.range[0], prm.man[id][0]], [$('fk'), M.range[1], prm.man[id][1]]]) {
    el.min = r[0]; el.max = r[1]; el.step = r[2]; el.value = v; fillRange(el); $(el.id + 'v').textContent = (+v).toFixed(M.fmt); }
  const kp = $('kap'); kp.min = M.swing[0]; kp.max = M.swing[1]; kp.step = M.swing[2]; kp.value = prm.kapM[id]; fillRange(kp);
  $('kapv').textContent = prm.kapM[id].toFixed(M.fmt + 1); $('kapl').textContent = id === 'gs' ? 'Loss swing' : M.P[1] + ' swing by ω';
  $('presets').innerHTML = M.presets.map(([n]) => `<button class="preset" data-r="${n}">${n}</button>`).join('');
  $('rFl').textContent = M.P[0]; $('rkl').textContent = M.P[1]; $('rdl').innerHTML = M.dist.lbl;
  const omega = '<br>ω<sub>t</sub> + u·∇ω = νΔω − μω + Σ<sub>b</sub> A<sub>b</sub>(t) f<sub>b</sub>';
  $('infoReaction').textContent = '(' + M.name + ')';
  $('eqRD').innerHTML = M.eq + (id === 'gs' ? omega : omega.replace('u·', 'v·'));
  mapC.setAttribute('aria-label', `${M.name} parameter map (${M.map.xl} across, ${M.map.yl} up) with its thresholds and the current point`);
  if (prm.mode === 'gs') $('sub').textContent = M.sub;
  sim.trail = []; [sim.F, sim.k] = chooseFK(false);
  if (!first) { reseed(); ui.sync(); }
}

// ---- image (logo) files: the processed mask is kept in localStorage (stp.img.v1) as a grey PNG ----
export const LSI = 'stp.img.v1';
export async function loadImage(file) {
  try {
    const bmp = await createImageBitmap(file);
    setImage(imgMask(bmp), file.name, true);
    $('status').textContent = '';
    if (prm.mode === 'cla') { $('sandImage').checked = true; if (renderReady() && parts.kind === 'sand') pourSand(true); return; }
    if (!prm.img) { $('img').checked = true; prm.img = true; }
    imgSeed();
  } catch (e) { console.error(e); $('status').textContent = 'Could not read that image. Try a PNG, JPEG, GIF, WebP or SVG.'; imgSync(); }
}
export function setImage(mask, name, save) { imgS.mask = mask; imgS.has = true; imgS.name = name; imgUpload(mask); if (save) imgSave(); imgSync(); }
export function imgSave() {
  try {
    if (!imgS.has) { localStorage.removeItem(LSI); return; }
    const n = NGS, cv = document.createElement('canvas'); cv.width = cv.height = n;
    const cx = cv.getContext('2d'), id = cx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) { const v = imgS.mask[i]; id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = v; id.data[4 * i + 3] = 255; }
    cx.putImageData(id, 0, 0);
    localStorage.setItem(LSI, JSON.stringify({ png: cv.toDataURL('image/png'), name: imgS.name, inv: prm.imgInv }));
  } catch (e) { console.warn('image not saved', e); }
}
export function imgRestore() {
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
export function imgClear() { imgS.has = false; imgS.mask = null; imgS.name = ''; imgUpload(null); imgSave(); imgSync(); }
export function imgSync() {
  $('imgName').textContent = imgS.has ? imgS.name : 'No image loaded.';
  if (!imgS.has) { $('img').checked = false; prm.img = false; }
  $('imgSeed').disabled = $('imgClear').disabled = !imgS.has;
  $('sandName').textContent = $('imgName').textContent;
  $('cSandImg').disabled = $('sandClear').disabled = !imgS.has;
  if (!imgS.has) $('sandImage').checked = false;
}

export async function loadFile(file) {
  try {
    await audio.init(); $('status').textContent = 'Decoding…';
    const buf = await audio.ctx.decodeAudioData(await file.arrayBuffer());
    audio.pause(); audio.buffer = buf; audio.loop = false; audio.name = file.name; audio.offset = 0;
    start(); window.track?.('play-own-file', 'Played own audio file', false);   // every song loaded
  } catch (e) { console.error(e); $('status').textContent = 'Could not decode that file. Try an mp3, wav, ogg or m4a.'; }
}
// Optional local demo song: a demo.mp3 next to index.html (git-ignored, never committed) replaces the
// synthesized track. Needs http(s); from file:// the fetch is skipped and the synth demo plays.
export const DEMO_FILE = 'demo.mp3', DEMO_NAME = 'Electrypnose – Awiwi (demo, loops)';
export let demoBuf = null, demoName = '';
export async function fetchDemoFile() {
  if (location.protocol === 'file:') return null;
  try {
    const r = await fetch(DEMO_FILE);
    if (!r.ok) return null;
    return await audio.ctx.decodeAudioData(await r.arrayBuffer());
  } catch (e) { return null; }
}
export async function loadDemo() {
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
export function resetSongState() {
  sim.support=0; sim.coverSlope=0; sim.coverTime=undefined;
  $('status').textContent = '';
  reseedAll(); feat.resetStats(); feat.bMin = 1; feat.bMax = 0; feat.brightMed = 0.3; plate.reset();
  audio.kickNode?.port.postMessage('reset'); feat.kickQ.length = 0;
}
export function startAt(offset) {
  resetSongState();
  audio.play(offset); ui.sync();
}
export function start() { startAt(0); }
export async function togglePlay() {
  if (!audio.buffer) return; await audio.init();
  audio.playing ? audio.pause() : audio.play(); ui.sync();
}

export function resize() {
  if (renderState.on) return;   // src/render.ts owns the canvas size while rendering
  const dpr = Math.min(1.5, devicePixelRatio || 1);
  // the window's size, not the element's: Studio shows the picture smaller but it is drawn (and recorded) in full
  const { clientWidth, clientHeight } = document.documentElement;
  canvas.width = Math.round(clientWidth * dpr); canvas.height = Math.round(clientHeight * dpr);
  const g = $('viewgpu'); if (g) { g.width = canvas.width; g.height = canvas.height; }
}
addEventListener('resize', resize); resize();
