// Scenes: complete ready-made starting points, one level above the Look presets (appearance only) and the numbered
// presets (simulation sliders only). A scene sets every control of the panel: what it lists, and the page's defaults
// for the rest. It leaves alone the song, everything in Studio, a loaded image, the grid and particle counts, and MIDI.
import { $ } from './config.ts';
import { COLORMAPS, surfaceLooks } from './shaders.ts';
import { freshKap, freshMan } from './state.ts';
import { wgActive, wgx } from './gpu.ts';
import { applySettings, captureSettings, defaultSettings, studio } from './studio.ts';
import { list, type Scene } from './scenelist.ts';

const KEEP = ['img', 'imgK', 'imgH', 'imgR', 'imgInv', 'sandImage', 'cgr', 'trN', 'drive', 'swirl'];
const LOOK = ['material', 'motion', 'lighting', 'relief', 'multiScale', 'curvature', 'occlusion', 'bloom'];

function settingsOf(s: Scene) {
  const all: any = defaultSettings(), c = all.controls;
  for (const id of KEEP) delete c[id];
  const [, palette, ...values] = surfaceLooks.find(([name]) => name === s.look);
  LOOK.forEach((id, i) => { c[id] = String(values[i]); });
  const colors = COLORMAPS.findIndex(([name]) => name === (s.colors || palette));
  for (const id of ['cmap-sel', 'mcmap-sel', 'ccmap-sel']) c[id] = String(colors);
  c['mode-sel'] = s.mode;
  if (s.kin) c['kin-sel'] = s.kin;
  for (const [id, v] of Object.entries(s.set)) {
    if (!(id in c)) throw Error(`Scene ${s.name}: no setting called ${id}`);
    c[id] = typeof v === 'boolean' ? v : String(v);
  }
  if (s.man) { all.audioFK = false; all.man = { ...freshMan(), [s.kin]: s.man }; }
  if (s.swing != null) all.kapM = { ...freshKap(), [s.kin]: s.swing };
  all.mod = s.mod;
  return all;
}

export const scenes = (() => {
  const box = $('scenes'), host = $('sceneList'), openers = document.querySelectorAll<HTMLElement>('#scenesBtn,[data-forward=scenesBtn]');
  let mine = null, current = '', applied = '';   // mine: the settings before the first scene; applied: the state the last one left

  // The settings as text, without the sliders that Studio's lanes are moving.
  function state() {
    const s = captureSettings();
    for (const l of studio.data.lanes) delete s.controls[l.id];
    return JSON.stringify([Object.entries(s.controls).sort(), s.man, s.kapM, s.audioFK, s.mod]);   // sorted: switching mode moves controls in the page
  }
  function mark() {
    Array.from(host.children).forEach((b: any) => b.setAttribute('aria-pressed', String(b.dataset.scene === current)));
    $('sceneBack').hidden = !mine;
  }
  function put(settings) {
    let missed: string[] = [];
    studio.quietly(() => { missed = applySettings(settings); });
    if (missed.length) console.warn('Scene settings that did not take:', missed);
  }
  function apply(name: string) {
    const s = list.find((x) => x.name === name);
    if (!s) throw Error('No scene called ' + name);
    // Trying several in a row keeps the first settings; changing something by hand in between makes those the ones to go back to.
    if (!mine || state() !== applied) mine = captureSettings();
    put(settingsOf(s));
    current = name; applied = state();
    mark();
  }
  function back() {
    if (!mine) return;
    put(mine);
    mine = null; current = ''; mark();
  }

  const still = matchMedia('(prefers-reduced-motion: reduce)');
  for (const s of list) {
    const b = document.createElement('button'), pic = document.createElement('span'), img = document.createElement('img');
    const name = document.createElement('strong'), note = document.createElement('small');
    b.dataset.scene = s.name; img.src = s.still; img.alt = ''; name.textContent = s.name; note.textContent = s.note;
    pic.append(img); b.append(pic, name, note); host.append(b);
    b.onclick = () => apply(s.name);
    const play = () => {
      if (still.matches || pic.querySelector('video')) return;
      const v = document.createElement('video');
      v.muted = v.loop = v.playsInline = true; v.src = s.clip;
      pic.append(v); v.play().catch(() => v.remove());   // no preview: the still stays
    };
    const stop = () => pic.querySelector('video')?.remove();
    b.onpointerenter = b.onfocus = play;
    b.onpointerleave = b.onblur = stop;
  }

  function open(on: boolean) {
    if (on && !$('info').hidden) $('infoClose').click();   // the guide would cover part of the strip
    box.hidden = !on;
    openers.forEach((b) => b.setAttribute('aria-expanded', String(on)));
    if (!on) return;
    if (current && state() !== applied) current = '';
    mark();
    $('sceneNote').textContent = 'Click one to try it. It sets the whole sidebar. Your song and Studio timeline stay as they are.';
    wgx.ready.then(() => { if (!wgActive()) $('sceneNote').textContent += ' The 3D scenes look flat here, because this browser has no WebGPU.'; });
  }
  $('scenesBtn').onclick = () => open(box.hidden);
  $('sceneClose').onclick = () => { open(false); [...openers].find((b) => b.offsetWidth)?.focus(); };
  $('sceneBack').onclick = back;
  addEventListener('keydown', (e: any) => {
    if (e.key === 'Escape' && box.offsetWidth && box.contains(document.activeElement)) { e.stopImmediatePropagation(); $('sceneClose').click(); }
  }, true);
  mark();
  return { list, apply, back, open, settingsOf };
})();
window.__viz.scenes = scenes;
