import './midiui.ts';   // load order: the previous module first (see src/main.ts)
import { DawClock, CLOCKS, noteStrength } from './dawclock.ts';
import { midiParse } from './midi.ts';
import { $, clamp } from './config.ts';
import { audio, offline } from './audio.ts';
import { hooks, renderState, sim, trial } from './state.ts';
import { ui } from './ui.ts';
import { midi } from './midiui.ts';

// ---------------------------------------------------------------------------
// Ableton Live or another DAW on one MIDI port (src/dawclock.ts has the clock logic).
// - Follow playback: the loaded song (the DAW's own export) plays, stops and seeks with the DAW. The DAW's sound is the one
//   heard, so ours is muted, and it runs LEAD ahead because the picture trails the analysis by that much
//   (audio.delay in src/audio.ts makes up for it when we are the one heard).
// - Kick notes: notes on one channel are the kicks, instead of the detector or Studio's kick track (hooks.note in
//   src/studio.ts; it also records them while armed). Without a song playing they trigger a hand kick.
// - Everything else on the port goes through Learn as usual, but without knob pickup (automation is meant to jump)
//   and without LED feedback (a virtual cable would send it straight back to us): see dawDev in src/midiui.ts.
// ---------------------------------------------------------------------------
export const daw = (() => {
  const LS = 'stp.daw.v1', LEAD = 0.06, SLACK = 0.04;   // s: corrected when further off than SLACK
  const st = { port: '', follow: true, mute: true, ch: 0, note: null as number | null, bar: 1, ms: 0 };
  try { Object.assign(st, JSON.parse(localStorage.getItem(LS))); } catch {}
  const save = () => { try { localStorage.setItem(LS, JSON.stringify(st)); } catch {} };
  let clock = new DawClock(), heard = 0, names: string[] = [], muted = false;
  const busy = () => offline.on || renderState.on || !!trial;   // a render or the lab owns the song
  const origin = () => Math.round((st.bar - 1) * 4 * CLOCKS);
  const songTime = (t: number) => { const s = clock.songTime(t, hooks.gridBpm?.() ?? null, origin()); return s === null ? null : s + st.ms / 1000; };

  function mute() {   // only ever undoes its own muting (the lab uses the same gain)
    const on = !!st.port && st.follow && st.mute && midi.present(st.port);
    if (on === muted || !audio.monitor || busy()) return;
    audio.monitor.gain.value = on ? 0 : 1; muted = on;
  }
  function sync(t: number, force = false) {
    if (!st.follow || !audio.buffer || busy()) return;
    if (!audio.ctx || audio.ctx.state !== 'running') { audio.init().then(mute); return; }   // the next check starts it
    mute();
    const s = songTime(t); if (s === null) return;
    const at = s + LEAD + (performance.now() / 1000 - t);
    if (at < 0 || at >= audio.duration) { if (audio.playing) { audio.pause(); audio.offset = at < 0 ? 0 : audio.duration; ui.sync(); } return; }
    if (force || !audio.playing || Math.abs(audio.time - at) > SLACK) {
      const was = audio.playing;
      if (force || !was) hooks.jump?.(at);
      audio.play(at); if (!was) ui.sync();
    }
  }
  // every message from any port; true: it was ours
  function message(dev: string, d: ArrayLike<number>, t: number) {
    if (!st.port || dev !== st.port) return false;
    if (d[0] >= 0xf0) {
      const e = clock.handle(d, t);
      if (d[0] === 0xf8) heard = t;
      if (e === 'play') sync(t, true);
      else if (e === 'clock') { if (clock.running && clock.next % 6 === 0) sync(t); }
      else if (e === 'stop') { if (st.follow && audio.playing && !busy()) { audio.pause(); ui.sync(); } }
      else if (e === 'locate' && st.follow && audio.buffer && !audio.playing && !busy()) { const s = songTime(t); if (s !== null) audio.offset = clamp(s, 0, audio.duration); }
      return true;
    }
    if (!st.ch) return false;
    const m: any = midiParse(d);
    if (!m || m.type !== 'note' || m.ch !== st.ch || (st.note !== null && m.num !== st.note)) return false;
    if (m.on && !busy()) { const s = noteStrength(m.v); if (!hooks.note?.(s, LEAD + Math.max(0, performance.now() / 1000 - t))) sim.padKick = Math.max(sim.padKick, s); }
    return true;
  }

  // ---- panel ----
  function ports(list: string[]) {
    names = list;
    const s = $('midiDawPort'), all = [...new Set([...names, ...(st.port ? [st.port] : [])])];
    s.replaceChildren(new Option('Off', ''), ...all.map((n) => new Option(names.includes(n) ? n : n + ' (not connected)', n)));
    s.value = st.port; show(); mute();
  }
  function show() {
    $('midiDawSet').hidden = !st.port;
    const now = performance.now() / 1000, on = now - heard < 0.5, b = clock.bpm, q = Math.max(0, clock.next - 1);
    $('midiDawState').textContent = !st.port ? '' : !midi.present(st.port) ? 'Press Connect to open this port.'
      : !on ? 'No clock yet. Turn on Sync for this port in the DAW, then press play there.'
      : `${b ? b.toFixed(1) + ' BPM' : 'Measuring the tempo…'} · ${clock.running ? `bar ${Math.floor(q / 96) + 1}.${Math.floor(q / 24) % 4 + 1}` : 'stopped'}` +
        (st.follow && !audio.buffer ? ' · load the exported song to follow it' : '');
    $('midiDawGrid').disabled = !(on && b && audio.buffer);
  }
  const port = $('midiDawPort'), ch = $('midiDawCh'), note = $('midiDawNote');
  for (let i = 1; i <= 16; i++) ch.add(new Option('Channel ' + i, String(i)));
  $('midiDawFollow').checked = st.follow; $('midiDawMute').checked = st.mute; ch.value = String(st.ch); note.value = st.note ?? ''; $('midiDawBar').value = st.bar; $('midiDawMs').value = st.ms;
  const changed = () => { midi.dawDev = st.port; note.disabled = !st.ch; save(); show(); mute(); };
  port.addEventListener('change', () => { st.port = port.value; clock = new DawClock(); heard = 0; if (st.port) audio.init().then(mute); changed(); });
  $('midiDawFollow').addEventListener('change', (e: any) => { st.follow = e.target.checked; changed(); });
  $('midiDawMute').addEventListener('change', (e: any) => { st.mute = e.target.checked; changed(); });
  ch.addEventListener('change', () => { st.ch = +ch.value; changed(); });
  note.addEventListener('change', () => { st.note = note.value === '' ? null : clamp(Math.round(+note.value), 0, 127); note.value = st.note ?? ''; changed(); });
  $('midiDawBar').addEventListener('change', (e: any) => { st.bar = Math.max(1, +e.target.value || 1); e.target.value = st.bar; changed(); });
  $('midiDawMs').addEventListener('change', (e: any) => { st.ms = clamp(+e.target.value || 0, -2000, 2000); e.target.value = st.ms; changed(); });
  // the DAW's bars start where the file does (or later, if the file was exported from a later bar)
  $('midiDawGrid').addEventListener('click', () => { if (clock.bpm) hooks.setGrid?.(+clock.bpm.toFixed(2), st.ms / 1000); });
  midi.dawHook = message; midi.onPorts = ports;
  ports([]); changed();
  setInterval(show, 250);
  return { get clock() { return clock; }, get state() { return st; }, get muted() { return muted; }, songTime, get kicks() { return !!st.port && !!st.ch && midi.present(st.port); } };
})();
window.__viz.daw = daw;
