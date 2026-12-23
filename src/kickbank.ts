import { $ } from './config.ts';
import { newType, slotOf, slots } from './kickmod.ts';
import type { Bank } from './kickmod.ts';

type Kick = [number,number,number?,import('./kickmod.ts').Route[]?];
export function kickBank(bank: () => Bank, kicks: () => Kick[], edit: () => Kick[], save: () => void, refresh: () => void, say: (s: string) => void) {
  const selected = new Set<Kick>();
  let anchor: Kick = null, editing = 0;
  const types = () => bank().types;
  const current = () => types()[slots[editing]];
  const list = $('kbList'), color = $('kbColor');
  const menu = document.createElement('div');
  menu.className = 'st-ctx'; menu.setAttribute('popover','auto'); menu.setAttribute('role','menu');
  $('studio').append(menu);
  function clear() { selected.clear(); anchor = null; }
  function reset() { clear(); editing = 0; menu.hidePopover?.(); }
  // The first mutation copies the detected track. Preserve selection through that copy.
  function remap(from: Kick[], to: Kick[]) {
    const prior = new Set(selected);
    selected.clear();
    from.forEach((k,i) => {
      if (prior.has(k)) selected.add(to[i]);
      if (anchor === k) anchor = to[i];
    });
  }
  function choose(i: number) {
    editing = i;
    render(); refresh();
  }
  function select(k: Kick, ev: MouseEvent) {
    const ks = kicks();
    const toggle = ev.shiftKey, range = ev.ctrlKey || ev.metaKey;   // Ctrl selects up to a kick, as on the lanes
    if (range && anchor && ks.includes(anchor)) {
      const a = ks.indexOf(anchor), b = ks.indexOf(k);
      if (!toggle) selected.clear();
      for (const q of ks.slice(Math.min(a,b), Math.max(a,b)+1)) selected.add(q);
    } else {
      if (!toggle) selected.clear();
      if (toggle && selected.has(k)) selected.delete(k); else selected.add(k);
      anchor = k;
    }
    if (!toggle && !range) choose(slotOf(bank(), k)); else { count(); refresh(); }
  }
  function assign(i: number) {
    if (!types()[slots[i]] || !selected.size) return;
    edit();
    for (const k of selected) k[2] = i;
    save(); choose(i);
  }
  function buttons(el: HTMLElement) {
    el.replaceChildren();
    slots.forEach((key,i) => {
      const type = types()[key]; if (!type) return;
      const b = document.createElement('button');
      b.style.color = type.color; b.textContent = (i+1)+' · '+type.name;
      b.title = 'Assign selection to '+type.name;
      b.setAttribute('aria-pressed', String(editing === i));
      b.onclick = () => { menu.hidePopover?.(); assign(i); };
      el.append(b);
    });
  }
  type Item = [label:string, run:() => void, off?:boolean, key?:string];
  function open(ev: MouseEvent, items: Item[]) {   // a right-click menu
    ev.preventDefault();
    menu.replaceChildren(...items.map(([label,run,off,key]) => {
      const b = document.createElement('button'); b.setAttribute('role','menuitem'); b.textContent = label; b.disabled = !!off;
      if (key) { const k = document.createElement('kbd'); k.textContent = /Mac/.test(navigator.platform) ? key.replace('Ctrl','Cmd') : key; b.append(k); }
      b.onclick = () => { menu.hidePopover(); run(); };
      return b;
    }));
    if (!menu.matches(':popover-open')) menu.showPopover();
    menu.style.left = Math.max(0,Math.min(ev.clientX,innerWidth-menu.offsetWidth-8))+'px';
    menu.style.top = Math.max(0,Math.min(ev.clientY,innerHeight-menu.offsetHeight-8))+'px';
  }
  function context(k: Kick, ev: MouseEvent, items: Item[]) {   // k: the kick under the pointer, if any
    if (k && !selected.has(k)) select(k, ev);
    open(ev, items);
    if (!k) return;
    const label = document.createElement('div'), set = document.createElement('div');
    label.className = 'st-dim'; label.textContent = 'Set kick type'; buttons(set); menu.append(label, set);
    menu.style.top = Math.max(0,Math.min(ev.clientY,innerHeight-menu.offsetHeight-8))+'px';
  }
  function pick(ks: Kick[]) { selected.clear(); for (const k of ks) selected.add(k); anchor = ks[0] || null; }
  function count() {
    $('kbCount').textContent = selected.size+' selected';
    $('kbTools').hidden = !kicks() || ($('ke').hidden && Object.keys(types()).length === 1 && !selected.size);
    for (const b of $('kbTypes').children) b.disabled = !selected.size;
  }
  function render() {
    const focused = list.contains(document.activeElement);
    list.replaceChildren();
    slots.forEach((key,i) => {
      const type = types()[key]; if (!type) return;
      const b = document.createElement('button'), dot = document.createElement('i');
      dot.style.background = type.color; b.append(dot, (i+1)+' · '+type.name);
      b.setAttribute('aria-pressed', String(editing === i)); b.title = 'Click to edit · double-click to rename · right-click for more';
      b.onclick = () => { choose(i); if (twice(type)) renameType(); };
      b.oncontextmenu = ev => open(ev, [['Rename', () => { choose(i); renameType(); }],
        ['Color…', () => paint(ev, type.color, v => { type.color = v; render(); save(); })],
        ['Duplicate', () => create(i), full()], [i ? 'Delete' : 'Delete (the first type always stays)', () => remove(i), !i]]);
      list.append(b);
    });
    if (focused) list.querySelector('[aria-pressed=true]')?.focus();
    $('kbNew').disabled = full();
    buttons($('kbTypes')); count();
  }
  const full = () => slots.every(key => types()[key]);
  function create(from = -1) {   // an empty type, or a copy of one with what its sections change
    const i = slots.findIndex(key => !types()[key]); if (i < 0) return;
    const old = types()[slots[from]], type = newType(i, old?.routes);
    if (old) {
      type.name = old.name.slice(0,27)+' copy';
      for (const r of bank().regions) if (r.overrides[slots[from]]) r.overrides[slots[i]] = structuredClone(r.overrides[slots[from]]);
    }
    types()[slots[i]] = type; choose(i); save(); if (!$('ke').hidden) renameType();
  }
  function remove(i: number) {
    const type = types()[slots[i]]; if (!i || !type) return;
    for (const k of kicks() || []) if (k[2] === i) k[2] = 0;
    for (const region of bank().regions) delete region.overrides[slots[i]];
    delete types()[slots[i]];
    choose(editing === i ? 0 : editing); save();
    say('Deleted '+type.name+'. Its kicks now use '+types().default.name+'.');
  }
  // a list entry becomes a text box until Enter, Escape or a click elsewhere
  function rename(b: HTMLElement, old: string, done: (name: string) => void) {
    const x = document.createElement('input'); let open = true;
    x.type = 'text'; x.maxLength = 32; x.value = old; x.setAttribute('aria-label', 'Name');
    const end = (keep: boolean) => {
      if (!open) return; open = false;
      const v = keep && x.value.trim() || old;
      if (v !== old) { const label = b.lastChild; label.textContent = label.textContent.slice(0, -old.length)+v; done(v); }
      b.hidden = false; x.remove();
    };
    x.onblur = () => end(true);
    x.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter' || e.key === 'Escape') { end(e.key === 'Enter'); refresh(); } };
    b.hidden = true; b.after(x); x.focus(); x.select();
  }
  function renameType() {
    const type = current(), b = list.querySelector('[aria-pressed=true]'); if (!b) return;
    rename(b, type.name, v => { type.name = v; buttons($('kbTypes')); count(); save(); });
  }
  // the lists are rebuilt on every click, which the browser does not count as a double-click
  let last: unknown = null, lastAt = 0;
  function twice(what: unknown) {
    const now = performance.now(), yes = what === last && now - lastAt < 450;
    last = yes ? null : what; lastAt = now; return yes;
  }
  function paint(ev: MouseEvent, value: string, done: (color: string) => void) {   // the browser's color picker, by the pointer
    color.style.left = ev.clientX+'px'; color.style.top = ev.clientY+'px';
    color.value = value; color.onchange = () => done(color.value); color.click();
  }
  $('kbNew').onclick = () => create();
  $('kbSelect').onchange = e => {
    const action = e.target.value, ks = kicks() || [];
    e.target.value = '';
    const start = Math.max(0, ks.indexOf(anchor));
    selected.clear();
    if (action === 'clear') anchor = null;
    else ks.forEach((k,i) => {
      if (action === 'all' || (action === 'type' && slotOf(bank(),k) === editing) ||
          (+action && i >= start && (i-start) % +action === 0)) selected.add(k);
    });
    count(); refresh(); e.target.blur?.();
  };
  $('stEditKick').addEventListener('click', () => render());
  return { choose, open, rename, twice, paint, pick, reset, remap, select, selected, context, render, assign, current, clear,
    get editing() { return editing; } };
}
