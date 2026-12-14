import { $ } from './config.ts';
import { newType, slotOf, slots } from './kickmod.ts';
import type { Bank } from './kickmod.ts';

type Kick = [number,number,number?,import('./kickmod.ts').Route[]?];
export function kickBank(bank: () => Bank, kicks: () => Kick[], edit: () => Kick[], save: () => void, refresh: () => void) {
  const selected = new Set<Kick>();
  let anchor: Kick = null, editing = 0, deleting = false;
  const types = () => bank().types;
  const current = () => types()[slots[editing]];
  const picker = $('kbEdit'), name = $('kbName'), color = $('kbColor'), remove = $('kbDelete');
  const menu = document.createElement('div');
  menu.className = 'st-bar'; menu.setAttribute('popover','auto');
  menu.style.cssText = 'position:fixed;inset:auto;margin:0;padding:6px;border:1px solid var(--line);border-radius:8px;background:#15181f;color:inherit;max-width:260px';
  $('studio').append(menu);
  function clear() { selected.clear(); anchor = null; }
  function reset() { clear(); editing = 0; deleting = false; menu.hidePopover?.(); }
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
    editing = i; deleting = false;
    render(); refresh();
  }
  function select(k: Kick, ev: MouseEvent) {
    const ks = kicks();
    const toggle = ev.ctrlKey || ev.metaKey;
    if (ev.shiftKey && anchor && ks.includes(anchor)) {
      const a = ks.indexOf(anchor), b = ks.indexOf(k);
      if (!toggle) selected.clear();
      for (const q of ks.slice(Math.min(a,b), Math.max(a,b)+1)) selected.add(q);
    } else {
      if (!toggle) selected.clear();
      if (toggle && selected.has(k)) selected.delete(k); else selected.add(k);
      anchor = k;
    }
    if (!toggle && !ev.shiftKey) choose(slotOf(bank(), k)); else { count(); refresh(); }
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
  function context(k: Kick, ev: MouseEvent) {
    if (!selected.has(k)) select(k, ev);
    if (!menu.showPopover) return;
    buttons(menu); menu.showPopover();
    menu.style.left = Math.max(0,Math.min(ev.clientX,innerWidth-menu.offsetWidth-8))+'px';
    menu.style.top = Math.max(0,Math.min(ev.clientY,innerHeight-menu.offsetHeight-8))+'px';
  }
  function count() {
    $('kbCount').textContent = selected.size+' selected';
    $('kbTools').hidden = !kicks() || ($('ke').hidden && Object.keys(types()).length === 1 && !selected.size);
    for (const b of $('kbTypes').children) b.disabled = !selected.size;
  }
  function render() {
    picker.replaceChildren();
    slots.forEach((key,i) => {
      if (types()[key]) picker.add(new Option((i+1)+' · '+types()[key].name,String(i)));
    });
    picker.value = String(editing);
    name.value = current().name; color.value = current().color;
    remove.disabled = !editing; remove.textContent = deleting ? 'Confirm move to 1 & delete' : 'Delete type';
    $('kbNew').disabled = $('kbCopy').disabled = picker.length >= slots.length;
    buttons($('kbTypes')); count();
  }
  function create(copy: boolean) {
    const i = slots.findIndex(key => !types()[key]); if (i < 0) return;
    const type = newType(i, copy ? current().routes : []);
    if (copy) type.name = current().name.slice(0,27)+' copy';
    types()[slots[i]] = type; choose(i); save(); name.select();
  }
  picker.onchange = () => choose(+picker.value);
  name.onchange = () => { current().name = name.value.trim() || current().name; render(); save(); };
  name.onkeydown = e => { if (e.key === 'Enter') name.blur(); };
  color.onchange = () => { current().color = color.value; render(); save(); };
  $('kbNew').onclick = () => create(false);
  $('kbCopy').onclick = () => create(true);
  remove.onclick = () => {
    if (!editing) return;
    if (!deleting) { deleting = true; render(); return; }
    for (const k of kicks() || []) if (k[2] === editing) k[2] = 0;
    for (const region of bank().regions) delete region.overrides[slots[editing]];
    delete types()[slots[editing]];
    choose(0); save();
  };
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
  return { choose, reset, remap, select, selected, context, render, assign, current, clear,
    get editing() { return editing; } };
}
