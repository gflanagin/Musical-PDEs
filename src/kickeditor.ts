import { $, clamp } from './config.ts';
import { captureUI } from './kickcaptureui.ts';
import { canAccumulate, isGate, isSpeed, bounds, points, presets, route, targets } from './kickmod.ts';
import { kickGraph } from './kickgraph.ts';
import type { kickSections } from './kicksections.ts';
import type { KickType, Route, Target } from './kickmod.ts';

export function kickEditor(bank: () => {only:boolean}, type: () => KickType, save: () => void, scope:ReturnType<typeof kickSections>, reference, simplify, place: () => void, focus: () => void, showValue: () => boolean) {
  const panel = $('ke'), toggle = $('stEditKick'), add = $('keAdd');
  let selected: Target;
  const routes = () => scope.effective().filter(r => !isGate(r.id));
  // Panel / On / Off switches, kept as a gate route in the current scope (Panel/Inherit: no route)
  const gates = [[$('keWaves'), 'waveGate'], [$('keRipples'), 'ripGate']] as const;
  for (const [el, id] of gates) el.onchange = () => {
    const list = scope.local(true), index = list.findIndex(r => r.id === id);
    if (index >= 0) list.splice(index, 1);
    if (el.value !== '') list.push({...route(id), on:el.value === 'on'});
    save(); refresh();
  };
  const current = () => routes().find(r => r.id === selected);
  const audioRef=captureUI(reference,simplify,current,scope,save,refresh);
  const graph = kickGraph({ current, writable:scope.writable, key:() => scope.scopeKey+'/'+selected, commit:() => { save(); refresh(); },
    focus, say:scope.say, showValue, menu:scope.menu, color:() => type().color, underlay:audioRef.draw });
  const preset = $('kePreset');
  const viewIds = ['spin','twist','rotate','bulge','bloom','fbMix','fbLen','fbRot','fbZoom','fxWarp','fxSplit','fxEdge','fxBri','fxCon','fxSat','hue','relief','zoom','multiScale','curvature','occlusion'];
  const viewRoute = () => viewIds.includes(selected) || selected?.startsWith('geo') ? current() : null;
  preset.add(new Option('Apply shape…', ''));
  for (const name of Object.keys(presets)) preset.add(new Option(name, name));

  function refresh() {
    scope.render();
    if (panel.hidden) return;
    const list = $('keList'), all = routes();
    for (const [el, id] of gates) {
      const gate = scope.local().find(r => r.id === id);
      el.value = gate ? (gate.on ? 'on' : 'off') : '';
      el.options[0].textContent = scope.scoped ? 'Inherit' : 'Panel';
      el.disabled = !$('stUseKicks').checked;
    }
    selected = current()?.id ?? all[0]?.id;
    $('keOnly').checked = bank().only;
    $('keOnly').disabled = !$('stUseKicks').checked;
    $('keTest').hidden = !viewRoute();
    $('keValue').hidden = !current();
    add.replaceChildren(new Option('+ Parameter', ''));
    const groups = new Map<string, HTMLOptGroupElement>();
    for (const [id, spec] of Object.entries(targets)) {
      if (isGate(id)) continue;
      if (all.some(r => r.id === id)) continue;
      if (!groups.has(spec.group)) {
        const group = document.createElement('optgroup');
        group.label = spec.group;
        groups.set(spec.group,group);
        add.append(group);
      }
      const option = new Option(spec.name,id);
      if (spec.hint) option.title=spec.hint;
      groups.get(spec.group).append(option);
    }
    add.disabled = add.options.length === 1;
    list.replaceChildren();
    for (const r of all) {
      const row = document.createElement('label'), check = document.createElement('input'), btn = document.createElement('button');
      check.type = 'checkbox'; check.checked = r.on;
      check.setAttribute('aria-label', 'Enable ' + targets[r.id].name);
      check.onchange = () => { scope.writable(r).on = check.checked; save(); refresh(); };
      btn.textContent = (scope.scoped && scope.local().includes(r) ? '• ' : '') + targets[r.id].name;
      btn.setAttribute('aria-pressed', String(r.id === selected));
      btn.title = 'Right-click to remove';
      btn.onclick = () => { selected = r.id; focus(); refresh(); };
      btn.oncontextmenu = e => {
        selected = r.id; refresh();
        const mine = scope.local().includes(r);
        scope.menu(e, [[!mine ? 'Remove (it comes from Default)' : scope.scoped ? 'Remove, back to '+scope.parentName : 'Remove', () => {
          const list = scope.local(true); list.splice(list.indexOf(r),1); save(); refresh();
        }, !mine]]);
      };
      row.append(check, btn); list.append(row);
    }
    const r = current();
    $('keDetail').hidden = !r;
    graph.refresh();
    const live = $('stUseKicks').checked;
    $('keNote').textContent = !live ? 'Turn on the kick lane to apply these envelopes.'
      : !r ? 'Add a parameter to draw its response to each kick.'
      : !r.on ? (bank().only ? 'This parameter is off.' : 'This parameter is off, so it reacts to kicks as set in the left panel.') : '';
    if (!r) return;
    audioRef.update();
    const accumulating=r.mode==='accumulate';
    if (live && r.on) $('keNote').textContent=[targets[r.id].hint,
      accumulating ? 'Kicks add up: each one keeps the value of the last point. A negative amount reverses direction.' :
      isSpeed(r.id) ? 'Speed bursts overlap. The distance traveled stays after each kick.' : ''].filter(Boolean).join(' ');
    $('keMode').options[0].disabled = isSpeed(r.id);
    $('keMode').options[3].disabled = !canAccumulate(r.id);
    $('keMode').options[2].disabled = r.id === 'wave' || r.id === 'hue' || isSpeed(r.id);
    $('keMode').value = r.mode;
    $('keLabel').textContent = r.mode === 'multiply' ? 'Factor' : r.mode === 'accumulate' ? 'Per kick' : r.mode === 'add' ? 'Offset' : 'Peak';
    const [min,max] = bounds(r.id, r.mode);
    Object.assign($('keAmount'), { min, max, value:r.amount, title:min + ' to ' + max });
    $('keLabel').textContent += ' ('+min+' to '+max+')';
    $('keMs').value = r.ms;
  }
  function change(fn: (r: Route) => void) {
    fn(scope.writable(current())); save(); refresh();
  }
  toggle.onclick = () => {
    panel.hidden = !panel.hidden;
    toggle.setAttribute('aria-expanded', String(!panel.hidden));
    if (panel.hidden) panel.hidePopover(); else { panel.showPopover(); place(); }
    refresh();
  };
  $('keOnly').onchange = e => { bank().only = e.target.checked; save(); refresh(); };
  add.onchange = () => {
    if (!add.value) return;
    selected = add.value;
    scope.local(true).push(route(selected)); save(); refresh();
    $('keList').scrollTop=$('keList').scrollHeight;
  };
  $('keMode').onchange = e => change(r => {
    const old=r.mode;
    r.mode = e.target.value;
    if (r.mode==='accumulate') {
      if(old==='multiply') r.amount=targets[r.id].peak;
      // Convert a falling impulse to a rising offset while preserving custom points.
      if(r.pts[0].v===1 && r.pts.at(-1).v===0) r.pts.forEach(p=>p.v=1-p.v);
      else r.pts.at(-1).v=1;
    } else {
      if(old==='accumulate' && r.pts[0].v===0 && r.pts.at(-1).v===1) r.pts.forEach(p=>p.v=1-p.v);
      r.pts.at(-1).v=0;
      if(old==='accumulate' && r.pts.every(p=>p.v===0)) r.pts[0].v=1;
      r.amount = r.mode === 'multiply' ? 1.5 : r.mode === 'add' ? targets[r.id].peak / 2 : targets[r.id].peak;
    }
  });
  $('keAmount').onchange = e => change(r => {
    if (e.target.value) r.amount = clamp(+e.target.value, ...bounds(r.id,r.mode) as [number, number]);
  });
  $('keMs').onchange = e => change(r => { if (e.target.value) r.ms = clamp(Math.round(+e.target.value),10,5000); });
  preset.onchange = () => { if (preset.value) change(r => { r.pts = points(preset.value); if(r.mode==='accumulate' && r.pts[0].v===1) r.pts.forEach(p=>p.v=1-p.v); preset.value = ''; }); };
  return { refresh, graph, draw:(age:number) => { if (!panel.hidden) graph.draw(age); }, current, viewRoute, resetAudio:audioRef.reset };
}
