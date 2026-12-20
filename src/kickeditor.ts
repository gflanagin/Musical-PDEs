import { $, clamp } from './config.ts';
import { captureUI } from './kickcaptureui.ts';
import { canAccumulate, isGate, isSpeed, bounds, points, presets, route, targets, valueAt } from './kickmod.ts';
import type { kickSections } from './kicksections.ts';
import type { KickType, Route, Target } from './kickmod.ts';

export function kickEditor(bank: () => {enabled:boolean, only:boolean}, type: () => KickType, save: () => void, scope:ReturnType<typeof kickSections>, reference, simplify) {
  const panel = $('ke'), toggle = $('stEditKick'), graph = $('keGraph'), add = $('keAdd');
  let selected: Target, copied: Route['pts'], drag = null;
  const routes = () => scope.effective().filter(r => !isGate(r.id));
  // Panel / On / Off switches, kept as a gate route in the current scope (Panel/Inherit: no route)
  const gates = [[$('keWaves'), 'waveGate'], [$('keRipples'), 'ripGate']] as const;
  for (const [el, id] of gates) el.onchange = () => {
    const list = scope.local(true), index = list.findIndex(r => r.id === id);
    if (index >= 0) list.splice(index, 1);
    if (el.value !== '') {
      list.push({...route(id), on:el.value === 'on'});
      bank().enabled = true;
    }
    save(); refresh();
  };
  const current = () => routes().find(r => r.id === selected);
  const audioRef=captureUI(reference,simplify,current,scope,save,refresh);
  const preset = $('kePreset');
  const viewIds = ['spin','twist','rotate','bulge','bloom','hue','relief','zoom','multiScale','curvature','occlusion'];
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
    $('keOn').checked = bank().enabled;
    $('keOnly').checked = bank().only;
    $('keOnly').disabled = !bank().enabled || !$('stUseKicks').checked;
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
      btn.onclick = () => { selected = r.id; refresh(); };
      row.append(check, btn); list.append(row);
    }
    const r = current();
    $('keDetail').hidden = !r;
    $('keNote').textContent = !$('stUseKicks').checked ? 'Turn on “Use these kicks” to apply these envelopes.'
      : !r ? 'Add a parameter to draw its response to each kick.'
      : !bank().enabled ? 'Preview only. Enable Custom envelopes to apply these curves.'
      : !r.on ? (bank().only ? 'This parameter is off.' : 'This parameter uses its original response.')
      : bank().only ? 'Only custom kick responses are active. Audio bands still drive the simulation.'
      : 'Replaces the built-in pulse for this parameter. The next kick takes over.';
    if (!r) return;
    const hint=targets[r.id].hint;
    if (hint) $('keNote').textContent = bank().enabled && r.on && $('stUseKicks').checked ? hint : $('keNote').textContent+' '+hint;
    audioRef.update();
    const accumulating=r.mode==='accumulate';
    $('keEnd').textContent=accumulating ? 'Drag the last point vertically to set the amount kept per kick' : 'End returns to base';
    if (bank().enabled && $('stUseKicks').checked && r.on && (accumulating || isSpeed(r.id))) {
      const text = accumulating ? 'Kicks overlap and keep their final offset. A negative amount reverses direction.' : 'Speed bursts overlap. The distance traveled stays after each kick.';
      $('keNote').textContent=[hint,text].filter(Boolean).join(' ');
    }
    $('keMode').options[0].disabled = isSpeed(r.id);
    $('keMode').options[3].disabled = !canAccumulate(r.id);
    $('keRemove').disabled = !scope.local().includes(r);
    $('keRemove').textContent = scope.scoped ? 'Reset parameter' : 'Remove';
    $('keMode').options[2].disabled = r.id === 'wave' || r.id === 'hue' || isSpeed(r.id);
    $('keMode').value = r.mode;
    $('keLabel').textContent = r.mode === 'multiply' ? 'Factor' : r.mode === 'accumulate' ? 'Per kick' : r.mode === 'add' ? 'Offset' : 'Peak';
    const [min,max] = bounds(r.id, r.mode);
    Object.assign($('keAmount'), { min, max, value:r.amount, title:min + ' to ' + max });
    $('keLabel').textContent += ' ('+min+' to '+max+')';
    $('keMs').value = r.ms;
    $('kePaste').disabled = !copied;
  }
  function change(fn: (r: Route) => void) {
    fn(scope.writable(current())); save(); refresh();
  }
  toggle.onclick = () => {
    panel.hidden = !panel.hidden;
    toggle.setAttribute('aria-expanded', String(!panel.hidden));
    if (!panel.hidden) $('stRows').scrollTop = 0;
    refresh();
  };
  $('keOn').onchange = e => { bank().enabled = e.target.checked; save(); refresh(); };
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
  $('keCopy').onclick = () => { copied = structuredClone(current().pts); $('kePaste').disabled = false; };
  $('kePaste').onclick = () => change(r => { r.pts = structuredClone(copied); if(r.mode!=='accumulate') r.pts.at(-1).v=0; });
  $('keRemove').onclick = () => change(r => scope.local().splice(scope.local().indexOf(r),1));

  const left = 38, top = 12;
  const width = () => Math.max(1, graph.clientWidth - left - 28);
  const height = () => Math.max(1, graph.clientHeight - top - 24);
  function draw(age: number) {
    if (panel.hidden || !current()) return;
    const r = current(), w = width(), h = height(), d = Math.min(2, devicePixelRatio || 1);
    const W = Math.round(graph.clientWidth*d), H = Math.round(graph.clientHeight*d);
    if (graph.width !== W || graph.height !== H) { graph.width = W; graph.height = H; }
    const g = graph.getContext('2d');
    g.setTransform(d,0,0,d,left*d,top*d);
    g.clearRect(-left,-top,W/d,H/d);
    g.font = '11px system-ui'; g.fillStyle = '#acb8ca'; g.strokeStyle = '#ffffff21';
    g.beginPath();
    for (let i=0;i<=4;i++) {
      const x=w*i/4, y=h*i/4;
      g.moveTo(x,0); g.lineTo(x,h); g.moveTo(0,y); g.lineTo(w,y);
      g.textAlign='right'; g.fillText((100-25*i)+'%',-6,y+4);
      g.textAlign='center'; g.fillText(Math.round(r.ms*i/4)+' ms',x,h+16);
    }
    g.stroke();
    audioRef.draw(g,w,h);
    g.beginPath();
    for (let i=0;i<r.pts.length-1;i++) {
      const a=r.pts[i], b=r.pts[i+1], n=a.c ? 80 : 1;
      for (let j=0;j<=n;j++) {
        const t=a.t+(b.t-a.t)*j/n;
        g.lineTo(t*w,(1-valueAt(r.pts,t))*h);
      }
    }
    g.strokeStyle=type().color; g.lineWidth=2; g.stroke(); g.lineWidth=1;
    g.lineTo(w,h); g.lineTo(0,h); g.fillStyle=type().color+'1c'; g.fill();
    g.fillStyle=type().color;
    for (const p of r.pts) { g.beginPath(); g.arc(p.t*w,(1-p.v)*h,4,0,2*Math.PI); g.fill(); }
    if (age>=0 && age<r.ms) {
      const t=age/r.ms;
      g.fillStyle='#7fe0ff'; g.fillRect(t*w,0,1.5,h);
      g.beginPath(); g.arc(t*w,(1-valueAt(r.pts,t))*h,5,0,2*Math.PI); g.fill();
    }
  }
  function pos(e) {
    const rect=graph.getBoundingClientRect();
    const t=clamp(((e.clientX-rect.left)*graph.clientWidth/rect.width-left)/width(),0,1);
    const v=clamp(1-((e.clientY-rect.top)*graph.clientHeight/rect.height-top)/height(),0,1);
    const i=current().pts.findIndex(p => Math.hypot((p.t-t)*width(),(p.v-v)*height())<9);
    return {t,v,i};
  }
  graph.onpointerdown = e => {
    if (e.button || drag) return;
    const {t,v,i}=pos(e);
    if (!(e.altKey || e.shiftKey) && ((i===current().pts.length-1 && current().mode!=='accumulate') || (i<0 && current().pts.some(p => Math.abs(t-p.t)<.001)))) return;
    let pts=current().pts;
    let index=i;
    const bend=e.altKey || e.shiftKey;
    if (bend) index=pts.findIndex(p => p.t>t || p.t===1)-1;
    else if (i<0) {
      pts=scope.writable(current()).pts;
      index=pts.findIndex(p => p.t>t);
      pts.splice(index,0,{t,v,c:0});
    }

    drag={pts,index,bend,v,c:pts[index].c,id:e.pointerId};
    graph.setPointerCapture(e.pointerId);
  };
  graph.onpointermove = e => {
    if (!drag || drag.id!==e.pointerId || drag.pts!==current()?.pts) return;
    drag.pts=scope.writable(current()).pts;
    const {pts,index:i}=drag, p=pts[i], {t,v}=pos(e);
    if (drag.bend) p.c=clamp(drag.c+2*(v-drag.v)*Math.sign(p.v-pts[i+1].v),-1,1);
    else {
      if (i && i<pts.length-1) p.t=clamp(t,pts[i-1].t+.0001,pts[i+1].t-.0001);
      p.v=v;
    }
  };
  graph.onlostpointercapture = () => { if (drag) { drag=null; save(); refresh(); } };
  graph.ondblclick = e => {
    const {i}=pos(e);
    if (i>0 && i<current().pts.length-1) change(r => r.pts.splice(i,1));
  };
  return { refresh, draw, current, viewRoute, resetAudio:audioRef.reset };
}
