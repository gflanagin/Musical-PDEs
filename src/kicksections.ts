import { $, clamp } from './config.ts';
import { newRegion, overlay, regionAt, slots, slotOf } from './kickmod.ts';
import type { Bank, Region, Route } from './kickmod.ts';
import { kickPresets, presetGroups } from './kickpresets.ts';
import { targets, isGate } from './kicktargets.ts';
import type { kickBank } from './kickbank.ts';

type Hit = [number,number,number?,Route[]?];
export function kickSections(get:()=>Bank, types:ReturnType<typeof kickBank>, edit:()=>void, save:()=>void,
  refresh:()=>void, duration:()=>number, time:()=>number, timeline) {
  const cv=$('ksTrack'), scope=$('ksScope'), preset=$('ksPreset'), undo=$('ksUndo'), del=$('ksDelete');
  const regions=()=>get().regions, key=()=>slots[types.editing];
  const single=():Hit => types.selected.size===1 ? types.selected.values().next().value : null;
  let region:Region=null, hit:Hit=null, drag=null, confirm=false, previous=null;
  function reset() { region=null; hit=null; previous=null; drag=null; confirm=false; }
  function parent() {
    const base=types.current().routes;
    return hit ? overlay(base,regionAt(get(),hit[0])?.overrides[key()]) : region ? base : [];
  }
  function local(write=false):Route[] {
    if (hit) {
      if (write && !hit[3]) { hit[2] ??= 0; hit[3]=[]; }
      return hit[3] || [];
    }
    if (region) {
      if (write) region.overrides[key()] ??= [];
      return region.overrides[key()] || [];
    }
    return types.current().routes;
  }
  const effective=()=>overlay(parent(),local());
  function writable(r:Route) {
    const list=local(true);
    if (list.includes(r)) return r;
    const copy=structuredClone(r);
    list.push(copy); return copy;
  }
  function render() {
    if (hit && (hit!==single() || slotOf(get(),hit)!==types.editing)) hit=null;
    timeline.fillOptions(region);
    $('ksRow').hidden=!duration() || ($('ke').hidden && !regions().length);
    if ($('ke').hidden) return;
    const one=single();
    scope.replaceChildren(new Option('Whole song','song'));
    regions().forEach((s,i)=>scope.add(new Option(s.name+' · '+s.start.toFixed(2)+' s',String(i))));
    const option=new Option(one ? 'Only kick at '+one[0].toFixed(3)+' s' : 'Select one kick first','hit');
    option.disabled=!one; scope.add(option);
    scope.value=hit?'hit':region?String(regions().indexOf(region)):'song';
    $('ksFields').hidden=!region;
    if (region) {
      $('ksColor').value=region.color; $('ksName').value=region.name;
      $('ksStart').value=+region.start.toFixed(3); $('ksEnd').value=+region.end.toFixed(3);
      $('ksGain').value=Math.round(region.intensity*100);
      del.textContent=confirm?'Confirm deletion':'Delete section';
    }
    $('ksReset').hidden=!(hit||region) || !local().length;
    $('ksStatus').textContent=hit||region ? '• marks local overrides' : 'Draw sections below the song waveform.';
    undo.hidden=!previous || previous.list!==local() || previous.after!==JSON.stringify(local());
  }
  function choose(s:Region=null) {
    region=s; hit=null; confirm=false;
    if ($('ke').hidden) $('stEditKick').click();
    refresh();
  }
  scope.onchange=()=>{
    const value=scope.value;
    if (value==='hit' && single()) {
      edit(); region=null; hit=single(); confirm=false;
      types.choose(slotOf(get(),hit));
    } else choose(regions()[+value] || null);
  };
  preset.add(new Option('Kick presets…',''));
  for (const [label,entries] of Object.entries(presetGroups)) {
    const group=document.createElement('optgroup');
    group.label=label;
    for (const [name,routes] of Object.entries(entries)) {
      const option=new Option(name,name);
      option.title=routes.map(r=>targets[r.id].name).join(', ');
      group.append(option);
    }
    preset.append(group);
  }
  preset.onchange=()=>{
    const chosen=kickPresets[preset.value]; preset.value='';
    if (!chosen) return;
    const list=local(true), before=list.slice();
    // Replace this scope's routes. Parent settings still follow the usual inheritance rules.
    list.splice(0,list.length,...before.filter(r=>isGate(r.id)),...structuredClone(chosen));
    previous={list,before,after:JSON.stringify(list)};
    save(); refresh();
  };
  undo.onclick=()=>{
    if (previous?.list!==local()) return;
    previous.list.splice(0,previous.list.length,...previous.before);
    previous=null; save(); refresh();
  };
  $('ksReset').onclick=()=>{ if (hit||region) { local().length=0; save(); refresh(); } };
  function limits(s:Region) {
    const i=regions().indexOf(s);
    return [regions()[i-1]?.end??0, regions()[i+1]?.start??duration()];
  }
  for (const id of ['ksName','ksColor','ksStart','ksEnd','ksGain']) {
    $(id).onchange=e=>{
      if (!region) return;
      const v=e.target.value, [lo,hi]=limits(region), gap=Math.min(.01,region.end-region.start);
      if (id==='ksName') region.name=v.trim() || region.name;
      if (id==='ksColor') region.color=v;
      if (v && id==='ksStart') region.start=clamp(+v,lo,region.end-gap);
      if (v && id==='ksEnd') region.end=clamp(+v,region.start+gap,hi);
      if (v && id==='ksGain') region.intensity=clamp(+v/100,0,2);
      confirm=false; save(); render();
    };
  }
  $('ksName').onkeydown=e=>{if(e.key==='Enter') e.target.blur();};
  del.onclick=()=>{
    if (!region) return;
    if (!confirm) { confirm=true; render(); return; }
    regions().splice(regions().indexOf(region),1); choose(); save();
  };
  const {X,T,px,snapT,fit,ticks,playhead,wheel}=timeline;
  function insert(a:number,b:number) {
    if (b-a<.01) return;
    const s=newRegion(a,b,regions().length);
    regions().push(s); regions().sort((a,b)=>a.start-b.start); choose(s); save();
  }
  function gapAt(t:number) {
    let lo=0,hi=duration();
    for (const s of regions()) {
      if (s.end<=t) lo=s.end;
      if (s.start>t) {hi=s.start; break;}
    }
    return [lo,hi];
  }
  $('ksAdd').onclick=ev=>{
    const t=time(), existing=regionAt(get(),t);
    if (existing) {choose(existing);return;}
    const [lo,hi]=gapAt(t), start=clamp(snapT(t,ev),lo,hi);
    insert(start, Math.min(hi,start+8));
  };
  const at=ev=>clamp(T(px(ev),cv.clientWidth),0,duration());
  function edge(x:number) {
    let best=null, dist=6;
    for (const s of regions()) for (const side of ['start','end']) {
      const d=Math.abs(X(s[side],cv.clientWidth)-x);
      if (d<dist) {dist=d;best={s,side};}
    }
    return best;
  }
  cv.onpointerdown=ev=>{
    if (ev.button || drag) return;
    const t=at(ev), near=edge(px(ev)), s=near?.s || regionAt(get(),t);
    const [lo,hi]=s?limits(s):gapAt(t);
    const start=s?.start??clamp(snapT(t,ev),lo,hi);
    drag={s,side:near?.side,t,start,end:s?.end??start,lo,hi,x:px(ev),id:ev.pointerId};
    cv.setPointerCapture(ev.pointerId);
  };
  cv.onpointermove=ev=>{
    if (!drag) {cv.style.cursor=edge(px(ev))?'ew-resize':regionAt(get(),at(ev))?'move':'crosshair';return;}
    const d=drag;
    if (d.id!==ev.pointerId || (!d.moved && Math.abs(px(ev)-d.x)<3)) return;
    d.moved=true;
    const t=at(ev), p=snapT(t,ev);
    if (!d.s) d.end=clamp(p,d.lo,d.hi);
    else if (d.side==='start') d.s.start=clamp(p,d.lo,d.end-.01);
    else if (d.side==='end') d.s.end=clamp(p,d.start+.01,d.hi);
    else {
      d.s.start=clamp(snapT(d.start+t-d.t,ev),d.lo,d.hi-(d.end-d.start));
      d.s.end=d.s.start+(d.end-d.start);
    }
  };
  cv.onlostpointercapture=ev=>{
    const d=drag; if (!d || ev.pointerId!==d.id) return;
    drag=null;
    if (d.s) {choose(d.s); if(d.moved) save();}
    else if (d.moved) insert(Math.min(d.start,d.end),Math.max(d.start,d.end));
    else choose();
  };
  cv.addEventListener('wheel',wheel,{passive:false});
  function draw() {
    if ($('ksRow').hidden) return;
    const {g,w,h}=fit(cv);ticks(g,w,h,false);
    g.font='12px system-ui';g.textAlign='left';
    for (const s of regions()) {
      const x=X(s.start,w),r=X(s.end,w);
      if (r<0 || x>w) continue;
      g.fillStyle=s.color+(s===region?'66':'32');g.fillRect(x,1,r-x,h-2);
      g.fillStyle=s.color;g.fillRect(x,1,2,h-2);g.fillRect(r-2,1,2,h-2);
      if (s===region) g.fillRect(x,1,r-x,2);
      const width=Math.min(w,r)-Math.max(0,x);
      if (width>30) g.fillText(s.name+' · '+Math.round(s.intensity*100)+'%',Math.max(0,x)+6,h/2+4,width-12);
    }
    if (drag && !drag.s) {
      g.fillStyle='#7fe0ff66';g.fillRect(X(drag.start,w),0,X(drag.end,w)-X(drag.start,w),h);
    }
    playhead(g,w,h);
  }
  return {render,draw,reset,local,effective,writable,
    get scoped(){return !!(region||hit);}, get dragging(){return !!drag;},
    matches:k=>hit?k.kick===hit:!region||k.region===region};
}
