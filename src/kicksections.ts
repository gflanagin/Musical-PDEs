import { $, clamp } from './config.ts';
import { gainOf, newRegion, overlay, regionAt, regionRoutes, route, slots, slotOf } from './kickmod.ts';
import type { Bank, Region, Route } from './kickmod.ts';
import { kickPresets, presetGroups } from './kickpresets.ts';
import { targets, isGate } from './kicktargets.ts';
import type { kickBank } from './kickbank.ts';

type Hit = [number,number,number?,Route[]?];
export function kickSections(get:()=>Bank, types:ReturnType<typeof kickBank>, edit:()=>void, save:()=>void,
  refresh:()=>void, duration:()=>number, time:()=>number, timeline, say:(s:string)=>void) {
  const cv=$('ksTrack'), list=$('ksList'), preset=$('ksPreset');
  const regions=()=>get().regions, key=()=>slots[types.editing];
  const single=():Hit => types.selected.size===1 ? types.selected.values().next().value : null;
  let region:Region=null, hit:Hit=null, drag=null;
  function reset() { region=null; hit=null; drag=null; }
  const rest=()=>!!region && !hit && !!region.overrides[key()]?.some(r=>r.id==='restGate' && r.on);
  function parent() {
    const s=hit && regionAt(get(),hit[0]);   // what this scope builds on
    if (hit) return s ? regionRoutes(get(),s,key()) : types.current().routes;
    return rest() ? types.current().routes : [];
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
    $('ksRow').hidden=!duration();
    if ($('ke').hidden) return;
    const one=single(), focused=list.contains(document.activeElement);
    list.replaceChildren();
    const item=(label:string,on:boolean,pick:()=>void,color='',title='')=>{
      const b=document.createElement('button'),dot=document.createElement('i');
      dot.style.background=color || 'transparent';
      b.append(dot,label); b.title=title; b.setAttribute('aria-pressed',String(on)); b.onclick=pick;
      list.append(b); return b;
    };
    item('Default',!region&&!hit,()=>choose(),'','Used by the kicks that are in no section');
    for (const s of regions()) item(s.name,s===region&&!hit,()=>{choose(s);if (types.twice(s)) renameIn(s);},s.color,s.start.toFixed(2)+'–'+s.end.toFixed(2)+' s · double-click to rename · right-click for more')
      .oncontextmenu=ev=>menu(ev,s);
    if (one) item('Only the kick at '+one[0].toFixed(3)+' s',!!hit,pickHit,'#fff','The kick selected in the kick lane');
    if (focused) list.querySelector('[aria-pressed=true]')?.focus();
    const mine=local(), kept=rest() ? 1 : 0;
    $('ksGain').value=Math.round(gainOf(effective())*100);
    $('ksRestRow').hidden=!region || !!hit; $('ksRest').checked=rest();
    $('ksReset').disabled=mine.length<=kept;
    $('ksStatus').textContent=(hit || kept) && mine.length>kept ? '• set here' : '';
  }
  function choose(s:Region=null) { region=s; hit=null; refresh(); }
  const renameIn=(s:Region)=>{ const b=list.children[regions().indexOf(s)+1]; if (b) types.rename(b,s.name,v=>{s.name=v;save();}); };
  function pickHit() {
    if (!single()) return;
    edit(); region=null; hit=single(); types.choose(slotOf(get(),hit));
  }
  function remove(s:Region) {
    const i=regions().indexOf(s); if (i<0) return;
    regions().splice(i,1); choose(region===s?null:region); save();
  }
  const show=()=>{ if ($('ke').hidden) $('stEditKick').click(); };
  const menu=(ev,s:Region)=>types.open(ev,[['Edit kicks in this section',()=>{choose(s);show();}],
    ['Rename',()=>{choose(s);show();renameIn(s);}],['Color…',()=>types.paint(ev,s.color,v=>{s.color=v;save();refresh();})],['Delete section',()=>remove(s)]]);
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
    const list=local(true);
    // Replace this scope's routes. A single kick still builds on its section or type.
    list.splice(0,list.length,...list.filter(r=>isGate(r.id)),...structuredClone(chosen));
    save(); refresh();
  };
  $('ksReset').onclick=()=>{ const list=local(true); list.splice(0,list.length,...list.filter(r=>r.id==='restGate')); save(); refresh(); };
  function set(id:'gain'|'restGate',amount:number,keep:boolean) {
    const list=local(true), i=list.findIndex(r=>r.id===id); if (i>=0) list.splice(i,1);
    if (keep) list.push({...route(id),amount});
    save(); refresh();
  }
  $('ksGain').onchange=e=>{
    const v=e.target.value==='' ? 1 : clamp(+e.target.value/100,0,2);
    set('gain',v,v!==gainOf(parent()));
  };
  $('ksRest').onchange=e=>set('restGate',1,e.target.checked);
  function limits(s:Region) {
    const i=regions().indexOf(s);
    return [regions()[i-1]?.end??0, regions()[i+1]?.start??duration()];
  }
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
  cv.oncontextmenu=ev=>{ ev.preventDefault(); const s=regionAt(get(),at(ev)); if (s) menu(ev,s); };
  cv.ondblclick=ev=>{ if (regionAt(get(),at(ev))) show(); };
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
      if (width>30) g.fillText(s.name,Math.max(0,x)+6,h/2+4,width-12);
    }
    if (drag && !drag.s) {
      g.fillStyle='#7fe0ff66';g.fillRect(X(drag.start,w),0,X(drag.end,w)-X(drag.start,w),h);
    }
    playhead(g,w,h);
  }
  // ---- copy this kick to other types and sections ----
  const push=$('kpBox');
  const tick=(host,label:string,value:string,on:boolean)=>{
    const l=document.createElement('label'),x=document.createElement('input');
    x.type='checkbox'; x.value=value; x.checked=on; x.onchange=pushUI; l.className='sf-chk'; l.append(x,label); host.append(l);
  };
  function goals() {   // the chosen (type, section) pairs, without the one being edited
    const picked=id=>[...$(id).querySelectorAll('input:checked')].map(x=>x.value), out:{key:string,s:Region}[]=[];
    for (const r of picked('kpSections')) for (const k of picked('kpTypes')) {
      const s=r==='' ? null : regions()[+r];
      if (hit || k!==key() || s!==region) out.push({key:k,s});
    }
    return out;
  }
  function pushUI() {
    const n=goals().length;
    $('kpApply').disabled=!n; $('kpApply').textContent=n>1 ? 'Copy to '+n+' places' : 'Copy';
    $('kpInfo').textContent=n ? 'Replaces every parameter there.' : 'Tick another type or section.';
  }
  function pushOpen() {
    $('kpFrom').textContent=types.current().name+' · '+(hit ? 'the selected kick' : region ? region.name : 'Default');
    $('kpTypes').replaceChildren(); $('kpSections').replaceChildren();
    slots.forEach((k,i)=>{ const t=get().types[k]; if (t) tick($('kpTypes'),(i+1)+' · '+t.name,k,k===key()); });
    tick($('kpSections'),'Default','',!region);
    regions().forEach((s,i)=>tick($('kpSections'),s.name,String(i),s===region));
    pushUI();
  }
  $('kpApply').onclick=()=>{
    const from=structuredClone(effective().filter(r=>r.id!=='restGate')), to=goals(); if (!to.length) return;
    for (const {key:k,s} of to) {
      const routes=structuredClone(from);
      if (!s) get().types[k].routes=routes;
      else if (routes.length) s.overrides[k]=routes; else delete s.overrides[k];
    }
    push.hidePopover(); save(); refresh();
    say('Copied the kick to '+to.length+(to.length>1?' places.':' place.'));
  };
  return {render,draw,reset,local,effective,writable,pushOpen,
    pick:(i:number)=>{region=regions()[i] || null;},
    removeChosen:()=>{const s=!hit && region; if (s) remove(s); return s ? s.name : '';}, get index(){return region?regions().indexOf(region):-1;},
    menu:types.open, say,
    get scoped(){return !!hit || rest();}, get parentName(){return hit ? 'what this kick would use otherwise' : 'Default';},
    get scopeKey(){return types.editing+'/'+(hit ? hit[0] : region ? regions().indexOf(region) : '');}, get dragging(){return !!drag;},
    matches:k=>hit?k.kick===hit:(k.region||null)===region};
}
