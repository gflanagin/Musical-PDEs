// Play sidebar and shared desktop navigation. Studio positions its own settings panes.
import { $ } from './config.ts';
import { fillRange, ui } from './ui.ts';

import { initStudioLayout } from './studioLayout.ts';
import { lens } from './lens.ts';
import { switchOf } from './modsource.ts';
import { BAND_NAMES } from './bands.ts';

const repeatSvg = (n: number, draw: (i: number) => string) => Array.from({length:n}, (_,i) => draw(i)).join('');
function logo(){
 const strokes=repeatSvg(7,i=>{
  const path=repeatSvg(61,j=>{
   const x=j/60,p=i/6,y=19+(16-5*p)*Math.sin(2*Math.PI*x+2.5*p-1.3)*Math.sin(Math.PI*x)
   return (j?'L':'M')+(2+40*x).toFixed(2)+' '+y.toFixed(2)
  })
  return '<path d="'+path+'"/>'
 })
 return '<svg aria-hidden="true" viewBox="0 0 44 39" fill="none" stroke="var(--acc)" stroke-linecap="round" stroke-width="1.65">'+strokes+'</svg>Musical PDEs'
}
// Isolines of a superposition of two square plate eigenmodes.
function nodalLines(){
 const n=3*Math.PI/100,m=5*Math.PI/100
 const field=(x,y)=>Math.cos(n*x)*Math.cos(m*y)-.83*Math.cos(m*x)*Math.cos(n*y)
 let path=''
 for(let x=190;x<478;x+=2)for(let y=0;y<100;y+=2){
  const pts=[[x,y],[x+2,y],[x+2,y+2],[x,y+2]]
  const f=pts.map(([u,v])=>field(u-387,v-50))
  for(const level of [-.32,0,.32]){
   let start=true
   for(let i=0;i<4;i++){
    const j=(i+1)%4
    if((f[i]>level)===(f[j]>level))continue
    const t=(level-f[i])/(f[j]-f[i])
    path+=(start?'M':'L')+pts[i].map((v,k)=>(v+t*(pts[j][k]-v)).toFixed(2)).join(' ')
    start=!start
   }
  }
 }
 return '<path d="'+path+'"/>'
}
function motif(mode: number){
 const {sin,cos,PI}=Math,phase=1.704
 const svg='<svg viewBox="0 0 478 100" fill="none" stroke="url(#contourInk)" stroke-width=".85"><defs><linearGradient id="contourInk" x2="1" y2=".45"><stop stop-color="#7553c2"/><stop offset=".58" stop-color="#a280de"/><stop offset="1" stop-color="#c795cf"/></linearGradient></defs>'
 function dots(){
  return repeatSvg(26,j=>repeatSvg(77,i=>{
   const x=176+i*4,y=j*4,r=Math.hypot(x-393,y-48)
   const v=sin(r*.19+1.65+2*sin(y*.083+x*.043))+cos(1.65+x*.081-y*.057)
   return '<circle stroke="none" fill="var(--acc)" cx="'+x+'" cy="'+y+'" r="'+(.21+1.65*Math.pow(.5+.25*v,1.6)).toFixed(2)+'"/>'
  }))
 }
 if(mode===2)return svg+nodalLines()+"</svg>"
 if(mode===1)return svg+dots()+"</svg>"
 const paths=repeatSvg(40,j=>{
  const q=j/39
  return '<path d="'+repeatSvg(141,i=>{
   const t=i*PI/70
   let x,y
   {
    const r=(8+q*139)*(1+.18*cos(3*t+phase+q*3)+.13*sin(5*t-q*4))
    x=404+r*cos(t)*1.46-40*q
    y=44+r*sin(t)*.73+15*sin(2*t+phase)*q
   }
   return (i?'L':'M')+x.toFixed(1)+' '+y.toFixed(1)
  })+'Z"/>'
 })
 return svg+paths+'</svg>'
}

function initContour(){
  const modes = ['gs','mfg','cla'];
  const pages = {
    gs:  {reaction:'Model', bands:'Bands', look:'Look', view:'View', tools:'Tools'},
    mfg: {crowd:'Model', bands:'Bands', look:'Look', view:'View', tools:'Tools'},
    cla: {plate:'Model', bands:'Bands', look:'Look', view:'View', tools:'Tools'}
  };
  const main = {
    gs:['stir','flow','kap','relief','bloom','zoom'],
    mfg:['mtau','mon','meps','clusterScale','bloom','mzoom'],
    cla:['cfs','ckap','cchi','ctrail','csb','czoom']
  };
  const zoom = {gs:'zoom',mfg:'mzoom',cla:'czoom'};
  const groups = ['Main','Motion','Bands'];
  const labels = {
    ...Object.fromEntries(BAND_NAMES.map((n,i)=>['g'+i,n])),
    flow:'Flow', cfs:'Pitch', csb:'Light', clusterScale:'Scale',
    lnBul:'Pinch',lnSpin:'Spin',lnRot:'Rotate',lnTw:'Twist',geoDisplace:'Height',
    mon:'Limit',relief:'Relief', mtau:'Speed', rLo:'Idle rate'
  };
  const body = document.body, panel = $('panel');
  const wide = matchMedia('(min-width: 900px) and (min-height: 560px)');
  let mode = '', bank = 0, page = '';
  const localKey = 'mp.contour.v1';
  let prefs: {width?:number, banks?:Record<string,string[]>} = {};
  try { prefs = JSON.parse(localStorage.getItem(localKey)) || {}; } catch {}
  function save() { try {localStorage.setItem(localKey, JSON.stringify(prefs));} catch {} }

  function buttons(host: HTMLElement, names: string[], action: (i:number)=>void){
    host.replaceChildren(...names.map((name,i)=>{
      const b=document.createElement('button');
      b.textContent=name;
      b.onclick=()=>action(i);
      return b;
    }));
  }
  function mark(host: HTMLElement,index:number){
    Array.from(host.children).forEach((el,i)=>el.setAttribute('aria-pressed',String(i===index)));
  }

  // Each fader proxies a real control. No duplicate parameter IDs in the preset or lane lists.
  const slots = Array.from({length:6},(_,i)=>{
    const cell=document.createElement('div');
    cell.innerHTML='<output></output><input type="range"><select aria-label="Assign live fader '+(i+1)+'"></select>';
    $('liveSlots').append(cell);
    const fader=cell.querySelector('input'), pick=cell.querySelector('select'), out=cell.querySelector('output');
    const slot={fader,pick,out,source:null as HTMLInputElement};
    pick.onkeydown=e=>e.stopPropagation();
    pick.onchange=()=>{
      const ids=slots.map(s=>s.source.id), prev=ids.indexOf(pick.value);
      if(prev>=0)ids[prev]=ids[i];
      ids[i]=pick.value;
      (prefs.banks??={})[mode+bank]=ids;
      save(); mountBank(); pick.focus();
    };
    for(const type of ['input','change']) fader.addEventListener(type,()=>{
      const src=slot.source;
      if(!src || src.disabled)return;
      // Moving an assigned motion fader is an explicit request to apply the effect.
      const enable = $(switchOf(src.id));
      if(type==='input' && src.id.startsWith('ln') && enable && !enable.checked) enable.click();
      src.value=fader.value;
      src.dispatchEvent(new Event(type,{bubbles:true}));
      syncFaders();
    });
    return slot;
  });
  function slotLabel(s:HTMLInputElement){
    return s.labels?.[0]?.textContent.trim() || s.id;
  }
  function syncFaders(){
    if(!body.classList.contains('contour') || body.classList.contains('studio'))return;
    for(const {source:s,fader:f,out} of slots){
      if(!s)continue;
      if(f.min!==s.min || f.max!==s.max || f.step!==s.step || f.value!==s.value || !f.style.getPropertyValue('--p')){
        f.min=s.min; f.max=s.max; f.step=s.step; f.value=s.value;
        fillRange(f);
      }
      if(f.disabled!==s.disabled)f.disabled=s.disabled;
      const text=$(s.id+'v')?.textContent || s.value;
      if(s.id==='kap' && slotLabel(s)!==f.getAttribute('aria-label')){
        const pick=f.parentElement.querySelector('select');
        f.setAttribute('aria-label',slotLabel(s));
        pick.selectedOptions[0].textContent=slotLabel(s);
        pick.title=slotLabel(s)+' · Change assignment';
      }
      if(out.textContent!==text){out.textContent=text; f.setAttribute('aria-valuetext',text);}
    }
  }
  function mountBank(){
    const defaults = [main[mode], ['lnSpin','lnTw','lnBul',zoom[mode],'lnRot','geoDisplace'], ['g0','g1','g2','g3','g4','g5']][bank];
    const choices = Array.from(document.querySelectorAll<HTMLInputElement>('#panel input[type=range][id]')).filter(el=>{
      if(['zoom','czoom','mzoom'].includes(el.id))return el.id===zoom[mode];
      if(el.closest('#surfaceControls,#lensSec,#bandControls,#eddyMap'))return el.closest('#eddyMap')?mode!=='mfg':true;
      return !el.closest('.gsonly,.claonly,.mfgonly') || !!el.closest('.'+mode+'only');
    });
    const options=choices.map(el=>{
      const full=el.getAttribute('aria-label') || el.labels?.[0]?.firstChild?.textContent.trim() || el.id;
      return {id:el.id,full,short:labels[el.id] || full.split(' k=')[0]};
    });
    const stored=prefs.banks?.[mode+bank];
    const ids=Array.isArray(stored)&&stored.length===6&&stored.every(id=>options.some(o=>o.id===id))?stored:defaults;
    slots.forEach((slot,i)=>{
      const id=ids[i], name=options.find(o=>o.id===id);
      slot.source=$(id);
      slot.pick.replaceChildren(...options.map(o=>new Option(o.id===id?o.short:o.full,o.id)));
      slot.pick.value=id;
      slot.pick.title=(name?.full||id)+' · Change assignment';
      slot.fader.setAttribute('aria-label',name?.full||id);
    });
    mark($('liveBanks'),bank); syncFaders();
  }

  function showPage(key:string){
    page=key;
    panel.dataset.page=key;
    panel.scrollTop=0;
    mark($('playTabs'),Object.keys(pages[mode]).indexOf(key));
    for(const section of panel.querySelectorAll('#pc2 section[data-sec]')){
      const id=section.dataset.sec;
      section.classList.toggle('currentPage',id===key || (key==='reaction' && id==='flow') || (key==='bands' && id.endsWith('bands')));
    }
  }
  const illustrations = new Map<string,string>();
  function showMode(){
    mode=$('mode-sel').value;
    lens.place();
    const i=modes.indexOf(mode);
    if(!illustrations.has(mode))illustrations.set(mode,motif(i));
    $('playArt').innerHTML=illustrations.get(mode);
    $('playName').textContent=$('mode-sel').selectedOptions[0].textContent;
    $('playIndex').textContent='0'+(i+1)+' / Simulation';
    modeButtons.forEach((button,j)=>button.setAttribute('aria-pressed',String(i===j)));
    const tabs=pages[mode];
    buttons($('playTabs'),Object.values(tabs),j=>showPage(Object.keys(tabs)[j]));
    showPage(page in tabs?page:Object.keys(tabs)[0]);
    mountBank();
  }
  $('playBrand').innerHTML=logo();
  buttons($('liveBanks'),groups,i=>{bank=i;mountBank();});
  buttons($('playModes'),['Reaction-Diffusion','Aggregation','Chladni'],i=>{
    if(mode===modes[i])return;
    $('mode-sel').value=modes[i];
    $('mode-sel').dispatchEvent(new Event('change',{bubbles:true}));
  });
  $('playHome').onclick=()=>{
    if(body.classList.contains('studio'))$('stClose').click();
    else showPage(Object.keys(pages[mode])[0]);
  };
  $('studioHome').onclick=()=>{
    if(!body.classList.contains('studio'))$('studioBtn').click();
  };
  // Keep the same reaction selector in the header and the compact panel.
  const modeButtons=$('playModes').querySelectorAll('button');
  const reactionButton=modeButtons[0];
  const reactionSlot=document.createElement('div');
  reactionSlot.id='reactionSlot';
  reactionButton.replaceWith(reactionSlot);
  reactionSlot.append(reactionButton);
  const kinetics=$('kin-sel').closest('.row');
  const kineticsHome=document.createComment('kin-sel');
  kinetics.before(kineticsHome);
  document.querySelectorAll<HTMLElement>('[data-forward]').forEach(b=>b.onclick=()=>$(b.dataset.forward).click());

  // Only resize the displayed rectangle. Recording, the simulation and both GPU backends keep
  // the full window resolution. Compact Studio positions its preview separately.
  const divider=$('playDivider');
  function layout(){
    if(!body.matches('.contour:not(.studio)'))return;
    const w=document.documentElement.clientWidth;
    const max=Math.min(560,Math.floor(w*.48));
    const width=Math.min(max,Math.max(300,prefs.width||360));
    body.style.setProperty('--sidebar',width+'px');
    divider.setAttribute('aria-valuemax',String(max)); divider.setAttribute('aria-valuenow',String(width));
  }
  function width(px:number){
    prefs.width=Math.min(560,Math.floor(innerWidth*.48),Math.max(300,Math.round(px)));
    layout();
  }
  divider.onpointerdown=e=>{if(e.button===0)divider.setPointerCapture(e.pointerId);};
  divider.onpointermove=e=>{if(divider.hasPointerCapture(e.pointerId))width(innerWidth-e.clientX);};
  divider.onlostpointercapture=save;
  divider.ondblclick=()=>{width(360);save();};
  divider.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
    e.preventDefault();
    width(({Home:300,End:560})[e.key]??(Number(divider.getAttribute('aria-valuenow'))+(e.key==='ArrowLeft'?12:-12)));save();
  };
  const layoutStudio=initStudioLayout(panel);
  function refresh(){
    const on=wide.matches&&!body.matches('.bare,.vj');
    if(on!==body.classList.contains('contour')){
      body.classList.toggle('contour',on);
      if(on)reactionSlot.append(kinetics);
      else kineticsHome.after(kinetics);
    }
    const editing=on && body.classList.contains('studio');
    lens.place(editing);
    if(!on)return;
    $('playHome').setAttribute('aria-pressed',String(!editing));
    $('studioHome').setAttribute('aria-pressed',String(editing));
    if(mode!==$('mode-sel').value)showMode();
    if(editing)layoutStudio();
    else { layout();syncFaders(); }
  }
  new MutationObserver(refresh).observe(body,{attributes:true,attributeFilter:['class']});
  wide.addEventListener('change',refresh);
  window.addEventListener('resize',layout);
  panel.addEventListener('input',syncFaders);
  panel.addEventListener('change',syncFaders);
  refresh();
  // MIDI and lane writes can bypass bubbling input events.
  ui.syncFaders = syncFaders;
}
initContour();
