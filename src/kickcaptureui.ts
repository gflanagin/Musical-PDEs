import { $, clamp } from './config.ts';
import { analyzeKick, capturePoints } from './kickcapture.ts';
import type { Route } from './kickmod.ts';

export function captureUI(reference, simplify, current:()=>Route, scope, save, refresh) {
  const source=$('kcSource'), view=$('kcView'), band=$('kcBand'), status=$('kcStatus'), file=$('kcFile');
  const offset=$('kcOffset'), capture=$('kcCapture'), fit=$('kcFit'), undo=$('kcUndo');
  let sample:AudioBuffer=null, version=0, busy=false, error='', last='', cache=null, previous=null;
  function reset() {
    version++; sample=null; source.value='song'; source.options[1].disabled=true;
    source.options[1].textContent='Sample'; offset.value=0; view.value='';
    cache=previous=null; last=error=''; busy=false;
  }
  function update() {
    const r=current();
    if(!r) return;
    const ref=source.value==='sample' && sample ? {buf:sample,start:0,end:sample.duration} : reference();
    const start=ref ? ref.start+(+offset.value||0)/1000 : 0;
    const [low,high]=band.value==='custom' ? [+$('kcLo').value,+$('kcHi').value] : band.value.split(',').map(Number);
    const smooth=clamp(+$('kcSmooth').value,1,150), gain=clamp(+$('kcGain').value,.1,5);
    $('kcRange').hidden=band.value!=='custom';
    $('kcSettings').hidden=!view.value;
    fit.disabled=!ref || start>=ref.end;
    undo.hidden=!previous || previous.r!==r || previous.after!==JSON.stringify(r);
    let msg=busy?'Decoding…':error;
    if (!msg && !ref) msg='Select one kick or import a sample.';
    if (!msg && (low<0 || low>=ref.buf.sampleRate/2 || (band.value==='custom' && high<=low))) msg='Check frequency range.';
    const key=[version,source.value,start,ref?.end,r.ms,low,high,smooth,gain].join('/');
    if(msg || !view.value) { cache=null;last=''; }
    else if(key!==last) {
      last=key;
      cache=analyzeKick(ref.buf,start,ref.end,r.ms,low,high,smooth,gain);
    }
    if (!msg && view.value) msg=cache ? (source.value==='song' ? 'Kick '+ref.start.toFixed(3)+' s' : 'Sample')+
      ' · '+Math.round((ref.end-start)*1000)+' ms available' : 'No signal in this window.';
    if(status.textContent!==msg) status.textContent=msg;
    capture.disabled=!!msg && !cache;
    fit.disabled=busy || fit.disabled;
    return {ref,start};
  }
  function show() { if(!view.value) view.value='both'; }
  view.onchange=()=>{ error='';update(); };
  source.onchange=()=>{error='';offset.value=0;show();update();};
  for(const id of ['kcBand','kcLo','kcHi','kcOffset','kcSmooth','kcGain']) $(id).onchange=()=>{
    const e=$(id);
    if(e.type==='number') e.value=clamp(+e.value||0,e.min===''?-5000:+e.min,e.max===''?3600000:+e.max);
    error='';update();
  };
  async function load(f:File) {
    if(!f) return;
    const v=++version;
    busy=true;error='';update();
    try {
      const ctx=new OfflineAudioContext(1,1,48000);
      const decoded=await ctx.decodeAudioData(await f.arrayBuffer());
      if(v!==version) return;
      sample=decoded; source.options[1].disabled=false; source.options[1].textContent=f.name;
      source.value='sample'; offset.value=0; show();
    } catch { if(v===version) error='Cannot decode sample. Try a PCM WAV.'; }
    finally { if(v===version) {busy=false;update();} }
  }
  $('kcImport').onclick=()=>file.click();
  file.onchange=()=>{const f=file.files[0];file.value='';void load(f);};
  const panel=$('ke');
  panel.addEventListener('dragover',ev=>{ev.preventDefault();ev.stopPropagation();});
  panel.addEventListener('drop',ev=>{
    ev.preventDefault();ev.stopPropagation();document.body.classList.remove('drag');
    void load(ev.dataTransfer.files[0]);
  });
  fit.onclick=()=>{
    const {ref,start}=update();
    if(!ref) return;
    scope.writable(current()).ms=clamp(Math.round((ref.end-start)*1000),10,5000);
    show(); save();refresh();
  };
  capture.onclick=()=>{
    show();update(); if(!cache) return;
    const original=current(), inherited=!scope.local().includes(original);
    const r=scope.writable(original), before=r.pts;
    r.pts=capturePoints(cache.env,+$('kcDetail').value,r.mode==='accumulate',simplify);
    previous={r,before,inherited,after:JSON.stringify(r)};
    save();refresh();
  };
  undo.onclick=()=>{
    const r=current();
    if(previous?.r!==r) return;
    if(previous.inherited) scope.local().splice(scope.local().indexOf(r),1);
    else r.pts=previous.before;
    previous=null; save(); refresh();
  };
  function draw(g,w,h) {
    if(!view.value || !cache) return;
    const {samples,env,wavePeak}=cache;
    g.save();
    if(view.value!=='env') {
      g.strokeStyle='rgba(126,184,239,.47)';g.beginPath();
      const scale=h*.47/wavePeak;
      for(let x=0;x<w;x++) {
        const a=Math.floor(x*samples.length/w),b=Math.ceil((x+1)*samples.length/w);
        let lo=0,hi=0;
        for(let j=a;j<b;j++) {lo=Math.min(lo,samples[j]);hi=Math.max(hi,samples[j]);}
        g.moveTo(x,h/2-hi*scale);g.lineTo(x,h/2-lo*scale);
      }
      g.stroke();
    }
    if(view.value!=='wave') {
      g.beginPath();g.strokeStyle='#71e8ce';g.setLineDash([4,3]);
      for(let i=0;i<env.length;i++) g.lineTo(i*w/(env.length-1),h*(1-env[i]));
      g.stroke();
    }
    g.restore();
  }
  return {update,draw,reset};
}
