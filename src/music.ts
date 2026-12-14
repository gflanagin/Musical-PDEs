// File analysis for the opt-in music lab. Times are seconds from decoded sample zero.
import { FFT } from './fluid.ts';
import { KICK, kickBiquad, KickDetector } from './kick.ts';

// analyzeBuffer stringifies createMusicLab, FFT, KickDetector, kickBiquad and KICK into a Worker, so the
// body below must use those names directly (no import aliases).

export function createMusicLab() {
  const clamp01 = x => Math.min(1, Math.max(0, x));
  const quantile = (xs, p) => xs.slice().sort((a,b) => a-b)[Math.floor((xs.length-1)*p)];
  const median = xs => quantile(xs, 0.5);
  const db = x => 10 * Math.log10(Math.max(1e-14, x));

  function streams(seed) {
    const generators = new Map();
    return name => {
      if (!generators.has(name)) {
        let state = seed >>> 0;
        for (const c of name) state = Math.imul(state ^ c.charCodeAt(0), 16777619);
        generators.set(name, () => {
          state = (state + 0x9e3779b9) | 0;
          let x = Math.imul(state ^ state >>> 16, 0x21f0aaad);
          x = Math.imul(x ^ x >>> 15, 0x735a2d97);
          return ((x ^ x >>> 15) >>> 0) / 4294967296;
        });
      }
      return generators.get(name)();
    };
  }

  function drive(levels) {
    const gate = Math.max(-70, quantile(levels, .95) - 40);
    const active = levels.filter(x => x > gate);
    if (!active.length) return levels.map(() => 0);
    const mid = median(active), span = Math.max(12, quantile(active,.9)-quantile(active,.1));
    return levels.map((x,i) => {
      if (x <= gate) return 0;
      const window = levels.slice(Math.max(0,i-15),i+15).filter(v=>v>gate);
      const mean = window.reduce((sum,v)=>sum+10**(v/10),0)/window.length;
      return clamp01(.5 + (db(mean) - mid)/span);
    });
  }

  // Median contrast locates the section. Refine the edge before matching a detector timestamp.
  function snap(raw, kicks) {
    const k=kicks.find(k=>k.t>=raw-.1 && k.t<=raw+.15);
    return {t:k ? k.t : raw+.028, snapped:!!k};
  }

  // Interpolating two unit vectors shortens the result. Renormalize after blending.
  function redistribute(amps, tension) {
    const norm=Math.hypot(...amps), mix=.5*clamp01(tension);
    if (!norm || !mix) return;
    for (let b=0;b<6;b++)
      amps[b]=(1-mix)*amps[b]+mix*norm*(b<3?3:1)/Math.sqrt(30);
    const scale=norm/Math.hypot(...amps);
    for (let b=0;b<6;b++) amps[b]*=scale;
  }

  function sections(low, kicks) {
    const candidates = [];
    for (let i=40; i+20<=low.length; i++) {
      const before = median(low.slice(i-40,i)), after = median(low.slice(i,i+20));
      const delta = after-before;
      if (Math.abs(delta)<15 || Math.max(before,after)<-70) continue;
      const sign = Math.sign(delta);
      let edge=i, best=-Infinity;
      for (let j=Math.max(2,i-20); j<=i+10; j++) {
        const rise = sign * (low[j]+low[j+1]-low[j-1]-low[j-2]);
        if (rise>best) { best=rise; edge=j; }
      }
      const raw=edge/10;
      const match = sign>0 ? snap(raw,kicks) : {t:raw,snapped:false};
      candidates.push({kind:sign>0?'impact':'dropout', raw, ...match,
        strength:Math.abs(delta), src:'file'});
    }
    const events=[];
    for (const c of candidates.sort((a,b)=>b.strength-a.strength)) {
      if (!events.some(e=>e.kind===c.kind && Math.abs(e.t-c.t)<8)) events.push(c);
    }
    let start;
    for (const e of events.sort((a,b)=>a.t-b.t)) {
      if (e.kind==='dropout') start=e.t;
      else {
        if (e.t-start<=32) e.build=start;
        start=undefined;
      }
    }
    return events;
  }

  function analyze(channels, sr) {
    const size=2048, fft=new FFT(size), re=new Float64Array(size), im=re.slice();
    const win=Float64Array.from(re,(_,i)=>.5-.5*Math.cos(2*Math.PI*i/size));
    const power=new Float64Array(size/2), prev=power.slice();
    const n=channels[0].length, mono=new Float32Array(16384), detector=new KickDetector(sr);
    for (let i=0;i<n;i+=mono.length) {
      const part=mono.subarray(0,Math.min(n-i,mono.length));
      part.fill(0);
      for (const ch of channels) for (let j=0;j<part.length;j++) part[j]+=ch[i+j]/channels.length;
      detector.push(part);
    }
    const kicks=detector.out, levels=[], low=[], hits=[], history=[];
    let total=0, bass=0, count=0, last=-1;
    const frames=Math.ceil(n*60/sr);
    for (let f=0; f<frames; f++) {
      const center=Math.round(f*sr/60);
      power.fill(0);
      for (const ch of channels) {
        for (let i=0;i<size;i++) re[i]=(ch[center+i-size/2] || 0)*win[i];
        im.fill(0);
        fft.transform(re,im,-1);
        for (let k=1;k<power.length;k++) power[k]+=(re[k]**2+im[k]**2)*16/(3*size*size*channels.length);
      }
      let flux=0;
      for (let k=1;k<power.length;k++) {
        const hz=k*sr/size, p=power[k];
        total+=p;
        if (hz>=40 && hz<=150) bass+=p;
        if (hz>=5000) {
          const v=Math.log1p(1000*Math.sqrt(p));
          flux+=Math.max(0,v-prev[k]);
          prev[k]=v;
        }
      }
      count++;
      if (count===6 || f===frames-1) {
        levels.push(db(total/count)); low.push(db(bass/count));
        total=bass=count=0;
      }
      if (history.length>=6 && f-last>=3 && flux>1) {
        const m=median(history), mad=median(history.map(x=>Math.abs(x-m)));
        const z=(flux-m)/Math.max(.5,mad);
        if (z>3) { hits.push({kind:'high',raw:f/60,t:f/60+size/(2*sr)+.028,strength:Math.min(1,z/12),src:'file'}); last=f; }
      }
      history.push(flux);
      if (history.length>60) history.shift();
    }
    const events=sections(low,kicks).concat(hits).sort((a,b)=>a.t-b.t);
    events.forEach((e,id)=>e.id=id);
    return {energy:drive(levels), lowEnergy:drive(low), events, kicks, kickMedian:median(kicks.map(k=>k.rk)) ?? Infinity};
  }
  const cache = new WeakMap();

  async function analyzeBuffer(buffer) {
    if (cache.has(buffer)) return cache.get(buffer);
    const source = `const KICK = ${JSON.stringify(KICK)};
      const kickBiquad = ${kickBiquad}; const KickDetector = ${KickDetector}; const FFT = ${FFT};
      const createMusicLab = ${createMusicLab};
      onmessage = ({data}) => postMessage(createMusicLab().analyze(data.channels, data.rate));`;
    const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));
    let worker;
    try {
      worker = new Worker(url);
      const channels = Array.from({length:Math.min(2,buffer.numberOfChannels)}, (_,i)=>buffer.getChannelData(i).slice());
      const result = await new Promise((resolve,reject) => {
        worker.onmessage = e => resolve(e.data);
        worker.onerror = e => reject(new Error(e.message));
        worker.postMessage({channels,rate:buffer.sampleRate}, channels.map(c=>c.buffer));
      });
      cache.set(buffer,result);
      return result;
    } finally {
      worker?.terminate();
      URL.revokeObjectURL(url);
    }
  }

  // The threshold assumes uniform coefficients. Suppress the spatial swing near the crossing.
  function crossing(returns,t,critical) {
    const hit=returns.find(e=>e.t-t<=.5 && t-e.t<1.2);
    if (!hit) return null;
    const age=t-hit.t;
    const weight=clamp01(Math.min((age+.5)/.32,(1.2-age)/.5));
    const B=critical*(age<0 ? .96+.035*clamp01((age+.18)/.18) : 1.01+.48*clamp01(age/.12));
    return {hit,age,B,weight,rate:age<0 ? 60 : 600};
  }

  return {streams,drive,sections,analyze,snap,redistribute,analyzeBuffer,crossing};
}
export const MusicLab = createMusicLab();
export const { streams, drive, sections, analyze, snap, redistribute, analyzeBuffer, crossing } = MusicLab;
