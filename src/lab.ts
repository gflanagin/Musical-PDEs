import './lens.ts';   // load order: the previous module first (see src/main.ts)
import { BRU } from './rd.ts';
import { MusicLab, analyze } from './music.ts';
import { audio, feat, offline } from './audio.ts';
import { P0, fluid, prm, sim, trial, setTrial } from './state.ts';
import { canvas, gl, renderReady, wgActive, wgx } from './gpu.ts';
import { step } from './sim.ts';
import { resetSongState, start, startAt, tick, ui } from './ui.ts';
import { rec } from './rec.ts';
import { lens } from './lens.ts';

// Development harness. No analysis, automatic playback or mapping until explicitly invoked.
window.__viz.lab = (() => {
  let busy = false, cancel = false, lastLog;
  const analyze=MusicLab.analyzeBuffer;

  function chemistryHash(data) {
    const words=new Uint32Array(data.buffer);
    let h=2166136261;
    for (const x of words) h=Math.imul(h^x,16777619);
    return (h>>>0).toString(16).padStart(8,'0');
  }

  function conditions() {
    return JSON.stringify({prm, lens:lens.on, canvas:[canvas.width,canvas.height],frame:rec.st.frame});
  }

  function prepare(data, variant, cues, seed, from, log) {
    const split = variant==='S12', auto = variant==='V3-auto';
    const impacts = auto ? data.events.filter((e: any)=>e.kind==='impact') :
      variant==='V3' ? cues.map(({build,impact},id)=>({build,raw:impact,...MusicLab.snap(impact,data.kicks),kind:'impact',id,src:'cue'})) : [];
    impacts.sort((a,b)=>a.t-b.t);
    const returns=variant==='Turing' ? data.events.filter((e: any)=>e.kind==='impact') : [];
    log.returns=returns;
    const pending = split ? data.events.concat(data.kicks.map(k=>({...k,kind:'kick'}))).sort((a,b)=>a.t-b.t) : impacts;
    let index=0, lastHigh=-Infinity, lastImpact=-Infinity, release=0;
    let cursor=0, frame=0, previous;
    while (cursor<data.kicks.length && data.kicks[cursor].t<=from) cursor++;
    const pinned=conditions();
    log.settings=JSON.parse(pinned);
    log.userAgent=navigator.userAgent;
    log.sampleRate=audio.buffer.sampleRate;
    log.capture=rec.crop(rec.st.frame==='win'?canvas.width/canvas.height:({'16:9':16/9,'9:16':9/16,'1:1':1})[rec.st.frame]).slice(2);
    const checkpoints=new Set(log.checkpoints.map(t=>Math.round((t-from)*60)));
    while (index<pending.length && pending[index].t<from) index++;
    return {
      reads: [], pinned, persist:variant==='Persist', health:log.health, random:MusicLab.streams(seed), split, forcing:log.forcing, events:log.events,
      kicks() {
        const first=cursor;
        while (cursor<data.kicks.length && data.kicks[cursor].t<=this.time) cursor++;
        return data.kicks.slice(first,cursor);
      },
      stepOnce() {
        this.time=from+(++frame)/60;
        step(1/60);
        if (checkpoints.has(frame)) {
          const id = frame, data = window.__viz.readChem();
          if (wgActive()) {
            this.reads.push(data.then(field => { log.hashes[id]=chemistryHash(field); })
              .catch(err => { this.error=err; }));
          } else {
            log.hashes[id]=chemistryHash(data);
            gl.bindFramebuffer(gl.FRAMEBUFFER,null);
          }
        }
      },
      advance(songTime,now) {
        if (this.error) return;
        if (conditions()!==pinned) throw Error('Lab controls or canvas changed');
        if (previous!==undefined) log.frames.push(now-previous);
        previous=now;
        const due=Math.floor((songTime-from)*60+1e-7);
        log.maxBehind=Math.max(log.maxBehind,(due-frame)/60);
        if (due-frame>6 && log.strict) throw Error('Lab simulation fell over 100 ms behind');
        // Never drop a physics step. Non-strict diagnostics can continue after a stall.
        const end=Math.min(due,frame+12);
        while (frame<end) this.stepOnce();
      },
      tick(t) {
        this.crossing=MusicLab.crossing(returns,t,BRU.Bc);
        if (this.crossing && this.crossing.age>=0 && this.crossing.age<1/60)
          log.events.push({...this.crossing.hit,applied:t});
        this.lowHit=0; this.impact=false;
        while (index<pending.length && pending[index].t<=t) {
          const e=pending[index++];
          let applied=true;
          if (e.kind==='impact') {
            if (split) this.lowHit=1;
            else { release=this.tension || 0; lastImpact=t; this.impact=true; }
          }
          if (e.kind==='kick') {
            applied=e.rk>data.kickMedian;
            if (applied) this.lowHit=1;
          }
          if (e.kind==='high' && t-lastHigh<.125) applied=false;
          if (e.kind==='high' && t-lastHigh>=.125) {
            lastHigh=t;
            for (const b of [4,5]) for (const m of fluid.bands[b].modes)
              m.phase+=.35*e.strength*Math.PI*(2*this.random('lab')-1);
          }
          log.events.push({...e,applied:applied?t:null});
        }
        const age=t-lastImpact;
        this.merge=age<=.1 || impacts.some((e: any)=>Math.abs(t-e.t)<=.1);
        this.propagate=age<1.5;
        this.ring=Math.max(0,1-age/.11);
        const next=impacts.find((e: any)=>t>=e.build && t<e.t);
        this.tension=next ? ((t-next.build)/(next.t-next.build))**1.5 : 0;
        this.focus=Math.max(this.tension,release*Math.max(0,1-age/.25));
        this.quietBreak=split && data.energy[Math.floor(t*10)]<.1;
      }
    };
  }

  async function run({song,seed=1,variant='V0',cues=[],t0=0,preroll=30,dur=40,record=true,strict=true,checkpoints=[t0],onFrame=null,leadFrames=2}: any={}) {
    if (busy || rec.on || offline.on || prm.mode!=='gs' || !renderReady()) throw Error('Use an idle Stirred session with graphics available.');
    if (!['V0','V3','S12','V3-auto','Persist','Turing','Bru'].includes(variant)) throw Error('Unknown lab variant');
    if (![t0,dur,preroll,seed].every(Number.isFinite) || t0<0 || dur<=0 || preroll<0) throw Error('Invalid lab interval');
    if (variant==='V3' && (!cues.length || cues.some(c=>!Number.isFinite(c.build) || !Number.isFinite(c.impact) || c.build>=c.impact)))
      throw Error('Provide build and impact times in song seconds');
    const model=variant==='Turing'||variant==='Bru' ? 'bru' : 'gs';
    if (Object.values(lens.on).some(Boolean) || Object.keys(P0).some(k=>JSON.stringify(prm[k])!==JSON.stringify(k==='kin'?model:P0[k])))
      throw Error('Use default Stirred settings with lens off for paired runs');
    if (onFrame && (typeof onFrame!=='function' || !Number.isInteger(leadFrames) || leadFrames<0))
      throw Error('Offline rendering requires a frame callback and a nonnegative integer lead');
    busy=true; cancel=false;
    let gain, recording=false, source;
    const oldLoop=audio.loop;
    const oldTrack={buffer:audio.buffer,name:audio.name,offset:audio.offset};
    const log: any=lastLog={seed,variant,t0,dur,preroll,cues,events:[],health:[],forcing:[],frames:[],maxBehind:0,hashes:{},checkpoints,strict};
    const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    try {
      await audio.init();
      if (audio.playing) throw Error('Pause playback before running the lab');
      let buffer=audio.buffer;
      if (song) {
        const response=await fetch(song);
        if (!response.ok) throw Error('Cannot load song: '+response.status);
        buffer=await audio.ctx.decodeAudioData(await response.arrayBuffer());
      }
      if (!buffer || t0+dur+.1>buffer.duration) throw Error('Select a track covering the entire interval plus 100 ms');
      const data=await analyze(buffer);
      if (Object.values(lens.on).some(Boolean) || prm.mode!=='gs' || offline.on)
        throw Error('Session changed during analysis');
      if (cancel || audio.playing || rec.on || document.hidden) throw Error('Run cancelled or tab inactive');
      gain=audio.monitor.gain.value;
      audio.monitor.gain.value=0;
      audio.buffer=buffer; audio.loop=false;
      if (song) audio.name=decodeURIComponent(song.split('/').pop());
      log.song=audio.name;
      const warmup=Math.round(Math.min(preroll,t0)*60);
      const from=onFrame ? t0-warmup/60 : Math.max(0,t0-preroll);
      // Reset history that normally persists across live track changes.
      feat.env.fill(0);
      Object.assign(feat,{db:null,prev:null,t:0,lastKick:-1,lastOnset:-1,kh:[],kl:[],kt:null,
        kickTop:null,kickD:.5,kickTau:.18,kickPitch:60,kickE:0,kickGain:1,prevBass:0,prevHm:0,
        loud:0,loudMed:0,loudSlow:0,bright:0,brightSlow:0,flash:0,fluxMean:.001,bassFluxMean:.001});
      setTrial(prepare(data,variant,cues,seed,from,log));
      for (let b=0;b<fluid.bands.length;b++) fluid.kickBand(b);
      Object.assign(sim,{splats:[],quiet:0,tokens:4,rdAcc:0,kickEnv:0,pulse:0,kIoi:[],kLast:-9,kclock:0,
        waveOn:false,swirl:[0,0],jogV:[0,0],ioi:0,cover:.2,bMean:0,bStd:.1,alpha:0,src:[.5,.5],padKick:0,srcPhase:0,lastScramble:-1,t:0,frame:0,bGate:[1,1,1,1,1,1]});
      if (onFrame) {
        // Wall time has no role in this path. Await the consumer before drawing again.
        trial.rendering=true;
        log.render={fps:60,leadFrames,from,count:0};
        log.capture=[canvas.width,canvas.height];
        const n=Math.ceil(dur*60);
        if (t0+(n-1+leadFrames)/60>=buffer.duration || warmup+leadFrames<1)
          throw Error('Insufficient pre-roll or audio for the requested lead');
        resetSongState();
        for (let i=1;i<warmup+leadFrames+n;i++) {
          if (cancel || !renderReady() || audio.playing || rec.on || conditions()!==trial.pinned)
            throw Error('Offline render interrupted');
          trial.stepOnce();
          const index=i-warmup-leadFrames;
          if (index>=0) {
            await onFrame(wgActive() ? wgx.canvas : canvas,index);
            log.render.count++;
          } else if (i%12===0) await wait(0);
        }
        await Promise.all(trial.reads);
        if (trial.error) throw trial.error;
        return log;
      }
      startAt(from); source=audio.src;
      const target=t0+audio.delay.delayTime.value;
      while (audio.time<target+dur) {
        if (trial.error) throw trial.error;
        if (audio.ctx.state!=='running') throw Error('Audio clock suspended');
        if (cancel || document.hidden || !audio.playing || audio.src!==source || prm.mode!=='gs' || !renderReady())
          throw Error('Lab interrupted');
        if (rec.on && !recording) throw Error('Manual recording started');
        if (record && !recording && audio.time>=target) {
          await rec.begin({restart:false});
          if (!rec.on) throw Error('Recorder failed to start');
          recording=true; log.startSkew=audio.time-target;
        }
        if (recording && !rec.on) throw Error('Recording interrupted');
        await wait(5);
      }
      if (record && !recording) throw Error('Missed recording interval');
      log.endSkew=audio.time-target-dur;
      await Promise.all(trial.reads);
      if (trial.error) throw trial.error;
      return log;
    } finally {
      if (recording && rec.on) rec.end();
      if (source && audio.src===source) audio.pause();
      if (!onFrame) {
        const ms=log.frames.slice().sort((a,b)=>a-b);
        log.timing={count:ms.length,mean:ms.reduce((a,b)=>a+b,0)/ms.length,p99:ms[Math.floor(ms.length*.99)],
          over25:ms.filter(t=>t>25).length,over50:ms.filter(t=>t>50).length};
        log.pairedTiming=ms.length>0 && log.maxBehind<=.1 && log.timing.over50<=ms.length*.01 &&
          Number.isFinite(log.endSkew) && (!record || Math.abs(log.startSkew)<=.05) && log.endSkew<=.05;
        if (!log.pairedTiming) log.warning='Timing check failed. Exclude this clip from paired comparisons.';
      }
      setTrial(null);
      if (gain!==undefined && !audio.src) {
        audio.loop=oldLoop;
        if (song) Object.assign(audio,oldTrack);
        ui.sync();
      }
      if (gain!==undefined) {
        // Drain the delayed path before reconnecting monitoring.
        await wait(100);
        audio.monitor.gain.value=gain;
      }
      busy=false;
    }
  }
  return {run, analyze, stop(){ cancel=true; }, get busy(){return busy;}, get log(){return lastLog;}};
})();
