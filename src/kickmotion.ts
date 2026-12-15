import { isSpeed, LAT, resolveKick, valueAt } from './kickmod.ts';
import type { Bank, Route } from './kickmod.ts';

const zero = () => ({rotate:0, twist:0, hue:0, spin:0, angle:0, geoSpeed:0, geoTravel:0, geoRoll:0});
type Motion = ReturnType<typeof zero>;

// Exact integral of the same exponential segments used to draw the speed curve.
export function spinDegrees(r:Route, seconds:number) {
  const duration=r.ms/1000, u=seconds/duration;
  let area=0;
  for (let i=1;i<r.pts.length;i++) {
    const a=r.pts[i-1], b=r.pts[i], width=b.t-a.t;
    if (u<=a.t) break;
    const x=Math.min(1,(u-a.t)/width), k=a.c*6;
    const integral=Math.abs(k)<.001 ? x*x/2 : (Math.expm1(k*x)/k-x)/Math.expm1(k);
    area+=width*(a.v*x+(b.v-a.v)*integral);
  }
  return r.amount*(duration*area+Math.max(0,seconds-duration)*r.pts.at(-1).v);
}
function add(out:Motion,r:Route,age:number,gain:number) {
  const v=r.amount*gain*valueAt(r.pts,age*1000/r.ms);
  if (r.id==='spin') { out.spin+=v; out.angle+=gain*spinDegrees(r,age); }
  else if (r.id==='geoSpeed') { out.geoSpeed+=v; out.geoTravel+=gain*spinDegrees(r,age); }
  else out[r.id]+=v;
}

// Prefix sums describe fully settled kicks. Only kicks from the last five seconds
// can still be moving, so seeks cost a binary search plus a bounded local scan.
export function motionTrack(bank:Bank, kicks:Parameters<typeof resolveKick>[1][], lat = LAT) {
  const entries:{t:number,route:Route,gain:number,total:Motion}[]=[];
  const total=zero();
  for (const kick of kicks) {
    const {routes,intensity}=resolveKick(bank,kick), t=kick[0]+lat;
    for (const r of routes) {
      if (!r.on || (r.mode!=='accumulate' && !isSpeed(r.id))) continue;
      const delta=zero(), duration=r.ms/1000;
      add(delta,r,duration,intensity);
      // Store the intercept for the linear phase after the speed has settled.
      delta.angle-=delta.spin*(t+duration);
      delta.geoTravel-=delta.geoSpeed*(t+duration);
      for (const id of Object.keys(delta)) total[id]+=delta[id];
      entries.push({t,route:r,gain:intensity,total:{...total}});
    }
  }
  return (time:number) => {
    let lo=0,hi=entries.length;
    while (lo<hi) {
      const mid=(lo+hi)>>1;
      if (entries[mid].t<=time-5) lo=mid+1; else hi=mid;
    }
    const out=lo ? {...entries[lo-1].total} : zero();
    out.angle+=out.spin*time;
    out.geoTravel+=out.geoSpeed*time;
    for (let i=lo;i<entries.length && entries[i].t<=time;i++) {
      const e=entries[i]; add(out,e.route,time-e.t,e.gain);
    }
    return out;
  };
}
export function previewMotion(r:Route,ageMs:number) {
  const out=zero();
  if (r.mode==='accumulate'||isSpeed(r.id)) add(out,r,ageMs/1000,1);
  return out;
}
