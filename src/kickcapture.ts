import { kickBiquad } from './kick.ts';

function filter(x:Float32Array, coefficients:number[]) {
  const [b0,b1,b2,a1,a2]=coefficients;
  let s1=0,s2=0;
  for (let i=0;i<x.length;i++) {
    const v=x[i], y=b0*v+s1;
    s1=b1*v-a1*y+s2; s2=b2*v-a2*y; x[i]=y;
  }
}

// Only read the editor window. Pad shorter references with silence and keep
// stereo energy even if the signed channels would cancel in a mono mix.
export function analyzeKick(buf:AudioBuffer, start:number, end:number, ms:number, low:number, high:number, smooth:number, gain:number) {
  const sr=buf.sampleRate, n=Math.max(1,Math.round(sr*ms/1000)), from=Math.round(start*sr);
  const first=Math.max(0,from), last=Math.min(buf.length,Math.round(end*sr),from+n);
  if (last<=first) return null;
  const samples=new Float32Array(n), power=new Float64Array(n);
  let wavePeak=0;
  for(let c=0;c<buf.numberOfChannels;c++) {
    const x=new Float32Array(n);
    if(last>first) x.set(buf.getChannelData(c).subarray(first,last),first-from);
    if(low>0) filter(x,kickBiquad('high',low,sr));
    if(high>0 && high<sr/2) filter(x,kickBiquad('low',high,sr));
    // Ignore filter ringing outside the reference, especially across a kick boundary.
    for(let i=first-from;i<last-from;i++) {
      power[i]+=x[i]*x[i]/buf.numberOfChannels;
      if(Math.abs(x[i])>Math.abs(samples[i])) samples[i]=x[i];
      wavePeak=Math.max(wavePeak,Math.abs(samples[i]));
    }
  }
  // Centered RMS via running sums, sampled at most once per millisecond.
  const sums=new Float64Array(n+1);
  for(let i=0;i<n;i++) sums[i+1]=sums[i]+power[i];
  const half=Math.max(1,Math.round(sr*smooth/2000)), count=Math.max(32,Math.ceil(ms));
  const env=new Float32Array(count+1);
  let peak=0;
  for(let j=0;j<=count;j++) {
    const i=Math.round(j*n/count), a=Math.max(0,i-half), b=Math.min(n,i+half);
    if (i<first-from || i>last-from) continue;
    env[j]=Math.sqrt((sums[b]-sums[a])/(b-a));
    peak=Math.max(peak,env[j]);
  }
  if (!(peak>1e-8)) return null;
  for(let i=0;i<env.length;i++) env[i]=Math.min(1,gain*env[i]/peak);
  return {samples,env,wavePeak};
}

export function capturePoints(env:Float32Array, tolerance:number, hold:boolean, simplify) {
  if (!(tolerance>0)) tolerance=.025;
  const pts=Array.from(env,(v,i)=>({t:i/(env.length-1),v,c:0}));
  if (!hold) pts.at(-1).v=0;
  let result=simplify(pts,tolerance);
  while(result.length>128) { tolerance*=1.35; result=simplify(pts,tolerance); }
  return result;
}
