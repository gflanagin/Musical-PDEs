// Aggregation on WebGPU. Keep the same packed complex fields and discrete symbols as mfg.ts.
import { MFG, mfgController } from './mfg.ts';
import { CELL, layout, type StirGPU } from './stirgpu.ts';

const N = MFG.N, NR = N/8;
const fftSpec = layout([['axis','u'],['sign','f']]);
const driftSpec = layout([['dt','f'],['dx','f'],['limit','f'],['pressure','f'],['wk','f'],['cap','f'],['pushC','f']]);
const solveSpec = layout([['bands','a3:6'],['mob','v3'],['dt','f'],['an','v3'],['nu','f'],['lam','f'],['stab','f']]);
const redSpec = layout([['pad','f']]);
const coverSpec = layout([['shape','i']]);
// Orthogonal projection onto the deck-invariant fields. The Klein chart
// occupies half of the FFT torus. Reflecting both free edges of the strip
// also halves the y interval. Averaging the orbit preserves total mass.
const COVER = `
${CELL}
  let other = p.x+NS/2;
  let y = -1-p.y;
  var v = 0.5*(src[ix]+fc(vec2i(other,y)));
  if (u.shape==4) {
    v = 0.25*(src[ix]+fc(vec2i(p.x,y))+fc(vec2i(other,NS/2+y))+fc(vec2i(other,NS/2+p.y)));
  }
  dst[ix] = v;
}`;

// One workgroup per line. Each thread owns one butterfly, operating on two
// complex fields. The entire transform stays in shared memory between barriers.
const FFT = `
var<workgroup> line: array<vec4f, ${N}>;
fn address(row: u32, j: u32) -> u32 {
  return select(row*u32(NS)+j, j*u32(NS)+row, u.axis==1u);
}
@compute @workgroup_size(${N/2})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let halfN=u32(NS)/2u;
  let row=group.x;
  let shift=32u-firstLeadingBit(u32(NS));
  line[reverseBits(t)>>shift]=src[address(row,t)];
  line[reverseBits(t+halfN)>>shift]=src[address(row,t+halfN)];
  for (var span=1u; span<u32(NS); span*=2u) {
    workgroupBarrier();
    let k=t%span; let i=2u*(t-k)+k;
    let a=line[i]; let b=line[i+span];
    let w=aux[k*(halfN/span)].xy;
    let z=w.x*b+(u.sign*w.y)*vec4f(-b.y,b.x,-b.w,b.z);
    line[i]=a+z; line[i+span]=a-z;
  }
  workgroupBarrier();
  dst[address(row,t)]=line[t];
  dst[address(row,t+halfN)]=line[t+halfN];
}`;

const DRIFT = `
fn face(p: vec2i, q: vec2i) -> f32 {
  let a=fc(p).zw; let b=fc(q).zw;
  let c=u.limit*u.dx/u.dt;
  var kick=0.0;
  if (u.wk!=0.0) {
    let cap=min(u.cap,u.pushC*u.dx/u.dt);
    let jump=ax(wrap(q,NS)*NA/NS).x-ax(wrap(p,NS)*NA/NS).x;
    if (!badf(jump)) { kick=clamp(u.wk*jump,-cap,cap); }
  }
  let v=clamp(-(b.y-a.y)/u.dx+kick,-c,c);
  return max(select(b.x,a.x,v>0.0),0.0)*v;
}
${CELL}
  let x=vec2i(1,0); let y=vec2i(0,1);
  let div=face(p,p+x)-face(p-x,p)+face(p,p+y)-face(p-y,p);
  let m=src[ix].z; let excess=max(m-1.0,0.0);
  dst[ix]=vec4f(m-u.dt*div/u.dx,u.pressure*excess*excess,0,0);
}`;

// Separate the two real transforms using conjugate symmetry. The zero mode
// fixes mean density at one. Pack m and V together for the inverse FFT.
const SOLVE = `
${CELL}
  let k=vec2f(select(p-vec2i(NS),p,p<vec2i(NS/2)));
  let z=src[ix].xy; let zm=fc(-p).xy;
  let rh=0.5*vec2f(z.x+zm.x,z.y-zm.y);
  let qh=0.5*vec2f(z.y+zm.y,zm.x-z.x);
  let dx=6.283185307/f32(NS); let s=sin(k*dx*0.5);
  let lap=-4.0/(dx*dx)*dot(s,s);
  let ratio=u.mob.x/clamp(length(k),u.mob.y,u.mob.z);
  let mob=ratio*ratio;
  let den=1.0-u.dt*(u.nu+u.stab)*mob*lap;
  var mh=(rh-u.dt*u.stab*mob*lap*aux[ix].xy)/den;
  if (ix==0u) { mh=vec2f(f32(NS*NS),0); }
  let kk=length(vec2f(dot(k,u.an.xy)*u.an.z,dot(k,vec2f(-u.an.y,u.an.x))));
  var well=0.0;
  for (var i=0; i<6; i++) {
    let band=u.bands[i]; let d=(kk-band.y)/band.z;
    well=min(well,-band.x*exp(-0.5*d*d));
  }
  let vh=mob*((u.lam+well)*mh+qh);
  dst[ix]=vec4f(mh,(mh+vec2f(-vh.y,vh.x))/f32(NS*NS));
}`;

const REDUCE = `
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let p=vec2i(g.xy)*8;
  var s=vec4f(-1e30,0,0,1e30);
  for (var j=0; j<8; j++) { for (var i=0; i<8; i++) {
    let q=p+vec2i(i,j); let c=fc(q).zw;
    let dv=max(abs(fc(q+vec2i(1,0)).w-c.y),abs(fc(q+vec2i(0,1)).w-c.y));
    s=vec4f(max(s.x,c.x),max(s.y,dv),s.z+c.x,min(s.w,c.x));
  } }
  s.z/=64.0;
  dst[g.y*u32(NS/8)+g.x]=s;
}`;

export function createAggregation(gpu: StirGPU, surfaceParams, initial?: Float32Array) {
  if (N<64 || N>512 || (N & (N-1))) throw Error('Unsupported aggregation FFT size');
  const dev=gpu.dev;
  const buffer=(label:string, count=N*N)=>dev.createBuffer({label,size:16*count,
    usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
  const A=buffer('drift'), B=buffer('density + potential'), X=[buffer('spectrum 0'),buffer('spectrum 1')];
  const roots=buffer('FFT roots',N/2), table=new Float32Array(2*N);
  for(let i=0;i<N/2;i++) {
    table[4*i]=Math.cos(2*Math.PI*i/N); table[4*i+1]=Math.sin(2*Math.PI*i/N);
  }
  dev.queue.writeBuffer(roots,0,table);
  const stats=buffer('density stats',NR*NR);
  const stage=dev.createBuffer({size:stats.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  let xc=0, generation=0, busy=false;
  let projected = 0;
  function project() {
    const shape = gpu.boundary?.() || 0;
    if (shape && shape !== projected) {
      gpu.kernel('cover', COVER, coverSpec, {shape}, B, A, roots, N, N);
      gpu.encoder().copyBufferToBuffer(A,0,B,0,B.size);
    }
    projected = shape;
  }
  const {st, push, reseed, advance, setPush, updateStats}=mfgController(upload,measure,step);
  function fft(src,work,dst,sign) {
    gpu.kernel('fft',FFT,fftSpec,{axis:0,sign},src,work,roots,N,N,N,1);
    gpu.kernel('fft',FFT,fftSpec,{axis:1,sign},work,dst,roots,N,N,N,1);
  }
  function solve(dt) {
    const {angle,stretch}=MFG.opt;
    const bands=st.D.flatMap((d,i)=>[d,MFG.shells[i],MFG.shells[i]*MFG.srel[i]]);
    gpu.kernel('solve',SOLVE,solveSpec,{bands,mob:MFG.mob,dt,an:[Math.cos(angle),Math.sin(angle),1/stretch],
      nu:MFG.nu,lam:MFG.lam,stab:st.A},A,X[1-xc],X[xc],N,N);
    xc=1-xc;
    fft(X[xc],A,B,1);
    projected = 0;
    project();
  }
  function upload(m) {
    generation++;
    gpu.flush();
    const data=new Float32Array(N*N*4);
    for(let i=0;i<m.length;i++) data[i*4]=m[i];
    dev.queue.writeBuffer(A,0,data);
    gpu.encoder().clearBuffer(X[xc]);
    fft(A,B,A,-1);
    solve(0);
  }
  function step(dt) {
    project();
    gpu.kernel('drift',DRIFT,driftSpec,{dt,dx:2*Math.PI/N,limit:MFG.clampC,pressure:MFG.opt.lam2,
      wk:push.k,cap:push.cap,pushC:MFG.pushC},B,A,gpu.wave.s[gpu.wave.cur],N,gpu.nw);
    fft(A,B,A,-1);
    solve(dt);
    st.steps++; st.t+=dt;
  }
  function measure(dtReal) {
    if (busy) return;
    busy=true;
    const gen=generation;
    gpu.kernel('densityStats',REDUCE,redSpec,{},B,stats,roots,N,N,NR/8,NR/8);
    gpu.encoder().copyBufferToBuffer(stats,0,stage,0,stats.size);
    gpu.after.push(async()=>{
      try {
        await stage.mapAsync(GPUMapMode.READ);
        const data=new Float32Array(stage.getMappedRange().slice(0));
        stage.unmap();
        if(gen===generation && !gpu.lost) updateStats(data,dtReal);
      } catch(err) { if(!gpu.lost) console.error(err); }
      finally { busy=false; }
    });
  }
  function draw(canvas,o) {
    project();
    gpu.draw(N,{uRes:[canvas.width,canvas.height],uZoom:o.zoom,...surfaceParams(o.hue),uFlash:o.flash,
      uMref:st.mref,uView:o.view,uCm:o.cm.a,uCmN:o.cm.n,uWaveVis:o.wave?1:0,uE0:o.e0||40},
      undefined,undefined,'crowd',B);
  }
  async function read() {
    const data=await gpu.read(B), m=new Float32Array(N*N), V=new Float32Array(N*N);
    for(let i=0;i<m.length;i++){ m[i]=data[4*i+2]; V[i]=data[4*i+3]; }
    return {m,V};
  }
  if(initial) upload(initial); else reseed();
  return {N,st,step,advance,upload,read,measure,draw,setPush,reseed};
}
