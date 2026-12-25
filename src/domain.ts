// Chart sizes in the undeformed geometry. Camera motion and audio modulation
// never enter this calculation.
export const knots = [[2,3], [2,5], [3,4], [3,5]];
export type ShapeSettings = {Shape:number, Bend:number, Radius:number, Knot:number, Tiles:number, BC:number,
  Turns?:number};   // half twists of the Möbius strip, odd

// Invert cumulative length once per path. The sample count is divisible
// by both mesh densities (384 and 768) and all bottle profile intervals.
function arcMap(speed:(t:number)=>number, radius=(t:number)=>1) {
  const count=3072, steps=count*4;
  const cumulative=new Float64Array(steps+1);
  let weightedRadius=0;
  for(let i=0;i<steps;i++) {
    const t=(i+.5)/steps, ds=speed(t)/steps;
    cumulative[i+1]=cumulative[i]+ds;
    weightedRadius+=radius(t)*ds;
  }
  const length=cumulative[steps], inverse=new Float32Array(count+1);
  for(let i=1,j=0;i<count;i++) {
    const d=i*length/count;
    while(cumulative[j+1]<d) j++;
    inverse[i]=(j+(d-cumulative[j])/(cumulative[j+1]-cumulative[j]))/steps;
  }
  inverse[count]=1;
  return {inverse,length,aspect:length*length/(2*Math.PI*weightedRadius)};
}

// The bottle's b=0 meridian follows (centre.x, centre.y, radius).
// Include the flare and the rolled lip, where the centre alone doubles back.
export const bottlePath=arcMap(t=>{
  if(t<.25) {
    const q=4*t;
    return Math.hypot(4.3,12*q*(1-q))/.25;
  }
  if(t<.4375) return Math.PI/.1875;
  if(t<.875) {
    const q=(t-.4375)/.4375;
    return Math.hypot(4.3,1.32*6*q*(1-q))/.4375;
  }
  return .66*Math.PI/.125;
},t=>{
  if(t<.4375) return .36;
  const q=(t-.4375)/.4375;
  if(t<.875) return .36+1.32*q*q*(3-2*q);
  return 1.02+.66*Math.cos(Math.PI*(t-.875)/.125);
});
export const knotPaths=knots.map(([p,q])=>arcMap(t=>
  2*Math.PI*Math.hypot(p*(3+Math.cos(2*Math.PI*q*t)),q)));
export const uniformPath=new Float32Array([0,1]);
export function surfaceAspect(g:ShapeSettings) {
  switch(g.Shape) {
    case 2: return g.Bend;
    case 4: return 3*Math.PI;
    case 5: return bottlePath.aspect;
    case 6: return knotPaths[g.Knot].aspect/g.Radius;
    default: return 1;
  }
}
export function gridSize(budget:number, aspect:number):[number,number] {
  // Fit whole 16×16 blocks inside the budget. Search around the ideal
  // short side to avoid losing a large fraction of a narrow domain.
  const blocks=(budget/16)**2, ratio=Math.max(aspect,1/aspect);
  let best=Infinity, width=0, height=0;
  const short=Math.sqrt(blocks/ratio);
  for(let h=Math.max(2,Math.floor(short)-2);h<=Math.ceil(short)+2;h++) {
    const w=Math.min(Math.floor(blocks/h),Math.round(h*ratio));
    const score=Math.abs(Math.log(w/h/ratio)) + .6*(1-w*h/blocks);
    if(score<best) { best=score; width=w*16; height=h*16; }
  }
  return aspect>=1 ? [width,height] : [height,width];
}
// The flow on a chart of physical aspect `ratio` (area (2π)², cells as the square's): a periodic rectangle, or a
// double cover of a twisted chart, which is its first fx × fy share. vs: chart length per flow length, relative
// to the square (displacements in chart cells scale by it).
export function flowDomain(ratio:number, cover:number) {
  const fx = cover ? .5 : 1, fy = cover===2 ? .5 : 1, r = Math.sqrt(ratio);
  return {sx:r/fx, sy:1/(r*fy), fx, fy, vsx:1/r, vsy:r};
}
export function domainPlan(g:ShapeSettings, mode:string, aspect:number, across:number) {
  const twisted = !!g.BC && (g.Shape===4 || g.Shape===5);
  const loop = g.Shape===2 || g.Shape===6;
  const active = mode!=='square' && (loop || twisted);
  const along = twisted ? Math.min(19,2*Math.floor(g.Tiles/2)+1) : g.Tiles;
  const transverse = active && g.Shape!==4 ? across : 1;
  const ratio = mode==='custom' ? aspect : active ? surfaceAspect(g)*transverse/along : 1;
  // a matched chart of a twisted surface carries its flow on a double cover: 1 Klein bottle, 2 Möbius strip
  const cover = active && twisted ? (g.Shape===4 ? 2 : 1) : 0;
  return {active,twisted,along,transverse,ratio,cover};
}
