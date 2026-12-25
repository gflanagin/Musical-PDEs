import { bottlePath, knots, knotPaths, surfaceAspect } from './domain.ts';
import type { ShapeSettings } from './domain.ts';

const tau = 2*Math.PI;
export type MetricSettings = Pick<ShapeSettings,'Shape'|'Radius'|'Knot'|'Bend'|'Turns'> & {along:number};

// A single chemistry cell can only represent multiple points if their
// metrics agree. Knot coefficients repeat once for each poloidal turn.
export function compatibleMetric(g:ShapeSettings, along:number, across:number) {
  return across===1 && (along===1 || g.Shape===2 ||
    (g.Shape===6 && knots[g.Knot][1]%along===0));
}

function parameter(table:Float32Array,s:number) {
  const t=s*(table.length-1), i=Math.min(Math.floor(t),table.length-2);
  return table[i]+(t-i)*(table[i+1]-table[i]);
}

// In the tangent frame with second axis along the cross-section, the two
// coordinate derivatives are (a,b) and (0,c). Precompute their dependence
// on the longitudinal coordinate once per column.
function column(g:MetricSettings,s:number) {
  switch(g.Shape) {
    case 2: return {length:tau*g.Bend,r:1,x:1/g.Bend,y:0,twist:0};
    case 4: return {length:3*tau,r:1,x:Math.cos((g.Turns ?? 1)*Math.PI*s),y:0,twist:0};
    case 6: {
      const [p,q]=knots[g.Knot], path=knotPaths[g.Knot];
      const angle=tau*q*parameter(path.inverse,s);
      const cos=Math.cos(angle), h=3+cos, v2=(p*h)**2+q*q;
      // Project the tangent derivative onto the two normals in knot().
      // Rotation of the normal frame contributes the mixed derivative.
      return {length:path.length,r:g.Radius,
        x:g.Radius*(h*p*p*cos+q*q)/v2,
        y:-g.Radius*p*(2*q*q+(p*h)**2)*Math.sin(angle)/(v2*Math.sqrt(v2)),
        twist:g.Radius*3*p*q/v2};
    }
    case 5: {
      const t=parameter(bottlePath.inverse,s);
      let y=0, r=.36;
      if(t<.25) {
        const q=4*t;
        y=r*4.3*12*(1-2*q)/Math.pow(4.3**2+(12*q*(1-q))**2,1.5);
      } else if(t<.4375) y=-r;
      else if(t<.875) {
        const q=(t-.4375)/.4375;
        r+=1.32*q*q*(3-2*q);
      } else r=1.02+.66*Math.cos(Math.PI*(t-.875)/.125);
      return {length:bottlePath.length,r,x:0,y,twist:0};
    }
    default: throw Error('No surface metric for this chart');
  }
}

// Corner values of (J g^11, J g^22, J g^12, J) in cell coordinates.
// Normalize by mean cell area so the kinetics retain their grid-unit scale.
export function surfaceMetric(g:MetricSettings,w:number,h:number,data=new Float32Array(4*(w+1)*(h+1))) {
  const columns=Array.from({length:w},(_,i)=>column(g,i/(w*g.along)));
  const length=columns[0].length;
  const scale=Math.sqrt(w*h*g.along*surfaceAspect({...g,BC:1,Tiles:g.along}))/length;
  const dx=length*scale/(w*g.along), dy=scale/h;
  let bound=1, limited=false;
  for(let j=0;j<h+(g.Shape===4?1:0);j++) {
    const angle=tau*j/h, cos=Math.cos(angle), sin=Math.sin(angle), offset=2*j/h-1;
    for(let i=0;i<w;i++) {
      const col=columns[i];
      let a=dx*(1+col.x*cos+col.y*sin), c=tau*col.r*dy;
      if(g.Shape===4) {
        a=dx*Math.sqrt((3+offset*col.x)**2+(.5*(g.Turns ?? 1)*offset)**2)/3;
        c=2*dy;
      }
      const b=dx*col.twist;
      const J=Math.max(Math.abs(a*c),1e-6);
      const A=c*c/J, C=(a*a+b*b)/J, B=-b*c/J;
      // Bound the absolute row sum relative to the flat five-point stencil.
      // At most six Euler substeps, even for extreme custom aspect ratios.
      const rate=(A+C+Math.abs(B))/(2*J);
      const k=Math.min(1,6/rate);
      limited ||= k<1;
      bound=Math.max(bound,Math.min(rate,6));
      const idx=4*(j*(w+1)+i);
      data[idx]=k*A; data[idx+1]=k*C; data[idx+2]=k*B; data[idx+3]=J;
    }
  }
  if(g.Shape!==4) data.copyWithin(4*h*(w+1),0,4*w);
  const reversed=g.Shape===4 || g.Shape===5;
  for(let j=0;j<=h;j++) {
    const dest=4*(j*(w+1)+w), src=4*(reversed?h-j:j)*(w+1);
    data.copyWithin(dest,src,src+4);
    if(reversed) data[dest+2]*=-1;
  }
  return {data,substeps:Math.ceil(bound),limited};
}

// The base surface's metric (E, F, G) in chart coordinates: s along one tile, t across, both in [0, 1]
// (the Möbius strip's walls at t = 0, 1). The same surface as surfaceMetric, unscaled.
export function chartMetric(g:MetricSettings) {
  return (s:number,t:number):[number,number,number] => {
    const col=column(g,(((s%1)+1)%1)/g.along), L=col.length/g.along;
    if(g.Shape===4) {
      const o=2*t-1, a=L*Math.sqrt((3+o*col.x)**2+(.5*(g.Turns ?? 1)*o)**2)/3;
      return [a*a,0,4];
    }
    const angle=tau*t, a=L*(1+col.x*Math.cos(angle)+col.y*Math.sin(angle)), b=L*col.twist, c=tau*col.r;
    return [a*a+b*b,b*c,c*c];
  };
}
