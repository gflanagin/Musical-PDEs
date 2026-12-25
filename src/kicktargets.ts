import { BAND_NAMES, BAND_EDGES, VORTEX_MAX, CLUSTER_MAX } from './bands.ts';
import { RD } from './rd.ts';

type Spec = {name:string, group:string, min:number, max:number, peak:number, hint?:string};
const group = (group:string, hint?:string) =>
  (name:string, max:number, peak:number, min=0):Spec => ({name,group,min,max,peak,hint});

const flow = group('Flow and reaction');
const sharedFlow = group('Flow and reaction', 'Affects Stirred and Chladni. In Chladni, raise Stir the sand or add a Stir the sand envelope.');
const view = group('View and shading');
const trailing = group('View and shading', 'Turn on Feedback trails in View, or add a Trail amount envelope.');
const camera = group('Geometry', 'Select a 3D surface in View → Geometry.');
const orbit = group('Geometry', 'Choose the Exterior camera in View → Geometry.');
const inside = group('Geometry', 'Choose the camera inside the shape or on the strip in View → Geometry.');
const tunnel = group('Geometry', 'Choose Cylinder, Torus or Torus knot. Lobes and twist need nonzero lobe depth.');
export const geometryTargets = {
  geoSpeed: camera('Camera speed (°/s)',180,55,-180),
  geoTravel: camera('Path offset (°)',360,12,-360),
  geoRoll: camera('Camera roll (°)',180,25,-180),
  geoFov: camera('Field of view (°)',125,98,35),
  geoLookX: inside('Look sideways (°)',180,30,-180),
  geoLookY: inside('Look up / down (°)',90,20,-90),
  geoTilt: orbit('Orbit tilt (°)',90,58,-90),
  geoDistance: orbit('Orbit distance',2,.8,.65),
  geoBend: group('Geometry','Choose Torus.')('Bend radius',9,2,1.5),
  geoRadius: group('Geometry','Choose Torus knot.')('Tube radius',.8,.65,.15),
  geoTiles: group('Geometry','Whole repeats along the path. Matched reversed seams use odd counts.')('Repeats',20,4,1),
  geoDepth: tunnel('Lobe depth',.5,.32),
  geoLobes: tunnel('Lobes',12,7,2),
  geoTwists: tunnel('Tube twist',6,2,-6),
  geoDisplace: camera('Displacement',.9,.22,-.9),
  geoSoft: camera('Displacement smoothing',3,2),
};
const wave = group('Shockwaves', 'Set Shockwaves to On here or enable them in the Stirred or Aggregation panel.');
const stirredWave = group('Shockwaves', 'Stirred only. Set Shockwaves to On here or enable them in the panel.');
const plate = group('Chladni plate','Applies in Chladni plate mode.');
const crowd = group('Aggregation','Applies in Aggregation mode.');
const tracer = group('Flow tracers','Enable tracers in Stirred.');
const img = group('Image','Requires an active image in Stirred.');

type Band = 0|1|2|3|4|5;
function bands<P extends string>(prefix:P, title:string, label:string, max:number, peak:number) {
  const out = {} as Record<`${P}${Band}`,Spec>;
  BAND_NAMES.forEach((name,i)=>{
    const hz = BAND_EDGES[i]+'–'+BAND_EDGES[i+1]+' Hz';
    const hint = prefix==='g' ? hz+' · How much this band counts, in all three modes.' : hz+' · Lower k makes larger features. Scale is applied before rounding.';
    out[(prefix+i) as keyof typeof out]=group(title,hint)(label+' · '+name,max,peak,prefix==='g'?0:1);
  });
  return out;
}
function kinetics<K extends keyof typeof RD>(id:K, short:string) {
  const m=RD[id], make=group('Reaction · '+m.name,'Applies to '+m.name+' in Stirred.');
  const specs = {} as Record<`${K}${'Swing'|'P'|'Q'}`,Spec>;
  specs[(id+'Swing') as keyof typeof specs]=make(m.P[1]+' swing by ω · '+short,m.swing[1],m.swing[1],m.swing[0]);
  for(const i of [0,1]) {
    const [lo,hi]=m.range[i];
    specs[(id+(i?'Q':'P')) as keyof typeof specs]=make(m.lbl[i]+' · '+short,hi,m.man[i],lo);
  }
  return specs;
}
export const targets = {
  // Settings of a whole kick, stored alongside its envelopes so they inherit and copy with them (gates: never drawn).
  // gain scales its effects by the amount; restGate, in a section, fills in what is not set there from Default.
  waveGate: wave('Kick shockwaves',1,1),
  ripGate: stirredWave('Wave ripples',1,1),
  gain: view('Intensity',2,1), restGate: view('Use Default for the rest',1,1),
  flow: sharedFlow('Flow speed',3,3), stir: sharedFlow('Stir gain',3,3), reaction:flow('Reaction rate',2400,600),
  eddyScale:sharedFlow('Vortex scale',2,1.5,.5),
  ...bands('g','Band strength','Strength',3,3),
  ...bands('eddyK','Vortex wavenumbers','Vortex k',VORTEX_MAX,4),
  wave:{...wave('Wave emission',1,1),hint:'Set Shockwaves to On here or enable them in the panel. Emission follows bass energy.'}, wspeed:wave('Wave speed',3,1.6,.3), wpush:wave('Wave push',600,300),
  alphaMax:stirredWave('Refraction max',4,3), beta:stirredWave('Wave reaction change',3600,1200,-2400),
  wfill:stirredWave('Wave erase / fill',30,24,-30),
  ...kinetics('gs','GS'), ...kinetics('bru','Bru'), ...kinetics('bar','Barkley'), ...kinetics('cgl','CGL'),
  aggregation:crowd('Aggregation speed',18,12), clusterScale:crowd('Cluster scale',2,1.5,.5),
  meps:crowd('Pull',2,1.25,.2), mlam2:{...crowd('Peak cap strength',.03,.015,.001),hint:'Enable Peak cap in Aggregation.'},
  ...bands('clusterK','Cluster wavenumbers','Cluster k',CLUSTER_MAX,4),
  sand:plate('Sand motion (x)',9,5), cfs:plate('Pitch scale',2,1.5,.5), cgam:plate('Resonance width',40,24,4),
  ckap:plate('Bounce',3,2), cchi:plate('Settle',3,2), cstir:plate('Stir the sand',3,1),
  csb:plate('Sand brightness',1,.8,.05), ctrail:plate('Sand trail',.5,.25),
  hue:view('Color shift (°)',180,60,-180), twist:view('Twist (°)',360,90,-360), bulge:view('Pinch / bulge',1,.5,-1),
  spin:view('Spin (°/s)',360,90,-360), rotate:view('Rotate (°)',360,45,-360), bloom:view('Bloom',1,.35),
  relief:view('Relief',4,2), zoom:view('Zoom (×)',4,1.5,1/16), multiScale:view('Broad slopes',1,.75),
  curvature:view('Curvature',1,.7), occlusion:view('Occlusion',1,.65),
  fbMix:view('Trail amount',1,1), fbLen:trailing('Trail time (s)',10,4,.2), fbRot:trailing('Trail turn (°/s)',360,90,-360),
  fbZoom:trailing('Trail growth (%/s)',300,120,-300),
  fxWarp:view('Flow warp',1,.6), fxSplit:view('Color split',1,.6), fxEdge:view('Edge lines',1,.8),
  fxBri:view('Brightness',2,.6,-2), fxCon:view('Contrast',2,.8,-1), fxSat:view('Saturation',3,2),
  ...geometryTargets,
  trTau:tracer('Tracer trail',1.5,.85), trA:tracer('Tracer brightness',1,.8,.05),
  imgH:img('Image hold',1,.3), imgR:img('Image refill',8,4), imgK:img('Image strength',1,.5),
};
export type Target=keyof typeof targets;
export const isGate = (id:string) => id==='waveGate' || id==='ripGate' || id==='gain' || id==='restGate';
