import { points, presets, route } from './kickmod.ts';
import type { Route, Target } from './kickmod.ts';

// Timing is in milliseconds. Custom shapes use normalized [time, value, curvature].
// Every preset expands into ordinary editable routes before it enters the bank.
const snap = [[0,1,-.45],[.14,.42,-.18],[.55,.19,-.36],[1,0]];
const offbeat = [[0,0],[.19,0,.42],[.52,1,-.28],[.8,.34],[1,0]];
const release = [[0,0,.22],[.18,1,-.21],[.58,.65,-.38],[1,0]];
const rebound = [[0,1,-.42],[.27,.04,.35],[.59,.48,-.24],[1,0]];
const step = [[0,0,.18],[.27,.58,-.5],[1,1]];
type Shape = keyof typeof presets | number[][];
function set(id:Target, amount:number, ms:number, shape:Shape, mode:Route['mode']='target'):Route {
  const pts = typeof shape === 'string' ? points(shape) : shape.map(([t,v,c=0])=>({t,v,c}));
  return {...route(id),amount,ms,mode,pts};
}

// Keep the same relative vorticity contrast when switching reaction models.
function swing(factor:number, ms:number, shape:Shape) {
  return (['gsSwing','bruSwing','barSwing','cglSwing'] as const).map(id=>set(id,factor,ms,shape,'multiply'));
}

export const presetGroups = {
  'Geometry · select a 3D surface in View': {
    'Slipstream': [
      set('geoSpeed',76,260,release,'add'), set('geoFov',16,220,snap,'add'),
      set('geoRoll',8,300,step,'accumulate'), set('geoDisplace',.08,330,offbeat,'add')
    ],
    'Ratchet · tunnels': [
      set('geoTravel',7,180,step,'accumulate'), set('geoRoll',-24,260,step,'accumulate'),
      set('geoDepth',.34,230,rebound), set('geoFov',-9,210,release,'add')
    ],
    'Orbit recoil · exterior': [
      set('geoDistance',-.2,270,snap,'add'), set('geoTilt',12,380,release,'add'),
      set('geoTravel',18,310,step,'accumulate'), set('geoDisplace',.16,250,rebound,'add')
    ]
  },
  'Pulse and bass': {
    'Soft pulse': [
      set('zoom',1.035,280,'Swell','multiply'), set('g1',1.35,230,release,'multiply'),
      set('flow',.32,225,'Exponential','add'), set('bulge',.055,260,release,'add'),
      set('multiScale',.32,320,'Swell'), set('hue',11,330,'Swell')
    ],
    'Punch & freeze': [
      set('reaction',0,115,'Sustain'), set('flow',3,150,snap), set('g0',2.4,160,snap),
      set('g4',.15,155,'Sustain','multiply'), set('bulge',.21,155,'Exponential','add'),
      set('zoom',1.09,140,snap,'multiply'), set('curvature',.58,255,offbeat)
    ],
    'Reverse bass': [
      set('bulge',-.28,155,snap,'add'), set('g0',.12,145,'Sustain','multiply'),
      set('g1',2.7,295,offbeat), set('eddyScale',1.72,295,offbeat),
      set('flow',3,300,offbeat), set('twist',-42,300,offbeat,'add'), set('hue',-25,295,offbeat)
    ],
    'Double impact': [
      set('g0',2.6,125,snap), set('g3',2.35,245,offbeat), set('eddyK3',4,240,offbeat),
      set('flow',3,265,'Double hit'), set('bulge',.18,265,'Double hit','add'),
      set('curvature',.6,130,snap), set('relief',2.1,245,offbeat)
    ],
    'Long sub': [
      set('g0',2.5,520,'Sustain'), set('g5',.15,405,'Sustain','multiply'),
      set('eddyScale',1.85,540,release), set('wave',1,530,'Sustain'), set('wspeed',.46,500,'Sustain'),
      set('bulge',.16,490,release,'add'), set('occlusion',.56,520,'Swell'), set('bloom',.14,550,'Swell','add')
    ],
    'Rolling bass': [
      set('g0',2.15,245,rebound), set('g1',2.55,265,offbeat), set('g2',1.8,315,offbeat),
      set('flow',2.85,275,rebound), set('eddyK1',5,260,offbeat),
      set('twist',-24,270,rebound,'add'), set('zoom',1.075,275,offbeat,'multiply')
    ]
  },
  'Color and motion': {
    'Color drift': [
      set('hue',54,360,'Swell'), set('g4',1.6,220,release),
      set('multiScale',.64,355,'Swell'), set('curvature',.32,300,offbeat),
      set('rotate',6,365,'Swell','add'), set('bloom',.11,320,release,'add')
    ],
    'Spiral': [
      set('twist',88,285,'Exponential','add'), set('eddyScale',.66,245,release),
      set('g2',2.25,235,release), set('bulge',-.16,235,'Swell','add'),
      set('hue',-34,265,'Exponential'), set('occlusion',.48,270,offbeat)
    ],
    'Quarter turn': [
      set('rotate',90,245,step,'accumulate'), set('zoom',.88,240,'Swell','multiply'),
      set('bulge',.1,175,snap,'add'), set('g3',2,215,release), set('curvature',.45,245,offbeat)
    ],
    'Spin burst': [
      set('spin',190,305,release,'add'), set('twist',-32,240,snap,'add'),
      set('g4',2.25,165,snap), set('g1',1.8,270,offbeat), set('hue',24,300,'Swell'),
      set('relief',1.7,240,offbeat)
    ],
    'Prism steps': [
      set('hue',60,150,step,'accumulate'), set('rotate',-15,265,step,'accumulate'),
      set('g5',2.4,130,snap), set('g2',1.9,245,offbeat), set('curvature',.55,200,release),
      set('zoom',1.065,230,rebound,'multiply')
    ]
  },
  'Stirred chemistry': {
    'Vortex split': [
      set('eddyK0',5,190,'Sustain'), set('eddyK1',7,240,release),
      set('g0',2.5,160,snap), set('g1',2.2,245,release), set('flow',3,240,release),
      set('reaction',780,255,offbeat), ...swing(1.95,270,release),
      set('relief',2,250,release), set('curvature',.5,300,offbeat)
    ],
    'Ink tide': [
      set('eddyScale',1.8,395,release), set('g0',2.1,350,release), set('g3',.2,320,'Sustain','multiply'),
      set('flow',.5,205,'Sustain'), set('reaction',940,335,'Swell'), ...swing(.12,255,'Sustain'),
      set('multiScale',.9,380,'Swell'), set('occlusion',.7,370,release), set('hue',-20,320,'Swell')
    ],
    'Gray-Scott lace': [
      set('gsSwing',.0052,240,release), set('gsQ',-.00065,165,snap,'add'),
      set('reaction',880,235,release), set('eddyScale',.72,225,offbeat),
      set('g3',2.3,215,'Swell'), set('curvature',.78,235,release), set('relief',2.15,245,'Swell')
    ]
  },
  'Shockwaves · enable waves': {
    'Aftershock': [
      set('wave',1,265,'Double hit'), set('wpush',390,290,rebound), set('wspeed',1.65,190,snap),
      set('alphaMax',3.4,310,release), set('beta',1350,230,'Swell'), set('wfill',19,255,offbeat),
      set('bulge',.12,270,rebound,'add'), set('relief',1.95,290,'Swell')
    ],
    'Hollow ring': [
      set('wave',1,195,'Sustain'), set('wspeed',.52,255,'Sustain'), set('wpush',490,310,release),
      set('wfill',-9,180,snap), set('beta',-440,215,release), set('alphaMax',.15,270,'Sustain'),
      set('bulge',-.21,245,release,'add'), set('occlusion',.67,285,'Swell')
    ]
  },
  'Aggregation and Chladni': {
    'Sand & clusters': [
      set('sand',5.4,210,'Punch'), set('cgam',22,170,snap), set('cchi',1.85,290,offbeat),
      set('aggregation',1.55,245,'Exponential','multiply'), set('meps',1.1,245,release),
      set('clusterScale',1.4,310,'Swell'), set('g1',2.1,220,release), set('hue',25,255,'Swell')
    ],
    'Aggregation · fission': [
      set('clusterScale',.62,265,release), set('clusterK2',8,220,'Sustain'),
      set('g2',2.8,235,release), set('g0',.12,235,'Sustain','multiply'),
      set('meps',1.28,255,release), set('aggregation',1.7,230,release,'multiply'),
      set('mlam2',.018,270,offbeat), set('zoom',1.09,280,'Swell','multiply'), set('relief',1.8,240,release)
    ],
    'Chladni · rattle': [
      set('sand',4.5,245,'Double hit'), set('cfs',1.28,255,'Swell'), set('cgam',26,175,snap),
      set('cstir',.7,150,'Punch'), set('cchi',2.25,280,offbeat), set('ctrail',.23,250,release),
      set('csb',.54,220,release), set('g3',2,230,offbeat)
    ]
  },
  'Stirred · optional layers': {
    'Tracer ribbons · tracers': [
      set('trTau',1.1,420,release), set('trA',.7,345,release), set('eddyScale',1.55,340,'Swell'),
      set('flow',3,315,release), set('g1',2.3,275,release), set('twist',38,320,'Swell','add'),
      set('spin',-110,295,'Exponential','add')
    ],
    'Stencil break · image': [
      set('imgH',.05,200,'Sustain'), set('imgK',.18,205,'Sustain'), set('imgR',7.5,350,offbeat),
      set('flow',3,200,snap), set('eddyScale',.65,195,release), set('g2',2.6,185,snap),
      set('zoom',1.08,260,rebound,'multiply'), set('curvature',.45,320,offbeat)
    ]
  }
};

export const kickPresets:Record<string,Route[]> = Object.assign({},...Object.values(presetGroups));
