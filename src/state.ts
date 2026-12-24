// Simulation state shared by the modes: parameters (P0 defaults, prm live values), sim (per-frame state), the fill
// limiter (guard), the CPU fluid solver and the lab trial hook (randomFor).
import './gpu.ts';   // load order: the previous module first (see src/main.ts)
import { SpectralFluid } from './fluid.ts';
import { RD, RD_IDS } from './rd.ts';
import { drive } from './music.ts';
import { VORTEX_MAX, CLUSTER_MAX } from './bands.ts';
import { NFL, SHELLS } from './config.ts';
import { audio } from './audio.ts';
import { cmapData } from './shaders.ts';
import { mfg, state, trail } from './gpu.ts';

// ---------------------------------------------------------------------------
// Simulation state + controls
// ---------------------------------------------------------------------------
// Studio (src/studio.ts) hooks: step(dt) applies the automation lanes before each simulation step; kicks()
// returns the kick track's kicks due since the last call (array) or null to use the live detector.
// mod: slider modulation (src/modulation.ts): apply() once per step, restore() at the end of the frame.
export const hooks: any = { step: null, kicks: null, idle: null };   // idle(dt): true when this frame can be skipped
export let trial = null;
export function setTrial(t) { trial = t; }   // src/lab.ts
// HD render (src/render.ts): while on, the frame loop and window resizes leave the simulation and canvas
// alone, and rng(name) replaces Math.random (seeded streams, as the lab's)
export const renderState: { on: boolean, rng: ((name: string) => number) | null } = { on: false, rng: null };
export const randomFor = name => trial ? trial.random(name) : renderState.rng ? renderState.rng(name) : Math.random();
export let fluid: any = new SpectralFluid({ n: NFL, shells: SHELLS, rng: () => randomFor('fluid') });
export function setFluid(f) { fluid = f; }   // src/gpu.ts: the GPU fluid while the WebGPU backend runs the stirred mode
export const velData = new Float32Array(NFL * NFL * 4);
export const spatialMaps = [
  { id: 'eddy', mode: 'gs', label: 'Vortex', max: VORTEX_MAX },
  { id: 'cluster', mode: 'mfg', label: 'Cluster', max: CLUSTER_MAX },
];
export const spatialIds = spatialMaps.flatMap(({id}) => [id + 'Scale', ...SHELLS.map((_, i) => id + 'K' + i)]);
export const P0 = { stir: 3.0, flow: 2.0, rLo: 60, rHi: 600, pulse: true, flowPulse: true, stirHi: 3.0, flowHi: 3.0, waves: false, showWaves: false, beta: 600, wfill: 12, wrip: false, wpush: 120, mode: 'gs', mtau: 7, meps: 0.5, mon: 0.5, mcomp: true, mtopk: 2, mcap: false, mlam2: 0.005, mpulse: true, mwaves: false, mwshow: false, mwpush: 120, mwspeed: 0.8, mzoom: 0.5, mview: 0, cmap: 0, material: 0, motion: 0, lighting: 0, relief: 1, multiScale: 0, curvature: 0, occlusion: 0, bloom: 0, btop: false, btopk: 2, gain: [1, 1, 1, 1, 1, 1], alphaMax: 1.5, wspeed: 0.8, kap: 0.0025, zoom: 0.5, view: 0, audioFK: true, splats: true, guard: false, persist: true, turing: false, kin: 'gs', swirl: 1, drive: 0,
  trk: false, trN: 256, trTau: 0.4, trA: 0.35, trCol: 0, trPush: true, img: false, imgK: 1, imgR: 2, imgH: 0.8, imgInv: false,
  cN: 1, cfs: 1, cgam: 12, ckap: 1, cchi: 1, cknock: 4, cstir: 0, cjump: true, cvib: false, cgr: 512, csb: 0.35, ctrail: 0.08, czoom: 1 };
// per-kinetics manual (p, q) and ω swing; Gray–Scott: (F, k) = (0.0367, 0.0649), κ = 0.0025
export const freshMan = () => Object.fromEntries(RD_IDS.map((id) => [id, RD[id].man.slice()]));
export const freshKap = () => Object.fromEntries(RD_IDS.map((id) => [id, RD[id].swing[3]]));
export const IDLE_AMPS = [0.3, 0.25, 0.15, 0.08, 0.05, 0.05];   // shell forcing with no audio, so the page isn't still
export const WAVE = { amp: 12000, radius: 3, m2: 16, e0: 40, lam: 0.15 };   // source amplitude, radius (cells), mass², fixed energy scale (a full-strength crest ≈ e0)
// pattern guard: watches the spatial contrast of b and steps in when the field goes uniform
export const guard = { stir: 1, dI: 0, target: 0.2, state: 'ok', acc: 0 };
for (const {id} of spatialMaps) {
  P0[id + 'Scale'] = 1;
  SHELLS.forEach((k, i) => { P0[id + 'K' + i] = k; });
}
export const prm = { ...P0, gain: P0.gain.slice(), man: freshMan(), kapM: freshKap() };
// sim.F, sim.k: the live (p, q) of the current kinetics (Gray–Scott: F, k)
export const sim: any = { cm: cmapData(0), bGate: [1, 1, 1, 1, 1, 1], F: prm.man.gs[0], k: prm.man.gs[1], base: prm.man.gs.slice(), trail: [], kickEnv: 0, quiet: 0, splats: [], bMean: 0, bStd: 0.1, cover: 0.2, frame: 0, lastScramble: -1, tokens: 4, rdAcc: 0, t: 0, pulse: 0, srcPhase: 0, src: [0.5, 0.5], alpha: 0, gam: 3, sg: 0.2, mD: [0, 0, 0, 0, 0, 0], padKick: 0, kclock: 0, kLast: -9, kIoi: [], ioi: 0, ptau: 0.27, swirl: [0, 0], jogV: [0, 0], jogPk: [150, 150] };

