// Constants shared by the app modules (grid sizes, audio bands, forcing shells) and small helpers ($, clamp, lerp, ema).
import { RD } from './rd.ts';
import { audio } from './audio.ts';
import { fluid } from './state.ts';

// ===========================================================================
// Music → (reaction–diffusion ⊕ forced 2D Navier–Stokes)
//   two chemicals on a 512² periodic grid (GPU; kinetics from src/rd.ts: Gray–Scott, Brusselator,
//   Barkley, CGLE), advected by the velocity of a 64² pseudo-spectral vorticity solver (CPU) that is
//   forced by audio bands.
// ===========================================================================

export const $ = (id: string): any => document.getElementById(id);   // loose for now: any element type
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const ema = (y, x, dt, tau) => y + (x - y) * (1 - Math.exp(-dt / tau));

export const NGS = 512;          // chemistry grid
export { NFL, BAND_NAMES, BAND_EDGES, SHELLS } from './bands.ts';
export const NW = 256;           // shockwave grid

// Kinetics (src/rd.ts, RD): each model maps (brightness, loudness) to its two parameters (p, q).
// Gray–Scott: p = F, q = k on the saddle-node curve k_sn(F) = √F/2 − F (MAP = RD.gs.MAP).
export const MAP = RD.gs.MAP;

