import { targets, isGate } from './kicktargets.ts';
import type { Target } from './kicktargets.ts';
export { targets, isGate, type Target };

const shape = (u, c) => { const k = c * 6; return Math.abs(k) < 1e-3 ? u : (Math.exp(k * u) - 1) / (Math.exp(k) - 1); };
export function valueAt(pts, t) {
  const n = pts.length; if (!n) return null;
  if (t <= pts[0].t) return pts[0].v;
  if (t >= pts[n - 1].t) return pts[n - 1].v;
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (pts[m].t <= t) lo = m; else hi = m; }
  const a = pts[lo], b = pts[hi];
  return a.v + (b.v - a.v) * shape((t - a.t) / Math.max(1e-9, b.t - a.t), a.c || 0);
}

// The optional third entry in a kick tuple is a stable bank slot (0 if absent).
export const LAT = 0.028;
export const canAccumulate = (id: Target) => ['rotate','spin','hue','twist','geoRoll','geoTravel'].includes(id);
export const isSpeed = (id: Target) => id==='spin' || id==='geoSpeed';
type Point = { t: number, v: number, c: number };
export type Route = { id: Target, on: boolean, mode: 'target' | 'add' | 'multiply' | 'accumulate', amount: number, ms: number, pts: Point[] };
export type KickType = { name: string, color: string, routes: Route[] };
export type Region = {name:string, color:string, start:number, end:number, overrides:Record<string,Route[]>};
export type Bank = { enabled: true,   // older versions had a switch for the custom envelopes
  own: true,       // a section takes Default's settings only with restGate; without it, a file is from when all did
  only: boolean, types: Record<string, KickType>, regions:Region[] };
export const slots = ['default','B','C','D','E','F','G','H','I'];
const colors = ['#ffd678','#7fe0ff','#ff8f6b','#b59cff','#8fe39a','#ff7fb8','#57cfc2','#cdd86b','#8fafff'];
export const newType = (i: number, routes: Route[] = []): KickType =>
  ({name: i ? 'Kick '+slots[i] : 'Default', color:colors[i], routes:structuredClone(routes)});
export const slotOf = (bank: Bank, k?: {2?: number}) => {
  const i = k?.[2];
  return Number.isInteger(i) && bank.types[slots[i]] ? i : 0;
};
const minimum = (id: Target) => targets[id].min;
export const presets = {
  Exponential: [[0,1,-.75],[1,0]],
  Punch: [[0,1,-.55],[.25,.17,-.5],[1,0]],
  Sustain: [[0,1],[.55,1,-.4],[1,0]],
  Swell: [[0,0,.32],[.42,1,-.3],[1,0]],
  'Double hit': [[0,1,-.45],[.35,.08,.35],[.46,.78,-.5],[1,0]],
  Linear: [[0,1],[1,0]],
};
export const points = (name: string): Point[] => presets[name].map(([t,v,c=0]) => ({ t,v,c }));
export const route = (id: Target): Route => ({ id, on: true, mode: isSpeed(id) ? 'add' : 'target', amount: targets[id].peak, ms: 300, pts: points('Exponential') });
const limit = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export function bounds(id: Target, mode: Route['mode']) {
  const max = targets[id].max;
  return mode === 'multiply' ? [0, 10] : [mode === 'add' ? -max : minimum(id), max];
}
export function loadBank(raw?: any, duration = Infinity): Bank {
  const types: Bank['types'] = {};
  slots.forEach((key,i) => {
    const src = raw?.types?.[key];
    if (i && !src) return;
    const type = types[key] = newType(i);
    if (typeof src?.name === 'string' && src.name.trim()) type.name = src.name.trim().slice(0,32);
    if (/^#[0-9a-f]{6}$/i.test(src?.color)) type.color = src.color;
    type.routes = loadRoutes(src?.routes);
  });
  const regions: Region[] = [];
  const list = Array.isArray(raw?.regions) ? raw.regions.filter(s => Number.isFinite(s?.start) && Number.isFinite(s.end)) : [];
  for (const s of list.sort((a,b) => a.start-b.start)) {
    const start = Math.max(0,s.start,regions.at(-1)?.end ?? 0), end = Math.min(duration,s.end);
    if (end <= start) continue;
    const region = newRegion(start,end,regions.length);
    if (typeof s.name === 'string' && s.name.trim()) region.name = s.name.trim().slice(0,32);
    if (typeof s.color === 'string' && /^#[0-9a-f]{6}$/i.test(s.color)) region.color = s.color;
    for (const key of Object.keys(types)) {
      const routes = loadRoutes(s.overrides?.[key]);
      // keeps how an older song plays: sections filled in from Default, and had one intensity for all types
      if (raw.own !== true && types[key].routes.length) routes.push(route('restGate'));
      if (Number.isFinite(s.intensity) && s.intensity !== 1 && !routes.some(r => r.id === 'gain')) routes.push({...route('gain'),amount:limit(s.intensity,0,2)});
      if (routes.length) region.overrides[key] = routes;
    }
    regions.push(region);
  }
  return {enabled: true, own: true, only:raw?.only === true, types, regions};
}
export function newRegion(start:number, end:number, index:number): Region {
  return {name:'Section '+(index+1), color:colors[(index+1)%colors.length], start,end,overrides:{}};
}
export function loadRoutes(list: any) {
  const routes: Route[] = [];
  for (const r of Array.isArray(list) ? list : []) {
    if (typeof r?.id !== 'string' || !Object.hasOwn(targets, r.id) || routes.some(x => x.id === r.id)) continue;
    const out = route(r.id);
    out.on = r.on !== false;
    if (r.mode === 'accumulate' && canAccumulate(r.id)) out.mode = 'accumulate';
    else if (!isSpeed(r.id) && (r.mode === 'add' || (r.id !== 'wave' && r.id !== 'hue' && r.mode === 'multiply'))) out.mode = r.mode;
    const [lo, hi] = bounds(out.id, out.mode);
    if (Number.isFinite(r.amount)) out.amount = limit(r.amount, lo, hi);
    if (Number.isFinite(r.ms)) out.ms = limit(r.ms, 10, 5000);
    if (Array.isArray(r.pts) && r.pts.length >= 2 && r.pts.every((p,i) =>
      Number.isFinite(p?.t) && Number.isFinite(p.v) && (!i || p.t >= r.pts[i-1].t)) &&
      r.pts[0].t === 0 && r.pts.at(-1).t === 1) {
      out.pts = r.pts.map(p => ({ t:p.t, v:limit(p.v,0,1), c:Number.isFinite(p.c) ? limit(p.c,-1,1) : 0 }));
      if (out.mode !== 'accumulate') out.pts.at(-1).v = 0;
    }
    routes.push(out);
  }
  return routes;
}

export const regionAt = (bank:Bank, t:number) => bank.regions.find(s => s.start <= t && t < s.end);
export function overlay(base:Route[], extra?:Route[]) {
  if (!extra?.length) return base;
  return [...extra, ...base.filter(r => !extra.some(x => x.id === r.id))];
}
// Resolve the most recent trigger directly from the timeline, including after seeks. lat: how long after its
// onset a kick fires (LAT live, as the detector would; 0 in a render, which has no detector to match).
export function kickAtTime(bank: Bank, ks: [number,number,number?,Route[]?][], time: number, lat = LAT) {
  let lo = 0, hi = ks.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ks[mid][0] + lat <= time) lo = mid + 1;
    else hi = mid;
  }
  const kick = ks[lo-1];
  return {...resolveKick(bank,kick), age:kick ? (time - (kick[0]+lat))*1000 : Infinity};
}
// What a section sets for a kick type, filled in from Default if it asks for that.
export function regionRoutes(bank:Bank, region:Region, key:string) {
  const own = region.overrides[key] || [];
  return own.some(r => r.id === 'restGate' && r.on) ? overlay(bank.types[key].routes, own) : own;
}
export const gainOf = (routes:Route[]) => routes.find(r => r.id === 'gain')?.amount ?? 1;
export function resolveKick(bank:Bank, kick:[number,number,number?,Route[]?]) {
  const slot = slotOf(bank, kick), key = slots[slot];
  const region = kick && regionAt(bank,kick[0]);
  const routes = overlay(region ? regionRoutes(bank,region,key) : bank.types[key].routes, kick?.[3]);
  return {slot, kick, region, intensity:gainOf(routes), routes};
}
export function modulate(routes: Route[], age: number, id: Target, base: number, fallback: number, intensity=1) {
  const r = routes.find(x => x.on && x.id === id);
  if (!r) return intensity === 1 || fallback === base ? fallback : limit(base + intensity*(fallback-base), minimum(id), Math.max(targets[id].max, fallback));
  if (r.mode === 'accumulate') return base; // handled by the overlapping motion timeline
  if (age >= r.ms || age < 0) return base;
  const e = valueAt(r.pts, age / r.ms);
  const delta = r.mode === 'add' ? r.amount : r.mode === 'multiply' ? base * (r.amount - 1) : r.amount - base;
  return limit(base + delta * e * intensity, minimum(id), targets[id].max);
}
