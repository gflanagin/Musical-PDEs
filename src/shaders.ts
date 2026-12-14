// GLSL sources of every WebGL pass, the colormaps and the surface looks. Pure data: nothing here touches the GPU.
import './audio.ts';   // load order: the previous module first (see src/main.ts)
import { CLA, ClaPlate } from './chladni.ts';
import { $, clamp } from './config.ts';
import { fluid } from './state.ts';
import { P, chem, plate, state, trail, wave } from './gpu.ts';
import { step } from './sim.ts';
import { last } from './boot.ts';

export const VS = `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.0-1.0,0.0,1.0); }`;
export const HEAD = `#version 300 es
precision highp float; precision highp sampler2D; precision highp int;
uniform sampler2D uState; out vec4 o;
ivec2 NS(){ return textureSize(uState,0); }
vec4 F(ivec2 q){ ivec2 n=NS(); return texelFetch(uState,(q%n+n)%n,0); }
`;
// one reaction–diffusion step of the current kinetics M (src/rd.ts supplies DL, R, HS, …)
export const fsRD = (M) => HEAD + M.hs + M.glsl + `
uniform float uP, uQ, uKap, uWs, uVoff, uSg, uBeta, uE0, uImgK, uQoff, uInv; uniform vec2 uSS, uLo, uHi; uniform sampler2D uVel, uWave, uImg;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 c = F(p).xy;
  vec2 lap = F(p+ivec2(1,0)).xy + F(p-ivec2(1,0)).xy + F(p+ivec2(0,1)).xy + F(p-ivec2(0,1)).xy - 4.0*c;
  // q varies with the local vorticity (Gray–Scott: the kill rate): eddies of one sign push it up, the
  // other down, so different regions sit in different regimes and the pattern takes on the flow's structure
  float w = texture(uVel, gl_FragCoord.xy/vec2(NS()) + uVoff).z;
  float ql = uQ + uKap*tanh(w*uWs);
  // image as a regime map: outside the image (mask m → 0) q moves toward the model's no-pattern value qOff,
  // inside it keeps the music's value, so the pattern lives only in the image and grows back there after kicks
  if (uImgK > 0.0) { float m = texture(uImg, gl_FragCoord.xy/vec2(NS())).r; if (uInv > 0.5) m = 1.0 - m; ql = mix(ql, uQoff, uImgK*(1.0 - m)); }
  // local reaction clock: global beat-pulse level plus a boost (or a slow-down) wherever a shockwave carries energy
  float sl = uSg;
  if (uBeta > 0.0) {
    float e = texelFetch(uWave, p*textureSize(uWave,0)/NS(), 0).z;
    float boost = uBeta*min(1.0, sqrt(max(e, 0.0)/uE0));        // ∝ local wave amplitude, capped
    if (!isnan(boost) && !isinf(boost)) sl = clamp(uSg + boost, 0.0, 1.0);   // uBeta ≥ 0: uSg + uBeta = 1, never clipped; uBeta < 0 slows
  }
  vec2 n = c + sl*(DL(lap, uP, ql) + R(c, uP, ql));
  if (any(isnan(n)) || any(isinf(n))) n = uSS;
  o = vec4(clamp(n, uLo, uHi), 0.0, 1.0);
}`;
// wave push: the shockwave as a velocity potential, u_w = P·c0·∇φ/√(e0/2) (≈ P cells/s at a full-strength
// crest, in chemistry cells), added to the backtrace; uPush = (P·Δt·c0/√(e0/2), 3·P·Δt): gain on ∇φ (φ per
// wave cell) and the cap on the displacement (3 full-strength crests), 0 = off. φ is
// interpolated bilinearly from the 256² wave lattice so the displacement has no 2×2 steps.
export const FS_ADV = HEAD + `
uniform sampler2D uVel, uWave, uImg; uniform float uDisp, uVoff, uHold, uInv; uniform vec2 uPush;
// with an image, the chemicals inside it move with the flow slowed by (1 − hold·m): the image is a sticky region
// the flow drags at, not one it sweeps through (the flow itself is unchanged; the kicks' push is not slowed)
vec2 vel(vec2 pc){ vec2 u = texture(uVel, pc/vec2(NS()) + uVoff).xy;
  if (uHold > 0.0) { float m = texture(uImg, pc/vec2(NS())).r; if (uInv > 0.5) m = 1.0 - m; u *= 1.0 - uHold*m; }
  return u; }
float phW(ivec2 q){ ivec2 n=textureSize(uWave,0); return texelFetch(uWave, (q%n+n)%n, 0).x; }
float phB(vec2 x){ vec2 y = x - 0.5, f = fract(y); ivec2 i = ivec2(floor(y));
  return mix(mix(phW(i), phW(i+ivec2(1,0)), f.x), mix(phW(i+ivec2(0,1)), phW(i+ivec2(1,1)), f.x), f.y); }
vec2 push(vec2 pc){
  if (uPush.x == 0.0) return vec2(0.0);
  vec2 x = pc*vec2(textureSize(uWave,0))/vec2(NS());
  vec2 g = 0.5*vec2(phB(x+vec2(1,0)) - phB(x-vec2(1,0)), phB(x+vec2(0,1)) - phB(x-vec2(0,1)));
  vec2 d = uPush.x*g; float L = length(d), Lm = uPush.y;
  if (isnan(L) || isinf(L)) return vec2(0.0);
  return L > Lm ? d*(Lm/L) : d;
}
vec4 cr(vec2 pc){  // Catmull–Rom, clamped to the local 2×2 range (no new extrema)
  vec2 q = pc - 0.5, fl = floor(q), f = q - fl; ivec2 i0 = ivec2(fl);
  vec4 wx = vec4(f.x*(-0.5+f.x*(1.0-0.5*f.x)), 1.0+f.x*f.x*(-2.5+1.5*f.x), f.x*(0.5+f.x*(2.0-1.5*f.x)), f.x*f.x*(-0.5+0.5*f.x));
  vec4 wy = vec4(f.y*(-0.5+f.y*(1.0-0.5*f.y)), 1.0+f.y*f.y*(-2.5+1.5*f.y), f.y*(0.5+f.y*(2.0-1.5*f.y)), f.y*f.y*(-0.5+0.5*f.y));
  vec4 r = vec4(0.0);
  for(int j=0;j<4;j++){ vec4 row=vec4(0.0); for(int i=0;i<4;i++) row += wx[i]*F(i0+ivec2(i-1,j-1)); r += wy[j]*row; }
  vec4 s0=F(i0), s1=F(i0+ivec2(1,0)), s2=F(i0+ivec2(0,1)), s3=F(i0+ivec2(1,1));
  return clamp(r, min(min(s0,s1),min(s2,s3)), max(max(s0,s1),max(s2,s3)));
}
void main(){
  vec2 p = gl_FragCoord.xy;
  vec2 pm = p - 0.5*uDisp*vel(p);       // midpoint (RK2) backtrace
  o = cr(p - uDisp*vel(pm) - push(p));
}`;
// the image as a source: seed sites on a jittered lattice about one pattern wavelength apart (≈ 12 cells). Each
// frame a site inside the image fires with probability uP (= 1 − e^{−rate·dt}) if the pattern there is gone
// (the model's COV at the site is 0), dropping the model's onset seed SPL in a disc of radius 5. The flow and the
// kicks carry pattern out of the image, where it dies (regime map), and the image keeps re-igniting it: Gray–Scott's
// blank state is stable, so without a source an emptied letter stays empty. uAll = 1 fires every site inside the
// image whatever is there ("Seed from image"): a field of spots in the image's shape, not a solid block (a solid
// block decays in Gray–Scott's sparse-spot regime).
export const fsImgSeed = (M) => HEAD + M.hs + M.glsl + `
uniform sampler2D uImg; uniform float uInv, uP, uAll; uniform uint uFrame;
uint hsh(uvec3 v){ v = v*1664525u + 1013904223u; v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y; v ^= v >> 16u;
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y; return v.x; }
float h01(uvec3 v){ return float(hsh(v) >> 8u)/16777216.0; }
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = F(p); vec2 n = vec2(NS());
  int K = int(n.x/12.0 + 0.5); float S = n.x/float(K);           // K sites per side, so the lattice tiles the torus
  ivec2 c0 = ivec2(floor(gl_FragCoord.xy/S));
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    ivec2 c = ((c0 + ivec2(i, j)) % K + K) % K; uvec3 hc = uvec3(uvec2(c), 0u);
    vec2 ctr = (vec2(c) + 0.5 + 0.6*(vec2(h01(hc + uvec3(0,0,1u)), h01(hc + uvec3(0,0,2u))) - 0.5))*S;
    float m = texture(uImg, ctr/n).r; if (uInv > 0.5) m = 1.0 - m;
    m = smoothstep(0.4, 0.8, m);
    if (m <= 0.0 || h01(uvec3(uvec2(c), uFrame + 7u)) >= uP*m) continue;
    if (uAll < 0.5 && COV(F(ivec2(ctr)).xy) > 0.5) continue;
    vec2 d = (fract((gl_FragCoord.xy - ctr)/n + 0.5) - 0.5)*n;
    float w = 1.0 - smoothstep(2.75, 5.0, length(d));
    if (w > 0.0) s.xy = SPL(s.xy, w, d);
  }
  o = s;
}`;
// onset seeds: SPL (per model) inside each disc; a negative strength relaxes toward the steady state
export const fsSplat = (M) => HEAD + M.hs + M.glsl + `
uniform vec4 uS[8]; uniform int uCount; uniform vec2 uSS;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = F(p); vec2 n = vec2(NS());
  for(int i=0;i<8;i++){ if(i>=uCount) break;
    vec2 d = (fract(gl_FragCoord.xy/n - uS[i].xy + 0.5) - 0.5)*n;
    float m = (1.0 - smoothstep(0.55*uS[i].z, uS[i].z, length(d))) * abs(uS[i].w);
    if (uS[i].w > 0.0) s.xy = SPL(s.xy, m, d); else s.xy = mix(s.xy, uSS, m);
  }
  o = s;
}`;
// shockwave: damped (Klein–Gordon) wave equation with speed set by the chemicals,
//   φ_tt = ∇·(c²∇φ) − γ φ_t − m² φ + source,   c = c0·clamp(1 − α (b + λ tanh(ω/ω_s)), 0.15, 1.6)
// the medium is the pattern (b, or the model's WM, slows the wave) plus the eddies (one sign of vorticity slows it, the
// other speeds it up), so a ring crumples on blobs and wobbles at the eddy scale; α sets how much
// state = (φ, φ_t, local energy, ·); symplectic Euler; c in cells/s
export const fsWave = (M) => HEAD + M.hs + M.glsl + `
uniform sampler2D uChem, uVel; uniform float uDt, uC0, uGam, uM2, uAlpha, uLam, uWs, uVoff; uniform vec4 uSrc;
float cc(ivec2 q){ ivec2 n=NS(); q=(q%n+n)%n;
  float b=WM(texelFetch(uChem, q*textureSize(uChem,0)/n, 0).xy);   // Gray–Scott: b
  float w=texture(uVel, (vec2(q)+0.5)/vec2(n) + uVoff).z;
  return uC0*clamp(1.0-uAlpha*(b + uLam*tanh(w*uWs)), 0.15, 1.6); }
void main(){
  ivec2 p=ivec2(gl_FragCoord.xy); vec4 s=F(p);
  float fE=F(p+ivec2(1,0)).x, fW=F(p-ivec2(1,0)).x, fN=F(p+ivec2(0,1)).x, fS=F(p-ivec2(0,1)).x;
  float c=cc(p), c2=c*c;
  float cE=cc(p+ivec2(1,0)), cW=cc(p-ivec2(1,0)), cN=cc(p+ivec2(0,1)), cS=cc(p-ivec2(0,1));
  float lap = 0.5*((cE*cE+c2)*(fE-s.x) + (cW*cW+c2)*(fW-s.x) + (cN*cN+c2)*(fN-s.x) + (cS*cS+c2)*(fS-s.x));
  vec2 n=vec2(NS()); vec2 d=(fract(gl_FragCoord.xy/n - uSrc.xy + 0.5)-0.5)*n;
  float src = uSrc.z*exp(-dot(d,d)/(uSrc.w*uSrc.w));
  float psi = s.y + uDt*(lap - uGam*s.y - uM2*s.x + src);
  float phi = s.x + uDt*psi;
  float gx=0.5*(fE-fW), gy=0.5*(fN-fS);
  float en = psi*psi + c2*(gx*gx+gy*gy);
  if (isnan(en) || isinf(en) || abs(phi) > 1e4 || abs(psi) > 1e7) { phi = 0.0; psi = 0.0; en = 0.0; }   // never let a blow-up spread
  o = vec4(phi, psi, en, 1.0);
}`;
// block max of the shockwave energy (4×4 → 64²), for normalizing the wave → reaction coupling
export const FS_WRED = HEAD + `
void main(){ ivec2 p = ivec2(gl_FragCoord.xy)*4; float m = 0.0;
  for(int j=0;j<4;j++) for(int i=0;i<4;i++) m = max(m, texelFetch(uState, p+ivec2(i,j), 0).z);
  o = vec4(m, 0.0, 0.0, 1.0); }`;
// wave → fill: wherever a shockwave passes, relax the chemicals toward a target state,
//   c ← c + (1 − e^{−|μ| A Δt}) (c* − c),   A = min(1, √(e/e0)),
// c* = the steady state (μ < 0: the ring erases pattern) or the model's onset seed SPL(c, 1, ∇φ) (μ > 0:
// the ring fills). Exact for the linear relaxation, so it can't overshoot or go negative; once per frame.
export const fsWFill = (M) => HEAD + M.hs + M.glsl + `
uniform sampler2D uWave; uniform float uMu, uDt, uE0, uRip; uniform vec2 uSS, uLo, uHi;
float ph(ivec2 q){ ivec2 n=textureSize(uWave,0); return texelFetch(uWave, (q%n+n)%n, 0).x; }
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = F(p);
  ivec2 q = p*textureSize(uWave,0)/NS();
  // envelope mode: A = min(1, √(e/e0)), sign of μ picks erase/fill; ripple mode (uRip = 1/φ_ref > 0):
  // A = clamp(φ/φ_ref, −1, 1), so crests fill and troughs erase (μ < 0 flips that) and the ring's oscillation
  // is printed into the pattern as concentric bands
  float a = uRip > 0.0 ? clamp(texelFetch(uWave, q, 0).x*uRip, -1.0, 1.0) : min(1.0, sqrt(max(texelFetch(uWave, q, 0).z, 0.0)/uE0));
  float sg = uMu*(uRip > 0.0 ? sign(a) : 1.0);
  float m = 1.0 - exp(-abs(uMu*a)*uDt);
  if (!(m > 0.0) || m > 1.0) { o = s; return; }        // no wave here (also catches NaN)
  vec2 g = vec2(ph(q+ivec2(1,0)) - ph(q-ivec2(1,0)), ph(q+ivec2(0,1)) - ph(q-ivec2(0,1)));
  vec2 tgt = sg < 0.0 ? uSS : SPL(s.xy, 1.0, g);
  vec2 n = s.xy + m*(tgt - s.xy);
  if (any(isnan(n)) || any(isinf(n))) n = s.xy;
  o = vec4(clamp(n, uLo, uHi), s.zw);
}`;
// 8×8 block means of (H, H², u, COV); Gray–Scott: H = b, COV = [b > 0.1]
export const fsRed = (M) => HEAD + M.hs + M.glsl + `
void main(){ ivec2 p = ivec2(gl_FragCoord.xy)*8; vec4 s = vec4(0.0);
  for(int j=0;j<8;j++) for(int i=0;i<8;i++){ vec2 c = texelFetch(uState, p+ivec2(i,j), 0).xy; float h = H(c); s += vec4(h, h*h, c.x, COV(c)); }
  o = s/64.0; }`;
// colormaps: "Shifting hues" (index 0) is the cosine palette whose hue follows brightness/loudness;
// the others are fixed, piecewise-linear through ≤ 16 sRGB stops (10 evenly spaced matplotlib samples)
export const COLORMAPS = [
  ['Shifting hues', null],
  ['Viridis', ['440154', '482878', '3e4989', '31688e', '26828e', '1f9e89', '35b779', '6ece58', 'b5de2b', 'fde725']],
  ['Magma', ['000004', '180f3d', '440f76', '721f81', '9e2f7f', 'cd4071', 'f1605d', 'fd9668', 'feca8d', 'fcfdbf']],
  ['Inferno', ['000004', '1b0c41', '4a0c6b', '781c6d', 'a52c60', 'cf4446', 'ed6925', 'fb9b06', 'f7d13d', 'fcffa4']],
  ['Plasma', ['0d0887', '46039f', '7201a8', '9c179e', 'bd3786', 'd8576b', 'ed7953', 'fb9f3a', 'fdca26', 'f0f921']],
  ['Turbo', ['30123b', '4662d7', '36aaf9', '1ae4b6', '72fe5e', 'c8ef34', 'faba39', 'f66b19', 'ca2a04', '7a0403']],
  ['Ice', ['0b1d3a', '1f4e8c', '4a8fd0', '9fd3f2', 'f0fbff']],
  ['Grayscale', ['262626', 'ffffff']],
  ['Abyss', ['010513', '08224b', '005a70', '25dada', 'eaffff']],
  ['Acid', ['050805', '10431c', '62b415', 'c9ff08', 'ffff90']],
  ['Blood Moon', ['090208', '50081e', 'c51b26', 'f48b49', 'fff3cf']],
  ['Cyberpunk', ['070525', '4426ae', 'ff2399', '24d5fc', 'd4ffff']],
  ['Amethyst', ['0b0618', '38116a', '844bca', 'd2aaff', 'f5f5ff']],
  ['Solar Flare', ['080005', '99081b', 'ff5510', 'ffcd22', 'ffffee']],
  ['Toxic', ['140626', '73098d', 'ff24be', '9bea26', 'eeff98']],
  ['Glacier', ['030813', '284668', '629ac8', '96f3ff', 'ffffff']],
  ['Aurum', ['090603', '553417', 'c47c20', 'ffd34c', 'fff5dd']],
  ['Infrared', ['0d123b', '6525ae', 'e42537', 'ffce25', 'ffffff']],
  ['Alien', ['020809', '047873', '22efb7', 'b4f540', 'ffffbe']],
  ['Industrial', ['08090c', '38414a', '939fa6', 'e4e8e6', 'ff5400']],
  ['Psychedelic', ['ff1068', '6725ff', '00e5ff', '70ff19', 'ffd71b', 'ff1068']],
  ['Deep Sea', ['020414', '222063', '006980', '19efbc', 'a4ff91']],
];
// Surface recipes use palette names so adding a palette cannot shift a look.
export const surfaceLooks: any[] = [
  // name, palette, material, motion, light, relief, broad slopes, curvature, occlusion, bloom
  ['Original', 'Shifting hues', 0, 0, 0, 1, 0, 0, 0, 0],
  ['Violet Glass', 'Amethyst', 8, 1, 0, 1.4, .40, .10, .35, .10],
  ['Mercury', 'Grayscale', 1, 1, 1, 1.8, .75, .15, .40, .10],
  ['Industrial', 'Industrial', 2, 1, 2, 2.7, .35, .75, .80, .15],
  ['Acid Bath', 'Acid', 3, 3, 2, 2.1, .70, .30, .25, .25],
  ['Magma Chamber', 'Solar Flare', 6, 1, 2, 1.6, .35, .35, .20, .65],
  ['Deep Ocean', 'Abyss', 4, 1, 1, 1.3, .30, .20, .45, .55],
  ['Neural Network', 'Alien', 7, 2, 0, 1, 0, 0, 0, .50],
  ['Cyber Cathedral', 'Amethyst', 1, 1, 2, 2.8, .90, .50, .85, .25],
  ['Liquid Gold', 'Aurum', 1, 1, 1, 1.5, .60, .40, .65, .25],
  ['Red Dunes', 'Blood Moon', 5, 1, 1, 1.2, 1, .55, .75, .05],
];

export const cmapData = (i) => { const s: any = COLORMAPS[i] && COLORMAPS[i][1], a = new Float32Array(48);
  if (s) s.forEach((h, j) => { for (let c = 0; c < 3; c++) a[3 * j + c] = parseInt(h.slice(2 * c, 2 * c + 2), 16) / 255; });
  return { a, n: s ? s.length : 0 }; };
// needs pal() defined first; t = 0 → faint edge of a blob, 1 → its core
export const CMAP_GLSL = `
uniform vec3 uCm[16]; uniform int uCmN;
vec3 cmap(float t){
  if (uCmN < 2) return pal(0.15 + 0.7*t);
  float x = (0.1 + 0.9*clamp(t, 0.0, 1.0))*float(uCmN - 1); int i = min(int(x), uCmN - 2);
  return mix(uCm[i], uCm[i+1], x - float(i)); }`;
// Each renderer supplies heightAt in its native grid coordinates.
export const SURFACE_GLSL = `
uniform int uMaterial;
uniform float uRelief, uAngle;
uniform vec3 uDetail;
uniform vec2 uTint; // cosine and sine of rotation around the neutral RGB axis
vec3 tint(vec3 rgb){
  vec3 axis = vec3(0.577350269);
  return clamp(rgb*uTint.x + cross(axis,rgb)*uTint.y + axis*dot(axis,rgb)*(1.0-uTint.x),0.0,1.0);
}
vec3 shadeSurface(vec2 pc, float b, float c, float gain){
  float xp = heightAt(pc+vec2(1,0)), xm = heightAt(pc-vec2(1,0));
  float yp = heightAt(pc+vec2(0,1)), ym = heightAt(pc-vec2(0,1));
  float gx = xp-xm, gy = yp-ym;
  vec2 slope = vec2(gx,gy)*gain;
  vec2 normalSlope = slope;
  float cavity = 0.0;
  if ((uDetail.x > 0.0 || uDetail.z > 0.0) && uRelief > 0.0) {
    // Opposing samples cancel a planar tilt. Only enclosing pairs cast shade.
    for (int i=0; i<2; ++i) {
      float d = i==0 ? 4.0 : 16.0;
      vec2 hi = vec2(heightAt(pc+vec2(d,0)),heightAt(pc+vec2(0,d)));
      vec2 lo = vec2(heightAt(pc-vec2(d,0)),heightAt(pc-vec2(0,d)));
      normalSlope += uDetail.x*(hi-lo)*gain/d;
      vec2 walls = max(min(hi,lo)-b,0.0)*gain*uRelief/d;
      cavity += dot(walls,vec2(1.0));
    }
  }
  vec3 N = normalize(vec3(-normalSlope*uRelief,1.0));
  mat2 turn = mat2(cos(uAngle),sin(uAngle),-sin(uAngle),cos(uAngle));
  vec3 L = normalize(vec3(turn*vec2(-0.45,0.55),0.75));
  float dif = max(dot(N,L),0.0), spec = pow(max(dot(reflect(-L,N), vec3(0,0,1)),0.0), 28.0);
  vec3 base = tint(cmap(c));
  vec3 chem = base * (0.35 + 0.85*dif) + 0.35*spec*c;
  float rim = 1.0-N.z;
  if (uMaterial == 1 || uMaterial == 2) {
    // Analytic studio reflection: a dark horizon between two broad light strips.
    vec3 r = reflect(vec3(0,0,-1),N);
    float y = dot(r.xy,L.xy) + 0.16*r.z;
    float sky = smoothstep(-0.12,0.35,y);
    float strips = exp(-70.0*(y-0.39)*(y-0.39)) + 0.6*exp(-180.0*(y+0.28)*(y+0.28));
    if (uMaterial == 1)
      chem = mix(vec3(0.86,0.91,1.0),base,0.36)*(0.06+0.54*sky+strips)+0.35*spec;
    else
      chem = base*(0.045+0.12*dif+rim*0.8) + vec3(0.82,0.88,1.0)*(0.32*strips+spec*spec);
  } else if (uMaterial == 3) {
    vec3 film = 0.5+0.5*cos(6.28318*(1.6*rim+0.28*c)+vec3(0,2.1,4.2));
    chem = mix(base,film,0.72)*(0.28+0.85*dif)+0.45*spec+0.15*rim;
  } else if (uMaterial == 4) {
    float edge = 1.0-exp(-2.2*length(slope));
    chem = base*(0.08+0.16*dif+1.3*edge)+0.32*edge*edge;
  } else if (uMaterial == 5) {
    chem = base*(0.14+0.92*dif);
  } else if (uMaterial == 6) {
    // Hot seams follow the lower concentration contour beneath a dark crust.
    float seam = exp(-45.0*(c-0.32)*(c-0.32)) * smoothstep(0.015,0.4,length(slope));
    chem = base*(0.035+0.12*dif+1.4*seam) + vec3(1.0,0.52,0.08)*pow(seam,5.0) + 0.18*spec;
  } else if (uMaterial == 7) {
    // Two antialiased isolines with a softer secondary halo.
    float d = min(abs(c-0.38),abs(c-0.79));
    float width = max(0.012,0.6*fwidth(c));
    float line = (1.0-smoothstep(0.0,width,d))*smoothstep(0.0,0.08,length(slope));
    chem = base*(0.025+0.45*exp(-20.0*d)+1.1*line)+0.32*line;
  } else if (uMaterial == 8) {
    // Broad, dim reflections keep moving Gray-Scott fronts from sparkling.
    float edge = smoothstep(0.0,1.0,rim);
    chem = base*(0.22+0.36*dif)+vec3(0.29,0.52,0.10)*edge+0.12*sqrt(spec);
  }
  // Negative discrete Laplacian is positive on crests.
  if (uDetail.y > 0.0) {
    float crest = tanh((4.0*b-xp-xm-yp-ym)*gain*uRelief*2.0);
    chem *= 1.0 + 0.65*uDetail.y*crest;
  }
  if (uDetail.z > 0.0) chem *= 1.0-0.8*uDetail.z*(1.0-exp(-2.0*cavity));
  return chem;
}`;

// display height H (per model), c = smoothstep(HS.x, HS.y, H), relief from ∇H × HS.z
export const fsDraw = (M) => HEAD + M.hs + M.glsl + `
uniform sampler2D uVel, uWave, uTrail; uniform vec2 uRes; uniform float uFocus, uZoom, uHue, uFlash, uVoff, uWaveVis, uE0, uTrOn; uniform int uView;
vec4 bil(vec2 pc){ vec2 q=pc-0.5, fl=floor(q), f=q-fl; ivec2 i=ivec2(fl);
  return mix(mix(F(i),F(i+ivec2(1,0)),f.x), mix(F(i+ivec2(0,1)),F(i+ivec2(1,1)),f.x), f.y); }
vec3 pal(float t){ return 0.5 + 0.5*cos(6.28318*(vec3(1.0,1.0,1.0)*t + vec3(0.0,0.12,0.25) + uHue)); }
${CMAP_GLSL}
float heightAt(vec2 p){ return H(bil(p).xy); }
${SURFACE_GLSL}
void main(){
  vec2 n = vec2(NS());
  vec2 uv = (gl_FragCoord.xy - 0.5*uRes)/min(uRes.x,uRes.y)/uZoom + 0.5;
  vec2 pc = fract(uv)*n;
  float b = heightAt(pc);
  float c = smoothstep(HS.x, HS.y, b);
  vec3 chem = uView < 2 ? shadeSurface(pc,b,c,HS.z) : vec3(0.0);
  float w = texture(uVel, fract(uv) + uVoff).z;
  vec3 flow = mix(vec3(0.10,0.55,0.95), vec3(0.98,0.35,0.30), 0.5+0.5*tanh(0.35*w)) * min(1.0, abs(tanh(0.35*w))*1.4);
  vec3 bg = vec3(0.025,0.03,0.05);
  if(uView==1 || uView==2) bg += 0.22*flow;
  vec3 col = mix(bg, chem, smoothstep(0.0, 0.35, c));
  if(uView==2) col = bg*0.4 + 0.9*flow + 0.10*c;
  if (uWaveVis > 0.0) { float ring = min(1.0, sqrt(max(texelFetch(uWave, ivec2(fract(uv)*vec2(textureSize(uWave,0))), 0).z, 0.0)/uE0));
    if (!isnan(ring)) col += uWaveVis*0.28*vec3(0.55,0.85,1.0)*ring*ring; }
  // flow tracers (screen-space trail buffer): screen blend over the chemicals; "Tracers only" shows them alone
  if (uTrOn > 0.0) { vec3 tr = 1.0 - exp(-max(texelFetch(uTrail, ivec2(gl_FragCoord.xy), 0).rgb, 0.0));
    col = uView == 3 ? bg*0.6 + tr : 1.0 - (1.0 - col)*(1.0 - tr); }
  else if (uView == 3) col = bg*0.6;
  if (any(isnan(col))) col = vec3(0.0);
  col *= 1.0 + uFlash*0.35;
  if (uFocus > 0.0) {
    float d = length(gl_FragCoord.xy - 0.5*uRes)/min(uRes.x,uRes.y);
    float r = mix(0.5*length(uRes)/min(uRes.x,uRes.y)+0.15, 0.45, uFocus);
    col *= 1.0 - 0.60*smoothstep(r-0.15,r+0.15,d);
  }
  vec2 v = gl_FragCoord.xy/uRes - 0.5; col *= 1.0 - 0.35*dot(v,v);
  o = vec4(pow(col, vec3(0.9)), 1.0);
}`;

// ---- particles: flow tracers (stirred mode) and sand (Chladni mode) --------------------------------------
// state texture (x, y, age, lifetime), one texel per particle; random numbers from a hash of the texel and a seed
export const PART_GLSL = `
uvec2 pcg2(uvec2 v){ v = v*1664525u + 1013904223u; v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> 16u;
  v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> 16u; return v; }
vec2 rnd2(uint salt){ return vec2(pcg2(uvec2(gl_FragCoord.xy) ^ uvec2(salt*747796405u, floatBitsToUint(uSeed) + salt))) / 4294967296.0; }
vec4 vF(ivec2 q){ ivec2 n = textureSize(uVel,0); return texelFetch(uVel, (q%n+n)%n, 0); }
// fluid velocity at x ∈ [0,1)² (the chemistry tile), Catmull–Rom through the 64² nodes (node i sits at i/64, as
// in the chemistry's bilinear lookup); unclamped: the field is smooth (|k| ≤ 21 after dealiasing)
vec2 vel(vec2 x){
  vec2 g = x*vec2(textureSize(uVel,0)), fl = floor(g), f = g - fl; ivec2 i0 = ivec2(fl);
  vec4 wx = vec4(f.x*(-0.5+f.x*(1.0-0.5*f.x)), 1.0+f.x*f.x*(-2.5+1.5*f.x), f.x*(0.5+f.x*(2.0-1.5*f.x)), f.x*f.x*(-0.5+0.5*f.x));
  vec4 wy = vec4(f.y*(-0.5+f.y*(1.0-0.5*f.y)), 1.0+f.y*f.y*(-2.5+1.5*f.y), f.y*(0.5+f.y*(2.0-1.5*f.y)), f.y*f.y*(-0.5+0.5*f.y));
  vec2 r = vec2(0.0);
  for (int j=0;j<4;j++) for (int i=0;i<4;i++) r += wx[i]*wy[j]*vF(i0+ivec2(i-1,j-1)).xy;
  return r;
}`;
// tracers: dx/dt = u(x) + u_w(x), the chemistry's own transport (RK2 midpoint, uSub substeps, uH = T/2π tile
// units per unit velocity), plus the wave push (same displacement as the chemistry's backtrace, in tile units).
// After its lifetime (2–6 s) a tracer reappears at a uniform random point, which keeps the cloud uniform.
export const FS_TRK = HEAD + `
uniform sampler2D uVel, uWave; uniform float uH, uDt, uSeed, uNG; uniform vec2 uPush; uniform int uSub;
${PART_GLSL}
float phW(ivec2 q){ ivec2 n=textureSize(uWave,0); return texelFetch(uWave, (q%n+n)%n, 0).x; }
float phB(vec2 x){ vec2 y = x - 0.5, f = fract(y); ivec2 i = ivec2(floor(y));
  return mix(mix(phW(i), phW(i+ivec2(1,0)), f.x), mix(phW(i+ivec2(0,1)), phW(i+ivec2(1,1)), f.x), f.y); }
vec2 push(vec2 uv){
  if (uPush.x == 0.0) return vec2(0.0);
  vec2 x = uv*vec2(textureSize(uWave,0));
  vec2 g = 0.5*vec2(phB(x+vec2(1,0)) - phB(x-vec2(1,0)), phB(x+vec2(0,1)) - phB(x-vec2(0,1)));
  vec2 d = uPush.x*g; float L = length(d);
  if (isnan(L) || isinf(L)) return vec2(0.0);
  return (L > uPush.y ? d*(uPush.y/L) : d)/uNG;
}
void main(){
  vec4 s = F(ivec2(gl_FragCoord.xy)); vec2 x = s.xy;
  float h = uH/float(uSub);
  for (int k=0;k<8;k++){ if (k >= uSub) break; vec2 xm = x + 0.5*h*vel(fract(x)); x += h*vel(fract(xm)); }
  x += push(fract(x));
  float age = s.z + uDt, life = s.w;
  if (age > life || any(isnan(x)) || any(isinf(x)) || life <= 0.0) { x = rnd2(1u); age = 0.0; life = mix(2.0, 6.0, rnd2(2u).x); }
  o = vec4(fract(x), age, life);
}`;
// sand on the plate torus [0,2)² (four mirrored plates): Euler–Maruyama for dX = −χ∇A² dt + √(2κ(A² + ε)) dW
// (Itô), uSub substeps; the drift is capped at 0.005 plate per substep. Optional stirring by the fluid
// (uStir = gain·T/π: fluid [0,2π)² ↔ plate torus [0,2)²). Grains never respawn.
export const FS_SAND = HEAD + `
uniform sampler2D uVel, uFld; uniform float uDt, uKap, uChi, uEps, uSeed, uStir; uniform int uSub;
${PART_GLSL}
void main(){
  vec4 s = F(ivec2(gl_FragCoord.xy)); vec2 x = s.xy;
  float h = uDt/float(uSub);
  for (int k=0;k<32;k++){ if (k >= uSub) break;
    vec3 f = texture(uFld, x*0.5).xyz;
    vec2 dr = -uChi*f.yz*h; float L = length(dr); if (L > 0.005) dr *= 0.005/L;
    vec2 u = rnd2(uint(3 + 2*k)); vec2 xi = sqrt(-2.0*log(max(u.x, 1e-7)))*vec2(cos(6.2831853*u.y), sin(6.2831853*u.y));
    x += dr + sqrt(2.0*uKap*(max(f.x, 0.0) + uEps)*h)*xi;
  }
  if (uStir != 0.0) x += uStir*vel(fract(x*0.5));
  if (any(isnan(x)) || any(isinf(x))) x = 2.0*rnd2(1u);
  o = vec4(mod(x, 2.0), s.z + uDt, s.w);
}`;
// pour the sand: uniform on the torus, or (uImgOn) by rejection sampling of the image mask, one copy per plate
export const FS_SANDSEED = HEAD + `
uniform sampler2D uImg; uniform float uSeed, uImgOn, uInv;
uvec2 pcg2(uvec2 v){ v = v*1664525u + 1013904223u; v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> 16u;
  v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v >> 16u; return v; }
vec2 rnd2(uint salt){ return vec2(pcg2(uvec2(gl_FragCoord.xy) ^ uvec2(salt*747796405u, floatBitsToUint(uSeed) + salt))) / 4294967296.0; }
void main(){
  vec2 x = 2.0*rnd2(1u);
  if (uImgOn > 0.0) for (int k=0;k<32;k++){ vec2 y = 2.0*rnd2(uint(5 + k)); float m = texture(uImg, fract(y)).r; if (uInv > 0.5) m = 1.0 - m;
    if (rnd2(uint(60 + k)).x < m) { x = y; break; } }
  o = vec4(x, 0.0, 1e9);
}`;
// the plate's vibration A²(x) and its gradient on [0,2)² (texel i at x = (i + 0.5)·2/res), summed over the modes
// [n, m, coef, slot] from ClaPlate.modes() (src/chladni.ts): A² = Σ_slots (Σ coef·cos(nπx)cos(mπy))²
export const FS_CLAF = `#version 300 es
precision highp float; precision highp int; out vec4 o;
uniform vec4 uM[${CLA.maxModes}]; uniform int uN; uniform float uRes;
void main(){
  const float PI = 3.14159265359; vec2 x = gl_FragCoord.xy*(2.0/uRes);
  float A2 = 0.0, gx = 0.0, gy = 0.0, S = 0.0, Sx = 0.0, Sy = 0.0; int cur = -1;
  for (int i=0;i<${CLA.maxModes};i++){ if (i >= uN) break;
    vec4 m = uM[i]; int sl = int(m.w + 0.5);
    if (sl != cur) { A2 += S*S; gx += 2.0*S*Sx; gy += 2.0*S*Sy; S = 0.0; Sx = 0.0; Sy = 0.0; cur = sl; }
    float ax = PI*m.x*x.x, ay = PI*m.y*x.y, cx = cos(ax), sx = sin(ax), cy = cos(ay), sy = sin(ay);
    S += m.z*cx*cy; Sx -= m.z*PI*m.x*sx*cy; Sy -= m.z*PI*m.y*cx*sy;
  }
  A2 += S*S; gx += 2.0*S*Sx; gy += 2.0*S*Sy;
  o = vec4(A2, gx, gy, 1.0);
}`;
// Chladni picture: dark plate (optionally tinted by A²), sand density from the trail buffer through the colormap
export const FS_CLAD = `#version 300 es
precision highp float; precision highp sampler2D; precision highp int; out vec4 o;
uniform sampler2D uFld, uTrail; uniform vec2 uRes; uniform float uZoom, uHue, uFlash, uVib;
vec3 pal(float t){ return 0.5 + 0.5*cos(6.28318*(vec3(1.0,1.0,1.0)*t + vec3(0.0,0.12,0.25) + uHue)); }
${CMAP_GLSL}
uniform bool uFlatSand;
float heightAt(vec2 p){
  ivec2 idx = clamp(ivec2(p),ivec2(0),textureSize(uTrail,0)-1);
  return 1.0-exp(-max(texelFetch(uTrail,idx,0).r,0.0));
}
${SURFACE_GLSL}
void main(){
  vec2 uv = (gl_FragCoord.xy - 0.5*uRes)/min(uRes.x,uRes.y)/uZoom + 0.5;   // plate units, plate = [0,1]²
  vec3 bg = vec3(0.028, 0.03, 0.04);
  if (uVib > 0.0) { float a = texture(uFld, uv*0.5).x; if (!isnan(a)) bg += uVib*0.12*tint(cmap(clamp(0.3*a, 0.0, 1.0)))*(1.0 - exp(-0.7*max(a, 0.0))); }
  float t = heightAt(gl_FragCoord.xy), c = 0.2+0.8*t;
  vec3 sand = uFlatSand ? tint(cmap(c)) : shadeSurface(gl_FragCoord.xy,t,c,2.0);
  vec3 col = mix(bg, sand, t);
  if (any(isnan(col))) col = vec3(0.0);
  col *= 1.0 + uFlash*0.25;
  vec2 v = gl_FragCoord.xy/uRes - 0.5; col *= 1.0 - 0.35*dot(v,v);
  o = vec4(pow(col, vec3(0.9)), 1.0);
}`;
// particles drawn into the trail buffer: points (and, with uLine, a segment from last frame's position), one
// copy per visible tile of period uPer; additive. Colour: white, or the colormap by speed / by vorticity
export const VS_PT = `#version 300 es
precision highp float; precision highp sampler2D; precision highp int;
uniform sampler2D uP0, uP1, uVel; uniform vec2 uRes, uT0; uniform float uZoom, uPer, uWs, uUs, uA, uPt, uHue; uniform int uW, uTN, uCol, uLine;
out vec3 vC;
vec3 pal(float t){ return 0.5 + 0.5*cos(6.28318*(vec3(1.0,1.0,1.0)*t + vec3(0.0,0.12,0.25) + uHue)); }
${CMAP_GLSL}
void main(){
  int id = uLine == 1 ? gl_VertexID >> 1 : gl_VertexID; ivec2 q = ivec2(id % uW, id / uW);
  vec4 b = texelFetch(uP1, q, 0); vec2 p = b.xy;
  if (uLine == 1 && (gl_VertexID & 1) == 0) { vec4 a = texelFetch(uP0, q, 0); vec2 d = a.xy - b.xy;
    d -= uPer*floor(d/uPer + 0.5);                                     // wrapped across the tile edge: unwrap it
    if (b.z >= a.z) p = b.xy + d; }                                    // respawned (age reset): a point, not a streak
  vec2 t = uT0 + vec2(float(gl_InstanceID % uTN), float(gl_InstanceID / uTN));
  vec2 fr = (p + t*uPer - 0.5)*uZoom*min(uRes.x, uRes.y) + 0.5*uRes;
  gl_Position = vec4(fr/uRes*2.0 - 1.0, 0.0, 1.0); gl_PointSize = uPt;
  vec3 c = vec3(1.0);
  if (uCol > 0) { vec4 v = texture(uVel, b.xy + 0.5/vec2(textureSize(uVel,0)));
    c = cmap(uCol == 1 ? 1.0 - exp(-length(v.xy)*uUs) : 0.5 + 0.5*tanh(v.z*uWs)); }
  vC = c*uA;
}`;
export const FS_PT = `#version 300 es
precision mediump float; in vec3 vC; out vec4 o; void main(){ o = vec4(vC, 1.0); }`;
export const FS_ZERO = `#version 300 es
precision mediump float; out vec4 o; void main(){ o = vec4(0.0); }`;

