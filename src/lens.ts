import './rec.ts';   // load order: the previous module first (see src/main.ts)
import { sections } from './music.ts';
import { $ } from './config.ts';
import { prm, sim } from './state.ts';
import { wgActive, wgx, P, bindTex, canvas, gl, renderReady, mfg, pass, prog, setUniforms, tex, vao } from './gpu.ts';
import { last } from './boot.ts';
import { rec } from './rec.ts';

// ---------------------------------------------------------------------------
// Lens: an optional last pass over the finished picture, in every mode. After the frame is drawn the
// canvas is copied into a texture and redrawn through a map of screen points. For an output pixel at p
// (centred, in units of half the short edge; rc = corner radius) the source point is, in order:
//   bulge   p ← p·(|p|/rc)^(e−1), e = 2^(bulge + kick·pulse)   (e > 1 magnifies the centre, e < 1 pinches;
//           kick ∈ [−1, 1]: kicks bulge or pinch)
//   twist   p ← R(twist·e^{−|p|²}) p                            (full twist at the centre, fading by the edge)
//   mirror  left half → right, top half → bottom, both, or a kaleidoscope of N mirrored slices
//           (angle folded into one half-slice centred on +x: dihedral symmetry D_N)
//   rotate  p ← R(angle + spin·t) p                             (turns the picture under the mirrors)
// Each effect has its own switch (off = identity). Points off the canvas read it mirrored
// (MIRRORED_REPEAT), so nothing goes black. The controls live in
// the View section of whichever mode is on (one set of switch rows, moved between the modes' view sections,
// with each mode's Zoom row at the top, shown only in its mode); nothing
// here touches the simulation. src/main.ts loads it after src/rec.ts; it imports the app's names from the other modules.
// ---------------------------------------------------------------------------
export const lens = (() => {
  const FS = `#version 300 es
precision highp float;
uniform float uBloom; uniform sampler2D uSrc; uniform vec2 uRes; uniform int uMir; uniform float uN, uRot, uTw, uExp; out vec4 o;
vec2 rot(vec2 p, float a){ float c = cos(a), s = sin(a); return vec2(c*p.x - s*p.y, s*p.x + c*p.y); }
void main(){
  float h = 0.5*min(uRes.x, uRes.y), rc = length(0.5*uRes)/h;
  vec2 p = (gl_FragCoord.xy - 0.5*uRes)/h;
  float r = length(p);
  if (uExp != 1.0 && r > 0.0) p *= pow(r/rc, uExp - 1.0);
  if (uTw != 0.0) p = rot(p, uTw*exp(-dot(p, p)));
  if (uMir == 1) p.x = -abs(p.x);
  else if (uMir == 2) p.y = abs(p.y);
  else if (uMir == 3) p = vec2(-abs(p.x), abs(p.y));
  else if (uMir == 4) { float a = 6.2831853/uN, t = abs(mod(atan(p.y, p.x), a) - 0.5*a) - 0.25*a; p = length(p)*vec2(cos(t), sin(t)); }
  p = rot(p, uRot);
  vec2 uv = (p*h + 0.5*uRes)/uRes;
  vec3 color = textureLod(uSrc,uv,0.0).rgb;
  if (uBloom > 0.0) {
    // Soft threshold at three blur scales, in source coordinates before lens warping.
    vec3 glow = vec3(0.0);
    for (int i=0; i<3; ++i) {
      vec3 blur = textureLod(uSrc,uv,2.0+1.5*float(i)).rgb;
      glow += blur*smoothstep(0.08,0.65,max(blur.r,max(blur.g,blur.b)));
    }
    color += (1.0-color)*glow*(0.65*uBloom);
  }
  o = vec4(color,1.0);
}`;
  // on: per-effect switches; the values are the sliders'
  const on = { mir: false, rot: false, spin: false, tw: false, bul: false, kick: false };
  const st = { mir: 4, n: 6, rot: 0, spin: 20, tw: 90, bul: 0.5, kick: 0.5, phase: 0 };
  let pr = null, P_ = null, t = null, f = null, w = 0, h = 0, home = '';
  const sec = $('lensSec'), HOME = { gs: 'view', mfg: 'dist', cla: 'cview' };
  // one set of controls, moved into the View section of the mode that is on
  function place() {
    if (home === prm.mode) return;
    const s = document.querySelector(`section[data-sec="${HOME[prm.mode] || 'view'}"] > .sec-body`);
    if (s) { s.insertBefore(sec, s.querySelector(':scope > [data-sec="trk"]')); home = prm.mode; }   // above Flow tracers
    sec.querySelectorAll('[data-mode]').forEach((r) => (r.hidden = r.dataset.mode !== prm.mode));   // each mode's own Zoom
  }
  // the identity map (nothing to do)
  const idle = () => !(on.mir || (on.rot && st.rot) || (on.spin && st.spin) || (on.tw && st.tw) || (on.bul && st.bul) || (on.kick && st.kick));
  wgx.needsLens = () => !sim.hold && (!idle() || ((prm.mode !== 'gs' || prm.view < 2) && prm.bloom > 0));
  function apply(dt) {
    place();
    const bloom = prm.mode !== 'gs' || prm.view < 2 ? prm.bloom : 0;
    if (!renderReady() || (idle() && !bloom) || sim.hold || (prm.mode === 'mfg' && !mfg)) return;
    st.phase = on.spin ? (st.phase + st.spin * dt) % 360 : 0;
    const W = canvas.width, H = canvas.height;
    const D = Math.PI / 180;
    const params = { uBloom: bloom, uRes: [W, H], uMir: on.mir ? st.mir : 0, uN: st.n, uRot: ((on.rot ? st.rot : 0) + st.phase) * D,
      uTw: on.tw ? st.tw * D : 0, uExp: Math.pow(2, (on.bul ? st.bul : 0) + (on.kick ? st.kick * (sim.pulse || 0) : 0)) };
    if (wgActive()) return wgx.st.lens(params);
    applyGL(params);
  }
  function applyGL(params) {
    const [W,H] = params.uRes, bloom = params.uBloom;
    if (P_ !== P) { pr = prog(FS); P_ = P; t = null; }              // rebuilt with the rest after a context loss
    if (!t || w !== W || h !== H) {
      if (t && P_ === P) { gl.deleteTexture(t); gl.deleteFramebuffer(f); }
      t = tex(W, H, gl.RGBA8, gl.UNSIGNED_BYTE, gl.LINEAR); w = W; h = H;
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.MIRRORED_REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.MIRRORED_REPEAT);
      f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, f);
    gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H);
    gl.useProgram(pr.p); gl.bindVertexArray(vao); bindTex(0, t, pr.u.uSrc);

    if (bloom) gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, bloom ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    setUniforms(pr, params);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  // ---- controls ----
  const bind = (id, key, fmt, parse = parseFloat) => {
    const el = $(id), out = $(id + 'v');
    const set = () => { st[key] = parse(el.value); if (out) out.textContent = fmt(st[key]); };
    el.addEventListener('input', set); el.addEventListener('change', set); set();
  };
  const deg = (v) => (v ? Math.round(v) + '°' : 'off');
  for (const k in on) { const e = $('ln' + k[0].toUpperCase() + k.slice(1) + 'On');
    e.addEventListener('change', () => (on[k] = e.checked)); on[k] = e.checked; }
  bind('lnMir', 'mir', () => '', (s) => parseInt(s, 10));
  const slices = () => ($('lnN').closest('.row').hidden = st.mir !== 4);
  $('lnMir').addEventListener('change', slices); slices();
  bind('lnN', 'n', (v) => String(v), (s) => parseInt(s, 10));
  bind('lnRot', 'rot', (v) => Math.round(v) + '°');
  bind('lnSpin', 'spin', (v) => (v ? (v > 0 ? '+' : '−') + Math.abs(Math.round(v)) + '°/s' : 'off'));
  bind('lnTw', 'tw', (v) => (v ? (v > 0 ? '+' : '−') + deg(Math.abs(v)) : 'off'));
  bind('lnBul', 'bul', (v) => (v ? (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2) : 'off'));
  bind('lnKick', 'kick', (v) => (v ? (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2) : 'off'));
  place();
  return { st, on, apply, applyGL };
})();
