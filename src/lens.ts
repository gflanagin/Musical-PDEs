import './rec.ts';   // load order: the previous module first (see src/main.ts)
import { sections } from './music.ts';
import { $, clamp } from './config.ts';
import { geometryBand, response } from './sim.ts';
import { hooks, prm, renderState, sim } from './state.ts';
import { geometryControls } from './geomusic.ts';
import { geometryTargets } from './kicktargets.ts';
import { knots, knotPaths, bottlePath, domainPlan } from './domain.ts';
import { compatibleMetric } from './metric.ts';
import { syncDomain } from './gpu.ts';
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
  // Studio has a dedicated View pane. In Play and compact layouts it lives in the active mode.
  let studioPane = false;
  function place(docked = studioPane) {
    if (home === prm.mode && docked === studioPane) return;
    studioPane = docked;
    const s = docked ? $('stView') : document.querySelector(`section[data-sec="${HOME[prm.mode] || 'view'}"] > .sec-body`);
    if (s) { s.insertBefore(sec, s.querySelector(':scope > [data-sec="trk"]')); home = prm.mode; }   // above Flow tracers
    sec.querySelectorAll('[data-mode]').forEach((r) => (r.hidden = r.dataset.mode !== prm.mode));   // each mode's own Zoom
    showGeometry();
  }
  // Use the same effective values to schedule the WebGPU post-pass and to draw it.
  function view() {
    const base = on.bul ? st.bul : 0;
    const bulge = response('bulge', base, base + (on.kick ? st.kick * (sim.pulse || 0) : 0));
    const twist = response('twist', on.tw ? st.tw : 0);
    const rot = response('rotate', on.rot ? st.rot : 0);
    const bloom = prm.mode !== 'gs' || prm.view < 2 ? response('bloom', prm.bloom) : 0;
    return { bulge, twist, rot, bloom, active: !!((wgActive() && geo.Shape) || on.mir || rot || (on.spin && st.spin) || twist || bulge || bloom) };
  }
  wgx.needsLens = () => !sim.hold && view().active;
  wgx.surfaceOn = () => !sim.hold && !!geo.Shape;
  wgx.boundary = () => geo.BC && (geo.Shape === 4 || geo.Shape === 5) ? geo.Shape : 0;
  wgx.surfacePeriod = () => !sim.hold && (geo.Shape === 2 || geo.Shape === 6 || wgx.boundary()) ? (prm.mode === 'cla' ? 2 : 1) : 0;
  function apply(dt) {
    place();
    if (gpuAvailable !== wgActive()) showGeometry();
    const { bulge, twist, rot, bloom, active } = view();
    if (!renderReady() || !active || sim.hold || (prm.mode === 'mfg' && !mfg)) return;
    st.phase = on.spin ? (st.phase + st.spin * dt) % 360 : 0;
    const W = canvas.width, H = canvas.height;
    const D = Math.PI / 180;
    const params = { uBloom: bloom, uRes: [W, H], uMir: on.mir ? st.mir : 0, uN: st.n, uRot: (rot + st.phase) * D,
      uTw: twist * D, uExp: Math.pow(2, bulge) };
    if (wgActive()) {
      if (!geo.Shape) return wgx.st.lens(params);
      const offsets = music.offsets(geometryBand);
      function value(id:keyof typeof geometryTargets) {
        const {min,max} = geometryTargets[id];
        const base = clamp(geo[id.slice(3)]+(offsets[id] || 0),min,max);
        // Speed curves are integrated exactly on the kick timeline. Only
        // free-running speed and live band changes advance the local clock.
        if (id==='geoSpeed') {
          if (hooks.monitor===id) hooks.reading={base,result:base+(hooks.motion?.geoSpeed || 0)};
          return base;
        }
        return response(id,base);
      }
      phase = (phase + value('geoSpeed') * dt / 360) % 2;
      const exterior = geo.Camera===1, knot = geo.Shape===6, loop = knot || geo.Shape===2;
      const plan = wgx.domain();
      // Aggregation and Chladni repeat their square tile a whole number of times along and around (no zoom).
      const repeats = prm.mode!=='gs' && (loop || plan.twisted);
      const tiles = loop || plan.active || repeats ? Math.round(value('geoTiles')) : 1;
      const tube = loop || geo.Shape===1;
      return wgx.st.lens({ ...params, surface: {
        res: params.uRes, shape: geo.Shape, exterior: geo.Camera, phase: (phase+value('geoTravel')/360)%2,
        fov: value('geoFov')*D, roll: (value('geoRoll')%360)*D,
        bend: geo.Shape===2 ? value('geoBend') : geo.Bend,
        tiles: plan.twisted ? (plan.active || repeats ? Math.min(19,2*Math.floor(tiles/2)+1) : 1) : tiles,
        across: plan.active ? plan.transverse : repeats && geo.Shape!==4 ? geo.Across : 1, continuous: plan.active || repeats,
        tilt: (exterior ? value('geoTilt') : geo.Tilt)*D, distance: exterior ? value('geoDistance') : geo.Distance,
        lobes: tube ? Math.round(value('geoLobes')) : geo.Lobes, depth: tube ? value('geoDepth') : geo.Depth,
        twists: tube ? Math.round(value('geoTwists')) : geo.Twists, displace: value('geoDisplace'),
        wind: knots[geo.Knot], radius: knot ? value('geoRadius') : geo.Radius,
        path: knot ? knotPaths[geo.Knot].inverse : geo.Shape===5 ? bottlePath.inverse : undefined,
        softness: value('geoSoft'), boundary: wgx.boundary(),
        // displaced mesh vertices, spread by cells per axis: live stays near the base mesh (dense meshes cost
        // far more than they show at window sizes), a render gets up to one vertex per cell
        meshBudget: renderState.on ? 1e6 : 2e5
      } });
    }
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
  let phase = 0, gpuAvailable = false;
  const domainMode = $('domainMode'), ratio = $('domainRatio');
  const geo = { Shape: 0, Camera: 0, Speed: 0, Fov: 0, Roll: 0, Bend: 0, Tiles: 0, Tilt: 0, Distance: 0,
    Knot: 0, Radius: 0, Lobes: 0, Depth: 0, Twists: 0, Displace: 0, Soft: 0, BC: 0, Travel: 0, Across: 1 };
  wgx.domain = () => domainPlan(geo,prm.mode==='gs' ? domainMode.value : 'square',
    clamp(+ratio.value || 1,.125,64),geo.Across);
  wgx.metricSettings = plan => {
    const available = plan.active && compatibleMetric(geo,plan.along,plan.transverse);
    $('metricControls').hidden=!plan.active;
    $('metricDiffusion').disabled=!available;
    $('metricInfo').textContent=available ? 'Grid diffusion' :
      'Grid diffusion. Set both repeat counts to 1 for surface diffusion.';
    if (!available || !$('metricDiffusion').checked) return null;
    const {Shape,Bend,Knot,Radius}=geo;
    return {Shape,Bend,Knot,Radius,along:plan.along};
  };
  $('metricDiffusion').onchange=syncDomain;
  // the flow on the surface itself (a conformal chart; same availability as surface diffusion)
  wgx.flowMetric = plan => {
    const available = plan.active && compatibleMetric(geo,plan.along,plan.transverse) && geo.Shape!==0;
    $('metricFlow').disabled=!available;
    if (!available || !$('metricFlow').checked) return null;
    const {Shape,Bend,Knot,Radius}=geo;
    return {Shape,Bend,Knot,Radius,along:plan.along};
  };
  $('metricFlow').onchange=syncDomain;
  const music = geometryControls();
  domainMode.onchange=()=>{showGeometry(); syncDomain();};
  ratio.onchange=()=>{ratio.value=String(clamp(+ratio.value || 1,.125,64)); syncDomain();};
  function showGeometry() {
    gpuAvailable = wgActive();
    $('geoShape').disabled = !gpuAvailable;
    $('geoNote').hidden = gpuAvailable;
    const enabled = gpuAvailable && geo.Shape !== 0;
    const knot = geo.Shape === 6, loop = geo.Shape === 2 || knot, tube = loop || geo.Shape === 1;
    const plan = wgx.domain();
    $('domainControls').hidden=!gpuAvailable || prm.mode!=='gs';
    ratio.closest('.row').hidden=domainMode.value!=='custom';
    $('zoom').closest('.row').hidden=prm.mode!=='gs' || (gpuAvailable && (plan.active || plan.twisted));
    const repeats = gpuAvailable && prm.mode!=='gs' && (loop || plan.twisted);
    $('mzoom').closest('.row').hidden=prm.mode!=='mfg' || repeats;
    $('czoom').closest('.row').hidden=prm.mode!=='cla' || repeats;
    const odd = (plan.active || repeats) && plan.twisted;
    $('geoTiles').step=odd ? '2' : '1';
    $('geoTiles').max=odd ? '19' : '20';
    if (odd && geo.Tiles!==plan.along) {
      geo.Tiles=plan.along; $('geoTiles').value=String(geo.Tiles); $('geoTilesv').textContent=String(geo.Tiles);
    }
    const visible = { Bend: geo.Shape === 2, Tiles: loop || odd, Across: (plan.active || repeats) && geo.Shape!==4,
      Knot: knot, Radius: knot, BC: geo.Shape===4 || geo.Shape===5,
      Tilt: geo.Camera === 1, Distance: geo.Camera === 1, Lobes: tube, Depth: tube, Twists: tube };
    $('geoCamera').options[0].textContent = geo.Shape === 4 ? 'Follow strip' : geo.Shape === 5 ? 'Follow bottle' : 'Interior';
    for (const key of Object.keys(geo)) {
      if (key !== 'Shape') $('geo'+key).closest('.row').hidden = !enabled || visible[key] === false;
    }
    music.refresh(enabled);
  }
  for (const key of Object.keys(geo)) {
    const el = $('geo'+key), out = $('geo'+key+'v');
    const update = () => {
      geo[key] = +el.value;
      if (out) out.textContent = el.value + (key === 'Speed' ? '°/s' :
        ['Roll','Tilt','Fov','Travel'].includes(key) ? '°' : key === 'Distance' ? '×' : '');
      if (key === 'Shape' || key === 'Camera' || key==='BC') showGeometry();
    };
    el.addEventListener('input', update); el.addEventListener('change', update); update();
    if (['Shape','Bend','Radius','Knot','Tiles','Across','BC'].includes(key)) el.addEventListener('change',syncDomain);
  }
  showGeometry();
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
  // src/render.ts: start the spin and the camera's travel from 0, as a fresh page does
  function rewind() { st.phase = 0; phase = 0; }
  return { st, on, apply, applyGL, rewind, place };
})();
