import './fx.ts';   // load order: the previous module first (see src/main.ts)
import { sections } from './music.ts';
import { $, clamp } from './config.ts';
import { response } from './sim.ts';
import { hooks, prm, renderState, sim } from './state.ts';
import { geometryTargets, type Target } from './kicktargets.ts';
import { knots, knotPaths, bottlePath, domainPlan } from './domain.ts';
import { compatibleMetric } from './metric.ts';
import { syncDomain } from './gpu.ts';
import { wgActive, wgx, P, bindTex, canvas, gl, renderReady, mfg, pass, prog, setUniforms, tex, vao } from './gpu.ts';
import { last } from './boot.ts';
import { fillRange } from './ui.ts';
import { rec } from './rec.ts';
import { trails, type Trails } from './trails.ts';
import { backdrop, type Backdrop } from './backdrop.ts';
import { orbit, eyeAxes, freeLook, type Camera } from './orbit.ts';
import { NEUTRAL, fx, type Fx } from './fx.ts';
import { offsetSlot, slot } from './modsource.ts';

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
// here touches the simulation. The picture effects (src/fx.ts) and then the feedback trails (src/trails.ts) run on its result, then a 3D surface gets its background
// (src/backdrop.ts). src/main.ts loads it after src/fx.ts; it imports the app's names from the other modules.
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
  const on = { mir: false, rot: false, spin: false, tw: false, bul: false, kick: false, fb: false, warp: false, split: false, edge: false, grade: false };
  const st = { mir: 4, n: 6, rot: 0, spin: 20, tw: 90, bul: 0.5, kick: 0.5, phase: 0, fb: 0.6, fbLen: 1.5, fbRot: 15, fbZoom: 20,
    warp: 0.3, split: 0.2, edge: 1, fill: 0.1, bri: 0, con: 0.3, sat: 1.3, warm: 0 };
  let pr = null, P_ = null, t = null, f = null, w = 0, h = 0, home = '';
  const sec = $('lensSec'), HOME = { gs: 'view', mfg: 'dist', cla: 'cview' };
  // Studio has a dedicated View pane. In Play and compact layouts it lives in the active mode.
  let studioPane = false;
  function place(docked = studioPane) {
    if (home === prm.mode && docked === studioPane) return;
    studioPane = docked;
    const s = docked ? $('stView') : document.querySelector(`section[data-sec="${HOME[prm.mode] || 'view'}"] > .sec-body`);
    if (s) { s.insertBefore(sec, s.querySelector(':scope > [data-sec="trk"]')); home = prm.mode; }   // above Flow tracers
    sec.querySelectorAll('[data-mode]').forEach((r) => (r.hidden = !r.dataset.mode.split(' ').includes(prm.mode)));   // each mode's own Zoom; no flow warp without a flow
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
  // null when off; a kick envelope on the amount can bring trails in with the switch off, as with the bulge
  function feedback(): Trails | null {
    const mix = response('fbMix', on.fb ? st.fb : 0);
    if (!on.fb && !(mix > 0)) return null;
    return { mix: clamp(mix, 0, 1), len: Math.max(0.05, response('fbLen', st.fbLen)),
      turn: response('fbRot', st.fbRot) * Math.PI / 180, grow: response('fbZoom', st.fbZoom) / 100 };
  }
  // A color of the current palette at t ∈ [0, 1], hue shift included (cmap and tint in src/stirgpu.ts).
  function paletteColor(t: number): number[] {
    const { uCm, uCmN, uHue = 0, uTint = [1, 0] } = wgx.st.look;
    let c: number[];
    if (uCmN < 2) c = [0, 0.12, 0.25].map((o) => 0.5 + 0.5 * Math.cos(2 * Math.PI * (0.15 + 0.7 * t + o + uHue)));
    else {
      const x = (0.1 + 0.9 * t) * (uCmN - 1), i = Math.min(Math.floor(x), uCmN - 2);
      c = [0, 1, 2].map((k) => uCm[3 * i + k] + (uCm[3 * i + 3 + k] - uCm[3 * i + k]) * (x - i));
    }
    const s = (c[0] + c[1] + c[2]) / 3 * (1 - uTint[0]), y = uTint[1] / Math.sqrt(3);
    return c.map((v, k) => clamp(v * uTint[0] + (c[(k + 2) % 3] - c[(k + 1) % 3]) * y + s, 0, 1));
  }
  // The lens and camera roll as the background sees them. It ignores them unless bgLens is on, but it is always mirrored,
  // or a mirrored shape would stand before an unmirrored picture.
  const behind = (lens, roll: number): [any, number] => bg.lens ? [lens, roll] : [{ ...lens, uRot: 0, uTw: 0, uExp: 1 }, 0];
  // null: black. Only beside a 3D surface.
  function background(): Backdrop | null {
    if (!bg.kind) return null;
    const [a, b] = bg.pal ? [paletteColor(0.72), paletteColor(0.12).map((x) => 0.22 * x)] : [bg.a, bg.b];
    return { kind: bg.kind, time: bg.time, waves: bg.waves, reflect: bg.reflect, a, b, angle: bg.angle * Math.PI / 180, light: bg.light, size: bg.size, blur: 0.015 * bg.blur, turn: 0, shift: [0, 0] };
  }
  // null when nothing shows. Kick envelopes work with a switch off here too. Aggregation has no flow, nor has the
  // plate until it is stirred.
  function effects(): Fx | null {
    const flat = !(wgActive() && geo.Shape), gs = prm.mode === 'gs', flows = gs || (prm.mode === 'cla' && response('cstir', prm.cstir) > 0);
    const share = (id: Target, sw: boolean, v: number) => clamp(response(id, sw ? v : 0), 0, 1), g = on.grade;
    const warp = flows ? share('fxWarp', on.warp, st.warp) * (flat ? 1 : 0.35) : 0,   // gentler on a 3D surface: it bends the outline too
      split = share('fxSplit', on.split, st.split), edge = share('fxEdge', on.edge, st.edge);
    const grade = [response('fxBri', g ? st.bri : 0), response('fxCon', g ? st.con : 0), Math.max(0, response('fxSat', g ? st.sat : 1)), g ? st.warm : 0];
    if (!warp && !split && !edge && grade.every((v, i) => v === NEUTRAL[i])) return null;
    // the flow's tile is the pattern's; on the plate it covers 2 × 2 plates. A 3D surface gets two tiles on the short edge.
    const zoom = flat ? response('zoom', gs ? prm.zoom : prm.czoom) : 0.5, k = gs ? 1 : 0.5;
    return { warp, split, edge, fill: st.fill, grade, mir: on.mir ? st.mir : 0, n: st.n, rot: 0, span: [k / (2 * zoom), k / 2] };
  }
  wgx.needsLens = () => !sim.hold && (view().active || !!feedback() || !!effects());
  wgx.surfaceOn = () => !sim.hold && !!geo.Shape;
  wgx.tunnel = () => geo.Shape === 1;
  wgx.boundary = () => geo.BC && (geo.Shape === 4 || geo.Shape === 5) ? geo.Shape : 0;
  wgx.surfacePeriod = () => !sim.hold && (geo.Shape === 1 || geo.Shape === 2 || geo.Shape === 6 || wgx.boundary()) ? (prm.mode === 'cla' ? 2 : 1) : 0;
  function apply(dt) {
    place();
    if (gpuAvailable !== wgActive()) showGeometry();
    const { bulge, twist, rot, bloom, active } = view();
    const fb = feedback(), ef = effects();
    if (!fb) trails.reset();
    if (!renderReady() || !(active || fb || ef) || sim.hold || (prm.mode === 'mfg' && !mfg)) return;
    st.phase = on.spin ? (st.phase + st.spin * dt) % 360 : 0;
    if (ef) ef.rot = (rot + st.phase) * Math.PI / 180;
    const W = canvas.width, H = canvas.height;
    const D = Math.PI / 180;
    const params = { uBloom: bloom, uRes: [W, H], uMir: on.mir ? st.mir : 0, uN: st.n, uRot: (rot + st.phase) * D,
      uTw: twist * D, uExp: Math.pow(2, bulge) };
    if (wgActive()) {
      const back = geo.Shape ? background() : null, layer = back ? backdrop.layer(wgx.st, W, H) : undefined;
      bg.time += bg.speed * dt;
      wgx.st.back = null;
      const target = fb ? trails.scene(wgx.st, W, H) : layer;
      const draw = (p) => {
        if (p.surface) rolled = p.surface.roll - params.uRot;
        if (back) {
          const s = p.surface;
          Object.assign(back, orbit.follow(s, H / Math.min(W, H) / 2, bg.lens ? 0 : s.roll - params.uRot));
          backdrop.prepare(wgx.st, back, W, H);
        }
        wgx.st.lens(p, ef ? fx.scene(wgx.st, W, H) : target);
        if (ef) fx.apply(ef, target);
        if (fb) trails.apply(fb, dt, layer);
        if (back) backdrop.draw(...behind(params, p.surface.roll));
      };
      if (!geo.Shape) return draw(params);
      function value(id:keyof typeof geometryTargets) {
        const {min,max} = geometryTargets[id];
        const base = clamp(geo[id.slice(3)]+(hooks.mod?.offset(id) || 0),min,max);
        // Speed curves are integrated exactly on the kick timeline. Only
        // free-running speed and modulation advance the local clock.
        if (id==='geoSpeed') {
          if (hooks.monitor===id) hooks.reading={base,result:base+(hooks.motion?.geoSpeed || 0)};
          return base;
        }
        return response(id,base);
      }
      phase = (phase + value('geoSpeed') * dt / 360) % 4;
      const exterior = geo.Camera===1, knot = geo.Shape===6, loop = knot || geo.Shape===2;
      const plan = wgx.domain();
      // Aggregation and Chladni repeat their square tile a whole number of times along and around (no zoom).
      const repeats = prm.mode!=='gs' && (loop || plan.twisted);
      const tiles = loop || plan.active || repeats ? Math.round(value('geoTiles')) : 1;
      const tube = loop || geo.Shape===1;
      const fov = value('geoFov')*D, look = [0,0];
      let rear = 0;
      if (!exterior) {
        tip *= Math.exp(-4*dt);
        if (Math.abs(tip)<1e-4 || geo.Aim!==2) tip = 0;
        look[0] = value('geoLookX')*D;
        look[1] = clamp(ahead()+value('geoLookY')*D,-Math.PI/2,Math.PI/2);
      }
      const surface = {
        res: params.uRes, shape: geo.Shape, exterior: geo.Camera, phase: (phase+value('geoTravel')/360)%4,
        fov, look, aim: geo.Aim, tip, wind: knots[geo.Knot], turns: geo.Turns,
        path: knot ? knotPaths[geo.Knot].inverse : geo.Shape===5 ? bottlePath.inverse : undefined,
        tilt: (exterior ? value('geoTilt') : geo.Tilt)*D, roll: (value('geoRoll')%360)*D };
      const eye = exterior ? [[1,0,0],[0,1,0],[0,0,1]] : eyeAxes(surface);
      seen = surface;
      if (!exterior) {
        // How much of the cylinder's mesh goes behind the eye: none, half or all, by what the view can reach (with room for the lens).
        const off = Math.acos(clamp(eye[2][2],-1,1)), reach = Math.atan(1.5*Math.tan(fov/2)*Math.hypot(1,W/H));
        rear = off+reach<1.5 ? 0 : off-reach>1.65 ? 1 : 0.5;
      }
      return draw({ ...params, surface: { ...surface, behind: rear, eyeX: eye[0], eyeY: eye[1], eyeZ: eye[2],
        bend: geo.Shape===2 ? value('geoBend') : geo.Bend,
        tiles: plan.twisted ? (plan.active || repeats ? Math.min(19,2*Math.floor(tiles/2)+1) : 1) : tiles,
        across: plan.active ? plan.transverse : repeats && geo.Shape!==4 ? geo.Across : 1, continuous: plan.active || repeats,
        distance: exterior ? value('geoDistance') : geo.Distance,
        lobes: tube ? Math.round(value('geoLobes')) : geo.Lobes, depth: tube ? value('geoDepth') : geo.Depth,
        twists: tube ? Math.round(value('geoTwists')) : geo.Twists, displace: sheet() ? Math.max(0,value('geoDisplace')) : value('geoDisplace'),
        radius: knot ? value('geoRadius') : geo.Radius,
        softness: value('geoSoft'), boundary: wgx.boundary(),
        // displaced mesh vertices, spread by cells per axis: live stays near the base mesh (dense meshes cost
        // far more than they show at window sizes), a render gets up to one vertex per cell
        meshBudget: renderState.on ? 1e6 : 2e5
      } });
    }
    if (active) applyGL(params);
    if (ef) fx.apply(ef);
    if (fb) trails.apply(fb, dt);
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
  let phase = 0, gpuAvailable = false, rolled = 0;   // rolled: the surface's roll on screen in the last frame (rad)
  let seen: Camera | null = null, tip = 0;   // the last frame's camera; tip: the roll left over when free look began, eased away
  const domainMode = $('domainMode'), ratio = $('domainRatio');
  const geo = { Shape: 0, Camera: 0, Speed: 0, Fov: 0, Roll: 0, Bend: 0, Tiles: 0, Tilt: 0, Distance: 0,
    Knot: 0, Radius: 0, Lobes: 0, Depth: 0, Twists: 0, Displace: 0, Soft: 0, BC: 0, Travel: 0, Across: 1, Turns: 1, LookX: 0, LookY: 0, Aim: 0 };
  // On the strip and the bottle, straight ahead is a little down, towards the surface.
  const ahead = () => geo.Aim ? 0 : geo.Shape===4 ? -0.33 : geo.Shape===5 ? -0.38 : 0;
  // The strip and the bottle have no inside to push into: their displacement bulges out of both sides (geometry.ts).
  const sheet = () => geo.Shape===4 || geo.Shape===5;
  let inward = 0;   // the negative displacement another shape had, put back when leaving
  const bg = { kind: 0, a: [0, 0, 0], b: [0, 0, 0], angle: 0, size: 1, blur: 0, light: 1, speed: 1, time: 0, waves: 7, reflect: 0, pal: false, lens: false };
  wgx.domain = () => domainPlan(geo,prm.mode==='gs' ? domainMode.value : 'square',
    clamp(+ratio.value || 1,.125,64),geo.Across);
  wgx.metricSettings = plan => {
    const available = plan.active && compatibleMetric(geo,plan.along,plan.transverse);
    $('metricControls').hidden=!plan.active;
    $('metricDiffusion').disabled=!available;
    $('metricInfo').textContent=available ? 'Grid diffusion' :
      'Grid diffusion. Set both repeat counts to 1 for surface diffusion.';
    if (!available || !$('metricDiffusion').checked) return null;
    const {Shape,Bend,Knot,Radius,Turns}=geo;
    return {Shape,Bend,Knot,Radius,Turns,along:plan.along};
  };
  $('metricDiffusion').onchange=syncDomain;
  // the flow on the surface itself (a conformal chart; same availability as surface diffusion)
  wgx.flowMetric = plan => {
    const available = plan.active && compatibleMetric(geo,plan.along,plan.transverse) && geo.Shape!==0;
    $('metricFlow').disabled=!available;
    if (!available || !$('metricFlow').checked) return null;
    const {Shape,Bend,Knot,Radius,Turns}=geo;
    return {Shape,Bend,Knot,Radius,Turns,along:plan.along};
  };
  $('metricFlow').onchange=syncDomain;
  domainMode.onchange=()=>{showGeometry(); syncDomain();};
  ratio.onchange=()=>{ratio.value=String(clamp(+ratio.value || 1,.125,64)); syncDomain();};
  function rangeDisplace() {
    const el = $('geoDisplace'), min = String(sheet() ? 0 : geometryTargets.geoDisplace.min), v = +el.value;
    if (el.min===min) return;
    el.min = min;
    if (sheet()) inward = Math.min(0,v);
    el.value = String(sheet() ? Math.abs(v) : inward && v===-inward ? inward : v);
    geo.Displace = +el.value; $('geoDisplacev').textContent = el.value; fillRange(el);
  }
  // The Facing choices a shape has (src/orbit.ts); the others have only the first.
  const aims = () => geo.Shape===2 ? [0,1] : geo.Shape===5 ? [0,2] : geo.Shape===4 || geo.Shape===6 ? [0,1,2] : [0];
  function checkAim() {
    if (!geo.Shape || aims().includes(geo.Aim)) return;
    for (const id of ['geoAim','geoLookX','geoLookY']) { const el = $(id); el.value = '0'; el.dispatchEvent(new Event(id==='geoAim' ? 'change' : 'input',{bubbles:true})); }
  }
  function showGeometry() {
    rangeDisplace();
    gpuAvailable = wgActive();
    for (const o of $('geoAim').options) o.hidden = !aims().includes(+o.value);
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
      Knot: knot, Radius: knot, Turns: geo.Shape===4, BC: sheet(),
      Tilt: geo.Camera === 1, Distance: geo.Camera === 1, Aim: geo.Camera === 0 && aims().length>1, LookX: geo.Camera === 0, LookY: geo.Camera === 0, Lobes: tube, Depth: tube, Twists: tube };
    $('geoCamera').options[0].textContent = geo.Shape === 4 ? 'Follow strip' : geo.Shape === 5 ? 'Follow bottle' : 'Interior';
    for (const key of Object.keys(geo)) {
      if (key !== 'Shape') $('geo'+key).closest('.row').hidden = !enabled || visible[key] === false;
    }
    $('bgSec').hidden = !enabled;
    canvas.classList.toggle('draggable',enabled);
    const mirrors = (prm.material === 1 || prm.material === 2) && !(tube && geo.Camera === 0);   // see geometry.ts
    for (const [id, kinds] of [['bgPal', [1, 2, 3, 5, 6, 7]], ['bgLens', [2, 3, 4, 5, 6, 7]], ['bgColor', bg.pal ? [] : [1, 2, 3, 5, 6, 7]], ['bgColor2', bg.pal ? [] : [2, 3, 5, 6, 7]], ['bgAngle', [2]], ['bgSize', [4, 5, 6, 7]],
      ['bgSpeed', [5, 6, 7]], ['bgWaves', [7]], ['bgBlur', [4]], ['bgLight', [1, 2, 3, 4, 5, 6, 7]], ['bgReflect', mirrors ? [1, 2, 3, 4, 5, 6, 7] : []]] as [string, number[]][])
      $(id).closest('.row,.chk').hidden = !kinds.includes(bg.kind);
  }
  for (const key of Object.keys(geo)) {
    const el = $('geo'+key), out = $('geo'+key+'v');
    if ('geo'+key in geometryTargets) offsetSlot('geo'+key);
    const update = () => {
      geo[key] = +el.value;
      if (out) out.textContent = el.value + (key === 'Speed' ? '°/s' :
        ['Roll','Tilt','Fov','Travel','LookX','LookY'].includes(key) ? '°' : key === 'Distance' ? '×' : '');
      if (key === 'Shape' || key === 'Camera' || key==='BC') showGeometry();
      if (key === 'Shape') checkAim();
    };
    el.addEventListener('input', update); el.addEventListener('change', update); update();
    if (['Shape','Bend','Radius','Knot','Turns','Tiles','Across','BC'].includes(key)) el.addEventListener('change',syncDomain);
  }
  showGeometry();
  const bind = (id, key, fmt, parse = parseFloat) => {
    const el = $(id), out = $(id + 'v');
    slot(id, () => [st, key], parse);   // src/modulation.ts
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
  const signed = (v, unit) => (v ? (v > 0 ? '+' : '−') + Math.abs(Math.round(v)) + unit : 'off');
  bind('lnFb', 'fb', (v) => v.toFixed(2));
  bind('lnFbLen', 'fbLen', (v) => v.toFixed(1) + ' s');
  bind('lnFbRot', 'fbRot', (v) => signed(v, '°/s'));
  bind('lnFbZoom', 'fbZoom', (v) => signed(v, '%/s'));
  const two = (v) => v.toFixed(2), sign2 = (v) => (v ? (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2) : '0');
  bind('lnWarp', 'warp', two); bind('lnSplit', 'split', two); bind('lnEdge', 'edge', two); bind('lnEdgeFill', 'fill', two);
  bind('lnGradeBri', 'bri', sign2); bind('lnGradeCon', 'con', sign2); bind('lnGradeSat', 'sat', two); bind('lnGradeWarm', 'warm', sign2);
  const slotIn = (id: string, key: string, fmt, parse = parseFloat) => {
    const el = $(id), out = $(id + 'v');
    slot(id, () => [bg, key], parse);
    const set = () => { bg[key] = parse(el.value); out.textContent = fmt(bg[key]); };
    el.addEventListener('input', set); el.addEventListener('change', set); set();
  };
  slotIn('bgAngle', 'angle', (v) => Math.round(v) + '°');
  slotIn('bgSize', 'size', (v) => v.toFixed(2) + '×', (s) => 2 ** parseFloat(s));
  slotIn('bgBlur', 'blur', (v) => (v ? Math.round(100 * v) + '%' : 'off'));
  slotIn('bgLight', 'light', (v) => Math.round(100 * v) + '%');
  for (const [id, key] of [['bgColor', 'a'], ['bgColor2', 'b']]) {
    const el = $(id), set = () => { bg[key] = [1, 3, 5].map((i) => parseInt(el.value.slice(i, i + 2), 16) / 255); };
    el.addEventListener('input', set); el.addEventListener('change', set); set();
  }
  slotIn('bgSpeed', 'speed', (v) => v.toFixed(2) + '×');
  slotIn('bgWaves', 'waves', (v) => String(Math.round(v)));
  slotIn('bgReflect', 'reflect', (v) => (v ? Math.round(100 * v) + '%' : 'off'));
  $('bgPal').addEventListener('change', () => { bg.pal = $('bgPal').checked; showGeometry(); });
  bg.pal = $('bgPal').checked;
  $('bgLens').addEventListener('change', () => { bg.lens = $('bgLens').checked; });
  bg.lens = $('bgLens').checked;
  $('material').addEventListener('change', showGeometry);
  $('bgKind').addEventListener('change', () => { bg.kind = +$('bgKind').value; showGeometry(); });
  bg.kind = +$('bgKind').value; showGeometry();
  place();
  // src/render.ts: start the spin, the camera's travel and the background from 0, as a fresh page does
  function rewind() { st.phase = 0; phase = 0; tip = 0; bg.time = 0; orbit.reset(); trails.reset(); }
  // the frame ends here: modulated sliders get their base values back
  const applyFrame = (dt) => { try { apply(dt); } finally { hooks.mod?.restore(); } };
  // what src/drag.ts needs to turn a drag into slider moves; null: the picture is flat
  function camera() {
    if (!wgActive() || !geo.Shape) return null;
    return { shape: geo.Shape, exterior: geo.Camera===1, fov: geo.Fov*Math.PI/180, roll: rolled-tip, pitch: ahead()+geo.LookY*Math.PI/180 };
  }
  // The hand takes over the camera: where the view turns with the surface, change to free look without a jump. Returns
  // the new values of the look sliders (°), or null when nothing has to change.
  function takeOver() {
    if (geo.Aim===2 || !aims().includes(2) || !seen || seen.exterior || seen.shape!==geo.Shape) return null;
    const [x,y,roll] = freeLook(seen);
    return { x: x*180/Math.PI, y: y*180/Math.PI, start: () => { tip = roll; } };
  }
  return { st, on, apply: applyFrame, applyGL, rewind, place, camera, takeOver };
})();
