import './backdrop.ts';   // load order: the previous module first (see src/main.ts)
import { P, bindTex, canvas, gl, prog, setUniforms, tex, vao, velTex, wgActive, wgx } from './gpu.ts';
import { layout } from './stirgpu.ts';

// ---------------------------------------------------------------------------
// Picture effects: flow warp, color split, edge lines and color grading, in one pass between the lens and the
// feedback trails (src/lens.ts calls it), so they work in every mode and on the 3D surfaces, trails carry them, and
// the simulation never sees them. For an output pixel at p (centred, y up, in units of half the short edge):
//   warp    follow the flow back from p for a time s: dx/dt = −u(x), in 4 steps. The flow is laid over the screen at
//           the picture's zoom, and folded and turned as the lens folds and turns the picture, so a kaleidoscope
//           stays symmetric. The displacement is linear in u, so it grows and calms with the music.
//   split   red is read at p(1 + c) and blue at p(1 − c): none in the centre, most in the corners
//   edges   E = smoothstep(|∇S|), the Sobel gradient over the three channels, about 1.5 px wide at 1080p whatever the
//           size; picture ← picture·(1 − a(1 − fill)), then max with a·E in the picture's own hue, deepened
//   grade   ×2^b, contrast about a dark mid-tone (these pictures are mostly black), warmth, saturation about the luma
// Points off the screen read it mirrored, as in the lens. On WebGPU alpha is the share of a pixel that is picture
// (premultiplied), and it goes through the same steps, so something can be drawn behind a 3D shape afterwards.
// ---------------------------------------------------------------------------
export type Fx = { warp: number, split: number, edge: number, fill: number, grade: number[],   // brightness, contrast, saturation, warmth
  mir: number, n: number, rot: number, span: number[] };   // the lens's fold and turn (rad); flow tile per unit of p, and its uv at the centre
export const NEUTRAL = [0, 0, 1, 0];
const S_MAX = 1.5;      // flow time at full warp (the rms flow speed is about 1, the tile 2π wide)
const SPLIT_MAX = 0.04;

const FS = `#version 300 es
precision highp float;
uniform sampler2D uSrc, uVel; uniform vec2 uRes, uSpan; uniform vec4 uGrade; uniform int uMir;
uniform float uWarp, uSplit, uEdge, uFill, uN, uRot; out vec4 o;
vec2 flow(vec2 uv){ return texture(uVel, uv + 0.5/vec2(textureSize(uVel, 0))).xy; }
vec3 pic(vec2 p){ return textureLod(uSrc, 0.5 + p*0.5*min(uRes.x, uRes.y)/uRes, 0.0).rgb; }
vec2 rot(vec2 p, float a){ float c = cos(a), s = sin(a); return vec2(c*p.x - s*p.y, s*p.x + c*p.y); }
// the lens's fold is a reflection or a turn around each point: m takes a vector at p to one at the folded point
mat2 fold(vec2 p){
  mat2 m = mat2(1.0);
  if ((uMir == 1 || uMir == 3) && p.x > 0.0) m[0][0] = -1.0;
  if ((uMir == 2 || uMir == 3) && p.y < 0.0) m[1][1] = -1.0;
  if (uMir == 4) {
    float a = 6.2831853/uN, t = atan(p.y, p.x), f = mod(t, a) - 0.5*a, g = abs(f) - 0.25*a, s = f < 0.0 ? -1.0 : 1.0;
    vec2 q = vec2(cos(t), sin(t)), r = vec2(cos(g), sin(g));
    m = mat2(r*q.x - s*vec2(-r.y, r.x)*q.y, r*q.y + s*vec2(-r.y, r.x)*q.x);
  }
  float c = cos(uRot), s = sin(uRot);
  return mat2(c, s, -s, c)*m;
}
vec2 warped(vec2 p){
  if (uWarp == 0.0) return p;
  mat2 m = fold(p); vec2 q = m*p, x = q;
  for (int i = 0; i < 4; ++i) x -= 0.25*uWarp/uSpan.x*flow(uSpan.y + x*uSpan.x);
  return p + transpose(m)*(x - q);
}
vec3 look(vec2 p){
  vec3 c = pic(p);
  if (uEdge == 0.0) return c;
  float e = 2.0*max(1.0, min(uRes.x, uRes.y)/720.0)/min(uRes.x, uRes.y);
  vec3 a = pic(p + e*vec2(-1, -1)), b = pic(p + e*vec2(1, -1)), d = pic(p + e*vec2(-1, 1)), f = pic(p + e*vec2(1, 1));
  vec3 l = pic(p + e*vec2(-1, 0)), r = pic(p + e*vec2(1, 0)), u = pic(p + e*vec2(0, 1)), w = pic(p + e*vec2(0, -1));
  vec3 gx = b + 2.0*r + f - a - 2.0*l - d, gy = d + 2.0*u + f - a - 2.0*w - b;
  vec3 hue = max(c, max(max(l, r), max(u, w))); hue /= max(max(hue.r, max(hue.g, hue.b)), 1e-3);
  float g = 0.25*sqrt(dot(gx, gx) + dot(gy, gy));
  return max(c*(1.0 - uEdge*(1.0 - uFill)), uEdge*smoothstep(0.08, 0.45, g)*hue*hue);
}
void main(){
  vec2 p = warped((gl_FragCoord.xy - 0.5*uRes)*2.0/min(uRes.x, uRes.y));
  vec3 c = look(p);
  if (uSplit != 0.0) c = vec3(look(p*(1.0 + uSplit)).r, c.g, look(p*(1.0 - uSplit)).b);
  c = max((c*exp2(uGrade.x) - 0.3)*exp2(uGrade.y) + 0.3, 0.0)*exp2(uGrade.w*vec3(0.5, 0, -0.5));
  c = mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, uGrade.z);
  o = vec4(clamp(c, 0.0, 1.0), 1.0);
}`;
const U = layout([['uRes', 'v2'], ['uSpan', 'v2'], ['uGrade', 'v4'], ['uMir', 'i'], ['uWarp', 'f'], ['uSplit', 'f'], ['uEdge', 'f'],
  ['uFill', 'f'], ['uN', 'f'], ['uRot', 'f'], ['uNX', 'i'], ['uNY', 'i']]);
const WGSL = U.wgsl + `
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(3) var<storage, read> vel: array<vec4f>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u)*4.0-1.0, f32(i >> 1u)*4.0-1.0, 0.0, 1.0);
}
fn node(i: vec2i) -> vec2f { let n = vec2i(u.uNX, u.uNY); let q = ((i % n) + n) % n; return vel[q.y*n.x + q.x].xy; }
fn flow(uv: vec2f) -> vec2f {
  let t = uv*vec2f(f32(u.uNX), f32(u.uNY)); let i = vec2i(floor(t)); let f = fract(t);
  return mix(mix(node(i), node(i+vec2i(1,0)), f.x), mix(node(i+vec2i(0,1)), node(i+vec2i(1,1)), f.x), f.y);
}
fn pic(p: vec2f) -> vec4f { return textureSampleLevel(src, linear, 0.5 + p*vec2f(0.5,-0.5)*min(u.uRes.x, u.uRes.y)/u.uRes, 0.0); }
fn fold(p: vec2f) -> mat2x2f {
  var a = vec2f(1,0); var b = vec2f(0,1);
  if ((u.uMir == 1 || u.uMir == 3) && p.x > 0.0) { a.x = -1.0; }
  if ((u.uMir == 2 || u.uMir == 3) && p.y < 0.0) { b.y = -1.0; }
  if (u.uMir == 4 && dot(p, p) > 0.0) {
    let k = 6.2831853/u.uN; let t = atan2(p.y, p.x); let f = fract(t/k)*k - 0.5*k; let g = abs(f) - 0.25*k;
    let s = select(1.0, -1.0, f < 0.0); let q = vec2f(cos(t), sin(t)); let r = vec2f(cos(g), sin(g)); let n = s*vec2f(-r.y, r.x);
    a = r*q.x - n*q.y; b = r*q.y + n*q.x;
  }
  let c = cos(u.uRot); let s = sin(u.uRot);
  return mat2x2f(vec2f(c, s), vec2f(-s, c))*mat2x2f(a, b);
}
fn warped(p: vec2f) -> vec2f {
  if (u.uWarp == 0.0) { return p; }
  let m = fold(p); let q = m*p; var x = q;
  for (var i = 0; i < 4; i++) { x -= 0.25*u.uWarp/u.uSpan.x*flow(u.uSpan.y + x*u.uSpan.x); }
  return p + transpose(m)*(x - q);
}
fn look(p: vec2f) -> vec4f {
  let c = pic(p);
  if (u.uEdge == 0.0) { return c; }
  let e = 2.0*max(1.0, min(u.uRes.x, u.uRes.y)/720.0)/min(u.uRes.x, u.uRes.y);
  let a = pic(p + e*vec2f(-1,-1)); let b = pic(p + e*vec2f(1,-1)); let d = pic(p + e*vec2f(-1,1)); let f = pic(p + e*vec2f(1,1));
  let l = pic(p + e*vec2f(-1,0)); let r = pic(p + e*vec2f(1,0)); let up = pic(p + e*vec2f(0,1)); let w = pic(p + e*vec2f(0,-1));
  let gx = (b + 2.0*r + f - a - 2.0*l - d).rgb; let gy = (d + 2.0*up + f - a - 2.0*w - b).rgb;
  var hue = max(c, max(max(l, r), max(up, w))).rgb; hue /= max(max(hue.x, max(hue.y, hue.z)), 1e-3);
  let g = 0.25*sqrt(dot(gx, gx) + dot(gy, gy));
  let line = u.uEdge*smoothstep(0.08, 0.45, g);
  return max(vec4f(c.rgb*(1.0 - u.uEdge*(1.0 - u.uFill)), c.a), line*vec4f(hue*hue, 1));
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = warped((pos.xy - 0.5*u.uRes)*vec2f(2,-2)/min(u.uRes.x, u.uRes.y));
  let s = look(p); var c = s.rgb; var alpha = s.a;
  if (u.uSplit != 0.0) { let r = look(p*(1.0 + u.uSplit)); let b = look(p*(1.0 - u.uSplit)); c = vec3f(r.x, c.y, b.z); alpha = max(alpha, max(r.a, b.a)); }
  c /= max(alpha, 1e-3);
  c = max((c*exp2(u.uGrade.x) - 0.3)*exp2(u.uGrade.y) + 0.3, vec3f(0))*exp2(u.uGrade.w*vec3f(0.5, 0, -0.5));
  c = mix(vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722))), c, u.uGrade.z);
  return vec4f(clamp(c, vec3f(0), vec3f(1))*alpha, alpha);
}`;

export const fx = (() => {
  const params = (f: Fx, res: number[]) => ({ uRes: res, uSpan: f.span, uGrade: f.grade, uMir: f.mir, uWarp: f.warp * S_MAX / (2 * Math.PI),
    uSplit: f.split * SPLIT_MAX, uEdge: f.edge, uFill: f.fill, uN: f.n, uRot: f.rot });

  // ---- WebGPU: the lens draws into scene(), then apply() puts the result in `target`, or on the canvas ----
  let G: any = null;
  function scene(st, w: number, h: number): GPUTextureView {
    if (G?.st !== st || G.w !== w || G.h !== h) {
      if (G?.st === st) G.tex.destroy();
      const t = st.dev.createTexture({ label: 'picture effects', size: [w, h], format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      const kept = G?.st === st ? G : { pipes: new Map(), module: st.dev.createShaderModule({ label: 'picture effects', code: WGSL }),
        sampler: st.dev.createSampler({ addressModeU: 'mirror-repeat', addressModeV: 'mirror-repeat', magFilter: 'linear', minFilter: 'linear' }) };
      G = { ...kept, st, w, h, tex: t, view: t.createView() };
    }
    return G.view;
  }
  function applyGPU(f: Fx, target?: GPUTextureView) {
    const { st, module, pipes } = G, gf = wgx.gf, format = target ? 'rgba8unorm' : st.format;
    if (!pipes.has(format)) pipes.set(format, st.dev.createRenderPipeline({ layout: 'auto', vertex: { module },
      fragment: { module, targets: [{ format }] } }));
    const pipe = pipes.get(format), offset = st.uni(U, params(f, [G.w, G.h]), { uNX: gf.ox, uNY: gf.oy });
    const rp = st.encoder().beginRenderPass({ colorAttachments: [{ view: target || st.ctx.getCurrentTexture().createView(),
      loadOp: 'clear', clearValue: [0, 0, 0, 1], storeOp: 'store' }] });
    rp.setPipeline(pipe);
    rp.setBindGroup(0, st.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: st.arena, offset, size: U.size } }, { binding: 1, resource: G.view },
      { binding: 2, resource: G.sampler }, { binding: 3, resource: { buffer: gf.outBuf } }] }));
    rp.draw(3); rp.end();
    st.flush();
  }
  // ---- WebGL2: the canvas is copied, then redrawn ----
  let L: any = null;
  function applyGL(f: Fx) {
    const W = canvas.width, H = canvas.height;
    if (L?.P !== P || L.w !== W || L.h !== H) {   // P changes when a context loss rebuilds everything
      if (L?.P === P) { gl.deleteTexture(L.t); gl.deleteFramebuffer(L.f); }
      const t = tex(W, H, gl.RGBA8, gl.UNSIGNED_BYTE, gl.LINEAR), b = gl.createFramebuffer();
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.MIRRORED_REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.MIRRORED_REPEAT);
      gl.bindFramebuffer(gl.FRAMEBUFFER, b); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      L = { P, w: W, h: H, t, f: b, pr: L?.P === P ? L.pr : prog(FS) };
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, L.f);
    gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H);
    gl.useProgram(L.pr.p); gl.bindVertexArray(vao); bindTex(0, L.t, L.pr.u.uSrc); bindTex(1, velTex, L.pr.u.uVel);
    setUniforms(L.pr, params(f, [W, H])); gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  return { scene, apply(f: Fx, target?: GPUTextureView) { if (wgActive()) applyGPU(f, target); else applyGL(f); } };
})();
