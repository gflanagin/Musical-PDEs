import './rec.ts';   // load order: the previous module first (see src/main.ts)
import { P, bindTex, canvas, gl, prog, setUniforms, tex, vao, wgActive, wgx } from './gpu.ts';
import { layout } from './stirgpu.ts';

// ---------------------------------------------------------------------------
// Feedback trails: older frames stay behind the live picture, turning, growing and fading. It runs after the
// lens (src/lens.ts calls it) on the finished picture S, so it works in every mode and on the 3D surfaces, and
// the simulation never sees it. With p centred on the screen, a history picture H is kept:
//   H(p) ← max(S(p), k·H(e^{−g dt} R(ω dt) p)),  k = 0.1^{dt/T}      shown: max(S, a·H)
// (a: amount, T: seconds until a trail is down to a tenth, ω: turn, g: growth rate). max, not a sum: a picture
// that stands still keeps its brightness however long the trails are. All rates are per second, so a render at
// another frame rate or size gives the same trails. Points off the screen read it mirrored, as in the lens.
// Alpha takes part in the same way: over a background (src/backdrop.ts) a trail covers as the shape did, then fades.
// ---------------------------------------------------------------------------
export type Trails = { mix: number, len: number, turn: number, grow: number };   // a, T (s), ω (rad/s), g (1/s)

const FS = `#version 300 es
precision highp float;
uniform sampler2D uSrc, uOld; uniform vec2 uRes, uTurn; uniform float uKeep; out vec4 o;
void main(){
  vec2 p = gl_FragCoord.xy - 0.5*uRes;
  p = vec2(uTurn.x*p.x - uTurn.y*p.y, uTurn.y*p.x + uTurn.x*p.y);
  o = vec4(max(texelFetch(uSrc, ivec2(gl_FragCoord.xy), 0).rgb, uKeep*textureLod(uOld, 0.5 + p/uRes, 0.0).rgb), 1.0);
}`;
const U = layout([['uRes', 'v2'], ['uTurn', 'v2'], ['uKeep', 'f']]);
const WGSL = U.wgsl + `
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var old: texture_2d<f32>;
@group(0) @binding(3) var linear: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u)*4.0-1.0, f32(i >> 1u)*4.0-1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = (pos.xy-0.5*u.uRes)*vec2f(1,-1);
  let q = vec2f(u.uTurn.x*p.x-u.uTurn.y*p.y, u.uTurn.y*p.x+u.uTurn.x*p.y);
  let back = textureSampleLevel(old, linear, 0.5+q*vec2f(1,-1)/u.uRes, 0.0);
  return max(textureLoad(src, vec2i(pos.xy), 0), u.uKeep*back);
}`;

export const trails = (() => {
  let fresh = true;                       // the history is not from the previous frame: start it from the picture
  const step = (t: Trails, dt: number, res: number[]) => {
    const s = Math.exp(-t.grow * dt), a = t.turn * dt;
    return { uRes: res, uTurn: [s * Math.cos(a), s * Math.sin(a)], uKeep: fresh ? 0 : Math.pow(0.1, dt / t.len) };
  };
  const show = (t: Trails, res: number[]) => ({ uRes: res, uTurn: [1, 0], uKeep: t.mix });

  // ---- WebGPU: the lens draws into scene(), then apply() puts the result on the canvas ----
  let G: any = null;
  function scene(st, w: number, h: number): GPUTextureView {
    if (G?.st !== st || G.w !== w || G.h !== h) {
      if (G?.st === st) for (const t of G.tex) t.destroy();
      const make = (format: GPUTextureFormat) => st.dev.createTexture({ label: 'feedback trails', size: [w, h], format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      const all = [make('rgba8unorm'), make('rgba16float'), make('rgba16float')];
      G = { st, w, h, tex: all, view: all.map((t) => t.createView()), cur: 1, pipes: new Map(),
        module: st.dev.createShaderModule({ label: 'feedback trails', code: WGSL }),
        sampler: st.dev.createSampler({ addressModeU: 'mirror-repeat', addressModeV: 'mirror-repeat', magFilter: 'linear', minFilter: 'linear' }) };
      fresh = true;
    }
    return G.view[0];
  }
  function drawGPU(params, old: GPUTextureView, out: GPUTextureView, format: GPUTextureFormat) {
    const { st, module, pipes } = G;
    if (!pipes.has(format)) pipes.set(format, st.dev.createRenderPipeline({ layout: 'auto', vertex: { module },
      fragment: { module, targets: [{ format }] } }));
    const pipe = pipes.get(format), offset = st.uni(U, params);
    const rp = st.encoder().beginRenderPass({ colorAttachments: [{ view: out, loadOp: 'clear', clearValue: [0, 0, 0, 1], storeOp: 'store' }] });
    rp.setPipeline(pipe);
    rp.setBindGroup(0, st.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: st.arena, offset, size: U.size } }, { binding: 1, resource: G.view[0] },
      { binding: 2, resource: old }, { binding: 3, resource: G.sampler }] }));
    rp.draw(3); rp.end();
  }
  // ---- WebGL2: the canvas is copied, then redrawn ----
  let L: any = null;
  function applyGL(t: Trails, dt: number) {
    const W = canvas.width, H = canvas.height;
    if (L?.P !== P || L.w !== W || L.h !== H) {   // P changes when a context loss rebuilds everything
      if (L?.P === P) for (const x of L.buf) { gl.deleteTexture(x.t); gl.deleteFramebuffer(x.f); }
      const make = (fmt: number, type: number) => {
        const t = tex(W, H, fmt, type, gl.LINEAR), f = gl.createFramebuffer();
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.MIRRORED_REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.MIRRORED_REPEAT);
        gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
        return { t, f };
      };
      L = { P, w: W, h: H, pr: L?.P === P ? L.pr : prog(FS), cur: 1,
        buf: [make(gl.RGBA8, gl.UNSIGNED_BYTE), make(gl.RGBA16F, gl.HALF_FLOAT), make(gl.RGBA16F, gl.HALF_FLOAT)] };
      fresh = true;
    }
    const { buf, pr } = L, next = 3 - L.cur;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, buf[0].f);
    gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.useProgram(pr.p); gl.bindVertexArray(vao); gl.viewport(0, 0, W, H);
    bindTex(0, buf[0].t, pr.u.uSrc);
    const draw = (params, old, out) => { gl.bindFramebuffer(gl.FRAMEBUFFER, out); bindTex(1, old, pr.u.uOld); setUniforms(pr, params); gl.drawArrays(gl.TRIANGLES, 0, 3); };
    draw(step(t, dt, [W, H]), buf[L.cur].t, buf[next].f);
    draw(show(t, [W, H]), buf[next].t, null);
    L.cur = next;
  }
  // out (WebGPU): an rgba8unorm view to draw into instead of the canvas
  function apply(t: Trails, dt: number, out?: GPUTextureView) {
    if (wgActive()) {
      const st = wgx.st, res = [G.w, G.h], next = 3 - G.cur;
      drawGPU(step(t, dt, res), G.view[G.cur], G.view[next], 'rgba16float');
      drawGPU(show(t, res), G.view[next], out || st.ctx.getCurrentTexture().createView(), out ? 'rgba8unorm' : st.format);
      G.cur = next;
      st.flush();
    } else applyGL(t, dt);
    fresh = false;
  }
  return { scene, apply, reset() { fresh = true; } };
})();
