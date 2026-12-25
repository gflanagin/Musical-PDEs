import './trails.ts';   // load order: the previous module first (see src/main.ts)
import { wgActive, wgx } from './gpu.ts';
import { surfaceLight } from './geometry.ts';
import { BACK, layout, lensMap, lensFields } from './stirgpu.ts';
import { RAYS, RAY_MARGIN, causticShader, scenery } from './scenery.ts';

// ---------------------------------------------------------------------------
// Background behind a 3D surface (WebGPU). The surface is drawn premultiplied, with alpha 1 on the shape, 0 beside
// it, and between where the inside view fades into the distance. The lens and the trails keep that alpha, and this
// last pass puts the background B under the result F:   F + (1 − α) B.
// So trails lie over the background as they do over the shape, and never pick it up. B follows the lens's mirrors,
// and its other effects and the camera's roll if asked to (behind() in src/lens.ts). What B can be is in src/scenery.ts.
// ---------------------------------------------------------------------------
export type Backdrop = {
  kind: number,                        // 1 color, 2 gradient, 3 radial gradient, 4 live picture, 5 deep space, 6 caustics, 7 waves
  a: number[], b: number[],            // the two colors, 0…1
  angle: number, light: number,        // gradient direction (rad, clockwise from downwards); brightness
  size: number, blur: number,          // scale; blur radius σ of the live picture in short screen edges
  time: number, waves: number,         // own clock (s); number of plane waves
  turn: number, shift: number[],       // where the camera has turned to (src/orbit.ts)
  reflect: number,                     // share of the background in the light on Liquid chrome and Obsidian
};

const U = layout([...lensFields, ['uRoll', 'f']]);
const WGSL = U.wgsl + BACK.wgsl + lensMap + surfaceLight + `
@group(0) @binding(1) var picture: texture_2d<f32>;   // the G-buffer (GOut in src/stirgpu.ts)
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(4) var palette: texture_2d<f32>;
@group(0) @binding(5) var slopes: texture_2d<f32>;
@group(0) @binding(10) var layer: texture_2d<f32>;
` + scenery + `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u)*4.0-1.0, f32(i >> 1u)*4.0-1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let F = textureLoad(layer,vec2i(pos.xy),0);
  if (F.a>=1.0) { return vec4f(F.rgb,1); }
  var B = scenery(0.5*rot(lensPoint(pos.xy),u.uRot-u.uRoll),back.pixel);
  // Dark gradients would show steps of 1/255: a fixed pattern of half a step hides them.
  if (back.kind!=1 && back.kind!=4) { B += (fract(52.9829189*fract(dot(floor(pos.xy),vec2f(0.06711056,0.00583715))))-0.5)/255.0; }
  return vec4f(F.rgb+(1.0-F.a)*B,1);
}`;
const SEA = layout([['time', 'f'], ['side', 'f']]);
const SIDE = 1024, LEVELS = 6;

export const backdrop = (() => {
  let G: any = null, C: any = null;
  // The texture that the lens (or the trails) draws into instead of the canvas.
  function layer(st, w: number, h: number): GPUTextureView {
    if (G?.st !== st || G.w !== w || G.h !== h) {
      if (G?.st === st) G.tex.destroy();
      const tex = st.dev.createTexture({ label: 'surface over background', size: [w, h], format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      G = { st, w, h, tex, view: tex.createView(), pipe: G?.st === st ? G.pipe : null };
    }
    return G.view;
  }
  // The light on the pool's floor, one repeating tile with mip levels.
  function caustics(st, time: number): GPUTextureView {
    if (C?.st !== st) {
      const module = st.dev.createShaderModule({ label: 'caustics', code: SEA.wgsl + causticShader });
      const tex = st.dev.createTexture({ label: 'caustics', size: [SIDE, SIDE], mipLevelCount: LEVELS, format: 'r16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      const add: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one' };
      C = { st, view: tex.createView(), levels: Array.from({ length: LEVELS }, (_, i) => tex.createView({ baseMipLevel: i, mipLevelCount: 1 })),
        pipe: st.dev.createRenderPipeline({ layout: 'auto', vertex: { module }, primitive: { topology: 'triangle-strip' },
          fragment: { module, targets: [{ format: 'r16float', blend: { color: add, alpha: add } }] } }) };
    }
    const n = Math.ceil(RAYS * (1 + 2 * RAY_MARGIN)), offset = st.uni(SEA, { time, side: SIDE });
    const rp = st.encoder().beginRenderPass({ colorAttachments: [{ view: C.levels[0], loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }] });
    rp.setPipeline(C.pipe);
    rp.setBindGroup(0, st.dev.createBindGroup({ layout: C.pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: st.arena, offset, size: SEA.size } }] }));
    rp.draw(2 * (n + 1), n); rp.end();
    for (let i = 1; i < LEVELS; i++) st.screenPass(C.levels[i - 1], C.levels[i], 'r16float');
    return C.view;
  }
  // Before the lens: what both passes need (st.back, see StirGPU.backEntries).
  function prepare(st, b: Backdrop, w: number, h: number) {
    const short = Math.min(w, h);
    st.back = { ...b, tile: st.chartTile().map((x) => x * b.size), edge: [w / short / 2, h / short / 2], pixel: 1 / short,
      material: st.look.uMaterial || 0, sun: st.look.uAngle || 0, caustic: b.kind === 6 ? caustics(st, b.time) : null };
  }
  // `lens`: the lens pass's parameters, `roll`: the camera's (rad)
  function draw(lens, roll: number) {
    if (!wgActive()) return;
    const st = wgx.st;
    if (!G.pipe) {
      const module = st.dev.createShaderModule({ label: 'background', code: WGSL });
      G.pipe = st.dev.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: st.format }] } });
    }
    const offset = st.uni(U, { ...lens, uRoll: roll }), views = st.gbuf.tex.map((t) => t.createView());
    const rp = st.encoder().beginRenderPass({ colorAttachments: [{ view: st.ctx.getCurrentTexture().createView(),
      loadOp: 'clear', clearValue: [0, 0, 0, 1], storeOp: 'store' }] });
    rp.setPipeline(G.pipe);
    rp.setBindGroup(0, st.dev.createBindGroup({ layout: G.pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: st.arena, offset, size: U.size } }, { binding: 1, resource: views[0] }, { binding: 2, resource: st.chartSampler },
      { binding: 4, resource: views[1] }, { binding: 5, resource: views[2] }, { binding: 10, resource: G.view }, ...st.backEntries()] }));
    rp.draw(3); rp.end();
    st.flush();
  }
  return { layer, prepare, draw };
})();
