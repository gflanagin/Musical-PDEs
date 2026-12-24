import './trails.ts';   // load order: the previous module first (see src/main.ts)
import { wgActive, wgx } from './gpu.ts';
import { surfaceLight } from './geometry.ts';
import { layout, lensMap, lensFields } from './stirgpu.ts';

// ---------------------------------------------------------------------------
// Background behind a 3D surface (WebGPU). The surface is drawn premultiplied, with alpha 1 on the shape, 0 beside
// it, and between where the inside view fades into the distance. The lens and the trails keep that alpha, and this
// last pass puts the background B under the result F:   F + (1 − α) B.
// So trails lie over the background as they do over the shape, and never pick it up. B follows the lens (mirrors,
// twist, bulge, rotation) and the camera's roll. It is a color, two colors blended along a direction or outwards from
// the centre, or the live picture itself: the flat, repeating chart from the surface's G-buffer, lit as the flat view.
// ---------------------------------------------------------------------------
export type Backdrop = {
  kind: number,                        // 1 color, 2 gradient, 3 radial gradient, 4 live picture
  a: number[], b: number[],            // the two colors, 0…1
  angle: number, light: number,        // gradient direction (rad, clockwise from downwards); brightness
  size: number, blur: number,          // live picture: short side of its chart and blur radius σ, in short screen edges
};

const U = layout([...lensFields, ['uRoll', 'f'], ['uKind', 'i'], ['uA', 'v3'], ['uB', 'v3'], ['uAngle', 'f'], ['uLight', 'f'],
  ['uTile', 'v2'], ['uBlur', 'f'], ['uMaterial', 'i'], ['uSun', 'f']]);
const WGSL = U.wgsl + lensMap + surfaceLight + `
@group(0) @binding(1) var layer: texture_2d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(3) var picture: texture_2d<f32>;   // the G-buffer (GOut in src/stirgpu.ts)
@group(0) @binding(4) var palette: texture_2d<f32>;
@group(0) @binding(5) var slopes: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u)*4.0-1.0, f32(i >> 1u)*4.0-1.0, 0.0, 1.0);
}
struct Cell { rest: vec4f, paint: vec4f, slope: vec4f }
fn cell(uv: vec2f, lod: f32) -> Cell {
  return Cell(textureSampleLevel(picture,linear,uv,lod),textureSampleLevel(palette,linear,uv,lod),textureSampleLevel(slopes,linear,uv,lod));
}
fn blend(a: Cell, b: Cell, t: f32) -> Cell { return Cell(mix(a.rest,b.rest,t),mix(a.paint,b.paint,t),mix(a.slope,b.slope,t)); }
// One mip level through a cubic B-spline (4 bilinear taps), so a blurred picture has no visible texels.
fn soft(uv: vec2f, level: i32) -> Cell {
  let dims = vec2f(textureDimensions(picture,level));
  let st = uv*dims-0.5; let i = floor(st); let f = st-i;
  let w0 = (1.0-f)*(1.0-f)*(1.0-f)/6.0;
  let w1 = (4.0-6.0*f*f+3.0*f*f*f)/6.0;
  let w3 = f*f*f/6.0;
  let g = 1.0-w0-w1;
  let a = (i-0.5+w1/(w0+w1))/dims; let b = (i+1.5+w3/g)/dims; let l = f32(level);
  return blend(blend(cell(a,l),cell(vec2f(b.x,a.y),l),g.x),blend(cell(vec2f(a.x,b.y),l),cell(b,l),g.x),g.y);
}
fn live(q: vec2f) -> vec3f {
  let uv = 0.5+q*vec2f(1,-1)/u.uTile;
  let texel = u.uTile/vec2f(textureDimensions(picture));   // on the screen, in short edges
  let top = f32(textureNumLevels(picture)-1);
  // Plain mipmapping, or the level where the spline (σ about 0.65 texels) blurs by uBlur.
  let sharp = clamp(-log2(min(texel.x,texel.y)*min(u.uRes.x,u.uRes.y)),0.0,top);
  let lod = clamp(log2(max(u.uBlur,1e-6)/(0.65*sqrt(texel.x*texel.y))),0.0,top);
  var g = cell(uv,sharp);
  if (u.uBlur>0.0 && lod>=sharp) {
    let l = floor(lod);
    g = blend(soft(uv,i32(l)),soft(uv,i32(min(l+1.0,top))),lod-l);
  }
  // As the flat view is lit. The slopes are per picture texel (see the surface's fs), and v points down.
  let k = sqrt(texel.y/texel.x);
  let N = normalize(vec3f(-g.slope.x*k,g.slope.y/k,1.0));
  let L = normalize(vec3f(rot(vec2f(-0.45,0.55),u.uSun),0.75));
  let col = g.rest.rgb+g.paint.a*lightSurface(g.paint.rgb,g.slope.w,N,vec3f(0,0,1),L,g.slope.z,u.uMaterial);
  return 0.5*pow(max(col,vec3f(0)),vec3f(0.9));   // half as bright as on the shape, which should stand out
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let F = textureLoad(layer,vec2i(pos.xy),0);
  if (F.a>=1.0) { return vec4f(F.rgb,1); }
  let edge = 0.5*u.uRes/min(u.uRes.x,u.uRes.y);            // half the screen, in short edges
  let q = 0.5*rot(lensPoint(pos.xy),u.uRot-u.uRoll);
  var B = u.uA;
  if (u.uKind==2) {
    let d = vec2f(-sin(u.uAngle),-cos(u.uAngle));
    B = mix(u.uA,u.uB,clamp(0.5+0.5*dot(q,d)/dot(edge,abs(d)),0.0,1.0));
  } else if (u.uKind==3) { B = mix(u.uA,u.uB,smoothstep(0.0,1.0,length(q)/length(edge))); }
  else if (u.uKind==4) { B = live(q); }
  B *= u.uLight;
  // Dark gradients would show steps of 1/255: a fixed pattern of half a step hides them.
  if (u.uKind==2 || u.uKind==3) { B += (fract(52.9829189*fract(dot(floor(pos.xy),vec2f(0.06711056,0.00583715))))-0.5)/255.0; }
  return vec4f(F.rgb+(1.0-F.a)*B,1);
}`;

export const backdrop = (() => {
  let G: any = null;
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
  // `lens`: the lens pass's parameters, `roll`: the camera's (rad)
  function draw(back: Backdrop, lens, roll: number) {
    if (!wgActive()) return;
    const st = wgx.st, chart = st.chart();
    if (!G.pipe) {
      const module = st.dev.createShaderModule({ label: 'background', code: WGSL });
      G.pipe = st.dev.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: st.format }] } });
    }
    const offset = st.uni(U, { ...lens, uRoll: roll, uKind: back.kind, uA: back.a, uB: back.b, uAngle: back.angle, uLight: back.light,
      uTile: chart.tile.map((x) => x * back.size), uBlur: back.blur, uMaterial: st.look.uMaterial || 0, uSun: st.look.uAngle || 0 });
    const rp = st.encoder().beginRenderPass({ colorAttachments: [{ view: st.ctx.getCurrentTexture().createView(),
      loadOp: 'clear', clearValue: [0, 0, 0, 1], storeOp: 'store' }] });
    rp.setPipeline(G.pipe);
    rp.setBindGroup(0, st.dev.createBindGroup({ layout: G.pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: st.arena, offset, size: U.size } }, { binding: 1, resource: G.view }, { binding: 2, resource: chart.sampler },
      ...st.gbuf.tex.map((t, i) => ({ binding: 3 + i, resource: t.createView() }))] }));
    rp.draw(3); rp.end();
    st.flush();
  }
  return { layer, draw };
})();
