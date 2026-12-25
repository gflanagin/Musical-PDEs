// WGSL of the backgrounds behind a 3D surface: scenery(q, w) is the color at the point q of the background plane
// (short screen edges from the centre, y up), averaged over about w. Two passes use it: src/backdrop.ts draws the plane,
// and the surface shader (src/geometry.ts) reads the reflections of the mirror-like materials from it.
// Kinds 4 to 7 also turn with the camera (back.turn and back.shift, from src/orbit.ts). Colors and gradients belong to the screen.
// The pictures that move do so by themselves, as functions of back.time; only the live pattern (kind 4) is the simulation.
//   5 deep space      stars in three layers that drift at different speeds, over a domain-warped fractal noise
//   6 water caustics  light refracted by a wavy surface, traced as a mesh of rays into `caustic` (CAUSTICS below)
//   7 waves           ψ = Σⱼ cos(k eⱼ·q + φⱼ(t)) / n over n directions evenly spread on a half circle. Every wave has the same k,
//                     so at any moment Δψ + k²ψ = 0. n = 2 and 3 repeat (squares, hexagons), the others up to 9 never do.
export const sceneryFields: [string, string][] = [['kind', 'i'], ['material', 'i'], ['sun', 'f'], ['light', 'f'], ['a', 'v3'], ['b', 'v3'],
  ['angle', 'f'], ['size', 'f'], ['tile', 'v2'], ['edge', 'v2'], ['blur', 'f'], ['time', 'f'], ['waves', 'f'], ['reflect', 'f'], ['pixel', 'f'], ['turn', 'f'], ['shift', 'v2']];
// The including shader declares the G-buffer textures picture, palette and slopes, the sampler linear, and lightSurface.
export const scenery = `
@group(0) @binding(8) var caustic: texture_2d<f32>;
@group(0) @binding(9) var wrap: sampler;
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
fn livePattern(q: vec2f, w: f32) -> vec3f {
  let uv = 0.5+q*vec2f(1,-1)/back.tile;
  let texel = back.tile/vec2f(textureDimensions(picture));   // on the screen, in short edges
  let top = f32(textureNumLevels(picture)-1);
  // Plain mipmapping, or the level where the spline (σ about 0.65 texels) blurs by back.blur.
  let sharp = clamp(log2(w/min(texel.x,texel.y)),0.0,top);
  let lod = clamp(log2(max(back.blur,1e-6)/(0.65*sqrt(texel.x*texel.y))),0.0,top);
  var g = cell(uv,sharp);
  if (back.blur>0.0 && lod>=sharp) {
    let l = floor(lod);
    g = blend(soft(uv,i32(l)),soft(uv,i32(min(l+1.0,top))),lod-l);
  }
  // As the flat view is lit. The slopes are per picture texel (see the surface's fs), and v points down.
  let k = sqrt(texel.y/texel.x);
  let N = normalize(vec3f(-g.slope.x*k,g.slope.y/k,1.0));
  let c = cos(back.sun+back.turn); let s = sin(back.sun+back.turn);      // the light stays with the screen
  let L = normalize(vec3f(-0.45*c-0.55*s,-0.45*s+0.55*c,0.75));
  let col = g.rest.rgb+g.paint.a*lightSurface(g.paint.rgb,g.slope.w,N,vec3f(0,0,1),L,g.slope.z,back.material);
  return 0.5*pow(max(col,vec3f(0)),vec3f(0.9));   // half as bright as on the shape, which should stand out
}

fn hash3(c: vec2f, salt: u32) -> vec3f {   // PCG-3D (Jarzynski and Olano)
  var v = vec3u(bitcast<vec2u>(vec2i(c)),salt)*1664525u+1013904223u;
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
  v ^= v>>vec3u(16u);
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
  return vec3f(v>>vec3u(8u))/16777216.0;
}
fn noise(p: vec2f, salt: u32) -> f32 {
  let i = floor(p); let f = p-i; let s = f*f*f*(f*(f*6.0-15.0)+10.0);
  return mix(mix(hash3(i,salt).x,hash3(i+vec2f(1,0),salt).x,s.x),mix(hash3(i+vec2f(0,1),salt).x,hash3(i+vec2f(1,1),salt).x,s.x),s.y);
}
fn fractal(p0: vec2f, salt: u32) -> f32 {
  var p = p0; var sum = 0.0; var a = 0.5;
  for (var k = 0u; k<5u; k++) { sum += a*noise(p,salt+k); p = vec2f(1.6*p.x-1.2*p.y,1.2*p.x+1.6*p.y); a *= 0.5; }
  return sum/0.96875;
}
fn deepSpace(q0: vec2f, w0: f32) -> vec3f {
  let t = back.time; let q = q0/back.size; let w = w0/back.size;
  let drift = t*vec2f(0.0060,0.0022);
  let p = 1.7*(q+drift);
  let fold = vec2f(fractal(p+vec2f(0,0.010*t),1u),fractal(p+vec2f(5.2,1.3-0.008*t),11u));
  let gas = fractal(p+2.6*(fold-0.5),21u);
  let dust = smoothstep(0.35,0.75,fractal(2.3*p+3.0*(fold.yx-0.5),31u));
  let cloud = smoothstep(0.40,0.82,gas);
  var col = 0.45*back.b+back.a*(1.5*cloud*(1.0-0.65*dust))+(0.35*back.a+vec3f(0.14))*pow(cloud,3.0);
  for (var k = 0u; k<3u; k++) {
    let n = 5.0*pow(1.9,f32(k));
    let s = (q+drift*(3.0-f32(k)))*n; let c = floor(s);
    let h = hash3(c,41u+k); let g = hash3(c,51u+k);
    let mag = pow(h.z,5.0);
    let at = c+0.2+0.6*h.xy;
    let d = length(s-at)/n;
    // A star narrower than a pixel is drawn a pixel wide and as much dimmer.
    let r0 = 0.0011+0.0016*mag; let r = max(r0,0.8*w);
    let twinkle = 1.0+0.25*sin(t*(0.7+1.6*g.y)+6.28*g.z);
    var shine = (0.25+1.5*mag)*twinkle*(r0*r0)/(r*r)*exp(-d*d/(r*r));
    shine += 0.10*mag*mag*exp(-d*n*9.0)*smoothstep(0.2,0.08,d*n);        // a glow, gone before the cell's edge
    col += mix(vec3f(1.0,0.82,0.66),vec3f(0.72,0.84,1.0),g.x)*shine;
  }
  return col;
}
fn causticAt(uv: vec2f, level: i32) -> f32 {
  let dims = vec2f(textureDimensions(caustic,level));
  let st = uv*dims-0.5; let i = floor(st); let f = st-i;
  let w0 = (1.0-f)*(1.0-f)*(1.0-f)/6.0; let w1 = (4.0-6.0*f*f+3.0*f*f*f)/6.0; let w3 = f*f*f/6.0;
  let g = 1.0-w0-w1; let l = f32(level);
  let a = (i-0.5+w1/(w0+w1))/dims; let b = (i+1.5+w3/g)/dims;
  return mix(mix(textureSampleLevel(caustic,wrap,a,l).r,textureSampleLevel(caustic,wrap,vec2f(b.x,a.y),l).r,g.x),
    mix(textureSampleLevel(caustic,wrap,vec2f(a.x,b.y),l).r,textureSampleLevel(caustic,wrap,b,l).r,g.x),g.y);
}
fn water(q: vec2f, w: f32) -> vec3f {
  let uv = q/(0.9*back.size);
  let top = f32(textureNumLevels(caustic)-1);
  let lod = clamp(log2(w/(0.9*back.size)*f32(textureDimensions(caustic).x)),0.0,top); let l = floor(lod);
  let I = mix(causticAt(uv,i32(l)),causticAt(uv,i32(min(l+1.0,top))),lod-l);
  let net = max(0.2*log2(1.0+I)-0.15,0.0)/0.85;      // the folds are up to 40 times the mean
  return 0.55*back.b+back.a*(0.22*min(I,1.0)+0.75*net)+(0.35*back.a+vec3f(0.42))*net*net;
}
fn waves(q0: vec2f, w: f32) -> vec3f {
  let n = i32(back.waves+0.5); let k = 56.0/back.size; var psi = 0.0; var grad = vec2f(0);
  for (var j = 0; j<n; j++) {
    let a = 3.14159265*f32(j)/f32(n)+0.2;
    let slow = 0.23*back.time*(1.0+0.31*sin(2.4*f32(j)+1.0))*select(-1.0,1.0,j%2==0);
    let e = vec2f(cos(a),sin(a)); let x = k*dot(q0,e)+slow+1.7*f32(j);
    psi += cos(x); grad -= k*sin(x)*e;
  }
  let see = exp(-0.125*k*k*w*w);                     // too fine to see: the mean
  let node = abs(psi)/max(length(grad),1e-3);        // distance to the nearest nodal line ψ = 0
  psi *= see/sqrt(0.5*f32(n));                       // unit variance
  let width = max(0.0022*back.size,w);
  let line = see*exp(-node*node/(width*width));
  let crest = smoothstep(0.6,2.6,psi);
  let level = 0.5+0.5*psi/sqrt(1.0+psi*psi);
  return mix(back.b,back.a,level*level)*0.6+(0.6*back.a+vec3f(0.25))*crest*crest+(0.55*back.a+vec3f(0.10))*line;
}
fn scenery(q0: vec2f, w: f32) -> vec3f {
  var c = back.a; var q = q0;
  if (back.kind>=4) {
    let e = vec2f(cos(back.turn),sin(back.turn));
    q = vec2f(e.x*q.x-e.y*q.y,e.y*q.x+e.x*q.y)+back.shift;
  }
  switch back.kind {
    case 2: {
      let d = vec2f(-sin(back.angle),-cos(back.angle));
      c = mix(back.a,back.b,clamp(0.5+0.5*dot(q,d)/dot(back.edge,abs(d)),0.0,1.0));
    }
    case 3: { c = mix(back.a,back.b,smoothstep(0.0,1.0,length(q)/length(back.edge))); }
    case 4: { c = livePattern(q,w); }
    case 5: { c = deepSpace(q,w); }
    case 6: { c = water(q,w); }
    case 7: { c = waves(q,w); }
    default: {}
  }
  return c*back.light;
}`;

// Caustics by geometric optics, the rays of the eikonal equation. The water's height h is a sum of periodic waves with the
// deep-water dispersion ω = √(g|k|), and to first order in its slope the ray through x lands at X = x − D ∇h(x). The mesh of
// rays is drawn at X with its area ratio dx/dX as brightness, and sheets that overlap add up, so the mean stays 1.
export const RAYS = 224, RAY_MARGIN = 0.14;      // squares per tile and axis; the mesh covers more than the tile, as rays cross its edges
export const causticShader = `
struct Ray { @builtin(position) pos: vec4f, @location(0) start: vec2f }
// integer wave vectors, so that the tile repeats, and amplitudes of the slope
const sea = array<vec4f,12>(vec4f(1,2,1.0,0.3),vec4f(-2,1,1.0,2.1),vec4f(2,2,0.9,4.0),vec4f(-1,3,0.9,5.2),vec4f(3,-1,0.8,1.2),vec4f(-3,-2,0.8,3.3),
  vec4f(4,1,0.6,0.9),vec4f(1,-4,0.6,2.7),vec4f(-4,3,0.45,4.6),vec4f(5,2,0.35,5.9),vec4f(-2,-5,0.35,1.8),vec4f(3,6,0.25,3.9));
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> Ray {
  let n = f32(${RAYS})*(1.0+2.0*${RAY_MARGIN});
  let x = vec2f(f32(i/2u),f32(j+i%2u))/ceil(n)*(1.0+2.0*${RAY_MARGIN})-${RAY_MARGIN};
  var slope = vec2f(0);
  for (var m = 0; m<12; m++) {
    let s = sea[m]; let k = length(s.xy);
    slope -= s.xy/k*s.z*sin(6.2831853*dot(s.xy,x)-0.55*sqrt(k)*u.time+s.w);
  }
  let X = x-0.024*slope;
  return Ray(vec4f(X.x*2.0-1.0,1.0-2.0*X.y,0,1),x);
}
@fragment fn fs(v: Ray) -> @location(0) vec4f {
  let dx = dpdx(v.start); let dy = dpdy(v.start);
  return vec4f(min(abs(dx.x*dy.y-dx.y*dy.x)*u.side*u.side,40.0),0,0,1);
}`;
