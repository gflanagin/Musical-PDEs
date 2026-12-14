/** Parametric surfaces. Each instance draws one longitudinal strip. */
export const strips = 128, segments = 384;
export const surfaceShader = `
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(3) var<storage, read> arcInverse: array<f32>;
// Keep whole laps for the orientation of the bottle's second sheet.
// UVs and tube twist stay in distance coordinates, including at the last vertex.
fn pathParameter(distanceTurns: f32) -> f32 {
  let count = arrayLength(&arcInverse)-1u;
  let x = fract(distanceTurns)*f32(count);
  let i = min(u32(x),count-1u);
  return floor(distanceTurns)+mix(arcInverse[i],arcInverse[i+1u],x-f32(i));
}
const tau = 6.283185307;
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) light: f32,
}
fn turn(p: vec2f, a: f32) -> vec2f {
  return vec2f(cos(a)*p.x-sin(a)*p.y, sin(a)*p.x+cos(a)*p.y);
}
fn yaw(p: vec3f, a: f32) -> vec3f { return vec3f(turn(p.xz,a),p.y).xzy; }
fn radial(a: f32) -> vec3f { return vec3f(cos(a),0,sin(a)); }
fn along(a: f32) -> vec3f { return vec3f(-sin(a),0,cos(a)); }
const up = vec3f(0,1,0);

// The torus normal is perpendicular to the knot tangent everywhere.
// Unlike a Frenet normal it stays defined at zero curvature and closes exactly.
struct Frame { origin: vec3f, basis: mat3x3f }
fn knot(a: f32) -> Frame {
  let v = a*u.wind;
  let r = radial(v.x);
  let h = 3.0+cos(v.y);
  let x = r*cos(v.y)+up*sin(v.y);
  let z = normalize(along(v.x)*h*u.wind.x + (up*cos(v.y)-r*sin(v.y))*u.wind.y);
  return Frame(r*h+up*sin(v.y),mat3x3f(x,cross(z,x),z));
}
// A half-turn frame for the ribbon.
fn halfFrame(a: f32, offset: f32) -> Frame {
  let c = cos(0.5*a);
  let d = sin(0.5*a);
  let x = radial(a)*c+up*d;
  let y = up*c-radial(a)*d;
  let z = normalize(along(a)*(3.0+offset*c)+0.5*offset*y);
  return Frame(radial(a)*3.0+x*offset,mat3x3f(x,cross(z,x),z));
}
// Profile in (x,y,radius). The neck pierces the shoulder, bends underneath
// the body, then flares out and rolls inward to meet its own starting circle.
fn bottle(s: f32, b: f32, scale: f32) -> vec3f {
  var c: vec2f;
  var side = vec2f(1,0);
  var r = 0.36;
  if (s<0.25) {
    let q = 4.0*s;
    c = vec2f(2.0*smoothstep(0.0,1.0,q),2.1-4.3*q);
    side = normalize(vec2f(-4.3,-12.0*q*(1.0-q)));
  } else if (s<0.4375) {
    let a = 0.5*tau*(s-0.25)/0.1875;
    side = vec2f(-cos(a),sin(a));
    c = vec2f(1,-2.2)-side;
  } else if (s<0.875) {
    let q = (s-0.4375)/0.4375;
    c = vec2f(0,-2.2+4.3*q);
    r += 1.32*smoothstep(0.0,1.0,q);
  } else {
    let a = 0.5*tau*(s-0.875)*8.0;
    c = vec2f(0,2.1+0.66*sin(a));
    r = 1.02+0.66*cos(a);
  }
  return vec3f(c+side*sin(b)*r*scale,cos(b)*r*scale);
}
// Continue across the reversed seam on the second sheet.
fn bottlePoint(s: f32, b: f32) -> vec3f {
  return bottle(fract(s),select(b,-b,fract(0.5*s)>=0.5),1.0);
}
fn bottleFrame(s: f32, b: f32) -> Frame {
  let f = normalize(bottlePoint(s+0.001,b)-bottlePoint(s-0.001,b));
  let v = bottlePoint(s,b+0.01)-bottlePoint(s,b-0.01);
  let y = normalize(cross(f,v));
  return Frame(bottlePoint(s,b),mat3x3f(cross(y,f),y,f));
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> Vertex {
  let grid = vec2f(${segments},${strips})*select(1.0,2.0,u.displace!=0.0);
  let s = f32(i/2u)/grid.x;
  let t = f32(j+i%2u)/grid.y;
  let a = tau*s;
  let b = tau*t;
  let angle = tau*u.phase;
  let ring = vec2f(cos(b),sin(b));
  let inside = u.exterior == 0;
  let tube = u.shape==1 || u.shape==2 || u.shape==6;
  let z = select(6.0*s-3.0,64.0*s*s,inside);
  var uv = vec2f(2.0*s,2.0*t);
  if (u.shape==1) { uv.x = z/4.0+select(0.0,u.phase*2.0,inside); }
  if (u.shape==2) { uv = vec2f((s+u.phase)*u.tiles,t*u.across)*u.copies; }
  if (u.shape==3) { uv = vec2f((s+u.phase)*2.0,1.0-t); }
  if (u.shape==6) { uv = vec2f(s*u.tiles,t*u.across)*u.copies; }
  if (u.boundary!=0) { uv = vec2f(0.5*s*u.tiles,t*u.across); }

  // The draw pass stores the normalized field (before palette and light) in alpha.
  var relief = 0.0;
  if (u.displace!=0.0) {
    // Filter to the vertex spacing, independent of viewport and texture repeats.
    var span = vec2f(2.0);
    if (u.shape==1) { span.x = select(1.5,32.0*s,inside); }
    if (u.shape==3) { span.y = 1.0; }
    if (u.shape==2 || u.shape==6) { span = vec2f(u.tiles,u.across)*u.copies; }
    if (u.boundary!=0) { span = vec2f(0.5*u.tiles,u.across); }
    let texels = vec2f(textureDimensions(picture));
    let footprint = span*texels/grid;
    let lod = max(0.0,log2(max(footprint.x,footprint.y))+u.softness);
    let d = 0.55*exp2(min(lod,f32(textureNumLevels(picture)-1u)))/texels;
    let e = vec2f(d.x,-d.y);
    let avg = 0.25*(textureSampleLevel(picture,linear,uv+d,lod).a+textureSampleLevel(picture,linear,uv-d,lod).a
                   +textureSampleLevel(picture,linear,uv+e,lod).a+textureSampleLevel(picture,linear,uv-e,lod).a);
    relief = u.displace*(avg-0.5);
  }
  var radius = 1.0+relief;
  if (tube) {
    let twist = select(a, z*0.5, u.shape==1);
    radius *= 1.0 + u.depth*cos(u.lobes*(b+u.twists*twist));
  }
  var p: vec3f;
  var n: vec3f;
  var bound = 1.0;
  var shade = 1.0;
  if (u.shape == 1) {
    p = vec3f(ring*radius,z);
    n = vec3f(ring,0);
    bound = sqrt(10.0);
    if (!inside) { p = yaw(p,1.25+angle); n = yaw(n,1.25+angle); }
  } else if (u.shape == 2) {
    n = radial(a)*ring.x + up*ring.y;
    p = radial(a)*u.bend + n*min(radius,u.bend-0.04);
    if (inside) { p.x -= u.bend; }
    bound = u.bend+1.0;
  } else if (u.shape == 3) {
    let lat = (t-0.5)*0.5*tau;
    n = radial(a)*cos(lat)+up*sin(lat);
    p = n*(1.0+relief*cos(lat));
  } else if (u.shape == 6) {
    let path = knot(tau*pathParameter(s));
    n = path.basis*vec3f(ring,0);
    p = path.origin+n*u.radius*radius;
    bound = 4.0+u.radius;
    if (inside) {
      let eye = knot(tau*pathParameter(fract(u.phase)));
      p = transpose(eye.basis)*(p-eye.origin);
    }
  } else if (u.shape==5) {
    let meridian = pathParameter(s);
    p = bottle(meridian,b,radius)-vec3f(0.32,-0.4,0);
    n = bottleFrame(meridian,b).basis[1];
    bound = 3.55;
    if (inside) {
      let eye = bottleFrame(pathParameter(u.phase),0.0);
      p = transpose(eye.basis)*(p+vec3f(0.32,-0.4,0)-eye.origin);
      p = vec3f(p.x,turn(p.yz-vec2f(0.52,0),-0.38));
    }
  } else {
    // Signed ribbon displacement reverses with the transverse coordinate.
    let frame = halfFrame(a,0.0);
    p = frame.origin+frame.basis*vec3f(2.0*t-1.0,relief*sin(0.5*a),0);
    n = normalize(cross(along(a)*(3.0+(2.0*t-1.0)*cos(a*0.5))
        +frame.basis[1]*(t-0.5),frame.basis[0]));
    bound = 4.2;
    if (inside) {
      let eye = halfFrame(angle,0.0);
      p = transpose(eye.basis)*(p-eye.origin);
      p = vec3f(p.x,turn(p.yz-vec2f(0.65,0),-0.33));
    }
  }
  if (!inside) {
    if (u.shape>=4) { p = yaw(p,-angle); n = yaw(n,-angle); }
    // Look down into the lip at positive orbit tilt.
    let tilt = select(u.tilt,-u.tilt,u.shape==5);
    p = vec3f(p.x,turn(p.yz,tilt));
    n = vec3f(n.x,turn(n.yz,tilt));
    let diffuse = dot(n,normalize(vec3f(-0.5,0.7,-0.8)));
    shade = 0.52+0.48*select(max(0.0,diffuse),abs(diffuse),u.shape==4 || u.shape==5);
  } else if (u.shape != 3) {
    shade = 1.0-smoothstep(1.0,select(12.0,38.0,u.shape==1),p.z);
  }
  let tangent = tan(u.fov*0.5);
  let aspect = u.res.x/u.res.y;
  if (!inside) {
    p.z += bound*sqrt(1.0+pow(1.55/min(aspect,1.0),2.0))*u.distance;
  }
  let xy = turn(p.xy,u.roll)/vec2f(tangent*aspect,tangent);
  // Expand the frustum for lens warps without changing the camera's aspect or framing.
  return Vertex(vec4f(xy*u.clipScale,p.z-0.025,p.z),uv,shade);
}
@fragment fn fs(v: Vertex) -> @location(0) vec4f {
  return vec4f(textureSample(picture,linear,v.uv).rgb*v.light,1);
}`;
