/** Parametric surfaces. Each instance draws one longitudinal strip. The base mesh; a displaced surface
 * uses about one vertex per simulation cell instead (u.grid, set in stirgpu.ts). */
export const strips = 128, segments = 384;
/** Lighting shared by the flat draw (stirgpu.ts) and the surfaces: base color, palette value c, unit normal N,
 * unit direction to the eye V and to the light L. aux is the material's slope-dependent term (surfaceAux). */
export const surfaceLight = `
fn surfaceAux(material: i32, c: f32, slope: f32, fwc: f32) -> f32 {
  if (material == 4) { return 1.0 - exp(-2.2*slope); }
  if (material == 6) { return exp(-45.0*(c - 0.32)*(c - 0.32))*smoothstep(0.015, 0.4, slope); }
  if (material == 7) {
    let d = min(abs(c - 0.38), abs(c - 0.79));
    let width = max(0.012, 0.6*fwc);
    return (1.0 - smoothstep(0.0, width, d))*smoothstep(0.0, 0.08, slope);
  }
  return 0.0;
}
fn lightSurface(base: vec3f, c: f32, N: vec3f, V: vec3f, L: vec3f, aux: f32, material: i32) -> vec3f {
  let dif = max(dot(N, L), 0.0); let spec = pow(max(dot(reflect(-L, N), V), 0.0), 28.0);
  var col = base*(0.35 + 0.85*dif) + 0.35*spec*c;
  let rim = 1.0 - dot(N, V);
  if (material == 1 || material == 2) {
    let r = reflect(-V, N);
    let y = dot(r, L - V*dot(L, V)) + 0.16*dot(r, V);
    let sky = smoothstep(-0.12, 0.35, y);
    let strips = exp(-70.0*(y - 0.39)*(y - 0.39)) + 0.6*exp(-180.0*(y + 0.28)*(y + 0.28));
    if (material == 1) { col = mix(vec3f(0.86, 0.91, 1.0), base, 0.36)*(0.06 + 0.54*sky + strips) + 0.35*spec; }
    else { col = base*(0.045 + 0.12*dif + rim*0.8) + vec3f(0.82, 0.88, 1.0)*(0.32*strips + spec*spec); }
  } else if (material == 3) {
    let film = 0.5 + 0.5*cos(6.28318*(1.6*rim + 0.28*c) + vec3f(0, 2.1, 4.2));
    col = mix(base, film, 0.72)*(0.28 + 0.85*dif) + 0.45*spec + 0.15*rim;
  } else if (material == 4) {
    col = base*(0.08 + 0.16*dif + 1.3*aux) + 0.32*aux*aux;
  } else if (material == 5) {
    col = base*(0.14 + 0.92*dif);
  } else if (material == 6) {
    col = base*(0.035 + 0.12*dif + 1.4*aux) + vec3f(1.0, 0.52, 0.08)*pow(aux, 5.0) + 0.18*spec;
  } else if (material == 7) {
    let d = min(abs(c - 0.38), abs(c - 0.79));
    col = base*(0.025 + 0.45*exp(-20.0*d) + 1.1*aux) + 0.32*aux;
  } else if (material == 8) {
    let edge = smoothstep(0.0, 1.0, rim);
    col = base*(0.22 + 0.36*dif) + vec3f(0.29, 0.52, 0.10)*edge + 0.12*sqrt(spec);
  }
  return col;
}`;
export const surfaceShader = `
${surfaceLight}
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(3) var<storage, read> arcInverse: array<f32>;
// The draw pass's G-buffer: (unlit background and overlays, displacement height), (palette color, its weight),
// (height slope per picture texel, material term, palette value).
@group(0) @binding(4) var palette: texture_2d<f32>;
@group(0) @binding(5) var slopes: texture_2d<f32>;
// The relief height at about one texel per simulation cell, Gaussian-blurred by Smoothing and to the vertex
// spacing (stirgpu.ts). Read with a cubic B-spline so its slope is continuous across texels.
@group(0) @binding(6) var height: texture_2d<f32>;
fn heightAt(uv: vec2f) -> f32 {
  let dims = vec2f(textureDimensions(height));
  let st = uv*dims-0.5;
  let i = floor(st);
  let f = st-i;
  let w0 = (1.0-f)*(1.0-f)*(1.0-f)/6.0;
  let w1 = (4.0-6.0*f*f+3.0*f*f*f)/6.0;
  let w2 = (1.0+3.0*f+3.0*f*f-3.0*f*f*f)/6.0;
  let w3 = f*f*f/6.0;
  let g0 = w0+w1;
  let g1 = w2+w3;
  let a = (i-0.5+w1/g0)/dims;
  let b = (i+1.5+w3/g1)/dims;
  return g0.y*(g0.x*textureSampleLevel(height,linear,a,0.0).r+g1.x*textureSampleLevel(height,linear,vec2f(b.x,a.y),0.0).r)
        +g1.y*(g0.x*textureSampleLevel(height,linear,vec2f(a.x,b.y),0.0).r+g1.x*textureSampleLevel(height,linear,b,0.0).r);
}
// The spline's gradient per height texel (derivative weights along one axis, value weights along the other;
// both pairs keep one sign, so each pair is one bilinear tap).
fn slopeAt(uv: vec2f) -> vec2f {
  let dims = vec2f(textureDimensions(height));
  let st = uv*dims-0.5;
  let i = floor(st);
  let f = st-i;
  let w0 = (1.0-f)*(1.0-f)*(1.0-f)/6.0;
  let w1 = (4.0-6.0*f*f+3.0*f*f*f)/6.0;
  let w2 = (1.0+3.0*f+3.0*f*f-3.0*f*f*f)/6.0;
  let w3 = f*f*f/6.0;
  let g0 = w0+w1;
  let g1 = w2+w3;
  let a = (i-0.5+w1/g0)/dims;
  let b = (i+1.5+w3/g1)/dims;
  let d1 = f*(3.0*f-4.0)/2.0;
  let d3 = f*f/2.0;
  let e1 = (1.0+2.0*f-2.0*f*f)/2.0;   // = -(d0+d1) = d2+d3
  let da = (i-0.5+d1/(-e1))/dims;
  let db = (i+1.5+d3/e1)/dims;
  let gx = g0.y*(textureSampleLevel(height,linear,vec2f(db.x,a.y),0.0).r-textureSampleLevel(height,linear,vec2f(da.x,a.y),0.0).r)
          +g1.y*(textureSampleLevel(height,linear,vec2f(db.x,b.y),0.0).r-textureSampleLevel(height,linear,vec2f(da.x,b.y),0.0).r);
  let gy = g0.x*(textureSampleLevel(height,linear,vec2f(a.x,db.y),0.0).r-textureSampleLevel(height,linear,vec2f(a.x,da.y),0.0).r)
          +g1.x*(textureSampleLevel(height,linear,vec2f(b.x,db.y),0.0).r-textureSampleLevel(height,linear,vec2f(b.x,da.y),0.0).r);
  return vec2f(e1.x*gx,e1.y*gy);
}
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
  @location(1) fade: f32,
  @location(2) p: vec3f,       // camera space (eye at the origin, looking along +z, y up)
  @location(3) n: vec3f,       // outward normal of this face
  @location(4) pu: vec3f,      // ∂p/∂(picture texel), undisplaced
  @location(5) pv: vec3f,
  @location(6) disp: f32,      // displacement along n per unit height
  @location(7) t: f32,         // 0…1 across the chart
  @location(8) @interpolate(flat) face: f32,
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
// The Möbius strip's frame: u.turns (odd) half turns per lap.
fn halfFrame(a: f32, offset: f32) -> Frame {
  let c = cos(0.5*u.turns*a);
  let d = sin(0.5*u.turns*a);
  let x = radial(a)*c+up*d;
  let y = up*c-radial(a)*d;
  let z = normalize(along(a)*(3.0+offset*c)+0.5*u.turns*offset*y);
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
// Height along the cylinder. From inside it runs from the eye to 64 ahead; with the camera turned (u.behind), the share
// u.behind of the mesh covers as much behind the eye. The small linear term keeps the tangent at the eye nonzero.
fn cylinderZ(s: f32) -> f32 {
  if (u.exterior != 0) { return 6.0*s-3.0; }
  if (u.behind == 0.0) { return 64.0*s*s; }
  let q = s-u.behind;
  let r = abs(q)/select(u.behind,1.0-u.behind,q>0.0);
  return sign(q)*64.0*r*(0.03+0.97*r);
}
fn uvAt(s: f32, t: f32) -> vec2f {
  let inside = u.exterior == 0;
  let z = cylinderZ(s);
  var uv = vec2f(2.0*s,2.0*t);
  // Whole periods around the tube and square tiles along it. The phase wraps at 4, which is 5 periods here.
  if (u.shape==1) { uv = vec2f(z/tau+select(0.0,u.phase*1.25,inside),t)*u.copies; }
  if (u.shape==2) { uv = vec2f((s+u.phase)*u.tiles,t*u.across)*u.copies; }
  if (u.shape==3) { uv = vec2f((s+u.phase)*2.0,1.0-t); }
  if (u.shape==6) { uv = vec2f(s*u.tiles,t*u.across)*u.copies; }
  if (u.boundary!=0) { uv = vec2f(0.5*s*u.tiles,t*u.across); }
  return uv;
}
// Is the surface drawn as a solid sheet, both faces of it? (displaced strip or bottle)
fn solid() -> bool { return u.displace!=0.0 && (u.shape==4 || u.shape==5); }
// The strip's thickness goes to 0 at its two edges along a quarter ellipse, so its faces close into one rounded
// band. Returns the profile and its derivative in t.
fn rim(t: f32) -> vec2f {
  if (u.shape!=4) { return vec2f(1.0,0.0); }
  let width = 0.1+0.25*u.displace;   // as a share of the strip's width
  let x = 1.0-min(t,1.0-t)/width;
  if (x<=0.0) { return vec2f(1.0,0.0); }
  let y = sqrt(max(1.0-x*x,0.0));
  return vec2f(y,select(-1.0,1.0,t<0.5)*x/(width*max(y,0.02)));
}
struct Placed { p: vec3f, n: vec3f, fade: f32 }
// The surface point in camera space: relief scales tube radii (orientable surfaces), thick offsets a face of
// the thickened strip or bottle along face·n.
fn place(s: f32, t: f32, relief: f32, thick: f32, face: f32, needN: bool) -> Placed {
  let a = tau*s;
  let b = tau*t;
  let angle = tau*u.phase;
  let ring = vec2f(cos(b),sin(b));
  let inside = u.exterior == 0;
  let tube = u.shape==1 || u.shape==2 || u.shape==6;
  let z = cylinderZ(s);
  var radius = select(1.0+relief,1.0,u.shape==4 || u.shape==5);
  if (tube) {
    let twist = select(a, z*0.5, u.shape==1);
    radius *= 1.0 + u.depth*cos(u.lobes*(b+u.twists*twist));
  }
  var p: vec3f;
  var n: vec3f;
  var bound = 1.0;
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
      p -= eye.origin;
    }
  } else if (u.shape==5) {
    let meridian = pathParameter(s);
    // The frame costs four more profile evaluations: skip it for the tangent differences.
    if (needN || thick != 0.0) { n = bottleFrame(meridian,b).basis[1]; }
    p = bottle(meridian,b,1.0)+face*thick*n-vec3f(0.32,-0.4,0);
    bound = 3.55;
    if (inside) {
      let eye = bottleFrame(pathParameter(u.phase),0.0);
      p += vec3f(0.32,-0.4,0)-eye.origin-0.52*eye.basis[1];
    }
  } else {
    let frame = halfFrame(a,0.0);
    n = normalize(cross(along(a)*(3.0+(2.0*t-1.0)*cos(a*0.5*u.turns))
        +frame.basis[1]*u.turns*(t-0.5),frame.basis[0]));
    p = frame.origin+frame.basis[0]*(2.0*t-1.0)+face*thick*n;
    bound = 4.2;
    if (inside) {
      let eye = halfFrame(angle,0.0);
      p -= eye.origin+0.65*eye.basis[1];
    }
  }
  var fade = 1.0;
  if (!inside) {
    if (u.shape>=4) { p = yaw(p,-angle); n = yaw(n,-angle); }
    // Look down into the lip at positive orbit tilt.
    let tilt = select(u.tilt,-u.tilt,u.shape==5);
    p = vec3f(p.x,turn(p.yz,tilt));
    n = vec3f(n.x,turn(n.yz,tilt));
    let aspect = u.res.x/u.res.y;
    p.z += bound*sqrt(1.0+pow(1.55/min(aspect,1.0),2.0))*u.distance;
  } else {
    // The camera's axes in the shape's space (eyeAxes in src/orbit.ts).
    p = vec3f(dot(u.eyeX,p),dot(u.eyeY,p),dot(u.eyeZ,p));
    n = vec3f(dot(u.eyeX,n),dot(u.eyeY,n),dot(u.eyeZ,n));
    if (u.shape != 3) { fade = 1.0-smoothstep(1.0,select(12.0,38.0,u.shape==1),p.z); }
  }
  return Placed(p,n,fade);
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) j: u32) -> Vertex {
  let grid = u.grid;
  // Instances past the first set draw the second face of a thickened non-orientable sheet.
  let rows = u32(grid.y);
  let face = select(1.0,-1.0,j>=rows);
  let s = f32(i/2u)/grid.x;
  let t = f32(j%rows+i%2u)/grid.y;
  let inside = u.exterior == 0;
  let uv = uvAt(s,t);

  // The height is the field that sets the palette, already filtered to the vertex spacing.
  var relief = 0.0;
  var thick = 0.0;
  if (u.displace!=0.0) {
    let avg = heightAt(uv);
    relief = u.displace*(avg-0.5);
    // A scalar times a normal is not defined on a non-orientable surface, but a thickness is: the pattern
    // bulges out of both sides of the strip and the bottle, drawn as both faces p ± thick·n (the
    // orientation double cover, where n flips once per lap). There is no inward, so u.displace ≥ 0 here.
    thick = 0.5*u.displace*max(avg,0.0)*rim(t).x;
  }
  let here = place(s,t,relief,thick,face,true);
  var out = face*normalize(here.n);
  var base = here.p;
  if (u.displace!=0.0) { base = place(s,t,0.0,0.0,face,false).p; }

  // Tangent frame of the undisplaced surface per picture texel, for the lighting's bump normals.
  let h = 1e-3;
  let ps = (place(s+h,t,0.0,0.0,face,false).p-base)/h;
  let pt = (place(s,t+h,0.0,0.0,face,false).p-base)/h;
  let dims = vec2f(textureDimensions(picture));
  // The surface's own normal (lobes and tube twist tilt it away from the ring direction), oriented like n.
  let cr = cross(ps,pt);
  if (dot(cr,cr) > 1e-12*dot(ps,ps)*dot(pt,pt)) { out = face*normalize(cr)*select(-1.0,1.0,dot(cr,here.n)>=0.0); }
  let us = (uvAt(s+h,t)-uvAt(s,t))/h*dims;
  let ut = (uvAt(s,t+h)-uvAt(s,t))/h*dims;
  let det = us.x*ut.y-ut.x*us.y;
  var pu = vec3f(0.0);
  var pv = vec3f(0.0);
  if (abs(det)>1e-6) { pu = (ps*ut.y-pt*us.y)/det; pv = (pt*us.x-ps*ut.x)/det; }
  // Displacement along the face's outward normal per unit of height.
  var rate = 0.5*u.displace;
  if (u.displace!=0.0 && u.shape!=4 && u.shape!=5) { rate = dot(place(s,t,u.displace,0.0,face,false).p-base,out); }

  let p = here.p;
  let tangent = tan(u.fov*0.5);
  let aspect = u.res.x/u.res.y;
  let xy = turn(p.xy,u.roll)/vec2f(tangent*aspect,tangent);
  // Expand the frustum for lens warps without changing the camera's aspect or framing.
  return Vertex(vec4f(xy*u.clipScale,p.z-0.025,p.z),uv,here.fade,p,out,pu,pv,rate,t,face);
}
@fragment fn fs(v: Vertex, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let g0 = textureSample(picture,linear,v.uv);
  let g1 = textureSample(palette,linear,v.uv);
  let g2 = textureSample(slopes,linear,v.uv);
  let V = normalize(-v.p);
  let outward = normalize(v.n);
  // The strip advances around the ring then along the path. Looking down +Z,
  // its CCW triangles are the inside wall. Hide the outside of overlapping bends.
  let inTube = u.exterior == 0 && (u.shape == 1 || u.shape == 2 || u.shape == 6);
  if (inTube && !front) { discard; }
  // Of a solid sheet only the outside is visible. Where it is thin its faces nearly coincide.
  let sheet = solid();
  if (sheet && front != (v.face>0.0)) { discard; }
  // v.n is from the undisplaced surface. Its dot with V can cross zero on a
  // visible crest, flipping the lighting mid-wave if we use it to choose sides.
  let side = select(-1.0,1.0,!inTube && (sheet || dot(outward,V)>=0.0));
  let nf = side*outward;
  // Bump normal n − ∇H with the metric of the undisplaced surface (g_ij = ∂_i p·∂_j p per texel).
  // The draw pass stores the slope of the height in texel units of height, so it scales with the
  // texel's world size; the displacement adds its own slope in world units.
  let E = dot(v.pu,v.pu); let F = dot(v.pu,v.pv); let G = dot(v.pv,v.pv);
  let det = E*G-F*F;
  var N = nf;
  if (det > 1e-6*(E+G)*(E+G)) {
    var dH = sqrt(sqrt(det))*g2.xy;
    if (v.disp != 0.0) {
      // The gradient of the same spline the vertices follow, per height texel, then per picture texel.
      let da = slopeAt(v.uv)*vec2f(textureDimensions(height))/vec2f(textureDimensions(picture));
      let edge = rim(v.t);
      dH += side*v.disp*edge.x*da;
      if (edge.y != 0.0) {
        let texels = select(2.0,u.across,u.boundary!=0)*f32(textureDimensions(picture).y);
        dH.y += v.disp*max(heightAt(v.uv),0.0)*edge.y/texels;
      }
    }
    N = normalize(nf-((G*dH.x-F*dH.y)*v.pu+(E*dH.y-F*dH.x)*v.pv)/det);
  }
  // One light, fixed relative to the camera (Orbit turns it about the view axis), as in the flat picture.
  let L = normalize(vec3f(turn(vec2f(-0.45,0.55),u.angle),-0.75));
  var paint = lightSurface(g1.rgb,g2.w,N,V,L,g2.z,u.material);
  paint = mirrored(paint,g1,nf,N,V,L);
  var shade = 1.0;
  if (u.exterior != 0) { shade = 0.52+0.48*max(0.0,dot(nf,L)); }
  var col = (g0.rgb*shade+g1.a*paint)*v.fade;
  if (u.focus > 0.0) {
    let d = length(v.clip.xy-0.5*u.res)/min(u.res.x,u.res.y);
    let r = mix(0.5*length(u.res)/min(u.res.x,u.res.y)+0.15,0.45,u.focus);
    col *= 1.0-0.60*smoothstep(r-0.15,r+0.15,d);
  }
  // Premultiplied: alpha 0 is where the background shows (src/backdrop.ts).
  return vec4f(pow(max(col,vec3f(0.0)),vec3f(0.9)),pow(max(v.fade,0.0),0.9));
}`;
// Liquid chrome and Obsidian mirror the background: back.reflect mixes their studio light with it. The background is
// a plane; a ray r leaves the shape to any side, so the half space behind the camera shows it mirrored.
// The scenery is a lot of shader, so it is only compiled in when something reflects (surface() in src/stirgpu.ts).
export const noMirror = `
fn mirrored(col: vec3f, base: vec4f, nf: vec3f, N: vec3f, V: vec3f, L: vec3f) -> vec3f { return col; }`;
export const mirror = `
fn mirrored(col: vec3f, base: vec4f, nf: vec3f, N: vec3f, V: vec3f, L: vec3f) -> vec3f {
  // The pattern's bumps only bend the reflection where there is pattern.
  let r = reflect(-V,normalize(mix(nf,N,clamp(base.a,0.0,1.0))));
  let q = 0.6*r.xy;
  let room = scenery(q,max(back.pixel,0.7*max(length(dpdx(q)),length(dpdy(q)))));
  let spec = pow(max(dot(reflect(-L,N),V),0.0),28.0);
  let fresnel = pow(1.0-clamp(dot(N,V),0.0,1.0),3.0);
  var lit = mix(vec3f(0.86,0.91,1.0),base.rgb,0.36)*(0.05+0.25*max(dot(N,L),0.0)+1.25*room)+0.45*spec;
  if (u.material==2) { lit = base.rgb*(0.05+0.14*max(dot(N,L),0.0))+room*(0.45+0.75*fresnel)+0.6*spec*spec; }
  return mix(col,lit,back.reflect);
}`;
