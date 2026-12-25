// How the camera of a 3D surface turns, for the background (src/backdrop.ts). place() in src/geometry.ts puts a point p of the
// shape at R p + c in camera space (x right, y up, z ahead). The background is infinitely far away, so only R moves it.
// Its pictures are planes, not spheres, so the plane is slid and turned by what R changes at the middle of the view, frame by
// frame. That is exact there and close enough towards the edges, and there is no seam or pole. A full circle need not bring
// the plane back to where it was.
type Vec = [number, number, number];
export type Camera = { shape: number, exterior: number, phase: number, tilt: number, fov: number, roll: number, wind: number[], turns: number, look: number[], aim: number, tip: number, path?: ArrayLike<number> };

const TAU = 2 * Math.PI;
const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec, b: Vec): Vec => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: Vec): Vec => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };
// The following mirror the functions of the same names in src/geometry.ts.
const yaw = (a: number): Vec[] => [[Math.cos(a), 0, -Math.sin(a)], [0, 1, 0], [Math.sin(a), 0, Math.cos(a)]];
// rows y and z of R turned: the camera looks up or down
function pitch([x, y, z]: Vec[], a: number): Vec[] {
  const c = Math.cos(a), s = Math.sin(a), mix = (p: number, q: number): Vec => [0, 1, 2].map((i) => p * y[i] + q * z[i]) as Vec;
  return [x, mix(c, -s), mix(s, c)];
}
// turned about its own y axis: the camera looks sideways
function swing([x, y, z]: Vec[], a: number): Vec[] {
  const c = Math.cos(a), s = Math.sin(a), mix = (p: number, q: number): Vec => [0, 1, 2].map((i) => p * x[i] + q * z[i]) as Vec;
  return [mix(c, -s), y, mix(s, c)];
}
function pathParameter(path: ArrayLike<number>, turns: number): number {
  const count = path.length - 1, whole = Math.floor(turns), x = (turns - whole) * count, i = Math.min(Math.floor(x), count - 1);
  return whole + path[i] + (path[i + 1] - path[i]) * (x - i);
}
function knotAxes(a: number, [p, q]: number[]): Vec[] {
  const u = a * p, v = a * q, h = 3 + Math.cos(v), c = Math.cos(v), s = Math.sin(v);
  const x: Vec = [Math.cos(u) * c, s, Math.sin(u) * c];
  const z = unit([-Math.sin(u) * h * p - Math.cos(u) * s * q, c * q, Math.cos(u) * h * p - Math.sin(u) * s * q]);
  return [x, cross(z, x), z];
}
function stripAxes(a: number, turns: number): Vec[] {
  const c = Math.cos(turns * a / 2), s = Math.sin(turns * a / 2), x: Vec = [Math.cos(a) * c, s, Math.sin(a) * c], z: Vec = [-Math.sin(a), 0, Math.cos(a)];
  return [x, cross(z, x), z];
}
function bottlePoint(turns: number, b: number): Vec {
  const s = turns - Math.floor(turns), half = turns / 2 - Math.floor(turns / 2), smooth = (q: number) => q * q * (3 - 2 * q);
  if (half >= 0.5) b = -b;
  let c = [0, 0], side = [1, 0], r = 0.36;
  if (s < 0.25) {
    const q = 4 * s, d = [-4.3, -12 * q * (1 - q)], l = Math.hypot(...d);
    c = [2 * smooth(q), 2.1 - 4.3 * q]; side = [d[0] / l, d[1] / l];
  } else if (s < 0.4375) {
    const a = Math.PI * (s - 0.25) / 0.1875;
    side = [-Math.cos(a), Math.sin(a)]; c = [1 - side[0], -2.2 - side[1]];
  } else if (s < 0.875) {
    const q = (s - 0.4375) / 0.4375;
    c = [0, -2.2 + 4.3 * q]; r += 1.32 * smooth(q);
  } else {
    const a = Math.PI * (s - 0.875) * 8;
    c = [0, 2.1 + 0.66 * Math.sin(a)]; r = 1.02 + 0.66 * Math.cos(a);
  }
  return [c[0] + side[0] * Math.sin(b) * r, c[1] + side[1] * Math.sin(b) * r, Math.cos(b) * r];
}
function bottleAxes(s: number): Vec[] {
  const less = (p: Vec, q: Vec): Vec => [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
  const f = unit(less(bottlePoint(s + 0.001, 0), bottlePoint(s - 0.001, 0)));
  const y = unit(cross(f, less(bottlePoint(s, 0.01), bottlePoint(s, -0.01))));
  return [cross(y, f), y, f];
}

// Where the inside camera faces before Look sideways / up (`aim`, the Facing menu):
//   0  along the path, turning and rolling with the surface
//   1  the center of the loop, level (torus, strip, knot)
//   2  free look: `steady`, which turns only with the loop and never rolls (strip, knot), or not at all (bottle)
// The angle around the loop's axis at which the eye is.
const azimuth = (c: Camera) => c.shape === 4 ? TAU * c.phase
  : c.shape === 6 ? TAU * pathParameter(c.path!, c.phase - Math.floor(c.phase)) * c.wind[0] : 0;
function onPath(c: Camera): Vec[] {
  if (c.shape === 4) return stripAxes(TAU * c.phase, c.turns);
  if (c.shape === 5) return bottleAxes(pathParameter(c.path!, c.phase));
  if (c.shape === 6) return knotAxes(TAU * pathParameter(c.path!, c.phase - Math.floor(c.phase)), c.wind);
  return yaw(0);
}
function steady(c: Camera): Vec[] {
  if (c.shape === 5) return yaw(0);
  const a = azimuth(c);
  return [[Math.cos(a), 0, Math.sin(a)], [0, 1, 0], [-Math.sin(a), 0, Math.cos(a)]];   // outward, up, along the loop
}
function center(c: Camera): Vec[] {
  const [out, up, along] = steady(c);
  return [along, up, out.map((v) => -v) as Vec];
}
// The inside camera's axes in the space where the shape stands still in src/geometry.ts. c.tip: a roll on top.
export function eyeAxes(c: Camera): Vec[] {
  const [x, y, z] = pitch(swing(c.aim === 1 ? center(c) : c.aim === 2 ? steady(c) : onPath(c), c.look[0]), c.look[1]);
  const cos = Math.cos(c.tip), sin = Math.sin(c.tip), mix = (p: number, q: number): Vec => [0, 1, 2].map((i) => p * x[i] + q * y[i]) as Vec;
  return [mix(cos, sin), mix(-sin, cos), z];
}
// The free look that shows the same view as camera c now: [sideways, up, roll] (rad).
export function freeLook(c: Camera): number[] {
  const now = eyeAxes(c), base = steady(c), [x, y, z] = base.map((v) => dot(now[2], v));
  const side = Math.atan2(x, z), up = Math.asin(Math.min(1, Math.max(-1, y))), level = pitch(swing(base, side), up);
  return [side, up, Math.atan2(dot(now[0], level[1]), dot(now[0], level[0]))];
}

// The rows of R: the camera's axes in the shape's own space.
export function cameraAxes(c: Camera): Vec[] {
  const angle = TAU * c.phase;
  if (c.exterior) return pitch(yaw(c.shape === 1 ? 1.25 + angle : -angle), c.shape === 5 ? -c.tilt : c.tilt);
  const axes = eyeAxes(c);
  if (c.shape !== 2 && c.shape !== 3) return axes;
  // The torus and the sphere keep still and the pattern runs along them, which is the same as turning them.
  const turned = yaw(-angle);
  return axes.map((r) => [0, 1, 2].map((i) => r[0] * turned[0][i] + r[1] * turned[1][i] + r[2] * turned[2][i]) as Vec);
}

// The background plane's pose: the point q of the view (short screen edges, y up) shows the plane's R(turn) q + shift.
export const orbit = (() => {
  const pose = { turn: 0, shift: [0, 0] };
  let axes: Vec[] | null = null, key = '';
  // `edge`: half the screen's height in short edges. `roll`: how far the shape is rolled against the background (rad).
  function follow(c: Camera, edge: number, roll: number) {
    const next = cameraAxes(c), last = axes, k = c.shape + '/' + c.exterior + '/' + c.wind;
    axes = next;
    if (!last || k !== key) { key = k; return pose; }
    const D = (i: number, j: number) => dot(next[i], last[j]);       // R_new R_oldᵀ
    if (D(2, 2) < 0.5) return pose;                                  // over 60° in one frame: a cut
    // What was straight ahead has moved by (D₀₂, D₁₂)/D₂₂ at distance 1.
    const f = edge / Math.tan(c.fov / 2) / D(2, 2), x = f * D(0, 2), y = f * D(1, 2);
    pose.turn = (pose.turn - Math.atan2(D(1, 0) - D(0, 1), D(0, 0) + D(1, 1))) % TAU;
    const a = pose.turn + roll, cos = Math.cos(a), sin = Math.sin(a);
    pose.shift = [pose.shift[0] - cos * x + sin * y, pose.shift[1] - sin * x - cos * y];
    return pose;
  }
  function reset() { pose.turn = 0; pose.shift = [0, 0]; axes = null; }
  return { follow, reset };
})();
