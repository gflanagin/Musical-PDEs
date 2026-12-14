// ---------------------------------------------------------------------------
// Conformal flow chart of a surface torus (or of the orientable double cover of a Klein bottle or Möbius strip),
// built once per surface on the CPU. Input: the metric (E, F, G) of the chemistry chart in coordinates (s, t) on
// the cover [0, Lx) × [0, Ly), periodic in both. Two harmonic functions with linear parts,
//   X = s + f,  Z = t + h,  Δ_g X = Δ_g Z = 0  (f, h periodic; Q1 finite elements, FFT-preconditioned CG),
// span the harmonic 1-forms, so the conjugate of X is Y = pX + σZ with p, σ from the Dirichlet forms
// (⟨⋆dX, dX⟩ = 0, ∫⟨⋆dX, dZ⟩ = ∫dX∧dZ = Lx·Ly). In (X, Y) the metric is e^{2φ}(dX² + dY²); the lattice is
// (Lx, pLx), (0, σLy), and the index coordinates of a sheared grid on it are just (X/Lx, Z/Ly). Scaled to the
// flow's area (2π)² per chart, the flow domain is 2π·sx × 2π·sy with shear gam = p (Y shift per unit X).
// On a flow grid the module gives the static fields the surface vorticity equation needs (β = e^{−2φ}, ∇β, Δβ,
// Gaussian curvature K = −βΔφ and ∇K), and a table that resamples the flow onto the chart.
// ---------------------------------------------------------------------------
import { FFT } from './fluid.ts';

export type MetricFn = (s: number, t: number) => [number, number, number];

// Q1 element matrices for unit coefficients (node order (0,0), (1,0), (0,1), (1,1)), exact (2-point Gauss)
function elementMatrices() {
  const g = [0.5 - Math.sqrt(3) / 6, 0.5 + Math.sqrt(3) / 6];
  const xx = new Float64Array(16), yy = new Float64Array(16), xy = new Float64Array(16);
  for (const e of g) for (const n of g) {
    const ds = [-(1 - n), 1 - n, -n, n], dt = [-(1 - e), -e, 1 - e, e];
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) {
      xx[4 * a + b] += 0.25 * ds[a] * ds[b]; yy[4 * a + b] += 0.25 * dt[a] * dt[b];
      xy[4 * a + b] += 0.25 * (ds[a] * dt[b] + dt[a] * ds[b]);
    }
  }
  return { xx, yy, xy };
}

function fft2(re: Float64Array, im: Float64Array, nx: number, ny: number, fx: FFT, fy: FFT, sign: number) {
  const m = Math.max(nx, ny), tr = new Float64Array(m), ti = new Float64Array(m);
  for (let j = 0; j < ny; j++) {
    const o = j * nx;
    for (let i = 0; i < nx; i++) { tr[i] = re[o + i]; ti[i] = im[o + i]; }
    fx.transform(tr, ti, sign);
    for (let i = 0; i < nx; i++) { re[o + i] = tr[i]; im[o + i] = ti[i]; }
  }
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) { tr[j] = re[j * nx + i]; ti[j] = im[j * nx + i]; }
    fy.transform(tr, ti, sign);
    for (let j = 0; j < ny; j++) { re[j * nx + i] = tr[j]; im[j * nx + i] = ti[j]; }
  }
}
const pow2 = (n: number) => (n & (n - 1)) === 0 && n >= 4;

export class ConformalChart {
  declare Lx: number; declare Ly: number; declare mx: number; declare my: number; declare hx: number; declare hy: number;
  declare f: Float64Array; declare h: Float64Array;                 // node values of X − s, Z − t
  declare Xs: Float64Array; declare Xt: Float64Array; declare Zs: Float64Array; declare Zt: Float64Array;   // at cell centres
  declare lphi: Float64Array;                                       // 2φ at cell centres (mean e^{2φ} = 1)
  declare p: number; declare sigma: number; declare lambda: number;
  declare sx: number; declare sy: number; declare gam: number;
  declare iters: number[]; declare distortion: number;
  declare metric: MetricFn;

  constructor(metric: MetricFn, Lx: number, Ly: number, mx: number, my: number) {
    if (!pow2(mx) || !pow2(my)) throw new Error('ConformalChart: mx, my must be powers of two');
    this.metric = metric; this.Lx = Lx; this.Ly = Ly; this.mx = mx; this.my = my;
    const hx = this.hx = Lx / mx, hy = this.hy = Ly / my, nc = mx * my;
    const a11 = new Float64Array(nc), a22 = new Float64Array(nc), a12 = new Float64Array(nc), sg = new Float64Array(nc);
    const gE = new Float64Array(nc), gF = new Float64Array(nc), gG = new Float64Array(nc);
    let A = 0, m11 = 0, m22 = 0;
    for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++) {
      const c = j * mx + i, [E, F, G] = metric((i + 0.5) * hx, (j + 0.5) * hy), d = Math.sqrt(Math.max(E * G - F * F, 1e-300));
      a11[c] = G / d; a22[c] = E / d; a12[c] = -F / d; sg[c] = d; gE[c] = E; gF[c] = F; gG[c] = G;
      A += d; m11 += a11[c]; m22 += a22[c];
    }
    const area = A / nc;   // surface area per unit chart area
    m11 /= nc; m22 /= nc;
    const K = elementMatrices(), kx = hy / hx, ky = hx / hy;
    const nodes = (c: number) => {
      const i = c % mx, j = (c - i) / mx, i1 = (i + 1) % mx, j1 = (j + 1) % my;
      return [j * mx + i, j * mx + i1, j1 * mx + i, j1 * mx + i1];
    };
    const idx = new Int32Array(4 * nc);
    for (let c = 0; c < nc; c++) idx.set(nodes(c), 4 * c);
    // element product: out += K_c · loc
    const elem = (c: number, loc: number[], out: Float64Array, sign: number) => {
      const p = a11[c] * kx, q = a22[c] * ky, r = a12[c];
      for (let a = 0; a < 4; a++) {
        let s = 0;
        for (let b = 0; b < 4; b++) s += (p * K.xx[4 * a + b] + q * K.yy[4 * a + b] + r * K.xy[4 * a + b]) * loc[b];
        out[idx[4 * c + a]] += sign * s;
      }
    };
    // assembled 9-point stencil per node (offsets (dx, dy) ∈ {−1, 0, 1}², index 3(dy + 1) + dx + 1)
    const st = new Float64Array(9 * nc), off = [[0, 0], [1, 0], [0, 1], [1, 1]];
    for (let c = 0; c < nc; c++) {
      const p = a11[c] * kx, q = a22[c] * ky, r = a12[c];
      for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++)
        st[9 * idx[4 * c + a] + 3 * (off[b][1] - off[a][1] + 1) + off[b][0] - off[a][0] + 1] += p * K.xx[4 * a + b] + q * K.yy[4 * a + b] + r * K.xy[4 * a + b];
    }
    const apply = (u: Float64Array, out: Float64Array) => {
      for (let j = 0; j < my; j++) {
        const r0 = ((j + my - 1) % my) * mx, r1 = j * mx, r2 = ((j + 1) % my) * mx;
        for (let i = 0; i < mx; i++) {
          const im = (i + mx - 1) % mx, ip = (i + 1) % mx, o = 9 * (r1 + i);
          out[r1 + i] = st[o] * u[r0 + im] + st[o + 1] * u[r0 + i] + st[o + 2] * u[r0 + ip]
            + st[o + 3] * u[r1 + im] + st[o + 4] * u[r1 + i] + st[o + 5] * u[r1 + ip]
            + st[o + 6] * u[r2 + im] + st[o + 7] * u[r2 + i] + st[o + 8] * u[r2 + ip];
        }
      }
    };
    // FFT preconditioner: the constant-coefficient Q1 operator with the mean coefficients
    const fx = new FFT(mx), fy = new FFT(my), sym = new Float64Array(nc);
    for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++) {
      const cx = Math.cos(2 * Math.PI * i / mx), cy = Math.cos(2 * Math.PI * j / my);
      const l = m11 * kx * (2 - 2 * cx) * (2 + cy) / 3 + m22 * ky * (2 - 2 * cy) * (2 + cx) / 3;
      sym[j * mx + i] = i === 0 && j === 0 ? 0 : 1 / l;
    }
    // both problems in lockstep: the real symbol preconditions a packed pair (rX + i·rZ) with one complex FFT
    const pre = (ra: Float64Array, rb: Float64Array, za: Float64Array, zb: Float64Array) => {
      za.set(ra); zb.set(rb);
      fft2(za, zb, mx, my, fx, fy, -1);
      for (let c = 0; c < nc; c++) { za[c] *= sym[c] / nc; zb[c] *= sym[c] / nc; }
      fft2(za, zb, mx, my, fx, fy, 1);
    };
    const dot = (a: Float64Array, b: Float64Array) => { let s = 0; for (let i = 0; i < nc; i++) s += a[i] * b[i]; return s; };
    this.iters = [];
    // tolerance floor: a right side that vanishes (X = s on a surface of revolution) is solved by x = 0
    let diag = 0; for (let c = 0; c < nc; c++) diag += st[9 * c + 4] / nc;
    const floor = 1e-14 * diag * Math.max(hx, hy) * Math.sqrt(nc);
    const solve2 = (lins: number[][]) => {
      const st = lins.map((lin) => {
        const b = new Float64Array(nc);
        for (let c = 0; c < nc; c++) elem(c, lin, b, -1);
        return { x: new Float64Array(nc), r: b.slice(), z: new Float64Array(nc), p: new Float64Array(nc), Ap: new Float64Array(nc),
          rz: 0, tol: Math.max(1e-11 * Math.sqrt(dot(b, b)), floor), k: 0, done: false };
      });
      pre(st[0].r, st[1].r, st[0].z, st[1].z);
      for (const q of st) { q.p.set(q.z); q.rz = dot(q.r, q.z); q.done = !(q.rz > 0) || Math.sqrt(dot(q.r, q.r)) < q.tol; }
      for (let it = 0; it < 1000 && !st.every((q) => q.done); it++) {
        for (const q of st) {
          if (q.done) continue;
          apply(q.p, q.Ap);
          const al = q.rz / dot(q.p, q.Ap);
          for (let i = 0; i < nc; i++) { q.x[i] += al * q.p[i]; q.r[i] -= al * q.Ap[i]; }
          q.k++;
          if (Math.sqrt(dot(q.r, q.r)) < q.tol) q.done = true;
        }
        pre(st[0].r, st[1].r, st[0].z, st[1].z);
        for (const q of st) {
          if (q.done) continue;
          const rz1 = dot(q.r, q.z), be = rz1 / q.rz; q.rz = rz1;
          for (let i = 0; i < nc; i++) q.p[i] = q.z[i] + be * q.p[i];
        }
      }
      return st.map((q) => {
        this.iters.push(q.k);
        let mean = 0; for (let i = 0; i < nc; i++) mean += q.x[i]; mean /= nc;
        for (let i = 0; i < nc; i++) q.x[i] -= mean;
        return q.x;
      });
    };
    const linX = [0, hx, 0, hx], linZ = [0, 0, hy, hy];
    const [f, h] = solve2([linX, linZ]);
    this.f = f; this.h = h;
    // Dirichlet forms D(U, V) = ∫ ⟨dU, dV⟩_g dA, with the linear parts
    const form = (fu: Float64Array, lu: number[], fv: Float64Array, lv: number[]) => {
      let s = 0;
      const out = new Float64Array(4), lu1 = [0, 0, 0, 0], lv1 = [0, 0, 0, 0];
      for (let c = 0; c < nc; c++) {
        for (let a = 0; a < 4; a++) { lu1[a] = fu[idx[4 * c + a]] + lu[a]; lv1[a] = fv[idx[4 * c + a]] + lv[a]; }
        const p = a11[c] * kx, q = a22[c] * ky, r = a12[c];
        for (let a = 0; a < 4; a++) {
          let t = 0;
          for (let b = 0; b < 4; b++) t += (p * K.xx[4 * a + b] + q * K.yy[4 * a + b] + r * K.xy[4 * a + b]) * lv1[b];
          out[a] = t;
        }
        for (let a = 0; a < 4; a++) s += lu1[a] * out[a];
      }
      return s;
    };
    const dXX = form(f, linX, f, linX), dXZ = form(f, linX, h, linZ), dZZ = form(h, linZ, h, linZ);
    const det = dXX * dZZ - dXZ * dXZ;
    this.p = -Lx * Ly * dXZ / det; this.sigma = Lx * Ly * dXX / det;
    if (Math.abs(this.p) < 1e-10 * this.sigma) this.p = 0;   // a reflection-symmetric metric (every cover): exactly rectangular
    this.lambda = 2 * Math.PI / Math.sqrt(this.sigma);
    this.sx = Lx / Math.sqrt(this.sigma); this.sy = Ly * Math.sqrt(this.sigma); this.gam = this.p;
    // cell-centred Jacobians, conformal factor and the distortion of the map (1 = conformal)
    this.Xs = new Float64Array(nc); this.Xt = new Float64Array(nc); this.Zs = new Float64Array(nc); this.Zt = new Float64Array(nc);
    this.lphi = new Float64Array(nc);
    let dist = 0;
    const e2p = new Float64Array(nc);
    for (let c = 0; c < nc; c++) {
      const [n0, n1, n2, n3] = idx.subarray(4 * c, 4 * c + 4);
      const Xs = 1 + (f[n1] - f[n0] + f[n3] - f[n2]) / (2 * hx), Xt = (f[n2] - f[n0] + f[n3] - f[n1]) / (2 * hy);
      const Zs = (h[n1] - h[n0] + h[n3] - h[n2]) / (2 * hx), Zt = 1 + (h[n2] - h[n0] + h[n3] - h[n1]) / (2 * hy);
      this.Xs[c] = Xs; this.Xt[c] = Xt; this.Zs[c] = Zs; this.Zt[c] = Zt;
      e2p[c] = sg[c] / (area * (Xs * Zt - Xt * Zs));
      // pulled-back flat metric of (X, Y) against g: ratio of the eigenvalues of g⁻¹M
      const Ys = this.p * Xs + this.sigma * Zs, Yt = this.p * Xt + this.sigma * Zt;
      const M11 = Xs * Xs + Ys * Ys, M12 = Xs * Xt + Ys * Yt, M22 = Xt * Xt + Yt * Yt;
      const dg = gE[c] * gG[c] - gF[c] * gF[c];
      const tr = (gG[c] * M11 - 2 * gF[c] * M12 + gE[c] * M22) / dg, dm = (M11 * M22 - M12 * M12) / dg;
      const disc = Math.sqrt(Math.max(tr * tr / 4 - dm, 0));
      dist = Math.max(dist, Math.sqrt((tr / 2 + disc) / Math.max(tr / 2 - disc, 1e-300)));
    }
    // e2p already has mean 1 over the flow domain (∫e2p dX dZ = ∫√g ds dt / area); its chart mean differs
    for (let c = 0; c < nc; c++) this.lphi[c] = Math.log(e2p[c]);
    this.distortion = dist;
  }

  // bilinear, periodic: node field (nodes at i·hx) or cell field (centres at (i + ½)·hx)
  sample(a: Float64Array, s: number, t: number, cell: boolean) {
    const { mx, my } = this;
    let u = s / this.hx - (cell ? 0.5 : 0), v = t / this.hy - (cell ? 0.5 : 0);
    const i0 = Math.floor(u), j0 = Math.floor(v); u -= i0; v -= j0;
    const i = ((i0 % mx) + mx) % mx, j = ((j0 % my) + my) % my, i1 = (i + 1) % mx, j1 = (j + 1) % my;
    return (1 - v) * ((1 - u) * a[j * mx + i] + u * a[j * mx + i1]) + v * ((1 - u) * a[j1 * mx + i] + u * a[j1 * mx + i1]);
  }
  // (X, Z), their Jacobian, and 2φ at a chart point (s, t may lie outside the cover: X, Z continue linearly)
  at(s: number, t: number) {
    return {
      X: s + this.sample(this.f, s, t, false), Z: t + this.sample(this.h, s, t, false),
      Xs: this.sample(this.Xs, s, t, true), Xt: this.sample(this.Xt, s, t, true),
      Zs: this.sample(this.Zs, s, t, true), Zt: this.sample(this.Zt, s, t, true),
      lphi: this.sample(this.lphi, s, t, true),
    };
  }
  // index fractions (X/Lx, Z/Ly) of a chart point, its β = e^{−2φ}, and the flow velocity → chart velocity matrix
  toFlow(s: number, t: number) {
    const m = this.at(s, t), L = this.lambda;
    const j11 = L * m.Xs, j12 = L * m.Xt, j21 = L * (this.p * m.Xs + this.sigma * m.Zs), j22 = L * (this.p * m.Xt + this.sigma * m.Zt);
    const d = j11 * j22 - j12 * j21;
    return { a: m.X / this.Lx, b: m.Z / this.Ly, beta: Math.exp(-m.lphi), inv: [j22 / d, -j12 / d, -j21 / d, j11 / d] };
  }
  // the chart point with index fractions (a, b): Newton on the bilinear map from the linear guess
  fromFlow(a: number, b: number) {
    const X = a * this.Lx, Z = b * this.Ly;
    let s = X, t = Z;
    for (let k = 0; k < 40; k++) {
      const m = this.at(s, t), rx = X - m.X, rz = Z - m.Z;
      if (Math.abs(rx) + Math.abs(rz) < 1e-13) break;
      const d = m.Xs * m.Zt - m.Xt * m.Zs;
      let ds = (m.Zt * rx - m.Xt * rz) / d, dt = (-m.Zs * rx + m.Xs * rz) / d;
      const step = Math.hypot(ds / this.hx, dt / this.hy);
      if (step > 4) { ds *= 4 / step; dt *= 4 / step; }
      s += ds; t += dt;
    }
    return [s, t];
  }

  // Static fields of the surface vorticity equation on an nx × ny flow grid (index (i, j) ↔ (X/Lx, Z/Ly) =
  // (i/nx, j/ny)), packed as vec2 slots for the solver: (β, Δβ), (∂Xβ, ∂Yβ), (K, 0), (∂XK, ∂YK), in flow units.
  // Derivatives come from central differences on the regular chart grid (K = −Δ_g φ there), mapped by the chart
  // Jacobian and interpolated, so no derivative of an interpolant is taken; Δφ = −e^{2φ}K by Gauss's equation.
  fields(nx: number, ny: number) {
    const { mx, my, hx, hy } = this, nc = mx * my, ph = this.lphi.map((v) => 0.5 * v);
    const cell = (i: number, j: number) => ((j + my) % my) * mx + ((i + mx) % mx);
    const ds = (a: Float64Array, i: number, j: number) => (a[cell(i + 1, j)] - a[cell(i - 1, j)]) / (2 * hx);
    const dt = (a: Float64Array, i: number, j: number) => (a[cell(i, j + 1)] - a[cell(i, j - 1)]) / (2 * hy);
    const a11 = new Float64Array(nc), a12 = new Float64Array(nc), a22 = new Float64Array(nc), sg = new Float64Array(nc);
    let area = 0;
    for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++) {
      const c = j * mx + i, [E, F, G] = this.metric((i + 0.5) * hx, (j + 0.5) * hy), d = Math.sqrt(E * G - F * F);
      a11[c] = G / d; a12[c] = -F / d; a22[c] = E / d; sg[c] = d; area += d / nc;
    }
    const ps = new Float64Array(nc), pt = new Float64Array(nc), Fs = new Float64Array(nc), Ft = new Float64Array(nc);
    for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++) {
      const c = j * mx + i; ps[c] = ds(ph, i, j); pt[c] = dt(ph, i, j);
      Fs[c] = a11[c] * ps[c] + a12[c] * pt[c]; Ft[c] = a12[c] * ps[c] + a22[c] * pt[c];
    }
    // K in flow units (area (2π)² per chart): K_g·area/(2π)²
    const K = new Float64Array(nc), unit = area / (4 * Math.PI * Math.PI);
    for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++) { const c = j * mx + i; K[c] = -(ds(Fs, i, j) + dt(Ft, i, j)) / sg[c] * unit; }
    const Ks = new Float64Array(nc), Kt = new Float64Array(nc);
    for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++) { const c = j * mx + i; Ks[c] = ds(K, i, j); Kt[c] = dt(K, i, j); }
    const n2 = nx * ny, phi = new Float64Array(n2), beta = new Float64Array(n2), Kf = new Float64Array(n2);
    const coef = new Float32Array(8 * n2);
    let m = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const [s, t] = this.fromFlow(i / nx, j / ny), q = this.toFlow(s, t), [i00, i01, i10, i11] = q.inv, c = j * nx + i;
      const S = (a: Float64Array) => this.sample(a, s, t, true);
      const fs = S(ps), ft = S(pt), ks = S(Ks), kt = S(Kt);
      const px = i00 * fs + i10 * ft, py = i01 * fs + i11 * ft;
      phi[c] = S(ph); Kf[c] = S(K); m += Math.exp(2 * phi[c]);
      coef[2 * n2 + 2 * c] = px; coef[2 * n2 + 2 * c + 1] = py;                       // ∇φ for now
      coef[6 * n2 + 2 * c] = i00 * ks + i10 * kt; coef[6 * n2 + 2 * c + 1] = i01 * ks + i11 * kt;
    }
    m /= n2;   // ≈ 1 (sampling error): renormalize the area exactly, K scaling with it
    let bmax = 0;
    for (let c = 0; c < n2; c++) {
      phi[c] -= 0.5 * Math.log(m);
      const b = beta[c] = Math.exp(-2 * phi[c]), px = coef[2 * n2 + 2 * c], py = coef[2 * n2 + 2 * c + 1];
      Kf[c] *= m; coef[6 * n2 + 2 * c] *= m; coef[6 * n2 + 2 * c + 1] *= m;
      coef[2 * c] = b; coef[2 * c + 1] = 4 * b * (px * px + py * py) + 2 * Kf[c];
      coef[2 * n2 + 2 * c] = -2 * b * px; coef[2 * n2 + 2 * c + 1] = -2 * b * py;
      coef[4 * n2 + 2 * c] = Kf[c];
      bmax = Math.max(bmax, b);
    }
    return { coef, beta, K: Kf, phi, nuc: bmax };
  }

  // Resampling table for an MX × MY grid on the cover chart (node (i, j) at s = i·Lx/MX, t = j·Ly/MY), 8 floats a
  // node: flow index coordinates (i, j) of the point, β, 0; and 2π·∂(s, t)/∂(X, Y) row-major, so that the chart
  // velocity in units of 2π per chart length is that matrix times β·(u, v) of the flow.
  table(MX: number, MY: number, nx: number, ny: number) {
    const out = new Float32Array(8 * MX * MY);
    for (let j = 0; j < MY; j++) for (let i = 0; i < MX; i++) {
      const q = this.toFlow(i * this.Lx / MX, j * this.Ly / MY), o = 8 * (j * MX + i);
      out[o] = q.a * nx; out[o + 1] = q.b * ny; out[o + 2] = q.beta;
      for (let k = 0; k < 4; k++) out[o + 4 + k] = 2 * Math.PI * q.inv[k];
    }
    return out;
  }
}

// Cover charts of the chemistry chart [0, 1)²: 0 plain torus, 1 Klein bottle (2 × 1; (s + 1, −t)),
// 2 Möbius strip (2 × 2; walls t = 0, 1 by reflection, (s + 1, 1 − t)). The metric of the cover point.
export function coverMetric(chart: MetricFn, cover: number): { metric: MetricFn, Lx: number, Ly: number } {
  if (!cover) return { metric: chart, Lx: 1, Ly: 1 };
  const Ly = cover === 2 ? 2 : 1;
  return { Lx: 2, Ly, metric: (s, t) => {
    let flip = false;
    s = ((s % 2) + 2) % 2; t = ((t % Ly) + Ly) % Ly;
    if (s >= 1) { s -= 1; t = cover === 2 ? 1 - t : (1 - t + 1) % 1; flip = true; }
    if (cover === 2) { t = ((t % 2) + 2) % 2; if (t > 1) { t = 2 - t; flip = !flip; } }
    const [E, F, G] = chart(s, t);
    return [E, flip ? -F : F, G];
  } };
}
