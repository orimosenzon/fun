// The camera that follows the bike, as a thing with weight. Its place is worked out relative to the
// bike (never smoothed in the world, where a smoothed point falls behind by more the faster one
// flies), and four small springs move it there:
//   - it looks along the path, but its direction arrives late: in a turn the bike shows its flank
//     and leans into the picture before the view comes round,
//   - acceleration leaves it behind and braking lets the bike come closer; pulling up presses it down,
//   - it looks a little into the turn, to where the bike will be,
//   - the horizon tilts with the bank.
// Free of any DOM, so tests/camera.mjs can measure it.
import { clamp, lerp, qrot, len } from './vmath.js';

// critically damped spring: x follows to with time constant t (exact for any dt)
function spring(s, i, to, t, dt) {
  const w = 2 / Math.max(t, 1e-3), x = s.x[i] - to, e = Math.exp(-w * dt), k = (s.v[i] + w * x) * dt;
  s.v[i] = (s.v[i] - w * k) * e; s.x[i] = to + (x + k) * e; return s.x[i];
}
export const CHASE = { lag: 0.17, lagFast: 0.27, back: 0.085, sink: 0.022, lead: 0.30, roll: 0.34, fov: 57, fovSpeed: 19, fovBoost: 8 };

export class ChaseRig {
  constructor() { this.s = { x: new Float64Array(12), v: new Float64Array(12) }; this.dir = [1, 0, 0]; this.fresh = true; this.t = 0; this.out = { off: [0, 0, 0], look: [1, 0, 0], roll: 0, dist: 5, shake: [0, 0, 0], twist: 0 }; }
  reset() { this.fresh = true; }
  // dir: where the bike is going (unit vector), roll: its bank, close: the near camera, up: height of the camera over the bike
  update(dt, b, dir, roll, close, k = 1) {
    const s = this.s, V = len(b.v), o = this.out;
    if (this.fresh) { s.x.fill(0); s.v.fill(0); s.x[0] = dir[0]; s.x[1] = dir[1]; s.x[2] = dir[2]; s.x[5] = roll; this.last = dir.slice(); this.fresh = false; }
    if (dt > 0) {
      const lag = lerp(CHASE.lag, CHASE.lagFast, clamp((V - 20) / 80, 0, 1)) * (close ? 0.7 : 1);
      for (let i = 0; i < 3; i++) spring(s, i, dir[i], lag, dt);
      const a = b.acc, along = clamp(a[0] * dir[0] + a[1] * dir[1] + a[2] * dir[2], -22, 22);
      spring(s, 3, along * CHASE.back * (close ? 0.45 : 1), 0.38, dt);
      spring(s, 4, clamp(a[1], -25, 25) * CHASE.sink, 0.22, dt);
      spring(s, 5, roll, 0.16, dt);
      // how fast the path turns: the look goes ahead of it by CHASE.lead seconds
      const L = this.last; for (let i = 0; i < 3; i++) { spring(s, 6 + i, clamp((dir[i] - L[i]) / dt, -1.6, 1.6), 0.22, dt); L[i] = dir[i]; }
      spring(s, 9, b.abOut, 0.25, dt);
      this.t += dt;
    }
    const x = s.x, l = Math.hypot(x[0], x[1], x[2]) || 1, d = [x[0] / l, x[1] / l, x[2] / l];
    const dist = (close ? 3.0 + V * 0.004 : 4.4 + V * 0.0165) + x[3] + 0.5 * x[9] * (close ? 0.4 : 1);
    o.dist = Math.max(close ? 2.2 : 3.6, dist);
    o.off[0] = -d[0] * o.dist; o.off[1] = -d[1] * o.dist - x[4]; o.off[2] = -d[2] * o.dist;
    const q = CHASE.lead * k, y = [dir[0] + x[6] * q, dir[1] + x[7] * q * 0.6, dir[2] + x[8] * q], m = Math.hypot(y[0], y[1], y[2]) || 1;
    o.look[0] = y[0] / m; o.look[1] = y[1] / m; o.look[2] = y[2] / m;
    o.roll = x[5] * CHASE.roll;
    return o;
  }
  // the lens: wider with speed (most of it early, where speed is hardest to see), and it jumps with the after-burner
  fov(V, ab, rush) { return CHASE.fov + CHASE.fovSpeed * (1 - Math.exp(-V / 62)) + CHASE.fovBoost * ab + 3 * rush; }
}

// A hand-held tremble: smooth noise of a few frequencies, the same whatever the frame rate. amp in metres.
export function tremble(t, amp, out) {
  const n = (a, b, c) => 0.5 * Math.sin(t * a + 1.3 * c) + 0.32 * Math.sin(t * b + 2.1 * c) + 0.18 * Math.sin(t * (a + b) * 1.37 + 0.7 * c);
  out[0] = amp * n(39, 61, 1); out[1] = amp * n(47, 71, 2); out[2] = amp * n(43, 67, 3); return out;
}

// what is drawn lies between the last two steps of the physics, wherever the frame falls between them
export function poseBetween(sim, out) {
  const b = sim.bike, u = clamp(sim.alpha, 0, 1), a = sim.prev, p = b.p, q = b.q, v = b.v;
  for (let i = 0; i < 3; i++) { out.p[i] = a.p[i] + (p[i] - a.p[i]) * u; out.v[i] = a.v[i] + (v[i] - a.v[i]) * u; }
  const sg = a.q[0] * q[0] + a.q[1] * q[1] + a.q[2] * q[2] + a.q[3] * q[3] < 0 ? -1 : 1; let l = 0;
  for (let i = 0; i < 4; i++) { out.q[i] = a.q[i] * sg + (q[i] - a.q[i] * sg) * u; l += out.q[i] * out.q[i]; }
  l = 1 / Math.sqrt(l || 1); for (let i = 0; i < 4; i++) out.q[i] *= l;
  return out;
}

// A key is all or nothing; a thumb on a stick is not. The key starts the stick at once at a good
// part of its travel and pushes it to the end over the next instants, so a tap is a small correction
// and a held key is still the full turn. Let go, it springs back much faster than it went out.
// ease: seconds to full travel (0: the key as it is).
export function easeKey(x, to, ease, dt) {
  if (ease <= 0) return to;
  if (to === 0) { const s = dt * 4 / ease; return Math.abs(x) <= s ? 0 : x - Math.sign(x) * s; }
  if (x * to < 0) x = 0;                                             // the other way: through the middle at once
  const y = Math.max(Math.abs(x), 0.30) + dt * 0.70 / ease;
  return Math.sign(to) * Math.min(Math.abs(to), y);
}
