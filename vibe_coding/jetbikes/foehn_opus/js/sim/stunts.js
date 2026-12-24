// Tricks in the air, the way they are done on motocross bikes: the machine turns over (flips, rolls,
// spins: flown by the flight computer, stuntLaw in sim/fcs.js) and the rider does things on it that
// nobody should do (the figures of the freestyle riders: hold the key, let go in time). One
// inside the other they multiply, and a chain lasts as long as the next trick comes soon enough.
// Free of any DOM, so tests/stunts.mjs can fly them.
import { clamp, qrot } from './vmath.js';

const D = Math.SQRT1_2;
// what the bike does. axis: in its own frame (x forward, y up, z right); back: a figure that goes out this far (rad) and comes back
export const FLIPS = {
  back: { axis: [0, 0, 1], pts: 300 }, front: { axis: [0, 0, -1], pts: 400 },
  rollR: { axis: [1, 0, 0], pts: 250 }, rollL: { axis: [-1, 0, 0], pts: 250 },
  corkR: { axis: [0.6, 0, 0.8], pts: 450 }, corkL: { axis: [-0.6, 0, 0.8], pts: 450 },
  spinR: { axis: [0, -1, 0], pts: 350 }, spinL: { axis: [0, 1, 0], pts: 350 },
  whipR: { axis: [D, -D * 0.8, D * 0.6], pts: 200, back: 1.45, rate: 0.8 }, whipL: { axis: [-D, D * 0.8, D * 0.6], pts: 200, back: 1.45, rate: 0.8 },
};
for (const k in FLIPS) { const a = FLIPS[k].axis, l = Math.hypot(...a); FLIPS[k].axis = a.map((v) => v / l); }
// what the rider does (the poses themselves are in render/rider.js): points for the first moment and for every second held,
// and how much of the stick is left while the hands are away from the bars
export const POSES = [
  null,
  { id: 'superman', pts: 150, hold: 260, hands: 0.75 },
  { id: 'nohander', pts: 120, hold: 220, hands: 0.45 },
  { id: 'nacnac', pts: 110, hold: 180, hands: 1 },
  { id: 'cancan', pts: 110, hold: 180, hands: 1 },
  { id: 'heelclicker', pts: 160, hold: 240, hands: 0.9 },
  { id: 'hart', pts: 220, hold: 320, hands: 0.7 },
  { id: 'cliff', pts: 240, hold: 340, hands: 0.35 },
  { id: 'rocksolid', pts: 320, hold: 460, hands: 0.25 },
];
export const CHAIN = 2.6;             // s: how long a chain waits for the next trick
const OUT = 0.34, IN = 0.26, FULL = 0.86;     // s to get into a pose and out of it; from here on it counts

export class Stunts {
  constructor(game) { this.g = game; this.best = 0; this.reset(); }
  reset() {
    this.chain = []; this.mult = 0; this.pts = 0; this.left = 0; this.cur = null; this.held = 0; this.want = 0; this.flips = 0; this.airT = 0;
    const b = this.g.bike; if (b) { b.pose = 0; b.poseK = 0; }
  }
  // the bike turns over. A second call while it turns: once more round.
  flip(kind) {
    const g = this.g, f = g.sim.fcs, d = FLIPS[kind];
    if (g.state !== 'fly' || !d) return false;
    if (f.stunt) return f.stunt.kind === kind && f.moreStunt();
    const why = f.startStunt({ kind, axis: d.axis, back: d.back, rate: d.rate });
    if (why) { g.emit('stunt', { no: why }); return false; }
    this.flips++; g.emit('stunt', { go: kind });
    return true;
  }
  // the rider's own figure, for as long as it is asked for (0: back on the seat)
  pose(i) { this.want = this.g.state === 'fly' && POSES[i] ? i : 0; }
  add(id, pts, n = 1) {
    const e = { id, n, with: null };
    // the same thing twice in one chain is worth less each time; something new makes everything worth more
    const again = this.chain.filter((c) => c.id === id).length;
    this.pts += pts / (1 + again); if (!again) this.mult++;
    this.chain.push(e); this.left = CHAIN;
    this.g.emit('trick', { kind: id, n, chain: this.chain.map((c) => ({ id: c.id, n: c.n })), pts: Math.round(this.pts), mult: Math.max(1, this.mult) });
    return e;
  }
  close(ok) {
    if (!this.chain.length) return;
    const total = ok ? Math.round(this.pts * Math.max(1, this.mult)) : 0;
    if (ok) { this.g.score += total; if (total > this.best) this.best = total; }
    this.g.emit('chain', { ok, total, n: this.chain.length, mult: Math.max(1, this.mult), best: ok && total === this.best });
    this.chain = []; this.pts = 0; this.mult = 0; this.left = 0;
  }
  // how much of the stick the rider still has (hands off the bars)
  get grip() { const b = this.g.bike, p = POSES[Math.round(b.pose)]; return p ? 1 - (1 - p.hands) * b.poseK : 1; }
  step(dt) {
    const g = this.g, b = g.bike, f = g.sim.fcs;
    if (g.state !== 'fly') { if (this.chain.length) this.close(g.state === 'finished'); b.poseK = Math.max(0, b.poseK - dt / IN); if (!b.poseK) b.pose = 0; f.stuntEnd = null; return; }
    // --- the rider ---
    const ground = b.contactN > 0 || b.agl < 1.2, want = ground ? 0 : this.want;
    if (want && (b.pose === want || b.poseK === 0)) {
      if (b.pose !== want) { b.pose = want; this.held = 0; this.cur = null; }
      b.poseK = Math.min(1, b.poseK + dt / OUT);
      if (b.poseK > FULL) {
        const P = POSES[want];
        if (!this.cur) { this.cur = this.add(P.id, P.pts); this.held = 0; }
        this.held += dt; this.left = CHAIN;
        // (it goes on paying, less and less: three seconds of superman is enough)
        this.pts += P.hold * dt * Math.max(0, 1 - this.held / 3) * (f.stunt ? 1.6 : 1);
      }
    } else if (b.poseK > 0) { b.poseK = Math.max(0, b.poseK - dt / IN); if (b.poseK === 0) { b.pose = 0; this.cur = null; } }
    // --- the bike ---
    if (f.stuntEnd) { const e = f.stuntEnd; f.stuntEnd = null; if (e.ok) this.add(e.kind, FLIPS[e.kind].pts * e.turns * (1 + 0.5 * (e.turns - 1)), e.turns); else this.close(false); }
    // --- the chain ---
    if (this.chain.length) { if (!f.stunt && !(b.poseK > FULL)) this.left -= dt; if (this.left <= 0 || b.contactN > 0) this.close(true); }
  }
}
// which flip a direction of the hand asks for: x to the right, y up (nose up), side: the side-step keys
export function flipFor(x, y, side = 0) {
  if (side) return side > 0 ? 'spinR' : 'spinL';
  if (Math.abs(x) < 0.38 && Math.abs(y) < 0.38) return null;
  const a = Math.atan2(y, x) * 180 / Math.PI;                       // 0 right, 90 up
  if (a > 67.5 && a < 112.5) return 'back';
  if (a > 22.5 && a <= 67.5) return 'corkR';
  if (a >= 112.5 && a < 157.5) return 'corkL';
  if (Math.abs(a) <= 22.5) return 'rollR';
  if (Math.abs(a) >= 157.5) return 'rollL';
  if (a > -67.5 && a < -22.5) return 'whipR';
  if (a < -112.5 && a > -157.5) return 'whipL';
  return 'front';
}
