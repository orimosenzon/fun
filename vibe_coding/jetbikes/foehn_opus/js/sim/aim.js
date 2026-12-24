// Flying with the mouse. Free of any DOM, so tests/mouse.mjs can fly with it.
//
// Ordinary flight: the hand does not push a stick, it points. The mouse moves a mark that stands
// still in the world (a heading and an angle of climb), and this file works the very same stick
// the keys work, just as far as it takes to bring the line of flight onto the mark and no further.
// That is where the precision comes from: a key can only say "turn", a mark says "there".
//   - The line of flight is what is steered, not the nose: a side wind is flown out by itself.
//   - Pushed out to the edge the mark is held there, relative to the bike: a turn that goes on and
//     on (and becomes the hairpin of the full stick) for as long as the hand does not pull it back.
//   - In a hover there is no line of flight: sideways turns the nose, up and down is up and down.
// Aerobatic mode: the hand turns the bike itself. So much of the table is so many degrees of roll
// or of pitch, the bike does them as fast as it can and stops there: a flick is a roll.
import { clamp, lerp, sstep, wrapPi, yprOf } from './vmath.js';
import { G, ENG, thrustOfN } from './bike.js';
import { FEEL, V_MAX, ACRO } from './fcs.js';

export const MOUSE = {
  yaw: 0.0016, pitch: 0.0013,          // rad per pixel of mouse, at sensitivity 1
  edge: 0.50,                          // rad: how far aside the mark goes before it is held there
  up: 0.62, down: -1.0,                // rad: the steepest climb and dive that can be pointed at
  rate: 2.4,                           // 1/s: how eagerly the line of flight follows the mark
  damp: 0.20,                          // s: how far ahead of the turn it looks, to come out of it in time
  still: 0.045,                        // rad: in a hover, this near to level is level
  roll: 0.0062, loop: 0.0048,          // aerobatic mode: rad per pixel
};

export class MouseAim {
  constructor() { this.sens = 1; this.reset(); }
  reset() { this.on = false; this.yaw = 0; this.gam = 0; this.held = 0; this.back = 0; this.acro = false; this.p = [0, 0]; this.trim = 0; }
  // the way the bike is going: its heading over the ground (in a hover: where the nose points), its angle of climb, its speed over the ground
  line(b) {
    const v = b.v, Vh = Math.hypot(v[0], v[2]), nose = yprOf(b.q)[0], k = sstep(5, 14, Vh);
    const psi = Vh > 1 ? nose + k * wrapPi(Math.atan2(-v[2], v[0]) - nose) : nose;
    return { psi, gam: Math.atan2(v[1], Math.max(Vh, 6)) * sstep(4, 12, Vh), Vh };
  }
  // the mark goes to where the bike is flying now (the keys had it, or a new start)
  take(b, yaw = true, pitch = true) { const l = this.line(b); if (yaw) { this.yaw = l.psi; this.held = 0; this.back = 0; } if (pitch) this.gam = Math.abs(l.gam) < 0.03 ? 0 : clamp(l.gam, MOUSE.down, MOUSE.up); }
  drop() { this.on = false; this.p[0] = this.p[1] = 0; this.held = 0; }
  // dx, dy: pixels since the last frame (right and down are positive), flip: up on the table is nose down
  move(dx, dy, b, acro, flip = false) {
    if (!dx && !dy) return;
    if (flip) dy = -dy;
    if (acro !== this.acro) { this.acro = acro; this.p[0] = this.p[1] = 0; this.on = false; }
    if (!this.on) { this.on = true; this.take(b); }
    const s = this.sens;
    if (acro) {
      this.p[0] = clamp(this.p[0] + dx * MOUSE.roll * s, -2 * Math.PI, 2 * Math.PI);
      this.p[1] = clamp(this.p[1] - dy * MOUSE.loop * s, -Math.PI, 2 * Math.PI);
      return;
    }
    const d = dx * MOUSE.yaw * s;
    if (this.held) {
      // held at the edge: it takes a small but clear pull the other way to let go
      this.back = d * this.held < 0 ? this.back + Math.abs(d) : 0;
      if (this.back > 0.012) { this.held = 0; this.back = 0; }
    }
    if (!this.held) {
      this.yaw = wrapPi(this.yaw - d);
      const off = wrapPi(this.line(b).psi - this.yaw);                // to the right is positive
      if (Math.abs(off) >= MOUSE.edge && off * d > 0) this.held = Math.sign(off);
    }
    this.gam = clamp(this.gam - dy * MOUSE.pitch * s, MOUSE.down, MOUSE.up);
  }
  // where the stick goes. null: the mouse has nothing to say
  read(dt, b, acro) {
    if (!this.on) return null;
    if (acro !== this.acro) { this.acro = acro; this.p[0] = this.p[1] = 0; if (acro) { this.on = false; return null; } this.take(b); }
    if (acro) {
      const out = { turn: 0, pitch: 0 }, w = [b.w[0], b.w[2]], max = [FEEL.acroRoll, FEEL.acroPitch], slew = [ACRO.rollSlew, ACRO.pitchSlew];
      for (let i = 0; i < 2; i++) {
        this.p[i] -= w[i] * dt * (this.p[i] || w[i] === 0 ? 1 : 0);
        if (i === 1 && this.p[1] < 0) this.p[1] *= Math.exp(-dt / 1.6);        // (pushing over, only gravity bends the path: what it cannot do is forgotten)
        const a = Math.abs(this.p[i]);
        if (a < 0.03) { this.p[i] = 0; continue; }
        // as fast as it goes, and slowing down in time to stop there
        out[i ? 'pitch' : 'turn'] = Math.sign(this.p[i]) * Math.min(1, Math.sqrt(2 * 0.55 * slew[i] * a) / max[i], 7 * a / max[i]);
      }
      return out;
    }
    const L = this.line(b), V = Math.hypot(L.Vh, b.v[1]);
    // --- sideways ---
    if (this.held) this.yaw = wrapPi(L.psi - this.held * MOUSE.edge);
    // (coming out of the bank takes a moment: aim for where the heading will be by then)
    const phi = Math.acos(Math.min(1, b.mp.m * G / (0.96 * 0.9 * thrustOfN(1, b.sigma) * ENG.ductEta)));
    const rateMax = Math.min(FEEL.yawRate, G * Math.tan(clamp(phi, 0.62, FEEL.bank)) / Math.max(L.Vh, 6));
    const bank = yprOf(b.q)[2], now = -G * Math.tan(clamp(bank, -1.3, 1.3)) / Math.max(L.Vh, 8) * sstep(8, 18, L.Vh);
    const e = wrapPi(this.yaw - L.psi - now * MOUSE.damp);
    const turn = this.held ? this.held : clamp(-e * MOUSE.rate / rateMax, -0.88, 0.88);     // (short of full stick: no hairpin unless it is asked for)
    // --- up and down: the climb or sink that puts the path on the mark, turned back into stick (the laws of sim/fcs.js) ---
    const near = Math.max(0, Math.abs(this.gam) - MOUSE.still) * Math.sign(this.gam);
    // (what is left between the path and the mark is learnt and taken out, slowly, once the path has arrived there)
    const eg = this.gam - L.gam, fast = sstep(9, 18, L.Vh);
    this.trim = clamp(this.trim + (Math.abs(eg) < 0.06 ? 0.5 * eg : -1.5 * this.trim) * fast * dt - (1 - fast) * this.trim * dt, -0.14, 0.14);
    const vz = lerp(8 * clamp(near / 0.5, -1, 1), L.Vh * Math.tan(clamp(this.gam + this.trim + 0.6 * clamp(eg, -0.3, 0.3), -1.15, 0.8)), sstep(6, 16, L.Vh));
    const A = Math.max(8, 0.62 * V);
    let pitch;
    if (vz >= 0) pitch = Math.min(1, vz / A);
    else {
      const B = Math.min(Math.max(L.Vh, 12), Math.sqrt(Math.max(0, V_MAX * V_MAX - L.Vh * L.Vh))), c = (B - A) * sstep(8, 20, b.airspeed) * FEEL.dive, z = -vz;
      pitch = -Math.min(1, Math.abs(c) < 0.01 ? z / A : (-A + Math.sqrt(Math.max(0, A * A + 4 * c * z))) / (2 * c));
    }
    return { turn, pitch };
  }
  // where the mark is in the world, as a direction (for the eye)
  dir() { const c = Math.cos(this.gam); return [Math.cos(this.yaw) * c, Math.sin(this.gam), -Math.sin(this.yaw) * c]; }
}
