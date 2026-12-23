// Fixed-step simulation driver: physics at 600 Hz, flight computer at 120 Hz.
import { Bike } from './bike.js';
import { FCS } from './fcs.js';
import { calm } from './wind.js';

export const PHYS_HZ = 600, SUB = 5;   // 5 physics steps per control tick
const H = 1 / PHYS_HZ;

export class Sim {
  constructor(wind = calm) {
    this.bike = new Bike();
    this.fcs = new FCS(this.bike);
    this.wind = wind;
    this.windW = [0, 0, 0];
    this.acc = 0; this.t = 0;
    this.prev = { p: [0, 0, 0], q: [1, 0, 0, 0], v: [0, 0, 0] };      // the bike one tick ago (js/sim/chase.js draws between the two)
    this.keep();
  }
  keep() { const b = this.bike, a = this.prev; for (let i = 0; i < 3; i++) { a.p[i] = b.p[i]; a.v[i] = b.v[i]; } for (let i = 0; i < 4; i++) a.q[i] = b.q[i]; }
  get alpha() { return this.acc / (SUB * H); }
  reset(pos, yaw, speed = 0) { this.bike.reset(pos, yaw, speed); this.fcs.reset(); this.acc = 0; this.keep(); }
  // one control tick (1/120 s)
  tick(inp) {
    const b = this.bike;
    this.keep();
    this.windW = this.wind(b.p, this.t, b.agl);
    const cmd = this.fcs.update(SUB * H, inp);
    for (let i = 0; i < SUB; i++) b.step(H, cmd, this.windW);
    this.t += SUB * H;
  }
  // advance by a variable frame time; returns number of ticks run
  advance(dt, inp, onTick) {
    this.acc += Math.min(dt, 0.1);
    let n = 0;
    while (this.acc >= SUB * H) { this.tick(inp); this.acc -= SUB * H; n++; if (onTick) onTick(); }
    return n;
  }
}
