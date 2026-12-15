// Digital stick. A tap gives a correction, sustained pressure reaches the
// mechanical stop. The 120 Hz controller already damps release and reversal.
export class Stick {
  reset() { this.turn = this.pitch = 0; }
  constructor() { this.reset(); }
  axis(name, value, dt, rise) {
    if (!value) return this[name] = 0;
    const held = Math.max(0, this[name] * value);
    this[name] = value * Math.min(rise, held + dt);
    const x = Math.min(1, (held + dt * 0.5) / rise);
    return value * (0.34 + 0.66 * x * x * (3 - 2 * x));
  }
}

// Exact critically damped spring for a piecewise constant target, in metres
// relative to the bike. Lag in world space would grow with speed and frame time.
export class Boom {
  constructor() { this.offset = [0,0,0]; this.rate = [0,0,0]; }
  follow(out, target, origin, dt, snap) {
    for (let i = 0; i < 3; i++) {
      const to = target.getComponent(i) - origin[i];
      const x = snap ? 0 : this.offset[i] - to;
      const w = i === 1 ? 19 : 23, decay = Math.exp(-w * dt);
      const a = (snap ? 0 : this.rate[i]) + w * x;
      this.offset[i] = to + (x + a * dt) * decay;
      this.rate[i] = (a * (1 - w * dt) - w * x) * decay;
      out.setComponent(i, origin[i] + this.offset[i]);
    }
  }
}
