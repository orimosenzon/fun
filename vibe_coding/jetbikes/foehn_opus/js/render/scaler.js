// Smooth before sharp: under 56 frames a second the picture gives up some pixels. But only while that
// helps: if fewer pixels did not bring more frames, something else is slow, and the sharpness comes back.
export class Scaler {
  constructor() { this.k = 1; this.calm = 0; this.wait = 10; this.hold = 8; this.trial = null; }
  // fps over the last `dt` seconds -> true when the size changed
  step(fps, dt) {
    const k0 = this.k; this.hold = Math.max(0, this.hold - dt);
    if (this.trial) {
      const t = this.trial; this.trial = null;
      if (fps < 58 && fps < t.fps * 1.04) { this.k = t.k; this.hold = 40; this.calm = 0; return this.k !== k0; }
    }
    if (fps < 56) {
      if (this.hold <= 0 && this.k > 0.6) {
        this.trial = { fps, k: this.k }; if (this.calm < 4) this.wait = Math.min(120, this.wait * 2);
        this.k = Math.max(0.6, this.k * Math.max(0.8, Math.min(0.93, Math.sqrt(fps / 61))));
      }
      this.calm = 0;
    } else if (fps > 58) { this.calm += dt; if (this.calm > this.wait && this.k < 1) { this.k = Math.min(1, this.k + 0.05); this.calm = 0; } }
    return this.k !== k0;
  }
}
