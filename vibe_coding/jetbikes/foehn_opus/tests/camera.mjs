// The chase camera and the drawing between two steps of the physics (js/sim/chase.js), and the easing of
// the keys. Measured beside the camera of the original game, on the same flight.  node tests/camera.mjs
import { loadWorld, deg } from './util.mjs';
import { Sim } from '../js/sim/sim.js';
import { ChaseRig, poseBetween, easeKey } from '../js/sim/chase.js';
import { len, yprOf, lerp } from '../js/sim/vmath.js';
loadWorld();
let bad = 0; const ok = (c, name, info = '') => { console.log(`${c ? 'ok  ' : 'FAIL'} ${name} ${info}`); if (!c) bad++; };
const DUR = 4;
// a flight at 126 m/s seen at a given frame rate: how unevenly does the bike advance from frame to frame?
function uneven(hz, between, jitter = 0) {
  const s = new Sim(); s.reset([2500, 2400, 1500], 0, 95); const o = { p: [0, 0, 0], q: [1, 0, 0, 0], v: [0, 0, 0] };
  let last = null, m = 0, sum = 0, n = 0; const inp = { turn: 0, pitch: 0, vt: 95, noFloor: true };
  for (let i = 0; i < 2 * hz; i++) {
    const dt = 1 / hz; s.advance(dt, inp); const p = between ? poseBetween(s, o).p.slice() : s.bike.p.slice();
    if (last && i > hz / 2) { const v = Math.hypot(p[0] - last[0], p[1] - last[1], p[2] - last[2]) / dt / len(s.bike.v); sum += (v - 1) ** 2; m = Math.max(m, Math.abs(v - 1)); n++; } last = p;
  }
  return [Math.sqrt(sum / n), m];
}
for (const hz of [60, 75, 144]) { const a = uneven(hz, false), b = uneven(hz, true); ok(b[1] < 0.02, `${hz} Hz: speed of the bike on the screen, frame to frame`, `original ±${(100 * a[1]).toFixed(0)}%, here ±${(100 * b[1]).toFixed(1)}%`); }
// a flight with turns, seen through the rig
function fly(hz, V0, stick) {
  const s = new Sim(); s.reset([2500, 2400, 1500], 0, V0); const rig = new ChaseRig(), o = { p: [0, 0, 0], q: [1, 0, 0, 0], v: [0, 0, 0] }, tr = [];
  for (let i = 0; i < DUR * hz; i++) {
    const t = i / hz; s.advance(1 / hz, { turn: stick(t), pitch: 0, vt: V0, noFloor: true }); poseBetween(s, o);
    const b = { p: o.p, q: o.q, v: o.v, acc: s.bike.acc, abOut: s.bike.abOut }, V = len(b.v), d = b.v.map((x) => x / V), r = rig.update(1 / hz, b, [d[0], d[1] * 0.6, d[2]], yprOf(b.q)[2], false);
    tr.push({ t, off: r.off.slice(), look: r.look.slice(), dist: r.dist, dir: d, roll: r.roll, p: o.p.slice() });
  }
  return tr;
}
const turn = (t) => (t > 0.5 && t < 2.5 ? 1 : 0), ang = (a, b) => Math.acos(Math.min(1, (a[0] * b[0] + a[2] * b[2]) / Math.hypot(a[0], a[2]) / Math.hypot(b[0], b[2])));
for (const V of [30, 60, 100]) {
  const T = fly(60, V, turn), late = Math.max(...T.map((q) => ang(q.off.map((x) => -x), q.dir))), rem = ang(T[T.length - 1].off.map((x) => -x), T[T.length - 1].dir);
  ok(late > 0.05 && late < 0.55, `${V * 3.6} km/h, full turn: the camera comes round late`, `by ${deg(late).toFixed(0)}° at most, ${deg(rem).toFixed(1)}° left at the end`);
  const dd = T.map((q) => q.dist); ok(Math.min(...dd) >= 3.6 && Math.max(...dd) < 10, `  and keeps its distance`, `${Math.min(...dd).toFixed(1)} to ${Math.max(...dd).toFixed(1)} m`);
  // the same picture at any frame rate
  const U = fly(144, V, turn), a = T[T.length - 1], b = U[U.length - 1]; ok(Math.hypot(...a.off.map((x, i) => x - b.off[i])) < 0.25, '  the same at 60 and 144 frames a second', `${Math.hypot(...a.off.map((x, i) => x - b.off[i])).toFixed(2)} m apart`);
}
// the keys: what a tap does, and what a held key does
const course = (press, ease, V = 60) => {
  const s = new Sim(); s.reset([2500, 2400, 1500], 0, V); const hd = () => Math.atan2(-s.bike.v[2], s.bike.v[0]); let x = 0, t90 = 0; const h0 = hd();
  for (let i = 0; i < 60 * 5; i++) { x = easeKey(x, i / 60 < press ? 1 : 0, ease, 1 / 60); s.advance(1 / 60, { turn: x, pitch: 0, vt: V, noFloor: true }); const d = Math.abs(Math.atan2(Math.sin(hd() - h0), Math.cos(hd() - h0))); if (!t90 && d > Math.PI / 2) t90 = i / 60; }
  return [deg(Math.abs(Math.atan2(Math.sin(hd() - h0), Math.cos(hd() - h0)))), t90];
};
for (const ms of [50, 100, 200]) { const a = course(ms / 1000, 0)[0], b = course(ms / 1000, 0.13)[0]; ok(ms < 150 ? b < a : b < a * 1.1, `a tap of ${ms} ms at 216 km/h turns the course`, `original ${a.toFixed(1)}°, here ${b.toFixed(1)}°`); }
{ const a = course(9, 0)[1], b = course(9, 0.13)[1]; ok(b - a < 0.1, 'a held key: a quarter turn at 216 km/h', `original ${a.toFixed(2)} s, here ${b.toFixed(2)} s`); }
ok(easeKey(0.8, -1, 0.13, 1 / 60) < -0.29, 'the other key answers at once');
console.log(bad ? `${bad} FAILED` : 'ALL PASS'); process.exit(bad ? 1 : 0);
