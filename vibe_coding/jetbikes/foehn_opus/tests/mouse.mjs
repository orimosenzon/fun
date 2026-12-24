// Flying with the mouse (js/sim/aim.js): how exactly the line of flight comes onto the mark, the held turn,
// the flick in aerobatic mode, and whole events flown by nothing but a hand that points at the next ring. node tests/mouse.mjs
import { loadWorld, deg } from './util.mjs';
import { Sim } from '../js/sim/sim.js';
import { Game } from '../js/sim/game.js';
import { MouseAim, MOUSE } from '../js/sim/aim.js';
import { buildScenery } from '../js/sim/scenery.js';
import { yprOf, len, qrot, wrapPi, clamp } from '../js/sim/vmath.js';
loadWorld(); buildScenery();
let fail = 0;
const ok = (name, cond, info = '') => { console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${info}`); if (!cond) fail++; };
function start(V, wind) {
  const s = new Sim(); if (wind) s.wind = () => wind; s.reset([2500, 2400, 1500], 0, V || 0.01);
  const o = { s, b: s.bike, V, a: new MouseAim(), t: 0 };
  o.fly = (secs, each, extra = {}) => { for (let i = 0; i < secs * 120; i++) { const m = o.a.read(1 / 120, o.b, s.fcs.aerobatic) || { turn: 0, pitch: 0 }; s.tick({ turn: m.turn, pitch: m.pitch, strafe: 0, vt: V, ...extra }); o.t += 1 / 120; o.m = m; if (each) each(o); } };
  o.fly(3, null, { noFloor: true });
  return o;
}
const px = (rad, k) => rad / k;
// 1. the mark is put aside (and up): the path comes onto it, does not swing past, and stays
// (a dive is a looser thing: there the nose leads the path, sim/fcs.js, and it is held to a degree or two)
for (const V of [15, 30, 55, 90]) for (const [dy, dp] of [[0.35, 0], [-0.1, 0], [0.2, 0.2], [-0.25, -0.3]]) {
  const o = start(V), a = o.a, l0 = a.line(o.b);
  a.move(px(-dy, MOUSE.yaw), px(-dp, MOUSE.pitch), o.b, false);
  let over = 0, tIn = null, worst = 0;
  o.fly(7, () => { const l = a.line(o.b), e = wrapPi(a.yaw - l.psi) * Math.sign(dy), g = a.gam - l.gam; over = Math.max(over, -e); const E = Math.hypot(e, g); if (E > (dp < 0 ? 0.035 : 0.0175)) tIn = null; else if (tIn === null) tIn = o.t - 3; if (o.t > 8.5) worst = Math.max(worst, E); });
  ok(`mark ${deg(dy).toFixed(0)}° aside, ${deg(dp).toFixed(0)}° up, at ${(V * 3.6).toFixed(0)} km/h`, tIn !== null && tIn < (dp < 0 ? 5 : 3) && deg(over) < (dp < 0 ? 3.6 : 0.5) && deg(worst) < (dp < 0 ? 1.8 : 0.3), `within ${dp < 0 ? 2 : 1}° after ${tIn === null ? 'never' : tIn.toFixed(2) + ' s'}, past it by ${deg(over).toFixed(2)}°, then never more than ${deg(worst).toFixed(2)}° off`);
}
{ // 2. a side wind: the path still goes to the mark
  const o = start(45, [0, 0, 9]); o.a.move(1, 0, o.b, false); o.a.yaw = 0; o.a.gam = 0; let worst = 0;
  o.fly(8, () => { if (o.t > 8) worst = Math.max(worst, Math.abs(wrapPi(o.a.line(o.b).psi))); });
  ok('a side wind of 32 km/h is flown out', deg(worst) < 0.6, `${deg(worst).toFixed(2)}° off`);
}
{ // 3. pushed to the edge: a turn that goes on, and a small pull back ends it
  const o = start(50); let turned = 0, last = o.a.line(o.b).psi;
  o.a.move(px(0.8, MOUSE.yaw), 0, o.b, false);
  o.fly(9, () => { const p = o.a.line(o.b).psi; turned += wrapPi(p - last); last = p; });
  const held = o.a.held; o.a.move(-20, 0, o.b, false); o.fly(4);
  ok('held at the edge it keeps turning', held === 1 && turned < -5.5, `${deg(-turned).toFixed(0)}° in 9 s, ${(len(o.b.v) * 3.6).toFixed(0)} km/h`);
  ok('a small pull lets go, and it settles', o.a.held === 0 && Math.abs(wrapPi(o.a.yaw - o.a.line(o.b).psi)) < 0.02 && Math.abs(yprOf(o.b.q)[2]) < 0.05);
}
{ // 4. hover: sideways turns the nose exactly there, almost level is level
  const o = start(0); o.a.move(px(0.45, MOUSE.yaw), 0, o.b, false); const want = o.a.yaw; o.a.gam = 0.03; const y = o.b.p[1]; o.fly(4);
  ok('hover: turns on the spot', Math.abs(wrapPi(yprOf(o.b.q)[0] - want)) < 0.02 && Math.abs(o.b.p[1] - y) < 1.5 && len(o.b.v) < 1, `${deg(wrapPi(yprOf(o.b.q)[0] - want)).toFixed(2)}° off, ${(o.b.p[1] - y).toFixed(2)} m of height`);
}
// 5. aerobatic mode: so many pixels are so many degrees
for (const [what, ang, i, V] of [['a quarter roll', Math.PI / 2, 0, 55], ['a half roll', Math.PI, 0, 55], ['a whole roll', 2 * Math.PI, 0, 55], ['30° of roll', Math.PI / 6, 0, 55], ['a whole loop', 2 * Math.PI, 1, 60]]) {
  const o = start(V); o.s.fcs.setAcro(true); let got = 0, tEnd = 0;
  const n = 12; for (let k = 0; k < n; k++) { if (i) o.a.move(0, -ang / MOUSE.loop / n, o.b, true); else o.a.move(ang / MOUSE.roll / n, 0, o.b, true); o.fly(1 / 60, () => { got += o.b.w[i ? 2 : 0] / 120; }); }
  o.fly(i ? 9 : 2.6, () => { got += o.b.w[i ? 2 : 0] / 120; if (Math.abs(got - ang) > 0.05) tEnd = o.t - 3; });
  ok(`flick: ${what}`, Math.abs(deg(got - ang)) < 4 && o.s.fcs.acro, `${deg(got).toFixed(1)}° in ${tEnd.toFixed(2)} s`);
}
// 6. whole events flown by a hand that points at the next ring (a mark is moved ten times a second, no faster than a hand moves)
for (const id of ['first', 'lake', 'gorge', 'castle']) {
  const g = new Game(); g.windLevel = 1; g.load(id); const a = new MouseAim(), b = g.bike; let t = 0, off = [];
  g.stateT = 0.01; a.on = true; a.take(b);
  while (t < 200 && g.state !== 'finished') {
    const c = g.nextCp, path = g.build.path;
    // (the hand follows the line of the course a second ahead, as the eye of a rider who knows it does)
    let best = 0, bd = 1e18; for (let i = 0; i < path.length; i++) { const q = path[i], d = (q[0] - b.p[0]) ** 2 + (q[1] - b.p[1]) ** 2 + (q[2] - b.p[2]) ** 2; if (d < bd && c && q.s < c.s + 5) { bd = d; best = i; } }
    const V = len(b.v), look = Math.max(9, V * 0.75); let j = best; while (j < path.length - 1 && path[j].s < path[best].s + look) j++;
    let q = path[j]; const land = c && c.type === 'land', dl = c ? Math.hypot(c.p[0] - b.p[0], c.p[2] - b.p[2]) : 0;
    if (land && dl < 160) q = [c.p[0], c.p[1] + (dl > 8 ? 9 : 0), c.p[2]];
    const l = a.line(b), dx = q[0] - b.p[0], dz = q[2] - b.p[2], dh = Math.hypot(dx, dz);
    const wy = l.psi + clamp(wrapPi(Math.atan2(-dz, dx) - l.psi), -0.48, 0.48), wg = clamp(Math.atan2(q[1] - b.p[1], Math.max(dh, 4)), -0.9, 0.6), hand = 1500 / 60;
    if (g.state === 'fly') a.move(clamp(-wrapPi(wy - a.yaw) / MOUSE.yaw, -hand, hand), clamp(-(wg - a.gam) / MOUSE.pitch, -hand, hand), b, false);
    let bend = 0; const p1 = path[Math.min(path.length - 1, best + Math.round(V * 0.12) + 2)], p2 = path[Math.min(path.length - 1, best + Math.round(V * 0.28) + 5)]; bend = Math.abs(wrapPi(Math.atan2(-(p2[2] - p1[2]), p2[0] - p1[0]) - Math.atan2(-(p1[2] - path[best][2]), p1[0] - path[best][0])));
    const vt = land && dl < 170 ? (dl < 4 ? 0 : Math.min(30, dl * 0.28)) : path[best].v ? Math.min(12, path[best].v) : clamp(62 - 60 * bend, 18, 62);
    const m = (g.state === 'fly' && a.read(1 / 60, b, false)) || { turn: 0, pitch: 0 }, cp0 = g.cp;
    g.update(1 / 60, { ...m, vt, brake: land && dl < 60 && V > vt + 5 }); t += 1 / 60;
    for (const e of g.events) if (e.type === 'gate') { const r = g.cps[e.index]; off.push(Math.hypot(b.p[0] - r.p[0], b.p[1] - r.p[1], b.p[2] - r.p[2]) / r.r); }
    g.events.length = 0;
  }
  ok(`event flown by pointing: ${id}`, g.state === 'finished' && g.crashes === 0, `${g.state} ${g.total.toFixed(1)} s (gold ${g.ev.medals[0]}), ${g.cp}/${g.cps.length}, crashes ${g.crashes}, misses ${g.misses}, on average ${(100 * off.reduce((s, x) => s + x, 0) / Math.max(1, off.length)).toFixed(0)}% of the radius off centre`);
}
console.log(fail ? `${fail} FAILED` : 'ALL PASS');
process.exit(fail ? 1 : 0);
