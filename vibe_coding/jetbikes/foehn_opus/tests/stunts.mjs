// Flips, spins and the rider's figures (js/sim/stunts.js, stuntLaw in js/sim/fcs.js). node tests/stunts.mjs
import { loadWorld, deg } from './util.mjs';
import { Game } from '../js/sim/game.js';
import { FLIPS, POSES, flipFor } from '../js/sim/stunts.js';
import { Recorder } from '../js/sim/replay.js';
import { buildScenery } from '../js/sim/scenery.js';
import { T } from '../js/sim/terrain.js';
import { mulberry32 } from '../js/sim/noise.js';
import { yprOf, len, wrapPi } from '../js/sim/vmath.js';
loadWorld(); buildScenery();
let fail = 0;
const ok = (name, cond, info = '') => { console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${info}`); if (!cond) fail++; };
const L = T.lakes[0], X = (L.x0 + L.x1) / 2, Z = (L.z0 + L.z1) / 2;
function fly(h, V, wind = 0) {
  const g = new Game(); g.windLevel = wind; g.load('free'); g.update(0.02, {});
  g.sim.reset([X, L.level + h, Z], 0, V || 0.01); g.state = 'fly'; g.prevP = g.bike.p.slice(); g.vt = V;
  const o = { g, b: g.bike, ev: [], t: 0, lo: 1e9, hi: -1e9 };
  o.go = (secs, ctl = {}, each) => { for (let i = 0; i < secs * 60; i++) { g.update(1 / 60, { vt: V, ...ctl }); o.t += 1 / 60; o.lo = Math.min(o.lo, o.b.p[1] - o.y0); o.hi = Math.max(o.hi, o.b.p[1] - o.y0); o.ev.push(...g.events); g.events.length = 0; if (each && each()) return; } };
  o.y0 = o.b.p[1]; o.go(1); o.y0 = o.b.p[1]; o.lo = o.hi = 0; o.ev = [];
  return o;
}
// 1. every one of them, from the hover to 324 km/h: all the way round, and out level on the same heading
for (const k in FLIPS) {
  let T0 = 0, T1 = 9, low = 0, high = 0, off = 0, bad = '', turned = 1e9;
  for (const V of [0, 15, 30, 55, 90]) {
    const o = fly(200, V), y = yprOf(o.b.q)[0]; o.g.stunts.flip(k); let ang = 0, tEnd = null, peak = 0; const ax = FLIPS[k].axis;
    o.go(3.2, {}, () => { const s = o.g.sim.fcs.stunt; if (s) { ang += (o.b.w[0] * ax[0] + o.b.w[1] * ax[1] + o.b.w[2] * ax[2]) / 60; peak = Math.max(peak, ang); } else if (tEnd === null) tEnd = o.t - 1; return false; });
    const e = yprOf(o.b.q); off = Math.max(off, Math.abs(deg(e[1])), Math.abs(deg(e[2])), Math.abs(deg(wrapPi(e[0] - y))) - (FLIPS[k].back ? 14 : 6));
    T0 = Math.max(T0, tEnd ?? 99); T1 = Math.min(T1, tEnd ?? 99); low = Math.min(low, o.lo); high = Math.max(high, o.hi); turned = Math.min(turned, peak);
    if (!o.ev.some((x) => x.type === 'trick' && x.kind === k)) bad += ` not counted at ${V}`; if (o.ev.some((x) => x.type === 'crash')) bad += ` crash at ${V}`;
  }
  ok(`${k}`, !bad && T0 < 2.6 && off < (FLIPS[k].back ? 8 : 4) && low > -6 && deg(turned) > (FLIPS[k].back ? 70 : 345), `${T1.toFixed(2)}..${T0.toFixed(2)} s, turned ${deg(turned).toFixed(0)}°, ${low.toFixed(1)}..+${high.toFixed(1)} m, ends ${off.toFixed(1)}° off level${bad}`);
}
{ // 2. once more round
  const o = fly(200, 40); o.g.stunts.flip('back'); o.go(0.7); const a = o.g.stunts.flip('back'); o.go(4);
  const t = o.ev.filter((e) => e.type === 'trick'); ok('a double backflip', a && t.length === 1 && t[0].n === 2 && Math.abs(deg(yprOf(o.b.q)[1])) < 3, `${o.lo.toFixed(1)}..+${o.hi.toFixed(1)} m`);
}
{ // 3. too low, or on the ground: refused, and said so
  const o = fly(5, 30); const a = o.g.stunts.flip('back'); o.go(0.1); ok('too low is refused', a === false && o.ev.some((e) => e.type === 'stunt' && e.no === 'low') && !o.g.sim.fcs.stunt, `at ${o.b.agl.toFixed(1)} m`);
  const g = new Game(); g.load('free'); g.update(0.02, {}); g.update(0.02, {}); g.events.length = 0; g.stunts.flip('back'); ok('refused on the ground', g.events.some((e) => e.type === 'stunt' && e.no === 'air'));
}
{ // 4. a chain: superman inside a backflip, then a roll. Counted together, multiplied, paid when it ends
  const o = fly(300, 45), s = o.g.stunts; s.pose(1); o.go(0.5); s.flip('back'); o.go(1.2); s.pose(0); o.go(0.9); s.flip('rollR'); o.go(2.2); s.pose(4); o.go(0.8); s.pose(0); o.go(4);
  const k = o.ev.filter((e) => e.type === 'trick').map((e) => e.kind).join(), c = o.ev.filter((e) => e.type === 'chain');
  ok('a chain of four', k === 'superman,back,rollR,cancan' && c.length === 1 && c[0].ok && c[0].mult === 4 && o.g.score >= c[0].total && c[0].total > 3000, `${k} = ${c.map((x) => x.total + ' ×' + x.mult)}`);
}
{ // 5. the figures: in and out, the bars half held, and no figure on the ground
  const o = fly(120, 30), s = o.g.stunts; s.pose(2); o.go(0.6); const g1 = s.grip, k1 = o.b.poseK; s.pose(3); o.go(0.15); const mid = o.b.pose; o.go(0.8); const p3 = o.b.pose; s.pose(0); o.go(0.6);
  ok('one figure after the other passes through the seat', k1 === 1 && Math.abs(g1 - POSES[2].hands) < 1e-9 && mid === 2 && p3 === 3 && o.b.pose === 0 && o.b.poseK === 0);
}
{ // 6. the flight recorder keeps it
  const o = fly(150, 30), r = new Recorder(o.g); o.g.stunts.pose(5); for (let i = 0; i < 60; i++) { o.go(1 / 60); r.push(1 / 60, 0); } const snap = r.snapshot(); o.g.stunts.pose(0); r.apply(r.t1); const a = o.b.pose === 5 && o.b.poseK > 0.9; r.restore(snap);
  ok('the flight recorder keeps the figure', a);
}
{ // 7. in aerobatic mode the bike comes out as it went in
  const o = fly(400, 60); o.g.toggleAcro(true); o.go(0.42, { turn: 1 }); o.go(0.8); const a = yprOf(o.b.q)[2]; o.g.stunts.flip('back'); o.go(2.6); const c = yprOf(o.b.q)[2];
  ok('on its side in, on its side out', o.g.acro && Math.abs(deg(wrapPi(a - c))) < 6, `roll ${deg(a).toFixed(0)}° -> ${deg(c).toFixed(0)}°`);
}
{ // 8. the hand
  const w = [[0, 1, 'back'], [0, -1, 'front'], [1, 0, 'rollR'], [-1, 0, 'rollL'], [0.7, 0.7, 'corkR'], [-0.7, 0.7, 'corkL'], [0.7, -0.7, 'whipR'], [-0.7, -0.7, 'whipL'], [0, 0, null]];
  ok('directions', w.every(([x, y, k]) => flipFor(x, y) === k) && flipFor(0, 0, 1) === 'spinR');
}
{ // 9. a rider gone mad, low over the lake, in every wind: refused when it is too low, never lost
  // (and the same rider without any stunts: thrown about like this the ordinary law can be beaten too, and that is not what is measured here)
 let base = 0;
 for (const stunts of [false, true]) {
  let crashes = 0, flips = 0, no = 0, nets = 0, mins = 0; const keys = Object.keys(FLIPS);
  for (let seed = 1; seed <= 20; seed++) {
    const r = mulberry32(seed * 104729), o = fly(12 + r() * 60, 20 + r() * 70, seed % 4); let next = 0, ctl = {}, tf = 0, lastF = '', ag = 0;
    while (o.t < 40 && o.g.state === 'fly') {
      if (o.t > next) { next = o.t + 0.2 + r() * 1.4; const u = r(); ctl = { turn: (r() * 3 | 0) - 1, pitch: (r() * 3 | 0) - 1, boost: r() < 0.2 }; if (stunts && u < 0.6) { const kk = keys[(r() * keys.length) | 0], h = o.b.agl; if (o.g.stunts.flip(kk)) { flips++; tf = o.t; lastF = kk; ag = h; } else no++; } if (stunts && u > 0.4) o.g.stunts.pose((r() * 9) | 0); if (Math.hypot(o.b.p[0] - X, o.b.p[2] - Z) > 420) { o.g.sim.reset([X, L.level + 15 + r() * 50, Z], r() * 6.28, 40); o.g.prevP = o.b.p.slice(); } }
      o.go(1 / 60, ctl); mins += 1 / 3600;
      for (const e of o.ev) { if (e.type === 'crash') { crashes++; console.log(`     seed ${seed} t=${o.t.toFixed(1)} crash ${e.reason} since ${(o.t - tf).toFixed(1)} ${lastF} agl0 ${ag.toFixed(0)}`); } if (e.type === 'acro' && e.why === 'net') nets++; } o.ev.length = 0;
    }
  }
  if (!stunts) { base = crashes; console.log(`     without stunts: ${crashes} crashes in ${mins.toFixed(1)} min`); } else ok('random stunts low over the lake', crashes <= base && flips > 80, `${mins.toFixed(1)} min, ${flips} flips, ${no} refused, the net took over ${nets} times, ${crashes} crashes (without stunts ${base})`);
 }
}
console.log(fail ? `${fail} FAILED` : 'ALL PASS');
process.exit(fail ? 1 : 0);
