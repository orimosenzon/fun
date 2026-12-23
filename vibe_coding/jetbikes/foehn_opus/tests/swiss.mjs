// The Swiss world (js/sim/swiss.js): nothing of it stands in the way of a course, and what one sees is
// what one hits: walls, piers, the train; and the arches of the viaduct can be flown through.
//   node tests/swiss.mjs
import { loadWorld } from './util.mjs';
import { buildScenery, hitScenery, S } from '../js/sim/scenery.js';
import { W, hitSwiss, train, cabins, ship, place, RAILS } from '../js/sim/swiss.js';
import { EVENTS, buildEvent } from '../js/sim/courses.js';
import { groundAt, waterAt } from '../js/sim/terrain.js';
loadWorld(); buildScenery();
let bad = 0; const ok = (c, name, info = '') => { console.log(`${c ? 'ok  ' : 'FAIL'} ${name} ${info}`); if (!c) bad++; };
const path = []; for (const ev of EVENTS) for (const q of buildEvent(ev).path) if (!q.under) path.push([...q, ev.id]);
{ let hits = 0, where = ''; for (const q of path) for (let y = -4; y <= 8; y += 4) for (const [dx, dz] of [[0, 0], [12, 0], [-12, 0], [0, 12], [0, -12]]) if (hitSwiss([q[0] + dx, q[1] + y, q[2] + dz], 0.5)) { hits++; where = q[3]; } ok(!hits, 'every racing line is free, 12 m to each side', hits ? `${hits} hits, ${where}` : `${path.length} points`); }
{ let m = 1e9; const track = []; for (let t = 0; t < W.ship.length / 6.5; t += 3) track.push(ship(t).p); for (const p of track) for (const q of path) if (q[1] < p[1] + 40) m = Math.min(m, Math.hypot(p[0] - q[0], p[2] - q[2])); ok(m > 80, 'the steamer keeps clear of the lake sprint', `${m.toFixed(0)} m`); let low = 1e9; for (const p of track) low = Math.min(low, waterAt(p[0], p[2]) - groundAt(p[0], p[2])); ok(low > 1.8, 'and has water under the keel', `${low.toFixed(1)} m`); }
{ const R = W.rail, b = R.bays[R.bays.length >> 1], P = R.piers[R.piers.length >> 1], under = [b.p[0], b.p[1] - 14, b.p[2]]; ok(b.open && !hitSwiss(under, 0.5), 'an arch of the viaduct is open', `${(b.p[1] - groundAt(b.p[0], b.p[2])).toFixed(0)} m high`); ok(!!hitSwiss([P.p[0], P.p[1] - 14, P.p[2]]), 'its pier is not'); ok(!!hitSwiss([b.p[0], b.p[1] - 1, b.p[2]]), 'nor is the deck');
  let seen = 0, buried = 0, out = 0; for (let t = 0; t < 160; t += 0.5) for (const c of train(t)) { seen++; const g = groundAt(c.p[0], c.p[2]); if (g > c.p[1] + 6) buried++; else if (c.p[1] - g < -1 && c.p[1] - g > -6) out++; } ok(seen > 500 && buried > 20, 'the train comes out of the mountain and goes into it', `${seen} places, ${buried} in the tunnels`); W.t = 26; const c = train()[0]; ok(c && !!hitSwiss([c.p[0], c.p[1] + 2, c.p[2]]), 'the train can be hit'); W.t = 0; }
{ const C = W.castle, w = place(C, -3, -24.5), y = place(C, 0, 6); ok(!!hitSwiss([w[0], C.y + 6, w[1]]), 'the wall of the castle is solid'); ok(!hitSwiss([y[0], C.y + 40, y[1]]), 'the air over its yard is not'); ok(C.bridge < 90, 'its bridge reaches the shore', `${C.bridge - 28} m`); }
{ let low = 1e9; for (let t = 0; t < 184; t += 1) for (const c of cabins(t)) if (Math.hypot(c.p[0] - W.cable.a[0], c.p[2] - W.cable.a[1]) > 25 && Math.hypot(c.p[0] - W.cable.b[0], c.p[2] - W.cable.b[1]) > 25) low = Math.min(low, c.p[1] - 6.3 - groundAt(c.p[0], c.p[2])); ok(low > 3, 'the cabins pass over the mountain', `${low.toFixed(1)} m at the lowest`); }
{ const t0 = performance.now(); let n = 0; for (let k = 0; k < 40000; k++) if (hitScenery([500 + (k % 200), 960, 2000 + (k % 170)])) n++; ok(performance.now() - t0 < 900, 'asking what is hit is cheap', `${((performance.now() - t0) / 40).toFixed(1)} µs, ${n} hits`); }
{ const cs = S.props.filter((b) => b.type === 'chalet' || b.type === 'hut' || b.type === 'barn'); let over = 0; for (let i = 0; i < cs.length; i++) for (let j = i + 1; j < cs.length; j++) if (Math.hypot(cs[i].x - cs[j].x, cs[i].z - cs[j].z) < 9) over++; ok(!over, 'no house stands in another', `${cs.length} houses, ${W.farms.length} farms`); }
console.log(bad ? `${bad} FAILED` : 'ALL PASS'); process.exit(bad ? 1 : 0);
