// The human side of the valley, new in this version: farms on the slopes, a railway on a stone
// viaduct, a cable car, a castle in the lake, a ruin, a tournament of knights. This file knows only
// where things stand, what can be hit and where the moving ones are at a given moment; it draws
// nothing (render/swiss.js and render/life.js do) and runs under node.
// Everything is kept away from the racing lines: the courses fly exactly as if none of it were there.
import { T, groundAt, normalAt, waterAt, isWater } from './terrain.js';
import { hash2 } from './noise.js';

export const W = { t: 0, ready: false, farms: [], trees: [], lanes: [], solids: [], rail: null, cable: null, castle: null, ruins: [], camp: null, ship: null, boats: [], grid: null };
export const RAILS = { speed: 21, cars: 6, car: 18.6, gap: 0.7, pause: 16 };
// the houses that are drawn again and again: width, depth, height of the ridge
export const MODELS = {
  chalet: [[9.6, 9.8, 8.6], [11.4, 10.6, 9.8], [9.0, 10.8, 9.2], [12.2, 10.0, 9.0], [10.2, 9.4, 10.2], [10.8, 11.2, 8.8], [9.4, 9.0, 8.2]],
  hut: [[7.6, 7.8, 6.2], [8.8, 7.2, 6.6]], barn: [[7.4, 8.8, 6.6], [6.6, 7.6, 6.0], [8.4, 9.6, 7.2]],
};
const spline = (P, step) => {              // a curve through points (x, y, z), then cut into equal steps
  const f = [], g = (i) => P[Math.max(0, Math.min(P.length - 1, i))];
  for (let i = 0; i < P.length - 1; i++) for (let k = 0; k < 24; k++) { const t = k / 24, a = g(i - 1), b = g(i), c = g(i + 1), d = g(i + 2); f.push(b.map((_, q) => 0.5 * (2 * b[q] + (c[q] - a[q]) * t + (2 * a[q] - 5 * b[q] + 4 * c[q] - d[q]) * t * t + (3 * b[q] - a[q] - 3 * c[q] + d[q]) * t * t * t))); }
  f.push(P[P.length - 1]); const out = [f[0]]; let left = step;
  for (let i = 1; i < f.length; i++) { let a = f[i - 1]; const b = f[i]; for (;;) { const l = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]); if (l < left) { left -= l; break; } const k = left / l; a = a.map((v, q) => v + (b[q] - v) * k); out.push(a); left = step; } }
  return out;
};
export class Track {
  constructor(P, step = 3, loop = false) { this.p = spline(loop ? [...P, P[0]] : P, step); this.step = step; this.loop = loop; this.length = (this.p.length - 1) * step; }
  // place and heading at distance s along it (beyond an open end: straight on)
  at(s) {
    if (this.loop) s = ((s % this.length) + this.length) % this.length;
    const n = this.p.length, i = Math.max(0, Math.min(n - 2, Math.floor(s / this.step))), a = this.p[i], b = this.p[i + 1], k = s / this.step - i, d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], c = this.p[Math.min(n - 1, i + 2)], kk = Math.max(0, Math.min(1, k)), e = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    const h = i + 2 < n ? [d[0] + (e[0] - d[0]) * kk, d[1] + (e[1] - d[1]) * kk, d[2] + (e[2] - d[2]) * kk] : d;
    return { p: [a[0] + d[0] * k, a[1] + d[1] * k, a[2] + d[2] * k], yaw: Math.atan2(-h[2], h[0]), pitch: Math.atan2(h[1], Math.hypot(h[0], h[2])) };      // (local +x points along the way)
  }
}
// oriented box (yaw as everywhere: local +x is world (cos, -sin)) or upright cylinder
const box = (x, z, y0, y1, hw, hd, yaw = 0) => W.solids.push({ x, z, y0, y1, hw, hd, c: Math.cos(yaw), s: Math.sin(yaw), r: Math.hypot(hw, hd) });
const post = (x, z, y0, y1, r) => W.solids.push({ x, z, y0, y1, r, round: true });
export const place = (o, lx, lz) => [o.x + lx * Math.cos(o.yaw) + lz * Math.sin(o.yaw), o.z - lx * Math.sin(o.yaw) + lz * Math.cos(o.yaw)];

// low: points of the racing lines that run near the ground, [x, z]
export function layoutSwiss(paths) {
  Object.assign(W, { t: 0, farms: [], trees: [], lanes: [], solids: [], ruins: [], boats: [] });
  const cell = 64, near = new Map(); for (const q of paths) { const k = Math.floor(q[0] / cell) + ',' + Math.floor(q[2] / cell); if (!near.has(k)) near.set(k, []); near.get(k).push(q); }
  const clear = (x, z, r, y = 1e9) => { const R = Math.ceil(r / cell), i = Math.floor(x / cell), j = Math.floor(z / cell); for (let b = -R; b <= R; b++) for (let a = -R; a <= R; a++) for (const q of near.get((i + a) + ',' + (j + b)) || []) if (Math.hypot(q[0] - x, q[2] - z) < r && q[1] < y) return false; return true; };
  W.clear = clear;
  const pads = T.meta.pads, V = pads.village, lake = T.meta.lakes[0].level;

  // ---- the railway: out of the mountain, over the valley on arches, into the mountain ----
  const ctl = [[60, 2520], [200, 2405], [330, 2330], [420, 2290], [500, 2268], [600, 2250], [700, 2242], [800, 2245], [900, 2260], [1000, 2293], [1080, 2333], [1160, 2388], [1220, 2440], [1280, 2500], [1330, 2560], [1400, 2660]];
  const deckY = (i) => 1006 - 14 * i / (ctl.length - 1), rail = W.rail = new Track(ctl.map(([x, z], i) => [x, deckY(i), z]), 3); rail.piers = []; rail.bays = [];
  const inside = (s) => { const q = rail.at(s).p; return groundAt(q[0], q[2]) > q[1] + 7.5; };
  let a = rail.length / 2, b = a; while (a > 0 && !inside(a)) a -= 1; while (b < rail.length && !inside(b)) b += 1; rail.s0 = a; rail.s1 = b;
  const PITCH = 21, n = Math.round((b - a) / PITCH), pitch = (b - a) / n; rail.pitch = pitch;
  for (let k = 0; k <= n; k++) { const q = rail.at(a + k * pitch), g = groundAt(q.p[0], q.p[2]); rail.piers.push({ ...q, s: a + k * pitch, g, h: q.p[1] - g }); }
  for (let k = 0; k < n; k++) {
    const q = rail.at(a + (k + 0.5) * pitch), g = groundAt(q.p[0], q.p[2]), P = rail.piers[k], open = Math.min(P.h, rail.piers[k + 1].h) > 9;
    rail.bays.push({ ...q, s: a + (k + 0.5) * pitch, open }); box(q.p[0], q.p[2], open ? q.p[1] - 3.2 : g - 4, q.p[1] + 1.1, pitch / 2 + 0.4, 3.1, q.yaw);
    if (P.h > 5 && k) box(P.p[0], P.p[2], P.g - 4, P.p[1] - 1, 1.7, 2.9, P.yaw);
  }

  // ---- the cable car, over the railway's mountain ----
  const cA = [640, 2338], cB = [100, 3060], on = (k) => [cA[0] + (cB[0] - cA[0]) * k, cA[1] + (cB[1] - cA[1]) * k], C = W.cable = { yaw: Math.atan2(-(cB[1] - cA[1]), cB[0] - cA[0]), towers: [], P: [], a: cA, b: cB };
  C.P.push([cA[0], groundAt(...cA) + 9, cA[1]]); for (const [k, h] of [[4 / 12, 30], [8 / 12, 36]]) { const q = on(k), g = groundAt(...q); C.towers.push({ x: q[0], z: q[1], y: g, h }); C.P.push([q[0], g + h, q[1]]); post(q[0], q[1], g - 3, g + h + 1, 1.8); } C.P.push([cB[0], groundAt(...cB) + 9, cB[1]]);
  C.len = []; C.total = 0; for (let i = 0; i < 3; i++) { const p = C.P[i], q = C.P[i + 1], l = Math.hypot(q[0] - p[0], q[2] - p[2]); C.len.push(l); C.total += l; }
  for (const [x, z] of [cA, cB]) box(x, z, groundAt(x, z) - 3, groundAt(x, z) + 13, 9, 7, C.yaw);

  // ---- the castle in the lake: walls straight out of the water, a covered bridge to the shore ----
  const K = W.castle = { x: 2068, z: 2016, yaw: 0.42, y: lake, wall: [[-55, -12], [-40, -22], [-10, -25], [25, -24], [48, -14], [57, 2], [46, 17], [15, 23], [-20, 23], [-46, 14]] };
  //          x    z    radius wall-top roof
  K.towers = [[-46, 14, 5.6, 25, 11], [-20, 23, 5.0, 22, 10], [15, 23, 5.0, 23, 10], [46, 17, 5.8, 27, 12], [-55, -12, 4.6, 22, 9.5], [48, -14, 6.2, 30, 13], [-10, -25, 4.0, 21, 9]];
  //          x0   x1   z0   z1  eaves ridge axis
  K.ranges = [[-42, 6, -21, -9, 17, 26, 'x'], [22, 44, -20, -8, 19, 28, 'x'], [-40, -29, -9, 15, 15, 23, 'z'], [27, 38, -8, 14, 14, 22, 'z'], [-10, -1, 0, 17, 13, 22, 'z']];
  K.keep = { x: 13, z: -9, w: 6.8, h: 36, roof: 11 }; K.gate = { x: -3, z: 24, w: 4.6, h: 20 }; K.wallH = 13.5;
  { let q = 24; for (; q < 110; q += 1) { const [x, z] = place(K, -3, q); if (groundAt(x, z) > lake + 7) break; } K.bridge = q; K.bridgeY = groundAt(...place(K, -3, q)) - lake; }
  for (let i = 0; i < K.wall.length; i++) { const p = K.wall[i], q = K.wall[(i + 1) % K.wall.length], l = Math.hypot(q[0] - p[0], q[1] - p[1]), m = place(K, (p[0] + q[0]) / 2, (p[1] + q[1]) / 2); box(m[0], m[1], lake - 14, lake + K.wallH + 1, l / 2, 1.3, K.yaw + Math.atan2(-(q[1] - p[1]), q[0] - p[0])); }
  for (const [x, z, r, h, rf] of K.towers) { const m = place(K, x, z); post(m[0], m[1], lake - 14, lake + h, r + 0.4); post(m[0], m[1], lake + h, lake + h + rf * 0.45, r * 0.75); post(m[0], m[1], lake + h, lake + h + rf, r * 0.3); }
  for (const [x0, x1, z0, z1, e, rg, ax] of K.ranges) { const m = place(K, (x0 + x1) / 2, (z0 + z1) / 2), w = (x1 - x0) / 2, d = (z1 - z0) / 2; box(m[0], m[1], lake, lake + e, w, d, K.yaw); box(m[0], m[1], lake + e, lake + (e + rg) / 2, ax === 'x' ? w : w * 0.6, ax === 'x' ? d * 0.6 : d, K.yaw); box(m[0], m[1], lake + e, lake + rg, ax === 'x' ? w : 0.6, ax === 'x' ? 0.6 : d, K.yaw); }
  { const q = K.keep, m = place(K, q.x, q.z); box(m[0], m[1], lake, lake + q.h, q.w, q.w, K.yaw); box(m[0], m[1], lake + q.h, lake + q.h + q.roof * 0.6, q.w * 0.5, q.w * 0.5, K.yaw); const g = K.gate, e = place(K, g.x, g.z); box(e[0], e[1], lake - 12, lake + g.h + 3, g.w, g.w, K.yaw); }
  { const m = place(K, -3, (28 + K.bridge) / 2); box(m[0], m[1], lake + 2.5, lake + Math.max(6, K.bridgeY) + 6.5, 2.6, (K.bridge - 28) / 2 + 1, K.yaw); }

  // ---- ruins on knolls above the gorge and above the far end of the lake ----
  for (const [x, z, yaw, seed] of [[-440, 492, 0.5, 1], [3920, 1850, 2.2, 2]]) if (clear(x, z, 90)) {
    const r = { x, z, yaw, seed, y: groundAt(x, z) }; W.ruins.push(r); box(x, z, r.y - 6, r.y + 17, 4.6, 4.6, yaw);
    for (const [ax, az, w, d, h] of [[13, 0, 9, 0.9, 6], [-9, 11, 0.9, 8, 5], [20, -9, 0.9, 7, 4]]) { const m = place(r, ax, az); box(m[0], m[1], r.y - 5, r.y + h, w, d, yaw); }
  }

  // ---- the tournament: a tilt yard, two stands, the pavilions of the knights ----
  { const c = W.camp = { x: -872, z: 1912, yaw: 0.28, tents: [], tilt: 34 };
    c.y = groundAt(c.x, c.z);
    const tent = (lx, lz, r, h) => { const [x, z] = place(c, lx, lz); if (!clear(x, z, 60) || isWater(x, z)) return; const y = groundAt(x, z); c.tents.push({ x, z, y, r, h, i: c.tents.length }); post(x, z, y - 1, y + h * 0.6, r); };
    for (let i = 0; i < 7; i++) { tent(-46 + i * 15 + 4 * (hash2(i, 1, 5) - 0.5), 34 + 9 * hash2(i, 2, 5), 3.4 + 1.3 * hash2(i, 3, 5), 6.6 + 2.6 * hash2(i, 4, 5)); if (i % 2) tent(-44 + i * 15, 52 + 6 * hash2(i, 5, 5), 3.0 + hash2(i, 6, 5), 6 + 2 * hash2(i, 7, 5)); }
    for (let i = 0; i < 3; i++) tent(56 + 5 * hash2(i, 8, 5), -18 + i * 15, 4.4, 8.5);
    c.stand = place(c, 0, 13); const g = groundAt(...c.stand); c.standY = g; box(c.stand[0], c.stand[1], g - 1, g + 7.2, 15, 3.2, c.yaw); }

  // ---- farms: a chalet, often a barn beside it, on the meadows of the valley and up the slopes ----
  const taken = [[V[0], V[2], 230], [pads.base[0], pads.base[2], 130], [K.x, K.z, 130], [W.camp.x, W.camp.z, 150], [C.a[0], C.a[1], 60], [pads.pier[0], pads.pier[2], 70]]; for (const q of rail.piers) taken.push([q.p[0], q.p[2], 45]);
  for (let j = 0; j < 64; j++) for (let i = 0; i < 118; i++) {
    const x = -4600 + (i + hash2(i, j, 71)) * 80, z = -3400 + (j + hash2(i, j, 72)) * 105, y = groundAt(x, z); if (y > 1780 || y < 900) continue;
    const nr = normalAt(x, z), hi = y > 1250; if (nr[1] < 0.90 || waterAt(x, z) > y - 2.5) continue;
    if (hash2(i, j, 73) > (hi ? 0.24 : z > 900 ? 0.26 + 0.25 * hash2(Math.floor(x / 700), Math.floor(z / 700), 70) : 0.13)) continue; if (!clear(x, z, 62, y + 90)) continue;
    let ok = true; for (const [a0, b0, r] of taken) if (Math.hypot(a0 - x, b0 - z) < r) { ok = false; break; } if (!ok) continue;
    for (const [dx, dz] of [[14, 0], [-14, 0], [0, 14], [0, -14]]) if (Math.abs(groundAt(x + dx, z + dz) - y) > 5.5 || waterAt(x + dx, z + dz) > y - 1.5) ok = false; if (!ok) continue;
    if (Math.hypot(x - 4480, z - 1275) < 160 || Math.hypot(x - 5290, z - 1185) < 430 || Math.hypot(x + 1644, z + 300) < 480) continue;
    taken.push([x, z, hi ? 270 : 178]); const down = nr[1] < 0.999 ? Math.atan2(nr[0], nr[2]) : hash2(i, j, 74) * 6.28;                      // the balcony looks down the slope
    W.farms.push({ x, z, y, yaw: down + (hash2(i, j, 75) - 0.5) * 0.5, seed: i * 131 + j, hi, barn: hash2(i, j, 76) > 0.35 });
  }

  // ---- broadleaved trees: a lime by the farm, an avenue in the village, a fringe on the shore ----
  const tree = (x, z, h) => { if (waterAt(x, z) > groundAt(x, z) - 0.6 || !clear(x, z, 34, groundAt(x, z) + 60)) return; W.trees.push([x, groundAt(x, z) - 0.2, z, h]); };
  for (const f of W.farms) { const k = 1 + Math.floor(hash2(f.seed, 1, 77) * 3); for (let i = 0; i < k; i++) { const [x, z] = place(f, (i % 2 ? 14 : -15) + 6 * hash2(f.seed, i, 78), -8 + 16 * hash2(f.seed, i, 79)); tree(x, z, 8 + 7 * hash2(f.seed, i, 80)); } }
  for (let i = 0; i < 70; i++) { const a = hash2(i, 0, 81) * 6.283, r = [38, 80, 114, 136][i % 4] + 9 * hash2(i, 1, 81), x = V[0] + Math.cos(a) * r, z = V[2] + Math.sin(a) * r; W.trees.push([x, groundAt(x, z) - 0.2, z, 7 + 6 * hash2(i, 2, 81), 1]); }
  for (let i = 0; i < 420; i++) { const x = 1150 + 2500 * hash2(i, 0, 82), z = 600 + 1700 * hash2(i, 1, 82), y = groundAt(x, z); if (y > lake + 0.8 && y < lake + 9 && normalAt(x, z)[1] > 0.9) tree(x, z, 8 + 8 * hash2(i, 2, 82)); }

  // ---- on the water ----
  W.ship = new Track([[2950, 750], [2600, 830], [2250, 972], [1950, 1128], [1650, 1330], [1500, 1500], [1500, 1580], [1590, 1550], [1780, 1400], [2050, 1210], [2350, 1042], [2680, 890], [2950, 800]].map(([x, z]) => [x, lake, z]), 4, true);
  for (let i = 0; i < 400 && W.boats.length < 11; i++) { const x = 1300 + 2300 * hash2(i, 3, 83), z = 700 + 1300 * hash2(i, 4, 83); if (waterAt(x, z) - groundAt(x, z) < 2.2 || !clear(x, z, 85) || Math.hypot(x - K.x, z - K.z) < 95 || W.boats.some((q) => Math.hypot(q.x - x, q.z - z) < 90)) continue; let s = 1e9; for (const p of W.ship.p) s = Math.min(s, Math.hypot(p[0] - x, p[2] - z)); if (s > 60) W.boats.push({ x, z, y: lake, yaw: hash2(i, 5, 83) * 6.283, i: W.boats.length }); }

  W.solids.forEach((o) => { o.k = o.r + 1; }); index(); W.ready = true;
}
const GC = 64; function index() { W.grid = new Map(); for (const o of W.solids) for (let j = Math.floor((o.z - o.k) / GC); j <= Math.floor((o.z + o.k) / GC); j++) for (let i = Math.floor((o.x - o.k) / GC); i <= Math.floor((o.x + o.k) / GC); i++) { const k = i * 4096 + j; if (!W.grid.has(k)) W.grid.set(k, []); W.grid.get(k).push(o); } }

// ---------------- the moving ones, at the moment W.t ----------------
export function train(t = W.t) {
  const R = W.rail, L = RAILS.cars * (RAILS.car + RAILS.gap), run = R.s1 - R.s0 + L + 60, T1 = run / RAILS.speed + RAILS.pause, k = Math.floor(t / T1), u = (t - k * T1) * RAILS.speed, back = k % 2 === 1, out = [];
  if (u > run) return out;
  for (let i = 0; i < RAILS.cars; i++) { const d = u - 30 - i * (RAILS.car + RAILS.gap) - RAILS.car / 2, s = back ? R.s1 - d : R.s0 + d; if (s < R.s0 - 40 || s > R.s1 + 40) continue; const q = R.at(s); if (back) { q.yaw += Math.PI; q.pitch = -q.pitch; } q.i = i; out.push(q); }
  return out;
}
const ease = (k) => k * k * (3 - 2 * k);
export function cabins(t = W.t) {          // two cabins that pass each other half way, with a stop at each end
  const C = W.cable, per = 2 * 92, u = (t % per) / 92, k = u < 1 ? ease(Math.min(1, u * 1.12)) : 1 - ease(Math.min(1, (u - 1) * 1.12)), out = [];
  for (const [q, side] of [[k, 1], [1 - k, -1]]) out.push({ p: onCable(q * C.total, side), yaw: C.yaw, side }); return out;
}
export function onCable(s, side) {
  const C = W.cable; let i = 0; while (i < 2 && s > C.len[i]) { s -= C.len[i]; i++; } const k = Math.min(1, s / C.len[i]), a = C.P[i], b = C.P[i + 1], o = 3 * side;
  return [a[0] + (b[0] - a[0]) * k + Math.sin(C.yaw) * o, a[1] + (b[1] - a[1]) * k - 4 * k * (1 - k) * C.len[i] * 0.028, a[2] + (b[2] - a[2]) * k + Math.cos(C.yaw) * o];
}
export const ship = (t = W.t) => W.ship.at(400 + t * 6.5);

const inBox = (p, x, y0, y1, z, yaw, hx, hz, pad) => { const dx = p[0] - x, dz = p[2] - z, c = Math.cos(yaw), s = Math.sin(yaw); return p[1] > y0 - pad && p[1] < y1 + pad && Math.abs(dx * c - dz * s) < hx + pad && Math.abs(dx * s + dz * c) < hz + pad; };
// does this point touch anything of all that?
export function hitSwiss(p, pad = 0.35) {
  if (!W.ready) return null;
  for (const o of W.grid.get(Math.floor(p[0] / GC) * 4096 + Math.floor(p[2] / GC)) || []) {
    if (p[1] < o.y0 - pad || p[1] > o.y1 + pad) continue; const dx = p[0] - o.x, dz = p[2] - o.z;
    if (o.round ? dx * dx + dz * dz < (o.r + pad) * (o.r + pad) : Math.abs(dx * o.c - dz * o.s) < o.hw + pad && Math.abs(dx * o.s + dz * o.c) < o.hd + pad) return 'building';
  }
  const R = W.rail.bays[W.rail.bays.length >> 1].p; if (Math.abs(p[0] - R[0]) < 700 && Math.abs(p[2] - R[2]) < 900) {
    if (p[1] > 990 && p[1] < 1012) for (const c of train()) if (inBox(p, c.p[0], c.p[1], c.p[1] + 4.3, c.p[2], c.yaw, RAILS.car / 2, 1.5, pad)) return 'building';
    for (const c of cabins()) if (inBox(p, c.p[0], c.p[1] - 6.4, c.p[1] - 2.6, c.p[2], c.yaw, 2.6, 1.6, pad)) return 'building';
  }
  if (p[1] < W.castle.y + 14 && p[0] > 1300 && p[0] < 3200) { const s = ship(); if (inBox(p, s.p[0], s.p[1] - 1, s.p[1] + 7.5, s.p[2], s.yaw, 27, 4.6, pad)) return 'building'; for (const b of W.boats) if (inBox(p, b.x, b.y - 1, b.y + 8, b.z, b.yaw, 1.8, 1.0, pad)) return 'building'; }
  return null;
}
