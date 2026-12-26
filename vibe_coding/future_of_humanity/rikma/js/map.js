// יצירת המפה: יבשת אחת עם אגמים, נחלים, יערות ורכסים. דטרמיניסטי לפי זרע.
export const N = 96;
export const T = { water: 0, sand: 1, grass: 2, fertile: 3, forest: 4, hill: 5, peak: 6 };
export const idx = (x, z) => (z | 0) * N + (x | 0);
export const inside = (x, z) => x >= 0 && z >= 0 && x < N && z < N;
export function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function noise(seed) {
  const r = rng(seed), g = new Float32Array(65536).map(() => r());
  const at = (x, y) => g[((y & 255) << 8) | (x & 255)], s = t => t * t * (3 - 2 * t);
  const one = (x, y) => { const X = Math.floor(x), Y = Math.floor(y), u = s(x - X), v = s(y - Y); return (at(X, Y) * (1 - u) + at(X + 1, Y) * u) * (1 - v) + (at(X, Y + 1) * (1 - u) + at(X + 1, Y + 1) * u) * v; };
  return (x, y, o = 4) => { let a = .5, f = 1, t = 0, n = 0; for (let i = 0; i < o; i++) { t += a * one(x * f, y * f); n += a; a *= .5; f *= 2.03; } return t / n; };
}
export const STARTS = [[21, 22], [74, 74], [75, 21], [20, 75]];
export const VILLAGES = [[48, 48], [48, 16], [48, 80], [15, 48], [81, 48]];
export function makeMap(seed) {
  const n1 = noise(seed), n2 = noise(seed + 77), n3 = noise(seed + 191), r = rng(seed + 5);
  const h = new Float32Array((N + 1) * (N + 1)), t = new Uint8Array(N * N);
  const keep = [...STARTS.map(p => [...p, 11]), ...VILLAGES.map(p => [...p, 6])];
  const flat = (x, z) => { let k = 0; for (const [a, b, R] of keep) { const d = Math.hypot(x - a, z - b); k = Math.max(k, 1 - Math.min(1, Math.max(0, (d - R * .55) / (R * .6)))); } return k * k * (3 - 2 * k); };
  // שבילי מעבר בין כל זוג נקודות סמוכות, כדי שהיבשת תישאר מחוברת
  const links = [[0, 4], [0, 5], [0, 7], [1, 4], [1, 6], [1, 8], [2, 4], [2, 5], [2, 8], [3, 4], [3, 6], [3, 7]].map(([a, b]) => [keep[a], keep[b]]);
  const road = (x, z) => { let m = 99; for (const [[ax, az], [bx, bz]] of links) { const dx = bx - ax, dz = bz - az, u = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz))), w = (n3(x / 9, z / 9, 2) - .5) * 7; m = Math.min(m, Math.abs(Math.hypot(x - ax - u * dx, z - az - u * dz) + w * Math.sin(u * Math.PI))); } return Math.max(0, 1 - m / 4); };
  for (let z = 0; z <= N; z++) for (let x = 0; x <= N; x++) {
    let v = (n1(x / 21, z / 21, 5) - .5) * 9 + .75;
    const ridge = 1 - Math.abs(n2(x / 19, z / 19, 3) - .5) * 9; if (ridge > 0) v += ridge * ridge * 3.4;
    const f = Math.max(flat(x, z), road(x, z) * .9); v = v * (1 - f) + .85 * f;
    h[z * (N + 1) + x] = Math.max(-1.6, v);
  }
  for (let z = 0; z < N; z++) for (let x = 0; x < N; x++) {
    const q = (h[z * (N + 1) + x] + h[z * (N + 1) + x + 1] + h[(z + 1) * (N + 1) + x] + h[(z + 1) * (N + 1) + x + 1]) / 4;
    const w = n3(x / 11 + 40, z / 11, 3), f2 = n2(x / 8 + 90, z / 8, 3);
    t[idx(x, z)] = q < -.05 ? T.water : q < .22 ? T.sand : q > 3.1 ? T.peak : q > 2 ? T.hill : (w > .56 && flat(x, z) < .75) ? T.forest : f2 > .55 ? T.fertile : T.grass;
  }
  return { seed, h, t, r: r() };
}
export function heightAt(m, x, z) {
  x = Math.max(0, Math.min(N - .001, x)); z = Math.max(0, Math.min(N - .001, z)); const X = x | 0, Z = z | 0, u = x - X, v = z - Z, W = N + 1, a = Z * W + X;
  return (m.h[a] * (1 - u) + m.h[a + 1] * u) * (1 - v) + (m.h[a + W] * (1 - u) + m.h[a + W + 1] * u) * v;
}
export const walk = t => t !== T.water && t !== T.peak;
// שדה זרימה: המרחק מכל תא אל היעד. כל היחידות שהולכות לאותו מקום חולקות אותו.
const cost = t => t === T.hill ? 2.1 : t === T.forest ? 1.6 : 1;
export function flow(m, tx, tz) {
  const key = idx(tx, tz); m.fields ??= new Map(); if (m.fields.has(key)) { const f = m.fields.get(key); m.fields.delete(key); m.fields.set(key, f); return f; }
  const d = new Float32Array(N * N).fill(1e9), B = Array.from({ length: 64 }, () => []); d[key] = 0; B[0].push(key); let left = 1;
  for (let b = 0; left; b++) { const q = B[b & 63]; while (q.length) { const c = q.pop(); left--; const v = d[c]; if (((v * 4) | 0) < b - 0 && ((v * 4) | 0) !== b) continue; const x = c % N, z = (c / N) | 0;
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) { if (!dx && !dz) continue; const X = x + dx, Z = z + dz; if (!inside(X, Z)) continue; const j = Z * N + X, t = m.t[j]; if (!walk(t)) continue; if (dx && dz && (!walk(m.t[z * N + X]) || !walk(m.t[Z * N + x]))) continue; const nv = v + cost(t) * (dx && dz ? 1.414 : 1); if (nv < d[j] - 1e-4) { d[j] = nv; B[((nv * 4) | 0) & 63].push(j); left++; } } } }
  if (m.fields.size > 60) m.fields.delete(m.fields.keys().next().value); m.fields.set(key, d); return d;
}
export function nearestWalk(m, x, z) { for (let r = 0; r < 14; r++) for (let a = 0; a < 16; a++) { const X = Math.round(x + Math.cos(a / 16 * 6.283) * r), Z = Math.round(z + Math.sin(a / 16 * 6.283) * r); if (inside(X, Z) && walk(m.t[idx(X, Z)])) return [X + .5, Z + .5]; } return [x, z]; }
