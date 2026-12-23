// Gives the valley of ../foehn the shape of the Alps: the knee-high noise of its slopes goes, and in
// its place come benches of meadow and forest with bands of cliff between them (Lauterbrunnen, the
// Säntis). What the game stands on stays as it was: rivers, lakes, pads, the fortress, the gorge, and
// the ground under every low racing line.
//   node tools/alps.mjs        ../foehn/assets/terrain.bin -> assets/terrain.bin   (the original is only read)
import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
import { initTerrain, T, groundAt } from '../js/sim/terrain.js';
import { EVENTS, buildEvent } from '../js/sim/courses.js';
import { fbm } from '../js/sim/noise.js';
import { SITE } from '../js/sim/castleSite.js';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), SRC = path.join(ROOT, '../foehn/assets/terrain.bin');
const meta = JSON.parse(fs.readFileSync(path.join(ROOT, 'assets/meta.json'))), b = fs.readFileSync(SRC);
initTerrain(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), meta);
const n = T.n, c = T.cell, half = T.half, H = Float32Array.from(T.H);
const clamp = (x, a, b2) => Math.min(b2, Math.max(a, x)), ss = (a, b2, x) => { const t = clamp((x - a) / (b2 - a), 0, 1); return t * t * (3 - 2 * t); };
const box = (src, r) => {
  const tmp = new Float32Array(n * n), out = new Float32Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0, s = 0, q = 0; i < n; i++) { if (i === 0) { for (let a = 0; a <= r; a++) { s += src[j * n + a]; q++; } } else { if (i + r < n) { s += src[j * n + i + r]; q++; } if (i - r - 1 >= 0) { s -= src[j * n + i - r - 1]; q--; } } tmp[j * n + i] = s / q; }
  for (let i = 0; i < n; i++) for (let j = 0, s = 0, q = 0; j < n; j++) { if (j === 0) { for (let a = 0; a <= r; a++) { s += tmp[a * n + i]; q++; } } else { if (j + r < n) { s += tmp[(j + r) * n + i]; q++; } if (j - r - 1 >= 0) { s -= tmp[(j - r - 1) * n + i]; q--; } } out[j * n + i] = s / q; }
  return out;
};
const gauss = (s, r) => box(box(box(s, r), r), r);
// 0 where nothing may change .. 1 where the new shape is whole
const free = new Float32Array(n * n).fill(1), soft = new Float32Array(n * n).fill(1);       // free: the staircase; soft: the smoothing alone
const keep = (x, z, r, ramp, free = globalThis.mask) => {
  const R = r + ramp, i0 = Math.max(0, Math.floor((x - R + half) / c)), i1 = Math.min(n - 1, Math.ceil((x + R + half) / c)), j0 = Math.max(0, Math.floor((z - R + half) / c)), j1 = Math.min(n - 1, Math.ceil((z + R + half) / c));
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) { const d = Math.hypot(-half + i * c - x, -half + j * c - z), k = ss(r, R, d); if (k < free[j * n + i]) free[j * n + i] = k; }
};
globalThis.mask = free;
for (const r of meta.rivers) r.pts.forEach((p, i) => { if (i % 4 === 0) keep(p[0], p[2], r.name === 'gorge' ? 190 : 45, r.name === 'gorge' ? 160 : 110); });
for (const p of Object.values(meta.pads)) keep(p[0], p[2], p[3] * 1.25 + 12, 130);
for (const f of meta.falls) keep(f.x, f.z, 90, 120);
keep(SITE.x, SITE.z, 300, 260); if (meta.hole) keep(meta.hole.x, meta.hole.z, 150, 100);
for (const ev of EVENTS) for (const [i, q] of buildEvent(ev).path.entries()) if (i % 3 === 0 && !q.under && q[1] - groundAt(q[0], q[2]) < 60) keep(q[0], q[2], 40, 110);
globalThis.mask = soft;
for (const r of meta.rivers) r.pts.forEach((p, i) => { if (i % 3 === 0) keep(p[0], p[2], r.name === 'gorge' ? 190 : 22, r.name === 'gorge' ? 160 : 40); });
for (const p of Object.values(meta.pads)) keep(p[0], p[2], p[3] + 6, 50);
for (const f of meta.falls) keep(f.x, f.z, 90, 120);
keep(SITE.x, SITE.z, 300, 200); if (meta.hole) keep(meta.hole.x, meta.hole.z, 150, 100);
for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
  const k = j * n + i, x = -half + i * c, z = -half + j * c, e = Math.min(i, j, n - 1 - i, n - 1 - j) * c;
  let f = ss(40, 420, e);
  for (const L of T.lakes) { const dx = Math.max(L.x0 - x, 0, x - L.x1), dz = Math.max(L.z0 - z, 0, z - L.z1); if (Math.hypot(dx, dz) < 60) f = Math.min(f, ss(L.level + 3, L.level + 45, H[k])); }
  free[k] = Math.min(free[k], f); soft[k] = Math.min(soft[k], f);
}
const S1 = gauss(H, 2), S2 = gauss(H, 9), out = new Float32Array(n * n);
let moved = 0, most = 0;
for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
  const k = j * n + i, x = -half + i * c, z = -half + j * c, i0 = Math.max(0, i - 2), i1 = Math.min(n - 1, i + 2), j0 = Math.max(0, j - 2), j1 = Math.min(n - 1, j + 2);
  const sl = Math.hypot((S2[j * n + i1] - S2[j * n + i0]) / ((i1 - i0) * c), (S2[j1 * n + i] - S2[j0 * n + i]) / ((j1 - j0) * c));
  // high up the ridges stay sharp; below, only the broad shape is kept
  const hi = ss(1900, 2550, H[k]); let base = S1[k] * (1 - 0.55 * hi) + H[k] * 0.55 * hi; base += (H[k] - S1[k]) * 0.14;
  // the staircase: gentle benches, steep risers. The bands dip and wander, and here and there they die out
  const w1 = fbm(x / 1100, z / 1100, 3, 401), w2 = fbm(x / 300, z / 300, 3, 402), P = 245;
  const t = (base + 330 * w1 + 75 * w2 + x * 0.06) / P, fl = Math.floor(t), fr = t - fl, st = fr < 0.6 ? 0.24 * ss(-0.35, 0.95, fr / 0.6) / ss(-0.35, 0.95, 1) : 0.24 + 0.76 * ss(0, 1, (fr - 0.6) / 0.4);
  const amp = ss(0.26, 0.5, sl) * (1 - 0.7 * ss(1.1, 1.9, sl)) * clamp(0.30 + 2.6 * fbm(x / 620 + fl * 17.3, z / 620 - fl * 9.1, 3, 403), 0, 1) * (1 - 0.35 * hi);
  let h = (st - fr) * P * amp;
  // gullies down the cliffs, so that they are not walls of a house
  h -= 9 * amp * Math.max(0, 0.35 - Math.abs(fbm(x / 95, z / 95, 3, 404))) * ss(0.6, 0.75, fr);
  h = H[k] + (base - H[k]) * soft[k] + h * free[k]; out[k] = h; const d = Math.abs(h - H[k]); moved += d; most = Math.max(most, d);
}
const u = new Uint16Array(n * n); for (let k = 0; k < u.length; k++) u[k] = clamp(Math.round(out[k] / meta.hscale), 0, 65535);
fs.writeFileSync(process.argv[2] || path.join(ROOT, 'assets/terrain.bin'), Buffer.from(u.buffer));
console.log(`moved ${(moved / n / n).toFixed(1)} m on average, ${most.toFixed(0)} m at most`);
