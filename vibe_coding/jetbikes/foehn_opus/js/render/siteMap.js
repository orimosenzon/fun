// What people have done to the ground, painted from above: lanes, the paved square, the trodden yard
// of the tournament, gardens, and the shadows of the houses for the distance where the shadow map does
// not reach. Four squares of land share one picture; the ground (terrain.js) and the grass read it.
// red: gravel. green: sunlight that arrives. blue: bare earth and garden beds.
import * as THREE from '../../lib/three.module.min.js';
import { T, groundAt } from '../sim/terrain.js';
import { S } from '../sim/scenery.js';
import { W } from '../sim/swiss.js';
import { HAMLET } from '../sim/ringSite.js';

export const SITES = [new THREE.Vector4(), new THREE.Vector4(), new THREE.Vector4(), new THREE.Vector4()], siteTex = { value: null };
export const SITE_GLSL = /* glsl */`
uniform sampler2D uSite; uniform vec4 uSites[4];
vec3 siteAt(vec2 xz, float lod) {
  for (int i = 0; i < 4; i++) { vec2 q = (xz - uSites[i].xy) / uSites[i].z; if (max(abs(q.x), abs(q.y)) < 0.995) return textureLod(uSite, (q * 0.5 + 0.5) * 0.5 + 0.5 * vec2(float(i % 2), float(i / 2)), lod).rgb; }
  return vec3(0.0, 1.0, 0.0);
}`;
const PX = 1024, BIG = 330;
export function buildSiteMap() {
  const V = T.meta.pads.village, B = T.meta.pads.base, C = W.camp; SITES[0].set(V[0], V[2], BIG, 0); SITES[1].set(C.x, C.z + 12, 120, 0); SITES[2].set(B[0], B[2] + 20, 120, 0); SITES[3].set(HAMLET.x + 20, HAMLET.z, 160, 0);
  const mk = () => { const c = document.createElement('canvas'); c.width = c.height = PX * 2; return c; }, base = mk(), g = base.getContext('2d'); g.fillStyle = '#00ff00'; g.fillRect(0, 0, PX * 2, PX * 2);
  const inTile = (g, i, fn) => { const s = SITES[i], k = PX / (2 * s.z); g.save(); g.beginPath(); g.rect((i % 2) * PX + 4, (i >> 1) * PX + 4, PX - 8, PX - 8); g.clip(); g.translate((i % 2) * PX + PX / 2, (i >> 1) * PX + PX / 2); g.scale(k, k); g.translate(-s.x, -s.y); fn(g, s); g.restore(); };
  g.globalCompositeOperation = 'lighter'; g.lineCap = g.lineJoin = 'round'; const lane = (g, w, P, c = '#ff0000') => { g.strokeStyle = c; g.lineWidth = w; g.beginPath(); P.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.stroke(); }, disc = (g, x, z, r, c) => { g.fillStyle = c; g.beginPath(); g.arc(x, z, r, 0, 7); g.fill(); };
  const front = (b, r = b.d / 2 + 6) => [b.x + Math.sin(b.yaw) * r, b.z + Math.cos(b.yaw) * r], beds = (g, s) => { for (const b of S.props) if (Math.abs(b.x - s.x) < s.z && Math.abs(b.z - s.y) < s.z && b.type !== 'well') { g.save(); g.translate(b.x, b.z); g.rotate(-b.yaw); g.filter = 'blur(2px)'; g.fillStyle = 'rgba(0,0,255,0.55)'; g.fillRect(-b.w / 2 - 1.2, -b.d / 2 - 1.2, b.w + 2.4, b.d + 2.4); g.filter = 'none'; if (b.type === 'chalet') { g.fillStyle = 'rgba(0,0,255,0.75)'; for (let k = 0; k < 4; k++) g.fillRect(b.w / 2 + 2.4 + k * 1.3, -b.d / 2, 0.8, b.d * 0.7); } g.restore(); } };
  inTile(g, 0, (g, s) => {
    const [x, , z] = V, home = S.props.filter((b) => Math.hypot(b.x - x, b.z - z) < 160); disc(g, x, z, 25, '#ff0000'); g.strokeStyle = '#ff0000'; for (const [r, w, a0, a1] of [[63, 3.2, 0.3, 5.1], [97, 2.8, -1.2, 1.5], [97, 2.8, 2.5, 4.3]]) { g.lineWidth = w; g.beginPath(); for (let k = 0; k <= 60; k++) { const a = a0 + (a1 - a0) * k / 60, q = r + 4 * Math.sin(a * 3 + r) + 2 * Math.sin(a * 7); g.lineTo(x + Math.cos(a) * q, z + Math.sin(a) * q); } g.stroke(); }
    // the roads out: where the gap between the houses is widest, towards the lake, the station, the base and the river
    for (const [tx, tz] of [[x + 340, z + 90], [W.cable.a[0], W.cable.a[1]], [x - 340, z + 40], [x - 60, z - 340]]) { const a0 = Math.atan2(tz - z, tx - x); let best = -1, ba = a0; for (let d = -0.6; d <= 0.6; d += 0.04) { const a = a0 + d; let m = 99; for (const b of home) { const u = (b.x - x) * Math.cos(a) + (b.z - z) * Math.sin(a), v = Math.abs(-(b.x - x) * Math.sin(a) + (b.z - z) * Math.cos(a)); if (u > 20 && u < 150) m = Math.min(m, v); } m -= Math.abs(d) * 3; if (m > best) { best = m; ba = a; } } const P = [22, 60, 97, 140].map((r) => [x + Math.cos(ba) * r, z + Math.sin(ba) * r]), e = P[3]; for (let k = 1; k <= 12; k++) { const t = k / 12, m = [e[0] + Math.cos(ba) * 60, e[1] + Math.sin(ba) * 60]; P.push([(1 - t) ** 2 * e[0] + 2 * t * (1 - t) * m[0] + t * t * tx, (1 - t) ** 2 * e[1] + 2 * t * (1 - t) * m[1] + t * t * tz]); } lane(g, 3.8, P); }
    for (const b of home) if (b.type === 'chalet' || b.type === 'church') lane(g, b.type === 'church' ? 3.4 : 1.6, [front(b, 2), front(b, b.type === 'church' ? 24 : 15)]); beds(g, s);
  });
  inTile(g, 1, (g) => { g.save(); g.translate(C.x, C.z); g.rotate(-C.yaw); g.filter = 'blur(3px)'; g.fillStyle = 'rgba(0,0,255,0.85)'; g.fillRect(-C.tilt - 5, -5, 2 * C.tilt + 10, 10); g.fillStyle = 'rgba(0,0,255,0.45)'; g.fillRect(-C.tilt - 9, -10, 2 * C.tilt + 18, 20); g.fillRect(-46, 20, 100, 9); g.restore(); for (const q of C.tents) disc(g, q.x, q.z, q.r * 1.5, 'rgba(0,0,255,0.4)'); });
  inTile(g, 2, (g, s) => { const [x, , z] = B, h = S.props.find((b) => b.type === 'hangar'), t = S.props.find((b) => b.type === 'tower'); lane(g, 15, [[x, z], [h.x, h.z - 8]]); lane(g, 4, [[x, z + 10], [t.x, t.z - 4]]); lane(g, 4, [[x, z + 24], [x - 60, z + 40], [x - 130, z + 34]]); beds(g, s); });
  inTile(g, 3, (g, s) => { lane(g, 5, [[HAMLET.x - 170, HAMLET.z + 8], [HAMLET.x - 60, HAMLET.z - 3], [HAMLET.x + 60, HAMLET.z], [HAMLET.x + 200, HAMLET.z + 12]]); for (const b of S.props) if (b.type === 'chalet' && Math.hypot(b.x - s.x, b.z - s.y) < 140) lane(g, 2, [front(b, 2), front(b, b.d / 2 + 22)]); beds(g, s); });
  const out = mk(), o = out.getContext('2d'), tex = new THREE.CanvasTexture(out); tex.flipY = false; tex.minFilter = THREE.LinearMipmapLinearFilter; tex.magFilter = THREE.LinearFilter; siteTex.value = tex;
  const hull = (P) => { P.sort((a, b) => a[0] - b[0] || a[1] - b[1]); const half = (P) => { const h = []; for (const p of P) { while (h.length > 1 && (h[h.length - 1][0] - h[h.length - 2][0]) * (p[1] - h[h.length - 2][1]) - (h[h.length - 1][1] - h[h.length - 2][1]) * (p[0] - h[h.length - 2][0]) <= 0) h.pop(); h.push(p); } h.pop(); return h; }; return [...half(P), ...half([...P].reverse())]; };
  // the shadows, painted anew for every hour of the day
  return { shade(sun, soft) {
    o.globalCompositeOperation = 'source-over'; o.drawImage(base, 0, 0); o.globalCompositeOperation = 'multiply'; if (soft > 0.5) { tex.needsUpdate = true; return; } const l = 1 / Math.max(0.12, sun[1]), dx = -sun[0] * l, dz = -sun[2] * l; o.fillStyle = '#ff38ff';
    for (let i = 0; i < 4; i++) inTile(o, i, (g, s) => { const near = (x, z) => Math.abs(x - s.x) < s.z + 40 && Math.abs(z - s.y) < s.z + 40, cast = (P, h0, Q, h) => { const H = hull([...P.map((p) => [p[0] + dx * h0, p[1] + dz * h0]), ...Q.map((p) => [p[0] + dx * h, p[1] + dz * h])]); g.beginPath(); H.forEach((p, k) => (k ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.closePath(); g.fill(); };
      g.beginPath(); for (const b of S.props) if (near(b.x, b.z)) { const c = Math.cos(b.yaw), q = Math.sin(b.yaw), at = (x, z) => [b.x + x * c + z * q, b.z - x * q + z * c], w = b.w / 2, d = b.d / 2, H = b.h * 1.45, e = H * 0.62; const F = [at(-w, -d), at(w, -d), at(w, d), at(-w, d)], E = [at(-w - 1.2, -d - 1.4), at(w + 1.2, -d - 1.4), at(w + 1.2, d + 1.4), at(-w - 1.2, d + 1.4), at(0, -d - 1.4), at(0, d + 1.4)]; const P = [...F.map((p) => [...p]), ...E.slice(0, 4).map((p) => [p[0] + dx * e, p[1] + dz * e]), ...E.slice(4).map((p) => [p[0] + dx * H, p[1] + dz * H])]; cast(P, 0, P, 0); if (b.steeple) { const T0 = [at(-3, -d), at(3, -d), at(3, -d + 6), at(-3, -d + 6)], c0 = [at(0, -d + 3)]; cast(T0, 0, T0, b.steeple * 0.62); cast(T0, b.steeple * 0.6, c0, b.steeple); } }
      if (i === 0) for (const b of W.rail.bays) if (near(b.p[0], b.p[2])) { const c = Math.cos(b.yaw), q = Math.sin(b.yaw), at = (u, v) => [b.p[0] + u * c + v * q, b.p[2] - u * q + v * c], h = b.p[1] - groundAt(b.p[0], b.p[2]), P = [at(-11, -3), at(11, -3), at(11, 3), at(-11, 3)], F = [at(-12.4, -3), at(-8.4, -3), at(-8.4, 3), at(-12.4, 3)]; if (h > 6) { cast(P, h - 3, P, h + 1); cast(F, 0, F, h); } }
      for (const [x, y, z, h] of W.trees) if (near(x, z)) { g.beginPath(); g.ellipse(x + dx * h * 0.62, z + dz * h * 0.62, h * 0.36 * Math.min(2, Math.hypot(1, Math.hypot(dx, dz) * 0.7)), h * 0.32, Math.atan2(dz, dx), 0, 7); g.fill(); }
      if (i === 1) { const c = W.camp; for (const q of c.tents) cast([[q.x - q.r, q.z], [q.x + q.r, q.z], [q.x, q.z - q.r], [q.x, q.z + q.r]], 0, [[q.x, q.z]], q.h); const cs = Math.cos(c.yaw), sn = Math.sin(c.yaw), P = [[-14, 10], [14, 10], [14, 16], [-14, 16]].map(([x, z]) => [c.x + x * cs + z * sn, c.z - x * sn + z * cs]); cast(P, 0, P, 7); }
    }); tex.needsUpdate = true;
  } };
}
