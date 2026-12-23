// The buildings of the valley, one function for each kind. Every one stands with its front towards +z,
// its floor at y = 0, and keeps to the measures of sim/swiss.js (what is seen is what is hit).
// lo: the same house for the far distance, a tenth of the triangles.
import { M, hex, Stuff } from './stuff.js';
import { pbox, addCyl, lathe, limb, ball, rng } from './meshkit.js';

export const WOOD = ['#6b3f22', '#4a2a17', '#7d4c28', '#33211a', '#8a5a33', '#583420', '#6f4a35'].map(hex);
const ROOF = ['#5b554e', '#5a4538', '#4c4a47', '#684538', '#574c42', '#4a4642', '#6a4a3a'].map(hex);
const SHUT = ['#2f6b3c', '#a8262a', '#2d5f74', '#a8262a', '#35713f', '#8c2f26', '#e8e2d2'].map(hex);
const WALL = ['#f1e8d6', '#efe6d8', '#f3ead2', '#e8dcc6', '#f2ebe0', '#eadfca', '#f0e4cc'].map(hex);
const WHITE = hex('#f3efe6'), STONE = hex('#8f8a80'), DARK = hex('#1a1512'), GOLD = hex('#d9a53a'), RED = hex('#c8202a');
const FLOWER = ['#d8203a', '#e23a5a', '#d42a22', '#f0f0e8'].map(hex);

// the four walls in turn, each as a frame in which it is the plane z = 0 that looks along +z
export function onWall(B, side, w, d, fn) { const a = [[0, 0, d / 2, 0], [w / 2, 0, 0, Math.PI / 2], [0, 0, -d / 2, Math.PI], [-w / 2, 0, 0, -Math.PI / 2]][side]; B.push([a[0], a[1], a[2]], a[3]); fn(side % 2 ? d : w); B.pop(); }
export function pane(B, x, y, w, h, r) { B.use(M.GLASS, 0.9); B.quad([x - w / 2, y, 0.03], [x + w / 2, y, 0.03], [x + w / 2, y + h, 0.03], [x - w / 2, y + h, 0.03], [r(), r(), r()], [0, 0, 1], null, [[0, 0.02], [w, 0.02], [w, 0.98], [0, 0.98]]); }
export function windowAt(B, x, y, w, h, r, o = {}) {
  pane(B, x, y, w, h, r); if (o.lo) return;
  B.use(M.PAINT); const c = o.frame || WHITE, t = 0.07, b = (x0, x1, y0, y1, z1 = 0.09) => pbox(B, x0, x1, y0, y1, 0, z1, c);
  b(x - w / 2 - t, x - w / 2, y - t, y + h + t); b(x + w / 2, x + w / 2 + t, y - t, y + h + t); b(x - w / 2, x + w / 2, y + h, y + h + t); b(x - w / 2 - 0.12, x + w / 2 + 0.12, y - t, y, 0.16); b(x - 0.025, x + 0.025, y, y + h, 0.06); b(x - w / 2, x + w / 2, y + h * 0.62, y + h * 0.62 + 0.045, 0.06);
  if (o.shut) { B.use(M.BOARDS); for (const s of [-1, 1]) { const x0 = x + s * (w / 2 + t + 0.03), x1 = x0 + s * w * 0.52; pbox(B, Math.min(x0, x1), Math.max(x0, x1), y - 0.04, y + h + 0.04, 0.02, 0.08, o.shut); } }
  if (o.flower) { B.use(M.BOARDS); pbox(B, x - w / 2 - 0.1, x + w / 2 + 0.1, y - 0.36, y - 0.12, 0.05, 0.36, WOOD[1]); B.use(M.FLOWERS); pbox(B, x - w / 2 - 0.16, x + w / 2 + 0.16, y - 0.22, y + 0.16, 0.08, 0.5, o.flower); }
}
// two slopes, ridge along z. over: how far the roof reaches past the walls at the eaves and at the gables
export function gableRoof(B, w, d, eave, ridge, col, o = {}) {
  const { ox = 1.1, oz = 1.3, t = 0.24, lo = false, mat = M.TILES } = o, m = (ridge - eave) / (w / 2), X = w / 2 + ox, y0 = eave - m * ox, z = d / 2 + oz;
  for (const s of [-1, 1]) {
    B.use(mat); B.quad([s * X, y0 + t, z], [s * X, y0 + t, -z], [0, ridge + t, -z], [0, ridge + t, z], col, [s * m, 1, 0]);
    B.use(M.BOARDS, 0.5); B.quad([s * X, y0, z], [s * X, y0, -z], [0, ridge, -z], [0, ridge, z], o.under || WOOD[4], [-s * m, -1, 0]);
    B.use(M.BOARDS, 0.95); const f = o.fascia || WOOD[4]; for (const zz of [z, -z]) B.quad([s * X, y0 - 0.06, zz], [0, ridge - 0.06, zz], [0, ridge + t + 0.05, zz], [s * X, y0 + t + 0.05, zz], f, [0, 0, Math.sign(zz)]);
    B.quad([s * X, y0 - 0.04, z], [s * X, y0 - 0.04, -z], [s * X, y0 + t, -z], [s * X, y0 + t, z], f, [s, 0, 0]);
  }
  if (lo) return;
  B.use(M.TILES); B.push([0, ridge + t + 0.02, 0]); limb(B, [0, 0, z], [0, 0, -z], 0.13, 0.13, col.map((c) => c * 0.8), 6); B.pop();
  B.use(M.BOARDS, 0.6); for (const x of [0, -w / 4, w / 4, -w / 2 + 0.15, w / 2 - 0.15]) { const y = ridge - Math.abs(x) * m; for (const e of [1, -1]) pbox(B, x - 0.11, x + 0.11, y - 0.34, y - 0.04, e > 0 ? d / 2 - 0.1 : -z + 0.25, e > 0 ? z - 0.25 : -d / 2 + 0.1, o.under || WOOD[0]); }
}
function gableWall(B, w, y0, y1, z, col, s) { B.tri([-w / 2, y0, z], [w / 2, y0, z], [0, y1, z], col, [0, 0, s]); }
function railing(B, x0, x1, y, z, wood, o) {           // boards cut to a pattern, a handrail, geraniums hanging over it
  B.use(M.BOARDS); pbox(B, x0, x1, y + 0.98, y + 1.07, z - 0.05, z + 0.07, wood); pbox(B, x0, x1, y + 0.06, y + 0.14, z - 0.03, z + 0.04, wood);
  if (o.lo) { B.quad([x0, y + 0.1, z], [x1, y + 0.1, z], [x1, y + 1, z], [x0, y + 1, z], wood, [0, 0, 1]); } else for (let x = x0 + 0.04; x < x1 - 0.1; x += 0.235) { B.quad([x, y + 0.12, z + 0.01], [x + 0.17, y + 0.12, z + 0.01], [x + 0.17, y + 0.5, z + 0.01], [x, y + 0.5, z + 0.01], wood, [0, 0, 1]); B.quad([x + 0.035, y + 0.5, z + 0.01], [x + 0.135, y + 0.5, z + 0.01], [x + 0.135, y + 0.99, z + 0.01], [x + 0.035, y + 0.99, z + 0.01], wood, [0, 0, 1]); }
  if (o.flower) { B.use(M.FLOWERS); pbox(B, x0 + 0.15, x1 - 0.15, y + 0.62, y + 1.24, z + 0.06, z + 0.44, o.flower); }
}

export function chalet(B, i, dims, lo = false) {
  const [w, d, H] = dims, r = rng(77 + i * 31), wood = WOOD[i % 7], roof = ROOF[i % 7], shut = SHUT[i % 7], wall = WALL[i % 7], fl = FLOWER[i % 3], hb = 2.55, eave = H * 0.62, two = eave - hb > 2.2, o = { lo, shut, flower: fl };
  // a stone footing (deep, for the side that hangs over the slope), a whitewashed ground floor
  B.use(M.STONE); pbox(B, -w / 2 - 0.12, w / 2 + 0.12, -3.2, 0.55, -d / 2 - 0.12, d / 2 + 0.12, STONE);
  B.use(M.PLASTER); pbox(B, -w / 2, w / 2, 0.5, hb, -d / 2, d / 2, wall);
  // the timber above, a hand wider, with its corner posts
  const W = w + 0.36, D = d + 0.36; B.use(M.LOGS); pbox(B, -W / 2, W / 2, hb, eave, -D / 2, D / 2, wood); gableWall(B, W, eave - 0.01, H - 0.1, D / 2, wood, 1); gableWall(B, W, eave - 0.01, H - 0.1, -D / 2, wood, -1);
  gableRoof(B, w, d, eave, H - 0.26, roof, { ox: 1.35, oz: 1.7, lo, under: WOOD[(i + 4) % 7] });
  if (!lo) {
    B.use(M.BOARDS); pbox(B, -W / 2 - 0.04, W / 2 + 0.04, hb - 0.16, hb + 0.12, -D / 2 - 0.04, D / 2 + 0.04, wood.map((c) => c * 0.7));
    B.use(M.PAINT); for (let x = -W / 2 + 0.3; x < W / 2 - 0.2; x += 0.42) pbox(B, x, x + 0.2, hb + 0.17, hb + 0.27, D / 2, D / 2 + 0.05, i % 2 ? WHITE : GOLD);      // a carved frieze
    for (const x of [-W / 2, W / 2]) for (const z of [-D / 2, D / 2]) { B.use(M.BOARDS); pbox(B, x - 0.13, x + 0.13, hb, eave - 0.1, z - 0.13, z + 0.13, wood.map((c) => c * 0.75)); }
  }
  const n = w > 10.5 ? 4 : 3, wy = hb + 0.85;
  onWall(B, 0, w, d, () => {
    for (let k = 0; k < n; k++) { const x = (k - (n - 1) / 2) * (w / n); if (k === (i % n)) continue; windowAt(B, x, 1.0, 1.0, 1.1, r, o); }
    const dx = ((i % n) - (n - 1) / 2) * (w / n); B.use(M.BOARDS); pbox(B, dx - 0.55, dx + 0.55, 0.3, 2.3, 0, 0.09, shut); if (!lo) { B.use(M.STONE); pbox(B, dx - 0.9, dx + 0.9, -0.4, 0.3, 0, 1.0, STONE); pbox(B, dx - 0.9, dx + 0.9, -0.6, 0.08, 1.0, 1.5, STONE); }
  });
  onWall(B, 0, W, D, () => {
    for (let k = 0; k < n; k++) windowAt(B, (k - (n - 1) / 2) * (w / n), wy, 1.0, 1.15, r, { ...o, flower: null });
    const gy = eave + 0.25; windowAt(B, -0.75, gy, 0.85, 0.95, r, { ...o, flower: two ? null : fl, shut: null }); windowAt(B, 0.75, gy, 0.85, 0.95, r, { ...o, flower: two ? null : fl, shut: null });
    const bal = (y, x0, x1) => { B.use(M.BOARDS, 0.9); pbox(B, x0, x1, y - 0.12, y, 0, 1.25, wood); railing(B, x0, x1, y, 1.22, wood, o); if (!lo) { for (const s of [x0, x1]) { B.use(M.BOARDS); pbox(B, s - 0.05, s + 0.05, y + 0.1, y + 1.05, 0.05, 1.22, wood); } for (let k = 0; k <= 3; k++) { const x = x0 + 0.2 + (x1 - x0 - 0.4) * k / 3; limb(B, [x, y - 0.9, 0.05], [x, y - 0.1, 1.1], 0.09, 0.09, wood, 4); } } };
    bal(hb + 0.12, -W / 2, W / 2); if (H > 8.7) bal(eave - 0.05, -w * 0.30, w * 0.30);
  });
  for (const s of [1, 3]) onWall(B, s, w, d, (L) => { for (const x of [-L * 0.27, L * 0.27]) windowAt(B, x, 1.0, 0.95, 1.05, r, { ...o, flower: s === 1 ? fl : null }); });
  for (const s of [1, 3]) onWall(B, s, W, D, (L) => { for (const x of [-L * 0.27, L * 0.27]) windowAt(B, x, wy, 0.9, Math.min(1.1, eave - wy - 0.35), r, { ...o, flower: null }); });
  onWall(B, 2, W, D, (L) => { for (const x of [-L * 0.25, L * 0.25]) windowAt(B, x, wy, 0.9, 1.05, r, { ...o, flower: null }); });
  // chimney
  const cx = w * 0.24, cz = -d * 0.18; B.use(M.PLASTER); pbox(B, cx - 0.42, cx + 0.42, eave, H + 0.55, cz - 0.42, cz + 0.42, wall); B.use(M.STONE); pbox(B, cx - 0.55, cx + 0.55, H + 0.55, H + 0.72, cz - 0.55, cz + 0.55, STONE);
  if (!lo) {
    B.use(M.TILES); for (const s of [-1, 1]) B.quad([cx + s * 0.6, H + 0.95, cz - 0.6], [cx + s * 0.6, H + 0.95, cz + 0.6], [cx, H + 1.25, cz + 0.6], [cx, H + 1.25, cz - 0.6], roof, [s, 1, 0]);
    // firewood stacked against the sunny wall, a bench by the door
    B.use(M.BOARDS); for (let q = 0; q < 26; q++) { const z = -d * 0.36 + (q % 9) * 0.34, y = 0.15 + Math.floor(q / 9) * 0.3; limb(B, [w / 2 + 0.1, y, z], [w / 2 + 0.75, y, z], 0.15, 0.15, WOOD[4].map((c) => c * (0.9 + 0.5 * r())), 5); }
    const bx = (((i + 1) % n) - (n - 1) / 2) * (w / n); pbox(B, bx - 1, bx + 1, 0.42, 0.5, d / 2 + 0.25, d / 2 + 0.7, WOOD[2]); pbox(B, bx - 0.85, bx - 0.75, -0.2, 0.42, d / 2 + 0.3, d / 2 + 0.65, WOOD[2]); pbox(B, bx + 0.75, bx + 0.85, -0.2, 0.42, d / 2 + 0.3, d / 2 + 0.65, WOOD[2]);
  }
}
// a hut of the Alpine Club: rubble walls, shutters painted in the colours of the flag
export function hut(B, i, [w, d, H], lo = false) {
  const r = rng(500 + i), eave = H * 0.55; B.use(M.STONE); pbox(B, -w / 2, w / 2, -4, eave, -d / 2, d / 2, STONE.map((c) => c * 1.25)); gableWall(B, w, eave, H - 0.1, d / 2, STONE.map((c) => c * 1.25), 1); gableWall(B, w, eave, H - 0.1, -d / 2, STONE.map((c) => c * 1.25), -1);
  gableRoof(B, w, d, eave, H - 0.22, i % 2 ? ROOF[2] : ROOF[1], { ox: 0.7, oz: 0.9, lo });
  const win = (x, y) => { windowAt(B, x, y, 0.8, 0.9, r, { lo }); if (!lo) for (const s of [-1, 1]) { const x0 = x + s * 0.72; B.use(M.BOARDS); pbox(B, x0 - 0.25, x0 + 0.25, y - 0.05, y + 0.95, 0.02, 0.08, WHITE); for (const q of [0, 0.45]) pbox(B, x0 - 0.25, x0 + 0.25, y + q, y + q + 0.24, 0.06, 0.1, RED); } };
  onWall(B, 0, w, d, () => { win(-w * 0.28, 1.1); win(w * 0.28, 1.1); win(0, eave + 0.1); B.use(M.BOARDS); pbox(B, -0.5, 0.5, 0, 2.05, 0, 0.1, RED); }); for (const s of [1, 3]) onWall(B, s, w, d, (L) => { win(-L * 0.25, 1.1); win(L * 0.25, 1.1); });
  B.use(M.STONE); pbox(B, w * 0.2, w * 0.2 + 0.8, eave, H + 0.6, -d * 0.2, -d * 0.2 + 0.8, STONE);
  if (!lo) { flag(B, w / 2 + 1.2, d / 2 - 0.5, 7.5, 1.7); B.use(M.BOARDS); pbox(B, -w / 2, w / 2, -0.1, 0.05, d / 2, d / 2 + 2.6, WOOD[4]); for (const x of [-w * 0.3, w * 0.3]) { pbox(B, x - 0.9, x + 0.9, 0.68, 0.76, d / 2 + 1.1, d / 2 + 1.7, WOOD[4]); pbox(B, x - 0.9, x + 0.9, 0.4, 0.46, d / 2 + 2.0, d / 2 + 2.3, WOOD[4]); } }
}
// a hay barn of sun-blackened logs on stone feet
export function barn(B, i, [w, d, H], lo = false) {
  const eave = H * 0.58, wood = [WOOD[3], WOOD[1], WOOD[5]][i % 3]; B.use(M.STONE); pbox(B, -w / 2 + 0.1, w / 2 - 0.1, -3.5, 0.6, -d / 2 + 0.1, d / 2 - 0.1, STONE);
  B.use(M.LOGS); pbox(B, -w / 2, w / 2, 0.6, eave, -d / 2, d / 2, wood); gableWall(B, w, eave, H - 0.1, d / 2, wood, 1); gableWall(B, w, eave, H - 0.1, -d / 2, wood, -1); gableRoof(B, w, d, eave, H - 0.22, ROOF[(i + 1) % 7], { ox: 0.9, oz: 1.0, lo });
  onWall(B, 0, w, d, () => { B.use(M.BOARDS, 0.6); pbox(B, -1.3, 1.3, 0.6, 3.1, 0, 0.08, WOOD[2]); B.use(M.PAINT, 0.4); pbox(B, -0.8, 0.8, eave + 0.2, eave + 1.2, 0, 0.05, DARK); B.use(M.FLOWERS, 1); B.m = M.PAINT; pbox(B, -0.7, 0.7, eave + 0.2, eave + 0.65, 0.02, 0.22, hex('#b89a4a')); if (!lo) { B.use(M.BOARDS); limb(B, [2.0, -0.2, 1.4], [2.0, eave, 0.1], 0.05, 0.05, WOOD[4], 4); limb(B, [2.5, -0.2, 1.4], [2.5, eave, 0.1], 0.05, 0.05, WOOD[4], 4); for (let k = 1; k < 9; k++) { const y = -0.2 + (eave + 0.2) * k / 9, z = 1.4 - 1.3 * k / 9; limb(B, [2.0, y, z], [2.5, y, z], 0.03, 0.03, WOOD[4], 4); } } });
}
// a flag of the Confederation on its pole
export function flag(B, x, z, h, s = 2, cloth = RED, cross = true) {
  B.use(M.PAINT); limb(B, [x, -1, z], [x, h, z], 0.07, 0.05, WHITE, 6); B.use(M.METAL); ball(B, [x, h + 0.08, z], 0.12, GOLD, { k: 4, n: 6 }); cloth3(B, x + 0.06, h - s - 0.1, z, s, s, cloth, cross ? WHITE : null);
}
// held on its left edge. kind: 0 the cross of the Confederation; the arms of the knights: 1 per fess, 2 per pale, 3 chequy, 4 a bend
const ARMS = [(u, v) => (u > 1 && u < 8 && v === 2) || (u > 3 && u < 6 && v > 0 && v < 4), (u, v) => v > 2 || (v < 2 && v > 0 && u > 3 && u < 6), (u, v) => u > 4, (u, v) => (Math.floor(u / 2) + v) % 2 === 0, (u, v) => Math.abs(u / 2 - v) < 1.1];
export function cloth3(B, x, y, z, w, h, col, col2, kind = 0) {
  B.use(M.CLOTH); const n = [0, 0, 1], ns = [n, n, n, n], V = kind ? [0, 0.2, 0.4, 0.6, 0.8, 1] : [0, 0.19, 0.4, 0.6, 0.81, 1];
  for (let i = 0; i < 10; i++) for (let j = 0; j < 5; j++) { const a = w * i / 10, b = w * (i + 1) / 10, c = h * V[j], d = h * V[j + 1]; B.quad([x + a, y + c, z], [x + b, y + c, z], [x + b, y + d, z], [x + a, y + d, z], col2 && ARMS[kind](i, j) ? col2 : col, n, ns, [[a, 0.5], [b, 0.5], [b, 0.5], [a, 0.5]]); }
}
function archWin(B, x, y, w, h, r, lo) { pane(B, x, y, w, h, r); B.use(M.GLASS); const R = w / 2, c = [r(), r(), r()]; for (let k = 0; k < 8; k++) { const a = Math.PI * k / 8, b = Math.PI * (k + 1) / 8; B.tri([x, y + h, 0.03], [x + R * Math.cos(a), y + h + R * Math.sin(a), 0.03], [x + R * Math.cos(b), y + h + R * Math.sin(b), 0.03], c, [0, 0, 1], null, [[0, 0.5], [0.1, 0.5], [0.1, 0.6]]); if (!lo) { B.use(M.STONE); const o = R + 0.18; B.quad([x + R * Math.cos(a), y + h + R * Math.sin(a), 0.1], [x + o * Math.cos(a), y + h + o * Math.sin(a), 0.1], [x + o * Math.cos(b), y + h + o * Math.sin(b), 0.1], [x + R * Math.cos(b), y + h + R * Math.sin(b), 0.1], STONE, [0, 0, 1]); B.use(M.GLASS); } } if (!lo) { B.use(M.STONE); pbox(B, x - R - 0.18, x - R, y - 0.15, y + h, 0, 0.1, STONE); pbox(B, x + R, x + R + 0.18, y - 0.15, y + h, 0, 0.1, STONE); pbox(B, x - R - 0.3, x + R + 0.3, y - 0.3, y - 0.1, 0, 0.2, STONE); } }
export function clockFace(B, R, hour = 10.15) {
  B.use(M.PAINT); const disc = (r0, r1, z, c, n = 28) => { for (let k = 0; k < n; k++) { const a = k / n * 6.2832, b = (k + 1) / n * 6.2832; B.quad([r0 * Math.cos(a), r0 * Math.sin(a), z], [r1 * Math.cos(a), r1 * Math.sin(a), z], [r1 * Math.cos(b), r1 * Math.sin(b), z], [r0 * Math.cos(b), r0 * Math.sin(b), z], c, [0, 0, 1]); } };
  disc(0, R, 0.05, hex('#1c2f5e')); B.use(M.METAL); disc(R * 0.95, R * 1.06, 0.09, GOLD); for (let k = 0; k < 12; k++) { B.push([0, 0, 0.08], 0, 1, k * Math.PI / 6); pbox(B, -0.05 * R, 0.05 * R, R * 0.72, R * 0.92, 0, 0.03, GOLD); B.pop(); }
  B.push([0, 0, 0.12], 0, 1, -hour / 12 * 6.2832); pbox(B, -0.05 * R, 0.05 * R, -0.1 * R, R * 0.5, 0, 0.03, GOLD); B.pop(); B.push([0, 0, 0.15], 0, 1, -(hour % 1) * 6.2832); pbox(B, -0.035 * R, 0.035 * R, -0.14 * R, R * 0.8, 0, 0.03, GOLD); B.pop();
}
// the village church: a white nave, a tower at its back with a needle of slate, clocks, bells
export function church(B, w, d, H, S) {
  const r = rng(9), wall = hex('#f4efe4'), eave = H * 0.55, slate = hex('#4d4c4a'); B.use(M.STONE); pbox(B, -w / 2 - 0.2, w / 2 + 0.2, -3.5, 0.7, -d / 2 - 0.2, d / 2 + 0.2, STONE);
  B.use(M.PLASTER); pbox(B, -w / 2, w / 2, 0.6, eave, -d / 2, d / 2, wall); gableWall(B, w, eave, H - 0.1, d / 2, wall, 1); gableWall(B, w, eave, H - 0.1, -d / 2, wall, -1); gableRoof(B, w, d, eave, H - 0.2, slate, { ox: 0.45, oz: 0.35, under: WHITE, fascia: STONE });
  for (const s of [1, 3]) onWall(B, s, w, d, () => { for (const x of [-5, -1.2, 2.6, 6.4]) archWin(B, s === 1 ? -x : x, 2.0, 1.2, 2.6, r); B.use(M.STONE); for (const x of [-7, -3.1, 0.7, 4.5, 8.3]) pbox(B, (s === 1 ? -x : x) - 0.3, (s === 1 ? -x : x) + 0.3, 0, eave - 1, 0, 0.7, STONE); });
  onWall(B, 0, w, d, () => { archWin(B, -3, 2.2, 1, 2.2, r); archWin(B, 3, 2.2, 1, 2.2, r); B.push([0, eave + 1.2, 0]); clockFace(B, 0.001); B.pop(); archWin(B, 0, eave - 0.8, 1.5, 1.6, r); B.use(M.BOARDS); pbox(B, -1.1, 1.1, 0.4, 3.1, 0, 0.12, WOOD[1]); B.use(M.STONE); pbox(B, -1.5, -1.1, 0, 3.5, 0, 0.4, STONE); pbox(B, 1.1, 1.5, 0, 3.5, 0, 0.4, STONE); pbox(B, -1.6, 1.6, 3.1, 3.6, 0, 0.45, STONE); pbox(B, -2, 2, -0.5, 0.35, 0, 1.6, STONE); pbox(B, -2.4, 2.4, -0.6, 0.15, 1.6, 2.4, STONE); });
  const tz = -d / 2 + 3, t = 2.9, T = S * 0.60; B.push([0, 0, tz]); B.use(M.PLASTER); pbox(B, -t, t, 0, T, -t, t, wall);
  B.use(M.STONE); for (const y of [H - 1.5, T * 0.72, T - 0.35]) pbox(B, -t - 0.22, t + 0.22, y, y + 0.35, -t - 0.22, t + 0.22, STONE); for (const x of [-t, t]) for (const z of [-t, t]) for (let y = 0.7; y < T - 0.6; y += 0.95) pbox(B, x - 0.32, x + 0.32, y, y + 0.5, z - 0.32, z + 0.32, STONE.map((c) => c * 1.2));
  for (let s = 0; s < 4; s++) onWall(B, s, t * 2, t * 2, () => { B.push([0, T * 0.62, 0]); clockFace(B, 1.55); B.pop(); B.use(M.PAINT, 0.35); for (const x of [-0.95, 0.95]) { pbox(B, x - 0.6, x + 0.6, T * 0.78, T * 0.89, 0, 0.04, DARK); for (let y = T * 0.78 + 0.15; y < T * 0.89; y += 0.33) { B.use(M.BOARDS); pbox(B, x - 0.6, x + 0.6, y, y + 0.1, 0.02, 0.2, WOOD[1]); } } });
  // the needle: four gables, then eight sides up to the cock
  B.use(M.TILES); const y0 = T, y1 = T + (S - T) * 0.26, R8 = t * 0.86, E = t + 0.45; const P8 = (k, R, y) => [R * Math.cos((k + 0.5) * Math.PI / 4), y, R * Math.sin((k + 0.5) * Math.PI / 4)], C = [[E, E], [-E, E], [-E, -E], [E, -E]];
  for (let k = 0; k < 8; k++) { const p = P8(k, R8, y1), q = P8(k + 1, R8, y1), m = [(p[0] + q[0]), 0.5, (p[2] + q[2])]; B.tri(p, q, [0, S, 0], slate, m); } for (let s = 0; s < 4; s++) { const a = C[s], b = C[(s + 1) % 4], p = P8(s * 2 + 1, R8, y1), q = P8(s * 2 + 2, R8, y1), o = P8(s * 2, R8, y1); const m = [a[0] + b[0], 1, a[1] + b[1]]; B.quad([a[0], y0, a[1]], [b[0], y0, b[1]], q, p, slate, m); B.tri([a[0], y0, a[1]], p, o, slate, [a[0], 1, a[1]]); }
  B.use(M.METAL); ball(B, [0, S + 0.1, 0], 0.32, GOLD); limb(B, [0, S, 0], [0, S + 2.1, 0], 0.06, 0.05, GOLD, 5); pbox(B, -0.55, 0.55, S + 1.35, S + 1.47, -0.05, 0.05, GOLD); B.pop();
}
// the fountain in the square: an eight-sided trough, a painted column, a knight on top with the flag
export function fountain(B) {
  B.use(M.STONE); lathe(B, [[2.3, -0.6], [2.3, 0], [2.15, 0.1], [2.15, 0.75], [2.3, 0.82], [2.3, 0.95], [1.95, 0.95], [1.95, 0.5]], STONE.map((c) => c * 1.3), { n: 8 }); B.use(M.GLASS); lathe(B, [[2.0, 0.74], [0, 0.75]], [0.1, 0.1, 0.1], { n: 8 });
  B.use(M.STONE); lathe(B, [[0.55, 0], [0.55, 1.2], [0.4, 1.35], [0.3, 1.5], [0.27, 3.0], [0.45, 3.15], [0.5, 3.4], [0, 3.42]], STONE.map((c) => c * 1.35), { n: 10 }); B.use(M.METAL); lathe(B, [[0.34, 2.2], [0.40, 2.3], [0.34, 2.4]], GOLD, { n: 10 }); for (let k = 0; k < 4; k++) { const a = k * Math.PI / 2 + 0.4; limb(B, [0.4 * Math.cos(a), 1.25, 0.4 * Math.sin(a)], [1.1 * Math.cos(a), 1.35, 1.1 * Math.sin(a)], 0.05, 0.04, GOLD, 5); }
  B.use(M.FLOWERS); lathe(B, [[0.6, 1.38], [0.72, 1.55], [0.45, 1.75], [0.3, 1.7]], FLOWER[0], { n: 9 }); B.push([0, 3.4, 0], 0.6); person(B, { armour: true, coat: hex('#b7bcc4'), arm: 1 }); B.pop(); B.push([0.42, 4.1, 0.1]); flag(B, 0, 0, 2.4, 0.9); B.pop();
}
// a villager (or a knight on foot), 1.75 m tall, looking along +z
export function person(B, o = {}) {
  const coat = o.coat || hex('#7a2a2a'), leg = o.leg || hex('#2b2a30'), skin = hex(o.skin || '#d9a585'), s = o.tall || 1; B.push([0, 0, 0], 0, s); B.use(o.armour ? M.METAL : M.PAINT);
  if (o.skirt) lathe(B, [[0.36, 0.12], [0.30, 0.5], [0.17, 1.02]], o.skirt, { n: 9, sz: 0.85 }); else for (const x of [-0.11, 0.11]) { limb(B, [x, 0, x > 0 ? 0.05 : -0.04], [x, 0.9, 0], 0.075, 0.10, leg, 6); pbox(B, x - 0.06, x + 0.06, 0, 0.09, -0.08, 0.2, DARK); }
  lathe(B, [[0.17, 0.86], [0.18, 1.05], [0.23, 1.32], [0.17, 1.47], [0.06, 1.53]], coat, { n: 9, sz: 0.68 });
  const up = o.arm || 0, hand = (x, a) => { const e = [x * 1.45, 1.16 + 0.10 * a, 0.04 + 0.08 * a], h = [x * (1.5 - 0.3 * a), 0.92 + 0.45 * a, 0.12 + 0.2 * a]; limb(B, [x, 1.41, 0], e, 0.065, 0.055, coat, 5); limb(B, e, h, 0.055, 0.045, coat, 5); const m = B.m; B.m = M.PAINT; ball(B, h, 0.05, skin, { k: 3, n: 5 }); B.m = m; }; hand(0.21, up); hand(-0.21, o.arm2 || 0);
  if (o.apron) { B.use(M.PAINT); lathe(B, [[0.31, 0.3], [0.2, 1.0]], WHITE, { n: 5, sz: 0.9, cz: 0.05 }); }
  if (o.armour) { B.use(M.METAL); ball(B, [0, 1.64, 0], 0.15, coat, { k: 5, n: 8, sy: 1.15 }); pbox(B, -0.09, 0.09, 1.62, 1.65, 0.12, 0.165, DARK); } else { B.use(M.PAINT); ball(B, [0, 1.64, 0.01], 0.115, skin, { k: 5, n: 8, sy: 1.2 }); if (o.hat) { lathe(B, [[0.22, 1.70], [0.12, 1.73], [0.12, 1.86], [0, 1.89]], o.hat, { n: 9 }); } else ball(B, [0, 1.68, -0.02], 0.125, hex(o.hair || '#4a3020'), { k: 4, n: 8 }); }
  B.pop();
}
// a man with an alphorn: 3.4 m of spruce, resting on the grass
export function alphorn(B) { person(B, { coat: hex('#1d1d22'), leg: hex('#23232a'), hat: hex('#1d1d22'), arm: 0.7, arm2: 0.7 }); B.use(M.PAINT); limb(B, [0, 1.56, 0.17], [0, 0.35, 2.5], 0.025, 0.05, hex('#c99a58'), 7); limb(B, [0, 0.35, 2.5], [0, 0.12, 3.0], 0.05, 0.085, hex('#c99a58'), 7); limb(B, [0, 0.12, 3.0], [0, 0.32, 3.45], 0.085, 0.17, hex('#c99a58'), 8, false); }
// broadleaved tree of height 1: a trunk that forks, leaves on cards turned every way
export function leafTree(B, cards, size, seed = 5) {
  const r = rng(seed), bark = hex('#5b4a3a'); B.use(M.BOARDS, 0.8); limb(B, [0, -0.06, 0], [0.01, 0.30, 0], 0.030, 0.020, bark, 7, false); for (let k = 0; k < 5; k++) { const a = k * 1.26 + r(); limb(B, [0.01, 0.24 + 0.03 * k, 0], [0.18 * Math.cos(a), 0.5 + 0.12 * r(), 0.18 * Math.sin(a)], 0.014, 0.004, bark, 4, false); }
  for (let k = 0; k < cards; k++) {
    const u = 1 - 2 * (k + 0.5) / cards, a = k * 2.39996, q = Math.sqrt(1 - u * u), R = 0.72 + 0.28 * r(), lump = 1 + 0.16 * Math.sin(a * 3 + u * 5) , nx = q * Math.cos(a), nz = q * Math.sin(a), n = [nx, u * 0.8 + 0.25, nz], nl = Math.hypot(...n); for (let j = 0; j < 3; j++) n[j] /= nl;
    const c = [nx * 0.30 * R * lump, 0.62 + u * 0.35 * R * lump, nz * 0.30 * R * lump], s = size * (0.8 + 0.5 * r()), t0 = r() * 6.28, tilt = [nx + (r() - 0.5) * 1.3, u + (r() - 0.5) * 1.3, nz + (r() - 0.5) * 1.3], l = Math.hypot(...tilt), w = tilt.map((v) => v / l);
    const h = Math.abs(w[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]; let e = [h[1] * w[2] - h[2] * w[1], h[2] * w[0] - h[0] * w[2], h[0] * w[1] - h[1] * w[0]]; const el = Math.hypot(...e); e = e.map((v) => v / el); const f = [w[1] * e[2] - w[2] * e[1], w[2] * e[0] - w[0] * e[2], w[0] * e[1] - w[1] * e[0]];
    const P = (x, y) => { const X = (x * Math.cos(t0) - y * Math.sin(t0)) * s, Y = (x * Math.sin(t0) + y * Math.cos(t0)) * s; return [c[0] + e[0] * X + f[0] * Y, c[1] + e[1] * X + f[1] * Y, c[2] + e[2] * X + f[2] * Y]; };
    const inner = 0.45 + 0.5 * R * (0.55 + 0.45 * (u * 0.5 + 0.5)); B.use(M.LEAF, Math.floor(r() * 60) + Math.min(0.95, inner)); const g = 0.75 + 0.5 * r(); B.quad(P(-1, -1), P(1, -1), P(1, 1), P(-1, 1), [0.070 * g, 0.118 * g, 0.028 * g], w, [n, n, n, n], [[0, 0], [1, 0], [1, 1], [0, 1]]);
  }
}
// the hangar and the tower of the home base: glued timber, glass and zinc, as the Alps build today
export function hangar(B, w, d, h) {
  const r = rng(3), N = 14, X = (k) => -w / 2 + w * k / N, Y = (x) => h * 0.62 + (h * 1.35 - h * 0.62) * (1 - (2 * x / w) ** 2), zinc = hex('#8f918f'), wood = hex('#8f6c48'), z = d / 2 + 1.6;
  B.use(M.STONE); pbox(B, -w / 2 - 0.4, w / 2 + 0.4, -2.5, 0.25, -d / 2 - 0.4, d / 2 + 0.4, STONE);
  for (let k = 0; k < N; k++) { const a = X(k) * 1.05, b = X(k + 1) * 1.05, ya = Y(X(k)), yb = Y(X(k + 1)), n = [ya - yb, b - a, 0]; B.use(M.METAL); B.quad([a, ya + 0.3, z], [b, yb + 0.3, z], [b, yb + 0.3, -z], [a, ya + 0.3, -z], zinc.map((c) => c * (k % 2 ? 1 : 0.88)), n); B.use(M.BOARDS, 0.7); B.quad([a, ya, z], [b, yb, z], [b, yb, -z], [a, ya, -z], wood, [-n[0], -n[1], 0]); for (const s of [z, -z]) B.quad([a, ya, s], [b, yb, s], [b, yb + 0.34, s], [a, ya + 0.34, s], wood, [0, 0, s]);
    B.use(M.BOARDS); for (const s of [-d / 2]) B.quad([X(k), 0.2, s], [X(k + 1), 0.2, s], [X(k + 1), yb, s], [X(k), ya, s], wood, [0, 0, -1]); const zf = d / 2; B.push([0, 0, zf]); const c = [r(), r(), 0]; B.use(M.GLASS); B.quad([X(k), 0.2, 0], [X(k + 1), 0.2, 0], [X(k + 1), yb, 0], [X(k), ya, 0], c, [0, 0, 1], null, [[0, 0], [2, 0], [2, 0.9], [0, 0.9]]); B.use(M.BOARDS); pbox(B, X(k) - 0.08, X(k) + 0.08, 0.2, ya, -0.1, 0.22, wood); B.pop(); }
  B.use(M.BOARDS); for (const s of [-1, 1]) { pbox(B, Math.min(s * w / 2, s * (w / 2 - 0.3)), Math.max(s * w / 2, s * (w / 2 - 0.3)), 0.2, h * 0.64, -d / 2, d / 2, wood); for (let k = 0; k < 5; k++) { const zz = -d / 2 + d * k / 4; limb(B, [s * (w / 2 + 0.5), 0, zz], [s * (w / 2 + 0.2), h * 0.62, zz], 0.2, 0.16, wood, 6); } } for (const y of [3, 6]) pbox(B, -w / 2 * (y > 5 ? 0.86 : 1), w / 2 * (y > 5 ? 0.86 : 1), y - 0.07, y + 0.07, d / 2, d / 2 + 0.2, wood);
  B.push([0, h * 0.98, d / 2 + 0.25]); B.use(M.PAINT); pbox(B, -1.5, 1.5, -1.5, 1.5, 0, 0.12, RED); pbox(B, -0.95, 0.95, -0.3, 0.3, 0.1, 0.18, WHITE); pbox(B, -0.3, 0.3, -0.95, 0.95, 0.1, 0.18, WHITE); B.pop(); flag(B, w / 2 + 3, d / 2 + 2, 11, 2.6); flag(B, -w / 2 - 3, d / 2 + 2, 11, 2.6);
}
export function controlTower(B, w, d, h) {
  const wood = hex('#8f6c48'), r = rng(8); B.use(M.STONE); pbox(B, -2.7, 2.7, -2.5, 1, -2.7, 2.7, STONE); B.use(M.BOARDS); pbox(B, -1.9, 1.9, 1, h, -1.9, 1.9, wood); for (let k = 0; k < 4; k++) onWall(B, k, 3.8, 3.8, () => { for (let y = 2.5; y < h - 2; y += 3) windowAt(B, 0, y, 0.9, 1.5, r, { frame: DARK }); });
  B.use(M.BOARDS); lathe(B, [[2.2, h - 1.2], [3.5, h], [3.7, h + 0.7]], wood, { n: 8 }); B.use(M.GLASS); for (let k = 0; k < 8; k++) { const a = k / 8 * 6.2832, b = (k + 1) / 8 * 6.2832; B.quad([3.6 * Math.cos(a), h + 0.7, 3.6 * Math.sin(a)], [3.6 * Math.cos(b), h + 0.7, 3.6 * Math.sin(b)], [4.2 * Math.cos(b), h + 3.2, 4.2 * Math.sin(b)], [4.2 * Math.cos(a), h + 3.2, 4.2 * Math.sin(a)], [0.9, 0.5, 0], [Math.cos((a + b) / 2), -0.2, Math.sin((a + b) / 2)], null, [[0, 0.1], [2, 0.1], [2, 0.9], [0, 0.9]]); B.use(M.PAINT); limb(B, [3.62 * Math.cos(a), h + 0.7, 3.62 * Math.sin(a)], [4.24 * Math.cos(a), h + 3.2, 4.24 * Math.sin(a)], 0.07, 0.07, DARK, 4); B.use(M.GLASS); }
  B.use(M.METAL); lathe(B, [[4.9, h + 3.2], [5.0, h + 3.45], [2.5, h + 4.0], [0, h + 4.2]], hex('#8c949b'), { n: 8 }); limb(B, [0, h + 4, 0], [0, h + 7, 0], 0.08, 0.03, WHITE, 5); B.use(M.GLOW); ball(B, [0, h + 7, 0], 0.16, [3, 0.15, 0.1]);
}
