// Sculpted surfaces for the bike: a few rows of control points, a smooth skin through all of them.
//   body(rows)   a closed shape, mirrored about z = 0. Each row is half an outline, from the ridge on top
//                (z = 0) down one side to the keel (z = 0): [x, y, z] points.
//   panel(rows)  an open sheet with a thickness, for one side of the bike; mirror() gives the other side.
//   sweep(path)  a limb: an ellipse carried along a curve.
// A point given twice makes a crease, as a style line does on a real fairing.
import * as THREE from '../../lib/three.module.min.js';

const cr = (a, b, c, d, t) => { const t2 = t * t, t3 = t2 * t; return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (3 * b - a - 3 * c + d) * t3); };
const same = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-6;
// a smooth line through points, `n` steps between each two; loop: closed
function line(P, n, loop, creases = true) {
  const m = P.length, out = [], g = (i) => (loop ? P[(i + m) % m] : P[Math.max(0, Math.min(m - 1, i))]), S = loop ? m : m - 1;
  for (let i = 0; i < S; i++) {
    let a = g(i - 1), b = g(i), c = g(i + 1), d = g(i + 2);
    const crease = creases && same(b, c); if (creases) { if (same(a, b)) a = b; if (same(c, d)) d = c; }
    for (let k = 0; k < (crease ? 1 : n); k++) { const t = k / n; out.push([cr(a[0], b[0], c[0], d[0], t), cr(a[1], b[1], c[1], d[1], t), cr(a[2], b[2], c[2], d[2], t)]); }
  }
  if (!loop) out.push([...P[m - 1]]);
  return out;
}
const transpose = (G) => G[0].map((_, j) => G.map((r) => r[j]));
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// a grid of points to a mesh; wrap: the last column joins the first. metric: texture coordinates in metres
export function gridGeometry(G, { wrap = false, metric = 0, caps = false, flip = false } = {}) {
  const R = G.length, C = G[0].length, pos = [], uv = [], idx = [], W = wrap ? C + 1 : C;
  const vlen = [0]; for (let r = 1; r < R; r++) { let s = 0; for (let c = 0; c < C; c++) s += dist(G[r][c], G[r - 1][c]); vlen.push(vlen[r - 1] + s / C); }
  for (let r = 0; r < R; r++) { let ul = 0; for (let c = 0; c < W; c++) { const p = G[r][c % C]; if (c) ul += dist(p, G[r][c - 1]); pos.push(...p); uv.push(metric ? ul * metric : c / (W - 1), metric ? vlen[r] * metric : vlen[r] / (vlen[R - 1] || 1)); } }
  const q = (a, b, c, d) => (flip ? idx.push(a, c, b, b, c, d) : idx.push(a, b, c, b, d, c));
  for (let r = 0; r < R - 1; r++) for (let c = 0; c < W - 1; c++) { const a = r * W + c; q(a, a + 1, a + W, a + W + 1); }
  if (caps) for (const r of [0, R - 1]) {
    const o = pos.length / 3, m = [0, 0, 0]; for (const p of G[r]) for (let k = 0; k < 3; k++) m[k] += p[k] / C;
    pos.push(...m); uv.push(0.5, r ? 1 : 0); for (let c = 0; c < W; c++) { pos.push(...G[r][c % C]); uv.push(c / (W - 1), r ? 1 : 0); }
    for (let c = 0; c < W - 1; c++) (r === 0) !== flip ? idx.push(o, o + 1 + c + 1, o + 1 + c) : idx.push(o, o + 1 + c, o + 1 + c + 1);
  }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals();
  if (wrap) { const n = g.attributes.normal; for (let r = 0; r < R; r++) { const a = r * W, b = a + W - 1, v = [0, 1, 2].map((k) => n.getComponent(a, k) + n.getComponent(b, k)), l = Math.hypot(...v) || 1; n.setXYZ(a, v[0] / l, v[1] / l, v[2] / l); n.setXYZ(b, v[0] / l, v[1] / l, v[2] / l); } }
  return g;
}
// rows run from the front to the back
export function body(rows, { su = 5, sv = 4, metric = 0, caps = true } = {}) {
  const ring = rows.map((r) => { const m = []; for (let i = r.length - 2; i > 0; i--) m.push([r[i][0], r[i][1], -r[i][2]]); return [...r, ...m]; });
  const across = ring.map((r) => line(r, sv, true)), along = transpose(transpose(across).map((c) => line(c, su, false)));
  return gridGeometry(along, { wrap: true, metric, caps });
}
export function panel(rows, { su = 6, sv = 6, thick = 0.008, metric = 0, flip = false } = {}) {
  const G = transpose(transpose(rows.map((r) => line(r, sv, false))).map((c) => line(c, su, false))), R = G.length, C = G[0].length;
  const outer = gridGeometry(G, { metric, flip }), n = outer.attributes.normal, I = [];
  for (let r = 0; r < R; r++) { I.push([]); for (let c = 0; c < C; c++) { const k = r * C + c; I[r].push([G[r][c][0] - n.getX(k) * thick, G[r][c][1] - n.getY(k) * thick, G[r][c][2] - n.getZ(k) * thick]); } }
  const inner = gridGeometry(I, { metric, flip: !flip }), O = [], N = [];
  for (let c = 0; c < C; c++) { O.push(G[0][c]); N.push(I[0][c]); } for (let r = 0; r < R; r++) { O.push(G[r][C - 1]); N.push(I[r][C - 1]); }
  for (let c = C - 1; c >= 0; c--) { O.push(G[R - 1][c]); N.push(I[R - 1][c]); } for (let r = R - 1; r >= 0; r--) { O.push(G[r][0]); N.push(I[r][0]); }
  return merge([outer, inner, gridGeometry([N, O], { flip: !flip })]);
}
// path: points, each with two radii: r (in the plane of the curve and `side`), s (along `side`)
export function sweep(P, { n = 14, su = 5, side = [0, 0, 1], metric = 0, caps = true } = {}) {
  const c = line(P.map((p) => p.slice(0, 3)), su, false, false), rr = line(P.map((p) => [p[3], p[4] === undefined ? p[3] : p[4], 0]), su, false, false), G = [];
  const S0 = new THREE.Vector3(...side), T = new THREE.Vector3(), A = new THREE.Vector3(), B = new THREE.Vector3();
  c.forEach((p, i) => {
    const a = c[Math.max(0, i - 1)], b = c[Math.min(c.length - 1, i + 1)]; T.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize();
    B.copy(S0).addScaledVector(T, -S0.dot(T)).normalize(); A.crossVectors(B, T); const r = [];
    for (let k = 0; k < n; k++) { const t = -k / n * Math.PI * 2, x = Math.cos(t) * rr[i][0], z = Math.sin(t) * rr[i][1]; r.push([p[0] + A.x * x + B.x * z, p[1] + A.y * x + B.y * z, p[2] + A.z * x + B.z * z]); }
    G.push(r);
  });
  return gridGeometry(G, { wrap: true, metric, caps });
}
export function mirror(g) {
  const m = g.clone(), p = m.attributes.position, n = m.attributes.normal; for (let i = 0; i < p.count; i++) { p.setZ(i, -p.getZ(i)); n.setZ(i, -n.getZ(i)); }
  if (m.index) { const x = m.index.array; for (let i = 0; i < x.length; i += 3) { const t = x[i + 1]; x[i + 1] = x[i + 2]; x[i + 2] = t; } } return m;
}
export const mirrorRows = (rows) => rows.map((r) => r.map((p) => [p[0], p[1], -p[2]]));
// many geometries into one (position, normal, uv, and colour where any has it)
export function merge(list) {
  let nv = 0, ni = 0; const colored = list.some((g) => g.attributes.color); for (const g of list) { nv += g.attributes.position.count; ni += g.index ? g.index.count : g.attributes.position.count; }
  const p = new Float32Array(nv * 3), n = new Float32Array(nv * 3), u = new Float32Array(nv * 2), c = colored ? new Float32Array(nv * 3).fill(1) : null, x = new Uint32Array(ni); let v = 0, i = 0;
  for (const g of list) {
    const a = g.attributes, k = a.position.count; p.set(a.position.array.subarray(0, k * 3), v * 3); n.set(a.normal.array.subarray(0, k * 3), v * 3); if (a.uv) u.set(a.uv.array.subarray(0, k * 2), v * 2); if (c && a.color) c.set(a.color.array, v * 3);
    if (g.index) for (let q = 0; q < g.index.count; q++) x[i++] = g.index.array[q] + v; else for (let q = 0; q < k; q++) x[i++] = v + q; v += k;
  }
  const o = new THREE.BufferGeometry(); o.setAttribute('position', new THREE.BufferAttribute(p, 3)); o.setAttribute('normal', new THREE.BufferAttribute(n, 3)); o.setAttribute('uv', new THREE.BufferAttribute(u, 2)); if (c) o.setAttribute('color', new THREE.BufferAttribute(c, 3)); o.setIndex(new THREE.BufferAttribute(x, 1)); return o;
}
// everything that stands still inside a group becomes one mesh for each material
export function collapse(group, shadows = true) {
  const by = new Map(); group.updateMatrixWorld(true); const inv = group.matrixWorld.clone().invert();
  for (const m of [...group.children]) { if (!m.isMesh || m.userData.keep) continue; if (!by.has(m.material)) by.set(m.material, []); by.get(m.material).push(m); }
  for (const [mat, ms] of by) {
    const geo = merge(ms.map((m) => { const g = m.geometry.clone(); g.applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, m.matrixWorld)); return g; })), o = new THREE.Mesh(geo, mat);
    o.castShadow = shadows && ms.some((m) => m.castShadow); o.receiveShadow = shadows && ms.some((m) => m.receiveShadow); for (const m of ms) { group.remove(m); m.geometry.dispose(); } group.add(o);
  }
}
