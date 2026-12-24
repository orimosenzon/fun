// What lives in the fortress, and what was carved for it: the figures of assets/models/fantasy.bin
// (tools/sculpt), the dragon on the gate that turns its head after the rider, crystals that float,
// the door that leads elsewhere, the candles of the hall, the white tree and its leaves, will-o'-the-
// wisps, the hooded watch that walks at night, the signal fires on the summits.
import * as THREE from '../../lib/three.module.min.js';
import { C } from '../sim/castle.js';
import { SITE } from '../sim/castleSite.js';
import { BEACONS } from '../sim/fantasy.js';
import { U } from './env.js';
import { Builder, lathe, ball, limb, addCyl, addBox, canvasTex, rng } from './meshkit.js';
import { gem, ring, sign, GLOW } from './fantasy.js';
import { haloTex } from './castleTex.js';

const { sin, cos, PI, min, max, abs, floor, hypot, atan2 } = Math, TAU = PI * 2, clamp = (x, a = 0, b = 1) => min(b, max(a, x)), sm = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const T = { value: 0 }, NIGHT = { value: 0 };
const GN = /* glsl */`uniform sampler2D uNoise; float vn(vec2 p) { return texture2D(uNoise, p / 256.0).r; } float fb(vec2 p) { return vn(p) * 0.5 + vn(p * 2.1 + 17.0) * 0.3 + vn(p * 4.3 + 5.0) * 0.2; }`;

// the crown of the old linden: where its boughs are (castleProps.js draws them)
const LINDEN = [[0, 0.72, 0, 5.2], [3.4, 0.64, 1, 3.8], [-2.8, 0.66, 2.4, 3.9], [-1.2, 0.62, -3.4, 3.7], [2.6, 0.7, -2.6, 3.4], [0.4, 0.88, 0.6, 3.6], [-3.2, 0.75, -0.6, 3.0], [4.6, 0.56, -0.8, 2.2], [-4.4, 0.57, 1.6, 2.4], [1.0, 0.56, 4.4, 2.3], [-0.6, 0.55, -4.6, 2.2], [2.2, 0.93, -0.8, 2.4], [-1.6, 0.9, 1.2, 2.5]];

// ---- the figures ----
async function load() {
  const b = await (await fetch('assets/models/fantasy.bin')).arrayBuffer(), n = new Uint32Array(b, 0, 1)[0], H = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))), o = 4 + n;
  const get = (name, tint, weather) => {
    const e = H[name], P = new Uint16Array(b, o + e.p, e.n * 3), Q = new Int8Array(b, o + e.q, e.n * 4), Sd = new Uint8Array(b, o + e.q, e.n * 4), K = e.k ? new Uint8Array(b, o + e.k, e.n * 2) : null;
    const p = new Float32Array(e.n * 3), c = new Float32Array(e.n * 3), w = new Float32Array(e.n), v = [0, 0, 0], nn = [0, 0, 0];
    for (let i = 0; i < e.n; i++) {
      for (let k = 0; k < 3; k++) { v[k] = p[i * 3 + k] = e.lo[k] + P[i * 3 + k] / 65535 * (e.hi[k] - e.lo[k]); nn[k] = Q[i * 4 + k] / 127; }
      const s = 0.13 + 1.0 * Math.pow(Sd[i * 4 + 3] / 255, 1.35), q = tint ? tint(v, nn, K ? K[i * 2] / 255 : 0, K ? K[i * 2 + 1] / 255 : 0) : [1, 1, 1]; c[i * 3] = q[0] * s; c[i * 3 + 1] = q[1] * s; c[i * 3 + 2] = q[2] * s; w[i] = q.length > 3 ? q[3] : weather === undefined ? 1 : weather;
    }
    const g = new THREE.BufferGeometry(), nq = new Int8Array(e.n * 4); nq.set(Q); g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('normal', new THREE.BufferAttribute(nq, 4, true)); g.setAttribute('color', new THREE.BufferAttribute(c, 3)); g.setAttribute('aW', new THREE.BufferAttribute(w, 1));
    if (K) g.setAttribute('aK', new THREE.BufferAttribute(new Uint8Array(K), 2, true)); g.setIndex(new THREE.BufferAttribute(e.big ? new Uint32Array(b.slice(o + e.i, o + e.i + e.t * 12)) : new Uint16Array(b.slice(o + e.i, o + e.i + e.t * 6)), 1)); g.computeBoundingSphere(); return g;
  };
  return { H, get };
}
// overlapping scales, lighter at the lip; 2.6 m to the tile
const scaleTex = () => canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#2a2a2a'; g.fillRect(0, 0, w, h); const r = rng(3), n = 8, s = w / n;
  for (let row = -1; row <= n * 2; row++) for (let k = -1; k <= n; k++) { const v = ((row + 2 * n) % (2 * n)) * 7 + ((k + n) % n) * 13, x = k * s + (row & 1) * s / 2 + s / 2, y = row * s / 2, q = 0.78 + 0.22 * abs(sin(v * 12.9898)), G = g.createRadialGradient(x, y - s * 0.12, 1, x, y, s * 0.62), a = floor(150 * q), b = floor(235 * q); G.addColorStop(0, `rgb(${a},${a},${a})`); G.addColorStop(0.72, `rgb(${b},${b},${b})`); G.addColorStop(0.86, `rgb(${floor(b * 1.05)},${b},${b})`); G.addColorStop(1, 'rgb(38,38,38)'); g.fillStyle = G; g.beginPath(); g.ellipse(x, y, s * 0.55, s * 0.62, 0, 0, TAU); g.fill(); }
  for (let i = 0; i < 1500; i++) { g.fillStyle = `rgba(0,0,0,${r() * 0.12})`; g.fillRect(r() * w, r() * h, 2, 2); }
});
const leafTex = () => canvasTex(128, 128, (g, w) => { g.clearRect(0, 0, w, w); const r = rng(21); for (let i = 0; i < 17; i++) { const a = r() * TAU, d = 12 + r() * 40, x = 64 + d * cos(a), y = 64 + d * sin(a), t = a + (r() - 0.5) * 1.6, L = 17 + r() * 10, v = 170 + floor(85 * r()); g.save(); g.translate(x, y); g.rotate(t); g.fillStyle = `rgb(${v},${v},${v})`; g.beginPath(); g.moveTo(-L / 2, 0); g.quadraticCurveTo(0, -L * 0.36, L / 2, 0); g.quadraticCurveTo(0, L * 0.36, -L / 2, 0); g.fill(); g.strokeStyle = 'rgba(40,40,40,0.5)'; g.lineWidth = 1; g.beginPath(); g.moveTo(-L / 2, 0); g.lineTo(L / 2, 0); g.stroke(); g.restore(); } }, false);
const SWAY = 'float swA = uTime * 0.7 + position.y * 0.11; float swK = position.y * position.y * 0.0011; transformed.x += sin(swA) * swK; transformed.z += cos(swA * 0.83 + 1.0) * swK;';

// the dragon's neck: it turns first at the root and again behind the skull. The same sums are done
// here for the mouth, which has to breathe fire where it really is
const DA = [2.6, 5.3, -10.2], DH = [15.2, 11.7, -2.2], MOUTH = [21.6, 9.0, -1.7];
const BEND = /* glsl */`
  { float k = aK.x, t = aK.y, s1 = k * k * (3.0 - 2.0 * k), s2 = smoothstep(0.86, 1.0, k); vec3 q = transformed;
    float a = uLook.y * s2 * 0.6, c = cos(a), s = sin(a); q -= vec3(${DH}); q = vec3(c * q.x - s * q.y, s * q.x + c * q.y, q.z); a = uLook.x * s2 * 0.6; c = cos(a); s = sin(a); q = vec3(c * q.x + s * q.z, q.y, -s * q.x + c * q.z) + vec3(${DH});
    a = uLook.y * s1 * 0.4; c = cos(a); s = sin(a); q -= vec3(${DA}); q = vec3(c * q.x - s * q.y, s * q.x + c * q.y, q.z); a = uLook.x * s1 * 0.4; c = cos(a); s = sin(a); q = vec3(c * q.x + s * q.z, q.y, -s * q.x + c * q.z) + vec3(${DA});
    float ch = (1.0 - smoothstep(0.0, 0.5, k)) * (1.0 - smoothstep(0.0, 0.25, t)) * smoothstep(0.0, 3.0, transformed.y); q += normal * ch * 0.16 * (0.5 + 0.5 * sin(uTime * 0.9)); q.y += s1 * 0.25 * sin(uTime * 0.9 - 0.6);
    q.x += t * t * 1.3 * sin(uTime * 0.55 - t * 5.0); q.z += t * t * 1.1 * sin(uTime * 0.43 - t * 4.0); transformed = q; }`;
function bend(p, look) {
  const r = (q, A, y, z) => { let [x0, y0, z0] = [q[0] - A[0], q[1] - A[1], q[2] - A[2]], c = cos(z), s = sin(z); [x0, y0] = [c * x0 - s * y0, s * x0 + c * y0]; c = cos(y); s = sin(y); [x0, z0] = [c * x0 + s * z0, -s * x0 + c * z0]; return [x0 + A[0], y0 + A[1], z0 + A[2]]; };
  return r(r(p, DH, look.x * 0.6, look.y * 0.6), DA, look.x * 0.4, look.y * 0.4);
}

// ---- light that is matter ----
const CRYSTAL_F = /* glsl */`precision highp float; ${GN} uniform vec3 uC; uniform float uTime, uNight; uniform vec3 uSunDir, uSunCol; varying vec3 vW, vL; varying vec3 vI;
void main() { vec3 n = normalize(cross(dFdx(vW), dFdy(vW))), V = normalize(cameraPosition - vW); float f = 1.0 - abs(dot(n, V)); vec3 r = refract(-V, n, 0.62); vec2 q = vL.xz * 3.0 + r.xz * 4.0 + vL.y * vec2(1.3, 0.7); float in1 = fb(q * 2.0 + uTime * 0.35), in2 = fb(q * 5.0 - uTime * 0.2);
  float vein = pow(1.0 - abs(in1 * 2.0 - 1.0), 6.0) + 0.5 * pow(1.0 - abs(in2 * 2.0 - 1.0), 8.0); float g = 0.45 + 0.30 * uNight; vec3 c = uC * (g * (0.25 + 0.9 * in1) + 1.6 * vein * (0.5 + 0.5 * uNight) + 1.3 * f * f); vec3 h = normalize(uSunDir + V); c += uSunCol * pow(max(dot(n, h), 0.0), 60.0) * 1.5 + vec3(0.9, 1.0, 1.1) * pow(f, 4.0) * 0.6; gl_FragColor = vec4(c, 1.0); }`;
const WV = 'varying vec3 vW, vL; varying vec3 vI; void main() { vL = position; vec4 p = vec4(position, 1.0);\n#ifdef USE_INSTANCING\n p = instanceMatrix * p; vL += instanceMatrix[3].xyz * 0.37;\n#endif\n vec4 w = modelMatrix * p; vW = w.xyz; vI = vec3(uv, 0.0); gl_Position = projectionMatrix * viewMatrix * w; }';
const basic = (frag, uniforms, o = {}) => new THREE.ShaderMaterial({ vertexShader: WV, fragmentShader: frag, uniforms: { uNoise: U.uNoise, uTime: T, uNight: NIGHT, uSunDir: U.uSunDir, uSunCol: U.uSunCol, ...uniforms }, ...o });
const ADD = { blending: THREE.AdditiveBlending, depthWrite: false, transparent: true };

export function buildLive(group, castleMat, lumMat, runeMat, plainMetal) {
  const ox = SITE.x, oy = C.y0, oz = SITE.z, D = C.deco, all = (t) => D.filter((d) => d.t === t), steps = [], look = new THREE.Vector2(0.2, 0.05), W = (d) => [ox + d.x, oy + d.y, oz + d.z];
  const mesh = (g, m, shadow = true) => { const q = new THREE.Mesh(g, m); q.castShadow = shadow; q.receiveShadow = shadow; group.add(q); return q; };
  const geo = (fn, uv) => { const B = new Builder(uv); fn(B); return B.geometry(); };

  // ----- the carved figures arrive when they arrive; nobody waits for them -----
  load().then(({ H, get }) => {
    const none = { map: U.uNoise.value, scale: 1, mode: 'carved', bump: 0.10 }, stone = castleMat({ vertexColors: true, roughness: 0.93, metalness: 0 }, none), figs = all('fig');
    const place = (d, g, m) => { const q = mesh(g, m); q.position.set(...W(d)); q.rotation.y = d.yaw; q.scale.setScalar(d.s); q.updateMatrixWorld(); return q; };
    for (const k of ['king', 'queen', 'troll']) { const d = figs.find((q) => q.k === k); if (d) place(d, get(k, k === 'troll' ? () => [0.86, 0.9, 0.86] : () => [1.12, 1.1, 1.05]), stone); }
    { const d = figs.find((q) => q.k === 'wolf'); place(d, get('wolf', (v) => (hypot(v[0] - 0.80, v[1] - 0.19, abs(v[2]) - 0.36) < 0.13 ? [1.2, 0.3, 0.04] : [0.17, 0.165, 0.17])), plainMetal); }
    { const d = figs.find((q) => q.k === 'boulder'); place(d, get('boulder', (v, n) => (n[1] > 0.55 ? [0.62, 0.70, 0.50] : [0.80, 0.81, 0.84])), stone); }
    const G = figs.filter((q) => q.k === 'gargoyle'), gi = new THREE.InstancedMesh(get('gargoyle', () => [0.95, 0.96, 1]), stone, G.length), m4 = new THREE.Matrix4(), qt = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
    G.forEach((d, i) => gi.setMatrixAt(i, m4.compose(new THREE.Vector3(...W(d)), qt.setFromAxisAngle(up, d.yaw), new THREE.Vector3(d.s, d.s, d.s)))); gi.castShadow = gi.receiveShadow = true; gi.computeBoundingSphere(); group.add(gi);
    // the two trees. A leaf card gets the normal of the crown it hangs on, so the crown is lit as one round thing
    const leaves = canvasLeaves(), lm = (o) => castleMat({ map: leaves, alphaTest: 0.42, vertexColors: true, roughness: 0.8, metalness: 0, side: THREE.DoubleSide, ...o }, null, 0.35, 1, { key: 'leaf', decl: 'uniform float uTime;', u: { uTime: T }, code: SWAY + ' transformed += normal * 0.10 * sin(uTime * 2.1 + position.x * 3.0 + position.z * 4.0);' });
    const crown = (tips, per, size, tint, c0) => geo((B) => { const R = rng(tips.length * 31 + per); for (const t of tips) for (let i = 0; i < per; i++) { const r = size * 1.25 * Math.cbrt(R()), a = R() * TAU, u = R() * 2 - 1, s = Math.sqrt(1 - u * u), p = [t[0] + r * s * cos(a), t[1] + r * u * 0.7, t[2] + r * s * sin(a)], n = [p[0] - c0[0], (p[1] - c0[1]) * 1.2 + 0.5, p[2] - c0[2]], l = hypot(...n), nn = n.map((q) => q / l), y = R() * TAU, w = size * (0.55 + 0.5 * R()), e = [cos(y) * w, (R() - 0.5) * w * 0.9, sin(y) * w], f = [-sin(y) * w * 0.35, w * 0.9, cos(y) * w * 0.35], q = (x, z) => [p[0] + e[0] * x + f[0] * z, p[1] + e[1] * x + f[1] * z, p[2] + e[2] * x + f[2] * z]; const deep = sm(0.2, 1, l / (abs(c0[3]) || 5)); B.quad(q(-1, -1), q(1, -1), q(1, 1), q(-1, 1), tint(R(), 0.45 + 0.55 * deep), null, [nn, nn, nn, nn], [[0, 0], [1, 0], [1, 1], [0, 1]]); } }, true);
    const swayV = { key: 'sway', decl: 'uniform float uTime;', u: { uTime: T }, code: SWAY };
    { const d = figs.find((q) => q.k === 'ent'), eye = (v) => hypot(v[0] - 0.96, v[1] - 10.24, abs(v[2]) - 0.38) < 0.17; place(d, get('ent', (v, n, a, b) => (eye(v) ? [0.9, 0.62, 0.12, 2] : [1, 1, 1, 1])), castleMat({ vertexColors: true, roughness: 0.95, metalness: 0 }, { map: U.uNoise.value, scale: 1, mode: 'bark', bump: 0.12 }, 0.08, 1, swayV));
      const g = crown([...H.etips, ...H.etips.map((q) => [q[0] * 0.8, q[1] - 0.7, q[2] * 0.8])], 13, 0.80, (r, k) => [(0.09 + 0.10 * r) * k, (0.16 + 0.08 * r) * k, 0.03 * k], [0, 13.2, 0, 4]); place(d, g, lm()); }
    { const d = figs.find((q) => q.k === 'white'); place(d, get('white'), castleMat({ vertexColors: true, roughness: 0.7, metalness: 0 }, { map: U.uNoise.value, scale: 1, mode: 'pale', bump: 0.05 }, 0.2, 1, swayV)); const g = crown(H.tips, 15, 0.86, (r, k) => (r < 0.10 ? [0.9 * k, 0.78 * k, 0.80 * k] : [(0.66 + 0.24 * r) * k, (0.68 + 0.22 * r) * k, (0.62 + 0.22 * r) * k]), [0, 8, 0, 6.5]), m = lm({ emissive: 0x9fc4e8, emissiveIntensity: 0 }); place(d, g, m); steps.push(() => { m.emissiveIntensity = 0.10 * NIGHT.value; }); }
    { const d = all('tree')[0], tips = [], R = rng(17); for (const [x, f, z, q] of LINDEN) for (let i = 0; i < 12 * q; i++) { const a = R() * TAU, u = R() * 2 - 0.7, k = Math.sqrt(max(0, 1 - u * u * 0.6)); tips.push([x + q * 0.86 * k * cos(a), d.h * f + q * 0.62 * u, z + q * 0.86 * k * sin(a)]); } place({ ...d, yaw: 0.6, s: 1 }, crown(tips, 7, 0.78, (r, k) => [(0.07 + 0.09 * r) * k, (0.135 + 0.10 * r) * k, 0.022 * k], [0, d.h * 0.68, 0, 5]), lm()); }
    // the dragon
    { const d = all('dragon')[0], V = { key: 'dragon', decl: 'attribute vec2 aK; uniform float uTime; uniform vec2 uLook;', u: { uTime: T, uLook: { value: look } }, code: BEND }, HIDE = [0.21, 0.052, 0.030], BELLY = [0.42, 0.25, 0.115], HORN = [0.085, 0.065, 0.055];
      const eyes = [[17.86, 11.05, -0.70], [17.86, 11.05, -2.30]], sk = { map: scaleTex(), scale: 1 / 2.6, mode: 'scales', bump: 0.16, local: true };
      const col = (v, n, k, t) => { if (v[0] > 14) { for (const e of eyes) if (hypot(v[0] - e[0], v[1] - e[1], v[2] - e[2]) < 0.62) return [1.5, 0.72, 0.06, 2]; } const b = sm(0.15, 0.75, -n[1]) * (v[1] > -3 ? 1 : 0.35), h = k > 0.9 && v[0] < 15.4 && v[1] > 11.4 ? sm(0.5, 2.2, hypot(v[1] - 11.4, v[0] - 15.4)) : 0, f = v[1] < -3.4 && abs(v[0]) > 3 && t < 0.3 ? 0.7 : 0, m = max(h, f), c = [0, 1, 2].map((i) => { const q = HIDE[i] * (0.85 + 0.3 * sin(v[2] * 0.9 + v[0] * 0.5)) * (1 - 0.45 * sm(0.2, 0.9, n[1])) * (1 - b) + BELLY[i] * b; return q * (1 - m) + HORN[i] * m; }); return [c[0], c[1], c[2], 0]; };
      const body = place({ ...d, yaw: PI, s: 1 }, get('dragon', col), castleMat({ vertexColors: true, roughness: 0.5, metalness: 0.18, envMapIntensity: 1.1 }, sk, 0.12, 1, V)); body.customDepthMaterial = depthOf(V);
      const wm = castleMat({ vertexColors: true, roughness: 0.6, metalness: 0.05, side: THREE.DoubleSide }, { ...sk, bump: 0.08 }, 0.2), wg = get('wing', (v, n, k) => (k > 0.5 ? [0.25, 0.062, 0.036, 1] : [0.15, 0.042, 0.028, 0])), wings = [1, -1].map((s) => { const p = new THREE.Group(); p.position.set(ox + d.x - 1.7 * s, oy + d.y + 5.0, oz + d.z + 3.4); p.rotation.y = PI; const m = new THREE.Mesh(wg, wm); m.scale.set(s, 1, 1); m.castShadow = true; p.add(m); group.add(p); return [p, s]; });      // (a sheet that takes shadows shades itself in a net of dots)
      steps.push((t, dt) => { for (const [p, s] of wings) { p.rotation.z = s * (0.05 * sin(t * 0.9) - 0.10 + 0.22 * flare); p.rotation.x = 0.03 * sin(t * 0.7 + s); } }); }
    { const d = all('spider')[0], q = place({ ...d, yaw: 2.0 }, get('spider', (v) => (v[0] > 0.76 && v[1] > -0.02 && hypot(v[0] - 0.95, v[1] - 0.2) < 0.33 && abs(v[2]) < 0.36 ? [0.75, 0.04, 0.03, 1] : [0.075, 0.062, 0.055, 1])), castleMat({ vertexColors: true, roughness: 0.42, metalness: 0.1 }, null, 0.15)); steps.push((t) => { const k = sm(0.55, 0.95, sin(t * 0.23)); q.position.y = oy + d.y + 0.14 * sin(t * 1.3) - 0.5 * k; q.rotation.y = 2.0 + 0.5 * sin(t * 0.17) + 0.05 * sin(t * 9) * k; }); }
    group.userData.carved = true;
  }).catch((e) => console.warn('no carved figures:', e));
  let flare = 0;
  function depthOf(v) { const m = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking }); m.customProgramCacheKey = () => 'depth|' + v.key; m.onBeforeCompile = (sh) => { Object.assign(sh.uniforms, v.u); sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + v.decl).replace('#include <begin_vertex>', '#include <begin_vertex>\n' + v.code.replace('normal * ch', 'vec3(0.0) * ch')); }; return m; }
  function canvasLeaves() { return leafTex(); }

  // ----- crystals: a great one, shards that circle it, rings of stone with signs on them, a shaft of light -----
  for (const d of all('crystal')) {
    const [x, y, z] = W(d), c = new THREE.Vector3(...GLOW[d.c]), mat = basic(CRYSTAL_F, { uC: { value: c } }), G = new THREE.Group(); G.position.set(x, y, z); group.add(G);
    const big = new THREE.Mesh(geo((B) => { gem(B, [0, 0, 0], d.r * 0.62, d.r * 1.75, [1, 1, 1], { n: 6 }); for (let i = 0; i < 4; i++) { const a = i * 1.571 + 0.5; gem(B, [cos(a) * d.r * 0.5, -d.r * 0.35 + 0.15 * d.r * (i % 2), sin(a) * d.r * 0.5], d.r * 0.27, d.r * 0.95, [1, 1, 1], { n: 5, tx: cos(a) * 0.35, tz: sin(a) * 0.35, yaw: i }); } }, true), mat); G.add(big);
    const sh = new THREE.InstancedMesh(geo((B) => gem(B, [0, 0, 0], d.r * 0.13, d.r * 0.42, [1, 1, 1], { n: 5 }), true), mat, d.shards), M = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler(); sh.frustumCulled = false; G.add(sh);
    const rings = []; if (d.rings) { const sm2 = castleMat({ vertexColors: true, roughness: 0.9, metalness: 0 }, { map: U.uNoise.value, scale: 1, mode: 'carved', bump: 0.08, local: true }); for (let i = 0; i < d.rings; i++) { const R0 = d.r * (1.55 + 0.42 * i), n = 14 + 4 * i, g = new THREE.Group(); g.add(new THREE.Mesh(geo((B) => { for (let k = 0; k < n; k++) { const a = k / n * TAU; B.wv = 0; B.push([cos(a) * R0, 0, sin(a) * R0], -a, 1); addBox(B, { x0: -0.22, x1: 0.22, y0: -0.75, y1: 0.75, z0: -R0 * PI / n * 0.78, z1: R0 * PI / n * 0.78 }, [0.85, 0.86, 0.9]); B.pop(); } }), sm2), new THREE.Mesh(geo((B) => { for (let k = 0; k < n; k++) { const a = k / n * TAU; for (const s of [1, -1]) { B.push([cos(a) * (R0 + 0.24 * s), 0, sin(a) * (R0 + 0.24 * s)], -a + s * PI / 2, 1); sign(B, k * 5 + i, 0, -0.45, 0.9, [0.6, 1.1, 1.5], 0, 0.14); B.pop(); } } }), runeMat)); G.add(g); rings.push(g); } }
    let beam; if (d.beam) { beam = shaft(d.r * 1.5, d.beam, c); beam.position.set(x, y, z); }
    steps.push((t) => { big.rotation.y = t * 0.35; big.position.y = 0.09 * d.r * sin(t * 0.8); for (let i = 0; i < d.shards; i++) { const a = t * (0.35 + 0.05 * (i % 3)) + i / d.shards * TAU, r = d.r * (1.15 + 0.22 * (i % 3)); M.compose(new THREE.Vector3(r * cos(a), d.r * (0.7 * sin(i * 2.1) + 0.12 * sin(t + i)), r * sin(a)), q.setFromEuler(e.set(0.4 * sin(i), t * 0.6 + i, 0.4 * cos(i * 3))), new THREE.Vector3(1, 1, 1).multiplyScalar(0.7 + 0.5 * ((i * 5) % 4) / 3)); sh.setMatrixAt(i, M); } sh.instanceMatrix.needsUpdate = true; rings.forEach((g, i) => g.rotation.set(0.35 * sin(t * 0.13 + i * 2), t * (0.22 - 0.09 * i) * (i % 2 ? -1 : 1), 0.35 * cos(t * 0.11 + i))); });
  }
  function shaft(r, h, c) { const g = new THREE.CylinderGeometry(r * 0.75, r, h, 24, 1, true); g.translate(0, h / 2, 0); const m = new THREE.Mesh(g, basic(/* glsl */`precision highp float; ${GN} uniform vec3 uC; uniform float uTime, uNight; varying vec3 vW, vL, vI; void main() { vec3 V = normalize(cameraPosition - vW), n = normalize(vec3(vL.x, 0.0, vL.z)); float e = pow(min(1.0, abs(dot(n, normalize(vec3(V.x, 0.0, V.z))))), 3.0), a = vI.x * 40.0; float st = 0.55 + 0.45 * vn(vec2(a, uTime * 1.3 - vL.y * 0.15)); gl_FragColor = vec4(uC * e * st * pow(clamp(1.0 - vI.y, 0.0, 1.0), 2.4) * (0.05 + 0.20 * uNight), 1.0); }`, { uC: { value: c } }, { ...ADD, side: THREE.DoubleSide })); m.renderOrder = 4; group.add(m); return m; }
  { const s = all('f_swordstone')[0]; if (s) { const b = shaft(1.5, 26, new THREE.Vector3(0.42, 0.40, 0.31)); b.position.set(ox + s.x, oy + 0.4, oz + s.z); } }

  // ----- the door to elsewhere -----
  for (const d of all('portal')) {
    const s = new THREE.Shape(); s.moveTo(-d.r, 0.2); s.lineTo(d.r, 0.2); s.lineTo(d.r, d.ys); s.absarc(0, d.ys, d.r, 0, PI, false); s.lineTo(-d.r, 0.2); const p = new THREE.Mesh(new THREE.ShapeGeometry(s, 24), basic(/* glsl */`precision highp float; ${GN} uniform float uTime, uNight; varying vec3 vW, vL, vI;
      void main() { vec2 q = vL.xy - vec2(0.0, ${d.ys.toFixed(1)}); q.y *= 0.8; float r = length(q), a = atan(q.y, q.x), w = a + 3.2 / (r + 0.55) - uTime * 0.45; vec2 u = vec2(cos(w), sin(w)) * r; float n = fb(u * 1.6 + 9.0), m = fb(u * 4.5 - uTime * 0.6), arm = pow(0.5 + 0.5 * sin(w * 3.0 + n * 6.0), 2.0);
        vec3 c = mix(vec3(0.02, 0.05, 0.16), vec3(0.16, 0.45, 1.05), n * 0.7 + arm * 0.6); c += vec3(0.75, 0.45, 1.3) * pow(m, 4.0) * 2.2 + vec3(0.9, 1.1, 1.3) * exp(-r * 1.5) * 1.1; float st = step(0.985, vn(floor(u * 14.0) * 1.7)) * step(r, 3.7); c += st * vec3(1.3); float ed = min(${d.r.toFixed(1)} - abs(vL.x), vL.y); ed = vL.y > ${d.ys.toFixed(1)} ? ${d.r.toFixed(1)} - length(vL.xy - vec2(0.0, ${d.ys.toFixed(1)})) : ed; c += vec3(0.4, 0.8, 1.4) * exp(-max(ed, 0.0) * 3.5) * (0.8 + 0.3 * sin(uTime * 3.0 + a * 5.0)); gl_FragColor = vec4(c * (0.75 + 0.35 * uNight), 0.94); }`, {}, { side: THREE.DoubleSide, transparent: true }));
    p.position.set(ox + d.x, oy, oz + d.z); group.add(p);
  }
  // ----- the seeing stone: dark glass with weather in it -----
  for (const d of all('orb')) { const p = new THREE.Mesh(new THREE.SphereGeometry(d.r, 40, 28), basic(/* glsl */`precision highp float; ${GN} uniform float uTime, uNight; uniform vec3 uSunDir, uSunCol; varying vec3 vW, vL, vI; void main() { vec3 n = normalize(vL), V = normalize(cameraPosition - vW), r = refract(-V, n, 0.7); vec3 p = vL + r * 0.8; float a = atan(p.z, p.x) + uTime * 0.25 + p.y * 1.4, s = fb(vec2(a * 2.0, p.y * 3.0 + uTime * 0.2) * 1.5), q = fb(p.xy * 6.0 + s * 3.0 - uTime * 0.3); float f = 1.0 - max(dot(n, V), 0.0), eye = exp(-dot(p.xz, p.xz) * 3.0); vec3 c = vec3(0.012, 0.010, 0.03) + mix(vec3(0.35, 0.10, 0.75), vec3(1.5, 0.55, 0.15), q) * pow(s, 2.6) * 3.0 + vec3(1.6, 0.6, 0.15) * eye * pow(q, 2.0); c += vec3(0.5, 0.6, 1.0) * pow(f, 3.5) * 0.9 + uSunCol * pow(max(dot(n, normalize(uSunDir + V)), 0.0), 220.0) * 2.0; gl_FragColor = vec4(c, 1.0); }`, {})); p.position.set(...W(d)); group.add(p); }

  // ----- the brass heaven: rings within rings, a small sun, and planets -----
  { const a = all('f_armillary')[0], G = new THREE.Group(), R = [5.0, 4.5, 4.0, 3.45, 2.9], g = []; G.position.set(ox + a.x, oy + 9.6, oz + a.z); group.add(G); const BR = [0.92, 0.66, 0.26], BZ = [0.45, 0.31, 0.15];
    R.forEach((r, i) => { const h = new THREE.Group(); h.add(new THREE.Mesh(geo((B) => { ring(B, r, 0.17, i % 2 ? BZ : BR, { n: 56, m: 4, flat: i === 1 ? 2.4 : 1 }); for (let k = 0; k < 36; k++) { const t = k / 36 * TAU; B.push([cos(t) * r, 0, sin(t) * r], -t, 1); addBox(B, { x0: -0.05, x1: 0.22, y0: -0.03, y1: k % 3 ? 0.2 : 0.3, z0: -0.025, z1: 0.025 }, BR); B.pop(); } if (i === 0) limb(B, [-r, 0, 0], [r, 0, 0], 0.07, 0.07, BR, 6); if (i > 1) { ball(B, [r, 0, 0], 0.34 + 0.12 * (i % 2), [[0.55, 0.25, 0.12], [0.25, 0.42, 0.55], [0.7, 0.62, 0.45]][i - 2], { n: 12, k: 8 }); if (i === 4) { B.push([r, 0, 0], 0, 1, 0.4); ring(B, 0.72, 0.05, BR, { n: 20, m: 4 }); B.pop(); } } }), plainMetal)); h.traverse((m) => { m.castShadow = true; }); G.add(h); g.push(h); });
    const sun = new THREE.Mesh(new THREE.SphereGeometry(0.85, 24, 16), new THREE.MeshBasicMaterial({ color: new THREE.Color(2.6, 1.7, 0.6), toneMapped: false })); G.add(sun);
    steps.push((t) => { g[0].rotation.set(PI / 2, 0, t * 0.05); g[1].rotation.set(0.41, t * 0.07, 0); g[2].rotation.set(0.9 + 0.1 * sin(t * 0.1), t * 0.21, 0.3); g[3].rotation.set(-0.6, -t * 0.33, 0.7); g[4].rotation.set(0.2, t * 0.52, -0.5); }); }

  // ----- the web between the arches -----
  for (const d of all('web')) { const v = [], cx = 67.4, cz = 27.6, n = 18, R = rng(12), sp = []; for (let i = 0; i < n; i++) { const a = (i + 0.35 * R()) / n * TAU, dx = cos(a), dz = sin(a); sp.push([dx, dz, min(dx > 0 ? (d.x1 - cx) / dx : (d.x0 - cx) / dx, dz > 0 ? (d.z1 - cz) / dz : (d.z0 - cz) / dz)]); } const P = (i, r) => { const s = sp[(i + n) % n], q = min(r, s[2]), sag = 1 - q / s[2]; return [cx + s[0] * q, d.y + 0.6 - 1.5 * sag, cz + s[1] * q]; }; for (let i = 0; i < n; i++) { for (let k = 0; k < 8; k++) v.push(...P(i, sp[i][2] * k / 8), ...P(i, sp[i][2] * (k + 1) / 8)); for (let r = 0.5; r < 11; r += 0.42) { const a = P(i, r + i * 0.023), b = P(i + 1, r + (i + 1) * 0.023); if (r > max(sp[i][2], sp[(i + 1) % n][2])) break; const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 0.05 * r * 0.4, (a[2] + b[2]) / 2]; v.push(...a, ...m, ...m, ...b); } } const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xd8dce0, transparent: true, opacity: 0.42, depthWrite: false })); l.position.set(ox, oy, oz); group.add(l); }

  // ----- the candles that hang in the air of the hall -----
  for (const d of all('candles')) {
    const g = geo((B) => { limb(B, [0, -0.38, 0], [0, 0.1, 0], 0.05, 0.052, [0.72, 0.6, 0.4], 6); limb(B, [0, 0.02, 0], [0, 0.12, 0], 0.056, 0.05, [1.5, 1.0, 0.5], 6); addCyl(B, { x: 0, z: 0, r: 0.045, r1: 0, y0: 0.13, y1: 0.36, n: 6 }, [3.4, 1.9, 0.6]); }), m = new THREE.MeshBasicMaterial({ vertexColors: true, toneMapped: false }), I = new THREE.InstancedMesh(g, m, d.n), M = new THREE.Matrix4(), R = rng(99), pos = [];
    m.customProgramCacheKey = () => 'candles'; m.onBeforeCompile = (s) => { s.uniforms.uTime = T; s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nuniform float uTime;').replace('#include <begin_vertex>', '#include <begin_vertex>\n { vec3 o = instanceMatrix[3].xyz; float a = o.x * 7.3 + o.z * 3.1; transformed.y += 0.16 * sin(uTime * 0.7 + a); if (position.y > 0.2) { transformed.x += 0.02 * sin(uTime * 9.0 + a); transformed.y += 0.03 * sin(uTime * 13.0 + a); } }'); };
    for (let i = 0; i < d.n; i++) { let x, y, z; do { x = d.x0 + (d.x1 - d.x0) * R(); y = d.y0 + (d.y1 - d.y0) * R(); z = d.z0 + (d.z1 - d.z0) * R(); } while (hypot(max(0, y - 13), z - 56) > 7.2 || [30.5, 52.5, 74.5, 96.5].some((c) => hypot(x - c, z - 56) < 3)); pos.push(ox + x, oy + y + 0.24, oz + z); I.setMatrixAt(i, M.makeTranslation(ox + x, oy + y, oz + z)); } I.computeBoundingSphere(); group.add(I);
    group.add(sparks(new Float32Array(pos), () => 0.75, [1.0, 0.55, 0.2], 'float a = position.x * 7.3 + position.z * 3.1; p.y += 0.16 * sin(uTime * 0.7 + a); b = 0.5 + 0.12 * sin(uTime * 11.0 + a);'));
  }
  // points of light: at rest they are where `pos` says; `code` moves p and sets their brightness b
  function sparks(pos, size, col, code, seed) {
    const n = pos.length / 3, g = new THREE.BufferGeometry(), s = new Float32Array(n), r = new Float32Array(n), R = rng(seed || 7); for (let i = 0; i < n; i++) { s[i] = size(i); r[i] = R(); } g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('aS', new THREE.BufferAttribute(s, 1)); g.setAttribute('aR', new THREE.BufferAttribute(r, 1));
    const p = new THREE.Points(g, new THREE.ShaderMaterial({ uniforms: { uTime: T, uNight: NIGHT, uScale: SCALE, tMap: { value: halo }, uC: { value: new THREE.Vector3(...col) } }, vertexShader: `attribute float aS, aR; uniform float uTime, uNight, uScale; varying float vB; void main() { vec3 p = position; float b = 1.0; ${code} vB = b; vec4 mv = viewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv; gl_PointSize = b <= 0.0 ? 0.0 : clamp(aS * uScale / max(-mv.z, 0.5), 1.0, 240.0); }`, fragmentShader: 'uniform sampler2D tMap; uniform vec3 uC; varying float vB; void main() { vec4 t = texture2D(tMap, gl_PointCoord); float a = t.a * t.a; gl_FragColor = vec4((uC * a + vec3(pow(a, 6.0))) * vB, 1.0); }', ...ADD })); p.frustumCulled = false; p.renderOrder = 5; return p;
  }
  // will-o'-the-wisps, and the silver leaves that never stop falling
  const cloud = (n, x, y, z, r, h, seed) => { const R = rng(seed), a = new Float32Array(n * 3); for (let i = 0; i < n; i++) { const q = r * Math.sqrt(R()), t = R() * TAU; a.set([ox + x + q * cos(t), oy + y + h * R(), oz + z + q * sin(t)], i * 3); } return a; }, WISP = 'float t = uTime * (0.25 + 0.3 * aR) + aR * 60.0; p += vec3(sin(t * 1.3) + 0.5 * sin(t * 2.9), 0.6 * sin(t * 1.7 + 2.0), cos(t * 1.1) + 0.5 * cos(t * 2.3)) * 1.3; b = uNight * (0.35 + 0.65 * pow(0.5 + 0.5 * sin(t * 4.0), 3.0));';
  group.add(sparks(cloud(90, -76, 0.6, -33, 12, 9, 1), (i) => 0.5 + 0.4 * (i % 3), [0.75, 1.0, 0.25], WISP), sparks(cloud(70, -116, 0.6, 46, 11, 7, 2), (i) => 0.5 + 0.4 * (i % 3), [0.3, 0.75, 1.2], WISP), sparks(cloud(70, 16, 1, -46, 13, 14, 3), (i) => 0.5 + 0.4 * (i % 3), [0.75, 0.9, 1.2], WISP), sparks(cloud(40, -124, 0.4, -50, 12, 4, 5), (i) => 0.5 + 0.3 * (i % 3), [1.1, 0.8, 0.25], WISP));
  group.add(sparks(cloud(110, 16, 0, -46, 11, 0.1, 4), () => 0.24, [0.75, 0.82, 0.9], 'float t = fract(uTime * 0.035 * (0.7 + 0.6 * aR) + aR * 13.0); p.y += 13.0 * (1.0 - t); p.x += sin(uTime * 0.9 + aR * 40.0) * 1.4 + t * 5.0 * sin(aR * 90.0); p.z += cos(uTime * 0.7 + aR * 50.0) * 1.4; b = 0.55 * smoothstep(0.0, 0.08, t) * smoothstep(1.0, 0.94, t);'));

  // ----- fires too big for a cone of light: flames that lick, fork and tear off -----
  { const F = [...all('f_bowlfire').map((d) => [ox + d.x, oy + d.y - 0.3, oz + d.z, 5.4, 9.5]), ...all('f_pyre').map((d) => [ox + d.x, oy + d.y + 1.6, oz + d.z, 4.6, 7.5]), ...all('f_smithy').flatMap((d) => [-1.5, 0, 1.5].map((z) => [ox + d.x + 0.1, oy + 0.9, oz + d.z + z, 2.0, 3.4 - abs(z) * 0.5])), ...all('f_cauldron').map((d) => [ox + d.x, oy, oz + d.z, 1.5, 1.3]), ...BEACONS.map((b) => [b[0], b[1] + 3, b[2], 12, 21])], g = new THREE.InstancedBufferGeometry(), v = [];
    for (const [w, h] of [[1, 1], [0.8, 0.85], [0.65, 0.95]]) v.push([w, h]); const at = new Float32Array(F.length * v.length * 4), sz = new Float32Array(F.length * v.length * 3); F.forEach((f, i) => v.forEach(([w, h], k) => { const j = i * 3 + k, a = k * 2.1 + i; at.set([f[0] + (k ? cos(a) * f[3] * 0.17 : 0), f[1], f[2] + (k ? sin(a) * f[3] * 0.17 : 0), i * 7.7 + k * 3.3], j * 4); sz.set([f[3] * w, f[4] * h, f[4]], j * 3); }));
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-0.5, 0, 0, 0.5, 0, 0, 0.5, 1, 0, -0.5, 1, 0]), 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute('iAt', new THREE.InstancedBufferAttribute(at, 4)); g.setAttribute('iS', new THREE.InstancedBufferAttribute(sz, 3)); g.instanceCount = F.length * 3;
    const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: { uTime: T, uNoise: U.uNoise }, vertexShader: 'attribute vec4 iAt; attribute vec3 iS; varying vec2 vU; varying vec2 vS; void main() { vec3 c = iAt.xyz, d = cameraPosition - c; vec3 r = normalize(vec3(d.z, 0.0, -d.x) + vec3(1e-4)); vU = vec2(position.x * 2.0, position.y); vS = vec2(iAt.w, iS.z); vec3 p = c + r * position.x * iS.x + vec3(0.0, position.y * iS.y, 0.0); gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0); }',
      fragmentShader: `precision highp float; ${GN} uniform float uTime; varying vec2 vU, vS; void main() { float sp = 1.5 / sqrt(vS.y * 0.22 + 0.3), t = uTime * sp * 3.4 + vS.x; vec2 q = vec2(vU.x * 1.4 + vS.x * 3.0, vU.y * 1.7 - t); float n = fb(q * 2.0), m = fb(q * 4.6 + n * 2.5); float x = vU.x + (n - 0.5) * 1.5 * vU.y; float w = (1.0 - pow(vU.y, 1.25)) * (0.62 + 0.38 * smoothstep(0.0, 0.16, vU.y)), body = 1.0 - abs(x) / max(w, 0.02); float a = smoothstep(0.02, 0.55, body - (m - 0.32) * (0.5 + 1.9 * vU.y)); a *= smoothstep(1.0, 0.8, vU.y) * smoothstep(0.0, 0.05, vU.y); vec3 c = mix(vec3(1.7, 0.20, 0.015), vec3(2.7, 0.95, 0.12), smoothstep(0.15, 0.65, a)); c = mix(c, vec3(3.0, 1.9, 0.7), smoothstep(0.65, 1.0, a) * (1.0 - vU.y)); gl_FragColor = vec4(c * a * 0.62, 1.0); }`, ...ADD, side: THREE.DoubleSide })); m.frustumCulled = false; m.renderOrder = 5; group.add(m); }

  // ----- the signal fires on the summits -----
  { const n = BEACONS.length, pos = new Float32Array(n * 3); BEACONS.forEach((b, i) => pos.set([b[0], b[1] + 12, b[2]], i * 3)); const far = sparks(pos, () => 95, [1.6, 0.62, 0.15], 'b = (0.25 + 1.2 * uNight) * (0.85 + 0.15 * sin(uTime * 7.0 + aR * 40.0) * sin(uTime * 3.1 + aR * 9.0));'); group.add(far);
    const bg = geo((B) => { B.wv = 0.4; addCyl(B, { x: 0, z: 0, r: 5, r1: 4, y0: -6, y1: 2, n: 12 }, [0.9, 0.9, 0.88]); for (let k = 0; k < 6; k++) for (let i = 0; i < 4; i++) { const s = 3.4 - k * 0.25, u = (i - 1.5) * 1.6; limb(B, k % 2 ? [-s, 2.4 + k * 0.7, u] : [u, 2.4 + k * 0.7, -s], k % 2 ? [s, 2.4 + k * 0.7, u] : [u, 2.4 + k * 0.7, s], 0.36, 0.34, [0.18, 0.12, 0.08], 6); } }), bm = new THREE.InstancedMesh(bg, castleMat({ vertexColors: true, roughness: 0.95, metalness: 0 }), n), M = new THREE.Matrix4(); BEACONS.forEach((b, i) => { M.makeTranslation(b[0], b[1], b[2]); bm.setMatrixAt(i, M); }); bm.frustumCulled = false; group.add(bm); }

  // ----- the watch that walks at night: hooded, lantern in hand, and one can see the wall through them -----
  const WATCH = [[[-134, 0], [-120, 30], [-104, 62], [-52, 64], [-44, 36], [-66, 20], [-96, 6]], [[-12, 80], [-12, 40], [4, 20], [30, 18], [30, -14], [4, -14], [-12, 10], [-8, 60]]].map((P) => { const L = [0]; for (let i = 0; i < P.length; i++) L.push(L[i] + hypot(P[(i + 1) % P.length][0] - P[i][0], P[(i + 1) % P.length][1] - P[i][1])); return { P, L }; });
  const gm = new THREE.ShaderMaterial({ uniforms: { uTime: T, uNight: NIGHT, uNoise: U.uNoise }, vertexShader: 'varying vec3 vW, vN, vL; uniform float uTime; void main() { vL = position; vec3 p = position; float k = clamp(1.4 - p.y, 0.0, 1.4); p.x += 0.10 * k * sin(uTime * 2.0 + p.y * 3.0 + instanceMatrix[3].x); p.z += 0.08 * k * cos(uTime * 1.6 + p.y * 2.0); vec4 w = modelMatrix * instanceMatrix * vec4(p, 1.0); vW = w.xyz; vN = mat3(instanceMatrix) * normal; gl_Position = projectionMatrix * viewMatrix * w; }', fragmentShader: `precision highp float; ${GN} uniform float uTime, uNight; varying vec3 vW, vN, vL; void main() { vec3 V = normalize(cameraPosition - vW), N = normalize(vN); float f = pow(1.0 - abs(dot(N, V)), 1.4), n = fb(vec2(vL.x + vL.z, vL.y * 0.6 - uTime * 0.4) * 3.0); float lamp = smoothstep(0.16, 0.08, length((vL - vec3(0.68, 0.92, 0.22)) * vec3(1.0, 0.8, 1.0))); vec3 L = vec3(0.68, 0.92, 0.22) - vL; float near = 0.10 / (0.10 + dot(L, L)) * (0.35 + 0.65 * max(0.0, dot(N, normalize(L)))); gl_FragColor = vec4((vec3(0.26, 0.60, 0.88) * (0.07 + 0.10 * max(N.y, 0.0) + 0.62 * f) * (0.35 + 0.9 * n) * smoothstep(-0.05, 1.0, vL.y) + vec3(0.65, 0.95, 0.80) * (near * 0.7 + 1.9 * lamp)) * smoothstep(0.35, 0.9, uNight), 1.0); }`, blending: THREE.AdditiveBlending, transparent: true, depthWrite: true });
  const gh = new THREE.InstancedMesh(new THREE.BufferGeometry(), gm, 10); load().then(({ get }) => { gh.geometry = get('wraith'); }); gh.frustumCulled = false; group.add(gh);
  { const M = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0); steps.push((t) => { gh.visible = NIGHT.value > 0.35 && !!gh.geometry.index; if (!gh.visible) return; for (let i = 0; i < 10; i++) { const w = WATCH[i % 2], len = w.L[w.P.length], s = (t * 1.1 + (i >> 1) * 5.5 + (i % 2) * 9) % len; let k = 0; while (w.L[k + 1] < s) k++; const u = (s - w.L[k]) / (w.L[k + 1] - w.L[k]), a = w.P[k], b = w.P[(k + 1) % w.P.length]; M.compose(new THREE.Vector3(ox + a[0] + (b[0] - a[0]) * u, oy + 0.25 + 0.06 * sin(t * 1.5 + i), oz + a[1] + (b[1] - a[1]) * u), q.setFromAxisAngle(up, atan2(-(b[1] - a[1]), b[0] - a[0])), new THREE.Vector3(1.25, 1.25, 1.25)); gh.setMatrixAt(i, M); } gh.instanceMatrix.needsUpdate = true; }); }

  // ----- the head follows whoever comes near; now and then it yawns fire over the bridge -----
  const dr = all('dragon')[0], mouth = new THREE.Vector3(), dir = new THREE.Vector3(); let yaw = 0.2, pit = 0, breath = 9, sparkT = 0;
  const smith = all('f_smithy')[0];
  return {
    setNight(k) { NIGHT.value = k; },
    update(t, dt, viewScale, o) {
      T.value = t; SCALE.value = viewScale;
      if (o && o.quiet) breath = max(breath, 6);
      let ty = 0.45 * sin(t * 0.13) + 0.15 * sin(t * 0.31), tp = 0.08 * sin(t * 0.17); const b = o && o.bike;
      if (b) { const rx = -(b[0] - ox - dr.x), ry = b[1] - oy - dr.y, rz = -(b[2] - oz - dr.z), d = hypot(rx, ry, rz); if (d < 260) { const k = sm(260, 170, d), hx = rx - 16, hy = ry - 11, hz = rz + 1.5; ty += (clamp(atan2(-hz, hx), -1.35, 1.35) - ty) * k; tp += (clamp(atan2(hy, hypot(hx, hz)) + 0.34, -0.55, 0.75) - tp) * k; } }
      breath -= dt; flare += ((breath < 0.7 ? 1 : 0) - flare) * (1 - Math.exp(-dt * 1.8)); if (breath < 1) { tp = 0.5; ty *= 0.4; }
      const e = 1 - Math.exp(-dt * 1.6); yaw += (ty - yaw) * e; pit += (tp - pit) * e; look.set(yaw, pit);
      if (breath < 0) { const m = bend(MOUTH, look), n = bend([MOUTH[0] + 1, MOUTH[1] - 0.30, MOUTH[2]], look); mouth.set(ox + dr.x - m[0], oy + dr.y + m[1], oz + dr.z - m[2]); dir.set(-(n[0] - m[0]), n[1] - m[1], -(n[2] - m[2])).normalize(); if (o && o.fire && o.cam && mouth.distanceTo(o.cam) < 900) o.fire(mouth, dir); if (breath < -1.5) breath = 19 + 9 * sin(t); }
      // sparks from the furnace
      sparkT -= dt; if (smith && o && o.spark && o.cam && sparkT < 0) { sparkT = 0.05; if (hypot(o.cam.x - ox - smith.x, o.cam.z - oz - smith.z) < 170) o.spark([ox + smith.x - 0.6 - 9 * Math.random() ** 3, oy + 1.2, oz + smith.z + (Math.random() - 0.5) * 3]); }
      for (const s of steps) s(t, dt);
    },
  };
}
const SCALE = { value: 700 };
let halo = null;
export function initLive() { halo = haloTex(); }
