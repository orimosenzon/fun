// The mountain at the end of the valley: a four-sided horn with a crooked tip, beyond the lake. It is
// never reached, so it is one mesh of its own, finer than the far ranges it stands among.
import * as THREE from '../../lib/three.module.min.js';
import { U, GLSL_COMMON } from './env.js';
import { fbm } from '../sim/noise.js';

export const HORN = { x: 12100, z: -2500, top: 4650, r: 4600 };
const PROF = [[0, 0], [70, 80], [230, 270], [470, 455], [700, 600], [1150, 1040], [1900, 1680], [2800, 2230], [4400, 2950], [6000, 3500]];
const drop = (r) => { for (let i = 1; i < PROF.length; i++) if (r <= PROF[i][0]) { const a = PROF[i - 1], b = PROF[i]; return a[1] + (b[1] - a[1]) * (r - a[0]) / (b[0] - a[0]); } return PROF[PROF.length - 1][1]; };
const RIDGES = [0.45, 2.10, 3.75, 5.25];       // Zmutt, Furggen, Lion, Hoernli: not quite a cross
export function buildHorn(scene) {
  const A = 420, R = 150, pos = new Float32Array(A * R * 3), idx = [];
  for (let j = 0; j < R; j++) for (let i = 0; i < A; i++) {
    const a = i / A * 6.28319, r = HORN.r * Math.pow(j / (R - 1), 1.7); let d = 9; for (const q of RIDGES) { const e = Math.abs(((a - q + 9.42478) % 6.28319) - 3.14159); d = Math.min(d, e); }
    const face = Math.pow(Math.min(1, d / 0.80), 0.75), x0 = Math.cos(a) * r, z0 = Math.sin(a) * r, k = Math.min(1, r / 500), low = Math.min(1, r / 2600);
    let h = HORN.top - drop(r * (1 + 0.50 * face * (1 - 0.55 * low))); const rid = 1 - Math.abs(2 * fbm(x0 / 520 + 7, z0 / 520 + 3, 4, 311) - 1), fine = fbm(x0 / 130, z0 / 130, 4, 312) - 0.5, gul = 1 - Math.abs(2 * fbm(a * 9, r / 1500, 3, 313) - 1);
    h += (rid - 0.55) * 420 * k * (0.35 + low) + fine * 90 * k + (gul - 0.6) * 110 * k * face; { const t = Math.min(1, Math.max(0, (r - 2300) / 1900)); h -= 2600 * t * t; }                       // (below its shoulders it goes under the far ranges)
    const up = Math.max(0, (h - 3500) / (HORN.top - 3500)), hook = up * up * 130;
    const q = (j * A + i) * 3; pos[q] = HORN.x + x0 - hook * 0.35; pos[q + 1] = h; pos[q + 2] = HORN.z + z0 + hook;
    if (j < R - 1) { const b = j * A + (i + 1) % A, c = (j + 1) * A + i, e = (j + 1) * A + (i + 1) % A, m = j * A + i; idx.push(m, b, c, b, e, c); }
  }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setIndex(idx); g.computeVertexNormals(); g.computeBoundingSphere();
  const mat = new THREE.ShaderMaterial({ uniforms: { ...U }, side: THREE.DoubleSide,
    vertexShader: 'varying vec3 vW, vN; void main(){ vW = position; vN = normal; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }',
    fragmentShader: /* glsl */`precision highp float; ${GLSL_COMMON} varying vec3 vW, vN;
    void main() { if (vW.y < uClipY) discard; vec3 n0 = normalize(vN); if (n0.y < 0.0) n0 = -n0; vec2 s = abs(n0.x) > abs(n0.z) ? vW.zy : vW.xy;
      float a = fbm3(s / vec2(140.0, 60.0)), b = fbm3(s / vec2(38.0, 17.0) + 9.0), strat = vfine(vec2(vW.y * 0.022 + a * 1.4, 3.0)), rib = fbm3(s / vec2(46.0, 420.0) + 31.0);
      vec3 n = normalize(n0 + vec3(b - 0.5, 0.4 * (a - 0.5), rib - 0.5) * 0.85);
      vec3 rock = mix(vec3(0.17, 0.145, 0.125), vec3(0.36, 0.31, 0.26), strat * 0.6 + b * 0.5) * (0.65 + 0.7 * rib);
      float sl = 2350.0 + (a - 0.5) * 500.0 - uWx.z * 2200.0, hold = n0.y + (b - 0.5) * 0.34 + (rib - 0.5) * 0.42 + 0.10 * smoothstep(3200.0, 4500.0, vW.y) - 0.10 * n0.z;
      float snow = smoothstep(sl - 100.0, sl + 250.0, vW.y) * smoothstep(0.40, 0.54, hold); vec3 col = mix(mix(vec3(0.055, 0.085, 0.035) * (0.6 + b), rock * 1.25, smoothstep(1500.0, 1900.0, vW.y + (a - 0.5) * 900.0 - 900.0 * (n0.y - 0.6))), vec3(0.88, 0.91, 0.95), snow);
      float lit = max(dot(n, uSunDir), 0.0) * smoothstep(-0.05, 0.12, dot(n0, uSunDir)); vec3 L = uSunCol * lit + (mix(uAmbGnd, uAmbSky, n.y * 0.5 + 0.5) * 0.45 + skyLUT(normalize(n + vec3(0.0, 0.55, 0.0))) * 0.75) * vec3(0.85, 0.96, 1.18) * (0.75 + 0.5 * b);
      vec3 c = col * L, f = applyFog(c, vW); gl_FragColor = vec4(mix(f, c, 0.16 * (1.0 - uWx.x)), 1.0); }` });      // (a little of the haze is held back: it is the mountain one looks at)
  const m = new THREE.Mesh(g, mat); m.matrixAutoUpdate = false; m.renderOrder = 390; scene.add(m); return m;
}
