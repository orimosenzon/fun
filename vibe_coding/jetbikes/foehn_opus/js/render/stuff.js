// What the Swiss world is made of. One material draws every building, boat, tent and train: each
// vertex says what it is made of (timber, shingles, masonry, glass, cloth...) and the pattern is
// worked out in the shader in metres of the thing itself, so nothing is a stretched picture and one
// draw call holds a whole village. The light is the light of the landscape (render/env.js).
import * as THREE from '../../lib/three.module.min.js';
import { U, GLSL_COMMON } from './env.js';
import { SHADOW_GLSL } from './terrain.js';
import { Builder } from './meshkit.js';

export const M = { PAINT: 0, LOGS: 1, BOARDS: 2, TILES: 3, PLASTER: 4, STONE: 5, GLASS: 6, FLOWERS: 7, CLOTH: 8, METAL: 9, COBBLE: 10, LEAF: 11, GLOW: 12, SKIN: 13 };
export const hex = (h) => { const c = new THREE.Color(h); return [c.r, c.g, c.b]; };
export const night = { value: 0 };

const X = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
// The builder of render/meshkit.js, that also keeps what each triangle is made of (.m), how much sky
// it sees (.ao) and its place on the surface in metres (u along, v up the wall or up the roof)
export class Stuff extends Builder {
  constructor() { super(true); this.m = 0; this.ao = 1; this.mm = []; this.aa = []; }
  tri(a, b, c, col, hint, nrm, uvs) {
    const before = this.p.length;
    if (!uvs) {
      const e = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], f = [c[0] - a[0], c[1] - a[1], c[2] - a[2]], n = X(e, f), l = Math.hypot(...n) || 1; n[0] /= l; n[1] /= l; n[2] /= l;
      let t = Math.abs(n[1]) > 0.96 ? [1, 0, 0] : X([0, 1, 0], n); const tl = Math.hypot(...t) || 1; t = [t[0] / tl, t[1] / tl, t[2] / tl]; const v = X(n, t), s = v[1] < 0 ? -1 : 1;
      uvs = [a, b, c].map((p) => [p[0] * t[0] + p[1] * t[1] + p[2] * t[2], s * (p[0] * v[0] + p[1] * v[1] + p[2] * v[2])]);
    }
    super.tri(a, b, c, col, hint, nrm, uvs);
    for (let i = before; i < this.p.length; i += 3) { this.mm.push(this.m); this.aa.push(this.ao); }
  }
  use(m, ao = 1) { this.m = m; this.ao = ao; return this; }
  geometry() {
    const g = new THREE.BufferGeometry(), f = (n, a, k) => g.setAttribute(n, new THREE.BufferAttribute(new Float32Array(a), k));
    f('position', this.p, 3); f('normal', this.n, 3); f('aCol', this.c, 3); f('uv', this.uv, 2);
    const q = new Float32Array(this.mm.length * 2); for (let i = 0; i < this.mm.length; i++) { q[i * 2] = this.mm[i]; q[i * 2 + 1] = this.aa[i]; } g.setAttribute('aMat', new THREE.BufferAttribute(q, 2));
    g.computeBoundingSphere(); g.computeBoundingBox(); return g;
  }
}

const VERT = /* glsl */`
attribute vec3 aCol; attribute vec2 aMat; uniform float uTime;
varying vec3 vW, vN, vC; varying vec2 vU; varying vec2 vM;
#ifdef USE_INSTANCING
attribute vec4 aTint;
#endif
void main() {
  mat4 mm = modelMatrix; vC = aCol;
#ifdef USE_INSTANCING
  mm = modelMatrix * instanceMatrix; vC *= aTint.rgb;
#endif
  vec3 p = position, n = normal; vU = uv; vM = aMat;
  if (abs(aMat.x - 8.0) < 0.5 && uv.x > 0.0) {            // cloth: it is held at u = 0 and free at the far end
    vec3 o = mm[3].xyz + position * 0.13; float a = uTime * 5.5 - uv.x * 2.3 + o.x + o.z * 0.7, k = min(uv.x * 0.16, 0.42);
    p += n * (sin(a) + 0.4 * sin(a * 1.9)) * k; p.y -= uv.x * uv.x * 0.012; n = normalize(n + 0.45 * cos(a) * vec3(n.z, 0.0, -n.x));
  }
  if (abs(aMat.x - 11.0) < 0.5) { float a = uTime * 1.7 + mm[3].x + position.y * 0.6; p.xz += 0.05 * vec2(sin(a), cos(a * 1.3)) * position.y * 0.12; }
  vec4 w = mm * vec4(p, 1.0); vW = w.xyz; vN = mat3(mm) * n;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const LEAF = /* glsl */`
float leafMask(vec2 u, float s) {          // a spray of leaves inside a card
  vec2 q = u * 2.0 - 1.0; float r = dot(q, q); if (r > 1.0) return 0.0;
  vec2 g = u * 6.5 + s * 17.0, i = floor(g), f = fract(g) - 0.5; vec4 h = texture2D(uNoise, (i + 0.5) / 256.0);
  float a = h.r * 6.28; f = mat2(cos(a), -sin(a), sin(a), cos(a)) * (f + (h.gb - 0.5) * 0.35); f.x *= 1.75;
  return step(dot(f, f), 0.23 * (1.0 - 0.5 * r)) * step(h.a * 0.7 + r * 0.55, 0.98);
}`;
const FRAG = /* glsl */`
precision highp float;
#include <packing>
${GLSL_COMMON}
uniform sampler2D uAux, uShadowMap; uniform mat4 uShadowMat; uniform float uShadowOn, uShadowPx; uniform vec4 uWorld; uniform float uNight;
varying vec3 vW, vN, vC; varying vec2 vU; varying vec2 vM;
${SHADOW_GLSL}
${LEAF}
float h1(vec2 p) { return texture2D(uNoise, (floor(p) + 0.5) / 256.0).r; }
void main() {
  if (vW.y < uClipY) discard;
  int m = int(vM.x + 0.5); vec3 n = normalize(vN), V = normalize(cameraPosition - vW); if (dot(n, V) < 0.0 && (m == 8 || m == 11)) n = -n;
  float dist = length(cameraPosition - vW), ao = vM.y; vec3 col = vC; vec2 u = vU; float fw = max(fwidth(u.x), fwidth(u.y)), gloss = 0.0, thru = 0.0; vec3 glow = vec3(0.0);
  if (m == 1 || m == 2) {                               // squared logs lying, boards standing
    vec2 q = m == 1 ? u : u.yx; float P = m == 1 ? 0.27 : 0.17, k = 1.0 - smoothstep(0.25, 0.8, fw / P), r = q.y / P, f = fract(r), id = h1(vec2(r, 3.0 + floor(q.x / 4.0)));
    float g = vfine(vec2(q.x * 1.3 + id * 40.0, q.y * 26.0)), kn = smoothstep(0.80, 0.86, vfine(vec2(q.x * 2.3 + id * 9.0, q.y * 7.0)));
    col *= mix(1.0, (0.72 + 0.5 * id) * (0.70 + 0.60 * g) * (1.0 - 0.45 * kn), k * 0.9);
    col *= mix(0.86, mix(0.32, 1.0, smoothstep(0.0, 0.16, f)) * mix(1.12, 0.88, f), k);
    col = mix(col, vec3(dot(col, vec3(0.33))) * 1.25, 0.35 * vfine(u * 0.45 + 9.0));           // bleached by the sun in places
  } else if (m == 3) {                                  // shingles, tiles, slates
    vec2 P = vec2(0.30, 0.34); float k = 1.0 - smoothstep(0.25, 0.9, fw / 0.3), r = u.y / P.y, i = floor(r), f = fract(r), c = u.x / P.x + 0.5 * mod(i, 2.0) + 0.3 * h1(vec2(i, 9.0)), id = h1(vec2(c, i));
    float gap = smoothstep(0.0, 0.10, fract(c)) * smoothstep(1.0, 0.90, fract(c));
    col *= mix(0.80, (0.62 + 0.62 * id) * mix(0.42, 1.0, smoothstep(0.0, 0.22, f)) * mix(0.62, 1.0, gap), k);
    float moss = smoothstep(0.55, 0.8, fbm3(u * 0.6 + 21.0)); col = mix(col, vec3(0.09, 0.11, 0.045), moss * 0.35); col *= 0.82 + 0.36 * fbm3(u * 0.35);
    n = normalize(n + (id - 0.5) * 0.16 * k * vec3(0.6, 0.2, 0.5)); gloss = 0.10;
  } else if (m == 4) {                                  // limewash
    float s = fbm3(u * 0.55), t = vfine(vec2(u.x * 2.2, u.y * 0.22)); col *= 0.80 + 0.26 * s + 0.12 * t; col *= 0.94 + 0.12 * vfine(u * 7.0);
  } else if (m == 5) {                                  // dressed stone in courses, no two alike
    float P = 0.42, k = 1.0 - smoothstep(0.25, 0.9, fw / P), r = u.y / P + 0.12 * vsmooth(u * 0.8), i = floor(r), f = fract(r), L = 0.55 + 0.6 * h1(vec2(i, 5.0)), c = u.x / L + h1(vec2(i, 1.0)) * 7.0, id = h1(vec2(c, i + 31.0)), fc = fract(c);
    float e = min(min(f, 1.0 - f) * P, min(fc, 1.0 - fc) * L), j = smoothstep(0.012, 0.05, e);
    col *= mix(0.94, mix(0.55, (0.72 + 0.52 * id) * (0.82 + 0.36 * vfine(u * 6.0)), j), k); col *= 0.74 + 0.5 * fbm3(u * 0.13); col = mix(col, col * vec3(0.62, 0.66, 0.50), smoothstep(0.52, 0.8, fbm3(u * 0.3 + 60.0)) * 0.6);
    n = normalize(n + (id - 0.5) * 0.22 * k * vec3(0.7, 0.4, -0.7));
  } else if (m == 6) {                                  // panes: the sky in them by day, lamps behind them by night
    vec3 R = reflect(-V, n); R.y = abs(R.y); float F = 0.16 + 0.84 * pow(1.0 - max(dot(n, V), 0.0), 4.0);
    glow = skyLUT(normalize(R + vec3(0.0, 0.05, 0.0))) * F * 1.1 * ao + uSunCol * pow(max(dot(R, uSunDir), 0.0), 350.0) * 6.0 * realShadow(vW);
    glow += vec3(1.0, 0.58, 0.22) * uNight * step(0.28, vC.r) * (1.1 + 0.9 * vC.g) * (0.8 + 0.4 * smoothstep(0.0, 1.0, fract(u.y))); col = vec3(0.022, 0.026, 0.032) + 0.10 * step(0.8, vC.g);
  } else if (m == 7) {                                  // a window box of geraniums
    vec2 q = u * 11.0; float a = vfine(q), b = vfine(q * 1.9 + 7.0), k = 1.0 - smoothstep(0.03, 0.14, fw);
    vec3 fl = mix(vC, vC * vec3(1.0, 0.45, 0.6) + vec3(0.12, 0.0, 0.05), step(0.55, h1(q * 0.5))); col = mix(mix(vec3(0.045, 0.12, 0.025), fl, 0.62), mix(vec3(0.03, 0.10, 0.02) * (0.6 + b), fl * (0.7 + 0.6 * b), smoothstep(0.40, 0.50, a)), k); ao *= mix(0.9, 0.55 + 0.6 * a, k); thru = 0.25;
  } else if (m == 8) { thru = 0.45; col *= 0.93 + 0.14 * vfine(u * 18.0); }
  else if (m == 9) { vec3 R = reflect(-V, n); gloss = 1.0; glow = skyLUT(normalize(vec3(R.x, abs(R.y) + 0.03, R.z))) * vC * 0.75 * ao; col *= 0.45; }
  else if (m == 10) { vec2 q = u * 5.5; float a = vfine(q), k = 1.0 - smoothstep(0.05, 0.16, fw); col *= mix(1.0, 0.45 + 0.9 * smoothstep(0.25, 0.6, a), k) * (0.8 + 0.4 * fbm3(u * 0.4)); }
  else if (m == 11) {
    float s = floor(vM.y); ao = fract(vM.y) + 0.02; if (leafMask(u, s) < 0.5) discard; col *= 0.75 + 0.5 * h1(u * 6.5 + s * 17.0); thru = 0.55;
  } else if (m == 12) { glow = vC * (0.35 + 2.4 * uNight); col = vC * 0.4; }
  vec4 aux = texture2D(uAux, (vW.xz + uWorld.x) / (2.0 * uWorld.x));
  float sun = aux.r * realShadow(vW) * cloudShadow(vW), ndl = dot(n, uSunDir);
  col = mix(col, vec3(0.86, 0.89, 0.93), uWx.z * smoothstep(0.25, 0.6, n.y) * 0.95); if (m != 6) col *= 1.0 - 0.25 * uWx.y; gloss += uWx.y * 0.35 * max(n.y, 0.0);
  vec3 amb = (mix(uAmbGnd, uAmbSky, n.y * 0.5 + 0.5) * 0.45 + skyLUT(normalize(n + vec3(0.0, 0.55, 0.0))) * 0.75) * vec3(0.90, 0.98, 1.12);
  amb += uSunCol * vec3(0.075, 0.085, 0.045) * (1.0 - 0.6 * n.y) * aux.r;                    // the sunlit meadow lights the eaves from below
  vec3 light = uSunCol * (max(ndl, 0.0) + thru * max(-ndl, 0.0)) * sun + amb * ao * 0.92;
  vec3 H = normalize(V + uSunDir); float sp = gloss * pow(max(dot(n, H), 0.0), m == 9 ? 90.0 : 24.0) * (m == 9 ? 2.5 : 0.5) * sun;
  gl_FragColor = vec4(applyFog(col * light + glow + uSunCol * sp, vW), 1.0);
}`;
export const stuffMat = new THREE.ShaderMaterial({ uniforms: { ...U, uNight: night }, vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide });
const leafDepth = new THREE.ShaderMaterial({ uniforms: { ...U }, side: THREE.DoubleSide,
  vertexShader: 'attribute vec2 aMat; varying vec2 vU, vM; void main(){ vU = uv; vM = aMat; mat4 mm = modelMatrix;\n#ifdef USE_INSTANCING\n mm = mm * instanceMatrix;\n#endif\n gl_Position = projectionMatrix * viewMatrix * mm * vec4(position, 1.0); }',
  fragmentShader: `precision highp float;\n#include <packing>\nuniform sampler2D uNoise; varying vec2 vU, vM;${LEAF}\nvoid main(){ if (abs(vM.x - 11.0) < 0.5 && leafMask(vU, floor(vM.y)) < 0.5) discard; gl_FragColor = packDepthToRGBA(gl_FragCoord.z); }` });

export function still(B, shadow = true) { const m = new THREE.Mesh(B.isBufferGeometry ? B : B.geometry(), stuffMat); m.castShadow = shadow; m.matrixAutoUpdate = false; return m; }
// many of one thing. put(i, x, y, z, yaw, size, tint); hands back the instanced mesh
export function many(B, cap, leafy = false) {
  const g = B.isBufferGeometry ? B.clone() : B.geometry(), m = new THREE.InstancedMesh(g, stuffMat, cap), t = new Float32Array(cap * 4).fill(1); g.setAttribute('aTint', new THREE.InstancedBufferAttribute(t, 4));
  m.castShadow = true; m.frustumCulled = false; m.matrixAutoUpdate = false; if (leafy) m.customDepthMaterial = leafDepth; m.count = 0;
  const o = new THREE.Object3D(); o.rotation.order = 'YZX';
  m.put = (i, x, y, z, yaw = 0, s = 1, tint = null, pitch = 0, roll = 0) => { o.position.set(x, y, z); o.rotation.set(roll, yaw, pitch); o.scale.setScalar(s); o.updateMatrix(); m.setMatrixAt(i, o.matrix); if (tint) { t[i * 4] = tint[0]; t[i * 4 + 1] = tint[1]; t[i * 4 + 2] = tint[2]; } if (i >= m.count) m.count = i + 1; m.instanceMatrix.needsUpdate = true; };
  return m;
}
