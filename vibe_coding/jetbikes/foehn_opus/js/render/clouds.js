// The clouds as bodies of vapour: a layer 1.3 km deep over the peaks, marched through ray by ray.
// Where a cloud stands is cloudDensity() in env.js, the very field that shades the ground; its
// shape inside that place is a small tile of three-dimensional noise, eaten away at the edges.
// The sun is followed through the cloud (dark bellies, bright rims towards the sun). The picture is
// made at a third of the size of the screen, once for the view and once, smaller still, for the
// mirror of the lake, and the sky (render/sky.js) lays it over the blue.
import * as THREE from '../../lib/three.module.min.js';
import { U, GLSL_COMMON } from './env.js';

// 48^3 tile. r: billows (cellular noise over soft noise), g: fine cellular noise for the frayed edges
export function makeCloudNoise() {
  const N = 48, d = new Uint8Array(N * N * N * 2);
  let s = 424243; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const cells = (F) => { const P = new Float32Array(F * F * F * 3); for (let i = 0; i < P.length; i++) P[i] = rnd(); return { F, P }; };
  const near = ({ F, P }, x, y, z) => {
    const fx = x * F, fy = y * F, fz = z * F, ix = fx | 0, iy = fy | 0, iz = fz | 0; let m = 9;
    for (let c = -1; c <= 1; c++) for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
      const k = (((iz + c + F) % F) * F * F + ((iy + b + F) % F) * F + (ix + a + F) % F) * 3;
      const dx = ix + a + P[k] - fx, dy = iy + b + P[k + 1] - fy, dz = iz + c + P[k + 2] - fz, q = dx * dx + dy * dy + dz * dz;
      if (q < m) m = q;
    }
    return 1 - Math.min(1, Math.sqrt(m));
  };
  const soft = (F) => { const V = new Float32Array(F * F * F); for (let i = 0; i < V.length; i++) V[i] = rnd(); const S = (t) => t * t * (3 - 2 * t);
    return (x, y, z) => { const fx = x * F, fy = y * F, fz = z * F, i = fx | 0, j = fy | 0, k = fz | 0, u = S(fx - i), v = S(fy - j), w = S(fz - k), at = (a, b, c) => V[((k + c) % F) * F * F + ((j + b) % F) * F + (i + a) % F], L = (a, b, t) => a + (b - a) * t;
      return L(L(L(at(0, 0, 0), at(1, 0, 0), u), L(at(0, 1, 0), at(1, 1, 0), u), v), L(L(at(0, 0, 1), at(1, 0, 1), u), L(at(0, 1, 1), at(1, 1, 1), u), v), w); }; };
  const c4 = cells(4), c8 = cells(8), c14 = cells(14), s4 = soft(4), s9 = soft(9);
  for (let k = 0, q = 0; k < N; k++) for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const x = i / N, y = j / N, z = k / N, w1 = near(c4, x, y, z), w2 = near(c8, x, y, z), w3 = near(c14, x, y, z);
    d[q++] = 255 * Math.min(1, Math.max(0, 0.5 * w1 + 0.22 * w2 + 0.22 * s4(x, y, z) + 0.14 * s9(x, y, z)));
    d[q++] = 255 * (0.6 * w2 + 0.4 * w3);
  }
  const t = new THREE.Data3DTexture(d, N, N, N); t.format = THREE.RGFormat; t.type = THREE.UnsignedByteType;
  t.minFilter = t.magFilter = THREE.LinearFilter; t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping; t.unpackAlignment = 1; t.needsUpdate = true;
  U.uNoise3.value = t; return t;
}

const FRAG = /* glsl */`
precision highp float; precision highp sampler3D;
${GLSL_COMMON}
uniform sampler3D uNoise3; uniform mat4 uInvP, uCamW; uniform vec3 uEye; uniform float uSteps;
varying vec2 vUv;
const float DEEP = 1300.0;
float dens(vec3 p, float fine) {
  float h = (p.y - uCloud.y) / DEEP;
  if (h < 0.0 || h > 1.0) return 0.0;
  float cov = cloudDensity(p.xz); if (cov < 0.01) return 0.0;
  float body = cov * smoothstep(0.0, 0.10, h) * (1.0 - smoothstep(0.35, 1.0, h / (0.25 + 0.75 * cov)));      // flat below, heaped where the cover is thick
  vec3 q = p + vec3(uTime * 11.0, 0.0, uTime * 4.5);
  float d = body - (1.0 - texture(uNoise3, q / 2600.0).r) * 0.70;
  if (d <= 0.0) return 0.0;
  if (fine > 0.5) d -= (1.0 - texture(uNoise3, q.zxy / 720.0).g) * 0.52 * (1.0 - d) + (1.0 - texture(uNoise3, q.yzx / 210.0).g) * 0.26 * (1.0 - d);
  return clamp(d * 1.9, 0.0, 1.0);
}
void main() {
  vec4 v = uInvP * vec4(vUv * 2.0 - 1.0, 1.0, 1.0);
  vec3 dir = normalize((uCamW * vec4(v.xyz / v.w, 0.0)).xyz);
  gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
  if (dir.y < 0.012) return;
  float t0 = (uCloud.y - uEye.y) / dir.y, t1 = min(t0 + DEEP / dir.y, t0 + 9000.0);
  if (t0 < 0.0 || t0 > 90000.0) return;
  float ds = (t1 - t0) / uSteps;
  float j = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))));
  float mu = dot(dir, uSunDir);
  // light scattered forward (the bright rim) and back
  float ph = 0.55 * (1.0 - 0.49) / pow(1.49 - 1.4 * mu, 1.5) + 0.45 * (1.0 - 0.04) / pow(1.04 + 0.4 * mu, 1.5);
  vec3 col = vec3(0.0); float T = 1.0, dist = 0.0, w = 0.0;
  vec3 up = uAmbSky * 0.95, low = uAmbGnd * 0.8 + uAmbSky * 0.30;
  for (float i = 0.0; i < uSteps; i++) {
    float t = t0 + (i + j) * ds; vec3 p = uEye + dir * t;
    float d = dens(p, 1.0); if (d <= 0.0) continue;
    float s = 0.0;
    for (float k = 1.0; k <= 4.0; k++) s += dens(p + uSunDir * (k * k * 42.0), 0.0) * (k * 2.0 - 1.0) * 42.0;
    float od = s * 0.011;
    // (single scattering alone makes soot of a cloud: the light that bounced many times is a second, slower fall)
    float lit = exp(-od) * ph + 0.55 * exp(-od * 0.22);
    float h = clamp((p.y - uCloud.y) / DEEP, 0.0, 1.0);
    vec3 L = uSunCol * lit * 0.60 + mix(low, up, 0.25 + 0.75 * h) * 0.62;
    float a = 1.0 - exp(-d * 0.010 * ds);
    col += T * a * L; dist += T * a * t; w += T * a; T *= 1.0 - a;
    if (T < 0.02) break;
  }
  if (w > 0.0) {      // far clouds drown in the air near the horizon
    float far = exp(-dist / w / 38000.0);
    vec3 hz = skyLUT(normalize(vec3(dir.x, max(dir.y, 0.03), dir.z)));
    col = mix(hz * (1.0 - T), col, far); float f = smoothstep(0.012, 0.05, dir.y); col *= f; T = mix(1.0, T, f);
  }
  gl_FragColor = vec4(col, T);
}`;

export class Clouds {
  constructor(renderer) {
    this.r = renderer; makeCloudNoise();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
    this.mat = new THREE.ShaderMaterial({ uniforms: { ...U, uInvP: { value: new THREE.Matrix4() }, uCamW: { value: new THREE.Matrix4() }, uEye: { value: new THREE.Vector3() }, uSteps: { value: 36 } }, vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }', fragmentShader: FRAG, depthTest: false, depthWrite: false });
    const m = new THREE.Mesh(g, this.mat); m.frustumCulled = false; this.scene = new THREE.Scene(); this.scene.add(m); this.cam = new THREE.Camera();
    const rt = () => new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, depthBuffer: false });
    this.main = rt(); this.mirror = rt(); this.steps = 36; this.div = 3;
  }
  setSize(w, h, div, steps) { this.div = div; this.steps = steps; this.main.setSize(Math.max(8, Math.round(w / div)), Math.max(8, Math.round(h / div))); this.mirror.setSize(256, 144); }
  // draw the clouds that this camera sees; w, h: the size of the picture they will be laid into
  render(cam, w, h, mirror = false) {
    // an overcast is one even sheet: the sky draws it by itself
    if (U.uWx.value.x > 0.5) { U.uCloudRes.value.set(w, h, 0); return; }
    const u = this.mat.uniforms, rt = mirror ? this.mirror : this.main, old = this.r.getRenderTarget(), cp = this.r.clippingPlanes;
    u.uInvP.value.copy(cam.projectionMatrixInverse); u.uCamW.value.copy(cam.matrixWorld); u.uEye.value.setFromMatrixPosition(cam.matrixWorld); u.uSteps.value = mirror ? 14 : this.steps;
    U.uCloudTex.value = null; this.r.clippingPlanes = [];
    this.r.setRenderTarget(rt); this.r.render(this.scene, this.cam); this.r.setRenderTarget(old); this.r.clippingPlanes = cp;
    U.uCloudTex.value = rt.texture; U.uCloudRes.value.set(w, h, 1);
  }
  off() { U.uCloudRes.value.z = 0; }
}
