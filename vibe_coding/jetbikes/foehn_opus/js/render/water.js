// Lakes (planar reflection, depth-dependent glacial colour, shore foam, sun glitter, jet wash)
// and rivers (flowing ribbons with white water on the steep reaches).
import * as THREE from '../../lib/three.module.min.js';
import { U, GLSL_COMMON } from './env.js';
import { T } from '../sim/terrain.js';
import { HEIGHT_GLSL } from './terrain.js';

export const water = { lakes: [], rt: null, cam: null, reflMat: new THREE.Matrix4(), wash: new THREE.Vector4(0, 0, 0, 0), level: 0 };

// The surface of the lakes: 40 waves of a light breeze added up on a tile that repeats without a
// seam. rg: slope, b: height. The mip-maps average it, so the lake grows calm with distance by itself.
function waveTexture() {
  const N = 256, sx = new Float32Array(N * N), sz = new Float32Array(N * N), sh = new Float32Array(N * N), d = new Uint8Array(N * N * 4);
  let s = 5150; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let w = 0; w < 40; w++) {
    const k = 1.5 + 26 * Math.pow(rnd(), 1.7), a = 0.6 + (rnd() + rnd() + rnd() - 1.5) * 1.5, kx = Math.round(k * Math.cos(a)), kz = Math.round(k * Math.sin(a)), kk = Math.hypot(kx, kz);
    if (kk < 1) continue;
    const ph = rnd() * 6.283, amp = 1 / Math.pow(kk, 1.35), fx = kx * 2 * Math.PI / N, fz = kz * 2 * Math.PI / N;
    for (let j = 0, q = 0; j < N; j++) for (let i = 0; i < N; i++, q++) { const t = fx * i + fz * j + ph, c = Math.cos(t); sh[q] += amp * Math.sin(t); sx[q] += amp * kx * c; sz[q] += amp * kz * c; }
  }
  let ms = 0, mh = 0; for (let q = 0; q < N * N; q++) { ms = Math.max(ms, Math.abs(sx[q]), Math.abs(sz[q])); mh = Math.max(mh, Math.abs(sh[q])); }
  for (let q = 0; q < N * N; q++) { d[q * 4] = 127.5 + 127 * sx[q] / ms; d[q * 4 + 1] = 127.5 + 127 * sz[q] / ms; d[q * 4 + 2] = 127.5 + 127 * sh[q] / mh; d[q * 4 + 3] = 255; }
  const t = new THREE.DataTexture(d, N, N, THREE.RGBAFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.generateMipmaps = true; t.anisotropy = 8; t.needsUpdate = true;
  return t;
}

const LAKE_FRAG = /* glsl */`
precision highp float;
${GLSL_COMMON}
uniform sampler2D uHeight, uAux, uRefl, uWaves; uniform mat4 uReflMat; uniform vec4 uWorld; uniform float uLevel, uHasRefl; uniform vec4 uWash, uOut;
varying vec3 vW;
${HEIGHT_GLSL}
vec3 wave(vec2 p) { return texture2D(uWaves, p).xyz * 2.0 - 1.0; }
void main() {
  vec2 uv = (vW.xz + uWorld.x) / (2.0 * uWorld.x) * (uWorld.z - 1.0) / uWorld.z + 0.5 / uWorld.z;
  float depth = uLevel - groundH(vW.xz);
  if (depth < -0.02) discard;
  if (uOut.z != 0.0 || uOut.w != 0.0) { vec2 o = vW.xz - uOut.xy; if (dot(o, uOut.zw) > 0.0 && abs(o.x * uOut.w - o.y * uOut.z) < 45.0) discard; }      // past the outlet the water belongs to the river
  if (uHole.z > 0.0 && distance(vW.xz, uHole.xy) < uHole.z) discard;
  vec4 aux = texture2D(uAux, uv);
  vec3 Vv = cameraPosition - vW; float dist = length(Vv); vec3 V = Vv / dist;
  // three layers of the waves, each turned and drifting its own way; gusts darken the lake in patches
  float calm = smoothstep(0.0, 2.5, depth);
  vec2 p = vW.xz; mat2 r1 = mat2(0.80, 0.60, -0.60, 0.80), r2 = mat2(0.28, -0.96, 0.96, 0.28);
  vec3 a = wave(p / 11.0 + uTime * vec2(0.050, 0.022)), b = wave(r1 * p / 37.0 - uTime * vec2(0.021, 0.030)), c = wave(r2 * p / 151.0 + uTime * vec2(0.009, -0.006));
  float gust = 0.35 + 1.15 * smoothstep(0.25, 0.8, 0.6 * vsmooth(p / 260.0 + uTime * 0.02) + 0.4 * vsmooth(p / 71.0 - uTime * 0.03));
  vec2 g = (a.xy * 0.36 + (transpose(r1) * b.xy) * 0.30 + (transpose(r2) * c.xy) * 0.15) * gust * (0.35 + 0.65 * calm);
  // jet wash: rings running out from under the bike
  vec2 wd = vW.xz - uWash.xy; float wr = length(wd);
  g += normalize(wd + 1e-4) * uWash.w * exp(-wr / (uWash.z + 1.0)) * sin(wr * 1.6 - uTime * 14.0) * 0.8;
  vec3 n = normalize(vec3(-g.x, 1.0, -g.y));
  // (far away many waves share a pixel: the ones that face the eye count, and the mirror gets duller)
  float cosV = max(dot(n, V), 0.0), rough = 0.10 * gust * smoothstep(30.0, 1500.0, dist);
  float fres = 0.02 + 0.98 * pow(1.0 - min(cosV + rough, 1.0), 5.0);
  // reflection
  vec3 R = reflect(-V, n); R.y = abs(R.y);
  vec3 refl = skyLUT(normalize(R + vec3(0.0, 0.06, 0.0)));
  if (uHasRefl > 0.5) {
    vec4 rc = uReflMat * vec4(vW + vec3(n.x, 0.0, n.z) * min(dist * 0.28, 22.0), 1.0);
    vec2 ruv = clamp(rc.xy / rc.w, 0.002, 0.998), q = vec2(0.0, 0.004 + 0.010 * gust);
    if (rc.w > 0.0) refl = (texture2D(uRefl, ruv).rgb * 2.0 + texture2D(uRefl, clamp(ruv + q, 0.002, 0.998)).rgb + texture2D(uRefl, clamp(ruv - q, 0.002, 0.998)).rgb) * 0.25;      // drawn out upright, as ripples do
  }
  // what is below: the lit bed, then milky glacial water, darker the deeper
  float sunVis = aux.r * cloudShadow(vW);
  vec3 light = uSunCol * max(uSunDir.y, 0.0) * sunVis + uAmbSky;
  float path = depth / max(V.y, 0.25), shallow = exp(-depth * 0.10);
  float cz = wave(p / 5.0 + g * 0.25 + uTime * 0.05).z, caust = 0.80 + 0.9 * pow(1.0 - abs(cz), 4.0) * sunVis * shallow;
  vec3 bed = vec3(0.34, 0.33, 0.27) * (0.65 + 0.5 * vsmooth(vW.xz / 2.3)) * caust;
  vec3 milk = mix(vec3(0.006, 0.062, 0.076), vec3(0.030, 0.185, 0.180), shallow);
  milk += vec3(0.010, 0.085, 0.075) * clamp(0.5 * c.z + 0.6 * b.z, 0.0, 1.0) * pow(1.0 - cosV, 2.0) * gust;                                  // light through the crests
  vec3 body = bed * exp(-path * vec3(0.46, 0.13, 0.12)) + milk * (1.0 - exp(-path * 0.22));
  vec3 col = mix(body * light, refl, fres);
  // the path of the sun: sharp sparks near by, a broad shimmer far off
  float sh = max(dot(normalize(V + uSunDir), n), 0.0), e = mix(900.0, 90.0, smoothstep(20.0, 1200.0, dist));
  col += uSunCol * pow(sh, e) * mix(26.0, 2.2, smoothstep(20.0, 1200.0, dist)) * sunVis * (1.0 - uWx.x);
  // foam at the shore and in the jet wash
  float fn = 0.5 + 0.5 * wave(p / 3.1 + uTime * 0.04).z;
  float lap = 0.18 * sin(uTime * 0.9 + 6.0 * vsmooth(p / 14.0));
  float foam = (1.0 - smoothstep(0.0, 0.5, depth + lap + 0.35 * (fn - 0.5))) * 0.6 * smoothstep(0.35, 0.6, fn);
  foam = max(foam, clamp(uWash.w * exp(-wr / (uWash.z * 0.6 + 0.5)) * (0.3 + 1.2 * fn) * 1.3, 0.0, 1.0));
  col = mix(col, vec3(0.80) * light, foam);
  gl_FragColor = vec4(applyFog(col, vW), 1.0);
}`;

const RIVER_FRAG = /* glsl */`
precision highp float;
${GLSL_COMMON}
uniform sampler2D uAux, uWaves; uniform vec4 uWorld;
varying vec3 vW; varying vec2 vUv; varying float vSlope, vK;
void main() {
  if (vW.y < uClipY) discard;
  vec2 uv = (vW.xz + uWorld.x) / (2.0 * uWorld.x);
  vec4 aux = texture2D(uAux, uv);
  // the pattern runs downstream: two copies half a period apart, so that it never stretches where the water speeds up
  float speed = 0.35 + 2.2 * min(vSlope, 0.9);
  vec2 f = vec2(vUv.x * 0.42 + 0.05 * sin(vUv.y * 0.9), vUv.y * 0.16);
  vec3 w1 = texture2D(uWaves, f - vec2(0.0, uTime * 0.13 * speed)).xyz * 2.0 - 1.0, w2 = texture2D(uWaves, f * 2.7 + vec2(0.3, -uTime * 0.31 * speed)).xyz * 2.0 - 1.0;
  float mid = 1.0 - abs(vUv.x - 0.5) * 2.0;                      // 0 at the banks .. 1 in the current
  vec3 V = normalize(cameraPosition - vW);
  vec3 n = normalize(vec3((w1.x + w2.x) * 0.22, 1.0, (w1.y + w2.y) * 0.22));
  float fres = 0.03 + 0.97 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
  float sunVis = aux.r * cloudShadow(vW);
  vec3 light = uSunCol * max(uSunDir.y, 0.0) * sunVis + uAmbSky;
  vec3 R = reflect(-V, n); R.y = abs(R.y);
  vec3 deep = mix(vec3(0.20, 0.23, 0.19), vec3(0.030, 0.130, 0.130), smoothstep(0.05, 0.6, mid));      // stones through the shallows, milk-green in the middle
  vec3 col = mix(deep * light, skyLUT(R), fres * 0.85);
  // white water: threads of it on the riffles, all of it where the river falls
  float fz = 0.5 + 0.30 * w1.z + 0.28 * w2.z, rough = smoothstep(0.012, 0.30, vSlope);
  float white = smoothstep(0.86 - 0.62 * rough, 1.12 - 0.50 * rough, fz) * (0.35 + 0.65 * rough);
  white = max(white, smoothstep(0.45, 0.9, vSlope) * (0.70 + 0.30 * vnoise(vec2(vUv.x * 14.0, vUv.y * 0.5 - uTime * 2.4))));     // where it falls, it is all white, in streaks
  col = mix(col, vec3(0.66) * light, clamp(white, 0.0, 1.0) * 0.85);
  col += uSunCol * pow(max(dot(normalize(V + uSunDir), n), 0.0), 260.0) * 5.0 * sunVis * (1.0 - uWx.x);
  float a = smoothstep(0.0, 0.22, vUv.x) * smoothstep(1.0, 0.78, vUv.x);
  gl_FragColor = vec4(applyFog(col, vW), a * vK * (0.72 + 0.28 * smoothstep(0.1, 0.5, mid)));
}`;

// the spray that hangs where the water falls
const MIST_VERT = /* glsl */`
uniform float uTime, uPx; attribute vec4 aSeed; varying vec3 vW; varying float vA;
void main() {
  float t = fract(uTime * (0.10 + 0.08 * aSeed.x) + aSeed.y), h = aSeed.w;
  vec3 p = position + vec3((aSeed.z - 0.5) * (2.0 + 9.0 * t), t * (0.35 + 0.5 * aSeed.x) * h, (aSeed.x - 0.5) * (2.0 + 9.0 * t));
  vW = p; vA = smoothstep(0.0, 0.12, t) * (1.0 - t) * (1.0 - t);
  vec4 mv = viewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = min(380.0, uPx * (3.0 + (5.0 + 0.5 * h) * t) / max(1.0, -mv.z));
}`;
const MIST_FRAG = /* glsl */`
precision highp float;
${GLSL_COMMON}
varying vec3 vW; varying float vA;
void main() {
  if (vW.y < uClipY) discard;
  float d = length(gl_PointCoord - 0.5) * 2.0, k = (1.0 - smoothstep(0.2, 1.0, d)) * vA * 0.3;
  if (k < 0.004) discard;
  vec3 col = vec3(0.9, 0.93, 0.96) * (uSunCol * max(uSunDir.y, 0.0) * 0.5 * cloudShadow(vW) + uAmbSky * 1.3);
  gl_FragColor = vec4(applyFog(col, vW), k);
}`;

export function buildWater(scene, renderer) {
  const rt = new THREE.WebGLRenderTarget(1024, 576, { type: THREE.HalfFloatType, depthBuffer: true });
  water.rt = rt; water.cam = new THREE.PerspectiveCamera();
  const uWaves = { value: waveTexture() };
  T.meta.lakes.forEach((L, i) => {
    const g = new THREE.PlaneGeometry(L.x1 - L.x0, L.z1 - L.z0, 1, 1); g.rotateX(-Math.PI / 2);
    g.translate((L.x0 + L.x1) / 2, L.level, (L.z0 + L.z1) / 2);
    const mat = new THREE.ShaderMaterial({
      uniforms: { ...U, uWaves, uRefl: { value: rt.texture }, uReflMat: { value: water.reflMat }, uLevel: { value: L.level }, uOut: { value: new THREE.Vector4(...(L.out || [0, 0, 0, 0])) }, uHasRefl: { value: i === 0 ? 1 : 0 }, uWash: { value: water.wash } },
      vertexShader: 'varying vec3 vW; void main(){ vW = position; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }',
      fragmentShader: LAKE_FRAG,
    });
    const m = new THREE.Mesh(g, mat); m.matrixAutoUpdate = false; m.userData.isWater = true; m.renderOrder = 450; g.computeBoundingBox(); m.userData.box = g.boundingBox.clone().expandByScalar(2);
    scene.add(m); water.lakes.push(m);
  });
  water.level = T.meta.lakes[0].level;
  // rivers
  const rmat = new THREE.ShaderMaterial({
    uniforms: { ...U, uWaves }, transparent: true, depthWrite: false,
    vertexShader: 'attribute float aSlope, aK; varying vec3 vW; varying vec2 vUv; varying float vSlope, vK; void main(){ vW = position; vUv = uv; vSlope = aSlope; vK = aK; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }',
    fragmentShader: RIVER_FRAG,
  });
  const sst = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  // lift: how far above its level the water is drawn. shape(s, len): [width 0..1, opacity 0..1] at s metres from the start
  const ribbon = (P, width, lift, shape) => {
    const n = P.length, pos = new Float32Array(n * 6), uv = new Float32Array(n * 4), sl = new Float32Array(n * 2), ak = new Float32Array(n * 2), idx = [], S = [0];
    for (let i = 1; i < n; i++) S.push(S[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][2] - P[i - 1][2]));
    for (let i = 0; i < n; i++) {
      const a = P[Math.max(0, i - 1)], b = P[Math.min(n - 1, i + 1)], p = P[i], [ws, al] = shape(S[i], S[n - 1]);
      const tx = b[0] - a[0], tz = b[2] - a[2], l = Math.hypot(tx, tz) || 1, w = (width / 2 + 1.0) * ws;
      pos.set([p[0] - tz / l * w, p[1] + lift, p[2] + tx / l * w, p[0] + tz / l * w, p[1] + lift, p[2] - tx / l * w], i * 6);
      uv.set([0, S[i] / width, 1, S[i] / width], i * 4);
      { const A = P[Math.max(0, i - 4)], B = P[Math.min(n - 1, i + 4)], far = Math.max(0, (A[1] - B[1]) / (Math.hypot(B[0] - A[0], B[2] - A[2]) || 1)), here = Math.max(0, (a[1] - b[1]) / l); sl[i * 2] = sl[i * 2 + 1] = here > 0.45 ? here : far; }   // (the fall of a longer reach: every step of 6 m its own colour made stripes)
      ak[i * 2] = ak[i * 2 + 1] = al;
      if (i < n - 1) idx.push(i * 2, i * 2 + 2, i * 2 + 1, i * 2 + 1, i * 2 + 2, i * 2 + 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); g.setAttribute('aSlope', new THREE.BufferAttribute(sl, 1)); g.setAttribute('aK', new THREE.BufferAttribute(ak, 1));
    g.setIndex(idx);
    const m = new THREE.Mesh(g, rmat); m.matrixAutoUpdate = false; m.renderOrder = 2; m.material.side = THREE.DoubleSide; m.userData.isWater = true;
    scene.add(m); return m;
  };
  // a river comes out of a lake and goes into one without an edge; a spring begins as a trickle; a stream melts into the river it joins
  for (const r of T.meta.rivers) ribbon(r.pts, r.width, 0.12, (s, len) => {
    let w = 1, a = 1;
    if (r.from === 'spring') { w = 0.25 + 0.75 * sst(0, 45, s); a = sst(0, 4, s); }
    if (r.from === 'lake') a = sst(0, 26, s);
    if (r.to === 'lake') a *= sst(0, 30, len - s);
    if (r.to === 'river') a *= sst(0, 14, len - s);
    return [w, a];
  });
  // beyond the map the river goes on, up the valley and down it, until the haze takes it
  (T.meta.far || []).forEach((r, k) => ribbon(r.pts, r.width, 0, (s, len) => [1, sst(0, 2500, k ? len - s : s)]));
  // spray at the falls
  const F = T.meta.falls || [];
  if (F.length) {
    const pos = [], seed = [];
    let q = 7; const rnd = () => { q = (q * 16807) % 2147483647; return q / 2147483647; };
    for (const f of F) {
      const h = f.top - f.foot, n = Math.round(Math.min(90, 14 + h * 1.6));
      for (let i = 0; i < n; i++) { const u = rnd(), side = (rnd() - 0.5) * (f.width + 2); pos.push(f.x - f.dz * side + f.dx * (rnd() * 6 - 1), f.foot + 0.3 + (h > 30 ? rnd() * rnd() * h * 0.5 : 0), f.z + f.dx * side + f.dz * (rnd() * 6 - 1)); seed.push(u, rnd(), rnd(), Math.min(h, 40)); }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('aSeed', new THREE.Float32BufferAttribute(seed, 4));
    const mat = new THREE.ShaderMaterial({ uniforms: { ...U, uPx: { value: 900 } }, vertexShader: MIST_VERT, fragmentShader: MIST_FRAG, transparent: true, depthWrite: false });
    const m = new THREE.Points(g, mat); m.frustumCulled = false; m.matrixAutoUpdate = false; m.renderOrder = 3; m.userData.isWater = true;
    m.onBeforeRender = (rd, sc, cam) => { mat.uniforms.uPx.value = rd.getDrawingBufferSize(_v2).y * 0.5 * cam.projectionMatrix.elements[5]; };
    scene.add(m); water.mist = m;
  }
  return water;
}

const _v2 = new THREE.Vector2();
const _n = new THREE.Vector3(0, 1, 0), _p = new THREE.Vector3(), _t = new THREE.Vector3(), _up = new THREE.Vector3(), _q = new THREE.Vector3();
const BIAS = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
const clipPlane = new THREE.Plane(), _fr = new THREE.Frustum(), _fm = new THREE.Matrix4();
// Render the mirrored scene for the main lake. `hide` objects are skipped (the water itself, fx).
export function renderReflection(renderer, scene, cam, hide, before) {
  const L = water.level;
  const lake = water.lakes[0];
  // skip when the lake cannot be seen or the camera is far above
  _fr.setFromProjectionMatrix(_fm.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
  if (cam.position.y < L + 0.3 || cam.position.y > L + 1500 || !_fr.intersectsBox(lake.userData.box) || lake.userData.box.distanceToPoint(cam.position) > 5000) { lake.material.uniforms.uHasRefl.value = 0; return false; }
  lake.material.uniforms.uHasRefl.value = 1;
  const v = water.cam;
  _p.copy(cam.position); _p.y = 2 * L - _p.y;
  cam.getWorldDirection(_t); _q.copy(cam.position).add(_t); _q.y = 2 * L - _q.y;
  _up.set(0, 1, 0).applyQuaternion(cam.quaternion); _up.y = -_up.y;
  v.position.copy(_p); v.up.copy(_up); v.lookAt(_q);
  v.fov = cam.fov; v.aspect = cam.aspect; v.near = cam.near; v.far = cam.far; v.updateProjectionMatrix(); v.updateMatrixWorld();
  water.reflMat.copy(BIAS).multiply(v.projectionMatrix).multiply(v.matrixWorldInverse);
  for (const o of hide) { o.userData._v = o.visible; o.visible = false; }
  for (const m of water.lakes) m.visible = false;
  U.uClipY.value = L - 0.4;
  clipPlane.set(_n, -(L - 0.4));
  renderer.clippingPlanes = [clipPlane];
  if (before) before(v, water.rt.width, water.rt.height);
  const old = renderer.getRenderTarget(), sh = renderer.shadowMap.autoUpdate;
  renderer.shadowMap.autoUpdate = false;
  renderer.setRenderTarget(water.rt); renderer.clear(); renderer.render(scene, v);
  renderer.setRenderTarget(old);
  renderer.shadowMap.autoUpdate = sh;
  renderer.clippingPlanes = [];
  U.uClipY.value = -1e9;
  for (const o of hide) o.visible = o.userData._v;
  for (const m of water.lakes) m.visible = true;
  return true;
}
