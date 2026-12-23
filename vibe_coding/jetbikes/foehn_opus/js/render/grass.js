// Grass that stands up: a carpet of tufts that travels with the camera. Every tuft keeps its place
// in the world (the square wraps around the camera, like the rain of render/weather.js) and asks
// the maps of the terrain what grows there: nothing on rock, in the woods, in water, on gravel, on
// the landing pads or under snow. The blades take the colour of the turf they stand in, bend in
// gusts that can be seen crossing the meadow, and lie down flat under the jets of the bike.
import * as THREE from '../../lib/three.module.min.js';
import { U, GLSL_COMMON } from './env.js';
import { HEIGHT_GLSL, SHADOW_GLSL, TURF_GLSL } from './terrain.js';
import { SITES, SITE_GLSL, siteTex } from './siteMap.js';
import { T } from '../sim/terrain.js';
import { SITE } from '../sim/castleSite.js';

const N = 64000, R = 60, BLADES = 5;
export function buildGrass(scene) {
  let s = 77777; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  // one tuft: a few blades of two segments each. x: across the blade (-1..1), y: height 0..1, z: which blade
  const pos = [], idx = [];
  for (let b = 0; b < BLADES; b++) { const o = b * 5; pos.push(-1, 0, b, 1, 0, b, -0.7, 0.5, b, 0.7, 0.5, b, 0, 1, b); idx.push(o, o + 1, o + 2, o + 2, o + 1, o + 3, o + 2, o + 3, o + 4); }
  const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx);
  const seed = new Float32Array(N * 4); for (let i = 0; i < N * 4; i++) seed[i] = rnd();
  g.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seed, 4)); g.instanceCount = N;
  const pads = Object.values(T.meta.pads).map((p) => new THREE.Vector3(p[0], p[2], Math.min(p[3], 40) + 2)); pads.push(new THREE.Vector3(SITE.x, SITE.z, 330));
  const lakes = T.meta.lakes.map((L) => new THREE.Vector4(L.x0, L.z0, L.x1, L.z1)), levels = T.meta.lakes.map((L) => L.level);
  const mat = new THREE.ShaderMaterial({
    uniforms: { ...U, uPads: { value: pads }, uLakes: { value: lakes }, uLevels: { value: levels }, uGust: { value: new THREE.Vector3() }, uPress: { value: new THREE.Vector4() }, uR: { value: R }, uSite: siteTex, uSites: { value: SITES } },
    side: THREE.DoubleSide,
    vertexShader: /* glsl */`
      precision highp float;
      #include <packing>
      ${GLSL_COMMON}
      uniform sampler2D uHeight, uNormal, uAux, uShadowMap; uniform mat4 uShadowMat; uniform float uShadowOn, uShadowPx, uR; uniform vec4 uWorld, uPress; uniform vec3 uGust;
      uniform vec3 uPads[${pads.length}]; uniform vec4 uLakes[${lakes.length}]; uniform float uLevels[${lakes.length}];
      attribute vec4 aSeed; varying vec3 vCol, vW; varying float vY;
      ${HEIGHT_GLSL}
      ${SHADOW_GLSL}
      ${TURF_GLSL}
      ${SITE_GLSL}
      void main() {
        vec2 at = mod(aSeed.xy * 2.0 * uR - cameraPosition.xz, 2.0 * uR) - uR; float r = length(at); vec2 xz = at + cameraPosition.xz;
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0); vCol = vec3(0.0); vW = vec3(0.0); vY = 0.0;                  // (not here: outside the picture)
        if (r > uR) return;
        vec2 uv = (xz + uWorld.x) / (2.0 * uWorld.x) * (uWorld.z - 1.0) / uWorld.z + 0.5 / uWorld.z;
        vec3 n = textureLod(uNormal, uv, 1.0).xyz; n.xz = n.xz * 2.0 - 1.0; n = normalize(n);
        vec4 aux = textureLod(uAux, uv, 0.0); float h = groundH(xz);
        if (n.y < 0.85 || aux.b > 0.7 || aux.a > 0.3 || h > 2200.0) return;
        vec4 cp = projectionMatrix * viewMatrix * vec4(xz.x, h + 0.3, xz.y, 1.0);
        if (cp.w < -1.0 || abs(cp.x) > cp.w + 1.5 || abs(cp.y) > cp.w + 1.5) return;                          // behind the eye or beside the picture
        float nA = fbm3(xz / 310.0), nB = fbm3(xz / 41.0), nE = fbm3(xz / 900.0 + 40.0), alp = smoothstep(1500.0, 2150.0, h + (nA - 0.5) * 300.0);
        // how well it grows here
        float k = (1.0 - smoothstep(0.08, 0.15, 1.0 - n.y)) * (1.0 - smoothstep(0.25, 0.7, aux.b)) * (1.0 - smoothstep(0.08, 0.3, aux.a)) * (1.0 - smoothstep(1950.0, 2200.0, h)) * (1.0 - uWx.z);
        for (int i = 0; i < ${pads.length}; i++) k *= step(uPads[i].z, distance(xz, uPads[i].xy));
        for (int i = 0; i < ${lakes.length}; i++) { vec4 L = uLakes[i]; if (xz.x > L.x && xz.x < L.z && xz.y > L.y && xz.y < L.w) k *= smoothstep(1.6, 3.2, h - uLevels[i]); }
        { vec3 st = siteAt(xz, 0.0); k *= (1.0 - smoothstep(0.2, 0.5, st.r)) * (1.0 - smoothstep(0.3, 0.7, st.b)); }
        k *= 0.55 + 0.75 * vsmooth(xz / 7.0);
        if (k < 0.15 + 0.35 * aSeed.z) return;
        float tall = (0.24 + 0.34 * aSeed.w * aSeed.w + 0.24 * smoothstep(0.5, 0.8, vsmooth(xz / 23.0 + 9.0))) * k * (1.0 - 0.45 * alp) * (1.0 - smoothstep(0.6, 1.0, r / uR));
        float b = position.z, a = aSeed.z * 6.283 + b * 2.4, y = position.y;
        vec2 dir = vec2(cos(a), sin(a)); tall *= 0.7 + 0.5 * fract(aSeed.w * 13.0 + b * 0.37);
        // the wind: waves that run over the meadow, and a shiver
        vec2 wd = uGust.xy; float ws = length(wd);
        float wave = vsmooth(xz / 9.0 - wd * uTime * 0.11), bend = (0.10 + 0.035 * ws) * (0.35 + 1.3 * wave);
        vec2 lean = dir * (0.28 + 0.25 * fract(aSeed.z * 7.0 + b * 0.61)) + wd / max(ws, 0.1) * bend + dir.yx * 0.05 * sin(uTime * (5.0 + 3.0 * aSeed.w) + a);
        vec2 pd = xz - uPress.xy; float pr = length(pd), press = uPress.w * exp(-pr * pr / (uPress.z * uPress.z));
        lean += pd / max(pr, 0.2) * press * (1.7 + 0.5 * sin(uTime * 31.0 + aSeed.x * 40.0));
        vec2 base = xz + dir * 0.10 * fract(aSeed.x * 91.0 + b * 0.41);
        float w = 0.014 + 0.00055 * r;                                                                       // (wider far off, or it falls between the pixels)
        vec3 p = vec3(base.x, h - 0.02, base.y) + vec3(lean.x * y * y, y * (1.0 - 0.32 * min(dot(lean, lean), 2.0) * y), lean.y * y * y) * tall;
        p.xz += vec2(-dir.y, dir.x) * position.x * w * (1.0 - 0.3 * y);
        vW = p; vY = y;
        // light, once for the tuft
        float sun = aux.r * cloudShadow(p) * realShadow(vec3(xz.x, h + 0.25, xz.y));
        vec3 V = normalize(cameraPosition - p); float back = pow(max(dot(-V, uSunDir), 0.0), 3.0);
        vec3 light = uSunCol * (max(dot(n, uSunDir), 0.0) * 0.95 + back * y * 0.9) * sun + (mix(uAmbGnd, uAmbSky, 0.95) * 0.5 + skyLUT(normalize(n + vec3(0.0, 0.55, 0.0))) * 0.75) * aux.g;
        vec3 c = turfColor(nA, nB, nE, alp) * (0.75 + 0.5 * aSeed.w);
        c = mix(c, vec3(0.30, 0.27, 0.12), 0.35 * step(0.8, fract(aSeed.x * 53.0 + b * 0.23)) * y);              // a dry one here and there
        vCol = c * light * (0.50 + 0.95 * y) * (1.0 - 0.25 * uWx.y);
        gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
      }`,
    fragmentShader: /* glsl */`
      precision highp float;
      ${GLSL_COMMON}
      varying vec3 vCol, vW; varying float vY;
      void main() { gl_FragColor = vec4(applyFog(vCol, vW), 1.0); }`,
  });
  const m = new THREE.Mesh(g, mat); m.frustumCulled = false; m.matrixAutoUpdate = false; m.visible = false; scene.add(m);
  return {
    mesh: m,
    // agl: height of the camera over the ground. press: where the jets meet the ground (x, z, radius, strength)
    update(cam, q, agl, wind, press) {
      m.visible = q > 0 && agl < 55 && T.under === null && U.uWx.value.z < 0.5;
      if (!m.visible) return;
      g.instanceCount = Math.round(N * q); mat.uniforms.uR.value = R * (0.6 + 0.4 * q); mat.uniforms.uGust.value.set(wind[0], wind[2], 0); mat.uniforms.uPress.value.copy(press);
    },
  };
}
