// Sun, sky and air. A single-scattering atmosphere (Rayleigh + Mie + ozone) is ray-marched on
// the CPU into a small sky table whenever the time of day changes; every shader in the game
// reads its sky colour, its haze colour and its ambient light from that one table, so distant
// mountains fade into exactly the sky that is behind them.
import * as THREE from '../../lib/three.module.min.js';

export const TIMES = {
  morning: { name: 'בוקר', az: 0.35, el: 0.33, cloud: 0.40, haze: 1.25 },
  noon: { name: 'צהריים', az: 1.45, el: 1.0, cloud: 0.5, haze: 0.8 },
  afternoon: { name: 'אחר הצהריים', az: 2.75, el: 0.52, cloud: 0.46, haze: 1.0 },
  golden: { name: 'שעת הזהב', az: 2.95, el: 0.2, cloud: 0.46, haze: 1.2 },
  dusk: { name: 'דמדומים', az: 3.05, el: 0.06, cloud: 0.55, haze: 1.5 },
  night: { name: 'לילה', az: 2.35, el: 0.52, cloud: 0.36, haze: 0.8, night: 1 },        // a full moon where the sun would be: the same light, a small part of it, and blue
};

// Weather. "ov" is how overcast it is; under an overcast the sky table turns to an even grey
// (and with it the haze, the ambient light and every reflection), the sun all but goes, and the
// air thickens. Rain wets the ground; snow covers it down to the valley floor.
export const WEATHER = {
  clear: { ov: 0, cloud: 0, sun: 1, sky: 1, fog: 1, fog2: 4e-5, wet: 0, snow: 0 },
  rain: { ov: 1, cloud: 0.98, sun: 0.07, sky: 0.62, fog: 26, fog2: 4.6e-4, wet: 1, snow: 0 },
  snow: { ov: 1, cloud: 0.98, sun: 0.12, sky: 1.0, fog: 40, fog2: 6.0e-4, wet: 0, snow: 1 },
};

// uniforms shared (by reference) between all custom materials
export const U = {
  uSunDir: { value: new THREE.Vector3(0, 1, 0) },
  uSunCol: { value: new THREE.Color(1, 1, 1) },
  uAmbSky: { value: new THREE.Color(0.3, 0.4, 0.6) },
  uAmbGnd: { value: new THREE.Color(0.1, 0.1, 0.08) },
  uSkyLUT: { value: null },
  uFog: { value: new THREE.Vector4(2.2e-5, 1 / 1500, 900, 1) },   // density at base height, falloff 1/m, base height, haze brightness
  uTime: { value: 0 },
  uNoise: { value: null },
  uHeight: { value: null }, uNormal: { value: null }, uAux: { value: null },
  uWorld: { value: new THREE.Vector4(6144, 12, 1025, 0) },         // half size, cell, grid n
  uShadowMap: { value: null }, uShadowMat: { value: new THREE.Matrix4() }, uShadowOn: { value: 0 },
  uCloud: { value: new THREE.Vector4(0.46, 4300, 0, 0) },          // coverage, altitude
  uClipY: { value: -1e9 },
  uHole: { value: new THREE.Vector4(0, 0, 0, 0) },                 // the shaft on the island: x, z, radius (nothing of the ground or the water is drawn inside it)
  uSunAz: { value: 0 },
  uWx: { value: new THREE.Vector4(0, 0, 0, 0) },                   // overcast, wet ground, snow cover, night
  uNoise3: { value: null },                                        // the inside of the clouds (render/clouds.js)
  uCloudTex: { value: null }, uCloudRes: { value: new THREE.Vector3(1, 1, 0) },     // the clouds as drawn for this view; width, height of the picture being drawn, 1 when there are any
  uShadowPx: { value: 1 / 2048 },
};

const RE = 6360e3, RA = 6460e3, HR = 8000, HM = 1200;
const BR = [5.8e-6, 13.5e-6, 33.1e-6], BM = 21e-6, BO = [0.65e-6, 1.88e-6, 0.085e-6];
function rayOut(o, d, R) {
  const b = o[0] * d[0] + o[1] * d[1] + o[2] * d[2], c = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - R * R, disc = b * b - c;
  return disc < 0 ? -1 : -b + Math.sqrt(disc);
}
function optDepth(o, d, n = 6) {
  const L = rayOut(o, d, RA), ds = L / n;
  let r = 0, m = 0, oz = 0;
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) * ds, h = Math.hypot(o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t) - RE;
    if (h < -100) return [1e9, 1e9, 1e9];
    r += Math.exp(-h / HR) * ds; m += Math.exp(-h / HM) * ds; oz += Math.max(0, 1 - Math.abs(h - 25000) / 15000) * ds;
  }
  return [r, m, oz];
}
// radiance arriving at height h0 from direction d, sun direction s
function scatter(d, s, h0, mieScale) {
  const o = [0, RE + h0, 0];
  let L = rayOut(o, d, RA);
  // stop at the ground
  const b = o[1] * d[1], c = o[1] * o[1] - RE * RE, disc = b * b - c;
  if (disc > 0 && -b - Math.sqrt(disc) > 0) L = -b - Math.sqrt(disc);
  const N = 14, ds = L / N, mu = d[0] * s[0] + d[1] * s[1] + d[2] * s[2];
  const pr = 3 / (16 * Math.PI) * (1 + mu * mu), g = 0.78;
  const pm = 3 / (8 * Math.PI) * ((1 - g * g) * (1 + mu * mu)) / ((2 + g * g) * Math.pow(1 + g * g - 2 * g * mu, 1.5));
  const out = [0, 0, 0];
  let dr = 0, dm = 0, doz = 0;
  for (let i = 0; i < N; i++) {
    const t = (i + 0.5) * ds, p = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    const h = Math.hypot(p[0], p[1], p[2]) - RE;
    const er = Math.exp(-h / HR) * ds, em = Math.exp(-h / HM) * ds * mieScale;
    dr += er; dm += em; doz += Math.max(0, 1 - Math.abs(h - 25000) / 15000) * ds;
    const [sr, sm, so] = optDepth(p, s);
    if (sr > 1e8) continue;
    for (let k = 0; k < 3; k++) {
      const tau = BR[k] * (dr + sr) + 1.1 * BM * (dm + sm * mieScale) + BO[k] * (doz + so);
      out[k] += Math.exp(-tau) * (er * BR[k] * pr + em * BM * pm);
    }
  }
  return out;
}
export function sunTransmittance(s, h0, mieScale) {
  const [r, m, o] = optDepth([0, RE + h0, 0], s, 12);
  return [0, 1, 2].map((k) => Math.exp(-(BR[k] * r + 1.1 * BM * m * mieScale + BO[k] * o)));
}

const LW = 96, LH = 48, SUN_I = 22;
export const lutV = (el) => Math.sqrt(Math.min(1, Math.max(0, (el + 0.12) / (Math.PI / 2 + 0.12))));
let lutData = null;

export function setTime(key, renderer, wx = WEATHER.clear) {
  const t = TIMES[key];
  const s = [Math.cos(t.el) * Math.cos(t.az), Math.sin(t.el), Math.cos(t.el) * Math.sin(t.az)];
  U.uSunDir.value.set(s[0], s[1], s[2]); U.uSunAz.value = t.az;
  const f32 = new Float32Array(LW * LH * 4);
  // table: u = azimuth from the sun (0..pi), v = elevation (denser near the horizon)
  for (let j = 0; j < LH; j++) {
    const v = (j + 0.5) / LH, el = v * v * (Math.PI / 2 + 0.12) - 0.12;
    for (let i = 0; i < LW; i++) {
      const az = (i + 0.5) / LW * Math.PI;
      const d = [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)];
      const c = scatter(d, [Math.cos(t.el), Math.sin(t.el), 0], 1400, t.haze);
      const k = (j * LW + i) * 4;
      f32[k] = c[0] * SUN_I; f32[k + 1] = c[1] * SUN_I; f32[k + 2] = c[2] * SUN_I; f32[k + 3] = 1;
    }
  }
  // The last few degrees over the horizon are looked at through a hundred kilometres of air, and in this
  // simple model they turn mustard. Real ones are filled with the light of the whole sky: take the colour
  // from a little higher up, all the more when the sun is high.
  { const j1 = Math.floor(lutV(0.10) * LH), keep = Math.max(0.12, 0.85 - t.el * 2.2);
    for (let j = 0; j < j1; j++) for (let i = 0; i < LW; i++) { const q = (j * LW + i) * 4, r = (j1 * LW + i) * 4, k = (1 - keep) * Math.min(1, (j1 - j) / 4); for (let c = 0; c < 3; c++) f32[q + c] += (f32[r + c] * 1.02 - f32[q + c]) * k; } }
  if (wx.ov > 0) {
    // overcast: the light of the whole sky, spread evenly, a little brighter overhead
    let M = 0, n = 0;
    for (let j = Math.floor(LH * 0.3); j < LH; j++) for (let i = 0; i < LW; i += 2) { const q = (j * LW + i) * 4; M += 0.3 * f32[q] + 0.55 * f32[q + 1] + 0.15 * f32[q + 2]; n++; }
    M = M / n * wx.sky;
    for (let j = 0; j < LH; j++) {
      const g = M * (0.72 + 0.5 * (j + 0.5) / LH);
      for (let i = 0; i < LW; i++) { const q = (j * LW + i) * 4; f32[q] += (g * 0.93 - f32[q]) * wx.ov; f32[q + 1] += (g * 0.97 - f32[q + 1]) * wx.ov; f32[q + 2] += (g * 1.04 - f32[q + 2]) * wx.ov; }
    }
  }
  if (t.night) for (let q = 0; q < f32.length; q += 4) { const m = 0.3 * f32[q] + 0.55 * f32[q + 1] + 0.15 * f32[q + 2]; f32[q] = (0.4 * f32[q] + m * 0.42) * 0.042; f32[q + 1] = (0.4 * f32[q + 1] + m * 0.56) * 0.042; f32[q + 2] = (0.4 * f32[q + 2] + m * 0.88) * 0.042; }
  lutData = f32;
  const half = new Uint16Array(f32.length);
  for (let i = 0; i < f32.length; i++) half[i] = THREE.DataUtils.toHalfFloat(Math.min(f32[i], 60000));
  if (U.uSkyLUT.value) U.uSkyLUT.value.dispose();
  const tex = new THREE.DataTexture(half, LW, LH, THREE.RGBAFormat, THREE.HalfFloatType);
  tex.minFilter = tex.magFilter = THREE.LinearFilter; tex.wrapS = THREE.MirroredRepeatWrapping; tex.wrapT = THREE.ClampToEdgeWrapping; tex.needsUpdate = true;
  U.uSkyLUT.value = tex;
  // direct sun
  const tr = sunTransmittance(s, 1400, t.haze);
  const k = SUN_I * 0.115 * wx.sun;
  U.uSunCol.value.setRGB(tr[0] * k * 1.30, tr[1] * k * 1.20, tr[2] * k * 1.08);      // (a stronger, warmer sun against blue shade: the light of a clear mountain day)
  if (t.night) U.uSunCol.value.setRGB(0.150 * k * 0.62, 0.150 * k * 0.80, 0.150 * k * 1.12);
  // ambient: mean of the upper sky, a little bounce from below
  const amb = [0, 0, 0]; let n = 0;
  for (let j = Math.floor(LH * 0.35); j < LH; j++) for (let i = 0; i < LW; i += 4) { const q = (j * LW + i) * 4; amb[0] += f32[q]; amb[1] += f32[q + 1]; amb[2] += f32[q + 2]; n++; }
  const ak = 2.8 / n;
  // shade is lit by blue sky but also by clouds and bright slopes: pull the ambient towards neutral
  const am = (amb[0] + amb[1] + amb[2]) / 3;
  for (let k = 0; k < 3; k++) amb[k] = amb[k] * 0.62 + am * 0.38;
  U.uAmbSky.value.setRGB(amb[0] * ak, amb[1] * ak, amb[2] * ak);
  const sc = U.uSunCol.value, up = Math.max(0.05, s[1]);
  U.uAmbGnd.value.setRGB(0.10 * sc.r * up + amb[0] * ak * 0.25, 0.10 * sc.g * up + amb[1] * ak * 0.25, 0.07 * sc.b * up + amb[2] * ak * 0.2);
  U.uCloud.value.x = Math.max(t.cloud, wx.cloud);
  // (in fair weather the air is thick enough to read distance by: a ridge 5 km away is clearly bluer than one at 1 km)
  U.uFog.value.set(wx.ov > 0 ? 2.0e-5 * t.haze * wx.fog : 3.7e-5 * t.haze, wx.ov > 0 ? 1 / 5000 : 1 / 1500, 900, 1);
  U.uWx.value.set(wx.ov, wx.wet, wx.snow, t.night || 0);
  return { sun: s, key, night: t.night || 0 };
}
// sky radiance looked up on the CPU (for lights, fog of built-in materials)
export function skyColor(az, el) {
  const u = Math.abs(((az - U.uSunAz.value + Math.PI * 3) % (2 * Math.PI)) - Math.PI) / Math.PI;
  const i = Math.min(LW - 1, Math.floor(u * LW)), j = Math.min(LH - 1, Math.floor(lutV(el) * LH)), k = (j * LW + i) * 4;
  return [lutData[k], lutData[k + 1], lutData[k + 2]];
}

export function makeNoiseTexture() {
  const N = 256, d = new Uint8Array(N * N * 4);
  let s = 1234567;
  const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < d.length; i++) d[i] = Math.floor(r() * 256);
  const tex = new THREE.DataTexture(d, N, N, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.minFilter = THREE.LinearMipmapLinearFilter; tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true; tex.needsUpdate = true;
  U.uNoise.value = tex;
  return tex;
}

// ---------------- shared GLSL ----------------
export const GLSL_COMMON = /* glsl */`
uniform vec3 uSunDir; uniform vec3 uSunCol; uniform vec3 uAmbSky; uniform vec3 uAmbGnd;
uniform sampler2D uSkyLUT; uniform sampler2D uNoise; uniform vec4 uFog; uniform float uTime; uniform vec4 uCloud;
uniform float uSunAz; uniform float uClipY; uniform vec4 uWx; uniform vec4 uHole;
const float PI = 3.14159265;
float vnoise(vec2 p) { return texture2D(uNoise, p / 256.0).r; }          // smooth value noise, period 256
vec4 vnoise4(vec2 p) { return texture2D(uNoise, p / 256.0); }
float vfine(vec2 p) { vec2 i = floor(p), f = p - i; return texture2D(uNoise, (i + f * f * (3.0 - 2.0 * f)) / 256.0).r; }                   // (and with the mip-maps, for a surface seen from any distance)
float fbm3(vec2 p) { return 0.57 * vfine(p) + 0.29 * vfine(p * 2.13 + 31.7) + 0.14 * vfine(p * 4.37 + 71.3); }
vec3 skyLUT(vec3 d) {
  float az = atan(d.z, d.x) - uSunAz;
  float u = abs(mod(az + PI, 2.0 * PI) - PI) / PI;
  float el = asin(clamp(d.y, -1.0, 1.0));
  float v = sqrt(clamp((el + 0.12) / (PI * 0.5 + 0.12), 0.0, 1.0));
  return texture2D(uSkyLUT, vec2(u, v)).rgb;
}
// cloud cover seen from the ground at world xz (also drives cloud shadows)
float vsmooth(vec2 p) { vec2 i = floor(p), f = p - i; return textureLod(uNoise, (i + f * f * (3.0 - 2.0 * f)) / 256.0, 0.0).r; }      // the same noise without the creases of linear blending
float fbmF(vec2 p) { return 0.52 * vfine(p) + 0.30 * vfine(mat2(1.7, 1.3, -1.3, 1.7) * p + 31.7) + 0.18 * vfine(mat2(3.1, -3.0, 3.0, 3.1) * p + 71.3); }
// (the same field gives the clouds their places in render/clouds.js, so every shadow lies under its cloud)
float cloudDensity(vec2 xz) {
  vec2 p = xz / 2100.0 + vec2(uTime * 0.0054, uTime * 0.0022);
  p += 0.35 * vec2(vsmooth(p * 1.7 + 31.0), vsmooth(p * 1.7 + 77.0));
  float n = 0.52 * vsmooth(p) + 0.30 * vsmooth(mat2(1.56, 1.42, -1.42, 1.56) * p + 11.0) + 0.18 * vsmooth(mat2(1.1, -4.6, 4.6, 1.1) * p + 5.0);      // (each octave turned: no rows, no squares)
  return smoothstep(1.0 - uCloud.x - 0.07, 1.0 - uCloud.x + 0.17, n);
}
float cloudShadow(vec3 wp) {
  vec2 xz = wp.xz + uSunDir.xz / max(uSunDir.y, 0.08) * (uCloud.y - wp.y);
  return 1.0 - 0.62 * cloudDensity(xz);
}
// aerial perspective: exponential height fog (closed form), blue-shifted extinction,
// in-scatter colour taken from the sky table near the horizon in the viewing direction
vec3 applyFog(vec3 col, vec3 wp) {
  vec3 d = wp - cameraPosition; float dist = length(d); vec3 dir = d / max(dist, 1e-3);
  float k = dir.y * uFog.y * dist;
  float od = uFog.x * exp(-(cameraPosition.y - uFog.z) * uFog.y) * dist * (abs(k) > 1e-3 ? (1.0 - exp(-k)) / k : 1.0);
  // (clean air takes the blue out of what is seen through it; a rain cloud takes all colours alike)
  vec3 T = exp(-od * mix(vec3(0.72, 1.0, 1.42), vec3(1.0), uWx.x));
  vec3 hz = skyLUT(normalize(vec3(dir.x, 0.035 + 0.25 * max(dir.y, 0.0), dir.z)));
  hz += uSunCol * 0.11 * pow(max(dot(dir, uSunDir), 0.0), 10.0) * (1.0 - uWx.x);        // haze between here and the sun shines
  return mix(hz * uFog.w, col, T);
}
`;
