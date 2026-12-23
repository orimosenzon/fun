// Spruce forest: ~150 000 instanced trees in the same 768 m chunks as the terrain.
// Close chunks draw a layered tree, far ones a single cone; beyond that the terrain's own
// forest shading takes over. Trees take the baked mountain shadow at their foot and sway.
import * as THREE from '../../lib/three.module.min.js';
import { U, GLSL_COMMON } from './env.js';
import { T } from '../sim/terrain.js';
import { S } from '../sim/scenery.js';

export const forest = { chunks: [] };

// A spruce is a trunk with skirts of drooping branches, one over the other. A skirt is a wide,
// ragged cone; its needles are a drawn texture (u: once round in a few branches, v: from the trunk
// to the tips) and what lies between them is cut away. tiers, sides: how many skirts, how many
// corners each. The single far cone keeps its whole surface.
function treeGeometry(tiers, sides) {
  const pos = [], nor = [], col = [], uvs = [], idx = [];
  if (tiers) {
    for (let t = 0; t < tiers; t++) {
      const k = t / (tiers - 1), y1 = 0.20 + 0.80 * Math.pow(k, 0.88), r = 0.205 * (1 - k * 0.90), y0 = y1 - (0.21 - 0.10 * k), base = pos.length / 3, turn = t * 2.4;
      for (let i = 0; i <= sides; i++) {
        const a = turn + i / sides * 6.283, c = Math.cos(a), s = Math.sin(a), odd = i % 2, rr = r * (odd ? 0.80 : 1.0), yy = y0 + (odd ? 0.022 : 0) * (1 - k);
        // top of the skirt, at the trunk, and its hem (normals of a round crown, not of the flat faces)
        pos.push(c * 0.004, y1, s * 0.004, c * rr, yy, s * rr); nor.push(c * 0.45, 0.89, s * 0.45, c * 0.86, 0.5, s * 0.86);
        col.push((0.40 + 0.35 * k), (0.86 + 0.24 * k)); uvs.push(i / sides * 3 + t * 0.37, 0, i / sides * 3 + t * 0.37, 1);
      }
      for (let i = 0; i < sides; i++) { const o = base + i * 2; idx.push(o, o + 2, o + 1, o + 1, o + 2, o + 3); }
    }
    const base = pos.length / 3;
    for (let i = 0; i < 5; i++) { const a = i / 5 * 6.283, c = Math.cos(a), s = Math.sin(a); pos.push(c * 0.018, 0, s * 0.018, c * 0.006, 0.8, s * 0.006); nor.push(c, 0, s, c, 0, s); col.push(-1, -1); uvs.push(0, 0, 0, 0); }
    for (let i = 0; i < 5; i++) { const a = base + i * 2, b = base + ((i + 1) % 5) * 2; idx.push(a, a + 1, b, b, a + 1, b + 1); }
  } else {
    for (let i = 0; i < 6; i++) { const a = i / 6 * 6.283, c = Math.cos(a), s = Math.sin(a); pos.push(c * 0.155, 0.08, s * 0.155); nor.push(c * 0.82, 0.57, s * 0.82); col.push(0.50); uvs.push(-1, -1); }
    pos.push(0, 1, 0); nor.push(0, 1, 0); col.push(0.95); uvs.push(-1, -1);
    for (let i = 0; i < 6; i++) idx.push(i, 6, (i + 1) % 6);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute('aShade', new THREE.Float32BufferAttribute(col, 1));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  return g;
}
// branches with needles, drawn once: alpha is what is there, red how much light it gets
function branchTexture() {
  const W = 512, H = 256, c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d'); let s = 9176; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  g.lineCap = 'round';
  const N = 15;
  const needles = (x, y, dx, len, lw, lum) => { g.strokeStyle = `rgb(${lum},${lum},${lum})`; g.lineWidth = lw; for (const o of [-W, 0, W]) { g.beginPath(); g.moveTo(x + o, y); g.lineTo(x + o + dx, y + len); g.stroke(); } };
  // the dense inside near the trunk
  g.fillStyle = 'rgb(84,84,84)'; g.fillRect(0, 0, W, H * 0.40);
  for (let pass = 0; pass < 2; pass++) for (let b = 0; b < N; b++) {
    const x0 = (b + 0.5 * pass + 0.5 * rnd()) * W / N, tip = H * (0.80 + 0.19 * rnd()), sway = (rnd() - 0.5) * 26;
    for (let k = 0; k < 74; k++) {
      const u = 0.12 + 0.88 * k / 74, x = x0 + sway * u, y = u * tip, wide = (1 - Math.pow(u, 3)) * 17 + 3, lum = Math.round((pass ? 135 : 95) + 80 * u * rnd() + 20 * rnd());
      for (const side of [-1, 1]) needles(x, y - 6, side * wide * (0.5 + 0.6 * rnd()), 7 + 11 * rnd(), 1.7, lum);
    }
    needles(x0, 0, sway, tip * 0.97, 2.4, 70);
  }
  const t = new THREE.CanvasTexture(c); t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.ClampToEdgeWrapping; t.anisotropy = 4; t.flipY = false; t.needsUpdate = true;
  return t;
}

const VERT = /* glsl */`
attribute vec4 iPos; attribute float iRnd; attribute float aShade;
uniform float uTime; uniform vec3 uSunDir;
varying vec3 vW; varying vec3 vN; varying float vShade; varying float vRnd; varying vec3 vBase; varying vec2 vT;
void main() {
  vT = uv + vec2(iRnd * 5.0, 0.0) * step(0.0, uv.x);
  float a = iRnd * 6.283, c = cos(a), s = sin(a);
  float hgt = iPos.w, wid = hgt * (0.85 + 0.5 * fract(iRnd * 7.3));
  vec3 p = vec3(position.x * c - position.z * s, position.y, position.x * s + position.z * c);
  p.xz *= wid; p.y *= hgt;
  // wind: the top sways
  float sway = position.y * position.y * hgt * 0.012;
  p.x += sin(uTime * 1.3 + iPos.x * 0.05 + iRnd * 6.0) * sway; p.z += cos(uTime * 1.1 + iPos.z * 0.05) * sway * 0.7;
  vec3 w = iPos.xyz + p;
  vW = w; vBase = iPos.xyz; vShade = aShade; vRnd = iRnd;
  vN = normalize(vec3(normal.x * c - normal.z * s, normal.y, normal.x * s + normal.z * c));
  gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.0);
}`;
const FRAG = /* glsl */`
precision highp float;
${GLSL_COMMON}
uniform sampler2D uAux, uBranch; uniform vec4 uWorld; uniform float uSoft;
varying vec3 vW; varying vec3 vN; varying float vShade; varying float vRnd; varying vec3 vBase; varying vec2 vT;
void main() {
  if (vW.y < uClipY) discard;
  float lum = 0.62, alpha = 1.0;
  if (vShade >= 0.0 && vT.x >= 0.0) {
    vec4 b = texture2D(uBranch, vT); float cut = 0.42;
    // (with multisampling the edge of the needles is a share of the samples of the pixel, not yes or no)
    alpha = uSoft > 0.5 ? clamp((b.a - cut) / max(fwidth(b.a), 0.05) + 0.5, 0.0, 1.0) : step(cut, b.a);
    if (alpha < 0.02) discard;
    lum = mix(0.62, b.r / max(b.a, 0.3), 0.85);
  }
  vec2 uv = (vBase.xz + uWorld.x) / (2.0 * uWorld.x);
  vec4 aux = texture2D(uAux, uv);
  vec3 col;
  if (vShade < 0.0) col = vec3(0.16, 0.11, 0.07);
  else {
    col = mix(vec3(0.044, 0.092, 0.048), vec3(0.092, 0.140, 0.054), fract(vRnd * 3.7)) * vShade * lum * 1.75;
    col = mix(col, vec3(0.16, 0.15, 0.04), step(0.93, fract(vRnd * 11.3)) * 0.7);        // the odd larch
  }
  float sunVis = aux.r * cloudShadow(vW);
  float ndl = dot(vN, uSunDir);
  // needles let light through: wrap the diffuse term, add a rim towards the sun
  float diff = clamp(ndl * 0.6 + 0.4, 0.0, 1.0);
  vec3 V = normalize(cameraPosition - vW);
  float back = pow(max(dot(-V, uSunDir), 0.0), 4.0) * 0.8 * lum;
  vec3 light = uSunCol * (diff + back) * sunVis + (mix(uAmbGnd, uAmbSky, vN.y * 0.5 + 0.5) * 0.5 + skyLUT(normalize(vN + vec3(0.0, 0.5, 0.0))) * 0.8) * (0.35 + 0.65 * abs(vShade)) * aux.g;
  col = mix(col, vec3(0.60, 0.64, 0.70), uWx.z * 0.62) * (1.0 - 0.2 * uWx.y);                  // snow on the branches, or wet needles
  gl_FragColor = vec4(applyFog(col * light, vW), alpha);
}`;

export function buildForest(scene) {
  const CHM = 64 * T.cell, nc = Math.round(2 * T.half / CHM);
  const lists = Array.from({ length: nc * nc }, () => []);
  for (let k = 0; k < S.count; k++) {
    const ci = Math.min(nc - 1, Math.floor((S.trees[k * 5] + T.half) / CHM)), cj = Math.min(nc - 1, Math.floor((S.trees[k * 5 + 2] + T.half) / CHM));
    lists[cj * nc + ci].push(k);
  }
  const gClose = treeGeometry(9, 10), gNear = treeGeometry(5, 8), gFar = treeGeometry(0, 0), uBranch = { value: branchTexture() }, uSoft = { value: 1 };
  const mat = new THREE.ShaderMaterial({ uniforms: { ...U, uBranch, uSoft }, vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide, alphaToCoverage: true });
  forest.mat = mat; forest.soft = (on) => { uSoft.value = on ? 1 : 0; mat.alphaToCoverage = on; };
  const depthMat = new THREE.ShaderMaterial({
    uniforms: { uTime: U.uTime, uSunDir: U.uSunDir, uBranch },
    vertexShader: VERT.replace('void main() {', 'varying float vDepthZ; void main() {'),
    fragmentShader: '#include <packing>\nuniform sampler2D uBranch; varying vec2 vT; varying float vShade;\nvoid main(){ if (vShade >= 0.0 && texture2D(uBranch, vT).a < 0.4) discard; gl_FragColor = packDepthToRGBA(gl_FragCoord.z); }', side: THREE.DoubleSide,
  });
  lists.forEach((list, c) => {
    if (!list.length) return;
    const ip = new Float32Array(list.length * 4), ir = new Float32Array(list.length);
    let y0 = 1e9, y1 = -1e9;
    list.forEach((k, i) => { ip[i * 4] = S.trees[k * 5]; ip[i * 4 + 1] = S.trees[k * 5 + 1]; ip[i * 4 + 2] = S.trees[k * 5 + 2]; ip[i * 4 + 3] = S.trees[k * 5 + 3]; ir[i] = S.trees[k * 5 + 4]; y0 = Math.min(y0, ip[i * 4 + 1]); y1 = Math.max(y1, ip[i * 4 + 1] + 30); });
    const cx = -T.half + ((c % nc) + 0.5) * CHM, cz = -T.half + (Math.floor(c / nc) + 0.5) * CHM;
    const mk = (base) => {
      const g = new THREE.InstancedBufferGeometry();
      g.index = base.index; g.attributes.position = base.attributes.position; g.attributes.normal = base.attributes.normal; g.attributes.aShade = base.attributes.aShade; g.attributes.uv = base.attributes.uv;
      g.setAttribute('iPos', new THREE.InstancedBufferAttribute(ip, 4)); g.setAttribute('iRnd', new THREE.InstancedBufferAttribute(ir, 1));
      g.instanceCount = list.length;
      g.boundingSphere = new THREE.Sphere(new THREE.Vector3(cx, (y0 + y1) / 2, cz), Math.hypot(CHM * 0.71, (y1 - y0) / 2));
      const m = new THREE.Mesh(g, mat); m.matrixAutoUpdate = false; m.visible = false;
      scene.add(m); return m;
    };
    const close = mk(gClose), near = mk(gNear), far = mk(gFar);
    for (const m of [close, near]) { m.castShadow = true; m.customDepthMaterial = depthMat; }
    forest.chunks.push({ close, near, far, cx, cz, cy: (y0 + y1) / 2, r: CHM * 0.5 });
  });
  return forest;
}

export function updateForest(cam, q = 1) {
  const p = cam.position;
  for (const ch of forest.chunks) {
    const d = Math.hypot(Math.max(0, Math.abs(p.x - ch.cx) - ch.r), Math.max(0, Math.abs(p.z - ch.cz) - ch.r), (p.y - ch.cy) * 0.6);
    ch.close.renderOrder = ch.near.renderOrder = ch.far.renderOrder = 1.5 + d / 64;
    ch.close.visible = q >= 0.8 && d < 130 * q;
    ch.near.visible = !ch.close.visible && d < 460 * q;
    ch.far.visible = !ch.close.visible && !ch.near.visible && d < 4200 * q;
  }
}
