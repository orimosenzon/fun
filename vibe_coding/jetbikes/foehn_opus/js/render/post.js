// Post-processing, hand written: HDR scene (MSAA) -> bloom pyramid -> composite with
// crepuscular rays, camera motion blur from the depth buffer, speed streaks, ACES tone
// mapping, colour grade, vignette and grain.
import * as THREE from '../../lib/three.module.min.js';

const FS_VERT = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';
const tri = new THREE.BufferGeometry();
tri.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
tri.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));

const DOWN = /* glsl */`
precision highp float; uniform sampler2D tSrc; uniform vec2 uTexel; uniform float uFirst; varying vec2 vUv;
void main() {
  vec3 a = texture2D(tSrc, vUv + uTexel * vec2(-1.0, -1.0)).rgb, b = texture2D(tSrc, vUv + uTexel * vec2(1.0, -1.0)).rgb;
  vec3 c = texture2D(tSrc, vUv + uTexel * vec2(-1.0, 1.0)).rgb, d = texture2D(tSrc, vUv + uTexel * vec2(1.0, 1.0)).rgb;
  vec3 e = texture2D(tSrc, vUv).rgb;
  vec3 s = (a + b + c + d) * 0.2 + e * 0.2;
  if (uFirst > 0.5) { s = min(s, vec3(40.0)); float l = dot(s, vec3(0.2126, 0.7152, 0.0722)); s *= smoothstep(0.9, 2.2, l); }   // only what is really bright
  gl_FragColor = vec4(s, 1.0);
}`;
const UP = /* glsl */`
precision highp float; uniform sampler2D tSrc, tAdd; uniform vec2 uTexel; varying vec2 vUv;
void main() {
  vec3 s = texture2D(tSrc, vUv + uTexel * vec2(-1.0, -1.0)).rgb + texture2D(tSrc, vUv + uTexel * vec2(1.0, -1.0)).rgb + texture2D(tSrc, vUv + uTexel * vec2(-1.0, 1.0)).rgb + texture2D(tSrc, vUv + uTexel * vec2(1.0, 1.0)).rgb;
  gl_FragColor = vec4(s * 0.25 + texture2D(tAdd, vUv).rgb, 1.0);
}`;
const COMP = /* glsl */`
precision highp float;
uniform sampler2D tScene, tDepth, tBloom, tBloomLo;
uniform mat4 uInvVP, uPrevVP; uniform vec3 uSunUV; uniform vec3 uSunCol; uniform vec2 uRes;
uniform float uBlur, uSpeed, uTime, uExposure, uFlash, uRays, uTone; uniform vec4 uJet; uniform vec3 uJetS;
varying vec2 vUv;
vec3 aces(vec3 x) { x *= 0.6; return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
// AgX (Troy Sobotka; the polynomial fit of Benjamin Wrensch): bright colours pale towards white the way
// film does it, where the older curve pushed the greens of the meadows and the lake to neon
vec3 agx(vec3 v) {
  v = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104) * v;
  v = clamp((log2(max(v, 1e-6)) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 a = v * v, b = a * a;
  v = 15.5 * b * a - 40.14 * b * v + 31.96 * b - 6.868 * a * v + 0.4298 * a + 0.1191 * v - 0.00232;
  float l = dot(v, vec3(0.2126, 0.7152, 0.0722)); v = pow(max(v, 0.0), vec3(1.34)); l = pow(max(l, 0.0), 1.34); v = l + (v - l) * 1.42;      // a little more bite
  v = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116) * v;
  return clamp(v, 0.0, 1.0);
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
  // hot air behind the nozzle: the picture swims along the jet (uJet: from, to on the screen; uJetS: width at both ends, strength)
  vec2 at = vUv;
  if (uJetS.z > 0.0) {
    vec2 k = vec2(uRes.x / uRes.y, 1.0), ab = (uJet.zw - uJet.xy) * k, ap = (vUv - uJet.xy) * k;
    float t = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0), w = mix(uJetS.x, uJetS.y, t), d = length(ap - ab * t) / w;
    float s = uJetS.z * exp(-d * d) * smoothstep(0.0, 0.08, t) * (1.0 - t);
    if (s > 0.002) { vec2 q = ap / w; at += s * w * 0.16 * vec2(sin(q.y * 5.0 + uTime * 37.0) + sin(q.x * 7.0 - uTime * 53.0), sin(q.x * 6.0 + uTime * 41.0) + sin(q.y * 8.0 - uTime * 47.0)) / k; }
  }
  float z = texture2D(tDepth, vUv).x;
  // camera motion blur: where was this point on screen a frame ago?
  vec4 wp = uInvVP * vec4(vUv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0); wp /= wp.w;
  vec4 pp = uPrevVP * vec4(wp.xyz, 1.0);
  vec2 vel = (vUv - (pp.xy / pp.w * 0.5 + 0.5)) * uBlur;
  float nearMask = smoothstep(0.970, 0.984, z);             // keep the bike itself sharp
  vel *= nearMask * step(0.0, pp.w);
  float vl = length(vel); if (vl > 0.006) vel *= 0.006 / vl;
  // radial speed streaks towards the edges
  vec2 c = vUv - 0.5;
  vel += c * dot(c, c) * uSpeed * 0.022 * nearMask;
  float j = hash(vUv * uRes + uTime) - 0.5;
  vec3 col = vec3(0.0);
  for (int i = 0; i < 7; i++) col += texture2D(tScene, at - vel * (float(i) + 0.5 * j) / 6.0).rgb;
  col /= 7.0;
  // bloom
  vec3 bloom = texture2D(tBloom, vUv).rgb;
  col += bloom * 0.05;
  // crepuscular rays: march the blurred bright sky towards the sun
  if (uSunUV.z > 0.0 && uRays > 0.0) {
    vec2 d = (uSunUV.xy - vUv);
    float fall = smoothstep(1.25, 0.1, length(d * vec2(uRes.x / uRes.y, 1.0)));
    vec3 rays = vec3(0.0); float w = 1.0;
    for (int i = 1; i <= 14; i++) { rays += texture2D(tBloomLo, vUv + d * (float(i) + j) / 15.0).rgb * w; w *= 0.93; }
    col += rays * 0.0045 * fall * uRays;
  }
  col = mix(col, vec3(4.0, 3.0, 2.0), uFlash);
  col *= uExposure * (uTone > 0.5 ? 1.34 : 1.0);
  col = uTone > 0.5 ? agx(col) : pow(aces(col), vec3(1.0 / 2.2));
  // grade: a touch of contrast, slightly lifted blue shadows
  col = mix(col, col * col * (3.0 - 2.0 * col), uTone > 0.5 ? 0.12 : 0.22);
  float l = dot(col, vec3(0.3, 0.59, 0.11));
  col = mix(vec3(l), col, 1.10);
  col += vec3(0.0, 0.004, 0.012) * (1.0 - l);
  col *= 1.0 - 0.24 * pow(dot(c, c) * 2.0, 1.6);
  col += (hash(vUv * uRes + uTime * 7.0) - 0.5) * 0.012;
  gl_FragColor = vec4(col, 1.0);
}`;

export class Post {
  constructor(renderer) {
    this.r = renderer; this.scene = new THREE.Scene(); this.cam = new THREE.Camera();
    this.quad = new THREE.Mesh(tri, null); this.quad.frustumCulled = false; this.scene.add(this.quad);
    const mk = (fs, uniforms) => new THREE.ShaderMaterial({ vertexShader: FS_VERT, fragmentShader: fs, uniforms, depthTest: false, depthWrite: false });
    this.mDown = mk(DOWN, { tSrc: { value: null }, uTexel: { value: new THREE.Vector2() }, uFirst: { value: 0 } });
    this.mUp = mk(UP, { tSrc: { value: null }, tAdd: { value: null }, uTexel: { value: new THREE.Vector2() } });
    this.mComp = mk(COMP, {
      tScene: { value: null }, tDepth: { value: null }, tBloom: { value: null }, tBloomLo: { value: null },
      uInvVP: { value: new THREE.Matrix4() }, uPrevVP: { value: new THREE.Matrix4() }, uSunUV: { value: new THREE.Vector3() }, uSunCol: { value: new THREE.Color() },
      uRes: { value: new THREE.Vector2() }, uBlur: { value: 1 }, uSpeed: { value: 0 }, uTime: { value: 0 }, uExposure: { value: 1 }, uFlash: { value: 0 }, uRays: { value: 1 }, uTone: { value: 1 }, uJet: { value: new THREE.Vector4() }, uJetS: { value: new THREE.Vector3() },
    });
    this.vp = new THREE.Matrix4(); this.prevVP = new THREE.Matrix4(); this.first = true;
    this.msaa = 4;
  }
  setSize(w, h) {
    this.w = w; this.h = h;
    if (this.main) { this.main.dispose(); this.main.depthTexture.dispose(); this.down.forEach((t) => t.dispose()); this.up.forEach((t) => t.dispose()); }
    const depth = new THREE.DepthTexture(w, h); depth.type = THREE.UnsignedIntType; depth.minFilter = depth.magFilter = THREE.NearestFilter;
    this.main = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, samples: this.msaa, depthTexture: depth, depthBuffer: true });
    this.main.texture.minFilter = this.main.texture.magFilter = THREE.LinearFilter;
    this.down = []; this.up = [];
    let bw = w, bh = h;
    for (let i = 0; i < 6; i++) {
      bw = Math.max(2, bw >> 1); bh = Math.max(2, bh >> 1);
      const o = { type: THREE.HalfFloatType, depthBuffer: false };
      this.down.push(new THREE.WebGLRenderTarget(bw, bh, o)); this.up.push(new THREE.WebGLRenderTarget(bw, bh, o));
    }
    this.mComp.uniforms.uRes.value.set(w, h);
  }
  pass(mat, target) { this.quad.material = mat; this.r.setRenderTarget(target); this.r.render(this.scene, this.cam); }
  // scene has been rendered into this.main by the caller
  finish(cam, sunDir, o) {
    const r = this.r;
    // bloom pyramid
    let src = this.main.texture, sw = this.w, sh = this.h;
    for (let i = 0; i < this.down.length; i++) {
      this.mDown.uniforms.tSrc.value = src; this.mDown.uniforms.uTexel.value.set(1 / sw, 1 / sh); this.mDown.uniforms.uFirst.value = i === 0 ? 1 : 0;
      this.pass(this.mDown, this.down[i]); src = this.down[i].texture; sw = this.down[i].width; sh = this.down[i].height;
    }
    let acc = this.down[this.down.length - 1].texture;
    for (let i = this.down.length - 2; i >= 0; i--) {
      this.mUp.uniforms.tSrc.value = acc; this.mUp.uniforms.tAdd.value = this.down[i].texture; this.mUp.uniforms.uTexel.value.set(0.5 / this.down[i + 1].width, 0.5 / this.down[i + 1].height);
      this.pass(this.mUp, this.up[i]); acc = this.up[i].texture;
    }
    // composite
    const u = this.mComp.uniforms;
    this.vp.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
    if (this.first) { this.prevVP.copy(this.vp); this.first = false; }
    u.uInvVP.value.copy(this.vp).invert(); u.uPrevVP.value.copy(this.prevVP);
    const s = new THREE.Vector3(sunDir[0], sunDir[1], sunDir[2]).multiplyScalar(1e5).add(cam.position).project(cam);
    const facing = new THREE.Vector3(sunDir[0], sunDir[1], sunDir[2]).dot(cam.getWorldDirection(new THREE.Vector3()));
    u.uSunUV.value.set(s.x * 0.5 + 0.5, s.y * 0.5 + 0.5, facing > 0.05 ? 1 : 0);
    u.tScene.value = this.main.texture; u.tDepth.value = this.main.depthTexture; u.tBloom.value = this.up[0].texture; u.tBloomLo.value = this.up[2].texture;
    u.uBlur.value = o.blur; u.uSpeed.value = o.speed; u.uTime.value = o.time % 100; u.uExposure.value = o.exposure; u.uFlash.value = o.flash || 0; u.uRays.value = o.rays;
    // the hot jet, from the nozzle (o.jet: from, to in the world, strength) to the screen
    const J = o.jet; u.uJetS.value.z = 0;
    if (J && J.s > 0.01) {
      const a = new THREE.Vector3(...J.a), b = new THREE.Vector3(...J.b), da = a.clone().applyMatrix4(cam.matrixWorldInverse).z, f = cam.projectionMatrix.elements[5] * 0.5;
      let db = b.clone().applyMatrix4(cam.matrixWorldInverse).z;
      if (da < -0.6) { if (db > -0.6) { b.lerpVectors(a, b, (da + 0.6) / (da - db)); db = -0.6; } a.project(cam); b.project(cam); u.uJet.value.set(a.x * 0.5 + 0.5, a.y * 0.5 + 0.5, b.x * 0.5 + 0.5, b.y * 0.5 + 0.5); u.uJetS.value.set(0.16 * f / -da, Math.min(0.5, J.w * f / -db), J.s); }
    }
    this.pass(this.mComp, null);
    this.prevVP.copy(this.vp);
  }
}
