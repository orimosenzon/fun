// בסיס הציור: רנדרר אחד לכל הדף, טעינת החומרים המצולמים, והקוד המשותף לכל השיידרים.
import * as THREE from '../../lib/three.module.min.js';
import { N } from '../map.js';
export { THREE };
export const M = { thatch: 0, tile: 1, tile2: 2, slate: 3, shingle: 4, mud: 5, plaster: 6, stone: 7, rubble: 8, ashlar: 9, sandb: 10, brick: 11, planks: 12, logs: 13, raw: 14, old: 15, corr: 16, concrete: 17, rust: 18, marble: 19, cobble: 20, asphalt: 21, grass: 22, grass2: 23, dry: 24, fertile: 25, forest: 26, sand: 27, rock: 28, scree: 29, snow: 30, gravel: 31, soil: 32, solid: 33, metal: 34, glass: 35, cloth: 36 };
const PHOTOS = 33, LAYERS = 37, TS = 512;
// חספוס ומתכתיות לכל שכבה
const ROUGH = [.95, .72, .75, .62, .85, .95, .92, .9, .92, .85, .9, .88, .82, .85, .7, .85, .5, .85, .6, .4, .8, .88, .96, .96, .97, .96, .97, .93, .9, .93, .7, .95, .97, .75, .34, .1, .95], METAL = { 16: .3, 18: .25, 34: .42 };
// בהירות ממוצעת רצויה לכל חומר, כדי שהגוון שניתן בקוד יהיה הגוון שרואים
const MEAN = [168, 138, 140, 128, 138, 176, 208, 176, 158, 200, 190, 128, 138, 136, 170, 126, 176, 196, 118, 218, 148, 118], FLAT = { 7: .22, 8: .15, 9: .5, 10: .2, 17: .5 };
export const SUN = new THREE.Vector3(-47, 56, 35).normalize();
export const A = { ready: false }; // כל מה שנטען
export const uni = { uFog: { value: null }, uTime: { value: 0 }, uNight: { value: 0 }, uGloom: { value: 0 }, tD: { value: null }, tN: { value: null }, uSunC: { value: new THREE.Color() }, uAmb: { value: new THREE.Color() } };
const img = u => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(Error('לא נטען ' + u)); i.src = u; });
export async function loadAll(progress = () => { }) {
  if (A.ready) return A; let done = 0; const total = PHOTOS * 2 + 5, tick = x => { progress(++done / total); return x; };
  const D = new Uint8Array(LAYERS * TS * TS * 4), Nn = new Uint8Array(LAYERS * TS * TS * 4), cv = document.createElement('canvas'); cv.width = cv.height = TS; const g = cv.getContext('2d', { willReadFrequently: true });
  const put = (dst, i, im) => { g.drawImage(im, 0, 0, TS, TS); const d = g.getImageData(0, 0, TS, TS).data; if (dst === D && MEAN[i]) { let s = 0, n = 0; for (let p = 0; p < d.length; p += 116) { s += d[p] * .3 + d[p + 1] * .55 + d[p + 2] * .15; n++; } const k = MEAN[i] / (s / n), q = Math.min(k, 1.9), f = FLAT[i] || 0; for (let p = 0; p < d.length; p++) if (p % 4 < 3) d[p] = Math.min(255, d[p] * q * (1 - f) + MEAN[i] * f * (p % 4 ? (p % 4 === 1 ? 1 : .93) : 1.05)); } dst.set(d, i * TS * TS * 4); };
  const jobs = []; for (let i = 0; i < PHOTOS; i++) { jobs.push(img(`assets/tex/${i}_d.webp`).then(x => { put(D, i, x); tick(); })); jobs.push(img(`assets/tex/${i}_n.webp`).then(x => { put(Nn, i, x); tick(); })); }
  // שכבות בלי צילום: אחיד, מתכת, זכוכית, אריג
  for (let i = PHOTOS; i < LAYERS; i++) for (let p = 0; p < TS * TS; p++) { const o = (i * TS * TS + p) * 4, x = p % TS, y = p / TS | 0; let v = 255; if (i === M.metal) v = 225 + ((Math.sin(x * .7) + Math.sin(y * 91.7 + x * .02)) * 10 | 0); if (i === M.cloth) v = 215 + ((x + y) % 8 < 4 ? 14 : -10) + (Math.sin(x * 12.9 + y * 78.2) * 10 | 0); D[o] = D[o + 1] = D[o + 2] = v; D[o + 3] = 255; Nn[o] = Nn[o + 1] = 128; Nn[o + 2] = 255; Nn[o + 3] = 255; }
  const tex = async (u, srgb) => { const t = new THREE.Texture(await img(u)); t.flipY = false; if (srgb) t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; t.premultiplyAlpha = false; t.needsUpdate = true; return tick(t); };
  const more = Promise.all([tex('assets/plants_c.webp', true), tex('assets/plants_l.webp'), tex('assets/plants_s.webp'), fetch('assets/plants.json').then(r => r.json()).then(tick), Promise.all([fetch('assets/people.json').then(r => r.json()), fetch('assets/people.bin').then(r => r.arrayBuffer())]).then(tick)]);
  await Promise.all(jobs); const arr = (d, srgb) => { const t = new THREE.DataArrayTexture(d, TS, TS, LAYERS); t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType; if (srgb) t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.generateMipmaps = true; t.anisotropy = 6; t.needsUpdate = true; return t; };
  uni.tD.value = arr(D, true); uni.tN.value = arr(Nn); const [pc, pl, ps, pj, people] = await more; Object.assign(A, { pc, pl, ps, pj, people, ready: true }); return A;
}
let R = null; export function renderer() { if (R) return R; R = new THREE.WebGLRenderer({ canvas: document.querySelector('#world'), antialias: false, powerPreference: 'high-performance', stencil: false, preserveDrawingBuffer: false }); R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFShadowMap; R.toneMapping = THREE.NoToneMapping; R.info.autoReset = false; return R; }
export function lights(scene) {
  const sun = new THREE.DirectionalLight('#ffe9c8', 4.6), sky = new THREE.HemisphereLight('#bcd2f2', '#6b6248', 1.15); sun.castShadow = true; sun.shadow.mapSize.set(3072, 3072); sun.shadow.bias = -.0005; sun.shadow.normalBias = .035; sun.shadow.radius = 1.6; scene.add(sun, sun.target, sky);
  if (!lights.env) { const s = new THREE.Scene(), m = new THREE.Mesh(new THREE.SphereGeometry(40, 32, 20), new THREE.ShaderMaterial({ side: 1, vertexShader: 'varying vec3 d; void main(){ d = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }', fragmentShader: `varying vec3 d; void main(){ vec3 q = normalize(d); vec3 c = mix(vec3(.75,.82,.92), vec3(.22,.38,.72), smoothstep(0., .7, q.y)); c = mix(c, vec3(.16,.15,.10), smoothstep(.02, -.08, q.y)); float s = max(0., dot(q, vec3(${SUN.toArray().map(v => v.toFixed(3))}))); c += vec3(1.,.85,.6) * (pow(s, 12.) * .8 + pow(s, 300.) * 30.); gl_FragColor = vec4(c, 1.); }` })); s.add(m); const p = new THREE.PMREMGenerator(renderer()); lights.env = p.fromScene(s, .02).texture; p.dispose(); m.geometry.dispose(); }
  scene.environment = lights.env; scene.environmentIntensity = .42; return { sun, sky };
}
// ---------- קוד משותף ----------
export const GLSL = `
uniform sampler2D uFog; uniform float uTime, uNight, uGloom;
float h21(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); return mix(mix(h21(i), h21(i+vec2(1,0)), f.x), mix(h21(i+vec2(0,1)), h21(i+vec2(1,1)), f.x), f.y); }
float fbm(vec2 p){ return vn(p)*.5 + vn(p*2.03+7.1)*.27 + vn(p*4.1+3.7)*.15 + vn(p*8.3)*.08; }
vec3 mist(vec2 p){ float a = fbm(p*.11 + vec2(uTime*.012, uTime*.006)), b = fbm(p*.27 - vec2(uTime*.02, 0.) + a*2.); return mix(vec3(.020,.026,.036), vec3(.105,.120,.145), smoothstep(.28,.85, a*.55+b*.55)); }
float fogAt(vec2 p){ vec2 e = min(p, ${N}. - p); return texture2D(uFog, clamp(p, 0., ${N}.)/${N}.).r * smoothstep(-.2, 3.6, min(e.x, e.y) + (vn(p*.9)-.5)*1.6); }
vec3 fow(vec3 c, vec2 p){ float f = fogAt(p); float l = dot(c, vec3(.3,.55,.15)); vec3 dim = mix(vec3(l), c, .42) * vec3(.34,.37,.44); c = mix(dim, c, smoothstep(.55,.93,f)); c = mix(c, c * vec3(1.14,.70,.68), uGloom*.5); return c; }
`;
const LUT = `const float RGH[${LAYERS}] = float[${LAYERS}](${ROUGH.map(v => v.toFixed(2)).join()}); const float MTL[${LAYERS}] = float[${LAYERS}](${ROUGH.map((_, i) => (METAL[i] || 0).toFixed(2)).join()});`;
export const NMAP = `vec3 bump(vec3 n, vec3 V, vec2 uv, vec3 t, float k){ vec3 a = dFdx(V), b = dFdy(V); vec2 u = dFdx(uv), v = dFdy(uv); vec3 q = cross(b, n), r = cross(n, a); vec3 T = q*u.x + r*v.x, B = q*u.y + r*v.y; float d = max(dot(T,T), dot(B,B)); float s = d == 0. ? 0. : inversesqrt(d); vec3 m = t*2.-1.; m.xy *= k; return normalize(T*(m.x*s) + B*(m.y*s) + n*m.z); }`;
// חומר לכל מה שבנוי: מאפיין mark = שכבה, צבע־עם, אור חלון, הצללה. inst = גובה חיתוך (בנייה), חריכה, זרע
export function structMat(o = {}) {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, metalness: 0, side: o.side || 0 });
  m.onBeforeCompile = sh => { Object.assign(sh.uniforms, uni); o.uniforms && Object.assign(sh.uniforms, o.uniforms); sh.defines = { ...(sh.defines || {}) };
    sh.vertexShader = sh.vertexShader.replace('#include <common>', `#include <common>\nattribute vec4 mark; attribute vec2 tuv; ${o.flat ? '' : 'attribute vec4 inst;'} varying vec4 vMark; varying vec2 vTuv; varying vec3 vWp, vPl; varying vec4 vInst; varying vec3 vVp; ${o.vhead || ''}`)
      .replace('#include <color_vertex>', 'vColor = color; vPl = vec3(1.);\n#ifdef USE_INSTANCING_COLOR\nvPl = instanceColor;\n#endif\nvMark = mark; vTuv = tuv;' + (o.flat ? 'vInst = vec4(99., 0., 0., 0.);' : 'vInst = inst;'))
      .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\n' + (o.vnormal || '')).replace('#include <begin_vertex>', '#include <begin_vertex>\n' + (o.vbegin || ''))
      .replace('#include <project_vertex>', '#include <project_vertex>\nvec4 wq = vec4(transformed, 1.);\n#ifdef USE_INSTANCING\nwq = instanceMatrix * wq;\n#endif\nvWp = (modelMatrix * wq).xyz; vVp = mvPosition.xyz; vInst.w = transformed.y;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>\nprecision highp sampler2DArray; uniform sampler2DArray tD, tN; varying vec4 vMark; varying vec2 vTuv; varying vec3 vWp, vPl, vVp; varying vec4 vInst;\n${GLSL}${LUT}${NMAP}`)
      .replace('#include <map_fragment>', `if (vInst.w > vInst.x) discard; float ly = floor(vMark.x + .5); int li = int(ly); vec4 tx = texture(tD, vec3(vTuv, ly)); vec3 base = tx.rgb;
        if (vMark.y > .001) { float lm = dot(base, vec3(.35,.5,.15)); base = mix(base, vPl * (.30 + lm * 1.0), vMark.y); }`)
      .replace('#include <color_fragment>', `diffuseColor.rgb = base * mix(vColor, vec3(1.), vMark.y * .8); float grime = fbm(vWp.xz * 1.7 + vWp.y * 1.3); diffuseColor.rgb *= .82 + .3 * grime; ${o.clean ? '' : 'diffuseColor.rgb *= mix(.62, 1., smoothstep(-.02, .35, vInst.w));'}
        float burn = vInst.y * smoothstep(.25, .75, fbm(vWp.xz * 1.1 + vWp.y * .9 + vInst.z) + vInst.y * .35); diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.018,.015,.013), burn);`)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = clamp(RGH[li] + (.5 - dot(tx.rgb, vec3(.33))) * .12, .06, 1.); if (li != 35) roughnessFactor = max(roughnessFactor, .3);').replace('#include <metalnessmap_fragment>', 'float metalnessFactor = MTL[li];')
      .replace('#include <normal_fragment_maps>', 'normal = bump(normal, vVp, vTuv, texture(tN, vec3(vTuv, ly)).xyz, 1.25);')
      .replace('#include <emissivemap_fragment>', `float lit = step(.38, h21(vec2(floor(vMark.z * 64. + .5), floor(vInst.z * 64. + .25)))); totalEmissiveRadiance += vMark.z * vec3(1.,.62,.26) * (.03 + (vMark.z > 1.01 ? 1.2 : uNight * lit * 2.6)) * (vMark.z > 1.01 ? diffuseColor.rgb * 2.2 : vec3(1.)); totalEmissiveRadiance += burn * vec3(1.,.28,.05) * smoothstep(.62, .95, vn(vec2(vWp.x + vWp.z * .7, vWp.y) * 13.) * .55 + vn(vec2(vWp.x + vWp.z * .7, vWp.y * 1.3) * 29. + uTime * .4) * .5) * .55;`)
      .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= vMark.w; reflectedLight.indirectSpecular *= vMark.w; reflectedLight.directDiffuse *= mix(vMark.w, 1., .5);')
      .replace('#include <opaque_fragment>', 'outgoingLight = fow(outgoingLight, vWp.xz);\n#include <opaque_fragment>'); };
  m.customProgramCacheKey = () => 'struct' + (o.key || '') + (o.flat ? 'f' : '') + (o.clean ? 'c' : ''); return m;
}
// רעש רציף לשימוש במעבד
export function noise2(seed) { const g = new Float32Array(65536); let a = seed | 0; for (let i = 0; i < 65536; i++) { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; g[i] = ((t ^ (t >>> 14)) >>> 0) / 4294967296; } const s = t => t * t * (3 - 2 * t), one = (x, y) => { const X = Math.floor(x), Y = Math.floor(y), u = s(x - X), v = s(y - Y), q = (i, j) => g[((j & 255) << 8) | (i & 255)]; return (q(X, Y) * (1 - u) + q(X + 1, Y) * u) * (1 - v) + (q(X, Y + 1) * (1 - u) + q(X + 1, Y + 1) * u) * v; }; return (x, y, o = 1) => { let v = 0, n = 0, k = 1; for (let i = 0; i < o; i++) { v += one(x, y) * k; n += k; k *= .5; x = x * 2.03 + 11.3; y = y * 2.03 + 5.7; } return v / n; }; }
export const sstep = (a, b, x) => { x = Math.max(0, Math.min(1, (x - a) / (b - a))); return x * x * (3 - 2 * x); };
