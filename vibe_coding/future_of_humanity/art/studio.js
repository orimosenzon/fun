// צילום המודלים: מצלמה איזומטרית, שמש רכה + כיפת שמיים (צללי סביבה אמיתיים), ושכבת אורות לילה.
import * as T from '../../birdman/lib/three.module.min.js';
import { SPRITES } from './models.js';
const rd = new T.WebGLRenderer({ alpha: true, antialias: false, preserveDrawingBuffer: true });
rd.shadowMap.enabled = true; rd.shadowMap.type = T.PCFShadowMap; rd.outputColorSpace = T.LinearSRGBColorSpace; rd.setClearColor(0, 0); rd.autoClear = true;
rd.getContext().getExtension('EXT_float_blend');
const EL = 38 * Math.PI / 180, dir = new T.Vector3(Math.cos(EL) * Math.SQRT1_2, Math.sin(EL), Math.cos(EL) * Math.SQRT1_2);
const sun = new T.DirectionalLight(0xffffff, 1); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.0006; sun.shadow.normalBias = .012; sun.shadow.radius = 1;
const bounce = new T.HemisphereLight(0x000000, 0xb8a987, .5), sc = new T.Scene(); sc.add(sun, sun.target, bounce);
const gnd = new T.Mesh(new T.PlaneGeometry(40, 40).rotateX(-Math.PI / 2), new T.MeshLambertMaterial({ color: 0xffffff })); gnd.position.y = -.002; gnd.receiveShadow = true;
const quad = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({ uniforms: { t: { value: null }, k: { value: 1 } }, vertexShader: 'varying vec2 u;void main(){u=uv;gl_Position=vec4(position.xy,0.,1.);}', fragmentShader: 'varying vec2 u;uniform sampler2D t;uniform float k;void main(){gl_FragColor=texture2D(t,u)*k;}', blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneFactor, blendEquation: T.AddEquation, depthTest: false, depthWrite: false, transparent: true })), qs = new T.Scene(), qc = new T.Camera(); quad.frustumCulled = false; qs.add(quad);
const hal = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
const srgb = x => x <= .0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - .055, tone = x => { x *= 1.08; return Math.min(1, x < .62 ? x : .62 + (1 - Math.exp(-(x - .62) * 1.7)) * .42); };
window.names = Object.keys(SPRITES);
window.shoot = (id, N = 72) => {
  const { f, ppu } = SPRITES[id], o = f(); o.updateMatrixWorld(true); sc.add(o);
  const ms = []; o.traverse(m => { if (m.isMesh) { m.castShadow = m.receiveShadow = true; ms.push(m); } });
  const bb = new T.Box3().setFromObject(o), c = bb.getCenter(new T.Vector3()), rad = bb.getSize(new T.Vector3()).length() / 2 + .1;
  const cam = new T.OrthographicCamera(); cam.position.copy(dir).multiplyScalar(30); cam.lookAt(0, 0, 0); cam.updateMatrixWorld(true);
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9; const v = new T.Vector3(); const ext = p => { v.copy(p).applyMatrix4(cam.matrixWorldInverse); x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y); };
  const sh = new T.Vector3(.5, 0, -.62); for (const m of ms) { m.geometry.computeBoundingBox(); const b = m.geometry.boundingBox; for (let i = 0; i < 8; i++) { const p = new T.Vector3(i & 1 ? b.min.x : b.max.x, i & 2 ? b.min.y : b.max.y, i & 4 ? b.min.z : b.max.z).applyMatrix4(m.matrixWorld); ext(p); ext(new T.Vector3(p.x + sh.x * p.y, 0, p.z + sh.z * p.y)); } }
  const pad = .1, W = Math.ceil((x1 - x0 + 2 * pad) * ppu), H = Math.ceil((y1 - y0 + 2 * pad) * ppu);
  cam.left = x0 - pad; cam.right = cam.left + W / ppu; cam.bottom = y0 - pad; cam.top = cam.bottom + H / ppu; cam.near = 1; cam.far = 80; cam.updateProjectionMatrix();
  rd.setSize(W, H, false); const mk = () => new T.WebGLRenderTarget(W, H, { type: T.FloatType, colorSpace: T.LinearSRGBColorSpace }), one = mk(), acc = mk(), sha = mk(), lum = mk();
  for (const t of [acc, sha, lum]) { rd.setRenderTarget(t); rd.clear(); }
  const L = Object.assign(sun.shadow.camera, { left: -rad * 1.5, right: rad * 1.5, top: rad * 1.5, bottom: -rad * 1.5, near: .1, far: 60 }); L.updateProjectionMatrix();
  const S = new T.Vector3(-.5, 1, .62).normalize(), t1 = new T.Vector3().crossVectors(S, new T.Vector3(0, 1, 0)).normalize(), t2 = new T.Vector3().crossVectors(S, t1); const nSun = Math.round(N * .4), nSky = N - nSun; let base = 0;
  const add = (t, k) => { quad.material.uniforms.t.value = one.texture; quad.material.uniforms.k.value = k; rd.setRenderTarget(t); rd.autoClear = false; rd.render(qs, qc); rd.autoClear = true; };
  for (let i = 0; i < N; i++) {
    const isSun = i < nSun, j = isSun ? i : i - nSun, a = hal(j + 1, 2), b = hal(j + 1, 3) * 6.2832; let d;
    if (isSun) { const r = Math.sqrt(a) * .055; d = S.clone().addScaledVector(t1, r * Math.cos(b)).addScaledVector(t2, r * Math.sin(b)).normalize(); sun.color.setRGB(1, .9, .74); sun.intensity = 3.3 / nSun; }
    else { const r = Math.sqrt(a * .97); d = new T.Vector3(r * Math.cos(b), Math.sqrt(1 - r * r), r * Math.sin(b)); sun.color.setRGB(.62, .8, 1); sun.intensity = 1.75 / nSky / Math.max(.2, d.y); }
    sun.target.position.copy(c); sun.position.copy(c).addScaledVector(d, 25); sun.target.updateMatrixWorld(); bounce.intensity = .85 / N;
    cam.setViewOffset(W, H, hal(i + 1, 5) - .5, hal(i + 1, 7) - .5, W, H);
    rd.setRenderTarget(one); rd.render(sc, cam); add(acc, 1); // האלפא מצטבר, מחלקים ב-N בסוף
    // צל על הקרקע בלבד
    sc.add(gnd); for (const m of ms) for (const q of [].concat(m.material)) { q.colorWrite = false; q.depthWrite = false; } bounce.intensity = 0;
    rd.setRenderTarget(one); rd.render(sc, cam); add(sha, 1); base += sun.intensity * d.y * (sun.color.r + sun.color.g + sun.color.b) / Math.PI;
    sc.remove(gnd); for (const m of ms) for (const q of [].concat(m.material)) { q.colorWrite = true; q.depthWrite = true; }
  }
  // שכבת לילה: רק מה שמאיר
  const swap = new Map(), nm = q => { if (!swap.has(q)) swap.set(q, q.userData.night ? new T.MeshBasicMaterial({ map: q.userData.night, side: q.side }) : new T.MeshBasicMaterial({ color: q.color.clone().multiplyScalar(q.userData.glow || 0), side: q.side })); return swap.get(q); };
  const old = ms.map(m => m.material); ms.forEach(m => { m.material = Array.isArray(m.material) ? m.material.map(nm) : nm(m.material); });
  for (let i = 0; i < 12; i++) { cam.setViewOffset(W, H, hal(i + 1, 5) - .5, hal(i + 1, 7) - .5, W, H); rd.setRenderTarget(one); rd.render(sc, cam); add(lum, 1 / 12); } ms.forEach((m, i) => m.material = old[i]);
  const rdp = t => { const a = new Float32Array(W * H * 4); rd.readRenderTargetPixels(t, 0, 0, W, H, a); return a; }, A = rdp(acc), B = rdp(sha), C = rdp(lum), out = [new ImageData(W, H), new ImageData(W, H)];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const s = ((H - 1 - y) * W + x) * 4, t = (y * W + x) * 4, al = Math.min(1, A[s + 3] / N), lit = (B[s] + B[s + 1] + B[s + 2]) / base; let sa = Math.max(0, Math.min(.8, (1 - lit) * .82)); if (sa < .015) sa = 0; const ta = al + sa * (1 - al);
    const col = [0, 1, 2].map(k => al > .003 ? srgb(tone(A[s + k] / al)) : 0), sat = 1.12, g = (col[0] + col[1] + col[2]) / 3, dk = [.06, .09, .17];
    for (let k = 0; k < 3; k++) out[0].data[t + k] = ta > 0 ? 255 * Math.max(0, Math.min(1, ((g + (col[k] - g) * sat) * al + dk[k] * sa * (1 - al)) / ta)) : 0; out[0].data[t + 3] = 255 * ta;
    const q = Math.max(C[s], C[s + 1], C[s + 2]); for (let k = 0; k < 3; k++) out[1].data[t + k] = q > 0 ? 255 * srgb(Math.min(1, C[s + k] / q)) : 0; out[1].data[t + 3] = 255 * Math.min(1, Math.sqrt(q)); }
  [one, acc, sha, lum].forEach(t => t.dispose()); sc.remove(o); cam.clearViewOffset();
  const url = im => { const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').putImageData(im, 0, 0); return c.toDataURL('image/png'); };
  return { W, H, ax: -cam.left * ppu, ay: cam.top * ppu, ppu, day: url(out[0]), night: url(out[1]) };
};
window.ready = true;
