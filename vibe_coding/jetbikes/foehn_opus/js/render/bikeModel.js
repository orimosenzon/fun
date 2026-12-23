// The F-5 and its rider, in the design frame of the physics (x forward, y up, z right; origin on the
// ground under the bike). A superbike of today with the wheels taken away: sculpted fairing with
// winglets, a cut-away tank, a tail that ends in a blade of light. Where the wheels were there are two
// axles with a pair of lift pods each; where the exhaust was, a titanium jet pipe; and between the
// rider's knees the fusion core, left bare the way a naked engine is. The nozzles move with the
// simulated actuators and glow with the air that really leaves them.
import * as THREE from '../../lib/three.module.min.js';
import { LIFT, REAR, SIDE, SIDE_MAX, ENG, INTAKE, SKIDS, massProps, FUEL0 } from '../sim/bike.js';
import { body, panel, sweep, mirror, mirrorRows, collapse } from './surface.js';

const RED = '#aa0419', INK = '#0d0e11';
const tex = (w, h, draw, srgb = true) => { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h); const t = new THREE.CanvasTexture(c); if (srgb) t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; t.flipY = false; return t; };
let TEX = null;
function textures() {
  if (TEX) return TEX;
  // the side of the fairing: u runs from the nose to the back (v from top to bottom), or the other way on the right, so that the name reads on both sides
  const livery = (right) => tex(1024, 1024, (g, W, H) => {
    g.fillStyle = RED; g.fillRect(0, 0, W, H); g.save(); if (right) { g.translate(W, 0); g.scale(-1, 1); }
    // a black keel that rises to the back, a white line along its edge, a thin one under it
    const keel = (dy) => { g.beginPath(); g.moveTo(0, H * 0.92 + dy); g.bezierCurveTo(W * 0.35, H * 0.80 + dy, W * 0.62, H * 0.62 + dy, W, H * 0.50 + dy); g.lineTo(W, H); g.lineTo(0, H); g.fill(); };
    g.fillStyle = '#f2f2ef'; keel(-26); g.fillStyle = INK; keel(0); g.fillStyle = RED; keel(46); g.fillStyle = INK; keel(56);
    g.fillStyle = 'rgba(0,0,0,.16)'; g.beginPath(); g.moveTo(0, 0); g.lineTo(W, 0); g.lineTo(W, H * 0.12); g.bezierCurveTo(W * 0.6, H * 0.10, W * 0.3, H * 0.2, 0, H * 0.34); g.fill();
    g.restore();
    g.save(); g.translate(W * 0.5, H * 0.42); g.transform(1, right ? -0.13 : 0.13, right ? 0.25 : -0.25, 1, 0, 0); g.fillStyle = '#f6f6f3'; g.font = 'italic 900 230px "Rubik", "Heebo", Arial, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('FÖHN', 0, 0, W * 0.8); g.restore();
  });
  const twill = tex(64, 64, (g) => { for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { const on = ((x + y) & 3) < 2, k = on ? 44 : 20; const gr = on ? g.createLinearGradient(x * 8, 0, x * 8 + 8, 0) : g.createLinearGradient(0, y * 8, 0, y * 8 + 8); gr.addColorStop(0, `rgb(${k * 0.6},${k * 0.6},${k * 0.64})`); gr.addColorStop(0.5, `rgb(${k * 1.3},${k * 1.3},${k * 1.36})`); gr.addColorStop(1, `rgb(${k * 0.6},${k * 0.6},${k * 0.64})`); g.fillStyle = gr; g.fillRect(x * 8, y * 8, 8, 8); } });
  twill.wrapS = twill.wrapT = THREE.RepeatWrapping;
  // leathers: u once round the body from the chest, v from the hips to the neck
  const suit = tex(512, 512, (g, W, H) => {
    g.fillStyle = '#141518'; g.fillRect(0, 0, W, H);
    g.fillStyle = RED; g.beginPath(); g.moveTo(W * 0.24, H); g.lineTo(W * 0.27, H * 0.50); g.lineTo(W * 0.5, H * 0.30); g.lineTo(W * 0.73, H * 0.50); g.lineTo(W * 0.76, H); g.fill();
    g.strokeStyle = '#f2f2ef'; g.lineWidth = 9; g.beginPath(); g.moveTo(W * 0.22, H); g.lineTo(W * 0.255, H * 0.48); g.lineTo(W * 0.5, H * 0.27); g.lineTo(W * 0.745, H * 0.48); g.lineTo(W * 0.78, H); g.stroke();
    g.fillStyle = '#f6f6f3'; const x = W * 0.5, y = H * 0.485, a = 19; g.fillRect(x - a * 3, y - a, a * 6, a * 2); g.fillRect(x - a, y - a * 3, a * 2, a * 6);                 // the white cross, between the shoulders
    g.strokeStyle = 'rgba(255,255,255,.05)'; g.lineWidth = 2; for (let i = 0; i < 16; i++) { g.beginPath(); g.moveTo(0, H * 0.08 + i * 11); g.lineTo(W, H * 0.08 + i * 11); g.stroke(); }       // the stretch panel over the kidneys
  });
  const dash = tex(256, 128, (g, W, H) => { g.fillStyle = '#02060a'; g.fillRect(0, 0, W, H); g.strokeStyle = '#48e0ff'; g.lineWidth = 9; g.beginPath(); g.arc(W * 0.5, H * 1.05, 92, Math.PI * 1.08, Math.PI * 1.7); g.stroke(); g.strokeStyle = '#ff3b30'; g.beginPath(); g.arc(W * 0.5, H * 1.05, 92, Math.PI * 1.73, Math.PI * 1.92); g.stroke(); g.fillStyle = '#fff'; g.font = '900 46px Arial'; g.textAlign = 'center'; g.fillText('N', W * 0.5, H * 0.82); g.fillStyle = '#48e0ff'; g.fillRect(14, 18, 34, 6); g.fillRect(14, 32, 24, 6); g.fillRect(208, 18, 34, 6); });
  return (TEX = { left: livery(false), right: livery(true), twill, suit, dash });
}

export function buildBike(ghost = false, tint = 0x66ddff) {       // (a ghost is see-through in one colour: cyan for your own record, orange for a friend's)
  const root = new THREE.Group();          // origin = centre of gravity
  const d = new THREE.Group(); root.add(d);  // design frame, shifted by -cg every frame
  const X = textures(), ghostMat = ghost ? new THREE.MeshBasicMaterial({ color: tint, transparent: true, opacity: 0.22, depthWrite: false }) : null, M = (o) => ghostMat || o;
  const phys = (o) => M(new THREE.MeshPhysicalMaterial({ envMapIntensity: 0.95, ...o })), std = (o) => M(new THREE.MeshStandardMaterial({ envMapIntensity: 1.4, ...o }));
  const lacquer = { metalness: 0.15, roughness: 0.36, clearcoat: 1, clearcoatRoughness: 0.03 };
  const paint = phys({ color: RED, ...lacquer }), sideL = phys({ map: X.left, ...lacquer }), sideR = phys({ map: X.right, ...lacquer }), black = phys({ color: 0x0b0c0f, ...lacquer }), white = phys({ color: 0xf0f0ec, ...lacquer, metalness: 0 });
  const carbon = phys({ map: X.twill, color: 0xffffff, roughness: 0.42, metalness: 0.25, clearcoat: 1, clearcoatRoughness: 0.06, side: THREE.DoubleSide });
  const alu = std({ color: 0xb9bec6, roughness: 0.34, metalness: 1 }), steel = std({ color: 0x8b9098, roughness: 0.28, metalness: 1 }), gold = std({ color: 0xc8963a, roughness: 0.24, metalness: 1 });
  const ti = std({ color: 0xffffff, vertexColors: true, roughness: 0.26, metalness: 1, side: THREE.DoubleSide }), hot = std({ color: 0x4b4550, roughness: 0.42, metalness: 0.95 }), dark = std({ color: 0x090a0c, roughness: 0.75, metalness: 0.3, side: THREE.DoubleSide });
  const rubber = std({ color: 0x0d0d0f, roughness: 0.92 }), hide = std({ color: 0x15161a, roughness: 0.62 }), suit = std({ map: X.suit, roughness: 0.55 }), glove = std({ color: 0xa80f26, roughness: 0.6 });
  const visor = phys({ color: 0x8a5a24, roughness: 0.2, metalness: 1, clearcoat: 1, envMapIntensity: 2.2 }), screen = phys({ color: 0x0e1218, roughness: 0.03, metalness: 0.1, clearcoat: 1, transparent: true, opacity: 0.55, side: THREE.DoubleSide });
  const add = (geo, mat, x = 0, y = 0, z = 0, parent = d) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = !ghost; m.receiveShadow = !ghost; parent.add(m); return m; };
  const keep = (m) => { m.userData.keep = true; m.castShadow = false; return m; };
  const box = (sx, sy, sz) => new THREE.BoxGeometry(sx, sy, sz);
  const cylX = (r0, r1, len, seg = 24) => { const g = new THREE.CylinderGeometry(r0, r1, len, seg); g.rotateZ(-Math.PI / 2); return g; };   // axis along +x, r0 at +x end
  const cylZ = (r, len, seg = 24) => { const g = new THREE.CylinderGeometry(r, r, len, seg); g.rotateX(Math.PI / 2); return g; };              // axis along z
  // a turned shape about the x axis: [x, r, colour] from front to back
  const turned = (P0, seg = 36) => {
    const P = P0[0][0] > P0[P0.length - 1][0] ? [...P0].reverse() : P0;                 // (from low to high, or the skin faces inwards)
    const g = new THREE.LatheGeometry(P.map((p) => new THREE.Vector2(Math.max(1e-4, p[1]), p[0])), seg); g.rotateZ(-Math.PI / 2); g.computeVertexNormals();
    const c = new Float32Array(g.attributes.position.count * 3), w = new THREE.Color(); for (let i = 0; i < c.length / 3; i++) { w.set(P[i % P.length][2] || '#ffffff'); c.set([w.r, w.g, w.b], i * 3); } g.setAttribute('color', new THREE.BufferAttribute(c, 3)); return g;
  };
  const both = (g, mat, parent = d) => { add(g, mat, 0, 0, 0, parent); add(mirror(g), mat, 0, 0, 0, parent); };
  const beam = (a, b, r, mat, parent = d, r1 = r) => { const va = new THREE.Vector3(...a), vb = new THREE.Vector3(...b), m = add(new THREE.CylinderGeometry(r1, r, va.distanceTo(vb), 14), mat, 0, 0, 0, parent); m.position.copy(va).add(vb).multiplyScalar(0.5); m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), vb.clone().sub(va).normalize()); return m; };
  const glowMat = () => new THREE.MeshBasicMaterial({ color: new THREE.Color(0, 0, 0), toneMapped: false });
  const lampMat = (r, g, b) => new THREE.MeshBasicMaterial({ color: ghost ? new THREE.Color(tint) : new THREE.Color(r, g, b), toneMapped: false, transparent: ghost, opacity: ghost ? 0.2 : 1 });
  const EY = ENG.axisY, HUBY = 0.34, FX = LIFT[0].p[0], RX = LIFT[2].p[0];

  // ----- the fusion core: a drum of field coils, open to the eye -----
  add(cylZ(0.2, 0.27, 40), hot, 0.02, EY, 0);
  for (let k = -3; k <= 3; k++) add(new THREE.TorusGeometry(0.203, 0.011, 8, 48), k % 2 ? gold : steel, 0.02, EY, k * 0.038);          // copper-gold coils
  for (const s of [-1, 1]) {
    add(cylZ(0.176, 0.03, 40), black, 0.02, EY, s * 0.15); add(new THREE.TorusGeometry(0.168, 0.012, 10, 48), alu, 0.02, EY, s * 0.166);
    add(cylZ(0.082, 0.028, 32), alu, 0.02, EY, s * 0.172); add(cylZ(0.05, 0.012, 6), gold, 0.02, EY, s * 0.19);
    for (let k = 0; k < 6; k++) { const a = k / 6 * Math.PI * 2 + 0.3; const sp = add(box(0.075, 0.02, 0.012), alu, 0.02 + Math.cos(a) * 0.12, EY + Math.sin(a) * 0.12, s * 0.17); sp.rotation.z = a; }
    for (let k = 0; k < 12; k++) { const a = k / 12 * Math.PI * 2; add(cylZ(0.008, 0.014, 6), gold, 0.02 + Math.cos(a) * 0.168, EY + Math.sin(a) * 0.168, s * 0.176); }
  }
  const coreGlow = glowMat();
  if (!ghost) for (const s of [-1, 1]) keep(add(new THREE.TorusGeometry(0.112, 0.012, 10, 48), coreGlow, 0.02, EY, s * 0.169));
  // plumbing: braided lines from the core to the frame and the pods
  for (const s of [-1, 1]) { add(sweep([[0.12, 0.76, s * 0.10, 0.011], [0.24, 0.80, s * 0.14, 0.011], [0.34, 0.70, s * 0.13, 0.011], [0.44, 0.60, s * 0.09, 0.011]], { n: 8 }), steel); add(sweep([[-0.12, 0.74, s * 0.10, 0.009], [-0.22, 0.80, s * 0.12, 0.009], [-0.34, 0.74, s * 0.1, 0.009]], { n: 8 }), gold); }

  // ----- the intake: a mouth under the nose, with the fan deep inside -----
  const IX = INTAKE[0], IY = INTAKE[1];
  const oval = (x, y, w, h) => { const r = []; for (let k = 0; k <= 6; k++) { const a = Math.PI * (0.5 - k / 6), c = Math.cos(a), s = Math.sin(a); r.push([x + 0.10 * s * h, y + Math.sign(s) * Math.abs(s) ** 0.75 * h, Math.max(0, c) ** 0.7 * w]); } return r; };
  add(body([oval(IX + 0.02, IY, 0.118, 0.092), oval(IX + 0.035, IY, 0.126, 0.100), oval(IX - 0.02, IY, 0.132, 0.106), oval(IX - 0.2, IY + 0.01, 0.125, 0.105), oval(IX - 0.42, IY - 0.01, 0.10, 0.09)], { caps: false }), black);
  add(body([oval(IX + 0.02, IY, 0.118, 0.092), oval(IX - 0.06, IY, 0.108, 0.084), oval(IX - 0.3, IY + 0.01, 0.10, 0.08)], { caps: false }), dark).castShadow = false;
  const fan = new THREE.Group(); fan.position.set(IX - 0.13, IY + 0.005, 0); d.add(fan);
  for (let k = 0; k < 14; k++) { const b = box(0.008, 0.066, 0.034); b.rotateY(0.6); b.translate(0, 0.05, 0); b.rotateX(k / 14 * Math.PI * 2); add(b, steel, 0, 0, 0, fan).castShadow = false; }
  add(turned([[0.07, 0], [0.05, 0.014], [0.0, 0.026]], 16), paint, 0, 0, 0, fan).castShadow = false; collapse(fan, false);
  add(cylX(0.09, 0.09, 0.01), dark, IX - 0.17, IY, 0).castShadow = false;
  add(sweep([[IX - 0.38, IY - 0.01, 0, 0.09, 0.10], [0.36, 0.67, 0, 0.10, 0.11], [0.2, 0.62, 0, 0.12, 0.12]]), hot);

  // ----- the jet pipe: titanium, blued by the heat towards the end -----
  const RY = REAR.p[1], RXN = REAR.p[0] + 0.25;                                        // the nozzle swivels about (RXN, RY)
  add(sweep([[-0.1, EY + 0.02, 0, 0.085], [-0.28, 0.63, 0, 0.085], [-0.42, 0.72, 0, 0.10], [-0.52, RY, 0, 0.135]], { n: 20 }), hot);
  add(turned([[-0.47, 0.105, '#8f8a86'], [-0.52, 0.15, '#a8a39c'], [-0.57, 0.17, '#c6c1b8'], [-0.70, 0.172, '#c9c4ba'], [-0.80, 0.171, '#c9b993'], [-0.87, 0.170, '#b98a55'], [-0.93, 0.169, '#8a5a86'], [-0.98, 0.168, '#4a5fa8'], [RXN, 0.166, '#5d86b8']]), ti, 0, RY, 0);
  for (const x of [-0.575, -0.72, -0.86]) add(cylX(0.176, 0.176, 0.012, 40), steel, x, RY, 0);
  add(cylX(0.178, 0.178, 0.022, 40), hot, RXN + 0.012, RY, 0);
  add(panel([[-0.52, 0.72], [-0.68, 0.98], [-0.86, 0.98], [-0.98, 0.70]].map(([x, w]) => [-w, -w * 0.5, 0, w * 0.5, w].map((a) => [x, RY + Math.cos(a) * 0.190, Math.sin(a) * 0.190])), { metric: 40, thick: 0.004, flip: true }), carbon);      // heat shield
  for (const s of [-1, 1]) beam([-0.62, 0.95, s * 0.06], [-0.7, RY + 0.16, s * 0.05], 0.011, alu);
  const rear = new THREE.Group(); rear.position.set(RXN, RY, 0); d.add(rear);
  add(turned([[0.02, 0.158, '#443c44'], [-0.12, 0.140, '#2a262c'], [-0.24, 0.116, '#1c1a1e']]), dark, 0, 0, 0, rear).castShadow = false;
  const petals = [];
  for (let k = 0; k < 20; k++) {
    const ring = new THREE.Group(); ring.rotation.x = k / 20 * Math.PI * 2; rear.add(ring);
    const pv = new THREE.Group(); pv.position.set(0, 0.166, 0); ring.add(pv);
    const g = new THREE.BufferGeometry(), a = 0.0275, b = 0.0205, L = -0.27, c0 = new THREE.Color('#9db0cc'), c1 = new THREE.Color('#c0a08c'), c2 = new THREE.Color('#8d8088');       // a tapered leaf, slightly roofed
    const P = [[0, 0, -a], [0, 0.006, 0], [0, 0, a], [L * 0.5, 0, -(a + b) / 2], [L * 0.5, 0.007, 0], [L * 0.5, 0, (a + b) / 2], [L, -0.003, -b], [L, 0.001, 0], [L, -0.003, b]];
    g.setAttribute('position', new THREE.Float32BufferAttribute(P.flat(), 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(new Array(18).fill(0), 2)); g.setAttribute('color', new THREE.Float32BufferAttribute(P.flatMap((_, i) => (i < 3 ? c0 : i < 6 ? c1 : c2).toArray()), 3));
    g.setIndex([0, 1, 3, 1, 4, 3, 1, 2, 4, 2, 5, 4, 3, 4, 6, 4, 7, 6, 4, 5, 7, 5, 8, 7]); g.computeVertexNormals(); add(g, ti, 0, 0, 0, pv).castShadow = false; petals.push(pv);
  }
  const rearGlow = glowMat();
  if (!ghost) {
    keep(add(new THREE.CircleGeometry(0.14, 32), rearGlow, 0, 0, 0, rear)).rotation.y = -Math.PI / 2;
    for (let k = 0; k < 3; k++) add(box(0.012, 0.28, 0.012), dark, -0.012, 0, 0, rear).rotation.x = k / 3 * Math.PI;
    add(new THREE.TorusGeometry(0.075, 0.007, 6, 28), dark, -0.012, 0, 0, rear).rotation.y = Math.PI / 2; add(turned([[-0.0, 0.04], [-0.05, 0.022], [-0.075, 0]], 14), dark, 0, 0, 0, rear);
  }
  // the signature at the back: a ring of red light round the jet pipe, open below, and a white-hot ring deep inside it
  const throat = glowMat(), ringLamp = lampMat(5, 0.2, 0.12);
  if (!ghost) { const ringG = new THREE.TorusGeometry(0.187, 0.0085, 8, 60, Math.PI * 1.5); ringG.rotateZ(-Math.PI * 0.25); ringG.rotateY(Math.PI / 2); keep(add(ringG, ringLamp, RXN + 0.02, RY, 0)); keep(add(new THREE.TorusGeometry(0.118, 0.009, 8, 40), throat, -0.035, 0, 0, rear)).rotation.y = Math.PI / 2; }
  collapse(rear, !ghost);
  const rearNoz = new THREE.Group(); rearNoz.position.set(-0.25, 0, 0); rear.add(rearNoz);      // plume attaches here, exhaust along -x

  // ----- chassis: twin spars, upside-down fork, a sculpted swing arm -----
  const spar = [[[0.55, 1.03, 0.085], [0.53, 0.97, 0.115], [0.52, 0.91, 0.105]], [[0.36, 0.98, 0.135], [0.34, 0.91, 0.165], [0.33, 0.84, 0.150]], [[0.10, 0.915, 0.140], [0.08, 0.875, 0.165], [0.08, 0.825, 0.150]], [[-0.10, 0.85, 0.130], [-0.125, 0.80, 0.155], [-0.09, 0.765, 0.145]], [[-0.225, 0.72, 0.115], [-0.235, 0.63, 0.130], [-0.165, 0.60, 0.125]], [[-0.245, 0.60, 0.115], [-0.225, 0.52, 0.128], [-0.165, 0.52, 0.122]]];
  add(panel(spar, { thick: 0.02 }), alu); add(panel(mirrorRows(spar), { thick: 0.02, flip: true }), alu);
  for (const s of [-1, 1]) {
    beam([-0.2, 0.72, s * 0.11], [-0.60, 0.95, s * 0.06], 0.013, alu); beam([-0.14, 0.82, s * 0.11], [-0.56, 0.97, s * 0.06], 0.010, alu);
    beam([0.50, 1.06, s * 0.112], [0.635, 0.68, s * 0.112], 0.029, gold); beam([0.625, 0.71, s * 0.112], [FX - 0.012, HUBY + 0.05, s * 0.112], 0.023, black);           // fork: gold tube above, dark slider below
    add(new THREE.CylinderGeometry(0.036, 0.036, 0.035, 20), black, 0.523, 1.0, s * 0.112).rotation.z = -0.34; add(new THREE.CylinderGeometry(0.036, 0.036, 0.035, 20), black, 0.575, 0.85, s * 0.112).rotation.z = -0.34;
    add(cylZ(0.016, 0.02, 6), glowlessRed(), 0.495, 1.075, s * 0.112).rotation.x = Math.PI / 2;
    const arm = [[-0.2, 0.555, s * 0.125, 0.055, 0.026], [-0.34, 0.56, s * 0.135, 0.062, 0.026], [-0.52, 0.48, s * 0.128, 0.046, 0.022], [RX, HUBY + 0.01, s * 0.105, 0.042, 0.022]]; add(sweep(arm, { n: 16 }), alu);
  }
  function glowlessRed() { return paint; }
  add(box(0.07, 0.03, 0.30), black, 0.523, 1.0, 0).rotation.z = -0.34; add(box(0.07, 0.03, 0.30), black, 0.575, 0.85, 0).rotation.z = -0.34;
  beam([-0.24, 0.80, 0], [-0.44, 0.55, 0], 0.017, steel); { const c = []; for (let k = 0; k <= 60; k++) { const t = k / 60, a = t * Math.PI * 2 * 6; const x = -0.27 - 0.14 * t, y = 0.765 - 0.175 * t; c.push([x + Math.cos(a) * 0.03 * 0.78, y - Math.cos(a) * 0.03 * 0.62, Math.sin(a) * 0.036, 0.0062]); } add(sweep(c, { n: 6, su: 1 }), paint); }       // the shock and its red spring

  // ----- the axles: where a wheel was, a pierced ring still turns the eye to the hub, and a pod at each end -----
  const discShape = new THREE.Shape(); discShape.absarc(0, 0, 0.135, 0, Math.PI * 2); { const h = new THREE.Path(); h.absarc(0, 0, 0.088, 0, Math.PI * 2, true); discShape.holes.push(h); for (let k = 0; k < 16; k++) for (const r of [0.101, 0.121]) { const a = (k + (r > 0.11 ? 0.5 : 0)) / 16 * Math.PI * 2, q = new THREE.Path(); q.absarc(Math.cos(a) * r, Math.sin(a) * r, 0.0052, 0, Math.PI * 2, true); discShape.holes.push(q); } }
  const discGeo = new THREE.ExtrudeGeometry(discShape, { depth: 0.006, bevelEnabled: false, curveSegments: 28 });
  for (const x of [FX, RX]) {
    add(cylZ(0.034, 0.21, 24), alu, x, HUBY + 0.01, 0);
    for (const s of [-1, 1]) { add(discGeo.clone(), steel, x, HUBY + 0.01, s * 0.062 - 0.003); add(cylZ(0.052, 0.016), gold, x, HUBY + 0.01, s * 0.062); for (let k = 0; k < 5; k++) { const a = k / 5 * Math.PI * 2; const b = add(box(0.05, 0.012, 0.007), gold, x + Math.cos(a) * 0.07, HUBY + 0.01 + Math.sin(a) * 0.07, s * 0.062); b.rotation.z = a; } }
  }
  for (const [x, from, to, mat] of [[FX, 2.55, 0.35, paint], [RX, 2.75, 0.75, carbon]]) {
    const rows = []; for (let k = 0; k <= 6; k++) { const a = from + (to - from) * k / 6, e = Math.abs(k / 6 - 0.45) * 2, w = 0.088 - 0.026 * e * e; rows.push([-1, -0.72, 0, 0.72, 1].map((q) => { const rr = 0.176 - 0.030 * q * q; return [x + Math.cos(a) * rr, HUBY + 0.01 + Math.sin(a) * rr, w * q]; })); }
    add(panel(rows, { thick: 0.005, metric: mat === carbon ? 40 : 0, flip: false }), mat);
  }
  const lifts = LIFT.map((P, i) => {
    const g = new THREE.Group(), front = i < 2; g.position.set(P.p[0], HUBY, P.p[2]); d.add(g);
    // the pod: a small turbine standing on end. A polished mouth on top with its fan, a lacquered waist, a hot end of titanium
    const up = (P, seg = 36) => { const q = turned(P, seg); q.rotateZ(Math.PI / 2); return q; };             // (turned about the y axis instead: [y, radius, colour] from the top down)
    add(up([[0.150, 0.070], [0.172, 0.074], [0.180, 0.082], [0.172, 0.091], [0.150, 0.0955]]), steel, 0, 0, 0, g);
    add(up([[0.150, 0.0955], [0.10, 0.099], [0.03, 0.0985], [-0.01, 0.095]]), front ? paint : white, 0, 0, 0, g);
    add(up([[0.166, 0.071], [0.12, 0.066], [0.10, 0.0]]), dark, 0, 0, 0, g).castShadow = false; add(up([[0.150, 0.0], [0.142, 0.012], [0.118, 0.024]], 16), front ? paint : steel, 0, 0, 0, g);
    for (let k = 0; k < 11; k++) { const f = box(0.044, 0.004, 0.022); f.rotateX(0.7); f.translate(0.045, 0.126, 0); f.rotateY(k / 11 * Math.PI * 2); add(f, steel, 0, 0, 0, g).castShadow = false; }
    add(up([[0.066, 0.1005], [0.062, 0.1025], [0.046, 0.1025], [0.042, 0.1005]]), front ? white : paint, 0, 0, 0, g);
    add(up([[-0.01, 0.0965, '#c9c4ba'], [-0.03, 0.097, '#c9bda4'], [-0.045, 0.096, '#b59a80'], [-0.058, 0.0945, '#8c8092'], [-0.072, 0.0925, '#7d93b4']]), ti, 0, 0, 0, g);
    // its spine: a blade of carbon behind it, where the air closes again
    add(body([[[-0.088, 0.158], [-0.095, 0.158], [-0.150, 0.150]], [[-0.088, 0.09], [-0.110, 0.09], [-0.215, 0.110]], [[-0.088, 0.02], [-0.108, 0.02], [-0.205, 0.066]], [[-0.088, -0.02], [-0.094, -0.02], [-0.150, 0.020]]].map((q, i) => [[q[0][0], q[0][1], 0], [q[1][0], q[1][1], [0.012, 0.030, 0.030, 0.012][i]], [q[2][0], q[2][1], 0]]), { metric: 40, sv: 3 }), carbon, 0, 0, 0, g);
    const cone = new THREE.CylinderGeometry(0.092, 0.080, 0.050, 32, 1, true); add(cone, dark, 0, -0.097, 0, g);
    for (let k = 0; k < 14; k++) { const a = k / 14 * Math.PI * 2, f = add(box(0.006, 0.050, 0.034), hot, Math.cos(a) * 0.0885, -0.097, Math.sin(a) * 0.0885, g); f.rotation.order = 'YXZ'; f.rotation.y = -a; f.rotation.z = -0.24; }
    const gm = glowMat(); if (!ghost) { keep(add(new THREE.CircleGeometry(0.078, 24), gm, 0, -0.118, 0, g)).rotation.x = Math.PI / 2; keep(add(new THREE.TorusGeometry(0.0985, 0.0046, 6, 32), gm, 0, -0.008, 0, g)).rotation.x = Math.PI / 2; }
    const noz = new THREE.Group(); noz.position.set(0, P.p[1] - HUBY, 0); noz.rotation.z = Math.PI / 2; g.add(noz);   // local -x = straight down
    collapse(g, !ghost); return { g, noz, glowMat: gm };
  });
  // side nozzles: a short stub on each side of the nose and of the jet pipe, blowing straight out
  const sides = [];
  SIDE.forEach((P, pair) => {
    for (const sgn of [-1, 1]) {
      const g = new THREE.Group(); g.position.set(P.p[0], P.p[1], sgn * P.p[2]); g.rotation.y = sgn * Math.PI / 2; d.add(g);   // local -x = outward
      add(cylX(0.048, 0.036, 0.07, 20), hot, 0.0, 0, 0, g); add(cylX(0.043, 0.043, 0.01, 20), steel, -0.036, 0, 0, g);
      const gm = glowMat(); if (!ghost) keep(add(new THREE.CircleGeometry(0.032, 18), gm, -0.043, 0, 0, g)).rotation.y = -Math.PI / 2;
      const noz = new THREE.Group(); noz.position.set(-0.05, 0, 0); g.add(noz); collapse(g, false); sides.push({ noz, glowMat: gm, pair, sgn });
    }
  });
  const nozzles = [...lifts.map((l) => ({ noz: l.noz, r: 0.074 })), { noz: rearNoz, r: 0.12 }, ...sides.map((s) => ({ noz: s.noz, r: 0.05 }))];

  // ----- bodywork -----
  const at = (x, P) => P.map(([y, z]) => [x, y, z]);
  // the nose: a beak, creased along the brow
  add(body([
    at(1.115, [[0.938, 0], [0.936, 0.012], [0.930, 0.020], [0.930, 0.020], [0.922, 0.016], [0.916, 0.008], [0.915, 0]]),
    at(1.05, [[0.985, 0], [0.980, 0.045], [0.950, 0.092], [0.950, 0.092], [0.915, 0.085], [0.885, 0.045], [0.880, 0]]),
    at(0.93, [[1.050, 0], [1.038, 0.075], [0.975, 0.158], [0.975, 0.158], [0.905, 0.150], [0.850, 0.085], [0.842, 0]]),
    at(0.78, [[1.105, 0], [1.090, 0.088], [1.000, 0.198], [1.000, 0.198], [0.910, 0.190], [0.850, 0.110], [0.840, 0]]),
    at(0.62, [[1.120, 0], [1.105, 0.085], [1.010, 0.205], [1.010, 0.205], [0.930, 0.196], [0.890, 0.110], [0.880, 0]]),
    at(0.50, [[1.060, 0], [1.050, 0.070], [1.000, 0.180], [1.000, 0.180], [0.940, 0.175], [0.910, 0.100], [0.905, 0]]),
  ], { su: 6, sv: 5 }), paint);
  // twin lamps: slanted eyes under the brow, a blade of day light above each
  const eye = [[[1.060, 0.944, 0.050], [1.060, 0.912, 0.046]], [[1.010, 0.962, 0.112], [1.012, 0.915, 0.108]], [[0.935, 0.966, 0.164], [0.945, 0.925, 0.160]]];
  add(panel(eye, { thick: 0.004 }), black); add(panel(mirrorRows(eye), { thick: 0.004, flip: true }), black);
  const head = lampMat(7, 7.4, 8.2), brow = [[[1.066, 0.950, 0.048], [1.066, 0.942, 0.048]], [[1.013, 0.970, 0.113], [1.014, 0.960, 0.113]], [[0.915, 0.984, 0.176], [0.917, 0.975, 0.176]]];
  if (!ghost) { keep(add(panel(brow, { thick: 0.003 }), head)); keep(add(panel(mirrorRows(brow), { thick: 0.003, flip: true }), head)); for (const s of [-1, 1]) for (const [x, y, z] of [[1.022, 0.934, 0.094], [0.988, 0.941, 0.128]]) { const l = keep(add(new THREE.SphereGeometry(0.014, 12, 8), head, x, y, s * z)); l.scale.set(0.5, 1, 1); } }
  // the screen: a smoked double bubble
  add(panel([[1.0, 1.022, 0.095], [0.86, 1.128, 0.150], [0.72, 1.215, 0.165], [0.60, 1.262, 0.150]].map(([x, y, w]) => [-1, -0.6, 0, 0.6, 1].map((k) => [x - 0.045 * k * k, y - 0.115 * k * k + 0.008 * (1 - k * k), w * k])), { thick: 0.004, flip: true }), screen).castShadow = false;
  // side fairings: from the brow, round the core, down to the keel
  const fair = [
    [[0.985, 0.905, 0.120], [0.80, 0.930, 0.188], [0.56, 0.945, 0.200], [0.32, 0.935, 0.170]],
    [[0.970, 0.845, 0.136], [0.78, 0.850, 0.206], [0.53, 0.858, 0.224], [0.265, 0.850, 0.196]],
    [[0.925, 0.765, 0.140], [0.74, 0.755, 0.212], [0.48, 0.752, 0.238], [0.225, 0.765, 0.222]],
    [[0.925, 0.765, 0.140], [0.74, 0.755, 0.212], [0.48, 0.752, 0.238], [0.225, 0.765, 0.222]],
    [[0.835, 0.665, 0.112], [0.68, 0.650, 0.174], [0.455, 0.645, 0.206], [0.250, 0.640, 0.206]],
    [[0.660, 0.530, 0.092], [0.565, 0.515, 0.146], [0.400, 0.505, 0.186], [0.205, 0.500, 0.196]],
    [[0.545, 0.420, 0.064], [0.455, 0.390, 0.112], [0.300, 0.375, 0.150], [0.080, 0.372, 0.164]],
    [[0.470, 0.355, 0.022], [0.370, 0.312, 0.060], [0.200, 0.298, 0.088], [-0.070, 0.300, 0.096]],
  ];
  add(panel(fair, { su: 8, sv: 8, flip: true }), sideR); add(panel(mirrorRows(fair), { su: 8, sv: 8 }), sideL);
  { for (const [g, right] of [[d.children[d.children.length - 2].geometry, true], [d.children[d.children.length - 1].geometry, false]]) { const u = g.attributes.uv; if (right) for (let i = 0; i < u.count; i++) u.setX(i, 1 - u.getX(i)); } }
  // carbon: the gills behind the lamps, the winglets, the keel
  const lip = [[[0.330, 0.905, 0.196], [0.268, 0.915, 0.180]], [[0.290, 0.835, 0.222], [0.222, 0.835, 0.206]], [[0.262, 0.755, 0.246], [0.188, 0.748, 0.232]], [[0.278, 0.645, 0.224], [0.212, 0.630, 0.220]], [[0.250, 0.510, 0.206], [0.178, 0.500, 0.206]]];
  add(panel(lip, { thick: 0.006, metric: 40, flip: true }), carbon); add(panel(mirrorRows(lip), { thick: 0.006, metric: 40 }), carbon);
  const wing = [[[0.90, 0.905, 0.165], [0.86, 0.900, 0.250], [0.81, 0.880, 0.318], [0.79, 0.835, 0.330]], [[0.83, 0.925, 0.180], [0.80, 0.915, 0.255], [0.765, 0.893, 0.322], [0.755, 0.845, 0.334]], [[0.74, 0.915, 0.195], [0.735, 0.905, 0.258], [0.72, 0.885, 0.322], [0.715, 0.840, 0.333]]];
  add(panel(wing, { thick: 0.007, metric: 40, flip: true }), carbon); add(panel(mirrorRows(wing), { thick: 0.007, metric: 40 }), carbon);
  const wing2 = wing.map((r) => r.map(([x, y, z], j) => [x - 0.10, y - 0.15 + (j > 2 ? 0.02 : 0), z + 0.032 - j * 0.014])); add(panel(wing2, { thick: 0.006, metric: 40, flip: true }), carbon); add(panel(mirrorRows(wing2), { thick: 0.006, metric: 40 }), carbon);
  add(body([
    at(0.56, [[0.400, 0], [0.398, 0.03], [0.385, 0.05], [0.385, 0.05], [0.370, 0.03], [0.365, 0]]), at(0.38, [[0.390, 0], [0.385, 0.08], [0.350, 0.12], [0.350, 0.12], [0.292, 0.06], [0.282, 0]]),
    at(0.06, [[0.385, 0], [0.380, 0.10], [0.345, 0.145], [0.345, 0.145], [0.278, 0.07], [0.264, 0]]), at(-0.24, [[0.400, 0], [0.395, 0.08], [0.375, 0.125], [0.375, 0.125], [0.310, 0.06], [0.298, 0]]), at(-0.42, [[0.425, 0], [0.424, 0.03], [0.415, 0.06], [0.415, 0.06], [0.385, 0.03], [0.378, 0]]),
  ], { metric: 40 }), carbon);
  // the tank: high shoulders, deep cuts for the knees
  add(body([
    at(0.50, [[1.040, 0], [1.036, 0.050], [1.005, 0.090], [1.005, 0.090], [0.965, 0.092], [0.930, 0.06], [0.925, 0]]),
    at(0.38, [[1.140, 0], [1.132, 0.075], [1.070, 0.152], [1.070, 0.152], [0.985, 0.160], [0.930, 0.10], [0.925, 0]]),
    at(0.22, [[1.176, 0], [1.166, 0.085], [1.095, 0.182], [1.095, 0.182], [0.990, 0.160], [0.915, 0.12], [0.905, 0]]),
    at(0.06, [[1.158, 0], [1.148, 0.080], [1.075, 0.160], [1.075, 0.160], [0.970, 0.118], [0.900, 0.11], [0.890, 0]]),
    at(-0.08, [[1.085, 0], [1.076, 0.062], [1.020, 0.112], [1.020, 0.112], [0.945, 0.094], [0.900, 0.09], [0.890, 0]]),
    at(-0.18, [[1.000, 0], [0.996, 0.045], [0.970, 0.080], [0.970, 0.080], [0.930, 0.080], [0.905, 0.06], [0.900, 0]]),
  ], { su: 6, sv: 5 }), paint);
  add(panel([[0.36, 1.150, 0.028], [0.22, 1.184, 0.036], [0.06, 1.166, 0.032], [-0.07, 1.096, 0.020]].map(([x, y, w]) => [-1, 0, 1].map((k) => [x, y - 0.004 * k * k, w * k])), { thick: 0.004, flip: true }), black); add(cylZ(0.03, 0.01, 28), alu, 0.27, 1.181, 0).rotation.x = Math.PI / 2 - 0.0;
  // seat, and the tail: two blades with air between them, and the light across the end
  add(body([at(-0.12, [[0.985, 0], [0.980, 0.05], [0.955, 0.088], [0.925, 0.085], [0.915, 0]]), at(-0.26, [[0.962, 0], [0.962, 0.08], [0.940, 0.132], [0.912, 0.118], [0.905, 0]]), at(-0.42, [[0.968, 0], [0.970, 0.09], [0.948, 0.140], [0.918, 0.120], [0.912, 0]]), at(-0.55, [[1.020, 0], [1.016, 0.075], [0.985, 0.112], [0.945, 0.100], [0.935, 0]]), at(-0.60, [[1.050, 0], [1.045, 0.05], [1.02, 0.08], [0.99, 0.07], [0.98, 0]])]), rubber);
  add(body([
    at(-0.44, [[0.950, 0], [0.950, 0.06], [0.945, 0.135], [0.945, 0.135], [0.925, 0.11], [0.915, 0]]), at(-0.60, [[1.066, 0], [1.056, 0.06], [1.000, 0.135], [1.000, 0.135], [0.955, 0.095], [0.945, 0]]),
    at(-0.78, [[1.140, 0], [1.128, 0.055], [1.072, 0.118], [1.072, 0.118], [1.030, 0.075], [1.022, 0]]), at(-0.96, [[1.196, 0], [1.186, 0.045], [1.142, 0.090], [1.142, 0.090], [1.115, 0.055], [1.110, 0]]), at(-1.10, [[1.222, 0], [1.216, 0.030], [1.190, 0.060], [1.190, 0.060], [1.176, 0.036], [1.174, 0]]),
  ], { su: 5, sv: 5 }), paint);
  add(body([at(-0.60, [[1.069, 0], [1.064, 0.026], [1.052, 0.044], [1.052, 0.030], [1.045, 0]]), at(-0.78, [[1.143, 0], [1.139, 0.024], [1.126, 0.044], [1.12, 0.030], [1.115, 0]]), at(-0.96, [[1.199, 0], [1.196, 0.020], [1.184, 0.036], [1.18, 0.02], [1.175, 0]]), at(-1.09, [[1.223, 0], [1.221, 0.012], [1.212, 0.024], [1.21, 0.012], [1.205, 0]])], { sv: 3 }), white);
  { const u = [[[-0.58, 0.930, 0.10], [-0.62, 0.945, 0.03]], [[-0.76, 0.985, 0.10], [-0.78, 1.000, 0.02]], [[-0.98, 1.075, 0.060], [-0.99, 1.082, 0.01]]]; add(panel(u, { metric: 40, thick: 0.006, flip: true }), carbon); add(panel(mirrorRows(u), { metric: 40, thick: 0.006 }), carbon); }
  const tailLamp = lampMat(6, 0.25, 0.15); { const t = [[[-1.062, 1.163, 0.074], [-1.068, 1.150, 0.071]], [[-1.108, 1.170, 0.040], [-1.112, 1.156, 0.038]], [[-1.122, 1.173, 0.0], [-1.126, 1.158, 0.0]]]; if (!ghost) { keep(add(panel(t, { thick: 0.012, flip: true }), tailLamp)); keep(add(panel(mirrorRows(t), { thick: 0.012 }), tailLamp)); } }

  // ----- controls -----
  for (const s of [-1, 1]) {
    beam([0.505, 1.045, s * 0.11], [0.455, 1.030, s * 0.35], 0.0125, black); beam([0.482, 1.038, s * 0.235], [0.455, 1.030, s * 0.352], 0.019, rubber); add(cylZ(0.021, 0.02), alu, 0.4535, 1.0295, s * 0.36);
    add(sweep([[0.50, 1.040, s * 0.19, 0.008], [0.532, 1.036, s * 0.23, 0.0065], [0.515, 1.030, s * 0.33, 0.005]], { n: 8 }), black); add(sweep([[0.48, 1.03, s * 0.355, 0.008], [0.53, 1.03, s * 0.37, 0.007], [0.55, 1.03, s * 0.33, 0.006]], { n: 8 }), carbon);
    add(sweep([[0.70, 1.085, s * 0.16, 0.010, 0.008], [0.70, 1.125, s * 0.245, 0.010, 0.006], [0.665, 1.150, s * 0.300, 0.007, 0.006]], { n: 8 }), black); add(body([at(0.688, [[1.178, 0], [1.172, 0.045], [1.15, 0.062], [1.128, 0.045], [1.122, 0]]), at(0.655, [[1.180, 0], [1.174, 0.050], [1.15, 0.068], [1.126, 0.050], [1.120, 0]])]).translate(0, 0, s * 0.335), black); add(new THREE.CircleGeometry(0.056, 24).rotateY(-Math.PI / 2).scale(1, 0.48, 1), visor, 0.6535, 1.150, s * 0.335);
    add(panel([[[-0.10, 0.60, s * 0.172], [-0.13, 0.47, s * 0.186]], [[-0.18, 0.60, s * 0.170], [-0.20, 0.46, s * 0.186]], [[-0.27, 0.56, s * 0.158], [-0.27, 0.49, s * 0.170]]], { thick: 0.006, metric: 40, flip: s > 0 }), carbon); add(cylZ(0.0135, 0.085, 12), alu, -0.16, 0.475, s * 0.235);
  }
  add(box(0.012, 0.075, 0.15), black, 0.590, 1.075, 0).rotation.z = -0.75; { const t = add(new THREE.PlaneGeometry(0.138, 0.066), ghost ? ghostMat : new THREE.MeshBasicMaterial({ map: X.dash, color: 0xffffff }), 0.5825, 1.081, 0); t.rotation.set(0, -Math.PI / 2, 0); t.rotation.order = 'ZYX'; t.rotation.z = -0.75; t.geometry.attributes.uv.array.forEach((v, i, a) => { if (i % 2) a[i] = 1 - v; }); }
  // the flaps of the air brake lie against the tail
  const brakes = [-1, 1].map((s) => { const g = new THREE.Group(); g.position.set(-0.60, 0.985, s * 0.122); d.add(g); add(panel([[[0, 0.035, 0], [0, -0.045, 0]], [[-0.17, 0.075, -s * 0.008], [-0.15, -0.015, -s * 0.006]], [[-0.30, 0.115, -s * 0.024], [-0.27, 0.050, -s * 0.022]]], { thick: 0.007, metric: 40, flip: s > 0 }), carbon, 0, 0, 0, g); return g; });
  // the stand it rests on: folds up against the belly in flight
  const stand = [];
  for (const s of [-1, 1]) for (const k of [0, 2]) {
    const x = SKIDS[k][0], out = Math.abs(SKIDS[k][2]) - 0.1, g = new THREE.Group(); g.position.set(x * 0.7, 0.36, s * 0.1); d.add(g);
    beam([0, 0, 0], [x * 0.3, -0.34, s * out], 0.017, alu, g, 0.010); add(sweep([[x * 0.3 + 0.10, -0.335, s * out, 0.006, 0.018], [x * 0.3, -0.347, s * out, 0.010, 0.030], [x * 0.3 - 0.10, -0.335, s * out, 0.006, 0.018]], { n: 10 }), rubber, 0, 0, 0, g); collapse(g, !ghost); stand.push({ g, s, k: 0 });
  }

  // ----- rider: tucked in, knees in the cuts of the tank -----
  const rider = new THREE.Group(); rider.position.set(-0.34, 1.02, 0); d.add(rider);        // hips
  const torso = new THREE.Group(); rider.add(torso); torso.rotation.z = -1.10;
  add(sweep([[-0.03, -0.07, 0, 0.085, 0.120], [-0.02, 0.0, 0, 0.128, 0.162], [-0.005, 0.12, 0, 0.112, 0.146], [0.0, 0.26, 0, 0.125, 0.170], [-0.01, 0.38, 0, 0.128, 0.198], [-0.01, 0.46, 0, 0.100, 0.170], [0.0, 0.52, 0, 0.066, 0.080], [0.01, 0.58, 0, 0.058, 0.062]], { n: 28, su: 5 }), suit, 0, 0, 0, torso);
  add(body([[[-0.115, 0.30], [-0.120, 0.30], [-0.120, 0.30]], [[-0.150, 0.36], [-0.142, 0.36], [-0.110, 0.36]], [[-0.185, 0.45], [-0.168, 0.45], [-0.100, 0.45]], [[-0.175, 0.53], [-0.150, 0.53], [-0.080, 0.53]], [[-0.140, 0.56], [-0.120, 0.56], [-0.070, 0.56]]].map((r, i) => [[r[0][0], r[0][1], 0], [r[1][0], r[1][1], [0.02, 0.05, 0.062, 0.05, 0.02][i]], [r[2][0], r[2][1], [0.03, 0.075, 0.09, 0.07, 0.03][i]], [-0.05, r[2][1], 0]])), hide, 0, 0, 0, torso);       // the aerodynamic hump
  const headG = new THREE.Group(); headG.position.set(0.02, 0.66, 0); torso.add(headG); headG.rotation.z = 1.0;
  const hp = (x, P) => P.map(([y, z]) => [x, y, z]);
  add(body([hp(0.152, [[0.055, 0], [0.050, 0.03], [0.01, 0.052], [-0.045, 0.045], [-0.055, 0]]), hp(0.125, [[0.125, 0], [0.112, 0.055], [0.035, 0.094], [-0.050, 0.075], [-0.070, 0]]), hp(0.06, [[0.183, 0], [0.164, 0.072], [0.055, 0.122], [-0.050, 0.092], [-0.078, 0]]), hp(-0.02, [[0.200, 0], [0.180, 0.078], [0.065, 0.128], [-0.035, 0.098], [-0.066, 0]]), hp(-0.10, [[0.176, 0], [0.155, 0.068], [0.070, 0.110], [-0.010, 0.080], [-0.035, 0]]), hp(-0.155, [[0.118, 0], [0.108, 0.040], [0.072, 0.062], [0.040, 0.045], [0.030, 0]])], { su: 6, sv: 6 }), white, 0, 0, 0, headG);
  add(body([hp(0.13, [[0.128, 0], [0.126, 0.012], [0.118, 0.022], [0.11, 0]]), hp(0.06, [[0.187, 0], [0.185, 0.022], [0.172, 0.040], [0.16, 0]]), hp(-0.02, [[0.204, 0], [0.202, 0.026], [0.188, 0.048], [0.17, 0]]), hp(-0.10, [[0.181, 0], [0.178, 0.026], [0.164, 0.046], [0.14, 0]]), hp(-0.155, [[0.124, 0], [0.122, 0.018], [0.112, 0.032], [0.10, 0]])], { sv: 3 }), paint, 0, 0, 0, headG);
  const face = (rows, k, mat) => add(panel(rows.map(([y, X0, Z0]) => [-1.32, -0.88, -0.44, 0, 0.44, 0.88, 1.32].map((q) => [Math.cos(q) * X0 * k - 0.004, y - 0.008 * q * q, Math.sin(q) * Z0 * k])), { thick: 0.004, su: 4, sv: 4, flip: true }), mat, 0, 0, 0, headG);
  face([[0.140, 0.122, 0.112], [0.108, 0.152, 0.129], [0.068, 0.168, 0.136], [0.026, 0.166, 0.132]], 1.0, visor); face([[0.030, 0.171, 0.137], [0.018, 0.171, 0.136]], 1.0, black);
  add(panel([[0.160, -0.022], [0.160, -0.040]].map(([x, y]) => [-1, 0, 1].map((q) => [x - 0.012 * q * q, y, q * 0.034])), { thick: 0.004, flip: true }), black, 0, 0, 0, headG);
  add(body([hp(-0.06, [[0.196, 0], [0.190, 0.06], [0.176, 0.085], [0.17, 0]]), hp(-0.13, [[0.186, 0], [0.180, 0.065], [0.160, 0.095], [0.155, 0]]), hp(-0.195, [[0.166, 0], [0.162, 0.045], [0.150, 0.070], [0.148, 0]])], { sv: 3 }), black, 0, 0, 0, headG);
  collapse(headG, !ghost); collapse(torso, !ghost);
  for (const s of [-1, 1]) {
    add(sweep([[-0.36, 1.00, s * 0.095, 0.092, 0.080], [-0.20, 0.985, s * 0.165, 0.086, 0.076], [-0.02, 0.935, s * 0.215, 0.074, 0.066], [0.105, 0.885, s * 0.232, 0.060, 0.058]], { n: 18 }), hide);                    // thigh
    add(sweep([[0.115, 0.895, s * 0.232, 0.050, 0.052], [0.06, 0.78, s * 0.246, 0.062, 0.056], [-0.05, 0.655, s * 0.252, 0.056, 0.050], [-0.155, 0.535, s * 0.252, 0.040, 0.038]], { n: 18 }), hide);                 // shin
    add(sweep([[0.150, 0.925, s * 0.236, 0.018, 0.024], [0.160, 0.880, s * 0.240, 0.040, 0.046], [0.125, 0.800, s * 0.250, 0.030, 0.042], [0.10, 0.76, s * 0.252, 0.012, 0.022]], { n: 14 }), glove);                     // knee, its slider
    add(sweep([[-0.085, 0.635, s * 0.252, 0.056, 0.050], [-0.150, 0.555, s * 0.252, 0.046, 0.042], [-0.200, 0.490, s * 0.250, 0.040, 0.038]], { n: 16 }), hide);
    add(sweep([[-0.255, 0.478, s * 0.250, 0.030, 0.032], [-0.215, 0.482, s * 0.250, 0.046, 0.040], [-0.11, 0.482, s * 0.250, 0.031, 0.042], [-0.025, 0.486, s * 0.248, 0.018, 0.030]], { n: 16 }), glove);           // boot
    add(sweep([[0.00, 1.215, s * 0.150, 0.072, 0.068], [0.070, 1.200, s * 0.222, 0.066, 0.064], [0.17, 1.150, s * 0.290, 0.052, 0.050], [0.255, 1.095, s * 0.325, 0.046, 0.046]], { n: 18 }), hide);                       // upper arm
    add(sweep([[0.245, 1.102, s * 0.325, 0.044, 0.044], [0.33, 1.078, s * 0.324, 0.047, 0.044], [0.415, 1.055, s * 0.306, 0.034, 0.036]], { n: 18 }), hide);                                                             // forearm
    add(sweep([[0.03, 1.262, s * 0.175, 0.016, 0.034], [0.075, 1.246, s * 0.240, 0.032, 0.050], [0.14, 1.200, s * 0.285, 0.026, 0.044]], { n: 14 }), glove); add(new THREE.SphereGeometry(0.047, 16, 12), glove, 0.243, 1.098, s * 0.336).scale.set(1, 1, 0.7);
    add(sweep([[0.385, 1.082, s * 0.308, 0.040, 0.040], [0.43, 1.056, s * 0.302, 0.036, 0.042], [0.478, 1.044, s * 0.296, 0.030, 0.044], [0.496, 1.022, s * 0.294, 0.018, 0.040]], { n: 14 }), glove);                 // glove round the grip
  }

  // lights
  const lamp = (c, x, y, z, r = 0.02) => { const mat = lampMat(c.r, c.g, c.b); if (!ghost) keep(add(new THREE.SphereGeometry(r, 8, 6), mat, x, y, z)); return mat; };
  const navL = lamp(new THREE.Color(8, 0.2, 0.1), 0.45, 1.03, -0.373, 0.009), navR = lamp(new THREE.Color(0.2, 8, 0.4), 0.45, 1.03, 0.373, 0.009), strobe = lamp(new THREE.Color(9, 9, 9), -0.99, 1.207, 0, 0.010);
  collapse(d, !ghost);

  const cg0 = massProps(FUEL0).cg;
  return {
    root, nozzles, sides, design: d,
    inside(on) { torso.visible = !on; },                                          // seen through the rider's own eyes: no helmet and no back in the way
    update(b, time, lean = 0, dt = 1 / 60) {
      d.position.set(-b.mp.cg[0], -b.mp.cg[1], -b.mp.cg[2]);
      root.position.set(b.p[0], b.p[1], b.p[2]);
      root.quaternion.set(b.q[1], b.q[2], b.q[3], b.q[0]);
      const e = b.eng, sweepA = Math.max(b.tilt, Math.PI / 2) - Math.PI / 2;
      fan.rotation.x += e.N * 55 * dt;
      // the core shines with its power; each nozzle with the air that passes through it
      const heat = Math.max(0, e.N - 0.25) / 0.75, h2 = heat * heat, od = b.abOut;
      const flick = 0.92 + 0.08 * Math.sin(time * 47) * Math.sin(time * 13.1);
      coreGlow.color.setRGB((0.25 + 1.6 * h2 + 5 * od) * flick, (0.9 + 4.2 * h2 + 4 * od) * flick, (1.4 + 6.5 * h2 + 6 * od) * flick);
      for (let i = 0; i < 4; i++) {
        const l = lifts[i], f = Math.min(1, b.L[i] / 1600);
        l.g.rotation.z = sweepA + b.va[i];
        l.glowMat.color.setRGB(0.12 + h2 * 1.6 * f, 0.5 + h2 * 2.6 * f, 0.8 + h2 * 4.4 * f);
      }
      for (const s of sides) { const f = Math.min(1, Math.max(0, -s.sgn * b.sd[s.pair]) / (0.6 * SIDE_MAX)), k = 1 + 5 * b.kick; s.glowMat.color.setRGB(1.2 * f * k, 1.9 * f * k, 3.2 * f * k); }   // the exit on the right pushes the bike left
      rear.rotation.set(0, -b.ry, REAR.cant + b.rp);
      const fr = Math.min(1, b.R / 5000);
      for (const pv of petals) pv.rotation.z = 0.19 - 0.13 * od;                 // the nozzle opens for the overdrive
      const warm = 0.35 + 0.65 * heat;                                             // (a turning engine is never dark inside: embers at rest, white under load)
      rearGlow.color.setRGB(0.75 * warm + h2 * 1.2 * fr + od * 7, 0.20 * warm + h2 * 1.9 * fr + od * 6, 0.05 * warm + h2 * 3.2 * fr + od * 11);
      throat.color.setRGB((2.6 * warm + 2 * fr + 6 * od) * flick, (1.15 * warm + 2.6 * fr + 6 * od) * flick, (0.35 * warm + 4 * fr + 9 * od) * flick);
      if (!ghost) ringLamp.color.setRGB(b.brake > 0.3 ? 14 : 4.2, 0.12, 0.07);
      brakes[0].rotation.y = -b.brake * 1.0; brakes[1].rotation.y = b.brake * 1.0;
      const down = b.agl < 2.5 ? 1 : 0;
      for (const st of stand) { st.k += (down - st.k) * Math.min(1, dt * 4); st.g.rotation.x = st.s * (1 - st.k) * 1.25; st.g.scale.setScalar(0.35 + 0.65 * st.k); }
      if (!ghost) tailLamp.color.setRGB(b.brake > 0.3 ? 16 : 5, 0.2, 0.12);
      // rider leans into the turn and tucks at speed
      torso.rotation.x += (lean * 0.32 - torso.rotation.x) * 0.1;
      const tuck = Math.min(1, b.airspeed / 70);
      torso.rotation.z += (-1.10 - 0.10 * tuck - torso.rotation.z) * 0.08;
      headG.rotation.z = 1.0 + 0.10 * tuck; headG.rotation.y = -lean * 0.4;
      const blink = (time * 1.1) % 1;
      strobe.color.setScalar(blink < 0.06 || (blink > 0.14 && blink < 0.2) ? 14 : 0.05);
      if (!ghost) { navL.color.setRGB(8, 0.2, 0.1); navR.color.setRGB(0.2, 8, 0.4); }
    },
    // show the ghost of the best run: pose = [x,y,z,qw,qx,qy,qz]
    setPose(pose) { root.position.set(pose[0], pose[1], pose[2]); root.quaternion.set(pose[4], pose[5], pose[6], pose[3]).normalize(); d.position.set(-cg0[0], -cg0[1], -cg0[2]); },
  };
}
export { SKIDS };
