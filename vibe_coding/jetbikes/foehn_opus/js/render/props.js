// Landing pads (the buildings are in render/swiss.js), and the check-point rings of the current event.
import * as THREE from '../../lib/three.module.min.js';
import { T, groundAt } from '../sim/terrain.js';

function canvasTex(w, h, draw, repeat) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; }
  return t;
}
function padTex(label) {
  return canvasTex(512, 512, (g, w) => {
    const c = w / 2;
    g.clearRect(0, 0, w, w);
    g.fillStyle = '#3a3d40'; g.beginPath(); g.arc(c, c, c - 4, 0, 7); g.fill();
    for (let i = 0; i < 900; i++) { g.fillStyle = `rgba(${i % 2 ? 255 : 0},${i % 2 ? 255 : 0},${i % 2 ? 255 : 0},0.035)`; g.fillRect((i * 97) % w, (i * 53) % w, 5, 5); }
    g.strokeStyle = '#f2c230'; g.lineWidth = 16; g.beginPath(); g.arc(c, c, c - 26, 0, 7); g.stroke();
    g.strokeStyle = '#e8e8e8'; g.lineWidth = 8; g.beginPath(); g.arc(c, c, c * 0.52, 0, 7); g.stroke();
    g.fillStyle = '#f0f0f0'; g.font = 'bold 200px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(label, c, c + 12);
  });
}

export function buildProps(scene) {
  const group = new THREE.Group();
  const mk = (geo, mat, x, y, z, parent) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = true; m.receiveShadow = true; parent.add(m); return m; };
  // pads
  const padGeo = new THREE.CircleGeometry(1, 48); padGeo.rotateX(-Math.PI / 2);
  for (const [name, p] of Object.entries(T.meta.pads)) {
    const r = name === 'village' ? 16 : Math.min(p[3] * 0.62, 18);
    const m = new THREE.Mesh(padGeo, new THREE.MeshStandardMaterial({ map: padTex(name === 'base' ? 'F' : 'H'), transparent: true, roughness: 0.9, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }));
    m.scale.set(r, 1, r); m.position.set(p[0], p[1] + 0.06, p[2]); m.receiveShadow = true; m.renderOrder = 1;
    group.add(m);
  }
  // wooden pier
  const pier = T.meta.pads.pier;
  mk(new THREE.BoxGeometry(34, 0.5, 34), new THREE.MeshStandardMaterial({ color: 0x6b4a2e, roughness: 0.9 }), pier[0], pier[1] - 0.3, pier[2], group);
  scene.add(group);
  return { group };
}

// ---------- check-points ----------
export class Gates {
  constructor(scene) {
    this.group = new THREE.Group(); scene.add(this.group);
    this.items = [];
    this.matNext = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.0, 1.3, 0.2), toneMapped: false });
    this.matLater = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.25, 1.1, 1.6), transparent: true, opacity: 0.55, toneMapped: false });
    this.matFinish = new THREE.MeshBasicMaterial({ color: new THREE.Color(2.6, 2.6, 2.6), toneMapped: false });
    this.matBeam = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.6, 0.8, 0.15), transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false });
    this.matDisc = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.2, 0.5, 0.08), transparent: true, opacity: 0.10, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false });
    this.beam = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 12, 1, true), this.matBeam); this.beam.visible = false; scene.add(this.beam);
  }
  setEvent(build) {
    for (const it of this.items) { this.group.remove(it.obj); it.obj.traverse((o) => o.geometry && o.geometry.dispose()); }
    this.items = [];
    const up = new THREE.Vector3(0, 0, 1);
    build.real.forEach((c, i) => {
      if (c.type === 'target') return;                // balloons are drawn by render/targets.js
      const obj = new THREE.Group();
      obj.position.set(c.p[0], c.p[1], c.p[2]);
      let ring, disc = null;
      if (c.type === 'ring') {
        ring = new THREE.Mesh(new THREE.TorusGeometry(c.r, 0.3, 10, 64), this.matLater);
        obj.quaternion.setFromUnitVectors(up, new THREE.Vector3(c.n[0], c.n[1], c.n[2]));
        disc = new THREE.Mesh(new THREE.CircleGeometry(c.r - 0.4, 40), this.matDisc); obj.add(disc);
        // four inward ticks
        for (let k = 0; k < 4; k++) { const t = new THREE.Mesh(new THREE.BoxGeometry(0.35, 2.2, 0.35), this.matLater); const a = k * Math.PI / 2 + Math.PI / 4; t.position.set(Math.cos(a) * (c.r - 1.2), Math.sin(a) * (c.r - 1.2), 0); t.rotation.z = a - Math.PI / 2; obj.add(t); t.userData.tick = true; }
      } else {
        ring = new THREE.Mesh(new THREE.TorusGeometry(c.r, 0.3, 8, 56), this.matLater); ring.rotation.x = Math.PI / 2; ring.position.y = 0.4;
      }
      obj.add(ring);
      this.group.add(obj);
      this.items.push({ obj, ring, disc, c, i });
    });
  }
  update(game, t) {
    const cur = game.cp;
    this.beam.visible = false;
    for (const it of this.items) {
      const d = it.i - cur;
      it.obj.visible = d >= 0 && d <= 3 && game.state !== 'finished';
      if (!it.obj.visible) continue;
      const next = d === 0;
      const mat = next ? (it.c.finish || it.i === this.items.length - 1 ? this.matFinish : this.matNext) : this.matLater;
      it.obj.traverse((o) => { if (o.isMesh && o !== it.disc) o.material = mat; });
      if (it.disc) it.disc.visible = next;
      const s = next ? 1 + 0.03 * Math.sin(t * 6) : 1;
      it.ring.scale.setScalar(s);
      if (next) {
        // a light beam marks the next check-point from afar
        // (a landing under the earth: a thin beam up the shaft and out of its mouth, and none at all under a roof)
        const h = it.c.type === 'land' ? 260 : 190, rr = it.c.type !== 'land' ? 1.2 : it.c.under ? 1.4 : it.c.r;
        this.beam.visible = !(it.c.under && it.c.top === undefined); this.beam.scale.set(rr, h, rr);
        this.beam.position.set(it.c.p[0], it.c.p[1] + (it.c.type === 'land' ? h / 2 : it.c.r + h / 2), it.c.p[2]);
      }
    }
    this.matNext.color.setRGB(3.0 + 0.8 * Math.sin(t * 6), 1.3, 0.2);
  }
}
