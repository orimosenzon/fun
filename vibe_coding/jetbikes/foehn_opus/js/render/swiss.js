// Draws the villages, farms, viaduct, castle, ruins and the tournament that sim/swiss.js laid out.
import * as THREE from '../../lib/three.module.min.js';
import { U } from './env.js';
import { T, groundAt } from '../sim/terrain.js';
import { S } from '../sim/scenery.js';
import { W, MODELS } from '../sim/swiss.js';
import { M, hex, Stuff, still, many, night } from './stuff.js';
import { viaduct, cableway, lakeCastle, ruin, tournament } from './works.js';
import { chalet, hut, barn, church, fountain, hangar, controlTower, leafTree } from './chalets.js';

const build = (fn, ...a) => { const B = new Stuff(); fn(B, ...a); return B.geometry(); };
// Many copies of one thing in two finenesses. Every frame the near ones go into one mesh, the far
// ones into the other, what is behind the camera into neither.
export class Crowd {
  constructor(scene, hi, lo, items, { near = 260, far = 6500, leafy = false, tints = false } = {}) {
    this.near = near; this.far = far; this.items = items; this.hi = many(hi, items.length, leafy); this.lo = many(lo || hi, items.length, leafy); this.hi.count = this.lo.count = 0; this.lo.castShadow = !!leafy; scene.add(this.hi, this.lo);
    const o = new THREE.Object3D(); for (const q of items) { o.position.set(q.x, q.y, q.z); o.rotation.set(0, q.yaw || 0, 0); o.scale.set(q.s || 1, q.sy || q.s || 1, q.s || 1); o.updateMatrix(); q.M = o.matrix.toArray(new Float32Array(16)); }
  }
  update(cam, k = 1) {
    const p = cam.position, e = cam.matrixWorld.elements, fx = -e[8], fy = -e[9], fz = -e[10], near = this.near * k, far = this.far * k; let a = 0, b = 0;
    for (const q of this.items) {
      const dx = q.x - p.x, dy = q.y - p.y, dz = q.z - p.z, d = Math.sqrt(dx * dx + dy * dy + dz * dz); if (d > far || (d > 160 && dx * fx + dy * fy + dz * fz < d * 0.25 - 20)) continue;
      const m = d < near ? this.hi : this.lo, i = d < near ? a++ : b++; m.instanceMatrix.array.set(q.M, i * 16); if (q.tint) m.geometry.attributes.aTint.array.set(q.tint, i * 4);
    }
    for (const [m, n] of [[this.hi, a], [this.lo, b]]) { m.count = n; m.visible = n > 0; if (!n) continue; const x = m.instanceMatrix; x.clearUpdateRanges(); x.addUpdateRange(0, n * 16); x.needsUpdate = true; const t = m.geometry.attributes.aTint; t.clearUpdateRanges(); t.addUpdateRange(0, n * 4); t.needsUpdate = true; }
  }
}

export function buildSwiss(scene) {
  const crowds = [], group = new THREE.Group(); scene.add(group);
  const at = (o, fn, ...a) => { const B = new Stuff(); fn(B, ...a); const m = still(B); m.position.set(o.x, o.y, o.z); m.rotation.y = o.yaw || 0; m.updateMatrix(); group.add(m); return m; };
  const kinds = { chalet, hut, barn };
  for (const k in kinds) MODELS[k].forEach((dims, i) => { const items = S.props.filter((p) => (p.type === k) && p.model === i).map((p) => ({ x: p.x, y: p.y - 0.05, z: p.z, yaw: p.yaw })); if (items.length) crowds.push(new Crowd(scene, build(kinds[k], i, dims, false), build(kinds[k], i, dims, true), items, { near: 330, far: 7000 })); });
  for (const p of S.props) {
    if (p.type === 'church') at(p, church, p.w, p.d, p.h * 1.45, p.steeple); else if (p.type === 'well') at(p, fountain); else if (p.type === 'hangar') at(p, hangar, p.w, p.d, p.h); else if (p.type === 'tower') at(p, controlTower, p.w, p.d, p.h);
    else if (p.type === 'boathouse') at(p, barn, 1, [p.w, p.d, p.h * 1.45]);
  }
  group.add(viaduct(), cableway(), lakeCastle(), tournament(), ...W.ruins.map(ruin));
  const g = (h) => [0.75 + 0.55 * h, 0.78 + 0.22 * ((h * 7) % 1), 0.8 + 0.4 * ((h * 13) % 1), 1];
  crowds.push(new Crowd(scene, build(leafTree, 150, 0.085), build(leafTree, 46, 0.15), W.trees.map(([x, y, z, h], i) => ({ x, y, z, s: h, yaw: i * 2.4, tint: g((i * 0.618) % 1) })), { near: 170, far: 3800, leafy: true }));
  return { group, crowds, setNight(k) { night.value = k; }, update(cam, k) { for (const c of crowds) c.update(cam, k); } };
}
