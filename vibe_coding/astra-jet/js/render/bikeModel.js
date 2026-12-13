// The F-5 and its rider, built from primitives in the design frame of the physics
// (x forward, y up, z right; origin on the ground under the bike). It is a motorcycle with the
// wheels taken away: fork, fairing, tank, seat, swing arm. Where the wheels were there are two
// hubs with a pair of lift nozzles each, where the exhaust was there is the rear nozzle, and
// between the rider's knees the fusion core. No wing, no fin. The nozzles move with the simulated
// actuators and glow with the air that really leaves them.
import * as THREE from '../../lib/three.module.min.js';
import { LIFT, REAR, SIDE, SIDE_MAX, ENG, INTAKE, SKIDS, massProps, FUEL0 } from '../sim/bike.js';

export function buildBike(ghost = false, tint = 0x66ddff) {       // (a ghost is see-through in one colour: cyan for your own record, orange for a friend's)
  const root = new THREE.Group();          // origin = centre of gravity
  const d = new THREE.Group(); root.add(d);  // design frame, shifted by -cg every frame
  const M = (o) => (ghost ? new THREE.MeshBasicMaterial({ color: tint, transparent: true, opacity: 0.22, depthWrite: false }) : o);
  const paint = M(new THREE.MeshPhysicalMaterial({ color: 0xeaf2f8, roughness: 0.3, metalness: 0.55, clearcoat: 1, clearcoatRoughness: 0.06 }));
  const blue = M(new THREE.MeshPhysicalMaterial({ color: 0x124366, roughness: 0.3, metalness: 0.3, clearcoat: 1, clearcoatRoughness: 0.08 }));
  const can = M(new THREE.MeshStandardMaterial({ color: 0xb9bdc4, roughness: 0.24, metalness: 1.0 }));
  const accent = M(new THREE.MeshPhysicalMaterial({ color: 0xff621b, roughness: 0.35, metalness: 0.1, clearcoat: 1, clearcoatRoughness: 0.1 }));
  const carbon = M(new THREE.MeshStandardMaterial({ color: 0x17181b, roughness: 0.45, metalness: 0.4 }));
  const steel = M(new THREE.MeshStandardMaterial({ color: 0x8d9299, roughness: 0.3, metalness: 0.9 }));
  const gold = M(new THREE.MeshStandardMaterial({ color: 0xfbb337, roughness: 0.3, metalness: 1.0 }));
  const hot = M(new THREE.MeshStandardMaterial({ color: 0x4a4650, roughness: 0.4, metalness: 0.95 }));
  const dark = M(new THREE.MeshStandardMaterial({ color: 0x0b0c0e, roughness: 0.7, metalness: 0.3 }));
  const rubber = M(new THREE.MeshStandardMaterial({ color: 0x0c0c0d, roughness: 0.9 }));
  const suit = M(new THREE.MeshStandardMaterial({ color: 0x132234, roughness: 0.7 }));
  const suit2 = M(new THREE.MeshStandardMaterial({ color: 0xff621b, roughness: 0.7 }));
  const helmet = M(new THREE.MeshPhysicalMaterial({ color: 0x081c31, roughness: 0.25, clearcoat: 1 }));
  const visor = M(new THREE.MeshPhysicalMaterial({ color: 0x23a9d5, roughness: 0.08, metalness: 1.0 }));

  const all = [];
  const add = (geo, mat, x, y, z, parent = d) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = !ghost; m.receiveShadow = !ghost; parent.add(m); all.push(m); return m; };
  const box = (sx, sy, sz) => new THREE.BoxGeometry(sx, sy, sz);
  const cylX = (r0, r1, len, seg = 16) => { const g = new THREE.CylinderGeometry(r0, r1, len, seg); g.rotateZ(-Math.PI / 2); return g; };   // axis along +x, r0 at +x end
  const cylZ = (r, len, seg = 20) => { const g = new THREE.CylinderGeometry(r, r, len, seg); g.rotateX(Math.PI / 2); return g; };              // axis along z
  const ell = (rx, ry, rz) => { const g = new THREE.SphereGeometry(1, 20, 14); g.scale(rx, ry, rz); return g; };
  const tube = (r0, r1, len, mat) => { const g = new THREE.CylinderGeometry(r0, r1, len, 24, 1, true); g.rotateZ(-Math.PI / 2); const m = mat.clone(); m.side = THREE.DoubleSide; return [g, m]; };
  const glowMat = () => new THREE.MeshBasicMaterial({ color: new THREE.Color(0, 0, 0), toneMapped: false });
  // a beam or a limb between two points
  const beam = (a, b, r, mat, parent = d, capsule = false) => {
    const va = new THREE.Vector3(...a), vb = new THREE.Vector3(...b), len = va.distanceTo(vb);
    const m = add(capsule ? new THREE.CapsuleGeometry(r, Math.max(0.01, len - 2 * r), 4, 8) : new THREE.CylinderGeometry(r, r, len, 10), mat, 0, 0, 0, parent);
    m.position.copy(va).add(vb).multiplyScalar(0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), vb.clone().sub(va).normalize());
    return m;
  };
  // bodywork: a side profile (x, y) extruded across the bike
  const prof = (pts, width, bev = 0.02) => {
    const sh = new THREE.Shape(); sh.moveTo(pts[0][0], pts[0][1]); for (let i = 1; i < pts.length; i++) sh.lineTo(pts[i][0], pts[i][1]);
    const g = new THREE.ExtrudeGeometry(sh, { depth: Math.max(0.002, width - 2 * bev), bevelEnabled: true, bevelThickness: bev, bevelSize: bev, bevelSegments: 3 });
    g.translate(0, 0, -(width - 2 * bev) / 2); return g;
  };

  const EY = ENG.axisY, HUBY = 0.34, FX = LIFT[0].p[0], RX = LIFT[2].p[0];

  // ----- the fusion core: a drum between the rider's knees, like the engine of a motorcycle -----
  add(cylZ(0.2, 0.3, 28), carbon, 0.02, EY, 0);
  for (const s of [-1, 1]) {
    add(cylZ(0.17, 0.035, 28), steel, 0.02, EY, s * 0.165);                       // end bells
    add(cylZ(0.075, 0.03, 20), gold, 0.02, EY, s * 0.19);
    for (let k = 0; k < 10; k++) { const a = k / 10 * Math.PI * 2; add(cylZ(0.012, 0.02, 6), steel, 0.02 + Math.cos(a) * 0.135, EY + Math.sin(a) * 0.135, s * 0.185); }   // bolts
  }
  for (let k = -2; k <= 2; k++) add(cylZ(0.213, 0.012, 28), steel, 0.02, EY, k * 0.05);   // cooling ribs around the field coils
  // the window into the core: a ring that shines with the reactor's power
  const coreGlow = glowMat();
  if (!ghost) for (const s of [-1, 1]) { const g = new THREE.TorusGeometry(0.115, 0.013, 8, 28); const r = add(g, coreGlow, 0.02, EY, s * 0.186); r.castShadow = false; }
  // compressor in front of it, fed by the intake in the nose
  add(cylX(0.1, 0.14, 0.4, 20), steel, 0.4, EY + 0.08, 0).rotation.z = 0.15;
  { const [g, m] = tube(0.105, 0.1, 0.2, blue); add(g, m, INTAKE[0] - 0.2, INTAKE[1] + 0.03, 0); }
  { const [g, m] = tube(0.096, 0.09, 0.2, dark); add(g, m, INTAKE[0] - 0.2, INTAKE[1] + 0.03, 0).castShadow = false; }
  const fan = new THREE.Group(); fan.position.set(INTAKE[0] - 0.2, INTAKE[1] + 0.03, 0); fan.scale.setScalar(0.72); d.add(fan);
  for (let k = 0; k < 11; k++) { const bl = add(box(0.01, 0.105, 0.045), steel, 0, 0, 0, fan); bl.geometry.translate(0, 0.066, 0); bl.rotation.x = k / 11 * Math.PI * 2; bl.rotation.y = 0.5; bl.castShadow = false; }
  { const sp = add(new THREE.ConeGeometry(0.04, 0.1, 12), accent, 0.05, 0, 0, fan); sp.rotation.z = -Math.PI / 2; }
  // exhaust: from the core, under the seat, to the rear nozzle
  // The main engine: a jet pipe the size of a fighter's, slung under the tail. A polished can,
  // then the nozzle: a ring of petals that open when the overdrive lights.
  const RY = REAR.p[1], RXN = REAR.p[0] + 0.25;                                        // the nozzle swivels about (RXN, RY)
  beam([-0.16, EY + 0.02, 0], [-0.46, RY, 0], 0.07, hot);
  add(cylX(0.07, 0.165, 0.16, 28), hot, -0.52, RY, 0);                                 // diffuser cone
  add(cylX(0.165, 0.165, -0.6 - RXN, 32), can, (RXN - 0.6) / 2, RY, 0);   // the can
  for (const x of [-0.62, (RXN - 0.6) / 2, RXN - 0.03]) add(cylX(0.172, 0.172, 0.03, 32), x === RXN - 0.03 ? dark : steel, x, RY, 0);
  for (const s of [-1, 1]) beam([-0.62, 0.93, s * 0.07], [-0.7, RY + 0.15, s * 0.07], 0.014, steel);   // hangers from the sub-frame
  const rear = new THREE.Group(); rear.position.set(RXN, RY, 0); d.add(rear);
  { const [g, m] = tube(0.15, 0.118, 0.25, dark); add(g, m, -0.125, 0, 0, rear).castShadow = false; }     // liner you look into
  const petals = [];
  for (let k = 0; k < 18; k++) {
    const ring = new THREE.Group(); ring.rotation.x = k / 18 * Math.PI * 2; rear.add(ring);
    const pv = new THREE.Group(); pv.position.set(0, 0.166, 0); ring.add(pv);
    add(box(0.26, 0.011, 0.062), hot, -0.13, 0, 0, pv).castShadow = false;
    add(box(0.05, 0.014, 0.03), steel, -0.035, 0.006, 0, pv).castShadow = false;       // actuator link
    petals.push(pv);
  }
  const rearGlow = glowMat();
  if (!ghost) {
    const lip = add(new THREE.TorusGeometry(0.106, 0.008, 6, 32), rearGlow, -0.249, 0, 0, rear);
    lip.rotation.y = -Math.PI/2; lip.castShadow = false;
    const g1 = add(new THREE.CircleGeometry(0.14, 24), rearGlow, 0.0, 0, 0, rear); g1.rotation.y = -Math.PI / 2; g1.castShadow = false;
    for (let k = 0; k < 4; k++) { const v = add(box(0.012, 0.28, 0.016), dark, -0.012, 0, 0, rear); v.rotation.x = k / 4 * Math.PI; v.castShadow = false; }   // flame holder
    add(new THREE.SphereGeometry(0.04, 10, 8), dark, -0.012, 0, 0, rear).castShadow = false;
  }
  const rearNoz = new THREE.Group(); rearNoz.position.set(-0.25, 0, 0); rear.add(rearNoz);      // plume attaches here, exhaust along -x
  beam([0.2, 0.42, 0], [FX - 0.05, HUBY + 0.02, 0], 0.045, hot); beam([-0.14, 0.42, 0], [RX + 0.05, HUBY + 0.02, 0], 0.045, hot);   // ducts to the two hubs

  // ----- frame, fork and swing arm -----
  for (const s of [-1, 1]) {
    beam([0.30, 0.88, s * 0.13], [-0.2, 0.62, s * 0.15], 0.026, steel);               // frame spar
    beam([-0.2, 0.62, s * 0.15], [-0.62, 0.9, s * 0.09], 0.018, steel);               // seat sub-frame
    beam([0.52, 1.03, s * 0.11], [FX, HUBY, s * 0.11], 0.026, gold);                  // fork leg
    beam([0.61, 0.76, s * 0.11], [FX, HUBY, s * 0.11], 0.033, steel);                 // fork slider
    beam([-0.2, 0.56, s * 0.13], [RX, HUBY, s * 0.13], 0.035, steel);                 // swing arm
  }
  add(cylZ(0.035, 0.3, 12), steel, 0.52, 1.03, 0);                                    // yoke
  beam([-0.3, 0.8, 0], [-0.52, 0.5, 0], 0.022, gold);                                 // rear shock
  // where the wheels were: an axle, and a lift engine at each end of it, swinging fore-aft
  for (const x of [FX, RX]) add(cylZ(0.04, 0.4, 16), steel, x, HUBY, 0);
  const lifts = LIFT.map((P) => {
    const g = new THREE.Group(); g.position.set(P.p[0], HUBY, P.p[2]); d.add(g);
    add(new THREE.CylinderGeometry(0.094, 0.094, 0.25, 20), can, 0, 0.065, 0, g);
    add(new THREE.SphereGeometry(0.094, 20, 8, 0, Math.PI * 2, 0, Math.PI / 2), can, 0, 0.19, 0, g).scale.set(1, 0.45, 1);
    for (const y of [0.15, -0.045]) add(new THREE.CylinderGeometry(0.099, 0.099, 0.022, 20), y > 0 ? accent : steel, 0, y, 0, g);
    add(new THREE.CylinderGeometry(0.1, 0.084, 0.075, 20), dark, 0, -0.088, 0, g);
    for (let k = 0; k < 12; k++) { const a = k / 12 * Math.PI * 2; add(box(0.012, 0.07, 0.03), hot, Math.cos(a) * 0.094, -0.088, Math.sin(a) * 0.094, g).rotation.y = -a; }
    const gm = glowMat();
    if (!ghost) { const gl = add(new THREE.CircleGeometry(0.076, 18), gm, 0, -0.127, 0, g); gl.rotation.x = Math.PI / 2; gl.castShadow = false; }
    const noz = new THREE.Group(); noz.position.set(0, P.p[1] - HUBY, 0); noz.rotation.z = Math.PI / 2; g.add(noz);   // local -x = straight down
    return { g, noz, glowMat: gm };
  });
  // side nozzles: a short stub on each side of the nose and of the jet pipe, blowing straight out
  const sides = [];
  SIDE.forEach((P, pair) => {
    for (const sgn of [-1, 1]) {
      const g = new THREE.Group(); g.position.set(P.p[0], P.p[1], sgn * P.p[2]); g.rotation.y = sgn * Math.PI / 2; d.add(g);   // local -x = outward
      add(cylX(0.05, 0.04, 0.09, 14), hot, 0.0, 0, 0, g).castShadow = false;
      add(cylX(0.047, 0.047, 0.016, 14), steel, -0.045, 0, 0, g).castShadow = false;
      const gm = glowMat();
      if (!ghost) { const gl = add(new THREE.CircleGeometry(0.036, 14), gm, -0.054, 0, 0, g); gl.rotation.y = -Math.PI / 2; gl.castShadow = false; }
      const noz = new THREE.Group(); noz.position.set(-0.05, 0, 0); g.add(noz);
      sides.push({ noz, glowMat: gm, pair, sgn });
    }
  });
  const nozzles = [...lifts.map((l) => ({ noz: l.noz, r: 0.074 })), { noz: rearNoz, r: 0.12 }, ...sides.map((s) => ({ noz: s.noz, r: 0.05 }))];

  // ----- bodywork -----
  add(prof([[0.99, 0.93], [0.94, 1.04], [0.74, 1.15], [0.46, 1.09], [0.42, 0.92], [0.62, 0.85], [0.88, 0.85]], 0.34, 0.04), paint, 0, 0, 0);          // nose fairing
  add(prof([[0.96, 0.9], [0.88, 0.87], [0.64, 0.87], [0.5, 0.93], [0.9, 0.94]], 0.36, 0.015), accent, 0, 0, 0);                                         // its stripe
  for (const s of [-1, 1]) {                                                                                                                          // side fairings, open around the core
    add(prof([[0.66, 0.88], [0.44, 0.96], [0.26, 0.9], [0.2, 0.74], [0.3, 0.6], [0.24, 0.47], [0.5, 0.45], [0.64, 0.56], [0.72, 0.72]], 0.03, 0.012), paint, 0, 0, s * 0.17);
    add(prof([[0.64, 0.56], [0.5, 0.45], [0.24, 0.47], [-0.12, 0.38], [-0.2, 0.33], [0.5, 0.31], [0.66, 0.42]], 0.032, 0.012), blue, 0, 0, s * 0.165);
    add(prof([[0.6, 0.6], [0.34, 0.53], [0.3, 0.49], [0.56, 0.52]], 0.034, 0.008), accent, 0, 0, s * 0.172);
  }
  add(prof([[0.54, 0.4], [0.5, 0.31], [-0.22, 0.31], [-0.3, 0.38], [-0.2, 0.41]], 0.3, 0.03), blue, 0, 0, 0);                                         // belly pan
  add(prof([[0.44, 1.05], [0.3, 1.12], [0.06, 1.1], [-0.1, 0.99], [-0.14, 0.9], [0.42, 0.9]], 0.3, 0.05), paint, 0, 0, 0);                              // tank
  add(prof([[0.36, 1.1], [0.3, 1.135], [0.08, 1.115], [-0.04, 1.04]], 0.1, 0.012), accent, 0, 0, 0);
  add(prof([[-0.1, 0.96], [-0.14, 0.89], [-0.56, 0.9], [-0.58, 0.97], [-0.34, 0.94]], 0.25, 0.03), rubber, 0, 0, 0);                                    // seat
  add(prof([[-0.5, 0.9], [-0.56, 0.99], [-1.04, 1.2], [-1.07, 1.15], [-0.76, 0.97]], 0.2, 0.035), paint, 0, 0, 0);                                      // tail, kicked up over the jet pipe
  add(prof([[-0.62, 1.02], [-1.02, 1.205], [-1.04, 1.18], [-0.7, 1.0]], 0.21, 0.01), blue, 0, 0, 0);
  const head = new THREE.MeshBasicMaterial({ color: new THREE.Color(6, 5.4, 4.2), toneMapped: false });
  if (!ghost) for (const s of [-1, 1]) add(ell(0.02, 0.03, 0.05), head, 0.975, 0.97, s * 0.075);   // twin head lamps
  // Dash and foot pegs
  for (const s of [-1, 1]) {
    beam([-0.2, 0.6, s * 0.14], [-0.16, 0.46, s * 0.23], 0.012, steel); add(cylZ(0.014, 0.1, 8), steel, -0.16, 0.46, s * 0.26);
  }
  add(box(0.02, 0.08, 0.16), new THREE.MeshBasicMaterial({ color: ghost ? tint : 0x0a2a33 }), 0.58, 1.1, 0).rotation.z = -0.6;
  // air brake petals on the tail
  const brakes = [-1, 1].map((s) => { const g = new THREE.Group(); g.position.set(-0.56, 0.95, s * 0.115); d.add(g); add(box(0.3, 0.1, 0.012), carbon, -0.15, 0, 0, g); return g; });
  // the stand it rests on: folds up against the belly in flight
  const stand = [];
  for (const s of [-1, 1]) for (const k of [0, 2]) {
    const x = SKIDS[k][0], out = Math.abs(SKIDS[k][2]) - 0.1, g = new THREE.Group(); g.position.set(x * 0.7, 0.36, s * 0.1); d.add(g);
    beam([0, 0, 0], [x * 0.3, -0.34, s * out], 0.017, steel, g);
    add(box(0.16, 0.02, 0.06), rubber, x * 0.3, -0.348, s * out, g);
    stand.push({ g, s, k: 0 });
  }

  // MX body kit. Angular plastics, upswept high fenders, exposed fork,
  // hand guards, a ventilated skid plate and a wrapped, ribbed saddle.
  const tailStrip=ghost?accent:new THREE.MeshBasicMaterial({color:new THREE.Color(6,.14,.025)});
  const pearl = M(new THREE.MeshStandardMaterial({color:0xf5f4ec,roughness:0.43}));
  const teal = M(new THREE.MeshStandardMaterial({color:0x00adbf,roughness:0.27,metalness:0.2}));
  const ink = M(new THREE.MeshStandardMaterial({color:0x0b2034,roughness:0.44}));
  const badge = (parent,w,h,x,y,z,angle) => {
    if(ghost) return;
    const c=document.createElement('canvas'); c.width=512;c.height=384;
    const ctx=c.getContext('2d');
    ctx.fillStyle='#081829';ctx.fillRect(0,0,512,384);
    ctx.fillStyle='#ff6520';ctx.fillRect(0,0,512,24);
    ctx.fillStyle='#00c2d6';ctx.fillRect(0,362,512,22);
    ctx.textAlign='center';ctx.fillStyle='white';ctx.font='bold italic 277px Arial';
    ctx.fillText('27',248,304);
    ctx.font='bold 51px Arial';ctx.fillText('A S T R A',256,80);
    const map=new THREE.CanvasTexture(c);map.colorSpace=THREE.SRGBColorSpace;map.anisotropy=4;
    add(new THREE.PlaneGeometry(w,h),new THREE.MeshStandardMaterial({map,roughness:.45}),x,y,z,parent).rotation.y=angle;
  };
  add(prof([[.62,.79],[.94,.85],[1.24,.77],[1.32,.7],[.95,.75],[.64,.7]],.205,.012),accent,0,0,0);
  add(prof([[.68,.8],[.98,.86],[1.22,.79],[.94,.805]],.093,.006),ink,0,0,0);
  add(prof([[-.51,1.01],[-.83,1.13],[-1.19,1.22],[-1.14,1.145],[-.68,.96]],.26,.012),accent,0,0,0);
  add(prof([[-.84,1.14],[-1.2,1.235],[-1.2,1.215],[-.95,1.13]],.14,.006),pearl,0,0,0);
  for(let i=0;i<7;i++) add(box(.021,.018,.224),i<2?teal:carbon,-.15-i*.06,.98-Math.sin(i*.52)*.021,0);
  add(box(.06,.07,.41),ink,.45,1.11,0);
  for(const s of [-1,1]){
    beam([.42,1.10,s*.15],[.45,1.13,s*.44],.019,steel);
    beam([.45,1.13,s*.31],[.45,1.13,s*.455],.025,rubber);
    const guard=add(prof([[.54,1.21],[.59,1.16],[.55,1.06],[.48,1.075]],.22,.013),accent,0,0,s*.39);
    guard.rotation.x=-s*.035;
    add(box(.045,.1,.034),ink,.47,1.135,s*.493).rotation.z=.34;
    add(box(.02,.018,.175),pearl,.527,1.151,s*.38).rotation.z=.38;
    beam([.52,1.04,s*.15],[FX,.35,s*.15],.038,gold);
    beam([.63,.72,s*.15],[FX,.35,s*.15],.046,ink);
    add(prof([[.47,.97],[.78,1.03],[.66,.78],[.36,.54],[.26,.58]],.048,.013),accent,0,0,.213*s);
    for(let k=0;k<3;k++) add(box(.115,.021,.013),ink,.57-.043*k,.892-.057*k,.243*s).rotation.z=.27;
    add(prof([[-.35,.94],[-.94,1.144],[-.88,.946],[-.56,.827]],.032,.008),pearl,0,0,s*.15);
    badge(d,.242,.147,-.666,.987,.17*s,s>0?0:Math.PI);
    add(box(.045,.03,.19),carbon,-.16,.445,s*.25);
    beam([.57,.39,s*.145],[.45,.27,s*.16],.021,steel);
    beam([.45,.27,s*.16],[-.24,.27,s*.16],.021,steel);
    for(let k=0;k<3;k++) add(box(.012,.019,.062),tailStrip,-1.15,1.18-k*.021,s*.083);
  }

  // Articulated rider. Solve the two-link limbs in the design frame so
  // grip and boot contact stay fixed while the hips come up off the seat.
  const rider=new THREE.Group();d.add(rider);
  const torso=new THREE.Group();rider.add(torso);
  add(ell(.155,.303,.187),suit,0,.29,0,torso);
  add(ell(.156,.202,.209),ink,0,.373,0,torso);
  add(ell(.143,.115,.17),suit,0,.016,0,rider);
  add(box(.068,.292,.293),accent,-.124,.342,0,torso);
  badge(torso,.278,.224,-.16,.353,0,-Math.PI/2);
  add(box(.045,.049,.266),teal,-.119,.163,0,torso);
  add(ell(.092,.12,.1),suit,0,.575,0,torso);
  const headG=new THREE.Group();headG.position.set(.025,.65,0);torso.add(headG);
  add(ell(.151,.156,.141),pearl,0,.069,0,headG);
  add(ell(.148,.141,.144),helmet,-.006,.059,0,headG);
  add(ell(.081,.064,.127),visor,.086,.078,0,headG);
  add(prof([[.026,.162],[.112,.214],[.237,.225],[.204,.194],[.066,.16]],.245,.008),accent,0,0,0,headG);
  add(prof([[.026,-.036],[.162,-.035],[.188,.016],[.085,.022]],.21,.01),ink,0,0,0,headG);
  for(const s of [-1,1]){
    add(box(.191,.046,.017),teal,-.017,.075,s*.14,headG);
    add(box(.09,.036,.018),accent,-.046,.076,s*.143,headG).rotation.z=.45;
    add(ell(.028,.08,.038),accent,-.13,.118,s*.046,headG).rotation.z=-.4;
    add(ell(.099,.094,.102),accent,0,.463,s*.175,torso);
  }
  const V=THREE.Vector3, vertical=new V(0,1,0);
  function limb(radius,mat,trim) {
    const bone=new THREE.Group();d.add(bone);
    add(new THREE.CylinderGeometry(radius*.81,radius,1,12),mat,0,0,0,bone);
    add(new THREE.CylinderGeometry(radius*.96,radius,.16,12),trim,0,.12,0,bone);
    return bone;
  }
  function place(mesh,a,b) {
    mesh.position.lerpVectors(a,b,.5);
    const delta=new V().subVectors(b,a);
    mesh.scale.y=delta.length();
    mesh.quaternion.setFromUnitVectors(vertical,delta.normalize());
  }
  function bend(a,b,pole,length,upper,lower,pad) {
    const dir=new V().subVectors(b,a), half=dir.length()*.5;
    dir.normalize();
    const joint=pad.position.lerpVectors(a,b,.5);
    pole.addScaledVector(dir,-dir.dot(pole)).normalize();
    joint.addScaledVector(pole,Math.sqrt(Math.max(.00035,length*length-half*half)));
    place(upper,a,joint); place(lower,joint,b);
  }
  const limbs=[-1,1].map(s=>({
    s,thigh:limb(.088,ink,accent),shin:limb(.072,pearl,ink),
    arm:limb(.061,suit2,pearl),forearm:limb(.057,ink,teal),
    elbow:add(ell(.059,.057,.06),pearl,0,0,0),
    knee:add(ell(.083,.089,.079),ink,0,0,0),
    hand:add(ell(.063,.05,.049),rubber,0,0,0),
    boot:add(ell(.126,.056,.063),carbon,0,0,0)
  }));
  let sprung=0;
  function ride(b,lean,dt) {
    const ext=b.extension||0, id=Math.round(b.figure);
    const fly=id===1?ext:0, spread=id===2?ext:0, heel=id===3?ext:0;
    const standUp=(b.mx?1:.45)*Math.min(1,b.airspeed/16)*Math.max(0,1-b.agl/20);
    const force=THREE.MathUtils.clamp(-b.acc[1]*.004,-.07,.05);
    sprung+=((.114+force)*standUp-sprung)*(1-Math.exp(-dt*13));
    rider.position.set(-.29-.305*fly+.11*heel,1.052+sprung*(1-ext)+.38*fly+.17*heel,.072*lean*(1-ext));
    torso.rotation.order='ZXY';
    torso.rotation.z=(-.91-.15*Math.min(1,b.airspeed/75)+sprung*1.6+.09*b.brake)*(1-ext)-1.54*fly-.26*spread-.39*heel;
    torso.rotation.x=.24*lean*(1-ext);
    headG.rotation.z=-torso.rotation.z-.145-.23*fly;headG.rotation.y=-lean*.4;
    for(const {s,arm,forearm,hand,elbow,thigh,shin,knee,boot} of limbs) {
      const shoulder=new V(0,.46,.175*s).applyQuaternion(torso.quaternion).add(rider.position);
      const grip=hand.position.set(.45,1.13,.37*s).lerp(new V(-.18,1.91,.72*s),spread);
      bend(shoulder,grip,new V(-.85,-.43,.88*s),.325,arm,forearm,elbow);
      const hip=rider.position.clone().add(new V(0,0,.133*s));
      const ankle=new V(-.18,.53,.255*s).lerp(new V(-1.425,1.635,.205*s),fly);
      ankle.lerp(new V(.506,1.585,.059*s),heel);
      ankle.z+=s*Math.sin(heel*Math.PI)*.323;
      bend(hip,ankle,new V(1-heel,-fly+.2+.66*heel,(.22+heel)*s),.428,thigh,shin,knee);
      boot.position.copy(ankle);boot.position.x+=.048;boot.rotation.z=-1.55*fly+.83*heel;
    }
  }
  ride({airspeed:0,agl:0,brake:0,acc:[0,0,0]},0,1);
  // lights
  const lamp = (c, x, y, z, r = 0.02) => { const mat = new THREE.MeshBasicMaterial({ color: c.clone(), toneMapped: false }); if (!ghost) add(new THREE.SphereGeometry(r, 8, 6), mat, x, y, z); return mat; };
  const navL = lamp(new THREE.Color(8, 0.2, 0.1), 0.47, 1.04, -0.36, 0.014), navR = lamp(new THREE.Color(0.2, 8, 0.4), 0.47, 1.04, 0.36, 0.014);
  const tailLamp = lamp(new THREE.Color(6, 0.3, 0.2), -1.07, 1.17, 0, 0.03), strobe = lamp(new THREE.Color(9, 9, 9), -0.96, 1.2, 0, 0.014);

  const cg0 = massProps(FUEL0).cg;
  const model = {
    root, head:headG, nozzles, sides, design: d, all,
    update(b, time, lean = 0, dt = 1 / 60) {
      d.position.set(-b.mp.cg[0], -b.mp.cg[1], -b.mp.cg[2]);
      root.position.set(b.p[0], b.p[1], b.p[2]);
      root.quaternion.set(b.q[1], b.q[2], b.q[3], b.q[0]);
      const e = b.eng, sweep = Math.max(b.tilt, Math.PI / 2) - Math.PI / 2;
      fan.rotation.x += e.N * 55 * dt;
      // the core shines with its power; each nozzle with the air that passes through it
      const heat = Math.max(0, e.N - 0.25) / 0.75, h2 = heat * heat, od = b.abOut;
      const flick = 0.92 + 0.08 * Math.sin(time * 47) * Math.sin(time * 13.1);
      coreGlow.color.setRGB((0.25 + 1.6 * h2 + 5 * od) * flick, (0.9 + 4.2 * h2 + 4 * od) * flick, (1.4 + 6.5 * h2 + 6 * od) * flick);
      for (let i = 0; i < 4; i++) {
        const l = lifts[i], f = Math.min(1, b.L[i] / 1600);
        l.g.rotation.z = sweep + b.va[i];
        l.glowMat.color.setRGB(h2 * 1.2 * f, h2 * 1.9 * f, h2 * 3.2 * f);
      }
      for (const s of sides) { const f = Math.min(1, Math.max(0, -s.sgn * b.sd[s.pair]) / (0.6 * SIDE_MAX)), k = 1 + 5 * b.kick; s.glowMat.color.setRGB(1.2 * f * k, 1.9 * f * k, 3.2 * f * k); }   // the exit on the right pushes the bike left
      rear.rotation.set(0, -b.ry, REAR.cant + b.rp);
      const fr = Math.min(1, b.R / 5000);
      for (const pv of petals) pv.rotation.z = 0.19 - 0.13 * od;                 // the nozzle opens for the overdrive
      const flow = Math.sqrt(fr) * (0.38 + h2) * flick;
      rearGlow.color.setRGB(flow * 1.4 + od * 7, flow * 3.2 + od * 6, flow * 6.8 + od * 11);
      brakes[0].rotation.y = -b.brake * 1.0; brakes[1].rotation.y = b.brake * 1.0;
      const down = b.agl < 2.5 ? 1 : 0;
      for (const st of stand) { st.k += (down - st.k) * Math.min(1, dt * 4); st.g.rotation.x = st.s * (1 - st.k) * 1.25; st.g.scale.setScalar(0.35 + 0.65 * st.k); }
      tailLamp.color.setRGB(b.brake > 0.3 ? 16 : 3, 0.3, 0.2);
      ride(b,lean,dt);
      const blink = (time * 1.1) % 1;
      strobe.color.setScalar(blink < 0.06 || (blink > 0.14 && blink < 0.2) ? 14 : 0.05);
      navL.color.setRGB(8, 0.2, 0.1); navR.color.setRGB(0.2, 8, 0.4);
    },
    // show the ghost of the best run: pose = [x,y,z,qw,qx,qy,qz]
    setPose(pose) { root.position.set(pose[0], pose[1], pose[2]); root.quaternion.set(pose[4], pose[5], pose[6], pose[3]).normalize(); d.position.set(-cg0[0], -cg0[1], -cg0[2]); },
  };
  return model;
}
export { SKIDS };
