// rig.js: הדמות התלת-ממדית. בונה קראטקה בגי לבן וממקם את חלקי הגוף לפי המפרקים ש-solve() מחזירה.

import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { DIM } from './body.js';

const Y = new THREE.Vector3(0, 1, 0);
const va = new THREE.Vector3(), vb = new THREE.Vector3(), vd = new THREE.Vector3();
const m4 = new THREE.Matrix4();
const X1 = new THREE.Vector3(), Y1 = new THREE.Vector3(), Z1 = new THREE.Vector3();

function setFrame(obj, pos, M) {
  obj.position.set(pos[0], pos[1], pos[2]);
  X1.set(M[0][0], M[1][0], M[2][0]); Y1.set(M[0][1], M[1][1], M[2][1]); Z1.set(M[0][2], M[1][2], M[2][2]);
  m4.makeBasis(X1, Y1, Z1);
  obj.quaternion.setFromRotationMatrix(m4);
}
// עצם בין שתי נקודות; f0..f1 הוא החלק מהמקטע שהיא מכסה
function setBone(mesh, a, b, f0 = 0, f1 = 1) {
  va.set(a[0], a[1], a[2]); vb.set(b[0], b[1], b[2]);
  vd.subVectors(vb, va);
  const L = vd.length() || 1e-6;
  mesh.position.copy(va).addScaledVector(vd, (f0 + f1) / 2);
  mesh.quaternion.setFromUnitVectors(Y, vd.multiplyScalar(1 / L));
}

// Knit the sleeve/trouser around the bone. A flared hem and changing
// cross section give the bent joints a continuous silhouette.
const DOWN = new THREE.Vector3(0,-1,0);
function cloth(length, profile) {
  const mesh = new THREE.BufferGeometry(), positions = [], indices = [];
  const N = 22;
  profile.forEach(([at,radius,ripple=0],j)=>{
    for(let i=0;i<N;i++) {
      const a = 2*Math.PI*i/N;
      const r = radius + ripple*(Math.sin(5*a+2*at)+.45*Math.sin(8*a-at));
      positions.push(r*Math.cos(a),(.5-at)*length,r*Math.sin(a));
      if (j) {
        const a0=(j-1)*N+i, b=(j-1)*N+(i+1)%N;
        indices.push(a0,b,a0+N,b,b+N,a0+N);
      }
    }
  });
  mesh.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  mesh.setIndex(indices);
  mesh.computeVertexNormals();
  return mesh;
}

function setCloth(mesh, a, b) {
  va.fromArray(a); vb.fromArray(b);
  mesh.position.lerpVectors(va,vb,.5);
  mesh.quaternion.setFromUnitVectors(DOWN,vd.subVectors(vb,va).normalize());
}

// One articulated palm, not two meshes swapped at half closure.
// The little finger curls first; the thumb closes last across the fingers.
function makeHand(hand, sg, sk, M) {
  const round = (x,y,z,r,parent) => M(new RoundedBoxGeometry(x,y,z,2,r),sk,parent);
  const palm = round(.104,.044,.087,.019,hand);
  palm.position.set(.047,0,0);
  const fingers = [];
  for(let i=0;i<4;i++) {
    let parent=hand;
    const joints=[];
    const length=[.086,.092,.085,.069][i];
    let x=.088-.003*Math.abs(i-1);
    for(const fraction of [.45,.32,.23]) {
      const joint=new THREE.Group();
      joint.position.x=x;
      if (!joints.length) joint.position.z=sg*(i-1.5)*.020;
      parent.add(joint);
      x=fraction*length;
      const bone=round(x+.014,.021,.020,.009,joint);
      bone.position.x=x*.5;
      joints.push(joint);
      parent=joint;
    }
    fingers.push(joints);
  }
  const thumb = new THREE.Group();
  hand.add(thumb); thumb.position.set(.030,-.006,-sg*.033);
  round(.075,.028,.031,.013,thumb).position.x=.03;
  const tip=round(.041,.025,.028,.012,thumb);
  tip.position.set(.073,-.004,sg*.008);
  return open=>{
    const fist=1-open;
    palm.scale.y=1+fist*.19;
    for(let i=0;i<4;i++){
      const [base,mid,end]=fingers[i], k=fist+fist*open*(i-1.5)*.28;
      base.rotation.z=-.045-1.50*k;
      mid.rotation.z=-.06-1.75*k;
      end.rotation.z=-.025-1.12*k;
    }
    thumb.rotation.z=-.23-.54*fist;
    thumb.rotation.y=sg*(.20-.72*fist*fist);
    tip.rotation.y=-sg*(.4+.35*fist);
  };
}

export class Rig {
  constructor({ skin = 0xd9a47a, hair = 0x1a1410, belt = 0x111111, ribbon = null } = {}) {
    const g = this.group = new THREE.Group();
    const gi = new THREE.MeshStandardMaterial({ color: 0xf4f1e8, roughness: 0.92 });
    const giShade = new THREE.MeshStandardMaterial({ color: 0xdcd7c8, roughness: 0.95 });
    const sk = new THREE.MeshStandardMaterial({ color: skin, roughness: 0.75 });
    const hr = new THREE.MeshStandardMaterial({ color: hair, roughness: 0.6 });
    const bl = new THREE.MeshStandardMaterial({ color: belt, roughness: 0.8 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x1c1512, roughness: 0.6 });
    const M = (geo, mat, parent = g) => { const m = new THREE.Mesh(geo, mat); m.castShadow = true; m.receiveShadow = true; parent.add(m); return m; };
    const cyl = (rTop, rBot, h, mat, parent) => M(new THREE.CylinderGeometry(rTop, rBot, h, 20, 1), mat, parent);
    const sph = (r, mat, parent) => M(new THREE.SphereGeometry(r, 20, 14), mat, parent);
    const P = this.p = {};
    const cotton=gi.clone(); cotton.side=THREE.DoubleSide;
    this.sway = { last:null, vx:0, vz:0, x:0, z:0 };
    this.tails = [];

    // --- רגליים וזרועות ---
    for (const s of ['L', 'R']) {
      P['thigh' + s] = M(cloth(DIM.thigh,[
        [-.09,.092],[.10,.114,.002],[.5,.102,.004],[.79,.097,.005],[.88,.092,.003],[.94,.096,.003],[1.04,.087]
      ]),cotton);
      P['knee' + s] = sph(.092, gi);
      P['shinSkin' + s] = cyl(0.04, 0.05, DIM.shin, sk);
      P['shin' + s] = M(cloth(DIM.shin,[
        [-.04,.085],[.06,.095,.002],[.14,.092,.003],[.27,.098,.003],[.58,.087,.005],[.8,.083,.004],[.83,.085,.004],[.84,.081,.004],[.829,.074,.004]
      ]),cotton);          // מכנסי הגי רחבים עד מעל הקרסול
      P['hip' + s] = sph(0.11, gi);

      const foot = P['foot' + s] = new THREE.Group(); g.add(foot);
      sph(.043, sk, foot);
      const arch=sph(.055,sk,foot); arch.scale.set(1.58,.60,.79); arch.position.set(.045,-.030,0); arch.rotation.z=-.22;
      const toesTop=sph(.040,sk,foot); toesTop.scale.set(1.54,.48,1.12); toesTop.position.set(.110,-.042,0);
      const sole = M(new RoundedBoxGeometry(0.17, 0.05, 0.09, 4, 0.024), sk, foot); sole.position.set(0.035, -0.052, 0);
      const toes = M(new RoundedBoxGeometry(0.09, 0.036, 0.094, 4, 0.017), sk, foot); toes.position.set(0.145, -0.06, 0);
      const heel = sph(0.04, sk, foot); heel.position.set(-0.045, -0.04, 0);

      P['shoulder' + s] = sph(.09, gi);
      P['upper' + s] = M(cloth(DIM.upper,[
        [-.06,.082],[.10,.089,.002],[.48,.082,.004],[.72,.080,.005],[.86,.074,.004],[.93,.077,.002],[1.04,.067]
      ]),cotton);
      P['elbow' + s] = sph(.073, gi);
      P['foreSkin' + s] = cyl(0.034, 0.045, DIM.fore, sk);
      P['sleeve' + s] = M(cloth(DIM.fore,[
        [-.04,.066],[.04,.075,.002],[.18,.074,.003],[.50,.070,.004],[.65,.069,.004],[.68,.071,.004],[.70,.069,.004],[.697,.061,.004]
      ]),cotton);         // שרוול רחב עד אמצע האמה

      const hand = P['hand' + s] = new THREE.Group(); g.add(hand);
      const sg = s === 'L' ? -1 : 1;
      sph(.031,sk,hand);
      P['grip'+s] = makeHand(hand,sg,sk,M);
    }

    // --- גו: אגן, בטן, חזה ---
    const pelvis = P.pelvis = new THREE.Group(); g.add(pelvis);
    const hips = sph(1, gi, pelvis); hips.scale.set(0.135, 0.13, 0.198); hips.position.y = 0.01;
    // שולי המעיל מתחת לחגורה
    const skirt = M(new THREE.CylinderGeometry(1, 1.13, 0.25, 28, 1, true), gi, pelvis);
    skirt.material = gi.clone(); skirt.material.side = THREE.DoubleSide;
    skirt.scale.set(0.152, 1, 0.215); skirt.position.y = 0.005;
    const slit = M(new THREE.BoxGeometry(0.004, 0.2, 0.012), giShade, pelvis); slit.position.set(0.168, -0.02, 0.02);

    const waist = P.waist = new THREE.Group(); g.add(waist);
    const belly = M(new THREE.CylinderGeometry(1.1, 1, 0.26, 28, 1), gi, waist); belly.scale.set(0.138, 1, 0.19);
    // חגורה עם קשר ושני קצוות
    const beltG = P.belt = new THREE.Group(); g.add(beltG);
    const band = M(new THREE.CylinderGeometry(1, 1, 0.044, 28, 1), bl, beltG); band.scale.set(0.156, 1, 0.22);
    const knot = M(new RoundedBoxGeometry(0.035, 0.04, 0.06, 3, 0.012), bl, beltG); knot.position.set(0.16, 0, 0);
    for (const sg of [-1, 1]) {
      const tail = new THREE.Group(); beltG.add(tail);
      tail.position.set(.173,-.004,sg*.019);
      const strip = M(new RoundedBoxGeometry(.009,.205,.039,2,.004),bl,tail);
      strip.position.y=-.102;
      this.tails.push({tail,sg});
    }
    if (ribbon !== null) {
      // סרט זיהוי (אקא/שירו) קשור לחגורה מאחור
      const rb = new THREE.MeshStandardMaterial({ color: ribbon, roughness: 0.7 });
      const r1 = M(new RoundedBoxGeometry(0.03, 0.05, 0.05, 3, 0.012), rb, beltG); r1.position.set(-0.16, 0, 0.02);
      const r2 = M(new THREE.BoxGeometry(0.008, 0.16, 0.03), rb, beltG); r2.position.set(-0.163, -0.08, 0.02); r2.rotation.x = 0.15;
    }

    const chest = P.chest = new THREE.Group(); g.add(chest);
    const rib = sph(1, gi, chest); rib.scale.set(0.146, 0.2, 0.226); rib.position.y = -0.13;
    const upperC = sph(1, gi, chest); upperC.scale.set(0.132, 0.105, 0.245); upperC.position.set(-0.005, -0.045, 0);
    // דש המעיל: שמאל מעל ימין, ופתח צוואר
    const lap = (z0, z1, uMax = 1) => {
      // פס הדש עוקב אחרי פני החזה, מהצוואר אל המותן הנגדית
      const pts = [];
      for (let i = 0; i <= 14; i++) {
        const u = (i / 14) * uMax, y = 0.035 - 0.30 * u, z = z0 + (z1 - z0) * u;
        const q = 1 - ((y + 0.13) / 0.2) ** 2 - (z / 0.226) ** 2;
        let x = 0.146 * Math.sqrt(Math.max(0.02, q));
        if (y < -0.17) x = Math.max(x, 0.139 + (-(y + 0.17)) * 0.06);
        pts.push(new THREE.Vector3(x + 0.003, y, z));
      }
      M(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 24, 0.0075, 6), giShade, chest);
    };
    lap(0.08, -0.05); lap(-0.08, 0.035, 0.64);   // שמאל מעל ימין
    const vneck = sph(1, sk, chest); vneck.scale.set(0.05, 0.085, 0.05); vneck.position.set(0.074, 0.0, 0);

    P.neck = cyl(.054,.068,.165,sk);

    // --- ראש ---
    const head = P.head = new THREE.Group(); g.add(head);
    const skull = sph(0.104, sk, head); skull.scale.set(1.0, 1.14, 0.9);
    const jaw = sph(0.075, sk, head); jaw.scale.set(0.95, 0.9, 0.95); jaw.position.set(0.028, -0.062, 0);
    const hairM = M(new THREE.SphereGeometry(0.114, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.5), hr, head);
    hairM.scale.set(1.0, 1.12, 0.93); hairM.rotation.z = 0.6; hairM.position.set(-0.004, 0.006, 0);
    for (const sg of [-1, 1]) {
      const ear = sph(0.022, sk, head); ear.scale.set(0.6, 1, 0.45); ear.position.set(-0.005, -0.012, sg * 0.094);
      const eye = sph(0.0105, dark, head); eye.position.set(0.094, 0.012, sg * 0.036);
      const brow = M(new THREE.BoxGeometry(0.008, 0.007, 0.036), hr, head); brow.position.set(0.098, 0.036, sg * 0.036); brow.rotation.x = sg * 0.18;
    }
    const nose = sph(0.014, sk, head); nose.scale.set(1.2, 1.5, 0.9); nose.position.set(0.106, -0.014, 0);
    const mouth = M(new THREE.BoxGeometry(0.006, 0.005, 0.038), dark, head); mouth.position.set(0.094, -0.058, 0);
  }

  update(J,dt=0,originX=0) {
    const P = this.p;
    for (const s of ['L', 'R']) {
      const hip = J['hip' + s], kn = J['kn' + s], an = J['an' + s];
      setCloth(P['thigh' + s], hip, kn);
      P['knee' + s].position.set(kn[0], kn[1], kn[2]);
      P['hip' + s].position.set(hip[0], hip[1], hip[2]);
      setBone(P['shinSkin' + s], kn, an);
      setCloth(P['shin' + s], kn, an);
      setFrame(P['foot' + s], an, J['F' + s]);

      const sh = J['sh' + s], el = J['el' + s], wr = J['wr' + s];
      P['shoulder' + s].position.set(sh[0], sh[1], sh[2]);
      setCloth(P['upper' + s], sh, el);
      P['elbow' + s].position.set(el[0], el[1], el[2]);
      setBone(P['foreSkin' + s], el, wr);
      setCloth(P['sleeve' + s], el, wr);
      setFrame(P['hand' + s], wr, J['G' + s]);
      P['grip'+s](J['open'+s]);
    }
    setFrame(P.pelvis, J.pel, J.P);
    const up = (M, k) => [M[0][1] * k, M[1][1] * k, M[2][1] * k];
    const w = up(J.T, 0.24);
    setFrame(P.waist, [J.pel[0] + w[0], J.pel[1] + w[1], J.pel[2] + w[2]], J.B);
    const b = up(J.T, 0.125);
    setFrame(P.belt, [J.pel[0] + b[0], J.pel[1] + b[1], J.pel[2] + b[2]], J.P);
    this.beltMotion(J, dt, originX);
    setFrame(P.chest, J.chest, J.C);
    setBone(P.neck, J.chest, J.head, 0.25, 0.8);
    setFrame(P.head, J.head, J.H);
  }

  // Damped follow-through from translation and turn rate. Integrate in
  // small time steps; a seek or a restart clears the old momentum.
  beltMotion(J,dt,originX) {
    const state=this.sway, pos=J.pel.slice(), yaw=Math.atan2(J.P[2][0],J.P[0][0]);
    pos[0]+=originX;
    if (dt===0 && state.last && pos.every((x,i)=>x===state.last[i]) && yaw===state.yaw) return;
    if(!state.last || dt<=0 || Math.abs(pos[0]-state.last[0])>.45 || Math.abs(pos[2]-state.last[2])>.45) {
      state.x=state.z=state.vx=state.vz=0;
    } else {
      const x=(pos[0]-state.last[0])/dt, z=(pos[2]-state.last[2])/dt;
      const dyaw=yaw-state.yaw;
      const side=-Math.sin(yaw)*x+Math.cos(yaw)*z+.16*Math.atan2(Math.sin(dyaw),Math.cos(dyaw))/dt;
      const forward=Math.cos(yaw)*x+Math.sin(yaw)*z;
      const n=Math.ceil(dt*120), h=dt/n;
      for(let i=0;i<n;i++) {
        state.vx+=h*(-92*state.x-11*state.vx-26*Math.tanh(forward*.55));
        state.vz+=h*(-88*state.z-10*state.vz+39*Math.tanh(side*.60));
        state.x+=state.vx*h; state.z+=state.vz*h;
      }
    }
    state.last=pos; state.yaw=yaw;
    for(const {tail,sg} of this.tails) {
      tail.rotation.x=-sg*.34+state.z;
      tail.rotation.z=Math.max(.035,.13+state.x+sg*.04+Math.abs(state.z)*.43);
    }
  }
}
