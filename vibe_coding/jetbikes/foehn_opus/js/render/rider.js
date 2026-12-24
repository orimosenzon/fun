// The rider, with joints. The shapes are the ones of the bike's designer (bikeModel.js), modelled in
// the tuck; here every limb is cut at the elbow and the knee and hung on two bones, and the hands and
// feet are told where to be: on the bars and the pegs, or, in the figures of sim/stunts.js, wherever
// the freestyle riders put them. In the tuck every bone lies exactly where it was modelled.
import * as THREE from '../../lib/three.module.min.js';
import { body, panel, sweep, collapse } from './surface.js';
const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);

// where the joints are in the tuck (design frame of the bike; s = -1 left, 1 right)
const HIP0 = [-0.34, 1.02, 0], SPINE0 = -1.10;
const J = (s) => ({ hip: [-0.36, 1.00, s * 0.095], knee: [0.118, 0.892, s * 0.232], ankle: [-0.205, 0.500, s * 0.250], shoulder: [0.0, 1.215, s * 0.150], elbow: [0.250, 1.098, s * 0.325], hand: [0.470, 1.046, s * 0.298] });

// The figures. hip: where the hips go; spine: angle of the back (0 upright, -1.57 lying forward); lean, twist: about the
// line of the bike and the upright; look: the head on the neck; hands / feet: [left, right], null = stays on the bar or
// the peg; via: a point the foot passes on its way, so that it goes round the bike and not through it; toe: which way the
// boot points; knee: which way the knees bend; flutter: how much the wind has of the legs.
const POSE = [null,
  { hip: [-0.505, 1.40, 0], spine: -1.70, look: 1.45, feet: [[-1.47, 1.60, -0.13], [-1.47, 1.63, 0.13]], via: [[-1.0, 1.05, -0.42], [-1.0, 1.05, 0.42]], toe: [-0.95, -0.3, 0], knee: [0.1, -1, 0], flutter: 0.03 },                          // superman
  { hip: [-0.33, 1.03, 0], spine: -0.02, look: -0.10, hands: [[-0.42, 1.80, -0.68], [-0.42, 1.80, 0.68]] },                                                                                                     // no-hander
  { hip: [-0.36, 1.14, -0.17], spine: -1.02, lean: -0.16, twist: -0.22, look: 0.75, turn: -0.75, feet: [null, [-0.93, 1.13, -0.66]], via: [null, [-1.05, 1.75, 0.10]], toe: [-0.2, -0.75, -0.6], knee: [0.3, 1, -0.4] },                    // nac-nac
  { hip: [-0.44, 1.12, 0.06], spine: -0.80, lean: 0.12, look: 0.7, turn: 0.35, hands: [[-0.42, 1.92, -0.66], null], feet: [null, [0.34, 0.92, -0.47]], via: [null, [0.02, 1.62, 0.20]], toe: [0.7, 0.1, -0.7], knee: [-0.1, 1, -0.1] },        // can-can
  { hip: [-0.22, 1.12, 0], spine: -1.00, look: 0.95, feet: [[0.70, 1.33, -0.05], [0.70, 1.33, 0.05]], via: [[0.40, 1.05, -0.75], [0.40, 1.05, 0.75]], toe: [0.45, 0.85, 0], knee: [0, 0.55, 1] },                                       // heel clicker
  { hip: [-0.10, 1.86, 0], spine: -2.86, look: 1.15, feet: [[-0.50, 2.78, -0.20], [-0.28, 2.84, 0.16]], via: [[-1.15, 1.75, -0.35], [-1.15, 1.75, 0.35]], toe: [-0.35, 1, 0], knee: [1, 0.3, 0], flutter: 0.03 },                         // hart attack: a handstand on the bars
  { hip: [0.12, 1.93, 0], spine: 0.06, look: -0.25, hands: [[0.02, 2.92, -0.24], [0.02, 2.92, 0.24]], feet: [[0.43, 1.02, -0.20], [0.43, 1.02, 0.20]], via: [[0.10, 0.90, -0.52], [0.10, 0.90, 0.52]], toe: [1, 0.35, 0], knee: [1, 0, 0] },    // cliffhanger: the toes hooked under the bars
  { hip: [-0.30, 1.88, 0], spine: -1.62, look: 1.30, hands: [[0.22, 2.02, -0.70], [0.22, 2.02, 0.70]], feet: [[-1.22, 2.02, -0.26], [-1.22, 2.02, 0.26]], via: [[-0.9, 1.15, -0.5], [-0.9, 1.15, 0.5]], toe: [-0.95, -0.25, 0], knee: [0.1, -1, 0], flutter: 0.04 },   // rock solid: nothing touches the bike
];

export function buildRider(d, { mats, ghost, add }) {
  const { suit, hide, glove, white, paint, visor, black } = mats;
  const group = (p = d) => { const g = new THREE.Group(); p.add(g); return g; };
  // ----- trunk and head -----
  const rider = group(); rider.position.set(...HIP0);
  const torso = group(rider); torso.rotation.order = 'YXZ'; torso.rotation.z = SPINE0;
  add(sweep([[-0.03, -0.07, 0, 0.085, 0.120], [-0.02, 0.0, 0, 0.128, 0.162], [-0.005, 0.12, 0, 0.112, 0.146], [0.0, 0.26, 0, 0.125, 0.170], [-0.01, 0.38, 0, 0.128, 0.198], [-0.01, 0.46, 0, 0.100, 0.170], [0.0, 0.52, 0, 0.066, 0.080], [0.01, 0.58, 0, 0.058, 0.062]], { n: 28, su: 5 }), suit, 0, 0, 0, torso);
  add(body([[[-0.115, 0.30], [-0.120, 0.30], [-0.120, 0.30]], [[-0.150, 0.36], [-0.142, 0.36], [-0.110, 0.36]], [[-0.185, 0.45], [-0.168, 0.45], [-0.100, 0.45]], [[-0.175, 0.53], [-0.150, 0.53], [-0.080, 0.53]], [[-0.140, 0.56], [-0.120, 0.56], [-0.070, 0.56]]].map((r, i) => [[r[0][0], r[0][1], 0], [r[1][0], r[1][1], [0.02, 0.05, 0.062, 0.05, 0.02][i]], [r[2][0], r[2][1], [0.03, 0.075, 0.09, 0.07, 0.03][i]], [-0.05, r[2][1], 0]])), hide, 0, 0, 0, torso);       // the aerodynamic hump
  const headG = group(torso); headG.position.set(0.02, 0.66, 0); headG.rotation.z = 1.0;
  const hp = (x, P) => P.map(([y, z]) => [x, y, z]);
  add(body([hp(0.152, [[0.055, 0], [0.050, 0.03], [0.01, 0.052], [-0.045, 0.045], [-0.055, 0]]), hp(0.125, [[0.125, 0], [0.112, 0.055], [0.035, 0.094], [-0.050, 0.075], [-0.070, 0]]), hp(0.06, [[0.183, 0], [0.164, 0.072], [0.055, 0.122], [-0.050, 0.092], [-0.078, 0]]), hp(-0.02, [[0.200, 0], [0.180, 0.078], [0.065, 0.128], [-0.035, 0.098], [-0.066, 0]]), hp(-0.10, [[0.176, 0], [0.155, 0.068], [0.070, 0.110], [-0.010, 0.080], [-0.035, 0]]), hp(-0.155, [[0.118, 0], [0.108, 0.040], [0.072, 0.062], [0.040, 0.045], [0.030, 0]])], { su: 6, sv: 6 }), white, 0, 0, 0, headG);
  add(body([hp(0.13, [[0.128, 0], [0.126, 0.012], [0.118, 0.022], [0.11, 0]]), hp(0.06, [[0.187, 0], [0.185, 0.022], [0.172, 0.040], [0.16, 0]]), hp(-0.02, [[0.204, 0], [0.202, 0.026], [0.188, 0.048], [0.17, 0]]), hp(-0.10, [[0.181, 0], [0.178, 0.026], [0.164, 0.046], [0.14, 0]]), hp(-0.155, [[0.124, 0], [0.122, 0.018], [0.112, 0.032], [0.10, 0]])], { sv: 3 }), paint, 0, 0, 0, headG);
  const face = (rows, k, mat) => add(panel(rows.map(([y, X0, Z0]) => [-1.32, -0.88, -0.44, 0, 0.44, 0.88, 1.32].map((q) => [Math.cos(q) * X0 * k - 0.004, y - 0.008 * q * q, Math.sin(q) * Z0 * k])), { thick: 0.004, su: 4, sv: 4, flip: true }), mat, 0, 0, 0, headG);
  face([[0.140, 0.122, 0.112], [0.108, 0.152, 0.129], [0.068, 0.168, 0.136], [0.026, 0.166, 0.132]], 1.0, visor); face([[0.030, 0.171, 0.137], [0.018, 0.171, 0.136]], 1.0, black);
  add(panel([[0.160, -0.022], [0.160, -0.040]].map(([x, y]) => [-1, 0, 1].map((q) => [x - 0.012 * q * q, y, q * 0.034])), { thick: 0.004, flip: true }), black, 0, 0, 0, headG);
  add(body([hp(-0.06, [[0.196, 0], [0.190, 0.06], [0.176, 0.085], [0.17, 0]]), hp(-0.13, [[0.186, 0], [0.180, 0.065], [0.160, 0.095], [0.155, 0]]), hp(-0.195, [[0.166, 0], [0.162, 0.045], [0.150, 0.070], [0.148, 0]])], { sv: 3 }), black, 0, 0, 0, headG);
  collapse(headG, !ghost); collapse(torso, !ghost);

  // ----- limbs -----
  // the turn that carries a bone from where it was modelled (along d0, bent towards p0) to where it is to be
  const X = new THREE.Vector3(), Y = new THREE.Vector3(), Z = new THREE.Vector3(), M = new THREE.Matrix4();
  const frame = (dir, pole, q) => { X.copy(dir).normalize(); Z.crossVectors(X, pole); if (Z.lengthSq() < 1e-8) Z.set(0, 0, 1); Z.normalize(); Y.crossVectors(Z, X); return q.setFromRotationMatrix(M.makeBasis(X, Y, Z)); };
  const bone = (A, dir, pole) => { const g = group(), q0 = frame(dir, pole, new THREE.Quaternion()).invert(), q = new THREE.Quaternion(); return { g, A, set(P, dr, pl) { g.position.copy(P); g.quaternion.copy(frame(dr, pl, q)).multiply(q0); } }; };
  const T0 = new THREE.Matrix4().compose(V(HIP0), new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, SPINE0, 'YXZ')), new THREE.Vector3(1, 1, 1)).invert();
  const limbs = [-1, 1].map((s) => {
    const j = Object.fromEntries(Object.entries(J(s)).map(([k, v]) => [k, V(v)])), sub = (a, b) => a.clone().sub(b);
    const L = { s, j, hipL: sub(j.hip, V(HIP0)), shL: j.shoulder.clone().applyMatrix4(T0) };
    const kp = sub(j.knee, j.hip.clone().lerp(j.ankle, 0.5)), ep = sub(j.elbow, j.shoulder.clone().lerp(j.hand, 0.5)); L.kneePole = kp.clone(); L.elbowPole = ep.clone();
    L.thigh = bone(j.hip, sub(j.knee, j.hip), kp); L.shin = bone(j.knee, sub(j.ankle, j.knee), kp); L.upper = bone(j.shoulder, sub(j.elbow, j.shoulder), ep); L.fore = bone(j.elbow, sub(j.hand, j.elbow), ep);
    L.toe0 = new THREE.Vector3(1, 0.03, 0); L.boot = bone(j.ankle, L.toe0, new THREE.Vector3(0, 1, 0));
    L.a = sub(j.knee, j.hip).length(); L.b = sub(j.ankle, j.knee).length(); L.c = sub(j.elbow, j.shoulder).length(); L.e = sub(j.hand, j.elbow).length();
    const put = (geo, mat, B) => add(geo.translate(-B.A.x, -B.A.y, -B.A.z), mat, 0, 0, 0, B.g);
    put(sweep([[-0.36, 1.00, s * 0.095, 0.092, 0.080], [-0.20, 0.985, s * 0.165, 0.086, 0.076], [-0.02, 0.935, s * 0.215, 0.074, 0.066], [0.105, 0.885, s * 0.232, 0.060, 0.058]], { n: 18 }), hide, L.thigh);
    put(sweep([[0.115, 0.895, s * 0.232, 0.050, 0.052], [0.06, 0.78, s * 0.246, 0.062, 0.056], [-0.05, 0.655, s * 0.252, 0.056, 0.050], [-0.155, 0.535, s * 0.252, 0.040, 0.038]], { n: 18 }), hide, L.shin);
    put(sweep([[0.150, 0.925, s * 0.236, 0.018, 0.024], [0.160, 0.880, s * 0.240, 0.040, 0.046], [0.125, 0.800, s * 0.250, 0.030, 0.042], [0.10, 0.76, s * 0.252, 0.012, 0.022]], { n: 14 }), glove, L.shin);                     // knee, its slider
    put(sweep([[-0.085, 0.635, s * 0.252, 0.056, 0.050], [-0.150, 0.555, s * 0.252, 0.046, 0.042], [-0.200, 0.490, s * 0.250, 0.040, 0.038]], { n: 16 }), hide, L.shin);
    put(sweep([[-0.255, 0.478, s * 0.250, 0.030, 0.032], [-0.215, 0.482, s * 0.250, 0.046, 0.040], [-0.11, 0.482, s * 0.250, 0.031, 0.042], [-0.025, 0.486, s * 0.248, 0.018, 0.030]], { n: 16 }), glove, L.boot);              // boot
    put(sweep([[0.00, 1.215, s * 0.150, 0.072, 0.068], [0.070, 1.200, s * 0.222, 0.066, 0.064], [0.17, 1.150, s * 0.290, 0.052, 0.050], [0.255, 1.095, s * 0.325, 0.046, 0.046]], { n: 18 }), hide, L.upper);
    put(sweep([[0.245, 1.102, s * 0.325, 0.044, 0.044], [0.33, 1.078, s * 0.324, 0.047, 0.044], [0.415, 1.055, s * 0.306, 0.034, 0.036]], { n: 18 }), hide, L.fore);
    put(sweep([[0.03, 1.262, s * 0.175, 0.016, 0.034], [0.075, 1.246, s * 0.240, 0.032, 0.050], [0.14, 1.200, s * 0.285, 0.026, 0.044]], { n: 14 }), glove, L.upper);
    const el = new THREE.SphereGeometry(0.047, 16, 12); el.scale(1, 1, 0.7); el.translate(0.243, 1.098, s * 0.336); put(el, glove, L.fore);
    put(sweep([[0.385, 1.082, s * 0.308, 0.040, 0.040], [0.43, 1.056, s * 0.302, 0.036, 0.042], [0.478, 1.044, s * 0.296, 0.030, 0.044], [0.496, 1.022, s * 0.294, 0.018, 0.040]], { n: 14 }), glove, L.fore);                 // glove round the grip
    // round ends, so that a bent joint is a joint and not two cut pipes
    const ball = (p, r, mat, B, sz = 1) => { const b = new THREE.SphereGeometry(r, 14, 10); b.scale(1, 1, sz); b.translate(p.x, p.y, p.z); put(b, mat, B); };
    ball(j.hip, 0.088, hide, L.thigh, 0.9); ball(j.knee, 0.057, hide, L.thigh); ball(new THREE.Vector3(-0.200, 0.490, s * 0.25), 0.042, hide, L.shin); ball(j.shoulder, 0.071, hide, L.upper, 0.95); ball(new THREE.Vector3(-0.245, 0.480, s * 0.25), 0.034, glove, L.boot);
    for (const k of ['thigh', 'shin', 'boot', 'upper', 'fore']) collapse(L[k].g, !ghost);
    return L;
  });
  // two bones from A towards B, bent to the side of `pole`
  const D = new THREE.Vector3(), H = new THREE.Vector3(), K = new THREE.Vector3(), dr = new THREE.Vector3();
  const ik = (up, low, A, B, a, b, pole) => {
    D.subVectors(B, A); const l = Math.min(D.length(), (a + b) * 0.9995) || 1e-3; D.normalize();
    H.copy(pole).addScaledVector(D, -pole.dot(D)); if (H.lengthSq() < 1e-8) H.set(0, 1, 0).addScaledVector(D, -D.y); H.normalize();
    const c = Math.max(-1, Math.min(1, (a * a + l * l - b * b) / (2 * a * l))), h = Math.sqrt(Math.max(0, 1 - c * c));
    K.copy(A).addScaledVector(D, a * c).addScaledVector(H, a * h);
    up.set(A, dr.subVectors(K, A), H); const end = A.clone().addScaledVector(D, l); low.set(K, dr.subVectors(end, K), H); return end;
  };
  const S = { spine: SPINE0, lean: 0, look: 1.0 }, pole = new THREE.Vector3(), toe = new THREE.Vector3(), P = new THREE.Vector3(), Q = new THREE.Vector3(), W = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0), hipP = new THREE.Vector3();
  const ease = (k) => k * k * (3 - 2 * k), mix = (a, b, k) => a + (b - a) * k;
  function place(i, k0, time) {
    const F = POSE[Math.round(i)] || null, k = F ? ease(k0) : 0;
    hipP.set(...HIP0); if (F) hipP.lerp(W.set(...F.hip), k);
    rider.position.copy(hipP);
    torso.rotation.set(mix(S.lean, F ? F.lean || 0 : 0, k), F ? (F.twist || 0) * k : 0, mix(S.spine, F ? F.spine : 0, k));
    headG.rotation.z = mix(S.look, F ? F.look : 0, k); headG.rotation.y = mix(-S.lean * 1.25, F ? -(F.turn || 0) : 0, k);
    rider.updateMatrix(); torso.updateMatrix();
    for (const L of limbs) {
      const n = L.s < 0 ? 0 : 1, j = L.j, fl = F && F.flutter ? F.flutter * k : 0;
      // the leg: from the hips to the peg, or away
      const A = L.hipL.clone().applyAxisAngle(up, F ? (F.twist || 0) * k : 0).add(hipP), foot = F && F.feet && F.feet[n];
      if (F) { const tilt = Math.max(0, Math.min(1, Math.abs(F.spine + 1.1) - 0.8)) * k; if (tilt) A.set(mix(A.x, hipP.x, tilt * 0.6), mix(A.y, hipP.y, tilt * 0.6), A.z); }
      P.copy(j.ankle); pole.copy(L.kneePole); toe.copy(L.toe0);
      if (foot) {
        Q.set(...foot); const v = F.via && F.via[n];
        if (v) { W.set(...v); const u = 1 - k; P.multiplyScalar(u * u).addScaledVector(W, 2 * u * k).addScaledVector(Q, k * k); } else P.lerp(Q, k);
        if (fl) { P.x += fl * 0.4 * Math.sin(time * 23 + n * 2); P.y += fl * Math.sin(time * 17 + n * 2.4); P.z += fl * 0.6 * Math.sin(time * 19 + n); }
        pole.normalize().lerp(W.set(F.knee[0], F.knee[1], F.knee[2] * L.s), k); toe.lerp(W.set(...F.toe), k);
      } else if (F) pole.normalize().lerp(W.set(0.8, 0.5, 0.5 * L.s), k * 0.6);
      const end = ik(L.thigh, L.shin, A, P, L.a, L.b, pole);
      L.boot.set(end, toe, Math.abs(toe.y) > 0.8 * toe.length() ? W.set(-1, 0, 0) : up);
      // the arm: from the shoulder (it goes with the back) to the bar, or into the air
      A.copy(L.shL).applyMatrix4(torso.matrix).add(hipP);
      const hand = F && F.hands && F.hands[n];
      P.copy(j.hand); pole.copy(L.elbowPole).normalize();
      if (hand) { P.lerp(Q.set(...hand), k); P.y += 0.25 * Math.sin(Math.PI * k) * (1 - k * 0.4); pole.lerp(W.set(-0.2, -0.6, 0.2 * L.s), k); }
      else if (F) pole.lerp(W.set(-0.1, 0.35, L.s), k * 0.7);
      ik(L.upper, L.fore, A, P, L.c, L.e, pole);
    }
  }
  place(0, 0, 0);
  return {
    inside(on) { torso.visible = !on; },
    // lean: into the turn (-1..1); tuck: 0..1 with speed
    update(b, time, lean, dt) {
      const q = 1 - Math.exp(-6 * dt), tuck = Math.min(1, b.airspeed / 70);
      S.lean += (lean * 0.32 - S.lean) * q; S.spine += (SPINE0 - 0.10 * tuck - S.spine) * q; S.look = 1.0 + 0.10 * tuck;
      place(b.pose || 0, b.poseK || 0, time);
    },
  };
}
