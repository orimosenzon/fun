// body.js: מודל הגוף. קוד טהור (בלי three.js) כדי שאפשר יהיה לבדוק אותו ב-node.
// מערכת צירים מקומית של לוחם: x קדימה (אל היריב), y למעלה, z ימינה.
// תנוחה (pose) היא אוסף מספרים; solve() מחזירה את מיקומי המפרקים.

export const D2R = Math.PI / 180;

// מידות גוף במטרים (גובה כ-1.77)
export const DIM = {
  thigh: 0.44, shin: 0.43, ankleH: 0.08, hipW: 0.095,
  spine: 0.50, shW: 0.20, upper: 0.30, fore: 0.27, fist: 0.08,
  neck: 0.08, head: 0.14, headR: 0.11, torsoR: 0.16,
};

// ---------- וקטורים ומטריצות ----------
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const len = (a) => Math.hypot(a[0], a[1], a[2]);
export const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

// סיבוב סביב y: זווית חיובית מפנה את "קדימה" ימינה (אל +z)
export const Ry = (a) => { const c = Math.cos(a), s = Math.sin(a); return [[c, 0, -s], [0, 1, 0], [s, 0, c]]; };
// הטיה קדימה: זווית חיובית מטה את "למעלה" אל +x (ואת "קדימה" מטה)
export const Rz = (a) => { const c = Math.cos(a), s = Math.sin(a); return [[c, s, 0], [-s, c, 0], [0, 0, 1]]; };
// הטיה הצידה: זווית חיובית מטה את "למעלה" ימינה (אל +z)
export const Rx = (a) => { const c = Math.cos(a), s = Math.sin(a); return [[1, 0, 0], [0, c, -s], [0, s, c]]; };
export const mmul = (A, B) => {
  const R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) R[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
  return R;
};
export const mv = (M, v) => [
  M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
  M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
  M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
];

export const wrap = (a) => { a = (a + Math.PI) % (2 * Math.PI); if (a < 0) a += 2 * Math.PI; return a - Math.PI; };
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// ---------- תנוחות ----------
const SWAP = [['fL', 'fR'], ['fLr', 'fRr'], ['kL', 'kR'], ['hL', 'hR'], ['eL', 'eR'], ['gL', 'gR']];

export function clonePose(p) {
  const q = {};
  for (const k in p) q[k] = Array.isArray(p[k]) ? p[k].slice() : p[k];
  return q;
}

export function lerpPose(a, b, t, out = {}) {
  for (const k in a) {
    const x = a[k], y = b[k];
    if (Array.isArray(x)) {
      const o = out[k] || (out[k] = new Array(x.length));
      for (let i = 0; i < x.length; i++) o[i] = x[i] + (y[i] - x[i]) * t;
    } else out[k] = x + (y - x) * t;
  }
  return out;
}

// שיקוף ימין-שמאל: הופך עמידת שמאל-קדימה לעמידת ימין-קדימה
export function mirrorPose(p) {
  const q = clonePose(p);
  for (const [l, r] of SWAP) { const t = q[l]; q[l] = q[r]; q[r] = t; }
  for (const k of ['pel', 'fL', 'fR', 'kL', 'kR', 'hL', 'hR', 'eL', 'eR']) q[k][2] = -q[k][2];
  q.rot[0] = -q.rot[0]; q.rot[2] = -q.rot[2];
  q.tw = -q.tw; q.head[0] = -q.head[0];
  for (const k of ['fLr', 'fRr']) { q[k][0] = -q[k][0]; q[k][2] = -q[k][2]; }
  return q;
}

// הזזת התנוחה כולה לאורך ציר הקרב
export function shiftPose(p, dx) {
  const q = clonePose(p);
  q.pel[0] += dx; q.fL[0] += dx; q.fR[0] += dx;
  return q;
}

export function torsoFrame(p) {
  return mmul(mmul(Ry(p.rot[0]), Rz(p.rot[1])), Rx(p.rot[2]));
}
export function chestOf(p) {
  return add(p.pel, mv(torsoFrame(p), [0, DIM.spine, 0]));
}

// ---------- קינמטיקה הפוכה לשתי עצמות ----------
// pole: הכיוון שאליו המפרק האמצעי (ברך/מרפק) פונה
export function ik2(root, target, l1, l2, pole) {
  let d = sub(target, root);
  let dist = len(d);
  const max = (l1 + l2) * 0.999, min = Math.abs(l1 - l2) + 0.03;
  const stretch = dist / (l1 + l2);
  let dir = dist > 1e-6 ? mul(d, 1 / dist) : [0, -1, 0];
  dist = clamp(dist, min, max);
  const a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist);
  const h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  let pp = sub(pole, mul(dir, dot(pole, dir)));
  if (len(pp) < 1e-4) {
    pp = cross(dir, [0, 0, 1]);
    if (len(pp) < 1e-4) pp = cross(dir, [1, 0, 0]);
  }
  pp = norm(pp);
  return {
    mid: add(add(root, mul(dir, a)), mul(pp, h)),
    end: add(root, mul(dir, dist)),
    stretch,
  };
}

// Shortest rotation from one unit direction to another. Swing the bend plane
// with the limb instead of projecting a fixed world axis (singular at vertical).
export function swing(v, from, to) {
  const c = dot(from, to), axis = cross(from, to);
  if (c < -0.99995) {
    const n = norm(cross(from, Math.abs(from[2]) < .8 ? [0,0,1] : [0,1,0]));
    return sub(mul(n, 2 * dot(n, v)), v);
  }
  const t = cross(axis, v);
  return add(add(v, t), mul(cross(axis, t), 1 / (1 + c)));
}

function handFrame(el, wr, roll, side, chest) {
  const d = norm(sub(wr, el));
  const u = swing(mv(chest, [0,1,0]), mv(chest, [1,0,0]), d);
  const w = cross(d, u);
  // גב כף היד: roll=0 גב היד למעלה (אגרוף גמור), roll=180 כף היד למעלה (היקיטה)
  const b = norm(add(mul(u, Math.cos(roll)), mul(w, Math.sin(roll) * side)));
  const z = cross(d, b);
  // עמודות: x לאורך האמה, y גב כף היד, z
  return [[d[0], b[0], z[0]], [d[1], b[1], z[1]], [d[2], b[2], z[2]]];
}

// ---------- פתרון תנוחה: מספרים -> מפרקים ----------
export function trunk(p) {
  const yaw = p.rot[0], pitch = p.rot[1], roll = p.rot[2];
  const T = torsoFrame(p);
  const P = mmul(mmul(Ry(yaw), Rz(pitch * 0.45)), Rx(roll * 0.45)); // האגן נוטה פחות מהגב
  const C = mmul(T, Ry(p.tw));
  const B = mmul(T, Ry(p.tw * 0.5));
  const pel = p.pel;
  const chest = add(pel, mv(T, [0, DIM.spine, 0]));
  const belly = add(pel, mv(T, [0, DIM.spine * 0.5, 0]));
  const J = { pel, chest, belly, P, T, C, B };

  J.hipL = add(pel, mv(P, [0, 0, -DIM.hipW]));
  J.hipR = add(pel, mv(P, [0, 0, DIM.hipW]));
  // The clavicle glides forward when reaching. Keep the neck free of a
  // shrug, and let the shoulder blade retract with the returning elbow.
  for (const s of ['L','R']) {
    const sg = s === 'L' ? -1 : 1;
    const hand = tr(C, p['h'+s]);
    const reach = clamp((hand[0] - .26) / .34, 0, 1);
    const slide = .042 * reach * reach * (3 - 2 * reach) + .10 * Math.min(0, hand[0]);
    const lift = .012 * reach + .055 * Math.max(0, hand[1]);
    J['sh'+s] = add(chest, mv(C, [slide, -.03 + lift, sg * (DIM.shW - .009 * reach)]));
  }
  return J;
}

// Distance from the ankle to the lowest point of the toe, heel or sole.
// Use the same dimensions as the meshes, including the rounded toe caps.
export function soleDepth(F) {
  const [x,y,z] = F[1];
  return Math.max(.04 + .045*x + .04*y,
    -.035*x + .052*y + .061*Math.abs(x) + .021*Math.abs(z) + .024 + .001*Math.abs(y),
    -.145*x + .060*y + .028*Math.abs(x) + .030*Math.abs(z) + .017 + .001*Math.abs(y));
}

export function solve(p) {
  const J = trunk(p);
  const { chest, C } = J;
  const [yaw, pitch, roll] = p.rot;
  J.neck = add(chest, mv(C, [0, DIM.neck, 0]));

  // הראש מביט אל היריב ככל שהצוואר מאפשר
  const chestYaw = yaw + p.tw;
  const rel = clamp(wrap(p.head[0] - chestYaw), -85 * D2R, 85 * D2R);
  const hy = chestYaw + rel;
  const hp = p.head[1] + 0.40 * (pitch * Math.cos(rel) + roll * Math.sin(rel));
  const H = mmul(mmul(Ry(hy), Rz(hp)), Rx(.32 * (roll * Math.cos(rel) - pitch * Math.sin(rel))));
  J.H = H;
  J.head = add(J.neck, mv(H, [0.01, DIM.head, 0]));

  let stretch = 0;
  for (const s of ['L', 'R']) {
    const f = p['f' + s];
    const fr = p['f' + s + 'r'];
    const F = J['F' + s] = mmul(mmul(Ry(fr[0]), Rz(fr[1])), Rx(fr[2]));
    const leg = ik2(J['hip' + s], [f[0], Math.max(soleDepth(F), DIM.ankleH + f[1]), f[2]], DIM.thigh, DIM.shin, p['k' + s]);
    J['kn' + s] = leg.mid; J['an' + s] = leg.end;
    const shinDir = norm(sub(leg.end, leg.mid));
    J['foot' + s] = add(leg.end, mul(shinDir, 0.09)); // נקודת הפגיעה של הרגל
    stretch = Math.max(stretch, leg.stretch);

    const arm = ik2(J['sh' + s], add(chest, p['h' + s]), DIM.upper, DIM.fore, p['e' + s]);
    J['el' + s] = arm.mid; J['wr' + s] = arm.end;
    const foreDir = norm(sub(arm.end, arm.mid));
    J['hand' + s] = add(arm.end, mul(foreDir, DIM.fist)); // נקודת הפגיעה של היד
    J['G' + s] = handFrame(arm.mid, arm.end, p['g' + s][0], s === 'L' ? -1 : 1, C);
    J['open' + s] = clamp(p['g' + s][1], 0, 1);
    J['armStretch' + s] = arm.stretch;
  }
  J.legStretch = stretch;
  return J;
}

// מרחק מנקודה לקטע
export function distToSeg(p, a, b) {
  const ab = sub(b, a), ap = sub(p, a);
  const t = clamp(dot(ap, ab) / (dot(ab, ab) || 1), 0, 1);
  return len(sub(ap, mul(ab, t)));
}

// ---------- גוף מוצק ----------
// מתקן תנוחה כך שהידיים לא חודרות לגו, לראש, לירכיים או זו לזו. הגו הוא גליל אליפטי סביב עמוד השדרה,
// הראש כדור, הירכיים והאמות קפסולות. נקודה שחדרה נדחפת החוצה אל פני השטח, והיד כולה זזה איתה.
const tr = (M, v) => [M[0][0] * v[0] + M[1][0] * v[1] + M[2][0] * v[2], M[0][1] * v[0] + M[1][1] * v[1] + M[2][1] * v[2], M[0][2] * v[0] + M[1][2] * v[1] + M[2][2] * v[2]];
// The belt follows the hips, the ribs follow the chest. Blend their
// local frames vertically so a turn cannot open a gap between the two.
export function pushTorso(pt, J, r) {
  const v=sub(pt,J.pel);
  let [x,y,z]=tr(J.B,v);
  if (y<-.12-r || y>.56+r) return null;
  const lower = y<.23;
  const mix = clamp((lower ? .23-y : y-.23)/.13,0,1);
  const local = lower ? J.P : J.C;
  const v2=tr(local,v);
  x+=mix*(v2[0]-x);
  z+=mix*(v2[2]-z);
  const hip = clamp((.24-y)/.11,0,1), hem=clamp((.13-y)/.25,0,1);
  const ribs = clamp((y-.22)/.14,0,1);
  const taper = clamp((y-.415)/.15,0,1)**2;
  const a=.146+.012*hip+.015*hem+.010*ribs-.091*taper+r;
  const b=.207+.017*hip+.023*hem+.026*ribs-.116*taper+r;
  const q=x*x/(a*a)+z*z/(b*b);
  if (q>=1) return null;
  const fade = clamp(Math.min(y+.12+r,.56+r-y)/r,0,1);
  if (q<1e-10) return mv(J.B,[a*fade,0,0]);
  const k=(1/Math.sqrt(q)-1)*fade;
  const d=[x*k,0,z*k];
  return add(mul(mv(J.B,d),1-mix),mul(mv(local,d),mix));
}
function pushSphere(pt, c, R) {
  const d = sub(pt, c), L = len(d);
  if (L >= R) return null;
  return L < 1e-5 ? [R, 0, 0] : mul(d, (R - L) / L);
}
function pushCapsule(pt, a, b, R) {
  const ab = sub(b, a), t = clamp(dot(sub(pt, a), ab) / (dot(ab, ab) || 1), 0, 1);
  return pushSphere(pt, add(a, mul(ab, t)), R);
}
// הנקודות הקרובות ביותר בין שני קטעים
export function segSeg(p1, q1, p2, q2) {
  const d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2);
  const a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
  let s, t;
  const c = dot(d1, r), b = dot(d1, d2), den = a * e - b * b;
  s = den > 1e-9 ? clamp((b * f - c * e) / den, 0, 1) : 0;
  t = e > 1e-9 ? (b * s + f) / e : 0;
  if (t < 0) { t = 0; s = clamp(-c / (a || 1), 0, 1); } else if (t > 1) { t = 1; s = clamp((b - c) / (a || 1), 0, 1); }
  return [add(p1, mul(d1, s)), add(p2, mul(d2, t)), s, t];
}
// A hand reaching across the centreline must go around the front of the
// jacket. Pull an impossible target in towards the sternum before IK:
// pushing a wrist out radially after IK can put the entire arm on the
// opposite side of the rib cage.
function across(p) {
  const C = mmul(torsoFrame(p), Ry(p.tw));
  for (const s of ['L','R']) {
    const sign = s === 'L' ? -1 : 1;
    const h = tr(C,p['h'+s]), side = sign*h[2];
    if (side >= .2) continue;
    const f = clamp((.2-side)/.12,0,1);
    const w = f*f*(3-2*f);
    const height = clamp((.46-h[1])/.24,0,1);
    const front = .217*height;
    h[0] = Math.max(h[0], w*front - (1-w)*.40);
    h[2] = sign * Math.max(-.17,side);
    p['h'+s] = mv(C,h);
  }
}

// The elbow moves on a sphere about the shoulder. Its useful part is
// bounded by the side of the ribs when drawing back, and the front of
// the chest when blocking across the body. Move along that sphere, then
// bring the wrist within forearm reach instead of stretching a bone.
function clearShoulder(J,s) {
  const sign=s==='L' ? -1 : 1;
  const sh=J['sh'+s], el=J['el'+s], wr=J['wr'+s];
  const e=tr(J.C,sub(el,J.chest)), h=tr(J.C,sub(wr,J.chest));
  const f=clamp((e[0]+.09+.3*(h[0]-.08))/.19,0,1);
  const slope=-.38+1.03*f*f*(3-2*f);
  const gap=.326-sign*e[2]-slope*e[0];
  if (gap < .0001) return false;
  const n=norm(mv(J.C,[slope,0,sign]));
  const v=sub(el,sh), along=dot(v,n);
  const to=along+gap/Math.hypot(1,slope);
  const tangent=norm(sub(v,mul(n,along)));
  const upper=add(mul(n,to),mul(tangent,Math.sqrt(Math.max(0,DIM.upper**2-to*to))));
  const target=add(sh,upper);
  const fore=norm(sub(wr,target));
  const wrist=add(target,mul(fore,DIM.fore));
  const axis=norm(sub(wrist,sh));
  J['el'+s]=target;
  J['wr'+s]=wrist;
  return {h:sub(wrist,J.chest),e:norm(sub(upper,mul(axis,dot(upper,axis))))};
}

const ARM_GAP = .10;

function pushBody(pt,J,r) {
  let best=pushTorso(pt,J,r);
  for (const d of [pushCapsule(pt, J.neck, J.head, .068+r),
    pushSphere(pt,J.head,.12+r), pushCapsule(pt,J.hipL,J.knL,.104+r),
    pushCapsule(pt,J.hipR,J.knR,.104+r)]) {
    if (d && (!best || dot(d,d)>dot(best,best))) best=d;
  }
  return best;
}

// Both fighters face local +X. Rotate a probe by half a turn into the
// other fighter's frame, then rotate the separation vector back. A
// crowded attack yields towards its owner, never through the far side.
function contactPush(pt,J,r,other,gap) {
  const self=pushBody(pt,J,r);
  if (!other || pt[0]+other.pel[0]+.76<gap) return self;
  const point=[gap-pt[0],pt[1],-pt[2]];
  let d=pushBody(point,other,r);
  for (const sh of [other.shL,other.shR]) {
    const shoulder=pushSphere(point,sh,.085+r);
    if (shoulder && (!d || dot(shoulder,shoulder)>dot(d,d))) d=shoulder;
  }
  if (!d) return self;
  const back=[-Math.max(Math.abs(d[0]),.62*len(d)),d[1],-d[2]];
  return self ? add(self,back) : back;
}

export function solidify(p, iters = 4, other = null, gap = 0) {
  across(p);
  for (let it = 0; it < iters; it++) {
    const J = solve(p);
    let moved = false;
    for (const s of ['L', 'R']) {
      const fix = clearShoulder(J,s);
      if (fix) {
        p['h'+s]=fix.h;
        p['e'+s]=fix.e;
        moved=true;
      }
      const el=J['el'+s], wr=J['wr'+s], dir=norm(sub(wr,el));
      // Distances from the wrist, positive towards the fingertips. The gi
      // ends at 70% of the forearm; the exposed wrist is much narrower.
      let c=[0,0,0], mass=0;
      for (const [x,r] of [[-.205,.072],[-.14,.072],[-.086,.071],[0,.04],[.061,.048],[.091,.039],[.102+.07*J['open'+s],.027]]) {
        const d=contactPush(add(wr,mul(dir,x)),J,r,other,gap);
        if (!d) continue;
        const w=len(d);
        c=add(c,mul(d,w));
        mass+=w;
      }
      if (mass>.0001) {
        p['h'+s]=add(p['h'+s],mul(c,Math.min(1.05/mass,.05/len(c))));
        moved=true;
      }
      const de=contactPush(el,J,.073,other,gap);
      if (de && len(de)>.0002) {
        const upper=sub(el,J['sh'+s]), axis=norm(sub(wr,J['sh'+s]));
        const pole=norm(sub(upper,mul(axis,dot(upper,axis))));
        p['e'+s]=norm(add(pole,mul(de,Math.min(7,.35/len(de)))));
        moved=true;
      }
    }
    // האמות זו מול זו
    {
      const eL = J.elL, eR = J.elR;
      const tL = add(J.wrL, mul(norm(sub(J.wrL, eL)), .103+.068*J.openL)), tR = add(J.wrR, mul(norm(sub(J.wrR, eR)), .103+.068*J.openR));
      const [a, b, sa, sb] = segSeg(eL, tL, eR, tR);
      const d = sub(a, b), L = len(d);
      if (L < ARM_GAP) {
        // אם הן ממש חוצות זו את זו, הקדמית היא זו ששורש כף היד שלה קדמי יותר במערכת החזה
        let n;
        if (L > 0.012) n = mul(d, 1 / L);
        else { const fx = [J.C[0][0], J.C[1][0], J.C[2][0]]; n = mul(fx, dot(sub(J.wrL, J.wrR), fx) >= 0 ? 1 : -1); }
        const push = (ARM_GAP - L) * 0.5;
        // הדחיפה חלשה ליד המרפק (שם היד לא יכולה לזוז) וחזקה ליד כף היד
        p.hL = add(p.hL, mul(n, push * (0.5 + sa))); p.hR = sub(p.hR, mul(n, push * (0.5 + sb)));
        moved = true;
      }
    }
    if (!moved) break;
  }
  return p;
}
