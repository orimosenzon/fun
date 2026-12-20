// Shared between the fight simulation and kata. All paths are sampled from
// two poses: a seek, a mirrored replay and a live frame use the same motion.
import { DIM, Ry, mv, add, sub, mul, dot, cross, norm, swing, wrap, trunk, solve } from './body.js';

export const unit = x => Math.max(0, Math.min(1, x));
export const smooth = x => (x = unit(x), x*x*(3-2*x));
export const mix = (a,b,t) => a + (b-a)*t;
const blend = (a,b,t) => a.map((x,i) => mix(x,b[i],t));
const yaw = p => p.rot[0] + p.tw;
const sides = ['L','R'];

// Fast acceleration with a short braking phase. Zero velocity at both
// ends avoids a one-frame jump into a completely locked joint.
export function snap(t) {
  const x = unit(t);
  return x*x*x*(4-3*x);
}

// Bend directions live on a circle around the shoulder-wrist (hip-ankle)
// axis. Transport them to a common plane *before* interpolating, so the
// elbow/knee cannot jump across the limb when the old poles cancel.
function bend(J, s, leg) {
  const base = leg ? J['hip'+s] : J['sh'+s];
  const axis = norm(sub(leg ? J['an'+s] : J['wr'+s], base));
  const forward = mv(J.C,[1,0,0]);
  const rest = leg ? swing(norm([forward[0],0,forward[2]]),[0,-1,0],axis)
    : swing(mv(J.C,[0,-1,0]),forward,axis);
  const side = cross(axis,rest);
  const mid = sub(leg ? J['kn'+s] : J['el'+s], base);
  return {rest, side, angle:Math.atan2(dot(side,mid),dot(rest,mid))};
}

function swivel(A, B, P, s, leg, t) {
  const a = bend(A,s,leg).angle, b = bend(B,s,leg).angle;
  const {rest,side} = bend(P,s,leg);
  const angle = a + wrap(b-a)*t;
  return add(mul(rest,Math.cos(angle)), mul(side,Math.sin(angle)));
}

// Rotate thigh and shin separately. A straight line between ankle keys
// would shorten the leg mid-swing, pulling the knee down before extension.
function arc(a,b,t) {
  const u = norm(a), v = norm(b), angle = Math.acos(Math.max(-1, Math.min(1,dot(u,v))));
  if (angle < .001) return norm(blend(u,v,t));
  const tangent = norm(sub(v,mul(u,dot(u,v))));
  return add(mul(u, Math.cos(t*angle)),mul(tangent, Math.sin(t*angle)));
}
function unfold(p,A,B,P,s,thigh,shin) {
  const h = 'hip'+s, k = 'kn'+s, f = 'an'+s;
  const up = arc(sub(A[k],A[h]),sub(B[k],B[h]),thigh);
  const low = arc(sub(A[f],A[k]),sub(B[f],B[k]),shin);
  const ankle = add(add(P[h],mul(up,DIM.thigh)),mul(low,DIM.shin));
  p['f'+s] = [ankle[0],Math.max(0,ankle[1]-DIM.ankleH),ankle[2]];
  p['k'+s] = up;
}

// Pull the pelvis down just enough to put the planted sole on the floor
// in a long stance. Never drag a standing foot towards an unreachable hip.
export function plant(p) {
  const J = trunk(p);
  let drop = 0;
  for (const s of sides) {
    const f = p['f'+s], h = J['hip'+s];
    if (f[1] > .09) continue;
    const h2 = ((DIM.thigh+DIM.shin)*.999)**2 - (h[0]-f[0])**2 - (h[2]-f[2])**2;
    if (h2>0) drop = Math.max(drop,(h[1]-DIM.ankleH-f[1]-Math.sqrt(h2)) * smooth(1-f[1]/.09));
  }
  p.pel[1] -= Math.min(.09,drop);
  return p;
}

// A punch target specifies a height and line of attack. Find the furthest
// point on that line the actual arm can reach with a small bend left.
export function punchTarget(p,s,heading=0) {
  const R = Ry(-heading), reach = (DIM.upper + DIM.fore)*.997;
  const wrist = mv(R,p['h'+s]);
  for(let i=0;i<3;i++) {
    const J=trunk(p), shoulder=mv(R,sub(J['sh'+s],J.chest));
    wrist[0] = shoulder[0] + Math.sqrt(Math.max(.01, reach**2-(wrist[1]-shoulder[1])**2-(wrist[2]-shoulder[2])**2));
    p['h'+s] = mv(Ry(heading),wrist);
  }
}

// w contains the phase of each link of the chain (0..1). Arms travel in
// the moving rib cage frame, curving around the waist on the way to hikite.
export function interpolate(a,b,w,p={}) {
  const {core,feet=core,arms=core,twist=core,look=core} = w;
  p.pel = blend(a.pel,b.pel,core);
  p.rot = blend(a.rot,b.rot,core);
  p.tw = mix(a.tw,b.tw,twist);
  p.head = blend(a.head,b.head,look);
  // Keep the head on the same turn as the shoulders. The gaze can lead
  // them by up to the neck limit but never teleports to the other side.
  const aim = q => yaw(q) + Math.max(-1.48,Math.min(1.48,wrap(q.head[0]-yaw(q))));
  p.head[0] = mix(aim(a),aim(b),look);
  const Ra = Ry(-yaw(a)), Rb = Ry(-yaw(b)), Rt = Ry(yaw(p));
  for (const s of sides) {
    const f='f'+s, r=f+'r', h='h'+s, g='g'+s;
    const tf=w[f]??feet, ta=w[h]??arms;
    p[f]=blend(a[f],b[f],tf);
    p[r]=blend(a[r],b[r],w[r]??tf);
    p['k'+s]=a['k'+s];
    p['e'+s]=a['e'+s];
    const x=mv(Ra,a[h]), y=mv(Rb,b[h]);
    const local=blend(x,y,ta);
    // When crossing from one side to the other the wrist must pass
    // in front of the lapels, even at the midpoint of a turn.
    const dx=(y[0]-x[0])/.205, dz=(y[2]-x[2])/.267;
    const closest=unit(-(dx*x[0]/.205+dz*x[2]/.267)/(dx*dx+dz*dz||1));
    const d=Math.hypot(x[0]/.205+closest*dx,x[2]/.267+closest*dz);
    if (d<1.17 && Math.min(x[1],y[1])<.34) {
      const phi=mix(Math.atan2(x[2]/.267,x[0]/.205),Math.atan2(y[2]/.267,y[0]/.205),ta);
      const radius=mix(Math.hypot(x[0]/.205,x[2]/.267),Math.hypot(y[0]/.205,y[2]/.267),ta);
      const amount=smooth((1.17-d)/.55);
      local[0]=mix(local[0],Math.cos(phi)*radius*.205,amount);
      local[2]=mix(local[2],Math.sin(phi)*radius*.267,amount);
    }
    // Crossing above the collar still needs to clear the jaw. Use a
    // tapered envelope, so the hand is never pushed behind the shoulder.
    const height = smooth((local[1]+.18)/.18)*smooth((.46-local[1])/.14);
    const centre = smooth((.27-Math.abs(local[2]))/.18);
    const bow = smooth(ta*5)*smooth((1-ta)*5);
    local[0] += Math.max(0,.213-local[0])*centre*height*bow;
    // A bent arm cannot fold to zero length as the wrist travels past
    // its own shoulder. Give the wrist a rounded path in front of it.
    const near=Math.hypot(local[0],local[1]+.03,local[2]-(s==='L'?-.2:.2));
    local[0]+=.13*smooth((.27-near)/.21)*Math.sin(Math.PI*ta);
    p[h]=mv(Rt,local);
    p[g]=[mix(a[g][0],b[g][0],w.roll??ta),mix(a[g][1],b[g][1],w.grip??ta)];
  }
  if (w.shape) w.shape(p);
  plant(p);
  const A=solve(a), B=solve(b), P=solve(p);
  for (const s of sides) {
    p['e'+s]=swivel(A,B,P,s,false,w['h'+s]??arms);
    if (w.kick===s) unfold(p,A,B,P,s,w.thigh??feet,w.shin??feet);
    else p['k'+s]=swivel(A,B,P,s,true,w['f'+s]??feet);
  }
  return p;
}
