// Sample real paths, including the spaces between key poses. Run with node tools/test_motion.mjs.
import assert from 'node:assert/strict';
import { DIM, solve, mirrorPose, sub, len, dot, mv, soleDepth, solidify } from '../js/body.js';
import { KAMAE, TECH, poseAt } from '../js/techniques.js';
import { armContact } from './arm_clearance.mjs';
import { KATAS } from '../js/katas.js';
import { buildKata, timeline, kataPoseAt } from '../js/kata.js';

const joints = ['anL','anR','knL','knR','wrL','wrR','elL','elR','head','pel'];
const leftRight = ['L','R'];
const distance = (a,b) => len(sub(a,b));
const dt=1/120;
function sameJoints(a,b,label) {
  for (const name of joints) {
    const delta=distance(a[name],b[name]);
    assert.ok(delta<.001, label+' '+name+' moved '+delta+'m');
  }
}

let frames=0, worstKnee=0, worstElbow=0, worstTurn=0;
for (const tech of Object.values(TECH)) {
  const from=tech.id==='rei' ? tech.keys[0].pose : KAMAE;
  const at=t=>solve(poseAt(tech,t,from));
  for (const k of tech.keys) {
    sameJoints(at(k.t-1e-7),at(k.t+1e-7),tech.id+' key '+k.t);
    if (k.kime && tech.hit?.limb.startsWith('hand')) {
      const reach=at(k.t)['armStretch'+tech.hit.limb.at(-1)];
      assert.ok(reach>.985 && reach<1,tech.id+' punch target '+reach);
    }
  }
  let prev=at(0);
  for(let n=0;n<=Math.ceil(tech.dur/dt);n++) {
    const t=Math.min(tech.dur,n*dt);
    const p=poseAt(tech,t,from);
    const j=solve(p), label=tech.id+' at '+t;
    const hit=armContact(j);
    assert.ok(!hit,label+' '+hit);
    const mirrored=solve(poseAt(tech,t,mirrorPose(from),true));
    sameJoints(mirrored,solve(mirrorPose(p)),label+' mirror');
    const clearance=[];
    for(const s of leftRight) {
      const knee=distance(prev['kn'+s],j['kn'+s]);
      const elbow=distance(prev['el'+s],j['el'+s]);
      worstKnee=Math.max(worstKnee,knee);
      worstElbow=Math.max(worstElbow,elbow);
      assert.ok(knee<.16 && elbow<.17,label+' joint flip '+s);
      clearance.push(j['an'+s][1]-soleDepth(j['F'+s]));
      assert.ok(Math.abs(distance(j['hip'+s],j['kn'+s])-DIM.thigh)<1e-6,label+' thigh length');
      assert.ok(Math.abs(distance(j['el'+s],j['wr'+s])-DIM.fore)<1e-6,label+' forearm length');
      assert.ok(Math.abs(j['open'+s]-prev['open'+s])<.25,label+' instantaneous fist change');
    }
    const turn=Math.acos(Math.min(1,dot(mv(j.H,[1,0,0]),mv(prev.H,[1,0,0]))))*180/Math.PI;
    worstTurn=Math.max(turn,worstTurn);
    assert.ok(turn<18,label+' head turn '+turn);
    const floor=Math.min(...clearance);
    assert.ok(floor>=-.001 && floor<.001,label+' floor contact '+floor);
    prev=j;
    frames++;
  }
}

// The planted foot must hold during extension, recoil and landing.
for (const id of ['mae_j','mae_c','mawashi_j','mawashi_c','yoko','ushiro']) {
  const tk=TECH[id], kick=tk.keys.findIndex(k=>k.kime);
  const support=tk.hit.limb==='footL'?'anR':'anL';
  const at=t=>solve(poseAt(tk,t,KAMAE))[support];
  const start=tk.keys[kick-1].t, end=tk.keys[kick+2].t;
  for(let t=start;t<=end;t+=dt) assert.ok(distance(at(t),at(start))<1e-6,id+' sliding foot');
}

// An arbitrary seek must land on the same frame as continuous playback.
// Test both sides of each takeoff, landing, retraction and hold.
let boundaries=0;
for (const def of KATAS) {
  const K=buildKata(def), tl=timeline(K);
  const at=(t,out)=>solve(solidify(kataPoseAt(K,tl,t,out).pose));
  const scratch={};
  for(const m of tl.marks) {
    for(const t of [m.t0,m.tp,m.ta,m.tk,m.tpost].filter(x=>x!==null)) {
      sameJoints(at(t-1e-7,scratch),at(t+1e-7),def.id+' seam '+t);
      boundaries++;
    }
  }
}
console.log(frames,'combat frames at 120 Hz,', boundaries,'kata transitions passed');
console.log('Maximum displacement per sample, knee',worstKnee.toFixed(3),'m, elbow',worstElbow.toFixed(3),'m, head',worstTurn.toFixed(1),'degrees');
