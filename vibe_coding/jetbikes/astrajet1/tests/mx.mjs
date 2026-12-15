import assert from 'node:assert/strict';
import { loadWorld } from './util.mjs';
import { Game } from '../js/sim/game.js';
import { buildScenery } from '../js/sim/scenery.js';
import { lineZ } from '../js/sim/mx.js';
import { Recorder } from '../js/sim/replay.js';
loadWorld(); buildScenery();
const g=new Game(); g.load('mx');
const rec=new Recorder(g);
let jumps=0, bank=0, next=1, peak=0;
for(let i=0;i<60*65;i++) {
  const b=g.bike,[x,,z]=b.p;
  if (g.style.finished || g.state==='crashed') break;
  const d=48;
  const a=Math.atan2(lineZ(x+d)-z,d)-Math.atan2(b.v[2],b.v[0]);
  const turn=x<-1560?0:Math.max(-0.81,Math.min(0.81,a*2.2));
  if(jumps && b.agl>9 && next<=3 && !g.style.timer) g.style.pose(g,next++);
  g.update(1/60,{throttle:1,turn});
  rec.push(1/60,turn);
  peak=Math.max(peak,b.extension);
  if(process.argv.includes('-v') && i%30===0) console.log(i/60,x.toFixed(),(z-lineZ(x)).toFixed(),b.agl.toFixed(1),b.v[1].toFixed(1));
  for(const e of g.events) {
    if(e.type==='jump') jumps++;
    if(e.type==='bank') bank+=e.points;
    console.log((i/60).toFixed(2),e.type,e.reason??e.points??'');
  }
  g.events.length=0;
}
console.log('finish',g.bike.p,bank);
assert.equal(g.state,'finished');assert.equal(jumps,4); assert.equal(g.crashes,0);
assert(bank>=1000);assert(peak>0.99);
const copy = new Recorder(g);assert(copy.load(rec.dump()));
let found=false;
for(let t=7;t<13;t+=0.1){copy.apply(t);if(g.bike.extension>0.95)found=true;}
assert(found);

// An early press must not trigger a ground trick. A manually triggered
// jump uses engine thrust and can still earn a combo outside a ramp.
g.load('mx');
g.style.pose(g,1);assert.equal(g.style.timer,0);
g.update(1/60,{});
g.style.assist=false;
assert.equal(g.style.steer(g.bike,-.25),-.25);
for(let i=0;i<210;i++)g.update(1/60,{throttle:1});
assert(g.style.jump(g));assert(!g.style.jump(g));
for(let i=0;i<100;i++)g.update(1/60,{});
assert(g.bike.agl>6);
g.style.pose(g,1);
for(let i=0;i<45;i++)g.update(1/60,{});
g.style.pose(g,2);
assert.equal(g.style.queued,2);
for(let i=0;i<30;i++)g.update(1/60,{});
assert.equal(g.bike.figure,2);assert.equal(g.style.pending,350);
g.crash('ground');assert.equal(g.style.pending,0);assert.equal(g.bike.extension,0);
console.log('Manual jump, trick queue and interrupted combo passed.');
