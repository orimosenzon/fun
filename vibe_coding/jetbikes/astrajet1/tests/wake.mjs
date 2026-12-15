import assert from 'node:assert/strict';
import {JetWake} from '../js/alps/wake.js';
import {AlpineFlight} from '../js/alps/flight.js';
import {Bike} from '../js/sim/bike.js';

const f=new AlpineFlight({trees:[],village:{plots:[]},ground:()=>-5});
const bike=new Bike();bike.L.fill(bike.mp.m*9.81/4);f.sync({bike,tick:0});
f.x=f.z=0;f.y=2.6;
const wake=new JetWake({});
const run=(time,hz=60)=>{
  for(let i=0;i<Math.round(time*hz);i++)wake.update(1/hz,f);
};
const peak=()=>Math.max(...wake.h);
const average=()=>wake.h.reduce((sum,h)=>sum+h,0)/wake.h.length;
const wet=()=>Math.max(...wake.foam);

// The pressure pulse raises a rim and depresses its centre, conserving
// water and advancing independently of render frame rate.
run(1,30);
assert.ok(peak()>.02&&Math.min(...wake.h)<-.1);
assert.ok(Math.abs(average())<1e-6&&wet()>.7);
const first=wake.h.slice();
wake.reset();run(1,120);
assert.deepEqual(wake.h,first);
f.cut=true;run(.5);
assert.ok(wet()>.1&&wet()<.6&&peak()>.005);
run(4);
assert.equal(wake.rect.z,0);
assert.equal(peak(),0);
assert.equal(wet(),0);

// A turn changes the new imprint without dragging the old one with it.
f.cut=false;
run(.5);
const cells=Math.sqrt(wake.h.length);
const at=(x,z)=>{
  const index=(p,centre)=>Math.floor(cells*(.5+(p-centre)*wake.rect.z));
  return wake.foam[index(x,wake.rect.x)+cells*index(z,wake.rect.y)];
};
for(let i=0;i<30;i++){
  f.z-=.3;wake.update(1/60,f);
}
f.yaw=Math.PI/2;
for(let i=0;i<15;i++){
  f.x+=.4;wake.update(1/60,f);
}
assert.ok(at(0,0)>.08&&at(0,-8)>.15&&at(5,-9)>.2);
assert.ok(at(5,0)<.001&&at(-6,-9)<.001);
wake.reset();f.y=14;run(.5);
assert.equal(peak(),0);
f.y=2;f.ground=()=>1;run(.5);
assert.equal(wet(),0);
console.log('Wave displacement, frame rates, decay, turning trail, high flight and dry land passed.');
