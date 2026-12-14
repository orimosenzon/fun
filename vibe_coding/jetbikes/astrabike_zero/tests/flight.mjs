import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {Vector3} from '../lib/three.module.min.js';
import {Turbine,Flow} from '../js/dynamics.js';
import {Body} from '../js/body.js';
import {Flight,locations} from '../js/flight.js';
import {clamp,mix} from '../js/land.js';
// The free-body solver is tested without stabilization, aero or thrusters.
const mass=315,free=new Body(mass,new Vector3(174,151,48));
free.reset(0,0,0,0);
free.apply(new Vector3(0,240,0),new Vector3(.5,0,-.8));
free.integrate(1/240,0);
assert.ok(free.angularMomentum.distanceTo(new Vector3(.8,0,.5))<1e-12);
assert.ok(Math.abs(free.velocity.y-1/mass)<1e-12);
free.reset(0,100,0,.7);
free.velocity.set(100,5,12);
const L=new Vector3(120,62,-81);
free.angularMomentum.copy(L);
const energy=()=>free.rates(free.attitude,free.angularMomentum).clone().multiply(free.inertia).dot(free.omega)*.5;
const e0=energy(),omega0=free.omega.clone();
for(let i=0;i<240*60;i++)free.integrate(1/240,0);
assert.ok(free.angularMomentum.equals(L));
assert.ok(free.omega.distanceTo(omega0)>.1); // asymmetric top precesses
assert.ok(Math.abs(energy()/e0-1)<1e-5);
assert.ok(Math.abs(free.attitude.length()-1)<1e-12);
assert.ok(free.velocity.equals(new Vector3(100,5,12)));
free.reset(0,100,0,0);
for(let i=0;i<480;i++)free.integrate(1/240);
assert.ok(Math.abs(free.position.y-(100-2*9.81))<1e-9);
console.log('Torque-free rotation, translational momentum, thrust moment and free fall passed.');

// Accelerating the shaft cannot create net angular momentum. With
// external torque off, a pitch impulse also precesses the rotor axis.
free.reset(0,0,0,0);
for(let j=1;j<=240;j++)free.integrate(1/240,0,-48*j/240);
assert.ok(free.angularMomentum.length()<1e-12&&Math.abs(free.omega.z-1)<1e-10);
const engine=new Turbine();
free.reset(0,0,0,0);engine.reset(free,315*9.81);
const L0=free.angularMomentum.clone();
free.angularMomentum.x+=85;
for(let j=0;j<240;j++)free.integrate(1/240,0);
assert.ok(free.angularMomentum.equals(L0.add(new Vector3(85,0,0))));
assert.ok(Math.abs(free.omega.y)>.05);
// Increasing collective at the thrust ceiling diverts pressure from the tail.
for(let j=0;j<360;j++)engine.update(1/240,0,8000,3200,0,false);
const cruiseJet=engine.rear;
for(let j=0;j<360;j++)engine.update(1/240,0,8000,10600,0,false);
assert.ok(engine.rear<cruiseJet*.55&&engine.share>.99);
const flow=new Flow();
flow.windScale=0;
free.reset(0,0,0,0);
const sample={x:0,y:95,z:0,age:0,body:free,ground:()=>0,clearance:95};
free.velocity.set(0,-4,-40);flow.sample(sample);
const lift=flow.lift;
free.velocity.multiplyScalar(2);flow.sample(sample);
assert.ok(lift>0&&Math.abs(flow.lift/lift-4)<1e-10);
assert.ok(Math.abs(flow.foil.dot(flow.local))<1e-8&&flow.drag.dot(flow.local)<0);
free.velocity.y=8;flow.sample(sample);assert.ok(flow.lift<0);
flow.windScale=1;sample.ground=x=>x*.7;flow.sample(sample);
const uphill=flow.wind.y;sample.ground=x=>-x*.7;flow.sample(sample);
assert.ok(uphill>flow.wind.y);
console.log('Shaft reaction, precession, shared core, lift, drag and ridge wind passed.');

const get=name=>readFileSync(new URL('../assets/'+name,import.meta.url));
const data=get('relief.bin'),raw=get('stands.bin');
const map=new Uint16Array(data.buffer,data.byteOffset,data.byteLength/2);
const trees=new Float32Array(raw.buffer,raw.byteOffset,raw.byteLength/4);
const land={trees,village:JSON.parse(get('village.json')),ground(x,z){
  const i=clamp(x/3+1024,0,2047.999), j=clamp(z/3+1024,0,2047.999), a=i|0, b=j|0, id=a+b*2049;
  return mix(mix(map[id],map[id+1],i-a),mix(map[id+2049],map[id+2050],i-a),j-b)/24-48;
}};
// A small landing is survivable. A fast skim or a collision with an
// obstacle must actually stop the bike, including between render frames.
const testLand={ground:()=>10,trees:[33,10,23,1,1],village:{plots:[[76,50,9,1,0]]}};
const flat=new Flight(testLand);
flat.body.position.set(0,10.6,0);flat.body.velocity.set(0,-2,0);
flat.advance(.16,{});
assert.ok(!flat.crash&&flat.y>=10.54);
flat.reset(0);flat.body.position.set(0,10.6,0);flat.body.velocity.set(27,-2,0);
flat.advance(.16,{});
assert.equal(flat.crash.kind,'ground');
flat.reset(0);flat.body.position.set(33,16,16);flat.body.velocity.set(0,0,-118);
flat.advance(.15,{});assert.equal(flat.crash.kind,'tree');
assert.equal(flat.obstacle(76,16,50),'house');
assert.equal(flat.obstacle(76,43,56.57),'tower');
assert.equal(flat.obstacle(-108.5,33,662),undefined);
assert.equal(flat.obstacle(-120,21,662),'bridge');
assert.equal(flat.obstacle(-108.5,44,662),'bridge');
const ramp=new Flight({...testLand,ground:x=>100+x*.5});
ramp.previous.set(-.3,100.54,0);ramp.body.position.set(.3,100.54,.2);
ramp.body.velocity.set(80,0,17);ramp.contact();
assert.equal(ramp.crash.kind,'ground');
assert.ok(ramp.crash.velocity.equals(new Vector3(80,0,17)));
const f=new Flight(land);
const idle={gas:0,steer:0,climb:0,boost:false,brake:false};
function simulate(duration,input,hz=60){
  for(let k=0;k<Math.round(duration*hz);k++){
    f.advance(1/hz,{...idle,...input});
    assert.ok(Number.isFinite(f.x+f.y+f.z+f.bank+f.yaw));
    assert.ok(f.clearance>=.53||f.crash,'bad clearance '+f.clearance);
    assert.ok(Math.abs(f.x)<2740&&Math.abs(f.z)<2910,'escaped terrain');
  }
}
for(let i=0;i<locations.length;i++){
  f.reset(i);assert.ok(f.clearance>5);
  let near=Infinity;
  for(let s=0;s<10&&near>=117;s++){
    simulate(1,{gas:1});assert.ok(!f.crash);
    near=Math.min(near,Math.hypot(f.x-locations[i].x,f.z-locations[i].z));
  }
  assert.ok(near<117,'direct flight to '+locations[i].title+' misses by '+near);
}
// A brief input imparts angular momentum. Releasing the stick cannot
// instantly reverse the bank or redirect the existing velocity vector.
f.reset(0);
simulate(.15,{gas:1});
assert.ok(f.speed>0&&f.speed<1);
simulate(5,{gas:1});
simulate(.25,{steer:1});
const before=f.bank;
assert.ok(before>.1&&f.bankRate>.4&&f.yaw<.1);
assert.ok(f.jets[0].force.y>f.jets[2].force.y);
simulate(.05,{});
assert.ok(f.bank>before&&f.bankRate>0);
simulate(.45,{steer:1});
assert.ok(Math.abs(f.yaw-f.heading)>.003);
simulate(2,{});
assert.ok(Math.abs(f.bank)<.025);
f.reset(0);
simulate(7,{gas:1});simulate(4,{climb:-1});
assert.ok(f.speed>77&&f.vy<-40);
simulate(3,{climb:-1});
assert.equal(f.crash.kind,'water');
assert.ok(f.crash.speed>78&&f.speed===0);
const frozen=f.age;
simulate(1,{climb:1});
assert.equal(f.age,frozen);
f.reset(0);simulate(7,{gas:1});simulate(2,{climb:-1});
const y=f.y;simulate(.48,{climb:1});
assert.ok(f.vy<-14&&f.y<y-8);
simulate(1.52,{climb:1});assert.ok(f.vy>10&&!f.crash);
f.reset(0);simulate(5,{gas:1});
const entry=f.speed;
simulate(2,{steer:1,climb:1});
assert.ok(Math.abs(f.slip)<6&&f.yaw>.68&&f.load>2&&f.vy>15);
assert.ok(f.speed>entry*.75&&f.speed<entry*.95);
f.reset(0);simulate(7,{gas:1});
const level=f.y;simulate(4,{steer:1});
assert.ok(f.y<level-6&&f.vy<-3&&f.load>1.8);
f.reset(0);simulate(7,{gas:1});simulate(3,{climb:1});
assert.ok(f.y>212&&f.speed<66&&f.vy>35);
const endpoints=[];
for(const hz of [30,60,120]){
  f.reset(0);
  simulate(4,{gas:1},hz);assert.ok(f.speed>69&&f.speed<72);
  simulate(1,{},hz);assert.ok(f.speed>72);
  const origin=[f.x,f.y];
  simulate(.9,{steer:-1,climb:1},hz);
  assert.ok(f.bank<-.9&&f.pitch>.43&&f.x<origin[0]-2&&f.y>origin[1]+4);
  assert.ok(f.vy>9&&f.yawRate<-.23&&f.vx<-8);
  // Arc length is now speed dependent. The horizontal velocity persists
  // across release, and does not jump directly onto the new heading.
  simulate(2,{boost:true},hz);assert.ok(f.speed>112);
  endpoints.push([f.x,f.z]);
  simulate(1,{brake:true},hz);
  assert.ok(f.speed>60&&f.speed<85);
  simulate(4,{brake:true},hz);
  assert.ok(f.speed<.1);
}
for(const [x,z] of endpoints)assert.ok(Math.hypot(x-endpoints[0][0],z-endpoints[0][1])<1e-8);
f.reset(2);simulate(1,{cut:true});
assert.ok(f.vy<-9.1&&f.vy>-9.81&&f.load<.1);
simulate(1,{cut:true});
assert.ok(f.y<20&&f.y>18);
simulate(1,{cut:true});
assert.equal(f.crash.kind,'water');
f.reset(2);simulate(10,{climb:-1});assert.equal(f.crash.kind,'water');
f.flow.windScale=0;
f.reset(0);simulate(4,{});assert.ok(Math.abs(f.y-150)<.01);
f.flow.windScale=1;f.reset(0);simulate(4,{});
assert.ok(Math.abs(f.y-150)<.4&&f.speed<.35&&f.flow.wind.length()>1);
f.reset(4);simulate(10,{gas:1});assert.equal(f.crash.kind,'ground');
assert.ok(f.crash.speed>65,'no automatic braking on approach to a cliff');
console.log('Six starts, steering, speed, free fall, bank sink, recovery, impact and frame rates passed.');

if(process.argv.includes('--stress')){
  let seed=61,hits=0;
  const rand=()=> (seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296;
  for(let i=0;i<45;i++){
    f.flow.windScale=[1,0,2.6][Math.floor(i/15)];
    f.reset(i%locations.length);
    for(let s=0;s<55;s++){
      if(f.crash){hits++;f.reset((i+s)%locations.length)}
      const input={gas:rand()<.8?1:0,steer:Math.round(rand()*2-1),climb:Math.round(rand()*2-1),
                   brake:rand()<.09,boost:rand()<.45,cut:rand()<.11};
      const duration=1+rand()*2.7;
      for(let j=0;j<duration*30&&!f.crash;j++){
        f.advance(1/30,input);
        assert.ok(Number.isFinite(f.speed)&&Math.abs(f.bank)<1.55&&Math.abs(f.pitch)<1);
        assert.ok(f.speed<160&&Math.hypot(f.x/2340,f.z/2670)<1.08);
      }
    }
  }
  console.log('Randomized flights, impacts and restarts:',hits);
  assert.ok(hits>0);
}
