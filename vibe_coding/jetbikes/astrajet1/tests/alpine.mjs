import assert from 'node:assert/strict';
import fs from 'node:fs';
import {loadWorld,ROOT} from './util.mjs';
import {AlpineFlight,locations} from '../js/alps/flight.js';
import {Game} from '../js/sim/game.js';
import {T,surfaceAt} from '../js/sim/terrain.js';
import {clamp,mix} from '../js/alps/land.js';
import {Autopilot} from '../js/sim/autopilot.js';
import {qrot} from '../js/sim/vmath.js';
import {Vector3} from '../lib/three.module.min.js';
loadWorld();
const raw=name=>fs.readFileSync(ROOT+'/assets/'+name);
const map=new Uint16Array(raw('relief.bin').buffer);
const land={trees:new Float32Array(raw('stands.bin').buffer),village:JSON.parse(raw('village.json')),ground(x,z){
  const i=clamp(x/3+1024,0,2047.999),j=clamp(z/3+1024,0,2047.999),a=i|0,b=j|0,k=a+b*2049;
  return mix(mix(map[k],map[k+1],i-a),mix(map[k+2049],map[k+2050],i-a),j-b)/24-48;
}};
const f=new AlpineFlight(land),g=new Game();
T.ext=f.region;
const step=(sec,ctl)=>{for(let j=0;j<sec*60;j++)g.update(1/60,ctl);f.sync(g)};
for(let i=0;i<locations.length;i++){
  f.start=i;g.load('alps');step(2,{});
  assert.equal(g.state,'fly');
  assert.ok(Math.abs(f.y-locations[i].spawn[1])<1);
  assert.ok(Math.abs(f.clearance+g.bike.mp.cg[1]+surfaceAt(f.x,f.z)-f.y)<.4);
  step(1,{throttle:1,turn:.7,pitch:.45});
  assert.ok(new Vector3(0,0,-1).applyQuaternion(f.body.attitude).distanceTo(new Vector3(...qrot(g.bike.q,[1,0,0])))<1e-9);
}
f.start=2;g.load('alps');step(1,{cut:true});
assert.ok(f.vy<-8&&g.bike.lift===0);
step(3,{cut:true});assert.equal(g.state,'crashed');assert.equal(g.bike.crash,'water');
f.start=0;g.load('alps');step(5,{throttle:1});
console.log('Over bridge',f.speed,f.clearance);
assert.ok(f.speed>54&&g.state==='fly');
step(1,{turn:1});assert.ok(f.bank>.25&&f.yaw>.06);
g.load('glacier');
const pilot=new Autopilot(g);
for(let i=0;i<60*85&&g.state!=='finished';i++){
  g.update(1/60,pilot.update());
  for(const e of g.events)if(['miss','gate','crash'].includes(e.type))console.log(e.type,g.cp,g.time.toFixed(1),g.bike.p.map(Math.round),e.reason||'');
  g.events.length=0;
}
assert.equal(g.cp,8);
assert.equal(g.crashes,0);
assert.equal(g.state,'finished');
console.log('Six launches, scene axes, cut, water impact, turning and Ice Line passed.');
