import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {World,decodeWorld,fresh} from '../js/alps/world.js';

const base=(48+24)*24,map=new Uint16Array(2049*2049).fill(base);
const key=(x,z)=>Math.round(x/3)+1024+2049*(Math.round(z/3)+1024);
const land={map,ink:new Uint8Array(map.length),ground:(x,z)=>map[key(x,z)]/24-48,
  trees:new Float32Array([0,0,15,0,1,9,9,20,1,1]),village:{plots:[[90,90,8,0,.1]],roads:[]}};
const w=new World(land);
function dab(tool,x,z,options={},to){
  w.begin({tool,r:60,strength:28,size:11,level:32,density:47,softness:75,...options},x,z);
  if(to)w.extend(...to);
  assert.ok(w.end());
}
function snapshot(){
  const hash=createHash('sha256');
  for(const data of [map,land.ink,land.trees,JSON.stringify([land.village.plots,land.spawn])])hash.update(data);
  return hash.digest('hex');
}
const original=snapshot();
dab('rise',0,0,{strength:60},[118,0]);
assert.equal(land.ground(0,0),84);
assert.equal(land.ground(36,0),84,'overlapping stamps in a single drag do not stack');
dab('cut',0,0,{strength:49});
assert.equal(land.ground(0,0),35);
dab('level',0,0);assert.equal(land.ground(0,0),32);
dab('water',0,0);assert.equal(land.ground(0,0),-28);assert.equal(land.trees.length,0);
dab('restore',0,0);assert.equal(land.trees.length,10);
dab('erase',0,0);assert.equal(land.trees.length,0);
dab('mixed',0,0);assert.ok(land.trees.length>0);
dab('snow',120,120);assert.equal(land.ink[key(120,120)],4);
dab('path',80,100);assert.equal(land.ink[key(80,100)],5);
dab('cabin',0,0,{from:[90,90],rotation:45,roof:3});
assert.equal(land.village.plots.length,1);
assert.equal(land.village.plots[0][4],Math.PI/4);
assert.equal(land.village.plots[0][5],3);
dab('spawn',210,210);assert.equal(land.spawn.height,32);
const changed=snapshot(),serialized=JSON.stringify(w.doc);
while(w.undo()){}
assert.equal(original,snapshot());
while(w.redo()){}
assert.equal(changed,snapshot());
w.load(fresh('islands','איים',4321));const generated=snapshot();
assert.ok(land.custom&&!land.village.plots.length&&!land.trees.length);
w.load(fresh('meadow'));assert.equal(land.ground(0,0),24);
w.load(fresh('islands','איים',4321));assert.equal(generated,snapshot());
w.load(decodeWorld(JSON.parse(serialized)));
assert.equal(changed,snapshot());
w.load(fresh('alps'));assert.equal(original,snapshot());
assert.throws(()=>decodeWorld({}));
assert.throws(()=>decodeWorld({...fresh(),strokes:[{tool:'cut',points:[[1,Infinity]]}]}));
assert.throws(()=>decodeWorld({...fresh(),strokes:[{tool:'other',points:[[1,2]]}]}));
console.log('Editor terrain, water, vegetation, buildings, spawn, undo, redo, template generation and round-trip passed.');
