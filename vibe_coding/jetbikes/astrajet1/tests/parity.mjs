// Optional path to an Astra Jet checkout enables a tick-by-tick comparison.
// The fixed end point also works when running the tests in an isolated copy.
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
import {loadWorld} from './util.mjs';
import {Sim} from '../js/sim/sim.js';

loadWorld();
const current=new Sim();
let reference;
if(process.argv[2]){
  const fromOrigin=file=>import(pathToFileURL(resolve(process.argv[2],file)).href);
  (await fromOrigin('tests/util.mjs')).loadWorld();
  const {Sim:Origin}=await fromOrigin('js/sim/sim.js');
  reference=new Origin();
}
const sample=({bike:b})=>[...b.p,...b.v,...b.q,...b.w,b.eng.N,...b.L,b.R,b.fuel];
for(const sim of [current,reference])sim?.reset([2500,2400,1500],0,55);
for(let n=0;n<1200;n++){
  const controls={
    vt:n<780?82:26,
    turn:n<325?.83:n<720?-.6:0,
    pitch:n<170?.73:n<590?-.52:.17,
    strafe:n>770&&n<960?.9:0,
    boost:n>150&&n<540,brake:n>970
  };
  current.tick({...controls});
  if(reference){
    reference.tick({...controls});
    assert.deepEqual(sample(current),sample(reference),'control tick '+n);
  }
}
const end=[3209.4868992330976,2422.2884884896903,1629.5509498587787,39.51156309214618,6.248033023788719,8.947429667335951];
end.forEach((expected,i)=>assert.ok(Math.abs(sample(current)[i]-expected)<1e-6));
console.log(reference?'Matched Astra Jet at all 1200 control ticks.':'Reference flight endpoint matched.');
