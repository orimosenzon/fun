import assert from 'node:assert/strict';
import { Stick, Boom } from '../js/ui/ride.js';
import { Sim } from '../js/sim/sim.js';
import { loadWorld } from './util.mjs';
import { yprOf } from '../js/sim/vmath.js';
loadWorld();
function response(fps, progressive, seconds) {
  const sim = new Sim(), stick = new Stick();
  sim.reset([2500,2400,1500],0,55);
  let bank = 0;
  for (let frame=0; frame<fps*2; frame++) {
    const key = frame < Math.round(seconds*fps) ? 1 : 0;
    const turn = progressive ? stick.axis('turn',key,1/fps,0.23) : key;
    sim.advance(1/fps, {turn, pitch:0, vt:55, noFloor:true});
    bank = Math.max(bank, Math.abs(yprOf(sim.bike.q)[2])*180/Math.PI);
  }
  return {bank,heading:Math.abs(yprOf(sim.bike.q)[0])*180/Math.PI};
}
for (const fps of [30,60,120]) {
  const a=response(fps,false,0.1), b=response(fps,true,0.1), c=response(fps,true,1);
  console.log(fps, 'Hz, 100 ms tap direct / progressive, 1s held', a,b,c);
  assert(b.heading < a.heading * 0.65 && b.heading > 0.25);
  assert(c.bank > 55);
  const boom = new Boom(), position = [];
  for (let f=0; f<=fps; f++) {
    const origin = [f*125/fps,930,0];
    boom.follow({setComponent:(i,v)=>position[i]=v},
      {getComponent:i=>origin[i]+[-5,1.6,f===0?0:2][i]},origin,1/fps,f===0);
    assert(Math.abs(position[0]-origin[0]+5)<1e-6);
  }
  assert(Math.abs(position[2]-2)<1e-6);
}
console.log('Ride checks passed');
