// Presentation bridge. Game.sim owns the only body and flight controller.
// Its local axes are forward / up / right. The alpine model faces -Z.
import {Vector3,Quaternion} from '../../lib/three.module.min.js';
import {yprOf,len,clamp} from '../sim/vmath.js';
import {G,REAR,LIFT} from '../sim/bike.js';
import {scenery} from './contact.js';
export const locations=[
  {title:'גשר העמק',x:-55,z:662,spawn:[-22,150,875,0]},
  {title:'המפל הגדול',x:-278,z:208,spawn:[-57,76,404,-.78]},
  {title:'אי הקפלה',x:155,z:-505,spawn:[64,38,-228,.31]},
  {title:'כפר האגם',x:380,z:-1491,spawn:[314,66,-1215,.23]},
  {title:'מצוק הקרח',x:-439,z:-845,spawn:[-161,158,-768,-1.27]},
  {title:'האגם הדרומי',x:125,z:1690,spawn:[120,49,1412,Math.PI]}
];

const modelAxes=new Quaternion().setFromAxisAngle(new Vector3(0,1,0),-Math.PI/2);
const vec=()=>new Vector3();
export class AlpineFlight{
  constructor(land){
    this.land=land;this.ground=land.ground;
    this.body={position:vec(),attitude:new Quaternion()};
    this.main=vec();this.engine={};
    this.jets=[0,2,1,3].map(index=>({index,force:vec(),arm:vec()}));
    this.start=0;this.rebuild();
    const surface=(x,z)=>Math.max(0,this.ground(x,z));
    this.region={
      groundAt:this.ground,waterAt:()=>0,half:3072,
      normalAt:(x,z)=>{
        const nx=surface(x-1.5,z)-surface(x+1.5,z),nz=surface(x,z-1.5)-surface(x,z+1.5);
        const m=Math.hypot(nx,3,nz);return [nx/m,3/m,nz/m];
      },
      hit:([x,y,z],r)=>this.obstacle(x,y,z,r),
      canopy:(x,z)=>this.obstacle.top(x,z),
      start:()=>{
        const [x,y,z,yaw]=this.start===-1?land.takeoff:locations[this.start].spawn;
        let height=Math.max(y,surface(x,z)+8);
        while(this.obstacle(x,height,z,2))height+=5;
        return {p:[x,height,z],yaw:Math.PI/2-yaw};
      }
    };
  }
  rebuild(){this.obstacle=scenery(this.land)}
  sync(game){
    const b=game.bike;
    const [yaw,pitch,roll]=yprOf(b.q);
    [this.x,this.y,this.z]=b.p;[this.vx,this.vy,this.vz]=b.v;
    this.speed=len(b.v);this.airspeed=b.airspeed;
    this.age=game.tick/120;this.clearance=Math.max(0,b.agl);
    this.pitch=pitch;this.bank=roll;this.yaw=Math.PI/2-yaw;
    this.bankRate=b.w[0];this.slip=b.v[0]*Math.sin(yaw)+b.v[2]*Math.cos(yaw);
    this.load=Math.hypot(b.acc[0],b.acc[1]+G,b.acc[2])/G;
    this.forwardG=(b.acc[0]*Math.cos(yaw)-b.acc[2]*Math.sin(yaw))/G;
    this.body.mass=b.mp.m;this.body.position.set(...b.p);
    this.body.attitude.set(b.q[1],b.q[2],b.q[3],b.q[0]).multiply(modelAxes);
    this.engine.rpm=b.eng.N;this.power=.058*clamp(b.eng.N*4,0,1)+.942*Math.sqrt(clamp(b.R/15000,0,1));
    this.boost=b.abOut;this.braking=b.brake;this.lift=b.lift/(b.mp.m*G);
    this.cut=!!game.cut;this.crash=game.state==='crashed'?this.crash:null;
    const pitchJet=REAR.cant+b.rp;
    this.main.set(Math.sin(b.ry),Math.sin(pitchJet)*Math.cos(b.ry),-Math.cos(pitchJet)*Math.cos(b.ry)).multiplyScalar(b.R*(1-.3*(b.rp*b.rp+b.ry*b.ry)));
    for(const {index:i,force,arm} of this.jets){
      const [x,y,z]=b.arm(LIFT[i].p);
      arm.set(z,y,-x);
      const th=Math.max(Math.PI/2,b.tilt)+b.va[i];
      force.set(0,Math.sin(th),-Math.cos(th)).multiplyScalar(b.L[i]*(1-.3*b.va[i]**2));
    }
  }
}
