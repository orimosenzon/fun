import {Vector3, Euler} from '../lib/three.module.min.js';
import {scenery} from './contact.js';
import {Turbine,Flow} from './dynamics.js';
import {Body} from './body.js';
import {mix,clamp} from './land.js';

export const locations=[
  {title:'גשר העמק',x:-55,z:662,spawn:[-22,150,875,0]},
  {title:'המפל הגדול',x:-278,z:208,spawn:[-57,76,404,-.78]},
  {title:'אי הקפלה',x:155,z:-505,spawn:[64,38,-228,.31]},
  {title:'כפר האגם',x:380,z:-1491,spawn:[314,66,-1215,.23]},
  {title:'מצוק הקרח',x:-439,z:-845,spawn:[-161,158,-768,-1.27]},
  {title:'האגם הדרומי',x:125,z:1690,spawn:[120,49,1412,Math.PI]}
];
export const follow=(a,b,rate,dt)=>mix(a,b,1-Math.exp(-dt*rate));
const angle=x=>Math.atan2(Math.sin(x),Math.cos(x));
const bounds=(x,z)=>Math.hypot(x/2340,z/2670);

const STEP=1/240, G=9.81;
const MASS=315, INERTIA=new Vector3(174,151,48);
const TRACK=.49, LENGTH=.784, DROP=-.224;
const mainArm=new Vector3(0,-.114,.829);
const v=()=>new Vector3();
const blend=(lo,hi,x)=>{const a=clamp((x-lo)/(hi-lo));return a*a*(3-2*a)};
const abs=Math.abs;

export class Flight{
  constructor(land){
    this.land=land;this.ground=land.ground;this.obstacle=scenery(land);
    this.body=new Body(MASS,INERTIA);
    this.euler=new Euler(0,0,0,'YXZ');
    this.engine=new Turbine();this.flow=new Flow();
    this.main=v();this.moment=v();
    this.previous=v();
    this.jets=[];
    for(const side of [-1,1])for(const end of [-1,1]){
      this.jets.push({side,end,arm:new Vector3(side*TRACK,DROP,end*LENGTH),force:v(),demand:v()});
    }
    this.reset(0);
  }
  rebuild(){this.obstacle=scenery(this.land)}
  get x(){return this.body.position.x} set x(a){this.body.position.x=a}
  get y(){return this.body.position.y} set y(a){this.body.position.y=a}
  get z(){return this.body.position.z} set z(a){this.body.position.z=a}
  get vx(){return this.body.velocity.x}
  get vy(){return this.body.velocity.y}
  get vz(){return this.body.velocity.z}
  get yaw(){return this.azimuth}
  set yaw(a){
    this.azimuth=a;
    this.body.attitude.setFromEuler(this.euler.set(this.pitch,-a,-this.bank,'YXZ'));
  }
  reset(i){
    let [x,y,z,yaw]=i===-1?this.land.takeoff:locations[i].spawn;
    // Give the player a clear start even if they built over a launch point.
    y=Math.max(y,this.ground(x,z)+8);
    while(this.obstacle(x,y,z,2))y+=5;
    this.body.reset(x,y,z,yaw);
    this.engine.reset(this.body,MASS*G);
    Object.assign(this,{azimuth:yaw,speed:0,airspeed:0,target:0,bank:0,pitch:0,turn:0,boost:0,
      power:.08,thrust:0,heading:yaw,age:0,border:false,clearance:y-Math.max(this.ground(x,z),0),start:i,
      yawRate:0,pitchRate:0,bankRate:0,forwardG:0,sideG:0,load:1,braking:0,lift:1,
      slip:0,spool:0,stick:0,rollStick:0,accumulator:0,crash:null,cut:false});
    this.flow.reset();this.main.setScalar(0);
    for(const j of this.jets)j.force.set(0,MASS*G/4,0);
  }
  advance(dt,input){
    if(this.crash)return;
    this.accumulator+=dt;
    while(!this.crash&&this.accumulator>=STEP-1e-10){
      this.step(STEP,input);
      this.accumulator-=STEP;
    }
  }
  // Resolve the requested body force and moment into one gimballed exhaust
  // and four lift nozzles. Each nozzle has its own lag and finite thrust.
  allocate(dt,side,lift,brake,torque){
    const body=this.body,jet=this.main,T=this.spool;
    const trimX=clamp(.56*torque.y/mainArm.z,-T*.24,T*.24);
    const trimY=clamp((-mainArm.y*T-torque.x*.48)/mainArm.z,-T*.29,T*.29);
    jet.set(follow(jet.x,trimX,27,dt),follow(jet.y,trimY,27,dt),-T);
    body.apply(jet,mainArm);
    const sx=side-jet.x,up=lift-jet.y;
    const roll=(torque.z-body.torque.z+DROP*sx)/(4*TRACK);
    const pitch=(DROP*brake-torque.x+body.torque.x)/(4*LENGTH);
    const yaw=(torque.y-body.torque.y)/(4*LENGTH);
    const mixLimit=Math.min(1,1760/(abs(roll)+abs(pitch)+1e-9));
    const reserve=(abs(roll)+abs(pitch))*mixLimit;
    const collective=clamp(up*.25,reserve,3880-reserve);
    let total=0,requested=0;
    for(const j of this.jets){
      const {end,side:k,force,demand}=j;
      demand.set(sx*.25+end*yaw,collective+(k*roll+end*pitch)*mixLimit,brake*.25);
      demand.clampLength(0,4150);
      requested+=demand.length();
    }
    const supply=Math.min(1,this.podSupply/Math.max(.001,requested));
    // A low jet impinging on the surface recirculates some exhaust. Each
    // nozzle sees a different gap when the bike banks or pitches.
    const slope=Math.sin(this.bank)*Math.cos(this.pitch);
    for(const j of this.jets){
      const {arm,force,demand}=j;
      const gap=Math.max(0,this.clearance+DROP-arm.x*slope-arm.z*Math.sin(this.pitch));
      const loss=this.clearance>10?0:.061*Math.exp(-gap/1.82);
      demand.multiplyScalar(supply*(1-loss));
      force.lerp(demand,1-Math.exp(-dt*27));
      body.apply(force,j.arm);total+=force.length();
    }
    this.lift=total/(MASS*G);
  }
  // One simulation step covers about half a metre at top speed. Sweep the
  // short segment in substeps as needed and keep the first contact for FX.
  contact(){
    const {position:p,velocity:vel}=this.body,prev=this.previous;
    const belly=.54+.45*abs(Math.sin(this.bank))+.93*abs(Math.sin(this.pitch));
    const steps=Math.max(1,Math.ceil(p.distanceTo(prev)/.65));
    for(let i=1;i<=steps;i++){
      const t=i/steps,x=mix(prev.x,p.x,t),y=mix(prev.y,p.y,t),z=mix(prev.z,p.z,t);
      const ground=this.ground(x,z),surface=Math.max(0,ground);
      const hit=this.obstacle(x,y,z,.78);
      if(!hit && y>surface+belly)continue;
      if(!hit && ground>0 && vel.lengthSq()<81 && vel.y>-3.2 && abs(this.bank)<.31 && this.gentleSlope(x,z,vel)){
        // Only a slow, upright touchdown on solid ground can settle on the skids.
        p.y=surface+belly;
        vel.y=Math.max(0,vel.y);vel.x*=.988;vel.z*=.988;
        return;
      }
      p.set(x,hit?y:surface+belly,z);
      this.crash={kind:hit||(ground<=0?'water':'ground'),position:p.clone(),velocity:vel.clone(),speed:vel.length()};
      vel.setScalar(0);
      this.airspeed=this.power=this.boost=this.spool=this.lift=0;
      return;
    }
  }
  gentleSlope(x,z,vel){
    const dx=this.ground(x+.5,z)-this.ground(x-.5,z);
    const dz=this.ground(x,z+.5)-this.ground(x,z-.5);
    return dx*dx+dz*dz<.21 && vel.y-dx*vel.x-dz*vel.z>-3.2;
  }
  step(dt,{gas=0,steer=0,climb=0,boost=false,brake=false,cut=false}){
    this.age+=dt;this.cut=cut;
    const b=this.body,omega=b.omega,vel=b.velocity;
    const edge=bounds(this.x,this.z);
    if(edge>(this.land.takeoff ? .965 : .864))this.border=true;
    if(edge<.787)this.border=false;
    if(this.border)steer=clamp(angle(Math.atan2(-this.x,this.z)-this.yaw)*1.84,-1,1);
    this.target=brake?0:clamp(this.target+(gas<0?26:23)*gas*dt,0,73);
    if(boost&&!brake)this.target=Math.max(22,this.target);
    this.boost=follow(this.boost,boost&&!brake&&!this.border?1:0,4.2,dt);
    this.rollStick=follow(this.rollStick,steer,10,dt);
    this.stick=follow(this.stick,climb,9,dt);
    const cy=Math.cos(this.yaw),sy=Math.sin(this.yaw);
    const cb=Math.cos(this.bank),sb=Math.sin(this.bank),cp=Math.cos(this.pitch),sp=Math.sin(this.pitch);
    const horizontal=Math.hypot(vel.x,vel.z);
    const sideSpeed=vel.x*cy+vel.z*sy;
    const along=vel.x*sy-vel.z*cy;
    const normal=vel.y*cp-along*sp;
    this.yawRate=(omega.x*sb-omega.y*cb)/Math.max(.2,cp);
    this.pitchRate=omega.x*cb+omega.y*sb;
    this.bankRate=-omega.z+this.yawRate*sp;
    this.slip=sideSpeed;
    const cruise=blend(2,31,horizontal);
    // Stabilize attitude with torque only. No terrain look-ahead or altitude hold.
    const bankLimit=Math.min(1.22,Math.atan2(horizontal*.63,G));
    // Pulling through a tight arc leaves a little more of the finite
    // thrust pointing up. The remaining bank still costs altitude.
    const rollTarget=this.rollStick*mix(.24,bankLimit,cruise)*(1-.075*Math.max(0,this.stick));
    let pull=this.stick;
    if(this.y>1880)pull=Math.min(pull,clamp((2010-this.y)/110,-1,1));
    const pitchTarget=pull*mix(.255,.625,cruise)+clamp(this.forwardG*.016,-.034,.035);
    // Turn the nose into the arc traced by the thrust. A sideslip can persist
    // even after the pilot rolls level, especially when reversing a turn.
    const bankLoad=13*sb**4;
    const anticipated=(G+bankLoad)*sb;
    const coordinated=(mix(anticipated,this.sideG*G,.61)+sideSpeed*1.21)/Math.max(horizontal,12);
    const turnTarget=mix(1.34*this.rollStick,coordinated,cruise);
    this.turn=turnTarget;
    const dp=clamp(39*(pitchTarget-this.pitch)-10.4*this.pitchRate,-8,8);
    // Leave enough valve authority to arrest a roll on a full reversal
    // even if the turbine is still spooling up from idle.
    const rollRate=clamp((44/10.6)*(rollTarget-this.bank),-2.85,2.85);
    const dr=clamp(10.6*(rollRate-this.bankRate),-13,13);
    const dy=clamp(7.1*(turnTarget-this.yawRate),-7,7);
    this.moment.set(dp*cb+dy*sb*cp,dp*sb-dy*cb*cp,-dr+dy*sp).multiply(INERTIA);

    const flow=this.flow,engine=this.engine;
    flow.sample(this);
    const {local:air,speed,pressure}=flow;
    this.airspeed=speed;

    // The throttle sets a trim thrust for level flight. The turbine can
    // spool up to reach the setting, but never cancels gravity along a dive.
    const desired=this.border?Math.min(52,this.target):mix(this.target,118,this.boost);
    const measured=mix(along,vel.length(),cruise);
    const error=desired-measured;
    const trim=engine.trim(this.y,desired,MASS*G)/MASS;
    const braking=brake||gas<0||this.border||desired===0;
    const chase=error>0?error*(gas>0||boost?1.94:.52):error*(braking?2.5:.09);
    const accel=trim+clamp(chase,brake?-36:-21,24+this.boost*13);
    const thrust=clamp(accel*MASS,0,8230+this.boost*5500);
    const stopping=braking?Math.max(0,-accel*MASS):0;
    const dragBrake=Math.min(pressure*speed*2.45,stopping*.84);
    if(speed>.01)flow.drag.addScaledVector(air,-dragBrake/speed);
    const reverse=Math.min(9280,stopping-dragBrake);
    this.braking=follow(this.braking,clamp(stopping/9000),8,dt);

    // Collective is applied along body-up, so rolling diverts support into
    // lateral acceleration. Pitch changes both the main jet's vertical force
    // and the lift jets' longitudinal component. Limit cross-flow damping
    // to leave the pilot a real pull-out distance after a fast descent.
    // Leave more of the pitch response to aerodynamic lift as speed builds.
    const damping=clamp(-normal*mix(1.03,.44,cruise),-10,14);
    const collective=cut?0:clamp(G+bankLoad+damping+pull*mix(14,pull>0?8:5.5,cruise),0,39);
    const rudder=clamp(-sideSpeed*mix(brake?3.9:2.12,.37,cruise),-5,5);
    // Swivel the pods for a near-vertical takeoff while the main jet is idling.
    const swivel=(1-cruise)*collective*cb*Math.tan(this.pitch);
    const brakingForce=reverse-MASS*swivel;
    const steering=Math.abs(this.moment.x)/LENGTH+Math.abs(this.moment.z)/TRACK;
    const pods=Math.hypot(MASS*rudder,Math.max(MASS*collective,steering),brakingForce,this.moment.y/LENGTH);
    engine.update(dt,this.y,thrust,pods,this.boost,brake);
    this.spool=engine.rear;
    this.power=.065+.935*Math.sqrt(this.spool/13730);
    this.thrust=this.spool/MASS;
    this.podSupply=engine.share*pods;
    this.allocate(dt,MASS*rudder,MASS*collective,brakingForce,this.moment);
    flow.apply(b,engine.core);
    b.torque.addScaledVector(omega,-(11+speed*.43));
    this.previous.copy(b.position);
    b.integrate(dt,G,engine.momentum);

    this.contact();
    if(this.y>2080){this.y=2080;vel.y=Math.min(vel.y,0)}
    this.euler.setFromQuaternion(b.attitude,'YXZ');
    this.azimuth+=angle(-this.euler.y-this.azimuth);
    this.bank=-this.euler.z;this.pitch=this.euler.x;
    this.speed=vel.length();
    if(horizontal>.18)this.heading=Math.atan2(vel.x,-vel.z);
    this.clearance=this.y-Math.max(0,this.ground(this.x,this.z));
    const a=b.acceleration;
    this.forwardG=follow(this.forwardG,(a.x*sy-a.z*cy)/G,8,dt);
    this.sideG=follow(this.sideG,(a.x*cy+a.z*sy)/G,8,dt);
    this.load=follow(this.load,Math.hypot(a.x,a.y+G,a.z)/G,10,dt);
  }
}
