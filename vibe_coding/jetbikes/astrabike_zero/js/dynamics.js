import {Vector3} from '../lib/three.module.min.js';
import {clamp} from './land.js';

// A single core drives the main exhaust and the four lift valves. The valves
// can redirect flow much faster than the compressor can change speed.
const DRY=14900, DUCT=.94, EXHAUST=1030, ROTOR=54;
const density=y=>Math.exp(-y/8650);
export class Turbine{
  reset(body,hover){
    this.core=hover/DUCT;
    this.rpm=Math.cbrt(this.core/(DRY*density(body.position.y)));
    this.split=1;this.rear=0;this.share=1;
    this.momentum=-ROTOR*this.rpm;
    body.rotorZ=this.momentum;
    body.angularMomentum.set(0,0,this.momentum).applyQuaternion(body.attitude);
  }
  trim(y,speed,weight){
    // Balance frontal drag and the momentum taken up by the engine intake
    // at the selected level-flight speed. No vertical-speed feedback here.
    const fraction=speed/EXHAUST;
    return (.56*density(y)*.64*speed*speed+weight/DUCT*fraction)/(1-fraction);
  }
  update(dt,y,main,pods,boost,brake){
    const limit=DRY*density(y),reheat=1+boost*.56;
    const request=pods/DUCT+main/reheat;
    const goal=Math.cbrt(clamp(request/limit,.085,1));
    const rate=clamp((goal-this.rpm)*(goal>this.rpm?6.4:7.2),-1.52,.56+.54*this.rpm);
    this.rpm+=rate*dt;
    this.momentum=-ROTOR*this.rpm;
    const available=limit*this.rpm**3;
    // A bypass dumps unused pressure on a chop. Prioritise lift over forward
    // thrust, but leave a brief loss of lift under sudden heavy demands.
    const draw=Math.min(available,request);
    const liftGas=Math.min(pods/DUCT,draw);
    const target=request>0?liftGas/draw:1;
    this.split+=clamp((target-this.split)*dt*26,-6*dt,6*dt);
    const lift=Math.min(liftGas,draw*this.split);
    this.share=pods>0?lift*DUCT/pods:0;
    const rear=Math.min(main,(draw-lift)*reheat);
    this.rear+=(rear-this.rear)*(1-Math.exp(-dt*(brake?24:15)));
    this.rear=Math.min(this.rear,(available-lift)*reheat);
    this.core=lift+this.rear/reheat;
  }
}

const fin=new Vector3(0,.06,.44),cp=new Vector3(0,0,.087),intake=new Vector3(0,0,-.34);
export class Flow{
  constructor(){
    this.windScale=1;
    this.wind=new Vector3();this.local=new Vector3();
    this.side=new Vector3();this.foil=new Vector3();this.ram=new Vector3();
    this.drag=new Vector3();
  }
  reset(){
    this.wind.setScalar(0);this.local.setScalar(0);
    this.speed=this.pressure=this.alpha=this.lift=0;
  }
  sample(f){
    const {x,y,z,age:t,ground,body:b}=f;
    const h=Math.max(0,f.clearance);
    const wind=this.wind;
    const u=x+1.4*t,w=z+2.3*t;
    // Broad cross-valley gusts and shorter eddies advect past the rider.
    // Use the playable height field, including player-sculpted ridges.
    const sx=(Math.max(0,ground(x+15,z))-Math.max(0,ground(x-15,z)))/30;
    const sz=(Math.max(0,ground(x,z+15))-Math.max(0,ground(x,z-15)))/30;
    const boundary=clamp(Math.log1p(h*2.7)/4.7,.22,1.13),lee=Math.exp(-h/170);
    const rough=.42+lee*Math.min(1.5,Math.hypot(sx,sz));
    wind.x=boundary*(1.7+1.8*Math.sin(u*.017+w*.009)+rough*Math.sin(w*.076+t*1.24));
    wind.z=boundary*(-2.2+1.28*Math.sin(u*.012-w*.014)+rough*Math.cos(u*.092-t*.89));
    wind.y=clamp((sx*wind.x+sz*wind.z)*lee,-5,5)+rough*boundary*
      (Math.sin(u*.031+w*.041-t*.39)+.41*Math.cos(w*.156-u*.07+t*.74));
    wind.multiplyScalar(this.windScale);
    const air=this.local.copy(b.velocity).sub(wind).applyQuaternion(b.inverse.copy(b.attitude).conjugate());
    const speed=air.length(),halfRho=.56*density(y);
    this.speed=speed;
    this.pressure=halfRho*speed;
    const forward=-air.z,axial=Math.hypot(forward,air.y);
    const alpha=this.alpha=Math.atan2(-air.y,Math.max(.01,forward));
    // The fairing acts as a short lifting body. At high incidence the flow
    // separates. Lift is normal to the relative flow, drag dissipates energy.
    const cl=1.35*Math.sin(2*alpha)/(1+3.8*alpha**4)*clamp(forward/13);
    const lift=this.lift=halfRho*axial*axial*.91*cl;
    const k=lift/Math.max(.01,axial);
    this.foil.set(0,k*forward,k*air.y);
    const induced=halfRho*axial*.91*.31*cl*cl;
    this.drag.set(-.96*air.x*this.pressure,-air.y*(1.27*this.pressure+induced),
      -air.z*(.64*this.pressure+induced));
    // Flow at the rear fairing includes the local velocity from yaw and roll.
    const slip=air.x+fin.z*b.omega.y-fin.y*b.omega.z;
    this.side.set(-.57*this.pressure*slip,0,0);
  }
  apply(body,core){
    body.apply(this.drag);
    body.apply(this.foil,cp);
    body.apply(this.side,fin);
    body.apply(this.ram.copy(this.local).multiplyScalar(-core/EXHAUST),intake);
  }
}
