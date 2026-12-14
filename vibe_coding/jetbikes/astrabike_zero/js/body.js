import {Vector3,Quaternion} from '../lib/three.module.min.js';

// SI units. Body coordinates are right, up and aft. The quaternion maps body to world.
// Integrate angular momentum in world space so that, even with unequal principal
// moments, a torque-free body keeps the same L while its body rates precess.
export class Body {
  constructor(mass, inertia){
    this.mass=mass;
    this.inertia=inertia.clone();
    this.position=new Vector3();
    this.velocity=new Vector3();
    this.acceleration=new Vector3();
    this.attitude=new Quaternion();
    this.angularMomentum=new Vector3(); // total, including the spinning turbine
    this.rotorZ=0;
    this.omega=new Vector3(); // body frame, radians per second
    this.force=new Vector3();
    this.torque=new Vector3();
    this.cross=new Vector3();
    this.midL=new Vector3();
    this.midQ=new Quaternion();
    this.spin=new Quaternion();
    this.inverse=new Quaternion();
  }
  reset(x,y,z,yaw){
    this.rotorZ=0;
    this.position.set(x,y,z);
    this.attitude.setFromAxisAngle(this.cross.set(0,1,0),-yaw);
    for(const v of [this.velocity,this.acceleration,this.angularMomentum,this.omega,this.force,this.torque])v.setScalar(0);
  }
  // Accumulate forces and their moments about the mass centre in body space.
  apply(force,arm){
    this.force.add(force);
    if(arm)this.torque.add(this.cross.crossVectors(arm,force));
  }
  rates(q,L,rotor=this.rotorZ){
    // Subtract shaft momentum in body coordinates. Accelerating the rotor
    // rolls the chassis in reaction. Turning its axis couples pitch and yaw.
    this.omega.copy(L).applyQuaternion(this.inverse.copy(q).conjugate());
    this.omega.z-=rotor;
    return this.omega.divide(this.inertia);
  }
  rotation(dt){
    const w=this.omega, mag=w.length(), half=dt*mag/2;
    const scale=mag>1e-10?Math.sin(half)/mag:dt/2;
    return this.spin.set(w.x*scale,w.y*scale,w.z*scale,Math.cos(half));
  }
  integrate(dt,gravity=9.81,rotor=this.rotorZ){
    const q=this.attitude,L=this.angularMomentum;
    this.acceleration.copy(this.force).applyQuaternion(q).multiplyScalar(1/this.mass);
    this.acceleration.y-=gravity;
    this.position.addScaledVector(this.velocity,dt).addScaledVector(this.acceleration,dt*dt*.5);
    this.velocity.addScaledVector(this.acceleration,dt);

    // Exponential midpoint step on the rotation group. No Euler angle integration.
    this.torque.applyQuaternion(q);
    this.midL.copy(L).addScaledVector(this.torque,dt*.5);
    this.rates(q,this.midL);
    this.midQ.multiplyQuaternions(q,this.rotation(dt*.5));
    this.rates(this.midQ,this.midL,(this.rotorZ+rotor)*.5);
    q.multiply(this.rotation(dt)).normalize();
    L.addScaledVector(this.torque,dt);
    this.rotorZ=rotor;
    this.rates(q,L);
    this.force.setScalar(0);this.torque.setScalar(0);
  }
}
