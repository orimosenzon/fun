import * as T from '../../lib/three.module.min.js';

// A small patch of world-space water around the bike. Advance a damped
// wave equation at a fixed rate, including when a nozzle has shut down.
const N=192, CELL=.34, STEP=1/48, C2=(2.35*STEP/CELL)**2;
const point=new T.Vector3(),force=new T.Vector3();
const saturate=x=>Math.min(1,Math.max(0,x));

export class JetWake{
  constructor(u){
    this.h=new Float32Array(N*N);
    this.prev=new Float32Array(N*N);
    this.foam=new Float32Array(N*N);
    this.pixels=new Uint8ClampedArray(N*N*4);
    this.tex=new T.DataTexture(new Uint8Array(this.pixels.buffer),N,N);
    this.tex.minFilter=this.tex.magFilter=T.LinearFilter;
    this.tex.needsUpdate=true;
    this.rect=new T.Vector3();
    u.wakeMap={value:this.tex};u.wakeRect={value:this.rect};
    this.reset();
  }
  reset(){
    this.h.fill(0);this.prev.fill(0);this.foam.fill(0);
    this.time=this.life=this.strength=this.rect.z=0;
  }
  centre(x,z){
    const i=Math.round(x/CELL),j=Math.round(z/CELL);
    if(this.rect.z){
      const dx=i-this.i,dz=j-this.j;
      if(Math.max(Math.abs(dx),Math.abs(dz))<14)return;
      // Shift by whole cells, leaving both the water and its velocity
      // fixed in the world. Fill only the strips newly entering the patch.
      for(const a of [this.h,this.prev,this.foam]){
        if(Math.max(Math.abs(dx),Math.abs(dz))>=N){a.fill(0);continue}
        if(dz>0){a.copyWithin(0,dz*N);a.fill(0,(N-dz)*N)}
        if(dz<0){a.copyWithin(-dz*N,0);a.fill(0,0,-dz*N)}
        for(let row=0;row<N*N;row+=N){
          if(dx>0){a.copyWithin(row,row+dx,row+N);a.fill(0,row+N-dx,row+N)}
          if(dx<0){a.copyWithin(row-dx,row,row+N+dx);a.fill(0,row,row-dx)}
        }
      }
    }
    this.i=i;this.j=j;this.rect.set(i*CELL,j*CELL,1/(N*CELL));
  }
  press(x,z,radius,load,duration){
    const cx=x/CELL-this.i+(N-1)/2,cz=z/CELL-this.j+(N-1)/2;
    const size=radius/CELL,inv=1/(size*size);
    const energy=load*duration;
    const impulse=1.25*size*size*STEP;
    // A depressed centre and raised rim displace water without adding it.
    for(let j=Math.max(1,Math.ceil(cz-2.6*size));j<Math.min(N-1,cz+2.6*size);j++){
      for(let i=Math.max(1,Math.ceil(cx-2.6*size));i<Math.min(N-1,cx+2.6*size);i++){
        const q=((i-cx)**2+(j-cz)**2)*inv;
        const k=i+j*N,w=energy*Math.exp(-q);
        // Discrete Laplacian of the pressure profile. Every contribution
        // sums to zero even when a jet is centred between grid samples.
        const u=impulse*w;
        this.prev[k]+=4*u;
        this.prev[k-1]-=u;this.prev[k+1]-=u;
        this.prev[k-N]-=u;this.prev[k+N]-=u;
        this.foam[k]=Math.min(1,this.foam[k]+w*11);
      }
    }
  }
  step(){
    const {h,prev,foam}=this;
    for(let j=1;j<N-1;j++){
      for(let i=1,k=j*N+1;i<N-1;i++,k++){
        const lap=h[k-1]+h[k+1]+h[k-N]+h[k+N]-4*h[k];
        const edge=Math.max(0,10-Math.min(i,j,N-1-i,N-1-j));
        prev[k]=h[k]+(h[k]-prev[k])*(.973-.003*edge*edge)+C2*lap;
        foam[k]=.967*(foam[k]*.84+.04*(foam[k-1]+foam[k+1]+foam[k-N]+foam[k+N]));
      }
    }
    this.prev=h;this.h=prev;
  }
  upload(){
    const {h,pixels,foam}=this;
    for(let j=1;j<N-1;j++){
      for(let i=1,k=j*N+1;i<N-1;i++,k++){
        pixels[k*4]=128+255*(h[k+1]-h[k-1])/(2*CELL);
        pixels[k*4+1]=128+255*(h[k+N]-h[k-N])/(2*CELL);
        pixels[k*4+2]=255*foam[k];
        pixels[k*4+3]=128+255*h[k];
      }
    }
    this.tex.needsUpdate=true;
  }
  update(dt,f){
    const active=!f.cut&&!f.crash&&f.y<11;
    if(!active&&!this.life)return;
    if(!this.rect.z||Math.hypot(f.x-this.x,f.z-this.z)>N*CELL){this.x=f.x;this.z=f.z}
    this.time+=dt;
    const steps=Math.floor((this.time+1e-10)/STEP);
    if(!steps)return;
    this.centre(f.x,f.z);
    this.time-=steps*STEP;
    const dx=f.x-this.x,dz=f.z-this.z;
    const samples=Math.max(1,Math.ceil(Math.hypot(dx,dz)/(steps*.55)));
    for(let k=0;k<steps;k++){
      let power=0;
      if(active)for(const jet of f.jets){
        point.copy(jet.arm).applyQuaternion(f.body.attitude);
        force.copy(jet.force).applyQuaternion(f.body.attitude);
        if(force.y<=1)continue;
        const gap=Math.max(.2,f.y+point.y);
        const x=point.x-gap*force.x/force.y,z=point.z-gap*force.z/force.y;
        const load=force.y/(f.body.mass*9.81*.25)*saturate((11-gap)/8)**2;
        if(load<.001||Math.hypot(x,z)>14)continue;
        for(let s=0;s<samples;s++){
          const t=(k+(s+.5)/samples)/steps;
          const px=this.x+dx*t+x,pz=this.z+dz*t+z;
          if(f.ground(px,pz)>=0)continue;
          power+=load*.25/samples;
          this.press(px,pz,.5+.135*gap,load,STEP/samples);
        }
      }
      this.strength=Math.min(1.8,power);
      this.life=power>.001?4:Math.max(0,this.life-STEP);
      this.step();
    }
    this.x=f.x;this.z=f.z;
    if(this.life)this.upload();else this.reset();
  }
}
