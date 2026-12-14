import * as T from '../lib/three.module.min.js';
import {random,clamp} from './land.js';

export function airborne(scene,land) {
  const rng=random(24);
  const ballMat=new T.ShaderMaterial({
    side:T.DoubleSide,
    vertexShader:`varying vec3 wp,n; varying vec2 st;
    void main(){
      st=uv;wp=(modelMatrix*vec4(position,1.)).xyz;n=mat3(modelMatrix)*normal;
      gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.);
    }`,fragmentShader:`varying vec3 wp,n;varying vec2 st;
    void main(){
      float rib=fract(st.x*24.);
      float band=abs(st.y-.58);
      vec3 c=vec3(.96,.075,.078);
      if(band>.26&&band<.315)c=vec3(1.,.97,.85);
      vec2 f=abs(vec2((fract(st.x*4.)-.5)*1.2,(st.y-.575)*2.8));
      if(max(f.x,f.y)<.22&&min(f.x,f.y)<.066)c=vec3(1.);
      vec3 normal=normalize(n);
      float light=max(0.,dot(normal,normalize(vec3(-.81,.96,.39))));
      c*=(.55+light*.54)*(.79+.21*pow(sin(rib*3.14159),.28));
      c+=vec3(.12,.078,.027)*max(normal.y,0.);
      gl_FragColor=vec4(mix(c,vec3(.68,.79,.94),smoothstep(120.,4800.,distance(cameraPosition,wp))*.86),1.);
    }`
  });
  const balloons=[];
  for(let [x,y,z,r] of [[-465,402,-402,19],[352,273,-1323,12],[-123,231,1855,14]]){
    const g=new T.Group();
    const pts=[[.13,-1.34],[.48,-.99],[.73,-.70],[.92,-.39],[1,-.06],[.97,.27],[.84,.56],[.65,.74],[.43,.88],[.19,.93],[.0,.94]].map(([w,h])=>new T.Vector2(w*r,h*r));
    const balloon=new T.Mesh(new T.LatheGeometry(pts,96),ballMat);
    g.add(balloon);
    const basket=new T.Mesh(new T.BoxGeometry(3,2.8,3),new T.MeshBasicMaterial({color:0x633627}));
    basket.position.y=-1.53*r;g.add(basket);
    for(let i of [-1,1]){
      const line=new T.Mesh(new T.CylinderGeometry(.06,.06,r*.22),new T.MeshBasicMaterial({color:0x2f2723}));
      line.position.set(i*1.14,-1.41*r,0);g.add(line);
    }
    g.position.set(x,y,z);g.rotation.y=-.39;scene.add(g);balloons.push({g,x,y,z});
  }
  const birds=[];
  const mat=new T.MeshBasicMaterial({color:0x282526,side:T.DoubleSide});
  const wingGeo=new T.BufferGeometry();
  wingGeo.setAttribute('position',new T.Float32BufferAttribute([0,0,-.22,.61,.13,.04,0,0,.18, .61,.13,.04,1.07,0,.22,0,0,.18],3));
  for(let i=0;i<14;i++){
    const group=new T.Group(),l=new T.Mesh(wingGeo,mat),r=l.clone();
    l.scale.x=-1;group.add(l,r);scene.add(group);
    birds.push({group,l,r,phase:rng()*6.28,radius:46+rng()*75,h:39+rng()*62});
  }
  const rocks=new T.IcosahedronGeometry(1,0);
  const stone=new T.ShaderMaterial({vertexShader:`varying float v;varying vec3 wp;
    void main(){
      wp=(instanceMatrix*vec4(position,1.)).xyz;
      v=.32+.36*max(0.,dot(normal,normalize(vec3(-.81,.96,.39))));
      gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.);
    }`,fragmentShader:`varying float v;varying vec3 wp;
    void main(){
      if(wp.y<0.)discard;
      gl_FragColor=vec4(mix(vec3(v,v*.98,v*.91),vec3(.47,.62,.69),smoothstep(160.,2200.,distance(wp,cameraPosition))),1.);
    }`});
  const stones=new T.InstancedMesh(rocks,stone,6000),p=new T.Object3D();
  let count=0;
  for(let i=0;i<95000&&count<6000;i++){
    const x=rng()*1870-935,z=rng()*4330-2080,y=land.ground(x,z);
    if(y<-.9||y>2.7)continue;
    const steep=Math.abs(land.ground(x+3,z)-y)>4;
    if(steep)continue;
    const size=rng()**2*1.8+.25;
    p.position.set(x,y-size*.17,z);
    p.rotation.set(rng(),rng()*6,rng()*.4);
    p.scale.set(size,size*.67,size*.92);
    p.updateMatrix();stones.setMatrixAt(count++,p.matrix);
  }
  stones.count=count;scene.add(stones);
  return time=>{
    balloons.forEach(({g,x,y,z},i)=>{
      g.position.set(x+Math.sin(.032*time+i)*42,y+8*Math.sin(time*.093+i),z+Math.sin(.052*time+i)*24);
      g.rotation.y=-.39+.14*Math.sin(time*.062);
    });
    for(const {group,l,r,phase,radius,h} of birds){
      let a=phase+time*(12/radius);
      group.position.set(-144+Math.cos(a)*radius,h+9*Math.sin(a*2),163+Math.sin(a)*radius);
      group.rotation.set(.05,-Math.PI+a,.19);
      r.rotation.z=.11+.33*Math.sin(time*5+phase)*Math.max(0,Math.cos(a*5));
      l.rotation.z=-r.rotation.z;
    }
  };
}

// Condensed spray forms under the lift jets and dissipates behind the rider.
export function spray(scene) {
  const g=new T.BufferGeometry();
  const max=420,positions=new Float32Array(max*3),alpha=new Float32Array(max);
  const particles=[];
  g.setAttribute('position',new T.BufferAttribute(positions,3));
  g.setAttribute('strength',new T.BufferAttribute(alpha,1));
  const mat=new T.ShaderMaterial({transparent:true,depthWrite:false,
    vertexShader:`attribute float strength;varying float a;
      void main(){
        vec4 v=modelViewMatrix*vec4(position,1.);
        gl_Position=projectionMatrix*v;
        gl_PointSize=clamp(185./max(1.,-v.z),1.,46.);a=strength;
      }`,
    fragmentShader:`varying float a;
      void main(){gl_FragColor=vec4(.84,.97,1.,a*(1.-smoothstep(.0,.5,length(gl_PointCoord-.5))));}`});
  const mist=new T.Points(g,mat);mist.frustumCulled=false;mist.renderOrder=3;scene.add(mist);
  let prev=0,spawn=0;
  return (time,f,thrust)=>{
    const dt=Math.min(.15,time-prev);prev=time;
    if(!f||f.age===0){particles.length=spawn=0;g.setDrawRange(0,0)}
    if(!f)return;
    const density=f.crash||f.cut?0:clamp(1-(f.y-1.75)/5);
    spawn=Math.min(max,spawn+dt*density*Math.sqrt(thrust)*515);
    while(spawn>=1&&particles.length<max){
      const side=Math.random()>.5?1:-1,x=Math.cos(f.yaw)*side,z=Math.sin(f.yaw)*side,s=1+Math.random()*5;
      particles.push({x:f.x+x*.57,z:f.z+z*.57,y:.05,vx:x*s+f.vx*.18,vz:z*s+f.vz*.18,vy:Math.random()*4+.73,t:0});
      spawn--;
    }
    for(let i=particles.length-1;i>=0;i--){
      const p=particles[i];p.t+=dt;p.x+=p.vx*dt;p.y+=p.vy*dt;p.z+=p.vz*dt;p.vy-=9.81*dt;
      if(p.t>.78||p.y<0)particles.splice(i,1);
    }
    particles.forEach((p,i)=>{positions[3*i]=p.x;positions[3*i+1]=p.y;positions[3*i+2]=p.z;alpha[i]=.54*(1.-p.t/.78)});
    g.attributes.position.needsUpdate=g.attributes.strength.needsUpdate=true;
    g.setDrawRange(0,particles.length);
  };
}
