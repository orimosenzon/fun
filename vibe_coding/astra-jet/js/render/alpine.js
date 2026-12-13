// Mountain lift, track furniture and wind-swept meadow grass.
import * as THREE from '../../lib/three.module.min.js';
import { groundAt, normalAt, isWater, T } from '../sim/terrain.js';
import { startX, finishX, lips, lineZ, trackOffset } from '../sim/mx.js';
import { mulberry32 } from '../sim/noise.js';
import { U } from './env.js';

const V=THREE.Vector3;
const up=new V(0,1,0);
const red=0xed2921, ivory=0xfff6eb, black=0x162533, orange=0xff6422, steel=0x71818c;

// Batch all the painted parts of one structure into a single draw call.
function parts(scene, dynamic=false) {
  const boxes=[], dummy=new THREE.Object3D();
  function box(x,y,z,w,h,d,c,angle=0) {
    dummy.position.set(x,y,z);
    dummy.rotation.set(0,angle,0);
    dummy.scale.set(w,h,d); dummy.updateMatrix();
    boxes.push([dummy.matrix.clone(),new THREE.Color(c)]);
  }
  function rod(a,b,r,c) {
    const v=new V().subVectors(b,a);
    dummy.position.lerpVectors(a,b,.5);
    dummy.scale.set(r,v.length(),r);
    dummy.quaternion.setFromUnitVectors(up,v.normalize()); dummy.updateMatrix();
    boxes.push([dummy.matrix.clone(),new THREE.Color(c)]);
  }
  function bake() {
    const mesh=new THREE.InstancedMesh(new THREE.BoxGeometry(),new THREE.MeshStandardMaterial({roughness:.72}),boxes.length);
    boxes.forEach(([mat,color],i)=>{mesh.setMatrixAt(i,mat);mesh.setColorAt(i,color);});
    mesh.receiveShadow=mesh.castShadow=true;
    if(!dynamic) scene.add(mesh);
    return mesh;
  }
  return {box,rod,bake};
}

function lift(scene) {
  const {box,rod,bake}=parts(scene);
  const x=-792;
  const towers=[1730,1900,2080,2260,2430,2615,2780,2970,3190,3410,3610,3820,4050].map((z,i)=>{
    const y=groundAt(x,z), top=y+(i===0||i===12 ? 16 : 47);
    box(x,y+1,z,6,5,6,0x88877e);
    box(x,(y+top)/2,z,1.15,top-y,1.15,steel);
    box(x,top,z,13,.88,1.1,black);
    for(const s of [-1,1]) {
      rod(new V(x,top-7,z),new V(x+s*5,top,z),.42,steel);
      box(x+s*5,top,z,1,.9,5,steel);
    }
    if(i===0||i===12) {
      box(x,top-11,z,21,10,18,0x713b28);
      box(x,top-6,z,22,.6,18,red);
      box(x,top+1,z,23,2.1,19,black);
      box(x,top+2.3,z,23,.7,19,ivory);
    }
    return new V(x,top,z);
  });
  const path=[];
  for(let j=1;j<towers.length;j++){
    const a=towers[j-1],b=towers[j];
    for(let k=0;k<16;k++){
      const t=k/16,p=new V().lerpVectors(a,b,t);
      p.y-=t*(1-t)*17;
      path.push(p);
    }
  }
  path.push(towers.at(-1));
  const curve=new THREE.CatmullRomCurve3(path);
  const length=curve.getLength();
  for(const s of [-1,1]) {
    const cable=new THREE.Mesh(new THREE.TubeGeometry(curve,320,.084,4,false),new THREE.MeshStandardMaterial({color:black}));
    cable.position.x=s*5;scene.add(cable);
  }
  bake();
  const cabin=parts(scene,true), cb=cabin.box;
  cb(0,-1.5,0,.22,3,.22,steel);
  cb(0,-3,0,3.5,.46,3.8,red);
  cb(0,-4.1,0,3.28,2,3.53,0x203a4c);
  for(const s of [-1,1]) for(const u of [-1,1]) cb(s*1.62,-4,u*1.74,.12,2,.12,ivory);
  cb(0,-5.48,0,3.4,1.32,3.69,red);
  cb(0,-6.2,0,3.1,.19,3.41,black);
  for(const s of [-1,1]){
    cb(1.72*s,-5.48,0,.045,.83,.28,ivory);cb(1.72*s,-5.48,0,.045,.28,.83,ivory);
  }
  const template=cabin.bake();
  const cars=Array.from({length:24},()=>{const m=template.clone();scene.add(m);return m;});
  return t=>{
    cars.forEach((car,i)=>{
      const f=(i/cars.length+t*7/(2*length))%1;
      const p=curve.getPointAt(f<.5?2*f:2-2*f);
      car.position.copy(p); car.position.x+=f<.5?5:-5;
      car.rotation.z=.026*Math.sin(t*1.37+i);
      car.visible=f>.003&&f<.997&&Math.abs(f-.5)>.003;
    });
  };
}

function trail(scene) {
  const {box,rod,bake}=parts(scene);
  for(let x=startX;x<finishX;x+=18) {
    for(const s of [-1,1]){
      const z=lineZ(x)+13*s,y=groundAt(x,z);
      box(x,y+.55,z,.15,1.32,.15,black);
      box(x,y+1,z,.17,.49,.17,orange);
      box(x,y+1.18,z,.18,.12,.18,ivory);
    }
  }
  for(const x of [startX,...lips,finishX]) {
    const wide=x===finishX?28:12;
    for(const s of [-1,1]){
      const z=lineZ(x)+wide*s, y=groundAt(x,z);
      box(x,y+3,z,.15,6.6,.15,black);
      box(x,y+3.8,z+s*1.24,.12,5,2.45,red);
      box(x-.07,y+4.9,z+s*1.24,.06,1.62,.51,ivory);
      box(x-.07,y+4.9,z+s*1.24,.06,.51,1.62,ivory);
      for(let k=0;k<3;k++){
        const yy=y+1.7+k*.56;
        rod(new V(x-.12,yy,z+s*.38),new V(x-.12,yy+.36,z+s*1.24),.14,ivory);
        rod(new V(x-.12,yy+.36,z+s*1.24),new V(x-.12,yy,z+s*2.10),.14,ivory);
      }
      if(x===finishX) for(let j=0;j<5;j++)for(let k=0;k<9;k++)
        box(x-.09,y+1.6+k*.5,z+s*(.25+j*.5),.07,.5,.5,(k+j)%2?black:ivory);
    }
  }
  bake();
}

// Tiles stay in world space. Only a new 24 m strip is generated at a boundary.
// Four tapered blades per clump, with colour and direction fixed by tile seed.
function grass(scene) {
  const geo=new THREE.InstancedBufferGeometry(), vertices=[];
  for(let i=0;i<4;i++){
    const a=i*2.4, x=Math.cos(a),z=Math.sin(a);
    vertices.push(x*.04,0,z*.04,x*.16,0,z*.16,x*.29,.7+i*.09,z*.29);
  }
  geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
  const capacity=49*700, data=new THREE.InstancedBufferAttribute(new Float32Array(capacity*4),4);
  geo.setAttribute('clump',data);
  const mat=new THREE.ShaderMaterial({
    uniforms:{...U,rider:{value:new V()}},side:THREE.DoubleSide,
    vertexShader:`
      attribute vec4 clump;
      uniform float uTime; uniform vec3 rider,uSunCol,uAmbSky; uniform vec4 uWx,uWorld;
      uniform sampler2D uAux;
      varying vec3 colorOut;
      void main(){
        vec3 p=clump.xyz;
        float d=length(cameraPosition-p);
        float h=clump.w*(1.-smoothstep(44.,72.,d));
        vec2 delta=p.xz-rider.xz;
        float force=(1.-smoothstep(1.,6.,length(p-rider)));
        float wave=sin(p.x*.47+p.z*.23+uTime*2.6);
        vec3 v=position;
        v.xz+=v.y*(vec2(.08*wave,.025)+delta/max(1.,length(delta))*force*.55);
        v.y*=1.-.72*force;
        vec4 aux=texture2D(uAux,p.xz/(2.*uWorld.x)+.5);
        colorOut=mix(vec3(.038,.08,.012),vec3(.33,.43,.072),position.y) *
          (.54+clump.w*.72)*(uAmbSky*.76+uSunCol*aux.r*.35);
        colorOut=mix(colorOut,vec3(.63,.70,.79),uWx.z);
        gl_Position=projectionMatrix*viewMatrix*vec4(p+v*h,1.);
      }`,
    fragmentShader:'varying vec3 colorOut; void main(){gl_FragColor=vec4(colorOut,1.);}'
  });
  const mesh=new THREE.Mesh(geo,mat);mesh.frustumCulled=false;scene.add(mesh);
  let last='',tiles=new Map();
  function tile(i,j) {
    const r=mulberry32(Math.imul(i,234241)^Math.imul(j,35783)), points=[];
    for(let n=0;n<700;n++) {
      const x=24*(i+r()),z=24*(j+r()),y=groundAt(x,z);
      if(y>2120||trackOffset(x,z)<11.5||isWater(x,z)||normalAt(x,z)[1]<.9) continue;
      if(Object.values(T.meta.pads).some(p=>Math.hypot(p[0]-x,p[2]-z)<Math.min(p[3],36))) continue;
      const patch=Math.sin(x*.26+Math.sin(z*.33))+Math.cos(z*.51);
      points.push(x,y-.03,z,.18+.25*r()+.066*patch);
    }
    return points;
  }
  return (p,quality)=>{
    mesh.visible=p[1]-groundAt(p[0],p[2])<65 && quality>.65;
    if(!mesh.visible)return;
    mat.uniforms.rider.value.set(...p);
    const x=Math.floor(p[0]/24),z=Math.floor(p[2]/24),key=x+','+z;
    if(key===last)return;
    last=key;
    const next=new Map();let offset=0;
    for(let i=x-3;i<=x+3;i++)for(let j=z-3;j<=z+3;j++){
      const id=i+','+j, group=tiles.get(id)??tile(i,j);
      next.set(id,group);data.array.set(group,offset);offset+=group.length;
    }
    tiles=next;data.needsUpdate=true;geo.instanceCount=offset/4;
  };
}

export function buildAlpine(scene) {
  trail(scene);
  const cars=lift(scene), meadow=grass(scene);
  return (time,p,quality)=>{cars(time);meadow(p,quality);};
}
