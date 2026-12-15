import {contactLight} from './shadows.js';
import * as T from '../../lib/three.module.min.js';
import {random,haze,mix} from './land.js';

// Batch the architecture into a single draw. Local coordinates face out from the gable.
export function populate(scene,{u,ground,village}){
  const rand=random(31),pick=a=>a[Math.floor(rand()*a.length)];
  const pos=[],colors=[],idx=[],normals=[];
  const sun=new T.Vector3(-.81,.96,.39).normalize();
  let cx=0,cy=0,cz=0,s=0,c=1;
  function place(x,y,z,angle=0){cx=x;cy=y;cz=z;s=Math.sin(angle);c=Math.cos(angle)}
  function face(color,...points){
    const k=pos.length/3;
    let a=points.map(([x,y,z])=>new T.Vector3(cx+c*x+s*z,cy+y,cz+z*c-x*s));
    const n=a[1].clone().sub(a[0]).cross(a[2].clone().sub(a[0])).normalize(),sunlight=Math.max(0,n.dot(sun));
    const l=.53+.63*sunlight+.065*n.y;
    for(const v of a){
      pos.push(v.x,v.y,v.z);
      normals.push(...n.toArray());
      colors.push(((color>>16)&255)*l/255,((color>>8)&255)*(l+.02)/255,(color&255)*(l+.075)/255);
    }
    idx.push(k,k+1,k+2);if(a.length===4)idx.push(k,k+2,k+3);
  }
  function box(x,y,z,w,h,d,color){
    const l=x-w/2,r=x+w/2,b=y-h/2,t=y+h/2,f=z+d/2,a=z-d/2;
    face(color,[l,b,f],[r,b,f],[r,t,f],[l,t,f]);face(color,[r,b,a],[l,b,a],[l,t,a],[r,t,a]);
    face(color,[r,b,f],[r,b,a],[r,t,a],[r,t,f]);face(color,[l,b,a],[l,b,f],[l,t,f],[l,t,a]);
    face(color,[l,t,f],[r,t,f],[r,t,a],[l,t,a]);
  }
  const stone=0xeadaba,wood=0x673418,slate=0x444452;
  village.eaves=new Map();village.boats=[];
  for(const [x,z,r,style,angle,roof,kind] of village.plots) {
    place(x,ground(x,z)-.18,z,angle);
    const chapel=style!==0, W=r*.63,D=r*.73,H=chapel?10:kind==='cabin'?5.7:rand()<.6?6.3:8.8,rise=W*(chapel?1.1:.54);
    village.eaves.set(x+','+z,H);
    const wall=pick([0xf7e6ca,0xffedcc,0xf6ecdf,0xf0d498]), top=chapel?wall:pick([0x874524,0x6a351d,0xa5572a,0x633a24,wall]);
    const tile=[null,0xa53b29,0x384553,0x764121,0xf6f9ff][roof]??(chapel?slate:pick([0x994627,0xac5036,0x8d4129,0x703d2d,0x685149,0xad5331,0x5a4035]));
    box(0,-1.5,0,2*W,9,2*D,kind==='cabin'?wood:wall);
    box(0,(H+3)/2,0,2*W,H-3,2*D,kind==='cabin'?wood:top);
    box(0,H-.14,0,2*W+.36,.3,D*2+.3,wood);
    for(const i of [-1,1]){
      face(top,[-W*i,H,D*i],[W*i,H,D*i],[0,H+rise,D*i]);
      const d=(D+1.1)*i,w=(W+1.1)*i,t=H+rise;
      face(tile,[0,t,d],[w,H-.36,d],[w,H-.36,-d],[0,t,-d]);
      for(let j of [-1,1])face(wood,[0,t,d*j],[w,H-.36,d*j],[w,H-.7,d*j],[0,t-.35,d*j]);
      face(wood,[w,H-.7,d],[w,H-.7,-d],[w,H-.36,-d],[w,H-.36,d]);
      for(const y of H>8?[1.85,4.65,7.35]:[1.85,4.65]){
        for(let k=-1;k<=1;k++){
          const a=k*W*.62;
          box(a,y,(D+.035)*i,1.34,1.7,.095,0x36251e);
          box(a,y,(D+.12)*i,1.1,1.44,.09,rand()<.12?0xffcb75:0x203544);
          box(W*i,y,k*D*.65,.17,1.57,1.2,0x292632);
          if(!chapel&&y>3&&i===1){
            box(a-.873,y,D+.13,.35,1.65,.12,0x304234);
            box(a+.873,y,D+.13,.35,1.65,.12,0x304234);
            box(a,y,D+.19,.085,1.55,.07,stone);
            box(a,y,D+.19,1.12,.08,.07,stone);
          }
        }
      }
      if(!chapel){
        box(0,3.42,(D+.7)*i,W*2,.28,1.54,wood);
        box(0,4.26,(D+1.4)*i,W*2,.16,.16,wood);
        for(let k=-7;k<=7;k++)box(W*k/7,3.85,(D+1.34)*i,.32,.84,.11,wood);
        if(rand()<.76)for(let k=-1;k<2;k++)box(k*W*.6,4.24,(D+1.53)*i,1.78,.31,.34,0xc11a1e);
      }
    }
    box(0,1.3,D+.11,1.58,2.6,.24,wood);
    if(!chapel){
      box(0,.21,D+.53,2.08,.42,1.03,0x927967);
      box(0,-.08,D+1.29,2.36,.51,.58,0x927967);
      box(0,H+rise*.35,D+.08,1.38,1.21,.13,0x242f35);
      box(0,H+rise*.35,D+.16,.085,1.28,.12,wood);
    }
    if(!chapel)box(-.54*W,H+rise*.56,-1,.86,3.4,.94,stone);
    if(chapel){
      place(x+s*D,ground(x,z),z+c*D,angle);
      box(0,10,0,5.6,23,5.6,wall);
      box(0,20.9,0,6.25,.52,6.25,slate);
      for(let k=0;k<4;k++){
        const a=angle+k*Math.PI/2;
        place(x+Math.sin(angle)*D,ground(x,z),z+Math.cos(angle)*D,a);
        face(0x334251,[-3.42,21,3.42],[3.42,21,3.42],[0,38,0]);
        box(0,18.5,2.78,1.75,2.94,.13,0x392823);
        for(let j=0;j<20;j++){
          const p=j*Math.PI/10,q=p+Math.PI/10;
          face(0x252d32,[0,14,2.84],[1.65*Math.cos(p),14+1.65*Math.sin(p),2.84],[1.65*Math.cos(q),14+1.65*Math.sin(q),2.84]);
        }
        box(0,14.5,2.92,.17,1.1,.05,0xf8d88a);box(.54,14,2.93,1.2,.18,.05,0xf8d88a);
      }
      box(0,38,0,.2,3,.2,0xe0af54);box(0,38.84,0,1.5,.2,.2,0xe0af54);
    }
  }
  place(0,0,0);
  for(const path of village.roads){
    for(let i=1;i<path.length;i++){
      const [x0,z0]=path[i-1],[x1,z1]=path[i],d=Math.hypot(x0-x1,z0-z1);
      const a=(z1-z0)*2.15/d,b=(x0-x1)*2.15/d;
      let last;
      for(let j=0;j<=Math.ceil(d/2);j++){
        const t=j/Math.ceil(d/2),x=mix(x0,x1,t),z=mix(z0,z1,t);
        const ends=[-1,1].map(m=>[x+a*m,ground(x+a*m,z+b*m)+.19,z+b*m]);
        if(last&&last[0][1]>.6)face(0xab967a,last[0],ends[0],ends[1],last[1]);
        last=ends;
        if(j%3===0 && (i%3===1)){
          const [xx,yy,zz]=ends[0];
          box(xx,yy+.48,zz,.2,1.65,.2,wood);
        }
      }
    }
  }
  if(!village.custom){
  // Six sandstone arches over the gorge
  const level=46,bridge=662;
  place(-120,level,bridge);
  box(68,0,0,152,2.35,7.8,0x74675b);
  for(const k of [-1,1]){
    box(68,1.5,k*3.85,152,1.43,.52,0xa0917e);
    box(68,2.23,k*3.85,152,.24,.71,0xd3bea1);
  }
  for(let i=0;i<6;i++){
    const mid=i*23+11.5;
    box(i*23,-31,0,3.6,62,7.1,0x978976);
    for(let j=0;j<16;j++){
      const a=j*Math.PI/16,b=(j+1)*Math.PI/16;
      const x=mid+9.8*Math.cos(a),y=-13+9.8*Math.sin(a),xx=mid+9.8*Math.cos(b),yy=-13+9.8*Math.sin(b);
      for(const k of [-3.5,3.5])face(0xb5a996,[xx,yy,k],[x,y,k],[x,-1,k],[xx,-1,k]);
      face(0x63574a,[x,y,-3.5],[xx,yy,-3.5],[xx,yy,3.5],[x,y,3.5]);
    }
  }
  box(138,-29,0,3.7,58,7.1,0x978976);
  box(148,-5,0,19,10,7.2,0xa99f8b);
  for(let k of [-1,1]){
    for(let j=0;j<52;j++)box(-8+3*j,1.88,k*3.77,.24,1.16,.34,0xe0d9c4);
  }
  // Small sailing boats on both lakes
  for(const [x,z] of [[-114,-370],[246,-692],[42,-1074],[-86,-779],[-210,-232],[141,1742],[-36,1593],[51,148],[155,-380]]){
    const a=rand()*1.6;if(ground(x,z)>0)continue;place(x,.58,z,a);village.boats.push([x,z,a]);
    box(0,0,0,2.64,1.29,8,0xfff6e6);box(0,1.2,0,2.1,1.17,3.2,wood);
    box(0,7,0,.15,14,.15,slate);
    face(0xffffff,[0,2,4.6],[0,2,0],[0,14,0]);face(0xece8d0,[0,2,-.34],[0,2,-4.2],[0,12,-.34]);
  }
  }
  if(!pos.length)return;
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.Float32BufferAttribute(pos,3));
  g.setAttribute('shade',new T.Float32BufferAttribute(colors,3));
  g.setAttribute('normal',new T.Float32BufferAttribute(normals,3));g.setIndex(idx);
  const mat=new T.ShaderMaterial({side:T.DoubleSide,uniforms:u,vertexShader:`
    attribute vec3 shade;varying vec3 col,wp,normalW;
    void main(){wp=position;col=shade;normalW=normal;gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.);}
  `,fragmentShader:haze+contactLight+`
    uniform sampler2D gravel; varying vec3 col,normalW;
    void main(){
      if(wp.y<0.)discard;
      vec2 q=vec2(wp.x+.71*wp.z,wp.y+.39*wp.z);
      float lines=fract(q.y*3.1);
      float l=.68+.57*texture2D(gravel,q*.19).r;
      l*=.78+.4*texture2D(gravel,q*.039).r;
      if(abs(wp.z-662.)<4.4&&wp.x<30.&&wp.x>-130.){
        vec2 brick=vec2(wp.x+wp.z,wp.y)*vec2(1.22,2.6);
        brick.x+=.5*floor(brick.y);
        l*=.72+.28*smoothstep(.03,.13,min(fract(brick.x),fract(brick.y)));
      }
      if(distance(wp,cameraPosition)<100.&&col.r<.62)l*=.89+.11*smoothstep(.0,.18,lines);
      vec3 walls=mix(col,vec3(.84,.92,.98),climate.w*smoothstep(.47,.78,normalW.y));
      gl_FragColor=vec4(air(walls*l*(1.-.31*shade(wp,.00042))),1.);
    }`});
  const houses=new T.Mesh(g,mat);houses.layers.enable(1);scene.add(houses);
}

export const waterfalls=[[-334,208,194,1,20],[326,1660,147,-1,17],[-497,-845,254,1,15]];
export function falls(scene,{u}){
  const rng=random(537);
  const vs=`varying vec3 wp;varying vec2 st;
    void main(){wp=position;st=uv;gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.);}`;
  const waterfall=new T.ShaderMaterial({side:T.DoubleSide,uniforms:u,transparent:true,depthWrite:false,vertexShader:vs,
    fragmentShader:haze+`uniform sampler2D grass;varying vec2 st;
    void main(){
      float t=time*1.48;
      float y=st.y*8.+t;
      float a=texture2D(grass,vec2(st.x*.21,y*.019)).g;
      float b=texture2D(grass,vec2(st.x*.045,y*.011)).r;
      float x=st.x-.5+(b-.37)*.29+sin(st.y*66.+time*7.)*.009;
      float streak=sin(x*45.+a*2.)*.5+.5;
      float v=abs(x)+a*.12;
      float dens=(1.-smoothstep(.10,.53,v))*(.16+.24*streak+.64*a);
      gl_FragColor=vec4(air(mix(vec3(.48,.71,.79),vec3(1.),a*.68+b*.49)),dens);
    }`});
  const mist=new T.ShaderMaterial({uniforms:u,transparent:true,depthWrite:false,side:T.DoubleSide,vertexShader:vs,
    fragmentShader:haze+`uniform sampler2D grass;varying vec2 st;
      void main(){
        float r=length((st-.5)*2.);
        float alpha=(1.-smoothstep(.06,1.,r))*(.32+.45*texture2D(grass,st*.23+time*.017).r);
        gl_FragColor=vec4(air(vec3(.85,.96,1.)),alpha);
      }`});
  for(const [x,z,h,sign,w] of waterfalls){
    for(let k=-6;k<=6;k++){
      let g=new T.PlaneGeometry(1,1,6,24),att=g.attributes.position;
      const speed=(sign===1?47:35)+rng()*12, offset=rng()*1.7, width=.41+rng()*.26;
      for(let i=0;i<att.count;i++){
        const a=att.getX(i),b=.5-att.getY(i);
        att.setXYZ(i,x+sign*(speed*b+b*a*6+Math.sin(a*8)*1.28-4+offset+2*b*rng()),h*(1-b*b)+rng()*.74,z+k*w*.096+a*w*(width+b*.71)+b*k*.69+(rng()-.5)*(b*3.7+.7));
      }
      scene.add(new T.Mesh(g,waterfall));
    }
    for(let k=0;k<6;k++){
      const g=new T.PlaneGeometry(1,1);
      g.scale(w*3.7,w*2.6,1);
      if(k<3)g.rotateX(-Math.PI/2);
      else g.rotateY(k*.86);
      g.translate(x+sign*((sign===1?52:36)+k*3),k<3?.23+k*.1:7,z+rng()*12-6);
      const cloud=new T.Mesh(g,mist);cloud.renderOrder=2;scene.add(cloud);
    }
  }
}
