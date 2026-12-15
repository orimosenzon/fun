import * as T from '../../lib/three.module.min.js';
import {clamp,random} from './land.js';

const v=(x,y,z)=>new T.Vector3(x,y,z);
const rand=Math.random,tau=Math.PI*2;
const CLOUD=0,FOAM=1,VAPOUR=2,FLARE=3,TRACER=4,SHOCK=5;

// Two instanced draws for the translucent and luminous parts of all bursts.
// A small repeating noise field gives each rolling billow a different edge.
function sheet(scene,additive,noise){
  const count=2500,g=new T.InstancedBufferGeometry().copy(new T.PlaneGeometry(2,2));
  const attr=name=>{
    const a=new T.InstancedBufferAttribute(new Float32Array(count*4),4).setUsage(T.DynamicDrawUsage);
    g.setAttribute(name,a);return a;
  };
  const origins=attr('origin'),colors=attr('tint'),params=attr('params'),tails=attr('tail');
  const mat=new T.ShaderMaterial({transparent:true,depthWrite:false,
    blending:additive?T.AdditiveBlending:T.NormalBlending,
    uniforms:{noise:{value:noise}},
    vertexShader:`
      attribute vec4 origin,tint,params,tail;
      varying vec2 st;
      varying vec4 data,col;
      void main(){
        st=position.xy;data=params;col=tint;
        vec4 p=viewMatrix*vec4(origin.xyz,1.);
        vec2 offset=st*origin.w;
        if(params.x==4.){
          vec3 trail=mat3(viewMatrix)*tail.xyz;
          vec2 tangent=trail.xy-trail.z*p.xy/min(-.1,p.z);
          vec2 along=normalize(tangent+vec2(.00001,0.));
          float w=min(max(origin.w,-p.z*.0012),abs(p.z)*.012);
          col.a*=smoothstep(.0,origin.w*26.,-p.z);
          offset=along*st.y*(w+min(length(tangent)*.5,abs(p.z)*.18))+vec2(along.y,-along.x)*st.x*w;
        }else if(params.x==3.)offset*=vec2(tail.w,1.);
        p.xy+=offset;
        gl_Position=projectionMatrix*p;
      }`,
    fragmentShader:`
      uniform sampler2D noise;
      varying vec2 st;
      varying vec4 data,col;
      float n(vec2 p){return texture2D(noise,p).r;}
      void main(){
        float r=length(st);
        if(r>=1.)discard;
        float type=data.x,t=data.y,seed=data.z,heat=data.w;
        if(type<2.5){
          vec2 p=st*.018+vec2(seed,.43*seed-t*.015);
          float a=n(p)*.45+n(p*2.31)*.28+n(p*5.38)*.16+n(p*11.8)*.11;
          float edge=r+(a-.5)*.97;
          float density=1.-smoothstep(.28,.96,edge);
          float shade=.55+.28*st.y+.63*(a-.28)-.18*st.x;
          vec3 c=col.rgb*shade;
          if(type==0.){
            float hot=heat+.75*(a-.54)-.25*r;
            vec3 flame=mix(vec3(.71,.095,.012),vec3(1.16,.43,.028),smoothstep(.01,.53,hot));
            flame=mix(flame,vec3(1.35,1.05,.56),smoothstep(.49,.92,hot));
            c=mix(c,flame,smoothstep(.0,.24,hot));
          }else if(type<1.5)c+=vec3(.18,.27,.32);
          gl_FragColor=vec4(c,col.a*density);
        }else if(type<3.5){
          gl_FragColor=vec4(col.rgb,col.a*(pow(1.-r,3.)+.52*exp(-r*r*96.)));
        }else if(type<4.5){
          gl_FragColor=vec4(col.rgb,col.a*(1.-smoothstep(.01,1.,abs(st.x)))*(1.-st.y*st.y));
        }else{
          gl_FragColor=vec4(col.rgb,col.a*exp(-abs(r-.85)*67.));
        }
      }`});
  const mesh=new T.Mesh(g,mat);mesh.frustumCulled=false;mesh.renderOrder=additive?8:6;
  g.instanceCount=0;scene.add(mesh);
  return {
    clear(){g.instanceCount=0},
    put(p,r,type,color,alpha,age=0,seed=0,heat=0,tail=null,stretch=1){
      if(g.instanceCount>=count||alpha<=0)return;
      const i=g.instanceCount++;
      origins.setXYZW(i,p.x,p.y,p.z,r);
      colors.setXYZW(i,...color,alpha);
      params.setXYZW(i,type,age,seed,heat);
      tails.setXYZW(i,tail?.x||0,tail?.y||0,tail?.z||0,stretch);
    },
    finish(){
      for(const a of [origins,colors,params,tails]){
        a.clearUpdateRanges();a.addUpdateRange(0,g.instanceCount*4);a.needsUpdate=true;
      }
      mesh.visible=g.instanceCount>0;
    }
  };
}

export function effects(scene,land,f,sound){
  const rng=random(619);
  const noise=new T.DataTexture(Uint8Array.from({length:256*256},()=>rng()*256),256,256,T.RedFormat);
  noise.wrapS=noise.wrapT=T.RepeatWrapping;noise.magFilter=noise.minFilter=T.LinearFilter;noise.needsUpdate=true;
  const fog=sheet(scene,false,noise),light=sheet(scene,true,noise);
  const pieces=new T.InstancedMesh(new T.DodecahedronGeometry(1),new T.MeshMatcapMaterial(),80);
  pieces.frustumCulled=false;pieces.count=0;scene.add(pieces);
  // A faceted luminous dart in the same red and white livery as the bike.
  const darts=new T.InstancedMesh(new T.OctahedronGeometry(1,1),new T.ShaderMaterial({
    vertexShader:`
      varying vec3 local,normalW;
      void main(){
        local=position;normalW=mat3(instanceMatrix)*vec3(normal.xy,normal.z*.0225);
        gl_Position=projectionMatrix*viewMatrix*instanceMatrix*vec4(position,1.);
      }`,
    fragmentShader:`
      varying vec3 local,normalW;
      void main(){
        float u=local.z;
        float l=dot(normalize(normalW),normalize(vec3(-.81,.96,.39)));
        vec3 c=vec3(.88,.95,1.)*(.73+.44*l);
        if(u<-.64||abs(u-.14)<.16)c=vec3(.96,.055,.15)*(.86+.37*l);
        if(u>.47||abs(u+.11)<.045)c=vec3(.08,.13,.21)*(.94+.6*l);
        if(u>.74||abs(local.x)<.09)c=vec3(.27,.9,1.);
        gl_FragColor=vec4(c,1.);
      }`}),16);
  darts.frustumCulled=false;darts.count=0;scene.add(darts);
  const forward=v(0,0,-1);
  const tmp=new T.Object3D(),tail=v(),aim=v();
  const clouds=[],sparks=[],scrap=[],bursts=[],shots=[];
  const flash=land.u.flash.value,rings=land.u.rings.value;
  const ember=[1,.39,.039],white=[1,.91,.65],blue=[.21,.75,1],mist=[.76,.87,.96];
  let cooldown=0,side=1,shake=0,ringIndex=0,lastHit=null,tracked=null;
  function clear(){
    for(const a of [clouds,sparks,scrap,bursts,shots])a.length=0;
    for(const r of rings)r.w=0;
    cooldown=shake=pieces.count=darts.count=flash.w=0;lastHit=tracked=null;
    fog.clear();light.clear();
  }
  function cloud(p,vel,r,type,life,color,alpha,heat=0,delay=0){
    clouds.push({p:p.clone(),vel,r,type,life,color,alpha,heat,t:-delay,seed:rand()});
  }
  function burst(p,water,crash=false){
    const dist=p.distanceTo(f.body.position);
    const size=crash?1.05+clamp(f.crash.speed/90)*.64:2.4+Math.min(dist*.0049,11);
    // Start the expanding volume just outside the hillside, even on
    // near-vertical cliffs. The contact and the ripple stay at the hit.
    const o=p.clone();o.y+=size*(water?.68:.43);
    const h=land.ground;
    if(!water&&p.y<=h(p.x,p.z)+1.8){
      const normal=v(h(p.x-2,p.z)-h(p.x+2,p.z),4,h(p.x,p.z-2)-h(p.x,p.z+2)).normalize();
      o.addScaledVector(normal,size*(crash?.42:1.42));
    }
    const close=tracked?.p===p;
    const strength=crash?1:close?.56:1/(1+dist/360);
    lastHit={position:p.clone(),water,crash,distance:dist};
    shake=Math.max(shake,strength);
    bursts.push({p:o,t:0,size,water});
    if(water)rings[ringIndex++%rings.length].set(p.x,p.z,0,crash?.44:1);
    sound.impact(f,p,water,crash,close);
    for(let i=0;i<34;i++){
      const a=rand()*tau,spread=(.4+rand())*size;
      const dir=v(Math.cos(a)*spread,rand()*size,Math.sin(a)*spread);
      const plume=water&&i>=6;
      const pos=o.clone().addScaledVector(dir,rand()*.72);
      const vel=dir.multiplyScalar(1.8+rand()*4);
      if(plume)vel.multiplyScalar(.73);
      vel.y+=size*(plume?9+rand()*12:1);
      const grey=.16+rand()*.24;
      cloud(pos,vel,size*(plume?.68+rand()*1.4:1+rand()*2.3),plume?FOAM:CLOUD,
        plume?1.4+rand()*1.4:2.4+rand()*2.4,plume?mist:[grey,grey*.94,grey*.93],.96,
        plume?0:(.95+rand()*.72)*(water?.82:1),rand()*.14);
    }
    for(let i=0;i<168;i++){
      const a=rand()*tau,s=(.4+rand()**2)*size*19;
      const vel=v(Math.cos(a)*s,size*(rand()*(water?27:18)-2),Math.sin(a)*s);
      if(crash)vel.addScaledVector(f.crash.velocity,.11*rand());
      const spray=water&&rand()>.22;
      sparks.push({p:o.clone(),vel,t:0,life:.38+rand()*1.57,r:size*(.024+rand()*.069),
        color:spray?mist:rand()>.53?white:ember,gravity:12+size*11,smoke:i<15,spray});
    }
    if(crash){
      for(let i=0;i<38;i++){
        const vel=v(rand()-.5,rand(),rand()-.5).multiplyScalar(6+rand()*16);
        vel.addScaledVector(f.crash.velocity,rand()*.25);vel.y=Math.max(2,vel.y);
        const r=i<5?.25+rand()*.22:.06+rand()*.12;
        scrap.push({p:o.clone(),vel,t:0,r,spin:rand()*12+2,color:new T.Color([0xba192f,0x212630,0xe4e5db,0x545b64][i%4])});
      }
    }
  }
  function fire(cam,x,y){
    if(cooldown>0||f.crash)return;
    side=-side;cooldown=.56;
    const p=v(side*.98,.06,-1.2).applyQuaternion(f.body.attitude).add(f.body.position);
    aim.set(x,y,.5).unproject(cam).sub(cam.position).normalize();
    // Reconcile the offset of the visible launch point with the screen marker.
    const dir=aim.clone().multiplyScalar(600).add(cam.position).sub(p).normalize();
    shots.push({p,dir,travel:0,trail:0,hitTime:null});
    sound.launch(side);shake=Math.max(.12,shake);
  }
  function advanceShot(q,dt){
    // Tiny segments keep even thin scenery from being skipped between frames.
    let remaining=Math.min(3200-q.travel,dt*560);
    while(remaining>1e-7){
      const step=Math.min(.8,remaining);
      q.p.addScaledVector(q.dir,step);q.travel+=step;remaining-=step;
      const {x,y,z}=q.p,h=land.ground(x,z);
      if(y<=Math.max(.12,h)||f.obstacle(x,y,z,.45)||q.travel>=3199.999){
        q.hitTime=0;burst(q.p,y<=.12&&h<0);return true;
      }
      if(q.travel>q.trail){
        const width=.13+Math.min(2.1,q.travel*.0037);
        cloud(q.p,v(rand()-.5,.19+rand(),rand()-.5),width,VAPOUR,.38+rand()*.62,mist,.38);
        q.trail=q.travel+Math.min(3.9,width*1.65);
      }
    }
    return false;
  }
  function update(dt,cam){
    fog.clear();light.clear();flash.w=0;
    if(tracked&&tracked.hitTime!==null&&(tracked.hitTime+=dt)>1.95)tracked=null;
    cooldown=Math.max(0,cooldown-dt);shake*=Math.exp(-5*dt);
    for(const r of rings)if(r.w>0&&(r.z+=dt)>5)r.w=0;
    darts.count=0;
    for(let i=shots.length-1;i>=0;i--){
      const q=shots[i];
      if(advanceShot(q,dt)){shots.splice(i,1);continue}
      const close=tracked===q;
      const width=close?.36:.24+q.travel*.0029;
      tmp.position.copy(q.p);
      tmp.quaternion.setFromUnitVectors(forward,q.dir);
      tmp.scale.set(.29,.29,1.94);tmp.updateMatrix();
      darts.setMatrixAt(darts.count++,tmp.matrix);
      const p=q.p.clone().addScaledVector(q.dir,-1.57);
      light.put(p,width*4,FLARE,blue,1.1);
      light.put(p,width*1.6,FLARE,white,2.2);
      for(let j=0;j<12;j++){
        p.addScaledVector(q.dir,-.72);
        light.put(p,width*(1-j*.065),TRACER,j<3?white:blue,1.3-j*.089,0,0,0,tail.copy(q.dir).multiplyScalar(1.55));
        light.put(p,width*2.3,FLARE,blue,.38-j*.03);
      }
    }
    darts.instanceMatrix.needsUpdate=true;
    for(let i=bursts.length-1;i>=0;i--){
      const b=bursts[i],{p,size,water}=b,t=b.t;
      b.t+=dt;
      if(t>1.5){bursts.splice(i,1);continue}
      const power=Math.exp(-3.6*t);
      if(power*3>flash.w)flash.set(p.x,p.y,p.z,power*3);
      const hot=water?blue:ember;
      light.put(p,(12+8*t)*size,FLARE,hot,power*1.86);
      light.put(p,(4+7*t)*size,FLARE,white,2.45*power);
      light.put(p,(1.4+.5*t)*size,FLARE,hot,power*1.78,0,0,0,null,15);
      light.put(p,size*(1+18*Math.sqrt(t)),SHOCK,water?mist:white,.61*clamp(1-t*1.32));
    }
    for(let i=sparks.length-1;i>=0;i--){
      const s=sparks[i],{p,vel,r,color}=s;
      s.t+=dt;const a=s.t/s.life;
      vel.y-=dt*s.gravity;vel.multiplyScalar(Math.exp(-dt*1.12));p.addScaledVector(vel,dt);
      if(a>=1||p.y<0){sparks.splice(i,1);continue}
      if(s.smoke&&s.t<.63&&rand()<dt*27){
        cloud(p,v(0,1,0),r*5,s.spray?FOAM:VAPOUR,.73, s.spray?mist:[.29,.25,.24],.61);
      }
      light.put(p,r*(1-.52*a),TRACER,color,1.63*(1-a),0,0,0,tail.copy(vel).multiplyScalar(.097));
      if(!s.spray)light.put(p,r*5,FLARE,ember,1-a);
    }
    for(let i=clouds.length-1;i>=0;i--){
      const c=clouds[i];c.t+=dt;
      if(c.t>=c.life){clouds.splice(i,1);continue}
      if(c.t<0)continue;
      c.vel.multiplyScalar(Math.exp(-(c.type===FOAM?1.9:3.3)*dt));
      if(c.type===FOAM)c.vel.y-=dt*c.r*8;
      c.p.addScaledVector(c.vel,dt);
      if(c.type===CLOUD){c.p.y+=c.r*dt*.58;c.p.x+=dt*(.46+c.t*.7)}
      c.dist=c.p.distanceToSquared(cam.position);
    }
    clouds.sort((a,b)=>(b.dist||0)-(a.dist||0));
    for(const c of clouds){
      if(c.t<0||c.p.y<-.3)continue;
      const a=c.t/c.life;
      const size=c.r*(.4+Math.sqrt(a)*1.45+.32*clamp(c.t*6));
      const fade=clamp((1-a)*1.7)*clamp(c.t*24);
      fog.put(c.p,size,c.type,c.color,c.alpha*fade,c.t,c.seed,c.heat-c.t*1.29);
    }
    pieces.count=0;
    for(const s of scrap){
      const {p,vel,r,spin}=s;
      vel.y-=dt*15;p.addScaledVector(vel,dt);
      const floor=land.ground(p.x,p.z)+r;
      if(p.y<floor&&floor>r){p.y=floor;vel.multiplyScalar(.58);vel.y=Math.abs(vel.y)*.53}
      if(p.y<0)continue;
      if(vel.length()>1)s.t+=dt*spin;
      tmp.position.copy(p);tmp.rotation.set(s.t,.67*s.t,s.t*.43);
      tmp.scale.set(1.48*r,.32*r,r);tmp.updateMatrix();
      pieces.setMatrixAt(pieces.count,tmp.matrix);pieces.setColorAt(pieces.count++,s.color);
    }
    pieces.instanceMatrix.needsUpdate=true;
    if(pieces.instanceColor)pieces.instanceColor.needsUpdate=true;
    fog.finish();light.finish();
  }
  // V follows the current streak, or starts a new one if the sky is clear.
  // The bike is still flying. Only the viewpoint changes.
  const right=v(),focus=v();
  function toggle(cam,y){
    if(tracked){tracked=null;return}
    if(!shots.length)fire(cam,0,y);
    tracked=shots.at(-1)??null;
  }
  function frame(cam){
    const {p,dir,travel,hitTime}=tracked;
    const t=hitTime||0,orbit=1-Math.exp(-2.7*t);
    const scale=2.4+Math.min(travel*.0049,11);
    const follow=Math.min(17,7+travel*.018);
    const distance=follow+orbit*(scale*14-follow);
    right.set(-dir.z,0,dir.x).normalize();
    cam.fov=60+(cam.aspect<1?14:0);cam.updateProjectionMatrix();
    cam.position.copy(p).addScaledVector(dir,-distance).addScaledVector(right,distance*(.56+.09*orbit));
    cam.position.y+=distance*(.18+.24*orbit);
    cam.position.y=Math.max(cam.position.y,2,land.ground(cam.position.x,cam.position.z)+2);
    focus.copy(p).addScaledVector(dir,follow*.44*(1-orbit));
    focus.y+=scale*orbit*2.3;
    cam.lookAt(focus);
  }
  return {fire,update,clear,shots,frame,toggle,get tracking(){return !!tracked},
    crash(){tracked=null;burst(f.crash.position,f.crash.kind==='water',true)},
    get shake(){return shake},get lastHit(){return lastHit}};
}
