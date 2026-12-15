import * as THREE from '../../lib/three.module.min.js';
import {T} from '../sim/terrain.js';
import {AlpineFlight} from './flight.js';
import {landscape,lake,loadLand,clamp,disposeGroup} from './land.js';
import {populate,falls} from './villages.js';
import {sunlight} from './shadows.js';
import {motorcycle} from './bike.js';
import {astraR} from '../render/astraR.js';
import {airborne,spray} from './air.js';
import {JetWake} from './wake.js';
import {Sound} from './sound.js';
import {effects} from './effects.js';
import {workshop} from './editor.js';
import {instruments,$} from './hud.js';
import {fresh,decodeWorld} from './world.js';

// One renderer, camera, Game, FCS, event system and flight recorder. Only the
// landscape, its contact surface and the model's local axes change by region.
export async function valley(renderer,game,audio,classic,original,shared,finishEdit){
  const land=await loadLand(), scene=new THREE.Scene(), f=new AlpineFlight(land);
  const gl=renderer.getContext(),info=gl.getExtension('WEBGL_debug_renderer_info');
  const low=info&&/swiftshader|llvmpipe/i.test(gl.getParameter(info.UNMASKED_RENDERER_WEBGL));
  const wash=new JetWake(land.u),light=sunlight(renderer,scene,land);
  const terrain=landscape(scene,land,low),reflect=lake(renderer,scene,land,low);
  const towns=new THREE.Group(),cascades=new THREE.Group();
  scene.add(towns,cascades);populate(towns,land);falls(cascades,land);
  const air=airborne(scene,land),spritz=spray(scene);
  const sound=new Sound(),hud=instruments(f,sound),moto=motorcycle(),astra=astraR();
  moto.bike.traverse(part=>{
    if(part.isMesh && part.material.isMeshPhongMaterial)part.castShadow=part.receiveShadow=true;
  });
  const fx=effects(scene,land,f,sound);
  const shadow=new THREE.Mesh(new THREE.PlaneGeometry(1,1).rotateX(-Math.PI/2),
    new THREE.ShaderMaterial({uniforms:{strength:{value:0}},transparent:true,depthWrite:false,
      vertexShader:'varying vec2 v;void main(){v=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
      fragmentShader:'varying vec2 v;uniform float strength;void main(){gl_FragColor=vec4(.01,.04,.08,strength*(1.-smoothstep(.18,.49,length(v-.5))));}'}));
  shadow.renderOrder=4;scene.add(shadow);
  const editor=workshop(scene,land,f,()=>{
    disposeGroup(towns);populate(towns,land);terrain.replant();cascades.visible=!land.custom;
  },()=>{f.start=-1;f.rebuild();finishEdit()});
  let active=false,grab=null,orbit=0,vertical=0,frames=0,crashT=0,returning=false;
  const cameraStart=new THREE.Vector3(),aim=new THREE.Vector3(),axis=new THREE.Vector3(0,1,0);
  const pointer=$('view');
  function connect(id,record){
    active=id==='alps'||id==='glacier';
    // Restore the workbench after flying an immutable course or viewing a
    // recording. The player's draft and undo stack remain untouched.
    if(id==='glacier'||record){
      const doc=record?.doc?decodeWorld(record.doc):fresh();
      editor.preview(doc,record?.takeoff);
    }else editor.restore();
    if(active)f.rebuild();
    if(record)f.start=0;
    if(!land.takeoff&&f.start===-1)f.start=0;
    T.ext=active?f.region:null;T.under=null;
    renderer.shadowMap.enabled=!active;
    (active?scene:classic).add(...shared);
    (active?moto.scene:classic).add(original.root,moto.bike,astra.bike);
    for(const obj of shared)obj.visible=true;
    document.body.classList.toggle('alpine',active);
    document.body.classList.toggle('explore',id==='alps');
    document.body.classList.toggle('pilot',id==='alps'||id==='free');
    fx.clear();wash.reset();spritz(0,null);sound.mute(true);
    $('crash').hidden=true;$('flash').style.opacity='0';
    $('deck').classList.remove('tracking','down');
    grab=null;orbit=vertical=frames=crashT=0;returning=false;
    $('overlay').hidden=true;
  }
  function snapshot(){
    if(game.ev.id!=='alps')return null;
    return {start:f.start,doc:land.takeoff?editor.world.doc:null,takeoff:land.takeoff};
  }
  function edit(){
    wash.reset();spritz(0,null);fx.clear();sound.mute(true);
    for(const obj of shared)obj.visible=false;
    editor.open();
  }
  function crash(e,cam,replay){
    f.sync(game);crashT=0;cameraStart.copy(cam.position);
    f.crash={kind:e.reason,speed:Math.hypot(...e.v),velocity:new THREE.Vector3(...e.v),position:new THREE.Vector3(...e.p)};
    fx.crash();
    if(!replay&&game.ev.id==='alps'){
      $('cause').textContent=({water:'פגיעה במים',tree:'פגיעה בעץ',bridge:'פגיעה בגשר',house:'פגיעה בבית',boat:'פגיעה בסירה',tower:'פגיעה במגדל',bounds:'יציאה מהעמק'})[e.reason]||'התרסקות';
      $('impactSpeed').textContent=Math.round(f.crash.speed*3.6)+' KM/H';
    }
  }
  function camera(cam,dt,time,mode,replay,id){
    if(replay)return;
    if(mode==='cockpit'&&id!=='fohn'){
      cam.position.copy(aim.set(0,id==='astra'?.981:active?1.27:1.03,id==='astra'?-.422:-.20).applyQuaternion(f.body.attitude).add(f.body.position));
      cam.updateMatrixWorld();
    }
    if(!active)return;
    const intro=Math.pow(clamp(1-f.age/1.37),3);
    if(intro&&mode==='chase'&&!game.sim.fcs.acro){
      const yaw=f.yaw,pitch=.167;
      const range=5.74*Math.max(1,.91/cam.aspect);
      const pos=aim.set(-Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch))
        .multiplyScalar(range).add(f.body.position);
      pos.y+=.54+.148*range;
      cam.position.lerp(pos,intro);
      cam.quaternion.slerp(new THREE.Quaternion().setFromEuler(new THREE.Euler(-pitch,-yaw,0,'YXZ')),intro);
      cam.fov+=(54+(cam.aspect<1?6:0)-cam.fov)*intro;
    }
    if(!grab){orbit*=Math.exp(-dt*5);vertical*=Math.exp(-dt*5)}
    if(Math.abs(orbit)+Math.abs(vertical)>.001){
      if(mode==='cockpit'){cam.rotateY(-orbit);cam.rotateX(-vertical)}
      else{
        const offset=cam.position.sub(f.body.position).applyAxisAngle(axis,-orbit);
        const radius=offset.length(),a=Math.atan2(offset.x,offset.z);
        const tilt=clamp(Math.asin(clamp(offset.y/radius,-1,1))+vertical,-1.32,1.46);
        offset.set(Math.sin(a)*Math.cos(tilt),Math.sin(tilt),Math.cos(a)*Math.cos(tilt)).multiplyScalar(radius).add(f.body.position);
        offset.y=Math.max(offset.y,1+Math.max(0,land.ground(offset.x,offset.z)));
        cam.lookAt(f.body.position);cam.rotateX(.10);
      }
    }
    if(f.crash){
      crashT+=dt;
      const k=1-Math.exp(-crashT*2.7),y=f.yaw+.68*(1-Math.exp(-.47*crashT));
      const d=(18+4*clamp(crashT/4))*Math.max(1,.89/cam.aspect);
      cam.position.set(f.x-Math.sin(y)*d,f.y+8,f.z+Math.cos(y)*d).lerp(cameraStart,1-k);
      cam.position.y=Math.max(cam.position.y,1.1,land.ground(cam.position.x,cam.position.z)+1.1);
      cam.lookAt(aim.set(f.x,f.y+2.8*k,f.z));
      if(crashT>.9&&game.ev.id==='alps')$('crash').hidden=false;
    }else if(fx.tracking)fx.frame(cam);
    if(fx.shake>.001){cam.rotateX(fx.shake*.031*Math.sin(time*91));cam.rotateY(fx.shake*.026*Math.cos(time*73))}
    cam.updateProjectionMatrix();cam.updateMatrixWorld();
  }
  function scenePass(cam,dt,time,quality,editing,standby){
    land.u.time.value=time;
    terrain(cam);light(cam,quality!=='low');air(time);
    shadow.visible=false;
    if(editing)editor.marks.visible=false;
    if(!standby||grab||Math.abs(orbit)>.001||frames%5===0)reflect(cam);
    if(editing)editor.marks.visible=true;
    if(!editing&&f.clearance<34&&!f.crash){
      shadow.visible=true;shadow.position.set(f.x,Math.max(0,f.ground(f.x,f.z))+.08,f.z);
      shadow.rotation.y=-f.yaw;shadow.scale.set(2.35+f.clearance*.09,1,3.72+f.clearance*.09);
      shadow.material.uniforms.strength.value=.52*(1-f.clearance/34);
    }
    renderer.autoClear=true;renderer.render(scene,cam);frames++;
  }
  const lighting={
    // Direction and warmth. Noon matches the original painted ground.
    morning:[.86,.39,-.32,.52], noon:[-.81,.96,.39,0],
    afternoon:[-.85,.61,.05,.24],golden:[-.71,.235,-.59,.91],dusk:[-.73,.118,-.61,1]
  };
  function atmosphere(hour,weather){
    const [x,y,z,gold]=lighting[hour]||lighting.noon;
    land.u.sunAxis.value.set(x,y,z).normalize();
    land.u.climate.value.set(gold,+(hour==='dusk'),+(weather==='rain'),+(weather==='snow'));
    moto.lighting(land.u);
  }
  // Only the mesh and its design origin change. All three use game.bike.
  function placeBike(time,mode,replay,id){
    const alive=game.state!=='crashed';
    original.root.visible=id==='fohn'&&alive;
    moto.bike.visible=id==='zero'&&alive;
    astra.bike.visible=id==='astra'&&alive;
    if(!alive||id==='fohn')return;
    const rig=id==='astra'?astra:moto,bike=rig.bike;
    const helmet=replay?!!replay.o.on:mode==='cockpit';
    const intro=replay||!active?0:Math.pow(clamp(1-f.age/1.37),3);
    bike.position.copy(f.body.position);bike.quaternion.copy(f.body.attitude);
    if(!active&&id==='zero')bike.translateY(-.24);
    if(intro&&!helmet&&mode==='chase'){
      bike.position.y+=intro*.046*Math.sin(time*1.93);
      bike.rotateY(-intro*(id==='astra'?1.02:.73));bike.rotateZ(-.088*intro);
    }
    rig.update(time,f,helmet,game.bike);
  }
  function render(cam,dt,time,mode,settings,replay,standby){
    const helmet=replay?!!replay.o.on:mode==='cockpit';
    if(dt>0){
      wash.update(dt,f);spritz(time,f,wash.strength);
      fx.update(dt,cam);
    }
    atmosphere(settings.time,settings.weather);
    scenePass(cam,dt,time,settings.quality,false,standby);
    if(game.state!=='crashed'&&!fx.tracking){
      renderer.autoClear=false;renderer.clearDepth();renderer.render(moto.scene,cam);renderer.autoClear=true;
    }
    $('flash').style.opacity=String(fx.shake*fx.shake*.54);
    $('deck').classList.toggle('tracking',fx.tracking);
    $('deck').classList.toggle('down',game.state==='crashed');
    $('sight').toggleAttribute('hidden',standby||!!f.crash||game.ev.id!=='alps');
    $('sight').style.top=helmet?'50%':'41.2%';
    if(game.border&&!returning) $('message').textContent='קצה העמק · פנייה חזרה';
    returning=game.border;
    if(audio.ctx&&!sound.ctx)sound.start(audio.ctx,audio.master);
    if(!standby&&!audio.muted&&!replay&&dt>0)sound.update(f,f.yaw+orbit,helmet?1:0);
    else sound.mute(true);
  }
  function workshopFrame(dt,time,quality){
    editor.frame(dt);atmosphere('noon','clear');
    scenePass(editor.camera,dt,time,quality,true,false);
  }
  function freeLook(cam,enabled,start){
    pointer.onpointerdown=e=>{
      if(!enabled()||f.crash||fx.tracking||e.button!==0)return;
      start();pointer.setPointerCapture(e.pointerId);
      grab=[e.clientX,e.clientY,orbit,vertical];
    };
    pointer.onpointermove=e=>{
      if(grab&&enabled()){
        orbit=grab[2]+(e.clientX-grab[0])*.006;
        vertical=clamp(grab[3]+(e.clientY-grab[1])*.005,-.8,1.1);
      }
    };
    pointer.onpointerup=e=>{
      if(enabled()&&grab&&!f.crash&&!fx.tracking&&e.pointerType==='mouse'&&Math.hypot(e.clientX-grab[0],e.clientY-grab[1])<5)
        fx.fire(cam,2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight);
    };
    pointer.onlostpointercapture=()=>{grab=null};
  }
  return {land,scene,editor,fx,f,hud,sound,freeLook,placeBike,zero:moto.bike,astra:astra.bike,render,connect,edit,workshopFrame,crash,camera,snapshot,
    get active(){return active},get frames(){return frames}};
}
