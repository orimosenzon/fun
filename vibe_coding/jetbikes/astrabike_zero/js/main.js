import {JetWake} from './wake.js';
import {workshop} from './editor.js';
import {sunlight} from './shadows.js';
import {airborne,spray} from './air.js';
import * as T from '../lib/three.module.min.js';
import {loadLand,landscape,lake,clamp,disposeGroup} from './land.js';
import {populate,falls} from './villages.js';
import {motorcycle} from './bike.js';
import {effects} from './effects.js';
import {Flight,follow} from './flight.js';
import {Sound} from './sound.js';
import {$,instruments,toast} from './hud.js';

async function launch(){
  const renderer=new T.WebGLRenderer({canvas:$('view'),antialias:true,alpha:false,powerPreference:'high-performance'});
  const gl=renderer.getContext(),ext=gl.getExtension('WEBGL_debug_renderer_info');
  const software=ext&&/swiftshader|llvmpipe/i.test(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL));
  const cam=new T.PerspectiveCamera(54,innerWidth/innerHeight,.075,12000);
  const scene=new T.Scene(),land=await loadLand();
  let quality=software?1:0,ratio=1,slowFrames=0,frames=0,reflectionDirty=true;
  function resize(){
    const w=$('view').clientWidth,h=$('view').clientHeight;
    reflectionDirty=true;cam.aspect=w/h;
    const native=Math.min(1.6,devicePixelRatio);
    const budget=(quality===1?(software&&frames>0?380000:1060000):quality===2?4600000:2400000);
    ratio=Math.min(native,Math.sqrt(budget/(w*h)));
    renderer.setPixelRatio(ratio);renderer.setSize(w,h,false);
  }
  resize();
  const light=sunlight(renderer,scene,land);
  const wash=new JetWake(land.u);
  const terrain=landscape(scene,land,software),reflect=lake(renderer,scene,land,software);
  const towns=new T.Group(),cascades=new T.Group();
  scene.add(towns,cascades);populate(towns,land);falls(cascades,land);
  const animateAir=airborne(scene,land),wake=spray(scene);
  const moto=motorcycle(),f=new Flight(land),sound=new Sound(),hud=instruments(f,sound);
  const fx=effects(scene,land,f,sound);
  const editor=workshop(scene,land,f,()=>{
    disposeGroup(towns);populate(towns,land);terrain.replant();
    cascades.visible=!land.custom;
    reflectionDirty=true;
  },()=>{
    f.rebuild();resize();reset(-1);
    document.querySelector('.location [dir]').textContent=land.title.slice(0,22);
  });
  let crashTime=0,fireTap=false,padRestart=false,padTrack=false,touchFire=0;
  const crashFrom=new T.Vector3(),crashAim=new T.Vector3();
  const shadow=new T.Mesh(new T.PlaneGeometry(1,1).rotateX(-Math.PI/2),
    new T.ShaderMaterial({uniforms:{strength:{value:0}},transparent:true,depthWrite:false,
      vertexShader:'varying vec2 v;void main(){v=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
      fragmentShader:'varying vec2 v;uniform float strength;void main(){gl_FragColor=vec4(.01,.04,.08,strength*(1.-smoothstep(.18,.49,length(v-.5))));}'}));
  shadow.renderOrder=4;scene.add(shadow);
  let view=0,now=0,prev=performance.now(),paused=false,ready=true,looking=null,ax=0,ay=0,rotation=0,vertical=0;
  let lastBorder=false,hide=false;
  const keys=new Set(),held=(...a)=>a.some(k=>keys.has(k));
  function start(){
    if(paused||f.crash)return;
    if(ready){ready=false;prev=performance.now();sound.start();sound.mute(!sound.on);if(software)resize()}
    else if(sound.ctx?.state==='suspended')sound.start();
  }
  function updateSound(){
    $('waves').setAttribute('d',sound.on?'M15.6 8.4a5.1 5.1 0 0 1 0 7.2M18.5 5.4a9.2 9.2 0 0 1 0 13.2':'M16 9l6 6m0-6-6 6');
    $('audio').setAttribute('aria-pressed',sound.on);
    if(sound.on){sound.start();sound.mute(paused||ready)}
    else sound.mute(true);
  }
  const toggleSound=()=>{sound.on=!sound.on;updateSound()};
  function actionView(){
    if(f.crash||paused)return;
    start();fx.toggle(cam,view===1?0:.176);
  }
  function changeView(){
    if(fx.tracking){actionView();return}
    reflectionDirty=true;view=(view+1)%3;rotation=vertical=0;
    toast(['מצלמת מעקב','מבט מהקסדה','מבט רחב'][view]);
  }
  function showQuality(){$('quality').textContent=['איכות אוטומטית','איכות חסכונית','איכות גבוהה'][quality]}
  function resetInput(){
    keys.clear();fireTap=false;touchFire=0;ax=ay=0;looking=null;rotation=vertical=0;
    document.querySelector('#stick b').style.transform='';
    document.querySelectorAll('.pressed').forEach(b=>b.classList.remove('pressed'));
  }
  function reset(i=f.start){
    crashTime=0;wash.reset();fx.clear();$('crash').hidden=true;
    $('hud').classList.remove('down');$('flash').style.opacity=0;
    $('message').classList.remove('visible');
    cameraLag=armTravel=camPitch=camRoll=heave=0;resetInput();reflectionDirty=true;f.reset(i);view=0;ready=true;if(software){frames=0;resize()}sound.mute(true);showMenu(null);paint(0);
  }
  function showMenu(mode){
    paused=!!mode;resetInput();prev=performance.now();
    $('overlay').hidden=!paused;
    sound.mute(paused||ready||!sound.on);
    if(!paused){$('view').focus();return}
    $('heading').textContent=mode==='guide'?'מפת העמק':'הטיסה בהשהיה';
    $('help').hidden=mode!=='help';$('guide').hidden=mode!=='guide';
    if(mode==='guide')hud.guide(reset);
    showQuality();$('resume').focus();
  }
  function edit(){
    if(editor.active)return;
    if(paused)showMenu(null);
    resetInput();fx.clear();sound.mute(true);shadow.visible=false;
    wash.reset();wake(now,null);editor.open();resize();
  }
  $('build').onclick=$('editWorld').onclick=edit;
  $('pause').onclick=()=>showMenu('help');
  $('map').onclick=$('chart').onclick=()=>showMenu('guide');
  $('overlay').onclick=e=>{if(e.target===$('overlay'))showMenu(null)};
  $('resume').onclick=$('close').onclick=()=>showMenu(null);
  const windButtons=document.querySelectorAll('[data-wind]');
  for(const button of windButtons)button.onclick=()=>{
    f.flow.windScale=land.u.windScale.value=Number(button.dataset.wind);
    for(const other of windButtons)other.setAttribute('aria-pressed',other===button);
  };
  $('quality').onclick=()=>{quality=(quality+1)%3;showQuality();resize()};
  $('restart').onclick=()=>reset();$('audio').onclick=toggleSound;$('camera').onclick=changeView;
  $('again').onclick=()=>reset();
  const drive=['KeyX','KeyF','KeyA','KeyD','KeyS','KeyW','KeyE','KeyQ','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','ShiftLeft','ShiftRight','Space'];
  window.addEventListener('keydown',e=>{
    if(editor.active||e.defaultPrevented||e.metaKey||e.ctrlKey||e.altKey)return;
    if(e.code==='KeyB'&&!e.repeat){edit();return}
    const key=e.code;
    if(key==='Escape'||key==='KeyP'){if(!e.repeat)showMenu(paused?null:'help');return}
    if(key==='Tab'&&!e.shiftKey&&!e.repeat){e.preventDefault();showMenu(paused?null:'guide');return}
    if(paused)return;
    if(f.crash&&key!=='KeyM'){
      if((key==='KeyR'||key==='Enter')&&!e.repeat)reset();
      return;
    }
    if(drive.includes(key)){
      if(key==='KeyF'&&!e.repeat)fireTap=true;
      e.preventDefault();start();keys.add(key);return;
    }
    if(e.repeat)return;
    switch(key){
      case 'Enter':start();f.target=Math.max(f.target,37);break;
      case 'KeyV':actionView();break;
      case 'KeyC':changeView();break;
      case 'KeyM':toggleSound();break;
      case 'KeyH':hide=!hide;$('hud').classList.toggle('hide',hide);break;
      case 'KeyR':reset();break;
    }
  });
  window.addEventListener('keyup',e=>keys.delete(e.code));
  window.addEventListener('blur',()=>{if(editor.active)return;resetInput();if(!ready&&!paused)showMenu('help')});
  window.addEventListener('resize',resize);
  const stick=$('stick');
  function move(e){
    if(!stick.hasPointerCapture(e.pointerId))return;
    const r=stick.getBoundingClientRect(),x=(e.clientX-r.left-r.width/2)/(r.width*.35),y=(e.clientY-r.top-r.height/2)/(r.width*.35);
    const k=1/Math.max(1,Math.hypot(x,y));
    ax=x*k;ay=y*k;stick.firstElementChild.style.transform='translate('+ax*r.width*.32+'px,'+(ay*r.height*.32)+'px)';
  }
  stick.onpointerdown=e=>{stick.setPointerCapture(e.pointerId);start();move(e)};
  stick.onpointermove=move;
  stick.onlostpointercapture=()=>{ax=ay=0;stick.firstElementChild.style.transform=''};
  document.querySelectorAll('[data-key]').forEach(b=>{
    b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);start();keys.add(b.dataset.key);if(b.dataset.key==='KeyF'){fireTap=true;touchFire=now}b.classList.add('pressed')};
    b.onlostpointercapture=()=>{if(b.dataset.key==='KeyF')touchFire=0;keys.delete(b.dataset.key);b.classList.remove('pressed')};
  });
  $('view').onpointerdown=e=>{
    if(editor.active||f.crash||fx.tracking||e.button!==0)return;
    if(!ready)start();
    $('view').setPointerCapture(e.pointerId);looking=[e.clientX,e.clientY,rotation,vertical];
  };
  $('view').onpointermove=e=>{
    if(!editor.active&&looking){
      rotation=looking[2]+(e.clientX-looking[0])*.006;
      vertical=clamp(looking[3]+(e.clientY-looking[1])*.005,-.73,1.13);
    }
  };
  $('view').onpointerup=e=>{
    if(editor.active||!looking||f.crash||fx.tracking||e.pointerType!=='mouse')return;
    if(Math.hypot(e.clientX-looking[0],e.clientY-looking[1])<5){
      start();fx.fire(cam,2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight);
    }
  };
  $('view').onlostpointercapture=()=>{looking=null};
  let pollsPad=!!navigator.getGamepads;
  function padInput(){
    let pad;
    if(pollsPad){
      // Sandboxed embeds may block gamepads independently of keyboard/touch.
      try{pad=Array.from(navigator.getGamepads()).find(g=>g?.mapping==='standard')}
      catch{pollsPad=false}
    }
    if(!pad)return {x:0,y:0,gas:0};
    const axis=v=>Math.sign(v)*Math.pow(clamp((Math.abs(v)-.115)/.885),1.32);
    return {x:axis(pad.axes[0]),y:axis(pad.axes[1]),
      gas:axis(pad.buttons[7].value-pad.buttons[6].value),
      boost:pad.buttons[0].pressed,brake:pad.buttons[1].pressed,
      fire:pad.buttons[2].pressed,cut:pad.buttons[4].pressed,restart:pad.buttons[3].pressed,track:pad.buttons[5].pressed};
  }
  function readInput(){
    const pad=padInput();
    if(f.crash&&pad.restart&&!padRestart)reset();
    padRestart=pad.restart;
    if((pad.track&&!padTrack)||(touchFire&&now-touchFire>.36)){
      touchFire=0;actionView();
    }
    padTrack=pad.track;
    if(ready&&(pad.cut||pad.fire||pad.x||pad.y||Math.abs(pad.gas)>.04||pad.brake||pad.boost))start();
    // Pull towards the pilot to pitch up. Pointer and gamepad Y grow downwards.
    return {gas:clamp(pad.gas+held('KeyW')-held('KeyS'),-1,1),
      climb:clamp(ay+pad.y+held('ArrowDown','KeyE')-held('ArrowUp','KeyQ'),-1,1),
      steer:clamp(ax+pad.x+held('KeyD','ArrowRight')-held('KeyA','ArrowLeft'),-1,1),
      fire:held('KeyF')||fireTap||pad.fire,cut:held('KeyX')||pad.cut,
      brake:held('ShiftLeft','ShiftRight')||pad.brake,boost:held('Space')||pad.boost};
  }
  let cameraLag=0,armTravel=0,camPitch=0,camRoll=0,heave=0;
  const front=new T.Vector3(),up=new T.Vector3(0,1,0);
  function impact(){
    if(!fx.tracking)crashFrom.copy(cam.position);
    fx.crash();resetInput();
    $('hud').classList.add('down');
    const kind={water:'פגיעה במים',tree:'פגיעה בעץ',ground:'פגיעה בקרקע',bridge:'פגיעה בגשר',
      house:'פגיעה במבנה',tower:'פגיעה במגדל',boat:'פגיעה בסירה'};
    $('cause').textContent=kind[f.crash.kind]||'התרסקות';
    $('impactSpeed').textContent=Math.round(f.crash.speed*3.6)+' KM/H';
  }
  function aftermath(){
    const t=crashTime,ease=1-Math.exp(-2.7*t);
    const yaw=f.yaw+.68*(1-Math.exp(-.47*t));
    const dist=(18+4*clamp(t/4))*Math.max(1,.89/cam.aspect);
    const x=f.x-Math.sin(yaw)*dist,z=f.z+Math.cos(yaw)*dist;
    cam.position.set(x,Math.max(f.y+8,land.ground(x,z)+3),z).lerp(crashFrom,1-ease);
    cam.position.y=Math.max(cam.position.y,land.ground(cam.position.x,cam.position.z)+1.1,1.1);
    cam.lookAt(crashAim.set(f.x,f.y+2.8*ease,f.z));
    if(t>.97)$('crash').hidden=false;
  }
  function paint(dt){
    const intro=Math.pow(clamp(1-f.age/1.37),3),helmet=view===1;
    const hover=(.043*Math.sin(now*1.93)+.016*Math.sin(now*2.92))*intro;
    const bike=moto.bike;
    bike.position.set(f.x,f.y+hover,f.z);
    bike.quaternion.copy(f.body.attitude);
    if(intro&&!helmet){bike.rotateY(-intro*.73);bike.rotateZ(-.088*intro)}
    moto.update(now,f,helmet);
    if(!looking){
      rotation=follow(rotation,0,5,dt);vertical=follow(vertical,0,5,dt);
    }
    const wide=view===2;
    const pathPitch=Math.atan2(f.vy,Math.max(14,Math.hypot(f.vx,f.vz)));
    cameraLag=follow(cameraLag,clamp(f.yawRate*.124-f.slip*.009,-.22,.22),7,dt);
    armTravel=follow(armTravel,clamp(f.forwardG*.195,-.46,.55),5,dt);
    camPitch=follow(camPitch,f.pitch*.4+pathPitch*.6,7.5,dt);
    camRoll=follow(camRoll,f.bank,6,dt);
    heave=follow(heave,clamp(-f.body.acceleration.y*.015,-.29,.22),5,dt);
    const yaw=f.yaw-(helmet?0:cameraLag)+rotation;
    let pitch=(helmet?.076:wide?.275:.167+.042*(1-intro))-(helmet?f.pitch*.88:camPitch*.79)+vertical;
    cam.fov=(helmet?81:54)+Math.min(16,f.speed*.115)+f.boost*6+(cam.aspect<1?6:0);
    cam.updateProjectionMatrix();
    const dist=(wide?10.7:5.74+.4*(1-intro)+armTravel)*Math.max(1,.91/cam.aspect);
    front.set(Math.sin(yaw)*Math.cos(pitch),-Math.sin(pitch),-Math.cos(yaw)*Math.cos(pitch));
    if(helmet){
      cam.position.copy(bike.localToWorld(new T.Vector3(0,1.296,-.203)));
    }else{
      cam.position.copy(bike.position).addScaledVector(up,.54+.4*hover).addScaledVector(front,-dist);
      cam.position.y+=dist*(.148-.017*intro)+heave;
      const low=Math.max(0,land.ground(cam.position.x,cam.position.z))+.82;
      if(cam.position.y<low){
        pitch+=Math.atan2(low-cam.position.y,dist);
        cam.position.y=low;
      }
    }
    cam.rotation.set(-pitch,-yaw,helmet?-f.bank*.58:-camRoll*.146,'YXZ');
    if(f.crash)aftermath();
    else if(fx.tracking){crashFrom.copy(cam.position);fx.frame(cam)}
    $('hud').classList.toggle('tracking',fx.tracking);
    const kick=fx.shake;
    if(kick>.001){
      cam.rotateX(kick*.031*Math.sin(now*91));
      cam.rotateY(kick*.026*Math.cos(now*73));
    }
    $('flash').style.opacity=String(kick*kick*.54);
    $('sight').toggleAttribute('hidden',ready||!!f.crash);
    $('sight').style.top=view===1?'50%':'41.2%';
    cam.updateMatrixWorld();
    land.u.time.value=now;wash.update(dt,f);
    terrain(cam);light(cam,quality!==1);animateAir(now);wake(now,f,wash.strength);
    shadow.visible=false;
    // Reflection pass can be reused while hovering. Keep the expensive scene pass separate from the vehicle.
    if(reflectionDirty||!ready||looking||frames%5===0||Math.abs(rotation)>.003){
      reflect(cam);reflectionDirty=false;
    }
    if(!f.crash&&f.clearance<34){
      shadow.visible=true;
      const y=Math.max(0,land.ground(f.x,f.z));
      shadow.position.set(f.x,y+.08,f.z);shadow.rotation.y=-f.yaw;
      shadow.scale.set(2.35+f.clearance*.09,1,3.72+f.clearance*.09);
      shadow.material.uniforms.strength.value=.52*(1-f.clearance/34);
    }
    renderer.autoClear=true;renderer.render(scene,cam);
    if(!f.crash&&!fx.tracking){renderer.autoClear=false;renderer.clearDepth();renderer.render(moto.scene,cam);renderer.autoClear=true}
    hud.draw();frames++;
  }
  // Limit the GPU queue so that a slow renderer never displays seconds of stale controls.
  let fence=null,elapsed=0;
  function finished(){
    if(!fence)return true;
    if(gl.clientWaitSync(fence,0,0)===gl.TIMEOUT_EXPIRED)return false;
    gl.deleteSync(fence);fence=null;return true;
  }
  function loop(stamp){
    const gap=Math.max((stamp-prev)/1000,0);prev=stamp;
    if(editor.active){
      const dt=Math.min(.1,gap);now+=dt;
      if(finished()){
        editor.frame(dt);
        const eye=editor.camera;
        land.u.time.value=now;
        terrain(eye);light(eye,quality!==1);animateAir(now);
        editor.marks.visible=false;reflect(eye);editor.marks.visible=true;
        renderer.autoClear=true;renderer.render(scene,eye);frames++;
        if(software){fence=gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0);gl.flush()}
      }
    }else if(!paused){
      const dt=Math.min(gap,.12);
      now+=dt;
      const input=readInput();
      if(!ready){
        if(!f.crash){
          if(input.fire&&!fx.tracking)fx.fire(cam,0,view===1?0:.176);
          fireTap=false;
          f.advance(dt,input);
          if(f.crash)impact();
        }else crashTime+=dt;
        fx.update(dt,cam);
        sound.update(f,f.yaw+rotation-(view===1?0:cameraLag),view);
        if(f.border&&!lastBorder)toast('קצה העמק · פנייה חזרה');
        lastBorder=f.border;
      }
      if(quality===0&&frames>28&&gap>.034&&gap<.3&&ratio>.72&&++slowFrames>30){
        ratio*=.868;renderer.setPixelRatio(ratio);slowFrames=0;
      }
      elapsed+=dt;
      if(finished()){
        paint(Math.min(elapsed,.25));elapsed=0;
        if(software){fence=gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0);gl.flush()}
      }

    }
    requestAnimationFrame(loop);
  }
  paint(0);
  $('loading').hidden=true;
  window.astrabike={flight:f,fx,land,reset,renderer,sound,editor,get mode(){return editor.active?'editor':paused?'paused':ready?'hover':f.crash?'crash':'flight'},software,get frames(){return frames}};
  requestAnimationFrame(loop);
}
launch().catch(err=>{
  console.error(err);
  $('loadText').textContent='טעינת המשחק נכשלה. יש לפתוח אותו משרת מקומי בדפדפן עם WebGL 2. '+err.message;
});
