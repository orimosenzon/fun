// A separate display stage in the game's WebGL context. Only display rigs are
// posed here. Opening, orbiting and cancelling never write into the live Bike.
import * as T from '../../lib/three.module.min.js';
import {motorcycle} from '../alps/bike.js';
import {astraR,studioMap} from '../render/astraR.js';
import {buildBike} from '../render/bikeModel.js';
import {Bike} from '../sim/bike.js';

const catalog=[
  {id:'astra',name:'ASTRA',suffix:'R',paint:'#ff852b',he:'כסף מטאלי · כחול וכתום',en:'Liquid silver · Blue & orange'},
  {id:'zero',name:'ZERO',suffix:'01',paint:'#ff3447',he:'לבן פנינה · אדום שווייצרי',en:'Pearl white · Swiss red'},
  {id:'fohn',name:'FÖHN',suffix:'27',paint:'#58d8e9',he:'לבן קרח · טורקיז וכתום',en:'Ice white · Teal & orange'}
];
export function bikeId(data){
  if(catalog.some(model=>model.id===data?.bike))return data.bike;
  return data?.classicBike?'fohn':'zero';
}
const $=id=>document.getElementById(id);
const angle=1.05, clamp=(v,a,b)=>Math.max(a,Math.min(v,b));

function stage(renderer,panorama){
  const scene=new T.Scene(),cam=new T.PerspectiveCamera(29,1,.05,65);
  scene.environment=studioMap();scene.environmentIntensity=.72;
  scene.add(new T.HemisphereLight(0xeaf4ff,0xa68469,1.22));
  for(const [x,y,z,color,k] of [[4,7,3,0xffefd7,2.23],[-4,3,-4,0xafd9ff,3.35],[-4,1,3,0xc2d8ff,.93]]){
    const light=new T.DirectionalLight(color,k);light.position.set(x,y,z);scene.add(light);
  }
  const spin=new T.Group();scene.add(spin);
  const uniform={panorama,aspect:{value:1},fade:{value:1}};
  // A glazed mountain hangar. The aperture, mullions and backlit sills stay
  // fixed as the display turntable rotates. The centre is kept clear.
  const backdrop=new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
    uniforms:uniform,depthWrite:false,depthTest:false,
    vertexShader:`varying vec2 p;void main(){p=uv;gl_Position=vec4(position.xy,.99,1.);}`,
    fragmentShader:`varying vec2 p;uniform sampler2D panorama;uniform float aspect;
    float line(float x,float edge,float s){return 1.-smoothstep(s,s+fwidth(x),abs(x-edge));}
    void main(){
      float x=abs(p.x-.5),y=p.y,xx=x*aspect;
      float u=.536+(p.x-.5)*min(1.,aspect*.392);
      vec3 mountain=texture2D(panorama,vec2(u,clamp((y-.326)*1.55,.024,.999)),1.35).rgb;
      vec3 c=mix(mountain,vec3(.75,.848,.921),.45)*(.9+.1*y);
      float edge=x-.132*(y-.48);
      float bay=smoothstep(.395,.4,edge);
      float pillar=abs(edge-.398);
      c=mix(c,vec3(.072,.108,.157)+.07*abs(sin(edge*117.)),bay);
      c+=vec3(.24,.32,.39)*exp(-100.*pillar);
      c+=vec3(.56,.65,.72)*line(edge,.413,.002);
      c+=vec3(.29,.43,.56)*line(edge,.422,.00085);
      c*=1.-.62*line(edge,.446,.009);
      c=mix(c,vec3(.076,.123,.164),line(edge,.39,.006)+.6*line(edge,.369,.001));
      float beam=abs(y-.386);
      if(y<.386){
        c=vec3(.085,.131,.18)+.12*smoothstep(.36,.386,y);
        c+=vec3(.22,.25,.30)*line(y,.378,.0011);
        c+=vec3(.52,.69,.86)*line(y,.355,.002)*step(.03,fract(p.x*7.));
      }
      float top=.888-.086*x;
      if(y>top){
        c=vec3(.04,.065,.095)+vec3(.034,.047,.062)*step(.5,fract((y-top)*49.));
        c+=vec3(.14,.22,.28)*line(y,top+.011,.002);
      }
      c*=.94-.26*x;
      gl_FragColor=vec4(c,1.);
    }`}));
  backdrop.renderOrder=-100;backdrop.frustumCulled=false;scene.add(backdrop);
  const floor=new T.Mesh(new T.PlaneGeometry(52,52),new T.ShaderMaterial({
    uniforms:uniform,vertexShader:`varying vec2 p;void main(){p=position.xy;
      gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`varying vec2 p;uniform float fade;
    float line(float r,float center,float width){
      return 1.-smoothstep(width,width+fwidth(r)*1.4,abs(r-center));}
    void main(){
      if(p.y>2.52)discard;
      float r=length(p),a=atan(p.x,p.y);
      float stripe=fract(a*1.90986);
      vec2 seams=abs(fract(p*vec2(.81,1.19)+.5)-.5)/max(fwidth(p),vec2(.0001));
      vec3 c=vec3(.139,.185,.23)+vec3(.128,.154,.18)*smoothstep(-1.7,2.52,p.y);
      c*=.97+.03*fract(sin(dot(floor(p*430.),vec2(13.,19.)))*14987.);
      c*=.81+.19*smoothstep(.0,1.,min(seams.x,seams.y));
      c+=vec3(.28,.34,.399)*pow(max(0.,(p.y+2.)/4.52),5.)*exp(-.36*p.x*p.x);
      c+=vec3(.45,.58,.72)*line(p.y,2.42,.016);
      c*=1.-.5*line(r,1.871,.064);
      c+=vec3(.31,.39,.47)*(line(r,1.945,.006)+line(r,1.76,.004));
      c+=vec3(.59,.78,.97)*line(r,1.868,.012)*step(.17,stripe);
      c+=vec3(.94,.145,.136)*line(r,1.868,.024)*(1.-step(.14,stripe));
      c+=vec3(.24,.32,.4)*line(r,1.668,.035)*step(.9,fract(a*28.6479));
      c*=1.-.72*exp(-1.6*p.x*p.x-4.3*p.y*p.y)*fade;
      gl_FragColor=vec4(c,1.);
    }`}));
  floor.rotation.x=-Math.PI/2;floor.position.y=-1.03;scene.add(floor);
  const display=new Bike();
  display.reset([0,0,0],Math.PI/2,12);display.eng.N=.62;display.L.fill(780);
  const f={power:.2,bank:0,bankRate:0,load:1,forwardG:0,main:new T.Vector3(0,0,-2200),
    jets:Array.from({length:4},()=>({force:new T.Vector3(0,750,0)}))};
  const astra=astraR(),zero=motorcycle(),fohn=buildBike();
  const rigs=[astra.bike,zero.bike,fohn.root];
  for(const root of rigs)spin.add(root);
  zero.bike.position.y=-.365;
  function pose(i,t){
    rigs.forEach((r,j)=>r.visible=i===j);
    if(i===2)fohn.update(display,t,0,1/60);
    else if(i===1)zero.update(t,f,false,display);
    else astra.update(t,f,false,display,true);
  }
  function view(aspect,tilt,zoom,center,thumb=false){
    const height=(thumb?2.51:Math.max(3.62,4.4/aspect))/zoom;
    const distance=height/(2*Math.tan(cam.fov*Math.PI/360));
    cam.position.set(0,.206+distance*Math.sin(tilt),distance*Math.cos(tilt));
    cam.lookAt(0,.206,0);
    cam.aspect=aspect;
    cam.updateProjectionMatrix();
    cam.projectionMatrix.elements[9]=center*2-1;
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
    uniform.aspect.value=aspect;
  }
  function thumbnails(){
    // Render each actual rig in side profile. Copy synchronously before the
    // back buffer is presented, then restore the game's full viewport.
    const size=renderer.getDrawingBufferSize(new T.Vector2());
    const w=Math.min(336,size.x),h=Math.round(w*.57);
    renderer.setViewport(0,0,w,h);
    floor.visible=backdrop.visible=false;
    spin.rotation.y=-1.28;view(w/h,.062,1,.5,true);
    const color=renderer.getClearColor(new T.Color());
    renderer.setClearColor(0x000000);
    document.querySelectorAll('#bikeCards canvas').forEach((c,i)=>{
      pose(i,0);
      // Keep hot exhaust bloom out of the small cutouts.
      const luminous=[];
      rigs[i].traverse(obj=>{
        if(obj.visible&&obj.material?.blending===T.AdditiveBlending){luminous.push(obj);obj.visible=false}
      });
      renderer.render(scene,cam);
      for(const obj of luminous)obj.visible=true;
      const ctx=c.getContext('2d');
      ctx.drawImage(renderer.domElement,0,size.y-h,w,h,0,0,c.width,c.height);
      // The main WebGL buffer is opaque. Key only its empty black pixels
      // so the three thumbnails share the same translucent card material.
      const pixels=ctx.getImageData(0,0,c.width,c.height),rgb=pixels.data;
      for(let j=0;j<rgb.length;j+=4)rgb[j+3]=Math.min(255,Math.max(rgb[j],rgb[j+1],rgb[j+2])*26);
      ctx.putImageData(pixels,0,0);
    });
    renderer.setClearColor(color);renderer.setViewport(0,0,size.x,size.y);
    floor.visible=backdrop.visible=true;
  }
  thumbnails();
  return (i,t,yaw,pitch,zoom,progress,side)=>{
    pose(i,t);
    const a=renderer.domElement.clientWidth/renderer.domElement.clientHeight;
    const u=1-progress;
    spin.rotation.y=-yaw+side*u*.49;
    spin.position.set(side*u*.72,.018*Math.sin(1.76*t)-.06*u,0);
    uniform.fade.value=progress;
    view(a,pitch,zoom*(1-u*.24),a<.93?.447:.421);
    renderer.render(scene,cam);
  };
}

export function hangar(renderer,land,lang,select){
  const modal=$('hangar'),pad=$('turntable'),cards=$('bikeCards');
  let active=0,selected,draw,progress=1,side=0,time=0,down=null,lastTouch=0;
  let yaw=angle,pitch=.083,zoom=1,wantYaw=angle,wantPitch=pitch,wantZoom=zoom;
  let oldShadows,oldAuto;
  const tr=(he,en)=>lang()==='he'?he:en;
  const reduce=matchMedia('(prefers-reduced-motion: reduce)');
  function paint(){
    const model=catalog[active];
    $('bikeName').innerHTML=model.name+' <em>'+model.suffix+'</em>';
    $('bikeName').style.setProperty('--paint',model.paint);
    $('bikePaint').textContent=model[lang()];
    $('bikeCount').textContent='0'+(active+1)+' / 03';
    $('bikeOK').querySelector('span').textContent=tr('בחירת אופנוע','Select bike');
    [...cards.children].forEach((button,i)=>{
      button.setAttribute('aria-pressed',String(i===active));
      button.classList.toggle('equipped',catalog[i].id===selected);
      button.title=catalog[i].id===selected?tr('האופנוע הנוכחי','Current bike'):button.textContent;
    });
  }
  function show(i){
    if(i===active)return;
    side=((i-active+3)%3===1)?1:-1;
    active=(i+3)%3;
    progress=reduce.matches?1:0;
    down=null;time=0;lastTouch=0;
    paint();
  }
  function close(apply=false){
    if(!modal.open)return;
    renderer.shadowMap.enabled=oldShadows;renderer.autoClear=oldAuto;
    modal.close();down=null;select(apply?catalog[active].id:null);
  }
  function reset(){
    yaw=wantYaw=angle;pitch=wantPitch=.083;zoom=wantZoom=1;lastTouch=time;
  }
  for(const [i,m] of catalog.entries()){
    const b=document.createElement('button');
    b.innerHTML='<canvas width="336" height="192"></canvas><bdi>'+m.name+' '+m.suffix+'</bdi><i>✓</i>';
    b.style.setProperty('--paint',m.paint);
    b.onclick=()=>show(i);
    cards.append(b);
  }
  $('prevBike').onclick=()=>show(active-1);
  $('nextBike').onclick=()=>show(active+1);
  $('bikeOK').onclick=()=>close(true);
  $('bikeExit').onclick=()=>close();
  $('bikeReset').onclick=reset;
  $('bikeZoom').onclick=()=>{wantZoom=wantZoom>1.02?1:1.39;lastTouch=time};
  modal.addEventListener('cancel',e=>{e.preventDefault();close()});
  modal.addEventListener('keydown',e=>{
    if(['ArrowLeft','ArrowRight','Enter','Home','End','KeyJ','Escape','Equal','Minus'].includes(e.code)){
      e.preventDefault();e.stopPropagation();
      if(e.code==='ArrowLeft'){show(active-1);$('bikeOK').focus({preventScroll:true})}
      if(e.code==='ArrowRight'){show(active+1);$('bikeOK').focus({preventScroll:true})}
      if(e.code==='Home')show(0);
      if(e.code==='End')show(2);
      if(e.code==='Equal'||e.code==='Minus')wantZoom=clamp(wantZoom+(e.code==='Equal'?.12:-.12),.76,1.68);
      if(e.code==='Enter'){
        if(e.target.closest('button')&&e.target!=$('bikeOK')&&e.target.matches(':focus-visible'))e.target.click();
        else close(true);
      }
      if(e.code==='KeyJ'||e.code==='Escape')close();
    }
  });
  pad.onpointerdown=e=>{
    pad.setPointerCapture(e.pointerId);
    down=[e.pointerId,e.clientX,e.clientY,yaw,pitch];lastTouch=time;
  };
  pad.onpointermove=e=>{
    if(down?.[0]!==e.pointerId)return;
    wantYaw=down[3]+(e.clientX-down[1])*6.28/Math.min(860,innerWidth);
    wantPitch=clamp(down[4]+(e.clientY-down[2])*.005,-.19,.69);
    lastTouch=time;
  };
  pad.onlostpointercapture=()=>{down=null;lastTouch=time};
  pad.onwheel=e=>{e.preventDefault();wantZoom=clamp(wantZoom*Math.exp(-e.deltaY*.001),.76,1.68);lastTouch=time};
  pad.ondblclick=reset;
  return {
    get open(){return modal.open},
    show(id,preview){
      selected=id;
      const requested=catalog.findIndex(m=>m.id===preview);
      active=requested<0?catalog.findIndex(m=>m.id===id):requested;
      time=0;
      modal.dir=lang()==='he'?'rtl':'ltr';
      $('hangarLabel').textContent=tr('בחירת אופנוע','Choose your bike');
      $('spinTip').textContent=tr('גררו לסיבוב','Drag to rotate');
      $('bikeExit').ariaLabel=tr('סגירה','Close');
      $('bikeReset').ariaLabel=tr('איפוס מבט','Reset view');
      $('bikeZoom').ariaLabel=tr('תקריב','Zoom');
      $('prevBike').ariaLabel=tr('הקודם','Previous');
      $('nextBike').ariaLabel=tr('הבא','Next');
      oldAuto=renderer.autoClear;oldShadows=renderer.shadowMap.enabled;
      renderer.autoClear=true;renderer.shadowMap.enabled=false;renderer.setRenderTarget(null);
      modal.showModal();paint();reset();progress=1;
      draw??=stage(renderer,land.u.alps);
      $('bikeOK').focus({preventScroll:true});
    },
    frame(dt){
      time+=dt;progress=Math.min(1,progress+dt*2.9);
      const k=1-Math.exp(-15*dt);
      yaw+=(wantYaw-yaw)*k;pitch+=(wantPitch-pitch)*k;zoom+=(wantZoom-zoom)*k;
      const orbit=down||reduce.matches?0:Math.sin(Math.max(0,time-lastTouch-.7)*.43)*.19;
      draw(active,time,yaw+orbit,pitch,zoom,1-(1-progress)**3,side);
    }
  };
}

export function labelFor(id){
  const m=catalog.find(model=>model.id===id);
  return m.name+' '+m.suffix;
}
