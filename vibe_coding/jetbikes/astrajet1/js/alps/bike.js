import * as T from '../../lib/three.module.min.js';
import {clamp} from './land.js';

const PI=Math.PI,V=(...a)=>new T.Vector3(...a);
function add(parent,item,x=0,y=0,z=0){
  item.position.set(x,y,z);parent.add(item);return item;
}
function group(parent,...p){return add(parent,new T.Group(),...p)}
function shape(p,geo,mat,...xyz){return add(p,new T.Mesh(geo,mat),...xyz)}
const matte=(color,shine=22,specular=0x22252b)=>new T.MeshPhongMaterial({color,specular,shininess:shine});
const lit=color=>new T.MeshBasicMaterial({color});
const black=matte(0x0b0d12,15,0x15181a),tire=matte(0x16181e,16,0x0d0f11),steel=matte(0x88939d,39,0xcccccd),
  alloy=matte(0x333844,44,0x777881),snow=matte(0xf5f6f7,78,0xaaaabf),carbon=matte(0x191d28,57,0x636577),
  red=matte(0xdd0c1a,82,0xbd8780),gold=matte(0xb07938,39,0xeecc99),glass=matte(0x101c32,86,0xb0d0ff),
  visor=matte(0x103042,91,0xf0f6ff),suit=matte(0x191c22,12,0x11141b),silver=matte(0xd2d7d8,24,0x2b2d2f),
  led=lit(0xff1723),ice=lit(0x80edff),hot=lit(0xff9993),white=lit(0xffffff);
const blockGeo=new T.BoxGeometry(),ballGeo=new T.SphereGeometry(1,24,16);
function box(p,m,x,y,z,w,h,d){
 const a=shape(p,blockGeo,m,x,y,z);a.scale.set(w,h,d);return a;
}
function oval(p,m,x,y,z,w,h,d){
 const a=shape(p,ballGeo,m,x,y,z);a.scale.set(w,h,d);return a;
}
function tube(p,m,a,b,r,end=r,n=18,open=false){
  a=V(...a);b=V(...b);
  const dir=b.clone().sub(a),mesh=shape(p,new T.CylinderGeometry(end,r,dir.length(),n,1,open),m);
  mesh.position.lerpVectors(a,b,.5);mesh.quaternion.setFromUnitVectors(V(0,1,0),dir.normalize());return mesh;
}
function radial(p,m,z0,z1,r,R=r,open=false){
  return tube(p,m,[0,0,z0],[0,0,z1],r,R,40,open);
}
// Loft a hard-surface shell along Z. Each station defines height, beam and section depth.
function shell(p,m,stations,squareness=.66,n=24) {
  const pos=[],idx=[],f=v=>Math.sign(v)*Math.pow(Math.abs(v),squareness);
  for(let j=0;j<stations.length;j++){
    const [z,y,w,h,x=0]=stations[j];
    for(let k=0;k<n;k++){
      const a=k*PI*2/n,i=j*n+k,b=j*n+(k+1)%n;
      pos.push(x+w*f(Math.cos(a)),y+h*f(Math.sin(a)),z);
      if(j)idx.push(i-n,b-n,i,i,b-n,b);
    }
  }
  for(let j=1;j<n-1;j++){
    const a=(stations.length-1)*n;
    idx.push(0,j+1,j,a,a+j,a+j+1);
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(pos,3));geo.setIndex(idx);geo.computeVertexNormals();
  return shape(p,geo,m);
}
function glowMap(){
 const c=document.createElement('canvas');c.width=c.height=128;
 const g=c.getContext('2d'),a=g.createRadialGradient(64,64,0,64,64,64);
 for(const [n,v] of [[0,1],[.19,.84],[.51,.23],[1,0]])a.addColorStop(n,'rgba(255,255,255,'+v+')');
 g.fillStyle=a;g.fillRect(0,0,128,128);return new T.CanvasTexture(c);
}
const glow=glowMap();
function halo(p,x,y,z,size,color,opacity) {
  const a=add(p,new T.Sprite(new T.SpriteMaterial({map:glow,color,transparent:true,opacity,depthWrite:false,blending:T.AdditiveBlending})),x,y,z);
  a.scale.setScalar(size);a.renderOrder=12;return a;
}
function nozzle(parent,x,y,z,size,main=false){
  const p=group(parent,x,y,z);p.scale.setScalar(size);
  radial(p,black,-.12,.14,.296,.32);
  radial(p,alloy,.05,.28,.323,.303);
  for(let j=0;j<5;j++)radial(p,j===2?gold:steel,.096+j*.035,.111+j*.035,.326-j*.004);
  radial(p,black,.23,.57,.31,.24,true);
  radial(p,alloy,.56,.58,.249,.25,true);
  radial(p,ice,.39,.41,.264,.255,true);
  const number=main?20:12;
  for(let k=0;k<number;k++){
    const a=k*2*PI/number;
    const blade=group(p);blade.rotation.z=a;
    const m=k%2?alloy:carbon;
    box(blade,m,0,.28,.42,.535*3.07/number,.026,.34).rotation.x=.212;
    if(main){
      box(blade,steel,0,.306,.34,.019,.012,.173).rotation.x=.21;
      oval(blade,black,0,.317,.323,.01,.01,.01);
    }
  }
  const shader=new T.ShaderMaterial({
    uniforms:{power:{value:0},time:{value:0}},
    vertexShader:'varying vec2 st;void main(){st=uv*2.-1.;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader:`varying vec2 st;uniform float power,time;
    void main(){
      float r=length(st), a=atan(st.y,st.x);
      float band=.55+.35*cos(r*36.-time*8.);
      float core=1.-smoothstep(.16+power*.24,.82,r);
      float iris=smoothstep(.76,.85,r)*(1.-smoothstep(.88,.98,r));
      vec3 c=vec3(.027,.23,.95)+vec3(.19,.64,.83)*(band*.37+.22*cos(a*24.+sin(time*2.)*.1));
      c+=vec3(.92,.84,.76)*(core+iris)+power*.23;
      gl_FragColor=vec4(c*(.06+.94*smoothstep(0.,.06,power)),1.);
    }`});
  shape(p,new T.CircleGeometry(.241,48),shader,0,0,.562);
  const fire=group(p,0,0,.575);
  const mat=new T.ShaderMaterial({uniforms:shader.uniforms,transparent:true,depthWrite:false,side:T.DoubleSide,blending:T.AdditiveBlending,
    vertexShader:`varying vec2 st;
     void main(){st=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`uniform float power,time;varying vec2 st;
     void main(){
      // MSAA can interpolate beyond the tip. Keep the base of pow nonnegative.
      float d=clamp(st.y,0.,1.);
      float shock=pow(.5+.5*cos(24.*d+sin(time*31.+st.x*12.)*.4),6.);
      float streak=.65+.19*sin(st.x*131.+time*12.+d*7.)+.14*sin(st.x*65.-time*26.-d*9.);
      vec3 c=mix(vec3(.06,.36,1.),vec3(.56,.95,1.),shock*.49+power*.3);
      gl_FragColor=vec4(c,streak*(.44+.15*power)*pow(1.-d,1.75));
    }`});
  for(let i=0;i<2;i++){
    const g=new T.CylinderGeometry(.017,.22-i*.087,1,32,1,true);
    g.translate(0,.5,0);g.rotateX(PI/2);
    const plume=shape(fire,g,mat);plume.renderOrder=10;plume.scale.z=1-i*.3;
  }
  const bloom=halo(p,0,0,.615,1.18,0x199eff,.67);
  function animate(time,power){
    mat.uniforms.time.value=time;mat.uniforms.power.value=power;
    fire.visible=power>.018;
    fire.scale.z=(.82+power*3.24)*(.94+.06*Math.sin(56*time));
    bloom.material.opacity=clamp(power*14)*(.58+.34*power+.04*Math.sin(time*46));
  }
  return {p,animate};
}

function rider(p) {
 const parent=group(p);
 const body=group(parent,0,.56,.12);
 // Seat, articulated legs, Kevlar panels and boots
 oval(body,suit,0,.116,.018,.212,.144,.215);
 const torso=group(body,0,.15,0);
 oval(torso,black,0,.227,.028,.202,.325,.155);
 oval(torso,suit,0,.379,0,.26,.247,.16);
 oval(torso,red,0,.49,-.009,.267,.125,.16);
 oval(torso,carbon,0,.337,.111,.179,.264,.085);
 oval(torso,suit,0,.324,.144,.153,.217,.065);
 for(const k of [-1,1]){
   tube(torso,black,[k*.118,.155,.137],[k*.164,.447,.118],.031);
   tube(torso,red,[k*.118,.172,.169],[k*.16,.426,.151],.009);
   tube(torso,silver,[k*.046,.471,.185],[k*.142,.452,.155],.009);
 }
 for(let i=0;i<4;i++)box(torso,black,0,.177+i*.033,.2,.176,.022,.015);
 box(torso,silver,0,.41,.207,.026,.103,.006);
 box(torso,silver,0,.41,.209,.104,.026,.006);
 oval(torso,black,0,.577,-.022,.144,.118,.12);
 const helmet=group(torso,0,.726,-.053);
 oval(helmet,black,0,-.008,0,.172,.185,.197);
 oval(helmet,snow,0,.019,.008,.176,.182,.196);
 oval(helmet,red,0,.038,.019,.137,.173,.196);
 oval(helmet,carbon,0,.052,.026,.065,.164,.197);
 oval(helmet,glass,0,.018,-.059,.183,.121,.171);
 oval(helmet,visor,0,.023,-.068,.185,.102,.166);
 oval(helmet,red,0,-.104,-.087,.153,.063,.132);
 box(helmet,black,0,-.046,.196,.173,.041,.024).rotation.x=.26;
 box(helmet,silver,0,-.044,.211,.086,.009,.007);
 // The replay and the live rider share the same four joint targets.
 // Each panel stays on its bone as the ends move relative to the seat.
 const limbs=[],up=V(0,1,0),dir=V();
 function segment(material,r,end,from=0){
   const mesh=tube(parent,material,[0,0,0],[0,1,0],r,end);
   return (a,b)=>{
     mesh.position.lerpVectors(a,b,(1+from)*.5);
     mesh.scale.y=dir.subVectors(b,a).length()*(1-from);
     mesh.quaternion.setFromUnitVectors(up,dir.normalize());
   };
 }
 for(let i of [-1,1]){
   const k=i;
   oval(helmet,carbon,.17*k,.006,0,.026,.044,.044);
   oval(helmet,steel,.187*k,.006,0,.01,.021,.021);
   tube(torso,silver,[.178*i,.467,.101],[.12*i,.28,.148],.031,.014);
   oval(torso,red,i*.239,.46,0,.112,.123,.135);
   oval(torso,silver,i*.249,.497,.014,.113,.091,.118);
   const upper=segment(suit,.115,.087),sleeve=segment(red,.112,.087,.46);
   const lower=segment(silver,.089,.061),cuff=segment(black,.085,.063,.5);
   const elbow=oval(parent,carbon,0,0,0,.097,.098,.099).position;
   const hand=oval(parent,black,0,0,0,.084,.078,.103).position;
   const hip=oval(parent,suit,0,0,0,.136,.135,.137).position;
   const thigh=segment(suit,.146,.119),leg=segment(black,.117,.091);
   const knee=oval(parent,carbon,0,0,0,.126,.133,.123).position;
   const pad=oval(parent,red,0,0,0,.043,.092,.083).position;
   const shin=segment(silver,.118,.089,.34),sock=segment(black,.109,.097,.65);
   const boot=group(parent),ankle=boot.position,shoulder=V();
   oval(boot,black,.007*i,-.043,-.066,.106,.086,.18);
   box(boot,tire,.007*i,-.098,-.067,.195,.028,.297);
   limbs.push((superman,hands,heels)=>{
     shoulder.set(i*.245,.46,0).applyQuaternion(torso.quaternion).add(torso.position).add(body.position);
     elbow.set(i*(.397+.205*hands),.923+.437*hands+.102*superman+.085*heels,-.235+.202*hands-.107*heels);
     hand.set(i*(.433+.509*hands),.74+.692*hands,-.669+.63*hands);
     upper(shoulder,elbow);sleeve(shoulder,elbow);lower(elbow,hand);cuff(elbow,hand);
     hip.set(.168*i,.09,.04).add(body.position);
     const arc=Math.sin(heels*PI);
     knee.set(i*(.283-.045*superman+.255*heels),.417+.657*superman+.709*heels,-.24+1.18*superman-.055*heels);
     pad.copy(knee);pad.x+=.097*i;pad.y+=.013;
     ankle.set(i*(.313-.094*superman-.214*heels+.325*arc),.055+1.123*superman+1.214*heels,.117+1.33*superman-.912*heels);
     boot.rotation.set(-.97*superman+.1*heels,0,.52*i*heels);
     thigh(hip,knee);leg(knee,ankle);shin(knee,ankle);sock(knee,ankle);
   });
 }
 return (bank,lean,first,{figure,extension}={})=>{
    parent.visible=!first;
    if(first)return;
    const a=figure===1?extension:0,b=figure===2?extension:0,c=figure===3?extension:0;
    body.position.set(0,.56+.325*a+.18*c,.12+.324*a);
    torso.rotation.set(-.62-lean-.72*a+.42*b+.16*c,-bank*.12,-bank*.10,'ZXY');
    helmet.rotation.set(.467+lean*.58+.46*a-.32*b,-bank*.44,-bank*.24);
    for(const animate of limbs)animate(a,b,c);
 };
}

export function motorcycle(){
  const scene=new T.Scene(),bike=group(scene);
  const sky=add(scene,new T.HemisphereLight(0xe3f2ff,0x948780,1.54));
  const sun=add(scene,new T.DirectionalLight(0xfff4dd,2.55),-8,9,4);
  const rim=add(scene,new T.DirectionalLight(0xafd6ff,1.86),3,3,-4);
  const env=add(scene,new T.PointLight(0x227dff,.34,2),0,0,1.4);
  const main=nozzle(bike,0,.126,.70,1,true),jets=[];
  shell(bike,black,[[-1.48,.32,.085,.087],[-.91,.17,.33,.312],[0,.102,.254,.314],[.62,.094,.317,.314],[.9,.125,.265,.266]]);
  shell(bike,snow,[[-1.58,.325,.074,.072],[-1.33,.334,.25,.163],[-.98,.37,.354,.211],[-.72,.41,.31,.213],[-.343,.39,.198,.19]]);
  shell(bike,red,[[-1.59,.327,.049,.041],[-1.27,.429,.125,.1],[-.92,.468,.146,.14],[-.63,.475,.12,.155],[-.3,.46,.113,.1]]);
  shell(bike,glass,[[-1.33,.5,.14,.04],[-1.1,.63,.231,.066],[-.858,.794,.227,.037],[-.77,.854,.171,.009]]);
  shell(bike,snow,[[-.77,.441,.207,.135],[-.457,.52,.228,.184],[-.26,.529,.2,.143],[-.15,.49,.132,.054]]);
  shell(bike,tire,[[-.27,.527,.131,.038],[.115,.52,.209,.076],[.43,.556,.194,.086],[.735,.642,.216,.078]]);
  shell(bike,carbon,[[.229,.352,.23,.167],[.64,.35,.34,.244],[1.085,.442,.311,.127],[1.284,.50,.239,.076]]);
  shell(bike,red,[[.33,.494,.191,.104],[.72,.58,.285,.106],[1.11,.594,.266,.055],[1.31,.548,.25,.032]]);
  shell(bike,snow,[[.52,.59,.184,.065],[.72,.671,.205,.042],[1.12,.638,.207,.032],[1.25,.58,.209,.013]]);
  for(const k of [-1,1]){
    const side=group(bike);side.scale.x=k;
    shell(side,snow,[[.26,.32,.026,.098,.24],[.56,.312,.091,.185,.278],[.817,.332,.086,.166,.306],[1.21,.445,.045,.061,.279]]);
    shell(side,carbon,[[.442,.25,.047,.045,.336],[.661,.266,.055,.098,.333],[.97,.355,.036,.068,.355]]);
    for(let i=0;i<4;i++)box(side,steel,.387,.25+i*.019,.639+i*.071,.026,.103,.015).rotation.x=-.43;
    tube(side,black,[.018,.484,1.289],[.293,.509,1.25],.04,.034);
    tube(side,led,[.025,.487,1.322],[.284,.51,1.28],.025,.023);
    tube(side,hot,[.027,.496,1.342],[.261,.516,1.301],.008);
    halo(side,.167,.51,1.36,.35,0xff0f14,.65);
    for(let i=0;i<3;i++)tube(side,alloy,[.29,.14,.336+i*.107],[.331,-.14,.55+i*.108],.058,.041);
    tube(side,gold,[.3,.086,.388],[.372,-.075,.692],.043,.023);
    box(side,steel,.32,-.074,.11,.248,.053,.092);
    tube(side,gold,[.188,.457,-.866],[.269,.719,-.779],.037);
    tube(side,steel,[.06,.616,-.814],[.387,.738,-.665],.027);
    tube(side,black,[.366,.746,-.666],[.531,.746,-.668],.032);
    shell(side,red,[[-.868,.763,.09,.029,.402],[-.789,.77,.143,.067,.428],[-.694,.727,.037,.055,.536]]);
    shell(side,carbon,[[-1.47,.298,.095,.095,.136],[-1.24,.238,.116,.189,.272],[-.82,.184,.098,.144,.303],[-.446,.137,.058,.049,.262]]);
    shell(side,snow,[[-1.485,.33,.063,.058,.15],[-1.256,.352,.148,.121,.269],[-.964,.311,.11,.167,.332],[-.45,.221,.075,.082,.29]]);
    shell(side,red,[[-1.357,.296,.085,.059,.274],[-1.142,.26,.064,.106,.393],[-.81,.265,.036,.091,.409],[-.45,.23,.023,.039,.354]]);
    for(const z of [-.939,.629]){
      const front=z<0;
      tube(side,steel,[.186,.096,z-.06],[.483,-.035,z],.091);
      shell(side,carbon,[[z-.358,.077,.022,.033,.364],[z-.109,.073,.119,.135,.465],[z+.136,.062,.141,.111,.485],[z+.306,.085,.057,.071,.522]]);
      shell(side,front?red:snow,[[z-.335,.117,.046,.026,.381],[z-.063,.145,.13,.068,.489],[z+.165,.122,.13,.056,.495],[z+.365,.16,.031,.029,.543]]);
      const jet=nozzle(side,.49,.016,z+.026,.47);jets.push({jet,k,front});
      box(side,front?ice:led,.513,.094,z+.294,.112,.027,.016);
      box(side,red,.625,.118,z+.016,.019,.048,.177);
    }
  }
  // Number panel and pinstripes sit on the sloping upper cowl.
  const c=document.createElement('canvas');c.width=512;c.height=512;
  const g=c.getContext('2d');
  g.fillStyle='#19202f';g.font='italic 900 265px Arial';g.textAlign='center';g.fillText('01',256,348);
  g.fillStyle='#d31a2b';g.fillRect(93,397,310,18);g.fillStyle='#1a1d26';g.fillRect(88,426,310,7);
  const num=shape(bike,new T.PlaneGeometry(.302,.351),new T.MeshBasicMaterial({map:new T.CanvasTexture(c),transparent:true,depthWrite:false}),0,.698,.929);
  num.rotation.x=-1.464;num.material.map.anisotropy=8;
  for(let side of [-1,1]){
    tube(bike,black,[side*.195,.702,.722],[side*.196,.66,1.109],.009);
    tube(bike,red,[side*.148,.713,.722],[side*.148,.668,1.109],.009);
    tube(bike,steel,[side*.28,.381,.403],[side*.368,.455,.698],.014);
    for(let j=0;j<3;j++)oval(bike,black,side*.373,.316,.5+j*.066,.009,.012,.012);
    tube(bike,silver,[side*.34,.683,-.743],[side*.433,.823,-.87],.012);
    oval(bike,carbon,side*.474,.846,-.882,.104,.061,.031);
    oval(bike,glass,side*.474,.847,-.863,.093,.053,.021);
  }
  const pose=rider(bike);
  const axis=V(0,0,1),exhaust=V();
  function lighting({sunAxis,climate}){
    const {x:gold,y:night,z:rain,w:snow}=climate.value;
    sun.position.copy(sunAxis.value).multiplyScalar(12);
    sun.color.setRGB(1,.905-.39*gold,.723-.45*gold);
    sun.intensity=2.55*(1-.79*night)*(1-.8*(rain+snow));
    sky.intensity=1.54*(1-.49*night+.36*snow);
    rim.intensity=1.86*(1-.50*night-.33*rain);
  }
  return {scene,bike,lighting,update(time,flight,first,riderState){
    const {power,bank,bankRate,forwardG,main:reaction}=flight;
    env.position.copy(bike.localToWorld(V(0,.15,1.69)));
    env.intensity=.2+power*.53;
    // Nozzles point opposite the actual reaction forces in the rigid body.
    exhaust.set(-reaction.x,-reaction.y,Math.max(150,-reaction.z)).normalize();
    main.p.quaternion.setFromUnitVectors(axis,exhaust);
    main.animate(time,power);
    for(let i=0;i<jets.length;i++){
      const {jet,k}=jets[i],force=flight.jets[i].force;
      // The left pair is parented to a mirrored fairing.
      exhaust.set(-k*force.x,-Math.max(85,force.y),-force.z).normalize();
      jet.p.quaternion.setFromUnitVectors(axis,exhaust);
      jet.animate(time,clamp(force.length()/4100));
    }
    pose(bank+bankRate*.12,clamp(.06*power-.036*forwardG+.022*(flight.load-1),-.062,.13),first,riderState);
  }};
}

// Shared construction primitives for the airframes facing -Z.
export {group,shape,box,oval,tube,radial,shell,halo};
