// ASTRA R · hand-built from the three-quarter rear view in assets/astra.jpg.
// Local +X is the rider's right, -Z is forward. This is a visual rig only.
import * as T from '../../lib/three.module.min.js';
import {group,shape,box,oval,tube,radial,shell,halo} from '../alps/bike.js';
import {clamp} from '../alps/land.js';

const PI=Math.PI,vec=(...a)=>new T.Vector3(...a);
const physical=(color,metalness,roughness,opts)=>new T.MeshStandardMaterial({color,metalness,roughness,...opts});
const steel=physical(0xb2bdc9,.77,.24),pearl=physical(0xd4dbe1,.66,.21),
  chrome=physical(0xf4faff,.95,.15),titanium=physical(0x777780,.81,.27),
  dark=physical(0x252836,.64,.33),navy=physical(0x11376e,.67,.23),
  azure=physical(0x1859ae,.57,.23),orange=physical(0xf57319,.44,.24),
  gold=physical(0xc07c36,.78,.29),carbon=physical(0x11151e,.18,.48),
  rubber=physical(0x0a0d14,.06,.62),leather=physical(0x222733,.14,.52),
  fabric=physical(0x353b44,.12,.59),tape=physical(0x989fa8,.34,.38),
  ceramic=physical(0x40495d,.63,.26),windowMat=physical(0x263a50,.38,.12,{transparent:true,opacity:.64,side:T.DoubleSide,depthWrite:false}),
  visor=physical(0x151e2a,.72,.085),red=new T.MeshBasicMaterial({color:0xff260f}),
  white=new T.MeshBasicMaterial({color:0xc8eeff});

// A neutral, high dynamic range light probe for polished aluminium and glass.
// Broad reflected lights on top, a narrow sunset band underneath the machine.
let studio;
export function studioMap(){
  if(studio)return studio;
  const w=512,h=256,data=new Float32Array(w*h*4);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const a=x/w*2*PI,v=y/h,t=Math.abs(v-.5),i=(y*w+x)*4;
    const sky=v>.5?.4+1.18*Math.exp(-t*6):.07+.2*Math.sin(6*a)**2;
    const strips=(v>.74&&v<.85&&Math.cos(4*a)>.12?3.6:0)
        +(v>.49&&v<.71&&Math.sin(7*a)>.86?2.3:0)
        +(v>.355&&v<.39&&Math.sin(3*a)>.1?1.25:0);
    const warm=1.28*Math.exp(-((v-.42)**2)*2150)*Math.max(0,Math.sin(3*a));
    data[i]=sky*.76+strips+warm;
    data[i+1]=sky*.88+strips+warm*.52;
    data[i+2]=sky*1.13+strips+warm*.18;data[i+3]=1;
  }
  studio=new T.DataTexture(data,w,h,T.RGBAFormat,T.FloatType);
  studio.mapping=T.EquirectangularReflectionMapping;
  studio.needsUpdate=true;
  return studio;
}

// Outlines on one flank use (longitudinal, height) pairs. The beveled shoulders
// catch glancing light, especially around the triangular radiator openings.
function panel(parent,mat,x,points,thickness=.014,bevel=.009){
  const path=new T.Shape(points.map(([z,y])=>new T.Vector2(-z,y)));
  path.closePath();
  const g=new T.ExtrudeGeometry(path,{depth:thickness,bevelEnabled:true,bevelSegments:3,
    bevelSize:bevel,bevelThickness:bevel,steps:1});
  g.rotateY(PI/2);
  if(thickness>.02){
    g.computeBoundingBox();
    const bounds=g.boundingBox,attr=g.attributes.position,normal=g.attributes.normal;
    const dy=Math.max(.01,bounds.max.y-bounds.min.y),dz=Math.max(.01,bounds.max.z-bounds.min.z);
    for(let i=0;i<attr.count;i++){
      const v=(attr.getY(i)-bounds.min.y)/dy-.5,u=(attr.getZ(i)-bounds.min.z)/dz-.5;
      if(normal.getX(i)>.72){
        const n=vec(1,1.09*v,.52*u).normalize();
        normal.setXYZ(i,n.x,n.y,n.z);
      }
    }
  }
  return shape(parent,g,mat,x,0,0);
}
function line(parent,mat,pts,r){
  const path=new T.CatmullRomCurve3(pts.map(p=>vec(...p)));
  return shape(parent,new T.TubeGeometry(path,Math.max(10,pts.length*4),r,8,false),mat);
}
function stud(p,x,y,z,r=.012){
  tube(p,chrome,[x,y,z],[x+.008,y,z],r,r,14);
  tube(p,dark,[x+.008,y,z],[x+.009,y,z],r*.54,r*.54,6);
}
function badge(p,x,y,z,r){
  tube(p,gold,[x,y,z],[x+.01,y,z],r,r,36);
  tube(p,navy,[x+.01,y,z],[x+.015,y,z],r*.85,r*.85,36);
  panel(p,chrome,x+.016,[[z+r*.52,y-r*.38],[z,y+r*.53],[z-r*.56,y-r*.38],[z,y-.04*r]],.001,.0006);
}

function fairings(b){
  shell(b,carbon,[[-1.21,.07,.113,.04],[-1.01,.085,.263,.17],[-.78,.036,.292,.307],[-.45,-.055,.258,.41],[.03,-.082,.196,.384],[.45,.22,.153,.165],[1.03,.51,.148,.076]]);
  shell(b,steel,[[-.765,.283,.145,.055],[-.67,.32,.235,.127],[-.51,.346,.279,.169],[-.364,.347,.282,.191],[-.244,.324,.264,.184],[-.116,.297,.187,.132],[.066,.259,.119,.061]],.81,40);
  shell(b,rubber,[[-.135,.282,.103,.022],[.04,.259,.168,.059],[.236,.253,.199,.071],[.422,.298,.201,.076],[.59,.41,.191,.059],[.8,.479,.14,.035]]);
  // Underseat heat shield follows the exhaust can up to the rear lens.
  shell(b,dark,[[.34,.202,.15,.079],[.57,.274,.172,.121],[.766,.388,.163,.112],[1.003,.493,.156,.074],[1.231,.561,.133,.023]]);
  radial(b,dark,.826,.923,.157,.169).position.y=.305;
  // Tapered upswept seat cowl, red lens and the blue trailing lip.
  shell(b,navy,[[.354,.216,.147,.067],[.677,.38,.188,.117],[.879,.512,.22,.1],[1.08,.577,.194,.077],[1.253,.634,.148,.061],[1.386,.681,.104,.021]],.64);
  shell(b,pearl,[[.53,.376,.137,.057],[.719,.506,.18,.091],[.976,.595,.201,.073],[1.157,.639,.168,.044],[1.347,.682,.09,.008]]);
  shell(b,red,[[1.218,.592,.107,.021],[1.315,.621,.136,.036],[1.366,.65,.112,.015]]);
  for(const s of [-1,1])for(let i=0;i<3;i++)
    tube(b,orange,[0,.617+.011*i,1.347+i*.011],[s*.091,.635+.011*i,1.337+.011*i],.003);
  halo(b,0,.634,1.36,.32,0xff1d04,.55);
  // Nose, air intake, front lights and transparent curved windscreen.
  shell(b,steel,[[-1.37,.112,.083,.027],[-1.323,.141,.165,.072],[-1.221,.188,.262,.135],[-1.117,.22,.335,.153],[-1.038,.254,.34,.129],[-.94,.235,.302,.064]],.75,36);
  shell(b,navy,[[-1.353,.074,.092,.021],[-1.27,.074,.203,.052],[-1.11,.09,.313,.084],[-.862,.13,.294,.073]]);
  shell(b,carbon,[[-1.22,.259,.198,.032],[-1.096,.333,.247,.065],[-.945,.355,.211,.074],[-.865,.343,.172,.035]]);
  const screen=[],indices=[];
  for(let row=0;row<=12;row++)for(let j=0;j<=24;j++){
    const t=row/12,k=j/12-1,m=screen.length/3;
    screen.push(k*(.253-.041*t),.28+.394*t-k*k*(.08+.194*t),-1.196+.31*t+.165*k*k);
    if(j&&row)indices.push(m-26,m-25,m,m-26,m,m-1);
  }
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.Float32BufferAttribute(screen,3));g.setIndex(indices);g.computeVertexNormals();
  shape(b,g,windowMat);
  line(b,chrome,Array.from({length:13},(_,i)=>{const k=i/6-1;return [k*.212,.674-.274*k*k,-.886+.165*k*k]}),.005);
  for(const k of [-1,1]){
    const p=group(b);p.scale.x=k;
    // Subframe, suspension, metallic exhaust manifold and foot rest.
    line(p,titanium,[[.12,-.255,-.26],[.134,-.365,.036],[.154,-.154,.36],[.11,.252,.69],[.06,.416,.868]],.066);
    line(p,gold,[[.124,-.461,-.48],[.165,-.49,.045],[.139,-.104,.37],[.101,.115,.45]],.033);
    line(p,dark,[[.125,.433,.713],[.204,.081,.286],[.204,-.047,-.101],[.224,.218,-.7]],.043);
    line(p,steel,[[.186,-.211,.04],[.176,.1,-.163],[.174,.302,-.651]],.036);
    tube(p,titanium,[.118,-.26,.045],[.125,.284,.469],.056);
    for(let j=0;j<10;j++)tube(p,j%2?gold:dark,[.124,-.085+j*.021,.181+j*.017],[.124,-.066+j*.021,.197+j*.017],.071);
    tube(p,steel,[.121,-.424,.123],[.357,-.424,.095],.021);
    tube(p,carbon,[.266,-.424,.104],[.348,-.424,.096],.028);
    // Layered round clutch housing and its perimeter fasteners.
    for(const [x,r,m] of [[.125,.209,dark],[.195,.194,rubber],[.221,.167,ceramic],[.249,.135,titanium],[.267,.078,dark],[.273,.071,titanium]])
      tube(p,m,[x-.036,-.227,-.189],[x+.014,-.227,-.189],r,r*.996,40);
    for(let i=0;i<10;i++)stud(p,.227,-.227+.177*Math.sin(i*.6283),-.189+.177*Math.cos(i*.6283),.009);
    panel(p,carbon,.208,[[.408,.24],[.269,.041],[-.027,-.093],[-.432,.069],[-.74,.26],[-.438,.267],[.148,.157]],.031,.016);
    panel(p,steel,.185,[[.305,.224],[.51,.311],[.702,.523],[1.127,.618],[.865,.473],[.691,.31],[.49,.237]],.029,.012);
    line(p,orange,[[.225,.542,.719],[.216,.593,.894],[.183,.637,1.146]],.006);
    badge(p,.273,.371,-.494,.032);
    // The fork rises behind the front cowling and joins the clip-on bars.
    line(p,chrome,[[.147,-.423,.401],[.144,-.245,.519],[.134,-.148,.733],[.119,-.079,.809]],.031);
    tube(p,dark,[.176,-.471,-.969],[.174,.371,-.759],.061);
    tube(p,gold,[.178,-.297,-.926],[.178,.352,-.769],.046);
    tube(p,titanium,[.162,.359,-.781],[.352,.378,-.641],.022);
    tube(p,rubber,[.303,.379,-.658],[.442,.374,-.599],.028);
    line(p,chrome,[[.312,.392,-.695],[.396,.349,-.677],[.46,.348,-.648]],.007);
    // Distinct separate surfaces frame a recessed, finned side intake.
    panel(p,carbon,.226,[[-1.169,.196],[-.888,.163],[-.393,.023],[-.293,-.129],[-.558,-.365],[-.891,-.221]],.041,.012);
    for(let i=0;i<5;i++)tube(p,dark,[.281,-.216,-.599-.036*i],[.281,.053,-.51-.048*i],.011);
    panel(p,navy,.276,[[-1.177,.176],[-.984,.22],[-.683,.157],[-.284,-.005],[-.372,-.122],[-.443,-.083],[-.789,.069]],.039,.014);
    line(p,azure,[[.328,-.04,-.344],[.328,.062,-.559],[.328,.155,-.8]],.007);
    panel(p,pearl,.29,[[-1.266,.094],[-1.059,.177],[-.823,.181],[-.648,.135],[-.836,.092],[-.912,.027],[-.702,-.233],[-.637,-.238],[-.402,-.085],[-.333,-.087],[-.401,-.231],[-.672,-.389],[-.747,-.367],[-1.147,-.062]],.047,.019);
    panel(p,orange,.296,[[-1.26,.076],[-1.18,.039],[-1.132,-.052],[-.862,-.275],[-.782,-.321],[-.881,-.228],[-1.182,.11]],.054,.009);
    panel(p,orange,.281,[[-.408,-.26],[-.644,-.395],[-.723,-.393],[-.675,-.64],[-.6,-.64],[-.537,-.432],[-.429,-.373]],.035,.013);
    panel(p,navy,.208,[[-.654,-.653],[.186,-.64],[.264,-.55],[.013,-.537],[-.174,-.507],[-.375,-.398],[-.505,-.474],[-.46,-.571],[-.594,-.557]],.075,.016);
    panel(p,navy,.351,[[-.977,-.04],[-.913,-.045],[-.894,-.056],[-.981,-.052]],.003,.001);
    line(p,titanium,[[.352,.176,-.984],[.357,.151,-.824],[.351,.102,-.705]],.004);
    line(p,chrome,[[.326,-.261,-.673],[.331,-.226,-.61],[.331,-.143,-.478]],.006);
    // Racing slash motif.
    panel(p,orange,.351,[[-1.068,.017],[-.925,.058],[-.966,.007],[-.916,-.024],[-1.01,-.014],[-1.059,-.048],[-1.023,-.002]],.005,.002);
    for(const [z,y] of [[-.433,-.128],[-.618,-.305],[-.629,.082],[-1.106,.127]])stud(p,.357,y,z);
    shell(p,pearl,[[-1.291,.202,.051,.022,.129],[-1.184,.276,.097,.078,.215],[-1.042,.291,.068,.101,.284],[-.781,.205,.014,.021,.297]]);
    line(p,dark,[[.068,.134,-1.351],[.195,.168,-1.316],[.314,.215,-1.17]],.032);
    line(p,white,[[.075,.137,-1.376],[.197,.168,-1.342],[.299,.211,-1.218]],.012);
  }
  shell(b,navy,[[-.76,-.432,.151,.18],[-.534,-.512,.244,.144],[-.038,-.564,.228,.088],[.258,-.562,.143,.058]]);
  box(b,dark,0,.362,-.842,.298,.123,.065).rotation.x=-.52;
  box(b,visor,0,.371,-.807,.274,.098,.014).rotation.x=-.52;
  for(let i=0;i<11;i++)box(b,i<8?white:orange,-.101+i*.02,.373,-.791,.012,.012+i*.002,.003);
}

// Each gimbal has local exhaust along +Z. The illuminated core and plume
// use the same throttle as the thrust indicator on the HUD.
function engine(parent,x,y,z,main,cold=false){
  const p=group(parent,x,y,z),r=main?.181:.152,length=main?.631:.452;
  radial(p,dark,-.078,length*.88,r*.73,r*.92);
  radial(p,main?titanium:ceramic,.024,.114,r*.8,r*1.025);
  radial(p,steel,.113,length*.699,r*1.02,r*.948);
  radial(p,chrome,.105,.12,r*1.028);
  radial(p,titanium,length*.645,length*.71,r*.99);
  radial(p,carbon,length*.707,length*.76,r*.974,r*.964);
  radial(p,main?dark:titanium,length*.752,length,r*.968,r*.76,true);
  radial(p,chrome,length-.012,length+.003,r*.79,r*.764,true);
  for(let i=0;i<16;i++){
    const petal=group(p);petal.rotation.z=i*PI/8;
    box(petal,main?titanium:dark,0,r*.856,length*.872,.013,.009,length*.219).rotation.x=.205;
    if(i%2===0)oval(petal,dark,0,r*.994,length*.677,.006,.005,.006);
  }
  if(!main){
    for(let i=0;i<4;i++){
      const cover=group(p);cover.rotation.z=i*PI/2;
      const skin=shape(cover,new T.CylinderGeometry(r*1.019,r*1.07,.174,18,1,true,-.698,1.396),i%2?pearl:steel,0,0,.208);
      skin.rotation.x=PI/2;
      box(cover,dark,0,-.162,.18,.036,.008,.066);
      box(cover,orange,0,-.168,.18,.012,.006,.044);
    }
  }
  const heatMask=new T.MeshBasicMaterial({color:0xffa01c});
  const core=new T.MeshBasicMaterial({color:0xfff6d9});
  shape(p,new T.CircleGeometry(r*.753,48),heatMask,0,0,length-.012);
  shape(p,new T.CircleGeometry(r*.487,48),core,0,0,length-.01);
  shape(p,new T.RingGeometry(r*.592,r*.628,48),core,0,0,length-.007);
  shape(p,new T.RingGeometry(r*.71,r*.74,48),core,0,0,length-.006);
  if(main)for(let i=0;i<24;i++){
    const part=group(p);part.rotation.z=i*PI/12;
    box(part,titanium,0,r*.684,length-.008,.006,.02,.006).rotation.z=.39;
  }
  const plume=group(p,0,0,length),fluor=halo(p,0,0,length+.022,main?.77:.47,cold?0x3abaff:0xff8433,.65);
  const fire=new T.ShaderMaterial({
    uniforms:{pulse:{value:0},blue:{value:+cold},throttle:{value:0}},
    vertexShader:`varying vec2 v;void main(){v=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`uniform float pulse,blue,throttle;varying vec2 v;
      void main(){
        // MSAA can extrapolate UVs past the rim. A negative base in pow
        // makes the HDR flame and its bloom invalid at those pixels.
        float fade=clamp(v.y,0.,1.);
        float f=1.-fade;
        float spark=.69+.21*sin(71.*v.x-4.*pulse)+.1*cos(313.*v.x+f*11.+pulse*3.);
        float wave=.88+.12*sin(43.*f-11.*pulse+sin(5.*pulse));
        vec3 col=mix(vec3(1.,.36,.07),vec3(.21,.63,1.),blue);
        col=mix(col,vec3(1.,.9,.63),.7*pow(fade,4.));
        gl_FragColor=vec4(col,throttle*pow(fade,1.47)*spark*wave);
      }`,depthWrite:false,transparent:true,side:T.DoubleSide,blending:T.AdditiveBlending});
  for(const s of [1,.63]){
    const geo=new T.CylinderGeometry(r*.719*s,r*.13,1,32,1,true);
    geo.translate(0,-.5,0);geo.rotateX(-PI/2);
    shape(plume,geo,fire).scale.z=s;
  }
  const axis=vec(0,0,1),dir=vec();
  return (t,power,force,showroom)=>{
    const k=clamp(power);
    if(main)dir.set(-force.x,-force.y+.18*Math.max(250,-force.z),Math.max(250,-force.z)).normalize();
    else dir.set(-force.x,-Math.max(200,force.y),-force.z).normalize();
    if(!main)dir.z+=z>0?.19:-.056;
    p.quaternion.setFromUnitVectors(axis,dir.normalize());
    const heat=clamp(k*8);
    heatMask.color.setRGB(cold?.08:1.1,cold?.44:.176+k*.194,cold?1.4:.038).multiplyScalar(.035+.93*heat);
    core.color.setRGB(cold?.44:1.4,cold?1.25:.69+k*.38,cold?2:.29+k*.38).multiplyScalar(.027+1.23*heat);
    fire.uniforms.pulse.value=t;
    fire.uniforms.throttle.value=heat*(showroom?.42:.91);
    plume.visible=k>.01;
    plume.scale.z=(main?.36+k*2.36:.34+k*1.32)*(.98+.03*Math.sin(t*24))*(showroom?.67:1);
    fluor.material.opacity=heat*(.49+.36*k+.06*Math.sin(t*42));
  };
}

function pilot(parent){
  const rider=group(parent),hips=group(rider),torso=group(hips,0,.058,.015);
  oval(hips,leather,0,-.01,0,.211,.153,.191);
  oval(torso,leather,0,.209,.008,.207,.303,.158);
  oval(torso,fabric,0,.33,.005,.246,.244,.155);
  oval(torso,leather,0,.376,.086,.199,.217,.104);
  oval(torso,carbon,0,.39,.158,.105,.145,.071);
  oval(torso,orange,0,.39,.166,.083,.123,.065);
  oval(torso,dark,0,.407,.17,.092,.128,.066);
  for(let n=0;n<12;n++)oval(torso,n%2?fabric:rubber,0,.022+n*.008,0,.199-n*.0015,.026,.172);
  box(torso,tape,0,.151,.164,.106,.029,.006);
  for(let j=0;j<5;j++)box(torso,dark,(j-2)*.016,.151,.169,.009,.009,.004);
  line(torso,carbon,[[0,.21,.165],[0,.243,.186],[0,.29,.221]],.008);
  for(const k of [-1,1]){
    line(torso,tape,[[k*.129,.119,.133],[k*.136,.255,.159],[k*.161,.386,.152],[k*.205,.486,.044]],.014);
    line(torso,orange,[[k*.12,.136,.139],[k*.123,.251,.165],[k*.151,.394,.162],[k*.213,.486,.052]],.005);
    oval(torso,carbon,k*.194,.429,.007,.099,.122,.128);
    oval(torso,ceramic,k*.209,.471,-.001,.097,.092,.108);
  }
  oval(torso,carbon,0,.549,0,.126,.132,.112);
  const helmet=group(torso,0,.688,-.076);
  oval(helmet,carbon,0,-.057,-.018,.169,.136,.196);
  oval(helmet,ceramic,0,.01,.004,.186,.197,.208);
  oval(helmet,visor,0,.018,-.079,.189,.124,.177);
  shell(helmet,dark,[[-.226,-.096,.043,.042],[-.194,-.102,.103,.06],[-.075,-.119,.164,.045],[.09,-.096,.159,.049],[.184,-.067,.07,.013]]);
  // A continuous dorsal lip, tapering towards the nape.
  shell(helmet,ceramic,[[-.035,.181,.067,.014],[.024,.188,.104,.022],[.081,.178,.121,.024],[.164,.136,.128,.031],[.19,.108,.091,.022]],.83);
  for(const k of [-1,1]){
    oval(helmet,ceramic,k*.167,-.025,.03,.024,.078,.076);
    oval(helmet,titanium,k*.192,-.021,.033,.004,.009,.009);
    line(helmet,titanium,[[k*.06,.184,-.046],[k*.118,.156,.059],[k*.144,.096,.113],[k*.122,-.071,.157]],.005);
    line(helmet,rubber,[[k*.106,-.099,-.17],[k*.156,-.05,-.093],[k*.179,.037,-.006],[k*.154,.106,-.067]],.006);
  }
  for(let i=0;i<3;i++)box(helmet,tape,0,-.007+.02*i,.207,.037-i*.006,.006,.003);
  const up=vec(0,1,0),v=vec();
  // Build articulated sections with their long axis along local Y. Markings,
  // ribbing, cuffs and knee armour travel with the same joints as the leather.
  function bone(material,r,s){
    const part=group(rider);
    tube(part,material,[0,0,0],[0,1,0],r,s,24);
    return part;
  }
  function place(part,a,b){
    part.position.copy(a);
    part.scale.y=v.subVectors(b,a).length();
    part.quaternion.setFromUnitVectors(up,v.normalize());
  }
  const sides=[];
  for(const k of [-1,1]){
    const arm=bone(leather,.1,.078),fore=bone(leather,.082,.061);
    tube(arm,fabric,[0,.1,0],[0,.54,0],.103,.093);
    tube(arm,orange,[0,.28,0],[0,.333,0],.102,.101);
    for(let i=0;i<5;i++)tube(arm,rubber,[0,.759+i*.046,0],[0,.785+i*.046,0],.086,.085);
    tube(fore,carbon,[0,.711,0],[0,.97,0],.072,.068);
    const elbow=oval(rider,leather,0,0,0,.091,.092,.09).position;
    const elbowCap=oval(rider,dark,0,0,0,.034,.071,.07).position;
    const knuckles=group(rider);
    for(let j=0;j<4;j++)oval(knuckles,j===0?dark:leather,k*(.018+j*.015),-.029,.041,.013,.039,.037);
    line(fore,tape,[[k*.068,.22,.036],[k*.067,.427,.019],[k*.057,.682,.025]],.006);
    for(let j=0;j<4;j++)tube(fore,leather,[0,.727+j*.05,0],[0,.751+j*.05,0],.074,.073);
    const hand=oval(rider,carbon,0,0,0,.067,.068,.091).position;
    const hip=oval(rider,leather,0,0,0,.119,.13,.136).position;
    const thigh=bone(leather,.128,.108),calf=bone(leather,.103,.071);
    oval(thigh,leather,0,.41,-.008,.127,.558,.126);
    line(thigh,tape,[[k*.128,.019,0],[k*.124,.24,.032],[k*.11,.82,.024]],.012);
    for(let i=0;i<8;i++)tube(thigh,i%2?rubber:leather,[0,.776+.03*i,0],[0,.802+.03*i,0],.112,.112);
    const knee=oval(rider,carbon,0,0,0,.109,.116,.109).position;
    const pad=oval(rider,dark,0,0,0,.039,.088,.091).position;
    const slider=oval(rider,titanium,0,0,0,.021,.057,.061).position;
    oval(calf,leather,0,.33,.025,.11,.322,.11);
    tube(calf,carbon,[0,.375,0],[0,.975,0],.107,.08);
    tube(calf,titanium,[0,.389,0],[0,.424,0],.108,.106);
    const boot=group(rider),ankle=boot.position;
    oval(boot,leather,0,-.011,-.04,.092,.089,.166);
    oval(boot,rubber,0,-.074,-.055,.097,.035,.177);
    oval(boot,carbon,0,-.043,-.149,.092,.049,.085);
    oval(boot,carbon,k*.066,.011,.001,.035,.082,.079);
    oval(boot,titanium,k*.095,.012,.001,.012,.033,.033);
    oval(boot,dark,k*.104,.012,.001,.009,.022,.022);
    oval(boot,leather,0,.078,-.025,.091,.118,.09);
    oval(boot,tape,k*.078,-.034,-.115,.009,.018,.042);
    line(boot,titanium,[[k*.081,.085,.005],[k*.071,.14,.004],[k*.044,.183,-.014]],.006);
    const shoulder=vec();
    sides.push((a,h,c)=>{
      shoulder.set(.207*k,.434,0).applyQuaternion(torso.quaternion).add(torso.position).add(hips.position);
      elbow.set(k*(.301+.265*h),.509+.552*h+.154*a+.104*c,-.372+.353*h);
      elbowCap.copy(elbow);elbowCap.x+=.071*k;
      hand.set(k*(.366+.53*h),.382+.803*h,-.631+.612*h);
      knuckles.position.copy(hand);
      place(arm,shoulder,elbow);place(fore,elbow,hand);
      hip.set(k*.121,.002,0).add(hips.position);
      knee.set(k*(.248-.04*a+.298*c),.105+.642*a+.713*c,-.189+1.126*a-.045*c);
      pad.copy(knee);pad.x+=k*.083;slider.copy(pad);slider.x+=.03*k;
      ankle.set(k*(.258-.039*a-.162*c+.283*Math.sin(PI*c)),-.34+1.132*a+1.206*c,.134+1.223*a-.839*c);
      boot.rotation.set(-.96*a,0,k*c*.62);
      place(thigh,hip,knee);place(calf,knee,ankle);
    });
  }
  return (hide,f,{figure,extension})=>{
    rider.visible=!hide;if(hide)return;
    const a=figure===1?extension:0,h=figure===2?extension:0,c=figure===3?extension:0;
    const bank=f.bank+.11*f.bankRate,lean=clamp(.04*f.forwardG-.047*f.power,-.11,.08);
    hips.position.set(0,.42+.29*a+.154*c,.286+.202*a);
    torso.rotation.set(-.81+lean-.517*a+.564*h+.093*c,-bank*.113,-bank*.105,'ZXY');
    helmet.rotation.set(.603-lean*.6+.4*a-.41*h,-bank*.39,-bank*.22);
    for(const position of sides)position(a,h,c);
  };
}

export function astraR(){
  const bike=new T.Group();
  fairings(bike);
  const main=engine(bike,0,.291,.742,true),jets=[];
  for(const k of [-1,1]){
    // A braced swingarm carries the rear pair underneath the saddle.
    tube(bike,dark,[.131*k,.137,.313],[.211*k,-.31,.751],.062,.102);
    tube(bike,steel,[.136*k,-.401,.167],[.252*k,-.327,.816],.037,.054);
    tube(bike,titanium,[.073*k,-.285,.796],[.219*k,-.323,.79],.143,.137);
    for(const front of [true,false]){
      const x=k*(front?.249:.329),z=front?-.961:.787;
      tube(bike,dark,[0,-.214,z*.7],[x,-.343,z],.12,.092);
      tube(bike,steel,[.067*k,-.326,z*.636],[x,-.286,z],.049);
      oval(bike,front?navy:dark,x,-.305,z,.146,.102,.15);
    tube(bike,titanium,[x,-.229,z],[x,-.308,z],.141,.169,40);
    tube(bike,chrome,[x,-.295,z],[x,-.308,z],.17,.168,40);
      jets.push(engine(bike,x,-.291,z,false,front));
    }
  }
  shell(bike,carbon,[[.482,-.233,.11,.082],[.715,-.314,.228,.184],[.862,-.35,.215,.163],[.959,-.344,.119,.133]],.66);
  shell(bike,steel,[[.662,-.182,.089,.082],[.753,-.2,.115,.077],[.932,-.258,.112,.056],[.984,-.341,.095,.034]]);
  box(bike,titanium,0,-.342,.99,.148,.143,.029);
  box(bike,rubber,0,-.342,1.011,.118,.118,.019);
  box(bike,red,0,-.364,1.022,.051,.03,.01);
  for(const [y,r,m] of [[-.487,.102,dark],[-.517,.096,chrome],[-.528,.087,navy],[-.533,.073,white]])
    tube(bike,m,[0,y+.031,.805],[0,y,.805],r,r,32);
  halo(bike,0,-.56,.815,.39,0x48c7ff,.8);
  const pose=pilot(bike);
  bike.traverse(m=>{
    if(m.isMesh&&m.material.isMeshStandardMaterial){
      m.castShadow=m.receiveShadow=!m.material.transparent;
      m.material.envMap=studioMap();
      m.material.envMapIntensity=.74;
    }
  });
  return {bike,update(t,f,first,b,showroom=false){
    pose(first,f,b);
    main(t,f.power,f.main,showroom);
    jets.forEach((jet,i)=>{
      const force=f.jets[i].force;
      jet(t,force.length()/3400,force,showroom);
    });
  }};
}
