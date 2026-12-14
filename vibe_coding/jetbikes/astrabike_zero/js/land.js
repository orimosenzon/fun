import {contactLight} from './shadows.js';
import * as T from '../lib/three.module.min.js';

export const clamp=(x,l=0,h=1)=>Math.max(l,Math.min(h,x));
export const mix=(a,b,t)=>a+(b-a)*t;
export function random(seed) {
  return ()=> ((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296);
}
export async function loadLand() {
  const url='assets/', loader=new T.TextureLoader(), textures={};
  async function get(file) {
    const data=await fetch(url+file);
    if(!data.ok) throw new Error(file+' '+data.status);
    return file.endsWith('.json')?data.json():data.arrayBuffer();
  }
  const [height,trees,village]=await Promise.all([get('relief.bin'),get('stands.bin'),get('village.json'),
    ...['alps.png','trees.png','summer.jpg','surface.png','rock.jpg','grass.jpg','gravel.jpg'].map(async name=>{
      const tex=await loader.loadAsync(url+name), key=name.split('.')[0];
      if(['rock','grass','gravel'].includes(key)) tex.wrapS=tex.wrapT=T.RepeatWrapping;
      if(['surface','summer'].includes(key)) tex.flipY=false;
      if(key==='summer') tex.anisotropy=4;
      textures[key]={value:tex};
    })]);
  const map=new Uint16Array(height);
  function ground(x,z){
    const i=clamp(x/3+1024,0,2047.999), j=clamp(z/3+1024,0,2047.999), a=i|0, b=j|0, id=a+b*2049;
    return mix(mix(map[id],map[id+1],i-a),mix(map[id+2049],map[id+2050],i-a),j-b)/24-48;
  }
  const u={...textures, flash:{value:new T.Vector4(0,0,0,0)}, time:{value:0},mirror:{value:0}};
  const ink=new Uint8Array(map.length);
  const elevation=new T.DataTexture(new Float32Array(map.length),2049,2049,T.RedFormat,T.FloatType);
  const cover=new T.DataTexture(ink,2049,2049,T.RedFormat);
  u.elevation={value:elevation};u.cover={value:cover};u.customMode={value:0};
  function upload(){
    const dst=elevation.image.data;
    for(let i=0;i<map.length;i++)dst[i]=map[i]/24-48;
    cover.needsUpdate=elevation.needsUpdate=true;
  }
  upload();
  return {ground,map,ink,upload,trees:new Float32Array(trees),village,u};
}
export const haze=`
varying vec3 wp;
uniform float time,mirror;
vec3 air(vec3 c) {
  vec3 v=wp-cameraPosition;
  float d=length(v);
  float f=1.-exp(-pow(d*.00040,1.52));
  vec3 h=mix(vec3(.39,.59,.77),vec3(.77,.87,.97),.25+.6*max(0.,dot(normalize(v),normalize(vec3(-.81,.96,.39)))));
  return mix(c,h,f*.89);
}`;
const basicVS=`varying vec3 wp;
void main(){ wp=(modelMatrix*vec4(position,1.)).xyz; gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.); }`;
export function landscape(scene,land,low) {
  const {u,map}=land;
  const sky=new T.Mesh(new T.SphereGeometry(9600,48,24),new T.ShaderMaterial({
    uniforms:u,depthWrite:false,side:T.BackSide,
    vertexShader:`varying vec3 dir;void main(){dir=position;gl_Position=projectionMatrix*vec4(mat3(viewMatrix)*dir,1.);}`,
    fragmentShader:`varying vec3 dir;uniform sampler2D alps;
    void main(){
      vec3 d=normalize(dir);
      float phi=atan(d.x,-d.z)/6.2831853;
      // Mirror around the far side ridgelines and soften the field-of-view seam.
      float s=fract(phi*2.+.215+.019*sin(phi*6.283185)+.08*(1.-cos(phi*6.283185)));
      float x=1.-abs(2.*s-1.);
      float el=asin(d.y);
      float y=.163+el*2.59+abs(cameraPosition.y)*.00011;
      vec3 c=texture2D(alps,vec2(x,clamp(y,.001,.999))).rgb;
      c=mix(c,vec3(.55,.72,.85),.42*(1.-smoothstep(-.02,.43,y)));
      c=mix(c,vec3(.56,.70,.83),1.-smoothstep(.0,.19,y));
      c=mix(c,vec3(.073,.36,.705),smoothstep(.83,1.,y));
      c=mix(c,vec3(.04,.215,.48),smoothstep(1.,2.6,y));
      vec3 sun=normalize(vec3(-.81,.96,.39));
      float p=max(0.,dot(d,sun));
      gl_FragColor=vec4(c+vec3(1.,.86,.66)*(.23*pow(p,12.)+.52*pow(p,210.)+pow(p,6800.)),1.);
    }`}));
  sky.frustumCulled=false;sky.renderOrder=-5;scene.add(sky);

  const terrainMat=new T.ShaderMaterial({
    uniforms:u,
    vertexShader:`uniform sampler2D elevation;
    varying vec3 wp;
    void main(){
      wp=(modelMatrix*vec4(position,1.)).xyz;
      wp.y+=texture2D(elevation,wp.xz/6147.+.5).r;
      gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.);
    }`,
    fragmentShader:haze+contactLight+`
    uniform vec4 flash;
    uniform sampler2D summer,surface,grass,rock,gravel,cover;
    void main(){
      if(wp.y<-.06)discard;
      vec2 uv=wp.xz/6147.+.5;
      vec3 c=texture2D(summer,uv).rgb;
      float ink=floor(texture2D(cover,uv).r*255.+.5);
      if(mirror>.5&&ink<.5){gl_FragColor=vec4(air(c),1.);return;}
      vec3 mask=texture2D(surface,uv).rgb;
      vec3 n=abs(normalize(cross(dFdx(wp),dFdy(wp))));
      float dist=distance(cameraPosition,wp);
      vec2 q=wp.xz+wp.y*vec2(.4,.23);
      float grain=texture2D(grass,q*.085).g*1.88;
      float clump=texture2D(grass,q*.018).r*1.95;
      float path=texture2D(gravel,q*.15).r;
      float g=mix(grain*.49+clump*.42+.107,path+.54,mask.b);
      vec2 cliff=vec2(wp.z+wp.x*.65,wp.y+wp.x*.21-wp.z*.13);
      float a=texture2D(rock,cliff*.0048).r;
      float slabs=texture2D(rock,cliff*vec2(.009,.021)+.07*a).r;
      float grit=texture2D(gravel,cliff*.108).r;
      float b=texture2D(rock,cliff*.033).r;
      float turf=mix(g,clamp(a*1.45+slabs*1.97+b*1.3+grit*.51-1.53,.46,1.55),mask.g);
      float cracks=smoothstep(.02,.31,a+slabs*.61-.46);
      c*=mix(.97, .65+.39*cracks,mask.g);
      c*=mix(1.,.76+.48*path,1.-smoothstep(5.,120.,dist));
      c*=mix(turf,1.,smoothstep(400.,2200.,dist));
      c*=mix(.94,1.04,n.y);
      // Re-light edited ground from the new geometry. Its original colour
      // atlas may contain lake beds, forests or mountain shadows that moved.
      if(ink>.5){
        vec3 N=normalize(cross(dFdx(wp),dFdy(wp)));
        if(N.y<0.)N=-N;
        float cliff=smoothstep(.18,.59,1.-N.y+.18*(b-.5));
        float snow=smoothstep(520.,775.,wp.y+135.*(a-.5))*(1.-cliff*.72);
        float beach=1.-smoothstep(0.,4.,wp.y);
        vec3 meadow=mix(vec3(.225,.406,.135),vec3(.68,.78,.36),smoothstep(.24,.71,clump*.54+.18*(a-.5)));
        meadow*=mix(.82,1.17,grain*.5);
        vec3 stone=vec3(.51,.52,.53)*clamp(.29+.53*a+.62*b+.47*slabs,.55,1.41);
        vec3 ice=vec3(.86,.92,.97)*(.86+.29*b);
        vec3 sand=vec3(.87,.8,.62)*(.75+.5*path);
        c=mix(mix(mix(meadow,stone,cliff),ice,snow),sand,beach);
        if(ink==2.)c=meadow;
        if(ink==3.)c=stone;
        if(ink==4.)c=ice;
        if(ink==5.)c=vec3(.69,.57,.44)*(.67+.68*path);
        if(ink==6.)c=sand;
        float sun=dot(N,normalize(vec3(-.81,.96,.39)));
        c*=vec3(.49,.56,.65)+max(0.,sun)*vec3(.79,.67,.53);
        if(mirror>.5){gl_FragColor=vec4(air(c),1.);return;}
      }
      c*=vec3(1.)-vec3(.48,.41,.27)*shade(wp,.00014);
      c+=vec3(1.,.47,.1)*flash.w*exp(-length(wp-flash.xyz)*.058);
      gl_FragColor=vec4(air(c),1.);
    }`
  });
  // Adjacent patches share samples. Short skirts hide the difference between LODs.
  function patch(n){
    const pos=[],idx=[],geo=new T.BufferGeometry();
    for(let j=-1;j<=n+1;j++)for(let i=-1;i<=n+1;i++){
      pos.push((clamp(i/n)-.5)*384,(i<0||j<0||i>n||j>n)?-680/n:0,(clamp(j/n)-.5)*384);
      let k=pos.length/3-1;
      if(i>=0&&j>=0)idx.push(k-n-4,k-1,k,k,k-n-3,k-n-4);
    }
    geo.setAttribute('position',new T.Float32BufferAttribute(pos,3));geo.setIndex(idx);
    geo.boundingSphere=new T.Sphere(new T.Vector3(0,715,0),900);
    return geo;
  }
  const levels=[128,64,32,16,8].map(patch), tiles=[];
  for(let i=-8;i<8;i++)for(let j=-8;j<8;j++){
    const tile=new T.Mesh(levels[4],terrainMat);
    tile.position.set((i+.5)*384,0,(j+.5)*384);
    scene.add(tile);tiles.push(tile);
  }
  // Continue beyond the navigable basin so even a high dive shows layered ridges.
  const mountainMat=new T.ShaderMaterial({
    uniforms:u,side:T.DoubleSide,
    vertexShader:basicVS,
    fragmentShader:haze+`uniform sampler2D rock;
    void main(){
      vec3 n=normalize(cross(dFdx(wp),dFdy(wp)));
      float q=texture2D(rock,wp.xz*.002).r;
      float l=dot(n,normalize(vec3(-.8,.96,.39)));
      vec3 b=mix(vec3(.21,.35,.34),vec3(.92,.94,1.),smoothstep(400.,1240.,wp.y+q*360.));
      vec3 c=b*(.71+.39*l)*(q+.48);
      gl_FragColor=vec4(mix(air(c),vec3(.56,.70,.83),smoothstep(4710.,6950.,length(wp.xz))),1.);
    }`
  });
  for(let k=0;k<4;k++){
    const grid=new T.PlaneGeometry(1,1,160,60);
    const attr=grid.attributes.position;
    for(let i=0;i<attr.count;i++){
      const t=attr.getY(i)+.5, r=3072+t*3710, a=attr.getX(i)*r*2, sign=k<2?1:-1;
      const x=k%2?r*sign:a,z=k%2?a:r*sign;
      const mirror=q=>Math.abs(Math.abs(q)-3072)-3072;
      const h=land.ground(mirror(x)*-Math.sign(x),mirror(z)*-Math.sign(z));
      const belt=420+Math.sin(.0033*x+.007*z)*105+Math.cos(.0051*z-.0047*x)*76;
      const pass=clamp((Math.abs(x)-1720)/1560);
      const y=mix(h-40,(.25+.39*pass)*Math.max(h,0)+(.28+.65*pass)*belt+64*Math.sin(x*.00184+z*.00157),clamp(t*5));
      attr.setXYZ(i,x,y,z);
    }
    scene.add(new T.Mesh(grid,mountainMat));
  }
  const woods=new T.Group();scene.add(woods);
  let canopy=forest(woods,land,low);
  function update(cam){
    for(const tile of tiles){
      const d=Math.hypot(cam.position.x-tile.position.x,cam.position.z-tile.position.z);
      tile.geometry=levels[low?(d<335?1:d<805?2:d<1550?3:4):(d<395?0:d<940?1:d<1780?2:d<2650?3:4)];
    }
    canopy(cam);
  }
  update.replant=()=>{
    disposeGroup(woods);
    canopy=forest(woods,land,low);
  };
  return update;
}
export function disposeGroup(group){
  const mats=new Set();
  group.traverse(o=>{if(o.geometry)o.geometry.dispose();if(o.material)mats.add(o.material)});
  for(const m of mats)m.dispose();
  group.clear();
}
function forest(scene,{u,trees,ground},low) {

  const sites=[],attrs=[],rand=random(7834);
  for(let i=0;i<trees.length;i+=5) {
    let x=trees[i],z=trees[i+1],h=trees[i+2],k=trees[i+3],y=ground(x,z);
    if(y<.5) continue;
    sites.push(x,y-.065*h,z,h*1.065);
    attrs.push(k,trees[i+4],.29+rand()*.195,rand());
  }

  const mat=new T.ShaderMaterial({uniforms:u,side:T.DoubleSide,
    vertexShader:`attribute vec4 site,params;
    varying vec3 wp; varying vec2 st; varying vec3 tint;
    uniform float time;
    void main(){
      vec3 v=cameraPosition-site.xyz;
      vec3 right=normalize(vec3(v.z,0.,-v.x));
      vec3 up=normalize(mix(vec3(0.,1.,0.),normalize(cross(normalize(v),right)),smoothstep(.38,.995,abs(normalize(v).y))*.83));
      wp=site.xyz+site.w*(right*(uv.x-.5)*params.z+up*uv.y);
      wp.x+=.1*sin(time*1.7+site.z)*uv.y*uv.y;
      st=vec2((params.x+.04+.92*uv.x)*.25,uv.y*.998+.001);
      if(params.x==0.)st.x+=.007;
      if(params.x==1.)st.x+=.009;
      tint=mix(vec3(.96,1.,1.05),vec3(.78,.84,.86),step(1.5,params.x))*params.y*(.69+.36*uv.y);
      gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.);
    }`,
    fragmentShader:haze+`uniform sampler2D trees;varying vec2 st; varying vec3 tint;
    void main(){
      vec4 c=texture2D(trees,st,-.55);
      if(c.a<.38)discard;
      gl_FragColor=vec4(air(c.rgb*tint+vec3(.007,.045,.055)),1.);
    }`});
  // Split the stands into groves so back-facing parts of the valley can be culled.
  const cells=new Map();
  for(let i=0;i<sites.length;i+=4){
    const x=Math.floor(sites[i]/384), z=Math.floor(sites[i+2]/384), id=x+z*32;
    if(!cells.has(id))cells.set(id,{x,z,points:[],attrs:[]});
    const a=cells.get(id);
    a.points.push(...sites.slice(i,i+4));a.attrs.push(...attrs.slice(i,i+4));
  }
  const groves=[];
  for(const {x,z,points,attrs} of cells.values()){
    const g=new T.InstancedBufferGeometry().copy(new T.PlaneGeometry(1,1));
    g.setAttribute('site',new T.InstancedBufferAttribute(new Float32Array(points),4));
    g.setAttribute('params',new T.InstancedBufferAttribute(new Float32Array(attrs),4));
    g.instanceCount=points.length/4;
    const center=new T.Vector3((x+.5)*384,225,(z+.5)*384);
    g.boundingSphere=new T.Sphere(center,462);
    const mesh=new T.Mesh(g,mat);mesh.layers.enable(1);scene.add(mesh);
    groves.push({mesh,center,count:g.instanceCount});
  }
  return (cam)=>{
    if(low)for(const {mesh,center,count} of groves){
      let d=center.distanceTo(cam.position);
      mesh.geometry.instanceCount=Math.floor(count*clamp(1.39-d*.00077,.18,1));
    }
  };
}
export function lake(renderer,scene,land,low){
  const {u}=land;
  const reflected=new T.PerspectiveCamera(), transform=new T.Matrix4();
  const tex=new T.WebGLRenderTarget(720,400);
  u.jetPos={value:new T.Vector4()};
  u.jetFlow={value:new T.Vector2()};
  u.rings={value:Array.from({length:5},()=>new T.Vector4(0,0,0,0))};
  // Nonuniform grid follows the eye. The central cells are small enough to
  // see the silhouette of passing crests from the saddle at lake level.
  const n=low?112:224;
  const grid=new T.PlaneGeometry(2,2,n,n).rotateX(-Math.PI/2);
  const swell=`
    uniform float time;
    vec3 wave(vec2 p,vec2 k,float height,float phase){
      float a=dot(k,p)-time*sqrt(9.81*length(k))+phase;
      return height*vec3(k*cos(a),sin(a));
    }
    vec3 swell(vec2 p){
      return wave(p,vec2(.34,.58),.095,1.8)+wave(p,vec2(-.15,.93),.061,2.3)
        +wave(p,vec2(-1.04,.49),.047,.6)+wave(p,vec2(.23,1.77),.032,1.);
    }`;
  const water=new T.Mesh(grid,
    new T.ShaderMaterial({uniforms:{...u,waterMirror:{value:tex.texture},transform:{value:transform}},
    vertexShader:swell+`
      varying vec3 wp;
      uniform sampler2D surface,cover,elevation;
      void main(){
        vec2 q=position.xz;
        vec2 p=cameraPosition.xz+q*(61.+6000.*pow(abs(q),vec2(3.)));
        vec2 uv=p/6147.+.5;
        float depth=texture2D(cover,uv).r>0.?-texture2D(elevation,uv).r:32.-texture2D(surface,uv).r*63.75;
        float h=swell(p).z*(1.-smoothstep(50.,260.,length(p-cameraPosition.xz)));
        wp=vec3(p.x,h*smoothstep(-.15,2.,depth),p.y);
        gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.);
      }`,
    fragmentShader:haze+contactLight+swell.replace('uniform float time;','')+`
    uniform sampler2D surface,waterMirror,grass,cover,elevation;
    uniform float customMode;
    uniform mat4 transform;
    uniform vec4 jetPos,rings[5],flash;
    uniform vec2 jetFlow;
    void main(){
      vec3 eye=cameraPosition-wp;
      float d=length(eye);eye/=d;
      vec2 p=wp.xz;
      vec2 uv=p/6147.+.5;
      float shore=texture2D(cover,uv).r>0.?texture2D(elevation,uv).r:texture2D(surface,uv).r*63.75-32.;
      float t=time;
      float current=(1.-customMode)*smoothstep(360.,550.,p.y)*(1.-smoothstep(1150.,1390.,p.y));
      vec2 flow=vec2(.42,.36+current*2.8);
      vec2 st=p+flow*t;
      float a=texture2D(grass,st*vec2(.021,.073)).g;
      float b=texture2D(grass,(p.yx+vec2(-.49,.16)*t)*vec2(.053,.114)).r;
      float l=texture2D(grass,(p+vec2(.7,.12)*t)*.0046).r;
      float footprint=max(length(dFdx(p)),length(dFdy(p)));
      float resolve=1.-smoothstep(.6,5.6,footprint);
      vec3 sw=swell(p+vec2(3.*l+1.5*b,2.*a))*(.38+.62*resolve);
      sw+=(wave(p,vec2(.091,.15),.135,l*13.)+wave(p,vec2(-.152,.114),.124,a*14.))*(1.-resolve);
      float detail=1.-smoothstep(90.,780.,d);
      vec2 slope=sw.xy*(.56+.44*detail)+vec2(a-.43,b-.41)*(.27+.53*detail);
      slope+=detail*resolve*(wave(p,vec2(1.31,4.71),.009,a*6.).xy+wave(p,vec2(-3.95,2.63),.011,b*6.).xy);
      float foam=smoothstep(-.86,.12,shore+.24*sin(shore*7.+t*2.4)+sw.z+1.5*a-.66);
      float rapids=current*smoothstep(.42,.67,a+.16*resolve*sin(st.y*3.+a*17.+st.x));
      foam+=rapids*.6;
      slope+=current*vec2(a-.43,b-.41)*.62;
      // Continuous radial waves and broken foam at waterfall plunge pools.
      float pool=min(length(p-vec2(-276.,208.)),min(length(p-vec2(285.,1660.)),length(p-vec2(-440.,-845.))));
      float churn=(1.-customMode)*(1.-smoothstep(7.,54.,pool));
      float crest=sin(pool*1.37-t*5.1+a*6.);
      foam+=churn*(.62+.42*crest+1.9*(a-.39));
      slope+=churn*vec2(crest*.16,b-.38);
      // Prop wash and the two diverging arms of a moving wake.
      vec2 q=p-jetPos.xy;
      float radius=length(q);
      float wash=1.-smoothstep(2.,12.,jetPos.z);
      float aft=-dot(jetFlow,q);
      float lateral=abs(dot(jetFlow,vec2(q.y,-q.x)));
      float wake=wash*smoothstep(2.,15.,jetPos.w)*smoothstep(0.,4.,aft)*(1.-smoothstep(12.,78.,aft))
        *(1.-smoothstep(.3,2.4+aft*.09,abs(lateral-1.5-aft*.28+sw.z*3.)));
      float push=wash*(1.-smoothstep(1.1,9.,radius));
      float ring=sin(5.6*radius-t*12.+4.*a);
      slope+=q/max(.2,radius)*push*ring*.28+wake*vec2(b-.4,a-.4);
      foam+=push*(.72+.36*ring)+wake*(.77+.32*sin(3.*aft-9.*t));
      for(int i=0;i<5;i++){
        vec4 hit=rings[i];
        if(hit.w<=0.)continue;
        vec2 dv=p-hit.xy;
        float r=length(dv);
        float front=r-hit.z*(12.+8.*hit.w);
        float amp=(1.-smoothstep(1.,5.,hit.z))*(1.-smoothstep(0.,5.+4.*hit.z,abs(front)));
        float pulse=cos(front*1.26+.006*front*front);
        slope+=dv/max(.1,r)*amp*pulse*.44;
        foam+=amp*(.36+.56*pulse);
      }
      vec3 n=normalize(vec3(-slope.x,1.,-slope.y));
      vec4 proj=transform*vec4(wp,1.);
      vec2 distort=slope*vec2(.073,.15)*(.49+detail*.53);
      vec3 r=texture2D(waterMirror,clamp(proj.xy/proj.w*.5+.5+distort,.002,.998)).rgb;
      float fres=.095+.77*pow(1.-clamp(dot(eye,n),0.,1.),3.4);
      vec3 hue=mix(vec3(.008,.38,.49),vec3(.18,.69,.63),smoothstep(-12.,1.,shore+l*4.));
      hue+=vec3(.02,.13,.14)*(l*.8+a*.35+b*.45-.45+sw.z*.56);
      vec3 col=mix(hue,r*vec3(.86,1.,1.025),fres);
      vec3 sun=normalize(vec3(-.81,.96,.39));
      float spec=max(0.,dot(reflect(-eye,n),sun));
      col+=vec3(1.,.94,.81)*(pow(spec,280.)*2.35+pow(spec,18.)*.24);
      col+=vec3(.45,.82,1.)*dot(n.xz,sun.xz)*.38;
      col=mix(col,vec3(.88,.98,1.),clamp(foam*(.56+a*.59),0.,.93));
      col+=vec3(1.,.57,.12)*flash.w*exp(-length(wp-flash.xyz)*.046);
      gl_FragColor=vec4(air(col*(1.-.34*shade(wp,.00014))),1.);
    }`}));
  water.frustumCulled=false;
  water.renderOrder=1;
  scene.add(water);
  const dir=new T.Vector3(),size=new T.Vector2();
  return function reflect(cam){
    renderer.getDrawingBufferSize(size);
    const w=Math.min(low?416:980,Math.floor(size.x*.62)),h=Math.min(low?380:750,Math.floor(size.y*.62));
    if(tex.width!==w||tex.height!==h)tex.setSize(w,h);
    reflected.projectionMatrix.copy(cam.projectionMatrix);
    reflected.position.copy(cam.position);reflected.position.y*=-1;
    cam.getWorldDirection(dir);dir.y*=-1;
    reflected.up.set(0,1,0).applyQuaternion(cam.quaternion);reflected.up.y*=-1;
    reflected.lookAt(dir.add(reflected.position));
    reflected.updateMatrixWorld();
    transform.multiplyMatrices(reflected.projectionMatrix,reflected.matrixWorldInverse);
    water.visible=false;u.mirror.value=1;
    renderer.setRenderTarget(tex);renderer.render(scene,reflected);renderer.setRenderTarget(null);
    water.visible=true;u.mirror.value=0;
  };
}
