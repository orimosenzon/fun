import {slopeTexture,displacement,swell,lakeFragment} from './ripples.js';
import {contactLight} from './shadows.js';
import * as T from '../../lib/three.module.min.js';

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
  u.sunAxis={value:new T.Vector3(-.81,.96,.39).normalize()};
  // x warmth of the low sun, y twilight, z rain, w snowfall.
  u.climate={value:new T.Vector4()};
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
// Keep the panorama at noon. As the sun falls, distant peaks and haze
// catch its light while the valley cools. The mirror sees the same sky.
const atmosphere=`
uniform vec3 sunAxis;
uniform vec4 climate;
vec3 daylight(vec3 c,vec3 ray,float path){
  float gold=climate.x,night=climate.y,cloud=climate.z+climate.w;
  float toward=max(0.,dot(ray,sunAxis));
  vec3 clear=c*mix(vec3(1.),vec3(1.16,.924,.755),gold);
  clear+=gold*vec3(.37,.154,.044)*pow(toward,4.)*path;
  clear=mix(clear,clear*vec3(.51,.584,.81)+vec3(.04,.013,.09),night);
  float gray=dot(clear,vec3(.244,.638,.118));
  vec3 damp=mix(clear,vec3(.9,1.,1.1)*gray,.51);
  vec3 fog=mix(vec3(.42,.52,.61),vec3(.793,.85,.902),climate.w)*(1.-.46*night);
  vec3 storm=mix(damp*(.74+.29*climate.w),fog,clamp(path,0.,1.));
  return mix(clear,storm,cloud);
}`;
export const haze=atmosphere+`
varying vec3 wp;
uniform float time,mirror;
vec3 air(vec3 c) {
  vec3 v=wp-cameraPosition;
  float d=length(v);
  float f=1.-exp(-pow(d*.00040,1.52));
  vec3 h=mix(vec3(.39,.59,.77),vec3(.77,.87,.97),.25+.6*max(0.,dot(normalize(v),sunAxis)));
  vec3 ray=normalize(v);
  return daylight(mix(c,h,f*.89),ray,1.-exp(-d*(.00065+climate.z*.00075+climate.w*.0014)));
}`;
const basicVS=`varying vec3 wp;
void main(){ wp=(modelMatrix*vec4(position,1.)).xyz; gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.); }`;
export function landscape(scene,land,low) {
  const {u,map}=land;
  const sky=new T.Mesh(new T.SphereGeometry(9600,48,24),new T.ShaderMaterial({
    uniforms:u,depthWrite:false,side:T.BackSide,
    vertexShader:`varying vec3 dir;void main(){dir=position;gl_Position=projectionMatrix*vec4(mat3(viewMatrix)*dir,1.);}`,
    fragmentShader:atmosphere+`varying vec3 dir;uniform sampler2D alps;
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
      vec3 sun=sunAxis;
      float p=max(0.,dot(d,sun));
      vec3 sunColor=mix(vec3(1.,.86,.66),vec3(1.,.48,.205),climate.x);
      vec3 horizon=mix(vec3(1.,.656,.344),vec3(.91,.38,.34),climate.y);
      float low=exp(-3.7*abs(el-.075));
      c=mix(c,horizon,low*climate.x*(.36+.52*p*p));
      c=daylight(c,d,.94-.27*max(0.,d.y));
      c+=sunColor*(1.-climate.z-climate.w)*(.23*pow(p,12.)+.52*pow(p,210.)+pow(p,6800.));
      gl_FragColor=vec4(c,1.);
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
      if(mirror>.5&&ink<.5&&climate.w<.5){gl_FragColor=vec4(air(c),1.);return;}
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
        float sun=dot(N,sunAxis);
        c*=vec3(.49,.56,.65)+max(0.,sun)*vec3(.79,.67,.53);
        if(mirror>.5){gl_FragColor=vec4(air(c),1.);return;}
      }
      // Snow gathers on gentle slopes. Rain deepens the ground colour.
      float snowCover=climate.w*smoothstep(.38,.91,n.y+.2*(a-.5));
      vec3 powder=vec3(.81,.88,.968)*(.55+.44*n.y+.13*(grain-.75));
      c=mix(c,powder,snowCover*.89);
      c*=1.-climate.z*.13;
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
      float l=dot(n,sunAxis);
      vec3 b=mix(vec3(.21,.35,.34),vec3(.92,.94,1.),smoothstep(400.,1240.,wp.y+q*360.));
      vec3 c=b*(.71+.39*l)*(q+.48);
      vec3 horizon=daylight(vec3(.56,.70,.83),normalize(wp-cameraPosition),.98);
      gl_FragColor=vec4(mix(air(c),horizon,smoothstep(4710.,6950.,length(wp.xz))),1.);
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
      vec3 pine=c.rgb*tint+vec3(.007,.045,.055);
      pine=mix(pine,vec3(.79,.89,.97),climate.w*smoothstep(.07,.41,pine.g)*.85);
      gl_FragColor=vec4(air(pine),1.);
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
  u.windScale={value:1};
  u.slopes={value:slopeTexture(random(5737))};
  u.rings={value:Array.from({length:5},()=>new T.Vector4(0,0,0,0))};
  // Nonuniform grid follows the eye. The central cells are small enough to
  // see the silhouette of passing crests from the saddle at lake level.
  const n=low?112:224;
  const grid=new T.PlaneGeometry(2,2,n,n).rotateX(-Math.PI/2);
  const water=new T.Mesh(grid,
    new T.ShaderMaterial({uniforms:{...u,waterMirror:{value:tex.texture},transform:{value:transform}},
    vertexShader:'uniform float time;'+swell+displacement+`
      varying vec3 wp;
      uniform sampler2D surface,cover,elevation;
      void main(){
        vec2 q=position.xz;
        vec2 p=cameraPosition.xz+q*(61.+6000.*pow(abs(q),vec2(3.)));
        vec2 uv=p/6147.+.5;
        float depth=texture2D(cover,uv).r>0.?-texture2D(elevation,uv).r:32.-texture2D(surface,uv).r*63.75;
        float h=swell(p,depth,vec2(0.),vec2(0.)).z*(1.-smoothstep(32.,145.,length(p-cameraPosition.xz)));
        h+=jetWaves(p).a*smoothstep(0.,1.,depth);
        wp=vec3(p.x,h,p.y);
        gl_Position=projectionMatrix*viewMatrix*vec4(wp,1.);
      }`,
    fragmentShader:haze+contactLight+lakeFragment}));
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
