// World files store deterministic brush strokes in metres, independent of
// window size, camera and frame rate. The original relief stays immutable.
import {clamp,mix,random} from './land.js';

export const terrainTools=['rise','cut','water','level','smooth','restore'];
export const paints=['grass','rock','snow','path','sand'];
export const plants=['spruce','leaf','shrub','mixed'];
export const buildings=['chalet','cabin','chapel'];
export const tools=[...terrainTools,...paints,...plants,...buildings,'erase','spawn'];
export const bases=['alps','meadow','islands'];
const width=2049,px=x=>clamp(Math.round(x/3)+1024,0,2048);
const index=(x,z)=>px(x)+width*px(z);
const encode=h=>Math.round((clamp(h,-40,1500)+48)*24);
const smooth=t=>t*t*(3-2*t);
export function fresh(base='alps',name='העמק שלי',seed=Date.now()>>>0){
  return {format:'astrabike',version:1,name,base,seed,strokes:[]};
}
export function stroke(values){
  const limit=(k,a,b)=>clamp(Number.isFinite(values[k])?values[k]:a,a,b);
  if(!tools.includes(values.tool))throw Error('כלי לא מוכר בקובץ');
  const source=values.from;
  const from=buildings.includes(values.tool)&&Array.isArray(source)&&source.length===2&&source.every(n=>Number.isFinite(n)&&Math.abs(n)<3100)?source.slice():null;
  return {tool:values.tool,from,roughness:limit('roughness',0,100),r:limit('r',3,360),strength:limit('strength',1,400),
    softness:limit('softness',1,100),level:limit('level',1,1350),size:limit('size',3,42),
    density:limit('density',1,100),rotation:limit('rotation',0,360),
    roof:Math.round(limit('roof',0,4)),seed:limit('seed',0,4294967295)>>>0,points:[]};
}
export function decodeWorld(data){
  if(data?.format!=='astrabike'||data.version!==1||!bases.includes(data.base)||!Array.isArray(data.strokes))
    throw Error('נדרש קובץ עולם של Astrabike Zero');
  const world=fresh(data.base,String(data.name||'העולם שלי').slice(0,50),Number(data.seed)>>>0);
  if(Array.isArray(data.view)&&data.view.length===5&&data.view.every(n=>Number.isFinite(n)&&Math.abs(n)<=5000)){
    world.view=data.view.slice();
  }
  let cost=0;
  for(const item of data.strokes){
    const cmd=stroke(item);
    if(!Array.isArray(item.points)||!item.points.length)throw Error('פעולת עריכה לא תקינה');
    for(const point of item.points){
      if(!Array.isArray(point)||point.length!==2||point.some(n=>!Number.isFinite(n)||Math.abs(n)>2800))
        throw Error('נקודה מחוץ לעולם');
      if(Math.hypot(point[0]/2230,point[1]/2540)>1.001)throw Error('נקודה מחוץ לאזור העריכה');
      cost+=work(cmd);
      if(cost>90000000||world.strokes.length>=4000)throw Error('העולם גדול מדי לטעינה');
      cmd.points.push(point);
    }
    world.strokes.push(cmd);
  }
  return world;
}
const work=cmd=>Math.max(2400,(2*cmd.r/3+3)**2);
const single=cmd=>buildings.includes(cmd.tool)||cmd.tool==='spawn';
export class World {
  constructor(land){
    this.land=land;
    this.original={map:land.map.slice(),plots:land.village.plots,roads:land.village.roads,trees:land.trees};
    this.doc=fresh();
    this.future=[];
    this.cut=new Uint8Array(land.map.length);
    this.pressure=new Uint16Array(land.map.length);
    this.baseline=this.original.map;
    this.resetBase();
  }
  resetBase(){
    const {land,original,doc}=this;
    this.extra=[];this.cut.fill(0);this.cost=0;
    this.spawn=null;this.pen=null;this.full=false;
    const alps=doc.base==='alps';
    land.custom=!alps;
    if(this.baseKey!==doc.base+doc.seed){
      this.baseKey=doc.base+doc.seed;
      this.baseline=original.map;
      if(!alps){
        this.baseline=original.map.slice();
        const rng=random(doc.seed),phase=()=>rng()*Math.PI*2;
        const waves=Array.from({length:7},(_,i)=>{
          const a=phase(),rate=.0045*(1.76**i);
          const cx=Math.cos(a)*rate,cz=Math.sin(a)*rate,off=phase();
          // Precompute separable factors for an oblique travelling ridge.
          const axis=(k,phi,fn)=>Float32Array.from({length:width},(_,j)=>fn((j-1024)*3*k+phi));
          return [axis(cx,off,Math.sin),axis(cx,off,Math.cos),axis(cz,0,Math.cos),axis(cz,0,Math.sin),1/(1.71**i)];
        });
        for(let j=0;j<width;j++)for(let i=0;i<width;i++){
          const x=(i-1024)*3,z=(j-1024)*3,id=i+j*width;
          const d=(x/2540)**2+(z/2810)**2;
          if(d>1.1)continue;
          let n=0;
          if(doc.base==='islands'){
            for(let k=0;k<waves.length;k++){
              const w=waves[k];n+=(w[0][i]*w[2][j]+w[1][i]*w[3][j])*w[4];
            }
          }
          const h=doc.base==='meadow'?24:-12+59*n+57*Math.exp(-(x*x+z*z)/185000);
          this.baseline[id]=Math.round(mix(encode(h),original.map[id],smooth(clamp((d-.76)/.34))));
        }
      }
    }
    land.map.set(this.baseline);
    land.ink.fill(0);
    if(!alps)land.ink.fill(1);
    this.plots=alps?original.plots.slice():[];
    land.village.roads=alps?original.roads:[];
    land.village.custom=!alps;
  }
  load(doc){
    this.doc=doc;this.future=[];this.replay();
  }
  replay(){
    this.resetBase();
    for(const item of this.doc.strokes){
      this.pen=item;
      this.prepare(item);
      this.cost+=work(item)*item.points.length;
      for(const [x,z] of item.points)this.stamp(item,x,z);
    }
    this.pen=null;this.sync();
  }
  undo(){
    if(!this.doc.strokes.length)return false;
    this.future.push(this.doc.strokes.pop());this.replay();return true;
  }
  redo(){
    if(!this.future.length)return false;
    const item=this.future.pop();this.doc.strokes.push(item);
    this.replay();return true;
  }
  prepare(item){
    this.rng=random(item.seed);
    if(['rise','cut','level','water'].includes(item.tool))this.pressure.fill(0);
  }
  begin(values,x,z){
    this.pen=stroke({...values,seed:Date.now()>>>0});
    this.prepare(this.pen);
    this.extend(x,z);
  }
  extend(x,z){
    const pen=this.pen;
    if(!pen||this.full)return;
    const last=pen.points.at(-1);
    if(last&&single(pen))return;
    const spacing=Math.max(2,pen.r*(plants.includes(pen.tool)?.63:.28));
    const distance=last?Math.hypot(x-last[0],z-last[1]):0;
    const n=last?Math.floor(distance/spacing):1;
    for(let step=1;step<=n;step++){
      const a=last?Math.round(mix(last[0],x,step*spacing/distance)):Math.round(x);
      const b=last?Math.round(mix(last[1],z,step*spacing/distance)):Math.round(z);
      if(Math.hypot(a/2230,b/2540)>1)continue;
      if(this.cost+work(pen)>90000000||this.doc.strokes.length>=4000){this.full=true;return}
      this.cost+=work(pen);
      pen.points.push([a,b]);this.stamp(pen,a,b);
    }
  }
  end(){
    const used=!!this.pen?.points.length;
    if(used){this.doc.strokes.push(this.pen);this.future=[];this.sync()}
    this.pen=null;return used;
  }
  stamp(cmd,x,z){
    const {tool,r,strength,level,size,rotation,density,roof}=cmd;
    const {map,ink,ground}=this.land;
    if(tool==='spawn'){this.spawn={x,z,rotation,height:level};return}
    const home=buildings.includes(tool);
    if(home&&cmd.from)this.plots=this.plots.filter(p=>p[0]!==cmd.from[0]||p[1]!==cmd.from[1]);
    if(home&&this.plots.length>=500)return;
    if(plants.includes(tool)){
      const rng=this.rng;
      const count=density<=1?1:Math.ceil(.00016*density*r*r);
      for(let i=0;i<count&&this.extra.length<40000;i++){
        const a=rng()*Math.PI*2,d=i===0?0:Math.sqrt(rng())*r;
        const u=x+Math.sin(a)*d,v=z+Math.cos(a)*d;
        if(ground(u,v)<.6||this.plots.some(p=>Math.hypot(u-p[0],v-p[1])<p[2]+1))continue;
        const pine=tool==='spruce'||tool==='mixed'&&rng()>.36;
        const h=tool==='shrub'?size*.23:size;
        this.extra.push([u,v,h*(.74+.46*rng()),(pine?0:2)+(rng()>.5?1:0),.81+.3*rng()]);
      }
      return;
    }
    const radius=home?size*1.66:r,soft=home?.34:cmd.softness/100;
    const target=home?Math.max(2,ground(x,z)):level;
    const mat=paints.indexOf(tool)+2;
    const lo=px(x-radius),hi=px(x+radius),top=px(z-radius),bottom=px(z+radius);
    const blurred=[],rough=cmd.roughness*.01;
    const phase=cmd.seed*.000023,scale=5.2/Math.max(9,radius);
    const sculpt=tool==='rise'||tool==='cut';
    for(let j=top;j<=bottom;j++)for(let i=lo;i<=hi;i++){
      const u=(i-1024)*3-x,v=(j-1024)*3-z;
      const dist=Math.sqrt(u*u+v*v)/radius;
      if(dist>=1)continue;
      const k=i+j*width;
      let t=smooth(clamp((1-dist)/soft));
      // Broad ridges and fine, coherent shoreline variations stay in world
      // coordinates, so neighbouring dabs meet without a repeating seam.
      if(rough>0&&(sculpt||tool==='water')){
        const a=(i-1024)*3*scale+phase,b=(j-1024)*3*scale-phase;
        const n=.49*Math.sin(a+b*.65)+.36*Math.sin(2.2*b-a*1.3)+.19*Math.cos(a*3.7+2.8*b)+.105*Math.sin(7.4*b-6.7*a);
        t=clamp(t+rough*n*t*(1-t)*2.1);
      }
      const h=map[k]/24-48;
      if(home||tool==='erase'||tool==='restore')this.cut[k]=tool==='restore'?0:1;
      if(tool==='erase')continue;
      if(tool==='restore'){map[k]=this.baseline[k];ink[k]=this.land.custom?1:0;continue}
      if(mat>1){ink[k]=mat;continue}
      let y=h;
      if(tool==='level'||home)y=mix(h,target,t);
      if(sculpt||tool==='water'||tool==='level'){
        // Within a drag take the strongest impression at each sample. One
        // pass has the same strength whether drawn quickly or slowly.
        const previous=this.pressure[k],next=Math.round((sculpt?strength*24:65535)*t);
        if(next<=previous)continue;
        this.pressure[k]=next;
        if(sculpt)y=h+(tool==='rise'?1:-1)*(next-previous)/24;
        else y=mix(h,tool==='water'?-Math.min(38,strength):target,(next-previous)/(65535-previous));
      }
      if(tool==='smooth'){
        const avg=(map[k-1]+map[k+1]+map[k-width]+map[k+width]+
          map[k-3]+map[k+3]+map[k-3*width]+map[k+3*width])/8;
        blurred.push(k,Math.round(mix(map[k],avg,t*clamp(strength/100))));
      }else map[k]=encode(y);
      if(ink[k]===0||home||tool==='water')ink[k]=1;
    }
    for(let i=0;i<blurred.length;i+=2)map[blurred[i]]=blurred[i+1];
    if(home||tool==='erase'||tool==='restore'){
      const outside=p=>(x-p[0])**2+(z-p[1])**2>radius*radius;
      this.extra=this.extra.filter(outside);
      this.plots=this.plots.filter(outside);
      if(tool==='restore'&&!this.land.custom)for(const p of this.original.plots)if(!outside(p))this.plots.push(p);
    }
    if(home)this.plots.push([x,z,size,tool==='chapel'?1:0,rotation*Math.PI/180,roof,tool]);
  }
  sync(){
    const {land}=this;
    land.spawn=this.spawn;
    const src=this.original.trees;
    const next=new Float32Array((land.custom?0:src.length)+this.extra.length*5);
    let k=0;
    if(!land.custom)for(let i=0;i<src.length;i+=5){
      if(this.cut[index(src[i],src[i+1])]||land.ground(src[i],src[i+1])<=.5)continue;
      for(let j=0;j<5;j++)next[k++]=src[i+j];
    }
    for(const tree of this.extra)if(land.ground(tree[0],tree[1])>.5){next.set(tree,k);k+=5}
    land.trees=next.subarray(0,k);
    land.village.plots=this.plots.filter(p=>land.ground(p[0],p[1])>.5);
  }
}
