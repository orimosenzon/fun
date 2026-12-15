import * as T from '../../lib/three.module.min.js';
import {clamp} from './land.js';
import {World,terrainTools,paints,plants,buildings} from './world.js';
import {library} from './library.js';
import {$} from './hud.js';

const groups=[['קרקע',terrainTools],['צמחייה',plants],['מבנים',[...buildings,'pick']],['חיפוי',paints]];
const symbols={
  rise:['הר','M2 20 10 5l5 9 3-5 5 11zM7 11l3 2 2-2','גררו ליצירת רכס. לחצו שוב על אותה נקודה להגבהה נוספת.'],
  cut:['בקע','M2 5h6l3 10 3-5 3-5h5M2 20h20M11 2v6m-2-2 2 2 2-2','גררו לחציבת עמק. מתחת לגובה אפס הבקע מתמלא במים.'],
  water:['מים','M2 10q3-3 6 0t6 0t7 0M2 15q3-3 6 0t6 0t7 0M2 20q3-3 6 0t6 0t7 0M12 2l-2 4h4z','גררו לחפירת אגם או נהר. מפלס המים קבוע בגובה אפס.'],
  level:['יישור','M2 16h20M5 19h14M12 3v9m-4-4 4 4 4-4','קבעו גובה למשטח. לחיצה עם Alt דוגמת גובה מהנוף.'],
  smooth:['החלקה','M2 8l4-3 4 3 4-3 4 3 4-3M2 16q5-4 10 0t10 0','מעבר חוזר מרכך מדרונות ומחבר בין גבהים שונים.'],
  restore:['שחזור','M5 5v6h6M5 11a8 8 0 1 1 2 8','מחזיר את הקרקע, הצמחייה והמבנים בתחום המברשת למצב ההתחלתי.'],
  grass:['אחו','M3 20h18M8 20Q8 12 3 10q6 0 8 6L13 4l2 11q3-6 7-6-5 6-5 11'],
  rock:['סלע','M2 19l3-10 8-5 6 3 3 12zM5 9l6 4 8-6m-8 6-2 6'],
  snow:['שלג','M12 2v20M3 7l18 10M3 17 21 7M9 4l3 3 3-3M9 20l3-3 3 3'],
  path:['שביל','M5 22C3 15 21 14 10 2M18 22C14 18 26 10 14 2M10 19l2-2m3-4 1-2'],
  sand:['חול','M2 17q5-5 10 0t10 0M2 21h20M6 10a6 6 0 0 1 12 0z'],
  spruce:['אשוח','M12 2l-6 9h3l-5 7h16l-5-7h3zM12 18v4'],
  leaf:['עץ עלים','M12 17c-9 3-12-7-6-9 0-7 12-7 12 0 7 4 2 11-6 9zM12 22V9m0 6-4-3m4 1 3-3'],
  shrub:['שיח','M5 19c-5-2-4-9 1-9 2-8 10-8 12 0 5 0 6 8 1 9zM12 19v-8m0 6-4-3m4 2 3-3'],
  mixed:['יער מעורב','M8 3l-6 13h12zM8 16v5M16 20v-9m-2 5c8 2 10-7 5-9q-2-4-6-2'],
  pick:['עריכת בית','M3 12l9-8 9 8M5 11v10h5m3-3 6-6 3 3-6 6h-3z','לחצו על בית קיים כדי להזיז אותו או לשנות את הגודל, הכיוון וצבע הגג.'],
  chalet:['בקתה','M2 11l10-8 10 8M5 10v11h14V10M9 21v-7h6v7M17 6V3h2v5'],
  cabin:['בית עץ','M2 12l10-8 10 8M4 11v10h16V11M4 14h16M4 17h16M4 11h16'],
  chapel:['כנסייה','M2 21h20M4 21V11h6v10M3 11l4-9 4 9M10 14l5-5 6 5v7M14 21v-5h3v5'],
  erase:['מחיקה','','מחיקת בתים ועצים בתחום המברשת. הקרקע נשארת במקומה.'],
  spawn:['המראה','','לחצו בנוף לקביעת נקודת המראה, כיוון וגובה מעל הקרקע.']
};
const labels={roughness:'חספוס',r:'רדיוס',strength:'עוצמה',softness:'רכות שוליים',level:'גובה',size:'גודל',density:'צפיפות',rotation:'כיוון',roof:'צבע גג'};
const limits={roughness:[0,100,0],r:[4,320,90],strength:[1,260,55],softness:[1,100,92],level:[1,1250,45],size:[3,42,20],density:[1,100,26],rotation:[0,360,0]};
const byTool={
  rise:{r:125,strength:75,softness:100,roughness:32},cut:{r:58,strength:55,roughness:21},water:{r:90,strength:16,softness:64,roughness:24},
  level:{r:75,level:30,softness:25},smooth:{r:83,strength:90},restore:{r:62},
  erase:{r:23},spawn:{level:90},path:{r:6},shrub:{size:18},mixed:{r:76,density:29}
};
function settings(tool){
  const set={tool,roof:0};
  for(const key in limits)set[key]=limits[key][2];
  if(buildings.includes(tool))set.size=tool==='cabin'?6:9;
  if(plants.includes(tool))Object.assign(set,{r:36,density:10});
  if(paints.includes(tool))set.r=42;
  return Object.assign(set,byTool[tool]);
}
const terrainFields={pick:[],rise:['r','strength','softness','roughness'],cut:['r','strength','softness','roughness'],water:['r','strength','softness','roughness'],level:['r','level','softness'],smooth:['r','strength'],spawn:['level','rotation']};
function fields(tool){
  if(buildings.includes(tool))return ['size','rotation','roof'];
  if(plants.includes(tool))return ['r','size','density'];
  return terrainFields[tool]||['r'];
}

// Use the current surface and settlements for both maps, including during flight.
function chart(land){
  const canvas=land.chart||document.createElement('canvas');
  const n=canvas.width=canvas.height=768,ctx=canvas.getContext('2d');
  const image=ctx.createImageData(n,n),buf=image.data,map=land.map;
  for(let j=0;j<n;j++)for(let i=0;i<n;i++){
    const k=4*(i+n*j),a=Math.round((i+.5)*2048/n)+2049*Math.round((j+.5)*2048/n);
    const h=map[a]/24-48;
    let l=clamp(.93+(map[a+1]-map[a-1])*.0024-(map[a+2049]-map[a-2049])*.0011,.52,1.38);
    if(h>0&&h%40<2)l*=1.15;
    const t=clamp(h/770);
    buf[k]=h<0?27:(53+t*150)*l;
    buf[k+1]=h<0?130+clamp(1+h/23)*52:(123+t*82)*l;
    buf[k+2]=h<0?182:(86+t*123)*l;buf[k+3]=255;
    if(h>0&&land.ink[a]===5){buf[k]=202;buf[k+1]=173;buf[k+2]=130}
  }
  ctx.putImageData(image,0,0);
  ctx.fillStyle='#082a2e63';
  for(let i=0;i<land.trees.length;i+=5)ctx.fillRect(384+land.trees[i]/8,384+land.trees[i+1]/8,1.5,1.5);
  ctx.fillStyle='#f3dbb9';
  for(const [x,z] of land.village.plots)ctx.fillRect(383+x/8,383+z/8,2.8,2.8);
  land.chart=canvas;
}

export function workshop(scene,land,flight,refresh,finish){
  const canvas=$('view'),map=$('worldMap'),context=map.getContext('2d');
  const camera=new T.PerspectiveCamera(50,1,.5,13500),center=new T.Vector3(),dir=new T.Vector3();
  const values={},held=new Set(),pointers=new Map();
  let source=null;
  let world,files,active=false,mode='',tool='rise',set,drag,hover,dirty=false;
  let yaw=0,tilt=.98,dist=795;
  const marks=new T.Group();scene.add(marks);marks.visible=false;
  function contour(n,color,closed=true){
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.BufferAttribute(new Float32Array(n*3),3));
    const m=new T.LineBasicMaterial({color,transparent:true,depthTest:false,depthWrite:false});
    const line=closed?new T.LineLoop(g,m):new T.Line(g,m);
    line.renderOrder=20;line.frustumCulled=false;marks.add(line);
    return line;
  }
  const outline=contour(96,0xffffff),inside=contour(96,0x66fadd),arrow=contour(5,0xff525b);
  function drawBrush(){
    const home=buildings.includes(tool),start=tool==='spawn',show=hover&&!mode;
    outline.visible=!!show;inside.visible=!!show&&!home&&!start&&fields(tool).includes('softness');
    arrow.visible=!!world.spawn;
    function shape(line,x,z,r,rect,angle){
      const a=line.geometry.attributes.position;
      for(let i=0;i<a.count;i++){
        const p=i/a.count*Math.PI*2;
        let u=Math.cos(p)*r,v=Math.sin(p)*r;
        if(rect){const k=1/Math.max(Math.abs(u/r),Math.abs(v/r));u*=k*.63;v*=k*.73}
        const X=x+u*Math.cos(angle)+v*Math.sin(angle),Z=z+v*Math.cos(angle)-u*Math.sin(angle);
        a.setXYZ(i,X,Math.max(0,land.ground(X,Z))+1.5,Z);
      }
      a.needsUpdate=true;
    }
    if(show){
      const {x,z}=hover,r=home?set.size:start||tool==='pick'?12:set.r;
      outline.material.color.set(Math.hypot(x/2230,z/2540)>1?0xff4051:0xffffff);
      shape(outline,x,z,r,home,set.rotation*Math.PI/180);
      if(inside.visible)shape(inside,x,z,Math.max(2,r*(1-set.softness/100)),false,0);
    }
    if(arrow.visible){
      const {x,z,rotation}=world.spawn;
      const a=arrow.geometry.attributes.position,rad=rotation*Math.PI/180;
      [[0,-18],[12,12],[0,6],[-12,12],[0,-18]].forEach(([u,v],i)=>{
        const X=x+u*Math.cos(rad)-v*Math.sin(rad),Z=z+v*Math.cos(rad)+u*Math.sin(rad);
        a.setXYZ(i,X,Math.max(0,land.ground(X,Z))+2,Z);
      });
      a.needsUpdate=true;
    }
  }
  function enableMode(value){
    mode=value;
    $('panWorld').classList.toggle('selected',mode==='pan');
    $('orbitWorld').classList.toggle('selected',mode==='orbit');
    canvas.style.cursor=mode?'grab':'crosshair';
  }
  function properties(){
    const box=$('properties');box.replaceChildren();
    for(const key of fields(tool)){
      const label=document.createElement('label');
      const title=key==='strength'&&tool==='water'?'עומק המים':key==='level'&&tool==='spawn'?'גובה מעל הקרקע':labels[key];
      label.append(title);
      if(key==='roof'){
        const select=document.createElement('select');
        for(const [i,name] of ['מגוון','אדום','צפחה','עץ','לבן'].entries())select.add(new Option(name,i));
        select.value=set.roof;select.onchange=()=>set.roof=+select.value;
        label.append(select);
      }else{
        const slider=document.createElement('input'),out=document.createElement('output');
        let [min,max]=limits[key];
        if(key==='size'&&buildings.includes(tool)){min=5;max=19}
        if(key==='strength'&&tool==='water')max=38;
        if(key==='strength'&&tool==='smooth')max=100;
        if(key==='level'&&tool==='spawn'){min=6;max=640}
        slider.type='range';slider.dir='ltr';slider.min=min;slider.max=max;slider.value=set[key];
        slider.dataset.field=key;slider.setAttribute('aria-label',title);
        const unit=key==='rotation'?'°':key==='softness'||key==='roughness'||key==='density'||(key==='strength'&&tool==='smooth')?'%':' מ׳';
        slider.oninput=()=>{
          set[key]=+slider.value;
          out.value=key==='density'&&set[key]===1?'יחיד':slider.value+unit;
        };
        slider.oninput();label.append(out,slider);
      }
      box.append(label);
    }
  }
  function selectHome(p){
    const plot=land.village.plots.reduce((best,house)=>{
      const d=Math.hypot(house[0]-p.x,house[1]-p.z);
      if(d<Math.max(house[2]*1.25,9)&&(!best||d<best.d))return {house,d};
      return best;
    },null);
    if(!plot){$('toolInfo').textContent='לא נמצא בית כאן. לחצו קרוב יותר למרכז המבנה.';return}
    const [x,z,r,style,angle,roof,kind]=plot.house;
    choose(kind||(style?'chapel':'chalet'));
    source=[x,z];set.size=Math.round(r);set.rotation=Math.round((angle*180/Math.PI+360)%360);set.roof=roof||0;
    $('toolInfo').textContent='לחצו על מיקום חדש או החילו את השינויים במקום. לחיצה על Esc תבטל את הבחירה.';
    properties();
    const apply=document.createElement('button');apply.textContent='החלה במקום הנוכחי';
    apply.className='selected';
    apply.onclick=()=>{
      world.begin({...set,from:source},x,z);drag={action:'draw'};commit();
    };
    $('properties').append(apply);
  }
  function choose(next){
    source=null;
    tool=next;set=values[tool]??=settings(tool);enableMode('');
    for(const b of document.querySelectorAll('[data-tool]'))b.classList.toggle('selected',b.dataset.tool===tool);
    $('toolInfo').textContent=symbols[tool][2]||(buildings.includes(tool)?
      'לחצו להצבה. הקרקע מתיישרת והעצים מתפנים סביב הבית.':plants.includes(tool)?
      'גררו לצביעה בצמחייה. לצמח בודד הורידו את הצפיפות ל־1.':'גררו כדי לצבוע את הקרקע בלי לשנות את הגובה.');
    properties();
  }
  function category(index){
    Array.from($('categories').children).forEach((b,i)=>b.classList.toggle('selected',i===index));
    $('toolbox').replaceChildren();
    for(const name of groups[index][1]){
      const b=document.createElement('button'),[label,path]=symbols[name];
      b.innerHTML='<svg viewBox="0 0 24 24"><path d="'+path+'"/></svg>'+label;
      b.dataset.tool=name;b.onclick=()=>choose(name);$('toolbox').appendChild(b);
    }
    choose(groups[index][1][0]);
  }
  groups.forEach(([label],i)=>{
    const b=document.createElement('button');b.textContent=label;
    b.onclick=()=>category(i);$('categories').append(b);
  });
  for(const b of $('editExtras').children)b.onclick=()=>choose(b.dataset.tool);
  function buttons(){
    $('undo').disabled=!world.doc.strokes.length;$('redo').disabled=!world.future.length;
  }
  function sync(){
    land.upload();dirty=false;
    land.version=(land.version||0)+1;land.u.customMode.value=land.custom?1:0;
    refresh();chart(land);buttons();
  }
  function remember(){
    world.doc.view=[center.x,center.z,dist,yaw%(2*Math.PI),tilt];
  }
  function home(){
    category(0);held.clear();
    const station=world.spawn||{x:0,z:land.custom?0:490};
    center.set(station.x,0,station.z);
    dist=870;tilt=1.05;yaw=0;
    if(world.doc.view){
      const [x,z,d,a,t]=world.doc.view;
      center.set(x,0,z);dist=clamp(d,38,4250);yaw=a;tilt=clamp(t,.22,1.561);
    }
    hover=null;sync();orient();
  }
  function change(fn){
    if(drag)return;
    if(fn()){if(source)choose('pick');sync();remember();files.changed()}
  }
  $('undo').onclick=()=>change(()=>world.undo());
  $('redo').onclick=()=>change(()=>world.redo());
  $('panWorld').onclick=()=>enableMode(mode==='pan'?'':'pan');
  $('orbitWorld').onclick=()=>enableMode(mode==='orbit'?'':'orbit');
  $('overhead').onclick=()=>{yaw=0;tilt=1.561};
  function zoom(factor){dist=clamp(dist*factor,38,4250)}
  $('zoomIn').onclick=()=>zoom(.72);$('zoomOut').onclick=()=>zoom(1.4);
  map.onpointerdown=e=>{
    const box=map.getBoundingClientRect();
    center.x=((e.clientX-box.left)/box.width-.5)*6144;
    center.z=((e.clientY-box.top)/box.height-.5)*6144;
    hover=null;
  };
  function orient(){
    const edge=Math.hypot(center.x/2210,center.z/2510);
    if(edge>1){center.x/=edge;center.z/=edge}
    if(drag?.action!=='draw')center.y=Math.max(0,land.ground(center.x,center.z));
    camera.aspect=canvas.clientWidth/Math.max(1,canvas.clientHeight);
    camera.updateProjectionMatrix();
    const offset=dist*Math.cos(tilt);
    const x=center.x-offset*Math.sin(yaw),z=center.z+offset*Math.cos(yaw);
    camera.position.set(x,Math.max(center.y+dist*Math.sin(tilt),land.ground(x,z)+16),z);
    camera.lookAt(center);camera.updateMatrixWorld();
  }
  function pick(x,y,plane){
    const rect=canvas.getBoundingClientRect(),p=camera.position;
    dir.set((x-rect.left)*2/rect.width-1,1-(y-rect.top)*2/rect.height,.5).unproject(camera).sub(p).normalize();
    if(plane!==undefined&&dir.y<-.02)return p.clone().addScaledVector(dir,(plane-p.y)/dir.y);
    let lo=0;
    for(let hi=1;hi<8500;hi+=clamp(hi*.007,1,7)){
      if(p.y+hi*dir.y<=Math.max(0,land.ground(p.x+hi*dir.x,p.z+hi*dir.z))){
        for(let j=0;j<10;j++){
          const t=(lo+hi)*.5;
          if(p.y+t*dir.y>Math.max(0,land.ground(p.x+t*dir.x,p.z+t*dir.z)))lo=t;else hi=t;
        }
        return p.clone().addScaledVector(dir,lo);
      }
      lo=hi;
    }
  }
  const pan=(dx,dy)=>{
    const f=dist*.92/canvas.clientHeight;
    const u=-dx*f,v=-dy*f/Math.max(.38,Math.sin(tilt));
    center.x+=u*Math.cos(yaw)-v*Math.sin(yaw);
    center.z+=u*Math.sin(yaw)+v*Math.cos(yaw);
  };
  function commit(){
    if(!drag)return;
    drag=null;
    if(world.end()){
      sync();remember();files.changed();
      if(source)choose('pick');
    }
    if(world.full)$('saveState').textContent='העולם הגיע למגבלת העריכה. אפשר לבטל פעולות או לשמור אותו.';
  }
  function release(){
    commit();pointers.clear();held.clear();
  }
  canvas.addEventListener('contextmenu',e=>{if(active)e.preventDefault()});
  canvas.addEventListener('wheel',e=>{
    if(!active)return;
    e.preventDefault();
    const p=pick(e.clientX,e.clientY);
    const before=dist;zoom(Math.exp(clamp(e.deltaY*.0014,-.7,.7)));
    if(p&&dist<before)center.lerp(p,1-dist/before);
    orient();hover=pick(e.clientX,e.clientY);
  },{passive:false});
  canvas.addEventListener('pointerdown',e=>{
    if(!active)return;
    e.preventDefault();document.activeElement?.blur();canvas.setPointerCapture(e.pointerId);
    const x=e.clientX,y=e.clientY;
    pointers.set(e.pointerId,{x,y});
    if(pointers.size>1){commit();return}
    const action=e.button===2?'orbit':e.button===1||held.has('Space')||e.shiftKey?'pan':mode||'draw';
    hover=pick(x,y);
    drag={x,y,action,plane:hover?.y};
    if(!hover||action!=='draw')return;
    if(tool==='pick'){drag=null;selectHome(hover);return}
    if(e.altKey){
      const h=clamp(Math.round(hover.y),1,1250);choose('level');set.level=h;properties();drag=null;return;
    }
    if(Math.hypot(hover.x/2230,hover.z/2540)>1){$('saveState').textContent='מחוץ לאזור הטיסה. בחרו נקודה בתוך האליפסה במפה.';return}
    if(e.pointerType==='touch')drag.pending={...hover};
    else{world.begin({...set,from:source},hover.x,hover.z);dirty=true}
  });
  canvas.addEventListener('pointermove',e=>{
    if(!active)return;
    const x=e.clientX,y=e.clientY,old=pointers.get(e.pointerId);
    if(old)pointers.set(e.pointerId,{x,y});
    if(old&&pointers.size===2){
      const other=Array.from(pointers).find(([id])=>id!==e.pointerId)[1];
      const d=Math.hypot(x-other.x,y-other.y);
      if(d>6)zoom(Math.hypot(old.x-other.x,old.y-other.y)/d);
      pan((x-old.x)/2,(y-old.y)/2);return;
    }
    if(!drag||!old){hover=pick(x,y);return}
    if(drag.action==='pan')pan(x-old.x,y-old.y);
    if(drag.action==='orbit'){
      yaw-=(x-old.x)*.008;tilt=clamp(tilt+(y-old.y)*.006,.22,1.561);
    }
    if(drag.action==='draw'){
      if(drag.pending){
        if(Math.hypot(x-drag.x,y-drag.y)<6)return;
        world.begin({...set,from:source},drag.pending.x,drag.pending.z);drag.pending=null;
      }
      hover=pick(x,y,drag.plane);
      if(hover&&world.pen){world.extend(hover.x,hover.z);dirty=true}
    }
  });
  function up(e){
    if(!active||!pointers.has(e.pointerId))return;
    pointers.delete(e.pointerId);
    if(drag?.pending&&e.type==='pointerup')world.begin({...set,from:source},drag.pending.x,drag.pending.z);
    commit();
  }
  for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,up);
  canvas.addEventListener('pointerleave',()=>{if(!drag)hover=null});
  function open(){
    active=true;$('atelier').hidden=false;document.body.classList.add('editing');marks.visible=true;
    if(!files){
      world??=new World(land);files=library(world,home);
      category(0);files.init();buttons();
      if(!land.chart)chart(land);
    }
    if(!world.doc.view||land.takeoff){
      center.set(flight.x,0,flight.z);dist=760;tilt=1.02;yaw=flight.yaw;
    }
    hover=null;enableMode('');orient();
  }
  function leave(){
    if(source)choose('pick');release();active=false;$('atelier').hidden=true;document.body.classList.remove('editing');marks.visible=false;
    canvas.style.cursor='';
    const s=world.spawn||{x:center.x,z:center.z,rotation:yaw*180/Math.PI,height:110};
    land.title=world.doc.name;
    land.takeoff=[s.x,Math.max(0,land.ground(s.x,s.z))+s.height,s.z,s.rotation*Math.PI/180];
    finish();
  }
  $('flyWorld').onclick=leave;
  window.addEventListener('keydown',e=>{
    if(!active||$('worldLibrary').open)return;
    const cmd=e.ctrlKey||e.metaKey;
    if(cmd&&e.code==='KeyS'){e.preventDefault();remember();files.save();return}
    if(e.target.matches('input[type=text],input:not([type]),select')){
      if(e.code==='Escape'||e.code==='Enter')e.target.blur();
      return;
    }
    if(cmd&&['KeyZ','KeyY'].includes(e.code)){
      e.preventDefault();$(e.code==='KeyY'||e.shiftKey?'redo':'undo').click();return;
    }
    if(cmd||e.altKey)return;
    if(e.code==='KeyB'&&!e.repeat){e.preventDefault();leave();return}
    if(e.code==='Escape'){e.preventDefault();if(source)choose('pick');else if(mode)enableMode('');else leave();return}
    if(e.target.matches('input[type=range]')&&e.key.startsWith('Arrow'))return;
    if(e.code==='Space'||e.key.startsWith('Arrow'))e.preventDefault();
    held.add(e.code);
  });
  window.addEventListener('keyup',e=>held.delete(e.code));
  window.addEventListener('blur',()=>{if(active)release()});
  function frame(dt){
    if(!drag&&!$('worldLibrary').open){
      const down=(...a)=>+a.some(k=>held.has(k));
      pan((down('KeyA','ArrowLeft')-down('KeyD','ArrowRight'))*dt*450,
          (down('KeyW','ArrowUp')-down('KeyS','ArrowDown'))*dt*450);
    }
    if(dirty){land.upload();dirty=false}
    orient();drawBrush();remember();
    const p=hover||center;
    $('coords').textContent='X '+Math.round(p.x)+'   Z '+Math.round(p.z)+'   ↕ '+Math.round(land.ground(p.x,p.z))+' m';
    const c=context;c.drawImage(land.chart,0,0,360,360);
    c.strokeStyle='#ffffffb5';c.lineWidth=2;c.beginPath();c.ellipse(180,180,131,149,0,0,Math.PI*2);c.stroke();
    c.save();c.translate(180+center.x/6144*360,180+center.z/6144*360);c.rotate(yaw);
    c.fillStyle='#ff3344';c.beginPath();c.moveTo(0,-15);c.lineTo(-10,12);c.lineTo(0,7);c.lineTo(10,12);c.closePath();c.fill();c.stroke();c.restore();
    if(world.spawn){
      c.fillStyle='#fff';c.beginPath();c.arc(180+world.spawn.x/6144*360,180+world.spawn.z/6144*360,5,0,Math.PI*2);c.fill();
    }
  }
  // A course or saved replay may temporarily present an immutable world.
  // Keep the workbench, its undo stack and the named save slot separate.
  let previous=null;
  function preview(doc,takeoff){
    if(!world&&!takeoff)return;
    world??=new World(land);
    previous??={start:flight.start,doc:world.doc,future:world.future,takeoff:land.takeoff,title:land.title};
    world.load(doc);land.takeoff=takeoff;land.title=doc.name;sync();
  }
  function restore(){
    if(!previous)return;
    world.load(previous.doc);world.future=previous.future;
    flight.start=previous.start;land.takeoff=previous.takeoff;land.title=previous.title;previous=null;sync();
  }
  return {open,frame,camera,marks,release,preview,restore,get active(){return active},get world(){return world}};
}
