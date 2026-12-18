'use strict';
let current=null,sequence=[],index=0,zoom=1,offset=[0,0],pressed=null,prevFocus;
function openViewer(p,push=true){
  if(!p)return;
  playHero(false);
  if(!viewer.open){
    prevFocus=document.activeElement;
    viewer.showModal();
  }
  sequence=results.includes(p)?results:[p];
  index=sequence.indexOf(p);
  if(push)history.pushState({lightbox:true},'',url({...state,photo:p.id}));
  drawPhoto(p);
}
function hideViewer(){
  if(!viewer.open)return;
  playSlides(false);
  if(document.fullscreenElement===viewer)document.exitFullscreen().catch(()=>{});
  viewer.close();current=null;state.photo=null;
  $('#photo').replaceChildren();
  prevFocus?.focus({preventScroll:true});
}
function closeViewer(){
  if(history.state?.lightbox){history.back();return;}
  hideViewer();history.replaceState(null,'',url({...state,photo:null}));
}
function move(step){
  index=(sequence.length+index+step)%sequence.length;
  const next=sequence[index];drawPhoto(next);
  history.replaceState(history.state,'',url({...state,photo:next.id}));
}
function transform(){
  const photo=$('#photo img');if(!photo)return;
  const x=Math.max(0,(photo.clientWidth*zoom-$('#stage').clientWidth)/2);
  const y=Math.max(0,(photo.clientHeight*zoom-$('#stage').clientHeight)/2);
  offset[0]=Math.max(-x,Math.min(x,offset[0]));offset[1]=Math.max(-y,Math.min(y,offset[1]));
  photo.style.transform=`translate(${offset[0]}px,${offset[1]}px) scale(${zoom})`;
  $('#photo').classList.toggle('zoomed',zoom>1);
  const b=$('[data-zoom]');
  b.innerHTML=icon(zoom>1?'minus':'zoom');
  b.title=zoom>1?'חזרה לגודל רגיל':'הגדלה';
}
function scaleTo(z){
  zoom=Math.min(5,Math.max(1,z));
  if(zoom===1)offset=[0,0];transform();
}
function playSlides(on){
  clearInterval(viewerTimer);viewerTimer=null;
  if(on&&sequence.length>1)viewerTimer=setInterval(()=>{if(!document.hidden&&viewer.open&&!sheet.open)move(1);},4700);
  const button=$('[data-play]');
  if(button){button.innerHTML=icon(viewerTimer?'pause':'play');button.title=viewerTimer?'עצירה':'מצגת';button.setAttribute('aria-label',button.title);}
}
function drawPhoto(p){
  current=p;pressed=null;
  const distinctCredit=p.artist==='Liron Leibenzon'?' · '+p.artist:'';
  $('#position').textContent=number(index+1)+' / '+number(sequence.length);
  const action=(name,ico,k)=>labelButton(name,ico,'data-'+k);
  $('#light-actions').innerHTML=
    action('שמירה','heart','like="'+p.n+'"')+action('הגדלה','zoom','zoom')+
    (sequence.length>1?action(viewerTimer?'עצירה':'מצגת',viewerTimer?'pause':'play','play'):'')+
    action('העתקת קישור לתמונה','share','share')+
    (viewer.requestFullscreen?action('מסך מלא','expand','full'):'')+action('פרטי התמונה','info','file');
  $$('.step').forEach(b=>b.hidden=sequence.length<2);
  const part=$('#photo');part.innerHTML=img(p,640,true);const el=part.firstChild;el.draggable=false;
  el.onload=transform;scaleTo(1);
  const full=fullPhoto(p);
  full.onload=()=>{if(current===p&&el.isConnected){el.src=full.src;el.dataset.width=2048;}};
  if(full.complete&&full.naturalWidth)full.onload();
  const loc=pins[p.id];
  $('#details').innerHTML=`<button data-on-date>${icon('calendar')}${dateText(p.date)}${p.time?' · <bdi>'+p.time+'</bdi>':''}</button>
    <button data-on-person>${icon('camera')}${creditLabel(p)}${distinctCredit}</button>
    <button data-geotag>${icon('pin')}${loc?'המיקום שלי':'סימון במפה'}</button>
    <a href="https://drive.google.com/file/d/${p.id}/view" target="_blank" rel="noopener">מקור ב־Drive ${icon('link')}</a>`;
  const start=Math.max(0,Math.min(index-5,sequence.length-11));
  $('#film').innerHTML=sequence.slice(start,start+11).map((t,i)=>
    `<button data-jump="${i+start}" aria-current="${t===p}">${img(t,640,true)}</button>`).join('');
  const f=$('#film'),active=$('#film [aria-current=true]');
  if(active)f.scrollLeft=active.offsetLeft-f.clientWidth/2+active.clientWidth/2;
  markFavorites();
}
function photoInfo(p){
  const o=seriesFor(p);
  const artist=p.artist&&!['Picasa','(Multiple Values)'].includes(p.artist)?p.artist:'לא צוין';
  const sights=subjects.filter(s=>s.nums.includes(p.n)).map(s=>s.name);
  openSheet('פרטי התמונה',`<div class="about info-list">
    <p><b>שם הקובץ</b><bdi>${html(p.file)}</bdi></p>
    <p><b>זמן הצילום</b>${dateText(p.date)} ${p.time}</p>
    ${o?`<p><b>חשבון ההעלאה</b>${o.name} · <bdi>${o.handle}</bdi></p>
    <small>${p.direct?'לפי הבעלים הרשום של הקובץ ב־Drive.':'לפי בעלות שנבדקה במדגם מתוך תיקיית הסדרה.'}</small>`:''}
    <p><b>קרדיט בקובץ</b><bdi>${html(artist)}</bdi></p>
    <p><b>מצלמה</b><bdi>${html(p.camera||'לא צוינה')}</bdi></p>
    <p><b>גודל מקורי</b><bdi>${p.w} × ${p.h}</bdi></p>
    ${p.duplicates?`<p><b>עותקים נוספים</b>${p.duplicates}</p>`:''}
    <p><b>מיקום</b>${pins[p.id]?'סומן בדפדפן הזה':'אין נתוני GPS בקובץ'}</p>
    ${sights.length?'<p><b>נראה בתמונה</b>'+sights.join(' · ')+'</p>':''}
    <button class="outline" data-geotag>${icon('pin')}סימון במפה</button></div>`);
}
async function share(p){
  const link=location.href.split('#')[0]+url({view:'gallery',photo:p.id});
  try{await navigator.clipboard.writeText(link);notify(localServer?'קישור מקומי הועתק':'הקישור הועתק');}
  catch{openSheet('קישור לתמונה','<input type="text" readonly dir="ltr" value="'+html(link)+'">');$('#sheet input').select();}
}
viewer.onclick=e=>{
  const el=e.target.closest('button');if(!el)return;
  const d=el.dataset;
  if('close'in d)closeViewer();
  else if('zoom'in d)scaleTo(zoom>1?1:2.2);
  else if('move'in d)move(+d.move);
  else if('jump'in d)move(+d.jump-index);
  else if('play'in d)playSlides(!viewerTimer);
  else if('share'in d)share(current);
  else if('file'in d)photoInfo(current);
  else if('full'in d){(document.fullscreenElement?document.exitFullscreen():viewer.requestFullscreen()).catch(()=>notify('מסך מלא אינו זמין בדפדפן הזה'));}
  else if('onDate'in d)navigate({view:'gallery',date:current.date||'none',sort:'old'});
  else if('onPerson'in d)navigate({view:'gallery',person:personId(current)});
};
document.addEventListener('click',e=>{if(e.target.closest('[data-geotag]')&&current){playSlides(false);editPin(current);}});
viewer.addEventListener('cancel',e=>{e.preventDefault();closeViewer();});
viewer.onkeydown=e=>{
  if(sheet.open)return;
  if(e.key==='ArrowLeft')move(1);
  else if(e.key==='ArrowRight')move(-1);
  else if(e.key==='+'||e.key==='=')scaleTo(zoom+.5);
  else if(e.key==='-')scaleTo(zoom-.5);
  else if(e.key===' '&&e.target.tagName!=='BUTTON')playSlides(!viewerTimer);
  else return;
  e.preventDefault();
};
const surface=$('#photo');
surface.ondblclick=()=>scaleTo(zoom>1?1:2.2);
surface.onwheel=e=>{e.preventDefault();scaleTo(zoom*(e.deltaY>0?.83:1.2));};
let fingers=new Map(),pinch;
const fingerDistance=()=>{const [a,b]=Array.from(fingers.values());return Math.hypot(a[0]-b[0],a[1]-b[1]);};
surface.onpointerdown=e=>{
  surface.setPointerCapture(e.pointerId);fingers.set(e.pointerId,[e.clientX,e.clientY]);
  if(fingers.size===1)pressed=[e.clientX,e.clientY,...offset];
  else if(fingers.size===2){pinch=[fingerDistance(),zoom];pressed=null;}
};
surface.onpointermove=e=>{
  if(!fingers.has(e.pointerId))return;
  fingers.set(e.pointerId,[e.clientX,e.clientY]);
  if(fingers.size===2&&pinch)scaleTo(pinch[1]*fingerDistance()/Math.max(1,pinch[0]));
  else if(zoom>1&&pressed){offset=[e.clientX-pressed[0]+pressed[2],e.clientY-pressed[1]+pressed[3]];transform();}
};
surface.onpointercancel=surface.onpointerup=e=>{
  if(e.type==='pointerup'&&pressed&&zoom===1){
    const dx=e.clientX-pressed[0],dy=e.clientY-pressed[1];
    if(Math.abs(dx)>55&&Math.abs(dx)>Math.abs(dy)*1.4)move(dx>0?1:-1);
    else if(Math.abs(dy)>110&&Math.abs(dy)>Math.abs(dx)*1.4)closeViewer();
  }
  fingers.delete(e.pointerId);pressed=null;pinch=null;
};
