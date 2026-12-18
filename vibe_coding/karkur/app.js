'use strict';
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const html=s=>String(s??'').replace(/[&<>"]/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[ch]));
const number=n=>Number(n).toLocaleString('en-US');
const photos=window.photos, byIndex=new Map(photos.map(p=>[p.n,p])), byId=new Map(photos.map(p=>[p.id,p]));
// Drive ownership alone does not establish a photography credit.
const photographers=[
  {owner:0,name:'אילן שריף',handle:'ilansharif',english:'Ilan Sharif',cover:1475,samples:[3167,930,2462]},
  {owner:1,name:'עמוס גיל',handle:'amosgil',english:'Amos Gil',cover:4375,samples:[4725,4749,4487]}
];
const uncredited='ללא קרדיט צילום';
const seriesFor=photo=>photographers.find(s=>s.owner===photo.owner);
const creditLabel=photo=>seriesFor(photo)?.name??uncredited;
const personId=photo=>String(seriesFor(photo)?.owner??'unknown');
const uncreditedCount=photos.filter(p=>!seriesFor(p)).length;
const highlights=[4725,4375,2462,4733,4494,3167];
const chosen=[4375,1475,0,4720,2462,4898,4485,4976,3167,4725,3580,399,4494,930,4745,2927,4733,2378,4622,4511,2249,4728,2971,4519,4593,3033,4749,3915,4487,1090,615,4724,3963,3571,4214,1834,3292,4850,558,4757,246,4952];
const subjects=[
  {id:'junction',name:'הרמזורים ומעברי החצייה',center:[32.46512,34.99393],desc:'בלב הצומת',nums:[4725,2462,4724,4723,4729,4751,4752,4754,2927,4494,4192,919,1834,4682,4683,4695,4699,4708,4715,63,156,157,340,465,499,507,603,668,1408,1445,1446,2494,2572,2615,2891,3026,3297,3596,3598,3600,3606,3650,3688,3702,3805,3839,3924,3931,3932,4052,4217,4731,4732,4733,4741,4743,4744,4745,4750]},
  {id:'gas',name:'מתחם דור אלון',center:[32.46529,34.99258],desc:'שלט התחנה נראה ברקע',nums:[4728,4693,4694,4680,4681,4715,4724,4735,4736,4751,2968,3023]},
  {id:'road',name:'כביש 65 לכיוון חדרה',center:[32.46462,34.99324],desc:'השילוט לכיוון חדרה',nums:[4713,4489,4705,4714,4693,68,3805]},
  {id:'iron',name:'דרך עירון · 6502',center:[32.46589,34.99275],desc:'השילוט לפרדס חנה־כרכור',nums:[2494,3650,340]},
  {id:'east',name:'כביש 65 מזרחה',center:[32.46561,34.99465],desc:'השילוט לחריש ולבאקה',nums:[500]}
];
const tags={'דגלים':[4725,4487,4728,2462,4494,3571,4755,4720,4724,3167,4491,4493,4495,4481,4490,4480,4496,4375,4721,4723,4726,4729,4733,4513,4506,1475,1834,4127,4719,4214,4718,4514],
  'שלטים':[4749,4898,1174,2378,3167,2283,2122,1289,2833,3106,1834,1099,1149,1924,361,315,4000,1239,4952,4516,1,2,0,4512,4684,4685,4691,4692,4693],
  'מגפון':[4375,4976,4725,340,20],'צומת':[2462,4725,4494,4192,2927,4724,4694,4713,4754],
  'החטופים':[1475,363,1839,2249,3002,3915,2249,399,409,615,1,2,0,4512,4827],
  'משטרה':[4593,4733,4732,4734,4737,4738,4740,4744,4694,4703,4918],
  'תופים':[4745,4746,4508,4509,4510,4511],'נרות':[930,2906,3391,3596,3598,3600],'הספרייה הדמוקרטית':[2939,3473,3509,3709,3727,3941,3944,3947,3961,3963,4132,4182,4211],'אופניים':[3881,2968,2976],'באנרים':[2462,2494,1445,1446,3683,3686,4056,4723,4680,4683,4684],'גשם':[3292,3308,3286,3293,3306,3315]};
const months=['ינואר','פברואר','מרץ','אפריל','מאי','יוני','יולי','אוגוסט','ספטמבר','אוקטובר','נובמבר','דצמבר'];
const days=[...new Set(photos.map(p=>p.date).filter(Boolean))].sort().reverse();
const years=[...new Set(days.map(d=>d.slice(0,4)))];
const counts=new Map();
for (const p of photos)counts.set(p.date,(counts.get(p.date)||0)+1);
function dateText(d){if(!d)return 'ללא תאריך צילום';const [y,m,day]=d.split('-');return +day+' ב'+months[m-1]+' '+y;}
function dayName(d){return ['ראשון','שני','שלישי','רביעי','חמישי','שישי','שבת'][new Date(d+'T12:00:00').getDay()];}
const tagsFor=p=>Object.keys(tags).filter(t=>tags[t].includes(p.n));
function getLocal(k,d){try{return JSON.parse(localStorage.getItem('karkur.'+k))??d;}catch{return d;}}
function saveLocal(k,d){try{localStorage.setItem('karkur.'+k,JSON.stringify(d));return true;}catch{return false;}}
const saved=new Set(getLocal('saved',[])),pins=getLocal('pins',{});
let density=getLocal('layout','standard');
let state={},results=[],shown=0,heroAt=0,heroTimer,boardMap=null,noticeTimer,viewerTimer;
const sheet=$('#sheet'),viewer=$('#viewer');
const localServer=['127.0.0.1','localhost','[::1]'].includes(location.hostname);
const mainPicks=new Set([4725,4724,4494,4375,0,2462,4733,4487,4976,3167,4214,4755,4489,4693,4713,4728,4694,4745,4898,4506]);
const source=(p,w=640)=>'https://lh3.googleusercontent.com/d/'+p.id+'=w'+w;
function imgURL(p,w=640){
  if(localServer||location.protocol==='file:')return 'cache/'+(w>640&&mainPicks.has(p.n)?2048:640)+'/'+p.id+'.jpg';
  return source(p,w);
}
function img(p,w=640,eager=false){
  const alt='צומת כרכור · '+dateText(p.date)+' · '+creditLabel(p);
  return `<img data-img="${p.n}" data-width="${w}" src="${imgURL(p,w)}" alt="${alt}" ${eager?'loading="eager"':'loading="lazy"'} decoding="async" referrerpolicy="no-referrer">`;
}
document.addEventListener('error',e=>{
  const el=e.target;
  if(!el.matches?.('img[data-img]'))return;
  const p=byIndex.get(+el.dataset.img),w=+el.dataset.width;
  const step=+(el.dataset.attempt||0);el.dataset.attempt=step+1;
  if(step===0&&!el.src.startsWith('https:'))el.src=source(p,w);
  else if(step<=1){el.dataset.attempt=2;el.src='https://drive.google.com/thumbnail?id='+p.id+'&sz=w'+w;}
  else{el.classList.add('missing');el.alt='התמונה אינה זמינה כרגע · '+dateText(p.date);}
},true);
function fullPhoto(p){
  const el=new Image();el.referrerPolicy='no-referrer';
  el.src=mainPicks.has(p.n)?imgURL(p,2048):source(p,2048);
  return el;
}
function notify(text){
  const el=viewer.open?$('#view-message'):$('#message');
  el.textContent=text;el.classList.add('visible');
  clearTimeout(noticeTimer);noticeTimer=setTimeout(()=>el.classList.remove('visible'),2400);
}
const labelButton=(text,name,attr,cls='')=>`<button class="${cls}" ${attr} title="${text}" aria-label="${text}">${icon(name)}</button>`;
const picButton=(p,cls='')=>`<button data-open="${p.n}" class="${cls}">${img(p)}</button>`;
function markFavorites(){
  $('#favorites b').textContent=saved.size;
  $('#favorites b').hidden=!saved.size;
  $$('[data-like]').forEach(el=>{
    const yes=saved.has(byIndex.get(+el.dataset.like)?.id);
    el.setAttribute('aria-pressed',yes);
    el.title=yes?'הסרה מהשמורות':'שמירה';el.setAttribute('aria-label',el.title);
  });
}
function like(p){
  if(saved.has(p.id))saved.delete(p.id);else saved.add(p.id);
  if(!saveLocal('saved',[...saved]))notify('השמירה זמינה עד לסגירת הדף');else notify(saved.has(p.id)?'נוסף לתמונות השמורות':'הוסר מהשמורות');
  markFavorites();
  if(state.view==='favorites'&&!viewer.open)render(false);
}

function match(p,filter=state){
  const {date,from,to,person,q,place}=filter;
  if(filter.view==='favorites'&&!saved.has(p.id))return false;
  if(date&&(date==='none'?p.date:!p.date.startsWith(date)))return false;
  if((from||to)&&(!p.date||from&&p.date<from||to&&p.date>to))return false;
  if(person!==undefined&&person!==''&&personId(p)!==String(person))return false;
  if(place){
    if(place==='mine'){if(!pins[p.id])return false;}
    else if(!subjects.find(x=>x.id===place)?.nums.includes(p.n))return false;
  }
  if(q){
    const o=seriesFor(p), d=p.date.split('-').reverse();
    const text=['צומת כרכור',p.file,creditLabel(p),o?.english,o?.handle,p.artist,p.camera,p.date,dateText(p.date),d.join('/'),d.join('.'),tagsFor(p).join(' '),...subjects.filter(s=>s.nums.includes(p.n)).map(s=>s.name)].join(' ').toLowerCase();
    if(!q.toLowerCase().trim().split(/\s+/).every(word=>text.includes(word)))return false;
  }
  return true;
}
const latest=(a,b)=>(b.date+b.time).localeCompare(a.date+a.time)||a.n-b.n;
const rank=new Map(chosen.map((n,i)=>[n,i]));
function sortPhotos(rows){
  if(state.sort==='new')return rows.sort(latest);
  if(state.sort==='old')return rows.sort((a,b)=>!a.date||!b.date?latest(a,b):latest(b,a));
  // Mix different dates deterministically, keeping the opening selection first.
  const mixed=p=>rank.get(p.n)??(chosen.length+((p.n*3061)%5101));
  return rows.sort((a,b)=>mixed(a)-mixed(b));
}
function url(obj){
  const {view='gallery',...rest}=obj;
  const query=new URLSearchParams(Object.entries(rest).filter(([_,v])=>v!==undefined&&v!==null&&v!=='')).toString();
  return '#'+view+(query?'?'+query:'');
}
function readState(){
  const [name,params]=location.hash.slice(1).split('?');
  const data={view:['gallery','map','timeline','people','favorites'].includes(name)?name:'gallery'};
  for(const [key,v] of new URLSearchParams(params))if(['person','date','from','to','sort','q','place','year','photo'].includes(key)&&v)data[key]=v;
  if(data.person==='2')data.person='unknown'; // Keep old bookmarks to these six files working.
  return data;
}
function navigate(obj,scroll=true){
  if(sheet.open)sheet.close();
  if(viewer.open)hideViewer();
  history.pushState(null,'',url(obj));state=readState();render(scroll);
}
function filterBy(update){
  const view=['favorites','map'].includes(state.view)?state.view:'gallery';
  navigate({...state,view,photo:null,year:null,...update});
}
function activateHero(i){
  heroAt=(i+highlights.length)%highlights.length;
  const p=byIndex.get(highlights[heroAt]);
  $('#banner').innerHTML=img(p,2048,true);
  $('#banner').dataset.scene=heroAt;
  $('#caption').innerHTML=icon('camera')+creditLabel(p)+'<span>·</span>'+dateText(p.date);
  $('#dots').innerHTML=highlights.map((_,j)=>`<button data-slide="${j}" aria-label="תמונה ${j+1}" aria-pressed="${j===heroAt}"></button>`).join('');
}
function playHero(flag){
  clearInterval(heroTimer);heroTimer=null;
  if(flag)heroTimer=setInterval(()=>{if(!document.hidden&&!viewer.open&&!sheet.open)activateHero(heroAt+1);},6000);
  $('#hero-play').innerHTML=icon(flag?'pause':'play');
  $('#hero-play').title=flag?'עצירת מצגת השער':'הפעלת מצגת בשער';
  $('#hero-play').setAttribute('aria-label',$('#hero-play').title);
}
function tile(p){
  const text=dateText(p.date);
  return `<article class="tile" style="--ratio:${Math.max(.73,Math.min(1.85,p.w/p.h)).toFixed(4)}">
    <button class="photo-hit" data-open="${p.n}" aria-label="פתיחת תמונה · ${text} · ${creditLabel(p)}">
      ${img(p)}<span class="by"><strong>${text}</strong><span>${creditLabel(p)}</span></span>
    </button>
    ${labelButton('שמירה','heart','data-like="'+p.n+'"','save circle')}</article>`;
}
function drawGrid(){
  const grid=$('#result');grid.className='grid '+density;
  shown=0;grid.innerHTML='';
  if(!results.length){
    const empty=state.view==='favorites'&&!saved.size;
    grid.innerHTML=`<div class="empty">${icon(empty?'heart':'search')}<h2>${empty?'כאן יופיעו התמונות ששמרתם':'לא נמצאו תמונות מתאימות'}</h2><p>${empty?'לחיצה על הלב בתמונה תוסיף אותה לאוסף האישי בדפדפן הזה.':'נסו טווח תאריכים אחר או הסירו מסנן.'}</p><button class="primary" data-clear>${empty?'לגלריה':'ניקוי מסננים'}</button></div>`;
  }
  appendGrid();
}
function appendGrid(until=shown+40){
  if(!results.length)return;
  const limit=Math.min(until,results.length);
  $('#result').insertAdjacentHTML('beforeend',results.slice(shown,limit).map(tile).join(''));shown=limit;
  $('#more').innerHTML=shown<results.length?`<button id="load-more" class="outline">טעינת תמונות נוספות ${icon('down')}</button><span>${number(shown)} מתוך ${number(results.length)}</span>`:'';
  markFavorites();
}
function dateFilterTitle(){
  if(state.from&&state.to)return dateText(state.from)+' – '+dateText(state.to);
  if(state.from)return 'החל מ־'+dateText(state.from);
  if(state.to)return 'עד '+dateText(state.to);
  if(!state.date)return '';
  const [y,m,d]=state.date.split('-');
  if(y==='none')return 'ללא תאריך';
  return d?dateText(state.date):m?months[m-1]+' '+y:y;
}
function filterButtons(){
  const pills=[
    ['dates',dateFilterTitle()],
    ['person',state.person==='unknown'?uncredited:photographers.find(o=>String(o.owner)===state.person)?.name],
    ['q',state.q?'״'+state.q+'״':''],
    ['place',state.place==='mine'?'המיקומים שלי':subjects.find(t=>t.id===state.place)?.name]
  ].filter(a=>a[1]);
  const title=state.view==='favorites'?'תמונות שמורות':state.view==='map'?'המפה':pills.length?'תוצאות הסינון':'גלריית התמונות';
  const count=number(results.length);
  $('#tools').innerHTML=`<div class="tools-row">
    <div class="title"><h2>${title}</h2><span aria-live="polite">${count}</span></div>
    <div class="controls">
      <button data-dates class="outline ${dateFilterTitle()?'on':''}">${icon('calendar')}<span>${dateFilterTitle()?'תאריך':'כל התאריכים'}</span>${icon('down')}</button>
      <button data-people class="outline ${state.person?'on':''}">${icon('camera')}<span>${state.person?'צלם':'כל הצלמים'}</span>${icon('down')}</button>
      <label class="sort">${icon('sort')}<select id="sort" aria-label="סדר התמונות">
        <option value="">סדר נבחר</option><option value="new">מהחדש לישן</option><option value="old">מהישן לחדש</option>
      </select>${icon('down')}</label>
      <div class="layouts">${labelButton('תמונות גדולות','gallery','data-size="standard" aria-pressed="'+(density==='standard')+'"')}${labelButton('תצוגה צפופה','grid','data-size="small" aria-pressed="'+(density==='small')+'"')}</div>
    </div></div>
    ${pills.length?`<div class="pills">${pills.map(([id,s])=>`<button data-remove="${id}">${html(s)}${icon('close')}</button>`).join('')}<button data-clear>ניקוי הכל</button></div>`:''}`;
  $('#sort').value=state.sort||'';
  $('#sort').onchange=e=>navigate({...state,sort:e.target.value},false);
}
function intro(title,sub){$('#heading').innerHTML=`<h1>${title}</h1><p>${sub}</p>`;}
function timeline(){
  intro('ציר הזמן','כל יום צילום הוא אלבום. בחרו שנה ויום כדי לראות את התמונות בסדר שבו צולמו.');
  const year=state.year||'all';
  $('#tools').innerHTML=`<div class="pills years">${['all',...years,'none'].map(y=>`<button data-year="${y}" aria-pressed="${y===year}">${y==='all'?'כל השנים':y==='none'?'ללא תאריך':y}</button>`).join('')}</div>`;
  let month='';
  $('#result').className='timeline';
  const dates=year==='none'?['']:days.filter(d=>year==='all'||d.startsWith(year));
  $('#result').innerHTML=dates.map(date=>{
    const group=date.slice(0,7),[y,m,d]=date.split('-');
    const name=group===month?'':`<h3>${months[+m-1]} ${y}</h3>`;
    month=group;
    const all=photos.filter(p=>p.date===date).sort((a,b)=>(rank.get(a.n)??999)-(rank.get(b.n)??999)||b.w/b.h-a.w/a.h);
    const list=all.slice(0,3);
    return name+`<button class="day" data-day="${date||'none'}">
      <span class="day-pics count-${list.length}">${list.map(p=>img(p)).join('')}</span>
      <strong>${date?dateText(date):'ללא תאריך'}</strong><span>${date?'יום '+dayName(date)+' · ':''}${all.length===1?'תמונה אחת':number(all.length)+' תמונות'}</span>
      ${icon('arrow')}</button>`;
  }).join('')+(year==='all'?'<button class="outline" data-year="none">לתמונות ללא תאריך</button>':'');
}
function people(){
  intro('צלמים','בחרו צלם כדי לעיין באוסף שלו. בפרטי כל תמונה אפשר לראות גם את הקרדיט שנשמר בקובץ.');
  $('#result').className='people';
  $('#result').innerHTML=photographers.map(o=>{
    const set=photos.filter(p=>seriesFor(p)===o),total=new Set(set.map(p=>p.date).filter(Boolean)).size;
    return `<button class="person" data-person="${o.owner}">
      <span class="portrait">${img(byIndex.get(o.cover))}</span>
      <span class="strip">${o.samples.map(n=>img(byIndex.get(n))).join('')}</span>
      <span class="person-line"><strong>${o.name}</strong>${icon('arrow')}</span>
      <span class="muted">${number(set.length)} תמונות · ${total?total+' ימי צילום':'ללא תאריך צילום'}</span>
    </button>`;
  }).join('');
  $('#extra').innerHTML='<button data-about class="textlink">איך נקבע השיוך לצלמים? '+icon('info')+'</button>';
}
function render(scroll=true){
  if(boardMap){boardMap.remove();boardMap=null;}
  const v=state.view;
  document.body.dataset.view=v;
  $$('[data-view]').forEach(el=>{if(el.dataset.view===v)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');});
  $('#hero').hidden=!(v==='gallery'&&!state.date&&!state.from&&!state.to&&!state.q&&!state.place&&state.person===undefined);
  if($('#hero').hidden)playHero(false);
  for(const sel of ['#heading','#tools','#extra','#more','#result'])$(sel).innerHTML='';
  $('#result').className='';shown=0;
  results=sortPhotos(photos.filter(p=>match(p)));
  if(v==='timeline')timeline();
  else if(v==='people')people();
  else{
    filterButtons();
    if(v==='map')renderMap();
    drawGrid();
  }
  markFavorites();
  if(scroll)window.scrollTo({top:0,behavior:'instant'});
}

function openSheet(title,body,cls=''){
  sheet.className=cls;
  sheet.innerHTML=`<div class="sheet-head"><h2 id="sheet-title">${title}</h2>${labelButton('סגירה','close','data-dismiss')}</div><div class="sheet-body">${body}</div>`;
  if(!sheet.open)sheet.showModal();
}
function dateSheet(year=state.date?.slice(0,4)||'all'){
  const shortcuts=['all',...years,'none'];
  openSheet('בחירת תאריך',`<form id="range"><div class="range">
    <label>מתאריך<input type="date" dir="ltr" min="${days.at(-1)}" max="${days[0]}" value="${html(state.from||'')}" name="from"></label>
    <label>עד תאריך<input type="date" dir="ltr" min="${days.at(-1)}" max="${days[0]}" value="${html(state.to||'')}" name="to"></label>
    <button class="primary">סינון</button></div></form>
    <div class="pills years">${shortcuts.map(y=>`<button data-yr="${y}" aria-pressed="${y===year}">${y==='all'?'הכל':y==='none'?'ללא תאריך':y}</button>`).join('')}</div>
    <div class="date-list">
    ${year!=='none'?`<button data-day="${year==='all'?'':year}"><strong>${year==='all'?'כל התאריכים':'כל שנת '+year}</strong>${icon('left')}</button>`:''}
    ${(year==='none'?['']:days.filter(d=>year==='all'||d.startsWith(year))).map(d=>`<button data-day="${d||'none'}"><span>${d?'יום '+dayName(d)+' · ':''}${dateText(d)}</span><small>${counts.get(d)} תמונות</small></button>`).join('')}</div>`);
  $('#range').onsubmit=e=>{
    e.preventDefault();const {from,to}=e.target.elements;
    if(from.value&&to.value&&from.value>to.value){to.setCustomValidity('תאריך הסיום קודם לתאריך ההתחלה');to.reportValidity();return;}
    filterBy({date:null,from:from.value,to:to.value});
  };
  $('#range').oninput=()=>$('#range').elements.to.setCustomValidity('');
}
function photographerSheet(){
  openSheet('בחירת צלם',`<div class="option-list"><button data-person="">כל הצלמים ${icon('people')}</button>
    ${photographers.map(o=>`<button data-person="${o.owner}">${img(byIndex.get(o.cover))} <span>${o.name}<small>${number(photos.filter(p=>seriesFor(p)===o).length)} תמונות</small></span>${state.person==o.owner?icon('check'):icon('left')}</button>`).join('')}
    ${uncreditedCount?`<button data-person="unknown"><span>${uncredited}<small>${number(uncreditedCount)} תמונות</small></span>${state.person==='unknown'?icon('check'):icon('left')}</button>`:''}
    </div><p class="hint">השיוך מבוסס על סדרות הצילום. פרטי הקרדיט המקוריים זמינים בחלון התמונה.</p>`);
}
function search(){
  openSheet('חיפוש בארכיון',`<form id="find"><input type="search" value="${html(state.q||'')}" aria-label="חיפוש" placeholder="שם, תאריך, שם קובץ או נושא…" autofocus><button class="primary">חיפוש</button></form>
    <p class="hint">נסו שם של צלם, חודש ושנה, דגם מצלמה או נושא מתוך מבחר שתויג ידנית.</p>
    <div class="pills">${['אילן שריף','עמוס גיל','יוני 2024','דגלים','מגפון','שלטים','תופים','גשם','נרות','הספרייה הדמוקרטית','אופניים'].map(t=>`<button data-term="${t}">${t}</button>`).join('')}</div><div id="found"></div>`);
  const input=$('#find input');
  function suggest(){
    const q=input.value.trim();
    const hits=photos.filter(p=>match(p,{q}));
    $('#found').innerHTML=q?`<p>${number(hits.length)} תמונות</p><div class="strip">${hits.slice(0,3).map(p=>img(p)).join('')}</div>`:'';
  }
  $('#find').onsubmit=e=>{e.preventDefault();navigate({view:'gallery',q:input.value.trim()});};
  input.oninput=suggest;
  $('[data-term]').parentNode.onclick=e=>{if(e.target.dataset.term)navigate({view:'gallery',q:e.target.dataset.term});};
  input.focus();suggest();
}
function about(){
  openSheet('צומת כרכור · על הארכיון',`<div class="about">
    <p>ארכיון מצולם של המחאה בצומת כרכור. דגלים, שלטים, פנים ומפגשים לאורך ${days.length} ימי צילום מתועדים.</p>
    <h3>צלמים וקרדיטים</h3><p>זיהינו את סדרות הצילום בעזרת פרטי היוצר בקבצים ודגימות של חשבונות ההעלאה ב־Drive. תמונות שאין להן שיוך לצלם נשארות בגלריה תחת ״ללא קרדיט צילום״.</p>
    ${photographers.map(o=>`<p>${o.name} · <bdi>${o.handle}</bdi></p>`).join('')}
    <h3>תאריכים ומקומות</h3><p>התאריכים והשעות נקראו מהמצלמה. לשישה קבצים חסר תאריך צילום. קבצים זהים מופיעים פעם אחת בגלריה. לא נמצאו תגיות GPS. סמני המפה מתייחסים לנקודות ציון שנראות בתמונות. מיקומים שתוסיפו ותמונות שתשמרו יישארו רק בדפדפן הזה.</p>
    <h3>מקור ושימוש</h3><p>הזכויות בתמונות שמורות ליוצרים. לפני פרסום חוזר יש לבדוק את ההרשאה עם בעלי הזכויות.</p>
    <a href="https://drive.google.com/drive/folders/1vQzoyjGyXslWJ9C6fJpXLYohAutfWU_v" rel="noopener" target="_blank">תיקיית המקור ב־Drive ${icon('link')}</a>
    <p>נתוני המפה © <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">תורמי OpenStreetMap</a> · ODbL</p></div>`);
}
function startArchive(){
  $('#stats').innerHTML=`<span>${icon('big')}${number(photos.length)} תמונות</span><span>${icon('calendar')}${days.length} ימי צילום</span><span>${icon('people')}${photographers.length} צלמים</span>`;
  activateHero(0);
  $('#hero-next').onclick=()=>activateHero(heroAt+1);$('#hero-prev').onclick=()=>activateHero(heroAt-1);
  $('#hero-play').onclick=()=>playHero(!heroTimer);
  $('#hero-open').onclick=$('#banner').onclick=()=>openViewer(byIndex.get(highlights[heroAt]));
  $('#search').onclick=search;
  sheet.onclick=e=>{if(e.target===sheet&&e.target===e.currentTarget){
    const b=sheet.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)sheet.close();
  }};
  document.addEventListener('click',e=>{
    const el=e.target.closest('button,a');if(!el||e.ctrlKey||e.metaKey||e.shiftKey)return;
    const d=el.dataset;
    if('home' in d||d.view){e.preventDefault();navigate({view:d.view||'gallery'});}
    else if('dismiss' in d)sheet.close();
    else if('about' in d)about();
    else if('up' in d)window.scrollTo({top:0,behavior:'smooth'});
    else if(d.slide!=null)activateHero(+d.slide);
    else if('dates' in d)dateSheet();
    else if('people' in d)photographerSheet();
    else if('day' in d)filterBy({date:d.day,from:null,to:null,sort:d.day?'old':null});
    else if('person' in d)filterBy({person:d.person});
    else if(d.yr)dateSheet(d.yr);
    else if(d.year)navigate({view:'timeline',year:d.year});
    else if(d.remove){const v=d.remove==='dates'?{date:null,from:null,to:null}:{[d.remove]:null};navigate({...state,...v});}
    else if('clear' in d)navigate({view:state.view==='favorites'&&!saved.size?'gallery':state.view});
    else if(d.size){
      density=d.size;saveLocal('layout',density);
      $('#result').className='grid '+density;
      $$('[data-size]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.size===density));
    } else if(el.id==='load-more')appendGrid();
    else if(el.id==='to-top')$('#tools').scrollIntoView({behavior:'smooth'});
    else if(d.open)openViewer(byIndex.get(+d.open));
    else if(d.like)like(byIndex.get(+d.like));
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='/'&&!viewer.open&&!sheet.open&&!/input|textarea|select/i.test(e.target.tagName)){e.preventDefault();search();}
  });
  window.addEventListener('scroll',()=>$('#to-top').hidden=scrollY<900,{passive:true});
  // With a keyboard the button remains available. Scrolling gets the next batch automatically.
  const loader=new IntersectionObserver(([entry])=>{
    if(entry.isIntersecting && !viewer.open && !sheet.open && shown>0 && shown<results.length &&
       window.scrollY>0 && ['gallery','favorites','map'].includes(state.view))appendGrid();
  },{rootMargin:'0px 0px 280px 0px'});
  loader.observe($('#more'));
  function sync(){
    if(sheet.open)sheet.close();
    const obj=readState(),image=byId.get(obj.photo);
    const previous=state;state=obj;
    const base=v=>url({...v,photo:null});
    if(viewer.open&&!image)hideViewer();
    if(!previous.view||base(previous)!==base(obj)||obj.view==='favorites')render(false);
    if(image)openViewer(image,false);
  }
  window.addEventListener('popstate',sync);
  sync();
}

function measureTiles(){
  const grid=$('#result');
  if(!grid.classList.contains('grid'))return;
  const style=getComputedStyle(grid),gap=parseFloat(style.columnGap),cols=+style.getPropertyValue('--cols');
  const width=(grid.clientWidth-gap*(cols-1))/cols;
  grid.querySelectorAll('.tile').forEach(t=>t.style.gridRowEnd='span '+Math.ceil(width/Number(t.style.getPropertyValue('--ratio'))+gap));
}
new ResizeObserver(measureTiles).observe($('#content'));
new MutationObserver(measureTiles).observe($('#result'),{childList:true});
