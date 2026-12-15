'use strict'
const $ = (selector, root=document) => root.querySelector(selector)
const $$ = (selector, root=document) => [...root.querySelectorAll(selector)]
const escapeText = value=>String(value).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const avatar = (id=0,size=42)=>`<span aria-hidden="true" class="avatar" style="--s:${size}px;background-position:${id%4*100/3}% ${Math.floor(id/4)*100/3}%"></span>`
const asset = name=>name.startsWith('blob:')?name:`assets/images/${name}.${['bread','cat','grove'].includes(name)?'jpg':'webp'}`
const thumb = (name, cls='')=>`<img class="thumb ${cls}" src="${asset(name)}" alt="">`
const ib = (act,label,ico,key='',size=21,cls='',solid=false)=>`<button type="button" aria-label="${label}" title="${label}" class="ib ${cls}" data-act="${act}" data-key="${key}">${icon(ico,size,solid)}</button>`
const action = (act,label,ico='',key='',cls='')=>`<button type="button" class="btn ${cls}" data-act="${act}" data-key="${key}">${ico?icon(ico,19):''}${label}</button>`
const person = id=>`<button type="button" class="person" data-act="profile" data-key="${id}">${avatar(id)}<span><b>${people[id].name}</b><small>${people[id].city}</small></span></button>`
const postById = id=>posts.find(p=>p.id===Number(id))
const modal = $('#modal'), popup=$('#popup'), main=$('#main')
const tabs = ['הכול','חברים','קבוצות']
const navItems = [
  ['home','דף הבית'],['users','חברים'],['groups','קבוצות'],['globe','גלובוס החברים'],['sun','העדכון היומי'],['book','שמורים']
]
let page='home', scope='', filter=0, reverse=false, notices=true, showPlace=false
let toastTimer, popupAnchor, lightboxId, lightboxIndex, composing
const crumb = name=>`<i class="dot" style="width:3px;height:3px"></i>${name}`
function toast(message){
  $('#toast').textContent=message
  $('#toast').classList.add('show')
  clearTimeout(toastTimer)
  toastTimer=setTimeout(()=>$('#toast').classList.remove('show'),2600)
}
function renderHeader(){
  $('#top').innerHTML=`
  <button class="brand" data-act="go" data-key="home"><img src="assets/tree.svg" alt="">הרשת החופשית</button>
  <button class="searchbar" data-act="search" aria-label="חיפוש">${icon('search',20)}<span>חיפוש אנשים, קבוצות ופוסטים</span><kbd>/</kbd></button>
  <div class="tools">
    ${ib('search','חיפוש','search','',22,'mobile-search')}
    <button class="ib" data-act="messages" aria-label="הודעות${unread.size?', '+unread.size+' חדשות':''}" title="הודעות">${icon('chat',23)}${unread.size?`<b class="badge">${unread.size}</b>`:''}</button>
    <button class="ib" data-act="notices" aria-label="התראות" title="התראות">${icon('bell',23)}${notices?'<b class="badge point"></b>':''}</button>
    <div class="vline"></div>
    <button data-act="account" class="account" aria-label="תפריט אישי">${avatar(0,39)}<span>${people[0].name}</span>${icon('down',16)}</button>
  </div>`
}
function navButton(id,name) {
  const active = page===id || (page==='group'&&id==='groups')
  return `<button data-act="go" data-key="${id}" ${active?'aria-current="page"':''}>${icon(id,22,active&&id==='home')}${name}</button>`
}
function renderSide(){
  $('#side').innerHTML=`<nav class="primary" aria-label="תפריט ראשי">${navItems.map(([id,name])=>navButton(id,name)).join('')}</nav>
    <section class="shortcuts">
      <div class="side-title"><h2>הקבוצות שלי</h2>${ib('go','כל הקבוצות','left','groups',18)}</div>
      ${groups.map((g,i)=>g.member?`<button class="shortcut ${page==='group'&&i===scope?'chosen':''}" data-act="group" data-key="${i}">${thumb(g.pic)}${g.name}</button>`:'').join('')}
    </section>
    <footer><img class="grove" src="assets/village.svg" alt=""><strong>נולדה בפרדס חנה־כרכור</strong>
      <div><button data-act="about">על הרשת</button> · <button data-act="privacy">פרטיות</button> · <button data-act="prefs">העדפות</button></div>
    </footer>`
  $('#mobile').innerHTML=navButton('home','בית')+navButton('users','חברים')+
    `<button class="mobile-add" data-act="compose" aria-label="פוסט חדש">${icon('plus',25)}</button>`+navButton('sun','העדכון')+`<button data-act="menu">${icon('menu')}עוד</button>`
}
function eventRow(e,i){
  return `<button class="event-row" data-act="event" data-key="${i}">${thumb(e.pic)}
    <span><strong>${e.name}</strong><small>${e.day} · <bdi>${e.time}</bdi></small><small>${e.place}</small></span>
    ${attending.has(i)?icon('check',17):''}</button>`
}
function renderDiscover(){
  $('#discover').innerHTML=`<section class="card world">
    <div class="card-title"><h2>${icon('globe',21)}גלובוס החברים</h2>${ib('go','פתיחת הגלובוס','expand','globe',17)}</div>
    ${globeView(true)}
    <button data-act="go" data-key="globe" class="widget-link">לגלובוס המלא ${icon('arrow',17)}</button>
  </section>
  <section class="card local">
    <div class="card-title"><h2>${icon('calendar',21)}קורה במושבה</h2></div>
    ${events.slice(0,3).map(eventRow).join('')}
    <button data-act="go" data-key="sun" class="widget-link">לכל האירועים ${icon('arrow',17)}</button>
  </section>`
  drawGlobe($('#discover .planet'))
}
function composer(group){
  return `<section class="card composer" aria-label="כתיבת פוסט">
    <button data-act="profile" data-key="0" aria-label="הפרופיל שלי">${avatar(0,45)}</button>
    <button class="prompt" data-act="compose">${group?'מה נשתף בקבוצה?':'מה חדש, עידו?'}</button>
    ${ib('compose','צירוף תמונה','photo','image',22,'add-photo')}
    ${ib('compose','הוספת אימוג׳י','smile','emoji',22,'add-smile')}
    <div class="vline"></div>
    ${action('compose','פוסט חדש','plus','','primary-btn')}
  </section>`
}
function feedTools(){
  return `<div class="feed-tools"><div class="tabs" role="group" aria-label="סינון פוסטים">
    ${tabs.map((t,i)=>`<button data-act="filter" data-key="${i}" aria-pressed="${i===filter}">${t}</button>`).join('')}
    </div><button class="sort" data-act="sort">${icon('sort',18)}${reverse?'מהישן לחדש':'מהחדש לישן'}${icon('down',14)}</button></div>`
}
function gallery(p) {
  const idx=slides.get(p.id)||0, multi=p.pics.length>1
  return `<div class="gallery" data-gallery="${p.id}">
    <button class="open-photo" data-act="lightbox" data-key="${p.id}" aria-label="הגדלת התמונה">
      <img ${p.id===1?'fetchpriority="high"':'loading="lazy"'} alt="${photos[p.pics[idx]]||'תמונה שצורפה לפוסט'}" src="${asset(p.pics[idx])}">
    </button>
    ${multi?`<span class="counter"><bdi>${idx+1}/${p.pics.length}</bdi> ${icon('layers',15)}</span>
    <div class="dots">${p.pics.map((_,i)=>`<button aria-label="תמונה ${i+1}" aria-pressed="${i===idx}" data-act="slide" data-key="${p.id}:${i}"></button>`).join('')}</div>
    ${ib('step','לתמונה הבאה','left',p.id+':1',21,'next')+ib('step','לתמונה הקודמת','right',p.id+':-1',21,'prev')}`:''}
  </div>`
}
function comments(p){
  return `<div class="comments">${p.comments.map(([i,msg])=>`<div class="comment">
    <button data-act="profile" data-key="${i}" aria-label="${people[i].name}">${avatar(i,34)}</button>
    <div><b>${people[i].name}</b><p dir="auto">${escapeText(msg)}</p></div></div>`).join('')}
    <form data-kind="comment" data-key="${p.id}">${avatar(0,34)}
      <input type="text" name="body" dir="auto" value="${escapeText(draftComments.get(p.id)||'')}" placeholder="כתיבת תגובה…" aria-label="תגובה" required>
      <button aria-label="פרסום תגובה" class="ib">${icon('send',19)}</button>
    </form></div>`
}
function actions(p){
  const liked=reactions.get(p.id), marked=saved.has(p.id)
  return `<div class="actions">
    <div class="feel">
      <button class="act ${liked?'liked':''}" aria-label="${liked?'ביטול רגש':'אהבתי'}" aria-pressed="${!!liked}" data-act="like" data-key="${p.id}">
        ${liked?face(liked).outerHTML:icon('heart',22)}${p.hearts+Number(!!liked)||'אהבתי'}
      </button>
      ${ib('feel','בחירת רגש','down',p.id,13,'feel-more')}
    </div>
    <button class="act" data-act="thread" data-key="${p.id}" aria-expanded="${openThreads.has(p.id)}">${icon('comment',21)}${p.comments.length||''} ${p.comments.length>1?'תגובות':'תגובה'}</button>
    <button class="act" data-act="share" data-key="${p.id}">${icon('share',21)}שיתוף</button>
    ${ib('save',marked?'הסרה מהשמורים':'שמירת פוסט','book',p.id,22,marked?'saved':'',marked)}
  </div>`
}
function post(p) {
  const a=p.author, group=groups[p.group]
  return `<article class="card post" id="post-${p.id}">
    <div class="post-head">
      <button data-act="profile" data-key="${a}" aria-label="${people[a].name}">${avatar(a,46)}</button>
      <div class="byline">
        <div><button class="author" data-act="profile" data-key="${a}">${people[a].name}</button>
          ${group?`${icon('left',15)}<button class="group-name" data-act="group" data-key="${p.group}">${group.name}</button>`:''}</div>
        <div class="meta">${p.time}${crumb(group?icon('lock',13)+'קבוצה':p.public?icon('globe',14)+'ציבורי':icon('users',15)+'חברים')}
        ${p.location?crumb(icon('pin',14)+escapeText(p.location)):''}</div>
      </div>
      ${ib('more','אפשרויות נוספות','more',p.id,22)}
    </div>
    ${p.text?`<p class="copy" dir="auto">${escapeText(p.text)}</p>`:''}
    ${p.pics?gallery(p):''}${actions(p)}${openThreads.has(p.id)?comments(p):''}
  </article>`
}
function feedList(list){
  return list.map(post).join('')+`<div class="end">${icon('leaf',18)}${list.length?'הגעת לסוף הפיד':'אין כאן פוסטים כרגע'}</div>`
}
function home(){
  let list=posts.filter(p=>filter===0||(filter===1?p.group==null:p.group!=null))
  if(reverse) list.reverse()
  return composer()+feedTools()+feedList(list)
}
