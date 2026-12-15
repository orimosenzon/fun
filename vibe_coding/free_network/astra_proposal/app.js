
function heading(title,desc=''){
  return `<div class="heading">${ib('back','חזרה','back')}<div><h1>${title}</h1>${desc?`<small>${desc}</small>`:''}</div></div>`
}
function personRow(id,locate=false){
  return `<div class="person-row">${person(id)}
    ${locate?ib('locate','הצגה על הגלובוס','pin',id):ib('chat','כתיבת הודעה','chat',id)}</div>`
}
function friendsPage(){
  return `<section class="card panel">${heading('חברים','15 חברים ברשת')}
    <label class="input">${icon('search',19)}<input id="friend-search" aria-label="חיפוש בחברים" placeholder="חיפוש לפי שם או יישוב"></label>
    <div class="list" id="friend-list">${friendList('')}</div></section>`
}
function friendList(q){
  return people.map((p,i)=>i&&(p.name+' '+p.city).includes(q)?personRow(i):'').join('')||empty('לא נמצאו חברים מתאימים')
}
function groupRow(g,i){
  return `<button class="result" data-act="group" data-key="${i}">${thumb(g.pic)}<span><b>${g.name}</b>
    <small>${g.count} חברים</small></span>${icon('left',17)}</button>`
}
function groupList(member){
  return groups.map((g,i)=>g.member===member?groupRow(g,i):'').join('')||empty(member?'כאן יופיעו הקבוצות שלך':'הצטרפת לכל הקבוצות')
}
function groupsPage(){
  return `<section class="card panel">${heading('הקבוצות שלי')}${groupList(true)}</section>
    <section class="card panel"><h2>עוד קבוצות במושבה</h2>${groupList(false)}</section>`
}
function profilePage(group=false){
  const item=group?groups[scope]:people[scope]
  const list=posts.filter(p=>(group?p.group:p.author)===scope)
  return `<section class="card profile">
    <div class="cover"><img alt="" src="${asset(group?item.pic:'village')}">${ib('back','חזרה','back')}</div>
    <div class="profile-body">${group?thumb(item.pic):avatar(scope,88)}
      <h1>${item.name}</h1><small>${group?item.count+' חברים':item.city}</small>
      <p>${item.bio}</p>
      ${group?action('join',item.member?'חבר בקבוצה':'הצטרפות לקבוצה',item.member?'check':'plus',scope,item.member?'':'primary-btn')
        :scope===0?action('prefs','העדפות','settings'):action('chat','כתיבת הודעה','chat',scope,'primary-btn')}
    </div></section>
    ${(group&&item.member)||(!group&&!scope)?composer(group):''}
    ${list.length?feedList(list):empty('עדיין אין פוסטים להצגה')}`
}
function updatePage(){
  return `<section class="card panel updates">${heading('העדכון היומי','מה חדש אצל החברים ובמושבה')}
    <h2>אצל החברים</h2>
    <div class="people-updates">${[1,2,3,7,8].map((i,j)=>`<button data-act="go" data-key="post/${j+1}">${avatar(i,54)}
    <b>${people[i].name.split(' ')[0]}</b><small>${j===1?'בגינה':j===2?'מליסבון':'פוסט חדש'}</small></button>`).join('')}</div></section>
    <section class="card panel events"><h2>${icon('calendar')}קורה במושבה</h2>${events.map(eventRow).join('')}</section>
    <div class="end">${icon('check',16)}זה כל העדכון להיום</div>`
}
function globePage(){
  return `<section class="card panel big-globe">
    ${heading('גלובוס החברים','אפשר לגרור את הכדור וללחוץ על תמונה כדי לראות מי נמצא שם.')}
    ${globeView()}<div class="row">${action('locate','חזרה למרכז','globe','reset')}${action('visibility',showPlace?'המיקום שלי גלוי':'המיקום שלי מוסתר',showPlace?'eye':'lock')}</div>
    </section><section class="card panel"><h2>חברים על הגלובוס</h2>
    ${places.flatMap(([,ids])=>ids).map(i=>personRow(i,true)).join('')}</section>`
}
function renderMain(){
  let html=''
  switch(page){
    case 'home':html=home();break
    case 'users':html=friendsPage();break
    case 'groups':html=groupsPage();break
    case 'group':html=profilePage(true);break
    case 'profile':html=profilePage();break
    case 'globe':html=globePage();break
    case 'sun':html=updatePage();break
    case 'book':html=`<section class="card panel">${heading('פוסטים שמורים','רק לך יש גישה לרשימה הזאת')}</section>`
      +(saved.size?feedList(posts.filter(p=>saved.has(p.id))):empty('לחיצה על סמל הסימנייה בפוסט תוסיף אותו לכאן.'));break
    case 'post':{
      const p=postById(scope)
      html=heading('פוסט של '+people[p.author].name)+post(p)
      break
    }
  }
  main.innerHTML=html
  if(page==='globe') drawGlobe($('.planet',main))
  $('#discover').classList.toggle('no-globe',page==='globe')
  $('#discover').classList.toggle('no-local',page==='sun')
  document.title=($('.heading h1, .profile h1', main)?.textContent||'דף הבית')+' · הרשת החופשית'
}
function refreshPost(id){
  const el=$('#post-'+id)
  if(el) el.outerHTML=post(postById(id))
}
function readPage(){
  const [route,value]=location.hash.slice(1).split('/')
  scope=Number(value)
  page=navItems.some(([id])=>id===route)||(route==='group'&&groups[scope])||
    (route==='profile'&&people[scope])||(route==='post'&&postById(scope))?route:'home'
  if(page==='post')openThreads.add(scope)
  hidePopup()
  if(modal.open)modal.close()
  renderSide()
  renderMain()
}
function go(route){
  hidePopup()
  if(modal.open)modal.close()
  $('#toast').classList.remove('show')
  const current=location.hash.slice(1)||'home'
  if(current!==route){
    history.replaceState({...history.state,top:scrollY},'')
    history.pushState({child:true},'','#'+route)
  }
  readPage()
  window.scrollTo({top:0,behavior:'instant'})
  main.focus({preventScroll:true})
}
function back(){
  if(history.state?.child) history.back()
  else go('home')
}
history.scrollRestoration='manual'
window.addEventListener('popstate',()=>{
  readPage()
  window.scrollTo({top:history.state?.top||0,behavior:'instant'})
})

function empty(msg){return `<div class="empty">${msg}</div>`}
function hidePopup(){
  popupAnchor=null
  popup.hidden=true
  popup.replaceChildren()
}
function showPopup(btn,body,cls=''){
  if(popupAnchor===btn){hidePopup();return}
  popupAnchor=btn
  popup.innerHTML=body
  popup.className=cls
  popup.hidden=false
  const rect=btn.getBoundingClientRect(), gap=8
  const left=Math.max(10,Math.min(rect.x+rect.width/2-popup.offsetWidth/2,innerWidth-popup.offsetWidth-10))
  const top=rect.bottom+gap+popup.offsetHeight>innerHeight?rect.top-gap-popup.offsetHeight:rect.bottom+gap
  popup.style.left=left+'px'
  popup.style.top=Math.max(gap,top)+'px'
}
function showModal(title,content,cls=''){
  hidePopup()
  modal.className=cls
  modal.innerHTML=`<div class="modal-title"><h2 id="dialog-title">${title}</h2>${ib('close','סגירה','close')}</div>`+content
  if(!modal.open) modal.showModal()
  modal.scrollTop=0
  $('input:not([type=file]),textarea',modal)?.focus()
}
function searchResults(q){
  const results=people.map((p,i)=>p.name.includes(q)?person(i):'').join('')
  const foundGroups=groups.map((g,i)=>g.name.includes(q)?groupRow(g,i):'').join('')
  const foundPosts=q?posts.filter(p=>p.text.includes(q)).map(p=>`<button data-act="go" data-key="post/${p.id}" class="result">${avatar(p.author,36)}<span><b>${people[p.author].name}</b><small>${escapeText(p.text.slice(0,85))}</small></span></button>`).join(''):''
  return q?((results?'<h3>אנשים</h3>'+results:'')+
      (foundGroups?'<h3>קבוצות</h3>'+foundGroups:'')+
      (foundPosts?'<h3>פוסטים</h3>'+foundPosts:'')||empty('לא נמצאו תוצאות. אפשר לנסות שם או מילה אחרת.'))
    :'<h3>אנשים</h3>'+[1,4,2].map(person).join('')+'<h3>קבוצות</h3>'+groupList(true)
}
function search(){
  showModal('חיפוש ברשת',`<label class="input">${icon('search')}<input type="search" placeholder="חיפוש אנשים, קבוצות ופוסטים" aria-label="חיפוש ברשת" id="query" autocomplete="off"></label>
    <div class="results" id="results">${searchResults('')}</div>`)
}
function eventDialog(i) {
  const e=events[i], yes=attending.has(i)
  showModal(e.name,`<img src="${asset(e.pic)}" alt="" class="event-photo"><div class="info">
    <b>${icon('calendar',19)}${e.day} · <bdi>${e.time}</bdi></b>
    <b>${icon('pin',19)}${e.place}</b><p>${e.about}</p>
    ${action('attend',yes?'נרשמתי לאירוע · ביטול':'אני מגיע',yes?'check':'plus',i,yes?'':'primary-btn')}
    <small>אירוע לדוגמה. הבחירה נשמרת בהדגמה בלבד.</small></div>`)
}
function inbox(){
  showModal('הודעות',`<div class="results">${Object.entries(chats).map(([key,msgs])=>`
    <button class="result" data-act="chat" data-key="${key}">${avatar(key,44)}
      <span><b>${people[key].name}</b><small>${escapeText(msgs.at(-1)[1])}</small></span>
      ${unread.has(+key)?'<i class="unread"></i>':''}</button>`).join('')}</div>`)
}
function chat(i){
  unread.delete(i)
  renderHeader()
  chats[i]??=[]
  showModal(people[i].name,`<div class="chat-top">${action('messages','לכל ההודעות','back')}${person(i)}</div>
    <div class="chat-log">${chats[i].map(([id,msg])=>`<div class="bubble ${!id?'mine':''}" dir="auto">${escapeText(msg)}</div>`).join('')||empty('כאן תתחיל השיחה')}</div>
    <form data-kind="chat" data-key="${i}"><input name="body" required placeholder="כתיבת הודעה…" aria-label="כתיבת הודעה" dir="auto"><button class="ib" aria-label="שליחה">${icon('send')}</button></form><small class="hint">שיחת הדגמה מקומית</small>`)
  $('.chat-log').scrollTop=$('.chat-log').scrollHeight
}
function notifications(){
  notices=false
  renderHeader()
  showModal('התראות',`<div class="results">
    ${[[3,'תמר כהן הגיבה לפוסט שלך','לפני 8 דקות','post/6'],[2,'יואב רז פרסם בגינה הקהילתית','לפני 46 דקות','post/2'],[1,'נועה ברק שיתפה תמונות מחוף דור','היום','post/1']].map(([id,title,when,route])=>`<button class="result" data-act="go" data-key="${route}">${avatar(id)}<span><b>${title}</b><small>${when}</small></span></button>`).join('')}</div>`)
}
function preferences(){
  showModal('העדפות',`<div class="info"><h3>תצוגת הפיד</h3>
    <label><input type="checkbox" id="large" ${document.body.classList.contains('large')?'checked':''}> טקסט גדול בפוסטים</label>
    <label><input type="checkbox" id="old" ${reverse?'checked':''}> הצגת פוסטים ישנים תחילה</label>
    <h3>מיקום</h3>${action('visibility',showPlace?'המיקום שלי גלוי לחברים':'המיקום שלי מוסתר',showPlace?'eye':'lock')}
    <small>ההעדפות מתאפסות ברענון ההדגמה.</small></div>`)
}

