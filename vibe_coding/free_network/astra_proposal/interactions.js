'use strict'
const emojis = ['🌿','🍊','❤️','😊','🙌','🌊','☀️','✨','👏','🥰','🤗','😂','🏡','📷','🌱','🌻']
function reach(){
  const audience=$('#audience').value
  return audience==='friends'?'הפוסט יופיע בפיד של כל 15 החברים שלך.':
    audience==='public'?'כל מי שיקבל קישור יוכל לקרוא את הפוסט.':
    `הפוסט יופיע בפיד של ${groups[audience].count-1} החברים האחרים בקבוצה.`
}
const drafts=new Map()
function writePost(mode){
  const group=page==='group'&&groups[scope].member?scope:undefined
  const target=group??'friends'
  composing=drafts.get(target)||{target,body:'',audience:target}
  showModal('פוסט חדש',`<form class="writer" data-kind="post">
    <div class="person-row"><div class="person">${avatar()}<b>${people[0].name}</b></div>
      <select id="audience" aria-label="מי יראה את הפוסט">
        <option value="friends">חברים בלבד</option><option value="public">ציבורי</option>
        ${groups.map((g,i)=>g.member?`<option value="${i}">${g.name}</option>`:'').join('')}
      </select>
    </div>
    <textarea name="body" aria-label="תוכן הפוסט" placeholder="מה חדש, עידו?" dir="auto" maxlength="5000"></textarea>
    <div class="attach" hidden></div>
    <input id="local-image" type="file" accept="image/png,image/jpeg,image/webp,image/gif" hidden>
    <label id="location" class="input" hidden>${icon('pin',18)}<input maxlength="60" name="place" aria-label="שם המקום" placeholder="שם המקום"></label>
    <div class="emoji" hidden>${emojis.map((e,i)=>action('insert',e,'',i)).join('')}</div>
    <div class="additions">${action('upload','תמונה','photo')+action('emoji','אימוג׳י','smile')+action('location','מיקום','pin')}</div>
    <div class="form-foot"><div><small id="reach" aria-live="polite"></small><small>פרסום מקומי עד לרענון הדף.</small></div>
      <button class="btn primary-btn" id="publish">פרסום</button></div>
  </form>`)
  $('.writer textarea').value=composing.body
  $('#audience').value=composing.audience
  if($('#audience').selectedIndex<0) $('#audience').value=target
  if(composing.location){
    $('#location').hidden=false
    $('#location input').value=composing.location
  }
  if(composing.url) previewImage()
  updateWriter()
  if(mode==='emoji')$('.emoji').hidden=false
  if(mode==='image')$('#local-image').click()
}
function updateWriter(){
  composing.body=$('.writer textarea').value
  composing.location=$('#location input').value
  composing.audience=$('#audience').value
  drafts.set(composing.target,composing)
  $('#reach').textContent=reach()
  $('#publish').disabled=!composing.body.trim()&&!composing.url
}
function previewImage(){
  $('.attach').hidden=!composing.url
  $('.attach').innerHTML=composing.url?`<img src="${composing.url}" alt="התמונה שצורפה">${ib('remove-image','הסרת התמונה','close')}`:''
}
function publish(){
  if(!composing.body.trim()&&!composing.url)return
  const p={id:posts.length+1,time:'עכשיו',author:0,text:composing.body.trim(),comments:[],hearts:0,location:composing.location.trim()}
  if(composing.url)p.pics=[composing.url]
  if(composing.audience==='public')p.public=true
  if(groups[composing.audience])p.group=+composing.audience
  posts.unshift(p)
  drafts.delete(composing.target)
  filter=0
  if(p.group!==undefined)go('group/'+p.group)
  else go(reverse?'post/'+p.id:'home')
  toast('הפוסט נוסף להדגמה')
}
function showImage(id,idx) {
  const p=postById(id)
  const n=p.pics.length
  lightboxId=id
  lightboxIndex=(idx+n)%n
  const name=p.pics[lightboxIndex]
  showModal(people[p.author].name,`<img alt="${photos[name]||'תמונה מהפוסט'}" src="${asset(name)}">
    ${n>1?ib('photo-step','לתמונה הבאה','left',1,22,'next')+
      ib('photo-step','לתמונה הקודמת','right',-1,22,'prev')+`<bdi>${lightboxIndex+1} / ${n}</bdi>`:''}`,'lightbox')
  switchSlide(id,lightboxIndex)
}
function switchSlide(id,idx){
  const p=postById(id), strip=$('[data-gallery="'+id+'"]')
  if(!strip)return
  const n=p.pics.length
  slides.set(id,(idx+n)%n)
  strip.outerHTML=gallery(p)
}
function toggle(set,id){
  if(set.has(id)) set.delete(id)
  else set.add(id)
}
function savePost(id){
  toggle(saved,id)
  if(page==='book') renderMain()
  else refreshPost(id)
  toast(saved.has(id)?'הפוסט נוסף לשמורים':'הפוסט הוסר מהשמורים')
}
function react(id,kind){
  if(!kind||kind===reactions.get(id))reactions.delete(id)
  else reactions.set(id,kind)
  refreshPost(id)
}
function share(id){
  const p=postById(id)
  const link=location.href.split('#')[0]+'#post/'+id
  const audience=p.public?'כל מי שיקבל את הקישור יוכל לקרוא את הפוסט.':
    p.group==null?'רק החברים של '+people[p.author].name+' יוכלו לקרוא את הפוסט.':'רק חברי הקבוצה יוכלו לקרוא את הפוסט.'
  showModal('שיתוף פוסט',`<div class="info">
    <b>${icon(p.public?'globe':'lock',18)}${audience}</b>
    <input aria-label="קישור מקומי" id="share-url" readonly dir="ltr" value="${escapeText(link)}">
    ${action('copy','העתקת קישור','link','','primary-btn')}
    <small>זהו קישור מקומי להדגמה.${id>7?' פוסט שנוצר בדמו זמין רק בלשונית הנוכחית.':''}</small></div>`)
}
function placeInfo(ids){
  if(ids.length===1){go('profile/'+ids[0]);return}
  showModal('חברים באזור',`<div class="results">${ids.map(person).join('')}</div>`)
}
function locate(key){
  const [lon,lat]=key==='reset'?center:places.find(([,ids])=>ids.includes(+key))[0]
  const planet=$('main .planet')
  planet.reset(lon,lat)
  planet.scrollIntoView({block:'center'})
  if(key!=='reset'){
    const pin=$$('.map-pin',planet).find(button=>button.dataset.key.split(',').includes(key))
    pin?.focus({preventScroll:true})
  }
}
function visibility(){
  const returnPrefs=modal.open
  showPlace=!showPlace
  if(showPlace)places[0][1].push(0)
  else places[0][1]=places[0][1].filter(id=>id!==0)
  renderDiscover()
  if(page==='globe')renderMain()
  if(returnPrefs)preferences()
  else toast(showPlace?'מיקום לדוגמה בפרדס חנה מוצג בגלובוס':'המיקום הוסתר')
}
function accountMenu(){
  return action('profile','הדף שלי','user',0)+action('prefs','העדפות','settings')+
    action('about','על הרשת','info')+action('privacy','פרטיות','lock')
}
const choices = {
  about:['על הרשת החופשית','רשת חברתית קהילתית שנולדה בפרדס חנה־כרכור. הפוסטים מסודרים לפי זמן, וכל החברים שבחרת לשתף איתם רואים אותם בפיד.','הדוגמה פועלת מקומית עם אנשים ואירועים בדויים.'],
  privacy:['פרטיות בהדגמה','הפוסטים, התמונות וההודעות שתוסיפו נשארים בלשונית הנוכחית ונמחקים ברענון הדף.','הגלובוס מציג מיקומים לדוגמה. הוא לא מבקש גישה למיקום המכשיר.']
}
document.addEventListener('click',async event=>{
  if(event.target===modal){
    const r=modal.getBoundingClientRect()
    if(event.clientY<r.top||event.clientY>r.bottom||event.clientX<r.left||event.clientX>r.right)modal.close()
  }
  const btn=event.target.closest('[data-act]')
  if(popupAnchor&&btn!==popupAnchor) hidePopup()
  if(!btn)return
  const {act,key=''}=btn.dataset, id=Number(key)
  switch(act){
    case 'go':go(key);break
    case 'back':back();break
    case 'close':modal.close();break
    case 'profile':case 'group':go(act+'/'+id);break
    case 'menu':showModal('עוד ברשת',`<div class="menu">${navItems.filter(([id])=>['groups','globe','book'].includes(id)).map(([id,name])=>action('go',name,id,id)).join('')}${accountMenu()}</div>`);break
    case 'account':showPopup(btn,accountMenu());break
    case 'about':case 'privacy':{
      const [title,a,b]=choices[act]
      showModal(title,`<div class="info"><p>${a}</p><p>${b}</p></div>`)
      break
    }
    case 'search':search();break
    case 'notices':notifications();break
    case 'messages':inbox();break
    case 'chat':chat(id);break
    case 'prefs':preferences();break
    case 'visibility':visibility();break
    case 'place':placeInfo(key.split(',').map(Number));break
    case 'locate':locate(key);break
    case 'event':eventDialog(id);break
    case 'attend':
      toggle(attending,id);modal.close();renderDiscover()
      if(page==='sun')renderMain()
      toast(attending.has(id)?'ההגעה סומנה בהדגמה':'סימון ההגעה בוטל')
      break
    case 'join':{
      const g=groups[id]
      g.member=!g.member
      g.count+=g.member?1:-1
      renderSide();renderMain()
      toast(g.member?'הקבוצה נוספה לקבוצות שלי':'הקבוצה הוסרה מהקבוצות שלי')
      break
    }
    case 'filter':filter=id;renderMain();break
    case 'sort':showPopup(btn,action('order','מהחדש לישן',!reverse?'check':'clock',0)+action('order','מהישן לחדש',reverse?'check':'clock',1));break
    case 'order':reverse=!!id;renderMain();break
    case 'save':savePost(id);break
    case 'more':showPopup(btn,action('go','פתיחת פוסט','comment','post/'+id)+action('save',saved.has(id)?'הסרה מהשמורים':'שמירת פוסט','book',id)+action('profile','לעמוד הכותב','user',postById(id).author));break
    case 'share':share(id);break
    case 'copy':
      try{
        await navigator.clipboard.writeText($('#share-url').value)
        modal.close();toast('הקישור הועתק')
      }catch{
        $('#share-url').select()
        $('#modal .hint, #modal small').textContent='אפשר להעתיק את הקישור המסומן.'
      }
      break
    case 'like':react(id,reactions.has(id)?null:'love');break
    case 'feel':
      showPopup(btn,FEELINGS.map(({kind,label})=>`<button aria-label="${label}" title="${label}" data-act="react" data-key="${id}:${kind}">${face(kind).outerHTML}</button>`).join(''),'reactions')
      break
    case 'react':{
      const [postId,kind]=key.split(':')
      react(+postId,kind)
      break
    }
    case 'thread':{
      toggle(openThreads,id)
      refreshPost(id)
      if(openThreads.has(id)){
        const thread=$('#post-'+id+' .comments')
        thread.scrollIntoView({block:'nearest'})
        if(!postById(id).comments.length) $('input',thread).focus()
      }
      break
    }
    case 'step':case 'slide':{
      const [pid,i]=key.split(':').map(Number)
      switchSlide(pid,act==='step'?(slides.get(pid)||0)+i:i)
      break
    }
    case 'lightbox':showImage(id,slides.get(id)||0);break
    case 'photo-step':showImage(lightboxId,lightboxIndex+id);break
    case 'compose':writePost(key);break
    case 'emoji':
      $('.emoji').hidden=!$('.emoji').hidden
      if(!$('.emoji').hidden)$('.emoji').scrollIntoView({block:'center'})
      break
    case 'insert':{
      const area=$('.writer textarea')
      area.setRangeText(emojis[id],area.selectionStart,area.selectionEnd,'end')
      $('.emoji').hidden=true
      area.focus();updateWriter();break
    }
    case 'location':$('#location').hidden=false;$('#location input').focus();break
    case 'upload':$('#local-image').click();break
    case 'remove-image':
      URL.revokeObjectURL(composing.url)
      composing.url=''
      $('#local-image').value=''
      previewImage();updateWriter();break
  }
})
document.addEventListener('input',({target:t})=>{
  if(t.id==='query') $('#results').innerHTML=searchResults(t.value.trim())
  if(t.id==='friend-search') $('#friend-list').innerHTML=friendList(t.value.trim())
  if(t.closest('.writer')) updateWriter()
  if(t.closest('[data-kind=comment]')) draftComments.set(+t.form.dataset.key,t.value)
})
document.addEventListener('change',({target:t})=>{
  if(t.id==='large')document.body.classList.toggle('large',t.checked)
  if(t.id==='old'){reverse=t.checked;renderMain()}
  if(t.id==='local-image'&&t.files.length){
    if(composing.url)URL.revokeObjectURL(composing.url)
    composing.url=URL.createObjectURL(t.files[0])
    previewImage()
    updateWriter()
  }
})
document.addEventListener('submit',event=>{
  event.preventDefault()
  const form=event.target
  const {key,kind}=form.dataset
  const msg=form.elements.body.value.trim()
  if(kind==='post'){publish();return}
  if(!msg)return
  if(kind==='comment'){
    postById(key).comments.push([0,msg])
    draftComments.delete(+key)
    refreshPost(key)
    $('#post-'+key+' form input').focus()
  }
  if(kind==='chat'){
    chats[key].push([0,msg])
    chat(+key)
  }
})
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&popupAnchor){popupAnchor.focus();hidePopup()}
  if((e.metaKey||e.ctrlKey)&&e.key==='Enter'&&e.target.matches('.writer textarea')) {publish();return}
  if(e.target.matches('input,textarea,select'))return
  if(e.key==='/'&&!modal.open){e.preventDefault();search()}
  if(modal.open&&modal.matches('.lightbox')&&['ArrowLeft','ArrowRight'].includes(e.key)){
    showImage(lightboxId,lightboxIndex+(e.key==='ArrowLeft'?1:-1))
  }
})
let startTouch
document.addEventListener('touchstart',e=>{
  startTouch=e.target.closest('.gallery,.lightbox')?e.touches[0]:null
},{passive:true})
document.addEventListener('touchend',e=>{
  if(!startTouch)return
  const dx=e.changedTouches[0].clientX-startTouch.clientX,dy=e.changedTouches[0].clientY-startTouch.clientY
  startTouch=null
  if(Math.abs(dx)<45||Math.abs(dx)<Math.abs(dy)*1.4)return
  const dir=dx>0?1:-1
  if(modal.open)showImage(lightboxId,lightboxIndex+dir)
  else {
    const id=Number(e.target.closest('.gallery')?.dataset.gallery)
    if(id)switchSlide(id,(slides.get(id)||0)+dir)
  }
},{passive:true})
window.addEventListener('resize',hidePopup)
document.addEventListener('scroll',()=>{if(popupAnchor)hidePopup()})
renderHeader()
renderDiscover()
readPage()

modal.addEventListener('close',()=>{
  if(!modal.open){
    modal.replaceChildren()
    modal.className=''
  }
})
