import {$} from './hud.js';
import {fresh,decodeWorld} from './world.js';

const prefix='astrabike-world-v1:',draft='astrabike-workbench-v1';
const uid=()=>Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,9);

// Each named world has its own slot. Autosave only writes the separate draft,
// so trying an edit never silently overwrites an earlier named save.
export function library(world,redraw){
  const dialog=$('worldLibrary'),state=$('saveState'),name=$('worldName');
  const error=$('fileError');
  let id=null,dirty=false;
  const close=()=>dialog.close();
  function backup(){
    try{
      localStorage.setItem(draft,JSON.stringify({id,dirty,world:world.doc}));
      state.textContent=dirty?'הטיוטה נשמרה בדפדפן':'השינויים נשמרו';
    }catch{state.textContent='האחסון המקומי אינו זמין. כדאי לייצא קובץ.'}
  }
  function changed(){
    dirty=true;backup();
  }
  function load(doc,slot=null,modified=false){
    world.load(doc);id=slot;dirty=modified;
    name.value=doc.name;
    redraw();backup();close();
    if(!id&&!dirty)state.textContent='עולם חדש · לחצו על שמירה כדי לתת לו מקום בספרייה';
  }
  function init(){
    name.value=world.doc.name;
    state.textContent='השינויים יישמרו כטיוטה במכשיר הזה';
    try{
      const saved=JSON.parse(localStorage.getItem(draft));
      if(saved)load(decodeWorld(saved.world),saved.id,saved.dirty);
    }catch{state.textContent='לא ניתן לפתוח את הטיוטה המקומית'}
  }
  name.oninput=()=>{
    world.doc.name=name.value.trim()||'ללא שם';changed();
  };
  name.onchange=()=>{name.value=world.doc.name};
  function save(copy=false){
    const title=world.doc.name;
    const next=copy||!id?uid():id;
    try{
      if(copy)world.doc.name=title.slice(0,43)+' · עותק';
      localStorage.setItem(prefix+next,JSON.stringify({date:Date.now(),world:world.doc}));
    }catch{
      world.doc.name=title;
      error.textContent=state.textContent='לא ניתן לשמור בדפדפן. ייצאו את העולם לקובץ.';
      return false;
    }
    id=next;dirty=false;name.value=world.doc.name;backup();
    state.textContent='✓ העולם נשמר בספרייה';
    return true;
  }
  function decision(txt,action,remove=false){
    $('shelf').hidden=true;$('decision').hidden=false;
    $('question').textContent=txt;
    $('keepChanges').hidden=remove;
    $('keepChanges').onclick=()=>{if(save())action()};
    $('acceptChange').textContent=remove?'מחיקת העולם':'ללא שמירה';
    $('acceptChange').onclick=action;
    $('cancelChange').onclick=list;
  }
  function replace(doc,slot=null,modified=false){
    const go=()=>load(doc,slot,modified);
    if(dirty)decision('לשמור את השינויים ב״'+world.doc.name+'״ לפני החלפת העולם?',go);
    else go();
  }
  function list(){
    error.textContent='';$('shelf').hidden=false;$('decision').hidden=true;
    const container=$('worldList');container.replaceChildren();
    const entries=[];
    try{
      for(const key of Object.keys(localStorage)){
        if(!key.startsWith(prefix))continue;
        try{
          const {date,world}=JSON.parse(localStorage.getItem(key));
          if(typeof world?.name==='string')entries.push({key,date,doc:world});
        }catch{}
      }
    }catch{error.textContent='אין גישה לאחסון המקומי. אפשר לשמור ולפתוח קבצים.'}
    if(!entries.length)container.textContent='עוד אין עולמות שמורים.';
    for(const {key,doc,date} of entries.sort((a,b)=>b.date-a.date)){
      const row=document.createElement('div'),label=document.createElement('strong'),time=document.createElement('small');
      const slot=key.slice(prefix.length);
      label.textContent=(id===slot?'✓ ':'')+doc.name;
      time.textContent=new Date(date).toLocaleString('he-IL',{dateStyle:'short',timeStyle:'short'});
      label.append(time);
      const open=document.createElement('button'),del=document.createElement('button');
      open.textContent='פתיחה';del.textContent='מחיקה';
      open.onclick=()=>{
        try{replace(decodeWorld(doc),slot)}catch{error.textContent='העולם אינו תקין.'}
      };
      del.onclick=()=>decision('למחוק את ״'+doc.name+'״ מהספרייה? אין אפשרות לבטל את המחיקה.',()=>{
        localStorage.removeItem(key);if(id===slot){id=null;changed()}list();
      },true);
      row.append(label,open,del);container.appendChild(row);
    }
  }
  $('exportWorld').onclick=()=>{
    const href=URL.createObjectURL(new Blob([JSON.stringify(world.doc)],{type:'application/json'}));
    const a=document.createElement('a');a.href=href;
    a.download=world.doc.name.replace(/[^a-z0-9א-ת _-]+/gi,'_')+'.astrabike.json';
    a.click();setTimeout(()=>URL.revokeObjectURL(href),5000);
  };
  $('importWorld').onclick=()=>$('fileWorld').click();
  $('fileWorld').onchange=async e=>{
    const file=e.target.files[0];if(!file)return;
    try{
      if(file.size>5000000)throw Error();
      const doc=decodeWorld(JSON.parse(await file.text()));
      replace(doc,null,true);
    }catch{error.textContent='אי אפשר לטעון את הקובץ. בחרו קובץ JSON שיוצא מהעורך עד 5 מ״ב.'}
    e.target.value='';
  };
  for(const b of document.querySelectorAll('[data-new]')){
    b.onclick=()=>replace(fresh(b.dataset.new,b.textContent));
  }
  $('saveWorld').onclick=()=>save();
  $('saveCopy').onclick=()=>{if(save(true))list()};
  $('library').onclick=()=>{list();dialog.showModal()};
  $('hideLibrary').onclick=close;
  return {init,changed,save};
}
