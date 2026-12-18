'use strict';
// Coordinates for visible landmarks refer to the landmark, never to the camera.
const crossroads=[32.46511,34.99394];
const streetNames=[
  [32.46641,34.99172,'דרך עירון',34],
  [32.46636,34.99556,'כביש 65',-40],
  [32.46404,34.99535,'לגן שומרון',43],
  [32.46375,34.99268,'לחדרה',-50],
  [32.46565,34.99241,'דור אלון',0],
  [32.46656,34.99344,'הנח״ל',-37],
  [32.46468,34.99171,'אלון עין שמר',0],
  [32.46585,34.99694,'האורן',-5],
  [32.46417,34.99204,'65',0],
  [32.46573,34.99485,'65',0],
  [32.46562,34.99312,'6502',0]
];
function drawStreets(id){
  const el=document.getElementById(id);
  const map=L.map(el,{
    attributionControl:false,zoomControl:false,preferCanvas:true,zoomAnimation:false,markerZoomAnimation:false,zoomSnap:.25,zoomDelta:.75,
    minZoom:16.25,maxZoom:20,maxBounds:[[32.4593,34.9873],[32.4718,35.0006]],
    maxBoundsViscosity:1,scrollWheelZoom:false,keyboard:true
  }).setView(crossroads,17.5);
  L.control.attribution({prefix:false,position:'bottomleft'}).addTo(map)
    .addAttribution('© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a>');
  L.control.zoom({position:'topleft',zoomInTitle:'התקרבות',zoomOutTitle:'התרחקות'}).addTo(map);
  L.control.scale({position:'bottomright',imperial:false,maxWidth:90}).addTo(map);
  const roads=[];
  const colors={green:'#d4e6cf',house:'#d1dce3',parking:'#e0e5e8'};
  const widths={main:12,secondary:10,lane:3,road:6,path:2};
  for(const [type,points] of window.streets){
    if(colors[type])L.polygon(points,{interactive:false,fillColor:colors[type],fillOpacity:1,stroke:type==='house',weight:.6,color:'#c0ced8'}).addTo(map);
    else roads.push([type,points]);
  }
  const lines=[];
  for(const rim of [true,false]){
    for(const [type,points] of roads){
      const interior=type==='main'?'#fff0c6':type==='path'?'#cad3db':'#ffffff';
      if(type==='path'&&rim)continue;
      const line=L.polyline(points,{interactive:false,color:rim?(type==='main'?'#e6cb8d':'#c3ced6'):interior,dashArray:type==='path'?'4 4':null}).addTo(map);
      lines.push([line,widths[type],rim]);
    }
  }
  const labels=L.layerGroup();
  for(const [lat,lon,title,angle] of streetNames){
    const badge=/^\d+$/.test(title);
    const label=L.divIcon({className:'street-label',iconSize:[120,22],html:`<span class="${badge?'road-number':''}" style="transform:rotate(${angle}deg)">${title}</span>`});
    L.marker([lat,lon],{icon:label,interactive:false,keyboard:false,zIndexOffset:-2000}).addTo(labels);
  }
  function resize(){
    const factor=2**(map.getZoom()-17.5);
    for(const [path,width,rim] of lines)path.setStyle({weight:Math.max(1,width*factor)+(rim?1.8:0)});
    if(map.getZoom()>=16.75)labels.addTo(map);else labels.remove();
  }
  map.on('zoomend',resize);resize();
  const ro=new ResizeObserver(()=>map.invalidateSize({pan:false}));
  ro.observe(el);map.on('unload',()=>ro.disconnect());
  return map;
}
function marker(map,point,list,title,callback,active=false){
  const style=L.divIcon({className:'photo-marker'+(active?' selected':''),iconSize:[64,54],iconAnchor:[32,60],
    html:img(list[0],640,true)+'<b>'+list.length+'</b>'});
  const m=L.marker(point,{icon:style,title,alt:title,keyboard:true,riseOnHover:true}).addTo(map);
  m.getElement().setAttribute('aria-label',title+' · '+list.length+' תמונות');
  m.on('click',callback);return m;
}
function renderMap(){
  const pool=sortPhotos(photos.filter(p=>match(p,{...state,place:null})));
  const mine=pool.filter(p=>pins[p.id]);
  const places=subjects.map(t=>({...t,items:pool.filter(p=>t.nums.includes(p.n))}));
  if(mine.length)places.push({id:'mine',name:'המיקומים שלי',desc:'סימונים בדפדפן הזה',items:mine});
  const all=new Set(places.flatMap(t=>t.items));
  results=state.place?results:pool.filter(p=>all.has(p));
  $('#tools .title span').textContent=number(results.length);
  $('#extra').innerHTML=`<section class="geo">
      <div class="geo-copy">
        <h3>מקומות בתמונות</h3>
        <p>בקבצים אין נתוני GPS. המפה מציגה נקודות ציון שנראות במבחר תצלומים. הסמנים מציינים את הנוף המצולם, ומיקום המצלמה אינו ידוע.</p>
        <div class="places">${places.map(t=>`<button data-place="${t.id}" aria-pressed="${t.id===state.place}" ${t.items.length?'':'disabled'}>
          ${t.items.length?img(t.items[0]):icon('pin')}<span><strong>${t.name}</strong><small>${t.desc}</small></span><b>${t.items.length}</b></button>`).join('')}</div>
        <button id="all-places" class="textlink">${state.place?'לכל המקומות במפה':'סימון מיקום לתמונה נוספת'} ${icon('arrow')}</button>
      </div>
      <div id="map" class="area" aria-label="מפת צומת כרכור" dir="ltr"></div>
    </section>
    <div class="map-heading"><h3>${places.find(t=>t.id===state.place)?.name||'התמונות שעל המפה'}</h3>
      <button class="textlink" id="all-results">${state.place?'חזרה למפה':'לכל התמונות בגלריה'} ${icon('arrow')}</button></div>`;
  boardMap=drawStreets('map');
  const coords=[];
  const pick=place=>{
    const active=place===state.place?null:place;
    navigate({...state,place:active},false);
    if(active)$('#extra .map-heading').scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
  };
  for(const place of places){
    if(!place.items.length||place.id==='mine')continue;
    marker(boardMap,place.center,place.items,place.name,()=>pick(place.id),place.id===state.place);
    coords.push(place.center);
  }
  const groups={};
  for(const photo of mine){const key=pins[photo.id].join();(groups[key]??=[]).push(photo);}
  for(const items of Object.values(groups)){
    const pair=pins[items[0].id];coords.push(pair);
    marker(boardMap,pair,items,'סימון אישי',()=>openViewer(items[0]),true);
  }
  if(coords.length>1)boardMap.fitBounds(coords,{padding:[65,90],maxZoom:18.25,animate:false});
  else if(coords.length===1)boardMap.setView(coords[0],18);
  else boardMap.setView(crossroads,17);
  $$('[data-place]').forEach(b=>b.onclick=()=>pick(b.dataset.place));
  $('#all-results').onclick=()=>navigate({...state,view:state.place?'map':'gallery',place:null});
  $('#all-places').onclick=()=>{
    if(state.place)pick(state.place);
    else openSheet('סימון מיקום אישי',`<p>פתחו תמונה בגלריה ולחצו על ״סימון במפה״. בחרו את מקום הצילום והזיזו את הסמן אם צריך. הסימון יוצג רק בדפדפן הזה וניתן למחוק אותו בכל עת.</p><br><button id="choose-image" class="primary">לבחירת תמונה</button>`);
    const btn=$('#choose-image');if(btn)btn.onclick=()=>navigate({view:'gallery'});
  };
}
function editPin(photo){
  const existing=pins[photo.id];
  openSheet('סימון מקום הצילום',`<div class="pinning">${img(photo,640,true)}<p>לחצו על המפה במקום שבו צולמה התמונה. המיקום יישמר בדפדפן הזה בלבד.</p></div>
    <div id="pin-map" class="area" dir="ltr"></div>
    <div class="pin-controls"><span id="coords" dir="ltr"></span>${existing?'<button class="textlink" id="forget-pin">מחיקת הסימון</button>':''}
    <button class="primary" id="save-pin" disabled>שמירה</button></div>`,'pin-dialog');
  const map=drawStreets('pin-map');
  let point=null,dot;
  map.setView(existing||crossroads,18);
  function place(latlng){
    const ll=L.latLng(latlng);point=[+ll.lat.toFixed(6),+ll.lng.toFixed(6)];
    dot?.remove();
    dot=L.marker(point,{draggable:true,icon:L.divIcon({className:'my-pin',html:icon('pin'),iconSize:[34,34],iconAnchor:[17,34]})}).addTo(map);
    dot.on('dragend',()=>place(dot.getLatLng()));
    $('#coords').textContent=point.join(', ');$('#save-pin').disabled=false;
  }
  if(existing)place(existing);
  map.on('click',e=>place(e.latlng));
  function apply(point){
    if(point)pins[photo.id]=point;else delete pins[photo.id];
    const ok=saveLocal('pins',pins);
    sheet.close();drawPhoto(photo);
    if(state.view==='map')render(false);
    notify(ok?(point?'המיקום נשמר במפה האישית':'הסימון הוסר'):'המיקום זמין עד לסגירת הדף');
  }
  $('#save-pin').onclick=()=>apply(point);
  if(existing)$('#forget-pin').onclick=()=>apply(null);
  sheet.addEventListener('close',()=>map.remove(),{once:true});
}
