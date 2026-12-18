'use strict';
(()=>{
  const {words:items,groups}=window.glove;
  const colors=['#a490ff','#27e1dc','#ffb367','#fb8ccb','#77aaff','#f6ed80','#70eda4'];
  const by=en=>items.find(w=>w.en===en);
  const canvas=$('#space-view');
  let analog=false,picks=['mouse','computer'],rank=[],points=[],targets=[],angle=-.45,pitch=.3,zoom=1,spin=!reduced,last=0,drag=null,hover=null;
  function draw(c,w,h,time){
    if(spin)angle+=(Math.min(time-last,60))*.00012;
    last=time;
    const cos=Math.cos,sin=Math.sin,s=Math.min(w*.6,h*.58)*zoom;
    function point([a,b,d]){
      const x=cos(angle)*a+sin(angle)*d, z=-sin(angle)*a+cos(angle)*d;
      const depth=z*cos(pitch)+b*sin(pitch);
      const f=s*(1+depth*.18);
      return [w/2+x*f,h*.508-(b*cos(pitch)-z*sin(pitch))*f,depth];
    }
    function line(u,v,color,width=1){
      c.beginPath();c.moveTo(u[0],u[1]);c.lineTo(v[0],v[1]);c.strokeStyle=color;
      c.lineWidth=width;c.stroke();
    }
    c.clearRect(0,0,w,h);
    for(let i=0;i<3;i++){
      const axis=[0,0,0];axis[i]=.77;
      line(point(axis),point(axis.map(n=>-n)),'#bdcdff40');
      const [x,y]=point(axis);
      c.font='11px Rubik';c.fillStyle='#aab5df';c.fillText('PC'+(i+1),x,y);
    }
    for(let i=-6;i<=6;i++){
      line(point([i/10,-.55,.6]),point([i/10,-.55,-.6]),'#bbbaff1b');
      line(point([.6,-.55,i/10]),point([-.6,-.55,i/10]),'#bbbaff1b');
    }
    const focus=picks[0],selected=analog?[...picks,rank[0].w.en]:picks;
    const anchor=point(by(focus).p);
    rank.slice(0,4).forEach(({w:v})=>line(anchor,point(v.p),'#dce0ff60'));
    c.setLineDash([4,5]);picks.slice(1).forEach(en=>line(anchor,point(by(en).p),'#fff',1.6));c.setLineDash([]);
    points=items.map(v=>{
      const [x,y,z]=point(v.p);
      return {v,x,y,z,active:selected.includes(v.en),color:colors[v.group]};
    }).sort((a,b)=>a.z-b.z);
    points.forEach(({x,y,z,color,active,v})=>{
      const big=active||hover===v, radius=big?6:3+z*1.8;
      c.fillStyle=color+'26';c.beginPath();c.arc(x,y,radius*2.45,0,Math.PI*2);c.fill();
      c.fillStyle=color;c.beginPath();c.arc(x,y,radius,0,Math.PI*2);c.fill();
      if(big){c.strokeStyle='white';c.lineWidth=2;c.stroke();}
    });
    targets=[];
    const rects=[[w-188,0,w,42],[0,h-62,146,h],...points.filter(p=>p.active||hover===p.v).map(({x,y})=>[x-7,y-7,x+7,y+7])];
    points.sort((a,b)=>(50*(hover===b.v)+10*b.active+b.z)-(50*(hover===a.v)+10*a.active+a.z));
    c.textAlign='center';c.textBaseline='middle';
    for(const {x,y,z,v,color,active} of points){
      const big=active||v===hover;
      if(x<0||x>w||y<0||y>h||(!big&&z<-.06&&v!==items.find(it=>it.group===v.group)))continue;
      c.font=big?'600 15px Rubik':'400 13px Rubik';
      const width=c.measureText(v.he).width/2+6;
      const tx=Math.min(w-width-2,Math.max(width+2,x));
      let ty=[y-21,y+21,y-38,y+38].find(val=>val>12&&val<h-12&&!rects.some(([a,b,d,e])=>a<tx+width&&d>tx-width&&b<val+12&&e>val-12));
      if(ty===undefined){if(!big)continue;ty=y-20;}
      targets.push({tx,ty,width,v});
      rects.push([tx-width,ty-11,tx+width,ty+11]);
      c.beginPath();c.roundRect(tx-width,ty-11,width*2,22,7);c.fillStyle=big?color:'#111633c9';c.fill();
      c.fillStyle=big?'#141530':'#e9edff';c.fillText(v.he,tx,ty+1);
    }
    return spin;
  }
  const redraw=sizedCanvas(canvas,draw);
  function pause(flag=true){spin=!flag;$('#spin').textContent=spin?'עצירת סיבוב':'הפעלת סיבוב';redraw();}
  $('#spin').onclick=()=>pause(spin);pause(!spin);
  function hit(e){
    const r=canvas.getBoundingClientRect();
    const tag=targets.find(({tx,ty,width})=>Math.abs(e.clientX-r.left-tx)<width && Math.abs(e.clientY-r.top-ty)<11);
    if(tag)return tag.v;
    return points.map(p=>({v:p.v,d:Math.hypot(p.x-e.clientX+r.left,p.y-e.clientY+r.top)}))
      .filter(p=>p.d<15).sort((a,b)=>a.d-b.d)[0]?.v;
  }
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,angle,pitch];pause();
  };
  canvas.onpointermove=e=>{
    if(!drag){hover=hit(e);canvas.style.cursor=hover?'pointer':'grab';}
    else {angle=drag[2]+(e.clientX-drag[0])*.009;pitch=drag[3]+(e.clientY-drag[1])*.009;}
    redraw();
  };
  canvas.onpointerup=e=>{
    if(drag&&Math.hypot(e.clientX-drag[0],e.clientY-drag[1])<6){
      const v=hit(e);if(v){picks[0]=v.en;render();}
    }
    drag=null;
  };
  canvas.onpointercancel=()=>{drag=null;};
  canvas.onpointerleave=()=>{hover=null;redraw();};
  $$('.zoom button').forEach((b,i)=>b.onclick=()=>{
    if(i===1){zoom=1;angle=-.45;pitch=.3;}
    else zoom=Math.min(2.8,Math.max(.55,zoom*(i===0?1/1.2:1.2)));
    redraw();
  });
  const labels=['מילה ראשונה','מילה להשוואה','מילה להוספה'];
  function render(){
    $$('#vector-mode button').forEach((b,i)=>b.setAttribute('aria-pressed',i===+analog));
    $('#word-selects').innerHTML=(analog?'<div class="between"><button class="textbutton" data-preset="0">מלך ומלכה</button><button class="textbutton" data-preset="1">ערי בירה</button></div>':'')+
      picks.map((s,i)=>`<label><b>${analog?['A','− B','+ C'][i]:['A','B'][i]}</b><select aria-label="${labels[i]}">${groups.map((g,j)=>`<optgroup label="${g}">${items.filter(v=>v.group===j).map(v=>`<option value="${v.en}" ${s===v.en?'selected':''}>${v.he} · ${v.en}</option>`).join('')}</optgroup>`).join('')}</select></label>`).join('');
    const [a,b,c]=picks.map(by);
    const query=analog?a.v.map((v,i)=>v-b.v[i]+c.v[i]):a.v;
    const cos=M.cosine(a.v,b.v);
    rank=items.filter(v=>analog?!picks.includes(v.en):v!==a).map(w=>({w,val:M.cosine(query,w.v)})).sort((a,b)=>b.val-a.val);
    $('#cos-result').innerHTML=analog?`<div dir="ltr">${a.en} − ${b.en} + ${c.en} ≈ <b>${rank[0].w.en}</b></div><small>מחפשים את הווקטור הקרוב לתוצאה, ללא מילות הקלט.</small>`:`<div class="between">דמיון קוסינוס <bdi>${num(cos,3)}</bdi></div><small>הזווית בין הווקטורים היא ${num(Math.acos(cos)*180/Math.PI,1)}°</small>`;
    $('#neighbors').innerHTML=`<h4>הכי קרובות ${analog?'לתוצאה':'ל״'+a.he+'״'} במדגם</h4>`+rank.slice(0,3).map(({w,val})=>`<button data-word="${w.en}" class="between"><span>${w.he} · ${w.en}</span><bdi>${num(val,3)}</bdi></button>`).join('');
    const bound=Math.max(...a.v.map(Math.abs));
    $('#barcode').innerHTML=a.v.map((v,i)=>`<i class="${v>0?'pos':'neg'}" data-idx="${i}" style="--y:${Math.abs(v)/bound*50}%;--color:${v>0?'var(--violet)':'var(--aqua)'}"></i>`).join('');
    const info=i=>$('#bar-info').innerHTML=`100 הממדים של ״${a.he}״ · ${i===undefined?'עברו על העמודות או געו בהן לקריאת ערך. סגול חיובי וטורקיז שלילי.':'ממד '+(+i+1)+' = <bdi>'+a.v[i]+'</bdi>'}`;
    $('#barcode').onpointermove=$('#barcode').onclick=e=>info(e.target.dataset.idx);
    $('#barcode').onpointerleave=e=>{if(e.pointerType==='mouse')info();};info();
    redraw();
  }
  $('#map-legend').innerHTML=groups.map((g,i)=>`<span><i style="--dot:${colors[i]}"></i>${g}</span>`).join('');
  $('#word-selects').onchange=e=>{
    const i=$$('#word-selects select').indexOf(e.target);
    picks[i]=e.target.value;render();$$('#word-selects select')[i].focus({preventScroll:true});
  };
  $('#word-selects').onclick=e=>{
    if(!e.target.matches('button'))return;
    picks=+e.target.dataset.preset?['paris','france','germany']:['king','man','woman'];render();
  };
  $('#neighbors').onclick=e=>{
    const b=e.target.closest('button');if(!b)return;
    picks[analog?0:1]=b.dataset.word;render();
  };
  $$('#vector-mode button').forEach((b,i)=>b.onclick=()=>{
    if(i===+analog)return;
    analog=!!i;picks=analog?['king','man','woman']:['mouse','computer'];render();
  });
  render();
})();
