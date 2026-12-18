'use strict';
(()=>{
  const labels=['אדם','פועל','מושא','רמז','הקשר','מיקום'];
  const names={Q:'שאילתה',K:'מפתח',V:'ערך'};
  let row,head,col,kind,parameter,step,model,options,enabled,output,weights;
  const wo=M.outputWeights();
  const colors=['var(--violet)','var(--teal)','var(--orange)'];
  function reset(){
    row=3;head=0;col=4;kind='Q';parameter=[2,0];step=0;output=4;
    weights=M.weights();enabled=[true,true,true];options={causal:false,scaled:true,temperature:1};
  }
  const current=()=>model.heads[head];
  const wname=k=>'W<sub>'+k+'</sub>';
  function heat(m,{side=words(),top=null,pick='',active=-1,chosen=null,tone='var(--violet)',format=v=>fmt(v),max=null}={}){
    const n=m[0].length;
    const limit=max||Math.max(.01,...m.flat().filter(Number.isFinite).map(Math.abs));
    const type=pick?'button':'span';
    return `<div class="matrix" dir="ltr" style="--n:${n};--tone:${tone}">${top?'<i></i>'+top.map(t=>'<b>'+t+'</b>').join(''):''}${m.map((r,i)=>`<b class="${i===active?'mark':''}">${side[i]}</b>`+r.map((v,j)=>{
      const hit=chosen&&chosen[0]===i&&chosen[1]===j;
      const label=side[i]+' × '+(top?top[j]:j+1)+' = '+format(v,i,j);
      return `<${type} title="${label}" ${pick?`aria-label="${label}" data-${pick}="${i},${j}"`:''} class="cell ${i===active?'mark':''} ${hit?'chosen':''} ${!Number.isFinite(v)?'blocked':''}" style="--shade:${Number.isFinite(v)?Math.abs(v)/limit:0}">${format(v,i,j)}</${type}>`;
    }).join('')).join('')}</div>`;
  }
  function calc(){model=M.multi(M.input(context),weights,wo,options,enabled);}
  function query(){
    $$('.select-query').forEach(el=>{
      el.innerHTML='<b>המילה הקוראת</b>'+words().map((t,i)=>`<button data-query="${i}" aria-pressed="${i===row}">${t}</button>`).join('');
    });
    $$('#attention .headpicker button').forEach((b,i)=>b.setAttribute('aria-pressed',i===head));
  }
  function projection(){
    const [i,j]=parameter, x=M.input(context), w=weights[head][kind],result=current()[kind];
    const tone='var(--'+({Q:'violet',K:'teal',V:'orange'})[kind]+')';
    const r=kind==='Q'?row:col;
    return `<p>בשביל כל תפקיד לוקחים את אותן חמש שורות קלט ומכפילים במטריצה אחרת. <bdi>${wname(kind)}</bdi> היא טבלת פרמטרים משותפת לכל המילים בראש הזה. <bdi>${kind}</bdi> היא התוצאה עבור המשפט הנוכחי.</p>
      <div class="choices project-tabs">${Object.keys(names).map(k=>`<button data-kind="${k}" class="${k.toLowerCase()}" aria-pressed="${k===kind}">${k} · ${names[k]}</button>`).join('')}</div>
      <div id="projections" style="--tone:${tone}">
        <div><h4>X <small>5 × 6</small></h4>${heat(x,{top:labels,active:r,chosen:[r,i],tone})}</div>
        <strong>×</strong><div><h4>${wname(kind)} <small>6 × 2</small></h4>${heat(w,{side:labels,top:['1','2'],pick:'weight',chosen:parameter,tone})}</div>
        <strong>=</strong><div><h4>${kind} <small>5 × 2</small></h4>${heat(result,{active:r,chosen:[r,j],top:['1','2'],tone,pick:'projected'})}</div>
      </div>
      <div class="small">כל שורת קלט היא וקטור לימודי שהגדרנו ביד. בחרו תא ב־<bdi>${wname(kind)}</bdi> כדי לערוך אותו או שורה בתוצאה כדי לעקוב אחרי מילה.</div>
      <label class="slider">${labels[i]} ← רכיב ${j+1}<input type="range" id="param" min="-3" max="3" step=".05" value="${w[i][j]}" dir="ltr"><output dir="ltr">${fmt(w[i][j])}</output></label>
      <div class="between"><b>חישוב הרכיב של ״${words()[r]}״</b><button class="textbutton" data-restore="1">איפוס המטריצה</button></div>
      <div class="formula" id="dot-product">${x[r].map((v,k)=>`<span class="${k===i?'selected':''}">${fmt(v)}×(${fmt(w[k][j])})</span>`).join(' + ')} = <b>${fmt(result[r][j],3)}</b></div>
      <p class="small">${x[r][i]===0?'בתא שבחרתם הקלט של ״'+words()[r]+'״ הוא אפס. עריכת הפרמטר לא תשנה את השורה הזו. נסו שורה עם קלט שונה מאפס.':kind==='V'?'שימו לב שהמשקל של כל מילה נשאר קבוע בזמן שינוי הערך.':'גררו את המחוון ועקבו אחרי המשקלים למטה. שינוי אחד יכול להשפיע על כמה מילים.'}</p>`;
  }
  // A single feature (agent, verb, object or clue) is one-hot for each nonzero
  // token. Editing its two query parameters lets the learner move q directly.
  const feature=()=>[0,1,null,2,3][row];
  let dragging=null;
  function planeScale(){
    const {Q,K}=current(), f=feature();
    const bound=f===null?0:Math.max(...Q[row].map((v,i)=>Math.abs(v-weights[head].Q[f][i])+3));
    return 116/Math.max(3.1,bound,...K[col].map(Math.abs));
  }
  function vectorPlot(){
    const {Q,K}=current(),q=Q[row],k=K[col],s=planeScale();
    const tip=([x,y])=>[180+s*x,136-s*y];
    const mark=(a,color,letter)=>{
      const [x,y]=tip(a), theta=Math.atan2(-a[1],a[0])*180/Math.PI;
      const labelX=x+(letter==='Q'?10:-10),labelY=y+(letter==='Q'?-10:18);
      return `<g fill="var(--${color})"><path d="M180 136 L${x} ${y}" stroke="var(--${color})" stroke-width="3" stroke-linecap="round"/>
        ${M.norm(a)*s>12?`<path d="M0 0l-12 5v-10Z" transform="translate(${x} ${y}) rotate(${theta})"/>`:''}
        <circle cx="${x}" cy="${y}" r="${letter==='Q'?11:6}" opacity=".23"/>
        <circle cx="${x}" cy="${y}" r="3.5"/>
        <text x="${labelX}" y="${labelY}" font-size="16" font-weight="600">${letter}</text></g>`;
    };
    const n=Math.floor(134/s);
    return `<g stroke="var(--line)" stroke-width=".9">${Array.from({length:2*n+1},(_,j)=>`<path d="M${180+s*(j-n)} 6v260 M10 ${136+s*(j-n)}h340"/>`).join('')}</g>
      <path d="M180 6v260 M10 136h340" stroke="var(--muted)" opacity=".6"/><circle cx="180" cy="136" r="3" fill="var(--muted)"/>
      ${mark(q,'violet','Q')}${mark(k,'teal','K')}`;
  }
  function geometry(){
    const {Q,K,D}=current(),q=Q[row],k=K[col],cos=M.cosine(q,k);
    return `<div class="split geometry">
      <div><h4>מה הקשר בין זווית להתאמה?</h4>
        <p>הציון הגולמי הוא מכפלת האורכים כפול קוסינוס הזווית. חצים באותו כיוון מחזקים התאמה, חצים מאונכים נותנים אפס וחצים בכיוונים הפוכים נותנים ציון שלילי.</p>
        <div class="formula">Q · K = ‖Q‖ ‖K‖ cos θ<br>${cos===null?'0':`θ ≈ ${num(Math.acos(cos)*180/Math.PI,1)}°<br>${num(M.norm(q),3)} × ${num(M.norm(k),3)} × (${num(cos,3)}) ≈ ${num(D[row][col],3)}`}</div>
        <p class="small">${feature()===null?'שורת הקלט של ״את״ היא אפס. כדי לגרור שאילתה בחרו מילה קוראת אחרת.':`גררו את <b class="q">Q של ״${words()[row]}״</b> מול <b class="k">K של ״${words()[col]}״</b>, או השתמשו בחיצי המקלדת. הגרירה עורכת את שני הפרמטרים בשורת ״${labels[feature()]}״ של <bdi>W<sub>Q</sub></bdi>.`}${!M.norm(k)?' המפתח הנבחר הוא אפס. בחרו עמודה אחרת בטבלה.':''}</p></div>
      <div class="plane"><svg dir="ltr" viewBox="0 0 360 272" tabindex="0" id="query-plane" role="group" aria-label="שאילתה ומפתח. חיצי המקלדת מזיזים את השאילתה">${vectorPlot()}</svg><button class="textbutton" data-resetq="1">איפוס מטריצת השאילתה</button></div>
    </div>`;
  }
  function moveQuery(q){
    const slot=feature();if(slot===null)return;
    const w=weights[head].Q[slot];
    q.forEach((v,i)=>w[i]=Math.min(3,Math.max(-3,Math.round(20*(v-current().Q[row][i]+w[i]))/20)));
    calc();
    const temp=document.createElement('div');temp.innerHTML=scores();
    // Preserve the pointer capture and keyboard focus on the original SVG.
    for(const sel of ['.split:first-of-type','.geometry>div:first-child','#query-plane']){
      $('#step').querySelector(sel).innerHTML=temp.querySelector(sel).innerHTML;
    }
    readout();multi();
  }
  function drag(e){
    const el=$('#query-plane');
    if(!el||dragging!==e.pointerId)return;
    const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(el.getScreenCTM().inverse()),s=planeScale();
    moveQuery([(pt.x-180)/s,(136-pt.y)/s]);
  }
  $('#step').onpointerdown=e=>{
    const plot=e.target.closest('#query-plane');
    if(!plot||feature()===null)return;
    dragging=e.pointerId;plot.setPointerCapture(dragging);drag(e);
  };
  $('#step').onpointermove=drag;
  $('#step').onpointerup=$('#step').onpointercancel=()=>dragging=null;
  $('#step').onkeydown=e=>{
    if(e.target.id!=='query-plane')return;
    const delta={ArrowUp:[0,.1],ArrowRight:[.1,0],ArrowDown:[0,-.1],ArrowLeft:[-.1,0]}[e.key];
    if(delta){e.preventDefault();moveQuery(current().Q[row].map((n,i)=>n+delta[i]));}
  };
  function scores(){
    const {Q,K,D,scale}=current(),q=Q[row],k=K[col];
    return `<p>משווים את השאילתה של כל מילה למפתח של כל מילה, כולל לעצמה. כופלים רכיבים תואמים ומחברים. זהו ציון גולמי, שיכול להיות גם שלילי. הסימון T הופך את שורות המפתחות לעמודות.</p>
      <div class="split">
        <div><h4 dir="ltr">QKᵀ <small>5 × 5</small></h4>${heat(D,{top:words(),active:row,chosen:[row,col],pick:'pair'})}<p class="small">בחרו כל תא. השורה היא השאילתה והעמודה היא המפתח. המטריצה מוצגת משמאל לימין.</p></div>
        <div><h4>מאיפה הגיע הציון?</h4>
          <div class="pair q">שאילתה · ${words()[row]} ${vec(q,3)}</div>
          <div class="pair k">מפתח · ${words()[col]} ${vec(k,3)}</div>
          <div class="formula">${q.map((v,i)=>fmt(v,3)+' × ('+fmt(k[i],3)+')').join(' + ')} ≈ <b>${fmt(D[row][col],4)}</b></div>
          <label class="check"><input type="checkbox" id="scale" ${options.scaled?'checked':''}>חלוקה בשורש ממד המפתח (כאן <bdi dir="ltr">√2</bdi>)</label>
          <div class="formula">${fmt(D[row][col],4)} / ${scale===1?'1':'√2'} ≈ ${num(D[row][col]/scale,3)}</div>
          <p class="small">החלוקה ממתנת פערים ומונעת ריכוז מוגזם של המשקל במפתח אחד. נסו לכבות אותה.</p>
        </div>
      </div>${geometry()}`;
  }
  function probs(){
    const {A,logits}=current(),s=logits[row],best=Math.max(...s),exp=s.map(v=>Math.exp(v-best));
    return `<p>הפעולה <bdi>softmax</bdi> ממירה כל שורת ציונים למשקלים חיוביים שסכומם 1. ציון גבוה מקבל יותר משקל. מסכה סיבתית מחליפה את הציונים של מילים עתידיות ב־‎−∞, כך שמשקלן בדיוק אפס.</p>
      <div class="split"><div><h4>אחוזי קשב · A</h4>${heat(A,{top:words(),pick:'pair',active:row,chosen:[row,col],max:1,format:(v,i,j)=>logits[i][j]===-Infinity?'×':pct(v)})}
        <p class="small">לחצו על תא כדי לפרק את החישוב שלו. × מסמן מיקום חסום. המספרים בתצוגה מעוגלים.</p>
        <label class="check"><input id="mask" type="checkbox" ${options.causal?'checked':''}>מסכה סיבתית כמו במפענח</label>
        <label class="slider">טמפרטורה<input id="temp" type="range" min="0.2" max="3" step="0.1" value="${options.temperature}" dir="ltr"><output>${num(options.temperature,1)}</output></label></div>
        <div><h4>מ־״${words()[row]}״ למפתח של ״${words()[col]}״</h4>
          <p>נחלק את הציונים בטמפרטורה T. נוריד מכולם את הציון המרבי m ליציבות מספרית, נעלה את e בחזקה ונחלק בסכום של השורה.</p>
          <div class="formula">s = ${options.scaled?'QKᵀ / √2':'QKᵀ'} / T<br>${vec(s,2)}<br>aⱼ = exp(sⱼ − m) / ∑ exp(sᵢ − m)<br>${s[col]===-Infinity?'exp(−∞) = 0':`exp(${fmt(s[col],3)} − (${fmt(best,3)})) ≈ ${num(exp[col],4)}`}<br>${num(exp[col],4)} / ${num(M.sum(exp),4)} ≈ <b>${pct(A[row][col])}</b></div>
          <p class="small">T הוא כפתור ניסוי נוסף. במאמר T שווה ל־1. ערך נמוך מחדד את ההעדפה, וערך גבוה מקרב את המשקלים לחלוקה אחידה בין המיקומים המותרים.</p>
        </div></div>`;
  }
  function centroid(){
    const {V,Z,A}=current();
    const extent=Math.max(.1,...V.flat().map(Math.abs));
    const scale=100/extent,point=([x,y])=>[180+x*scale,124-y*scale];
    const [x,y]=point(Z[row]);
    const points=V.map(point);
    const dots=points.map(([u,v],i)=>{
      const a=A[row][i],r=18*Math.sqrt(a);
      return `<line x1="${u}" y1="${v}" x2="${x}" y2="${y}" stroke="var(--orange)" stroke-dasharray="3 4" opacity="${a?.5:0}"/>
        <circle cx="${u}" cy="${v}" r="${r}" fill="var(--orange)" opacity=".32"/>
        <circle cx="${u}" cy="${v}" r="3" stroke="var(--orange)" stroke-width="1.5" fill="var(--paper)"/>`;
    });
    const order=points.map(([u,v],i)=>({u,v,i})).sort((a,b)=>a.v-b.v);
    let prev=0;
    const tags=order.map(({u,v,i})=>{
      const y0=Math.min(229,Math.max(v,prev+20));prev=y0;
      const x0=u>180?328:32;
      return `<path d="M${x0>180?300:60} ${y0}L${u} ${v}" stroke="var(--muted)" opacity=".4" fill="none"/>
        <text x="${x0}" y="${y0+4}" font-size="14" text-anchor="middle" fill="var(--ink)">${words()[i]}</text>`;
    });
    return `<svg viewBox="0 0 360 248" role="img" aria-label="מרכז הכובד של הערכים">
      <path d="M180 8V240 M67 124H293" stroke="var(--line)"/>
      ${tags.join('')}${dots.join('')}
      <circle cx="${x}" cy="${y}" r="7" stroke="var(--paper)" stroke-width="2" fill="var(--violet)"/></svg>`;
  }
  function values(){
    const {A,V,Z}=current();
    return `<p>מכפילים כל וקטור ערך במשקל שלו ומחברים את כל הווקטורים שהתקבלו. מאחר שהמשקלים אי־שליליים וסכומם 1, התוצאה היא ממוצע משוקלל. ערכים עם סימנים הפוכים יכולים לקזז זה את זה.</p>
      <div class="products"><b>מקור</b><b>משקל</b><b>ערך V</b><b>תרומה לפלט</b>${V.map((v,i)=>`<span>${words()[i]}</span><span>${pct(A[row][i])}</span>${vec(v,3)}${vec(v.map(n=>n*A[row][i]),3)}`).join('')}</div>
      <div class="formula">Z = AV &nbsp; · &nbsp; Z[${row+1}] ≈ ${vec(Z[row],4)}</div><p class="small">זה הפלט של ראש אחד במיקום ״${words()[row]}״. חזרו להטלות, שנו את V ובדקו אילו עמודות בטבלה משתנות.</p>
      <div class="split geometry"><div><h4>איפה נמצא מרכז הכובד?</h4>
        <p>דמיינו שכל ערך הוא נקודה במישור. משקל הקשב הוא המסה שמניחים בנקודה, ומיוצג על ידי שטח העיגול הכתום. הנקודה הסגולה היא הפלט. היא תמיד בתוך התחום שנפרש בין הערכים.</p>
        <label class="slider">טמפרטורה<input id="temp" type="range" min="0.2" max="3" step="0.1" value="${options.temperature}" dir="ltr"><output>${num(options.temperature,1)}</output></label>
        <p class="small">הקטינו את הטמפרטורה. כשיש ציון מוביל יחיד, הפלט מתקרב לערך שלו. אם כל הציונים המותרים שווים, המחוון לא ישנה דבר.</p></div>
        <div id="centroid">${centroid()}</div></div>`;
  }
  function status(){return [options.causal?'מסכה סיבתית':'ללא מסכה',options.scaled?'חלוקה ב־\u2066√2\u2069':'ללא חלוקה','\u2066T = '+fmt(options.temperature)+'\u2069'].join(' · ');}
  function readout(){
    const {A,Z}=current();
    $('#readout').innerHTML=`<div class="between"><b>הקשב של ״${words()[row]}״ · ראש ${head+1}</b><small>${status()}</small></div><div class="distribution">${A[row].map((v,i)=>`<div><span>${words()[i]}</span><bdi>${pct(v)}</bdi><div><i style="width:${v*100}%"></i></div></div>`).join('')}</div>
      <div class="between"><small>סכום המשקלים 1 · לפני עיגול</small><b>פלט הראש ${vec(Z[row],3)}</b></div>`;
  }
  function multi(){
    $('#head-options').textContent='ההגדרות מהמעבדה חלות על שלושת הראשים · '+status();
    $('#maps').innerHTML=model.heads.map((m,h)=>`<div class="head-map ${enabled[h]?'':'muted'}" style="--tone:${colors[h]}">
      <div class="between"><h4>ראש ${h+1}</h4><label class="check"><input type="checkbox" data-head="${h}" ${enabled[h]?'checked':''}>${enabled[h]?'פעיל':'כבוי'}</label></div>
      ${heat(m.A,{top:words(),tone:colors[h],max:1,pick:'map',active:row,format:(v,i,j)=>m.logits[i][j]===-Infinity?'×':pct(v)})}
      <div class="between"><small>${enabled[h]?'פלט שנשלח':'פלט מאופס'}</small>${vec(enabled[h]?m.Z[row]:[0,0],3)}</div></div>`).join('');
    const z=model.concat[row],y=model.y[row];
    const stripe=(arr,choose=false)=>`<div dir="ltr" class="stripe">${arr.map((v,j)=>choose?`<button aria-pressed="${output===j}" data-out="${j}">${num(v,3)}</button>`:`<span style="--tone:${colors[j>>1]}">${num(v,3)}</span>`).join('')}</div>`;
    $('#concat').innerHTML=`<p class="small">בכל מפה השורות הן שאילתות והעמודות הן מפתחות, משמאל לימין. לחצו על שורה כדי לבחור מילה בכל הראשים. כיבוי ראש מאפס רק את התרומה שלו לפלט.</p>
      <h4>מחברים את הווקטורים בזה אחר זה</h4>${stripe(z)}
      <p>ששת המספרים מסודרים משמאל לימין, זוג מכל ראש. מטריצה נלמדת נוספת, <bdi>W<sup>O</sup></bdi>, מערבבת אותם ויוצרת שישה רכיבים חדשים עבור ״${words()[row]}״. בחרו רכיב כדי לראות את החישוב.</p>${stripe(y,true)}`;
    const both=[0,1].map(s=>M.multi(M.input(s),weights,wo,options,enabled).normalized[3]);
    const gap=M.norm(both[0].map((v,i)=>v-both[1][i]));
    $('#compare').innerHTML=`<h4>בחזרה לעכבר שלנו</h4>
      <p>בשני המשפטים ״העכבר״ התחיל באותו וקטור, ${vec(M.input(0)[3])}. הנה הייצוגים שלו אחרי שילוב הראשים, חיבור המעקף והנרמול, לפי ההגדרות שבחרתם.</p>
      <div class="twins">${both.map((v,i)=>`<div style="--tone:${colors[i]}"><strong>${M.sentences[i].join(' ')}</strong>
        <div class="mini-bars" dir="ltr">${v.map(t=>`<div><i class="${t>=0?'positive':'negative'}" style="height:${Math.abs(t)*21}%"></i><span>${num(t,2)}</span></div>`).join('')}</div></div>`).join('')}</div>
      <p>${gap<1e-7?'כרגע שתי התוצאות זהות. הפעילו את שני הראשים הראשונים או אפסו את המעבדה כדי להחזיר את ההבדל.':`מרחק הקו הישר בין שני הווקטורים עלה מאפס ל־<bdi>${num(gap,3)}</bdi>. אותו קלט מקומי קיבל שני ייצוגים שונים בזכות המילים שסביבו. עכשיו כבו את שני הראשים הראשונים ובדקו מה נותר מההבדל.`}</p>`;
    const nums=[1,2,3,4,5,6];
    $('#output-calc').innerHTML=`<div class="split"><div><h4 dir="ltr">W<sup>O</sup> <small>6 × 6</small></h4><div id="wo">${heat(wo,{side:nums,top:nums,pick:'wo'})}</div></div><div><h4>רכיב ${output+1} בפלט</h4><p>מכפילים את הווקטור המשורשר בעמודה ${output+1} של המטריצה. המספרים המוצגים מעוגלים.</p>
      <div class="formula">${z.map((v,i)=>num(v,3)+'×'+wo[i][output]).join(' + ')} ≈ <b>${num(y[output],4)}</b></div></div></div>
      <p>במאמר מוסיפים את הקלט לפלט הקשב בחיבור מעקף, ואז מנרמלים כל שורה סביב הממוצע שלה. להמחשה, כאן אין השמטה אקראית, גורמי הכפל בנרמול הם 1 וההטיות אפס.</p>
      <div class="formula">X + Y ≈ ${vec(model.residual[row],3)}<br>LayerNorm(X + Y) ≈ ${vec(model.normalized[row],3)}</div>`;
    $$('#wo .cell').forEach((el,i)=>el.classList.toggle('chosen',i%6===output));
  }
  function render(keepSlider=false){
    calc();query();
    $$('.steps button').forEach((b,i)=>b.setAttribute('aria-pressed',step===i));
    $('#prev').disabled=step===0;
    $('#next').innerHTML=(step===3?'לכל הראשים':'לשלב הבא')+icon('left');
    const html=[projection,scores,probs,values][step]();
    // Keep the live range control mounted while dragging it, including on touch screens.
    if(keepSlider){
      const box=document.createElement('div');box.innerHTML=html;
      const selector=step===0?['#projections','#dot-product','.slider output','#step>p:last-child']:step===3?['.products','.formula','.slider output','#centroid']:['.matrix','.slider output','.split>div:last-child'];
      for(const key of selector){
        const src=box.querySelector(key.replace('#step>',':scope>'));
        $('#step').querySelector(key).innerHTML=src.innerHTML;
      }
    } else $('#step').innerHTML=html;
    readout();multi();
  }
  function navigate(i){
    if(i===4){location.hash='heads';return;}
    step=i;render();
    if($('.steps').getBoundingClientRect().top<72) $('.steps').scrollIntoView({block:'start'});
  }
  $$('.steps button').forEach((b,i)=>b.onclick=()=>navigate(i));
  $('#prev').onclick=()=>navigate(step-1);$('#next').onclick=()=>navigate(step+1);
  $$('#attention .headpicker button').forEach((b,i)=>b.onclick=()=>{head=i;render();});
  $('#lab-reset').onclick=()=>{reset();selectContext(0);};
  document.addEventListener('contextchange',()=>render());
  function handle(e){
    const t=e.target.closest('button,input');if(!t)return;
    const d=t.dataset,pair=s=>s.split(',').map(Number);
    if(d.query!=null) row=+d.query;
    else if(d.kind){kind=d.kind;parameter=kind==='Q'?[2,0]:kind==='K'?[3,0]:[4,0];}
    else if(d.resetq) weights[head].Q=M.weights()[head].Q;
    else if(d.restore) weights[head][kind]=M.weights()[head][kind];
    else if(d.weight)parameter=pair(d.weight);
    else if(d.projected){const [r,j]=pair(d.projected);if(kind==='Q')row=r;else col=r;parameter[1]=j;}
    else if(d.pair)[row,col]=pair(d.pair);
    else if(t.id==='scale')options.scaled=t.checked;
    else if(t.id==='mask')options.causal=t.checked;
    else if(d.head!=null)enabled[+d.head]=t.checked;
    else if(d.map) row=pair(d.map)[0];
    else if(d.out!=null||d.wo){output=d.wo?pair(d.wo)[1]:+d.out;$('#output-calc').parentNode.open=true;}
    else return;
    const els=[...e.currentTarget.querySelectorAll('button,input')], index=els.indexOf(t);
    render();
    const next=e.currentTarget.querySelectorAll('button,input')[index];
    if(next)next.focus({preventScroll:true});
    if(d.out!=null&&$('#output-calc').getBoundingClientRect().top>innerHeight*.8)$('#concat .stripe:last-child').scrollIntoView();
  }
  $('.lab').addEventListener('click',handle);$('#heads .panel').addEventListener('click',handle);
  $('#step').oninput=e=>{
    const t=e.target;
    if(t.id==='param')weights[head][kind][parameter[0]][parameter[1]]=+t.value;
    else if(t.id==='temp')options.temperature=+t.value;
    else return;
    render(true);
  };
  reset();render();
})();
