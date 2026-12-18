'use strict';
(()=>{
  let q,history;
  function train(steps){
    if(!steps){q=-.6;history=[M.learning(q).loss];}
    for(let i=0;i<steps;i++){
      q-=.2*M.learning(q).gradient;history.push(M.learning(q).loss);
    }
    const {a,p,loss,gradient}=M.learning(q);
    $('#training').innerHTML=`<h4>צעד ${history.length-1} · <bdi>q = ${num(q,3)}</bdi></h4>${a.map((v,i)=>`<div class="metric"><span>${i?'מטעה':'מועיל'}</span><div><i style="width:${v*100}%"></i></div><bdi>${pct(v)}</bdi></div>`).join('')}<div class="between">הסתברות לתשובה הנכונה <strong>${pct(p)}</strong></div>`;
    $('#trend').innerHTML=`<div class="between"><h4>הפסד לאורך האימון</h4><bdi class="mono">${num(loss,4)}</bdi></div>
      <svg viewBox="0 0 400 100" aria-label="ההפסד ההתחלתי ${num(history[0],2)} והנוכחי ${num(loss,4)}" dir="ltr">
      <path d="M5 6V95H395" stroke="var(--line)" fill="none"/>
      <polyline points="${history.map((n,i)=>(5+390*i/Math.max(10,history.length-1))+','+(95-88*n/history[0])).join(' ')}" stroke="var(--teal)" stroke-width="3" fill="none"/>
      <circle cx="${5+390*(history.length-1)/Math.max(10,history.length-1)}" cy="${95-88*loss/history[0]}" r="5" fill="var(--teal)"/></svg><small>הצעדים מתקדמים משמאל לימין. ככל שההפסד קטן, התחזית משתפרת.</small>`;
    $('#gradient').textContent='q′ = '+num(q,4)+' − 0.2 × ('+num(gradient,5)+') ≈ '+num(q-.2*gradient,4);
  }
  $('#train').onclick=()=>train(1);$('#train-ten').onclick=()=>train(10);
  $('#train-reset').onclick=()=>train(0);train(0);
})();

(()=>{
  const stations=[
    ['שיבוץ ומיקום','מה נכנס למקודד?','מפצלים את משפט המקור לטוקנים. לכל מזהה טוקן שולפים שורה מטבלת שיבוצים נלמדת. במודל הבסיסי כופלים אותה בשורש 512 ומוסיפים וקטור מיקום באורך 512. המיקום מאפשר להבחין בין סדרי מילים.','X = √512 · Embedding + PE'],
    ['קשב עצמי','כל מילה קוראת את כל המשפט','שאילתות, מפתחות וערכים מגיעים מאותו רצף של המקודד. כל טוקן יכול לאסוף מידע גם ממילים שמופיעות אחריו. כך המילה mouse יכולה לקבל רמז מהמילה computer.','Q = XW_Q · K = XW_K · V = XW_V'],
    ['רשת קדימה','עיבוד נפרד לכל מיקום','אחרי שהקשב ערבב מידע בין מילים, אותה רשת מעבדת כל שורה בנפרד. במודל הבסיסי היא מרחיבה מ־512 ל־2048 רכיבים, מאפסת ערכים שליליים בעזרת ReLU ומקרינה חזרה ל־512. אחרי שש שכבות מתקבל זיכרון המקודד H.','FFN(x) = ReLU(xW₁ + b₁)W₂ + b₂'],
    ['שיבוץ ומיקום','מה נכנס למפענח?','באימון מזיזים את תרגום היעד במקום אחד. התו הראשון הוא סימן התחלה, וכל מיקום אמור לחזות את הטוקן שאחריו. ביצירה בפועל המפענח מקבל את המילים שכבר יצר. גם כאן מוסיפים קידוד מיקום.','⟨start⟩ → נועה → חיברה → את → …'],
    ['קשב עצמי ממוסך','איך מונעים הצצה לתשובה?','בעת אימון כל התרגום זמין בבת אחת. במיקום ״חיברה״ מותר לקרוא את סימן ההתחלה, את ״נועה״ ואת ״חיברה״ עצמה כדי לחזות את ״את״. מסכה חוסמת כל מפתח עתידי לפני softmax.','score(i, j) = −∞   if j > i'],
    ['קשב צולב','שיחה בין שני המגדלים','המפענח שואל מתוך הייצוג שלו D איזה מידע הוא צריך מהמקור. המפתחות והערכים מגיעים מהפלט הסופי של המקודד H. מספר השורות במפת הקשב הוא אורך הקידומת ומספר העמודות הוא אורך המקור.','Q = DW_Q · K = HW_K · V = HW_V'],
    ['רשת קדימה','עוד שכבה, עוד עיבוד','גם כאן מעבדים כל מיקום בנפרד. כל תת־שכבה בשני המגדלים עטופה בחיבור מעקף ובנרמול. במאמר המקורי מנרמלים אחרי החיבור. בזמן אימון מופעלת גם השמטה אקראית על פלט תת־השכבה לפני החיבור.','LayerNorm(x + Sublayer(x))'],
    ['הטלה ו־Softmax','מה תהיה המילה הבאה?','הטלה ליניארית יוצרת ציון לכל טוקן באוצר המילים. כאן softmax הופכת את הציונים להתפלגות על מילים אפשריות, לעומת ההתפלגות על מיקומים בתוך הקשב. בוחרים טוקן, מצרפים אותו לקידומת וחוזרים על הפעולה עד סימן סיום.','P(next token) = softmax(hW + b)']
  ];
  let stage=0,produced=0;
  function connect(){
    const diagram=$('#diagram'),memory=$('.memory'),cross=$('.cross');
    if(!memory||!cross)return;
    const box=diagram.getBoundingClientRect(),from=memory.getBoundingClientRect(),to=cross.getBoundingClientRect();
    const x1=from.left-box.left,y1=from.top+from.height/2-box.top;
    const x2=to.right-box.left,y2=to.top+to.height/2-box.top;
    const mid=(x1+x2)/2;
    $('#bridge').innerHTML=`<path d="M${x1} ${y1} H${mid} V${y2} H${x2+2}" stroke="var(--teal)" fill="none" stroke-width="2" stroke-linejoin="round"/>
      <path d="M${x2} ${y2} l6 -5v10Z" fill="var(--teal)"/><circle cx="${x1}" cy="${y1}" r="3.5" fill="var(--teal)"/>`;
  }
  new ResizeObserver(connect).observe($('#diagram'));
  const target=[...M.sentences[0], '⟨סיום⟩'];
  function render(){
    const button=i=>`<button data-stage="${i}" class="${i===5?'cross':''}" aria-pressed="${i===stage}">${stations[i][0]}${[1,2,4,5,6].includes(i)?'<small dir="ltr">+ Add & Norm</small>':''}</button>`;
    const layers=(list)=>`<div class="layers"><small>× 6 שכבות</small>${list.map(button).join('')}</div>`;
    $('#diagram').innerHTML=`<div class="tower"><h4>מקודד</h4><div class="input-phrase" dir="ltr">Noa connected the mouse to the computer</div>${button(0)}${layers([1,2])}<div class="memory">זיכרון המקודד · H<br>מפתחות וערכים</div></div>
      <div class="tower"><h4>מפענח</h4><div class="input-phrase">⟨התחלה⟩ ${target.slice(0,produced).join(' ')}</div>${button(3)}${layers([4,5,6])}${button(7)}</div><svg id="bridge" aria-hidden="true"></svg>`;
    connect();
    const [,title,desc,eq]=stations[stage];
    $('#explain').innerHTML=`<span class="eyebrow">תחנה ${stage+1} מתוך 8</span><h3>${title}</h3><p>${desc}</p><div class="formula">${eq}</div>`+
      (stage===7?`<div class="reveal"><p>הדמיית תרגום קבועה מראש</p><b>${target.slice(0,produced).join(' ')||'⟨התחלה⟩'}</b><button class="subtle" id="reveal">${produced===target.length?'תרגום מחדש':'חשיפת הטוקן הבא'}</button></div>`:'');
    $('#back').disabled=stage===0;$('#forward').textContent=stage===7?'להתחלה':'לתחנה הבאה';
  }
  $('#diagram').onclick=e=>{
    const b=e.target.closest('button');if(!b)return;
    stage=+b.dataset.stage;render();
    $('#diagram [aria-pressed=true]').focus({preventScroll:true});
  };
  $('#explain').onclick=e=>{if(e.target.id==='reveal'){produced=(produced+1)%(target.length+1);render();$('#reveal').focus({preventScroll:true});}};
  $('#back').onclick=()=>{stage--;render();};
  $('#forward').onclick=()=>{stage=(stage+1)%stations.length;render();};
  render();
  const pos=$('#pos');
  pos.oninput=()=>{
    let n=+pos.value;$('#position').textContent=n;
    $('#waves').innerHTML=`<svg viewBox="0 0 612 150" role="img" aria-label="שלושה זוגות גלים בתדרים שונים">
      ${[25,75,125].map((y,i)=>`<path d="M6 ${y}h600" stroke="var(--line)"/>`+[0,1].map(k=>{
        const component=x=>y-20*M.pe(x)[i*2+k],color=k?'var(--teal)':'var(--violet)';
        return `<polyline stroke="${color}" points="${Array.from({length:601},(_,j)=>(j+6)+','+num(component(j/6))).join(' ')}" stroke-width="1.6" fill="none"/><circle cx="${6+n*6}" cy="${component(n)}" r="3.5" fill="${color}"/>`;
      }).join('')).join('')}<path d="M${6+n*6} 0v150" stroke="var(--ink)" stroke-dasharray="4 4"/></svg>
      <p class="small">סינוס בסגול וקוסינוס בטורקיז · וקטור המיקום ${vec(M.pe(n),3)}</p>`;
  };
  pos.oninput();
})();

(()=>{
  const quiz=[
    ['כל ספירה בווקטור הוכפלה. מה קרה לדמיון הקוסינוס עם וקטור קבוע?',['הוכפל','נשאר קבוע','ירד בחצי'],1,'כפל במספר חיובי משנה את האורך ושומר על הכיוון.'],
    ['איזו מטריצה אפשר לשנות בראש אחד בלי לשנות את מפת הקשב שלו באותה שכבה?',['מטריצת השאילתות','מטריצת המפתחות','מטריצת הערכים'],2,'המשקלים מחושבים מהשאילתות והמפתחות. הערכים משתתפים בשלב האיסוף.'],
    ['מה יקרה אם כל המפתחות המותרים זהים?',['המשקל יתחלק ביניהם שווה בשווה','כל הקשב יגיע למילה הראשונה','כל המשקלים יהיו אפס'],0,'לכל שאילתה יהיו ציונים זהים בכל המיקומים המותרים, ולכן softmax תחלק את המשקל שווה בשווה.'],
    ['איך מחברים את תוצרי הראשים?',['לוקחים ממוצע של מפות הקשב','משרשרים את הפלטים ומכפילים במטריצת פלט','בוחרים את הראש בעל המשקל המרבי'],1,'השרשור שומר מידע נפרד מכל ראש. מטריצת הפלט מאפשרת ללמוד איך לערבב אותו.'],
    ['מאיפה מגיעים המפתחות בקשב הצולב במפענח?',['מהמילים העתידיות בתרגום','מהשאילתה האחרונה במפענח','מפלט המקודד'],2,'הקידומת בתרגום מספקת את השאילתות, והמקור המקודד מספק מפתחות וערכים.']
  ];
  let index=0,score=0,choice=-1;
  function question(){
    $('#quiz-count').textContent=index===quiz.length?'התרגול הושלם':(index+1)+' מתוך '+quiz.length;
    if(index===quiz.length){$('#question').innerHTML=`<h4>${score} תשובות נכונות מתוך ${quiz.length}</h4><button class="subtle" id="advance">לתרגול חוזר</button>`;return;}
    const [q,answers,key,why]=quiz[index];
    $('#question').innerHTML=`<h4>${q}</h4><div class="choices">${answers.map((v,i)=>`<button class="subtle ${choice===-1?'':key===i?'correct':choice===i?'wrong':''}" data-choice="${i}" ${choice!==-1?'disabled':''}>${v}</button>`).join('')}</div>`+
      (choice===-1?'':`<p role="status"><strong>${choice===key?'נכון!':'התשובה היא ״'+answers[key]+'״.'}</strong> ${why}</p><button class="primary" id="advance">${index===quiz.length-1?'לתוצאה':'לשאלה הבאה'}</button>`);
  }
  $('#question').onclick=e=>{
    if(!e.target.matches('button'))return;
    if(e.target.id==='advance'){index=(index+1)%(quiz.length+1);choice=-1;if(!index)score=0;}
    else{choice=+e.target.dataset.choice;if(choice===quiz[index][2])score++;}
    question();($('#advance')||$('#question button')).focus({preventScroll:true});
  };
  question();
  const lessons=[['wjZofJX0v4M','איך טרנספורמר עובד?','Transformers, the tech behind LLMs'],['eMlx5fFNoYc','קשב, צעד אחר צעד','Attention in transformers, visually explained']];
  $('#videos').innerHTML=lessons.map(([id,title,en],i)=>`<div><button class="video" data-video="${i}">${icon('play')}<span>${title}<small dir="ltr">${en}</small></span></button><a class="textbutton" href="https://www.youtube.com/watch?v=${id}" target="_blank" rel="noopener">פתיחה ב־YouTube ${icon('external')}</a></div>`).join('');
  $$('.video').forEach((b,i)=>b.onclick=()=>{
    const [id,title]=lessons[i];b.outerHTML=`<iframe src="https://www.youtube-nocookie.com/embed/${id}?autoplay=1" title="${title}" allow="autoplay; encrypted-media; picture-in-picture" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>`;
  });
})();
