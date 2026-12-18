'use strict';
const $ = sel => document.querySelector(sel);
const $$ = sel => [...document.querySelectorAll(sel)];
const M = LabMath;
const num = (v,n=2) => Number.isFinite(v) ? (Math.abs(v)<.5*10**(-n) ? 0 : v).toFixed(n) : '−∞';
const fmt = (v,n=2) => Number.isFinite(v) ? String(Number(num(v,n))) : '−∞';
const pct = v => num(100*v,1)+'%';
const vec = (a,n=2) => `<bdi class="mono" dir="ltr">[${a.map(v=>fmt(v,n)).join(', ')}]</bdi>`;
const icon = id => `<svg class="icon" aria-hidden="true"><use href="#${id}"/></svg>`;
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
let context=0;
const words = ()=> M.sentences[context];
function selectContext(id) {
  context=id;
  $$('.context button').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.id===id));
  document.dispatchEvent(new Event('contextchange'));
}
function sizedCanvas(canvas,draw) {
  const c=canvas.getContext('2d');
  let w=0,h=0,visible=false,raf=0,last=0;
  function animate(time) {
    if(!visible) return;
    if(time-last>32) { last=time; if(draw(c,w,h,time)===false){raf=0;return;} }
    raf=requestAnimationFrame(animate);
  }
  function refresh(){
    if(visible && !raf) raf=requestAnimationFrame(animate);
  }
  new ResizeObserver(()=>{
    w=canvas.clientWidth;h=canvas.clientHeight;
    const d=Math.min(devicePixelRatio,2);
    canvas.width=w*d; canvas.height=h*d;
    c.setTransform(d,0,0,d,0,0); refresh();
  }).observe(canvas);
  new IntersectionObserver(entries=>{
    visible=entries[0].isIntersecting;
    if(visible) refresh(); else { cancelAnimationFrame(raf);raf=0; }
  }).observe(canvas);
  return refresh;
}
(()=>{
  const nav=$('#nav'), toggle=$('#toggle-nav'),root=document.documentElement;
  function setOpen(open){
    nav.classList.toggle('open',open);toggle.setAttribute('aria-expanded',open);
    toggle.innerHTML=icon(open?'close':'menu');
  }
  toggle.onclick=()=>setOpen(!nav.classList.contains('open'));
  document.addEventListener('click',e=>{if(!e.composedPath().includes(toggle)&&nav.classList.contains('open'))setOpen(false);});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&nav.classList.contains('open')){setOpen(false);toggle.focus();}});
  const links=$$('#nav a'), sections=links.map(a=>$(a.hash));
  function scroll(){
    const index=sections.findLastIndex(s=>s.getBoundingClientRect().top<innerHeight*.34);
    links.forEach((a,i)=>a.classList.toggle('active',i===index&&$('#more').getBoundingClientRect().top>innerHeight*.34));
    $('.progress').style.transform='scaleX('+Math.max(0,scrollY/(root.scrollHeight-innerHeight))+')';
  }
  addEventListener('scroll',scroll,{passive:true}); addEventListener('resize',scroll); scroll();
  function themeLabel(){
    $('#theme').setAttribute('aria-label',root.dataset.theme==='dark'?'מעבר למצב בהיר':'מעבר למצב כהה');
  }
  themeLabel();
  $('#theme').onclick=()=>{
    root.dataset.theme=root.dataset.theme==='dark'?'light':'dark';
    try{localStorage.setItem('tl-theme',root.dataset.theme);}catch(e){}
    themeLabel();document.dispatchEvent(new Event('palette'));
  };
  $$('.context').forEach(el=>{
    el.innerHTML=['עם מחשב','עם גבינה'].map((s,i)=>`<button data-id="${i}" aria-pressed="${i===0}">${s}</button>`).join('');
    el.onclick=e=>{const b=e.target.closest('button');if(b) selectContext(+b.dataset.id);};
  });
  $$('.headpicker').forEach(el=>{
    el.innerHTML=[1,2,3].map(i=>`<button aria-pressed="${i===1}">ראש ${i}</button>`).join('');
  });
})();

// A pair of particle streams, sampled from twisting surfaces around a shared origin.
(()=>{
  let seed=873;
  const rand=()=> (seed=seed*16807%2147483647)/2147483647;
  const tau=Math.PI*2, sin=Math.sin,cos=Math.cos;
  const clouds=[0,1].map(()=>Array.from({length:2350},()=>{
    const t=rand(), d=rand(), phase=rand()*tau, fuzz=rand()**3;
    return {t,d,phase,dx:(rand()-.5)*fuzz*98,dy:(rand()-.5)*fuzz*120,r:.4+rand()**3*1.8,o:.18+rand()*.76};
  }));
  let focus=-1;
  const art=$('.hero-art');
  function point(side,t,r,u,time) {
    const s=side?1:-1, a=t*Math.PI;
    const b=sin(a),x=255*b, y=118*sin(a*2)*(.63+.37*b);
    const wave=sin(3*a+time*.6+u)*r, twist=cos(3*a+time*.6+u)*r;
    return [s*(x+b*42*twist+y*.08),s*(y+x*.21+b*wave*58+sin(time+a*3)*b*10)];
  }
  const draw=sizedCanvas($('#field'),(c,w,h,time)=>{
    const dark=document.documentElement.dataset.theme==='dark';
    const t=reduced ? .85 : time*.00048;
    c.clearRect(0,0,w,h);c.save();c.translate(w*.5,h*.485); c.scale(w/720,h/500);
    for(let side=0;side<=1;side++){
      const colors=side ? ['#00c9bb','#00abae','#1ec9e1','#028bba','#36d69e'] : ['#6251ff','#8150ff','#8a54ff','#473efb','#4798ff'];
      const fade=focus===-1||focus===side ? 1 : .19;
      // Translucent flowing filaments
      for(let i=0;i<38;i++){
        c.beginPath();c.strokeStyle=colors[i%5];c.globalAlpha=fade*(i%6?.15:.36);c.lineWidth=i%6?.72:1.25;
        for(let j=0;j<=130;j++){
          const [x,y]=point(side,j/130,.55+.45*sin(i*.13),i*.44,t);
          c.lineTo(x,y);
        }c.stroke();
      }
      // Distant particles, then near highlights
      clouds[side].forEach((p,i)=>{
        const a=(p.t+t*.018)%1;
        const [x,y]=point(side,a,p.d,p.phase,t);
        c.fillStyle=colors[i%5];c.globalAlpha=p.o*fade;
        c.beginPath();c.arc(x+p.dx,y+p.dy,p.r,0,tau);c.fill();
      });
      const nodes=clouds[side].slice(0,43).map((p,i)=>{
        let [x,y]=point(side,p.t,1.45,p.phase,t*.56);
        return [x+p.dx,y+p.dy,i%5];
      });
      nodes.forEach(([x,y,color],i)=>{
        c.strokeStyle=colors[color];c.lineWidth=.75;
        nodes.slice(i+1).forEach(([u,v])=>{
          if((x-u)**2+(y-v)**2<92**2){
            c.globalAlpha=.27*fade;c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke();
          }
        });
        if(i%2) return;
        c.fillStyle=colors[color];c.globalAlpha=.13*fade;c.beginPath();c.arc(x,y,9,0,tau);c.fill();
        c.globalAlpha=.95*fade;c.beginPath();c.arc(x,y,3.8,0,tau);c.fill();c.lineWidth=1.2;c.strokeStyle=dark?'#162438':'white';c.stroke();
      });
    }
    c.restore();return !reduced;
  });
  function highlight(i){
    focus=i;art.dataset.focus=i;draw();
    $$('.concept').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.context===i));
    $('#art-hint').innerHTML=icon('hand')+(i<0?'לחצו על מילה כדי לשנות את ההקשר':words().join(' ')+' · עברו לניסוי');
  }
  highlight(-1);
  $$('.hero-art button').forEach(b=>b.onclick=()=>{
    const id=+b.dataset.context;
    if(id<0) highlight(-1);else selectContext(id);
  });
  document.addEventListener('contextchange',()=>highlight(context));document.addEventListener('palette',draw);
})();

(()=>{
  let head=0,row=3;
  const block=$('#block');
  function render(){
    const w=words(), m=M.attention(M.input(context),M.weights()[head]);
    const weights=M.softmax(m.logits[row].map((v,i)=>block.checked&&i===4?-Infinity:v));
    const top=weights.indexOf(Math.max(...weights));
    const output=M.mul([weights],m.V)[0];
    const x=i=>540-120*i, y=122;
    const paths=weights.map((a,j)=>{
      if(j===row||!a)return '';
      const height=24+Math.abs(j-row)*21;
      return `<path pathLength="1" d="M${x(j)} ${y} C${x(j)} ${y-height*1.33} ${x(row)} ${y-height*1.33} ${x(row)} ${y}" stroke="url(#arc-color)" stroke-width="${1.75+7*a}" opacity="${.38+.62*Math.sqrt(a)}" fill="none"/><circle cx="${x(j)}" cy="${y}" r="${3+2*a}" fill="var(--violet)"/>`;
    });
    const path=`<path pathLength="1" d="M${x(row)-8} 122 c-34 -49 50 -49 16 0" stroke="var(--violet)" stroke-width="${1.2+6*weights[row]}" opacity=".65" fill="none"/>`;
    $('#arc').innerHTML=`<svg viewBox="0 0 600 128" aria-hidden="true"><defs><linearGradient id="arc-color"><stop stop-color="var(--violet)"/><stop offset="1" stop-color="var(--aqua)"/></linearGradient></defs>${paths.join('')}${weights[row]?path:''}<circle cx="${x(row)}" cy="122" r="5" fill="var(--violet)"/></svg>
      <div class="tokens">${w.map((t,i)=>`<button data-row="${i}" aria-pressed="${i===row}" class="${block.checked&&i===4?'masked':''}"><strong>${t}</strong><bdi>${pct(weights[i])}</bdi><span><i style="width:${100*weights[i]}%"></i></span></button>`).join('')}</div>`;
    $('#arc-label').innerHTML=`משקלי הקשב של <strong>״${w[row]}״</strong> · סה״כ 100%`;
    $$('#intro .headpicker button').forEach((b,i)=>b.setAttribute('aria-pressed',head===i));
    const even=weights.filter(v=>v===weights[top]).length>1;
    $('#focus-result').innerHTML=`<bdi class="big">${pct(weights[top])}</bdi>
      <h3>${even?'לכל מילה גלויה':(top===row?'קשב לעצמה':`מ־״${w[top]}״ אל ״${w[row]}״`)}</h3>
      <p>${even?'כל הציונים הגלויים שווים. הפלט הוא הממוצע של הערכים הגלויים.':block.checked?'חסמנו את המפתח האחרון. המשקל שלו מתאפס ושאר המשקלים גדלים ביחס קבוע.':row!==3?'שינוי המילה הקוראת משנה את השאילתה. כל המילים, כולל היא עצמה, יכולות לשלוח לה מידע.':['כאן הרמז החזק ביותר מגיע מהמילה ״'+w[4]+'״. החליפו משפט ועקבו אחרי הסימן של הרכיב הראשון בפלט.','הראש הזה מתמקד בפעולה. ״'+w[1]+'״ מספרת לנו מה נועה עשתה עם העכבר.','בראש הזה, רוב המידע מגיע מנועה, מי שביצעה את הפעולה. נסו לבחור את הפועל.'][head]}</p><div class="small">פלט הראש ${vec(output)}</div>`;
  }
  $('#arc').onclick=e=>{const b=e.target.closest('button');if(b){row=+b.dataset.row;render();$$('#arc button')[row].focus({preventScroll:true});}};
  $$('#intro .headpicker button').forEach((b,i)=>b.onclick=()=>{head=i;render();});
  block.onchange=render;
  $('#reset-arc').onclick=()=>{head=0;row=3;block.checked=false;selectContext(0);};
  document.addEventListener('contextchange',render);render();
})();

(()=>{
  const names=['עכבר','חתול','כלב','מקלדת','מחשב'],features=['גבינה','גינה','מסך','כבל'];
  const start=[[2,1,1,1],[5,4,1,0],[2,6,0,0],[0,0,5,4],[0,0,3,5]];
  let counts,history=[];
  const sentence=(i,j)=>'ראיתי '+names[i]+' ליד ה'+features[j];
  $('#samples').innerHTML=features.map((_,j)=>`<button class="subtle" data-j="${j}">+ ${sentence(0,j)}</button>`).join('');
  function change(i,j){
    history.push(counts.map(r=>r.slice())); if(history.length>200) history.shift();
    if(i<0)counts[0]=counts[0].map(a=>a*2);else counts[i][j]++;
    render();
  }
  function render(){
    $('#sentence-count').textContent=M.sum(counts.map(M.sum))+' משפטים';
    $('#counts').innerHTML='<div></div>'+features.map(f=>`<span>${f}</span>`).join('')+
      counts.map((row,i)=>`<b>${names[i]}</b>`+row.map((a,j)=>`<button aria-label="${sentence(i,j)}, ${a} הופעות. הוספה" data-i="${i}" data-j="${j}" style="--shade:${a/Math.max(...counts.flat())}">${a}</button>`).join('')).join('');
    const rank=counts.map((r,i)=>({i,v:M.cosine(counts[0],r)})).slice(1).sort((a,b)=>b.v-a.v);
    $('#sim-bars').innerHTML=rank.map(({i,v})=>`<div class="metric"><span>${names[i]}</span><div><i style="width:${v*100}%"></i></div><bdi>${num(v,3)}</bdi></div>`).join('')+
      `<p>השכן הקרוב ביותר כרגע הוא <b>${names[rank[0].i]}</b>. וקטור הספירות של עכבר הוא ${vec(counts[0])} לפי סדר הרמזים מימין לשמאל.</p>`;
    $('#sentences').innerHTML=counts.map((row,i)=>row.map((v,j)=>v?`<span>${sentence(i,j)} × ${v}</span>`:'').join('')).join('');
    $('#double').disabled=Math.max(...counts[0])>999;$('#undo').disabled=!history.length;
  }
  $('#samples').onclick=e=>{if(e.target.matches('button'))change(0,+e.target.dataset.j);};
  $('#counts').onclick=e=>{if(e.target.matches('button')){const {i,j}=e.target.dataset;change(+i,+j);$('#counts [data-i="'+i+'"][data-j="'+j+'"]').focus({preventScroll:true});}};
  $('#double').onclick=()=>change(-1);
  $('#undo').onclick=()=>{counts=history.pop();render();};
  $('#corpus-reset').onclick=()=>{counts=start.map(r=>r.slice());history=[];render();};$('#corpus-reset').onclick();
})();
