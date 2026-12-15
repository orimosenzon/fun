import {locations} from './flight.js';
import {clamp} from './land.js';
export const $=id=>document.getElementById(id);
const tau=2*Math.PI;
function circle(c,x,y,r,color) {
  c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,tau);c.fill();
}
function arrow(c,x,y,rot,size){
  c.save();c.translate(x,y);c.rotate(rot);c.scale(size,size);
  c.beginPath();c.moveTo(0,-27);c.lineTo(18,20);c.lineTo(0,12);c.lineTo(-18,20);c.closePath();
  c.fillStyle='#ff3443';c.strokeStyle='white';c.lineWidth=5;c.lineJoin='round';
  c.shadowColor='#102633';c.shadowBlur=8;c.fill();c.stroke();c.restore();
}
function compass(yaw){
  const c=$('compass').getContext('2d');
  c.clearRect(0,0,800,116);c.textAlign='center';c.fillStyle='#fff';
  const deg=yaw*180/Math.PI;
  for(let i=Math.floor(deg/5)-11;i<=Math.ceil(deg/5)+11;i++){
    const x=400+(i*5-deg)*7.75;
    const card=i%9===0;
    c.globalAlpha=card?1:.7;
    c.fillRect(x-1.5,49,card?4:2.3,card?21:i%3===0?16:9);
    if(card){
      c.font='600 30px Rubik';c.fillText(['N','NE','E','SE','S','SW','W','NW'][(i/9%8+8)%8],x,103);
    }else if(i%3===0){
      c.font='400 20px Rubik';c.fillText((i*5%360+360)%360,x,96);
    }
  }
  c.globalAlpha=1;c.fillStyle='#ff3945';c.beginPath();c.moveTo(387,14);c.lineTo(413,14);c.lineTo(400,37);c.fill();
}
const chart=new Image();chart.src='assets/chart.png';
let clear;
export function toast(txt){
  $('message').textContent=txt;$('message').classList.add('visible');clearTimeout(clear);
  clear=setTimeout(()=>$('message').classList.remove('visible'),2350);
}
export function instruments(f,sound){
  let found=new Set(),prev='',key='astrajet1:places-v1';
  try{found=new Set(JSON.parse(localStorage.getItem(key)||'[]'))}catch{}
  function drawMap(big){
    const canvas=big?$('bigMap'):$('map').firstChild,c=canvas.getContext('2d');
    const w=canvas.width,h=canvas.height,scale=big?.132:.244;
    const X=x=>w/2+(x-(big?0:f.x))*scale,Y=z=>h/2+(z-(big?0:f.z))*scale;
    c.fillStyle='#264640';c.fillRect(0,0,w,h);
    if(!f.land.chart&&!chart.naturalWidth)return;
    c.drawImage(f.land.chart||chart,X(-3072),Y(-3072),scale*6144,scale*6144);
    if(!big){
      const g=c.createRadialGradient(210,210,0,210,210,209);
      g.addColorStop(0,'#00112900');g.addColorStop(.66,'#061a292b');g.addColorStop(1,'#071d32a5');c.fillStyle=g;c.fillRect(0,0,w,h);
      c.save();c.translate(210,210);
      c.fillStyle='white';
      for(let i=0;i<48;i++){
        c.fillRect(-1.6,-209,3,i%12===0?18:7);c.rotate(tau/48);
      }
      c.font='bold 33px Rubik';c.textAlign='center';c.fillText('N',0,-155);c.restore();
    }
    if(!f.land.custom)locations.forEach(({x,z},k)=>{
      const a=X(x),b=Y(z),r=big?17:9;
      if(!big&&Math.hypot(a-w/2,b-h/2)>177)return;
      circle(c,a,b,r+3,'#0b3345c0');
      circle(c,a,b,r,found.has(k)?'#74e6bd':'#fff');
      c.fillStyle='#0a2734';c.textAlign='center';c.font='600 22px Rubik';
      if(big)c.fillText(k+1,a,b+8);
      else circle(c,a,b,4,'#193842');
    });
    if(!big&&f.course?.nextCp){
      c.strokeStyle='#ffffff99';c.lineWidth=2;c.beginPath();c.moveTo(w/2,h/2);
      for(const gate of f.course.cps.slice(f.course.cp))c.lineTo(X(gate.p[0]),Y(gate.p[2]));
      c.stroke();
      for(const gate of f.course.cps.slice(f.course.cp))circle(c,X(gate.p[0]),Y(gate.p[2]),8,gate===f.course.nextCp?'#ff3848':'#fff');
    }
    arrow(c,X(f.x),Y(f.z),f.yaw,big?.67:1.17);
  }
  function guide(launch){
    drawMap(true);
    $('progress').textContent='ביקרת ב־'+found.size+' מתוך '+locations.length+' נקודות נוף';
    $('locations').replaceChildren();
    if(f.land.takeoff){
      const b=document.createElement('button');b.textContent='נקודת ההמראה שלי';
      b.onclick=()=>launch(-1);$('locations').appendChild(b);
    }
    if(f.land.custom){
      $('progress').textContent=f.land.title;
      $('mapBody').nextElementSibling.textContent='בחרו בנקודת ההמראה כדי לחזור אליה.';
      return;
    }
    $('mapBody').nextElementSibling.textContent='טיסה ליד נקודת נוף תסמן אותה במפה.';
    locations.forEach(({title},i)=>{
      const b=document.createElement('button'),n=document.createElement('b');
      n.textContent=i+1;if(found.has(i))n.classList.add('visited');
      b.append(n,title);b.onclick=()=>launch(i);$('locations').appendChild(b);
    });
  }
  return {guide,draw(alpine=true,game){
    $('speed').textContent=Math.round(f.speed*3.6);$('height').textContent=Math.round(f.clearance);
    $('forces').hidden=!f.age;
    $('drop').hidden=!f.cut;
    $('gLoad').textContent=f.load.toFixed(1)+' G';
    const rate=Math.round(f.vy);
    $('vario').textContent=(rate>0?'↑ ':rate<0?'↓ ':'')+Math.abs(rate)+' M/S';
    $('vario').classList.toggle('sink',rate<-6&&f.clearance<Math.abs(rate)*2);
    $('gauge').firstElementChild.style.width=clamp(f.power*100,4,100)+'%';
    $('hints').style.opacity=f.age>6||f.speed>34?'0':'1';
    $('gauge').firstElementChild.style.background=f.boost>.25?'#88efff':'white';
    f.course=game?.ev?.medals?game:null;
    const code=[game?.ev?.id,game?.cp,f.x|0,f.z|0,(f.yaw*500)|0,chart.naturalWidth,found.size,f.land.version].join();
    if(code!==prev){compass(f.yaw);if(alpine)drawMap(false);prev=code}
    if(alpine&&f.age>0&&!f.crash&&!f.land.custom){
      locations.forEach(({x,z,title},i)=>{
        if(!found.has(i)&&Math.hypot(x-f.x,z-f.z)<117&&f.clearance<240){
          found.add(i);sound.bell();
          try{localStorage.setItem(key,JSON.stringify([...found]))}catch{}
          toast(title+'  ·  '+found.size+' מתוך '+locations.length+(found.size===locations.length?'  ✓  ביקרת בכל הנקודות':''));
        }
      });
    }
  }};
}
