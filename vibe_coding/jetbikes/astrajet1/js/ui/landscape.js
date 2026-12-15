// Each course has its own little travel poster, drawn in layers from back to front.
const palettes = [
 '58a9dc ffe7a2 759ac0 385787 20365a 153337',
 '1478b5 91f5ff 558bb4 2a618e 16476a 0b3346',
 'e37659 ffc985 c77155 954943 582c3b 311e33',
 '7366b6 ffc2bc 9999d2 6164a2 3c4174 212442',
 '56a6bf f7eea9 78a5a1 44848b 256166 143d46',
 'e48643 ffdf91 c88159 966059 623852 342741',
 '485c9c ffaaaa 886e98 665277 343552 192038',
 '77acdc ffd984 a39598 736e88 4d526d 1f384b',
 '1e374c 5fe6ef 307691 20516a 132d43 061425',
 '2c98ce ffebbc 9ebfc6 5579a0 344a6c 1e344f'
];
export function poster(i) {
  const [sky,light,far,mid,near,ink] = palettes[i%palettes.length].split(' ').map(v=>'#'+v);
  let seed = 42 + i;
  const rand = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const path = (d,c) => '<path fill="'+c+'" d="'+d+'"/>';
  let art = '<defs><linearGradient id="sky'+i+'" x2="0" y2="1"><stop stop-color="'+sky+'"/><stop offset="1" stop-color="'+light+'"/></linearGradient></defs>';
  art += path('M0 0H360V121H0Z','url(#sky'+i+')');
  art += '<circle cx="'+(i%2?220:129)+'" cy="48" r="24" fill="#fff7cd"/>';
  for(let k=0;k<7;k++) art+=path('M'+rand()*350+' '+(12+rand()*47)+'l55 -3 18 3Z','#ffffff42');
  for (let layer=0;layer<2;layer++) {
    const y = 76+layer*18;
    for(let x=-30;x<450;x+=63+rand()*48) {
      const h = (i===3?67:42)+rand()*27 - layer*8;
      const p = y-h;
      art+=path('M'+x+' '+p+'l-19 19 -9 2 -74 '+(h-16)+'h202l-61 '+(14-h)+' -15 -1Z',layer?mid:far);
      art+=path('M'+x+' '+p+'l10 29 8 3 19 '+(h-26)+'h63l-61 '+(8-h)+' -15 -1Z','#12244645');
      if(i!==2 && i!==8) art+=path('M'+x+' '+p+'l-19 19 -9 2 -15 11 28 -10 9 -10 -2 10 9 -6 12 10 -6 -14 25 10 -8 -9Z','#fff9edce');
    }
  }
  const lake = i===1||i===5||i===8;
  art+=path('M0 86H360V180H0Z',lake?sky:near);
  if(lake) for(let k=0;k<50;k++) art+=path('M'+rand()*360+' '+(87+rand()*40)+'h'+(4+rand()*32)+'v1h-32Z','#ffffff61');
  if(i===2) art+=path('M0 0H84L96 43 120 53 155 135H0ZM360 0H283L265 56 236 72 210 135H360Z',near);
  if(i===0||i===4||i===7) for(let k=0;k<6;k++) {
    const x=85+k*23, y=75+rand()*19;
    art+=path('M'+x+' '+y+'l10 -9 10 9v14h-20Z',ink)+path('M'+(x+4)+' '+(y+2)+'h4v5h-4Z',light);
    if(k===3) art+=path('M'+x+' '+y+'v-25l6 -24 6 24v25Z',ink);
  }
  if(i===6) for(let k=0;k<6;k++) art+=path('M'+(96+k*23)+' 98v-'+(36+rand()*27)+'l10 -24 10 24v16h7V98Z',ink);
  if(i===8) art+='<circle cx="180" cy="91" r="55" fill="'+ink+'" stroke="'+near+'" stroke-width="15"/><circle cx="180" cy="91" r="44" fill="none" stroke="'+light+'" stroke-width="3"/>';
  if(i===9) for(const [x,y] of [[83,44],[136,24],[242,56]]) art+='<circle cx="'+x+'" cy="'+y+'" r="15" fill="#ff4c30"/>';
  for(let x=0;x<360;x+=3) {
    const y= (lake?133:104)-Math.pow(Math.abs(x-180)/180,2)*54+7*Math.sin(x/40);
    const h=5+rand()*24;
    art+=path('M'+x+' '+(y-h)+'l-7 '+h+'v95h14v-95Z',ink);
  }
  return '<svg aria-hidden="true" viewBox="0 0 360 155" preserveAspectRatio="xMidYMid slice">'+art+'</svg>';
}
