import {clamp} from './land.js';

// Broad phase in horizontal cells. Test the actual opening of the viaduct,
// tapered crowns, roof slopes and spires instead of a smoothed height envelope.
export function scenery({ground,trees,village}){
  const cells=new Map(),cell=x=>Math.floor(x/24);
  function add(x,z,r,shape){
    for(let j=cell(z-r);j<=cell(z+r);j++)for(let i=cell(x-r);i<=cell(x+r);i++){
      const id=j*512+i;
      if(!cells.has(id))cells.set(id,[]);
      cells.get(id).push(shape);
    }
  }
  for(let i=0;i<trees.length;i+=5){
    const x=trees[i],z=trees[i+1],h=trees[i+2],y=ground(x,z);
    if(y>.5)add(x,z,h*.23+1,{type:'tree',x,z,y,h,pine:trees[i+3]<2});
  }
  for(const [x,z,r,style,angle=0] of village.plots){
    const c=Math.cos(angle),s=Math.sin(angle),w=.63*r,d=.73*r,y=ground(x,z);
    const h=style?10:village.eaves?.get(x+','+z)??7.5;
    add(x,z,r+4,{type:'house',x,y,z,c,s,w,d,h,rise:w*(style?1.1:.54)});
    if(style)add(x+s*d,z+c*d,6,{type:'tower',x:x+s*d,y,z:z+c*d,c,s});
  }
  for(const [x,z,a] of village.boats||[])add(x,z,6,{type:'boat',x,z,y:0,c:Math.cos(a),s:Math.sin(a)});
  function obstacle(x,y,z,r=0){
    if(!village.custom&&Math.abs(z-662)<4.1+r && x>=-128-r && x<=37.5+r && y<=48.35+r){
      const u=x+120;
      if(y>=44.8-r || u>138&&y>36-r)return 'bridge';
      if(u>=-1.8-r && u<=139.85+r){
        const dx=Math.abs(u-Math.round(u/23)*23);
        if(dx<1.8+r || y>33+Math.sqrt(Math.max(0,9.8**2-(11.5-dx)**2))-r)return 'bridge';
      }
    }
    const shapes=cells.get(cell(z)*512+cell(x));
    if(!shapes)return;
    for(const q of shapes){
      const h=y-r-q.y,dx=x-q.x,dz=z-q.z;
      if(q.type==='tree'){
        if(h>q.h)continue;
        const t=clamp(h/q.h);
        const width=q.pine?.165*clamp((1-t)*1.4):.19*Math.sqrt(clamp(1-((t-.59)/.42)**2));
        if(dx*dx+dz*dz<(Math.max(.24,width*q.h)+r)**2)return q.type;
        continue;
      }
      const u=Math.abs(q.c*dx-q.s*dz),v=Math.abs(q.s*dx+q.c*dz);
      if(q.type==='house'){
        if(u<q.w+1+r && v<q.d+1+r && h<q.h+q.rise*(1-u/(q.w+1)))return q.type;
      }else if(q.type==='tower'){
        if(h<38&&Math.max(u,v)<r+3.15*clamp((38-h)/17))return q.type;
      }else if(v<4.2+r && (h<2&&u<1.32+r || h<15-v*2.8&&u<.12+r))return q.type;
    }
  };

  obstacle.top=(x,z)=>{
    let h=!village.custom&&Math.abs(z-662)<5&&x>-129&&x<39?48.35:-1e9;
    const shapes=cells.get(cell(z)*512+cell(x));
    if(shapes)for(const a of shapes){
      const r=a.type==='tree'?a.h*.19+1:a.type==='house'?Math.max(a.w,a.d)+1:4;
      if(Math.hypot(x-a.x,z-a.z)<r)h=Math.max(h,a.y+(a.type==='tower'?38:a.h??14)+(a.rise||0));
    }
    return h;
  };
  return obstacle;
}
