// The west end of the paddock runs straight to the first lip. The remaining
// jumps follow the contours towards the village. X is metres east, Z south.
export const lips = [-1608,-1152,-756,-300];
export const startX = -1752, finishX = 180;
const ease = x => (x = Math.max(0,Math.min(1,x)), x*x*(3-2*x));
export function lineZ(x) {
  const t = x + 1510;
  return 2330 + ease(t/210) * (-0.51*t + 43*Math.sin(t/111)) + 220*ease((x+350)/530);
}
export function trackOffset(x,z) {
  return x < startX || x > finishX ? Infinity : Math.abs(z-lineZ(x));
}
// Sculpt the actual height field used by the physics and the renderer.
// The shoulders are banked. The backs of the lips are steeper than their run-in.
export function shapeTrack({n,cell,half,H}) {
  const raw=H.slice();
  for(let i=0;i<n;i++) {
    const x=i*cell-half;
    if(x<startX || x>finishX) continue;
    const z0=lineZ(x), fade=ease((x-startX)/75)*ease((finishX-x)/65);
    let bed=0, sum=0;
    for(let k=-4;k<=4;k++) {
      const u=(lineZ(x+k*cell)+half)/cell, row=Math.floor(u), f=u-row;
      const weight=5-Math.abs(k), index=row*n+i+k;
      bed+=weight*(raw[index]*(1-f)+raw[index+n]*f);
      sum+=weight;
    }
    bed/=sum;
    let rise=0;
    for(const lip of lips) rise+=6*ease((x-lip+72)/72)*ease((lip+36-x)/36);
    for(let j=Math.floor((z0+half-55)/cell);j<=(z0+half+55)/cell;j++) {
      const d=Math.abs(j*cell-half-z0);
      H[j*n+i]+=fade*(bed-raw[j*n+i])*(1-ease((d-15)/36));
      H[j*n+i]+=fade*(rise*(1-ease((d-10)/30))+1.8*ease((d-9)/14)*(1-ease((d-23)/22)));
    }
  }
}

export const moves = ['', 'SUPERMAN', 'NO HANDER', 'HEEL CLICKER'];
export class Freestyle {
  constructor() {
    this.reset();
  }
  reset() {
    this.assist=true;
    this.furthest=startX;
    this.finished=false;
    this.jumps=this.queued=this.landed=0;
    this.lastLip = null;
    this.timer = this.cool = this.launch = this.pending = this.chain = this.air = this.maxAir = 0;
    this.used = 0;
  }
  // Look one bend ahead. Any steering input takes priority immediately.
  steer(b,turn) {
    const [x,,z]=b.p, [vx,,vz]=b.v;
    if(!this.assist || turn || vx<7 || x<startX || x>finishX || Math.abs(z-lineZ(x))>42) return turn;
    const error=Math.atan2(lineZ(x+48)-z,48)-Math.atan2(vz,vx);
    return Math.max(-0.81,Math.min(0.81,2.2*error));
  }
  // Both the automatic takeoff and the manual hop ask the actual lift jets
  // for a burst. Neither writes position, velocity or attitude.
  jump(g, lip = null) {
    const b=g.bike;
    if (!b.mx || g.state!=='fly' || g.sim.fcs.acro || this.cool>0 ||
        b.agl>10 || b.agl<0.6 || Math.hypot(b.v[0],b.v[2])<10) return false;
    this.launch = lip === null ? 0.73 : 0.62;
    this.cool=2.2;
    this.lastLip=lip;
    if(lip!==null) this.jumps++;
    g.emit('jump');
    return true;
  }
  pose(g,id) {
    const b=g.bike;
    if(g.state!=='fly' || !moves[id]) return;
    if(this.timer>0) {
      if(this.timer<.6) this.queued=id;
      return;
    }
    if (b.agl<6 || (b.v[1]<0 && b.agl+0.7*b.v[1]<4)) {
      g.emit('tooLow'); return;
    }
    this.timer=1.15;
    b.figure=id;
    g.emit('pose',{id});
  }
  // 120 Hz. Only completed figures count. Repeats earn fewer points and
  // only different moves increase the multiplier before returning to earth.
  tick(g) {
    const b=g.bike, [x,,z]=b.p, dt=1/120;
    this.cool=Math.max(0,this.cool-dt);
    this.launch=Math.max(0,this.launch-dt);
    if(b.mx && b.v[0]>12 && trackOffset(x,z)<16) {
      for(const lip of lips) {
        if(g.prevP[0]<lip-19 && x>=lip-19) this.jump(g,lip);
      }
    }
    if(g.ev.id==='mx' && !this.finished && g.prevP[0]<finishX && x>=finishX && Math.abs(z-lineZ(finishX))<28) {
      this.finished=true;
      g.result={time:g.tick/120,medal:0,score:Math.floor(g.score)};
      g.state='finished';
      g.emit('mxEnd',{score:g.result.score});
      this.timer=this.queued=0; b.extension=0; this.drop(); return;
    }
    if(b.agl>6) {
      this.air+=dt;
      this.maxAir=Math.max(this.maxAir,this.air);
    } else if (b.agl<4.5) this.air=0;
    if(this.timer>0) {
      this.timer=Math.max(0,this.timer-dt);
      b.extension=ease((1.15-this.timer)/0.36)*ease(this.timer/0.35);
      if(b.agl<3 && this.timer>0.12) {
        this.timer=0; b.extension=0; this.drop(); g.emit('missPose'); return;
      }
      if(!this.timer) {
        const bit=1<<b.figure, repeat=this.used&bit;
        if(!repeat) this.chain++;
        this.used|=bit;
        this.pending+=repeat?60:[0,350,220,420][b.figure]*this.chain;
        g.emit('combo',{points:this.pending,n:this.chain});
        if(this.queued) {
          const next=this.queued;
          this.queued=0; this.pose(g,next);
        }
      }
    }
    if(this.pending && !this.timer && !g.sim.fcs.acro && b.agl<Math.max(5.8,2.8+0.07*b.airspeed)
        && Math.abs(b.v[1])<5 && !b.crash) {
      const bonus=b.mx && trackOffset(x,z)<14;
      const points=Math.round(this.pending*(bonus?1.5:1));
      this.landed+=this.chain;
      g.score+=points;
      g.emit('bank',{points,bonus});
      this.drop();
    }
  }
  drop() { this.queued=this.used=this.pending=this.chain=0; }
}
