// fight.js: לוגיקת הקרב. קוד טהור.
// הפגיעה נקבעת גיאומטרית: נקודת הפגיעה של האגרוף או הרגל מול ראש וגו היריב.

import { DIM, add, mul, norm, segSeg, solve, solidify, pushTorso, chestOf, clonePose, mirrorPose, shiftPose, lerpPose, sub, len, distToSeg } from './body.js';
import { TECH, REACH, KAMAE, STAND, poseAt, techFor, strikingPoint } from './techniques.js';
import { smooth, mix, plant } from './motion.js';

const KAMAE_M = mirrorPose(KAMAE);
export const ARENA = 4.2;       // חצי אורך הזירה
const MIN_GAP = 0.74;           // מרחק מינימלי בין האגנים
const BUFFER = 0.22;            // כמה זמן פקודה מחכה לסוף הטכניקה הנוכחית

export class Fighter {
  constructor(idx, x) {
    this.idx = idx;
    this.dir = idx === 0 ? 1 : -1;
    this.reset(x);
  }
  reset(x) {
    this.x = x; this.mir = false; this.hp = 100;
    this.cur = clonePose(STAND);
    this.tech = null; this.t = 0; this.from = null;
    this.hitDone = false; this.hold = false;
    this.hitstop = 0; this.slow = 0; this.kb = 0;
    this.buf = null; this.bufAge = 0;
    this.last = null; this.lastAge = 9;     // הטכניקה האחרונה, לתצוגה
    this.blockedAt = -9; this.techSeq = 0;
    this.kimeAge = 9; this.kimeNow = false;
    this.J = solve(this.cur);
  }
  get kamae() { return this.mir ? KAMAE_M : KAMAE; }
  get busy() { return !!this.tech; }
  get down() { return this.tech && this.tech.kind === 'ko'; }

  start(tech, scale = 1) {
    this.tech = tech; this.t = 0; this.scale = scale;
    this.from = clonePose(this.cur);
    this.stepX = 0;
    this.shorten = 0;
    this.startX = this.x;
    this.hitDone = false; this.hold = false; this.techSeq++;
    if (tech.name && tech.kind !== 'cine') { this.last = tech; this.lastAge = 0; }
  }

  // נקודה מקומית -> עולם
  world(p) { return [this.x + this.dir * p[0], p[1], this.dir * p[2]]; }

  update(dt, inp, canAct) {
    this.lastAge += dt; this.kimeAge += dt;
    if (this.kb) {
      const s = this.kb * Math.min(1, dt * 14);
      this.x -= this.dir * s; this.kb -= s;
      if (Math.abs(this.kb) < 0.002) this.kb = 0;
    }
    if (this.hitstop > 0) { this.hitstop -= dt; return; }

    // קליטת פקודות
    if (inp && canAct) {
      for (const a of inp.actions) { this.buf = { a, level: inp.level }; this.bufAge = 0; }
      this.hold = !!inp.hold;
    }
    if (this.buf) { this.bufAge += dt; if (this.bufAge > BUFFER) this.buf = null; }

    if (this.tech) {
      let d = dt / (this.scale || 1);
      if (this.slow > 0) { this.slow -= dt; d *= 0.4; }
      const tk = this.tech;
      const nt = this.t + d;
      // החזקת חסימה כל עוד המקש לחוץ
      const tPrev = this.t;
      if (tk.hold && this.hold && this.t <= tk.hold && nt > tk.hold) this.t = tk.hold;
      else this.t = nt;
      for (const k of tk.keys) if (k.kime && tPrev < k.t && this.t >= k.t) { this.kimeAge = 0; this.kimeNow = true; }
      // חסימה ששוחררה מתקצרת, כדי לאפשר התקפת נגד מהירה
      if (tk.kind === 'block' && !this.hold && this.t > 0.22 && this.t < 0.42) this.t = 0.42;
      if (this.t >= tk.dur) {
        if (tk.stay) { this.t = tk.dur; this.cur = poseAt(tk, tk.dur, this.from, this.mir, this.cur); }
        else this.finish();
      } else {
        this.cur = poseAt(tk, this.t, this.from, this.mir, this.cur);
        if (tk.kind==='react') this.catchBalance();
        if (this.shorten) {
          // Shorten the lunge instead of shoving the opponent with the
          // hips. Keep the original front foot down until the follow-up.
          const progress=smooth(this.t/.35), follow=smooth((this.t-.62)/.30);
          this.cur.pel[0]-=this.shorten*progress;
          this.cur[this.mir?'fL':'fR'][0]-=this.shorten*progress;
          this.cur[this.mir?'fR':'fL'][0]-=this.shorten*follow;
        }
        // Update the ground position continuously during yori-ashi. The
        // guard, AI range and arena edge now follow the same hip position.
        if (tk.kind==='move') {
          const dx=this.cur.pel[0];
          this.x+=this.dir*(dx-this.stepX);
          this.stepX=dx;
          this.cur=shiftPose(this.cur,-dx);
        }
      }
    }
    if (!this.tech && canAct) {
      // מצב חופשי: פקודה ממתינה, תנועה, או חזרה לקמאה
      if (this.buf) {
        const tk = techFor(this.buf.a, this.buf.level);
        this.buf = null;
        if (tk) { this.start(tk); return; }
      }
      if (inp && inp.move) { this.start(inp.move > 0 ? TECH.stepF : TECH.stepB); return; }
    }
    if (!this.tech) this.cur = lerpPose(this.cur, this.kamae, Math.min(1, dt * 14), this.cur);
  }

  finish() {
    const tk = this.tech;
    this.x += this.dir * (tk.advance - this.stepX - this.shorten);
    if (tk.sw) this.mir = !this.mir;
    this.tech = null;
    this.cur = clonePose(this.kamae);
  }

  // לוחם שנקטע באמצע התקדמות: מעבירים את נקודת המוצא אל מתחת לגוף כדי שלא "יוחזר" אחורה
  rebase() {
    const dx = this.cur.pel[0];
    if (Math.abs(dx) < 0.05) return;
    this.x += this.dir * dx;
    this.cur = shiftPose(this.cur, -dx);
    this.solve();
  }

  solve() { this.J = solve(this.cur); return this.J; }

  // A struck fighter first catches the body on the rear leg, then
  // retrieves the lead foot. Work from actual displacement (also at a
  // wall) and leave an interrupted kick to complete its landing.
  catchBalance() {
    const travel=(this.startX-this.x)*this.dir;
    if (travel<=0 || this.t>=.32) return;
    for (const s of ['L','R']) {
      const f='f'+s;
      if (this.from[f][1]>.045) continue;
      const lead=(s==='L')!==this.mir;
      const u=smooth((this.t-(lead ? .14 : 0))/(lead ? .18 : .14));
      const lift=4*u*(1-u);
      const foot=this.cur[f];
      const delta=this.from[f][0]+travel-foot[0];
      const load=lead ? .155 : .09;
      foot[0]+=load*Math.tanh(delta/load)*(1-u);
      foot[1]+=(lead ? .022 : .036)*lift;
      this.cur[f+'r'][1]+=.11*lift;
    }
    plant(this.cur);
  }

  // A reach is a target, not permission to pass through the opponent.
  // Feed the adjusted wrist/ankle back to IK before testing for a hit.
  fitReach(other) {
    const tk=this.tech;
    if (this.down || other.down || tk?.kind==='cine') return;
    const d=(other.x-this.x)*this.dir;
    const body=other.J;
    if (d-body.pel[0]-this.cur.pel[0]>1.38) return;
    const limit=pt=>{
      const height=smooth((pt[1]-body.pel[1])/.5);
      const high=smooth((pt[1]-body.chest[1]+.015)/.16);
      const surface=mix(body.pel[0], body.chest[0], height)+.176;
      const front=mix(surface,body.head[0]+.137,high);
      const side=smooth((.39-Math.abs(pt[2]+body.pel[2]))/.2);
      return Math.max(0,pt[0]+front-d)*side;
    };
    let changed=false;
    for (const s of ['L','R']) {
      const hand=this.J['hand'+s], extra=this.J['open'+s]*.085;
      const depth=limit([hand[0]+extra,hand[1],hand[2]]);
      if (depth>0) {
        this.cur['h'+s][0]-=depth;
        changed=true;
      }
    }
    if(tk?.hit?.limb.startsWith('foot')) {
      const foot=this.cur['f'+this.hitLimb.at(-1)];
      const depth=limit(strikingPoint(tk,this.J,this.hitLimb))*smooth((foot[1]-.15)/.30);
      if(depth>0) { foot[0]-=depth; changed=true; }
    }
    if(changed) this.solve();
  }

  // האם חוסם כרגע התקפה מהסוג הזה
  blocks(cls) {
    const tk = this.tech;
    if (!tk || tk.kind !== 'block') return false;
    if (this.t < tk.block.from || this.t > tk.block.to) return false;
    return tk.block.covers.includes(cls);
  }
  // נמצא בתוך התקפה שעוד לא הגיעה ליעדה
  get attacking() { return this.tech && this.tech.kind === 'attack' && !this.hitDone; }
  get hitLimb() {
    const l = this.tech.hit.limb;
    if (!this.mir) return l;
    return l.endsWith('L') ? l.slice(0, -1) + 'R' : l.slice(0, -1) + 'L';
  }
}

export class Match {
  constructor() {
    this.f = [new Fighter(0, -1.2), new Fighter(1, 1.2)];
    this.events = [];
    this.restart();
  }
  restart() {
    this.f[0].reset(-1.2); this.f[1].reset(1.2);
    this.phase = 'rei'; this.time = 0; this.winner = -1; this.endT = 0;
    for (const f of this.f) f.start(TECH.rei);
    this.events.push({ type: 'rei' });
  }
  get dist() { return this.f[1].x - this.f[0].x; }

  step(dt, inputs) {
    this.time += dt;
    const [a, b] = this.f;
    const fight = this.phase === 'fight';
    a.update(dt, inputs[0], fight);
    b.update(dt, inputs[1], fight);

    if (this.phase === 'rei' && !a.tech && !b.tech) {
      this.phase = 'fight';
      this.events.push({ type: 'hajime' });
    }
    this.separate();
    this.positionArms();
    for (const f of this.f) if (f.kimeNow) { f.kimeNow = false; this.events.push({ type: 'kime', who: f.idx, kind: f.tech ? f.tech.kind : '', id: f.tech ? f.tech.id : '' }); }

    if (fight) {
      const ha = this.contact(a, b), hb = this.contact(b, a);
      // A simultaneous hit can replace both attacks with reactions.
      // Snapshot each strike before resolving either one.
      const ta=a.tech, tb=b.tech, ca=b.attacking, cb=a.attacking;
      if (ha) this.resolve(a, b, ha, ta, ca);
      if (hb) this.resolve(b, a, hb, tb, cb);
      if (this.phase === 'fight' && (a.hp <= 0 || b.hp <= 0)) {
        this.winner = a.hp <= 0 && b.hp <= 0 ? -1 : a.hp <= 0 ? 1 : 0;
        this.phase = 'ko'; this.endT = this.time;
        this.events.push({ type: 'ko', winner: this.winner });
      }
    }
    if (this.phase === 'ko' && this.time - this.endT > 1.4) {
      this.phase = 'done';
      for (const f of this.f) if (f.hp > 0) { f.rebase(); f.start(TECH.yame); }
      this.events.push({ type: 'yame', winner: this.winner });
    }
  }

  // The technique viewer and a match share the same reach limits.
  positionArms() {
    const [a,b]=this.f;
    const fight=this.phase==='fight';
    a.solve(); b.solve();
    if (fight) for (const f of this.f) {
      const other=this.f[1-f.idx];
      if (f.tech?.name==='oi-zuki' && f.t===0) {
        const space=this.dist-other.cur.pel[0];
        f.shorten=Math.min(.39,Math.max(0,REACH[f.tech.id].x+.145-space));
      }
      f.fitReach(other);
    }
    // Both kick targets must be resolved before moving a guard out of
    // the way of a raised knee. Otherwise player order affects contact.
    if (fight && this.dist-a.cur.pel[0]-b.cur.pel[0]<1.44) {
      solidify(a.cur, 4, b.J, this.dist);
      solidify(b.cur, 4, a.J, this.dist);
      a.solve(); b.solve();
    }
  }

  // האם נקודת הפגיעה של התוקף נגעה בגוף היריב
  contact(att, def) {
    const tk = att.tech;
    if (!tk || !tk.hit || att.hitDone || def.down) return null;
    if (att.t < tk.hit.from || att.t > tk.hit.to) return null;
    const s = att.world(strikingPoint(tk,att.J,att.hitLimb));
    const head = def.world(def.J.head);
    if (len(sub(s, head)) < DIM.headR + 0.07) return { at: s, zone: 'J' };
    // A rising kick must not freeze at belt height for a jodan impact.
    if (tk.hit.cls==='J' && s[1]<head[1]-.18) return null;
    const p0 = def.world(def.J.pel), p1 = def.world(def.J.chest);
    // A turned shoulder can arrest a fist outside the old circular
    // hit zone. Test its knuckles against the same gi that stopped it.
    const local=[def.dir*(s[0]-def.x),s[1],def.dir*s[2]];
    const touches=tk.hit.limb.startsWith('hand') && pushTorso(local,def.J,.055);
    if (touches || distToSeg(s, p0, p1) < DIM.torsoR + 0.05) return { at: s, zone: s[1] > p1[1] + 0.06 ? 'J' : s[1] > p0[1] + 0.22 ? 'C' : 'G' };
    return null;
  }

  resolve(att, def, c, tk, counter) {
    const h = tk.hit;
    if (h.cls === 'J') c.zone = 'J';   // התקפת ג'ודאן שנגעה בדרך למעלה נחשבת לפי היעד
    att.hitDone = true;
    if (def.blocks(h.cls)) {
      att.slow = 0.28; att.hitstop = 0.04;
      def.kb += 0.06; def.blockedAt = this.time;
      this.events.push({ type: 'block', who: def.idx, at: c.at, tech: def.tech.id });
      return;
    }
    const dmg = Math.round(h.dmg * (counter ? 1.5 : 1));
    def.hp = Math.max(0, def.hp - dmg);
    if (att.tech===tk) att.hitstop = .035;
    def.rebase();
    def.kb += 0.10 + dmg * 0.012;
    def.hitstop = 0;
    def.buf = null;
    if (def.hp <= 0) def.start(TECH.ko);
    else def.start(c.zone === 'J' ? TECH.hitJ : TECH.hitC, Math.max(0.8, Math.min(1.5, dmg / 12)));
    this.events.push({ type: 'hit', who: att.idx, at: c.at, dmg, counter, zone: c.zone, tech: tk.id, kiai: dmg >= 14 });
  }

  // גופים לא עוברים זה דרך זה, ואין יציאה מהזירה
  separate() {
    const [a, b] = this.f;
    // Two simultaneous lunges can put the elbows through the opposite
    // shoulder even when there is ample space between the belts.
    const lean=f=>chestOf(f.cur)[0]-f.cur.pel[0];
    const clearance=Math.max(MIN_GAP,.65+lean(a)+lean(b));
    if (!a.down && !b.down) {
      const pa = a.x + a.cur.pel[0], pb = b.x - b.cur.pel[0];
      const over = clearance - (pb - pa);
      if (over > 0) {
        const am = a.tech && a.tech.advance > 0, bm = b.tech && b.tech.advance > 0;
        const wa = am && !bm ? 0 : bm && !am ? 1 : 0.5;
        a.x -= over * wa; b.x += over * (1 - wa);
      }
    }
    // At a wall transfer only the blocked displacement to the other
    // fighter, preserving the space between them.
    if (a.x < -ARENA) {
      a.x=-ARENA;
      if (!a.down && !b.down) b.x=Math.max(b.x,a.x+a.cur.pel[0]+clearance+b.cur.pel[0]);
    }
    if (b.x > ARENA) {
      b.x=ARENA;
      if (!a.down && !b.down) a.x=Math.min(a.x,b.x-b.cur.pel[0]-clearance-a.cur.pel[0]);
    }
  }
}

// Use the same blend for breathing and folding the guard at short range.
export function guardWeight(f) {
  const t=f.tech;
  if (!t || t.kind==='move') return 1;
  const start=t.kind==='attack' || t.kind==='block' ? 1-smooth(f.t/.09) : 0;
  return Math.max(start,t.stay ? 0 : smooth(1-(t.dur-f.t)/.13));
}

// Let the guard yield to an incoming strike. Work on the displayed
// poses only: the score and the input window are simulation decisions.
function partArms(poses,J,gap,weights) {
  const intoLeft=p=>[gap-p[0],p[1],-p[2]];
  const arms=J.map((j,i)=>['L','R'].map(s=>{
    const a=j['el'+s], wr=j['wr'+s];
    const tip=add(wr,mul(norm(sub(wr,a)),.10+.07*j['open'+s]));
    return {s,a:i?intoLeft(a):a,b:i?intoLeft(tip):tip};
  }));
  let moved=false;
  for(const l of arms[0]) for(const r of arms[1]) {
    const [a,b,u,v]=segSeg(l.a,l.b,r.a,r.b);
    const d=sub(a,b), distance=len(d);
    const room=.13-.025*(u+v);
    if (distance>=room) continue;
    // Near a crossing the closest-points normal can flip in one frame.
    // Bias separation toward the outside of the leading arm.
    const outside=l.s===r.s ? (l.s==='L' ? -1 : 1) : (l.a[2]<r.a[2] ? -1 : 1);
    d[2]+=outside*.055*(1-smooth(distance/.085));
    const delta=mul(norm(d),Math.min(.072,room-distance));
    const share=weights[0]/(weights[0]+weights[1]);
    const x='h'+l.s, y='h'+r.s;
    poses[0][x]=add(poses[0][x],mul(delta,share));
    poses[1][y]=add(poses[1][y],mul([delta[0],-delta[1],delta[2]],1-share));
    moved=true;
  }
  return moved;
}

// Poses are disposable copies with the breathing and settling already
// applied. Always sample both sides before applying a pair of corrections.
export function displayPair(match,poses) {
  const gap=match.dist;
  const space=gap-poses[0].pel[0]-poses[1].pel[0];
  if (match.phase!=='fight' || space>1.65)
    return poses.map(p=>solve(solidify(p,2)));
  const weights=match.f.map((f,i)=>{
    const amount=guardWeight(f)*smooth((1.44-space)/.63);
    const p=poses[i], s=f.mir ? 'R':'L';
    const h=p['h'+s];
    h[0]-=.136*amount;
    h[1]+=.037*amount;
    h[2]+=(f.mir ? 1 : -1)*.074*amount;
    p['g'+s][1]-=.32*amount;
    const incoming=match.f[1-i].tech?.hit;
    if (incoming && f.blocks(incoming.cls)) return .16;
    return f.tech?.hit?.limb.startsWith('hand') ? .32 : 1;
  });
  let J=poses.map(solve);
  for(let pass=0;pass<3;pass++) {
    const moved=partArms(poses,J,gap,weights);
    if (!moved && pass>0) break;
    J=poses.map((p,i)=>solve(solidify(p,2,J[1-i],gap)));
  }
  return J;
}
