import {waterfalls} from './villages.js';
import {clamp, mix} from './land.js';

const tau=2*Math.PI;
const ease=(param,value,t,lag=.06)=>param.setTargetAtTime(value,t,lag);
const gain=(ctx,level=0)=>{
  const g=ctx.createGain();g.gain.value=level;return g;
};

// Position with respect to the listener, including free-look. Positive pan is right.
// Sources are spread over a finite area, so passing through a waterfall never
// produces a singular gain or a discontinuous jump between the ears.
function relative(f,yaw,x,y,z,radius){
  const dx=x-f.x,dz=z-f.z,dy=y-f.y;
  const distance=Math.hypot(dx,dy,dz);
  const scale=Math.hypot(distance,radius*.32);
  const approach=(dx*f.vx+dy*f.vy+dz*f.vz)/scale;
  return {
    pan:(dx*Math.cos(yaw)+dz*Math.sin(yaw))/scale,
    facing:(dx*Math.sin(yaw)-dz*Math.cos(yaw))/scale,
    level:1/(1+(distance/radius)**2),
    shift:clamp(1+approach/343,.71,1.33)
  };
}

export class Sound{
  constructor(){this.on=true}
  start(context,destination){
    if(!this.on)return;
    if(this.ctx){if(this.ctx.state==='suspended')this.ctx.resume();return}
    if(!context&&!window.AudioContext)return;
    const ctx=this.ctx=context||new AudioContext({latencyHint:'interactive'});
    const bus=this.bus=gain(ctx,1),out=this.out=gain(ctx);
    this.muted=true;
    const helmet=this.filter=ctx.createBiquadFilter();
    helmet.type='lowpass';helmet.frequency.value=17000;helmet.Q.value=-3;
    const limiter=ctx.createDynamicsCompressor();
    limiter.threshold.value=-10;limiter.knee.value=7;limiter.ratio.value=7;
    limiter.attack.value=.004;limiter.release.value=.19;
    bus.connect(helmet).connect(limiter).connect(out).connect(destination||ctx.destination);

    // Two short early reflections and a much softer return across the valley.
    // The delay paths feed only the listener, never back into the engine.
    const engine=this.engine=gain(ctx,1);
    engine.connect(bus);
    this.echo=gain(ctx);
    engine.connect(this.echo);
    for(const [time,side,volume] of [[.081,-.82,.37],[.119,.78,.31],[.352,-.47,.14],[.487,.57,.11]]){
      const delay=ctx.createDelay(.6),lp=ctx.createBiquadFilter(),pan=ctx.createStereoPanner();
      delay.delayTime.value=time;lp.frequency.value=time>.2?890:2060;lp.Q.value=-5;
      pan.pan.value=side;
      this.echo.connect(delay).connect(lp).connect(pan).connect(gain(ctx,volume)).connect(bus);
    }

    // Uncorrelated turbulence sources. Filters, rotor rates and channel
    // levels change continuously, including while the rider holds the throttle.
    const buffer=this.noise=ctx.createBuffer(1,Math.floor(ctx.sampleRate*7.1),ctx.sampleRate);
    const samples=buffer.getChannelData(0);
    for(let i=0;i<samples.length;i++)samples[i]=Math.random()*2-1;
    let instance=0;
    const layer=(dest,mode,q=1,frequency=240)=>{
      const amplitude=gain(ctx),pan=ctx.createStereoPanner();
      let source,filter;
      if(mode==='sine'){
        source=ctx.createOscillator();source.frequency.value=frequency;
        source.connect(amplitude);source.start();
      }else{
        source=ctx.createBufferSource();source.buffer=buffer;source.loop=true;
        filter=ctx.createBiquadFilter();filter.type=mode;filter.Q.value=q;filter.frequency.value=frequency;
        source.connect(filter).connect(amplitude);
        source.playbackRate.value=.877+.0151*instance;
        source.start(0,((instance++)*1.773)%buffer.duration);
      }
      amplitude.connect(pan).connect(dest);
      const pitch=filter?filter.frequency:source.frequency;
      return (t,hz,level,side=0,lag=.065)=>{
        ease(pitch,hz,t,lag);
        ease(amplitude.gain,level,t,lag);
        ease(pan.pan,clamp(side,-1,1),t,.049);
      };
    };
    this.core=layer(engine,'bandpass',.68,90);
    this.combustion=layer(engine,'bandpass',.72,450);
    this.jet=layer(engine,'bandpass',.56,1460);
    this.burn=layer(engine,'lowpass',-3,225);
    this.bleed=layer(engine,'bandpass',.95,2180);
    this.rotors=[82,172,490,1100].map(hz=>layer(engine,'sine',0,hz));
    this.sides=[-1,1].map(side=>({
      side,lift:layer(engine,'bandpass',.58),vent:layer(engine,'bandpass',.54),
      air:layer(bus,'lowpass',-2),buffet:layer(bus,'bandpass',.73),
      bed:layer(bus,'bandpass',.46),spray:layer(bus,'bandpass',.47)
    }));
    this.falls=waterfalls.map(([x,z,h,sign])=>({
      x:x+sign*39,z,h,roar:layer(bus,'bandpass',.66),foam:layer(bus,'bandpass',.52)
    }));
    this.n1=.12;this.n2=.23;this.last=ctx.currentTime;
    this.nextBird=ctx.currentTime+1.7;
  }
  mute(silent,t=this.ctx?.currentTime){
    if(!this.ctx||this.muted===silent)return;
    this.muted=silent;ease(this.out.gain,silent?0:.81,t,silent?.021:.066);
  }
  update(f,yaw=f.yaw,view=0,t=this.ctx?.currentTime){
    if(!this.ctx||!this.on)return;
    this.listenerYaw=yaw;this.mute(false,t);
    const dt=clamp(t-this.last,.001,.15);this.last=t;
    const helmet=view===1,speed=clamp(f.airspeed/114),power=f.power,boost=f.boost;
    const load=clamp(f.lift/3.9);
    const water=f.ground(f.x,f.z)<0;
    const proximity=Math.exp(-f.clearance/24);
    const wind=speed**1.6,look=Math.sin(yaw-f.yaw);
    const lean=clamp(f.slip*.047+f.bank*.28+f.bankRate*.08,-.47,.47);
    const mainPan=clamp(.62*look-lean*.3,-.72,.72);
    ease(this.filter.frequency,helmet?3150:16100,t,.11);
    ease(this.engine.gain,f.crash?0:helmet?.68:view===2?.76:1,t);
    ease(this.echo.gain,.068+.21*proximity+.045*load,t,.21);

    // A slow compressor spool and a faster turbine leave an audible tail
    // on throttle release. The broadband pressure tracks thrust more closely.
    const drive=clamp(.51*f.engine.rpm+.38*power+.11*load);
    this.n1=mix(drive,this.n1,Math.exp(-dt*(drive>this.n1?3.8:1.85)));
    this.n2=mix(.23+.77*drive,this.n2,Math.exp(-dt*6.3));
    const n1=this.n1,n2=this.n2;
    const flutter=1+.004*Math.sin(14.2*t)+.002*Math.sin(41*t)+.002*Math.sin(7*t);
    const growl=.94+.04*Math.sin(23*t)+.06*Math.sin(8.81*t+f.bank);
    this.core(t,61+88*n1,(.32+.76*power+.12*load)*growl,mainPan*.47);
    this.combustion(t,255+n1*316,.095+.275*power+.13*boost,mainPan-.06);
    this.jet(t,915+1340*n2,.023+.092*power+.061*boost,mainPan+.08);
    this.burn(t,231+181*boost,boost*(.75+.07*Math.cos(41.2*t)),mainPan);
    this.bleed(t,1670+2150*n1,.34*Math.max(0,n1-drive)+.115*f.braking,-mainPan);
    this.rotors[0](t,(37+96*n1)*flutter,.016+.028*n1,mainPan*.55);
    this.rotors[1](t,(76+194*n1)*flutter,.006+.01*drive,mainPan-.096);
    this.rotors[2](t,(178+605*n2)*flutter,.004+.009*drive,mainPan+.12);
    this.rotors[3](t,(493+1460*n2)*flutter,.002+.003*n2,mainPan-.14);

    for(const [i,part] of this.sides.entries()){
      const k=part.side;
      const thrust=clamp((f.jets[i*2].force.length()+f.jets[i*2+1].force.length())/6150);
      const pan=k*.61*Math.cos(yaw-f.yaw);
      const buffeting=1+.105*Math.sin(6.3*t+k*1.7)+.079*Math.sin(16*t+k);
      const flow=clamp(thrust*5);
      part.lift(t,134+42*flow+310*thrust,(.1*flow+.24*thrust)*buffeting,pan);
      part.vent(t,1050+1200*thrust,.018*flow+.052*thrust,pan*1.2);
      const rush=wind*buffeting*(1+k*lean);
      part.air(t,345+1040*speed,(helmet?.53:.38)*rush,k*.87);
      part.buffet(t,72+112*speed,rush*(.35+.14*f.braking+.14*load),k*.68);
      part.bed(t,570+152*Math.sin(.47*t+k),.039*(1-speed*.78)*buffeting,k*.94);
      part.spray(t,water?2270:784,proximity*buffeting*(water?.085+.186*speed:.145*speed),k*.77);
    }
    let nearest=0;
    for(const fall of this.falls){
      const source=relative(f,yaw,fall.x,clamp(f.y,7,fall.h),fall.z,138);
      nearest=Math.max(nearest,source.level);
      const level=f.land.custom?0:source.level*(.86+.14*source.facing);
      fall.roar(t,355*source.shift,.59*level,source.pan*.89);
      fall.foam(t,(1500+1300*level)*source.shift,.244*level,source.pan);
    }
    if(t>=this.nextBird){
      this.nextBird=t+3+Math.random()*5;
      if(f.clearance<185&&f.y<580&&speed<.42&&nearest<.53)this.song(t,1-speed*1.9);
    }
  }
  // Filtered one-shots through the same stereo bus, limiter and helmet filter.
  transient(pan,volume,duration,from,to,tone=false,delay=0){
    if(!this.ctx||!this.on||this.muted)return;
    const ctx=this.ctx,t=ctx.currentTime+delay;
    const source=tone?ctx.createOscillator():ctx.createBufferSource();
    let pitch=source.frequency;
    const amp=gain(ctx),spatial=ctx.createStereoPanner();
    if(tone)source.connect(amp);
    else{
      const lp=ctx.createBiquadFilter();
      source.buffer=this.noise;lp.type='lowpass';lp.Q.value=-1;
      source.connect(lp).connect(amp);pitch=lp.frequency;
    }
    pitch.setValueAtTime(from,t);
    pitch.exponentialRampToValueAtTime(to,t+duration*.54);
    amp.gain.setValueAtTime(0,t);
    amp.gain.linearRampToValueAtTime(volume,t+.009);
    amp.gain.exponentialRampToValueAtTime(.0001,t+duration);
    spatial.pan.value=pan;
    amp.connect(spatial).connect(this.bus);
    source.start(t,tone?0:Math.random()*2);
    source.stop(t+duration+.02);
    source.onended=()=>spatial.disconnect();
  }
  launch(side){
    this.transient(.66*side,.43,.71,4900,310);
    this.transient(.29*side,.081,.42,215,48,true);
    this.transient(-.35*side,.19,.91,1040,210,false,.091);
  }
  impact(f,p,water,crash,close){
    const dx=p.x-f.x,dz=p.z-f.z,d=p.distanceTo(f.body.position);
    const yaw=this.listenerYaw??f.yaw;
    const pan=close?0:.87*(dx*Math.cos(yaw)+dz*Math.sin(yaw))/Math.max(1,d);
    const vol=crash||close?1:.89/(1+d/1460),lag=close?0:Math.min(.3,d*.00025);
    this.transient(pan,vol*1.86,1.86,1110,63,false,lag);
    this.transient(pan,.34*vol,1.4,114,31,true,lag+.01);
    this.transient(pan,.64*vol,.57,6540,510,false,lag);
    for(const side of [-1,1]){
      this.transient(side*.75,vol*(water?.36:.93),water?2.7:2.1,
        water?5340:715,water?830:94,false,lag+(side<0?.123:.219));
      this.transient(side*.57,vol*.64,2.43,355,83,false,lag+(side<0?.64:.48));
    }
  }
  // Small phrases in the quieter parts of the valley, spaced between gusts.
  song(t,volume){
    const ctx=this.ctx,pan=ctx.createStereoPanner(),root=1730+930*Math.random();
    pan.pan.value=Math.random()*1.8-.9;pan.connect(this.bus);
    for(let i=0;i<3;i++){
      const tone=ctx.createOscillator(),amp=gain(ctx),start=t+i*.167;
      const hz=root*(1+.11*i);
      tone.frequency.setValueAtTime(hz,start);
      tone.frequency.exponentialRampToValueAtTime(hz*1.36,start+.044);
      tone.frequency.exponentialRampToValueAtTime(hz*.96,start+.111);
      amp.gain.setValueAtTime(0,start);
      amp.gain.linearRampToValueAtTime(volume*.013,start+.018);
      amp.gain.exponentialRampToValueAtTime(.00001,start+.123);
      tone.connect(amp).connect(pan);tone.start(start);tone.stop(start+.13);
      if(i===2)tone.onended=()=>pan.disconnect();
    }
  }
  bell(){
    if(!this.ctx||!this.on)return;
    for(const [k,hz] of [659,988,1318].entries()){
      const ctx=this.ctx,w=ctx.createOscillator(),g=gain(ctx),t=ctx.currentTime+k*.08;
      w.frequency.value=hz;w.connect(g).connect(this.bus);
      g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(.042,t+.009);
      g.gain.exponentialRampToValueAtTime(.0001,t+.83);
      w.start(t);w.stop(t+.85);
    }
  }
}
