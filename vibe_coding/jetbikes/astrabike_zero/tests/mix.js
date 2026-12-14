// Playwright evaluates this in the built game. Render the same node graph using
// the browser's sample clock, independently of speakers and graphics frame rate.
async () => {
  const {flight,land,sound}=window.astrabike;
  const sr=48000,ctx=new OfflineAudioContext(2,10*sr,sr);
  const f=new flight.constructor(land),mix=new sound.constructor();
  mix.start(ctx);
  mix.nextBird=99;
  for(let i=0;i<600;i++){
    let t=i/60;
    if(i===120){f.x=-208;f.y=48;f.z=208;f.clearance=48}
    if(i===360){f.reset(2);f.y=2.25;f.clearance=2.25}
    if(t>=6){
      f.airspeed=118;f.boost=1;f.power=1;f.lift=2.9;
      f.bank=Math.sin(4*t);f.slip=4*Math.cos(t*3);
    }
    if(t<9)mix.update(f,t>=4&&t<6?Math.PI:0,0,t);
    else if(i===540)mix.mute(true,t);
  }
  const output=await ctx.startRendering();
  const l=output.getChannelData(0),r=output.getChannelData(1);
  function measure(start,end){
    let left=0,right=0,cross=0,peak=0;
    for(let i=Math.round(start*sr);i<end*sr;i++){
      left+=l[i]*l[i];right+=r[i]*r[i];cross+=l[i]*r[i];peak=Math.max(peak,Math.abs(l[i]),Math.abs(r[i]));
    }
    const rms=x=>Math.sqrt(x/((end-start)*sr));
    return {left:rms(left),right:rms(right),peak,correlation:cross/Math.max(1e-20,Math.sqrt(left*right))};
  }
  return {idle:measure(.7,1.95),left:measure(2.5,3.95),right:measure(4.5,5.95),
          boost:measure(6.5,8.95),muted:measure(9.55,10),all:measure(0,10)};
}
