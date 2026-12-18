/* Pure math shared by the explainer and the test suite. Token vectors are rows. */
const LabMath = (() => {
  'use strict';
  const sum = a => a.reduce((s,v)=>s+v,0);
  const dot = (a,b) => sum(a.map((v,i)=>v*b[i]));
  const norm = a => Math.sqrt(dot(a,a));
  const cosine = (a,b) => norm(a)*norm(b) ? Math.max(-1,Math.min(1,dot(a,b)/(norm(a)*norm(b)))) : null;
  const transpose = m => m[0].map((_,j)=>m.map(row=>row[j]));
  function mul(a,b) {
    const columns=transpose(b);
    return a.map(row=>columns.map(column=>dot(row,column)));
  }
  function softmax(a) {
    const m=Math.max(...a);
    const exp=a.map(v=>Math.exp(v-m)), total=sum(exp);
    return exp.map(v=>v/total);
  }
  function pe(pos,d=6) {
    return Array.from({length:d},(_,i)=>{
      const phase=pos / 10000**(2*Math.floor(i/2)/d);
      return i%2 ? Math.cos(phase) : Math.sin(phase);
    });
  }
  const sentences = [
    ['נועה','חיברה','את','העכבר','למחשב'],
    ['נועה','האכילה','את','העכבר','בגבינה']
  ];
  // Deliberately interpretable features and weights, not an extracted checkpoint.
  function input(sentence) {
    const polarity=sentence===0 ? 1 : -1;
    return [[1,0,0,0,0,-1],[0,1,0,0,polarity*.6,-.5],[0,0,0,0,0,0],
            [0,0,1,0,0,.5],[0,0,0,1,polarity,1]];
  }
  function weights() {
    return [
      { Q:[[.6,.4],[1,.5],[2.4,.4],[.6,.2],[.8,.1],[0,.2]],
        K:[[0,.1],[.65,0],[.1,0],[2,.3],[0,0],[0,.1]],
        V:[[0,.1],[.25,.2],[0,0],[0,.8],[1,0],[0,.1]] },
      { Q:[[1,.3],[.2,.2],[2.2,-.5],[.6,.2],[.3,.2],[0,.2]],
        K:[[.35,.1],[2,.2],[.1,0],[0,0],[0,0],[0,.6]],
        V:[[0,.2],[0,1],[0,-.3],[0,0],[1,0],[.2,.3]] },
      { Q:[[.3,0],[1.5,-.4],[2,-.5],[.5,0],[0,0],[.2,-.3]],
        K:[[2,0],[.1,-.4],[.2,0],[0,.6],[0,0],[0,1]],
        V:[[1,0],[0,.2],[0,.2],[0,.4],[0,0],[0,1]] }
    ];
  }
  function outputWeights() {
    return [[.3,0,.2,.2,1,.1],[.1,.5,.2,.5,0,.1],
            [0,.2,.5,.1,.7,.4],[.2,1,.3,.1,.1,.2],
            [1,.4,.1,.1,0,.2],[0,0,.4,.3,0,.8]];
  }
  function attention(x,w,{temperature=1,causal=false,scaled=true}={}) {
    const Q=mul(x,w.Q),K=mul(x,w.K),V=mul(x,w.V);
    const D=mul(Q,transpose(K)), scale=scaled ? Math.sqrt(K[0].length) : 1;
    const logits=D.map((row,i)=>row.map((v,j)=>causal && j>i ? -Infinity : v/scale/temperature));
    const A=logits.map(softmax);
    return {Q,K,V,D,scale,logits,A,Z:mul(A,V)};
  }
  function multi(x,w,wo,options,enabled=[true,true,true]) {
    const heads=w.map(t=>attention(x,t,options));
    const concat=x.map((_,i)=>heads.flatMap((head,h)=>head.Z[i].map(z=>enabled[h]?z:0)));
    const y=mul(concat,wo);
    const residual=x.map((row,i)=>row.map((v,j)=>v+y[i][j]));
    const normalized=residual.map(row=>{
      const mu=sum(row)/row.length, dev=Math.sqrt(sum(row.map(z=>(z-mu)**2))/row.length+1e-5);
      return row.map(z=>(z-mu)/dev);
    });
    return {heads,concat,y,residual,normalized};
  }
  // A tiny supervised problem: one parameter in a query, two keys and binary values.
  // The target is the correct class, not an attention pattern.
  function learning(q) {
    const a=softmax([q,-q]);
    const z=a[0]-a[1], p=1/(1+Math.exp(-3*z));
    return {a,z,p,loss:-Math.log(p),gradient:3*(p-1)*4*a[0]*a[1]};
  }
  return {sum,dot,norm,cosine,mul,transpose,softmax,pe,input,sentences,weights,outputWeights,attention,multi,learning};
})();
if (typeof module!=='undefined') module.exports=LabMath;
