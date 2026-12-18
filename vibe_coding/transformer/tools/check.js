// Run with node tools/check.js from transformer/. No external dependencies.
const assert=require('node:assert/strict');
const M=require('../math.js');
const near=(a,b,e=1e-9)=>assert(Math.abs(a-b)<e,a+' != '+b);
const vector=(a,b)=>a.forEach((v,i)=>near(v,b[i]));
for(const s of [0,1]){
  const x=M.input(s),w=M.weights(),o=M.outputWeights();
  const baseline=M.multi(x,w,o,{});
  const muted=M.multi(x,w,o,{},[false,true,false]);
  assert.equal(baseline.y.length,5);
  for(let i=0;i<5;i++){
    const [u,v]=baseline.heads[1].Z[i];
    vector(muted.concat[i],[0,0,u,v,0,0]);
    near(M.sum(baseline.normalized[i]),0);
  }
  for (const mask of [true,false])for(const t of [.2,1,3])for(const scaled of [true,false]){
    const {heads}=M.multi(x,w,o,{temperature:t,causal:mask,scaled});
    for(const {A,V,Z,Q,K,D} of heads){
      A.forEach((row,i)=>{
        near(M.sum(row),1);
        row.forEach((a,j)=>{
          near(D[i][j],M.dot(Q[i],K[j]));
          assert(a>=0&&a<=1);
          if(mask&&j>i)near(a,0);
        });
        Z[i].forEach((z,d)=>near(z,M.sum(row.map((a,j)=>a*V[j][d]))));
      });
    }
  }
  const w2=M.weights()[0];w2.V[4][0]*=-1;
  const edited=M.attention(x,w2);
  assert.deepEqual(edited.A,baseline.heads[0].A);
  assert.notDeepEqual(edited.Z,baseline.heads[0].Z);
}
const m0=M.attention(M.input(0),M.weights()[0]),m1=M.attention(M.input(1),M.weights()[0]);
near(m0.A[3][4],.8476598544789063);
assert.deepEqual(m0.A[3],m1.A[3]);
assert.notDeepEqual(m0.A[1],m1.A[1]);
assert.deepEqual(m0.K,m1.K);
assert.deepEqual(m0.Q[3],m1.Q[3]);
// The first value component includes a fixed verb contribution of 0.25.
near(m0.Z[3][0],.25*m0.A[3][1]+.6*m0.A[3][1]+m0.A[3][4]);
near(m1.Z[3][0],.25*m0.A[3][1]-.6*m0.A[3][1]-m0.A[3][4]);
near(m0.Z[3][1],m1.Z[3][1]);
near(M.cosine([2,1,1,1],[1,0,0,1]),M.cosine([4,2,2,2],[1,0,0,1]));
vector(M.softmax([1e4,-Infinity,1e4]),[.5,0,.5]);
for(let i=0;i<15;i++)near(M.norm(M.pe(i))**2,3);
let q=-.6;
for(let i=0;i<50;i++){
  const {gradient,loss}=M.learning(q),e=1e-5;
  near(gradient,(M.learning(q+e).loss-M.learning(q-e).loss)/(2*e),1e-7);
  q-=.2*gradient;
  assert(M.learning(q).loss<loss);
}
global.window={};
require('../assets/vectors.js');
const data=window.glove;
assert.equal(data.words.length,93);
assert.equal(new Set(data.words.map(w=>w.en)).size,93);
for(const w of data.words){
  assert.equal(w.v.length,100);
  assert.equal(w.p.length,3);
  assert(w.p.concat(w.v).every(Number.isFinite));
}
assert.equal(Math.round(100*M.sum(data.variance)),30);
console.log('Passed: 3 heads, 2 contexts, masking, temperature, scaling, weighted values, concatenation, residuals, geometry, training gradient and GloVe data.');
