import * as T from '../../lib/three.module.min.js';

// Ground relief already has baked occlusion. Add the silhouettes of buildings
// and foliage with an orthographic light camera, cached between nearby frames.
export const contactLight=`
  uniform mat4 lightMatrix;
  uniform sampler2D lightDepth;
  uniform float shadowStrength;
  float shade(vec3 p,float bias){
    if(shadowStrength<.01)return 0.;
    vec3 v=(lightMatrix*vec4(p,1.)).xyz*.5+.5;
    float e=max(abs(v.x-.5),abs(v.y-.5));
    if(e>.499)return 0.;
    float a=0.;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
      float d=texture2D(lightDepth,v.xy+vec2(float(i),float(j))*.000305).x;
      a+=step(d+bias,v.z);
    }
    return a*shadowStrength*(1.-smoothstep(.38,.495,e))/9.;
  }
`;
export function sunlight(renderer,scene,land){
  const side=2048;
  const target=new T.WebGLRenderTarget(side,side,{depthTexture:new T.DepthTexture(side,side)});
  const light=new T.OrthographicCamera(-620,620,620,-620,10,4000);
  light.layers.set(1);
  const center=new T.Vector3(0,-2000,0),axis=new T.Vector3(-.81,.96,.39).normalize();
  const {u}=land;let version=0;
  u.lightMatrix={value:new T.Matrix4()};u.lightDepth={value:null};u.shadowStrength={value:0};
  return (cam,enabled)=>{
    if(!enabled){u.shadowStrength.value=0;return}
    if(version!==land.version||center.distanceTo(cam.position)>125||!axis.equals(u.sunAxis.value)){
      axis.copy(u.sunAxis.value);
      version=land.version;
      center.copy(cam.position);
      light.position.copy(center).addScaledVector(axis,2100);
      light.lookAt(center);light.updateMatrixWorld();
      u.lightMatrix.value.multiplyMatrices(light.projectionMatrix,light.matrixWorldInverse);
      u.lightDepth.value=null;
      u.shadowStrength.value=0;
      renderer.setRenderTarget(target);renderer.render(scene,light);renderer.setRenderTarget(null);
      u.lightDepth.value=target.depthTexture;
    }
    u.shadowStrength.value=1-.76*(u.climate.value.z+u.climate.value.w);
  };
}
