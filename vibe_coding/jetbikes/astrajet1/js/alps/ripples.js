import * as T from '../../lib/three.module.min.js';

// Periodic, narrow-band random seas. RG and BA hold the cosine and sine
// components of the surface gradient, so a travelling packet only needs one
// filtered lookup per scale. Integer wave vectors keep both seams continuous.
export function slopeTexture(random){
  const n=256,modes=72,values=new Float32Array(n*n*4);
  const cos=new Float32Array(n),sin=new Float32Array(n);
  for(let i=0;i<n;i++){
    cos[i]=Math.cos(i*2*Math.PI/n);sin[i]=Math.sin(i*2*Math.PI/n);
  }
  for(let i=0;i<modes;i++){
    const angle=-.914+(random()+random()-1)*1.42;
    const k=7+random()*10;
    const x=Math.round(k*Math.cos(angle)),z=Math.round(k*Math.sin(angle));
    const phase=Math.floor(random()*n),len=Math.hypot(x,z);
    const dx=x/len,dz=z/len;
    for(let v=0,index=0;v<n;v++){
      let j=phase+z*v;
      for(let u=0;u<n;u++,j+=x){
        const c=cos[j&(n-1)],s=sin[j&(n-1)];
        values[index++]+=dx*c;values[index++]+=dz*c;
        values[index++]+=dx*s;values[index++]+=dz*s;
      }
    }
  }
  const pixels=new Uint8ClampedArray(values.length);
  const scale=255/6*Math.sqrt(2/modes);
  for(let i=0;i<values.length;i++)pixels[i]=127.5+scale*values[i];
  const tex=new T.DataTexture(new Uint8Array(pixels.buffer),n,n);
  tex.wrapS=tex.wrapT=T.RepeatWrapping;
  tex.minFilter=T.LinearMipmapLinearFilter;tex.magFilter=T.LinearFilter;
  tex.generateMipmaps=true;tex.anisotropy=4;tex.needsUpdate=true;
  return tex;
}

// The same phase drives displacement and normals. Fade individual trains
// as they become smaller than the pixel footprint along their direction.
// Both regions use the same band-limited wave spectrum and wind response.
export const displacement=`
  vec3 wave(vec2 p,vec2 k,float height,float phase,vec2 dx,vec2 dy){
    float a=dot(k,p)-time*sqrt(9.81*length(k))+phase;
    float freq=max(abs(dot(dx,k)),abs(dot(dy,k)));
    return height*(1.-smoothstep(.85,2.95,freq))*vec3(k*cos(a),sin(a));
  }
  vec3 swell(vec2 p,float depth,vec2 dx,vec2 dy){
    vec3 w=wave(p,vec2(.26,-.38),.048,1.8,dx,dy)
          +wave(p,vec2(.61,-.24),.036,2.3,dx,dy)
          +wave(p,vec2(-.18,-.89),.024,.6,dx,dy)
          +wave(p,vec2(.68,-.83),.021,3.5,dx,dy)
          +wave(p,vec2(1.48,-.23),.012,1.,dx,dy);
    return w*(.12+.88*sqrt(windScale))*smoothstep(-.12,2.6,depth);
  }
`;
export const lakeWaves=displacement+`
  uniform sampler2D slopes;
  // Deep water gravity-capillary dispersion. Translate the envelope at
  // group velocity, then advance the carrier by the remaining phase.
  vec2 packet(vec2 p,float tile,vec2 offset){
    float k=75.398224/tile;
    float tension=.000073*k*k;
    float omega=sqrt(k*(9.81+tension));
    float group=(9.81+3.*tension)/(2.*omega);
    float phase=(omega-k*group)*time;
    vec2 uv=(p-vec2(.611,-.792)*group*time)/tile+offset;
    vec4 s=(texture2D(slopes,uv)-.5)*6.;
    return s.xy*cos(phase)+s.zw*sin(phase);
  }

  vec2 waterSlope(vec2 p,vec3 sw,float depth,out vec2 smallWaves,out float grain,
                  out vec2 broad,out vec2 mid,out vec2 chop,out vec2 fine,out vec2 capillary){
    float t=time;
    // Longer gusts roughen short waves in patches. Ripples are damped
    // over the shallows, and the larger waves carry the finest detail.
    broad=packet(p,249.,vec2(.33,.12));
    mid=packet(p,53.,vec2(.24,.88));
    chop=packet(p,15.3,vec2(.73,.51));
    vec2 ripple=packet(p+sw.xy*.68,4.35,vec2(.49,.17));
    fine=packet(p+sw.xy*.42,1.19,vec2(.13,.81));
    capillary=packet(p+sw.xy*.24,.47,vec2(.57,.29));
    float gust=.95+.22*sin(p.x*.061+p.y*.037-t*.35)+.15*sin(p.y*.104-p.x*.021+t*.49);
    float wind=(.065+.935*sqrt(windScale))*gust*(.42+.58*smoothstep(0.,3.,depth));
    smallWaves=chop*.043+ripple*.054+fine*.043+capillary*.024;
    vec2 slope=sw.xy+wind*(broad*.011+mid*.022+smallWaves);
    grain=dot(chop,vec2(.27,-.38))+.48*ripple.x+.39*fine.y;
    return slope;
  }`;

export const swell=`
  uniform float windScale;
  uniform sampler2D wakeMap;
  uniform vec3 wakeRect;
  vec4 jetWaves(vec2 p){
    vec2 q=(p-wakeRect.xy)*wakeRect.z;
    vec4 waveData=texture2D(wakeMap,q+.5)-vec4(128.,128.,0.,128.)/255.;
    return waveData*step(.0001,wakeRect.z)*(1.-smoothstep(.41,.48,max(abs(q.x),abs(q.y))));
  }
`;

export const lakeFragment=swell+lakeWaves+`
  uniform sampler2D surface,waterMirror,cover,elevation;
  uniform float customMode;
  uniform mat4 transform;
  uniform vec4 rings[5],flash;

  void main(){
    vec3 eye=cameraPosition-wp;
    float d=length(eye);eye/=d;
    vec2 p=wp.xz,uv=p/6147.+.5;
    float depth=texture2D(cover,uv).r>0.?-texture2D(elevation,uv).r:32.-texture2D(surface,uv).r*63.75;
    vec3 sw=swell(p,depth,dFdx(p),dFdy(p));
    float t=time;
    vec2 smallWaves,broad,mid,chop,fine,capillary;float grain;
    vec2 slope=waterSlope(p,sw,depth,smallWaves,grain,broad,mid,chop,fine,capillary);
    float edge=depth-sw.z-.19*grain-.09*sin(depth*5.-t*2.);
    float foam=(1.-smoothstep(-.05,.48,edge))*(.46+.28*grain);

    // Follow the valley river's bends. No baked-in rapids on custom islands.
    float bend=52.*sin(p.y*.015-5.6)+18.*sin(.029*p.y+1.5)+100.*sin(.0034*p.y-2.4)-16.;
    float current=(1.-customMode)*smoothstep(360.,550.,p.y)*(1.-smoothstep(1150.,1390.,p.y))
                  *(1.-smoothstep(20.,36.,abs(p.x-bend)));
    vec2 stream=packet(vec2(p.x-bend,p.y+2.8*t)*vec2(1.,.62),17.,vec2(.32,.06));
    slope+=current*(.14*stream+smallWaves);
    foam+=current*.72*smoothstep(.48,1.74,stream.x-stream.y+.43*grain);

    // Turbulent plunge pools with displaced, breaking wave fronts.
    vec2 pool=p-vec2(-276.,208.);
    if(p.y>1000.)pool=p-vec2(285.,1660.);
    if(p.y< -400.)pool=p-vec2(-440.,-845.);
    float radius=length(pool);
    float churn=(1.-customMode)*(1.-smoothstep(6.,48.,radius+mid.x*3.+chop.y));
    float crest=cos(radius*1.17-t*3.39+mid.y*1.5+chop.x);
    slope+=churn*(smallWaves*2.2+.11*pool/max(radius,.2)*crest);
    foam+=churn*(.64+.21*crest+.52*grain);

    // Local pressure and foam have a history independent of the bike.
    vec4 wake=jetWaves(p);
    float froth=wake.b;
    slope+=wake.rg+froth*(smallWaves*2.9+.074*mid);
    foam+=sqrt(froth)*smoothstep(-.54,1.35,grain+.58*fine.y+.34*capillary.x+.38);

    for(int i=0;i<5;i++){
      vec4 hit=rings[i];
      if(hit.w<=0.)continue;
      vec2 dv=p-hit.xy;
      float dist=length(dv);
      float front=dist-hit.z*(12.+8.*hit.w)+mid.x*.72+chop.y*.28;
      float amp=(1.-smoothstep(1.,5.,hit.z))*(1.-smoothstep(0.,5.+4.*hit.z,abs(front)));
      float rippleFront=cos(front*1.26+.006*front*front);
      slope+=dv/max(.1,dist)*amp*rippleFront*.44;
      foam+=amp*(.36+.56*rippleFront+.35*grain);
    }

    // Reproject the change in the reflected ray into the mirror camera.
    // Screen-space offsets would make the waves rotate with the rider.
    vec3 n=normalize(vec3(-slope.x,1.,-slope.y));
    vec3 ray=reflect(-eye,n);
    vec3 delta=ray-reflect(-eye,vec3(0,1,0));
    vec4 proj=transform*vec4(vec3(p.x,0.,p.y)+delta*min(.23*d,74.),1.);
    vec3 reflection=texture2D(waterMirror,clamp(proj.xy/proj.w*.5+.5,.002,.998)).rgb;
    float fres=.064+.84*pow(1.-clamp(dot(eye,n),0.,1.),3.35);
    float path=max(depth,0.)/max(.22,eye.y);
    vec3 hue=mix(vec3(.016,.378,.49),vec3(.19,.71,.65),exp(-path*.089));
    hue+=vec3(.04,.14,.15)*(.31*sw.z+.075*broad.y+.042*mid.x);
    vec3 col=mix(hue,reflection*vec3(.86,1.,1.025),fres);
    vec3 sun=sunAxis;
    float spec=clamp(dot(ray,sun),0.,1.);
    col+=mix(vec3(1.,.95,.83),vec3(1.,.56,.19),climate.x)*(1.-climate.z-climate.w)*(pow(spec,1100.)*1.85+pow(spec,145.)*.31+pow(spec,18.)*.17);
    col+=vec3(.38,.76,.84)*dot(n.xz,sun.xz)*.49;
    col=mix(col,vec3(.88,.98,1.),clamp(foam*(.83+.19*fine.x),0.,.94));
    col+=vec3(1.,.57,.12)*flash.w*exp(-length(wp-flash.xyz)*.046);
    gl_FragColor=vec4(air(col*(1.-.34*shade(wp,.00014))),1.);
  }`;
