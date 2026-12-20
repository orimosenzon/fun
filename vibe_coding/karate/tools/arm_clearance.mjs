// Independent of the contact solver. Test the solid core of each arm
// against the actual shapes and frames in rig.js. Loose cloth may compress.
import { add, sub, mul, mv, distToSeg } from '../js/body.js';

function local(M,p,centre) {
  const [x,y,z]=sub(p,centre);
  return [0,1,2].map(i=>M[0][i]*x+M[1][i]*y+M[2][i]*z);
}
function inside([x,y,z],a,b,c) {
  return (x/a)**2+(y/b)**2+(z/c)**2<1;
}
function penetration(p,r,j) {
  const [x,y,z]=local(j.C,p,j.chest);
  if (inside([x,y+.13,z],.146+r,.20+r,.226+r) ||
      inside([x+.005,y+.045,z],.132+r,.105+r,.245+r)) return 'ribs';
  const [u,h,v]=local(j.B,p,j.pel);
  const size=1+.10*(h-.11)/.26;
  if (h>.11 && h<.37 && inside([u,0,v],.138*size+r,1,.19*size+r)) return 'waist';
  const [a,b,c]=local(j.P,p,j.pel);
  const hem=1+.13*(.13-b)/.25;
  if (b>-.12 && b<.13 && inside([a,0,c],.152*hem+r,1,.215*hem+r)) return 'hip';
  if (inside(local(j.H,p,j.head),.104+r,.119+r,.094+r)) return 'head';
  if (distToSeg(p,j.hipL,j.knL)<.092+r || distToSeg(p,j.hipR,j.knR)<.092+r) return 'thigh';
}

// gap is the distance between the two local origins. Opponents face
// opposite directions, so both x and z reverse when switching frames.
export function armContact(j,body=j,gap=0) {
  for (const s of ['L','R']) {
    const el=j['el'+s], wr=j['wr'+s], arm=sub(wr,el);
    const hand=(x,y,z)=>add(wr,mv(j['G'+s],[x,y,z]));
    const probes=[
      ['upper',add(el,mul(sub(j['sh'+s],el),.30)),.031],
      ['elbow',el,.038],
      ...[.22,.44,.67,.84,1].map(t=>['forearm',add(el,mul(arm,t)),t>.7?.026:.034]),
      ['palm',hand(.055,0,0),.023],
      ['knuckle',hand(.088,0,0),.018]
    ];
    if (j['open'+s]>.8) probes.push(['finger',hand(.17,-.01,0),.009]);
    for (const [name,p,r] of probes) {
      const q=j===body ? p : [gap-p[0],p[1],-p[2]];
      const hit=penetration(q,r,body);
      if (hit) return name+s+' / '+hit;
    }
  }
}
