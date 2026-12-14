"""Bake the heightfield, sun occlusion, meadow colours and tree coordinates.
Run from astrabike_zero. Requires numpy and opencv-python. Metres, north is -z.
"""
import numpy as np, cv2, json
from pathlib import Path
out = Path('assets')
n = 2049
step = 3
half = (n-1)*step/2
rng = np.random.default_rng(421)
z,x = np.mgrid[-half:half+step:step,-half:half+step:step].astype('f')
def sat(v): return np.clip(v,0,1)
def smooth(a,b,v):
    u = sat((v-a)/(b-a))
    return u*u*(3-2*u)
def noise(size,stretch=1):
    g=rng.standard_normal((round(n*step/size),round(n*step/size*stretch)), dtype='f')
    return cv2.resize(g,(n,n),interpolation=cv2.INTER_CUBIC)
def hill(a,b,w,d):
    return np.exp(-((x-a)/w)**2-((z-b)/d)**2)
def mix(a,b,t): return a+(b-a)*t
def curve(v,points):
    a,b = zip(*points)
    return np.interp(v,a,b).astype('f')
def oval(a,b,w,d):
    return (np.sqrt(((x-a)/w)**2+((z-b)/d)**2)-1)*w
def softmin(a,b,k): return np.minimum(a,b)-np.maximum(k-abs(a-b),0)**2/(4*k)
def xy(a,b): return ((a+half)/step).round().astype(int), ((b+half)/step).round().astype(int)
large=noise(390)
mid=noise(135)
fine=noise(38)
grain=noise(10)
tiny=noise(4)
# Two glacial basins with coves and a meandering river between them
bend=52*np.sin(z*.015-5.6)+18*np.sin(.029*z+1.5)+100*np.sin(.0034*z-2.4)-16
river=np.abs(x-bend)-17-mid*3
basin=softmin(oval(-46,-565,423,965),oval(280,-940,265,460),125)
basin=softmin(basin,oval(-255,105,174,215),65)
basin=softmin(basin,oval(108,1710,304,470),100)
shore=softmin(river,basin,28)+fine*1.7+grain*.7+sat(-basin/180+1)*(mid*15+fine*5)
# Alpine side walls cut by multiple saddles, ridgelines and ravines
ax=abs(x+155*np.sin(z*.002+1.7)+27*mid)
v=1710-ax
edge=1-smooth(0,1070,v)
rim=smooth(1950,2950,abs(z))
ridge0=abs(noise(310)+.4*noise(127))
ridge1=abs(noise(82,1.4)+.35*noise(30))
relief=(680+129*large+34*mid-75*ridge0-33*ridge1+fine*6+grain*2.2+tiny*1.0)
peak=345*hill(1250,-1560,440,490)+275*hill(-1380,-825,450,350)+480*hill(-970,1550,340,450)+440*hill(745,1620,365,570)
heights=(edge*relief+peak+140*rim)*smooth(0,190,shore)
bumps=large*17+mid*9+fine*1.55+grain*.45+tiny*.14
base=np.maximum(3,14+bumps+sat(shore/580)*70)
h=sat(shore/115)*base+heights+smooth(2110,2610,abs(z))*(157+mid*12+large*21+fine*3)
h*=1-.59*smooth(800,2150,abs(z))*(1-smooth(760,1850,abs(x)))
# Talus collects in steep gullies and softens the high frequency peaks
smoothed=cv2.GaussianBlur(h,(0,0),3.8)
h=mix(h,smoothed,smooth(155,500,h)*.68)
h+=hill(-211,688,161,260)*78+hill(273,800,290,189)*57+hill(575,-232,247,405)*72
# Main waterfall. Recessed rock amphitheatre on the western shore
def bluff(x0,z0,dx,dz,height,side):
    global h
    a=side*(x-x0)
    b=z-z0
    rim=a-(b*b/dz**2)*dx+mid*10+fine*5+grain*1.7
    shelf=smooth(-5,33+smooth(30,180,abs(b))*76,rim)*height*(1+smooth(15,190,abs(b))*(.22*mid+.12*fine))
    h=mix(h,np.maximum(h,shelf*(1+mid*.05+fine*.032+grain*.019)+.15*a*smooth(0,55,rim)),smooth(-5,12,rim))
# Keep river at level through the valley. Rough strand, submerged shelf, deep jade water
waterdist=mix(shore, np.maximum(shore,(abs(z)-2160)*.53),smooth(2070,2220,abs(z)))
beach=np.maximum(waterdist*.22, -31)+grain*.23+tiny*.10
h=mix(beach,h+1,smooth(0,12+sat((h-8)/64)*65,waterdist))
h=np.maximum(h, -70)
bluff(-304,208,112,185,183,-1)
bluff(310,1660,90,183,133,1)
bluff(-469,-845,80,265,245,-1)
# Island
h=np.maximum(h,15-((x-154)/18)**2-((z+505)/27)**2 + 2*mid + 1.2*fine + .32*grain)
# The lakeside village, pasture lanes and rail viaduct
roads=[
[(90,1115),(102,978),(78,844),(94,770),(137,675),(158,601),(152,553),(120,463),(164,400),(230,368),(314,275),(380,170),(421,53),(441,-92),(487,-315),(523,-490),(625,-800),(645,-1000)],
[(94,770),(65,710),(71,614),(84,580),(78,525),(120,463),(176,464),(210,499),(213,559),(158,601),(84,580)],
[(78,525),(110,549),(152,553),(210,499),(269,475),(230,368)],
[(-158,951),(-192,821),(-145,748),(-174,677),(-137,603),(-166,537),(-230,526),(-277,416),(-335,384)],
[(-27,-1870),(68,-1632),(219,-1524),(331,-1450),(499,-1404),(580,-1248),(645,-1000)],
[(-212,1144),(-185,1240),(-228,1418),(-254,1560),(-227,1682),(-269,1875),(-194,1988)]]
track=np.zeros_like(h,dtype='uint8')
for path in roads:
    cv2.polylines(track,[np.int32((np.float32(path)+half)/step)],False,255,1)
rd=cv2.distanceTransform(255-track,cv2.DIST_L2,5)*step
villages=[(147,516,139,151,54),(342,271,79,110,18),(-183,605,101,95,12),(-257,1594,82,165,22),(380,-1491,179,82,30),(653,-1030,80,175,15),(-569,-558,70,160,11)]
plots=[]
def plot(a,b,r,style,angle):
    i,j = xy(np.float32(a),np.float32(b))
    y=h[j,i]
    if style==0 and (y<3 or y>128 or rd[j,i]<8 or rd[j,i]>53): return
    if any((a-u)**2+(b-v)**2 < (r+s+4)**2 for u,v,s,*_ in plots): return
    tile=np.s_[j-7:j+8,i-7:i+8]
    if np.ptp(h[tile]) > 21 and not style: return
    radius = np.hypot(x[tile]-a,z[tile]-b)
    h[tile]=mix(h[tile],y,smooth(r*1.95,r*.8,radius))
    plots.append((a,b,r,style,angle))
plot(121,512,12,1,-.25)
plot(380,-1493,12,1,-.15)
plot(155,-505,8,2,.56)
for u,w,rx,rz,count in villages:
    for _ in range(count*9):
        a=u+rng.uniform(-rx,rx)
        b=w+rng.uniform(-rz,rz)
        plot(round(a,1),round(b,1),rng.uniform(6.5,10),0,rng.uniform(-.4,.4)+rng.integers(2)*1.57)
(out/'village.json').write_text(json.dumps(dict(plots=plots,roads=roads),separators=(',',':')))
print(len(plots),'chalets',float(h.max()),'max height',flush=True)
h=np.clip(h,-40,2240)
((h+48)*24).round().astype('<u2').tofile(out/'relief.bin')
gz,gx=np.gradient(h,step)
slope=np.hypot(gx,gz)
sun=np.clip((.814*gx-.391*gz+.96)/np.sqrt(1+slope**2)/1.32,0,1)
# Cast a shadow by sweeping the western horizon towards the east
shadow=np.zeros_like(h)
for i in range(1,n):
    j=int(i*.48)-int((i-1)*.48)
    shadow[:,i]=np.maximum(h[:,i],np.roll(shadow[:,i-1],-j)-4.15)
light=smooth(0,18,shadow-h)
light=cv2.GaussianBlur(light,(0,0),1.2)
sun*=1-light*.84
ao=sat((cv2.GaussianBlur(h,(0,0),7)-h)*.07)
# Spruce stands and scattered broadleaves. Save footprints for soft contact shadows
forest=.62*noise(195)+.34*noise(77)+.29*fine+.13*grain+.12*tiny
chance=sat(.5+forest+.33*smooth(25,90,h)-.52*smooth(95,10,h))
chance*=smooth(0,7,h)*smooth(665,388,h+mid*33)*smooth(1.75,.5,slope)
chance=mix(chance,.042+chance*.36,smooth(200,50,rd))
chance[rd<5]=0
chance[(abs(x-155)<51)&(abs(z+505)<64)&(h>3)] = .79
chance[(abs(z-662)<7)&(abs(x+40)<149)]=0
chance[abs(z)>2475]=0
chance[abs(x)>1920]=0
for a,b,r,*_ in plots:
    i,j=xy(np.float32(a),np.float32(b))
    chance[j-4:j+5,i-4:i+5]=0
j,i=np.nonzero(chance*.154>rng.random(h.shape))
size=rng.uniform(11,28,len(i))*(1-.36*sat((h[j,i]-315)/212))
kind=np.where((rng.random(len(i))<.11+.16*(h[j,i]<76)),rng.integers(2,4,len(i)),rng.integers(2,size=len(i)))
size[kind>=2]*=.77
val=rng.uniform(.73,1.13,len(i))*(1-light[j,i]*.46)*(1-.13*ao[j,i])
trees=np.column_stack((x[j,i]+rng.uniform(-1.4,1.4,len(i)),z[j,i]+rng.uniform(-1.4,1.4,len(i)),size,kind,val))
trees.astype('<f4').tofile(out/'stands.bin')
print(len(trees),'trees',flush=True)
contacts=np.zeros(h.shape,'uint8')
for a,b,r,*_ in plots:
    u,v=xy(np.float32(a),np.float32(b))
    ext=int(r*.42)
    cv2.ellipse(contacts,(int(u+2),int(v-1)),(ext+1,ext),-18,0,360,210,-1)
for u,v,s in zip(i,j,size):
    cv2.line(contacts,(int(u),int(v)),(int(u+s*.305),int(v-s*.146)),220,max(1,int(s*.12)))
    cv2.circle(contacts,(int(u),int(v)),1,255,-1)
cover=cv2.GaussianBlur(contacts,(0,0),.52)/np.float32(255)
# Field boundaries, tree cover, blue ambient skylight, snow on the gentler faces
patch=(np.sin(np.floor((x+z*.3+mid*5)/115)*54+np.floor((z-x*.33+large*24)/86)*943))
meadow=curve(h,[(0,.7),(92,1),(395,.58),(660,.30)])+mid*.095+.06*fine+.032*grain+.085*patch
green=sat(meadow)*(.98-cover*.45)*(1-.46*chance)
rock=smooth(.64,1.31,slope+grain*.11+tiny*.065+fine*.05)+smooth(480,840,h+mid*35)
rock=sat(rock)
snow=smooth(592,833,h+mid*55+fine*33+grain*14+tiny*13-slope*48)
gravel=smooth(2.3,.3,h+grain*.55)
trail=smooth(4,-1.3,rd)*(h>2)
channels=[]
for k,(g1,g2,stone,ice,sand,path) in enumerate(zip((37,74,38),(145,179,68),(157,151,140),(265,278,290),(214,203,167),(202,178,138))):
    c=mix(g1,g2,green)
    c=mix(c,sand,gravel)
    c=mix(c,stone+10*mid+11*grain+10*fine+7*tiny,rock)
    c=mix(c,ice,snow)
    c=mix(c,path,trail*.85)
    c=c*(1+.036*tiny+.023*fine+.032*grain)
    illum=(.389+.726*sun)*(1-.28*ao)*(1-.57*cover)
    c=c*illum+np.array([9,20,38])[k]*(1-sun)*(1-.36*cover)
    c=mix(c,[85,154,171][k],smooth(-.2,-5,h))
    channels.append(np.uint8(np.clip(c,0,255)))
rgb=np.dstack(channels)
cv2.imwrite(str(out/'summer.jpg'),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])
# R and G are packed terrain depths and roughness for the water/ground shaders
mask=np.uint8(np.clip(np.dstack(((h+32)*4,rock*255,trail*255)),0,255))
cv2.imwrite(str(out/'surface.png'),mask[:,:,::-1])
# Contour chart
chart=mix(np.float32([47,85,74]),np.float32([152,161,116]),sat(h/660)[:,:,None])
chart=chart*(.7+.46*sun[:,:,None])
chart[h%35<3.3]*=1.35
chart[rd<1.6]=[177,178,144]
chart[h<=0]=[35,136,177]
chart[abs(h)<.45]=[131,215,217]
cv2.imwrite(str(out/'chart.png'),np.uint8(cv2.resize(chart,(1024,1024),interpolation=cv2.INTER_AREA)//5*5)[:,:,::-1])
