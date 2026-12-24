"""בונה את מפת העולם המצוירת: גבהים אמיתיים, צבע קרקע, מים, הרים, צללים ויערות, במבט אלכסוני.
פלט: img/world_{0..3}.webp ו-js/geo.js. דורש art/fetch.sh ו-art/bake_sprites.py לפני כן."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc, distance_transform_edt as edt
import numba as nb
H0 = Path(__file__).resolve().parent; C = H0 / 'cache'; ROOT = H0.parent
W = 8192; LON0, LON1, LAT1, LAT0 = -135, 180, 77, -56; FS = .66; TOP = 90
Image.MAX_IMAGE_PIXELS = None
mil = lambda la: 1.25 * np.arcsinh(np.tan(.8 * np.radians(la))); PX = W / np.radians(LON1 - LON0)
MH = int((mil(LAT1) - mil(LAT0)) * PX)        # שורות במפה השטוחה
OH = int(MH * FS) + TOP                        # שורות בציור
yy = mil(LAT1) - (np.arange(MH) + .5) / PX; lat = np.degrees(np.arctan(np.sinh(yy / 1.25)) / .8); lon = LON0 + (np.arange(W) + .5) * (LON1 - LON0) / W
print('map', W, MH, 'out', OH)
# גבהים
mos = np.zeros((19 * 256, 28 * 256), np.float32)
for x in range(4, 32):
    for y in range(3, 22):
        a = np.asarray(Image.open(C / f'elev/{x}_{y}.png').convert('RGB')).astype(np.float32); mos[(y-3)*256:(y-2)*256, (x-4)*256:(x-3)*256] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
n = 32 * 256; lat = lat.astype(np.float32); lon = lon.astype(np.float32); tx = (lon + 180) / 360 * n - 4 * 256; ty = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n - 3 * 256
yy2, xx2 = np.meshgrid(np.clip(ty, 0, mos.shape[0]-1), np.clip(tx, 0, mos.shape[1]-1), indexing='ij')
E = np.concatenate([mc(mos, [yy2[i:i+512], xx2[i:i+512]], order=1, output=np.float32) for i in range(0, MH, 512)]); del mos, yy2, xx2
# מסכת יבשה: גבולות, כדי שהולנד לא תוצף ושהים הכספי יישאר מים
topo = json.loads((C / 'countries.json').read_text()); sc, tr = topo['transform']['scale'], topo['transform']['translate']; arcs = []
for a in topo['arcs']:
    q = np.cumsum(np.array(a), 0).astype(float); arcs.append(q * sc + tr)
def ring(r):
    pts = []
    for i in r: p = arcs[i] if i >= 0 else arcs[~i][::-1]; pts.extend((p if not pts else p[1:]).tolist())
    return pts
polys = {}
for g in topo['objects']['countries']['geometries']:
    ps = g['arcs'] if g['type'] == 'MultiPolygon' else [g['arcs']]; polys.setdefault(g.get('id', g['properties']['name']), []).extend([ring(p[0]) for p in ps])
land = (E > 1.5) & (gf((E > 0).astype(np.float32), 1.2) > .45)
# הולנד ודלתות: יבשה לפי הגבולות כשהגובה סביב אפס
rast = Image.new('L', (W // 2, MH // 2)); d = ImageDraw.Draw(rast)
def xy(p): p = np.array(p); return list(zip((p[:, 0] - LON0) * W / (LON1 - LON0) / 2, (mil(LAT1) - mil(np.clip(p[:, 1], -85, 85))) * PX / 2))
for ps in polys.values():
    for r in ps: d.polygon(xy(r), fill=255)
inside = np.asarray(rast.resize((W, MH), Image.BILINEAR)) > 200
land |= inside & (E > -12)
casp = (lon[None, :] > 46) & (lon[None, :] < 55) & (lat[:, None] > 36) & (lat[:, None] < 47.5); land &= ~(casp & (E < -26))
rng = np.random.default_rng(3); noise = lambda s: (lambda z: z / z.std())(gf(rng.standard_normal((MH, W), dtype=np.float32), s))
n1, n2 = noise(2), noise(9)
h = np.where(land, np.maximum(E, 0), 0); h = np.minimum(h, 6500)
hp = 4 + 60 * (h / 5500) ** .8 * land + np.where(land, np.clip(h / 2500, 0, 1) * n1 * .5, 0); hp *= land; hp = np.maximum(gf(hp.astype(np.float32), 1.7), 0)
# תאורה: שמש משמאל-למעלה-מלפנים, כמו בציורי המבנים
sm = gf(hp, 1.3) * .8; gy, gx = np.gradient(sm); L = (gx * .62 + gy * .32 + .72) / np.sqrt(gx**2 + gy**2 + 1); L = np.where(land, L / .72, 1).astype(np.float32); del gx, gy, sm
@nb.njit(parallel=True)
def shadow(hp, sx, sy, sl):
    H, W = hp.shape; o = np.zeros((H, W), np.float32)
    for y in nb.prange(H):
        for x in range(W):
            m = 0.
            for i in range(1, 44):
                yy = int(y + sy * i); xx = int(x + sx * i)
                if yy < 0 or yy >= H or xx < 0 or xx >= W: break
                q = hp[yy, xx] - hp[y, x] - i * sl
                if q > m: m = q
            o[y, x] = min(1., m / 2.5)
    return o
S = gf(shadow(hp, -.9, .3, .55), .8); ao = np.clip((gf(hp, 7) - hp) / 16, 0, .5).astype(np.float32)
dist = edt(~land).astype(np.float32); ind = edt(land).astype(np.float32); n5 = noise(5)
drop = gf((np.roll(np.roll(land, 5, 1), -2, 0) & ~land).astype(np.float32), 2)
bm = np.asarray(Image.open(C / 'bluemarble.jpg').convert('RGB')).astype(np.float32) / 255; bm = np.stack([gf(bm[..., k], .7) for k in range(3)], -1)
def ramp(t, cs): t = np.clip(t, 0, 1) * (len(cs) - 1); i = np.minimum(t.astype(np.int32), len(cs) - 2); f = (t - i)[..., None].astype(np.float32); cs = np.array(cs, np.float32) / 255; return cs[i] * (1 - f) + cs[i + 1] * f
V = lambda *a: np.array(a, np.float32)
def paint(a, b):
    la, ld, hh, N1, N2, D = lat[a:b, None], land[a:b], h[a:b], n1[a:b], n2[a:b], dist[a:b]
    by, bx = np.meshgrid((90 - lat[a:b]) / 180 * 2048 - .5, (lon + 180) / 360 * 4096 - .5, indexing='ij'); B = np.stack([mc(bm[..., k], [by, bx], order=1, mode='nearest', output=np.float32) for k in range(3)], -1)
    bright = B.mean(-1); green = B[..., 1] - B[..., 0]; ar = np.clip((bright - .16) / .42 + N2 * .035 - green * 1.5, 0, 1)
    col = ramp(ar, [(74, 118, 58), (112, 150, 72), (158, 172, 94), (206, 186, 118), (228, 202, 142), (236, 216, 168)]); col = col * .72 + np.clip(B * 1.75, 0, 1) * .28
    rock = np.clip((hh - 1700) / 2600 + N1 * .06, 0, 1)[..., None]; col = col * (1 - rock * .6) + V(.56, .5, .43) * rock * .6
    sl = 5200 - np.clip(np.abs(la) - 22, 0, 60) * 88; sn = np.clip((hh - sl) / 500 + N1 * .25, 0, 1); sn = np.maximum(sn, np.clip((bright - .62) * 5, 0, 1) * (np.abs(la) > 58)); sn = np.maximum(sn, np.clip((la - 69 + N2 * 1.3) / 5, 0, 1) * .85)
    col = col * (1 - sn[..., None]) + V(.95, .965, .98) * sn[..., None] + (N1 * .012 + N2 * .012)[..., None]
    cst = np.exp(-ind[a:b] / 2.2)[..., None]; col = col * (1 - cst * .5) + V(.93, .87, .68) * cst * .5
    lit = np.clip(L[a:b], .5, 1.45) * (1 - .34 * S[a:b]) * (1 - ao[a:b] * .7); col *= np.stack([lit ** .94, lit, lit ** 1.1], -1)
    sea = ramp(np.clip(-E[a:b] / 4200, 0, 1) ** .5, [(126, 200, 196), (88, 172, 188), (52, 134, 168), (36, 104, 146), (29, 86, 128)]); sh = np.exp(-D / 7)[..., None]; sea = sea * (1 - sh * .55) + V(.62, .87, .83) * sh * .55
    foam = np.clip(1 - np.abs(D - 2.2 - N1 * .5) / 1.1, 0, 1) * .5 + np.clip(1 - np.abs(D - 7 - N1 * 1.2) / .8, 0, 1) * .2; wav = np.sin(np.arange(a, b)[:, None] * .55 + N2 * 2.4 + n5[a:b] * 1.2)
    sea += (np.clip(wav - .75, 0, 1) * .1 + N2 * .008)[..., None]; sea = sea * (1 - foam[..., None]) + foam[..., None]; ice = np.clip((la - 74 + N2) / 3, 0, 1)[..., None] * .6; sea = sea * (1 - ice) + V(.88, .94, .97) * ice
    return np.clip(np.where(ld[..., None], col, sea * (1 - .3 * drop[a:b])[..., None]), 0, 1).astype(np.float32), ar.astype(np.float32), sn.astype(np.float32)
img = np.empty((MH, W, 3), np.float32); arid = np.empty((MH, W), np.float32); snow = np.empty((MH, W), np.float32)
for a in range(0, MH, 256): b = min(MH, a + 256); img[a:b], arid[a:b], snow[a:b] = paint(a, b)
del dist, ind, n5, drop, S, ao, L
# גבולות עדינים
bl = Image.new('L', (W, MH)); d = ImageDraw.Draw(bl)
for a in arcs:
    p = [(x * 2, y * 2) for x, y in xy(a)]
    if len(p) > 1 and max(abs(p[i][0] - p[i+1][0]) for i in range(len(p)-1)) < W / 3: d.line(p, fill=255, width=2)
b = gf(np.asarray(bl).astype(np.float32) / 255, .8) * (gf(land.astype(np.float32), 5) > .97); b = (b * .3).astype(np.float32)[..., None]; img *= 1 - b; img += np.array([.98, .95, .85], np.float32) * b
# הטלה אלכסונית
@nb.njit(parallel=True)
def project(img, hp, OH, FS, TOP):
    MH, W, _ = img.shape; o = np.zeros((OH, W, 3), np.float32)
    for x in nb.prange(W):
        m = MH - 1
        for Y in range(OH - 1, -1, -1):
            while m > 0 and TOP + m * FS - hp[m, x] > Y: m -= 1
            f = 0.
            if m < MH - 1:
                a = TOP + m * FS - hp[m, x]; b = TOP + (m + 1) * FS - hp[m + 1, x]
                if b > a: f = min(1., max(0., (Y - a) / (b - a)))
            for k in range(3): o[Y, x, k] = img[m, x, k] * (1 - f) + img[min(m + 1, MH - 1), x, k] * f
    return o
out = Image.fromarray((np.clip(project(img, hp.astype(np.float32), OH, FS, TOP), 0, 1) * 255).astype(np.uint8))
# עצים
meta = json.loads((H0 / 'out/meta.json').read_text()); T = {}
for k in ('pine', 'round', 'palm'):
    for i in range(3):
        for s in range(4):
            m = meta[f'{k}{i}']; im = Image.open(H0 / f'out/{k}{i}.day.png').convert('RGBA'); f = (.46 + s * .07) * 1.0; T[k, i, s] = (im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.LANCZOS), m['ax'] * f, m['ay'] * f)
forest = np.clip((.16 - arid * .5) * 5 + .28 + n2 * .22, 0, 1) * land * (h < 2600) * (snow < .3) * (np.abs(lat)[:, None] < 68) * (E > 4)
N = 150000; ys = rng.integers(0, MH, N); xs = rng.integers(0, W, N); keep = rng.random(N) < forest[ys, xs] ** 1.3 * .8; ys, xs = ys[keep], xs[keep]; o = np.argsort(ys); print('trees', len(o))
for y, x in zip(ys[o], xs[o]):
    la = abs(lat[y]); k = 'pine' if la > 50 + rng.normal() * 3 or h[y, x] > 1500 else 'palm' if la < 24 and arid[y, x] > .22 or la < 12 and rng.random() < .25 else 'round'
    im, ax, ay = T[k, rng.integers(3), rng.integers(4)]; out.paste(im, (int(x - ax), int(TOP + y * FS - hp[y, x] - ay)), im)
out = out.filter(ImageFilter.UnsharpMask(1.2, 45, 2)); out.save(H0 / 'out/world.png')
for i in range(4): out.crop((i * W // 4, 0, (i + 1) * W // 4, OH)).save(ROOT / f'img/world_{i}.webp', quality=82, method=5)
out.resize((1024, OH * 1024 // W), Image.LANCZOS).save(ROOT / 'img/world_mini.webp', quality=80)
# גאומטריה למשחק: אזורים, מקומות בנייה, ים
EU = '040 056 100 191 196 203 208 233 246 250 276 300 348 372 380 428 440 442 470 528 616 620 642 703 705 724 752'.split()
REG = {'usa': ['840'], 'eu': EU, 'china': ['156'], 'india': ['356'], 'russia': ['643'], 'saudi': ['682']}
CITIES = json.loads((H0 / 'cities.json').read_text()); to = lambda lo, la: ((lo - LON0) * W / (LON1 - LON0), TOP + (mil(LAT1) - mil(la)) * PX * FS)
out_g = {'W': W, 'H': OH, 'regions': {}, 'cities': [], 'sea': []}
def hat(X, Y): r, c = int(min(MH-1, max(0, (Y - TOP) / FS))), int(min(W-1, max(0, X))); return float(hp[r, c]), bool(land[r, c]), float(h[r, c])
for c in CITIES: X, Y = to(c['at'][0], c['at'][1]); hh, _, _ = hat(X, Y); c['x'] = round(X + c.get('dx', 0)); c['y'] = round(Y - hh * 0 + c.get('dy', 0)); out_g['cities'].append(c)
def isin(px, pts): # נקודה בתוך מצולע
    x, y = px; k = False; j = len(pts) - 1
    for i in range(len(pts)):
        (xi, yi), (xj, yj) = pts[i], pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi: k = not k
        j = i
    return k
BOX = {'usa': (-125, -67, 25, 49.5), 'eu': (-10, 30, 36, 66), 'china': (76, 131, 20, 51), 'india': (68, 92, 8, 33), 'russia': (30, 165, 47, 71), 'saudi': (34, 56, 16, 32)}
for r, ids in REG.items():
    rs = [[to(*p) for p in q] for i in ids for q in polys.get(i, [])]; lo0, lo1, la0, la1 = BOX[r]; X0, Y1 = to(lo0, la0); X1, Y0 = to(lo1, la1); sp = 56 if r in ('eu', 'saudi', 'india') else 66
    cand = []; jy = 0; y = Y0
    while y < Y1:
        x = X0 + (jy % 2) * sp / 2
        while x < X1:
            px, py = x + rng.uniform(-6, 6), y + rng.uniform(-4, 4); e = [(px + a, py + b_) for a, b_ in ((0, 0), (-17, 0), (17, 0), (0, -9), (0, 12))]
            if all(any(isin(q, R_) for R_ in rs) and hat(*q)[1] for q in e) and hat(px, py)[2] < 2600 and all(((px - c['x']) / 70) ** 2 + ((py - c['y']) / 46) ** 2 > 1 for c in out_g['cities']): cand.append([round(px), round(py)])
            x += sp
        y += sp * .62; jy += 1
    simp = [[[round(a), round(b_)] for a, b_ in q] for q in rs if len(q) > 5 and max(p[0] for p in q) - min(p[0] for p in q) < W / 2]
    cen = [c for c in out_g['cities'] if c.get('hq') == r][0]; cand.sort(key=lambda p: ((p[0] - cen['x'])) ** 2 + ((p[1] - cen['y']) * 1.5) ** 2 + rng.uniform(0, 26000))
    out_g['regions'][r] = {'polys': simp, 'slots': cand, 'at': [cen['x'], cen['y']]}; print(r, 'slots', len(cand), 'rings', len(simp))
SEA = [[(-122.8, 37), (-128, 36), (-134, 34)], [(-74, 39.5), (-50, 42), (-30, 46), (-8, 49)], [(-6, 35.5), (4, 38), (15, 35.5), (25, 34), (32, 32)], [(34, 27), (39, 19), (43.5, 12), (52, 13), (65, 17), (72, 18)], [(73, 15), (77, 6), (90, 5), (97, 6), (104, 1.5), (110, 8), (116, 18), (122.5, 30)], [(125, 31), (135, 32), (141, 34), (160, 36), (178, 38)], [(-8, 44), (-14, 30), (-18, 14), (-10, 3), (4, 3)], [(-40, -23), (-32, -8), (-28, 12), (-40, 25), (-68, 37)], [(116, -34), (112, -22), (106, -8)], [(20, -36), (42, -28), (55, -12), (58, 8)]]
out_g['sea'] = [[[round(v) for v in to(*p)] for p in s] for s in SEA]
(ROOT / 'js/geo.js').write_text('// נוצר על ידי art/bake_terrain.py, לא לערוך ידנית\nexport const GEO = ' + json.dumps(out_g, ensure_ascii=False, separators=(',', ':')) + ';\n')
