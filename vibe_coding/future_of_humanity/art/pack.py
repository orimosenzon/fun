"""אורז את הציורים לדפי אטלס: img/sprites_N.webp (יום), img/lights_N.webp (לילה), js/atlas.js."""
import json
from pathlib import Path
from PIL import Image
H = Path(__file__).resolve().parent; O = H / 'out'; R = H.parent; S = 2048; meta = json.loads((O / 'meta.json').read_text())
items = []
for n, m in meta.items():
    if n[:-1] in ('pine', 'round', 'palm') and n[-1] != '0': continue
    d = Image.open(O / f'{n}.day.png').convert('RGBA'); l = Image.open(O / f'{n}.night.png').convert('RGBA'); b = d.getbbox(); items.append((n, m, d.crop(b), l.crop(b), b))
items.sort(key=lambda i: -i[2].height); pages = []; pos = {}
def new(): pages.append([Image.new('RGBA', (S, S)), Image.new('RGBA', (S, S)), 0, 0, 0])
new()
for n, m, d, l, b in items:
    p = pages[-1]
    if p[2] + d.width + 2 > S: p[2] = 0; p[3] += p[4] + 2; p[4] = 0
    if p[3] + d.height + 2 > S: new(); p = pages[-1]
    p[0].paste(d, (p[2], p[3])); p[1].paste(l, (p[2], p[3])); pos[n] = [len(pages) - 1, p[2], p[3], d.width, d.height, round(m['ax'] - b[0], 1), round(m['ay'] - b[1], 1), m['ppu']]; p[2] += d.width + 2; p[4] = max(p[4], d.height)
for i, p in enumerate(pages):
    h = p[3] + p[4]; p[0].crop((0, 0, S, h)).save(R / f'img/sprites_{i}.webp', quality=88, method=6); p[1].crop((0, 0, S, h)).save(R / f'img/lights_{i}.webp', quality=70, method=6)
(R / 'js/atlas.js').write_text('// נוצר על ידי art/pack.py\nexport const PAGES = %d;\nexport const ATLAS = %s;\n' % (len(pages), json.dumps(pos, separators=(',', ':'))))
print(len(pages), len(pos))
