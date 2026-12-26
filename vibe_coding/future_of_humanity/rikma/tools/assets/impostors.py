#!/usr/bin/env python3
"""מצלם את העצים, הסלעים והעשב הסרוקים (Poly Haven, CC0) לאטלס אחד: assets/plants_{c,l,s}.webp ו-plants.json
/usr/bin/python3 tools/assets/impostors.py תיקיית_מודלים    (יש בה m/<מודל>/ ו-three/; ראו tools/assets/README.md)"""
import base64, functools, http.server, io, json, sys, threading
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
HERE = Path(__file__).resolve().parent; W = Path(sys.argv[1]).resolve(); OUT = HERE.parents[1] / 'assets'; PX, SPX, COLS = 320, 160, 8
# שם, מודל, צומת, סיבובים, כמה עותקים לשלב (לצמרת צפופה)
SPEC = [('oak', 'tree_small_02', None, [0, 1.6, 3.1, 4.7], 2), ('oak', 'jacaranda_tree', None, [.4, 2.5, 4.4], 1), ('oak', 'island_tree_01', None, [0, 2.1, 4.2], 2), ('fir', 'fir_sapling_medium', 0, [0, 2], 3), ('fir', 'fir_sapling_medium', 1, [1, 3], 3), ('fir', 'fir_sapling_medium', 2, [0, 4], 3),
        ('rock', 'rock_moss_set_01', 0, [0, 2.5], 1), ('rock', 'rock_moss_set_01', 3, [1], 1), ('rock', 'namaqualand_boulder_02', 0, [0, 2.2], 1), ('rock', 'boulder_01', 0, [0, 3], 1), ('rock', 'rock_moss_set_02', 3, [1], 1),
        ('shrub', 'shrub_02', 0, [0], 2), ('shrub', 'shrub_02', 1, [1], 2), ('shrub', 'fern_02', 0, [0], 1),
        ('grass', 'grass_medium_01', 9, [0], 1), ('grass', 'grass_medium_01', 1, [0], 1), ('grass', 'grass_medium_02', 3, [0], 2), ('grass', 'grass_medium_02', 4, [0], 2)]
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def translate_path(self, p): p = p.split('?')[0].lstrip('/'); return str(HERE / p if p == 'impostor.html' else W / p)
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 8899), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
img = lambda u: Image.open(io.BytesIO(base64.b64decode(u.split(',')[1]))).convert('RGBA'); cells = []
def bleed(im, n=10):  # צבע העלים נמשך אל מתחת לשקיפות, כדי שלא יהיו שוליים כהים
    base = Image.new('RGBA', im.size, (0, 0, 0, 0)); small = im
    layers = []
    for k in range(1, n): w = max(1, im.width >> k); layers.append(im.convert('RGBa').resize((w, w), Image.BOX).convert('RGBA').resize(im.size, Image.BILINEAR))
    out = Image.new('RGBA', im.size, (70, 80, 40, 255))
    for l in reversed(layers): out.paste(l.convert('RGB'), (0, 0), l.getchannel('A').point(lambda v: 255 if v > 3 else 0))
    out.paste(im.convert('RGB'), (0, 0), im.getchannel('A').point(lambda v: 255 if v > 200 else 0)); out.putalpha(im.getchannel('A')); return out
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl']); pg = b.new_page(); pg.on('pageerror', lambda e: print('ERR', e)); pg.on('console', lambda m: m.type == 'error' and print(m.text[:200])); pg.set_default_timeout(400000)
    last = None
    for name, model, node, yaws, dup in SPEC:
        if last and last != model: pg.goto('about:blank')
        if last != model: pg.goto('http://127.0.0.1:8899/impostor.html'); pg.wait_for_function('window.ok'); last = model
        for y in yaws: r = pg.evaluate('a=>shoot(...a)', [model, node, y, PX, 4, name in ('fir', 'grass'), dup]); cells.append((name, r)); print(name, model, node, y, {k: round(r[k], 2) for k in ('s', 'cy', 'ss', 'sy')}, flush=True)
    b.close()
rows = -(-len(cells) // COLS); C, L, S = Image.new('RGBA', (COLS * PX, rows * PX)), Image.new('RGB', (COLS * PX, rows * PX)), Image.new('L', (COLS * SPX, rows * SPX)); meta = {'cols': COLS, 'rows': rows, 'cells': []}
for i, (name, r) in enumerate(cells):
    x, y = i % COLS, i // COLS; C.paste(bleed(img(r['color'])), (x * PX, y * PX)); L.paste(img(r['light']).convert('RGB'), (x * PX, y * PX)); S.paste(img(r['sun']).getchannel('A').resize((SPX, SPX), Image.BOX), (x * SPX, y * SPX)); meta['cells'].append([name, *[round(r[k], 4) for k in ('s', 'cy', 'ss', 'sy')]])
C.save(OUT / 'plants_c.webp', quality=84, method=6, exact=True); L.save(OUT / 'plants_l.webp', quality=80, method=6); S.save(OUT / 'plants_s.webp', quality=70, method=6); (OUT / 'plants.json').write_text(json.dumps(meta)); print(rows, 'שורות', [f.stat().st_size // 1024 for f in OUT.glob('plants*')])
