"""מצלם את המודלים ל-art/out/*.png. שימוש: python3 art/bake_sprites.py [דגימות] [שמות...]"""
import base64, functools, http.server, json, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright
HERE = Path(__file__).resolve().parent; OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(H, directory=str(HERE.parent.parent))); threading.Thread(target=srv.serve_forever, daemon=True).start()
n = int(sys.argv[1]) if len(sys.argv) > 1 else 72; only = sys.argv[2:]
meta = json.loads((OUT / 'meta.json').read_text()) if (OUT / 'meta.json').exists() else {}
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl'])
    pg = b.new_page(); pg.on('console', lambda m: m.type in ('error', 'warning') and print(m.text[:300])); pg.on('pageerror', lambda e: print('ERR', e))
    pg.goto(f'http://127.0.0.1:{srv.server_port}/future_of_humanity/art/studio.html'); pg.wait_for_function('window.ready', timeout=60000)
    print(pg.evaluate("(()=>{const g=document.createElement('canvas').getContext('webgl2'),e=g.getExtension('WEBGL_debug_renderer_info');return g.getParameter(e.UNMASKED_RENDERER_WEBGL)})()"))
    for name in pg.evaluate('window.names'):
        if only and not any(name.startswith(o) for o in only): continue
        r = pg.evaluate('([a,n])=>shoot(a,n)', [name, n])
        for k in ('day', 'night'): (OUT / f'{name}.{k}.png').write_bytes(base64.b64decode(r[k].split(',')[1]))
        meta[name] = {k: r[k] for k in ('W', 'H', 'ax', 'ay', 'ppu')}; print(name, r['W'], r['H'], flush=True)
    b.close()
(OUT / 'meta.json').write_text(json.dumps(meta))
