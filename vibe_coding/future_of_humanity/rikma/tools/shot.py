#!/usr/bin/env python3
"""צילומי מסך: /usr/bin/python3 tools/shot.py out.png [js] [שניות] [רוחב] [גובה] [port]"""
import sys
from playwright.sync_api import sync_playwright
a = sys.argv[1:] + [None] * 6; out, js, wait, w, h, port = a[0], a[1], float(a[2] or 1.5), int(a[3] or 1500), int(a[4] or 860), a[5] or 8802
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl']); pg = b.new_page(viewport={'width': w, 'height': h}); pg.on('console', lambda m: m.type in ('error', 'warning') and print('console', m.text[:300])); pg.on('pageerror', lambda e: print('ERR', e, (e.stack or '')[:400]))
    pg.goto(f'http://127.0.0.1:{port}/'); pg.wait_for_function('window.menuReady', timeout=40000); pg.wait_for_timeout(700)
    if js: r = pg.evaluate(js); r is not None and print(r)
    pg.wait_for_timeout(int(wait * 1000)); pg.screenshot(path=out); print('fps', pg.evaluate('new Promise(r=>{let n=0,t=performance.now();const f=()=>{n++;performance.now()-t>1500?r(Math.round(n/1.5)):requestAnimationFrame(f)};f()})')); b.close()
