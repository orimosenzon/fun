#!/usr/bin/env python3
"""צילום ממעבדת הציור: shot.py דף "js" פלט [רוחב גובה]"""
import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl']); w, h = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (1500, 860); pg = b.new_page(viewport={'width': w, 'height': h})
    n = [0]
    def log(m):
        if m.type in ('error', 'warning') and n[0] < 8: n[0] += 1; print('console', m.text[:1800])
    pg.on('console', log); pg.on('pageerror', lambda e: print('ERR', (e.stack or str(e))[:900])); pg.goto('http://127.0.0.1:8802/tools/lab/' + sys.argv[1]); pg.wait_for_function('window.ok', timeout=60000)
    for i, js in enumerate(sys.argv[2].split(';;')): print(pg.evaluate(js)); pg.wait_for_timeout(150); pg.screenshot(path=sys.argv[3].replace('#', str(i)))
    b.close()
