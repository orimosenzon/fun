#!/usr/bin/env python3
"""סיור צילומים: משחק אוטומטי במהירות, עם צילום בכל תחנה. /usr/bin/python3 tools/tour.py תיקייה [port]"""
import sys
from playwright.sync_api import sync_playwright
out, port = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 8802
RUN = "async ([p, until]) => { const b = await import('./js/bots.js'), S = G.S, s = G.s; let k = 0; const f = new Function('s', 'return ' + until); while (!s.ended && !f(s) && k++ < 60000) { S.step(s, { rival: b.rival, player: b.player(p) }); s.fx.length = 0; } document.querySelector('#modal').hidden = true; G.DO.speed(0); return [s.t | 0, s.nations[0].era, s.units.length, s.buildings.length, s.ended && s.ended.id]; }"
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl']); pg = b.new_page(viewport={'width': 1500, 'height': 860})
    pg.on('console', lambda m: m.type in ('error', 'warning') and print('console', m.text[:300])); pg.on('pageerror', lambda e: print('ERR', e, (e.stack or '')[:500]))
    pg.goto(f'http://127.0.0.1:{port}/?seed=117'); pg.wait_for_function('window.menuReady', timeout=40000); pg.click('[data-do=begin]'); pg.wait_for_function('window.ready')
    for name, pol, until, cam, tab in [('era3', 'weaver', 's.nations[0].era>=3&&s.t>470', 46, 'disc'), ('era4', 'weaver', 's.nations[0].era>=4&&s.t>680', 60, 'folk'), ('ai1', 'weaver', 's.nations[0].ai&&s.nations[0].ai.cap>30', 48, 'lab'), ('ai2', 'racer', 's.cult>45||s.tension>70', 112, 'laws')]:
        print(name, pg.evaluate(RUN, [pol, until])); pg.evaluate(f"()=>{{const t=G.s.towns[0];G.V.center(t.x,t.z+3,{cam});G.DO.tab('{tab}');G.panels()}}"); pg.wait_for_timeout(2600); pg.screenshot(path=f'{out}/{name}.png'); print('fps', pg.evaluate('new Promise(r=>{let n=0,t=performance.now();const f=()=>{n++;performance.now()-t>1500?r(Math.round(n/1.5)):requestAnimationFrame(f)};f()})'))
    b.close()
