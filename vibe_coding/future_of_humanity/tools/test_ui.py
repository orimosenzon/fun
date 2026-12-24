#!/usr/bin/env python3
"""משחק אמיתי דרך הדפדפן, עם לחיצות: /usr/bin/python3 tools/test_ui.py [port]. דורש tools/serve.py."""
import random, sys
from playwright.sync_api import sync_playwright
port = sys.argv[1] if len(sys.argv) > 1 else 8801; err = []; random.seed(4)
def ok(c, m): print('✓' if c else '✗', m); err.append(m) if not c else None
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl']); pg = b.new_page(viewport={'width': 1400, 'height': 820}); pg.on('pageerror', lambda e: err.append(str(e)) or print('ERR', e)); pg.on('console', lambda m: m.type == 'error' and (err.append(m.text), print(m.text)))
    pg.goto(f'http://127.0.0.1:{port}/'); pg.wait_for_function('window.ready', timeout=40000)
    top = "(()=>{const r=document.querySelector('#modal .dlg').getBoundingClientRect();return !!document.elementFromPoint(r.left+r.width/2,r.top+r.height/2).closest('#modal')})()"
    for a in ('how', 'src'): pg.click(f'#start [data-a={a}]'); ok(pg.evaluate(top), f'החלון {a} מעל מסך הפתיחה'); pg.keyboard.press('Escape')
    pg.click('#start [data-a=demo]'); ok(pg.evaluate(top), 'חלון הסרטון מעל מסך הפתיחה'); pg.wait_for_timeout(2500); v = pg.evaluate("(()=>{const v=document.querySelector('#modal video');return [v.currentTime,v.duration,v.videoWidth,v.error&&v.error.code]})()"); ok(v[0] > .5 and v[1] > 150 and v[2] == 1920, f'סרטון ההדגמה מתנגן: {v}'); pg.keyboard.press('Escape'); ok(pg.evaluate("document.querySelector('#modal').hidden && !document.querySelector('video')"), 'סגירת הסרטון עוצרת אותו')
    pg.click('[data-c=deepseek]'); pg.click('[data-a=new]'); pg.click('#modal [data-a=close]'); ok(pg.evaluate("s.player") == 'deepseek', 'מתחילים עם החברה שנבחרה')
    J = pg.evaluate; ok(J("G$.V.sel") == 'china', 'המפה נפתחת על אזור הבית')
    a = J("s.companies.deepseek.teams.safety"); pg.click('[data-k=psafety]'); ok(J("s.companies.deepseek.teams.safety") == a + 1, 'גיוס צוות'); pg.click('[data-k=mproduct]'); pg.click('[data-k=pbenefit]'); ok(J("s.companies.deepseek.teams.benefit") == 1, 'העברת צוות')
    pg.wait_for_timeout(300); pg.click('[data-k=bplant]'); ok(J("s.regions.china.buildings.some(b=>b.type==='plant')"), 'בנייה באזור'); pg.click('[data-k=ltransparency]'); ok(J("s.regions.china.bills.transparency") > 5, 'קידום חוק')
    J("import('/js/geo.js').then(m=>{window.__sl=m.GEO.regions.eu.slots[3]})"); x, y = J("(()=>{const h=G$.V,q=h.cam;G$.V.focus(3900,1080,.5);q.x=q.tx;q.y=q.ty;q.z=q.tz;const c=(G$.V.constructor,window.__sl);return [(c[0]-q.x)*q.z+h.w/2,(c[1]-q.y)*q.z+h.h/2]})()"); pg.wait_for_timeout(200); pg.mouse.click(x, y); ok(J("G$.V.sel") == 'eu', 'לחיצה על המפה בוחרת אזור')
    pg.keyboard.press('Escape'); pg.click('#top [data-s="4"]'); J("G$.set('speed',60)"); ev = 0
    for i in range(700):
        if J("!!s.ended"): break
        if pg.locator('#modal:not([hidden])').count():
            o = pg.locator('#modal [data-o]:not([disabled])'); n = o.count()
            if n: o.nth(random.randrange(n)).click(); ev += 1
        else:
            q = pg.locator('#lab button:not([disabled]):not([data-k=raise]), #deck button:not([disabled])'); n = q.count()
            if n and i % 2 == 0:
                try: q.nth(random.randrange(n)).click(timeout=400)
                except Exception: pass
        pg.wait_for_timeout(60)
    ok(J("!!s.ended"), f"משחק הגיע לסוף: {J('s.ended&&s.ended.id')}, חודש {J('Math.round(s.t)')}, {ev} אירועים"); pg.wait_for_selector('.end', timeout=5000); ok(pg.locator('#chart path').count() == 3, 'גרף הסיום מוצג'); pg.click('[data-a=again]'); ok(pg.locator('.pickc button').count() == 7, 'חוזרים למסך הפתיחה')
    pg.click('[data-a=src]'); ok(pg.locator('.src a').count() > 15, 'מקורות מוצגים'); b.close()
sys.exit(1 if err else 0)
