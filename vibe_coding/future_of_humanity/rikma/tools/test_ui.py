#!/usr/bin/env python3
"""משחק אמיתי בלחיצות עכבר ומקלדת: /usr/bin/python3 tools/test_ui.py [תיקיית צילומים] [port]"""
import sys
from playwright.sync_api import sync_playwright
out, port = (sys.argv[1] if len(sys.argv) > 1 else None), (sys.argv[2] if len(sys.argv) > 2 else 8802); errs = []; bad = 0
def ok(n, v):
    global bad; bad += not v; print('✓' if v else '✗ נכשל:', n)
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl']); pg = b.new_page(viewport={'width': 1500, 'height': 860})
    pg.on('console', lambda m: m.type == 'error' and errs.append(m.text[:300])); pg.on('pageerror', lambda e: errs.append(str(e) + (e.stack or '')[:300])); U = f'http://127.0.0.1:{port}/?seed=117'
    snap = lambda n: out and pg.screenshot(path=f'{out}/{n}.png'); J = pg.evaluate; DO = lambda a: pg.click(f'[data-do="{a}"]')
    spot = lambda t: J("t=>{const S=G.S,s=G.s,h=S.towns(s,0)[0];let q;if(t==='town'){for(let r=15;r<30&&!q;r++)for(let a=0;a<6.28&&!q;a+=.1){const x=h.x+Math.cos(a)*r|0,z=h.z+Math.sin(a)*r|0;if(!S.canPlace(s,0,'town',x,z)&&G.V.seen(x,z))q=[x,z]}}else{const Y=G.V.height,open=(x,z)=>{for(let k=1;k<14;k++)if(Y(x+.5,z+.5+k)>Y(x+.5,z+.5)+k*.85+.2)return false;return true};for(const h of S.towns(s,0)){q=S.findSpot(s,0,t,h.x,h.z,13);if(q&&!open(...q)){q=null;for(let z=h.z-12|0;z<h.z+12&&!q;z++)for(let x=h.x-12|0;x<h.x+12&&!q;x++)if(!S.canPlace(s,0,t,x,z)&&G.V.seen(x,z)&&open(x,z))q=[x,z]}if(q)break}}if(!q)return null;G.V.center(q[0]+.5,q[1]+4);return q}", t)
    def place(t):
        q = spot(t)
        if not q: return False
        n = J("[...G.s.buildings,...G.s.towns].filter(b=>b.owner===0).length"); DO('tab:build') if pg.locator('[data-do="tab:build"]').count() else None; DO('place:' + t); pg.wait_for_timeout(900); x, y = J("async q=>{return G.V.screen(q[0]+.5,G.V.height(q[0]+.5,q[1]+.5),q[1]+.5)}", q); 
        for dx, dy in [(0, 0), (0, 8), (0, -8), (9, 0), (-9, 0), (0, 18), (0, -18), (18, 0), (-18, 0), (30, 0), (-30, 0), (0, 30), (0, -30)]:
            pg.mouse.move(x + dx, y + dy); pg.wait_for_timeout(70)
            if not J('G.V.hover.bad'): break
        x += dx; y += dy; pg.mouse.click(x, y); pg.wait_for_timeout(120); pg.keyboard.press('Escape'); m = J("[...G.s.buildings,...G.s.towns].filter(b=>b.owner===0).length"); m == n + 1 or print('   ', t, q, (round(x), round(y)), n, m, J('G.V.hover.bad'), J('([x,y])=>{const e=document.elementFromPoint(x,y);return e.id||e.className}', [x, y]), pg.locator('.toast').all_inner_texts()[-2:]); return m == n + 1
    pg.goto(U); pg.wait_for_function('window.menuReady'); DO('pick:2'); DO('begin'); pg.wait_for_function('window.ready'); pg.wait_for_timeout(600)
    ok('העם שנבחר', J('G.s.nations[0].p') == 2); J('Object.assign(G.s.nations[0].res,{mat:2000,know:400,food:300})')
    for t in ['field', 'yard', 'school', 'square', 'camp']: ok('בנייה בלחיצה: ' + t, place(t))
    DO('speed:4'); pg.wait_for_timeout(5500); ok('הזמן זז והמבנים נגמרו', J("G.s.t>12&&G.s.buildings.filter(b=>b.left>0).length===0"))
    DO('tab:disc'); [DO('disc:' + d) for d in ('tales', 'seeds', 'flint')]; ok('שלוש תגליות', J('Object.keys(G.s.nations[0].disc).length') == 3)
    DO('tab:army'); DO('train:line'); DO('train:range'); pg.wait_for_timeout(5000); ok('אימון יחידות', J('G.s.units.filter(u=>u.owner===0).length') >= 3)
    J("G.DO.speed(0);const u=G.s.units.find(u=>u.owner===0);G.V.center(u.x,u.z)"); pg.wait_for_timeout(900); pg.mouse.move(420, 120); pg.mouse.down(); pg.mouse.move(1180, 600, steps=5); pg.mouse.up(); pg.wait_for_timeout(250); ok('בחירה בגרירה', pg.locator('#cards h3', has_text='יחידות').count() == 1)
    pg.mouse.click(760, 520, button='right'); ok('פקודת תנועה', J('G.s.units.some(u=>u.owner===0&&u.goal)')); J("G.s.nations[0].strand.knowledge=70;for(const k in G.s.nations[0].strand)G.s.nations[0].strand[k]=Math.max(50,G.s.nations[0].strand[k]);G.DO.speed(1)"); pg.wait_for_timeout(500)
    DO('advance'); pg.wait_for_timeout(500); ok('מעבר עידן ומסך עידן', J('G.s.nations[0].era') == 2 and pg.locator('#modal .sheet h2').inner_text() == 'עידן התלם'); snap('t_era'); DO('close'); J("G.s.units.filter(u=>u.owner===0).forEach((u,i)=>{u.x=G.s.towns[0].x+i;u.z=G.s.towns[0].z+4});G.s.nations[0].res.mat=2000"); ok('יישוב חדש', place('town'))
    t0 = J('G.s.t'); pg.keyboard.press(' '); pg.wait_for_timeout(500); t1 = J('G.s.t'); pg.wait_for_timeout(500); ok('רווח עוצר', J('G.s.t') == t1 and t1 >= t0); pg.keyboard.press(' ')
    DO('speed:4'); DO('pause'); pg.wait_for_timeout(300); t1 = J('G.s.t'); pg.wait_for_timeout(400); ok('כפתור העצירה עוצר', J('G.s.t') == t1 and pg.locator('#paused').is_visible()); DO('pause'); pg.wait_for_timeout(1000); ok('לחיצה שנייה ממשיכה באותה מהירות', J('G.s.t') - t1 > 2.4)
    pg.keyboard.press(' '); pg.wait_for_timeout(200); t1 = J('G.s.t'); pg.keyboard.press(' '); pg.wait_for_timeout(1000); ok('גם רווח שומר על המהירות', J('G.s.t') - t1 > 2.4); DO('pause'); pg.wait_for_timeout(200); pg.locator('#paused').click(); pg.wait_for_timeout(300); ok('הכפתור הגדול ממשיך', J('G.s.t') > t1 and not pg.locator('#paused').is_visible()); DO('speed:1')
    x0 = J('G.V.L.tx'); pg.keyboard.down('d'); pg.wait_for_timeout(500); pg.keyboard.up('d'); ok('מקלדת מזיזה', J('G.V.L.tx') > x0); d0 = J('G.V.L.td'); pg.mouse.move(700, 350); pg.mouse.wheel(0, 300); ok('זום', J('G.V.L.td') > d0)
    DO('speed:4'); J('G.s.saved=-99'); pg.wait_for_timeout(700); pg.goto(U); pg.wait_for_function('window.menuReady'); ok('משחק שמור מוצע', pg.locator('[data-do=resume]').count() == 1); DO('resume'); pg.wait_for_function('window.ready'); pg.wait_for_timeout(700); ok('המשחק חזר', J('G.s.nations[0].era') == 2 and J('G.s.nations[0].p') == 2)
    DO('menu'); DO('restart'); pg.wait_for_timeout(400); J('window.ready=false'); DO('jump'); pg.wait_for_function('window.ready', timeout=90000); pg.wait_for_timeout(900); ok('קפיצה לעידן הבינה', J('G.s.nations[0].era') == 6); snap('t_ai0'); DO('close'); pg.wait_for_timeout(300); ok('שאלת המטרה', 'ממקסם' in pg.locator('#modal .sheet h2').inner_text()); DO('opt:3'); pg.wait_for_timeout(300); J('Object.assign(G.s.nations[0].res,{mat:9000,know:3000})')
    for t in ['lab', 'datacenter', 'institute', 'power', 'robots', 'maker']: ok('בנייה: ' + t, place(t))
    if not J("G.S.own(G.s,0,'council')"): place('council')
    DO('tab:laws'); [DO('law:' + l) for l in ('transparency', 'audit', 'ubi')]; ok('חוקים', J("['transparency','audit','ubi'].every(l=>G.s.nations[0].laws[l])")); DO('tab:folk'); snap('t_folk'); DO('tab:lab'); v = J('G.s.nations[0].ai.share.safe'); DO('share:safe:1'); ok('חלוקת מעבדה', J('G.s.nations[0].ai.share.safe') == v + 1); DO('speed:4')
    for i in range(150):
        if pg.locator('.sheet.end').count(): break
        if J("!document.querySelector('#modal').hidden"): (pg.locator('.opt:not(.off)').first.click() if pg.locator('.opt:not(.off)').count() else DO('close')); pg.wait_for_timeout(120); continue
        if i == 26: J("()=>{const h=G.s.towns[0];G.V.center(h.x,h.z+2,46)}"); pg.wait_for_timeout(900); snap('t_ai1')
        if i == 45: J("G.s.cult=Math.max(G.s.cult,58);G.V.center(52,50,92)"); pg.wait_for_timeout(2500); snap('t_ai2')
        J("()=>{G.s.nations[0].res.know=Math.max(600,G.s.nations[0].res.know)}"); pg.wait_for_timeout(900)
    ok('המשחק הגיע לסוף: ' + str(J('G.s.ended&&G.s.ended.id')), pg.locator('.sheet.end').count() == 1); snap('t_end'); DO('restart'); pg.wait_for_timeout(300); ok('חזרה לפתיחה', pg.locator('.ppl button').count() == 4)
    m = b.new_page(viewport={'width': 390, 'height': 800}, has_touch=True); m.on('pageerror', lambda e: errs.append('נייד ' + str(e))); m.goto(U); m.wait_for_function('window.menuReady'); m.tap('[data-do=begin]'); m.wait_for_function('window.ready'); m.wait_for_timeout(1200); out and m.screenshot(path=f'{out}/t_phone.png'); b.close()
ok('בלי שגיאות דפדפן ' + ' | '.join(errs[:4]), not errs); print('הכול עבר' if not bad else f'{bad} נכשלו'); sys.exit(bool(bad))
