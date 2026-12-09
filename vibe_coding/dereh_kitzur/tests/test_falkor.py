"""Falkor, the luck dragon (falkor.js), in a real Chrome.

    python3 tests/test_falkor.py

He is on the picker; he takes off and is in the picture; his body
is a wave that runs from the neck to the tail and is deeper at the tail; he
ambles, and gallops while the key is held, and laughs; he turns, and the turn
runs down him; he climbs and comes down as he is pointed; pointed at the
ground he will not hit it, and with the model under him he goes over the
roofs and not through them; C is the rider's seat and B takes him out of the
picture. And on a phone.

Serves vibe_coding/, as test_car.py does. Needs Playwright with Google Chrome
(channel='chrome'). About a minute.
"""
import json, os, subprocess, sys, time
from playwright.sync_api import sync_playwright

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(OUT))      # vibe_coding/
PORT = 8778
URL = f'http://127.0.0.1:{PORT}/dereh_kitzur/web/index.html'

fails = []
def check(name, ok, detail=''):
    print(('  ok   ' if ok else '  FAIL ') + name + ('' if ok else '   ' + str(detail)))
    if not ok: fails.append(name)

READY = 'typeof map !== "undefined" && map && map.loaded() && !!Layers.byId("trails")'
dbg = lambda pg: json.loads(pg.evaluate('JSON.stringify(Explore.debug())'))
key = lambda pg, code, down=True: pg.evaluate(
    f"window.dispatchEvent(new KeyboardEvent('{'keydown' if down else 'keyup'}', {{ code: '{code}', bubbles: true }}))")

def wait_for(pg, js, secs=20):
    try:
        pg.wait_for_function(js, timeout=int(secs * 1000))
        return True
    except Exception:
        return False

srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
try:
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel='chrome', args=['--use-gl=angle', '--ignore-gpu-blocklist',
                                                       '--autoplay-policy=no-user-gesture-required'])

        def open_page(query, viewport, touch=False):
            ctx = b.new_context(viewport=viewport, has_touch=touch, is_mobile=touch)
            ctx.add_init_script("try { if (!sessionStorage.getItem('t')) { sessionStorage.setItem('t', '1'); "
                                "localStorage.setItem('dk.welcome.v1', '1'); localStorage.setItem('dk.fly.m3d', '0'); } } catch (e) {}")
            pg = ctx.new_page()
            errors = []
            pg.on('pageerror', lambda e: errors.append(str(e)[:300]))
            pg.goto(URL + query)
            pg.wait_for_function(READY, timeout=40000)
            pg.wait_for_timeout(1200)
            pg.evaluate('document.querySelectorAll(".sheet").forEach(s => s.hidden = true)')
            return pg, errors

        def take_off(pg):
            pg.evaluate('Explore.enter()')
            ok = wait_for(pg, 'Explore.debug().flying', 30)
            pg.wait_for_timeout(500)
            pg.evaluate('document.getElementById("fly-intro").hidden = true')
            return ok

        print('the picker')
        pg, errors = open_page('', {'width': 1300, 'height': 850})
        pg.click('#craft')
        tile = pg.evaluate('''(() => { const t = document.querySelector('.craft-tile[data-craft="falkor"]');
          const i = t && t.querySelector('img'); return t && { name: t.textContent.trim(), img: i.complete && i.naturalWidth > 0 }; })()''')
        check('he is on the picker, with his picture', bool(tile) and tile['name'] == 'פאלקור' and tile['img'], tile)
        box = pg.locator('#craft-pop').bounding_box()
        check('and seven of them still fit on the screen', box['y'] >= 0 and box['y'] + box['height'] <= 850, box)
        pg.click('.craft-tile[data-craft="falkor"]')
        check('choosing him puts him on the flight button',
              pg.evaluate('Explore.getCraft()') == 'falkor' and 'falkor.svg' in pg.get_attribute('#explore img', 'src'))

        print('in the air')
        check('take-off', take_off(pg))
        wait_for(pg, 'Explore.debug().falkor.rig', 10)
        d = dbg(pg)
        check('it is the dragon that is flying', d['craft'] == 'falkor' and pg.evaluate('document.body.classList.contains("fly-falkor")'))
        check('his own card, not another aircraft\'s', pg.evaluate('''(() => { document.getElementById('fly-intro').hidden = false;
          const shown = [...document.querySelectorAll('.fly-intro-card')].filter(c => getComputedStyle(c).display !== 'none').map(c => c.className);
          document.getElementById('fly-intro').hidden = true; return shown.length === 1 && shown[0].includes('falkor'); })()'''))
        pg.mouse.move(650, 425)
        pg.evaluate('Explore.hawkSet({ alt: 200, fk: { launch: 0 } })')
        pg.wait_for_timeout(3500)
        d = dbg(pg)
        body = d['falkor']['body']
        inside = lambda p: 0 < p[0] < 1 and 0 < p[1] < 1
        # The camera rides over his tail: head and body are in the picture, and the
        # tail runs out of the bottom of it, under you.
        check('his head and his body are in the picture', inside(body['head']) and inside(body['mid']), (body['head'], body['mid'], body['tail']))
        check('his head is ahead of his tail, and below the middle of the screen', body['head'][1] < body['mid'][1] < body['tail'][1] and body['head'][1] > 0.4, body['head'])
        a = pg.evaluate('''(() => { const r = Explore.falkorRig(), b = r.debug(); return r.alphaAt([b.mid, [0.5, 0.12]]); })()''')
        check('drawn, with clear sky above him', a[0] > 200 and a[1] < 30, a)
        check('thirteen metres of him', abs(body['spine'][-1][2] - body['spine'][0][2]) > 10, (body['spine'][0], body['spine'][-1]))
        check('an amble, level', 20 < d['speed'] < 24 and abs(d['falkor']['vz']) < 1.5 and d['falkor']['boost'] < 0.1, (d['speed'], d['falkor']))
        # The wave: sample the spine over a couple of seconds.
        ys = []
        for _ in range(16):
            ys.append([p[1] for p in dbg(pg)['falkor']['body']['spine']])
            pg.wait_for_timeout(140)
        swing = lambda i: max(y[i] for y in ys) - min(y[i] for y in ys)
        n = len(ys[0])
        check('his body is a wave: small at the neck, large at the tail', swing(1) < 0.4 and swing(n - 3) > 0.9 and swing(n - 3) > 3 * swing(1), (swing(1), swing(n // 2), swing(n - 3)))
        crest = lambda y: max(range(4, n - 2), key=lambda i: y[i])
        check('and it travels: the crest is not where it was', len({crest(y) for y in ys}) > 3, [crest(y) for y in ys])
        check('the dragon\'s gauges', pg.is_visible('#fly-vsi-g') and not pg.is_visible('#fly-prey-g') and pg.is_visible('#fly-cab') and pg.is_visible('#fly-m3d') and not pg.is_visible('#fly-birds'))

        key(pg, 'Space')
        pg.wait_for_timeout(4200)
        g = dbg(pg)
        check('held, he gallops, and laughs', g['speed'] > 42 and g['falkor']['boost'] > 0.9 and g['falkor']['body']['laugh'] > 0.5, (g['speed'], g['falkor']['boost'], g['falkor']['body']['laugh']))
        key(pg, 'Space', False)
        pg.wait_for_timeout(2500)
        check('let go, he eases back', dbg(pg)['speed'] < g['speed'] - 6, dbg(pg)['speed'])

        brg0 = dbg(pg)['bearing']
        key(pg, 'ArrowRight')
        pg.wait_for_timeout(2000)
        r = dbg(pg)
        turned = (r['bearing'] - brg0 + 360) % 360
        sp = r['falkor']['body']['spine']
        check('he turns, leaning into it', 20 < turned < 120 and r['bank'] > 15, (turned, r['bank']))
        check('and the turn runs down him: the tail is out on the old line', sp[-1][0] > 0.7 and sp[-1][0] > sp[len(sp) // 2][0] > -0.3, (sp[len(sp) // 2], sp[-1]))
        check('the picture takes a share of the lean', 0.3 * r['bank'] < r['falkor']['camBank'] < 0.8 * r['bank'], r['falkor']['camBank'])
        pg.screenshot(path=os.path.join(OUT, 'shot_falkor_turn.png'))
        key(pg, 'ArrowRight', False)
        pg.wait_for_timeout(1500)

        a0 = dbg(pg)['alt']
        key(pg, 'ArrowUp')
        pg.wait_for_timeout(2500)
        c = dbg(pg)
        check('up is up', c['alt'] > a0 + 12 and c['falkor']['gamma'] > 0.3, (a0, c['alt'], c['falkor']['gamma']))
        key(pg, 'ArrowUp', False)
        key(pg, 'ArrowDown')
        wait_for(pg, 'Explore.debug().alt < 40', 25)
        pg.wait_for_timeout(5000)
        low = dbg(pg)
        check('pointed at the ground, he will not hit it', 4 < low['alt'] < 20 and low['flying'] and abs(low['falkor']['vz']) < 3, (low['alt'], low['falkor']))
        key(pg, 'ArrowDown', False)

        print('over the model')
        key(pg, 'Digit3'); key(pg, 'Digit3', False)
        up = wait_for(pg, '!Explore.debug().swapping && !!map.getLayer("m3d-houses") && Model3D.heightAt(34.9765, 32.4735) >= 0', 30)
        check('3 puts the model under him', up and dbg(pg)['flyBase'] != 1)
        here = pg.evaluate('Explore.place()')
        roof = pg.evaluate('''((lat, lng) => { let best = null;
          for (let i = -40; i <= 40; i++) for (let j = -40; j <= 40; j++) {
            const la = lat + i * 0.00008, ln = lng + j * 0.00008, h = Model3D.heightAt(ln, la);
            if (h > 5 && (!best || h > best.h)) best = { lat: la, lng: ln, h }; }
          return best; })(%f, %f)''' % (here['lat'], here['lng']))
        check('there is a house near enough', bool(roof), here)
        if roof:
            # put him just short of it, below its roof, going at it
            pg.evaluate(f"Explore.hawkSet({{ lat: {roof['lat'] - 25 / 111320.0}, lng: {roof['lng']}, bearing: 0, alt: 4 }})")
            lowest = 99
            for _ in range(14):
                pg.wait_for_timeout(120)
                x = dbg(pg)
                p = pg.evaluate('Explore.place()')
                h = pg.evaluate(f"Model3D.heightAt({p['lng']}, {p['lat']})")
                if h > 0: lowest = min(lowest, x['alt'] - h)
            check('he goes over a house, not through it', lowest > 1.5, lowest)
            pg.wait_for_timeout(600)
            pg.screenshot(path=os.path.join(OUT, 'shot_falkor_street.png'))

        print('the rider\'s seat, and nobody')
        key(pg, 'KeyC'); key(pg, 'KeyC', False)
        pg.wait_for_timeout(1500)
        v = dbg(pg)
        check('C is the rider\'s seat: the head ahead, the rider gone from the picture',
              v['falkor']['view'] == 1 and not v['falkor']['body']['rider'] and 0.3 < v['falkor']['body']['head'][0] < 0.7, v['falkor']['body']['head'])
        check('and is remembered', pg.evaluate('localStorage.getItem("dk.fly.falkorView")') == '1')
        pg.screenshot(path=os.path.join(OUT, 'shot_falkor_ride.png'))
        key(pg, 'KeyC'); key(pg, 'KeyC', False)
        key(pg, 'KeyB'); key(pg, 'KeyB', False)
        pg.wait_for_timeout(300)
        check('B takes him out of the picture', not dbg(pg)['falkor']['rig'] and 'בלי' in pg.inner_text('#fly-cab'))
        key(pg, 'KeyB'); key(pg, 'KeyB', False)
        pg.wait_for_timeout(600)
        check('and puts him back', dbg(pg)['falkor']['rig'])
        pg.evaluate('Explore.exit()')
        wait_for(pg, '!Explore.isOn() && !map.getLayer("fly-trail-core")', 30)
        pg.wait_for_timeout(1000)
        check('out of the flight cleanly', not pg.evaluate('document.body.classList.contains("fly-falkor")') and not pg.is_visible('#fly-falkor'))
        check('no page errors', not errors, errors)
        pg.context.close()

        print('a phone')
        pg, errors = open_page('?craft=falkor', {'width': 390, 'height': 780}, touch=True)
        check('take-off on a phone', take_off(pg))
        pg.evaluate('Explore.hawkSet({ alt: 150, fk: { launch: 0 } })')
        pg.wait_for_timeout(2500)
        body = dbg(pg)['falkor']['body']
        check('head and body both in the narrow picture', 0 < body['head'][0] < 1 and 0 < body['mid'][0] < 1 and 0 < body['head'][1] < 1, (body['head'], body['mid']))
        boxes = pg.evaluate('''['#fly-x', '#fly-help', '#fly-snd', '#fly-look', '#fly-cab', '#fly-m3d', '.fly-readout'].map(s => {
          const r = document.querySelector(s).getBoundingClientRect(); return [s, r.left, r.top, r.right, r.bottom]; })''')
        def overlap(a, c): return a[1] < c[3] and c[1] < a[3] and a[2] < c[4] and c[2] < a[4]
        clash = [(a[0], c[0]) for i, a in enumerate(boxes) for c in boxes[i + 1:] if overlap(a, c)]
        check('no button on another, or on the gauges', not clash, clash)
        v0 = dbg(pg)['speed']
        pg.evaluate('''(() => { const t = new Touch({ identifier: 1, target: document.body, clientX: 195, clientY: 450 });
          window.dispatchEvent(new TouchEvent('touchstart', { touches: [t], targetTouches: [t], changedTouches: [t], bubbles: true })); })()''')
        pg.wait_for_timeout(2500)
        check('a finger on the screen is the gallop', dbg(pg)['speed'] > v0 + 8, (v0, dbg(pg)['speed']))
        a0 = dbg(pg)['alt']
        pg.evaluate('''(() => { const t = new Touch({ identifier: 1, target: document.body, clientX: 195, clientY: 360 });
          window.dispatchEvent(new TouchEvent('touchmove', { touches: [t], targetTouches: [t], changedTouches: [t], bubbles: true })); })()''')
        pg.wait_for_timeout(2000)
        check('pushed up, he climbs', dbg(pg)['alt'] > a0 + 10, (a0, dbg(pg)['alt']))
        pg.evaluate('''window.dispatchEvent(new TouchEvent('touchend', { touches: [], targetTouches: [], changedTouches: [], bubbles: true }))''')
        pg.screenshot(path=os.path.join(OUT, 'shot_falkor_phone.png'))
        check('no page errors on a phone', not errors, errors)
        pg.context.close()
        b.close()
finally:
    srv.terminate()

print('\nall passed' if not fails else f'\n{len(fails)} FAILED: ' + ', '.join(fails))
sys.exit(1 if fails else 0)
