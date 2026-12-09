"""The birds of prey (raptor.js), in a real Chrome: the ones around the balloon,
the moshava as a model under it, and the hawk as an aircraft.

    python3 tests/test_raptors.py

Flies what somebody would: the picker has a sixth aircraft; the balloon takes
off with four birds in the air, one is called in and lands on the rim with
its wings shut, and leaves again; the bird button sends them all away and is
remembered; the 3 key puts the model under the balloon, with the trails still
lit over it, and leaving the flight puts the map back as it was. Then the
hawk: it sinks in a glide and climbs when it beats, tires, banks into a turn,
stoops and swoops up out of it, sees three times as far through its fovea,
catches prey in a stoop and is pulled out of one that misses, lands on the
ground and on a roof, and jumps off again. And on a phone, where
a finger beats the wings.

Serves vibe_coding/, as test_car.py does. Needs Playwright with Google Chrome
(channel='chrome'). About two minutes.
"""
import json, os, subprocess, sys, time
from playwright.sync_api import sync_playwright

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(OUT))      # vibe_coding/
PORT = 8777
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

        def open_page(query, viewport, touch=False, store=None):
            ctx = b.new_context(viewport=viewport, has_touch=touch, is_mobile=touch)
            ctx.add_init_script("try { if (!sessionStorage.getItem('t')) { sessionStorage.setItem('t', '1'); "
                                "localStorage.setItem('dk.welcome.v1', '1'); %s } } catch (e) {}"
                                % ''.join(f"localStorage.setItem('{k}', '{v}');" for k, v in (store or {}).items()))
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

        # ---------- the picker ----------
        print('the picker')
        pg, errors = open_page('', {'width': 1300, 'height': 850})
        pg.click('#craft')
        tile = pg.evaluate('''(() => { const t = document.querySelector('.craft-tile[data-craft="hawk"]');
          const i = t && t.querySelector('img'); return t && { name: t.textContent.trim(), img: i.complete && i.naturalWidth > 0 }; })()''')
        check('the hawk is on the picker, with its picture', bool(tile) and tile['name'] == 'נץ' and tile['img'], tile)
        pg.click('.craft-tile[data-craft="hawk"]')
        check('choosing it puts it on the flight button',
              pg.evaluate('Explore.getCraft()') == 'hawk' and 'hawk.svg' in pg.get_attribute('#explore img', 'src'))
        pg.click('#craft'); pg.click('.craft-tile[data-craft="balloon"]')
        pg.context.close()

        # ---------- the balloon's company ----------
        print('the balloon and its birds')
        pg, errors = open_page('?craft=balloon', {'width': 1300, 'height': 850})
        check('take-off', take_off(pg))
        ok = wait_for(pg, 'Explore.debug().balloon.rig && !!Explore.debug().balloon.flock', 15)
        d = dbg(pg)
        flock = d['balloon']['flock'] or []
        check('four birds, all in the air', ok and len(flock) == 4 and all(f['mode'] == 'soar' for f in flock), flock)
        check('one of each kind', sorted(f['key'] for f in flock) == ['buzzard', 'hawk', 'kestrel', 'kite'], flock)
        check('none of them inside the basket', all((f['x'] ** 2 + f['z'] ** 2) ** 0.5 > 3 for f in flock), flock)
        check('the bird button is there, and on',
              pg.is_visible('#fly-birds') and pg.get_attribute('#fly-birds', 'aria-pressed') == 'true')
        p0 = [(f['x'], f['z']) for f in flock]
        pg.wait_for_timeout(1500)
        p1 = [(f['x'], f['z']) for f in dbg(pg)['balloon']['flock']]
        moved = [((a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2) ** 0.5 for a, c in zip(p0, p1)]
        check('they are flying', all(m > 3 for m in moved), moved)

        pg.evaluate('Explore.balloonRig().flock.callIn(0)')
        landed = wait_for(pg, 'Explore.debug().balloon.flock[0].mode === "perch"', 30)
        check('a bird called in lands on the rim', landed, dbg(pg)['balloon']['flock'][0])
        pg.wait_for_timeout(1500)
        f0 = dbg(pg)['balloon']['flock'][0]
        G = pg.evaluate('Balloon.G')
        check('on the rim, at a front corner', abs(f0['y'] - G['H']) < 0.12 and abs(f0['z'] + G['D'] / 2) < 0.1 and 0.2 < abs(f0['x']) < 0.7, f0)
        check('standing, wings shut', f0['fold'] > 0.9 and f0['stand'] > 0.8, f0)
        check('the others are still out there', all(f['mode'] == 'soar' for f in dbg(pg)['balloon']['flock'][1:]))
        # It is drawn: the picture is opaque where the bird stands and was not before.
        spot = pg.evaluate('''(() => { const r = Explore.balloonRig(), THREE = Balloon.three();
          const b = r.flock.birds[0].bird; const v = new THREE.Vector3(); b.torso.getWorldPosition(v); v.project(r.camera);
          return [(v.x + 1) / 2, (1 - v.y) / 2]; })()''')
        seen = pg.evaluate(f'Explore.balloonRig().alphaAt([[{spot[0]}, {spot[1]}]])[0]')
        check('and it is in the picture', 0 < spot[0] < 1 and 0 < spot[1] < 1 and seen > 200, (spot, seen))
        pg.screenshot(path=os.path.join(OUT, 'shot_raptor_perch.png'))
        pg.evaluate('Explore.balloonRig().flock.shoo()')
        gone = wait_for(pg, 'Explore.debug().balloon.flock[0].mode === "soar"', 12)
        check('shooed, it flies off and the corner is free', gone and dbg(pg)['balloon']['flock'][0]['slot'] == 0, dbg(pg)['balloon']['flock'][0])

        pg.click('#fly-birds')
        pg.wait_for_timeout(300)
        check('the button sends them away',
              not pg.evaluate('Explore.balloonRig().flock.isEnabled()') and dbg(pg)['balloon']['birds'] is False
              and pg.evaluate('localStorage.getItem("dk.fly.birds")') == '0' and 'בלי' in pg.inner_text('#fly-birds'))
        key(pg, 'KeyR'); key(pg, 'KeyR', False)
        pg.wait_for_timeout(300)
        check('and R brings them back', pg.evaluate('Explore.balloonRig().flock.isEnabled()') and dbg(pg)['balloon']['birds'] is True)

        # ---------- the model under the balloon ----------
        print('the model under the balloon')
        base0 = pg.evaluate('Explore.returnBase()')     # the background the map had before the flight
        check('the model button is there, and off', pg.is_visible('#fly-m3d') and pg.get_attribute('#fly-m3d', 'aria-pressed') == 'false')
        check('over the photograph to begin with', dbg(pg)['flyBase'] == 1 and not pg.evaluate('!!map.getLayer("m3d-houses")'))
        key(pg, 'Digit3'); key(pg, 'Digit3', False)
        up = wait_for(pg, '!Explore.debug().swapping && !!map.getLayer("m3d-houses") && !!map.getLayer("fly-trail-core")', 30)
        d = dbg(pg)
        check('3 puts the model under the balloon', up and d['m3d'] and d['flyBase'] == pg.evaluate('BASEMAPS.findIndex(b => b.id === "3d")'), (up, d['m3d'], d['flyBase']))
        check('still flying, in the same basket', d['flying'] and d['balloon']['rig'])
        vis = pg.evaluate('''['m3d-houses', 'm3d-trees', 'm3d-road'].map(id => map.getLayer(id) ? map.getLayoutProperty(id, 'visibility') || 'visible' : 'missing')''')
        check('houses, trees and streets are showing', vis == ['visible'] * 3, vis)
        hidden = pg.evaluate('''map.getStyle().layers.filter(l => l.id.startsWith('ln-') || l.id.startsWith('dot-')).every(l => map.getLayoutProperty(l.id, 'visibility') === 'none')''')
        check('the map\'s own layers stay hidden, as in any flight', hidden)
        check('the model\'s own controls stay out of the flight', not pg.is_visible('.m3d-ctl'))
        check('remembered', pg.evaluate('localStorage.getItem("dk.fly.m3d")') == '1' and pg.get_attribute('#fly-m3d', 'aria-pressed') == 'true')
        pg.wait_for_timeout(2500)
        pg.screenshot(path=os.path.join(OUT, 'shot_raptor_model.png'))
        pg.click('#fly-m3d')
        back = wait_for(pg, '!Explore.debug().swapping && !map.getLayer("m3d-houses") && !!map.getLayer("fly-trail-core")', 30)
        check('and the button puts the photograph back', back and dbg(pg)['flyBase'] == 1 and dbg(pg)['flying'])
        key(pg, 'Digit3'); key(pg, 'Digit3', False)
        wait_for(pg, '!Explore.debug().swapping && !!map.getLayer("m3d-houses")', 30)
        pg.evaluate('Explore.exit()')
        home = wait_for(pg, f'!Explore.isOn() && baseIndex === {base0} && !map.getLayer("m3d-houses") && !map.getLayer("fly-trail-core")', 30)
        check('leaving the flight puts the map back on its own background', home, pg.evaluate('baseIndex'))
        pg.wait_for_timeout(1500)
        check('with its trails drawn again', pg.evaluate('''map.getStyle().layers.some(l => l.id.startsWith('ln-') && map.getLayoutProperty(l.id, 'visibility') !== 'none')'''))
        check('no page errors with the balloon', not errors, errors)
        pg.context.close()

        # ---------- the hawk ----------
        print('the hawk')
        pg, errors = open_page('?craft=hawk', {'width': 1300, 'height': 850}, store={'dk.fly.m3d': '0'})
        check('take-off', take_off(pg))
        d = dbg(pg)
        check('it is the hawk that is flying', d['craft'] == 'hawk' and d['pick'] == 'hawk' and pg.evaluate('document.body.classList.contains("fly-hawk")'))
        check('its own card, not another aircraft\'s', pg.evaluate('''(() => { document.getElementById('fly-intro').hidden = false;
          const shown = [...document.querySelectorAll('.fly-intro-card')].filter(c => getComputedStyle(c).display !== 'none').map(c => c.className);
          document.getElementById('fly-intro').hidden = true; return shown.length === 1 && shown[0].includes('hawk'); })()'''))
        wait_for(pg, 'Explore.debug().hawk.rig', 10)
        body = pg.evaluate('''(() => { const r = Explore.hawkRig(), THREE = Balloon.three(); const v = new THREE.Vector3();
          r.bird.torso.getWorldPosition(v); v.project(r.camera); const at = [(v.x + 1) / 2, (1 - v.y) / 2];
          return { at, a: r.alphaAt([at, [0.5, 0.2]]) }; })()''')
        check('the bird is drawn, below the middle, with clear air above it',
              body['a'][0] > 200 and body['a'][1] < 30 and body['at'][1] > 0.55, body)
        check('wearing the hawk\'s gauges', pg.is_visible('#fly-vsi-g') and not pg.is_visible('#fly-mach-g') and pg.is_visible('#fly-cab')
              and pg.is_visible('#fly-m3d') and not pg.is_visible('#fly-birds'))
        pg.mouse.move(650, 425)

        # The launch beats for it; then it is a glide, and a glide sinks.
        pg.evaluate('Explore.hawkSet({ alt: 150, hk: { launch: 0, stamina: 1 } })')
        pg.wait_for_timeout(2500)
        g = dbg(pg)
        check('a glide sinks, slowly', -1.6 < g['hawk']['vz'] - g['hawk']['lift'] < -0.5 and g['hawk']['flap'] < 0.05, g['hawk'])
        check('at an eagle\'s gliding speed', 12 < g['speed'] < 14.5, g['speed'])
        beats0 = g['hawk']['beats']
        key(pg, 'Space')
        pg.wait_for_timeout(2500)
        f = dbg(pg)
        check('beating climbs and speeds up', f['hawk']['vz'] - f['hawk']['lift'] > 1.0 and f['speed'] > g['speed'] + 2 and f['alt'] > g['alt'], (f['hawk']['vz'], f['speed'], f['alt'], g['alt']))
        check('the wings are seen to beat, slowly', beats0 + 3 <= f['hawk']['beats'] <= beats0 + 8, (beats0, f['hawk']['beats']))
        check('and it costs', f['hawk']['stamina'] < g['hawk']['stamina'] - 0.05, (g['hawk']['stamina'], f['hawk']['stamina']))
        pg.evaluate('Explore.hawkSet({ hk: { stamina: 0 } })')
        pg.wait_for_timeout(1500)
        t = dbg(pg)
        check('tired wings hardly climb', t['hawk']['flap'] < 0.5 and t['hawk']['vz'] - t['hawk']['lift'] < 1.2, t['hawk'])
        key(pg, 'Space', False)
        pg.evaluate('Explore.hawkSet({ hk: { stamina: 1 } })')

        brg0 = dbg(pg)['bearing']
        key(pg, 'ArrowRight')
        pg.wait_for_timeout(1500)
        r = dbg(pg)
        turned = (r['bearing'] - brg0 + 360) % 360
        check('it banks into a turn, hard', r['bank'] > 35 and 30 < turned < 180, (r['bank'], turned))
        check('the picture takes a share of the bank, and the bird shows the rest', 0.4 * r['bank'] < r['hawk']['camBank'] < 0.8 * r['bank'], r['hawk'])
        key(pg, 'ArrowRight', False)
        pg.wait_for_timeout(2200)
        check('and levels when let go', abs(dbg(pg)['bank']) < 6, dbg(pg)['bank'])

        pg.evaluate('Explore.hawkSet({ alt: 320 })')
        pg.wait_for_timeout(300)
        a0 = dbg(pg)
        key(pg, 'ArrowDown')
        pg.wait_for_timeout(2200)
        s = dbg(pg)
        check('the stoop: wings shut, falling fast, looking down', s['hawk']['stoop'] > 0.9 and s['hawk']['vz'] < -15 and s['speed'] > 20
              and s['pitch'] < a0['pitch'] - 15, (s['hawk'], s['pitch'], a0['pitch']))
        pg.screenshot(path=os.path.join(OUT, 'shot_raptor_stoop.png'))
        key(pg, 'ArrowDown', False)
        low = None
        top = -99
        for _ in range(12):
            pg.wait_for_timeout(350)
            x = dbg(pg)
            low = x['alt'] if low is None else min(low, x['alt'])
            top = max(top, x['hawk']['vz'])
        end = dbg(pg)
        check('let go, the speed turns back into height', top > 3 and end['alt'] > low + 6, (top, low, end['alt']))

        key(pg, 'KeyZ')
        pg.wait_for_timeout(900)
        z = dbg(pg)
        check('Z is the hawk\'s eye: a third of the field of view', z['hawk']['zoomK'] > 0.9 and z['hawk']['fov'] < 13
              and pg.evaluate('document.body.classList.contains("fly-hawk-zoom")'), z['hawk'])
        key(pg, 'KeyZ', False)
        pg.wait_for_timeout(900)
        check('and back', abs(dbg(pg)['hawk']['fov'] - 32) < 0.5 and not pg.evaluate('document.body.classList.contains("fly-hawk-zoom")'))

        # Rising air: somewhere near there is some, and in it a glide climbs.
        here = pg.evaluate('Explore.place()')
        th = pg.evaluate('''((lat, lng) => { let best = null;
          for (let i = -12; i <= 12; i++) for (let j = -12; j <= 12; j++) {
            const la = lat + i * 0.0004, ln = lng + j * 0.0004, v = Explore.thermalAt(la, ln, 150);
            if (!best || v > best.v) best = { lat: la, lng: ln, v }; }
          return best; })(%f, %f)''' % (here['lat'], here['lng']))
        check('there is rising air about', th and th['v'] > 1.5, th)
        check('none of it down among the roofs', pg.evaluate(f'Explore.thermalAt({th["lat"]}, {th["lng"]}, 8)') == 0)
        pg.evaluate(f'Explore.hawkSet({{ lat: {th["lat"]}, lng: {th["lng"]}, alt: 150, hk: {{ v: 10.5, vz: 0, stoop: 0 }} }})')
        pg.wait_for_timeout(1200)
        c = dbg(pg)
        check('in it, a glide climbs without a beat', c['hawk']['lift'] > 1 and c['hawk']['vz'] > 0.2 and c['hawk']['flap'] < 0.05, c['hawk'])
        check('and the variometer says so', pg.evaluate('document.getElementById("fly-vsi-g").classList.contains("lift")'))

        # Down to the ground.
        pg.evaluate('Explore.hawkSet({ alt: 3.5, hk: { v: 9, vz: -1 } })')
        down = wait_for(pg, 'Explore.debug().hawk.perched', 12)
        p = dbg(pg)
        check('it lands, and stands', down and p['speed'] == 0 and p['alt'] < 1 and p['hawk']['lands'] == 1, (p['alt'], p['hawk']))
        check('and is told how to leave', 'להמריא' in pg.inner_text('#fly-msg'))
        key(pg, 'Space')
        pg.wait_for_timeout(1500)
        o = dbg(pg)
        check('a beat of the wings is the jump back into the air', not o['hawk']['perched'] and o['alt'] > 2 and o['speed'] > 5, (o['alt'], o['speed']))
        key(pg, 'Space', False)

        # The hunt.
        print('the hunt')
        M = 111320.0
        prey = dbg(pg)['hawk']['prey']
        check('there is prey out there', len(prey) >= 4 and all(q['name'] for q in prey), prey)
        check('and a count of what has been caught, at nothing', pg.is_visible('#fly-prey-g') and pg.inner_text('#fly-prey') == '0')
        check('drawn by the map, with the rising air', pg.evaluate('!!map.getLayer("fly-prey-dot") && !!map.getLayer("fly-prey-glint") && !!map.getLayer("fly-thermal")')
              and pg.evaluate('map.getSource("fly-thermals").serialize().data.features.length') > 10)
        q = prey[0]
        def behind(dist, alt, extra=''):
            pg.evaluate(f"Explore.hawkSet({{ lat: {q['lat'] - dist / M}, lng: {q['lng']}, bearing: 0, alt: {alt}, hk: {{ launch: 0, perched: false {extra} }} }})")
        import math
        behind(120 * math.tan(math.radians(76)), 120, ', v: 13, vz: 0')
        pg.wait_for_timeout(400)
        key(pg, 'ArrowDown')
        for i in range(70):
            pg.wait_for_timeout(120)
            d = dbg(pg); h = d['hawk']
            if h['caught'] or h['missed'] or h['perched']: break
            q2 = next((x for x in h['prey'] if x['id'] == q['id']), None)
            if not q2: break
            q = q2
            if i < 14: behind(d['alt'] * math.tan(math.radians(d['pitch'])), d['alt'], f", v: {h['v']}, vz: {h['vz']}")
        d = dbg(pg); h = d['hawk']
        check('a stoop that arrives on the prey catches it', h['caught'] == 1 and h['missed'] == 0 and not h['perched'], (h['caught'], h['missed'], d['alt']))
        check('it is told so, and counted', 'תפסת' in pg.inner_text('#fly-msg') and pg.inner_text('#fly-prey') == '1')
        check('a meal fills the wings, and is carried', h['stamina'] == 1 and h['carry'] > 3, (h['stamina'], h['carry']))
        check('the prey is gone from the ground', all(x['id'] != q['id'] for x in h['prey']))
        check('the stoop has to be asked for again', h['stoopLock'])
        key(pg, 'ArrowDown', False)
        pg.wait_for_timeout(1800)
        u = dbg(pg)
        check('and the eagle is climbing away with its speed', u['alt'] > 8 and u['hawk']['vz'] > 2 and not u['hawk']['stoopLock'], (u['alt'], u['hawk']['vz']))
        pg.screenshot(path=os.path.join(OUT, 'shot_raptor_catch.png'))

        # A stoop onto nothing: pulled out of, not flown into the ground.
        far = pg.evaluate('''(() => { const d = Explore.debug(), p = Explore.place(); let best = null;
          for (let i = -6; i <= 6; i++) for (let j = -6; j <= 6; j++) {
            const la = p.lat + i * 0.0012, ln = p.lng + j * 0.0012;
            const near = Math.min(...d.hawk.prey.map(q => Math.hypot((q.lat - la) * 111320, (q.lng - ln) * 94000)));
            if (!best || near > best.near) best = { lat: la, lng: ln, near }; }
          return best; })()''')
        pg.evaluate(f"Explore.hawkSet({{ lat: {far['lat']}, lng: {far['lng']}, alt: 90, hk: {{ v: 13, vz: 0, perched: false }} }})")
        key(pg, 'ArrowDown')
        wait_for(pg, 'Explore.debug().hawk.missed > 0 || Explore.debug().hawk.perched', 15)
        m = dbg(pg)
        check('a stoop onto empty ground is pulled out of', m['hawk']['missed'] == 1 and not m['hawk']['perched'] and m['alt'] >= 2 and m['hawk']['caught'] == 1,
              (m['hawk']['missed'], m['hawk']['perched'], m['alt'], far))
        pg.wait_for_timeout(1500)
        check('and held, the key does not dive again', dbg(pg)['hawk']['stoop'] < 0.3 and dbg(pg)['alt'] > 2)
        key(pg, 'ArrowDown', False)

        # Low and slow over prey, it is seen.
        q = dbg(pg)['hawk']['prey'][0]
        pg.evaluate(f"Explore.hawkSet({{ lat: {q['lat'] - 30 / M}, lng: {q['lng']}, bearing: 0, alt: 25, hk: {{ v: 13, vz: 0, perched: false }} }})")
        ran = wait_for(pg, f"(Explore.debug().hawk.prey.find(x => x.id === {q['id']}) || {{ run: true }}).run", 6)
        check('prey that sees the eagle low overhead runs', ran)
        pg.evaluate('Explore.hawkSet({ alt: 60 })')

        key(pg, 'KeyB'); key(pg, 'KeyB', False)
        pg.wait_for_timeout(300)
        check('B takes the bird out of the picture', not dbg(pg)['hawk']['rig'] and 'בלי' in pg.inner_text('#fly-cab'))
        key(pg, 'KeyB'); key(pg, 'KeyB', False)
        pg.wait_for_timeout(600)
        check('and puts it back', dbg(pg)['hawk']['rig'])

        # The model, and a roof to land on.
        print('the hawk over the model')
        pg.evaluate('Explore.hawkSet({ alt: 120, hk: { v: 10.5, vz: 0 } })')
        key(pg, 'Digit3'); key(pg, 'Digit3', False)
        up = wait_for(pg, '!Explore.debug().swapping && !!map.getLayer("m3d-houses") && Model3D.heightAt(34.9765, 32.4735) >= 0', 30)
        check('3 puts the model under the hawk too', up and dbg(pg)['flyBase'] != 1 and dbg(pg)['flying'])
        here = pg.evaluate('Explore.place()')
        roof = pg.evaluate('''((lat, lng) => { let best = null;
          for (let i = -40; i <= 40; i++) for (let j = -40; j <= 40; j++) {
            const la = lat + i * 0.00008, ln = lng + j * 0.00008, h = Model3D.heightAt(ln, la);
            if (h > 4 && (!best || h > best.h)) best = { lat: la, lng: ln, h }; }
          return best; })(%f, %f)''' % (here['lat'], here['lng']))
        check('there is a house near enough', bool(roof), here)
        if roof:
            pg.evaluate(f'Explore.hawkSet({{ lat: {roof["lat"]}, lng: {roof["lng"]}, alt: {roof["h"] + 1.2}, hk: {{ v: 3.2, vz: -2 }} }})')
            on = wait_for(pg, 'Explore.debug().hawk.perched', 8)
            p = dbg(pg)
            check('it lands on the roof, not in the house', on and abs(p['alt'] - roof['h'] - 0.5) < 0.2, (p['alt'], roof))
            check('and says it is a roof', 'גג' in pg.inner_text('#fly-msg'))
            pg.wait_for_timeout(1200)
            pg.screenshot(path=os.path.join(OUT, 'shot_raptor_roof.png'))
        pg.evaluate('Explore.exit()')
        wait_for(pg, '!Explore.isOn() && !map.getLayer("fly-trail-core")', 30)
        pg.wait_for_timeout(1200)
        check('out of the flight, the map has its own ceilings back', pg.evaluate('map.getMaxPitch() <= 85 && !document.body.classList.contains("fly-hawk")'))
        check('no page errors with the hawk', not errors, errors)
        pg.context.close()

        # ---------- a phone ----------
        print('a phone')
        pg, errors = open_page('?craft=hawk', {'width': 390, 'height': 780}, touch=True, store={'dk.fly.m3d': '0'})
        check('take-off on a phone', take_off(pg))
        pg.evaluate('Explore.hawkSet({ alt: 120, hk: { launch: 0, stamina: 1 } })')
        pg.wait_for_timeout(1200)
        boxes = pg.evaluate('''['#fly-x', '#fly-help', '#fly-snd', '#fly-look', '#fly-cab', '#fly-m3d', '.fly-readout'].map(s => {
          const r = document.querySelector(s).getBoundingClientRect(); return [s, r.left, r.top, r.right, r.bottom]; })''')
        def overlap(a, c): return a[1] < c[3] and c[1] < a[3] and a[2] < c[4] and c[2] < a[4]
        clash = [(a[0], c[0]) for i, a in enumerate(boxes) for c in boxes[i + 1:] if overlap(a, c)]
        check('no button on another, or on the gauges', not clash, clash)
        check('every button on the screen', all(x[1] >= 0 and x[3] <= 390 and x[2] >= 0 for x in boxes), boxes)
        wings = pg.evaluate('''(() => { const r = Explore.hawkRig(), THREE = Balloon.three(); r.scene.updateMatrixWorld(true);
          return r.bird.wings.map(w => { const v = new THREE.Vector3(w.s * r.bird.S * 0.46, 0, 0); w.shoulder.localToWorld(v); v.project(r.camera); return (v.x + 1) / 2; }); })()''')
        check('both wing tips are in the narrow picture', all(0 < x < 1 for x in wings), wings)
        # A finger on the open ground beats the wings; lifted, it glides.
        v0 = dbg(pg)['hawk']['vz']
        pg.evaluate('''(() => { const t = new Touch({ identifier: 1, target: document.body, clientX: 195, clientY: 450 });
          window.dispatchEvent(new TouchEvent('touchstart', { touches: [t], targetTouches: [t], changedTouches: [t], bubbles: true })); })()''')
        pg.wait_for_timeout(1800)
        t1 = dbg(pg)
        check('a finger on the screen beats the wings', t1['hawk']['flap'] > 0.8 and t1['hawk']['vz'] > v0 + 1.5, (v0, t1['hawk']))
        pg.evaluate('''(() => { const t = new Touch({ identifier: 1, target: document.body, clientX: 195, clientY: 540 });
          window.dispatchEvent(new TouchEvent('touchmove', { touches: [t], targetTouches: [t], changedTouches: [t], bubbles: true })); })()''')
        pg.wait_for_timeout(1500)
        check('pulled down, it stoops', dbg(pg)['hawk']['stoop'] > 0.8, dbg(pg)['hawk'])
        pg.evaluate('''window.dispatchEvent(new TouchEvent('touchend', { touches: [], targetTouches: [], changedTouches: [], bubbles: true }))''')
        pg.wait_for_timeout(1500)
        check('lifted, it glides', dbg(pg)['hawk']['stoop'] < 0.2 and dbg(pg)['hawk']['flap'] < 0.2, dbg(pg)['hawk'])
        pg.screenshot(path=os.path.join(OUT, 'shot_raptor_phone.png'))
        check('no page errors on a phone', not errors, errors)
        pg.context.close()
        b.close()
finally:
    srv.terminate()

print('\nall passed' if not fails else f'\n{len(fails)} FAILED: ' + ', '.join(fails))
sys.exit(1 if fails else 0)
