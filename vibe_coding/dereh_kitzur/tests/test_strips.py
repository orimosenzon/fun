#!/usr/bin/env python3
"""The strips layer (web/strips.js) and "שליחת האפליקציה", in headless Chrome.

    /usr/bin/python3 tests/test_strips.py            # DK_SHOTS=dir keeps screenshots

  * a visitor is not shown the layer and never downloads its file;
  * an editor finds it in the sheet, turns it on, and gets every strip in the
    map, the list and a page, with a note saved in the side-car;
  * a reload keeps it on, no shared link names it, and signing out hides it;
  * the menu sends a clean link, and "the map as it is" still says what it did.
"""
import base64, json, os, subprocess, sys, time
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(HERE), 'web')
PORT = 8778
URL = f'http://127.0.0.1:{PORT}/index.html?local'
WORKER = 'http://worker.test'
SHOTS = os.environ.get('DK_SHOTS')
APP = 'https://orimosenzon.github.io/fun/vibe_coding/dereh_kitzur/'
strips = [f['properties'] for f in json.load(open(os.path.join(WEB, 'data', 'gaps.json')))['features']
          if f['properties']['c'] == 'closed']
fails = []


def check(name, ok, detail=''):
    print(('  ok   ' if ok else '  FAIL ') + name + ('' if ok else '   ' + str(detail)))
    if not ok:
        fails.append(name)


files = {'data/media.json': {'version': 1, 'items': {}}}


def worker(route):
    req = route.request
    cors = {'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*',
            'Access-Control-Allow-Methods': 'GET,PUT,POST,OPTIONS'}
    say = lambda doc: route.fulfill(status=200, headers=cors, content_type='application/json',
                                    body=json.dumps(doc))
    if req.method == 'OPTIONS':
        return route.fulfill(status=204, headers=cors)
    if '/health' in req.url:
        return say({'ok': True, 'readOnly': False, 'editor': req.headers.get('x-dk-key') == 'secret'})
    if req.url.endswith('/s'):
        return say({'url': 'https://short.test/abc'})
    if req.method == 'GET' and 'path=' in req.url:
        path = req.url.split('path=')[1].replace('%2F', '/')
        if path in files:
            raw = json.dumps(files[path], ensure_ascii=False).encode()
        elif os.path.exists(os.path.join(WEB, path)):
            raw = open(os.path.join(WEB, path), 'rb').read()
        else:
            return route.fulfill(status=404, headers=cors, body='{}')
        return say({'sha': str(hash(raw)), 'content': base64.b64encode(raw).decode()})
    if req.method == 'PUT':
        body = json.loads(req.post_data)
        for f in body.get('files') or [body]:
            files[f['path']] = json.loads(base64.b64decode(f['content']))
        return say({'ok': True})
    return route.fulfill(status=404, headers=cors, body='{}')


srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                       cwd=WEB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.8)


def shot(page, name):
    if SHOTS:
        page.screenshot(path=os.path.join(SHOTS, f'strips_{name}.png'))


def ready(page):
    page.wait_for_function("typeof map !== 'undefined' && map && map.loaded()", timeout=40000)
    page.wait_for_timeout(1500)


def open_page(b, editor=False):
    ctx = b.new_context(viewport={'width': 390, 'height': 780}, locale='he-IL', has_touch=True,
                        geolocation={'latitude': 32.4750, 'longitude': 34.9880}, permissions=['geolocation'])
    init = f"window.DK_WORKER = '{WORKER}'; localStorage.setItem('dk.welcome.v1', 'yes');"
    if editor:
        init += ("if (!sessionStorage.seen) { sessionStorage.seen = 1; localStorage.setItem('dk.editing.v1','yes');"
                 "localStorage.setItem('dk.key.v1','secret'); localStorage.setItem('dk.name.v1','בודק'); }")
    ctx.add_init_script(init)
    ctx.route(WORKER + '/**', worker)
    page = ctx.new_page()
    errs, asked = [], []
    page.on('pageerror', lambda e: errs.append(str(e)))
    page.on('request', lambda r: 'gaps.json' in r.url and asked.append(r.url))
    page.goto(URL)
    ready(page)
    return ctx, page, errs, asked


ON = "Layers.shown(Layers.byId(Layers.STRIPS_ID))"
try:
    with sync_playwright() as p:
        b = p.chromium.launch(channel='chrome', args=['--use-gl=angle', '--use-angle=gl'])

        ctx, page, errs, asked = open_page(b)
        page.evaluate("Layers.openSheet()")
        check('a visitor is not offered the layer', 'רצועות' not in page.inner_text('#layer-sheet')
              and page.locator('#layer-list [data-id="strips"]').count() == 0)
        check('and never downloads it', not asked, asked)
        page.evaluate("Layers.closeSheet()")

        page.click('#menu-btn')
        shot(page, 'menu')
        page.click('#menu-app')
        check('the menu gives the bare address', page.input_value('#share-url') == APP, page.input_value('#share-url'))
        check('under its own title', page.inner_text('#share-title') == 'שליחת האפליקציה')
        page.wait_for_timeout(500)
        shot(page, 'share_app')
        page.click('#share-sheet [data-act="close"]')
        page.evaluate("Share.open()")
        page.wait_for_function("document.getElementById('share-url').value.includes('short.test')")
        check('the map as it is still shares the view', page.inner_text('#share-title') == 'שיתוף המפה'
              and 'בדיוק' in page.inner_text('#share-lead'))
        page.evaluate("Share.open(); Share.openApp()")
        page.wait_for_timeout(700)
        check('a late short link does not replace the clean one', page.input_value('#share-url') == APP)
        check('no page errors (visitor)', not errs, errs)
        ctx.close()

        ctx, page, errs, asked = open_page(b, editor=True)
        page.wait_for_function("Layers.byId(Layers.STRIPS_ID).waypoints.length > 0", timeout=10000)
        n = page.evaluate("Layers.byId(Layers.STRIPS_ID).waypoints.length")
        check('an editor gets every strip', n == len(strips), (n, len(strips)))
        check('off until asked for', not page.evaluate(ON))
        page.evaluate("Layers.turnOn(Layers.STRIPS_ID)")
        page.wait_for_timeout(1200)
        page.evaluate("Layers.openSheet()")
        page.wait_for_timeout(300)
        row = page.locator('.lay[data-id="strips"]')
        check('the sheet names it, for editors, with its count', row.count() == 1
              and str(n) in row.text_content() and 'רק לעורכים' in row.text_content(),
              row.count() and row.text_content())
        page.evaluate("Layers.closeSheet()")

        top = max(strips, key=lambda s: s.get('save', 0))
        page.evaluate("map.jumpTo({center: [34.988, 32.4755], zoom: 15.3})")
        page.wait_for_timeout(2500)
        drawn = page.evaluate("map.queryRenderedFeatures({layers: ['fl-strips']}).length")
        check('strips are drawn', drawn > 3, drawn)
        shot(page, 'map')
        # A real finger on one of them, wherever the map put it.
        at = page.evaluate("""(() => {
          const r = document.getElementById('map').getBoundingClientRect();
          for (const w of Layers.byId('strips').waypoints) {
            const q = map.project([w.lng, w.lat]);
            const e = document.elementFromPoint(r.left + q.x, r.top + q.y);
            if (e && e.classList.contains('maplibregl-canvas')
                && map.queryRenderedFeatures(q, {layers: ['pt-strips']}).length) return [r.left + q.x, r.top + q.y];
          } return null; })()""")
        page.mouse.click(*at)
        page.wait_for_timeout(1500)
        check('a tap opens its page', page.evaluate("/^strip-/.test(selectedId || '')"), page.evaluate("selectedId"))
        page.evaluate(f"select('{top['id']}', true)")
        page.wait_for_timeout(2500)
        text = page.inner_text('#panel')
        check('the page says who owns it, the plan and the saving',
              'הקרקע של' in text and top['plans'][0] in text and 'חוסכת' in text, text[:400])
        check('it can be walked to', page.locator('#route-here').count() == 1 and page.locator('#go').count() == 1)
        shot(page, 'page')
        page.on('dialog', lambda d: d.accept('בדקתי, חסום בגדר'))
        page.locator('[data-pub="note"]').click()
        page.wait_for_timeout(1500)
        if page.locator('#layer-form [type="submit"], .sheet:not([hidden]) textarea').count():
            page.locator('.sheet:not([hidden]) textarea').first.fill('בדקתי, חסום בגדר')
            page.locator('.sheet:not([hidden]) button.primary, .sheet:not([hidden]) [type=submit]').first.click()
            page.wait_for_timeout(1500)
        saved = (files['data/media.json'].get('items') or {}).get(top['id'], {})
        check('a field note is saved beside it', 'חסום' in json.dumps(saved, ensure_ascii=False), saved)
        text = page.inner_text('#panel')
        check('and shown with the data, not instead of it', 'חסום בגדר' in text and 'הקרקע של' in text, text[:400])
        check('the address bar does not name the layer', 'strips' not in page.url.split('layers=')[-1].split('&')[0], page.url)

        page.reload()
        ready(page)
        page.wait_for_function("Layers.byId(Layers.STRIPS_ID).waypoints.length > 0", timeout=10000)
        check('a reload keeps it on', page.evaluate(ON))
        check('and a link to a strip opens it, for an editor', page.evaluate("selectedId") == top['id'],
              page.evaluate("selectedId"))
        page.evaluate("localStorage.removeItem('dk.editing.v1'); localStorage.removeItem('dk.key.v1')")
        page.reload()
        ready(page)
        check('signed out, it is gone', not page.evaluate(ON)
              and page.evaluate("Layers.byId(Layers.STRIPS_ID).waypoints.length") == 0)
        check('no page errors (editor)', not errs, errs)
        b.close()
finally:
    srv.kill()
print('\nALL OK' if not fails else f'\n{len(fails)} FAILED: {fails}')
sys.exit(bool(fails))
