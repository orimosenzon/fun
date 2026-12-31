"""Adding a place and reporting a hazard (web/spot.js), in a real Chrome.

The worker is a fixture held in this file: /health, GET /file and PUT /file
over an in-memory copy of trails.json and an empty queue, so every write the
app makes can be read back. Checks:
  * "הוסף למפה" asks what is being added, the ways of making a trail included;
  * a hazard: aim, pick a kind, send -> one queue item with a position, a
    kind and no line; the sender sees it waiting, as a red pin;
  * a failed send leaves the report on the phone, marked unsent, and the send
    button on its page gets it out;
  * an editor approves it into `waypoints` with `hazard`, in the hazards layer;
  * "כבר טופל?" from a visitor queues a report, and approving it removes the hazard;
  * an editor publishes a place of interest straight into the spots layer.

    python3 tests/test_spots.py            (--shots to keep screenshots)
"""
import base64, copy, json, os, subprocess, sys, time
from playwright.sync_api import sync_playwright

OUT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(OUT), 'web')
PORT = 8776
URL = f'http://127.0.0.1:{PORT}/index.html?local'
WORKER = 'http://worker.test'
SHOTS = os.environ.get('DK_SHOTS') or ('--shots' in sys.argv and OUT)
fails = []
def check(name, ok, detail=''):
    print(('  ok   ' if ok else '  FAIL ') + name + ('' if ok else '   ' + str(detail)))
    if not ok: fails.append(name)

files = {
    'data/trails.json': json.load(open(os.path.join(WEB, 'data', 'trails.json'), encoding='utf-8')),
    'data/pending.json': {'version': 1, 'updated': '', 'items': []},
}
state = {'fail_puts': 0, 'puts': 0}

def worker(route):
    req = route.request
    cors = {'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*',
            'Access-Control-Allow-Methods': 'GET,PUT,OPTIONS'}
    if req.method == 'OPTIONS':
        return route.fulfill(status=204, headers=cors)
    url = req.url
    if '/health' in url:
        editor = req.headers.get('x-dk-key') == 'secret'
        return route.fulfill(status=200, headers=cors, content_type='application/json',
                             body=json.dumps({'ok': True, 'readOnly': False, 'editor': editor}))
    if '/reports' in url:
        return route.fulfill(status=200, headers=cors, content_type='application/json', body='{"reports": []}')
    if req.method == 'GET':
        path = url.split('path=')[1].replace('%2F', '/')
        doc = files.get(path)
        if doc is None:
            return route.fulfill(status=200, headers=cors, content_type='application/json', body='{}')
        text = json.dumps(doc, ensure_ascii=False).encode()
        return route.fulfill(status=200, headers=cors, content_type='application/json',
                             body=json.dumps({'sha': str(hash(text)), 'content': base64.b64encode(text).decode()}))
    if req.method == 'PUT':
        if state['fail_puts'] > 0:
            state['fail_puts'] -= 1
            return route.fulfill(status=503, headers=cors, content_type='application/json',
                                 body=json.dumps({'error': 'אין חיבור'}))
        body = json.loads(req.post_data)
        state['puts'] += 1
        for f in body.get('files') or [body]:
            raw = base64.b64decode(f['content'])
            files[f['path']] = json.loads(raw) if f['path'].endswith('.json') else raw
        return route.fulfill(status=200, headers=cors, content_type='application/json', body='{"ok":true}')
    route.fulfill(status=404, headers=cors)

srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                       cwd=WEB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.8)

def shot(page, name):
    if SHOTS: page.screenshot(path=os.path.join(SHOTS, f'shot_spot_{name}.png'))

def open_page(b, editor=False, w=390, h=780):
    ctx = b.new_context(viewport={'width': w, 'height': h}, locale='he-IL', has_touch=w < 800,
                        geolocation={'latitude': 32.4750, 'longitude': 34.9700}, permissions=['geolocation'])
    init = f"window.DK_WORKER = '{WORKER}'; try {{ localStorage.setItem('dk.welcome.v1', 'yes'); localStorage.setItem('dk.terms.v1', 'yes');"
    if editor:
        init += "localStorage.setItem('dk.editing.v1','yes'); localStorage.setItem('dk.key.v1','secret'); localStorage.setItem('dk.name.v1','בודק');"
    init += " } catch (e) {}"
    ctx.add_init_script(init)
    ctx.route(WORKER + '/**', worker)
    # What a visitor reads, off the CDN in life: the same document the worker holds.
    ctx.route('**/data/trails.json*', lambda r: r.fulfill(
        status=200, content_type='application/json',
        body=json.dumps(files['data/trails.json'], ensure_ascii=False)))
    page = ctx.new_page()
    errs = []
    page.on('pageerror', lambda e: errs.append(str(e)))
    page.goto(URL)
    page.wait_for_function("typeof map !== 'undefined' && map && map.loaded()", timeout=30000)
    page.wait_for_timeout(800)
    return ctx, page, errs

def settle(page, ms=900):
    page.wait_for_timeout(ms)

try:
  with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', args=['--use-gl=angle', '--use-angle=gl'])

    # ---- a visitor reports a hazard
    ctx, page, errs = open_page(b)
    check('the button says what it now does', page.inner_text('#add').strip() == 'הוסף למפה')
    page.click('#add'); settle(page, 300)
    check('four doors, walking first', page.locator('#draft-card .what').count() == 4
          and page.locator('#draft-card .what').first.get_attribute('data-act') == 'walk')
    shot(page, 'ask')
    page.click('#draft-card [data-act="close"]')

    page.click('#add'); page.click('.what-hazard'); settle(page, 1600)
    check('aiming: pin, bar and buttons', page.locator('.spot-aim').count() == 1
          and page.is_visible('.spot-bar.hazard') and page.is_visible('#spot-ok'))
    check('the panel and the top bar step aside', not page.is_visible('#panel') and not page.is_visible('#topbar'))
    c = page.evaluate("[map.getCenter().lat, map.getCenter().lng, map.getZoom(), map.getPitch()]")
    check('the map came to where the phone is, flat and close',
          abs(c[0] - 32.4750) < 1e-4 and abs(c[1] - 34.9700) < 1e-4 and c[2] >= 17.9 and c[3] < 1, c)
    box = page.evaluate("(() => { const m = document.getElementById('map').getBoundingClientRect(),"
                        " a = document.querySelector('.spot-aim').getBoundingClientRect();"
                        " return [m.left + m.width / 2 - a.left, m.top + m.height / 2 - a.top]; })()")
    check('the tip of the pin is the centre of the map', abs(box[0]) < 1 and abs(box[1]) < 1, box)
    hit = page.evaluate("(() => { const r = document.getElementById('spot-ok').getBoundingClientRect();"
                        " const e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return e && e.id; })()")
    check('nothing lies over the confirm button', hit == 'spot-ok', hit)
    for fab in ['locate', 'basemap', 'layers']:
        hit = page.evaluate(f"(() => {{ const r = document.getElementById('{fab}').getBoundingClientRect();"
                            " const e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);"
                            f" return !!e && !!e.closest('#{fab}'); }})()")
        check(f'#{fab} is still reachable while aiming', hit)
    shot(page, 'aim')
    # drag the map a little, so the position is the pin's and not the phone's
    page.evaluate("map.jumpTo({center: [34.9705, 32.4753]})"); settle(page, 300)
    page.click('#spot-ok'); settle(page, 300)
    check('the form opens on the kinds', page.locator('.hz').count() == 7)
    page.click('[data-spot="send"]'); settle(page, 100)
    check('a kind is asked for', 'איזה מפגע' in page.inner_text('#sp-msg'))
    page.click('.hz[data-key="pit"]')
    check('the title follows the kind', page.input_value('#sp-name') == 'בור פתוח')
    page.fill('#sp-note', 'ליד הגדר')
    # a tap outside the form must not lose it
    page.mouse.click(195, 20); settle(page, 200)
    check('a tap outside returns to the map', page.is_hidden('#draft-sheet') and page.is_visible('#spot-ok'))
    page.click('#spot-ok'); settle(page, 300)
    check('and the form comes back as it was', page.input_value('#sp-note') == 'ליד הגדר'
          and page.locator('.hz.on').get_attribute('data-key') == 'pit')
    shot(page, 'form')

    state['fail_puts'] = 3          # no reception: withDoc gives up
    page.click('[data-spot="send"]'); settle(page, 1500)
    check('a failed send says it was kept', 'נשמר, עוד לא נשלח' in page.inner_text('#draft-card'))
    check('nothing reached the queue', len(files['data/pending.json']['items']) == 0)
    page.click('#draft-card [data-act="close"]'); settle(page, 300)
    check('aiming is over', page.locator('.spot-aim').count() == 0 and page.is_visible('#topbar'))
    check('the report is on the phone, as a pin of its own', page.locator('.pin.hazard.draft').count() == 1)
    check('its page offers to send it', page.is_visible('[data-spotd="send"]'))
    shot(page, 'draft')
    page.click('#back'); settle(page, 300)
    check('the list says something is unsent', page.is_visible('#unsent') and 'דבר אחד' in page.inner_text('#unsent'))
    page.click('#unsent'); settle(page, 600)
    state['fail_puts'] = 0
    page.click('[data-spotd="send"]'); settle(page, 1500)
    q = files['data/pending.json']['items']
    check('one item in the queue', len(q) == 1, q)
    it = q[0] if q else {}
    check('a position, a kind and no line', it.get('hazard') == 'pit' and 'path' not in it
          and abs(it.get('lat', 0) - 32.4753) < 1e-4 and abs(it.get('lng', 0) - 34.9705) < 1e-4, it)
    check('the words went with it', it.get('name') == 'בור פתוח' and it.get('note') == 'ליד הגדר')
    check('thanked', 'נשלח' in page.inner_text('#draft-card'))
    page.click('#draft-card .big-act[data-act="close"]'); settle(page, 300)
    check('the sender sees it waiting, the draft is gone',
          page.locator('.pin.hazard.pending').count() == 1 and page.locator('.pin.draft').count() == 0
          and page.is_hidden('#unsent'))
    check('no page errors (visitor)', not errs, errs)
    ctx.close()

    # ---- an editor approves it
    ctx, page, errs = open_page(b, editor=True)
    check('the editor sees the queued hazard', page.locator('.pin.hazard.pending').count() == 1)
    page.evaluate(f"select('{it.get('id')}')"); settle(page, 900)
    check('with approve and reject', page.is_visible('[data-queue="approve"]') and page.is_visible('[data-queue="reject"]'))
    shot(page, 'queue')
    before = len(files['data/trails.json']['waypoints'])
    page.click('[data-queue="approve"]'); settle(page, 1800)
    wps = files['data/trails.json']['waypoints']
    haz = [w for w in wps if w.get('hazard')]
    check('approved into waypoints, as a hazard', len(wps) == before + 1 and len(haz) == 1
          and haz[0]['hazard'] == 'pit' and haz[0]['approved_by'] == 'בודק', haz)
    check('the queue is empty again', len(files['data/pending.json']['items']) == 0)
    lay = page.evaluate("(() => { const h = Layers.byId(Layers.HAZARDS_ID), s = Layers.byId(Layers.SPOTS_ID);"
                        " return [h.waypoints.length, s.waypoints.some((w) => w.hazard), h.on]; })()")
    check('it is in the hazards layer and not among the spots', lay == [1, False, True], lay)
    check('a red pin on the map, its page open', page.locator('.pin.hazard:not(.pending)').count() == 1
          and 'בור פתוח' in page.inner_text('#detail h2'))
    shot(page, 'hazard_editor')
    check('no page errors (editor)', not errs, errs)
    ctx.close()

    # ---- a visitor says it was dealt with; the editor agrees
    ctx, page, errs = open_page(b)
    hid = haz[0]['id']
    check('everybody sees the hazard', page.locator('.pin.hazard').count() == 1)
    page.evaluate(f"select('{hid}')"); settle(page, 900)
    check('the page says hazard and offers "dealt with?"', page.is_visible('.hazard-note')
          and page.is_visible('[data-spotfix]') and page.locator('.chip.hazard').count() == 1)
    shot(page, 'hazard_page')
    page.click('[data-spotfix]'); settle(page, 300)
    page.click('[data-spot="fixed"]'); settle(page, 1200)
    q = files['data/pending.json']['items']
    check('a "dealt with" report is queued', len(q) == 1 and q[0].get('resolves') == hid, q)
    check('no page errors (visitor 2)', not errs, errs)
    ctx.close()

    ctx, page, errs = open_page(b, editor=True)
    page.evaluate(f"select('{q[0]['id']}')"); settle(page, 900)
    check('the editor is told what approving does', 'אשר והסר' in page.inner_text('[data-queue="approve"]'))
    page.click('[data-queue="approve"]'); settle(page, 1800)
    check('the hazard is off the map', not [w for w in files['data/trails.json']['waypoints'] if w.get('hazard')]
          and page.locator('.pin.hazard').count() == 0)
    check('nothing else was removed', len(files['data/trails.json']['waypoints']) == before)

    # ---- the editor adds a place of interest, straight onto the map
    page.click('#add'); page.click('.what-place'); settle(page, 900)
    check('a place is aimed in green', page.is_visible('.spot-bar') and page.locator('.spot-bar.hazard').count() == 0)
    page.evaluate("map.jumpTo({center: [34.9712, 32.4761], zoom: 14})"); settle(page, 300)
    page.click('#spot-ok'); settle(page, 800)
    check('too far out: brought closer, not taken', page.is_hidden('#draft-sheet')
          and page.evaluate("map.getZoom()") > 17)
    page.click('#spot-ok'); settle(page, 300)
    page.fill('#sp-name', 'ספסל בצל הפיקוס')
    page.set_input_files('#sp-file', os.path.join(WEB, 'icon-192.png')); settle(page, 800)
    check('the photo shows in the form', page.locator('.sp-shot img').count() == 1)
    shot(page, 'place_form')
    page.click('[data-spot="send"]'); settle(page, 2500)
    spots = [w for w in files['data/trails.json']['waypoints'] if w.get('name') == 'ספסל בצל הפיקוס']
    check('published into waypoints with its photo', len(spots) == 1 and not spots[0].get('hazard')
          and len(spots[0]['photos']) == 1 and abs(spots[0]['lat'] - 32.4761) < 1e-4, spots)
    check('it is among the spots, and its page is open',
          page.evaluate("Layers.byId(Layers.SPOTS_ID).waypoints.some((w) => w.name === 'ספסל בצל הפיקוס')")
          and 'ספסל' in page.inner_text('#detail h2'))
    check('the draft is gone', page.evaluate("Layers.byId('drafts').waypoints.length") == 0)
    # move it
    page.click('[data-pub="spot-move"]'); settle(page, 900)
    page.evaluate("map.jumpTo({center: [34.9720, 32.4770]})"); settle(page, 300)
    page.click('#spot-ok'); settle(page, 1500)
    moved = [w for w in files['data/trails.json']['waypoints'] if w.get('name') == 'ספסל בצל הפיקוס'][0]
    check('an editor can put it somewhere else', abs(moved['lat'] - 32.4770) < 1e-4, moved)
    # remove it
    page.once('dialog', lambda d: d.accept())
    page.click('[data-pub="remove"]'); settle(page, 1500)
    check('and remove it', len(files['data/trails.json']['waypoints']) == before)
    check('no page errors (editor 2)', not errs, errs)
    ctx.close()

    # ---- desktop: the buttons do not land on each other
    ctx, page, errs = open_page(b, w=1280, h=800)
    page.click('#add'); page.click('.what-hazard'); settle(page, 1500)
    for bid in ['spot-ok', 'spot-me', 'spot-cancel', 'locate']:
        hit = page.evaluate(f"(() => {{ const r = document.getElementById('{bid}').getBoundingClientRect();"
                            " const e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);"
                            f" return !!e && !!e.closest('#{bid}'); }})()")
        check(f'desktop: #{bid} is reachable', hit)
    shot(page, 'aim_desktop')
    page.keyboard.press('Escape'); settle(page, 300)
    check('Escape leaves aiming', page.locator('.spot-aim').count() == 0 and page.is_visible('#topbar'))
    check('no page errors (desktop)', not errs, errs)
    ctx.close()
    b.close()
finally:
    srv.terminate()

print('\n' + ('ALL OK' if not fails else f'{len(fails)} FAILED: ' + ', '.join(fails)))
sys.exit(1 if fails else 0)
