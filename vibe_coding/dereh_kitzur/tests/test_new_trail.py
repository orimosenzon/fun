"""A new trail from the button to the queue, with photos taken on the way.

30/12/2026: Ori asked for a camera inside the recorder, whose photos join the
trail where they were taken, and for fewer screens on the way to sending. The
worker is a fixture held here, as in test_spots.py. Checks:
  * one sheet starts a recording, and no second one asks anything;
  * the camera button is there from the first moment, on a phone only;
  * a photo taken before the GPS settled is placed by the first good fix;
  * a photo is placed by the fix nearest to the shutter, not by a later one;
  * an old gallery picture is never placed by the GPS;
  * a reload in the middle brings the line and the photos back;
  * the form offers a name after the streets, and one press sends;
  * what reaches the queue carries the photos and where each was taken;
  * the second trail does not ask who is sending;
  * no reception: the trail stays on the phone with its photos;
  * "keep for later" and an editor's publishing still work.

    python3 tests/test_new_trail.py            (--shots to keep screenshots)
"""
import base64, io, json, os, re, subprocess, sys, tempfile, time
from PIL import Image
from playwright.sync_api import sync_playwright

OUT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(OUT), 'web')
PORT = 8781
URL = f'http://127.0.0.1:{PORT}/index.html?local'
WORKER = 'http://worker.test'
SHOTS = os.environ.get('DK_SHOTS') or ('--shots' in sys.argv and OUT)
fails = []
def check(name, ok, detail=''):
    print(('  ok   ' if ok else '  FAIL ') + name + ('' if ok else '   ' + str(detail)), flush=True)
    if not ok: fails.append(name)

files = {
    'data/trails.json': json.load(open(os.path.join(WEB, 'data', 'trails.json'), encoding='utf-8')),
    'data/pending.json': {'version': 1, 'updated': '', 'items': []},
}
state = {'fail_puts': False}

def worker(route):
    req = route.request
    cors = {'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*',
            'Access-Control-Allow-Methods': 'GET,PUT,OPTIONS'}
    js = dict(headers=cors, content_type='application/json')
    if req.method == 'OPTIONS': return route.fulfill(status=204, headers=cors)
    if '/health' in req.url:
        return route.fulfill(status=200, **js, body=json.dumps(
            {'ok': True, 'readOnly': False, 'editor': req.headers.get('x-dk-key') == 'secret'}))
    if req.method == 'GET':
        doc = files.get(req.url.split('path=')[1].replace('%2F', '/')) if 'path=' in req.url else None
        if doc is None: return route.fulfill(status=200, **js, body='{}')
        text = json.dumps(doc, ensure_ascii=False).encode() if isinstance(doc, dict) else doc
        return route.fulfill(status=200, **js, body=json.dumps(
            {'sha': str(hash(text)), 'content': base64.b64encode(text).decode()}))
    if req.method == 'PUT':
        if state['fail_puts']: return route.fulfill(status=503, **js, body=json.dumps({'error': 'אין חיבור'}))
        body = json.loads(req.post_data)
        for f in body.get('files') or [body]:
            raw = base64.b64decode(f['content'])
            files[f['path']] = json.loads(raw) if f['path'].endswith('.json') else raw
        return route.fulfill(status=200, **js, body='{"ok":true}')
    route.fulfill(status=404, headers=cors)

tmp = tempfile.mkdtemp()
def photo(colour, age=0, taken=None):
    path = os.path.join(tmp, f'{time.time_ns()}.jpg')
    im = Image.new('RGB', (900, 1200), colour)
    exif = Image.Exif()
    if taken == 'now': taken = time.strftime('%Y:%m:%d %H:%M:%S')
    if taken: exif.get_ifd(0x8769)[0x9003] = taken
    im.save(path, exif=exif)
    if age: os.utime(path, (time.time() - age,) * 2)
    return path

srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                       cwd=WEB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.8)

START = (32.4750, 34.9700)
def open_page(b, editor=False, phone=True, acc=8):
    ctx = b.new_context(viewport={'width': 390, 'height': 780} if phone else {'width': 1200, 'height': 800},
                        locale='he-IL', has_touch=phone, is_mobile=phone, permissions=['geolocation'],
                        geolocation={'latitude': START[0], 'longitude': START[1], 'accuracy': acc})
    init = f"window.DK_WORKER = '{WORKER}'; try {{ localStorage.setItem('dk.welcome.v1', 'yes');"
    if editor:
        init += "localStorage.setItem('dk.editing.v1','yes'); localStorage.setItem('dk.key.v1','secret'); localStorage.setItem('dk.name.v1','בודק');"
    ctx.add_init_script(init + " } catch (e) {}")
    ctx.route(WORKER + '/**', worker)
    ctx.route('**/data/trails.json*', lambda r: r.fulfill(status=200, content_type='application/json',
        body=json.dumps(files['data/trails.json'], ensure_ascii=False)))
    page = ctx.new_page()
    errs, dialogs = [], []
    page.on('pageerror', lambda e: errs.append(str(e)))
    page.on('dialog', lambda d: (dialogs.append(d.message), d.accept()))
    page.goto(URL); ready(page)
    return ctx, page, errs, dialogs

def ready(page):
    page.wait_for_function("typeof map !== 'undefined' && map && map.loaded()", timeout=60000)
    page.wait_for_timeout(800)

def settle(page, ms=500): page.wait_for_timeout(ms)
def shot(page, name):
    if SHOTS: page.screenshot(path=os.path.join(SHOTS, f'shot_new_{name}.png'))

def walk(ctx, page, a, b, acc=8):
    for i in range(a, b):
        ctx.set_geolocation({'latitude': START[0] + i * 0.0001, 'longitude': START[1], 'accuracy': acc})
        settle(page, 1100)

def shoot(page, *args, **kw):
    """Press the camera, and only then make the file, as a camera does."""
    n = page.evaluate("+document.getElementById('draft-shots-n').textContent")
    with page.expect_file_chooser() as fc: page.click('#draft-shoot')
    settle(page, 1200)
    fc.value.set_files(photo(*args, **kw))
    until(page, f"+document.getElementById('draft-shots-n').textContent === {n + 1}")
    settle(page, 200)

def until(page, js, ms=20000):
    """Wait for it, or give up and let the check that follows say what is wrong."""
    try: page.wait_for_function('() => ' + js, timeout=ms)
    except Exception: pass

def heading(page, words):
    until(page, f"document.querySelector('#draft-card h2') && document.querySelector('#draft-card h2').textContent.includes('{words}')"
                " && !document.getElementById('draft-sheet').hidden")

pins = "() => [...document.querySelectorAll('.photo-pin.own')].length"
try:
  with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', args=['--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist'])

    # ---- a visitor records, photographs and sends
    ctx, page, errs, dialogs = open_page(b, acc=90)
    page.click('#add'); settle(page)
    shot(page, '1_ask')
    page.click('#draft-card [data-act="walk"]'); settle(page, 800)
    check('one press starts the recording, nothing else is asked',
          page.is_visible('#draft-bar') and page.is_hidden('#draft-sheet') and page.locator('.dk-modal').count() == 0)
    check('the camera is there from the first moment', page.is_visible('#draft-shoot'))
    hit = page.evaluate("(() => { const r = document.getElementById('draft-shoot').getBoundingClientRect();"
                        " const e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);"
                        " return !!e && !!e.closest('#draft-shoot'); })()")
    check('...and nothing lies over it', hit)
    cam = page.locator('#draft-shoot input')
    check('it opens the camera, not the gallery', cam.get_attribute('capture') == 'environment')

    shoot(page, 'red')
    check('counted', page.inner_text('#draft-shots-n') == '1')
    check('not placed by a 90 m fix', page.evaluate(pins) == 0)
    walk(ctx, page, 0, 1)
    check('placed by the first good fix', page.evaluate(pins) == 1)
    walk(ctx, page, 1, 5)
    shoot(page, 'green', taken='now')
    walk(ctx, page, 5, 9)
    shoot(page, 'blue', age=86400 * 200)
    check('three photos', page.inner_text('#draft-shots-n') == '3')
    check('last summer\'s picture is not put here', page.evaluate(pins) == 2)
    shot(page, '2_walk')

    page.reload(); ready(page); settle(page, 1500)
    check('after a reload the work is offered back, photos counted',
          any('3 תמונות' in d for d in dialogs), dialogs)
    check('the photos came back', page.inner_text('#draft-shots-n') == '3' and page.evaluate(pins) == 2)
    page.evaluate("document.getElementById('draft-done').click()"); settle(page, 1500)
    check('three photos in the form, two of them placed',
          page.locator('#d-shots .sp-shot').count() == 3 and page.locator('#d-shots .sp-at').count() == 2)
    name = page.input_value('#d-name')
    check('a name is offered after the streets', len(name) > 3, name)
    check('no colour to pick on a shortcut', not page.is_visible('#d-colour'))
    check('the extras are folded', not page.is_visible('#d-note'))
    page.locator('#d-shots [data-act="unshot"]').nth(2).click(); settle(page, 200)
    check('a photo can be dropped, the name stays',
          page.locator('#d-shots .sp-shot').count() == 2 and page.input_value('#d-name') == name)
    shot(page, '3_form')
    page.click('[data-act="finish"]'); settle(page, 300)
    check('a first sender is asked for a name', 'צריך שם' in page.inner_text('#d-msg'))
    page.fill('#d-by', 'דנה')
    page.click('[data-act="finish"]'); settle(page, 300)
    check('and, once, to agree to the terms', page.is_visible('#safety-card [data-act="agree"]')
          and not files['data/pending.json']['items'])
    page.click('#safety-card [data-act="close"]'); settle(page, 200)
    check('refusing leaves the form as it was', page.input_value('#d-name') == name and page.input_value('#d-by') == 'דנה'
          and page.is_enabled('[data-act="finish"]') and not files['data/pending.json']['items'])
    page.click('[data-act="finish"]'); page.click('#safety-card [data-act="agree"]'); heading(page, 'נשלח. תודה'); settle(page, 300)
    q = files['data/pending.json']['items']
    check('one press sent it', len(q) == 1 and 'נשלח' in page.inner_text('#draft-card h2'), page.inner_text('#draft-card'))
    shot(page, '4_sent')
    it = q[0] if q else {}
    check('named, credited, with its line', it.get('name') == name and it.get('by') == 'דנה' and len(it.get('path', [])) > 5, it)
    ats = [ph.get('at') for ph in it.get('photos', [])]
    near = lambda at, i, m: at and abs(at[0] - (START[0] + i * 0.0001)) * 111000 < m and abs(at[1] - START[1]) < 1e-5
    check('each photo is where it was taken', len(ats) == 2 and near(ats[0], 0, 12) and near(ats[1], 4, 12), ats)
    left = page.evaluate("""() => new Promise((done) => { const r = indexedDB.open('derech-kitzur');
        r.onsuccess = () => { const g = r.result.transaction('drafts').objectStore('drafts').getAllKeys();
        g.onsuccess = () => done(g.result); }; })""")
    check('nothing is left on the phone', left == [], left)
    check('the camera went with the recorder', page.is_hidden('#draft-shoot') and page.locator('div.photo-pin').count() == 0)
    page.click('#draft-card .big-act[data-act="close"]')

    # ---- a second one, drawn, without reception
    page.click('#add'); page.click('#draft-card [data-act="draw"]'); settle(page, 800)
    page.mouse.click(120, 250); settle(page, 300); page.mouse.click(260, 330); settle(page, 300)
    # Set again, or the browser hands over the last walk's fix with its old time.
    ctx.set_geolocation({'latitude': START[0] + 8 * 0.0001, 'longitude': START[1], 'accuracy': 8})
    shoot(page, 'orange'); settle(page, 1200)
    check('a drawn trail takes photos too, placed by one fix', page.evaluate(pins) == 1)
    page.click('#draft-done'); settle(page, 1200)
    check('the name of the sender is remembered', page.locator('#d-by').count() == 0 and 'דנה' in page.inner_text('#d-by-line'))
    page.fill('#d-name', 'בלי קליטה')
    state['fail_puts'] = True
    page.click('[data-act="finish"]'); heading(page, 'עוד לא נשלח'); settle(page, 300)
    check('a failed send says it was kept', 'נשמר, עוד לא נשלח' in page.inner_text('#draft-card'), page.inner_text('#draft-card'))
    state['fail_puts'] = False
    page.click('#draft-card .big-act[data-act="close"]'); settle(page, 300)
    page.click('[data-draft="submit"]'); settle(page, 300)
    page.click('[data-act="send-now"]'); heading(page, 'נשלח. תודה'); settle(page, 300)
    q = files['data/pending.json']['items']
    check('and goes out later, photo and place with it',
          len(q) == 2 and q[1]['name'] == 'בלי קליטה' and len(q[1]['photos']) == 1 and near(q[1]['photos'][0].get('at'), 8, 12), q[1:])
    page.click('#draft-card .big-act[data-act="close"]')

    # ---- keep for later, and cancelling
    page.click('#add'); page.click('#draft-card [data-act="draw"]'); settle(page, 800)
    page.mouse.click(120, 250); settle(page, 300); page.mouse.click(260, 330); settle(page, 300)
    page.click('#draft-done'); settle(page, 1200)
    page.fill('#d-name', 'לאחר כך')
    page.click('.small-acts [data-act="save"]'); settle(page, 800)
    check('kept for later, not sent', len(files['data/pending.json']['items']) == 2
          and page.is_visible('[data-draft="submit"]'))
    page.click('[data-draft="rename"]'); settle(page, 300)
    check('fixing the words only saves', page.locator('[data-act="finish"]').count() == 0 and page.is_visible('#d-note'))
    page.fill('#d-note', 'יש מדרגות'); page.click('.big-act[data-act="save"]'); settle(page, 800)
    check('and the words are kept', 'יש מדרגות' in page.inner_text('#detail'))
    check('no page errors (visitor)', not errs, errs)
    ctx.close()

    # ---- an editor publishes from the form
    ctx, page, errs, dialogs = open_page(b, editor=True)
    page.click('#add'); page.click('#draft-card [data-act="draw"]'); settle(page, 800)
    page.mouse.click(120, 250); settle(page, 300); page.mouse.click(260, 330); settle(page, 300)
    page.click('#draft-done'); settle(page, 1200)
    page.fill('#d-name', 'של עורך'); page.click('[data-act="finish"]'); until(page, "document.getElementById('draft-sheet').hidden"); settle(page, 800)
    got = [s for s in files['data/trails.json']['segments'] if s['name'] == 'של עורך']
    check('an editor\'s trail goes straight onto the map', len(got) == 1 and page.is_hidden('#draft-sheet')
          and 'של עורך' in page.inner_text('#detail'))
    # a trip through the same form
    page.click('#back'); settle(page, 300)
    page.click('#add'); page.click('.more-fld summary'); page.click('#draft-card [data-act="trip"]'); settle(page, 800)
    page.evaluate('map.jumpTo({ center: [34.93, 32.45], zoom: 17 })'); settle(page, 1500)   # no shortcut under the taps
    page.mouse.click(60, 200); settle(page, 300); page.mouse.click(300, 420); settle(page, 300)
    page.click('#draft-done'); settle(page, 500)
    page.fill('#d-name', 'טיול בדיקה'); page.click('[data-act="finish"]'); until(page, "document.getElementById('draft-sheet').hidden"); settle(page, 800)
    check('and a trip', any(t['name'] == 'טיול בדיקה' for t in files['data/trails.json'].get('trips', [])))
    check('no page errors (editor)', not errs, errs)
    ctx.close()

    # ---- a desktop has no camera button
    ctx, page, errs, _ = open_page(b, phone=False)
    page.click('#add'); page.click('#draft-card [data-act="draw"]'); settle(page, 800)
    check('no camera button on a desktop', page.is_hidden('#draft-shoot'))
    page.mouse.click(300, 300); settle(page, 300); page.mouse.click(480, 400); settle(page, 300)
    page.click('#draft-done'); settle(page, 1200)
    check('the gallery is offered there', page.locator('#d-shots [data-pick]').count() == 1
          and page.locator('#d-shots [data-shoot]').count() == 0)
    check('no page errors (desktop)', not errs, errs)
    b.close()
finally:
    srv.terminate()
print('\n' + ('FAILED: ' + ', '.join(fails) if fails else 'all good'))
sys.exit(bool(fails))
