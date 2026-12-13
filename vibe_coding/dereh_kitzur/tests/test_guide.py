"""The audio guide, in a real Chrome.

    python3 tests/test_guide.py

The clips and their index are stood in for here (three places, three seconds
of silence each), so the test needs neither the bucket nor the data repo: what
is checked is the app's side. Without an index the guide is nowhere to be
seen. With one, a place that has a clip offers "האזנה" and plays it in the
bar; the bar pauses, changes language, shows the text and closes. Switched on,
the guide offers a place the walker comes near, lets go of it when they walk
on, plays by itself when asked to, and turns the places layer on when it is
off. Needs Playwright with Google Chrome (channel='chrome').
"""
import json, os, struct, subprocess, sys, time
from playwright.sync_api import sync_playwright

OUT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(OUT), 'web')
PORT = 8779

fails = []
def check(name, ok, detail=''):
    print(('  ok  ' if ok else '  FAIL') + ' ' + name + ('' if ok else '   ' + str(detail)))
    if not ok: fails.append(name)

PLACES = [p for p in json.load(open(os.path.join(WEB, 'data', 'places.json'), encoding='utf-8'))['places']
          if p.get('geo')]
A, B, C = PLACES[0], PLACES[len(PLACES) // 2], PLACES[-1]
INDEX = {'version': 1, 'updated': '2026-12-12T00:00:00Z', 'langs': {'he': {'name': 'עברית'}, 'en': {'name': 'English'}},
         'items': {p['id']: {'he': [f'{i:010x}-{i:08x}', 3.0], 'en': [f'{i:010x}-{i + 16:08x}', 3.0]}
                   for i, p in enumerate((A, B, C), 1)}}
TEXTS = {'he': {'version': 1, 'texts': {A['id']: 'התסריט של המקום הראשון.'}},
         'en': {'version': 1, 'texts': {A['id']: 'The script of the first place.'}}}

def wav(seconds=3, rate=8000):
    n = seconds * rate
    return (b'RIFF' + struct.pack('<I', 36 + n * 2) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 1, rate, rate * 2, 2, 16)
            + b'data' + struct.pack('<I', n * 2) + b'\0' * (n * 2))
WAV = wav()

READY = 'typeof map !== "undefined" && map && map.loaded() && !!Layers.byId("trails")'

srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                       cwd=WEB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
try:
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel='chrome', args=['--use-gl=angle', '--ignore-gpu-blocklist',
                                                       '--autoplay-policy=no-user-gesture-required'])

        def open_page(query, viewport, index=INDEX, at=None):
            ctx = b.new_context(viewport=viewport, permissions=['geolocation'],
                                geolocation=at or {'latitude': 32.40, 'longitude': 34.90, 'accuracy': 10})
            pg = ctx.new_page()
            errors, asked = [], []
            pg.on('pageerror', lambda e: errors.append(str(e)))
            def audio_json(route):
                if index is None: route.fulfill(status=404, body='')
                else: route.fulfill(status=200, content_type='application/json', body=json.dumps(index))
            pg.route('**/data/audio.json', audio_json)
            def texts(lang):
                return lambda route: route.fulfill(status=200, content_type='application/json',
                                                   body=json.dumps(TEXTS[lang]))
            for lang in ('he', 'en'):
                pg.route(f'**/data/audio_{lang}.json', texts(lang))
            def clip(route):
                asked.append(route.request.url)
                route.fulfill(status=200, content_type='audio/wav', body=WAV)
            pg.route('**/audio/**/*.mp3', clip)
            pg.goto(f'http://127.0.0.1:{PORT}/index.html?local{query}')
            pg.wait_for_function(READY, timeout=40000)
            pg.wait_for_timeout(1500)
            pg.evaluate('document.querySelectorAll(".sheet").forEach(s => s.hidden = true)')
            return pg, errors, asked

        near = lambda p, north=0: {'latitude': p['geo']['lat'] + north / 111320, 'longitude': p['geo']['lng'], 'accuracy': 8}

        # 1. No index: the app is as it was.
        pg, errors, asked = open_page('&layers=trails,places', {'width': 1300, 'height': 900}, index=None)
        check('without an index the button stays hidden', pg.evaluate('document.getElementById("guide-fab").hidden'))
        pg.evaluate(f'select({json.dumps(A["id"])}, false)')
        pg.wait_for_timeout(400)
        check('and a place has no listen button', pg.evaluate('!document.querySelector("#detail [data-guide]")'))
        check('no page errors without an index', not errors, errors)
        pg.context.close()

        # 2. A place with a clip, at a desk.
        pg, errors, asked = open_page('&layers=trails,places', {'width': 1300, 'height': 900})
        check('with an index the button shows', pg.evaluate('!document.getElementById("guide-fab").hidden && Guide.ready'))
        pg.evaluate(f'select({json.dumps(A["id"])}, false)')
        pg.wait_for_timeout(400)
        check('a place with a clip offers to listen', pg.evaluate('!!document.querySelector("#detail [data-guide]")'))
        hint = pg.evaluate('document.querySelector("#detail [data-guide] .hint").textContent')
        check('and says how long it is', '0:03' in hint, hint)
        pg.click('#detail [data-guide]')
        pg.wait_for_timeout(700)
        st = pg.evaluate('''({ cur: Guide.state.cur && Guide.state.cur.id, bar: !document.getElementById("guide-bar").hidden,
          fab: document.getElementById("guide-fab").hidden, name: document.getElementById("gb-name").textContent,
          sub: document.getElementById("gb-sub").textContent, lbl: document.querySelector("[data-guide-lbl]").textContent })''')
        check('pressing it plays the clip in the bar', st['cur'] == A['id'] and st['bar'] and st['fab'], st)
        check('the bar names the place', st['name'] == A['name'], st)
        check('and counts the time in Hebrew', '0:03' in st['sub'] and 'עברית' in st['sub'], st)
        check('the pane\'s button turns to pause', st['lbl'] == 'השהה', st)
        check('the Hebrew clip was asked for', any('/he/0000000001-00000001.mp3' in u for u in asked), asked)
        pg.screenshot(path=os.path.join(OUT, 'shot_guide_playing.png'))
        pg.click('#gb-play')
        pg.wait_for_timeout(300)
        check('the bar\'s button pauses', pg.evaluate('document.querySelector("#guide-bar audio") === null && Guide.state.cur !== null')
              and pg.evaluate('document.querySelector("[data-guide-lbl]").textContent') == 'האזנה')
        pg.click('#gb-text')
        pg.wait_for_timeout(500)
        txt = pg.evaluate('({ t: document.getElementById("gb-script").textContent, h: document.getElementById("gb-script").hidden, d: document.getElementById("gb-script").dir })')
        check('the text is shown on request', txt == {'t': TEXTS['he']['texts'][A['id']], 'h': False, 'd': 'rtl'}, txt)
        pg.click('#gb-lang')
        pg.wait_for_timeout(700)
        st = pg.evaluate('({ lang: Guide.state.cur.lang, sub: document.getElementById("gb-sub").textContent, t: document.getElementById("gb-script").textContent, d: document.getElementById("gb-script").dir })')
        check('the language button switches to English', st['lang'] == 'en' and 'English' in st['sub'], st)
        check('and the text follows, left to right', st['t'] == TEXTS['en']['texts'][A['id']] and st['d'] == 'ltr', st)
        check('the English clip was asked for', any('/en/0000000001-00000011.mp3' in u for u in asked), asked)
        pg.click('#gb-x')
        pg.wait_for_timeout(300)
        check('× puts the bar away and brings the button back',
              pg.evaluate('document.getElementById("guide-bar").hidden && !document.getElementById("guide-fab").hidden && Guide.state.cur === null'))
        pg.reload()
        pg.wait_for_function(READY, timeout=40000)
        pg.wait_for_timeout(1200)
        check('the chosen language is remembered', pg.evaluate('Guide.state.pref.lang') == 'en')
        check('no page errors at a desk', not errors, errors)
        pg.context.close()

        # 3. The guide, on a phone, walking up to a place.
        pg, errors, asked = open_page('&layers=trails,places', {'width': 390, 'height': 800}, at=near(A, 400))
        pg.click('#guide-fab')
        pg.wait_for_timeout(400)
        check('the button opens the guide\'s sheet', pg.evaluate('!document.getElementById("guide-sheet").hidden'))
        pg.screenshot(path=os.path.join(OUT, 'shot_guide_sheet_phone.png'))
        pg.click('[data-guide-act="power"]')
        pg.wait_for_timeout(1500)
        check('the switch turns the guide on', pg.evaluate('Guide.on'))
        rows = pg.evaluate('[...document.querySelectorAll("#guide-near .guide-row b")].map(x => x.textContent)')
        check('the sheet lists what is near, nearest first', rows[:1] == [A['name']], rows)
        check('400 m away nothing is offered', pg.evaluate('Guide.state.offer === null && Guide.state.cur === null'))
        pg.evaluate('document.querySelector("#guide-sheet [data-act=close]").click()')
        check('the button says the guide is on', pg.evaluate('document.getElementById("guide-fab-txt").textContent') == 'המדריך פעיל')
        pg.context.set_geolocation(near(A, 30))
        pg.wait_for_function('Guide.state.offer !== null', timeout=15000)
        st = pg.evaluate('''({ id: Guide.state.offer.item.id, bar: !document.getElementById("guide-bar").hidden,
          cls: document.getElementById("guide-bar").className, sub: document.getElementById("gb-sub").textContent,
          cur: Guide.state.cur, acts: document.getElementById("gb-acts").hidden })''')
        check('30 m away the place is offered', st['id'] == A['id'] and st['bar'] and 'offer' in st['cls'], st)
        check('with its distance, and not played unasked', 'ממך' in st['sub'] and st['cur'] is None and st['acts'], st)
        pg.screenshot(path=os.path.join(OUT, 'shot_guide_offer_phone.png'))
        pg.context.set_geolocation(near(A, 400))
        pg.wait_for_function('Guide.state.offer === null', timeout=15000)
        check('walking on withdraws the offer', pg.evaluate('document.getElementById("guide-bar").hidden'))
        pg.context.set_geolocation(near(A, 20))
        pg.wait_for_timeout(2500)
        check('and coming straight back does not nag', pg.evaluate('Guide.state.offer === null'))

        # Asked to play by itself, at the next place.
        pg.evaluate('Guide.state.pref.auto = true')
        pg.context.set_geolocation(near(B, 15))
        pg.wait_for_function('Guide.state.cur !== null', timeout=15000)
        st = pg.evaluate('({ id: Guide.state.cur.id, paused: document.getElementById("gb-play").getAttribute("aria-label") })')
        check('asked to, the guide plays by itself', st['id'] == B['id'] and st['paused'] == 'השהה', st)
        pg.screenshot(path=os.path.join(OUT, 'shot_guide_auto_phone.png'))
        pg.wait_for_function('Guide.state.cur === null', timeout=15000)
        heard = pg.evaluate(f'!!Guide.state.pref.heard[{json.dumps(B["id"])}]')
        check('a clip that ended is remembered as heard, and the bar steps aside', heard)
        pg.wait_for_timeout(2500)
        check('and is not offered again while standing there', pg.evaluate('Guide.state.offer === null && Guide.state.cur === null'))
        pg.click('#guide-fab')
        pg.click('[data-guide-act="power"]')
        pg.wait_for_timeout(300)
        check('the switch turns the guide off', pg.evaluate('!Guide.on'))
        check('no page errors under the guide', not errors, errors)
        pg.context.close()

        # 4. With the places layer off, the guide lights it.
        pg, errors, asked = open_page('&layers=trails', {'width': 390, 'height': 800}, at=near(C, 10))
        check('the places layer starts off', pg.evaluate('!Layers.byId(Layers.PLACES_ID).on'))
        pg.click('#guide-fab')
        pg.click('[data-guide-act="power"]')
        pg.wait_for_function('Guide.state.offer !== null', timeout=15000)
        check('switching the guide on lights the places layer', pg.evaluate('Layers.byId(Layers.PLACES_ID).on'))
        check('and says so', 'הדלקתי' in pg.evaluate('document.getElementById("guide-card").textContent'))
        check('and the place underfoot is offered', pg.evaluate('Guide.state.offer.item.id') == C['id'])
        pg.evaluate('document.querySelector("#guide-sheet [data-act=close]").click()')
        pg.click('#gb-x')
        check('waving an offer away is remembered', pg.evaluate(f'!!Guide.state.pref.heard[{json.dumps(C["id"])}] && Guide.state.offer === null'))
        check('no page errors', not errors, errors)
        pg.context.close()
        b.close()
finally:
    srv.terminate()

print('\n%d נכשלו' % len(fails) if fails else '\nהכול עבר')
sys.exit(1 if fails else 0)
