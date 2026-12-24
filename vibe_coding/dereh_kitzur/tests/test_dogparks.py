"""The dog parks layer, in a real Chrome.

    python3 tests/test_dogparks.py

Checks what build_dogparks.py wrote and that the app shows it: the layer is
off on a first visit and sits under "מקומות" in the layer sheet, a link turns
it on and the map then draws every park, a park the wiki describes opens with
that description and one it does not says so, and the search finds a park by
its name. Needs Playwright with Google Chrome (channel='chrome').
"""
import json, os, subprocess, sys, time
from playwright.sync_api import sync_playwright

OUT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(OUT), 'web')
PORT = 8776

fails = []
def check(name, ok, detail=''):
    print(('  ok  ' if ok else '  FAIL') + ' ' + name + ('' if ok else '   ' + str(detail)))
    if not ok: fails.append(name)

DOC = json.load(open(os.path.join(WEB, 'data', 'dogparks.json'), encoding='utf-8'))
PARKS = DOC['places']

# The file itself, before any browser.
check('the builder found the parks', len(PARKS) >= 10, len(PARKS))
check('every park has a pin inside the moshava',
      all(32.44 < p['geo']['lat'] < 32.50 and 34.93 < p['geo']['lng'] < 35.01 for p in PARKS))
check('every park has a name of its own',
      len({p['name'] for p in PARKS}) == len(PARKS) and all(len(p['name']) > len('גינת כלבים ') for p in PARKS))
check('every park says something and links somewhere',
      all(p['note'] and p['url'].startswith('https://pardespedia.info/wiki/') for p in PARKS))
check('no wiki markup leaked into a description',
      not any(mark in p['note'] for p in PARKS for mark in ('[[', ']]', '{{', '}}', "''", '<ref', '==')),
      [p['note'] for p in PARKS if '[[' in p['note'] or '{{' in p['note']])
told = [p for p in PARKS if 'עוד אין עליה פרטים' not in p['note'] and 'בלי לתאר' not in p['note']]
bare = [p for p in PARKS if 'עוד אין עליה פרטים' in p['note']]
check('some parks carry the wiki\'s description', len(told) >= 3, len(told))
check('the count in the file matches', DOC['stats']['described'] == len(told), (DOC['stats'], len(told)))

READY = 'typeof map !== "undefined" && map && map.loaded() && !!Layers.byId("trails")'

srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                       cwd=WEB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
try:
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel='chrome', args=['--use-gl=angle', '--ignore-gpu-blocklist'])

        def open_page(query, viewport):
            pg = b.new_context(viewport=viewport).new_page()
            errors = []
            pg.on('pageerror', lambda e: errors.append(str(e)))
            pg.goto(f'http://127.0.0.1:{PORT}/index.html{query}')
            pg.wait_for_function(READY, timeout=40000)
            pg.wait_for_timeout(1500)
            pg.evaluate('document.querySelectorAll(".sheet").forEach(s => s.hidden = true)')
            return pg, errors

        # A first visit: the layer exists, and is off.
        pg, errors = open_page('', {'width': 1300, 'height': 900})
        layer = pg.evaluate('''(() => { const l = Layers.byId(Layers.DOGS_ID);
          return l && { on: l.on, n: l.waypoints.length, cat: l.category, kind: l.kind, name: l.name }; })()''')
        check('the layer is registered', bool(layer), layer)
        check('it holds every park in the file', layer and layer['n'] == len(PARKS), layer)
        check('it is off on a first visit', layer and layer['on'] is False, layer)
        check('it is one of the places layers', layer and layer['cat'] == 'places' and layer['kind'] == 'places', layer)
        pg.evaluate('Layers.openSheet()')
        pg.wait_for_timeout(500)
        sheet = pg.evaluate('''(() => { const s = [...document.querySelectorAll('.lay-cat')]
          .find(c => c.textContent.includes('גינות כלבים')); return s ? s.querySelector('h3, .cat-head, button').textContent : null; })()''')
        check('the layer sheet lists it under עצים וגינות', sheet is not None and 'עצים וגינות' in sheet, sheet)
        check('no page errors on a first visit', not errors, errors)
        pg.context.close()

        # A link that asks for it.
        pg, errors = open_page('?layers=trails,dogparks', {'width': 1300, 'height': 900})
        check('a link turns it on', pg.evaluate('Layers.byId("dogparks").on'))
        drawn = pg.evaluate('''(() => { const s = map.getSource("src-dogparks"); if (!s) return -1;
          return (s._data.geojson || s._data).features.length; })()''')
        check('the map draws every park', drawn == len(PARKS), (drawn, len(PARKS)))
        listed = pg.evaluate('''[...document.querySelectorAll('#list [data-id]')].filter(r => r.dataset.id.startsWith('dog-')).length''')
        check('the list shows them', listed == len(PARKS), (listed, len(PARKS)))

        one = told[0]
        pg.evaluate(f'select("{one["id"]}", false)')
        pg.wait_for_timeout(600)
        detail = pg.inner_text('#detail')
        check('a described park opens with the wiki\'s words', one['note'][:40] in detail, detail[:300])
        check('and says where it is', one.get('address', '') in detail, detail[:300])
        check('and whose pin it is', 'המועצה' in detail, detail[:400])
        links = pg.evaluate('[...document.querySelectorAll("#detail a")].map(a => a.href)')
        check('it links to its article', any(l == one['url'] for l in links), links[:6])
        check('and to the council\'s map', any('google.com/maps/d/' in l for l in links), links[:6])
        pg.screenshot(path=os.path.join(OUT, 'shot_dogparks.png'))

        if bare:
            pg.evaluate(f'select("{bare[0]["id"]}", false)')
            pg.wait_for_timeout(500)
            check('a park nobody described says so', 'עוד אין עליה פרטים' in pg.inner_text('#detail'))
        check('no page errors with the layer on', not errors, errors)
        pg.context.close()

        # On a phone, and through the search.
        pg, errors = open_page('?layers=trails,dogparks', {'width': 390, 'height': 780})
        box = pg.query_selector('#search')
        if box:
            box.fill('גינת כלבים')
            pg.wait_for_timeout(700)
            found = pg.evaluate('''[...document.querySelectorAll('#list [data-id]')].filter(r => r.dataset.id.startsWith('dog-')).length''')
            check('the search finds the parks by name', found == len(PARKS), (found, len(PARKS)))
        else:
            check('the search box is there', False)
        pg.screenshot(path=os.path.join(OUT, 'shot_dogparks_phone.png'))
        check('no page errors on a phone', not errors, errors)
        pg.context.close()
        b.close()
finally:
    srv.terminate()

print('\nall passed' if not fails else f'\n{len(fails)} FAILED: ' + ', '.join(fails))
sys.exit(1 if fails else 0)
