#!/usr/bin/env python3
"""The terms and the reports (web/safety.js) against the real worker, run locally.

    /usr/bin/python3 tests/test_safety.py            # DK_SHOTS=dir keeps screenshots

  * a visitor reports a trail from its page, and writes from the menu;
  * an editor, and nobody else, sees them, reaches the item and marks them handled;
  * the privacy and terms pages open and lead back, and `?report` opens the form;
  * inside the app the Google sign-in, which cannot work there, is not offered.

That sending asks for the terms once is in test_new_trail.py.
"""
import os, shutil, signal, subprocess, sys, tempfile, time, urllib.request
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PORT, WPORT = 8779, 8798
URL = f'http://127.0.0.1:{PORT}/'
WORKER = f'http://127.0.0.1:{WPORT}'
SHOTS = os.environ.get('DK_SHOTS')
fails = []


def check(name, ok, detail=''):
    print(('  ok   ' if ok else '  FAIL ') + name + ('' if ok else '   ' + str(detail)))
    if not ok:
        fails.append(name)


tmp = tempfile.mkdtemp()
cwd = os.path.join(ROOT, 'worker')
subprocess.run(['npx', 'wrangler', 'd1', 'execute', 'derech-kitzur-ask', '--local', '--persist-to', tmp,
                '--file=ask_schema.sql'], cwd=cwd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
wr = subprocess.Popen(['npx', 'wrangler', 'dev', '--local', '--persist-to', tmp, '--port', str(WPORT),
                       '--var', 'EDITOR_KEY:secret'], cwd=cwd, start_new_session=True,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                       cwd=os.path.join(ROOT, 'web'), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(60):
    try:
        urllib.request.urlopen(WORKER + '/stats', timeout=2)
        break
    except Exception:
        time.sleep(1)


def shot(page, name):
    if SHOTS:
        page.wait_for_timeout(300)
        page.screenshot(path=os.path.join(SHOTS, f'safety_{name}.png'))


def open_page(b, editor=False, app=False, query='?local'):
    ctx = b.new_context(viewport={'width': 390, 'height': 780}, locale='he-IL', has_touch=True)
    init = f"window.DK_WORKER = '{WORKER}'; try {{ localStorage.setItem('dk.welcome.v1', 'yes');"
    if editor:
        init += ("localStorage.setItem('dk.editing.v1','yes'); localStorage.setItem('dk.key.v1','secret');"
                 "localStorage.setItem('dk.name.v1','בודק');")
    init += '} catch (e) {}'
    if app:
        init += "window.Capacitor = { isNativePlatform: () => true, getPlatform: () => 'android', Plugins: {} };"
    ctx.add_init_script(init)
    page = ctx.new_page()
    errs = []
    page.on('pageerror', lambda e: errs.append(str(e)))
    page.goto(URL + 'index.html' + query)
    page.wait_for_function("typeof map !== 'undefined' && map && map.loaded()", timeout=60000)
    page.wait_for_timeout(1000)
    return ctx, page, errs


try:
    with sync_playwright() as p:
        b = p.chromium.launch(channel='chrome', args=['--use-gl=angle', '--use-angle=gl'])
        ctx, page, errs = open_page(b)
        trail = page.evaluate("(() => { const s = Layers.byId('trails').segments[0]; select(s.id, true); return { id: s.id, name: s.name }; })()")
        page.wait_for_timeout(600)
        page.click('.report-link')
        check('the report names the trail', trail['name'] in page.inner_text('#safety-card'))
        shot(page, 'report')
        page.click('[data-act="send-report"]')
        check('a kind is asked for', 'בחר קודם' in page.inner_text('#sf-msg'))
        page.click('text=פוגע בפרטיות')
        page.fill('#sf-text', 'רואים לוחית רישוי')
        page.fill('#sf-contact', 'dana@example.com')
        page.click('[data-act="send-report"]')
        page.wait_for_selector('#safety-card h2:has-text("תודה")')
        page.click('#safety-card .big-act')
        page.click('#menu-btn')
        check('a visitor is not shown the editors\' list', page.is_hidden('#reports-btn'))
        shot(page, 'menu')
        page.click('#report-btn')
        page.click('text=בקשה למחוק')
        page.click('[data-act="send-report"]')
        check('from the menu, words are needed', 'במה מדובר' in page.inner_text('#sf-msg'))
        page.fill('#sf-text', '<b>למחוק</b> את השביל שלי')
        page.click('[data-act="send-report"]')
        page.wait_for_selector('#safety-card h2:has-text("תודה")')
        page.keyboard.press('Escape')
        check('Escape closes it', page.is_hidden('#safety-sheet'))
        page.evaluate("window.asked = Safety.ask(); void 0")
        shot(page, 'consent')
        page.keyboard.press('Escape')
        check('closing the terms is a no', page.evaluate("window.asked") is False)
        page.evaluate("window.asked = Safety.ask(); void 0")
        page.click('[data-act="agree"]')
        check('agreeing is a yes, and is not asked again', page.evaluate("window.asked") is True
              and page.evaluate("Safety.ask()") is True and page.is_hidden('#safety-sheet'))
        check('no page errors (visitor)', not errs, errs)
        ctx.close()

        ctx, page, errs = open_page(b, editor=True)
        page.wait_for_function("document.getElementById('reports-n').textContent === '2'", timeout=15000)
        page.click('#menu-btn')
        page.click('#reports-btn')
        text = page.inner_text('#safety-card')
        check('an editor sees both, with the contact', 'dana@example.com' in text and 'רואים לוחית' in text)
        check('and what was typed stays text', '<b>למחוק</b>' in text)
        shot(page, 'inbox')
        page.click('[data-act="goto"]')
        page.wait_for_timeout(600)
        check('the name leads to the trail', page.evaluate('selectedId') == trail['id'])
        check('an editor is not offered to report', page.locator('.report-link').count() == 0)
        page.click('#menu-btn')
        page.click('#reports-btn')
        page.locator('[data-act="handled"]').first.click()
        page.wait_for_function("document.querySelectorAll('.sf-report').length === 1")
        page.locator('[data-act="handled"]').first.click()
        page.wait_for_function("document.querySelectorAll('.sf-report').length === 0")
        page.keyboard.press('Escape')
        page.click('#menu-btn')
        check('handled ones are gone, and so is the button', page.is_hidden('#reports-btn'))
        check('no page errors (editor)', not errs, errs)
        ctx.close()

        ctx, page, errs = open_page(b, app=True, query='?local&report')
        check('?report opens the form', page.is_visible('#sf-text'))
        page.keyboard.press('Escape')
        page.evaluate('editorSheet()')
        check('no Google button inside the app, the password is there',
              page.locator('[data-act="google"]').count() == 0 and page.is_visible('#ed-key'))
        page.evaluate("document.getElementById('editor-sheet').hidden = true")
        check('Falkor is not in the app', 'falkor' not in page.evaluate('Explore.PICKS.map((p) => p.id)')
              and 'פאלקור' not in page.inner_html('#craft-tiles')
              and page.evaluate("(Explore.setCraft('falkor'), Explore.getCraft())") == 'balloon')
        page.evaluate("localStorage.setItem('dk.fly.craft', 'falkor')")
        check('no page errors (app)', not errs, errs)

        page.goto(URL + 'index.html?local')
        page.wait_for_function("typeof Explore !== 'undefined'")
        check('nor when an older version of the app remembered him', page.evaluate('Explore.getCraft()') == 'balloon')

        for name in ('privacy', 'terms'):
            page.goto(URL + name + '.html')
            shot(page, name)
            wide = page.evaluate('document.documentElement.scrollWidth - innerWidth')
            check(f'{name}: fits the phone', wide <= 0, wide)
            check(f'{name}: both languages, and a way back', page.locator('#en h1').count() == 1
                  and page.locator('nav a[href="index.html"]').count() == 1)
        b.close()
finally:
    srv.terminate()
    os.killpg(wr.pid, signal.SIGTERM)
    shutil.rmtree(tmp, ignore_errors=True)

print('\nALL OK' if not fails else f'\n{len(fails)} FAILED: ' + ', '.join(fails))
sys.exit(1 if fails else 0)
