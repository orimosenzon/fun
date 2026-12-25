"""Films the live app at phone size, state by state, into out/shots/*.png + out/shots.json (where each button was).
/usr/bin/python3 capture.py
The app is the real one. Only the worker's replies for a signed-in editor are stood in for (route below), with the real
answers from answers.json, so that no real account or conversation is used. Google's window is the real one."""
import json, pathlib
from datetime import datetime, timedelta, timezone
from playwright.sync_api import sync_playwright
HERE = pathlib.Path(__file__).parent; OUT = HERE / 'out/shots'; OUT.mkdir(parents=True, exist_ok=True)
for f in OUT.glob('*.png'): f.unlink()
URL = 'https://orimosenzon.github.io/fun/vibe_coding/dereh_kitzur/web/index.html'; W = 'https://derech-kitzur.orimosenzon.workers.dev'
QA = json.loads((HERE / 'answers.json').read_text()); TOKEN = 's.' + 'd' * 64; USER = {'email': 'demo', 'name': 'יואב', 'role': 'editor'}
UA = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.5 Mobile/15E148 Safari/604.1'
thread, pos, posted = [], {}, []
now = lambda: datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
def worker(route, req):
    p = req.url[len(W):].split('?')[0]; signed = req.headers.get('x-dk-key') == TOKEN
    ok = lambda b: route.fulfill(status=200, content_type='application/json', headers={'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*', 'Access-Control-Allow-Methods': '*'}, body=json.dumps(b))
    if req.method == 'OPTIONS': return ok({})
    if p in ('/diary', '/stat'): return ok({'ok': True})
    if p == '/health': return ok({'ok': True, 'readOnly': False, 'editor': signed})
    if p == '/me': return ok({'user': USER})
    if p == '/ask' and req.method == 'GET': return ok({'messages': thread})
    if p == '/ask': m = {'id': f'v{len(thread)}', 'text': req.post_data_json['text'], 'has_image': False, 'created': now(), 'status': 'new', 'reply': None, 'replied': None}; thread.append(m); return ok({'message': m})
    if req.method == 'GET': return route.continue_()
    posted.append(req.method + ' ' + p); return route.abort()
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl'])
    ctx = b.new_context(viewport={'width': 390, 'height': 720}, device_scale_factor=2, is_mobile=True, has_touch=True, user_agent=UA, locale='he-IL', timezone_id='Asia/Jerusalem')
    ctx.route(W + '/**', worker); pg = ctx.new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
    def shot(n, page=None): (page or pg).screenshot(path=str(OUT / f'{n}.png'), animations='disabled', caret='hide')
    def at(n, sel): r = pg.locator(sel).first.bounding_box(); pos[n] = [r['x'] + r['width'] / 2, r['y'] + r['height'] / 2, r['width'], r['height']]
    pg.goto(URL); pg.wait_for_function("typeof Ask !== 'undefined'"); pg.wait_for_timeout(7000)
    pg.evaluate("document.querySelectorAll('.sheet').forEach(s => s.hidden = true)"); pg.wait_for_timeout(500); shot('map'); at('menu', '#menu-btn')
    pg.tap('#menu-btn'); pg.wait_for_timeout(500); shot('menu'); at('editor', '#editor-btn')
    pg.tap('#editor-btn'); pg.wait_for_timeout(3000); shot('editor'); at('google', '[data-act="google"]')
    with pg.expect_popup() as pop: pg.tap('[data-act="google"]')
    g = pop.value; g.wait_for_load_state(); g.set_viewport_size({'width': 390, 'height': 720}); g.wait_for_timeout(4000); print('google', g.url[:60], g.viewport_size); shot('google', g); g.close()
    pg.evaluate("""async ([t, u]) => { localStorage.setItem('dk.google.v1', JSON.stringify({token: t, ...u})); await Store.enable('יואב', t); await Ask.check(); document.getElementById('editor-sheet').hidden = true; editorChanged(); }""", [TOKEN, USER])
    pg.wait_for_timeout(3000); shot('map2')
    pg.tap('#menu-btn'); pg.wait_for_timeout(500); shot('menu2'); at('chat', '#ask-btn')
    pg.tap('#ask-btn'); pg.wait_for_timeout(1200); shot('chat0'); at('text', '#ask-text'); at('send', '[data-act="send"]'); at('attach', '.ask-attach')
    for i, qa in enumerate(QA):
        q = qa['q']; n = 0
        for k in list(range(2, len(q), 2)) + [len(q)]: pg.fill('#ask-text', q[:k]); shot(f'type{i}_{n:03d}'); n += 1
        at(f'send{i}', '[data-act="send"]'); pg.evaluate("document.activeElement.blur()"); pg.tap('[data-act="send"]'); pg.wait_for_timeout(700); shot(f'sent{i}')
        thread[-1]['status'] = 'working'; pg.wait_for_timeout(5600); shot(f'work{i}')
        thread[-1].update(status='done', reply=qa['a'], replied=now()); pg.wait_for_timeout(5600)
        r = pg.evaluate("""i => { const t = document.getElementById('ask-thread'), m = t.querySelectorAll('.ask-me')[i]; return {end: t.scrollTop, max: t.scrollHeight - t.clientHeight, h: t.clientHeight, q: m.offsetTop - t.offsetTop - 4} }""", i); print(i, r); shot(f'done{i}')
        s0, s1 = max(0, min(r['q'], r['max'])), r['max']; steps = max(1, round((s1 - s0) / 6))
        for k in range(steps + 1): pg.evaluate("y => document.getElementById('ask-thread').scrollTop = y", s0 + (s1 - s0) * k / steps); shot(f'read{i}_{k:03d}')
        at(f'text{i}', '#ask-text'); at(f'attach{i}', '.ask-attach')
    b.close()
json.dump(pos, open(HERE / 'out/shots.json', 'w')); print('שגיאות', errs, 'כתיבות שנחסמו', posted, 'תמונות', len(list(OUT.glob('*.png'))))
