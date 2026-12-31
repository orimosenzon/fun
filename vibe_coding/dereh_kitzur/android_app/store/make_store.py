#!/usr/bin/env python3
"""The pictures for the Google Play listing: icon, feature graphic and phone
screenshots, taken from the app itself with the live trails.

    /usr/bin/python3 android_app/store/make_store.py     # needs Playwright + Chrome

Play wants: icon 512x512, feature graphic 1024x500, screenshots no longer than
twice their width. A phone's own screenshot is longer than that, so each is set
on a card with a line saying what it shows.
"""
import base64, io, pathlib, subprocess, sys, time

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WEB = ROOT / 'web'
PORT = 8783
PHOTO = '72b4d97bc41f5e'          # the jacaranda path, as on the link preview

SHIM = """
try { localStorage.setItem('dk.welcome.v1', 'yes'); localStorage.setItem('dk.terms.v1', 'yes'); } catch (e) {}
window.__fix = null;
window.Capacitor = { isNativePlatform: () => true, getPlatform: () => 'android', Plugins: {
  BackgroundGeolocation: {
    checkPermissions: async () => ({ location: 'granted' }),
    requestPermissions: async () => ({ location: 'granted' }),
    addWatcher: async (o, cb) => { window.__fix = cb; return 'w'; }, removeWatcher: async () => {} },
  App: { addListener: () => ({ remove() {} }), minimizeApp: () => {} } } };
"""

CARD = """<!DOCTYPE html><html dir="rtl"><style>
  body { margin: 0; width: 1080px; height: 1920px; background: #1b5e20; overflow: hidden;
         font-family: Rubik, Heebo, "Noto Sans Hebrew", Arial, sans-serif; color: #fff; text-align: center; }
  h1 { margin: 0; height: 330px; display: flex; align-items: center; justify-content: center;
       padding: 0 70px; font-size: 68px; line-height: 1.2; font-weight: 700; text-wrap: balance; }
  img { width: 900px; border-radius: 48px 48px 0 0; border: 10px solid #0e3a12; border-bottom: 0; }
</style><h1>%s</h1><img src="%s"></html>"""

FEATURE = """<!DOCTYPE html><html dir="rtl"><style>
  body { margin: 0; width: 1024px; height: 500px; overflow: hidden; color: #fff;
         font-family: Rubik, Heebo, "Noto Sans Hebrew", Arial, sans-serif;
         background: linear-gradient(to left, rgba(8,28,12,.86) 12%%, rgba(8,28,12,.35) 60%%, transparent), url(%s) center 45%% / cover; }
  div { position: absolute; right: 70px; top: 50%%; transform: translateY(-50%%); }
  h1 { margin: 0; font-size: 100px; line-height: 1.1; font-weight: 800; }
  p { margin: 16px 0 0; font-size: 34px; line-height: 1.35; }
</style><div><h1>דרך קיצור</h1><p>השבילים של פרדס חנה-כרכור,<br>כמו שתושבים הולכים בהם</p></div></html>"""

data = lambda raw, kind: f'data:image/{kind};base64,' + base64.b64encode(raw).decode()


def overview(page):
    page.evaluate("map.jumpTo({ center: [34.976, 32.474], zoom: 13.6 })")


def trail(page):
    page.evaluate("""() => { const all = Layers.byId('trails').segments.filter((s) => (s.photos || []).length > 2 && s.note);
        select(all[0].id, true); }""")


def walk(page):
    page.click('#add')
    page.click('#draft-card [data-act="walk"]')
    page.wait_for_function('() => !!window.__fix')
    # Along a mapped trail, so that the line lies where people do walk.
    page.evaluate("""async () => {
        const s = Layers.byId('trails').segments.filter((x) => x.path && x.length > 250 && x.length < 700)
          .sort((a, c) => c.path.length - a.path.length)[0];
        const p = s.path; let t = Date.now() - 300000;
        for (let i = 0; i < p.length * 0.8; i++) {
          window.__fix({ latitude: p[i][0], longitude: p[i][1], accuracy: 5, time: t += 4000 });
          await new Promise((r) => setTimeout(r, 30));
        }
        await new Promise((r) => setTimeout(r, 900));
        const b = new maplibregl.LngLatBounds(); p.forEach(([la, ln]) => b.extend([ln, la]));
        map.fitBounds(b, { padding: { top: 120, bottom: 330, left: 80, right: 60 }, duration: 0 }); }""")


def add(page):
    page.click('#add')


def layers(page):
    page.evaluate('Layers.openSheet()')


SHOTS = [
    ('1-map', 'כל קיצורי הדרך של המושבה במפה אחת', overview),
    ('2-trail', 'תמונות מהשטח וניווט ברגל לכל שביל', trail),
    ('3-record', 'הולכים, והשביל מצטייר. גם כשהמסך כבוי', walk),
    ('4-add', 'מוסיפים שביל, מפגע או מקום יפה, בלי הרשמה', add),
    ('5-layers', 'שמורות, מקומות, עצים ותוכניות בנייה', layers),
]


def main():
    only = sys.argv[1:]
    icon = Image.open(HERE.parent / 'icon-app.png').convert('RGB').resize((512, 512), Image.LANCZOS)
    icon.convert('RGBA').save(HERE / 'icon-512.png')          # Play asks for 32 bits
    srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                           cwd=WEB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(channel='chrome', args=['--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist'])
            card = b.new_page(viewport={'width': 1080, 'height': 1920})
            for name, words, scene in SHOTS:
                if only and name not in only:
                    continue
                ctx = b.new_context(viewport={'width': 390, 'height': 700}, device_scale_factor=3, locale='he-IL',
                                    has_touch=True, is_mobile=True, permissions=['geolocation'],
                                    geolocation={'latitude': 32.4781, 'longitude': 34.9672, 'accuracy': 6})
                ctx.add_init_script(SHIM)
                page = ctx.new_page()
                page.goto(f'http://127.0.0.1:{PORT}/index.html')
                page.wait_for_function("typeof map !== 'undefined' && map && map.loaded()", timeout=60000)
                page.wait_for_timeout(1500)
                scene(page)
                page.wait_for_timeout(5000)
                raw = page.screenshot(type='png')
                ctx.close()
                card.set_content(CARD % (words, data(raw, 'png')))
                card.evaluate('document.fonts.ready')
                card.wait_for_timeout(300)
                Image.open(io.BytesIO(card.screenshot())).convert('RGB').save(HERE / f'phone-{name}.png', optimize=True)
                print(name)
            card.set_viewport_size({'width': 1024, 'height': 500})
            card.set_content(FEATURE % data((WEB / 'img' / f'{PHOTO}.webp').read_bytes(), 'webp'))
            card.wait_for_timeout(500)
            Image.open(io.BytesIO(card.screenshot())).convert('RGB').save(HERE / 'feature-1024x500.png', optimize=True)
            b.close()
    finally:
        srv.terminate()


main()
