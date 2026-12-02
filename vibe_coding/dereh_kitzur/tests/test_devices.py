"""The app on different phones: does a camera, a status bar or a home
indicator sit on top of anything, and does anything fall off a narrow screen.

Written 1/12/2026, after a friend of Ori's could not see part of the interface
on his phone because the camera at the top was in the way.

Each device is a viewport plus the safe-area insets its browser reports
(CDP Emulation.setSafeAreaInsetsOverride), so env(safe-area-inset-*) answers
as it would there. For every screen of the app the test then looks for
buttons, fields and text that lie in the unsafe bands, and for anything that
sticks out past the sides of the screen.

    python3 tests/test_devices.py            checks only
    python3 tests/test_devices.py --shots    also one sheet of screenshots per
                                             screen, in tests/devices/, with
                                             the camera and bars drawn in

Needs Playwright with Google Chrome, and Pillow for the sheets.
"""
import os, subprocess, sys, time
from playwright.sync_api import sync_playwright

OUT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(OUT), 'web')
PORT = 8817
SHOTS = '--shots' in sys.argv
ONLY = [a for a in sys.argv[1:] if not a.startswith('--')]
SHOT_DIR = os.path.join(OUT, 'devices')
fails = []

# name, width, height, insets (top, right, bottom, left), what is cut out.
# "full" rows are the page given the whole screen: the Android app (always),
# and an iPhone when the page is under the status bar. "browser" rows are the
# page inside a browser's own bars, where nothing is cut out of it.
DEVICES = [
    ('iphone-se-browser',      375, 553, (0, 0, 0, 0),    None),
    ('iphone16-browser',       393, 659, (0, 0, 0, 0),    None),
    ('iphone16pro-full',       402, 874, (62, 0, 34, 0),  'island'),
    ('iphone13mini-full',      375, 812, (50, 0, 34, 0),  'notch'),
    ('iphone16pro-landscape',  874, 402, (0, 62, 21, 62), 'island-side'),
    ('pixel8-browser',         412, 785, (0, 0, 0, 0),    None),
    ('pixel8-app',             412, 915, (52, 0, 24, 0),  'hole'),
    ('galaxy-s24-app',         360, 780, (36, 0, 48, 0),  'hole'),
    ('galaxy-fold-app',        344, 882, (40, 0, 24, 0),  'hole'),
    ('small-android-browser',  320, 568, (0, 0, 0, 0),    None),
    ('pixel8-app-landscape',   915, 412, (24, 0, 24, 52), 'hole-side'),
]

FIND = r'''(ins) => {
  const [T, R, B, L] = ins, W = innerWidth, H = innerHeight, out = [];
  const name = (n) => (n.id ? '#' + n.id : n.tagName.toLowerCase() +
      (n.className && typeof n.className === 'string' ? '.' + n.className.trim().split(/\s+/).join('.') : '')) +
      ' "' + (n.getAttribute('aria-label') || n.textContent || '').trim().slice(0, 24) + '"';
  const sel = 'button,a[href],input,select,textarea,[role=button],[role=switch],h1,h2,h3,p,strong,label,li,summary';
  for (const n of document.querySelectorAll(sel)) {
    if (!n.checkVisibility || !n.checkVisibility({checkOpacity: true, checkVisibilityCSS: true})) continue;
    if (n.closest('.maplibregl-ctrl-attrib, .maplibregl-marker')) continue;
    // a block of text is where its words are, not where its padding reaches
    let r = n.getBoundingClientRect();
    if (/^(P|LI|STRONG|LABEL|H1|H2|H3)$/.test(n.tagName)) {
      const g = document.createRange(); g.selectNodeContents(n); r = g.getBoundingClientRect();
    }
    if (r.width < 2 || r.height < 2) continue;
    // what of it is really on top at that spot, and not under a sheet
    const seen = (x, y) => { const e = document.elementFromPoint(x, y); return e && (n === e || n.contains(e)); };
    const bands = [];
    if (T && r.top < T - 2 && r.bottom > 0)  bands.push(['top',    (Math.max(r.left, 0) + Math.min(r.right, W)) / 2, Math.max(r.top + 1, 1)]);
    if (B && r.bottom > H - B + 2 && r.top < H) bands.push(['bottom', (Math.max(r.left, 0) + Math.min(r.right, W)) / 2, Math.min(r.bottom - 1, H - 1)]);
    if (L && r.left < L - 2 && r.right > 0)  bands.push(['left',   Math.max(r.left + 1, 1), (Math.max(r.top, 0) + Math.min(r.bottom, H)) / 2]);
    if (R && r.right > W - R + 2 && r.left < W) bands.push(['right',  Math.min(r.right - 1, W - 1), (Math.max(r.top, 0) + Math.min(r.bottom, H)) / 2]);
    // what scrolls is not hidden by a band: the next row comes up from under it
    let sc = n.parentElement, scrolls = false;
    while (sc && sc !== document.body) {
      const s = getComputedStyle(sc);
      if (/auto|scroll/.test(s.overflowY) && sc.scrollHeight > sc.clientHeight + 4) { scrolls = true; break; }
      sc = sc.parentElement;
    }
    for (const [band, x, y] of bands) {
      if (!seen(x, y)) continue;
      if (band === 'bottom' && scrolls) continue;
      // text blocks only count when they have text of their own
      if (/^(P|LI|STRONG|LABEL|H1|H2|H3)$/.test(n.tagName) && !n.textContent.trim()) continue;
      out.push(band + ': ' + name(n) + ' [' + [r.left, r.top, r.right, r.bottom].map(Math.round) + ']');
    }
    // off the side of the screen, and not inside something that scrolls sideways
    if ((r.right > W + 2 || r.left < -2) && r.bottom > 0 && r.top < H) {
      let p = n.parentElement, scrolls = false;
      while (p && p !== document.body) {
        const s = getComputedStyle(p);
        if (/auto|scroll|hidden/.test(s.overflowX)) { scrolls = true; break; }
        p = p.parentElement;
      }
      const cx = Math.min(Math.max((r.left + r.right) / 2, 1), W - 1), cy = Math.min(Math.max((r.top + r.bottom) / 2, 1), H - 1);
      if (!scrolls && seen(cx, cy)) out.push('off-screen: ' + name(n) + ' [' + [r.left, r.right].map(Math.round) + ' of ' + W + ']');
    }
  }
  return [...new Set(out)];
}'''

BEZEL = r'''([ins, cut]) => {
  const [T, R, B, L] = ins, d = document.createElement('div');
  d.id = 'dk-bezel';
  d.style.cssText = 'position:fixed;inset:0;z-index:2147483647;pointer-events:none;direction:ltr';
  const band = (css) => `<div style="position:absolute;background:repeating-linear-gradient(45deg,rgba(255,0,60,.22) 0 6px,rgba(255,0,60,.08) 6px 12px);${css}"></div>`;
  let h = '';
  if (T) h += band(`top:0;left:0;right:0;height:${T}px`);
  if (B) h += band(`bottom:0;left:0;right:0;height:${B}px`);
  if (L) h += band(`top:0;bottom:0;left:0;width:${L}px`);
  if (R) h += band(`top:0;bottom:0;right:0;width:${R}px`);
  const blk = (css) => `<div style="position:absolute;background:#000;${css}"></div>`;
  if (cut === 'island') h += blk(`top:11px;left:50%;width:126px;height:37px;margin-left:-63px;border-radius:19px`);
  if (cut === 'notch') h += blk(`top:0;left:50%;width:160px;height:32px;margin-left:-80px;border-radius:0 0 20px 20px`);
  if (cut === 'hole') h += blk(`top:${Math.round(T / 2 - 11)}px;left:50%;width:22px;height:22px;margin-left:-11px;border-radius:50%`);
  if (cut === 'island-side') h += blk(`left:11px;top:50%;height:126px;width:37px;margin-top:-63px;border-radius:19px`);
  if (cut === 'hole-side') h += blk(`left:${Math.round(L / 2 - 11)}px;top:50%;width:22px;height:22px;margin-top:-11px;border-radius:50%`);
  if (B) h += blk(`bottom:8px;left:50%;width:134px;height:5px;margin-left:-67px;border-radius:3px;opacity:.75`);
  if (T && cut !== 'notch') h += `<div style="position:absolute;top:${Math.round(T / 2 - 8)}px;left:22px;font:600 14px system-ui;color:#000">9:41</div>`;
  d.innerHTML = h;
  document.body.appendChild(d);
}'''


def click(pg, sel, wait=700):
    pg.locator(sel).first.click(timeout=4000)
    pg.wait_for_timeout(wait)


def close_all(pg):
    """Back to the bare map and list, whatever was open."""
    pg.evaluate('''() => {
      for (const s of document.querySelectorAll('.sheet, #lightbox, #menu, #view-pop, #craft-pop')) s.hidden = true;
    }''')
    for _ in range(3):
        pg.keyboard.press('Escape')
        pg.wait_for_timeout(150)


def pull_up(pg):
    """The panel as high as a drag of the grip will take it (wireGrip: 90%)."""
    pg.evaluate('() => document.documentElement.style.setProperty("--panel-h", innerHeight * 0.9 + "px")')
    pg.wait_for_timeout(700)


# name, how to get there. Each starts from the bare map.
def s_map(pg): pass
def s_welcome(pg): pg.evaluate('() => { localStorage.removeItem("dk.welcome.v1"); welcome(); }'); pg.wait_for_timeout(500)
def s_menu(pg): click(pg, '#menu-btn')
def s_layers(pg): click(pg, '#layers')
def s_view(pg): click(pg, '#basemap')
def s_craft(pg): click(pg, '#craft')
def s_add(pg): click(pg, '#add')
def s_hazard(pg):
    click(pg, '#add')
    pg.locator('.what-txt', has_text='מפגע').first.click(timeout=4000); pg.wait_for_timeout(900)
def s_route(pg): click(pg, '#route-ask')
def s_plan(pg): click(pg, '#plan-fab', 1500)
def s_detail(pg): click(pg, '#list li', 1500)
def s_detail_full(pg):
    click(pg, '#list li', 1200)
    pull_up(pg)
def s_photo(pg):
    click(pg, '#list li', 1500)
    pg.evaluate('() => { const i = document.querySelector("#detail img"); i && i.click(); }'); pg.wait_for_timeout(1200)
def s_list_full(pg): pull_up(pg)
def s_list_low(pg):
    pg.evaluate('() => collapsePanel()'); pg.wait_for_timeout(700)
def s_editor(pg): click(pg, '#menu-btn'); click(pg, '#editor-btn')
def s_share(pg): click(pg, '#menu-btn'); click(pg, '#menu-share')

STATES = [('map', s_map), ('welcome', s_welcome), ('menu', s_menu), ('layers', s_layers),
          ('view', s_view), ('craft', s_craft), ('add', s_add), ('hazard', s_hazard),
          ('route', s_route), ('plan', s_plan), ('detail', s_detail), ('detail-full', s_detail_full),
          ('photo', s_photo), ('list-full', s_list_full), ('list-low', s_list_low), ('editor', s_editor), ('share', s_share)]

srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '--bind', '127.0.0.1'],
                       cwd=WEB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.8)
shots = {}
try:
    with sync_playwright() as p:
        b = p.chromium.launch(channel='chrome', args=['--use-gl=angle', '--use-angle=gl'])
        for dev, w, h, ins, cut in DEVICES:
            if ONLY and not any(o in dev for o in ONLY): continue
            print(f'\n{dev}  {w}x{h}  insets {ins}')
            ctx = b.new_context(viewport={'width': w, 'height': h}, locale='he-IL', has_touch=True,
                                is_mobile=True, device_scale_factor=2,
                                geolocation={'latitude': 32.4750, 'longitude': 34.9700},
                                permissions=['geolocation'])
            ctx.add_init_script("try { localStorage.setItem('dk.welcome.v1','yes'); } catch(e){}")
            for name, go in STATES:
                # a page of its own for every screen: nothing left over from the last one
                pg = ctx.new_page()
                cdp = ctx.new_cdp_session(pg)
                t, r, bt, l = ins
                cdp.send('Emulation.setSafeAreaInsetsOverride',
                         {'insets': {'top': t, 'right': r, 'bottom': bt, 'left': l}})
                pg.goto(f'http://127.0.0.1:{PORT}/index.html?local')
                try:
                    pg.wait_for_function('() => typeof map !== "undefined" && document.querySelectorAll("#list li").length > 3', timeout=40000)
                    pg.wait_for_timeout(900)
                    go(pg)
                    found = pg.evaluate(FIND, list(ins))
                    if name == 'map':
                        # the bare map must have its whole column of buttons, on every phone
                        gone = pg.evaluate('''() => ['locate','basemap','layers','plan-fab','explore','craft','topbar']
                            .filter(id => { const n = document.getElementById(id);
                                            return !n || !n.checkVisibility({checkVisibilityCSS: true}); })''')
                        found += ['missing on the bare map: #' + g for g in gone]
                        hit = pg.evaluate('''() => { const a = document.getElementById('explore').getBoundingClientRect(),
                            b = document.getElementById('topbar').getBoundingClientRect();
                            return a.top < b.bottom && a.right > b.left && a.left < b.right; }''')
                        if hit: found.append('the flight button is in the bar on top')
                    if name == 'list-full':
                        up = pg.evaluate('''() => document.body.classList.contains('map-slim') || innerWidth >= 860''')
                        if not up: found.append('list pulled up, and the buttons did not step out')
                except Exception as e:
                    found = ['could not get there: ' + str(e).split('\n')[0][:120]]
                ok = not found
                print(('  ok   ' if ok else '  FAIL ') + name)
                for f in found: print('         ' + f)
                if not ok: fails.append(f'{dev}/{name}')
                if SHOTS:
                    os.makedirs(SHOT_DIR, exist_ok=True)
                    pg.evaluate(BEZEL, [list(ins), cut])
                    path = os.path.join(SHOT_DIR, f'_{name}__{dev}.png')
                    pg.screenshot(path=path)
                    shots.setdefault(name, []).append((dev, path))
                pg.close()
            ctx.close()
        b.close()
finally:
    srv.terminate()

if SHOTS and shots:
    from PIL import Image, ImageDraw
    for name, items in shots.items():
        ims = [(d, Image.open(pth)) for d, pth in items]
        H = 760
        ims = [(d, im.resize((max(1, round(im.width * min(H / im.height, 1.0) * (0.5 if im.width > im.height else 1))),
                              max(1, round(im.height * min(H / im.height, 1.0) * (0.5 if im.width > im.height else 1)))))) for d, im in ims]
        ims = [(d, im.resize((round(im.width * 0.5), round(im.height * 0.5))) if im.height > H else im) for d, im in ims]
        W = sum(im.width + 12 for _, im in ims) + 12
        sheet = Image.new('RGB', (W, max(im.height for _, im in ims) + 34), '#30363a')
        x, dr = 12, ImageDraw.Draw(sheet)
        for d, im in ims:
            dr.text((x, 8), d, fill='#fff')
            sheet.paste(im, (x, 28)); x += im.width + 12
        sheet.save(os.path.join(SHOT_DIR, f'{name}.png'))
        for _, pth in items: os.remove(pth)
    print('\nsheets in', SHOT_DIR)

print('\n' + ('ALL OK' if not fails else f'{len(fails)} FAILED: ' + ', '.join(fails)))
sys.exit(1 if fails else 0)
