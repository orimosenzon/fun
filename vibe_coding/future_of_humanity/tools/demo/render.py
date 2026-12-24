#!/usr/bin/env python3
"""מצלם את סרטון ההדגמה פריים אחר פריים מתוך המשחק עצמו.
/usr/bin/python3 tools/demo/render.py [--draft]   (דורש tools/serve.py 8801, ולפני כן tools/demo/voice.py)
--draft: 5 פריימים בשנייה, תמונה מוקטנת, בלי וידאו סופי. הפלט: out/draft/*.jpg"""
import json, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright
HERE = Path(__file__).parent; OUT = HERE / 'out'; draft = '--draft' in sys.argv; FPS = 5 if draft else 30; SUB = 6 if draft else 1
INIT = """(()=>{if(window===top)return;const N=window.__native={raf:requestAnimationFrame.bind(window),setTimeout:setTimeout.bind(window),now:performance.now.bind(performance)};let virt=false,T=0,q=[],to=[],id=1;
window.requestAnimationFrame=f=>virt?(q.push(f),0):N.raf(t=>{T=t;virt?q.push(f):f(t)});window.setTimeout=(f,ms=0,...a)=>virt?(to.push([T+ms,f,a,id]),id++):N.setTimeout(f,ms,...a);performance.now=()=>virt?T:N.now();
Object.defineProperty(window,'devicePixelRatio',{get:()=>%s});let sd=7;Math.random=()=>{sd=(sd*16807)%%2147483647;return sd/2147483647};
window.__virtual=()=>{T=N.now();virt=true};window.__tick=ms=>{const n=6,d=ms/Math.max(1,Math.round(ms/34)),k=Math.round(ms/d);for(let i=0;i<k;i++){T+=d;const now=to.filter(x=>x[0]<=T);to=to.filter(x=>x[0]>T);now.forEach(x=>x[1](...x[2]));const a=q;q=[];a.forEach(f=>f(T))}}})()""" % ('1' if draft else '2')
script, dur = json.loads((HERE / 'script.json').read_text()), json.loads((OUT / 'durations.json').read_text())
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl'])
    ctx = b.new_context(viewport={'width': 1536, 'height': 864}, device_scale_factor=.5 if draft else 1.25); ctx.add_init_script(INIT); pg = ctx.new_page(); errs = []
    pg.on('pageerror', lambda e: (errs.append(str(e)), print('ERR', e))); pg.goto('http://127.0.0.1:8801/tools/demo/stage.html'); pg.wait_for_function('!!window.setup', polling=100); pg.evaluate('([a,b])=>setup(a,b)', [script, dur])
    if draft: d = OUT / 'draft'; d.mkdir(exist_ok=True); [f.unlink() for f in d.glob('*.jpg')]; ff = None
    else: ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p', str(OUT / 'raw.mp4')], stdin=subprocess.PIPE)
    n, ev, t0 = 0, [], time.time()
    while True:
        r = pg.evaluate(f'tick({1 / FPS})'); [print(f"{e[0]:7.2f}", *e[1:], flush=True) for e in r['ev'] if e[1] != 'click']; ev += r['ev']
        if draft:
            if n % 5 == 0: pg.screenshot(path=str(d / f'{n // 5:04d}.jpg'), type='jpeg', quality=70)
        else: ff.stdin.write(pg.screenshot(type='jpeg', quality=95))
        n += 1
        if n % 600 == 0: print(f'... {n} פריימים, {time.time() - t0:.0f} שנ׳', flush=True)
        if r['done'] or n > 330 * FPS: break
    print('אורך', round(n / FPS, 1), 'שגיאות', len(errs)); json.dump({'len': n / FPS, 'ev': ev}, open(OUT / ('draft.json' if draft else 'events.json'), 'w'))
    if ff: ff.stdin.close(); ff.wait()
    b.close()
