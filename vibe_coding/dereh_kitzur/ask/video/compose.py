"""Puts the video together: /usr/bin/python3 compose.py [--stills] -> out/yoav_claude.mp4
A phone with a browser around the screenshots of capture.py, a finger that taps where the buttons really are, subtitles and the voice."""
import json, pathlib, subprocess, sys, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from playwright.sync_api import sync_playwright
HERE = pathlib.Path(__file__).parent; OUT = HERE / 'out'; SH = OUT / 'shots'; FPS, SR = 30, 48000
S = json.loads((HERE / 'script.json').read_text()); DUR = json.loads((OUT / 'durations.json').read_text()); POS = json.loads((OUT / 'shots.json').read_text())
X, Y, CY = 150, 36, 36 + 94     # the screen's corner, and where the page starts in it (2 video pixels to a CSS pixel)
# ---------- timeline
T = 0.0; view, taps, rings, caps, says, chips = [], [], [], [], [], []   # view: (time, image, fade)
def see(t, name, fade=.16): view.append((T + t, name, fade))
def tap(t, key, then=None): x, y, *_ = POS[key]; taps.append((T + t, X + 2 * x, CY + 2 * y)); then and see(t + .16, then)
def ring(t0, t1, key, box=None): rings.append((T + t0, T + t1, box or [X + 2 * (POS[key][0] - POS[key][2] / 2), CY + 2 * (POS[key][1] - POS[key][3] / 2), 2 * POS[key][2], 2 * POS[key][3]]))
def seq(t0, t1, pat, first=0):
    fs = sorted(f.stem for f in SH.glob(pat + '_*.png'))[first:]; [see(t0 + (t1 - t0) * i / max(1, len(fs) - 1), f, 0) for i, f in enumerate(fs)]
def chunks(t):
    import re; out = ['']
    for w in re.findall(r'\S+', t.replace('דרך קיצור', 'דרך_קיצור')):
        if len(out[-1]) + len(w) > 62 or (out[-1][-1:] in '.?!' and out[-1] and len(out[-1]) > 14): out.append('')
        out[-1] = (out[-1] + ' ' + w).strip()
    if len(out) > 1 and len(out[-1]) < 14 and len(out[-2]) + len(out[-1]) < 80: out[-2:] = [out[-2] + ' ' + out[-1]]
    return [k.replace('_', ' ') for k in out]
def scene(i, f, total=0, lead=.3, pad=.55):
    global T; T += lead; d = DUR[i]; says.append((T, i)); c = chunks(next(s['text'] for s in S if s['id'] == i)); n = sum(len(k) + 5 for k in c); t = T
    for k in c: e = t + d * (len(k) + 5) / n; caps.append((t, e, k)); t = e
    caps[-1] = (caps[-1][0], caps[-1][1] + .4, caps[-1][2]); f(d); T += max(d + pad, total)
see(0, 'map', 0)
def hello(d): see(3.3, 'read0_000', .35); see(d + .2, 'map', .35)
def browser(d): ring(1.3, d - .3, None, [X + 60, Y + 1688 - 128, 660, 84])
def menu(d): ring(.2, 1.7, 'menu'); tap(1.8, 'menu', 'menu'); ring(3.0, d - .1, 'editor'); tap(d + .1, 'editor', 'editor')
def google(d): ring(.3, 1.7, 'google'); tap(1.9, 'google', 'google'); ring(3.8, 6.0, None, [X + 36, CY + 456, 708, 146]); see(6.9, 'map2', .3)
def chat(d): tap(1.5, 'menu', 'menu2'); ring(2.9, d - .1, 'chat'); tap(d + .1, 'chat', 'chat0')
def ask(d): tap(.3, 'text'); seq(.7, 4.0, 'type0'); tap(4.9, 'send0', 'sent0')
def answer(d): see(.5, 'work0'); chips.append((T + 1.0, T + 3.3, 'ההמתנה קוצרה')); see(3.4, 'read0_000', .25); seq(6.2, 7.2, 'read0')
def how(d): tap(.2, 'text0'); seq(.5, 3.4, 'type1'); tap(4.0, 'send1', 'sent1'); see(4.7, 'work1'); chips.append((T + 4.7, T + 5.8, 'ההמתנה קוצרה')); see(5.8, 'read1_000', .25); seq(7.8, 10.2, 'read1')
def idea(d): tap(.1, 'text1'); seq(.3, 3.0, 'type2'); tap(3.4, 'send2', 'sent2'); see(3.9, 'work2'); chips.append((T + 3.9, T + 4.9, 'ההמתנה קוצרה')); see(4.9, 'read2_000', .25); seq(8.6, 12.6, 'read2')
def tips(d): ring(.4, 3.3, 'attach2')
def bye(d): see(0, 'END', .35)
scene('hello', hello); scene('browser', browser); scene('menu', menu); scene('google', google); scene('chat', chat); scene('ask', ask, 5.4)
scene('answer', answer); scene('how', how, 11.2); scene('idea', idea, 13.4); scene('tips', tips); scene('bye', bye, DUR['bye'] + 3.2)
END = T; view.sort(key=lambda v: v[0])
# ---------- the still parts, drawn by the browser so that Hebrew is set properly
CSS = "*{box-sizing:border-box;margin:0}body{width:1080px;height:1920px;font-family:Rubik;direction:rtl;position:relative;overflow:hidden}"
def frame(host): return f"""<style>{CSS}body{{background:radial-gradient(circle at 50% 30%,#2c7a3a,#123d1d)}}.p{{position:absolute;left:{X-14}px;top:{Y-14}px;width:808px;height:1716px;border-radius:92px;background:#0b0f0c;box-shadow:0 18px 60px #0009}}
.s{{position:absolute;left:14px;top:14px;width:780px;height:1688px;border-radius:78px;background:#fff;overflow:hidden}}.st{{height:94px;display:flex;justify-content:space-between;align-items:center;padding:8px 64px 0;font-size:31px;font-weight:600;direction:ltr}}.i{{position:absolute;left:285px;top:18px;width:210px;height:56px;border-radius:30px;background:#0b0f0c}}
.b{{position:absolute;bottom:0;left:0;right:0;height:154px;background:#f3f4f3;border-top:2px solid #d8dcd9}}.u{{position:absolute;left:60px;right:60px;top:26px;height:84px;border-radius:26px;background:#fff;box-shadow:0 2px 8px #0002;display:flex;align-items:center;justify-content:center;font-size:31px;direction:ltr;gap:12px}}.h{{position:absolute;bottom:14px;left:270px;width:240px;height:9px;border-radius:9px;background:#111}}</style>
<div class=p><div class=s><div class=st><span>13:05</span><span style="display:flex;gap:10px;align-items:center;font-size:26px">5G<svg width=52 height=26><rect x=1 y=1 width=44 height=24 rx=7 fill=none stroke=#111 stroke-width=2 /><rect x=5 y=5 width=32 height=16 rx=4 /><rect x=47 y=9 width=4 height=8 rx=2 /></svg></span></div><div class=i></div><div class=b><div class=u><svg width=24 height=28 viewBox="0 0 24 28"><rect x=2 y=12 width=20 height=15 rx=4 /><path d="M6 13V9a6 6 0 0112 0v4" fill=none stroke=#000 stroke-width=3 /></svg>{host}</div><div class=h></div></div></div></div>"""
CARD = f"""<style>{CSS}body{{background:radial-gradient(circle at 50% 30%,#2c7a3a,#123d1d);color:#fff;padding:330px 80px 0}}h1{{font-size:78px;font-weight:700;line-height:1.2;margin-bottom:70px}}.r{{display:flex;gap:34px;align-items:center;background:#ffffff1c;border-radius:36px;padding:38px 40px;margin-bottom:32px;font-size:45px;line-height:1.4}}.n{{flex:none;width:84px;height:84px;border-radius:50%;background:#f2a900;color:#123d1d;font-weight:700;font-size:48px;display:flex;align-items:center;justify-content:center}}b{{font-weight:700;color:#ffd66b}}small{{display:block;font-size:31px;opacity:.85;direction:ltr;text-align:right}}.f{{margin-top:56px;font-size:39px;opacity:.9;line-height:1.5}}</style>
<h1>איך שואלים את קלוד</h1><div class=r><div class=n>1</div><div>פותחים את דרך קיצור <b>בדפדפן</b><br>ולא באפליקציה המותקנת</div></div>
<div class=r><div class=n>2</div><div>☰ תפריט, <b>מצב עריכה</b>,<br><b>כניסה עם Google</b> (בפעם הראשונה)</div></div>
<div class=r><div class=n>3</div><div>☰ תפריט, <b>💬 שיחה עם קלוד</b><br>כותבים, ושולחים</div></div>"""
def cap(t): return f"<style>{CSS}body{{background:transparent;width:1080px;height:170px;display:flex;align-items:center;justify-content:center}}p{{color:#fff;font-size:42px;font-weight:500;line-height:1.32;text-align:center;max-width:980px;text-wrap:balance;text-shadow:0 2px 8px #0009}}</style><p>{t}</p>"
def chip(t): return f"<style>{CSS}body{{background:transparent;width:1080px;height:90px;display:flex;align-items:center;justify-content:center}}p{{background:#f2a900;color:#123d1d;font-size:36px;font-weight:600;border-radius:40px;padding:12px 38px}}</style><p>⏩ {t}</p>"
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome'); pg = b.new_page()
    def draw(html, w, h, clear=False):
        import io; pg.set_viewport_size({'width': w, 'height': h}); pg.set_content('<!DOCTYPE html>' + html); pg.evaluate('document.fonts.ready'); return Image.open(io.BytesIO(pg.screenshot(omit_background=clear))).convert('RGBA' if clear else 'RGB')
    APP, GOOG, CARDI = draw(frame('orimosenzon.github.io'), 1080, 1920), draw(frame('accounts.google.com'), 1080, 1920), draw(CARD, 1080, 1920)
    CAP = {t: draw(cap(t), 1080, 170, True) for _, _, t in caps}; CHIP = {t: draw(chip(t), 1080, 90, True) for _, _, t in chips}; b.close()
from functools import lru_cache
@lru_cache(24)
def full(n):
    if n == 'END': return CARDI
    im = (GOOG if n == 'google' else APP).copy(); im.paste(Image.open(SH / f'{n}.png').convert('RGB'), (X, CY)); return im
def ghost(im, a): im = im.copy(); im.putalpha(im.getchannel('A').point(lambda v: int(v * a))); return im
ease = lambda u: u * u * (3 - 2 * u)
def disc(r, col, a, w=0):
    k = 3; q = Image.new('RGBA', (2 * r * k + 12, 2 * r * k + 12)); d = ImageDraw.Draw(q); d.ellipse([6, 6, 2 * r * k + 5, 2 * r * k + 5], fill=None if w else col + (a,), outline=col + (a,) if w else (255, 255, 255, min(255, a + 60)), width=(w or 4) * k); return q.resize((2 * r + 4, 2 * r + 4), Image.LANCZOS)
def render(t):
    i = max(k for k, v in enumerate(view) if v[0] <= t + 1e-6); t0, n, fade = view[i]; im = full(n)
    im = Image.blend(full(view[i - 1][1]), im, ease((t - t0) / fade)) if fade and i and t - t0 < fade else im.copy()
    if n == 'END' and t - t0 >= 0: over = False
    else: over = True
    for a, z, (x, y, w, h) in rings:
        if over and a <= t < z:
            o = min(1, (t - a) / .25, (z - t) / .25); g = 8 + 5 * np.sin((t - a) * 5); L = Image.new('RGBA', im.size); ImageDraw.Draw(L).rounded_rectangle([x - g, y - g, x + w + g, y + h + g], radius=30, outline=(242, 140, 0, int(255 * o)), width=8); im.paste(L, (0, 0), L)
    for a, z, k in chips:
        if a <= t < z: q = ghost(CHIP[k], min(1, (t - a) / .2, (z - t) / .2)); im.paste(q, (0, 1313), q)
    near = [q for q in taps if q[0] - .75 <= t <= q[0] + .5]
    if near and over:
        q = min(near, key=lambda q: abs(q[0] - t)); u = ease(min(1, max(0, (t - q[0] + .75) / .62))); x, y = q[1] + 130 * (1 - u), q[2] + 230 * (1 - u); a = min(1, (t - q[0] + .75) / .2, (q[0] + .5 - t) / .2); down = abs(t - q[0]) < .1
        D = disc(38 if down else 46, (40, 40, 40), int((170 if down else 110) * a)); im.paste(D, (int(x - D.width / 2), int(y - D.height / 2)), D)
        if t > q[0]: v = (t - q[0]) / .5; R = disc(int(46 + 60 * v), (242, 140, 0), int(230 * (1 - v)), 6); im.paste(R, (int(q[1] - R.width / 2), int(q[2] - R.height / 2)), R)
    for a, z, k in caps:
        if a <= t < z: im.paste(CAP[k], (0, 1742), CAP[k]); break
    return im
print('אורך', round(END, 1)); [print(round(t, 1), i) for t, i in says]
if '--stills' in sys.argv:
    ts = [float(x) for x in sys.argv[sys.argv.index('--stills') + 1:]] or [t + k for t, _ in says for k in (1.5, 4)]; w = [render(t).resize((324, 576)) for t in ts]
    n = 8; g = Image.new('RGB', (324 * n, 576 * -(-len(w) // n))); [g.paste(q, (324 * (i % n), 576 * (i // n))) for i, q in enumerate(w)]; g.save(OUT / 'stills.png'); sys.exit()
# ---------- sound
N = int(END * SR); voice, fx, talk, pad = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
def put(d, a, t): i = int(t * SR); a = a[:max(0, N - i)]; d[i:i + len(a)] += a
for t, i in says:
    w = wave.open(str(OUT / 'voice' / f'{i}.wav')); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float).reshape(-1, w.getnchannels())[:, 0] / 32768; r = w.getframerate(); a = np.interp(np.arange(int(len(a) * SR / r)) * r / SR, np.arange(len(a)), a); put(voice, a, t); put(talk, np.ones(len(a)), t)
for t, *_ in taps: q = np.arange(int(.06 * SR)) / SR; put(fx, .16 * np.sin(2 * np.pi * 700 * q) * np.exp(-q * 70), t)
for b in range(int(END / 6) + 1):
    q = np.arange(int(7.5 * SR)) / SR; e = np.sin(np.clip(np.minimum(q / 1.5, (7.5 - q) / 1.5), 0, 1) * np.pi / 2) ** 2
    for f in [(130.8, 196, 246.9, 329.6), (110, 164.8, 220, 261.6), (87.3, 174.6, 220, 329.6), (98, 146.8, 246.9, 293.7)][b % 4]: put(pad, .022 * e * (np.sin(2 * np.pi * f * q) + .3 * np.sin(4 * np.pi * f * q)), b * 6)
k = int(.3 * SR); c = np.cumsum(np.pad(talk, (k, 0))); duck = 1 - .55 * np.clip((c[k:] - c[:-k]) / k, 0, 1); q = np.arange(N) / SR; pad *= duck * np.clip(q / 1.5, 0, 1) * np.clip((END - q) / 2.5, 0, 1)
m = voice * .8 / np.abs(voice).max() + fx + pad; m /= max(1, np.abs(m).max() / .97); w = wave.open(str(OUT / 'mix.wav'), 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((m * 32767).astype(np.int16).tobytes()); w.close()
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920', '-r', str(FPS), '-i', '-', '-i', str(OUT / 'mix.wav'), '-c:v', 'libx264', '-preset', 'slow', '-crf', '21', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-af', 'loudnorm=I=-16:TP=-1.5', '-ar', '48000', '-movflags', '+faststart', '-shortest', str(OUT / 'yoav_claude.mp4')], stdin=subprocess.PIPE)
for f in range(int(END * FPS)): ff.stdin.write(render(f / FPS).tobytes())
ff.stdin.close(); ff.wait(); print('MB', round((OUT / 'yoav_claude.mp4').stat().st_size / 1e6, 1))
