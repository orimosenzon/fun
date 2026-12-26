#!/usr/bin/env python3
"""פס הקול והקידוד: /usr/bin/python3 tools/demo/mix.py -> video/demo.mp4, video/demo.jpg
המוזיקה היא אותו נול של js/sound.js, ומתווספים לה קולות ככל שהסרטון מתקדם בעידנים."""
import json, subprocess, wave
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; OUT = HERE / 'out'; DST = HERE.parents[1] / 'video'; SR = 48000; E = json.loads((OUT / 'events.json').read_text())
N = int((E['len'] + .1) * SR); voice, fx, talk, pad = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros((2, N)); say = {}; rng = np.random.default_rng(3)
def load(f): w = wave.open(str(f)); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768; return np.interp(np.arange(int(len(a) * SR / w.getframerate())) * w.getframerate() / SR, np.arange(len(a)), a)
def put(d, a, t): i = int(t * SR); a = a[:max(0, N - i)]; d[i:i + len(a)] += a
def note(f, d, v, soft=False): t = np.arange(int(d * SR)) / SR; p = np.sin(2 * np.pi * f * t); return v * (p if soft else (2 / np.pi) * np.arcsin(p)) * np.minimum(1, t / (.02 if soft else .006)) * np.exp(-t * 6 / d)
def tick(v, k=6): a = rng.uniform(-1, 1, 900) * (1 - np.arange(900) / 900) ** 3; return v * np.convolve(a, np.ones(k) / k, 'same')
S = [0, 2, 5, 7, 9]; hz = lambda n: 146.83 * 2 ** (n / 12); deg = lambda d: S[d % 5] + 12 * (d // 5); WEFT, ROOT = [0, 3, 2, 5, 4, 2, 7, 5, 3, 6, 4, 1], [0, 0, -3, -2, 0, -4, -3, -1]
for t, k, v in [(e + [None])[:3] for e in E['ev']]:
    if k == 'say': a = load(OUT / 'voice' / f'{v}.wav'); put(voice, a, t); put(talk, np.ones(len(a)), t); say[v] = t
    elif k == 'click': put(fx, tick(.5, 4), t)
    elif k == 'build': put(fx, tick(.8, 9), t); put(fx, tick(.6, 7), t + .1)
for q, seq, off in (('army', [0, 5, 7, 12, 17], -2.2), ('ai', [0, 5, 7, 12, 17, 19], -14), ('end', [12, 14, 17, 21, 24], -.3)):
    for i, n in enumerate(seq): put(fx, note(hz(n), 1.4, .07), say[q] + off + i * .12)
era = lambda t: 6 if t > say['ai'] - 14 else 4 if t > say['years'] else 3 if t > say['shock'] else 2 if t > say['army'] - 2 else 1; L = .27
for b in range(int(E['len'] / L)):
    t, i, bar = b * L, b % 12, b // 12; r, e = ROOT[bar % 8], era(b * L); c = b % 2
    if (b * 7 + bar * 3) % 5: x = note(hz(deg(WEFT[(i + bar) % 12] + r) + 12), 1.1, .05); put(pad[c], x, t); put(pad[1 - c], x * .55, t)
    for q in (0, 1):
        if i % 6 == 0: put(pad[q], note(hz(deg(r) - 12), 2, .1, True), t)
        if i in (0, 7): put(pad[q], tick(.16, 14), t)
        if e > 1 and i % 3 == 0: put(pad[q], tick(.05, 3), t)
        if e > 2 and i % 4 == 2: put(pad[q], note(hz(deg(r + 4)), .9, .03, True), t)
        if e > 5 and i % 6 == 0: [put(pad[q], note(hz(deg(r + k)) * (1.001 if q else .999), 3.4, .022, True), t) for k in (0, 2, 4)]
k = int(.35 * SR); duck = 1 - .5 * np.convolve(np.pad(talk, (k, k), 'edge'), np.ones(k) / k, 'same')[k:-k].clip(0, 1); T = np.arange(N) / SR; fade = np.clip(T / 1.5, 0, 1) * np.clip((E['len'] - T) / 2.5, 0, 1)
voice *= .82 / np.abs(voice).max(); mix = np.stack([voice + fx * .8 + pad[c] * duck * fade * .8 for c in (0, 1)], 1); mix /= max(1, np.abs(mix).max() / .97)
w = wave.open(str(OUT / 'mix.wav'), 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype(np.int16).tobytes()); w.close()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', OUT / 'raw.mp4', '-i', OUT / 'mix.wav', '-c:v', 'libx264', '-preset', 'slow', '-crf', '27', '-pix_fmt', 'yuv420p', '-g', '150', '-c:a', 'aac', '-b:a', '128k', '-af', 'loudnorm=I=-16:TP=-1.5', '-ar', '48000', '-movflags', '+faststart', '-shortest', DST / 'demo.mp4'], check=True)
print('demo.mp4', round((DST / 'demo.mp4').stat().st_size / 1e6, 1), 'MB', round(E['len']), 'שניות')
