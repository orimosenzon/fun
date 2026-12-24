#!/usr/bin/env python3
"""פס הקול והקידוד הסופי: /usr/bin/python3 tools/demo/mix.py -> video/demo.mp4, video/demo.jpg
מוזיקת הרקע והצלילים מסונתזים כאן, באותם אקורדים של המשחק (js/sound.js)."""
import json, subprocess, wave
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; OUT = HERE / 'out'; DST = HERE.parents[1] / 'video'; DST.mkdir(exist_ok=True); SR = 48000
E = json.loads((OUT / 'events.json').read_text()); N = int((E['len'] + .1) * SR); voice = np.zeros(N); fx = np.zeros(N); talk = np.zeros(N); say = {}
def load(f):
    w = wave.open(str(f)); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768
    if w.getnchannels() == 2: a = a[::2]
    return np.interp(np.arange(int(len(a) * SR / w.getframerate())) * w.getframerate() / SR, np.arange(len(a)), a)
def put(dst, a, t): i = int(t * SR); a = a[:max(0, N - i)]; dst[i:i + len(a)] += a
def note(f, d, v): t = np.arange(int(d * SR)) / SR; return v * (2 / np.pi) * np.arcsin(np.sin(2 * np.pi * f * t)) * np.minimum(1, t / .01) * np.exp(-t * 6 / d)
for t, k, v in [(e + [None])[:3] for e in E['ev']]:
    if k == 'say': a = load(OUT / 'voice' / f'{v}.wav'); put(voice, a, t); put(talk, np.ones(len(a)), t); say[v] = t
    elif k == 'click': put(fx, note(620, .07, .12), t)
for k in ('medicine', 'end'): [put(fx, note(f, .6, .09), say[k] - .45 + i * .09) for i, f in enumerate((523, 659, 784, 1047))]
for k in ('cyber', 'goal', 'govern'): [put(fx, note(f, .7, .09), say[k] - .45 + i * .14) for i, f in enumerate((440, 587))]
beloved = next(e[0] for e in E['ev'] if e[1] == 'note' and 'beloved' in e[2]); [put(fx, note(f, .7, .1), beloved + i * .15) for i, f in enumerate((330, 311, 247))]
# רקע: אקורדים ארוכים, מז'ור לאורך המשחק הטוב ומינור במירוץ
OK = [[110, 164.81, 220, 277.18, 329.63], [92.5, 138.59, 220, 277.18, 369.99], [73.42, 146.83, 220, 293.66, 369.99], [82.41, 164.81, 207.65, 246.94, 329.63]]
BAD = [[110, 164.81, 220, 261.63, 329.63], [87.31, 130.81, 207.65, 261.63, 349.23], [73.42, 146.83, 174.61, 220, 311.13], [77.78, 155.56, 185, 233.08, 311.13]]
pad, L, X = np.zeros((2, N)), 7.0, 1.6
for b in range(int(E['len'] / L) + 1):
    t0 = b * L; t = np.arange(int((L + X) * SR)) / SR; env = np.clip(t / X, 0, 1) * np.clip((L + X - t) / X, 0, 1); env = np.sin(env * np.pi / 2) ** 2; ch = (BAD if say['bad'] - 2 < t0 < say['outro'] - 2 else OK)[b % 4]
    for i, f in enumerate(ch):
        for c, det in enumerate((.9985, 1.0015)):
            w = sum(np.sin(2 * np.pi * f * det * h * t + i + c) / h ** 2.2 for h in (1, 2, 3)) * (1 + .15 * np.sin(2 * np.pi * (.11 + i * .03) * t)); put(pad[c], w * env * .05, t0)
    for j in range(7): f = ch[(j * 2) % 5] * 2; [put(pad[c], note(f, 1.6, .018 if (j + c) % 2 else .03), t0 + j) for c in (0, 1)]
k = int(.35 * SR); duck = 1 - .55 * np.convolve(np.pad(talk, (k, k), 'edge'), np.ones(k) / k, 'same')[k:-k].clip(0, 1); fade = np.clip(np.arange(N) / SR / 1.5, 0, 1) * np.clip((N - np.arange(N)) / SR / 2.5, 0, 1)
voice *= .82 / np.abs(voice).max(); mix = np.stack([voice + fx + pad[c] * duck * fade * .8 for c in (0, 1)], 1); mix /= max(1, np.abs(mix).max() / .97)
w = wave.open(str(OUT / 'mix.wav'), 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype(np.int16).tobytes()); w.close()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', OUT / 'raw.mp4', '-i', OUT / 'mix.wav', '-c:v', 'libx264', '-preset', 'veryslow', '-crf', '25', '-pix_fmt', 'yuv420p', '-g', '150', '-c:a', 'aac', '-b:a', '128k', '-af', 'loudnorm=I=-16:TP=-1.5', '-ar', '48000', '-movflags', '+faststart', '-shortest', DST / 'demo.mp4'], check=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', str(say['treaty'] + 8), '-i', OUT / 'raw.mp4', '-frames:v', '1', '-vf', 'crop=1920:960:0:0,scale=1280:-2', '-q:v', '4', DST / 'demo.jpg'], check=True)
print('video/demo.mp4', round((DST / 'demo.mp4').stat().st_size / 1e6, 1), 'MB,', E['len'], 'שניות')
