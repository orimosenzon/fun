"""בונה את השיר כולו: שירה (דיבור שעובר WORLD ומכוון לתווים), תופים, בס, פד וארפג'.
פלט: audio/song.wav, web/song.m4a, web/song.json (תזמון וכיתובים לאנימציה, ועוצמת הקול לסנכרון שפתיים)."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

import song as S

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "audio" / "raw"
SR = 48000
FP = 5.0  # אורך פריים של WORLD באלפיות שנייה
FPS = 30
N = int(S.TOTAL * SR) + SR * 3  # זנב להדהוד
rng = np.random.default_rng(7)


def t2i(t):
    return int(round(t * SR))


def place(buf, sig, t, gain=1.0, pan=0.0):
    i = t2i(t)
    if i >= len(buf):
        return
    sig = sig[: len(buf) - i]
    left, right = np.sqrt((1 - pan) / 2) * 1.414, np.sqrt((1 + pan) / 2) * 1.414
    if sig.ndim == 1:
        buf[i:i + len(sig), 0] += sig * gain * left
        buf[i:i + len(sig), 1] += sig * gain * right
    else:
        buf[i:i + len(sig)] += sig * gain


def filt(x, kind, freq, order=2):
    return sosfilt(butter(order, freq, kind, fs=SR, output="sos"), x, axis=0)


def stereo():
    return np.zeros((N, 2))


# ---------- קול ----------

def load_trim(name):
    x, sr = sf.read(RAW / f"{name}.wav")
    assert sr == SR
    idx = np.where(np.abs(x) > 0.015)[0]
    pad = int(0.03 * SR)
    return x[max(idx[0] - pad, 0): idx[-1] + pad].astype(np.float64)


def analyze(x):
    f0, t = pw.harvest(x, SR, frame_period=FP, f0_floor=90, f0_ceil=500)
    return f0, pw.cheaptrick(x, f0, t, SR), pw.d4c(x, f0, t, SR)


def stretch(f0, sp, ap, dur):
    n = max(int(dur * 1000 / FP), 4)
    idx = np.clip(np.round(np.linspace(0, len(f0) - 1, n)).astype(int), 0, len(f0) - 1)
    return f0[idx].copy(), np.ascontiguousarray(sp[idx]), np.ascontiguousarray(ap[idx])


def fade(x, ms=8):
    k = min(int(ms / 1000 * SR), len(x) // 2)
    x[:k] *= np.linspace(0, 1, k)
    x[-k:] *= np.linspace(1, 0, k)
    return x


def sing(name, notes, ratio=1.0):
    """מילה מדוברת -> מילה מושרת: מותחים לאורך התווים ומחליפים את גובה הצליל."""
    f0, sp, ap = analyze(load_trim(f"w_{name}"))
    total = sum(d for _, d in notes) * S.EIGHTH
    f0, sp, ap = stretch(f0, sp, ap, total * 0.96)
    n = len(f0)
    target = np.zeros(n)
    vib = np.zeros(n)
    pos = 0.0
    whole = sum(d for _, d in notes)
    for note, d in notes:
        a, b = int(pos / whole * n), int((pos + d) / whole * n)
        target[a:b] = np.log2(S.hz(note))
        if d >= 3:  # ויברטו על תו ארוך, נכנס בהדרגה
            tt = np.arange(b - a) * FP / 1000
            vib[a:b] = np.sin(2 * np.pi * 5.6 * tt) * 0.3 / 12 * np.clip(tt / 0.35, 0, 1)
        pos += d
    k = 7  # גלישה קצרה בין תווים
    target = np.convolve(np.pad(target, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    voiced = f0 > 0
    out = np.where(voiced, 2 ** (target + vib) * ratio, 0.0)
    return fade(pw.synthesize(out, sp, ap, SR, FP))


def speak(name, max_dur):
    """שורה מדוברת: מקצרים אם צריך ומשטחים מעט את האינטונציה, כדי שתישמע אדישה."""
    x = load_trim(name)
    f0, sp, ap = analyze(x)
    dur = min(len(x) / SR, max_dur)
    f0, sp, ap = stretch(f0, sp, ap, dur)
    v = f0 > 0
    med = np.median(np.log2(f0[v]))
    f0[v] = 2 ** (med + (np.log2(f0[v]) - med) * 0.6)
    return fade(pw.synthesize(f0, sp, ap, SR, FP))


def build_vocals():
    dry = stereo()
    words = []
    lines = []
    for i, (bar, shown, _) in enumerate(S.VERSE_LINES):
        y = speak(f"verse{i}", 2 * S.BAR - 0.3)
        start = bar * S.BAR + 0.05
        place(dry, y, start, 1.0)
        lines.append({"t": start, "end": start + len(y) / SR, "text": shown, "kind": "verse"})
    for bar, shown, wl in S.CHORUS_LINES:
        t0 = bar * S.BAR
        lines.append({"t": t0, "end": t0 + 2 * S.BAR, "text": shown, "kind": "chorus"})
        for name, e, notes in wl:
            t = t0 + e * S.EIGHTH
            place(dry, sing(name, notes), t, 1.0)
            place(dry, sing(name, notes, 2 ** (9 / 1200)), t + 0.018, 0.45, -0.7)   # הכפלות בצדדים
            place(dry, sing(name, notes, 2 ** (-9 / 1200)), t + 0.027, 0.45, 0.7)
            place(dry, sing(name, notes, 2.0), t + 0.01, 0.22)                      # אוקטבה מעל
            words.append({"t": t, "end": t + sum(d for _, d in notes) * S.EIGHTH, "w": S.SUNG[name]})
    return dry, lines, words


# ---------- כלים ----------

def saw(freq, dur, maxf=7000.0):
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros(len(t))
    ph = rng.uniform(0, 2 * np.pi)
    for k in range(1, int(maxf / freq) + 1):
        out += np.sin(2 * np.pi * k * freq * t + k * ph) / k
    return out * 0.6


def kick():
    t = np.arange(int(0.4 * SR)) / SR
    f = 46 + 130 * np.exp(-t / 0.035)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.13) + 0.3 * np.exp(-t / 0.002) * rng.standard_normal(len(t)) * 0.3


def clap():
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    env = sum(np.where(t >= d, np.exp(-(t - d) / (0.012 if d < 0.02 else 0.07)), 0) for d in (0, 0.01, 0.022))
    return filt(rng.standard_normal(n), "bandpass", [900, 4500]) * env * 0.5


def hat(decay):
    n = int(decay * 6 * SR)
    return filt(rng.standard_normal(n), "highpass", 7500) * np.exp(-np.arange(n) / SR / decay) * 0.3


def bass_note(freq, dur, cutoff):
    y = saw(freq, dur, 1500) + 0.8 * np.sin(2 * np.pi * freq * np.arange(int(dur * SR)) / SR)
    t = np.arange(len(y)) / SR
    return fade(filt(y, "lowpass", cutoff) * np.exp(-t / (dur * 1.5)), 5)


def pad_chord(chord, dur, cutoff, octaves=(3, 4)):
    out = np.zeros((int(dur * SR), 2))
    for name in S.CHORD_NOTES[chord]:
        for o in octaves:
            for cents in (-11, -4, 5, 12):
                y = saw(S.hz(f"{name}{o}") * 2 ** (cents / 1200), dur, 5000)
                out[:, 0 if cents in (-11, 5) else 1] += y
    out = filt(out, "lowpass", cutoff)
    k = int(0.05 * SR)
    out[:k] *= np.linspace(0, 1, k)[:, None]
    out[-k:] *= np.linspace(1, 0, k)[:, None]
    return out * 0.07


def pluck(freq, dur=0.3):
    t = np.arange(int(dur * SR)) / SR
    return fade(filt(saw(freq, dur, 6000), "lowpass", 3200) * np.exp(-t / 0.07), 3) * 0.5


def build_band():
    drums, bassb, padb, arp, fx = stereo(), stereo(), stereo(), stereo(), stereo()
    K, C, HC, HO = kick(), clap(), hat(0.025), hat(0.09)
    for bar in range(S.END):
        t0 = bar * S.BAR
        chord = S.CHORDS[bar]
        root, third, fifth = S.CHORD_NOTES[chord]
        verse, chorus, outro = S.VERSE <= bar < S.CHORUS, S.CHORUS <= bar < S.OUTRO, bar >= S.OUTRO
        last_before_drop = bar == S.CHORUS - 1

        # תופים
        for b in range(4):
            tb = t0 + b * S.BEAT
            if last_before_drop and b == 3:
                continue  # שתיקה של פעמה לפני הפזמון
            if chorus or (verse and b in (0, 2)) or (verse and bar >= 8 and b == 3):
                place(drums, K, tb, 0.95 if chorus else 0.8)
            if (chorus or (verse and bar >= 6)) and b in (1, 3):
                place(drums, C, tb, 0.8 if chorus else 0.55)
            if verse or chorus or bar >= 2 and not outro:
                place(drums, HC, tb, 0.5, 0.2)
                place(drums, HO if chorus else HC, tb + S.EIGHTH, 0.6 if chorus else 0.4, -0.2)
            if chorus:
                place(drums, HC, tb + S.EIGHTH / 2, 0.25, 0.3)
                place(drums, HC, tb + 3 * S.EIGHTH / 2, 0.25, -0.3)

        # בס
        f = S.hz(f"{root}1") * (2 if root in "CDE" else 1)
        if chorus:
            for e in range(8):
                if not (last_before_drop and e >= 6):
                    place(bassb, bass_note(f * (2 if e % 4 == 3 else 1), S.EIGHTH * 0.9, 700), t0 + e * S.EIGHTH, 0.5 if e % 2 else 0.35)
        elif verse:
            for e in (0, 3, 6) if bar >= 6 else (0,):
                if not (last_before_drop and e >= 6):
                    place(bassb, bass_note(f, S.EIGHTH * (1.6 if e else 3), 420), t0 + e * S.EIGHTH, 0.5)
        elif outro and bar < S.END - 1:
            place(bassb, bass_note(f, S.BAR * 0.9, 300), t0, 0.4)

        # פד
        if chorus:
            cut, g = 3400, 1.0
        elif verse:
            cut, g = 700 + 90 * (bar - S.VERSE), 0.7
        elif outro:
            cut, g = 1400, 0.8
        else:
            cut, g = 350 + 150 * bar, 0.8
        dur = S.BAR * (0.86 if last_before_drop else 1.0) if bar < S.END - 1 else S.BAR * 1.6
        place(padb, pad_chord(chord, dur, cut, (3, 4) if not chorus else (3, 4, 5)), t0, g)

        # ארפג'
        seq = [root + "4", fifth + "4", third + "5", fifth + "4", root + "5", fifth + "4", third + "5", fifth + "5"]
        if bar >= 1 and not last_before_drop or bar >= 1 and last_before_drop:
            steps = 16 if chorus else 8
            for s in range(steps):
                if last_before_drop and s >= steps * 3 // 4:
                    break
                note = seq[s % 8]
                # בפזמון הארפג' נמוך באוקטבה מתחת לקול העליון כדי לא להתנגש בשירה
                g = (0.34 if chorus else 0.3 if verse else 0.42) * (1.0 if s % 2 == 0 else 0.7)
                place(arp, pluck(S.hz(note) * (2 if chorus and s % 4 == 2 else 1)), t0 + s * S.BAR / steps, g, 0.5 * np.sin(s * 1.3))

    # הד לארפג'
    d = t2i(S.EIGHTH * 1.5)
    for _ in range(3):
        arp[d:] += arp[:-d] * 0.35

    # סיידצ'יין: הפד והבס שוקעים בכל פעמה
    t = np.arange(N) / SR
    duck = 1 - 0.75 * np.exp(-((t % S.BEAT)) / 0.11)
    in_chorus = ((t >= S.CHORUS * S.BAR) & (t < S.OUTRO * S.BAR))
    g = np.where(in_chorus, duck, 1 - 0.3 * (1 - duck))[:, None]
    padb *= g
    bassb *= np.where(in_chorus, 1 - 0.5 * (1 - duck), 1.0)[:, None]

    # עלייה לפני הפזמון ומצילה בתחילתו
    n = t2i(S.BAR)
    tt = np.arange(n) / n
    riser = rng.standard_normal(n) * tt ** 2
    riser = filt(riser, "highpass", 2500) * 0.25
    riser[int(n * 0.875):] = 0
    place(fx, riser, (S.CHORUS - 1) * S.BAR)
    crash = filt(rng.standard_normal(SR * 3), "highpass", 5000) * np.exp(-np.arange(SR * 3) / SR / 0.7) * 0.3
    for bar in (S.CHORUS, S.CHORUS + 4, S.OUTRO):
        place(fx, crash, bar * S.BAR, 0.8 if bar != S.OUTRO else 0.5)
    return drums, bassb, padb, arp, fx


def reverb(x, seconds, level):
    n = int(seconds * SR)
    ir = rng.standard_normal((n, 2)) * np.exp(-np.arange(n) / SR / (seconds / 5))[:, None]
    ir = filt(ir, "bandpass", [300, 7000])
    ir /= np.sqrt((ir ** 2).sum(0))
    return np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in (0, 1)], 1) * level


def main():
    vocals, lines, words = build_vocals()
    drums, bassb, padb, arp, fx = build_band()

    vox = filt(vocals, "highpass", 110)
    vox = vox + 0.35 * filt(vox, "highpass", 3500)  # אוויר
    # הקול בפזמון מוכפל ולכן חזק יותר מעצמו: מאזנים מול הבית
    t = np.arange(N) / SR
    vox *= np.where(t < S.CHORUS * S.BAR, 2.1, 1.2)[:, None]
    wet = reverb(vox, 2.2, 0.16) + reverb(padb + arp, 2.8, 0.22)

    mix = vox * 1.0 + drums * 0.62 + bassb * 0.55 + padb * 0.85 + arp * 0.5 + fx * 0.6 + wet
    end = t2i(S.TOTAL + 2.5)
    mix = mix[:end]
    k = t2i(2.0)
    mix[-k:] *= np.linspace(1, 0, k)[:, None] ** 2
    mix = np.tanh(mix * 1.3 / np.percentile(np.abs(mix), 99.9))
    mix *= 0.89 / np.abs(mix).max()
    sf.write(ROOT / "audio" / "song.wav", mix, SR, subtype="PCM_16")
    sf.write(ROOT / "audio" / "vocals.wav", vocals[:end], SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(ROOT / "audio" / "song.wav"),
                    "-c:a", "aac", "-b:a", "192k", str(ROOT / "web" / "song.m4a")], check=True)

    # עוצמת הקול לכל פריים, לפתיחת הפה
    mono = vocals[:end].mean(1)
    hop = SR // FPS
    rms = np.array([np.sqrt((mono[i:i + hop] ** 2).mean()) for i in range(0, len(mono) - hop, hop)])
    mouth = np.zeros(len(rms))
    for a, b in ((0, S.CHORUS * S.BAR), (S.CHORUS * S.BAR, len(mono) / SR)):  # נרמול נפרד לדיבור ולשירה
        seg = slice(int(a * FPS), int(b * FPS))
        ref = np.percentile(rms[seg][rms[seg] > 0.005], 85) if (rms[seg] > 0.005).any() else 1
        mouth[seg] = np.clip(rms[seg] / ref, 0, 1)
    data = {"bpm": S.BPM, "bar": S.BAR, "total": len(mix) / SR, "fps": FPS,
            "sections": {"intro": 0, "verse": S.VERSE * S.BAR, "chorus": S.CHORUS * S.BAR,
                         "outro": S.OUTRO * S.BAR, "end": S.TOTAL},
            "lines": lines, "words": words, "mouth": [round(float(v), 3) for v in mouth]}
    (ROOT / "web" / "song.json").write_text(json.dumps(data, ensure_ascii=False))
    print(f"אורך {len(mix) / SR:.1f} שניות, שיא {np.abs(mix).max():.2f}")


if __name__ == "__main__":
    main()
