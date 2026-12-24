#!/usr/bin/env python3
"""קריינות לסרטון ההדגמה: ../math_sims/.venv/bin/python tools/demo/voice.py [--check]
Gemini TTS (מפתח ב-~/.config/ai/gemini.env, 10 בקשות ביום). כמה קטעים בבקשה אחת, נחתכים בשתיקות הארוכות.
--check מתמלל את ההקלטות בחזרה, כדי לתפוס טעויות הגייה."""
import hashlib, io, json, sys, time, wave
from pathlib import Path
from google import genai
from google.genai import types
from pydub import AudioSegment, silence
HERE = Path(__file__).parent; OUT = HERE / 'out' / 'voice'; OUT.mkdir(parents=True, exist_ok=True)
VOICE, MODEL, SIZE = 'Charon', 'gemini-3.8-flash-tts', 3
CUTS = {'fog': [12.66, 22.0]}  # תיקון ידני לחיתוך, בשניות, לפי הקטע הראשון בקבוצה
SPOKEN = {'על-אנושי': 'עַל אֱנוֹשִׁי', 'ממקסם': 'מְמַקְסֵם'}
key = next(l.split('=', 1)[1].strip() for l in (Path.home() / '.config/ai/gemini.env').read_text().splitlines() if l.startswith('GEMINI_API_KEY='))
client = genai.Client(api_key=key); S = json.loads((HERE / 'script.json').read_text())
def spoken(t):
    for a, b in SPOKEN.items(): t = t.replace(a, b)
    return t
def ask(text):
    cfg = types.GenerateContentConfig(response_modalities=['AUDIO'], speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE))))
    for i in range(6):
        try: p = client.models.generate_content(model=MODEL, contents=text, config=cfg).candidates[0].content.parts[0].inline_data; break
        except Exception as e:
            if i == 5 or 'per day' in str(e).lower() or 'PerDay' in str(e): raise
            print('ממתין', str(e)[:120]); time.sleep(12 * (i + 1))
    if p.mime_type == 'audio/wav': return AudioSegment.from_file(io.BytesIO(p.data), format='wav')
    return AudioSegment(p.data, sample_width=2, frame_rate=24000, channels=1)
def trim(a):
    l, r = silence.detect_leading_silence(a, -45), silence.detect_leading_silence(a.reverse(), -45); return a[max(l - 50, 0):len(a) - max(r - 120, 0)]
def split(a, texts):
    """בוחר k-1 שתיקות כך שאורך כל קטע יתאים הכי טוב לאורך הטקסט שלו"""
    if len(texts) == 1: return [a]
    import itertools
    q = sorted(silence.detect_silence(a, 220, -42), key=lambda s: s[0] - s[1])[:14]; tot, n = len(a), sum(map(len, texts)); best = None
    for c in itertools.combinations(sorted(q), len(texts) - 1):
        cut = [0] + [(x + y) / 2 for x, y in c] + [tot]; err = sum(abs((cut[i + 1] - cut[i]) / tot - len(t) / n) for i, t in enumerate(texts)) - sum(y - x for x, y in c) / 1000 * .6
        if best is None or err < best[0]: best = (err, cut)
    return [a[int(x):int(y)] for x, y in zip(best[1], best[1][1:])]
if '--check' in sys.argv:
    parts = []
    for s in S: parts += [f"הקלטה {s['id']}:", types.Part.from_bytes(data=(OUT / f"{s['id']}.wav").read_bytes(), mime_type='audio/wav')]
    parts.append('תמלל כל הקלטה בעברית, מילה במילה, בדיוק מה שנאמר, בשורה נפרדת שמתחילה בשם ההקלטה. אחרי כל מילה שנהגתה לא נכון או בהטעמה שגויה הוסף סוגריים מרובעים עם תעתיק לטיני של מה שנשמע.')
    for i in range(8):
        try: print(client.models.generate_content(model=['gemini-3.8-flash', 'gemini-3.5-flash'][i % 2], contents=parts).text); break
        except Exception as e: print('ממתין', str(e)[:90]); time.sleep(15)
    sys.exit()
todo = []
for s in S:
    f = OUT / f"{s['id']}.wav"; h = hashlib.sha1(f"{VOICE}{MODEL}{spoken(s['text'])}".encode()).hexdigest(); k = OUT / f"{s['id']}.sha"
    if not f.exists() or not k.exists() or k.read_text() != h: todo.append((s, f, k, h))
print('להקליט:', [t[0]['id'] for t in todo])
for i in range(0, len(todo), SIZE):
    g = todo[i:i + SIZE]; tx = [spoken(t[0]['text']) for t in g]; raw = OUT / f"raw_{hashlib.sha1((VOICE + ''.join(tx)).encode()).hexdigest()[:10]}.wav"
    if not raw.exists(): ask('\n\n'.join(tx)).export(raw, format='wav')
    a = AudioSegment.from_file(raw)
    for (s, f, k, h), p in zip(g, [a[int(x * 1000):int(y * 1000)] for x, y in zip([0] + CUTS[g[0][0]['id']], CUTS[g[0][0]['id']] + [len(a) / 1000])] if g[0][0]['id'] in CUTS else split(a, tx)): p = trim(p); p.export(f, format='wav'); k.write_text(h); print(s['id'], round(p.duration_seconds, 1), f"{len(s['text']) / p.duration_seconds:.1f} תווים לשנייה")
json.dump({s['id']: AudioSegment.from_file(OUT / f"{s['id']}.wav").duration_seconds for s in S}, open(HERE / 'out' / 'durations.json', 'w'))
