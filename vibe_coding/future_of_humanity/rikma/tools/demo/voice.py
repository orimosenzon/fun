#!/usr/bin/env python3
"""קריינות לסרטון ההסבר: ../../math_sims/.venv/bin/python tools/demo/voice.py [--check]
Azure Speech, קול Hila (מפתח משותף ב-~/.config/ai/azure.env). קטע מוקלט מחדש רק אם הטקסט שלו השתנה.
--check מתמלל את ההקלטות בחזרה ב-Gemini, כדי לתפוס טעויות הגייה."""
import hashlib, io, json, subprocess, sys, time, urllib.request
from pathlib import Path
from xml.sax.saxutils import escape
from pydub import AudioSegment, silence
HERE = Path(__file__).parent; OUT = HERE / 'out' / 'voice'; OUT.mkdir(parents=True, exist_ok=True); VOICE = 'he-IL-Hila:DragonLatestNeural'
SPOKEN = {'בד חלק': 'בַּד חָלָק', 'התפור': 'הַתָּפוּר', 'מחזקים': 'מְחַזְּקִים', 'מחזקת': 'מְחַזֶּקֶת', 'בשגשוג': 'בְּשִׂגְשׂוּג', 'רקמה': 'רִקְמָה', 'מקש הרווח': 'מקש הרֶוַוח', 'עם אחד': 'עַם אֶחָד', 'בוחרים עם': 'בוחרים עַם', 'עם אחר': 'עַם אַחֵר', 'לעם חסון': 'לְעַם חָסוֹן', 'משמר': 'מִשְׁמָר'}
env = lambda f, k: next(l.split('=', 1)[1].strip() for l in (Path.home() / '.config/ai' / f).read_text().splitlines() if l.startswith(k + '='))
S = json.loads((HERE / 'script.json').read_text())
def spoken(t):
    for a, b in SPOKEN.items(): t = t.replace(a, b)
    return t
if '--check' in sys.argv:
    from google import genai
    from google.genai import types
    c = genai.Client(api_key=env('gemini.env', 'GEMINI_API_KEY')); parts = []
    for s in S: parts += [f"הקלטה {s['id']}:", types.Part.from_bytes(data=(OUT / f"{s['id']}.wav").read_bytes(), mime_type='audio/wav')]
    parts.append('תמלל כל הקלטה בעברית, מילה במילה, בדיוק מה שנאמר, בשורה נפרדת שמתחילה בשם ההקלטה. אחרי כל מילה שנהגתה לא נכון או בהטעמה שגויה הוסף סוגריים מרובעים עם תעתיק לטיני של מה שנשמע.')
    for i in range(6):
        try: print(c.models.generate_content(model=['gemini-3.8-flash', 'gemini-3.5-flash'][i % 2], contents=parts).text); break
        except Exception as e: print('ממתין', str(e)[:90]); time.sleep(15)
    sys.exit()
for s in S:
    f, k = OUT / f"{s['id']}.wav", OUT / f"{s['id']}.sha"; h = hashlib.sha1((VOICE + spoken(s['text']) + str(s.get('sec', ''))).encode()).hexdigest()
    if f.exists() and k.exists() and k.read_text() == h: continue
    ssml = f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="he-IL"><voice name="{VOICE}">{escape(spoken(s["text"]))}</voice></speak>'
    req = urllib.request.Request(f"https://{env('azure.env', 'AZURE_AI_REGION')}.tts.speech.microsoft.com/cognitiveservices/v1", data=ssml.encode(), headers={'Ocp-Apim-Subscription-Key': env('azure.env', 'AZURE_OPENAI_API_KEY'), 'Content-Type': 'application/ssml+xml', 'User-Agent': 'tts', 'X-Microsoft-OutputFormat': 'audio-48khz-192kbitrate-mono-mp3'})
    for i in range(6):
        try: data = urllib.request.urlopen(req, timeout=60).read(); break
        except Exception as e:
            if i == 5: raise
            print('ממתין', str(e)[:90]); time.sleep(5 * (i + 1))
    a = AudioSegment.from_file(io.BytesIO(data), format='mp3').set_channels(1).set_sample_width(2); l, r = silence.detect_leading_silence(a, -45), silence.detect_leading_silence(a.reverse(), -45); a = a[max(l - 50, 0):len(a) - max(r - 120, 0)]
    if s.get('sec'):  # אורך קבוע: שינוי של עשירית שנייה בקריינות מזיז את המשחק כולו למהלך אחר
        t = f.with_suffix('.tmp.wav'); a.export(t, format='wav'); subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', t, '-af', f"atempo={a.duration_seconds / s['sec']:.5f}", f], check=True); t.unlink()
        a = AudioSegment.from_file(f); n = round(s['sec'] * a.frame_rate) / a.frame_rate * 1000; a = (a + AudioSegment.silent(200, a.frame_rate))[:round(n)]
    a.export(f, format='wav'); k.write_text(h); print(s['id'], round(a.duration_seconds, 1), f"{len(s['text']) / a.duration_seconds:.1f} תווים לשנייה", flush=True)
d = {s['id']: AudioSegment.from_file(OUT / f"{s['id']}.wav").duration_seconds for s in S}; json.dump(d, open(HERE / 'out' / 'durations.json', 'w')); print('סך הכול', round(sum(d.values())), 'שניות')
