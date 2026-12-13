#!/usr/bin/env python3
"""The audio guide: a spoken minute about every place, in Hebrew and in English.

A place in the app carries a summary of some 150 characters, cut in the middle
and written to be read. This script turns the place's full pardespedia article
into something to be listened to, and then into sound:

    fetch     the article's wikitext              -> .cache/audio/src/
    script    a spoken script, he + en (an LLM)   -> audio/scripts/<id>.json   (in git)
    speak     the script read aloud (TTS)         -> .cache/audio/out/<lang>/
    upload    the sound files                     -> R2 bucket derech-kitzur-audio
    publish   which place has what                -> data/audio.json (+ the texts)
                                                     in the data repo, and the
                                                     copy in web/data/

    python3 build_audio.py all                 # every step, only what changed
    python3 build_audio.py script --only pp-בית_הראשונים --force
    python3 build_audio.py speak --limit 20

Every step is incremental and keyed by a hash of what went into it: an article
that did not change is not rewritten, a script that did not change is not read
again, a file already in the bucket is not uploaded twice. The sound file's
name carries the hash of the very text that was spoken, so a file never changes
under its name and the app may cache it for ever.

The scripts are the part worth reading, so they live in git, one file a place.
Edit `he` or `en` by hand and set "edited": true - the script step then leaves
the file alone, and `speak` reads the corrected text.

`audio/lexicon.json` holds spellings the voice gets wrong, mapped to a pointed
spelling it gets right. It is applied to what is spoken only, never to the
text the app shows.

Costs nothing out of pocket: the LLM and the voice are both Azure, on the
Founders Hub credit (see ~/.config/ai/azure.env). MAX_CHARS stops a run that
would speak more than was meant.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache" / "audio"
SRC = CACHE / "src"
OUT = CACHE / "out"
SCRIPTS = HERE / "audio" / "scripts"
LEXICON = HERE / "audio" / "lexicon.json"
UPLOADED = CACHE / "uploaded.json"          # keys known to be in the bucket

DATA_RAW = "https://raw.githubusercontent.com/orimosenzon/derech-kitzur-data/main/"
WIKI_API = "https://pardespedia.info/api.php"
BUCKET = "derech-kitzur-audio"
UA = "derech-kitzur-audio/1.0"

LLM_MODEL = "gpt-5.4-mini"
VOICES = {
    "he": {"name": "עברית", "locale": "he-IL", "voice": "he-IL-Hila:DragonLatestNeural"},
    "en": {"name": "English", "locale": "en-US", "voice": "en-US-Andrew:DragonHDLatestNeural"},
}
MP3 = "audio-24khz-48kbitrate-mono-mp3"
MAX_CHARS = 900_000                         # spoken characters in one run
PROMPT_VERSION = 5                          # bump to rewrite every script


# ---------- small things ----------

def sha(text, n=8):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def key_of(item_id):
    """A file-safe name for an item: ids hold Hebrew, spaces and an ampersand."""
    return sha(item_id, 10)


def slug(item_id):
    return re.sub(r"[^\w\-]+", "_", item_id, flags=re.UNICODE).strip("_")


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout).read()


def pool(fn, items, workers, label):
    """Run fn over items on a few threads; report failures and carry on."""
    done = failed = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(fn, it): it for it in items}
        for fut in cf.as_completed(futures):
            try:
                fut.result()
                done += 1
            except Exception as err:                       # noqa: BLE001
                failed += 1
                print(f"  ✗ {label} {futures[fut]}: {str(err)[:200]}", flush=True)
            if (done + failed) % 25 == 0:
                print(f"  {label}: {done + failed}/{len(items)}", flush=True)
    print(f"{label}: {done} בוצעו, {failed} נכשלו", flush=True)
    return failed


# ---------- the places ----------

def places(args):
    """The pardespedia places, as the app has them now (pins moved from the app
    included), each as {id, name, group, cats, note, url}."""
    try:
        doc = json.loads(get(DATA_RAW + "data/places.json"))
    except Exception:                                      # noqa: BLE001
        doc = load(HERE / "web/data/places.json")
        print("ריפו הנתונים לא ענה, משתמש בעותק המקומי", flush=True)
    rows = [p for p in doc["places"] if p.get("url")]
    if args.only:
        want = set(args.only)
        rows = [p for p in rows if p["id"] in want or slug(p["id"]) in want or p["name"] in want]
    if args.limit:
        rows = rows[:args.limit]
    return rows


# ---------- fetch: the article ----------

def strip_nested(text, opener, closer, keep=None):
    """Remove opener…closer spans, nesting included. `keep(inner)` may return
    a replacement."""
    out, depth, start, i = [], 0, 0, 0
    n, lo, lc = len(text), len(opener), len(closer)
    while i < n:
        if text.startswith(opener, i):
            if depth == 0:
                out.append(text[start:i])
                start = i
            depth += 1
            i += lo
        elif text.startswith(closer, i) and depth:
            depth -= 1
            i += lc
            if depth == 0:
                inner = text[start + lo:i - lc]
                out.append(keep(inner) if keep else "")
                start = i
        else:
            i += 1
    out.append(text[start:])                                # an unclosed opener stays as text
    return "".join(out)


def template(inner):
    """What a {{template}} leaves behind: an address, an infobox's facts, or nothing."""
    parts = [p.strip() for p in inner.split("|")]
    name = parts[0]
    if name == "מפה" and len(parts) > 1:
        return parts[1]
    fields = [p for p in parts[1:] if "=" in p]
    if len(fields) >= 2:                                    # an infobox
        lines = []
        for f in fields:
            k, v = (s.strip() for s in f.split("=", 1))
            if v and k not in ("מיקום", "תמונה", "כיתוב", "מפה", "קואורדינטות"):
                lines.append(f"{k}: {v}")
        return "\n".join(lines) + "\n"
    return ""


def clean(wikitext):
    """Wikitext to something an LLM reads without wading: no references, no
    files, no tables, links as their text."""
    t = wikitext
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"<ref[^>/]*/>", "", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    t = re.sub(r"<gallery.*?</gallery>", "", t, flags=re.S)
    t = strip_nested(t, "{|", "|}")
    t = re.sub(r"<youtube.*?</youtube>", "", t, flags=re.S | re.I)
    t = strip_nested(t, "[[", "]]", lambda s: "" if re.match(r"(קובץ|תמונה|File|Image|קטגוריה|Category)\s*:", s)
                     else s.split("|")[-1])
    for _ in range(6):                                      # innermost templates first
        t, n = re.subn(r"\{\{([^{}]*)\}\}", lambda m: template(m.group(1)), t)
        if not n:
            break
    t = strip_nested(t, "[[", "]]", lambda s: "" if re.match(r"(קובץ|תמונה|File|Image|קטגוריה|Category)\s*:", s)
                     else s.split("|")[-1])
    t = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\]", "", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"'{2,}", "", t).replace("(מפה)", "")
    t = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\n## \1", t, flags=re.M)
    # what a listener has no use for
    t = re.split(r"\n## (קישורים חיצוניים|הערות שוליים|ראו גם|לקריאה נוספת|מקורות)\b", t)[0]
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def fetch_one(place, force=False):
    path = SRC / f"{key_of(place['id'])}.json"
    if path.exists() and not force:
        return
    title = urllib.parse.unquote(place["url"].split("/wiki/", 1)[1]).replace("_", " ")
    q = urllib.parse.urlencode({"action": "query", "prop": "revisions", "rvprop": "content",
                                "rvslots": "main", "titles": title, "redirects": 1,
                                "format": "json", "formatversion": 2})
    page = json.loads(get(f"{WIKI_API}?{q}"))["query"]["pages"][0]
    text = clean(page["revisions"][0]["slots"]["main"]["content"]) if "revisions" in page else ""
    save(path, {"id": place["id"], "title": title, "text": text, "hash": sha(text)})
    time.sleep(0.15)                                        # it is a small wiki


def step_fetch(args):
    rows = places(args)
    todo = [p for p in rows if args.force or not (SRC / f"{key_of(p['id'])}.json").exists()]
    print(f"fetch: {len(todo)} ערכים למשוך מתוך {len(rows)}", flush=True)
    pool(lambda p: fetch_one(p, args.force), todo, 3, "fetch")


# ---------- script: what the voice will say ----------

SYSTEM_HE = """אתה כותב תסריטים למדריך קולי של המושבה פרדס חנה-כרכור. אדם הולך ברחוב עם טלפון ושומע דקה על מקום שנמצא לידו. אתה מקבל ערך מפרדספדיה, הוויקי המקומי, ומחזיר תסריט להקראה בעברית.

כללים:
1. רק עובדות שכתובות בערך. אסור להוסיף ידע משלך, להשלים פרטים או לנחש. אם הערך קצר, התסריט קצר. שניים או שלושה משפטים זה בסדר גמור.
2. אורך: ערך עשיר מקבל 100 עד 130 מילים, ערך דל מקבל כמה שיש בו. לעולם לא יותר מ-130 מילים.
3. המשפט הראשון אומר את שם המקום ומה הוא, ועומד בפני עצמו. לא לפתוח ב"ברוכים הבאים" ולא ב"אתם עומדים". המאזין יכול להיות ליד המקום או רחוק ממנו, ולכן לא טוענים דבר על המיקום שלו ולא משתמשים במילה "כאן".
4. לספר ולא למנות. לבחור שניים עד ארבעה דברים מעניינים ולספר אותם כמו מדריך מקומי שאוהב את המקום: מי בנה, מה קרה, למה קוראים לו כך, מה השתנה. סיפור אנושי או פרט מפתיע עדיפים על רצף תאריכים. לא לדחוס את כל הערך.
5. שפה מדוברת וברורה: משפטים קצרים, פעלים פעילים, מילים פשוטות. לא "נמנה עם", "מאופיין ב", "הינו", "מהווה".
6. לכתוב לאוזן: בלי סוגריים, בלי רשימות, בלי כותרות, בלי מקף ארוך, בלי נקודתיים, בלי מירכאות ציטוט. לפתוח קיצורים למילים מלאות: ע"ש נכתב על שם, רח' נכתב רחוב, קק"ל נכתב קרן קיימת, כיתות א' וב' נכתב כיתות אלף ובית. ראשי תיבות שנהגים כמילה נשארים: צה"ל, פיק"א, נח"ל.
7. שנה כותבים בארבע ספרות: בשנת 1930, ב-1948, משנת 2019. כל מספר אחר כותבים במילים ולא בספרות, במין הדקדוקי הנכון: שלושה בתים, שתי כיתות, מחנה שמונים, בשישה באפריל, עשר משפחות.
8. לא למסור שעות פתיחה, טלפונים, מחירים, כתובות אינטרנט, מספרי בית, גוש וחלקה או מספר אתר בנספח השימור. שם הרחוב מותר.
9. עסק או מסעדה: מה המקום ומה מיוחד בו, בטון ענייני ולא פרסומי. בלי שבחים שלא כתובים בערך.
10. לא להזכיר את פרדספדיה, את הערך או את עצמך. לא לסיים בהזמנה לבקר, בשאלה או בסיכום.

להחזיר JSON בלבד: {"he": "התסריט"}"""

SYSTEM_EN = """You write scripts for an audio guide to Pardes Hanna-Karkur, a town in northern Israel. A visitor walks down the street with a phone and hears a minute about a place nearby. You get the Hebrew script for a place, and the Hebrew article it was written from. Write the English script.

Rules:
1. Same content as the Hebrew script. Do not add facts. You may use the article only to get a name or a detail right.
2. Rewrite, do not translate word for word: natural spoken English, short sentences, the voice of a local guide telling a story. At most 140 words.
3. The listener does not know the town and reads no Hebrew. Latin letters only: never leave a Hebrew letter in the text. Transliterate names the way Israelis say them (Derech HaBanim, HaDekalim Street, Beit HaRishonim, Urvot HaOmanim), plain ASCII, no diacritics. Translate a name when the meaning helps, once: "Gan HaTziporim, the Bird Garden".
4. Explain a local term in half a sentence the first time it appears: moshava (a farming village of the early Zionist settlers; Pardes Hanna-Karkur still calls itself one), PICA (Baron Rothschild's Jewish Colonization Association, which founded Pardes Hanna), ma'abara (a 1950s transit camp for new immigrants), Nahal (an army corps that combined service with farming). Say "the town" more often than "the moshava".
5. The first sentence names the place and says what it is. Make no claim about where the listener is: no "here", no "in front of you".
6. Years and numbers in digits. No opening hours, phones, prices, web addresses, house numbers.
7. No brackets, lists, headings, dashes or quotation marks. Do not mention the article, the script or yourself. Do not end with an invitation to visit.

Return JSON only: {"en": "the script"}"""

EXAMPLE_HE = "בית הראשונים הוא המוזיאון והארכיון של פרדס חנה-כרכור. הבית הקטן הזה, בן קומה אחת, הוא אחד הוותיקים במושבה. חברת פיק\"א בנתה אותו בשנת אלף תשע מאות ושלושים, והוא היה גן הילדים הראשון של פרדס חנה. אבל גן ילדים היה רק ההתחלה. למדו בו גם ילדי כיתות אלף ובית, עד שנבנה בית הספר אלונים. כמה חודשים אחרי שהמושבה נוסדה הביאו אליו ספר תורה, והוא שימש גם בית כנסת. פעמיים בשנה התכנסו בו תושבי המושבה לאספה הכללית, ואחר כך פעלה בו הספרייה הציבורית. בשנת אלף תשע מאות ושמונים הוחלט להקדיש את הבית לתולדות המושבה. היום שמורים בו עשרות אלפי מסמכים, תצלומים ומפות, ומתנדבים מפעילים אותו."
EXAMPLE_EN = "Beit HaRishonim, the Founders' House, is the museum and archive of Pardes Hanna-Karkur. This small, single-story house is one of the oldest in town. It was built in 1930 by PICA, Baron Rothschild's Jewish Colonization Association, which founded Pardes Hanna, and it was the town's very first kindergarten. But a kindergarten was only the beginning. First and second graders studied in it too, until the elementary school was finished. A few months after the town was founded, a Torah scroll was brought in, and the house doubled as a synagogue. Twice a year the residents gathered in it for their general assembly, and later it became the public library. In 1980 the house was dedicated to the town's history. Today it holds tens of thousands of documents, photographs and maps, and it is run by volunteers."


def tidy(text):
    """What must not reach the voice, whatever the model was told."""
    t = text.replace("—", ", ").replace("–", "-").replace("״", '"').replace("׳", "'")
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"[*_#`]", "", t)
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*,", ",", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def faults(text, lang):
    """Why a script cannot be spoken as it is; empty when it can. The model is
    shown these and asked again."""
    out = []
    words = len(text.split())
    if lang == "he":
        if re.search(r"\d", re.sub(r"(?<!\d)(1[0-9]|20)\d\d(?!\d)", "", text)):
            out.append("יש ספרות שאינן שנה. רק שנה נכתבת בספרות, כל מספר אחר נכתב במילים.")
        if re.search(r"[()\[\]:;]", text):
            out.append("יש סוגריים, נקודתיים או נקודה-פסיק.")
        if re.search(r"\bכאן\b", text):
            out.append("המילה כאן אסורה, המאזין אולי רחוק מהמקום.")
        if re.search(r"(?<![א-ת])[א-ת]'(?![א-ת])", text):
            out.append("אות עם גרש (כמו א'). לכתוב את שם האות או את המילה המלאה.")
        if words > 145:
            out.append(f"{words} מילים, המקסימום 130.")
    else:
        if re.search(r"[֐-׿]", text):
            out.append("There are Hebrew letters in the text. Latin letters only.")
        if re.search(r"[^\x00-\x7f]", re.sub(r"[֐-׿]", "", text)):
            out.append("Non-ASCII characters. Plain ASCII only, no diacritics.")
        if re.search(r"[()\[\];]", text):
            out.append("Brackets or semicolons.")
        if re.search(r"\bhere\b", text, flags=re.I):
            out.append('The word "here" is not allowed: the listener may be far from the place.')
        if words > 160:
            out.append(f"{words} words, the limit is 140.")
    if len(text) < 40:
        out.append("too short")
    return out


def ask(system, turns, field, lang):
    """One script out of the model, asked again with its faults until it has
    none or three tries are spent; the last try is kept either way."""
    import ai_azure
    messages = [{"role": "system", "content": system}, *turns]
    text, last = None, None
    for attempt in range(5):
        try:
            resp = ai_azure.client().chat.completions.create(
                model=LLM_MODEL, messages=messages, max_completion_tokens=2500,
                response_format={"type": "json_object"})
            raw = resp.choices[0].message.content
            text = tidy(json.loads(raw)[field])
        except Exception as err:                           # noqa: BLE001
            last = err
            time.sleep(4 * (attempt + 1))
            continue
        bad = faults(text, lang)
        if not bad or attempt >= 2:
            return text, bad
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": ("לתקן ולהחזיר שוב את כל התסריט: " if lang == "he"
                                                  else "Fix and return the whole script again: ")
                      + " ".join(bad)}]
    if text is None:
        raise last
    return text, faults(text, lang)


def script_one(place, force=False):
    src = load(SRC / f"{key_of(place['id'])}.json")
    if src is None:
        raise RuntimeError("אין מקור, להריץ fetch")
    path = SCRIPTS / f"{slug(place['id'])}.json"
    old = load(path)
    article = src["text"][:14000]
    material = article if len(article) > 80 else (place.get("note") or "")
    if len(material) < 40:
        raise RuntimeError("אין מספיק חומר לתסריט")
    stamp = sha(f"{PROMPT_VERSION}|{LLM_MODEL}|{material}")
    if old and not force and (old.get("edited") or old.get("source") == stamp):
        return
    head = (f"שם המקום: {place['name']}\nקבוצה: {place.get('group') or ''}\n"
            f"קטגוריות: {', '.join(place.get('cats') or [])}")
    he, bad_he = ask(SYSTEM_HE, [
        {"role": "user", "content": "דוגמה לסגנון ולאורך בלבד (בית הראשונים):\n"
                                    + json.dumps({"he": EXAMPLE_HE}, ensure_ascii=False)},
        {"role": "assistant", "content": "הבנתי את הסגנון. שלח את הערך."},
        {"role": "user", "content": f"{head}\n\nהערך:\n{material}"},
    ], "he", "he")
    en, bad_en = ask(SYSTEM_EN, [
        {"role": "user", "content": "An example of the style and length only (Beit HaRishonim):\n"
                                    + json.dumps({"en": EXAMPLE_EN})},
        {"role": "assistant", "content": "Understood. Send the place."},
        {"role": "user", "content": f"{head}\n\nThe Hebrew script:\n{he}\n\nThe article:\n{material[:6000]}"},
    ], "en", "en")
    doc = {"id": place["id"], "name": place["name"], "source": stamp,
           "model": LLM_MODEL, "he": he, "en": en}
    if bad_he or bad_en:
        doc["faults"] = bad_he + bad_en                    # for a person to look at
    save(path, doc)


def step_script(args):
    import ai_azure
    ai_azure.load()
    rows = places(args)
    print(f"script: {len(rows)} מקומות", flush=True)
    pool(lambda p: script_one(p, args.force), rows, 6, "script")


# ---------- speak: the script read aloud ----------

UNITS = ["", "אחת", "שתיים", "שלוש", "ארבע", "חמש", "שש", "שבע", "שמונה", "תשע"]
TEENS = ["עשר", "אחת עשרה", "שתים עשרה", "שלוש עשרה", "ארבע עשרה", "חמש עשרה",
         "שש עשרה", "שבע עשרה", "שמונה עשרה", "תשע עשרה"]
TENS = ["", "", "עשרים", "שלושים", "ארבעים", "חמישים", "שישים", "שבעים", "שמונים", "תשעים"]
HUNDREDS = ["", "מאה", "מאתיים", "שלוש מאות", "ארבע מאות", "חמש מאות", "שש מאות",
            "שבע מאות", "שמונה מאות", "תשע מאות"]


def year_words(n):
    """1930 -> אלף תשע מאות ושלושים. A year is the one number a script keeps in
    digits: the model that writes the scripts turned 2019 into "nineteen
    nineteen" once too often, and the screen reads better with digits anyway."""
    parts = [{1: "אלף", 2: "אלפיים"}[n // 1000], HUNDREDS[n // 100 % 10]]
    rest = n % 100
    if 10 <= rest < 20:
        parts.append(TEENS[rest - 10])
    else:
        parts += [TENS[rest // 10], UNITS[rest % 10]]
    parts = [p for p in parts if p]
    if len(parts) > 1:
        parts[-1] = "ו" + parts[-1]
    return " ".join(parts)


def spoken(text, lang):
    """The text as the voice gets it: years in words, and the lexicon's pointed
    spellings in."""
    if lang == "he":
        year = r"(?<!\d)((?:1[0-9]|20)\d\d)(?!\d)"
        text = re.sub(year + r"\s*-\s*" + year, r"\1 עד \2", text)
        text = re.sub(r"(?<=[א-ת])-(?=(?:1[0-9]|20)\d\d(?!\d))", "", text)      # ב-1930 -> באלף
        text = re.sub(year, lambda m: year_words(int(m.group(1))), text)
    for plain, pointed in (load(LEXICON, {}).get(lang) or {}).items():
        text = text.replace(plain, pointed)
    return text


def clip_name(item_id, lang, text):
    v = VOICES[lang]["voice"]
    return f"{key_of(item_id)}-{sha(v + '|' + spoken(text, lang))}"


def azure_tts(text, lang):
    import ai_azure
    env = ai_azure.load()
    v = VOICES[lang]
    ssml = (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{v["locale"]}">'
            f'<voice name="{v["voice"]}">{escape(text)}</voice></speak>')
    req = urllib.request.Request(
        f"https://{env['AZURE_AI_REGION']}.tts.speech.microsoft.com/cognitiveservices/v1",
        data=ssml.encode("utf-8"),
        headers={"Ocp-Apim-Subscription-Key": env["AZURE_OPENAI_API_KEY"],
                 "Content-Type": "application/ssml+xml", "User-Agent": UA,
                 "X-Microsoft-OutputFormat": MP3})
    last = None
    for attempt in range(6):
        try:
            data = urllib.request.urlopen(req, timeout=180).read()
            if len(data) < 2000:
                raise ValueError("קובץ קול ריק")
            return data
        except Exception as err:                           # noqa: BLE001
            last = err
            time.sleep(5 * (attempt + 1))
    raise last


def seconds(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return round(float(out.strip()), 1)


def scripts(args):
    rows = []
    want = set(args.only or [])
    for path in sorted(SCRIPTS.glob("*.json")):
        doc = load(path)
        if not doc or (want and doc["id"] not in want and path.stem not in want and doc["name"] not in want):
            continue
        rows.append(doc)
    return rows[:args.limit] if args.limit else rows


def step_speak(args):
    jobs = []
    for doc in scripts(args):
        for lang in VOICES:
            name = clip_name(doc["id"], lang, doc[lang])
            path = OUT / lang / f"{name}.mp3"
            if args.force or not path.exists():
                jobs.append((doc, lang, path))
    chars = sum(len(d[lang]) for d, lang, _ in jobs)
    print(f"speak: {len(jobs)} קטעים, {chars:,} תווים", flush=True)
    if chars > MAX_CHARS:
        sys.exit(f"מעל התקרה של {MAX_CHARS:,} תווים להרצה. להריץ עם --limit, או להעלות את MAX_CHARS בכוונה.")

    def one(job):
        doc, lang, path = job
        data = azure_tts(spoken(doc[lang], lang), lang)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    pool(one, jobs, 4, "speak")


# ---------- upload: the bucket ----------

def wrangler_remote():
    """Wrangler 4 writes to a local stand-in unless told --remote; wrangler 3
    writes to the real bucket and does not know the flag."""
    out = subprocess.run(["npx", "wrangler", "--version"], cwd=HERE / "worker",
                         capture_output=True, text=True).stdout
    m = re.search(r"(\d+)\.\d+\.\d+", out)
    return ["--remote"] if m and int(m.group(1)) >= 4 else []


def step_upload(args):
    known = set(load(UPLOADED, []))
    remote = wrangler_remote()
    jobs = []
    for doc in scripts(args):
        for lang in VOICES:
            name = clip_name(doc["id"], lang, doc[lang])
            path = OUT / lang / f"{name}.mp3"
            key = f"{lang}/{name}.mp3"
            if path.exists() and (args.force or key not in known):
                jobs.append((key, path))
    print(f"upload: {len(jobs)} קבצים", flush=True)

    def one(job):
        key, path = job
        last = None
        for attempt in range(4):
            r = subprocess.run(["npx", "wrangler", "r2", "object", "put", f"{BUCKET}/{key}",
                                "--file", str(path), "--content-type", "audio/mpeg", *remote],
                               cwd=HERE / "worker", capture_output=True, text=True)
            if r.returncode == 0:
                known.add(key)
                return
            last = (r.stderr or r.stdout)[-300:]
            time.sleep(3 * (attempt + 1))
        raise RuntimeError(last)

    try:
        pool(one, jobs, 6, "upload")
    finally:
        save(UPLOADED, sorted(known))


# ---------- publish: what the app reads ----------

def step_publish(args):
    from data_repo import publish_json
    known = set(load(UPLOADED, []))
    items, texts = {}, {lang: {} for lang in VOICES}
    for doc in scripts(argparse.Namespace(only=None, limit=None)):
        entry = {}
        for lang in VOICES:
            name = clip_name(doc["id"], lang, doc[lang])
            path = OUT / lang / f"{name}.mp3"
            if path.exists() and (args.dry or f"{lang}/{name}.mp3" in known):
                entry[lang] = [name, seconds(path)]
                texts[lang][doc["id"]] = doc[lang]
        if entry:
            items[doc["id"]] = entry
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index = {"version": 1, "updated": now,
             "langs": {k: {"name": v["name"]} for k, v in VOICES.items()},
             "items": items}
    # The copy beside the app, which `?local` reads. A dry run stops here, and
    # lists every clip on this disk whether or not it is in the bucket yet.
    seed = HERE / "web" / "data"
    save(seed / "audio.json", index)
    for lang in VOICES:
        save(seed / f"audio_{lang}.json", {"version": 1, "updated": now, "texts": texts[lang]})
    if args.dry:
        print(f"publish (יבש): {len(items)} מקומות, נכתב ל-{seed}", flush=True)
        return
    print("audio.json:", publish_json("data/audio.json", index,
                                      f"מדריך קולי: {len(items)} מקומות", compact=True))
    for lang in VOICES:
        print(f"audio_{lang}.json:", publish_json(
            f"data/audio_{lang}.json", {"version": 1, "updated": now, "texts": texts[lang]},
            f"מדריך קולי: התסריטים ({VOICES[lang]['name']})", compact=True))


STEPS = {"fetch": step_fetch, "script": step_script, "speak": step_speak,
         "upload": step_upload, "publish": step_publish}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--only", nargs="+", help="מזהי מקומות, שמות או שמות קובצי תסריט")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry", action="store_true", help="publish: רק לעותק שליד האפליקציה, לא לריפו הנתונים")
    args = ap.parse_args()
    for name in (STEPS if args.step == "all" else [args.step]):
        STEPS[name](args)


if __name__ == "__main__":
    main()
