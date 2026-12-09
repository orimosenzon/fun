"""כתוביות אוטומטיות (בקשת יורם 9/12/2026, אישור אורי 10/12/2026).

המודל עצמו לא יורד בבדיקה: C.subtitles.fake מחזיר קטעים קבועים במקום Whisper, והבדיקה
מוודאת את כל השאר: הקול של הקטע שנבחר מפוענח, הזמנים מוזזים לתחילת הקטע, משפט ארוך
מתפצל לשתי שורות, הכיתובים נכנסים לרשימה הרגילה (ניתנים לעריכה), וריצה חוזרת מחליפה
את הקודמים במקום לערום אותם.

הרצה:  ./make_media.sh && python3 test_subtitles.py
"""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media"
URL = (HERE.parent / "index.html").as_uri()

fails = []
def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        fails.append(msg)

FAKE = """C.subtitles.fake = (samples, rate, offset) => {
  window.__fakeCalls = (window.__fakeCalls || []).concat([{ seconds: samples.length / rate, offset }]);
  return [
    { timestamp: [0.2, 2.0], text: '  Hello there.  ' },
    { timestamp: [2.0, 5.0], text: ' This is a long sentence that should be split into two subtitle lines, because it is far too long for one.' },
  ];
}"""

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=os.environ.get("HEADLESS", "1") == "1")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    page.evaluate("C.setLang('en')")
    page.set_input_files("#fileInput", str(MEDIA / "source.mp4"))
    page.wait_for_function("__clipper.dur > 0")
    dur = page.evaluate("__clipper.dur")
    page.evaluate("void (" + FAKE + ")")
    a, b = 1.0, min(7.0, dur - 0.5)
    page.evaluate(f"__clipper.selIn = {a}; __clipper.selOut = {b}")

    page.click("#btnSubsMain")
    page.wait_for_function("Object.values(__clipper.set.captions).flat().some((c) => c.auto)", timeout=30000)
    page.wait_for_function("!document.getElementById('btnSubsMain').disabled")
    calls = page.evaluate("window.__fakeCalls")
    check(len(calls) == 1 and abs(calls[0]["seconds"] - (b - a)) < 0.2 and abs(calls[0]["offset"] - a) < 0.01,
          f"the model heard the selected part only ({calls})")
    caps = page.evaluate("Object.values(__clipper.set.captions).flat().filter((c) => c.auto).sort((p, q) => p.a - q.a)")
    n = len(caps)
    check(n >= 3, f"the short sentence stays one line and the long one is split ({n} lines)")
    check(caps[0]["text"] == "Hello there." and abs(caps[0]["a"] - (a + 0.2)) < 0.02 and abs(caps[0]["b"] - (a + 2.0)) < 0.02,
          f"first line trimmed and shifted to the selection ({caps[0]})")
    long = caps[1:]
    check(all(len(c["text"]) <= 56 for c in long) and " ".join(c["text"] for c in long).replace("  ", " ") ==
          "This is a long sentence that should be split into two subtitle lines, because it is far too long for one.",
          "the long sentence is split without losing words")
    check(abs(long[0]["a"] - (a + 2.0)) < 0.02 and abs(long[-1]["b"] - (a + 5.0)) < 0.02
          and all(abs(long[i]["b"] - long[i + 1]["a"]) < 0.02 for i in range(len(long) - 1)),
          "the pieces share the sentence's time, one after the other")
    check(all(0.5 < c["y"] < 1 and c["x"] == 0.5 for c in caps), "subtitles sit at the bottom, centred")
    check(page.locator("#capList .cap-item").count() == n, "they appear in the captions list of the Text tab")
    check(page.evaluate("document.getElementById('btnSubsMain').textContent") == "CC Auto subtitles", "the button is back to its label")

    page.click("#btnSubsMain")
    page.wait_for_function("window.__fakeCalls.length === 2")
    page.wait_for_function("!document.getElementById('btnSubsMain').disabled")
    again = page.evaluate("Object.values(__clipper.set.captions).flat().filter((c) => c.auto)")
    check(len(again) == n and again[0]["id"] != caps[0]["id"], "a second run replaces the automatic lines instead of piling them up")
    check(not errors, f"no page errors ({errors})")
    browser.close()

print("FAILED: " + "; ".join(fails) if fails else "all subtitle checks passed")
raise SystemExit(1 if fails else 0)
