"""שאל את קלוד: הכפתור, קוד הגישה, שליחה עם צילום מסך, תשובה שמגיעה, והנקודה על הכפתור.

השרת האמיתי (Cloudflare Worker) לא נוגעים בו: הבדיקה מחליפה אותו בשרת מדומה בתוך הדפדפן (page.route),
כדי לא לכתוב הודעות לשיחה האמיתית.

הרצה:  python3 test_ask.py   (צריך שרת: cd .. && python3 -m http.server 8765 --bind 127.0.0.1)
"""
import json, os
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
URL = os.environ.get("CLIPPER_URL", "http://127.0.0.1:8765/index.html")
GOOD = "amber-cedar-1234"

fails = []
def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        fails.append(msg)

msgs, posts = [], []

def api(route):
    req = route.request
    hdr = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*", "Content-Type": "application/json"}
    if req.method == "OPTIONS":
        return route.fulfill(status=204, headers=hdr)
    if req.headers.get("x-ask-key") != GOOD:
        return route.fulfill(status=401, headers=hdr, body='{"error":"bad key"}')
    if req.method == "GET":
        return route.fulfill(headers=hdr, body=json.dumps({"messages": msgs}))
    b = json.loads(req.post_data)
    posts.append(b)
    m = {"id": f"m{len(msgs)}", "text": b["text"], "created": "2026-12-06T10:00:00Z", "status": "new",
         "reply": None, "replied": None, "has_image": 1 if b.get("image") else 0}
    msgs.append(m)
    return route.fulfill(headers=hdr, body=json.dumps({"message": m}))

PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP4z8CAFWEXHbQSACj/P8Fu7N9hAAAAAElFTkSuQmCC")

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=os.environ.get("HEADLESS", "1") == "1")
    page = browser.new_page(viewport={"width": 1400, "height": 860})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("https://clipper-ask.orimosenzon.workers.dev/**", api)
    page.goto(URL)
    page.wait_for_function("document.body.classList.contains('ready')")

    print("כפתור וקוד גישה")
    check(page.is_visible("#btnAsk"), "הכפתור Ask Claude בסרגל העליון")
    page.click("#btnAsk")
    check(page.is_visible("#askGate") and not page.is_visible("#askMain"), "בלי קוד: מבקש קוד")
    page.fill("#askCode", "wrong-code")
    page.click("#askCodeSave")
    page.wait_for_selector("#askCodeErr:not([hidden])")
    check(page.is_visible("#askCodeErr"), "קוד שגוי: הודעת שגיאה")
    page.fill("#askCode", GOOD)
    page.click("#askCodeSave")
    page.wait_for_selector("#askMain:not([hidden])")
    check(page.is_visible("#askText"), "קוד נכון: אפשר לכתוב")
    check("No messages" in page.inner_text("#askThread"), "שיחה ריקה")

    print("שליחה")
    page.fill("#askText", "Where is the soft fade option?")
    page.press("#askText", " ")    # רווח בתוך תיבת הטקסט לא מפעיל ניגון
    check(page.evaluate("document.getElementById('srcVideo').paused"), "רווח בתיבה לא מנגן")
    page.set_input_files("#askShotFile", files=[{"name": "s.png", "mimeType": "image/png",
                                                  "buffer": __import__("base64").b64decode(PNG)}])
    page.wait_for_selector("#askShotPrev:not([hidden])")
    check(True, "צילום המסך מוצג לפני השליחה")
    page.screenshot(path=str(OUT / "ask_compose.png"))
    page.click("#askSend")
    page.wait_for_function("document.getElementById('askStatus').textContent.includes('Sent')")
    check(len(posts) == 1, "נשלחה בקשה אחת")
    b = posts[0]
    check(b["text"].startswith("Where is the soft fade option?"), "הטקסט נשלח")
    check(b["image"].startswith("data:image/jpeg;base64,"), "צילום המסך נשלח כ-JPEG")
    check(b["context"]["version"].startswith("v 20"), f"הגרסה בהקשר ({b['context']['version']})")
    check(b["context"]["window"] == "1400x860", "גודל החלון בהקשר")
    check("Claude will answer" in page.inner_text("#askThread"), "ממתין לתשובה")
    check(page.input_value("#askText") == "" and page.is_hidden("#askShotPrev"), "התיבה התרוקנה")

    print("תשובה")
    page.click("#askClose")
    msgs[0].update(status="done", reply="It is in **Format**, card File.", replied="2026-12-06T10:05:00Z")
    page.evaluate("C.ask.load(true)")
    page.wait_for_function("document.getElementById('btnAsk').classList.contains('unread')")
    check(True, "נקודה על הכפתור כשהגיעה תשובה")
    page.click("#btnAsk")
    page.wait_for_function("document.getElementById('askThread').innerText.includes('It is in')")
    check(page.inner_html("#askThread").count("<b>Format</b>") == 1, "הדגשה בתשובה")
    check(not page.evaluate("document.getElementById('btnAsk').classList.contains('unread')"), "הנקודה נעלמת אחרי פתיחה")
    page.screenshot(path=str(OUT / "ask_thread.png"))

    print("עברית")
    page.click("#askClose")
    page.click("#btnLang")
    check("שאל את קלוד" in page.inner_text("#btnAsk"), "הכפתור בעברית")
    page.click("#btnAsk")
    check("קלוד" in page.inner_text("#askThread"), "השיחה בעברית")
    page.screenshot(path=str(OUT / "ask_he.png"))
    page.click("#askClose"); page.click("#btnLang")

    check(not errors, "בלי שגיאות JS " + "; ".join(errors[:3]))
    browser.close()

print("\nOK" if not fails else f"\n{len(fails)} FAILED")
raise SystemExit(1 if fails else 0)
