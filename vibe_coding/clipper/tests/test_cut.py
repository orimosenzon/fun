"""הסרת קטע מאמצע הסרטון.

מסמנים קטע לא רצוי, מאשרים, ומה שלפניו ומה שאחריו מתחבר לסרטון רציף וקצר יותר.
הבדיקה עוברת על הממשק (מצב הסרה, תגיות, עריכה והחזרה, מיזוג, רשימת הקטעים, ניגון שמדלג)
ואז מייצאת ובודקת בקובץ שהאורך התקצר ושמה שהוסר באמת לא שם. הסימון בקובץ הוא שני
כיתובים אדומים: אחד בתוך הקטע שהוסר (אסור שיופיע) ואחד אחריו (חייב להופיע, מוקדם יותר).

הרצה:  ./make_media.sh && python3 test_cut.py   (Chrome עם חלון, כמו test_e2e.py)
"""
import base64, os, subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
URL = (HERE.parent / "index.html").as_uri()

fails = []
def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        fails.append(msg)

def pixel(video, t, x, y, W, H):
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    i = (y * W + x) * 3
    return tuple(raw[i:i + 3])

def duration(video):
    return float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True).stdout.strip())

near = lambda c, ref, tol=45: all(abs(a - b) <= tol for a, b in zip(c, ref))
KEY = "source.mp4|30"
cuts = lambda page: page.evaluate(f"__clipper.set.cuts['{KEY}'] || []")
sel = lambda page: page.evaluate("[__clipper.selIn, __clipper.selOut]")
seek = lambda page, t: (page.evaluate(f"document.getElementById('srcVideo').currentTime = {t}"), page.wait_for_timeout(300))

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=os.environ.get("HEADLESS") == "1",
                                args=["--autoplay-policy=no-user-gesture-required"])
    page = browser.new_page(viewport={"width": 1600, "height": 775})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.goto(URL)
    page.wait_for_function("document.body.classList.contains('ready')")
    page.set_input_files("#fileInput", str(MEDIA / "source.mp4"))
    page.wait_for_function("window.__clipper.dur > 0")
    # בלי פתיחה, סיום, לוגו ודהייה, ורקע שחור מעל התמונה: קל לבדוק זמנים וצבעים בקובץ
    page.evaluate("Object.assign(__clipper.set.use, { intro: false, outro: false, logo: false }); __clipper.set.fades = false")
    page.click("[data-tab='format']")
    page.click('#platforms button[data-id="ig_reels"]')
    page.click("#segFill button[data-fill='color']")
    page.click('[data-frame="whole"]')
    page.fill("#inIn", "5"); page.press("#inIn", "Enter")
    page.fill("#inOut", "16"); page.press("#inOut", "Enter")

    print("מצב הסרה")
    seek(page, 8)
    page.click("#btnCutNew")
    check("cutting" in page.get_attribute("#cutBar", "class"), "השורה עוברת למצב הסרה")
    check(abs(sel(page)[0] - 8) < 0.01, f"הקטע להסרה מתחיל איפה שהסרטון עומד ({sel(page)})")
    check(page.evaluate("__clipper.cutEdit.clip") == [5, 16], "הקטע עצמו שמור בצד ולא השתנה")
    seek(page, 12)
    page.click("#btnSetOut")
    check(sel(page) == [8, 12], f"'סמן סוף' מסמן את סוף הקטע להסרה ({sel(page)})")
    page.click('[data-nudge="out:0.1"]'); page.click('[data-nudge="out:-0.1"]')
    check(abs(sel(page)[1] - 12) < 0.001, "כפתורי ההזזה פועלים על הקטע להסרה")
    # גרירה על הטיימליין במצב הסרה מסמנת קטע אחר להסרה, והקטע עצמו נשאר
    box = page.locator("#timeline").bounding_box()
    y = box["y"] + 24 + 18 + 30
    x_at = lambda tt: box["x"] + box["width"] * tt / 30
    page.mouse.move(x_at(9), y); page.mouse.down(); page.mouse.move(x_at(11), y, steps=6); page.mouse.up()
    s = sel(page)
    check(abs(s[0] - 9) < 0.3 and abs(s[1] - 11) < 0.3 and page.evaluate("__clipper.cutEdit.clip") == [5, 16],
          f"גרירה על הטיימליין מסמנת את מה שמסירים, לא את הקטע ({s})")
    page.fill("#inIn", "8"); page.press("#inIn", "Enter")
    page.fill("#inOut", "12"); page.press("#inOut", "Enter")
    page.click("#btnExport")
    page.wait_for_timeout(300)
    check(not page.evaluate("document.body.classList.contains('exporting')") and "Cancel" in page.inner_text("#toast"),
          "באמצע סימון אי אפשר לייצא: קודם מסיימים או מבטלים")
    page.screenshot(path=OUT / "cut_1_marking.png")
    page.click("#btnCutApply")
    check(cuts(page) == [[8, 12]], f"הקטע נרשם כמוסר ({cuts(page)})")
    check(sel(page) == [5, 16] and page.evaluate("__clipper.cutEdit") is None, "הבחירה חוזרת לקטע עצמו")
    check(page.inner_text("#selLen") == "0:07.00", f"אורך הקטע הוא מה שנשאר: 11 פחות 4 ({page.inner_text('#selLen')})")
    check("0:07" in page.inner_text("#dockSum"), "גם בסיכום שליד כפתור היצירה")
    check(page.locator(".cut-chip").count() == 1 and "0:08–0:12" in page.inner_text("#cutChips"), "תגית של הקטע שהוסר מעל הטיימליין")
    page.wait_for_timeout(300)
    page.screenshot(path=OUT / "cut_2_done.png")

    print("ניגון מדלג על מה שהוסר")
    seek(page, 7.4)
    page.click("#btnPlay")
    page.wait_for_timeout(1500)
    page.click("#btnPlay")
    t = page.evaluate("document.getElementById('srcVideo').currentTime")
    check(12 < t < 13.6, f"אחרי שנייה וחצי מ-7.4 הסרטון כבר אחרי הקטע שהוסר ({t:.2f})")

    print("שינוי, ביטול, מיזוג והחזרה")
    page.click(".cut-chip .cc-main")
    check(sel(page) == [8, 12] and cuts(page) == [], "לחיצה על התגית פותחת את הקטע לעריכה")
    page.keyboard.press("Escape")
    check(cuts(page) == [[8, 12]] and sel(page) == [5, 16], "Esc מבטל, והקטע נשאר מוסר כמו שהיה")
    seek(page, 6)
    page.click("#btnCutNew")
    page.fill("#inIn", "11"); page.press("#inIn", "Enter")
    page.fill("#inOut", "13"); page.press("#inOut", "Enter")
    page.click("#btnCutApply")
    check(cuts(page) == [[8, 13]], f"קטע חופף מתמזג עם הקודם ({cuts(page)})")
    page.click(".cut-chip .cc-x")
    check(cuts(page) == [] and page.inner_text("#selLen") == "0:11.00", "× מחזיר את הקטע לסרטון, והאורך חוזר")
    seek(page, 8)
    page.click("#btnCutNew")
    page.fill("#inOut", "12"); page.press("#inOut", "Enter")
    page.click("#btnCutApply")
    check(cuts(page) == [[8, 12]], "ושוב הוסר 8 עד 12, בשביל הייצוא")

    print("רשימת הקטעים")
    page.click("[data-tab='clips']")
    page.fill("#inBatch", "00.06 - 00.14\n00.09 - 00.11")
    page.wait_for_timeout(400)
    check(page.locator(".bitem").nth(0).locator(".bl").inner_text() == "0:04", "שורה שמכסה את הקטע שהוסר מתקצרת (8 שניות פחות 4)")
    check("bad" in page.locator(".bitem").nth(1).get_attribute("class"), "שורה שכולה בתוך הקטע שהוסר מסומנת כשגויה")
    page.click("#btnBatchDone")
    page.click("#btnBatchClear")

    print("ייצוא")
    cap = "{ font: 'montserrat', size: 6, bold: true, color: '#ffffff', style: 'box', bg: '#ff0000', x: 0.5, y: 0.17, text: 'Hello' }"
    page.evaluate(f"__clipper.set.captions['{KEY}'] = [{{ ...{cap}, id: 'a', a: 8.5, b: 11.5 }}, {{ ...{cap}, id: 'b', a: 13, b: 14 }}]")
    page.fill("#inIn", "5"); page.press("#inIn", "Enter")
    page.fill("#inOut", "16"); page.press("#inOut", "Enter")
    page.click("#btnExport")
    page.wait_for_function("!!window.__clipper.lastExport", timeout=60000)
    name = page.evaluate("__clipper.lastExport.name")
    b64 = page.evaluate("""async () => {
        const buf = new Uint8Array(await window.__clipper.lastExport.blob.arrayBuffer());
        let s = ''; for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
        return btoa(s);
    }""")
    stats = page.evaluate("window.__lastStats.map((s) => [s.from, s.to])")
    check(stats == [[5, 8], [12, 16]], f"הרצף שיוצא: 5 עד 8 ואז 12 עד 16 ({stats})")
    page.click("#btnResultClose")

    print("נשמר אחרי טעינה מחדש")
    page.wait_for_timeout(600)   # השמירה נדחית ב-400ms
    page.reload()
    page.wait_for_function("document.body.classList.contains('ready')")
    page.set_input_files("#fileInput", str(MEDIA / "source.mp4"))
    page.wait_for_function("window.__clipper.dur > 0")
    check(cuts(page) == [[8, 12]] and page.locator(".cut-chip").count() == 1, "הקטע שהוסר נשמר בדפדפן לאותה הקלטה")
    page.click(".cut-chip .cc-x")
    page.evaluate(f"delete __clipper.set.captions['{KEY}']")
    page.wait_for_timeout(600)
    check(not errors, f"אין שגיאות JS ({errors[:3]})")
    browser.close()

out = OUT / ("cut_" + name)
out.write_bytes(base64.b64decode(b64))
d = duration(out)
check(abs(d - 7) < 0.5, f"הקובץ באורך 7 שניות: 11 פחות 4 שהוסרו ({d:.2f})")
W, H = 1080, 1920
X, Y = W // 2, 274   # הפס העליון של תיבת הכיתוב, כמו ב-test_captions.py
samples = {t: pixel(out, t, X, Y, W, H) for t in (0.5, 1.5, 2.5, 3.5, 4.6, 6.2)}
print("  פיקסלים:", samples)
# מקור 5–8 הוא שניות 0–3 בקובץ, ומקור 12–16 הוא שניות 3–7. הכיתוב של 13–14 אמור להופיע ב-4–5
check(all(near(samples[t], (0, 0, 0)) for t in (0.5, 1.5, 2.5, 3.5)), "הכיתוב שבתוך הקטע שהוסר לא מופיע בכלל")
check(near(samples[4.6], (178, 0, 0)), f"הכיתוב שאחרי הקטע מופיע 4 שניות מוקדם יותר, בשנייה 4.6 ({samples[4.6]})")
check(near(samples[6.2], (0, 0, 0)), "ונעלם בזמן")

print("נכשלו:" if fails else "הכול עבר", *fails, sep="\n  ")
raise SystemExit(1 if fails else 0)
