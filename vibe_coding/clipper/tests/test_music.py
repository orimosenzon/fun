"""מוזיקת רקע (בקשה מ-9/12/2026): שיר שנבחר לכל סרטון ומתנגן בשקט מתחת לדיבור.

מייצאים קטע של 4 שניות עם music.mp3 (צליל 1320Hz באורך 3 שניות, כך שגם הלולאה נבדקת)
ובלעדיו, ובודקים בקול של הקובץ: עם מוזיקה יש 1320Hz לצד ה-440Hz של המקור, ובלי אין.
הפתיחה והסיום כבויים כדי שהצלילים שלהם לא יתערבבו בבדיקה.

הרצה:  ./make_media.sh && python3 test_music.py
"""
import base64, functools, http.server, os, subprocess, sys, threading
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
PORT = 8771

fails = []
def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        fails.append(msg)

def tones(path, t0, t1):
    """עוצמה יחסית של 440Hz ו-1320Hz בקטע [t0, t1] של הקול"""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(path),
                          "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    hz = np.fft.rfftfreq(len(x), 1 / 16000)
    band = lambda f: spec[(hz > f - 15) & (hz < f + 15)].max()
    return band(440), band(1320)

handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
handler.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()

files = {}
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=os.environ.get("HEADLESS") == "1",
                                args=["--autoplay-policy=no-user-gesture-required"])
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{PORT}/index.html")
    page.wait_for_function("document.body.classList.contains('ready')")
    page.evaluate("C.setLang('en')")
    page.evaluate("Object.assign(__clipper.set.use, { intro: false, outro: false, logo: false })")
    page.set_input_files("#fileInput", str(HERE / "media" / "source.mp4"))
    page.wait_for_function("window.__clipper.dur > 0")
    page.click("[data-tab='clips']")
    page.fill("#inIn", "0:02"); page.press("#inIn", "Enter")
    page.fill("#inOut", "0:06"); page.press("#inOut", "Enter")

    check(page.is_visible("#btnMusic"), "כפתור המוזיקה גלוי במסך הראשי, ליד + Add text")
    check(page.inner_text("#btnMusic").strip() == "♪ Add music", f"לפני בחירה: ♪ Add music ({page.inner_text('#btnMusic')!r})")
    check(not page.is_visible("#rngMusic"), "בלי שיר אין פס עוצמה")
    page.set_input_files("#musicInput", str(HERE / "media" / "music.mp3"))
    page.wait_for_function("!!__clipper.music")
    check(page.inner_text("#btnMusic").strip() == "♪ music", f"אחרי בחירה הכפתור מראה את שם השיר ({page.inner_text('#btnMusic')!r})")
    check(page.is_visible("#rngMusic") and page.is_visible("#btnMusicOff"), "אחרי בחירה: פס עוצמה וכפתור ✕")
    page.evaluate("__clipper.set.musicVol = 0.3")
    page.screenshot(path=str(OUT / "music_ui.png"))

    def export(name):
        page.click("[data-tab='format']")
        page.click("#btnExport")
        page.wait_for_function("!document.body.classList.contains('exporting') && !document.getElementById('result').hidden",
                               timeout=60000)
        b64 = page.evaluate("""async () => {
            const buf = new Uint8Array(await __clipper.lastExport.blob.arrayBuffer());
            let s = ''; for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
            return btoa(s);
        }""")
        page.click("#btnResultClose")
        f = OUT / f"music_{name}.mp4"
        f.write_bytes(base64.b64decode(b64))
        files[name] = f

    export("with")
    page.click("#btnMusicOff")
    check(page.inner_text("#btnMusic").strip() == "♪ Add music" and not page.is_visible("#rngMusic"), "✕ מחזיר למצב בלי מוזיקה")
    export("without")
    browser.close()
srv.shutdown()

for t0, t1, what in [(1.4, 2.6, "באמצע"), (3.2, 3.7, "אחרי שהשיר נגמר וחזר להתחלה")]:
    v, m = tones(files["with"], t0, t1)
    check(v > 0 and m > 0.05 * v, f"עם מוזיקה, {what}: יש 1320Hz ליד הדיבור (יחס {m / max(v, 1e-9):.2f})")
    check(m < v, f"עם מוזיקה, {what}: המוזיקה שקטה מהדיבור")
v, m = tones(files["without"], 1.4, 2.6)
check(m < 0.01 * v, f"בלי מוזיקה אין 1320Hz (יחס {m / max(v, 1e-9):.3f})")
check(not errors, f"אין שגיאות JS ({errors[:3]})")
print("\nנכשל:" if fails else "\nהכול עבר", *fails, sep="\n  ")
sys.exit(1 if fails else 0)
