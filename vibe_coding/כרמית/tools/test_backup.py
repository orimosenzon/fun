"""The "גיבוי" tab (30/11/2026): one ZIP with every quiz, riddle, letter, bundle, player note and "גבר גבר"
request, as folders of pictures and text, plus data.json for restoring. Checks the ZIP is valid, its Hebrew names
read right, and the content is where it should be.
Usage: python3 tools/test_backup.py http://localhost:8767/vibe_coding/כרמית/app/ [shots-dir]"""
import io
import json
import sys
import zipfile
from playwright.sync_api import sync_playwright

from fake_firebase import stub, check, IMG

BASE = sys.argv[1]
SHOTS = sys.argv[2] if len(sys.argv) > 2 else None

INIT = """
window.__CATEGORIES = { c1: { name: 'יש לי שיר', created: 1 } };
window.__RIDDLES = { r1: { category: 'c1', question: 'מה זה?', hint: 'רמז קטן', answers: ['ANS1', 'אחרת'] },
                     r2: { answerType: 'image', answerImage: '%s', answers: [] },
                     r3: { answers: [] } };
window.__LETTERS = { l1: { name: 'מכתב/פתיחה', text: 'שלום לכולם', image: '%s', linkText: 'לאתר', linkUrl: 'https://x.y', created: 1 },
                     l2: { name: 'ישן', text: 'בארכיון', image: '', archived: true, created: 2 } };
window.__PATCH = { qe: { opening: 'l1', heading: { text: 'כותרת', image: '%s' }, cover: '%s' } };
window.__BUNDLES = { b1: { title: 'מקבץ א', quizIds: ['qe', 'qm'], serial: true, created: 1 } };
window.__COMMENTS = { x: { quiz: 'qe', riddle: 'r1', text: 'יפה, "מאוד"', level: 'easy', correct: true, hint: false, created: 5 } };
window.__RATINGS = { y: { quiz: 'qe', riddle: 'r1', level: 'hard', correct: false, hint: true, created: 5 } };
window.__VISITS = { v: { visitor: 'abc', day: '2026-11-29', quiz: 'qe', solo: true, own: false, started: true, created: 5 } };
window.__GEVER = { g1: { by: 'carmit', text: 'בקשה ראשונה', image: '%s', followUp: '', status: 'done', reply: 'בוצע', created: 1 },
                   g2: { by: 'carmit', text: 'המשך', image: '', followUp: 'g1', status: 'new', created: 2 } };
""" % ((IMG,) * 5)

with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 1100, "height": 900}, accept_downloads=True)
    ctx.add_init_script(INIT)
    page = ctx.new_page()
    stub(page)
    page.goto(BASE + "admin.html#backup")
    page.wait_for_selector("#backup-btn:visible")
    with page.expect_download() as dl:
        page.click("#backup-btn")
    d = dl.value
    data = open(d.path(), "rb").read()
    page.wait_for_function("document.querySelector('#backup-status').textContent.includes('הגיבוי ירד')")
    check("4 חידונים" in page.text_content("#backup-status"), "the status line counts the quizzes")
    check(d.suggested_filename.startswith("גיבוי-חידונים-") and d.suggested_filename.endswith(".zip"), f"file name: {d.suggested_filename}")
    if SHOTS:
        page.screenshot(path=f"{SHOTS}/backup_tab.png")

    z = zipfile.ZipFile(io.BytesIO(data))
    check(z.testzip() is None, "every file's CRC is right")
    names = z.namelist()
    root = names[0].split("/")[0]
    check(all(n.startswith(root + "/") for n in names), f"one top folder: {root}")
    rel = {n[len(root) + 1:]: n for n in names}
    read = lambda r: z.read(rel[r]).decode("utf-8-sig")
    has = lambda r: r in rel
    for r in sorted(rel):
        print("   ", r)

    check(has("קרא אותי.txt"), "a read-me")
    quiz_dirs = sorted({r.split("/")[1] for r in rel if r.startswith("חידונים/")})
    check(quiz_dirs == ["01 קשה", "02 בינוני", "03 קל", "04 ישן"], f"a folder per quiz, oldest first: {quiz_dirs}")
    check(has("חידונים/03 קל/שער.gif") and has("חידונים/03 קל/תמונת הכותרת.gif"), "the cover and heading image")
    info = read("חידונים/03 קל/על החידון.txt")
    check("מכתב/פתיחה" in info and "index.html?q=qe" in info and "מקבץ א" in info, "the quiz info names its letter, link and bundle")
    check(has("חידונים/03 קל/01 ANS1/חידה.gif") and has("חידונים/03 קל/02 תשובה בתמונה/תשובה.gif"), "riddles in quiz order, with an answer picture")
    r1 = read("חידונים/03 קל/01 ANS1/על החידה.txt")
    check("מה זה?" in r1 and "רמז קטן" in r1 and "אחרת" in r1 and "יש לי שיר" in r1, "the riddle text: question, hint, other answers, category")
    check(has("מאגר החידות לפי קטגוריות/יש לי שיר/ANS1/חידה.gif"), "the pool by category")
    check(has("מאגר החידות לפי קטגוריות/כללי/בלי תשובה עדיין/על החידה.txt"), "a riddle without an answer is in the pool too")
    check(has("מכתבים/מכתב פתיחה/מכתב.txt") and has("מכתבים/מכתב פתיחה/תמונה.gif"), "a letter, its name made safe for a folder")
    check(has("מכתבים/ארכיון/ישן/מכתב.txt"), "archived letters apart")
    check("מקבץ א" in read("מקבצים.txt") and "סדרתי" in read("מקבצים.txt"), "bundles")
    check(has("מה השחקן רואה.txt"), "the player's path")
    com = read("מה השחקנים עשו/מה כתבו השחקנים.csv")
    check('"יפה, ""מאוד"""' in com, "comments as CSV, quoted right")
    check(has("מה השחקנים עשו/דירוגי קושי.csv") and has("מה השחקנים עשו/כניסות.csv"), "ratings and visits")
    gv = read("גבר גבר/הבקשות והתשובות.txt")
    check("בקשה ראשונה" in gv and "בוצע" in gv and "המשך לבקשה 1" in gv and has("גבר גבר/צילום מסך 01.gif"), "gever requests, replies, screenshots")

    j = json.loads(z.read(rel["נתונים מלאים (לשחזור)/data.json"]))
    check(len(j["riddles"]) == 4 and len(j["quizzes"]) == 4 and len(j["letters"]) == 2, "data.json has everything")
    jr1 = next(r for r in j["riddles"] if r["id"] == "r1")
    check(jr1["image"] in rel and not jr1["image"].startswith("data:"), f"images in data.json are paths in the ZIP: {jr1['image']}")
    jqe = next(q for q in j["quizzes"] if q["id"] == "qe")
    check(jqe["cover"] in rel and jqe["heading"]["image"] in rel, "quiz cover and heading paths")
    check("data:" not in json.dumps(j), "no data URL left in data.json")

    if SHOTS:
        open(f"{SHOTS}/backup.zip", "wb").write(data)
    b.close()

print("ALL PASS" if __import__("fake_firebase").ok else "SOME FAILED")
sys.exit(0 if __import__("fake_firebase").ok else 1)
