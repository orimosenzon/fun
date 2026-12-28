"""Drives admin.html and the player with stubbed Firebase to test a story (quiz.story): the admin switches a quiz
to "סיפור" (saved, locked with the quiz, kept by a clone), and the player gets the pictures one after the other
with only "הבא": no answer box, no hint, no rating, pages without an answer included, and no score at the end.
Usage: python3 tools/test_story.py http://localhost:8767/vibe_coding/כרמית/app/ [screenshot-dir]"""
import sys
from playwright.sync_api import sync_playwright

import fake_firebase
from fake_firebase import stub, check

BASE = sys.argv[1]
SHOTS = sys.argv[2] if len(sys.argv) > 2 else None

with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 1200, "height": 1000})

    # ---- admin: the switch ----
    a = ctx.new_page()
    stub(a)
    store = lambda expr: a.evaluate(f"(() => {{ const s = window.__store; return {expr}; }})()")
    a.goto(BASE + "admin.html#quiz/qe")
    a.wait_for_selector("#quiz-view:visible #quiz-title")
    check(a.is_checked('input[name="quiz-kind"][value="quiz"]'), "admin: a quiz starts as a quiz")
    check(a.locator(".ask-row").first.is_visible(), "admin: the rating question is offered for a quiz")
    a.click('label:has(input[name="quiz-kind"][value="story"])')
    a.wait_for_function("window.__store.quizzes.qe.story === true")
    check(True, "admin: switching to story is saved")
    check("תמונות בזו אחר זו" in a.inner_text("#kind-help"), f"admin: the help explains a story: {a.inner_text('#kind-help')}")
    check(not a.locator(".ask-row").first.is_visible(), "admin: no rating question for a story")
    check("סיפור" in a.inner_text("#quiz-stats"), f"admin: the header says story: {a.inner_text('#quiz-stats')}")
    if SHOTS:
        a.screenshot(path=f"{SHOTS}/story-admin.png")
    a.click("#quiz-lock")
    a.wait_for_function("window.__store.quizzes.qe.locked === true")
    check(a.is_disabled('input[name="quiz-kind"][value="quiz"]'), "admin: a locked quiz can't change kind")
    a.click("#quiz-clone")
    a.wait_for_function("Object.values(window.__store.quizzes).some((q) => q.title.endsWith('(עותק)'))")
    check(store("Object.values(s.quizzes).find((q) => q.title.endsWith('(עותק)')).story") is True, "admin: the clone is a story too")

    # ---- player: a story with a page that has no answer ----
    pl = ctx.new_page()
    stub(pl)
    pl.add_init_script("window.__PATCH = { qe: { story: true, level: 'easy' } }; window.__RIDDLES = { r2: { answers: [], hint: 'H' } };")
    pl.goto(BASE + "index.html?q=qe")
    pl.wait_for_selector("#start-btn:visible")
    check("סיפור" in pl.inner_text("#intro"), f"player: the intro says story: {pl.inner_text('#intro')}")
    check(not pl.is_visible("#quiz-level"), "player: no level badge on a story")
    pl.click("#start-btn")
    pl.wait_for_selector("#next-btn:visible")
    check(pl.inner_text("#progress-text").replace(" ", "") == "01/02", f"player: the page without an answer is in: {pl.inner_text('#progress-text')}")
    for sel in ["#answer-input", "#submit-btn", "#hint-btn", "#skip-btn", "#rate"]:
        check(not pl.is_visible(sel), f"player: {sel} is hidden in a story")
    check(pl.inner_text("#next-btn").startswith("הבא"), f"player: the button says next: {pl.inner_text('#next-btn')}")
    if SHOTS:
        pl.screenshot(path=f"{SHOTS}/story-page.png")
    pl.click("#next-btn")
    pl.wait_for_function("document.getElementById('progress-text').textContent.replace(/ /g, '') === '02/02'")
    check(pl.inner_text("#next-btn").startswith("סוף"), f"player: the last page ends: {pl.inner_text('#next-btn')}")
    check(not pl.is_visible("#hint-box"), "player: no hint even when the page has one")
    pl.keyboard.press("ArrowRight")
    pl.wait_for_function("document.getElementById('progress-text').textContent.replace(/ /g, '') === '01/02'")
    check(True, "player: the right arrow goes back a page")
    pl.keyboard.press("ArrowLeft")
    pl.wait_for_function("document.getElementById('progress-text').textContent.replace(/ /g, '') === '02/02'")
    pl.click("#next-btn")
    pl.wait_for_selector("#report-screen:visible")
    check(pl.inner_text("#score-headline").strip() == "סוף.", f"player: the end has no score: {pl.inner_text('#score-headline')}")
    check(not pl.is_visible("#report-table"), "player: no table of answers after a story")
    if SHOTS:
        pl.screenshot(path=f"{SHOTS}/story-end.png")

    # ---- a regular quiz still skips the page without an answer ----
    q = ctx.new_page()
    stub(q)
    q.add_init_script("window.__RIDDLES = { r2: { answers: [] } };")
    q.goto(BASE + "index.html?q=qe")
    q.wait_for_selector("#start-btn:visible")
    q.click("#start-btn")
    q.wait_for_selector("#answer-input:visible")
    check(q.inner_text("#progress-text").replace(" ", "") == "01/01", "quiz: still skips a riddle without an answer")
    b.close()

sys.exit(0 if fake_firebase.ok else 1)
