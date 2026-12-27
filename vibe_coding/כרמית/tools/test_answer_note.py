"""Drives admin.html and the player with stubbed Firebase to test the few words of explanation for an answer:
the riddle form saves them for a picture answer and for a text answer, editing brings them back, and the player
sees them under the answer picture once it is revealed, or under the verdict once a text answer is checked,
and not before.
Usage: python3 tools/test_answer_note.py http://localhost:8767/vibe_coding/כרמית/app/ [screenshot-dir]"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

import fake_firebase
from fake_firebase import stub, check

BASE = sys.argv[1]
SHOTS = sys.argv[2] if len(sys.argv) > 2 else None
PICTURE = str(Path(__file__).resolve().parent.parent / "app" / "favicon.png")
NOTE = "השמש של WONDER\nשורה שנייה"

with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 1200, "height": 1000})
    a = ctx.new_page()
    stub(a)
    store = lambda expr: a.evaluate(f"(() => {{ const s = window.__store; return {expr}; }})()")
    a.goto(BASE + "admin.html#pool")
    a.wait_for_selector("#tab-pool:visible .pool-tile")

    # ---- the box shows only with a picture answer ----
    a.click("#pool-new")
    a.wait_for_selector("#riddle-dialog[open]")
    check(a.is_visible("#answer-note"), "form: the explanation box shows for a text answer too")
    a.set_input_files("#image-file", PICTURE)
    a.wait_for_selector("#image-preview:not(.hidden)")
    a.fill("#question", "NOTE-RIDDLE")
    a.check('input[name="answer-type"][value="image"]')
    check(a.is_visible("#answer-note"), "form: the explanation box shows for a picture answer")
    a.set_input_files("#answer-file", PICTURE)
    a.wait_for_selector("#answer-preview:not(.hidden)")
    a.fill("#answer-note", NOTE)
    if SHOTS:
        a.screenshot(path=f"{SHOTS}/answer-note-form.png")
    a.click("#save-btn")
    a.wait_for_selector("#riddle-dialog", state="hidden")
    saved = store("Object.values(s.riddles).find((r) => r.question === 'NOTE-RIDDLE')")
    check(saved is not None and saved.get("answerNote") == NOTE, f"saved with the explanation: {saved and saved.get('answerNote')!r}")

    # ---- editing brings it back ----
    a.locator("#pool-grid .pool-tile", has_text="תשובה בתמונה").first.get_by_role("button", name="עריכה").click()
    a.wait_for_selector("#riddle-dialog[open]")
    check(a.input_value("#answer-note") == NOTE, "edit: the explanation is back in the box")
    # A text answer keeps its explanation too (Carmit's request, 27/12/2026).
    a.check('input[name="answer-type"][value="text"]')
    check(a.is_visible("#answer-note"), "form: the box stays when switching to a text answer")
    a.fill("#answers-list .answer-text", "TXT")
    a.fill("#answer-note", "הסבר למילים")
    a.click("#save-btn")
    a.wait_for_selector("#riddle-dialog", state="hidden")
    saved = store("Object.values(s.riddles).find((r) => r.question === 'NOTE-RIDDLE')")
    check(saved["answerNote"] == "הסבר למילים", f"a text answer saves its explanation: {saved['answerNote']!r}")

    # ---- the player sees it under the answer picture, only after revealing ----
    pl = ctx.new_page()
    stub(pl)
    pl.add_init_script(f"window.__RIDDLES = {{ r1: {{ answerType: 'image', answers: [], answerImage: 'favicon.png', answerNote: {NOTE!r} }} }};")
    pl.goto(BASE + "index.html?q=qe")
    pl.wait_for_selector("#start-btn:visible")
    pl.click("#start-btn")
    pl.wait_for_function("document.getElementById('progress-text').textContent.trim() !== ''")
    check(not pl.is_visible("#answer-note"), "player: the explanation is hidden before revealing")
    pl.click("#submit-btn")
    pl.wait_for_selector("#answer-note:visible")
    check(pl.inner_text("#answer-note") == NOTE, f"player: the explanation under the picture: {pl.inner_text('#answer-note')!r}")
    if SHOTS:
        pl.screenshot(path=f"{SHOTS}/answer-note-player.png", full_page=True)
    pl.click("#self-yes")
    pl.click("#next-btn")
    pl.wait_for_function("document.getElementById('progress-text').textContent.trim().startsWith('02')")
    check(not pl.is_visible("#answer-note"), "player: the next riddle starts without it")
    # Back to the revealed riddle: it shows as it was, explanation included.
    pl.click("#prev-btn")
    pl.wait_for_selector("#answer-note:visible")
    check(pl.inner_text("#answer-note") == NOTE, "player: back on the riddle, the explanation is still there")

    # ---- a text answer: the explanation shows under the verdict once checked ----
    pt = ctx.new_page()
    stub(pt)
    pt.add_init_script(f"window.__RIDDLES = {{ r1: {{ answerNote: {NOTE!r} }} }};")
    pt.goto(BASE + "index.html?q=qe")
    pt.wait_for_selector("#start-btn:visible")
    pt.click("#start-btn")
    pt.wait_for_function("document.getElementById('progress-text').textContent.trim() !== ''")
    check(not pt.is_visible("#answer-note"), "player (text): hidden before answering")
    pt.fill("#answer-input", "something wrong")
    pt.click("#submit-btn")
    pt.wait_for_selector("#answer-note:visible")
    check(pt.inner_text("#answer-note") == NOTE, f"player (text): the explanation after checking: {pt.inner_text('#answer-note')!r}")
    below = pt.evaluate("document.getElementById('feedback').nextElementSibling.id")
    check(below == "answer-note", f"player (text): right under the verdict: {below}")
    if SHOTS:
        pt.screenshot(path=f"{SHOTS}/answer-note-text-player.png", full_page=True)
    pt.click("#next-btn")
    pt.wait_for_function("document.getElementById('progress-text').textContent.trim().startsWith('02')")
    check(not pt.is_visible("#answer-note"), "player (text): the next riddle starts without it")
    pt.click("#prev-btn")
    pt.wait_for_selector("#answer-note:visible")
    check(pt.inner_text("#answer-note") == NOTE, "player (text): back on the riddle, still there")
    b.close()

sys.exit(0 if fake_firebase.ok else 1)
