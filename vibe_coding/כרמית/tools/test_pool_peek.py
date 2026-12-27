"""Drives admin.html with stubbed Firebase to test the large preview in the pool: resting the mouse on a riddle's
picture shows the riddle as the quiz does (the whole picture, the AI line, the question), on the half of the
screen away from the mouse, and leaving the picture hides it.
Usage: python3 tools/test_pool_peek.py http://localhost:8767/vibe_coding/כרמית/app/ [screenshot-dir]"""
import sys
from playwright.sync_api import sync_playwright

import fake_firebase
from fake_firebase import stub, check

BASE = sys.argv[1]
SHOTS = sys.argv[2] if len(sys.argv) > 2 else None

with sync_playwright() as p:
    b = p.chromium.launch()
    a = b.new_page(viewport={"width": 1300, "height": 900})
    stub(a)
    a.add_init_script("window.__RIDDLES = { r1: { image: 'logo.jpg', question: 'PEEK-QUESTION', aiImage: true } };")
    a.goto(BASE + "admin.html#pool")
    a.wait_for_selector("#tab-pool:visible .pool-tile")
    check(not a.is_visible("#riddle-peek"), "no preview before hovering")

    tile = a.locator("#pool-grid .pool-tile", has_text="ANS1").first
    tile.locator("img").hover()
    a.wait_for_selector("#riddle-peek:visible")
    src = a.evaluate("document.querySelector('#riddle-peek img').src")
    own = tile.locator("img").evaluate("(i) => i.src")
    check(src == own, "the preview shows the riddle's picture")
    check(a.inner_text("#riddle-peek .question") == "PEEK-QUESTION", "the preview shows the question as the quiz does")
    check(a.is_visible("#riddle-peek .ai-note"), "the preview shows the AI line")
    box = a.locator("#riddle-peek").bounding_box()
    mouse_x = tile.locator("img").bounding_box()["x"]
    check((box["x"] > 650) != (mouse_x > 650), f"the preview is on the other half of the screen (preview x={box['x']:.0f}, tile x={mouse_x:.0f})")
    if SHOTS:
        a.screenshot(path=f"{SHOTS}/pool-peek.png")

    a.mouse.move(5, 5)
    a.wait_for_selector("#riddle-peek", state="hidden")
    check(True, "leaving the picture hides the preview")

    # A riddle without a question shows just the picture.
    other = a.locator("#pool-grid .pool-tile").filter(has_not_text="ANS1").first
    other.locator("img").hover()
    a.wait_for_selector("#riddle-peek:visible")
    check(a.locator("#riddle-peek img").count() == 1, "another riddle: its picture")
    b.close()

sys.exit(0 if fake_firebase.ok else 1)
