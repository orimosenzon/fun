"""Drives admin.html with stubbed Firebase to test the pool's second filter: riddles with a picture / riddles in words
(made in the form as a slide from a sentence, riddle.slide), with counts that follow the chosen category.
Usage: python3 tools/test_pool_kind.py http://localhost:8766/app/ [screenshot-dir]"""
import sys
from playwright.sync_api import sync_playwright

import fake_firebase
from fake_firebase import stub, check

BASE = sys.argv[1]
SHOTS = sys.argv[2] if len(sys.argv) > 2 else None
INIT = """
  window.__CATEGORIES = { c1: { name: 'יש לי שיר', created: 1 } };
  window.__RIDDLES = { r1: { category: 'c1', slide: { text: 'משפט', size: 80 } }, r2: { category: 'c1' },
                       r3: { slide: { text: 'עוד משפט', size: 60 } } };
"""

with sync_playwright() as p:
    b = p.chromium.launch()
    a = b.new_page(viewport={"width": 1200, "height": 1000})
    stub(a)
    a.add_init_script(INIT)
    kinds = lambda: [t.replace("\n", " ") for t in a.locator("#kind-chips .cat-chip").all_inner_texts()]
    shown = lambda: sorted(t.split("\n")[0] for t in a.locator("#pool-grid .pool-tile b").all_inner_texts())
    a.goto(BASE + "admin.html#pool")
    a.wait_for_selector("#tab-pool:visible .pool-tile")

    check(kinds() == ["הכול 4", "🖼 עם תמונה 2", "✎ במילים 2"], f"bar: kinds and counts: {kinds()}")
    a.locator("#kind-chips .cat-chip", has_text="במילים").click()
    check(len(shown()) == 2 and all(x in " ".join(shown()) for x in ("ANS1", "ANS3")), f"words: only the slides: {shown()}")
    if SHOTS:
        a.screenshot(path=f"{SHOTS}/pool-kind.png")
    a.locator("#kind-chips .cat-chip", has_text="עם תמונה").click()
    check(len(shown()) == 2 and all(x in " ".join(shown()) for x in ("ANS2", "ANS4")), f"image: the rest: {shown()}")

    # together with a category: counts are within it, and both filters apply
    a.locator("#cat-chips .cat-chip", has_text="יש לי שיר").click()
    check(kinds() == ["הכול 2", "🖼 עם תמונה 1", "✎ במילים 1"], f"bar: counts within the category: {kinds()}")
    check(len(shown()) == 1 and "ANS2" in shown()[0], f"category + image: {shown()}")
    a.locator("#kind-chips .cat-chip", has_text="הכול").click()
    check(len(shown()) == 2, f"category + all: {shown()}")
    b.close()

sys.exit(0 if fake_firebase.ok else 1)
