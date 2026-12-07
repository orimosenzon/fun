"""Confirm every pending friend request of the Pardes Pedia profile (Ori, 7/12/2026).

Runs once a day from cron_fb_daily.sh, after the daily post. Clicks "Confirm"
on facebook.com/friends/requests at a human pace, at most LIMIT per run (the
rest wait for tomorrow), and never clicks "Delete". A checkpoint or an
"unusual activity" page stops it with exit code 3.

    python3 fb_friends.py            # confirm
    python3 fb_friends.py --count    # only count what is waiting
"""
import os
import random
import sys
import time

from playwright.sync_api import sync_playwright

PROFILE = os.path.expanduser("~/.config/pardespedia/fb_profile")
URL = "https://www.facebook.com/friends/requests"
LIMIT = 40
WARN_WORDS = ["unusual activity", "temporarily blocked", "We limit how often", "Your account has been locked"]


def guard(pg):
    body = pg.locator("body").inner_text(timeout=10000)
    if "checkpoint" in pg.url or "/login" in pg.url or any(w in body for w in WARN_WORDS):
        print("STOP: Facebook checkpoint/login/warning at", pg.url)
        sys.exit(3)


def confirm_buttons(pg):
    return pg.locator('div[role="button"][aria-label^="Confirm "]:visible, '
                      '[aria-label^="Confirm "][role="button"]:visible')


def main():
    count_only = "--count" in sys.argv
    done = 0
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            PROFILE, channel="chrome", headless=True, locale="he-IL",
            viewport={"width": 1280, "height": 1200})
        pg = ctx.pages[0] if ctx.pages else ctx.new_page()
        try:
            pg.goto(URL, wait_until="domcontentloaded")
            time.sleep(8)
            guard(pg)
            names = {l[len("Confirm "):] for l in pg.eval_on_selector_all(
                '[aria-label^="Confirm "]', "els=>els.map(e=>e.getAttribute('aria-label'))")}
            print("waiting:", len(names))
            if count_only:
                return
            while done < LIMIT:
                btns = confirm_buttons(pg)
                if btns.count() == 0:
                    pg.reload(wait_until="domcontentloaded")
                    time.sleep(8)
                    guard(pg)
                    if confirm_buttons(pg).count() == 0:
                        break
                    continue
                b = btns.first
                name = (b.get_attribute("aria-label") or "")[len("Confirm "):]
                # a Facebook overlay sometimes sits over the list and swallows
                # pointer clicks (7/12/2026); a DOM click reaches the button
                b.evaluate("e => e.click()")
                done += 1
                print("confirmed:", name)
                time.sleep(3 + random.random() * 4)
                guard(pg)
        finally:
            ctx.close()
    print(f"done: {done} confirmed")


if __name__ == "__main__":
    main()
