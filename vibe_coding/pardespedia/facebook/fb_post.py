"""Publish one post on the Pardes Pedia Facebook profile.

A personal profile has no posting API, so this drives Chrome with Playwright,
using the persistent profile in ~/.config/pardespedia/fb_profile where the
login lives (run fb_login.py once if it expired).

    python3 fb_post.py <text file>            # compose, screenshot, wait for out/GO
    python3 fb_post.py <text file> --yes      # compose and publish (text already approved)
    python3 fb_post.py <text file> --dry-run  # compose, screenshot, close without posting
    add --headless to run without a window (cron has no screen)

The audience is always set to Public. Exit code 0 only if the new post is seen
at the top of the profile afterwards.
"""
import os
import sys
import time

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out") + "/"
PROFILE = os.path.expanduser("~/.config/pardespedia/fb_profile")
PROFILE_URL = "https://www.facebook.com/profile.php?id=61593496599276"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if not args:
        sys.exit(__doc__)
    text = open(args[0], encoding="utf-8").read().strip()
    lines = text.split("\n")
    os.makedirs(OUT, exist_ok=True)
    for f in ("GO", "ABORT"):
        if os.path.exists(OUT + f):
            os.remove(OUT + f)

    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            PROFILE, channel="chrome", headless="--headless" in flags,
            locale="he-IL", viewport={"width": 1280, "height": 900})
        pg = ctx.pages[0] if ctx.pages else ctx.new_page()
        try:
            pg.goto("https://www.facebook.com/", wait_until="domcontentloaded")
            time.sleep(5)
            if pg.locator('input[name="email"]').count() or "login" in pg.url:
                sys.exit("not logged in: run fb_login.py (it needs a person for the 2FA step)")
            try:
                pg.click("text=Not Now", timeout=2000)
            except Exception:
                pass
            # at night Facebook covers the page with "You're in sleep mode ... OK",
            # which swallows every click (the weekly post failed on it, 21/12/2026)
            try:
                pg.locator('div[role="dialog"]:has-text("sleep mode") div[role="button"]:has-text("OK")').first.click(timeout=2000)
                time.sleep(1)
            except Exception:
                pass
            pg.click("text=/What.s on your mind/", timeout=15000)
            time.sleep(3)
            box = pg.locator('div[role="dialog"] div[contenteditable="true"]').first
            box.click()
            time.sleep(0.5)
            # Facebook may keep an unsent draft from an earlier run: clear it
            pg.keyboard.press("Control+A")
            pg.keyboard.press("Backspace")
            time.sleep(0.5)
            for i, line in enumerate(lines):
                if line:
                    pg.keyboard.insert_text(line)
                if i < len(lines) - 1:
                    pg.keyboard.press("Enter")
                time.sleep(0.15)
            time.sleep(3)

            # audience: Public
            pg.locator('div[role="dialog"] div[role="button"]:has-text("Post audience")').first.click()
            time.sleep(3)
            pg.locator("text=Anyone on or off Facebook").first.click()
            time.sleep(1.5)
            pg.locator('div[role="dialog"] div[role="button"]:has-text("Done")').last.click(timeout=5000)
            time.sleep(3)
            dialog = pg.locator('div[role="dialog"]').last.inner_text()
            if "Public" not in dialog:
                sys.exit("audience is not Public; not posting")
            if lines[0].strip() not in dialog:
                sys.exit("the text did not land in the composer; not posting")
            pg.screenshot(path=OUT + "compose.png")
            print("composed:", OUT + "compose.png", flush=True)

            if "--dry-run" in flags:
                print("dry run: closing without posting")
                return
            if "--yes" not in flags:
                for _ in range(200):
                    if os.path.exists(OUT + "GO"):
                        break
                    if os.path.exists(OUT + "ABORT"):
                        sys.exit("aborted")
                    time.sleep(3)
                else:
                    sys.exit("timeout waiting for GO")

            pg.locator('div[role="dialog"] div[aria-label="Post"][role="button"]').first.click()
            time.sleep(12)
            pg.goto(PROFILE_URL, wait_until="domcontentloaded")
            time.sleep(8)
            pg.screenshot(path=OUT + "after.png")
            # the opening line repeats every week, so look for the second
            # non-empty line (the one with this week's numbers)
            body = [l.strip() for l in lines if l.strip()]
            probe = (body[1] if len(body) > 1 else body[0])[:40]
            feed = pg.locator('div[role="main"]').first.inner_text()
            if probe not in feed:
                sys.exit("posted, but the new post was not found on the profile; check by hand")
            print("POSTED", PROFILE_URL)
        finally:
            ctx.close()


if __name__ == "__main__":
    main()
