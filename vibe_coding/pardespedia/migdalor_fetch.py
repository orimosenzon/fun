"""Read Migdalor News articles that block scripted access (Cloudflare), via real Chrome.

Usage: python3 migdalor_fetch.py <article-id> [...]   e.g. 139281-2
Saves ~/.cache/pardespedia_sweep/migdalor/<id>.txt (URL, TITLE, DATE, then the text).
Approved by Ori 19/12/2026 for the sweep's blocked articles. One article at a time, reading only.
"""
import sys, time, pathlib
from playwright.sync_api import sync_playwright
out = pathlib.Path.home()/".cache/pardespedia_sweep/migdalor"
out.mkdir(parents=True, exist_ok=True)
ids = sys.argv[1:]
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=False, args=["--window-position=2000,2000","--disable-blink-features=AutomationControlled"])
    ctx = b.new_context(locale="he-IL")
    pg = ctx.new_page()
    for i in ids:
        url = f"https://www.migdalor-news.co.il/{i}/"
        try:
            pg.goto(url, timeout=90000, wait_until="domcontentloaded")
            for _ in range(15):
                t = pg.title()
                if "moment" not in t.lower() and "רגע" not in t and "just a" not in t.lower(): break
                time.sleep(2)
            time.sleep(2)
            title = pg.title()
            txt = pg.evaluate("""() => { const a=document.querySelector('article')||document.querySelector('.entry-content')||document.body; return a.innerText }""")
            meta = pg.evaluate("""() => { const m=document.querySelector('meta[property="article:published_time"]'); const t=document.querySelector('time'); return (m&&m.content)||(t&&(t.getAttribute('datetime')||t.innerText))||'' }""")
            (out/f"{i}.txt").write_text(f"URL: {url}\nTITLE: {title}\nDATE: {meta}\n\n{txt}")
            print(i, "OK", title[:80], meta, len(txt))
        except Exception as e:
            print(i, "ERR", e)
    b.close()
