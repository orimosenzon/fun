"""Raise the clipper's version: the tag in the top bar, ?v= on every CSS/JS file in index.html, and VERSION in log.js.

A browser may keep old CSS/JS from its cache next to a new index.html, so all three change together on every update.
The version is today's date and a letter: 2026-12-06a, then 2026-12-06b on the same day.

  python3 tools/bump_version.py      # prints the new version
"""
import datetime
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
INDEX = ROOT / "index.html"
LOG = ROOT / "js/log.js"

html = INDEX.read_text(encoding="utf-8")
cur = re.search(r'id="verTag"[^>]*>v (\d{4}-\d{2}-\d{2})([a-z])<', html)
today = datetime.date.today().isoformat()
letter = chr(ord(cur.group(2)) + 1) if cur and cur.group(1) == today else "a"
ver = today + letter

html = re.sub(r'(id="verTag"[^>]*>)v [^<]+<', rf"\g<1>v {ver}<", html)
html = re.sub(r'\?v=\d{8}[a-z]', "?v=" + ver.replace("-", ""), html)
INDEX.write_text(html, encoding="utf-8")
log = LOG.read_text(encoding="utf-8")
LOG.write_text(re.sub(r"const VERSION = '[^']*';", f"const VERSION = '{ver}';", log, count=1), encoding="utf-8")
print(ver)
