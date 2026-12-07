"""Turn street addresses in articles into Google Maps links (Ori, 7/12/2026).

"In every article with a defined location, the location should be a link to
Google Maps, to the exact place." The link goes through {{מפה}}:

    {{מפה|רחוב המלאכה 2}}            -> the address itself is the link
    {{מפה|הדקלים 92|📍}}              -> a pin after an address whose street is
                                        already a wiki link (a link can not
                                        hold a link)

and the template searches Google Maps for "<address> פרדס חנה-כרכור".

What counts as an address: a street of the moshava followed by a house
number. The street must be in hood_maps/roads.json (OpenStreetMap), so
"דרך כלל 3" or "שדרות" the city never match. Three shapes:
  1. plain text: "ברחוב המלאכה 2", "דרך הבנים 17", "רחוב גינת אגוז 7 ב"
  2. a wiki-linked street: "ברחוב [[הדקלים (רחוב)|הדקלים]] 92" -> pin after it
  3. an infobox "| כתובת = ..." with a number or "פינת", and no maps link yet
Only the first time each address appears in a page; never inside a link,
a reference, a template call (other than the infobox field), a heading,
a file caption or a comment. Running again changes nothing (idempotent).

    python3 geo_links.py --dry-run [--limit N] [--title T]   # print diffs
    python3 geo_links.py [--limit N]                         # edit the wiki
"""
import datetime as dt
import difflib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
API = "https://pardespedia.info/api.php"
BOT = "אורי מוסנזון בוט"
SUMMARY = "קישור לגוגל מפות בכתובות"
RECENT_HOURS = 6
# rebuilt by scripts, so an edit there would be overwritten
SKIP_PAGES = {"עמוד ראשי", "ארכיון אירועי התרבות"}

PREFIXES = ["רחוב", "רח'", "דרך", "שדרות", "שד'", "סמטת", "שביל", "כיכר", "סמ'"]
LEAD = r"(?:רחוב|רח'|דרך|שדרות|שד'|סמטת|סמ'|שביל|כיכר)"


def streets():
    d = json.load(open(os.path.join(HERE, "hood_maps", "roads.json"), encoding="utf-8"))
    names = set()
    for w in d["ways"]:
        n = (w.get("name") or "").strip()
        if not n:
            continue
        names.add(n)
        for p in ("רחוב ", "שדרות "):
            if n.startswith(p):
                names.add(n[len(p):])
    return names


# names that are also the moshava itself: "| מיקום = [[פרדס חנה]], [[כרכור]]" is not an address
STREETS = streets() - {"פרדס חנה", "כרכור", "פרדס חנה-כרכור"}


def is_street(lead, name):
    """lead: 'רחוב' / 'דרך' / '' ; name: the words after it."""
    name = name.strip()
    if lead in ("רחוב", "רח'", ""):
        # "התדהר" in an article, "תדהר" in OpenStreetMap. Not the other way
        # round: "פרדס" would then match the street "הפרדס"
        return name in STREETS or (name.startswith("ה") and name[1:] in STREETS)
    full = {"שד'": "שדרות", "סמ'": "סמטת"}.get(lead, lead) + " " + name
    return full in STREETS or (lead in ("שדרות", "שד'") and name in STREETS)


# regions of wikitext that are never touched
PROTECT = re.compile(
    r"<!--.*?-->|<ref[^>/]*/>|<ref[^>]*>.*?</ref>|<nowiki>.*?</nowiki>|<gallery.*?</gallery>"
    r"|\[\[[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]|\[https?://[^\]]*\]|https?://\S+"
    r"|^=+.*?=+\s*$",
    re.S | re.M)


def template_spans(text):
    """[start, end) of every {{...}} (nested), so they are skipped too."""
    spans, stack, i = [], [], 0
    while i < len(text) - 1:
        if text[i:i + 2] == "{{":
            stack.append(i)
            i += 2
        elif text[i:i + 2] == "}}" and stack:
            s = stack.pop()
            if not stack:
                spans.append((s, i + 2))
            i += 2
        else:
            i += 1
    return spans


def protected_mask(text):
    mask = bytearray(len(text))
    for m in PROTECT.finditer(text):
        mask[m.start():m.end()] = b"\x01" * (m.end() - m.start())
    for s, e in template_spans(text):
        mask[s:e] = b"\x01" * (e - s)
    return mask


# an entrance letter (7 ב, 42ב') counts only if it stands alone: in "17 ב[[פרדס חנה]]"
# the ב is the preposition of the next word
NUM = r"\d{1,3}(?:\s?[א-ד]'?(?=[\s,.;:)|]|$))?"
PLAIN = re.compile(r"(?<![א-ת\w])(?:[שוכ]{0,2}[בלמה]?)(?P<addr>(?P<lead>" + LEAD + r") (?P<name>(?:[א-ת\"'\-]+ ){0,3}?[א-ת\"'\-]+) (?P<num>" + NUM + r"))(?![\d\w])")
LINKED = re.compile(r"(?P<lead>" + LEAD + r" )?\[\[(?:[^\]|]*\|)?(?P<label>[^\]|]{2,40})\]\] (?P<num>" + NUM + r")(?![\d\w])(?!\{\{מפה)")
INFOBOX = re.compile(r"^(\|\s*(?:כתובת|מיקום)\s*=\s*)(.+?)\s*$", re.M)


def norm_addr(s):
    s = s.split(",")[0]
    s = re.sub(r"^(?:רחוב|רח')\s+", "", s.strip())
    return re.sub(r"\s+", " ", s)


def transform(text):
    seen = set()
    for m in re.finditer(r"\{\{מפה\|([^|}]*)", text):  # already linked earlier
        seen.add(norm_addr(m.group(1)))
    out = text

    def maps_near(s, e):
        """an explicit maps link right after the address already does the job"""
        tail = out[e:e + 80].split("\n")[0]
        return bool(re.search(r"google\.[a-z.]+/maps|maps\.google|maps\.app", tail))

    # 3. infobox address fields (inside templates, so handled before masking)
    def info(m):
        val = m.group(2)
        if "google" in val or "{{מפה" in val or "maps" in val:
            return m.group(0)
        if not (re.search(r"\d", val) or "פינת" in val):
            return m.group(0)
        if re.search(r"\{\{|<|\[http", val):
            return m.group(0)
        plain = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]|]*)\]\]", r"\1", val)
        # the value has to open with a street of the moshava ("פינת" before it
        # is fine): "מדרום לכביש 65" or "מזרחה מדרך פיק\"א" are not addresses
        words = re.sub(r"^(?:רחוב|רח'|פינת)\s+", "", plain.strip()).replace(",", " ").split()
        lead = words[0] if words and words[0] in ("דרך", "שדרות", "סמטת", "שביל", "כיכר") else ""
        rest = words[1:] if lead else words
        if not any(is_street(lead, " ".join(rest[:k])) for k in (1, 2, 3)):
            return m.group(0)
        seen.add(norm_addr(plain))
        if "[[" in val:
            return f"{m.group(1)}{val} {{{{מפה|{plain}|📍}}}}"
        # a corner of three streets needs all of them; otherwise drop what
        # follows the comma ("המייסדים 80, כרכור", "..., בצמוד לכיכר")
        query = val.strip() if "פינת" in val else val.split(",")[0].strip()
        if query == val.strip():
            return f"{m.group(1)}{{{{מפה|{val}}}}}"
        return f"{m.group(1)}{{{{מפה|{query}|{val}}}}}"
    out = INFOBOX.sub(info, out)

    # 2. wiki-linked streets: pin after the number
    mask = protected_mask(out)
    edits = []
    for m in LINKED.finditer(out):
        lead = (m.group("lead") or "").strip()
        label = m.group("label").strip()
        if not is_street(lead if lead in PREFIXES else "", label) and not is_street("", label):
            continue
        # the [[...]] itself is protected; only require the number to be free
        if mask[m.end() - 1] or maps_near(m.start(), m.end()):
            continue
        addr = f"{label} {m.group('num')}"
        if norm_addr(addr) in seen:
            continue
        seen.add(norm_addr(addr))
        edits.append((m.end(), m.end(), f"{{{{מפה|{addr}|📍}}}}"))
    for s, e, rep in sorted(edits, reverse=True):
        out = out[:s] + rep + out[e:]

    # 1. plain addresses
    mask = protected_mask(out)
    edits = []
    for m in PLAIN.finditer(out):
        s, e = m.start("addr"), m.end("addr")
        if any(mask[s:e]) or maps_near(s, e):
            continue
        if not is_street(m.group("lead"), m.group("name")):
            continue
        addr = m.group("addr")
        if norm_addr(addr) in seen:
            continue
        seen.add(norm_addr(addr))
        edits.append((s, e, f"{{{{מפה|{addr}}}}}"))
    for s, e, rep in sorted(edits, reverse=True):
        out = out[:s] + rep + out[e:]
    return out


def all_titles(s):
    titles, cont = [], {}
    while True:
        r = s.get(API, params=dict(action="query", list="allpages", apnamespace=0,
                                   apfilterredir="nonredirects", aplimit=500, format="json", **cont)).json()
        titles += [p["title"] for p in r["query"]["allpages"]]
        if "continue" not in r:
            return titles
        cont = r["continue"]


def main():
    a = sys.argv[1:]
    dry = "--dry-run" in a
    limit = int(a[a.index("--limit") + 1]) if "--limit" in a else None
    from wiki_client import WikiClient
    from sweep_edit import fetch
    c = WikiClient()
    if not dry:
        c.login()
    titles = [a[a.index("--title") + 1]] if "--title" in a else all_titles(c.session)
    changed = 0
    for t in titles:
        if t in SKIP_PAGES:
            continue
        p = fetch(c, t)
        if not p:
            continue
        new = transform(p["text"])
        if new == p["text"]:
            continue
        age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(p["timestamp"].replace("Z", "+00:00"))).total_seconds() / 3600
        if p["user"] != BOT and age < RECENT_HOURS:
            print(f"SKIP recent human edit: {t}")
            continue
        n = new.count("{{מפה") - p["text"].count("{{מפה")
        if dry:
            print(f"=== {t} (+{n})")
            for l in difflib.unified_diff(p["text"].splitlines(), new.splitlines(), lineterm="", n=0):
                if l.startswith(("+", "-")) and not l.startswith(("+++", "---")):
                    print("  " + l[:220])
        else:
            r = c.session.post(API, data={
                "action": "edit", "title": t, "text": new, "summary": f"{SUMMARY} ({n})",
                "baserevid": p["revid"], "basetimestamp": p["timestamp"], "nocreate": "1",
                "bot": "1", "token": c._csrf_token(), "format": "json"}).json()
            if "error" in r:
                print(f"FAIL {t}: {r['error'].get('info')}")
                continue
            print(f"OK {t} +{n}")
            time.sleep(1)
        changed += 1
        if limit and changed >= limit:
            break
    print(f"pages changed: {changed}")


if __name__ == "__main__":
    main()
