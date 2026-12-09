#!/usr/bin/env python3
"""The page "ארכיון בית הראשונים בפרדספדיה": what Pardespedia has published
from the Beit Harishonim archive catalog.

Beit Harishonim have no objection to publication but asked to know about
everything published (December 2026). This page is that report, kept
current by itself: every file in קטגוריה:תמונות מארכיון בית הראשונים with the
articles that show it, and every article that cites a catalog record
(a link to phk.keysofthost.com/#/item-details/entities_<N>-A) with the records.

Only the block between the AUTO markers is rewritten; text a person writes
above or below it stays.    python3 rishonim/report.py [--dry-run]
Runs daily from cron_rishonim_report.sh.
"""
import datetime as dt
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from wiki_client import WikiClient, API_URL   # noqa: E402

PAGE = "ארכיון בית הראשונים בפרדספדיה"
CAT = "קטגוריה:תמונות מארכיון בית הראשונים"
BEGIN, END = "<!-- AUTO:RISHONIM BEGIN -->", "<!-- AUTO:RISHONIM END -->"
ITEM = re.compile(r"phk\.keysofthost\.com/#/item-details/entities_(\d+)-A")
INTRO = f"""[[בית הראשונים]] בפרדס חנה-כרכור מחזיק את הארכיון ההיסטורי של המושבה, ואת הקטלוג שלו אפשר לקרוא ברשת: [https://phk.keysofthost.com/ הקטלוג המקוון של הארכיון]. פרדספדיה נשענת עליו בהערות שוליים, ובאדיבות בית הראשונים גם מציגה ממנו תצלומים וסריקות.

הדף הזה מרכז את כל מה שפרסמנו מהקטלוג, כדי שצוות הארכיון וכל קורא יוכלו לראות אותו במקום אחד. הוא מתעדכן אוטומטית פעם ביום. טעות בפרט מהארכיון, או בקשה להסיר תמונה, אפשר לכתוב ב[[שיחה:{PAGE}|דף השיחה]].

"""


def q(c, **p):
    p.update(action="query", format="json")
    out = []
    while True:
        r = c.session.get(API_URL, params=p).json()
        out.append(r)
        if "continue" not in r:
            return out
        p.update(r["continue"])


def content(c, title):
    r = c.session.get(API_URL, params={"action": "query", "titles": title, "prop": "revisions",
                                       "rvprop": "content", "rvslots": "main", "format": "json"}).json()
    page = next(iter(r["query"]["pages"].values()))
    return page["revisions"][0]["slots"]["main"]["*"] if "revisions" in page else ""


def item_link(n):
    return f"[https://phk.keysofthost.com/#/item-details/entities_{n}-A {n}]"


def build(c):
    files = []
    for r in q(c, list="categorymembers", cmtitle=CAT, cmnamespace=6, cmlimit=500,
               cmprop="title|timestamp", cmsort="timestamp"):
        files += r["query"]["categorymembers"]
    rows = []
    for f in files:
        text = content(c, f["title"])
        m = re.search(r"\|\s*פריט\s*=\s*(\d+)", text)
        d = re.search(r"\|\s*תיאור\s*=\s*([^\n|]*)", text)
        used = []
        for r in q(c, list="imageusage", iutitle=f["title"], iulimit=500, iunamespace=0):
            used += [u["title"] for u in r["query"]["imageusage"]]
        name = f["title"].split(":", 1)[1]
        rows.append("|-\n| [[%s|60px]] || [[:%s|%s]]<br /><small>%s</small> || %s || %s || %s" % (
            f["title"], f["title"], name, (d.group(1).strip() if d else ""),
            item_link(m.group(1)) if m else "", f["timestamp"][:10],
            ", ".join(f"[[{u}]]" for u in used) or "''עוד לא בשימוש''"))
    pages = {}
    for r in q(c, list="exturlusage", euquery="phk.keysofthost.com", eunamespace=0, eulimit=500,
               euprop="title"):
        for u in r["query"]["exturlusage"]:
            pages.setdefault(u["title"], None)
    cites = []
    total_items = set()
    for title in sorted(pages):
        items = sorted(set(int(n) for n in ITEM.findall(content(c, title))))
        if not items:
            continue
        total_items.update(items)
        cites.append(f"|-\n| [[{title}]] || {len(items)} || " + ", ".join(item_link(n) for n in items))
    today = dt.date.today()
    out = [BEGIN,
           f"''עודכן ב-{today.day}/{today.month}/{today.year}: {len(files)} תמונות וסריקות, "
           f"{len(cites)} ערכים שמצטטים {len(total_items)} פריטים מהקטלוג.''", "",
           "== תמונות וסריקות שהועלו ==",
           '{| class="wikitable sortable" style="width:100%;"',
           "! !! קובץ !! פריט בקטלוג !! הועלה !! מופיע בערכים"]
    out += rows or ["|-\n| colspan=5 | ''עוד לא הועלו קבצים''"]
    out += ["|}", "", "== ערכים שמצטטים את הקטלוג ==",
            '{| class="wikitable sortable" style="width:100%;"', "! ערך !! פריטים !! מספרי הפריטים בקטלוג"]
    out += cites or ["|-\n| colspan=3 | ''עוד אין''"]
    out += ["|}", END]
    return "\n".join(out)


def main():
    c = WikiClient().login()
    block = build(c)
    r = c.session.get(API_URL, params={"action": "query", "titles": PAGE, "prop": "revisions",
                                       "rvprop": "content|timestamp|ids", "rvslots": "main", "format": "json"}).json()
    page = next(iter(r["query"]["pages"].values()))
    if "revisions" in page:
        rev = page["revisions"][0]
        old = rev["slots"]["main"]["*"]
        if BEGIN not in old or END not in old:
            sys.exit("markers missing on the page; not touching it")
        new = old[:old.index(BEGIN)] + block + old[old.index(END) + len(END):]
        extra = {"baserevid": rev["revid"], "basetimestamp": rev["timestamp"], "nocreate": 1}
    else:
        old = ""
        new = INTRO + block + "\n\n[[קטגוריה:דף מיזם]]\n"
        extra = {"createonly": 1}
    if re.sub(r"''עודכן ב-[^:]*:", "", new) == re.sub(r"''עודכן ב-[^:]*:", "", old):
        print("no change")
        return
    if "--dry-run" in sys.argv:
        print(new)
        return
    res = c.session.post(API_URL, data=dict(action="edit", title=PAGE, text=new, format="json",
                         summary="עדכון אוטומטי של הדיווח לבית הראשונים (בוטי)",
                         token=c._csrf_token(), **extra)).json()
    print(res.get("edit", {}).get("result"), res.get("error", ""))


if __name__ == "__main__":
    main()
