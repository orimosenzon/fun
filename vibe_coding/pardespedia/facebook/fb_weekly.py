"""The weekly "what's new in Pardespedia" Facebook post (from 6/12/2026).

Ori asked for a post every week, written by Claude and approved by him before
it goes out. The flow:

    gather   (cron, Sunday)  last week's changes on the wiki -> drafts/<date>.json
    (cron)   a claude -p agent writes drafts/<date>.txt from that json
    notify   (cron)          the draft goes up as a section on the bot's talk
                             page, where Ori looks, asking for approval
    publish  (after Ori approves, in a session or from the hourly talk agent)
                             fb_post.py --yes, then a "published" line under
                             the section and drafts/<date>.posted

    python3 fb_weekly.py gather [--end YYYY-MM-DD]
    python3 fb_weekly.py notify <date>
    python3 fb_weekly.py publish [<date>] [--headless]
    python3 fb_weekly.py status

The week is the seven days that end at midnight before --end (default: today).
"""
import collections
import datetime as dt
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DRAFTS = os.path.join(HERE, "drafts")
API = "https://pardespedia.info/api.php"
TALK = "שיחת משתמש:אורי מוסנזון בוט"
SUMMARY = "פוסט שבועי לפייסבוק"   # in HOUSEKEEPING_PREFIXES of check_all_bot_talk.py
SKIP_PAGES = {"עמוד ראשי", "ארכיון אירועי התרבות"}


def section_title(date):
    d = dt.date.fromisoformat(date)
    return f"טיוטת הפוסט השבועי לפייסבוק ({d.day}/{d.month}/{d.year})"


def _session():
    from wiki_client import PatientSession   # waits out the host's bot wall
    s = PatientSession()
    s.headers["User-Agent"] = "pardespedia-bot"
    return s


def _plain(wikitext, n=500):
    t = re.sub(r"\{\{[^{}]*\}\}", "", wikitext)
    t = re.sub(r"\[\[(?:קובץ|File|תמונה|קטגוריה|Category):[^\]]*\]\]", "", t)
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", "", t, flags=re.S)
    t = re.sub(r"'''?|<[^>]+>|^=+.*?=+$|\{\||\|\}|^\|-.*$", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip()[:n]


def gather(end):
    start = end - dt.timedelta(days=7)
    s = _session()
    changes, cont = [], {}
    while True:
        r = s.get(API, params=dict(
            action="query", list="recentchanges", rcstart=f"{end}T00:00:00Z",
            rcend=f"{start}T00:00:00Z", rcnamespace="0", rctype="new|edit",
            rcprop="title|user|timestamp|sizes|redirect", rclimit="500",
            format="json", **cont)).json()
        changes += r["query"]["recentchanges"]
        if "continue" not in r:
            break
        cont = r["continue"]

    new = []
    for c in changes:
        if c["type"] != "new" or "redirect" in c:
            continue
        p = s.get(API, params=dict(action="parse", page=c["title"], prop="wikitext|categories",
                                   format="json", formatversion=2)).json().get("parse")
        if not p or p["wikitext"].lstrip().startswith(("#הפניה", "#REDIRECT", "#redirect")):
            continue
        new.append({"title": c["title"], "date": c["timestamp"][:10], "bytes": c["newlen"],
                    "categories": [x["category"] for x in p.get("categories", [])
                                   if not x.get("hidden")],
                    "excerpt": _plain(p["wikitext"])})
    new_titles = {n["title"] for n in new}

    growth, edits = collections.Counter(), collections.Counter()
    for c in changes:
        if c["type"] == "edit" and c["title"] not in new_titles:
            growth[c["title"]] += c["newlen"] - c["oldlen"]
            edits[c["title"]] += 1
    expanded = [{"title": t, "bytes_added": g, "edits": edits[t]}
                for t, g in growth.most_common(15)
                if g >= 800 and t not in SKIP_PAGES]

    editors = collections.Counter(c["user"] for c in changes)

    upcoming = []
    try:
        ledger = json.load(open(os.path.join(ROOT, "events_archive.json"), encoding="utf-8"))
        horizon = end + dt.timedelta(days=14)
        for e in ledger["events"].values():
            if str(end) <= e.get("date", "") <= str(horizon):
                upcoming.append({"date": e["date"], "name": e.get("name"),
                                 "venue": e.get("venue"), "category": e.get("category")})
        upcoming.sort(key=lambda e: e["date"])
    except Exception as ex:  # the post can live without it
        print("events: skipped:", ex)

    data = {"week_start": str(start), "week_end": str(end - dt.timedelta(days=1)),
            "new_articles": new, "expanded_articles": expanded,
            "edit_count": sum(1 for c in changes if c["type"] == "edit"),
            "editors": editors.most_common(),
            "upcoming_events_14d": upcoming}
    os.makedirs(DRAFTS, exist_ok=True)
    path = os.path.join(DRAFTS, f"{end}.json")
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"DATA={path}")
    print(f"NEW={len(new)} EXPANDED={len(expanded)} EDITS={data['edit_count']} EVENTS={len(upcoming)}")
    return path


def _client():
    from wiki_client import WikiClient
    c = WikiClient()
    c.login()
    return c


def notify(date):
    txt = os.path.join(DRAFTS, f"{date}.txt")
    draft = open(txt, encoding="utf-8").read().strip()
    # links inside <pre> are plain text, but the spam filter reads the raw
    # wikitext anyway; the only link we use is pardespedia.info, which passes
    body = (
        "[[משתמש:אורי מוסנזון|אורי]], זו הטיוטה של הפוסט השבועי בפייסבוק של פרדספדיה, "
        "על מה שנוסף בוויקי בשבוע שעבר. היא עוד לא פורסמה.\n\n"
        f"<pre style=\"white-space:pre-wrap\">{draft}</pre>\n\n"
        "כדי לפרסם: לענות כאן '''מאשר''' (אפשר עם תיקונים, ואני אכניס אותם לפני הפרסום), "
        "או לבקש מקלוד בסשן \"פרסם את הפוסט השבועי\". "
        f"הטיוטה גם בקובץ <code>facebook/drafts/{date}.txt</code>.\n~~~~")
    c = _client()
    r = c.session.post(API, data={
        "action": "edit", "title": TALK, "section": "new",
        "sectiontitle": section_title(date), "text": body,
        "summary": f"{SUMMARY}: טיוטה לאישור", "token": c._csrf_token(),
        "format": "json"}).json()
    if "error" in r:
        raise RuntimeError(r["error"].get("info"))
    print("notified:", section_title(date))


def latest_unposted():
    if not os.path.isdir(DRAFTS):
        return None
    dates = sorted(f[:-4] for f in os.listdir(DRAFTS) if f.endswith(".txt")
                   and not os.path.exists(os.path.join(DRAFTS, f[:-4] + ".posted")))
    return dates[-1] if dates else None


def publish(date, headless):
    date = date or latest_unposted()
    if not date:
        sys.exit("no unposted draft")
    txt = os.path.join(DRAFTS, f"{date}.txt")
    marker = os.path.join(DRAFTS, f"{date}.posted")
    if os.path.exists(marker):
        sys.exit(f"{date} was already posted ({open(marker).read().strip()})")
    cmd = [sys.executable, os.path.join(HERE, "fb_post.py"), txt, "--yes"]
    if headless:
        cmd.append("--headless")
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    if r.returncode != 0 or "POSTED" not in r.stdout:
        sys.exit("publish failed")
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    open(marker, "w").write(now + "\n")
    try:
        import cron_alert
        c = _client()
        cron_alert.SUMMARY = SUMMARY
        cron_alert.append_to_section(c, section_title(date),
                                     f":פורסם בפייסבוק ב-{now}. ~~~~")
    except Exception as ex:
        print("talk-page note failed (the post itself is up):", ex)
    print("PUBLISHED", date)


def status():
    for f in sorted(os.listdir(DRAFTS)) if os.path.isdir(DRAFTS) else []:
        if f.endswith(".txt"):
            d = f[:-4]
            m = os.path.join(DRAFTS, d + ".posted")
            print(d, "posted " + open(m).read().strip() if os.path.exists(m) else "waiting for approval")


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "gather":
        end = dt.date.fromisoformat(a[a.index("--end") + 1]) if "--end" in a else dt.date.today()
        gather(end)
    elif a[0] == "notify":
        notify(a[1])
    elif a[0] == "publish":
        rest = [x for x in a[1:] if not x.startswith("--")]
        publish(rest[0] if rest else None, "--headless" in a)
    elif a[0] == "status":
        status()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
