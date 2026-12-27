"""The daily Facebook post: one Pardespedia article, every day at 17:00 (from 7/12/2026).

Ori asked for a daily post about one interesting article, and left the policy
to Claude ("I trust your judgment"), so unlike the weekly digest this one is
published without a person approving it. That makes the guards below the
whole safety story:

  pick     articles of MIN_BYTES+ that were never posted, not on the exclusion
           lists, from today's theme. The themes rotate so the posts vary:
           history, nature, people, places, culture and community, the
           economy. Inside a theme: weighted random, longer and illustrated
           articles first.
  write    a claude -p agent writes the post from the article text alone
           (daily_prompt.txt). It may answer SKIP for a subject that is not
           right for an unattended post (grief, a living private person,
           a live political or legal fight); the article is then never
           offered again and the next candidate is tried.
  check    every number in the post must appear in the article, the post
           must end with the article's link, and no em dash. A post that fails
           gets one rewrite with the failure spelled out, then the article is
           skipped for today.
  publish  fb_post.py --yes --headless, then the log.

    python3 fb_daily.py run [--dry-run]     # the cron job (dry run: no posting)
    python3 fb_daily.py pick                # show today's pick, change nothing
    python3 fb_daily.py status              # the last posts
"""
import datetime as dt
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
API = "https://pardespedia.info/api.php"
LOG = os.path.join(HERE, "daily_log.json")
WORK = os.path.join(HERE, "daily")
PROMPT = os.path.join(HERE, "daily_prompt.txt")
CLAUDE = os.environ.get("CLAUDE_BIN", "/home/ori/.local/bin/claude")
MIN_BYTES = 4500

# theme -> categories (without the "קטגוריה:" prefix). The first theme whose
# categories an article has is its theme; order of THEMES is the rotation.
THEMES = [
    ("היסטוריה", ["היסטוריה של פרדס חנה-כרכור", "תקופת המנדט", "מחתרות", "בית הספר החקלאי פרדס חנה",
                  "תיעוד מקומי", "היסטוריה", "1929"]),
    ("טבע וסביבה", ["טבע עירוני", "אתרי סקר הטבע העירוני", "הגנת הסביבה", "קיימות",
                    "איכות הסביבה בפרדס חנה-כרכור"]),
    ("אנשים", ["אישים בפרדס חנה-כרכור", "מייסדים ראשונים", "סופרים", "נשים בהיסטוריה של פרדס חנה-כרכור",
               "רבנים", "חברי ארגון ההגנה"]),
    ("מקומות ומבנים", ["מבנים לשימור", "בתים ראשונים", "מבני ציבור", "בתי כנסת", "רחובות", "שכונות",
                       "גני משחקים", "מרחבי פנאי וזיכרון בקהילה"]),
    ("תרבות וקהילה", ["תרבות מקומית", "אמנויות הבמה", "מחול", "אמנות", "אקטיביזם במושבה",
                      "יוזמה קהילתית", "קהילות", "ספורט", "פעילות קהילתית", "מרחבים קהילתיים"]),
    ("כלכלה ושירותים", ["עסקים ותעשייה בפרדס חנה-כרכור", "תחבורה", "תשתיות בפרדס חנה-כרכור", "בתי קפה",
                        "בריאות", "חינוך", "מוסדות חינוך", "מוסדות ביישוב", "עמותות"]),
]
# never posted unattended: working pages, transcripts, memorials of victims,
# party politics, stubs flagged for expansion
EXCLUDE_CATS = {"תמלולי ראיונות", "דף מיזם", "עזרה", "תאריכים בהיסטורה של פרדס חנה-כרכור",
                "חללי פעולות האיבה", "חברי מועצה", "ערכים להרחבה", "רשתות חברתיות", "קהילות מקוונות"}
EXCLUDE_TITLE = re.compile(r"^(רשימת|עמוד ראשי|ארכיון|תמלול|פוליטיקה|בחירות)|\d{1,2}\.\d{1,2}")


def _session():
    from wiki_client import PatientSession   # waits out the host's bot wall
    s = PatientSession()
    s.headers["User-Agent"] = "pardespedia-bot"
    return s


def load_log():
    try:
        return json.load(open(LOG, encoding="utf-8"))
    except (OSError, ValueError):
        return {"posted": [], "skipped": {}}


def save_log(log):
    json.dump(log, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def pool(s):
    titles, cont = [], {}
    while True:
        r = s.get(API, params=dict(action="query", list="allpages", apnamespace=0,
                                   apfilterredir="nonredirects", apminsize=MIN_BYTES,
                                   aplimit=500, format="json", **cont)).json()
        titles += [p["title"] for p in r["query"]["allpages"]]
        if "continue" not in r:
            break
        cont = r["continue"]
    info = {}
    for i in range(0, len(titles), 50):
        cont = {}
        while True:
            r = s.get(API, params=dict(action="query", titles="|".join(titles[i:i + 50]),
                                       prop="categories|info", cllimit=500, clshow="!hidden",
                                       format="json", **cont)).json()
            for p in r["query"]["pages"].values():
                d = info.setdefault(p["title"], {"cats": set(), "len": p.get("length", 0)})
                d["cats"] |= {c["title"].split(":", 1)[1] for c in p.get("categories", [])}
            if "continue" not in r:
                break
            cont = r["continue"]
    return info


def theme_of(cats):
    for name, tcats in THEMES:
        if cats & set(tcats):
            return name
    return None


def candidates(s, log, day=None):
    day = day or dt.date.today()
    done = {p["title"] for p in log["posted"]} | set(log["skipped"])
    by_theme = {name: [] for name, _ in THEMES}
    for t, d in pool(s).items():
        if t in done or EXCLUDE_TITLE.search(t) or d["cats"] & EXCLUDE_CATS:
            continue
        th = theme_of(d["cats"])
        if th:
            by_theme[th].append((t, d["len"]))
    # today's theme by the date, then the next ones if it ran dry
    start = day.toordinal() % len(THEMES)
    order = [THEMES[(start + k) % len(THEMES)][0] for k in range(len(THEMES))]
    rng = random.Random(day.toordinal())
    out = []
    for th in order:
        items = by_theme[th]
        weights = [min(n, 20000) for _, n in items]
        picked = []
        while items and len(picked) < 4:
            i = rng.choices(range(len(items)), weights=weights)[0]
            picked.append((th, items[i][0]))
            del items[i], weights[i]
        out += picked
    return out


def article(s, title):
    p = s.get(API, params=dict(action="parse", page=title, prop="wikitext",
                               format="json", formatversion=2)).json()["parse"]
    return p["wikitext"]


def link(title):
    # Hebrew stays readable; only the characters that end a link on Facebook are escaped
    t = title.replace(" ", "_")
    for ch, enc in (("(", "%28"), (")", "%29"), (",", "%2C"), ('"', "%22"), ("?", "%3F")):
        t = t.replace(ch, enc)
    return "https://pardespedia.info/wiki/" + t


def check(post, wikitext, title):
    problems = []
    body = post.replace(link(title), "")
    if not post.rstrip().endswith(link(title)):
        problems.append(f"השורה האחרונה חייבת להיות בדיוק הקישור {link(title)}")
    if "—" in post or " – " in post:
        problems.append("יש בפוסט מקף ארוך או קצר כסימן פיסוק")
    if "**" in post or re.search(r"^#", post, re.M):
        problems.append("יש בפוסט סימני מרקדאון")
    plain = re.sub(r"[\s,]", "", wikitext)
    for num in set(re.findall(r"\d[\d,.]*\d|\d", body)):
        if re.sub(r"[,]", "", num).rstrip(".") not in plain:
            problems.append(f"המספר {num} לא מופיע בערך")
    if len(body) > 1500:
        problems.append("הפוסט ארוך מדי (יותר מ-1,500 תווים)")
    return problems


def write_post(title, wikitext, theme, out, feedback=""):
    os.makedirs(WORK, exist_ok=True)
    src = out.replace(".txt", ".wiki")
    open(src, "w", encoding="utf-8").write(wikitext)
    prompt = (open(PROMPT, encoding="utf-8").read() +
              f"\n\nשם הערך: {title}\nהנושא של היום: {theme}\nהקישור לשורה האחרונה: {link(title)}\n"
              f"קובץ הערך (ויקיטקסט): {src}\nקובץ הפלט: {out}\n")
    if feedback:
        prompt += f"\nטיוטה קודמת נפסלה בבדיקה האוטומטית. תקן ושמור מחדש:\n{feedback}\n"
    if os.path.exists(out) and not feedback:
        os.remove(out)
    subprocess.run([CLAUDE, "-p", prompt, "--model", "opus", "--permission-mode", "acceptEdits",
                    "--allowedTools", "Read,Write", "--max-budget-usd", "1.00",
                    "--no-session-persistence"], capture_output=True, text=True, timeout=900)
    return open(out, encoding="utf-8").read().strip() if os.path.exists(out) else ""


def run(dry):
    s = _session()
    log = load_log()
    today = dt.date.today().isoformat()
    if any(p["date"] == today for p in log["posted"]):
        print("already posted today")
        return
    for theme, title in candidates(s, log)[:6]:
        print(f"candidate: [{theme}] {title}")
        wikitext = article(s, title)
        out = os.path.join(WORK, f"{today}.txt")
        post = write_post(title, wikitext, theme, out)
        if not post:
            print("  agent wrote nothing")
            continue
        if post.startswith("SKIP"):
            print("  agent skipped:", post[:200])
            log["skipped"][title] = post[:200]
            save_log(log)
            continue
        problems = check(post, wikitext, title)
        if problems:
            print("  check failed:", problems)
            post = write_post(title, wikitext, theme, out, "\n".join("- " + p for p in problems))
            problems = check(post, wikitext, title) if post and not post.startswith("SKIP") else ["no post"]
            if problems:
                print("  still failing, next candidate:", problems)
                continue
        print("----\n" + post + "\n----")
        if dry:
            print("dry run: not posting")
            return
        for attempt in range(3):   # the Chrome profile may be busy for a few minutes
            r = subprocess.run([sys.executable, os.path.join(HERE, "fb_post.py"), out, "--yes", "--headless"],
                               capture_output=True, text=True)
            if "POSTED" in r.stdout:
                break
            print(f"  post attempt {attempt + 1} failed:", (r.stdout + r.stderr)[-400:])
            time.sleep(300)
        else:
            sys.exit("publish failed")
        log["posted"].append({"date": today, "title": title, "theme": theme})
        save_log(log)
        print("POSTED", title)
        # the same post in the local groups that fit it (Ori, 27/12/2026);
        # a failure there never fails the daily post
        time.sleep(240)
        r = subprocess.run([sys.executable, os.path.join(HERE, "fb_groups.py"), "share", out,
                            "--theme", theme, "--title", title, "--headless"],
                           capture_output=True, text=True, timeout=1800)
        print("groups:", (r.stdout + r.stderr)[-800:])
        return
    sys.exit("no candidate made it through today")


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "run":
        run("--dry-run" in a)
    elif a[0] == "pick":
        for th, t in candidates(_session(), load_log())[:6]:
            print(th, "|", t)
    elif a[0] == "status":
        for p in load_log()["posted"][-14:]:
            print(p["date"], p["theme"], p["title"])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
