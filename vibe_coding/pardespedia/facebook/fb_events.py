"""Facebook events in the moshava, for the culture board (from 7/12/2026).

The research pass of 6/12/2026 found that many events at the Artists' Stables,
the performing arts center and the community center are published only on
Facebook, and never reach the board. This collects them, read-only, with the
Pardes Pedia account (persistent Chrome profile, see fb_post.py), into
fb_events.json. update_events.py reads that file as one more source
(fetch_facebook); it never talks to Facebook itself, so a Facebook problem can
not take the board down.

    python3 fb_events.py            # nightly, from cron_fb_events.sh (23:15)
    python3 fb_events.py --list     # print what the cache holds, no browsing
    python3 fb_events.py --rejudge  # apply edited rules to the cache, no browsing

How:
  1. event search for each query in fb_events_rules.json, a few scrolls each:
     collects /events/<id> links (and the "suggested events" on event pages)
  2. opens each event not seen yet (or seen more than REFRESH_DAYS ago and
     still upcoming), at most MAX_DETAIL per night, and reads the embedded
     data: start_timestamp, event_place, is_canceled; the title and the
     description from the page text
  3. keeps public events only ("Anyone on or off Facebook"), inside the
     moshava (area tokens), not matching a deny rule

Read only, human pace. A checkpoint or an "unusual activity" page stops the run
with exit code 3, and the cron wrapper alerts on the bot's talk page.
The cover image of a kept event is saved to facebook/covers/<id>.jpg, and
update_events.py uploads it to the board (Ori, 7/12/2026: whoever publishes
an event wants it seen, flyers included).
"""
import datetime as dt
import json
import os
import random
import re
import sys
import time
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "fb_events.json")
RULES = os.path.join(HERE, "fb_events_rules.json")
PROFILE = os.path.expanduser("~/.config/pardespedia/fb_profile")
TZ = ZoneInfo("Asia/Jerusalem")
MAX_DETAIL = 30
REFRESH_DAYS = 3
COVERS = os.path.join(HERE, "covers")
SCROLLS = 3
WARN_WORDS = ["unusual activity", "temporarily blocked", "We limit how often",
              "You’re Temporarily Blocked", "Your account has been locked"]


def pause(a=4, b=9):
    time.sleep(a + random.random() * (b - a))


def load(path, default):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def strip_marks(s):
    return re.sub(r"[‎‏‪-‮⁦-⁩]", "", s or "").strip()


def _json_str(html, key):
    m = re.search(r'"%s":"((?:[^"\\]|\\.)*)"' % re.escape(key), html)
    return json.loads('"' + m.group(1) + '"') if m else ""


def guard(pg):
    body = pg.locator("body").inner_text(timeout=10000)
    if "checkpoint" in pg.url or "/login" in pg.url or any(w in body for w in WARN_WORDS):
        print("STOP: Facebook checkpoint/login/warning at", pg.url)
        sys.exit(3)


def event_links(pg):
    hrefs = pg.eval_on_selector_all('a[href*="/events/"]', "els=>els.map(e=>e.href)")
    ids = []
    for h in hrefs:
        m = re.search(r"/events/(\d{8,})", h)
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    return ids


def read_event(pg, eid):
    pg.goto(f"https://www.facebook.com/events/{eid}/", wait_until="domcontentloaded")
    pause(6, 10)
    guard(pg)
    html = pg.content()
    main = pg.locator('div[role="main"]').first.inner_text(timeout=15000)
    # the event itself ends where Facebook's own lists begin: other events
    # there must not make an event elsewhere look local
    for cut in ("\nGuests\n", "\nMeet your host", "\nSuggested events", "\nPopular with friends"):
        main = main.split(cut)[0]
    m = re.search(r'"start_timestamp":(\d+)', html)
    if not m:
        return None
    start = dt.datetime.fromtimestamp(int(m.group(1)), TZ)
    sentence = strip_marks(_json_str(html, "day_time_sentence")).replace(" ", " ")
    lines = [strip_marks(l) for l in main.split("\n")]
    lines = [l for l in lines if l]
    title = ""
    for i, l in enumerate(lines):
        if sentence and l.replace(" ", " ") == sentence and i + 1 < len(lines):
            title = lines[i + 1]
            break
    if not title:
        title = strip_marks(_json_str(html, "name"))
    place = strip_marks(_json_str(html, "contextual_name")) or ""
    public = "Anyone on or off Facebook" in main
    desc = ""
    if "Anyone on or off Facebook" in main:
        after = main.split("Anyone on or off Facebook", 1)[1]
        after = after.split("See more")[0].split("\nGuests")[0]
        desc = re.sub(r"\s+", " ", strip_marks(after)).strip()[:400]
    tickets = ""
    mt = re.search(r"\nTickets\n([^\n]+)\n", main)
    if mt and "." in mt.group(1) and " " not in mt.group(1).strip():
        tickets = strip_marks(mt.group(1))
        if not tickets.startswith("http"):
            tickets = "https://" + tickets
    # the block that describes the place (name, address line) comes after "Find tickets"
    area_text = " ".join(lines[:40]) + " " + place
    return {"id": eid, "url": f"https://www.facebook.com/events/{eid}/",
            "title": title, "start": start.isoformat(), "place": place,
            "public": public, "cancelled": '"is_canceled":true' in html,
            "desc": desc, "tickets": tickets, "area_text": area_text[:1500],
            "fetched": dt.datetime.now(TZ).isoformat(timespec="seconds"),
            "suggested": event_links(pg)}


def save_cover(pg, eid):
    """The event's cover, as the page shows it, to covers/<id>.jpg.

    The cover is the wide picture at the head of the event (top < 400px,
    rendered 400px+ wide); of its renderings the largest file is taken.
    Not the "cover_photo" in the page's JSON: that one can belong to a
    suggested event, and 8 of 17 events got the same flyer (7/12/2026).
    Facebook image links expire after some days, so the bytes are kept."""
    imgs = pg.eval_on_selector_all('div[role="main"] img', """els => els.map(e => {
        const r = e.getBoundingClientRect();
        return [r.top + window.scrollY, r.width, e.naturalWidth, e.src]; })""")
    imgs = sorted((i for i in imgs if i[0] < 400 and i[1] >= 400), key=lambda i: -i[2])
    if not imgs:
        return ""
    r = pg.request.get(imgs[0][3])
    if r.status != 200 or len(r.body()) < 5000:
        return ""
    os.makedirs(COVERS, exist_ok=True)
    path = os.path.join(COVERS, f"{eid}.jpg")
    with open(path, "wb") as f:
        f.write(r.body())
    return path


def keep(ev, rules):
    if not ev or not ev.get("public"):
        return False
    # local = the venue, or one of the address lines Facebook shows ("..., Israel"),
    # names the moshava. Not the title: "Tel Aviv, Pardes Hanna, Zoom" in a
    # title is a class that also meets elsewhere (the Reading grove one, 7/12/2026)
    segs = [ev.get("place", "")] + re.findall(r"[^·…]{0,50}(?:Israel|ישראל)", ev.get("area_text", ""))
    if not any(t in s for s in segs for t in rules["area_tokens"]):
        return False
    hay = ev.get("title", "") + " " + ev.get("desc", "")
    if any(d in hay for d in rules["deny"]):
        return False
    if any(d in ev.get("place", "") for d in rules.get("deny_places", [])):
        return False
    # the organizer ("Event by X"): a real-estate agent's open house is an ad, not
    # an event (פרץ נדל"ן, חברון 15, 20/12/2026)
    host = re.search(r"Event by (.{0,60})", ev.get("area_text", ""))
    if host and any(d in host.group(1) for d in rules.get("deny_hosts", [])):
        return False
    return True


def run():
    from playwright.sync_api import sync_playwright
    rules = load(RULES, {})
    cache = load(CACHE, {"events": {}})
    evs = cache["events"]
    now = dt.datetime.now(TZ)
    found = []
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            PROFILE, channel="chrome", headless=True, locale="he-IL",
            viewport={"width": 1280, "height": 1400})
        pg = ctx.pages[0] if ctx.pages else ctx.new_page()
        try:
            for q in rules["queries"]:
                pg.goto("https://www.facebook.com/search/events?q=" + q, wait_until="domcontentloaded")
                pause(6, 10)
                guard(pg)
                for _ in range(SCROLLS):
                    pg.mouse.wheel(0, 2500)
                    pause(2.5, 4.5)
                ids = event_links(pg)
                print(f"search {q!r}: {len(ids)} events")
                found += [i for i in ids if i not in found]
                pause()

            def due(eid):
                ev = evs.get(eid)
                if not ev:
                    return True
                start = dt.datetime.fromisoformat(ev["start"]) if ev.get("start") else None
                if start and start < now:
                    return False
                # kept before covers were saved (7/12/2026): read once more for it
                if ev.get("keep") and "cover" not in ev:
                    return True
                fetched = dt.datetime.fromisoformat(ev["fetched"])
                return (now - fetched).days >= REFRESH_DAYS

            queue = [i for i in found if due(i)]
            done = 0
            while queue and done < MAX_DETAIL:
                eid = queue.pop(0)
                try:
                    ev = read_event(pg, eid)
                except SystemExit:
                    raise
                except Exception as ex:
                    print("  event", eid, "failed:", str(ex)[:120])
                    continue
                done += 1
                if not ev:
                    evs[eid] = {"id": eid, "fetched": now.isoformat(timespec="seconds"), "start": None}
                    continue
                ev["keep"] = keep(ev, rules)
                if ev["keep"]:
                    try:
                        ev["cover"] = save_cover(pg, eid)
                    except Exception as ex:
                        print("  cover", eid, "failed:", str(ex)[:120])
                        ev["cover"] = ""
                evs[eid] = ev
                print(f"  {ev['start'][:16]} {'KEEP' if ev['keep'] else 'skip'} {ev['title'][:60]} @ {ev['place'][:40]}")
                # suggested events on a kept page are often local too
                if ev["keep"]:
                    for s in ev.get("suggested", []):
                        if s not in found:
                            found.append(s)
                            if due(s):
                                queue.append(s)
                pause()
        finally:
            ctx.close()
            # the rules may have changed since an event was read: judge all again
            for v in evs.values():
                if v.get("start"):
                    v["keep"] = keep(v, rules)
            # drop events that ended more than 30 days ago
            cutoff = (now - dt.timedelta(days=30)).isoformat()
            cache["events"] = {k: v for k, v in evs.items()
                               if not v.get("start") or v["start"] >= cutoff}
            cache["updated"] = dt.datetime.now(TZ).isoformat(timespec="seconds")
            tmp = CACHE + ".tmp"
            json.dump(cache, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            os.replace(tmp, CACHE)
    kept = [v for v in cache["events"].values() if v.get("keep")]
    print(f"done: {len(found)} found, {done} read, {len(kept)} kept in cache")


def list_cache():
    cache = load(CACHE, {"events": {}})
    rules = load(RULES, {})
    for v in cache["events"].values():
        if v.get("start"):
            v["keep"] = keep(v, rules)
    if "--rejudge" in sys.argv:
        json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for v in sorted(cache["events"].values(), key=lambda v: v.get("start") or ""):
        if v.get("start"):
            print(v["start"][:16], "KEEP" if v.get("keep") else "skip", v["title"][:60], "@", v.get("place", "")[:40])


if __name__ == "__main__":
    list_cache() if ("--list" in sys.argv or "--rejudge" in sys.argv) else run()
