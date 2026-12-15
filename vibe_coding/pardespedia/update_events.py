#!/usr/bin/env python3
"""Update the events board on the pardespedia main page ("עמוד ראשי").

Pulls events from several structured sources in the moshava, keeps the ones in
the coming week (N days, today included; default 7), merges + de-duplicates them, and rebuilds the auto-managed
events board inside the "אירועי תרבות ובילוי קרובים" section of the main page
(between the AUTO markers). Content outside the AUTO markers is preserved.

Since 28/9/2026 the board is a list of cards, not a table: one card per event,
always in chronological order under a heading per day, each with a large
flyer and everything a person asks before going (when and until when, where
with a map link, price, who is on, a short description, links to book). The
sortable table it replaced was traded away on purpose for readability.
(The old standalone page "אירועי תרבות ובילוי בפרדס חנה-כרכור" was retired in
favour of showing the board directly on the main page.)

Each card gets, where possible:
  * an image — the event's flyer, downloaded + uploaded to the
    wiki at low resolution under a fair-use rationale (external hotlinking is
    disabled on pardespedia). Filenames are stable per event, so re-runs skip
    images that already exist.
  * a video — looked up in event_videos.json, a hand-maintained
    map of event-name → YouTube id (the feeds carry no video data). The script
    reads it every run, so curated videos persist across automatic updates.

Sources (each is best-effort — a failing source is logged and skipped):
  * eventschedule.com hub  — clean JSON feed, aggregates many venues.
  * מרכז אמנויות הבמה (מתנ"ס) — schema.org JSON-LD embedded in its Tickchak page.
  * "עמק הופעות" (emeklive.co.il) — a second eventschedule instance, same feed
    shape, but regional rather than local: most of what it lists happens well
    outside the moshava, so it is filtered harder (see fetch_emeklive).
  * "חיבור מקומי" (pardes-events-hub) — a moshava events site whose Supabase
    table is world-readable; residents submit events there directly.

Usage:
    python3 update_events.py [--days 7] [--dry-run] [--no-images]

Deterministic (no LLM) — safe to run unattended from cron.
"""
import argparse
import calendar
import datetime as dt
import hashlib
import io
import json
import os
import re
import sys
import urllib.parse

import requests

from wiki_client import WikiClient, API_URL
import archive_events

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_MAP_FILE = os.path.join(HERE, "event_videos.json")
MANUAL_FILE = os.path.join(HERE, "manual_events.json")
MANUAL_HORIZON_DAYS = 70  # how far ahead to expand recurring manual events

MAIN_TITLE = "עמוד ראשי"
MAIN_HEADING = "אירועי תרבות ובילוי קרובים"
TODAY_HEADING = "היום במושבה"
MAIN_ANCHOR = "== מידע עירוני =="  # fallback: insert the section just before this

ES_FEED_URL = "https://pardeshanna.eventschedule.com/api/calendar-events"
ES_HUB_URL = "https://pardeshanna.eventschedule.com"
ES_LABEL = f"[{ES_HUB_URL} לוח האירועים של פרדס חנה-כרכור (eventschedule)]"
MATNAS_URL = "https://live.tickchak.co.il/matans-pardes-hana"
MATNAS_LABEL = "[https://live.tickchak.co.il/matans-pardes-hana מרכז אמנויות הבמה — מתנ\"ס פרדס חנה]"
MATNAS_VENUE = "מרכז אמנויות הבמה (מתנ\"ס)"
HAULAM_URL = "https://haulam-phk.smarticket.co.il/"
HAULAM_LABEL = "[https://haulam-phk.smarticket.co.il האולם — בית תרבות מקומי פרכו\"ר]"
HAULAM_VENUE = "האולם — בית תרבות מקומי פרכו\"ר"

# "עמק הופעות" runs on the same eventschedule software as the moshava's own hub
# (same feed path, same JSON), so it reuses the same parser. What differs is
# reach: it covers the whole region — Hod Hasharon and Kfar Saba out-number
# Pardes Hanna on it — so an unrecognised locality there means "somewhere in
# the region", not "probably the moshava". See fetch_emeklive.
EMEK_FEED_URL = "https://emeklive.co.il/api/calendar-events"
EMEK_HUB_URL = "https://emeklive.co.il"
EMEK_LABEL = f"[{EMEK_HUB_URL} עמק הופעות]"

# "חיבור מקומי" — a moshava events site (Lovable front end over Supabase).
# Its `events` table is readable with the anon key the site ships in its own
# client bundle; that key is public by design, and this is the same read the
# web page performs. If the read ever starts returning 401, re-take the key
# from the bundle at pardes-events-hub.lovable.app/assets/index-*.js.
HUB_URL = "https://pardes-events-hub.lovable.app"
HUB_API = "https://gcuonacegmuzwrjxwtfe.supabase.co/rest/v1/events"
HUB_ANON_KEY = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSI"
    "sInJlZiI6ImdjdW9uYWNlZ211endyanh3dGZlIiwicm9sZSI6ImFub24iLCJ"
    "pYXQiOjE3ODQwMjQ1NjYsImV4cCI6MjA5OTYwMDU2Nn0.FzfLcPR9GpF3zTN"
    "wgLJnz1NvQMhFoIEwoSSeTUe2TEc"
)
HUB_LABEL = f"[{HUB_URL} חיבור מקומי — לוח האירועים של פרדס חנה-כרכור]"
# The site stores start times in UTC and renders them with toLocaleString, so
# the wall-clock time a resident sees is the value converted to Israel time.
IL_TZ = "Asia/Jerusalem"

AUTO_START = "<!-- AUTO:START — אזור מתעדכן אוטומטית, אל תערוך ידנית -->"
AUTO_END = "<!-- AUTO:END -->"
TODAY_AUTO_START = "<!-- AUTO:TODAY:START — אזור מתעדכן אוטומטית, אל תערוך ידנית -->"
TODAY_AUTO_END = "<!-- AUTO:TODAY:END -->"
TODAY_MAX = 3  # at most this many events surfaced in the "today" highlight box

HE_WEEKDAYS = {0: "שני", 1: "שלישי", 2: "רביעי", 3: "חמישי", 4: "שישי", 5: "שבת", 6: "ראשון"}
HE_MONTHS = {
    1: "ינואר", 2: "פברואר", 3: "מרץ", 4: "אפריל", 5: "מאי", 6: "יוני",
    7: "יולי", 8: "אוגוסט", 9: "ספטמבר", 10: "אוקטובר", 11: "נובמבר", 12: "דצמבר",
}
# The closed vocabulary of the board's "סוג" column. That column is sortable,
# which is the whole reason it must be closed: a reader sorting it to find the
# community events should land on one block, not on four — "קהילה",
# "פעילות קהילתית", "שוק קהילתי" and "ספורט וקהילה" all sorted apart while
# meaning nearly the same thing, because the feeds and manual_events.json each
# invented their own wording. Everything now passes through canonical_category()
# in _row(), so there is exactly one place where a label can enter the board.
#
# Keep this list short. A type with one member is not a type — the event's own
# name already says "שוק קהילתי"; the column only has to answer "what kind".
CATEGORIES = [
    "מופעים והופעות", "תיאטרון", "סטנדאפ וקומדיה", "מסיבות ופסטיבלים",
    "אמנות ותרבות", "הרצאות וסדנאות", "ספורט", "קהילה", "משפחה וילדים",
    "רוחניות והתפתחות אישית",
]

# alias -> canonical. English keys are matched case-insensitively.
CATEGORY_HE = {
    "Concerts": "מופעים והופעות", "MusicEvent": "מופעים והופעות",
    "Event": "מופעים והופעות", "מופע": "מופעים והופעות",
    "מוזיקה": "מופעים והופעות",
    # eventschedule's Hebrew UI renders "Concerts" as "קונצרטים", but in
    # current Hebrew a קונצרט is classical music; a gig at a pub is a הופעה.
    # Translationese caught by Ori on 14/9/2026.
    "קונצרטים": "מופעים והופעות", "קונצרט": "מופעים והופעות",
    "חינוך": "הרצאות וסדנאות",
    "TheaterEvent": "תיאטרון",
    "ComedyEvent": "סטנדאפ וקומדיה", "סטנד-אפ": "סטנדאפ וקומדיה",
    "סטנדאפ": "סטנדאפ וקומדיה",
    "Parties & Festivals": "מסיבות ופסטיבלים", "מסיבה": "מסיבות ופסטיבלים",
    "פסטיבל": "מסיבות ופסטיבלים", "מסיבות ומועדונים": "מסיבות ופסטיבלים",
    "Art & Culture": "אמנות ותרבות", "תערוכה": "אמנות ותרבות",
    "אמנות": "אמנות ותרבות", "קולנוע": "אמנות ותרבות",
    "Workshops": "הרצאות וסדנאות", "סדנאות": "הרצאות וסדנאות",
    "סדנה": "הרצאות וסדנאות", "הרצאה": "הרצאות וסדנאות",
    "Sports": "ספורט", "ספורט וקהילה": "ספורט",
    "Community": "קהילה", "פעילות קהילתית": "קהילה",
    "שוק קהילתי": "קהילה", "שוק": "קהילה",
    "מפגש קהילתי": "קהילה",
    "מופע ילדים": "משפחה וילדים", "פעילות משפחתית": "משפחה וילדים",
    "ילדים": "משפחה וילדים", "משפחה": "משפחה וילדים",
    "Personal Growth": "רוחניות והתפתחות אישית",
    "התפתחות אישית": "רוחניות והתפתחות אישית",
    "צמיחה אישית": "רוחניות והתפתחות אישית",
    "Spirituality": "רוחניות והתפתחות אישית",
    "רוחניות": "רוחניות והתפתחות אישית",
    # "חיבור מקומי" stores its categories as English slugs. "special" is that
    # site's catch-all rather than a type, so it is resolved per event in
    # hub_category() instead of here.
    "music": "מופעים והופעות", "culture": "אמנות ותרבות",
    "community": "קהילה", "family": "משפחה וילדים",
    "thrift": "קהילה", "initiative": "קהילה",
}
_CATEGORY_LOOKUP = {k.casefold(): v for k, v in CATEGORY_HE.items()}
_CATEGORY_LOOKUP.update({c.casefold(): c for c in CATEGORIES})  # canonical is its own alias


def canonical_category(name) -> str:
    """Fold a source's category wording into the board's vocabulary.

    Warns once per unknown label. The venues register themselves on the
    eventschedule hub and pick their own categories, so new wordings keep
    arriving — this log line is what makes the next one visible instead of
    letting it quietly open an eleventh column value.
    """
    name = (name or "").strip()
    if not name:
        return ""
    canon = _CATEGORY_LOOKUP.get(name.casefold())
    if canon:
        return canon
    if name not in _SEEN_UNKNOWN_CATEGORIES:
        _SEEN_UNKNOWN_CATEGORIES.add(name)
        print(f"  category outside the vocabulary, passed through as-is: "
              f"{name!r}", file=sys.stderr)
    return name


category_he = canonical_category  # older call sites

_SEEN_UNKNOWN_CATEGORIES = set()


def he_date(d: dt.date) -> str:
    return f"{d.day} ב{HE_MONTHS[d.month]} {d.year}"


def wiki_escape(text: str) -> str:
    return (text or "").replace("|", "‖").strip()


def clean_name(text: str) -> str:
    """An event name as a person would type it.

    eventschedule keeps "Artist: subtitle" and most venues leave the subtitle
    blank, so gigs arrive as "רונן ברק:" — the colon is the form's, not the
    event's. Doubled spaces come from the same kind of copy-paste.
    """
    text = re.sub(r"\s+", " ", wiki_escape(text))
    return text.rstrip(" :").strip()


# eventschedule venue strings are pipe-separated and end with the locality:
#   "מרכז ללימוד תורה | פרדס חנה-כרכור"
#   "סוזן דלל | אולם אריסון | תל אביב-יפו"
# The board is a moshava board, but the hub is open to self-registration and
# performers list out-of-town dates on it too — a Suzanne Dellal show in Tel
# Aviv reached the main page this way. So the locality decides inclusion.
# HOME localities render as before (bare venue name, maps link into the
# moshava); NEARBY ones are kept but must say where they are, or a reader
# assumes the moshava. Anything else is dropped and logged, never silently.
HOME_LOCALITIES = {
    "פרדס חנה-כרכור", "פרדס חנה כרכור", "פרדס חנה", "כרכור",
    "pardes hanna-karkur", "pardes hanna karkur", "pardes hanna", "karkur",
}
NEARBY_LOCALITIES = {
    "חדרה": "חדרה", "מעיין צבי": "מעיין צבי", "maayan tzvi": "מעיין צבי",
    "בנימינה": "בנימינה", "בנימינה-גבעת עדה": "בנימינה", "גבעת עדה": "גבעת עדה",
    "כפר פינס": "כפר פינס", "עין שמר": "עין שמר", "גן שמואל": "גן שמואל",
    "משמרות": "משמרות", "תלמי אלעזר": "תלמי אלעזר", "מנשה": "מנשה",
    "אור עקיבא": "אור עקיבא", "זכרון יעקב": "זכרון יעקב", "קיסריה": "קיסריה",
}
_SEEN_UNKNOWN_LOCALITIES = set()


def split_venue(name: str):
    """Split an eventschedule venue string into (display name, locality).

    Locality is "" when the string carries no pipe and is not itself a bare
    locality — the caller then has nothing to judge by.
    """
    parts = [p.strip() for p in (name or "").split("|") if p.strip()]
    if not parts:
        return "", ""
    if len(parts) == 1:
        only = parts[0]
        return ("", only) if only.casefold() in HOME_LOCALITIES else (only, "")
    return " ".join(parts[:-1]).strip(), parts[-1]


def locality_kind(locality: str) -> str:
    """"home" / "nearby" / "away" / "unknown" for a locality string."""
    key = (locality or "").strip().casefold()
    if not key:
        return "unknown"
    if key in HOME_LOCALITIES:
        return "home"
    if key in NEARBY_LOCALITIES:
        return "nearby"
    return "away"


def clean_venue(name: str) -> str:
    """Display name for a venue: bare in the moshava, "(town)" outside it."""
    venue, locality = split_venue(name)
    kind = locality_kind(locality)
    if kind == "nearby":
        town = NEARBY_LOCALITIES[locality.strip().casefold()]
        return f"{venue} ({town})" if venue else town
    return venue


def in_area(name: str, unknown_ok: bool = True) -> bool:
    """Whether an event at this venue belongs on a Pardes Hanna-Karkur board.

    `unknown_ok` decides what an unrecognised locality means, and that depends
    entirely on the feed. On the moshava's own hub a nameless venue is far
    more likely to be local than not, so it is kept (and logged, so a wrong
    guess shows up in the cron log rather than silently). On a regional feed
    like emeklive the same silence means "somewhere in the region", where the
    moshava is the minority — there an unknown venue is dropped, because a
    "הקליקו למיקום" event put on the board asserts a location nobody checked.
    """
    _, locality = split_venue(name)
    kind = locality_kind(locality)
    if kind in ("home", "nearby"):
        return True
    if kind == "away":
        print(f"  מחוץ לאזור, האירוע לא נכלל: {name!r}", file=sys.stderr)
        return False
    if name and name not in _SEEN_UNKNOWN_LOCALITIES:
        _SEEN_UNKNOWN_LOCALITIES.add(name)
        print(f"  יישוב לא מזוהה בשם המקום, האירוע "
              f"{'נכלל בכל זאת' if unknown_ok else 'לא נכלל'}: {name!r}",
              file=sys.stderr)
    return unknown_ok


def maps_link(venue: str) -> str:
    """Google Maps search link for a venue, forced to Hebrew UI (hl=iw).

    `venue` is a display name from clean_venue(), so an out-of-town one already
    carries its town in parentheses — searching that verbatim beats appending
    "פרדס חנה-כרכור" to a venue that is not there. Only a known town counts:
    plenty of venue names end in an ordinary parenthetical (מרכז אמנויות הבמה
    (מתנ"ס)) that must not be mistaken for a locality.
    """
    venue = (venue or "").strip()
    towns = set(NEARBY_LOCALITIES.values())
    m = re.search(r"^(.*?)\s*\(([^()]+)\)$", venue)
    if m and m.group(2).strip() in towns:
        query = f"{m.group(1).strip()}, {m.group(2).strip()}"
    elif any(venue.casefold().endswith(loc) for loc in HOME_LOCALITIES):
        query = venue  # the venue string already names the moshava
    else:
        query = f"{venue}, פרדס חנה-כרכור"
    return f"https://www.google.com/maps/search/?api=1&query={urllib.parse.quote(query)}&hl=iw"


def price_label(price, is_free: bool = False) -> str:
    """Entry-fee label — "" when the source simply did not say.

    A feed that sends is_free=false with ticket_price=null is withholding the
    price, not declaring one: eventschedule sends exactly that for every Torah
    Learning Center class. Returning "בתשלום" there made the board assert that
    free community classes cost money, so silence now stays silence and
    the card simply leaves the price line out.
    """
    if is_free:
        return "חינם"
    if price in (None, ""):
        return ""
    if price not in ("0.00", "0", 0):
        try:
            val = float(price)
            if val > 0:
                return f"₪{val:.0f}" if val == int(val) else f"₪{val:.2f}"
        except (TypeError, ValueError):
            pass
    return "בתשלום"


def norm(s: str) -> str:
    """Normalize a name for fuzzy matching / de-dup (drop spaces & punctuation)."""
    return re.sub(r"[^0-9a-zא-ת]", "", (s or "").lower())


def _sort_key(d, time) -> str:
    """Canonical "<ISO date>T<HH:MM>" ordering key.

    Sources hand us different shapes for the same instant — eventschedule emits
    "2026-07-28 18:00:00", the others "2026-07-28T17:30" — and since " " < "T",
    string-sorting the raw values put every space-form event ahead of every
    T-form one on the same day, whatever the hour. Rebuild the key from the
    date and the leading HH:MM so ordering is time-based. Events with no time
    ("all day") sort to the end of their day.
    """
    m = re.match(r"\s*(\d{1,2}):(\d{2})", time or "")
    hhmm = f"{int(m.group(1)):02d}:{m.group(2)}" if m else "99:99"
    return f"{d.isoformat()}T{hhmm}"


DESC_MAX = 280  # characters of blurb on a card; the event page has the rest


def clean_blurb(text: str, name: str = "") -> str:
    """A short, single-paragraph description fit for a card.

    Sources hand us anything from a one-line tagline (eventschedule's
    short_description) to a multi-paragraph post a resident typed into
    "חיבור מקומי". Collapse it to one paragraph, drop a leading repeat of the
    event name ("ירון אילן במופע ... - הופעה עם...") and cut at a word
    boundary. Ticket sites also append sales boilerplate ("הזמן עכשיו לפני
    שיגמרו!"), which says nothing about the event and is dropped.
    """
    s = re.sub(r"\s+", " ", text or "").strip()
    if not s:
        return ""
    if name and s.startswith(name):
        s = s[len(name):].lstrip(" -–:·,")
    s = re.split(r"(?:עוד הופעה בקטגוריית|הזמינו? עכשיו|הזמן עכשיו|כרטיסים במחירים)", s)[0]
    s = re.sub(r"\s*(?:יום\s+\S+\s+)?\d{1,2}/\d{1,2}/\d{4}\s*", " ", s).strip(" -–·,")
    if len(s) > DESC_MAX:
        s = s[:DESC_MAX].rsplit(" ", 1)[0].rstrip(" ,.-–") + "…"
    return s


def clean_url(url: str) -> str:
    """Unwrap Facebook's outbound redirect (l.facebook.com/l.php?u=...) to the
    real target and drop fbclid. The wiki's spam filter blocks l.php, and one
    such link in a feed used to fail the whole main-page edit."""
    u = (url or "").strip()
    p = urllib.parse.urlsplit(u)
    if p.netloc.endswith("facebook.com") and p.path == "/l.php":
        target = urllib.parse.parse_qs(p.query).get("u", [""])[0]
        if not target:
            return ""
        u = target
        p = urllib.parse.urlsplit(u)
    q = [(k, v) for k, v in urllib.parse.parse_qsl(p.query, keep_blank_values=True)
         if k != "fbclid"]
    return urllib.parse.urlunsplit(p._replace(query=urllib.parse.urlencode(q)))


def _clean_links(links) -> list:
    out = []
    for label, u in links or []:
        cu = clean_url(u)
        if not cu:
            continue
        # a label guessed from the redirect ("פייסבוק") is re-guessed from the target
        out.append((link_label(cu) if label == link_label(u) else label, cu))
    return out


def _row(d, time, name, url, category, venue, entry, key, image_url, date_label=None,
         desc="", duration=None, people="", links=None, cancelled=False) -> dict:
    url, links = clean_url(url), _clean_links(links)
    return {"date": d, "time": time, "name": clean_name(name), "url": url or "",
            # card details: a short blurb, how long it runs (hours), who is on
            # stage or organising, extra links beyond the main one (label, url),
            # and whether the source marked it cancelled
            "desc": clean_blurb(desc, clean_name(name)), "duration": duration,
            "people": wiki_escape(people), "links": links or [], "cancelled": cancelled,
            # every source funnels its category wording through one gate here,
            # so the sortable "סוג" column keeps a single vocabulary
            "category": canonical_category(category),
            "venue": wiki_escape(venue), "entry": entry,
            "sort": _sort_key(d, time), "key": key, "image_url": image_url or "",
            "image_file": None, "video_id": None, "date_label": date_label,
            # set by merge_venue_day() when several events at one venue on one
            # day are folded into this row: "parts" keeps the originals (the
            # "today" cards still show one card per event), "name_markup" is the
            # pre-rendered multi-line cell for the board.
            # set by cap_per_venue() on the last surviving row of an over-full
            # venue: how many of that venue's later events the cap held back.
            "parts": None, "name_markup": None, "more_count": 0}


# --- sources ---------------------------------------------------------------

def _fetch_eventschedule(feed_url: str, prefix: str, unknown_ok: bool = True) -> list:
    """Rows from any eventschedule.com instance — they all share one feed shape.

    `prefix` namespaces the dedup key, so the same event listed on two hubs
    (the moshava's and the regional one) does not collide on identity before
    _same_event() has had a chance to judge it on date + name.
    """
    r = requests.get(feed_url, headers={"Accept": "application/json"}, timeout=30)
    r.raise_for_status()
    rows = []
    for e in r.json().get("events", []):
        ds = e.get("local_date")
        if not ds:
            continue
        if not in_area(e.get("venue_name"), unknown_ok=unknown_ok):
            continue
        try:
            d = dt.date.fromisoformat(ds)
        except ValueError:
            continue
        lsa = e.get("local_starts_at") or ""
        t = ""
        if " " in lsa:
            hm = lsa.split(" ")[1][:5]
            if hm and hm != "00:00":
                t = hm
        reg = e.get("registration_url") or ""
        links = [(link_label(reg), reg)] if reg and reg != e.get("guest_url") else []
        talent = e.get("talent") or []
        people = ", ".join(x.get("name", "") if isinstance(x, dict) else str(x)
                           for x in talent if x)
        try:
            duration = float(e.get("duration") or 0) or None
        except (TypeError, ValueError):
            duration = None
        rows.append(_row(
            d, t, e.get("name"), e.get("guest_url"),
            category_he(e.get("category_name")),
            clean_venue(e.get("venue_name")),
            price_label(e.get("ticket_price"), e.get("is_free")),
            f"{prefix}-{e.get('id')}",
            e.get("image_url") or e.get("flyer_url"),
            desc=e.get("short_description") or "", duration=duration,
            people=people, links=links,
            cancelled=str(e.get("is_cancelled")).lower() == "true",
        ))
    return rows


def link_label(url: str) -> str:
    """What a secondary link is, in the reader's words."""
    u = (url or "").lower()
    if "whatsapp" in u:
        return "קבוצת וואטסאפ"
    if "facebook" in u or "fb.me" in u:
        return "פייסבוק"
    if "instagram" in u:
        return "אינסטגרם"
    return "הרשמה וכרטיסים"


def fetch_eventschedule() -> list:
    return _fetch_eventschedule(ES_FEED_URL, "es")


def fetch_emeklive() -> list:
    """"עמק הופעות" — regional, so an unrecognised locality is not local."""
    return _fetch_eventschedule(EMEK_FEED_URL, "emek", unknown_ok=False)


# Residents submitting to "חיבור מקומי" type a street address where the ticket
# feeds print the venue's name, and the board then carries one evening twice —
# "ג'אז Jam Session" at נרבתא beside "גאם סשן גאז בנרבתא" at בילו 10. Nothing
# general can equate an address with a name, so the handful that actually
# collide are listed. Add a line when a duplicate shows up in the cron log;
# a venue not listed here simply keeps whatever the submitter typed.
HUB_VENUE_ALIASES = {
    "בילו 10": "נרבתא",
    "המייסדים 52": "בבושקפה בית הדואר",
}

# "חיבור מקומי" price strings are typed by whoever submitted the event, so the
# column has to survive "כניסה חופשית ", "35 ש\"ח", a bare "55", "60-70 ש\"ח"
# and "בהרשמה מראש" alike.
_FREE_WORDS = ("חופשית", "חינם", "ללא עלות", "בחינם")


def hub_price_label(price) -> str:
    """Entry-fee label for a hand-typed price string; "" when nothing was said."""
    s = re.sub(r"\s+", " ", (price or "")).strip()
    if not s:
        return ""
    if any(w in s for w in _FREE_WORDS):
        return "חינם"
    rng = re.match(r"^(\d+)\s*[-–]\s*(\d+)", s)
    if rng:
        return f"₪{rng.group(1)}–{rng.group(2)}"
    num = re.match(r"^(\d+(?:\.\d+)?)\b", s)
    if num:
        val = float(num.group(1))
        return f"₪{val:.0f}" if val == int(val) else f"₪{val:.2f}"
    # No leading number: either free text worth showing ("בהרשמה מראש") or a
    # price buried mid-string ("150 ₪ למשתתף"). Keep the text — it says more
    # than "בתשלום" would, and it is the submitter's own wording.
    return s


def hub_category(slug: str, title: str) -> str:
    """Canonical type for a "חיבור מקומי" event.

    Every slug but one maps straight through CATEGORY_HE. "special" is the
    site's catch-all — its members are workshops, circles, talks and singles
    evenings — so it is settled by what the event calls itself, and falls back
    to קהילה, which is true of all of them.
    """
    slug = (slug or "").strip()
    if slug.casefold() != "special":
        return canonical_category(slug)
    if re.search(r"סדנ[הת]|שיעור|הרצא[הת]|קורס", title or ""):
        return "הרצאות וסדנאות"
    return "קהילה"


def fetch_hub() -> list:
    """Events residents submitted to "חיבור מקומי" (Supabase, public read)."""
    from zoneinfo import ZoneInfo

    r = requests.get(HUB_API, timeout=30, params={
        "select": "id,title,category,event_date,location,price,image_url,"
                  "ticket_url,facebook_url,status,description,organizer",
        "status": "eq.approved", "order": "event_date"},
        headers={"apikey": HUB_ANON_KEY, "Accept": "application/json"})
    r.raise_for_status()
    tz = ZoneInfo(IL_TZ)
    rows = []
    for e in r.json():
        raw = e.get("event_date")
        if not raw:
            continue
        try:
            when = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            print(f"  חיבור מקומי: תאריך לא קריא, האירוע לא נכלל: {raw!r}",
                  file=sys.stderr)
            continue
        if when.tzinfo is None:  # the column is timestamptz; belt and braces
            when = when.replace(tzinfo=dt.timezone.utc)
        local = when.astimezone(tz)
        t = "" if local.strftime("%H:%M") == "00:00" else local.strftime("%H:%M")
        venue = re.sub(r"\s+", " ", (e.get("location") or "")).strip(" ,")
        venue = HUB_VENUE_ALIASES.get(venue, venue)
        img = e.get("image_url") or ""
        if img.startswith("/"):
            img = HUB_URL + img
        rows.append(_row(
            local.date(), t, e.get("title"),
            # the site's own event page first: it carries the full description
            # and the flyer. Ticket and Facebook links are its fallbacks.
            f"{HUB_URL}/event/{e.get('id')}",
            hub_category(e.get("category"), e.get("title")),
            venue, hub_price_label(e.get("price")),
            f"hub-{e.get('id')}", img,
            desc=e.get("description") or "", people=e.get("organizer") or "",
            links=[(link_label(u), u) for u in (e.get("ticket_url"), e.get("facebook_url")) if u],
        ))
    return rows


def _ldjson_nodes(html: str) -> list:
    nodes = []
    for block in re.findall(r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', html, re.S | re.I):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else [data]
        for it in list(items):
            if isinstance(it, dict) and "@graph" in it:
                items += it["@graph"]
        nodes += [it for it in items if isinstance(it, dict)]
    return nodes


def _ld_people(it: dict) -> str:
    """Performer names from a schema.org Event, comma-joined."""
    perf = it.get("performer") or []
    if isinstance(perf, dict):
        perf = [perf]
    return ", ".join(p.get("name", "") for p in perf if isinstance(p, dict) and p.get("name"))


def fetch_matnas() -> list:
    r = requests.get(MATNAS_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0 Pardespedia-Bot"})
    r.raise_for_status()
    rows = []
    for it in _ldjson_nodes(r.text):
        t = it.get("@type")
        is_event = t in ("Event", "MusicEvent", "ComedyEvent", "TheaterEvent") or \
            (isinstance(t, list) and any(x.endswith("Event") for x in t))
        if not is_event or not it.get("startDate"):
            continue
        try:
            sd = dt.datetime.fromisoformat(it["startDate"])
        except ValueError:
            continue
        offers = it.get("offers") or {}
        if isinstance(offers, list):
            offers = offers[0] if offers else {}
        cat_key = t if isinstance(t, str) else next((x for x in t if x.endswith("Event")), "Event")
        img = it.get("image")
        if isinstance(img, list):
            img = img[0] if img else ""
        url = offers.get("url") or it.get("@id", "")
        rows.append(_row(
            sd.date(), sd.strftime("%H:%M") if (sd.hour or sd.minute) else "",
            it.get("name"), url, CATEGORY_HE.get(cat_key, "מופעים והופעות"),
            MATNAS_VENUE, price_label(offers.get("price")),
            f"mt-{hashlib.md5((url or it.get('name','')).encode()).hexdigest()[:8]}", img,
            desc=it.get("description") or "", people=_ld_people(it),
            cancelled="Cancelled" in str(it.get("eventStatus") or ""),
        ))
    return rows


def fetch_haulam() -> list:
    """האולם sells tickets directly (not through the מתנ"ס/tickchak feed) — its
    own site lists upcoming shows on the homepage, each with schema.org
    Event JSON-LD on its own /event/<id> page."""
    headers = {"User-Agent": "Mozilla/5.0 Pardespedia-Bot"}
    r = requests.get(HAULAM_URL, timeout=30, headers=headers)
    r.raise_for_status()
    ids = sorted(set(re.findall(r"\?id=(\d+)", r.text)), key=int)
    rows = []
    for eid in ids:
        try:
            er = requests.get(f"{HAULAM_URL}event/{eid}", timeout=30, headers=headers)
            er.raise_for_status()
        except requests.RequestException:
            continue
        for it in _ldjson_nodes(er.text):
            if it.get("@type") != "Event" or not it.get("startDate"):
                continue
            try:
                sd = dt.datetime.fromisoformat(it["startDate"])
            except ValueError:
                continue
            offers = it.get("offers") or {}
            if isinstance(offers, list):
                offers = offers[0] if offers else {}
            img = it.get("image")
            if isinstance(img, list):
                img = img[0] if img else ""
            url = offers.get("url") or f"{HAULAM_URL}event/{eid}"
            # האולם opens a separate event page per showtime and bakes the hour
            # into the title ("אסתר 09:30"). Drop it — the שעה column carries it,
            # and the bare name lets merge_showtimes() fold the showings together.
            name = re.sub(r"[\s,-]*\d{1,2}:\d{2}\s*$", "", it.get("name") or "")
            rows.append(_row(
                sd.date(), sd.strftime("%H:%M") if (sd.hour or sd.minute) else "",
                name, url, "מופעים והופעות",
                HAULAM_VENUE, price_label(offers.get("price")),
                f"hl-{eid}", img,
                desc=it.get("description") or "", people=_ld_people(it),
                cancelled="Cancelled" in str(it.get("eventStatus") or ""),
            ))
    return rows


# --- manual events (community/Facebook events the feeds miss) ---------------

_WD = {"sunday": 6, "monday": 0, "tuesday": 1, "wednesday": 2,
       "thursday": 3, "friday": 4, "saturday": 5}
_ORD = {"first": 0, "second": 1, "third": 2, "fourth": 3}


def _nth_weekday(year, month, weekday, ordinal):
    days = [d for d in range(1, calendar.monthrange(year, month)[1] + 1)
            if dt.date(year, month, d).weekday() == weekday]
    if ordinal == "last":
        return days[-1] if days else None
    idx = _ORD.get(ordinal)
    return days[idx] if (idx is not None and idx < len(days)) else None


def _expand_recurrence(rec: str, start: dt.date, end: dt.date) -> list:
    """rec like 'first_friday' / 'last_friday' / 'every_wednesday' -> matching dates within window."""
    try:
        ordinal, wd_name = rec.split("_", 1)
        weekday = _WD[wd_name]
    except (ValueError, KeyError):
        return []
    if ordinal == "every":
        out, d = [], start
        while d <= end:
            if d.weekday() == weekday:
                out.append(d)
            d += dt.timedelta(days=1)
        return out
    out, y, m = [], start.year, start.month
    for _ in range(4):  # cover up to ~4 months ahead
        day = _nth_weekday(y, m, weekday, ordinal)
        if day:
            d = dt.date(y, m, day)
            if start <= d <= end:
                out.append(d)
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return out


def _format_date_range(dates: list) -> str:
    """['2026-07-13','2026-07-14'] -> '13-14.7' (or '13.7, 15.7' if not consecutive)."""
    consecutive = all((dates[i + 1] - dates[i]).days == 1 for i in range(len(dates) - 1))
    if consecutive and dates[0].month == dates[-1].month:
        return f"{dates[0].day}-{dates[-1].day}.{dates[0].month}"
    return ", ".join(f"{d.day}.{d.month}" for d in dates)


def fetch_manual() -> list:
    if not os.path.exists(MANUAL_FILE):
        return []
    with open(MANUAL_FILE, encoding="utf-8") as f:
        data = json.load(f)
    today = dt.date.today()
    horizon = today + dt.timedelta(days=MANUAL_HORIZON_DAYS)
    rows = []
    for ev in data.get("events", []):
        name = ev.get("name")
        if not name:
            continue
        t = ev.get("time", "")
        # "dates": [...] -> multiple nights of the same event, merged into one row
        # (e.g. a play running two consecutive evenings) rather than one row per date.
        if ev.get("dates"):
            try:
                dl = sorted(dt.date.fromisoformat(x) for x in ev["dates"])
            except ValueError:
                dl = []
            if dl:
                d0 = dl[0]
                key = "man-" + hashlib.md5(f"{name}{d0}".encode()).hexdigest()[:8]
                r = _row(d0, t, name, ev.get("url"), ev.get("category", ""),
                         ev.get("venue", ""), ev.get("entry", "חינם"),
                         key, ev.get("image_url"),
                         date_label=_format_date_range(dl),
                         desc=ev.get("description", ""), people=ev.get("organizer", ""))
                r["image_file"] = ev.get("image_file")
                r["video_id"] = ev.get("video")
                r["pin"] = bool(ev.get("pin"))
                r["dates"] = dl                     # all nights, for the week strip
                rows.append(r)
            continue
        # resolve dates: explicit one-off or a monthly/weekly recurrence
        dates = []
        if ev.get("date"):
            try:
                dates = [dt.date.fromisoformat(ev["date"])]
            except ValueError:
                dates = []
        elif ev.get("recurrence"):
            dates = _expand_recurrence(ev["recurrence"], today, horizon)
        for d in dates:
            key = "man-" + hashlib.md5(f"{name}{d}".encode()).hexdigest()[:8]
            r = _row(d, t, name, ev.get("url"), ev.get("category", ""),
                     ev.get("venue", ""), ev.get("entry", "חינם"),
                     key, ev.get("image_url"),
                     desc=ev.get("description", ""), people=ev.get("organizer", ""))
            r["image_file"] = ev.get("image_file")  # reference an existing wiki file
            r["video_id"] = ev.get("video")          # inline curated video
            r["pin"] = bool(ev.get("pin"))           # show even if beyond the window
            # a cancellation heard of outside the feeds: the manual entry
            # replaces the feed's row (collect() prefers "man-") and says so
            r["cancelled"] = bool(ev.get("cancelled"))
            # likewise a postponement: the row stays, marked, until a new date is known
            r["postponed"] = bool(ev.get("postponed"))
            rows.append(r)
    return rows

FB_CACHE = os.path.join(HERE, "facebook", "fb_events.json")

# words in a Facebook event's title/description -> the board's vocabulary;
# first match wins, the default is a show
FB_CATEGORY_WORDS = [
    (("מסיבה", "מסיבת", "DJ", "רייב", "Rave", "טראנס", "Party", "party"), "מסיבות ופסטיבלים"),
    (("סטנדאפ", "סטנד-אפ", "Stand-up", "stand up"), "סטנדאפ וקומדיה"),
    (("הצגה", "תיאטרון", "קומדיה פיזית"), "תיאטרון"),
    (("סדנה", "סדנת", "הרצאה", "Workshop", "workshop"), "הרצאות וסדנאות"),
    (("לילדים", "משפחות", "ילדים"), "משפחה וילדים"),
    (("הדלקת נרות", "קהילתי", "קהילתית", "יריד", "שוק"), "קהילה"),
    (("תערוכה", "גלריה"), "אמנות ותרבות"),
    (("מדיטציה", "ניגונים", "מעגל"), "רוחניות והתפתחות אישית"),
]


def fetch_facebook() -> list:
    """Events read from Facebook by facebook/fb_events.py (a nightly cron at 23:15).

    This only reads that script's cache, so Facebook being slow, blocked or
    logged out never touches the board: the cache just stops growing, and
    the cron wrapper of fb_events.py raises the alert. The image is the cover
    fb_events.py saved (a local path); the main link is the Facebook event,
    tickets go in links.
    """
    if not os.path.exists(FB_CACHE):
        return []
    with open(FB_CACHE, encoding="utf-8") as f:
        cache = json.load(f)
    updated = cache.get("updated", "")
    if updated and (dt.datetime.now().astimezone() - dt.datetime.fromisoformat(updated)).days >= 3:
        print(f"  facebook cache is stale (updated {updated})", file=sys.stderr)
    rows, seen_tickets = [], set()
    for ev in sorted(cache.get("events", {}).values(), key=lambda e: e.get("start") or ""):
        if not ev.get("keep") or not ev.get("start"):
            continue
        start = dt.datetime.fromisoformat(ev["start"])
        # the venue and the artist often each open a Facebook event for one
        # show, at different times (doors / start): one ticket link, one show
        if ev.get("tickets"):
            tk = (start.date(), ev["tickets"])
            if tk in seen_tickets:
                continue
            seen_tickets.add(tk)
        # the same event opened twice by two organisers, words reordered
        sig = (ev["start"], ev.get("place", ""),
               frozenset(re.findall(r"\w+", (ev.get("title") or "").casefold())))
        if sig in seen_tickets:
            continue
        seen_tickets.add(sig)
        hay = f"{ev.get('title', '')} {ev.get('desc', '')}"
        cat = next((c for words, c in FB_CATEGORY_WORDS if any(w in hay for w in words)),
                   "מופעים והופעות")
        links = [(link_label(ev["tickets"]), ev["tickets"])] if ev.get("tickets") else []
        rows.append(_row(
            start.date(), start.strftime("%H:%M") if (start.hour or start.minute) else "",
            ev.get("title"), ev.get("url"), cat, ev.get("place", ""), "",
            f"fb-{ev['id']}", ev.get("cover") if ev.get("cover") and os.path.isfile(ev["cover"]) else "",
            desc=ev.get("desc", ""), links=links,
            cancelled=bool(ev.get("cancelled"))))
    return rows


# Local sources before regional ones: when two of them describe one event,
# collect() keeps the first, and the moshava's own boards title a moshava
# event better than a regional aggregator does.
SOURCES = [("eventschedule", fetch_eventschedule), ("מתנ\"ס", fetch_matnas),
           ("האולם", fetch_haulam), ("חיבור מקומי", fetch_hub),
           ("עמק הופעות", fetch_emeklive), ("פייסבוק", fetch_facebook),
           ("ידני", fetch_manual)]


def _clock_times(s: str) -> set:
    """The HH:MM instants in a time string, however it is punctuated."""
    return set(re.findall(r"\d{1,2}:\d{2}", s or ""))


def _same_event(a, b) -> bool:
    """Same date, no conflicting times, and one name contains the other
    (e.g. feed's "מעגל מתנות קהילתי" vs. the manual "מעגל מתנות").

    Times are compared as the SET of clock readings, not as raw strings: the
    feed writes two showings as "09:30, 14:00" while a hand-written entry may
    say "09:30 ו-14:00". Comparing the strings made those look like different
    events, and the pre-premiere screening of "עצמאות" was listed twice."""
    if a["date"] != b["date"]:
        return False
    ta, tb = _clock_times(a["time"]), _clock_times(b["time"])
    if ta and tb and not (ta & tb):        # no shared showing -> different events
        return _retimed_listing(a, b) or _facebook_relisting(a, b)
    na, nb = norm(a["name"]), norm(b["name"])
    if bool(na and nb) and (na in nb or nb in na):
        return True
    return _same_listing(a, b, ta, tb)


def _source_of(row) -> str:
    return (row.get("key") or "").split("-", 1)[0]


def _same_listing(a, b, ta: set, tb: set) -> bool:
    """One event that two different aggregators titled differently.

    The moshava's jazz night reaches the board from "חיבור מקומי" as
    "ג׳אז בשוק הישן | TuesJazz" and from "עמק הופעות" as the sentence its
    flyer opens with — no shared words at all, so the name test cannot see
    that they are one evening. Venue plus an identical start time can: two
    genuinely different events do not begin the same minute in the same room.

    Only across sources, never within one. A venue that runs parallel
    sessions at one hour (the Torah Learning Center does) publishes them
    through a single feed, and those are real separate events; it is the
    re-listing of one event by a second aggregator that this catches.
    """
    if _source_of(a) == _source_of(b):
        return False
    if not (ta and tb and ta == tb):
        return False
    return _same_venue(a, b)


def _same_venue(a, b) -> bool:
    va, vb = norm(a["venue"]), norm(b["venue"])
    # containment, not equality: one feed says "השוק הישן", the other
    # "השוק הישן, האורנים 12, פרדס חנה" for the same room
    if va and vb:
        return va in vb or vb in va
    # One side has no venue at all. "חיבור מקומי" left it blank for Narbata's
    # jazz jam on 2026-11-18 and named the place only in the title ("גאם סשן
    # גאז בנרבתא") and the organizer field, so the evening was listed twice
    # beside "עמק הופעות"'s "ג'אז Jam Session" at נרבתא. Look for the known
    # venue there instead. Short venue strings are too generic to trust.
    known, bare = (va, b) if va else (vb, a)
    if len(known) < 4:
        return False
    return known in norm(bare["name"]) or known in norm(bare.get("people", ""))


def _title_words(s: str) -> set:
    return {w for w in (norm(t) for t in re.split(r"[\s\-‖|:–—]+", s or "")) if len(w) >= 3}


def _retimed_listing(a, b) -> bool:
    """One event that a second aggregator lists at the wrong hour.

    "עמק הופעות" stamps every TuesJazz evening with the series' usual 20:00,
    even the one its own text moves to 18:30 — "ג'אז משפחות ב-TuesJazz" at
    20:00 beside the hub's "ג׳אז משפחות בשוק הישן" at 18:30 on 2026-10-27.
    A time conflict alone cannot tell that apart from two shows in one room,
    so it takes all three: different sources, the same venue, and titles
    sharing at least two words. Within one feed a time conflict still means
    two events."""
    if _source_of(a) == _source_of(b) or not _same_venue(a, b):
        return False
    return len(_title_words(a["name"]) & _title_words(b["name"])) >= 2


# words too common in event titles to tie two listings together
FB_GENERIC_WORDS = {"מסיבת", "מסיבה", "הופעה", "הופעת", "בהופעה", "מופע", "ערב", "סדנה", "סדנת",
                    "קונצרט", "פרדס", "כרכור", "בפרדס", "בכרכור", "חנה", "דצמבר", "ינואר",
                    "פברואר", "מרץ", "אפריל", "מאי", "יוני", "יולי", "אוגוסט", "ספטמבר",
                    "אוקטובר", "נובמבר", "party", "live", "night", "with", "pardes", "hana"}


def _place_words(s: str) -> set:
    return {w for w in _title_words(s) if len(w) >= 4} - {"רחוב", "פרדס", "כרכור", "karkur",
                                                          "israel", "ישראל"}


def _minutes(t: str):
    m = re.match(r"(\d{1,2}):(\d{2})", t or "")
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def _facebook_relisting(a, b) -> bool:
    """A Facebook event that repeats a listing from another source.

    Facebook events carry the organiser's own title and often the setup hour:
    "שיקשוק דצמבר" at 07:00 on Facebook was "שיקשוק קהילתי" at 08:00 on the
    hub (11/12/2026), and the board showed the market twice. So, for a
    Facebook row against a row from another source, on the same day: a
    distinctive title word in common, and either a street/venue word in
    common or start times at most two hours apart."""
    fa, fb = _source_of(a) == "fb", _source_of(b) == "fb"
    if fa == fb:
        return False
    shared = {w for w in _title_words(a["name"]) & _title_words(b["name"])
              if len(w) >= 4 and w not in FB_GENERIC_WORDS}
    if not shared:
        return False
    if _place_words(a["venue"]) & _place_words(b["venue"]):
        return True
    ma, mb = _minutes(a["time"]), _minutes(b["time"])
    return ma is not None and mb is not None and abs(ma - mb) <= 120


def merge_showtimes(rows: list) -> list:
    """Fold several showings of the same show, same day, same venue into one
    row ("09:30, 14:00"). _same_event() deliberately keeps events with
    conflicting times apart — two different shows at one venue are two rows —
    but an identical name at the same venue is one show playing twice, and two
    near-identical rows with the same poster read as a bug to a visitor."""
    merged = []
    index = {}
    for r in rows:
        gid = (r["date"], norm(r["name"]), norm(r["venue"]))
        if not r["time"] or gid not in index:
            index.setdefault(gid, len(merged))
            merged.append(r)
            continue
        kept = merged[index[gid]]
        times = [t for t in kept["time"].split(", ") if t]
        if r["time"] not in times:
            kept["time"] = ", ".join(sorted(times + [r["time"]]))
    return merged


VENUE_MAX_EVENTS = 3


def cap_per_venue(rows: list, limit: int = VENUE_MAX_EVENTS) -> list:
    """Keep at most `limit` events per venue, dropping the LATEST ones.

    A venue can publish a standing weekly programme with no end date — the
    Torah Learning Center registered on the eventschedule hub on 2026-07-31
    with twelve entries, seven of them weekly-forever, and instantly owned a
    third of a board meant to show the whole moshava.

    Cutting from the far end rather than the near one is what keeps this fair
    over time: the events nearest today always survive, and as each one passes
    out of the window the next in line takes its place. Nothing is suppressed
    permanently — it simply waits its turn.

    Pinned manual events are exempt; they are curated by hand and are pinned
    precisely because they must show. Rows with no venue are never pooled
    together, since "unknown" is not a place.

    A cut leaves a trace: the last surviving row of an over-full venue carries
    "more_count", which the card renders as "ועוד N אירועים במקום זה".
    A reader who wants that venue's full programme should be told it exists
    rather than shown a board that quietly pretends it doesn't.
    """
    seen, out, last = {}, [], {}
    for r in sorted(rows, key=lambda r: r["sort"]):
        venue = norm(r["venue"])
        if not venue or r.get("pin"):
            out.append(r)
            continue
        seen[venue] = seen.get(venue, 0) + 1
        if seen[venue] <= limit:
            out.append(r)
            last[venue] = r
    over = {v: n - limit for v, n in seen.items() if n > limit}
    for venue, extra in over.items():
        if venue in last:          # always true: a capped venue kept `limit` rows
            last[venue]["more_count"] = extra
    dropped = len(rows) - len(out)
    if dropped:
        print(f"  venue cap: dropped {dropped} later event(s) from {len(over)} "
              f"over-full venue(s)", file=sys.stderr)
    return sorted(out, key=lambda r: r["sort"])


def merge_venue_day(rows: list) -> list:
    """Fold everything one venue holds on one day into a single row.

    merge_showtimes() only folds *the same* event playing twice. That leaves a
    venue running a daily programme with one near-identical row per session —
    the Torah Learning Center posts nine classes a fortnight under one logo, so
    the board showed three consecutive rows carrying the same blue TLC image
    and reading, to a visitor, like a rendering bug.

    These really are different events, so nothing is dropped: the row lists
    every session behind its own hour ("'''10:00''' שם האירוע"), and the hour
    column carries the full list. The originals stay on "parts" so the
    "קורה היום" box can still render one card per session.
    """
    groups, order = {}, []
    for i, r in enumerate(rows):
        # an unknown venue is not a venue — never group those together
        gid = (r["date"], norm(r["venue"])) if norm(r["venue"]) else ("solo", i)
        if gid not in groups:
            groups[gid] = []
            order.append(gid)
        groups[gid].append(r)

    out = []
    for gid in order:
        g = sorted(groups[gid], key=lambda r: r["sort"])
        if len(g) == 1:
            out.append(g[0])
            continue
        head = dict(g[0])
        head["parts"] = g
        labels = []
        for r in g:
            name = f"[{r['url']} {r['name']}]" if r["url"] else r["name"]
            labels.append(f"'''{r['time']}''' {name}" if r["time"] else name)
        head["name_markup"] = "<br />".join(labels)
        head["time"] = ", ".join(dict.fromkeys(r["time"] for r in g if r["time"]))
        for field, sep in (("category", " · "), ("entry", " · ")):
            vals = [v for v in dict.fromkeys(r[field] for r in g) if v]
            head[field] = sep.join(vals)
        # one poster for the row: the first session that has one
        for field in ("image_url", "image_file", "video_id"):
            head[field] = next((r[field] for r in g if r[field]), head[field])
        # the venue-cap note rides on the group's last session, not its first
        head["more_count"] = max(r.get("more_count", 0) for r in g)
        out.append(head)
    return out


def collect(start: dt.date, end: dt.date) -> list:
    all_rows = []
    for name, fn in SOURCES:
        try:
            rows = fn()
            all_rows += rows
            print(f"  source {name}: {len(rows)} events", file=sys.stderr)
        except Exception as exc:
            print(f"  source {name}: FAILED ({exc})", file=sys.stderr)
    # events inside the window, plus any pinned manual event still in the future
    # (pinned events show regardless of the window, up to MANUAL_HORIZON_DAYS).
    windowed = [r for r in all_rows
                if (start <= r["date"] <= end) or (r.get("pin") and r["date"] >= start)]
    deduped = []
    for r in sorted(windowed, key=lambda r: r["sort"]):
        dup = next((i for i, kept in enumerate(deduped) if _same_event(r, kept)), None)
        if dup is None:
            deduped.append(r)
        elif r["key"].startswith("man-") and not deduped[dup]["key"].startswith("man-"):
            deduped[dup] = r  # the manual entry carries curated details + wiki link
        elif deduped[dup]["key"].startswith("fb-") and not r["key"].startswith("fb-"):
            # Facebook is the last resort: an earlier-hour Facebook copy sorted
            # first, but the other source's title and hour are the better ones
            for f in ("image_url", "image_file"):
                if not r.get(f) and deduped[dup].get(f):
                    r[f] = deduped[dup][f]
            deduped[dup] = r
        else:
            # the kept listing wins, but a field it left blank (the hub's
            # venue-less jazz jam) is taken from the duplicate, so the card
            # keeps its map link
            for f in ("venue", "people"):
                if not deduped[dup].get(f) and r.get(f):
                    deduped[dup][f] = r[f]
    # cap before merge_venue_day so the limit counts events, not table rows
    return merge_venue_day(cap_per_venue(merge_showtimes(deduped)))


# --- images (download + upload, fair use) ----------------------------------

def _file_exists(client, filename: str) -> bool:
    r = client.session.get(API_URL, params={
        "action": "query", "titles": f"קובץ:{filename}",
        "prop": "imageinfo", "format": "json"})
    page = next(iter(r.json()["query"]["pages"].values()))
    return "missing" not in page


def ensure_images(client, rows: list) -> None:
    try:
        from PIL import Image
    except ImportError:
        print("  PIL not available — skipping images", file=sys.stderr)
        return
    for r in rows:
        if not r["image_url"]:
            continue
        fn = f"אירוע-{r['key']}.jpg"
        try:
            if _file_exists(client, fn):
                r["image_file"] = fn
                continue
            if os.path.isfile(r["image_url"]):     # a cover fb_events.py saved
                with open(r["image_url"], "rb") as f:
                    content = f.read()
            else:
                resp = requests.get(r["image_url"], timeout=30, headers={"User-Agent": "Mozilla/5.0 Pardespedia-Bot"})
                resp.raise_for_status()
                content = resp.content
            im = Image.open(io.BytesIO(content)).convert("RGB")
            w, h = im.size
            nw = min(360, w)
            im = im.resize((nw, int(h * nw / w)), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=82)
            desc = (
                f"תמונת קידום של האירוע \"{r['name']}\" ({r['venue']}).\n\n"
                f"מקור: [{r['url']} עמוד האירוע].\n\n"
                "התמונה מובאת בשימוש הוגן לצורך המחשה בלוח אירועים אנציקלופדי, ברזולוציה נמוכה.\n\n"
                "[[קטגוריה: תמונות אירועים]]\n"
            )
            token = client._csrf_token()
            up = client.session.post(API_URL, data={
                "action": "upload", "filename": fn,
                "comment": "תמונת אירוע (שימוש הוגן) ללוח אירועי התרבות",
                "text": desc, "token": token, "ignorewarnings": "1", "format": "json",
            }, files={"file": (fn, buf.getvalue(), "image/jpeg")})
            if up.json().get("upload", {}).get("result") == "Success":
                r["image_file"] = fn
                print(f"  image uploaded: {fn}", file=sys.stderr)
            else:
                print(f"  image FAILED: {fn} -> {up.json().get('error')}", file=sys.stderr)
        except Exception as exc:
            print(f"  image error for {r['key']}: {exc}", file=sys.stderr)


# --- videos (curated map) --------------------------------------------------

def load_video_map() -> dict:
    if not os.path.exists(VIDEO_MAP_FILE):
        return {}
    try:
        with open(VIDEO_MAP_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return {norm(k): v for k, v in (data.get("videos") or {}).items()}
    except (json.JSONDecodeError, OSError) as exc:
        print(f"  video map unreadable: {exc}", file=sys.stderr)
        return {}


def attach_videos(rows: list) -> None:
    vmap = load_video_map()
    if not vmap:
        return
    for r in rows:
        if r["video_id"]:  # keep an inline (manual) video
            continue
        n = norm(r["name"])
        for key, vid in vmap.items():
            if key and (key in n or n in key):
                r["video_id"] = vid
                break


# --- rendering -------------------------------------------------------------

CARD_IMG_PX = 200  # flyer width on a card; on a phone it stacks above the text

# one icon per type in CATEGORIES, for the chip on each card
CATEGORY_ICON = {
    "מופעים והופעות": "🎵", "תיאטרון": "🎭", "סטנדאפ וקומדיה": "🎤",
    "מסיבות ופסטיבלים": "🎉", "אמנות ותרבות": "🎨", "הרצאות וסדנאות": "🧑‍🏫",
    "ספורט": "🏃", "קהילה": "🤝", "משפחה וילדים": "🧸",
    "רוחניות והתפתחות אישית": "🕯️",
}


def _nowiki(text: str) -> str:
    """Free text typed by a resident or an organiser, shown literally.

    A blurb can contain anything ("[[", "{{", "''", a stray "~~~~") and the
    wiki would try to interpret it. <nowiki> keeps it as plain text."""
    text = (text or "").replace("</nowiki", "&lt;/nowiki")
    return f"<nowiki>{text}</nowiki>" if text else ""


def _day_label(d: dt.date, today: dt.date) -> str:
    rel = {0: "היום", 1: "מחר"}.get((d - today).days)
    base = f"יום {HE_WEEKDAYS[d.weekday()]}, {d.day} ב{HE_MONTHS[d.month]}"
    return f"{base} · {rel}" if rel else base


def _time_span(r) -> str:
    """"20:30 עד 23:00" when there is a single start time and a known duration.

    Words, not a dash: in a right-to-left line "20:30–23:00" is laid out by
    the bidi algorithm as "23:00–20:30", which reads as the wrong order."""
    t = r["time"] or ""
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", t)
    dur = r.get("duration")
    if m and dur and 0 < dur <= 12:
        start = dt.datetime(2000, 1, 1, int(m.group(1)), int(m.group(2)))
        stop = start + dt.timedelta(minutes=round(dur * 60))
        return f"{t} עד {stop.strftime('%H:%M')}"
    return t


def _venue_markup(r) -> str:
    if not r["venue"]:
        return ""
    v = f'[{maps_link(r["venue"])} {r["venue"]}]'
    if r.get("more_count"):
        n = r["more_count"]
        what = "אירוע אחד" if n == 1 else f"{n} אירועים"
        v += f' <small>([{ES_HUB_URL} ועוד {what} במקום זה])</small>'
    return v


def _links_markup(r) -> str:
    """The event's own page first, then any registration or social links."""
    out = []
    if r["url"]:
        out.append(f"[{r['url']} לפרטים ולכרטיסים ›]")
    seen = {r["url"]}
    for label, url in r.get("links") or []:
        if url and url not in seen:
            out.append(f"[{url} {label}]")
            seen.add(url)
    return " · ".join(out)


def _line(icon: str, content: str) -> str:
    if not content:
        return ""
    return (f'<div style="margin-top:3px;"><span style="display:inline-block; width:1.7em;">'
            f'{icon}</span>{content}</div>')


BOLD = "'''"


WEEK_LETTERS = ["א", "ב", "ג", "ד", "ה", "ו", "ש"]  # Sunday .. Saturday
CAL_BLUE = "#1a73e8"


def week_strip(r, today: dt.date) -> str:
    """A tiny week view, Google-Calendar style, so a reader scrolling the board
    can see at a glance where the event falls in the week relative to today.

    The week runs Sunday..Saturday **right to left** (dir="rtl"), Sunday on the
    right, as Ori asked (11/10/2026; on 28/9/2026 he had asked for LTR).
    The event's day is a filled blue circle; today, when it is in the same
    week, gets a thin grey ring so the eye has a reference point."""
    d = r["date"]
    days = set(r.get("dates") or [d])
    start = d - dt.timedelta(days=(d.weekday() + 1) % 7)   # back to Sunday
    cells = []
    for i in range(7):
        day = start + dt.timedelta(days=i)
        num = "width:22px; height:22px; line-height:22px; border-radius:50%; margin:1px auto 0;"
        if day in days:
            num += f" background:{CAL_BLUE}; color:#fff; font-weight:bold;"
        elif day == today:
            num += " box-shadow:inset 0 0 0 1.5px #9aa0a6; color:#3c4043;"
        else:
            num += " color:#3c4043;"
        letter_color = CAL_BLUE if day in days else "#70757a"
        cells.append(
            f'<div style="width:28px; text-align:center;">'
            f'<div style="font-size:72%; color:{letter_color}; line-height:1.2;">{WEEK_LETTERS[i]}</div>'
            f'<div style="font-size:78%; {num}">{day.day}</div></div>')
    return ('<div dir="rtl" style="display:inline-flex; gap:2px; margin-top:6px; padding:3px 4px; '
            'border:1px solid #e0e0e0; border-radius:8px; background:#fafafa;">'
            + "".join(cells) + "</div>")


def build_card(r, today: dt.date) -> str:
    """One event as a card: a big flyer beside everything a person asks
    before going: what, when (and until when), where (with a map link), how
    much, who is on, what it is about, and where to read more or book."""
    title_text = r["name"]
    title = f"[{r['url']} {title_text}]" if r["url"] else title_text
    cancelled = (' <span style="background:#b3261e; color:#fff; border-radius:4px; '
                 'padding:0 6px; font-size:80%;">בוטל</span>') if r.get("cancelled") else (
                 ' <span style="background:#b26a00; color:#fff; border-radius:4px; '
                 'padding:0 6px; font-size:80%;">נדחה</span>') if r.get("postponed") else ""
    cats = [c for c in (r["category"] or "").split(" · ") if c]
    chip = " ".join(
        f'<span style="display:inline-block; background:#f6e7df; color:#8a4b33; '
        f'border-radius:999px; padding:1px 10px; font-size:85%; margin-top:4px;">'
        f'{CATEGORY_ICON.get(c, "✨")} {c}</span>' for c in cats)

    parts = r.get("parts")
    if parts:
        # several events at one venue on one day: one card, a line per session
        sessions = []
        for p in parts:
            pname = f"[{p['url']} {p['name']}]" if p["url"] else p["name"]
            span = _time_span(p)
            line = f"{BOLD}{span}{BOLD} {pname}" if span else pname
            if p.get("desc"):
                line += (f'<br /><span style="color:#555; font-size:92%;">'
                         f'{_nowiki(p["desc"])}</span>')
            sessions.append(f'<div style="margin-top:6px;">{line}</div>')
        head = f"{len(parts)} אירועים ב{r['venue']}" if r["venue"] else f"{len(parts)} אירועים"
        body = [
            f'<div style="font-size:125%; font-weight:bold; line-height:1.3;">{head}</div>',
            chip,
            week_strip(r, today),
            _line("🗓️", r.get("date_label") or ""),
            _line("📍", _venue_markup(r)),
            _line("🎟️", r["entry"]),
            "".join(sessions),
        ]
    else:
        # the day is already the heading above the card; the card adds the
        # hours, or the date range for a multi-night run
        span = _time_span(r)
        when = " · ".join(x for x in (r.get("date_label"), span) if x)
        body = [
            f'<div style="font-size:125%; font-weight:bold; line-height:1.3;">{title}{cancelled}</div>',
            chip,
            week_strip(r, today),
            _line("🕗", when),
            _line("📍", _venue_markup(r)),
            _line("🎟️", r["entry"]),
            _line("👥", r.get("people") or ""),
        ]
        if r.get("desc"):
            body.append(f'<div style="margin-top:8px; color:#333; line-height:1.5;">'
                        f'{_nowiki(r["desc"])}</div>')
        links = _links_markup(r)
        if links:
            body.append(f'<div style="margin-top:8px; font-weight:bold;">{links}</div>')
    if r.get("video_id"):
        body.append(f'<div style="margin-top:8px;"><youtube width="280" height="158">'
                    f'{r["video_id"]}</youtube></div>')

    # בלי |link=: לחיצה על הכרזה פותחת את דף הקובץ, שם היא מוצגת בגדול ולצידה
    # המקור והרישיון. הקישור לאירוע עצמו נמצא על השם ובשורת הקישורים.
    img = (f'<div style="flex:0 0 auto;">[[קובץ:{r["image_file"]}|{CARD_IMG_PX}px|{title_text}]]</div>\n'
           if r["image_file"] else "")
    return (
        '<div style="display:flex; flex-wrap:wrap; gap:14px; align-items:flex-start; '
        'background:#fff; border:1px solid #ead9cf; border-radius:12px; padding:12px; '
        'margin:10px 0; box-shadow:0 1px 3px rgba(0,0,0,0.06);">\n'
        + img +
        '<div style="flex:1 1 260px; min-width:0;">\n'
        + "\n".join(b for b in body if b) +
        '\n</div>\n</div>'
    )


def build_board(rows: list, today: dt.date, fest=None, end: dt.date = None) -> str:
    """The week's events as cards, always in chronological order, under a
    heading per day. Replaced the sortable table on 28/9/2026 at Ori's
    request: sorting was traded for a readable board with a big flyer and
    the full details of each event. A festival day opens with the festival's
    block, even on a day with no other event."""
    fest_days = {d for d in (fest["by_day"] if fest else {})
                 if today <= d and (end is None or d <= end)}
    if not rows and not fest_days:
        return "''לא ידוע כרגע על אירועים בשבוע הקרוב.''"
    by_day = {}
    for r in rows:
        by_day.setdefault(r["date"], []).append(r)
    out = []
    for d in sorted(set(by_day) | fest_days):
        out.append(
            '<div style="font-size:120%; font-weight:bold; color:#a8674e; '
            'border-bottom:2px solid #e3bcac; margin:22px 0 4px; padding-bottom:3px;">'
            f'{_day_label(d, today)}'
            + (" · 🎉 דרך הנדיב" if d in fest_days else "") + '</div>')
        if d in fest_days:
            out.append(build_festival_day(fest, d))
        out.extend(build_card(r, today) for r in by_day.get(d, []))
    return "\n".join(out)


def build_today_block(today_rows: list, today: dt.date, fest=None) -> str:
    """Compact highlight box for events happening *today* (at most TODAY_MAX),
    meant to sit above the fold so a visitor immediately sees what's on today.
    Lives between the TODAY_AUTO markers, near the top of the main page.
    """
    # The weekday leads, in a bigger type than the date: a visitor glancing at
    # the box should read "it's Saturday" before anything else (Ori, 12/9/2026).
    heading = (f"📅 יום {HE_WEEKDAYS[today.weekday()]} בפרדס חנה-כרכור"
               f'<span style="font-weight:normal; font-size:82%; color:#8a6a5c;">'
               f" · {he_date(today)} · מה קורה היום?</span>")
    banner = (build_festival_banner(fest, today, compact=True) + "\n") if fest else ""
    if not today_rows:
        body = (
            f'<div style="background:#fdf3ef; border:1px solid #e3bcac; border-radius:10px; '
            f'padding:10px 16px; margin:0 0 16px;">\n'
            f'<div style="font-size:118%; font-weight:bold; color:#a8674e;">{heading}</div>\n'
            + banner +
            f'<div style="font-size:94%; margin-top:4px;">לא ידוע על אירועים {"נוספים " if fest else ""}היום. '
            f'מה קורה בשבוע הקרוב: ראו את [[#אירועי תרבות ובילוי קרובים|לוח האירועים]] בהמשך הדף.</div>\n'
            f'</div>'
        )
        return f"{TODAY_AUTO_START}\n{body}\n{TODAY_AUTO_END}"

    cards = []
    for r in today_rows:
        name = f"[{r['url']} {r['name']}]" if r["url"] else r["name"]
        venue = f'[{maps_link(r["venue"])} {r["venue"]}]' if r["venue"] else "—"
        # כמו בטבלה: התמונה מובילה לדף הקובץ ולא לאתר האירוע.
        img = f"[[קובץ:{r['image_file']}|46px]]" if r["image_file"] else ""
        time_part = f"'''{r['time']}''' — " if r["time"] else ""
        cards.append(
            f'<div style="display:flex; align-items:center; gap:8px; background:#fff; '
            f'border-radius:6px; padding:5px 8px; margin-top:6px; font-size:92%;">'
            f'{img}<div>{time_part}{name} <span style="color:#888;">· {venue}</span>'
            f'{" · " + r["entry"] if r["entry"] else ""}</div></div>'
        )

    body = (
        f'<div style="background:#fdf3ef; border:1px solid #e3bcac; border-radius:10px; '
        f'padding:10px 16px; margin:0 0 16px;">\n'
        f'<div style="font-size:118%; font-weight:bold; color:#a8674e;">{heading}</div>\n'
        + banner + "\n".join(cards) +
        f'\n<div style="font-size:88%; margin-top:8px;">שעות, תיאור וקישורים: '
        f'[[#אירועי תרבות ובילוי קרובים|בלוח האירועים]] בהמשך הדף.</div>'
        f'\n</div>'
    )
    return f"{TODAY_AUTO_START}\n{body}\n{TODAY_AUTO_END}"


def build_main_block(rows: list, today: dt.date, days: int, fest=None) -> str:
    """The full events board (image + video columns) for the main page.

    Lives between the AUTO markers inside the "אירועי תרבות ובילוי קרובים"
    section. The table is collapsible but starts *open*, per the user's wish:
    a reader sees the whole board on arrival and can fold it with "הסתר".
    """
    end = today + dt.timedelta(days=days - 1)
    # say the cap out loud, but only when it actually bit — a rule stated on a
    # board it isn't affecting just reads as noise.
    capped = sum(1 for r in rows if r.get("more_count"))
    cap_note = (
        f"כדי שהלוח ייצג את כל המושבה ולא מקום אחד, הוא מציג עד {VENUE_MAX_EVENTS} אירועים "
        f"לכל מקום; מה שמעבר לכך ממתין לתורו ועולה ללוח ככל שהתאריכים מתקרבים. "
        if capped else ""
    )
    body = (
        f"מה קורה במושבה בשבוע הקרוב: '''אירועי תרבות ובילוי''', לפי סדר הימים והשעות. "
        f"'''עודכן לאחרונה:''' {he_date(today)} · מציג אירועים עד {he_date(end)}.\n\n"
        + (build_festival_banner(fest, today) + "\n\n" if fest else "") +
        f"{build_board(rows, today, fest, end)}\n\n"
        f"{cap_note}"
        f"אירועים שכבר התקיימו נשמרים ב[[ארכיון אירועי התרבות]]. "
        f"מקורות הנתונים: {ES_LABEL}; {MATNAS_LABEL}; {HAULAM_LABEL}; {HUB_LABEL}; {EMEK_LABEL}. "
        f"ייתכנו אירועים נוספים שאינם מופיעים בלוחות אלה."
    )
    return f"{AUTO_START}\n{body}\n{AUTO_END}"


# --- festival: "דרך הנדיב" (29-31/10/2026) ----------------------------------
# A festival of ~250 events in ~90 homes and yards does not fit the board as
# cards (the per-venue cap would also hide most of it). Instead, while it is
# near or on, the board gets a festive banner and every festival day gets one
# block: counts per kind, the evening's stage shows, and a link on every line
# into our app "דרך הנדיב · מה קורה עכשיו" (vibe_coding/hanadiv), which is
# where the whole programme lives on a map (Ori, 29/10/2026). The data is the
# app's own file, refreshed nightly by dereh_kitzur/cron_hanadiv.sh.

FEST_DATA_URLS = [
    "https://raw.githubusercontent.com/orimosenzon/derech-kitzur-data/main/data/hanadiv.json",
    os.path.join(HERE, "..", "dereh_kitzur", "web", "data", "hanadiv.json"),
]
FEST_APP = "https://orimosenzon.github.io/fun/vibe_coding/hanadiv/"
FEST_ARTICLE = "דרך הנדיב 2026"
FEST_LEAD_DAYS = 7          # the banner starts this many days before day one
FEST_EVENING = "17:00"      # "the evening's stages" start here
FEST_STAGE_GROUPS = ("מוסיקה", "במה ותערוכות", "קולנוע")
FEST_EVENING_MAX = 14       # stage lines per day; the rest is one click away
FEST_GROUP_ICON = {"מוסיקה": "🎵", "סדנאות ויצירה": "🎨", "גוף ותנועה": "🧘",
                   "הרצאות ומילים": "🧑‍🏫", "ילדים ומשפחה": "🧸", "במה ותערוכות": "🎭",
                   "קולנוע": "🎬", "אירוח": "☕", "אחר": "✨"}
FEST_GOLD, FEST_DEEP = "#f6a11b", "#7a3e12"


def load_festival(today: dt.date):
    """The festival's data if today is within its banner window, else None."""
    data = None
    for src in FEST_DATA_URLS:
        try:
            if src.startswith("http"):
                resp = requests.get(src, timeout=20)
                resp.raise_for_status()
                data = resp.json()
            else:
                with open(src, encoding="utf-8") as f:
                    data = json.load(f)
            break
        except Exception as exc:
            print(f"  festival data {src}: FAILED ({exc})", file=sys.stderr)
    if not data:
        return None
    try:
        start = dt.date.fromisoformat(data["festival"]["from"])
        until = dt.date.fromisoformat(data["festival"]["until"])
    except (KeyError, ValueError):
        return None
    if not (start - dt.timedelta(days=FEST_LEAD_DAYS) <= today <= until):
        return None
    by_day = {}
    for p in data.get("places", []):
        try:
            by_day.setdefault(dt.date.fromisoformat(p["date"]), []).append(p)
        except (KeyError, ValueError):
            continue
    for evs in by_day.values():
        evs.sort(key=lambda p: p.get("hour") or "99")
    venues = {(p.get("address") or "").split("·")[0].strip()
              for evs in by_day.values() for p in evs}
    return {"name": data["festival"].get("name") or "פסטיבל דרך הנדיב",
            "start": start, "until": until, "by_day": by_day,
            "total": sum(len(v) for v in by_day.values()), "venues": len(venues - {""})}


def fest_link(text: str, color: str = "", **params) -> str:
    """An external link into the app; params become its #hash state. A link
    keeps the skin's blue unless the colour is set inside its text."""
    h = "&".join(f"{k}={urllib.parse.quote(str(v), safe=':,')}" for k, v in params.items())
    text = re.sub(r"[\[\]]", "", text).strip()
    if color:
        text = f'<span style="color:{color};">{text}</span>'
    return f"[{FEST_APP}{'#' + h if h else ''} {text}]"


def _fest_name(p) -> str:
    # the app appends " · יום חמישי" to repeating events; the day is the heading
    name = re.sub(r"\s*·\s*יום \S+$", "", p.get("name") or "")
    return clean_name(name) or "אירוע"


def _fest_place(p) -> str:
    """"במת הג'אז ומוסיקת עולם" rather than "החורש 36 · במת הג'אז..."."""
    parts = [s.strip() for s in (p.get("address") or "").split("·") if s.strip()]
    place = parts[-1] if parts else ""
    return wiki_escape(place[:38] + ("…" if len(place) > 38 else ""))


def is_festival_row(r, fest) -> bool:
    """A feed's own listing of a festival event. The festival block lists the
    whole programme, so these would only repeat it in a smaller voice."""
    return (bool(fest) and not r.get("pin") and fest["start"] <= r["date"] <= fest["until"]
            and "הנדיב" in (r.get("name") or ""))


def build_festival_banner(fest, today: dt.date, compact: bool = False) -> str:
    """The festive strip: what, when, how big, and the way into the app."""
    if today < fest["start"]:
        n = (fest["start"] - today).days
        when = "מחר!" if n == 1 else f"בעוד {n} ימים"
        lead = f"🎉 {fest['name']} מתחיל {when}"
    elif today == fest["until"]:
        lead = f"🎉 היום היום האחרון של {fest['name']}!"
    else:
        lead = f"🎉 {fest['name']} מתקיים עכשיו ברחבי המושבה!"
    today_n = len(fest["by_day"].get(today, []))
    span = (f"{fest['start'].day}–{fest['until'].day} ב{HE_MONTHS[fest['until'].month]}")
    facts = (f"{span} · '''{fest['total']}''' אירועים ב-'''{fest['venues']}''' מקומות"
             + (f" · '''{today_n}''' מהם היום" if today_n else "")
             + " · יצירה עצמית, בבתים, בחצרות ובבמות, ורובם בחינם")
    app_kw = {"d": f"{today.day:02d}"} if today_n else {}
    button = (f'<span style="display:inline-block; background:{FEST_DEEP}; color:#fff; '
              f'border-radius:999px; padding:5px 16px; margin:8px 4px 0; font-weight:bold;">'
              f'{fest_link("🗺️ מה קורה עכשיו? המפה החיה של הפסטיבל ›", color="#fff", **app_kw)}</span>')
    more = (f'<div style="font-size:90%; margin-top:6px;">כל התוכנית, לפי שעה ומקום, עם '
            f'"התוכנית שלי" וזמני הליכה: באפליקציה "דרך הנדיב · מה קורה עכשיו". '
            f'רקע וסיפור הפסטיבל: [[{FEST_ARTICLE}]] · [[פסטיבל דרך הנדיב]].</div>')
    img = ("" if compact else
           f'<div style="flex:0 0 auto;">[[קובץ:דרך הנדיב 2026 - אפליקציית מה קורה עכשיו.jpg|'
           f'220px|link={FEST_APP}|האפליקציה "דרך הנדיב · מה קורה עכשיו"]]</div>\n')
    return (
        f'<div style="display:flex; flex-wrap:wrap; gap:14px; align-items:center; '
        f'background:linear-gradient(135deg,#fff4dc,#ffe2b8 55%,#ffd0a0); '
        f'border:2px solid {FEST_GOLD}; border-radius:14px; padding:12px 16px; margin:{"0 0 10px" if compact else "10px 0 14px"};">\n'
        + img +
        f'<div style="flex:1 1 260px; min-width:0; text-align:center;">\n'
        f'<div style="font-size:{"115" if compact else "135"}%; font-weight:bold; color:{FEST_DEEP};">{lead}</div>\n'
        f'<div style="margin-top:4px;">{facts}</div>\n'
        f'<div>{button}</div>\n'
        + ("" if compact else more + "\n") +
        f'</div>\n</div>'
    )


def build_festival_day(fest, d: dt.date) -> str:
    """One festival day on the board: the day at a glance, then its evening."""
    evs = fest["by_day"].get(d, [])
    if not evs:
        return ""
    dd = f"{d.day:02d}"
    counts = {}
    for p in evs:
        counts[p.get("group") or "אחר"] = counts.get(p.get("group") or "אחר", 0) + 1
    chips = " ".join(
        f'<span style="display:inline-block; background:#fff; border:1px solid {FEST_GOLD}; '
        f'border-radius:999px; padding:1px 10px; margin:3px 2px 0; font-size:88%;">'
        f'{fest_link(FEST_GROUP_ICON.get(g, "✨") + f" {g} · {n}", d=dd, g=g)}</span>'
        for g, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    evening = [p for p in evs if p.get("group") in FEST_STAGE_GROUPS
               and (p.get("hour") or "") >= FEST_EVENING]
    lines = [
        f'<div style="break-inside:avoid; padding:2px 0;">'
        f"'''{p['hour']}''' "
        f"{fest_link(_fest_name(p), d=dd, t=p['hour'], e=p['id'])}"
        f'<span style="color:#8a6a5c; font-size:90%;"> · {_fest_place(p)}</span></div>'
        for p in evening[:FEST_EVENING_MAX]]
    rest = len(evening) - FEST_EVENING_MAX
    evening_html = ""
    if lines:
        evening_html = (
            f'<div style="font-weight:bold; color:{FEST_DEEP}; margin-top:10px;">🌙 הערב על הבמות</div>\n'
            f'<div style="columns:2 280px; column-gap:22px; margin-top:4px;">\n'
            + "\n".join(lines) + "\n</div>\n"
            + (f'<div style="font-size:90%; margin-top:4px;">'
               + fest_link(f"ועוד {rest} מופעים הערב, וכל השאר, במפת האפליקציה ›", d=dd, t=FEST_EVENING)
               + '</div>\n'
               if rest > 0 else ""))
    day_start = evs[0].get("hour") or ""
    return (
        f'<div style="background:#fffaf0; border:2px solid {FEST_GOLD}; border-radius:12px; '
        f'padding:12px 14px; margin:10px 0;">\n'
        f'<div style="font-size:125%; font-weight:bold; color:{FEST_DEEP}; line-height:1.3;">'
        f'🎪 {fest["name"]}: {len(evs)} אירועים ביום הזה'
        + (f'<span style="font-weight:normal; font-size:75%; color:#8a6a5c;"> · מ-{day_start} בבוקר ועד הלילה</span>'
           if day_start else "") + '</div>\n'
        f'<div style="margin-top:4px;">{chips}</div>\n'
        + evening_html +
        f'<div style="margin-top:10px; font-weight:bold;">'
        f'{fest_link("🗺️ כל אירועי היום על המפה, עם זמני הליכה ›", d=dd)}'
        f' · [[{FEST_ARTICLE}|המדריך בפרדספדיה]]</div>\n'
        f'<div style="font-size:85%; color:#8a6a5c; margin-top:4px;">'
        f'ההרשמה והתוכנית הרשמית באתר הפסטיבל; בחלק מהסדנאות המקומות מוגבלים.</div>\n'
        f'</div>'
    )


# --- statistics (manual numbers in the main-page stats table) ---------------

STATS_NOTE = ("''כל הנתונים מתעדכנים אוטומטית (יחד עם לוח האירועים). "
              "לסטטיסטיקה מלאה: [[מיוחד:סטטיסטיקות]].''")


def compute_stats(client) -> tuple:
    """Return (talk_pages, articles_with_table).

    Both are figures the wiki magic words can't express, so the stats table on
    the main page used to carry them as hand-updated numbers. Here we recompute
    them from the live wiki on every run:
      * talk_pages — pages in the שיחה namespace (1).
      * articles_with_table — content pages (namespace 0) whose wikitext
        contains a wiki-table (``{|``).
    """
    talk = len(client.list_pages(namespace=1))
    titles = [p["title"] for p in client.list_pages(namespace=0,
                                                    redirects="nonredirects")]
    tables = 0
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        r = client.session.get(API_URL, params={
            "action": "query", "titles": "|".join(chunk),
            "prop": "revisions", "rvprop": "content", "rvslots": "main",
            "format": "json"})
        for pg in r.json()["query"]["pages"].values():
            revs = pg.get("revisions")
            if revs and "{|" in revs[0]["slots"]["main"]["*"]:
                tables += 1
    return talk, tables


def update_stats_block(text: str, talk: int, tables: int, today: dt.date) -> str:
    """Refresh the manual numbers + 'as of' date in the main-page stats table."""
    text = re.sub(r"(נכון ל־)[^)]*(\))",
                  lambda m: m.group(1) + he_date(today) + m.group(2), text, count=1)
    text = re.sub(r"(\|\s*דפי שיחה\s*\|\|\s*)\d+", r"\g<1>" + str(talk), text, count=1)
    text = re.sub(r"(\|\s*ערכים שמכילים טבלה\s*\|\|\s*)\d+",
                  r"\g<1>" + str(tables), text, count=1)
    # the old footnote called these numbers manual — they are automatic now
    text = re.sub(r"''דפי תוכן, סך כל הדפים.*?\[\[מיוחד:סטטיסטיקות\]\]\.''",
                  STATS_NOTE, text, count=1, flags=re.S)
    return text


def update_main_page(client, rows: list, days: int, dry_run: bool) -> None:
    page = client.get_page(MAIN_TITLE)
    if not page["exists"]:
        print("  main page missing — skipping events board", file=sys.stderr)
        return
    existing = page["wikitext"]
    today = dt.date.today()
    fest = load_festival(today)
    if fest:
        dropped = [r["name"] for r in rows if is_festival_row(r, fest)]
        rows = [r for r in rows if not is_festival_row(r, fest)]
        print(f"  festival: {fest['total']} events; feed listings folded in: {dropped}",
              file=sys.stderr)

    # rows are already chronologically sorted (collect() sorts by "sort").
    # Pull out at most TODAY_MAX of today's events for the top highlight box.
    # The box shows one card per event, so a venue-day row is expanded back into
    # its sessions here (merging is a board-layout concern, not a today concern).
    today_events = [p for r in rows if r["date"] == today
                    for p in (r["parts"] or [r])]
    today_shown = today_events[:TODAY_MAX]

    # Today's events appear twice on purpose: briefly in the box at the top,
    # and again as full cards on the board, because the card carries the
    # details (hours, description, links) and today is what matters most
    # (Ori, 28/9/2026). Until then the board dropped whatever the box showed.
    today_block = build_today_block(today_shown, today, fest)
    main_block = build_main_block(rows, today, days, fest)

    if TODAY_AUTO_START in existing and TODAY_AUTO_END in existing:
        new = splice_marked(existing, TODAY_AUTO_START, TODAY_AUTO_END, today_block)
    else:
        # first-ever run: no dedicated slot yet — insert right before the main
        # events heading (or at the end, as a last resort).
        section = f"== {TODAY_HEADING} ==\n{today_block}\n\n"
        marker = f"== {MAIN_HEADING} =="
        new = existing.replace(marker, section + marker, 1) if marker in existing \
            else existing.rstrip() + "\n\n" + section

    if AUTO_START in new and AUTO_END in new:
        new = splice_marked(new, AUTO_START, AUTO_END, main_block)
    else:
        section = f"== {MAIN_HEADING} ==\n{main_block}\n\n"
        if MAIN_ANCHOR in new:
            new = new.replace(MAIN_ANCHOR, section + MAIN_ANCHOR, 1)
        else:
            new = new.rstrip() + "\n\n" + section

    # refresh the statistics table in the same edit
    try:
        talk, tables = compute_stats(client)
        new = update_stats_block(new, talk, tables, today)
        print(f"  stats: {talk} talk pages, {tables} articles with a table", file=sys.stderr)
    except Exception as exc:
        print(f"  stats update skipped: {exc}", file=sys.stderr)
    if dry_run:
        # A 1500-char preview stops short of the events table itself, which is
        # the part a dry run exists to check. Write the whole page next to the
        # script so it can be diffed, and keep the short preview on stdout.
        out = os.path.join(HERE, "dry_run_main_page.txt")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(new)
        print("--- DRY RUN (עמוד ראשי) ---\n" + new[:1500])
        print(f"\n... [הדף המלא נכתב אל {out}]")
        return
    if new == existing:
        print("Main page summary — no change.")
        return
    client.edit_page_spam_safe(MAIN_TITLE, new,
                     summary="עדכון אוטומטי: לוח אירועי תרבות ובילוי + סטטיסטיקה בעמוד הראשי")


def splice_marked(existing: str, start_marker: str, end_marker: str, block: str) -> str:
    s = existing.find(start_marker)
    e = existing.find(end_marker)
    if s != -1 and e != -1 and e > s:
        return existing[:s] + block + existing[e + len(end_marker):]
    return existing.rstrip() + f"\n\n{block}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7,
                    help="how many days the board covers, today included")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-images", action="store_true", help="skip image upload (faster dry runs)")
    ap.add_argument("--no-archive", action="store_true",
                    help="skip the historical archive of past events")
    args = ap.parse_args()

    today = dt.date.today()
    end = today + dt.timedelta(days=args.days - 1)
    print(f"Collecting events for window {today}..{end}", file=sys.stderr)
    rows = collect(today, end)
    attach_videos(rows)
    print(f"{len(rows)} events after merge+dedup", file=sys.stderr)

    client = WikiClient()
    client.login()
    if not args.no_images:
        ensure_images(client, rows)

    # The events board lives directly on the main page now (the old standalone
    # page was retired). All publishing happens through update_main_page.
    update_main_page(client, rows, args.days, dry_run=args.dry_run)

    # The board is a one-week window, so an event that happens falls off it and
    # would otherwise leave no trace. Keep every row in the ledger and rebuild
    # the archive page, so pardespedia also records what already took place.
    if not args.dry_run and not args.no_archive:
        try:
            added = archive_events.record(rows, today)
            print(f"  archive: {added} new events recorded", file=sys.stderr)
            archive_events.publish(client, archive_events.load_ledger(), today)
        except Exception as exc:                      # never fail the board over the archive
            print(f"  archive: FAILED ({exc})", file=sys.stderr)


if __name__ == "__main__":
    main()
