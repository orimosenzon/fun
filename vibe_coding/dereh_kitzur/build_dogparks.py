#!/usr/bin/env python3
"""Build the dog parks layer: web/data/dogparks.json.

Two sources, and each is used for the one thing it knows:

    where   the council's own Google My Maps of its dog parks, eleven pins. The
            page "גינות כלבים" on pardespedia links to it, and the link is read
            off that page on every run, so the day the wiki points at a newer
            map this follows it.
    what    pardespedia. It describes four of the eleven, each inside the
            article of the garden or the neighbourhood it belongs to, and the
            section is pulled as it stands today: fence, tap, shade, and what
            people who use it say.

The council names a park after its street or its garden, and the wiki files the
same park under the garden's article, so matching the two is knowledge and not
string comparison. It lives in KNOWN below. It was checked on 9/12/2026 by
distance (the pin for "המסילה" is 43 m from where the wiki puts גן שמשון
הגיבור, the one for "גן הציפורים" 27 m from that garden) and against
OpenStreetMap, which has five of the eleven tagged leisure=dog_park on the
same spots. A park the council adds later is still drawn: under its own name,
with no description, and with a warning here so that somebody adds it to KNOWN.

The wiki's list has five entries and they are four parks. "גן וויל" and "נווה
אשר" are given the same address, ההסתדרות 20, and the council has one pin
there; the section in the garden's own article is the one used.

    python3 build_dogparks.py

The file is written next to the app like trees.json and hoods.json: a build
product that nobody edits from the app.
"""
import datetime
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from xml.etree import ElementTree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "web", "data", "dogparks.json")

WIKI = "https://pardespedia.info"
API = WIKI + "/api.php"
LIST_PAGE = "גינות כלבים"
# Used only if the list page ever stops linking to a map.
FALLBACK_MID = "1yg4EtQJk7RJ8ckfFZVovLiO_r7DnlUg"
UA = {"User-Agent": "derech-kitzur build_dogparks.py"}
KML = "{http://www.opengis.net/kml/2.2}"

# The council's name for a park -> what is known about it.
#   label    the name to show, where the council's spelling differs from the wiki's
#   where    one line on how to find it. From the wiki where it says, otherwise
#            the street the pin stands on (OpenStreetMap, 9/12/2026)
#   page     the pardespedia article the park is described in, and linked to
#   text     (page, section): where the description itself sits, when it is not
#            a section of `page`
#   section  the heading of that section
#   skip     a paragraph of the section containing this is about something else
KNOWN = {
    "גן הציפורים": {
        "where": "בגן הציפורים, רחוב היונה, שכונת רמז",
        "page": "גן הציפורים",
    },
    "הנסיך הקטן": {
        "where": "בגן הנסיך הקטן, שכונת יפה נוף",
        "page": "גן הנסיך הקטן",
        "text": ("יפה נוף (שכונה)", "גינת כלבים"),
    },
    "המסילה": {
        "where": "צמודה לגן שמשון הגיבור, פינת הרחובות מלאכי ואדנים",
        "page": "גן שמשון הגיבור",
        "section": "גינת כלבים",
    },
    "פיקא / הגדוד": {"where": "רחוב הגדוד"},
    "השופטים": {
        "where": "ליד הפארק המרכזי של חלומות כרכור",
        "page": "חלומות כרכור (שכונה)",
        "section": "גינת כלבים",
    },
    "עסיס": {"where": "רחוב העסיס"},
    "גן וייל": {
        "label": "גן וויל",
        "where": "בגן וויל, שכונת נווה אשר",
        "page": "גן וויל",
        "section": "גינת הכלבים",
        "skip": "כושר",
    },
    "עומרים": {"where": "שכונת עומרים, ליד רחוב קמה"},
    "ניר": {"where": "רחוב ניר, כרכור"},
    "המעלה / דרור": {"where": "רחוב דרור"},
    "נחילות": {"where": "רחוב הנחילות"},
}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


_pages = {}


def wikitext(title):
    if title not in _pages:
        q = urllib.parse.urlencode({"action": "parse", "page": title,
                                    "prop": "wikitext", "format": "json"})
        _pages[title] = json.loads(get(f"{API}?{q}"))["parse"]["wikitext"]["*"]
    return _pages[title]


def wiki_url(title):
    return f"{WIKI}/wiki/" + urllib.parse.quote(title.replace(" ", "_"))


def plain(text):
    """Wikitext of a few paragraphs as the sentences a reader would see."""
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"\[\[(?:קובץ|File|תמונה):[^\]]*\]\]", "", text)
    # {{מפה|כתובת}} prints the address as a link; {{מפה|כתובת|📍}} prints only
    # a pin after an address the sentence has already said.
    text = re.sub(r"\{\{מפה\|([^|}]*)\|[^}]*\}\}", "", text)
    text = re.sub(r"\{\{מפה\|([^|}]*)\}\}", r"\1", text)
    text = re.sub(r"\{\{[^}]*\}\}", "", text)
    text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", text)
    text = re.sub(r"'{2,}", "", text)
    text = text.replace("—", ",")
    return text


def section(title, heading, skip=None):
    """The paragraphs under one heading of an article, cleaned, or ''."""
    text = wikitext(title)
    m = re.search(r"^=+\s*" + re.escape(heading) + r"\s*=+\s*$", text, re.M)
    if not m:
        return ""
    body = text[m.end():]
    nxt = re.search(r"^=+[^=\n]+=+\s*$", body, re.M)
    if nxt:
        body = body[:nxt.start()]
    paras = [re.sub(r"\s+", " ", plain(p)).strip() for p in body.split("\n\n")]
    paras = [p for p in paras if p and not (skip and skip in p)]
    out = " ".join(paras)
    # A placeholder somebody left for later is not a description.
    return "" if re.fullmatch(r"\(?\s*דרוש[הו]? השלמה\s*\)?\.?", out) else out


def council_map():
    """(mid, viewer url) of the map the wiki's list page links to."""
    m = re.search(r"google\.com/maps/d/[^\s\]]*?[?&]mid=([\w-]+)", wikitext(LIST_PAGE))
    mid = m.group(1) if m else FALLBACK_MID
    if not m:
        print("  הדף בפרדספדיה כבר לא מקשר למפה, משתמש במפה המוכרת", file=sys.stderr)
    return mid, f"https://www.google.com/maps/d/viewer?mid={mid}&hl=he"


def council_pins(mid):
    """Every pin on the council's map: (its id there, its name, lat, lng)."""
    root = ElementTree.fromstring(
        get(f"https://www.google.com/maps/d/kml?mid={mid}&forcekml=1"))
    doc = root.find(KML + "Document")
    about = re.sub(r"<br\s*/?>", ". ", doc.findtext(KML + "description") or "").strip()
    pins = []
    for mark in doc.iter(KML + "Placemark"):
        coords = mark.findtext(f".//{KML}Point/{KML}coordinates")
        if not coords:
            continue
        lng, lat = (float(v) for v in coords.strip().split(",")[:2])
        # The council left the pin's title empty and wrote the name into the
        # table of fields, which the KML carries as "GinaName: ...".
        desc = mark.findtext(KML + "description") or ""
        name = (mark.findtext(KML + "name") or "").strip()
        m = re.search(r"GinaName:\s*([^<\n]+)", desc)
        if m:
            name = m.group(1).strip()
        n = re.search(r"\bid:\s*(\d+)", desc)
        pins.append((int(n.group(1)) if n else len(pins) + 1, name, lat, lng))
    return (doc.findtext(KML + "name") or "").strip(), about, pins


def main():
    mid, viewer = council_map()
    map_name, about, pins = council_pins(mid)
    if not pins:
        sys.exit("לא נמצאו סיכות במפת המועצה, לא נכתב דבר")
    # "המידע עדכני לחודש 1/25": said in the layer's note, in the map's own words.
    as_of = re.search(r"עדכני לחודש\s*([\d/.]+\d)", about)

    places, described, unknown = [], 0, []
    for num, name, lat, lng in sorted(pins):
        known = KNOWN.get(name)
        if known is None:
            unknown.append(name)
            known = {}
        page = known.get("page")
        text_page, heading = known.get("text") or (page, known.get("section"))
        told = section(text_page, heading, known.get("skip")) if text_page and heading else ""
        if told:
            described += 1
        elif page:
            told = "הערך בפרדספדיה מזכיר את הגינה, בלי לתאר אותה."
        else:
            told = "הגינה מופיעה במפת גינות הכלבים של המועצה. בפרדספדיה עוד אין עליה פרטים."
        place = {
            "id": f"dog-{num}",
            "name": "גינת כלבים " + (known.get("label") or name or str(num)),
            "note": told,
            "url": wiki_url(page or LIST_PAGE),
            "linkTitle": "הערך בפרדספדיה" if page else "רשימת גינות הכלבים בפרדספדיה",
            "links": [{"url": viewer, "title": "מפת גינות הכלבים של המועצה"}],
            "photos": [],
            "geo": {"lat": round(lat, 6), "lng": round(lng, 6), "source": "council"},
        }
        if known.get("where"):
            place["address"] = known["where"]
        if name:
            place["council"] = name          # the park's name on the council's map
        places.append(place)

    doc = {
        "version": 1,
        "updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": wiki_url(LIST_PAGE),
        "name": "גינות כלבים",
        "map": {"url": viewer, "name": map_name, "asOf": as_of.group(1) if as_of else None},
        "groups": [],
        "places": places,
        "stats": {"places": len(places), "described": described},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=1)

    print(f"נכתב {OUT}", file=sys.stderr)
    print(f"  {len(places)} גינות ממפת המועצה ({map_name}), "
          f"{described} מהן עם תיאור מפרדספדיה", file=sys.stderr)
    for name in unknown:
        print(f"  גינה שלא מוכרת לסקריפט: {name!r}. היא במפה בלי תיאור; "
              "להוסיף אותה ל-KNOWN", file=sys.stderr)
    missing = sorted(set(KNOWN) - {name for _, name, _, _ in pins})
    for name in missing:
        print(f"  {name!r} כבר לא במפת המועצה", file=sys.stderr)


if __name__ == "__main__":
    main()
