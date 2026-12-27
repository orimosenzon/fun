#!/usr/bin/env python3
"""Pull page views from Google Analytics into stats.json for the landing page.

Every GA page path is credited to the card whose app lives under it (longest
prefix wins), so the page can show visits per project. stats.json is not in
git: the Pages workflow regenerates it on every deploy and on a schedule.

Credentials, first found wins:
  GA_SA_KEY                        the service-account JSON itself (CI secret)
  GOOGLE_APPLICATION_CREDENTIALS   path to that JSON
  ~/.config/vc-analytics/ga-reader.json

    python3 projects_page/analytics.py           # write stats.json
    python3 projects_page/analytics.py --print   # also print the table
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, unquote

from build import DATA, ROOT, assign_anchors

PROPERTY = "562055020"  # GA4 property "Vibe coding", stream G-SJEBVTNZFY
SINCE = "2026-11-03"    # the day the tag went live
ORIGIN = "https://orimosenzon.github.io"
SITE = "/fun/vibe_coding/"
OUT = Path(__file__).resolve().parent / "stats.json"
RANGES = [("d7", "6daysAgo"), ("d30", "29daysAgo"), ("all", SINCE)]
KEY_FILE = Path.home() / ".config/vc-analytics/ga-reader.json"
# Cards whose site lives elsewhere with a GA4 property of its own: card anchor →
# property display name (the id is looked up, so the service account only needs
# Viewer on it). All its views count for the card, and its users join the totals.
# Its most viewed pages ship too, so the stats table can open a breakdown.
EXTERNAL = {"pardespedia": ("pardespedia", "https://pardespedia.info")}  # GA property 549194549
TOP_PAGES = 40


def credentials():
    from google.oauth2 import service_account

    scopes = ["https://www.googleapis.com/auth/analytics.readonly"]
    if os.environ.get("GA_SA_KEY"):
        info = json.loads(os.environ["GA_SA_KEY"])
        return service_account.Credentials.from_service_account_info(info, scopes=scopes)
    path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or KEY_FILE
    return service_account.Credentials.from_service_account_file(str(path), scopes=scopes)


def clamped_ranges():
    """RANGES with every start moved up to SINCE, for a property that was
    tracking before this page was (so 30 days never exceeds "all")."""
    since = datetime.strptime(SINCE, "%Y-%m-%d").date()
    today = datetime.now(timezone.utc).date()
    out = []
    for n, s in RANGES:
        start = today - timedelta(days=int(s[:-len("daysAgo")])) if s.endswith("daysAgo") else since
        out.append((n, max(start, since).isoformat()))
    return out


def run_report(session, dimensions, metrics, prop=PROPERTY, ranges=RANGES):
    """One runReport over all RANGES. Returns rows as (dims, range index, values)."""
    body = {
        "dateRanges": [{"startDate": s, "endDate": "today", "name": n} for n, s in ranges],
        "dimensions": [{"name": d} for d in dimensions],
        "metrics": [{"name": m} for m in metrics],
        "limit": 100000,
    }
    r = session.post(
        f"https://analyticsdata.googleapis.com/v1beta/properties/{prop}:runReport",
        json=body, timeout=60,
    )
    r.raise_for_status()
    names = [n for n, _ in RANGES]
    out = []
    for row in r.json().get("rows", []):
        dims = [d["value"] for d in row["dimensionValues"]]
        # with several date ranges GA appends the range name as a last dimension
        idx = names.index(dims.pop())
        out.append((dims, idx, [int(float(m["value"])) for m in row["metricValues"]]))
    return out


def run_daily(session, dimensions, metrics, prop=PROPERTY):
    """One runReport from SINCE to today, split by day. Rows as (YYYY-MM-DD, dims, values)."""
    body = {
        "dateRanges": [{"startDate": SINCE, "endDate": "today"}],
        "dimensions": [{"name": "date"}] + [{"name": d} for d in dimensions],
        "metrics": [{"name": m} for m in metrics],
        "limit": 100000,
    }
    r = session.post(
        f"https://analyticsdata.googleapis.com/v1beta/properties/{prop}:runReport",
        json=body, timeout=60,
    )
    r.raise_for_status()
    out = []
    for row in r.json().get("rows", []):
        d, *dims = [x["value"] for x in row["dimensionValues"]]
        out.append((f"{d[:4]}-{d[4:6]}-{d[6:]}", dims, [int(float(m["value"])) for m in row["metricValues"]]))
    return out


def daily_series(session, prefixes):
    """Views per day for every card, the projects page and the rest, plus
    visitors per day, all as arrays aligned to "dates" (every day from SINCE
    to today, zeros included, so the page can slice any interval)."""
    start = datetime.strptime(SINCE, "%Y-%m-%d").date()
    today = datetime.now(timezone.utc).date()
    dates = [(start + timedelta(days=i)).isoformat() for i in range((today - start).days + 1)]
    at = {d: i for i, d in enumerate(dates)}
    zeros = lambda: [0] * len(dates)
    apps, home, other, users = {}, zeros(), zeros(), zeros()
    for d, (path,), (views,) in run_daily(session, ["pagePath"], ["screenPageViews"]):
        if d not in at:
            continue
        path = normalize(path)
        anchor = owner(path, prefixes)
        if anchor:
            apps.setdefault(anchor, zeros())[at[d]] += views
        elif path in (SITE, SITE.rstrip("/")):
            home[at[d]] += views
        else:
            other[at[d]] += views
    for d, _, (u,) in run_daily(session, [], ["totalUsers"]):
        if d in at:
            users[at[d]] = u
    return {"dates": dates, "apps": apps, "home": home, "other": other, "users": users}


def external_properties(session) -> dict:
    """anchor → property id for the EXTERNAL cards the service account can read."""
    r = session.get("https://analyticsadmin.googleapis.com/v1beta/accountSummaries?pageSize=200", timeout=60)
    r.raise_for_status()
    by_name = {p["displayName"]: p["property"].split("/")[-1]
               for a in r.json().get("accountSummaries", []) for p in a.get("propertySummaries", [])}
    out = {}
    for anchor, (name, _site) in EXTERNAL.items():
        if name in by_name:
            out[anchor] = by_name[name]
        else:
            print(f"warning: no access to GA property {name!r} ({anchor}); "
                  "add the service account as Viewer on it", file=sys.stderr)
    return out


def top_pages(session, prop, at):
    """The TOP_PAGES most viewed pages since SINCE, each with a daily series:
    [{"t": title, "u": path, "v": [views per day]}]. Pages are merged by title:
    GA sees /index.php?title=X, /wiki/X and the main page at /index.php, and
    the title is what tells them apart."""
    pages = {}
    for d, (path, title), (views,) in run_daily(session, ["pagePath", "pageTitle"], ["screenPageViews"], prop):
        if d not in at:
            continue
        t = title.rsplit(" – ", 1)[0].rsplit(" - ", 1)[0].strip() or unquote(path.split("?")[0])
        pages.setdefault(t, [0] * len(at))[at[d]] += views
    top = sorted(pages.items(), key=lambda kv: -sum(kv[1]))[:TOP_PAGES]
    # MediaWiki serves every page at /wiki/<title>, whatever path GA saw
    return [{"t": t, "u": "/wiki/" + quote(t.replace(" ", "_"), safe="/:()'_,-"), "v": v} for t, v in top]


def add_external(session, stats):
    """Fold the EXTERNAL sites into stats: their views become the card's, and
    their views and users join the totals. Users are summed across properties,
    so someone who visited both is counted twice (GA can't dedupe across them)."""
    try:
        props = external_properties(session)
    except Exception as e:  # never let a side site break the page's stats
        print(f"warning: external properties skipped: {e}", file=sys.stderr)
        return
    daily, at = stats["daily"], {d: i for i, d in enumerate(stats["daily"]["dates"])}
    for anchor, prop in props.items():
        try:
            ranges = run_report(session, [], ["screenPageViews", "totalUsers"], prop, clamped_ranges())
            days = run_daily(session, [], ["screenPageViews", "totalUsers"], prop)
        except Exception as e:
            print(f"warning: {anchor} skipped: {e}", file=sys.stderr)
            continue
        views = [0] * len(RANGES)
        for _, i, (v, u) in ranges:
            views[i] = v
            stats["totals"]["views"][i] += v
            stats["totals"]["users"][i] += u
        stats["apps"][anchor] = views
        series = [0] * len(at)
        for d, _, (v, u) in days:
            if d in at:
                series[at[d]] = v
                daily["users"][at[d]] += u
        daily["apps"][anchor] = series
        try:
            daily.setdefault("pages", {})[anchor] = top_pages(session, prop, at)
            stats.setdefault("sites", {})[anchor] = EXTERNAL[anchor][1]
        except Exception as e:
            print(f"warning: {anchor} pages skipped: {e}", file=sys.stderr)
    stats["apps"] = dict(sorted(stats["apps"].items(), key=lambda kv: -kv[1][-1]))


def normalize(path: str) -> str:
    """/fun/vibe_coding/fable/index.html → /fun/vibe_coding/jetbikes/fable/

    Decodes Hebrew paths, drops index.html and .html, and follows the
    top-level symlinks kept for old shared links."""
    path = unquote(path.split("?")[0])
    if path.endswith("index.html"):
        path = path[: -len("index.html")]
    if path.startswith(SITE):
        rest = path[len(SITE):]
        top, _, tail = rest.partition("/")
        link = ROOT / top
        if top and link.is_symlink():
            target = os.path.relpath(link.resolve(), ROOT)
            path = SITE + target + ("/" + tail if tail or rest.endswith("/") else "")
    return path.removesuffix(".html")


def card_prefixes(data: dict) -> dict:
    """anchor → the path its app is served under, for cards hosted here."""
    out = {}
    for s in data["sections"]:
        for p in s["projects"]:
            own = p["links"][0]["href"] if p["links"] else ""
            if own.startswith(ORIGIN) and not own.startswith(ORIGIN + SITE):
                # its own repo on the same Pages domain and the same GA tag (rikma)
                out[p["_anchor"]] = unquote(own[len(ORIGIN):])
                continue
            if p.get("dir"):
                out[p["_anchor"]] = SITE + p["dir"].strip("/") + "/"
                continue
            for l in p["links"]:
                href = unquote(l["href"])
                if href.startswith(("http:", "https:")):
                    continue
                if href.endswith("/") or href.endswith("index.html"):
                    out[p["_anchor"]] = SITE + href.rsplit("/", 1)[0] + "/"
                else:
                    out[p["_anchor"]] = (SITE + href).removesuffix(".html")
                break
    return out


def owner(path: str, prefixes: dict):
    best = None
    for anchor, pre in prefixes.items():
        hit = path.startswith(pre) if pre.endswith("/") else path == pre or path == pre + "/"
        if hit and (best is None or len(pre) > len(prefixes[best])):
            best = anchor
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", action="store_true", help="print views per card")
    args = ap.parse_args()

    from google.auth.transport.requests import AuthorizedSession

    data = json.loads(DATA.read_text(encoding="utf-8"))
    assign_anchors(data)
    prefixes = card_prefixes(data)
    session = AuthorizedSession(credentials())

    n = len(RANGES)
    apps, home, other = {}, [0] * n, [0] * n
    for (path,), i, (views,) in run_report(session, ["pagePath"], ["screenPageViews"]):
        path = normalize(path)
        anchor = owner(path, prefixes)
        if anchor:
            apps.setdefault(anchor, [0] * n)[i] += views
        elif path in (SITE, SITE.rstrip("/")):
            home[i] += views
        else:
            other[i] += views

    totals = {"views": [0] * n, "users": [0] * n}
    for _, i, (views, users) in run_report(session, [], ["screenPageViews", "totalUsers"]):
        totals["views"][i], totals["users"][i] = views, users

    stats = {
        "updated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "since": SINCE,
        "ranges": [name for name, _ in RANGES],
        "apps": dict(sorted(apps.items(), key=lambda kv: -kv[1][-1])),
        "home": home,
        "other": other,
        "totals": totals,
        "daily": daily_series(session, prefixes),
    }
    add_external(session, stats)
    apps = stats["apps"]
    OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT}: {len(apps)} apps, {totals['views'][-1]} views since {SINCE}")
    if args.print:
        for anchor, v in stats["apps"].items():
            print(f"  {anchor:28} 7d {v[0]:6}  30d {v[1]:6}  all {v[2]:6}")
        print(f"  {'(דף הפרויקטים)':28} 7d {home[0]:6}  30d {home[1]:6}  all {home[2]:6}")
        print(f"  {'(אחר)':28} 7d {other[0]:6}  30d {other[1]:6}  all {other[2]:6}")


if __name__ == "__main__":
    sys.exit(main())
