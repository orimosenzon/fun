#!/usr/bin/env python3
"""Regenerate /home/ori/fun/vibe_coding/index.html from projects.json.

projects.json is the single source of truth. To change the landing page, edit
the JSON (or the site chrome in template.html) and run:

    python3 projects_page/build.py

Header stats (project count, live demos, AI-powered, categories) are computed,
never hand-maintained. `--check` audits the repo for projects missing from the
JSON instead of building.
"""
import argparse
import json
import re
from pathlib import Path
from html import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "projects.json"
STATS = HERE / "stats.json"  # written by analytics.py; not in git
TEMPLATE = HERE / "template.html"
OUTPUT = ROOT / "index.html"

# Matched as whole words against a project's tags. Set "ai": true/false on a
# project to override the guess.
AI_TAGS = {
    "claude", "anthropic", "gpt", "openai", "gemini", "imagen", "llm", "ai",
    "vision", "ocr", "whisper", "vosk", "porcupine", "tts", "kokoro", "gtts",
    "langchain", "langgraph", "mcp", "ollama", "gemma", "vllm", "glove",
    "word2vec", "embeddings", "sonnet", "haiku", "opus", "pytorch",
    "transformers", "huggingface", "diffusion", "rag", "stt",
}

IND = "        "  # card indentation inside a section grid


def is_ai(project: dict) -> bool:
    if project.get("ai") is not None:
        return bool(project["ai"])
    words = set(re.findall(r"[a-z0-9]+", " ".join(project.get("tags", [])).lower()))
    return bool(words & AI_TAGS)


def plural(n: int) -> str:
    return "פרויקט אחד" if n == 1 else f"{n} פרויקטים"


def render_links(links: list) -> str:
    out = []
    for l in links:
        target = ' target="_blank" rel="noopener"' if l.get("external") else ""
        out.append(
            f'{IND}            <a href="{l["href"]}" class="btn-{l["style"]}"{target}>{l["label"]}</a>'
        )
    return "\n".join(out)


def render_badge(b) -> str:
    """A badge is {"type": "live"|"wip", "label": "..."}; bare strings are
    accepted as shorthand for the default label."""
    if isinstance(b, str):
        b = {"type": b, "label": "LIVE" if b == "live" else "⚙ בפיתוח"}
    dot = '<span class="live-dot"></span>' if b["type"] == "live" else ""
    return f'<span class="{b["type"]}-badge">{dot}{b["label"]}</span>'


def render_link_row(links: list, pad: str) -> str:
    """A project with nothing public to link to (unpublished source, no demo)
    renders without a button row rather than with an empty one."""
    if not links:
        return ""
    return f'{IND}{pad}<div class="card-links">\n{render_links(links)}\n{IND}{pad}</div>'


def short_name(title: str) -> tuple:
    """Split "Letras — מילות שירים" / "vedit: עורך וידאו" into (name, subtitle)
    for the table of contents. Titles without a separator stay whole."""
    for sep in (" — ", ": "):
        if sep in title:
            name, sub = title.split(sep, 1)
            return name.strip(), sub.strip()
    return title, ""


def assign_anchors(data: dict) -> None:
    """Give every project and section a stable, readable id for in-page links
    (index.html#vedit). Derived from the project's directory; duplicates get a
    numeric suffix."""
    from urllib.parse import unquote

    used = set()

    def unique(base: str) -> str:
        base = re.sub(r"[^\w-]+", "-", base).strip("-").lower() or "p"
        slug, n = base, 2
        while slug in used:
            slug, n = f"{base}-{n}", n + 1
        used.add(slug)
        return slug

    for si, s in enumerate(data["sections"]):
        s["_anchor"] = unique(f"cat-{si + 1}")
        for p in s["projects"]:
            # "anchor" pins the id when the directory moved (jetbikes/fable
            # keeps #fable and its shots/fable.webp)
            base = p.get("anchor") or p.get("dir", "")
            if not base:
                for l in p["links"]:
                    path = unquote(l["href"]).replace(
                        "https://github.com/orimosenzon/fun/tree/master/vibe_coding/", ""
                    )
                    if re.match(r"https?:", path):
                        continue
                    parts = [x for x in path.split("/") if x]
                    # tmp/v.html → "v": the top dir is shared scratch space
                    top = parts[-1] if parts and parts[0] == "tmp" else (parts[0] if parts else "")
                    base = re.sub(r"\.html$", "", top)
                    break
            if not base:
                base = short_name(re.sub(r"<[^>]+>|&\w+;", "", p["title"]))[0]
            p["_anchor"] = unique(base)


SHOTS = HERE / "shots"
SHOTS_BIG = SHOTS / "big"


def try_link(p: dict):
    """The link that opens a project's running app, or None. That is its first
    "live"/"primary" button; "try": false drops a project whose main button is
    not something a visitor can play with (a landing page, a login wall)."""
    if p.get("try") is False:
        return None
    for l in p["links"]:
        if l["style"] in ("live", "primary"):
            return l
    return None


def try_projects(data: dict) -> list:
    return [(s, p, l) for s in data["sections"] for p in s["projects"] if (l := try_link(p))]


def render_stats(data: dict) -> str:
    """The views explorer: KPIs, a chart of views over time for the projects
    the reader picks, a brush to choose any range, and a ranking table that is
    also the picker. The numbers come from stats.json, which analytics.py
    writes at deploy time, so the section stays hidden until the script loads
    it; here we only ship the names and icons it is keyed by (card anchors)."""
    meta = {}
    for s in data["sections"]:
        for p in s["projects"]:
            name, sub = short_name(re.sub(r"<[^>]+>", "", p["title"]))
            meta[p["_anchor"]] = {"name": name, "sub": sub, "icon": p.get("icon", "")}
    meta_json = json.dumps(meta, ensure_ascii=False).replace("</", "<\\/")
    seg = lambda k, opts, label: (
        f'<div class="stats-seg" data-k="{k}" role="group" aria-label="{label}">'
        + "".join(f'<button type="button" data-v="{v}">{t}</button>' for v, t in opts) + "</div>")
    kpi = lambda k, label: (
        f'<div class="stats-kpi"><div class="stats-kpi-label">{label}</div>'
        f'<div class="stats-kpi-value" data-k="{k}">–</div><div class="stats-kpi-sub" data-k="{k}-sub"></div></div>')
    return f"""    <section class="stats" id="stats" hidden>
        <div class="section-header">
            {icon('chart')}
            <span class="section-title">צפיות בפרויקטים</span>
            <span class="section-count stats-updated"></span>
        </div>
        <div class="stats-panel">
            <div class="stats-kpis">
                {kpi("views", "צפיות באתר")}
                {kpi("users", "מבקרים")}
                {kpi("peak", "היום החזק")}
                {kpi("chg", "שינוי")}
            </div>
            <div class="stats-tools">
                {seg("preset", [("7", "7 ימים"), ("14", "14 יום"), ("30", "30 יום"), ("all", "הכל")], "טווח זמן")}
                {seg("gran", [("d", "יומי"), ("w", "שבועי")], "רזולוציה")}
                {seg("mode", [("v", "צפיות"), ("c", "מצטבר")], "תצוגה")}
                {seg("log", [("0", "ליניארי"), ("1", "לוגריתמי")], "סקאלה")}
                <span class="stats-range-label"></span>
            </div>
            <div class="stats-chart" tabindex="0" aria-label="גרף צפיות. חיצים ימינה ושמאלה עוברים בין הימים">
                <div class="stats-empty-chart" hidden>בחרו פרויקטים מהטבלה למטה כדי לראות אותם בגרף</div>
                <div class="stats-tip" hidden></div>
            </div>
            <div class="stats-nav" aria-hidden="true"></div>
            <div class="stats-nav-hint">גררו את החלון, משכו את הקצוות או סמנו טווח חדש על הרצועה</div>
            <div class="stats-table-head">
                <span class="stats-table-sum grow"></span>
                <span class="stats-toast" aria-live="polite"></span>
                <button type="button" class="stats-btn" data-act="top">5 המובילים</button>
                <button type="button" class="stats-btn" data-act="clear">נקה בחירה</button>
            </div>
            <ol class="stats-rows"></ol>
            <button type="button" class="stats-btn stats-more" hidden></button>
            <p class="stats-note">צפיות בדפים לפי Google Analytics, מאז 3.11.2026. דף הפרויקטים עצמו נספר רק בסיכומים שלמעלה. היום הנוכחי עוד לא נגמר, ולכן הקטע האחרון בגרף מקווקו.</p>
        </div>
        <script type="application/json" id="stats-meta">{meta_json}</script>
    </section>"""


def lead_text(desc: str) -> str:
    """One line for the stage caption: the bold opening sentence most cards
    start with, or else the first sentence of the description."""
    m = re.search(r"<strong[^>]*>(.*?)</strong>", desc, re.S)
    text = m.group(1) if m else desc
    text = re.sub(r"<[^>]+>", " ", text).replace("&nbsp;", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if not m:
        text = re.split(r"(?<=[.!?])\s", text, 1)[0]
    return text if len(text) <= 170 else text[:168].rsplit(" ", 1)[0] + "…"


def render_stage(data: dict) -> str:
    """The rotating showcase at the top: every live project that has a full-size
    screenshot and is not marked "stage": false (the ones marked "stage_first"
    lead, then "stage_second"), one at a time on the faces of a turning prism. The slides are
    data for the script; the first one is also written into the page, so the
    stage shows something before (or without) JavaScript."""
    slides = []
    for _, p, l in try_projects(data):
        big = SHOTS_BIG / f'{p["_anchor"]}.webp'
        if p.get("stage") is False or not big.exists():
            continue
        name, sub = short_name(re.sub(r"<[^>]+>", "", p["title"]))
        slides.append({
            "name": name, "sub": sub, "icon": p.get("icon", ""),
            "theme": p.get("theme", "t-indigo"), "lead": lead_text(p.get("desc", "")),
            "href": l["href"], "ext": bool(l.get("external") or l["href"].startswith("http")),
            "img": str(big.relative_to(ROOT)), "anchor": p["_anchor"],
            "first": 0 if p.get("stage_first") else 1 if p.get("stage_second") else 2,
        })
    if not slides:
        return ""
    # "stage_first": true puts a project at the front of the rotation, "stage_second"
    # right after it; the rest go by popularity (views in the last 30 days). The
    # page re-sorts them in the browser with the fresh stats.json from the deploy,
    # so the local copy here only sets the order a reader sees before it loads.
    views = {}
    try:
        views = {a: v[1] for a, v in json.loads(STATS.read_text())["apps"].items()}
    except (OSError, ValueError, KeyError, IndexError):
        pass
    slides.sort(key=lambda s: (s["first"], -views.get(s["anchor"], 0)))
    for s in slides:
        s["pin"] = s.pop("first") < 2
    first = slides[0]
    pills = "\n".join(
        f'            <button class="stage-pill" type="button" data-i="{i}">'
        f'<span>{s["icon"]}</span> {s["name"]}</button>'
        for i, s in enumerate(slides)
    )
    target = ' target="_blank" rel="noopener"' if first["ext"] else ""
    face = lambda k: f"""                <a class="stage-face stage-face-{k} {first['theme'] if k == 0 else ''}" href="{first['href'] if k == 0 else '#'}"{target if k == 0 else ''} tabindex="-1"{'' if k == 0 else ' aria-hidden="true"'}>
                    <span class="stage-shot">{f'<img fetchpriority="high" src="{first["img"]}" alt="צילום מסך של {first["name"]}" width="1440" height="900">' if k == 0 else '<img alt="" width="1440" height="900">'}</span>
                    <span class="stage-cap">
                        <span class="stage-icon">{first['icon'] if k == 0 else ''}</span>
                        <span class="stage-text">
                            <span class="stage-name">{first['name'] if k == 0 else ''}{f' <small>{first["sub"]}</small>' if k == 0 and first['sub'] else ''}</span>
                            <span class="stage-lead">{first['lead'] if k == 0 else ''}</span>
                        </span>
                        <span class="stage-open">פתח ▶</span>
                    </span>
                </a>"""
    data_json = json.dumps(slides, ensure_ascii=False).replace("</", "<\\/")
    return f"""    <section class="stage" id="stage" tabindex="0" aria-roledescription="carousel" aria-label="תצוגה מתחלפת של הפרויקטים שרצים בדפדפן">
        <button class="stage-arrow stage-prev" type="button" aria-label="הקודם"><svg viewBox="0 0 24 24" width="34" height="34" aria-hidden="true"><path d="M15 5l-7 7 7 7" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
        <button class="stage-arrow stage-next" type="button" aria-label="הבא"><svg viewBox="0 0 24 24" width="34" height="34" aria-hidden="true"><path d="M9 5l7 7-7 7" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
        <div class="stage-flip">
            <div class="stage-inner">
{chr(10).join(face(k) for k in range(3))}
            </div>
        </div>
        <a class="stage-caption" href="{first['href']}"{target} tabindex="-1">
            <span class="stage-name">{first["name"]}{f' <small>{first["sub"]}</small>' if first['sub'] else ''}</span>
        </a>
        <a href="#stage" class="stage-zoom" title="הגדלת המצגת" aria-label="הגדלת המצגת" aria-haspopup="dialog">
            <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6"/></svg>
        </a>
        <span class="stage-progress" aria-hidden="true"></span>
        <div class="stage-nav">
            <div class="stage-pills" role="group" aria-label="בחירת פרויקט">
{pills}
            </div>
        </div>
        <div class="stage-auto">
            <button class="stage-play" type="button" aria-pressed="true"><span class="stage-play-icon" aria-hidden="true">❚❚</span> <span class="stage-play-text">עצור</span></button>
            <label class="stage-speed">
                <span class="stage-speed-end" aria-hidden="true" title="איטי">🐢</span>
                <input type="range" min="0" max="8" step="1" value="4" aria-label="מהירות ההחלפה">
                <span class="stage-speed-end" aria-hidden="true" title="מהיר">🐇</span>
                <output class="stage-speed-out">כל 6.5 שניות</output>
            </label>
            <span class="stage-count"><b>1</b> / {len(slides)}</span>
        </div>
        <script type="application/json" id="stage-data">{data_json}</script>
    </section>
"""


def render_toc(data: dict) -> str:
    cols = []
    for s in data["sections"]:
        items = []
        for i, p in enumerate(s["projects"]):
            name, sub = short_name(p["title"])
            sub_html = f'<span class="toc-sub">{sub}</span>' if sub else ""
            items.append(
                f'                <li data-i="{i}"><a href="#{p["_anchor"]}" title="{p["title"]}">'
                f'<span class="toc-icon">{p.get("icon", "")}</span>'
                f'<span class="toc-text"><span class="toc-name">{name}</span>{sub_html}</span></a></li>'
            )
        cols.append(f"""            <div class="toc-col">
                <div class="toc-head">
                    <a href="#{s['_anchor']}" class="toc-cat">{s['emoji']} {s['title']}</a>
                    <button type="button" class="toc-sort" title="מיון">סדר הדף</button>
                </div>
                <ol class="toc-list">
{chr(10).join(items)}
                </ol>
            </div>""")
    return f"""    <nav class="toc" id="toc" aria-label="תוכן עניינים">
        <div class="toc-bar">
            <span class="toc-title">תוכן עניינים</span>
            <a href="#try" class="toc-try">{len(try_projects(data))} בדפדפן</a>

            <button type="button" class="toc-sort-all">מיין הכל א–ת</button>
        </div>
        <div class="toc-grid">
{chr(10).join(cols)}
        </div>
    </nav>"""


def icon(name: str) -> str:
    return f'<svg class="icon" aria-hidden="true"><use href="#i-{name}"/></svg>'


FEATURED = (
    "foehn letras orbit dereh_kitzur 2048 transparency vedit birdman pardespedia "
    "solar claudia hanadiv optimus mandelscape roadster"
).split()
CATEGORY_ICONS = {
    "פרויקטי AI": "spark", "אפליקציות מלאות": "apps", "משחקים והרפתקאות": "game",
    "כלים אינטראקטיביים": "tools", "ניסויי 3D": "cube",
}


def cover(key: str, priority: bool) -> str:
    """Only show actual screenshots. Projects without one use the text layout."""
    if not (SHOTS / f"{key}.webp").is_file():
        return ""
    loading = "eager" if priority else "lazy"
    return (f'<div class="art" aria-hidden="true"><img class="preview" width="640" height="400" '
            f'src="projects_page/shots/{key}.webp" loading="{loading}" alt=""></div>')


def render_card(s: dict, p: dict, priority: bool) -> str:
    key = p["_anchor"]
    name = escape(p["title"])
    category = escape(s["title"])
    media = cover(key, priority)
    layout = "" if media else " text-only"
    primary = try_link(p)
    main = primary or next(iter(p["links"]), None)
    target = ' target="_blank" rel="noopener"' if main and main.get("external") else ""
    launch = ""
    if main:
        action = main["label"] + " · " + p["title"]
        launch = (f'<a class="launch" href="{escape(main["href"])}"{target} '
                  f'aria-label="{escape(action)}" title="{escape(action)}">{icon("open")}</a>')
    tags = "".join(f'<span dir="auto">{escape(t)}</span>' for t in p.get("tags", []))
    badges = "".join(render_badge(b) for b in p.get("badges", []))
    shot = (f' data-shot="projects_page/shots/big/{key}.webp"'
            if (SHOTS_BIG / f"{key}.webp").exists() else "")
    return f"""<article id="{key}" class="project-card{layout}" data-category="{s['_anchor']}" data-live="{int(bool(primary))}" data-ai="{int(is_ai(p))}"{shot}>
    {media}
    <div class="info">
        <div class="eyeline">{icon(CATEGORY_ICONS.get(s['title'], 'cube'))}{category}</div>
        <h2><a class="read" href="#{key}" aria-haspopup="dialog"><bdi>{name}</bdi></a></h2>
        <div class="excerpt">{p['desc']}</div>
    </div>
    {launch}
    <button class="save" type="button" aria-label="שמירת {name}" aria-pressed="false" title="שמירה">{icon('bookmark')}</button>
    <div class="full">
        <h2><bdi>{name}</bdi></h2>
        <div class="tags">{badges}{tags}</div>
{render_link_row(p['links'], '')}
        <div class="card-desc">{p['desc']}</div>
    </div>
</article>"""


def render_gallery(data: dict) -> str:
    entries = [(s, p) for s in data["sections"] for p in s["projects"]]
    order = {key: i for i, key in enumerate(FEATURED)}

    def rank(entry):
        key = entry[1]["_anchor"]
        return order.get(key, len(order)), not (SHOTS / f"{key}.webp").is_file()

    entries.sort(key=rank)
    return "\n".join(render_card(s, p, i < 3)
                     for i, (s, p) in enumerate(entries))


def render_filters(data: dict) -> str:
    return "\n".join(
        f'<button type="button" data-category="{s["_anchor"]}" aria-pressed="false">'
        f'{icon(CATEGORY_ICONS.get(s["title"], "cube"))}{escape(s["title"])}</button>'
        for s in data["sections"]
    )


def assert_not_excluded(data: dict) -> None:
    """EXCLUDED projects must never reach the published page. Fail the build
    loudly rather than quietly publishing one that slipped back in."""
    from urllib.parse import unquote

    for s in data["sections"]:
        for p in s["projects"]:
            targets = {p.get("dir", "")}
            for l in p["links"]:
                path = unquote(l["href"]).replace(
                    "https://github.com/orimosenzon/fun/tree/master/vibe_coding/", ""
                )
                if not re.match(r"https?:", path):
                    targets.add(path.split("/")[0])
            hit = targets & EXCLUDED
            if hit:
                raise SystemExit(
                    f'הפרויקט "{p["title"]}" ({", ".join(sorted(hit))}) מוחרג מהדף '
                    f"לבקשת אורי (16.8.2026). הסר אותו מ-projects.json."
                )


def build() -> str:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert_not_excluded(data)
    assign_anchors(data)
    projects = [p for s in data["sections"] for p in s["projects"]]
    html = TEMPLATE.read_text(encoding="utf-8")
    values = {
        "AUTHOR": escape(data["site"]["title"].partition(" - ")[0]),
        "TITLE": escape(data["site"]["title"]),
        "COUNT": str(len(projects)), "LIVE": str(len(try_projects(data))),
        "AI_COUNT": str(sum(is_ai(p) for p in projects)),
        "CATEGORIES": str(len(data["sections"])), "FILTERS": render_filters(data),
        "DRAWINGS": (HERE / "assets" / "travellers.svg").read_text(encoding="utf-8"),
        "STAGE": render_stage(data), "TOC": render_toc(data),
        "GALLERY": render_gallery(data), "STATS": render_stats(data),
    }
    html = re.sub(r"\{\{i\.([a-z-]+)\}\}", lambda m: icon(m[1]), html)
    html = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], html)
    OUTPUT.write_text("\n".join(line.rstrip() for line in html.splitlines()) + "\n", encoding="utf-8")
    return f"built {OUTPUT} — {len(data['sections'])} sections, {len(projects)} projects"


# ── audit ────────────────────────────────────────────────────────────────────
# Ori asked on 16.8.2026 that these never appear on the public landing page.
# Do not add cards for them, and do not report them as missing.
EXCLUDED = {
    "chidonait",          # חידתי — מצגת משקיעים
    "alon",               # הגיטרות של יצחק
    "כרמית",              # חידות לכרמית
    "vocab_optionA.html",  # תרגול אוצר מילים — תיכון שמיר
    "ירדן",               # screen capture — צילום מסך מהמגש
}

# Deliberately off the page: infrastructure, private work, and superseded
# iterations of a project that already has a card.
SKIP = EXCLUDED | {
    "projects_page", "tmp", "memory", "billing-check", "factotum",
    "ori_android",
    # clone of the PRIVATE repo orimosenzon/unlisted, never on the public page
    "unlisted",
    # כלי עבודה ליורם (4.10.2026): ציבורי רק כדי שיהיה לו לינק, לא פרויקט לתצוגה
    "clipper",
    # דף הסבר על מיפוי תלת-ממדי ברחפן (21.11.2026), לשיתוף בקבוצת הוואטסאפ, לא כרטיס
    "drones3d",
    # symlinks into jetbikes/ (4.10.2026) so old shared links keep working;
    # only fable and jetbike_game have cards, and they link to jetbikes/
    "fable", "opus5", "jetbike_film", "jetbike_game",
    # t.html → jetbikes/motorcycle_3d/index.html (the 2025 "3D Flying Motorcycle")
    "t.html",
    # earlier iterations of "Smart Business Search" (ori/index.html)
    "map_search.html", "smart_map.html", "ms.html", "ms_es.html", "ms_mob.html",
    "wip.html", "tmp.html",
}


def git_tracked() -> set:
    """Paths git knows about, relative to vibe_coding/. Anything outside this
    set is not published by GitHub Pages, so a link to it will 404."""
    import subprocess

    # -z keeps Hebrew paths literal; without it git escapes them into "..."
    out = subprocess.run(
        ["git", "ls-files", "-z", "vibe_coding"],
        cwd=ROOT.parent, capture_output=True, text=True,
    )
    if out.returncode != 0:
        return set()
    return {
        p[len("vibe_coding/"):]
        for p in out.stdout.split("\0")
        if p.startswith("vibe_coding/")
    }


def check() -> int:
    """Audit projects.json against the repo: projects with no card, and links
    that will 404 on the live site."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    projects = [p for s in data["sections"] for p in s["projects"]]
    hrefs = [l["href"] for p in projects for l in p["links"]]
    tracked = git_tracked()
    tracked_tops = {h.split("/")[0] for h in tracked}

    # 1. things in the directory that no card claims.
    # A card claims a directory via its "dir" field, or implicitly via any link
    # whose path starts with that directory.
    claimed = {p["dir"] for p in projects if p.get("dir")}
    for href in hrefs:
        path = re.sub(r"^https://github\.com/orimosenzon/fun/tree/master/vibe_coding/", "", href)
        if not re.match(r"https?:", path):
            claimed.add(path.split("/")[0])

    missing = []
    for entry in sorted(ROOT.iterdir()):
        if entry.name.startswith(".") or entry.name in SKIP or entry.name in claimed:
            continue
        if entry.is_dir():
            missing.append((entry.name + "/", entry.name in tracked_tops))
        elif entry.suffix == ".html" and entry.name != "index.html":
            missing.append((entry.name, entry.name in tracked))

    # 1b. apps nested inside a claimed directory (transparency/budget/ and the
    # like): a card for the parent hides them from the check above. A nested
    # app is <top>/<sub>/ with its own README.md and index.html (or
    # web/index.html); it is covered only by a card whose dir or link reaches
    # into <top>/<sub>.
    reach = {p["dir"].rstrip("/") for p in projects if p.get("dir")}
    for href in hrefs:
        path = re.sub(r"^https://github\.com/orimosenzon/fun/tree/master/vibe_coding/", "", href)
        if not re.match(r"https?:", path):
            reach.add(path.rstrip("/"))
    for top in sorted(claimed - SKIP):
        d = ROOT / top
        if not d.is_dir() or d.is_symlink():
            continue
        for sub in sorted(d.iterdir()):
            rel = f"{top}/{sub.name}"
            if not sub.is_dir() or not (sub / "README.md").exists():
                continue
            if not ((sub / "index.html").exists() or (sub / "web" / "index.html").exists()):
                continue
            if any(r == rel or r.startswith(rel + "/") for r in reach):
                continue
            missing.append((rel + "/", any(t.startswith(rel + "/") for t in tracked)))

    # 2. links that point nowhere useful
    broken, unpublished = [], []
    for p in projects:
        if p.get("private"):
            continue
        for l in p["links"]:
            href = l["href"]
            fun_src = re.match(
                r"https://github\.com/orimosenzon/fun/tree/master/vibe_coding/(.+)", href
            )
            if fun_src:
                # a source link into this repo only resolves if git tracks it
                from urllib.parse import unquote

                path = unquote(fun_src.group(1)).rstrip("/")
                if path not in tracked_tops and not any(
                    t.startswith(path + "/") for t in tracked
                ):
                    unpublished.append((p["title"], href))
                continue
            if re.match(r"https?:|mailto:", href):
                continue
            path = re.split(r"[?#]", href, 1)[0].rstrip("/")  # a query or a hash is not part of the file
            if not (ROOT / path).exists():
                broken.append((p["title"], href))
            elif path not in tracked and not any(t.startswith(path + "/") for t in tracked):
                unpublished.append((p["title"], href))

    pending = [p["title"] for p in projects if p.get("pending_publish")]

    clean = not (missing or broken or unpublished)
    if pending:
        print("כרטיסים בלי קישור ציבורי (הקוד עוד לא פורסם):")
        for t in pending:
            print(f"  • {t}")
        print()
    if clean:
        print("✓ הדף מסונכרן: כל פרויקט מיוצג וכל הקישורים המקומיים יעבדו בשידור חי")
        return 0

    listed = [m for m, t in missing if t]
    if listed:
        print("פרויקטים בלי כרטיס בדף (מוכנים לפרסום):")
        for m in listed:
            print(f"  • {m}")
    unlisted = [m for m, t in missing if not t]
    if unlisted:
        print("\nפרויקטים בלי כרטיס שגם לא נמצאים ב-git (צריך קומיט לפני שיהיו חיים):")
        for m in unlisted:
            print(f"  • {m}")
    if broken:
        print("\nקישורים לקבצים שלא קיימים:")
        for t, h in broken:
            print(f"  • {t} → {h}")
    if unpublished:
        print("\nקישורים לקבצים שקיימים מקומית אבל לא ב-git (יחזירו 404 בשידור חי):")
        for t, h in unpublished:
            print(f"  • {t} → {h}")
    print("\nעדכן את projects.json והרץ build.py, או הוסף ל-SKIP אם זה בכוונה מחוץ לדף.")
    return 1


LIVE_BASE = "https://orimosenzon.github.io/fun/vibe_coding/"


def check_links() -> int:
    """Fetch every link on the published page and report what does not answer.
    Needs network; slower than --check, so it is a separate flag."""
    import subprocess
    from urllib.parse import quote

    data = json.loads(DATA.read_text(encoding="utf-8"))
    seen, bad = {}, []
    for s in data["sections"]:
        for p in s["projects"]:
            for l in p["links"]:
                seen.setdefault(l["href"], p["title"])

    for href, title in seen.items():
        url = href if href.startswith("http") else LIVE_BASE + quote(href)
        code = subprocess.run(
            ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "20", "-L", url],
            capture_output=True, text=True,
        ).stdout.strip()
        # 403 is what some hosts answer a bare curl; not a broken link
        if code not in ("200", "403"):
            bad.append((code, title, href))

    print(f"נבדקו {len(seen)} קישורים")
    if not bad:
        print("✓ כולם עונים")
        return 0
    for code, title, href in bad:
        note = "  (401 = Space פרטי)" if code == "401" else ""
        print(f"  {code}  {title} → {href}{note}")
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="audit the data against the repo")
    ap.add_argument("--links", action="store_true", help="fetch every link on the live page")
    args = ap.parse_args()
    if args.links:
        raise SystemExit(check_links())
    raise SystemExit(check() if args.check else print(build()) or 0)
