"""Answer comments on the Pardes Pedia Facebook profile's own posts.

Ori asked (23/12/2026) that every comment on our posts gets an answer, now and
from then on. A personal profile has no API, so this drives Chrome with
Playwright, with the same persistent profile as fb_post.py.

    python3 fb_comments.py scan              # find unanswered threads -> out/comments_pending.json
    python3 fb_comments.py run [--dry-run]   # scan, draft replies with claude -p, post them
    python3 fb_comments.py status            # what was answered, from comments_state.json
    add --headless to run without a window (cron has no screen)

A thread is a top-level comment and the replies under it. It needs an answer
when someone other than Pardes Pedia or Ori wrote in it after our (or Ori's)
last word, or we never wrote in it. In a thread Ori opened (he often writes
to the bot there) only Pardes Pedia's answer counts. One reply per thread,
posted as a reply to its top-level comment.

The drafting agent gets the post, the thread and the article's wikitext
(facebook/comments_prompt.txt). It may fix the article through sweep_edit.py
when a commenter corrects something specific; anything it could not settle
goes to the bot's talk page as a "check this" list.

Exit 0: done (also when there was nothing to answer). Exit 3: Facebook
checkpoint or not logged in. Exit 1: other failure.
"""
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "out")
STATE = os.path.join(HERE, "comments_state.json")
PENDING = os.path.join(OUT, "comments_pending.json")
DRAFTS = os.path.join(OUT, "comments_replies.json")
PROMPT = os.path.join(HERE, "comments_prompt.txt")
PROFILE = os.path.expanduser("~/.config/pardespedia/fb_profile")
PROFILE_URL = "https://www.facebook.com/profile.php?id=61593496599276"
CLAUDE = os.environ.get("CLAUDE_BIN", "/home/ori/.local/bin/claude")

US = "Pardes Pedia"
OWNER = "Ori Mosenzon"
MAX_POSTS = 40          # newest posts to look at; older ones rarely get comments
SUMMARY = "תגובות בפייסבוק"

DATE_LINE = re.compile(
    r"^((Sunday|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday),|\d+\s*[smhdwy]$|Just now$|Like$|Reply$)")
NOISE = {"Online status indicator", "Active", "Author", "Top fan", "Edited", "Follow"}


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def key_of(author, text):
    return hashlib.sha1(f"{author}|{text[:300]}".encode()).hexdigest()[:16]


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {}


def save_state(st):
    json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- browser

def browser(p, headless):
    ctx = p.chromium.launch_persistent_context(
        PROFILE, channel="chrome", headless=headless,
        locale="he-IL", viewport={"width": 1280, "height": 900})
    pg = ctx.pages[0] if ctx.pages else ctx.new_page()
    return ctx, pg


def open_profile(pg):
    pg.goto(PROFILE_URL, wait_until="domcontentloaded")
    time.sleep(8)
    if pg.locator('input[name="email"]').count() or "login" in pg.url:
        print("not logged in: run fb_login.py")
        sys.exit(3)
    if "checkpoint" in pg.url:
        print("Facebook checkpoint:", pg.url)
        sys.exit(3)
    dismiss(pg)


def dismiss(pg):
    # the night-time "You're in sleep mode ... OK" cover swallows every click
    try:
        pg.locator('div[role="dialog"]:has-text("sleep mode") div[role="button"]:has-text("OK")').first.click(timeout=1500)
        time.sleep(1)
    except Exception:
        pass


def clean_post(text):
    """Post text without Facebook's anti-scraping filler."""
    lines = [l.strip() for l in text.split("\n")]
    keep = [l for l in lines if l and l != "Facebook" and len(l) > 2 and "\u034f" not in l]
    body = "\n".join(keep)
    body = re.sub(r"^Pardes Pedia\n(·\n)?(Shared with [^\n]+\n)?", "", body)
    return body


def article_title(post_text):
    m = re.search(r"PARDESPEDIA\.INFO\n(.+?) – פרדס חנה - כרכור", post_text)
    if m:
        return m.group(1).strip()
    m = re.search(r"pardespedia\.info/wiki/(\S+)", post_text)
    if m:
        from urllib.parse import unquote
        return unquote(m.group(1)).replace("_", " ")
    return None


def parse_item(label, text):
    """(kind, author, to, body) from one comment article."""
    m = re.match(r"(Comment|Reply) by (.+?)(?: to (.+?)'s comment)? (?:\d+|a|an) \w+ ago$", label or "")
    if not m:
        m = re.match(r"(Comment|Reply) by (.+?)(?: to (.+?)'s comment)?(?: .*)?$", label or "")
    if not m:
        return None
    kind, author, to = m.group(1).lower(), m.group(2).strip(), (m.group(3) or "").strip()
    lines = [l.strip() for l in text.split("\n")]
    out, started = [], False
    for l in lines:
        if not l or l in NOISE:
            continue
        if not started:
            if l == author:
                started = True
            continue
        if DATE_LINE.match(l):
            break
        out.append(l)
    return kind, author, to, "\n".join(out).strip()


def open_comments(pg, art):
    """Open the post's comment dialog and expand every thread; returns the dialog."""
    art.locator("[aria-label^=\"Comment on Pardes Pedia's post\"]").first.click()
    time.sleep(5)
    d = pg.locator('div[role="dialog"]').last
    for _ in range(12):
        more = d.locator('div[role="button"]').filter(
            has_text=re.compile(r"^(View (more|all|\d+|previous).*|\d+ repl(y|ies)|See more)$", re.I))
        if more.count() == 0:
            break
        try:
            more.first.click(timeout=3000)
            time.sleep(2.5)
        except Exception:
            break
    return d


def close_dialog(pg):
    try:
        pg.locator('div[role="dialog"] [aria-label="Close"]').last.click(timeout=3000)
    except Exception:
        pg.keyboard.press("Escape")
    time.sleep(2)
    # a half-typed reply makes Facebook ask "You haven't finished your comment yet"
    for label in ("Discard", "Leave", "Leave page"):
        try:
            pg.locator(f'div[role="dialog"]:has-text("finished your comment") div[role="button"]:has-text("{label}")').first.click(timeout=1500)
            time.sleep(1.5)
            break
        except Exception:
            pass


def read_threads(d):
    items = d.locator('div[role="article"][aria-label]').evaluate_all(
        "els=>els.map(e=>[e.getAttribute('aria-label'), e.innerText])")
    threads, cur = [], None
    for label, text in items:
        it = parse_item(label, text)
        if not it:
            continue
        kind, author, to, body = it
        entry = {"author": author, "to": to, "text": body}
        if kind == "comment" or cur is None:
            cur = {"top": entry, "items": [entry]}
            threads.append(cur)
        else:
            cur["items"].append(entry)
    return threads


def needs_answer(thread, state):
    """The comment that waits for our answer, or None.

    In a thread someone else opened, Ori answering counts as our answer (he
    did so for Maoz, 20/12/2026). A thread Ori opened is usually addressed to
    the bot ("סחתיין, בוטי!"), so there only Pardes Pedia answers count.
    """
    ours = (US,) if thread["top"]["author"] == OWNER else (US, OWNER)
    last_ours = -1
    for i, it in enumerate(thread["items"]):
        if it["author"] in ours:
            last_ours = i
    others = [it for i, it in enumerate(thread["items"])
              if i > last_ours and it["author"] != US]
    if not others:
        return None
    last = others[-1]
    if key_of(last["author"], last["text"]) in state:
        return None
    return last


def posts(pg):
    arts = pg.locator('div[role="main"] div[aria-posinset]')
    for _ in range(10):
        pg.mouse.wheel(0, 2500)
        time.sleep(2)
        if arts.count() >= MAX_POSTS:
            break
    return arts


def comment_count(art):
    lab = art.locator("[aria-label^=\"Comment on Pardes Pedia's post\"]")
    if lab.count() == 0:
        return 0
    m = re.search(r"(\d+) comments?", lab.first.get_attribute("aria-label") or "")
    return int(m.group(1)) if m else 0


def scan(headless=True):
    from playwright.sync_api import sync_playwright
    state = load_state()
    found, seen = [], []
    with sync_playwright() as p:
        ctx, pg = browser(p, headless)
        try:
            open_profile(pg)
            arts = posts(pg)
            n = min(arts.count(), MAX_POSTS)
            for i in range(n):
                try:
                    art = arts.nth(i)
                    art.scroll_into_view_if_needed(timeout=10000)
                    time.sleep(2.5)
                    if comment_count(art) == 0:
                        continue
                    post = clean_post(art.inner_text())
                    d = open_comments(pg, art)
                    threads = read_threads(d)
                    close_dialog(pg)
                except Exception as ex:
                    # one stubborn post (it would not scroll into view, 23/12/2026)
                    # must not sink the whole run
                    print(f"post {i}: skipped,", str(ex).split("\n")[0], flush=True)
                    close_dialog(pg)
                    continue
                seen.append({"post": post[:80], "threads": threads})
                for t in threads:
                    last = needs_answer(t, state)
                    if last:
                        found.append({
                            "id": key_of(last["author"], last["text"]),
                            "post_index": i,
                            "post_head": post[:150],
                            "post": post[:1500],
                            "article": article_title(post),
                            "thread": t["items"],
                            "reply_under": t["top"],
                            "answer": last,
                        })
                print(f"post {i}: {len(threads)} threads", flush=True)
        finally:
            ctx.close()
    os.makedirs(OUT, exist_ok=True)
    json.dump(found, open(PENDING, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(seen, open(os.path.join(OUT, "comments_seen.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"pending: {len(found)} -> {PENDING}")
    return found


# ---------------------------------------------------------------- drafting

def wikitext(title):
    if not title:
        return ""
    try:
        from wiki_client import WikiClient
        c = WikiClient()
        return c.get_page(title).get("wikitext", "")[:12000]
    except Exception as ex:
        print("wiki read failed:", title, ex)
        return ""


def draft(found):
    for f in found:
        f["wikitext"] = wikitext(f["article"])
    inp = os.path.join(OUT, "comments_input.json")
    json.dump(found, open(inp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if os.path.exists(DRAFTS):
        os.remove(DRAFTS)
    prompt = open(PROMPT, encoding="utf-8").read() + f"\n\nקובץ הקלט: {inp}\nקובץ הפלט: {DRAFTS}\n"
    r = subprocess.run(
        [CLAUDE, "-p", prompt, "--model", "opus", "--permission-mode", "acceptEdits",
         "--allowedTools", f"Read,Write,Edit,Bash(python3 {ROOT}/sweep_edit.py:*)",
         "--max-budget-usd", "3.00", "--no-session-persistence"],
        cwd=ROOT, capture_output=True, text=True, timeout=1800)
    print(r.stdout[-1500:], r.stderr[-800:])
    if not os.path.exists(DRAFTS):
        sys.exit("the drafting agent wrote no replies file")
    replies = json.load(open(DRAFTS, encoding="utf-8"))
    for x in replies:
        x["reply"] = re.sub(r"\s*[—–]\s*", ", ", (x.get("reply") or "")).strip()
    return {x["id"]: x for x in replies}


# ---------------------------------------------------------------- posting

def post_replies(found, replies, headless=True, dry=False):
    from playwright.sync_api import sync_playwright
    state = load_state()
    done, leads = [], []
    for f in found:
        r = replies.get(f["id"]) or {}
        if r.get("lead"):
            leads.append((f, r["lead"]))
    todo = [f for f in found if (replies.get(f["id"]) or {}).get("reply")
            or (replies.get(f["id"]) or {}).get("like")]
    for f in found:
        if f not in todo:
            state[f["id"]] = {"status": "skipped", "at": now(), "author": f["answer"]["author"],
                              "why": (replies.get(f["id"]) or {}).get("why", "no reply drafted")}
    if dry:
        for f in todo:
            print(f"--- {f['answer']['author']}: {f['answer']['text'][:120]}\n>>> {replies[f['id']]['reply']}")
        return done, leads
    with sync_playwright() as p:
        ctx, pg = browser(p, headless)
        try:
            open_profile(pg)
            arts = posts(pg)
            for f in todo:
                text = replies[f["id"]].get("reply") or ""
                want_like = bool(replies[f["id"]].get("like"))
                art = find_post(arts, f)
                if art is None:
                    print("post not found:", f["post_head"][:50])
                    continue
                liked = False
                try:
                    d = open_comments(pg, art)
                    if want_like:
                        liked = like_comment(d, f["answer"])
                        print(("LIKED   " if liked else "NO LIKE ") + f["answer"]["author"], flush=True)
                    ok = reply_in_thread(pg, d, f["reply_under"], text) if text else liked
                except Exception as ex:
                    print("reply error:", str(ex).split("\n")[0])
                    ok = False
                close_dialog(pg)
                print(("REPLIED " if ok else "FAILED  ") + f["answer"]["author"], flush=True)
                if ok:
                    state[f["id"]] = {"status": "replied" if text else "liked", "at": now(),
                                      "author": f["answer"]["author"],
                                      "comment": f["answer"]["text"][:300], "reply": text,
                                      "liked": liked, "post": f["post_head"]}
                    if text:
                        done.append((f, text))
                save_state(state)
                time.sleep(6)
        finally:
            ctx.close()
    save_state(state)
    return done, leads


def find_post(arts, f):
    head = f["post_head"][:150]
    for i in range(min(arts.count(), MAX_POSTS)):
        a = arts.nth(i)
        try:
            a.scroll_into_view_if_needed(timeout=10000)
            time.sleep(1.5)
            if head and head in clean_post(a.inner_text()):
                return a
        except Exception:
            continue
    return None


def like_comment(d, item):
    """Like one comment or reply (the warm ones, Ori 28/12/2026). True if it is liked now."""
    arts = d.locator('div[role="article"][aria-label]')
    for i in range(arts.count()):
        a = arts.nth(i)
        it = parse_item(a.get_attribute("aria-label"), a.inner_text())
        if not it or it[1] != item["author"] or it[3][:60] != item["text"][:60]:
            continue
        a.scroll_into_view_if_needed()
        # once liked, the same button is labelled "Remove Like" (its text stays
        # "Like"), so check that first or a second run would take the like back
        if a.locator('div[role="button"][aria-label="Remove Like"]').count():
            return True
        btn = a.locator('div[role="button"][aria-label="Like"]').first
        if btn.count() == 0:
            return False
        btn.click(timeout=5000)
        time.sleep(2.5)
        return a.locator('div[role="button"][aria-label="Remove Like"]').count() > 0
    print("comment to like not found:", item["author"])
    return False


def reply_in_thread(pg, d, top, text):
    target = None
    arts = d.locator('div[role="article"][aria-label^="Comment by"]')
    for i in range(arts.count()):
        a = arts.nth(i)
        it = parse_item(a.get_attribute("aria-label"), a.inner_text())
        if it and it[1] == top["author"] and it[3][:60] == top["text"][:60]:
            target = a
            break
    if target is None:
        print("comment not found in dialog:", top["author"])
        return False
    target.scroll_into_view_if_needed()
    before = d.locator('div[role="article"][aria-label^="Reply by Pardes Pedia"]').count()
    target.get_by_text("Reply", exact=True).first.click(timeout=5000)
    time.sleep(2.5)
    # Facebook opens "Write a reply…" under the comment, with the author's
    # name already in it as a mention; never fall back to the main comment box
    # (the first live run did, and the answer landed as a new comment)
    box = d.locator('div[contenteditable="true"][aria-label^="Write a reply"]').last
    if box.count() == 0:
        print("reply box did not open")
        return False
    box.click()
    pg.keyboard.press("End")
    pg.keyboard.insert_text(" ")
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line:
            pg.keyboard.insert_text(line)
        if i < len(lines) - 1:
            pg.keyboard.press("Shift+Enter")
    time.sleep(1)
    pg.keyboard.press("Enter")
    time.sleep(7)
    after = d.locator('div[role="article"][aria-label^="Reply by Pardes Pedia"]').count()
    return after > before


# ---------------------------------------------------------------- report

def report(done, leads):
    if not leads:
        return
    try:
        import cron_alert
        from wiki_client import WikiClient
        c = WikiClient()
        c.login()
        lines = ["תגובות בפייסבוק שנשאר בהן משהו לבדוק (כל התגובות עצמן כבר נענו):", ""]
        for f, lead in leads:
            lines.append(f"* '''{f['article'] or f['post_head'][:40]}''': {lead}")
        lines.append("")
        lines.append("~~~~")
        from wiki_client import API_URL
        r = c.session.post(API_URL, data={
            "action": "edit", "title": "שיחת משתמש:אורי מוסנזון בוט", "section": "new",
            "sectiontitle": f"{SUMMARY} לבדיקה ({dt.date.today():%d/%m/%Y})", "text": "\n".join(lines),
            "summary": f"{SUMMARY}: מה לבדוק (בוטי)", "token": c._csrf_token(), "format": "json"}).json()
        print("leads posted" if "error" not in r else r)
    except Exception as ex:
        print("leads report failed:", ex)


def status():
    st = load_state()
    for k, v in sorted(st.items(), key=lambda kv: kv[1].get("at", "")):
        print(v.get("at"), v.get("status"), v.get("author"), "|", (v.get("comment") or v.get("why") or "")[:60])


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    headless = "--headless" in a
    if a[0] == "scan":
        scan(headless)
    elif a[0] == "run":
        found = scan(headless)
        if not found:
            print("nothing to answer")
            return
        replies = draft(found)
        done, leads = post_replies(found, replies, headless, dry="--dry-run" in a)
        if "--dry-run" not in a:
            report(done, leads)
        print(f"replied: {len(done)} of {len(found)}")
    elif a[0] == "status":
        status()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
