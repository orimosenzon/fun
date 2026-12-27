"""Share the Pardes Pedia posts in local Facebook groups (Ori, 27/12/2026).

The groups, their kind (general / topic), themes and keywords live in
fb_groups.json. What happened with each group (join request, membership,
the posts it got) is kept in groups_state.json, outside git.

    python3 fb_groups.py join [--max N] [--headless]
        ask to join up to N groups (default 3) that were not asked yet, and
        refresh the status of pending requests. Membership questions get the
        honest standard answer from fb_groups.json.
    python3 fb_groups.py share <post file> [--theme T] [--title T] [--dry-run] [--headless]
        post the text of <post file> in the groups that fit: at most one
        general group (the one that waited longest) and up to two topic groups
        whose theme and keywords match. A group gets a post only after its
        cooldown. A post without --theme (the weekly summary) goes to one
        general group only.
    python3 fb_groups.py status

Exit 3 on a Facebook checkpoint or warning: stop and call Ori.
"""
import datetime as dt
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fb_events import PROFILE, guard, pause  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CONF = os.path.join(HERE, "fb_groups.json")
STATE = os.path.join(HERE, "groups_state.json")
OUT = os.path.join(HERE, "out")


def load(path, default):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_state(st):
    json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def now():
    return dt.datetime.now().isoformat(timespec="minutes")


def log(st, gid, event, **kw):
    g = st.setdefault(gid, {"status": "none", "events": []})
    g["events"].append(dict(at=now(), event=event, **kw))
    g["events"] = g["events"][-30:]


def open_ctx(p, headless):
    ctx = p.chromium.launch_persistent_context(
        PROFILE, channel="chrome", headless=headless, locale="he-IL",
        viewport={"width": 1280, "height": 1400})
    return ctx, (ctx.pages[0] if ctx.pages else ctx.new_page())


def dismiss(pg):
    for sel in ('div[role="dialog"]:has-text("sleep mode") div[role="button"]:has-text("OK")',
                "text=Not Now"):
        try:
            pg.locator(sel).first.click(timeout=1500)
            time.sleep(1)
        except Exception:
            pass


def page_status(pg):
    """member / pending / none, from the first buttons of the group header
    (further down the page come "Join group" buttons of recommended groups)."""
    labels = pg.eval_on_selector_all(
        'div[role="main"] [role="button"]',
        "els=>els.slice(0,4).map(e=>((e.getAttribute('aria-label')||'')+' '+e.innerText).trim())")
    text = " | ".join(labels)
    if "Cancel request" in text or "Pending" in text:
        return "pending"
    if "Join group" in text:
        return "none"
    if "Joined" in text or "Invite" in text or pg.locator('div[role="main"] [role="button"]:has-text("Write something")').count():
        return "member"
    return "unknown"


# every option input of the questions dialog with its label and the question
# it belongs to (the nearest ancestor whose first line is not an option)
_OPTIONS_JS = """d => {
  const inputs = [...d.querySelectorAll('input[type=radio], input[type=checkbox]')];
  const label = e => { let x = e; for (let i = 0; i < 6; i++) { x = x.parentElement;
      if (x && x.innerText.trim()) return x.innerText.trim().split('\\n')[0]; } return ''; };
  const labels = inputs.map(label);
  return inputs.map((e, i) => {
    let x = e, q = '';
    for (let k = 0; k < 14 && x; k++) { x = x.parentElement; if (!x) break;
      const first = x.innerText.trim().split('\\n')[0];
      if (first && !labels.includes(first) && !/^You can choose/.test(first)) { q = first; break; } }
    return {i, type: e.type, name: e.name, label: labels[i], q};
  });
}"""


def answer_questions(pg, conf, g):
    """Fill the membership questions dialog honestly.

    Text questions get the standard answer (or a per-group "text" answer).
    A choice question is answered only by an explicit rule: g["answers"] or
    conf["answers"] (question substring -> option), or else its "אחר"/"Other"
    option. Nothing is ever ticked by default: on 27/12/2026 ticking the
    first option told two groups that the bot is a resident with a business.
    Returns (submitted, dialog_text)."""
    dlg = pg.locator('div[role="dialog"]').last
    try:
        dlg.wait_for(timeout=6000)
    except Exception:
        return True, ""          # no dialog: the join went through directly
    text = dlg.inner_text()
    rules = g.get("answers", []) + conf.get("answers", [])
    boxes = dlg.locator('textarea, div[contenteditable="true"], input[type="text"]')
    for i in range(boxes.count()):
        try:
            boxes.nth(i).click()
            pg.keyboard.insert_text(g.get("text") or conf["answer"])
            time.sleep(0.5)
        except Exception:
            pass
    opts = dlg.evaluate(_OPTIONS_JS)
    inputs = dlg.locator('input[type=radio], input[type=checkbox]')
    for q in sorted({o["q"] for o in opts if o["name"] != "agree-to-group-rules"}):
        mine = [o for o in opts if o["q"] == q and o["name"] != "agree-to-group-rules"]
        want = next((r["a"] for r in rules if r["q"] in q and any(o["label"] == r["a"] for o in mine)), None)
        if want is None:
            want = next((o["label"] for o in mine if o["label"] in ("אחר", "Other")), None)
        print(f"  Q: {q} -> {want or '(no honest answer configured)'}", flush=True)
        for o in mine:
            if o["label"] == want:
                inputs.nth(o["i"]).click(force=True)
                time.sleep(0.4)
    for o in opts:
        if o["name"] == "agree-to-group-rules" and inputs.nth(o["i"]).get_attribute("aria-checked") != "true":
            inputs.nth(o["i"]).click(force=True)
    pg.screenshot(path=os.path.join(OUT, f"group_questions_{g['id']}.png"))
    btn = dlg.locator('div[role="button"]:has-text("Submit")')
    if not btn.count() or btn.last.get_attribute("aria-disabled") == "true":
        return False, text
    btn.last.click()
    time.sleep(4)
    still = pg.locator('div[role="dialog"]:has-text("Answer questions")')
    return (not still.count()), text


def cancel_request(pg):
    c = pg.locator('div[role="main"] [role="button"][aria-label="Cancel request"]')
    if c.count():
        c.first.click()
        time.sleep(3)


def join(maxn, headless):
    from playwright.sync_api import sync_playwright
    conf = load(CONF, {})
    st = load(STATE, {})
    todo = [g for g in conf["groups"] if st.get(g["id"], {}).get("status") in (None, "none", "unknown")]
    pending = [g for g in conf["groups"] if st.get(g["id"], {}).get("status") == "pending"]
    with sync_playwright() as p:
        ctx, pg = open_ctx(p, headless)
        try:
            for g in pending + todo[:maxn]:
                pg.goto(f"https://www.facebook.com/groups/{g['id']}", wait_until="domcontentloaded")
                pause(6, 9)
                guard(pg)
                dismiss(pg)
                s = page_status(pg)
                if s == "none" and g in todo:
                    pg.locator('div[role="main"] [role="button"][aria-label="Join group"]').first.click()
                    time.sleep(4)
                    ok, qtext = answer_questions(pg, conf, g)
                    if not ok:
                        pg.keyboard.press("Escape")
                        time.sleep(2)
                    pg.reload(wait_until="domcontentloaded")
                    pause(5, 8)
                    guard(pg)
                    if not ok:
                        cancel_request(pg)   # clicking Join already filed a request
                        s = "needs-answers"
                        log(st, g["id"], "join", result=s, questions=qtext[:1500])
                    else:
                        s = page_status(pg)
                        log(st, g["id"], "join", result=s)
                    print(f"join {g['name']}: {s}", flush=True)
                    pause(20, 45)
                else:
                    print(f"status {g['name']}: {s}", flush=True)
                if st.get(g["id"], {}).get("status") != s:
                    log(st, g["id"], "status", result=s)
                st.setdefault(g["id"], {"events": []})["status"] = s
                save_state(st)
        finally:
            ctx.close()


def matches(g, theme, text):
    if g["kind"] != "topic" or not theme or theme not in g.get("themes", []):
        return False
    kws = g.get("keywords")
    return not kws or any(k in text for k in kws)


def last_post(st, gid):
    ps = [e["at"] for e in st.get(gid, {}).get("events", []) if e["event"] == "post" and e.get("result") != "failed"]
    return max(ps) if ps else ""


def pick(conf, st, theme, text, today=None):
    today = today or dt.datetime.now()
    out = []
    for kind in ("topic", "general"):
        cd = dt.timedelta(days=conf["cooldown_days"][kind])
        ok = [g for g in conf["groups"]
              if g["kind"] == kind and st.get(g["id"], {}).get("status") == "member"
              and (kind == "general" or matches(g, theme, text))
              and (not last_post(st, g["id"]) or today - dt.datetime.fromisoformat(last_post(st, g["id"])) >= cd)]
        ok.sort(key=lambda g: last_post(st, g["id"]))   # longest wait first
        out += ok[:conf["max_per_post"][kind]]
    return out


def post_in_group(pg, gid, lines):
    pg.goto(f"https://www.facebook.com/groups/{gid}", wait_until="domcontentloaded")
    pause(6, 9)
    guard(pg)
    dismiss(pg)
    pg.locator('div[role="main"] [role="button"]:has-text("Write something")').first.click(timeout=15000)
    time.sleep(4)
    # the composer, not the Messenger chat popup that may also be open
    comp = 'div[role="dialog"]:has(div[aria-label="Post"][role="button"])'
    box = pg.locator(comp + ' div[contenteditable="true"]').first
    box.click()
    pg.keyboard.press("Control+A")
    pg.keyboard.press("Backspace")
    for i, line in enumerate(lines):
        if line:
            pg.keyboard.insert_text(line)
        if i < len(lines) - 1:
            pg.keyboard.press("Enter")
        time.sleep(0.15)
    time.sleep(6)   # let the link preview load
    dialog = box.inner_text()
    # emoji are rendered as <img>, so compare a stretch from the middle of the longest line
    longest = max(lines, key=len).strip()
    if longest[10:40] not in dialog:
        raise RuntimeError("the text did not land in the composer: wanted %r, dialog has %r"
                           % (longest[10:40], dialog[:300]))
    pg.locator(comp + ' div[aria-label="Post"][role="button"]').first.click()
    time.sleep(10)
    body = pg.locator("body").inner_text()
    if "pending" in body.lower() or "admin" in body.lower() and "review" in body.lower():
        return "pending-approval"
    probe = next((l for l in lines[1:] if len(l.strip()) > 20), lines[0]).strip()[:40]
    pg.reload(wait_until="domcontentloaded")
    pause(6, 8)
    return "posted" if probe in pg.locator('div[role="main"]').first.inner_text() else "sent-unverified"


def share(path, theme, title, dry, headless):
    from playwright.sync_api import sync_playwright
    conf = load(CONF, {})
    st = load(STATE, {})
    text = open(path, encoding="utf-8").read().strip()
    groups = pick(conf, st, theme, text + "\n" + (title or ""))
    if not groups:
        print("no group fits (or all are cooling down / not joined yet)")
        return
    print("groups:", ", ".join(g["name"] for g in groups))
    if dry:
        return
    lines = text.split("\n")
    with sync_playwright() as p:
        ctx, pg = open_ctx(p, headless)
        try:
            for i, g in enumerate(groups):
                try:
                    res = post_in_group(pg, g["id"], lines)
                except SystemExit:
                    raise
                except Exception as e:
                    res = "failed"
                    print(f"  {g['name']}: failed: {e}")
                    pg.screenshot(path=os.path.join(OUT, f"group_fail_{g['id']}.png"))
                log(st, g["id"], "post", result=res, title=title or os.path.basename(path))
                save_state(st)
                print(f"  {g['name']}: {res}", flush=True)
                if i < len(groups) - 1:
                    time.sleep(120 + random.random() * 120)   # a few minutes between groups
        finally:
            ctx.close()


def status():
    conf = load(CONF, {})
    st = load(STATE, {})
    for g in conf["groups"]:
        s = st.get(g["id"], {})
        print(f"{s.get('status', 'none'):8} {g['kind']:7} last post {last_post(st, g['id'])[:10] or '-':10} {g['name']}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = sys.argv[1:]

    def opt(name):
        return flags[flags.index(name) + 1] if name in flags else None
    headless = "--headless" in flags
    if not args:
        sys.exit(__doc__)
    if args[0] == "join":
        join(int(opt("--max") or 3), headless)
    elif args[0] == "share":
        theme, title = opt("--theme"), opt("--title")
        share(args[1], theme, title, "--dry-run" in flags, headless)
    elif args[0] == "status":
        status()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
