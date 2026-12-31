#!/usr/bin/env python3
"""Claude's side of "שיחה עם קלוד" in the Derech Kitzur app (25/12/2026).

Talks to the derech-kitzur worker (worker/src/ask.js) with the admin key in
~/.config/derech-kitzur/admin_key. Used by ask_cron.sh, by the agent it starts,
and by Ori:

  python3 ask.py count [owner|editor]   # COUNT=<new messages>, of that role or of both
  python3 ask.py pending <role>         # the new messages of that role, each with the
                                        # conversation before it, as JSON; pictures saved as files
  python3 ask.py all                    # every message
  python3 ask.py status <id>... --to new|working|done|question
  python3 ask.py reply <id> --status done|question --file answer.txt
  python3 ask.py answer <role>          # read the agent's structured output (JSON on stdin)
                                        # and post every answer in it
  python3 ask.py release <id>...        # after a run: what is still 'working' goes back to 'new';
                                        # after MAX_TRIES runs it gets an answer saying Ori will look
  python3 ask.py watch                  # stays awake: asks every few seconds whether somebody wrote,
                                        # and starts ask_cron.sh at once (systemd user service dk-ask)
  python3 ask.py log [N] [--json]       # the diary: sign-ins, refusals, failed sends
  python3 ask.py attempts               # Google accounts that tried to sign in and are not on the list
"""
import argparse
import base64
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

BASE = "https://derech-kitzur.orimosenzon.workers.dev"
CONF = pathlib.Path.home() / ".config/derech-kitzur"
STATE = pathlib.Path.home() / ".cache/derech_kitzur_ask"
SHOTS = STATE / "pictures"
EDITOR_SHOTS = STATE / "editor_ws/pictures"
TRIES = STATE / "tries.json"
MAX_TRIES = 2
STUCK = "לא הצלחתי לסיים את זה לבד, גם אחרי שני ניסיונות. העברתי לאורי והוא יסתכל על זה."


def call(path, method="GET", body=None):
    key = (CONF / "admin_key").read_text().strip()
    req = urllib.request.Request(BASE + path, method=method,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "User-Agent": "derech-kitzur-ask"},
                                 data=json.dumps(body).encode() if body is not None else None)
    return json.loads(urllib.request.urlopen(req, timeout=30).read() or b"{}")


def load_all():
    msgs = call("/admin/messages?limit=500")["messages"]
    for m in msgs:
        if m.get("context"):
            try:
                m["context"] = json.loads(m["context"])
            except ValueError:
                pass
    return msgs


def picture(m):
    """A picture that came with a message, as a file the agent can Read."""
    if not m.get("has_image"):
        return
    data = call(f"/admin/image/{m['id']}").get("image") or ""
    if not data.startswith("data:image/"):
        return
    # The editor's agent may read its own folder and the app's and nothing else,
    # so a picture for it goes inside that folder. Until 30/12/2026 it went
    # beside it, and Yoav's screenshot could not be opened.
    shots = EDITOR_SHOTS if m.get("role") == "editor" else SHOTS
    shots.mkdir(parents=True, exist_ok=True)
    ext = data[len("data:image/"):data.index(";")].replace("jpeg", "jpg")
    path = shots / f"{m['id']}.{ext}"
    path.write_bytes(base64.b64decode(data.split(",", 1)[1]))
    m["picture"] = str(path)


def pending(role):
    msgs = load_all()
    out = []
    for m in msgs:
        if m.get("status") != "new" or m.get("role") != role:
            continue
        item = dict(m)
        picture(item)
        # The same person's conversation so far, so "no, the other one" makes sense.
        mine = [p for p in msgs if p["who"] == m["who"] and p["created"] < m["created"]][-10:]
        item["earlier"] = [{k: p.get(k) for k in ("id", "text", "created", "status", "reply")} for p in mine]
        out.append(item)
    return out


def answer(role):
    """Post the answers the agent gave as structured output: {"answers": [{id, status, text}]}."""
    raw = sys.stdin.read()
    try:
        d = json.loads(raw)
    except ValueError:
        print("no JSON from the agent")
        return
    out = d.get("structured_output") or {}
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except ValueError:
            out = {}
    allowed = {m["id"] for m in load_all() if m.get("role") == role and m.get("status") in ("new", "working")}
    for a in out.get("answers") or []:
        i, text = a.get("id"), (a.get("text") or "").strip()
        status = a.get("status") if a.get("status") in ("done", "question") else "done"
        if i not in allowed or not text:
            print(f"skipped answer for {i!r}")
            continue
        call(f"/admin/messages/{i}", "POST", {"reply": text, "status": status})
        print(f"{i} answered ({status})")
    print(d.get("result") or "")
    print("agent: %.0fs, $%.2f, %s turns" % ((d.get("duration_ms") or 0) / 1000, d.get("total_cost_usd") or 0,
                                             d.get("num_turns")))


def release(ids):
    tries = json.loads(TRIES.read_text()) if TRIES.exists() else {}
    status = {m["id"]: m.get("status") for m in load_all()}
    for i in ids:
        if status.get(i) != "working":
            tries.pop(i, None)
            continue
        tries[i] = tries.get(i, 0) + 1
        if tries[i] >= MAX_TRIES:
            call(f"/admin/messages/{i}", "POST", {"status": "question", "reply": STUCK})
            print(f"STUCK {i}")
            tries.pop(i)
        else:
            call(f"/admin/messages/{i}", "POST", {"status": "new"})
            print(f"RETRY {i} (try {tries[i]})")
    STATE.mkdir(parents=True, exist_ok=True)
    TRIES.write_text(json.dumps(tries))


WATCH_S = 8
WAIT_S = 120


def watch():
    """Wake Claude the moment a message arrives. ask_cron.sh holds the lock, so this and the
    crontab line never handle the same message twice."""
    cron = str(pathlib.Path(__file__).with_name("ask_cron.sh"))
    print(f"watching {BASE} every {WATCH_S}s", flush=True)
    while True:
        pause = WATCH_S
        try:
            p = call("/admin/pending")
            if p.get("owner", 0) + p.get("editor", 0) > 0:
                print(time.strftime("%F %T"), f"waiting: {p}; starting ask_cron.sh", flush=True)
                subprocess.run([cron], timeout=3 * 3600)
                p = call("/admin/pending")
                if p.get("owner", 0) + p.get("editor", 0) > 0:
                    print(time.strftime("%F %T"), f"still waiting after the run: {p}; next look in {WAIT_S}s", flush=True)
                    pause = WAIT_S
        except Exception as e:      # no network, a hiccup, a run that was too long
            print(time.strftime("%F %T"), "watch:", type(e).__name__, str(e)[:200], flush=True)
            pause = 30
        time.sleep(pause)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("all", "watch", "attempts"):
        sub.add_parser(name)
    c = sub.add_parser("count"); c.add_argument("role", nargs="?", choices=("owner", "editor"))
    pe = sub.add_parser("pending"); pe.add_argument("role", choices=("owner", "editor"))
    an = sub.add_parser("answer"); an.add_argument("role", choices=("owner", "editor"))
    s = sub.add_parser("status"); s.add_argument("ids", nargs="+")
    s.add_argument("--to", choices=("new", "working", "done", "question"), required=True)
    r = sub.add_parser("reply"); r.add_argument("id")
    r.add_argument("--status", choices=("done", "question"), required=True); r.add_argument("--file", required=True)
    rl = sub.add_parser("release"); rl.add_argument("ids", nargs="*")
    lg = sub.add_parser("log"); lg.add_argument("n", nargs="?", type=int, default=60); lg.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.cmd == "watch":
        watch()
    elif a.cmd == "count":
        p = call("/admin/pending")
        print(f"COUNT={p.get(a.role, 0) if a.role else p.get('owner', 0) + p.get('editor', 0)}")
    elif a.cmd == "pending":
        print(json.dumps(pending(a.role), ensure_ascii=False, indent=2))
    elif a.cmd == "answer":
        answer(a.role)
    elif a.cmd == "all":
        print(json.dumps(load_all(), ensure_ascii=False, indent=2))
    elif a.cmd == "status":
        for i in a.ids:
            call(f"/admin/messages/{i}", "POST", {"status": a.to})
            print(f"{i} -> {a.to}")
    elif a.cmd == "reply":
        text = pathlib.Path(a.file).read_text(encoding="utf-8").strip()
        if not text:
            sys.exit("empty answer, nothing written")
        ok = call(f"/admin/messages/{a.id}", "POST", {"reply": text, "status": a.status}).get("ok")
        print(f"{a.id} answered ({a.status})" if ok else f"{a.id}: no such message")
    elif a.cmd == "release":
        release(a.ids)
    elif a.cmd == "log":
        rows = list(reversed(call(f"/admin/log?limit={a.n}")["log"]))
        if a.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return
        for r in rows:
            ua = r.get("ua") or ""
            browser = next((n for n in ("Edg", "OPR", "Firefox", "Chrome", "Safari") if n in ua), "?")
            device = "phone" if "Mobile" in ua else "desktop"
            print(f"{r['at'][:19].replace('T', ' ')}Z  {r['src']:7} {r['kind']:22} {(r.get('who') or '-'):28} "
                  f"{r.get('detail') or ''}  [{browser}, {device}]")
    elif a.cmd == "attempts":
        print(json.dumps(call("/admin/attempts")["attempts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
