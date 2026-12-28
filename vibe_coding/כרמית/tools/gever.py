"""Claude's side of the "גבר גבר" tab: reads the requests Carmit (or Ori) wrote, and writes the answers.

Goes through the Firestore REST API with Ori's gcloud token (a project owner is not bound by the rules, which let
the page only create requests). Used by tools/gever_cron.sh and by the agent it starts:

  python3 tools/gever.py count              # COUNT=<requests with status 'new'>
  python3 tools/gever.py pending            # the new requests, each with the thread it continues, as JSON;
                                            # screenshots are saved as files and their paths given instead
  python3 tools/gever.py status <id>... --to working|new
  python3 tools/gever.py reply <id> --status done|question --file answer.txt
  python3 tools/gever.py release <id>...    # after a run: what is still 'working' goes back to 'new' for the next
                                            # hour; after MAX_TRIES runs it gets an answer that Ori will look at it

What only Ori can do (a file outside the project, a decision) is asked here, on his desktop, and nowhere else:
  python3 tools/gever.py ask-ori "<what he has to do>"   # asks him now; reminded once a day until it is closed
  python3 tools/gever.py for-ori                         # what is still open
  python3 tools/gever.py ori-done <number>...            # closes it
  python3 tools/gever.py remind                          # the daily reminder (gever_cron.sh, every hour)
"""
import argparse
import base64
import json
import os
import pathlib
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone

PROJECT = "carmit-riddles"
GCLOUD = pathlib.Path.home() / "google-cloud-sdk/bin/gcloud"
DOCS = f"https://firestore.googleapis.com/v1/projects/{PROJECT}/databases/(default)/documents"
SHOTS = pathlib.Path.home() / ".cache/carmit_gever/shots"
STATUSES = ("new", "working", "done", "question")
TRIES = pathlib.Path.home() / ".cache/carmit_gever/tries.json"
MAX_TRIES = 2
FOR_ORI = pathlib.Path.home() / ".cache/carmit_gever/for_ori.json"
REMIND_HOURS = range(9, 22)   # not in the middle of the night
STUCK = ("לא הצלחתי לסיים את זה לבד, גם אחרי שני ניסיונות. העברתי את הבקשה לאורי, והוא יבדוק מה קרה. "
         "אם רוצים לנסות שוב, אפשר לכתוב אותה מחדש, אולי במילים אחרות.")


def headers():
    token = subprocess.check_output(
        [str(GCLOUD), "auth", "print-access-token", "--account=orimosenzon@gmail.com"], text=True).strip()
    return {"Authorization": f"Bearer {token}", "x-goog-user-project": PROJECT, "Content-Type": "application/json"}


def call(url, method="GET", body=None):
    req = urllib.request.Request(url, method=method, headers=headers(),
                                 data=json.dumps(body).encode() if body is not None else None)
    return json.loads(urllib.request.urlopen(req).read() or b"{}")


def plain(v):
    if "stringValue" in v: return v["stringValue"]
    if "timestampValue" in v: return v["timestampValue"]
    if "integerValue" in v: return int(v["integerValue"])
    if "booleanValue" in v: return v["booleanValue"]
    if "nullValue" in v: return None
    return v


def load_all():
    out, token = [], ""
    while True:
        page = call(f"{DOCS}/gever?pageSize=300" + (f"&pageToken={token}" if token else ""))
        for d in page.get("documents", []):
            g = {k: plain(v) for k, v in d.get("fields", {}).items()}
            g["id"] = d["name"].rsplit("/", 1)[1]
            out.append(g)
        token = page.get("nextPageToken")
        if not token:
            return sorted(out, key=lambda g: g.get("created") or "")


def shot(g):
    """A screenshot as a file Claude can look at (the data URL itself would only fill the prompt)."""
    data = g.pop("image", "") or ""
    if not data.startswith("data:image/"):
        return
    SHOTS.mkdir(parents=True, exist_ok=True)
    ext = data[len("data:image/"):data.index(";")].replace("jpeg", "jpg")
    path = SHOTS / f"{g['id']}.{ext}"
    path.write_bytes(base64.b64decode(data.split(",", 1)[1]))
    g["screenshot"] = str(path)


def pending():
    all_ = load_all()
    by_id = {g["id"]: g for g in all_}
    out = []
    for g in all_:
        if g.get("status") != "new":
            continue
        thread, cur, seen = [], g, set()
        while cur.get("followUp") in by_id and cur["id"] not in seen:   # the earlier requests it continues
            seen.add(cur["id"])
            cur = by_id[cur["followUp"]]
            thread.insert(0, {k: cur.get(k) for k in ("id", "by", "text", "created", "status", "reply")})
        item = dict(g)
        shot(item)
        item["continues"] = thread
        out.append(item)
    return out


def patch(doc_id, fields):
    mask = "&".join(f"updateMask.fieldPaths={k}" for k in fields)
    body = {"fields": {k: ({"timestampValue": v} if k == "replied" else {"stringValue": v}) for k, v in fields.items()}}
    # currentDocument.exists: a request Carmit withdrew in the meantime is not brought back as a shell.
    call(f"{DOCS}/gever/{doc_id}?{mask}&currentDocument.exists=true", "PATCH", body)


def desktop(text):
    """A notification that stays on Ori's screen until he closes it. True only if the desktop accepted it."""
    # Neither cron nor the agent it starts has the address of the desktop session.
    env = {**os.environ}
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{os.getuid()}/bus")
    try:
        return subprocess.run(["notify-send", "-u", "critical", "-a", "כרמית", "--", "גבר גבר: מחכה לך", text],
                              env=env, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def open_items():
    return json.loads(FOR_ORI.read_text(encoding="utf-8")) if FOR_ORI.exists() else []


def save_items(items):
    FOR_ORI.parent.mkdir(parents=True, exist_ok=True)
    FOR_ORI.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")


def ask_ori(text):
    items = open_items()
    item = next((i for i in items if i["text"] == text), None)
    if not item:
        item = {"n": max([i["n"] for i in items], default=0) + 1, "text": text,
                "asked": datetime.now().strftime("%Y-%m-%d"), "shown": ""}
        items.append(item)
    if desktop(text):
        item["shown"] = datetime.now().strftime("%Y-%m-%d")
        print(f"ASKED {item['n']}: shown on Ori's desktop")
    else:
        print(f"NOT SHOWN {item['n']}: saved, will be tried again every hour. Ori has not been asked yet")
    save_items(items)


def remind():
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    items = open_items()
    due = [i for i in items if i["shown"] != today]
    if not due or now.hour not in REMIND_HOURS:
        return
    if desktop("\n".join(f"{i['n']}. {i['text']} (מ-{i['asked']})" for i in due)):
        for i in due:
            i["shown"] = today
        save_items(items)
        print(f"{now:%F %T} reminded Ori of {len(due)}")
    else:
        print(f"{now:%F %T} could not show Ori {len(due)} open items")


def release(ids):
    tries = json.loads(TRIES.read_text()) if TRIES.exists() else {}
    all_ = {g["id"]: g for g in load_all()}
    status = {i: g.get("status") for i, g in all_.items()}
    for i in ids:
        if status.get(i) != "working":
            tries.pop(i, None)
            continue
        tries[i] = tries.get(i, 0) + 1
        if tries[i] >= MAX_TRIES:
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            patch(i, {"reply": STUCK, "status": "question", "replied": now})
            print(f"STUCK {i}")
            ask_ori(f"בקשה שלא הצלחתי לבצע פעמיים, לבדוק בלוג: {(all_[i].get('text') or '')[:120]}")
            tries.pop(i)
        else:
            patch(i, {"status": "new"})
            print(f"RETRY {i} (try {tries[i]})")
    TRIES.parent.mkdir(parents=True, exist_ok=True)
    TRIES.write_text(json.dumps(tries))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count")
    sub.add_parser("pending")
    s = sub.add_parser("status"); s.add_argument("ids", nargs="+"); s.add_argument("--to", choices=STATUSES, required=True)
    r = sub.add_parser("reply"); r.add_argument("id"); r.add_argument("--status", choices=("done", "question"), required=True)
    r.add_argument("--file", required=True)
    rl = sub.add_parser("release"); rl.add_argument("ids", nargs="*")
    o = sub.add_parser("ask-ori"); o.add_argument("text")
    sub.add_parser("for-ori")
    od = sub.add_parser("ori-done"); od.add_argument("numbers", nargs="+", type=int)
    sub.add_parser("remind")
    a = ap.parse_args()

    if a.cmd == "count":
        print(f"COUNT={sum(1 for g in load_all() if g.get('status') == 'new')}")
    elif a.cmd == "pending":
        print(json.dumps(pending(), ensure_ascii=False, indent=2))
    elif a.cmd == "status":
        for i in a.ids:
            patch(i, {"status": a.to})
            print(f"{i} -> {a.to}")
    elif a.cmd == "reply":
        text = pathlib.Path(a.file).read_text(encoding="utf-8").strip()
        if not text:
            sys.exit("empty answer, nothing written")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        patch(a.id, {"reply": text, "status": a.status, "replied": now})
        print(f"{a.id} answered ({a.status})")
    elif a.cmd == "release":
        release(a.ids)
    elif a.cmd == "ask-ori":
        ask_ori(a.text.strip() or sys.exit("empty, nothing asked"))
    elif a.cmd == "for-ori":
        for i in open_items():
            print(f"{i['n']}. {i['text']} (מ-{i['asked']}, הוצג לאחרונה: {i['shown'] or 'עוד לא'})")
    elif a.cmd == "ori-done":
        save_items([i for i in open_items() if i["n"] not in a.numbers])
        print(f"open: {len(open_items())}")
    elif a.cmd == "remind":
        remind()


if __name__ == "__main__":
    main()
