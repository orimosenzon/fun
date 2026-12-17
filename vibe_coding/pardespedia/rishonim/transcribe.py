#!/usr/bin/env python3
"""Transcribe every audio and video record of the Beit Harishonim catalog.

    python3 rishonim/transcribe.py            everything not done yet (resumable)
    python3 rishonim/transcribe.py --status   what is done, what is left
    python3 rishonim/transcribe.py 186 190    only these records

Runs for many hours, so start it as a service that outlives the session:
    systemd-run --user --unit=rishonim-transcribe --collect -p WorkingDirectory=$PWD \\
      -p Restart=on-failure -p RestartSec=120 -E PATH="$PATH" -E LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \\
      bash -c 'exec python3 -u rishonim/transcribe.py >> ~/.cache/pardespedia_rishonim/audio/run.log 2>&1'

One file at a time: download, transcribe with ivrit-ai's Hebrew Whisper on the
GPU, write the text, delete the audio. Output, outside the public repo:
~/.cache/pardespedia_rishonim/audio/<item>/<fileId>_<name>.txt with [h:mm:ss]
stamps, and index.json with each record's title, description and durations.
The recordings are private people talking: transcripts are a source to read and
cite (item, file, minute), never something to upload whole.
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import archive  # noqa: E402

OUT = os.path.expanduser("~/.cache/pardespedia_rishonim/audio")
INDEX = os.path.join(OUT, "index.json")
TYPES = ("אודיו", "וידאו")
MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"
CHUNK = 900
SKIP = {213}        # Gideon Hazanov: done 9/12/2026, in ../hazanov_213


def eq(name, val):
    return {"operand": "=", "operandAfter": "AND", "propertyName": name, "propertyValue": val,
            "uniqueId": "x", "filterCode": f"{name}~{val}", "propertyDisplayName": "", "propertyDisplayValue": val}


def records():
    for typ in TYPES:
        skip = 0
        while True:
            s = {"FilterExpressions": {"filterExpressions": [eq("isItemAndFiles", "תיק ופריט"), eq("type", typ)]},
                 "PagingExpression": {"PageNo": skip // 50, "PageSize": 50, "Skip": skip, "Take": 50},
                 "SortExpressions": {"sortExpressions": []}, "SearchType": "3"}
            r = archive.call("getList", {"settings": s, "searchType": "3", "entityName": "EntityLangView"})
            for e in r["returnObject"]:
                m = re.search(r"(\d+)-A", json.dumps([e.get(k) for k in ("id", "safeId", "entityId")]))
                if m:
                    yield int(m.group(1)), typ, e
            skip += 50
            if skip >= r["total"] or not r["returnObject"]:
                break


def load():
    return json.load(open(INDEX, encoding="utf-8")) if os.path.exists(INDEX) else {}


def save(ix):
    tmp = INDEX + ".tmp"
    with open(tmp, "w", encoding="utf-8") as h:
        json.dump(ix, h, ensure_ascii=False, indent=1)
    os.replace(tmp, INDEX)


def build_index(ix):
    for n, typ, e in records():
        if str(n) not in ix:
            ix[str(n)] = {"type": typ, "title": e.get("title"), "desc": e.get("description"), "files": None}
    save(ix)
    for n, x in ix.items():
        if x["files"] is None:
            try:
                x["files"] = [{"id": f["fileId"], "name": f["fileName"], "size": f.get("fileSize") or 0}
                              for f in archive.files(int(n)) or [] if f.get("mediaType") in ("AUDIO", "VIDEO")]
                save(ix)
            except Exception as ex:
                print("files failed, next run retries:", n, repr(ex)[:100], flush=True)


def stamp(t):
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def chunks(path, dur):
    """15-minute pieces, as 16 kHz mono wav: a whole 90-minute tape in memory got the
    process killed by systemd-oomd (10/12/2026)."""
    part = path + ".part.wav"
    try:
        for start in range(0, int(dur) + 1, CHUNK):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(CHUNK), "-i", path,
                            "-vn", "-ac", "1", "-ar", "16000", part], check=True)
            if os.path.getsize(part) > 32000:        # more than a second of sound
                yield start, part
    finally:
        if os.path.exists(part):
            os.remove(part)


def main():
    os.makedirs(OUT, exist_ok=True)
    ix = load()
    args = [a for a in sys.argv[1:] if a.isdigit()]
    if "--status" not in sys.argv:
        build_index(ix)
    jobs = [(n, x, f) for n, x in ix.items() for f in x["files"] or []
            if int(n) not in SKIP and (not args or n in args)]
    left = [j for j in jobs if "sec" not in j[2]]
    done = sum(f.get("sec", 0) for _, _, f in jobs)
    print(f"{len(ix)} records, {len(jobs)} files, {len(jobs) - len(left)} done ({done / 3600:.1f} h), "
          f"{len(left)} left ({sum(f['size'] for _, _, f in left) / 1e6:.0f} MB)", flush=True)
    if "--status" in sys.argv or not left:
        return
    from faster_whisper import WhisperModel
    model = WhisperModel(MODEL, device="cuda", compute_type="int8")
    for n, x, f in left:
        d = os.path.join(OUT, n)
        os.makedirs(d, exist_ok=True)
        num = re.search(r"(\d+)-A", f["id"]).group(1)
        audio = os.path.join(d, num + os.path.splitext(f["name"])[1][:6])
        txt = os.path.join(d, num + "_" + re.sub(r"[^\w\-]+", "_", os.path.splitext(f["name"])[0])[:60] + ".txt")
        try:
            t = time.time()
            with open(audio, "wb") as h:
                h.write(archive.download(int(n), f["id"]))
            t1 = time.time()
            dur = duration(audio)
            with open(txt + ".part", "w", encoding="utf-8") as h:
                h.write(f"# פריט {n}: {x['title']} | {f['name']}\n# {x['desc'] or ''}\n")
                for start, part in chunks(audio, dur):
                    for s in model.transcribe(part, language="he", beam_size=5, vad_filter=True)[0]:
                        h.write(f"[{stamp(start + s.start)}] {s.text.strip()}\n")
            os.replace(txt + ".part", txt)
            f["sec"], f["txt"] = round(dur), os.path.relpath(txt, OUT)
            f.pop("error", None)
            print(f"{n} {f['name']}: {dur / 60:.0f} min, dl {t1 - t:.0f}s, tr {time.time() - t1:.0f}s", flush=True)
        except Exception as ex:
            f["error"] = repr(ex)[:200]
            print("FAILED", n, f["name"], f["error"], flush=True)
        finally:
            if os.path.exists(audio):
                os.remove(audio)
            save(ix)


if __name__ == "__main__":
    main()
