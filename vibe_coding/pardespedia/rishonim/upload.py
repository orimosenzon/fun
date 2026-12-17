#!/usr/bin/env python3
"""Upload one file of a Beit Harishonim catalog record to Pardespedia.

    python3 rishonim/upload.py <item> "<wiki file name>.jpg" "<description>" [--file N] [--no-trim] [--crop L,T,R,B] [--dry-run]

Beit Harishonim said (December 2026, in writing to Ori) they have no objection
to publication: the scanned archive is open to the public. They asked to know
about everything published, so every upload carries {{קובץ מארכיון בית הראשונים}},
which puts it in קטגוריה:תמונות מארכיון בית הראשונים, and report.py lists them
on the page "ארכיון בית הראשונים בפרדספדיה".

The scan is trimmed of the white scanner bed around a small card or photo
(--no-trim to keep it), and scaled to at most 1400 px on the long side: enough
to read a document, not the archive's full master.
"""
import argparse
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import archive                                  # noqa: E402
from wiki_client import WikiClient, API_URL      # noqa: E402

MAX_SIDE = 1400


def trim(im):
    """Cut the white scanner bed around a card or photo.

    By share, not by bounding box: handwritten archive numbers and punch
    holes in the margins would stretch a plain bounding box over the whole
    page (item 3309, an invitation card in the top corner of an A4 scan).
    Rows where at least 30% of the pixels are not white, then, within them,
    columns where at least 30% are not white."""
    import numpy as np
    a = np.asarray(im.convert("RGB")).min(axis=2) < 225   # cream paper has little blue
    rows = np.where(a.mean(axis=1) > 0.3)[0]
    if len(rows) == 0:
        return im
    sub = a[rows[0]:rows[-1] + 1]
    cols = np.where(sub.mean(axis=0) > 0.3)[0]
    if len(cols) == 0:
        return im
    box = (cols[0], rows[0], cols[-1] + 1, rows[-1] + 1)
    w, h = im.size
    # a document that fills the page needs no trim; keep a sliver of margin
    if (box[2] - box[0]) * (box[3] - box[1]) > 0.85 * w * h:
        return im
    pad = int(0.01 * max(w, h))
    return im.crop((max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad)))


def prepare(data, do_trim=True, crop=None):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if crop:      # one clipping out of a page of several: fractions of width and height
        w, h = im.size
        l, t, r, b = crop
        im = im.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
    elif do_trim:
        im = trim(im)
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=87)
    return out.getvalue(), im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("item", type=int)
    ap.add_argument("filename")
    ap.add_argument("description")
    ap.add_argument("--file", type=int, default=1, help="which file of the record, from 1")
    ap.add_argument("--no-trim", action="store_true")
    ap.add_argument("--crop", help="left,top,right,bottom as fractions, e.g. 0.2,0.25,0.8,0.6")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    e = archive.entity(a.item)
    fs = [f for f in archive.files(a.item) if f.get("mediaType") == "IMAGE"]
    if len(fs) < a.file:
        sys.exit(f"record {a.item} has {len(fs)} image file(s)")
    f = fs[a.file - 1]
    data, size = prepare(archive.download(a.item, f["fileId"]), not a.no_trim,
                         [float(x) for x in a.crop.split(",")] if a.crop else None)
    date = (e.get("date") or "").strip()
    text = ("{{קובץ מארכיון בית הראשונים\n"
            f"|פריט={a.item}\n|כותרת={(e.get('title') or '').strip()}\n|תאריך={date}\n"
            f"|סימול={(e.get('code') or '').strip()}\n|חטיבה={(e.get('fondName') or '').strip()}\n"
            f"|תיאור={a.description}\n}}}}\n")
    print(f"{a.filename}: item {a.item} file {a.file}/{len(fs)}, {size[0]}x{size[1]}, {len(data)//1024} KB")
    if a.dry_run:
        path = os.path.join("/tmp", f"rishonim_{a.item}.jpg")
        open(path, "wb").write(data)
        print("dry run, saved", path)
        print(text)
        return
    c = WikiClient().login()
    r = c.session.get(API_URL, params={"action": "query", "titles": "קובץ:" + a.filename, "format": "json"}).json()
    if "missing" not in next(iter(r["query"]["pages"].values())):
        sys.exit("file exists already: " + a.filename)
    up = c.session.post(API_URL, data={
        "action": "upload", "filename": a.filename, "text": text, "ignorewarnings": "1",
        "comment": f"מארכיון בית הראשונים, פריט {a.item} (בוטי)", "token": c._csrf_token(), "format": "json",
    }, files={"file": (a.filename, io.BytesIO(data), "image/jpeg")}).json()
    print(up.get("upload", {}).get("result"), up.get("error", ""))


if __name__ == "__main__":
    main()
