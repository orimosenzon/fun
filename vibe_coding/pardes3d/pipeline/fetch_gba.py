"""גובה לכל בניין: GlobalBuildingAtlas של האוניברסיטה הטכנית של מינכן.

הגבהים נאמדו מתמונות לוויין (Planet). הרישיון של הגבהים: CC BY-NC 4.0, כלומר
עם קרדיט ולא לשימוש מסחרי. לכן זו שכבה נפרדת: מוחקים את data/raw/gba, מריצים
make web, והמודל חוזר לניחוש לפי GHSL.

הקבצים הם אריחים של 5 מעלות (כ-5GB ביחד), והמושבה יושבת על הגבול ביניהם, קו
אורך 35. לא שומרים אותם: קוראים בזרימה ומשאירים רק מה שבתוך BBOX.
(הפרויקט מבקש לא לשאוב משרת ה-WFS שלו אלא מהקבצים שב-HuggingFace.)

פלט: data/raw/gba/heights.json, רשימה של [גובה, שונות, [[lon, lat], ...]]
"""
import json
import math
import re
import urllib.request

from fetch_osm import BBOX, ROOT

OUT = ROOT / "data" / "raw" / "gba" / "heights.json"
HF = "https://huggingface.co/datasets/zhu-xlab"
TILES = ["e030_n35_e035_n30", "e035_n35_e040_n30"]
R = 6378137.0
FIRST = re.compile(rb'"coordinates": \[[\[ ]+([-\d.]+), ([-\d.]+)')
ROW = re.compile(rb'"([^"]+)": \{"height": ([^,]+), "var": ([^}]+)\}')


def inv(x, y):
    return (round(math.degrees(x / R), 7),
            round(math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2), 7))


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120)


def footprints(tile):
    s, w, n, e = BBOX
    out = {}
    with get(f"{HF}/GBA.ODbLPolygon/resolve/main/africa/{tile}.geojson") as f:
        for line in f:
            m = FIRST.search(line)
            if not m:
                continue
            lon, lat = inv(float(m[1]), float(m[2]))
            if not (w <= lon <= e and s <= lat <= n):
                continue
            o = json.loads(line.strip().rstrip(b","))
            p, g = o["properties"], o["geometry"]
            ring = g["coordinates"][0] if g["type"] == "Polygon" else g["coordinates"][0][0]
            out[f"{p['source']}{p['id']}{p['region']}"] = [inv(*c[:2]) for c in ring]
    return out


def heights(tile, ids):
    out, buf = {}, b""
    with get(f"{HF}/GBA.LoD1/resolve/main/LoD1/africa/{tile}.json") as f:
        while chunk := f.read(1 << 23):
            buf += chunk
            end = 0
            for m in ROW.finditer(buf):
                end = m.end()
                k = m[1].decode()
                if k in ids and m[2] != b"null":
                    out[k] = (round(float(m[2]), 2), round(float(m[3]), 2) if m[3] != b"null" else None)
            buf = buf[end:]
    return out


def main():
    rows = []
    for tile in TILES:
        fp = footprints(tile)
        hs = heights(tile, fp)
        print(f"{tile}: {len(fp)} בניינים, {len(hs)} עם גובה", flush=True)
        rows += [[*hs[k], fp[k]] for k in hs]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, separators=(",", ":")))
    print(f"{OUT}: {len(rows)}")


if __name__ == "__main__":
    main()
