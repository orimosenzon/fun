#!/usr/bin/env python3
"""Build web/data/buildings.json, planned.json and demolish.json: the houses that stand
in the moshava, and the ones the plans mean to put there.

Ori, 23/12/2026: two new layers, "מבנים קיימים" and "מבנים מתוכננים", from
whatever can be found on the web, most likely the local planning committee's
site; and the existing buildings drawn on the street map (not the satellite,
not the model) so that it is easier to find your way on it.

What stands: the buildings
--------------------------
The committee's GIS (mg1.gis-net.co.il, project 550 - see build_landuse.py) has
a layer "מבנים" and a 2014 survey ("מבנים 2014", "מבנה בבניה"). On 23/12/2026
neither answered: the site opens with "חלק מהשכבות לא זמינות כרגע בשל המצב
הבטחוני", and with the layer switched on in a real browser a tap still returns
only roads, lots and parcels. The houses on its map are part of the background
picture, not features.

So the footprints come from what pardes3d already gathered for the model
(`pardes3d/pipeline/export_web.py`, and web/data/model3d/buildings.json here):
OpenStreetMap where it has the building, Microsoft's footprints where it has
not, 14 thousand in all, each with a height calibrated against GHSL and
GlobalBuildingAtlas. This file only unpacks that and adds what a map wants to
say about a house: an estimated number of floors, the footprint's area, and the
designation of the lot it stands on (landuse.json).

What is planned
---------------
No public source lists "buildings to be built" - the committee's permit search
is behind reCAPTCHA (transparency/memory/project-knowledge.md). What the plans
do publish is the planning administration's register (Xplan), whose entity
layers carry what a תשריט draws besides the designations:

    layer 2, lines      "קו בנין"            the line a building may not cross
    layer 3, polygons   "מבנה מוצע"          a building the plan proposes
                        "מבנה להריסה"        a building the plan says goes

Counted over the moshava on 23/12/2026: 6 proposed buildings, ~720 to be
demolished, ~1,300 building lines, of which about 300 belong to plans that are
still in process. A building line of an approved plan from 2012 says nothing
new - the house is long built - so only the lines of plans still in process
come in: those are the envelopes of buildings that do not exist yet.

The fourth kind is ours, and is the one that covers the whole town: a lot the
plans designate for building (housing, public buildings, commerce, industry,
employment, mixed) on which no footprint stands. Those are where the next
houses will go. Caveat, said in the layer too: the footprints are a few years
old in places, so a house finished last year can leave its lot "empty".

    python3 build_buildings.py            # Xplan from the cache if there is one
    python3 build_buildings.py --refresh  # ask Xplan again

Output: web/data/buildings.json (existing), web/data/planned.json and
web/data/demolish.json (the houses a plan says go, a layer of their own since
24/12/2026: "what will disappear" is a different question from "what will be
built", and 289 red outlines were lost among 700 green lots).
"""

import argparse
import json
import os
import sys
import time

from pyproj import Transformer
from shapely.geometry import LineString, Polygon, mapping, shape
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree

import build_public as bp

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "web", "data", "model3d", "buildings.json")
LANDUSE = os.path.join(HERE, "web", "data", "landuse.json")
OUT_EXISTING = os.path.join(HERE, "web", "data", "buildings.json")
OUT_PLANNED = os.path.join(HERE, "web", "data", "planned.json")
OUT_DEMOLISH = os.path.join(HERE, "web", "data", "demolish.json")
CACHE = os.path.join(HERE, ".cache", "buildings")
TOWER_FLOORS = 6          # and up: a newer building on the site, see "gone" below
# Plans whose demolitions all happened, by local knowledge (24/12/2026).
# Tabori (ש/1327/א): only the factory's office building is left, now a cafe;
# the plan's small outlines sit on the new complex.
ALREADY_RAZED = {"353-0078717"}

ENVELOPE = "34.93,32.44,35.02,32.51"        # wider than the town; cut to it below
TO_ITM = Transformer.from_crs(4326, 2039, always_xy=True).transform

APPROVED = bp.APPROVED
# Designations a building is meant to stand on (landuse.json `k`). Not the
# farmland, not the משקי עזר - most of those are orchards with a house at one
# end, and an empty one is not a building site waiting.
BUILD_KINDS = {
    "res_a": "מגורים", "res_b": "מגורים", "res_c": "מגורים", "res": "מגורים",
    "mixed": "מגורים ועסקים", "public": "מבני ציבור", "trade": "מסחר",
    "work": "תעסוקה", "industry": "תעשייה ומלאכה",
}
MIN_LOT = 250          # m²; smaller cells are slivers of the compilation
MAX_LOT = 40000        # m²; a whole field designated housing is a plan, not a lot
EMPTY_COVER = 0.03     # below this share of the lot under footprints, it is empty
FLOOR_M = 3.2          # storey height for the floor estimate


def rnd(geom, digits=6):
    def r(coords):
        return [[round(x, digits), round(y, digits)] for x, y in coords]
    g = mapping(geom)
    if g["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": [r(ring) for ring in g["coordinates"]]}
    if g["type"] == "MultiPolygon":
        return {"type": "MultiPolygon",
                "coordinates": [[r(ring) for ring in poly] for poly in g["coordinates"]]}
    if g["type"] == "LineString":
        return {"type": "LineString", "coordinates": r(g["coordinates"])}
    if g["type"] == "MultiLineString":
        return {"type": "MultiLineString", "coordinates": [r(line) for line in g["coordinates"]]}
    raise ValueError(g["type"])


# ---------------------------------------------------------------- what stands

def footprints():
    with open(MODEL, encoding="utf-8") as handle:
        doc = json.load(handle)
    ox, oy = doc["origin"]
    q = doc["q"]
    out = []
    for row in doc["rows"]:
        x = y = 0
        ring = []
        for i in range(3, len(row) - 1, 2):
            x += row[i]
            y += row[i + 1]
            ring.append((ox + x / q, oy + y / q))
        if len(ring) < 3:
            continue
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        out.append((poly, float(row[0])))
    return out, doc.get("attribution", "")


def floors(height):
    return max(1, round(height / FLOOR_M))


# ---------------------------------------------------------------- the register

def xplan(layer, where, name):
    """Entities of one Xplan layer around the moshava, paged, through the cache."""
    path = os.path.join(CACHE, f"{name}.json")
    if os.path.exists(path) and not ARGS.refresh:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    out, offset = [], 0
    while True:
        doc = bp.post(f"{bp.XPLAN}/{layer}/query", {
            "geometry": ENVELOPE, "geometryType": "esriGeometryEnvelope",
            "inSR": "4326", "spatialRel": "esriSpatialRelIntersects",
            "where": where,
            "outFields": "mavat_name,pl_number,pl_name,station_desc,mp_id",
            "returnGeometry": "true", "outSR": "4326",
            "orderByFields": "objectid",
            "resultOffset": str(offset), "resultRecordCount": str(bp.PAGE),
            "f": "json",
        })
        if "error" in doc:
            raise SystemExit(f"שגיאה מ-Xplan: {doc['error']}")
        got = doc.get("features", [])
        out += got
        print(f"  {name}: {len(out)}")
        if len(got) < bp.PAGE or not doc.get("exceededTransferLimit"):
            break
        offset += bp.PAGE
        time.sleep(1)
    bp.save_json(path, out)
    return out


def plan_urls(numbers):
    """pl_number -> the plan's page, off the blue lines (layer 1)."""
    path = os.path.join(CACHE, "plans.json")
    have = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            have = json.load(handle)
    want = sorted(n for n in numbers if n not in have)
    for i in range(0, len(want), 40):
        chunk = want[i:i + 40]
        inlist = ",".join("'" + n.replace("'", "''") + "'" for n in chunk)
        doc = bp.post(f"{bp.XPLAN}/1/query", {
            "where": f"pl_number in ({inlist})",
            "outFields": "pl_number,pl_url,station_desc,pl_date_8",
            "returnGeometry": "false", "f": "json"})
        for f in doc.get("features", []):
            at = f["attributes"]
            have[at["pl_number"]] = {"url": at.get("pl_url") or "",
                                     "status": at.get("station_desc") or ""}
        for n in chunk:
            have.setdefault(n, {"url": "", "status": ""})
        time.sleep(1)
    bp.save_json(path, have)
    return have


def esri_shape(geom):
    if "rings" in geom:
        polys = [Polygon(r) for r in geom["rings"] if len(r) >= 4]
        polys = [p if p.is_valid else p.buffer(0) for p in polys]
        return unary_union(polys) if polys else None
    if "paths" in geom:
        lines = [LineString(p) for p in geom["paths"] if len(p) >= 2]
        return unary_union(lines) if lines else None
    return None


# ---------------------------------------------------------------- build

def build():
    houses, attribution = footprints()
    print(f"  {len(houses)} טביעות רגל של בניינים")

    with open(LANDUSE, encoding="utf-8") as handle:
        lu = json.load(handle)["features"]
    cells = [(shape(f["geometry"]), f["properties"]) for f in lu]
    cells = [(g if g.is_valid else g.buffer(0), p) for g, p in cells]
    town = unary_union([g for g, _ in cells]).buffer(0)
    cell_tree = STRtree([g for g, _ in cells])

    # ---- existing
    house_tree = STRtree([h for h, _ in houses])
    existing = []
    for i, (poly, h) in enumerate(houses):
        c = poly.representative_point()
        if not town.contains(c):
            continue
        use = ""
        for j in cell_tree.query(c):
            g, p = cells[j]
            if g.contains(c):
                use = p.get("u", "")
                break
        area = transform(TO_ITM, poly).area
        existing.append({
            "type": "Feature", "id": len(existing) + 1,
            "properties": {"h": round(h, 1), "f": floors(h), "a": round(area), "u": use},
            "geometry": rnd(poly)})
    print(f"  {len(existing)} בניינים בתחום המושבה")

    # ---- planned: empty building lots
    planned = []
    lots = 0
    for g, p in cells:
        kind = BUILD_KINDS.get(p.get("k"))
        if not kind:
            continue
        itm = transform(TO_ITM, g)
        if not (MIN_LOT <= itm.area <= MAX_LOT):
            continue
        lots += 1
        covered = 0.0
        for j in house_tree.query(g):
            hp = houses[j][0]
            if hp.intersects(g):
                covered += transform(TO_ITM, hp.intersection(g)).area
        if covered / itm.area >= EMPTY_COVER:
            continue
        planned.append({
            "type": "Feature", "id": len(planned) + 1,
            "properties": {"k": "lot", "use": p.get("u", ""), "g": kind,
                           "t": p.get("t", ""), "l": p.get("l", ""),
                           "a": round(itm.area)},
            "geometry": rnd(g)})
    n_lots = len(planned)
    print(f"  {n_lots} מגרשי בנייה ריקים מתוך {lots}")

    # ---- planned: the register's entities
    os.makedirs(CACHE, exist_ok=True)
    proposed = xplan(3, "mavat_name in ('מבנה מוצע','מבנה להריסה')", "polygons")
    lines = xplan(2, f"mavat_name like 'קו בנין%' and station_desc <> '{APPROVED}'", "lines")
    urls = plan_urls({f["attributes"]["pl_number"] for f in proposed + lines})

    def add(feature, kind):
        at = feature["attributes"]
        geom = esri_shape(feature.get("geometry") or {})
        if geom is None or geom.is_empty:
            return
        probe = geom.representative_point() if geom.geom_type.endswith("Polygon") else geom.interpolate(0.5, normalized=True)
        if not town.contains(probe):
            return
        # A building the plan says goes is news only while it stands. Most of
        # the approved ones are long gone, and their outlines over an empty lot
        # would read as houses that are there.
        #
        # A tower does not count as the house standing. On 24/12/2026 a new
        # apartment block showed as marked: the outline was the old Tabori factory
        # (ש/1327/א), razed long ago, and the 12- and 13-floor blocks built on
        # its ground covered enough of it to pass. A building a plan marks for
        # demolition is an old shed, house or hangar, not a new tower, so a
        # footprint of TOWER_FLOORS or more is somebody's newer building on the
        # site. Over the moshava this drops that outline and one 1 m² sliver.
        if kind == "gone" and at.get("pl_number") in ALREADY_RAZED:
            return
        if kind == "gone":
            standing = sum(transform(TO_ITM, houses[j][0].intersection(geom)).area
                           for j in house_tree.query(geom)
                           if houses[j][0].intersects(geom)
                           and floors(houses[j][1]) < TOWER_FLOORS)
            if standing < 0.3 * transform(TO_ITM, geom).area:
                return
        number = at.get("pl_number") or ""
        status = at.get("station_desc") or ""
        planned.append({
            "type": "Feature", "id": len(planned) + 1,
            "properties": {"k": kind, "t": number, "n": at.get("pl_name") or "",
                           "s": status, "ok": status == APPROVED,
                           "url": (urls.get(number) or {}).get("url", "")},
            "geometry": rnd(geom)})

    for f in proposed:
        add(f, "new" if f["attributes"]["mavat_name"] == "מבנה מוצע" else "gone")
    for f in lines:
        add(f, "line")
    counts = {}
    for f in planned:
        counts[f["properties"]["k"]] = counts.get(f["properties"]["k"], 0) + 1
    print(f"  מתוכננים: {counts}")

    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    bp.save_json(OUT_EXISTING, {
        "type": "FeatureCollection", "version": 1, "updated": stamp,
        "area": "פרדס חנה - כרכור", "attribution": attribution,
        "features": existing})
    gone = [f for f in planned if f["properties"]["k"] == "gone"]
    rest = [f for f in planned if f["properties"]["k"] != "gone"]
    bp.save_json(OUT_PLANNED, {
        "type": "FeatureCollection", "version": 1, "updated": stamp,
        "area": "פרדס חנה - כרכור",
        "counts": {k: n for k, n in counts.items() if k != "gone"},
        "sources": ["https://ags.iplan.gov.il/xplan/",
                    "https://mg1.gis-net.co.il/PardesHanaKarkurGis/"],
        "features": rest})
    bp.save_json(OUT_DEMOLISH, {
        "type": "FeatureCollection", "version": 1, "updated": stamp,
        "area": "פרדס חנה - כרכור",
        "counts": {"approved": sum(f["properties"]["ok"] for f in gone),
                   "in_process": sum(not f["properties"]["ok"] for f in gone)},
        "sources": ["https://ags.iplan.gov.il/xplan/"],
        "features": gone})
    for path in (OUT_EXISTING, OUT_PLANNED, OUT_DEMOLISH):
        compact(path)
        print(f"  {os.path.relpath(path, HERE)}: {os.path.getsize(path) // 1024}KB")


def compact(path):
    """One feature a line: readable in a diff, without indent's megabytes."""
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    feats = doc.pop("features")
    head = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))[:-1]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(head + ',"features":[\n')
        handle.write(",\n".join(json.dumps(f, ensure_ascii=False, separators=(",", ":"))
                                for f in feats))
        handle.write("\n]}\n")


def main():
    global ARGS
    ap = argparse.ArgumentParser(description="בניית שכבות המבנים הקיימים והמתוכננים")
    ap.add_argument("--refresh", action="store_true", help="לשאול את Xplan מחדש")
    ARGS = ap.parse_args()
    build()


ARGS = None

if __name__ == "__main__":
    sys.exit(main())
