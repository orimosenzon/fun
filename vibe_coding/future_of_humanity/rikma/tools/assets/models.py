#!/usr/bin/env python3
"""מוריד מודלים סרוקים מ-Poly Haven (CC0) בשביל impostors.py: /usr/bin/python3 tools/assets/models.py תיקייה [מודל ...]
בלי שמות מוריד את כל מה שהאטלס צריך. הפלט: תיקייה/m/<מודל>/"""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ALL = ['tree_small_02', 'jacaranda_tree', 'island_tree_01', 'fir_sapling_medium', 'rock_moss_set_01', 'rock_moss_set_02', 'namaqualand_boulder_02', 'boulder_01', 'shrub_02', 'fern_02', 'grass_medium_01', 'grass_medium_02']
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'rikma-build'}), timeout=600).read()
for m in sys.argv[2:] or ALL:
    g = json.loads(get('https://api.polyhaven.com/files/' + m))['gltf']['1k']['gltf']; d = Path(sys.argv[1]) / 'm' / m
    def one(q):
        p = d / q[0]; p.parent.mkdir(exist_ok=True, parents=True); p.exists() or p.write_bytes(get(q[1]))
    with ThreadPoolExecutor(6) as ex: list(ex.map(one, [(m + '.gltf', g['url'])] + [(k, v['url']) for k, v in g['include'].items() if '_arm_' not in k]))
    print(m, flush=True)
