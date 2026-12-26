#!/usr/bin/env python3
"""מוריד את החומרים המצולמים מ-Poly Haven (CC0) ומכין אותם למשחק: assets/tex/<n>_d.webp צבע, <n>_n.webp תבליט.
/usr/bin/python3 tools/assets/textures.py     הסדר כאן הוא מספר השכבה ב-js/gfx/core.js"""
import io, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
OUT = Path(__file__).resolve().parents[2] / 'assets/tex'; OUT.mkdir(parents=True, exist_ok=True)
LAYERS = ['reed_roof_04', 'clay_roof_tiles_02', 'clay_roof_tiles_03', 'roof_slates_03', 'roof_slates_02', 'clay_plaster', 'patterned_clay_plaster', 'medieval_blocks_05', 'rustic_stone_wall_02', 'white_sandstone_blocks_02', 'large_sandstone_blocks_01', 'red_brick_03', 'weathered_brown_planks', 'wood_trunk_wall', 'raw_plank_wall', 'old_planks_02', 'corrugated_iron_02', 'concrete_wall_008', 'rusty_metal_02', 'marble_01', 'floor_klinkers_04', 'asphalt_02',
          'leafy_grass', 'forrest_ground_01', 'park_dirt', 'brown_mud_leaves_01', 'forest_leaves_03', 'coast_sand_01', 'rock_face_03', 'aerial_rocks_02', 'snow_02', 'floor_pebbles_01', 'brown_mud_02']
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'rikma-build'}), timeout=90).read()
def one(q):
    i, a = q
    if (OUT / f'{i}_n.webp').exists() and '-f' not in sys.argv: return
    f = json.loads(get(f'https://api.polyhaven.com/files/{a}')); d = f.get('Diffuse') or f['diffuse']; n = f['nor_gl']
    for k, m in (('d', d), ('n', n)): Image.open(io.BytesIO(get(m['1k']['jpg']['url']))).convert('RGB').resize((512, 512), Image.LANCZOS).save(OUT / f'{i}_{k}.webp', quality=78 if k == 'd' else 74, method=6)
    print(i, a, flush=True)
if __name__ == '__main__':
    with ThreadPoolExecutor(6) as p: list(p.map(one, enumerate(LAYERS)))
