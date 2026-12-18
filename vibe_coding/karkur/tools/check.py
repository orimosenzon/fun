"""Check the local Karkur catalog without any network access."""
import json
from pathlib import Path
from datetime import date

root = Path(__file__).resolve().parents[1]
text = (root / 'data/photos.js').read_text()
photos = json.loads(text.removeprefix('window.photos=').strip().removesuffix(';'))
assert len({p['n'] for p in photos}) == len({p['id'] for p in photos}) == len(photos)
dates = set()
for p in photos:
    assert p['owner'] in (0, 1, 2)
    assert p['w'] > 0 and p['h'] > 0
    if p['date']:
        dates.add(date.fromisoformat(p['date']))
    file = root / 'cache/640' / (p['id'] + '.jpg')
    assert file.stat().st_size > 500, file
    assert not set(p) & {'emailAddress','thumbnailLink','access_token'}
print(len(photos), 'unique photos and local previews,', len(dates), 'shooting dates')
print('Duplicates:', sum(p['duplicates'] for p in photos))
print('Without date:', sum(not p['date'] for p in photos))
print('Geotagged:', sum('gps' in p for p in photos))
