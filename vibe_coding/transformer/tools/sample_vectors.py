"""Export a small inspectable set of real 100-dimensional GloVe vectors; no network required."""
import gzip
import json
from pathlib import Path
import numpy as np

source = Path.home() / 'gensim-data/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz'
target = Path(__file__).resolve().parents[1] / 'assets/vectors.js'
groups = {
    "בעלי חיים": "cat:חתול dog:כלב puppy:גור kitten:חתלתול mouse:עכבר rat:חולדה animal:חיה horse:סוס rabbit:ארנב bird:ציפור lion:אריה tiger:טיגריס wolf:זאב fox:שועל elephant:פיל",
    "טכנולוגיה": "computer:מחשב laptop:מחשב־נייד software:תוכנה keyboard:מקלדת hardware:חומרה internet:אינטרנט monitor:צג screen:מסך digital:דיגיטלי processor:מעבד smartphone:סמארטפון technology:טכנולוגיה",
    "מזון": "cheese:גבינה milk:חלב coffee:קפה bread:לחם butter:חמאה apple:תפוח orange:תפוז banana:בננה fruit:פרי pizza:פיצה tea:תה rice:אורז yogurt:יוגורט chocolate:שוקולד",
    "אנשים ומלוכה": "king:מלך queen:מלכה man:איש woman:אישה prince:נסיך princess:נסיכה boy:ילד girl:ילדה father:אב mother:אם son:בן daughter:בת royal:מלכותי emperor:קיסר",
    "מקומות": "paris:פריז france:צרפת berlin:ברלין germany:גרמניה rome:רומא italy:איטליה london:לונדון england:אנגליה madrid:מדריד spain:ספרד tokyo:טוקיו japan:יפן jerusalem:ירושלים israel:ישראל",
    "מוזיקה": "guitar:גיטרה piano:פסנתר violin:כינור music:מוזיקה song:שיר singer:זמר drums:תופים orchestra:תזמורת melody:מנגינה album:אלבום",
    "טבע וחלל": "sun:שמש moon:ירח star:כוכב planet:כוכב־לכת galaxy:גלקסיה mars:מאדים earth:ארץ ocean:אוקיינוס sea:ים river:נהר lake:אגם water:מים mountain:הר forest:יער",
}
entries = {word: [hebrew, group] for group, line in groups.items()
           for word, hebrew in (item.split(':') for item in line.split())}
vectors = {}
with gzip.open(source, 'rt') as stream:
    count, dimensions = map(int, next(stream).split())
    assert (count, dimensions) == (400000, 100)
    for line in stream:
        word, raw = line.split(' ', 1)
        if word in entries:
            vectors[word] = np.fromstring(raw, dtype=float, sep=' ')
            if len(vectors) == len(entries):
                break
assert vectors.keys() == entries.keys(), entries.keys() - vectors.keys()
x = np.array([vectors[key] for key in entries])
# Only the displayed point map uses PCA. All cosines use the original vectors.
unit = x / np.linalg.norm(x, axis=1, keepdims=True)
c = unit - unit.mean(axis=0)
u, scale, axes = np.linalg.svd(c, full_matrices=False)
basis = axes[:3].T
basis *= np.sign(basis[np.abs(basis).argmax(axis=0), range(3)])
points = c @ basis
data = {'groups': list(groups), 'variance': (scale[:3]**2 / (scale**2).sum()).tolist(),
        'words': [dict(en=k, he=v[0], group=list(groups).index(v[1]), v=x[i].tolist(),
                       p=points[i].round(7).tolist()) for i, (k, v) in enumerate(entries.items())]}
target.write_text('// Stanford GloVe 6B, 100d. PDDL. See tools/sample_vectors.py.\nwindow.glove = ' +
                  json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')
print(len(x), 'vectors, PCA fractions', data['variance'])
