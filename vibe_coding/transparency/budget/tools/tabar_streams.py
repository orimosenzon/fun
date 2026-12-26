"""החלטות התב"ר של המליאה ← תב"ר לכל שורה, וכל שקל בו בזרם אחד משלושה ← web/data/tabar_projects.json

שלושה זרמים, לפי המקור של הכסף ולפי סוג התב"ר:
  own      כסף של המועצה: קרנות הרשות, התקציב הרגיל, הלוואות, השתתפות המועצה. המליאה מחליטה עליו.
  grant    מענק חיצוני לפרויקט של המועצה: משרדי ממשלה, מפעל הפיס, רמ"י וכו', לבינוי, תכנון או ציוד
           שהמועצה עצמה מבצעת ומחזיקה.
  through  כסף חיצוני לתוכנית או פעילות (לא בינוי): קולות קוראים, תוכניות של מפעל הפיס וכדומה. הרבה מהן מופעלות
           על ידי גוף אחר (בית ספר, עמותה, קבוצת תושבים) שהגיש את הבקשה בשם המועצה, והמועצה מעבירה את הכסף הלאה.
           מהפרוטוקולים אי אפשר תמיד לדעת מי מבצע, ולכן הזרם הזה מסומן "כנראה". תיקון ידני: src/tabar/streams_overrides.json.
  unknown  בהחלטה לא נאמר המקור.

הכללים פשוטים בכוונה, כדי שכל אחד יוכל לבדוק אותם (הם מוצגים גם בעמוד). תיקון לתב"ר מסוים:
  {"2445": {"stream": "through", "who": "קבוצת תושבים", "why": "..."}}   (stream גובר על הכללים לכל המקורות החיצוניים)

    python3 tools/tabar_streams.py
"""
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'src', 'tabar', 'approvals.json')
OVR = os.path.join(ROOT, 'src', 'tabar', 'streams_overrides.json')
OUT = os.path.join(ROOT, 'web', 'data', 'tabar_projects.json')

OWN = re.compile(r'קרנות הרשות|תקציב רגיל|הלוואה|השתתפות המועצה|כופר חנייה')
TYPES = [  # סוג התב"ר לפי השם, לפי הסדר: הראשון שמתאים
    ('program', re.compile(r'תכנית|תוכנית|פעילות|פעילויות|תיעוד|סדנ|קורס|הדרכ|ענ"ן|מוגנות|רב דורית|רב-דורית|אירוע|פסטיבל|'
                           r'מלגות|העשרה|קהילה תומכת|קייטנ|מועדונית|ליווי|סיור|הכשרה מקצועית|מניעת|בטיחות בדרכים \d|'
                           r'פעילות בטיחות|ספורט עממי|תרבות תורנית')),
    ('plan', re.compile(r'^תכנון(?! ו)|^הכנת|תב"ע|סקר|תוכנית אב|תכנית אב|^ייעוץ')),
    ('equip', re.compile(r'רכישת|רכישה|מצלמות|ציוד|מחשוב|בובקט|רכב|מדי מים|מערכת ')),
]
TYPE_NAMES = {'build': 'בינוי ותשתיות', 'plan': 'תכנון', 'equip': 'רכישות וציוד', 'program': 'תוכניות ופעילויות'}
# גוף חיצוני בשם התב"ר: חיזוק לזרם "עובר דרך המועצה"
OUTSIDE = re.compile(r'עמותה|עמותת|רשת אורט|תנועת|תנועות נוער|בית כנסת|בתי כנסת|מכינה|ישיבה(?! תיכונית)|מתנ"ס|גרעין|ועד ')


def kind_of(name):
    for k, rx in TYPES:
        if rx.search(name):
            return k
    return 'build'


def signed(a):
    """סכום ההחלטה: הקטנה שלילית. החלטה בלי סכום: None."""
    if a['amount'] is None:
        return None
    return -a['amount'] if a['action'] == 'הקטנה' else a['amount']


def split(a):
    """[(מקור, סכום)] להחלטה אחת. מקור בלי סכום מקבל את היתרה, ובלי מקורות בכלל: 'לא נאמר'."""
    tot = signed(a)
    srcs = a.get('sources') or []
    if not srcs:
        return [('לא נאמר', tot)] if tot else []
    known = [(s['src'], s['amount'] * (-1 if a['action'] == 'הקטנה' and s['amount'] > 0 else 1)) for s in srcs if s.get('amount') is not None]
    blank = [s['src'] for s in srcs if s.get('amount') is None]
    out = list(known)
    if blank and tot is not None:
        rest = tot - sum(v for _, v in known)
        out += [(b, rest / len(blank)) for b in blank]
    elif blank:
        out += [(b, None) for b in blank]
    return out


def main():
    A = json.load(open(SRC))
    ovr = json.load(open(OVR)) if os.path.exists(OVR) else {}
    by = defaultdict(list)
    for a in A:
        by[a['num'] or f"?{a['name']}"].append(a)
    projects, years = [], defaultdict(lambda: defaultdict(float))
    for num, acts in by.items():
        acts.sort(key=lambda a: a['date'])
        name = acts[-1]['name']
        kind = kind_of(' '.join(a['name'] for a in acts))
        o = ovr.get(num, {})
        outside = bool(OUTSIDE.search(name))
        streams, sources, missing = defaultdict(float), defaultdict(float), 0
        for a in acts:
            parts = split(a)
            if signed(a) is None and not any(v for _, v in parts):
                missing += 1
            for src, v in parts:
                if v is None:
                    continue
                if src == 'לא נאמר':
                    st = 'unknown'
                elif OWN.search(src):
                    st = 'own'
                else:
                    st = o.get('stream') or ('through' if kind == 'program' or outside else 'grant')
                streams[st] += v
                sources[src] += v
                years[a['date'][:4]][st] += v
        total = sum(v for k, v in streams.items())
        projects.append({
            'num': num if not num.startswith('?') else '', 'name': name, 'kind': kind,
            'first': acts[0]['date'], 'last': acts[-1]['date'], 'total': round(total),
            'streams': {k: round(v) for k, v in streams.items() if round(v)},
            'sources': {k: round(v) for k, v in sorted(sources.items(), key=lambda x: -abs(x[1])) if round(v)},
            'missing': missing, 'outside': outside, 'who': o.get('who', ''), 'why': o.get('why', ''),
            'acts': [{'date': a['date'], 'action': a['action'], 'amount': signed(a), 'sources': a.get('sources') or [],
                      'pdf': a['pdf'], 'page': a.get('page'), 'certain': a.get('certain', True), 'note': a.get('note', '')}
                     for a in acts],
        })
    projects.sort(key=lambda p: (-p['total'], p['num']))
    out = {'types': TYPE_NAMES, 'projects': projects,
           'years': {y: {k: round(v) for k, v in s.items()} for y, s in sorted(years.items())},
           'rules': {
               'own': 'המקור הוא קרנות הרשות, התקציב הרגיל, הלוואה או השתתפות המועצה.',
               'grant': 'המקור חיצוני (משרד ממשלתי, מפעל הפיס, רמ"י ועוד), והתב"ר הוא בינוי, תכנון או רכישה של המועצה.',
               'through': 'המקור חיצוני, והתב"ר הוא תוכנית או פעילות (לפי השם), או שבשם מופיע גוף אחר (עמותה, תנועת נוער, ישיבה ועוד). כאן נמצא הכסף שעובר דרך המועצה לגופים אחרים, יחד עם תוכניות שהמועצה מפעילה בעצמה.',
               'unknown': 'בהחלטה לא נאמר המקור.'}}
    json.dump(out, open(OUT, 'w'), ensure_ascii=False, separators=(',', ':'))
    tot = defaultdict(float)
    for p in projects:
        for k, v in p['streams'].items():
            tot[k] += v
    print(f'{len(projects)} תב"רים')
    for k, v in tot.items():
        print(f'  {k:8} {v / 1e6:7.1f} מיליון')
    for y, s in out['years'].items():
        print(' ', y, {k: round(v / 1e6, 1) for k, v in s.items()})


if __name__ == '__main__':
    main()
