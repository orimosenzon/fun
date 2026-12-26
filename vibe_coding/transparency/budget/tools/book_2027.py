"""הצעת התקציב ל-2027 ← web/data/budget_2027.json, באותו מבנה כמו שאר השנים.

החוברת שהוגשה למליאה (הודפסה 21/12/2026) סרוקה ואין בה שכבת טקסט, ולכן היא לא עוברת דרך parse_budget.py.
המספרים נקראו ממנה ב-OCR (tesseract), כל כרטיס לפי המיקום של המספרים בעמוד, ונבדקו:
  - לכל כרטיס: |2027 − עדכון 2026| שווה לעמודת ההפרש שבחוברת;
  - לכל צד: 2027, עדכון 2026 ותחזית הביצוע מסתכמים בדיוק לעמוד הסיכום.
התוצאה נשמרה ב-src/book2027/cards.json (שם הכרטיס, תחום, מחלקה, סוג ועמוד בחוברת).
השמות והשיוך לתחום ולמחלקה הם של אותו תקציב בקובץ האקסל, לפי קוד הכרטיס.

    python3 tools/book_2027.py    (build_years.py מריץ אותו בעצמו)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'src', 'book2027', 'cards.json')
OUT = os.path.join(ROOT, 'web', 'data', 'budget_2027.json')


def build():
    book = json.load(open(SRC))
    doms = {}
    for c in book['cards']:
        sign = 1 if c['section'] == 'expense' else -1   # כמו בספרים: הוצאה חיובית (ח), הכנסה שלילית (ז)
        dom = doms.setdefault(c['domain'], {'name': c['domain'], 'page': c['page'], 'depts': {}})
        dp = dom['depts'].setdefault(c['dept'], {'name': c['dept'], 'page': c['page'], 'items': []})
        dom['page'] = min(dom['page'], c['page'])
        dp['page'] = min(dp['page'], c['page'])
        dp['items'].append({
            'code': c['code'], 'name': c['name'], 'details': c['details'], 'section': c['section'], 'kind': c['kind'],
            'p': sign * c['f27'], 'b_prev': sign * c['u26'], 'f_prev': sign * c['fc26'], 'jobs': c['jobs'],
            'page': c['page'],
        })
    out = {'year': 2027, 'proposal': True, 'domains': []}
    for dom in sorted(doms.values(), key=lambda d: d['page']):
        depts = sorted(dom['depts'].values(), key=lambda d: d['page'])
        for dp in depts:
            dp['net'] = sum(i['p'] for i in dp['items'])
        out['domains'].append({'name': dom['name'], 'page': dom['page'], 'net': sum(d['net'] for d in depts), 'depts': depts})
    for side, sign in (('expense', 1), ('income', -1)):
        t = sum(sign * i['p'] for d in out['domains'] for dp in d['depts'] for i in dp['items'] if i['section'] == side)
        assert abs(t - book['total']) < 1, (side, t)
    json.dump(out, open(OUT, 'w'), ensure_ascii=False)
    return out


if __name__ == '__main__':
    d = build()
    print(f"2027: {len(d['domains'])} תחומים, {sum(len(x['depts']) for x in d['domains'])} מחלקות")
