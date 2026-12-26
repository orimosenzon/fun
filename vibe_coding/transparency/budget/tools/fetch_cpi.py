#!/usr/bin/env python3
"""מדד המחירים לצרכן (כללי, קוד 120010) מה-API של הלמ"ס ← web/data/cpi.json

הלמ"ס מחליפה בסיס כל שנתיים (ממוצע 2012 = 100, ממוצע 2014 = 100 ...). הבסיסים מחוברים
לפי ממוצע שנת הבסיס בבסיס הקודם, וכל המדד מוצג בבסיס האחרון. התוצאה: ממוצע שנתי לכל שנה.
נבדק מול ה-World Bank (FP.CPI.TOTL): אותם יחסים עד הספרה השלישית.

2027: אין עדיין מדד. הדף מניח את תחזית חטיבת המחקר של בנק ישראל (ראו FORECAST),
והמשתמש יכול לשנות אותה.

    python3 tools/fetch_cpi.py
"""
import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / 'web' / 'data' / 'cpi.json'
API = ('https://api.cbs.gov.il/index/data/price?id=120010&format=json&download=false'
       '&startPeriod=01-2010&endPeriod=12-2027&PageSize=100&page={}')
# תחזית חטיבת המחקר, אוקטובר 2026: אינפלציה של 2.1% בסוף 2027
FORECAST = {'pi2027': 2.1, 'pi_source': 'בנק ישראל, התחזית המקרו-כלכלית של חטיבת המחקר, אוקטובר 2026',
            'pi_url': 'https://www.boi.org.il/publications/pressreleases/21-10-26a/'}


def fetch():
    months, page = [], 1
    while True:
        with urllib.request.urlopen(API.format(page), timeout=30) as r:
            d = json.load(r)
        months += d['month'][0]['date']
        if not d['paging'].get('next_url'):
            return months
        page += 1


def main():
    rows = [(m['year'], m['month'], int(m['currBase']['baseDesc'][:4]), m['currBase']['value']) for m in fetch()]
    by = {}
    for y, mo, b, v in rows:
        by.setdefault(b, {})[(y, mo)] = v
    bases = sorted(by)
    factor = {bases[-1]: 1.0}
    for i in range(len(bases) - 1, 0, -1):
        b, prev = bases[i], bases[i - 1]
        vals = [v for (y, _), v in by[prev].items() if y == b]
        assert len(vals) == 12, f'אין 12 חודשים של {b} בבסיס {prev}'
        factor[prev] = factor[b] * 100 / (sum(vals) / 12)
    idx = {(y, mo): v * factor[b] for y, mo, b, v in rows}
    years = sorted({y for y, _ in idx})
    annual, nmonths = {}, {}
    for y in years:
        vs = [v for (yy, _), v in idx.items() if yy == y]
        annual[y], nmonths[y] = round(sum(vs) / len(vs), 3), len(vs)
    last = max(idx)
    out = {'base': f'ממוצע {bases[-1]} = 100', 'annual': annual, 'months': nmonths,
           'last': f'{last[1]}/{last[0]}', 'source': 'הלמ"ס, מדד המחירים לצרכן, כללי (api.cbs.gov.il)', **FORECAST}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for y in years:
        print(y, nmonths[y], annual[y])
    print(f'{OUT.name}: עד {out["last"]}')


if __name__ == '__main__':
    main()
