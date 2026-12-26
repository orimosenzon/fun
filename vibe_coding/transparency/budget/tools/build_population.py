"""מספר התושבים בפרדס חנה-כרכור בסוף כל שנה ← web/data/population.json

המקור: הלמ"ס, "קובץ יישובים" (bycode<שנה>), עמודת "סך הכל אוכלוסייה <שנה>", יישוב 7800.
הלמ"ס חוסמת הורדה מסקריפט, ולכן הקבצים ירדו בכרום והמספרים מוזנים כאן. בדיקה צולבת: אותם מספרים
(מעוגלים לאלפים) בקובצי "הרשויות המקומיות בישראל" (libud), שמשמשים גם את "מה מקבלים תמורת הכסף".
ל-2023 אין קובץ יישובים בכתובת הרגילה, והמספר מ-libud 2023. ב-2018 וב-2019 יש הבדל של תושב אחד בין שני הקבצים.
2025 כולל 596 תושבים זרים, כמו כל השנים (סך הכל אוכלוסייה).

לשנים שאין להן עדיין נתון (2026, 2027) יש הערכה: הגידול השנתי הממוצע בשלוש השנים האחרונות שיש להן נתון.
כשהלמ"ס תפרסם את 2026 (בדרך כלל בסוף השנה שאחריה), להוסיף אותו ל-CBS ולהריץ שוב.

    python3 tools/build_population.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'web', 'data', 'population.json')

BYCODE = 'https://www.cbs.gov.il/he/publications/doclib/2019/ishuvim/bycode{}.{}'
CBS = {2010: 32456, 2011: 33589, 2012: 34794, 2013: 35774, 2014: 36715, 2015: 38009, 2016: 39561,
       2017: 41142, 2018: 42083, 2019: 43012, 2020: 43760, 2021: 44210, 2022: 44840, 2023: 45712,
       2024: 46601, 2025: 47811}
LIBUD_ONLY = {2023}
ESTIMATE_TO = 2027


def main():
    years = {}
    for y, n in CBS.items():
        src = ('הלמ"ס, הרשויות המקומיות בישראל 2023 (libud)' if y in LIBUD_ONLY
               else BYCODE.format(y, 'xls' if y <= 2017 else 'xlsx'))
        years[y] = {'n': n, 'src': src}
    last = max(CBS)
    rate = (CBS[last] / CBS[last - 3]) ** (1 / 3) - 1
    n = CBS[last]
    for y in range(last + 1, ESTIMATE_TO + 1):
        n *= 1 + rate
        years[y] = {'n': int(round(n, -1)), 'est': True,
                    'src': f'הערכה: הגידול השנתי הממוצע ב-{last - 3}–{last} ({rate * 100:.1f}%)'}
    out = {'place': 'פרדס חנה-כרכור', 'what': 'סך הכל אוכלוסייה בסוף השנה (הלמ"ס)',
           'source_url': 'https://www.cbs.gov.il/he/publications/Pages/2019/%D7%99%D7%A9%D7%95%D7%91%D7%99%D7%9D-%D7%91%D7%99%D7%A9%D7%A8%D7%90%D7%9C.aspx',
           'rate_est': round(rate * 100, 2), 'years': years}
    json.dump(out, open(OUT, 'w'), ensure_ascii=False, indent=1)
    for y, r in years.items():
        print(y, r['n'], '(הערכה)' if r.get('est') else '')


if __name__ == '__main__':
    main()
