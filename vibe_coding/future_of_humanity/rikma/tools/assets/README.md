# חומרי הגלם של הגרפיקה

כל מה שהגיע מבחוץ הוא **CC0** (נחלת הכלל, בלי חובת קרדיט). שום קובץ לא נלקח ממשחק אחר. המבנים, כלי הרכב, הנשק, הבגדים, הדגלים, המים, האש והעשן נבנים בקוד ב-`js/gfx/`.

| מה | מקור | תודה ל | הקובץ במשחק |
|---|---|---|---|
| 33 חומרים מצולמים (אבן, רעפים, עץ, עשב, סלע) | [Poly Haven](https://polyhaven.com/textures), הרשימה ב-`textures.py` | צוות Poly Haven | `assets/tex/` |
| עצים, סלעים, שיחים ועשב סרוקים | [Poly Haven](https://polyhaven.com/models), הרשימה ב-`models.py` | צוות Poly Haven | `assets/plants_{c,l,s}.webp`, `plants.json` |
| גוף אדם ותנועות | Universal Animation Library 1 ו-2 | [Quaternius](https://quaternius.com) | `assets/people.{bin,json}` |
| סוס ופרה | [Poly Pizza](https://poly.pizza): qvTrSG9pZF, a8PIIYwF7r | Quaternius | אותו קובץ |
| `assets/hero.webp` | צילום מתוך המשחק | | |

## לאפות מחדש
```
/usr/bin/python3 tools/assets/textures.py            # מוריד ומקטין. -f מוריד גם מה שכבר קיים
/usr/bin/python3 tools/assets/models.py /tmp/rk      # כמה מאות MB, מחוץ לגיט
/usr/bin/python3 tools/assets/impostors.py /tmp/rk   # צריך גם /tmp/rk/three (three.js r169 מ-npm)
node tools/assets/people.mjs /tmp/rk_people          # UAL1.glb, UAL2.glb, horse.glb, cow.glb ו-meshoptimizer מ-npm
```
הצמחים מצולמים מזווית המצלמה ובכיוון השמש של המשחק. אם משנים את `SUN` ב-`js/gfx/core.js`, צריך לשנות גם ב-`impostor.html` ולאפות מחדש.
