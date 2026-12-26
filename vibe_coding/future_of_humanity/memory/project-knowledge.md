---
name: עתיד האנושות (future_of_humanity)
description: משחק אסטרטגיה בזמן אמת על המירוץ לבינה מלאכותית, 2.5D, בדפדפן. ציבורי ו-LIVE
type: project
---

# עתיד האנושות

- **חי:** https://orimosenzon.github.io/fun/vibe_coding/future_of_humanity/ (GitHub Pages, הדחיפה היא הפריסה)
- **התכנון ומה בנוי:** `DESIGN.md`
- אורי בונה אותו יחד עם עדי
- **כל הפרומפטים של אורי, לפי הסדר ועם תאריך ושעה:** `memory/prompts.md`. להוסיף אליו בסיום כל סשן, **כולל הודעות קוליות** (ביומן השיחה הן שורות `queue-operation` שמתחילות ב-`User (voice):`)

- **סקיצה שנייה, `rikma/` (26/12/2026):** "רקמה", משחק אסטרטגיה מקורי מהמדורה ועד עידן הבינה, נפרד לגמרי. התכנון והפקודות ב-`rikma/DESIGN.md`, שרת 8802. חי ב-Pages: orimosenzon.github.io/fun/vibe_coding/future_of_humanity/rikma/, עם סרטון הסבר (`rikma/tools/demo/`). ב-26/12 כל הגרפיקה נבנתה מחדש בסגנון ריאליסטי (`rikma/js/gfx/`), לבקשת אורי: "הרבה יותר ראליסטי ומרהיב". חומרים חיצוניים רק CC0, הרשימה ב-`rikma/tools/assets/README.md`

## החלטות של אורי
- דמויות אמיתיות, פרויקט ציבורי, גרפיקה 2.5 ממדים יפה ומלאת פרטים
- המסר: רגולציה חכמה, בעיקר שקיפות, וממשל עולמי שקוף יכולים להציל. המסר נמצא בחוקי המשחק ולא בטקסט
- סרטון ההדגמה צריך להיות גלוי מאוד למי שמגיע לשחק (הכרטיס הגדול במסך הפתיחה)

## מבנה
- `js/sim.js` מנוע טהור ודטרמיניסטי, `js/data.js` נתונים ומקורות, `js/bots.js` יריבים ואסטרטגיות, `js/view.js` ציור, `js/ui.js` מסכים
- `art/` אפיית הגרפיקה (Three.js בכרום, מפת גבהים ב-numba). `tools/demo/` בניית הסרטון

## פקודות
פייתון עם playwright/numpy: **`/usr/bin/python3`**, לא `python3`.

```
/usr/bin/python3 tools/serve.py 8801      # שרת no-store
/usr/bin/python3 tools/test_ui.py         # משחק שלם בלחיצות, כולל הסרטון
node tools/test_core.mjs 12               # איזון: האמירה עדיין עובדת
node tools/demo/check.mjs                 # המשחק שבסרטון עדיין תואם לקריינות
../math_sims/.venv/bin/python tools/demo/voice.py [--check]
/usr/bin/python3 tools/demo/render.py [--draft]   # טיוטה: חצי דקה. מלא: כ-11 דקות
/usr/bin/python3 tools/demo/mix.py        # פס קול וקידוד, כ-7 דקות
```

## מלכודות
- הסרטון מצולם מהמשחק עם שעון וירטואלי. שינוי באיזון יכול לשנות את מהלך המשחק שבו: להריץ `check.mjs`, ואם נכשל, זרע אחר ב-`tools/demo/plan.js`
- `mp4` של 36MB בגיט: לא לבנות מחדש בלי צורך, כל גרסה נשארת בהיסטוריה
- חלונות (`#modal`) חייבים להיות מעל מסך הפתיחה (z-index 15 מול 12). `test_ui.py` בודק את זה
- הפרופילים של החברות לא מוטים לטובת Anthropic: אותו סרגל לכולם, ואורי עוד צריך לעבור עליהם
