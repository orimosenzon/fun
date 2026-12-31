# הגשה לגוגל פליי

כל מה שצריך להעתיק ל-Play Console, לפי הסדר שבו הוא שואל. נכתב ב-31/12/2026 לפי מה שהקוד עושה בפועל.
אם משהו באיסוף הנתונים משתנה, מעדכנים כאן, ב-`web/privacy.html` ובטופס של גוגל.

| קובץ | לאן |
|---|---|
| `../derech-kitzur.aab` | הגרסה עצמה. נבנה ב-`./build.sh play`, לא בגיט |
| `icon-512.png` | App icon |
| `feature-1024x500.png` | Feature graphic |
| `phone-1` עד `phone-5` | Phone screenshots |
| `location-demo.mp4` | הסרטון להצהרת המיקום. מעלים ליוטיוב כ-Unlisted ומדביקים קישור |

התמונות נבנות מחדש ב-`/usr/bin/python3 android_app/store/make_store.py`.

## 1. חשבון ומבחן סגור

1. חשבון **אישי** ב-https://play.google.com/console/signup, 25 דולר, תעודה מזהה. השם החוקי, המדינה והמייל מוצגים בחנות, אז עדיף מייל ייעודי.
2. Create app: שפה עברית (`iw-IL`), App, Free.
3. **מפתח החתימה, לפני ההעלאה הראשונה:** Test and release → App integrity → Play app signing → Change key → לספק עותק של המפתח שלנו (`~/.android/derech-kitzur-release.jks`), עם הכלי PEPK שהמסך נותן. בלי זה גוגל תיצור מפתח חדש, ומי שהתקין את ה-APK מהאתר יצטרך להסיר ולהתקין מחדש.
4. Closed testing: מעלים את ה-`aab`, מוסיפים רשימת מיילים של בודקים (קבוצת Google נוחה יותר), ושולחים להם את קישור ההצטרפות.
5. 12 בודקים לפחות, רשומים 14 יום ברצף. כדאי 15 עד 20. לבקש מהם לפתוח את האפליקציה כמה פעמים, להקליט שביל ולכתוב מה הפריע: בבקשה לפרסום גוגל שואלת איך גויסו, מה עשו ומה למדנו.
6. Apply for production. הבדיקה בדרך כלל עד שבעה ימים.

## 2. דף החנות

**שם (עד 30 תווים)**

<!--title-->דרך קיצור: שבילי פרדס חנה<!--/-->

**תיאור קצר (עד 80)**

<!--short-->קיצורי הדרך של פרדס חנה-כרכור, כמו שתושבים הולכים בהם. חינם ובלי הרשמה.<!--/-->

**תיאור מלא (עד 4000)**

<!--full-->
רוב קיצורי הדרך של פרדס חנה-כרכור לא מופיעים בשום מפה. דרך קיצור אוספת אותם למקום אחד: שבילי עפר בין רחובות, מעברים בין בתים ציבוריים, כניסות לשמורות ודרכים קצרות לבית הספר. תושבים הלכו בהם עם הטלפון, צילמו ושלחו.

מה אפשר לעשות:
• לראות את כל השבילים על המפה, עם אורך, תמונות והסבר
• לנווט ברגל לאורך שביל, או לחפש דרך קצרה בין שתי נקודות
• להקליט שביל חדש: מתחילים, הולכים, והקו מצטייר לבד. ההקלטה ממשיכה גם כשהמסך כבוי והטלפון בכיס
• לצלם בזמן ההליכה, והתמונה מצטרפת במקום שבו צולמה
• לדווח על מפגע, או להוסיף מקום יפה
• לשמוע מדריך קולי על המקומות שבדרך
• לראות תוכניות בנייה שמתוכננות לידך ועד מתי אפשר להתנגד
• לעלות בכדור פורח ולהסתכל על המושבה מלמעלה

בלי הרשמה, בלי פרסומות ובלי תשלום. כל שביל שנשלח נבדק על ידי מישהו מהיוזמה לפני שהוא נכנס למפה.

דרך קיצור היא יוזמה עצמאית של תושבים. היא אינה אפליקציה רשמית של המועצה המקומית או של גוף ממשלתי. מידע על תוכניות בנייה מגיע ממינהל התכנון (https://www.gov.il/he/departments/iplan) ומ-GovMap (https://www.govmap.gov.il), ויש לבדוק במקור לפני שמסתמכים עליו.

הקוד פתוח ברישיון GPL-3.0.
<!--/-->

- קטגוריה: Maps & Navigation
- אתר: https://orimosenzon.github.io/fun/vibe_coding/dereh_kitzur/
- מדיניות פרטיות: https://orimosenzon.github.io/fun/vibe_coding/dereh_kitzur/web/privacy.html

## 3. App content

- **Ads:** No.
- **Target audience:** 13 ומעלה (13-15, 16-17, 18+). לא לסמן גילים צעירים יותר, זה מפעיל את כללי הילדים.
- **Government app:** No. **Financial features:** None. **Health:** None. **News:** No.
- **Advertising ID:** No. הקובץ לא מבקש את ההרשאה `AD_ID`.

**App access:** All or some functionality is restricted, ולהדביק:

> All features for the public work without signing in: the map, navigation, recording and sending paths, hazards and places, and reporting content. A password field exists under Menu > "מצב עריכה" (edit mode). It is only for the few volunteers who moderate submissions, and there is no way for users to register. Please contact us if you need to review it.

אם יבקשו גישה: סיסמת העריכה כותבת למפה האמיתית. קודם ליצור להם סיסמה נפרדת.

**Content rating:** קטגוריה All other app types. אלימות, מין, סמים, הימורים, שפה: No. המשתמשים מפרסמים תוכן: **Yes**. שיתוף מיקום עם אחרים: **Yes** (שביל שנשלח הוא מיקום שמתפרסם). רכישות: No.

## 4. Data safety

- Does your app collect or share user data? **Yes**
- Encrypted in transit? **Yes**
- Can users request deletion? **Yes**: https://orimosenzon.github.io/fun/vibe_coding/dereh_kitzur/web/index.html?report
- Account creation: **My app does not allow users to create an account**

| סוג | נאסף | חובה או רשות | מטרה |
|---|---|---|---|
| Precise location | כן, בשליחת שביל, מקום או תמונה | Optional | App functionality |
| Approximate location | כן, לפי IP, ב-Google Analytics | Required | Analytics |
| Name | כן, שם תצוגה | Optional | App functionality |
| Email address, Phone number | רק אם השאירו בטופס הפנייה | Optional | App functionality |
| Photos | כן, כשבוחרים לשלוח | Optional | App functionality |
| Other user-generated content | כן, שמות, הערות ופניות | Optional | App functionality |
| App interactions | כן, Analytics והמונה שלנו | Required | Analytics |
| Device or other IDs | כן, מזהה הדפדפן של Analytics | Required | Analytics |

**Shared:** No בכולם. מה שמתפרסם על המפה נשלח בפעולה של המשתמש, אחרי הסבר ואישור שהוא ציבורי, ו-Analytics ו-Cloudflare הם ספקי שירות. **Ephemeral:** No.

## 5. הצהרות המיקום

**Foreground service, סוג Location.** שימוש: User-initiated, מהסוג של ניווט ומעקב מסלול (navigation or ride tracking). הסרטון: הקישור ליוטיוב.

> The user taps "Add to map" and then "Record a path" to map a walking path by walking it. The app then logs the route with a location foreground service, so that the line stays complete while the phone is locked in a pocket. A notification is shown the whole time. The service stops as soon as the user taps "Finish" or cancels. It is never started without that tap.

> If the task is interrupted or deferred: the recorded path has a gap or a straight line through buildings, and the walk has to be done again.

**Precise location.** (טופס חדש, חובה מ-27/1/2027)

> The main purpose of the app is mapping and following narrow walking paths, often two meters wide, between houses and streets. Approximate location cannot tell one path from the next street. Precise location is used while the user records a path, navigates along one, or asks to see where they are, and it needs continuous updates, so a one-time location button does not fit. Location stays on the device unless the user sends the path. It is not used for advertising.

האפליקציה **לא** מבקשת `ACCESS_BACKGROUND_LOCATION`, ולכן אין צורך בטופס של מיקום ברקע.

**כלי טיס:** פאלקור (דמות מ"הסיפור שאינו נגמר") לא מופיע באפליקציה, רק באתר. ראה `noFalkor` ב-`web/explore.js`.

## 6. ביום שעולים לחנות

- `web/setup.html` שולח היום להורדת APK. להחליף לקישור לחנות.
- כל גרסה חדשה: להעלות `versionCode` ב-`android/app/build.gradle`, `./build.sh play`, ולהעלות את ה-`aab`.
- שינויים באתר מגיעים לאפליקציה מיד, בלי גרסה חדשה.
