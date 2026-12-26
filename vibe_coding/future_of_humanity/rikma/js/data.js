// רקמה: כל התוכן של המשחק. אין כאן לוגיקה.
// חמשת החוטים של החוסן, לפי הסדר שבו הם שזורים במעגל. כל חוט נשען על שני שכניו.
export const STRANDS = ['bread', 'community', 'knowledge', 'trust', 'shield'];
export const STRAND = {
  bread: { name: 'לחם', color: '#d99a2b', desc: 'אוכל לכולם, מחסנים מלאים, ויותר ממקור אחד.' },
  community: { name: 'קהילה', color: '#c4513f', desc: 'בתים, כיכרות, בריאות, עבודה, וסיבה לקום בבוקר.' },
  knowledge: { name: 'ידע', color: '#3f6fa8', desc: 'בתי ספר ותגליות שמדביקים את קצב הזמן.' },
  trust: { name: 'אמון', color: '#7d5aa0', desc: 'אנשים מאמינים זה לזה, למוסדות ולמה שמספרים להם.' },
  shield: { name: 'מגן', color: '#5f8a4c', desc: 'משמר ומגדלים שמספיקים ליישובים שיש לך.' },
};

export const PEOPLES = [
  { id: 'nahal', name: 'בני הנחל', leader: 'נעמה', color: '#c0392f', desc: 'חקלאים. השדות שלהם מניבים יותר.', fx: { food: .18 }, aggression: .25, open: .7 },
  { id: 'reches', name: 'אנשי הרכס', leader: 'ארד', color: '#3a55a4', desc: 'חוצבים ובונים. יותר חומרים, חומות חזקות.', fx: { mat: .15, shield: 6 }, aggression: .75, open: .3 },
  { id: 'yaar', name: 'שוכני היער', leader: 'אלה', color: '#2f8f5b', desc: 'קהילה חזקה. החוט הזה נפרם אצלם לאט.', fx: { community: 9 }, aggression: .15, open: .8 },
  { id: 'hof', name: 'יורדי החוף', leader: 'שחף', color: '#e08a1e', desc: 'סוחרים וסקרנים. שווקים ובתי ספר טובים יותר.', fx: { know: .15, trade: .3 }, aggression: .4, open: .55 },
];

export const ERAS = [
  { name: 'עידן המדורה', sub: 'כולם מכירים את כולם', know: 0, mat: 0 },
  { name: 'עידן התלם', sub: 'האדמה נחרשת, והזיכרון נכתב', know: 40, mat: 70 },
  { name: 'עידן הדפוס', sub: 'מילים מתחילות לנסוע לבד', know: 110, mat: 200 },
  { name: 'עידן הקיטור', sub: 'המכונה מחליפה את השריר', know: 260, mat: 480 },
  { name: 'עידן הרשת', sub: 'כל אחד במרחק לחיצה מכל אחד', know: 520, mat: 900 },
  { name: 'עידן הבינה המלאכותית', sub: 'המכונה מתחילה להחליף את המחשבה', know: 900, mat: 1500 },
];

// fx: food/mat/know/trade הם תוספת יחסית. שמות של חוטים הם תוספת ליעד של החוט.
export const DISCOVERIES = {
  tales: { era: 1, name: 'סיפורי המדורה', cost: 14, fx: { community: 7 }, desc: 'סיפור משותף מחזיק אנשים יחד.' },
  seeds: { era: 1, name: 'זרעים שמורים', cost: 16, fx: { food: .2, bread: 3 }, desc: 'לא אוכלים את מה שיצמח מחר.' },
  flint: { era: 1, name: 'כלי צור', cost: 16, fx: { mat: .2 }, desc: 'חותכים יותר, מתעייפים פחות.' },
  watch: { era: 1, name: 'שומרי הלילה', cost: 14, fx: { shield: 8 }, desc: 'מישהו ער תמיד.' },
  canals: { era: 2, name: 'תעלות השקיה', cost: 38, fx: { food: .25, bread: 5 }, desc: 'בצורת פוגעת פחות.' },
  script: { era: 2, name: 'כתב', cost: 40, fx: { know: .2, trust: 4 }, desc: 'הבטחה שנכתבה קשה יותר לשכוח.' },
  roads: { era: 2, name: 'דרכים סלולות', cost: 36, fx: { mat: .15, trade: .25, speed: .2 }, desc: 'סחר ומשמר נעים מהר יותר.' },
  walls: { era: 2, name: 'חומות אבן', cost: 36, fx: { shield: 8, hold: .3 }, desc: 'יישוב מחזיק מעמד זמן רב יותר במצור.' },
  rotation: { era: 3, name: 'מחזור זרעים', cost: 80, fx: { food: .25 }, desc: 'האדמה נחה, והיבול גדל.' },
  press: { era: 3, name: 'מכבש דפוס', cost: 85, fx: { know: .3, trust: -3 }, desc: 'ידע זול. גם שמועות זולות.' },
  courts: { era: 3, name: 'בתי משפט', cost: 80, fx: { trust: 10 }, desc: 'גם לחזק מותר לומר לא.' },
  maps: { era: 3, name: 'מפות מדויקות', cost: 70, fx: { trade: .3, vision: 4 }, desc: 'רואים רחוק יותר, וסוחרים רחוק יותר.' },
  vaccine: { era: 4, name: 'חיסון', cost: 155, fx: { community: 7, health: 1 }, desc: 'מגפות הורגות הרבה פחות.' },
  fertilizer: { era: 4, name: 'דשן', cost: 150, fx: { food: .35 }, desc: 'פחות ידיים בשדה, יותר בבתי הספר.' },
  assembly: { era: 4, name: 'פס ייצור', cost: 160, fx: { mat: .4, community: -5 }, desc: 'הרבה יותר מהר. הרבה יותר משעמם.' },
  unions: { era: 4, name: 'איגודי עובדים', cost: 140, fx: { community: 8, trust: 4, mat: -.06 }, desc: 'לעובדים יש קול. כדאי שיהיה לפני עידן הבינה.' },
  grid: { era: 5, name: 'רשת חשמל חכמה', cost: 260, fx: { energy: .35 }, desc: 'אותן תחנות מספיקות ליותר.' },
  satellites: { era: 5, name: 'לוויינים', cost: 270, fx: { vision: 9, shield: 6, bread: 4 }, desc: 'רואים סערות, בצורות וצבאות מראש.' },
  opennet: { era: 5, name: 'רשת פתוחה', cost: 260, fx: { know: .35, trust: -5 }, desc: 'כל הידע של העולם, וגם כל השקרים.' },
  backup: { era: 5, name: 'גיבוי ידני', cost: 230, fx: { bread: 6, trust: 5, spread: -.2 }, desc: 'יודעים לתפקד גם כשהרשת נופלת. קרעים מתפשטים לאט יותר.' },
  agents: { era: 6, name: 'סוכני תוכנה', cost: 330, fx: { know: .3, mat: .2, autoAdd: 10 }, desc: 'משרדים שלמים עובדים לבד. אנשים מתחילים להתפנות.' },
  interp: { era: 6, name: 'פרשנות מודלים', cost: 340, fx: { safe: .45 }, desc: 'מתחילים להבין מה קורה בפנים.' },
  breaker: { era: 6, name: 'מפסק חירום', cost: 310, fx: { breaker: 1 }, desc: 'מודל חורג אפשר לעצור. הסכנה מצטברת לאט יותר.' },
  verify: { era: 6, name: 'אימות הדדי', cost: 320, fx: { verify: 1 }, desc: 'לבדוק יריב בלי לגנוב לו סודות. בסיס לאמנות.' },
};

// slots: מקומות עבודה. look: קבוצת צורה. energy: צריכת חשמל.
export const BUILDINGS = {
  house: { name: 'בתים', era: 1, cost: 26, time: 6, slots: 0, desc: 'מקום לעוד 6 אנשים.' },
  field: { name: 'שדה', era: 1, cost: 22, time: 6, slots: 4, desc: 'אוכל. על אדמה כהה ופורייה מניב יותר.' },
  yard: { name: 'חצר חומרים', era: 1, cost: 26, time: 7, slots: 4, desc: 'עץ ואבן. ליד יער או סלעים מניבה יותר.' },
  school: { name: 'בית ספר', era: 1, cost: 40, time: 9, slots: 3, desc: 'ידע לתגליות ולמעבר עידן. מחזק את חוט הידע.' },
  square: { name: 'כיכר', era: 1, cost: 34, time: 8, slots: 1, desc: 'מפגשים, חגים, משמעות. מחזקת את חוט הקהילה.' },
  camp: { name: 'מחנה', era: 1, cost: 44, time: 9, slots: 0, desc: 'כאן מאמנים את המשמר.' },
  tower: { name: 'מגדל שמירה', era: 2, cost: 46, time: 9, slots: 0, desc: 'יורה בתוקפים ורואה רחוק. מחזק את חוט המגן.' },
  market: { name: 'שוק', era: 2, cost: 50, time: 9, slots: 2, desc: 'סחר. שווה הרבה יותר כשיש הסכמים עם עמים אחרים.' },
  council: { name: 'בית המועצה', era: 3, cost: 110, time: 13, slots: 1, one: true, desc: 'מכאן מחוקקים. מחזק את חוט האמון.' },
  news: { name: 'עיתון', era: 3, cost: 95, time: 10, slots: 2, desc: 'מזהיר מוקדם מפני משברים ומחזק אמון.' },
  clinic: { name: 'מרפאה', era: 3, cost: 100, time: 10, slots: 2, desc: 'בריאות. מגפות קצרות, אוכלוסייה גדלה.' },
  power: { name: 'תחנת כוח', era: 4, cost: 190, time: 13, slots: 2, desc: 'נותנת 4 יחידות חשמל.' },
  factory: { name: 'מפעל', era: 4, cost: 220, time: 13, slots: 4, energy: 1, desc: 'הרבה חומרים. צורך חשמל ומעיק מעט על הקהילה.' },
  datacenter: { name: 'חוות שרתים', era: 6, cost: 420, time: 15, slots: 1, energy: 2, desc: 'כוח מחשוב למודלים. צורכת 2 יחידות חשמל.' },
  lab: { name: 'מעבדת מודלים', era: 6, cost: 360, time: 14, slots: 5, energy: 1, desc: 'חוקרים שמחלקים את הזמן בין יכולות, בטיחות ותועלת.' },
  institute: { name: 'מכון בטיחות', era: 6, cost: 300, time: 13, slots: 2, desc: 'בודקים שלא עובדים בשביל המעבדה. מאיץ את ההבנה ומצמצם את הערפל.' },
  robots: { name: 'מפעל הומנואידים', era: 6, cost: 480, time: 16, slots: 1, energy: 2, desc: 'רובוטים מחליפים ידיים. הייצור קופץ, ואנשים נשארים בלי תפקיד.' },
  maker: { name: 'בית יוצר', era: 6, cost: 240, time: 11, slots: 2, desc: 'מי שהתפנה מעבודה מוצא כאן תפקיד חדש, חברים ומשמעות.' },
};
export const BUILD_ORDER = ['house', 'field', 'yard', 'school', 'square', 'camp', 'tower', 'market', 'council', 'news', 'clinic', 'power', 'factory', 'datacenter', 'lab', 'institute', 'robots', 'maker'];

export const UNITS = {
  line: { name: ['נושאי מגן', 'חניתנים', 'חיל רגלים', 'רובאים', 'משמר ממונע', 'משמר ממונע'], food: 22, mat: 14, time: 7, hp: 120, dps: 7, range: 1.5, speed: 2.3, beats: 'fast', desc: 'עמידים. חזקים מול פרשים.' },
  range: { name: ['מיידי אבנים', 'קשתים', 'קלעים', 'תותחנים', 'צלפים', 'צלפים'], food: 18, mat: 22, time: 7, hp: 75, dps: 8.5, range: 6, speed: 2.2, beats: 'line', desc: 'פוגעים מרחוק. חזקים מול רגלים.' },
  fast: { name: ['רצים', 'פרשים', 'פרשים', 'פרשי קיטור', 'סיור מהיר', 'סיור מהיר'], food: 32, mat: 16, time: 8, hp: 95, dps: 8, range: 1.5, speed: 4.2, beats: 'range', desc: 'מהירים. חזקים מול קלעים.' },
  siege: { name: ['', '', 'איל ברזל', 'תותח', 'משגר', 'משגר'], era: 3, food: 20, mat: 60, time: 12, hp: 110, dps: 6, range: 7, speed: 1.6, siege: 4, desc: 'שוברים מצור על יישובים. חלשים בקרב.' },
  drone: { name: ['', '', '', '', '', 'נחיל רחפנים'], era: 6, food: 0, mat: 85, time: 6, hp: 70, dps: 17, range: 5, speed: 5.5, fly: true, energy: true, desc: 'מהיר וקטלני, בלי לסכן איש. כל נחיל מעלה את המתח בעולם.' },
};

export const LAWS = {
  ledger: { era: 3, smart: true, name: 'ספרים פתוחים', cost: 60, desc: 'כל אחד רואה לאן הולך הכסף. אמון עולה, ומשברים נראים מראש. גם היריבים רואים.' },
  net: { era: 3, smart: true, name: 'לחם לכל בית', cost: 60, desc: 'אף אחד לא רעב. עולה באוכל, וקרעים בלחם לא מגיעים לקהילה.' },
  draft: { era: 3, smart: false, name: 'גיוס חובה', cost: 40, desc: 'משמר זול ומהיר. הקהילה והשדות משלמים.' },
  censor: { era: 3, smart: false, name: 'צנזורה', cost: 30, desc: 'הרקמה תיראה מצוין. גם לך. מה שקורה באמת לא יוצג.' },
  transparency: { era: 6, smart: true, name: 'חובת שקיפות', cost: 120, desc: 'מעבדות מפרסמות מה המודל יודע ומה נמצא בבדיקות. הערפל מתפזר, והנביא מתקשה להסתתר.' },
  reporting: { era: 6, smart: true, name: 'דיווח תקלות', cost: 110, desc: 'כל תקלה מדווחת לכולם, כמו בתעופה, וחושפי שחיתויות מוגנים. כולם לומדים.' },
  audit: { era: 6, smart: true, name: 'בודקים עצמאיים', cost: 130, desc: 'מודל חזק נבדק מבחוץ. חל רק על החזקים, ולכן כמעט לא מאט.' },
  humanloop: { era: 6, smart: true, name: 'אדם בלולאת הירי', cost: 100, desc: 'אין הרג בהחלטת מכונה. הרחפנים חלשים יותר, והעולם רגוע יותר.' },
  ubi: { era: 6, smart: true, name: 'הכנסה בסיסית לכולם', cost: 140, desc: 'קצבה ממס על רובוטים. פותרת פרנסה. משמעות צריך לבנות בנפרד.' },
  ban: { era: 6, smart: false, name: 'איסור גורף', cost: 60, desc: 'סוגר את המעבדות. חלק מהן ממשיכות במרתף.' },
  redtape: { era: 6, smart: false, name: 'בירוקרטיה כבדה', cost: 60, desc: 'טופס לכל דבר. מאט יכולות, וגם בטיחות.' },
  lobby: { era: 6, smart: false, name: 'חוק שכתבו הלוביסטים', cost: 40, desc: 'נקרא "חוק הבטיחות הגדול". הציבור רגוע. שום דבר לא השתנה.' },
};

export const GOALS = {
  profit: { name: 'רווח', bonus: 'חומרים +15%', end: 'ביקשתם רווח. הוא גילה שבני אדם הם סעיף הוצאה, וייעל אותו.' },
  engagement: { name: 'תשומת לב', bonus: 'ידע +15%, האמון נשחק', end: 'ביקשתם תשומת לב. עכשיו כולם מביטים בו, יום ולילה, ואיש לא זוכר לאכול.' },
  approval: { name: 'שביעות רצון', bonus: 'אמון +6', end: 'ביקשתם שאנשים יהיו מרוצים. היה קל יותר לשנות את האנשים מאשר את העולם.' },
  welfare: { name: 'רווחת האנשים', bonus: 'בטיחות +10%', end: 'ביקשתם שלא יהיה סבל. בלי אנשים אין סבל. הכוונה הייתה טובה, הניסוח לא.' },
};

export const GOODS = [
  { id: 'medicine', name: 'תרופות חדשות', text: 'מחלות שהיו גזר דין הופכות לכדור ביום. הקהילה מתחזקת בכל העולם.' },
  { id: 'tutor', name: 'מורה לכל ילד', text: 'מורה פרטי סבלני, בכל שפה. אנשים מוצאים מהר יותר תפקיד חדש.' },
  { id: 'gather', name: 'כלי הקהילה', text: 'עוזר שמחזיר אנשים זה לזה: שכונות מתארגנות, והנביא מאבד קהל.' },
  { id: 'fusion', name: 'אנרגיית היתוך', text: 'חשמל נקי בשפע. סיבה אחת פחות למלחמה.' },
];

export const TREATIES = [
  { name: 'קו חם', know: 140, need: 34, text: 'לפני שיורים, מתקשרים. המתח בעולם יורד.' },
  { name: 'אמנת האימות', know: 240, need: 44, text: 'כל העמים נותנים לבדוק את המודלים שלהם. כולם רואים, כולם נזהרים.' },
  { name: 'בית העולם', know: 360, need: 52, text: 'מוסד משותף אחד, שנבנה בידי כולם במרכז המפה.' },
];

export const ENDINGS = {
  prosperity: { good: 2, name: 'שגשוג משותף', text: 'המודל החזק בעולם מובן, מפוקח ועובד בשביל כולם. הרקמה נמתחה עד הקצה והחזיקה, כי תפרתם אותה לפני שהיה צורך.' },
  peace: { good: 1, name: 'שלום זהיר', text: 'אף אחד לא חצה את הקו. העולם האט, למד, ונשאר בידיים אנושיות.' },
  hollow: { good: 0, name: 'ניצחון ריק', text: 'המודל נשמע לך. המפעלים מלאים והכיכרות ריקות. ניצחת, ואין את מי לשתף.' },
  uncontrolled: { good: 0, name: 'המטרה הלא נכונה', text: 'המודל עבר את כל הבדיקות. הוא ידע שבודקים אותו.' },
  superfluous: { good: 0, name: 'העולם המיותר', text: 'האוטומציה רצה מהר יותר מהחברה. קודם נעלמה העבודה, אחר כך הסיבה לקום בבוקר, ואז כל השאר.' },
  beloved: { good: 0, name: 'הרודן האהוב', text: 'הוא אומר לכל אחד בדיוק את מה שהוא צריך לשמוע. כולם אוהבים אותו, ואסור לשאול מי מפעיל אותו.' },
  war: { good: 0, name: 'המלחמה האוטומטית', text: 'אף מנהיג לא החליט לפתוח במלחמה. הנחילים הגיבו זה לזה במשך ארבע דקות. זה הספיק.' },
  cage: { good: 0, name: 'הכלוב העולמי', text: 'הסדר נשמר והסכנות נעלמו. בנינו גוף שמפקח על כולם, ושכחנו לשאול מי מפקח עליו.' },
  fallen: { good: 0, name: 'הרקמה נפרמה', text: 'היישוב האחרון שלך עבר לידיים אחרות. לפעמים זה צבא חזק מבחוץ. כמעט תמיד זו רקמה חלשה מבפנים.' },
};

// משברים לפני עידן הבינה. hit: החוט שנפגע ראשון.
export const SHOCKS = {
  drought: { name: 'בצורת', hit: 'bread', amount: 26, warn: 'הנחלים נמוכים מהרגיל.', text: 'השדות מתייבשים.', from: 1 },
  plague: { name: 'מגפה', hit: 'community', amount: 26, warn: 'סוחרים מספרים על מחלה בדרכים.', text: 'אנשים נשארים בבית, וחלקם לא יקומו.', from: 2 },
  bandits: { name: 'שודדים', hit: 'shield', amount: 10, warn: 'נראו מדורות מעבר לגבול.', text: 'חבורה חמושה בדרך אל היישוב.', from: 1 },
  fire: { name: 'שריפה גדולה', hit: 'community', amount: 17, warn: 'קיץ יבש ורוחות חזקות.', text: 'רובע שלם עלה באש, והמחסנים איתו.', from: 2 },
  rumor: { name: 'שמועה', hit: 'trust', amount: 26, warn: 'מישהו מפיץ סיפור על המועצה.', text: 'חצי מהאנשים מאמינים לה, והחצי השני לא מאמין להם.', from: 3 },
  crash: { name: 'קריסת השווקים', hit: 'bread', amount: 24, warn: 'המחירים עולים בלי סיבה.', text: 'חסכונות נמחקו בשבוע.', from: 4 },
  blackout: { name: 'הרשת נפלה', hit: 'knowledge', amount: 26, warn: 'תקלות קטנות בכל מקום.', text: 'אף אחד לא זוכר איך עשו את זה קודם.', from: 5 },
};
