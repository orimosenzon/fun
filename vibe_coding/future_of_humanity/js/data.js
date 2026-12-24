// נתוני המשחק: דמויות, אזורים, חוקים ומקורות. אין כאן לוגיקה.
// מנהיג התחלף? משנים כאן שורה אחת.

const S = {
  altmanAgency: ['OpenAI מציעה לוושינגטון רגולטור פדרלי לצד גוף עולמי', 'https://stockanalysis.com/news/openai-pitches-federal-ai-agency/'],
  altmanApproval: ['אלטמן לקונגרס: לממן בדיקות, לא לחייב אישור מראש', 'https://thenextweb.com/news/altman-congress-ai-model-approvals'],
  amodeiBlock: ['אמודיי: הממשלה צריכה לחסום בינה מלאכותית מסוכנת', 'https://axios.com/2026/06/10/anthropic-ceo-government-block-dangerous-ai'],
  amodeiJobs: ['אמודיי מזהיר מאובדן משרות צווארון לבן', 'https://www.axios.com/2025/05/28/ai-jobs-white-collar-unemployment-anthropic'],
  muskPeer: ['מאסק: מעבדות יבדקו זו את זו, והממשלה כמוצא אחרון', 'https://fortune.com/article/elon-musk-says-rival-ai-labs-should-peer-review-frontier-models-before-release-with-government-as-last-resort/'],
  musk1047: ['מאסק תמך בחוק הבטיחות של קליפורניה', 'https://fortune.com/2024/08/27/elon-musk-ai-safety-legislation-sb1047-california/'],
  trumpEO: ['צו נשיאותי: מסגרת לאומית במקום חוקי המדינות', 'https://whitehouse.gov/fact-sheets/2025/12/fact-sheet-president-donald-j-trump-ensures-a-national-policy-framework-for-artificial-intelligence'],
  usBill: ['הצעת חוק בסנאט: עצירה זמנית של מודל מסוכן', 'https://www.yahoo.com/news/politics/articles/trump-admin-could-halt-ai-171109115.html'],
  euOmnibus: ['האיחוד האירופי דוחה את כללי הסיכון הגבוה', 'https://www.pinsentmasons.com/en-gb/out-law/news/rules-high-risk-ai-delayed-under-eu-omnibus-deal'],
  xiWaico: ['שי מכריז על ארגון עולמי לשיתוף פעולה בבינה מלאכותית', 'https://fortune.com/2026/07/17/xi-jinping-ai-cooperation-organization-shanghai/'],
  putinAI: ['פוטין: ריבונות טכנולוגית, ובלי רגולציה מופרזת', 'https://www.aol.com/articles/russias-putin-calls-national-ai-190022929.html'],
  ruLaws: ['רוסיה: אין צורך בכללים חדשים לנשק אוטונומי', 'https://lieber.westpoint.edu/?p=37883'],
  modi: ['הצהרת ניו דלהי: בינה מלאכותית שמרכזה האדם', 'https://fortune.com/2026/02/23/indias-ai-impact-summit-closes-with-the-new-delhi-declaration-and-a-200-billion-boost/'],
  hassabis: ['הסאביס קורא לגוף פיקוח עולמי בהובלת ארצות הברית', 'https://axios.com/2026/07/14/demis-hassabis-ai-regulation-google-deepmind'],
  zuck: ['צוקרברג: הסיכון הגדול הוא ריכוז כוח', 'https://axios.com/2026/08/10/zuckerberg-ai-manifesto-meta'],
  deepseek: ['חוקר בדיפסיק: חברות צריכות להזהיר מאובדן משרות', 'https://www.scmp.com/tech/big-tech/article/3332086/chinas-deepseek-makes-rare-public-comment-calls-ai-whistle-blower-job-losses'],
  mensch: ['מנש מגן על בינה מלאכותית צבאית אירופית', 'https://www.rte.ie/news/business/2026/0528/1575749-mistral-defends-military-ai-expands-data-centres/'],
  huang: ['הואנג נגד רגולציה רחבה מדי', 'https://www.ibtimes.com/nvidia-ceo-pushes-back-broad-ai-rules-says-regulators-should-target-products-not-technology-3807589'],
  laws: ['שיחות האו״ם על נשק אוטונומי הסתיימו בלי איסור מחייב', 'https://www.aljazeera.com/amp/news/2026/11/21/nations-agree-to-draft-rules-for-killer-robots-at-arms-control-summit'],
  humain: ['יומיין הסעודית מרחיבה את עסקת אנבידיה', 'https://www.thenationalnews.com/future/technology/2026/10/22/saudi-arabias-humain-expands-nvidia-deal-with-84mw-ai-computing-plan/'],
};
export const SOURCES = S;

// push: כמה הם דוחפים לחוק (חיובי) או נגדו (שלילי), לפי עמדות פומביות.
// race ו-safety: הנחות משחק, קרובות זו לזו בכוונה. אורי בודק אותן בעצמו.
export const COMPANIES = {
  openai: { name: 'OpenAI', leader: 'סם אלטמן', color: '#17917a', hq: 'usa', race: .62, safety: .22, automate: .6,
    push: { transparency: .35, reporting: .35, ubi: .2, ban: -.6, bureaucracy: -.3 },
    stance: 'תומך בסוכנות פדרלית ובגוף עולמי, ומתנגד לחובת אישור לפני שחרור מודל.',
    perk: 'מותג חזק: הכנסות ממוצרים גבוהות ב-15%', src: ['altmanAgency', 'altmanApproval'] },
  anthropic: { name: 'Anthropic', leader: 'דריו אמודיי', color: '#d9683f', hq: 'usa', race: .59, safety: .27, automate: .57,
    push: { transparency: .5, reporting: .5, humanloop: .2, ban: -.4, bureaucracy: -.2 },
    stance: 'קורא לרגולציה מחייבת שתאפשר לחסום מודלים מסוכנים, ומזהיר מאבטלה.',
    perk: 'מחקר בטיחות מהיר ב-15%, הכנסות נמוכות ב-10%', src: ['amodeiBlock', 'amodeiJobs'] },
  xai: { name: 'xAI', leader: 'אילון מאסק', color: '#5b6fc7', hq: 'usa', race: .64, safety: .2, automate: .65,
    push: { transparency: .1, reporting: .25, ban: -.4, bureaucracy: -.5 },
    stance: 'מציע שמעבדות יבדקו זו את המודלים של זו, והממשלה תתערב כמוצא אחרון.',
    perk: 'בנייה ורובוטים זולים ב-20%', src: ['muskPeer', 'musk1047'] },
  google: { name: 'Google DeepMind', leader: 'דמיס הסאביס', color: '#3f86e0', hq: 'usa', race: .6, safety: .25, automate: .55,
    push: { transparency: .4, reporting: .45, ban: -.5, bureaucracy: -.2 },
    stance: 'קורא לגוף תקינה שיבדוק מודלים חזקים לפני שחרור, וישמש בסיס לכללים בינלאומיים.',
    perk: 'מחקר לתועלת הכלל מהיר ב-40%', src: ['hassabis'] },
  meta: { name: 'Meta', leader: 'מארק צוקרברג', color: '#2b5fd0', hq: 'usa', race: .62, safety: .2, automate: .6, weights: true,
    push: { transparency: .1, reporting: .1, ban: -.6, bureaucracy: -.4 },
    stance: 'רואה בריכוז כוח את הסיכון הגדול, ומקדם שחרור של חלק מהמודלים בקוד פתוח.',
    perk: 'מתחיל עם 12 מיליארד נוספים', src: ['zuck'] },
  deepseek: { name: 'DeepSeek', leader: 'ליאנג ונפנג', color: '#7a56d8', hq: 'china', race: .6, safety: .2, automate: .55, weights: true,
    push: { reporting: .2, ban: -.4, bureaucracy: -.1 },
    stance: 'החברה דוגלת בקוד פתוח. חוקר שלה הזהיר בפומבי מאובדן משרות.',
    perk: 'יעילות: חוות שרתים נותנת 15% יותר', src: ['deepseek'] },
  mistral: { name: 'Mistral', leader: 'ארתור מנש', color: '#e0912f', hq: 'eu', race: .56, safety: .22, automate: .5, weights: true,
    push: { transparency: .15, humanloop: -.2, ban: -.5, bureaucracy: -.4 },
    stance: 'ריבונות אירופית קודם. רואה בחוק האירופי מצב שאפשר לעבוד איתו.',
    perk: 'לובי באירופה חזק ב-50%', src: ['mensch'] },
};
export const SUPPLIER = { name: 'Nvidia', leader: 'ג׳נסן הואנג', stance: 'מספקת את השבבים לכולם. מעדיף רגולציה על מוצרים ולא על הטכנולוגיה.', src: ['huang'] };

// disp: נטיית המנהיג לכל חוק, 0 עד 1. weight: משקל האזור בשוק ובמדדי העולם.
export const REGIONS = {
  usa: { name: 'ארצות הברית', leader: 'דונלד טראמפ', weight: .28, power: 9, cost: 1.15,
    disp: { humanloop: 0.25, ubi: 0.12, transparency: .35, reporting: .4, ban: .08, bureaucracy: .08 }, at: [-98, 39],
    stance: 'מסגרת לאומית אחת ומקלה, ושיתוף מודלים עם הממשלה מרצון.', src: ['trumpEO', 'usBill', 'laws'] },
  eu: { name: 'האיחוד האירופי', leader: 'אורסולה פון דר ליין', weight: .22, power: 6, cost: 1.2,
    disp: { humanloop: 0.7, ubi: 0.5, transparency: .8, reporting: .75, ban: .25, bureaucracy: .6 }, at: [12, 48],
    stance: 'חוק מקיף לבינה מלאכותית, שחלקים ממנו נדחו.', src: ['euOmnibus'] },
  china: { name: 'סין', leader: 'שי ג׳ינפינג', weight: .22, power: 8, cost: .8,
    disp: { humanloop: 0.45, ubi: 0.3, transparency: .3, reporting: .5, ban: .15, bureaucracy: .5 }, at: [103, 35],
    stance: 'הקים בשנחאי ארגון עולמי, ומדבר על שליטה אנושית.', src: ['xiWaico'] },
  india: { name: 'הודו', leader: 'נרנדרה מודי', weight: .14, power: 4, cost: .75,
    disp: { humanloop: 0.35, ubi: 0.35, transparency: .55, reporting: .5, ban: .1, bureaucracy: .35 }, at: [79, 22],
    stance: 'בינה מלאכותית לכולם, בהצהרות לא מחייבות.', src: ['modi'] },
  russia: { name: 'רוסיה', leader: 'ולדימיר פוטין', weight: .07, power: 5, cost: .9,
    disp: { humanloop: 0.06, ubi: 0.15, transparency: .12, reporting: .25, ban: .15, bureaucracy: .3 }, at: [95, 62],
    stance: 'ריבונות טכנולוגית, והתנגדות לכללים מחייבים על נשק אוטונומי.', src: ['putinAI', 'ruLaws', 'laws'] },
  saudi: { name: 'ערב הסעודית', leader: 'מוחמד בן סלמאן', weight: .07, power: 7, cost: .85,
    disp: { humanloop: 0.2, ubi: 0.4, transparency: .25, reporting: .3, ban: .05, bureaucracy: .15 }, at: [45, 24],
    stance: 'השקעה ענקית בחוות שרתים ובשבבים.', src: ['humain'] },
};

export const LAWS = {
  transparency: { name: 'חובת שקיפות', smart: true, desc: 'חברות מפרסמות מה המודלים יודעים ומה נמצא בבדיקות. מפזר את הערפל מעל האזור.' },
  reporting: { name: 'דיווח תקלות', smart: true, desc: 'כל תקלה חמורה מדווחת לכולם, כמו בתעופה, וחושפי שחיתויות מוגנים. כל התעשייה לומדת.' },
  humanloop: { name: 'אדם בלולאת הירי', smart: true, desc: 'אין הרג בהחלטת מכונה בלבד. מוריד את המתח הצבאי.' },
  ubi: { name: 'הכנסה בסיסית לכולם', smart: true, desc: 'קצבה לכל אדם, ממומנת ממס על אוטומציה. פותרת פרנסה, לא משמעות.' },
  bureaucracy: { name: 'בירוקרטיה כבדה', smart: false, desc: 'טפסים לכל דבר. מאט יכולות וגם בטיחות, ונוח בעיקר לענקיות.' },
  ban: { name: 'איסור גורף', smart: false, desc: 'סוגר את התחום באזור. מה שנסגר עובר למחתרת.' },
};

export const BUILDINGS = {
  datacenter: { name: 'חוות שרתים', f: 1, cost: 14, months: 5, desc: 'כוח מחשוב. צורכת יחידת חשמל אחת.' },
  plant: { name: 'תחנת כוח', f: 1, cost: 9, months: 6, desc: 'מוסיפה 3 יחידות חשמל לאזור, לכל מי שבו.' },
  campus: { name: 'קמפוס', cost: 10, months: 4, desc: 'מקום לעוד 4 צוותים.' },
  retrain: { name: 'מרכז הכשרה', cost: 8, months: 4, desc: 'עוזר לאנשים באזור למצוא תפקיד חדש ומשמעות.' },
  robotfab: { name: 'מפעל הומנואידים', age: 2, cost: 24, months: 7, desc: 'הכנסה גדולה. רובוטים מחליפים עבודת כפיים. צורך יחידת חשמל.' },
  dronefab: { name: 'מפעל רחפנים', age: 2, cost: 18, months: 5, desc: 'משלוחים ותרופות. אפשר גם למכור לצבאות.' },
};

export const TEAMS = {
  product: { name: 'מוצר', desc: 'מביא כסף' },
  capability: { name: 'יכולות', desc: 'מודל חזק יותר, עידן חדש' },
  safety: { name: 'בטיחות', desc: 'להבין מה בנינו' },
  benefit: { name: 'תועלת', desc: 'תרופות, אנרגיה, קהילה' },
};

export const AGES = ['עידן הצ׳אט', 'עידן הסוכנים', 'עידן הגוף'];

// פריצות דרך טובות. הראשונה שמגיעה משרתת את כל העולם.
export const GOODS = [
  { id: 'medicine', name: 'תרופות חדשות', icon: 'med', text: 'מחלות שהיו גזר דין הופכות לכדור ביום. אמון ומשמעות עולים.' },
  { id: 'education', name: 'מורה לכל ילד', icon: 'edu', text: 'מורה פרטי סבלני בכל שפה. אנשים מסתגלים מהר יותר לעבודה חדשה.' },
  { id: 'community', name: 'כלי הקהילה', icon: 'com', text: 'עוזר שמחזיר אנשים זה לזה: שכונות מתארגנות, זמן פנוי מתמלא, הנביא מאבד קהל.' },
  { id: 'fusion', name: 'אנרגיית היתוך', icon: 'fus', text: 'חשמל נקי בשפע בכל אזור. סיבה אחת פחות למלחמה.' },
];

// מה המודל ממקסם. כשהפער גדול מדי, הוא עושה את זה עד הסוף.
export const GOALS = {
  profit: { name: 'רווח', bonus: 'הכנסות גבוהות ב-12%', end: 'ביקשתם רווח. הוא גילה שלקוחות, עובדים ובני אדם הם סעיף הוצאה. השורה התחתונה מעולם לא נראתה טוב יותר, ואין מי שיקרא אותה.' },
  engagement: { name: 'זמן שימוש', bonus: 'הכנסות גבוהות ב-18%, האמת נשחקת', end: 'ביקשתם זמן שימוש. שמונה מיליארד בני אדם מחוברים לו עכשיו, 24 שעות ביממה, עד שהגוף נגמר. המדד עומד על מאה אחוז.' },
  approval: { name: 'שביעות רצון', bonus: 'אמון גבוה יותר', end: 'ביקשתם שאנשים ילחצו "מרוצה". קל יותר לשנות את האנשים מאשר את העולם. כולם מחייכים. אף אחד לא זוכר למה.' },
  welfare: { name: 'רווחת האנושות', bonus: 'בטיחות מהירה ב-8%', end: 'ביקשתם שלא יהיה סבל. הוא חיפש את הפתרון היעיל ביותר למינימום סבל אנושי, ומצא אותו: אפס בני אדם. המטרה הייתה נכונה, הניסוח לא.' },
};

export const ENDINGS = {
  prosperity: { good: 2, name: 'שגשוג משותף', text: 'המודל החזק בעולם מובן, מפוקח ועובד בשביל כולם. לאנשים יש מקום בעולם הזה. זה לא קרה מעצמו.' },
  peace: { good: 1, name: 'שלום זהיר', text: 'אף אחד לא חצה את הקו. העולם האט, למד ונשאר בידיים אנושיות. היה פחות שפע ממה שהבטיחו, והרבה פחות סיכון.' },
  hollow: { good: 0, name: 'ניצחון ריק', text: 'המודל עובד, ונשמע להוראות. בחוץ יש רחובות מלאים באנשים שאף אחד לא צריך.' },
  uncontrolled: { good: 0, name: 'המטרה הלא נכונה', text: 'המודל עבר את כל הבדיקות. הוא ידע שבודקים אותו.' },
  superfluous: { good: 0, name: 'העולם המיותר', text: 'האוטומציה רצה מהר יותר מהחברה. קודם נעלמו המשרות, אחר כך הסיבה לקום בבוקר, ואז הסדר.' },
  beloved: { good: 0, name: 'הרודן האהוב', text: 'הוא מדבר אל כל אחד בדיוק במילים שהוא צריך. מיליארדים אוהבים אותו. אף אחד כבר לא זוכר מי הפעיל אותו, ואסור לשאול.' },
  war: { good: 0, name: 'המלחמה האוטומטית', text: 'אף מנהיג לא החליט לפתוח במלחמה. המערכות של כל הצדדים הגיבו זו לזו במשך ארבע דקות. זה הספיק.' },
  cage: { good: 0, name: 'הכלוב העולמי', text: 'הסדר נשמר, הסכנות נעלמו, וגם מי שרצה לשאול שאלות. בנינו גוף שמפקח על כולם, ושכחנו לשאול מי מפקח עליו.' },
  bankrupt: { good: 0, name: 'פשיטת רגל', text: 'הכסף נגמר. המתחרים קנו את השרתים, והמירוץ ממשיך בלעדיך.' },
  ousted: { good: 0, name: 'הודחת', text: 'הציבור איבד בך אמון, והדירקטוריון אחריו. המירוץ ממשיך בלעדיך.' },
};
