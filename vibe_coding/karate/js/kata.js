// kata.js: מנוע הקאטות. קוד טהור (בלי three) כדי שאפשר לבדוק אותו ב-node.
// קאטה היא רשימת תנועות. כל תנועה אומרת: באיזו עמידה, לאיזה כיוון, איזו רגל זזה, ומה עושה כל יד.
// המנוע מחשב ממנה תנוחה מלאה (בפורמט של body.js) במערכת הצירים של הדוג'ו:
// x אל החזית (שומן), z ימינה, y למעלה. הכיוון F הוא הכיוון שאליו עומדים בתחילת הקאטה.

import { D2R, Ry, mv, add, sub, dot, norm, mul, chestOf, clonePose, solidify, solve } from './body.js';

import { interpolate, smooth, snap, mix, plant, punchTarget } from './motion.js';

const PI = Math.PI;
export const DIR = { F: 0, FR: 45, R: 90, BR: 135, B: 180, BL: -135, L: -90, FL: -45 };

// ---------- עמידות ----------
// מוגדרות לרגל שמאל מובילה (lead=L), מבט אל +x. fr היא הרגל המובילה, bk השנייה.
// [x, z] מיקום הקרסול יחסית למרכז העמידה. yaw זווית כף הרגל (חיובי = ימינה), pt הרמת עקב, lift גובה הקרסול.
// h גובה האגן, px הסטת האגן קדימה, hip סיבוב האגן ברירת מחדל, kn כיווני הברכיים [קדימה, הצידה כלפי חוץ].
// he/en/ja: שמות.
export const STANCE = {
  zen: { he: 'זנקוטסו־דאצ׳י', ja: 'zenkutsu-dachi', fr: [0.46, -0.14], bk: [-0.46, 0.14], frYaw: 0, bkYaw: 40, h: 0.745, px: 0.07, lean: 4, kf: [1, -0.1], kb: [1, 0.045], hipH: 45, hipG: -12 },
  kok: { he: 'קוקוטסו־דאצ׳י', ja: 'kokutsu-dachi', fr: [0.36, -0.03], bk: [-0.35, 0.05], frYaw: 0, bkYaw: 88, h: 0.735, px: -0.25, lean: 0, kf: [1, -0.05], kb: [1, 0.02], hipH: 65, hipG: 20, hip0: 65 },
  kiba: { he: 'קיבה־דאצ׳י', ja: 'kiba-dachi', fr: [0, -0.40], bk: [0, 0.40], frYaw: 4, bkYaw: -4, h: 0.725, px: 0, lean: 0, kf: [1, .38], kb: [1, .38], side: true },
  shiko: { he: 'שיקו־דאצ׳י', ja: 'shiko-dachi', fr: [0, -0.42], bk: [0, 0.42], frYaw: -40, bkYaw: 40, h: 0.69, px: 0, lean: 0, kf: [0.4, 0.95], kb: [0.4, 0.95], side: true },
  neko: { he: 'נקו־אשי־דאצ׳י', ja: 'nekoashi-dachi', fr: [0.30, -0.05], bk: [-0.04, 0.07], frYaw: 0, bkYaw: 35, frPt: 32, frLift: 0.045, h: 0.735, px: -0.05, lean: 0, kf: [1, 0], kb: [0.6, 0.7], hipH: 45, hipG: 10, hip0: 45 },
  fudo: { he: 'פודו־דאצ׳י', ja: 'fudo-dachi', fr: [0.42, -0.17], bk: [-0.42, 0.17], frYaw: -12, bkYaw: 45, h: 0.705, px: 0, lean: 0, kf: [1, 0.35], kb: [0.4, 0.9], hipH: 40, hipG: 0, hip0: 30 },
  hangetsu: { he: 'הנגטסו־דאצ׳י', ja: 'hangetsu-dachi', fr: [0.34, -0.17], bk: [-0.34, 0.17], frYaw: 25, bkYaw: -8, h: 0.77, px: 0.0, lean: 0, kf: [1, -0.35], kb: [1, -0.25], hipH: 25, hipG: -10, hip0: 20 },
  heisoku: { he: 'הייסוקו־דאצ׳י', ja: 'heisoku-dachi', fr: [0, -0.055], bk: [0, 0.055], frYaw: 0, bkYaw: 0, h: 0.945, px: 0, lean: 0, kf: [1, 0], kb: [1, 0], side: true },
  musubi: { he: 'מוסובי־דאצ׳י', ja: 'musubi-dachi', fr: [0, -0.06], bk: [0, 0.06], frYaw: -27, bkYaw: 27, h: 0.945, px: 0, lean: 0, kf: [1, 0.3], kb: [1, 0.3], side: true },
  hachiji: { he: 'האצ׳יג׳י־דאצ׳י', ja: 'hachiji-dachi', fr: [0, -0.17], bk: [0, 0.17], frYaw: -15, bkYaw: 15, h: 0.935, px: 0, lean: 0, kf: [1, 0.2], kb: [1, 0.2], side: true },
  heiko: { he: 'הייקו־דאצ׳י', ja: 'heiko-dachi', fr: [0, -0.15], bk: [0, 0.15], frYaw: 0, bkYaw: 0, h: 0.935, px: 0, lean: 0, kf: [1, 0.1], kb: [1, 0.1], side: true },
  teiji: { he: 'טייג׳י־דאצ׳י', ja: 'teiji-dachi', fr: [0.24, -0.03], bk: [-0.04, 0.05], frYaw: 0, bkYaw: 80, h: 0.925, px: -0.03, lean: 0, kf: [1, 0], kb: [0.3, 1], hip0: 50, hipH: 50, hipG: 10 },
  // קוסה־דאצ'י בקפיצה קדימה (הייאן יודאן): הרגל המובילה נטועה, השנייה משוכלת מאחוריה על כרית כף הרגל
  kosa: { he: 'קוסה־דאצ׳י', ja: 'kosa-dachi', fr: [0.10, 0.02], bk: [-0.14, -0.07], frYaw: 0, bkYaw: 35, bkPt: 45, bkLift: 0.05, h: 0.70, px: 0.02, lean: 8, kf: [1, -0.1], kb: [0.8, -0.5] },
  // צעד שיכול הצידה (טקי): הרגל המובילה חוצה מלפנים אל הצד של השנייה
  kosaY: { he: 'קוסה־דאצ׳י', ja: 'kosa-dachi', fr: [0.03, 0.08], bk: [0, -0.08], frYaw: 15, bkYaw: -10, h: 0.75, px: 0, lean: 0, kf: [1, 0.3], kb: [1, -0.3], side: true },
  // עמידת עגור על רגל אחת: הרגל המובילה מורמת אל ברך הרגל התומכת
  tsuru: { he: 'צורו־אשי־דאצ׳י', ja: 'tsuru-ashi-dachi', fr: [0.07, 0.02], bk: [0, 0.07], frYaw: 0, bkYaw: 0, frPt: 55, frLift: 0.40, h: 0.90, px: 0, lean: 0, kf: [1, -0.3], kb: [1, 0], side: true, oneLeg: true },
  // עמידה זקופה כללית לתנועות ביניים
  shizen: { he: 'שיזנטאי', ja: 'shizentai', fr: [0, -0.15], bk: [0, 0.15], frYaw: -10, bkYaw: 10, h: 0.935, px: 0, lean: 0, kf: [1, 0.2], kb: [1, 0.2], side: true },
  // ישיבה על ברך אחת (כמו באמפי): הברך האחורית על הרצפה
  hiza: { he: 'כריעה', ja: 'hiza-dachi', fr: [0.30, -0.12], bk: [-0.40, 0.12], frYaw: 0, bkYaw: 10, bkPt: 70, bkLift: 0.10, h: 0.50, px: 0.0, lean: 10, kf: [1, -0.1], kb: [0, -1], hip0: 30, hipH: 40, hipG: 0 },
  // שכיבה נמוכה על הרצפה (קוואנקו): הידיים על הרצפה
  fuse: { he: 'ירידה לרצפה', ja: 'fuse', fr: [0.12, -0.14], bk: [-0.70, 0.12], frYaw: 0, bkYaw: 20, bkPt: 40, bkLift: 0.03, h: 0.40, px: -0.05, lean: 55, kf: [1, -0.4], kb: [0, -1], hip0: 0 },
};

// ---------- טכניקות ידיים ----------
// כל פונקציה מקבלת s = -1 לשמאל או +1 לימין ומחזירה, במערכת "כיוון המטרה" (x קדימה, z ימינה), יחסית לחזה:
// h מיקום שורש כף היד, e כיוון המרפק, g [גלגול, פתוח]. p: תנוחת ההכנה של היד הזאת.
// o: מה עושה היד השנייה בהכנה (מקבלת את הצד שלה). pair: מה עושה היד השנייה בסיום (במקום היקיטה).
// hip: 'h' טכניקת חסימה (האנמי), 's' אגרוף (שומן). he/ja: שם להצגה.
const Y = { j: 0.24, c: -0.07, g: -0.40 };
const LVHE = { j: 'ג׳ודאן', c: 'צ׳ודאן', g: 'גדאן' };
const fwdOther = (s) => ({ h: [0.46, -0.06, 0], e: [0, -1, s * 0.3], g: [0, 0] });
const fwdOtherOpen = (s) => ({ h: [0.44, -0.10, 0], e: [0, -1, s * 0.3], g: [0, 1] });

export const ARM = {
  hiki: { he: '', hip: '' },
  hold: { he: '', hip: '' },
  tsuki: { he: 'צוקי', ja: 'tsuki', hip: 's', lv: true, f: (s, lv) => ({ h: [0.57, Y[lv], -s * 0.01], e: [0, -1, s * 0.3], g: [0, 0] }) },
  tate: { he: 'טטה־צוקי', ja: 'tate-zuki', hip: 's', lv: true, f: (s, lv) => ({ h: [0.55, Y[lv], -s * 0.01], e: [0, -1, s * 0.15], g: [PI / 2, 0] }) },
  ura: { he: 'אורה־צוקי', ja: 'ura-zuki', hip: 's', f: (s) => ({ h: [0.40, -0.16, -s * 0.0], e: [0, -1, s * 0.05], g: [PI, 0] }) },
  kagi: { he: 'קאגי־צוקי', ja: 'kagi-zuki', hip: '', body: true, f: (s) => ({ h: [0.24, -0.06, -s * 0.20], e: [0, -0.25, s * 1], g: [0, 0] }) },
  age: {
    he: 'אגה־אוקה', ja: 'age-uke', hip: 'h',
    f: (s) => ({ h: [0.27, 0.36, -s * 0.03], e: [0.25, -0.2, s * 1], g: [2.6, 0] }),
    p: (s) => ({ h: [0.30, -0.20, -s * 0.08], e: [0, -1, s * 0.5], g: [PI, 0] }),
    o: (s) => ({ h: [0.42, 0.06, -s * 0.02], e: [0, -1, s * 0.3], g: [0, 0] }),
  },
  soto: {
    he: 'אודה־אוקה מבחוץ פנימה', ja: 'soto ude-uke', hip: 'h',
    f: (s) => ({ h: [0.40, 0.03, s * 0.05], e: [0, -1, s * 0.15], g: [PI, 0] }),
    p: (s) => ({ h: [-0.08, 0.20, s * 0.36], e: [-0.5, -0.3, s * 1], g: [0, 0] }),
    o: fwdOther,
  },
  uchi: {
    he: 'אודה־אוקה', ja: 'ude-uke', hip: 'h',
    f: (s) => ({ h: [0.40, 0.03, s * 0.20], e: [0.1, -1, 0], g: [2.7, 0] }),
    p: (s) => ({ h: [0.12, -0.15, -s * 0.18], e: [0, -1, s * 1], g: [0, 0] }),
    o: fwdOther,
  },
  gedan: {
    he: 'גדאן־בראי', ja: 'gedan-barai', hip: 'h',
    f: (s) => ({ h: [0.44, -0.42, s * 0.15], e: [-0.4, 0.3, s * 0.8], g: [0, 0] }),
    p: (s) => ({ h: [0.08, 0.14, -s * 0.16], e: [0, -1, s * 0.3], g: [PI, 0] }),
    o: (s) => ({ h: [0.42, -0.32, 0], e: [0, -1, s * 0.3], g: [0, 0] }),
  },
  shuto: {
    he: 'שוטו־אוקה', ja: 'shuto-uke', hip: 'h', pair: 'shuto2',
    f: (s) => ({ h: [0.40, 0.03, s * 0.08], e: [0, -1, s * 0.1], g: [1.0, 1] }),
    p: (s) => ({ h: [0.04, 0.18, -s * 0.17], e: [0, -1, s * 0.3], g: [PI, 1] }),
    o: fwdOtherOpen,
  },
  shuto2: { he: '', hip: '', f: (s) => ({ h: [0.15, -0.17, s * 0.02], e: [-0.5, -0.4, s * 1], g: [PI, 1] }) },
  // מורוטה־אוקה: האגרוף השני תומך מתחת למרפק של היד החוסמת
  morote2: { he: '', hip: '', f: (s) => ({ h: [0.24, -0.14, -s * 0.13], e: [0, -1, s * 0.5], g: [PI / 2, 0] }) },
  // שוטו־אוצ׳י: מכת סכין מבחוץ פנימה בגובה הצוואר
  shutouchi: {
    he: 'שוטו־אוצ׳י', ja: 'shuto-uchi', hip: 's',
    f: (s) => ({ h: [0.50, 0.10, s * 0.02], e: [0, -1, s * 0.6], g: [PI, 1] }),
    p: (s) => ({ h: [-0.05, 0.20, s * 0.30], e: [-0.4, 0, s * 1], g: [0, 1] }),
  },
  // אורקן: מכת גב האגרוף, מהמרפק, אל הפנים
  uraken: {
    he: 'אורקן־אוצ׳י', ja: 'uraken-uchi', hip: '',
    f: (s) => ({ h: [0.40, 0.22, s * 0.02], e: [0.2, -0.3, s * 1], g: [PI / 2 + 0.3, 0] }),
    p: (s) => ({ h: [0.10, 0.02, -s * 0.10], e: [0, -0.3, s * 1], g: [PI / 2, 0] }),
  },
  tettsui: {
    he: 'טטסוי־אוצ׳י', ja: 'tettsui-uchi', hip: 's',
    f: (s) => ({ h: [0.46, -0.02, -s * 0.0], e: [0, -1, s * 0.6], g: [PI / 2, 0] }),
    p: (s) => ({ h: [-0.02, 0.28, s * 0.20], e: [0, 0, s * 1], g: [PI / 2, 0] }),
  },
  // אמפי: מכת מרפק
  empi: { he: 'מאה־אמפי', ja: 'mae-empi', hip: 's', f: (s) => ({ h: [0.10, -0.02, -s * 0.06], e: [1, -0.2, s * 0.1], g: [0, 0] }) },
  yokoEmpi: { he: 'יוקו־אמפי', ja: 'yoko-empi', hip: '', f: (s) => ({ h: [0.06, -0.04, s * 0.02], e: [0, -0.2, s * 1], g: [0, 0] }) },
  ageEmpi: { he: 'אגה־אמפי', ja: 'age-empi', hip: 's', f: (s) => ({ h: [0.05, 0.12, s * 0.02], e: [0.3, 1, s * 0.2], g: [PI / 2, 0] }) },
  ushiroEmpi: { he: 'אושירו־אמפי', ja: 'ushiro-empi', hip: '', f: (s) => ({ h: [0.02, -0.32, s * 0.24], e: [-1, 0, s * 0.2], g: [PI, 0] }) },
  nukite: { he: 'נוקיטה', ja: 'nukite', hip: 's', pair: 'osae', f: (s) => ({ h: [0.57, -0.07, -s * 0.01], e: [0, -1, s * 0.3], g: [PI / 2, 1] }) },
  osae: { he: 'אוסאה־אוקה', ja: 'osae-uke', hip: 'h', f: (s) => ({ h: [0.30, -0.22, -s * 0.03], e: [-0.3, -1, s * 0.9], g: [0, 1] }) },
  // כף יד פתוחה מקבלת (מטרה למרפק או לבעיטה)
  palm: { he: '', hip: '', f: (s) => ({ h: [0.36, 0.0, -s * 0.10], e: [0, -1, s * 0.6], g: [PI / 2, 1] }) },
  // כף יד פתוחה מורמת לצד (הייאן יודאן): מטרה לבעיטה ולאורקן
  palmSide: { he: '', hip: '', f: (s) => ({ h: [0.40, 0.08, s * 0.04], e: [0, -1, s * 0.4], g: [PI / 2, 1] }) },
  haishu: { he: 'האישו־אוקה', ja: 'haishu-uke', hip: 'h', f: (s) => ({ h: [0.38, 0.12, s * 0.12], e: [0, -1, s * 0.3], g: [PI / 2 + 0.4, 1] }), p: (s) => ({ h: [0.06, -0.18, -s * 0.16], e: [0, -1, s], g: [0, 1] }) },
  // יד פתוחה מעל המצח, גב היד כלפי חוץ (היד השנייה בהייאן יודאן)
  hitai: { he: '', hip: '', f: (s) => ({ h: [0.15, 0.36, s * 0.06], e: [0.3, -0.1, s * 1], g: [2.4, 1] }) },
  haito: { he: 'הייטו־אוצ׳י', ja: 'haito-uchi', hip: 's', f: (s) => ({ h: [0.46, 0.20, -s * 0.06], e: [0, -1, s * 0.5], g: [PI, 1] }), p: (s) => ({ h: [0.00, -0.30, s * 0.30], e: [0, -1, s], g: [PI, 1] }) },
  teisho: { he: 'טיישו', ja: 'teisho', hip: 's', f: (s) => ({ h: [0.50, -0.06, -s * 0.0], e: [0, -1, s * 0.3], g: [PI / 2, 1] }) },
  sukui: { he: 'סוקוי־אוקה', ja: 'sukui-uke', hip: 'h', f: (s) => ({ h: [0.40, -0.18, s * 0.04], e: [0, -1, s * 0.5], g: [PI, 1] }), p: (s) => ({ h: [0.30, -0.45, s * 0.20], e: [0, -1, s], g: [PI, 1] }) },
  nagashi: { he: 'נגשי־אוקה', ja: 'nagashi-uke', hip: '', f: (s) => ({ h: [0.22, 0.12, -s * 0.12], e: [0.2, -1, s * 0.8], g: [PI / 2, 1] }) },
  // ירידה לרצפה: כף היד על הרצפה
  floor: { he: '', hip: '', f: (s) => ({ h: [0.40, -0.80, s * 0.14], e: [-0.3, 0, s * 1], g: [0, 1] }) },
  // תנוחות פתיחה וסגירה
  yoi: { he: '', hip: '', f: (s) => ({ h: [0.16, -0.38, s * 0.12], e: [-0.5, 0, s * 1], g: [0, 0] }) },
  side: { he: '', hip: '', f: (s) => ({ h: [0.02, -0.38, s * 0.24], e: [-1, 0, s * 0.3], g: [PI / 2, 1] }) },
  // תנוחות שתי ידיים
  kakiwake: {
    he: 'קקיוואקה־אוקה', ja: 'kakiwake-uke', hip: '', two: true,
    f: (s) => ({ h: [0.36, 0.05, s * 0.23], e: [0, -1, s * 0.2], g: [2.85, 0] }),
    p: (s) => ({ h: [0.24, -0.16, -s * 0.06], e: [0, -1, s], g: [0, 0] }),
  },
  jujiG: {
    he: 'ג׳וג׳י־אוקה גדאן', ja: 'gedan juji-uke', hip: '', two: true,
    f: (s) => ({ h: [0.42 + s * 0.02, -0.36 + s * 0.045, -s * 0.03], e: [0, -1, s * 0.4], g: [0, 0] }),
  },
  jujiJ: {
    he: 'ג׳וג׳י־אוקה ג׳ודאן', ja: 'jodan juji-uke', hip: '', two: true,
    f: (s) => ({ h: [0.30 + s * 0.048, 0.32, -s * 0.04], e: [0.3, -0.4, s * 1], g: [2.4, 1] }),
  },
  morote: { he: 'מורוטה־צוקי', ja: 'morote-zuki', hip: '', two: true, lv: true, f: (s, lv) => ({ h: [0.55, Y[lv], s * 0.10], e: [0, -1, s * 0.3], g: [0, 0] }) },
  // יאמה־צוקי: יד עליונה לג'ודאן, תחתונה אורה־צוקי
  yamaHi: { he: 'יאמה־צוקי', ja: 'yama-zuki', hip: '', f: (s) => ({ h: [0.50, 0.22, -s * 0.02], e: [0, -1, s * 0.5], g: [0, 0] }) },
  yamaLo: { he: '', hip: '', f: (s) => ({ h: [0.42, -0.26, -s * 0.02], e: [0, -1, s * 0.1], g: [PI, 0] }) },
  // אגרופים צמודים במותן (קושי־גמאה); הצד ניתן ב-@
  koshiTop: { he: 'קושי־גמאה', ja: 'koshi-gamae', hip: '', f: (s) => ({ h: [-0.04, -0.30, 0.20], e: [-1, -0.3, s * 0.4], g: [0, 0] }) },
  koshiBot: { he: '', hip: '', f: (s) => ({ h: [-0.04, -0.37, 0.20], e: [-1, -0.3, s * 0.4], g: [PI, 0] }) },
  // ידיים אחת על השנייה מול הבטן (תחילת ג'יון ובסאי)
  cover: { he: '', hip: '', f: (s) => ({ h: [0.24, -0.30, s * 0.00], e: [-0.4, -0.5, s * 1], g: [PI / 2, s < 0 ? 1 : 0] }) },
  // מנג׳י־אוקה: גדאן־בראי לצד אחד ואוצ׳י־אוקה ג'ודאן לצד השני (הכיוונים ניתנים ב-@)
  ageUchi: { he: 'ג׳ודאן־אוקה', ja: 'jodan uchi-uke', hip: '', f: (s) => ({ h: [0.30, 0.25, s * 0.18], e: [0, -1, s * 0.3], g: [2.7, 0] }) },
  // --- תוספות לקאטות הייאן ---
  haiwan: { he: 'האיוואן־אוקה ג׳ודאן', ja: 'jodan haiwan-uke', hip: 'h', f: (s) => ({ h: [0.30, 0.28, s * 0.06], e: [0.2, -1, s * 0.25], g: [1.9, 0] }), p: (s) => ({ h: [0.10, -0.25, -s * 0.15], e: [0, -1, s], g: [PI, 0] }) },
  haiwanO: { he: 'האישו־אוקה ג׳ודאן', ja: 'jodan haishu-uke', hip: 'h', f: (s) => ({ h: [0.30, 0.28, s * 0.06], e: [0.2, -1, s * 0.25], g: [1.9, 1] }), p: (s) => ({ h: [0.10, -0.25, -s * 0.15], e: [0, -1, s], g: [PI, 1] }) },
  hitaiF: { he: '', hip: '', f: (s) => ({ h: [0.17, 0.31, -s * 0.03], e: [0.2, 0.1, s * 1], g: [2.5, 0] }), p: (s) => ({ h: [0.12, -0.28, s * 0.10], e: [0, -1, s], g: [PI, 0] }) },
  uraIn: { he: '', hip: '', body: true, f: (s) => ({ h: [0.30, 0.02, -s * 0.12], e: [0, -1, s * 0.3], g: [PI, 0] }) },
  shoulder: { he: '', hip: '', body: true, f: (s) => ({ h: [0.13, 0.03, -s * 0.15], e: [0.3, -0.7, s * 1], g: [PI / 2, 0] }) },
  kLbot: { he: 'קושי־גמאה', ja: 'koshi-gamae', hip: '', body: true, f: () => ({ h: [-0.02, -0.31, -0.20], e: [-1, -0.2, -0.3], g: [PI, 0] }) },
  kLtop: { he: '', hip: '', body: true, f: () => ({ h: [0.0, -0.21, -0.19], e: [0.4, -0.5, 1], g: [PI / 2, 0] }) },
  kRbot: { he: 'קושי־גמאה', ja: 'koshi-gamae', hip: '', body: true, f: () => ({ h: [-0.02, -0.31, 0.20], e: [-1, -0.2, 0.3], g: [PI, 0] }) },
  kRtop: { he: '', hip: '', body: true, f: () => ({ h: [0.0, -0.21, 0.19], e: [0.4, -0.5, -1], g: [PI / 2, 0] }) },
  hipFist: { he: '', hip: '', body: true, f: (s) => ({ h: [0.03, -0.30, s * 0.21], e: [-0.25, 0, s * 1], g: [PI / 2, 0] }) },
  overShoulder: { he: '', hip: '', body: true, f: (s) => ({ h: [0.03, 0.05, -s * 0.22], e: [0.8, -0.5, s * 0.3], g: [0, 0] }) },
  tateShuto: { he: 'טטה־שוטו־אוקה', ja: 'tate shuto-uke', hip: '', f: (s) => ({ h: [0.52, -0.04, 0], e: [0, -1, s * 0.3], g: [PI / 2, 1] }) },
  palmT: { he: '', hip: '', f: (s) => ({ h: [0.25, -0.03, -s * 0.03], e: [0, -1, s * 1], g: [PI / 2, 1] }) },
  grab: { he: '', hip: '', two: true, f: (s) => ({ h: [0.42, 0.22, s * 0.10], e: [0, -1, s * 0.5], g: [PI / 2, 1] }) },
  pullDown: { he: '', hip: '', two: true, f: (s) => ({ h: [0.20, -0.36, s * 0.17], e: [-0.6, 0, s * 1], g: [0, 0] }) },
  gedanShuto: { he: 'גדאן שוטו־אוצ׳י', ja: 'gedan shuto-uchi', hip: '', f: (s) => ({ h: [0.42, -0.42, -s * 0.04], e: [0, 0.2, s * 1], g: [PI / 2, 1] }) },
  manjiHi: { he: '', hip: '', body: true, f: (s) => ({ h: [-0.06, 0.34, s * 0.30], e: [0, -1, s * 0.6], g: [2.9, 0] }) },
  ageZuki: { he: '', hip: '', f: (s) => ({ h: [0.30, 0.30, 0], e: [0, -1, s * 0.3], g: [PI, 0] }) },
  nagashiJ: { he: 'נגשי־אוקה ג׳ודאן', ja: 'jodan nagashi-uke', hip: '', body: true, f: (s) => ({ h: [0.10, 0.28, s * 0.13], e: [0.4, -0.6, s * 1], g: [PI / 2, 0] }) },
  uraUchi: { he: 'אורה־צוקי ג׳ודאן', ja: 'jodan ura-zuki', hip: '', f: (s) => ({ h: [0.36, 0.20, s * 0.02], e: [0, -1, s * 0.25], g: [PI, 0] }) },
  underElbow: { he: '', hip: '', body: true, f: (s) => ({ h: [0.19, -0.13, -s * 0.09], e: [-0.2, -0.4, s * 1], g: [0, 0] }) },
  soete: { he: '', hip: '', f: (s) => ({ h: [0.27, -0.06, -s * 0.10], e: [0, -1, s * 0.7], g: [PI / 2, 1] }) },
  ageBoth: { he: 'מורוטה אגה־אוקה', ja: 'morote age-uke', hip: '', two: true, f: (s) => ({ h: [0.20, 0.36, s * 0.07], e: [0.2, -0.3, s * 1], g: [2.6, 0] }) },
  hasami: { he: 'טטסוי האסאמי־אוצ׳י', ja: 'tettsui hasami-uchi', hip: '', two: true, f: (s) => ({ h: [0.40, -0.10, s * 0.10], e: [0, -0.4, s * 1], g: [PI / 2, 0] }), p: (s) => ({ h: [0.10, 0.20, s * 0.42], e: [0, -1, s * 0.3], g: [PI / 2, 0] }) },
  grabHi: { he: '', hip: '', f: (s) => ({ h: [0.44, 0.02, s * 0.03], e: [0, -1, s * 0.5], g: [0.6, 1] }) },
  grabLo: { he: '', hip: '', f: (s) => ({ h: [0.38, -0.10, -s * 0.05], e: [0, -1, s * 0.6], g: [PI / 2, 1] }) },
  sideHi: { he: '', hip: '', f: (s) => ({ h: [0.02, 0.38, s * 0.36], e: [0, -1, s * 0.6], g: [PI / 2, 0] }) },
  openUp: { he: '', hip: '', two: true, f: (s) => ({ h: [0.26, 0.52, s * 0.05], e: [0.3, -1, s * 0.6], g: [1.2, 1] }) },
  openSide: { he: '', hip: '', two: true, f: (s) => ({ h: [0.10, 0.10, s * 0.50], e: [0, -1, 0], g: [PI / 2, 1] }) },
  openLow: { he: '', hip: '', two: true, f: (s) => ({ h: [0.24, -0.42, s * 0.05], e: [-0.4, 0, s * 1], g: [PI / 2, 1] }) },
  yamaTop: { he: 'יאמה־צוקי', ja: 'yama-zuki', hip: '', f: (s) => ({ h: [0.50, 0.22, -s * 0.03], e: [0, -0.6, s * 1], g: [0, 0] }) },
  yamaBot: { he: '', hip: '', f: (s) => ({ h: [0.44, -0.30, -s * 0.03], e: [0, -1, s * 0.15], g: [PI, 0] }) },
  sukuiG: { he: 'סוקוי־אוקה', ja: 'sukui-uke', hip: '', f: (s) => ({ h: [0.36, -0.40, s * 0.10], e: [-0.3, 0.2, s * 1], g: [PI, 0] }) },
  gedanSide: { he: 'גדאן־בראי', ja: 'gedan-barai', hip: '', body: true, f: (s) => ({ h: [0.14, -0.42, s * 0.36], e: [-0.6, 0.2, s * 0.6], g: [0, 0] }) },
  chestFist: { he: '', hip: '', body: true, f: (s) => ({ h: [0.17, -0.10, s * 0.10], e: [-0.2, -0.3, s * 1], g: [0, 0] }) },
  jujiOpenG: { he: 'ג׳וג׳י־אוקה גדאן', ja: 'gedan juji-uke', hip: '', two: true, f: (s) => ({ h: [0.42 + s * 0.02, -0.36 + s * 0.045, -s * 0.04], e: [0, -1, s * 0.4], g: [0, 1] }) },
  ageShutoJ: { he: '', hip: '', f: (s) => ({ h: [0.20, 0.36, -s * 0.02], e: [0.25, -0.2, s * 1], g: [2.6, 1] }) },
  shutoG: { he: 'שוטו־אוקה גדאן', ja: 'gedan shuto-uke', hip: 'h', pair: 'shuto2', f: (s) => ({ h: [0.42, -0.36, s * 0.08], e: [-0.3, 0.2, s * 1], g: [0.6, 1] }), p: (s) => ({ h: [0.04, 0.18, -s * 0.17], e: [0, -1, s * 0.3], g: [PI, 1] }) },
  otoshi: { he: 'אוטושי־צוקי', ja: 'otoshi-zuki', hip: '', body: true, f: (s) => ({ h: [0.30, -0.52, s * 0.04], e: [-0.3, 0.3, s * 1], g: [0, 0] }) },
  meetLow: { he: '', hip: '', two: true, body: true, f: (s) => ({ h: [0.22, -0.40, s * 0.035 + 0.0], e: [-0.4, 0, s * 1], g: [s < 0 ? PI : 0, 1] }) },
  crossChest: { he: '', hip: '', two: true, body: true, f: (s) => ({ h: [0.25 + s * 0.05, -0.08, -s * 0.05], e: [-0.2, -0.6, s * 1], g: [PI / 2, 1] }) },
  otoshiU: { he: 'אוטושי־אוקה', ja: 'otoshi-uke', hip: '', f: (s) => ({ h: [0.40, -0.04, 0], e: [0, -1, s * 0.6], g: [PI / 2, 0] }), p: (s) => ({ h: [0.10, 0.45, s * 0.10], e: [0.3, -1, s * 0.5], g: [PI / 2, 0] }) },
  gedanBoth: { he: 'ריוואן גדאן־בראי', ja: 'ryowan gedan-barai', hip: '', two: true, body: true, f: (s) => ({ h: [0.22, -0.42, s * 0.30], e: [-0.6, 0.2, s * 0.6], g: [0, 0] }), p: (s) => ({ h: [0.22, 0.05, -s * 0.06 ], e: [0, -1, s], g: [PI, 0] }) },
  jujiJF: { he: 'ג׳וג׳י־אוקה ג׳ודאן', ja: 'jodan juji-uke', hip: '', two: true, f: (s) => ({ h: [0.30 + s * 0.048, 0.32, -s * 0.04], e: [0.3, -0.4, s * 1], g: [2.4, 0] }) },
  jiai: { he: '', hip: '', two: true, body: true, f: (s) => ({ h: [0.22 + (s < 0 ? 0.05 : 0), 0.06, s * 0.035], e: [-0.2, -1, s * 0.8], g: [PI / 2, s < 0 ? 1 : 0] }) },
  sideZuki: { he: '', hip: '', f: (s) => ({ h: [0.56, -0.07, 0], e: [0, -1, s * 0.2], g: [0, 0] }) },
  ageZukiJ: { he: 'אגה־צוקי', ja: 'age-zuki', hip: 's', f: (s) => ({ h: [0.44, 0.22, -s * 0.01], e: [0, -1, s * 0.3], g: [PI / 2, 0] }) },
  kokoHi: { he: '', hip: '', f: (s) => ({ h: [0.38, 0.30, -s * 0.02], e: [0, -1, s * 0.5], g: [PI, 1] }) },
  kokoLo: { he: '', hip: '', f: (s) => ({ h: [0.34, -0.32, -s * 0.02], e: [-0.3, 0, s * 1], g: [0, 1] }) },
  osaeLow: { he: 'אוסאה־אוקה', ja: 'osae-uke', hip: '', two: true, body: true, f: (s) => ({ h: [0.14, -0.30, 0.13 + s * 0.03], e: [-0.3, -0.3, s * 1], g: [PI / 2, 1] }) },
  // --- תוספות לטקי נידאן/סנדאן, הנגטסו, ג'וטה, גנקאקו ---
  hijiUp: { he: '', hip: '', two: true, body: true, f: (s) => ({ h: [0.17, 0.0, s * 0.085], e: [0, 0.05, s * 1], g: [0, 0] }) },
  soeteLow: { he: '', hip: '', f: (s) => ({ h: [0.30, -0.26, -s * 0.07], e: [0, -0.6, s * 1], g: [PI / 2, 1] }) },
  overHead: { he: '', hip: '', body: true, f: (s) => ({ h: [0.06, 0.56, s * 0.16], e: [0.3, -1, s * 0.6], g: [PI / 2, 0] }) },
  yamaF: { he: 'יאמה־אוקה', ja: 'yama-uke', hip: '', two: true, body: true, f: (s) => ({ h: [0.04, 0.32, s * 0.36], e: [-0.1, -1, s * 0.75], g: [2.9, 0] }) },
  yamaO: { he: 'יאמה־גמאה', ja: 'yama-gamae', hip: '', two: true, body: true, f: (s) => ({ h: [0.06, 0.38, s * 0.34], e: [-0.1, -1, s * 0.7], g: [PI / 2, 1] }) },
  uchiO: {
    he: 'שוטו אודה־אוקה', ja: 'shuto ude-uke', hip: 'h',
    f: (s) => ({ h: [0.40, 0.03, s * 0.20], e: [0.1, -1, 0], g: [2.7, 1] }),
    p: (s) => ({ h: [0.12, -0.15, -s * 0.18], e: [0, -1, s * 1], g: [0, 1] }),
  },
  gedanO: { he: '', hip: '', f: (s) => ({ h: [0.40, -0.42, s * 0.16], e: [-0.4, 0.3, s * 0.8], g: [0, 1] }), p: (s) => ({ h: [0.08, 0.14, -s * 0.16], e: [0, -1, s * 0.3], g: [PI, 1] }) },
  sideOpenLow: { he: '', hip: '', two: true, body: true, f: (s) => ({ h: [0.10, -0.42, s * 0.32], e: [-0.6, 0.2, s * 0.6], g: [0, 1] }) },
  teishoG: { he: '', hip: '', two: true, f: (s) => ({ h: [0.34, -0.38, s * 0.07], e: [-0.4, 0.1, s * 1], g: [0, 1] }) },
  kake: { he: 'טקובי קאקה־אוקה', ja: 'tekubi kake-uke', hip: '', f: (s) => ({ h: [0.40, 0.10, s * 0.03], e: [0, -1, s * 0.4], g: [PI / 2 + 0.5, 1] }), p: (s) => ({ h: [0.14, 0.30, s * 0.06], e: [0.2, -1, s * 0.6], g: [PI / 2, 1] }) },
  awase: { he: '', hip: '', two: true, f: (s) => ({ h: [0.32, 0.24 + s * 0.03, s * 0.045], e: [0, -1, s * 0.5], g: [PI / 2, 1] }) },
  kakiwakeO: { he: '', hip: '', two: true, f: (s) => ({ h: [0.34, 0.18, s * 0.17], e: [0, -1, s * 0.25], g: [2.85, 1] }), p: (s) => ({ h: [0.24, -0.10, -s * 0.06], e: [0, -1, s], g: [0, 1] }) },
};

// ---------- כלים ----------
const rad = (x) => x * D2R;
const unwrapNear = (a, ref) => { while (a - ref > PI) a -= 2 * PI; while (a - ref < -PI) a += 2 * PI; return a; };
const rot2 = (yaw, x, z) => [Math.cos(yaw) * x - Math.sin(yaw) * z, Math.sin(yaw) * x + Math.cos(yaw) * z];
const toRel = (yaw, v) => mv(Ry(yaw), v);

// מפרק מחרוזת יד: 'tsuki_j', 'gedan', 'uraken@L', 'koshiTop@R'
function parseArm(spec) {
  if (!spec) return null;
  let [t, aim] = spec.split('@');
  let lv = 'c';
  const m = t.match(/^(.*)_([jcg])$/);
  if (m) { t = m[1]; lv = m[2]; }
  if (!ARM[t]) throw new Error('טכניקת יד לא מוכרת: ' + spec);
  return { t, lv, aim: aim !== undefined ? aim : null };
}
const aimYaw = (aim, fallback) => {
  if (aim === null || aim === undefined || aim === '') return fallback;
  if (aim in DIR) return rad(DIR[aim]);
  return rad(+aim);
};

// היקיטה: האגרוף ליד המותן, כף היד למעלה
function hikite(p, s, hipYaw) {
  const sg = s === 'L' ? -1 : 1;
  const R = Ry(hipYaw);
  const abs = add(p.pel, mv(R, [0.0, 0.22, sg * 0.234]));
  return { h: sub(abs, chestOf(p)), e: mv(R, [-1, -0.15, sg * 0.25]), g: [PI, 0] };
}

// ---------- בעיטות ----------
// מוגדרות יחסית לאגן, במערכת כיוון הבעיטה (x אל המטרה). foot: מיקום הקרסול, kn: כיוון הברך.
export const KICK = {
  mae: { he: 'מאה־גרי', ja: 'mae-geri', lv: { c: [0.86, 0.06], j: [0.74, 0.46], g: [0.80, -0.30] }, ch: [0.32, -0.30], kn: [1, 0.6, 0], fp: -51 },
  yoko: { he: 'יוקו־גרי קאגה', ja: 'yoko-geri keage', lv: { c: [0.93, 0.16], j: [0.84, 0.44], g: [0.90, -0.25] }, ch: [0.22, -0.30], kn: [0.2, 1, 0], fp: 0, sideways: true },
  yokoK: { he: 'יוקו־גרי קקומי', ja: 'yoko-geri kekomi', lv: { c: [0.88, 0.04], j: [0.80, 0.36], g: [0.88, -0.25] }, ch: [0.25, -0.25], kn: [0.2, 1, 0], fp: 0, sideways: true },
  fumi: { he: 'גדאן־קקומי', ja: 'gedan kekomi', lv: { c: [0.62, -0.50], j: [0.62, -0.50], g: [0.62, -0.50] }, ch: [0.26, -0.22], kn: [1, 0.5, 0], fp: -10 },
  mika: { he: 'מיקזוקי־גרי', ja: 'mikazuki-geri', lv: { c: [0.42, 0.30], j: [0.40, 0.40], g: [0.40, 0.0] }, ch: [0.20, -0.25], kn: [1, 0.6, 0], fp: 20, inward: true },
  nami: { he: 'נמי־גאשי', ja: 'nami-gaeshi', lv: { c: [0.18, -0.48], j: [0.18, -0.48], g: [0.18, -0.48] }, ch: [0.18, -0.48], kn: [1, 0.3, 0], fp: 20, inward: true, small: true },
  hiza: { he: 'הייזה־גרי', ja: 'hiza-geri', lv: { c: [0.28, -0.40], j: [0.28, -0.40], g: [0.28, -0.40] }, ch: [0.20, -0.40], kn: [1, 1, 0], fp: 60, small: true },
};

// ---------- הרכבת תנוחה ----------
// st: מצב קודם {feet:{L,R}, fy:{L,R}, hip, head, pose}. מחזיר {pose, prep, post?, state, info}
export function composeMove(prev, m) {
  const S = STANCE[m.st];
  if (!S) throw new Error('עמידה לא מוכרת: ' + m.st);
  const lead = m.lead || 'L';
  const ls = lead === 'L' ? 1 : -1;               // שיקוף: לרגל ימין מובילה הופכים z וזוויות
  const other = lead === 'L' ? 'R' : 'L';
  const th = rad(DIR[m.dir] ?? +m.dir);

  // מיקומי כפות הרגליים במערכת העמידה
  const loc = {}, yaw = {}, pt = {}, lift = {};
  loc[lead] = [S.fr[0], S.fr[1] * ls]; loc[other] = [S.bk[0], S.bk[1] * ls];
  yaw[lead] = rad(S.frYaw * ls); yaw[other] = rad(S.bkYaw * ls);
  pt[lead] = rad(S.frPt || 0); pt[other] = rad(S.bkPt || 0);
  lift[lead] = S.frLift || 0; lift[other] = S.bkLift || 0;
  if (m.wide) { for (const f of ['L', 'R']) { loc[f][0] *= m.wide; loc[f][1] *= m.wide; } }

  // איפה המרכז: הרגל שלא זזה נשארת במקומה
  const mvf = m.mv || 'pivot';
  let c;
  const pf = prev.feet;
  if (mvf === 'L' || mvf === 'R') {
    const anc = mvf === 'L' ? 'R' : 'L';
    const r = rot2(th, loc[anc][0], loc[anc][1]);
    c = [pf[anc][0] - r[0], pf[anc][1] - r[1]];
  } else {
    const mid = [(pf.L[0] + pf.R[0]) / 2, (pf.L[1] + pf.R[1]) / 2];
    const lm = [(loc.L[0] + loc.R[0]) / 2, (loc.L[1] + loc.R[1]) / 2];
    const r = rot2(th, lm[0], lm[1]);
    c = [mid[0] - r[0], mid[1] - r[1]];
    if (m.by || m.byz) { const b = rot2(th, m.by || 0, m.byz || 0); c = [c[0] + b[0], c[1] + b[1]]; }
    if (m.go) { const b = rot2(rad(DIR[m.go[0]]), m.go[1], 0); c = [c[0] + b[0], c[1] + b[1]]; }
  }
  const feet = {};
  for (const f of ['L', 'R']) { const r = rot2(th, loc[f][0], loc[f][1]); feet[f] = [c[0] + r[0], c[1] + r[1]]; }

  // כיוון האגן: לפי העמידה ולפי סוג הטכניקה ביד המובילה
  const arms = { L: parseArm(m.L), R: parseArm(m.R) };
  let hipOff = S.hip0 !== undefined ? S.hip0 : 0;
  if (!S.side) {
    const main = ['L', 'R'].find((a) => arms[a] && ARM[arms[a].t].hip);
    if (main) {
      const kind = ARM[arms[main].t].hip;
      const same = main === lead;
      if (kind === 'h') hipOff = same ? (S.hipH ?? 45) : (S.hipG ?? -12);
      else if (kind === 's') { const fr = m.st === 'zen' || m.st === 'fudo' || m.st === 'hangetsu'; hipOff = same ? (fr ? 8 : (S.hip0 ?? 45) - 15) : (fr ? -10 : (S.hipG ?? 0)); }
    }
  }
  if (m.hip !== undefined) hipOff = m.hip;
  let hip = th + rad(hipOff * ls);
  if (m.turn === '+' || m.turn === '-') {
    let d = hip - prev.hip;
    d = ((d % (2 * PI)) + 2 * PI) % (2 * PI);          // [0, 2π)
    if (m.turn === '-' && d > 1e-6) d -= 2 * PI;
    hip = prev.hip + d;
  } else {
    hip = unwrapNear(hip, prev.hip);
    // סיבוב של 180 בדיוק: הכיוון לפי הרגל שזזה (רגל ימין זזה: מסתובבים ימינה)
    if (Math.abs(Math.abs(hip - prev.hip) - PI) < 0.02 && (mvf === 'L' || mvf === 'R')) {
      const want = mvf === 'R' ? 1 : -1;
      if (Math.sign(hip - prev.hip) !== want) hip += want * 2 * PI;
    }
  }
  if (m.spin) hip += rad(m.spin);
  const lookYaw = unwrapNear(aimYaw(m.look, th), hip);

  // תנוחה
  const p = {
    pel: [0, 0, 0], rot: [hip, rad(S.lean + (m.lean || 0)), 0], tw: rad(m.tw || 0), head: [lookYaw, rad(m.headP || 0)],
    fL: [0, 0, 0], fLr: [0, 0, 0], kL: [1, 0, 0], fR: [0, 0, 0], fRr: [0, 0, 0], kR: [1, 0, 0],
    hL: [0, 0, 0], eL: [0, 0, 0], gL: [0, 0], hR: [0, 0, 0], eR: [0, 0, 0], gR: [0, 0],
  };
  const pc = rot2(th, S.px + (m.px || 0), 0);
  p.pel = [c[0] + pc[0], S.h + (m.dh || 0), c[1] + pc[1]];
  const fy = {};
  for (const f of ['L', 'R']) {
    p['f' + f] = [feet[f][0], lift[f], feet[f][1]];
    fy[f] = unwrapNear(th + yaw[f], prev.fy[f]) + (m.spin ? rad(m.spin) : 0);
    p['f' + f + 'r'] = [fy[f], pt[f], 0];
    const kk = f === lead ? S.kf : S.kb;
    const out = f === 'L' ? -1 : 1;                   // כלפי חוץ
    p['k' + f] = toRel(th + yaw[f], [kk[0], 0, kk[1] * out]);
  }

  // ידיים
  const prevArms = prev.armSpec || { L: null, R: null };
  const single = ['L', 'R'].filter((a) => arms[a]);
  const res = {};
  for (const a of ['L', 'R']) {
    let sp = arms[a];
    if (!sp) {
      const o = arms[a === 'L' ? 'R' : 'L'];
      if (o && ARM[o.t].two) sp = { ...o };
      else if (o && ARM[o.t].pair) sp = { t: ARM[o.t].pair, lv: 'c', aim: o.aim };
      else if (o) sp = { t: 'hiki', lv: 'c', aim: null };
      else sp = { t: 'hold', lv: 'c', aim: null };
    }
    res[a] = sp;
  }
  const armOut = {}, armPrep = {};
  for (const a of ['L', 'R']) {
    const sp = res[a], s = a === 'L' ? -1 : 1, A = ARM[sp.t];
    const ay = aimYaw(sp.aim, A.body ? hip : lookYaw);
    if (sp.t === 'hold') {
      // היד נשארת במקומה יחסית לגוף: מסתובבת יחד עם האגן
      const dR = Ry(hip - prev.hip);
      armOut[a] = prev.pose ? { h: mv(dR, prev.pose['h' + a]), e: mv(dR, prev.pose['e' + a]), g: prev.pose['g' + a].slice() } : null; continue;
    }
    if (sp.t === 'hiki') { armOut[a] = { hiki: true }; continue; }
    const r = A.f(s, sp.lv);
    armOut[a] = { h: toRel(ay, r.h), e: toRel(ay, r.e), g: r.g };
    if (A.p) { const q = A.p(s, sp.lv); armPrep[a] = { h: toRel(ay, q.h), e: toRel(ay, q.e), g: q.g }; }
    const o = a === 'L' ? 'R' : 'L';
    if (A.o && res[o].t === 'hiki') { const q = A.o(-s, sp.lv); armPrep[o] = { h: toRel(ay, q.h), e: toRel(ay, q.e), g: q.g }; }
  }
  for (const a of ['L', 'R']) {
    if (!armOut[a] || armOut[a].hiki) armOut[a] = hikite(p, a, hip);
    p['h' + a] = armOut[a].h; p['e' + a] = armOut[a].e; p['g' + a] = armOut[a].g;
    if (['tsuki','tate'].includes(res[a].t)) punchTarget(p, a, aimYaw(res[a].aim,lookYaw));
  }

  // For assisted blocks, bring the blocking elbow within reach of
  // the other hand. Turn the rib cage towards the target without
  // moving either foot. Define both arms in the same chest frame.
  for (const support of ['L','R']) {
    const main=support==='L' ? 'R' : 'L', sign=main==='R' ? 1 : -1;
    const low=res[support].t==='soeteLow' && res[main].t==='gedan';
    if (!low && !(res[main].t==='uchi' && ['morote2','soete'].includes(res[support].t))) continue;
    const turn=unwrapNear(aimYaw(res[main].aim,lookYaw),hip)-hip;
    p.tw=Math.min(rad(36),Math.max(-rad(36),turn*.60));
    const chest=(x,y,z)=>toRel(hip+p.tw,[x,y,z*sign]);
    const elbow=chest(.228,-.22,.205);
    const direction=low ? chest(.44,-.78,.63) : chest(.41,.91,.35);
    p['h'+main]=add(elbow,mul(norm(direction),.27));
    p['e'+main]=sub(elbow,chest(0,-.03,.20));
    const open=res[support].t!=='morote2';
    p['h'+support]=chest(.247,-.25,open ? -.014 : .034);
    p['e'+support]=chest(.25,-1,-.30);
  }

  // בעיטה: הרגל שאינה תומכת נשלחת. התנוחה "pose" היא שיא הבעיטה, ו-post היא האיסוף.
  let post = null, kickInfo = null;
  if (m.kick) {
    const K = KICK[m.kick], leg = m.leg || other, sup = leg === 'L' ? 'R' : 'L';
    const kd = aimYaw(m.to, th), lv = m.lv || 'c';
    const sgn = leg === 'L' ? -1 : 1;
    // התומכת נשארת במקום: במצב בעיטה אין צעד, הרגל הבועטת יוצאת מהמקום שבו הייתה
    p['f' + sup] = [pf[sup][0], 0, pf[sup][1]];
    p['f' + leg] = [pf[leg][0], 0, pf[leg][1]];
    const hipY = 0.88;
    const back = toRel(kd, [K.sideways ? -0.06 : -0.04, 0, 0]);
    p.pel = [pf[sup][0] + back[0], hipY, pf[sup][1] + back[2]];
    if (m.keep && prev.pose) p.pel = prev.pose.pel.slice();
    if (m.jumpH) { p.pel[1] += m.jumpH; p['f' + sup][1] = m.jumpH + 0.12; p['k' + sup] = toRel(kd, [1, 0.6, 0]); }
    if (K.sideways) {
      // הגוף בניצב לכיוון הבעיטה, נוטה מעט הרחק ממנה
      p.rot[2] = rad(14) * (leg === 'L' ? 1 : -1);
    }
    const [rx, ry] = K.lv[lv];
    const zOff = K.inward ? -sgn * 0.12 : (K.sideways ? 0 : sgn * 0.04);
    const tgt = add([p.pel[0], p.pel[1], p.pel[2]], toRel(kd, [rx, ry, zOff]));
    p['f' + leg] = [tgt[0], Math.max(0.05, tgt[1] - 0.08), tgt[2]];
    p['f' + leg + 'r'] = [unwrapNear(kd + (K.sideways ? -sgn * PI / 2 : 0), fy[leg]), rad(K.fp), K.sideways ? -sgn * rad(46) : 0];
    p['k' + leg] = toRel(kd, K.kn);

    p['f' + sup + 'r'] = [unwrapNear(th + (K.sideways ? rad(-sgn * 60) : rad(sgn * 15)), prev.fy[sup]), 0, 0];
    p['k' + sup] = toRel(p['f' + sup + 'r'][0], [1,0,0]);
    if (m.keep && prev.pose) { p['k' + sup] = prev.pose['k' + sup].slice(); p['f' + sup + 'r'] = prev.pose['f' + sup + 'r'].slice(); }
    const chm = add([p.pel[0], p.pel[1], p.pel[2]], toRel(kd, [K.ch[0], K.ch[1], zOff * 0.5]));
    post = clonePose(p);
    if (m.jumpH) {
      post.pel[1] -= m.jumpH;
      post['f'+sup][1] = 0;
      chm[1] -= m.jumpH;
    }
    post['f' + leg] = [chm[0], Math.max(0.05, chm[1] - 0.04), chm[2]];
    post['k' + leg] = toRel(kd, [1, 0.8, 0]);
    post['f' + leg + 'r'] = [p['f' + leg + 'r'][0], rad(46), 0];
    // אחרי האיסוף: הרגל חוזרת אל מקומה הקודם, או נוחתת לפי שדה land בתנועה הבאה
    kickInfo = { leg, sup };
    feet[leg] = [pf[leg][0], pf[leg][1]]; feet[sup] = [pf[sup][0], pf[sup][1]];
  }

  // תנוחת הכנה: הרגל הזזה עוברת ליד התומכת, הידיים בהכנה, הראש כבר מביט אל הכיוון החדש
  const prevPose = prev.pose;
  const prep = clonePose(p);
  if (prevPose) {
    const mid = (k, t = 0.5) => prevPose[k].map((v, i) => v + (p[k][i] - v) * t);
    prep.pel = mid('pel');
    prep.pel[1] = mix(Math.min(prevPose.pel[1], p.pel[1]),prep.pel[1],.57) + (m.air ? -.115 : .008);
    prep.rot = mid('rot', m.prepTurn ?? 0.55);
    prep.rot[2] = 0;
    prep.tw = mix(prevPose.tw,p.tw,.42);
    if (mvf === 'L' || mvf === 'R') {
      const anc = mvf === 'L' ? 'R' : 'L', s = mvf === 'L' ? -1 : 1;
      const a = prevPose['f' + anc], hy = prep.rot[0];
      const across = m.st === 'kosaY';
      const side = rot2(hy, across ? .242 : .015, across ? 0 : s * .165);
      // The moving foot passes the support. Transfer the centre of mass
      // over that leg instead of balancing between two distant stances.
      for (const ax of [0,2]) prep.pel[ax] = mix(prep.pel[ax], a[ax]+side[ax/2]*.36, .72);
      prep['f' + mvf] = [a[0] + side[0], across ? .085 : .035, a[2] + side[1]];
      prep['f' + anc] = a.slice();
      prep['f' + mvf + 'r'] = mid('f' + mvf + 'r');
      prep['f' + anc + 'r'] = mid('f' + anc + 'r', 0.6);
      prep['k' + mvf] = toRel(hy, [1, 0, 0]);
      if (m.knee) { prep['f' + mvf][1] = 0.40; prep['k' + mvf] = toRel(hy, [1, 0.6, s * 0.3]); prep['f' + mvf + 'r'][1] = rad(25); prep.pel[1] = Math.max(prep.pel[1], 0.84); }
      prep['k' + anc] = toRel(prep['f'+anc+'r'][0],[1,0,0]);
    } else {
      for (const f of ['L', 'R']) { prep['f' + f] = mid('f' + f); prep['f' + f + 'r'] = mid('f' + f + 'r'); prep['k' + f] = mid('k' + f); }
    }
    if (m.kick) {
      // הכנה לבעיטה: ברך מורמת
      const leg = kickInfo.leg;
      prep.pel = post.pel.slice(); prep.rot = p.rot.slice();
      prep['f' + leg] = post['f' + leg].slice(); prep['k' + leg] = post['k' + leg].slice(); prep['f' + leg + 'r'] = post['f' + leg + 'r'].slice();
      for (const f of ['L', 'R']) if (f !== leg) { prep['f' + f] = post['f' + f].slice(); prep['f' + f + 'r'] = p['f' + f + 'r'].slice(); prep['k' + f] = p['k' + f].slice(); }
    }
    prep.head = p.head.slice();
    prep.head[0] = prep.rot[0] + Math.max(-1.30,Math.min(1.30,lookYaw-prep.rot[0]));
    if (!m.kick) {
      for (const f of ['L','R']) {
        // The foot follows the direction of the turn instead of winding
        // the knee the opposite way through a half turn.
        const r='f'+f+'r';
        p[r][0]=unwrapNear(p[r][0],prevPose[r][0]+hip-prev.hip);
        if (!p['f'+f][1]) fy[f]=p[r][0];
        prep[r][0]=mix(prevPose[r][0],p[r][0],f===mvf ? .5 : .56);
        prep['k'+f]=toRel(prep[r][0],[1,0,0]);
      }
    }
    // ידיים בהכנה: מה שהטכניקה מגדירה, אחרת היד נשארת איפה שהייתה (אגרוף יוצא מההיקיטה)
    for (const a of ['L', 'R']) {
      const q = armPrep[a];
      const lastToPrep=Ry(prep.rot[0]+prep.tw-prevPose.rot[0]-prevPose.tw);
      const endToPrep=Ry(prep.rot[0]+prep.tw-p.rot[0]-p.tw);
      // In the supported low block (Tekki), keep the assisting palm
      // back until the striking elbow has cleared the centre of the chest.
      if (res[a].t==='soeteLow') {
        const sign=a==='L' ? -1 : 1;
        prep['h'+a]=toRel(prep.rot[0],[.265,-.17,sign*.118]);
        prep['e'+a]=toRel(prep.rot[0],[-.34,-1,sign*.6]);
        prep['g'+a]=[PI/2,1];
        continue;
      }
      for (const key of ['h','e']) {
        const prevLocal=mv(lastToPrep,prevPose[key+a]);
        // Keep the hand in its own half of the chest frame through a turn.
        // A blocking arm starts chambering while the other hand withdraws.
        let goal=mv(endToPrep,q ? q[key] : p[key+a]);
        if (q && key==='h') {
          const local=toRel(-prep.rot[0]-prep.tw,goal);
          // Guide hand stays out in front until the blocking arm clears
          // the centreline. Do not reach across the opposite elbow.
          if (res[a].t==='hiki') {
            const sign=a==='L' ? -1 : 1;
            local[0]=Math.max(.36,local[0]);
            local[2]=sign*Math.max(.02,sign*local[2]);
          }
          if (Math.abs(local[2])<.23) local[0]=Math.max(.155,local[0]);
          goal=toRel(prep.rot[0]+prep.tw,local);
        }
        const u=q ? 1 : res[a].t==='hold' ? 0 : .095;
        prep[key+a]=prevLocal.map((v,i)=>mix(v,goal[i],u));
      }
      prep['g'+a]=(q ? q.g : prevPose['g'+a]).slice();
    }
  }

  // קפיצה: תנוחה באוויר בין ההכנה לנחיתה
  let air = null;
  if (m.air) {
    air = clonePose(p);
    const mid = (k) => prevPose[k].map((v, i) => v + (p[k][i] - v) * 0.5);
    air.pel = mid('pel'); air.pel[1] = 1.0 + (m.airH || 0.35);
    air.rot = mid('rot');
    const prepYaw = prep.rot[0];
    for (const i of [0,2]) prep.pel[i] = mix(prevPose.pel[i], p.pel[i],.12);
    prep.rot[0]=mix(prevPose.rot[0],hip,.12);
    prep.head[0]=prep.rot[0]+.65*Math.sign(hip-prev.hip);
    air.head[0]=air.rot[0]+.72*Math.sign(hip-prev.hip);
    for (const f of ['L', 'R']) {
      // Carry the chambered arms with the spin. Copying world-space
      // targets from the landing pose puts both arms behind the back.
      for (const part of ['h','e']) {
        const key=part+f;
        air[key]=toRel(air.rot[0]-prepYaw,prep[key]);
        prep[key]=toRel(prep.rot[0]-prepYaw,prep[key]);
      }
      air['g'+f]=prep['g'+f].slice();
      prep['f'+f] = prevPose['f'+f].slice();
      prep['f'+f+'r'] = prevPose['f'+f+'r'].slice();
      prep['k'+f] = prevPose['k'+f].slice();
      air['f'+f+'r']=mid('f'+f+'r');
      air['f'+f+'r'][1]=rad(32);
      const offset=toRel(air.rot[0],[.025,0,f==='L'?-.14:.14]);
      air['f' + f] = [air.pel[0]+offset[0], air.pel[1] - (f===lead ? .48 : .58), air.pel[2]+offset[2]];
      air['k' + f] = toRel(air.rot[0], [1, 0.4, 0]);
    }
  }

  const state = { feet, fy, hip, pose: post || p, armSpec: res, dir: th };
  if (kickInfo) state.feet = feet;
  return { pose: p, prep: prevPose ? prep : null, air, post, state };
}

export function initialState(dir = 0) {
  return { feet: { L: [0, -0.06], R: [0, 0.06] }, fy: { L: 0, R: 0 }, hip: rad(dir), pose: null, armSpec: null };
}

// ---------- קאטה שלמה: רשימת תנועות -> ציר זמן ----------
// tempo: n רגיל, s איטי, f מהיר (מחובר לבא), x מהיר במיוחד. kiai: true. sub: true = אותה ספירה כמו הקודמת.
const TEMPO = { n: [0.95, 0.40], s: [2.6, 0.50], f: [0.55, 0.06], x: [0.38, 0.04], m: [1.5, 0.45] };

// Opening and intermediate poses need the same pole normalisation, so
// a hold sampled directly and the first instant of motion coincide.
function prepare(q) {
  plant(q);
  solidify(q);
  const joints = solve(q);
  for (const a of ['L','R']) {
    q['h'+a]=sub(joints['wr'+a],joints.chest);
    // Store the actual bend plane, not a nearly parallel pole hint.
    const arm = sub(joints['el'+a],joints['sh'+a]);
    const span = sub(joints['wr'+a],joints['sh'+a]);
    const k=dot(arm,span)/dot(span,span);
    q['e'+a]=norm(sub(arm,mul(span,k)));
  }
}

export function buildKata(kata) {
  let st = initialState();
  const out = [];
  // תנוחת פתיחה
  const startMove = { st: kata.start || 'hachiji', dir: 'F', L: kata.startArms || 'yoi', R: kata.startArms || 'yoi' };
  const open = composeMove(st, startMove);
  prepare(open.pose);
  st = open.state;
  let count = 0;
  const lastM = kata.moves[kata.moves.length - 1];
  const moves = kata.moves.concat([{ ...startMove, mv: FRONT[lastM.st] ? (lastM.lead || 'L') : undefined, ...(kata.end || {}), he: 'יאמה', ja: 'yame', t: 'm', soft: true, sub: true, yame: true }]);
  let cont = false;
  for (const m of moves) {
    const c = composeMove(st, m);
    if (!m.sub && !cont) count++;
    cont = !!m.via;
    const [dur, hold] = TEMPO[m.t || 'n'];
    const [vd] = TEMPO.f;
    for (const q of [c.pose, c.prep, c.air, c.post]) if (q) prepare(q);
    out.push({ m, count, dur: m.dur || (m.via && !m.t ? vd : dur), hold: m.via ? (m.hold ?? 0.05) : (m.hold ?? hold) + (m.kiai ? 0.5 : 0), ...c });
    st = c.state;
  }
  // תנועת מעבר (via) נושאת את השם של התנועה שאחריה
  for (let i = out.length - 1; i >= 0; i--) {
    const s = out[i];
    s.label = s.m.via && out[i + 1] ? out[i + 1].label : rawLabel(s.m);
    s.stance = s.m.via && out[i + 1] ? out[i + 1].stance : (STANCE[s.m.st] ? { he: STANCE[s.m.st].he, ja: STANCE[s.m.st].ja } : { he: '', ja: '' });
    if (s.m.kick && !s.m.st2) s.stance = { he: '', ja: '' };
  }
  return { open: open.pose, steps: out, count };
}

// שם התנועה לתצוגה
const LVJA = { j: 'jodan', c: 'chudan', g: 'gedan' };
const FRONT = { zen: 1, fudo: 1, hangetsu: 1, kok: 1, neko: 1 };
function rawLabel(m) {
  if (m.he !== undefined) return { he: m.he, ja: m.ja || '' };
  const parts = [];
  if (m.kick) { const K = KICK[m.kick]; parts.push({ he: K.he + (m.lv === 'j' ? ' ' + LVHE.j : ''), ja: K.ja }); }
  for (const a of ['L', 'R']) {
    const spec = m[a]; if (!spec) continue;
    const sp = parseArm(spec), A = ARM[sp.t];
    if (!A.he) continue;
    let he = A.he, ja = A.ja;
    if (sp.t === 'tsuki' && FRONT[m.st] && !m.kick) { const oi = (m.lead || 'L') === a; he = oi ? 'אוי־צוקי' : 'גיאקו־צוקי'; ja = oi ? 'oi-zuki' : 'gyaku-zuki'; }
    if (A.lv) { he += ' ' + LVHE[sp.lv]; ja += ' ' + LVJA[sp.lv]; }
    if (!parts.some((x) => x.he === he)) parts.push({ he, ja });
  }
  return { he: parts.map((x) => x.he).join(' + '), ja: parts.map((x) => x.ja).join(' + ') };
}
export function moveLabel(step) { return step.label || rawLabel(step.m); }
export function stanceLabel(step) { if (step.stance) return step.stance; const S = STANCE[step.m.st]; return S ? { he: S.he, ja: S.ja } : { he: '', ja: '' }; }
// תחילת התנועה שהצעד i שייך אליה (מדלגים אחורה על צעדי מעבר)
export function moveHead(K, i) { while (i > 0 && K.steps[i - 1].m.via) i--; return i; }

// ---------- ניגון ----------
// ציר זמן: לכל צעד [התחלה, הכנה, (אוויר), שיא, (איסוף), סוף החזקה]
export function timeline(K) {
  let t = 0.8; // דממה לפני
  const marks = [];
  for (const s of K.steps) {
    const t0 = t, d = s.dur;
    const tp = t0 + d * (s.air ? .32 : s.post ? .63 : .5);
    const ta = s.air ? t0 + d * 0.65 : null;
    const tk = t0 + d;
    const tpost = s.post ? tk + 0.18 : null;
    t = (tpost || tk) + s.hold;
    marks.push({ t0, tp, ta, tk, tpost, t1: t });
  }
  return { marks, total: t + 1.0 };
}

// The passing position is a waypoint, not a second stop. Match the
// incoming/outgoing tangent of the hips and swing foot at that instant.
function passing(p,from,mid,end,u,first,leg) {
  const t=first ? u*u*(u-1) : u*(1-u)*(1-u);
  for (const name of ['pel','rot',...(leg ? ['f'+leg] : [])]) {
    for(const ax of [0,1,2]) {
      const a=mid[name][ax]-from[name][ax], b=end[name][ax]-mid[name][ax];
      if (a*b>0) p[name][ax] += t*2*a*b/(a+b);
    }
  }
}
// If the straight route would cross a planted ankle, take the free
// foot around it. Pick one side for the whole segment, even when seeking.
function clearStep(p,a,b,leg,u) {
  const moving='f'+leg, anchor=leg==='L'?'fR':'fL';
  const start=sub(a[moving],a[anchor]), finish=sub(b[moving],b[anchor]);
  const delta=sub(finish,start), length=Math.hypot(delta[0],delta[2]);
  if (length<.08) return;
  const along=(start[0]*delta[0]+start[2]*delta[2])/(-length*length);
  if (along<=0 || along>=1) return;
  const side=[-delta[2]/length,0,delta[0]/length];
  const dist=dot(start,side);
  if (Math.abs(dist)>.165 || Math.abs(mix(start[1],finish[1],along))>.19) return;
  const sign=Math.abs(dist)>.025 ? Math.sign(dist) : Math.sign(dot(side,toRel(a.rot[0],[1,0,0])))||1;
  const v=Math.max(.2,Math.min(.8,along));
  const amount=(sign*.165-dist)*smooth(u<v ? u/v : (1-u)/(1-v));
  p[moving]=add(p[moving],mul(side,amount));
}

function segment(s,from,phase,u,out) {
  const mid=s.prep || from, end=s.pose;
  const first=phase==='load', post=phase==='retract';
  const a=first ? from : post ? end : phase==='land' ? s.air : mid;
  const b=first ? mid : post ? s.post : phase==='rise' ? s.air : end;
  const leg=['L','R'].includes(s.m.mv) ? s.m.mv : null;
  const kick=s.m.kick && (s.m.leg || 'R');
  const w={core:smooth(u)};
  const stacked = ['kLtop','kRtop','kLbot','kRbot'].includes(s.m.L);
  if (first) {
    w.look=smooth(u/.71);
    w.arms=smooth((u-.055)/.945);
    w.grip=smooth(u/.75);
    if (kick) w.feet=smooth((u-.15)/.85);
  } else if (post || kick) {
    w.kick=kick;
    w.thigh=post ? smooth((u-.10)/.9) : smooth(u/.86);
    w.shin=post ? 1-snap(1-u) : snap(u);
    w.arms=post ? smooth(u) : snap(u);
  } else if (!s.m.soft && phase!=='rise') {
    w.twist=smooth((u-.09)/.91);
    w.arms=snap((u-.105)/.895);
    w.roll=smooth((u-.38)/.62);
    w.grip=smooth(u/.68);
    for(const side of ['L','R']) {
      if(s.state.armSpec[side].t==='soeteLow') w['h'+side]=smooth((u-.54)/.46);
      // An overhead hand has farther to travel to the hip. Start its
      // descent early so the other fist can come to rest above it.
      if (stacked && s.m[side]?.endsWith('bot') && a['h'+side][1]>.3)
        w['h'+side]=smooth(u);
    }
    if (leg && !s.air) w['f'+leg]=smooth(u/.91);
  }
  w.shape=p=>{
    if (stacked && !first) {
      const lift=.065*Math.sin(PI*w.arms);
      const upper=s.m.L.endsWith('top')?'L':'R';
      p['h'+upper][1]+=lift;
      p['h'+(upper==='L'?'R':'L')][1]-=lift;
    }
    if (!kick && !s.air) {
      passing(p,from,mid,end,u,first,leg);
      if (leg && !s.m.knee && from['f'+leg][1]<.1 && end['f'+leg][1]<.1) {
        const v = (first ? u : 1+u)*.5;
        // Unweight the heel, skim the mat, then lay down the sole.
        p['f'+leg+'r'][1] += .10*Math.sin(2*PI*v)*Math.sin(PI*v);
      }
    }
    if (s.air && !first) {
      // A single ballistic arc across both halves of flight. Carry
      // horizontal velocity and angular momentum through the apex.
      const rise=phase==='rise', v=rise ? 1-(1-u)**2 : u*u;
      p.pel[1]=mix(a.pel[1],b.pel[1],v);
      for (const ax of [0,2]) p.pel[ax]=mix(a.pel[ax],b.pel[ax],u);
      p.rot[0]=mix(a.rot[0],b.rot[0],u);
      for (const f of ['fL','fR']) {
        p[f][1]+=p.pel[1]-mix(a.pel[1],b.pel[1],w.core);
        p[f][1]=Math.max(0,p[f][1]);
      }
    }
    if (s.m.jumpH && !first) {
      const v=post ? 1-u*u : 1-(1-u)**2;
      p.pel[1]=mid.pel[1]+s.m.jumpH*v;
      p['f'+(kick==='L'?'R':'L')][1]=(s.m.jumpH+.12)*v;
    }
    if (leg && !s.air && !kick) clearStep(p,a,b,leg,w['f'+leg]??w.core);
    if (s.m.jumpH && first) {
      // Change support between the two kicks with the feet on separate tracks.
      const arc=.095*Math.sin(PI*w.feet);
      p.fL[2]-=arc; p.fR[2]+=arc;
    }
  };
  return interpolate(a,b,w,out);
}

// The same path is used when playing, scrubbing and stepping between moves.
export function kataPoseAt(K, TL, t, out = {}) {
  const { marks } = TL;
  if (t <= marks[0].t0) return { pose: clonePose(K.open), i: -1, kimeAge: 9 };
  let i=0;
  while (i<marks.length-1 && t>marks[i].t1) i++;
  const s=K.steps[i], k=marks[i];
  const from=i===0 ? K.open : (K.steps[i-1].post || K.steps[i-1].pose);
  const sample=(phase,t0,t1)=>segment(s,from,phase,(t-t0)/(t1-t0),out);
  let pose;
  if (t<=k.tp) pose=sample('load',k.t0,k.tp);
  else if (s.air && t<=k.ta) pose=sample('rise',k.tp,k.ta);
  else if (t<=k.tk) pose=sample(s.air?'land':'drive',k.ta||k.tp,k.tk);
  else if (s.post && t<=k.tpost) pose=sample('retract',k.tk,k.tpost);
  else pose=clonePose(s.post || s.pose);
  return {pose,i,kimeAge:t>k.tk ? t-k.tk : 9};
}
