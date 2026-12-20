// techniques.js: התנוחות והטכניקות. קוד טהור.
// כל התנוחות מוגדרות לעמידת שמאל-קדימה (הידארי); עמידת ימין מתקבלת בשיקוף.
// טכניקה היא רצף תנוחות מפתח בזמנים נתונים, במערכת הצירים של תחילת הטכניקה.
// advance הוא המרחק שהלוחם התקדם בסופה, sw אומר שהעמידה התחלפה.

import { D2R, Ry, mv, add, sub, chestOf, clonePose, mirrorPose, shiftPose, solve, solidify, wrap } from './body.js';

import { interpolate, punchTarget, smooth, snap, mix } from './motion.js';

const d = (...a) => a.map((x) => x * D2R);
const PI = Math.PI;

// גובהי מטרה
const Y_JODAN = 1.50, Y_CHUDAN = 1.18;

function hikite(p, s) {
  // היקיטה: האגרוף נמשך אל המותן, כף היד למעלה, המרפק לאחור
  const sg = s === 'L' ? -1 : 1;
  const R = Ry(p.rot[0]);
  const abs = add(p.pel, mv(R, [0.005, 0.22, sg * 0.233]));
  p['h' + s] = sub(abs, chestOf(p));
  p['e' + s] = mv(R, [-1, -0.15, sg * 0.25]);
  p['g' + s] = [PI, 0];
}

// בניית תנוחה מתנוחת בסיס. hLabs/hRabs: מיקום שורש כף היד במערכת הלוחם (לא יחסית לחזה).
// hLbody/hRbody: יחסית לחזה, במערכת הגוף המסובב (קדימה, למעלה, ימינה).
function mk(base, o = {}) {
  const p = clonePose(base);
  for (const k in o) {
    if (k.endsWith('abs') || k.endsWith('body') || k === 'hiki') continue;
    p[k] = Array.isArray(o[k]) ? o[k].slice() : o[k];
  }
  const c = chestOf(p);
  const R = Ry(p.rot[0] + p.tw);
  for (const s of ['L', 'R']) {
    if (o['h' + s + 'abs']) p['h' + s] = sub(o['h' + s + 'abs'], c);
    if (o['h' + s + 'body']) p['h' + s] = mv(R, o['h' + s + 'body']);
    if (o['e' + s + 'body']) p['e' + s] = mv(R, o['e' + s + 'body']);
  }
  if (o.hiki) for (const s of o.hiki) hikite(p, s);
  return p;
}

const BASE = {
  pel: [0, 0.86, 0], rot: [0, 0, 0], tw: 0, head: [0, 0],
  fL: [0, 0, -0.1], fLr: [0, 0, 0], kL: [1, 0, 0],
  fR: [0, 0, 0.1], fRr: [0, 0, 0], kR: [1, 0, 0],
  hL: [0, -0.5, -0.25], eL: [-1, 0, -0.3], gL: [PI / 2, 0],
  hR: [0, -0.5, 0.25], eR: [-1, 0, 0.3], gR: [PI / 2, 0],
};

// ---------- עמידות יסוד ----------

// קמאה חופשית כפי שנראית בקומיטה של שוטוקאן אושימה (דוג'ו תל אביב): עמידה ארוכה ונמוכה,
// גו זקוף בהאנמי, שתי הידיים פתוחות מול הגוף, הקדמית בגובה הכתף והאחורית מול מקלעת השמש.
export const KAMAE = mk(BASE, {
  pel: [0, 0.80, 0], rot: d(40, 3, 0), head: d(0, 4),
  fL: [0.36, 0, -0.11], fLr: d(5, 0, 0), kL: [1, 0, 0.05],
  fR: [-0.36, 0, 0.13], fRr: d(50, 0, 0), kR: [0.65, 0, 0.75],
  hLabs: [0.53, 1.285, -0.065], eL: [-0.2, -1, -0.23], gL: [PI / 2, 1],
  hRabs: [0.295, 1.125, 0.075], eR: [-0.4, -1, 0.38], gR: [PI / 2, 1],
});

solidify(KAMAE, 8);

// מוסובי-דאצ'י: עקבים צמודים, לקידה
export const STAND = mk(BASE, {
  pel: [0, 0.945, 0],
  fL: [0, 0, -0.06], fLr: d(-25, 0, 0), kL: [1, 0, -0.3],
  fR: [0, 0, 0.06], fRr: d(25, 0, 0), kR: [1, 0, 0.3],
  hLabs: [0.02, 0.87, -0.25], eL: [-1, 0, -0.3], gL: [PI / 2, 1],
  hRabs: [0.02, 0.87, 0.25], eR: [-1, 0, 0.3], gR: [PI / 2, 1],
});

const BOW = mk(STAND, {
  pel: [-0.05, 0.945, 0], rot: d(0, 28, 0),
  hLabs: [0.07, 0.85, -0.24], hRabs: [0.07, 0.85, 0.24],
});

// האצ'יג'י-דאצ'י (יוי): רגליים ברוחב הכתפיים, אגרופים לפני הגוף
const YOI = mk(STAND, {
  pel: [0, 0.935, 0],
  fL: [0, 0, -0.17], fLr: d(-15, 0, 0), fR: [0, 0, 0.17], fRr: d(15, 0, 0),
  hLabs: [0.15, 0.86, -0.13], eL: [-0.5, 0, -1], gL: [0, 0],
  hRabs: [0.15, 0.86, 0.13], eR: [-0.5, 0, 1], gR: [0, 0],
});

// ---------- טכניקות ----------
const T = {};
function def(id, o) { o.id = id; o.dur = o.keys[o.keys.length - 1].t; T[id] = o; return o; }
const K = (t, pose, ease = 'io', kime = false) => ({ t, pose, ease, kime });

// --- צוקי ---
for (const [lv, y] of [['c', Y_CHUDAN], ['j', Y_JODAN]]) {
  const cls = lv === 'j' ? 'J' : 'C';

  // קיזאמי-צוקי (מאה-טה): היד הקדמית, עם יורי-אשי קצר
  {
    const kime = mk(KAMAE, {
      pel: [0.20, 0.785, -0.018], rot: d(54, 6, 0), tw: 6*D2R,
      fL: [0.54, 0, -0.11], fR: [-0.20, 0, 0.13],
      hLabs: [1.05, y, -0.02], eL: [0, -1, -0.3], gL: [0, 0], hiki: ['R'],
    });
    def('kizami_' + lv, {
      name: 'kizami-zuki', he: 'קיזאמי־צוקי', kind: 'attack', lv,
      keys: [K(0.12, kime, 'punch', true), K(0.27, kime), K(0.48, shiftPose(KAMAE, 0.16))],
      hit: { from: 0.07, to: 0.17, limb: 'handL', dmg: 6, cls },
      advance: 0.16,
    });
  }

  // גיאקו-צוקי: היד האחורית, המותן נדחפת קדימה, רגל אחורית ישרה
  {
    const kime = mk(KAMAE, {
      pel: [0.18, 0.735, -0.025], rot: d(-8, 7, 0), tw: -14 * D2R,
      fL: [0.62, 0, -0.14], fLr: d(0, 0, 0),
      fRr: d(40, 0, 0), kR: [0.83, 0, 0.4],
      hRabs: [lv === 'j' ? 0.90 : 0.98, y, 0.02], eR: [0, -1, 0.3], gR: [0, 0], hiki: ['L'],
    });
    def('gyaku_' + lv, {
      name: 'gyaku-zuki', he: 'גיאקו־צוקי', kind: 'attack', lv,
      keys: [K(0.15, kime, 'punch', true), K(0.36, kime), K(0.60, KAMAE)],
      hit: { from: 0.09, to: 0.21, limb: 'handR', dmg: 10, cls },
      advance: 0,
    });
  }

  // אוי-צוקי: צעד מלא קדימה, האגרוף מגיע עם נחיתת הרגל
  {
    const mid = mk(KAMAE, {
      pel: [0.36, 0.764, -0.062], rot: d(21, 6, 0), tw: 7*D2R,
      fLr: d(-20, 0, 0),
      fR: [0.30, 0.042, 0.065], fRr: d(10, 9, 0), kR: [1, 0, 0.1],
      hLabs: [0.78, 1.24, -0.03], gL: [PI / 2, 0], hiki: ['R'],
    });
    const kime = mk(KAMAE, {
      // הגוף כולו מושלך אל המכה: גו נוטה קדימה, הכתף המכה נדחפת פנימה, רגל אחורית ישרה
      pel: [0.87, 0.728, 0.023], rot: d(-16, 10, 0), tw: -12 * D2R,
      fL: [0.36, 0, -0.11], fLr: d(-40, 0, 0), kL: [0.85, 0, -0.38],
      fR: [1.24, 0, 0.11], fRr: d(0, 0, 0), kR: [1, 0, 0],
      hRabs: [1.71, y - 0.02, 0.0], eR: [0, -1, 0.3], gR: [0, 0], hiki: ['L'],
    });
    def('oi_' + lv, {
      name: 'oi-zuki', he: 'אוי־צוקי', kind: 'attack', lv,
      keys: [K(.19, mid, 'in'), K(0.35, kime, 'lunge', true), K(0.62, kime), K(0.92, shiftPose(mirrorPose(KAMAE), 0.88))],
      hit: { from: 0.27, to: 0.42, limb: 'handR', dmg: 14, cls },
      advance: 0.88, sw: true,
    });
  }
}

// --- מאה-גרי: הרגל האחורית, הרמת ברך, שליחה וחזרה מהירה ---
for (const lv of ['c', 'j']) {
  const chamber = mk(KAMAE, {
    pel: [0.30, 0.864, -0.076], rot: d(10, 2, -2), fLr: d(-15, 0, 0),
    fR: [0.635, 0.432, 0.055], fRr: d(0, 54, 0), kR: [1, 0.65, 0],
    hLbody: [.36,-.02,-.11], hRbody: [.27,-.095,.18], gL: [1.42,.74], gR: [1.58,.7],
  });
  const ext = lv === 'c'
    ? mk(KAMAE, {
      pel: [0.333, 0.87, -0.068], rot: d(-4, -3, -1), tw: 9*D2R, fLr: d(-20, 0, 0),
      fR: [1.173, 0.98, 0.022], fRr: d(0, -51, 0), kR: [0, 1, 0], hLbody: [.41,-.04,-.1], hRbody: [.22,-.13,.22], gL: [1.44,.65], gR: [1.58,.5],
    })
    : mk(KAMAE, {
      pel: [0.326, 0.875, -0.06], rot: d(-4, -7, -2), tw: 10*D2R, fLr: d(-20, 0, 0),
      fR: [1.008, 1.313, 0.02], fRr: d(0, -63, 0), kR: [0, 1, 0], hLbody: [.41,-.04,-.1], hRbody: [.22,-.13,.22], gL: [1.44,.65], gR: [1.58,.5],
    });
  def('mae_' + lv, {
    name: 'mae-geri', he: 'מאה־גרי', kind: 'attack', lv,
    keys: [K(.19, chamber), K(.30, ext, 'kick', true), K(.325, ext), K(.442, chamber, 'recoil'), K(.66, KAMAE)],
    hit: { from: .235, to: .34, limb: 'footR', dmg: lv === 'j' ? 15 : 12, cls: lv === 'j' ? 'J' : 'G' },
    advance: 0,
  });
}

// --- מאוואשי-גרי: הרגל האחורית במעגל, כף הרגל התומכת מסתובבת ---
for (const lv of ['c', 'j']) {
  const arms = { hRbody: [.26, -.055, .25], eRbody: [-.3, -1, .4], hLbody: [.30, -.14, -.12], eLbody: [-.3, -1, -.4], gL: [1.55,.36], gR: [1.3,.58] };
  const counter = { ...arms, hLbody: [.31,-.23,-.33], hRbody: [.31,.045,.36], tw: .36 };
  const chamber = mk(KAMAE, {
    pel: [0.28, 0.855, -0.063], rot: d(-38, -5, -7), tw: .30,
    fLr: d(-60, 0, 0), kL: [0.85, 0, -0.38],
    fR: [0.38, 0.755, 0.66], fRr: d(81, 22, -35), kR: [1, 0.36, 0.4], ...arms,
  });
  const ext = lv === 'c'
    ? mk(KAMAE, {
      pel: [0.298, 0.872, -0.074], rot: d(-79, -4, -18),
      fLr: d(-100, 0, 0), kL: [0.2, 0, -1],
      fR: [1.197, 1.032, 0.005], fRr: d(-42, -16, -68), kR: [0, 0.22, 1], ...counter,
    })
    : mk(KAMAE, {
      pel: [0.29, 0.87, -0.078], rot: d(-79, -5, -29),
      fLr: d(-100, 0, 0), kL: [0.2, 0, -1],
      fR: [0.959, 1.389, 0.005], fRr: d(-44, -32, -68), kR: [0, 0.32, 1], ...counter,
    });
  def('mawashi_' + lv, {
    name: 'mawashi-geri', he: 'מאוואשי־גרי', kind: 'attack', lv,
    keys: [K(.205, chamber), K(.35, ext, 'kick', true), K(.385, ext), K(.53, chamber, 'recoil'), K(.79, KAMAE)],
    hit: { from: .26, to: .39, limb: 'footR', dmg: lv === 'j' ? 18 : 14, cls: lv === 'j' ? 'J' : 'C' },
    advance: 0,
  });
}

// --- יוקו-גרי קקומי: הרגל האחורית נאספת אל הקדמית, והקדמית נשלחת בצד הגוף ---
{
  const stepup = mk(KAMAE, {
    pel: [0.22, 0.85, 0], rot: d(70, 0, 0),
    fR: [0.14, 0, 0.13], fRr: d(85, 0, 0), kR: [0.2, 0, 1],
  });
  const chamber = mk(stepup, {
    pel: [0.219, 0.875, 0.032], rot: d(85, 0, 8),
    fL: [0.37, 0.52, -0.02], fLr: d(80, 0, 0), kL: [1, 0.7, 0],
    hLbody: [0.02, -0.20, -0.30], hRbody: [0.22, -0.16, 0.10],
  });
  const ext = mk(stepup, {
    pel: [0.236, 0.885, 0.039], rot: d(90, 0, 25),
    fL: [1.173, 1.005, 0], fLr: d(99, 5, 46), kL: [0, 1, 0],
    hLbody: [.18, -.085, -.38], eLbody: [.36, -.65, -.3], hRbody: [0.24, -0.14, 0.08],
  });
  def('yoko', {
    name: 'yoko-geri kekomi', he: 'יוקו־גרי קקומי', kind: 'attack', lv: 'c',
    keys: [K(0.15, stepup), K(0.28, chamber), K(0.418, ext, 'kick', true), K(0.485, ext), K(0.62, chamber, 'recoil'), K(0.82, shiftPose(KAMAE, 0.50))],
    hit: { from: .34, to: .48, limb: 'footL', dmg: 16, cls: 'C' },
    advance: 0.50,
  });
}

// --- אושירו-גרי: סיבוב לאחור על הרגל הקדמית ובעיטת עקב ישרה ---
{
  const tuck = { hLbody: [0.22, -0.18, -0.12], eLbody: [-0.2, -1, -0.5], hRbody: [0.22, -0.18, 0.12], eRbody: [-0.2, -1, 0.5] };
  const pivot = mk(KAMAE, {
    pel: [0.30, 0.86, -0.04], rot: d(132, 6, 0), head: d(193,6), tw: .23,
    fLr: d(132, 0, 0), kL: [-0.87, 0, 0.5],
    fR: [0.128, 0.112, -0.018], fRr: d(160, 20, 0), kR: [-0.9, 0, 0.3], ...tuck,
  });
  const chamber = mk(KAMAE, {
    pel: [0.34, 0.86, -0.05], rot: d(180, 20, 0), head: d(300, 4), tw: .39,
    fLr: d(180, 0, 0), kL: [-1, 0, 0],
    fR: [0.36, 0.42, -0.12], fRr: d(180, 40, 0), kR: [-1, -0.3, 0], ...tuck,
  });
  const ext = mk(KAMAE, {
    pel: [0.42, 0.86, -0.05], rot: d(180, 38, 0), head: d(310, 6), tw: .45,
    fLr: d(180, 0, 0), kL: [-1, 0, 0],
    fR: [1.25, 0.994, -0.12], fRr: d(180, 69, 0), kR: [0, -1, 0], ...tuck,
  });
  const fin = shiftPose(mirrorPose(KAMAE), 0.72);
  fin.rot[0] += 2 * PI; fin.fRr[0] += 2 * PI; fin.fLr[0] += 2 * PI; // ממשיכים את הסיבוב באותו כיוון
  def('ushiro', {
    name: 'ushiro-geri', he: 'אושירו־גרי', kind: 'attack', lv: 'c',
    keys: [K(0.18, pivot), K(0.30, chamber), K(.447, ext, 'kick', true), K(.515, ext), K(.66, chamber, 'recoil'), K(.934, fin)],
    hit: { from: .365, to: .51, limb: 'footR', dmg: 18, cls: 'G' },
    advance: 0.72, sw: true,
  });
}

// --- חסימות: היד הקדמית חוסמת, השנייה בהיקיטה ---
{
  const st = { pel: [-0.035, 0.758, 0.022], rot: d(50, 0, 0), tw: -5*D2R };
  const stPrep = { pel: [-0.01, 0.81, 0], rot: d(40, 2, 0) };
  const blockDef = (id, name, he, prep, kime, covers) => def(id, {
    name, he, kind: 'block',
    keys: [K(.083, prep), K(.216, kime, 'block', true), K(0.42, kime), K(0.58, KAMAE)],
    block: { from: 0.08, to: 0.44, covers }, hold: 0.30,
    advance: 0,
  });

  // אגה-אוקה: האמה עולה באלכסון אל מעל המצח
  blockDef('age', 'age-uke', 'אגה־אוקה',
    mk(KAMAE, { ...stPrep, hRabs: [0.36, 1.45, 0.0], gR: [PI / 2, 0], hLabs: [0.16, 1.08, 0.08], gL: [PI, 0] }),
    mk(KAMAE, { ...st, hLabs: [0.22, 1.60, 0.10], eL: [0.2, -0.3, -1], gL: [150 * D2R, 0], hiki: ['R'] }),
    ['J']);

  // אודה-אוקה: מבחוץ פנימה, המרפק בזווית ישרה
  blockDef('ude', 'ude-uke', 'אודה־אוקה',
    mk(KAMAE, { ...stPrep, hLabs: [0.05, 1.50, -0.30], eL: [-0.3, -0.2, -1], gL: [0, 0], hRabs: [0.34, 1.20, 0.0] }),
    mk(KAMAE, { ...st, hLabs: [0.50, 1.27, 0.04], eL: [0, -1, -0.15], gL: [PI, 0], hiki: ['R'] }),
    ['C']);

  // גדאן-בראי: מהכתף הנגדית למטה, מעל הברך הקדמית
  blockDef('gedan', 'gedan-barai', 'גדאן־בראי',
    mk(KAMAE, { ...stPrep, hLabs: [0.145, 1.423, 0.175], eL: [0, -1, -0.2], gL: [PI, 0], hRabs: [0.344, 1.025, 0.026] }),
    mk(KAMAE, { ...st, hLabs: [0.49, 0.82, -0.15], eL: [-0.6, 0.2, -0.6], gL: [0, 0], hiki: ['R'] }),
    ['G']);

  // שוטו-אוקה בקוקוטסו-דאצ'י: המשקל על הרגל האחורית, יד סכין
  const koku = {
    pel: [-0.17, 0.735, 0.03], rot: d(80, 0, 0),
    fLr: d(0, 0, 0), kL: [1, 0, 0],
    fRr: d(90, 0, 0), kR: [-0.1, 0, 1],
  };
  blockDef('shuto', 'shuto-uke', 'שוטו־אוקה',
    mk(KAMAE, { ...koku, pel: [-0.07, 0.80, 0.01], rot: d(60, 0, 0), hLabs: [0.0, 1.42, 0.16], gL: [PI, 1], hRabs: [0.22, 1.15, 0.05], gR: [0, 1] }),
    mk(KAMAE, { ...koku, hLabs: [0.44, 1.19, -0.06], eL: [0, -1, -0.1], gL: [60 * D2R, 1], hRabs: [0.075, 1.065, 0.209], eR: [-0.5, -0.5, 0.7], gR: [PI, 1] }),
    ['C']);
}

// --- תנועה: יורי-אשי ---
def('stepF', {
  name: '', he: '', kind: 'move',
  keys: [K(.20, shiftPose(KAMAE, .18), 'step')],
  advance: 0.18,
});
def('stepB', {
  name: '', he: '', kind: 'move',
  keys: [K(.20, shiftPose(KAMAE, -.18), 'step')],
  advance: -0.18,
});

// --- תגובות לפגיעה ---
{
  const pj = mk(KAMAE, { pel: [-0.08, 0.82, 0], rot: d(35, -16, 0), head: [0, -25 * D2R] });
  def('hitJ', { name: '', he: '', kind: 'react', keys: [K(0.08, pj, 'out'), K(0.22, pj), K(0.46, KAMAE)], advance: 0 });
  const pc = mk(KAMAE, { pel: [-0.10, 0.77, 0], rot: d(35, 24, 0), head: [0, 10 * D2R], hLabs: [0.25, 1.0, -0.08], hRabs: [0.18, 0.98, 0.08] });
  def('hitC', { name: '', he: '', kind: 'react', keys: [K(0.08, pc, 'out'), K(0.24, pc), K(0.50, KAMAE)], advance: 0 });

  // נוקאאוט: הברכיים קורסות, נפילה לאחור
  const k1 = mk(KAMAE, { pel: [-0.15, 0.62, 0], rot: d(20, -10, 0), head: [0, -20 * D2R], hLabs: [0.10, 0.95, -0.25], hRabs: [0.0, 0.90, 0.25], gL: [PI / 2, 1], gR: [PI / 2, 1] });
  const k2 = mk(KAMAE, {
    pel: [-0.42, 0.27, 0], rot: d(8, -45, 0), head: [0, -10 * D2R],
    fL: [0.24, 0, -0.15], fLr: d(-10, 0, 0), kL: [0, 1, -0.2], fR: [0.02, 0, 0.18], fRr: d(15, 0, 0), kR: [0, 1, 0.3],
    hLabs: [-0.55, 0.30, -0.40], hRabs: [-0.62, 0.30, 0.40], gL: [0, 1], gR: [0, 1],
  });
  const k3 = mk(KAMAE, {
    pel: [-0.55, 0.13, 0], rot: d(0, -86, 0), head: [0, -38 * D2R],
    fL: [0.25, 0, -0.16], fLr: d(-12, 0, 0), kL: [0, 1, -0.2], fR: [0.16, 0, 0.20], fRr: d(15, 0, 0), kR: [0, 1, 0.3],
    hLabs: [-0.92, 0.05, -0.52], eL: [0, -1, -1], hRabs: [-1.12, 0.05, 0.50], eR: [0, -1, 1], gL: [PI, 1], gR: [PI, 1],
  });
  def('ko', { name: '', he: '', kind: 'ko', keys: [K(0.25, k1, 'out'), K(0.62, k2, 'in'), K(0.90, k3, 'out')], advance: 0, stay: true });
}

// --- טקס: ריי בתחילת הקרב, יאמה בסופו ---
def('rei', {
  name: 'rei', he: 'רֵיי', kind: 'cine',
  keys: [K(0.5, STAND), K(1.1, BOW), K(1.6, BOW), K(2.2, STAND), K(2.6, STAND), K(3.1, KAMAE)],
  advance: 0,
});
def('yame', {
  name: 'yame', he: 'יאמה', kind: 'cine',
  keys: [K(0.6, KAMAE), K(1.3, YOI), K(2.0, YOI), K(2.5, STAND), K(3.1, BOW), K(3.6, BOW), K(4.2, STAND)],
  advance: 0, stay: true,
});

export const TECH = T;

// גרסאות משוקפות (לעמידת ימין-קדימה), מחושבות פעם אחת
for (const id in T) {
  const t = T[id];
  const strike = t.keys.find(k => k.kime);
  if (strike && t.hit?.limb.startsWith('hand')) punchTarget(strike.pose, t.hit.limb.at(-1));
  t.keys.forEach((k,i)=>{ if (i && k.pose===t.keys[i-1].pose) k.ease='hold'; });
  t.keysM = t.keys.map((k) => ({ t: k.t, ease: k.ease, kime: k.kime, pose: mirrorPose(k.pose) }));
}

const EASE = {
  lin: (u) => u,
  in: (u) => u * u,
  out: (u) => 1 - (1 - u) * (1 - u),
  io: (u) => u * u * (3 - 2 * u),
};
export const ease = (name, u) => (EASE[name] || EASE.io)(u);

// Move each half of a sliding step independently. At transfer both soles
// are down; the following foot never leaves before the leading one lands.
const arch = t => 16*t*t*(1-t)*(1-t);
function transition(tech, key, a, b, u, mirrored, out) {
  const side = s => mirrored ? (s === 'L' ? 'R' : 'L') : s;
  const target = tech.hit && side(tech.hit.limb.at(-1));
  const isKick = tech.hit?.limb.startsWith('foot');
  const step = key.ease === 'step';
  const pull = key.ease === 'recoil';
  const extend = key.ease === 'kick';
  const lunge = key.ease === 'lunge';
  const punch = lunge || key.ease === 'punch';
  const returning = key.t === tech.dur;
  const support = side('L');
  const other = side('R');
  const w = {core:ease(key.ease,u)};
  if (tech.kind==='cine') {
    const first=tech.id==='rei' ? other : support;
    w['f'+first]=smooth(u*2);
    w['f'+(first==='L'?'R':'L')]=smooth(u*2-1);
    w.look=smooth((u-.04)/.96);
  } else if (step) {
    const first = tech.advance > 0 ? support : other;
    w.core = mix(u, smooth(u), .35);
    w['f'+first] = smooth(u*2);
    w['f'+(first==='L'?'R':'L')] = smooth(u*2-1);
  } else if (punch || key.ease === 'block') {
    w.core = lunge ? 1-(1-u)**2 : smooth(u/.92);
    w.twist = smooth((u-.08)/.88);
    w.feet = lunge ? 1-(1-u)**1.6 : smooth(u/.87);
    w.arms = smooth((u-.035)/.92);
    // A rising or sweeping block travels farther than a straight
    // punch. Begin the arc as soon as the chamber clears the ribs.
    w['h'+(target||support)] = key.ease==='block' ? smooth(u) : snap((u-.06)/.94);
    w.grip = smooth(u/.6);
    w.roll = smooth((u-.35)/.65);
    if (tech.name==='kizami-zuki') {
      w['f'+support] = smooth(u/.61);
      w['f'+other] = smooth((u-.61)/.39);
    }
  } else if (extend || pull) {
    w.core = smooth(u/.94);
    w.kick = target;
    w.thigh = extend ? smooth(u/.88) : smooth((u-.08)/.92);
    w.shin = extend ? snap(u) : 1-snap(1-u);
    w['f'+target+'r'] = smooth(u);
    w.arms = smooth((u-.06)/.94);
  } else if (isKick) {
    // Load the standing leg first, leave time to settle after the return.
    w.core = returning ? smooth((u-.10)/.90) : smooth(u/.94);
    w.feet = returning ? smooth(u/.91) : smooth((u-.13)/.87);
    w.twist = smooth(u);
    w.arms = smooth((u-.09)/.91);
    if (tech.id==='ushiro') w.look = smooth(u/.89);
  } else if (returning && (tech.hit || tech.block)) {
    w.core = smooth((u-.08)/.92);
    w.arms = smooth(u/.91);
    w.grip = smooth((u-.20)/.8);
    w.feet = smooth(u/.93);
  } else if (tech.kind==='react') {
    w.look = smooth((u-.12)/.88);
    w.arms = smooth((u-.18)/.82);
  }
  w.shape = p => {
    if (step) {
      p.pel[1] -= .012*arch(u);
      p.pel[2] += .018*(mirrored?-1:1)*Math.sin(2*PI*u)*Math.sign(tech.advance);
    }
    if (tech.kind==='cine' && Math.abs(a.fL[0]-b.fL[0])>.2) {
      p.pel[0]+=arch(u)*(tech.id==='rei' ? -.135 : -.155);
      p.pel[1]-=.018*arch(u);
    }
    if (isKick && !extend && !pull && a['f'+target][1]!==b['f'+target][1]) {
      const foot = p['f'+target], dir = target==='L'?-1:1;
      if (tech.name==='mae-geri') {
        foot[1] -= .105*arch(w.feet);
        foot[2] += dir*.053*arch(w.feet);
      }
      if (tech.id==='ushiro' && returning) foot[2] -= dir*.205*arch(w.feet);
    }
    for (const s of ['L','R']) {
      const f='f'+s, delta=Math.hypot(a[f][0]-b[f][0],a[f][2]-b[f][2]);
      if (a[f][1] || b[f][1] || delta < .028 || tech.kind==='ko') continue;
      const lift = arch(w[f]??w.feet??w.core);
      p[f][1] += Math.min(.038,delta*.11)*lift;
      p[f+'r'][1] += lift*(delta>.22 ? .122 : .053);
    }
  };
  // Holding kime is a true stop. Do not repeat an avoidance arc, even
  // in the mirrored set, where equal keys have distinct array objects.
  if (key.ease==='hold') w.core=w.feet=w.arms=w.look=0;
  interpolate(a,b,w,out);
  return solidify(out, 3);
}

export function poseAt(tech, t, from, mirrored = false, out = {}) {
  const keys = mirrored ? tech.keysM : tech.keys;
  if (tech.kind==='react' || tech.kind==='ko') {
    // The upper body recoils first. Give an interrupted kick time to
    // come down and a turning fighter time to unwind onto the near side.
    const hit=keys[0].pose, stop=keys[1].t;
    if(t<stop && tech.kind==='react') {
      const a=nearestTurn(from,hit);
      const shock=smooth(t/keys[0].t), recovery=smooth(t/stop);
      const w={core:recovery,feet:smooth((t/stop-.08)/.92),arms:smooth((t/stop-.04)/.96),
        shape:p=>{
          p.rot[1]=mix(a.rot[1],hit.rot[1],shock);
          p.head[1]=mix(a.head[1],hit.head[1],smooth(t/(keys[0].t*1.25)));
          p.pel[0]=mix(a.pel[0],hit.pel[0],shock);
        }};
      return solidify(interpolate(a,hit,w,out),3);
    }
    if (tech.kind==='ko') from=nearestTurn(from,hit);
  }
  let prev = from, t0 = 0;
  for (const k of keys) {
    if (t <= k.t || k.t===tech.dur) {
      const u = Math.max(0,Math.min(1,(t-t0)/(k.t-t0)));
      return transition(tech,k,prev,k.pose,u,mirrored,out);
    }
    prev = k.pose; t0 = k.t;
  }
}

function nearestTurn(from,target) {
  const p=clonePose(from);
  for(const key of ['rot','fLr','fRr']) p[key][0]=target[key][0]+wrap(from[key][0]-target[key][0]);
  return p;
}

// Use the actual foot frame for the striking surface, shared by the range
// estimate and the collision test. The heel leads a back kick.
export function strikingPoint(tech,J,limb) {
  if (!limb.startsWith('foot')) return J[limb];
  const side=limb.at(-1);
  const point=tech.id==='ushiro' ? [-.045,-.04,0]
    : tech.id==='yoko' ? [0,-.07,side==='L'?-.03:.03] : [.115,-.046,0];
  return add(J['an'+side],mv(J['F'+side],point));
}

export const REACH = {};
for (const id in T) {
  const t = T[id];
  if (!t.hit) continue;
  let best = -1, y = 0;
  for (let s = t.hit.from; s <= t.hit.to; s += 0.005) {
    const J = solve(poseAt(t, s, KAMAE));
    const p = strikingPoint(t,J,t.hit.limb);
    if (t.hit.cls==='J' && p[1]<1.39) continue;
    if (p[0] > best) { best = p[0]; y = p[1]; }
  }
  REACH[id] = { x: best, y };
}

// מיפוי פעולה + גובה לטכניקה
export function techFor(action, level) {
  switch (action) {
    case 'kizami': return level === 'down' ? T.kizami_c : T.kizami_j;
    case 'gyaku': return level === 'up' ? T.gyaku_j : T.gyaku_c;
    case 'oi': return level === 'up' ? T.oi_j : T.oi_c;
    case 'mae': return level === 'up' ? T.mae_j : T.mae_c;
    case 'mawashi': return level === 'up' ? T.mawashi_j : T.mawashi_c;
    case 'yoko': return T.yoko;
    case 'ushiro': return T.ushiro;
    case 'block': return level === 'up' ? T.age : level === 'down' ? T.gedan : T.ude;
    case 'shuto': return T.shuto;
  }
  return null;
}
