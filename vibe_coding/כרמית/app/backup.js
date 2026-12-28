// A full backup of everything in the app, as one ZIP that opens into folders anyone can browse: every quiz in a
// folder of its own with its riddles as pictures and text, the whole pool by category, the letters, the bundles,
// what players wrote and rated, and the "גבר גבר" requests. Alongside, one JSON file with all the data exactly
// as it is in the database (images replaced by their paths in the ZIP), from which the app could be restored.
import { GENERAL, LEVELS, loadRiddles, loadQuizzes, loadBundles, loadLetters, loadCategories, loadRatings,
  loadComments, loadVisits, loadGever, primaryAnswer, hasAnswer, levelLabel, playerPath } from './fb.js?v=202612281029';
import { makeZip } from './zip.js?v=202612281029';

const BOM = '﻿';   // so that Notepad and Excel read the Hebrew right
const enc = new TextEncoder();
const text = (s) => enc.encode(BOM + s.replace(/\r?\n/g, '\r\n'));

const pad = (n, w = 2) => String(n).padStart(w, '0');
const dayOf = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
// Firestore timestamps (or the plain numbers of the tests) as a Date, or null.
function asDate(t) {
  if (!t) return null;
  if (typeof t.toDate === 'function') return t.toDate();
  if (typeof t.seconds === 'number') return new Date(t.seconds * 1000);
  const d = new Date(t);
  return isNaN(d) ? null : d;
}
const when = (t) => {
  const d = asDate(t);
  return d ? `${pad(d.getDate())}/${pad(d.getMonth() + 1)}/${d.getFullYear()} ${pad(d.getHours())}:${pad(d.getMinutes())}` : '';
};

// A name that every operating system accepts as a file or folder name.
function safeName(s, fallback = 'ללא שם') {
  const t = String(s || '').replace(/[\u0000-\u001f\u007f/\\:*?"<>|]+/g, ' ').replace(/\s+/g, ' ')
    .replace(/^[\s.]+|[\s.]+$/g, '').slice(0, 60).trim();
  return t || fallback;
}
// Hands out names that are unique within one folder: "X", "X (2)", ...
function namer() {
  const used = new Set();
  return (s) => {
    let n = s, i = 1;
    while (used.has(n.toLowerCase())) n = `${s} (${++i})`;
    used.add(n.toLowerCase());
    return n;
  };
}

function dataUrlBytes(url) {
  const m = /^data:([^;,]+)?(;base64)?,(.*)$/s.exec(url || '');
  if (!m) return null;
  const ext = { 'image/jpeg': 'jpg', 'image/png': 'png', 'image/gif': 'gif', 'image/webp': 'webp' }[m[1]] || 'jpg';
  const raw = m[2] ? atob(m[3]) : decodeURIComponent(m[3]);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i) & 0xff;
  return { ext, bytes };
}

// Firestore values as plain JSON: timestamps become ISO dates.
function plain(v) {
  if (v == null || typeof v !== 'object') return v;
  const d = typeof v.toDate === 'function' ? v.toDate() : null;
  if (d) return d.toISOString();
  if (Array.isArray(v)) return v.map(plain);
  return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]));
}

const csvCell = (v) => {
  const s = v == null ? '' : String(v);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};
const csv = (rows) => rows.map((r) => r.map(csvCell).join(',')).join('\n');

const lines = (pairs) => pairs.filter(([, v]) => v !== '' && v != null && v !== false)
  .map(([k, v]) => (k ? `${k}: ${v}` : v)).join('\n');

// progress(message) is called along the way. Returns { blob, filename, counts }.
export async function buildBackup(progress = () => {}) {
  progress('טוען את כל הנתונים…');
  const soft = (p) => p.catch((e) => { console.error(e); return null; });
  const [riddles, quizzes, letters, bundles, categories, gever, ratings, comments, visits] = await Promise.all([
    loadRiddles(), loadQuizzes(), soft(loadLetters()), soft(loadBundles()), soft(loadCategories()), soft(loadGever()),
    soft(loadRatings()), soft(loadComments()), soft(loadVisits())]);
  const now = new Date();
  const ROOT = `גיבוי חידונים ${dayOf(now)}`;
  const files = [];
  const add = (path, data) => files.push({ name: `${ROOT}/${path}`, data });
  const addImg = (path, url) => {
    const b = dataUrlBytes(url);
    if (!b) return '';
    add(`${path}.${b.ext}`, b.bytes);
    return `${path}.${b.ext}`;
  };

  const byId = new Map(riddles.map((r) => [r.id, r]));
  const cats = categories || [];
  const catName = (r) => cats.find((c) => c.id === r.category)?.name || GENERAL;
  const letterName = (id) => (letters || []).find((l) => l.id === id)?.name || (id ? '(מכתב שנמחק)' : '');
  const oldestFirst = (a, b) => (asDate(a.created) || 0) - (asDate(b.created) || 0);
  const quizzesAsc = [...quizzes].sort(oldestFirst);
  const quizTitle = (q) => q.title || 'ללא שם';
  const quizTitleById = (id) => { const q = quizzes.find((x) => x.id === id); return q ? quizTitle(q) : '(חידון שנמחק)'; };
  const riddleTitle = (r) => (!hasAnswer(r) ? 'בלי תשובה עדיין' : r.answerType === 'image' ? (r.question || 'תשובה בתמונה') : primaryAnswer(r));
  const playUrl = (q) => new URL(`index.html?q=${q.id}`, location.href).href;

  function riddleInfo(r) {
    const others = r.answerType === 'text' ? (r.answers || []).filter((a) => a !== primaryAnswer(r)) : [];
    const inQuizzes = quizzesAsc.filter((q) => (q.riddleIds || []).includes(r.id)).map((q) => `"${quizTitle(q)}"`);
    return lines([
      ['התשובה', !hasAnswer(r) ? 'עוד אין' : r.answerType === 'image' ? 'בתמונה (הקובץ "תשובה")' : primaryAnswer(r)],
      ['תשובות נוספות שמתקבלות', others.join(' / ')],
      ['מילות הסבר לתשובה', r.answerNote || ''],
      ['השאלה', r.question || ''],
      ['רמז', r.hint || ''],
      ['קטגוריה', catName(r)],
      ['המשפט שבשקופית', r.slide?.text || ''],
      ['', r.aiImage ? 'התמונה נוצרה בבינה מלאכותית' : ''],
      ['מופיעה בחידונים', inQuizzes.join(', ') || 'אף אחד'],
      ['נוצרה', [when(r.created), r.by].filter(Boolean).join(', ')],
      ['מזהה במסד', r.id],
    ]) + '\n';
  }
  // A riddle's folder: the riddle picture, the answer picture if there is one, and a text file.
  function riddleFolder(dir, r) {
    addImg(`${dir}/חידה`, r.image);
    if (r.answerType === 'image') addImg(`${dir}/תשובה`, r.answerImage);
    add(`${dir}/על החידה.txt`, text(riddleInfo(r)));
  }

  // ---- the pool, by category: the JSON points at these pictures ----
  progress('מכין את מאגר החידות…');
  const POOL = 'מאגר החידות לפי קטגוריות';
  const riddlePaths = {};
  const catFolders = namer();
  for (const cat of [{ id: '', name: GENERAL }, ...cats]) {
    const inCat = riddles.filter((r) => (cat.id ? r.category === cat.id : !cats.some((c) => c.id === r.category)))
      .sort(oldestFirst);
    if (!inCat.length) continue;
    const catDir = `${POOL}/${catFolders(safeName(cat.name))}`;
    const names = namer();
    for (const r of inCat) {
      const dir = `${catDir}/${names(safeName(riddleTitle(r)))}`;
      riddleFolder(dir, r);
      riddlePaths[r.id] = {
        image: dataUrlBytes(r.image) ? `${dir}/חידה.${dataUrlBytes(r.image).ext}` : '',
        answerImage: r.answerType === 'image' && dataUrlBytes(r.answerImage) ? `${dir}/תשובה.${dataUrlBytes(r.answerImage).ext}` : '',
      };
    }
  }

  // ---- the quizzes, each with its riddles in order ----
  const QUIZ = 'חידונים';
  const quizNames = namer();
  const quizPaths = {};
  const path = playerPath(quizzes);
  const pathPlaced = quizzes.some((q) => Number.isInteger(q.path) && (q.riddleIds || []).length);
  quizzesAsc.forEach((q, qi) => {
    progress(`מכין חידון ${qi + 1} מתוך ${quizzesAsc.length}…`);
    const dir = `${QUIZ}/${quizNames(`${pad(qi + 1)} ${safeName(quizTitle(q))}`)}`;
    const cover = addImg(`${dir}/שער`, q.cover);
    const headImg = addImg(`${dir}/תמונת הכותרת`, q.heading?.image);
    quizPaths[q.id] = { cover, headingImage: headImg };
    const rs = (q.riddleIds || []).map((id) => byId.get(id)).filter(Boolean);
    const inBundles = (bundles || []).filter((b) => (b.quizIds || []).includes(q.id)).map((b) => `"${b.title || 'ללא שם'}"`);
    const onPath = path.findIndex((x) => x.id === q.id);
    const info = lines([
      ['שם החידון', quizTitle(q)],
      ['רמה', levelLabel(q) || 'בלי רמה'],
      ['סוג', q.story ? 'סיפור (תמונות בזו אחר זו, בלי תשובות)' : ''],
      ['סדר החידות לשחקן', q.shuffle ? 'אקראי' : 'כפי שנקבע'],
      ['', q.locked ? 'חידון קבוע (נעול לשינויים)' : ''],
      ['במסלול של השחקן', onPath >= 0 ? `מקום ${onPath + 1}${pathPlaced ? '' : ' (עוד לא נקבע מסלול)'}` : 'לא מוצג'],
      ['במקבצים', inBundles.join(', ')],
      ['שאלת הקושי לשחקן', q.askRating === false ? 'כבויה' : 'פעילה'],
      ['"מאחורי החידות" בקישור לשליחה', q.showAbout ? 'מוצג' : 'לא מוצג'],
      ['כותרת', (q.heading?.text || '').trim()],
      ['מכתב לפני החידון (רישא)', letterName(q.opening)],
      ['מכתב אחרי החידון (סיפא)', letterName(q.closing)],
      ['קישור לשליחה', playUrl(q)],
      ['נוצר', [when(q.created), q.by].filter(Boolean).join(', ')],
      ['מזהה במסד', q.id],
    ]) + `\n\nהחידות (${rs.length}), לפי הסדר:\n` +
      rs.map((r, i) => `${pad(i + 1)}. ${riddleTitle(r)}`).join('\n') + '\n';
    add(`${dir}/על החידון.txt`, text(info));
    const names = namer();
    rs.forEach((r, i) => riddleFolder(`${dir}/${names(`${pad(i + 1)} ${safeName(riddleTitle(r))}`)}`, r));
  });

  // ---- letters ----
  progress('מכין את המכתבים…');
  const letterPaths = {};
  const letterNames = { live: namer(), archived: namer() };
  for (const l of [...(letters || [])].sort(oldestFirst)) {
    const where = l.archived ? 'מכתבים/ארכיון' : 'מכתבים';
    const dir = `${where}/${letterNames[l.archived ? 'archived' : 'live'](safeName(l.name))}`;
    letterPaths[l.id] = addImg(`${dir}/תמונה`, l.image);
    const usedIn = quizzesAsc.filter((q) => q.opening === l.id || q.closing === l.id)
      .map((q) => `"${quizTitle(q)}" (${q.opening === l.id ? 'רישא' : 'סיפא'})`);
    add(`${dir}/מכתב.txt`, text(lines([
      ['שם המכתב', l.name || ''],
      ['', l.archived ? 'בארכיון' : ''],
      ['מצורף לחידונים', usedIn.join(', ') || 'אף אחד'],
      ['טקסט הכפתור', l.linkText || ''],
      ['קישור הכפתור', l.linkUrl || ''],
      ['נוצר', [when(l.created), l.by].filter(Boolean).join(', ')],
      ['מזהה במסד', l.id],
    ]) + `\n\n---- המכתב ----\n${l.text || ''}\n`));
  }

  // ---- bundles and the player's path ----
  if (bundles && bundles.length) {
    add('מקבצים.txt', text([...bundles].sort(oldestFirst).map((b) => [
      `מקבץ: ${b.title || 'ללא שם'}`,
      b.serial ? 'סדרתי: כל חידון שמסיימים פותח את הבא' : 'כל החידונים פתוחים',
      `קישור: ${new URL(`index.html?s=${b.id}`, location.href).href}`,
      ...(b.quizIds || []).map((id, i) => `  ${i + 1}. ${quizTitleById(id)}`),
    ].join('\n')).join('\n\n') + '\n'));
  }
  add('מה השחקן רואה.txt', text(
    (pathPlaced ? 'החידונים במסלול של השחקן, לפי הסדר:\n' : 'עוד לא נקבע מסלול, אז השחקן רואה את כל החידונים, הקלים קודם:\n') +
    path.map((q, i) => `${i + 1}. ${quizTitle(q)}${levelLabel(q) ? ` (${levelLabel(q)})` : ''}`).join('\n') + '\n'));

  // ---- what players did and said ----
  progress('מכין את הסטטיסטיקה…');
  const STATS = 'מה השחקנים עשו';
  const riddleName = (id) => { const r = byId.get(id); return r ? riddleTitle(r) : '(חידה שנמחקה)'; };
  const levelName = (id) => LEVELS.find((L) => L.id === id)?.name || '';
  const quizOrBundle = (id) => (!id ? 'דף הפתיחה' : id.startsWith('s:')
    ? `מקבץ: ${(bundles || []).find((b) => b.id === id.slice(2))?.title || '(נמחק)'}` : quizTitleById(id));
  const yes = (v) => (v ? 'כן' : '');
  if (comments) {
    add(`${STATS}/מה כתבו השחקנים.csv`, text(csv([['מתי', 'חידון', 'חידה', 'מה נכתב', 'רמת קושי שסימנו', 'ענו נכון', 'נעזרו ברמז'],
      ...[...comments].sort(oldestFirst).map((c) => [when(c.created), quizTitleById(c.quiz), riddleName(c.riddle), c.text, levelName(c.level), yes(c.correct), yes(c.hint)])])));
  }
  if (ratings) {
    add(`${STATS}/דירוגי קושי.csv`, text(csv([['מתי', 'חידון', 'חידה', 'רמת קושי', 'ענו נכון', 'נעזרו ברמז'],
      ...[...ratings].sort(oldestFirst).map((r) => [when(r.created), quizTitleById(r.quiz), riddleName(r.riddle), levelName(r.level), yes(r.correct), yes(r.hint)])])));
  }
  if (visits) {
    add(`${STATS}/כניסות.csv`, text(csv([['יום', 'דף', 'מבקר (מזהה אקראי)', 'שלנו (אורי או כרמית)', 'נשלח לבד', 'התחילו', 'סיימו'],
      ...[...visits].sort((a, b) => String(a.day).localeCompare(String(b.day)))
        .map((v) => [v.day, quizOrBundle(v.quiz), v.visitor, yes(v.own), yes(v.solo), yes(v.started), yes(v.finished)])])));
  }

  // ---- "גבר גבר" ----
  const geverPaths = {};
  if (gever && gever.length) {
    const STATUS = { new: 'ממתינה', working: 'בעבודה', done: 'בוצעה', question: 'קלוד שאל שאלה' };
    const list = [...gever].sort(oldestFirst);
    const out = list.map((g, i) => {
      const shot = addImg(`גבר גבר/צילום מסך ${pad(i + 1)}`, g.image);
      geverPaths[g.id] = shot;
      return [
        `==== בקשה ${i + 1} (${when(g.created)}, ${g.by || ''}) ====`,
        g.followUp ? `המשך לבקשה ${list.findIndex((x) => x.id === g.followUp) + 1}` : '',
        `מצב: ${STATUS[g.status] || g.status || ''}`,
        shot ? `צילום מסך: ${shot.split('/').pop()}` : '',
        '', g.text || '',
        g.reply ? `\n---- תשובת קלוד (${when(g.replied)}) ----\n${g.reply}` : '',
      ].filter((x, j) => x !== '' || j === 4).join('\n');
    });
    add('גבר גבר/הבקשות והתשובות.txt', text(out.join('\n\n') + '\n'));
  }

  // ---- all the data as it is, for restoring ----
  progress('מכין את קובץ הנתונים המלא…');
  const withPaths = (docs, fix) => (docs || []).map((d) => fix(plain(d)));
  const data = {
    madeAt: now.toISOString(),
    note: 'כל הנתונים כפי שהם במסד. במקום כל תמונה מופיע הנתיב שלה בתוך הגיבוי.',
    riddles: withPaths(riddles, (r) => ({ ...r, image: riddlePaths[r.id]?.image || r.image || '',
      answerImage: riddlePaths[r.id]?.answerImage || r.answerImage || '' })),
    quizzes: withPaths(quizzes, (q) => ({ ...q, cover: quizPaths[q.id]?.cover || '',
      ...(q.heading ? { heading: { ...q.heading, image: quizPaths[q.id]?.headingImage || '' } } : {}) })),
    letters: withPaths(letters, (l) => ({ ...l, image: letterPaths[l.id] || '' })),
    bundles: withPaths(bundles, (b) => b),
    categories: withPaths(categories, (c) => c),
    gever: withPaths(gever, (g) => ({ ...g, image: geverPaths[g.id] || '' })),
    ratings: withPaths(ratings, (r) => r),
    comments: withPaths(comments, (c) => c),
    visits: withPaths(visits, (v) => v),
  };
  // Paths inside the JSON are relative to the backup's top folder.
  add('נתונים מלאים (לשחזור)/data.json', enc.encode(JSON.stringify(data, null, 1)));

  const counts = { quizzes: quizzes.length, riddles: riddles.length, letters: (letters || []).length, bundles: (bundles || []).length };
  add('קרא אותי.txt', text(`גיבוי מלא של חידות כרמית, ${when(now)}

${counts.quizzes} חידונים, ${counts.riddles} חידות במאגר, ${counts.letters} מכתבים, ${counts.bundles} מקבצים.

מה יש כאן:

חידונים/
  תיקייה לכל חידון, לפי סדר היצירה. בכל אחת "על החידון.txt" (שם, רמה, הגדרות, קישור לשליחה, ורשימת
  החידות), השער אם יש, ותיקייה לכל חידה לפי הסדר בחידון: תמונת החידה, תמונת התשובה אם התשובה בתמונה,
  ו"על החידה.txt" עם התשובה, התשובות הנוספות, השאלה והרמז.

מאגר החידות לפי קטגוריות/
  כל החידות שנוצרו אי פעם, גם אלה שלא נמצאות באף חידון, בתיקייה לכל קטגוריה. חידה שנמצאת בחידון
  מופיעה גם כאן וגם בתיקיית החידון.

מכתבים/
  תיקייה לכל מכתב: הטקסט, הכפתור והתמונה. מכתבים שבארכיון נמצאים ב"מכתבים/ארכיון".

מקבצים.txt, מה השחקן רואה.txt
  אילו חידונים בכל מקבץ ובמסלול של השחקן, לפי הסדר.

מה השחקנים עשו/
  מה השחקנים כתבו, איך דירגו את הקושי, ומתי נכנסו. קבצי CSV שנפתחים באקסל או בגוגל שיטס.

גבר גבר/
  כל הבקשות לקלוד והתשובות שלו, עם צילומי המסך.

נתונים מלאים (לשחזור)/data.json
  כל המידע בדיוק כפי שהוא במסד הנתונים, בשביל מחשב: אם יום אחד צריך לשחזר את האפליקציה, זה הקובץ.
`));

  progress('אורז את הקובץ…');
  return { blob: makeZip(files, now), filename: `${ROOT.replace(/ /g, '-')}.zip`, counts };
}
