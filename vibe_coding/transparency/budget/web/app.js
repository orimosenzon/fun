// לאן הולך הכסף: עוגת התקציב של המועצה. לחיצה על פלח הופכת אותו לעוגה משלו,
// ומתחת לכל עוגה גרף של אותו פלח לאורך השנים.
// השוואה: בחוץ השנה המוצגת, בפנים שנת ההשוואה (עוגה בתוך עוגה), אותם פלחים ואותם צבעים,
// ופאנל "מה השתנה". השנים מחוברות לפי קוד הכרטיס, כי המבנה (אגפים ומחלקות) משתנה.
// הנתונים נבנים מספרי התקציב ב-tools/build_years.py:
//   data/years.json         השנים והספר של כל אחת (הצעה שעוד לא אושרה מסומנת proposal)
//   data/budget_<שנה>.json  העץ של שנה אחת
//   data/series.json        כל צומת לאורך השנים, לפי מפתח קבוע
//   data/cpi.json           מדד המחירים לצרכן, לסכומים ריאליים
//   data/population.json    מספר התושבים, לסכומים לתושב

const MAX_SLICES = 8;          // עד 8 פלחים; מעבר לזה 7 הגדולים ו"עוד"
const DUR = 420;
const WATER = 'מים וביוב';     // נכנס לתקציב רק ב-2016–2025, ולכן לא נספר באחוזים

// תיקוני כתיב בשמות כפי שהופיעו בספר
const RENAME = {
  'ספריות ערוניות': 'ספריות עירוניות',
  'פיקוח וטירנרי': 'פיקוח וטרינרי',
  'שרותים חקלאים': 'שירותים חקלאיים',
  'מינהל שרותים חקלאיים': 'שירותים חקלאיים',
  'שרותים דתיים יהודיים': 'שירותים דתיים',
  'שרות משפטי': 'שירות משפטי',
  'שרות פסיכולוגי חינוכי': 'שירות פסיכולוגי חינוכי (שפ"ח)',
  'תרבות,אומנות וספורט': 'תרבות, אמנות וספורט',
  'תרבות, אומנות וספורט': 'תרבות, אמנות וספורט',
  'תרבות ואומנות': 'תרבות ואמנות',
  'קליטת עליה': 'קליטת עלייה',
  'בלתי רגילים': 'פנסיה, הנחות בארנונה ובלתי צפוי',
  'תקבולים כלליים': 'ארנונה ומענקים כלליים',
  "הוצ' מיוחדות ובלתי נצפות מראש": 'הוצאות בלתי צפויות',
  'הנחות ממיסים לפי חוק או תקנות': 'הנחות בארנונה לפי חוק',
  'מינהל שפ"ע': 'מינהל שפ"ע (שיפור פני העיר)',
  "מינהל שפ''ע": 'מינהל שפ"ע (שיפור פני העיר)',
  'שירותים מוניציפאליים - שפע': 'שירותים מוניציפאליים (שפ"ע)',
  'איכות הסביבה - שפע': 'איכות הסביבה (שפ"ע)',
  "מל''ח": 'מל"ח',
  'כבוי אש': 'כיבוי אש',
  'כבויאש': 'כיבוי אש',
  'יעור עירוני': 'ייעור עירוני',
  'בטחון': 'ביטחון',
  'חגיגות וארועים': 'חגיגות ואירועים',
  'חגיגות וארועים בישוב': 'חגיגות ואירועים ביישוב',
  'שרותים למפגר': 'שירותים לאנשים עם מוגבלות שכלית',
  'שרותי תקון': 'שירותי תיקון',
  'שרותי שיקום': 'שירותי שיקום',
  'שרותים לזקן': 'שירותים לזקן',
  'שרותים לילד ולנוער': 'שירותים לילד ולנוער',
};
// הסברים קצרים רק היכן שהשם לבדו לא מספיק
const EXPLAIN = {
  'הנחות ממיסים לפי חוק או תקנות': 'הנחות בארנונה שהחוק מחייב (אזרחים ותיקים, נכות, מצב כלכלי ועוד). בספר הן נרשמות פעמיים: כהכנסה מארנונה וכהוצאה, ולכן הן מופיעות בשני צדי התקציב.',
  'תקבולים כלליים': 'הכסף שאינו צבוע לשירות מסוים: בעיקר ארנונה, ומענקים כלליים ממשרד הפנים.',
  'פרעון מלוות': 'החזר הלוואות שהמועצה לקחה בעבר.',
  'מים וביוב': 'מ-2016 עד 2025 קניית המים, הטיפול בביוב והגבייה מהתושבים עברו בתקציב המועצה. ב-2026 עברו המים לתאגיד מים, ונשארו כאן רק סעיפים קטנים.',
};

// גשרים בין שני התקציבים: כרטיסים בתקציב הרגיל שבהם נכנס כסף מקרנות הרשות (הכסף של התב"רים)
const BRIDGES = {
  '1233100810': 'מקרנות הפיתוח מותר להעביר לתקציב הרגיל את מה שמכסה את הוצאות התכנון וההנדסה, ועוד 15% תקורה. זה הכרטיס שבו הכסף הזה נכנס.',
  '1233500810': 'החזר של הלוואות שנלקחו לפרויקטי פיתוח (תב"רים). ההחזר נרשם בתקציב הרגיל, והכסף לכיסוי שלו מגיע מקרנות הרשות.',
  '1191100910': 'העברה מקרן שאינה צבועה למטרה מסוימת אל התקציב הרגיל, כדי לאזן אותו.',
};
const $ = (s) => document.querySelector(s);
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* מצב פרטי */ } },
};
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

// ---------- מצב ----------
// כל מה שרואים על המסך נשמר ב-state, וכל state נכתב לכתובת (#y=2026&s=e&p=...&b=2025)
// unit: nis (שקלים של כל שנה), real (במחירי שנת המדד), cap (במחירי שנת המדד, לתושב), pct (אחוז מהתקציב)
// base: שנת ההשוואה, או 'upd' = העמודה "שנה קודמת" באותו ספר (התקציב המעודכן שלה)
const state = { year: null, side: 'expense', item: null, view: 'one', unit: 'nis', base: null, ring: true };
let years = [], series = { years: [], nodes: {} }, books = {}, trees = {}, current, grand, cpi = null, pop = null;
const COLORS = ['--s1', '--s2', '--s3', '--s4', '--s5', '--s6', '--s7', '--s8'];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const colorOf = (d, i) => (d.kind === 'more' ? css('--other') : css(COLORS[i % COLORS.length]));
const metaOf = (y) => years.find((m) => m.year === y);
const yearMeta = () => metaOf(state.year);
const isProp = (y = state.year) => !!(metaOf(y) && metaOf(y).proposal);
const sideWord = () => (state.side === 'expense' ? 'ההוצאות' : 'ההכנסות');
const yearName = (y) => (isProp(y) ? `הצעת ${y}` : String(y));

// ---------- בסיס ההשוואה ----------
const baseYear = () => (state.base === 'upd' ? state.year - 1 : state.base);
function baseLabel() {
  if (state.base === 'upd') return (yearMeta().prev_label || `עדכון ${state.year - 1}`) + ' (מהספר הזה)';
  return isProp(state.base) ? `הצעת ${state.base}` : `תקציב ${state.base}`;
}
function baseShort() {
  if (state.base === 'upd') return yearMeta().prev_label || `עדכון ${state.year - 1}`;
  return String(state.base);
}
function defaultBase(y) {
  if (metaOf(y - 1)) return y - 1;
  return 'upd';
}
// בסיס בלי עמודת שנה קודמת (2017 נגזרה מהספר של 2018)
const hasUpd = (y) => metaOf(y) && !metaOf(y).derived_from;

// ---------- יחידות ----------
const REF = 2026;   // השנה שבמחיריה מוצגים סכומים ריאליים (המדד האחרון שפורסם)
function cpiOf(y) {
  if (!cpi) return 1;
  if (cpi.annual[y]) return cpi.annual[y];
  const last = Math.max(...Object.keys(cpi.annual).map(Number));
  return cpi.annual[last] * (1 + (cpi.pi2027 || 0) / 100) ** (y - last);   // שנה בלי מדד: לפי התחזית
}
const popOf = (y) => (pop && pop.years[y] ? pop.years[y].n : null);
// ערך בשקלים של שנה y ← ביחידה הנוכחית (באחוזים: נשאר בשקלים, האחוז מחושב בנפרד)
function conv(v, y, unit = state.unit) {
  if (v == null) return null;
  if (unit === 'real' || unit === 'cap') {
    const r = v * cpiOf(REF) / cpiOf(y);
    if (unit === 'real') return r;
    const p = popOf(y);
    return p ? r / p : null;
  }
  return v;
}
const nf = new Intl.NumberFormat('he-IL');
function moneyRaw(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return `${(v / 1e6).toLocaleString('he-IL', { maximumFractionDigits: 1 })} מיליון ₪`;
  if (a >= 1e3) return `${Math.round(v / 1e3).toLocaleString('he-IL')} אלף ₪`;
  return `${nf.format(Math.round(v))} ₪`;
}
// סכום של שנה y, ביחידה הנוכחית
function amt(v, y = state.year) {
  if (state.unit === 'cap') {
    const c = conv(v, y);
    if (c == null) return moneyRaw(v);
    return `${Math.abs(c) < 10 ? c.toLocaleString('he-IL', { maximumFractionDigits: 1 }) : nf.format(Math.round(c))} ₪ לתושב`;
  }
  return moneyRaw(conv(v, y));
}
const money = (v) => amt(v, state.year);
const moneyFull = (v) => `${nf.format(Math.round(v))} ₪`;
const LRM = '\u200E';
function signedAmt(d) {   // d כבר ביחידה הנוכחית
  const s = d ? LRM + (d > 0 ? '+' : '−') : '';
  if (state.unit === 'cap') return `${s}${Math.abs(d) < 10 ? Math.abs(d).toLocaleString('he-IL', { maximumFractionDigits: 1 }) : nf.format(Math.round(Math.abs(d)))} ₪ לתושב`;
  return s + moneyRaw(Math.abs(d));
}
function unitNote() {
  if (state.unit === 'real') return `במחירי ${REF} (לפי מדד המחירים לצרכן)`;
  if (state.unit === 'cap') return `לתושב, במחירי ${REF}`;
  return '';
}
function pctNum(p) {
  if (p === 0) return '0%';
  if (Math.abs(p) < 0.1) return 'פחות מ-0.1%';
  return `${p.toLocaleString('he-IL', { maximumFractionDigits: Math.abs(p) < 10 ? 1 : 0 })}%`;
}
const pct = (part, whole) => pctNum(whole ? (part / whole) * 100 : 0);
// שינוי בין שנת ההשוואה לשנה המוצגת, אחרי המרה ליחידה (ריאלי / לתושב)
function change(cur, base) {
  if (base == null) return null;
  const c = conv(cur, state.year), b = conv(base, baseYear());
  if (!b && !c) return null;
  if (!b) return { text: 'סעיף חדש', cls: 'up' };
  if (!c) return { text: `לא קיים ב-${yearName(state.year)}`, cls: 'down' };
  const d = ((c - b) / b) * 100;
  if (Math.abs(d) < 0.5) return { text: 'ללא שינוי', cls: '' };
  const s = `${Math.abs(d).toLocaleString('he-IL', { maximumFractionDigits: Math.abs(d) < 10 ? 1 : 0 })}%`;
  return d > 0 ? { text: `▲ ${s}`, cls: 'up' } : { text: `▼ ${s}`, cls: 'down' };
}
const diffAmt = (n) => conv(n.value, state.year) - conv(n.base, baseYear());
const nameOf = (n) => RENAME[n] || n;
const vis = (n) => n.value > 0 || n.base > 0;   // יש בו כסף באחת משתי העוגות

function pathOf(n) { const p = []; while (n) { p.unshift(n); n = n.parent; } return p; }
function arnona() { const v = +$('#arnona').value; return v > 0 ? v : 0; }
function myShare(v) { const a = arnona(); return a && state.side === 'expense' ? (v / grand) * a : 0; }

// ---------- בניית העץ ----------
// side: 'expense' או 'income'. בספר הוצאה חיובית (ח) והכנסה שלילית (ז).
// base: הספר של שנת ההשוואה (או null ל-'upd'). כל כרטיס מקבל את הסכום שלו שם לפי הקוד.
// כרטיס של שנת ההשוואה שאין לו המשך מוצג כ"כרטיס שנסגר", במחלקה שבה נמצא היום אותו סמל סעיף.
function buildTree(data, side, base) {
  const sign = side === 'expense' ? 1 : -1;
  const s = side[0];
  const baseVal = new Map();
  const baseItems = [];
  if (base) {
    for (const d of base.domains) for (const dp of d.depts) for (const it of dp.items) {
      if (it.section !== side) continue;
      const v = sign * it.p;
      if (v > 0) { baseVal.set(it.code, (baseVal.get(it.code) || 0) + v); baseItems.push({ it, d, dp, v }); }
    }
  }
  const root = { name: `תקציב ${data.year}`, kind: 'root', sk: s, children: [] };
  const seen = new Set();
  const depts = [];
  for (const d of data.domains) {
    const dom = { name: nameOf(d.name), raw: d.name, kind: 'domain', sk: `${s}|D|${d.key}`, page: d.page, children: [] };
    for (const dp of d.depts) {
      const dept = { name: nameOf(dp.name), raw: dp.name, kind: 'dept', sk: `${s}|P|${dp.key}`, page: dp.page, children: [], dom };
      for (const it of dp.items) {
        if (it.section !== side) continue;
        const v = Math.max(sign * it.p, 0);
        const b = base ? baseVal.get(it.code) || 0 : Math.max(sign * it.b_prev, 0);
        seen.add(it.code);
        if (v <= 0 && b <= 0) continue;
        dept.children.push({
          name: nameOf(it.name) || it.code, kind: 'item', item: it, page: it.page || dp.page, sk: `${s}|I|${it.code}`,
          value: v, base: b, forecast: sign * it.f_prev, upd: Math.max(sign * it.b_prev, 0),
        });
      }
      depts.push(dept);
      dom.children.push(dept);
    }
    root.children.push(dom);
  }
  if (base) {
    // סמל סעיף (6, 5, 4 ואז 3 הספרות הראשונות) ← המחלקה שבה רוב הכסף עם הסמל הזה
    const where = new Map();
    for (const n of [6, 5, 4, 3]) {
      const votes = new Map();
      for (const dept of depts) for (const c of dept.children) {
        const k = `${n}|${c.item.code.slice(0, n)}`;
        if (!votes.has(k)) votes.set(k, new Map());
        const m = votes.get(k); m.set(dept, (m.get(dept) || 0) + Math.max(c.value, c.base, 1));
      }
      for (const [k, m] of votes) where.set(k, [...m.entries()].sort((a, b) => b[1] - a[1])[0][0]);
    }
    let orphan = null;
    for (const { it, d, dp, v } of baseItems) {
      if (seen.has(it.code)) continue;
      let dept = null;
      for (const n of [6, 5, 4, 3]) { dept = where.get(`${n}|${it.code.slice(0, n)}`); if (dept) break; }
      if (!dept) dept = depts.find((x) => x.sk === `${s}|P|${dp.key}`);
      if (!dept) {
        if (!orphan) {
          const dom = { name: `סעיפים שלא קיימים ב-${data.year}`, kind: 'domain', sk: `${s}|D|~orphan`, children: [] };
          orphan = { name: dom.name, kind: 'dept', sk: `${s}|P|~orphan`, children: [], dom };
          dom.children.push(orphan); root.children.push(dom);
        }
        dept = orphan;
      }
      dept.children.push({
        name: nameOf(it.name) || it.code, kind: 'item', item: { ...it, ghost: true }, page: null,
        sk: `${s}|I|${it.code}`, value: 0, base: v, forecast: 0, upd: 0,
      });
    }
  }
  // סכומים מלמטה למעלה, ומיון מהגדול לקטן
  (function sum(n) {
    if (!n.children) return;
    n.children.forEach(sum);
    n.children = n.children.filter(vis);
    n.children.sort((a, b) => b.value - a.value || b.base - a.base);
    n.value = d3.sum(n.children, (c) => c.value);
    n.base = d3.sum(n.children, (c) => c.base);
    n.upd = d3.sum(n.children, (c) => c.upd || 0);
    n.salary = d3.sum(n.children, (c) => c.salary ?? (c.item && c.item.kind === 'שכר' ? c.value : 0));
    n.jobs = d3.sum(n.children, (c) => c.jobs ?? (c.item && c.item.kind === 'שכר' ? c.item.jobs || 0 : 0));
  })(root);
  // תחום עם מחלקה אחת (או מחלקה עם שם זהה): מדלגים על הרמה הכפולה
  (function flatten(n) {
    if (!n.children) return;
    if (n.kind !== 'root' && n.children.length === 1 && n.children[0].children) {
      const only = n.children[0];
      n.children = only.children;
      n.page = n.page || only.page;
    }
    n.children.forEach((c) => { c.parent = n; flatten(c); });
  })(root);
  return root;
}

// ילדים להצגה: עד MAX_SLICES, ואם יש יותר: 7 הגדולים ופלח "עוד".
// הגדולים לפי הגדול מבין שתי השנים, כדי שסעיף שנעלם לא ייבלע ב"עוד".
function slicesOf(node) {
  if (node._slices) return node._slices;
  const big = (c) => Math.max(c.value, ringOn() ? c.base : 0);
  const kids = node.children.filter((c) => big(c) > 0).sort((a, b) => big(b) - big(a));
  if (kids.length <= MAX_SLICES) return (node._slices = kids);
  const top = kids.slice(0, MAX_SLICES - 1);
  const rest = kids.slice(MAX_SLICES - 1);
  const more = {
    name: `עוד ${rest.length} סעיפים קטנים`, kind: 'more', children: rest, parent: node,
    value: d3.sum(rest, (c) => c.value), base: d3.sum(rest, (c) => c.base),
  };
  return (node._slices = [...top, more]);
}

// ---------- סדרות לאורך השנים ----------
function seriesOf(node) {
  if (node.kind === 'more') {
    // באחוזים המכנה בלי מים וביוב, אז גם פלח "עוד" בלעדיהם
    const kids = state.unit === 'pct' ? node.children.filter((c) => !c.sk || !c.sk.endsWith(`|D|${WATER}`)) : node.children;
    const parts = kids.map(seriesOf);
    const sumAt = (k) => series.years.map((_, i) => {
      const xs = parts.map((p) => p[k][i]).filter((x) => x != null);
      return xs.length ? d3.sum(xs) : null;
    });
    return { v: sumAt('v'), f: sumAt('f') };
  }
  const e = series.nodes[node.sk] || {};
  return { v: e.v || series.years.map(() => null), f: e.f || series.years.map(() => null) };
}
// מכנה לאחוזים: כל התקציב בלי מים וביוב (ראו WATER)
function denom() {
  const s = state.side[0];
  const tot = series.nodes[s].v;
  const w = (series.nodes[`${s}|D|${WATER}`] || {}).v || [];
  return tot.map((t, i) => (t || 0) - (w[i] || 0));
}

// ---------- העוגה ----------
// עוגה אחת: טבעת 120–210. עוגה בתוך עוגה: השנה המוצגת בטבעת 170–210, שנת ההשוואה בטבעת 124–162.
const W = 460, R = 210, R0 = 120, RO_IN = 170, RI_OUT = 162, RI_IN = 124;
const svg = d3.select('#pie').attr('viewBox', `${-W / 2} ${-W / 2} ${W} ${W}`);
// פסים אלכסוניים מעל הטבעת של הצעה שעוד לא אושרה
const defs = svg.append('defs');
defs.append('pattern').attr('id', 'hatch').attr('patternUnits', 'userSpaceOnUse').attr('width', 7).attr('height', 7)
  .attr('patternTransform', 'rotate(45)')
  .append('rect').attr('width', 2.2).attr('height', 7).attr('class', 'hatch-line');
const gBase = svg.append('g').attr('class', 'base-ring');
const gSlices = svg.append('g');
const gHatch = svg.append('g').attr('class', 'hatch').attr('pointer-events', 'none');
const gLabels = svg.append('g');
const gBaseLabels = svg.append('g');
const gCenter = svg.append('g').attr('class', 'center');
const gTags = svg.append('g').attr('class', 'ring-tags');
const gHint = svg.append('g').attr('class', 'hint');
const ringOn = () => state.ring && state.base != null;
const arc = d3.arc().innerRadius(() => (ringOn() ? RO_IN : R0)).outerRadius(R).cornerRadius(4).padAngle(0.008);
const baseArc = d3.arc().innerRadius(RI_IN).outerRadius(RI_OUT).cornerRadius(3).padAngle(0.008);
const pieLayout = d3.pie().value((d) => d.value).sort(null);
const tip = $('#tooltip');
let arcsNow = [];

function layout(node) {
  const sl = slicesOf(node);
  return pieLayout(sl).map((a, i) => ({ ...a, color: colorOf(a.data, i), key: a.data.name + '|' + i }));
}

function arcTween(from, to) {
  // רק הזוויות: ב-datum יש גם את הצומת עם הפניה להורה, ו-d3.interpolate היה נכנס אליו לעומק
  const pick = (a) => ({ startAngle: a.startAngle, endAngle: a.endAngle, padAngle: a.padAngle ?? 0.008 });
  const i = d3.interpolate(pick(from), pick(to));
  return (t) => arc(i(t));
}

function textColorFor(hex) {
  const c = d3.rgb(hex);
  const lum = (0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b) / 255;
  return lum > 0.6 ? '#0b0b0b' : '#ffffff';
}

function drawLabels(arcs) {
  const lab = gLabels.selectAll('text').data(arcs.filter((a) => a.endAngle - a.startAngle > 0.32), (a) => a.key);
  lab.exit().remove();
  lab.enter().append('text').attr('class', 'pct').attr('text-anchor', 'middle').attr('dy', '0.35em')
    .merge(lab)
    .attr('transform', (a) => `translate(${arc.centroid(a)})`)
    .attr('fill', (a) => textColorFor(a.color))
    .text((a) => pct(a.data.value, current.value))
    .attr('opacity', 0).transition().duration(200).attr('opacity', 1);
}
function drawHatch(arcs) {
  gHatch.selectAll('*').remove();
  if (!isProp()) return;
  gHatch.selectAll('path').data(arcs).join('path').attr('d', arc).attr('fill', 'url(#hatch)');
}

// הטבעת הפנימית: אותם פלחים ואותם צבעים, בגודל שהיה להם בשנת ההשוואה
function drawBase(node, arcs, fade) {
  gBase.selectAll('*').remove(); gBaseLabels.selectAll('*').remove();
  gBase.interrupt().attr('opacity', 1); gBaseLabels.interrupt().attr('opacity', 1);
  drawTags(fade);
  if (!ringOn()) return;
  const tot = node.base;
  if (!tot) {
    gBase.append('circle').attr('r', (RI_IN + RI_OUT) / 2).attr('class', 'base-empty');
    return;
  }
  const b = d3.pie().value((d) => d.base).sort(null)(arcs.map((a) => a.data))
    .map((p, i) => ({ ...p, color: arcs[i].color, src: arcs[i] }));
  gBase.selectAll('path').data(b).join('path').attr('class', 'slice-base').attr('fill', (a) => a.color).attr('d', baseArc)
    .on('click', (ev, a) => select(a.data))
    .on('mousemove', (ev, a) => showTip(ev, a.src))
    .on('mouseleave', () => { tip.hidden = true; hot(null); });
  gBaseLabels.selectAll('text').data(b.filter((a) => a.endAngle - a.startAngle > 0.4)).join('text')
    .attr('class', 'pct pct-base').attr('text-anchor', 'middle').attr('dy', '0.35em')
    .attr('transform', (a) => `translate(${baseArc.centroid(a)})`).attr('fill', (a) => textColorFor(a.color))
    .text((a) => pct(a.data.base, tot));
  if (fade) {
    gBase.attr('opacity', 0).transition().duration(DUR).attr('opacity', 1);
    gBaseLabels.attr('opacity', 0).transition().delay(DUR).duration(200).attr('opacity', 1);
  }
}
function hideBase() {
  gBase.transition().duration(DUR * 0.6).attr('opacity', 0);
  gBaseLabels.attr('opacity', 0);
  gTags.attr('opacity', 0);
  gHatch.selectAll('*').remove();
}
// תגית עם השנה על כל טבעת, בראש העוגה
function drawTags(fade) {
  gTags.selectAll('*').remove();
  gTags.interrupt().attr('opacity', 1);
  if (!ringOn()) return;
  const tags = [{ t: isProp() ? `${state.year} · הצעה` : String(state.year), y: -(R + RO_IN) / 2, cls: isProp() ? 'outer prop' : 'outer' },
    { t: baseShort(), y: -(RI_OUT + RI_IN) / 2, cls: 'inner' }];
  for (const tg of tags) {
    const g = gTags.append('g').attr('class', `ring-tag ${tg.cls}`).attr('transform', `translate(0,${tg.y})`);
    const text = g.append('text').attr('text-anchor', 'middle').attr('dy', '0.36em').text(tg.t);
    const w = text.node().getComputedTextLength() + 16;
    g.insert('rect', 'text').attr('x', -w / 2).attr('y', -11).attr('width', w).attr('height', 22).attr('rx', 11);
  }
  if (fade) gTags.attr('opacity', 0).transition().delay(DUR * 0.6).duration(250).attr('opacity', 1);
}

function drawCenter(node) {
  gCenter.selectAll('*').remove();
  const up = node.kind !== 'root';
  gCenter.classed('up', up).on('click', up ? () => goUp() : null);
  gCenter.append('circle').attr('r', R0 - 4).attr('fill', 'transparent');
  const txt = (cls, y, t) => gCenter.append('text').attr('class', cls).attr('text-anchor', 'middle').attr('y', y).text(t);
  const name = node.kind === 'root' ? `כל ${sideWord()}` : node.kind === 'more' ? `הקטנים של ${node.parent.name}` : node.name;
  let y = 42;
  if (ringOn()) {
    const lines = wrap(name, 18).slice(0, 2);
    lines.forEach((l, i) => txt('center-name', -52 - (lines.length - 1 - i) * 17, l));
    txt('center-year outer', -28, isProp() ? `הצעת ${state.year} · בחוץ` : `${state.year} · הטבעת החיצונית`);
    txt('center-total', 0, money(node.value));
    txt('center-year inner', 26, `${baseShort()} · הטבעת הפנימית`);
    const ch = change(node.value, node.base);
    const t = txt('center-base', 46, amt(node.base, baseYear()));
    if (ch) t.append('tspan').attr('class', `chg ${ch.cls}`).text(`  ${ch.text}`);
    y = 70;
  } else {
    const lines = wrap(node.kind === 'root' ? `${name} ${state.year}` : name, 16);
    lines.forEach((l, i) => txt('center-name', -22 - (lines.length - 1 - i) * 18, l));
    txt('center-total', 12, money(node.value));
    if (isProp()) { txt('center-prop', 32, 'הצעה, טרם אושרה'); y = 54; }
  }
  gCenter.append('text').attr('class', up ? 'center-back' : 'center-hint').attr('text-anchor', 'middle').attr('y', y)
    .text(up ? 'לחצו כאן לחזרה ↩' : 'לחצו על פלח לפירוט 👆');
}
function wrap(s, n) {
  const words = s.split(' '); const out = [''];
  for (const w of words) {
    if ((out[out.length - 1] + ' ' + w).trim().length > n && out[out.length - 1]) out.push(w);
    else out[out.length - 1] = (out[out.length - 1] + ' ' + w).trim();
  }
  return out.slice(0, 3);
}

function bindSlices(sel) {
  // הכיוון החוצה מהמרכז, לאנימציית הרמז
  sel.each(function (a) {
    const m = (a.startAngle + a.endAngle) / 2;
    this.style.setProperty('--dx', `${(Math.sin(m) * 7).toFixed(1)}px`);
    this.style.setProperty('--dy', `${(-Math.cos(m) * 7).toFixed(1)}px`);
  });
  sel.on('click', (ev, a) => select(a.data))
    .on('mousemove', (ev, a) => showTip(ev, a))
    .on('mouseleave', () => { tip.hidden = true; hot(null); });
}

function placeTip(t, ev, box) {
  t.hidden = false;
  let x = ev.clientX - box.left + 14; const y = ev.clientY - box.top + 14;
  if (x + t.offsetWidth > box.width) x = ev.clientX - box.left - t.offsetWidth - 14;
  t.style.left = `${Math.max(0, x)}px`; t.style.top = `${y}px`;
}

// טבלת השוואה קטנה: שורה לכל שנה, ושורת שינוי
function cmpTable(d, whole) {
  const ch = change(d.value, d.base);
  const share = (v, t) => (t ? `<span class="muted">${pct(v, t)} מה${whole && whole.kind !== 'root' ? 'פלח' : 'תקציב'}</span>` : '');
  const dd = diffAmt(d);
  return `<table class="cmp">
    <tr><td>${esc(yearName(state.year))}</td><td>${money(d.value)}</td><td>${share(d.value, whole && whole.value)}</td></tr>
    <tr><td>${esc(baseShort())}</td><td>${amt(d.base, baseYear())}</td><td>${share(d.base, whole && whole.base)}</td></tr>
    <tr class="chgrow"><td>שינוי</td><td class="chg ${dd > 0 ? 'up' : dd < 0 ? 'down' : ''}">${signedAmt(dd)}</td><td>${ch && d.base && d.value ? `<span class="chg ${ch.cls}">${ch.text.replace('▲ ', 'עלייה של ').replace('▼ ', 'ירידה של ')}</span>` : ch ? esc(ch.text) : ''}</td></tr>
  </table>`;
}
// משפט אחד במילים: כמה השתנה, ומה הכי גדל והכי קטן
function summary(node, kids) {
  const b = conv(node.base, baseYear()), f = conv(node.value, state.year), d = f - b;
  const un = unitNote();
  if (!b) return `<p class="summary">ב${esc(baseLabel())} לא היה כאן כסף.</p>`;
  const what = node.kind === 'root' ? sideWord() : `"${esc(node.name)}"`;
  const p = pctNum((Math.abs(d) / b) * 100);
  const yn = isProp() ? `בהצעה ל-${state.year}` : `ב-${state.year}`;
  let t = !f ? `${what} לא קיימות ${yn} (ב${esc(baseLabel())}: ${amt(node.base, baseYear())}).`
    : `${yn} ${what} ${Math.abs(d) < 0.005 * b ? 'נשארות כמעט כמו' : d > 0 ? `גדלות ב-<b>${signedAmt(d).replace(/^\u200E\+/, '')}</b> (${p}) לעומת` : `קטנות ב-<b>${signedAmt(d).replace(/^\u200E−/, '')}</b> (${p}) לעומת`} ${esc(baseLabel())}${un ? `, ${un}` : ''}.`;
  if (node.kind !== 'root') t = t.replace('גדלות', 'גדל').replace('קטנות', 'קטן').replace('נשארות', 'נשאר').replace('לא קיימות', 'לא קיים');
  const diffs = kids.map((c) => ({ c, d: diffAmt(c) }));
  const up = diffs.filter((x) => x.d > 0).sort((a, b2) => b2.d - a.d).slice(0, 3);
  const dn = diffs.filter((x) => x.d < 0).sort((a, b2) => a.d - b2.d).slice(0, 3);
  const fmt = (xs) => xs.map((x) => `${esc(x.c.name)} (${signedAmt(x.d)})`).join(', ');
  if (up.length) t += ` הכי גדלו: ${fmt(up)}.`;
  if (dn.length) t += ` הכי קטנו: ${fmt(dn)}.`;
  return `<p class="summary">${t}</p>`;
}

function showTip(ev, a) {
  const d = a.data;
  const inside = d.kind === 'more' ? `<span class="muted">ביחד: ${esc(d.children.map((c) => c.name).join(', '))}</span><br>` : '';
  const mine = myShare(d.value);
  const body = state.base != null ? cmpTable(d, current)
    : `${money(d.value)}<br><span class="muted">${pct(d.value, current.value)} מ${esc(current.kind === 'root' ? 'כל התקציב' : current.name)}</span>`;
  tip.innerHTML = `<b>${esc(d.name)}</b>${inside}${body}` +
    (mine ? `<span class="mine-share">מהארנונה שלכם: ${moneyFull(mine)}</span>` : '');
  placeTip(tip, ev, $('.pie-box').getBoundingClientRect());
  hot(d);
}

function hot(d) {
  gSlices.selectAll('path.slice').classed('dim', (a) => d && a.data !== d);
  gBase.selectAll('path.slice-base').classed('dim', (a) => d && a.data !== d);
  document.querySelectorAll('#list li, #diff-list li').forEach((li) => li.classList.toggle('hot', !!d && li._d === d));
  d3.selectAll('#chart .line').classed('dim', (s) => d && s.node !== d);
}

// רמז חד-פעמי: הפלח הגדול בולט ופועם ואצבע מקישה עליו, עד הלחיצה הראשונה (נזכר בדפדפן)
let hintPlanned = false;
function planHint() {
  if (hintPlanned || store.get('pieLearned')) return;
  hintPlanned = true;
  setTimeout(playHint, 1000);
}
function playHint() {
  if (store.get('pieLearned') || busy || !arcsNow.length) return;
  const big = arcsNow.reduce((a, b) => (b.endAngle - b.startAngle > a.endAngle - a.startAngle ? b : a));
  gSlices.selectAll('path.slice').filter((a) => a.key === big.key).classed('nudge', true);
  gLabels.selectAll('text').filter((a) => a.key === big.key).classed('hint-hide', true);
  const [x, y] = arc.centroid(big);
  gHint.append('text').attr('class', 'hint-hand').attr('text-anchor', 'middle').attr('x', x).attr('y', y + 30).text('👆');
  setTimeout(clearHint, 3 * 1300);
}
function clearHint() {
  gHint.selectAll('*').remove();
  gSlices.selectAll('path.nudge').classed('nudge', false);
  gLabels.selectAll('text.hint-hide').classed('hint-hide', false);
}
function learned() { store.set('pieLearned', '1'); clearHint(); }
function afterMove(node, arcs, fade) {
  arcsNow = arcs;
  planHint();
  drawCenter(node); drawBase(node, arcs, fade); drawSide(node, arcs); drawCrumbs(node); drawChart(); drawDiff(node, arcs);
  if (fade) setTimeout(() => current === node && drawHatch(arcs), DUR); else drawHatch(arcs);
  syncURL();
}

// ציור רגיל, בלי אנימציה
function render(node) {
  current = node;
  const arcs = layout(node);
  gSlices.selectAll('path:not(.slice)').remove();
  const p = gSlices.selectAll('path.slice').data(arcs, (a) => a.key);
  p.exit().remove();
  const all = p.enter().append('path').attr('class', 'slice').merge(p)
    .attr('fill', (a) => a.color).attr('d', arc).each(function (a) { this._cur = a; });
  bindSlices(all);
  drawLabels(arcs);
  afterMove(node, arcs, false);
}

// כניסה לפלח: הפלח מתרחב לכל העיגול, ואז הילדים שלו נפרשים מתוכו
function zoomIn(target) {
  const paths = gSlices.selectAll('path.slice');
  let hitIndex = -1;
  paths.each(function (a, i) { if (a.data === target) hitIndex = i; });
  gLabels.selectAll('text').remove();
  hideBase();
  tip.hidden = true;
  const t1 = paths.transition().duration(DUR).ease(d3.easeCubicInOut)
    .attrTween('d', function (a, i) {
      const to = i === hitIndex ? { ...a, startAngle: 0, endAngle: 2 * Math.PI, padAngle: 0 }
        : i < hitIndex ? { ...a, startAngle: 0, endAngle: 0 } : { ...a, startAngle: 2 * Math.PI, endAngle: 2 * Math.PI };
      return arcTween(this._cur, to);
    });
  const color = hitIndex >= 0 ? d3.select(paths.nodes()[hitIndex]).attr('fill') : css('--other');
  t1.end().catch(() => {}).then(() => {
    current = target;
    const arcs = layout(target);
    // רקע בצבע ההורה שנעלם בזמן שהילדים נפרשים
    const bg = gSlices.append('path').attr('fill', color).attr('d', arc({ startAngle: 0, endAngle: 2 * Math.PI, padAngle: 0 }));
    gSlices.selectAll('path.slice').remove();
    const ps = gSlices.selectAll('path.slice').data(arcs, (a) => a.key).enter().append('path').attr('class', 'slice')
      .attr('fill', (a) => a.color).each(function (a) { this._cur = a; });
    ps.transition().duration(DUR).ease(d3.easeCubicOut)
      .attrTween('d', (a) => arcTween({ ...a, startAngle: 0, endAngle: 0 }, a));
    bg.transition().duration(DUR).attr('opacity', 0).remove();
    bindSlices(ps);
    afterMove(target, arcs, true);
    setTimeout(() => drawLabels(arcs), DUR);
  });
}

// יציאה: הילדים מתקפלים, ואז ההורה חוזר כשהפלח שממנו באנו מתכווץ למקומו
function zoomOut(to) {
  const from = current;
  const child = pathOf(from).find((n) => n.parent === to) || from;
  gLabels.selectAll('text').remove();
  hideBase();
  tip.hidden = true;
  gSlices.selectAll('path.slice').transition().duration(DUR * 0.7).ease(d3.easeCubicIn)
    .attrTween('d', function (a) { return arcTween(this._cur, { ...a, startAngle: 0, endAngle: 0 }); })
    .end().catch(() => {}).then(() => {
      current = to;
      const arcs = layout(to);
      let hit = arcs.findIndex((a) => a.data === child);
      if (hit < 0) hit = arcs.findIndex((a) => a.data.kind === 'more' && (child.kind === 'more' || a.data.children.includes(child)));
      gSlices.selectAll('path.slice').remove();
      const ps = gSlices.selectAll('path.slice').data(arcs, (a) => a.key).enter().append('path').attr('class', 'slice')
        .attr('fill', (a) => a.color).each(function (a) { this._cur = a; });
      ps.transition().duration(DUR).ease(d3.easeCubicInOut).attrTween('d', (a, i) => {
        const start = i === hit ? { ...a, startAngle: 0, endAngle: 2 * Math.PI, padAngle: 0 }
          : i < hit ? { ...a, startAngle: 0, endAngle: 0 } : { ...a, startAngle: 2 * Math.PI, endAngle: 2 * Math.PI };
        return arcTween(hit < 0 ? { ...a, startAngle: 0, endAngle: 0 } : start, a);
      });
      bindSlices(ps);
      afterMove(to, arcs, true);
      setTimeout(() => drawLabels(arcs), DUR);
    });
}

let busy = false;
function select(d) {
  if (busy) return;
  learned();
  if (d.kind === 'item') { openItem(d); return; }
  busy = true; setTimeout(() => { busy = false; }, DUR * 2 + 50);
  zoomIn(d);
}
function goUp() { if (current.parent && !busy) goTo(current.parent); }
function goTo(n) {
  if (n === current) return;
  busy = true; setTimeout(() => { busy = false; }, DUR * 2 + 50);
  if (pathOf(current).includes(n)) zoomOut(n);
  else { render(n); busy = false; }
}

// ---------- הצד: כותרת ורשימה ----------
function sourceFor(page, y = state.year) {
  const m = metaOf(y);
  if (!m || !m.source) return '';
  const label = m.derived_from ? `בספר של ${m.derived_from}` : m.proposal ? 'בחוברת ההצעה' : 'בספר התקציב';
  return `<a href="${encodeURI(m.source)}${page ? `#page=${page}` : ''}" target="_blank" rel="noopener">${label}${page ? `, עמ' ${page}` : ''}</a>`;
}

function drawSide(node, arcs) {
  const info = $('#node-info');
  const isRoot = node.kind === 'root';
  const title = isRoot ? (state.side === 'expense' ? 'לאן הולך הכסף' : 'מאיפה בא הכסף')
    : node.kind === 'more' ? `הסעיפים הקטנים של ${node.parent.name}` : node.name;
  const explain = EXPLAIN[node.raw] || '';
  const facts = [];
  facts.push(`<span><b>${money(node.value)}</b> ${isProp() ? `בהצעה ל-${state.year}` : `ב-${state.year}`}</span>`);
  if (!isRoot) facts.push(`<span><b>${pct(node.value, grand)}</b> מכל ${sideWord()}</span>`);
  if (state.side === 'expense' && node.salary > 0) facts.push(`<span>שכר: <b>${pct(node.salary, node.value)}</b></span>`);
  if (state.side === 'expense' && node.jobs > 0) facts.push(`<span>משרות: <b>${node.jobs.toLocaleString('he-IL', { maximumFractionDigits: 1 })}</b></span>`);
  const mine = myShare(node.value);
  if (mine && !isRoot) facts.push(`<span class="mine-share">מהארנונה שלכם: <b>${moneyFull(mine)}</b></span>`);
  // כמה מהצומת הזה מגיע מקרנות הרשות (רק בצד ההכנסות)
  if (state.side === 'income') {
    let br = 0;
    (function walk(n) { if (n.item && BRIDGES[n.item.code]) br += n.value; (n.children || []).forEach(walk); })(node);
    if (br > 0) facts.push(`<span>מקרנות הרשות: <b>${money(br)}</b> <a href="tabar.html#funds">מה זה?</a></span>`);
  }
  const src = node.page ? ` · ${sourceFor(node.page)}` : '';
  const vis2 = node.children.filter((c) => c.value > 0);
  info.innerHTML = `<h2>${esc(title)}</h2>
    <p class="sub">${node.kind === 'more'
    ? `${node.children.length} סעיפים קטנים של ${esc(node.parent.name)}, שמוצגים כאן יחד כי כל אחד מהם קטן מכדי לקבל פלח משלו. אלה סעיפים נפרדים: לחצו על סעיף כדי לראות רק אותו.`
    : `${vis2.length} ${isRoot ? 'תחומים' : 'סעיפים'}`}${src}</p>
    ${explain ? `<p class="sub">${esc(explain)}</p>` : ''}
    ${state.base != null ? summary(node, node.children) : ''}
    <div class="facts">${facts.join('')}</div>`;

  const colorFor = new Map(arcs.map((a) => [a.data, a.color]));
  const list = $('#list');
  list.innerHTML = '';
  const max = d3.max(node.children, (c) => c.value) || 1;
  for (const c of node.children.filter((x) => x.value > 0)) {
    const li = document.createElement('li');
    // סעיף שנכנס לפלח "עוד" לא מדליק את הפלח האפור, כדי שלא ייראה שהפלח כולו הוא הסעיף
    li._d = colorFor.has(c) ? c : null;
    const col = colorFor.get(c) || css('--other');
    const ch2 = state.base != null ? change(c.value, c.base) : null;
    const mine2 = myShare(c.value);
    const salaryTag = (c.item && c.item.kind === 'שכר' ? '<span class="tag">שכר</span>' : '') +
      (c.item && BRIDGES[c.item.code] ? '<span class="tag bridge-tag">מקרנות הרשות</span>' : '');
    li.innerHTML = `<span class="sw" style="background:${col}"></span>
      <span class="name" title="${esc(c.name)}">${esc(c.name)}${salaryTag}</span>
      <span class="amt">${money(c.value)}</span>
      <span class="bar"><i style="width:${(c.value / max) * 100}%;background:${col}"></i></span>
      <span class="meta">${pct(c.value, node.value)}${ch2 ? ` · <span class="chg ${ch2.cls}">${ch2.text}</span> <span class="muted">מ-${esc(baseShort())}</span>` : ''}${mine2 ? ` · <span class="mine-share">${moneyFull(mine2)}</span>` : ''}</span>
      ${c.kind === 'item' ? '<span class="go det">פרטים</span>' : '<span class="go" aria-hidden="true">›</span>'}`;
    li.addEventListener('click', () => { learned(); if (c.kind === 'item') openItem(c); else select(c); });
    li.addEventListener('mouseenter', () => hot(li._d));
    li.addEventListener('mouseleave', () => hot(null));
    list.appendChild(li);
  }
}

function drawCrumbs(node) {
  const nav = $('#crumbs');
  nav.innerHTML = '';
  const p = pathOf(node);
  p.forEach((n, i) => {
    if (i) nav.insertAdjacentHTML('beforeend', '<span class="sep">‹</span>');
    const label = n.kind === 'root' ? `כל ${sideWord()}` : n.name;
    if (i === p.length - 1) nav.insertAdjacentHTML('beforeend', `<span class="here">${esc(label)}</span>`);
    else {
      const b = document.createElement('button');
      b.textContent = label;
      b.addEventListener('click', () => !busy && goTo(n));
      nav.appendChild(b);
    }
  });
}

// ---------- מה השתנה: פלח אחרי פלח ----------
// לכל פלח: כמה היה בשנת ההשוואה וכמה עכשיו, והפרש ביחידה הנוכחית (באחוזים: נקודות אחוז מהעוגה)
function drawDiff(node, arcs) {
  const box = $('#diff');
  if (state.base == null) { box.hidden = true; return; }
  box.hidden = false;
  const pp = state.unit === 'pct';
  const where = node.kind === 'root' ? `כל ${sideWord()}` : node.name;
  $('#diff-title').textContent = `מה השתנה מ-${baseShort()} ל${isProp() ? `הצעת ${state.year}` : `-${state.year}`}: ${where}`;
  const tb = node.base, tf = node.value;
  const colorFor = new Map(arcs.map((a) => [a.data, a.color]));
  const rows = node.children.filter(vis).map((c) => {
    const sb = tb ? (c.base / tb) * 100 : 0, sf = tf ? (c.value / tf) * 100 : 0;
    return { c, sb, sf, d: pp ? sf - sb : diffAmt(c) };
  }).sort((a, b) => Math.abs(b.d) - Math.abs(a.d));
  const max = d3.max(rows, (r) => Math.abs(r.d)) || 1;
  const fmt = (r) => (pp ? `${r.d > 0 ? '+' : r.d < 0 ? '−' : ''}${Math.abs(r.d).toLocaleString('he-IL', { maximumFractionDigits: 1 })} נק׳` : signedAmt(r.d));
  const total = diffAmt(node);
  const ch = change(tf, tb);
  $('#diff-sum').innerHTML = `${esc(baseLabel())}: <b>${amt(tb, baseYear())}</b> · ${esc(yearName(state.year))}: <b>${money(tf)}</b> · ` +
    `<span class="chg ${total > 0 ? 'up' : total < 0 ? 'down' : ''}">${signedAmt(total)}</span>` +
    (ch && tb ? ` (${ch.text})` : '') + (unitNote() ? ` <span class="muted">· ${unitNote()}</span>` : '') +
    (pp ? '<br><span class="muted">נקודות אחוז: כמה השתנה החלק של כל פלח מתוך העוגה. סכום כל השינויים הוא אפס: מה שפלח אחד מרוויח, אחרים מפסידים.</span>' : '');
  const ol = $('#diff-list');
  ol.innerHTML = '';
  for (const r of rows.slice(0, 40)) {
    const li = document.createElement('li');
    li._d = colorFor.has(r.c) ? r.c : null;
    const col = colorFor.get(r.c) || css('--other');
    const w = (Math.abs(r.d) / max) * 50;
    const sub = pp ? `${pctNum(r.sb)} ← ${pctNum(r.sf)}` : `${amt(r.c.base, baseYear())} ← ${money(r.c.value)}`;
    const ghost = r.c.item && r.c.item.ghost ? ` <span class="tag">לא קיים ב-${state.year}</span>` : '';
    li.innerHTML = `<span class="sw" style="background:${col}"></span>
      <span class="dname">${esc(r.c.name)}${ghost}<small>${sub}</small></span>
      <span class="dbar" dir="ltr"><i class="${r.d >= 0 ? 'up' : 'down'}" style="${r.d >= 0 ? `left:50%;width:${w}%` : `right:50%;width:${w}%`}"></i></span>
      <span class="dval chg ${r.d > 0 ? 'up' : r.d < 0 ? 'down' : ''}">${fmt(r)}</span>`;
    li.addEventListener('click', () => { if (r.c.kind === 'item') openItem(r.c); else select(r.c); });
    li.addEventListener('mouseenter', () => hot(li._d));
    li.addEventListener('mouseleave', () => hot(null));
    ol.appendChild(li);
  }
  const notes = [];
  const by = baseYear();
  if (state.base !== 'upd' && by >= 2016 && by <= 2025 && !(state.year >= 2016 && state.year <= 2025)) {
    const wn = trees[state.side].children.find((c) => c.raw === WATER);
    if (wn && wn.base > 5e6) notes.push(`ב-${by} מים וביוב עברו בתקציב המועצה (${amt(wn.base, by)} ב${sideWord()}), וב-2026 עברו לתאגיד מים. זה הפרש של מבנה ולא של שירות.`);
  }
  if (state.base !== 'upd') notes.push(`השנים מחוברות לפי קוד הכרטיס. כרטיס של ${by} שאין לו המשך מוצג במחלקה שבה נמצא היום אותו סמל סעיף, ומסומן "לא קיים ב-${state.year}".`);
  if (state.unit === 'nis' && Math.abs(state.year - by) > 1) notes.push('שקלים של כל שנה, בלי תיקון לאינפלציה. כדי להשוות שנים רחוקות, בחרו "ריאלי" או "לתושב".');
  if (state.unit === 'cap') notes.push(`לתושב: מחולק במספר התושבים בכל שנה (${popNote(by)}; ${popNote(state.year)}).`);
  if (isProp()) notes.push(`${state.year} היא הצעה שעוד לא אושרה במליאה, והמספרים יכולים להשתנות עד ההצבעה.`);
  $('#diff-note').innerHTML = notes.map((n) => `<p>${esc(n)}</p>`).join('');
}
function popNote(y) {
  const p = pop && pop.years[y];
  if (!p) return `${y}: אין נתון`;
  return `${y}: ${nf.format(p.n)}${p.est ? ' (הערכה)' : ''}`;
}

// ---------- הגרף לאורך השנים ----------
// view 'one': עמודה לכל שנה של הצומת הנוכחי. view 'cmp': קו לכל פלח, באותם צבעים כמו בעוגה.
const chartTip = $('#chart-tip');

function chartSeries(node, view) {
  if (view === 'cmp' && node.children && node.kind !== 'item') {
    return arcsNow.filter((a) => a.data.value > 0 || a.data.kind === 'more').map((a) => ({ node: a.data, name: a.data.name, color: a.color, ...seriesOf(a.data) }));
  }
  return [{ node, name: node.kind === 'root' ? `כל ${sideWord()}` : node.name, color: css('--s1'), ...seriesOf(node) }];
}

function drawChart() {
  const canCmp = current.kind !== 'item' && current.children && current.children.length > 1;
  const view = canCmp ? state.view : 'one';
  document.querySelectorAll('[data-view]').forEach((b) => {
    b.setAttribute('aria-selected', String(b.dataset.view === view));
    b.hidden = b.dataset.view === 'cmp' && !canCmp;
  });
  document.querySelectorAll('[data-unit]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.unit === state.unit)));
  $('#chart-title').textContent = view === 'cmp' ? 'איך זה התחלק לאורך השנים' : 'לאורך השנים';
  plot($('#chart'), chartSeries(current, view), view === 'cmp' ? 'lines' : 'bars', chartTip, $('#chart-note'));
}

function plot(el, list, mode, tipEl, noteEl) {
  const ys = series.years;
  const den = denom();
  const asPct = state.unit === 'pct';
  const val = (s, i, k = 'v') => {
    const v = s[k][i];
    if (v == null) return null;
    return asPct ? (den[i] ? (v / den[i]) * 100 : null) : conv(v, ys[i]);
  };
  const cap = state.unit === 'cap';
  const fmtY = (v) => (asPct ? `${d3.format('.3~')(v)}%` : cap ? `${d3.format(',.0f')(v)} ₪` : v >= 1e6 ? `${d3.format('.3~')(v / 1e6)} מ׳` : `${d3.format('.3~')(v / 1e3)} א׳`);
  const fmtV = (v) => (asPct ? pctNum(v) : cap ? `${nf.format(Math.round(v))} ₪ לתושב` : moneyRaw(v));

  const w = Math.max(280, el.clientWidth || 480), h = 230;
  const m = { top: 16, right: 12, bottom: 26, left: 50 };
  const svgc = d3.select(el).html('').append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('width', '100%').attr('role', 'img')
    .attr('aria-label', `גרף לאורך השנים: ${list.map((s) => s.name).join(', ')}`);
  // ציר הזמן משמאל לימין, כמו בעיתונות גם בעברית
  const x = d3.scaleBand().domain(ys).range([m.left, w - m.right]).padding(0.25);
  const all = list.flatMap((s) => ys.map((_, i) => [val(s, i), mode === 'bars' ? val(s, i, 'f') : null])).flat().filter((v) => v != null);
  const maxY = d3.max(all) || 1;
  const y = d3.scaleLinear().domain([0, maxY * 1.08]).nice(4).range([h - m.bottom, m.top]);
  const g = svgc.append('g');
  g.append('g').attr('class', 'grid').selectAll('line').data(y.ticks(4)).join('line')
    .attr('x1', m.left).attr('x2', w - m.right).attr('y1', y).attr('y2', y);
  g.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.bottom})`)
    .call(d3.axisBottom(x).tickSizeOuter(0).tickFormat((d) => (w < 520 ? `'${String(d).slice(2)}` : d)));
  g.append('g').attr('class', 'axis').attr('transform', `translate(${m.left},0)`)
    .call(d3.axisLeft(y).ticks(4).tickSize(0).tickPadding(6).tickFormat(fmtY)).call((a) => a.select('.domain').remove());

  const sel = ys.indexOf(state.year);
  const bsel = state.base != null && state.base !== 'upd' ? ys.indexOf(state.base) : -1;
  if (mode === 'bars') {
    const s = list[0];
    const data = ys.map((yr, i) => ({ yr, i, v: val(s, i) })).filter((d) => d.v != null);
    g.selectAll('rect.bar').data(data).join('rect')
      .attr('class', (d) => `bar${isProp(d.yr) ? ' prop' : ''}`).attr('x', (d) => x(d.yr)).attr('width', x.bandwidth())
      .attr('y', (d) => y(d.v)).attr('height', (d) => y(0) - y(d.v)).attr('rx', 3)
      .attr('fill', (d) => (d.i === bsel ? css('--s2') : s.color)).attr('opacity', (d) => (d.i === sel || d.i === bsel ? 1 : 0.45));
    // הצעה: פסים מעל העמודה
    g.selectAll('rect.bar-hatch').data(data.filter((d) => isProp(d.yr))).join('rect').attr('class', 'bar-hatch')
      .attr('x', (d) => x(d.yr)).attr('width', x.bandwidth()).attr('y', (d) => y(d.v)).attr('height', (d) => y(0) - y(d.v)).attr('rx', 3)
      .attr('fill', 'url(#hatch)');
    // הביצוע הצפוי: קו קצר על כל עמודה
    g.selectAll('line.fc').data(ys.map((yr, i) => ({ yr, v: val(s, i, 'f') })).filter((d) => d.v != null)).join('line')
      .attr('class', 'fc').attr('x1', (d) => x(d.yr) - 2).attr('x2', (d) => x(d.yr) + x.bandwidth() + 2)
      .attr('y1', (d) => y(d.v)).attr('y2', (d) => y(d.v));
  } else {
    const line = d3.line().defined((d) => d != null).x((_, i) => x(ys[i]) + x.bandwidth() / 2).y((d) => y(d));
    // הקטע האחרון של הצעה: מקווקו
    const firstProp = ys.findIndex((yr) => isProp(yr));
    const cut = firstProp > 0 ? firstProp : ys.length;
    g.selectAll('path.line').data(list).join('path').attr('class', 'line')
      .attr('d', (s) => line(ys.map((_, i) => (i < cut ? val(s, i) : null)))).attr('stroke', (s) => s.color);
    if (cut < ys.length) {
      g.selectAll('path.line-prop').data(list).join('path').attr('class', 'line line-prop')
        .attr('d', (s) => line(ys.map((_, i) => (i >= cut - 1 ? val(s, i) : null)))).attr('stroke', (s) => s.color);
    }
    g.selectAll('g.dots').data(list).join('g').attr('class', 'dots').attr('fill', (s) => s.color)
      .selectAll('circle').data((s) => ys.map((yr, i) => ({ yr, v: val(s, i) })).filter((d) => d.v != null)).join('circle')
      .attr('cx', (d) => x(d.yr) + x.bandwidth() / 2).attr('cy', (d) => y(d.v)).attr('r', 2.5)
      .attr('class', (d) => (isProp(d.yr) ? 'prop' : ''));
  }
  // תווית "הצעה" מעל השנה שעוד לא אושרה
  ys.filter((yr) => isProp(yr)).forEach((yr) => g.append('text').attr('class', 'prop-label').attr('text-anchor', 'middle')
    .attr('x', x(yr) + x.bandwidth() / 2).attr('y', m.top - 4).text('הצעה'));
  // השנה המוצגת בעוגה
  if (sel >= 0) {
    g.append('rect').attr('class', 'sel-year').attr('x', x(state.year) - 3).attr('width', x.bandwidth() + 6)
      .attr('y', m.top).attr('height', h - m.bottom - m.top).lower();
  }

  // ריחוף: כל השנה כעמודת פגיעה אחת. לחיצה עוברת לאותה שנה.
  const hover = g.append('line').attr('class', 'cross').attr('y1', m.top).attr('y2', h - m.bottom).attr('opacity', 0);
  g.selectAll('rect.hit').data(ys).join('rect').attr('class', 'hit')
    .attr('x', (d) => x(d) - (x.step() - x.bandwidth()) / 2).attr('width', x.step())
    .attr('y', m.top).attr('height', h - m.bottom - m.top)
    .on('mousemove', (ev, yr) => {
      const i = ys.indexOf(yr);
      hover.attr('x1', x(yr) + x.bandwidth() / 2).attr('x2', x(yr) + x.bandwidth() / 2).attr('opacity', mode === 'lines' ? 1 : 0);
      const rows = list.map((s) => ({ s, v: val(s, i), f: val(s, i, 'f') })).filter((r) => r.v != null)
        .sort((a, b) => b.v - a.v);
      const meta = metaOf(yr);
      tipEl.innerHTML = `<b>${yr}${isProp(yr) ? ' · הצעה, טרם אושרה' : ''}</b>` + (rows.length ? rows.map((r) => (list.length > 1
        ? `<div class="row"><i style="background:${r.s.color}"></i>${esc(r.s.name)}<span>${fmtV(r.v)}</span></div>`
        : `<div>${isProp(yr) ? 'הצעה' : 'תקציב'}: ${fmtV(r.v)}</div>${r.f != null ? `<div class="muted">ביצוע צפוי: ${fmtV(r.f)}</div>` : ''}`)).join('')
        : '<div class="muted">אין סעיף כזה בשנה הזו</div>') +
        (meta && meta.derived_from ? `<div class="muted">מהספר של ${meta.derived_from}</div>` : '') +
        (yr !== state.year ? '<div class="muted">לחצו כדי לראות את העוגה של השנה הזו</div>' : '');
      placeTip(tipEl, ev, el.getBoundingClientRect());
    })
    .on('mouseleave', () => { tipEl.hidden = true; hover.attr('opacity', 0); })
    .on('click', (ev, yr) => { tipEl.hidden = true; if (yr !== state.year) setYear(yr); });

  const notes = [];
  if (mode === 'bars' && list[0].f.some((v) => v != null)) {
    notes.push('<span class="key-fc"></span> הקו הכהה: הביצוע הצפוי של אותה שנה, כפי שהגזברות העריכה אותו בספר של השנה שאחריה.');
  }
  if (bsel >= 0 && mode === 'bars') notes.push(`<span class="key-base"></span> שנת ההשוואה (${state.base}).`);
  if (ys.some((yr) => isProp(yr))) notes.push('<span class="key-prop"></span> מפוספס: הצעה שעוד לא אושרה במליאה.');
  if (asPct) notes.push('אחוז מכל התקציב בלי מים וביוב, שעברו בתקציב רק ב-2016–2025.');
  else if (state.unit === 'real') notes.push(`במחירי ${REF}: כל שנה מוכפלת ביחס בין המדד של ${REF} למדד הממוצע שלה.`);
  else if (cap) notes.push(`לתושב, במחירי ${REF}: מחולק במספר התושבים של כל שנה.${pop && Object.values(pop.years).some((p) => p.est) ? ' בשנים בלי נתון רשמי (מסומנות בגרף האוכלוסייה) המספר הוא הערכה.' : ''}`);
  else notes.push('שקלים של כל שנה, בלי תיקון לאינפלציה. כדי להשוות לאורך זמן: "ריאלי" או "לתושב".');
  const missing = ys.filter((_, i) => list.every((s) => s.v[i] == null));
  if (missing.length && missing.length < ys.length) notes.push(`אין נתון ל-${missing.join(', ')}: הסעיף לא הופיע בספר, או הופיע בשם או במבנה אחר.`);
  noteEl.innerHTML = notes.map((n) => `<p>${n}</p>`).join('');
}

document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => { state.view = b.dataset.view; drawChart(); syncURL(); }));
document.querySelectorAll('[data-unit]').forEach((b) => b.addEventListener('click', () => setUnit(b.dataset.unit)));
function setUnit(u) {
  state.unit = u;
  document.querySelectorAll('[data-unit]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.unit === state.unit)));
  drawHeader(); drawVs();
  afterMove(current, arcsNow, false);
  if (!$('#sheet').hidden && state.item) openItemByCode(state.item);
}
let rsz;
window.addEventListener('resize', () => { clearTimeout(rsz); rsz = setTimeout(() => current && drawChart(), 150); });

// ---------- כרטיס סעיף ----------
function openItem(d) {
  state.item = d.item.code;
  const it = d.item;
  const path = pathOf(d).slice(1, -1).filter((n) => n.kind !== 'more').map((n) => n.name).join(' ‹ ');
  const mine = myShare(d.value);
  const derived = yearMeta().derived_from;
  const rows = [[isProp() ? `הצעת ${state.year}` : `תקציב ${state.year}`, money(d.value), 'final']];
  if (state.base != null && state.base !== 'upd') rows.push([`תקציב ${state.base}`, amt(d.base, state.base), 'base']);
  if (!derived && !it.ghost) {
    rows.push([yearMeta().prev_label || `תקציב ${state.year - 1} (מעודכן, בספר הזה)`, amt(d.upd, state.year - 1), state.base === 'upd' ? 'base' : '']);
    if (d.forecast) rows.push([`ביצוע צפוי ל-${state.year - 1}`, amt(Math.max(d.forecast, 0), state.year - 1), 'muted']);
  }
  if (it.jobs) rows.push(['משרות', it.jobs.toLocaleString('he-IL'), '']);
  if (mine) rows.push(['מהארנונה שלכם', moneyFull(mine), '']);
  const ch = state.base != null ? change(d.value, d.base) : null;
  $('#sheet-body').innerHTML = `
    ${isProp() ? `<p class="prop-badge">הצעה לתקציב ${state.year}, טרם אושרה במליאה</p>` : ''}
    <h3 id="sheet-title">${esc(d.name)}</h3>
    <p class="path">${esc(path)} · ${yearName(state.year)}</p>
    <div class="big">${money(d.value)}</div>
    <div>${pct(d.value, grand)} מכל ${sideWord()}${ch ? ` · <span class="chg ${ch.cls}">${ch.text}</span> לעומת ${esc(baseShort())}` : ''}${unitNote() ? ` · <span class="muted">${unitNote()}</span>` : ''}</div>
    ${it.ghost ? `<p class="flow">הכרטיס הזה היה בתקציב ${baseYear()} ולא קיים ב${yearName(state.year)}. הוא מוצג במחלקה שבה נמצא היום אותו סמל סעיף.</p>` : ''}
    ${it.details ? `<div class="expl"><small>ההסבר ${isProp() ? 'בחוברת ההצעה' : 'בספר התקציב'}</small>${esc(it.details)}</div>` : ''}
    ${BRIDGES[it.code] ? `<div class="bridge"><b>גשר בין שני התקציבים.</b> ${esc(BRIDGES[it.code])} <a href="tabar.html#funds">קרנות הרשות והתב"רים ←</a></div>` : ''}
    <table>${rows.map(([k, v, c]) => `<tr class="${c}"><td>${k}</td><td>${v}</td></tr>`).join('')}</table>
    <h4 class="sheet-chart-title">לאורך השנים</h4>
    <div class="chart-box"><div id="sheet-chart" class="chart"></div><div id="sheet-chart-tip" class="tooltip" hidden></div></div>
    <div id="sheet-chart-note" class="chart-note"></div>
    <p class="foot">${it.kind ? `סוג: ${it.kind} · ` : ''}כרטיס ${it.code}${d.page ? ` · ${sourceFor(d.page)}` : ''}</p>`;
  $('#sheet').hidden = false;
  plot($('#sheet-chart'), [{ node: d, name: d.name, color: css('--s1'), ...seriesOf(d) }], 'bars', $('#sheet-chart-tip'), $('#sheet-chart-note'));
  $('#sheet-close').focus();
  syncURL();
}
function findItem(root, code) {
  let hit = null;
  (function walk(n) { if (hit) return; if (n.item && n.item.code === code) hit = n; (n.children || []).forEach(walk); })(root);
  return hit;
}
function openItemByCode(code) { const n = findItem(trees[state.side], code); if (n) openItem(n); }
function closeSheet() { $('#sheet').hidden = true; state.item = null; syncURL(); }
$('#sheet-close').addEventListener('click', closeSheet);
$('#sheet').addEventListener('click', (e) => { if (e.target.id === 'sheet') closeSheet(); });
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { if (!$('#sheet').hidden) closeSheet(); else goUp(); }
});

// ---------- חיפוש ----------
function allNodes(root) {
  const out = [];
  (function walk(n) { if (n.kind !== 'root') out.push(n); (n.children || []).forEach(walk); })(root);
  return out;
}
const results = $('#search-results');
$('#search').addEventListener('input', (e) => {
  const q = e.target.value.trim();
  if (q.length < 2) { results.hidden = true; return; }
  const hits = [];
  for (const s of ['expense', 'income']) {
    for (const n of allNodes(trees[s])) {
      if (n.value <= 0) continue;
      if (n.name.includes(q) || (n.item && (n.item.details || '').includes(q)) || (n.item && n.item.code === q)) hits.push({ n, s });
    }
  }
  hits.sort((a, b) => b.n.value - a.n.value);
  results.innerHTML = hits.slice(0, 30).map((h, i) => {
    const path = pathOf(h.n).slice(1, -1).map((x) => x.name).join(' ‹ ');
    return `<li data-i="${i}">${esc(h.n.name)} · ${money(h.n.value)}<span class="path">${h.s === 'income' ? 'הכנסה · ' : ''}${esc(path)}</span></li>`;
  }).join('') || `<li>לא נמצא בתקציב ${state.year}</li>`;
  results.hidden = false;
  results.querySelectorAll('li[data-i]').forEach((li) => li.addEventListener('click', () => {
    const h = hits[+li.dataset.i];
    results.hidden = true; e.target.value = '';
    if (h.s !== state.side) setSide(h.s, false);
    const target = h.n.kind === 'item' ? h.n.parent : h.n;
    render(target);
    if (h.n.kind === 'item') openItem(h.n);
  }));
});
document.addEventListener('click', (e) => { if (!e.target.closest('.search')) results.hidden = true; });

// ---------- הכתובת: כל המצב בתוכה ----------
// #y=2026&s=e&p=k3f.a91&i=1812000110&v=cmp&u=pct&b=2025&r=0
// p: מזהה קצר לכל רמה בעוגה (גיבוב של המפתח הקבוע, אז הוא שורד מעבר בין שנים), m = פלח "עוד"
// b: שנת ההשוואה, upd = העמודה "שנה קודמת" בספר, none = בלי השוואה. r=0: עוגה אחת (בלי טבעת פנימית)
function shortId(sk) {
  let h = 5381;
  for (const ch of sk) h = ((h * 33) ^ ch.codePointAt(0)) >>> 0;
  return h.toString(36).slice(0, 4);
}
function pathIds(node) {
  return pathOf(node).slice(1).map((n) => (n.kind === 'more' ? 'm' : shortId(n.sk)));
}
function nodeByIds(root, ids) {
  let n = root;
  for (const id of ids) {
    const c = id === 'm' ? slicesOf(n).find((x) => x.kind === 'more') : (n.children || []).find((x) => x.sk && shortId(x.sk) === id);
    if (!c || c.kind === 'item') break;
    n = c;
  }
  return n;
}
let lastHash = '';
function syncURL() {
  const q = new URLSearchParams();
  q.set('y', state.year);
  if (state.side !== 'expense') q.set('s', 'i');
  const ids = current ? pathIds(current) : [];
  if (ids.length) q.set('p', ids.join('.'));
  if (state.item) q.set('i', state.item);
  if (state.view !== 'one') q.set('v', state.view);
  if (state.unit !== 'nis') q.set('u', state.unit);
  if (state.base !== defaultBase(state.year)) q.set('b', state.base == null ? 'none' : state.base);
  if (!state.ring) q.set('r', '0');
  const h = `#${q.toString()}`;
  if (h !== location.hash) history.replaceState(null, '', h);
  lastHash = h;
}
function readURL() {
  const h = location.hash.slice(1);
  // קישורים מהגרסה הראשונה: #expense/3/1
  if (/^(expense|income)/.test(h)) return { side: h.startsWith('income') ? 'income' : 'expense', ids: [] };
  const q = new URLSearchParams(h);
  const b = q.get('b');
  return {
    year: +q.get('y') || null,
    side: q.get('s') === 'i' ? 'income' : 'expense',
    ids: (q.get('p') || '').split('.').filter(Boolean),
    item: q.get('i'),
    view: q.get('v') === 'cmp' ? 'cmp' : 'one',
    unit: ['pct', 'real', 'cap'].includes(q.get('u')) ? q.get('u') : 'nis',
    base: b == null ? undefined : b === 'none' ? null : b === 'upd' ? 'upd' : +b,
    ring: q.get('r') !== '0',
  };
}
window.addEventListener('hashchange', () => { if (location.hash !== lastHash) applyURL(); });

// ---------- שיתוף ----------
const shortCache = {};
function isgd(url) {
  // ל-is.gd אין CORS, אבל יש JSONP. גיבוי בלבד: ב-10/2026 הוא החזיר "database insert failed"
  return new Promise((resolve, reject) => {
    const cb = `isgd_${Date.now()}`;
    const s = document.createElement('script');
    const done = () => { delete window[cb]; s.remove(); };
    window[cb] = (r) => { done(); r && r.shorturl ? resolve(r.shorturl) : reject(new Error('is.gd')); };
    s.onerror = () => { done(); reject(new Error('is.gd')); };
    s.src = `https://is.gd/create.php?format=json&callback=${cb}&url=${encodeURIComponent(url)}`;
    document.head.appendChild(s);
  });
}
async function dagd(url) {
  const r = await fetch(`https://da.gd/s?url=${encodeURIComponent(url)}`);
  const t = (await r.text()).trim();
  if (!r.ok || !t.startsWith('https://')) throw new Error('da.gd');
  return t;
}
const timeout = (p, ms) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), ms))]);
async function shorten(url) {
  if (shortCache[url]) return shortCache[url];
  for (const f of [dagd, isgd]) {
    try { return (shortCache[url] = await timeout(f(url), 4000)); } catch { /* הבא בתור */ }
  }
  return url;
}
function toast(html) {
  const t = $('#toast');
  t.innerHTML = html; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => { t.hidden = true; }, 6000);
}
function shareTitle() {
  const where = current.kind === 'root' ? `כל ${sideWord()}` : current.kind === 'more' ? `הסעיפים הקטנים של ${current.parent.name}` : current.name;
  return `${where} · ${isProp() ? 'הצעת התקציב' : 'תקציב'} פרדס חנה-כרכור ${state.year}`;
}
$('#share').addEventListener('click', async () => {
  const btn = $('#share');
  btn.disabled = true; btn.textContent = 'מכין קישור…';
  syncURL();
  const url = await shorten(location.href);
  btn.disabled = false; btn.textContent = 'שיתוף';
  const title = shareTitle();
  if (navigator.share && matchMedia('(pointer: coarse)').matches) {
    try { await navigator.share({ title, text: title, url }); return; } catch (e) { if (e.name === 'AbortError') return; }
  }
  try {
    await navigator.clipboard.writeText(url);
    toast(`הקישור הועתק: <a href="${esc(url)}" target="_blank" rel="noopener" dir="ltr">${esc(url)}</a>`);
  } catch {
    toast(`הקישור: <a href="${esc(url)}" target="_blank" rel="noopener" dir="ltr">${esc(url)}</a>`);
  }
});

// ---------- שנים, השוואה וצדדים ----------
async function loadYear(y) {
  if (!books[y]) books[y] = await (await fetch(`data/budget_${y}.json`)).json();
  return books[y];
}
async function buildTrees() {
  const d = await loadYear(state.year);
  const b = state.base != null && state.base !== 'upd' ? await loadYear(state.base) : null;
  trees = { expense: buildTree(d, 'expense', b), income: buildTree(d, 'income', b) };
}
function yearBtn(m, attr) {
  return `<button ${attr}="${m.year}" class="${m.proposal ? 'prop' : ''}">${m.year}${m.proposal ? '<small>הצעה</small>' : ''}</button>`;
}
function drawYears() {
  const bar = $('#years');
  bar.innerHTML = years.map((m) => yearBtn(m, 'data-year')).join('');
  bar.querySelectorAll('button').forEach((b) => {
    b.setAttribute('aria-pressed', String(+b.dataset.year === state.year));
    b.addEventListener('click', () => setYear(+b.dataset.year));
  });
  const on = bar.querySelector('[aria-pressed="true"]');
  // השנה הנבחרת באמצע הסרגל (scrollIntoView היה גולל גם את הדף)
  if (on) bar.scrollLeft = on.offsetLeft - bar.clientWidth / 2 + on.offsetWidth / 2;
  // השוואה ל: כל שנה אחרת, העמודה "שנה קודמת" באותו ספר, או בלי השוואה
  const bb = $('#bases');
  const updLabel = yearMeta().prev_label || `עדכון ${state.year - 1}`;
  bb.innerHTML = years.filter((m) => m.year !== state.year).map((m) => yearBtn(m, 'data-base')).join('') +
    (hasUpd(state.year) ? `<button data-base="upd" class="upd" title="העמודה של השנה הקודמת בספר של ${state.year}: התקציב המעודכן שלה">${updLabel}</button>` : '') +
    '<button data-base="none" class="none">בלי השוואה</button>';
  bb.querySelectorAll('button').forEach((b) => {
    const k = b.dataset.base === 'upd' ? 'upd' : b.dataset.base === 'none' ? null : +b.dataset.base;
    b.setAttribute('aria-pressed', String(k === state.base));
    b.addEventListener('click', () => setBase(k));
  });
  const onb = bb.querySelector('[aria-pressed="true"]');
  if (onb) bb.scrollLeft = onb.offsetLeft - bb.clientWidth / 2 + onb.offsetWidth / 2;
  $('#ring').checked = state.ring;
  $('#ring-wrap').hidden = state.base == null;
}
function drawHeader() {
  const m = yearMeta();
  document.body.classList.toggle('is-proposal', !!m.proposal);
  $('#lede-year').innerHTML = m.proposal
    ? `הצעת התקציב לשנת <span class="prop-word">${state.year}</span> <span class="prop-pill">טרם אושרה</span>`
    : `תקציב המועצה לשנת ${state.year}`;
  $('#grand-total').textContent = `${money(trees.expense.value)}${unitNote() ? ` (${unitNote()})` : ''}`;
  $('#year-note').textContent = m.note || '';
  $('#year-note').hidden = !m.note;
  $('#year-note').classList.toggle('prop', !!m.proposal);
  $('#source-link').href = encodeURI(m.source);
  $('#source-link').textContent = m.proposal ? 'לחוברת ההצעה של השנה המוצגת (PDF)' : 'לספר התקציב של השנה המוצגת (PDF)';
}
// פס קבוע: מה משווים למה
function drawVs() {
  const vs = $('#vs');
  if (state.base == null) { vs.hidden = true; return; }
  vs.hidden = false;
  const tot = trees[state.side];
  const d = diffAmt(tot), ch = change(tot.value, tot.base);
  vs.innerHTML = `<span class="vs-lbl">משווים:</span>
    <span class="vs-a${isProp() ? ' prop' : ''}">${isProp() ? `הצעת ${state.year}` : state.year}</span><span class="vs-mid">מול</span>
    <span class="vs-b">${esc(baseShort())}</span>
    <span class="vs-diff">${sideWord()}: ${amt(tot.base, baseYear())} ← <b>${money(tot.value)}</b> · <span class="chg ${d > 0 ? 'up' : d < 0 ? 'down' : ''}">${signedAmt(d)}</span>${ch ? ` (${ch.text})` : ''}${unitNote() ? ` · ${unitNote()}` : ''}</span>`;
}

async function setYear(y, ids = null, base) {
  const keep = ids || (current ? pathIds(current) : []);
  const item = state.item;
  // שנת ההשוואה עוברת יחד עם השנה אם היא הייתה ברירת המחדל; בחירה מפורשת נשמרת
  if (base !== undefined) state.base = base;
  else if (state.year == null || state.base === defaultBase(state.year)) state.base = defaultBase(y);
  if (state.base === y || (state.base === 'upd' && !hasUpd(y))) state.base = defaultBase(y);
  state.year = y;
  await buildTrees();
  grand = trees[state.side].value;
  drawYears(); drawHeader(); drawVs();
  if (!$('#sheet').hidden) $('#sheet').hidden = true;
  state.item = null;
  render(nodeByIds(trees[state.side], keep));
  if (item) { const n = findItem(trees[state.side], item); if (n) openItem(n); }
}
async function setBase(k) {
  const keep = current ? pathIds(current) : [];
  state.base = k;
  await buildTrees();
  grand = trees[state.side].value;
  drawYears(); drawVs();
  render(nodeByIds(trees[state.side], keep));
}
$('#ring').addEventListener('change', (e) => {
  state.ring = e.target.checked;
  const keep = pathIds(current);
  trees.expense && [trees.expense, trees.income].forEach((t) => (function clr(n) { delete n._slices; (n.children || []).forEach(clr); })(t));
  render(nodeByIds(trees[state.side], keep));
});

function setSide(s, draw = true) {
  state.side = s;
  document.querySelectorAll('.seg button[data-side]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.side === s)));
  grand = trees[s].value;
  drawVs();
  if (draw) render(trees[s]);
}
document.querySelectorAll('.seg button[data-side]').forEach((b) => b.addEventListener('click', () => setSide(b.dataset.side)));

$('#arnona').addEventListener('input', () => {
  store.set('arnona', $('#arnona').value);
  drawSide(current, arcsNow);
});

// צבעים נקראים מ-CSS, אז מחליפים כשמצב כהה משתנה
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => render(current));

async function applyURL() {
  const u = readURL();
  state.view = u.view || 'one';
  state.unit = u.unit || 'nis';
  state.side = u.side;
  state.ring = u.ring !== false;
  document.querySelectorAll('.seg button[data-side]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.side === state.side)));
  // ברירת המחדל: השנה האחרונה שאושרה. ההצעה נפתחת רק בבחירה.
  const approved = years.filter((m) => !m.proposal);
  const y = years.some((m) => m.year === u.year) ? u.year : approved[approved.length - 1].year;
  current = null;
  state.item = u.item || null;
  let base = u.base;
  if (base !== undefined && base !== null && base !== 'upd' && !metaOf(base)) base = undefined;
  state.year = null;
  await setYear(y, u.ids, base === undefined ? defaultBase(y) : base);
}

// ---------- התחלה ----------
(async () => {
  const get = (f) => fetch(`data/${f}`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const [ys, sr, c, p] = await Promise.all([get('years.json'), get('series.json'), get('cpi.json'), get('population.json')]);
  years = ys; series = sr; cpi = c; pop = p;
  if (!pop) document.querySelectorAll('[data-unit="cap"]').forEach((b) => { b.hidden = true; });
  const saved = store.get('arnona');
  if (saved) $('#arnona').value = saved;
  await applyURL();
  // באנר על ההצעה, עם קישור אליה
  const prop = years.find((m) => m.proposal);
  if (prop) {
    const pb = $('#prop-banner');
    pb.hidden = false;
    pb.querySelector('button').addEventListener('click', () => { setYear(prop.year, [], prop.year - 1); window.scrollTo({ top: pb.offsetTop - 10, behavior: 'smooth' }); });
  }
})();
