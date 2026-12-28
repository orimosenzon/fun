// node tools/test_core.mjs : בודק את המנוע ואת כל התשובות והפתרונות
import fs from 'fs'; import vm from 'vm'; import path from 'path'; import { fileURLToPath } from 'url';
const dir = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'js');
const ctx = vm.createContext({ console });
vm.runInContext(['core.js', 'questions.js'].map(f => fs.readFileSync(path.join(dir, f), 'utf8')).join('\n') + '\n;globalThis.E={Sets,Q,parseCond,compareSets,mathHTML,rich,setHTML,normalize,SECTIONS};', ctx);
const { Sets, parseCond, compareSets, rich, setHTML, SECTIONS } = ctx.E;
let n = 0, bad = 0;
const ok = (c, m) => { n++; if (!c) { bad++; console.log('✗', m); } };
const set = (s, v) => parseCond(s, v).set, T = (s, v) => Sets.text(set(s, v), v);

// המנוע
ok(T('7-2x<15') === 'x > -4', 'flip'); ok(T('x<2 או x>=5') === 'x < 2 או x ≥ 5', 'or');
ok(T('-1/2 <= x < 2 1/3') === '-0.5 ≤ x < 7/3', 'mixed'); ok(T('x<3 או x>=3') === 'כל x', 'glue');
ok(T('x<3 או x>3') === 'x < 3 או x > 3', 'hole'); ok(T('x>3 וגם x<=3') === 'אין פתרון', 'empty');
ok(T('4>x>=-4') === '-4 ≤ x < 4', 'rev'); ok(T('30% x < 6') === 'x < 20', 'pct'); ok(T('x>3, x<5') === '3 < x < 5', 'comma');
ok(compareSets(set('x>3'), set('x>=3')) === 'edge', 'edge'); ok(compareSets(set('x>3'), set('x<3')) === 'dir', 'dir'); ok(compareSets(set('x>3'), set('x>4')) === 'no', 'no');
ok(!parseCond('2x>6').isolated && parseCond('3<x').isolated && parseCond('x>6/2').isolated && !parseCond('x>x-1').isolated, 'isolated');
for (const s of ['', 'x', '3x+', 'x > ', 'x >> 3', 'שלום', 'x > 3)', '(x>3', '6/x < 2', 'y > 3', '3 > 2 5', 'x^2>4']) { let t = 0; try { parseCond(s); } catch (e) { t = /[א-ת]/.test(e.message); } ok(t, 'צריך שגיאה בעברית: ' + s); }

// בדיקה בלתי תלויה: מציבים מספרים בתרגיל עצמו, בלי הפותר
const js = s => s.replace(/≤/g, '<=').replace(/≥/g, '>=').replace(/\^/g, '**').replace(/([0-9x)])\s*(?=[(x])/g, '$1*').replace(/\*\*\*/g, '**');
const holds = (cond, x) => cond.split(' או ').some(o => o.split(' וגם ').every(c => { const p = js(c).split(/(<=|>=|<|>)/); for (let i = 1; i < p.length; i += 2) { const L = Function('x', 'return ' + p[i - 1])(x), R = Function('x', 'return ' + p[i + 1])(x), d = Math.abs(L - R) < 1e-9; if (!({ '<': !d && L < R, '>': !d && L > R, '<=': d || L < R, '>=': d || L > R })[p[i]]) return false; } return true; }));
const samples = Array.from({ length: 8401 }, (_, i) => (i - 1200) / 12);
const brute = (c, id) => { const S = set(c); for (const x of samples) if (holds(c, x) !== Sets.has(S, Math.round(x * 12) % 12 ? x : Math.round(x))) { const e = S.flatMap(s => [s.lo, s.hi]).filter(Boolean).some(q => Math.abs(q.n / q.d - x) < 1e-9); if (!e) return ok(false, `${id} brute ${c} at ${x}`); } ok(true); };

let parts = 0;
for (const s of SECTIONS) for (const q of s.qs) for (const p of q.parts) {
  parts++; const id = `שאלה ${q.n} (${p.id})`;
  ok(p.sol && p.sol.length, id + ' בלי פתרון'); ok(p.ask || p.of, id + ' בלי שאלה');
  if (['build', 'num', 'lines', 'chips', 'choice', 'match', 'open'].includes(p.k)) ok(p.hint, id + ' בלי רמז');
  const base = p.of || p.goal;
  if (base && p.v === 'x') brute(base, id);
  if (base) for (const st of p.sol) if (Array.isArray(st)) ok(Sets.eq(set(st[0], p.v), set(base, p.v)), `${id} שלב לא שקול: ${st[0]} (${T(st[0], p.v)} מול ${T(base, p.v)})`);
  if (p.k === 'solve') { const last = p.sol.filter(Array.isArray).pop(); if (last && set(base, p.v).length && set(base, p.v)[0] && Sets.ends(set(base, p.v))) ok(parseCond(last[0], p.v).isolated, id + ' הפתרון לא מגיע לסוף'); ok(!/undefined/.test(setHTML(set(base, p.v), p.v)), id); }
  if (p.k === 'num' && p.count) { const S = set(p.count); let c = 0; for (let i = -500; i <= 500; i++) c += Sets.has(S, i); ok(c === p.a, `${id} ספירה ${c}`); }
  if (p.k === 'chips' && p.of) ok(p.opts.some(o => Sets.has(set(p.of), o)), id);
  if (p.k === 'lines') p.lines.forEach((l, i) => { const eq = i === 0 || Sets.eq(set(l), set(p.lines[i - 1])); ok(eq === (i !== p.bad), `${id} שורה ${i + 1}`); });
  if (p.k === 'match') p.rows.forEach(r => ok(p.opts.includes(r[1]), id));
  if (p.k === 'choice') ok((p.opts || p.lines)[p.a] !== undefined, id);
  // כל $...$ חייב להיקרא (חוץ מסימן בודד, f(x), נקודות)
  const txt = JSON.stringify([q.text, p.ask, p.hint, p.sol, p.after, p.opts, p.rows]);
  ok(!/[—–]/.test(txt), id + ' מקף ארוך'); for (const m of txt.matchAll(/\$([^$]+)\$/g)) ok(!/[א-ת]/.test(m[1]), id + ' עברית בתוך $: ' + m[1]);
  for (const m of txt.matchAll(/\$([^$]+)\$/g)) { const h = rich('$' + m[1] + '$'); if (!/class="(n|rel|fr)"|<i>/.test(h) && !/^[≤≥<>]$/.test(m[1])) console.log('? מוצג כטקסט גולמי:', m[1]); }
  // סימן מחוץ ל-$ מתהפך בעברית. בשלבים הביטוי הראשון הוא תמיד מתמטיקה, ולכן לא נבדק
  for (const t of [q.text, p.ask, p.hint, p.after, ...p.sol.map(x => Array.isArray(x) ? x[1] : x)]) ok(!/[<>≤≥]/.test(String(t || '').replace(/\$[^$]+\$/g, '').replace(/<\/?\w+>/g, '')), `${id} סימן חשוף: ${t}`);
  // שוויונות מספריים בהסברים
  for (const m of txt.matchAll(/\$([-0-9+*/(). ]+)=([-0-9. ]+)\$/g)) ok(Math.abs(Function('return ' + m[1])() - Number(m[2])) < 1e-9, `${id} חשבון: ${m[0]}`);
}
console.log(`${n} בדיקות, ${bad} נכשלו. ${SECTIONS.flatMap(s => s.qs).length} שאלות, ${parts} סעיפים.`);
process.exit(bad ? 1 : 0);
