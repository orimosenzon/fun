'use strict';
/* הליבה, בלי DOM: שברים מדויקים, קריאת ביטויים ואי-שוויונות, פתרון לקבוצת קטעים, השוואה והצגה.
   אותו קוד מציג את התרגיל, מחשב את התשובה ובודק מה שהתלמיד הקליד. */

/* ---------- שברים ---------- */
const gcd = (a, b) => { a = Math.abs(a); b = Math.abs(b); while (b) [a, b] = [b, a % b]; return a || 1; };
const Q = {
  of(n, d = 1) { if (d === 0) throw new Error('div0'); if (d < 0) { n = -n; d = -d; } const g = gcd(n, d); return { n: n / g || 0, d: d / g }; },
  dec(s) { const [i, f = ''] = s.split('.'); return Q.of(Number((i || '0') + f), 10 ** f.length); },
  add: (a, b) => Q.of(a.n * b.d + b.n * a.d, a.d * b.d),
  sub: (a, b) => Q.of(a.n * b.d - b.n * a.d, a.d * b.d),
  mul: (a, b) => Q.of(a.n * b.n, a.d * b.d),
  div: (a, b) => Q.of(a.n * b.d, a.d * b.n),
  cmp: (a, b) => Math.sign(a.n * b.d - b.n * a.d),
  num: a => a.n / a.d,
  // 23/5 נכתב 4.6, אבל 7/3 נשאר שבר
  str(a) {
    let d = a.d; while (d % 2 === 0) d /= 2; while (d % 5 === 0) d /= 5;
    if (a.d === 1) return String(a.n);
    return d === 1 ? String(a.n / a.d) : `${a.n}/${a.d}`;
  },
};
const Q0 = Q.of(0);

/* ---------- קריאת טקסט ---------- */
class MathError extends Error {}
const normalize = s => String(s)
  .replace(/[\u200e\u200f\u202a-\u202e\u2066-\u2069]/g, '')
  .replace(/[−–—]/g, '-').replace(/[×·∙]/g, '*').replace(/[÷:]/g, '/').replace(/²/g, '^2')
  .replace(/<=|=<|⩽|≦/g, '≤').replace(/>=|=>|⩾|≧/g, '≥')
  .replace(/[A-Z]/g, c => c.toLowerCase());

function tokenize(s) {
  const out = []; let i = 0;
  s = normalize(s);
  while (i < s.length) {
    const r = s.slice(i); let m;
    if ((m = r.match(/^\s+/))) { i += m[0].length; continue; }
    // מספר מעורב: 2 1/3
    if ((m = r.match(/^(\d+)\s+(\d+)\s*\/\s*(\d+)/))) { out.push({ t: 'num', v: Q.add(Q.of(+m[1]), Q.of(+m[2], +m[3])), s: m[0] }); i += m[0].length; continue; }
    if ((m = r.match(/^(\d+\.?\d*|\.\d+)/))) {
      let v = Q.dec(m[0]); i += m[0].length; let str = m[0];
      if (s[i] === '%') { v = Q.div(v, Q.of(100)); str += '%'; i++; }
      out.push({ t: 'num', v, s: str }); continue;
    }
    if ((m = r.match(/^[a-z]/))) { out.push({ t: 'var', s: m[0] }); i++; continue; }
    if ('+-*/^()|'.includes(r[0])) { out.push({ t: r[0] }); i++; continue; }
    if ('<>≤≥='.includes(r[0])) { out.push({ t: 'rel', s: r[0] }); i++; continue; }
    throw new MathError(`הסימן "${r[0]}" לא מוכר לי כאן.`);
  }
  return out;
}

/* ביטוי -> עץ. סוגריים נשמרים כצומת, כדי שאפשר יהיה להציג בדיוק מה שנכתב */
function parseExpr(tok) {
  let i = 0;
  const peek = () => tok[i] && tok[i].t;
  function sum() {
    let L = term();
    while (peek() === '+' || peek() === '-') { const op = tok[i++].t; L = { k: op, a: L, b: term() }; }
    return L;
  }
  function term() {
    if (peek() === '-') { i++; return { k: 'neg', a: term() }; }
    if (peek() === '+') { i++; return term(); }
    let L = pow();
    for (;;) {
      if (peek() === '*' || peek() === '/') {
        const op = tok[i++].t;
        L = { k: op, a: L, b: peek() === '-' ? (i++, { k: 'neg', a: pow() }) : pow() };
      } else if (peek() === 'var' || peek() === '(' || peek() === 'num') {
        if (peek() === 'num') throw new MathError('חסר סימן פעולה בין שני מספרים.');
        L = { k: 'imp', a: L, b: pow() };
      } else return L;
    }
  }
  function pow() {
    let b = atom();
    if (peek() === '^') { i++; const e = atom(); b = { k: '^', a: b, b: e }; }
    return b;
  }
  function atom() {
    const t = tok[i];
    if (!t) throw new MathError('הביטוי נקטע באמצע.');
    if (t.t === 'num') { i++; return { k: 'num', v: t.v, s: t.s }; }
    if (t.t === 'var') { i++; return { k: 'var', s: t.s }; }
    if (t.t === '(') { i++; const e = sum(); if (peek() !== ')') throw new MathError('חסר סוגר סוגריים.'); i++; return { k: 'par', a: e }; }
    if (t.t === '|') { i++; const e = sum(); if (peek() !== '|') throw new MathError('חסר סוף לערך המוחלט.'); i++; return { k: 'abs', a: e }; }
    throw new MathError(t.t === ')' ? 'יש כאן סוגר סוגריים מיותר.' : 'משהו חסר ליד סימן הפעולה.');
  }
  if (!tok.length) throw new MathError('אחד האגפים ריק.');
  const e = sum();
  if (i < tok.length) throw new MathError(tok[i].t === ')' ? 'יש כאן סוגר סוגריים מיותר.' : 'לא הצלחתי לקרוא את הביטוי עד הסוף.');
  return e;
}

/* שרשרת כמו 2x+3 ≤ 6x-1 < 3x+5 -> { sides: [...], rels: [...] } */
function parseChain(s) {
  const tok = tokenize(s), sides = [[]], rels = [];
  tok.forEach(t => { if (t.t === 'rel') { rels.push(t.s); sides.push([]); } else sides[sides.length - 1].push(t); });
  return { sides: sides.map(parseExpr), rels };
}

/* ---------- פולינומים במשתנה אחד: מערך מקדמים ---------- */
const P = {
  trim(p) { while (p.length > 1 && p[p.length - 1].n === 0) p.pop(); return p; },
  add: (a, b, s = 1) => P.trim(Array.from({ length: Math.max(a.length, b.length) }, (_, i) => Q.add(a[i] || Q0, Q.mul(Q.of(s), b[i] || Q0)))),
  mul(a, b) { const r = Array(a.length + b.length - 1).fill(Q0); a.forEach((x, i) => b.forEach((y, j) => { r[i + j] = Q.add(r[i + j], Q.mul(x, y)); })); return P.trim(r); },
};
function poly(e, v = 'x') {
  switch (e.k) {
    case 'num': return [e.v];
    case 'var': if (e.s !== v) throw new MathError(`כאן המשתנה הוא ${v}, ולא ${e.s}.`); return [Q0, Q.of(1)];
    case 'par': return poly(e.a, v);
    case 'neg': return P.mul([Q.of(-1)], poly(e.a, v));
    case '+': return P.add(poly(e.a, v), poly(e.b, v));
    case '-': return P.add(poly(e.a, v), poly(e.b, v), -1);
    case '*': case 'imp': return P.mul(poly(e.a, v), poly(e.b, v));
    case '/': {
      const d = poly(e.b, v);
      if (d.length > 1) throw new MathError('נסו לכתוב בלי משתנה במכנה.');
      if (d[0].n === 0) throw new MathError('אי אפשר לחלק ב-0.');
      return poly(e.a, v).map(c => Q.div(c, d[0]));
    }
    case '^': {
      const p = poly(e.b, v);
      if (p.length > 1 || p[0].d !== 1 || p[0].n < 0 || p[0].n > 4) throw new MathError('החזקה הזאת לא מתאימה כאן.');
      let r = [Q.of(1)]; for (let i = 0; i < p[0].n; i++) r = P.mul(r, poly(e.a, v)); return r;
    }
    default: throw new MathError('כתבו את זה בלי ערך מוחלט.');
  }
}

/* ---------- קבוצות פתרון ----------
   קבוצה = רשימה ממוינת של קטעים זרים {lo, hi, lc, hc}. null = אינסוף. lc/hc = האם הקצה כלול */
const Sets = {
  ALL: [{ lo: null, hi: null, lc: false, hc: false }], NONE: [],
  ray(rel, q) {
    return [rel === '<' ? { lo: null, hi: q, lc: false, hc: false } : rel === '≤' ? { lo: null, hi: q, lc: false, hc: true }
      : rel === '>' ? { lo: q, hi: null, lc: false, hc: false } : rel === '≥' ? { lo: q, hi: null, lc: true, hc: false }
      : { lo: q, hi: q, lc: true, hc: true }];
  },
  cutLo(a, b) { // הקצה השמאלי הימני מבין השניים
    if (!a.lo) return b; if (!b.lo) return a; const c = Q.cmp(a.lo, b.lo); return c > 0 ? a : c < 0 ? b : (a.lc ? b : a);
  },
  cutHi(a, b) { if (!a.hi) return b; if (!b.hi) return a; const c = Q.cmp(a.hi, b.hi); return c < 0 ? a : c > 0 ? b : (a.hc ? b : a); },
  and(A, B) {
    const r = [];
    A.forEach(a => B.forEach(b => {
      const L = Sets.cutLo(a, b), H = Sets.cutHi(a, b), s = { lo: L.lo, lc: L.lc, hi: H.hi, hc: H.hc };
      if (s.lo && s.hi) { const c = Q.cmp(s.lo, s.hi); if (c > 0 || (c === 0 && !(s.lc && s.hc))) return; }
      r.push(s);
    }));
    return Sets.norm(r);
  },
  or: (A, B) => Sets.norm([...A, ...B]),
  norm(r) {
    r = r.map(s => ({ ...s })).sort((a, b) => !a.lo ? (b.lo ? -1 : 0) : !b.lo ? 1 : Q.cmp(a.lo, b.lo) || (b.lc - a.lc));
    const out = [];
    r.forEach(s => {
      const p = out[out.length - 1];
      const touch = p && (!p.hi || !s.lo || Q.cmp(p.hi, s.lo) > 0 || (Q.cmp(p.hi, s.lo) === 0 && (p.hc || s.lc)));
      if (!touch) { out.push(s); return; }
      if (p.hi && (!s.hi || Q.cmp(s.hi, p.hi) > 0)) { p.hi = s.hi; p.hc = s.hc; }
      else if (p.hi && s.hi && Q.cmp(s.hi, p.hi) === 0) p.hc = p.hc || s.hc;
    });
    return out;
  },
  key: (A, closed = true) => A.map(s => `${s.lo ? Q.str(s.lo) : '-inf'}${closed ? +s.lc : ''},${s.hi ? Q.str(s.hi) : 'inf'}${closed ? +s.hc : ''}`).join(';'),
  eq: (A, B) => Sets.key(A) === Sets.key(B),
  ends: A => [...new Set(A.flatMap(s => [s.lo, s.hi]).filter(Boolean).map(Q.str))].sort().join(),
  has: (A, x) => A.some(s => (!s.lo || x > Q.num(s.lo) || (s.lc && x === Q.num(s.lo))) && (!s.hi || x < Q.num(s.hi) || (s.hc && x === Q.num(s.hi)))),
  // טקסט: "-2 < x ≤ 4", "x < -1 או x > 7"
  text(A, v = 'x') {
    if (!A.length) return 'אין פתרון';
    return A.map(s => !s.lo && !s.hi ? `כל ${v}` : !s.lo ? `${v} ${s.hc ? '≤' : '<'} ${Q.str(s.hi)}` : !s.hi ? `${v} ${s.lc ? '≥' : '>'} ${Q.str(s.lo)}`
      : Q.cmp(s.lo, s.hi) === 0 ? `${v} = ${Q.str(s.lo)}` : `${Q.str(s.lo)} ${s.lc ? '≤' : '<'} ${v} ${s.hc ? '≤' : '<'} ${Q.str(s.hi)}`).join(' או ');
  },
};

function solveAtom(L, rel, R, v) {
  const p = P.add(poly(L, v), poly(R, v), -1); // L - R rel 0
  if (p.length > 2) throw new MathError('כאן צריך אי-שוויון ממעלה ראשונה.');
  const b = p[0], a = p[1] || Q0;
  if (a.n === 0) { const s = Math.sign(b.n); return ({ '<': s < 0, '≤': s <= 0, '>': s > 0, '≥': s >= 0, '=': s === 0 })[rel] ? Sets.ALL : Sets.NONE; }
  const flip = { '<': '>', '≤': '≥', '>': '<', '≥': '≤', '=': '=' };
  return Sets.ray(a.n < 0 ? flip[rel] : rel, Q.div(Q.mul(Q.of(-1), b), a));
}

/* קורא תנאי שלם: שרשראות מחוברות ב"וגם" / "או". מחזיר { set, parts, isolated } */
function parseCond(s, v = 'x') {
  const t = normalize(s).trim();
  if (!t) throw new MathError('עוד לא כתבתם כלום.');
  if (/^(אין פתרון|אין|∅)$/.test(t)) return { set: Sets.NONE, isolated: true, special: true, orParts: [] };
  if (/^(כל( מספר| [a-z]| המספרים)?|תמיד)$/.test(t)) return { set: Sets.ALL, isolated: true, special: true, orParts: [] };
  let set = Sets.NONE, isolated = true;
  const orParts = t.split(/\s*או\s*/).map(o => o.split(/\s*(?:וגם|,|;)\s*/).map(parseChain));
  orParts.forEach(ands => {
    let S = Sets.ALL;
    ands.forEach(ch => {
      if (!ch.rels.length) throw new MathError('חסר סימן אי-שוויון: < או > או ≤ או ≥.');
      ch.rels.forEach((r, i) => { S = Sets.and(S, solveAtom(ch.sides[i], r, ch.sides[i + 1], v)); });
      // "פתור" = המשתנה לבדו מול מספרים
      const bare = ch.sides.map(e => e.k === 'var' ? 'v' : (() => { try { return poly(e, v).length === 1 ? 'c' : 'e'; } catch (_) { return 'e'; } })());
      if (bare.includes('e') || !bare.includes('v')) isolated = false;
    });
    set = Sets.or(set, S);
  });
  return { set, isolated, orParts };
}

/* משווה תשובה למטרה, ומחזיר סוג טעות שאפשר להסביר */
function compareSets(target, got) {
  if (Sets.eq(target, got)) return 'ok';
  if (Sets.key(target, false) === Sets.key(got, false)) return 'edge';       // רק הכללת הקצה שונה
  if (target.length && got.length && Sets.ends(target) && Sets.ends(target) === Sets.ends(got)) return 'dir';
  return 'no';
}

/* ---------- הצגה ---------- */
const escH = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function exprHTML(e) {
  const h = exprHTML, strip = x => x.k === 'par' ? x.a : x;
  switch (e.k) {
    case 'num': return `<span class="n">${escH(e.s || Q.str(e.v))}</span>`;
    case 'var': return `<i>${e.s}</i>`;
    case 'par': return `(${h(e.a)})`;
    case 'abs': return `|${h(e.a)}|`;
    case 'neg': return `−${h(e.a)}`;
    case '+': return `${h(e.a)} + ${h(e.b)}`;
    case '-': return `${h(e.a)} − ${h(e.b)}`;
    case '*': return `${h(e.a)} · ${h(e.b)}`;
    case 'imp': return h(e.a) + h(e.b);
    case '/': return `<span class="fr"><span>${h(strip(e.a))}</span><span>${h(strip(e.b))}</span></span>`;
    case '^': return `${h(e.a)}<sup>${h(e.b)}</sup>`;
  }
  return '';
}
function chainHTML(s) {
  const c = parseChain(s);
  return c.sides.map((e, i) => exprHTML(e) + (i < c.rels.length ? ` <span class="rel">${escH(c.rels[i])}</span> ` : '')).join('');
}
/* מתמטיקה בתוך עברית: תמיד מבודד משמאל לימין, כי בלי זה הדפדפן הופך את הסימנים < ו-> */
function mathHTML(s) {
  return String(s).split(/\s*(וגם|או)\s*/).map((p, i) => {
    if (i % 2) return ` <span class="conj">${p}</span> `;
    let h; try { h = chainHTML(p); } catch (_) { h = escH(p); }
    return `<bdi dir="ltr" class="m">${h}</bdi>`;
  }).join('');
}
/* טקסט עברי שיש בו $מתמטיקה$ */
const rich = s => String(s).replace(/\$([^$]+)\$/g, (_, m) => mathHTML(m));
/* פתרון כטקסט שנכנס ל-mathHTML, חוץ מהמקרים המילוליים */
const setHTML = (A, v = 'x') => !A.length ? '<b>אין פתרון</b>' : (!A[0].lo && !A[0].hi) ? `<b>כל מספר הוא פתרון</b>` : mathHTML(Sets.text(A, v));
