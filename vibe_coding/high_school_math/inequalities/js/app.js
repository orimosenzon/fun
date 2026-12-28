'use strict';
/* הדף עצמו: ציור צירים, סעיפים, בדיקה ומשוב, שמירה והדפסה */

const $ = (s, r = document) => r.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };

const Store = {
  key: 'inequalities-8-v1', d: {},
  load() { try { this.d = JSON.parse(localStorage.getItem(this.key)) || {}; } catch (_) { this.d = {}; } },
  save() { try { localStorage.setItem(this.key, JSON.stringify(this.d)); } catch (_) { /* בלי שמירה */ } },
};
const LETTERS = ['א', 'ב', 'ג', 'ד'];

/* ---------- ציר מספרים ---------- */
function lineSVG(set, opt = {}) {
  const W = 460, H = 74, y = 34, pad = 26;
  const ends = set.flatMap(s => [s.lo, s.hi]).filter(Boolean).map(Q.num);
  let a = opt.min, b = opt.max;
  if (a === undefined) {
    a = ends.length ? Math.min(...ends) : 0; b = ends.length ? Math.max(...ends) : 0;
    const m = Math.max(3, (b - a) * .45, Math.max(Math.abs(a), Math.abs(b)) * .18); a -= m; b += m;
  }
  const raw = (b - a) / 9, mag = 10 ** Math.floor(Math.log10(raw)), step = Math.max(1, [1, 2, 5, 10].map(k => k * mag).find(k => k >= raw));
  const X = v => pad + (v - a) / (b - a) * (W - 2 * pad);
  let g = `<line class="ax" x1="6" x2="${W - 10}" y1="${y}" y2="${y}"/><path class="ax-h" d="M${W - 4} ${y}l-9 -5v10z"/>`;
  const near = v => ends.some(e => Math.abs(X(e) - X(v)) < 20 && Math.abs(e - v) > 1e-9);
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) {
    const on = ends.some(e => Math.abs(e - v) < 1e-9);
    g += `<line class="tk" x1="${X(v)}" x2="${X(v)}" y1="${y - 5}" y2="${y + 5}"/>`;
    if (!on && !near(v)) g += `<text class="tl" x="${X(v)}" y="${y + 24}">${String(Math.round(v)).replace('-', '−')}</text>`;
  }
  set.forEach(s => {
    const x1 = s.lo ? X(Q.num(s.lo)) : 8, x2 = s.hi ? X(Q.num(s.hi)) : W - 12;
    g += `<line class="ray" x1="${x1}" x2="${x2}" y1="${y}" y2="${y}"/>`;
    if (!s.lo) g += `<path class="ray-h" d="M2 ${y}l12 -7v14z"/>`;
    if (!s.hi) g += `<path class="ray-h" d="M${W - 2} ${y}l-12 -7v14z"/>`;
  });
  set.forEach(s => [[s.lo, s.lc], [s.hi, s.hc]].forEach(([q, c]) => {
    if (!q) return;
    g += `<circle class="dot ${c ? 'full' : ''}" cx="${X(Q.num(q))}" cy="${y}" r="7"/>`;
    const t = Q.str(q); g += `<text class="tl on" x="${X(Q.num(q))}" y="${y + 26}">${t.replace('-', '−')}</text>`;
  }));
  return `<svg class="nl ${opt.cls || ''}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${opt.label || 'ציר מספרים: ' + Sets.text(set, opt.v)}">${g}</svg>`;
}

function graphSVG() {
  const S = 34, X = x => 60 + (x + 1) * S, Y = y => 20 + (7 - y) * S;
  let g = '';
  for (let x = -1; x <= 7; x++) g += `<line class="gr" x1="${X(x)}" x2="${X(x)}" y1="${Y(7)}" y2="${Y(-3)}"/>${x ? `<text class="tl" x="${X(x)}" y="${Y(0) + 17}">${String(x).replace('-', '−')}</text>` : ''}`;
  for (let y = -3; y <= 7; y++) g += `<line class="gr" x1="${X(-1)}" x2="${X(7)}" y1="${Y(y)}" y2="${Y(y)}"/>${y ? `<text class="tl" x="${X(0) - 12}" y="${Y(y) + 5}">${String(y).replace('-', '−')}</text>` : ''}`;
  g += `<line class="ax" x1="${X(-1)}" x2="${X(7)}" y1="${Y(0)}" y2="${Y(0)}"/><line class="ax" x1="${X(0)}" x2="${X(0)}" y1="${Y(7)}" y2="${Y(-3)}"/>`;
  g += `<line class="f1" x1="${X(-1)}" y1="${Y(-3)}" x2="${X(4)}" y2="${Y(7)}"/><line class="f2" x1="${X(-1)}" y1="${Y(6)}" x2="${X(7)}" y2="${Y(-2)}"/>`;
  g += `<text class="fl l1" x="${X(4) + 18}" y="${Y(6.6)}">f</text><text class="fl l2" x="${X(7) + 14}" y="${Y(-2) + 5}">g</text>`;
  return `<svg class="graph" viewBox="0 0 370 380" role="img" aria-label="גרף של שני ישרים שנחתכים בנקודה (2, 3)">${g}</svg>`;
}

/* ---------- פתרון ---------- */
function solHTML(p) {
  const rows = p.sol.map(s => Array.isArray(s)
    ? `<div class="stp ${s[2] ? 'flip' : ''}"><div class="sm">${mathHTML(s[0])}</div><div class="sn">${s[2] ? '<span class="turn" aria-hidden="true">⇄</span>' : ''}${rich(s[1])}</div></div>`
    : `<p>${rich(s)}</p>`).join('');
  const line = p.k === 'solve' ? lineSVG(parseCond(p.of, p.v).set, { v: p.v, cls: 'small' }) : '';
  return rows + (p.after ? `<p>${rich(p.after)}</p>` : '') + line;
}

/* ---------- משוב על אי-שוויון שהוקלד ---------- */
const DEF_HINT = 'אספו את המשתנה באגף אחד ואת המספרים באגף השני. אם חילקתם במספר שלילי, הסימן מתהפך.';
function witness(target, got) { // מספר פשוט שמבדיל בין התשובה לבין הפתרון
  for (let i = 0; i <= 800; i++) for (const x of [i / 2, -i / 2]) {
    if (i % 2 && i > 60) continue;
    if (Sets.has(target, x) !== Sets.has(got, x)) return { x, inGot: Sets.has(got, x) };
  }
  return null;
}
function roughly(T, G) { // עיגול סביר של שבר שאין לו כתיבה עשרונית קצרה
  return T.length === G.length && T.every((t, i) => ['lo', 'hi'].every(k => {
    const a = t[k], b = G[i][k], c = k[0] + 'c';
    if (!a || !b) return !a && !b;
    return t[c] === G[i][c] && (Q.cmp(a, b) === 0 || (10 % a.d !== 0 && Math.abs(Q.num(a) - Q.num(b)) < .04));
  }));
}
function judgeCond(p, text) {
  let r; try { r = parseCond(text, p.v); } catch (e) { return { soft: true, msg: e instanceof MathError ? e.message : 'לא הצלחתי לקרוא את זה. בדקו שלא חסר משהו.' }; }
  const target = parseCond(p.goal || p.of, p.v).set, c = compareSets(target, r.set);
  if (p.k === 'build') {
    if (r.isolated && c === 'ok') return { soft: true, msg: 'זה כבר הפתרון, והוא נכון! אבל כאן צריך לכתוב את אי־השוויון שמספר את הסיפור, לפני שפותרים.' };
    if (r.special) return { soft: true, msg: 'כאן צריך לכתוב אי־שוויון.' };
    if (c === 'ok') return { ok: true };
    if (c === 'edge') return { msg: 'כמעט. האם המקרה של שוויון בדיוק מותר לפי הסיפור? בדקו אם הסימן צריך קו מתחתיו.' };
    if (c === 'dir') return { msg: 'שני האגפים נכונים, אבל הסימן בכיוון ההפוך. מי צריך להיות גדול יותר?' };
    return { msg: 'זה עוד לא מתאר את הסיפור. ' + rich(p.hint) };
  }
  if (!r.isolated) return { soft: true, msg: `עוד לא סיימתם: צריך להגיע ל־${mathHTML(p.v)} לבדו באגף אחד.` };
  if (c === 'ok') return { ok: true };
  if (roughly(target, r.set)) return { ok: true, note: 'עיגלתם, וזה בסדר. הערך המדויק הוא שבר.' };
  const V = x => mathHTML(`${p.v} = ${x}`);
  if (c === 'edge') { const q = Q.str(target.flatMap((s, i) => [[s.lo, s.lc, (r.set[i] || {}).lc], [s.hi, s.hc, (r.set[i] || {}).hc]]).find(t => t[0] && t[1] !== t[2])?.[0] || Q0); return { msg: `המספרים נכונים. עכשיו בדקו את הקצה: האם ${V(q)} עצמו הוא פתרון?` }; }
  const w = witness(target, r.set), where = p.hideOf || p.noAuto ? 'בתנאי שבשאלה' : 'באי־שוויון המקורי';
  if (w) return { msg: `${c === 'dir' ? 'הגבול נכון, אבל משהו בכיוון לא מסתדר. ' : ''}נסו להציב ${V(w.x)} ${where}. לפי התשובה שלכם הוא ${w.inGot ? 'פתרון, אבל הוא לא' : 'לא פתרון, אבל הוא דווקא כן'}.` };
  return { msg: 'עוד לא. ' + rich(p.hint || DEF_HINT) };
}

/* ---------- סעיף ---------- */
function renderPart(q, i, box) {
  const p = q.parts[i], prev = q.parts[i - 1];
  const st = () => Store.d[p.id] || {};
  const put = o => { Store.d[p.id] = { ...st(), ...o }; Store.save(); };
  box.innerHTML = '';
  box.className = `part k-${p.k}`; box.dataset.id = p.id;
  if (q.parts.length > 1) box.append(el('span', 'let', LETTERS[i]));
  const body = el('div', 'pb'); box.append(body);
  if (p.ask) body.append(el('div', 'ask', rich(p.ask)));

  // את אי-השוויון של הסיפור מראים רק אחרי שהתלמיד כתב אותו
  const locked = p.k === 'solve' && !p.hideOf && prev && prev.k === 'build' && !(Store.d[prev.id] || {}).done;
  if (p.k === 'solve' && !p.hideOf && !p.noAuto && !(prev && prev.k === 'lines')) {
    if (locked) { body.append(el('div', 'lock noprint', `קודם כתבו את אי־השוויון בסעיף ${LETTERS[i - 1]}׳.`)); body.append(el('div', 'pspace')); body.append(solBox()); return; }
    body.append(el('div', 'big', mathHTML(p.of)));
  }
  if (p.figSet) body.append(el('div', 'fig', lineSVG(parseCond(p.figSet).set, { label: 'ציר מספרים מסומן: עיגול ריק ב־1−, עיגול מלא ב־3, והקטע שביניהם צבוע' })));

  const ui = el('div', 'ui'); body.append(ui);
  body.append(el('div', 'pspace'));
  const fb = el('div', 'fb noprint'); fb.setAttribute('aria-live', 'polite'); body.append(fb);
  const act = el('div', 'act noprint'); body.append(act);
  const sol = solBox(); body.append(sol);

  function solBox() { const d = el('div', 'sol'); d.innerHTML = `<div class="sol-t">פתרון</div>${solHTML(p)}`; return d; }
  const say = (cls, html) => { fb.className = 'fb noprint ' + cls; fb.innerHTML = html; };
  const openSol = on => { sol.classList.toggle('open', on); acts(); };
  function acts() {
    act.innerHTML = '';
    const s = st();
    if (!s.done) { const h = el('button', 'lnk', 'רמז'); h.onclick = () => say('hint', rich(p.hint || DEF_HINT)); act.append(h); }
    if (s.done || s.tries) {
      const open = sol.classList.contains('open');
      const b = el('button', 'lnk', open ? 'הסתרת הפתרון' : s.done ? 'הפתרון המלא' : 'להראות לי את הפתרון');
      b.onclick = () => { if (!st().done) { put({ done: 'seen' }); openSol(true); finish(); } else openSol(!open); };
      act.append(b);
    }
  }
  function finish() {
    box.classList.toggle('ok', st().done === 'ok'); box.classList.toggle('seen', st().done === 'seen');
    acts(); progress();
    const nx = q.parts[i + 1]; if (p.k === 'build' && nx) { const b = document.querySelector(`.part[data-id="${nx.id}"]`); if (b) renderPart(q, i + 1, b); }
  }
  const result = (r, val) => {
    if (r.soft) { say('soft', r.msg); return; }
    if (st().done) { say(r.ok ? 'good' : 'bad', r.ok ? '<b>נכון.</b>' : r.msg); return; }
    if (r.ok) { put({ done: 'ok', val }); say('good', `<b>נכון.</b> ${r.note || ''} ${p.after ? rich(p.after) : ''}`); finish(); }
    else { put({ tries: (st().tries || 0) + 1, val }); say('bad', r.msg); acts(); }
  };

  KINDS[p.k](ui, p, { result, st, body, say });
  box.classList.toggle('ok', st().done === 'ok'); box.classList.toggle('seen', st().done === 'seen');
  acts();
}

function inputRow(ui, p, ctx, { keys, live, check, unit, label }) {
  const row = el('div', 'row noprint');
  const inp = el('input', 'in'); inp.dir = 'ltr'; inp.type = 'text'; inp.autocomplete = 'off'; inp.spellcheck = false;
  inp.setAttribute('autocapitalize', 'off'); inp.setAttribute('aria-label', label);
  if (unit !== undefined) { inp.classList.add('short'); inp.inputMode = 'decimal'; }
  inp.value = ctx.st().val || '';
  const btn = el('button', 'btn go', 'בדיקה');
  const go = () => { if (inp.value.trim()) ctx.result(check(inp.value), inp.value); else inp.focus(); };
  btn.onclick = go; inp.onkeydown = e => { if (e.key === 'Enter') go(); };
  row.append(inp); if (unit) row.append(el('span', 'unit', unit)); row.append(btn);
  if (keys) {
    const ks = el('div', 'keys');
    keys.forEach(k => {
      const word = /[א-ת]/.test(k), b = el('button', 'key' + (word ? ' w' : ''), escH(k)); b.type = 'button'; if (!word) b.dir = 'ltr';
      b.onpointerdown = e => e.preventDefault(); // לא לאבד את הסמן במקלדת של הטלפון
      b.onclick = () => {
        if (k.includes(' ')) inp.value = k;
        else { const a = inp.selectionStart ?? inp.value.length, z = inp.selectionEnd ?? a, t = '()'.includes(k) ? k : ` ${k} `; inp.setRangeText(t, a, z, 'end'); }
        inp.focus({ preventScroll: true }); inp.dispatchEvent(new Event('input'));
      };
      ks.append(b);
    });
    row.append(ks);
  }
  ui.append(row);
  if (live) { const l = el('div', 'live noprint'); ui.append(l); const up = () => live(l, inp.value); inp.oninput = up; up(); }
  return inp;
}

const KINDS = {
  solve(ui, p, ctx) {
    inputRow(ui, p, ctx, {
      label: 'הפתרון', keys: ['<', '≤', '>', '≥', 'או', 'אין פתרון', 'כל מספר'], check: t => judgeCond(p, t),
      live(box, t) { // הציר מצייר את מה שהתלמיד כתב, גם אם זה שגוי
        let h = '';
        try { const r = parseCond(t, p.v); if (r.isolated) h = lineSVG(r.set, { v: p.v }); } catch (_) { /* עוד באמצע הכתיבה */ }
        box.innerHTML = h; box.classList.toggle('on', !!h);
      },
    });
    ui.append(el('div', 'pline printonly', '<svg class="nl" viewBox="0 0 460 40"><line class="ax" x1="6" x2="450" y1="20" y2="20"/><path class="ax-h" d="M456 20l-9 -5v10z"/></svg>'));
  },
  build(ui, p, ctx) {
    inputRow(ui, p, ctx, {
      label: 'אי־השוויון', keys: ['<', '≤', '>', '≥', '(', ')'], check: t => judgeCond(p, t),
      live(box, t) { let h = ''; try { parseCond(t, p.v); h = mathHTML(normalize(t)); } catch (_) { /* באמצע */ } box.innerHTML = h; box.classList.toggle('on', !!h); },
    });
  },
  num(ui, p, ctx) {
    inputRow(ui, p, ctx, {
      label: 'התשובה', unit: p.unit || '',
      check(t) {
        let v; try { const e = poly(parseExpr(tokenize(t.replace(/[א-ת"'׳״]+/g, '')))); if (e.length > 1) throw 0; v = Q.num(e[0]); } catch (_) { return { soft: true, msg: 'כאן צריך לכתוב מספר.' }; }
        return Math.abs(v - p.a) < 1e-9 ? { ok: true } : { msg: 'עוד לא. ' + rich(p.hint) };
      },
    });
  },
  choice(ui, p, ctx) {
    const box = el('div', 'opts' + (p.lines ? ' pics' : ''));
    (p.lines || p.opts).forEach((o, i) => {
      const b = el('button', 'opt', p.lines ? lineSVG(parseCond(o).set, { min: -3, max: 7, label: `ציר ${i + 1}` }) : rich(o));
      b.onclick = () => { const ok = i === p.a; b.classList.add(ok ? 'yes' : 'no'); ctx.result(ok ? { ok } : { msg: 'לא זה. ' + rich(p.hint) }, i); };
      if (ctx.st().done === 'ok' && i === p.a) b.classList.add('yes');
      box.append(b);
    });
    ui.append(box);
  },
  chips(ui, p, ctx) {
    const box = el('div', 'opts'), good = p.opts.map(o => Array.isArray(o) ? !!o[1] : Sets.has(parseCond(p.of).set, o));
    const sel = new Set(ctx.st().val || []);
    p.opts.forEach((o, i) => {
      const b = el('button', 'opt tog', rich(Array.isArray(o) ? o[0] : `$${o}$`));
      const draw = () => { b.classList.toggle('sel', sel.has(i)); b.setAttribute('aria-pressed', sel.has(i)); };
      b.onclick = () => { sel.has(i) ? sel.delete(i) : sel.add(i); draw(); }; draw(); box.append(b);
    });
    const go = el('button', 'btn go noprint', 'בדיקה');
    go.onclick = () => {
      if (!sel.size) return ctx.say('soft', 'סמנו לפחות אחד.');
      const extra = [...sel].filter(i => !good[i]).length, miss = good.filter((g, i) => g && !sel.has(i)).length;
      const c = (n, one, many) => n === 1 ? one : many.replace('#', n);
      ctx.result(!extra && !miss ? { ok: true } : { msg: [extra && c(extra, 'סימון אחד מיותר.', '# סימונים מיותרים.'), miss && c(miss, 'חסר סימון אחד.', 'חסרים # סימונים.')].filter(Boolean).join(' ') + ' ' + rich(p.hint) }, [...sel]);
    };
    ui.append(box, go);
  },
  match(ui, p, ctx) {
    const pickd = ctx.st().val || p.rows.map(() => null), tb = el('div', 'match' + (p.wide ? ' wide' : ''));
    p.rows.forEach((r, i) => {
      const row = el('div', 'mr'), g = el('div', 'mo'); g.setAttribute('role', 'group');
      row.append(el('div', 'mt', rich(r[0])));
      p.opts.forEach(o => {
        const b = el('button', 'opt sm', /\$|[א-ת]/.test(o) ? rich(o) : `<bdi dir="ltr" class="m">${r[2] ? `<i>${p.v}</i> ` : ''}${escH(o)}${r[2] ? ' ' + r[2] : ''}</bdi>`);
        const paint = () => [...g.children].forEach((c, j) => { c.classList.toggle('sel', p.opts[j] === pickd[i]); c.setAttribute('aria-pressed', p.opts[j] === pickd[i]); });
        b.onclick = () => { pickd[i] = o; row.classList.remove('miss'); paint(); }; g.append(b); if (pickd[i] === o) { b.classList.add('sel'); }
      });
      row.append(g); tb.append(row);
    });
    const go = el('button', 'btn go noprint', 'בדיקה');
    go.onclick = () => {
      if (pickd.includes(null)) return ctx.say('soft', 'בחרו תשובה בכל שורה.');
      const wrong = p.rows.map((r, i) => r[1] !== pickd[i]);
      wrong.forEach((w, i) => tb.children[i].classList.toggle('miss', w));
      const n = wrong.filter(Boolean).length;
      ctx.result(!n ? { ok: true } : { msg: `${n === 1 ? 'שורה אחת עוד לא מתאימה' : n + ' שורות עוד לא מתאימות'}, והיא מסומנת. `.replace('והיא מסומנת', n === 1 ? 'והיא מסומנת' : 'והן מסומנות') + rich(p.hint) }, [...pickd]);
    };
    ui.append(tb, go);
  },
  lines(ui, p, ctx) {
    const box = el('div', 'work');
    p.lines.forEach((l, i) => {
      const b = el('button', 'wl', mathHTML(l)); b.setAttribute('aria-label', `שורה ${i + 1}`);
      b.onclick = () => {
        [...box.children].forEach(c => c.classList.remove('no'));
        if (i === p.bad) b.classList.add('found'); else b.classList.add('no');
        ctx.result(i === p.bad ? { ok: true, note: rich(p.sol[0]) } : { msg: i === 0 ? 'השורה הראשונה היא התרגיל עצמו.' : i < p.bad ? 'השורה הזאת נובעת נכון מהקודמת. הטעות בהמשך.' : 'השורה הזאת דווקא נובעת נכון מזו שלפניה. הטעות קרתה מוקדם יותר.' }, i);
      };
      if (ctx.st().done === 'ok' && i === p.bad) b.classList.add('found');
      box.append(b);
    });
    ui.append(box);
  },
  open(ui, p, ctx) {
    const t = el('textarea', 'in area noprint'); t.rows = 4; t.setAttribute('aria-label', 'ההוכחה שלכם'); t.placeholder = 'כתבו כאן, או במחברת';
    t.value = ctx.st().val || ''; t.onchange = () => { Store.d[p.id] = { ...ctx.st(), val: t.value }; Store.save(); };
    const go = el('button', 'btn go noprint', 'כתבתי, אפשר להשוות');
    go.onclick = () => { ctx.result({ ok: true, note: 'עכשיו פתחו את הפתרון המלא והשוו. הוכחה אחרת יכולה להיות נכונה באותה מידה.' }, t.value); $('.fb b', ui.parentElement)?.remove(); };
    ui.append(t, go);
  },
};

/* ---------- היפוך הסימן: שיקוף סביב 0 ---------- */
function flipDemo() {
  const d = el('div', 'demo noprint');
  d.innerHTML = `<p>כפל ב־${mathHTML('-1')} משקף את כל הציר סביב 0. מי שהיה ימני יותר נעשה שמאלי יותר, ולכן הסימן מתהפך.</p><div class="dq"></div><div class="dl"></div>
    <div class="btns"><button class="btn mir">לכפול ב־${mathHTML('-1')}</button><button class="btn quiet new">מספרים אחרים</button></div>`;
  let a = 2, b = 5, t = 1, raf;
  const X = v => 230 + v * 31;
  const draw = () => {
    let g = `<line class="ax" x1="6" x2="454" y1="50" y2="50"/><line class="zero" x1="230" x2="230" y1="14" y2="60"/>`;
    for (let v = -7; v <= 7; v++) g += `<line class="tk" x1="${X(v)}" x2="${X(v)}" y1="45" y2="55"/><text class="tl" x="${X(v)}" y="74">${String(v).replace('-', '−')}</text>`;
    const lift = Math.sqrt(Math.max(0, 1 - t * t)) * 22;
    [[a, 'pa'], [b, 'pb']].forEach(([v, c]) => { g += `<circle class="${c}" cx="${X(v * t)}" cy="${50 - lift}" r="8"/>`; });
    $('.dl', d).innerHTML = `<svg class="nl" viewBox="0 0 460 82" role="img" aria-label="שתי נקודות על ציר מספרים">${g}</svg>`;
    if (Math.abs(t) === 1) {
      const p = a * t, q = b * t;
      $('.dq', d).innerHTML = `<bdi dir="ltr" class="m"><span class="ca">${String(p).replace('-', '−')}</span> <span class="rel ${t < 0 ? 'turned' : ''}">${p < q ? '&lt;' : '&gt;'}</span> <span class="cb">${String(q).replace('-', '−')}</span></bdi>`;
    }
  };
  const go = to => {
    cancelAnimationFrame(raf);
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { t = to; return draw(); }
    const from = t, t0 = performance.now();
    const f = n => { const k = Math.min(1, (n - t0) / 900), e = k < .5 ? 2 * k * k : 1 - 2 * (1 - k) ** 2; t = k === 1 ? to : from + (to - from) * e; draw(); if (k < 1) raf = requestAnimationFrame(f); };
    raf = requestAnimationFrame(f);
  };
  let side = 1;
  $('.mir', d).onclick = () => { side = -side; go(side); };
  $('.new', d).onclick = () => { cancelAnimationFrame(raf); const r = () => Math.floor(Math.random() * 13) - 6; do { a = r(); b = r(); } while (a >= b); side = t = 1; draw(); };
  draw(); return d;
}

/* ---------- פתיחה: גוררים וצובעים ---------- */
function hero() {
  const lo = -3, hi = 9, X = v => 30 + (v - lo) / (hi - lo) * 600, seen = new Set(); let x = 0;
  const box = $('#hero-line');
  box.innerHTML = `<svg class="nl hero-nl" viewBox="0 0 660 92"><g class="paint"></g><g class="st"></g><g class="knob" tabindex="0" role="slider" aria-label="הערך של x" aria-valuemin="${lo}" aria-valuemax="${hi}"><circle class="hit" r="30"/><circle class="k" r="14"/><text y="5">x</text></g></svg>`;
  const svg = $('svg', box), knob = $('.knob', box);
  let g = '<line class="ax" x1="8" x2="650" y1="46" y2="46"/>';
  for (let v = lo; v <= hi; v++) g += `<line class="tk" x1="${X(v)}" x2="${X(v)}" y1="40" y2="52"/><text class="tl" x="${X(v)}" y="82">${String(v).replace('-', '−')}</text>`;
  $('.st', box).innerHTML = g;
  const set = v => {
    v = Math.max(lo, Math.min(hi, Math.round(v * 2) / 2));
    const step = v >= x ? .5 : -.5; for (let u = x; step > 0 ? u <= v : u >= v; u += step) seen.add(u);
    x = v;
    knob.setAttribute('transform', `translate(${X(x)} 46)`); knob.setAttribute('aria-valuenow', x);
    $('.paint', box).innerHTML = [...seen].map(u => `<rect class="${2 * u - 1 < 7 ? 'y' : 'n'}" x="${X(u) - 12.5}" y="30" width="25" height="32"/>`).join('');
    const L = 2 * x - 1, ok = L < 7, f = n => (String(n)).replace('-', '−'), pr = x < 0 ? `(${f(x)})` : f(x);
    knob.classList.toggle('no', !ok);
    $('#hero-eq').innerHTML = `<div class="big">${mathHTML('2x - 1 < 7')}</div><div class="calc ${ok ? 'y' : 'n'}"><bdi dir="ltr" class="m">2 · ${pr} − 1 = ${f(L)}</bdi><span>${ok ? `קטן מ־7. נכון` : L === 7 ? 'שווה ל־7, ולא קטן ממנו. לא נכון' : 'גדול מ־7. לא נכון'}</span></div>`;
    const full = seen.has(4) && seen.has(3.5);
    $('#hero-msg').innerHTML = full ? `הצבע התחלף ב־4. כל המספרים הירוקים יחד הם <b>הפתרון</b>: ${mathHTML('x < 4')}, והמספר 4 עצמו לא כלול.` : 'ירוק: מתאים. אדום: לא מתאים.<span class="kbd"> אפשר גם עם מקשי החצים.</span>';
  };
  const at = e => { const r = svg.getBoundingClientRect(); set(lo + ((e.clientX - r.left) / r.width * 660 - 30) / 600 * (hi - lo)); };
  svg.onpointerdown = e => { svg.setPointerCapture(e.pointerId); at(e); };
  svg.onpointermove = e => { if (svg.hasPointerCapture(e.pointerId)) at(e); };
  knob.onkeydown = e => { const d = { ArrowRight: .5, ArrowUp: .5, ArrowLeft: -.5, ArrowDown: -.5 }[e.key]; if (d) { e.preventDefault(); set(x + d); } };
  set(0);
}

const memo = () => {
  $('#memo').innerHTML = `
    <div><h3>פותרים כמו משוואה, עם הבדל אחד</h3><p>מותר להוסיף, לחסר, ולכפול או לחלק במספר חיובי. כשכופלים או מחלקים במספר <b>שלילי</b>, הופכים את הסימן: ${mathHTML('-2x < 8')} נותן ${mathHTML('x > -4')}.</p></div>
    <div><h3>עיגול ריק או מלא</h3>${lineSVG(parseCond('x > 1').set, { min: -4, max: 6, cls: 'small' })}<p>${mathHTML('x > 1')}: המספר 1 לא כלול.</p>${lineSVG(parseCond('x ≤ 1').set, { min: -4, max: 6, cls: 'small' })}<p>${mathHTML('x ≤ 1')}: המספר 1 כלול.</p></div>
    <div><h3>ממילים לסימנים</h3><ul><li>לפחות, לא פחות מ־: ${mathHTML('≥')}</li><li>לכל היותר, לא יותר מ־: ${mathHTML('≤')}</li><li>יותר מ־, עולה על: ${mathHTML('>')}</li><li>פחות מ־: ${mathHTML('<')}</li></ul></div>
    <div><h3>איך מקלידים</h3><p>אפשר לכתוב <bdi dir="ltr">&lt;=</bdi> במקום ${mathHTML('≤')}, שבר כמו <bdi dir="ltr">7/3</bdi>, ושני תנאים יחד: <bdi dir="ltr">-2 &lt; x &lt; 5</bdi>. אפשר גם עם מילה באמצע: ${mathHTML('x < 1 או x > 4')}.</p></div>`;
};

/* ---------- התקדמות ---------- */
function progress() {
  let tot = 0, okn = 0;
  SECTIONS.forEach(s => {
    const ps = s.qs.flatMap(q => q.parts), done = ps.filter(p => (Store.d[p.id] || {}).done).length;
    tot += ps.length; okn += ps.filter(p => (Store.d[p.id] || {}).done === 'ok').length;
    const a = $(`#nav a[href="#${s.id}"]`); if (a) { a.style.setProperty('--p', done / ps.length); a.classList.toggle('full', done === ps.length); }
    s.qs.forEach(q => { const c = document.getElementById('q' + q.n); if (c) c.classList.toggle('done', q.parts.every(p => (Store.d[p.id] || {}).done)); });
  });
  $('#prog-t').textContent = okn ? `נכונים: ${okn} מתוך ${tot}` : `${tot} סעיפים`;
  $('#prog-b').style.width = okn / tot * 100 + '%';
}

function start() {
  Store.load(); hero(); memo();
  const host = $('#sections'), nav = $('#nav');
  SECTIONS.forEach(s => {
    const a = el('a', '', s.name); a.href = '#' + s.id; nav.append(a);
    const sec = el('section', 'sec' + (s.grid ? ' grid' : '')); sec.id = s.id;
    sec.append(el('div', 'sh', `<h2>${s.name}</h2><p>${s.sub}</p>`));
    if (s.demo) sec.append(flipDemo());
    const list = el('div', 'list'); sec.append(list);
    s.qs.forEach(q => {
      const c = el('article', 'q'); c.id = 'q' + q.n;
      c.append(el('div', 'qn', `<span>${q.n}</span><small title="רמת קושי ${q.lvl} מתוך 3" aria-label="רמת קושי ${q.lvl} מתוך 3">${'<i class="on"></i>'.repeat(q.lvl)}${'<i></i>'.repeat(3 - q.lvl)}</small>`));
      const b = el('div', 'qb'); c.append(b);
      if (q.title) b.append(el('h3', '', q.title));
      if (q.text) b.append(el('p', 'txt', rich(q.text)));
      if (q.graph) b.append(el('div', 'fig', graphSVG()));
      q.parts.forEach((p, i) => { const d = el('div'); b.append(d); renderPart(q, i, d); });
      list.append(c);
    });
    host.append(sec);
  });
  progress();

  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) nav.querySelectorAll('a').forEach(a => { const on = a.hash === '#' + e.target.id; a.classList.toggle('cur', on); if (on) nav.scrollTo({ left: a.offsetLeft - nav.clientWidth / 2 + a.clientWidth / 2, behavior: 'smooth' }); }); }), { rootMargin: '-25% 0px -70%' });
  document.querySelectorAll('.sec').forEach(s => io.observe(s));

  const print = sol => { document.body.classList.toggle('print-sol', sol); window.print(); };
  $('#p-blank').onclick = () => print(false); $('#p-sol').onclick = () => print(true);
  addEventListener('afterprint', () => document.body.classList.remove('print-sol'));
  $('#all-sol').onclick = e => { const on = document.body.classList.toggle('show-sol'); e.target.textContent = on ? 'הסתרת כל הפתרונות' : 'הצגת כל הפתרונות'; e.target.setAttribute('aria-pressed', on); };
  $('#reset').onclick = () => { if (confirm('למחוק את כל התשובות ולהתחיל מחדש?')) { Store.d = {}; Store.save(); location.reload(); } };
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
}
start();
