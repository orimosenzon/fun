// "תב"רים וקרנות הרשות": התקציב הבלתי רגיל, מקורות המימון שלו, קרנות הרשות, ואישורי המליאה.
// הנתונים: data/tabar.json (tools/build_tabar.py). אותה שפה חזותית כמו shefa.js. כל הסכומים בקובץ באלפי ש"ח,
// חוץ מסכומי האישורים (approvals), שהם בשקלים.
(() => {
  const HOME = 'פרדס חנה-כרכור';
  let D = null;
  let domYear = null;

  const $ = (s) => document.querySelector(s);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const fmtN = (v, d = 0) => (v == null ? '–'
    : Number(v).toLocaleString('he-IL', { minimumFractionDigits: d, maximumFractionDigits: d }));
  const fmtK = (v, d = 1) => (v == null ? '–' : `${fmtN(v / 1000, d)} מ' ₪`);  // אלפי ש"ח ← מיליונים
  const fmtS = (v) => (v == null ? '–' : v >= 1e6 ? `${fmtN(v / 1e6, 1)} מ' ₪` : `${fmtN(v)} ₪`);  // שקלים
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  const Y = (y) => D.years.find((r) => r.year === y);
  const audited = () => D.years.filter((r) => !r.provisional);

  // ---------------------------------------------------------------- tiles
  function tile(label, value, subs = []) {
    const t = el('div', 'v-tile');
    t.append(el('div', 'v-label', label), el('div', 'v-value', value));
    for (const s of subs) if (s) t.append(el('div', 'v-sub', s));
    return t;
  }
  const fill = (id, tiles) => $(id).replaceChildren(...tiles.filter(Boolean));

  // ---------------------------------------------------------------- tooltip
  function showTip(ev, lines) {
    const t = $('#sh-tip');
    t.replaceChildren(...lines.map(([v, l, key]) => {
      const row = el('div', 'v-tip-row');
      if (key) { const k = el('span', 'v-key'); k.style.background = key; row.append(k); }
      row.append(el('strong', null, v), el('span', 'v-tip-l', l));
      return row;
    }));
    t.hidden = false;
    const x = ev.clientX + window.scrollX, y = ev.clientY + window.scrollY;
    const w = t.offsetWidth;
    t.style.left = `${Math.max(8, Math.min(document.documentElement.clientWidth - w - 8, x - w / 2))}px`;
    t.style.top = `${y - t.offsetHeight - 14}px`;
  }
  const hideTip = () => { $('#sh-tip').hidden = true; };

  function axes(svg, x, yS, W, H, m, xFmt, yFmt) {
    const grid = css('--line'), ink3 = css('--text-3');
    const gx = svg.append('g').attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(x).tickFormat(xFmt).tickSize(0).tickPadding(8));
    const gy = svg.append('g').attr('transform', `translate(${m.l},0)`)
      .call(d3.axisLeft(yS).ticks(4).tickSize(-(W - m.l - m.r)).tickFormat(yFmt));
    for (const g of [gx, gy]) {
      g.select('.domain').remove();
      g.selectAll('line').attr('stroke', grid);
      g.selectAll('text').attr('fill', ink3).attr('font-size', 12).attr('font-family', 'inherit');
    }
  }
  function frame(host, H = 250) {
    host.replaceChildren();
    const W = host.clientWidth || 520, m = { t: 12, r: 14, b: 28, l: 44 };
    const svg = d3.select(host).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', W).attr('height', H);
    return { svg, W, H, m };
  }
  // שנים בציר: כולל 2020 כחור, כדי שהפער ייראה
  const yearAxis = (ys) => d3.range(d3.min(ys), d3.max(ys) + 1);
  const short = (W) => (v, i) => (W < 420 && i % 2 ? '' : String(v));

  // ---------------------------------------------------------------- grouped / stacked bars
  // series: [{name, color, vals: {year: value}}]; stacked או זה לצד זה. ערך null = אין נתון לשנה.
  function barChart(id, series, { stacked = false, yFmt, axisFmt, notes = {} } = {}) {
    const host = $(id);
    const { svg, W, H, m } = frame(host);
    const ys = yearAxis(series.flatMap((s) => Object.keys(s.vals).map(Number)));
    const x = d3.scaleBand().domain(ys).range([m.l, W - m.r]).padding(0.25);
    const inner = stacked ? null : d3.scaleBand().domain(series.map((s) => s.name)).range([0, x.bandwidth()]).padding(0.08);
    const tot = (y) => d3.sum(series, (s) => Math.max(0, s.vals[y] || 0));
    const max = stacked ? d3.max(ys, tot) : d3.max(series.flatMap((s) => Object.values(s.vals)));
    const yS = d3.scaleLinear().domain([0, max]).nice().range([H - m.b, m.t]);
    axes(svg, x, yS, W, H, m, short(W), axisFmt || yFmt);
    const surface = css('--surface');
    for (const y of ys) {
      let acc = 0;
      series.forEach((s) => {
        const v = s.vals[y];
        if (v == null || v <= 0) return;
        const x0 = stacked ? x(y) : x(y) + inner(s.name), w = stacked ? x.bandwidth() : inner.bandwidth();
        const y0 = yS(acc), y1 = yS(acc + v);
        svg.append('rect').attr('x', x0).attr('width', w).attr('y', y1).attr('height', Math.max(0, y0 - y1))
          .attr('fill', s.color).attr('stroke', stacked ? surface : 'none').attr('stroke-width', stacked ? 1 : 0)
          .attr('rx', stacked ? 0 : 2);
        if (stacked) acc += v;
      });
      if (!series.some((s) => s.vals[y] != null)) {
        svg.append('text').attr('x', x(y) + x.bandwidth() / 2).attr('y', H - m.b - 6).attr('text-anchor', 'middle')
          .attr('fill', css('--text-3')).attr('font-size', 11).text('אין נתון');
      }
    }
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b)
      .attr('fill', 'transparent')
      .on('pointermove', (ev) => {
        const [px] = d3.pointer(ev);
        const yv = ys.reduce((a, b) => (Math.abs(x(b) + x.bandwidth() / 2 - px) < Math.abs(x(a) + x.bandwidth() / 2 - px) ? b : a));
        const lines = [[String(yv), '']];
        for (const s of [...series].reverse()) lines.push([s.vals[yv] != null ? yFmt(s.vals[yv]) : '–', s.name, s.color]);
        if (stacked && series.some((s) => s.vals[yv] != null)) lines.push([yFmt(tot(yv)), 'סה"כ']);
        if (notes[yv]) lines.push([notes[yv], '']);
        showTip(ev, lines);
      })
      .on('pointerleave', hideTip);
  }

  // ---------------------------------------------------------------- line chart (פרדס חנה מול חציון)
  function lineChart(id, series, { yFmt, axisFmt } = {}) {
    const host = $(id);
    const { svg, W, H, m } = frame(host, 240);
    const xs = [...new Set(series.flatMap((s) => s.pts.map((p) => p.x)))].sort((a, b) => a - b);
    const x = d3.scaleLinear().domain(d3.extent(xs)).range([m.l, W - m.r]);
    const vals = series.flatMap((s) => s.pts.map((p) => p.y)).filter((v) => v != null);
    const yS = d3.scaleLinear().domain([0, d3.max(vals)]).nice().range([H - m.b, m.t]);
    const xAxis = d3.scaleLinear().domain(x.domain()).range(x.range());
    const grid = css('--line'), ink3 = css('--text-3'), surface = css('--surface');
    const gx = svg.append('g').attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(xAxis).tickValues(xs).tickFormat(short(W)).tickSize(0).tickPadding(8));
    const gy = svg.append('g').attr('transform', `translate(${m.l},0)`)
      .call(d3.axisLeft(yS).ticks(4).tickSize(-(W - m.l - m.r)).tickFormat(axisFmt || yFmt));
    for (const g of [gx, gy]) {
      g.select('.domain').remove();
      g.selectAll('line').attr('stroke', grid);
      g.selectAll('text').attr('fill', ink3).attr('font-size', 12).attr('font-family', 'inherit');
    }
    const all = yearAxis(xs);
    for (const s of series) {
      const byX = new Map(s.pts.map((p) => [p.x, p]));
      const data = all.map((v) => byX.get(v) || { x: v, y: null });
      svg.append('path').datum(data).attr('fill', 'none').attr('stroke', s.color).attr('stroke-width', 2)
        .attr('stroke-linejoin', 'round').attr('stroke-linecap', 'round')
        .attr('d', d3.line().defined((p) => p.y != null).x((p) => x(p.x)).y((p) => yS(p.y)));
      svg.append('g').selectAll('circle').data(s.pts.filter((p) => p.y != null)).join('circle')
        .attr('cx', (p) => x(p.x)).attr('cy', (p) => yS(p.y)).attr('r', 3.5)
        .attr('fill', s.color).attr('stroke', surface).attr('stroke-width', 2);
    }
    const cross = svg.append('line').attr('y1', m.t).attr('y2', H - m.b).attr('stroke', ink3)
      .attr('stroke-opacity', 0.6).attr('visibility', 'hidden');
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b)
      .attr('fill', 'transparent')
      .on('pointermove', (ev) => {
        const [px] = d3.pointer(ev);
        const xv = xs.reduce((a, b) => (Math.abs(x(b) - px) < Math.abs(x(a) - px) ? b : a));
        cross.attr('x1', x(xv)).attr('x2', x(xv)).attr('visibility', 'visible');
        const lines = [[String(xv), '']];
        for (const s of series) {
          const p = s.pts.find((q) => q.x === xv);
          lines.push([p && p.y != null ? yFmt(p.y) : '–', s.name, s.color]);
          if (p && p.note) lines.push([p.note, '']);
        }
        showTip(ev, lines);
      })
      .on('pointerleave', () => { cross.attr('visibility', 'hidden'); hideTip(); });
  }
  function legend(id, series) {
    $(id).replaceChildren(...series.map((s) => {
      const sp = el('span');
      const k = el('i', 'v-swatch'); k.style.background = s.color; k.style.borderRadius = '2px';
      sp.append(k, document.createTextNode(s.name));
      return sp;
    }));
  }

  // ---------------------------------------------------------------- data helpers
  const ext = (s) => (s.gov || 0) + (s.other || 0) + (s.owners || 0);
  const fundsShare = (r) => (r.sources.funds != null && r.receipts ? r.sources.funds / r.receipts : null);
  function peerMedian(y, key) {
    const v = D.peer_rows.filter((p) => p.y === y && p.n !== HOME && p[key] != null).map((p) => p[key]);
    return v.length ? d3.median(v) : null;
  }
  const homePeer = (y) => D.peer_rows.find((p) => p.y === y && p.n === HOME) || {};

  // ---------------------------------------------------------------- sections
  function hero() {
    const last = audited().at(-1), y25 = Y(2025);
    const share = fundsShare(last);
    const med = peerMedian(last.year, 'funds_share');
    fill('#hero', [
      tile(`שולם בתב"רים ב-${last.year}`, fmtK(last.payments),
        [`${fmtN(100 * last.payments / last.regular_payments)}% נוסף על התקציב הרגיל`, `ב-2025: ${fmtK(y25.payments)}`]),
      tile('תב"רים פתוחים', fmtN(last.count_open),
        [`בסוף ${last.year}. תקציב מאושר: ${fmtK(last.approved_total, 0)}`]),
      tile('מקרנות הרשות', `${fmtN(100 * share)}%`,
        [`מהכסף שנכנס לתב"רים ב-${last.year}`, med != null ? `חציון רשויות דומות: ${fmtN(med)}%` : null]),
      tile('נשאר בקרנות', fmtK(last.funds.total.close),
        [`בסוף ${last.year}, לעומת ${fmtK(last.funds.total.open)} בתחילתה`,
          `ב-2025 נלקחה הלוואה של ${fmtK(y25.sources.loans, 0)}`]),
    ]);
  }

  function size() {
    const rows = D.years;
    const s = [
      { name: 'תקציב רגיל', color: css('--other'), vals: Object.fromEntries(rows.map((r) => [r.year, r.regular_payments])) },
      { name: 'תב"רים', color: css('--s1'), vals: Object.fromEntries(rows.map((r) => [r.year, r.payments])) },
    ];
    legend('#size-legend', s);
    const notes = Object.fromEntries(rows.map((r) => [r.year,
      `התב"רים: ${fmtN(100 * r.payments / r.regular_payments)}% מהתקציב הרגיל`]));
    barChart('#size-chart', s, { yFmt: (v) => fmtN(v / 1000, 1), axisFmt: (v) => fmtN(v / 1000), notes });
    const a = audited();
    const tot = d3.sum(a.filter((r) => r.year >= 2021), (r) => r.payments) + Y(2025).payments;
    fill('#size-kpis', [
      tile('שולם בתב"רים 2021–2025', fmtK(tot, 0), ['חמש שנים, כולל 2025 לפני ביקורת']),
      tile('תב"רים מול התקציב הרגיל', `${fmtN(100 * a.at(-1).payments / a.at(-1).regular_payments)}%`,
        [`ב-${a.at(-1).year}. ב-${a[0].year}: ${fmtN(100 * a[0].payments / a[0].regular_payments)}%`]),
      tile(`תב"רים שנפתחו עד סוף ${a.at(-1).year}`, fmtN(a.at(-1).count),
        [`${fmtN(a.at(-1).count_open)} מהם עדיין פתוחים`]),
    ]);
  }

  function sources() {
    const rows = D.years;
    const v = (f) => Object.fromEntries(rows.map((r) => [r.year, f(r.sources)]));
    const s = [
      { name: 'קרנות הרשות', color: css('--s1'), vals: v((x) => x.funds) },
      { name: 'ממשלה וגורמים חיצוניים', color: css('--s3'), vals: v((x) => ext(x)) },
      { name: 'הלוואות', color: css('--s2'), vals: v((x) => x.loans) },
      { name: 'תקציב רגיל ואחר', color: css('--other'), vals: v((x) => (x.regular || 0) + (x.rest || 0)) },
    ];
    legend('#sources-legend', s);
    const notes = { 2025: 'לפי הדוח הרבעוני, לא מבוקר' };
    barChart('#sources-chart', s, { stacked: true, yFmt: (x) => fmtN(x / 1000, 1), axisFmt: (x) => fmtN(x / 1000), notes });
    const a = audited(), last = a.at(-1), y25 = Y(2025);
    const sumF = d3.sum(a.filter((r) => r.year >= 2021), (r) => r.sources.funds) + y25.sources.funds;
    const sumAll = d3.sum(a.filter((r) => r.year >= 2021), (r) => r.receipts) + y25.sources.funds + ext(y25.sources)
      + y25.sources.loans + y25.sources.regular;
    const edu = last.ministries['משרד החינוך'];
    fill('#sources-kpis', [
      tile('מקרנות הרשות, 2021–2025', fmtK(sumF, 0), [`${fmtN(100 * sumF / sumAll)}% מכל מה שנכנס לתב"רים`]),
      tile(`ממשרדי הממשלה ב-${last.year}`, fmtK(last.sources.gov), [edu ? `מזה משרד החינוך: ${fmtK(edu)}` : null]),
      tile('הלוואות ב-2025', fmtK(y25.sources.loans, 0),
        [`יתרת ההלוואות לפירעון: ${fmtK(D.loans['2024'])} ← ${fmtK(D.loans['2025'])}`]),
    ]);
  }

  function funds() {
    const rows = audited().filter((r) => r.funds.total);
    const t = (f) => Object.fromEntries(rows.map((r) => [r.year, f(r.funds.total)]));
    const s = [
      { name: 'נכנס לקרנות', color: css('--s3'), vals: t((x) => x.in) },
      { name: 'הועבר לתב"רים', color: css('--s1'), vals: t((x) => x.to_tabar) },
      { name: 'הועבר לתקציב הרגיל', color: css('--s4'), vals: t((x) => x.to_regular) },
      { name: 'יתרה בסוף השנה', color: css('--s2'), vals: t((x) => x.close) },
    ];
    s[3].vals[2025] = Y(2025).funds.total.close;
    legend('#funds-legend', s);
    barChart('#funds-chart', s, { yFmt: (x) => fmtN(x / 1000, 1), axisFmt: (x) => fmtN(x / 1000),
      notes: { 2025: 'יתרה לפי הדוח הרבעוני, לא מבוקר' } });

    const lv = audited().filter((r) => r.levy);
    const ls = [
      { name: 'חיובים', color: css('--other'), vals: Object.fromEntries(lv.map((r) => [r.year, r.levy.charged])) },
      { name: 'נגבה', color: css('--s3'), vals: Object.fromEntries(lv.map((r) => [r.year, r.levy.collected])) },
    ];
    legend('#levy-legend', ls);
    barChart('#levy-chart', ls, { yFmt: (x) => fmtN(x / 1000, 1), axisFmt: (x) => fmtN(x / 1000) });

    const last = audited().at(-1), f = last.funds, prev = Y(last.year - 1).funds.total;
    const hs = f['השבחה'] || {};
    fill('#funds-kpis', [
      tile(`יצא מהקרנות ב-${last.year}`, fmtK(f.total.to_tabar + f.total.to_regular, 1),
        [`נכנס: ${fmtK(f.total.in)}`, `${fmtK(f.total.to_tabar)} לתב"רים, ${fmtK(f.total.to_regular)} לתקציב הרגיל`]),
      tile('יתרה בסוף השנה', fmtK(f.total.close), [`${prev.close ? `${fmtK(prev.close)} שנה קודם` : ''}`,
        `2025: ${fmtK(Y(2025).funds.total.close)}, לפי הדוח הרבעוני`]),
      tile(`נגבה היטל השבחה ב-${last.year}`, fmtK(last.levy.collected),
        [`${fmtN(100 * last.levy.collected / last.levy.charged)}% מהחיובים`, hs.to_regular ? `${fmtK(hs.to_regular)} ממנו הועברו לתקציב הרגיל` : null]),
    ]);

    const box = $('#funds-callout');
    box.replaceChildren(el('h3', null, 'מה רואים כאן'));
    const ul = el('ul');
    const y21 = Y(2021).funds.total;
    for (const txt of [
      `ב-2021 העבירה המועצה ${fmtK(y21.to_tabar, 0)} מהקרנות לתב"רים, והיתרה ירדה מ-${fmtK(y21.open, 0)} ל-${fmtK(y21.close, 0)}.`,
      `ב-${last.year} זה קרה שוב: ${fmtK(f.total.to_tabar, 0)} לתב"רים ו-${fmtK(f.total.to_regular, 0)} לתקציב הרגיל, ` +
        `והיתרה ירדה מ-${fmtK(f.total.open)} ל-${fmtK(f.total.close)}. הכסף שנצבר בקרנות נוצל.`,
      `ב-2025 נכנסו לתב"רים ${fmtK(Y(2025).sources.loans, 0)} מהלוואות, לעומת ${fmtK(last.sources.loans)} שנה קודם. ` +
        `יתרת ההלוואות של המועצה עלתה מ-${fmtK(D.loans['2024'])} ל-${fmtK(D.loans['2025'])}, והחזרן יבוא מהתקציב הרגיל בשנים הבאות.`,
      `מקרנות הפיתוח מותר להעביר לתקציב הרגיל סכום שמכסה את הוצאות התכנון וההנדסה (ועוד 15% תקורה). ` +
        `ב-${last.year} הועברו לתקציב הרגיל ${fmtK(f.total.to_regular)} מכל הקרנות, לעומת ${fmtK(Y(last.year - 1).funds.total.to_regular)} שנה קודם` +
        (hs.to_regular ? `. מזה ${fmtK(hs.to_regular)} מקרן היטל השבחה.` : '.'),
    ]) ul.append(el('li', null, txt));
    const src = el('p', 'note');
    const a1 = el('a', null, 'דוח מבקר המועצה על היטלי השבחה');
    a1.href = D.docs.audit_levy; a1.target = '_blank'; a1.rel = 'noopener';
    src.append('לקריאה נוספת: ', a1, '.');
    box.append(ul, src);
  }

  function where() {
    const ys = audited().filter((r) => Object.keys(r.domains).length).map((r) => r.year);
    if (!domYear) domYear = ys.at(-1);
    const btns = $('#dom-years');
    btns.replaceChildren(...ys.map((y) => {
      const b = el('button', null, String(y));
      b.type = 'button';
      b.setAttribute('aria-pressed', String(y === domYear));
      b.addEventListener('click', () => { domYear = y; where(); });
      return b;
    }));
    const r = Y(domYear);
    const entries = Object.entries(r.domains);
    const max = entries[0][1];
    const box = $('#dom-bars');
    box.replaceChildren(...entries.filter(([, v]) => v >= 50).map(([k, v]) => {
      const row = el('div', 'tb-bar');
      const bar = el('div', 'tb-bar-fill'); bar.style.width = `${(100 * v / max).toFixed(1)}%`;
      const track = el('div', 'tb-bar-track'); track.append(bar);
      row.append(el('span', 'tb-bar-l', k), track,
        el('span', 'tb-bar-v', `${fmtK(v)} · ${fmtN(100 * v / r.payments)}%`));
      return row;
    }));
    // תיק התב"רים הפתוחים
    const last = audited().filter((x) => x.portfolio).at(-1);
    $('#pf-year').textContent = String(last.year);
    const t = $('#pf-table');
    const head = el('tr');
    for (const h of ['תחום', 'תב"רים פתוחים', 'תקציב מאושר', 'שולם עד היום', 'שולם ב-' + last.year]) head.append(el('th', null, h));
    const thead = el('thead'); thead.append(head);
    const tb = el('tbody');
    const pf = Object.entries(last.portfolio).filter(([, v]) => v.approved).sort((a, b) => b[1].approved - a[1].approved);
    for (const [k, v] of pf) {
      const tr = el('tr');
      tr.append(el('td', null, k), el('td', null, fmtN(v.open)), el('td', null, fmtK(v.approved)),
        el('td', null, fmtK(v.spent)), el('td', null, fmtK(last.domains[k] || 0)));
      tb.append(tr);
    }
    const tr = el('tr', 'home');
    tr.append(el('td', null, 'סה"כ'), el('td', null, fmtN(last.count_open)), el('td', null, fmtK(last.approved_total)),
      el('td', null, fmtK(d3.sum(pf, ([, v]) => v.spent))), el('td', null, fmtK(last.payments)));
    tb.append(tr);
    t.replaceChildren(thead, tb);
  }


  // ---------------------------------------------------------------- של מי הכסף: שלושה זרמים
  // data/tabar_projects.json (tools/tabar_streams.py): כל תב"ר, וכל שקל בו בזרם אחד, לפי המקור וסוג התב"ר. בשקלים.
  let P = null;
  const STREAMS = [
    { k: 'own', name: 'כסף של המועצה', color: () => css('--s1'),
      text: 'קרנות הרשות (היטל השבחה, היטלי פיתוח, מכירת נכסים), התקציב הרגיל והלוואות. המליאה מחליטה עליו, ועליו הוויכוח הציבורי.' },
    { k: 'grant', name: 'מענקים לפרויקטים של המועצה', color: () => css('--s3'),
      text: 'משרדי הממשלה, מפעל הפיס, רמ"י ועוד, לבינוי, תכנון או ציוד שהמועצה עצמה מבצעת ומחזיקה. הכסף חיצוני, הפרויקט של המועצה.' },
    { k: 'through', name: 'תוכניות במימון חיצוני, וכסף שעובר דרך המועצה', color: () => css('--s4'),
      text: 'תוכניות ופעילויות שממומנות מבחוץ, ותב"רים לטובת גוף אחר. חלק מהן המועצה מפעילה בעצמה. בחלק, בית ספר, עמותה או קבוצת תושבים הגישו בקשה לקרן או לקול קורא בשם המועצה, והמועצה מקבלת את הכסף ומעבירה אותו הלאה: זה נרשם כתב"ר, אבל המועצה היא רק צינור. מהפרוטוקולים אי אפשר להבחין בין השניים.' },
    { k: 'unknown', name: 'המקור לא נאמר', color: () => css('--other'),
      text: 'החלטות שבהן הוקרא רק הסכום. רובן מ-2025–2026, כשהמועצה הפסיקה להעלות את טבלאות התב"רים לאתר.' },
  ];
  const stOf = (k) => STREAMS.find((x) => x.k === k);
  function streams() {
    if (!P) return;
    const tot = Object.fromEntries(STREAMS.map((x) => [x.k, d3.sum(P.projects, (p) => p.streams[x.k] || 0)]));
    const all = d3.sum(Object.values(tot));
    const box = $('#st-cards');
    box.replaceChildren(...STREAMS.map((x) => {
      const c = el('div', `st-card st-${x.k}`);
      c.style.setProperty('--c', x.color());
      const top = P.projects.filter((p) => (p.streams[x.k] || 0) > 0).sort((a, b) => b.streams[x.k] - a.streams[x.k]);
      c.append(el('h3', null, x.name), el('div', 'st-amt', fmtS(tot[x.k])),
        el('div', 'v-sub', `${fmtN(100 * tot[x.k] / all)}% ממה שאושר 2023–2026 · ${fmtN(top.length)} תב"רים`), el('p', null, x.text));
      if (x.k !== 'unknown') {
        const ul = el('ul', 'st-top');
        for (const p of top.slice(0, 4)) {
          const li = el('li');
          const b = el('button', 'linkish', p.name);
          b.type = 'button'; b.onclick = () => openProject(p);
          li.append(b, el('span', 'muted', ` ${fmtS(p.streams[x.k])}`));
          ul.append(li);
        }
        c.append(ul);
      }
      return c;
    }));
    const ys = Object.keys(P.years).map(Number);
    const series = STREAMS.map((x) => ({ name: x.name, color: x.color(),
      vals: Object.fromEntries(ys.map((y) => [y, Math.max(0, (P.years[y][x.k] || 0) / 1000)])) }));
    legend('#st-legend', series);
    barChart('#st-chart', series, { stacked: true, yFmt: (v) => fmtN(v / 1000, 1), axisFmt: (v) => fmtN(v / 1000),
      notes: { 2026: 'עד אוקטובר 2026' } });
    $('#st-rules').replaceChildren(...STREAMS.map((x) => {
      const li = el('li'); li.append(el('strong', null, `${x.name}: `), P.rules[x.k]); return li;
    }));
    // מה אפשר לדעת מהדוחות המבוקרים: רק כסף של המועצה מול כסף חיצוני
    const a = audited().filter((r) => r.year >= 2021);
    const own = (r) => (r.sources.funds || 0) + (r.sources.loans || 0) + (r.sources.regular || 0);
    const cb = $('#st-audited');
    cb.replaceChildren(el('h3', null, 'ומה אומרים הדוחות המבוקרים?'));
    const ul = el('ul');
    for (const r of a) {
      const o = own(r), e = ext(r.sources);
      ul.append(el('li', null, `${r.year}: נכנסו לתב"רים ${fmtK(r.receipts)}. ${fmtK(o)} (${fmtN(100 * o / r.receipts)}%) מכסף של המועצה ` +
        `(קרנות, הלוואות ותקציב רגיל), ו-${fmtK(e)} (${fmtN(100 * e / r.receipts)}%) מבחוץ.`));
    }
    cb.append(ul, el('p', 'note', 'הדוח המבוקר מפרט את המקורות, אבל לא מבחין בין מענק לפרויקט של המועצה לבין כסף שעובר דרכה לגוף אחר. ' +
      'כדי להפריד ביניהם צריך את רשימת התב"רים עם הגוף המבצע של כל אחד, וזו הבקשה הראשונה בסוף העמוד.'));
  }

  // ---------------------------------------------------------------- הזרימה בשנה אחת
  let flowYear = null;
  function flow() {
    const ys = audited().filter((r) => Object.keys(r.domains).length).map((r) => r.year);
    if (!ys.length) { $('#flow').hidden = true; return; }
    if (!flowYear) flowYear = ys.at(-1);
    $('#flow-years').replaceChildren(...ys.map((y) => {
      const b = el('button', null, String(y)); b.type = 'button';
      b.setAttribute('aria-pressed', String(y === flowYear));
      b.onclick = () => { flowYear = y; flow(); };
      return b;
    }));
    const r = Y(flowYear), sv = r.sources;
    const left = [
      { name: 'קרנות הרשות', v: sv.funds || 0, color: css('--s1') },
      { name: 'הלוואות', v: sv.loans || 0, color: css('--s2') },
      { name: 'ממשלה וגורמים חיצוניים', v: ext(sv), color: css('--s3') },
      { name: 'תקציב רגיל ואחר', v: (sv.regular || 0) + (sv.rest || 0), color: css('--other') },
    ].filter((n) => n.v > 0);
    const dom = Object.entries(r.domains).sort((a, b) => b[1] - a[1]);
    // תחומים קטנים מ-4% מצטרפים ל"עוד", כדי שלכל תווית יהיה מקום
    const domSum = d3.sum(dom, ([, v]) => v);
    const bigDom = dom.filter(([, v]) => v >= 0.04 * domSum).slice(0, 6);
    const right = bigDom.map(([k, v], i) => ({ name: k, v, color: css(['--s5', '--s6', '--s7', '--s8', '--s4', '--s2'][i]) }));
    const restV = domSum - d3.sum(bigDom, ([, v]) => v);
    if (restV > 0) right.push({ name: `עוד ${dom.length - bigDom.length} תחומים`, v: restV, color: css('--other') });
    const inSum = d3.sum(left, (n) => n.v), outSum = d3.sum(right, (n) => n.v);
    if (inSum > outSum) right.push({ name: 'נשאר בתב"רים לשנים הבאות', v: inSum - outSum, color: css('--line'), rest: true });
    else if (outSum > inSum) left.push({ name: 'ממה שנשאר משנים קודמות', v: outSum - inSum, color: css('--line'), rest: true });
    const host = $('#flow-chart');
    host.replaceChildren();
    const W = host.clientWidth || 700, narrow = W < 560, H = narrow ? 420 : 380;
    const svg = d3.select(host).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', W).attr('height', H);
    const total = Math.max(inSum, outSum), gap = 8, top = 10;
    const k = (H - top * 2 - gap * Math.max(left.length, right.length)) / total;
    const lw = narrow ? 92 : 150, nodeW = 12;
    const xL = W - lw - nodeW, xM = W / 2 - nodeW / 2, xR = lw;   // מימין לשמאל: מקורות מימין
    const place = (nodes) => { let y = top; for (const n of nodes) { n.y = y; n.h = Math.max(1, n.v * k); y += n.h + gap; } };
    place(left); place(right);
    const mid = { y: top + 10, h: total * k };
    const band = (x0, y0a, y0b, x1, y1a, y1b) => {
      const cx = (x0 + x1) / 2;
      return `M${x0},${y0a} C${cx},${y0a} ${cx},${y1a} ${x1},${y1a} L${x1},${y1b} C${cx},${y1b} ${cx},${y0b} ${x0},${y0b} Z`;
    };
    const g = svg.append('g');
    let my = mid.y;
    for (const n of left) {
      g.append('path').attr('class', 'flow-band').attr('fill', n.color).attr('d', band(xL, n.y, n.y + n.h, xM + nodeW, my, my + n.h))
        .on('pointermove', (ev) => showTip(ev, [[fmtK(n.v), n.name], [`${fmtN(100 * n.v / inSum)}% ממה שנכנס`, '']])).on('pointerleave', hideTip);
      my += n.h;
    }
    my = mid.y;
    for (const n of right) {
      g.append('path').attr('class', 'flow-band').attr('fill', n.color).attr('d', band(xM, my, my + n.h, xR + nodeW, n.y, n.y + n.h))
        .on('pointermove', (ev) => showTip(ev, [[fmtK(n.v), n.name], n.rest ? ['', ''] : [`${fmtN(100 * n.v / outSum)}% ממה ששולם`, '']])).on('pointerleave', hideTip);
      my += n.h;
    }
    g.append('rect').attr('class', 'flow-mid').attr('x', xM).attr('y', mid.y).attr('width', nodeW).attr('height', mid.h).attr('rx', 3);
    const label = (n, x, anchor) => {
      const t = g.append('text').attr('class', 'flow-label').attr('x', x).attr('y', n.y + n.h / 2).attr('text-anchor', anchor).attr('dy', '-0.1em');
      t.append('tspan').text(n.name.length > (narrow ? 14 : 26) ? n.name.slice(0, narrow ? 13 : 25) + '…' : n.name);
      t.append('tspan').attr('x', x).attr('dy', '1.15em').attr('class', 'flow-v').text(fmtK(n.v));
    };
    for (const n of left) { g.append('rect').attr('x', xL).attr('y', n.y).attr('width', nodeW).attr('height', n.h).attr('fill', n.color).attr('rx', 2); label(n, xL + nodeW + 6, 'start'); }
    for (const n of right) { g.append('rect').attr('x', xR).attr('y', n.y).attr('width', nodeW).attr('height', n.h).attr('fill', n.color).attr('rx', 2); label(n, xR - 6, 'end'); }
    g.append('text').attr('class', 'flow-label flow-mid-l').attr('x', xM + nodeW / 2).attr('y', mid.y + mid.h + 16).attr('text-anchor', 'middle').text(`תב"רים ${flowYear}`);
    $('#flow-note').textContent = `${flowYear}: נכנסו ${fmtK(inSum)}, שולמו ${fmtK(outSum)}. התחומים הם הפרקים של משרד הפנים בדוח המבוקר ` +
      '(נספח 1 לטופס 3), ולא שמות של פרויקטים. ב-2017, 2021 ו-2025 אין פירוט לפי תחום. הדוח לא מראה איזה מקור מימן איזה תחום, ' +
      'ולכן כל הכסף עובר דרך "תב"רים" שבאמצע.';
  }

  // ---------------------------------------------------------------- כרטיס תב"ר
  function openProject(p) {
    const body = $('#sheet-body');
    body.replaceChildren();
    body.append(el('p', 'path', `תב"ר ${p.num || '(בלי מספר)'} · ${P.types[p.kind]}`), el('h3', null, p.name));
    const big = el('div', 'big', fmtS(p.total));
    body.append(big, el('div', 'muted', `סך מה שאישרה המליאה ${p.first.slice(0, 4) === p.last.slice(0, 4) ? `ב-${p.first.slice(0, 4)}` : `מ-${p.first.slice(0, 4)} עד ${p.last.slice(0, 4)}`}` +
      ` (רק ההחלטות מ-2023; תב"ר ותיק יכול להיות גדול יותר)${p.missing ? `. ב-${p.missing} החלטות לא נאמר סכום` : ''}.`));
    const chips = el('div', 'st-chips');
    for (const [k, v] of Object.entries(p.streams)) {
      const c = el('span', 'st-chip', `${stOf(k).name}: ${fmtS(v)}`);
      c.style.setProperty('--c', stOf(k).color());
      chips.append(c);
    }
    body.append(chips);
    if (p.streams.through) body.append(el('p', 'flow', p.who ? `מבצע: ${p.who}. ${p.why}` : (p.outside
      ? 'בשם התב"ר מופיע גוף אחר. כנראה הכסף מועבר אליו, והמועצה היא הצינור.'
      : 'תוכנית או פעילות במימון חיצוני. אולי המועצה מפעילה אותה בעצמה, ואולי גוף אחר שהגיש את הבקשה בשמה. מהפרוטוקול אי אפשר לדעת.')));
    const t = el('table');
    const src = Object.entries(p.sources);
    if (src.length) {
      t.append(...src.map(([k, v]) => { const tr = el('tr'); tr.append(el('td', null, k), el('td', null, fmtS(v))); return tr; }));
      body.append(el('h4', 'sheet-chart-title', 'מקורות המימון'), t);
    }
    body.append(el('h4', 'sheet-chart-title', 'החלטות המליאה'));
    const ol = el('ol', 'st-acts');
    for (const a of p.acts) {
      const li = el('li');
      const link = el('a', null, a.date.split('-').reverse().join('/'));
      link.href = a.pdf + (a.page ? `#page=${a.page}` : ''); link.target = '_blank'; link.rel = 'noopener';
      li.append(link, ` · ${a.action}`, a.amount != null ? ` · ${a.amount < 0 ? '−' : ''}${fmtS(Math.abs(a.amount))}` : ' · בלי סכום',
        a.sources.length ? el('small', null, a.sources.map((s) => (s.amount ? `${s.src} ${fmtS(s.amount)}` : s.src)).join(' · ')) : '');
      if (a.note) li.title = a.note;
      ol.append(li);
    }
    body.append(ol, el('p', 'foot', 'הסכומים מההחלטות עצמן, לא מהביצוע בפועל. לחיצה על התאריך פותחת את הפרוטוקול.'));
    $('#sheet').hidden = false;
    $('#sheet-close').focus();
  }
  const closeSheet = () => { $('#sheet').hidden = true; };
  $('#sheet-close').addEventListener('click', closeSheet);
  $('#sheet').addEventListener('click', (e) => { if (e.target.id === 'sheet') closeSheet(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeSheet(); });
  const projectOf = (a) => P && P.projects.find((p) => p.num === a.num);
  // ---------------------------------------------------------------- approvals
  const fromFunds = (a) => (a.sources || []).some((s) => /קרנות/.test(s.src));
  function projects() {
    const A = D.approvals || [];
    const sec = $('#projects');
    if (!A.length) { sec.hidden = true; return; }
    // הקטנה נשמרת כסכום חיובי; בסיכומים ובתצוגה היא שלילית
    const amt = (a) => (a.amount == null ? null : a.action === 'הקטנה' ? -a.amount : a.amount);
    const byYear = d3.rollup(A, (v) => ({ n: v.length, sum: d3.sum(v, (a) => amt(a) || 0),
      missing: v.filter((a) => a.amount == null).length,
      funds: d3.sum(v, (a) => d3.sum((a.sources || []).filter((s) => /קרנות/.test(s.src)), (s) => s.amount || 0)) }),
    (a) => a.date.slice(0, 4));
    const yrs = [...byYear.keys()].sort();
    const meetings = new Set(A.map((a) => a.date)).size;
    const lastDate = A.map((a) => a.date).sort().at(-1);
    fill('#ap-kpis', [
      tile('החלטות תב"ר במליאה', fmtN(A.length), [`ב-${fmtN(meetings)} ישיבות, ${yrs[0]}–${yrs.at(-1)}`]),
      ...yrs.slice(-3).map((y) => {
        const b = byYear.get(y);
        return tile(`אושר ב-${y}${y === lastDate.slice(0, 4) ? ` (עד ${+lastDate.slice(5, 7)}/${y})` : ''}`, fmtS(b.sum), [
          `${fmtN(b.n)} החלטות${b.missing ? `, ב-${fmtN(b.missing)} מהן לא נאמר סכום` : ''}`,
          b.funds ? `מקרנות הרשות, כשנאמר במפורש: ${fmtS(b.funds)}` : null]);
      }),
    ]);
    const render = () => {
      const q = $('#ap-search').value.trim();
      const onlyF = $('#ap-funds').checked;
      const byAmt = $('#ap-sort').value === 'amount';
      const rows = A.filter((a) => (!onlyF || fromFunds(a))
        && (!q || `${a.num} ${a.name} ${(a.sources || []).map((s) => s.src).join(' ')}`.includes(q)))
        .sort(byAmt ? (a, b) => (amt(b) ?? -1e12) - (amt(a) ?? -1e12)
          : (a, b) => (b.date + b.num).localeCompare(a.date + a.num));
      const t = $('#ap-table');
      const head = el('tr');
      for (const h of ['תאריך', 'תב"ר', 'שם', 'החלטה', 'סכום', 'מקורות', 'סוג הכסף']) head.append(el('th', null, h));
      const thead = el('thead'); thead.append(head);
      const tb = el('tbody');
      const lim = render.all || q ? 400 : 30;
      for (const a of rows.slice(0, lim)) {
        const tr = el('tr');
        const src = (a.sources || []).map((s) => (s.amount ? `${s.src} ${fmtS(s.amount)}` : s.src)).join(' · ');
        const link = el('a', null, a.date.split('-').reverse().join('/'));
        link.href = a.pdf + (a.page ? `#page=${a.page}` : ''); link.target = '_blank'; link.rel = 'noopener';
        const td = el('td'); td.append(link);
        const pr = projectOf(a);
        const numTd = el('td'), nameTd = el('td');
        if (pr) {
          const b1 = el('button', 'linkish', a.num); b1.type = 'button'; b1.onclick = () => openProject(pr);
          const b2 = el('button', 'linkish', a.name); b2.type = 'button'; b2.onclick = () => openProject(pr);
          numTd.append(b1); nameTd.append(b2);
        } else { numTd.textContent = a.num || ''; nameTd.textContent = a.name; }
        const stTd = el('td', 'tb-st');
        if (pr) for (const k of Object.keys(pr.streams)) {
          const c = el('span', 'st-dot'); c.style.background = stOf(k).color(); c.title = stOf(k).name; stTd.append(c);
        }
        tr.append(td, numTd, nameTd, el('td', null, a.action || ''),
          el('td', null, a.amount != null ? (amt(a) < 0 ? `−${fmtS(a.amount)}` : fmtS(a.amount)) + (a.certain === false ? ' ?' : '') : '–'),
          el('td', 'tb-src', src), stTd);
        if (a.note) tr.title = a.note;
        if (a.certain === false) tr.classList.add('tb-unsure');
        tb.append(tr);
      }
      t.replaceChildren(thead, tb);
      const more = $('#ap-more');
      more.textContent = `${fmtN(rows.length)} שורות${rows.length > lim ? `, מוצגות ${lim} הראשונות` : ''}. ` +
        'הסכום הוא של ההחלטה עצמה (תב"ר חדש או ההגדלה), לא של כל התב"ר. לחיצה על התאריך פותחת את הפרוטוקול בעמוד ' +
        'הנכון. "?" מסמן סכום שלא נשמע או לא נכתב בבירור; ריחוף על השורה מציג הערה. ';
      if (rows.length > lim && !render.all) {
        const b = el('button', 'share sh-copy', `הצגת כל ${fmtN(rows.length)} השורות`);
        b.type = 'button';
        b.onclick = () => { render.all = true; render(); };
        more.append(b);
      }
    };
    $('#ap-search').oninput = render;
    $('#ap-funds').onchange = render;
    $('#ap-sort').onchange = render;
    render();
  }

  function peersSec() {
    const ys = [...new Set(D.peer_rows.map((p) => p.y))].sort();
    const two = (key, fmt, axis) => [
      { name: 'חציון רשויות דומות', color: css('--other'), pts: ys.map((y) => ({ x: y, y: peerMedian(y, key) })) },
      { name: HOME, color: css('--s1'), pts: ys.map((y) => ({ x: y, y: homePeer(y)[key] ?? null })) },
    ];
    lineChart('#pay-chart', two('pay_res'), { yFmt: (v) => `${fmtN(v)} ₪`, axisFmt: (v) => fmtN(v) });
    lineChart('#share-chart', two('funds_share'), { yFmt: (v) => `${fmtN(v)}%`, axisFmt: (v) => fmtN(v) });
  }

  function asks() {
    const items = [
      ['מי מבצע כל תב"ר, ולמי הכסף מועבר',
        'אבקש את רשימת כל התב"רים שנפתחו או הוגדלו בשנים 2023–2026, ולכל תב"ר: מספר, שם, התקציב המאושר ומקורות המימון, ' +
        'הגוף שהגיש את הבקשה לגורם המממן (המועצה עצמה, מוסד חינוך, עמותה, תאגיד עירוני, קבוצת תושבים וכו\'), הגוף שמבצע את הפרויקט ' +
        'בפועל, והסכומים שהמועצה העבירה מהתב"ר לגופים אחרים (שם הגוף, הסכום והתאריך). כמו כן אבקש את נוהל המועצה להגשת בקשות ' +
        'לקרנות ולקולות קוראים בשם המועצה על ידי גופים אחרים.'],
      ['רשימת התב"רים המלאה',
        'אבקש את רשימת כל התב"רים הפתוחים של המועצה נכון לסוף 2025, ולכל תב"ר: מספר, שם, תחום, שנת פתיחה, התקציב המאושר ' +
        'ומקורות המימון שאושרו (קרנות הרשות, משרדי ממשלה לפי משרד, הלוואות, אחר), הביצוע המצטבר בהוצאות ובהכנסות, ' +
        'והתב"רים שנסגרו ב-2024–2025 עם העודף או הגירעון הסופי של כל אחד.'],
      ['קרנות הרשות לפי קרן',
        'אבקש את התנועה בכל אחת מקרנות הרשות בשנים 2021–2025 (יתרת פתיחה, תקבולים, העברות לתב"רים, העברות לתקציב הרגיל, ' +
        'יתרת סגירה), כולל שמות הקרנות שמופיעות בביאור 5 לדוח המבוקר כ"קרנות אחרות", ואת הפירוט של ההעברות מכל קרן ' +
        'לפי מספר תב"ר.'],
      ['"פיתוח כלכלי" בתב"רים',
        'בדוח המבוקר לשנת 2024 (נספח 1 לטופס 3) שולמו 37.6 מיליון ₪ בתב"רים בתחום "פיתוח כלכלי", ותקציבם המאושר 97.6 ' +
        'מיליון ₪. אבקש את רשימת התב"רים שמסווגים בתחום הזה, עם התקציב, מקורות המימון והביצוע של כל אחד.'],
      ['ההלוואות של 2025',
        'אבקש פירוט של ההלוואות שהמועצה נטלה ב-2025 (כ-21 מיליון ₪ לפי הדוח הרבעוני): המלווה, הסכום, התנאים ותקופת ' +
        'ההחזר, אישור המליאה ומשרד הפנים, ואילו תב"רים הן מממנות.'],
      ['תוכנית פיתוח רב-שנתית',
        'אבקש את תוכנית הפיתוח (תוכנית העבודה לתקציבי פיתוח) של המועצה לשנים 2022–2026, כפי שפורסמו בעבר לשנים ' +
        '2014–2021, ואת תחזית ההכנסות של קרנות הרשות לשנים הקרובות.'],
    ];
    const ol = $('#asks');
    ol.replaceChildren(...items.map(([title, text]) => {
      const li = el('li');
      const btn = el('button', 'share sh-copy', 'העתקה');
      btn.type = 'button';
      btn.addEventListener('click', async () => {
        try { await navigator.clipboard.writeText(text); toast('הנוסח הועתק'); } catch { toast('לא הצלחתי להעתיק'); }
      });
      li.append(el('strong', null, title), el('p', null, text), btn);
      return li;
    }));
  }

  function toast(msg) {
    const t = $('#toast');
    t.textContent = msg; t.hidden = false;
    clearTimeout(toast.t); toast.t = setTimeout(() => { t.hidden = true; }, 2200);
  }

  function about() {
    $('#doc-summary').href = D.docs.summary_2025;
    $('#doc-q4').href = D.docs.q4_2025;
    const p = $('#plans');
    D.plans.forEach((pl, i) => {
      const a = el('a', null, String(pl.year));
      a.href = pl.url; a.target = '_blank'; a.rel = 'noopener';
      if (pl.total) a.title = `אומדן כולל: ${fmtK(pl.total, 0)}`;
      if (i) p.append(', ');
      p.append(a);
    });
    $('#peers').textContent = `רשויות דומות: ${D.peer_rule}: ${D.peers.join(', ')}.`;
  }

  function draw() {
    if (!D) return;
    hero(); streams(); flow(); size(); sources(); funds(); where(); peersSec();
  }

  Promise.all([fetch('data/tabar.json').then((r) => r.json()),
    fetch('data/tabar_projects.json').then((r) => (r.ok ? r.json() : null)).catch(() => null)]).then(([d, p]) => {
    D = d; P = p;
    if (!P) $('#streams').hidden = true;
    draw();
    projects();
    asks();
    about();
  });
  let t;
  window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(draw, 150); });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
})();
