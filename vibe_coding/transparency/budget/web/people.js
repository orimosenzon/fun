// כמה אנחנו, וכמה תקציב לכל תושב.
// התושבים: data/population.json (הלמ"ס, סוף כל שנה; 2026–2027 הערכה).
// התקציב לתושב: כל ההוצאות (או ההכנסות) של השנה, בלי מים וביוב, במחירי 2026, חלקי מספר התושבים בסוף השנה.
(async () => {
  const $ = (s) => document.querySelector(s);
  const get = (f) => fetch(`data/${f}`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const [pop, series, cpi, years] = await Promise.all([get('population.json'), get('series.json'), get('cpi.json'), get('years.json')]);
  if (!pop || !series || !cpi) { $('#people').hidden = true; return; }
  const REF = 2026, WATER = 'מים וביוב';
  const nf = new Intl.NumberFormat('he-IL');
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const isProp = (y) => (years || []).some((m) => m.year === y && m.proposal);
  const cpiOf = (y) => {
    if (cpi.annual[y]) return cpi.annual[y];
    const last = Math.max(...Object.keys(cpi.annual).map(Number));
    return cpi.annual[last] * (1 + (cpi.pi2027 || 0) / 100) ** (y - last);
  };
  const P = Object.entries(pop.years).map(([y, r]) => ({ y: +y, n: r.n, est: !!r.est, src: r.src }))
    .filter((r) => r.y >= 2012).sort((a, b) => a.y - b.y);
  const at = (y) => P.find((r) => r.y === y);
  const tip = $('#pop-tip');
  function placeTip(ev, html) {
    tip.innerHTML = html; tip.hidden = false;
    const box = $('#people .v-charts').getBoundingClientRect();
    let x = ev.clientX - box.left + 14; const y = ev.clientY - box.top + 14;
    if (x + tip.offsetWidth > box.width) x = ev.clientX - box.left - tip.offsetWidth - 14;
    tip.style.left = `${Math.max(0, x)}px`; tip.style.top = `${y}px`;
  }

  // ---------- הכותרות ----------
  const first = at(2013), lastReal = [...P].reverse().find((r) => !r.est);
  const grow = (lastReal.n / first.n - 1) * 100;
  $('#pop-lede').textContent = `מ-2013 ועד ${lastReal.y} גדלה המושבה מ-${nf.format(first.n)} ל-${nf.format(lastReal.n)} תושבים, גידול של ${Math.round(grow)}%.`;

  // ---------- תושבים ----------
  function drawPop() {
    const el = $('#pop-chart');
    const w = Math.max(280, el.clientWidth || 460), h = 240, m = { top: 18, right: 8, bottom: 26, left: 44 };
    const svg = d3.select(el).html('').append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('width', '100%')
      .attr('role', 'img').attr('aria-label', 'מספר התושבים בסוף כל שנה');
    const defs = svg.append('defs');
    defs.append('pattern').attr('id', 'pop-hatch').attr('patternUnits', 'userSpaceOnUse').attr('width', 6).attr('height', 6)
      .attr('patternTransform', 'rotate(45)').append('rect').attr('width', 2).attr('height', 6).attr('fill', css('--s1'));
    const x = d3.scaleBand().domain(P.map((r) => r.y)).range([m.left, w - m.right]).padding(0.22);
    const y = d3.scaleLinear().domain([0, d3.max(P, (r) => r.n) * 1.1]).nice(4).range([h - m.bottom, m.top]);
    const g = svg.append('g');
    g.append('g').attr('class', 'grid').selectAll('line').data(y.ticks(4)).join('line')
      .attr('x1', m.left).attr('x2', w - m.right).attr('y1', y).attr('y2', y);
    g.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.bottom})`)
      .call(d3.axisBottom(x).tickSizeOuter(0).tickFormat((d) => (w < 520 ? `'${String(d).slice(2)}` : d)));
    g.append('g').attr('class', 'axis').attr('transform', `translate(${m.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSize(0).tickPadding(6).tickFormat((v) => `${v / 1000} א׳`)).call((a) => a.select('.domain').remove());
    g.selectAll('rect.pop-bar').data(P).join('rect').attr('class', (r) => `pop-bar${r.est ? ' est' : ''}`)
      .attr('x', (r) => x(r.y)).attr('width', x.bandwidth()).attr('y', (r) => y(r.n)).attr('height', (r) => y(0) - y(r.n)).attr('rx', 3);
    // הגידול השנתי באחוזים, מעל כל עמודה
    g.selectAll('text.pop-growth').data(P.slice(1)).join('text').attr('class', 'pop-growth').attr('text-anchor', 'middle')
      .attr('x', (r) => x(r.y) + x.bandwidth() / 2).attr('y', (r) => y(r.n) - 4)
      .text((r) => (w < 520 ? '' : `+${((r.n / at(r.y - 1).n - 1) * 100).toFixed(1)}%`));
    g.selectAll('rect.hit').data(P).join('rect').attr('class', 'hit')
      .attr('x', (r) => x(r.y) - (x.step() - x.bandwidth()) / 2).attr('width', x.step()).attr('y', m.top).attr('height', h - m.bottom - m.top)
      .on('mousemove', (ev, r) => {
        const prev = at(r.y - 1);
        placeTip(ev, `<b>${r.y}</b><div>${nf.format(r.n)} תושבים${r.est ? ' (הערכה)' : ''}</div>` +
          (prev ? `<div class="muted">+${nf.format(r.n - prev.n)} מ-${prev.y} (${((r.n / prev.n - 1) * 100).toFixed(1)}%)</div>` : '') +
          `<div class="muted">${r.est ? r.src : 'הלמ"ס, סוף השנה'}</div>`);
      })
      .on('mouseleave', () => { tip.hidden = true; });
  }

  // ---------- תקציב לתושב ----------
  let side = 'e';
  function perCap(key) {
    const s = series.nodes[key];
    const wv = (series.nodes[`${key}|D|${WATER}`] || {}).v || [];
    return series.years.map((y, i) => {
      const p = at(y);
      if (!s || s.v[i] == null || !p) return null;
      const noWater = s.v[i] - (wv[i] || 0);
      const real = (v) => (v * cpiOf(REF)) / cpiOf(y) / p.n;
      return { y, all: real(s.v[i]), v: real(noWater), nom: noWater / p.n, est: p.est, prop: isProp(y), water: wv[i] || 0 };
    }).filter(Boolean);
  }
  function drawPerCap() {
    const el = $('#percap-chart');
    const D = perCap(side);
    const w = Math.max(280, el.clientWidth || 460), h = 240, m = { top: 18, right: 8, bottom: 26, left: 50 };
    const svg = d3.select(el).html('').append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('width', '100%')
      .attr('role', 'img').attr('aria-label', 'התקציב לתושב לאורך השנים');
    const x = d3.scalePoint().domain(D.map((d) => d.y)).range([m.left + 10, w - m.right - 10]);
    const y = d3.scaleLinear().domain([0, d3.max(D, (d) => Math.max(d.v, d.nom)) * 1.12]).nice(4).range([h - m.bottom, m.top]);
    const g = svg.append('g');
    g.append('g').attr('class', 'grid').selectAll('line').data(y.ticks(4)).join('line')
      .attr('x1', m.left).attr('x2', w - m.right).attr('y1', y).attr('y2', y);
    g.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.bottom})`)
      .call(d3.axisBottom(x).tickSizeOuter(0).tickFormat((d) => (w < 520 ? `'${String(d).slice(2)}` : d)));
    g.append('g').attr('class', 'axis').attr('transform', `translate(${m.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSize(0).tickPadding(6).tickFormat((v) => `${nf.format(v)} ₪`)).call((a) => a.select('.domain').remove());
    const line = (k) => d3.line().x((d) => x(d.y)).y((d) => y(d[k]));
    g.append('path').datum(D).attr('class', 'pc-line nom').attr('d', line('nom'));
    g.append('path').datum(D).attr('class', 'pc-line').attr('d', line('v'));
    g.selectAll('circle.pc-dot').data(D).join('circle').attr('class', (d) => `pc-dot${d.prop ? ' prop' : ''}`)
      .attr('cx', (d) => x(d.y)).attr('cy', (d) => y(d.v)).attr('r', 3.5);
    D.filter((d) => d.prop).forEach((d) => g.append('text').attr('class', 'prop-label').attr('text-anchor', 'middle')
      .attr('x', x(d.y)).attr('y', y(d.v) - 9).text('הצעה'));
    const step = D.length > 1 ? x(D[1].y) - x(D[0].y) : 40;
    g.selectAll('rect.hit').data(D).join('rect').attr('class', 'hit')
      .attr('x', (d) => x(d.y) - step / 2).attr('width', step).attr('y', m.top).attr('height', h - m.bottom - m.top)
      .on('mousemove', (ev, d) => placeTip(ev, `<b>${d.y}${d.prop ? ' · הצעה' : ''}</b>` +
        `<div>${nf.format(Math.round(d.v))} ₪ לתושב, במחירי ${REF}</div>` +
        `<div class="muted">${nf.format(Math.round(d.nom))} ₪ לתושב בשקלים של ${d.y}</div>` +
        (d.water > 1e6 ? `<div class="muted">בלי מים וביוב (עוד ${nf.format(Math.round((d.all - d.v)))} ₪ לתושב)</div>` : '') +
        (d.est ? '<div class="muted">מספר התושבים: הערכה</div>' : '')))
      .on('mouseleave', () => { tip.hidden = true; });
    $('#percap-title').textContent = `${side === 'e' ? 'ההוצאות' : 'ההכנסות'} לתושב, במחירי ${REF}`;
    return D;
  }

  function kpis() {
    const D = perCap('e');
    const a = D.find((d) => d.y === 2013), b = D.find((d) => d.y === REF), c = D.find((d) => d.prop);
    const tot = series.nodes.e, i13 = series.years.indexOf(2013), iR = series.years.indexOf(REF);
    const budGrow = (tot.v[iR] / tot.v[i13] - 1) * 100;
    const k = [
      [`תושבים ב-${lastReal.y}`, nf.format(lastReal.n), `+${Math.round(grow)}% מ-2013`],
      [`ההוצאות ב-${REF}`, `+${Math.round(budGrow)}%`, 'מ-2013, בשקלים של כל שנה'],
      [`הוצאה לתושב ב-${REF}`, `${nf.format(Math.round(b.v))} ₪`, `${b.v >= a.v ? '+' : '−'}${Math.abs(Math.round((b.v / a.v - 1) * 100))}% מ-2013, במחירים קבועים`],
    ];
    if (c) k.push([`בהצעה ל-${c.y}`, `${nf.format(Math.round(c.v))} ₪`, `${c.v >= b.v ? '+' : '−'}${Math.abs(((c.v / b.v - 1) * 100)).toFixed(1)}% מ-${REF} (הערכת תושבים ומדד)`]);
    $('#pop-kpis').innerHTML = k.map(([t, v, s]) => `<div class="v-tile"><div class="v-label">${t}</div><div class="v-value">${v}</div><div class="v-sub">${s}</div></div>`).join('');
  }

  function note() {
    const est = P.filter((r) => r.est).map((r) => r.y);
    $('#pop-note').innerHTML = `התושבים: <a href="${pop.source_url}" target="_blank" rel="noopener">הלמ"ס, קובץ היישובים</a> (סך הכל אוכלוסייה בסוף השנה).` +
      (est.length ? ` ל-${est.join(' ול-')} עוד אין נתון, והעמודות המפוספסות הן הערכה לפי הגידול הממוצע בשלוש השנים האחרונות (${pop.rate_est}% בשנה).` : '') +
      ` התקציב לתושב: בלי מים וביוב, שעברו בתקציב המועצה רק ב-2016–2025, ובמחירי ${REF} לפי מדד המחירים לצרכן.` +
      ' הקו המקווקו: אותו דבר בשקלים של כל שנה, בלי תיקון לאינפלציה.';
  }

  document.querySelectorAll('[data-pc]').forEach((b) => b.addEventListener('click', () => {
    side = b.dataset.pc;
    document.querySelectorAll('[data-pc]').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    drawPerCap();
  }));
  const draw = () => { drawPop(); drawPerCap(); };
  draw(); kpis(); note();
  let t;
  window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(draw, 150); });
})();
