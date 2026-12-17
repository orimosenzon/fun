// Views explorer. stats.json is written at deploy time by analytics.py, with a
// "daily" block: one array per project, a value per day since tracking began.
// The reader picks projects (rows of the table double as the legend), a range
// (presets or the brush on the navigator) and how to show it; everything is
// recomputed from the daily arrays. Without the file the section stays hidden.
(function () {
    var box = document.getElementById('stats');
    if (!box || !window.vcStats) return;
    var meta = JSON.parse(document.getElementById('stats-meta').textContent);
    var SVGNS = 'http://www.w3.org/2000/svg';
    // categorical slots, dark steps; a project keeps its slot while selected
    var COLORS = ['#287bc9', '#d95926', '#199e70', '#bf8300', '#d55181', '#499c13', '#9085e9', '#e66767'];
    var MAXSEL = COLORS.length, TOP = 10;
    var fmt = new Intl.NumberFormat('he-IL');
    var DAYS = ['ראשון', 'שני', 'שלישי', 'רביעי', 'חמישי', 'שישי', 'שבת'];
    var $ = function (s) { return box.querySelector(s); };
    var chartEl = $('.stats-chart'), navEl = $('.stats-nav'), tip = $('.stats-tip');
    var rowsEl = $('.stats-rows'), moreBtn = $('.stats-more'), toast = $('.stats-toast');

    var D, N, ANCH, SITE, USERS;   // dates, day count, projects with data, all views per day, visitors per day
    var st = { sel: null, slot: {}, i0: 0, i1: 0, preset: '30', gran: 'd', mode: 'v', log: false };
    var open = false, hover = null, geo = null;

    function load() {
        try {
            var s = JSON.parse(localStorage.getItem('stats-view') || '{}');
            ['sel', 'slot', 'preset', 'gran', 'mode', 'log'].forEach(function (k) { if (k in s) st[k] = s[k]; });
        } catch (e) {}
    }
    function save() {
        try {
            localStorage.setItem('stats-view', JSON.stringify({
                sel: st.sel, slot: st.slot, preset: st.preset, gran: st.gran, mode: st.mode, log: st.log }));
        } catch (e) {}
    }
    function el(tag, attrs, parent) {
        var e = document.createElementNS(SVGNS, tag);
        for (var k in attrs) e.setAttribute(k, attrs[k]);
        if (parent) parent.appendChild(e);
        return e;
    }
    function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return '&#' + c.charCodeAt(0) + ';'; }); }
    function day(i) { var p = D[i].split('-'); return new Date(+p[0], p[1] - 1, +p[2]); }
    function dm(i) { var d = day(i); return d.getDate() + '.' + (d.getMonth() + 1); }
    function sum(a, i0, i1) { var t = 0; for (var i = i0; i <= i1; i++) t += a[i] || 0; return t; }
    function color(a) { return COLORS[st.slot[a]]; }

    // ── range ──
    function applyPreset(p) {
        st.preset = p;
        st.i1 = N - 1;
        st.i0 = p === 'all' ? 0 : Math.max(0, N - +p);
    }

    // buckets of day indices inside the window: one per day, or per week
    // (Sunday to Saturday, the Israeli week), clipped to the window
    function buckets() {
        var out = [];
        for (var i = st.i0; i <= st.i1; i++) {
            if (st.gran === 'w' && out.length && day(i).getDay() !== 0) out[out.length - 1].b = i;
            else out.push({ a: i, b: i });
        }
        return out;
    }
    function series(arr, bs) {
        var acc = 0;
        return bs.map(function (k) {
            var v = sum(arr, k.a, k.b);
            if (st.mode === 'c') { acc += v; return acc; }
            return v;
        });
    }

    // ── y scale ──
    function niceStep(max, n) {
        var raw = max / n, p = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / p;
        return (r <= 1 ? 1 : r <= 2 ? 2 : r <= 2.5 ? 2.5 : r <= 5 ? 5 : 10) * p;
    }
    function yscale(max, h) {
        if (st.log) {
            var top = Math.log10(1 + Math.max(max, 9));
            var ticks = [0];
            for (var t = 1; t <= max * 1.0001 || ticks.length < 2; t *= 10) ticks.push(t);
            top = Math.max(top, Math.log10(1 + ticks[ticks.length - 1]));
            return { f: function (v) { return h - Math.log10(1 + v) / top * h; }, ticks: ticks };
        }
        var step = niceStep(Math.max(max, 4), 4), top2 = Math.ceil(Math.max(max, 1) / step) * step, tk = [];
        for (var v = 0; v <= top2 + 1e-9; v += step) tk.push(Math.round(v * 100) / 100);
        return { f: function (v) { return h - v / top2 * h; }, ticks: tk };
    }
    function short(v) { return v >= 10000 ? Math.round(v / 1000) + 'K' : v >= 1000 ? (v / 1000).toFixed(1).replace('.0', '') + 'K' : String(v); }

    // ── main chart ──
    function drawChart() {
        var W = chartEl.clientWidth || 600, narrow = W < 560;
        var H = narrow ? 230 : 300;
        var sel = st.sel.filter(function (a) { return SERIES[a]; });
        var labels = sel.length && sel.length <= 4 && !narrow;
        var m = { l: 40, r: labels ? 104 : 14, t: 12, b: 26 }, w = W - m.l - m.r, h = H - m.t - m.b;
        var bs = buckets(), n = bs.length;
        var data = sel.map(function (a) { return { a: a, v: series(SERIES[a], bs) }; });
        var max = 0;
        data.forEach(function (d) { d.v.forEach(function (v) { if (v > max) max = v; }); });
        var y = yscale(max, h);
        var x = function (k) { return n === 1 ? w / 2 : k / (n - 1) * w; };
        var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, role: 'img',
            'aria-label': 'צפיות לאורך זמן בפרויקטים שנבחרו' });
        var g = el('g', { transform: 'translate(' + m.l + ',' + m.t + ')' }, svg);
        y.ticks.forEach(function (t) {
            var yy = y.f(t);
            el('line', { x1: 0, x2: w, y1: yy, y2: yy, stroke: t === 0 ? 'var(--muted)' : 'var(--line)', 'stroke-width': 1 }, g);
            el('text', { x: -8, y: yy + 4, 'text-anchor': 'end' }, g).textContent = short(t);
        });
        // x labels: as many as fit, always the last
        var every = Math.max(1, Math.ceil(n / Math.max(2, Math.floor(w / 58))));
        for (var k = 0; k < n; k++) {
            if ((n - 1 - k) % every) continue;
            el('text', { x: x(k), y: h + 18, 'text-anchor': n === 1 ? 'middle' : k === 0 ? 'start' : k === n - 1 ? 'end' : 'middle' }, g)
                .textContent = st.gran === 'w' ? dm(bs[k].a) + '–' + dm(bs[k].b) : dm(bs[k].a);
        }
        // today is still running: its point is drawn dashed
        var partial = bs[n - 1].b === N - 1;
        data.forEach(function (d) {
            var c = color(d.a), pts = d.v.map(function (v, k) { return [x(k), y.f(v)]; });
            var line = function (p) { return 'M' + p.map(function (q) { return q[0].toFixed(1) + ',' + q[1].toFixed(1); }).join('L'); };
            if (n === 1) {
                el('circle', { cx: pts[0][0], cy: pts[0][1], r: 4.5, fill: c, stroke: 'var(--panel)', 'stroke-width': 2 }, g);
                return;
            }
            if (sel.length === 1) {
                var area = line(pts) + 'L' + x(n - 1) + ',' + h + 'L0,' + h + 'Z';
                var gid = 'sg-' + d.a.replace(/[^a-z0-9]/gi, '');
                var grad = el('linearGradient', { id: gid, x1: 0, y1: 0, x2: 0, y2: 1 }, el('defs', {}, svg));
                el('stop', { offset: 0, 'stop-color': c, 'stop-opacity': 0.32 }, grad);
                el('stop', { offset: 1, 'stop-color': c, 'stop-opacity': 0 }, grad);
                el('path', { d: area, fill: 'url(#' + gid + ')' }, g);
            }
            var solid = partial ? pts.slice(0, n - 1) : pts;
            if (solid.length > 1) el('path', { d: line(solid), fill: 'none', stroke: c, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, g);
            if (partial) el('path', { d: line(pts.slice(n - 2)), fill: 'none', stroke: c, 'stroke-width': 2, 'stroke-dasharray': '3 4', 'stroke-linecap': 'round' }, g);
        });
        // direct labels at the line ends, nudged apart so they never overlap
        if (labels && n > 1) {
            var ends = data.map(function (d) { return { d: d, y: y.f(d.v[n - 1]) }; }).sort(function (a, b) { return a.y - b.y; });
            for (var i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
            var over = ends.length ? ends[ends.length - 1].y - h : 0;
            if (over > 0) ends.forEach(function (e) { e.y -= over; });
            ends.forEach(function (e) {
                var mt = meta[e.d.a];
                el('circle', { cx: w + 8, cy: e.y, r: 3.5, fill: color(e.d.a) }, g);
                var t = el('text', { x: w + 15, y: e.y + 4, class: 'end-label' }, g);
                t.textContent = mt.name.length > 12 ? mt.name.slice(0, 11) + '…' : mt.name;
            });
        }
        var cross = el('g', { class: 'cross', visibility: 'hidden' }, g);
        el('line', { y1: 0, y2: h, stroke: '#64748b', 'stroke-width': 1, 'stroke-dasharray': '2 3' }, cross);
        data.forEach(function (d) { el('circle', { r: 4.5, fill: color(d.a), stroke: 'var(--panel)', 'stroke-width': 2, 'data-a': d.a }, cross); });
        el('rect', { x: -m.l, y: -m.t, width: W, height: H, fill: 'transparent', class: 'hit' }, g);
        chartEl.querySelector('svg') ? chartEl.replaceChild(svg, chartEl.querySelector('svg')) : chartEl.insertBefore(svg, tip);
        geo = { svg: svg, m: m, w: w, n: n, x: x, y: y, bs: bs, data: data, cross: cross, W: W };
        var empty = chartEl.querySelector('.stats-empty-chart');
        empty.hidden = sel.length > 0;
        if (hover !== null) showTip(Math.min(hover, n - 1)); else tip.hidden = true;
    }

    function showTip(k) {
        if (!geo || !geo.data.length) { tip.hidden = true; return; }
        hover = k;
        var px = geo.x(k);
        geo.cross.setAttribute('visibility', 'visible');
        geo.cross.querySelector('line').setAttribute('x1', px);
        geo.cross.querySelector('line').setAttribute('x2', px);
        geo.data.forEach(function (d) {
            var c = geo.cross.querySelector('circle[data-a="' + d.a + '"]');
            c.setAttribute('cx', px); c.setAttribute('cy', geo.y.f(d.v[k]));
        });
        var b = geo.bs[k], d0 = day(b.a);
        var head = st.gran === 'w' ? 'שבוע ' + dm(b.a) + '–' + dm(b.b) : 'יום ' + DAYS[d0.getDay()] + ', ' + dm(b.a);
        if (b.b === N - 1) head += ' (עד עכשיו)';
        if (st.mode === 'c') head += ' · מצטבר';
        var rows = geo.data.slice().sort(function (p, q) { return q.v[k] - p.v[k]; });
        tip.innerHTML = '<div class="stats-tip-date">' + head + '</div>' + rows.map(function (d) {
            return '<div class="stats-tip-row"><span class="stats-sw" style="--c:' + color(d.a) + '"></span>' +
                '<span>' + meta[d.a].icon + ' ' + esc(meta[d.a].name) + '</span><b>' + fmt.format(d.v[k]) + '</b></div>';
        }).join('');
        tip.hidden = false;
        var sx = geo.svg.getBoundingClientRect().width / geo.W, left = (geo.m.l + px) * sx;
        var tw = tip.offsetWidth, cw = chartEl.clientWidth;
        tip.style.left = Math.max(0, Math.min(cw - tw, left > cw / 2 ? left - tw - 14 : left + 14)) + 'px';
    }
    function hideTip() {
        hover = null;
        tip.hidden = true;
        if (geo) geo.cross.setAttribute('visibility', 'hidden');
    }
    function pointK(e) {
        var r = geo.svg.getBoundingClientRect(), sx = geo.W / r.width;
        var px = (e.clientX - r.left) * sx - geo.m.l;
        return geo.n === 1 ? 0 : Math.max(0, Math.min(geo.n - 1, Math.round(px / geo.w * (geo.n - 1))));
    }
    chartEl.addEventListener('pointermove', function (e) { if (geo) showTip(pointK(e)); });
    chartEl.addEventListener('pointerdown', function (e) { if (geo) showTip(pointK(e)); });
    chartEl.addEventListener('pointerleave', function (e) { if (e.pointerType === 'mouse') hideTip(); });
    chartEl.addEventListener('keydown', function (e) {
        if (!geo) return;
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
            var k = hover === null ? geo.n - 1 : hover + (e.key === 'ArrowRight' ? 1 : -1);
            showTip(Math.max(0, Math.min(geo.n - 1, k)));
            e.preventDefault();
        } else if (e.key === 'Escape') hideTip();
    });
    chartEl.addEventListener('blur', hideTip);

    // ── navigator: all site views per day, with a brush for the window ──
    var nav = null, drag = null;
    function drawNav() {
        var W = navEl.clientWidth || 600, H = 46, m = { l: 40, r: 14 }, w = W - m.l - m.r;
        var max = Math.max.apply(null, SITE.concat([1]));
        var x = function (i) { return N === 1 ? w / 2 : i / (N - 1) * w; };
        var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + (H + 14), height: H + 14 });
        var g = el('g', { transform: 'translate(' + m.l + ',0)' }, svg);
        var pts = SITE.map(function (v, i) { return x(i).toFixed(1) + ',' + (H - v / max * (H - 4)).toFixed(1); });
        el('path', { d: 'M0,' + H + 'L' + pts.join('L') + 'L' + x(N - 1) + ',' + H + 'Z', fill: 'rgba(241,87,36,.13)' }, g);
        el('path', { d: 'M' + pts.join('L'), fill: 'none', stroke: 'var(--accent)', 'stroke-width': 1.25 }, g);
        el('line', { x1: 0, x2: w, y1: H, y2: H, stroke: 'var(--muted)' }, g);
        el('text', { x: 0, y: H + 12, 'text-anchor': 'start' }, g).textContent = dm(0);
        el('text', { x: w, y: H + 12, 'text-anchor': 'end' }, g).textContent = dm(N - 1);
        // the window spans whole days: from the start of i0 to the end of i1
        var half = N > 1 ? w / (N - 1) / 2 : w / 2;
        var bx0 = Math.max(0, x(st.i0) - half), bx1 = Math.min(w, x(st.i1) + half);
        el('rect', { x: -m.l, y: 0, width: m.l, height: H, fill: 'transparent' }, g);
        el('rect', { x: 0, y: 0, width: bx0, height: H, fill: 'rgba(61,80,97,0.19)' }, g);
        el('rect', { x: bx1, y: 0, width: w - bx1, height: H, fill: 'rgba(61,80,97,0.19)' }, g);
        el('rect', { x: bx0, y: 0, width: bx1 - bx0, height: H, rx: 4, class: 'brush', 'data-h': 'move' }, g);
        [bx0, bx1].forEach(function (hx, j) {
            el('rect', { x: hx - 5, y: H / 2 - 13, width: 10, height: 26, rx: 4, class: 'handle', 'data-h': j ? 'b' : 'a' }, g);
        });
        navEl.innerHTML = '';
        navEl.appendChild(svg);
        nav = { svg: svg, m: m, w: w, W: W };
    }
    function navDay(e) {
        var r = nav.svg.getBoundingClientRect(), px = (e.clientX - r.left) * nav.W / r.width - nav.m.l;
        return Math.max(0, Math.min(N - 1, Math.round(px / nav.w * (N - 1))));
    }
    navEl.addEventListener('pointerdown', function (e) {
        if (!nav || N < 2) return;
        var h = e.target.getAttribute && e.target.getAttribute('data-h'), d = navDay(e);
        drag = { h: h || 'new', d0: d, i0: st.i0, i1: st.i1 };
        navEl.setPointerCapture(e.pointerId);
        if (!h) setWindow(d, d);
        e.preventDefault();
    });
    navEl.addEventListener('pointermove', function (e) {
        if (!drag) return;
        var d = navDay(e), dd = d - drag.d0;
        if (drag.h === 'move') {
            dd = Math.max(-drag.i0, Math.min(N - 1 - drag.i1, dd));
            setWindow(drag.i0 + dd, drag.i1 + dd);
        } else if (drag.h === 'a') setWindow(Math.min(d, drag.i1 - 1), drag.i1);
        else if (drag.h === 'b') setWindow(drag.i0, Math.max(d, drag.i0 + 1));
        else setWindow(Math.min(drag.d0, d), Math.max(drag.d0, d));
    });
    function endDrag() {
        if (!drag) return;
        drag = null;
        if (st.i1 - st.i0 < 1) setWindow(Math.max(0, st.i1 - 1), Math.max(st.i1, 1));
    }
    navEl.addEventListener('pointerup', endDrag);
    navEl.addEventListener('pointercancel', endDrag);
    function setWindow(a, b) {
        if (a === st.i0 && b === st.i1) return;
        st.i0 = a; st.i1 = b;
        // a window that still matches a preset keeps its button lit
        st.preset = b === N - 1 ? (a === 0 ? 'all' : ['7', '14', '30'].filter(function (p) { return N - +p === a; })[0] || null) : null;
        render();
    }

    // ── KPIs ──
    function kpis() {
        var len = st.i1 - st.i0 + 1, views = sum(SITE, st.i0, st.i1);
        var users = sum(USERS, st.i0, st.i1) / len;
        var peak = st.i0;
        for (var i = st.i0; i <= st.i1; i++) if (SITE[i] > SITE[peak]) peak = i;
        $('[data-k="views"]').textContent = fmt.format(views);
        $('[data-k="views-sub"]').textContent = fmt.format(Math.round(views / len)) + ' ביום בממוצע';
        $('[data-k="users"]').textContent = fmt.format(Math.round(users));
        $('[data-k="users-sub"]').textContent = 'מבקרים שונים ביום, בממוצע';
        $('[data-k="peak"]').textContent = fmt.format(SITE[peak]);
        var top = ANCH.slice().sort(function (a, b) { return SERIES[b][peak] - SERIES[a][peak]; })[0];
        $('[data-k="peak-sub"]').textContent = 'ב-' + dm(peak) + (top && SERIES[top][peak] ? ', בעיקר ' + meta[top].name : '');
        var c = $('[data-k="chg"]'), cs = $('[data-k="chg-sub"]');
        if (st.i0 - len >= 0) {
            var prev = sum(SITE, st.i0 - len, st.i0 - 1);
            c.innerHTML = change(views, prev);
            cs.textContent = 'מול ' + len + ' הימים שלפני (' + fmt.format(prev) + ')';
        } else {
            c.innerHTML = '<span>—</span>';
            cs.textContent = 'אין עוד תקופה קודמת להשוואה';
        }
    }
    function change(now, prev) {
        if (!prev) return now ? '<span class="stats-up">חדש</span>' : '<span>—</span>';
        var p = Math.round((now - prev) / prev * 100);
        return '<span class="' + (p > 0 ? 'stats-up' : p < 0 ? 'stats-down' : '') + '">' +
            (p > 0 ? '▲ ' : p < 0 ? '▼ ' : '') + fmt.format(Math.abs(p)) + '%</span>';
    }

    // ── table: ranking for the window, and the picker for the chart ──
    function spark(arr) {
        var a = arr.slice(st.i0, st.i1 + 1), mx = Math.max.apply(null, a.concat([1])), n = a.length;
        var pts = a.map(function (v, i) {
            return (n === 1 ? 48 : i / (n - 1) * 94 + 1).toFixed(1) + ',' + (22 - v / mx * 20).toFixed(1);
        });
        return pts.join(' ');
    }
    function drawTable() {
        var len = st.i1 - st.i0 + 1;
        var rows = ANCH.map(function (a) {
            return { a: a, v: sum(SERIES[a], st.i0, st.i1), p: st.i0 - len >= 0 ? sum(SERIES[a], st.i0 - len, st.i0 - 1) : null };
        }).sort(function (p, q) { return q.v - p.v || q.p - p.p; });
        var active = rows.filter(function (r) { return r.v > 0 || st.sel.indexOf(r.a) >= 0; });
        var shown = open ? rows : active.slice(0, TOP);
        st.sel.forEach(function (a) {   // a selected project is always visible in the table
            if (!shown.some(function (r) { return r.a === a; })) shown.push(rows.filter(function (r) { return r.a === a; })[0]);
        });
        rowsEl.innerHTML = shown.map(function (r, i) {
            var mt = meta[r.a], on = st.sel.indexOf(r.a) >= 0, c = on ? color(r.a) : '#475569';
            return '<li class="stats-row" role="button" tabindex="0" aria-pressed="' + on + '" data-a="' + esc(r.a) + '" style="--c:' + c + '">' +
                '<span class="stats-check">' + (on ? '✓' : '') + '</span>' +
                '<span class="stats-icon">' + mt.icon + '</span>' +
                '<span class="stats-name"><span>' + esc(mt.name) + (mt.sub ? ' <small>' + esc(mt.sub) + '</small>' : '') + '</span>' +
                '<a href="#' + esc(r.a) + '" title="לכרטיס של הפרויקט" aria-label="לכרטיס של ' + esc(mt.name) + '">↗</a>' +
                (PAGES[r.a] ? '<button type="button" class="stats-expand" aria-expanded="' + !!expanded[r.a] + '">' +
                    (expanded[r.a] ? 'הסתר דפים ▴' : 'דפים ▾') + '</button>' : '') + '</span>' +
                '<svg class="stats-spark" viewBox="0 0 96 24" aria-hidden="true"><polyline points="' + spark(SERIES[r.a]) +
                '" fill="none" stroke="' + c + '" stroke-width="1.5" stroke-linejoin="round"/></svg>' +
                '<span class="stats-num">' + fmt.format(r.v) + '</span>' +
                '<span class="stats-chg">' + (r.p === null ? '—' : change(r.v, r.p)) + '</span></li>' +
                (PAGES[r.a] && expanded[r.a] ? pagesList(r.a, c === '#475569' ? '#818cf8' : c) : '');
        }).join('');
        var rest = rows.length - shown.length;
        moreBtn.hidden = !open && rest <= 0;
        moreBtn.textContent = open ? 'הצג רק את הפעילים' : 'עוד ' + rest + ' פרויקטים';
        $('.stats-table-sum').textContent = 'צפיות ב-' + len + (len === 1 ? ' יום' : ' ימים') + ' · לחיצה על שורה מוסיפה או מורידה מהגרף';
    }
    // ── top pages of a site with its own analytics (pardespedia), for the window ──
    var PAGES = {}, SITES = {}, expanded = {};
    function pagesList(a, c) {
        var top = PAGES[a].map(function (p) { return { t: p.t, u: p.u, v: sum(p.v, st.i0, st.i1) }; })
            .filter(function (p) { return p.v > 0; })
            .sort(function (p, q) { return q.v - p.v; }).slice(0, 15);
        if (!top.length) return '<li class="stats-pages"><span class="stats-pages-empty">אין צפיות בטווח הזה</span></li>';
        var mx = top[0].v;
        return '<li class="stats-pages" style="--c:' + c + '"><ol>' + top.map(function (p) {
            return '<li><a href="' + esc((SITES[a] || '') + p.u) + '" target="_blank" rel="noopener" title="' + esc(p.t) + '">' + esc(p.t) + '</a>' +
                '<span class="bar" style="width:' + Math.max(4, p.v / mx * 100).toFixed(0) + '%"></span>' +
                '<span class="n">' + fmt.format(p.v) + '</span></li>';
        }).join('') + '</ol></li>';
    }
    function toggle(a) {
        var i = st.sel.indexOf(a);
        if (i >= 0) { st.sel.splice(i, 1); delete st.slot[a]; }
        else {
            if (st.sel.length >= MAXSEL) {
                toast.textContent = 'עד ' + MAXSEL + ' פרויקטים בגרף בבת אחת. הורד אחד כדי להוסיף.';
                clearTimeout(toggle.t); toggle.t = setTimeout(function () { toast.textContent = ''; }, 3500);
                return;
            }
            st.sel.push(a);
            assign(a);
        }
        save(); render();
    }
    function assign(a) {
        var used = st.sel.map(function (s) { return st.slot[s]; });
        if (st.slot[a] === undefined || used.filter(function (u) { return u === st.slot[a]; }).length > 1)
            for (var k = 0; k < MAXSEL; k++) if (used.indexOf(k) < 0) { st.slot[a] = k; break; }
    }
    rowsEl.addEventListener('click', function (e) {
        if (e.target.closest('a')) return;
        var x = e.target.closest('.stats-expand');
        if (x) { var xa = x.closest('.stats-row').dataset.a; expanded[xa] = !expanded[xa]; drawTable(); return; }
        var r = e.target.closest('.stats-row');
        if (r) toggle(r.dataset.a);
    });
    rowsEl.addEventListener('keydown', function (e) {
        if (e.target.closest('.stats-expand,a')) return;   // the button's own click handles it
        var r = e.target.closest('.stats-row');
        if (r && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            var a = r.dataset.a;
            toggle(a);
            var again = rowsEl.querySelector('.stats-row[data-a="' + a + '"]');
            if (again) again.focus();
        }
    });
    moreBtn.addEventListener('click', function () { open = !open; drawTable(); });
    function pickTop(k) {
        var len = st.i1 - st.i0 + 1;
        st.sel = ANCH.slice().sort(function (a, b) { return sum(SERIES[b], st.i0, st.i1) - sum(SERIES[a], st.i0, st.i1); })
            .filter(function (a) { return sum(SERIES[a], st.i0, st.i1) > 0; }).slice(0, k);
        st.slot = {};
        st.sel.forEach(function (a, i) { st.slot[a] = i; });
        save(); render();
    }
    $('[data-act="top"]').addEventListener('click', function () { pickTop(5); });
    $('[data-act="clear"]').addEventListener('click', function () { st.sel = []; st.slot = {}; save(); render(); });

    // ── toolbar ──
    box.querySelectorAll('.stats-seg').forEach(function (seg) {
        seg.addEventListener('click', function (e) {
            var b = e.target.closest('button');
            if (!b) return;
            var k = seg.dataset.k, v = b.dataset.v;
            if (k === 'preset') applyPreset(v);
            else if (k === 'log') st.log = v === '1';
            else st[k] = v;
            save(); render();
        });
    });
    function syncTools() {
        box.querySelectorAll('.stats-seg').forEach(function (seg) {
            var k = seg.dataset.k, cur = k === 'log' ? (st.log ? '1' : '0') : st[k];
            seg.querySelectorAll('button').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.v === cur); });
        });
        var len = st.i1 - st.i0 + 1;
        $('.stats-range-label').textContent = dm(st.i0) + ' – ' + dm(st.i1) + ' · ' + len + (len === 1 ? ' יום' : ' ימים');
    }

    var SERIES;
    function render() { syncTools(); kpis(); drawChart(); drawNav(); drawTable(); }

    box.closest('dialog').addEventListener('opened', function () { if (SERIES) render(); });
    window.vcStats.then(function (s) {
        if (!s || !s.daily || !s.daily.dates || !s.daily.dates.length) return;
        D = s.daily.dates; N = D.length;
        SERIES = {};
        Object.keys(s.daily.apps).forEach(function (a) { if (meta[a]) SERIES[a] = s.daily.apps[a]; });
        ANCH = Object.keys(SERIES);
        PAGES = s.daily.pages || {}; SITES = s.sites || {};
        USERS = s.daily.users || D.map(function () { return 0; });
        SITE = D.map(function (_, i) {
            var t = (s.daily.home[i] || 0) + (s.daily.other[i] || 0);
            for (var a in s.daily.apps) t += s.daily.apps[a][i] || 0;
            return t;
        });
        load();
        if (st.preset) applyPreset(st.preset); else applyPreset('30');
        if (st.sel) {
            st.sel = st.sel.filter(function (a) { return SERIES[a]; }).slice(0, MAXSEL);
            st.sel.forEach(assign);
        }
        var up = new Date(s.updated);
        $('.stats-updated').textContent = 'עודכן ' +
            up.toLocaleString('he-IL', { day: 'numeric', month: 'numeric', hour: '2-digit', minute: '2-digit' });
        box.hidden = false;
        if (!st.sel) pickTop(5); else render();
        document.querySelectorAll('[href="#stats"]').forEach(function (a) { a.hidden = false; });
        document.getElementById('stats-status').hidden = true;
        var w = box.clientWidth;
        if ('ResizeObserver' in window) new ResizeObserver(function () {
            if (box.clientWidth !== w) { w = box.clientWidth; drawChart(); drawNav(); }
        }).observe(box);
    }).catch(function () {
        document.getElementById('stats-status').textContent = 'נתוני הצפייה אינם זמינים כעת.';
    });
})();
