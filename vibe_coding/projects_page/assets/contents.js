// Table of contents: each column cycles page order → א–ת → ת–א.
// The chosen order is remembered per browser; failing storage is harmless.
(function () {
    var MODES = ['page', 'az', 'za'];
    var LABELS = { page: 'סדר הדף', az: 'א–ת ↓', za: 'ת–א ↑' };
    var collator = new Intl.Collator(['he', 'en'], { numeric: true, sensitivity: 'base' });
    var cols = Array.prototype.slice.call(document.querySelectorAll('.toc-col'));
    var allBtn = document.querySelector('.toc-sort-all');

    function nameOf(li) { return li.querySelector('.toc-name').textContent.trim(); }

    function apply(col, mode) {
        var list = col.querySelector('.toc-list');
        var items = Array.prototype.slice.call(list.children);
        items.sort(function (a, b) {
            if (mode === 'page') return a.dataset.i - b.dataset.i;
            var c = collator.compare(nameOf(a), nameOf(b));
            return mode === 'az' ? c : -c;
        });
        items.forEach(function (li) { list.appendChild(li); });
        col.dataset.mode = mode;
        var btn = col.querySelector('.toc-sort');
        btn.textContent = LABELS[mode];
        btn.classList.toggle('sorted', mode !== 'page');
    }

    function save() {
        try {
            localStorage.setItem('toc-sort', JSON.stringify(cols.map(function (c) { return c.dataset.mode; })));
        } catch (e) {}
    }

    function syncAllBtn() {
        var allAz = cols.every(function (c) { return c.dataset.mode === 'az'; });
        allBtn.textContent = allAz ? 'חזרה לסדר הדף' : 'מיין הכל א–ת';
    }

    var saved = [];
    try { saved = JSON.parse(localStorage.getItem('toc-sort')) || []; } catch (e) {}
    cols.forEach(function (col, i) {
        apply(col, MODES.indexOf(saved[i]) >= 0 ? saved[i] : 'page');
        col.querySelector('.toc-sort').addEventListener('click', function () {
            apply(col, MODES[(MODES.indexOf(col.dataset.mode) + 1) % MODES.length]);
            syncAllBtn();
            save();
        });
    });
    syncAllBtn();

    allBtn.addEventListener('click', function () {
        var allAz = cols.every(function (c) { return c.dataset.mode === 'az'; });
        cols.forEach(function (c) { apply(c, allAz ? 'page' : 'az'); });
        syncAllBtn();
        save();
    });
})();
