// One rotating stage moves between the main page and its expanded dialog.
(function () {
    var stage = document.getElementById('stage');
    if (!stage) return;
    var slides = JSON.parse(document.getElementById('stage-data').textContent);
    var inner = stage.querySelector('.stage-inner');
    var faces = Array.prototype.slice.call(stage.querySelectorAll('.stage-face'));
    var pills = Array.prototype.slice.call(stage.querySelectorAll('.stage-pill'));
    var strip = stage.querySelector('.stage-pills');
    var count = stage.querySelector('.stage-count b');
    var caption = stage.querySelector('.stage-caption');
    var playBtn = stage.querySelector('.stage-play');
    var motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    var reduce = motion.matches;
    var home = stage.parentNode, dialog = document.getElementById('slideshow');
    var progress = stage.querySelector('.stage-progress'), clock;
    var inView = false;
    var SPEEDS = [15, 12, 10, 8, 6.5, 5, 4, 3, 2.5];  // seconds per project, slow to fast
    var DWELL = 6500, ROLL = reduce ? 0 : 900;
    var slider = stage.querySelector('.stage-speed input');
    var speedOut = stage.querySelector('.stage-speed-out');
    var n = slides.length, idx = 0, front = 0, rot = 0, busy = false;
    var playing = !reduce, hold = false, visible = false, timer = null;

    function fill(k, s) {
        var face = faces[k];
        face.className = 'stage-face stage-face-' + k + ' ' + s.theme;
        face.href = s.href;
        if (s.ext) { face.target = '_blank'; face.rel = 'noopener'; }
        else { face.removeAttribute('target'); face.removeAttribute('rel'); }
        var img = face.querySelector('img');
        img.src = s.img;
        img.alt = 'צילום מסך של ' + s.name;
        face.querySelector('.stage-icon').textContent = s.icon;
        var name = face.querySelector('.stage-name');
        name.textContent = s.name + ' ';
        if (s.sub) {
            var small = document.createElement('small');
            small.textContent = s.sub;
            name.appendChild(small);
        }
        face.querySelector('.stage-lead').textContent = s.lead;
        return img;
    }

    function preload(i) { if (visible) new Image().src = slides[(i + n) % n].img; }

    function mark(scroll) {
        pills.forEach(function (p, i) {
            if (i === idx) p.setAttribute('aria-current', 'true');
            else p.removeAttribute('aria-current');
        });
        faces.forEach(function (f, k) {
            f.tabIndex = k === front ? 0 : -1;
            if (k === front) f.removeAttribute('aria-hidden');
            else f.setAttribute('aria-hidden', 'true');
        });
        count.textContent = idx + 1;
        if (stage.dataset.project !== slides[idx].anchor) {
            // The compact caption stays on the stationary control bar during a turn.
            caption.href = faces[front].href;
            caption.target = faces[front].target;
            caption.rel = faces[front].rel;
            caption.replaceChildren(faces[front].querySelector('.stage-name').cloneNode(true));
            caption.title = caption.textContent.trim();
            stage.dataset.project = slides[idx].anchor;
            stage.dispatchEvent(new CustomEvent('stagechange', {detail: slides[idx].anchor}));
        }
        if (!scroll || !dialog.open) return;
        // scroll only the strip, never the page: autoplay runs while the
        // reader may be further down
        var pr = pills[idx].getBoundingClientRect(), sr = strip.getBoundingClientRect();
        strip.scrollBy({ left: pr.left + pr.width / 2 - (sr.left + sr.width / 2), behavior: reduce ? 'auto' : 'smooth' });
    }

    function go(j, dir) {
        j = (j + n) % n;
        if (j === idx || busy) return;
        if (!dir) dir = j > idx ? 1 : -1;
        var k = (front + dir + 3) % 3;
        var img = fill(k, slides[j]);
        busy = true;
        // wait (briefly) for the picture, so the face does not roll in empty
        var ready = img.decode ? img.decode() : Promise.resolve();
        Promise.race([ready, new Promise(function (r) { setTimeout(r, 600); })])
            .catch(function () {})
            .then(function () {
                rot -= dir * 120;
                inner.style.setProperty('--rot', rot + 'deg');
                var focused = document.activeElement === faces[front];
                front = k; idx = j;
                mark(true);
                if (focused) faces[front].focus({preventScroll:true});
                preload(j + 1); preload(j - 1);
                setTimeout(function () { busy = false; }, ROLL);
            });
    }

    function schedule() {
        clearTimeout(timer);
        if (clock) clock.cancel();
        if (!playing || hold || !visible || document.hidden) return;
        if (!reduce && !dialog.open && progress.animate) {
            clock = progress.animate([{transform:'scaleX(0)'}, {transform:'scaleX(1)'}],
                                     {duration:DWELL, fill:'forwards'});
        }
        timer = setTimeout(function () { go(idx + 1, 1); schedule(); }, DWELL);
    }
    function step(dir) { go(idx + dir, dir); schedule(); }

    function setPlaying(on) {
        playing = on;
        playBtn.querySelector('.stage-play-icon').textContent = on ? '❚❚' : '▶';
        playBtn.querySelector('.stage-play-text').textContent = on ? 'עצור' : 'הפעל';
        playBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
        playBtn.setAttribute('aria-label', on ? 'עצור החלפה אוטומטית' : 'הפעל החלפה אוטומטית');
        slider.parentNode.classList.toggle('off', !on);
        schedule();
    }

    stage.querySelector('.stage-next').addEventListener('click', function () { step(1); });
    stage.querySelector('.stage-prev').addEventListener('click', function () { step(-1); });
    playBtn.addEventListener('click', function () { setPlaying(!playing); });

    // speed: remembered per browser; failing storage just means the default
    function setSpeed(i, save) {
        i = Math.max(0, Math.min(SPEEDS.length - 1, i | 0));
        slider.value = i;
        DWELL = SPEEDS[i] * 1000;
        speedOut.textContent = 'כל ' + SPEEDS[i] + ' שניות';
        slider.setAttribute('aria-valuetext', speedOut.textContent);
        if (save) { try { localStorage.setItem('stage-speed', i); } catch (e) {} }
    }
    try { var saved = localStorage.getItem('stage-speed'); } catch (e) {}
    setSpeed(saved === null || saved === undefined ? 4 : +saved, false);
    slider.addEventListener('input', function () {
        setSpeed(+slider.value, true);
        if (!playing) setPlaying(true); else schedule();
    });
    pills.forEach(function (p) {
        p.addEventListener('click', function () { go(pills.indexOf(p)); schedule(); });
    });

    // Pinned projects ("pin", from stage_first/stage_second) stay in front;
    // the rest follow by views in the last 30 days, ties keeping build order.
    // The build already sorted by its own copy of the stats; this catches up
    // with the deploy's fresher one without moving the slide on screen.
    function resort(apps) {
        var cur = slides[idx];
        if (busy) return;
        var views = function (s) { var a = apps[s.anchor]; return a ? a[1] || 0 : 0; };
        var rest = slides.filter(function (s) { return !s.pin; })
            .map(function (s, i) { return [s, i]; })
            .sort(function (a, b) { return views(b[0]) - views(a[0]) || a[1] - b[1]; })
            .map(function (x) { return x[0]; });
        var order = slides.filter(function (s) { return s.pin; }).concat(rest);
        pills = order.map(function (s) { return pills[slides.indexOf(s)]; });
        pills.forEach(function (p, i) { p.dataset.i = i; strip.appendChild(p); });
        slides = order;
        idx = slides.indexOf(cur);
        mark(false);
        preload(idx + 1); preload(idx - 1);
    }
    if (window.vcStats) window.vcStats.then(function (s) { resort(s.apps || {}); }).catch(function () {});
    document.addEventListener('keydown', function (e) {
        if ((!dialog.open && !stage.contains(e.target)) || e.target === slider || e.altKey || e.ctrlKey || e.metaKey) return;
        if (e.key === 'ArrowRight') { step(1); e.preventDefault(); }
        else if (e.key === 'ArrowLeft') { step(-1); e.preventDefault(); }
    });

    // swipe: dragging the picture to the left brings in the next one from
    // the right, the way the roll goes
    var flip = stage.querySelector('.stage-flip'), x0 = null, y0 = 0, dragged = false;
    flip.addEventListener('pointerdown', function (e) { x0 = e.clientX; y0 = e.clientY; dragged = false; });
    flip.addEventListener('pointerup', function (e) {
        if (x0 === null) return;
        var dx = e.clientX - x0, dy = e.clientY - y0;
        x0 = null;
        if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy)) { dragged = true; step(dx < 0 ? 1 : -1); }
    });
    flip.addEventListener('pointercancel', function () { x0 = null; });
    flip.addEventListener('dragstart', function (e) { e.preventDefault(); });
    faces.forEach(function (f) {
        f.addEventListener('click', function (e) { if (dragged) { e.preventDefault(); dragged = false; } });
    });

    // Hold the scene while the visitor reads a slide or picks a project.
    var nav = stage.querySelector('.stage-nav');
    [flip, caption].forEach(function (item) {
        item.addEventListener('mouseenter', function () {
            if (!dialog.open && matchMedia('(hover:hover)').matches) { hold = true; schedule(); }
        });
        item.addEventListener('mouseleave', function () { hold = false; schedule(); });
    });
    nav.addEventListener('mouseenter', function () { hold = true; schedule(); });
    nav.addEventListener('mouseleave', function () { hold = false; schedule(); });
    // keyboard focus holds it too, but not a mouse click (the clicked button
    // keeps focus) and not the autoplay controls, which would pause it the
    // moment someone presses play
    stage.addEventListener('focusin', function (e) {
        var t = e.target;
        hold = !t.closest('.stage-auto') && (!t.matches || t.matches(':focus-visible'));
        schedule();
    });
    stage.addEventListener('focusout', function (e) {
        if (!stage.contains(e.relatedTarget)) { hold = false; schedule(); }
    });
    function visibility() {
        var show = dialog.open || (inView && !document.querySelector('dialog[open]'));
        var entered = show && !visible;
        visible = show;
        if (entered) { preload(idx + 1); preload(idx - 1); }
        schedule();
    }
    new IntersectionObserver(function (entries) {
        inView = entries[0].intersectionRatio >= .28;
        visibility();
    }, {threshold: .28}).observe(home);
    document.addEventListener('visibilitychange', visibility);
    motion.addEventListener('change', function () {
        reduce = motion.matches;
        ROLL = reduce ? 0 : 900;
        if (reduce) setPlaying(false);
    });
    document.querySelectorAll('dialog').forEach(function (panel) {
        panel.addEventListener('opened', visibility);
        panel.addEventListener('close', visibility);
    });
    dialog.addEventListener('opened', function () {
        if (stage.parentNode === dialog) return;
        home.style.height = home.offsetHeight + 'px';
        dialog.appendChild(stage);
        hold = false;
        mark(true);
        schedule();
    });
    dialog.addEventListener('close', function () {
        if (dialog.open) return;
        home.appendChild(stage);
        home.style.height = '';
        hold = false;
        visibility();
    });
    mark(false);
    setPlaying(playing);
})();
