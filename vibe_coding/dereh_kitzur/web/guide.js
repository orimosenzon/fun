/* Guide - the audio guide: a spoken minute about a place, by its side.
 *
 * Every pardespedia place carries a clip in Hebrew and one in English, made by
 * build_audio.py: a script written for the ear out of the place's full
 * article, read by a synthetic voice, and kept as a file. Nothing is
 * synthesised on the phone and nothing is paid for per listen; a clip is a
 * static mp3, named by a hash of the text that was spoken.
 *
 * Three ways in:
 *   the place's own pane   "האזנה", for anyone, anywhere, at a desk included
 *   the guide              switched on from the button on the map, it watches
 *                          where the walker is and offers the clip of a place
 *                          they come near (or plays it, if they asked for
 *                          that), provided the place's layer is on
 *   around me              the nearest places with a clip, in the guide's
 *                          sheet, for when the GPS is vague or the pin is
 *
 * What is offered and when is decided in guide_core.js, which has no page
 * under it and is tested in Node. This file is the sound, the buttons and
 * the GPS.
 *
 * The index (data/audio.json in the data repo) says which place has which
 * clip; without it this whole file stays out of sight, so the app may ship
 * before the clips do. The clips come from the worker (/audio/…), the scripts
 * as text from the data repo, fetched the first time somebody asks to read.
 *
 * Reads app.js's globals (here, drawMe, select, byId, selectedId, showDetail,
 * escapeHtml, locate) when called, never while loading: app.js loads last.
 */
'use strict';

const Guide = (() => {

  const K_PREF = 'dk.guide.v1';
  const el = (id) => document.getElementById(id);

  /* `?audio=<base>` on localhost points at clips on this machine, before they
   * are in the bucket: python3 serve.py, then
   *   ?local&audio=/dereh_kitzur/.cache/audio/out/                           */
  const onLocalhost = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
  const BASE = (typeof window.DK_AUDIO === 'string' && window.DK_AUDIO) ||
    (onLocalhost && new URLSearchParams(location.search).get('audio')) ||
    `${Store.WORKER}/audio/`;

  const LANGS = { he: 'עברית', en: 'English' };

  const state = {
    index: null,          // data/audio.json, once it has arrived
    texts: {},            // lang -> Promise of {id: script}
    pref: { lang: 'he', auto: false, heard: {} },
    on: false,            // the guide is watching where the walker is
    stopWatch: null,
    fix: null,            // {lat, lng, accuracy}
    cur: null,            // {id, name, lang, secs}: what the player holds
    offer: null,          // {item, d}: offered, not yet played
    snoozed: {},          // id -> when it was offered and walked past
    showText: false,
    failed: ''            // why the last clip did not play
  };

  let audio = null;       // one element for ever: a phone lets an element that
                          // was once started by a finger start again without one
  let tone = null;        // the AudioContext of the chime

  const log = (line) => {
    if (typeof Native !== 'undefined' && Native.isApp) {
      Native.log(`${new Date().toLocaleTimeString('en-GB', { hour12: false })} G ${line}`);
    }
  };

  /* ---------- what is remembered on this phone ---------- */

  function loadPref() {
    try {
      const got = JSON.parse(localStorage.getItem(K_PREF) || '{}');
      if (LANGS[got.lang]) state.pref.lang = got.lang;
      state.pref.auto = !!got.auto;
      state.pref.heard = GuideCore.prune(got.heard || {});
    } catch (err) { /* private mode: the defaults */ }
  }

  function savePref() {
    try { localStorage.setItem(K_PREF, JSON.stringify(state.pref)); } catch (err) { /* same */ }
  }

  /* ---------- the index ---------- */

  const has = (id) => !!(state.index && state.index.items[id]);

  /** A place's clip in the wanted language, or in the other one when that is
   *  all there is: {lang, name, secs}. */
  function clipOf(id, lang) {
    const entry = state.index && state.index.items[id];
    if (!entry) return null;
    const use = entry[lang] ? lang : Object.keys(entry)[0];
    return { lang: use, name: entry[use][0], secs: entry[use][1] };
  }

  /** The places that can be offered: on a layer that is switched on, pinned,
   *  and with a clip. */
  function items() {
    if (!state.index || typeof Layers === 'undefined') return [];
    return Layers.visibleWaypoints().filter((p) => p.lat != null && has(p.id));
  }

  function script(id, lang) {
    if (!state.texts[lang]) {
      state.texts[lang] = fetch(`${Store.RAW}data/audio_${lang}.json`)
        .then((r) => (r.ok ? r.json() : { texts: {} }))
        .then((doc) => doc.texts || {})
        .catch(() => { state.texts[lang] = null; return {}; });
    }
    return state.texts[lang].then((texts) => texts[id] || '');
  }

  /* ---------- the player ---------- */

  function player() {
    if (audio) return audio;
    audio = new Audio();
    audio.preload = 'auto';
    audio.addEventListener('timeupdate', paintBar);
    audio.addEventListener('play', paint);
    audio.addEventListener('pause', paint);
    audio.addEventListener('ended', () => {
      if (state.cur) markHeard(state.cur.id);
      log(`ended ${state.cur && state.cur.id}`);
      paint();
      // Under the guide the bar steps aside by itself, so the next place can
      // be offered; somebody who pressed play at a desk keeps it to replay.
      if (state.on) setTimeout(() => { if (audio.ended) { state.cur = null; paint(); look(); } }, 4000);
    });
    audio.addEventListener('error', () => {
      if (!state.cur || !audio.src || audio.src.startsWith('blob:')) return;
      state.failed = 'ההקלטה לא נטענה. צריך חיבור לרשת.';
      log(`error ${state.cur.id} ${audio.error && audio.error.code}`);
      paint();
    });
    return audio;
  }

  const playing = () => !!(audio && state.cur && !audio.paused && !audio.ended);

  function markHeard(id) {
    state.pref.heard[id] = Date.now();
    savePref();
  }

  /** Play a place's clip. `auto` is the guide starting it without a finger;
   *  where the phone refuses that, the clip stays as an offer to press. */
  function play(id, opts = {}) {
    const clip = clipOf(id, opts.lang || state.pref.lang);
    const item = typeof byId === 'function' ? byId(id) : null;
    if (!clip) return;
    const a = player();
    state.cur = { id, name: (item && item.name) || '', lang: clip.lang, secs: clip.secs };
    state.failed = '';
    if (state.offer && state.offer.item.id === id) state.offer = null;
    a.src = `${BASE}${clip.lang}/${clip.name}.mp3`;
    a.currentTime = 0;
    const started = a.play();
    if (started && started.catch) {
      started.catch((err) => {
        log(`play refused ${id} ${err && err.name}`);
        if (opts.auto && item) {                     // back to an offer somebody can press
          state.cur = null;
          state.offer = { item, d: state.fix ? GuideCore.distance(state.fix, item) : 0 };
        } else if (err && err.name !== 'AbortError') {
          state.failed = 'ההקלטה לא התחילה. אפשר לנסות שוב.';
        }
        paint();
      });
    }
    log(`play ${id} ${clip.lang}${opts.auto ? ' auto' : ''}`);
    Store.stat('listen');
    session();
    if (state.showText) paintScript();
    paint();
  }

  function toggle() {
    if (!state.cur) { if (state.offer) play(state.offer.item.id); return; }
    const a = player();
    if (a.ended) { a.currentTime = 0; a.play().catch(() => {}); }
    else if (a.paused) a.play().catch(() => {});
    else a.pause();
  }

  /** The × on the bar: stop what plays, or wave away what was offered. */
  function close() {
    if (state.cur) {
      if (audio) audio.pause();
      state.cur = null;
    } else if (state.offer) {
      markHeard(state.offer.item.id);                // "not this one" is an answer too
      state.offer = null;
    }
    state.showText = false;
    state.failed = '';
    paint();
  }

  function back(seconds = 15) {
    if (audio && state.cur) audio.currentTime = Math.max(0, audio.currentTime - seconds);
  }

  function setLang(lang) {
    if (!LANGS[lang] || lang === state.pref.lang) return;
    state.pref.lang = lang;
    savePref();
    if (state.cur) {
      const was = playing();
      const id = state.cur.id;
      if (was) play(id); else { state.cur = null; play(id); player().pause(); }
    }
    paint();
    paintSheet();
  }

  /** The lock screen and the buttons on a pair of earphones. */
  function session() {
    if (!('mediaSession' in navigator) || !state.cur) return;
    try {
      navigator.mediaSession.metadata = new MediaMetadata({
        title: state.cur.name,
        artist: 'דרך קיצור · מדריך קולי',
        artwork: [{ src: new URL('icon-192.png', location.href).href, sizes: '192x192', type: 'image/png' },
                  { src: new URL('icon-512.png', location.href).href, sizes: '512x512', type: 'image/png' }]
      });
      const set = (name, fn) => { try { navigator.mediaSession.setActionHandler(name, fn); } catch (err) { /* not on this phone */ } };
      set('play', () => player().play().catch(() => {}));
      set('pause', () => player().pause());
      set('seekbackward', () => back(15));
      set('stop', close);
    } catch (err) { /* a browser without MediaMetadata */ }
  }

  /* ---------- the guide: watching where the walker is ---------- */

  /** A phone only lets a page start sound from a finger. Switching the guide
   *  on is that finger: play a twentieth of a second of silence on the one
   *  element, and what the guide starts later is allowed. */
  function unlock() {
    const a = player();
    if (state.cur) return;
    const n = 2205, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
    const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
    str(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); str(8, 'WAVEfmt ');
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, 44100, true); v.setUint32(28, 88200, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, 'data'); v.setUint32(40, n * 2, true);
    a.src = URL.createObjectURL(new Blob([buf], { type: 'audio/wav' }));
    a.play().catch(() => {});
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx && !tone) tone = new Ctx();
      if (tone && tone.state === 'suspended') tone.resume();
    } catch (err) { /* no chime, then */ }
  }

  /** Two soft notes: a place is near. */
  function chime() {
    if (navigator.vibrate) { try { navigator.vibrate(120); } catch (err) { /* desktop */ } }
    if (!tone) return;
    try {
      const t = tone.currentTime;
      [[660, 0], [880, 0.16]].forEach(([hz, at]) => {
        const osc = tone.createOscillator(), gain = tone.createGain();
        osc.type = 'sine'; osc.frequency.value = hz;
        gain.gain.setValueAtTime(0.0001, t + at);
        gain.gain.exponentialRampToValueAtTime(0.18, t + at + 0.03);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + at + 0.32);
        osc.connect(gain).connect(tone.destination);
        osc.start(t + at); osc.stop(t + at + 0.35);
      });
    } catch (err) { /* silence is fine */ }
  }

  function onFix(pos) {
    const c = pos.coords;
    state.fix = { lat: c.latitude, lng: c.longitude, accuracy: c.accuracy };
    // The dot on the map and "X מ׳ ממך" are app.js's, and follow the walk.
    if (typeof drawMe === 'function') {
      here = { lat: c.latitude, lng: c.longitude };
      drawMe();
    }
    look();
    if (!el('guide-sheet').hidden) paintNear();
  }

  /** Decide, on the latest fix, whether something is to be offered. */
  function look() {
    if (!state.on || !state.fix) return;
    if (state.offer && GuideCore.gone(state.fix, state.offer.item)) {
      state.snoozed[state.offer.item.id] = Date.now();
      log(`walked past ${state.offer.item.id}`);
      state.offer = null;
      paint();
    }
    if (state.offer) {                               // still near: keep its distance fresh
      state.offer.d = GuideCore.distance(state.fix, state.offer.item);
      paintBar();
      return;
    }
    const found = GuideCore.offer({
      here: state.fix, accuracy: state.fix.accuracy, items: items(),
      heard: state.pref.heard, snoozed: state.snoozed,
      busy: !!state.cur && !player().ended
    });
    if (!found) return;
    log(`offer ${found.item.id} ${Math.round(found.d)}m acc=${Math.round(state.fix.accuracy || 0)}`);
    state.offer = found;
    chime();
    if (state.pref.auto) play(found.item.id, { auto: true });
    paint();
  }

  async function enable() {
    if (state.on) return;
    unlock();
    // The clips are the pardespedia places'. With that layer off the guide
    // would walk the whole moshava and never say a word.
    let lit = false;
    if (!items().length && typeof Layers !== 'undefined') lit = Layers.turnOn(Layers.PLACES_ID);
    state.on = true;
    state.lit = lit;
    // Only a refusal ends the watch. "No fix just now" is what a phone says
    // inside a building or under trees, and a guide that switched itself off
    // there would be off for the rest of the walk without a word.
    const fail = (err) => {
      const code = err && (err.code || err.message);
      log(`watch error ${code}`);
      if (!err || (err.code !== 1 && err.code !== 'NOT_AUTHORIZED')) return;
      state.failed = 'אין גישה למיקום. צריך לאשר אותה כדי שהמדריך ידע מה לידך.';
      disable();
    };
    try {
      if (typeof Native !== 'undefined' && Native.isApp) {
        // The app's own watcher goes on behind a notification with the screen
        // off and the phone in a pocket; a page's stops with the screen.
        state.stopWatch = await Native.watchWalk(onFix, fail, {
          title: 'דרך קיצור: המדריך הקולי פעיל',
          message: 'המדריך ממשיך גם כשהמסך כבוי. לחץ כדי לחזור.'
        });
      } else if (navigator.geolocation) {
        const id = navigator.geolocation.watchPosition(onFix, fail,
          { enableHighAccuracy: true, maximumAge: 5000, timeout: 30000 });
        state.stopWatch = () => navigator.geolocation.clearWatch(id);
      } else {
        state.failed = 'הדפדפן הזה לא יודע לאתר מיקום.';
        disable();
        return;
      }
    } catch (err) {
      state.failed = 'המעקב אחרי המיקום לא התחיל.';
      log(`watch failed ${err && err.message}`);
      disable();
      return;
    }
    if (!state.on) { if (state.stopWatch) state.stopWatch(); state.stopWatch = null; return; }
    log('guide on');
    Store.stat('guide');
    paint();
    paintSheet();
  }

  function disable() {
    if (state.stopWatch) { try { state.stopWatch(); } catch (err) { /* already gone */ } }
    state.stopWatch = null;
    state.on = false;
    state.offer = null;
    log('guide off');
    paint();
    paintSheet();
  }

  /* ---------- the button and the bar on the map ---------- */

  const far = (d) => (d < 1000 ? `${Math.round(d)} מ׳` : `${(d / 1000).toFixed(1)} ק"מ`);

  const ICON = {
    play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>',
    pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 5h4v14H6zm8 0h4v14h-4z"/></svg>',
    again: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5V2L7 6l5 4V7a5 5 0 11-5 5H5a7 7 0 107-7z"/></svg>',
    ear: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a9 9 0 00-9 9v6a3 3 0 003 3h2v-8H5v-1a7 7 0 0114 0v1h-3v8h2a3 3 0 003-3v-6a9 9 0 00-9-9z"/></svg>'
  };

  function paintBar() {
    const bar = el('guide-bar');
    if (!bar || bar.hidden) return;
    const a = audio;
    if (state.cur) {
      const total = (a && isFinite(a.duration) && a.duration) || state.cur.secs || 0;
      const at = a ? a.currentTime : 0;
      el('gb-name').textContent = state.cur.name;
      el('gb-sub').textContent = state.failed ||
        `${GuideCore.clock(at)} / ${GuideCore.clock(total)} · ${LANGS[state.cur.lang]}`;
      el('gb-fill').style.width = total ? `${Math.min(100, (at / total) * 100)}%` : '0%';
      el('gb-play').innerHTML = a && a.ended ? ICON.again : playing() ? ICON.pause : ICON.play;
      el('gb-play').setAttribute('aria-label', playing() ? 'השהה' : 'נגן');
    } else if (state.offer) {
      const clip = clipOf(state.offer.item.id, state.pref.lang);
      el('gb-name').textContent = state.offer.item.name;
      el('gb-sub').textContent = state.failed ||
        `${far(state.offer.d)} ממך · ${GuideCore.clock(clip ? clip.secs : 0)} · לחץ ▶ כדי לשמוע`;
      el('gb-fill').style.width = '0%';
      el('gb-play').innerHTML = ICON.play;
      el('gb-play').setAttribute('aria-label', 'נגן');
    }
  }

  function paint() {
    const fab = el('guide-fab'), bar = el('guide-bar');
    if (!fab || !bar) return;
    const ready = !!state.index;
    const busy = ready && !!(state.cur || state.offer);
    bar.hidden = !busy;
    fab.hidden = !ready || busy;
    fab.classList.toggle('on', state.on);
    el('guide-fab-txt').textContent = state.on ? 'המדריך פעיל' : 'מדריך קולי';
    bar.classList.toggle('offer', !state.cur && !!state.offer);
    document.body.classList.toggle('guide-busy', busy);
    if (busy) {
      el('gb-acts').hidden = !state.cur;
      el('gb-lang').textContent = state.pref.lang === 'he' ? 'English' : 'עברית';
      el('gb-text').classList.toggle('on', state.showText);
      if (!state.cur || !state.showText) el('gb-script').hidden = true;
      paintBar();
    }
    paintDetail();
  }

  function paintScript() {
    const box = el('gb-script');
    if (!state.cur || !state.showText) { box.hidden = true; return; }
    const { id, lang } = state.cur;
    box.hidden = false;
    box.dir = lang === 'he' ? 'rtl' : 'ltr';
    box.textContent = '…';
    script(id, lang).then((text) => {
      if (!state.cur || state.cur.id !== id || state.cur.lang !== lang) return;
      box.textContent = text || 'הטקסט לא נטען.';
    });
  }

  /* ---------- the place's own pane ---------- */

  /** The "האזנה" button of a place that has a clip; empty for one that has not. */
  function detailBlock(it) {
    const clip = it && clipOf(it.id, state.pref.lang);
    if (!clip) return '';
    return `<div class="acts guide-acts">
      <button class="act act-listen" data-guide="${escapeHtml(it.id)}">${ICON.ear}
        <span class="lbl"><b data-guide-lbl>האזנה</b>
          <span class="hint">דקה על המקום, בעברית או באנגלית · ${GuideCore.clock(clip.secs)}</span></span>
      </button></div>`;
  }

  function wireDetail(it, root) {
    const btn = root.querySelector('[data-guide]');
    if (!btn) return;
    btn.addEventListener('click', () => {
      if (state.cur && state.cur.id === it.id) toggle(); else play(it.id);
    });
    paintDetail();
  }

  function paintDetail() {
    const btn = document.querySelector('#detail [data-guide]');
    if (!btn) return;
    const mine = state.cur && state.cur.id === btn.dataset.guide;
    btn.classList.toggle('playing', !!mine && playing());
    btn.querySelector('[data-guide-lbl]').textContent = mine && playing() ? 'השהה' : 'האזנה';
  }

  /* ---------- the sheet: the guide's switch, its settings, what is near ---------- */

  function paintNear() {
    const box = el('guide-near');
    if (!box) return;
    const from = state.fix || (typeof here !== 'undefined' ? here : null);
    if (!from) {
      box.innerHTML = `<p class="guide-none">כדי לראות מה קרוב אליך צריך לדעת איפה אתה.</p>
        <button class="big-act ghost" data-guide-act="locate"><b>איפה אני?</b></button>`;
      return;
    }
    const near = GuideCore.around(from, items(), 10);
    if (!near.length) {
      box.innerHTML = `<p class="guide-none">אין מקום עם הקלטה בטווח של ${
        (GuideCore.AROUND_M / 1000).toLocaleString('he-IL')} ק"מ ממך.</p>`;
      return;
    }
    box.innerHTML = near.map(({ item, d }) => {
      const clip = clipOf(item.id, state.pref.lang);
      const mine = state.cur && state.cur.id === item.id && playing();
      return `<button class="guide-row${mine ? ' playing' : ''}" data-guide-play="${escapeHtml(item.id)}">
        <span class="guide-row-ic">${mine ? ICON.pause : ICON.play}</span>
        <span class="guide-row-txt"><b>${escapeHtml(item.name)}</b>
          <small>${far(d)}${item.approx ? ' · מיקום מקורב' : ''} · ${GuideCore.clock(clip.secs)}${
            state.pref.heard[item.id] ? ' · נשמע' : ''}</small></span>
      </button>`;
    }).join('');
  }

  function paintSheet() {
    const card = el('guide-card');
    if (!card || el('guide-sheet').hidden) return;
    const n = state.index ? Object.keys(state.index.items).length : 0;
    const dark = typeof Layers !== 'undefined' && !items().length;
    const inBrowser = !(typeof Native !== 'undefined' && Native.isApp);
    card.innerHTML = `
      <header class="sheet-head">
        <h2>מדריך קולי</h2>
        <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
      </header>
      <p class="sheet-lead">דקה של סיפור על ${n} מקומות במושבה, בעברית או באנגלית.
        כשהמדריך פעיל ומתקרבים למקום שיש עליו הקלטה, הוא מציע לשמוע אותה.
        אפשר גם להאזין מכל מקום: בכרטיס של כל מקום יש כפתור האזנה.</p>
      ${state.failed && !state.cur && !state.offer ? `<p class="guide-warn">${escapeHtml(state.failed)}</p>` : ''}
      <button class="view-sw guide-sw${state.on ? ' on' : ''}" role="switch" aria-checked="${state.on}" data-guide-act="power">
        <span>המדריך פעיל<small>עוקב אחרי המיקום ומציע מקומות קרובים</small></span>
        <i class="view-tg" aria-hidden="true"></i>
      </button>
      <button class="view-sw guide-sw${state.pref.auto ? ' on' : ''}" role="switch" aria-checked="${state.pref.auto}" data-guide-act="auto">
        <span>לנגן לבד כשמתקרבים<small>בלי ללחוץ, למי שהולך עם אוזניות</small></span>
        <i class="view-tg" aria-hidden="true"></i>
      </button>
      <div class="guide-langs" role="group" aria-label="שפת ההקלטות">
        ${Object.keys(LANGS).map((l) => `<button class="guide-lang${l === state.pref.lang ? ' on' : ''}"
          data-guide-lang="${l}">${LANGS[l]}</button>`).join('')}
      </div>
      ${state.lit ? '<p class="guide-note">הדלקתי את שכבת המקומות מפרדספדיה, כי ההקלטות הן של המקומות שבה.</p>' : ''}
      ${dark && !state.lit ? `<p class="guide-note">ההקלטות הן של המקומות מפרדספדיה, והשכבה שלהם כבויה כרגע.
        <button class="guide-link" data-guide-act="layer">להדליק אותה</button></p>` : ''}
      ${state.on && inBrowser ? `<p class="guide-note">בדפדפן המדריך עובד רק כשהמסך דלוק.
        ${/Android/i.test(navigator.userAgent) ? 'באפליקציה הוא ממשיך גם כשהטלפון בכיס: <a href="setup.html?os=apk">להתקנה</a>.' : ''}</p>` : ''}
      <h3 class="guide-h">קרוב אליך</h3>
      <div id="guide-near" class="guide-near"></div>`;
    paintNear();
  }

  function openSheet() {
    el('guide-sheet').hidden = false;
    paintSheet();
  }

  function closeSheet() {
    el('guide-sheet').hidden = true;
    state.lit = false;
  }

  function onSheet(e) {
    if (e.target.id === 'guide-sheet' || e.target.closest('[data-act="close"]')) { closeSheet(); return; }
    const act = e.target.closest('[data-guide-act]');
    const lang = e.target.closest('[data-guide-lang]');
    const row = e.target.closest('[data-guide-play]');
    if (lang) { setLang(lang.dataset.guideLang); return; }
    if (row) {
      const id = row.dataset.guidePlay;
      if (state.cur && state.cur.id === id) toggle(); else play(id);
      setTimeout(paintNear, 60);
      return;
    }
    if (!act) return;
    const what = act.dataset.guideAct;
    if (what === 'power') { state.failed = ''; if (state.on) disable(); else enable(); }
    if (what === 'auto') { state.pref.auto = !state.pref.auto; savePref(); paintSheet(); }
    if (what === 'layer') { Layers.turnOn(Layers.PLACES_ID); paintSheet(); }
    if (what === 'locate' && typeof locate === 'function') {
      locate();
      setTimeout(paintNear, 2500);
      setTimeout(paintNear, 6000);
    }
  }

  /* ---------- wiring ---------- */

  function wire() {
    if (!el('guide-fab')) return;
    el('guide-fab').addEventListener('click', openSheet);
    el('guide-sheet').addEventListener('click', onSheet);
    el('gb-play').addEventListener('click', toggle);
    el('gb-x').addEventListener('click', close);
    el('gb-back').addEventListener('click', () => back(15));
    el('gb-lang').addEventListener('click', () => setLang(state.pref.lang === 'he' ? 'en' : 'he'));
    el('gb-text').addEventListener('click', () => { state.showText = !state.showText; paint(); paintScript(); });
    el('gb-more').addEventListener('click', openSheet);
    // The name on the bar is the way to the place itself.
    el('gb-open').addEventListener('click', () => {
      const id = state.cur ? state.cur.id : state.offer ? state.offer.item.id : null;
      if (id && typeof select === 'function') select(id, true);
    });
    el('gb-seek').addEventListener('click', (e) => {
      if (!audio || !state.cur || !isFinite(audio.duration)) return;
      const box = el('gb-seek').getBoundingClientRect();
      const part = (e.clientX - box.left) / box.width;
      // The line fills from the side the text starts on.
      const rtl = getComputedStyle(el('gb-seek')).direction === 'rtl';
      audio.currentTime = audio.duration * Math.min(1, Math.max(0, rtl ? 1 - part : part));
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !el('guide-sheet').hidden) closeSheet();
    });
  }

  async function init() {
    loadPref();
    wire();
    try {
      const res = await fetch(`${Store.RAW}data/audio.json`);
      if (!res.ok) return;
      const doc = await res.json();
      if (!doc || !doc.items || !Object.keys(doc.items).length) return;
      state.index = doc;
    } catch (err) {
      return;                                        // no index, no guide: the app is as it was
    }
    paint();
    // A place opened before the index arrived gets its button now.
    if (typeof selectedId !== 'undefined' && selectedId && typeof showDetail === 'function' &&
        has(selectedId) && !document.querySelector('#detail [data-guide]')) {
      const it = byId(selectedId);
      if (it) showDetail(it);
    }
  }

  return {
    init, has, play, toggle, close, enable, disable, setLang, openSheet,
    detailBlock, wireDetail,
    get on() { return state.on; },
    get ready() { return !!state.index; },
    get state() { return state; }
  };
})();
