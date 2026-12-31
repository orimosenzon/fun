/* Spots - adding a place to the map, not a trail (29/11/2026).
 *
 * Two kinds, and they are opposite in temper:
 *   a hazard   something in the way - a blocked path, an open pit, a broken
 *              step. Reported by whoever is standing in front of it, usually
 *              in a hurry, so the whole report is one screen: what it is, a
 *              photo, send. Drawn in red, in a layer of its own.
 *   a place    something worth knowing about - a bench in the shade, a tap,
 *              a mulberry tree. Joins the initiative's own pins.
 *
 * Where it is comes first and is set by moving the map under a pin that stays
 * in the middle of the screen, not by tapping. A finger covers the very spot
 * it is pointing at, and a tap lands where the finger's pad happens to touch;
 * a pin held still while the ground slides under it can be put on a manhole.
 *
 * What is sent is saved on the phone first, as a draft in the same store the
 * trails use (draft.js). With reception that is invisible: it is sent at once
 * and the draft is gone. Without it - and hazards are found where reception
 * is not - the report waits in "לא נשלח" with a send button on it, instead of
 * being lost with the form it was typed into.
 */
'use strict';

const Spots = (() => {

  /* The kinds of hazard. The key is what is stored; the name is what is shown
   * and what the title starts as. Kept short on purpose: a list long enough to
   * cover everything is a list nobody reads on a pavement. */
  const HAZARDS = [
    { key: 'blocked', icon: '🚧', name: 'שביל חסום' },
    { key: 'pit',     icon: '🕳️', name: 'בור פתוח' },
    { key: 'broken',  icon: '🧱', name: 'ריצוף או מדרגה שבורים' },
    { key: 'growth',  icon: '🌿', name: 'צמחייה חוסמת' },
    { key: 'dark',    icon: '🔦', name: 'חושך, אין תאורה' },
    { key: 'trash',   icon: '🗑️', name: 'פסולת או גרוטאות' },
    { key: 'other',   icon: '⚠️', name: 'מפגע אחר' }
  ];
  const hazardOf = (key) => HAZARDS.find((h) => h.key === key) || null;
  /** What to call a hazard of this kind; an unknown key is still a hazard. */
  const hazardName = (key) => (hazardOf(key) || { name: 'מפגע' }).name;
  const hazardIcon = (key) => (hazardOf(key) || { icon: '⚠️' }).icon;

  const MIN_ZOOM = 16.5;            // further out than this a pin is a guess
  const MAX_SHOTS = 6;

  let st = null;                    // what is being added, see begin()
  let aim = null;                   // the pin, the bar and the buttons
  let onMove = null;

  /* ---------- the first question: what are you adding ---------- */

  /* One sheet, and the ways of making a trail are on it (30/12/2026). They used
   * to be a second sheet behind a "קיצור דרך" door, which made two screens of
   * choosing before anything happened. Walking comes first and larger: it is
   * what nearly everybody is here to do. The two that only a few people use
   * are folded at the bottom. */
  function ask() {
    const browser = !Native.isApp;
    const android = /Android/i.test(navigator.userAgent);
    Drafts.openSheet(`
      <header class="sheet-head">
        <h2>מה מוסיפים למפה?</h2>
        <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
      </header>
      <button class="what what-trail" data-act="walk">
        <span class="what-ic" aria-hidden="true">🥾</span>
        <span class="what-txt"><b>הקלטת שביל</b>
          <span>הולכים עם הטלפון${browser ? ' <b>והמסך דלוק</b>' : ''}, הקו מצטייר לבד,
            ואפשר לצלם בדרך.</span></span>
      </button>
      <button class="what what-draw" data-act="draw">
        <span class="what-ic" aria-hidden="true">✏️</span>
        <span class="what-txt"><b>ציור שביל על המפה</b>
          <span>לשביל שאתה כבר מכיר, גם מהבית.</span></span>
      </button>
      <button class="what what-hazard" data-spot="hazard">
        <span class="what-ic" aria-hidden="true">⚠️</span>
        <span class="what-txt"><b>מפגע</b>
          <span>שביל חסום, בור פתוח, מדרגה שבורה.</span></span>
      </button>
      <button class="what what-place" data-spot="place">
        <span class="what-ic" aria-hidden="true">📍</span>
        <span class="what-txt"><b>מקום מעניין</b>
          <span>ספסל בצל, ברזייה, עץ פרי, פינה יפה.</span></span>
      </button>
      <details class="more-fld"><summary>עוד אפשרויות</summary>
        <button class="big-act" data-act="trip"><b>טיול שמחבר כמה שבילים</b>
          <span>לוחצים על שבילים קיימים כדי לשרשר אותם, ועל המפה כדי לצייר את מה שביניהם.</span></button>
        <label class="big-act" style="cursor:pointer"><b>פתיחת קובץ שקיבלת</b>
          <span>שביל ב-KML או GPX.</span>
          <input type="file" accept=".kml,.gpx,.json,application/xml,text/xml" hidden id="d-import"></label>
      </details>
      <p class="sheet-credit">${Store.isEditor()
        ? 'אתה במצב עורך, אז מה שתוסיף נכנס למפה מיד.'
        : 'בלי הרשמה ובלי סיסמה. מה ששולחים נכנס למפה אחרי שמישהו מהיוזמה מאשר.'}${
        browser && android ? ' <a href="setup.html?os=apk" target="_blank">באפליקציה</a> ההקלטה ממשיכה גם כשהמסך כבוי.' : ''}</p>`);
  }

  /* ---------- where: the map moves, the pin stays ---------- */

  /** Start choosing a position.
   *
   *  `opts.rec`   a draft whose position is being corrected,
   *  `opts.item`  a published place an editor is moving.
   *  With neither, this is a new one and the details come next. */
  function begin(hazard, opts = {}) {
    cancel(true);
    Drafts.closeSheet();
    Drafts.stop();
    stopNav();
    Arrange.close(true);
    deselect();

    const from = opts.rec || opts.item || null;
    st = {
      hazard: !!hazard,
      type: (opts.rec && opts.rec.hazard) || '',
      name: (opts.rec && opts.rec.name) || '',
      note: (opts.rec && opts.rec.note) || '',
      named: !!(opts.rec && opts.rec.name),   // the title was typed, not derived
      shots: [],                              // {blob, at, url}
      lat: from ? from.lat : null,
      lng: from ? from.lng : null,
      rec: opts.rec || null,
      item: opts.item || null,
      moveOnly: !!opts.moveOnly,
      pitch: map ? map.getPitch() : 0,
      touched: false
    };

    document.body.classList.add('spotting');
    document.body.classList.toggle('spot-hazard', st.hazard);
    paintAim();
    if (!map) return;
    // Now, and not a moment later: the panel has just gone and the map is
    // taller, and a resize landing in the middle of the flight below leaves
    // the map forty metres from where it was sent.
    map.resize();

    // Flat while aiming: tilted, the middle of the screen is still the
    // middle of the map, but a metre near the horizon is a hair's width.
    const flat = { pitch: 0, duration: 500 };
    if (from) {
      map.easeTo({ ...flat, center: [from.lng, from.lat], zoom: Math.max(map.getZoom(), 18) });
    } else if (st.hazard) {
      // A hazard is nearly always reported from in front of it.
      if (here) map.easeTo({ ...flat, center: [here.lng, here.lat], zoom: Math.max(map.getZoom(), 18) });
      else { map.easeTo(flat); findMe(true); }
    } else {
      map.easeTo(flat);
    }
    const touch = () => { if (st) st.touched = true; };
    const lift = () => aim && aim.pin.classList.add('up');
    const drop = () => { if (aim) aim.pin.classList.remove('up'); paintHint(); };
    map.on('dragstart', touch);
    map.on('movestart', lift);
    map.on('moveend', drop);
    onMove = () => { map.off('dragstart', touch); map.off('movestart', lift); map.off('moveend', drop); };
  }

  const PIN_SVG = (hazard) => `
    <svg viewBox="0 0 48 64" aria-hidden="true">
      <path d="M24 62C24 62 4 38 4 23a20 20 0 0140 0c0 15-20 39-20 39z"
            fill="${hazard ? '#d32f2f' : '#1b5e20'}" stroke="#fff" stroke-width="3"/>
      ${hazard
        ? '<path d="M24 11v15" stroke="#fff" stroke-width="5" stroke-linecap="round"/><circle cx="24" cy="34" r="3.2" fill="#fff"/>'
        : '<circle cx="24" cy="23" r="8" fill="#fff"/>'}
    </svg>`;

  function paintAim() {
    removeAim();
    const host = el('map');
    const pin = document.createElement('div');
    pin.className = 'spot-aim';
    pin.innerHTML = `<i class="spot-shadow"></i><span class="spot-pin">${PIN_SVG(st.hazard)}</span>`;
    host.appendChild(pin);

    const bar = document.createElement('div');
    bar.className = 'nav spot-bar' + (st.hazard ? ' hazard' : '');
    bar.setAttribute('role', 'status');
    bar.innerHTML = `
      <div class="nav-arrow spot-ic" aria-hidden="true">${st.hazard ? '⚠️' : '📍'}</div>
      <div class="nav-txt">
        <strong>${st.moveOnly ? 'איפה זה באמת?' : st.hazard ? 'איפה המפגע?' : 'איפה המקום?'}</strong>
        <span id="spot-hint"></span>
      </div>
      <button id="spot-cancel" aria-label="ביטול">&times;</button>`;
    document.body.appendChild(bar);

    const acts = document.createElement('div');
    acts.className = 'spot-acts' + (st.hazard ? ' hazard' : '');
    acts.innerHTML = `
      <button class="spot-me" id="spot-me" aria-label="המיקום שלי">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 8a4 4 0 100 8 4 4 0 000-8zm8.94 3A9 9 0 0013 3.060V1h-2v2.060A9 9 0 003.060 11H1v2h2.060A9 9 0 0011 20.940V23h2v-2.060A9 9 0 0020.940 13H23v-2h-2.060zM12 19a7 7 0 110-14 7 7 0 010 14z"/></svg>
        <span>המיקום שלי</span>
      </button>
      <button class="spot-ok" id="spot-ok">${st.moveOnly ? 'שמור את המיקום' : 'זה המקום'}</button>`;
    host.appendChild(acts);

    aim = { pin, bar, acts };
    bar.querySelector('#spot-cancel').addEventListener('click', () => cancel());
    acts.querySelector('#spot-me').addEventListener('click', () => findMe(false));
    acts.querySelector('#spot-ok').addEventListener('click', confirmPlace);
    paintHint();
  }

  function removeAim() {
    if (!aim) return;
    aim.pin.remove(); aim.bar.remove(); aim.acts.remove();
    aim = null;
  }

  function paintHint(text) {
    const hint = document.getElementById('spot-hint');
    if (!hint) return;
    hint.textContent = text || (map && map.getZoom() < MIN_ZOOM
      ? 'התקרב עוד קצת, כדי שהסיכה תהיה מדויקת'
      : 'הזז את המפה עד שחוד הסיכה בדיוק על המקום');
  }

  /** Bring the map to where the phone is. `quiet` is the unasked attempt on
   *  opening a hazard report: it says nothing when refused, and gives way to
   *  a person who has already started moving the map themselves. */
  function findMe(quiet) {
    if (!navigator.geolocation) { if (!quiet) paintHint('הדפדפן לא תומך באיתור מיקום'); return; }
    if (!quiet) paintHint('מחפש את המיקום שלך…');
    const asked = st;
    navigator.geolocation.getCurrentPosition((pos) => {
      if (st !== asked || !map) return;
      here = { lat: pos.coords.latitude, lng: pos.coords.longitude };
      drawMe();
      if (quiet && st.touched) return;
      map.easeTo({ center: [here.lng, here.lat], zoom: Math.max(map.getZoom(), 18), duration: 600 });
    }, () => {
      if (st === asked && !quiet) paintHint('לא הצלחתי לאתר אותך. אפשר להזיז את המפה ביד');
    }, { enableHighAccuracy: true, timeout: 10000 });
  }

  async function confirmPlace() {
    if (!st || !map) return;
    if (map.getZoom() < MIN_ZOOM) {
      // Not refused, helped: one press brings it close enough, the next one
      // takes the position.
      map.easeTo({ zoom: 17.5, duration: 450 });
      paintHint('התקרבתי. כוון את הסיכה ולחץ שוב');
      return;
    }
    const c = map.getCenter();
    st.lat = +c.lat.toFixed(6);
    st.lng = +c.lng.toFixed(6);

    if (st.moveOnly && st.item) return moveItem();
    if (st.moveOnly && st.rec) {
      const rec = st.rec;
      rec.lat = st.lat;
      rec.lng = st.lng;
      cancel(true);
      await Drafts.keep(rec);
      select(rec.id, false);
      return;
    }
    details();
  }

  /** An editor's correction to a place already on the map. */
  async function moveItem() {
    const { item, lat, lng } = st;
    const ok = aim && aim.acts.querySelector('#spot-ok');
    if (ok) ok.disabled = true;
    paintHint('שומר…');
    try {
      const doc = await Store.moveSpot(item.id, lat, lng, item.name);
      cancel(true);
      await reloadShared(doc);
      select(item.id, false);
    } catch (err) {
      if (ok) ok.disabled = false;
      paintHint('לא נשמר: ' + err.message);
    }
  }

  /** Leave the map as it was found. `quiet` skips nothing visible; it only
   *  says this is a step on the way and not somebody backing out. */
  function cancel(quiet) {
    if (!st) return;
    const pitch = st.pitch;
    if (onMove) { onMove(); onMove = null; }
    st.shots.forEach((s) => URL.revokeObjectURL(s.url));
    st = null;
    removeAim();
    document.body.classList.remove('spotting', 'spot-hazard');
    if (!quiet) Drafts.closeSheet();
    if (map) {
      if (pitch > 3) map.easeTo({ pitch, duration: 500 });
      setTimeout(() => { if (map) map.resize(); }, 60);
    }
  }

  /* ---------- what: one screen ---------- */

  function shotsHtml() {
    return `${st.shots.map((s, i) => `
      <span class="sp-shot"><img src="${s.url}" alt="">
        <button class="shot-x" data-spot="unshot" data-i="${i}" aria-label="הסרת התמונה">&times;</button></span>`).join('')}
      ${st.shots.length < MAX_SHOTS ? `<label class="sp-add${st.shots.length ? '' : ' wide'}">
        <span aria-hidden="true">📷</span>
        <b>${st.shots.length ? 'עוד' : 'צלם או בחר תמונה'}</b>
        <input type="file" accept="image/*" multiple hidden id="sp-file"></label>` : ''}`;
  }

  function details() {
    const editor = Store.isEditor();
    const keeping = !!st.rec;         // an existing draft: this screen saves it
    const head = `
      <header class="sheet-head">
        <h2>${st.hazard ? 'דיווח על מפגע' : 'מקום חדש'}</h2>
        <button class="sheet-x" data-spot="back" aria-label="חזרה למפה">&times;</button>
      </header>`;
    const kinds = st.hazard ? `
      <div class="fld"><span>מה המפגע?</span>
        <div class="hz-grid" id="sp-kinds">
          ${HAZARDS.map((h) => `<button class="hz${st.type === h.key ? ' on' : ''}"
            data-spot="kind" data-key="${h.key}" aria-pressed="${st.type === h.key}">
            <i aria-hidden="true">${h.icon}</i><span>${h.name}</span></button>`).join('')}
        </div></div>` : '';
    const who = editor || keeping ? '' : `
      <label class="fld"><span>${st.hazard ? 'השם שלך (לא חובה)' : 'איך לקרוא לך'}</span>
        <input id="sp-by" type="text" maxlength="40" value="${escapeHtml(Store.named())}"
               placeholder="${st.hazard ? 'מי דיווח' : 'השם שיופיע ליד המקום'}"></label>`;
    const go = keeping ? '<b>שמור</b>'
      : editor ? `<b>פרסם למפה</b><span>ייכנס מיד לכל מי שפותח את האפליקציה</span>`
        : st.hazard ? '<b>שלח דיווח</b><span>יופיע באדום על המפה אחרי שמישהו מהיוזמה יאשר</span>'
          : '<b>שלח ליוזמה</b><span>ייכנס למפה אחרי שמישהו מהיוזמה יאשר</span>';

    Drafts.openSheet(`
      ${head}
      ${kinds}
      <label class="fld"><span>${st.hazard ? 'כותרת קצרה' : 'שם המקום'}</span>
        <input id="sp-name" type="text" maxlength="60" value="${escapeHtml(st.name)}"
               placeholder="${st.hazard ? 'למשל: בור פתוח ליד הגן' : 'למשל: ספסל בצל הפיקוס'}"></label>
      ${keeping ? '' : `<div class="fld"><span>${st.hazard ? 'תמונה (עוזרת מאוד למי שבא לתקן)' : 'תמונות (לא חובה)'}</span>
        <div class="sp-shots" id="sp-shots">${shotsHtml()}</div></div>`}
      <label class="fld"><span>${st.hazard ? 'פרטים (לא חובה)' : 'כמה מילים (לא חובה)'}</span>
        <textarea id="sp-note" rows="2" maxlength="240"
          placeholder="${st.hazard ? 'מה בדיוק שם, ממתי, למי זה מפריע…' : 'מה יש שם ולמה שווה לעצור…'}"
          >${escapeHtml(st.note)}</textarea></label>
      ${who}
      <p id="sp-msg" class="pub-msg" hidden></p>
      <button class="big-act primary${st.hazard ? ' danger-go' : ''}" data-spot="send">${go}</button>
      <button class="big-act ghost" data-spot="back"><b>תיקון המיקום</b>
        <span>חזרה למפה, להזיז את הסיכה</span></button>`);
    // A hazard opens on the kinds, which are buttons; the keyboard would
    // cover them. A place opens straight on its name.
    if (!st.hazard) setTimeout(() => { const n = el('sp-name'); if (n) n.focus(); }, 60);
  }

  /** Keep what was typed when the sheet is redrawn or left for the map. */
  function readForm() {
    if (!st) return;
    const name = el('sp-name');
    const note = el('sp-note');
    if (name) st.name = name.value.trim();
    if (note) st.note = note.value.trim();
  }

  function say(text, bad) {
    const msg = el('sp-msg');
    if (!msg) return;
    msg.hidden = false;
    msg.textContent = text;
    msg.className = bad ? 'pub-msg bad' : 'pub-msg';
  }

  function pickKind(key) {
    readForm();
    st.type = key;
    // The title follows the kind until somebody types one of their own.
    if (!st.named || !st.name) { st.name = hazardName(key); st.named = false; }
    el('sp-name').value = st.name;
    el('sp-kinds').querySelectorAll('.hz').forEach((b) => {
      const on = b.dataset.key === key;
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', on);
    });
  }

  async function addShots(files) {
    readForm();
    const box = el('sp-shots');
    if (box) box.classList.add('busy');
    for (const file of files) {
      if (st.shots.length >= MAX_SHOTS) break;
      // The location is read before shrinking, which is where it is lost.
      const at = await Exif.locate(file).catch(() => null);
      const blob = await Drafts.shrink(file);
      if (!st) return;
      st.shots.push({ blob, at, url: URL.createObjectURL(blob) });
    }
    if (el('sp-shots')) { el('sp-shots').classList.remove('busy'); el('sp-shots').innerHTML = shotsHtml(); }
  }

  /* ---------- sending ---------- */

  async function send() {
    readForm();
    if (st.hazard && !st.type) { say('בחר קודם איזה מפגע זה.', true); return; }
    if (!st.name) { say(st.hazard ? 'צריך כותרת קצרה.' : 'צריך שם למקום.', true); el('sp-name').focus(); return; }

    // An existing draft: the screen was opened to fix its words.
    if (st.rec) {
      const rec = st.rec;
      Object.assign(rec, { name: st.name, note: st.note, hazard: st.hazard ? st.type : '',
                           lat: st.lat, lng: st.lng });
      cancel();
      await Drafts.keep(rec);
      select(rec.id, false);
      return;
    }

    const by = el('sp-by');
    if (by) {
      const who = by.value.trim();
      if (who) Store.setName(who);
      else if (!st.hazard) { say('צריך שם. הוא מה שייכתב ליד המקום.', true); by.focus(); return; }
    }
    if (!(await Safety.ask()) || !st) return;     // the form stays as it was

    const rec = {
      id: 'draft-' + Date.now(),
      created: Date.now(),
      spot: true,
      mode: 'spot',
      hazard: st.hazard ? st.type : '',
      name: st.name,
      note: st.note,
      lat: st.lat,
      lng: st.lng,
      photos: st.shots.map((s) => s.blob),
      photoAt: st.shots.map((s) => s.at || null),
      links: []
    };

    const btns = el('draft-card').querySelectorAll('button, input, textarea');
    btns.forEach((b) => { b.disabled = true; });
    say('שומר…');
    // On the phone first. Whatever the network does next, the report exists.
    try {
      await Drafts.keep(rec);
    } catch (err) {
      btns.forEach((b) => { b.disabled = false; });
      say('לא הצלחתי לשמור: ' + err.message, true);
      return;
    }
    cancel(true);
    // Counted with the trails' own "started one": the worker counts a fixed
    // list of events, and a new name there would mean redeploying it.
    Store.stat('draft');

    try {
      await dispatch(rec.id, say);
    } catch (err) {
      Drafts.openSheet(`
        <header class="sheet-head">
          <h2>נשמר, עוד לא נשלח</h2>
          <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
        </header>
        <p class="sheet-lead"><b>${escapeHtml(rec.name)}</b> שמור במכשיר שלך, אבל השליחה
          לא הצליחה (${escapeHtml(err.message)}). זה קורה בלי קליטה.</p>
        <p class="sheet-credit">הוא מחכה ברשימה, מסומן "לא נשלח". כשתהיה קליטה,
          פותחים אותו ולוחצים על כפתור השליחה.</p>
        <button class="big-act primary" data-act="close"><b>הבנתי</b></button>`);
      select(rec.id, false);
    }
  }

  /** Send a saved draft on its way, then retire the local copy. Used by the
   *  form and by the send button on a draft that failed the first time. */
  async function dispatch(id, tell) {
    const seg = Layers.item(id);
    if (!seg) throw new Error('הטיוטה לא נמצאה.');
    if (Store.isEditor()) {
      const { id: liveId, doc } = await Store.publishSpot(seg, Drafts.uploads(id), tell);
      await Drafts.discard(id);
      Drafts.closeSheet();
      await reloadShared(doc);
      // Switched on, or the thing just published is nowhere to be seen.
      Layers.turnOn(seg.hazard ? Layers.HAZARDS_ID : Layers.SPOTS_ID);
      select(liveId);
      return;
    }
    await Store.submit(seg, Drafts.uploads(id), tell);
    await Drafts.discard(id);
    deselect();
    await refreshQueue();
    Drafts.openSheet(`
      <header class="sheet-head">
        <h2>נשלח. תודה ${seg.hazard ? '🙏' : '🥾'}</h2>
        <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
      </header>
      <p class="sheet-lead"><b>${escapeHtml(seg.name)}</b> ממתין לאישור. מישהו
        מהיוזמה יעבור עליו, ומאותו רגע ${seg.hazard
          ? 'הוא יופיע באדום על המפה של כולם'
          : 'כל מי שפותח את האפליקציה יראה אותו'}.</p>
      <p class="sheet-credit">בינתיים הוא מסומן על המפה בשכבה "מה ששלחת", ורק אתה
        רואה אותו. אפשר להיכנס אליו ולהוסיף לו תמונות גם עכשיו.</p>
      <button class="big-act primary" data-act="close"><b>סגירה</b></button>`);
  }

  /* ---------- a draft's own page (app.js asks through draft.js) ---------- */

  function detailExtras(seg, extras = '') {
    const editor = Store.isEditor();
    const offline = Store.writable() === false;
    const what = seg.hazard ? 'הדיווח' : 'המקום';
    return `
      <p class="draft-state">
        <b>${what} הזה עוד לא נשלח.</b>
        הוא שמור במכשיר שלך בלבד, ואף אחד חוץ ממך לא רואה אותו.
      </p>
      <button class="send-cta" data-spotd="send"${offline && !editor ? ' disabled' : ''}>
        <span class="send-ic" aria-hidden="true">
          <svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
        </span>
        <span class="send-txt"><b>${editor ? 'פרסם למפה' : seg.hazard ? 'שלח דיווח' : 'שלח ליוזמה'}</b>
          <span>${offline && !editor ? 'אין חיבור כרגע. אפשר לשלוח אחר כך'
            : editor ? 'ייכנס מיד לכל מי שפותח את האפליקציה' : 'בלי הרשמה ובלי סיסמה'}</span></span>
      </button>
      <p id="pub-msg" class="pub-msg" hidden></p>
      <h3>להשלים לפני השליחה</h3>
      <div class="acts">
        <label class="act" style="cursor:pointer"><span class="lbl">הוספת תמונות
          <span class="hint">נשמרות במכשיר ונשלחות יחד</span></span>
          <input type="file" accept="image/*" multiple hidden data-spotd="photos"></label>
        <button class="act" data-spotd="edit"><span class="lbl">שם ופרטים
          <span class="hint">${seg.hazard ? escapeHtml(hazardName(seg.hazard)) : 'השם ומה שכתוב מתחתיו'}</span></span></button>
        <button class="act" data-spotd="move"><span class="lbl">תיקון המיקום
          <span class="hint">להזיז את הסיכה על המפה</span></span></button>
      </div>
      ${extras}
      <h3>עוד</h3>
      <div class="acts">
        <button class="act danger" data-spotd="delete"><span class="lbl">מחיקה</span></button>
      </div>
      <p class="src">נוצר ${new Date(seg.created).toLocaleDateString('he-IL')} · שמור במכשיר הזה בלבד</p>`;
  }

  function wireDetail(seg, root) {
    root.querySelectorAll('[data-spotd]').forEach((node) => {
      const act = node.dataset.spotd;
      if (act === 'photos') {
        node.addEventListener('change', async () => {
          if (!node.files || !node.files.length) return;
          await Drafts.attachPhotos(seg.id, [...node.files]);
          select(seg.id, false);
        });
        return;
      }
      node.addEventListener('click', async () => {
        const rec = Drafts.record(seg.id);
        if (!rec) return;
        if (act === 'move') { begin(!!seg.hazard, { rec, moveOnly: true }); return; }
        if (act === 'edit') {
          // The same form, opened over the map as it is: the position is not
          // in question, so there is no aiming first.
          cancel(true);
          st = { hazard: !!seg.hazard, type: rec.hazard || '', name: rec.name || '',
                 note: rec.note || '', named: true, shots: [], lat: rec.lat, lng: rec.lng,
                 rec, item: null, moveOnly: false, pitch: 0, touched: true, formOnly: true };
          details();
          return;
        }
        if (act === 'delete') {
          if (!confirm(`למחוק את "${seg.name}"? אין דרך לשחזר.`)) return;
          deselect();
          await Drafts.discard(seg.id);
          return;
        }
        if (act === 'send') {
          const msg = root.querySelector('#pub-msg');
          const tell = (text, bad) => {
            if (!msg) return;
            msg.hidden = false;
            msg.textContent = text;
            msg.className = bad ? 'pub-msg bad' : 'pub-msg';
          };
          node.disabled = true;
          tell('שולח…');
          try {
            await dispatch(seg.id, tell);
          } catch (err) {
            node.disabled = false;
            tell('השליחה נכשלה: ' + err.message + ' הוא נשאר שמור אצלך.', true);
          }
        }
      });
    });
  }

  /* ---------- a hazard that is no longer there ---------- */

  /** Somebody passing says it has been dealt with. It goes to the queue like
   *  everything else, and approving it takes the hazard off the map. */
  function askFixed(it) {
    Drafts.openSheet(`
      <header class="sheet-head">
        <h2>המפגע טופל?</h2>
        <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
      </header>
      <p class="sheet-lead">אם <b>${escapeHtml(it.name)}</b> כבר לא שם, ספר לנו
        ונוריד אותו מהמפה. מישהו מהיוזמה יאשר לפני שהוא יורד.</p>
      <label class="fld"><span>מה השתנה (לא חובה)</span>
        <textarea id="sp-fixed-note" rows="2" maxlength="240"
          placeholder="כיסו את הבור, פתחו את השער…"></textarea></label>
      <p id="sp-msg" class="pub-msg" hidden></p>
      <button class="big-act primary" data-spot="fixed" data-id="${escapeHtml(it.id)}">
        <b>כן, זה טופל</b></button>`);
  }

  async function sendFixed(id, btn) {
    const it = Layers.item(id);
    if (!it) return;
    btn.disabled = true;
    say('שולח…');
    try {
      await Store.submitFixed(it, (el('sp-fixed-note') || {}).value || '');
      Drafts.openSheet(`
        <header class="sheet-head">
          <h2>תודה 🙏</h2>
          <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
        </header>
        <p class="sheet-lead">העדכון נשלח. אחרי שמישהו מהיוזמה יאשר, המפגע יירד מהמפה.</p>
        <button class="big-act primary" data-act="close"><b>סגירה</b></button>`);
    } catch (err) {
      btn.disabled = false;
      say('השליחה נכשלה: ' + err.message, true);
    }
  }

  /* ---------- wiring ---------- */

  function init() {
    const sheet = el('draft-sheet');
    sheet.addEventListener('click', (e) => {
      // A tap outside the form closes the sheet (draft.js does that). The
      // form's state is still here, and the pin is still on the map, so
      // "זה המקום" brings the form back with every word in it.
      if (e.target === sheet) { if (st && st.formOnly) cancel(true); else readForm(); return; }
      const btn = e.target.closest('[data-spot]');
      if (!btn) return;
      const act = btn.dataset.spot;
      if (act === 'hazard') begin(true);
      else if (act === 'place') begin(false);
      else if (act === 'kind') pickKind(btn.dataset.key);
      else if (act === 'unshot') {
        readForm();
        const [gone] = st.shots.splice(+btn.dataset.i, 1);
        if (gone) URL.revokeObjectURL(gone.url);
        el('sp-shots').innerHTML = shotsHtml();
      }
      else if (act === 'back') {
        readForm();
        Drafts.closeSheet();
        if (st && st.formOnly) cancel(true);
      }
      else if (act === 'send') send();
      else if (act === 'fixed') sendFixed(btn.dataset.id, btn);
    });
    sheet.addEventListener('change', (e) => {
      if (e.target.id === 'sp-file' && e.target.files.length && st) addShots([...e.target.files]);
    });
    sheet.addEventListener('input', (e) => {
      if (e.target.id === 'sp-name' && st) st.named = !!e.target.value.trim();
    });
    // Escape, and through it Android's back button (native.js): out of the
    // form to the map first, out of the aiming second.
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape' || !st) return;
      if (!el('draft-sheet').hidden) {
        readForm();
        Drafts.closeSheet();
        if (st.formOnly) cancel(true);
      } else cancel();
    });
  }

  return { init, ask, begin, cancel, detailExtras, wireDetail, askFixed,
           hazardName, hazardIcon, HAZARDS, isPlacing: () => !!st };
})();
