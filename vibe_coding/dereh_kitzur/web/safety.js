/* Safety - the terms, the reports, and who reads them (31/12/2026).
 *
 * Google Play asks three things of an app that shows what its users send:
 * that they agree to terms before sending, that anybody can report what should
 * not be there without leaving the app, and that somebody deals with it. The
 * approval queue already does most of the third.
 *
 *   need()     asked before anything is sent. Shown once per device, over
 *              whatever form is open, so the form is still there after it.
 *              Nobody is asked while only reading the map, and an editor never.
 *   report()   the form: about an item, or from the menu about anything.
 *   inbox()    the editors' list of open reports.
 *
 * The reports go to the worker's private database and not to the data repo,
 * which is public. See worker/src/reports.js.
 */
const Safety = (() => {
  'use strict';

  const K_TERMS = 'dk.terms.v1';
  const KINDS = [
    ['offensive', 'תוכן פוגעני או לא ראוי'],
    ['privacy', 'פוגע בפרטיות: אדם, בית או רכב בתמונה'],
    ['wrong', 'מידע שגוי או מסוכן'],
    ['delete', 'בקשה למחוק משהו ששלחתי'],
    ['other', 'משהו אחר']
  ];
  const label = (k) => (KINDS.find((x) => x[0] === k) || ['', k])[1];

  let agreedNow = false;                 // for a browser that keeps nothing
  let waiting = null;                    // resolves the question on the screen
  let about = null;                      // the item a report is about
  let open = [];                         // the editors' open reports

  const sheet = () => el('safety-sheet');
  const card = () => el('safety-card');

  function show(html, title) {
    card().innerHTML = `
      <header class="sheet-head">
        <h2>${title}</h2>
        <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
      </header>${html}`;
    sheet().hidden = false;
    card().scrollTop = 0;
  }

  function close() {
    sheet().hidden = true;
    if (waiting) { const w = waiting; waiting = null; w(false); }
  }

  function say(text, bad) {
    const msg = el('sf-msg');
    if (!msg) return;
    msg.hidden = false;
    msg.textContent = text;
    msg.className = bad ? 'pub-msg bad' : 'pub-msg';
  }

  /* ---------- the terms ---------- */

  function agreed() {
    if (agreedNow) return true;
    try { return localStorage.getItem(K_TERMS) === 'yes'; } catch (err) { return false; }
  }

  /** True once this person has agreed to the terms, asking if they have not. */
  function ask() {
    if (Store.isEditor() || agreed()) return Promise.resolve(true);
    if (waiting) waiting(false);
    return new Promise((done) => {
      waiting = done;
      show(`
        <p class="sheet-lead">שואלים פעם אחת בלבד. מה ששולחים לכאן הוא <b>ציבורי</b>:
          התוואי, התמונות, המילים והשם שבחרת.</p>
        <ul class="sf-list">
          <li>שולחים רק תמונות שצילמת בעצמך, בלי פנים של אנשים ובלי לוחיות רישוי.</li>
          <li>בלי תוכן פוגעני, ובלי שביל שעובר בחצר פרטית.</li>
          <li>הקלטה שמתחילה או נגמרת בבית שלך מראה איפה הוא. כדאי להתחיל בכניסה לשביל.</li>
          <li>הקבצים נשמרים במאגר פתוח ברשת כבר מהשליחה, עוד לפני האישור.</li>
        </ul>
        <button class="big-act primary" data-act="agree"><b>מסכים, אפשר לשלוח</b></button>
        <p class="sheet-credit">הפירוט המלא: <a href="terms.html" target="_blank" rel="noopener">תנאי השימוש</a>
          ו<a href="privacy.html" target="_blank" rel="noopener">מדיניות הפרטיות</a>.</p>`,
        'רגע לפני השליחה');
    });
  }

  /** The same, for code that sends: throws when the answer is no. */
  async function need() {
    if (!(await ask())) throw new Error('צריך לאשר את תנאי השימוש לפני ששולחים.');
  }

  function agree() {
    agreedNow = true;
    try { localStorage.setItem(K_TERMS, 'yes'); } catch (err) { /* this visit only */ }
    const w = waiting;
    waiting = null;
    sheet().hidden = true;
    if (w) w(true);
  }

  /* ---------- a report ---------- */

  function report(it) {
    about = it ? { id: it.id, name: it.name } : null;
    show(`
      <p class="sheet-lead">${about
        ? `על <b>${escapeHtml(about.name)}</b>. הדיווח מגיע ליוזמה ולא מתפרסם.`
        : 'הפנייה מגיעה ליוזמה ולא מתפרסמת. אפשר לכתוב גם בלי להזדהות.'}</p>
      <div class="fld"><span>במה מדובר?</span>
        <div class="sf-kinds" role="radiogroup" aria-label="במה מדובר">
          ${KINDS.map(([k, name]) => `<label><input type="radio" name="sf-kind" value="${k}">
            <span>${name}</span></label>`).join('')}
        </div></div>
      <label class="fld"><span>פרטים${about ? ' (לא חובה)' : ''}</span>
        <textarea id="sf-text" rows="3" maxlength="1000"
          placeholder="${about ? 'איזו תמונה, מה הבעיה…' : 'על איזה שביל, מה צריך לתקן או למחוק…'}"></textarea></label>
      <label class="fld"><span>מייל או טלפון, אם צריך לחזור אליך (לא חובה)</span>
        <input id="sf-contact" type="text" maxlength="120" dir="auto"></label>
      <p id="sf-msg" class="pub-msg" hidden></p>
      <button class="big-act primary" data-act="send-report"><b>שלח</b></button>`,
      about ? 'דיווח על תוכן' : 'פנייה ליוזמה');
  }

  async function sendReport(btn) {
    const kind = (card().querySelector('[name="sf-kind"]:checked') || {}).value;
    const text = el('sf-text').value.trim();
    if (!kind) { say('בחר קודם במה מדובר.', true); return; }
    if (!about && !text) { say('כתוב בכמה מילים במה מדובר.', true); el('sf-text').focus(); return; }
    btn.disabled = true;
    say('שולח…');
    try {
      await call('/report', { method: 'POST', body: JSON.stringify({
        kind, text, contact: el('sf-contact').value.trim(),
        item: about && about.id, name: about && about.name
      }) });
      show(`<p class="sheet-lead">הדיווח התקבל, ומישהו מהיוזמה יטפל בו.</p>
        <button class="big-act primary" data-act="close"><b>סגירה</b></button>`, 'תודה 🙏');
    } catch (err) {
      btn.disabled = false;
      say('השליחה נכשלה: ' + err.message, true);
    }
  }

  async function call(path, init = {}) {
    let res;
    try {
      res = await fetch(Store.WORKER + path, { cache: 'no-store', ...init,
        headers: { 'Content-Type': 'application/json', ...Store.keyHeader() } });
    } catch (err) {
      throw new Error('אין חיבור לשרת. כדאי לנסות שוב כשתהיה קליטה.');
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `השרת ענה ${res.status}`);
    return body;
  }

  /* ---------- the editors' side ---------- */

  function paintButton() {
    const btn = el('reports-btn');
    btn.hidden = !Store.isEditor() || !open.length;
    el('reports-n').textContent = open.length;
  }

  async function refresh() {
    if (!Store.isEditor()) { open = []; paintButton(); return; }
    try {
      open = (await call('/reports')).reports || [];
    } catch (err) {
      open = [];                         // an older worker, or no network
    }
    paintButton();
  }

  function inbox() {
    show(open.length ? open.map((r) => `
      <article class="sf-report" data-id="${escapeHtml(r.id)}">
        <b>${escapeHtml(label(r.kind))}</b>
        ${r.name ? `<p>על: ${r.item && Layers.item(r.item)
          ? `<button data-act="goto" data-item="${escapeHtml(r.item)}">${escapeHtml(r.name)}</button>`
          : escapeHtml(r.name)}</p>` : ''}
        ${r.text ? `<p class="sf-said">${escapeHtml(r.text)}</p>` : ''}
        ${r.contact ? `<p>לחזור אל: <bdi>${escapeHtml(r.contact)}</bdi></p>` : ''}
        <p class="sf-when">${new Date(r.at).toLocaleString('he-IL', { dateStyle: 'short', timeStyle: 'short' })}</p>
        <button class="big-act" data-act="handled"><b>טופל</b>
          <span>יורד מהרשימה, ופרטי הקשר נמחקים</span></button>
      </article>`).join('') + '<p id="sf-msg" class="pub-msg" hidden></p>'
      : '<p class="sheet-lead">אין דיווחים פתוחים.</p>', 'דיווחים מגולשים');
  }

  async function handled(btn) {
    const id = btn.closest('.sf-report').dataset.id;
    btn.disabled = true;
    try {
      await call('/reports/' + id, { method: 'POST', body: '{}' });
      open = open.filter((r) => r.id !== id);
      paintButton();
      inbox();
    } catch (err) {
      btn.disabled = false;
      say('לא נשמר: ' + err.message, true);
    }
  }

  function wire() {
    sheet().addEventListener('click', (e) => {
      if (e.target === sheet()) { close(); return; }
      const btn = e.target.closest('[data-act]');
      if (!btn) return;
      const act = btn.dataset.act;
      if (act === 'close') close();
      if (act === 'agree') agree();
      if (act === 'send-report') sendReport(btn);
      if (act === 'handled') handled(btn);
      if (act === 'goto') { close(); select(btn.dataset.item, true); }
    });
    // Captured and stopped: under it may be a form that Escape closes too.
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape' || sheet().hidden) return;
      e.stopPropagation();
      close();
    }, true);
    el('report-btn').addEventListener('click', () => report(null));
    el('reports-btn').addEventListener('click', inbox);
    // The privacy page and the store's listing link here: `?report`.
    if (new URLSearchParams(location.search).has('report')) report(null);
  }

  return { ask, need, report, refresh, wire };
})();
