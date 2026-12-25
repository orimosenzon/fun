/* Ask - signing in with Google, and talking to Claude (25/12/2026).
 *
 * Two people may sign in: Ori and Yoav, named in the worker's GOOGLE_USERS
 * secret. Signing in does two things:
 *
 *   - It turns on editor mode. The worker hands back a session token, and that
 *     token goes where the editor password used to go (Store.enable), so
 *     approving trails and every other editor action work as they always did.
 *     The password still works for whoever has it.
 *
 *   - It opens "שיחה עם קלוד" in the menu: a conversation with Claude that a
 *     watcher on Ori's computer answers within seconds (see ask/ in the repo).
 *     For Ori, Claude may also change the app. For Yoav, Claude tells him
 *     anything he wants to know, and changes nothing; that is enforced on the
 *     computer that runs Claude, not here.
 *
 * Google sign-in is Firebase Authentication, project derech-kitzur-app. Its
 * library is fetched only when somebody opens the sign-in, so nobody else pays
 * for it. Inside the phone app (Capacitor) Google refuses to sign in from an
 * embedded browser, so there the button says to use the site instead.
 */
const Ask = (() => {
  'use strict';

  const FIREBASE = {
    apiKey: 'AIzaSyBMgIk56jCvP3Pjag1ztiYZw7xfRkwuPpg',
    authDomain: 'derech-kitzur-app.firebaseapp.com',
    projectId: 'derech-kitzur-app',
    appId: '1:861092643142:web:ba1693f943fe92b6e52547'
  };
  const SDK = 'https://www.gstatic.com/firebasejs/10.14.1/';
  const K_USER = 'dk.google.v1';
  const K_SEEN = 'dk.ask.seen.v1';      // the newest reply this browser has shown

  const W = () => Store.WORKER;
  const inApp = () => !!(window.Capacitor && window.Capacitor.isNativePlatform && window.Capacitor.isNativePlatform());
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /** {token, email, name, role} or null. */
  function user() {
    try { return JSON.parse(localStorage.getItem(K_USER) || 'null'); } catch (err) { return null; }
  }
  const token = () => (user() || {}).token || '';
  const isOwner = () => (user() || {}).role === 'owner';

  async function call(path, method = 'GET', body) {
    const res = await fetch(W() + path, {
      method,
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json', ...(token() ? { 'X-DK-Key': token() } : {}) },
      body: body === undefined ? undefined : JSON.stringify(body)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.error || `השרת ענה ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  /** The diary in the worker: what happened, so nobody has to describe it. */
  function note(kind, detail) {
    try {
      fetch(W() + '/diary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(token() ? { 'X-DK-Key': token() } : {}) },
        body: JSON.stringify({ kind, detail: { ...detail, page: location.pathname + location.search,
          w: innerWidth, h: innerHeight } })
      }).catch(() => {});
    } catch (err) { /* never in the way */ }
  }

  /* ---------- signing in ---------- */

  let fb = null;
  function firebase() {
    if (!fb) {
      fb = Promise.all([import(SDK + 'firebase-app.js'), import(SDK + 'firebase-auth.js')]).then(([app, auth]) => {
        const a = app.getApps().length ? app.getApp() : app.initializeApp(FIREBASE);
        return { auth: auth.getAuth(a), lib: auth };
      });
      fb.catch((e) => { fb = null; note('signin-library-failed', { message: String(e && e.message) }); });
    }
    return fb;
  }
  /** Fetched ahead, so that the click opens Google's window at once: a window
   *  opened after an await is a pop-up the browser may block. */
  const warm = () => { if (!user() && !inApp()) firebase().catch(() => {}); };

  function why(code, e) {
    if (/popup-closed-by-user|cancelled-popup-request|user-cancelled/.test(code)) return 'חלון הכניסה נסגר לפני שהסתיים.';
    if (/popup-blocked/.test(code)) return 'הדפדפן חסם את חלון הכניסה. צריך לאפשר חלונות קופצים לאתר הזה ולנסות שוב.';
    if (/network-request-failed/.test(code)) return 'החיבור נפל באמצע. נסה שוב.';
    if (/operation-not-allowed|configuration-not-found|unauthorized-domain|invalid-api-key|internal-error/.test(code)) {
      return 'הכניסה עם Google עוד לא מופעלת עד הסוף. הפרטים נשמרו לאורי.';
    }
    return (e && e.message) || 'הכניסה לא הצליחה. נסה שוב.';
  }

  /** Google's window, then the worker, then editor mode. Resolves to null on
   *  success or to a Hebrew sentence saying what went wrong. */
  async function signIn() {
    if (inApp()) return 'בתוך האפליקציה Google לא מאפשר להיכנס. אפשר להיכנס מהאתר בדפדפן, ושם הכול עובד.';
    note('signin-start', {});
    let f;
    try {
      f = await firebase();
    } catch (e) {
      return 'לא הצלחתי לטעון את הכניסה של Google. בדוק את החיבור ונסה שוב.';
    }
    let idToken;
    try {
      const res = await f.lib.signInWithPopup(f.auth, new f.lib.GoogleAuthProvider());
      idToken = await res.user.getIdToken();
    } catch (e) {
      const code = (e && e.code) || 'unknown';
      note('signin-error', { code, message: String(e && e.message).slice(0, 300) });
      return why(code, e);
    }
    let r;
    try {
      r = await call('/login', 'POST', { idToken });
    } catch (e) {
      note('signin-refused', { status: e.status, message: e.message });
      return e.message;
    } finally {
      f.lib.signOut(f.auth).catch(() => {});      // the worker's session takes over from here
    }
    localStorage.setItem(K_USER, JSON.stringify({ token: r.token, ...r.user }));
    const name = Store.named() || (r.user.name || '').split(' ')[0] || '';
    if (!(await Store.enable(name, r.token))) {
      note('signin-editor-refused', {});
      return 'נכנסת, אבל מצב העריכה לא נפתח. נסה לרענן את הדף.';
    }
    note('signin-ok', { role: r.user.role });
    refreshMenu();
    return null;
  }

  async function signOut() {
    if (token()) call('/logout', 'POST', {}).catch(() => {});
    localStorage.removeItem(K_USER);
    stopPolling();
    refreshMenu();
  }

  /** On load: a session the worker no longer knows (expired, or taken off the
   *  list) stops presenting as signed in. Offline changes nothing. */
  async function check() {
    if (!user()) { refreshMenu(); return; }
    try {
      const r = await call('/me');
      localStorage.setItem(K_USER, JSON.stringify({ ...user(), ...r.user }));
    } catch (e) {
      if (e.status === 401) { localStorage.removeItem(K_USER); Store.disable(); }
    }
    refreshMenu();
    if (user()) poll(true);
  }

  /* ---------- the conversation ---------- */

  let thread = [];
  let timer = null;
  let picture = null;                 // a data: URL waiting to go with the next message

  const waiting = () => thread.some((m) => m.status === 'new' || m.status === 'working');
  const sheet = () => document.getElementById('ask-sheet');
  const isOpen = () => sheet() && !sheet().hidden;

  function refreshMenu() {
    const btn = document.getElementById('ask-btn');
    if (btn) btn.hidden = !user();
    const dot = document.getElementById('ask-dot');
    if (dot) {
      const newest = thread.filter((m) => m.replied).map((m) => m.replied).sort().pop() || '';
      dot.hidden = !(user() && newest && newest > (localStorage.getItem(K_SEEN) || ''));
    }
  }

  function stopPolling() { clearTimeout(timer); timer = null; }

  /** Ask again soon while Claude is working, rarely otherwise. */
  async function poll(once) {
    stopPolling();
    if (!user()) return;
    try {
      thread = (await call('/ask')).messages || [];
    } catch (e) {
      if (e.status === 401) { await signOut(); Store.disable(); return; }
    }
    if (isOpen()) { draw(); markSeen(); }
    refreshMenu();
    if (once && !waiting() && !isOpen()) return;
    timer = setTimeout(() => poll(false), waiting() ? (isOpen() ? 5000 : 20000) : (isOpen() ? 30000 : 120000));
  }

  function markSeen() {
    const newest = thread.filter((m) => m.replied).map((m) => m.replied).sort().pop();
    if (newest) localStorage.setItem(K_SEEN, newest);
  }

  /** A little markdown: bold, code, links, line breaks. Escaped first. */
  function md(text) {
    return esc(text)
      .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/(https?:\/\/[^\s<)]+)/g, '<a href="$1" target="_blank" rel="noopener">$1</a>')
      .replace(/\n/g, '<br>');
  }

  const when = (iso) => {
    if (!iso) return '';
    const d = new Date(iso);
    return d.toLocaleString('he-IL', { day: 'numeric', month: 'numeric', hour: '2-digit', minute: '2-digit' });
  };

  function draw() {
    const box = document.getElementById('ask-thread');
    if (!box) return;
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    box.innerHTML = thread.length ? thread.map((m) => `
      <div class="ask-me"><div class="ask-bubble">${md(m.text)}${m.has_image ? '<div class="ask-pic-note">📎 תמונה</div>' : ''}</div>
        <div class="ask-when">${when(m.created)}</div></div>
      ${m.reply ? `<div class="ask-claude"><div class="ask-bubble">${md(m.reply)}</div>
        <div class="ask-when">קלוד · ${when(m.replied)}</div></div>`
        : `<div class="ask-claude"><div class="ask-bubble ask-wait">${m.status === 'working' ? 'קלוד עובד על זה…' : 'ממתין לקלוד…'}</div></div>`}`).join('')
      : `<p class="ask-empty">${isOwner()
        ? 'אפשר לשאול כל דבר על דרך קיצור, וגם לבקש שינויים באפליקציה. אני עונה תוך שניות כשהמחשב של אורי דלוק.'
        : 'אפשר לשאול אותי כל דבר על דרך קיצור: השבילים, הנתונים, האפליקציה, התוכניות. אני עונה תוך שניות כשהמחשב של אורי דלוק.'}</p>`;
    if (nearBottom || !box.dataset.drawn) box.scrollTop = box.scrollHeight;
    box.dataset.drawn = '1';
  }

  function build() {
    if (sheet()) return;
    const s = document.createElement('div');
    s.id = 'ask-sheet';
    s.className = 'sheet';
    s.hidden = true;
    s.setAttribute('role', 'dialog');
    s.setAttribute('aria-modal', 'true');
    s.setAttribute('aria-label', 'שיחה עם קלוד');
    s.innerHTML = `<div class="sheet-card ask-card">
      <header class="sheet-head"><h2>שיחה עם קלוד</h2>
        <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button></header>
      <p class="sheet-lead" id="ask-lead"></p>
      <div id="ask-thread" class="ask-thread"></div>
      <div id="ask-pic" class="ask-pic" hidden></div>
      <p id="ask-msg" class="pub-msg" hidden></p>
      <div class="ask-compose">
        <textarea id="ask-text" rows="2" maxlength="8000" placeholder="כתוב לקלוד…"></textarea>
        <div class="ask-row">
          <label class="ask-attach" title="צירוף תמונה">📎<input id="ask-file" type="file" accept="image/*" hidden></label>
          <button class="big-act primary ask-send" data-act="send"><b>שלח</b></button>
        </div>
      </div></div>`;
    document.body.appendChild(s);
    s.addEventListener('click', (e) => {
      if (e.target === s) { close(); return; }
      const b = e.target.closest('[data-act]');
      if (!b) return;
      if (b.dataset.act === 'close') close();
      if (b.dataset.act === 'send') send();
      if (b.dataset.act === 'unpic') { picture = null; drawPic(); }
    });
    s.querySelector('#ask-file').addEventListener('change', (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) attach(f);
      e.target.value = '';
    });
    s.addEventListener('paste', (e) => {
      const item = [...(e.clipboardData ? e.clipboardData.items : [])].find((i) => i.type.startsWith('image/'));
      if (item) { e.preventDefault(); attach(item.getAsFile()); }
    });
    s.querySelector('#ask-text').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) send();
    });
  }

  function say(text, bad) {
    const m = document.getElementById('ask-msg');
    if (!m) return;
    m.hidden = !text;
    m.textContent = text || '';
    m.className = bad ? 'pub-msg bad' : 'pub-msg';
  }

  /** Shrunk to 1600 pixels in the browser, the way trail photos are. */
  function attach(file) {
    const img = new Image();
    img.onload = async () => {
      const scale = Math.min(1, 1600 / Math.max(img.width, img.height));
      const c = document.createElement('canvas');
      c.width = Math.round(img.width * scale);
      c.height = Math.round(img.height * scale);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(img.src);
      const blob = await Store.squeeze(c, 0.85);
      const r = new FileReader();
      r.onload = () => { picture = r.result; drawPic(); };
      r.readAsDataURL(blob);
    };
    img.onerror = () => say('לא הצלחתי לקרוא את התמונה.', true);
    img.src = URL.createObjectURL(file);
  }

  function drawPic() {
    const p = document.getElementById('ask-pic');
    if (!p) return;
    p.hidden = !picture;
    p.innerHTML = picture ? `<img src="${picture}" alt=""><button data-act="unpic" aria-label="הסרת התמונה">&times;</button>` : '';
  }

  async function send() {
    const box = document.getElementById('ask-text');
    const text = box.value.trim();
    if (!text) { box.focus(); return; }
    const btn = sheet().querySelector('[data-act="send"]');
    btn.disabled = true;
    say('');
    try {
      const r = await call('/ask', 'POST', {
        text,
        image: picture,
        context: { view: location.search.slice(0, 500), w: innerWidth, h: innerHeight,
                   editor: Store.isEditor(), ua: navigator.userAgent.slice(0, 200) }
      });
      thread.push(r.message);
      box.value = '';
      picture = null;
      drawPic();
      draw();
      poll(false);
    } catch (e) {
      note('ask-send-failed', { status: e.status, message: e.message });
      say('ההודעה לא נשלחה: ' + e.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  function open() {
    if (!user()) return;
    build();
    document.getElementById('ask-lead').textContent = isOwner()
      ? 'אני קלוד. אצלך אני יכול לענות על כל שאלה, וגם לשנות את האפליקציה, לפרסם ולפרוס, כמו בסשן במחשב.'
      : 'אני קלוד. אפשר לשאול אותי כל דבר על דרך קיצור ואענה. שינויים בתוכנה עצמה עוברים דרך אורי.';
    sheet().hidden = false;
    draw();
    markSeen();
    refreshMenu();
    poll(false);
    setTimeout(() => document.getElementById('ask-text').focus(), 60);
  }

  function close() {
    if (sheet()) sheet().hidden = true;
    poll(true);
  }

  function wire() {
    const btn = document.getElementById('ask-btn');
    if (btn) btn.addEventListener('click', open);
    check();
  }

  return { user, isOwner, inApp, signIn, signOut, check, open, warm, wire, note };
})();
