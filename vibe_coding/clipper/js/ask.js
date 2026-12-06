/* ask.js: "Ask Claude", a conversation with Claude from inside the clipper.
 * The user writes a question, a problem or a request, with a screenshot if they like. The messages go to a small
 * server (a Cloudflare Worker) that keeps them. A job on the developer's computer checks it every few minutes, has
 * Claude answer (and, when the request is a change, make it in the app), and the answer shows up here.
 * Sending needs an access code, given once (or in the link as #ask=CODE) and kept in this browser.
 */
window.C = window.C || {};

C.ask = (() => {
  const API = 'https://clipper-ask.orimosenzon.workers.dev';
  const KEY = 'clipper.askKey';
  const SEEN = 'clipper.askSeen';     // the newest answer the user has already seen (ISO time)

  Object.assign(C.STR.en, {
    askBtn: 'Ask Claude',
    tipAsk: 'Write to Claude: a question, something that does not work, or something you would like the clipper to do',
    askTitle: 'Ask Claude',
    askIntro: 'Write to Claude about the clipper: a question, something that doesn’t work, or something you’d like it to do. Claude reads it within about 15 minutes and answers here. If you ask for a change, Claude makes it in the app and tells you what to look for.',
    askCodeLbl: 'Your access code (Ori sent it to you)',
    askCodeSave: 'Save',
    askCodeBad: 'That code didn’t work. Check it and try again.',
    askPh: 'Write here… (you can paste a screenshot with Ctrl+V)',
    askShot: '📎 Add a screenshot',
    askSend: 'Send',
    askSending: 'Sending…',
    askEmpty: 'No messages yet.',
    askYou: 'You',
    askClaude: 'Claude',
    askWaiting: 'Claude will answer here soon.',
    askWorking: 'Claude is working on it…',
    askSent: 'Sent. Claude will answer here within about 15 minutes.',
    askFail: 'Could not send. Check the internet connection and try again.',
    askLoadFail: 'Could not load the conversation. Check the internet connection.',
    askShotAttached: 'Screenshot attached',
    askNew: 'Claude answered',
  });
  Object.assign(C.STR.he, {
    askBtn: 'שאל את קלוד',
    tipAsk: 'לכתוב לקלוד: שאלה, משהו שלא עובד, או משהו שהיית רוצה שהקליפר יעשה',
    askTitle: 'שאל את קלוד',
    askIntro: 'כתוב לקלוד על הקליפר: שאלה, משהו שלא עובד, או משהו שהיית רוצה שהוא יעשה. קלוד קורא תוך כרבע שעה ועונה כאן. אם ביקשת שינוי, קלוד עושה אותו באפליקציה ואומר לך איפה לראות אותו.',
    askCodeLbl: 'קוד הגישה שלך (אורי שלח לך)',
    askCodeSave: 'שמור',
    askCodeBad: 'הקוד לא עבד. כדאי לבדוק אותו ולנסות שוב.',
    askPh: 'כתוב כאן… (אפשר להדביק צילום מסך עם Ctrl+V)',
    askShot: '📎 צרף צילום מסך',
    askSend: 'שלח',
    askSending: 'שולח…',
    askEmpty: 'עוד אין הודעות.',
    askYou: 'אתה',
    askClaude: 'קלוד',
    askWaiting: 'קלוד יענה כאן בקרוב.',
    askWorking: 'קלוד עובד על זה…',
    askSent: 'נשלח. קלוד יענה כאן תוך כרבע שעה בערך.',
    askFail: 'השליחה נכשלה. כדאי לבדוק את החיבור לאינטרנט ולנסות שוב.',
    askLoadFail: 'לא הצלחתי לטעון את השיחה. כדאי לבדוק את החיבור לאינטרנט.',
    askShotAttached: 'צילום מסך מצורף',
    askNew: 'קלוד ענה',
  });

  const $ = (id) => document.getElementById(id);
  const t = (k) => C.t(k);
  let msgs = [];
  let image = null;          // data: URL of the screenshot waiting to be sent
  let timer = null;
  let loaded = false;        // a new answer pops a toast only after the first load

  const getKey = () => { try { return localStorage.getItem(KEY) || ''; } catch { return ''; } };
  const setKey = (k) => { try { localStorage.setItem(KEY, k); } catch {} };

  // A link like …/clipper/#ask=CODE stores the code and removes it from the address bar.
  const m = location.hash.match(/(?:^#|&)ask=([^&]+)/);
  if (m) {
    setKey(decodeURIComponent(m[1]).trim());
    history.replaceState(null, '', location.pathname + location.search);
  }

  async function api(method, body) {
    const r = await fetch(API + '/api/messages', {
      method,
      headers: { 'X-Ask-Key': getKey(), ...(body ? { 'Content-Type': 'application/json' } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
    if (r.status === 401) { const e = new Error('bad key'); e.badKey = true; throw e; }
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r.json();
  }

  // ── what the page tells Claude along with the message ─────────────────────
  function context() {
    const tab = document.querySelector('.tab.on');
    let log = '';
    try { log = C.log.text().split('\n').slice(-80).join('\n'); } catch {}
    return {
      version: ($('verTag') || {}).textContent || '',
      lang: C.lang,
      window: `${innerWidth}x${innerHeight}`,
      screen: `${screen.width}x${screen.height}@${devicePixelRatio}`,
      ua: navigator.userAgent,
      tab: tab ? tab.dataset.tab : null,
      file: ($('fileName') || {}).textContent || '',
      log,
    };
  }

  // ── screenshot: shrink to at most 1600px, as JPEG ─────────────────────────
  function readImage(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        const s = Math.min(1, 1600 / Math.max(img.width, img.height));
        const cv = document.createElement('canvas');
        cv.width = Math.round(img.width * s); cv.height = Math.round(img.height * s);
        cv.getContext('2d').drawImage(img, 0, 0, cv.width, cv.height);
        URL.revokeObjectURL(url);
        resolve(cv.toDataURL('image/jpeg', 0.85));
      };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('not an image')); };
      img.src = url;
    });
  }
  async function attach(file) {
    if (!file || !file.type.startsWith('image/')) return;
    try { image = await readImage(file); } catch { image = null; }
    renderShot();
  }
  function renderShot() {
    const box = $('askShotPrev');
    box.hidden = !image;
    box.querySelector('img').src = image || '';
  }

  // ── drawing the conversation ──────────────────────────────────────────────
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  // Plain text with a little of what Claude writes: links, **bold**, `code`.
  const rich = (s) => esc(s)
    .replace(/(https?:\/\/[^\s<]+[^\s<.,;:!?)])/g, '<a href="$1" target="_blank" rel="noopener">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
  const when = (iso) => new Date(iso).toLocaleString(C.lang === 'he' ? 'he-IL' : 'en-GB',
    { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });

  function render() {
    const box = $('askThread');
    if (!msgs.length) { box.innerHTML = `<div class="ask-empty">${t('askEmpty')}</div>`; return; }
    box.innerHTML = msgs.map((m) => {
      const mine = `<div class="ask-msg me"><div class="ask-who">${t('askYou')} · ${when(m.created)}</div>`
        + (m.text ? `<div class="ask-body">${rich(m.text)}</div>` : '')
        + (m.has_image ? `<div class="ask-att">📎 ${t('askShotAttached')}</div>` : '') + '</div>';
      const theirs = m.reply
        ? `<div class="ask-msg claude"><div class="ask-who">${t('askClaude')} · ${when(m.replied)}</div><div class="ask-body">${rich(m.reply)}</div></div>`
        : `<div class="ask-msg claude pending">${t(m.status === 'working' ? 'askWorking' : 'askWaiting')}</div>`;
      return mine + theirs;
    }).join('');
    box.scrollTop = box.scrollHeight;
  }

  // ── the dot on the button: an answer the user has not seen yet ────────────
  const newest = () => msgs.reduce((a, m) => (m.replied && m.replied > a ? m.replied : a), '');
  function markSeen() { try { localStorage.setItem(SEEN, newest()); } catch {} badge(); }
  function badge() {
    let seen = '';
    try { seen = localStorage.getItem(SEEN) || ''; } catch {}
    const unread = newest() > seen;
    $('btnAsk').classList.toggle('unread', unread);
    return unread;
  }

  async function load(quiet) {
    if (!getKey()) return;
    try {
      const before = newest();
      msgs = (await api('GET')).messages || [];
      if ($('askDlg').open) { render(); markSeen(); }
      else if (badge() && loaded && newest() !== before) C.toast('💬 ' + t('askNew'), 6000);
      loaded = true;
    } catch (e) {
      if (e.badKey) { showGate(true); return; }
      if (!quiet) $('askStatus').textContent = t('askLoadFail');
    }
  }

  function showGate(bad) {
    const has = !!getKey() && !bad;
    $('askGate').hidden = has;
    $('askMain').hidden = !has;
    $('askCodeErr').hidden = !bad;
    if (!has) setTimeout(() => $('askCode').focus(), 0);
  }

  function schedule() {
    clearInterval(timer);
    // Every 20 seconds while the window is open, every 3 minutes otherwise.
    timer = setInterval(() => { if (!document.hidden) load(true); }, $('askDlg').open ? 20000 : 180000);
  }

  function open() {
    $('askStatus').textContent = '';
    showGate(false);
    render();
    $('askDlg').showModal();
    schedule();
    if (getKey()) { load(); markSeen(); setTimeout(() => $('askText').focus(), 0); }
  }

  async function send() {
    const text = $('askText').value.trim();
    if (!text && !image) return;
    const btn = $('askSend');
    btn.disabled = true; btn.textContent = t('askSending');
    $('askStatus').textContent = '';
    try {
      const r = await api('POST', { text, image, context: context() });
      msgs.push(r.message);
      $('askText').value = ''; image = null; renderShot();
      render();
      $('askStatus').textContent = t('askSent');
      C.log.info('ask sent', { id: r.message.id });
    } catch (e) {
      if (e.badKey) showGate(true);
      else $('askStatus').textContent = t('askFail');
      C.log.warn('ask failed', String(e));
    } finally {
      btn.disabled = false; btn.textContent = t('askSend');
    }
  }

  function init() {
    $('btnAsk').addEventListener('click', open);
    $('askClose').addEventListener('click', () => $('askDlg').close());
    $('askDlg').addEventListener('close', schedule);
    $('askCodeSave').addEventListener('click', async () => {
      const k = $('askCode').value.trim();
      if (!k) return;
      setKey(k);
      try { msgs = (await api('GET')).messages || []; showGate(false); render(); markSeen(); $('askText').focus(); }
      catch (e) { if (e.badKey) { setKey(''); showGate(true); } else $('askStatus').textContent = t('askLoadFail'); }
    });
    $('askCode').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('askCodeSave').click(); });
    $('askSend').addEventListener('click', send);
    $('askText').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) send(); });
    $('askText').addEventListener('paste', (e) => {
      const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith('image/'));
      if (f) { e.preventDefault(); attach(f); }
    });
    $('askShotBtn').addEventListener('click', () => $('askShotFile').click());
    $('askShotFile').addEventListener('change', (e) => { attach(e.target.files[0]); e.target.value = ''; });
    $('askShotDel').addEventListener('click', () => { image = null; renderShot(); });
    load(true);
    schedule();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();

  return { open, load, get messages() { return msgs; } };
})();
