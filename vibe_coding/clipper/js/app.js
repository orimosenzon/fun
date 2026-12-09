/* app.js: מחבר את הכול: טעינת סרטון, תצוגה מקדימה, טיימליין, מיתוג וייצוא. */
(() => {
  const { $, t, clamp, fmtTime, parseTime, toast } = C;

  const src = $('srcVideo');
  const introV = $('introVideo');
  const outroV = $('outroVideo');
  const outroTallV = $('outroTallVideo');
  const preview = $('preview');
  const pctx = preview.getContext('2d', { alpha: false });

  // ── מצב ────────────────────────────────────────────────────────────────
  const S = {
    file: null,          // הסרטון הפתוח
    dur: 0,
    selIn: 0, selOut: 0,
    brand: { logo: null, intro: null, outro: null, outroTall: null },   // Blob לכל אחד
    brandFrom: {},       // 'folder' אם הגיע מתיקיית brand/ ולא מהמשתמש
    logoImg: null,
    set: {               // הגדרות שנשמרות בין ביקורים
      platform: 'ig_reels', format: '9:16', guides: true, quality: '1080', fades: true,
      zoom: 1, px: 0.5, py: 0.5, fill: 'blur', fillColor: '#000000',      // המסגור הכללי
      textOn: false, textTop: '', textBottom: '', textSize: 7, textColor: '#ffffff',
      batchText: '',
      captions: {},        // כיתובים לכל הקלטה: { 'שם|אורך': [כיתוב] }, ראה compose.js
      cuts: {},            // קטעים שהוסרו מאמצע ההקלטה: { 'שם|אורך': [[מ, עד]] }, ממוין וממוזג
      frames: {},          // מסגור נפרד לסרטונים מהרשימה: { 'מ-עד+מ-עד': { zoom, px, py } }
      corner: 'tr', logoSize: 18, logoOpacity: 0.9, logoAll: false,
      use: { intro: true, outro: true, logo: true },   // מה נכנס לסרטון (הקבצים נשארים גם כשלא מסומן)
      tab: 'clips',
      volume: 1, muted: false,
      musicVol: 0.15,      // מוזיקת רקע: שקטה מספיק כדי שהדיבור יישמע בבירור
    },
    mode: 'idle',        // idle | play | sequence | export
    seq: null,
    scrubbing: false,
    music: null,         // { blob, name }: השיר שנבחר לסרטון הזה (לא נשמר, בוחרים כל פעם)
    cutEdit: null,       // בזמן שמסמנים קטע להסרה: { clip: [מ, עד] של הקטע עצמו, orig: הקטע שעורכים או null }
  };
  window.__clipper = S;  // לבדיקות אוטומטיות

  // ── עזרים ──────────────────────────────────────────────────────────────
  const plat = () => C.platform(S.set.platform);
  const safe = () => plat()?.safe || C.DEFAULT_SAFE;
  // כיתובים נשמרים לפי ההקלטה (שם + אורך), כי הזמנים שלהם הם רגעים בהקלטה הזו
  const capKey = () => (S.file ? `${S.file.name}|${Math.round(S.dur)}` : null);
  const caps = () => { const k = capKey(); return k ? (S.set.captions[k] ||= []) : []; };
  let capSel = null;     // id של הכיתוב שנערך
  let capDrag = null;    // גרירת כיתוב על התצוגה
  const capCur = () => caps().find((c) => c.id === capSel) || null;
  // ── קטעים שהוסרו מאמצע הסרטון ───────────────────────────────────────────
  // נשמרים לפי ההקלטה, כמו הכיתובים: רגע שהוסר לא נכנס לשום סרטון שנוצר ממנה,
  // לא מהקטע המסומן ולא מהרשימה. מה שנשאר משני הצדדים מתחבר, כמו טווחים עם And ברשימה.
  const MIN_PART = 0.2;   // שארית קצרה מזה בין שני קטעים שהוסרו לא שווה חלק משלה
  const cuts = () => S.set.cuts[capKey()] || [];
  /** הטווחים שנשארים אחרי שמורידים מהם את הקטעים שהוסרו */
  function keep(ranges, holes = cuts()) {
    const out = [];
    for (let [a, b] of ranges) {
      for (const [x, y] of holes) {
        if (y <= a || x >= b) continue;
        if (x - a >= MIN_PART) out.push([a, x]);
        a = Math.max(a, y);
        if (a >= b) break;
      }
      if (b - a >= MIN_PART) out.push([a, b]);
    }
    return out;
  }
  const effLen = (ranges) => keep(ranges).reduce((sum, [a, b]) => sum + b - a, 0);
  /** הקטע שממנו נוצר הסרטון. בזמן שמסמנים מה להסיר, הבחירה בטיימליין היא הקטע שמסירים והקטע עצמו שמור בצד */
  const clipRange = () => (S.cutEdit ? S.cutEdit.clip : [S.selIn, S.selOut]);

  // ── מסגור לכל סרטון ─────────────────────────────────────────────────────
  // כשסרטון מהרשימה מסומן, הגרירה והזום חלים רק עליו (נשמר לפי הטווחים, כך שעריכה של
  // טקסט אחר בשורה לא מאבדת אותו). סרטון בלי מסגור משלו משתמש במסגור הכללי.
  const frameKey = (it) => it.ranges.map(([a, b]) => `${a}-${b}`).join('+');
  const curItem = () => (B.cur ? B.items.find((it) => it.text === B.cur && okItem(it)) || null : null);
  const ownFrame = (it) => (it ? S.set.frames[frameKey(it)] || null : null);
  const frameOf = (it) => ownFrame(it) || S.set;
  /** המסגור שמוצג עכשיו (לקריאה) */
  const F = () => frameOf(curItem());
  /** המסגור שמשנים עכשיו: בסרטון מסומן נוצר לו מסגור משלו, בהעתקה מהכללי */
  function FW() {
    const it = curItem();
    if (!it) return S.set;
    const k = frameKey(it);
    return (S.set.frames[k] ||= { zoom: S.set.zoom, px: S.set.px, py: S.set.py });
  }
  const frameLook = (f) => ({ zoom: f.zoom, px: f.px, py: f.py });

  const look = () => ({
    ...frameLook(F()), fill: S.set.fill, fillColor: S.set.fillColor,
    text: S.set.textOn ? { top: S.set.textTop, bottom: S.set.textBottom, size: S.set.textSize, color: S.set.textColor } : null,
    captions: caps(),
    logo: logoOn() ? S.logoImg : null, safe: safe(),
    corner: S.set.corner, logoSize: S.set.logoSize, logoOpacity: S.set.logoOpacity,
  });
  const logoOn = () => !!(S.logoImg && S.set.use.logo);
  const platName = () => (plat() ? plat().name[C.lang] : t('platCustom'));

  function outSize(short) {
    return C.compose.outputSize(S.set.format, src.videoWidth, src.videoHeight, short ?? +S.set.quality);
  }

  function saveSettings() { C.store.set('settings', S.set); }

  /** התצוגה המקדימה בגודל מוקטן (חצי מהפלט) כדי לחסוך עבודה בניגון */
  function sizePreview() {
    const { W, H } = outSize(540);
    if (preview.width !== W || preview.height !== H) { preview.width = W; preview.height = H; }
    const full = outSize();
    $('formatHint').textContent = t('fmtHint', full.W, full.H, t('fmtFor')[S.set.format]);
    $('rngFrameZoom').max = Math.max(4, Math.ceil(coverZoom() * 1.5));
    $('platformNote').textContent = plat() ? plat().note[C.lang] : '';
    // אינסטגרם ורוב הרשתות דורשות AAC. כרום על לינוקס יודע רק Opus.
    const fmt = C.sequencer.pickFormat();
    const noAac = plat()?.needsAac && fmt && !fmt.mime.includes('mp4a');
    $('codecWarn').hidden = !noAac;
    if (noAac) $('codecWarn').textContent = t('noAacWarn', platName());
  }

  /** האורך הכולל (פתיחה + קטע + סיום) */
  const useIntro = () => S.set.use.intro && S.brand.intro && introV.duration ? introV : null;
  const useOutro = () => (S.set.use.outro ? pickOutro() : null);
  const brandSeconds = () => (useIntro()?.duration || 0) + (useOutro()?.duration || 0);

  /** הסיום שמתאים לפורמט: סרטון לאורך לפלט גבוה (9:16, 4:5), לרוחב לשאר.
   *  לפי הצורה של הסרטון עצמו ולא לפי המשבצת, ואם יש רק אחד משתמשים בו. */
  function pickOutro() {
    const have = [['outroTall', outroTallV], ['outro', outroV]].filter(([k, v]) => S.brand[k] && v.duration).map(([, v]) => v);
    if (!have.length) return null;
    const { W, H } = outSize();
    return have.find((v) => (v.videoHeight > v.videoWidth) === (H > W)) || have[0];
  }
  function totalSeconds() { return effLen([clipRange()]) + brandSeconds(); }

  const tooLong = () => !!(S.file && plat()?.maxSec && totalSeconds() > plat().maxSec + 0.05);

  /** סימון האזורים שהאפליקציה של הרשת מכסה. רק בתצוגה, אף פעם לא בקובץ. */
  function drawGuides(ctx, W, H) {
    const p = plat();
    if (!S.set.guides || !p) return;
    const z = p.safe;
    ctx.save();
    ctx.fillStyle = 'rgba(255, 77, 94, 0.18)';
    ctx.fillRect(0, 0, W, z.top * H);
    ctx.fillRect(0, H - z.bottom * H, W, z.bottom * H);
    ctx.fillRect(0, z.top * H, z.left * W, H * (1 - z.top - z.bottom));
    ctx.fillRect(W - z.right * W, z.top * H, z.right * W, H * (1 - z.top - z.bottom));
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.setLineDash([6, 5]);
    ctx.lineWidth = 1;
    ctx.strokeRect(z.left * W + 0.5, z.top * H + 0.5, W * (1 - z.left - z.right) - 1, H * (1 - z.top - z.bottom) - 1);
    ctx.restore();
  }

  function renderPlatforms() {
    const box = $('platforms');
    box.innerHTML = '';
    for (const p of C.PLATFORMS) {
      const b = document.createElement('button');
      b.dataset.id = p.id;
      const m = p.maxSec ? ` · ${t('maxLen', p.maxSec)}` : '';
      b.innerHTML = `<span class="pi">${p.icon}</span><span></span><span class="pm">${p.format}${m}</span>`;
      b.children[1].textContent = p.name[C.lang];
      b.classList.toggle('on', p.id === S.set.platform);
      box.appendChild(b);
    }
  }

  function drawPreview() {
    if (S.mode === 'sequence' || S.mode === 'export') { drawGhost(); return; }
    C.compose.draw(pctx, S.file ? src : null, preview.width, preview.height, { ...look(), logoOn: logoOn(), fade: 0 });
    drawGuides(pctx, preview.width, preview.height);
    drawCapFrame();
    setBadge(S.file ? 'stageMain' : '');
    drawGhost();
    if (S.mode === 'idle') snapMain();
  }

  // ── מסגור: גרירה וזום ישירות על התצוגה ───────────────────────────────────
  const ghost = $('ghost');
  const gctx = ghost.getContext('2d');
  const coverZoom = () => (S.file ? C.compose.coverZoom(src, preview.width, preview.height) : 1);
  const ZMIN = 0.5;
  const zmax = () => +$('rngFrameZoom').max;

  /** איפה הפריים של התוצאה מוצג בתוך הבמה (הקנבס מוצג ב-object-fit: contain) */
  function shownRect() {
    const b = preview.getBoundingClientRect();
    const s = Math.min(b.width / preview.width, b.height / preview.height);
    return { s, left: b.left + (b.width - preview.width * s) / 2, top: b.top + (b.height - preview.height * s) / 2, b };
  }

  /** החלקים שנחתכים מחוץ למסגרת, בשקיפות, כדי שיהיה ברור מה נשאר בחוץ */
  function drawGhost() {
    const dpr = window.devicePixelRatio || 1;
    const { s, left, top, b } = shownRect();
    const gw = Math.round(b.width * dpr), gh = Math.round(b.height * dpr);
    if (ghost.width !== gw || ghost.height !== gh) { ghost.width = gw; ghost.height = gh; }
    gctx.setTransform(1, 0, 0, 1, 0, 0);
    gctx.clearRect(0, 0, gw, gh);
    if (!S.file || S.mode === 'sequence' || S.mode === 'export') return;
    gctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ox = left - b.left, oy = top - b.top;
    const r = C.compose.place(src, preview.width, preview.height, look());
    gctx.globalAlpha = 0.28;
    gctx.drawImage(src, ox + r.x * s, oy + r.y * s, r.w * s, r.h * s);
    gctx.globalAlpha = 1;
    gctx.strokeStyle = 'rgba(255,255,255,0.5)';
    gctx.lineWidth = 1;
    gctx.strokeRect(ox - 0.5, oy - 0.5, preview.width * s + 1, preview.height * s + 1);
  }

  /** px/py חדשים כך שהנקודה (X, Y) בפריים תישאר מתחת לאצבע אחרי שינוי זום */
  function zoomAround(z, X, Y) {
    const W = preview.width, H = preview.height;
    const r0 = C.compose.place(src, W, H, look());
    const u = (X - r0.x) / r0.w, v = (Y - r0.y) / r0.h;
    const f = FW();
    f.zoom = clamp(z, ZMIN, zmax());
    const r1 = C.compose.place(src, W, H, look());
    const sx = W - r1.w, sy = H - r1.h;
    f.px = Math.abs(sx) > 0.5 ? clamp((X - u * r1.w) / sx, 0, 1) : 0.5;
    f.py = Math.abs(sy) > 0.5 ? clamp((Y - v * r1.h) / sy, 0, 1) : 0.5;
  }

  /** השורה מתחת לכותרת "מסגור": על מה חל המסגור שרואים עכשיו */
  function renderFrameScope() {
    const it = curItem();
    const box = $('frameScope');
    box.hidden = !it && !B.items.some((x) => x.n);
    $('frameScopeText').textContent = !it ? t('frScopeAll') : ownFrame(it) ? t('frScopeOwn', it.n) : t('frScopeNew', it.n);
    box.classList.toggle('own', !!ownFrame(it));
    $('btnFrameShared').hidden = !ownFrame(it);
    $('btnFrameDone').hidden = !it;
  }

  function syncFrameUI() {
    $('rngFrameZoom').value = F().zoom;
    $('zoomVal').textContent = `${Math.round(F().zoom * 100)}%`;
    renderFrameScope();
    for (const it of B.items) if (it.row) it.row.querySelector('.bl').textContent = rowLen(it);
  }

  let saveTimer = null;
  function frameChanged() {
    syncFrameUI();
    if (S.mode !== 'play') drawPreview();
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveSettings, 400);
  }

  const pointers = new Map();
  let drag = null;
  const canFrame = () => S.file && S.mode !== 'sequence' && S.mode !== 'export';
  const toFrame = (e) => { const { s, left, top } = shownRect(); return [(e.clientX - left) / s, (e.clientY - top) / s]; };

  preview.addEventListener('pointerdown', (e) => {
    if (!canFrame()) return;
    preview.setPointerCapture(e.pointerId);
    // כיתוב שמוצג עכשיו נגרר במקום התמונה
    const hit = pointers.size === 0 && capAt(toFrame(e));
    if (hit) {
      selectCap(hit.id, false);
      capDrag = { id: hit.id, start: toFrame(e), x: hit.x, y: hit.y };
      pointers.set(e.pointerId, toFrame(e));
      preview.classList.add('grabbing');
      return;
    }
    pointers.set(e.pointerId, toFrame(e));
    const r = C.compose.place(src, preview.width, preview.height, look());
    drag = { start: toFrame(e), px: F().px, py: F().py, sx: preview.width - r.w, sy: preview.height - r.h, pinch: null };
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      drag.pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), zoom: F().zoom };
    }
    preview.classList.add('grabbing');
  });
  preview.addEventListener('pointermove', (e) => {
    if (capDrag && pointers.has(e.pointerId)) {
      const c = caps().find((x) => x.id === capDrag.id);
      const p = toFrame(e);
      if (c) {
        c.x = clamp(capDrag.x + (p[0] - capDrag.start[0]) / preview.width, 0, 1);
        c.y = clamp(capDrag.y + (p[1] - capDrag.start[1]) / preview.height, 0, 1);
        capChanged();
      }
      return;
    }
    if (!drag || !pointers.has(e.pointerId)) return;
    const p = toFrame(e);
    pointers.set(e.pointerId, p);
    if (drag.pinch && pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (drag.pinch.d > 10) zoomAround(drag.pinch.zoom * (d / drag.pinch.d), (a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
    } else if (!drag.pinch) {
      // גרירה ימינה מזיזה את התמונה ימינה, בין אם היא קטנה מהמסגרת ובין אם גדולה ממנה
      if (Math.abs(drag.sx) > 0.5) FW().px = clamp(drag.px + (p[0] - drag.start[0]) / drag.sx, 0, 1);
      if (Math.abs(drag.sy) > 0.5) FW().py = clamp(drag.py + (p[1] - drag.start[1]) / drag.sy, 0, 1);
    }
    frameChanged();
  });
  const endDrag = (e) => {
    pointers.delete(e.pointerId);
    if (pointers.size === 0) { drag = null; capDrag = null; preview.classList.remove('grabbing'); }
  };
  preview.addEventListener('pointerup', endDrag);
  preview.addEventListener('pointercancel', endDrag);
  preview.addEventListener('wheel', (e) => {
    if (!canFrame()) return;
    e.preventDefault();
    // צביטה בטאצ'פד מגיעה ככגלגלת עם ctrlKey וצעדים קטנים
    const k = Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015));
    const [X, Y] = toFrame(e);
    zoomAround(F().zoom * k, X, Y);
    frameChanged();
  }, { passive: false });
  preview.addEventListener('dblclick', () => { if (canFrame()) { Object.assign(FW(), { zoom: 1, px: 0.5, py: 0.5 }); frameChanged(); } });
  window.addEventListener('resize', () => drawGhost());

  function setBadge(key) {
    const b = $('stageBadge');
    b.textContent = key ? t(key) : '';
    b.hidden = !key;
  }

  function updateTimes() {
    $('timecode').textContent = `${fmtTime(src.currentTime || 0)} / ${fmtTime(S.dur)}`;
    if (document.activeElement !== $('inIn')) $('inIn').value = fmtTime(S.selIn);
    if (document.activeElement !== $('inOut')) $('inOut').value = fmtTime(S.selOut);
    // אורך הקטע הוא מה שנשאר ממנו אחרי ההסרות. במצב הסרה השדות מראים את הקטע שמסירים
    const [ci, co] = clipRange();
    const net = effLen([[ci, co]]);
    $('selLen').textContent = S.cutEdit ? fmtTime(Math.max(0, S.selOut - S.selIn)) : fmtTime(net);
    $('selLen2').textContent = fmtTime(net);
    $('totalLen').textContent = fmtTime(totalSeconds());
    const long = tooLong();
    $('totalLen').classList.toggle('bad', long);
    $('lenWarn').hidden = !long;
    if (long) $('lenWarn').textContent = t('tooLong', fmtTime(totalSeconds()), fmtTime(plat().maxSec), platName());
  }

  function setSelection(a, b, fromTimeline) {
    a = clamp(a, 0, S.dur); b = clamp(b, 0, S.dur);
    if (b < a) [a, b] = [b, a];
    S.selIn = a; S.selOut = b;
    if (!fromTimeline) tl.setSelection(a, b);
    updateTimes();
    if (!S.cutEdit) writeBack();   // שורה מהרשימה מסומנת: הדיוק נכתב אליה (לא כשמסמנים קטע להסרה)
    updateBatchSum();   // הסיכום למטה ובלשונית תלוי באורך הקטע
  }

  // ── טיימליין ───────────────────────────────────────────────────────────
  const tl = C.Timeline($('timeline'), $('tlWrap'), {
    onSeek: (tt) => { stopAll(); src.currentTime = tt; tl.setPlayhead(tt); updateTimes(); },
    onSelect: (a, b, kind) => {
      // גרירה של קטע חדש היא בחירה חדשה, לא דיוק של השורה המסומנת. הזזת קצה כן מדייקת אותה.
      if (kind === 'track' && B.cur && !S.cutEdit) { B.cur = null; markCur(); }
      setSelection(a, b, true);
    },
    onScrub: (on) => { S.scrubbing = on; },
    onZoom: () => { $('rngZoom').value = tl.getZoom01(); },
    onRange: (key, k) => { const it = B.items.find((x) => x.text === key); if (it) showItem(it, k); },
  });

  src.addEventListener('seeked', () => { drawPreview(); tl.setPlayhead(src.currentTime); updateTimes(); });
  src.addEventListener('timeupdate', updateTimes);

  // ── טעינת סרטון ────────────────────────────────────────────────────────
  async function openFile(file) {
    if (!file) return;
    if (!file.type.startsWith('video/') && !/\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(file.name)) { toast(t('badFile')); return; }
    stopAll();
    toast(t('loading'), 1500);
    C.log.info('open file', { name: file.name, type: file.type, mb: +(file.size / 1048576).toFixed(1) });
    try {
      await C.log.time('load video', () => C.loadVideo(src, file));
    } catch (e) {
      toast(t('loadFailed'), 6000);
      return;
    }
    C.log.info('video', { w: src.videoWidth, h: src.videoHeight, dur: +src.duration.toFixed(2) });
    // הדפדפן פתח את הקובץ אבל לא את הווידאו שבו (אצלנו: HEVC מאייפון בכרום על לינוקס). רק קול, בלי תמונה.
    if (!src.videoWidth || !src.videoHeight) {
      C.log.error('no picture: the browser cannot decode this video codec', { name: file.name, type: file.type });
      src.removeAttribute('src'); src.load();
      toast(t('noPicture'), 10000);
      return;
    }
    S.file = file;
    S.dur = src.duration;
    $('fileName').textContent = file.name;
    $('dropzone').hidden = true;
    document.body.classList.add('has-video');
    sizePreview();
    tl.setDuration(S.dur, src.videoWidth / src.videoHeight);
    $('rngZoom').value = 0;
    // ברירת מחדל: כל הסרטון, עד דקה. בלי שורה מסומנת, כדי שהבחירה הזו לא תיכתב לרשימה
    B.cur = null; capSel = null; S.cutEdit = null;
    setSelection(0, Math.min(S.dur, 60));
    syncCutUI();
    renderCaps();
    Promise.all(caps().map(C.ensureFont)).then(drawPreview);
    drawPreview();
    updateTimes();
    B.status.clear();
    renderBatch();

    const n = clamp(Math.round(S.dur / 2), 24, 160);
    tl.setThumbCount(n);
    C.media.buildThumbs(file, S.dur, n, 56 * (window.devicePixelRatio || 1), (i, _t, bmp) => tl.setThumb(i, bmp));
    C.media.buildPeaks(file).then((p) => { if (S.file === file && p) tl.setPeaks(p); });
    C.log.info('settings', { platform: S.set.platform, format: S.set.format, use: S.set.use, list: B.items.filter((it) => it.n).length });
  }

  $('fileInput').addEventListener('change', (e) => { openFile(e.target.files[0]); e.target.value = ''; });
  $('btnOpen').addEventListener('click', () => $('fileInput').click());
  $('dropzone').addEventListener('click', () => $('fileInput').click());
  document.addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('dragging'); });
  document.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
  document.addEventListener('drop', (e) => {
    e.preventDefault();
    document.body.classList.remove('dragging');
    const f = e.dataTransfer.files[0];
    if (f) openFile(f);
  });

  // ── ניגון חופשי ────────────────────────────────────────────────────────
  let playStopAt = null;   // בניגון קטע: עוצרים בסוף הקטע
  let playSkips = [];      // קטעים שהוסרו: הניגון מדלג עליהם, כמו שהתוצאה תישמע

  function playLoop() {
    if (S.mode !== 'play') return;
    drawPreview();
    tl.setPlayhead(src.currentTime, true);
    updateTimes();
    const now = src.currentTime;
    const sk = playSkips.find(([a, b]) => now >= a - 0.02 && now < b - 0.05);
    if (sk) src.currentTime = sk[1];
    if (playStopAt != null && src.currentTime >= playStopAt) {
      stopAll();
      src.currentTime = playStopAt;
      return;
    }
    if (src.ended) { stopAll(); return; }
    requestAnimationFrame(playLoop);
  }

  function play(from, to, skips) {
    if (!S.file) { toast(t('noVideo')); return; }
    stopAll();
    const g = C.audio.gainFor(src);
    g.gain.cancelScheduledValues(0);
    g.gain.value = 1;
    if (from != null) src.currentTime = from;
    playStopAt = to ?? null;
    // קטע שהניגון מתחיל בתוכו מתנגן עד סופו: ככה אפשר לשמוע מה הוסר
    const t0 = src.currentTime;
    playSkips = (skips || cuts()).filter(([a, b]) => !(t0 > a + 0.01 && t0 < b - 0.01));
    S.mode = 'play';
    $('btnPlay').textContent = '⏸';
    src.play().then(() => requestAnimationFrame(playLoop)).catch((e) => { console.warn(e); stopAll(); });
  }

  function stopAll() {
    if (S.seq) { S.seq.abort(); S.seq = null; }
    if (S.mode === 'play') src.pause();
    if (S.mode !== 'export') S.mode = 'idle';
    playStopAt = null;
    $('btnPlay').textContent = '▶';
  }

  $('btnPlay').addEventListener('click', () => (S.mode === 'play' || S.mode === 'sequence' ? stopAll() : play()));
  $('btnBack').addEventListener('click', () => { stopAll(); src.currentTime = S.selIn; });
  const stepFrame = (d) => { stopAll(); src.currentTime = clamp(src.currentTime + d, 0, S.dur); };
  $('btnFrameBack').addEventListener('click', () => stepFrame(-1 / 30));
  $('btnFrameFwd').addEventListener('click', () => stepFrame(1 / 30));
  $('btnJumpBack').addEventListener('click', () => stepFrame(-5));
  $('btnJumpFwd').addEventListener('click', () => stepFrame(5));

  // עוצמה: נשלטת בגיין הראשי של WebAudio, כי הקול של כל הסרטונים עובר דרכו
  function applyVolume() {
    const v = S.set.muted ? 0 : S.set.volume;
    C.audio.setVolume(v);
    $('btnMute').textContent = v === 0 ? '🔇' : '🔊';
    $('btnMute').classList.toggle('off', v === 0);
    $('rngVolume').value = S.set.volume;
  }
  $('btnMute').addEventListener('click', () => { S.set.muted = !S.set.muted; applyVolume(); saveSettings(); });
  $('rngVolume').addEventListener('input', (e) => { S.set.volume = +e.target.value; S.set.muted = false; applyVolume(); saveSettings(); });
  $('btnSetIn').addEventListener('click', () => setSelection(src.currentTime, Math.max(src.currentTime + 0.1, S.selOut)));
  $('btnSetOut').addEventListener('click', () => setSelection(Math.min(S.selIn, src.currentTime - 0.1), src.currentTime));
  $('btnPlaySel').addEventListener('click', () => {
    const [a, b] = clipRange();
    play(a, b, S.cutEdit ? [...cuts(), [S.selIn, S.selOut]] : null);   // במצב הסרה: כאילו הקטע כבר הוסר
  });

  // ── רצף מלא (פתיחה + קטע + סיום) ────────────────────────────────────────
  /** ranges: טווחי הקטע בסרטון המקור. כמה טווחים = כמה חלקים ברצף, עם דהייה ביניהם.
   *  frame: המסגור של הקטע (ברירת מחדל: מה שמוצג עכשיו) */
  function buildParts(ranges = [clipRange()], frame = F()) {
    ranges = keep(ranges);   // בלי מה שהוסר מהאמצע: כל חלק שנשאר הוא חלק ברצף
    const parts = [];
    // פתיחה וסיום אף פעם לא נחתכים: יש בהם טקסט וכתובות שחייבים להיראות במלואם
    const brandLook = { zoom: 1, px: 0.5, py: 0.5, text: null, captions: null };
    if (useIntro()) parts.push({ video: introV, from: 0, to: introV.duration, logo: S.set.logoAll && logoOn(), look: brandLook, label: t('stageIntro') });
    ranges.forEach(([from, to], k) => parts.push({
      video: src, from, to, logo: logoOn(), look: frameLook(frame), music: true,
      label: ranges.length > 1 ? `${t('stageMain')} ${k + 1}/${ranges.length}` : t('stageMain'),
    }));
    const ov = useOutro();
    if (ov) parts.push({ video: ov, from: 0, to: ov.duration, logo: S.set.logoAll && logoOn(), look: brandLook, label: t('stageOutro') });
    return parts;
  }

  function checkReady() {
    if (!S.file) { toast(t('noVideo')); return false; }
    if (cutBusy()) return false;
    if (effLen([clipRange()]) < 0.2) { toast(t('selTooShort')); return false; }
    return true;
  }

  async function playSequence(parts) {
    stopAll();
    S.mode = 'sequence';
    drawGhost();
    $('btnPlay').textContent = '⏸';
    S.seq = C.sequencer.run({
      parts, canvas: preview, look: look(), fades: S.set.fades, record: null, music: musicOpt(),
      onProgress: (_f, label) => { if (label) $('stageBadge').textContent = label; $('stageBadge').hidden = !label; tl.setPlayhead(src.currentTime); },
    });
    try { await S.seq.done; } catch (e) { console.warn(e); }
    if (S.mode === 'sequence') S.mode = 'idle';
    S.seq = null;
    $('btnPlay').textContent = '▶';
    drawPreview();
  }

  $('btnPlayAll').addEventListener('click', () => {
    if (S.mode === 'sequence') { stopAll(); drawPreview(); return; }
    if (!checkReady()) return;
    playSequence(buildParts());
  });

  // ── ייצוא ──────────────────────────────────────────────────────────────
  /** מקליט רצף אחד לקובץ. ההתקדמות מדווחת דרך onProgress(שבר, תווית). */
  async function makeVideo(parts, onProgress) {
    await Promise.all(caps().map(C.ensureFont));   // קנבס לא מחכה לגופן, אז מחכים לו לפני שמתחילים
    const fmt = C.sequencer.pickFormat();
    const { W, H } = outSize();
    const cv = document.createElement('canvas');
    cv.width = W; cv.height = H;
    // ~0.15 ביט לפיקסל בשנייה ב-30fps: 1080×1920 ≈ 9.3Mbps. מספיק בשביל לשרוד את הדחיסה החוזרת של הרשתות.
    const bitrate = Math.round(W * H * 30 * 0.15);
    const t0 = performance.now();
    C.log.info('export start', { W, H, mime: fmt.mime, bitrate, parts: parts.map((p) => `${p.label} ${p.from.toFixed(2)}-${p.to.toFixed(2)}`) });
    const seq = S.seq = C.sequencer.run({
      parts, canvas: cv, look: look(), fades: S.set.fades, music: musicOpt(),
      record: { mime: fmt.mime, bitrate },
      onFrame: (c) => pctx.drawImage(c, 0, 0, preview.width, preview.height),
      onProgress: (f, label) => {
        onProgress(f, label);
        if (label) { $('stageBadge').textContent = label; $('stageBadge').hidden = false; }
      },
    });
    let blob = null, err = null;
    try { blob = await seq.done; } catch (e) { err = e; console.error(e); }
    S.seq = null;
    window.__lastStats = seq.stats;   // לבדיקות: קצב הלולאה בכל חלק
    C.log[err ? 'error' : 'info']('export end', { mb: blob ? +(blob.size / 1048576).toFixed(2) : null, err: err ? String(err) : null, s: Math.round((performance.now() - t0) / 1000), stats: seq.stats });
    const seconds = parts.reduce((s, p) => s + p.to - p.from, 0);
    return { blob, err, fmt, W, H, seconds, took: (performance.now() - t0) / 1000, stats: seq.stats };
  }

  function beginExport() {
    if (S.mode === 'export') return false;
    if (!C.sequencer.pickFormat()) { toast(t('noRecorder'), 6000); return false; }
    stopAll();
    S.mode = 'export';
    document.body.classList.add('exporting');
    drawGhost();
    return true;
  }
  function endExport() {
    S.mode = 'idle';
    document.body.classList.remove('exporting');
    drawPreview();
  }

  $('btnExport').addEventListener('click', async () => {
    if (S.mode === 'export') return;
    if (!checkReady()) return;
    if (!beginExport()) return;
    $('result').hidden = true;
    $('progress').hidden = false;
    $('dockActions').hidden = true;
    $('keepOpen').hidden = false;
    $('progFill').style.width = '0%';

    const parts = buildParts();
    const r = await makeVideo(parts, (f, label) => {
      $('progFill').style.width = `${(f * 100).toFixed(1)}%`;
      $('progText').textContent = label ? t('exporting', Math.round(f * 100), label) : t('finishing');
    });
    $('progress').hidden = true;
    $('dockActions').hidden = false;
    $('keepOpen').hidden = true;
    endExport();

    if (r.err) { toast(t('exportFailed', r.err.message || r.err), 8000); return; }
    if (!r.blob) { toast(t('cancelled')); return; }

    const url = URL.createObjectURL(r.blob);
    const rv = $('resultVideo');
    if (rv._url) URL.revokeObjectURL(rv._url);
    rv._url = url;
    rv.src = url;
    const name = `${C.baseName(S.file.name)}_${plat() ? plat().id : S.set.format.replace(':', 'x')}.${r.fmt.ext}`;
    const a = $('btnDownload');
    a.href = url;
    a.download = name;
    $('resultInfo').textContent = t('resultInfo', C.fmtBytes(r.blob.size), fmtTime(r.seconds), `${r.fmt.label} · ${r.W}×${r.H}`)
      + (r.fmt.warn ? `\n${t(r.fmt.warn)}` : '');
    $('result').hidden = false;
    $('resultDlg').showModal();
    S.lastExport = { blob: r.blob, name, mime: r.fmt.mime, W: r.W, H: r.H, seconds: r.took, stats: r.stats };
    toast(t('done'));
  });

  // ── רשימת קטעים: הרבה סרטונים מאותו מקור בבת אחת ─────────────────────────
  const B = { items: [], off: new Set(), cur: null, status: new Map(), cancel: false, sim: new Map() };
  window.__batch = B;
  const short = (x) => fmtTime(x).replace(/\.00$/, '');
  /** האורך בשורה, עם 🔍 לסרטון שיש לו מסגור משלו */
  const lenOf = (it) => effLen(it.ranges);   // אורך הסרטון של שורה, בלי מה שהוסר מהאמצע
  const allCut = (it) => it.ranges.length > 0 && cuts().length > 0 && !keep(it.ranges).length;
  const rowLen = (it) => (it.n ? (ownFrame(it) ? '🔍 ' : '') + short(lenOf(it)) : '');
  const stamp = (x) => { x = Math.floor(x); return `${Math.floor(x / 3600)}-${String(Math.floor(x / 60) % 60).padStart(2, '0')}-${String(x % 60).padStart(2, '0')}`; };
  const okItem = (it) => it.n && !it.errors.length && !(S.file && it.ranges.some(([, b]) => b > S.dur + 0.05)) && !allCut(it);
  const chosen = () => B.items.filter((it) => okItem(it) && !B.off.has(it.text));

  function renderBatch() {
    B.items = C.batch.parse(S.set.batchText);
    B.sim = C.batch.similarTo(B.items);
    const box = $('batchList');
    box.innerHTML = '';
    const max = plat()?.maxSec;
    for (const it of B.items) {
      const row = document.createElement('div');
      row.className = 'bitem';
      row.classList.toggle('cur', B.cur === it.text);
      row.classList.toggle('off', B.off.has(it.text));
      const msgs = it.errors.map((k) => t(k));
      const warns = [];
      if (S.file && it.ranges.some(([, b]) => b > S.dur + 0.05)) msgs.push(t('bPastEnd', short(S.dur)));
      if (allCut(it)) msgs.push(t('bAllCut'));
      const len = lenOf(it) + brandSeconds();
      if (it.n && max && len > max + 0.05) warns.push(t('bTooLong', short(len), short(max)));
      if (B.sim.has(it)) warns.push(t('bSimilar', B.sim.get(it)));
      const bad = !okItem(it);
      row.classList.toggle('bad', bad);
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = !bad && !B.off.has(it.text);
      cb.disabled = bad;
      cb.addEventListener('change', () => {
        if (cb.checked) B.off.delete(it.text); else B.off.add(it.text);
        row.classList.toggle('off', !cb.checked);
        updateBatchSum();
      });
      cb.addEventListener('click', (e) => e.stopPropagation());
      const n = document.createElement('span'); n.className = 'bn'; n.textContent = it.n || '!';
      const r = document.createElement('span'); r.className = 'br';
      r.textContent = it.ranges.length ? it.ranges.map(([a, b]) => `${short(a)}–${short(b)}`).join(' + ') : it.text;
      r.title = `${t('batchLine', it.line)}: ${it.text}`;
      const l = document.createElement('span'); l.className = 'bl'; l.textContent = rowLen(it);
      const pb = document.createElement('button'); pb.className = 'bplay'; pb.textContent = '▶'; pb.title = t('batchPlay');
      pb.hidden = bad || !S.file;
      pb.addEventListener('click', (e) => { e.stopPropagation(); if (S.mode !== 'export') { endCut('cancel'); B.cur = it.text; markCur(); playSequence(buildParts(it.ranges, frameOf(it))); } });
      row.append(cb, n, r, l, pb);
      if (msgs.length || warns.length) {
        const m = document.createElement('div'); m.className = 'bmsg'; m.textContent = [...msgs, ...warns].join(' · ');
        row.appendChild(m);
      }
      const st = B.status.get(it.text);
      if (st) row.appendChild(st);
      if (!bad) {
        row.title = t('batchShow');
        row.addEventListener('click', () => showItem(it));
      }
      it.row = row;
      box.appendChild(row);
    }
    // תיבת הטקסט מקופלת כשיש רשימה, ונפתחת בכפתור "ערוך"
    const has = B.items.length > 0;
    $('batchEditBox').hidden = has && !B.editing;
    $('btnBatchEdit').hidden = !has || B.editing;
    $('btnBatchDone').hidden = !has || !B.editing;
    $('batchTools').hidden = !has;
    $('btnBatchClear').hidden = !has;
    updateBatchSum();
    syncFrameUI();
  }

  /** סימון הסרטון הנוכחי ברשימה. המסגור בתצוגה מתחלף למסגור שלו. */
  function markCur() {
    for (const it of B.items) it.row?.classList.toggle('cur', B.cur === it.text);
    frameChanged();
    sendRanges();
  }

  /** הקטעים מהרשימה כפסים ממוספרים על הטיימליין */
  function sendRanges() {
    tl.setRanges(B.items.filter(okItem).flatMap((it) => it.ranges.map(([a, b], k) => ({
      a, b, n: it.n, k, key: it.text, on: !B.off.has(it.text), cur: B.cur === it.text,
    }))));
  }

  /** k = איזה טווח בשורה (בשורה עם And). הוא נבחר על הטיימליין, ועליו חלים הדיוקים. */
  function showItem(it, k = 0) {
    if (!S.file || S.mode === 'export') return;
    stopAll();
    endCut('cancel');   // בחירת סרטון מהרשימה באמצע סימון של קטע להסרה מבטלת את הסימון
    B.cur = it.text; B.curRange = clamp(k, 0, it.ranges.length - 1); markCur();
    const [a, b] = it.ranges[B.curRange];
    setSelection(a, b);
    src.currentTime = a;
    const pad = Math.max(2, (b - a) * 0.15);
    tl.zoomTo(Math.max(0, a - pad), Math.min(S.dur, b + pad));
    $('rngZoom').value = tl.getZoom01();
  }

  /** התחתית של הפאנל: מה ייווצר, והכפתור המתאים. וגם הסיכום בכל לשונית. */
  function updateBatchSum() {
    const c = chosen();
    const list = B.items.some((it) => it.n);
    const fmt = `${platName()} ${S.set.format === 'source' ? t('fmtSource') : S.set.format}`;
    const run = $('btnBatchRun'), one = $('btnExport');
    run.hidden = !list;
    run.textContent = c.length ? t('batchRunN', c.length) : t('batchNoneSelected');
    run.disabled = !c.length;
    one.textContent = list ? t('exportSel') : t('export');
    one.classList.toggle('primary', !list);
    one.classList.toggle('big', !list);
    one.classList.toggle('secondary', list);
    let sum;
    if (!S.file) sum = t('dockNoVideo');
    else if (list) {
      sum = t('dockList', c.length, short(c.reduce((x, it) => x + lenOf(it) + brandSeconds(), 0)), fmt);
      if (B.items.some((it) => !okItem(it))) sum += `\n${t('batchFixErrors')}`;
    } else sum = t('dockOne', short(totalSeconds()), fmt);
    $('dockSum').innerHTML = sum;
    $('chkBatchAll').checked = B.items.filter(okItem).every((it) => !B.off.has(it.text));
    sendRanges();
    renderTabSums();
  }

  function renderTabSums() {
    const c = chosen();
    $('sumText').textContent = caps().length ? t('sumCaps', caps().length) : S.set.textOn ? t('sumBands') : '';
    $('sumClips').textContent = B.items.some((it) => it.n) ? t('sumList', c.length) : S.file ? t('sumOne', short(effLen([clipRange()]))) : '';
    $('sumFormat').textContent = `${platName()} · ${S.set.format === 'source' ? t('fmtSource') : S.set.format}`;
    const parts = [useIntro() && t('blkIntro'), useOutro() && t('blkOutro'), logoOn() && t('slotLogo')].filter(Boolean);
    $('sumBrand').textContent = parts.length ? parts.join(' · ') : t('sumNone');
  }

  let batchTimer = null;
  // Pages מפריד שורות בתוך פסקה בתו U+2028, ותיבת טקסט מציגה אותו כרווח. ממירים לשורה רגילה.
  const normLines = (x) => x.replace(/\r\n?|\u2028|\u2029/g, '\n');
  $('inBatch').addEventListener('input', (e) => {
    if (/[\r\u2028\u2029]/.test(e.target.value)) e.target.value = normLines(e.target.value);
    S.set.batchText = e.target.value;
    B.editing = true;   // לא לקפל את התיבה באמצע הקלדה
    clearTimeout(batchTimer);
    batchTimer = setTimeout(() => { renderBatch(); saveSettings(); }, 150);
  });
  $('btnBatchFile').addEventListener('click', () => $('batchInput').click());
  $('btnBatchEdit').addEventListener('click', () => { B.editing = true; renderBatch(); $('inBatch').focus(); });
  $('btnBatchDone').addEventListener('click', () => { B.editing = false; renderBatch(); });
  $('chkBatchAll').addEventListener('change', (e) => {
    for (const it of B.items.filter(okItem)) { if (e.target.checked) B.off.delete(it.text); else B.off.add(it.text); }
    renderBatch();
  });
  $('btnBatchClear').addEventListener('click', () => {
    S.set.batchText = ''; $('inBatch').value = ''; B.status.clear(); B.off.clear(); B.cur = null; B.editing = false;
    S.set.frames = {};
    renderBatch(); saveSettings(); drawPreview();
  });
  $('batchInput').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    if (/\.(pages|docx?|rtf)$/i.test(f.name)) { toast(t('batchPagesFile'), 7000); return; }
    S.set.batchText = normLines(await f.text());
    $('inBatch').value = S.set.batchText;
    B.status.clear();
    B.editing = false;
    renderBatch(); saveSettings();
    toast(t('batchFileRead', f.name, B.items.filter((it) => it.n).length));
  });

  function statusLine(html) {
    const d = document.createElement('div');
    d.className = 'bstat';
    if (typeof html === 'string') d.textContent = html; else d.append(...html);
    return d;
  }

  $('btnBatchRun').addEventListener('click', async () => {
    if (!S.file) { toast(t('noVideo')); return; }
    if (cutBusy()) return;
    const list = chosen();
    if (!list.length) { toast(t('batchNoneSelected')); return; }
    // בכרום ובאדג' שומרים ישר לתיקייה, וכל קובץ משתחרר מהזיכרון מיד. בשאר הדפדפנים: הורדה רגילה לכל קובץ.
    let dir = null;
    if (window.showDirectoryPicker) {
      try { dir = await window.showDirectoryPicker({ id: 'clipper-batch', mode: 'readwrite' }); }
      catch (e) { if (e.name === 'AbortError') return; dir = null; }
    }
    if (!beginExport()) return;
    B.cancel = false;
    S.lastBatch = [];
    $('inBatch').readOnly = true;
    $('dockActions').hidden = true;
    $('batchProg').hidden = false;
    $('keepOpen').hidden = false;
    document.body.classList.add('batching');
    setTab('clips');
    const base = C.baseName(S.file.name);
    const suffix = plat() ? plat().id : S.set.format.replace(':', 'x');
    let done = 0;
    for (let i = 0; i < list.length && !B.cancel; i++) {
      const it = list[i];
      B.cur = it.text; markCur();
      it.row?.scrollIntoView({ block: 'nearest' });
      const r = await makeVideo(buildParts(it.ranges, frameOf(it)), (f, label) => {
        const all = (i + f) / list.length;
        $('batchFill').style.width = `${(all * 100).toFixed(1)}%`;
        $('batchText').textContent = label ? t('batchProgress', i + 1, list.length, Math.round(f * 100)) : t('finishing');
      });
      if (r.err) { B.status.set(it.text, statusLine(t('exportFailed', r.err.message || r.err))); renderBatch(); continue; }
      if (!r.blob) break;
      const name = `${base}_${String(it.n).padStart(2, '0')}_${stamp(it.ranges[0][0])}_${suffix}.${r.fmt.ext}`;
      const info = `${name} · ${C.fmtBytes(r.blob.size)} · ${short(r.seconds)}`;
      if (dir) {
        try {
          const fh = await dir.getFileHandle(name, { create: true });
          const w = await fh.createWritable();
          await w.write(r.blob);
          await w.close();
          B.status.set(it.text, statusLine(`✓ ${t('batchSaved')} · ${info}`));
        } catch (e) { console.error(e); dir = null; }
      }
      if (!dir) {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(r.blob);
        a.download = name;
        a.textContent = `⬇ ${info}`;
        a.addEventListener('click', (e) => e.stopPropagation());
        B.status.set(it.text, statusLine([a]));
        a.click();
      }
      done++;
      renderBatch();
      S.lastBatch = (S.lastBatch || []).concat({ name, blob: dir ? null : r.blob, size: r.blob.size, seconds: r.seconds, W: r.W, H: r.H });
    }
    $('batchProg').hidden = true;
    $('inBatch').readOnly = false;
    $('dockActions').hidden = false;
    $('keepOpen').hidden = true;
    document.body.classList.remove('batching');
    endExport();
    renderBatch();
    toast(B.cancel ? t('cancelled') : t('batchDone', done), 5000);
  });
  // סיום מסגור של סרטון אחד: חוזרים לערוך את המסגור הכללי
  $('btnFrameDone').addEventListener('click', () => { B.cur = null; markCur(); });
  $('btnFrameShared').addEventListener('click', () => {
    const it = curItem();
    if (it) delete S.set.frames[frameKey(it)];
    frameChanged();
  });
  $('btnBatchCancel').addEventListener('click', () => { B.cancel = true; if (S.seq) S.seq.abort(); });

  $('btnCancel').addEventListener('click', () => { if (S.seq) S.seq.abort(); });

  // ── דיוק: הזזת ההתחלה והסוף בשניות ובעשיריות ───────────────────────────
  document.querySelectorAll('[data-nudge]').forEach((b) => b.addEventListener('click', () => {
    if (!S.file) return;
    const [w, d] = b.dataset.nudge.split(':');
    if (w === 'in') setSelection(clamp(S.selIn + +d, 0, S.selOut - 0.1), S.selOut);
    else setSelection(S.selIn, clamp(S.selOut + +d, S.selIn + 0.1, S.dur));
    stopAll();
    src.currentTime = w === 'in' ? S.selIn : S.selOut;   // רואים את הפריים שבו חותכים
  }));
  // שתי השניות שליד החיתוך: אחרי ההתחלה, ולפני הסוף. בדרך כלל שומעים איפה לחתוך לפני שרואים
  document.querySelectorAll('[data-listen]').forEach((b) => b.addEventListener('click', () => {
    const cut = !!S.cutEdit, inn = b.dataset.listen === 'in';
    // במצב הסרה מה שחשוב הוא מה שנשאר: שתי השניות שלפני הקטע שמסירים, ושתי השניות שאחריו
    if (cut) { if (inn) play(Math.max(0, S.selIn - 2), S.selIn); else play(S.selOut, Math.min(S.dur, S.selOut + 2)); }
    else if (inn) play(S.selIn, Math.min(S.selOut, S.selIn + 2));
    else play(Math.max(S.selIn, S.selOut - 2), S.selOut);
  }));

  /** כששורה מהרשימה מסומנת, כל שינוי בקטע נכתב לשורה עצמה (כולל חלקי שנייה, 02.49,5) */
  let wbTimer = null;
  function writeBack() {
    const it = curItem();
    const k = B.curRange || 0;
    if (!it || !it.ranges[k]) return;
    const [a0, b0] = it.ranges[k];
    if (Math.abs(a0 - S.selIn) < 0.005 && Math.abs(b0 - S.selOut) < 0.005) return;
    const text = C.batch.setRange(it.text, k, S.selIn, S.selOut);
    const lines = normLines(S.set.batchText).split('\n');
    lines[it.line - 1] = lines[it.line - 1].replace(it.text, text);
    S.set.batchText = lines.join('\n');
    $('inBatch').value = S.set.batchText;
    // מה שנשמר לפי הטקסט או הטווחים של השורה עובר איתה
    const fr = S.set.frames[frameKey(it)];
    if (fr) { delete S.set.frames[frameKey(it)]; S.set.frames[frameKey(C.batch.parse(text)[0])] = fr; }
    if (B.off.delete(it.text)) B.off.add(text);
    B.status.delete(it.text);
    B.cur = text;
    renderBatch();
    clearTimeout(wbTimer);
    wbTimer = setTimeout(saveSettings, 400);
    toast(t('batchUpdated', curItem()?.n, text), 2500);
  }

  // ── הסרת קטע מהאמצע ─────────────────────────────────────────────────────
  // כמו ב-YouTube Studio: לוחצים "הסר קטע", ומאותו רגע הבחירה בטיימליין וכל כלי הדיוק
  // (שדות הזמן, ‎±0.1, סמן התחלה/סוף, גרירה) מסמנים את מה שמסירים ולא את הקטע. "✓ הסר" מאשר,
  // והקטע חוזר להיות הבחירה. מה שהוסר מופיע כתגית מתחת, ואפשר לשנות אותו או להחזיר אותו.
  let cutTimer = null;
  function cutsChanged() {
    const k = capKey();
    if (k) {
      // ממוין וממוזג: שני קטעים חופפים או צמודים הם קטע אחד
      const out = [];
      for (const [a, b] of [...cuts()].sort((p, q) => p[0] - q[0])) {
        const last = out[out.length - 1];
        if (last && a <= last[1] + 0.01) last[1] = Math.max(last[1], b); else out.push([a, b]);
      }
      if (out.length) S.set.cuts[k] = out; else delete S.set.cuts[k];
    }
    renderCuts();
    updateTimes();
    renderBatch();
    clearTimeout(cutTimer);
    cutTimer = setTimeout(saveSettings, 400);
  }

  function renderCuts() {
    tl.setCuts(cuts());
    const box = $('cutChips');
    box.innerHTML = '';
    const list = cuts();
    box.hidden = !list.length || !!S.cutEdit;
    $('tlHint').hidden = !box.hidden;   // התגיות תופסות את המקום של הרמז, מעל הטיימליין
    if (box.hidden) return;
    const lab = document.createElement('span'); lab.className = 'cc-label'; lab.textContent = t('cutList');
    box.appendChild(lab);
    list.forEach(([a, b], i) => {
      const chip = document.createElement('span'); chip.className = 'cut-chip';
      const main = document.createElement('button'); main.className = 'cc-main';
      main.textContent = `✂ ${short(a)}–${short(b)}`;
      main.title = t('tipCutChip', short(b - a));
      main.addEventListener('click', () => startCut(i));
      const x = document.createElement('button'); x.className = 'cc-x'; x.textContent = '×'; x.title = t('cutRestore');
      x.addEventListener('click', () => {
        S.set.cuts[capKey()] = cuts().filter((_, j) => j !== i);
        cutsChanged();
        toast(t('cutRestored'));
      });
      chip.append(main, x);
      box.appendChild(chip);
    });
    const sum = document.createElement('span'); sum.className = 'cc-sum';
    sum.textContent = t('cutNote', short(list.reduce((x, [a, b]) => x + b - a, 0)));
    box.appendChild(sum);
  }

  function syncCutUI() {
    const e = S.cutEdit;
    $('cutBar').classList.toggle('cutting', !!e);
    const swap = (id, key, attr = 'i18n') => { const el = $(id); el.dataset[attr] = key; if (attr === 'i18n') el.textContent = t(key); else el.title = t(key); };
    swap('lblSelIn', e ? 'cutFrom' : 'lblIn');
    swap('lblSelOut', e ? 'cutTo' : 'lblOut');
    swap('lblSelLen', e ? 'cutLen' : 'lblLen');
    swap('tlHint', e ? 'cutHint' : 'tlHint');
    swap('btnListenIn', e ? 'tipListenCutIn' : 'tipListenIn', 'i18nTitle');
    swap('btnListenOut', e ? 'tipListenCutOut' : 'tipListenOut', 'i18nTitle');
    $('btnCutBack').hidden = !(e && e.orig);
    tl.setCutMode(e ? e.clip : null);
    renderCuts();
    updateTimes();
  }

  /** i = קטע קיים שעורכים, או בלי כלום לקטע חדש שמתחיל איפה שהסרטון עומד */
  function startCut(i) {
    if (!S.file) { toast(t('noVideo')); return; }
    if (S.cutEdit || S.mode === 'export') return;
    stopAll();
    const clip = [S.selIn, S.selOut];
    let a, b, orig = null;
    if (i != null) {
      orig = cuts()[i];
      [a, b] = orig;
      S.set.cuts[capKey()] = cuts().filter((_, j) => j !== i);
    } else {
      // מתחיל איפה שהסרטון עומד, ברוחב שרואים בטיימליין גם בסרטון של שעה. את הסוף מסמנים אחר כך
      const [vs, vl] = tl.view();
      const len = Math.max(5, vl * 0.04);
      const t0 = src.currentTime;
      if (t0 > clip[0] + 0.2 && t0 < clip[1] - 0.4) { a = t0; b = Math.min(clip[1], a + len); }
      else {
        // הסרטון עומד בתחילת הקטע או מחוצה לו: מתחילים באמצע החלק של הקטע שרואים
        const lo = Math.max(clip[0], vs), hi = Math.min(clip[1], vs + vl);
        const mid = hi > lo ? (lo + hi) / 2 : (clip[0] + clip[1]) / 2;
        a = Math.max(0, mid - len / 2); b = Math.min(S.dur, a + len);
      }
    }
    S.cutEdit = { clip, orig };
    syncCutUI();
    setSelection(a, b);
    src.currentTime = a;
    updateBatchSum();
  }

  /** how: 'apply' מסיר את מה שמסומן, 'cancel' מחזיר למצב שהיה, 'restore' מחזיר לסרטון קטע שנערך */
  function endCut(how) {
    const e = S.cutEdit;
    if (!e) return;
    const hole = [S.selIn, S.selOut];
    if (how === 'apply' && hole[1] - hole[0] < 0.1) { toast(t('cutTooShort')); return; }
    stopAll();
    const list = [...cuts()];
    if (how === 'apply') list.push(hole);
    else if (how === 'cancel' && e.orig) list.push(e.orig);
    S.set.cuts[capKey()] = list;
    S.cutEdit = null;
    setSelection(e.clip[0], e.clip[1]);
    syncCutUI();
    cutsChanged();
    if (how === 'apply') toast(t('cutDone', short(hole[1] - hole[0])));
    else if (how === 'restore') toast(t('cutRestored'));
  }

  /** ייצוא או ניגון התוצאה באמצע סימון: קודם מסיימים, כדי שלא ייווצר סרטון עם קטע שהתכוונו להסיר */
  function cutBusy() {
    if (!S.cutEdit) return false;
    toast(t('cutFinishFirst'), 5000);
    $('cutBar').classList.remove('flash');
    void $('cutBar').offsetWidth;
    $('cutBar').classList.add('flash');
    return true;
  }

  $('btnCutNew').addEventListener('click', () => startCut());
  $('btnCutApply').addEventListener('click', () => endCut('apply'));
  $('btnCutCancel').addEventListener('click', () => endCut('cancel'));
  $('btnCutBack').addEventListener('click', () => endCut('restore'));
  // איך החיבור יישמע: שתי שניות לפני הקטע, דילוג עליו, ושתי שניות אחריו
  $('btnCutJoin').addEventListener('click', () => {
    if (!S.cutEdit) return;
    play(Math.max(0, S.selIn - 2), Math.min(S.dur, S.selOut + 2), [...cuts(), [S.selIn, S.selOut]]);
  });

  // ── כיתובים ────────────────────────────────────────────────────────────
  const CAP_DEFAULT = { font: 'rubik', size: 6, bold: true, color: '#ffffff', style: 'outline', bg: '#000000', x: 0.5, y: 0.86 };   // y: בפועל לפי האזור הבטוח

  function renderCaps() {
    const list = [...caps()].sort((p, q) => p.a - q.a);
    const box = $('capList');
    box.innerHTML = '';
    for (const c of list) {
      const b = document.createElement('button');
      b.className = 'cap-item';
      b.classList.toggle('cur', c.id === capSel);
      const tm = document.createElement('span'); tm.className = 'ct'; tm.textContent = `${short(c.a)}–${short(c.b)}`;
      const tx = document.createElement('span'); tx.className = 'cx'; tx.textContent = c.text || '…';
      tx.style.fontFamily = C.fontStack(c.font);
      b.append(tm, tx);
      b.addEventListener('click', () => selectCap(c.id, true));
      box.appendChild(b);
    }
    $('btnCapAdd').disabled = !S.file;
    const c = capCur();
    $('capEdit').hidden = !c;
    if (c) {
      if (document.activeElement !== $('inCapText')) $('inCapText').value = c.text;
      if (document.activeElement !== $('inCapA')) $('inCapA').value = fmtTime(c.a);
      if (document.activeElement !== $('inCapB')) $('inCapB').value = fmtTime(c.b);
      $('selCapFont').value = c.font;
      $('chkCapBold').checked = !!c.bold;
      $('chkCapBold').disabled = !!C.font(c.font).noBold;
      $('rngCapSize').value = c.size;
      $('inCapColor').value = c.color;
      $('inCapBg').value = c.bg;
      $('inCapBg').hidden = c.style !== 'box';
      document.querySelectorAll('#segCapStyle button').forEach((x) => x.classList.toggle('on', x.dataset.v === c.style));
    }
    tl.setCaptions(caps().map((x) => ({ a: x.a, b: x.b, cur: x.id === capSel })));
    renderTabSums();
  }

  function fillFonts() {
    $('selCapFont').innerHTML = '';
    for (const f of C.FONTS) {
      const o = document.createElement('option');
      o.value = f.id; o.textContent = f.name; o.style.fontFamily = f.css;
      $('selCapFont').appendChild(o);
    }
  }

  /** seek: לקפוץ לרגע שבו הכיתוב מופיע, כדי לראות אותו בתצוגה */
  function selectCap(id, seek) {
    capSel = id;
    const c = capCur();
    if (c && seek) { stopAll(); src.currentTime = Math.min(c.a + 0.05, (c.a + c.b) / 2); }
    if (S.set.tab !== 'text') setTab('text');
    renderCaps();
    drawPreview();
  }

  let capTimer = null;
  function capChanged(fontToo) {
    renderCaps();
    if (S.mode !== 'play') drawPreview();
    if (fontToo) { const c = capCur(); if (c) C.ensureFont(c).then(() => drawPreview()); }
    clearTimeout(capTimer);
    capTimer = setTimeout(saveSettings, 400);
  }

  /** הכיתוב העליון שמוצג עכשיו מתחת לנקודה, אם יש */
  function capAt([X, Y]) {
    if (!S.file) return null;
    const on = C.compose.activeCaptions(caps(), src.currentTime);
    for (let i = on.length - 1; i >= 0; i--) {
      const r = C.compose.captionBox(pctx, preview.width, preview.height, on[i]);
      if (X >= r.x && X <= r.x + r.w && Y >= r.y && Y <= r.y + r.h) return on[i];
    }
    return null;
  }

  /** מסגרת מקווקוות סביב הכיתוב שנערך. רק בתצוגה, לא בקובץ. */
  function drawCapFrame() {
    const c = capCur();
    if (!c || !S.file || !C.compose.activeCaptions([c], src.currentTime).length) return;
    const r = C.compose.captionBox(pctx, preview.width, preview.height, c);
    pctx.save();
    pctx.strokeStyle = '#c084fc';
    pctx.lineWidth = 1.5;
    pctx.setLineDash([5, 4]);
    pctx.strokeRect(r.x - 2, r.y - 2, r.w + 4, r.h + 4);
    pctx.restore();
  }

  function addCaption() {
    if (!S.file) { toast(t('noVideo')); return; }
    stopAll();
    const a = src.currentTime;
    // כיתוב חדש מקבל את העיצוב של הקודם, כדי שכל הכיתובים ייראו אותו דבר בלי לבחור שוב
    const prev = capCur() || caps()[caps().length - 1] || { ...CAP_DEFAULT, y: placeY('bottom') };
    const style = Object.fromEntries(Object.keys(CAP_DEFAULT).map((k) => [k, prev[k] ?? CAP_DEFAULT[k]]));
    const c = { ...style, id: Date.now().toString(36), text: t('capNew'), a, b: Math.min(S.dur, a + 3) };
    caps().push(c);
    selectCap(c.id, true);
    capChanged(true);
    $('inCapText').focus();
    $('inCapText').select();
  }
  $('btnCapAdd').addEventListener('click', addCaption);
  // אותו כפתור גם מתחת לתצוגה: מי שלא פתח את לשונית הטקסט לא ידע שיש כיתובים
  $('btnCapAddMain').addEventListener('click', addCaption);

  // ── כתוביות אוטומטיות (בקשת יורם, אישור אורי 10/12/2026) ─────────────────
  // Whisper מאזין לקטע שנבחר (או לכל ההקלטה) ומוסיף כיתובים רגילים, שאפשר לתקן
  // ולעצב כמו כל כיתוב. ריצה חוזרת על אותו קטע מחליפה את הכתוביות האוטומטיות שבו.
  let subsBusy = false;
  const subsButtons = () => [$('btnSubs'), $('btnSubsMain')];
  async function autoSubtitles() {
    if (!S.file) { toast(t('noVideo')); return; }
    if (subsBusy) return;
    const whole = !(S.selOut > S.selIn + 0.5);
    const from = whole ? 0 : S.selIn, to = whole ? S.dur : S.selOut;
    if (whole && S.dur > 15 * 60 && !confirm(t('subsLongConfirm', Math.round(S.dur / 60)))) return;
    stopAll();
    subsBusy = true;
    const say = (words) => subsButtons().forEach((b) => { b.textContent = words; b.disabled = true; });
    try {
      const model = S.set.subsModel || 'fast';
      const lines = await C.subtitles.transcribe(S.file, { from, to, model, onProgress: (p) => say(t(`subs_${p.phase}`, p.pct ?? 0)) });
      const list = caps();
      for (let i = list.length - 1; i >= 0; i--) if (list[i].auto && list[i].a >= from - 0.01 && list[i].b <= to + 0.01) list.splice(i, 1);
      const prev = caps()[caps().length - 1] || CAP_DEFAULT;
      const style = Object.fromEntries(Object.keys(CAP_DEFAULT).map((k) => [k, prev[k] ?? CAP_DEFAULT[k]]));
      const stamp = Date.now().toString(36);
      const made = lines.map((l, i) => ({ ...style, x: 0.5, y: placeY('bottom'), id: `${stamp}s${i}`, text: l.text, a: l.a, b: l.b, auto: true }));
      list.push(...made);
      capChanged(true);
      if (made.length) selectCap(made[0].id, true);
      toast(made.length ? t('subsDone', made.length) : t('subsNone'));
      C.log.info('subtitles', { from: +from.toFixed(1), to: +to.toFixed(1), model, lines: made.length });
    } catch (e) {
      C.log.info('subtitles failed', { error: String(e && e.message || e) });
      toast(t('subsFailed', String(e && e.message || e).slice(0, 120)));
    } finally {
      subsBusy = false;
      subsButtons().forEach((b) => { b.textContent = t('subsAdd'); b.disabled = false; });
    }
  }
  $('btnSubs').addEventListener('click', autoSubtitles);
  $('btnSubsMain').addEventListener('click', autoSubtitles);
  $('selSubsModel').addEventListener('change', () => { S.set.subsModel = $('selSubsModel').value; saveSettings(); });
  $('selSubsModel').value = S.set.subsModel || 'fast';

  // ── מוזיקת רקע ──────────────────────────────────────────────────────────
  // השיר מתנגן מתחת לחלקים של ההקלטה בלבד: לפתיחה ולסיום יש קול משלהם.
  const musicA = $('musicAudio');
  const musicOpt = () => (S.music && musicA.duration ? { el: musicA, vol: S.set.musicVol } : null);
  function renderMusic() {
    const on = !!S.music;
    $('musicBox').classList.toggle('on', on);
    $('btnMusic').textContent = on ? t('musicOn', S.music.name.replace(/\.[^.]+$/, '')) : t('musicAdd');
    $('btnMusic').title = on ? `${S.music.name}\n${t('tipMusic')}` : t('tipMusic');
    $('rngMusic').hidden = $('btnMusicOff').hidden = !on;
    $('rngMusic').value = S.set.musicVol;
  }
  $('btnMusic').addEventListener('click', () => { $('musicInput').value = ''; $('musicInput').click(); });
  $('musicInput').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    stopAll();
    try {
      if (musicA._url) URL.revokeObjectURL(musicA._url);
      musicA._url = URL.createObjectURL(f);
      const ok = C.once(musicA, 'loadedmetadata');
      musicA.src = musicA._url;
      await ok;   // קובץ שהדפדפן לא יודע לפתוח לא מגיע לכאן, ונופל ל-catch אחרי ההמתנה
      S.music = { blob: f, name: f.name };
      C.log.info('music', { name: f.name, kb: Math.round(f.size / 1024), sec: Math.round(musicA.duration) });
    } catch (err) {
      C.log.error('music load failed', { name: f.name, type: f.type, err: String(err) });
      S.music = null; musicA.removeAttribute('src');
      toast(t('musicBad'), 6000);
    }
    renderMusic();
  });
  $('rngMusic').addEventListener('input', (e) => { S.set.musicVol = +e.target.value; saveSettings(); });
  $('btnMusicOff').addEventListener('click', () => {
    stopAll();
    S.music = null; musicA.pause(); musicA.removeAttribute('src');
    C.log.info('music', { name: null });
    renderMusic();
  });
  $('inCapText').addEventListener('input', (e) => { const c = capCur(); if (c) { c.text = e.target.value; capChanged(true); } });
  for (const [id, which] of [['inCapA', 'a'], ['inCapB', 'b']]) {
    const el = $(id);
    const commit = () => {
      const c = capCur(); if (!c) return;
      const v = parseTime(el.value);
      if (!isNaN(v)) setCapTime(c, which, v);
      el.value = fmtTime(c[which]);
    };
    el.addEventListener('change', commit);
    el.addEventListener('keydown', (e) => { if (e.key === 'Enter') { commit(); el.blur(); } });
  }
  /** שינוי ההופעה מזיז גם את ההיעלמות (אותו אורך), אם הוא היה עובר אותה */
  function setCapTime(c, which, v) {
    v = clamp(v, 0, S.dur);
    if (which === 'a') {
      const len = c.b - c.a;
      c.a = v;
      if (c.b <= v + 0.1) c.b = Math.min(S.dur, v + Math.max(0.5, len));
      stopAll(); src.currentTime = Math.min(c.a + 0.05, c.b);
    } else {
      c.b = Math.max(v, c.a + 0.1);
    }
    capChanged();
  }
  $('btnCapA').addEventListener('click', () => { const c = capCur(); if (c) setCapTime(c, 'a', src.currentTime); });
  $('btnCapB').addEventListener('click', () => {
    const c = capCur(); if (!c) return;
    if (src.currentTime <= c.a) { toast(t('capEndBeforeStart')); return; }
    setCapTime(c, 'b', src.currentTime);
  });
  $('selCapFont').addEventListener('change', (e) => { const c = capCur(); if (c) { c.font = e.target.value; capChanged(true); } });
  $('chkCapBold').addEventListener('change', (e) => { const c = capCur(); if (c) { c.bold = e.target.checked; capChanged(true); } });
  $('rngCapSize').addEventListener('input', (e) => { const c = capCur(); if (c) { c.size = +e.target.value; capChanged(); } });
  $('inCapColor').addEventListener('input', (e) => { const c = capCur(); if (c) { c.color = e.target.value; capChanged(); } });
  $('inCapBg').addEventListener('input', (e) => { const c = capCur(); if (c) { c.bg = e.target.value; capChanged(); } });
  $('segCapStyle').addEventListener('click', (e) => {
    const b = e.target.closest('button'); const c = capCur(); if (!b || !c) return;
    c.style = b.dataset.v; capChanged();
  });
  /** למעלה / באמצע / למטה, בתוך האזור הבטוח של הרשת, כדי שהכפתורים שלה לא יכסו את הכיתוב */
  const placeY = (k) => (k === 'top' ? safe().top + 0.05 : k === 'bottom' ? 1 - safe().bottom - 0.05 : 0.5);
  $('segCapPlace').addEventListener('click', (e) => {
    const b = e.target.closest('button'); const c = capCur(); if (!b || !c) return;
    c.x = 0.5; c.y = placeY(b.dataset.place); capChanged();
  });
  $('btnCapPlay').addEventListener('click', () => { const c = capCur(); if (c) play(Math.max(0, c.a - 1), Math.min(S.dur, c.b + 0.5)); });
  $('btnCapDup').addEventListener('click', () => {
    const c = capCur(); if (!c) return;
    const len = c.b - c.a;
    const d = { ...c, id: Date.now().toString(36), a: Math.min(S.dur - 0.1, c.b), b: Math.min(S.dur, c.b + len) };
    caps().push(d);
    selectCap(d.id, true);
    capChanged();
  });
  $('btnCapDel').addEventListener('click', () => {
    const list = caps(), i = list.findIndex((c) => c.id === capSel);
    if (i < 0) return;
    list.splice(i, 1);
    capSel = null;
    capChanged();
  });
  $('btnCapDone').addEventListener('click', () => { capSel = null; capChanged(); });

  // ── הגדרות פורמט ───────────────────────────────────────────────────────
  function syncControls() {
    renderPlatforms();
    $('chkGuides').checked = S.set.guides;
    document.querySelectorAll('#segFormat button').forEach((b) => b.classList.toggle('on', b.dataset.v === S.set.format));
    document.querySelectorAll('#corners button').forEach((b) => b.classList.toggle('on', b.dataset.v === S.set.corner));
    document.querySelectorAll('#segFill button').forEach((b) => b.classList.toggle('on', b.dataset.fill === S.set.fill));
    $('inFillColor').value = S.set.fillColor;
    $('inFillColor').hidden = S.set.fill !== 'color';
    $('useIntro').checked = S.set.use.intro;
    $('useOutro').checked = S.set.use.outro;
    $('useLogo').checked = S.set.use.logo;
    $('rngFrameZoom').value = F().zoom;
    $('zoomVal').textContent = `${Math.round(F().zoom * 100)}%`;
    $('chkText').checked = S.set.textOn;
    $('textOpts').hidden = !S.set.textOn;
    $('inTextTop').value = S.set.textTop;
    $('inTextBottom').value = S.set.textBottom;
    $('rngTextSize').value = S.set.textSize;
    $('inTextColor').value = S.set.textColor;
    $('inBatch').value = S.set.batchText;
    $('selQuality').value = S.set.quality;
    $('chkFades').checked = S.set.fades;
    $('rngLogoSize').value = S.set.logoSize;
    $('rngLogoOpacity').value = S.set.logoOpacity;
    $('chkLogoAll').checked = S.set.logoAll;
  }

  function changed() { saveSettings(); sizePreview(); drawPreview(); updateTimes(); renderBatch(); renderStruct(); }

  $('segFormat').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    S.set.format = b.dataset.v;
    if (plat()?.format !== S.set.format) S.set.platform = null;   // שינוי ידני = כבר לא פלטפורמה מוכנה
    syncControls(); changed();
  });
  $('platforms').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    S.set.platform = b.dataset.id;
    S.set.format = plat().format;
    syncControls(); changed();
  });
  $('chkGuides').addEventListener('change', (e) => { S.set.guides = e.target.checked; changed(); });
  $('corners').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    S.set.corner = b.dataset.v; syncControls(); changed();
  });
  $('rngFrameZoom').addEventListener('input', (e) => {
    if (S.file) zoomAround(+e.target.value, preview.width / 2, preview.height / 2);
    else S.set.zoom = +e.target.value;
    frameChanged();
  });
  document.querySelectorAll('[data-frame]').forEach((b) => b.addEventListener('click', () => {
    const k = b.dataset.frame;
    const f = FW();
    if (k === 'whole') Object.assign(f, { zoom: 1, px: 0.5, py: 0.5 });
    else if (k === 'fill') Object.assign(f, { zoom: coverZoom(), px: 0.5, py: 0.5 });
    else Object.assign(f, { px: 0.5, py: 0.5 });
    frameChanged();
  }));
  $('segFill').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    S.set.fill = b.dataset.fill; syncControls(); changed();
  });
  $('inFillColor').addEventListener('input', (e) => { S.set.fillColor = e.target.value; changed(); });
  $('chkText').addEventListener('change', (e) => { S.set.textOn = e.target.checked; syncControls(); changed(); });
  $('inTextTop').addEventListener('input', (e) => { S.set.textTop = e.target.value; changed(); });
  $('inTextBottom').addEventListener('input', (e) => { S.set.textBottom = e.target.value; changed(); });
  $('rngTextSize').addEventListener('input', (e) => { S.set.textSize = +e.target.value; changed(); });
  $('inTextColor').addEventListener('input', (e) => { S.set.textColor = e.target.value; changed(); });
  $('selQuality').addEventListener('change', (e) => { S.set.quality = e.target.value; changed(); });
  $('chkFades').addEventListener('change', (e) => { S.set.fades = e.target.checked; changed(); });
  $('rngLogoSize').addEventListener('input', (e) => { S.set.logoSize = +e.target.value; changed(); });
  $('rngLogoOpacity').addEventListener('input', (e) => { S.set.logoOpacity = +e.target.value; changed(); });
  $('chkLogoAll').addEventListener('change', (e) => { S.set.logoAll = e.target.checked; changed(); });

  // שדות זמן: מקבלים "1:15.5" או "75.5"
  for (const [id, which] of [['inIn', 'in'], ['inOut', 'out']]) {
    const el = $(id);
    const commit = () => {
      const v = parseTime(el.value);
      if (!isNaN(v)) {
        if (which === 'in') setSelection(v, Math.max(S.selOut, v + 0.1));
        else setSelection(Math.min(S.selIn, v - 0.1), v);
        src.currentTime = which === 'in' ? S.selIn : S.selOut;
      }
      el.value = fmtTime(which === 'in' ? S.selIn : S.selOut);
    };
    el.addEventListener('change', commit);
    el.addEventListener('keydown', (e) => { if (e.key === 'Enter') { commit(); el.blur(); } });
  }

  // ── מיתוג ──────────────────────────────────────────────────────────────
  const SLOT = {
    logo: { stat: 'statLogo', thumb: 'thumbLogo', accept: 'image/*', name: 'slotLogo' },
    intro: { stat: 'statIntro', thumb: 'thumbIntro', accept: 'video/*', name: 'slotIntro', video: introV },
    outro: { stat: 'statOutro', thumb: 'thumbOutro', accept: 'video/*', name: 'slotOutro', video: outroV },
    outroTall: { stat: 'statOutroTall', thumb: 'thumbOutroTall', accept: 'video/*', name: 'slotOutroTall', video: outroTallV },
  };

  async function applyBrand(kind, blob, from) {
    C.log.info('brand', { kind, from, name: blob?.name || null, kb: blob ? Math.round(blob.size / 1024) : 0 });
    S.brand[kind] = blob || null;
    S.brandFrom[kind] = blob ? from : null;
    const th = $(SLOT[kind].thumb);
    th.innerHTML = '';
    if (kind === 'logo') {
      S.logoImg = null;
      if (blob) {
        try {
          S.logoImg = await C.loadImage(blob);
          const im = new Image(); im.src = S.logoImg.src; th.appendChild(im);
        } catch { S.brand.logo = null; }
      }
    } else {
      const v = SLOT[kind].video;
      if (blob) {
        try {
          await C.loadVideo(v, blob);
          const c = document.createElement('canvas');
          c.width = 96; c.height = Math.round((96 * v.videoHeight) / v.videoWidth) || 54;
          await C.seekTo(v, Math.min(0.5, v.duration / 2));
          c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
          th.appendChild(c);
        } catch (e) { C.log.error('brand load failed', { kind, err: String(e) }); S.brand[kind] = null; }
      } else {
        v.removeAttribute('src'); v.load();
      }
    }
    renderBrandStatus();
    drawPreview();
    updateTimes();
    renderBatch();
    renderStruct();
  }

  function renderBrandStatus() {
    for (const kind of Object.keys(SLOT)) {
      const b = S.brand[kind];
      let txt = t('notSet');
      if (b) {
        const name = b.name || '';
        if (kind === 'logo') txt = name || 'PNG';
        else {
          const v = SLOT[kind].video;
          txt = `${name ? name + ' · ' : ''}${t('seconds', (v.duration || 0).toFixed(1))}`;
        }
        if (S.brandFrom[kind] === 'folder') txt += ` · ${t('fromFolder')}`;
      }
      $(SLOT[kind].stat).textContent = txt;
      document.querySelector(`.slot[data-slot="${kind}"]`).classList.toggle('user', S.brandFrom[kind] === 'user');
      document.querySelector(`.slot[data-slot="${kind}"]`).classList.toggle('set', !!b);
    }
  }

  let pickKind = null;
  document.querySelectorAll('[data-pick]').forEach((b) => b.addEventListener('click', () => {
    pickKind = b.dataset.pick;
    $('brandInput').accept = SLOT[pickKind].accept;
    $('brandInput').click();
  }));
  $('brandInput').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f || !pickKind) return;
    const want = pickKind === 'logo' ? 'image/' : 'video/';
    if (f.type && !f.type.startsWith(want)) { toast(t('badFile')); return; }
    await applyBrand(pickKind, f, 'user');
    if (S.brand[pickKind]) { await C.store.set('brand.' + pickKind, f); toast(t('savedBrand', t(SLOT[pickKind].name))); }
  });
  document.querySelectorAll('[data-clear]').forEach((b) => b.addEventListener('click', async () => {
    const kind = b.dataset.clear;
    await C.store.set('brand.' + kind, null);
    // אם יש קובץ בתיקיית המיתוג, חוזרים אליו. ההחלטה אם להשתמש בו היא בתיבות הסימון.
    const def = await folderBrand(kind);
    await applyBrand(kind, def, def ? 'folder' : null);
    toast(t(def ? 'backToDefault' : 'removed'));
  }));
  for (const k of ['intro', 'outro', 'logo']) {
    const id = 'use' + k[0].toUpperCase() + k.slice(1);
    $(id).addEventListener('change', (e) => { S.set.use[k] = e.target.checked; changed(); });
  }
  // לחיצה על חלק בלי קובץ פותחת את בחירת הקובץ
  for (const [blk, kind] of [['blkIntro', () => 'intro'], ['blkOutro', () => (outSize().H > outSize().W ? 'outroTall' : 'outro')]]) {
    $(blk).addEventListener('click', (e) => {
      if (!$(blk).classList.contains('empty')) return;
      e.preventDefault();
      document.querySelector(`[data-pick="${kind()}"]`).click();
    });
  }

  /** "ממה כל סרטון בנוי": שלושה חלקים עם תמונה ותיבת סימון */
  function copyThumb(from, to) {
    const el = from?.querySelector('canvas, img');
    to.innerHTML = '';
    if (!el) { to.textContent = '+'; return; }
    const c = document.createElement('canvas');
    c.width = el.naturalWidth || el.width; c.height = el.naturalHeight || el.height;
    c.getContext('2d').drawImage(el, 0, 0, c.width, c.height);
    to.appendChild(c);
  }
  function snapMain() {
    const to = $('bthMain');
    let c = to.firstChild;
    if (!(c instanceof HTMLCanvasElement)) { to.innerHTML = ''; c = document.createElement('canvas'); to.appendChild(c); }
    const h = 108, w = Math.round((h * preview.width) / preview.height);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    c.getContext('2d').drawImage(preview, 0, 0, w, h);
  }
  function renderStruct() {
    const hasI = !!(S.brand.intro && introV.duration);
    const ov = pickOutro();
    const blk = (id, has, on) => { $(id).classList.toggle('empty', !has); $(id).classList.toggle('off', has && !on); };
    blk('blkIntro', hasI, S.set.use.intro);
    blk('blkOutro', !!ov, S.set.use.outro);
    $('useIntro').disabled = !hasI;
    $('useOutro').disabled = !ov;
    $('useIntro').checked = hasI && S.set.use.intro;
    $('useOutro').checked = !!ov && S.set.use.outro;
    copyThumb(hasI ? $('thumbIntro') : null, $('bthIntro'));
    copyThumb(ov ? $(ov === outroTallV ? 'thumbOutroTall' : 'thumbOutro') : null, $('bthOutro'));
    $('bstIntro').textContent = hasI ? t('seconds', introV.duration.toFixed(1)) : t('blkAdd');
    $('bstOutro').textContent = ov ? `${t(ov.videoHeight > ov.videoWidth ? 'blkTall' : 'blkWide')} · ${t('seconds', ov.duration.toFixed(1))}` : t('blkAdd');
    $('useLogo').disabled = !S.logoImg;
    $('useLogo').checked = !!S.logoImg && S.set.use.logo;
    $('useLogo').nextElementSibling.textContent = t(S.logoImg ? 'blkLogo' : 'blkNoLogo');
    $('logoOpts').hidden = !S.logoImg;
    $('logoOpts').classList.toggle('disabled', !logoOn());
    snapMain();
    renderTabSums();
  }

  /** ברירות מחדל מתיקיית brand/ (רק כשהאתר מוגש מ-http, כי file:// חוסם fetch) */
  async function folderBrand(kind) {
    if (!location.protocol.startsWith('http')) return null;
    try {
      if (!folderBrand.cfg) {
        const r = await fetch('brand/brand.json', { cache: 'no-cache' });
        folderBrand.cfg = r.ok ? await r.json() : {};
      }
      const file = folderBrand.cfg[kind];
      if (!file) return null;
      const r = await fetch('brand/' + file);
      if (!r.ok) return null;
      const b = await r.blob();
      return new File([b], file, { type: b.type });
    } catch { return null; }
  }

  // ── מקלדת ──────────────────────────────────────────────────────────────
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea')) return;
    if (e.target.closest('dialog[open]')) return;   // a window over the editor (Ask Claude, the result) owns the keys
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (e.key === ' ') { e.preventDefault(); $('btnPlay').click(); }
    else if (k === 'i') $('btnSetIn').click();
    else if (k === 'o') $('btnSetOut').click();
    else if (k === 'p') $('btnPlaySel').click();
    else if (k === 'm') $('btnMute').click();
    else if (e.key === 'ArrowLeft') { e.preventDefault(); stepFrame(e.shiftKey ? -5 : -1 / 30); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); stepFrame(e.shiftKey ? 5 : 1 / 30); }
    else if (e.key === 'Home') { stopAll(); src.currentTime = S.selIn; }
    else if (e.key === 'End') { stopAll(); src.currentTime = S.selOut; }
    else if (e.key === 'Escape' && S.cutEdit) endCut('cancel');
  });

  // ── זום ────────────────────────────────────────────────────────────────
  $('rngZoom').addEventListener('input', (e) => tl.setZoom01(+e.target.value));
  $('btnZoomIn').addEventListener('click', () => { tl.setZoom01(Math.min(1, tl.getZoom01() + 0.1)); $('rngZoom').value = tl.getZoom01(); });
  $('btnZoomOut').addEventListener('click', () => { tl.setZoom01(Math.max(0, tl.getZoom01() - 0.1)); $('rngZoom').value = tl.getZoom01(); });
  $('btnZoomFit').addEventListener('click', () => { tl.zoomFit(); });
  $('btnZoomSel').addEventListener('click', () => { if (S.selOut > S.selIn) tl.zoomTo(S.selIn, S.selOut); });

  // ── לשוניות ─────────────────────────────────────────────────────────────
  function setTab(k) {
    S.set.tab = k;
    document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('on', b.dataset.tab === k));
    document.querySelectorAll('.pane').forEach((p) => { p.hidden = p.dataset.pane !== k; });
  }
  document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => { setTab(b.dataset.tab); saveSettings(); }));

  $('btnResultClose').addEventListener('click', () => $('resultDlg').close());
  $('resultDlg').addEventListener('close', () => $('resultVideo').pause());

  // ── שפה ────────────────────────────────────────────────────────────────
  $('btnLog').addEventListener('click', () => C.log.download());
  $('btnLang').addEventListener('click', () => {
    C.setLang(C.lang === 'he' ? 'en' : 'he');
    renderPlatforms(); sizePreview(); renderBrandStatus(); drawPreview(); updateTimes(); renderBatch(); renderStruct(); renderCaps(); renderCuts(); renderMusic();
  });

  // ── אתחול ──────────────────────────────────────────────────────────────
  (async () => {
    C.applyI18n();
    fillFonts();
    const saved = await C.store.get('settings');
    if (saved) { delete saved.fit; delete saved.focus; Object.assign(S.set, saved); }   // fit/focus: לפני שהיה מסגור חופשי
    if (S.set.platform && C.platform(S.set.platform)?.format !== S.set.format) S.set.platform = null;
    S.set.use = { intro: true, outro: true, logo: true, ...(S.set.use || {}) };
    S.set.captions ||= {};
    S.set.cuts ||= {};
    syncControls();
    renderMusic();
    setTab(S.set.tab || 'clips');
    renderBatch();
    applyVolume();
    sizePreview();
    drawPreview();
    for (const kind of Object.keys(SLOT)) {
      let blob = await C.store.get('brand.' + kind);
      let from = 'user';
      if (!blob) { blob = await folderBrand(kind); from = 'folder'; }
      if (blob) await applyBrand(kind, blob, from);
    }
    renderBrandStatus();
    renderStruct();
    document.body.classList.add('ready');
  })();
})();
