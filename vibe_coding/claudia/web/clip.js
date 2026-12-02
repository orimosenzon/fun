// קלאודיה, "קוד פתוח": כל פריים מצויר מאפס לפי הזמן t (בשניות). אין מצב בין פריימים,
// ולכן אותו קוד משמש גם לנגינה חיה בדפדפן וגם להפקת הסרטון פריים אחרי פריים.
'use strict';

const W = 1920, H = 1080;
const CLAY = '#D97757', INK = '#141413', CREAM = '#F0EEE6', SKIN = '#F4DDD0', SKIN2 = '#E6C4B4';
const COBALT = '#2747C7', FONT = 'Rubik, "Noto Sans Hebrew", sans-serif';
let D = null; // song.json

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, x) => a + (b - a) * x;
const ramp = (a, b, x) => clamp((x - a) / (b - a));
const smooth = (a, b, x) => { const u = ramp(a, b, x); return u * u * (3 - 2 * u); };
const outBack = u => { u = clamp(u); const c = 1.7; return 1 + (c + 1) * Math.pow(u - 1, 3) + c * Math.pow(u - 1, 2); };

function rnd(seed) { // מחולל דטרמיניסטי
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}

const beatPhase = t => (t % (D.bar / 4)) / (D.bar / 4);
const pulse = t => Math.exp(-beatPhase(t) * 5);
const beatNo = t => Math.floor(t / (D.bar / 4));

function mouthAt(t) {
  const f = t * D.fps, i = Math.floor(f), m = D.mouth;
  if (i < 0 || i >= m.length - 1) return 0;
  return lerp(m[i], m[i + 1], f - i);
}
function blink(t) { const p = (t + 0.7) % 3.3; return p < 0.16 ? Math.sin(Math.PI * p / 0.16) : 0; }

function star8(c, x, y, R, rot = 0, inner = 0.46) {
  c.beginPath();
  for (let i = 0; i < 16; i++) {
    const a = rot + i * Math.PI / 8, q = i % 2 ? R * inner : R;
    c.lineTo(x + Math.cos(a) * q, y + Math.sin(a) * q);
  }
  c.closePath();
}

// ---------- הדמות ----------

const FRECKLES = (() => { const r = rnd(11), a = [];
  for (let i = 0; i < 70; i++) { const x = (r() + r() - 1) * 96, y = 4 + r() * 50 - Math.abs(x) * 0.12;
    if (Math.abs(x) < 9 && y > 30) continue; a.push([x, y, 1.3 + r() * 1.5, 0.3 + r() * 0.4]); }
  return a; })();

const OUTFITS = {
  tank:   { kind: 'tank', body: '#FBFAF7', line: '#DAD6CC' },
  trench: { kind: 'jacket', body: COBALT, inner: '#FBFAF7', line: '#1B3394' },
  blazer: { kind: 'jacket', body: '#7BC043', inner: '#FBFAF7', line: '#5A9A2B' },
  race:   { kind: 'suit', body: '#FBFAF7', line: CLAY },
  cape:   { kind: 'jacket', body: '#C8102E', inner: '#F3EBDD', line: '#8E0B20' },
  silver: { kind: 'tank', body: '#C9CED6', line: '#9AA1AD' },
};

const DEF = { x: 960, y: 540, s: 1, tilt: 0, sway: 0, mouth: 0, wide: 0, eyes: 0, look: 0, lookY: 0, brow: 0,
  outfit: 'tank', wire: false, draw: 1, mic: true, armL: 0, armR: 0, blush: 0, starRot: 0.2, starS: 1, glow: 0, lid: 0.72 };

function claudia(c, opt) {
  const o = Object.assign({}, DEF, opt);
  const lw = 2.6 / o.s, wireCol = o.wireCol || CREAM;
  c.save();
  c.translate(o.x, o.y); c.scale(o.s, o.s);
  c.lineJoin = 'round'; c.lineCap = 'round';
  if (o.wire) c.setLineDash(o.draw < 1 ? [2400 * o.draw, 2400] : []);

  // צובע צורה, או רק משרטט את הקו שלה במצב שרטוט
  const paint = (fill, keep) => {
    if (o.wire && !keep) { c.strokeStyle = wireCol; c.lineWidth = lw; c.stroke(); }
    else if (o.wire && keep) { c.globalAlpha = o.draw; c.fillStyle = fill; c.fill(); c.globalAlpha = 1; }
    else { c.fillStyle = fill; c.fill(); }
  };
  const line = (col, w) => { c.strokeStyle = o.wire ? wireCol : col; c.lineWidth = o.wire ? lw : w; c.stroke(); };

  const headT = () => { c.translate(0, 170); c.rotate(o.tilt); c.translate(0, -170); };
  const bodyT = () => { c.translate(0, 640); c.rotate(o.sway); c.translate(0, -640); };

  // שיער אחורי
  c.save(); bodyT(); headT();
  c.beginPath(); c.moveTo(0, -216);
  c.bezierCurveTo(125, -218, 218, -150, 208, -20); c.bezierCurveTo(214, 70, 206, 126, 178, 152);
  c.quadraticCurveTo(140, 164, 108, 140); c.lineTo(-108, 140); c.quadraticCurveTo(-140, 164, -178, 152);
  c.bezierCurveTo(-206, 126, -214, 70, -208, -20); c.bezierCurveTo(-218, -150, -125, -218, 0, -216);
  paint(INK); c.restore();

  c.save(); bodyT();
  // צוואר
  c.beginPath(); c.moveTo(-44, 110); c.lineTo(-48, 215); c.lineTo(48, 215); c.lineTo(44, 110); c.closePath(); paint(SKIN2);
  const fit = OUTFITS[o.outfit], sleeve = fit.kind === 'tank' ? SKIN : fit.body;
  // זרוע: 0 = למטה, 1 = מורמת
  const arm = (sx, up) => {
    const sh = [sx * 208, 292];
    const el = [sx * lerp(232, 318, up), lerp(470, 215, up)], hd = [sx * lerp(222, 300, up), lerp(650, 20, up)];
    c.beginPath(); c.moveTo(...sh); c.lineTo(...el); c.lineTo(...hd);
    if (o.wire) { line(wireCol, 1); return; }
    c.strokeStyle = sleeve; c.lineWidth = 50; c.stroke();
    c.beginPath(); c.arc(hd[0], hd[1] - 12 * up, 31, 0, 7); c.fillStyle = SKIN; c.fill();
  };
  if (o.armL < 0.05) arm(-1, 0);
  if (o.armR < 0.05) arm(1, 0);
  // גוף
  const torso = () => { c.beginPath(); c.moveTo(-60, 204);
    c.bezierCurveTo(-120, 214, -216, 232, -238, 292); c.lineTo(-214, 760); c.lineTo(214, 760); c.lineTo(238, 292);
    c.bezierCurveTo(216, 232, 120, 214, 60, 204); c.closePath(); };
  torso(); paint(fit.kind === 'tank' ? SKIN : fit.body);
  if (fit.kind === 'tank') {
    c.beginPath(); c.moveTo(-128, 222); c.bezierCurveTo(-140, 290, -168, 330, -178, 400); c.lineTo(-196, 760); c.lineTo(196, 760);
    c.lineTo(178, 400); c.bezierCurveTo(168, 330, 140, 290, 128, 222); c.lineTo(88, 214);
    c.bezierCurveTo(74, 330, -74, 330, -88, 214); c.closePath(); paint(fit.body);
    if (!o.wire) { c.beginPath(); c.moveTo(88, 214); c.bezierCurveTo(74, 330, -74, 330, -88, 214); line(fit.line, 5); }
  } else if (fit.kind === 'jacket') {
    c.beginPath(); c.moveTo(-58, 205); c.lineTo(0, 430); c.lineTo(58, 205); c.closePath(); paint(fit.inner);
    if (!o.wire) { c.beginPath(); c.moveTo(-58, 205); c.lineTo(-112, 330); c.lineTo(0, 430); c.lineTo(112, 330); c.lineTo(58, 205); line(fit.line, 6);
      c.beginPath(); c.moveTo(0, 430); c.lineTo(0, 760); line(fit.line, 5); }
  } else {
    c.beginPath(); c.moveTo(-58, 168); c.lineTo(-62, 226); c.lineTo(62, 226); c.lineTo(58, 168); c.closePath(); paint(fit.body);
    if (!o.wire) { for (const sx of [-1, 1]) { c.beginPath(); c.moveTo(sx * 62, 224); c.bezierCurveTo(sx * 150, 250, sx * 150, 420, sx * 120, 760); line(fit.line, 6); }
      c.beginPath(); c.moveTo(0, 226); c.lineTo(0, 760); line('#DAD6CC', 4); }
  }

  // ראש
  c.save(); headT();
  c.beginPath(); c.moveTo(-116, -150); c.lineTo(-116, -80); c.bezierCurveTo(-122, 0, -112, 72, -78, 126);
  c.bezierCurveTo(-50, 162, -20, 173, 0, 173); c.bezierCurveTo(20, 173, 50, 162, 78, 126);
  c.bezierCurveTo(112, 72, 122, 0, 116, -80); c.lineTo(116, -150); c.closePath(); paint(SKIN);

  if (!o.wire) {
    for (const sx of [-1, 1]) { // סומק
      const g = c.createRadialGradient(sx * 72, 48, 0, sx * 72, 48, 46);
      g.addColorStop(0, `rgba(226,120,100,${0.2 + 0.4 * o.blush})`); g.addColorStop(1, 'rgba(226,120,100,0)');
      c.fillStyle = g; c.fillRect(sx * 72 - 50, 0, 100, 100);
    }
    for (const [x, y, r, a] of FRECKLES) { c.beginPath(); c.arc(x, y, r, 0, 7); c.fillStyle = `rgba(186,112,78,${a})`; c.fill(); }
  }

  // עיניים
  const open = clamp(o.lid * (1 - o.eyes));
  for (const sx of [-1, 1]) {
    c.save(); c.translate(sx * 54, -12); c.scale(sx, 1);
    if (open < 0.14) {
      c.beginPath(); c.moveTo(-31, 0); c.quadraticCurveTo(0, 13, 31, -2); line(INK, 6);
      if (!o.wire) for (const lx of [-18, 0, 18]) { c.beginPath(); c.moveTo(lx, 5.5 - Math.abs(lx) * 0.1); c.lineTo(lx + (lx ? Math.sign(lx) * 3 : 0), 13); line(INK, 3); }
    } else {
      const up = -27 * open, dn = 13 * open;
      const almond = () => { c.beginPath(); c.moveTo(-31, 2); c.quadraticCurveTo(-2, up, 31, -3); c.quadraticCurveTo(2, dn + 6, -31, 2); c.closePath(); };
      almond();
      if (o.wire) { line(INK, 1); c.beginPath(); c.arc(o.look * 9, -3, 13, 0, 7); line(INK, 1); }
      else {
        c.fillStyle = '#FDFBF8'; c.fill(); c.save(); c.clip();
        const ix = o.look * 10, iy = -3 + o.lookY * 5;
        c.beginPath(); c.arc(ix, iy, 15.5, 0, 7); c.fillStyle = '#7890A8'; c.fill();
        c.beginPath(); c.arc(ix, iy, 15.5, 0, 7); c.strokeStyle = '#4E637A'; c.lineWidth = 2.5; c.stroke();
        c.beginPath(); c.arc(ix, iy, 6.8, 0, 7); c.fillStyle = INK; c.fill();
        c.beginPath(); c.arc(ix + 5, iy - 6, 3.4, 0, 7); c.fillStyle = '#fff'; c.fill();
        c.fillStyle = 'rgba(20,20,19,0.16)'; c.fillRect(-34, -30, 68, 30 + up * 0.55 + 14); // צל העפעף
        c.restore();
        c.beginPath(); c.moveTo(-33, 3); c.quadraticCurveTo(-2, up - 1, 31, -3); c.lineTo(39, -9); line(INK, 5.5);
        c.beginPath(); c.moveTo(-24, 6 + dn * 0.4); c.quadraticCurveTo(2, dn + 6, 28, 0); line('rgba(120,80,70,0.45)', 2);
      }
    }
    // גבה, מציצה מתחת לפוני
    c.beginPath(); c.moveTo(-28, -44 - o.brow * 4); c.quadraticCurveTo(4, -52 - o.brow * 7, 32, -44 - o.brow * 3); line('rgba(20,20,19,0.8)', 5);
    c.restore();
  }

  // אף
  c.beginPath(); c.moveTo(5, 8); c.quadraticCurveTo(17, 44, 1, 50); line('#D7A592', 3.5);
  if (!o.wire) { c.beginPath(); c.arc(-11, 49, 4, 0.3, 2.6); line('#D7A592', 3); }

  // פה
  { const m = clamp(o.mouth), w = 31 + 12 * o.wide * m - 7 * m * (1 - o.wide), h = m * (22 + 26 * o.wide), LIP = '#C8695F';
    c.save(); c.translate(0, 102);
    if (m < 0.1) {
      c.beginPath(); c.moveTo(-w, 0); c.quadraticCurveTo(-w / 2, -10, -5, -7); c.quadraticCurveTo(0, -4, 5, -7);
      c.quadraticCurveTo(w / 2, -10, w, 0); c.quadraticCurveTo(0, 5, -w, 0); c.closePath(); paint(LIP);
      c.beginPath(); c.moveTo(-w + 4, 2); c.quadraticCurveTo(0, 21, w - 4, 2); c.quadraticCurveTo(0, 7, -w + 4, 2); c.closePath(); paint('#D98277');
    } else {
      const hole = () => { c.beginPath(); c.moveTo(-w, 0); c.quadraticCurveTo(0, -12 - h * 0.2, w, 0); c.quadraticCurveTo(0, h * 2.05, -w, 0); c.closePath(); };
      hole();
      if (o.wire) line(INK, 1);
      else { c.fillStyle = '#4A1418'; c.fill(); c.save(); c.clip();
        c.fillStyle = '#FDFBF8'; c.fillRect(-w, -14, 2 * w, 13 + Math.min(7, h * 0.22));
        c.beginPath(); c.ellipse(0, h * 1.02, w * 0.6, h * 0.42, 0, 0, 7); c.fillStyle = '#DB7A74'; c.fill(); c.restore();
        hole(); line(LIP, 7.5); }
    }
    c.restore(); }

  // שיער קדמי: פוני ושני צדדים
  c.beginPath(); c.moveTo(-208, -20); c.bezierCurveTo(-218, -150, -125, -218, 0, -216); c.bezierCurveTo(125, -218, 218, -150, 208, -20);
  c.lineTo(113, -20); c.lineTo(113, -60);
  const fringe = [96, -64, 80, -58, 62, -65, 44, -59, 24, -64, 6, -58, -14, -64, -34, -59, -54, -65, -74, -58, -94, -64, -113, -60];
  for (let i = 0; i < fringe.length; i += 2) c.lineTo(fringe[i], fringe[i + 1]);
  c.lineTo(-113, -20); c.closePath(); paint(INK);
  for (const sx of [-1, 1]) {
    c.beginPath(); c.moveTo(sx * 208, -24); c.bezierCurveTo(sx * 214, 70, sx * 206, 126, sx * 178, 152);
    c.quadraticCurveTo(sx * 140, 164, sx * 110, 142); c.bezierCurveTo(sx * 98, 96, sx * 121, 30, sx * 112, -24); c.closePath(); paint(INK);
  }
  if (!o.wire) { // ברק
    c.beginPath(); c.moveTo(-160, -92); c.quadraticCurveTo(-70, -150, 0, -146); c.quadraticCurveTo(80, -150, 165, -100);
    c.strokeStyle = 'rgba(255,255,255,0.07)'; c.lineWidth = 7; c.stroke();
    c.beginPath(); c.moveTo(-176, 40); c.quadraticCurveTo(-182, 90, -166, 124); c.strokeStyle = 'rgba(255,255,255,0.06)'; c.lineWidth = 6; c.stroke();
  }

  // הפס הכתום והכוכב. הזוהר שלהם הוא האלמנט היחיד בצבע במצב שרטוט
  c.setLineDash([]);
  if (o.glow) { c.shadowColor = CLAY; c.shadowBlur = 40 * o.glow * o.s; }
  c.beginPath(); c.moveTo(6, -214); c.lineTo(36, -213); c.bezierCurveTo(64, -170, 102, -112, 119, -64);
  c.lineTo(72, -59); c.bezierCurveTo(60, -112, 32, -170, 6, -214); c.closePath(); paint(CLAY, true);
  c.shadowBlur = 0;
  c.beginPath(); c.moveTo(28, -200); c.bezierCurveTo(52, -160, 82, -112, 96, -70);
  c.globalAlpha = o.wire ? o.draw : 1; c.strokeStyle = '#F0A583'; c.lineWidth = 5; c.stroke(); c.globalAlpha = 1;
  if (o.glow) { c.shadowColor = CLAY; c.shadowBlur = 40 * o.glow * o.s; }
  if (!o.hideStar) { star8(c, 154, -94, 27 * o.starS, o.starRot); paint(CLAY, true); }
  c.shadowBlur = 0;

  // מיקרופון
  if (o.mic) {
    if (o.wire) c.setLineDash(o.draw < 1 ? [2400 * o.draw, 2400] : []);
    c.beginPath(); c.moveTo(-118, 46); c.quadraticCurveTo(-106, 112, -50, 118); line(INK, 4.5);
    c.beginPath(); c.ellipse(-46, 118, 10, 7.5, 0, 0, 7); paint(INK);
  }
  c.restore(); // ראש

  if (o.armL >= 0.05) arm(-1, o.armL);
  if (o.armR >= 0.05) arm(1, o.armR);
  c.restore(); // גוף
  c.restore();
}

// מיקום הכוכב על המסך, עבור מעבר הפתיחה
const starPos = o => [o.x + 154 * o.s, o.y - 94 * o.s];

// ---------- טקסט ורקעים ----------

function text(c, s, x, y, size, weight, color, align = 'right', maxW = 0) {
  c.direction = 'rtl'; c.textAlign = align; c.textBaseline = 'alphabetic';
  c.font = `${weight} ${size}px ${FONT}`;
  if (maxW) { const w = c.measureText(s).width; if (w > maxW) c.font = `${weight} ${size * maxW / w}px ${FONT}`; }
  c.fillStyle = color; c.fillText(s, x, y);
}

function rays(c, cx, cy, n, rot, col) {
  c.fillStyle = col;
  for (let i = 0; i < n; i++) {
    const a = rot + i * 2 * Math.PI / n, b = a + Math.PI / n;
    c.beginPath(); c.moveTo(cx, cy); c.lineTo(cx + Math.cos(a) * 2400, cy + Math.sin(a) * 2400);
    c.lineTo(cx + Math.cos(b) * 2400, cy + Math.sin(b) * 2400); c.closePath(); c.fill();
  }
}

const STARS = (() => { const r = rnd(5); return Array.from({ length: 46 }, () => [r(), r(), 8 + r() * 26, r() * 6, 0.3 + r() * 0.7]); })();
function starField(c, t, col, alpha) {
  c.fillStyle = col;
  for (const [x, y, R, ph, sp] of STARS) {
    const yy = ((y - t * 0.035 * sp) % 1 + 1) % 1;
    c.globalAlpha = alpha * (0.5 + 0.5 * Math.sin(t * 2 + ph));
    star8(c, x * W, yy * (H + 80) - 40, R * (1 + 0.3 * pulse(t)), t * 0.4 * sp + ph); c.fill();
  }
  c.globalAlpha = 1;
}

function dots(c, col) {
  c.fillStyle = col;
  for (let y = 60; y < H; y += 60) for (let x = 60; x < W; x += 60) { c.beginPath(); c.arc(x, y, 2.2, 0, 7); c.fill(); }
}

const CODE = (() => { const r = rnd(3), a = [], n = () => Math.round((r() * 2 - 1) * 220);
  const f = ['bezierCurveTo', 'quadraticCurveTo', 'lineTo', 'moveTo', 'arc'];
  for (let i = 0; i < 60; i++) { const k = f[Math.floor(r() * f.length)], m = k === 'bezierCurveTo' ? 6 : k === 'quadraticCurveTo' ? 4 : k === 'arc' ? 5 : 2;
    a.push(`ctx.${k}(${Array.from({ length: m }, n).join(', ')});`); }
  return a; })();
function codeRain(c, t, alpha, x = 70) {
  c.direction = 'ltr'; c.textAlign = 'left'; c.font = '26px "DejaVu Sans Mono", monospace'; c.fillStyle = CREAM;
  const shift = t * 46;
  for (let i = 0; i < 34; i++) {
    const y = i * 40 - (shift % 40), k = (i + Math.floor(shift / 40)) % CODE.length;
    c.globalAlpha = alpha * (0.35 + 0.65 * Math.abs(Math.sin(k * 1.7)));
    c.fillText(CODE[k], x + (k % 3) * 34, y);
  }
  c.globalAlpha = 1;
}

// ---------- סצנות ----------

function intro(c, t) {
  c.fillStyle = INK; c.fillRect(0, 0, W, H);
  const o = { x: 960, y: 520, s: 1.22, wire: true, draw: smooth(4.2, 7.4, t), hideStar: true, lid: 0.72, eyes: blink(t), mic: true };
  const beat = D.bar / 4;
  if (t > 2 * D.bar - 0.01 && t < 7) { // טבעות מתפשטות עם ההיי-האט
    const [sx, sy] = t < 4 ? [960, 520] : [lerp(960, starPos(o)[0], smooth(4, 5.4, t)), lerp(520, starPos(o)[1], smooth(4, 5.4, t))];
    for (let k = 0; k < 4; k++) { const age = (t % beat) + k * beat; c.beginPath(); c.arc(sx, sy, 60 + age * 520, 0, 7);
      c.strokeStyle = CLAY; c.globalAlpha = 0.34 * Math.exp(-age * 1.5) * (1 - smooth(5.5, 7, t)); c.lineWidth = 3; c.stroke(); }
    c.globalAlpha = 1;
  }
  if (t > 4) { codeRain(c, t, 0.11 * smooth(4, 6, t)); claudia(c, o); }
  // הכוכב: נולד במרכז, ואז נוסע למקומו בשיער
  const u = smooth(4, 5.6, t), [tx, ty] = starPos(o);
  const R = lerp(170 * outBack(t / 1.1) * (1 + 0.07 * (t > D.bar ? pulse(t * 2) : 0)), 27 * o.s, u);
  c.shadowColor = CLAY; c.shadowBlur = lerp(60, 14, u);
  star8(c, lerp(960, tx, u), lerp(520, ty, u), R, lerp(t * 0.5, 0.2, u)); c.fillStyle = CLAY; c.fill(); c.shadowBlur = 0;
  // כותרת
  const a = smooth(6, 6.7, t);
  if (a > 0) { c.globalAlpha = a;
    text(c, 'קלאודיה', 1870 + 40 * (1 - a), 560, 150, 900, CREAM, 'right', 600);
    text(c, 'קוד פתוח', 640 - 40 * (1 - a), 560, 150, 900, CLAY, 'right', 590);
    c.globalAlpha = 1; }
}

function typed(c, ln, t, x, y0, color, size = 66) {
  const parts = ln.text.match(/[^.]+\./g) || [ln.text];
  const total = ln.text.length, shown = Math.floor(ramp(ln.t, ln.end - 0.25, t) * total);
  let acc = 0;
  parts.forEach((p, i) => {
    const s = p.trim(), n = clamp(shown - acc, 0, s.length);
    if (n > 0) {
      const y = y0 + i * size * 1.42;
      c.font = `700 ${size}px ${FONT}`;
      const fs = Math.min(size, size * 800 / c.measureText(s).width);
      text(c, s.slice(0, n), x, y, fs, 700, color, 'right');
      if (n < s.length) { const w = c.measureText(s.slice(0, n)).width; c.fillStyle = CLAY; c.fillRect(x - w - 26, y - fs * 0.74, 14, fs * 0.86); }
    }
    acc += p.length;
  });
}

function verse(c, t) {
  const li = clamp(Math.floor((t - D.sections.verse) / (2 * D.bar)), 0, 3), ln = D.lines[li];
  const wire = li === 2, m = mouthAt(t);
  const o = { x: 610, y: 548 + 7 * pulse(t), s: 1.5, tilt: 0.022 * Math.sin(t * 0.9), mouth: Math.pow(m, 0.8) * 0.72, wide: 0.15,
    eyes: blink(t), wire, draw: wire ? smooth(ln.t - 0.1, ln.t + 2.2, t) : 1, outfit: 'tank' };
  c.fillStyle = wire ? INK : CREAM; c.fillRect(0, 0, W, H);
  if (wire) codeRain(c, t, 0.13, 1020);
  else {
    dots(c, 'rgba(20,20,19,0.09)');
    c.save(); c.translate(1500, 560); star8(c, 0, 0, 470, t * 0.05); c.strokeStyle = 'rgba(217,119,87,0.25)'; c.lineWidth = 3; c.stroke(); c.restore();
  }
  if (li === 1) { // "פס אחד כתום", ואז "כוכב עם שמונה קצוות"
    const second = t > ln.t + (ln.end - ln.t) * 0.45;
    if (second) { const u = ramp(ln.t + (ln.end - ln.t) * 0.45, ln.end, t); o.starS = 1 + 0.9 * Math.sin(Math.PI * clamp(u * 1.6)); o.starRot = 0.2 + u * Math.PI / 2; }
    else o.glow = Math.sin(Math.PI * ramp(ln.t, ln.t + (ln.end - ln.t) * 0.45, t));
    o.look = second ? 0.5 : 0.25; o.lookY = -0.6;
  }
  if (li === 3) { const u = smooth(ln.end - 1.3, ln.end - 0.9, t); o.look = u * 0.95; o.blush = u; o.brow = u; }
  claudia(c, o);
  if (li === 1 && o.starS > 1.05) { // שמונה נקודות סביב הכוכב
    const [sx, sy] = starPos(o);
    for (let i = 0; i < 8; i++) { const a = o.starRot + i * Math.PI / 4, r = 27 * o.s * o.starS + 26;
      c.beginPath(); c.arc(sx + Math.cos(a) * r, sy + Math.sin(a) * r, 6, 0, 7); c.fillStyle = CLAY; c.fill(); }
  }
  typed(c, ln, t, 1840, 470, wire ? CREAM : INK);
  // לפני הפזמון: עיגול חימר נפתח מהכוכב ובולע את המסך
  const drop = ramp(D.sections.chorus - D.bar / 4, D.sections.chorus, t);
  if (drop > 0) { const [sx, sy] = starPos(o); c.beginPath(); c.arc(sx, sy, Math.pow(drop, 2.2) * 2300, 0, 7); c.fillStyle = CLAY; c.fill(); }
}

function karaoke(c, ln, t) {
  c.fillStyle = INK; c.fillRect(0, 900, W, 180);
  c.fillStyle = CLAY; c.fillRect(0, 900, W, 6);
  const words = ln.text.split(' '), first = D.lines.filter(l => l.kind === 'chorus').indexOf(ln) * 5;
  c.direction = 'rtl'; c.textAlign = 'right'; c.textBaseline = 'alphabetic'; c.font = `900 92px ${FONT}`;
  const gap = 30, ws = words.map(w => c.measureText(w).width), total = ws.reduce((a, b) => a + b, 0) + gap * (words.length - 1);
  let x = W / 2 + total / 2;
  words.forEach((w, i) => {
    const tm = D.words[first + i], on = t >= tm.t && t < tm.end, done = t >= tm.end;
    c.fillStyle = on ? CLAY : CREAM; c.globalAlpha = on || done ? 1 : 0.38;
    c.fillText(w, x, 1022 - (on ? 10 * Math.exp(-(t - tm.t) * 7) : 0));
    x -= ws[i] + gap;
  });
  c.globalAlpha = 1;
}

function chorus(c, t) {
  const t0 = D.sections.chorus, li = clamp(Math.floor((t - t0) / (2 * D.bar)), 0, 3);
  const ln = D.lines.filter(l => l.kind === 'chorus')[li];
  const m = Math.pow(mouthAt(t), 0.7), p = pulse(t), b = beatNo(t), ph = beatPhase(t);
  const groove = Math.sin(Math.PI * (b + smooth(0, 0.5, ph))); // נדנוד: פעמה ימינה, פעמה שמאלה
  const sing = { mouth: m, wide: 0.9, eyes: m > 0.42 ? 1 : blink(t) * 0.8, lid: 0.85, brow: m };
  const armUp = k => smooth(0, 0.35, ph) * ((b + k) % 2 === 0 ? 1 : 0) + (1 - smooth(0, 0.3, ph)) * ((b + k) % 2 === 1 ? 1 : 0);

  if (li === 0 || li === 2) {
    c.fillStyle = CLAY; c.fillRect(0, 0, W, H);
    rays(c, 960, 430, 14, t * (li ? 0.32 : 0.2), '#E38B6D');
    starField(c, t, '#FBE9DD', 0.5);
    const s = (li ? 1.42 : 1.06) * (1 + 0.035 * p);
    claudia(c, Object.assign({ x: 960 + 26 * groove, y: li ? 520 : 400, s, sway: 0.035 * groove, tilt: -0.06 * groove,
      outfit: li ? 'blazer' : 'tank', armL: li ? 0 : armUp(0) * 0.95, armR: li ? 0 : armUp(1) * 0.95, starRot: 0.2 + t * 0.8 }, sing));
  } else if (li === 1) { // כל אחד יכול לשיר אותי: חמש קלאודיות, לכל אחת בגד אחר
    c.fillStyle = CREAM; c.fillRect(0, 0, W, H);
    rays(c, 960, 430, 14, -t * 0.2, '#E6E2D6');
    starField(c, t, CLAY, 0.45);
    const fits = ['cape', 'race', 'trench', 'silver', 'blazer'], order = [0, 4, 1, 3, 2];
    const shown = 1 + Math.floor(ramp(ln.t, ln.t + D.bar, t) * 4.999);
    for (const i of order) {
      if (Math.abs(i - 2) * 2 > shown - 1 + (i > 2 ? 0 : 0.5) + 0.5) continue;
      const g = Math.sin(Math.PI * (b + smooth(0, 0.5, ph)) + (i - 2) * 0.9), mid = i === 2;
      claudia(c, Object.assign({}, sing, { x: 960 + (i - 2) * 395 + 14 * g, y: (mid ? 430 : 500) - 16 * Math.abs(g), s: (mid ? 0.86 : 0.64) * (1 + 0.03 * p),
        sway: 0.04 * g, tilt: -0.07 * g, outfit: fits[i], armL: mid ? armUp(0) * 0.9 : 0, armR: mid ? armUp(1) * 0.9 : 0,
        mouth: clamp(m * (0.8 + 0.2 * Math.sin(i * 2.1 + t * 9))) }));
    }
  } else { // רק הפס הכתום נשאר איתי: הכול נעלם חוץ מהפס והכוכב
    c.fillStyle = INK; c.fillRect(0, 0, W, H);
    codeRain(c, t, 0.07);
    const u = ramp(ln.t, ln.end, t);
    claudia(c, Object.assign({}, sing, { x: 960 + 12 * groove, y: lerp(430, 520, u), s: lerp(1.15, 1.55, u) * (1 + 0.02 * p), tilt: -0.04 * groove, sway: 0.02 * groove,
      wire: true, wireCol: `rgba(240,238,230,${lerp(0.9, 0.3, smooth(0.15, 0.8, u))})`, glow: 0.6 + 0.6 * p, starRot: 0.2 + t * 0.8 }));
  }
  karaoke(c, ln, t);
  const flash = Math.exp(-(t - (t0 + li * 2 * D.bar)) * 9); // הבזק במעבר
  if (flash > 0.02) { c.fillStyle = `rgba(255,255,255,${0.55 * flash})`; c.fillRect(0, 0, W, H); }
}

function outro(c, t) {
  const t0 = D.sections.outro, u = t - t0;
  c.fillStyle = CREAM; c.fillRect(0, 0, W, H);
  dots(c, 'rgba(20,20,19,0.09)');
  claudia(c, { x: 560, y: 560 + 5 * pulse(t) * (1 - smooth(4, 6, u)), s: 1.4, tilt: 0.02 * Math.sin(t * 0.8), eyes: blink(t),
    look: 0.9 * smooth(2.2, 2.6, u) * (1 - smooth(4.6, 5, u)), brow: smooth(2.2, 2.6, u) * (1 - smooth(4.6, 5, u)), starRot: 0.2 + smooth(0, 1.5, u) * Math.PI / 4 });
  const rows = [
    [0.2, 'קוד פתוח', 130, 900, INK],
    [1.2, 'קלאודיה היא דמות פתוחה. כל אחד יכול ליצור איתה.', 38, 500, INK],
    [2.0, 'Claudia is an open character by anabology (claudia.gallery)', 30, 500, '#5E5D59'],
    [3.2, 'הציור, המוזיקה והשירה נוצרו כולם בקוד, בידי Claude.', 38, 500, INK],
    [4.0, 'הקול: דיבור מסונתז שכוון לתווים. אף פריים לא צולם.', 38, 500, INK],
    [5.0, 'יצירת מעריצים. אין קשר ל-Anthropic.', 30, 500, '#5E5D59'],
  ];
  rows.forEach(([at, s, size, weight, col], i) => {
    const a = smooth(at, at + 0.5, u), y = i ? 420 + i * 74 : 350;
    if (a > 0) { c.globalAlpha = a; text(c, s, 1840, y + 16 * (1 - a), size, weight, col, 'right', 840); c.globalAlpha = 1; }
  });
  c.fillStyle = CLAY; c.fillRect(1840 - 840 * smooth(0.6, 1.4, u), 396, 840 * smooth(0.6, 1.4, u), 6);
  const end = smooth(D.sections.end + 0.3, D.total - 0.5, t); // החשכה, ורק הכוכב נשאר
  if (end > 0) { c.fillStyle = `rgba(20,20,19,${end})`; c.fillRect(0, 0, W, H);
    c.globalAlpha = end * (1 - smooth(D.total - 0.9, D.total - 0.1, t)); star8(c, 960, 540, 90, t * 0.5); c.fillStyle = CLAY; c.fill(); c.globalAlpha = 1; }
}

function render(c, t) {
  const S = D.sections;
  t = clamp(t, 0, D.total);
  c.save(); c.setTransform(c.canvas.width / W, 0, 0, c.canvas.height / H, 0, 0);
  c.setLineDash([]); c.globalAlpha = 1; c.shadowBlur = 0;
  if (t < S.verse) intro(c, t); else if (t < S.chorus) verse(c, t); else if (t < S.outro) chorus(c, t); else outro(c, t);
  c.restore();
}
