import { friendsGlobe } from '/globe.js';
import { keepWhole } from '/limit.js';
import { updatePanel } from '/update.js';
import { messenger } from '/messages.js';
import { feelings } from '/reactions.js';
import { noticesPage, pushCard, pushControls, pushHint, pushKeep, pushListen, quietNote, silenceButton } from '/notices.js';

const app = document.getElementById('app');
// Beside the feed: the update on the left once there is room for it, and the globe on the
// right once there is room for both.
const SIDE_UPDATE = matchMedia('(min-width: 1000px)');
const SIDE_GLOBE = matchMedia('(min-width: 1240px)');
const nav = document.getElementById('nav');
const MAX_IMAGE_SIDE = 1600;
const MAX_IMAGES = 4;
const MAX_REPORTS = 20;
let reports = 0;
const ICONS = {
  user: 'M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2M12 3a4 4 0 1 0 0 8a4 4 0 1 0 0-8',
  info: 'M12 22a10 10 0 1 0 0-20a10 10 0 0 0 0 20M12 16v-4M12 8h.01',
  shield: 'M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z',
  logout: 'M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9',
  comment: 'M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z',
  link: 'M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71',
  trash: 'M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6M10 11v6M14 11v6',
  image: 'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2zM8.5 10a1.5 1.5 0 1 0 0-3a1.5 1.5 0 0 0 0 3M21 15l-5-5L5 21',
  home: 'M3 11l9-8 9 8M5 10v10h14V10',
  locate: 'M12 8a4 4 0 1 0 0 8a4 4 0 0 0 0-8M12 2v4M12 18v4M2 12h4M18 12h4',
  expand: 'M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5',
  shrink: 'M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5',
  settings: 'M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6',
  camera: 'M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2zM12 17a4 4 0 1 0 0-8a4 4 0 0 0 0 8',
  leaf: 'M11 20A7 7 0 0 1 4 13C4 7 10 4 20 4c0 10-3 16-9 16zM4 21c2-6 6-9 11-11',
  users: 'M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2M9 3a4 4 0 1 0 0 8a4 4 0 1 0 0-8M23 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75',
  globe: 'M12 2a10 10 0 1 0 0 20a10 10 0 0 0 0-20M2 12h20M12 2a15.3 15.3 0 0 1 4 10a15.3 15.3 0 0 1-4 10a15.3 15.3 0 0 1-4-10a15.3 15.3 0 0 1 4-10',
  search: 'M11 3a8 8 0 1 0 0 16a8 8 0 0 0 0-16M21 21l-4.35-4.35',
  close: 'M18 6L6 18M6 6l12 12',
  share: 'M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8M16 6l-4-4-4 4M12 2v13',
  right: 'M9 18l6-6-6-6',
  left: 'M15 18l-6-6 6-6',
  reply: 'M9 14L4 9l5-5M20 20v-7a4 4 0 0 0-4-4H4',
  eye: 'M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8zM12 9a3 3 0 1 0 0 6a3 3 0 0 0 0-6',
  check: 'M20 6L9 17l-5-5',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  flag: 'M4 22V4M4 4h13l-2 4 2 4H4',
  sun: 'M12 17a5 5 0 1 0 0-10a5 5 0 0 0 0 10M12 1v2M12 21v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M1 12h2M21 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4',
  chat: 'M21 11.5a8.4 8.4 0 0 1-.9 3.8a8.5 8.5 0 0 1-7.6 4.7a8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8a8.5 8.5 0 0 1 4.7-7.6a8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8z',
  send: 'M22 2L11 13M22 2l-7 20-4-9-9-4z',
  down: 'M6 9l6 6 6-6',
  edit: 'M12 20h9M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4z',
  feel: 'M12 22a10 10 0 1 0 0-20a10 10 0 0 0 0 20M8 14s1.5 2.2 4 2.2 4-2.2 4-2.2M9 9.5h.01M15 9.5h.01',
  phone: 'M7 2h10a2 2 0 0 1 2 2v16a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2zM11 18h2',
  download: 'M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3',
  repost: 'M17 1l4 4-4 4M3 11V9a4 4 0 0 1 4-4h14M7 23l-4-4 4-4M21 13v2a4 4 0 0 1-4 4H3',
  bell: 'M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9M13.73 21a2 2 0 0 1-3.46 0',
  'bell-off': 'M8.7 3A6 6 0 0 1 18 8a21.3 21.3 0 0 0 .6 5M17 17H3s3-2 3-9a4.67 4.67 0 0 1 .3-1.7M13.73 21a2 2 0 0 1-3.46 0M2 2l20 20',
  moon: 'M12 3a6 6 0 0 0 9 9a9 9 0 1 1-9-9z',
  window: 'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2zM3 9h18M7 6h.01M10.5 6h.01',
  expand: 'M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3',
  shrink: 'M8 3v3a2 2 0 0 1-2 2H3M21 8h-3a2 2 0 0 1-2-2V3M3 16h3a2 2 0 0 1 2 2v3M16 21v-3a2 2 0 0 1 2-2h3',
  external: 'M15 3h6v6M10 14L21 3M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6',
  group: 'M12 3a3 3 0 1 0 0 6a3 3 0 0 0 0-6M5 14a3 3 0 1 0 0 6a3 3 0 0 0 0-6M19 14a3 3 0 1 0 0 6a3 3 0 0 0 0-6M9.5 8.5L6.5 14M14.5 8.5l3 5.5M8 17h8',
  file: 'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6',
  play: 'M6 4l13 8-13 8z',
  at: 'M16 12a4 4 0 1 0-8 0a4 4 0 0 0 8 0zM16 8v5a3 3 0 0 0 6 0v-1a10 10 0 1 0-3.92 7.94',
  square: 'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2zM12 8v8M8 12h8',
};
// Which phone this is, and whether the page already runs as the installed app: the Android app
// opens the site with an android-app:// referrer, and both it and an iPhone home-screen icon
// open it in standalone mode. The referrer is only there on the first page, so it is remembered.
const PHONE = /Android/i.test(navigator.userAgent) ? 'android'
  : /iPhone|iPad|iPod/i.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1) ? 'ios' : null;
// Other apps open links with a referrer of their own (Gmail does), so only ours counts.
const APP_PACKAGE = 'il.pardes.freenetwork';
// What brought the page here, when it was another app: its package name. For the journal.
const OPENED_FROM = document.referrer.startsWith('android-app://') ? document.referrer.slice(14).split('/')[0] : null;
const STANDALONE = matchMedia('(display-mode: standalone)').matches || navigator.standalone === true;
const INSTALLED = (() => {
  try {
    if (OPENED_FROM === APP_PACKAGE) sessionStorage.setItem('installed', '1');
    if (sessionStorage.getItem('installed')) return true;
  } catch {}
  return STANDALONE;
})();
const APP_HINT_KEY = 'app-hint-hidden';
const APK = '/downloads/free-network.apk';
// The version of the Android app that is offered for download (android/app/build.gradle.kts).
const APP_VERSION = '1.1';
let me = null;
// Whether anyone may open an account by themselves, and whether a login link can be mailed.
let openSignup = false;
let emailLogin = false;
let googleLogin = false;
// The public key that pushes are signed with, or null when this network sends none.
let pushKey = null;
const GOOGLE_MESSAGES = {
  linked: 'חשבון הגוגל חובר. מעכשיו אפשר להיכנס איתו מכל מכשיר.',
  mail: 'ה-Gmail חובר. מעכשיו ההזמנות נשלחות ישר מהכתובת שלך.',
  'mail-refused': 'גוגל לא נתן רשות לשלוח, אז שום דבר לא חובר. בחיבור צריך לסמן את ההרשאה "שליחת אימייל בשמך".',
  login: null,
  joined: null,
  unknown: 'חשבון הגוגל הזה לא מוכר כאן, וההרשמה סגורה כרגע. נכנסים עם חשבון Google של הכתובת שאליה נשלחה ההזמנה, או עם הקישור האישי שבמייל.',
  taken: 'חשבון הגוגל הזה כבר מחובר למשתמש אחר.',
  'address-taken': 'הכתובת הזאת כבר שייכת לחשבון ברשת, שמחובר לחשבון Google אחר. אפשר להיכנס אליו בקישור למייל ממסך הכניסה.',
  failed: 'הכניסה עם גוגל לא הצליחה, נסו שוב.',
  blocked: 'החשבון הזה נחסם. אפשר לכתוב למי שמנהל את הרשת.',
  'too-many': 'נפתחו היום יותר מדי חשבונות מהחיבור הזה לאינטרנט. נסו שוב מחר.',
  quiet: null,
};
// In the installed app, a phone that is signed in to Google lets its member in by itself. It is
// tried once per opening of the app, and not again after logging out, until the next login.
const QUIET_TRIED = 'google-quiet-tried';
const LOGGED_OUT = 'logged-out';

function quietGoogle() {
  try {
    if (!INSTALLED || !googleLogin || sessionStorage.getItem(QUIET_TRIED) || localStorage.getItem(LOGGED_OUT)) return false;
    sessionStorage.setItem(QUIET_TRIED, '1');
  } catch {
    return false;
  }
  location.replace('/api/auth/google?quiet=1');
  return true;
}
const scrollByPath = new Map();
history.scrollRestoration = 'manual';
let movedInside = false;
let shownPath = null;
let seenUpTo;
// What the page on screen has to stop when the reader moves on, like asking for new messages.
let leavePage = null;
// Pages arrive at different speeds, and the reader may move on before one does. Every page takes
// a painter as it starts, and what it draws is dropped once a newer page has been asked for.
let routeTurn = 0;
const TITLE = document.title;
// There is no live connection, so the counts on the menu are asked for again this often.
const PULSE_MS = 30000;
// Someone who has just joined sees the welcome page once, until they press on into the network.
const WELCOME_KEY = 'welcome';

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

// Sends browser-side failures to the server log, so they can be read without asking the user.
// The address hash is left out because a login link keeps its token there.
function report(message, stack) {
  if (reports >= MAX_REPORTS) return;
  reports++;
  fetch('/api/client-log', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: String(message), stack, path: location.pathname }),
    keepalive: true,
  }).catch(() => {});
}

// Tells the journal that the network was opened here and how, so that a question like "the app
// did not know me" has an answer. No words of anyone, and the numbers in the path are dropped.
function reportOpen(note, device) {
  const words = {
    mode: INSTALLED ? (PHONE === 'ios' ? 'home-screen' : 'app') : 'browser',
    display: STANDALONE ? 'standalone' : 'tab',
    from: OPENED_FROM,
    path: location.pathname.replace(/\d+/g, 'N'),
    app: APP_VERSION,
    note,
    device,
  };
  fetch('/api/journal', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(words), keepalive: true }).catch(() => {});
}

window.addEventListener('error', (e) => report(e.message, e.error?.stack));
window.addEventListener('unhandledrejection', (e) => report(e.reason?.message ?? e.reason, e.reason?.stack));

async function api(path, { method = 'GET', body } = {}) {
  const isFile = body instanceof Blob;
  let response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body ? { 'Content-Type': isFile ? body.type : 'application/json' } : {},
      body: isFile ? body : body ? JSON.stringify(body) : undefined,
    });
  } catch (err) {
    report(`${method} ${path}: ${err.message}`);
    throw new Error('אין חיבור לשרת, נסו שוב');
  }
  const data = await response.json().catch(() => ({}));
  if (response.ok) return data;
  if (response.status < 500) throw new Error(data.error ?? 'הבקשה נדחתה');

  const code = data.requestId ?? response.headers.get('X-Request-Id');
  if (!data.requestId) report(`${method} ${path}: ${response.status} without a server log`);
  throw new Error(`${data.error ?? 'משהו השתבש, נסו שוב'}${code ? ` (קוד ${code})` : ''}`);
}

async function go(path) {
  movedInside = true;
  scrollByPath.set(location.pathname, scrollY);
  history.pushState(null, '', path);
  await route();
  // A link to one comment has already scrolled to it.
  if (!new URLSearchParams(location.search).has('c')) scrollTo(0, 0);
}

function link(path, ...content) {
  return el('a', { href: path, onclick: (e) => { e.preventDefault(); go(path); } }, ...content);
}

// On a phone this opens the share sheet, so a link goes straight to WhatsApp.
async function shareLink(url, button) {
  if (navigator.share) {
    try {
      await navigator.share({ url });
    } catch {
      // The reader closed the share sheet.
    }
    return;
  }
  await navigator.clipboard.writeText(url);
  const label = button.querySelector('.label') ?? button;
  const before = label.textContent;
  label.textContent = 'הקישור הועתק';
  setTimeout(() => { label.textContent = before; }, 2000);
}

// A question or a message in the page's own style, in place of the browser's grey box.
function dialogBox(message, { confirmLabel = 'אישור', cancelLabel = 'ביטול', danger = false } = {}) {
  return new Promise((resolve) => {
    const box = el('dialog', { className: 'dialog' });
    const close = (answer) => {
      box.close();
      box.remove();
      resolve(answer);
    };
    box.append(el('div', { className: 'dialog-body' },
      el('p', { dir: 'auto' }, message),
      el('div', { className: 'dialog-actions' },
        el('button', { className: danger ? 'danger-fill' : '', type: 'button', onclick: () => close(true) }, confirmLabel),
        cancelLabel ? el('button', { className: 'ghost', type: 'button', onclick: () => close(false) }, cancelLabel) : null)));
    box.addEventListener('cancel', (e) => {
      e.preventDefault();
      close(false);
    });
    box.addEventListener('click', (e) => {
      if (e.target === box) close(false);
    });
    document.body.append(box);
    box.showModal();
  });
}

const ask = (message, confirmLabel, danger = true) => dialogBox(message, { confirmLabel, danger });
const tell = (message) => dialogBox(message, { confirmLabel: 'הבנתי', cancelLabel: null });

// A short line at the bottom of the screen that leaves by itself, with something to do about it.
function toast(message, ...actions) {
  document.querySelector('.toast')?.remove();
  const box = el('div', { className: 'toast', role: 'status' }, el('span', {}, message), ...actions);
  let timer;
  const wait = () => { timer = setTimeout(() => box.remove(), 7000); };
  box.addEventListener('pointerenter', () => clearTimeout(timer));
  box.addEventListener('pointerleave', wait);
  document.body.append(box);
  wait();
  return box;
}

// Pictures open over the page, so reading a post never throws the reader into another tab.
function lightbox(ids, start) {
  let at = start;
  const picture = el('img', { alt: 'תמונה', draggable: false });
  const counter = el('span', { className: 'lightbox-count' });
  const box = el('dialog', { className: 'lightbox' });
  // The picture starts fitted to the screen (zoom 1) and can be enlarged until every one of
  // its own dots is a square this many screen dots wide. (tx, ty) is how far it was moved.
  const DOT_AT_MOST = 40;
  let zoom = 1;
  let tx = 0;
  let ty = 0;
  const most = () => Math.max(4, DOT_AT_MOST * (picture.naturalWidth || 1) / (picture.offsetWidth || 1));
  const level = el('button', { className: 'lightbox-level', type: 'button', title: 'גודל אמיתי, או חזרה לתמונה שלמה' });

  function draw(smooth) {
    zoom = Math.min(most(), Math.max(1, zoom));
    // The picture never leaves the screen: it moves only as far as it is larger than it.
    const freeX = Math.max(0, (picture.offsetWidth * zoom - box.clientWidth) / 2);
    const freeY = Math.max(0, (picture.offsetHeight * zoom - box.clientHeight) / 2);
    tx = Math.min(freeX, Math.max(-freeX, tx));
    ty = Math.min(freeY, Math.max(-freeY, ty));
    const real = zoom * picture.offsetWidth / (picture.naturalWidth || picture.offsetWidth || 1);
    picture.style.transition = smooth ? 'transform 0.16s ease' : 'none';
    picture.style.transform = `translate(${tx}px, ${ty}px) scale(${zoom})`;
    // Far in, the dots of the picture are shown as they are, sharp squares, and not smeared.
    picture.classList.toggle('dots', real >= 3);
    box.classList.toggle('zoomed', zoom > 1.001);
    level.textContent = `${Math.round(real * 100)}%`;
  }

  // Enlarges or shrinks around a point of the screen, so what is under the finger stays there.
  function zoomAt(factor, x, y, smooth = false) {
    const frame = box.getBoundingClientRect();
    const px = x - (frame.left + frame.width / 2);
    const py = y - (frame.top + frame.height / 2);
    const next = Math.min(most(), Math.max(1, zoom * factor));
    tx = px - (px - tx) * (next / zoom);
    ty = py - (py - ty) * (next / zoom);
    zoom = next;
    draw(smooth);
  }
  const middle = () => {
    const frame = box.getBoundingClientRect();
    return [frame.left + frame.width / 2, frame.top + frame.height / 2];
  };
  const whole = (smooth = true) => {
    zoom = 1;
    tx = 0;
    ty = 0;
    draw(smooth);
  };
  // The size at which one dot of the picture is one dot of the screen, or three times the
  // fitted size when the picture is small anyway.
  const realSize = () => Math.max(3, (picture.naturalWidth || 1) / (picture.offsetWidth || 1));
  const toggle = (x, y) => (zoom > 1.001 ? whole() : zoomAt(realSize(), x, y, true));

  const show = (step) => {
    at = (at + step + ids.length) % ids.length;
    picture.src = `/api/images/${ids[at]}`;
    counter.textContent = ids.length > 1 ? `${at + 1} מתוך ${ids.length}` : '';
    whole(false);
  };
  picture.addEventListener('load', () => whole(false));
  const press = (work) => (e) => {
    e.stopPropagation();
    work();
  };
  const arrow = (step, side, label) => el('button', { className: `lightbox-arrow ${side}`, type: 'button', ariaLabel: label, onclick: press(() => show(step)) }, icon(side));
  level.addEventListener('click', press(() => toggle(...middle())));
  box.append(picture,
    el('button', { className: 'lightbox-close', type: 'button', ariaLabel: 'סגירה', onclick: press(() => box.close()) }, icon('close')),
    counter,
    el('div', { className: 'lightbox-zoom' },
      el('button', { type: 'button', ariaLabel: 'הקטנה', title: 'הקטנה', onclick: press(() => zoomAt(1 / 1.6, ...middle(), true)) }, icon('minus')),
      level,
      el('button', { type: 'button', ariaLabel: 'הגדלה', title: 'הגדלה', onclick: press(() => zoomAt(1.6, ...middle(), true)) }, icon('plus'))));
  // The page reads right to left, so the next picture waits on the left.
  if (ids.length > 1) box.append(arrow(-1, 'right', 'התמונה הקודמת'), arrow(1, 'left', 'התמונה הבאה'));

  // A wheel, or two fingers on a trackpad, enlarges around the pointer.
  box.addEventListener('wheel', (e) => {
    e.preventDefault();
    const turned = e.deltaY * (e.deltaMode === 1 ? 33 : 1);
    zoomAt(Math.exp(-turned * (e.ctrlKey ? 0.012 : 0.0022)), e.clientX, e.clientY);
  }, { passive: false });

  // Fingers and the mouse: one moves the enlarged picture, two pinch it, a double tap jumps to
  // the real size and back, a sideways swipe over a whole picture turns to the next one, and a
  // tap on the dark around the picture closes.
  const down = new Map();
  let moved = 0;
  let pinched = false;
  let lastTap = null;
  const gap = () => {
    const [a, b] = [...down.values()];
    return { far: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  };
  box.addEventListener('pointerdown', (e) => {
    if (e.target.closest('button') || (e.pointerType === 'mouse' && e.button !== 0)) return;
    if (!down.size) {
      moved = 0;
      pinched = false;
    }
    down.set(e.pointerId, { x: e.clientX, y: e.clientY, startX: e.clientX, onPicture: e.target === picture });
    box.setPointerCapture(e.pointerId);
    if (down.size === 2) pinched = true;
  });
  box.addEventListener('pointermove', (e) => {
    const finger = down.get(e.pointerId);
    if (!finger) return;
    const before = down.size === 2 ? gap() : null;
    const dx = e.clientX - finger.x;
    const dy = e.clientY - finger.y;
    finger.x = e.clientX;
    finger.y = e.clientY;
    moved += Math.abs(dx) + Math.abs(dy);
    if (before) {
      const now = gap();
      tx += now.x - before.x;
      ty += now.y - before.y;
      zoomAt(now.far / (before.far || 1), now.x, now.y);
    } else if (down.size === 1 && zoom > 1.001) {
      tx += dx;
      ty += dy;
      draw(false);
    }
  });
  const lift = (e) => {
    const finger = down.get(e.pointerId);
    if (!finger) return;
    down.delete(e.pointerId);
    if (down.size || e.type === 'pointercancel') return;
    const across = e.clientX - finger.startX;
    if (pinched) return;
    if (moved > 8) {
      if (zoom <= 1.001 && ids.length > 1 && e.pointerType !== 'mouse' && Math.abs(across) > 40) show(across > 0 ? 1 : -1);
      return;
    }
    if (!finger.onPicture) return box.close();
    const now = Date.now();
    if (lastTap && now - lastTap.at < 320 && Math.hypot(e.clientX - lastTap.x, e.clientY - lastTap.y) < 30) {
      lastTap = null;
      toggle(e.clientX, e.clientY);
    } else {
      lastTap = { at: now, x: e.clientX, y: e.clientY };
    }
  };
  box.addEventListener('pointerup', lift);
  box.addEventListener('pointercancel', lift);

  box.addEventListener('keydown', (e) => {
    const far = zoom > 1.001;
    const step = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (step && far) {
      // An enlarged picture is moved by the arrows. A whole one is turned to the next.
      tx += step[0] * 120;
      ty += step[1] * 120;
      draw(true);
    } else if (e.key === 'ArrowLeft') show(1);
    else if (e.key === 'ArrowRight') show(-1);
    else if (e.key === '+' || e.key === '=') zoomAt(1.6, ...middle(), true);
    else if (e.key === '-') zoomAt(1 / 1.6, ...middle(), true);
    else if (e.key === '0') whole();
    else return;
    e.preventDefault();
  });
  const fit = () => draw(false);
  window.addEventListener('resize', fit);
  box.addEventListener('close', () => {
    window.removeEventListener('resize', fit);
    box.remove();
  });
  show(0);
  document.body.append(box);
  box.showModal();
}

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', ICONS[name]);
  svg.append(path);
  return svg;
}

function labelled(name, text) {
  return el('span', { className: 'with-icon' }, icon(name), el('span', { className: 'label' }, text));
}

// A link is shown the way a person would read it: no protocol, Hebrew letters instead of %D7 codes.
function linkText(url) {
  let text = url.replace(/^https?:\/\/(www\.)?/, '').replace(/\/$/, '');
  try {
    text = decodeURI(text);
  } catch {
    // Not valid encoding, so it stays as written.
  }
  return text.length > 64 ? `${text.slice(0, 61)}…` : text;
}

// Text is added as text nodes only, so user content can never become HTML.
// Links are clickable for everyone, in posts and in comments alike.
// A friend who was tagged ("@name") becomes a link to their page. The tags come in the order
// they stand in the words, each with the name as it was written.
function richText(text, mentions = []) {
  const node = el('p', { className: 'text', dir: 'auto' });
  const plain = (part) => {
    let last = 0;
    for (const match of part.matchAll(/https?:\/\/[^\s<>"]+/g)) {
      const url = match[0].replace(/[.,;:!?'"”׳״)\]]+$/, '');
      node.append(part.slice(last, match.index));
      node.append(el('a', { className: 'url', href: url, title: url, dir: 'ltr', target: '_blank', rel: 'noopener nofollow ugc' }, linkText(url)));
      last = match.index + url.length;
    }
    node.append(part.slice(last));
  };
  const left = [...mentions];
  let from = 0;
  while (left.length) {
    // The tag that stands first in what is left of the words, and the longer name if two start there.
    let first = null;
    for (const tag of left) {
      const at = text.indexOf(`@${tag.name}`, from);
      if (at !== -1 && (!first || at < first.at || (at === first.at && tag.name.length > first.tag.name.length))) first = { at, tag };
    }
    if (!first) break;
    plain(text.slice(from, first.at));
    const tagged = link(`/u/${first.tag.id}`, `@${first.tag.name}`);
    tagged.className = 'mention';
    node.append(tagged);
    from = first.at + first.tag.name.length + 1;
    left.splice(left.indexOf(first.tag), 1);
  }
  plain(text.slice(from));
  return node;
}

// The friends that can be tagged, asked for when "@" is first typed and kept for a minute.
// Whether this key press publishes what is being written. Ctrl+Enter always does. Plain Enter
// does when the member chose so in their preferences, and then Shift+Enter breaks the line. On a
// phone there is no Shift beside the Enter, so there Enter always breaks the line.
const COARSE = matchMedia('(pointer: coarse)').matches;
const enterPublishes = () => !COARSE && !!me?.prefs?.enterPosts;
function publishKey(e) {
  if (e.key !== 'Enter' || e.isComposing) return false;
  if (!e.ctrlKey && !e.metaKey && (e.shiftKey || !enterPublishes())) return false;
  e.preventDefault();
  return true;
}
const publishHint = () => (enterPublishes() ? 'Enter שולח. שורה חדשה: Shift+Enter. אפשר לשנות בהעדפות' : 'אפשר גם Ctrl+Enter. אפשר לשנות בהעדפות');

let friendsKept = null;
function friendsToTag() {
  if (!friendsKept || Date.now() - friendsKept.at > 60000) {
    friendsKept = { at: Date.now(), list: api('/friends').then(({ friends }) => friends).catch(() => []) };
  }
  return friendsKept.list;
}

// A name made plain for matching: lower case, and Hebrew final letters as their usual forms, so
// that what is half typed still matches.
const FINALS = { 'ך': 'כ', 'ם': 'מ', 'ן': 'נ', 'ף': 'פ', 'ץ': 'צ' };
const plainName = (name) => name.toLowerCase().replace(/[ךםןףץ]/g, (letter) => FINALS[letter]);

// Tagging a friend while writing: "@" opens the list of friends, letters narrow it, and a choice
// writes the name in. Returns the box wrapped with its list, and the friends whose tag still
// stands in the words. `tagged` are the tags the words already hold, when they are being edited.
let tagLists = 0;
function tagging(box, tagged = []) {
  const picked = new Map(tagged.map((tag) => [tag.id, tag.name]));
  const list = el('ul', { className: 'suggestions tag-list', id: `tag-list-${++tagLists}`, role: 'listbox', ariaLabel: 'חברים לתיוג', hidden: true });
  const wrap = el('div', { className: 'suggest-wrap tag-wrap' }, box, list);
  let friends = null;
  let shown = [];
  let active = 0;
  let turn = 0;
  box.setAttribute('aria-autocomplete', 'list');
  box.setAttribute('aria-controls', list.id);

  // What is being typed after the last "@" before the cursor, or null when no tag is being written.
  function typing() {
    const before = box.value.slice(0, box.selectionStart);
    const start = before.lastIndexOf('@');
    // An "@" in the middle of a word is an email address, not a tag.
    if (start === -1 || (start > 0 && !/[\s(\[{"'׳״،,.:;!?־-]/.test(before[start - 1]))) return null;
    const word = before.slice(start + 1);
    if (word.length > 40 || word.includes('\n')) return null;
    return { start, word };
  }

  function hide() {
    turn++;
    shown = [];
    list.hidden = true;
    list.replaceChildren();
    box.setAttribute('aria-expanded', 'false');
    box.removeAttribute('aria-activedescendant');
  }

  function mark() {
    [...list.children].forEach((row, index) => row.setAttribute('aria-selected', String(index === active)));
    box.setAttribute('aria-activedescendant', `${list.id}-${active}`);
    list.children[active]?.scrollIntoView({ block: 'nearest' });
  }

  function pick(friend) {
    const now = typing();
    if (!now) return hide();
    const end = box.selectionStart;
    const name = `@${friend.name} `;
    box.value = `${box.value.slice(0, now.start)}${name}${box.value.slice(end).replace(/^ /, '')}`;
    const caret = now.start + name.length;
    box.setSelectionRange(caret, caret);
    picked.set(friend.id, friend.name);
    hide();
    box.focus();
  }

  async function suggest() {
    const now = typing();
    if (!now) return hide();
    const mine = ++turn;
    friends ??= await friendsToTag();
    if (mine !== turn) return;
    const word = now.word.toLowerCase();
    // A whole name that is already written is a finished tag, and the words go on after it.
    if (friends.some((friend) => word.startsWith(`${friend.name.toLowerCase()} `) || word === friend.name.toLowerCase())) return hide();
    const asked = plainName(word.trim());
    // The name as written, and then its spellings in other languages ("@שרי" finds Sarig Sela).
    // A spelling that found the friend is shown under the name; the name itself is what is written.
    const starts = [];
    const holds = [];
    const via = new Map();
    for (const friend of friends) {
      const spellings = [friend.name, ...(friend.alts ?? [])];
      const start = spellings.find((spelling) => {
        const name = plainName(spelling);
        return name.startsWith(asked) || name.split(/\s+/).some((part) => part.startsWith(asked));
      });
      const hold = start ?? (asked.length > 1 ? spellings.find((spelling) => plainName(spelling).includes(asked)) : undefined);
      if (start !== undefined) starts.push(friend);
      else if (hold !== undefined) holds.push(friend);
      const found = start ?? hold;
      if (asked && found !== undefined && found !== friend.name) via.set(friend.id, found);
    }
    shown = [...starts, ...holds].slice(0, 8);
    if (!shown.length) return hide();
    active = 0;
    list.replaceChildren(...shown.map((friend, index) => el('li', {
      id: `${list.id}-${index}`,
      role: 'option',
      onpointerdown: (e) => e.preventDefault(),
      onclick: () => pick(friend),
    }, avatar(friend, { small: true }), el('span', { className: 'suggest-name', dir: 'auto' }, friend.name,
      via.has(friend.id) ? el('small', { className: 'suggest-alt', dir: 'auto' }, via.get(friend.id)) : null))));
    list.hidden = false;
    box.setAttribute('aria-expanded', 'true');
    mark();
  }

  box.addEventListener('input', suggest);
  box.addEventListener('click', suggest);
  box.addEventListener('blur', hide);
  // Before the keys of the box itself, so that Enter chooses a friend and Escape closes only the list.
  box.addEventListener('keydown', (e) => {
    if (!shown.length) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      active = (active + (e.key === 'ArrowDown' ? 1 : shown.length - 1)) % shown.length;
      mark();
    } else if ((e.key === 'Enter' && !e.ctrlKey && !e.metaKey) || e.key === 'Tab') {
      pick(shown[active]);
    } else if (e.key === 'Escape') {
      hide();
    } else {
      return;
    }
    e.preventDefault();
    e.stopImmediatePropagation();
  }, true);

  return {
    wrap,
    // Starts a tag at the cursor, for whoever does not know the "@".
    start: () => {
      const at = box.selectionStart;
      const gap = at > 0 && !/\s/.test(box.value[at - 1]) ? ' ' : '';
      box.setRangeText(`${gap}@`, at, box.selectionEnd, 'end');
      box.focus();
      suggest();
    },
    ids: () => [...picked].filter(([, name]) => box.value.includes(`@${name}`))
      .sort((a, b) => box.value.indexOf(`@${a[1]}`) - box.value.indexOf(`@${b[1]}`)).map(([id]) => id),
  };
}

// The picture and title come through our server. Nothing reaches Google until the reader clicks.
function video(id) {
  const title = el('span', { className: 'video-title', dir: 'auto' }, 'סרטון מיוטיוב, לחצו לטעינה');
  const picture = el('img', {
    className: 'video-picture',
    src: `/api/youtube/${id}/thumb`,
    alt: '',
    loading: 'lazy',
    onerror: () => picture.remove(),
  });
  const button = el('button', { className: 'video', type: 'button' }, picture, el('span', { className: 'play' }), title);
  api(`/youtube/${id}`).then((details) => {
    if (details.title) title.textContent = details.title;
  }).catch(() => {});
  button.addEventListener('click', () => {
    button.replaceWith(el('div', { className: 'video' }, el('iframe', {
      src: `https://www.youtube-nocookie.com/embed/${id}?autoplay=1`,
      title: 'סרטון מיוטיוב',
      allow: 'autoplay; encrypted-media; picture-in-picture; fullscreen',
      allowFullscreen: true,
      referrerPolicy: 'strict-origin-when-cross-origin',
    })));
  });
  return button;
}

// A small card under words that hold a link: the picture, title and a line of the page it leads
// to, as our server read them. Only the first link gets one, not a YouTube video (that has its
// own player) and not a link inside the network. Nothing shows until there is something to show.
const linkCards = new Map();
function firstLink(text) {
  for (const match of (text ?? '').matchAll(/https:\/\/[^\s<>"]+/g)) {
    const raw = match[0].replace(/[.,;:!?'"”׳״)\]]+$/, '');
    try {
      const url = new URL(raw);
      if (url.origin === location.origin) continue;
      if (/(^|\.)(youtube\.com|youtu\.be|youtube-nocookie\.com)$/.test(url.hostname)) continue;
      return url.href;
    } catch {
      // Not an address, keep looking.
    }
  }
  return null;
}

function linkCard(text) {
  const url = firstLink(text);
  if (!url || !me) return null;
  const host = new URL(url).hostname.replace(/^www\./, '');
  const card = el('a', { className: 'link-card', href: url, target: '_blank', rel: 'noopener nofollow ugc', hidden: true });
  if (!linkCards.has(url)) linkCards.set(url, api(`/link?url=${encodeURIComponent(url)}`).catch(() => null));
  linkCards.get(url).then((found) => {
    if (!found?.title && !found?.picture) return;
    const picture = found.picture ? el('span', { className: 'link-picture' },
      el('img', { src: found.picture, alt: '', loading: 'lazy', onerror: () => picture.remove() })) : null;
    card.replaceChildren(...[picture,
      el('span', { className: 'link-about' },
        el('strong', { className: 'link-title', dir: 'auto' }, found.title || host),
        found.text ? el('span', { className: 'link-text', dir: 'auto' }, found.text) : null,
        el('span', { className: 'link-host', dir: 'ltr' }, host))].filter(Boolean));
    card.hidden = false;
  });
  return card;
}

// A live page: a whole web page that runs inside the post. Until the reader asks for it, only its
// title and picture are shown, read by our server, so the site learns nothing of who looks. Once
// loaded it runs in a closed frame: from its own address, without the network's cookies, and
// unable to move this page anywhere else.
const PAGE_SANDBOX = 'allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox allow-modals allow-downloads allow-pointer-lock allow-presentation';

function livePage(page) {
  let address;
  try {
    address = new URL(page.url);
  } catch {
    return null;
  }
  const host = address.hostname.replace(/^www\./, '');
  const outside = () => el('a', { className: 'page-out', href: page.url, target: '_blank', rel: 'noopener nofollow ugc', title: 'פתיחת הדף בחלון נפרד' },
    icon('external'), el('span', { className: 'label' }, 'בחלון נפרד'));
  const runs = page.framable && address.origin !== location.origin;
  const box = el('div', { className: 'live-page' });
  const from = el('span', { className: 'page-from', dir: 'ltr' }, host);

  function closed() {
    const picture = page.picture ? el('img', { className: 'page-picture', src: page.picture, alt: '', loading: 'lazy', onerror: () => picture.remove() }) : null;
    const start = runs ? el('button', { className: 'page-start', type: 'button', onclick: open }, icon('window'), 'הפעלת הדף') : null;
    box.classList.remove('running', 'full');
    box.replaceChildren(...[picture].filter(Boolean),
      el('div', { className: 'page-about' },
        el('span', { className: 'page-kind' }, icon('window'), 'דף חי', from),
        el('strong', { className: 'page-title', dir: 'auto' }, page.title || host),
        page.text ? el('span', { className: 'page-text', dir: 'auto' }, page.text) : null,
        runs ? null : el('span', { className: 'page-text' }, 'האתר הזה לא מרשה להציג אותו בתוך דף אחר, אז הוא נפתח בחלון נפרד.'),
        el('div', { className: 'page-buttons' }, start, outside())));
    if (picture && runs) picture.addEventListener('click', open);
  }

  function full(on) {
    if (on) document.addEventListener('keydown', escape);
    else document.removeEventListener('keydown', escape);
    box.classList.toggle('full', on);
    document.documentElement.classList.toggle('page-full', on);
    size.replaceChildren(icon(on ? 'shrink' : 'expand'));
    size.title = on ? 'יציאה ממסך מלא' : 'מסך מלא';
    size.ariaLabel = size.title;
  }
  const size = el('button', { className: 'icon-button', type: 'button', onclick: () => full(!box.classList.contains('full')) });
  const escape = (e) => e.key === 'Escape' && box.classList.contains('full') && full(false);

  function open() {
    box.classList.add('running');
    full(false);
    box.replaceChildren(
      el('div', { className: 'page-bar' },
        el('span', { className: 'page-kind' }, icon('window'), el('span', { className: 'page-name', dir: 'auto' }, page.title || host)),
        size, outside(),
        el('button', {
          className: 'icon-button',
          type: 'button',
          title: 'עצירת הדף',
          ariaLabel: 'עצירת הדף',
          onclick: () => {
            full(false);
            closed();
          },
        }, icon('close'))),
      el('iframe', {
        src: page.url,
        title: page.title || host,
        sandbox: PAGE_SANDBOX,
        allow: 'fullscreen; autoplay; clipboard-write; encrypted-media; picture-in-picture',
        allowFullscreen: true,
        referrerPolicy: 'no-referrer',
      }));
  }
  closed();
  return box;
}

// The live page chosen in the composer or while editing: an address, opened by a button.
function pageField(start, words) {
  const input = el('input', { type: 'url', dir: 'ltr', inputMode: 'url', placeholder: 'https://', maxLength: 1000, ariaLabel: 'כתובת הדף שירוץ בתוך הפוסט' });
  const field = el('div', { className: 'page-field', hidden: !start },
    el('label', {}, icon('window'), el('span', {}, 'דף חי בתוך הפוסט'), input,
      el('button', {
        className: 'icon-button',
        type: 'button',
        title: 'בלי דף חי',
        ariaLabel: 'בלי דף חי',
        onclick: () => {
          input.value = '';
          field.hidden = true;
          button.hidden = false;
        },
      }, icon('close'))),
    el('p', { className: 'note' }, 'הדף ירוץ בתוך הפוסט עם כל מה שהוא יודע לעשות. הקוראים יראו קודם את הכותרת והתמונה שלו, והוא ייטען רק כשילחצו.'));
  input.value = start ?? '';
  const button = el('button', {
    className: 'plain',
    type: 'button',
    title: 'לשבץ בפוסט דף אינטרנט שעובד',
    hidden: !!start,
    onclick: () => {
      field.hidden = false;
      button.hidden = true;
      // A link already in the text is most likely the page meant.
      if (!input.value) {
        const found = words().match(/https:\/\/[^\s<>"]+/g)?.find((url) => !/youtu\.?be/.test(url));
        if (found) input.value = found.replace(/[.,;:!?'"”׳״)\]]+$/, '');
      }
      input.focus();
    },
  }, labelled('window', 'דף חי'));
  return { button, field, value: () => (field.hidden ? '' : input.value.trim()), changed: () => (field.hidden ? '' : input.value.trim()) !== (start ?? '') };
}

// Shrinks the photo and re-encodes it, which also drops the GPS location the phone stored in it.
async function prepareImage(file) {
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = el('canvas', { width: Math.round(bitmap.width * scale), height: Math.round(bitmap.height * scale) });
  const context = canvas.getContext('2d');
  context.fillStyle = '#fff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.8));
}

function gallery(ids) {
  return el('div', { className: `gallery n${ids.length}` }, ...ids.map((id, index) => el('a', {
    href: `/api/images/${id}`,
    target: '_blank',
    onclick: (e) => {
      if (e.ctrlKey || e.metaKey || e.shiftKey) return;
      e.preventDefault();
      lightbox(ids, index);
    },
  }, el('img', { src: `/api/images/${id}`, alt: 'תמונה מהפוסט', loading: 'lazy' }))));
}

function svg(tag, attributes = {}, ...children) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

// Until a member picks a picture, theirs is drawn from their first name: the whole name when it
// is short, and broken into two rows when it is long. Tiny pictures keep only the first letter.
function nameArt(name) {
  const letters = [...(name.trim().split(/\s+/)[0] ?? '')].slice(0, 10);
  if (!letters.length) letters.push('?');
  const rows = letters.length <= 4 ? [letters] : [letters.slice(0, Math.ceil(letters.length / 2)), letters.slice(Math.ceil(letters.length / 2))];
  const widest = Math.max(...rows.map((row) => row.length));
  const size = Math.min(rows.length === 1 ? 52 : 34, 80 / (0.62 * widest));
  const line = (row, index) => svg('text', {
    x: 50,
    y: 50 + (index - (rows.length - 1) / 2) * size * 1.08,
    'font-size': size.toFixed(1),
    'text-anchor': 'middle',
    'dominant-baseline': 'central',
  }, row.join(''));
  return svg('svg', { viewBox: '0 0 100 100', class: 'name-art' },
    svg('g', { class: 'name-full' }, ...rows.map(line)),
    svg('text', { class: 'name-initial', x: 50, y: 50, 'font-size': 52, 'text-anchor': 'middle', 'dominant-baseline': 'central' }, letters[0]));
}

function avatar(user, { small = false, large = false } = {}) {
  const size = small ? ' small' : large ? ' large' : '';
  const content = user.avatar ? el('img', { src: `/api/images/${user.avatar}`, alt: '' }) : nameArt(user.name ?? '');
  return el('span', { className: `avatar c${(user.id - 1) % 6}${size}`, ariaHidden: 'true' }, content);
}

function googleButton(href, label) {
  return el('a', { className: 'google-button', href }, el('img', { src: '/google.svg', alt: '' }), label);
}

function profileLink(user, ...content) {
  return link(`/u/${user.id}`, ...content);
}

const relative = new Intl.RelativeTimeFormat('he', { numeric: 'auto' });
const format = (options) => new Intl.DateTimeFormat('he-IL', options);

function daysAgo(ms) {
  const midnight = (date) => new Date(date).setHours(0, 0, 0, 0);
  return Math.round((midnight(Date.now()) - midnight(ms)) / 86400000);
}

// Recent times read the way people say them. The exact date and hour are in the tooltip.
function when(ms) {
  const minutes = Math.floor((Date.now() - ms) / 60000);
  const days = daysAgo(ms);
  const hour = format({ timeStyle: 'short' }).format(ms);
  let text;
  if (minutes < 1) text = 'עכשיו';
  else if (minutes < 60) text = relative.format(-minutes, 'minute');
  else if (days === 0) text = relative.format(-Math.floor(minutes / 60), 'hour');
  else if (days === 1) text = `אתמול ב-${hour}`;
  else if (days < 7) text = `${format({ weekday: 'long' }).format(ms)} ב-${hour}`;
  else {
    const sameYear = new Date(ms).getFullYear() === new Date().getFullYear();
    text = `${format({ day: 'numeric', month: 'long', ...(sameYear ? {} : { year: 'numeric' }) }).format(ms)}, ${hour}`;
  }
  return el('time', { dateTime: new Date(ms).toISOString(), title: format({ dateStyle: 'full', timeStyle: 'short' }).format(ms) }, text);
}

function dayLabel(ms) {
  const days = daysAgo(ms);
  if (days === 0) return 'היום';
  if (days === 1) return 'אתמול';
  return format({ weekday: 'long', day: 'numeric', month: 'long' }).format(ms);
}

function audienceChip(audience) {
  const open = audience === 'public';
  return el('span', {
    className: `chip ${open ? 'public' : 'friends'}`,
    title: open ? 'כל מי שיש לו את הקישור יכול לקרוא' : 'רק החברים של הכותב רואים את הפוסט',
  }, icon(open ? 'globe' : 'users'), open ? 'ציבורי' : 'חברים');
}

// A post in a group says which, and leads there. Only the group's members read it.
function groupChip(group) {
  const chip = link(`/g/${group.id}`, icon('group'), group.name);
  chip.className = 'chip group';
  chip.title = 'פוסט בקבוצה: רק מי שבקבוצה רואה אותו';
  chip.dir = 'auto';
  return chip;
}

// Tells the reader that the words are not the first ones. The tooltip says when they changed.
function editedMark(ms) {
  if (!ms) return null;
  return el('span', { className: 'edited', title: `נערך ב-${format({ dateStyle: 'full', timeStyle: 'short' }).format(ms)}` }, 'נערך');
}

// Published words, opened for rewriting in the place where they are read.
function editBox(words, { label, save, close, page, mentions = [] }) {
  const text = el('textarea', {
    dir: 'auto',
    ariaLabel: label,
    onkeydown: (e) => {
      if (publishKey(e)) text.form.requestSubmit();
      if (e.key === 'Escape') close();
    },
  });
  text.value = words;
  keepWhole(text);
  const error = el('p', { className: 'error', hidden: true });
  const submit = el('button', { type: 'submit', title: publishHint() }, 'שמירה');
  // A post keeps its live page while it is edited, and may gain or lose one.
  const live = page === undefined ? null : pageField(page, () => text.value);
  const tags = tagging(text, mentions);
  const form = el('form', {
    className: 'edit-box',
    onsubmit: async (e) => {
      e.preventDefault();
      submit.disabled = true;
      error.hidden = true;
      try {
        await save(text.value, live && live.changed() ? live.value() : undefined, tags.ids());
      } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
        submit.disabled = false;
      }
    },
  }, tags.wrap, live?.field ?? null,
  el('div', { className: 'row' }, submit, el('button', { className: 'plain', type: 'button', onclick: close }, 'ביטול'), live?.button ?? null), error);
  form.open = () => {
    text.focus();
    text.setSelectionRange(text.value.length, text.value.length);
  };
  return form;
}

const feelingUi = () => ({ el, icon, api, tell, go, link });

const commentsLabel = (count) => (count === 1 ? 'תגובה אחת' : `${count} תגובות`);

// The post that a share quotes, framed inside it. Whoever may not read the original gets a line instead.
function quoted({ post, gone }) {
  if (!post) {
    return el('p', { className: 'quote missing' }, icon(gone ? 'trash' : 'users'),
      gone ? 'הפוסט המקורי נמחק.' : 'הפוסט המקורי פתוח רק לחברים של מי שכתב אותו.');
  }
  const url = `/p/${post.id}`;
  return el('blockquote', { className: 'quote' },
    el('div', { className: 'head' }, profileLink(post.author, avatar(post.author, { small: true })), el('div', { className: 'who' },
      profileLink(post.author, el('span', { className: 'author', dir: 'auto' }, post.author.name)),
      el('span', { className: 'meta' }, link(url, when(post.createdAt)), audienceChip(post.audience), editedMark(post.editedAt)))),
    post.body ? richText(post.body, post.mentions) : null,
    post.images.length ? gallery(post.images) : null,
    post.youtubeId ? video(post.youtubeId) : null,
    post.page ? livePage(post.page) : null,
    el('p', { className: 'quote-more' }, link(url, 'לפוסט המקורי', post.commentCount ? ` · ${commentsLabel(post.commentCount)}` : '')));
}

// A few words of one's own, above a post that was just shared.
function shareWords(shareId) {
  const box = el('dialog', { className: 'dialog' });
  const shut = () => {
    box.close();
    box.remove();
  };
  const form = editBox('', {
    label: 'כמה מילים משלך',
    close: shut,
    save: async (body, page, mentions) => {
      await api(`/posts/${shareId}`, { method: 'PUT', body: { body, mentions } });
      shut();
      toast('המילים שלך נוספו לשיתוף.', link(`/p/${shareId}`, 'לשיתוף'));
    },
  });
  box.append(el('div', { className: 'dialog-body' }, el('h2', {}, 'כמה מילים משלך'),
    el('p', { className: 'muted' }, 'הן יופיעו מעל הפוסט ששיתפת.'), form));
  box.addEventListener('cancel', (e) => {
    e.preventDefault();
    shut();
  });
  document.body.append(box);
  box.showModal();
  form.open();
}

// Everyone who shared a post, for whoever wrote it: who, when, and through whose share.
async function showSharers(postId) {
  const { shares } = await api(`/posts/${postId}/shares`);
  const box = el('dialog', { className: 'dialog sharers' });
  const shut = () => {
    box.close();
    box.remove();
  };
  box.append(el('div', { className: 'dialog-body' },
    el('h2', {}, 'מי שיתף את הפוסט'),
    el('ul', { className: 'sharers-list' }, ...shares.map((item) => el('li', {},
      profileLink(item.user, avatar(item.user, { small: true })),
      el('span', { className: 'who' },
        profileLink(item.user, el('span', { className: 'author', dir: 'auto' }, item.user.name)),
        el('span', { className: 'meta' }, when(item.at), item.via ? el('span', { dir: 'auto' }, `דרך השיתוף של ${item.via.name}`) : null)),
      item.postId ? link(`/p/${item.postId}`, 'לשיתוף') : null))),
    shares.length ? null : el('p', { className: 'muted' }, 'אף אחד לא משתף את הפוסט כרגע.'),
    el('div', { className: 'dialog-actions' }, el('button', { className: 'ghost', type: 'button', onclick: shut }, 'סגירה'))));
  box.addEventListener('click', (e) => (e.target === box || e.target.closest('a')) && shut());
  box.addEventListener('cancel', (e) => {
    e.preventDefault();
    shut();
  });
  document.body.append(box);
  box.showModal();
}

// Sharing a post: the button that publishes it again under the reader's name, and the line that
// says how many times it was shared. Whoever wrote the post opens from that line the list of
// who shared it. The same post can stand on the page several times, as itself and inside
// shares, so every change is shown on all of them.
function sharing(post, onGone) {
  const original = post.shared ? post.shared.post : post;
  if (!original) return {};
  let state = original.shares;
  const showAll = (shares) => document.querySelectorAll(`[data-share-of="${original.id}"]`).forEach((node) => node.show(shares));

  const note = post.shared ? null : el(original.mine ? 'button' : 'span', { className: `share-note${original.mine ? ' plain' : ''}` });
  if (note) {
    note.dataset.shareOf = original.id;
    note.show = (shares) => {
      note.hidden = !shares.count;
      note.replaceChildren(icon('repost'), shares.count === 1 ? 'שותף פעם אחת' : `שותף ${shares.count} פעמים`);
    };
    note.show(state);
    if (original.mine) {
      note.type = 'button';
      note.title = 'מי שיתף את הפוסט';
      note.addEventListener('click', () => showSharers(original.id).catch((err) => tell(err.message)));
    }
  }

  let button = null;
  if (me?.name && !original.mine) {
    button = el('button', {
      className: 'plain share-button',
      type: 'button',
      onclick: async () => {
        button.disabled = true;
        try {
          if (state.mine) {
            if (!await ask('להסיר את השיתוף? הוא יימחק מהקיר שלך, יחד עם מה שנכתב עליו.', 'הסרת השיתוף')) return;
            const gone = state.mine;
            await api(`/posts/${gone}`, { method: 'DELETE' });
            showAll({ count: Math.max(0, state.count - 1), mine: null });
            if (gone === post.id) onGone?.();
            else document.querySelector(`[data-post="${gone}"]`)?.remove();
          } else {
            const { id, shares } = await api(`/posts/${post.id}/share`, { method: 'POST' });
            showAll(shares);
            button.classList.add('bump');
            const added = toast('שיתפת עם החברים שלך.', el('button', {
              className: 'plain',
              type: 'button',
              onclick: () => {
                added.remove();
                shareWords(id);
              },
            }, 'להוסיף כמה מילים'));
          }
        } catch (err) {
          tell(err.message);
        } finally {
          button.disabled = false;
        }
      },
    });
    button.dataset.shareOf = original.id;
    button.show = (shares) => {
      state = shares;
      button.classList.toggle('chosen', !!shares.mine);
      button.title = shares.mine ? 'שיתפת את הפוסט. לחיצה מסירה את השיתוף'
        : 'הפוסט יופיע על הקיר שלך ואצל החברים שלך. מי שכתב אותו יראה ששיתפת';
      button.replaceChildren(labelled('repost', shares.mine ? 'שיתפת' : 'שיתוף'));
    };
    button.show(state);
    button.addEventListener('animationend', () => button.classList.remove('bump'));
  }
  return { button, note };
}

function postCard(post, options = {}) {
  const { onDeleted } = options;
  const url = `/p/${post.id}`;
  const count = !post.commentCount ? 'להגיב' : commentsLabel(post.commentCount);
  // What people felt about the post. Only members who chose a name can add a feeling of their own.
  const feel = feelings({ path: `/posts/${post.id}/reaction`, reactions: post.reactions, me: me?.name ? me : null, ui: feelingUi() });
  const share = post.group ? {} : sharing(post, onDeleted);
  const actions = el('div', { className: 'actions' }, me?.name ? feel.button : null, link(url, labelled('comment', count)), share.button ?? null);
  if (post.audience === 'public') {
    // Sending the address of a public post outside the network, to WhatsApp for example.
    const label = navigator.share ? 'שליחת קישור' : 'העתקת קישור';
    const copy = el('button', { className: 'plain send-link', type: 'button', title: label }, labelled(navigator.share ? 'share' : 'link', label));
    copy.addEventListener('click', () => shareLink(new URL(url, location.origin).href, copy));
    actions.append(copy);
  }
  const remove = !post.mine ? null : el('button', {
    className: 'icon-button danger',
    type: 'button',
    ariaLabel: 'מחיקת הפוסט',
    title: 'מחיקת הפוסט',
    onclick: async () => {
      if (!await ask('למחוק את הפוסט?', 'מחיקה')) return;
      try {
        await api(`/posts/${post.id}`, { method: 'DELETE' });
        onDeleted?.();
      } catch (err) {
        tell(err.message);
      }
    },
  }, icon('trash'));
  const words = post.body ? richText(post.body, post.mentions) : null;
  const head = el('div', { className: 'head' }, profileLink(post.author, avatar(post.author)), el('div', { className: 'who' },
    profileLink(post.author, el('span', { className: 'author', dir: 'auto' }, post.author.name)),
    el('span', { className: 'meta' },
      post.shared ? el('span', { className: 'shared-mark' }, icon('repost'), 'שיתוף') : null,
      link(url, when(post.createdAt)), post.group ? groupChip(post.group) : audienceChip(post.audience), editedMark(post.editedAt))));
  const card = el('article', { className: `card post${post.shared ? ' is-share' : ''}` },
    head,
    words,
    post.images.length ? gallery(post.images) : null,
    post.youtubeId ? video(post.youtubeId) : null,
    post.page ? livePage(post.page) : null,
    post.body && !post.youtubeId && !post.page && !post.images.length && !post.shared ? linkCard(post.body) : null,
    post.shared ? quoted(post.shared) : null,
    el('div', { className: 'post-echo' }, feel.summary, share.note ?? null),
    actions);
  card.dataset.post = post.id;
  if (post.mine) {
    let box = null;
    const close = () => {
      box?.remove();
      box = null;
      if (words) words.hidden = false;
    };
    const edit = el('button', {
      className: 'icon-button',
      type: 'button',
      ariaLabel: 'עריכת הפוסט',
      title: 'עריכת הפוסט',
      onclick: () => {
        if (!box) {
          box = editBox(post.body, {
            label: 'עריכת הפוסט',
            close,
            page: post.shared ? undefined : post.page?.url ?? '',
            mentions: post.mentions,
            save: async (body, page, mentions) => {
              const { post: saved } = await api(`/posts/${post.id}`, { method: 'PUT', body: { body, page, mentions } });
              card.replaceWith(postCard(saved, options));
            },
          });
          head.after(box);
          if (words) words.hidden = true;
        }
        box.open();
      },
    }, icon('edit'));
    head.append(el('span', { className: 'head-tools' }, edit, remove));
  }
  return card;
}

async function composer(onPosted, group = null) {
  // The audience starts from the one chosen for the last post, on any device. In a group, the
  // group is the audience.
  const { friends, last } = group ? { friends: 0, last: null } : await api('/audience');
  const text = el('textarea', {
    placeholder: group ? 'מה כותבים בקבוצה?' : 'מה חדש?',
    dir: 'auto',
    onfocus: () => text.closest('form').classList.add('open'),
    onkeydown: (e) => {
      if (publishKey(e)) text.closest('form').requestSubmit();
    },
  });
  keepWhole(text);
  const note = el('span', {});
  const error = el('p', { className: 'error', hidden: true });
  const radio = (value, label, picture, checked) => el('label', {},
    el('input', { type: 'radio', name: 'audience', value, checked, onchange: explain }), icon(picture), label);
  const choices = el('div', { className: 'audience', role: 'radiogroup', ariaLabel: 'מי יראה את הפוסט' },
    radio('friends', 'חברים', 'users', last !== 'public'), radio('public', 'ציבורי', 'globe', last === 'public'));

  function audience() {
    return choices.querySelector('input:checked').value;
  }

  function explain() {
    if (group) {
      note.textContent = `${group.members === 1 ? 'כרגע אין בקבוצה אף אחד מלבדך.' : `רק ${group.members} האנשים שבקבוצה יראו את זה.`} זה לא יופיע בפיד ולא בדף האישי.`;
      return;
    }
    const who = friends === 1 ? 'החבר היחיד שלך' : `${friends} החברים שלך`;
    const reach = friends ? `יופיע בפיד של ${who}, בלי סינון ובלי דירוג.` : 'עוד אין לך חברים, אז הפוסט יופיע רק אצלך.';
    note.textContent = audience() === 'public' ? `${reach} כל מי שיש לו את הקישור יוכל לקרוא אותו.` : reach;
  }
  explain();

  let photos = [];
  const previews = el('div', { className: 'previews' });
  const showPhotos = () => previews.replaceChildren(...photos.map((photo) => el('button', {
    className: 'preview',
    type: 'button',
    title: 'הסרת התמונה',
    onclick: () => {
      photos = photos.filter((other) => other !== photo);
      showPhotos();
    },
  }, el('img', { src: URL.createObjectURL(photo), alt: 'תמונה שנבחרה' }))));
  const picker = el('input', { type: 'file', accept: 'image/*', multiple: true, hidden: true });
  picker.addEventListener('change', async () => {
    error.hidden = true;
    try {
      for (const file of [...picker.files].slice(0, MAX_IMAGES - photos.length)) photos.push(await prepareImage(file));
      showPhotos();
    } catch {
      error.textContent = 'אי אפשר לקרוא את התמונה הזו';
      error.hidden = false;
    }
    picker.value = '';
  });
  const addPhoto = el('button', { className: 'plain', type: 'button', ariaLabel: 'הוספת תמונה', title: 'הוספת תמונה', onclick: () => picker.click() }, labelled('image', 'תמונה'));
  const live = pageField('', () => text.value);
  const tags = tagging(text);
  const addTag = el('button', { className: 'plain', type: 'button', ariaLabel: 'תיוג חבר', title: 'תיוג חבר. אפשר גם להקליד @ בתוך הטקסט', onclick: tags.start }, labelled('at', 'תיוג'));

  const submit = el('button', { type: 'submit', title: publishHint() }, 'פרסום');
  return el('form', {
    className: 'card composer',
    onsubmit: async (e) => {
      e.preventDefault();
      submit.disabled = true;
      submit.textContent = 'מפרסם…';
      error.hidden = true;
      try {
        const uploads = photos.map((photo) => api('/images', { method: 'POST', body: photo }));
        const images = (await Promise.all(uploads)).map((upload) => upload.id);
        await api('/posts', { method: 'POST', body: { body: text.value, ...(group ? { groupId: group.id } : { audience: audience() }), images, page: live.value(), mentions: tags.ids() } });
        onPosted();
      } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
        submit.disabled = false;
        submit.textContent = 'פרסום';
      }
    },
  }, el('div', { className: 'composer-top' }, avatar(me), tags.wrap),
  el('div', { className: 'composer-more' }, previews, picker, live.field,
    el('div', { className: 'composer-bar' }, group ? null : choices, addPhoto, live.button, addTag, submit),
    el('p', { className: 'reach' }, icon('eye'), note), error));
}

// Remembers, on this device only, the newest post already shown here.
function seenStore(value) {
  try {
    const key = `seen:${me.id}`;
    if (value) localStorage.setItem(key, value);
    return Number(localStorage.getItem(key)) || 0;
  } catch {
    return 0;
  }
}

async function globe() {
  const { friends } = await api('/globe');
  return friendsGlobe({ me, friends, ui: { el, icon, avatar, go, api, tell } });
}

async function globePage() {
  const paint = painter();
  paint(el('div', { className: 'card globe-page' },
    el('h1', {}, 'החברים שלי בעולם'),
    await globe()));
}

// Turns the globe to a place. Without a globe on the screen, its page opens first.
async function flyGlobe(spot) {
  const waits = !document.querySelector('.globe');
  if (waits) await go('/globe');
  setTimeout(() => document.querySelector('.globe')?.dispatchEvent(new CustomEvent('fly', { detail: spot })), waits ? 400 : 0);
}

function update({ all = false, top = false } = {}) {
  seenUpTo ??= seenStore();
  return updatePanel({ me, seen: seenUpTo, all, top, ui: { el, icon, avatar, link, api, when, tell, flyGlobe } });
}

function updatePage() {
  app.replaceChildren(el('div', { className: 'card update-page' }, update({ all: true })));
}

async function feedPage() {
  const paint = painter();
  const list = el('div', { className: 'feed' });
  const more = el('button', { className: 'ghost more', type: 'button', hidden: true }, 'פוסטים ישנים יותר');
  const end = el('div', { className: 'feed-end', hidden: true },
    el('img', { src: '/favicon.svg', alt: '' }),
    el('p', {}, 'הגעת לסוף. זה כל מה שנכתב, אין כאן גלילה אינסופית.'));
  seenUpTo ??= seenStore();
  let oldest = null;
  let lastDay = null;
  let fresh = 0;
  let marked = !seenUpTo;

  async function load() {
    const { posts, hasMore } = await api(`/feed${oldest ? `?before=${oldest}` : ''}`);
    if (!oldest && posts.length) seenStore(posts[0].id);
    for (const post of posts) {
      if (post.id > seenUpTo && !post.mine) fresh++;
      if (!marked && post.id <= seenUpTo) {
        marked = true;
        if (fresh) list.append(el('p', { className: 'seen-mark' }, el('span', {}, 'מכאן ומטה כבר ראית')));
      }
      const day = dayLabel(post.createdAt);
      if (day !== lastDay) list.append(el('h2', { className: 'day' }, el('span', {}, day)));
      lastDay = day;
      list.append(postCard(post, { onDeleted: route }));
    }
    if (posts.length) oldest = posts.at(-1).id;
    more.hidden = !hasMore;
    end.hidden = hasMore || !list.children.length;
    if (!list.children.length) {
      list.append(el('div', { className: 'card empty' },
        el('img', { src: '/favicon.svg', alt: '' }),
        el('h2', {}, 'שקט כאן בינתיים'),
        el('p', { className: 'muted' }, 'כתבו את הפוסט הראשון, או ', link('/friends', 'מצאו חברים'), ' מהשכונה.')));
    }
  }
  more.addEventListener('click', async () => {
    more.disabled = true;
    try {
      await load();
    } catch (err) {
      tell(err.message);
    }
    more.disabled = false;
  });
  await load();

  // Beside the feed: the update on the left, folded into a line per circle, and the globe on
  // the right. On a narrow screen the folded update sits above the posts instead.
  const side = SIDE_GLOBE.matches ? el('aside', { className: 'globe-side' }, await globe()) : null;
  const news = SIDE_UPDATE.matches
    ? el('aside', { className: 'card update-side' }, update())
    : el('aside', { className: 'card update-top' }, update({ top: true }));
  paint(...[
    side,
    news,
    quietNote({ me, ui: pushUi() }),
    appHint() ?? pushHint({ me, pushKey, ui: pushUi() }),
    await composer(route),
    el('p', { className: 'feed-rule' }, 'כל הפוסטים שלך ושל החברים שלך, מהחדש לישן. זה כל האלגוריתם.'),
    list,
    more,
    end].filter(Boolean));
}

function painter() {
  const turn = routeTurn;
  const paint = (...nodes) => {
    if (turn === routeTurn) app.replaceChildren(...nodes);
  };
  paint.stale = () => turn !== routeTurn;
  return paint;
}

// Back to where the reader came from, or to the given page when they arrived here directly.
function back(path) {
  if (movedInside) history.back();
  else go(path);
}

async function messagesPage(id) {
  const paint = painter();
  const page = await messenger({
    me,
    withId: id ? Number(id) : null,
    ui: { el, icon, avatar, link, api, ask, tell, toast, go, prefs: () => me?.prefs ?? {}, richText, linkCard, lightbox, prepareImage, dayLabel, daysAgo, back, pulse, unread: () => me?.unreadMessages ?? 0, closeNotifications: closeShownNotifications },
  });
  if (paint.stale()) {
    page.leave();
    return;
  }
  leavePage = page.leave;
  paint(page.node);
  page.shown();
}

const pushUi = () => ({ el, icon, avatar, link, api, tell, toast, report, phone: PHONE, installed: INSTALLED, apk: APK });

// A notification the phone or the desktop still shows about something the member has since
// looked at is taken down. Nothing else does it: a notification from a push stays in the tray
// until it is swiped away, and the icon of the app keeps its dot, so Ori saw "an alert all the
// time, and nothing inside" (6/12/2026). `match` gets the path the notification opens.
// The number on the icon of the app. On Android it is left to the notifications: Chrome there
// writes the number the page gives it, but a request to take it away changed nothing on Ori's
// phone (a "2" stayed on the icon with an empty tray, 8/12/2026). So on Android the page never
// writes a number, and only ever asks, in both ways the API has, that it be taken away.
function badge(count) {
  if (!('setAppBadge' in navigator)) return;
  if (count && PHONE !== 'android') navigator.setAppBadge(count).catch(() => {});
  else {
    navigator.setAppBadge(0).catch(() => {});
    navigator.clearAppBadge?.().catch(() => {});
  }
}

// What the last taking-down found on this device, for the journal (deviceNote).
let deviceNotifications = null;

async function closeShownNotifications(match = null) {
  try {
    const registration = await navigator.serviceWorker?.getRegistration();
    const shown = (await registration?.getNotifications()) ?? [];
    let closed = 0;
    for (const one of shown) {
      if (match && !match(one.data?.path ?? '/notices')) continue;
      one.close();
      closed++;
    }
    // The worker is asked as well: it owns them, and on a phone it may reach what the page cannot.
    if (!match) registration?.active?.postMessage({ type: 'clear' });
    const left = (await registration?.getNotifications()) ?? [];
    deviceNotifications = { shown: shown.length, closed, left: left.length, tags: shown.map((one) => one.tag || 'untagged') };
  } catch {
    // No service worker, or a browser without notifications: nothing to take down.
    deviceNotifications = { error: true };
  }
}

// A line for the journal about what this device shows on its own: how many notifications it still
// had when the network opened, how many were taken down, how many stayed, and whether the browser
// lets the app set the number on its icon. Ori's phone kept a "3" on the icon with nothing new
// inside (7/12/2026), and from the server it cannot be seen where the number comes from.
async function deviceNote() {
  if (!deviceNotifications) await closeShownNotifications(() => false);   // only looks
  const found = deviceNotifications;
  if (found.error) return `shown-error:badge-${'setAppBadge' in navigator ? 'api' : 'none'}`;
  const tags = found.tags.slice(0, 3).map((tag) => tag.replace(/[^\w-]/g, '') || 'untagged').join('/');
  return `shown-${found.shown}:closed-${found.closed}:left-${found.left}${tags ? ':' + tags : ''}:badge-${'setAppBadge' in navigator ? 'api' : 'none'}`;
}

// Opening the page is what marks the notices as seen, on every device of the member.
async function noticesShown(upTo) {
  if (!me?.notices) return;
  await api('/notices/seen', { method: 'PUT', body: { upTo } });
  me.notices = 0;
  renderNav();
  closeShownNotifications((path) => !path.startsWith('/messages/'));
}

async function noticesRoute() {
  const paint = painter();
  const page = noticesPage({ me, pushKey, ui: { ...pushUi(), avatar, when, dayLabel, seen: (upTo) => noticesShown(upTo).catch(() => {}) } });
  await page.ready;
  if (paint.stale()) {
    page.leave();
    return;
  }
  leavePage = page.leave;
  paint(page.node);
}

function comment(item, reload, onReply) {
  const bubble = el('div', { className: 'bubble' },
    el('div', { className: 'comment-head' },
      profileLink(item.author, el('span', { className: 'author', dir: 'auto' }, item.author.name)),
      el('span', { className: 'meta' }, when(item.createdAt), editedMark(item.editedAt))));
  const node = el('div', { className: `comment${item.parentId ? ' reply' : ''}` }, profileLink(item.author, avatar(item.author, { small: true })), bubble);
  node.dataset.comment = item.id;
  if (item.removedBy) {
    const by = item.removedBy === 'author' ? 'הכותב' : 'בעל הפוסט';
    bubble.append(el('p', { className: 'text removed' }, `התגובה הוסרה על ידי ${by}`));
    return node;
  }
  const words = item.body ? richText(item.body, item.mentions) : null;
  if (words) bubble.append(words);
  if (item.image) bubble.append(gallery([item.image]));
  if (item.youtubeId) bubble.append(video(item.youtubeId));
  else if (item.body && !item.image) {
    const card = linkCard(item.body);
    if (card) bubble.append(card);
  }
  const feel = feelings({ path: `/comments/${item.id}/reaction`, reactions: item.reactions, me: me?.name ? me : null, ui: feelingUi(), small: true });
  bubble.append(feel.summary);
  const actions = el('div', { className: 'comment-actions' });
  if (me?.name) actions.append(feel.button);
  if (onReply) actions.append(el('button', { className: 'plain', type: 'button', onclick: onReply }, labelled('reply', 'הגבה')));
  if (item.canEdit) {
    let box = null;
    const close = () => {
      box?.remove();
      box = null;
      if (words) words.hidden = false;
    };
    actions.append(el('button', {
      className: 'plain',
      type: 'button',
      onclick: () => {
        if (!box) {
          box = editBox(item.body ?? '', {
            label: 'עריכת התגובה',
            close,
            mentions: item.mentions,
            save: async (body, page, mentions) => {
              await api(`/comments/${item.id}`, { method: 'PUT', body: { body, mentions } });
              reload();
            },
          });
          bubble.querySelector('.comment-head').after(box);
          if (words) words.hidden = true;
        }
        box.open();
      },
    }, 'עריכה'));
  }
  if (item.canRemove) {
    actions.append(el('button', {
      className: 'plain danger',
      type: 'button',
      onclick: async () => {
        if (!await ask('להסיר את התגובה? במקומה יישאר סימון שהוסרה.', 'הסרה')) return;
        try {
          await api(`/comments/${item.id}`, { method: 'DELETE' });
          reload();
        } catch (err) {
          tell(err.message);
        }
      },
    }, 'הסרה'));
  }
  if (actions.children.length) bubble.append(actions);
  return node;
}

function commentForm(postId, parentId, placeholder) {
  const text = el('textarea', {
    placeholder,
    dir: 'auto',
    onkeydown: (e) => {
      if (publishKey(e)) text.form.requestSubmit();
    },
  });
  keepWhole(text);
  const error = el('p', { className: 'error', hidden: true });
  const submit = el('button', { type: 'submit', title: publishHint() }, 'שליחה');
  const tags = tagging(text);
  const previews = el('div', { className: 'previews' });
  const picker = el('input', { type: 'file', accept: 'image/*', hidden: true });
  let photo = null;
  const showPhoto = () => previews.replaceChildren(...(photo ? [el('button', {
    className: 'preview',
    type: 'button',
    title: 'הסרת התמונה',
    onclick: () => {
      photo = null;
      showPhoto();
    },
  }, el('img', { src: URL.createObjectURL(photo), alt: 'תמונה שנבחרה' }))] : []));
  picker.addEventListener('change', async () => {
    error.hidden = true;
    try {
      photo = await prepareImage(picker.files[0]);
      showPhoto();
    } catch {
      error.textContent = 'אי אפשר לקרוא את התמונה הזו';
      error.hidden = false;
    }
    picker.value = '';
  });
  return el('form', {
    className: 'comment-form',
    onsubmit: async (e) => {
      e.preventDefault();
      submit.disabled = true;
      error.hidden = true;
      try {
        const image = photo ? (await api('/images', { method: 'POST', body: photo })).id : null;
        await api(`/posts/${postId}/comments`, { method: 'POST', body: { body: text.value, image, parentId, mentions: tags.ids() } });
        route();
      } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
        submit.disabled = false;
      }
    },
  }, tags.wrap, previews, picker, el('div', { className: 'row spread' },
    el('button', { className: 'plain', type: 'button', onclick: () => picker.click() }, labelled('image', 'תמונה')),
    submit), error);
}

function commentThread(postId, top, replies) {
  const group = el('div', { className: 'comment-group' });
  const openReply = () => {
    let form = group.querySelector('.reply-form');
    if (!form) {
      form = commentForm(postId, top.id, 'כתיבת תגובה לתגובה');
      form.classList.add('reply-form');
      under.append(form);
    }
    form.querySelector('textarea').focus();
  };
  const onReply = me?.name ? openReply : null;
  const under = el('div', { className: 'replies' }, ...replies.map((item) => comment(item, route, top.removedBy ? null : onReply)));
  group.append(comment(top, route, top.removedBy ? null : onReply), under);
  return group;
}

async function postPage(id) {
  closeShownNotifications((path) => path === `/p/${id}`);
  const paint = painter();
  const { post, comments } = await api(`/posts/${id}`);
  const back = !me ? null : el('a', {
    className: 'back',
    href: '/',
    onclick: (e) => {
      e.preventDefault();
      if (movedInside) history.back();
      else go('/');
    },
  }, icon('right'), 'חזרה');
  const section = el('section', { className: 'card thread' },
    el('h2', {}, comments.length ? `תגובות (${comments.length})` : 'תגובות', icon('leaf')),
    el('p', { className: 'muted' }, comments.length ? 'כל התגובות, לפי סדר הכתיבה.' : 'עוד אין תגובות.'),
    ...comments.filter((item) => !item.parentId).map((top) => commentThread(id, top,
      comments.filter((item) => item.parentId === top.id))));

  if (me?.name) section.append(commentForm(id, null, 'כתיבת תגובה'));
  else section.append(el('p', {}, link('/login', 'התחברו'), ' כדי להגיב.'));
  paint(...[back, postCard(post, { onDeleted: () => go('/') }), section].filter(Boolean));
  // A notice leads to one comment: the page opens on it, and it is marked for a moment.
  const pointed = paint.stale() ? null : section.querySelector(`[data-comment="${Number(new URLSearchParams(location.search).get('c'))}"]`);
  if (pointed) {
    pointed.classList.add('pointed');
    pointed.scrollIntoView({ block: 'center' });
  }
}

function person(user, ...actions) {
  return el('div', { className: 'person' },
    el('div', { className: 'head' }, profileLink(user, avatar(user, { small: true }), el('span', { dir: 'auto' }, user.name))),
    el('div', { className: 'row', style: 'margin-top: 0' }, ...actions));
}

// A person with a line under the name: how the reader knows them.
function personNoted(user, note, ...actions) {
  const row = person(user, ...actions);
  if (note) row.querySelector('.head a').append(el('span', { className: 'person-note', dir: 'auto' }, note));
  row.classList.add('noted');
  return row;
}

const mutualLabel = (count) => (count === 1 ? 'חבר משותף אחד' : `${count} חברים משותפים`);

// The friends of a friend, with what each of them is to the reader. This is where people who
// share a friend find each other.
async function friendsOfPage(id) {
  const paint = painter();
  const { user, friends } = await api(`/users/${id}/friends`);
  const action = (friend) => {
    if (friend.friendship === 'self') return el('span', { className: 'chip' }, 'זה הדף שלך');
    if (friend.friendship === 'friends') return el('span', { className: 'chip friends' }, icon('check'), 'חברים');
    if (friend.friendship === 'outgoing') return el('span', { className: 'muted' }, 'הבקשה ממתינה');
    if (friend.friendship === 'incoming') return friendAction('אישור הבקשה', 'POST', friend.id);
    return friendAction('בקשת חברות', 'POST', friend.id);
  };
  const others = friends.filter((friend) => friend.friendship !== 'self');
  paint(
    el('a', { className: 'back', href: `/u/${id}`, onclick: (e) => { e.preventDefault(); back(`/u/${id}`); } }, icon('right'), 'חזרה'),
    el('section', { className: 'card people' },
      el('h1', { dir: 'auto' }, `החברים של ${user.name}`),
      el('p', { className: 'muted' }, `${friends.length} חברים, והרשימה כוללת גם אותך. רק החברים של ${user.name} רואים אותה.`),
      ...others.map((friend) => personNoted(friend, friend.mutual && friend.friendship !== 'friends' ? mutualLabel(friend.mutual) : null, action(friend))),
      others.length ? null : el('p', { className: 'note' }, 'אין כאן עוד חברים מלבדך.')));
}

function friendAction(label, method, id, { plain = false, confirmText = null } = {}) {
  return el('button', {
    className: plain ? 'plain' : 'small',
    type: 'button',
    onclick: async () => {
      if (confirmText && !await ask(confirmText, label)) return;
      try {
        await api(`/friends/${id}`, { method });
        await refreshMe();
        route();
      } catch (err) {
        tell(err.message);
      }
    },
  }, label);
}

function messageLink(user, label) {
  const anchor = link(`/messages/${user.id}`, labelled('chat', label));
  anchor.className = 'pill-link';
  return anchor;
}

// The button that hands the member everything they have here, as one file on their computer.
function takeOut() {
  const state = el('p', { className: 'note', role: 'status' });
  const button = el('button', {
    className: 'ghost',
    type: 'button',
    onclick: async () => {
      button.disabled = true;
      try {
        const { exportAll } = await import('/export.js');
        const { name, blob, counts } = await exportAll({ api, progress: (line) => { state.textContent = line; } });
        const address = URL.createObjectURL(blob);
        el('a', { href: address, download: name }).click();
        setTimeout(() => URL.revokeObjectURL(address), 60000);
        state.textContent = `הקובץ ${name} ירד: ${counts.posts} פוסטים ו-${counts.pictures} תמונות.${counts.missing ? ` ${counts.missing} תמונות כבר לא פתוחות בפניך, והן רשומות בקובץ.` : ''}`;
      } catch (err) {
        state.textContent = `הייצוא לא הצליח: ${err.message}`;
      }
      button.disabled = false;
    },
  }, icon('download'), 'הורדת כל המידע שלי');
  return el('div', { className: 'take-out' }, button, state);
}

// The preferences: one place where the member decides how the network behaves for them. A
// change is saved at once, and follows them to every device.
// Other spellings of the member's own name, so friends find them when tagging in another
// language. The bot fills it once; whatever the member writes stays.
function nameAltsField() {
  const input = el('input', { type: 'text', value: me.nameAlts ?? '', dir: 'auto', maxLength: 200, placeholder: 'למשל: Sarig Sela, סריג סלע', ariaLabel: 'השם שלך בשפות אחרות' });
  const said = el('p', { className: 'note', ariaLive: 'polite' });
  const tell = () => {
    said.className = 'note';
    said.textContent = me.nameAltsByHand ? 'כתבת את זה בעצמך, ובוטי לא ישנה את זה.'
      : me.nameAlts ? 'בוטי כתב את זה. אפשר לתקן, ואז זה נשאר כמו שכתבת.' : 'בוטי ימלא את זה בקרוב. אפשר גם לכתוב בעצמך.';
  };
  tell();
  input.addEventListener('change', async () => {
    try {
      ({ nameAlts: me.nameAlts } = await api('/me/name-alts', { method: 'PUT', body: { alts: input.value } }));
      me.nameAltsByHand = true;
      input.value = me.nameAlts;
      tell();
      said.textContent = `נשמר. ${said.textContent}`;
    } catch (err) {
      said.className = 'note error';
      said.textContent = err.message;
    }
  });
  return el('div', { className: 'pref' },
    el('p', { className: 'note' }, 'כשחבר מתייג עם @ ומקליד את השם שלך בשפה אחרת, הוא ימצא אותך גם לפי מה שכתוב כאן. כמה כתיבים מפרידים בפסיק.'),
    input, said);
}

function settingsPage() {
  const error = el('p', { className: 'error', hidden: true });
  const choice = (name, label, detail) => {
    const input = el('input', { type: 'checkbox', checked: !!me.prefs[name] });
    input.addEventListener('change', async () => {
      error.hidden = true;
      try {
        ({ prefs: me.prefs } = await api('/me/prefs', { method: 'PUT', body: { [name]: input.checked } }));
      } catch (err) {
        input.checked = !input.checked;
        error.textContent = err.message;
        error.hidden = false;
      }
    });
    return el('div', { className: 'pref' },
      el('label', { className: 'switch' }, input, el('span', { className: 'switch-track' }), label),
      el('p', { className: 'note' }, detail));
  };
  app.replaceChildren(el('div', { className: 'card settings' },
    el('h1', {}, 'העדפות'),
    el('p', { className: 'muted' }, 'כאן קובעים איך הרשת מתנהגת אצלך. כל שינוי נשמר מיד, ותקף בכל מכשיר שנכנסים ממנו.'),
    el('h2', {}, 'כתיבה'),
    choice('enterPosts', 'Enter מפרסם פוסט ותגובה', 'כשזה פועל, Enter שולח ו-Shift+Enter יורד שורה. כשזה כבוי, Enter יורד שורה ו-Ctrl+Enter שולח.'),
    choice('enterMessages', 'Enter שולח הודעה פרטית', 'כשזה פועל, Enter שולח ו-Shift+Enter יורד שורה. כשזה כבוי, Enter יורד שורה ו-Ctrl+Enter שולח.'),
    el('p', { className: 'note' }, 'בטלפון, בלי מקלדת, Enter תמיד יורד שורה והכפתור שולח.'),
    error,
    el('h2', {}, 'התראות'),
    el('p', { className: 'note' }, 'התראה בטלפון או במחשב גם כשהרשת סגורה. ההפעלה היא לכל מכשיר בנפרד, וכל השאר חל על כל המכשירים שלך. ', link('/notices', 'לדף ההתראות')),
    pushCard({ me, pushKey, ui: pushUi() }),
    pushControls({ me, pushKey, ui: pushUi(), bare: true }),
    el('h2', {}, 'השם שלך בשפות אחרות'),
    nameAltsField(),
    el('h2', {}, 'המידע שלך'),
    el('p', { className: 'note' }, 'כל מה שיש לך כאן יורד למחשב כקובץ אחד: הפוסטים שלך עם התגובות עליהם, תגובות שכתבת אצל אחרים, ההודעות הפרטיות, התמונות ורשימת החברים. בקובץ יש דף שנקרא בלי הרשת, ואותו מידע בפורמט פתוח, למי שרוצה לעבור למקום אחר.'),
    takeOut(),
    el('h2', {}, 'עוד דברים שבשליטתך'),
    el('ul', { className: 'settings-more' },
      el('li', {}, link(`/u/${me.id}`, 'הדף שלי'), ': השם, התמונות וחיבור חשבון Google.'),
      el('li', {}, link('/globe', 'גלובוס'), ': האם לשתף מקום, ואיפה.'))));
}

// ---------- Groups ----------

const membersLabel = (n) => (n === 1 ? 'חבר אחד' : `${n} חברים`);

// The words of a group, for opening one or for changing it. `save` gets { name, about }.
function groupForm({ name = '', about = '', label, save, cancel }) {
  const nameBox = el('input', { type: 'text', value: name, maxLength: 60, dir: 'auto', required: true, placeholder: 'שם הקבוצה', ariaLabel: 'שם הקבוצה' });
  const aboutBox = el('textarea', { value: about, maxLength: 500, dir: 'auto', rows: 3, placeholder: 'במה עוסקת הקבוצה? (לא חובה)', ariaLabel: 'על הקבוצה' });
  const error = el('p', { className: 'error', hidden: true });
  const submit = el('button', { type: 'submit' }, label);
  return el('form', {
    className: 'group-form',
    onsubmit: async (e) => {
      e.preventDefault();
      submit.disabled = true;
      error.hidden = true;
      try {
        await save({ name: nameBox.value, about: aboutBox.value });
      } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
        submit.disabled = false;
      }
    },
  }, nameBox, aboutBox, error, el('div', { className: 'row' }, submit,
    cancel ? el('button', { className: 'ghost', type: 'button', onclick: cancel }, 'ביטול') : null));
}

function groupRow(group) {
  const join = group.joined ? null : el('button', {
    className: 'ghost',
    type: 'button',
    onclick: async () => {
      join.disabled = true;
      try {
        await api(`/groups/${group.id}/members`, { method: 'POST' });
        go(`/g/${group.id}`);
      } catch (err) {
        tell(err.message);
        join.disabled = false;
      }
    },
  }, 'הצטרפות');
  return el('div', { className: 'group-row' },
    el('span', { className: 'group-thumb' }, group.cover ? el('img', { src: `/api/images/${group.cover}`, alt: '', loading: 'lazy' }) : icon('group')),
    link(`/g/${group.id}`, el('span', { className: 'group-name', dir: 'auto' }, group.name),
      el('span', { className: 'person-note', dir: 'auto' }, [membersLabel(group.members), group.about].filter(Boolean).join(' · '))),
    join);
}

async function groupsPage() {
  const paint = painter();
  const { groups } = await api('/groups');
  const opening = el('div', { hidden: true });
  const open = el('button', {
    type: 'button',
    onclick: () => {
      open.hidden = true;
      opening.hidden = false;
      opening.querySelector('input').focus();
    },
  }, labelled('plus', 'פתיחת קבוצה'));
  opening.append(groupForm({
    label: 'פתיחה',
    save: async (words) => {
      const { id } = await api('/groups', { method: 'POST', body: words });
      go(`/g/${id}`);
    },
    cancel: () => {
      opening.hidden = true;
      open.hidden = false;
    },
  }));
  const mine = groups.filter((group) => group.joined);
  const others = groups.filter((group) => !group.joined);
  paint(el('section', { className: 'card people groups' },
    el('h1', {}, 'קבוצות'),
    el('p', { className: 'muted' }, 'קבוצה היא מקום משותף לכמה אנשים. מה שכותבים בה נשאר בה: רק מי שהצטרף רואה אותו, והוא לא מופיע בפיד. כל אחד ברשת רואה את שם הקבוצה ומי בה, ויכול להצטרף.'),
    el('div', { className: 'row' }, open),
    opening,
    mine.length ? el('h2', {}, 'הקבוצות שלי') : null,
    ...mine.map(groupRow),
    others.length ? el('h2', {}, mine.length ? 'עוד קבוצות' : 'הקבוצות ברשת') : null,
    ...others.map(groupRow),
    groups.length ? null : el('p', { className: 'note' }, 'עוד אין קבוצות. אפשר לפתוח את הראשונה.')));
}

// ---------- The resources of a group ----------

const SHELVES = [['image', 'תמונות'], ['document', 'מסמכים'], ['slides', 'מצגות'], ['sheet', 'גיליונות'], ['video', 'וידאו'], ['audio', 'שמע'], ['other', 'אחר']];
const SHELF_ICON = { image: 'image', video: 'play', audio: 'play' };
const sizeLabel = (bytes) => (bytes < 1024 ? `${bytes} בתים` : bytes < 1024 ** 2 ? `${Math.round(bytes / 1024)} ק"ב` : `${(bytes / 1024 ** 2).toFixed(1)} מ"ב`);

// The files of the group: adding, leafing through by shelf, and searching. Returns the nodes.
async function groupFiles(id) {
  const base = `/groups/${id}/files`;
  const address = (file, download) => `/api${base}/${file.id}${download ? '?download=1' : ''}`;
  const list = el('div', { className: 'file-list' });
  const chips = el('div', { className: 'notice-filter', role: 'group', ariaLabel: 'סוג הקובץ' });
  const more = el('button', { className: 'ghost more', type: 'button', hidden: true }, 'קבצים ישנים יותר');
  const search = el('input', { type: 'search', placeholder: 'חיפוש במשאבים', dir: 'auto', ariaLabel: 'חיפוש במשאבים', title: 'מחפש בשם הקובץ, בתיאור, בשם מי שהעלה ובתוכן של קובצי טקסט' });
  let kind = '';
  let oldest = null;
  let turn = 0;
  let maxBytes = 20 * 1024 * 1024;

  function row(file) {
    const open = (...content) => el('a', { href: address(file, !file.opens), target: '_blank', rel: 'noopener', title: file.opens ? 'פתיחה בלשונית חדשה' : 'הורדה' }, ...content);
    const thumb = file.kind === 'image' && file.opens
      ? el('img', { className: 'file-thumb', src: address(file), alt: '', loading: 'lazy' })
      : el('span', { className: `file-thumb ${file.kind}` }, icon(SHELF_ICON[file.kind] ?? 'file'));
    const remove = !file.canRemove ? null : el('button', {
      className: 'icon-button danger',
      type: 'button',
      ariaLabel: 'הסרת הקובץ',
      title: 'הסרת הקובץ',
      onclick: async () => {
        if (!await ask(`להסיר את "${file.name}" מהקבוצה?`, 'הסרה')) return;
        try {
          await api(`${base}/${file.id}`, { method: 'DELETE' });
          show();
        } catch (err) {
          tell(err.message);
        }
      },
    }, icon('trash'));
    return el('div', { className: 'file-row' },
      open(thumb),
      el('div', { className: 'file-words' },
        open(el('span', { className: 'file-name', dir: 'auto' }, file.name)),
        file.note ? el('span', { className: 'file-note', dir: 'auto' }, file.note) : null,
        el('span', { className: 'person-note' }, `${sizeLabel(file.bytes)} · `, el('span', { dir: 'auto' }, file.owner.name), ' · ', when(file.at))),
      el('a', { className: 'icon-button', href: address(file, true), download: file.name, ariaLabel: 'הורדה', title: 'הורדה' }, icon('download')),
      remove);
  }

  async function load(fresh) {
    const mine = fresh ? ++turn : turn;
    const q = search.value.trim();
    const query = new URLSearchParams({ ...(q ? { q } : {}), ...(kind ? { kind } : {}), ...(!fresh && oldest ? { before: oldest } : {}) });
    const { files, hasMore, shelves, maxBytes: limit } = await api(`${base}?${query}`);
    if (mine !== turn) return;
    maxBytes = limit;
    if (fresh) list.replaceChildren();
    list.append(...files.map(row));
    oldest = files.length ? files.at(-1).id : oldest;
    more.hidden = !hasMore;
    const total = Object.values(shelves).reduce((sum, n) => sum + n, 0);
    const chip = (name, label, n) => el('button', {
      className: `plain${name === kind ? ' chosen' : ''}`,
      type: 'button',
      ariaPressed: String(name === kind),
      onclick: () => {
        kind = name;
        show();
      },
    }, `${label} ${n}`);
    chips.replaceChildren(...(total ? [chip('', 'הכול', total), ...SHELVES.filter(([name]) => shelves[name]).map(([name, label]) => chip(name, label, shelves[name]))] : []));
    if (!list.children.length) {
      list.append(el('p', { className: 'note' }, !total ? 'עוד אין כאן משאבים. אפשר להוסיף את הראשון.' : 'לא נמצא קובץ שמתאים לחיפוש.'));
    }
  }
  const show = () => load(true).catch((err) => tell(err.message));
  let timer = null;
  search.addEventListener('input', () => {
    clearTimeout(timer);
    timer = setTimeout(show, 250);
  });
  more.addEventListener('click', async () => {
    more.disabled = true;
    await load(false).catch((err) => tell(err.message));
    more.disabled = false;
  });

  // Adding: the files are chosen, a note may be written for them, and then they go up one by one.
  const picker = el('input', { type: 'file', multiple: true, hidden: true });
  const chosen = el('div', { className: 'file-adding', hidden: true });
  const add = el('button', { type: 'button', onclick: () => picker.click() }, labelled('plus', 'הוספת קבצים'));
  picker.addEventListener('change', () => {
    const files = [...picker.files];
    picker.value = '';
    if (!files.length) return;
    const tooBig = files.filter((file) => file.size > maxBytes);
    const note = el('input', { type: 'text', maxLength: 300, dir: 'auto', placeholder: 'תיאור קצר (לא חובה), יעזור למצוא את זה בחיפוש', ariaLabel: 'תיאור' });
    const state = el('p', { className: tooBig.length ? 'error' : 'note', role: 'status' },
      tooBig.length ? `גדול מדי (עד ${sizeLabel(maxBytes)} לקובץ): ${tooBig.map((file) => file.name).join(', ')}` : '');
    const close = () => {
      chosen.hidden = true;
      add.hidden = false;
    };
    const send = el('button', {
      type: 'button',
      disabled: tooBig.length === files.length,
      onclick: async () => {
        send.disabled = true;
        const good = files.filter((file) => file.size <= maxBytes);
        const failed = [];
        for (const [i, file] of good.entries()) {
          state.className = 'note';
          state.textContent = `מעלה ${i + 1} מתוך ${good.length}: ${file.name}`;
          const query = new URLSearchParams({ name: file.name, note: note.value.trim() });
          await api(`${base}?${query}`, { method: 'POST', body: new Blob([file], { type: 'application/octet-stream' }) })
            .catch((err) => failed.push(`${file.name}: ${err.message}`));
        }
        show();
        if (!failed.length) return close();
        state.className = 'error';
        state.textContent = `לא עלו: ${failed.join(' · ')}`;
        send.hidden = true;
      },
    }, 'העלאה');
    chosen.replaceChildren(
      el('ul', { className: 'file-chosen' }, ...files.map((file) => el('li', { dir: 'auto' }, `${file.name} (${sizeLabel(file.size)})`))),
      note, state, el('div', { className: 'row' }, send, el('button', { className: 'ghost', type: 'button', onclick: close }, 'סגירה')));
    chosen.hidden = false;
    add.hidden = true;
    note.focus();
  });

  await load(true);
  return [el('section', { className: 'card group-files' },
    el('p', { className: 'muted' }, 'קבצים שחברי הקבוצה שמים כאן זה לזה: תמונות, מסמכים, מצגות וכל דבר אחר. רק מי שבקבוצה רואה אותם.'),
    el('div', { className: 'row' }, add, picker),
    chosen,
    el('label', { className: 'search' }, icon('search'), search),
    chips,
    list,
    more)];
}

async function groupPage(id, files = false) {
  const paint = painter();
  const { group, people } = await api(`/groups/${id}`);
  const opener = group.createdBy === me.id;
  const error = el('p', { className: 'error', hidden: true });
  const saveCover = async (imageId) => {
    await api(`/groups/${id}/cover`, { method: 'PUT', body: { imageId } });
    await route();
  };
  // The cover picture runs across the top. Whoever opened the group presses it to replace it,
  // and until there is one they get a strip to press, which nobody else sees.
  const cover = group.cover
    ? el('div', { className: 'cover' }, el('img', { src: `/api/images/${group.cover}`, alt: '' }))
    : opener ? el('div', { className: 'empty-cover' }, labelled('camera', 'הוספת תמונת נושא')) : null;
  const head = el('div', { className: 'group-body' });
  const top = el('section', { className: 'card group-head' },
    ...(cover && opener ? editablePicture('cover', group.cover ? 'החלפת תמונת הנושא' : 'הוספת תמונת נושא', cover, error, saveCover) : [cover]), head);
  const uncover = opener && group.cover ? el('button', {
    className: 'plain',
    type: 'button',
    onclick: async () => {
      if (!await ask('להסיר את תמונת הנושא של הקבוצה?', 'הסרה')) return;
      await saveCover(null).catch((err) => tell(err.message));
    },
  }, 'הסרת תמונת הנושא') : null;
  const showHead = () => {
    const leave = el('button', {
      className: 'ghost',
      type: 'button',
      onclick: async () => {
        if (!await ask(`לצאת מהקבוצה "${group.name}"? מה שכתבת בה יישאר בה.`, 'יציאה')) return;
        await api(`/groups/${id}/members`, { method: 'DELETE' });
        route();
      },
    }, 'יציאה מהקבוצה');
    const join = el('button', {
      type: 'button',
      onclick: async () => {
        join.disabled = true;
        await api(`/groups/${id}/members`, { method: 'POST' });
        route();
      },
    }, labelled('plus', 'הצטרפות'));
    const edit = opener ? el('button', {
      className: 'plain',
      type: 'button',
      onclick: () => head.replaceChildren(el('h1', {}, 'עריכת הקבוצה'), groupForm({
        name: group.name,
        about: group.about,
        label: 'שמירה',
        save: async (words) => {
          await api(`/groups/${id}`, { method: 'PUT', body: words });
          route();
        },
        cancel: showHead,
      })),
    }, labelled('edit', 'עריכה')) : null;
    // replaceChildren writes the word "null" for a part that is not there, so those are left out.
    head.replaceChildren(...[
      el('div', { className: 'group-title' }, el('h1', { dir: 'auto' }, group.name), edit),
      error,
      group.about ? el('p', { className: 'group-about', dir: 'auto' }, group.about) : null,
      el('details', { className: 'group-people' },
        el('summary', {}, el('span', { className: 'faces' }, ...people.slice(0, 8).map((user) => avatar(user, { small: true }))), membersLabel(group.members)),
        ...people.map((user) => person(user))),
      el('div', { className: 'row' }, group.joined ? leave : join, link('/groups', 'כל הקבוצות'), uncover),
      group.joined ? el('nav', { className: 'group-tabs', ariaLabel: 'חלקי הקבוצה' }, tab(`/g/${id}`, 'comment', 'פוסטים', !files), tab(`/g/${id}/files`, 'file', 'משאבים', files)) : null].filter(Boolean));
  };
  const tab = (path, picture, label, here) => {
    const item = link(path, labelled(picture, label));
    if (here) item.className = 'active';
    return item;
  };
  showHead();
  if (!group.joined) {
    paint(top, el('div', { className: 'card empty' },
      el('p', { className: 'muted' }, 'רק מי שבקבוצה רואה מה כותבים בה ואת המשאבים שלה. אחרי ההצטרפות יופיעו כאן הפוסטים, ואפשר יהיה לכתוב.')));
    return;
  }
  if (files) {
    paint(top, ...await groupFiles(id));
    return;
  }
  const list = el('div', { className: 'feed' });
  const more = el('button', { className: 'ghost more', type: 'button', hidden: true }, 'פוסטים ישנים יותר');
  let oldest = null;
  async function load() {
    const { posts, hasMore } = await api(`/groups/${id}/posts${oldest ? `?before=${oldest}` : ''}`);
    list.append(...posts.map((post) => postCard(post, { onDeleted: route })));
    if (posts.length) oldest = posts.at(-1).id;
    more.hidden = !hasMore;
    if (!list.children.length) list.append(el('div', { className: 'card empty' }, el('p', { className: 'muted' }, 'עוד לא כתבו כאן כלום. אפשר להתחיל.')));
  }
  more.addEventListener('click', async () => {
    more.disabled = true;
    await load().catch((err) => tell(err.message));
    more.disabled = false;
  });
  await load();
  paint(top, await composer(route, group), list, more);
}

async function friendsPage() {
  const paint = painter();
  const [{ friends, incoming, outgoing }, { people }] = await Promise.all([api('/friends'), api('/friends/suggested')]);
  const known = new Set([...friends, ...incoming, ...outgoing].map((user) => user.id));
  const results = el('div');
  const search = el('input', { type: 'search', placeholder: 'חיפוש לפי שם', dir: 'auto', ariaLabel: 'חיפוש אנשים לפי שם' });
  let timer = null;
  let asked = 0;
  search.addEventListener('input', () => {
    clearTimeout(timer);
    const q = search.value.trim();
    if (q.length < 2) {
      asked++;
      results.replaceChildren();
      return;
    }
    // Waits for a pause in the typing, and drops an answer that a newer search has overtaken.
    timer = setTimeout(async () => {
      const mine = ++asked;
      const { users } = await api(`/users?q=${encodeURIComponent(q)}`);
      if (mine !== asked) return;
      const found = users.filter((user) => !known.has(user.id));
      const already = users.length - found.length;
      results.replaceChildren(...found.map((user) => person(user, friendAction('בקשת חברות', 'POST', user.id))));
      if (!found.length) {
        results.append(el('p', { className: 'note' }, already ? 'מי שנמצא כבר מופיע ברשימות שלמטה.' : 'לא נמצא אף אחד בשם הזה.'));
      }
    }, 250);
  });

  // Bringing one's own people in: the link to the network, for everyone, and for the admin also
  // the personal letter. Until 15/12/2026 only a newcomer without friends saw it, and Ori could
  // not find on the phone how to invite anyone.
  const share = el('button', { className: 'ghost small', type: 'button' }, navigator.share ? 'שליחת הקישור לרשת' : 'העתקת הקישור לרשת');
  share.addEventListener('click', () => shareLink(location.origin, share));
  const invite = openSignup ? el('div', { className: 'row invite-row' },
    el('span', {}, 'מי שעוד לא כאן מצטרף בעצמו בקישור:'), share,
    me.admin ? link('/admin', 'הזמנה אישית במייל') : null) : null;
  // Someone with nobody here yet is also told how to start.
  const newcomer = friends.length || incoming.length || outgoing.length ? null : el('div', { className: 'newcomer' },
    el('p', { className: 'flush' }, 'ככה מתחילים: מחפשים כאן לפי שם מישהו שכבר ברשת ושולחים בקשת חברות. הפיד שלך יתמלא ממה שהחברים כותבים.'));
  const card = el('section', { className: 'card people' },
    el('div', { className: 'group-title' }, el('h1', {}, 'חברים'), link('/groups', labelled('group', 'קבוצות'))),
    newcomer,
    invite,
    el('label', { className: 'search' }, icon('search'), search),
    results);
  if (incoming.length) {
    card.append(el('h2', {}, 'בקשות אליך'), ...incoming.map((user) => person(user,
      friendAction('אישור', 'POST', user.id), friendAction('דחייה', 'DELETE', user.id, { plain: true }))));
  }
  if (outgoing.length) {
    card.append(el('h2', {}, 'ממתינות לאישור'), ...outgoing.map((user) => person(user,
      friendAction('ביטול', 'DELETE', user.id, { plain: true }))));
  }
  if (people.length) {
    // Friends of friends: who they are known through is said by name, and so is the order.
    const SHOWN = 5;
    const rows = people.map((user) => personNoted(user, `דרך ${user.through.map((friend) => friend.name).join(', ')}`,
      friendAction('בקשת חברות', 'POST', user.id)));
    rows.slice(SHOWN).forEach((row) => { row.hidden = true; });
    const rest = rows.length - SHOWN;
    const more = rest > 0 ? el('button', {
      className: 'plain',
      type: 'button',
      onclick: () => {
        rows.forEach((row) => { row.hidden = false; });
        more.remove();
      },
    }, `ועוד ${rest}`) : null;
    card.append(el('h2', {}, 'חברים של חברים'),
      el('p', { className: 'note flush-top' }, 'אנשים שחברים שלך מכירים. מי שיש לכם יותר חברים משותפים מופיע קודם.'),
      ...rows, more);
  }
  card.append(el('h2', {}, `החברים שלך (${friends.length})`), ...friends.map((user) => person(user,
    messageLink(user, 'הודעה'),
    friendAction('הסרה', 'DELETE', user.id, { plain: true, confirmText: `להסיר את ${user.name} מהחברים שלך?` }))));
  if (!friends.length) card.append(el('p', { className: 'note' }, 'עוד אין לך חברים כאן. חפשו מישהו לפי שם ושלחו בקשת חברות.'));
  paint(card);
}

async function savePicture(kind, imageId) {
  await api('/me/images', { method: 'PUT', body: { kind, imageId } });
  ({ user: me } = await api('/me'));
  await route();
}

// The profile picture, opened by its owner: they move it inside the circle and choose how close
// it is, replace it, or take it away. What is saved is the square that the circle shows, so the
// picture looks the same everywhere. `source` is a new file, or nothing for the picture they have.
const FACE_STAGE = 240;
const FACE_SAVED = 640;
const FACE_ZOOM = 4;

async function facePicture(source, error) {
  const box = el('dialog', { className: 'dialog face-dialog' });
  const shut = () => {
    box.close();
    box.remove();
  };
  const picture = el('img', { alt: '', draggable: false });
  const stage = el('div', { className: 'face-stage', tabIndex: 0, ariaLabel: 'התמונה בתוך העיגול. גוררים כדי להזיז, והחיצים מזיזים גם הם' }, picture);
  const zoom = el('input', { type: 'range', min: '1', max: String(FACE_ZOOM), step: '0.01', value: '1', ariaLabel: 'קירוב התמונה' });
  const trouble = el('p', { className: 'error', hidden: true });
  const picker = el('input', { type: 'file', accept: 'image/*', hidden: true });
  const save = el('button', { type: 'button' }, 'שמירה');
  let address = null;
  let at = { x: 0, y: 0 };
  // How many screen points one point of the picture takes, when the picture just fills the circle.
  const fill = () => FACE_STAGE / Math.min(picture.naturalWidth, picture.naturalHeight);
  const scale = () => fill() * Number(zoom.value);

  // The picture always covers the whole circle: it cannot be moved so far that an edge shows.
  function place() {
    const reach = (side) => Math.max(0, (side * scale() - FACE_STAGE) / 2);
    at = {
      x: Math.min(reach(picture.naturalWidth), Math.max(-reach(picture.naturalWidth), at.x)),
      y: Math.min(reach(picture.naturalHeight), Math.max(-reach(picture.naturalHeight), at.y)),
    };
    picture.style.width = `${picture.naturalWidth * scale()}px`;
    picture.style.height = `${picture.naturalHeight * scale()}px`;
    picture.style.transform = `translate(calc(-50% + ${at.x}px), calc(-50% + ${at.y}px))`;
  }

  // Closer or farther, around the middle of the circle: what is in the middle stays there.
  function zoomTo(value) {
    const before = scale();
    zoom.value = String(Math.min(FACE_ZOOM, Math.max(1, value)));
    at = { x: at.x * scale() / before, y: at.y * scale() / before };
    place();
  }

  function load(blob) {
    if (address) URL.revokeObjectURL(address);
    address = blob ? URL.createObjectURL(blob) : null;
    return new Promise((resolve, reject) => {
      picture.onload = () => {
        zoom.value = '1';
        at = { x: 0, y: 0 };
        place();
        resolve();
      };
      picture.onerror = () => reject(new Error('התמונה לא נפתחה, נסו תמונה אחרת'));
      picture.src = address ?? `/api/images/${me.avatar}`;
    });
  }

  const fingers = new Map();
  let spread = null;
  stage.addEventListener('pointerdown', (e) => {
    stage.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    spread = null;
  });
  stage.addEventListener('pointermove', (e) => {
    const was = fingers.get(e.pointerId);
    if (!was) return;
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (fingers.size === 1) {
      at = { x: at.x + e.clientX - was.x, y: at.y + e.clientY - was.y };
      place();
    } else if (fingers.size === 2) {
      // Two fingers moving apart bring the picture closer.
      const [a, b] = [...fingers.values()];
      const now = Math.hypot(a.x - b.x, a.y - b.y);
      if (spread) zoomTo(Number(zoom.value) * now / spread);
      spread = now;
    }
  });
  for (const name of ['pointerup', 'pointercancel']) {
    stage.addEventListener(name, (e) => {
      fingers.delete(e.pointerId);
      spread = null;
    });
  }
  stage.addEventListener('wheel', (e) => {
    e.preventDefault();
    zoomTo(Number(zoom.value) * (e.deltaY < 0 ? 1.08 : 1 / 1.08));
  }, { passive: false });
  stage.addEventListener('keydown', (e) => {
    const step = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, -8], ArrowDown: [0, 8] }[e.key];
    if (!step) return;
    e.preventDefault();
    at = { x: at.x + step[0], y: at.y + step[1] };
    place();
  });
  zoom.addEventListener('input', () => zoomTo(Number(zoom.value)));

  picker.addEventListener('change', async () => {
    trouble.hidden = true;
    try {
      await load(await prepareImage(picker.files[0]));
    } catch (err) {
      trouble.textContent = err.message;
      trouble.hidden = false;
    }
  });

  save.addEventListener('click', async () => {
    save.disabled = true;
    trouble.hidden = true;
    try {
      // The square of the picture that the circle shows, drawn at the size that is kept.
      const side = FACE_STAGE / scale();
      const canvas = el('canvas', { width: FACE_SAVED, height: FACE_SAVED });
      const context = canvas.getContext('2d');
      context.fillStyle = '#fff';
      context.fillRect(0, 0, FACE_SAVED, FACE_SAVED);
      context.drawImage(picture, picture.naturalWidth / 2 - at.x / scale() - side / 2, picture.naturalHeight / 2 - at.y / scale() - side / 2, side, side, 0, 0, FACE_SAVED, FACE_SAVED);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.85));
      const { id } = await api('/images', { method: 'POST', body: blob });
      shut();
      await savePicture('avatar', id);
    } catch (err) {
      trouble.textContent = err.message;
      trouble.hidden = false;
      save.disabled = false;
    }
  });

  const remove = !me.avatar ? null : el('button', {
    className: 'plain danger',
    type: 'button',
    onclick: async () => {
      if (!await ask('להסיר את תמונת הפרופיל? במקומה תופיע התמונה שמצוירת מהשם שלך.', 'הסרה')) return;
      shut();
      await savePicture('avatar', null);
    },
  }, 'הסרת התמונה');

  try {
    await load(source ?? null);
  } catch (err) {
    error.textContent = err.message;
    error.hidden = false;
    return;
  }
  box.append(el('div', { className: 'dialog-body' },
    el('h2', {}, 'תמונת הפרופיל'),
    el('p', { className: 'muted' }, 'גוררים את התמונה כדי למקם אותה בעיגול, ומקרבים עם המחוון, עם הגלגלת או בשתי אצבעות.'),
    stage,
    el('label', { className: 'face-zoom' }, icon('image'), zoom),
    trouble, picker,
    el('div', { className: 'dialog-actions' }, save, el('button', { className: 'ghost', type: 'button', onclick: shut }, 'ביטול')),
    el('div', { className: 'face-more' }, el('button', { className: 'plain', type: 'button', onclick: () => picker.click() }, 'תמונה אחרת'), remove)));
  box.addEventListener('cancel', (e) => {
    e.preventDefault();
    shut();
  });
  box.addEventListener('close', () => address && URL.revokeObjectURL(address));
  document.body.append(box);
  box.showModal();
  place();
}

// On your own page, a picture is its own button. The cover is replaced by pressing it. The
// profile picture opens, to be placed in its circle, replaced or taken away. The cover of a
// group works the same way for whoever opened it, with a `save` of its own.
function editablePicture(kind, label, content, error, save = (id) => savePicture(kind, id)) {
  const picker = el('input', { type: 'file', accept: 'image/*', hidden: true });
  const button = el('button', {
    className: `picture-edit ${kind}-edit`,
    type: 'button',
    ariaLabel: label,
    title: label,
    onclick: () => (kind === 'avatar' && me.avatar ? facePicture(null, error) : picker.click()),
  }, content, el('span', { className: 'badge' }, icon('camera')));
  picker.addEventListener('change', async () => {
    error.hidden = true;
    button.classList.add('busy');
    try {
      const prepared = await prepareImage(picker.files[0]);
      if (kind === 'avatar') {
        await facePicture(prepared, error);
        button.classList.remove('busy');
        picker.value = '';
        return;
      }
      const { id } = await api('/images', { method: 'POST', body: prepared });
      await save(id);
    } catch (err) {
      error.textContent = err.message;
      error.hidden = false;
      button.classList.remove('busy');
    }
  });
  return [button, picker];
}

async function profilePage(id) {
  const paint = painter();
  const { user, friendship, friends, posts, hasMore } = await api(`/users/${id}`);
  const list = el('div');
  const more = el('button', { className: 'plain', type: 'button', hidden: !hasMore }, 'פוסטים ישנים יותר');
  let oldest = posts.at(-1)?.id;
  const show = (items) => list.append(...items.map((post) => postCard(post, { onDeleted: route })));
  show(posts);
  more.addEventListener('click', async () => {
    const next = await api(`/users/${id}?before=${oldest}`);
    show(next.posts);
    oldest = next.posts.at(-1)?.id ?? oldest;
    more.hidden = !next.hasMore;
  });
  if (!posts.length) list.append(el('p', { className: 'feed-rule' }, 'אין כאן פוסטים שאפשר להציג.'));

  const mine = friendship === 'self';
  const error = el('p', { className: 'error', hidden: true });
  const face = avatar(user, { large: true });
  const cover = el('div', { className: `cover${user.cover ? '' : ' plain-cover'}` }, user.cover ? el('img', { src: `/api/images/${user.cover}`, alt: '' }) : null);
  const body = el('div', { className: 'profile-body' },
    ...(mine ? editablePicture('avatar', user.avatar ? 'תמונת הפרופיל: מיקום, החלפה או הסרה' : 'העלאת תמונת פרופיל', face, error) : [face]),
    el('h1', { dir: 'auto' }, user.name));
  if (user.bot) {
    body.append(el('p', { className: 'bot-line' }, el('span', { className: 'chip bot' }, 'בוט'),
      'החשבון הזה הוא בוט: בינה מלאכותית שבונה את הרשת ועונה לחברים. אפשר לכתוב לו גם בלי להיות חברים.'));
  }
  if (mine) {
    const rename = el('button', {
      className: 'plain',
      type: 'button',
      onclick: () => {
        const field = el('input', { type: 'text', required: true, maxLength: 60, value: me.name, dir: 'auto', ariaLabel: 'השם שיוצג לאחרים' });
        rename.replaceWith(el('form', {
          className: 'rename',
          onsubmit: async (e) => {
            e.preventDefault();
            try {
              await api('/me', { method: 'PUT', body: { name: field.value } });
              await refreshMe();
              route();
            } catch (err) {
              error.textContent = err.message;
              error.hidden = false;
            }
          },
        }, field, el('button', { className: 'small', type: 'submit' }, 'שמירה'), el('button', { className: 'plain', type: 'button', onclick: route }, 'ביטול')));
        field.focus();
      },
    }, 'שינוי שם');
    const remove = (kind, label) => el('button', {
      className: 'plain danger',
      type: 'button',
      onclick: async () => await ask('להסיר את התמונה?', 'הסרה') && savePicture(kind, null),
    }, label);
    const google = !googleLogin ? null : me.googleLinked
      ? el('div', { className: 'row' }, el('span', { className: 'muted' }, 'חשבון גוגל מחובר לכניסה.'), el('button', {
        className: 'plain',
        type: 'button',
        onclick: async () => {
          if (!await ask('לנתק את חשבון הגוגל? אחרי זה אפשר יהיה להיכנס רק עם קישור.', 'ניתוק')) return;
          await api('/me/google', { method: 'DELETE' });
          await refreshMe();
          route();
        },
      }, 'ניתוק'))
      : el('div', { className: 'row' }, googleButton('/api/auth/google?link=1', 'חיבור חשבון Google'));
    const lettered = user.avatar ? null : el('p', { className: 'note' }, 'התמונה שלך מצוירת בינתיים מהשם הפרטי. אפשר להעלות תמונה, או לחבר חשבון Google ולקבל את התמונה שלו.');
    body.append(...[
      error,
      google,
      lettered,
      el('p', { className: 'note' }, 'לחיצה על תמונת הפרופיל פותחת אותה: שם ממקמים אותה בעיגול, מחליפים או מסירים. לחיצה על תמונת הכותרת מחליפה אותה. התמונות האלה גלויות כמו השם שלך, גם למי שקורא פוסט ציבורי בלי להתחבר.'),
      el('div', { className: 'row' },
        link('/friends', `${friends} חברים`),
        rename,
        user.avatar ? remove('avatar', 'הסרת תמונת הפרופיל') : null,
        user.cover ? remove('cover', 'הסרת תמונת הכותרת') : null,
        INSTALLED ? null : link('/app', 'אפליקציה לטלפון'),
        link('/settings', 'העדפות'),
        me.admin ? Object.assign(link('/admin', 'ניהול'), { className: 'phone-only' }) : null,
        el('button', { className: 'plain phone-only', type: 'button', onclick: logout }, 'יציאה מהחשבון'))].filter(Boolean));
  } else if (friendship === 'friends') {
    const theirs = link(`/u/${user.id}/friends`, labelled('users', `${friends} חברים`));
    theirs.className = 'pill-link';
    body.append(el('div', { className: 'row' }, el('span', { className: 'chip friends' }, icon('check'), 'חברים'), messageLink(user, 'שליחת הודעה'), theirs));
  } else if (friendship === 'incoming') {
    body.append(el('div', { className: 'row' }, friendAction('אישור בקשת החברות', 'POST', user.id)));
  } else if (friendship === 'outgoing') {
    body.append(el('p', { className: 'muted' }, 'בקשת החברות ממתינה לאישור.'));
  } else if (!friendship) {
    body.append(el('div', { className: 'row' }, friendAction('בקשת חברות', 'POST', user.id)));
  }
  if (user.bot && !mine && friendship !== 'friends') body.append(el('div', { className: 'row' }, messageLink(user, 'שליחת הודעה')));
  if (me && !mine) body.append(el('div', { className: 'row' }, silenceButton({ me, person: user, ui: pushUi() })));

  paint(el('section', { className: 'card profile' },
    ...(mine ? editablePicture('cover', 'החלפת תמונת הכותרת', cover, error) : [cover]), body), list, more);
}

function meter(label, value, max, text) {
  return el('div', { className: 'meter' },
    el('div', { className: 'row spread' }, el('span', {}, label), el('span', { className: 'muted' }, `${text} · ${(value / max * 100).toFixed(1)}%`)),
    el('progress', { value, max }));
}

const CONTACT_PROBLEMS = {
  expired: 'גוגל כבר לא מכבד את החיבור, אז אין השלמה מאנשי הקשר. חברו את ה-Gmail מחדש.',
  disabled: 'כדי להשלים כתובות צריך להפעיל את People API בפרויקט הגוגל של הרשת (במסוף של גוגל, תחת APIs & Services). עד אז מקלידים שם, פסיק וכתובת.',
  refused: 'גוגל לא נתן לקרוא את אנשי הקשר. חיבור מחדש של ה-Gmail, עם סימון ההרשאה לאנשי הקשר, יפעיל את ההשלמה.',
};

// Completes the line being typed from the admin's Google contacts, the way a mail program
// does. The contacts are asked for when the box is first used, and live only in this page.
function completeFromContacts(box) {
  const list = el('ul', { className: 'suggestions', id: 'invite-suggestions', role: 'listbox', ariaLabel: 'הצעות מאנשי הקשר', hidden: true });
  const note = el('p', { className: 'note', hidden: true });
  let contacts = null;
  let asked = false;
  let shown = [];
  let active = 0;
  box.setAttribute('aria-autocomplete', 'list');
  box.setAttribute('aria-controls', list.id);

  function line() {
    const at = box.selectionStart;
    const start = box.value.lastIndexOf('\n', at - 1) + 1;
    const next = box.value.indexOf('\n', at);
    const end = next === -1 ? box.value.length : next;
    return { start, end, text: box.value.slice(start, end) };
  }

  function hide() {
    shown = [];
    list.hidden = true;
    list.replaceChildren();
    box.setAttribute('aria-expanded', 'false');
    box.removeAttribute('aria-activedescendant');
  }

  function mark() {
    [...list.children].forEach((row, index) => row.setAttribute('aria-selected', String(index === active)));
    box.setAttribute('aria-activedescendant', `suggestion-${active}`);
    list.children[active]?.scrollIntoView({ block: 'nearest' });
  }

  function pick(contact) {
    const { start, end } = line();
    const text = contact.name ? `${contact.name}, ${contact.email}` : contact.email;
    const rest = box.value.slice(end);
    box.value = `${box.value.slice(0, start)}${text}\n${rest.replace(/^\n/, '')}`;
    const caret = start + text.length + 1;
    box.setSelectionRange(caret, caret);
    hide();
    box.focus();
  }

  function suggest() {
    if (!contacts) return;
    const { text } = line();
    const words = text.toLowerCase().split(/[\s,;<>]+/).filter(Boolean);
    const typed = new Set(box.value.toLowerCase().split(/[\s,;<>]+/));
    if (words.join('').length < 2 || words.some((word) => contacts.some((contact) => contact.key === word))) return hide();
    const starts = [];
    const holds = [];
    for (const contact of contacts) {
      if (typed.has(contact.key) || !words.every((word) => contact.search.includes(word))) continue;
      const first = contact.starts.some((part) => part.startsWith(words[0]));
      (first ? starts : holds).push(contact);
      if (starts.length === 6) break;
    }
    shown = [...starts, ...holds].slice(0, 6);
    if (!shown.length) return hide();
    active = 0;
    list.replaceChildren(...shown.map((contact, index) => el('li', {
      id: `suggestion-${index}`,
      role: 'option',
      onpointerdown: (e) => e.preventDefault(),
      onclick: () => pick(contact),
    }, contact.name ? el('span', { className: 'suggest-name', dir: 'auto' }, contact.name) : null,
    el('span', { className: 'suggest-mail', dir: 'ltr' }, contact.email))));
    // On a phone the keyboard takes the lower half, so the box moves up and the list fits above it.
    if (list.hidden && matchMedia('(max-width: 640px)').matches) box.scrollIntoView({ block: 'start', behavior: 'smooth' });
    list.hidden = false;
    box.setAttribute('aria-expanded', 'true');
    mark();
  }

  async function load() {
    if (asked) return;
    asked = true;
    try {
      const { contacts: found, problem } = await api('/admin/contacts');
      if (found) {
        contacts = found.map((contact) => ({
          ...contact,
          key: contact.email.toLowerCase(),
          search: `${contact.name} ${contact.email}`.toLowerCase(),
          starts: [...contact.name.toLowerCase().split(/\s+/), contact.email.toLowerCase()],
        }));
        note.textContent = found.length
          ? `ההצעות מגיעות מ-${found.length} הכתובות שבאנשי הקשר שלך בגוגל. הן נקראות עכשיו ולא נשמרות ברשת.`
          : 'באנשי הקשר שלך בגוגל לא נמצאו כתובות, אז מקלידים שם, פסיק וכתובת.';
        suggest();
      } else {
        note.textContent = CONTACT_PROBLEMS[problem] ?? 'לא הצלחנו לקרוא את אנשי הקשר מגוגל. אפשר להקליד שם, פסיק וכתובת.';
      }
    } catch {
      note.textContent = 'לא הצלחנו לקרוא את אנשי הקשר מגוגל. אפשר להקליד שם, פסיק וכתובת.';
    }
    note.hidden = false;
  }

  box.addEventListener('focus', load);
  box.addEventListener('input', suggest);
  box.addEventListener('blur', hide);
  box.addEventListener('keydown', (e) => {
    if (!shown.length) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      active = (active + (e.key === 'ArrowDown' ? 1 : shown.length - 1)) % shown.length;
      mark();
    } else if (e.key === 'Enter' || e.key === 'Tab') {
      e.preventDefault();
      pick(shown[active]);
    } else if (e.key === 'Escape') {
      hide();
    }
  });
  return { list, note };
}

async function adminPage() {
  const paint = painter();
  const { usage, users, posts, comments, members, emailInvites, mailer, defaultNote, openSignup: open, lettersToday, lettersLimit } = await api('/admin/overview');
  const gb = (bytes) => (bytes / 1024 ** 3).toFixed(2);
  const result = el('div');

  // The members, newest first, with how each one came in. Someone who turns out to be a nuisance
  // is blocked here: logged out everywhere, and not let back in until the admin says so.
  const HOW = {
    'invite-link': 'הזמנה בקישור', 'invite-email': 'הזמנה במייל', 'invite-google': 'הזמנה, כניסה עם Google',
    google: 'הצטרפות עצמית עם Google', letter: 'הצטרפות עצמית במייל',
  };
  function memberRow(member) {
    const row = () => {
      const note = [format({ day: 'numeric', month: 'short', year: 'numeric' }).format(member.joinedAt), HOW[member.joinedHow] ?? 'מהימים הראשונים', member.email].filter(Boolean).join(' · ');
      const toggle = member.bot || member.id === me.id ? null : el('button', {
        className: `plain small${member.blockedAt ? '' : ' danger'}`,
        type: 'button',
        onclick: async () => {
          const who = member.name || 'החשבון הזה';
          if (!member.blockedAt && !await ask(`לחסום את ${who}? החשבון ינותק מכל המכשירים ולא יוכל להיכנס. מה שנכתב נשאר.`, 'חסימה')) return;
          try {
            ({ blockedAt: member.blockedAt } = await api(`/admin/members/${member.id}/blocked`, { method: 'PUT', body: { blocked: !member.blockedAt } }));
            shown.replaceWith(shown = row());
          } catch (err) {
            tell(err.message);
          }
        },
      }, member.blockedAt ? 'ביטול החסימה' : 'חסימה');
      const line = personNoted({ ...member, name: member.name || 'עוד לא בחר שם' }, note,
        member.blockedAt ? el('span', { className: 'chip public' }, 'חסום') : null,
        member.blockedAt ? null : el('button', { className: 'plain small', type: 'button', onclick: () => invite(member.id) }, 'קישור כניסה חדש'),
        toggle);
      if (member.blockedAt) line.classList.add('blocked');
      return line;
    };
    let shown = row();
    return shown;
  }

  async function invite(userId) {
    const { link: url } = await api('/admin/invites', { method: 'POST', body: { userId } });
    const copy = el('button', { type: 'button' }, navigator.share ? 'שליחה' : 'העתקה');
    copy.addEventListener('click', () => shareLink(url, copy));
    result.replaceChildren(
      el('input', { type: 'text', readOnly: true, value: url, dir: 'ltr' }),
      el('p', { className: 'note' }, 'הקישור עובד פעם אחת, במשך שבוע. שלחו אותו רק לאדם שהוא מיועד לו.'),
      el('div', { className: 'row' }, copy));
  }

  // An invitation is a letter from a friend, so it leaves from the admin's own Gmail: by
  // itself once they connected it for sending, and otherwise by their hand. Each line of the
  // box is one person: a name, a comma, an address.
  const people = el('textarea', { className: 'invite-lines', id: 'invite-people', placeholder: 'דנה כהן, dana@gmail.com', dir: 'rtl', rows: 3, required: true });
  const completion = mailer?.contacts ? completeFromContacts(people) : null;
  const note = el('textarea', { className: 'invite-note', dir: 'rtl', rows: 4, maxLength: 1500, ariaLabel: 'מה לכתוב במכתב' });
  const NOTE_KEY = 'invite-note';
  try {
    note.value = localStorage.getItem(NOTE_KEY) || defaultNote;
  } catch {
    note.value = defaultNote;
  }
  const sent = el('div', { className: 'invite-results' });
  const pendingBox = el('div');
  let sending = !!mailer;

  function letter({ name, email, typed = email, subject, text, sent: went, sendProblem }) {
    const query = (pairs) => new URLSearchParams(pairs).toString().replace(/\+/g, '%20');
    const copy = el('button', { className: 'plain', type: 'button' }, 'העתקת המכתב');
    copy.addEventListener('click', async () => {
      await navigator.clipboard.writeText(text);
      copy.textContent = 'הועתק';
    });
    const byHand = el('span', { className: 'row' },
      el('a', { className: 'send', target: '_blank', rel: 'noopener', href: `https://mail.google.com/mail/?${query({ view: 'cm', fs: '1', to: typed, su: subject, body: text })}` }, 'פתיחה ב-Gmail'),
      el('a', { className: 'other', href: `mailto:${encodeURIComponent(typed)}?${query({ subject, body: text })}` }, 'תוכנת מייל אחרת'),
      copy);
    const problem = sendProblem === 'expired' ? 'גוגל כבר לא מכבד את החיבור לשליחה, אז המכתב לא נשלח. חברו את ה-Gmail מחדש, או שלחו ביד:'
      : sendProblem ? 'השליחה נכשלה. אפשר לנסות שוב ב"מכתב חדש", או לשלוח ביד:' : null;
    return el('div', { className: `invite-letter${went ? ' went' : ''}` },
      el('div', { className: 'row spread' },
        el('span', {}, el('strong', { dir: 'auto' }, name || typed), name ? el('span', { className: 'muted', dir: 'ltr' }, ` ${typed}`) : null),
        went ? el('span', { className: 'chip friends' }, icon('check'), 'נשלח') : problem ? null : byHand),
      problem ? el('p', { className: 'error' }, problem) : null,
      problem ? byHand : null,
      went ? null : el('pre', { className: 'letter-text', dir: 'rtl' }, text));
  }

  async function inviteByEmail(line) {
    const parts = line.split(/[,\t;<>]+/).map((part) => part.trim()).filter(Boolean);
    const email = parts.find((part) => part.includes('@'));
    if (!email) throw new Error(`בשורה "${line}" אין כתובת מייל`);
    const invite = await api('/admin/email-invites', { method: 'POST', body: { email, name: parts.filter((part) => part !== email).join(' '), note: note.value.trim() } });
    return { ...invite, typed: email };
  }

  function outcome(results) {
    const went = results.filter((invite) => invite.sent).length;
    const waiting = results.some((invite) => !invite.sent);
    const lines = [];
    if (went) lines.push(went === 1 ? `המכתב נשלח מ-${mailer.address}.` : `${went} מכתבים נשלחו מ-${mailer.address}.`);
    if (waiting) lines.push('לחיצה על "פתיחה ב-Gmail" פותחת מכתב מוכן, ונשאר רק לשלוח. את הקישור אי אפשר להציג שוב אחר כך, רק ליצור חדש.');
    if (results.some((invite) => invite.sendProblem === 'expired')) sending = false;
    return lines.length ? el('p', { className: 'note' }, lines.join(' ')) : null;
  }

  const submit = el('button', { type: 'submit' }, sending ? 'שליחת ההזמנות' : 'יצירת הזמנות');
  const emailForm = el('form', {
    onsubmit: async (e) => {
      e.preventDefault();
      submit.disabled = true;
      try {
        localStorage.setItem(NOTE_KEY, note.value.trim() === defaultNote ? '' : note.value.trim());
      } catch {
        // The letter is simply not remembered on this device.
      }
      sent.replaceChildren();
      const left = [];
      const results = [];
      for (const line of people.value.split('\n').map((text) => text.trim()).filter(Boolean)) {
        try {
          results.push(await inviteByEmail(line));
          sent.append(letter(results.at(-1)));
        } catch (err) {
          left.push(line);
          sent.append(el('p', { className: 'error' }, `${line}: ${err.message}`));
        }
      }
      people.value = left.join('\n');
      const summary = outcome(results);
      if (summary) sent.prepend(summary);
      submit.disabled = false;
      if (!sending && mailer) return route();
      showPending((await api('/admin/overview')).emailInvites);
    },
  }, el('div', { className: 'field' },
    el('label', { htmlFor: 'invite-people' }, completion ? 'מוזמנים: מתחילים להקליד שם או כתובת ובוחרים מהרשימה. שורה לכל אחד' : 'מוזמנים: שם, פסיק, כתובת. שורה לכל אחד'),
    el('div', { className: 'suggest-wrap' }, people, completion?.list), completion?.note),
  el('label', { className: 'field' }, el('span', {}, 'מה לכתוב להם. הפנייה בשם, הסרטון, הקישור האישי והחתימה נוספים לבד'), note),
  el('div', { className: 'row' }, submit));

  // Sending in the admin's name needs their permission, once. Only sending is asked for.
  const connection = !googleLogin ? null : mailer
    ? el('div', { className: 'mailer' },
      el('div', { className: 'row mailer' }, el('span', { className: 'chip friends' }, icon('check'), 'שליחה אוטומטית'),
        mailer.contacts ? el('span', { className: 'chip friends' }, icon('check'), 'השלמת כתובות') : null,
        el('span', { className: 'muted' }, 'המכתבים יוצאים מ-', el('span', { dir: 'ltr' }, mailer.address), '.'),
        el('button', {
          className: 'plain',
          type: 'button',
          onclick: async () => {
            if (!await ask('להפסיק לשלוח מה-Gmail שלך? ההרשאה תימחק כאן ותבוטל בגוגל. אפשר יהיה לחבר שוב.', 'ניתוק')) return;
            await api('/admin/mailer', { method: 'DELETE' });
            route();
          },
        }, 'ניתוק')),
      mailer.contacts ? null : el('div', { className: 'row' }, googleButton('/api/auth/google?mail=1', 'חיבור מחדש, עם השלמת כתובות')),
      mailer.contacts ? null : el('p', { className: 'note' }, 'החיבור הנוכחי מרשה רק לשלוח. חיבור מחדש מוסיף רשות לקרוא את אנשי הקשר שלך בגוגל, כדי שכתובת תשלים את עצמה בזמן ההקלדה. אנשי הקשר לא נשמרים ברשת.'))
    : el('div', { className: 'mailer' },
      el('div', { className: 'row' }, googleButton('/api/auth/google?mail=1', 'חיבור Gmail לשליחה אוטומטית')),
      el('p', { className: 'note' }, 'אחרי החיבור ההזמנות נשלחות מהכתובת שלך בלי לפתוח את Gmail, וכתובת משלימה את עצמה מאנשי הקשר שלך בזמן ההקלדה. מבקשים מגוגל רשות לשלוח ורשות לקרוא את אנשי הקשר, לא את המיילים. אנשי הקשר לא נשמרים ברשת, ובמסך של גוגל אפשר לסמן רק את השליחה. עד אז נוצר מכתב מוכן שפותחים ושולחים ביד.'));

  function showPending(list) {
    pendingBox.replaceChildren(...(list.length ? [el('h2', {}, `הוזמנו ועוד לא נכנסו (${list.length})`)] : []), ...list.map((item) => el('div', { className: 'person' },
      el('span', {}, item.name ? el('span', { dir: 'auto' }, `${item.name} · `) : null, el('span', { dir: 'ltr' }, item.email)),
      el('div', { className: 'row' },
        el('button', {
          className: 'plain',
          type: 'button',
          title: 'קישור חדש במקום הקודם, במכתב חדש',
          onclick: async () => {
            try {
              const again = await api('/admin/email-invites', { method: 'POST', body: { email: item.email, name: item.name ?? '', note: note.value.trim() } });
              sent.replaceChildren(...[outcome([again]), letter(again)].filter(Boolean));
              sent.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
            } catch (err) {
              tell(err.message);
            }
          },
        }, 'מכתב חדש'),
        el('button', {
          className: 'plain danger',
          type: 'button',
          onclick: async () => {
            if (!await ask(`לבטל את ההזמנה של ${item.name || item.email}? הקישור שנשלח יפסיק לעבוד.`, 'ביטול ההזמנה')) return;
            await api(`/admin/email-invites/${encodeURIComponent(item.email)}`, { method: 'DELETE' });
            showPending(list.filter((other) => other !== item));
          },
        }, 'ביטול')))));
  }
  showPending(emailInvites);

  paint(
    el('section', { className: 'card' },
      el('h1', {}, 'ניהול'),
      el('p', { className: 'muted' }, `${users} משתמשים · ${posts} פוסטים · ${comments} תגובות`),
      el('p', { className: 'muted' }, el('span', { className: `chip ${open ? 'friends' : 'public'}` }, open ? 'ההרשמה פתוחה' : 'ההרשמה סגורה'), ' ',
        open ? 'כל אחד יכול לפתוח חשבון עם Google או עם המייל שלו. סוגרים במשתנה OPEN_SIGNUP בהגדרות הפריסה.'
          : 'נכנסים רק בהזמנה. פותחים במשתנה OPEN_SIGNUP בהגדרות הפריסה.'),
      meter('אחסון תמונות', usage.bytes, usage.storageLimit, `${gb(usage.bytes)} מתוך ${gb(usage.storageLimit)}GB`),
      meter('העלאות ב-24 השעות האחרונות', usage.today, usage.uploadLimit, `${usage.today} מתוך ${usage.uploadLimit}`),
      meter('מכתבי כניסה ב-24 השעות האחרונות', lettersToday, lettersLimit, `${lettersToday} מתוך ${lettersLimit}`),
      mailer ? null : el('p', { className: 'note' }, 'מכתבי כניסה (למי שמבקש קישור במסך הכניסה) יוצאים מה-Gmail שמחובר למטה. בלי חיבור נשארת רק כניסה עם Google.')),
    el('section', { className: 'card' },
      el('h2', {}, 'הזמנה במייל'),
      el('p', { className: 'muted' }, 'כל מוזמן מקבל ממך מכתב עם קישור אישי ועם סרטון ההסבר. מי שהוזמן בכתובת של Google יכול גם להיכנס ישר עם Google, והתמונה שלו מגיעה משם.'),
      connection, emailForm, sent, pendingBox),
    el('section', { className: 'card' },
      el('h2', {}, 'הזמנה בקישור, בלי מייל'),
      el('p', { className: 'muted' }, 'למי שמעדיפים וואטסאפ. בלי כתובת אי אפשר להיכנס עם Google עד שמחברים אותו מהדף האישי.'),
      el('div', { className: 'row' }, el('button', { type: 'button', onclick: () => invite() }, 'יצירת קישור הזמנה')),
      result),
    el('section', { className: 'card people members' },
      el('h2', {}, `חברי הרשת (${members.length}), החדשים קודם`),
      el('p', { className: 'note flush-top' }, 'ליד כל אחד: מתי ואיך הגיע, והכתובת שלו. חסימה מנתקת מכל המכשירים ומונעת כניסה. מה שנכתב נשאר.'),
      ...members.map(memberRow)));
}

function promise(picture, title, text) {
  return el('li', {}, el('span', { className: 'promise-icon' }, icon(picture)), el('div', {}, el('strong', {}, title), ...[text].flat()));
}

function steps(...items) {
  return el('ol', { className: 'app-steps' }, ...items.map((item) => el('li', {}, ...[item].flat())));
}

function androidSteps() {
  return el('section', { className: 'card app-way' },
    el('h2', {}, icon('phone'), 'אנדרואיד'),
    el('a', { className: 'button-link', href: APK, download: 'free-network.apk' }, icon('download'), 'הורדת האפליקציה'),
    el('p', { className: 'note' }, `גרסה ${APP_VERSION}, קובץ קטן (פחות ממגה). צריך Chrome בטלפון, והוא נמצא כמעט בכל אנדרואיד.`),
    steps(
      'לוחצים על "הורדת האפליקציה" למעלה.',
      'פותחים את הקובץ שירד, מההודעה שקופצת או מתיקיית ההורדות.',
      ['אם הטלפון שואל, מאשרים לדפדפן ', el('strong', {}, 'להתקין אפליקציות לא מוכרות'), ' וחוזרים אחורה.'],
      ['לוחצים ', el('strong', {}, 'התקנה'), '. אם מופיעה אזהרה של Play Protect, לוחצים "פרטים נוספים" ואז "להתקין בכל זאת".'],
      ['פותחים את ', el('strong', {}, 'הרשת החופשית'), ' ממסך הבית, ונכנסים.']),
    el('p', { className: 'note' }, 'האזהרות מופיעות כי האפליקציה לא בחנות של גוגל. היא רק פותחת את הרשת במסך מלא, ומי שמחובר ב-Chrome מחובר גם בה.'));
}

function iosSteps() {
  return el('section', { className: 'card app-way' },
    el('h2', {}, icon('phone'), 'אייפון'),
    el('p', { className: 'flush' }, 'באייפון לא מורידים כלום: מוסיפים את הרשת למסך הבית, והיא נפתחת משם כמו אפליקציה, במסך מלא.'),
    steps(
      ['פותחים את הרשת ב-', el('strong', {}, 'Safari'), '.'],
      ['לוחצים על כפתור השיתוף ', el('span', { className: 'inline-icon' }, icon('share')), '. בגרסאות חדשות הוא בתפריט ', el('strong', {}, '⋯'), ' שליד הכתובת.'],
      ['גוללים ובוחרים ', el('strong', {}, 'הוספה למסך הבית'), ' ', el('span', { className: 'inline-icon' }, icon('square')), '.'],
      ['לוחצים ', el('strong', {}, 'הוסף'), '. האייקון של הרשת מופיע במסך הבית.'],
      'פותחים את הרשת מהאייקון החדש, ונכנסים.'),
    el('p', { className: 'note' }, 'אם האפליקציה מבקשת להתחבר, נכנסים עם Google, או עם הקישור שבמייל ההזמנה.'));
}

// What there is to know once the app is on the phone. A phone gets the lines that fit it.
function appUse() {
  const android = PHONE !== 'ios';
  return el('section', { className: 'card app-use' },
    el('h2', {}, 'איך משתמשים'),
    el('ul', { className: 'promises' },
      promise('user', 'נכנסים פעם אחת', 'עם Google, או עם הקישור האישי שבמייל ההזמנה. מאז האפליקציה זוכרת אותך.'),
      promise('home', 'התפריט בתחתית המסך', 'בית הוא הפיד של החברים. לידו התראות, הודעות פרטיות, העדכון, הדף שלך, החברים והגלובוס.'),
      promise('bell', 'התראות', 'בלשונית "התראות" לוחצים "הפעלת התראות" ומאשרים כשהטלפון שואל. מאז מגיעה התראה כשמגיבים לך או כותבים לך, גם כשהאפליקציה סגורה.'),
      android ? promise('link', 'קישורים נפתחים באפליקציה', 'קישור לרשת שמגיע במייל או בוואטסאפ נפתח ישר בה.') : null,
      promise('check', 'אין מה לעדכן', android
        ? 'האפליקציה מציגה תמיד את הרשת כפי שהיא עכשיו. רק לעיתים רחוקות יוצאת גרסה חדשה של האפליקציה עצמה, והיא תופיע בדף הזה.'
        : 'האייקון מציג תמיד את הרשת כפי שהיא עכשיו.'),
      promise('trash', 'הסרה', 'מסירים כמו כל אפליקציה. החשבון, הפוסטים וההודעות נשארים ברשת.')));
}

function appPage() {
  const ways = PHONE === 'android' ? [androidSteps()] : PHONE === 'ios' ? [iosSteps()] : [androidSteps(), iosSteps()];
  // On a computer the page is easiest to carry to the phone through its camera.
  const scan = PHONE ? null : el('section', { className: 'card app-scan' },
    el('img', { src: '/app-qr.svg', alt: 'קוד לסריקה שמוביל לדף הזה', width: 148, height: 148 }),
    el('div', {}, el('h2', {}, 'מתחילים מהטלפון'),
      el('p', { className: 'flush' }, 'מכוונים את מצלמת הטלפון אל הקוד, והדף הזה נפתח בו. אפשר גם להקליד בדפדפן של הטלפון:'),
      el('p', { className: 'app-address', dir: 'ltr' }, `${location.host}/app`)));
  const installed = !INSTALLED ? null : el('section', { className: 'card app-way' },
    el('h2', {}, icon('check'), 'האפליקציה מותקנת, ואתם בתוכה'),
    ...(PHONE === 'android' ? [
      el('p', { className: 'flush' }, `הגרסה האחרונה היא ${APP_VERSION}, והיא זו שהוסיפה התראות. מי שהתקין לפניה מוריד ומתקין שוב, מעל הקיימת. שום דבר לא נמחק.`),
      el('a', { className: 'button-link', href: APK, download: 'free-network.apk' }, icon('download'), `הורדת גרסה ${APP_VERSION}`)] : []));
  app.replaceChildren(...[el('section', { className: 'hero app-hero' },
    el('img', { src: '/icon-192.png', alt: '' }),
    el('h1', {}, 'הרשת בטלפון'),
    el('p', {}, 'אייקון במסך הבית, נפתח במסך מלא, עם התראות. בלי חנות אפליקציות ובלי לחפש את הכתובת.')),
  scan,
  installed,
  ...(INSTALLED ? [] : ways),
  appUse(),
  me ? null : el('p', { className: 'feed-rule' }, el('a', { href: '/' }, 'לדף הכניסה'))].filter(Boolean));
}

// A small card above the feed, on a phone that does not run the app yet, until it is put away.
function appHint() {
  let hidden = true;
  try {
    hidden = !!localStorage.getItem(APP_HINT_KEY);
  } catch {}
  if (!PHONE || INSTALLED || hidden) return null;
  const card = el('aside', { className: 'card app-hint' },
    el('span', { className: 'promise-icon' }, icon('phone')),
    el('div', {}, el('strong', {}, 'הרשת כאפליקציה'),
      el('span', { className: 'muted' }, PHONE === 'android' ? 'הורדה קטנה, ואייקון במסך הבית.' : 'אייקון במסך הבית, בשלושה צעדים.')),
    el('div', { className: 'app-hint-actions' },
      link('/app', 'איך?'),
      el('button', {
        className: 'plain',
        type: 'button',
        onclick: () => {
          try {
            localStorage.setItem(APP_HINT_KEY, '1');
          } catch {}
          card.remove();
        },
      }, 'לא עכשיו')));
  return card;
}

// The door: joining and coming back, on one card. Google first, because it takes one press, and
// a link by mail under it for any address. When the door is closed, only members get in.
function loginPage() {
  const email = el('input', { type: 'email', required: true, placeholder: 'כתובת מייל', dir: 'ltr', autocomplete: 'email', ariaLabel: 'כתובת מייל' });
  const message = el('p', { className: 'muted entry-message', hidden: true });
  const submit = el('button', { type: 'submit' }, 'שליחת קישור');
  const googleGo = googleLogin ? googleButton('/api/auth/google', '') : null;
  const intro = el('p', { className: 'entry-intro' });
  const terms = el('p', { className: 'note entry-terms' }, 'בהצטרפות מאשרים את ', el('a', { href: '/privacy' }, 'הפרטיות והתנאים'), ' של הרשת. ', el('span', { className: 'nowrap' }, 'מגיל 14.'));
  let joining = openSignup;

  // One screen, two wordings: the person chooses whether they are new here or coming back.
  const segments = openSignup ? el('div', { className: 'segments', role: 'tablist' }) : null;
  const segment = (label, join) => el('button', {
    className: 'segment', type: 'button', role: 'tab', ariaSelected: String(join === joining),
    onclick: () => { joining = join; wordIt(); },
  }, label);
  function wordIt() {
    if (segments) {
      segments.replaceChildren(segment('הצטרפות לרשת', true), segment('כניסה', false));
    }
    intro.textContent = joining
      ? 'חשבון חדש נפתח עם המייל שלך, בלי סיסמה. בלי פרסומות, בלי מכירת מידע, והפיד הוא רק מה שהחברים כתבו.'
      : openSignup ? 'כניסה לחשבון שכבר יש לך, מכל מכשיר.' : 'הרשת נמצאת כרגע בהזמנה בלבד. נכנסים עם הקישור האישי שבמייל ההזמנה, או עם חשבון Google של הכתובת שאליה היא נשלחה.';
    if (googleGo) googleGo.lastChild.textContent = joining ? 'הצטרפות עם Google' : 'כניסה עם Google';
    submit.textContent = joining ? 'הצטרפות בקישור למייל' : 'שליחת קישור כניסה';
    terms.hidden = !joining;
    message.hidden = true;
  }
  wordIt();

  const mail = !emailLogin ? null : el('form', {
    className: 'entry-mail',
    onsubmit: async (e) => {
      e.preventDefault();
      submit.disabled = true;
      try {
        const { devLink } = await api('/auth/request', { method: 'POST', body: { email: email.value } });
        const typed = email.value.trim();
        message.replaceChildren(openSignup
          ? `שלחנו קישור ל-${typed}. הוא עובד שעה, פעם אחת. אם הוא לא הגיע תוך כמה דקות, כדאי להסתכל גם בספאם.`
          : `אם הכתובת ${typed} שייכת לחבר ברשת, נשלח אליה עכשיו קישור כניסה. כדאי להסתכל גם בספאם.`);
        if (devLink) message.append(' ', el('a', { href: devLink }, 'קישור כניסה (מצב פיתוח)'));
      } catch (err) {
        message.textContent = err.message;
      }
      message.hidden = false;
      submit.disabled = false;
    },
  },
  googleGo ? el('p', { className: 'entry-or' }, el('span', {}, 'או עם קישור למייל, לכל כתובת')) : el('p', { className: 'entry-or' }, el('span', {}, 'עם קישור למייל, בלי סיסמה')),
  el('div', { className: 'entry-row' }, email, submit),
  message);

  app.replaceChildren(el('section', { className: 'hero' },
    el('img', { src: '/favicon.svg', alt: '' }),
    el('h1', {}, 'השכונה שלך, בלי הרעש'),
    el('p', {}, 'רשת חברתית לחברים ולשכנים, שלא מנסה למכור לך כלום.')),
  el('section', { className: 'card entry' },
    segments ?? el('h2', { className: 'entry-title' }, 'כניסה'),
    intro,
    googleGo ? el('div', { className: 'row entry-google' }, googleGo) : null,
    mail,
    !googleGo && !mail ? el('p', { className: 'note' }, 'הכניסה עוד לא הוגדרה בעותק הזה של הרשת.') : null,
    terms),
  el('ul', { className: 'promises' },
    promise('eye', 'החברים שלך באמת יראו', 'כל פוסט מגיע לפיד של כל החברים, בלי סינון.'),
    promise('comment', 'כל התגובות, לפי הסדר', 'בלי "הרלוונטיות ביותר" ובלי תגובות שנעלמות.'),
    promise('leaf', 'בלי פרסומות', 'פרויקט ללא מטרות רווח, שיעבור לעמותה. אין מי שמרוויח מהזמן שלך.')),
  el('p', { className: 'feed-rule' }, el('a', { href: '/intro' }, 'סרטון קצר: מה זה ולמה'), ' · ', el('a', { href: '/why' }, 'למה בכלל צריך רשת חדשה?'),
    ' · ', el('a', { href: '/privacy' }, 'פרטיות ותנאים'),
    INSTALLED ? null : ' · ', INSTALLED ? null : link('/app', 'אפליקציה לטלפון')));
}

function welcomeFlag(value) {
  try {
    if (value === true) sessionStorage.setItem(WELCOME_KEY, '1');
    if (value === false) sessionStorage.removeItem(WELCOME_KEY);
    return sessionStorage.getItem(WELCOME_KEY) === '1';
  } catch {
    return false;
  }
}

// The first screen of a new member: the name they will go by, their picture, and where to
// learn what this place is. Whoever was invited by name only has to confirm it.
function welcomePage() {
  const name = el('input', { type: 'text', required: true, maxLength: 60, placeholder: 'השם שיוצג לאחרים', value: me.name ?? '', dir: 'auto' });
  const error = el('p', { className: 'error', hidden: true });
  const first = (me.name ?? '').trim().split(/\s+/)[0];
  const face = avatar(me, { large: true });
  const google = googleLogin && !me.googleLinked
    ? el('div', { className: 'welcome-google' },
      googleButton('/api/auth/google?link=1', me.avatar ? 'חיבור חשבון Google' : 'להביא את התמונה מ-Google'),
      el('p', { className: 'note' }, 'חיבור החשבון מאפשר גם להיכנס מכל מכשיר בלחיצה. אנחנו מקבלים מגוגל רק שם, כתובת ותמונה.'))
    : null;
  app.replaceChildren(el('form', {
    className: 'card welcome',
    onsubmit: async (e) => {
      e.preventDefault();
      try {
        if (name.value.trim() !== me.name) await api('/me', { method: 'PUT', body: { name: name.value } });
        welcomeFlag(false);
        // Someone with nobody here yet goes to find their first friends; everyone else to the feed.
        const { friends, incoming } = await api('/friends');
        if (!friends.length && !incoming.length) history.replaceState(null, '', '/friends');
        await start();
      } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
      }
    },
  },
  el('h1', { dir: 'auto' }, first ? `ברוכים הבאים, ${first}` : 'ברוכים הבאים'),
  el('p', { className: 'muted' }, 'הרשת החופשית היא רשת חברתית בלי פרסומות ובלי בעלים שמרוויחים ממנה. ',
    el('a', { href: '/intro', target: '_blank' }, 'סרטון קצר מסביר מה זה ולמה.')),
  me.name ? el('div', { className: 'welcome-face' }, ...editablePicture('avatar', 'בחירת תמונת פרופיל', face, error),
    el('p', { className: 'note' }, me.avatar ? 'זו התמונה שלך. לחיצה עליה מחליפה אותה.' : 'בינתיים התמונה שלך מצוירת מהשם הפרטי. לחיצה עליה מעלה תמונה אחרת.')) : null,
  me.name ? google : null,
  el('label', { className: 'field' }, el('span', {}, 'השם שיוצג לאחרים'), name),
  el('div', { className: 'row' }, el('button', { type: 'submit' }, 'כניסה לרשת')), error,
  el('p', { className: 'note' }, 'אחרי זה מחפשים חברים לפי שם. בכניסה מאשרים את ', el('a', { href: '/privacy', target: '_blank' }, 'הפרטיות והתנאים'), '.'),
  // Someone who already has an account and got here through an old link, on another device.
  googleLogin && !me.name ? el('p', { className: 'note welcome-other' }, 'כבר יש לך חשבון ברשת? ',
    el('a', { href: '/api/auth/google' }, 'כניסה עם Google'), ' תפתח אותו במקום ליצור חדש.') : null));
}

async function logout() {
  await api('/auth/logout', { method: 'POST' });
  try {
    localStorage.setItem(LOGGED_OUT, '1');
  } catch {}
  me = null;
  seenUpTo = undefined;
  go('/login');
  renderNav();
}

async function refreshMe() {
  ({ user: me } = await api('/me'));
  renderNav();
}

// Asks for the counts again, and redraws the menu only when one of them moved.
async function pulse() {
  const before = me;
  const { user } = await api('/me');
  if (!before || me !== before) return;
  me = user;
  const moved = user?.unreadMessages !== before.unreadMessages;
  const told = user?.notices !== before.notices;
  if (!user || moved || told || user.friendRequests !== before.friendRequests) renderNav();
  // Notifications this device still shows about things already read, here or on another device,
  // are taken down on every pulse: Ori's phone kept a message notification after he had read the
  // message (22/12/2026), because the conversation was marked read before the page tried.
  if (user) {
    if (!user.unreadMessages && !user.notices) closeShownNotifications();
    else if (!user.unreadMessages) closeShownNotifications((path) => path.startsWith('/messages/'));
    else if (!user.notices) closeShownNotifications((path) => !path.startsWith('/messages/'));
  }
  // A session that ended shows the page again the way a visitor sees it.
  if (!user) route();
  else {
    if (moved) document.dispatchEvent(new CustomEvent('unread'));
    if (told && user.notices) document.dispatchEvent(new CustomEvent('notices'));
  }
}

function renderNav() {
  const why = el('a', { href: '/why' }, labelled('info', 'למה אנחנו'));
  // A phone's bottom bar has no room for every page, so there "why" moves to the top bar.
  const topWhy = document.getElementById('top-why');
  if (!topWhy.firstChild) topWhy.append(icon('info'));
  topWhy.hidden = !me;
  // The way to the app is always in sight, until the page runs inside it: in the menu on a
  // computer, and at the top of the screen on a phone.
  const topApp = document.getElementById('top-app');
  if (!topApp.firstChild) {
    topApp.append(icon('download'), 'אפליקציה');
    topApp.addEventListener('click', (e) => {
      e.preventDefault();
      go('/app');
    });
  }
  topApp.hidden = INSTALLED;
  const getApp = INSTALLED ? null : link('/app', labelled('phone', 'אפליקציה'));
  getApp?.classList.add('desktop-only');
  if (!me) {
    document.title = TITLE;
    badge(0);
    nav.replaceChildren(...[why, getApp, link('/login', labelled('user', 'כניסה'))].filter(Boolean));
    markNav();
    return;
  }
  // On a phone the bottom bar is full, so the admin reaches their screen from their own page.
  const admin = me.admin ? link('/admin', labelled('shield', 'ניהול')) : null;
  const prefs = link('/settings', labelled('settings', 'העדפות'));
  prefs.classList.add('desktop-only');
  admin?.classList.add('desktop-only');
  const mine = me.name ? link(`/u/${me.id}`, labelled('user', 'הדף שלי')) : null;
  const home = link('/', labelled('home', 'בית'));
  const friends = link('/friends', labelled('users', 'חברים'));
  if (me.friendRequests) {
    friends.classList.add('has-count');
    friends.append(el('span', { className: 'count', ariaLabel: `${me.friendRequests} בקשות חברות` }, String(me.friendRequests)));
  }
  why.classList.add('desktop-only');
  const mail = link('/messages', labelled('chat', 'הודעות'));
  if (me.unreadMessages) {
    mail.classList.add('has-count');
    mail.append(el('span', { className: 'count', ariaLabel: `${me.unreadMessages} הודעות שלא נקראו` }, String(me.unreadMessages)));
  }
  const bell = link('/notices', labelled('bell', 'התראות'));
  if (me.notices) {
    bell.classList.add('has-count');
    bell.append(el('span', { className: 'count', ariaLabel: `${me.notices} התראות חדשות` }, String(me.notices)));
  }
  // Everything that waits for the member: on the tab of the browser and on the icon of the app.
  const waiting = me.unreadMessages + me.notices;
  document.title = waiting ? `(${waiting}) ${TITLE}` : TITLE;
  badge(waiting);
  // Nothing waits, so whatever the tray still shows is old news.
  if (!waiting) closeShownNotifications();
  const world = link('/globe', labelled('globe', 'גלובוס'));
  const groups = link('/groups', labelled('group', 'קבוצות'));
  groups.classList.add('desktop-only');
  const news = link('/update', labelled('sun', 'העדכון'));
  nav.replaceChildren(...[home, bell, mail, news, mine, friends, groups, world, prefs, admin, getApp, why, el('button', {
    className: 'plain desktop-only',
    type: 'button',
    onclick: logout,
  }, labelled('logout', 'יציאה'))].filter(Boolean));
  markNav();
}

function markNav() {
  const here = location.pathname;
  for (const item of nav.querySelectorAll('a')) {
    item.classList.toggle('active', item.pathname === here || (item.pathname === '/messages' && here.startsWith('/messages/'))
      || (item.pathname === '/groups' && here.startsWith('/g/')));
  }
}

function skeleton() {
  return el('div', { className: 'skeleton', ariaHidden: 'true' }, ...[0, 1, 2].map(() => el('div', { className: 'card' },
    el('div', { className: 'bone head-bone' }), el('div', { className: 'bone' }), el('div', { className: 'bone short' }))));
}

async function route() {
  markNav();
  leavePage?.();
  leavePage = null;
  routeTurn++;
  const paint = painter();
  const path = location.pathname;
  const arriving = path !== shownPath;
  // Only a move to another page gets the placeholder and the entrance. A refresh in place stays still.
  app.classList.toggle('arriving', arriving);
  const waiting = arriving ? setTimeout(() => paint(skeleton()), 160) : null;
  const post = location.pathname.match(/^\/p\/(\d+)$/);
  const profile = location.pathname.match(/^\/u\/(\d+)$/);
  const friendsOf = location.pathname.match(/^\/u\/(\d+)\/friends$/);
  const messages = location.pathname.match(/^\/messages(?:\/(\d+))?$/);
  const group = location.pathname.match(/^\/g\/(\d+)(\/files)?$/);
  try {
    await show(post, profile, messages, friendsOf, group);
  } catch (err) {
    paint(el('div', { className: 'card empty' }, el('p', { className: 'error' }, err.message),
      el('div', { className: 'row center' }, el('button', { className: 'ghost', type: 'button', onclick: route }, 'לנסות שוב'))));
  } finally {
    clearTimeout(waiting);
    if (!paint.stale()) shownPath = path;
  }
}

async function show(post, profile, messages, friendsOf, group) {
  if (post) await postPage(post[1]);
  else if (location.pathname === '/app') appPage();
  else if (!me) loginPage();
  else if (!me.name || welcomeFlag()) welcomePage();
  else if (profile) await profilePage(profile[1]);
  else if (friendsOf) await friendsOfPage(friendsOf[1]);
  else if (messages) await messagesPage(messages[1]);
  else if (location.pathname === '/notices') await noticesRoute();
  else if (location.pathname === '/friends') await friendsPage();
  else if (location.pathname === '/groups') await groupsPage();
  else if (group) await groupPage(group[1], !!group[2]);
  else if (location.pathname === '/globe') await globePage();
  else if (location.pathname === '/update') updatePage();
  else if (location.pathname === '/settings') settingsPage();
  else if (location.pathname === '/admin') await adminPage();
  else await feedPage();
}

async function start() {
  const token = new URLSearchParams(location.hash.slice(1)).get('token');
  let linkFailed = null;
  if (token) {
    history.replaceState(null, '', '/');
    try {
      if ((await api('/auth/verify', { method: 'POST', body: { token } })).joined) welcomeFlag(true);
    } catch (err) {
      linkFailed = err.message || 'הקישור לא תקין';
    }
  }
  ({ user: me, openSignup, emailLogin, googleLogin, pushKey } = await api('/me'));
  if (me) pushKeep(pushKey, api, report).catch((err) => report(`push keep: ${err.message}`));
  if (me) {
    try {
      localStorage.removeItem(LOGGED_OUT);
    } catch {}
  }
  const cameBack = new URLSearchParams(location.search).get('google');
  // A phone that holds a nameless account from an old link is asked too: if Google vouches for
  // a member there, that account opens instead.
  const going = !me?.name && !token && !cameBack && quietGoogle();
  const opened = [token ? (linkFailed ? 'link-failed' : 'link') : null, cameBack ? `google:${cameBack}` : null, going ? 'asking-google-quietly' : null,
    me && !me.name ? 'no-name' : null].filter(Boolean).join('/') || null;
  // The device is asked a moment after the menu is drawn, which is where stale notifications are taken down.
  setTimeout(async () => reportOpen(opened, me ? await deviceNote() : null), 1500);
  if (going) return;
  // Opening an old link again is normal: someone already logged in just continues to the site.
  const google = new URLSearchParams(location.search).get('google');
  if (google) {
    history.replaceState(null, '', location.pathname);
    if (google === 'joined') welcomeFlag(true);
    if (GOOGLE_MESSAGES[google]) tell(GOOGLE_MESSAGES[google]);
  }
  // A blocked account is told so; any other failed link is simply spent or old.
  if (linkFailed && !me) {
    tell(linkFailed.includes('נחסם') ? linkFailed
      : `הקישור הזה כבר נוצל או שפג תוקפו. ${emailLogin ? 'אפשר לבקש קישור חדש במסך הכניסה.' : 'בקשו קישור כניסה חדש ממי שהזמין אתכם.'}`);
  }
  renderNav();
  if (location.pathname === '/login' && me) history.replaceState(null, '', '/');
  await route();
}

// A phone keeps the page open for days, so the count is refreshed on coming back to it.
document.addEventListener('visibilitychange', () => {
  if (document.hidden || !me) return;
  // Coming back to the page: the counts again, and when nothing waits, the tray is emptied too.
  pulse().then(() => { if (me && !(me.unreadMessages + me.notices)) closeShownNotifications(); }).catch(() => {});
});
setInterval(() => {
  if (!document.hidden && me) pulse().catch(() => {});
}, PULSE_MS);
window.addEventListener('popstate', async () => {
  await route();
  scrollTo(0, scrollByPath.get(location.pathname) ?? 0);
});
// A push that arrives while the page is being looked at is told here, in the page, and the
// counts follow at once. Pressing a notification of the device brings the page to its place.
pushListen({
  onPush: (message, shown) => {
    if (!me) return;
    pulse().catch(() => {});
    // No word is needed on the page the push leads to, or on the notices page, which shows it.
    const here = location.pathname === (message.path ?? '').split('?')[0] || (location.pathname === '/notices' && !message.tag);
    if (!shown && !document.hidden && !here && message.title) {
      toast(`${message.title}: ${message.body ?? ''}`, link(message.path ?? '/notices', 'פתיחה'));
    }
  },
  onOpen: (path) => go(path),
});
window.addEventListener('hashchange', start);
start();
