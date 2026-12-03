// Notices: everything that others did around the member, one line for each thing, the newest
// first and back to the very first. Nothing is folded into "and 5 others" and nothing is chosen
// for the reader. The same page is where a device asks to be told while the network is closed.

import { face, feelingLabel } from '/reactions.js';

const GROUPS = [['', 'הכול'], ['comments', 'תגובות'], ['feelings', 'רגשות'], ['shares', 'שיתופים'], ['mentions', 'תיוגים'], ['groups', 'קבוצות'], ['friends', 'חברויות']];
const PUSHED = [['messages', 'הודעות פרטיות'], ['comments', 'תגובות ותשובות'], ['feelings', 'רגשות, גם על הודעות'], ['shares', 'שיתופים'], ['mentions', 'תיוגים'],
  ['posts', 'פוסטים חדשים של חברים'], ['groups', 'פוסטים וקבצים בקבוצות'], ['friends', 'חברויות']];
const QUIET = [['hour', 'לשעה'], ['morning', 'עד הבוקר'], ['eight', 'ל-8 שעות']];
const BADGE = { comment: 'comment', reply: 'reply', thread: 'comment', share: 'repost', reshare: 'repost', request: 'users', accepted: 'check', joined: 'plus', mention: 'at', grouppost: 'group' };
const HINT_KEY = 'push-hint-hidden';
// Set when the member turned pushes off on this device, so that it is not turned on again by itself.
const OFF_KEY = 'push-off-here';

// ---------- Pushes to this device ----------

const supported = () => 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window;
const keyBytes = (key) => Uint8Array.from(atob(key.replace(/-/g, '+').replace(/_/g, '/')), (ch) => ch.charCodeAt(0));

let worker = null;
function pushWorker() {
  worker ??= navigator.serviceWorker.register('/sw.js');
  return worker;
}

// The subscription of this device, if it was made with the key the network signs with today.
async function subscription(key) {
  const found = await (await pushWorker()).pushManager.getSubscription();
  if (!found) return null;
  const used = new Uint8Array(found.options.applicationServerKey ?? []);
  const wanted = keyBytes(key);
  if (used.length === wanted.length && used.every((byte, i) => byte === wanted[i])) return found;
  await found.unsubscribe();
  return null;
}

// 'none': this browser cannot be pushed to. 'blocked': the person refused. 'off' and 'on'.
export async function pushState(key) {
  if (!key || !supported()) return 'none';
  if (Notification.permission === 'denied') return 'blocked';
  if (Notification.permission !== 'granted') return 'off';
  return (await subscription(key)) ? 'on' : 'off';
}

function remember(key, value) {
  try {
    if (value === undefined) return !!localStorage.getItem(key);
    if (value) localStorage.setItem(key, '1');
    else localStorage.removeItem(key);
  } catch {
    // A browser that keeps nothing simply asks again.
  }
  return !!value;
}

// Subscribes this device, whose permission is already given, and hands its address to the server.
async function subscribe(key, api) {
  const registration = await pushWorker();
  await navigator.serviceWorker.ready;
  const made = (await subscription(key)) ?? await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: keyBytes(key) });
  await api('/push', { method: 'PUT', body: made.toJSON() });
  remember(OFF_KEY, false);
}

async function pushOn(key, api) {
  const permission = await Notification.requestPermission();
  if (permission !== 'granted') return permission === 'denied' ? 'blocked' : 'off';
  await subscribe(key, api);
  return 'on';
}

async function pushOff(api) {
  remember(OFF_KEY, true);
  const found = await (await pushWorker()).pushManager.getSubscription();
  if (!found) return;
  await api('/push', { method: 'DELETE', body: { endpoint: found.endpoint } });
  await found.unsubscribe();
}

// A device that asked before is tied to whoever is logged in on it now. Logging out cut the
// tie on the server, and this is what restores it, with no question asked twice.
//
// A device that may already notify, and was never subscribed, is subscribed here by itself. That
// is the app on an Android phone before version 13, and any browser where the member allowed the
// site before: the permission is 'granted' from the start, so the card that asks never shows,
// and nothing else would ever subscribe it. Only turning pushes off on the device stops this.
export async function pushKeep(key, api, report) {
  if (!key || !supported() || Notification.permission !== 'granted') return;
  const found = await subscription(key);
  if (found) await api('/push', { method: 'PUT', body: found.toJSON() });
  else if (!remember(OFF_KEY)) {
    await subscribe(key, api).catch((err) => report?.(`push subscribe, on its own: ${err.message}`));
  }
}

// What the service worker tells an open page: a push arrived, or a notification was pressed.
export function pushListen({ onPush, onOpen }) {
  if (!supported()) return;
  navigator.serviceWorker.addEventListener('message', (event) => {
    if (event.data?.type === 'push') onPush(event.data.message ?? {}, !!event.data.shown);
    if (event.data?.type === 'open') onOpen(event.data.path);
  });
}

function hintHidden(value) {
  return value ? remember(HINT_KEY, true) : remember(HINT_KEY);
}

// ---------- The card that turns pushes on and off ----------

export function pushCard({ me, pushKey, ui, compact = false }) {
  const { el, icon, link, api, tell, toast } = ui;
  const box = el('section', { className: `card push-card${compact ? ' compact' : ''}` });
  const say = (title, ...rest) => box.replaceChildren(el('span', { className: 'promise-icon' }, icon('bell')),
    el('div', { className: 'push-words' }, el('strong', {}, title), ...rest));
  const failed = (err) => tell(`לא הצלחנו. ${err.message}`);

  async function turnOn(button) {
    button.disabled = true;
    try {
      draw(await pushOn(pushKey, api));
    } catch (err) {
      ui.report(`push subscribe: ${err.message}`);
      tell('הדפדפן הזה לא הצליח להירשם להתראות. אפשר לנסות שוב, או בדפדפן אחר.');
      button.disabled = false;
    }
  }

  function draw(state) {
    box.hidden = false;
    if (state === 'on') {
      if (compact) {
        box.remove();
        toast('ההתראות פועלות במכשיר הזה.', link('/notices', 'הגדרות'));
        return;
      }
      say('ההתראות פועלות במכשיר הזה',
        el('span', { className: 'muted' }, 'תגיע התראה גם כשהרשת סגורה. בכל מכשיר מפעילים וכובים בנפרד.'));
      box.append(el('div', { className: 'push-actions' },
        el('button', {
          className: 'small',
          type: 'button',
          onclick: async (e) => {
            const button = e.currentTarget;
            button.disabled = true;
            try {
              const { delivered } = await api('/push/test', { method: 'POST' });
              if (delivered) toast('נשלחה. היא אמורה להופיע בתוך כמה שניות.');
              else tell('ההתראה לא יצאה: המכשיר הזה כבר לא רשום. כבו והפעילו שוב את ההתראות.');
            } catch (err) {
              failed(err);
            }
            button.disabled = false;
          },
        }, 'התראה לדוגמה'),
        el('button', {
          className: 'plain',
          type: 'button',
          onclick: async () => {
            try {
              await pushOff(api);
              draw('off');
            } catch (err) {
              failed(err);
            }
          },
        }, 'כיבוי במכשיר הזה')));
    } else if (state === 'off') {
      const button = el('button', { className: 'small', type: 'button', onclick: () => turnOn(button) }, 'הפעלת התראות');
      say(compact ? 'לדעת כשכותבים לך' : 'לדעת גם כשהרשת סגורה',
        el('span', { className: 'muted' }, 'התראה במכשיר הזה כשכותבים לך, מגיבים לך, או כשחבר מפרסם משהו. מה בדיוק, בוחרים אחר כך.'));
      box.append(el('div', { className: 'push-actions' }, button, compact ? el('button', {
        className: 'plain',
        type: 'button',
        onclick: () => {
          hintHidden(true);
          box.remove();
        },
      }, 'לא עכשיו') : null));
    } else if (compact) {
      box.remove();
    } else if (state === 'blocked') {
      say('ההתראות חסומות במכשיר הזה', ui.phone === 'android' && ui.installed
        ? el('span', { className: 'muted' }, 'מאפשרים אותן בהגדרות הטלפון, תחת האפליקציות, ב"הרשת החופשית". אם האפליקציה הותקנה לפני שנוספו לה התראות, צריך קודם ',
          el('a', { href: ui.apk, download: 'free-network.apk' }, 'להתקין את הגרסה החדשה'), '.')
        : el('span', { className: 'muted' }, 'כדי להפעיל אותן מאפשרים לאתר להציג התראות, בהגדרות האתר שבדפדפן (המנעול שליד הכתובת), ואז טוענים את הדף מחדש.'));
    } else if (ui.phone === 'ios' && !ui.installed) {
      say('התראות באייפון', el('span', { className: 'muted' }, 'אייפון מאפשר התראות רק כשהרשת נמצאת במסך הבית. ', link('/app', 'איך מוסיפים אותה?')));
    } else if (pushKey) {
      say('בלי התראות בדפדפן הזה', el('span', { className: 'muted' }, 'הדפדפן הזה לא יודע להתריע כשהרשת סגורה. כל מה שקורה מחכה כאן, בדף הזה.'));
    } else {
      box.remove();
    }
  }

  box.hidden = true;
  pushState(pushKey).then(draw, () => box.remove());
  return box;
}

// ---------- What is pushed, from whom, and when: the same on every device ----------

const clock = (ms) => new Intl.DateTimeFormat('he-IL', { hour: '2-digit', minute: '2-digit' }).format(ms);
function quietEnd(until) {
  const day = (ms) => new Date(ms).toDateString();
  if (day(until) === day(Date.now())) return `עד ${clock(until)}`;
  if (day(until) === day(Date.now() + 86400000)) return `עד מחר ב-${clock(until)}`;
  return `עד ${new Intl.DateTimeFormat('he-IL', { weekday: 'long' }).format(until)} ב-${clock(until)}`;
}
const quietNow = (me) => (me.pushQuietUntil > Date.now() ? me.pushQuietUntil : null);

async function setQuiet(me, span, api) {
  ({ until: me.pushQuietUntil } = await api('/push/quiet', { method: 'PUT', body: { span } }));
}

// "From Dana", and "from Sarig" with a hyphen when the name is written in Latin letters.
const fromName = (name) => `מ${/^[A-Za-z0-9]/.test(name) ? '-' : ''}${name}`;

// Quiet for a while: no push at all, on any device, and everything waits here as usual.
function quietPart({ me, ui }) {
  const { el, icon, api, tell } = ui;
  const box = el('div', { className: 'push-quiet' });
  const act = (span) => async (e) => {
    e.currentTarget.disabled = true;
    try {
      await setQuiet(me, span, api);
    } catch (err) {
      tell(`לא הצלחנו. ${err.message}`);
    }
    draw();
  };
  function draw() {
    const until = quietNow(me);
    box.classList.toggle('on', !!until);
    box.replaceChildren(until
      ? el('p', { className: 'push-quiet-now' }, icon('moon'), el('strong', {}, `ההתראות מושקטות ${quietEnd(until)}`))
      : el('p', { className: 'note' }, 'אף התראה לא תגיע לשום מכשיר שלך עד שההשקטה תסתיים. הכול ממשיך לחכות כאן ובהודעות.'),
    el('div', { className: 'push-actions' }, ...(until
      ? [el('button', { className: 'small', type: 'button', onclick: act('off') }, 'ביטול ההשקטה')]
      : QUIET.map(([span, label]) => el('button', { className: 'ghost small', type: 'button', onclick: act(span) }, `השקטה ${label}`)))));
  }
  draw();
  return box;
}

function kindsPart({ me, ui }) {
  const { el, api, tell } = ui;
  const boxes = PUSHED.map(([group, label]) => {
    const input = el('input', { type: 'checkbox', checked: !me.pushMuted.includes(group) });
    input.addEventListener('change', async () => {
      const muted = boxes.filter((item) => !item.input.checked).map((item) => item.group);
      try {
        ({ muted: me.pushMuted } = await api('/push/muted', { method: 'PUT', body: { muted } }));
      } catch (err) {
        input.checked = !input.checked;
        tell(`לא הצלחנו. ${err.message}`);
      }
    });
    return { group, input, node: el('label', { className: 'push-kind' }, input, label) };
  });
  return el('div', { className: 'push-kinds' }, ...boxes.map((item) => item.node));
}

function silencedPart({ me, ui }) {
  const { el, avatar, link, api, tell } = ui;
  const box = el('div', { className: 'push-silenced' });
  function draw() {
    const people = me.pushSilenced ?? [];
    box.replaceChildren(...(people.length ? people.map((person) => el('div', { className: 'push-person' },
      link(`/u/${person.id}`, avatar(person, { small: true }), el('span', { dir: 'auto' }, person.name)),
      el('button', {
        className: 'plain',
        type: 'button',
        onclick: async () => {
          try {
            ({ silenced: me.pushSilenced } = await api(`/push/silenced/${person.id}`, { method: 'DELETE' }));
          } catch (err) {
            tell(`לא הצלחנו. ${err.message}`);
          }
          draw();
        },
      }, 'ביטול ההשתקה'))) : [el('p', { className: 'note' }, 'אין כרגע. אפשר להשתיק אדם מסוים מתוך שיחה פרטית או מהדף האישי.')]));
  }
  draw();
  return box;
}

// Everything the member decides about pushes, open as it is, for the notices page and the
// preferences. It holds for all their devices; turning pushes on and off is per device.
export function pushControls({ me, pushKey, ui, bare = false }) {
  if (!pushKey) return null;
  const { el } = ui;
  const heading = bare ? 'h3' : 'h2';
  return el(bare ? 'div' : 'section', { className: `${bare ? '' : 'card '}push-controls` },
    el(heading, {}, 'השקטה'),
    quietPart({ me, ui }),
    el(heading, {}, 'על מה להתריע'),
    kindsPart({ me, ui }),
    el(heading, {}, 'אנשים מושתקים'),
    silencedPart({ me, ui }),
    el('p', { className: 'note' }, 'הבחירות כאן חלות על כל המכשירים שלך. מה שלא מתריעים עליו עדיין מופיע בדף ההתראות ובהודעות.'));
}

// A line above the feed while a quiet time is on, so it is not forgotten.
export function quietNote({ me, ui }) {
  const until = quietNow(me);
  if (!until) return null;
  const { el, icon, link, api } = ui;
  const box = el('div', { className: 'card push-quiet-line' }, icon('moon'),
    el('span', {}, `ההתראות מושקטות ${quietEnd(until)}. `, link('/notices', 'הגדרות')),
    el('button', {
      className: 'plain',
      type: 'button',
      onclick: async () => {
        await setQuiet(me, 'off', api).catch((err) => ui.tell(err.message));
        if (!quietNow(me)) box.remove();
      },
    }, 'ביטול'));
  return box;
}

// Silencing one person, from a conversation or their page: what they do is still shown, only
// without a push. They are not told.
export function silenceButton({ me, person, ui, small = false }) {
  if (!me || !person || person.id === me.id) return null;
  const { el, icon, api, tell, toast } = ui;
  const button = el('button', { className: `plain silence${small ? ' icon-only' : ''}`, type: 'button' });
  const silenced = () => (me.pushSilenced ?? []).some((other) => other.id === person.id);
  function draw() {
    const label = silenced() ? `ביטול ההשתקה של ${person.name}` : `השתקת ההתראות ${fromName(person.name)}`;
    button.replaceChildren(icon(silenced() ? 'bell-off' : 'bell'), small ? '' : el('span', {}, label));
    button.title = label;
    button.ariaLabel = label;
    button.classList.toggle('on', silenced());
  }
  button.addEventListener('click', async () => {
    button.disabled = true;
    const was = silenced();
    try {
      ({ silenced: me.pushSilenced } = await api(`/push/silenced/${person.id}`, { method: was ? 'DELETE' : 'PUT' }));
      toast?.(was ? `ההתראות ${fromName(person.name)} חזרו.` : `לא תגיע עוד התראה ${fromName(person.name)}. מה שנכתב עדיין יופיע.`);
    } catch (err) {
      tell(`לא הצלחנו. ${err.message}`);
    }
    button.disabled = false;
    draw();
  });
  draw();
  return button;
}

// A small card above the feed, once, for a device that can be pushed to and was not asked yet.
export function pushHint(options) {
  if (!options.pushKey || !supported() || Notification.permission !== 'default' || hintHidden()) return null;
  return pushCard({ ...options, compact: true });
}

// ---------- The page ----------

export function noticesPage({ me, pushKey, ui }) {
  const { el, icon, avatar, link, api, when, dayLabel, seen } = ui;
  const list = el('div', { className: 'notices' });
  const more = el('button', { className: 'ghost more', type: 'button', hidden: true }, 'התראות ישנות יותר');
  const end = el('p', { className: 'feed-rule', hidden: true }, 'אלה כל ההתראות, מהראשונה.');
  const allOpened = el('button', { className: 'plain notices-all-opened', type: 'button', hidden: true }, 'סימון הכול כנקרא');
  let group = '';
  let before = null;
  let lastDay = null;
  let turn = 0;

  function row(item) {
    const badge = item.feeling
      ? el('span', { className: 'notice-badge feeling', title: feelingLabel(item.feeling) }, face(item.feeling))
      : el('span', { className: `notice-badge ${item.kind}` }, icon(BADGE[item.kind]));
    const node = link(item.path,
      el('span', { className: 'notice-face' }, avatar(item.actor), badge),
      el('span', { className: 'notice-body' },
        el('span', { className: 'notice-line' },
          el('strong', { dir: 'auto' }, item.actor.name), ' ',
          item.feeling ? el('span', { className: 'notice-feeling' }, face(item.feeling)) : null, item.text),
        item.words || item.image ? el('span', { className: 'notice-words', dir: 'auto' }, item.words ?? 'תמונה') : null,
        item.about ? el('span', { className: 'notice-about', dir: 'auto' }, item.about) : null,
        el('span', { className: 'notice-when' }, when(item.at))),
      item.opened ? null : el('span', { className: 'notice-dot', title: 'עוד לא נפתחה' }));
    node.className = `notice${item.opened ? '' : ' unopened'}`;
    // Going in marks this one as opened, here at once and on the server for every device.
    if (!item.opened) {
      node.addEventListener('click', () => {
        item.opened = true;
        api(`/notices/${item.id}/opened`, { method: 'PUT' }).catch(() => {});
      });
    }
    return node;
  }

  // The first page of a filter replaces the list, and the pages after it join at its end.
  async function load(first) {
    const mine = first ? ++turn : turn;
    const query = new URLSearchParams({ ...(group ? { group } : {}), ...(first || !before ? {} : { before }) });
    const data = await api(`/notices?${query}`);
    if (mine !== turn) return;
    if (first) {
      list.replaceChildren();
      lastDay = null;
      // Whatever the filter, the member has now been shown that something new came.
      seen(data.now);
    }
    for (const item of data.notices) {
      const day = dayLabel(item.at);
      if (day !== lastDay) list.append(el('h2', { className: 'day' }, el('span', {}, day)));
      lastDay = day;
      list.append(row(item));
    }
    before = data.before;
    allOpened.hidden = !list.querySelector('.notice.unopened');
    more.hidden = !before;
    end.hidden = !!before || !list.children.length;
    if (!list.children.length) {
      list.append(el('div', { className: 'empty notices-empty' },
        el('img', { src: '/favicon.svg', alt: '' }),
        el('p', { className: 'muted' }, group ? 'אין התראות מהסוג הזה.' : 'עוד אין התראות. כשמישהו יגיב לך, ישתף פוסט שלך או יבקש חברות, זה יופיע כאן.')));
    }
  }

  const chips = el('div', { className: 'notice-filter', role: 'group', ariaLabel: 'סינון ההתראות' }, ...GROUPS.map(([name, label]) => el('button', {
    className: `plain${name === group ? ' chosen' : ''}`,
    type: 'button',
    onclick: async (e) => {
      group = name;
      for (const chip of chips.children) chip.classList.toggle('chosen', chip === e.currentTarget);
      await load(true).catch((err) => ui.tell(err.message));
    },
  }, label)));

  allOpened.addEventListener('click', async () => {
    allOpened.disabled = true;
    try {
      await api('/notices/opened', { method: 'PUT' });
      for (const node of list.querySelectorAll('.notice.unopened')) {
        node.classList.remove('unopened');
        node.querySelector('.notice-dot')?.remove();
      }
      allOpened.hidden = true;
    } catch (err) {
      ui.tell(err.message);
    }
    allOpened.disabled = false;
  });

  more.addEventListener('click', async () => {
    more.disabled = true;
    await load(false).catch((err) => ui.tell(err.message));
    more.disabled = false;
  });

  // Something new came while the page is open: it joins the top by itself.
  const fresh = () => load(true).catch(() => {});
  document.addEventListener('notices', fresh);

  return {
    ready: load(true),
    node: el('div', { className: 'notices-page' },
      pushCard({ me, pushKey, ui }),
      pushControls({ me, pushKey, ui }),
      el('section', { className: 'card' },
        el('h1', {}, 'התראות'),
        el('p', { className: 'muted' }, 'כל מה שקרה סביבך, שורה לכל דבר, מהחדש לישן. התראה נשארת מודגשת עד שנכנסים אליה.'),
        chips, allOpened, list, more, end)),
    leave: () => document.removeEventListener('notices', fresh),
  };
}
