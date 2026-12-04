// Invitations by email. There is no mail service: a letter goes out from the Gmail of the
// person who invites, after they allowed the network to send in their name. They may also let
// it read their contacts, so that an address completes itself while it is typed.

export const SEND_SCOPE = 'https://www.googleapis.com/auth/gmail.send';
// Saved contacts, and the people Google remembers from past letters. Reading only.
export const CONTACT_SCOPES = ['https://www.googleapis.com/auth/contacts.readonly', 'https://www.googleapis.com/auth/contacts.other.readonly'];
const CONTACT_PAGES = 5;
export const MAX_NOTE = 1500;
export const DEFAULT_NOTE = 'אני בונה רשת חברתית חדשה. אין בה פרסומות, ואין בה אלגוריתם שמחליט בשבילנו מה נראה. היא עדיין קטנה ונמצאת בניסוי בין חברים, ואשמח לראות אותך בין הראשונים.';
const SUBJECT = 'הזמנה אישית לרשת החופשית';
const CLOSING = 'אשמח לשמוע מה חסר ומה מפריע. בשביל זה הניסוי.';

const encoder = new TextEncoder();

function base64(bytes) {
  let binary = '';
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}

const unbase64 = (text) => Uint8Array.from(atob(text), (ch) => ch.charCodeAt(0));
const urlSafe = (text) => text.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');

async function sealKey(secret) {
  const digest = await crypto.subtle.digest('SHA-256', encoder.encode(`mailer:${secret}`));
  return crypto.subtle.importKey('raw', digest, 'AES-GCM', false, ['encrypt', 'decrypt']);
}

// The key to someone's Gmail is stored sealed with a secret the database does not hold.
export async function seal(secret, text) {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const sealed = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await sealKey(secret), encoder.encode(text));
  return `${base64(iv)}.${base64(new Uint8Array(sealed))}`;
}

export async function unseal(secret, sealed) {
  const [iv, data] = sealed.split('.').map(unbase64);
  return new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv }, await sealKey(secret), data));
}

const escapeHtml = (text) => text.replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
const firstName = (name) => (name ?? '').trim().split(/\s+/)[0] ?? '';

// The letter, as plain text and as a page that reads from right to left.
export function inviteLetter({ name, sender, note, link, site, expiresAt }) {
  const until = new Intl.DateTimeFormat('he-IL', { day: 'numeric', month: 'long', timeZone: 'Asia/Jerusalem' }).format(expiresAt);
  const hello = `היי${firstName(name) ? ` ${firstName(name)}` : ''},`;
  const film = `${site}/intro`;
  const paragraphs = (note || DEFAULT_NOTE).split(/\n\s*\n/).map((part) => part.trim()).filter(Boolean);
  const text = [hello, '', ...paragraphs.flatMap((part) => [part, '']),
    'סרטון קצר שמסביר מה זה ולמה:', film, '',
    `הקישור האישי שלך לכניסה (עובד פעם אחת, עד ${until}):`, link, '',
    CLOSING, firstName(sender)].join('\n');
  const p = 'margin:0 0 16px';
  const html = `<div dir="rtl" lang="he" style="direction:rtl;text-align:right;max-width:560px;font-family:Arial,Helvetica,sans-serif;font-size:16px;line-height:1.6;color:#0f2a38">
<p style="${p}">${escapeHtml(hello)}</p>
${paragraphs.map((part) => `<p style="${p}">${escapeHtml(part).replace(/\n/g, '<br>')}</p>`).join('\n')}
<p style="${p}">סרטון קצר שמסביר מה זה ולמה:</p>
<p style="${p}"><a href="${film}"><img src="${site}/video/intro.jpg" width="480" alt="לצפייה בסרטון" style="display:block;width:100%;max-width:480px;height:auto;border:0;border-radius:12px"></a></p>
<p style="${p}"><a href="${film}" style="color:#1e4a63">לצפייה בסרטון (שתי דקות)</a></p>
<p style="margin:24px 0 8px"><a href="${escapeHtml(link)}" style="display:inline-block;padding:11px 28px;border-radius:999px;background:#1e4a63;color:#ffffff;font-weight:bold;text-decoration:none">כניסה לרשת החופשית</a></p>
<p style="margin:0 0 20px;font-size:14px;color:#5d6b70">הקישור אישי. הוא עובד פעם אחת, עד ${until}.</p>
<p style="${p}">${escapeHtml(CLOSING)}<br>${escapeHtml(firstName(sender))}</p>
</div>`;
  return { subject: SUBJECT, text, html };
}

// The letter with a login link, for someone who asked for one on the login screen: a member
// coming back without Google, or someone new joining with their own address. The same letter
// for both, because the screen does not tell which they are. It leaves from the admin's own
// Gmail, and says so.
const LOGIN_SUBJECT = 'הקישור שלך לרשת החופשית';

export function loginLetter({ sender, link, site, expiresAt }) {
  const until = new Intl.DateTimeFormat('he-IL', { hour: 'numeric', minute: '2-digit', timeZone: 'Asia/Jerusalem' }).format(expiresAt);
  const lines = [
    'היי,',
    'ביקשת קישור כניסה לרשת החופשית. הנה הוא. אם עוד אין לך חשבון, הקישור פותח אחד.',
    `הקישור אישי ועובד פעם אחת, עד השעה ${until}.`,
    `אם לא ביקשת, אפשר להתעלם מהמכתב. בלי הקישור הזה אי אפשר להיכנס לחשבון שלך.`,
    `המכתב יצא מהתיבה האישית של ${firstName(sender) || 'מי שמנהל את הרשת'}, כי לרשת אין עדיין שרת מיילים משלה. מה זו הרשת ולמה: ${site}/why`,
  ];
  const text = [lines[0], '', lines[1], '', link, '', lines[2], '', lines[3], '', lines[4]].join('\n');
  const p = 'margin:0 0 16px';
  const html = `<div dir="rtl" lang="he" style="direction:rtl;text-align:right;max-width:560px;font-family:Arial,Helvetica,sans-serif;font-size:16px;line-height:1.6;color:#0f2a38">
<p style="${p}">${escapeHtml(lines[0])}</p>
<p style="${p}">${escapeHtml(lines[1])}</p>
<p style="margin:24px 0 8px"><a href="${escapeHtml(link)}" style="display:inline-block;padding:11px 28px;border-radius:999px;background:#1e4a63;color:#ffffff;font-weight:bold;text-decoration:none">כניסה לרשת החופשית</a></p>
<p style="margin:0 0 20px;font-size:14px;color:#5d6b70">${escapeHtml(lines[2])}</p>
<p style="${p}">${escapeHtml(lines[3])}</p>
<p style="margin:0;font-size:14px;color:#5d6b70">${escapeHtml(lines[4].split(': ')[0])}: <a href="${site}/why" style="color:#1e4a63">${site}/why</a></p>
</div>`;
  return { subject: LOGIN_SUBJECT, text, html };
}

// Text in a mail header or body travels as base64, in lines a mail server accepts.
const encoded = (text) => base64(encoder.encode(text));
const wrapped = (text) => encoded(text).match(/.{1,76}/g).join('\r\n');

function mime({ to, subject, text, html }) {
  const boundary = `part-${crypto.randomUUID()}`;
  const part = (type, body) => `--${boundary}\r\nContent-Type: ${type}; charset=UTF-8\r\nContent-Transfer-Encoding: base64\r\n\r\n${wrapped(body)}\r\n`;
  return [`To: ${to}`, `Subject: =?UTF-8?B?${encoded(subject)}?=`, 'MIME-Version: 1.0',
    `Content-Type: multipart/alternative; boundary="${boundary}"`, '',
    part('text/plain', text) + part('text/html', html) + `--${boundary}--`].join('\r\n');
}

// Trades the sealed key for a pass that Google accepts for the next hour. The problem is
// 'expired' when Google no longer honours the key, so the admin knows to connect again.
async function googlePass(env, sealedKey) {
  const grant = await fetch(env.GOOGLE_TOKEN_URL ?? 'https://oauth2.googleapis.com/token', {
    method: 'POST',
    body: new URLSearchParams({
      client_id: env.GOOGLE_CLIENT_ID,
      client_secret: env.GOOGLE_CLIENT_SECRET,
      refresh_token: await unseal(env.GOOGLE_CLIENT_SECRET, sealedKey),
      grant_type: 'refresh_token',
    }),
  });
  const tokens = await grant.json().catch(() => ({}));
  if (!grant.ok) return { problem: tokens.error === 'invalid_grant' ? 'expired' : 'failed' };
  return { pass: tokens.access_token };
}

// Sends one letter from the Gmail that the sealed key belongs to.
export async function sendFromGmail(env, sealedKey, letter) {
  try {
    const { pass, problem } = await googlePass(env, sealedKey);
    if (problem) return problem;
    const sent = await fetch(`${env.GMAIL_ORIGIN ?? 'https://gmail.googleapis.com'}/gmail/v1/users/me/messages/send`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${pass}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ raw: urlSafe(encoded(mime(letter))) }),
    });
    if (sent.ok) return 'sent';
    return sent.status === 401 ? 'expired' : 'failed';
  } catch {
    return 'failed';
  }
}

// The names and addresses in the admin's Google contacts, read now and kept nowhere. One list
// may be refused while the other is allowed, so each is read on its own. The problem is
// 'disabled' when the People API is switched off in the Google project of the network.
export async function googleContacts(env, sealedKey) {
  try {
    const { pass, problem } = await googlePass(env, sealedKey);
    if (problem) return { problem };
    const origin = env.PEOPLE_ORIGIN ?? 'https://people.googleapis.com';
    const lists = [
      ['connections', `${origin}/v1/people/me/connections?personFields=names,emailAddresses&sortOrder=LAST_MODIFIED_DESCENDING&pageSize=1000`],
      ['otherContacts', `${origin}/v1/otherContacts?readMask=names,emailAddresses&pageSize=1000`],
    ];
    const found = new Map();
    const problems = [];
    await Promise.all(lists.map(async ([field, address]) => {
      let pageToken = null;
      for (let page = 0; page < CONTACT_PAGES; page++) {
        const response = await fetch(pageToken ? `${address}&pageToken=${encodeURIComponent(pageToken)}` : address, { headers: { Authorization: `Bearer ${pass}` } });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          const disabled = JSON.stringify(data.error ?? '').includes('SERVICE_DISABLED');
          problems.push(disabled ? 'disabled' : response.status === 401 ? 'expired' : response.status === 403 ? 'refused' : 'failed');
          return;
        }
        for (const person of data[field] ?? []) {
          const name = typeof person.names?.[0]?.displayName === 'string' ? person.names[0].displayName.trim().slice(0, 100) : '';
          for (const entry of person.emailAddresses ?? []) {
            const email = typeof entry.value === 'string' ? entry.value.trim() : '';
            const key = email.toLowerCase();
            if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || email.length > 254) continue;
            // Saved contacts come first, and a name beats no name.
            if (!found.has(key) || (!found.get(key).name && name)) found.set(key, { name, email });
          }
        }
        pageToken = data.nextPageToken;
        if (!pageToken) return;
      }
    }));
    if (!found.size && problems.length) return { problem: problems.includes('disabled') ? 'disabled' : problems[0] };
    return { contacts: [...found.values()] };
  } catch {
    return { problem: 'failed' };
  }
}
