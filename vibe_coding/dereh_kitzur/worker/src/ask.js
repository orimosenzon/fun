/* Signing in with Google, and talking to Claude from the app (25/12/2026).
 *
 * Two people, named in the GOOGLE_USERS secret as `email:role,email:role`:
 *
 *   owner    Ori. Approves trails, and what he writes to Claude is acted on:
 *            Claude may change the app for him, as in his own sessions.
 *   editor   Yoav. Approves trails, and Claude answers him with anything he
 *            wants to know - but nothing he writes changes the software. That
 *            is enforced on Ori's computer, where the answering agent for an
 *            editor runs with read-only tools (see ask/ask_cron.sh), and not
 *            merely asked of the agent.
 *
 * The sign-in is Firebase Authentication (project derech-kitzur-app). The
 * browser gets a Google ID token from Firebase, sends it here once, and gets
 * back a session token of this worker, `s.<64 hex>`. That token is what the app
 * then holds where it used to hold the editor password, so every editor action
 * the app already had works for a signed-in person unchanged: isEditor() in
 * index.js accepts either.
 *
 * Claude itself is not here. Messages wait in D1, and a watcher on Ori's
 * computer (ask/ask.py watch) asks every few seconds whether one is waiting.
 * It talks to /admin/* with ADMIN_KEY.
 */

const JWKS_URL = 'https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com';
const SESSION_DAYS = 90;
const MAX_TEXT = 8000;
const MAX_IMAGE = 3 * 1024 * 1024;      // a data: URL, after the browser shrank it

const now = () => new Date().toISOString();
const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
const sha256 = async (s) => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)));
const b64url = (s) => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));

async function same(a, b) {
  if (!a || !b) return false;
  const [x, y] = await Promise.all([sha256(a), sha256(b)]);
  let d = 0;
  for (let i = 0; i < x.length; i++) d |= x.charCodeAt(i) ^ y.charCodeAt(i);
  return d === 0;
}

/** email -> role, from the secret. */
function roles(env) {
  const out = {};
  for (const part of String(env.GOOGLE_USERS || '').split(',')) {
    const [email, role] = part.trim().toLowerCase().split(':');
    if (email && (role === 'owner' || role === 'editor')) out[email] = role;
  }
  return out;
}

/* ---------- the diary ---------- */

async function diary(env, request, src, kind, detail, who) {
  if (!env.DB) return;
  try {
    await env.DB.prepare('INSERT INTO log (at, src, kind, who, detail, ua) VALUES (?, ?, ?, ?, ?, ?)')
      .bind(now(), src, String(kind).slice(0, 60), who ? String(who).slice(0, 120) : null,
        JSON.stringify(detail === undefined ? null : detail).slice(0, 4000),
        (request.headers.get('User-Agent') || '').slice(0, 300)).run();
  } catch (err) { /* the diary is a help, not a duty */ }
}

/* ---------- the Firebase ID token ---------- */

let jwks = null, jwksAt = 0;

/** The claims of a Firebase ID token, or {error} saying why not. */
async function firebaseClaims(env, token) {
  const parts = String(token || '').split('.');
  if (parts.length !== 3) return { error: 'not a token' };
  const project = env.FIREBASE_PROJECT;
  if (!project) return { error: 'FIREBASE_PROJECT is not set' };
  let head, claims;
  try {
    head = JSON.parse(new TextDecoder().decode(b64url(parts[0])));
    claims = JSON.parse(new TextDecoder().decode(b64url(parts[1])));
  } catch (err) { return { error: 'token does not parse' }; }
  if (head.alg !== 'RS256') return { error: 'alg ' + head.alg };
  if (!jwks || Date.now() - jwksAt > 3600_000 || !jwks.some((k) => k.kid === head.kid)) {
    const r = await fetch(JWKS_URL);
    if (!r.ok) return { error: 'could not fetch the signing keys: ' + r.status };
    jwks = (await r.json()).keys || [];
    jwksAt = Date.now();
  }
  const jwk = jwks.find((k) => k.kid === head.kid);
  if (!jwk) return { error: 'unknown signing key' };
  const key = await crypto.subtle.importKey('jwk', jwk, { name: 'RSASSA-PKCS1-v1_5', hash: 'SHA-256' }, false, ['verify']);
  const ok = await crypto.subtle.verify('RSASSA-PKCS1-v1_5', key, b64url(parts[2]),
    new TextEncoder().encode(parts[0] + '.' + parts[1]));
  const t = Math.floor(Date.now() / 1000);
  if (!ok) return { error: 'bad signature' };
  if (claims.aud !== project || claims.iss !== 'https://securetoken.google.com/' + project) {
    return { error: 'token of another project: ' + claims.aud };
  }
  if (!(claims.exp > t)) return { error: 'token expired' };
  if (!(claims.iat <= t + 300) || !claims.sub) return { error: 'token from the future, or without a subject' };
  if (!claims.email || claims.email_verified !== true) return { error: 'no verified email' };
  return claims;
}

/* ---------- sessions ---------- */

const SESSION = /^s\.[0-9a-f]{64}$/;

/** The person behind a session token, or null. Used by isEditor in index.js. */
export async function sessionUser(env, token) {
  if (!env.DB || !SESSION.test(token || '')) return null;
  const row = await env.DB.prepare('SELECT email, name, role, expires FROM sessions WHERE hash = ?')
    .bind(await sha256(token)).first();
  if (!row || row.expires < now()) return null;
  // Taken off the list since signing in: the session no longer opens anything.
  const role = roles(env)[row.email];
  if (!role) return null;
  return { email: row.email, name: row.name, role };
}

async function openSession(env, who) {
  const token = 's.' + hex(crypto.getRandomValues(new Uint8Array(32)));
  const t = new Date();
  await env.DB.prepare('INSERT INTO sessions (hash, email, name, role, created, expires) VALUES (?, ?, ?, ?, ?, ?)')
    .bind(await sha256(token), who.email, who.name || null, who.role, t.toISOString(),
      new Date(t.getTime() + SESSION_DAYS * 86400_000).toISOString()).run();
  await env.DB.prepare('DELETE FROM sessions WHERE expires < ?').bind(t.toISOString()).run();
  return token;
}

/* ---------- the routes ---------- */

const ID = () => Date.now().toString(36) + '-' + hex(crypto.getRandomValues(new Uint8Array(4)));

function shape(m) {
  return { id: m.id, text: m.text, has_image: !!m.has_image, created: m.created,
           status: m.status, reply: m.reply, replied: m.replied };
}

/** Everything under /login, /me, /logout, /ask, /diary and /admin. Returns a
 *  Response, or null for a path that is not ours. `json` and `overRate` come
 *  from index.js so the CORS headers and the limiter stay in one place. */
export async function routeAsk(request, env, url, ip, { json, overRate }) {
  const p = url.pathname;
  const mine = p === '/login' || p === '/me' || p === '/logout' || p === '/diary'
    || p === '/ask' || p.startsWith('/ask/') || p.startsWith('/admin/');
  if (!mine) return null;
  if (!env.DB) return json({ error: 'השיחה עוד לא מוגדרת בשרת.' }, 503);

  const token = request.headers.get('X-DK-Key') || '';
  const body = async () => {
    const raw = await request.text();
    if (raw.length > MAX_IMAGE + MAX_TEXT * 4) return null;
    try { return JSON.parse(raw); } catch (err) { return null; }
  };

  if (p === '/login' && request.method === 'POST') {
    if (await overRate(env, 'l', ip, 30)) return json({ error: 'יותר מדי ניסיונות. נסה בעוד כמה דקות.' }, 429);
    const b = await body();
    const claims = await firebaseClaims(env, b && b.idToken);
    if (claims.error) {
      await diary(env, request, 'server', 'login-refused', { why: claims.error });
      return json({ error: 'הכניסה לא אומתה. נסה שוב.' }, 401);
    }
    const email = String(claims.email).toLowerCase();
    const role = roles(env)[email];
    if (!role) {
      await env.DB.prepare('INSERT INTO attempts (at, email, why) VALUES (?, ?, ?)').bind(now(), email, 'not on the list').run();
      await diary(env, request, 'server', 'login-refused', { why: 'not on the list' }, email);
      return json({ error: `החשבון ${email} לא ברשימת המורשים. אם זו טעות, כדאי לכתוב לאורי.` }, 403);
    }
    const who = { email, name: claims.name || '', role };
    const s = await openSession(env, who);
    await diary(env, request, 'server', 'login-ok', { role }, email);
    return json({ token: s, user: who });
  }

  if (p === '/diary' && request.method === 'POST') {
    if (await overRate(env, 'd', ip, 120)) return json({ ok: false }, 429);
    const b = await body();
    const user = await sessionUser(env, token);
    if (b && b.kind) await diary(env, request, 'browser', b.kind, b.detail, user ? user.email : (b.who || null));
    return json({ ok: true });
  }

  /* --- the admin side: the watcher and ask.py on Ori's computer --- */
  if (p.startsWith('/admin/')) {
    const given = (request.headers.get('Authorization') || '').replace(/^Bearer\s+/i, '');
    if (!env.ADMIN_KEY || !(await same(given, env.ADMIN_KEY))) return json({ error: 'unauthorized' }, 401);

    if (p === '/admin/pending') {
      const { results } = await env.DB.prepare(
        "SELECT role, COUNT(*) AS n FROM messages WHERE status = 'new' GROUP BY role").all();
      const out = { owner: 0, editor: 0 };
      for (const r of results) out[r.role] = r.n;
      return json(out);
    }
    if (p === '/admin/messages' && request.method === 'GET') {
      const limit = Math.min(500, Number(url.searchParams.get('limit')) || 200);
      const { results } = await env.DB.prepare(
        `SELECT id, who, name, role, text, (image IS NOT NULL) AS has_image, context, created, status, reply, replied
           FROM messages ORDER BY created DESC LIMIT ?`).bind(limit).all();
      return json({ messages: results.reverse() });
    }
    let m = /^\/admin\/image\/([\w-]+)$/.exec(p);
    if (m) {
      const row = await env.DB.prepare('SELECT image FROM messages WHERE id = ?').bind(m[1]).first();
      return json({ image: row ? row.image : null });
    }
    m = /^\/admin\/messages\/([\w-]+)$/.exec(p);
    if (m && request.method === 'POST') {
      const b = (await body()) || {};
      const status = ['new', 'working', 'done', 'question'].includes(b.status) ? b.status : null;
      if (!status) return json({ error: 'bad status' }, 400);
      const res = b.reply != null
        ? await env.DB.prepare('UPDATE messages SET status = ?, reply = ?, replied = ? WHERE id = ?')
          .bind(status, String(b.reply).slice(0, 20000), now(), m[1]).run()
        : await env.DB.prepare('UPDATE messages SET status = ? WHERE id = ?').bind(status, m[1]).run();
      return json({ ok: res.meta.changes > 0 });
    }
    if (p === '/admin/log') {
      const limit = Math.min(1000, Number(url.searchParams.get('limit')) || 100);
      const { results } = await env.DB.prepare('SELECT * FROM log ORDER BY id DESC LIMIT ?').bind(limit).all();
      return json({ log: results });
    }
    if (p === '/admin/attempts') {
      const { results } = await env.DB.prepare('SELECT * FROM attempts ORDER BY at DESC LIMIT 100').all();
      return json({ attempts: results });
    }
    return json({ error: 'not found' }, 404);
  }

  /* --- a signed-in person --- */
  const user = await sessionUser(env, token);
  if (!user) return json({ error: 'צריך להיכנס עם Google.' }, 401);

  if (p === '/me') return json({ user });

  if (p === '/logout' && request.method === 'POST') {
    await env.DB.prepare('DELETE FROM sessions WHERE hash = ?').bind(await sha256(token)).run();
    return json({ ok: true });
  }

  if (p === '/ask' && request.method === 'GET') {
    const { results } = await env.DB.prepare(
      `SELECT id, text, (image IS NOT NULL) AS has_image, created, status, reply, replied
         FROM messages WHERE who = ? ORDER BY created DESC LIMIT 100`).bind(user.email).all();
    return json({ messages: results.reverse().map(shape) });
  }

  if (p === '/ask' && request.method === 'POST') {
    if (await overRate(env, 'q', ip, 60)) return json({ error: 'יותר מדי הודעות בזמן קצר.' }, 429);
    const b = await body();
    const text = b && typeof b.text === 'string' ? b.text.trim() : '';
    if (!text) return json({ error: 'ההודעה ריקה.' }, 400);
    if (text.length > MAX_TEXT) return json({ error: 'ההודעה ארוכה מדי.' }, 413);
    const image = b.image && /^data:image\/(png|jpeg|webp);base64,/.test(b.image) && b.image.length <= MAX_IMAGE
      ? b.image : null;
    const msg = { id: ID(), text, created: now(), status: 'new' };
    await env.DB.prepare(
      'INSERT INTO messages (id, who, name, role, text, image, context, created, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)')
      .bind(msg.id, user.email, user.name || null, user.role, text, image,
        b.context ? JSON.stringify(b.context).slice(0, 4000) : null, msg.created, 'new').run();
    return json({ message: shape({ ...msg, has_image: !!image }) });
  }

  const img = /^\/ask\/image\/([\w-]+)$/.exec(p);
  if (img) {
    const row = await env.DB.prepare('SELECT image FROM messages WHERE id = ? AND who = ?').bind(img[1], user.email).first();
    return json({ image: row ? row.image : null });
  }

  return json({ error: 'not found' }, 404);
}
