import { Hono } from 'hono';
import { deleteCookie, getCookie, setCookie } from 'hono/cookie';
import { outsideNews, israelNews, PICTURE_HOSTS } from './digest.js';
import { deviceName, writeJournal, writeLog } from './log.js';
import { pushDevice, pushReady, sendPush } from './push.js';
import { pagePicture, pageUrl, readLink, readPage } from './page.js';
import { CONTACT_SCOPES, DEFAULT_NOTE, MAX_NOTE, SEND_SCOPE, googleContacts, inviteLetter, loginLetter, seal, sendFromGmail, unseal } from './mail.js';

const SESSION_COOKIE = 'session';
const SESSION_MS = 90 * 24 * 60 * 60 * 1000;
const LOGIN_TOKEN_MS = 15 * 60 * 1000;
const INVITE_MS = 7 * 24 * 60 * 60 * 1000;
// A link sent by email waits in a private inbox, so it may wait longer.
const EMAIL_INVITE_MS = 30 * 24 * 60 * 60 * 1000;
const NO_MAILBOX = '@invite.invalid';
const LOGIN_REQUESTS_PER_HOUR = 5;
// A login link that travels by mail is given an hour: mail is slow, and people read it later.
const LOGIN_LETTER_MS = 60 * 60 * 1000;
// The letters leave from the admin's own Gmail, so what one internet address may ask for, and
// what the whole network sends in a day, are both capped. Gmail itself stops a person at a few
// hundred a day; the cap stays well under it, and can be moved from the settings.
const LOGIN_LETTERS_PER_IP_PER_HOUR = 10;
const LOGIN_LETTERS_PER_DAY = 100;
// New accounts from one internet address in a day. A household shares one address, and so
// does a hall full of people joining together at a meeting, so it is not tight.
const SIGNUPS_PER_IP_PER_DAY = 20;
const PAGE_SIZE = 30;
// One length for everything a person writes: long enough for an essay, and the page tells the
// writer before sending if they passed it (public/limit.js holds the same number).
const MAX_POST = 50000;
const MAX_COMMENT = 50000;
const MAX_MESSAGE = 50000;
const MESSAGES_PAGE = 50;
// A removal is reported again for a few seconds, so one that landed between two questions is not missed.
const REMOVAL_OVERLAP_MS = 10000;
const MAX_NAME = 60;
const MAX_IMAGE_BYTES = 1024 * 1024;
const MAX_IMAGES_PER_POST = 4;
const IMAGES_PER_DAY = 40;
// R2 has no spending cap of its own and bills past its free tier (10 GB, 1M writes a month).
// These limits keep the whole network inside it, whatever anyone does.
const STORAGE_LIMIT_BYTES = 8 * 1024 ** 3;
const UPLOADS_PER_DAY = 2000;
// A place is kept to two decimals of a degree, about a kilometre: a neighbourhood, not a house.
const PLACE_DECIMALS = 2;
const EXACT_PLACE_DECIMALS = 5;
// "What's up" is one line, and it is erased a week after it was written.
const MAX_STATUS = 140;
const STATUS_MS = 7 * 24 * 60 * 60 * 1000;
const DAY_MS = 24 * 60 * 60 * 1000;
const YOUTUBE_ID = /^[\w-]{11}$/;
const VIDEO_CACHE_SECONDS = 24 * 60 * 60;
const GOOGLE_STATE_COOKIE = 'google_state';
const GOOGLE_STATE_PATH = '/api/auth/google';

const FRIEND_IDS = `
  SELECT addressee_id FROM friendships WHERE requester_id = ?1 AND status = 'accepted'
  UNION
  SELECT requester_id FROM friendships WHERE addressee_id = ?1 AND status = 'accepted'`;

function randomToken() {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  return btoa(String.fromCharCode(...bytes)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

async function sha256(text) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

export function findYoutubeId(text) {
  for (const [raw] of text.matchAll(/https?:\/\/[^\s<>"]+/g)) {
    try {
      const url = new URL(raw);
      const host = url.hostname.replace(/^(www|m|music)\./, '');
      let id = null;
      if (host === 'youtu.be') id = url.pathname.slice(1);
      else if (host === 'youtube.com' || host === 'youtube-nocookie.com') {
        id = url.searchParams.get('v') ?? url.pathname.match(/^\/(?:embed|shorts|live)\/([^/]+)/)?.[1];
      }
      if (/^[\w-]{11}$/.test(id ?? '')) return id;
    } catch {
      // Not a valid URL, keep looking.
    }
  }
  return null;
}

// Rebuilds a JPEG without its metadata, which is where phones put the GPS location.
// Browsers strip it too, but the server must not depend on that. Returns null if not a JPEG.
export function stripJpegMetadata(bytes) {
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  const kept = [bytes.subarray(0, 2)];
  let i = 2;
  while (i + 4 <= bytes.length) {
    if (bytes[i] !== 0xff) return null;
    const marker = bytes[i + 1];
    if (marker === 0xda) {
      kept.push(bytes.subarray(i));
      const out = new Uint8Array(kept.reduce((n, part) => n + part.length, 0));
      let at = 0;
      for (const part of kept) {
        out.set(part, at);
        at += part.length;
      }
      return out;
    }
    const end = i + 2 + ((bytes[i + 2] << 8) | bytes[i + 3]);
    if (end > bytes.length) return null;
    const isMetadata = (marker >= 0xe1 && marker <= 0xef) || marker === 0xfe;
    if (!isMetadata) kept.push(bytes.subarray(i, end));
    i = end;
  }
  return null;
}

function cleanText(value, max) {
  if (typeof value !== 'string') return null;
  const text = value.trim();
  return text && text.length <= max ? text : null;
}

async function readJson(c) {
  try {
    return await c.req.json();
  } catch {
    return {};
  }
}

function parseId(value) {
  return /^\d{1,15}$/.test(value) ? Number(value) : null;
}

function place(row) {
  return row.lat === null || row.lat === undefined ? null : { lat: row.lat, lng: row.lng };
}

function status(row, now = Date.now()) {
  return row.status_text && row.status_at > now - STATUS_MS ? { text: row.status_text, at: row.status_at } : null;
}

// The preferences: how the network behaves for one member, by their own choice. Each has the
// value it starts from. More will be added here, and the page shows them all in one place.
const PREFS = {
  // Enter publishes a post or a comment, and Shift+Enter breaks the line. Otherwise Enter
  // breaks the line and Ctrl+Enter publishes.
  enterPosts: false,
  // The same, for private messages.
  enterMessages: true,
};

function prefsOf(user) {
  let chosen = {};
  try {
    chosen = JSON.parse(user.prefs || '{}');
  } catch {
    // Nothing readable was kept, so everything follows the defaults.
  }
  return Object.fromEntries(Object.keys(PREFS).map((name) => [name, typeof chosen[name] === typeof PREFS[name] ? chosen[name] : PREFS[name]]));
}

function isLocalhost(c) {
  return ['localhost', '127.0.0.1'].includes(new URL(c.req.url).hostname);
}

function isAdmin(c) {
  return !!c.env.ADMIN_EMAIL && c.get('user')?.email === c.env.ADMIN_EMAIL;
}

// Whether someone with no invitation may open an account by themselves. OPEN_SIGNUP opens the
// door and can be taken away at once to close it. INVITE_ONLY by itself keeps the network to
// invitations, and a copy with neither setting (the developer's machine) is open.
function signupOpen(env) {
  return env.OPEN_SIGNUP === '1' || env.INVITE_ONLY !== '1';
}

// The internet address a request came from, as Cloudflare reports it. Only a hash of it is
// ever written down, so the database does not hold who came from where.
async function addressHash(c) {
  return sha256(`arrival:${c.req.header('CF-Connecting-IP') ?? 'unknown'}`);
}

// How many of a kind of arrival there were since a moment, from one address or from everywhere.
async function arrivalsSince(db, kind, since, ipHash = null) {
  const row = await db
    .prepare('SELECT COUNT(*) AS n FROM arrivals WHERE kind = ?1 AND created_at > ?2 AND (?3 IS NULL OR ip_hash = ?3)')
    .bind(kind, since, ipHash)
    .first();
  return row.n;
}

// Writes down an arrival, and lets go of the ones that are older than anyone asks about.
function recordArrival(db, kind, ipHash, now) {
  return db.batch([
    db.prepare('INSERT INTO arrivals (kind, ip_hash, created_at) VALUES (?, ?, ?)').bind(kind, ipHash, now),
    db.prepare('DELETE FROM arrivals WHERE created_at < ?').bind(now - DAY_MS),
  ]);
}

// Too many new accounts from this address today? Checked before an account is made by someone
// who was not invited, with Google or with a letter.
async function signupsExhausted(c, ipHash, now) {
  const limit = Number(c.env.SIGNUPS_PER_IP_PER_DAY ?? SIGNUPS_PER_IP_PER_DAY);
  return (await arrivalsSince(c.env.DB, 'account', now - DAY_MS, ipHash)) >= limit;
}

// The Gmail the network sends from: the admin's, if they connected it from /admin. The sender's
// name goes into the letter.
async function networkMailer(c) {
  if (!c.env.ADMIN_EMAIL) return null;
  return c.env.DB
    .prepare('SELECT m.user_id, m.refresh_token, u.name FROM mailers m JOIN users u ON u.id = m.user_id WHERE u.email = ?')
    .bind(c.env.ADMIN_EMAIL)
    .first();
}

async function imageUsage(c) {
  const row = await c.env.DB
    .prepare(`SELECT COALESCE(SUM(bytes), 0) AS bytes, COUNT(CASE WHEN created_at > ?1 THEN 1 END) AS today
      FROM (SELECT bytes, created_at FROM images UNION ALL SELECT bytes, created_at FROM group_files)`)
    .bind(Date.now() - 24 * 60 * 60 * 1000)
    .first();
  return {
    ...row,
    storageLimit: Number(c.env.STORAGE_LIMIT_BYTES ?? STORAGE_LIMIT_BYTES),
    uploadLimit: Number(c.env.UPLOADS_PER_DAY ?? UPLOADS_PER_DAY),
  };
}

function startSession(c, token) {
  setCookie(c, SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: 'Lax',
    secure: new URL(c.req.url).protocol === 'https:',
    path: '/',
    maxAge: SESSION_MS / 1000,
  });
}

// Enough of a session's hash to tell in the journal that two lines came from one device.
const sessionMark = (hash) => hash?.slice(0, 8) ?? null;
const SEEN_EVERY_MS = 60 * 60 * 1000;

// One line in the journal about this request. Whoever it is about is the logged in member,
// unless the line says otherwise (a login is about the one who just got in).
async function journal(c, kind, detail, about = {}) {
  await writeJournal(c.env.DB, {
    kind,
    detail,
    userId: about.userId ?? c.get('user')?.id,
    session: about.session ?? c.get('session'),
    device: deviceName(c.req.header('User-Agent')),
    requestId: c.get('requestId'),
  });
}

// Opens a session for the member on this device. `how` is the way they got in, for the journal.
// The session this browser held until now, of whichever account, ends: it has no other holder.
async function createSession(c, userId, how) {
  const session = randomToken();
  const hash = await sha256(session);
  const now = Date.now();
  const old = getCookie(c, SESSION_COOKIE);
  const oldHash = old ? await sha256(old) : null;
  const before = oldHash && (await c.env.DB.prepare('SELECT user_id FROM sessions WHERE token_hash = ?').bind(oldHash).first());
  await c.env.DB.batch([
    c.env.DB.prepare('INSERT INTO sessions (token_hash, user_id, expires_at, created_at, seen_at, device) VALUES (?, ?, ?, ?, ?, ?)')
      .bind(hash, userId, now + SESSION_MS, now, now, deviceName(c.req.header('User-Agent'))),
    c.env.DB.prepare('DELETE FROM sessions WHERE token_hash = ?').bind(oldHash),
    c.env.DB.prepare('DELETE FROM push_devices WHERE session_hash = ?').bind(oldHash),
  ]);
  startSession(c, session);
  const replaced = before ? (before.user_id === userId ? ', replacing their older session here' : `, replacing the session of member ${before.user_id} here`) : '';
  await journal(c, 'login', `${how}${replaced}`, { userId, session: sessionMark(hash) });
}

function googleRedirectUri(c) {
  return `${new URL(c.req.url).origin}/api/auth/google/callback`;
}

// Gmail ignores dots and case in the name part, so an invitation matches however it was typed.
export function normalizeGoogleEmail(value) {
  const email = String(value).trim().toLowerCase();
  const [name, domain] = email.split('@');
  if (!name || !domain) return null;
  return ['gmail.com', 'googlemail.com'].includes(domain) ? `${name.split('+')[0].replace(/\./g, '')}@gmail.com` : email;
}

// Trades the code from Google's redirect for Google's id of this person, with the verified
// address, name and picture of the account. The token arrives straight from Google over TLS,
// so its claims are checked but its signature need not be.
async function googleSubject(c, code) {
  const response = await fetch(c.env.GOOGLE_TOKEN_URL ?? 'https://oauth2.googleapis.com/token', {
    method: 'POST',
    body: new URLSearchParams({
      code,
      client_id: c.env.GOOGLE_CLIENT_ID,
      client_secret: c.env.GOOGLE_CLIENT_SECRET,
      redirect_uri: googleRedirectUri(c),
      grant_type: 'authorization_code',
    }),
  }).catch(() => null);
  const tokens = response?.ok ? await response.json().catch(() => null) : null;
  try {
    const payload = tokens.id_token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/');
    const claims = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(payload), (ch) => ch.charCodeAt(0))));
    const fromGoogle = ['https://accounts.google.com', 'accounts.google.com'].includes(claims.iss);
    if (!fromGoogle || claims.aud !== c.env.GOOGLE_CLIENT_ID || typeof claims.sub !== 'string') return null;
    const verified = claims.email_verified === true || claims.email_verified === 'true';
    return {
      sub: claims.sub,
      email: verified && claims.email ? normalizeGoogleEmail(claims.email) : null,
      address: verified && claims.email ? String(claims.email) : null,
      refreshToken: typeof tokens.refresh_token === 'string' ? tokens.refresh_token : null,
      scopes: typeof tokens.scope === 'string' ? tokens.scope.split(' ') : [],
      name: cleanText(claims.name, MAX_NAME),
      picture: typeof claims.picture === 'string' ? claims.picture : null,
    };
  } catch {
    return null;
  }
}

// A member's first picture is the one on their Google account, if they have one and have not
// chosen a picture here. Google's server is asked by ours, once. Anything unexpected is skipped
// quietly, and the member keeps the picture drawn from their name.
async function importGooglePicture(c, userId, picture) {
  try {
    const origin = c.env.GOOGLE_PICTURE_ORIGIN ?? 'https://lh3.googleusercontent.com';
    const url = new URL(picture);
    if (url.origin !== origin) return;
    const user = await c.env.DB.prepare('SELECT avatar_id FROM users WHERE id = ?').bind(userId).first();
    if (!user || user.avatar_id) return;
    // Google ends the address with the size it serves, like "=s96-c".
    url.pathname = url.pathname.replace(/=s\d+(-c)?$/, '=s400-c');
    const response = await fetch(url);
    if (!response.ok) return;
    const data = new Uint8Array(await response.arrayBuffer());
    // The letter Google draws for an account without a photo is not a JPEG, so it stops here too.
    const clean = data.length <= MAX_IMAGE_BYTES ? stripJpegMetadata(data) : null;
    if (!clean) return;
    const usage = await imageUsage(c);
    if (usage.bytes + clean.length > usage.storageLimit || usage.today >= usage.uploadLimit) return;
    const id = randomToken();
    await c.env.IMAGES.put(id, clean, { httpMetadata: { contentType: 'image/jpeg' } });
    await c.env.DB.batch([
      c.env.DB.prepare('INSERT INTO images (id, owner_id, created_at, bytes) VALUES (?, ?, ?, ?)').bind(id, userId, Date.now(), clean.length),
      c.env.DB.prepare('UPDATE users SET avatar_id = ? WHERE id = ? AND avatar_id IS NULL').bind(id, userId),
    ]);
  } catch {
    // No picture from Google this time.
  }
}

function serializePost(row, viewer, reactions) {
  return {
    id: row.id,
    author: { id: row.author_id, name: row.author_name, avatar: row.author_avatar },
    body: row.body,
    youtubeId: row.youtube_id,
    page: row.page_url ? {
      url: row.page_url,
      title: row.page_title,
      text: row.page_text,
      picture: row.page_picture ? `/api/posts/${row.id}/page-picture` : null,
      framable: row.page_framable !== 0,
    } : null,
    audience: row.audience,
    group: row.group_id ? { id: row.group_id, name: row.group_name } : null,
    createdAt: row.created_at,
    editedAt: row.edited_at ?? null,
    commentCount: row.comment_count,
    images: JSON.parse(row.image_ids),
    mine: viewer?.id === row.author_id,
    reactions: reactions?.get(row.id) ?? [],
    mentions: [],
    shares: null,
    shared: null,
  };
}

function serializeComment(row, viewer, post, reactions, tags) {
  return {
    mentions: row.removed_by ? [] : tags?.get(row.id) ?? [],
    id: row.id,
    author: { id: row.author_id, name: row.author_name, avatar: row.author_avatar },
    body: row.body,
    youtubeId: row.body ? findYoutubeId(row.body) : null,
    image: row.image_id,
    parentId: row.parent_id,
    createdAt: row.created_at,
    editedAt: row.removed_by ? null : row.edited_at ?? null,
    removedBy: row.removed_by,
    canEdit: !row.removed_by && viewer?.id === row.author_id,
    canRemove: !row.removed_by && !!viewer && (viewer.id === row.author_id || viewer.id === post.author_id),
    reactions: reactions?.get(row.id) ?? [],
  };
}

// An uploaded image that its owner has not used yet, in a post, a comment, a message, on their
// profile or as the cover of a group.
const UNUSED_IMAGE = `
  SELECT 1 FROM images WHERE id = ?1 AND owner_id = ?2 AND post_id IS NULL AND comment_id IS NULL AND message_id IS NULL
    AND NOT EXISTS (SELECT 1 FROM users WHERE avatar_id = ?1 OR cover_id = ?1)
    AND NOT EXISTS (SELECT 1 FROM network_groups WHERE cover_id = ?1)`;

// The five feelings that the network draws itself. Anything else is a single standard emoji.
const FEELINGS = ['love', 'funny', 'surprise', 'bored', 'anger'];
// The emoji that say the same as a drawn feeling count as it, so they are shown and counted together.
const SAME_FEELING = { '❤️': 'love', '😂': 'funny', '🤣': 'funny', '😮': 'surprise', '😲': 'surprise', '😑': 'bored', '🥱': 'bored', '😠': 'anger', '😡': 'anger' };
// Built from a string because the bundler does not read the "v" flag yet.
const ONE_EMOJI = new RegExp('^\\p{RGI_Emoji}$', 'v');
const MAX_REACTION_NAMES = 60;
const MAX_SHARE_NAMES = 200;

function feelingKind(value) {
  if (typeof value !== 'string' || value.length > 40) return null;
  if (FEELINGS.includes(value)) return value;
  return SAME_FEELING[value] ?? (ONE_EMOJI.test(value) ? value : null);
}

// What was felt about each of these posts (or comments), grouped by feeling, the most common
// first. Whoever is not logged in sees the counts without the names.
async function reactionsOf(db, column, ids, viewer, table = 'reactions') {
  const byTarget = new Map(ids.map((id) => [id, []]));
  if (!ids.length) return byTarget;
  const { results } = await db
    .prepare(`SELECT r.${column} AS target, r.kind, r.user_id, u.name FROM ${table} r JOIN users u ON u.id = r.user_id
      WHERE r.${column} IN (SELECT value FROM json_each(?)) ORDER BY r.created_at, r.rowid`)
    .bind(JSON.stringify(ids))
    .all();
  for (const row of results) {
    const groups = byTarget.get(row.target);
    let group = groups.find((item) => item.kind === row.kind);
    if (!group) groups.push(group = { kind: row.kind, count: 0, mine: false, people: [] });
    group.count++;
    if (viewer?.id === row.user_id) group.mine = true;
    if (viewer && group.people.length < MAX_REACTION_NAMES) group.people.push({ id: row.user_id, name: row.name });
  }
  for (const groups of byTarget.values()) groups.sort((a, b) => b.count - a.count);
  return byTarget;
}

const postReactions = (db, rows, viewer) => reactionsOf(db, 'post_id', rows.map((row) => row.id), viewer);

// Posts as the page shows them: with what was felt about each, how many times it was shared,
// and for a share, the post it quotes. The quote comes only to a viewer who may read the
// original post, so sharing never widens the audience that its writer chose.
async function showPosts(db, rows, viewer) {
  const viewerId = viewer?.id ?? 0;
  const list = (ids) => JSON.stringify([...new Set(ids)]);
  const quotedIds = rows.map((row) => row.shared_id).filter(Boolean);
  const quoted = !quotedIds.length ? [] : (await db
    .prepare(`${POST_SELECT} WHERE p.deleted_at IS NULL AND p.id IN (SELECT value FROM json_each(?2)) AND ${VISIBLE_TO}`)
    .bind(viewerId, list(quotedIds))
    .all()).results;
  const originals = [...rows.filter((row) => !row.shared_id), ...quoted];
  const [reactions, tags, counted] = await Promise.all([
    postReactions(db, rows, viewer),
    postMentions(db, [...rows, ...quoted].map((row) => row.id)),
    !originals.length ? { results: [] } : db
      .prepare(`SELECT shared_id, COUNT(*) AS n, MAX(CASE WHEN author_id = ?1 THEN id END) AS mine FROM posts
        WHERE shared_id IN (SELECT value FROM json_each(?2)) AND deleted_at IS NULL GROUP BY shared_id`)
      .bind(viewerId, list(originals.map((row) => row.id)))
      .all(),
  ]);
  const counts = new Map(counted.results.map((row) => [row.shared_id, row]));
  const original = (row, feelings) => ({
    ...serializePost(row, viewer, feelings),
    mentions: tags.get(row.id) ?? [],
    shares: { count: counts.get(row.id)?.n ?? 0, mine: counts.get(row.id)?.mine ?? null },
  });
  return rows.map((row) => {
    if (!row.shared_id) return original(row, reactions);
    const source = quoted.find((other) => other.id === row.shared_id);
    return { ...serializePost(row, viewer, reactions), mentions: tags.get(row.id) ?? [], shared: { post: source ? original(source) : null, gone: !!row.shared_gone } };
  });
}

// Sets, replaces or takes back the feeling of the member about one post or one comment. Whoever
// wrote it (owner) is told, once, if they may still read the post it is on.
async function react(c, column, id, post, owner) {
  const db = c.env.DB;
  const user = c.get('user');
  const clear = db.prepare(`DELETE FROM reactions WHERE ${column} = ? AND user_id = ?`).bind(id, user.id);
  if (c.req.method === 'DELETE') await clear.run();
  else {
    const kind = feelingKind((await readJson(c)).kind);
    if (!kind) return c.json({ error: 'אפשר לבחור רגש אחד, או אימוג׳י אחד' }, 400);
    await db.batch([clear, db.prepare(`INSERT INTO reactions (${column}, user_id, kind, created_at) VALUES (?, ?, ?, ?)`).bind(id, user.id, kind, Date.now())]);
    const onPost = column === 'post_id';
    if ((await readersOf(db, post, [owner])).length) {
      await notify(c, user, [{ user: owner, kind: 'felt', post: post.id, comment: onPost ? null : id, feeling: kind, onShare: onPost && !!post.shared_id }]);
    }
  }
  return c.json({ reactions: (await reactionsOf(db, column, [id], user)).get(id) });
}

const POST_SELECT = `
  SELECT p.*, u.name AS author_name, u.avatar_id AS author_avatar,
    (SELECT COUNT(*) FROM comments c WHERE c.post_id = p.id) AS comment_count,
    (SELECT deleted_at IS NOT NULL FROM posts WHERE id = p.shared_id) AS shared_gone,
    (SELECT json_group_array(id) FROM (SELECT id FROM images WHERE post_id = p.id ORDER BY position)) AS image_ids,
    (SELECT name FROM network_groups WHERE id = p.group_id) AS group_name
  FROM posts p JOIN users u ON u.id = p.author_id`;

// Whether the viewer (?1) may read the post p: a post in a group, when they are in the group;
// any other post when it is public, their own, or written by a friend.
const IN_GROUP = (group) => `${group} IN (SELECT group_id FROM group_members WHERE user_id = ?1)`;
const VISIBLE_TO = `(CASE WHEN p.group_id IS NOT NULL THEN ${IN_GROUP('p.group_id')}
  ELSE (p.audience = 'public' OR p.author_id = ?1 OR p.author_id IN (${FRIEND_IDS})) END)`;

async function inGroup(db, group, user) {
  return !!(user && await db.prepare('SELECT 1 FROM group_members WHERE group_id = ? AND user_id = ?').bind(group, user).first());
}

async function areFriends(db, a, b) {
  const row = await db
    .prepare(`SELECT 1 FROM friendships WHERE status = 'accepted'
      AND ((requester_id = ?1 AND addressee_id = ?2) OR (requester_id = ?2 AND addressee_id = ?1))`)
    .bind(a, b)
    .first();
  return !!row;
}

// Whether these two may write to each other: friends may, and anyone may write with the bot of
// the network (migrations/0025_bot.sql), which answers members in its own name.
async function mayWrite(db, a, b) {
  if (await areFriends(db, a, b)) return true;
  return !!(await db.prepare('SELECT 1 FROM users WHERE id IN (?, ?) AND bot = 1').bind(a, b).first());
}

// The two people of a conversation are kept smaller id first, so each pair has one row.
function conversationOf(db, a, b) {
  return db.prepare('SELECT * FROM conversations WHERE low_id = ? AND high_id = ?').bind(Math.min(a, b), Math.max(a, b)).first();
}

const MESSAGE_SELECT = 'SELECT m.*, (SELECT id FROM images WHERE message_id = m.id) AS image_id FROM messages m';

// Messages from the other side that this member has not seen yet, in all their conversations.
const UNREAD_MESSAGES = `
  SELECT COUNT(*) AS n FROM conversations k JOIN messages m ON m.conversation_id = k.id
    AND m.id > CASE WHEN k.low_id = ?1 THEN k.low_read ELSE k.high_read END
  WHERE (k.low_id = ?1 OR k.high_id = ?1) AND m.sender_id <> ?1 AND m.removed_at IS NULL`;

function serializeMessage(row, viewerId, reactions) {
  return {
    id: row.id,
    mine: row.sender_id === viewerId,
    body: row.body,
    image: row.image_id ?? null,
    at: row.created_at,
    removed: !!row.removed_at,
    reactions: reactions?.get(row.id) ?? [],
  };
}

const messageReactions = (db, ids, viewer) => reactionsOf(db, 'message_id', ids, viewer, 'message_reactions');

// Whoever joins by invitation starts as a friend of the person who invited them.
async function befriend(db, inviter, joined, now) {
  await db
    .prepare(`INSERT INTO friendships (requester_id, addressee_id, status, created_at)
      VALUES (?, ?, 'accepted', ?) ON CONFLICT DO NOTHING`)
    .bind(inviter, joined, now)
    .run();
}

// The invitation that waits for an address, taken now: whoever sent it, and the name they knew
// the person by. Null when nobody invited this address.
async function takeInvite(db, email, now) {
  return db
    .prepare(`UPDATE login_tokens SET used_at = ?1 WHERE token_hash = (SELECT token_hash FROM login_tokens
        WHERE email = ?2 AND invited_by IS NOT NULL AND used_at IS NULL AND expires_at > ?1 ORDER BY created_at DESC LIMIT 1)
      RETURNING invited_by, name`)
    .bind(now, email)
    .first();
}

// A new member starts as a friend of whoever invited them, who is told that they came.
async function welcomeInvited(c, invite, user, now) {
  await befriend(c.env.DB, invite.invited_by, user.id, now);
  await notify(c, { id: user.id, name: invite.name ?? user.name ?? '' }, [{ user: invite.invited_by, kind: 'joined' }]);
}

const BLOCKED_MESSAGE = 'החשבון הזה נחסם. אפשר לכתוב למי שמנהל את הרשת.';

async function loadVisiblePost(c, id) {
  const db = c.env.DB;
  const viewer = c.get('user');
  const post = await db.prepare(`${POST_SELECT} WHERE p.id = ? AND p.deleted_at IS NULL`).bind(id).first();
  if (!post) return null;
  if (post.group_id) return (await inGroup(db, post.group_id, viewer?.id)) ? post : null;
  if (post.audience === 'public' || viewer?.id === post.author_id) return post;
  return viewer && (await areFriends(db, viewer.id, post.author_id)) ? post : null;
}

// ---------- Notices ----------

// The kinds of notices, in the groups that the page filters by and that a member can silence.
const NOTICE_GROUPS = {
  comments: ['comment', 'reply', 'thread'],
  feelings: ['felt'],
  shares: ['share', 'reshare'],
  friends: ['request', 'accepted', 'joined'],
  mentions: ['mention'],
  groups: ['grouppost'],
};
// What can be pushed: the notices, private messages, and the posts of friends. Messages and posts
// have places of their own (the messages and the feed), so they are pushed and not listed on the
// notices page.
const PUSH_GROUPS = ['messages', ...Object.keys(NOTICE_GROUPS), 'posts'];
const TOLD_ONCE = ['felt', 'share', 'reshare', 'request', 'accepted', 'joined', 'mention'];
const NOTICES_PAGE = 30;
const MAX_PUSH_DEVICES = 10;
const FEELING_EMOJI = { love: '❤️', funny: '😂', surprise: '😮', bored: '😑', anger: '😠' };
const noticeGroup = (kind) => Object.keys(NOTICE_GROUPS).find((group) => NOTICE_GROUPS[group].includes(kind));

// What a notice says after the name of whoever did it. The words name the thing that happened
// and not the person, so they read the same about a woman and about a man.
function noticeText(kind, { onShare = false, onComment = false, group = null } = {}) {
  switch (kind) {
    case 'grouppost': return group ? `פוסט חדש בקבוצה "${group}"` : 'פוסט חדש בקבוצה';
    case 'comment': return onShare ? 'תגובה לשיתוף שלך' : 'תגובה לפוסט שלך';
    case 'reply': return 'תשובה לתגובה שלך';
    case 'thread': return 'תגובה נוספת בשרשור שכתבת בו';
    case 'felt': return onComment ? 'על התגובה שלך' : onShare ? 'על השיתוף שלך' : 'על הפוסט שלך';
    case 'share': return 'שיתוף של הפוסט שלך';
    case 'reshare': return 'שיתוף נוסף, דרך השיתוף שלך';
    case 'request': return 'בקשת חברות';
    case 'accepted': return 'בקשת החברות שלך אושרה';
    case 'mention': return onComment ? 'תיוג שלך בתגובה' : 'תיוג שלך בפוסט';
    default: return 'הצטרפות לרשת, בהזמנתך';
  }
}

// Where a notice leads: to the comment itself, to the share if the member may open it, to the
// requests, or to the person.
function noticePath(kind, { post, comment, share, shareVisible, actor }) {
  if (kind === 'request') return '/friends';
  if (kind === 'accepted' || kind === 'joined') return `/u/${actor}`;
  if (kind === 'share' || kind === 'reshare') return `/p/${shareVisible ? share : post}`;
  return `/p/${post}${comment ? `?c=${comment}` : ''}`;
}

// The notices of the member (?1) that still stand. A notice falls away when its post or comment
// was deleted, when the member may no longer read the post, when the feeling was taken back or
// the request is no longer waiting. So the page and the count never tell of what is gone.
const NOTICE_FROM = `
  FROM notices n JOIN users u ON u.id = n.actor_id
  LEFT JOIN posts p ON p.id = n.post_id
  LEFT JOIN comments m ON m.id = n.comment_id
  LEFT JOIN posts s ON s.id = n.share_id
  WHERE n.user_id = ?1 AND u.name <> ''
    AND (n.post_id IS NULL OR (p.deleted_at IS NULL AND ${VISIBLE_TO}))
    AND (n.comment_id IS NULL OR m.removed_by IS NULL)
    AND (n.share_id IS NULL OR s.deleted_at IS NULL)
    AND CASE n.kind
      WHEN 'felt' THEN CASE WHEN n.comment_id IS NULL
        THEN EXISTS (SELECT 1 FROM reactions r WHERE r.post_id = n.post_id AND r.user_id = n.actor_id)
        ELSE EXISTS (SELECT 1 FROM reactions r WHERE r.comment_id = n.comment_id AND r.user_id = n.actor_id) END
      WHEN 'request' THEN EXISTS (SELECT 1 FROM friendships f
        WHERE f.requester_id = n.actor_id AND f.addressee_id = ?1 AND f.status = 'pending')
      WHEN 'accepted' THEN n.actor_id IN (${FRIEND_IDS})
      WHEN 'mention' THEN EXISTS (SELECT 1 FROM mentions x
        WHERE x.user_id = ?1 AND x.post_id = n.post_id AND IFNULL(x.comment_id, 0) = IFNULL(n.comment_id, 0))
      ELSE 1 END`;

// The notices that came since the member last opened their notices page, on any device.
const UNSEEN_NOTICES = `SELECT COUNT(*) AS unseen ${NOTICE_FROM} AND n.at > (SELECT notices_seen_at FROM users WHERE id = ?1)`;

const NOTICE_SELECT = `
  SELECT n.id, n.kind, n.at, n.opened_at, n.post_id, n.comment_id, n.share_id,
    u.id AS actor_id, u.name AS actor_name, u.avatar_id AS actor_avatar,
    SUBSTR(p.body, 1, 160) AS post_body, p.shared_id IS NOT NULL AND p.author_id = ?1 AS on_share,
    SUBSTR(m.body, 1, 240) AS comment_body, EXISTS (SELECT 1 FROM images WHERE comment_id = m.id) AS comment_image,
    (SELECT SUBSTR(top.body, 1, 160) FROM comments top WHERE top.id = m.parent_id AND top.removed_by IS NULL) AS thread_body,
    CASE WHEN n.kind = 'felt' THEN (SELECT r.kind FROM reactions r WHERE r.user_id = n.actor_id
      AND (r.comment_id = n.comment_id OR (n.comment_id IS NULL AND r.post_id = n.post_id))) END AS feeling,
    s.audience = 'public' OR s.author_id IN (${FRIEND_IDS}) AS share_visible, SUBSTR(s.body, 1, 240) AS share_body,
    (SELECT name FROM network_groups WHERE id = p.group_id) AS group_name
  ${NOTICE_FROM}`;

// A notice as the page shows it: who, what happened, what they wrote (words), and which of the
// member's own words it was about.
function serializeNotice(row, seenAt) {
  const tagged = row.kind === 'mention';
  const inGroupPost = row.kind === 'grouppost';
  const wrote = NOTICE_GROUPS.comments.includes(row.kind) || (tagged && row.comment_id !== null);
  const onComment = (row.kind === 'felt' || tagged) && row.comment_id !== null;
  // A tag shows the words it stands in: the comment, or the post itself.
  const words = wrote ? row.comment_body : tagged || inGroupPost ? row.post_body : row.share_id && row.share_visible ? row.share_body : null;
  const about = inGroupPost ? null : tagged ? (onComment ? row.post_body : null)
    : row.kind === 'reply' || row.kind === 'thread' ? row.thread_body : onComment ? row.comment_body : row.post_body;
  return {
    id: row.id,
    kind: row.kind,
    at: row.at,
    fresh: row.at > seenAt,
    opened: row.opened_at !== null,
    actor: { id: row.actor_id, name: row.actor_name, avatar: row.actor_avatar },
    text: noticeText(row.kind, { onShare: !!row.on_share, onComment, group: row.group_name }),
    feeling: row.feeling ?? null,
    words: words || null,
    image: wrote && !!row.comment_image,
    about: about || null,
    path: noticePath(row.kind, { post: row.post_id, comment: row.comment_id, share: row.share_id, shareVisible: !!row.share_visible, actor: row.actor_id }),
  };
}

// Work that goes on after the answer was sent, so nobody waits for a push service.
function later(c, work) {
  const done = work.catch((error) => writeLog(c.env.DB, { source: 'server', level: 'error', message: `push: ${error.message}`, stack: error.stack }));
  try {
    c.executionCtx.waitUntil(done);
  } catch {
    // Nothing keeps the request open here, and the work goes on by itself.
  }
}

// Pushes a message to every device where the member asked for it and is still logged in,
// unless they silenced this kind, silenced the person it comes from (from), or asked for quiet
// until later. The example push that the member asks for themselves goes out even in a quiet
// time. A device that has unsubscribed is forgotten. Returns how many devices took it.
// A device whose session was not used for two weeks is not pushed to: Ori's phone kept an old
// registration beside the new one after the app's data was cleared (8/12/2026), so every push
// reached it twice (22/12/2026). The row stays; the device comes back the moment it is used.
async function pushTo(c, userId, group, message, from = null) {
  if (!pushReady(c.env)) return 0;
  const db = c.env.DB;
  const { results: devices } = await db
    .prepare(`SELECT d.endpoint, d.p256dh, d.auth FROM push_devices d
      JOIN sessions s ON s.token_hash = d.session_hash AND s.user_id = d.user_id AND s.expires_at > ?2
        AND IFNULL(s.seen_at, s.created_at) > ?2 - 1209600000
      JOIN users u ON u.id = d.user_id
      WHERE d.user_id = ?1 AND INSTR(',' || u.push_muted || ',', ',' || ?3 || ',') = 0
        AND (?3 = 'test' OR IFNULL(u.push_quiet_until, 0) <= ?2)
        AND NOT EXISTS (SELECT 1 FROM push_silenced WHERE user_id = ?1 AND other_id = ?4)`)
    .bind(userId, Date.now(), group, from ?? 0)
    .all();
  if (!devices.length) return 0;
  // The number that the icon of the app carries: everything that waits for the member.
  const [unseen, unread] = (await db.batch([db.prepare(UNSEEN_NOTICES).bind(userId), db.prepare(UNREAD_MESSAGES).bind(userId)]))
    .map((part) => part.results[0]);
  const sender = new URL(c.req.url).origin;
  const taken = await Promise.all(devices.map(async (device) => {
    const status = await sendPush(c.env, device, { ...message, count: unseen.unseen + unread.n }, sender).catch((error) => error.message);
    if (status >= 200 && status < 300) return 1;
    if (status === 404 || status === 410) await db.prepare('DELETE FROM push_devices WHERE endpoint = ?').bind(device.endpoint).run();
    else await writeLog(db, { source: 'server', level: 'warn', userId, message: `push to ${new URL(device.endpoint).hostname}: ${status}` });
    return 0;
  }));
  return taken.reduce((sum, one) => sum + one, 0);
}

// Tells members what the actor has just done around them: a line on their notices page, and a
// push. A notice of a kind that is told once, and is already there, is not told again unless a
// day has passed, so nobody can ring a person over and over.
async function notify(c, actor, notices) {
  const db = c.env.DB;
  const now = Date.now();
  const fresh = [];
  for (const notice of notices) {
    const { user, kind, post = null, comment = null, share = null } = notice;
    if (user === actor.id) continue;
    if (TOLD_ONCE.includes(kind)) {
      const old = await db
        .prepare('SELECT id, at FROM notices WHERE user_id = ? AND actor_id = ? AND kind = ? AND IFNULL(post_id, 0) = ? AND IFNULL(comment_id, 0) = ?')
        .bind(user, actor.id, kind, post ?? 0, comment ?? 0)
        .first();
      if (old) {
        const again = old.at < now - DAY_MS;
        await db.prepare('UPDATE notices SET share_id = ?, at = ? WHERE id = ?').bind(share, again ? now : old.at, old.id).run();
        if (again) fresh.push(notice);
        continue;
      }
    }
    const row = await db
      .prepare(`INSERT INTO notices (user_id, actor_id, kind, at, post_id, comment_id, share_id) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT DO NOTHING RETURNING id`)
      .bind(user, actor.id, kind, now, post, comment, share)
      .first();
    if (row) fresh.push(notice);
  }
  // Someone who has not chosen a name yet is told about on the page, once they have one.
  if (!actor.name || !fresh.length) return;
  later(c, Promise.all(fresh.map((notice) => {
    const text = noticeText(notice.kind, { onShare: notice.onShare, onComment: (notice.kind === 'felt' || notice.kind === 'mention') && !!notice.comment, group: notice.group });
    const body = notice.feeling ? `${FEELING_EMOJI[notice.feeling] ?? notice.feeling} ${text}` : notice.words ? `${text}: ${notice.words}` : text;
    return pushTo(c, notice.user, noticeGroup(notice.kind), {
      title: actor.name,
      body,
      path: noticePath(notice.kind, { ...notice, actor: actor.id }),
    }, actor.id);
  })));
}

// Of these members, those who may read the post: everyone when it is public, and otherwise its
// writer and the writer's friends. Nobody is told about words they are not allowed to open.
async function readersOf(db, post, ids) {
  if (post.group_id && ids.length) {
    const { results } = await db
      .prepare('SELECT user_id AS id FROM group_members WHERE group_id = ?1 AND user_id IN (SELECT value FROM json_each(?2))')
      .bind(post.group_id, JSON.stringify(ids))
      .all();
    return results.map((row) => row.id);
  }
  if (post.audience === 'public' || !ids.length) return ids;
  const { results } = await db
    .prepare(`SELECT value AS id FROM json_each(?2) WHERE value = ?1 OR value IN (${FRIEND_IDS})`)
    .bind(post.author_id, JSON.stringify(ids))
    .all();
  return results.map((row) => row.id);
}

// The people whose doings the member (?1) silenced, for the preferences and the notices page.
const SILENCED_SELECT = `SELECT u.id, u.name, u.avatar_id AS avatar FROM push_silenced s JOIN users u ON u.id = s.other_id
  WHERE s.user_id = ?1 ORDER BY s.created_at DESC`;

// Pushes something new that the author did to those of the given members (ids) who have a device
// that asked for pushes. It goes out after the answer, since a member may have many friends,
// and every push still passes through pushTo, which keeps the silenced kinds, people and hours.
function pushMany(c, ids, group, message, author) {
  if (!pushReady(c.env) || !ids.length) return;
  later(c, (async () => {
    const { results } = await c.env.DB
      .prepare('SELECT DISTINCT user_id AS id FROM push_devices WHERE user_id IN (SELECT value FROM json_each(?1)) AND user_id <> ?2')
      .bind(JSON.stringify(ids), author)
      .all();
    await Promise.all(results.map((row) => pushTo(c, row.id, group, message, author)));
  })());
}

// A new post of a member is pushed to their friends, except those who were already told about
// it in another way (a tag, a share of their own post). Friends may read every post that is not
// in a group, but the readers are checked anyway, so that nobody is pushed words they may not open.
async function pushNewPost(c, author, post, message, skip = []) {
  if (!author.name || !pushReady(c.env)) return;
  const { results } = await c.env.DB.prepare(`SELECT id FROM users WHERE id IN (${FRIEND_IDS})`).bind(author.id).all();
  const readers = await readersOf(c.env.DB, post, results.map((row) => row.id).filter((id) => !skip.includes(id)));
  pushMany(c, readers, 'posts', message, author.id);
}

// The end of a quiet time that the member chose: an hour, eight hours, or until seven in the
// morning in Israel, whichever morning comes first. The clock of Israel moves twice a year, so
// the hour is found by asking what the time there is, and not by adding a fixed offset.
const QUIET_SPANS = ['hour', 'eight', 'morning'];
function quietUntil(span, now = Date.now()) {
  if (span === 'hour') return now + 60 * 60 * 1000;
  if (span === 'eight') return now + 8 * 60 * 60 * 1000;
  const israel = (at) => {
    const parts = Object.fromEntries(new Intl.DateTimeFormat('en-US', {
      timeZone: 'Asia/Jerusalem', hourCycle: 'h23', year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric',
    }).formatToParts(at).map((part) => [part.type, Number(part.value)]));
    return Date.UTC(parts.year, parts.month - 1, parts.day, parts.hour, parts.minute, parts.second) - Math.floor(at / 1000) * 1000;
  };
  const here = new Date(now + israel(now));
  let morning = Date.UTC(here.getUTCFullYear(), here.getUTCMonth(), here.getUTCDate(), 7);
  if (morning <= now + israel(now)) morning += DAY_MS;
  // Seven o'clock as Israel reads it, turned back into the time of the world.
  return morning - israel(morning - israel(now));
}

// ---------- Tags ----------

const MAX_MENTIONS = 20;

// Writes the tags of a post or of a comment as they stand in its words now, and returns the
// members who were not tagged there before. Only friends of the writer can be tagged, the
// browser says which (two friends may share a name), and a tag counts only while "@name" is in
// the words. A browser that says nothing leaves the tags that are still written.
async function setMentions(db, writer, { post, comment = null }, body, ids) {
  const { results: old } = await db
    .prepare('SELECT user_id AS id, label FROM mentions WHERE post_id = ? AND IFNULL(comment_id, 0) = ? ORDER BY id')
    .bind(post, comment ?? 0)
    .all();
  const wanted = ids === undefined ? old.map((tag) => tag.id)
    : Array.isArray(ids) ? [...new Set(ids.filter((id) => Number.isInteger(id)))].slice(0, 100) : [];
  if (!old.length && (!wanted.length || !body.includes('@'))) return [];
  const { results: friends } = !wanted.length ? { results: [] } : await db
    .prepare(`SELECT id, name FROM users WHERE name <> '' AND id IN (SELECT value FROM json_each(?2)) AND id IN (${FRIEND_IDS})`)
    .bind(writer, JSON.stringify(wanted))
    .all();
  const now = [];
  for (const id of wanted) {
    const kept = old.find((tag) => tag.id === id && body.includes(`@${tag.label}`));
    const friend = friends.find((other) => other.id === id);
    const label = kept?.label ?? (friend && body.includes(`@${friend.name}`) ? friend.name : null);
    if (label && now.length < MAX_MENTIONS) now.push({ id, label });
  }
  const same = now.length === old.length && now.every((tag, index) => tag.id === old[index].id && tag.label === old[index].label);
  if (!same) {
    await db.batch([
      db.prepare('DELETE FROM mentions WHERE post_id = ? AND IFNULL(comment_id, 0) = ?').bind(post, comment ?? 0),
      ...now.map((tag) => db.prepare('INSERT INTO mentions (post_id, comment_id, user_id, label) VALUES (?, ?, ?, ?)').bind(post, comment, tag.id, tag.label)),
    ]);
  }
  return now.filter((tag) => !old.some((before) => before.id === tag.id)).map((tag) => tag.id);
}

// The tags in the words of these posts (not of their comments), by post: who, and the name as written.
async function postMentions(db, ids) {
  const found = new Map();
  if (!ids.length) return found;
  const { results } = await db
    .prepare('SELECT post_id, user_id, label FROM mentions WHERE comment_id IS NULL AND post_id IN (SELECT value FROM json_each(?)) ORDER BY id')
    .bind(JSON.stringify([...new Set(ids)]))
    .all();
  for (const row of results) found.set(row.post_id, [...(found.get(row.post_id) ?? []), { id: row.user_id, name: row.label }]);
  return found;
}

const app = new Hono();

// The Android app (android/) shows the network without an address bar only because the site
// vouches for it here, by the fingerprint of the key the APK is signed with.
const ANDROID_APP = {
  package: 'il.pardes.freenetwork',
  fingerprint: '19:B0:34:EE:64:B7:F3:48:A6:DA:41:93:28:64:DC:87:06:F3:D5:FB:2C:2E:10:A7:62:70:E5:0B:BF:AB:B8:F0',
};

app.get('/.well-known/assetlinks.json', (c) => c.json([{
  relation: ['delegate_permission/common.handle_all_urls'],
  target: { namespace: 'android_app', package_name: ANDROID_APP.package, sha256_cert_fingerprints: [ANDROID_APP.fingerprint] },
}]));

// The philosophy on /why is public. The claims about Facebook have not been checked by a
// lawyer yet, so only members see them: for everyone else they are cut out of the page.
app.get('/why*', async (c) => {
  const page = await c.env.ASSETS.fetch(new URL('/why', c.req.url));
  const shown = (await sessionUser(c))
    ? page
    : new HTMLRewriter().on('[data-unreviewed]', { element: (element) => element.remove() }).transform(page);
  const response = new Response(shown.body, shown);
  response.headers.set('Cache-Control', 'private, no-store');
  return response;
});

// A link preview (WhatsApp, Telegram) only shows a picture whose address is absolute, and the
// address depends on where the network is served from.
app.get('/intro', async (c) => {
  const page = await c.env.ASSETS.fetch(new URL('/intro', c.req.url));
  const origin = new URL(c.req.url).origin;
  return new HTMLRewriter()
    .on('meta[property="og:image"]', { element: (element) => element.setAttribute('content', `${origin}/video/intro.jpg`) })
    .on('meta[property="og:url"]', { element: (element) => element.setAttribute('content', `${origin}/intro`) })
    .transform(page);
});

// Static assets ignore Range, and an iPhone refuses to play a film it cannot ask for in pieces.
export function byteRange(header, size) {
  const found = /^bytes=(\d*)-(\d*)$/.exec(header ?? '');
  if (!found || (found[1] === '' && found[2] === '')) return null;
  let start;
  let end;
  if (found[1] === '') {
    start = Math.max(0, size - Number(found[2]));
    end = size - 1;
  } else {
    start = Number(found[1]);
    end = found[2] === '' ? size - 1 : Math.min(Number(found[2]), size - 1);
  }
  return start <= end && start < size ? { start, end } : false;
}

app.get('/video/*', async (c) => {
  const asset = await c.env.ASSETS.fetch(new Request(new URL(c.req.path, c.req.url)));
  const type = asset.headers.get('Content-Type') ?? '';
  if (!asset.ok || !/^(video|image)\//.test(type)) return c.notFound();
  const headers = new Headers(asset.headers);
  headers.set('Accept-Ranges', 'bytes');
  const wanted = c.req.header('Range');
  if (!wanted) return new Response(asset.body, { status: 200, headers });
  const bytes = await asset.arrayBuffer();
  const range = byteRange(wanted, bytes.byteLength);
  if (range === null) {
    headers.set('Content-Length', String(bytes.byteLength));
    return new Response(bytes, { status: 200, headers });
  }
  if (range === false) {
    headers.set('Content-Range', `bytes */${bytes.byteLength}`);
    headers.delete('Content-Length');
    return new Response(null, { status: 416, headers });
  }
  headers.set('Content-Range', `bytes ${range.start}-${range.end}/${bytes.byteLength}`);
  headers.set('Content-Length', String(range.end - range.start + 1));
  return new Response(bytes.slice(range.start, range.end + 1), { status: 206, headers });
});

function requestLog(c, fields) {
  return {
    source: 'server',
    requestId: c.get('requestId'),
    userId: c.get('user')?.id,
    method: c.req.method,
    path: c.req.path,
    ...fields,
  };
}

app.use('/api/*', async (c, next) => {
  const requestId = crypto.randomUUID().slice(0, 8);
  c.set('requestId', requestId);
  const started = Date.now();
  await next();
  c.header('X-Request-Id', requestId);
  // What the network answers is for whoever asked, now. Nothing keeps a copy, unless the answer
  // itself says it may be kept (a video's title, a picture).
  if (!c.res.headers.has('Cache-Control')) c.header('Cache-Control', 'private, no-store');

  // 401 and 404 are normal traffic. Any other refusal may mean the app sent something wrong.
  const { status } = c.res;
  if (status >= 400 && status < 500 && status !== 401 && status !== 404) {
    const { error } = await c.res.clone().json().catch(() => ({}));
    await writeLog(c.env.DB, requestLog(c, { level: 'warn', status, message: error }));
  }
  console.log(JSON.stringify({ requestId, method: c.req.method, path: c.req.path, status, ms: Date.now() - started }));
});

app.onError(async (error, c) => {
  await writeLog(c.env.DB, requestLog(c, { level: 'error', status: 500, message: error.message, stack: error.stack }));
  return c.json({ error: 'משהו השתבש בשרת', requestId: c.get('requestId') }, 500);
});

app.post('/api/client-log', async (c) => {
  const { message, stack, path } = await readJson(c);
  if (typeof message !== 'string') return c.json({ error: 'חסרה הודעה' }, 400);
  await writeLog(c.env.DB, {
    source: 'client',
    level: 'error',
    requestId: c.get('requestId'),
    userId: c.get('user')?.id,
    path: typeof path === 'string' ? path.slice(0, 200) : null,
    message,
    stack: typeof stack === 'string' ? stack : null,
  });
  return c.json({ ok: true });
});

async function sessionUser(c) {
  const token = getCookie(c, SESSION_COOKIE);
  if (!token) return null;
  const hash = await sha256(token);
  const now = Date.now();
  const user = await c.env.DB
    .prepare(`SELECT u.id, u.name, u.email, u.avatar_id, u.cover_id, u.google_sub, u.lat, u.lng, u.status_text, u.status_at, u.notices_seen_at, u.push_muted, u.push_quiet_until, u.prefs, u.bot, u.name_alts, u.name_alts_by_hand, s.seen_at AS session_seen
      FROM sessions s JOIN users u ON u.id = s.user_id
      WHERE s.token_hash = ? AND s.expires_at > ? AND u.blocked_at IS NULL`)
    .bind(hash, now)
    .first();
  if (!user) return null;
  c.set('session', sessionMark(hash));
  // When the session was last used is kept to the hour: enough to tell a device that is in use
  // from one that was forgotten, without a write on every request.
  if (now - (user.session_seen ?? 0) > SEEN_EVERY_MS) {
    later(c, c.env.DB.prepare('UPDATE sessions SET seen_at = ?, device = ? WHERE token_hash = ?').bind(now, deviceName(c.req.header('User-Agent')), hash).run());
  }
  return user;
}

app.use('/api/*', async (c, next) => {
  const user = await sessionUser(c);
  if (user) c.set('user', user);
  await next();
});

// The browser tells that the network was opened in it, and how: as the installed app, from the
// home screen or in a plain browser, and what brought it here. Only words from a short list of
// letters are kept, so nothing a person wrote can ride in.
const JOURNAL_WORD = /^[\w.:/-]{1,80}$/;

app.post('/api/journal', async (c) => {
  const input = await readJson(c);
  const words = ['mode', 'display', 'from', 'path', 'app', 'note', 'device']
    .filter((name) => typeof input[name] === 'string' && JOURNAL_WORD.test(input[name]))
    .map((name) => `${name}=${input[name]}`);
  await journal(c, 'open', words.join(' '));
  return c.json({ ok: true });
});

async function requireUser(c, next) {
  if (!c.get('user')) return c.json({ error: 'צריך להתחבר' }, 401);
  await next();
}

async function requireAdmin(c, next) {
  if (!c.get('user')) return c.json({ error: 'צריך להתחבר' }, 401);
  if (!isAdmin(c)) return c.json({ error: 'אין הרשאה' }, 403);
  await next();
}

// A login link by mail, for whoever types their address on the login screen: a member without
// Google, or someone new. The letter leaves from the admin's Gmail, so an address and the whole
// network are each held to a few letters. The answer is the same whether the address belongs
// to a member or not, so the screen gives away nobody's membership.
app.post('/api/auth/request', async (c) => {
  const { email: rawEmail } = await readJson(c);
  const typed = typeof rawEmail === 'string' ? rawEmail.trim() : '';
  const email = typed.length <= 254 && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(typed) ? normalizeGoogleEmail(typed) : null;
  if (!email || email.endsWith(NO_MAILBOX)) return c.json({ error: 'כתובת המייל לא תקינה' }, 400);

  const db = c.env.DB;
  const now = Date.now();
  const recent = await db
    .prepare('SELECT COUNT(*) AS n FROM login_tokens WHERE email = ? AND created_at > ?')
    .bind(email, now - 60 * 60 * 1000)
    .first();
  if (recent.n >= LOGIN_REQUESTS_PER_HOUR) return c.json({ error: 'יותר מדי ניסיונות, נסו שוב בעוד שעה' }, 429);

  // The dev shortcut works only on localhost, even if the variable leaks into production.
  const devLogin = c.env.DEV_LOGIN === '1' && isLocalhost(c);
  const mailer = await networkMailer(c);
  if (!mailer && !devLogin) return c.json({ error: 'שליחת מיילים עוד לא הוגדרה' }, 503);
  if (mailer) {
    const ip = await addressHash(c);
    if ((await arrivalsSince(db, 'letter', now - 60 * 60 * 1000, ip)) >= Number(c.env.LOGIN_LETTERS_PER_IP_PER_HOUR ?? LOGIN_LETTERS_PER_IP_PER_HOUR)) {
      return c.json({ error: 'יותר מדי בקשות מהחיבור הזה לאינטרנט, נסו שוב בעוד שעה' }, 429);
    }
    if ((await arrivalsSince(db, 'letter', now - DAY_MS)) >= Number(c.env.LOGIN_LETTERS_PER_DAY ?? LOGIN_LETTERS_PER_DAY)) {
      return c.json({ error: 'הרשת שלחה היום את כל המכתבים שהיא יכולה. נסו שוב מחר, או היכנסו עם Google' }, 503);
    }
    await recordArrival(db, 'letter', ip, now);
  }

  // Who gets a letter: everyone while the door is open; otherwise members and the invited. For
  // anyone else the token is written down already spent, so the counting above sees no
  // difference between an address that is known here and one that is not.
  let welcome = signupOpen(c.env);
  if (!welcome) {
    const known = await db
      .prepare(`SELECT 1 FROM users WHERE email = ?1
        UNION ALL SELECT 1 FROM login_tokens WHERE email = ?1 AND invited_by IS NOT NULL AND used_at IS NULL AND expires_at > ?2 LIMIT 1`)
      .bind(email, now)
      .first();
    welcome = !!known;
  }
  const live = welcome || devLogin;
  const token = randomToken();
  const expiresAt = now + (mailer ? LOGIN_LETTER_MS : LOGIN_TOKEN_MS);
  await db
    .prepare('INSERT INTO login_tokens (token_hash, email, created_at, expires_at, used_at) VALUES (?, ?, ?, ?, ?)')
    .bind(await sha256(token), email, now, expiresAt, live ? null : now)
    .run();
  const site = new URL(c.req.url).origin;
  const link = `${site}/login#token=${token}`;
  if (mailer && welcome) {
    // Addressed as typed: Gmail ignores the dots, but people do not.
    const outcome = await sendFromGmail(c.env, mailer.refresh_token, { to: typed, ...loginLetter({ sender: mailer.name, link, site, expiresAt }) });
    if (outcome === 'expired') await db.prepare('DELETE FROM mailers WHERE user_id = ?').bind(mailer.user_id).run();
    if (outcome !== 'sent') return c.json({ error: 'שליחת המכתב לא הצליחה כרגע. נסו שוב מאוחר יותר, או היכנסו עם Google' }, 503);
  }
  return c.json(devLogin ? { ok: true, devLink: link } : { ok: true });
});

// The link in the email opens a page that POSTs here, so mail scanners that prefetch links
// cannot use up the token. Whoever holds a live token for an address owns that address: a
// member comes back, and someone new gets an account, by invitation or by themselves.
app.post('/api/auth/verify', async (c) => {
  const { token } = await readJson(c);
  if (typeof token !== 'string') return c.json({ error: 'הקישור לא תקין' }, 400);

  const db = c.env.DB;
  const now = Date.now();
  const used = await db
    .prepare(`UPDATE login_tokens SET used_at = ?1
      WHERE token_hash = ?2 AND used_at IS NULL AND expires_at > ?1 RETURNING email, invited_by, name`)
    .bind(now, await sha256(token))
    .first();
  if (!used) return c.json({ error: 'הקישור פג או שכבר השתמשו בו' }, 400);

  let user = await db.prepare('SELECT id, name, blocked_at FROM users WHERE email = ?').bind(used.email).first();
  if (user?.blocked_at) return c.json({ error: BLOCKED_MESSAGE }, 403);
  let joined = false;
  if (!user) {
    // An invitation that waited for this address is taken by whichever link the person opened.
    const invite = used.invited_by ? { invited_by: used.invited_by, name: used.name } : await takeInvite(db, used.email, now);
    if (!invite) {
      const ip = await addressHash(c);
      if (await signupsExhausted(c, ip, now)) return c.json({ error: 'נפתחו היום יותר מדי חשבונות מהחיבור הזה לאינטרנט. נסו שוב מחר' }, 429);
      await recordArrival(db, 'account', ip, now);
    }
    const how = !invite ? 'letter' : used.email.endsWith(NO_MAILBOX) ? 'invite-link' : 'invite-email';
    const created = await db
      .prepare('INSERT INTO users (email, name, created_at, joined_how) VALUES (?, ?, ?, ?) ON CONFLICT (email) DO NOTHING')
      .bind(used.email, invite?.name ?? '', now, how)
      .run();
    joined = !!created.meta.changes;
    user = await db.prepare('SELECT id, name FROM users WHERE email = ?').bind(used.email).first();
    if (invite && joined) await welcomeInvited(c, invite, user, now);
  }

  await createSession(c, user.id, joined ? 'link, joined' : 'link');
  return c.json({ ok: true, joined });
});

// Google signs in someone who linked it from their page, or whose invitation was sent to the
// address Google vouches for. While the door is open (signupOpen) it also makes an account for
// anyone new, with the name and picture of their Google account. The state cookie proves the
// redirect back belongs to this browser.
app.get('/api/auth/google', (c) => {
  if (!c.env.GOOGLE_CLIENT_ID) return c.json({ error: 'לא נמצא' }, 404);
  // quiet: the installed app asks Google, without showing anything, who is signed in on the
  // phone. A member Google vouches for is let in; anyone else just gets the login screen.
  const mode = c.req.query('mail') === '1' ? 'mail' : c.req.query('link') === '1' ? 'link' : c.req.query('quiet') === '1' ? 'quiet' : 'login';
  if (mode === 'link' && !c.get('user')) return c.redirect('/login');
  if (mode === 'mail' && !isAdmin(c)) return c.redirect('/');

  const state = randomToken();
  setCookie(c, GOOGLE_STATE_COOKIE, `${mode}.${state}`, {
    httpOnly: true,
    sameSite: 'Lax',
    secure: new URL(c.req.url).protocol === 'https:',
    path: GOOGLE_STATE_PATH,
    maxAge: 600,
  });
  const url = new URL('https://accounts.google.com/o/oauth2/v2/auth');
  url.search = new URLSearchParams({
    client_id: c.env.GOOGLE_CLIENT_ID,
    redirect_uri: googleRedirectUri(c),
    response_type: 'code',
    // To send invitations, Google is asked for sending, and for reading the contacts so that an
    // address completes itself. Never for reading mail. The admin may tick only the sending.
    scope: mode === 'mail' ? ['openid', 'email', SEND_SCOPE, ...CONTACT_SCOPES].join(' ') : 'openid email profile',
    prompt: mode === 'mail' ? 'consent' : mode === 'quiet' ? 'none' : 'select_account',
    ...(mode === 'mail' ? { access_type: 'offline' } : {}),
    state,
  });
  return c.redirect(url.href);
});

app.get('/api/auth/google/callback', async (c) => {
  if (!c.env.GOOGLE_CLIENT_ID) return c.json({ error: 'לא נמצא' }, 404);
  const [mode, state] = (getCookie(c, GOOGLE_STATE_COOKIE) ?? '').split('.');
  deleteCookie(c, GOOGLE_STATE_COOKIE, { path: GOOGLE_STATE_PATH });
  // A quiet attempt that did not end in a login says nothing: the login screen is all that follows.
  // What Google said when it sent no code (the member has to choose an account, for example).
  const refusal = /^[a-z_]{1,40}$/.test(c.req.query('error') ?? '') ? c.req.query('error') : null;
  const finish = async (result) => {
    await journal(c, 'google', `${mode || 'no state cookie'}: ${result}${refusal ? ` (${refusal})` : ''}`);
    return c.redirect(`/?google=${mode === 'quiet' && result !== 'login' ? 'quiet' : result}`);
  };

  const code = c.req.query('code');
  if (!state || state !== c.req.query('state') || !code) return finish('failed');
  const google = await googleSubject(c, code);
  if (!google) return finish('failed');
  const subject = google.sub;

  const db = c.env.DB;
  if (mode === 'mail') {
    const back = async (result) => {
      await journal(c, 'google', `mail: ${result}`);
      return c.redirect(`/admin?google=${result}`);
    };
    if (!isAdmin(c)) return finish('failed');
    if (!google.refreshToken || !google.address || !google.scopes.includes(SEND_SCOPE)) return back('mail-refused');
    await db
      .prepare(`INSERT INTO mailers (user_id, address, refresh_token, created_at, contacts) VALUES (?1, ?2, ?3, ?4, ?5)
        ON CONFLICT (user_id) DO UPDATE SET address = ?2, refresh_token = ?3, created_at = ?4, contacts = ?5`)
      .bind(c.get('user').id, google.address, await seal(c.env.GOOGLE_CLIENT_SECRET, google.refreshToken), Date.now(),
        CONTACT_SCOPES.some((scope) => google.scopes.includes(scope)) ? 1 : 0)
      .run();
    return back('mail');
  }
  const owner = await db.prepare('SELECT id, blocked_at FROM users WHERE google_sub = ?').bind(subject).first();
  if (mode === 'link') {
    const user = c.get('user');
    if (!user) return finish('failed');
    if (owner && owner.id !== user.id) return finish('taken');
    await db.prepare('UPDATE users SET google_sub = ? WHERE id = ?').bind(subject, user.id).run();
    await importGooglePicture(c, user.id, google.picture);
    return finish('linked');
  }
  if (owner) {
    if (owner.blocked_at) return finish('blocked');
    await createSession(c, owner.id, mode === 'quiet' ? 'google, quiet' : 'google');
    return finish('login');
  }
  if (!google.email) return finish('unknown');

  // A member who was invited at this address: Google vouches that it is theirs, so the account
  // is linked from now on.
  const member = await db.prepare('SELECT id, blocked_at FROM users WHERE email = ? AND google_sub IS NULL').bind(google.email).first();
  if (member) {
    if (member.blocked_at) return finish('blocked');
    await db.prepare('UPDATE users SET google_sub = ? WHERE id = ?').bind(subject, member.id).run();
    await importGooglePicture(c, member.id, google.picture);
    await createSession(c, member.id, mode === 'quiet' ? 'google by address, quiet' : 'google by address');
    return finish('login');
  }

  // Someone new: an invitation that waits for the address is taken, and without one the door
  // has to be open. Only when they asked to, not in a quiet attempt.
  if (mode === 'quiet') return finish('unknown');
  const now = Date.now();
  // An address that already belongs to an account linked to another Google account. A second
  // account with the same address cannot be made (the address is unique), and the first is not
  // unlinked behind its owner's back: whoever holds the mailbox gets in with a letter.
  if (await db.prepare('SELECT 1 FROM users WHERE email = ?').bind(google.email).first()) return finish('address-taken');
  const invite = await takeInvite(db, google.email, now);
  if (!invite && !signupOpen(c.env)) return finish('unknown');
  if (!invite) {
    const ip = await addressHash(c);
    if (await signupsExhausted(c, ip, now)) return finish('too-many');
    await recordArrival(db, 'account', ip, now);
  }
  const user = await db
    .prepare('INSERT INTO users (email, name, google_sub, created_at, joined_how) VALUES (?, ?, ?, ?, ?) RETURNING id, name')
    .bind(google.email, invite?.name ?? google.name ?? '', subject, now, invite ? 'invite-google' : 'google')
    .first();
  if (invite) await welcomeInvited(c, invite, user, now);
  await importGooglePicture(c, user.id, google.picture);
  await createSession(c, user.id, invite ? 'google, joined' : 'google, signed up');
  return finish('joined');
});

app.post('/api/auth/logout', async (c) => {
  const token = getCookie(c, SESSION_COOKIE);
  if (token) {
    const hash = await sha256(token);
    await journal(c, 'logout', null);
    // A device that was logged out is not told anything any more.
    await c.env.DB.batch([
      c.env.DB.prepare('DELETE FROM sessions WHERE token_hash = ?').bind(hash),
      c.env.DB.prepare('DELETE FROM push_devices WHERE session_hash = ?').bind(hash),
    ]);
  }
  deleteCookie(c, SESSION_COOKIE, { path: '/' });
  return c.json({ ok: true });
});

app.get('/api/me', async (c) => {
  const user = c.get('user');
  const [waiting, unread, notices, silenced] = !user ? [] : (await c.env.DB.batch([
    c.env.DB.prepare(`SELECT COUNT(*) AS n FROM friendships WHERE addressee_id = ? AND status = 'pending'`).bind(user.id),
    c.env.DB.prepare(UNREAD_MESSAGES).bind(user.id),
    c.env.DB.prepare(UNSEEN_NOTICES).bind(user.id),
    c.env.DB.prepare(SILENCED_SELECT).bind(user.id),
  ])).map((part, i) => (i === 3 ? part.results : part.results[0]));
  return c.json({
    user: user ? {
      id: user.id,
      name: user.name,
      avatar: user.avatar_id,
      cover: user.cover_id,
      admin: isAdmin(c),
      friendRequests: waiting.n,
      unreadMessages: unread.n,
      notices: notices.unseen,
      pushMuted: user.push_muted ? user.push_muted.split(',') : [],
      pushQuietUntil: user.push_quiet_until > Date.now() ? user.push_quiet_until : null,
      pushSilenced: silenced,
      prefs: prefsOf(user),
      googleLinked: !!user.google_sub,
      place: place(user),
      status: status(user),
      nameAlts: user.name_alts ?? '',
      nameAltsByHand: !!user.name_alts_by_hand,
    } : null,
    openSignup: signupOpen(c.env),
    googleLogin: !!c.env.GOOGLE_CLIENT_ID,
    // A login link by mail is offered only when there is a Gmail to send it from.
    emailLogin: !!(await networkMailer(c)) || (c.env.DEV_LOGIN === '1' && isLocalhost(c)),
    // The public half of the key that pushes are signed with. Without one there are no pushes.
    pushKey: pushReady(c.env) ? c.env.VAPID_PUBLIC : null,
  });
});

app.put('/api/me', requireUser, async (c) => {
  const name = cleanText((await readJson(c)).name, MAX_NAME);
  if (!name) return c.json({ error: 'צריך שם, עד 60 תווים' }, 400);
  // A new name needs its other spellings written again, by the bot or by hand.
  await c.env.DB.prepare(`UPDATE users SET name = ?1,
      name_alts = CASE WHEN name = ?1 THEN name_alts END, name_alts_by_hand = CASE WHEN name = ?1 THEN name_alts_by_hand ELSE 0 END
    WHERE id = ?2`).bind(name, c.get('user').id).run();
  return c.json({ ok: true });
});

// ---------- The name in other languages ----------
//
// Other spellings of a member's name, used only to find them when tagging ("@שרי" finds Sarig
// Sela). Up to a few, separated by commas. The member may write them; otherwise the bot does.
const MAX_NAME_ALTS = 200;

function cleanAlts(value) {
  if (typeof value !== 'string') return null;
  const parts = [...new Set(value.split(/[,\n]/).map((part) => part.trim().replace(/\s+/g, ' ')).filter(Boolean))];
  const alts = parts.join(', ');
  return alts.length <= MAX_NAME_ALTS && parts.every((part) => part.length <= MAX_NAME) ? alts : null;
}

app.put('/api/me/name-alts', requireUser, async (c) => {
  const alts = cleanAlts((await readJson(c)).alts);
  if (alts === null) return c.json({ error: `עד ${MAX_NAME_ALTS} תווים, מופרדים בפסיקים` }, 400);
  await c.env.DB.prepare('UPDATE users SET name_alts = ?, name_alts_by_hand = 1 WHERE id = ?').bind(alts, c.get('user').id).run();
  return c.json({ nameAlts: alts });
});

async function requireBot(c, next) {
  if (!c.get('user')) return c.json({ error: 'צריך להתחבר' }, 401);
  if (!c.get('user').bot) return c.json({ error: 'אין הרשאה' }, 403);
  await next();
}

// The names the bot has not written other spellings for yet.
app.get('/api/bot/name-alts', requireBot, async (c) => {
  const { results } = await c.env.DB
    .prepare(`SELECT id, name FROM users WHERE name <> '' AND name_alts IS NULL ORDER BY id LIMIT 50`)
    .all();
  return c.json({ people: results });
});

// The bot writes them. A name that changed meanwhile, or that has spellings already, is left alone.
app.put('/api/bot/name-alts', requireBot, async (c) => {
  const input = await readJson(c);
  const people = Array.isArray(input?.people) ? input.people.slice(0, 50) : [];
  const writes = [];
  for (const { id, name, alts } of people) {
    const clean = cleanAlts(alts);
    if (Number.isInteger(id) && typeof name === 'string' && clean !== null) {
      writes.push(c.env.DB.prepare('UPDATE users SET name_alts = ? WHERE id = ? AND name = ? AND name_alts IS NULL').bind(clean, id, name));
    }
  }
  const done = writes.length ? await c.env.DB.batch(writes) : [];
  return c.json({ written: done.reduce((sum, result) => sum + (result.meta?.changes ?? 0), 0) });
});

// The member changes one preference or several. Only the known ones, each of its own kind.
app.put('/api/me/prefs', requireUser, async (c) => {
  const input = await readJson(c);
  const user = c.get('user');
  const prefs = prefsOf(user);
  for (const [name, value] of Object.entries(input ?? {})) {
    if (!Object.hasOwn(PREFS, name) || typeof value !== typeof PREFS[name]) return c.json({ error: 'העדפה לא מוכרת' }, 400);
    prefs[name] = value;
  }
  const changed = Object.fromEntries(Object.entries(prefs).filter(([name, value]) => value !== PREFS[name]));
  await c.env.DB.prepare('UPDATE users SET prefs = ? WHERE id = ?').bind(JSON.stringify(changed), user.id).run();
  return c.json({ prefs });
});

// Everything the member has here, for them to keep or to take elsewhere: what they wrote, and
// what was written to them or under their posts, which they can read here anyway. Words only:
// the pictures are fetched by their ids, each through the same check as always.
app.get('/api/me/export', requireUser, async (c) => {
  const db = c.env.DB;
  const user = c.get('user');
  const me = user.id;
  const image = (alias, column) => `(SELECT id FROM images WHERE ${column} = ${alias}.id) AS image_id`;
  const [joined, friends, posts, under, written, felt, talks, messages] = (await db.batch([
    db.prepare('SELECT created_at FROM users WHERE id = ?').bind(me),
    db.prepare(`SELECT u.id, u.name, f.status, f.created_at, f.requester_id = ?1 AS outgoing FROM friendships f
      JOIN users u ON u.id = CASE WHEN f.requester_id = ?1 THEN f.addressee_id ELSE f.requester_id END
      WHERE (f.requester_id = ?1 OR f.addressee_id = ?1) AND u.name <> '' ORDER BY u.name`).bind(me),
    db.prepare(`${POST_SELECT} WHERE p.author_id = ? AND p.deleted_at IS NULL ORDER BY p.id`).bind(me),
    db.prepare(`SELECT m.id, m.post_id, m.parent_id, m.body, m.created_at, m.edited_at, m.removed_by, m.author_id, u.name AS author_name, ${image('m', 'comment_id')}
      FROM comments m JOIN users u ON u.id = m.author_id JOIN posts p ON p.id = m.post_id
      WHERE p.author_id = ? AND p.deleted_at IS NULL ORDER BY m.id`).bind(me),
    // What the member wrote under the posts of others, with a few words of the post while they may still read it.
    db.prepare(`SELECT m.id, m.post_id, m.parent_id, m.body, m.created_at, m.edited_at, ${image('m', 'comment_id')},
        p.author_id, u.name AS author_name, CASE WHEN ${VISIBLE_TO} THEN SUBSTR(p.body, 1, 300) END AS post_words
      FROM comments m JOIN posts p ON p.id = m.post_id JOIN users u ON u.id = p.author_id
      WHERE m.author_id = ?1 AND m.removed_by IS NULL AND p.author_id <> ?1 AND p.deleted_at IS NULL ORDER BY m.id`).bind(me),
    db.prepare('SELECT kind, created_at, post_id, comment_id FROM reactions WHERE user_id = ? ORDER BY created_at, rowid').bind(me),
    db.prepare(`SELECT k.id, u.id AS user_id, u.name FROM conversations k
      JOIN users u ON u.id = CASE WHEN k.low_id = ?1 THEN k.high_id ELSE k.low_id END
      WHERE k.low_id = ?1 OR k.high_id = ?1 ORDER BY k.id`).bind(me),
    db.prepare(`${MESSAGE_SELECT} WHERE m.conversation_id IN (SELECT id FROM conversations WHERE low_id = ?1 OR high_id = ?1) ORDER BY m.id`).bind(me),
  ])).map((part) => part.results);

  const shown = await showPosts(db, posts, user);
  await journal(c, 'export', `${posts.length} posts, ${messages.length} messages`);
  c.header('Cache-Control', 'private, no-store');
  return c.json({
    format: 'free-network-export',
    version: 1,
    exportedAt: Date.now(),
    site: new URL(c.req.url).origin,
    profile: {
      id: me, name: user.name, joinedAt: joined[0].created_at, avatar: user.avatar_id, cover: user.cover_id,
      place: place(user), status: status(user), prefs: prefsOf(user), googleLinked: !!user.google_sub,
    },
    friends: friends.map((row) => ({
      id: row.id, name: row.name, since: row.status === 'accepted' ? row.created_at : null,
      status: row.status === 'accepted' ? 'friends' : row.outgoing ? 'asked-by-me' : 'asked-me',
    })),
    posts: shown.map(({ mine, ...post }) => ({
      ...post,
      comments: under.filter((row) => row.post_id === post.id).map((row) => ({
        id: row.id, parentId: row.parent_id, author: { id: row.author_id, name: row.author_name },
        body: row.body, image: row.image_id, createdAt: row.created_at, editedAt: row.removed_by ? null : row.edited_at ?? null, removed: !!row.removed_by,
      })),
    })),
    comments: written.map((row) => ({
      id: row.id, parentId: row.parent_id, body: row.body, image: row.image_id, createdAt: row.created_at, editedAt: row.edited_at ?? null,
      post: { id: row.post_id, author: { id: row.author_id, name: row.author_name }, words: row.post_words ?? null },
    })),
    reactions: felt.map((row) => ({ kind: row.kind, at: row.created_at, postId: row.post_id, commentId: row.comment_id })),
    conversations: talks.map((talk) => ({
      with: { id: talk.user_id, name: talk.name },
      messages: messages.filter((row) => row.conversation_id === talk.id).map(({ id, ...message }) => ({ id, ...serializeMessage({ id, ...message }, me) })),
    })),
  });
});

app.delete('/api/me/google', requireUser, async (c) => {
  await c.env.DB.prepare('UPDATE users SET google_sub = NULL WHERE id = ?').bind(c.get('user').id).run();
  return c.json({ ok: true });
});

// Sharing a place is one decision: it is stored when shared and erased when not. The member
// picks the spot, and it is rounded here to about a kilometre, so the server holds nothing more
// exact. Only a member who asks for an exact place gets one, to a metre or so.
app.put('/api/me/place', requireUser, async (c) => {
  const { lat, lng, exact } = await readJson(c);
  const valid = Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) <= 90 && Math.abs(lng) <= 180;
  if (!valid) return c.json({ error: 'מיקום לא תקין' }, 400);
  const round = (value) => Number(value.toFixed(exact === true ? EXACT_PLACE_DECIMALS : PLACE_DECIMALS));
  const saved = { lat: round(lat), lng: round(lng) };
  await c.env.DB.prepare('UPDATE users SET lat = ?, lng = ?, place_at = ? WHERE id = ?').bind(saved.lat, saved.lng, Date.now(), c.get('user').id).run();
  return c.json({ place: saved });
});

app.delete('/api/me/place', requireUser, async (c) => {
  await c.env.DB.prepare('UPDATE users SET lat = NULL, lng = NULL, place_at = NULL WHERE id = ?').bind(c.get('user').id).run();
  return c.json({ ok: true });
});

// One line for friends. Writing a new one replaces the old, and deleting really deletes.
app.put('/api/me/status', requireUser, async (c) => {
  const text = cleanText((await readJson(c)).text, MAX_STATUS);
  if (!text) return c.json({ error: `צריך משפט אחד, עד ${MAX_STATUS} תווים` }, 400);
  const at = Date.now();
  await c.env.DB.prepare('UPDATE users SET status_text = ?, status_at = ? WHERE id = ?').bind(text, at, c.get('user').id).run();
  return c.json({ status: { text, at } });
});

app.delete('/api/me/status', requireUser, async (c) => {
  await c.env.DB.prepare('UPDATE users SET status_text = NULL, status_at = NULL WHERE id = ?').bind(c.get('user').id).run();
  return c.json({ ok: true });
});

// Sets or clears a profile picture. The picture it replaces is really deleted.
app.put('/api/me/images', requireUser, async (c) => {
  const { kind, imageId } = await readJson(c);
  const column = { avatar: 'avatar_id', cover: 'cover_id' }[kind];
  if (!column) return c.json({ error: 'סוג תמונה לא תקין' }, 400);

  const user = c.get('user');
  const usable = imageId === null
    || (typeof imageId === 'string' && await c.env.DB.prepare(UNUSED_IMAGE).bind(imageId, user.id).first());
  if (!usable) return c.json({ error: 'תמונה לא תקינה' }, 400);

  await c.env.DB.prepare(`UPDATE users SET ${column} = ? WHERE id = ?`).bind(imageId, user.id).run();
  const previous = user[column];
  if (previous) {
    await c.env.IMAGES.delete(previous);
    await c.env.DB.prepare('DELETE FROM images WHERE id = ?').bind(previous).run();
  }
  return c.json({ ok: true });
});

// How many people a friends post will reach, which the composer shows before publishing, and
// the audience the member chose for the last post they wrote, which the next one starts from.
// A share does not count: it always goes to friends, and nobody chose that.
app.get('/api/audience', requireUser, async (c) => {
  const row = await c.env.DB
    .prepare(`SELECT (SELECT COUNT(*) FROM (${FRIEND_IDS})) AS n,
      (SELECT audience FROM posts WHERE author_id = ?1 AND shared_id IS NULL ORDER BY id DESC LIMIT 1) AS last`)
    .bind(c.get('user').id)
    .first();
  return c.json({ friends: row.n, last: row.last ?? 'friends' });
});

// The whole feed algorithm: every post by you and your friends, newest first.
app.get('/api/feed', requireUser, async (c) => {
  const user = c.get('user');
  const before = parseId(c.req.query('before') ?? '') ?? Number.MAX_SAFE_INTEGER;
  const { results } = await c.env.DB
    .prepare(`${POST_SELECT}
      WHERE p.deleted_at IS NULL AND p.id < ?2 AND p.group_id IS NULL
        AND (p.author_id = ?1 OR p.author_id IN (${FRIEND_IDS}))
      ORDER BY p.id DESC LIMIT ?3`)
    .bind(user.id, before, PAGE_SIZE)
    .all();
  return c.json({ posts: await showPosts(c.env.DB, results, user), hasMore: results.length === PAGE_SIZE });
});

// ---------- Groups ----------
//
// A group is a name, a few words about it, and whoever joined. Every member of the network sees
// the groups and who is in them, and may join; only those who joined read and write the posts.
// Whoever opened a group may rename it, change its words and choose its cover picture.
const MAX_GROUP_ABOUT = 500;
const GROUP_SELECT = `SELECT g.id, g.name, g.about, g.cover_id AS cover, g.created_by AS createdBy, g.created_at AS createdAt,
    (SELECT COUNT(*) FROM group_members WHERE group_id = g.id) AS members,
    EXISTS (SELECT 1 FROM group_members WHERE group_id = g.id AND user_id = ?1) AS joined,
    (SELECT MAX(created_at) FROM posts WHERE group_id = g.id AND deleted_at IS NULL) AS lastPostAt
  FROM network_groups g`;
const groupOut = (row) => row && { ...row, joined: !!row.joined };

function groupWords(input) {
  const name = cleanText(input?.name, MAX_NAME);
  const about = typeof input?.about === 'string' ? input.about.trim() : '';
  return name && about.length <= MAX_GROUP_ABOUT ? { name, about } : null;
}
const GROUP_PROBLEM = `לקבוצה צריך שם עד ${MAX_NAME} תווים, ותיאור עד ${MAX_GROUP_ABOUT}`;

app.get('/api/groups', requireUser, async (c) => {
  const { results } = await c.env.DB
    .prepare(`${GROUP_SELECT} ORDER BY joined DESC, COALESCE(lastPostAt, g.created_at) DESC LIMIT 500`)
    .bind(c.get('user').id)
    .all();
  return c.json({ groups: results.map(groupOut) });
});

app.post('/api/groups', requireUser, async (c) => {
  const words = groupWords(await readJson(c));
  if (!words) return c.json({ error: GROUP_PROBLEM }, 400);
  const user = c.get('user');
  const now = Date.now();
  const row = await c.env.DB.prepare('INSERT INTO network_groups (name, about, created_by, created_at) VALUES (?, ?, ?, ?) RETURNING id')
    .bind(words.name, words.about, user.id, now).first();
  await c.env.DB.prepare('INSERT INTO group_members (group_id, user_id, joined_at) VALUES (?, ?, ?)').bind(row.id, user.id, now).run();
  return c.json({ id: row.id }, 201);
});

app.get('/api/groups/:id', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const user = c.get('user');
  const group = id && groupOut(await c.env.DB.prepare(`${GROUP_SELECT} WHERE g.id = ?2`).bind(user.id, id).first());
  if (!group) return c.json({ error: 'הקבוצה לא נמצאה' }, 404);
  const { results: people } = await c.env.DB
    .prepare(`SELECT u.id, u.name, u.avatar_id AS avatar FROM group_members m JOIN users u ON u.id = m.user_id
      WHERE m.group_id = ? AND u.name <> '' ORDER BY m.joined_at`)
    .bind(id)
    .all();
  return c.json({ group, people });
});

app.put('/api/groups/:id', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const words = groupWords(await readJson(c));
  if (!words) return c.json({ error: GROUP_PROBLEM }, 400);
  const done = id && await c.env.DB.prepare('UPDATE network_groups SET name = ?, about = ? WHERE id = ? AND created_by = ?')
    .bind(words.name, words.about, id, c.get('user').id).run();
  if (!done?.meta.changes) return c.json({ error: 'רק מי שפתח את הקבוצה משנה אותה' }, 403);
  return c.json({ ok: true });
});

// Sets or clears the cover picture of a group. The picture it replaces is really deleted.
app.put('/api/groups/:id/cover', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const { imageId } = await readJson(c);
  const user = c.get('user');
  const group = id && await c.env.DB.prepare('SELECT created_by, cover_id FROM network_groups WHERE id = ?').bind(id).first();
  if (!group) return c.json({ error: 'הקבוצה לא נמצאה' }, 404);
  if (group.created_by !== user.id) return c.json({ error: 'רק מי שפתח את הקבוצה משנה אותה' }, 403);
  const usable = imageId === null
    || (typeof imageId === 'string' && await c.env.DB.prepare(UNUSED_IMAGE).bind(imageId, user.id).first());
  if (!usable) return c.json({ error: 'תמונה לא תקינה' }, 400);

  await c.env.DB.prepare('UPDATE network_groups SET cover_id = ? WHERE id = ?').bind(imageId, id).run();
  if (group.cover_id) {
    await c.env.IMAGES.delete(group.cover_id);
    await c.env.DB.prepare('DELETE FROM images WHERE id = ?').bind(group.cover_id).run();
  }
  return c.json({ ok: true });
});

// Joining and leaving. Whoever leaves stops reading the group, and what they wrote stays in it.
app.post('/api/groups/:id/members', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  if (!id || !(await c.env.DB.prepare('SELECT 1 FROM network_groups WHERE id = ?').bind(id).first())) return c.json({ error: 'הקבוצה לא נמצאה' }, 404);
  await c.env.DB.prepare('INSERT INTO group_members (group_id, user_id, joined_at) VALUES (?, ?, ?) ON CONFLICT DO NOTHING')
    .bind(id, c.get('user').id, Date.now()).run();
  return c.json({ joined: true });
});

app.delete('/api/groups/:id/members', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  if (id) await c.env.DB.prepare('DELETE FROM group_members WHERE group_id = ? AND user_id = ?').bind(id, c.get('user').id).run();
  return c.json({ joined: false });
});

// The posts of a group, newest first, for its members.
app.get('/api/groups/:id/posts', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const user = c.get('user');
  if (!id || !(await inGroup(c.env.DB, id, user.id))) return c.json({ error: 'רק מי שבקבוצה רואה מה כותבים בה' }, 403);
  const before = parseId(c.req.query('before') ?? '') ?? Number.MAX_SAFE_INTEGER;
  const { results } = await c.env.DB
    .prepare(`${POST_SELECT} WHERE p.deleted_at IS NULL AND p.group_id = ?1 AND p.id < ?2 ORDER BY p.id DESC LIMIT ?3`)
    .bind(id, before, PAGE_SIZE)
    .all();
  return c.json({ posts: await showPosts(c.env.DB, results, user), hasMore: results.length === PAGE_SIZE });
});

// ---------- The resources of a group ----------
//
// Files that the members of a group put there for each other: pictures, text, slides, anything.
// Only members list, search, open and add them. A file leaves when whoever added it, or whoever
// opened the group, removes it. What a file is, is told from the ending of its name and never
// from what the browser says, and only kinds that cannot carry a script open inside the
// browser: the rest are downloaded, so a file can never act in the name of whoever opens it.
const MAX_FILE_BYTES = 20 * 1024 * 1024;
const FILES_PER_DAY = 30;
const MAX_FILE_NOTE = 300;
const FILE_WORDS = 20000;
const FILES_PAGE = 60;
// ending: [shelf, type, opens inside the browser]
const FILE_KINDS = {
  jpg: ['image', 'image/jpeg', true], jpeg: ['image', 'image/jpeg', true], png: ['image', 'image/png', true],
  gif: ['image', 'image/gif', true], webp: ['image', 'image/webp', true], heic: ['image', 'image/heic', false], svg: ['image', 'image/svg+xml', false],
  pdf: ['document', 'application/pdf', true], txt: ['document', 'text/plain; charset=utf-8', true], md: ['document', 'text/plain; charset=utf-8', true],
  doc: ['document', 'application/msword', false], docx: ['document', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', false],
  odt: ['document', 'application/vnd.oasis.opendocument.text', false], rtf: ['document', 'application/rtf', false],
  ppt: ['slides', 'application/vnd.ms-powerpoint', false], pptx: ['slides', 'application/vnd.openxmlformats-officedocument.presentationml.presentation', false],
  odp: ['slides', 'application/vnd.oasis.opendocument.presentation', false], key: ['slides', 'application/octet-stream', false],
  xls: ['sheet', 'application/vnd.ms-excel', false], xlsx: ['sheet', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', false],
  ods: ['sheet', 'application/vnd.oasis.opendocument.spreadsheet', false], csv: ['sheet', 'text/plain; charset=utf-8', true],
  mp4: ['video', 'video/mp4', true], webm: ['video', 'video/webm', true], mov: ['video', 'video/quicktime', false],
  mp3: ['audio', 'audio/mpeg', true], m4a: ['audio', 'audio/mp4', true], ogg: ['audio', 'audio/ogg', true], wav: ['audio', 'audio/wav', true],
};
const FILE_SHELVES = ['image', 'document', 'slides', 'sheet', 'video', 'audio', 'other'];
const fileKind = (name) => FILE_KINDS[name.includes('.') ? name.split('.').pop().toLowerCase() : ''] ?? ['other', 'application/octet-stream', false];

// A file name as it is kept: no path, no control characters, and not too long.
function fileName(raw) {
  if (typeof raw !== 'string') return null;
  const name = raw.replace(/[\u0000-\u001f\u007f]/g, '').split(/[\\/]/).pop().trim();
  return name && name.length <= 150 ? name : null;
}

const fileOut = (row, viewer, opener) => ({
  id: row.id,
  name: row.name,
  note: row.note,
  kind: row.kind,
  bytes: row.bytes,
  at: row.created_at,
  opens: fileKind(row.name)[2],
  owner: { id: row.owner_id, name: row.owner_name, avatar: row.owner_avatar },
  mine: row.owner_id === viewer,
  canRemove: row.owner_id === viewer || opener === viewer,
});

const FILE_SELECT = `SELECT f.id, f.name, f.note, f.kind, f.bytes, f.created_at, f.owner_id, u.name AS owner_name, u.avatar_id AS owner_avatar
  FROM group_files f JOIN users u ON u.id = f.owner_id`;

// The files of a group, newest first. `q` looks in the name, in the note, in the name of whoever
// added the file and in the words of text files; `kind` keeps one shelf.
app.get('/api/groups/:id/files', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const user = c.get('user');
  if (!id || !(await inGroup(c.env.DB, id, user.id))) return c.json({ error: 'רק מי שבקבוצה רואה את המשאבים שלה' }, 403);
  const q = (c.req.query('q') ?? '').trim().slice(0, 100);
  const kind = FILE_SHELVES.includes(c.req.query('kind')) ? c.req.query('kind') : null;
  const before = parseId(c.req.query('before') ?? '') ?? Number.MAX_SAFE_INTEGER;
  const like = `%${q.replace(/[\\%_]/g, (ch) => `\\${ch}`)}%`;
  const [{ results }, { results: shelves }, { results: [group] }] = await c.env.DB.batch([
    c.env.DB.prepare(`${FILE_SELECT}
      WHERE f.group_id = ?1 AND f.id < ?2 AND (?3 IS NULL OR f.kind = ?3)
        AND (?4 = '' OR f.name LIKE ?5 ESCAPE '\\' OR f.note LIKE ?5 ESCAPE '\\' OR u.name LIKE ?5 ESCAPE '\\' OR f.words LIKE ?5 ESCAPE '\\')
      ORDER BY f.id DESC LIMIT ?6`).bind(id, before, kind, q, like, FILES_PAGE),
    c.env.DB.prepare('SELECT kind, COUNT(*) AS n FROM group_files WHERE group_id = ? GROUP BY kind').bind(id),
    c.env.DB.prepare('SELECT created_by FROM network_groups WHERE id = ?').bind(id),
  ]);
  return c.json({
    files: results.map((row) => fileOut(row, user.id, group.created_by)),
    hasMore: results.length === FILES_PAGE,
    shelves: Object.fromEntries(shelves.map((row) => [row.kind, row.n])),
    maxBytes: MAX_FILE_BYTES,
  });
});

// A member adds a file: the bytes are the body, the name and a note are in the address.
app.post('/api/groups/:id/files', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const user = c.get('user');
  const db = c.env.DB;
  if (!id || !(await inGroup(db, id, user.id))) return c.json({ error: 'רק מי שבקבוצה מוסיף לה משאבים' }, 403);
  const name = fileName(c.req.query('name'));
  const note = (c.req.query('note') ?? '').trim();
  if (!name) return c.json({ error: 'לקובץ צריך שם, עד 150 תווים' }, 400);
  if (note.length > MAX_FILE_NOTE) return c.json({ error: `תיאור עד ${MAX_FILE_NOTE} תווים` }, 400);
  const tooBig = c.json({ error: `הקובץ גדול מדי. אפשר עד ${MAX_FILE_BYTES / 1024 / 1024} מ"ב` }, 413);
  if (Number(c.req.header('Content-Length') ?? 0) > MAX_FILE_BYTES) return tooBig;
  const now = Date.now();
  const today = await db.prepare('SELECT COUNT(*) AS n FROM group_files WHERE owner_id = ? AND created_at > ?').bind(user.id, now - DAY_MS).first();
  if (today.n >= FILES_PER_DAY) return c.json({ error: 'הגעת למכסת הקבצים היומית' }, 429);

  let data = new Uint8Array(await c.req.arrayBuffer());
  if (data.length > MAX_FILE_BYTES) return tooBig;
  if (!data.length) return c.json({ error: 'הקובץ ריק' }, 400);
  const [kind, type] = fileKind(name);
  // Where a photo was taken does not stay in it, here as in every picture on the network.
  if (type === 'image/jpeg') data = stripJpegMetadata(data) ?? data;
  const usage = await imageUsage(c);
  if (usage.bytes + data.length > usage.storageLimit || usage.today >= usage.uploadLimit) {
    return c.json({ error: 'אי אפשר להעלות קבצים כרגע, הגענו למגבלת האחסון של הרשת' }, 429);
  }
  const words = type.startsWith('text/plain') ? new TextDecoder('utf-8').decode(data.subarray(0, FILE_WORDS * 4)).slice(0, FILE_WORDS) : null;
  const key = `file-${randomToken()}`;
  await c.env.IMAGES.put(key, data, { httpMetadata: { contentType: type } });
  const row = await db
    .prepare(`INSERT INTO group_files (group_id, owner_id, store_key, name, note, kind, type, bytes, words, created_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id`)
    .bind(id, user.id, key, name, note, kind, type, data.length, words, now)
    .first();
  // The others in the group hear of it by a push. The file has no line on the notices page: it
  // waits in the group's resources, newest first.
  const [{ results: [named] }, { results: members }] = await db.batch([
    db.prepare('SELECT name FROM network_groups WHERE id = ?').bind(id),
    db.prepare('SELECT user_id AS id FROM group_members WHERE group_id = ? AND user_id <> ?').bind(id, user.id),
  ]);
  if (user.name) {
    pushMany(c, members.map((member) => member.id), 'groups',
      { title: user.name, body: `קובץ חדש בקבוצה "${named.name}": ${name}`, path: `/g/${id}/files` }, user.id);
  }
  return c.json({ id: row.id }, 201);
});

async function groupFile(c) {
  const id = parseId(c.req.param('id'));
  const fileId = parseId(c.req.param('fileId'));
  const user = c.get('user');
  if (!id || !fileId || !(await inGroup(c.env.DB, id, user.id))) return null;
  return c.env.DB
    .prepare(`SELECT f.*, g.created_by AS opener FROM group_files f JOIN network_groups g ON g.id = f.group_id WHERE f.id = ? AND f.group_id = ?`)
    .bind(fileId, id)
    .first();
}

// The file itself. It opens inside the browser only when its kind cannot carry a script, and
// even then closed off from the network's own pages; `?download=1` always saves it.
app.get('/api/groups/:id/files/:fileId', requireUser, async (c) => {
  const file = await groupFile(c);
  if (!file) return c.json({ error: 'הקובץ לא נמצא' }, 404);
  const [, type, opens] = fileKind(file.name);
  const inside = opens && c.req.query('download') !== '1';
  const headers = {
    'Content-Type': inside ? type : 'application/octet-stream',
    'Content-Disposition': `${inside ? 'inline' : 'attachment'}; filename*=UTF-8''${encodeURIComponent(file.name)}`,
    'X-Content-Type-Options': 'nosniff',
    'Cache-Control': 'private, max-age=3600',
    'Accept-Ranges': 'bytes',
  };
  // A PDF is shown by the browser's own reader, which a sandbox would stop. A film or a sound
  // is played by a player that asks for the file again, in pieces: inside a sandbox that second
  // asking comes from nowhere, without the login, and is refused. Neither kind can carry a script.
  if (type !== 'application/pdf' && !/^(video|audio)\//.test(type)) headers['Content-Security-Policy'] = 'sandbox';
  const range = byteRange(c.req.header('Range'), file.bytes);
  if (range === false) {
    return new Response(null, { status: 416, headers: { ...headers, 'Content-Range': `bytes */${file.bytes}` } });
  }
  const stored = await c.env.IMAGES.get(file.store_key, range ? { range: { offset: range.start, length: range.end - range.start + 1 } } : undefined);
  if (!stored) return c.json({ error: 'הקובץ לא נמצא' }, 404);
  if (range) {
    headers['Content-Range'] = `bytes ${range.start}-${range.end}/${file.bytes}`;
    headers['Content-Length'] = String(range.end - range.start + 1);
    return new Response(stored.body, { status: 206, headers });
  }
  headers['Content-Length'] = String(file.bytes);
  return new Response(stored.body, { headers });
});

app.delete('/api/groups/:id/files/:fileId', requireUser, async (c) => {
  const file = await groupFile(c);
  if (!file) return c.json({ error: 'הקובץ לא נמצא' }, 404);
  const user = c.get('user');
  if (file.owner_id !== user.id && file.opener !== user.id) return c.json({ error: 'רק מי שהוסיף את הקובץ, או מי שפתח את הקבוצה, מסיר אותו' }, 403);
  await c.env.DB.prepare('DELETE FROM group_files WHERE id = ?').bind(file.id).run();
  await c.env.IMAGES.delete(file.store_key);
  return c.json({ ok: true });
});

// The live page of a post, as the writer gave it: '' or nothing for none, null when the address
// cannot be a live page. Its title and picture are read now, once, for every reader to come.
async function livePage(c, raw) {
  if (raw === undefined || raw === null || (typeof raw === 'string' && !raw.trim())) return { url: null };
  const where = { own: new URL(c.req.url).host, local: c.env.DEV_LOGIN === '1' && isLocalhost(c) };
  const url = pageUrl(raw, where);
  if (!url) return null;
  return { url, ...(await readPage(url, where)) };
}

const PAGE_PROBLEM = 'אפשר לשבץ רק כתובת מלאה של דף, שמתחילה ב-https://';
const pageColumns = (page) => [page.url, page.title ?? null, page.text ?? null, page.picture ?? null, page.url ? (page.framable ? 1 : 0) : null];

app.post('/api/posts', requireUser, async (c) => {
  const input = await readJson(c);
  const user = c.get('user');
  const body = typeof input.body === 'string' ? input.body.trim() : '';
  const imageIds = Array.isArray(input.images) ? [...new Set(input.images)] : [];
  if (body.length > MAX_POST) return c.json({ error: 'הפוסט ארוך מדי' }, 400);
  const page = await livePage(c, input.page);
  if (!page) return c.json({ error: PAGE_PROBLEM }, 400);
  if (!body && !imageIds.length && !page.url) return c.json({ error: 'הפוסט ריק' }, 400);
  if (imageIds.length > MAX_IMAGES_PER_POST) return c.json({ error: 'עד 4 תמונות בפוסט' }, 400);
  // A post in a group is read by the group, whatever audience is sent with it.
  const group = input.groupId === undefined || input.groupId === null ? null : parseId(String(input.groupId));
  if (input.groupId != null && !(group && await inGroup(c.env.DB, group, user.id))) return c.json({ error: 'אפשר לכתוב רק בקבוצה שהצטרפת אליה' }, 403);
  if (!group && !['friends', 'public'].includes(input.audience)) return c.json({ error: 'קהל לא תקין' }, 400);

  for (const imageId of imageIds) {
    const owned = typeof imageId === 'string' && await c.env.DB.prepare(UNUSED_IMAGE).bind(imageId, user.id).first();
    if (!owned) return c.json({ error: 'תמונה לא תקינה' }, 400);
  }

  const row = await c.env.DB
    .prepare(`INSERT INTO posts (author_id, body, youtube_id, audience, created_at, page_url, page_title, page_text, page_picture, page_framable, group_id)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id`)
    .bind(user.id, body, findYoutubeId(body), group ? 'friends' : input.audience, Date.now(), ...pageColumns(page), group)
    .first();
  if (imageIds.length) {
    await c.env.DB.batch(imageIds.map((imageId, position) => c.env.DB
      .prepare('UPDATE images SET post_id = ?, position = ? WHERE id = ?')
      .bind(row.id, position, imageId)));
  }
  const tagged = await setMentions(c.env.DB, user.id, { post: row.id }, body, input.mentions ?? []);
  const told = await readersOf(c.env.DB, { group_id: group, audience: 'friends', author_id: user.id }, tagged);
  await notify(c, user, told.map((friend) => ({ user: friend, kind: 'mention', post: row.id, words: body.slice(0, 140) })));
  if (group) {
    // The group is told of a new post in it. Whoever was tagged was told already, by the tag.
    const [{ results: [named] }, { results: members }] = await c.env.DB.batch([
      c.env.DB.prepare('SELECT name FROM network_groups WHERE id = ?').bind(group),
      c.env.DB.prepare('SELECT user_id AS id FROM group_members WHERE group_id = ? AND user_id <> ?').bind(group, user.id),
    ]);
    await notify(c, user, members.filter((member) => !told.includes(member.id))
      .map((member) => ({ user: member.id, kind: 'grouppost', post: row.id, group: named?.name, words: body.slice(0, 140) })));
  } else {
    // Friends hear of the new post. It is in their feed anyway, and the push only says it came.
    const words = body ? body.slice(0, 140) : imageIds.length ? 'תמונה' : page.title ?? page.url;
    await pushNewPost(c, user, { audience: input.audience, author_id: user.id, group_id: null },
      { title: user.name, body: `פוסט חדש: ${words}`, path: `/p/${row.id}` }, told);
  }
  return c.json({ id: row.id }, 201);
});

// Every comment comes back, in the order it was written, with no paging and no ranking.
// The browser groups replies under the comment they answer.
app.get('/api/posts/:id', async (c) => {
  const id = parseId(c.req.param('id'));
  const post = id && (await loadVisiblePost(c, id));
  if (!post) return c.json({ error: 'הפוסט לא נמצא' }, 404);

  const viewer = c.get('user');
  // Whoever reads the post has gone into everything they were told about it.
  if (viewer) {
    later(c, c.env.DB.prepare('UPDATE notices SET opened_at = ?1 WHERE user_id = ?2 AND post_id = ?3 AND opened_at IS NULL')
      .bind(Date.now(), viewer.id, id).run());
  }
  const { results } = await c.env.DB
    .prepare(`SELECT m.*, u.name AS author_name, u.avatar_id AS author_avatar,
      (SELECT id FROM images WHERE comment_id = m.id) AS image_id
      FROM comments m JOIN users u ON u.id = m.author_id
      WHERE m.post_id = ? ORDER BY m.id`)
    .bind(id)
    .all();
  const [[shown], commentFeelings, tagRows] = await Promise.all([
    showPosts(c.env.DB, [post], viewer),
    reactionsOf(c.env.DB, 'comment_id', results.filter((row) => !row.removed_by).map((row) => row.id), viewer),
    c.env.DB.prepare('SELECT comment_id, user_id, label FROM mentions WHERE post_id = ? AND comment_id IS NOT NULL ORDER BY id').bind(id).all(),
  ]);
  const tags = new Map();
  for (const row of tagRows.results) tags.set(row.comment_id, [...(tags.get(row.comment_id) ?? []), { id: row.user_id, name: row.label }]);
  return c.json({
    post: shown,
    comments: results.map((row) => serializeComment(row, viewer, post, commentFeelings, tags)),
  });
});

app.on(['PUT', 'DELETE'], '/api/posts/:id/reaction', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const post = id && (await loadVisiblePost(c, id));
  if (!post) return c.json({ error: 'הפוסט לא נמצא' }, 404);
  return react(c, 'post_id', id, post, post.author_id);
});

app.on(['PUT', 'DELETE'], '/api/comments/:id/reaction', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const comment = id && (await c.env.DB.prepare('SELECT post_id, author_id FROM comments WHERE id = ? AND removed_by IS NULL').bind(id).first());
  const post = comment && (await loadVisiblePost(c, comment.post_id));
  if (!post) return c.json({ error: 'התגובה לא נמצאה' }, 404);
  return react(c, 'comment_id', id, post, comment.author_id);
});

// Only the words of a post can change, and only by its writer. The audience stays as the
// people who answered knew it, and readers are told that the post was edited.
app.put('/api/posts/:id', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const user = c.get('user');
  const post = id && (await c.env.DB.prepare(`${POST_SELECT} WHERE p.id = ? AND p.author_id = ? AND p.deleted_at IS NULL`).bind(id, user.id).first());
  if (!post) return c.json({ error: 'הפוסט לא נמצא' }, 404);

  const input = await readJson(c);
  if (typeof input.body !== 'string') return c.json({ error: 'הפוסט ריק' }, 400);
  const body = input.body.trim();
  if (body.length > MAX_POST) return c.json({ error: 'הפוסט ארוך מדי' }, 400);
  // The live page changes only when it is given: '' takes it away. An address that stays the
  // same is read again, so a page that changed its title shows the new one.
  const page = input.page === undefined || post.shared_id ? undefined : await livePage(c, input.page);
  if (page === null) return c.json({ error: PAGE_PROBLEM }, 400);
  const pageAfter = page === undefined ? post.page_url : page.url;
  // A share may stay without words of its own: the post it quotes speaks for it.
  if (!body && post.image_ids === '[]' && !post.shared_id && !pageAfter) return c.json({ error: 'הפוסט ריק' }, 400);
  const pageChanged = page !== undefined && page.url !== post.page_url;
  if (body !== post.body || pageChanged) {
    Object.assign(post, { body, youtube_id: findYoutubeId(body), edited_at: Date.now() });
    await c.env.DB.prepare('UPDATE posts SET body = ?, youtube_id = ?, edited_at = ? WHERE id = ?').bind(post.body, post.youtube_id, post.edited_at, id).run();
  }
  // Whoever was tagged in the rewriting is told. Whoever was tagged before is not told again.
  const tagged = await setMentions(c.env.DB, user.id, { post: id }, body, input.mentions);
  await notify(c, user, (await readersOf(c.env.DB, post, tagged)).map((friend) => ({ user: friend, kind: 'mention', post: id, words: body.slice(0, 140) })));
  if (page !== undefined) {
    const [url, title, text, picture, framed] = pageColumns(page);
    Object.assign(post, { page_url: url, page_title: title, page_text: text, page_picture: picture, page_framable: framed });
    await c.env.DB.prepare('UPDATE posts SET page_url = ?, page_title = ?, page_text = ?, page_picture = ?, page_framable = ? WHERE id = ?')
      .bind(url, title, text, picture, framed, id).run();
  }
  return c.json({ post: (await showPosts(c.env.DB, [post], user))[0] });
});

app.delete('/api/posts/:id', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const now = Date.now();
  const result = await c.env.DB
    .prepare('UPDATE posts SET deleted_at = ? WHERE id = ? AND author_id = ? AND deleted_at IS NULL')
    .bind(now, id, c.get('user').id)
    .run();
  if (!result.meta.changes) return c.json({ error: 'הפוסט לא נמצא' }, 404);

  // A share with no words of its own is only the quote, so it goes with the post it quoted.
  // A share that says something stays, and tells its readers that the original was deleted.
  const { results: quotes } = await c.env.DB
    .prepare(`UPDATE posts SET deleted_at = ? WHERE shared_id = ? AND body = '' AND deleted_at IS NULL RETURNING id`)
    .bind(now, id)
    .all();
  const gone = JSON.stringify([id, ...quotes.map((quote) => quote.id)]);

  // Deleting a post really deletes its images and those in its comments, not only the links,
  // and what people felt about it and about its comments.
  const posts = 'SELECT value FROM json_each(?1)';
  const attached = `post_id IN (${posts}) OR comment_id IN (SELECT id FROM comments WHERE post_id IN (${posts}))`;
  await c.env.DB.batch([
    c.env.DB.prepare(`DELETE FROM reactions WHERE ${attached}`).bind(gone),
    c.env.DB.prepare(`DELETE FROM notices WHERE post_id IN (${posts}) OR share_id IN (${posts})`).bind(gone),
  ]);
  const { results } = await c.env.DB.prepare(`SELECT id FROM images WHERE ${attached}`).bind(gone).all();
  if (results.length) {
    await c.env.IMAGES.delete(results.map((image) => image.id));
    await c.env.DB.prepare(`DELETE FROM images WHERE ${attached}`).bind(gone).run();
  }
  return c.json({ ok: true });
});

// One click publishes a post again under the name of whoever shares it, for their friends.
// Sharing from someone's share still quotes the original post, and remembers the way it came.
app.post('/api/posts/:id/share', requireUser, async (c) => {
  const db = c.env.DB;
  const user = c.get('user');
  const id = parseId(c.req.param('id'));
  const found = id && (await loadVisiblePost(c, id));
  const original = found?.shared_id ? await loadVisiblePost(c, found.shared_id) : found;
  if (!original) return c.json({ error: 'הפוסט לא נמצא' }, 404);
  if (original.group_id) return c.json({ error: 'פוסט בקבוצה נשאר בקבוצה, ואי אפשר לשתף אותו' }, 400);
  if (original.author_id === user.id) return c.json({ error: 'הפוסט הזה שלך, הוא כבר על הקיר שלך' }, 400);

  // Sharing a post that the member already shared changes nothing.
  const made = await db
    .prepare(`INSERT INTO posts (author_id, body, audience, created_at, shared_id, shared_via)
      VALUES (?, '', 'friends', ?, ?, ?) ON CONFLICT DO NOTHING`)
    .bind(user.id, Date.now(), original.id, found.id === original.id ? null : found.id)
    .run();
  const [shown] = await showPosts(db, [original], user);
  if (made.meta.changes) {
    // The writer is told, and so is whoever's share it came through. The share opens for the
    // writer only if the two are friends, and otherwise the notice leads to their own post.
    const share = shown.shares.mine;
    const told = [{ user: original.author_id, kind: 'share', post: original.id, share, shareVisible: await areFriends(db, user.id, original.author_id) }];
    if (found.id !== original.id && found.author_id !== original.author_id) {
      told.push({ user: found.author_id, kind: 'reshare', post: found.id, share, shareVisible: true });
    }
    await notify(c, user, told);
    // A share is a post of the sharer for their friends, and they hear of it as of any post. The
    // words of the original are left out: some friends of the sharer may not read it.
    await pushNewPost(c, user, { audience: 'friends', author_id: user.id, group_id: null },
      { title: user.name, body: 'שיתוף של פוסט', path: `/p/${share}` }, told.map((notice) => notice.user));
  }
  return c.json({ id: shown.shares.mine, shares: shown.shares }, 201);
});

// Whoever wrote a post sees exactly who shared it, and through whose share it reached them.
// The share itself opens only if its writer is a friend, like any post for friends.
app.get('/api/posts/:id/shares', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const user = c.get('user');
  const post = id && (await c.env.DB
    .prepare('SELECT id FROM posts WHERE id = ? AND author_id = ? AND deleted_at IS NULL AND shared_id IS NULL')
    .bind(id, user.id)
    .first());
  if (!post) return c.json({ error: 'הפוסט לא נמצא' }, 404);
  const { results } = await c.env.DB
    .prepare(`SELECT p.id, p.created_at, u.id AS user_id, u.name, u.avatar_id AS avatar, ${VISIBLE_TO} AS visible,
        w.id AS via_id, w.name AS via_name
      FROM posts p JOIN users u ON u.id = p.author_id
      LEFT JOIN posts v ON v.id = p.shared_via LEFT JOIN users w ON w.id = v.author_id
      WHERE p.shared_id = ?2 AND p.deleted_at IS NULL ORDER BY p.id DESC LIMIT ${MAX_SHARE_NAMES}`)
    .bind(user.id, id)
    .all();
  return c.json({ shares: results.map((row) => ({
    user: { id: row.user_id, name: row.name, avatar: row.avatar },
    at: row.created_at,
    postId: row.visible ? row.id : null,
    via: row.via_id ? { id: row.via_id, name: row.via_name } : null,
  })) });
});

app.post('/api/images', requireUser, async (c) => {
  const user = c.get('user');
  const now = Date.now();
  const today = await c.env.DB
    .prepare('SELECT COUNT(*) AS n FROM images WHERE owner_id = ? AND created_at > ?')
    .bind(user.id, now - 24 * 60 * 60 * 1000)
    .first();
  if (today.n >= IMAGES_PER_DAY) return c.json({ error: 'הגעת למכסת התמונות היומית' }, 429);

  const data = new Uint8Array(await c.req.arrayBuffer());
  if (data.length > MAX_IMAGE_BYTES) return c.json({ error: 'התמונה גדולה מדי' }, 413);
  const clean = stripJpegMetadata(data);
  if (!clean) return c.json({ error: 'רק תמונות JPEG' }, 415);

  const usage = await imageUsage(c);
  if (usage.bytes + clean.length > usage.storageLimit || usage.today >= usage.uploadLimit) {
    return c.json({ error: 'אי אפשר להעלות תמונות כרגע, הגענו למגבלת האחסון של הרשת' }, 429);
  }

  const id = randomToken();
  await c.env.IMAGES.put(id, clean, { httpMetadata: { contentType: 'image/jpeg' } });
  await c.env.DB
    .prepare('INSERT INTO images (id, owner_id, created_at, bytes) VALUES (?, ?, ?, ?)')
    .bind(id, user.id, now, clean.length)
    .run();
  return c.json({ id }, 201);
});

// Every request is checked against the post, so a copied image address does not bypass the audience.
// An image in a message opens only for the two people of that conversation. The cover of a group
// opens for whoever sees the group: every member of the network, and nobody outside it.
app.get('/api/images/:id', async (c) => {
  const id = c.req.param('id');
  const viewer = c.get('user');
  const image = await c.env.DB
    .prepare(`SELECT owner_id, comment_id,
      COALESCE(post_id, (SELECT post_id FROM comments WHERE id = images.comment_id)) AS post_id,
      EXISTS (SELECT 1 FROM users WHERE avatar_id = images.id OR cover_id = images.id) AS profile,
      EXISTS (SELECT 1 FROM network_groups WHERE cover_id = images.id) AS group_cover,
      EXISTS (SELECT 1 FROM messages m JOIN conversations k ON k.id = m.conversation_id
        WHERE m.id = images.message_id AND ?2 IN (k.low_id, k.high_id)) AS in_conversation
      FROM images WHERE id = ?1`)
    .bind(id, viewer?.id ?? 0)
    .first();
  const post = image?.post_id && (await loadVisiblePost(c, image.post_id));
  const visible = image?.profile || post || image?.in_conversation || (image?.group_cover && viewer) || (image && !image.post_id && viewer?.id === image.owner_id);
  const object = visible && (await c.env.IMAGES.get(id));
  if (!object) return c.json({ error: 'התמונה לא נמצאה' }, 404);
  return new Response(object.body, {
    headers: {
      'Content-Type': 'image/jpeg',
      'Cache-Control': 'private, no-cache',
      'X-Content-Type-Options': 'nosniff',
    },
  });
});

app.post('/api/posts/:id/comments', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const post = id && (await loadVisiblePost(c, id));
  if (!post) return c.json({ error: 'הפוסט לא נמצא' }, 404);

  const input = await readJson(c);
  const user = c.get('user');
  const body = typeof input.body === 'string' ? input.body.trim() : '';
  const image = input.image ?? null;
  if (body.length > MAX_COMMENT || (!body && !image)) return c.json({ error: 'התגובה ריקה או ארוכה מדי' }, 400);
  if (image !== null) {
    const owned = typeof image === 'string' && await c.env.DB.prepare(UNUSED_IMAGE).bind(image, user.id).first();
    if (!owned) return c.json({ error: 'תמונה לא תקינה' }, 400);
  }

  let parentId = null;
  if (input.parentId !== undefined && input.parentId !== null) {
    const parent = Number.isSafeInteger(input.parentId) && await c.env.DB
      .prepare('SELECT id, parent_id FROM comments WHERE id = ? AND post_id = ? AND removed_by IS NULL')
      .bind(input.parentId, id)
      .first();
    if (!parent) return c.json({ error: 'התגובה לא נמצאה' }, 404);
    parentId = parent.parent_id ?? parent.id;
  }

  const row = await c.env.DB
    .prepare('INSERT INTO comments (post_id, author_id, body, created_at, parent_id) VALUES (?, ?, ?, ?, ?) RETURNING id')
    .bind(id, user.id, body, Date.now(), parentId)
    .first();
  if (image) await c.env.DB.prepare('UPDATE images SET comment_id = ? WHERE id = ?').bind(row.id, image).run();

  // Who is told: whoever wrote the comment that was answered, the writer of the post, and the
  // others who wrote in the same thread. Each of them once, and only if they may read the post.
  const told = new Map();
  if (parentId) {
    const [top, others] = await c.env.DB.batch([
      c.env.DB.prepare('SELECT author_id FROM comments WHERE id = ?').bind(parentId),
      c.env.DB.prepare('SELECT DISTINCT author_id FROM comments WHERE parent_id = ? AND removed_by IS NULL AND id < ?').bind(parentId, row.id),
    ]);
    told.set(top.results[0].author_id, 'reply');
    for (const other of others.results) if (!told.has(other.author_id)) told.set(other.author_id, 'thread');
  }
  if (told.get(post.author_id) !== 'reply') told.set(post.author_id, 'comment');
  told.delete(user.id);
  // A friend tagged in the comment is told of the tag, unless the comment already reaches them.
  for (const friend of await setMentions(c.env.DB, user.id, { post: id, comment: row.id }, body, input.mentions ?? [])) {
    if (!told.has(friend)) told.set(friend, 'mention');
  }
  told.delete(user.id);
  const readers = await readersOf(c.env.DB, post, [...told.keys()]);
  await notify(c, user, readers.map((reader) => ({
    user: reader, kind: told.get(reader), post: id, comment: row.id, words: body ? body.slice(0, 140) : 'תמונה', onShare: !!post.shared_id,
  })));
  return c.json({ id: row.id }, 201);
});

// A comment is rewritten only by whoever wrote it. The owner of the post may remove it, not reword it.
app.put('/api/comments/:id', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const user = c.get('user');
  const comment = id && (await c.env.DB
    .prepare(`SELECT m.body, m.post_id, p.audience, p.author_id, p.group_id, (SELECT id FROM images WHERE comment_id = m.id) AS image_id FROM comments m
      JOIN posts p ON p.id = m.post_id WHERE m.id = ? AND m.author_id = ? AND m.removed_by IS NULL AND p.deleted_at IS NULL`)
    .bind(id, user.id)
    .first());
  if (!comment) return c.json({ error: 'התגובה לא נמצאה' }, 404);

  const input = await readJson(c);
  const body = typeof input.body === 'string' ? input.body.trim() : '';
  if (body.length > MAX_COMMENT || (!body && !comment.image_id)) return c.json({ error: 'התגובה ריקה או ארוכה מדי' }, 400);
  if (body !== (comment.body ?? '')) await c.env.DB.prepare('UPDATE comments SET body = ?, edited_at = ? WHERE id = ?').bind(body, Date.now(), id).run();
  const tagged = await setMentions(c.env.DB, user.id, { post: comment.post_id, comment: id }, body, input.mentions);
  const readers = await readersOf(c.env.DB, { audience: comment.audience, author_id: comment.author_id, group_id: comment.group_id }, tagged);
  await notify(c, user, readers.map((reader) => ({ user: reader, kind: 'mention', post: comment.post_id, comment: id, words: body.slice(0, 140) })));
  return c.json({ ok: true });
});

app.delete('/api/comments/:id', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const user = c.get('user');
  const comment = id && (await c.env.DB
    .prepare(`SELECT m.author_id, p.author_id AS post_owner_id FROM comments m
      JOIN posts p ON p.id = m.post_id WHERE m.id = ? AND m.removed_by IS NULL`)
    .bind(id)
    .first());
  if (!comment) return c.json({ error: 'התגובה לא נמצאה' }, 404);

  const removedBy = user.id === comment.author_id ? 'author' : user.id === comment.post_owner_id ? 'post_owner' : null;
  if (!removedBy) return c.json({ error: 'אין הרשאה' }, 403);
  await c.env.DB.batch([
    c.env.DB.prepare('UPDATE comments SET body = NULL, removed_by = ? WHERE id = ?').bind(removedBy, id),
    c.env.DB.prepare('DELETE FROM reactions WHERE comment_id = ?').bind(id),
    c.env.DB.prepare('DELETE FROM notices WHERE comment_id = ?').bind(id),
  ]);

  const image = await c.env.DB.prepare('SELECT id FROM images WHERE comment_id = ?').bind(id).first();
  if (image) {
    await c.env.IMAGES.delete(image.id);
    await c.env.DB.prepare('DELETE FROM images WHERE id = ?').bind(image.id).run();
  }
  return c.json({ ok: true });
});

// The server fetches a video's title and picture, so that Google never learns who is reading.
// Nothing about the reader is passed on, and only the player itself needs a click.
app.get('/api/youtube/:id', async (c) => {
  const id = c.req.param('id');
  if (!YOUTUBE_ID.test(id)) return c.json({ error: 'לא נמצא' }, 404);
  const watch = encodeURIComponent(`https://www.youtube.com/watch?v=${id}`);
  const origin = c.env.YOUTUBE_ORIGIN ?? 'https://www.youtube.com';
  const response = await fetch(`${origin}/oembed?format=json&url=${watch}`).catch(() => null);
  const details = response?.ok ? await response.json().catch(() => null) : null;
  c.header('Cache-Control', `public, max-age=${VIDEO_CACHE_SECONDS}`);
  return c.json({ title: typeof details?.title === 'string' ? details.title : null });
});

// The card under a link in a post, a comment or a message: its title, a line and a picture. The
// server reads the page, so the site never learns who reads about it, and keeps what it read for
// a day, so a link that many see is read once. The picture comes through here too.
const LINK_CACHE_SECONDS = 24 * 60 * 60;

app.get('/api/link', requireUser, async (c) => {
  const where = { own: new URL(c.req.url).host, local: c.env.DEV_LOGIN === '1' && isLocalhost(c) };
  const url = pageUrl(c.req.query('url') ?? '', where);
  if (!url) return c.json({ error: 'לא נמצא' }, 404);
  const key = new Request(`https://link-card.invalid/${encodeURIComponent(url)}`);
  const cache = globalThis.caches?.default;
  let found = cache ? await cache.match(key).then((hit) => hit?.json()).catch(() => null) : null;
  if (!found) {
    found = await readLink(url, where);
    if (cache) {
      const keep = new Response(JSON.stringify(found), { headers: { 'Content-Type': 'application/json', 'Cache-Control': `max-age=${LINK_CACHE_SECONDS}` } });
      c.executionCtx.waitUntil(cache.put(key, keep).catch(() => {}));
    }
  }
  c.header('Cache-Control', `private, max-age=${LINK_CACHE_SECONDS}`);
  return c.json({
    title: found.title ?? null,
    text: found.text ?? null,
    picture: found.picture ? `/api/link/picture?src=${encodeURIComponent(found.picture)}` : null,
  });
});

app.get('/api/link/picture', requireUser, async (c) => {
  const src = pageUrl(c.req.query('src') ?? '', { own: new URL(c.req.url).host });
  const picture = src && (await pagePicture(src));
  return picture || c.json({ error: 'לא נמצא' }, 404);
});

// The picture of a post's live page, for whoever may read the post.
app.get('/api/posts/:id/page-picture', async (c) => {
  const id = parseId(c.req.param('id'));
  const post = id && (await loadVisiblePost(c, id));
  const picture = post?.page_picture && (await pagePicture(post.page_picture));
  return picture || c.json({ error: 'לא נמצא' }, 404);
});

// A picture from outside, passed through this server so the reader's browser contacts nobody else.
const pictureUrl = (src) => `/api/picture?src=${encodeURIComponent(src)}`;
const withPicture = (item) => ({ ...item, image: item.image ? pictureUrl(item.image) : null });

app.get('/api/picture', requireUser, async (c) => {
  let src;
  try {
    src = new URL(c.req.query('src') ?? '');
  } catch {
    return c.json({ error: 'לא נמצא' }, 404);
  }
  if (src.protocol !== 'https:' || !PICTURE_HOSTS.includes(src.host)) return c.json({ error: 'לא נמצא' }, 404);
  const response = await fetch(src, {
    headers: { 'User-Agent': 'free-network-digest/1.0 (https://free-network.orimosenzon.workers.dev)' },
    cf: { cacheEverything: true, cacheTtl: 86400 },
  }).catch(() => null);
  const type = response?.headers.get('Content-Type') ?? '';
  if (!response?.ok || !/^image\/(jpeg|png|gif|webp)/.test(type)) return c.json({ error: 'לא נמצא' }, 404);
  return new Response(response.body, {
    headers: { 'Content-Type': type, 'Cache-Control': 'private, max-age=86400', 'X-Content-Type-Options': 'nosniff' },
  });
});

app.get('/api/youtube/:id/thumb', async (c) => {
  const id = c.req.param('id');
  if (!YOUTUBE_ID.test(id)) return c.json({ error: 'לא נמצא' }, 404);
  const origin = c.env.YOUTUBE_ORIGIN ?? 'https://i.ytimg.com';
  const response = await fetch(`${origin}/vi/${id}/hqdefault.jpg`).catch(() => null);
  if (!response?.ok) return c.json({ error: 'לא נמצא' }, 404);
  return new Response(response.body, {
    headers: {
      'Content-Type': 'image/jpeg',
      'Cache-Control': `public, max-age=${VIDEO_CACHE_SECONDS}`,
      'X-Content-Type-Options': 'nosniff',
    },
  });
});

// Aerial pictures of the earth, for the globe seen from close up. They pass through this server,
// so whoever holds the pictures never learns who looked at which place. Only members get them,
// and only as far in as the pictures go.
const TILE_ZOOM = [3, 17];
const TILE_CACHE_SECONDS = 30 * 24 * 60 * 60;

app.get('/api/tiles/:z/:x/:y', requireUser, async (c) => {
  const [z, x, y] = ['z', 'x', 'y'].map((name) => parseId(c.req.param(name)));
  const inside = z !== null && x !== null && y !== null && z >= TILE_ZOOM[0] && z <= TILE_ZOOM[1] && x < 2 ** z && y < 2 ** z;
  if (!inside) return c.json({ error: 'לא נמצא' }, 404);
  const origin = c.env.TILES_ORIGIN ?? 'https://server.arcgisonline.com';
  const response = await fetch(`${origin}/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${y}/${x}`, {
    cf: { cacheEverything: true, cacheTtl: TILE_CACHE_SECONDS },
  }).catch(() => null);
  const type = response?.ok ? response.headers.get('content-type') ?? '' : '';
  if (!type.startsWith('image/')) return c.json({ error: 'התצלום לא הגיע' }, 502);
  return new Response(response.body, {
    headers: {
      'Content-Type': type.split(';')[0],
      'Cache-Control': `private, max-age=${TILE_CACHE_SECONDS}`,
      'X-Content-Type-Options': 'nosniff',
    },
  });
});

app.get('/api/users', requireUser, async (c) => {
  const q = (c.req.query('q') ?? '').trim();
  if (q.length < 2) return c.json({ users: [] });
  const pattern = `%${q.replace(/[\\%_]/g, '\\$&')}%`;
  const { results } = await c.env.DB
    .prepare(`SELECT id, name, avatar_id AS avatar FROM users WHERE name LIKE ? ESCAPE '\\' AND name <> '' AND id <> ? AND blocked_at IS NULL ORDER BY name LIMIT 20`)
    .bind(pattern, c.get('user').id)
    .all();
  return c.json({ users: results });
});

// Someone's page: their pictures, and the posts this viewer is allowed to see.
app.get('/api/users/:id', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const viewer = c.get('user');
  const person = id && (await c.env.DB
    .prepare(`SELECT id, name, avatar_id AS avatar, cover_id AS cover, bot FROM users WHERE id = ? AND name <> ''`)
    .bind(id)
    .first());
  if (!person) return c.json({ error: 'המשתמש לא נמצא' }, 404);

  const link = await c.env.DB
    .prepare(`SELECT requester_id, status FROM friendships
      WHERE (requester_id = ?1 AND addressee_id = ?2) OR (requester_id = ?2 AND addressee_id = ?1)`)
    .bind(viewer.id, id)
    .first();
  const friendship = id === viewer.id ? 'self'
    : link?.status === 'accepted' ? 'friends'
      : link ? (link.requester_id === viewer.id ? 'outgoing' : 'incoming') : null;

  const before = parseId(c.req.query('before') ?? '') ?? Number.MAX_SAFE_INTEGER;
  const seesAll = friendship === 'self' || friendship === 'friends';
  const { results } = await c.env.DB
    .prepare(`${POST_SELECT}
      WHERE p.deleted_at IS NULL AND p.author_id = ?1 AND p.id < ?2 AND p.group_id IS NULL AND (?3 OR p.audience = 'public')
      ORDER BY p.id DESC LIMIT ?4`)
    .bind(id, before, seesAll ? 1 : 0, PAGE_SIZE)
    .all();
  // How many friends they have is told to whoever may see who they are: the person and their friends.
  const friends = seesAll ? (await c.env.DB.prepare(`SELECT COUNT(*) AS n FROM users WHERE id IN (${FRIEND_IDS}) AND name <> ''`).bind(id).first()).n : null;
  return c.json({
    user: { ...person, bot: !!person.bot },
    friendship,
    friends,
    posts: await showPosts(c.env.DB, results, viewer),
    hasMore: results.length === PAGE_SIZE,
  });
});

// The friends of a member, for the member and for their friends only: this is how people who
// share a friend find each other. Beside each one is what they are to the reader, and how many
// friends the two have in common.
app.get('/api/users/:id/friends', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  const viewer = c.get('user').id;
  const db = c.env.DB;
  const person = id && (await db.prepare(`SELECT id, name, avatar_id AS avatar FROM users WHERE id = ? AND name <> ''`).bind(id).first());
  if (!person) return c.json({ error: 'המשתמש לא נמצא' }, 404);
  if (id !== viewer && !(await areFriends(db, viewer, id))) return c.json({ error: 'רק חברים רואים את רשימת החברים' }, 403);
  const { results } = await db
    .prepare(`SELECT u.id, u.name, u.avatar_id AS avatar,
        (SELECT f.status || (f.requester_id = ?1) FROM friendships f
          WHERE (f.requester_id = ?1 AND f.addressee_id = u.id) OR (f.requester_id = u.id AND f.addressee_id = ?1)) AS link,
        (SELECT COUNT(*) FROM friendships g WHERE g.status = 'accepted'
          AND ((g.requester_id = u.id AND g.addressee_id IN (${FRIEND_IDS})) OR (g.addressee_id = u.id AND g.requester_id IN (${FRIEND_IDS})))) AS mutual
      FROM users u WHERE u.id IN (${FRIEND_IDS.replaceAll('?1', '?2')}) AND u.name <> '' ORDER BY u.name LIMIT 1000`)
    .bind(viewer, id)
    .all();
  const LINKS = { accepted0: 'friends', accepted1: 'friends', pending1: 'outgoing', pending0: 'incoming' };
  return c.json({
    user: person,
    friends: results.map((row) => ({
      id: row.id, name: row.name, avatar: row.avatar, mutual: row.id === viewer ? 0 : row.mutual,
      friendship: row.id === viewer ? 'self' : LINKS[row.link] ?? null,
    })),
  });
});

app.get('/api/friends', requireUser, async (c) => {
  const { results } = await c.env.DB
    .prepare(`SELECT u.id, u.name, u.avatar_id AS avatar, u.name_alts AS alts, f.status, f.requester_id = ?1 AS outgoing
      FROM friendships f
      JOIN users u ON u.id = CASE WHEN f.requester_id = ?1 THEN f.addressee_id ELSE f.requester_id END
      WHERE (f.requester_id = ?1 OR f.addressee_id = ?1) AND u.name <> ''
      ORDER BY u.name`)
    .bind(c.get('user').id)
    .all();
  const person = ({ id, name, avatar }) => ({ id, name, avatar });
  return c.json({
    // Friends come with the other spellings of their names, for tagging.
    friends: results.filter((r) => r.status === 'accepted').map((r) => ({ ...person(r), alts: r.alts ? r.alts.split(', ') : [] })),
    incoming: results.filter((r) => r.status === 'pending' && !r.outgoing).map(person),
    outgoing: results.filter((r) => r.status === 'pending' && r.outgoing).map(person),
  });
});

// Friends of the reader's friends who are not connected to the reader yet, each with exactly
// the friends they have in common. The order is plain and said on the page: whoever shares more
// friends comes first, and then by name.
app.get('/api/friends/suggested', requireUser, async (c) => {
  const { results } = await c.env.DB
    .prepare(`SELECT u.id, u.name, u.avatar_id AS avatar, COUNT(*) AS n,
        json_group_array(json_object('id', m.id, 'name', m.name)) AS through
      FROM (SELECT requester_id AS mine, addressee_id AS theirs FROM friendships WHERE status = 'accepted'
        UNION ALL SELECT addressee_id, requester_id FROM friendships WHERE status = 'accepted') e
      JOIN users u ON u.id = e.theirs JOIN users m ON m.id = e.mine
      WHERE e.mine IN (${FRIEND_IDS}) AND e.theirs <> ?1 AND u.name <> '' AND m.name <> ''
        AND e.theirs NOT IN (SELECT requester_id FROM friendships WHERE addressee_id = ?1
          UNION SELECT addressee_id FROM friendships WHERE requester_id = ?1)
      GROUP BY u.id ORDER BY n DESC, u.name LIMIT 40`)
    .bind(c.get('user').id)
    .all();
  return c.json({ people: results.map((row) => ({ id: row.id, name: row.name, avatar: row.avatar, through: JSON.parse(row.through) })) });
});

// The globe: every friend, and the place of those who chose to share one. Only friends are
// ever listed, so a place reaches nobody else.
app.get('/api/globe', requireUser, async (c) => {
  const { results } = await c.env.DB
    .prepare(`SELECT id, name, avatar_id AS avatar, lat, lng, status_text, status_at FROM users
      WHERE id IN (${FRIEND_IDS}) AND name <> '' ORDER BY name`)
    .bind(c.get('user').id)
    .all();
  return c.json({ friends: results.map((row) => ({
    id: row.id, name: row.name, avatar: row.avatar, place: place(row), status: status(row)?.text ?? null,
  })) });
});

// The update: a short, finite list of what happened lately, in widening circles. Friends come
// from the network itself, with no ranking: each list is simply the newest first. The rest
// comes from sources outside it, which the server reads so the reader's browser does not.
const UPDATE_WORDS = 90;

app.get('/api/update', requireUser, async (c) => {
  const db = c.env.DB;
  const me = c.get('user').id;
  const now = Date.now();
  const person = (row) => ({ id: row.id, name: row.name, avatar: row.avatar });
  const friend = `u.id IN (${FRIEND_IDS}) AND u.name <> ''`;
  const seen = parseId(c.req.query('seen') ?? '');
  // An expired line is erased, not just hidden.
  await db.prepare('UPDATE users SET status_text = NULL, status_at = NULL WHERE status_at <= ?').bind(now - STATUS_MS).run();

  // Only what goes on with the friends themselves. What they did around the reader (comments,
  // feelings, shares) is told in the notices, and here there is just the number that wait there.
  const [statuses, fresh, moved, joined, quiet, [waiting]] = (await db.batch([
    db.prepare(`SELECT u.id, u.name, u.avatar_id AS avatar, u.status_text, u.status_at FROM users u
      WHERE ${friend} AND u.status_text IS NOT NULL ORDER BY u.status_at DESC LIMIT 8`).bind(me),
    // Posts the reader has not seen yet, with the first words of the newest. What was seen is known
    // only to their device, which says so here. A device that remembers nothing gets the last three days.
    db.prepare(`SELECT g.*, SUBSTR(last.body, 1, ${UPDATE_WORDS}) AS words FROM (
        SELECT u.id, u.name, u.avatar_id AS avatar, COUNT(*) AS n, MAX(p.id) AS newest
        FROM posts p JOIN users u ON u.id = p.author_id
        WHERE ${friend} AND p.deleted_at IS NULL AND p.group_id IS NULL AND p.created_at > ?2 AND p.id > ?3
        GROUP BY u.id) g JOIN posts last ON last.id = g.newest
      ORDER BY g.newest DESC LIMIT 8`).bind(me, now - (seen ? 14 : 3) * DAY_MS, seen ?? 0),
    db.prepare(`SELECT u.id, u.name, u.avatar_id AS avatar, u.lat, u.lng, u.place_at FROM users u
      WHERE ${friend} AND u.lat IS NOT NULL AND u.place_at > ?2 ORDER BY u.place_at DESC LIMIT 3`).bind(me, now - 14 * DAY_MS),
    db.prepare(`SELECT u.id, u.name, u.avatar_id AS avatar, u.created_at FROM users u
      WHERE ${friend} AND u.created_at > ?2 ORDER BY u.created_at DESC LIMIT 3`).bind(me, now - 14 * DAY_MS),
    // Friends who have been here a month and said nothing in that time: a nudge to get in touch.
    db.prepare(`SELECT * FROM (SELECT u.id, u.name, u.avatar_id AS avatar,
        (SELECT MAX(created_at) FROM posts WHERE author_id = u.id AND deleted_at IS NULL) AS last
      FROM users u WHERE ${friend} AND u.created_at < ?2 AND u.status_text IS NULL)
      WHERE last IS NULL OR last < ?2 ORDER BY last IS NULL, last LIMIT 2`).bind(me, now - 30 * DAY_MS),
    db.prepare(UNSEEN_NOTICES).bind(me),
  ])).map((part) => part.results);

  const news = await outsideNews(c.env, now);
  return c.json({
    notices: waiting.unseen,
    friends: {
      statuses: statuses.map((row) => ({ user: person(row), text: row.status_text, at: row.status_at })),
      fresh: fresh.map((row) => ({ user: person(row), count: row.n, postId: row.newest, words: row.words || null })),
      moved: moved.map((row) => ({ user: person(row), place: place(row), at: row.place_at })),
      joined: joined.map((row) => ({ user: person(row), at: row.created_at })),
      quiet: quiet.filter((row) => ![...moved, ...joined].some((other) => other.id === row.id))
        .map((row) => ({ user: person(row), last: row.last })),
    },
    community: {
      events: news.events.slice(0, 12).map(withPicture),
      moreEvents: Math.max(0, news.events.length - 12),
      plans: news.plans.slice(0, 5),
    },
    israel: israelNews(news).map(withPicture),
    country: news.country.slice(0, 6).map(withPicture),
    world: news.world.slice(0, 6).map(withPicture),
  });
});

// The notices of the member, the newest first, in pages that go back to the beginning. Nothing
// is folded together and nothing is left out: every comment, feeling and share is its own line.
app.get('/api/notices', requireUser, async (c) => {
  const user = c.get('user');
  const kinds = NOTICE_GROUPS[c.req.query('group')];
  const [at, id] = (c.req.query('before') ?? '').split('.').map((part) => parseId(part));
  const now = Date.now();
  const { results } = await c.env.DB
    .prepare(`${NOTICE_SELECT}
      AND (?2 IS NULL OR n.kind IN (SELECT value FROM json_each(?2)))
      AND (n.at < ?3 OR (n.at = ?3 AND n.id < ?4))
      ORDER BY n.at DESC, n.id DESC LIMIT ?5`)
    .bind(user.id, kinds ? JSON.stringify(kinds) : null, at ?? Number.MAX_SAFE_INTEGER, id ?? Number.MAX_SAFE_INTEGER, NOTICES_PAGE + 1)
    .all();
  const page = results.slice(0, NOTICES_PAGE);
  return c.json({
    notices: page.map((row) => serializeNotice(row, user.notices_seen_at)),
    before: results.length > NOTICES_PAGE ? `${page.at(-1).at}.${page.at(-1).id}` : null,
    now,
  });
});

// The member has seen their notices up to the moment the page was given to them. The mark only
// moves forward, and never past now, so what comes later is still counted.
app.put('/api/notices/seen', requireUser, async (c) => {
  const { upTo } = await readJson(c);
  const now = Date.now();
  await c.env.DB
    .prepare('UPDATE users SET notices_seen_at = MAX(notices_seen_at, ?) WHERE id = ?')
    .bind(Number.isSafeInteger(upTo) && upTo > 0 && upTo < now ? upTo : now, c.get('user').id)
    .run();
  return c.json({ ok: true });
});

// The member went into one notice, or asks to have all of them marked as opened.
app.put('/api/notices/opened', requireUser, async (c) => {
  await c.env.DB.prepare('UPDATE notices SET opened_at = ?1 WHERE user_id = ?2 AND opened_at IS NULL').bind(Date.now(), c.get('user').id).run();
  return c.json({ ok: true });
});

app.put('/api/notices/:id/opened', requireUser, async (c) => {
  const id = parseId(c.req.param('id'));
  if (!id) return c.json({ error: 'לא נמצא' }, 404);
  await c.env.DB.prepare('UPDATE notices SET opened_at = ?1 WHERE id = ?2 AND user_id = ?3 AND opened_at IS NULL').bind(Date.now(), id, c.get('user').id).run();
  return c.json({ ok: true });
});

// This device asks to be told also when the network is closed. It is tied to the session, and
// a device that was used by someone else before now belongs to whoever is logged in on it.
app.put('/api/push', requireUser, async (c) => {
  if (!pushReady(c.env)) return c.json({ error: 'אין כאן התראות למכשיר' }, 404);
  const device = pushDevice(await readJson(c), { local: c.env.DEV_LOGIN === '1' && isLocalhost(c) });
  if (!device) return c.json({ error: 'המכשיר לא נרשם להתראות, נסו שוב' }, 400);
  const db = c.env.DB;
  const user = c.get('user');
  await db.batch([
    db.prepare(`INSERT INTO push_devices (endpoint, user_id, session_hash, p256dh, auth, created_at) VALUES (?, ?, ?, ?, ?, ?)
      ON CONFLICT (endpoint) DO UPDATE SET user_id = excluded.user_id, session_hash = excluded.session_hash,
        p256dh = excluded.p256dh, auth = excluded.auth`)
      .bind(device.endpoint, user.id, await sha256(getCookie(c, SESSION_COOKIE)), device.p256dh, device.auth, Date.now()),
    db.prepare(`DELETE FROM push_devices WHERE user_id = ?1 AND endpoint NOT IN
      (SELECT endpoint FROM push_devices WHERE user_id = ?1 ORDER BY created_at DESC LIMIT ${MAX_PUSH_DEVICES})`).bind(user.id),
  ]);
  await journal(c, 'push', `on, through ${new URL(device.endpoint).hostname}`);
  return c.json({ ok: true });
});

app.delete('/api/push', requireUser, async (c) => {
  const { endpoint } = await readJson(c);
  const gone = await c.env.DB.prepare('DELETE FROM push_devices WHERE endpoint = ? AND user_id = ?').bind(String(endpoint), c.get('user').id).run();
  if (gone.meta.changes) await journal(c, 'push', 'off');
  return c.json({ ok: true });
});

// The kinds of things the member does not want pushed, on all their devices. They still appear
// on the notices page.
app.put('/api/push/muted', requireUser, async (c) => {
  const { muted } = await readJson(c);
  const kept = PUSH_GROUPS.filter((group) => Array.isArray(muted) && muted.includes(group));
  await c.env.DB.prepare('UPDATE users SET push_muted = ? WHERE id = ?').bind(kept.join(','), c.get('user').id).run();
  return c.json({ muted: kept });
});

// A quiet time, on every device: no push at all for an hour, for eight hours or until the
// morning. 'off' ends it. Nothing is lost: it all waits on the page and in the messages.
app.put('/api/push/quiet', requireUser, async (c) => {
  const { span } = await readJson(c);
  if (span !== 'off' && !QUIET_SPANS.includes(span)) return c.json({ error: 'משך לא מוכר' }, 400);
  const until = span === 'off' ? null : quietUntil(span);
  await c.env.DB.prepare('UPDATE users SET push_quiet_until = ? WHERE id = ?').bind(until, c.get('user').id).run();
  return c.json({ until });
});

// Silencing one person: what they do still comes, on the page and in the conversation, only
// without a push. Any member can be silenced, friend or not, and they are not told.
app.on(['PUT', 'DELETE'], '/api/push/silenced/:id', requireUser, async (c) => {
  const db = c.env.DB;
  const me = c.get('user').id;
  const other = parseId(c.req.param('id'));
  const person = other && other !== me && (await db.prepare(`SELECT id FROM users WHERE id = ? AND name <> ''`).bind(other).first());
  if (!person) return c.json({ error: 'המשתמש לא נמצא' }, 404);
  if (c.req.method === 'PUT') {
    await db.prepare('INSERT INTO push_silenced (user_id, other_id, created_at) VALUES (?, ?, ?) ON CONFLICT DO NOTHING').bind(me, other, Date.now()).run();
  } else {
    await db.prepare('DELETE FROM push_silenced WHERE user_id = ? AND other_id = ?').bind(me, other).run();
  }
  return c.json({ silenced: (await db.prepare(SILENCED_SELECT).bind(me).all()).results });
});

// A push to the member's own devices, so they can see that it arrives and what it looks like.
app.post('/api/push/test', requireUser, async (c) => {
  const delivered = await pushTo(c, c.get('user').id, 'test', {
    title: 'הרשת החופשית', body: 'זו התראה לדוגמה. ככה זה ייראה כשמישהו יכתוב לך.', path: '/notices', tag: 'test', show: true,
  });
  return c.json({ delivered });
});

// Asking someone who already asked you accepts their request.
app.post('/api/friends/:id', requireUser, async (c) => {
  const other = parseId(c.req.param('id'));
  const me = c.get('user').id;
  const target = other && other !== me
    && (await c.env.DB.prepare(`SELECT id FROM users WHERE id = ? AND name <> ''`).bind(other).first());
  if (!target) return c.json({ error: 'המשתמש לא נמצא' }, 404);

  const accepted = await c.env.DB
    .prepare(`UPDATE friendships SET status = 'accepted' WHERE requester_id = ? AND addressee_id = ?`)
    .bind(other, me)
    .run();
  if (accepted.meta.changes) {
    await notify(c, c.get('user'), [{ user: other, kind: 'accepted' }]);
    return c.json({ status: 'accepted' });
  }

  const asked = await c.env.DB
    .prepare(`INSERT INTO friendships (requester_id, addressee_id, status, created_at)
      VALUES (?, ?, 'pending', ?) ON CONFLICT DO NOTHING`)
    .bind(me, other, Date.now())
    .run();
  if (asked.meta.changes) await notify(c, c.get('user'), [{ user: other, kind: 'request' }]);
  return c.json({ status: 'pending' });
});

// Cancels a request, declines one, or ends a friendship.
app.delete('/api/friends/:id', requireUser, async (c) => {
  await c.env.DB
    .prepare(`DELETE FROM friendships
      WHERE (requester_id = ?1 AND addressee_id = ?2) OR (requester_id = ?2 AND addressee_id = ?1)`)
    .bind(c.get('user').id, parseId(c.req.param('id')))
    .run();
  return c.json({ ok: true });
});

// Private messages. A conversation is between two members, and only the two of them ever get
// anything from these routes. It is addressed by the other member's id.
async function correspondent(c) {
  const id = parseId(c.req.param('userId'));
  if (!id || id === c.get('user').id) return null;
  const person = await c.env.DB.prepare(`SELECT id, name, avatar_id AS avatar, bot FROM users WHERE id = ? AND name <> ''`).bind(id).first();
  return person && { ...person, bot: !!person.bot };
}

// Every conversation of the reader, the one with the newest message first.
app.get('/api/messages', requireUser, async (c) => {
  const me = c.get('user').id;
  const { results } = await c.env.DB
    .prepare(`SELECT u.id, u.name, u.avatar_id AS avatar,
        m.sender_id, SUBSTR(m.body, 1, 140) AS body, m.created_at, m.removed_at,
        EXISTS (SELECT 1 FROM images WHERE message_id = m.id) AS has_image,
        (SELECT COUNT(*) FROM messages x WHERE x.conversation_id = k.id AND x.sender_id <> ?1 AND x.removed_at IS NULL
          AND x.id > CASE WHEN k.low_id = ?1 THEN k.low_read ELSE k.high_read END) AS unread
      FROM conversations k
      JOIN users u ON u.id = CASE WHEN k.low_id = ?1 THEN k.high_id ELSE k.low_id END
      JOIN messages m ON m.id = (SELECT MAX(id) FROM messages WHERE conversation_id = k.id)
      WHERE k.low_id = ?1 OR k.high_id = ?1
      ORDER BY m.id DESC LIMIT 200`)
    .bind(me)
    .all();
  return c.json({ conversations: results.map((row) => ({
    user: { id: row.id, name: row.name, avatar: row.avatar },
    last: { mine: row.sender_id === me, body: row.body, image: !!row.has_image, at: row.created_at, removed: !!row.removed_at },
    unread: row.unread,
  })) });
});

// One conversation. Asked plainly it is the newest page, and "before" pages back. "after" brings
// only what was written since, with the ids of messages removed since "since": that is what an
// open conversation asks every few seconds, as there is no live connection.
app.get('/api/messages/:userId', requireUser, async (c) => {
  const db = c.env.DB;
  const me = c.get('user').id;
  const person = await correspondent(c);
  if (!person) return c.json({ error: 'המשתמש לא נמצא' }, 404);

  const now = Date.now();
  const [conversation, canSend] = await Promise.all([conversationOf(db, me, person.id), mayWrite(db, me, person.id)]);
  const base = { user: person, canSend, now };
  if (!conversation) return c.json({ ...base, messages: [], removed: [], hasMore: false, readUpTo: 0 });
  base.readUpTo = conversation.low_id === me ? conversation.low_read : conversation.high_read;
  const viewer = c.get('user');
  const shown = async (rows) => {
    const feelings = await messageReactions(db, rows.map((row) => row.id), viewer);
    return rows.map((row) => serializeMessage(row, me, feelings));
  };

  // Besides the new messages: the ones removed since "since", and the older ones whose feelings
  // changed since then, with all their feelings as they are now.
  const after = parseId(c.req.query('after') ?? '');
  if (after !== null) {
    const since = (parseId(c.req.query('since') ?? '') ?? now) - REMOVAL_OVERLAP_MS;
    const [fresh, gone, felt] = await db.batch([
      db.prepare(`${MESSAGE_SELECT} WHERE m.conversation_id = ? AND m.id > ? ORDER BY m.id LIMIT ?`).bind(conversation.id, after, MESSAGES_PAGE * 4),
      db.prepare('SELECT id FROM messages WHERE conversation_id = ? AND removed_at >= ? AND id <= ?').bind(conversation.id, since, after),
      db.prepare('SELECT id FROM messages WHERE conversation_id = ? AND felt_at >= ? AND id <= ? AND removed_at IS NULL LIMIT ?').bind(conversation.id, since, after, MESSAGES_PAGE * 4),
    ]);
    const feelings = await messageReactions(db, felt.results.map((row) => row.id), viewer);
    return c.json({
      ...base,
      messages: await shown(fresh.results),
      removed: gone.results.map((row) => row.id),
      felt: [...feelings].map(([id, reactions]) => ({ id, reactions })),
    });
  }

  const before = parseId(c.req.query('before') ?? '') ?? Number.MAX_SAFE_INTEGER;
  const { results } = await db
    .prepare(`${MESSAGE_SELECT} WHERE m.conversation_id = ? AND m.id < ? ORDER BY m.id DESC LIMIT ?`)
    .bind(conversation.id, before, MESSAGES_PAGE + 1)
    .all();
  return c.json({ ...base, messages: await shown(results.slice(0, MESSAGES_PAGE).reverse()), removed: [], felt: [], hasMore: results.length > MESSAGES_PAGE });
});

// Writing is between friends only. The first message opens the conversation.
app.post('/api/messages/:userId', requireUser, async (c) => {
  const db = c.env.DB;
  const me = c.get('user').id;
  const person = await correspondent(c);
  if (!person) return c.json({ error: 'המשתמש לא נמצא' }, 404);
  if (!(await mayWrite(db, me, person.id))) return c.json({ error: 'אפשר לכתוב רק לחברים' }, 403);

  const input = await readJson(c);
  const body = typeof input.body === 'string' ? input.body.trim() : '';
  const image = input.image ?? null;
  if (body.length > MAX_MESSAGE || (!body && !image)) return c.json({ error: 'ההודעה ריקה או ארוכה מדי' }, 400);
  if (image !== null) {
    const owned = typeof image === 'string' && await db.prepare(UNUSED_IMAGE).bind(image, me).first();
    if (!owned) return c.json({ error: 'תמונה לא תקינה' }, 400);
  }

  const now = Date.now();
  const mine = me < person.id ? 'low_read' : 'high_read';
  const conversation = await db
    .prepare(`INSERT INTO conversations (low_id, high_id, created_at) VALUES (?, ?, ?)
      ON CONFLICT (low_id, high_id) DO UPDATE SET created_at = created_at RETURNING id`)
    .bind(Math.min(me, person.id), Math.max(me, person.id), now)
    .first();
  const row = await db
    .prepare('INSERT INTO messages (conversation_id, sender_id, body, created_at) VALUES (?, ?, ?, ?) RETURNING id')
    .bind(conversation.id, me, body || null, now)
    .first();
  // Whoever answers has seen what they answer.
  await db.batch([
    db.prepare(`UPDATE conversations SET ${mine} = MAX(${mine}, ?) WHERE id = ?`).bind(row.id, conversation.id),
    ...(image ? [db.prepare('UPDATE images SET message_id = ? WHERE id = ?').bind(row.id, image)] : []),
  ]);
  // Messages from one person take the place of each other on the device, so a conversation
  // does not pile up there.
  later(c, pushTo(c, person.id, 'messages', {
    title: c.get('user').name, body: body ? body.slice(0, 140) : 'תמונה', path: `/messages/${me}`, tag: `m${me}`,
  }, me));
  return c.json({ message: { id: row.id, mine: true, body: body || null, image, at: now, removed: false, reactions: [] } }, 201);
});

// Marks the conversation as seen, up to a message the reader's screen really showed. The mark
// never passes the newest message, so nothing written later can be skipped by it.
app.put('/api/messages/:userId/read', requireUser, async (c) => {
  const db = c.env.DB;
  const me = c.get('user').id;
  const other = parseId(c.req.param('userId'));
  const conversation = other && other !== me && (await conversationOf(db, me, other));
  if (!conversation) return c.json({ error: 'השיחה לא נמצאה' }, 404);

  const { upTo } = await readJson(c);
  const mine = conversation.low_id === me ? 'low_read' : 'high_read';
  await db
    .prepare(`UPDATE conversations SET ${mine} = MAX(${mine},
      MIN(?1, COALESCE((SELECT MAX(id) FROM messages WHERE conversation_id = ?2), 0))) WHERE id = ?2`)
    .bind(Number.isSafeInteger(upTo) && upTo > 0 ? upTo : Number.MAX_SAFE_INTEGER, conversation.id)
    .run();
  return c.json({ ok: true });
});

// Only the writer removes a message. Its text is erased and its picture is really deleted. A
// mark stays in its place, for both sides, so the conversation still reads in order.
app.delete('/api/messages/:userId/:id', requireUser, async (c) => {
  const db = c.env.DB;
  const id = parseId(c.req.param('id'));
  const removed = id && (await db
    .prepare('UPDATE messages SET body = NULL, removed_at = ? WHERE id = ? AND sender_id = ? AND removed_at IS NULL RETURNING id')
    .bind(Date.now(), id, c.get('user').id)
    .first());
  if (!removed) return c.json({ error: 'ההודעה לא נמצאה' }, 404);
  await db.prepare('DELETE FROM message_reactions WHERE message_id = ?').bind(id).run();

  const image = await db.prepare('SELECT id FROM images WHERE message_id = ?').bind(id).first();
  if (image) {
    await c.env.IMAGES.delete(image.id);
    await db.prepare('DELETE FROM images WHERE id = ?').bind(image.id).run();
  }
  return c.json({ ok: true });
});

// A feeling about a message of the conversation, from either side of it, also about their own.
// The other side finds it the next time their open conversation asks for news, and whoever wrote
// the message is pushed about it, once: choosing again rings again only after a day.
app.on(['PUT', 'DELETE'], '/api/messages/:userId/:id/reaction', requireUser, async (c) => {
  const db = c.env.DB;
  const user = c.get('user');
  const other = parseId(c.req.param('userId'));
  const id = parseId(c.req.param('id'));
  const conversation = other && other !== user.id && (await conversationOf(db, user.id, other));
  const message = conversation && id && (await db
    .prepare('SELECT id, sender_id, body FROM messages WHERE id = ? AND conversation_id = ? AND removed_at IS NULL').bind(id, conversation.id).first());
  if (!message) return c.json({ error: 'ההודעה לא נמצאה' }, 404);

  const now = Date.now();
  const touch = db.prepare('UPDATE messages SET felt_at = ? WHERE id = ?').bind(now, id);
  const clear = db.prepare('DELETE FROM message_reactions WHERE message_id = ? AND user_id = ?').bind(id, user.id);
  if (c.req.method === 'DELETE') await db.batch([clear, touch]);
  else {
    const kind = feelingKind((await readJson(c)).kind);
    if (!kind) return c.json({ error: 'אפשר לבחור רגש אחד, או אימוג׳י אחד' }, 400);
    await db.batch([clear, db.prepare('INSERT INTO message_reactions (message_id, user_id, kind, created_at) VALUES (?, ?, ?, ?)').bind(id, user.id, kind, now), touch]);
    const ring = message.sender_id !== user.id && user.name && (await db
      .prepare('UPDATE messages SET felt_pushed_at = ?1 WHERE id = ?2 AND IFNULL(felt_pushed_at, 0) < ?1 - ?3 RETURNING id')
      .bind(now, id, DAY_MS)
      .first());
    if (ring) {
      const text = message.body ? `על ההודעה שלך: ${message.body.slice(0, 100)}` : 'על ההודעה שלך';
      later(c, pushTo(c, message.sender_id, 'feelings', {
        title: user.name, body: `${FEELING_EMOJI[kind] ?? kind} ${text}`, path: `/messages/${user.id}`,
      }, user.id));
    }
  }
  return c.json({ reactions: (await messageReactions(db, [id], user)).get(id) });
});

app.get('/api/admin/overview', requireAdmin, async (c) => {
  const db = c.env.DB;
  const [counts, members] = await db.batch([
    db.prepare(`SELECT (SELECT COUNT(*) FROM users) AS users,
      (SELECT COUNT(*) FROM posts WHERE deleted_at IS NULL) AS posts,
      (SELECT COUNT(*) FROM comments WHERE removed_by IS NULL) AS comments`),
    // The members, newest first, with how each came in and whether they are blocked: this is
    // where the admin looks over who joined by themselves.
    db.prepare(`SELECT id, name, email, avatar_id AS avatar, created_at AS joinedAt, joined_how AS joinedHow, blocked_at AS blockedAt, bot
      FROM users ORDER BY id DESC`),
  ]);
  const { results: emailInvites } = await db
    .prepare(`SELECT email, name, MAX(created_at) AS createdAt, MAX(expires_at) AS expiresAt FROM login_tokens
      WHERE invited_by IS NOT NULL AND used_at IS NULL AND expires_at > ? AND email NOT LIKE ?
      GROUP BY email ORDER BY createdAt DESC`)
    .bind(Date.now(), `%${NO_MAILBOX}`)
    .all();
  const mailer = await db.prepare('SELECT address, contacts FROM mailers WHERE user_id = ?').bind(c.get('user').id).first();
  return c.json({
    usage: await imageUsage(c),
    ...counts.results[0],
    members: members.results.map((row) => ({ ...row, bot: !!row.bot, email: row.email.endsWith(NO_MAILBOX) ? null : row.email })),
    emailInvites,
    mailer: mailer && { address: mailer.address, contacts: !!mailer.contacts },
    defaultNote: DEFAULT_NOTE,
    openSignup: signupOpen(c.env),
    lettersToday: await arrivalsSince(db, 'letter', Date.now() - DAY_MS),
    lettersLimit: Number(c.env.LOGIN_LETTERS_PER_DAY ?? LOGIN_LETTERS_PER_DAY),
  });
});

// Shuts an account, or opens it again. A blocked member is logged out on every device and
// cannot come back, by link or with Google, until the admin lets them. What they wrote stays.
app.put('/api/admin/members/:id/blocked', requireAdmin, async (c) => {
  const id = parseId(c.req.param('id'));
  const { blocked } = await readJson(c);
  if (!id || typeof blocked !== 'boolean') return c.json({ error: 'בקשה לא תקינה' }, 400);
  if (id === c.get('user').id) return c.json({ error: 'אי אפשר לחסום את עצמך' }, 400);
  const db = c.env.DB;
  const member = await db.prepare('SELECT id FROM users WHERE id = ?').bind(id).first();
  if (!member) return c.json({ error: 'המשתמש לא נמצא' }, 404);
  const now = Date.now();
  await db.batch([
    db.prepare('UPDATE users SET blocked_at = ? WHERE id = ?').bind(blocked ? now : null, id),
    ...(blocked ? [db.prepare('DELETE FROM sessions WHERE user_id = ?').bind(id), db.prepare('DELETE FROM push_devices WHERE user_id = ?').bind(id)] : []),
  ]);
  await journal(c, 'block', blocked ? `member ${id} blocked` : `member ${id} unblocked`);
  return c.json({ ok: true, blockedAt: blocked ? now : null });
});

// The admin's own contacts, for completing an address while an invitation is typed. They are
// read from Google now, handed to the admin's browser, and stored nowhere.
app.get('/api/admin/contacts', requireAdmin, async (c) => {
  c.header('Cache-Control', 'private, no-store');
  const mailer = await c.env.DB.prepare('SELECT refresh_token, contacts FROM mailers WHERE user_id = ?').bind(c.get('user').id).first();
  if (!mailer?.contacts) return c.json({ contacts: null, problem: 'unconnected' });
  const { contacts = null, problem = null } = await googleContacts(c.env, mailer.refresh_token);
  return c.json({ contacts, problem });
});

// Stops the sending: the key is erased here, and Google is told to stop honouring it.
app.delete('/api/admin/mailer', requireAdmin, async (c) => {
  const row = await c.env.DB.prepare('DELETE FROM mailers WHERE user_id = ? RETURNING refresh_token').bind(c.get('user').id).first();
  if (row) {
    const token = await unseal(c.env.GOOGLE_CLIENT_SECRET, row.refresh_token).catch(() => null);
    if (token) {
      await fetch(c.env.GOOGLE_REVOKE_URL ?? 'https://oauth2.googleapis.com/revoke', { method: 'POST', body: new URLSearchParams({ token }) }).catch(() => null);
    }
  }
  return c.json({ ok: true });
});

// An invitation to an email address. The letter goes out from the admin's own Gmail if they
// connected it, and otherwise comes back for them to send by hand. The address stays on the
// account: it is how the member comes back with Google. Inviting the same address again
// replaces the link that was waiting.
app.post('/api/admin/email-invites', requireAdmin, async (c) => {
  const input = await readJson(c);
  const raw = input.email;
  const email = typeof raw === 'string' && raw.length <= 254 && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(raw.trim())
    ? normalizeGoogleEmail(raw) : null;
  if (!email || email.endsWith(NO_MAILBOX)) return c.json({ error: 'כתובת לא תקינה' }, 400);
  const name = input.name === undefined || input.name === '' ? null : cleanText(input.name, MAX_NAME);
  if (input.name && !name) return c.json({ error: 'השם ארוך מדי, עד 60 תווים' }, 400);
  const note = input.note === undefined || input.note === '' ? null : cleanText(input.note, MAX_NOTE);
  if (input.note && !note) return c.json({ error: `המכתב ארוך מדי, עד ${MAX_NOTE} תווים` }, 400);

  const db = c.env.DB;
  const member = await db.prepare('SELECT 1 FROM users WHERE email = ?').bind(email).first();
  if (member) return c.json({ error: 'הכתובת הזו כבר שייכת לחבר ברשת' }, 409);
  const token = randomToken();
  const now = Date.now();
  await db.batch([
    db.prepare('DELETE FROM login_tokens WHERE email = ? AND invited_by IS NOT NULL AND used_at IS NULL').bind(email),
    db.prepare('INSERT INTO login_tokens (token_hash, email, created_at, expires_at, invited_by, name) VALUES (?, ?, ?, ?, ?, ?)')
      .bind(await sha256(token), email, now, now + EMAIL_INVITE_MS, c.get('user').id, name),
  ]);
  const site = new URL(c.req.url).origin;
  const expiresAt = now + EMAIL_INVITE_MS;
  const letter = inviteLetter({ name, sender: c.get('user').name, note, link: `${site}/login#token=${token}`, site, expiresAt });

  // The letter is addressed as the admin typed it. Gmail ignores the dots, but people do not.
  const mailer = input.send === false ? null : await db.prepare('SELECT refresh_token FROM mailers WHERE user_id = ?').bind(c.get('user').id).first();
  const outcome = mailer ? await sendFromGmail(c.env, mailer.refresh_token, { to: raw.trim(), ...letter }) : null;
  if (outcome === 'expired') await db.prepare('DELETE FROM mailers WHERE user_id = ?').bind(c.get('user').id).run();
  return c.json({ email, name, link: `${site}/login#token=${token}`, expiresAt, subject: letter.subject, text: letter.text, sent: outcome === 'sent', sendProblem: outcome === 'sent' ? null : outcome }, 201);
});

app.delete('/api/admin/email-invites/:email', requireAdmin, async (c) => {
  await c.env.DB
    .prepare('DELETE FROM login_tokens WHERE email = ? AND invited_by IS NOT NULL AND used_at IS NULL')
    .bind(c.req.param('email'))
    .run();
  return c.json({ ok: true });
});

// Without a mail service, the admin hands out login links: a new member, or a new link for
// someone who lost their session. The link works once. Members get an address nobody can mail.
app.post('/api/admin/invites', requireAdmin, async (c) => {
  const { userId } = await readJson(c);
  let email = `member-${randomToken().slice(0, 16).toLowerCase()}${NO_MAILBOX}`;
  let invitedBy = c.get('user').id;
  if (userId !== undefined) {
    const user = await c.env.DB.prepare('SELECT email FROM users WHERE id = ?').bind(userId).first();
    if (!user) return c.json({ error: 'המשתמש לא נמצא' }, 404);
    email = user.email;
    invitedBy = null;
  }
  const token = randomToken();
  const now = Date.now();
  await c.env.DB
    .prepare('INSERT INTO login_tokens (token_hash, email, created_at, expires_at, invited_by) VALUES (?, ?, ?, ?, ?)')
    .bind(await sha256(token), email, now, now + INVITE_MS, invitedBy)
    .run();
  return c.json({ link: `${new URL(c.req.url).origin}/login#token=${token}` }, 201);
});

app.notFound((c) => c.json({ error: 'לא נמצא' }, 404));

export default app;
