/* What people report to the initiative (31/12/2026).
 *
 * Google Play asks an app that shows what its users send for a way, inside the
 * app, to report it. The same form takes the other two things a person may
 * need to write about: a request to delete what they sent, and a question about
 * privacy. Nobody has to sign in or leave an address.
 *
 *   POST /report           anybody. {kind, text, contact, item, name}
 *   GET  /reports          an editor. The open ones, newest first
 *   POST /reports/<id>     an editor. Marks it handled, and forgets the contact
 *
 * They live in D1 and not in the data repo, because that repo is public and a
 * report is often about something that should stop being public.
 */

const KINDS = ['offensive', 'privacy', 'wrong', 'delete', 'other'];
const REPORT_MAX = 10;                   // per window, per IP

const clean = (v, max) => String(v == null ? '' : v).trim().slice(0, max);

export async function routeReports(request, env, url, ip, { json, overRate, isEditor }) {
  const p = url.pathname;
  if (p !== '/report' && p !== '/reports' && !p.startsWith('/reports/')) return null;
  if (!env.DB) return json({ error: 'הדיווח עוד לא מוגדר בשרת.' }, 503);

  if (p === '/report' && request.method === 'POST') {
    if (await overRate(env, 'r', ip, REPORT_MAX)) {
      return json({ error: 'יותר מדי דיווחים בזמן קצר. נסה בעוד כמה דקות.' }, 429);
    }
    const raw = await request.text();
    let b = null;
    if (raw.length <= 12000) { try { b = JSON.parse(raw); } catch (err) { /* answered below */ } }
    if (!b || !KINDS.includes(b.kind)) return json({ error: 'הדיווח לא תקין.' }, 400);
    const text = clean(b.text, 1000);
    const item = clean(b.item, 80);
    if (!text && !item) return json({ error: 'צריך לכתוב במה מדובר.' }, 400);
    await env.DB.prepare(
      'INSERT INTO reports (id, at, kind, text, contact, item, name) VALUES (?, ?, ?, ?, ?, ?, ?)')
      .bind(crypto.randomUUID(), new Date().toISOString(), b.kind, text,
        clean(b.contact, 120) || null, item || null, clean(b.name, 120) || null).run();
    return json({ ok: true });
  }

  if (!(await isEditor(env, request, ip))) return json({ error: 'צריך מצב עריכה.' }, 403);

  if (p === '/reports' && request.method === 'GET') {
    const { results } = await env.DB.prepare(
      'SELECT id, at, kind, text, contact, item, name FROM reports WHERE done IS NULL ORDER BY at DESC LIMIT 100').all();
    return json({ reports: results });
  }

  const m = /^\/reports\/([0-9a-f-]{36})$/.exec(p);
  if (m && request.method === 'POST') {
    const res = await env.DB.prepare('UPDATE reports SET done = ?, contact = NULL WHERE id = ? AND done IS NULL')
      .bind(new Date().toISOString(), m[1]).run();
    return json({ ok: res.meta.changes > 0 });
  }
  return json({ error: 'not found' }, 404);
}
