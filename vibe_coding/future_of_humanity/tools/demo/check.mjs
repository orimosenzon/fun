// בודק שהמשחק שבסרטון באמת מתנהל כמו שהקריינות מספרת: node tools/demo/check.mjs [זרעים...]
import * as S from '../../js/sim.js';
import { good, bad, idle, step, COMPANY as id, SEED } from './plan.js';
const seeds = process.argv.length > 2 ? process.argv.slice(2).map(Number) : [SEED], keep = ['good', 'cyber', 'goal', 'govern']; let fail = 0;
for (const seed of seeds) {
  let s = S.newGame(id, seed), n = 0; const c = s.companies[id], L = [];
  const ok = [S.act.hire(s, id, 'safety'), S.act.move(s, id, 'product', 'benefit'), S.act.build(s, id, 'eu', 'plant')].every(Boolean);
  while (!s.regions.eu.laws.transparency && n < 9) { if (S.act.push(s, id, 'eu', 'transparency')) n++; if (!s.regions.eu.laws.transparency) for (let i = 0; i < 11; i++) step(s, idle); }
  while (!s.ended) {
    step(s, good, keep); if ([0, 2].includes(s.council) && S.councilReady(s) && c.money > S.COUNCIL[s.council].cost) { S.act.council(s, id); L.push('אמנה' + s.council + '@' + s.t.toFixed(0)); }
    while (s.queue.length) { const q = s.queue[0], o = S.EVENTS[q.id].options; if (keep.includes(q.id)) L.push(q.id + (q.g ? `:${q.g}:${q.by}` : '') + '@' + s.t.toFixed(0)); S.choose(s, q.id === 'goal' ? 3 : [0, 1, 2].find(i => o[i] && !(o[i].cost && c.money < o[i].cost)) ?? 0); }
  }
  const e = s.ended.id, r = S.newGame(id, seed); while (!r.ended) step(r, bad);
  const all = ok && e === 'prosperity' && r.ended.id === 'beloved' && L.some(x => x.startsWith('good:medicine:' + id)) && ['cyber', 'goal', 'govern'].every(k => L.some(x => x.startsWith(k + '@'))); fail += !all;
  console.log(all ? '✓' : '✗', seed, 'חוק אחרי', n, 'לחיצות', L.join(' '), '=>', e, s.t.toFixed(0), '| רץ קדימה:', r.ended.id, r.ended.t.toFixed(0));
}
process.exit(fail ? 1 : 0);
