// בדיקות איזון: node tools/test_core.mjs [משחקים]
import { newGame, step, CID, RID, coverage, lawCount } from '../js/sim.js';
import { rivalAI, STRATEGIES } from '../js/bots.js';
import { ENDINGS } from '../js/data.js';
const N = +(process.argv[2] || 60), res = {};
export function play(strat, player, seed) {
  const s = newGame(player, seed), S = STRATEGIES[strat];
  let guard = 0;
  while (!s.ended && guard++ < 3000) { step(s, .1, rivalAI); S.play(s, .1); while (s.queue.length && !s.ended) S.event(s); }
  for (const c of CID) for (const k of ['money', 'cap', 'safe', 'trust']) if (!Number.isFinite(s.companies[c][k])) throw Error(`${strat} ${k} NaN`);
  return s;
}
for (const st in STRATEGIES) {
  const e = {}; let good = 0, t = 0, treaty = 0, tr = 0, best = 0;
  for (const p of CID) for (let i = 0; i < N; i++) { const s = play(st, p, i * 977 + 5); e[s.ended.id] = (e[s.ended.id] || 0) + 1; good += ENDINGS[s.ended.id].good > 0; best += s.ended.id === 'prosperity'; t += s.ended.t; treaty += s.council>0; tr += lawCount(s, 'transparency'); }
  const n = N * CID.length; res[st] = good / n;
  console.log(st.padEnd(8), 'טוב', (good / n * 100).toFixed(0) + '%', 'שגשוג', (best / n * 100).toFixed(0) + '%', 'חודשים', (t / n).toFixed(0), 'אמנה', (treaty / n * 100).toFixed(0) + '%', 'שקיפות', (tr / n).toFixed(1), JSON.stringify(e));
}
const ok = (c, m) => { console.log(c ? '✓' : '✗', m); if (!c) process.exitCode = 1; };
ok(res.racer < .15, 'ריצה קדימה כמעט תמיד נגמרת רע');
ok(res.banner < .3, 'איסור גורף נכשל בדרך כלל');
ok(res.loner < .4, 'בטיחות רק אצלי לא מספיקה');
ok(res.wise > .6 && res.wise < .97, 'רגולציה חכמה היא הדרך הטובה, בלי הבטחה');
ok(res.wise > Math.max(res.racer, res.banner, res.loner, res.random) + .25, 'והיא עדיפה בבירור');
