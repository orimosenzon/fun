// השחקן של סרטון ההדגמה: מהלך משחק אחד, חוקי וקבוע מראש. רץ בדפדפן בזמן הצילום, וב-node לבדיקה.
import * as S from '../../js/sim.js';
import { REGIONS } from '../../js/data.js';
import { grow, rebalance, STRATEGIES, rivalAI } from '../../js/bots.js';
const { act, RID } = S, month = (s, dt) => Math.floor(s.t) !== Math.floor(s.t - dt);
export const COMPANY = 'mistral', SEED = 38;
function lobby(s, id, laws, reserve) {
  const c = s.companies[id]; if (c.money < 4 + reserve) return; const a = [];
  for (const r of RID) for (const l of laws) if (!s.regions[r].laws[l]) a.push([r, l, REGIONS[r].disp[l] + s.regions[r].bills[l] / 100]);
  a.sort((x, y) => y[2] - x[2]); if (a[0]) act.push(s, id, a[0][0], a[0][1]);
}
export function good(s, dt) {
  if (!month(s, dt)) return; const id = s.player, c = s.companies[id], m = { product: .4, capability: .3, safety: .2, benefit: .1 };
  // על מה חוסכים עכשיו: אמנה שמוכנה לחתימה, או המעבר לעידן הסוכנים
  const ready = S.councilReady(s), save = ready ? S.COUNCIL[s.council].cost + 1 : !c.age && c.cap > 28 ? 26 : 0;
  rebalance(s, id, m); c.open = true; lobby(s, id, s.council === 0 ? ['transparency', 'reporting'] : ['humanloop', ...(s.t > 40 ? ['ubi'] : [])], c.age || !save ? 6 : save);
  if (c.age) c.agents = 1; if (s.cult > 34 && c.money > 18) act.investigate(s, id);
  if (s.t > 34 && c.money > 20 + save && Math.floor(s.t) % 4 === 0) act.build(s, id, [...RID].sort((a, b) => s.regions[a].jobs - s.regions[b].jobs)[0], 'retrain');
  grow(s, id, m, save || 7);
}
export const idle = () => { }; // רק הזמן עובר
export const bad = (s, dt) => STRATEGIES.racer.play(s, dt);
// צעד אחד. אמנה ואירועים שמופיעים בסרטון נשארים לבמאי, והשאר נענים כאן
export function step(s, play, keep = []) {
  S.step(s, .1, rivalAI); if (s.ended) return; play(s, .1);
  if (play === good && s.council === 1 && S.councilReady(s)) act.council(s, s.player); // את הראשונה והשלישית הבמאי חותם בלחיצה
  while (s.queue.length && !s.ended && !keep.includes(s.queue[0].id)) {
    const id = s.queue[0].id, o = S.EVENTS[id].options, c = s.companies[s.player], order = play === bad ? [1, 0, 2] : id === 'goal' ? [3] : [0, 1, 2];
    S.choose(s, order.find(i => o[i] && !(o[i].cost && c.money < o[i].cost)) ?? 0);
  }
}
