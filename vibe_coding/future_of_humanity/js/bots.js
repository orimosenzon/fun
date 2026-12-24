// שחקנים אוטומטיים: היריבים במשחק, ואסטרטגיות לבדיקת איזון.
import { COMPANIES, REGIONS } from './data.js';
import { act, RID, teamCount, teamCap, hireCost, power, built, income, councilReady, COUNCIL, choose, EVENTS } from './sim.js';

const bestRegion = s => RID.filter(r => !s.regions[r].laws.ban).map(r => { const p = power(s, r), w = s.regions[r].buildings.filter(b => b.left > 0 && b.type === 'datacenter').length; return [r, (p.supply - p.demand - w) / REGIONS[r].cost]; }).sort((a, b) => b[1] - a[1])[0]?.[0];
export function grow(s, id, mix, reserve = 4, robots = false) {
  const c = s.companies[id], n = teamCount(c), pend = RID.some(r => s.regions[r].buildings.some(b => b.owner === id && b.left > 0));
  if (c.money > hireCost(c) + reserve && n < teamCap(s, id)) act.hire(s, id, Object.keys(mix).sort((a, b) => (mix[b] * (n + 1) - c.teams[b]) - (mix[a] * (n + 1) - c.teams[a]))[0]);
  else if (!pend && c.money > 15 + reserve) {
    const cheap = [...RID].sort((a, b) => REGIONS[a].cost - REGIONS[b].cost)[0], r = bestRegion(s);
    if (n >= teamCap(s, id) && built(s, id, 'campus') < built(s, id, 'datacenter')) act.build(s, id, cheap, 'campus');
    else if (robots && c.age === 2 && built(s, id, 'robotfab') < 2 && r) act.build(s, id, r, 'robotfab'); else if (robots && c.age === 2 && built(s, id, 'dronefab') < 1 && r) act.build(s, id, r, 'dronefab');
    else if (r) { const p = power(s, r); act.build(s, id, r, p.supply - p.demand < 1 ? 'plant' : 'datacenter'); }
  }
  if (c.money < 9 && c.invest < 5) act.raise(s, id);
  act.advance(s, id);
}
export function rebalance(s, id, mix) {
  const c = s.companies[id], n = teamCount(c), d = Object.keys(c.teams).map(k => [k, c.teams[k] - (mix[k] || 0) * n]).sort((a, b) => b[1] - a[1]);
  if (d[0][1] > .7 && d.at(-1)[1] < -.5) act.move(s, id, d[0][0], d.at(-1)[0]);
}
// היריבים מחליטים פעם בחודש, לפי הפרופיל בקובץ הנתונים
export function rivalAI(s, id, dt) {
  if (Math.floor(s.t) === Math.floor(s.t - dt)) return;
  const p = COMPANIES[id], c = s.companies[id], safe = p.safety + c.tilt + (s.t - (c.lastIncident ?? -99) < 10 ? .08 : 0) + (s.council ? .14 : 0), prod = c.money < 10 ? .5 : .32, ben = id === 'google' ? .08 : 0;
  const mix = { safety: safe, product: prod, benefit: ben, capability: Math.max(.1, 1 - safe - prod - ben) };
  rebalance(s, id, mix); grow(s, id, mix, 5, true);
  if (c.age) c.agents = Math.min(3, Math.max(1, Math.round(p.automate * (1 + s.t / 60) * 1.5) - (s.panic > 55 ? 1 : 0)));
  // עמדה זהה לכולם: מי שיש לו מפעל רחפנים מוכר לצבאות כשהמתח גבוה, עד שיש כלל בינלאומי
  if (built(s, id, 'dronefab')) c.arms = s.tension > 22 && s.council < 2;
  if (Math.floor(s.t) % 4 === 0) for (const r of RID) for (const l in p.push) if (!s.regions[r].laws[l]) s.regions[r].bills[l] = Math.max(0, s.regions[r].bills[l] + p.push[l] * 1.4 * (REGIONS[r].disp[l] + .1));
}

const pick = (s, prefs) => { const c = s.companies[s.player], o = EVENTS[s.queue[0].id].options; for (const i of [...prefs, 0, 1, 2]) if (o[i] && !(o[i].cost && c.money < o[i].cost)) return choose(s, i); };
const monthly = f => (s, dt) => { if (Math.floor(s.t) !== Math.floor(s.t - dt)) f(s, s.player, s.companies[s.player]); };
function lobby(s, id, laws, reserve = 6) {
  const c = s.companies[id]; if (c.money < 5 + reserve) return; const a = [];
  for (const r of RID) for (const l of laws) if (!s.regions[r].laws[l]) a.push([r, l, REGIONS[r].disp[l] + s.regions[r].bills[l] / 100]);
  a.sort((x, y) => y[2] - x[2]); if (a[0]) act.push(s, id, a[0][0], a[0][1]);
}
const simple = (m, x = () => { }, rob = false) => monthly((s, id, c) => { rebalance(s, id, m); grow(s, id, m, 4, rob); x(s, id, c); });
const wise = (skill = 1) => monthly((s, id, c) => {
  const m = { product: .4, capability: .24, safety: .24, benefit: s.t > 14 ? .12 : 0 }; rebalance(s, id, m); c.open = true;
  if (Math.floor(s.t) % (skill === 1 ? 1 : 2) === 0) lobby(s, id, s.council === 0 ? ['transparency', 'reporting'] : ['humanloop', ...(s.t > 40 ? ['ubi'] : [])]);
  if (councilReady(s) && c.money > COUNCIL[s.council].cost) act.council(s, id);
  if (c.age) c.agents = 1; if (s.cult > 34 && c.money > 18) act.investigate(s, id);
  if (s.t > 34 && c.money > 20 && Math.floor(s.t) % 4 === 0) act.build(s, id, [...RID].sort((a, b) => s.regions[a].jobs - REGIONS[a].weight * 20 + built(s, id, 'retrain', a) * 9 - s.regions[b].jobs + REGIONS[b].weight * 20 - built(s, id, 'retrain', b) * 9)[0], 'retrain');
  grow(s, id, m, councilReady(s) ? COUNCIL[s.council].cost : 9);
});
export const STRATEGIES = {
  guru: { name: 'מנביא רווחים', play: simple({ product: .5, capability: .2, safety: .3 }, (s, id, c) => { if (c.age) { c.agents = 1; c.companion = true; } }), event: s => pick(s, [1, 2]) },
  arms: { name: 'סוחר נשק', play: monthly((s, id, c) => { const m = { product: .42, capability: .3, safety: .28 }; rebalance(s, id, m); grow(s, id, m, 4); if (c.age === 2 && c.money > 16) for (let i = 0; i < 2; i++) act.build(s, id, 'china', 'dronefab'); if (built(s, id, 'dronefab')) c.arms = true; }), event: s => pick(s, [1]) },
  robots: { name: 'רובוטים בכל מקום', play: monthly((s, id, c) => { const m = { product: .45, capability: .27, safety: .28 }; rebalance(s, id, m); if (c.age === 2 && c.money > 28) act.build(s, id, RID[Math.floor(s.t) % 6], 'robotfab'); grow(s, id, m, 4); if (c.age) c.agents = 3; }), event: s => pick(s, [2, 1]) },
  racer: { name: 'רץ קדימה', play: simple({ product: .35, capability: .6, safety: .05 }, (s, id, c) => { if (c.age) { c.agents = 3; c.companion = true; } if (built(s, id, 'dronefab')) c.arms = true; }, true), event: s => pick(s, [1, 2]) },
  banner: { name: 'אוסר הכול', play: monthly((s, id) => { const m = { product: .5, capability: .15, safety: .35 }; rebalance(s, id, m); grow(s, id, m, 14); lobby(s, id, ['ban']); }), event: s => pick(s, [0]) },
  loner: { name: 'בטיחות אצלי, בלי פוליטיקה', play: simple({ product: .35, capability: .3, safety: .35 }, (s, id, c) => { if (c.age) c.agents = 1; }), event: s => pick(s, [0]) },
  random: { name: 'אקראי', play: monthly((s, id, c) => { const m = { product: .4, capability: .3, safety: .2, benefit: .1 }; grow(s, id, m, 4, true); if (c.age) c.agents = Math.floor(s.t * 7 % 4); if (s.t % 3 < 1) lobby(s, id, ['bureaucracy', 'ubi', 'transparency']); }), event: s => pick(s, [Math.floor(s.t * 13) % 3]) },
  half: { name: 'רגולציה חכמה, בעצלתיים', play: wise(.9), event: s => pick(s, [1, 0]) },
  wise: { name: 'רגולציה חכמה', play: wise(1), event: s => pick(s, s.queue[0].id === 'goal' ? [3] : [0]) },
};
