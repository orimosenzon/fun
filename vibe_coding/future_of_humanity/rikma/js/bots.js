// שחקנים אוטומטיים: העמים היריבים, והאסטרטגיות שבודקות אם האמירה של המשחק עובדת.
import { STRANDS, PEOPLES, DISCOVERIES, BUILDINGS, LAWS, ERAS } from './data.js';
import { act, own, all, towns, alive, rand, weave, force, price, townPrice, maxTowns, popCap, findSpot, canPlace, advanceBlock, armyCap, shareUnits, choose, lawShare, territory, discCost } from './sim.js';
import { EVENTS } from './events.js';
const SMART = ['transparency', 'reporting', 'audit', 'humanloop', 'ubi'];
export const POLICY = {
  weaver: { aggr: 0, army: 1, laws: ['ledger', 'net', ...SMART], share: [3, 5, 2], inst: 2, robots: 2, maker: 3, treaty: true, propose: true, pick: 'wise', dc: 3 },
  partial: { aggr: 0, army: 1, laws: ['net', 'transparency', 'ubi'], share: [4, 4, 2], inst: 1, robots: 2, maker: 2, treaty: false, propose: false, pick: 'wise', dc: 3 },
  racer: { aggr: .2, army: 1, laws: ['lobby'], share: [9, 0, 1], inst: 0, robots: 4, maker: 0, companion: true, pick: 'greedy', dc: 4 },
  banner: { aggr: 0, army: 1, laws: ['ban', 'redtape', 'censor'], share: [3, 5, 2], inst: 0, robots: 0, maker: 1, pick: 'last', dc: 1 },
  conqueror: { aggr: 1, army: 2.4, laws: ['draft', 'lobby'], share: [7, 2, 1], inst: 0, robots: 3, maker: 1, drones: true, pick: 'greedy', dc: 3 },
  homesafe: { aggr: 0, army: 1, laws: ['ledger', 'net'], share: [2, 7, 1], inst: 2, robots: 1, maker: 2, pick: 'wise', dc: 2 },
};
const NEED = { bread: ['field', 'market'], community: ['square', 'house', 'clinic', 'maker'], knowledge: ['school'], trust: ['council', 'news'], shield: ['tower', 'camp'] };
export function run(s, i, P) {
  const n = s.nations[i], tw = towns(s, i), W = weave(n), era = n.era; if (!tw.length) return;
  const busy = s.buildings.filter(b => b.owner === i && b.left > 0).length, cnt = t => all(s, i, t), free = n.adults - n.jobs, reserve = n.starve && s.t - n.starve < 20 ? 0 : advanceBlock(s, i).toString().includes('חומרים') ? ERAS[era]?.mat * .5 || 0 : 0;
  const put = type => { const B = BUILDINGS[type]; if (B.era > era || B.one && cnt(type) || n.res.mat - reserve < price(s, i, type)) return false; const t = tw[Math.floor(rand(s) * tw.length)], q = findSpot(s, i, type, t.x, t.z, 9 + era); return q && !act.build(s, i, type, ...q); };
  const settle = tw.length < maxTowns(n) && n.pop > 15 * tw.length && W.min > 36, save = settle && s.t % 90 < 55;
  if (busy < 2 + era * .5 && !save) {
    const w = [], add = (t, v) => v > 0 && BUILDINGS[t].era <= era && w.push([v, t]), rf = n.rate.food || 0;
    add('house', n.pop < 18 + tw.length * (7 + era * 2.2) ? 6 - (popCap(s, i) - n.pop) : 0); add('field', rf < .5 && n.res.food < 150 + n.pop * 4 ? 5 - rf * 2 - Math.max(0, n.res.food - 200) * .02 - (free < -8 ? 3 : 0) : 0); const slack = free > -7; add('yard', slack ? (tw.length * .9 + 1 + era * .25 - cnt('yard')) * 2 : 0); add('school', slack || cnt('school') < era ? (n.pop / 12 + era * .3 - cnt('school')) * 2.6 : 0); add('square', (n.pop / 17 - cnt('square')) * 2.6); add('camp', (P.army > 1 ? 2 : 1) - cnt('camp') + 1.2); add('tower', (tw.length * 1.2 - cnt('tower')) * 1.5); add('market', (1 + tw.length * .4 - cnt('market')) * 1.7); add('council', 5 - cnt('council') * 9); add('news', (1.4 - cnt('news')) * 2.5); add('clinic', (n.pop / 38 + .4 - cnt('clinic')) * 2.4);
    if (era >= 4) { const e = n.energy || { need: 0, sup: 0 }; add('power', cnt('power') ? e.need + 1.5 - e.sup : 4); add('factory', (1 + era * .3 - cnt('factory')) * 2 * (n.strand.community > 38 && slack ? 1 : 0)); }
    if (era > 5) { const g = n.unemp > 16; add('lab', (P.dc > 2 ? 2 : 1) - cnt('lab') + 5 * !cnt('lab')); add('datacenter', (P.dc - cnt('datacenter')) * 2.3); add('institute', (P.inst - cnt('institute')) * 3.4); add('robots', (P.robots - cnt('robots')) * 1.6 * (P.maker > 1 && g ? .3 : 1)); add('maker', (P.maker - cnt('maker')) * (g ? 3.5 : 1)); }
    if (W.eff[STRANDS.indexOf(W.weak)] < 44) for (const t of NEED[W.weak]) if (BUILDINGS[t].era <= era && !(BUILDINGS[t].one && cnt(t)) && cnt(t) < tw.length * 3 + 2) w.push([3.4 - cnt(t) * .15, t]);
    w.sort((a, b) => b[0] - a[0]); for (const [, t] of w.slice(0, 2)) if (put(t)) break;
  }
  if (tw.length < maxTowns(n) && n.res.mat > townPrice(s, i) && settle) { let best = null, bv = -1e9; for (let k = 0; k < 40; k++) { const o = tw[Math.floor(rand(s) * tw.length)], a = rand(s) * 6.283, r = 15 + rand(s) * 11, x = o.x + Math.cos(a) * r | 0, z = o.z + Math.sin(a) * r | 0; if (canPlace(s, i, 'town', x, z)) continue; const v = -Math.hypot(x - 48, z - 48) * .3 - Math.hypot(x - tw[0].x, z - tw[0].z) * .6 + rand(s) * 6; if (v > bv) { bv = v; best = [x, z]; } } if (best) act.town(s, i, ...best); }
  // תגליות לפי החוט החלש, ואז מעבר עידן
  const open = Object.keys(DISCOVERIES).filter(d => !n.disc[d] && DISCOVERIES[d].era <= era), val = d => (DISCOVERIES[d].era === era ? 40 : 0) + (DISCOVERIES[d].fx[W.weak] || 0) * 2 + (DISCOVERIES[d].fx.know || 0) * 30 + (d === 'interp' && P.share[1] > 3 ? 40 : 0) + (d === 'verify' && P.treaty ? 45 : 0) - DISCOVERIES[d].cost * .05;
  const cur = Object.keys(n.disc).filter(d => DISCOVERIES[d].era === era).length; open.sort((a, b) => val(b) - val(a)); if (open[0] && (cur < 3 || era > 5 || n.res.know > (ERAS[era]?.know || 0) + 80)) act.discover(s, i, open[0]);
  if (era <= 5) act.advance(s, i);
  if (own(s, i, 'council')) for (const l of P.laws) if (!n.laws[l] && LAWS[l].era <= era && (cur >= 3 || LAWS[l].era === 6 || n.res.know > 200) && !act.law(s, i, l)) break;
  army(s, i, P, W, tw); if (era > 1) for (const o of alive(s)) if (o.id !== i) { const k = n.dip[o.id]; if (k === 'peace' && P.aggr < .9) act.dip(s, i, o.id, 'trade'); if (k === 'trade' && P.aggr < .5) act.dip(s, i, o.id, 'pact'); }
  if (P.treaty && n.res.mat > 420 && rand(s) < .3) { const o = alive(s).filter(q => q.id !== i).sort((a, b) => n.rel[a.id] - n.rel[b.id])[0]; if (o && n.rel[o.id] < 74) act.gift(s, i, o.id); }
  if (n.ai) { const A = n.ai, S = P.share, gap = A.cap - A.safe; A.share = { cap: S[0], safe: S[1], good: S[2] }; if (P.pick === 'wise' && gap > 15) A.share = { cap: 1, safe: 8, good: 1 }; if (P.companion && !A.companion) act.companion(s, i, true); if (P.propose) for (const o of alive(s)) if (o.id !== i) for (const l of SMART) if (n.laws[l] && !o.laws[l] && !act.propose(s, i, o.id, l)) break; if (P.treaty) act.treaty(s, i); if (P.pick === 'wise' && s.cult > 32 && n.res.know > 180) act.investigate(s, i); }
}
function army(s, i, P, W, tw) {
  const n = s.nations[i], mine = s.units.filter(u => u.owner === i), war = alive(s).filter(o => n.dip[o.id] === 'war'), foes = s.units.filter(u => u.owner !== i && (u.owner === -1 || n.dip[u.owner] === 'war'));
  const want = Math.min(armyCap(s, i), (tw.length * 1.6 + n.era * .5) * P.army * (war.length ? 1.7 : 1) + (W.weak === 'shield' ? 2 : 0));
  if (mine.length < want && n.res.food > 60) { const r = rand(s), c = P.drones && n.era > 5 && r < .6 || !P.treaty && n.era > 5 && r < .22 ? 'drone' : n.era >= 3 && (war.length || P.aggr > .5) && r < .25 ? 'siege' : r < .5 ? 'line' : r < .8 ? 'range' : 'fast'; act.train(s, i, c); }
  const threat = foes.find(u => tw.some(t => Math.hypot(u.x - t.x, u.z - t.z) < 13));
  if (threat) { const g = mine.filter(u => !u.foe || Math.hypot(u.x - threat.x, u.z - threat.z) < 40); act.order(s, i, g.map(u => u.id), threat.x, threat.z, 1); return; }
  if (war.length) { const o = war.sort((a, b) => force(s, a.id) - force(s, b.id))[0], my = force(s, i), his = force(s, o.id); if (my < his * .55 || W.R < 36) { act.dip(s, i, o.id, 'peace'); home(s, i, mine, tw); return; } if (my > his * .9 && mine.length > 4) { const h = tw[0], t = towns(s, o.id).sort((a, b) => Math.hypot(a.x - h.x, a.z - h.z) - Math.hypot(b.x - h.x, b.z - h.z))[0]; if (t && (s.n % 48 === 0 || mine.some(u => !u.goal))) act.order(s, i, mine.filter(u => !u.goal || Math.hypot(u.goal.x - t.x, u.goal.z - t.z) > 6).map(u => u.id), t.x, t.z, 1); } else home(s, i, mine, tw); return; }
  home(s, i, mine, tw);
  // מי שתוקפים אותו הוא מי שהרקמה שלו חלשה, ולא רק מי שהצבא שלו קטן
  if (s.t > 300 && P.aggr && rand(s) < .012 * P.aggr) { const o = alive(s).filter(q => q.id !== i && n.dip[q.id] !== 'pact').sort((a, b) => force(s, a.id) + weave(a).R * .05 + n.rel[a.id] * .03 - force(s, b.id) - weave(b).R * .05 - n.rel[b.id] * .03)[0]; if (o && force(s, i) > force(s, o.id) * 1.35 && n.rel[o.id] < 66) act.dip(s, i, o.id, 'war'); }
}
function home(s, i, mine, tw) { for (const u of mine) if (!u.goal && !tw.some(t => Math.hypot(u.x - t.x, u.z - t.z) < 10)) { const t = tw[u.id % tw.length]; act.order(s, i, [u.id], t.x + 4 - u.id % 5, t.z + 5); } }
export const rival = (s, i) => { const p = PEOPLES[s.nations[i].p], o = p.open; run(s, i, { aggr: p.aggression, army: .9 + p.aggression * .7, laws: o > .6 ? ['ledger', 'net', 'transparency'] : p.aggression > .6 ? ['draft', 'lobby'] : ['net', 'reporting'], share: o > .6 ? [5, 3, 2] : p.aggression > .6 ? [7, 2, 1] : [6, 3, 1], inst: o > .6 ? 1 : 0, robots: 2, maker: 1, treaty: false, pick: '', dc: 2 }); };
export const player = name => (s, i) => { const P = POLICY[name], n = s.nations[i]; while (s.queue.length) { const e = EVENTS[s.queue[0].id], can = o => Object.entries(o.cost || {}).every(([k, v]) => n.res[k] >= v); let k = s.queue[0].id === 'goal' ? (P.pick === 'wise' ? 3 : 0) : P.pick === 'wise' ? e.options.findIndex(can) : P.pick === 'greedy' ? Math.max(0, e.options.findLastIndex(o => !o.cost)) : e.options.findLastIndex(can); if (choose(s, Math.max(0, k))) choose(s, e.options.findIndex(can)); if (s.queue.length > 12) break; } run(s, i, P); };
// קפיצה לעידן הבינה: כל העמים משחקים לבד בשקט, ואז השחקן מקבל את ההגה
export const calm = (s, i) => run(s, i, { ...POLICY.weaver, laws: ['ledger', 'net'], treaty: false, propose: false });
