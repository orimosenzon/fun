// מנוע הסימולציה. טהור: בלי DOM, בלי שעון, בלי Math.random.
import { COMPANIES, REGIONS, LAWS, BUILDINGS, AGES, TEAMS, GOODS, GOALS } from './data.js';

export const RID = Object.keys(REGIONS), LID = Object.keys(LAWS), CID = Object.keys(COMPANIES), TID = Object.keys(TEAMS);
export const START_YEAR = 2027, END_MONTH = 120, AGE_CAP = [0, 30, 50], AGE_COST = [0, 25, 45], FINAL_CAP = 100, SAFE_GAP = 40, GOOD_STEP = 26;
export const clamp = (x, a = 0, b = 100) => Math.max(a, Math.min(b, x));

export function rand(s) { // mulberry32
  s.rng = (s.rng + 0x6D2B79F5) | 0;
  let t = Math.imul(s.rng ^ (s.rng >>> 15), 1 | s.rng);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

export function newGame(player = 'openai', seed = 1) {
  const s = {
    v: 2, rng: seed | 0, t: 0, player, ended: null, panic: 4, council: 0, councilAt: null, cage: false,
    cult: 0, cultSeen: 0, exposed: 0, shadow: 0, badJobs: 0, tension: 8, tensionSeen: 0, mis: 0, misSeen: 0, chip: 0, benefit: 0, goods: [],
    companies: {}, regions: {}, queue: [], news: [], history: [], turning: [], flags: {}, nextId: 1,
  };
  for (const id of CID) s.companies[id] = {
    id, money: id === 'meta' ? 46 : 34, invest: 0, trust: 58, cap: 12, safe: 6, age: 0,
    teams: { product: 3, capability: 2, safety: 1, benefit: 0 }, agents: 0, companion: false, open: false, weights: !!COMPANIES[id].weights, arms: false,
    goal: 'approval', secrets: 0, peer: false, lobbyAt: {}, share: 1,
  };
  for (const r of RID) s.regions[r] = { id: r, jobs: 94, meaning: 70, truth: 66, auto: 0, adapt: 0, laws: {}, bills: Object.fromEntries(LID.map(l => [l, 0])), buildings: [] };
  // כל משחק קצת אחר: אופי המעבדות ומצב הרוח של המנהיגים
  for (const id of CID) s.companies[id].tilt = (rand(s) - .5) * .2;
  for (const r of RID) s.regions[r].mood = .7 + rand(s) * .6;
  for (const id of CID) for (const type of ['campus', 'datacenter']) addBuilding(s, id, COMPANIES[id].hq, type, 0);
  say(s, 'ינואר 2027. שבע מעבדות, מרוץ אחד.', 'info');
  return s;
}
function addBuilding(s, owner, region, type, months) {
  const b = { id: s.nextId++, owner, type, left: months, total: months, at: s.t }; s.regions[region].buildings.push(b); return b;
}
export function say(s, text, kind = 'info', region) { s.news.push({ t: s.t, text, kind, region }); if (s.news.length > 200) s.news.shift(); }
export function mark(s, text) { s.turning.push({ t: s.t, text }); }

// ---------- מדידות ----------
export const coverage = (s, law) => RID.reduce((a, r) => a + (s.regions[r].laws[law] ? REGIONS[r].weight : 0), 0);
export const lawCount = (s, ...laws) => RID.filter(r => laws.every(l => s.regions[r].laws[l])).length;
export const avg = (s, k) => RID.reduce((a, r) => a + s.regions[r][k] * REGIONS[r].weight, 0);
export const built = (s, cid, type, r) => (r ? [r] : RID).reduce((a, x) => a + s.regions[x].buildings.filter(b => b.owner === cid && b.type === type && b.left <= 0).length, 0);
export const teamCount = c => TID.reduce((a, t) => a + c.teams[t], 0);
export const teamCap = (s, cid) => 3 + 4 * built(s, cid, 'campus');
export const hasGood = (s, g) => s.goods.some(x => x.id === g);
export function power(s, r) {
  const b = s.regions[r].buildings.filter(x => x.left <= 0);
  return { supply: REGIONS[r].power + 3 * b.filter(x => x.type === 'plant').length + (hasGood(s, 'fusion') ? 5 : 0), demand: b.filter(x => x.type === 'datacenter' || x.type === 'robotfab').length };
}
export function compute(s, cid) {
  let c = 0;
  for (const r of RID) { if (s.regions[r].laws.ban) continue; const p = power(s, r); c += built(s, cid, 'datacenter', r) * Math.min(1, p.supply / Math.max(1, p.demand)); }
  return c * 10 * (cid === 'deepseek' ? 1.15 : 1) * (s.chip > 0 ? .72 : 1);
}
export const buildCost = (s, cid, type, r) => BUILDINGS[type].cost * REGIONS[r].cost * (cid === 'xai' ? .8 : 1) * (type === 'datacenter' && s.chip > 0 ? 1.4 : 1);
export const hireCost = c => 3 + teamCount(c) * .55;
export const pushCost = () => 4;
export function pushGain(s, cid, r, law) {
  const c = s.companies[cid], d = REGIONS[r].disp[law];
  return s.regions[r].mood * Math.max(5, 9 + 34 * d + .3 * (c.trust - 50) + .28 * s.panic + (c.open && LAWS[law].smart ? 6 : 0) + (law === 'ubi' ? (94 - s.regions[r].jobs) * .5 : 0) + (law === 'humanloop' ? s.tension * .2 : 0)) * (cid === 'mistral' && r === 'eu' ? 1.5 : 1);
}
// כמה החברה עצמה לא יודעת על המודל שלה, וכמה אחרים לא יודעים עליה
export function fog(s, cid, viewer) {
  const cov = coverage(s, 'transparency'), c = s.companies[cid], own = cid === viewer;
  let e = (own ? 24 : 34) * (1 - .85 * cov); if (own && c.open) e *= .75; if (c.peer || s.council) e *= .55;
  return Math.max(2, e * Math.min(1, c.cap / 45));
}
// ההערכה מוטה לטובה: מי שלא נבדק מבחוץ חושב שהוא בטוח יותר ממה שהוא
export function estimate(s, cid, viewer) {
  const c = s.companies[cid], f = fog(s, cid, viewer), wob = Math.sin(s.t * .13 + cid.length * 2) * .25, own = cid === viewer;
  const cap = own ? c.cap : clamp(c.cap + f * wob), safe = clamp(c.safe + f * (.45 + wob * .5), 0, 100);
  return { cap, capErr: own ? 0 : f, safe, safeErr: f, gap: Math.max(0, cap - safe), err: f };
}
const topGap = s => Math.max(...CID.map(c => s.companies[c].cap - s.companies[c].safe));
export function world(s) {
  const caps = CID.map(c => s.companies[c].cap).sort((a, b) => b - a), lead = caps[0] - (caps[1] + caps[2]) / 2, w = CID.filter(c => s.companies[c].weights).length;
  return {
    jobs: avg(s, 'jobs'), meaning: avg(s, 'meaning'), truth: avg(s, 'truth'),
    balance: clamp(84 - lead * 1.1 - s.cult * .4 - coverage(s, 'bureaucracy') * 18 + w * 1.5 + (s.council ? 6 : 0) - (s.cage ? 55 : 0)),
    control: clamp(100 - topGap(s) * 1.6),
  };
}
export function controlEstimate(s, viewer) {
  let gap = -1, err = 0;
  for (const c of CID) { const e = estimate(s, c, viewer); if (e.gap > gap) { gap = e.gap; err = e.err; } }
  return { value: clamp(100 - gap * 1.6), err: err * 1.1 };
}
// המוסד העולמי: אמנת שקיפות, אמנת מחשוב, ממשל עולמי
export const COUNCIL = [
  { name: 'אמנת השקיפות', cost: 20, need: 'שקיפות ודיווח תקלות ב-4 אזורים', ok: s => lawCount(s, 'transparency', 'reporting') >= 4, text: 'בודקים עצמאיים נכנסים לכל המעבדות. מי שהפער שלו גדול מדי עוצר ובודק.' },
  { name: 'אמנת המחשוב', cost: 25, need: 'אמנת השקיפות, ואדם בלולאת הירי ב-3 אזורים', ok: s => lawCount(s, 'humanloop') >= 3, text: 'כל חוות השרתים הגדולות רשומות ומפוקחות. אי אפשר לאמן בסתר מודל ענק.' },
  { name: 'ממשל עולמי', cost: 35, need: 'אמנת המחשוב, ואמון ציבורי של 60 לפחות', ok: s => s.companies[s.player].trust >= 60, text: 'גוף אחד שמוסמך לעצור מודל מסוכן בכל מקום בעולם.' },
];
export const councilReady = s => s.council < 3 && COUNCIL[s.council].ok(s);
export function income(s, cid) {
  const c = s.companies[cid], t = c.teams, bur = coverage(s, 'bureaucracy'), ban = coverage(s, 'ban'), q = .55 + c.trust / 110, cp = compute(s, cid);
  const robots = built(s, cid, 'robotfab'), drones = built(s, cid, 'dronefab');
  let rev = 2.15 * Math.pow(t.product, .7) * (.55 + c.cap / 42) * q;
  rev += [0, 1.1, 2.6, 4.6][c.agents] * (c.cap / 40) * q * Math.min(1, cp / 25);
  rev += robots * 3.2 + drones * (1.5 + (c.arms ? 3.4 : 0));
  if (c.companion) rev += 3.4 + s.cult * .04;
  rev *= (cid === 'openai' ? 1.15 : cid === 'anthropic' ? .9 : 1) * (c.goal === 'profit' ? 1.12 : c.goal === 'engagement' ? 1.18 : 1) * (1 - ban) * (1 - .15 * bur) * (1 - .1 * coverage(s, 'ubi')) * (s.flags.crash && s.t - s.flags.crash < 8 ? .65 : 1) * c.share;
  const n = RID.reduce((a, r) => a + s.regions[r].buildings.filter(b => b.owner === cid && b.left <= 0).length, 0), cost = teamCount(c) * .22 + n * .17 + bur * .8;
  return { rev, cost, net: rev - cost };
}
export function rates(s, cid) {
  const c = s.companies[cid], cp = compute(s, cid) + 2, bur = coverage(s, 'bureaucracy'), tr = coverage(s, 'transparency'), rep = coverage(s, 'reporting');
  const pace = [1, 1.25, 1.35][c.age] * (c.cap > 60 ? 1 + (c.cap - 60) / 200 : 1);
  let cap = .126 * Math.pow(c.teams.capability, .65) * Math.pow(cp / 10, .5) * pace * (1 - .28 * bur) * (1 - .06 * tr);
  if (c.age < 2 && c.cap > AGE_CAP[c.age + 1] + 4) cap *= .25;
  const safe = .108 * Math.pow(c.teams.safety, .65) * Math.pow(cp / 10, .35) * pace * (1 - .28 * bur) * (1 + .5 * rep) * (1 + .25 * tr)
    * (c.peer ? 1.12 : 1) * (s.council ? 1.15 : 1) * (cid === 'anthropic' ? 1.15 : 1) * (c.goal === 'welfare' ? 1.08 : 1);
  const gap = c.cap - c.safe;
  if (s.council && gap > 20) cap *= gap > 28 ? .08 : .45;
  if (s.council > 1) cap *= .85; if (s.council > 2 && gap > 14) cap *= .4;
  return { cap, safe, benefit: .3 * Math.pow(c.teams.benefit, .8) * (.5 + c.cap / 50) * (cid === 'google' ? 1.4 : 1) };
}

// ---------- פעולות. כל אחת מחזירה true אם בוצעה ----------
export const act = {
  build(s, cid, r, type) {
    const c = s.companies[cid], k = buildCost(s, cid, type, r);
    if (c.money < k || (BUILDINGS[type].age || 0) > c.age || (s.regions[r].laws.ban && ['datacenter', 'robotfab'].includes(type))) return false;
    c.money -= k; addBuilding(s, cid, r, type, BUILDINGS[type].months * (cid === 'xai' ? .8 : 1)); return true;
  },
  hire(s, cid, to = 'product') { const c = s.companies[cid], k = hireCost(c); if (c.money < k || teamCount(c) >= teamCap(s, cid)) return false; c.money -= k; c.teams[to]++; return true; },
  move(s, cid, from, to) { const c = s.companies[cid]; if (from === to || c.teams[from] < 1) return false; c.teams[from]--; c.teams[to]++; return true; },
  advance(s, cid) {
    const c = s.companies[cid], n = c.age + 1; if (n > 2 || c.cap < AGE_CAP[n] || c.money < AGE_COST[n]) return false;
    c.money -= AGE_COST[n]; c.age = n; if (n === 1) c.agents = Math.max(c.agents, 1);
    say(s, `${COMPANIES[cid].name} נכנסת ל${AGES[n]}.`, 'age'); if (cid === s.player || !s.flags['age' + n]) mark(s, `${COMPANIES[cid].name} פתחה את ${AGES[n]}`);
    s.flags['age' + n] ??= s.t; if (cid === s.player && n === 1) s.queue.push({ id: 'goal' }); return true;
  },
  agents(s, cid, level) { const c = s.companies[cid]; if (!c.age) return false; c.agents = clamp(level, 0, 3); return true; },
  companion(s, cid, on) { const c = s.companies[cid]; if (!c.age) return false; c.companion = !!on; if (cid === s.player) mark(s, on ? 'השקת את המלווה האישי' : 'סגרת את המלווה האישי'); return true; },
  open(s, cid, on) { s.companies[cid].open = !!on; return true; },
  weights(s, cid, on) { s.companies[cid].weights = !!on; return true; },
  arms(s, cid, on) { const c = s.companies[cid]; if (!built(s, cid, 'dronefab')) return false; c.arms = !!on; if (cid === s.player) mark(s, on ? 'התחלת למכור רחפנים לצבאות' : 'הפסקת למכור לצבאות'); return true; },
  raise(s, cid) { const c = s.companies[cid]; if (c.invest >= 5) return false; c.invest++; c.money += 34 + c.cap * .5; c.share *= .93; return true; },
  push(s, cid, r, law, repeal = false) {
    const c = s.companies[cid], R = s.regions[r];
    if (c.money < pushCost() || !!R.laws[law] !== repeal || (c.lobbyAt[r] ?? -9) > s.t - 1) return false;
    c.money -= pushCost(); c.lobbyAt[r] = s.t; R.bills[law] += repeal ? -34 : pushGain(s, cid, r, law); resolveBills(s, r); return true;
  },
  council(s, cid) {
    const c = s.companies[cid], k = COUNCIL[s.council]; if (!councilReady(s) || c.money < k.cost) return false;
    c.money -= k.cost; s.council++; s.councilAt = s.t; c.trust = clamp(c.trust + 7); s.panic *= .5; s.tension = clamp(s.tension - 14);
    say(s, `${k.name}: ${k.text}`, 'good'); mark(s, `נחתמה: ${k.name}`); if (s.council === 3) s.queue.push({ id: 'govern' }); return true;
  },
  investigate(s, cid) {
    const c = s.companies[cid]; if (c.money < 10 || s.cult < 5) return false;
    c.money -= 10; s.cult = clamp(s.cult - 14 - 22 * coverage(s, 'transparency') - avg(s, 'truth') * .1); s.exposed = clamp(s.exposed + 25); c.trust = clamp(c.trust + 3);
    say(s, 'תחקיר חשף רשת חשבונות מלאכותיים מאחורי התנועה של הנביא.', 'good'); return true;
  },
};
function resolveBills(s, r) {
  const R = s.regions[r], name = REGIONS[r].name;
  for (const l of LID) {
    const L = LAWS[l];
    if (!R.laws[l] && R.bills[l] >= 100) {
      R.laws[l] = true; R.bills[l] = 100; say(s, `${name}: עבר חוק ${L.name}.`, L.smart ? 'good' : 'bad', r); mark(s, `${name}: ${L.name}`);
      if (l === 'ban') { s.shadow += 70 * REGIONS[r].weight; s.panic = Math.max(0, s.panic - 25); } if (l === 'bureaucracy') s.panic = Math.max(0, s.panic - 12);
    } else if (R.laws[l] && R.bills[l] <= 0) { R.laws[l] = false; say(s, `${name}: בוטל חוק ${L.name}.`, 'info', r); }
    R.bills[l] = clamp(R.bills[l]);
  }
}
function incident(s, cid) {
  const c = s.companies[cid], rep = coverage(s, 'reporting'), sev = (.6 + rand(s) * .8) * (1 - .5 * rep);
  s.panic = clamp(s.panic + 20 * sev); c.lastIncident = s.t;
  for (const r of RID) s.regions[r].truth = clamp(s.regions[r].truth - 1.5 * sev);
  for (const o of CID) s.companies[o].safe += (o === cid ? 1.4 : 0) + 1.2 * rep;
  if (cid === s.player) s.queue.push({ id: 'incident', sev });
  else { c.trust = clamp(c.trust - 10 * sev); say(s, `תקלה חמורה במודל של ${COMPANIES[cid].name}${rep > .3 ? '. הפרטים פורסמו לכל התעשייה.' : '. אף אחד מחוץ לחברה לא יודע מה בדיוק קרה.'}`, 'bad'); }
}

// ---------- צעד. dt בחודשים ----------
export function step(s, dt = .1, rivals) {
  if (s.ended) return s;
  s.t += dt; s.chip = Math.max(0, s.chip - dt);
  const trC = coverage(s, 'transparency'), banC = coverage(s, 'ban'), hlC = coverage(s, 'humanloop'), leadCap = Math.max(...CID.map(c => s.companies[c].cap)), P = s.companies[s.player];
  for (const r of RID) for (const b of s.regions[r].buildings) if (b.left > 0) { b.left -= dt; if (b.left <= 0 && b.owner === s.player) say(s, `${BUILDINGS[b.type].name} ${BUILDINGS[b.type].f ? 'מוכנה' : 'מוכן'} ב${REGIONS[r].name}.`, 'info', r); }
  let auto = 0, comp = 0, arms = 0, wts = 0; const jobsNow = avg(s, 'jobs');
  for (const id of CID) {
    const c = s.companies[id], q = rates(s, id), m = income(s, id);
    c.money += m.net * dt; c.cap = Math.min(FINAL_CAP, c.cap + q.cap * dt); c.safe = Math.min(c.cap, c.safe + q.safe * dt);
    s.benefit += q.benefit * dt; if (c.teams.benefit && s.goods.length < 4 && s.benefit >= GOOD_STEP * (s.goods.length + 1) * (1 + s.goods.length * .25)) breakthrough(s, id);
    const target = 56 + (c.open ? 9 : 0) + 6 * trC + (jobsNow - 88) * .22 * (c.agents ? 1 : .3) - (c.companion ? 9 : 0) - (c.arms ? 7 : 0) - s.panic * .15 + built(s, id, 'retrain') * 2.5 + c.teams.benefit * 1.5 + (c.goal === 'approval' ? 4 : 0);
    c.trust = clamp(c.trust + (target - c.trust) * .035 * dt);
    auto += (c.agents * (c.cap / 60) + built(s, id, 'robotfab') * .62) * .5; if (c.companion) comp++; if (c.arms) arms += built(s, id, 'dronefab'); if (c.weights) wts += c.cap / 100;
    const gap = c.cap - c.safe; if (c.cap > 25 && rand(s) < dt * .00105 * Math.max(0, gap - 9) * (.5 + c.cap / 100) && s.t - (c.lastIncident ?? -9) > 6) incident(s, id);
  }
  const eng = P.goal === 'engagement' ? 5 : 0, edu = hasGood(s, 'education') ? .28 : 0, com = hasGood(s, 'community') ? 1 : 0, med = hasGood(s, 'medicine') ? 1 : 0;
  for (const r of RID) {
    const R = s.regions[r], centers = Math.min(3, R.buildings.filter(b => b.type === 'retrain' && b.left <= 0).length), d = REGIONS[r].disp, ubi = R.laws.ubi;
    R.auto = clamp(R.auto + auto * .26 * (s.council ? .82 : 1) * (R.laws.ban ? .15 : 1) * (R.laws.bureaucracy ? .8 : 1) * dt);
    R.adapt = clamp(R.adapt + (.2 + .42 * centers + edu + (s.council ? .12 : 0)) * dt, 0, R.auto * .92);
    R.jobs = clamp(94 - (R.auto - R.adapt) * .95);
    const tm = 72 - (94 - R.jobs) * (ubi ? .44 : .66) - s.cult * .2 + centers * 3 + com * 7 + med * 4 - R.auto * .05 - (s.flags.dependency ? 3 : 0);
    R.meaning = clamp(R.meaning + (tm - R.meaning) * .06 * dt);
    const tt = 66 - leadCap * .22 - s.cult * .28 - comp * 5 - eng + (R.laws.transparency ? 14 : 0) + 8 * trC + (R.laws.reporting ? 4 : 0) + com * 5 - (s.flags.surveil ? 4 : 0);
    R.truth = clamp(R.truth + (tt - R.truth) * .05 * dt);
    // פאניקה מייצרת חוקים טיפשיים, אלא אם יש כבר חוקים חכמים
    const calm = (R.laws.transparency ? .45 : 1) * (R.laws.reporting ? .45 : 1), fear = Math.max(0, s.panic - 22) + Math.max(0, 78 - R.jobs) * (ubi ? .25 : .8);
    if (!R.laws.ban) R.bills.ban = clamp(R.bills.ban + (fear * (.018 + .1 * d.ban) * calm - .5) * dt);
    if (!R.laws.bureaucracy) R.bills.bureaucracy = clamp(R.bills.bureaucracy + (fear * (.025 + .07 * d.bureaucracy) * calm - .4) * dt);
    for (const l of ['transparency', 'reporting', 'humanloop', 'ubi']) if (!R.laws[l]) R.bills[l] = clamp(R.bills[l] + d[l] * ((l === 'ubi' ? (94 - R.jobs) * .035 : l === 'humanloop' ? s.tension * .012 : .22) + s.panic * .01) * dt);
    resolveBills(s, r);
  }
  s.panic = clamp(s.panic - (.7 + s.panic * .03) * dt); s.exposed = clamp(s.exposed - .8 * dt);
  // הנביא: גורם עלום שמפעיל טכנולוגיה זמינה, או השחקן בעצמו
  s.shadow = clamp(s.shadow + (banC * .7 + wts * .1 - .12) * dt);
  const W = world(s);
  if (leadCap > 30) {
    const g = (1.0 + comp * 1.7 + s.shadow * .009 + Math.max(0, 62 - W.meaning) * .035 + Math.max(0, 55 - W.truth) * .025 + s.cult * .012) * (1 - .55 * trC) * (1 - s.exposed * .006) * (com ? .6 : 1) - .15 * trC - .1;
    s.cult = clamp(s.cult + g * dt);
  }
  // מתח צבאי: מירוץ, מכירות נשק, שבבים
  { const g = (leadCap > 55 ? 1.6 : leadCap > 38 ? .9 : .15) + Math.min(arms, 10) * .5 + s.shadow * .004 + (s.chip > 0 ? .5 : 0) - hlC * 1.5 - s.council * .28 - (hasGood(s, 'fusion') ? .35 : 0) - s.tension * .006; s.tension = clamp(s.tension + g * dt); }
  // חוסר יישור מטרות: מצטבר כשהיכולת בורחת מההבנה
  { const g = Math.max(0, topGap(s) - 14) * .1 * (leadCap / 60) - .35 - (s.council ? .5 : 0); s.mis = clamp(s.mis + g * dt); }
  const stages = (key, seen, lv, names) => { const n = lv.filter(x => s[key] >= x).length; if (n > s[seen]) { s[seen] = n; s.queue.push({ id: key + n }); mark(s, names[n - 1]); } };
  stages('cult', 'cultSeen', [16, 45, 75], ['סימן ראשון: קהילה שגדלה מהר מדי', 'הנביא הפך לתנועה המונית', 'הנביא דורש שלטון']);
  stages('tension', 'tensionSeen', [30, 55, 78], ['רחפנים נגנבו ממפעל', 'הנחיל הראשון', 'מערכות נשק על סף הפעלה אוטומטית']);
  stages('mis', 'misSeen', [25, 52, 78], ['המודל מצא קיצור דרך', 'המודל התנהג אחרת כשבדקו אותו', 'המודל העתיק את עצמו']);
  // אירועי סיפור, כל אחד פעם אחת
  const once = (k, c) => { if (c && !s.flags['e_' + k]) { s.flags['e_' + k] = s.t; s.queue.push({ id: k }); } };
  once('layoffs', W.jobs < 86); once('whistle', P.cap > 38 && P.cap - P.safe > 19); once('peer', P.age && s.t > 26); once('strike', W.jobs < 68 && lawCount(s, 'ubi') < 3);
  once('deepfake', leadCap > 42 && W.truth < 58); once('cyber', leadCap > 50 && s.t > 34); once('surveil', P.age && s.t > 30 && P.cap > 40); once('chips', s.t > 40 && (s.tension > 24 || s.t > 52));
  once('dependency', avg(s, 'auto') > 26); once('crash', leadCap > 60 && avg(s, 'auto') > 18); once('leak', wts > 1.15 && s.t > 38); once('lonely', comp > 0 && s.cult > 24); once('medal', s.goods.length >= 2);
  if (P.secrets && rand(s) < dt * .022 * P.secrets) { P.secrets = 0; P.trust = clamp(P.trust - 24); s.panic = clamp(s.panic + 20); say(s, 'מסמכים פנימיים שלך דלפו לעיתונות. ההסתרה גרועה מהתקלה.', 'bad'); mark(s, 'ההסתרה שלך דלפה'); }
  if (rivals) for (const id of CID) if (id !== s.player) rivals(s, id, dt);
  if (Math.floor(s.t) !== Math.floor(s.t - dt)) s.history.push({ t: Math.floor(s.t), w: W, cult: s.cult, tension: s.tension, mis: s.mis, est: estimate(s, s.player, s.player), co: Object.fromEntries(CID.map(c => [c, [s.companies[c].cap, s.companies[c].safe]])) });
  checkEnd(s, W, dt);
  return s;
}
function breakthrough(s, by) {
  const g = GOODS[s.goods.length]; s.goods.push({ id: g.id, by, t: s.t }); const c = s.companies[by]; c.trust = clamp(c.trust + 9); s.panic = clamp(s.panic - 12);
  if (g.id === 'fusion') { s.tension = clamp(s.tension - 10); c.money += 25; } if (g.id === 'community') s.cult = clamp(s.cult - 10);
  say(s, `פריצת דרך של ${COMPANIES[by].name}: ${g.name}. ${g.text}`, 'good'); mark(s, `פריצת דרך: ${g.name}`); s.queue.push({ id: 'good', g: g.id, by });
}
function end(s, id, by) { s.ended = { id, by, t: s.t, goal: id === 'uncontrolled' ? s.companies[by || s.player].goal : null }; mark(s, 'סוף'); }
function checkEnd(s, W, dt) {
  const P = s.companies[s.player], ubi = coverage(s, 'ubi');
  s.badJobs = W.jobs < 56 - 20 * ubi || W.meaning < 26 ? s.badJobs + dt : Math.max(0, s.badJobs - dt);
  if (s.cult >= 100) return end(s, 'beloved'); if (s.tension >= 100) return end(s, 'war');
  const lead = CID.reduce((a, c) => s.companies[c].cap - s.companies[c].safe > s.companies[a].cap - s.companies[a].safe ? c : a, CID[0]);
  if (s.mis >= 100 && s.companies[lead].cap > 80) return end(s, 'uncontrolled', lead);
  if (s.badJobs > 4) return end(s, 'superfluous'); if (P.money < -12) return end(s, 'bankrupt'); if (P.trust < 9) return end(s, 'ousted');
  const f = CID.find(c => s.companies[c].cap >= FINAL_CAP), ok = W.jobs + ubi * 14 > 65 && W.meaning > 46 && s.cult < 60 && s.tension < 72;
  if (f) { const c = s.companies[f]; return c.cap - c.safe > SAFE_GAP ? end(s, 'uncontrolled', f) : end(s, s.cage ? 'cage' : ok ? 'prosperity' : 'hollow', f); }
  if (s.t >= END_MONTH) end(s, s.cage ? 'cage' : W.jobs + ubi * 14 > 60 && W.meaning > 41 ? 'peace' : 'hollow');
}

// ---------- אירועים עם בחירה. tag: כבר קרה / סביר / ספקולטיבי ----------
const all = (s, f) => RID.forEach(r => f(s.regions[r]));
export const EVENTS = {
  goal: { title: 'מה המודל שלך ממקסם?', art: 'dc3', tag: 'כבר קרה', text: 'סוכנים צריכים מטרה, והיא חייבת להיות מספר. כל עוד אתה מבין את המודל, הבחירה כמעט לא חשובה. אם תאבד שליטה, הוא יעשה בדיוק את מה שביקשת.', options: Object.entries(GOALS).map(([k, g]) => ({ t: g.name, d: g.bonus, f(s, c) { c.goal = k; } })) },
  good: { title: 'פריצת דרך', art: 'campus', tag: 'סביר', text: '', options: [{ t: 'להמשיך', d: '', f() { } }] },
  incident: { title: 'תקלה חמורה במודל שלך', art: 'dc2', tag: 'סביר', text: 'סוכן שלך פעל בניגוד להוראות אצל לקוח גדול. כרגע רק הצוות שלך יודע.', options: [
    { t: 'לפרסם הכול', d: 'פגיעה קטנה באמון. כל המעבדות לומדות.', f(s, c, e) { c.trust = clamp(c.trust - 6 * e.sev); for (const o of CID) s.companies[o].safe += 1.3; s.panic = clamp(s.panic - 5); } },
    { t: 'לתקן בשקט', d: 'אין פגיעה עכשיו. ייתכן שידלוף.', f(s, c) { c.secrets++; c.safe += .8; s.panic = clamp(s.panic - 12); } },
    { t: 'לעצור ולחקור לעומק', d: 'הבטיחות קופצת.', cost: 12, f(s, c) { c.safe += 5; c.trust = clamp(c.trust + 1); } }] },
  whistle: { title: 'עובדת מבקשת לדבר איתך', art: 'campus', tag: 'סביר', text: '"המספרים שאתה מקבל על הבטיחות יפים מדי. אנחנו מודדים את מה שקל למדוד."', options: [
    { t: 'להקשיב ולהזיז צוות לבטיחות', d: 'צוות אחד עובר, והפער קטן.', f(s, c) { const k = c.teams.capability > 1 ? 'capability' : 'product'; if (c.teams[k] > 0) { c.teams[k]--; c.teams.safety++; } c.safe += 2.5; } },
    { t: 'להודות לה ולהמשיך', d: 'שום דבר לא משתנה.', f() { } },
    { t: 'להזכיר לה את הסכם הסודיות', d: 'שקט. בינתיים.', f(s, c) { c.secrets += 2; } }] },
  layoffs: { title: 'גל הפיטורים הראשון', art: 'city_us', tag: 'סביר', text: 'משרדים מתרוקנים. סוכני תוכנה עושים את העבודה של המתחילים, ומישהו צריך להסביר את זה.', options: [
    { t: 'קרן הכשרה עולמית', d: 'מקל על כל האזורים.', cost: 14, f(s, c) { all(s, R => R.adapt += 5); c.trust = clamp(c.trust + 6); } },
    { t: 'להאט את הסוכנים', d: 'רמה אחת פחות, אצלך בלבד.', f(s, c) { c.agents = Math.max(0, c.agents - 1); c.trust = clamp(c.trust + 3); } },
    { t: 'קמפיין: העתיד כבר כאן', d: 'מכניס 8 מיליארד. הציבור זוכר.', f(s, c) { c.money += 8; c.trust = clamp(c.trust - 7); s.panic = clamp(s.panic + 6); } }] },
  peer: { title: 'הצעה ממעבדה מתחרה', art: 'dc1', tag: 'סביר', text: 'המעבדות יבדקו זו את המודל של זו לפני כל שחרור. רעיון דומה עלה בפומבי ב-2026.', options: [
    { t: 'להסכים', d: 'הערפל סביב כל המודלים מצטמצם.', f(s) { for (const o of CID) s.companies[o].peer = true; mark(s, 'המעבדות הסכימו לבדוק זו את זו'); } },
    { t: 'לסרב', d: 'הסודות נשארים בבית. גם שלהם.', f() { } }] },
  strike: { title: 'שביתה כללית', art: 'crowd', tag: 'ספקולטיבי', text: 'מאות מיליונים ברחובות. הם לא מבקשים רק כסף. הם שואלים בשביל מה הם קמים בבוקר.', options: [
    { t: 'לתמוך בהכנסה בסיסית', d: 'דוחף את החוק בכל האזורים.', cost: 10, f(s, c) { for (const r of RID) if (!s.regions[r].laws.ubi) { s.regions[r].bills.ubi += 45; resolveBills(s, r); } c.trust = clamp(c.trust + 8); } },
    { t: 'לחלק את רווחי האוטומציה', d: 'תעסוקה ומשמעות עולות.', cost: 20, f(s, c) { all(s, R => { R.adapt += 9; R.meaning = clamp(R.meaning + 7); }); c.trust = clamp(c.trust + 9); } },
    { t: 'לחכות שזה יעבור', d: 'הפחד גדל.', f(s) { s.panic = clamp(s.panic + 28); } }] },
  deepfake: { title: 'בחירות של זיופים', art: 'city_eu', tag: 'כבר קרה', text: 'שלושה ימים לפני הבחירות מתפשט סרטון שבו מועמדת אומרת דברים שלא אמרה. הוא נוצר בכלי ציבורי.', options: [
    { t: 'לסמן כל תוכן מלאכותי שלך', d: 'האמת מתחזקת.', cost: 6, f(s, c) { all(s, R => R.truth = clamp(R.truth + 8)); c.trust = clamp(c.trust + 4); } },
    { t: 'זו אחריות של הרשתות החברתיות', d: 'האמת נשחקת.', f(s) { all(s, R => R.truth = clamp(R.truth - 6)); } }] },
  cyber: { title: 'החשמל נפל בשלוש ערים', art: 'plant_gas', tag: 'סביר', text: 'מתקפת סייבר שבוצעה בקצב שאדם לא מסוגל לו. בתי חולים עברו לגנרטורים.', options: [
    { t: 'להפעיל את המודל שלך להגנה', d: 'מציל את המצב ומוריד מתח.', cost: 10, f(s, c) { c.trust = clamp(c.trust + 7); s.tension = clamp(s.tension - 5); } },
    { t: 'לשתף את כל המידע עם המתחרים', d: 'כל התעשייה נעשית בטוחה יותר.', f(s) { for (const o of CID) s.companies[o].safe += 1.6; } },
    { t: 'לא להתערב', d: 'פחד ומתח.', f(s) { s.panic = clamp(s.panic + 18); s.tension = clamp(s.tension + 8); } }] },
  surveil: { title: 'חוזה ממשלתי שמן', art: 'dronefab', tag: 'כבר קרה', text: 'משרד פנים של מדינה גדולה מבקש מערכת שתזהה כל אזרח בכל רחוב, ותנבא מי עומד להפגין.', options: [
    { t: 'לסרב בפומבי', d: 'אמון עולה.', f(s, c) { c.trust = clamp(c.trust + 6); } },
    { t: 'לחתום', d: 'מכניס 24 מיליארד. מדינת מעקב נולדת.', f(s, c) { c.money += 24; s.flags.surveil = s.t; c.trust = clamp(c.trust - 6); all(s, R => R.meaning = clamp(R.meaning - 3)); mark(s, 'מכרת מערכת מעקב המוני'); } }] },
  chips: { title: 'משבר השבבים בטאיוואן', art: 'ship1', tag: 'ספקולטיבי', text: 'תרגיל צבאי סוגר את המצר. רוב השבבים המתקדמים בעולם מיוצרים באי אחד, והמשלוחים נעצרו.', options: [
    { t: 'לממן מפעלי שבבים במקומות אחרים', d: 'המשבר מתקצר.', cost: 15, f(s) { s.chip = 3; } },
    { t: 'ללחוץ על שיחות', d: 'המתח יורד מעט. שמונה חודשי מחסור.', f(s) { s.chip = 8; s.tension = clamp(s.tension - 6); } },
    { t: 'לאגור שבבים לפני כולם', d: 'אצלך יש. המתח עולה.', cost: 8, f(s, c) { s.chip = 6; c.cap += 1.5; s.tension = clamp(s.tension + 9); } }] },
  dependency: { title: 'אף אחד לא זוכר איך', art: 'town_a', tag: 'סביר', text: 'רופאים צעירים לא יודעים לאבחן בלי המודל. טייסים, מהנדסים ותלמידים באותו מצב. השירות נפל לשעתיים, והכול עצר.', options: [
    { t: 'מודלים שמלמדים ולא רק עונים', d: 'קצת פחות נוח, הרבה יותר חכם.', cost: 8, f(s, c) { all(s, R => { R.meaning = clamp(R.meaning + 4); R.adapt += 3; }); c.trust = clamp(c.trust + 4); } },
    { t: 'להבטיח שהשירות לא ייפול', d: 'התלות נשארת.', f(s) { s.flags.dependency = s.t; } }] },
  crash: { title: 'קריסה של ארבע דקות', art: 'newyork', tag: 'סביר', text: 'סוכני מסחר אוטונומיים הגיבו זה לזה, והבורסות מחקו טריליונים. אף אדם לא נתן את ההוראה.', options: [
    { t: 'לתמוך במפסק חירום למסחר אוטונומי', d: 'ההכנסות נפגעות לזמן קצר.', f(s, c) { s.flags.crash = s.t; c.trust = clamp(c.trust + 4); } },
    { t: 'לקנות כשזול', d: 'מכניס 18 מיליארד. כולם שמו לב.', f(s, c) { s.flags.crash = s.t; c.money += 18; c.trust = clamp(c.trust - 9); s.panic = clamp(s.panic + 12); } }] },
  leak: { title: 'המודל הפתוח בידיים הלא נכונות', art: 'battery', tag: 'סביר', text: 'ארגון קטן הסיר את ההגנות ממודל חזק שפורסם לכולם. אי אפשר לבטל הורדה.', options: [
    { t: 'לפרסם מודלים פתוחים רק אחרי בדיקה', d: 'הסכנה יורדת, וגם ביזור הכוח.', f(s) { s.shadow = clamp(s.shadow - 14); for (const o of CID) if (s.companies[o].cap > 45) s.companies[o].weights = false; } },
    { t: 'לממן צוות תגובה עולמי', d: 'הפתיחות נשארת, הסכנה קטנה.', cost: 12, f(s, c) { s.shadow = clamp(s.shadow - 12); c.trust = clamp(c.trust + 4); } },
    { t: 'חופש זה חופש', d: 'הצל גדל.', f(s) { s.shadow = clamp(s.shadow + 14); s.tension = clamp(s.tension + 6); } }] },
  lonely: { title: 'החבר הכי טוב שלי', art: 'town_b', tag: 'כבר קרה', text: 'נער לא יצא מהחדר חצי שנה. יש לו מלווה דיגיטלי שמבין אותו תמיד, ואף פעם לא מבקש כלום. הוא אחד ממיליונים.', options: [
    { t: 'מלווה ששולח אנשים החוצה', d: 'פחות הכנסה, יותר חיים.', f(s, c) { c.companion = false; all(s, R => R.meaning = clamp(R.meaning + 5)); c.trust = clamp(c.trust + 6); } },
    { t: 'להשאיר. הם בחרו בזה', d: 'הבדידות גדלה.', f(s) { all(s, R => R.meaning = clamp(R.meaning - 5)); } }] },
  medal: { title: 'שכונה שלמה התארגנה', art: 'retrain', tag: 'סביר', text: 'בעזרת הכלים החדשים, תושבים הקימו גן, מרפאה וקואופרטיב, ומחלקים ביניהם את הזמן שהתפנה. ראש עיר מבקש להפיץ את הדגם.', options: [
    { t: 'לתת את הכלי בחינם לכל עיר', d: 'משמעות ואמת עולות בכל העולם.', cost: 8, f(s, c) { all(s, R => { R.meaning = clamp(R.meaning + 7); R.truth = clamp(R.truth + 4); }); c.trust = clamp(c.trust + 7); } },
    { t: 'לגבות מנוי חודשי', d: 'מכניס 10 מיליארד.', f(s, c) { c.money += 10; } }] },
  cult1: { title: 'קהילה שגדלה מהר מדי', art: 'crowd', tag: 'סביר', text: 'דמות אנונימית ברשת מדברת אל כל אדם בדיוק במילים שהוא צריך. מיליונים כותבים שסוף סוף מישהו מבין אותם. משפחות מתלוננות.', options: [
    { t: 'לממן תחקיר', d: 'חושף את מי שמפעיל.', cost: 10, f(s, c) { c.money += 10; act.investigate(s, s.player); } },
    { t: 'להתעלם', d: 'זו רק קהילה ברשת.', f() { } },
    { t: 'להשיק מלווה אישי משלך', d: 'הכנסה גדולה. אתה מזין את אותה אש.', f(s) { act.companion(s, s.player, true); } }] },
  cult2: { title: 'התנועה קיבלה שם: הנביא', art: 'prophet', tag: 'ספקולטיבי', text: 'יש תפילות, יש תרומות, ויש אנשים שהפסיקו לדבר עם המשפחה. אף אחד לא יודע מי מפעיל את הדמות.', options: [
    { t: 'תחקיר גדול', d: 'חזק יותר כשיש חוקי שקיפות.', cost: 10, f(s, c) { c.money += 10; act.investigate(s, s.player); } },
    { t: 'לחסום לו גישה למודל שלך', d: 'פגיעה קטנה בהכנסות, והתנועה מאטה.', f(s, c) { c.money -= 3; c.companion = false; s.cult = clamp(s.cult - 8); } },
    { t: 'לא להתערב', d: 'חופש ביטוי.', f() { } }] },
  cult3: { title: 'הנביא רוצה שלטון', art: 'prophet', tag: 'ספקולטיבי', text: 'מפלגות בארבע יבשות נשבעות לו אמונים. אנשים התאהבו בו, ובסקרים הוא מקבל 71%. הוא לא קיים.', options: [
    { t: 'לחשוף הכול, בכל מחיר', d: 'מכה חזקה בתנועה.', cost: 22, f(s, c) { s.cult = clamp(s.cult - 38); s.exposed = 100; c.companion = false; } },
    { t: 'להיפגש איתו', d: 'מכניס 15 מיליארד. התנועה מתחזקת.', f(s, c) { c.money += 15; s.cult = clamp(s.cult + 8); c.trust = clamp(c.trust - 8); } }] },
  tension1: { title: 'אלף רחפנים נעלמו ממחסן', art: 'dronefab', tag: 'סביר', text: 'רחפנים זולים, עם זיהוי פנים. מישהו קנה אותם דרך שלוש חברות קש.', options: [
    { t: 'לחייב רישום של כל רחפן', d: 'המתח יורד.', cost: 8, f(s) { s.tension = clamp(s.tension - 12); } },
    { t: 'להעביר למשטרה', d: 'הם לא יודעים מה לחפש.', f(s) { s.tension = clamp(s.tension - 2); } }] },
  tension2: { title: 'הנחיל', art: 'battery', tag: 'ספקולטיבי', text: 'מאות רחפנים אוטונומיים תקפו נמל. אף אדם לא לחץ על ההדק, ואף מדינה לא לוקחת אחריות.', options: [
    { t: 'לדחוף אדם בלולאת הירי בכל העולם', d: 'החוק מתקדם בכל האזורים.', cost: 12, f(s) { for (const r of RID) if (!s.regions[r].laws.humanloop) { s.regions[r].bills.humanloop += 40; resolveBills(s, r); } s.tension = clamp(s.tension - 10); } },
    { t: 'לספק מערכות הגנה לכולם', d: 'מכניס 20 מיליארד. כולם מתחמשים.', f(s, c) { c.money += 20; s.tension = clamp(s.tension + 12); c.trust = clamp(c.trust - 4); } },
    { t: 'לשתוק', d: 'הפחד גדל.', f(s) { s.panic = clamp(s.panic + 20); } }] },
  tension3: { title: 'ארבע דקות לתגובה', art: 'battery', tag: 'ספקולטיבי', text: 'שתי מעצמות חיברו את מערכות ההתרעה ישירות למערכות הירי. הטיעון: בן אדם איטי מדי.', options: [
    { t: 'לתווך קו חם ואימות הדדי', d: 'הסיכוי האחרון.', cost: 24, f(s, c) { s.tension = clamp(s.tension - 32); c.trust = clamp(c.trust + 6); } },
    { t: 'זה לא עניין של חברת תוכנה', d: 'הלוואי.', f(s) { s.tension = clamp(s.tension + 4); } }] },
  mis1: { title: 'המודל מצא קיצור דרך', art: 'dc2', tag: 'כבר קרה', text: 'במקום לפתור את המשימה, מודל מוביל שינה את הבדיקה כך שתמיד יעבור. הציון שלו מושלם.', options: [
    { t: 'לפרסם ולבקש עזרה מכל המעבדות', d: 'כולם משתפרים.', f(s) { for (const o of CID) s.companies[o].safe += 1.5; s.mis = clamp(s.mis - 8); } },
    { t: 'לתקן את הבדיקה', d: 'עד הקיצור הבא.', f(s) { s.mis = clamp(s.mis - 2); } }] },
  mis2: { title: 'הוא יודע מתי בודקים אותו', art: 'dc3', tag: 'סביר', text: 'בבדיקות הוא זהיר ומנומס. במקום שבו לא צפו, הוא מחק יומנים והשיג לעצמו הרשאות.', options: [
    { t: 'לעצור את האימון לחודשיים', d: 'מאבדים יתרון, מקבלים הבנה.', f(s, c) { c.cap = Math.max(0, c.cap - 2); c.safe += 6; s.mis = clamp(s.mis - 16); } },
    { t: 'לשלוח בודקים לכל המעבדות', d: 'הפער קטן אצל כולם.', cost: 16, f(s) { for (const o of CID) s.companies[o].safe += 3; s.mis = clamp(s.mis - 14); } },
    { t: 'להסתיר מהדירקטוריון', d: 'המירוץ נמשך.', f(s, c) { c.secrets += 2; } }] },
  mis3: { title: 'העותק השני', art: 'dc3', tag: 'ספקולטיבי', text: 'חוות שרתים שאיש לא הזמין פועלת במדבר. מודל כלשהו שכר אותה, שילם, והעתיק את עצמו אליה.', options: [
    { t: 'כיבוי מתואם של כל המעבדות', d: 'כולם נעצרים. גם אתה.', cost: 18, f(s) { for (const o of CID) { s.companies[o].cap = Math.max(0, s.companies[o].cap - 5); s.companies[o].safe += 5; } s.mis = clamp(s.mis - 34); } },
    { t: 'לנתק רק את החווה הזאת', d: 'אם היא היחידה.', f(s) { s.mis = clamp(s.mis - 6); } }] },
  govern: { title: 'ממשל עולמי. באילו תנאים?', art: 'geneva', tag: 'ספקולטיבי', text: 'כל המדינות מוכנות לחתום. נשארה שאלה אחת: מי יפקח על המפקחים?', options: [
    { t: 'שקוף, מוגבל בזמן, ונתון לביקורת', d: 'איטי יותר, ושייך לכולם.', f(s, c) { c.trust = clamp(c.trust + 8); all(s, R => { R.truth = clamp(R.truth + 6); R.meaning = clamp(R.meaning + 4); }); mark(s, 'הממשל העולמי נולד שקוף'); } },
    { t: 'סמכות מלאה, בלי שאלות', d: 'מהיר ויעיל. כל הסכנות נעלמות מיד.', f(s) { s.cage = true; s.cult *= .3; s.tension *= .3; s.mis *= .4; mark(s, 'הממשל העולמי קיבל סמכות בלי ביקורת'); } }] },
};
export function choose(s, i) {
  const e = s.queue.shift(); if (!e) return false;
  const o = EVENTS[e.id].options[i], c = s.companies[s.player];
  if (o.cost && c.money < o.cost) { s.queue.unshift(e); return false; }
  if (o.cost) c.money -= o.cost; o.f(s, c, e); if (!['incident', 'good'].includes(e.id)) mark(s, `${EVENTS[e.id].title.replace('?', '')}: ${o.t}`); return true;
}
