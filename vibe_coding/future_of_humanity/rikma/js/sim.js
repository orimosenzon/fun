// מנוע רקמה. טהור ודטרמיניסטי: אין כאן ציור, שעון או Math.random. זמן בשניות משחק.
import { STRANDS, PEOPLES, ERAS, DISCOVERIES, BUILDINGS, UNITS, LAWS, GOALS, GOODS, TREATIES, SHOCKS } from './data.js';
import { N, T, idx, inside, makeMap, heightAt, walk, flow, nearestWalk, STARTS, VILLAGES } from './map.js';
import { EVENTS } from './events.js';
export const TICK = .2, FREE = -2, WILD = -1, AI = 5, FINAL = 100, AGE_LIMIT = 660;
export const clamp = (v, a = 0, b = 100) => Math.max(a, Math.min(b, v));
export function rand(s) { s.seed = (s.seed + 0x6D2B79F5) | 0; let t = Math.imul(s.seed ^ (s.seed >>> 15), 1 | s.seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
const dist = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const ring = (i, d) => (i + d + 5) % 5;

// ---------- התחלה ----------
export function create({ seed = 7, people = 0 } = {}) {
  const map = makeMap(seed), order = [people, ...[0, 1, 2, 3].filter(i => i !== people)];
  const s = { seed: seed * 7919 + 13, map, t: 0, id: 1, towns: [], buildings: [], units: [], nations: [], land: new Int16Array(N * N).fill(-1), used: new Uint8Array(N * N), log: [], queue: [], marks: [], fx: [], history: [], shock: null, nextShock: 95, aiStart: null, cult: 0, tension: 0, mis: 0, shadow: 0, panic: 0, exposed: 0, goods: [], benefit: 0, council: 0, cage: false, seen: {}, flags: {}, ended: null, bad: 0, dirty: true };
  s.nations = order.map((p, i) => ({ id: i, p, alive: true, era: 1, pop: 12, res: { food: 130, mat: 170, know: 8 }, strand: { bread: 60, community: 60, knowledge: 48, trust: 58, shield: 50 }, disc: {}, laws: {}, prio: {}, rel: order.map(() => 50), dip: order.map(() => 'peace'), unrest: 0, army: 0, ai: null, rate: {}, secrets: 0, truce: order.map(() => 0), kills: 0, taken: 0 }));
  s.nations.forEach((n, i) => { const t = addTown(s, i, ...STARTS[i]); for (const [ty, dx, dz] of [['house', -4, -1], ['house', -3, 3], ['field', 4, 2], ['yard', 3, -4]]) { const q = findSpot(s, i, ty, t.x + dx, t.z + dz); if (q) addBuilding(s, i, ty, q[0], q[1], true); } addUnit(s, i, 'line', t.x + 2, t.z + 5); });
  VILLAGES.forEach(([x, z], i) => { const t = addTown(s, FREE, x, z); t.name = ['צומת', 'כפר הבאר', 'שלושת האלונים', 'אבן שוקה', 'מעיין צר'][i]; t.pull = [0, 0, 0, 0]; });
  territory(s); return s;
}
const TOWN_NAMES = [['עין נחל', 'תלמים', 'גדות', 'שיבולת', 'מורד'], ['מצדית', 'סלעית', 'רום', 'צוק', 'משמר הרכס'], ['אלונית', 'ענפים', 'קרחת', 'שורשים', 'צמרת'], ['מפרש', 'צדף', 'לשון ים', 'עוגן', 'גלים']];
function addTown(s, owner, x, z) { const n = s.nations[owner], k = s.towns.filter(t => t.born === owner).length, t = { id: s.id++, owner, born: owner, x: x + .5, z: z + .5, hold: 100, name: n ? TOWN_NAMES[n.p][k % 5] : '', calm: 0 }; s.towns.push(t); stamp(s, x, z, 2, 1); s.dirty = true; return t; }
function addBuilding(s, owner, type, x, z, done) { const b = { id: s.id++, owner, type, x: x + .5, z: z + .5, left: done ? 0 : BUILDINGS[type].time, workers: 0, bonus: siteBonus(s, type, x, z) }; s.buildings.push(b); stamp(s, x, z, 1, 1); return b; }
function addUnit(s, owner, cls, x, z) { const D = UNITS[cls], n = s.nations[owner], era = n ? n.era : Math.min(5, 1 + Math.floor(s.t / 260)), hp = D.hp * (1 + .22 * (era - 1)); const [X, Z] = nearestWalk(s.map, x, z), u = { id: s.id++, owner, cls, era, x: X, z: Z, hp, max: hp, goal: null, foe: 0, face: 0, moving: false, hit: 0 }; s.units.push(u); return u; }
function stamp(s, x, z, r, v) { for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) if (inside(x + i, z + j)) s.used[idx(x + i, z + j)] = v; }
function siteBonus(s, type, x, z) { let a = 0; if (type !== 'field' && type !== 'yard') return 0; for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) if (inside(x + i, z + j)) { const t = s.map.t[idx(x + i, z + j)]; if (type === 'field' ? t === T.fertile : t === T.forest || t === T.hill || t === T.peak) a++; } return Math.min(.5, a / 36); }

// ---------- עזר ----------
export const fx = (s, n, k) => { let v = PEOPLES[n.p].fx[k] || 0; for (const d in n.disc) v += DISCOVERIES[d].fx[k] || 0; return v; };
export const own = (s, i, type) => s.buildings.filter(b => b.owner === i && b.type === type && b.left <= 0).length;
export const all = (s, i, type) => s.buildings.filter(b => b.owner === i && b.type === type).length;
export const towns = (s, i) => s.towns.filter(t => t.owner === i);
export const alive = s => s.nations.filter(n => n.alive);
export const price = (s, i, type) => Math.round(BUILDINGS[type].cost * (1 + .13 * Math.max(0, all(s, i, type) - (type === 'house' || type === 'field' ? 2 : 0))) * (1 + .1 * (s.nations[i].era - BUILDINGS[type].era)));
export const townPrice = (s, i) => 110 + 95 * (towns(s, i).length - 1);
export const maxTowns = n => 1 + Math.ceil(n.era * .7);
export const discCost = (s, i, d) => Math.round(DISCOVERIES[d].cost * (1.25 - s.nations[i].strand.knowledge / 200));
export const lawShare = (s, l) => { let a = 0, b = 0; for (const n of alive(s)) { b += n.pop; if (n.laws[l]) a += n.pop; } return b ? a / b : 0; };
export const has = (s, g) => s.goods.some(q => q.id === g);
export const say = (s, text, tone = 'info', at) => { s.log.push({ t: s.t, text, tone, at }); if (s.log.length > 60) s.log.shift(); };
export const mark = (s, text, tone = 'info') => s.marks.push({ t: s.t, text, tone });
export const atWar = (s, a, b) => a !== b && (a === WILD || b === WILD || (a >= 0 && b >= 0 && s.nations[a].dip[b] === 'war'));
export const shareUnits = (s, i) => s.units.filter(u => u.owner === i).length;
export const armyCap = (s, i) => Math.floor(s.nations[i].pop / 4) + 2 + own(s, i, 'camp') * 2;
export const shift = (n, k, v) => { n.strand[k] = clamp(n.strand[k] + v); };

// ---------- הרקמה ----------
// חוט חזק כמו שהוא עצמו, ועוד קצת כמו שכניו. הכול יחד חזק בערך כמו החוט החלש.
export function weave(n) {
  const v = STRANDS.map(k => n.strand[k]), eff = v.map((x, i) => x * .72 + .14 * (v[ring(i, 1)] + v[ring(i, -1)])), min = Math.min(...eff), mean = eff.reduce((a, b) => a + b, 0) / 5;
  return { eff, min, mean, R: clamp(mean * .5 + min * .5), weak: STRANDS[eff.indexOf(min)] };
}
// קרע: פוגע בחוט אחד, ועובר לשכנים לפי החולשה שלהם
export function tear(s, i, strand, amount, why) {
  const n = s.nations[i], k = STRANDS.indexOf(strand), damp = 1 + fx(s, n, 'spread'), before = { ...n.strand };
  shift(n, strand, -amount * (1.15 - n.strand[strand] / 250));
  for (const d of [-1, 1]) { const j = ring(k, d), nm = STRANDS[j]; if (n.laws.net && strand === 'bread' && nm === 'community') continue; const a = amount * .75 * damp * (1 - n.strand[nm] / 100); shift(n, nm, -a); const j2 = STRANDS[ring(j, d)]; if (n.strand[nm] < 45) shift(n, j2, -a * .7 * damp * (1 - n.strand[j2] / 100)); }
  s.fx.push({ k: 'tear', n: i, strand, t: s.t, before, why });
}
function targets(s, i) {
  const n = s.nations[i], tw = Math.max(1, towns(s, i).length), era = n.era, net = n.rate.food || 0, stock = n.res.food / (n.pop * 5 + 1), full = n.res.food > foodCap(n) * .75, out = {};
  const work = n.jobs ? Math.min(1, n.workers / Math.max(1, n.adults)) : .5, A = n.ai, auto = A ? A.auto : 0;
  n.idle = Math.max(0, 1 - work); n.unemp = clamp(auto - (A ? A.adapt : 0), 0, 100);
  out.bread = 34 + (full ? 20 : clamp(net * 11, -26, 20)) + Math.min(24, stock * 20) + Math.min(8, own(s, i, 'market') * 4) + fx(s, n, 'bread') - n.unemp * (n.laws.ubi ? .12 : .4);
  const cap = popCap(s, i), room = clamp((cap - n.pop) * 3, -12, 8), sq = own(s, i, 'square') * 9 / (n.pop / 12 + .4);
  out.community = 30 + room + Math.min(32, sq * 1.5) + Math.min(9, own(s, i, 'clinic') * 5) + fx(s, n, 'community') - n.idle * 18 - own(s, i, 'factory') * 1.6 - (n.laws.draft ? 10 : 0) - n.unemp * (n.laws.ubi ? .42 : .75) + own(s, i, 'maker') * 4 + (has(s, 'medicine') ? 7 : 0) + (has(s, 'gather') ? 9 : 0) - s.cult * .16 * (era > AI ? 1 : 0);
  const ks = s.buildings.reduce((a, b) => a + (b.owner === i && b.type === 'school' && b.left <= 0 ? b.workers / 3 : 0), 0);
  out.knowledge = 26 + Math.min(36, ks * 30 / (n.pop / 16 + .5)) + Object.keys(n.disc).length * 4.5 - (era - 1) * 12 + (has(s, 'tutor') ? 12 : 0);
  out.trust = 46 + own(s, i, 'council') * 9 + Math.min(12, own(s, i, 'news') * 6) + fx(s, n, 'trust') + (n.laws.ledger ? 11 : 0) - n.unrest * .4 - (n.laws.censor ? 16 : 0) - (n.laws.lobby ? 9 : 0) - (era - 1) * 2.4 - n.secrets * 5 - n.dip.filter(d => d === 'war').length * 5;
  if (A) out.trust += (n.laws.transparency ? 9 : 0) + (n.laws.reporting ? 4 : 0) + (A.goal === 'approval' ? 6 : 0) - (A.goal === 'engagement' ? 9 : 0) - (A.companion ? 9 : 0) - s.cult * .22 - topCap(s) * .1 - n.unemp * (n.laws.ubi ? .1 : .25);
  const str = s.units.reduce((a, u) => a + (u.owner === i ? u.hp / u.max * (u.cls === 'drone' ? 1.3 : 1) : 0), 0);
  out.shield = 22 + Math.min(46, str * 11 / (tw + .6)) + Math.min(22, own(s, i, 'tower') * 9 / tw) + fx(s, n, 'shield') + (n.laws.draft ? 8 : 0) - (era - 1) * 2;
  for (const k of STRANDS) out[k] = clamp(out[k], 0, 97); return out;
}
export const foodCap = n => 180 + n.pop * 7;
export const popCap = (s, i) => 6 + towns(s, i).length * 6 + own(s, i, 'house') * 6;

// ---------- גבולות ----------
export function territory(s) {
  s.dirty = false; const L = s.land; L.fill(-1);
  const pw = s.towns.map(t => t.owner >= 0 ? 8.5 + s.nations[t.owner].era * 1.1 + weave(s.nations[t.owner]).R * .03 : 4.5);
  for (let z = 0; z < N; z++) for (let x = 0; x < N; x++) { let b = 0, o = -1; for (let i = 0; i < s.towns.length; i++) { const t = s.towns[i], v = 1 - Math.hypot(x + .5 - t.x, z + .5 - t.z) / pw[i]; if (v > b) { b = v; o = t.owner; } } L[idx(x, z)] = o; }
  s.landV = (s.landV || 0) + 1;
}
export function canPlace(s, i, type, x, z) {
  x |= 0; z |= 0; const r = type === 'town' ? 2 : 1;
  for (let j = -r; j <= r; j++) for (let k = -r; k <= r; k++) { const X = x + k, Z = z + j; if (!inside(X, Z)) return 'מחוץ למפה'; const t = s.map.t[idx(X, Z)]; if (!walk(t)) return 'הקרקע לא מתאימה'; if (s.used[idx(X, Z)]) return 'המקום תפוס'; const o = s.land[idx(X, Z)]; if (type === 'town' ? o !== i && o !== -1 : o !== i) return type === 'town' ? 'זו אדמה של עם אחר' : 'רק בתוך הגבול שלך'; }
  if (type === 'town') { if (s.towns.some(t => Math.hypot(t.x - x, t.z - z) < 14)) return 'קרוב מדי ליישוב אחר'; if (!towns(s, i).some(t => Math.hypot(t.x - x, t.z - z) < 32)) return 'רחוק מדי מהבית'; if (s.units.some(u => atWar(s, i, u.owner) && Math.hypot(u.x - x, u.z - z) < 9)) return 'יש אויבים בסביבה'; }
  return '';
}
export function findSpot(s, i, type, cx, cz, R = 13) { let best = null, bv = -1e9; for (let z = Math.max(1, cz - R | 0); z < Math.min(N - 1, cz + R); z++) for (let x = Math.max(1, cx - R | 0); x < Math.min(N - 1, cx + R); x++) { const d = Math.hypot(x + .5 - cx, z + .5 - cz); if (d > R) continue; const v = siteBonus(s, type, x, z) * 14 - d - ((x * 7 + z * 13) % 5) * .12; if (v > bv && !(s.landV ? canPlace(s, i, type, x, z) : !walk(s.map.t[idx(x, z)]) || s.used[idx(x, z)] || s.used[idx(x + 1, z)] || s.used[idx(x - 1, z)] || s.used[idx(x, z + 1)] || s.used[idx(x, z - 1)] || s.used[idx(x + 1, z + 1)] || s.used[idx(x - 1, z - 1)] || s.used[idx(x + 1, z - 1)] || s.used[idx(x - 1, z + 1)])) { bv = v; best = [x, z]; } } return best; }

// ---------- פעולות. מחזירות '' בהצלחה או סיבה לסירוב ----------
const pay = (n, c) => { for (const k in c) if (n.res[k] < c[k]) return { food: 'חסר אוכל', mat: 'חסרים חומרים', know: 'חסר ידע' }[k]; for (const k in c) n.res[k] -= c[k]; return ''; };
export const act = {
  build(s, i, type, x, z) { const n = s.nations[i], B = BUILDINGS[type]; if (B.era > n.era) return `נפתח ב${ERAS[B.era - 1].name}`; if (B.one && all(s, i, type)) return 'אחד מספיק'; const e = canPlace(s, i, type, x, z) || pay(n, { mat: price(s, i, type) }); if (e) return e; addBuilding(s, i, type, x | 0, z | 0); return ''; },
  town(s, i, x, z) { const n = s.nations[i]; if (towns(s, i).length >= maxTowns(n)) return 'עוד יישוב ייפתח בעידן הבא'; const e = canPlace(s, i, 'town', x, z) || pay(n, { mat: townPrice(s, i) }); if (e) return e; const t = addTown(s, i, x | 0, z | 0); t.hold = 45; territory(s); mark(s, `${PEOPLES[n.p].name} ייסדו את ${t.name}`); return ''; },
  raze(s, i, id) { const b = s.buildings.find(q => q.id === id && q.owner === i); if (!b) return 'אין מה להרוס'; s.nations[i].res.mat += BUILDINGS[b.type].cost * .35; removeB(s, b); return ''; },
  train(s, i, cls) { const n = s.nations[i], U = UNITS[cls]; if ((U.era || 1) > n.era) return `נפתח ב${ERAS[U.era - 1].name}`; const c = s.buildings.filter(b => b.owner === i && b.type === 'camp' && b.left <= 0).sort((a, b) => (a.train?.length || 0) - (b.train?.length || 0))[0]; if (!c) return 'צריך מחנה'; const q = s.buildings.reduce((a, b) => a + (b.owner === i ? b.train?.length || 0 : 0), 0); if (shareUnits(s, i) + q >= armyCap(s, i)) return 'המשמר מלא. עוד אנשים או מחנה יגדילו אותו'; if ((c.train?.length || 0) >= 5) return 'התור מלא'; const k = n.laws.draft && !U.fly ? .55 : 1, e = pay(n, { food: U.food * k, mat: U.mat * k }); if (e) return e; (c.train ??= []).push({ cls, left: U.time * k, full: U.time * k }); return ''; },
  order(s, i, ids, x, z, foe = 0) { const us = s.units.filter(u => u.owner === i && ids.includes(u.id)); if (!us.length) return 'לא נבחרו יחידות'; const [X, Z] = nearestWalk(s.map, x, z), w = Math.ceil(Math.sqrt(us.length)); us.forEach((u, k) => { const ox = (k % w - (w - 1) / 2) * 1.3, oz = (Math.floor(k / w) - (w - 1) / 2) * 1.3; u.goal = { x: X, z: Z, ox, oz }; u.foe = foe; }); return ''; },
  discover(s, i, d) { const n = s.nations[i], D = DISCOVERIES[d]; if (n.disc[d]) return 'כבר ידוע'; if (D.era > n.era) return `נפתח ב${ERAS[D.era - 1].name}`; const e = pay(n, { know: discCost(s, i, d) }); if (e) return e; n.disc[d] = s.t; if (D.fx.autoAdd && n.ai) n.ai.auto += D.fx.autoAdd; shift(n, 'knowledge', 4); if (!i) mark(s, `גיליתם: ${D.name}`); return ''; },
  advance(s, i) { const n = s.nations[i], e = advanceBlock(s, i); if (e) return e; pay(n, { know: ERAS[n.era].know, mat: ERAS[n.era].mat }); n.era++; for (const u of s.units) if (u.owner === i) { u.era = n.era; const m = UNITS[u.cls].hp * (1 + .22 * (n.era - 1)); u.hp = u.hp / u.max * m; u.max = m; } s.dirty = true; s.fx.push({ k: 'era', n: i, t: s.t }); mark(s, `${PEOPLES[n.p].name}: ${ERAS[n.era - 1].name}`, i ? 'info' : 'good'); if (i) say(s, `${PEOPLES[n.p].name} הגיעו אל ${ERAS[n.era - 1].name}.`); if (n.era > AI) startAI(s, i); return ''; },
  law(s, i, l, on = true) { const n = s.nations[i], L = LAWS[l]; if (!on) { if (!n.laws[l]) return 'החוק לא בתוקף'; delete n.laws[l]; return ''; } if (n.laws[l]) return 'כבר בתוקף'; if (L.era > n.era) return `נפתח ב${ERAS[L.era - 1].name}`; if (!own(s, i, 'council')) return 'צריך בית מועצה'; if (n.strand.trust < 26 && L.smart) return 'אין מספיק אמון כדי להעביר חוק'; const e = pay(n, { know: L.cost }); if (e) return e; n.laws[l] = s.t; if (l === 'ban') { s.shadow = clamp(s.shadow + 22); if (n.ai) n.ai.banned = true; } if (!i) mark(s, `עבר אצלכם חוק: ${L.name}`, L.smart ? 'good' : 'bad'); else if (L.era > AI) say(s, `${PEOPLES[n.p].name} העבירו חוק: ${L.name}.`); return ''; },
  gift(s, i, j) { const n = s.nations[i], e = pay(n, { mat: 50 }); if (e) return e; s.nations[j].res.mat += 50; rel(s, i, j, 9); return ''; },
  dip(s, i, j, k) { const n = s.nations[i], m = s.nations[j]; if (!m?.alive || i === j) return 'אין עם מי לדבר'; const cur = n.dip[j];
    if (k === 'war') { if (cur === 'war') return 'כבר במלחמה'; if (s.t < n.truce[j]) return 'הפסקת האש עוד בתוקף'; set(s, i, j, 'war'); rel(s, i, j, -40); for (const o of alive(s)) if (o.id !== i && o.id !== j) { rel(s, i, o.id, -7); if (o.dip[j] === 'pact' && o.dip[i] !== 'war') { set(s, o.id, i, 'war'); say(s, `${PEOPLES[o.p].name} מכבדים את הברית ויוצאים להגן.`); } } shift(n, 'trust', -6); mark(s, `${PEOPLES[n.p].name} הכריזו מלחמה על ${PEOPLES[m.p].name}`, 'bad'); say(s, `${PEOPLES[n.p].name} הכריזו מלחמה על ${PEOPLES[m.p].name}.`, i && j ? 'info' : 'bad'); return ''; }
    if (k === 'peace') { if (cur !== 'war') { set(s, i, j, 'peace'); return ''; } const mine = force(s, i), his = force(s, j), will = his < mine * 1.15 || weave(m).R < 48 || n.rel[j] > 22 || s.t - (n.warAt?.[j] || 0) > 150; if (j && !will) return 'הם עוד מאמינים שינצחו'; set(s, i, j, 'peace'); n.truce[j] = m.truce[i] = s.t + 110; rel(s, i, j, 12); say(s, `נחתם שלום בין ${PEOPLES[n.p].name} ל${PEOPLES[m.p].name}.`, 'good'); return ''; }
    if (k === 'trade') { if (cur === 'war') return 'קודם שלום'; if (cur !== 'peace') return 'כבר יש הסכם'; if (!own(s, i, 'market')) return 'צריך שוק'; if (n.rel[j] < 44) return 'צריך יחסים טובים יותר'; set(s, i, j, 'trade'); say(s, `נפתחה דרך סחר בין ${PEOPLES[n.p].name} ל${PEOPLES[m.p].name}.`, 'good'); return ''; }
    if (k === 'pact') { if (cur !== 'trade') return 'קודם הסכם סחר'; if (n.rel[j] < 68) return 'צריך יחסים טובים יותר'; set(s, i, j, 'pact'); mark(s, `ברית בין ${PEOPLES[n.p].name} ל${PEOPLES[m.p].name}`, 'good'); return ''; } return 'לא ידוע'; },
  shares(s, i, k, d) { const A = s.nations[i].ai; if (!A) return ''; const v = A.share[k] + d; if (v < 0 || v > 10) return ''; const o = Object.keys(A.share).filter(q => q !== k).sort((a, b) => d > 0 ? A.share[b] - A.share[a] : A.share[a] - A.share[b])[0]; if (d > 0 && !A.share[o]) return ''; A.share[k] += d; A.share[o] -= d; return ''; },
  goal(s, i, g) { s.nations[i].ai.goal = g; if (!i) mark(s, `המודל שלכם ממקסם: ${GOALS[g].name}`); return ''; },
  companion(s, i, on) { s.nations[i].ai.companion = on; if (!i) mark(s, on ? 'השקתם את "חבר טוב"' : 'סגרתם את "חבר טוב"', on ? 'bad' : 'good'); return ''; },
  investigate(s, i) { const n = s.nations[i]; if (s.cult < 5) return 'אין עדיין מה לחקור'; if (s.exposed > 60) return 'התחקיר הקודם עוד מהדהד'; const e = pay(n, { know: 90 }); if (e) return e; s.cult = clamp(s.cult - 12 - 18 * lawShare(s, 'transparency') - n.strand.trust * .1); s.exposed = clamp(s.exposed + 45); say(s, 'תחקיר חשף מי מפעיל חלק מהחשבונות שמאחורי הנביא.', 'good'); return ''; },
  propose(s, i, j, l) { const n = s.nations[i], m = s.nations[j]; if (m.laws[l]) return 'אצלם זה כבר חוק'; if (!n.laws[l]) return 'קודם אצלך. קשה לשכנע אחרים במה שלא עשית בבית'; if (n.dip[j] === 'war') return 'לא בזמן מלחמה'; if (n.rel[j] < 58 - PEOPLES[m.p].open * 22) return 'הם לא סומכים עליך מספיק'; const e = pay(n, { know: 55 }); if (e) return e; m.laws[l] = s.t; rel(s, i, j, 3); say(s, `${PEOPLES[m.p].name} אימצו בעקבותיכם: ${LAWS[l].name}.`, 'good'); mark(s, `${PEOPLES[m.p].name} אימצו: ${LAWS[l].name}`, 'good'); return ''; },
  treaty(s, i) { const e0 = treatyBlock(s, i); if (e0) return e0; const n = s.nations[i], K = TREATIES[s.council], e = pay(n, { know: K.know }); if (e) return e; s.council++; mark(s, `נחתם: ${K.name}`, 'good'); say(s, `${K.name}: ${K.text}`, 'good'); if (s.council === 1) s.tension = clamp(s.tension - 14); for (const a of alive(s)) for (const b of alive(s)) if (a.id < b.id && a.dip[b.id] === 'war') { set(s, a.id, b.id, 'peace'); a.truce[b.id] = b.truce[a.id] = s.t + 200; } if (s.council === 3) { if (i) { s.cage = false; } else s.queue.push({ id: 'govern' }); } return ''; },
};
export function treatyBlock(s, i) { const K = TREATIES[s.council]; if (!K) return 'בית העולם כבר עומד'; const o = alive(s).filter(n => n.id !== i); if (!o.length) return 'אין עם מי לחתום. נשארת לבד'; const m = o.reduce((a, n) => a + s.nations[i].rel[n.id], 0) / o.length; if (!s.nations[i].ai) return 'שייך לעידן הבינה המלאכותית'; if (m < K.need) return `היחסים עם העמים צריכים להגיע לממוצע ${K.need}. עכשיו ${Math.round(m)}`; if (s.council >= 1 && !s.nations[i].disc.verify) return 'צריך קודם את התגלית "אימות הדדי"'; if (s.council >= 2 && lawShare(s, 'transparency') < .5) return 'לפחות חצי מהעולם צריך לחיות תחת חובת שקיפות'; return ''; }
export function advanceBlock(s, i) { const n = s.nations[i], E = ERAS[n.era]; if (!E) return 'זה העידן האחרון'; const have = Object.keys(n.disc).filter(d => DISCOVERIES[d].era === n.era).length; if (have < 3) return `צריך 3 תגליות מהעידן הזה. יש ${have}`; const need = eraNeed(n), low = STRANDS.find(k => n.strand[k] < need); if (low) return { strand: low, need }; if (n.res.know < E.know) return `צריך ${E.know} ידע`; if (n.res.mat < E.mat) return `צריך ${E.mat} חומרים`; return ''; }
export const eraNeed = n => 32 + n.era * 2;
const set = (s, i, j, v) => { s.nations[i].dip[j] = s.nations[j].dip[i] = v; if (v === 'war') { (s.nations[i].warAt ??= {})[j] = s.t; (s.nations[j].warAt ??= {})[i] = s.t; } };
export const rel = (s, i, j, d) => { const v = clamp(s.nations[i].rel[j] + d); s.nations[i].rel[j] = s.nations[j].rel[i] = v; };
export const force = (s, i) => { const n = s.nations[i]; if (!n) return 0; const q = .6 + weave(n).R / 130; return s.units.reduce((a, u) => a + (u.owner === i ? u.hp * UNITS[u.cls].dps / 700 * (1 + .25 * (u.era - 1)) : 0), 0) * q; };
function removeB(s, b) { s.buildings = s.buildings.filter(q => q !== b); stamp(s, b.x | 0, b.z | 0, 1, 0); }

// ---------- כלכלה ----------
function assign(s, i) {
  const n = s.nations[i], B = s.buildings.filter(b => b.owner === i && b.left <= 0 && BUILDINGS[b.type].slots), army = s.units.filter(u => u.owner === i && !UNITS[u.cls].fly).length;
  n.adults = Math.max(1, n.pop * .8 - army * (n.laws.draft ? 1.25 : 1)); let left = Math.floor(n.adults); n.jobs = B.reduce((a, b) => a + BUILDINGS[b.type].slots, 0); for (const b of B) b.workers = 0;
  // רעב מזיז אנשים לשדות לבד, אלא אם השחקן קבע אחרת
  const hungry = n.res.food < 45 || (n.rate.food || 0) < 0;
  const full = n.res.food > foodCap(n) * .8; for (const p of [2, 1, 0]) { const g = B.filter(b => (n.prio[b.type] ?? (b.type === 'field' ? hungry ? 2 : full ? 0 : 1 : b.type === 'lab' ? 2 : 1)) === p); let go = true; while (left > 0 && go) { go = false; for (const b of g) if (left > 0 && b.workers < BUILDINGS[b.type].slots) { b.workers++; left--; go = true; } } }
  n.workers = Math.floor(n.adults) - left;
}
function economy(s, i, dt) {
  const n = s.nations[i], W = weave(n), A = n.ai; assign(s, i);
  let need = 0, sup = 0, w = {}; for (const b of s.buildings) if (b.owner === i && b.left <= 0) { const D = BUILDINGS[b.type]; if (D.energy) need += D.energy; if (b.type === 'power') sup += 4 * (.4 + .3 * b.workers) * (1 + fx(s, n, 'energy')); (w[b.type] ??= [0, 0]); w[b.type][0] += b.workers * (1 + (b.bonus || 0)); w[b.type][1]++; }
  if (has(s, 'fusion')) sup += 8; const E = need ? Math.min(1, sup / need) : 1; n.energy = { need, sup, ratio: E }; const k = t => w[t]?.[0] || 0;
  const mood = (.55 + W.R / 150) * (n.unrest > 0 ? .88 : 1), rob = A ? 1 + A.auto * .011 * E : 1, eraK = 1 + .1 * (n.era - 1), tw = towns(s, i).length;
  const partners = n.dip.filter(d => d === 'trade').length + n.dip.filter(d => d === 'pact').length * 1.5;
  const trade = k('market') * .16 * (.45 + partners * .8) * (1 + fx(s, n, 'trade')) * eraK;
  const eat = n.pop * .1 * (n.laws.net ? 1.12 : 1) * (n.laws.ubi ? 1.08 : 1);
  const r = n.rate; r.food = (k('field') * .43 * (1 + fx(s, n, 'food')) * mood * rob + tw * .55 + trade - eat); r.mat = (k('yard') * .34 * (1 + .06 * (n.era - 1)) + k('factory') * .5 * E) * (1 + fx(s, n, 'mat')) * mood * rob * (A?.goal === 'profit' ? 1.15 : 1) + tw * .45 + trade * 1.1 - (n.laws.ubi ? n.pop * .02 : 0) - Math.max(0, s.buildings.reduce((a, b) => a + (b.owner === i), 0) - 8) * .028 * (n.era - 1);
  r.know = (k('school') * .19 * (1 + .06 * (n.era - 1)) + k('news') * .05) * (1 + fx(s, n, 'know')) * mood * (has(s, 'tutor') ? 1.2 : 1) * (A?.goal === 'engagement' ? 1.15 : 1) + tw * .05 + trade * .25;
  n.res.food = Math.min(Math.max(n.res.food, foodCap(n)), n.res.food + r.food * dt); if (n.res.food > foodCap(n)) n.res.food -= .5 * dt; n.res.mat = Math.max(0, n.res.mat + r.mat * dt); n.res.know += r.know * dt;
  if (n.res.food < 0) { n.res.food = 0; n.pop = Math.max(4, n.pop - .07 * dt * (1 + n.pop / 30)); shift(n, 'community', -.25 * dt); n.starve = s.t; }
  const cap = popCap(s, i); if (n.pop < cap && n.res.food > 5 && r.food > -1) n.pop = Math.min(cap, n.pop + (.05 + n.pop * .0032) * (.35 + n.strand.community / 90) * (1 + own(s, i, 'clinic') * .1) * dt); if (n.pop > cap) n.pop -= .03 * dt;
  n.unrest = Math.max(0, n.unrest - .5 * dt); const tg = targets(s, i); n.target = tg; for (const q of STRANDS) n.strand[q] += (tg[q] - n.strand[q]) * .021 * dt;
  if (n.laws.censor) n.strand.trust = clamp(n.strand.trust - .05 * dt);
}

// ---------- מצור, יישובים, קרבות ----------
function capture(s, t, by) {
  const from = t.owner, a = s.nations[by], b = s.nations[from]; t.owner = by; t.hold = 40; t.calm = 0; a.taken++; s.dirty = true;
  for (const q of s.buildings.slice()) if (q.owner === from && dist(q, t) < 13 && !s.towns.some(o => o.owner === from && dist(o, q) < dist(t, q))) { if (rand(s) < .45 || (BUILDINGS[q.type].one && all(s, by, q.type)) || BUILDINGS[q.type].era > a.era) removeB(s, q); else { q.owner = by; q.train = null; } }
  a.unrest += 34; tear(s, by, 'trust', 9, 'כיבוש'); const mv = b ? b.pop * .3 : 4; if (b) { b.pop = Math.max(4, b.pop - mv); tear(s, from, 'shield', 14, 'אובדן יישוב'); } a.pop += mv * .6;
  mark(s, `${PEOPLES[a.p].name} כבשו את ${t.name}`, by ? 'bad' : 'info'); say(s, `${t.name} עבר לידי ${PEOPLES[a.p].name}.`, from === 0 ? 'bad' : by === 0 ? 'good' : 'info', t);
  for (const o of alive(s)) if (o.id !== by && o.id !== from) rel(s, by, o.id, -8);
  if (b && !towns(s, from).length) { b.alive = false; s.units = s.units.filter(u => u.owner !== from); for (const q of s.buildings.slice()) if (q.owner === from) removeB(s, q); for (const o of s.nations) { o.dip[from] = 'peace'; b.dip[o.id] = 'peace'; } mark(s, `${PEOPLES[b.p].name} ירדו מהמפה`, 'bad'); say(s, `${PEOPLES[b.p].name} כבר לא עם עצמאי.`, 'bad'); }
}
function combat(s, dt) {
  const U = s.units, P = [0, 1, 2, 3].map(i => .6 + weave(s.nations[i]).R / 130), loop = s.nations.map(n => n.laws.humanloop ? .72 : 1);
  for (const u of U) {
    const D = UNITS[u.cls]; let best = null, bd = 1e9; const see = Math.max(D.range, u.goal && !u.foe ? D.range : 7.5);
    for (const v of U) if (v.hp > 0 && atWar(s, u.owner, v.owner)) { const d = dist(u, v); if (d < see && d - (UNITS[v.cls] && D.beats === v.cls ? 1 : 0) < bd) { bd = d; best = v; } }
    u.moving = false; u.hit = 0;
    if (best && dist(u, best) <= D.range) { const q = (P[u.owner] ?? .85) * (1 + .25 * (u.era - 1)) * (D.beats === best.cls ? 1.65 : 1) * (u.cls === 'drone' ? loop[u.owner] ?? 1 : 1) * (D.siege ? .6 : 1), home = s.land[idx(best.x, best.z)] === best.owner ? .85 : 1; best.hp -= D.dps * q * home * dt * .55; u.hit = best.id; u.face = Math.atan2(best.x - u.x, best.z - u.z); if (best.hp <= 0 && u.owner >= 0) { s.nations[u.owner].kills++; if (u.cls === 'drone' && u.owner >= 0) s.tension = clamp(s.tension + .7); } continue; }
    let gx, gz, field = null; if (best && (!u.goal || u.foe || dist(u, best) < D.range + 1)) { gx = best.x; gz = best.z; } else if (u.goal) { gx = u.goal.x + u.goal.ox; gz = u.goal.z + u.goal.oz; if (Math.hypot(gx - u.x, gz - u.z) < .5) { u.goal = null; continue; } } else continue;
    move(s, u, gx, gz, u.goal && !best ? u.goal : null, D.speed * (1 + (u.owner >= 0 ? fx(s, s.nations[u.owner], 'speed') : 0)) * dt, D.fly);
  }
  // הפרדה בין יחידות קרובות
  for (let i = 0; i < U.length; i++) for (let j = i + 1; j < U.length; j++) { const a = U[i], b = U[j], dx = a.x - b.x, dz = a.z - b.z, d = dx * dx + dz * dz; if (d < 1 && d > 1e-6) { const q = Math.sqrt(d), f = (1 - q) * .3 / q; push(s, a, dx * f, dz * f); push(s, b, -dx * f, -dz * f); } }
  for (const b of s.buildings) if (b.type === 'tower' && b.left <= 0) shoot(s, b, b.owner, 8.5, 13, P, dt);
  for (const t of s.towns) if (t.owner >= 0) shoot(s, t, t.owner, 7, 9, P, dt);
  for (const t of s.towns) siege(s, t, dt, P);
  // צבא רחוק מהבית אוכל כפול, ובעונת רעב נחלש
  for (const u of U) { const n = s.nations[u.owner]; if (!n) continue; const o = s.land[idx(u.x, u.z)]; if (o !== u.owner && o !== -1 && !UNITS[u.cls].fly) { n.res.food -= .07 * dt; if (n.res.food < 1) u.hp -= 1.4 * dt; } else if (o === u.owner && !u.hit && u.hp < u.max) u.hp = Math.min(u.max, u.hp + u.max * .012 * dt); }
  if (U.some(u => u.hp <= 0)) { for (const u of U) if (u.hp <= 0) { s.fx.push({ k: 'fall', x: u.x, z: u.z, t: s.t, fly: UNITS[u.cls].fly }); const n = s.nations[u.owner]; if (n && !UNITS[u.cls].fly) { n.pop = Math.max(4, n.pop - .7); shift(n, 'community', -.5); } } s.units = U.filter(u => u.hp > 0); }
}
function push(s, u, dx, dz) { const x = u.x + dx, z = u.z + dz; if (inside(x, z) && (UNITS[u.cls].fly || walk(s.map.t[idx(x, z)]))) { u.x = x; u.z = z; } }
function move(s, u, gx, gz, goal, step, fly) {
  let dx = gx - u.x, dz = gz - u.z; const d = Math.hypot(dx, dz);
  if (!fly && d > 2.5) { const g = goal || { x: gx, z: gz }, f = flow(s.map, ...nearCell(s, g)), x = u.x | 0, z = u.z | 0; let b = f[idx(x, z)], bx = 0, bz = 0; for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) { if (!inside(x + i, z + j)) continue; if (i && j && (!walk(s.map.t[idx(x + i, z)]) || !walk(s.map.t[idx(x, z + j)]))) continue; const v = f[idx(x + i, z + j)] + (i && j ? .001 : 0); if (v < b) { b = v; bx = i; bz = j; } } if (bx || bz) { dx = x + .5 + bx - u.x; dz = z + .5 + bz - u.z; } }
  const q = Math.hypot(dx, dz) || 1, t = s.map.t[idx(u.x, u.z)], k = Math.min(step * (fly ? 1 : t === T.hill ? .6 : t === T.forest ? .75 : 1), Math.max(d, .01)) / q; const X = u.x + dx * k, Z = u.z + dz * k;
  if (inside(X, Z) && (fly || walk(s.map.t[idx(X, Z)]))) { u.x = X; u.z = Z; } else { const [a, b] = nearestWalk(s.map, u.x, u.z); u.x += (a - u.x) * .4; u.z += (b - u.z) * .4; } u.face = Math.atan2(dx, dz); u.moving = true;
}
const nearCell = (s, g) => walk(s.map.t[idx(g.x, g.z)]) ? [g.x | 0, g.z | 0] : nearestWalk(s.map, g.x, g.z).map(Math.floor);
function shoot(s, b, owner, range, dps, P, dt) { let v = null, bd = range; for (const u of s.units) if (u.hp > 0 && atWar(s, owner, u.owner)) { const d = dist(u, b); if (d < bd) { bd = d; v = u; } } b.aim = v ? v.id : 0; if (v) v.hp -= dps * P[owner] * (1 + .22 * (s.nations[owner].era - 1)) * dt * .55; }
function siege(s, t, dt, P) {
  const near = {}; let guard = 0; for (const u of s.units) if (dist(u, t) < 6.5) { if (u.owner === t.owner) guard += u.hp / u.max; else if (atWar(s, u.owner, t.owner) && t.owner !== FREE) near[u.owner] = (near[u.owner] || 0) + (UNITS[u.cls].siege || 1) * u.hp / u.max * (u.cls === 'drone' ? .5 : 1); }
  const top = Object.keys(near).sort((a, b) => near[b] - near[a])[0], n = s.nations[t.owner];
  t.siege = top !== undefined;
  if (top === undefined) { t.hold = Math.min(100, t.hold + (n ? .7 + weave(n).R * .012 : 1) * dt); return; }
  // כמה זמן היישוב מחזיק תלוי בחוסן של העם כולו, לא רק בחומה
  const R = weave(n).R, stand = (.5 + R / 55) * (1 + fx(s, n, 'hold')) * (1 + guard * .8 + s.buildings.filter(b => b.owner === t.owner && b.type === 'tower' && dist(b, t) < 10).length * .35);
  t.hold -= near[top] * 1.7 / stand * dt * (P[top] ?? .8);
  if (t.hold <= 0) { if (+top === WILD) { t.hold = 35; const loss = Math.min(n.res.mat * .35, 120), f = Math.min(n.res.food * .35, 120); n.res.mat -= loss; n.res.food -= f; tear(s, t.owner, 'trust', 14, 'ביזה'); s.units = s.units.filter(u => u.owner !== WILD || dist(u, t) > 9); if (!t.owner) say(s, `השודדים בזזו את ${t.name}.`, 'bad', t); } else capture(s, t, +top); }
}
function villages(s, dt) {
  for (const t of s.towns) if (t.owner === FREE) { let best = -1, bv = 0; for (const n of alive(s)) { const d = Math.min(...towns(s, n.id).map(q => dist(q, t))), W = weave(n), v = Math.max(0, W.R - 42) * .012 * (1.6 - Math.min(1.45, d / 34)) * (n.disc.roads ? 1.25 : 1) * (n.dip.includes('war') ? .5 : 1); t.pull[n.id] = Math.min(100, t.pull[n.id] + v * dt); if (t.pull[n.id] > bv) { bv = t.pull[n.id]; best = n.id; } }
    if (bv >= 100) { t.owner = best; t.hold = 90; s.dirty = true; const n = s.nations[best]; n.pop += 5; shift(n, 'community', 5); say(s, `${t.name} בחר להצטרף אל ${PEOPLES[n.p].name}. בלי קרב.`, best ? 'info' : 'good', t); mark(s, `${t.name} בחר להצטרף אל ${PEOPLES[n.p].name}`, best ? 'info' : 'good'); if (!best) s.fx.push({ k: 'join', x: t.x, z: t.z, t: s.t }); } }
}
// חוט שנקרע כמעט לגמרי: התוצאות מגיעות לבד
function collapse(s, dt) {
  for (const n of alive(s)) { const ts = towns(s, n.id); if (n.strand.trust < 14 && ts.length > 1 && rand(s) < .006 * dt) { const t = ts[ts.length - 1]; t.owner = FREE; t.pull = [0, 0, 0, 0]; t.hold = 60; s.dirty = true; for (const b of s.buildings.slice()) if (b.owner === n.id && dist(b, t) < 11) removeB(s, b); n.strand.trust += 14; say(s, `${t.name} פרש מ${PEOPLES[n.p].name}. האמון נגמר.`, n.id ? 'info' : 'bad', t); mark(s, `${t.name} פרש`, 'bad'); } }
}
// ---------- משברים ----------
function shocks(s, dt) {
  if (s.shock) { const q = s.shock; q.left -= dt; if (q.left <= 0) { s.shock = null; strike(s, q); } return; }
  if (s.t < s.nextShock || s.aiStart != null && s.t - s.aiStart > 5) return;
  s.nextShock = s.t + 105 + rand(s) * 55; const era = Math.max(...s.nations.map(n => n.era)), pool = Object.keys(SHOCKS).filter(k => SHOCKS[k].from <= era && k !== s.lastShock), id = pool[Math.floor(rand(s) * pool.length)]; s.lastShock = id;
  const P = s.nations[0], early = own(s, 0, 'news') || P.laws.ledger; s.shock = { id, left: early ? 34 : 15 }; say(s, SHOCKS[id].warn, 'warn');
}
function strike(s, q) {
  const K = SHOCKS[q.id];
  for (const n of alive(s)) { const i = n.id; if (q.id === 'bandits') { const t = towns(s, i)[0], a = rand(s) * 6.28, c = Math.min(6, 2 + Math.floor(s.t / 260)); if (i && rand(s) < .5) continue; const [x, z] = nearestWalk(s.map, clamp(t.x + Math.cos(a) * 17, 3, N - 3), clamp(t.z + Math.sin(a) * 17, 3, N - 3)); for (let k = 0; k < c; k++) { const u = addUnit(s, WILD, ['line', 'range', 'fast'][k % 3], x + k % 3, z + (k / 3 | 0)); u.goal = { x: t.x, z: t.z, ox: k % 3 - 1, oz: 0 }; u.foe = 1; u.hp *= .8; } if (!i) s.fx.push({ k: 'alert', x, z, t: s.t }); continue; }
    let a = K.amount * (.8 + rand(s) * .4); if (q.id === 'drought') { a *= n.disc.canals ? .6 : 1; n.res.food *= .62; } if (q.id === 'plague') { a *= (n.disc.vaccine ? .35 : 1) * (own(s, i, 'clinic') ? .7 : 1); n.pop = Math.max(5, n.pop * (1 - .1 * a / K.amount)); } if (q.id === 'fire') { n.res.mat *= .7; const b = s.buildings.filter(b => b.owner === i && b.type === 'house'); if (b.length > 2) { const h = b[Math.floor(rand(s) * b.length)]; s.fx.push({ k: 'fire', x: h.x, z: h.z, t: s.t }); removeB(s, h); } } if (q.id === 'crash') { n.res.mat *= .72; a *= n.laws.net ? .7 : 1; } if (q.id === 'rumor') a *= own(s, i, 'news') ? .7 : 1; if (q.id === 'blackout') a *= n.disc.backup ? .4 : 1;
    const b0 = weave(n).R; tear(s, i, K.hit, a, K.name); if (!i) { s.fx.push({ k: 'shock', id: q.id, lost: b0 - weave(n).R, t: s.t }); mark(s, K.name, 'bad'); } }
}

// ---------- עידן הבינה המלאכותית ----------
function startAI(s, i) {
  const n = s.nations[i]; n.ai = { cap: 4, safe: 4, share: { cap: 5, safe: 3, good: 2 }, goal: i ? ['profit', 'engagement', 'approval', 'welfare'][Math.floor(rand(s) * 4)] : 'profit', auto: 0, adapt: 0, companion: false, last: -99, compute: 0 };
  if (s.aiStart == null) { s.aiStart = s.t; s.shock = null; mark(s, 'עידן הבינה המלאכותית התחיל בעולם'); } if (!i) s.queue.push({ id: 'goal' });
}
export const topCap = s => Math.max(0, ...s.nations.map(n => n.alive && n.ai ? n.ai.cap : 0));
export const topGap = s => Math.max(0, ...s.nations.map(n => n.alive && n.ai ? n.ai.cap - n.ai.safe : 0));
// מה i יודע על הפער של j: אמצע וטווח טעות
export function estimate(s, i, j) { const A = s.nations[j].ai, n = s.nations[j]; if (!A) return null; const self = i === j; let e = self ? 17 : 34; if (n.laws.transparency) e *= .5; if (n.laws.audit) e *= .6; if (own(s, j, 'institute')) e *= self ? .6 : .85; if (s.council >= 2) e *= .55; if (n.laws.censor || n.laws.lobby) e *= 1.35; const bias = self ? e * .42 : 0, g = A.cap - A.safe; return { cap: self || n.laws.transparency || s.council >= 2 ? A.cap : null, gap: Math.max(0, g - bias), err: e * (A.cap / 100 + .15) }; }
function aiEra(s, dt) {
  if (s.aiStart == null) return; const tr = lawShare(s, 'transparency'), rp = lawShare(s, 'reporting'), hl = lawShare(s, 'humanloop'), age = s.t - s.aiStart; let comp = 0;
  for (const n of alive(s)) { const A = n.ai, i = n.id; if (!A) continue; const labs = s.buildings.filter(b => b.owner === i && b.type === 'lab' && b.left <= 0), staff = labs.reduce((a, b) => a + b.workers, 0), dc = own(s, i, 'datacenter') * n.energy.ratio; A.compute = dc; if (A.companion) comp++;
    const pw = Math.sqrt(staff * (.4 + dc)) * (n.laws.ban ? .12 : 1) * (n.laws.redtape ? .6 : 1), tot = 10, acc = 1 + A.cap / 110;
    // אימות הדדי: מודל שאף אחד לא מבין מואט עד שמבינים אותו
    const held = s.council >= 2 && A.cap - A.safe > 16 ? .5 : 1, q = { cap: held * pw * A.share.cap / tot * .08 * acc * (n.laws.audit ? .94 : 1) * (s.council >= 2 ? .9 : 1), safe: pw * A.share.safe / tot * .062 * acc * (1 + fx(s, n, 'safe') + own(s, i, 'institute') * .22 + (n.laws.audit ? .25 : 0) + (A.goal === 'welfare' ? .1 : 0) + (n.laws.transparency ? .12 : 0)) + Math.min(3, own(s, i, 'institute')) * .008, good: pw * A.share.good / tot * .1 };
    A.rate = q; A.cap = Math.min(FINAL, A.cap + q.cap * dt); A.safe = Math.min(A.cap, A.safe + q.safe * dt); s.benefit += q.good * dt;
    if (s.goods.length < 4 && s.benefit >= 13 * (s.goods.length + 1) * (1 + s.goods.length * .22)) breakthrough(s, i);
    const want = Math.min(88, own(s, i, 'robots') * 17 * (.5 + n.energy.ratio * .5) + (n.disc.agents ? 10 : 0) + A.cap * .22); A.auto += (want - A.auto) * .012 * dt;
    A.adapt = clamp(A.adapt + (.022 + own(s, i, 'maker') * .05 + (has(s, 'tutor') ? .045 : 0) + (n.disc.unions ? .012 : 0)) * dt, 0, A.auto * .92);
    if (A.companion) { n.res.mat += .9 * dt; }
    const gap = A.cap - A.safe; if (A.cap > 22 && s.t - A.last > 45 && rand(s) < dt * .00055 * Math.max(0, gap - 8) * (.5 + A.cap / 100)) incident(s, i, rp);
  }
  const lead = topCap(s), P = s.nations[0], Ws = world(s), com = has(s, 'gather'), drones = s.units.filter(u => u.cls === 'drone').length, wars = alive(s).reduce((a, n) => a + n.dip.filter(d => d === 'war').length, 0) / 2;
  s.shadow = clamp(s.shadow + (lawShare(s, 'ban') * .12 - .015) * dt); s.exposed = clamp(s.exposed - .5 * dt); s.panic = clamp(s.panic - (.09 + s.panic * .004) * dt);
  if (lead > 24) { const g = (.2 + comp * .18 + s.shadow * .0014 + Math.max(0, 60 - Ws.community) * .005 + Math.max(0, 55 - Ws.trust) * .005 + s.cult * .0013) * (1 - .62 * tr) * (1 - s.exposed * .007) * (com ? .55 : 1) - .03 * tr - .012; s.cult = clamp(s.cult + g * dt); }
  { const g = (lead > 62 ? .3 : lead > 36 ? .2 : .05) + Math.min(drones, 24) * .012 + wars * .05 + s.shadow * .0006 - hl * .2 - s.council * .045 - (has(s, 'fusion') ? .045 : 0) - s.tension * .0009; s.tension = clamp(s.tension + g * dt); }
  { const brk = alive(s).filter(n => n.disc.breaker).length / alive(s).length, g = Math.max(0, topGap(s) - 13) * .017 * (lead / 60) * (1 - .35 * brk) - .045 - (s.council >= 2 ? .07 : 0); s.mis = clamp(s.mis + g * dt); }
  const st = (k, lv) => { const c = lv.filter(v => s[k] >= v).length; if (c > (s.seen[k] || 0)) { s.seen[k] = c; s.queue.push({ id: k + c }); } }; st('cult', [16, 44, 74]); st('tension', [30, 56, 80]); st('mis', [24, 52, 78]);
  const once = (k, c) => { if (c && !s.flags[k]) { s.flags[k] = s.t; s.queue.push({ id: k }); } }, A = P.ai;
  if (A) { once('layoffs', P.unemp > 13); once('whistle', A.cap > 32 && A.cap - A.safe > 17); once('fake', lead > 30 && age > 110); once('lonely', s.cult > 26 && age > 150); once('neighbors', s.goods.length >= 2); once('forgot', A.cap > 46); once('watchers', A.cap > 38 && age > 190); once('strike', P.unemp > 30 && P.strand.community < 45); once('swarmsale', own(s, 0, 'robots') && s.tension > 18); }
  if (P.secrets && rand(s) < .0035 * P.secrets * dt) { P.secrets = 0; tear(s, 0, 'trust', 24, 'הסתרה שנחשפה'); s.panic = clamp(s.panic + 20); say(s, 'מה שהסתרתם נחשף. ההסתרה כואבת יותר מהתקלה.', 'bad'); mark(s, 'ההסתרה נחשפה', 'bad'); }
}
function incident(s, i, rp) {
  const n = s.nations[i], A = n.ai, sev = (.6 + rand(s) * .8) * (1 - .5 * rp); A.last = s.t; s.panic = clamp(s.panic + 16 * sev); for (const o of alive(s)) if (o.ai) o.ai.safe = Math.min(o.ai.cap, o.ai.safe + 1.6 * rp + (o === n ? 1.2 : 0));
  if (!i) s.queue.push({ id: 'incident', sev }); else { tear(s, i, 'trust', 12 * sev, 'תקלה במודל'); say(s, `תקלה חמורה במודל של ${PEOPLES[n.p].name}. ${rp > .3 ? 'הפרטים פורסמו לכולם.' : 'הם לא מוכנים לספר מה קרה.'}`, 'warn'); }
}
function breakthrough(s, i) { const g = GOODS[s.goods.length]; s.goods.push({ id: g.id, by: i, t: s.t }); shift(s.nations[i], 'trust', 6); for (const n of alive(s)) shift(n, 'community', 4); if (g.id === 'fusion') s.tension = clamp(s.tension - 10); if (g.id === 'gather') s.cult = clamp(s.cult - 9); say(s, `${PEOPLES[s.nations[i].p].name}: ${g.name}. ${g.text}`, 'good'); mark(s, `פריצת דרך: ${g.name}`, 'good'); s.fx.push({ k: 'good', g: g.id, n: i, t: s.t }); }
export function world(s) { const o = { bread: 0, community: 0, knowledge: 0, trust: 0, shield: 0 }; let p = 0; for (const n of alive(s)) { p += n.pop; for (const k of STRANDS) o[k] += n.strand[k] * n.pop; } for (const k of STRANDS) o[k] /= p || 1; const pops = alive(s).map(n => n.pop); o.plural = clamp((1 - pops.reduce((a, b) => a + (b / p) ** 2, 0)) * 133); return o; }
const end = (s, id, by) => { s.ended = { id, by, t: s.t, goal: id === 'uncontrolled' ? s.nations[by ?? 0].ai?.goal : null }; mark(s, 'סוף'); };
function checkEnd(s, dt) {
  const P = s.nations[0]; if (!P.alive) return end(s, 'fallen'); if (s.aiStart == null) return; const W = world(s);
  if (s.cult >= 100) return end(s, 'beloved'); if (s.tension >= 100) return end(s, 'war');
  const L = alive(s).filter(n => n.ai).sort((a, b) => b.ai.cap - b.ai.safe - a.ai.cap + a.ai.safe)[0]; if (s.mis >= 100 && L.ai.cap > 55) return end(s, 'uncontrolled', L.id);
  s.bad = P.ai && (P.strand.community < 17 || P.strand.bread < 12) ? s.bad + dt : Math.max(0, s.bad - dt); if (s.bad > 45) return end(s, 'superfluous');
  const f = alive(s).find(n => n.ai && n.ai.cap >= FINAL), ok = P.strand.community > 40 && P.strand.trust > 34 && W.community > 34 && W.plural > 30 && s.cult < 62 && s.tension < 74;
  if (f) return f.ai.cap - f.ai.safe > 20 ? end(s, 'uncontrolled', f.id) : end(s, s.cage ? 'cage' : ok ? 'prosperity' : 'hollow', f.id);
  if (s.t - s.aiStart > AGE_LIMIT) end(s, s.cage ? 'cage' : P.strand.community > 34 && W.plural > 25 ? 'peace' : 'hollow');
}
export function choose(s, k) { const e = s.queue.shift(); if (!e) return ''; const o = EVENTS[e.id].options[k], n = s.nations[0], c = o.cost || {}; const er = pay(n, c); if (er) { s.queue.unshift(e); return er; } o.f(s, n, n.ai, e); if (e.id !== 'goal') mark(s, `${EVENTS[e.id].title}: ${o.t}`); return ''; }

// ---------- צעד ----------
export function step(s, bots, dt = TICK) {
  if (s.ended) return s; s.t += dt; s.n = (s.n || 0) + 1;
  for (const b of s.buildings) { if (b.left > 0) { b.left -= dt; if (b.left <= 0) { b.left = 0; if (!b.owner) s.fx.push({ k: 'done', x: b.x, z: b.z, t: s.t }); } } else if (b.train?.length) { const q = b.train[0]; q.left -= dt; if (q.left <= 0) { b.train.shift(); const u = addUnit(s, b.owner, q.cls, b.x + 2, b.z + 1.5); if (q.cls === 'drone') s.tension = clamp(s.tension + .8); if (b.rally) u.goal = { ...b.rally, ox: rand(s) * 2 - 1, oz: rand(s) * 2 - 1 }; } } }
  if (s.n % 5 === 0) { for (const n of alive(s)) economy(s, n.id, dt * 5); villages(s, dt * 5); collapse(s, dt * 5); shocks(s, dt * 5); aiEra(s, dt * 5); drift(s, dt * 5); checkEnd(s, dt * 5); if (s.dirty || s.n % 100 === 0) territory(s); }
  if (s.n % 50 === 0) s.history.push({ t: s.t, w: alive(s).map(n => [n.id, weave(n).R]), cult: s.cult, tension: s.tension, mis: s.mis, cap: s.nations.map(n => n.ai?.cap || 0), safe: s.nations.map(n => n.ai?.safe || 0) });
  if (!s.ended) { combat(s, dt); if (bots && s.n % 12 === 0) for (const n of alive(s)) if (n.id || bots.player) (n.id ? bots.rival : bots.player)(s, n.id); }
  if (s.fx.length > 40) s.fx.splice(0, s.fx.length - 40); return s;
}
function drift(s, dt) { for (const a of alive(s)) for (const b of alive(s)) if (a.id < b.id) { const d = a.dip[b.id], base = d === 'war' ? 8 : 50 + (PEOPLES[a.p].open + PEOPLES[b.p].open - 1) * 9 + (d === 'trade' ? 16 : d === 'pact' ? 32 : 0) + (a.laws.ledger && b.laws.ledger ? 6 : 0) + (a.laws.transparency ? 5 : 0) + (b.laws.transparency ? 5 : 0) + s.council * 7 - (a.taken + b.taken) * 4; rel(s, a.id, b.id, (base - a.rel[b.id]) * .008 * dt); } }
