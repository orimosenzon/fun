// מעקב אחרי משחק אוטומטי: node tools/trace.mjs [אסטרטגיה] [חברה] [זרע]
import { newGame, step, CID, world, coverage, income, teamCount, compute, lawCount } from '../js/sim.js';
import { rivalAI, STRATEGIES } from '../js/bots.js';
const [st = 'wise', co = 'openai', seed = 5] = process.argv.slice(2), s = newGame(co, +seed), S = STRATEGIES[st], ev = [];
while (!s.ended) { step(s, .1, rivalAI); S.play(s, .1); while (s.queue.length && !s.ended) { ev.push(`${s.t.toFixed(0)}:${s.queue[0].id}`); S.event(s); }
  if (Math.floor(s.t) % 12 === 0 && Math.floor(s.t) !== Math.floor(s.t - .1)) { const w = world(s), f = x => x.toFixed(0); console.log(f(s.t).padStart(3), CID.map(c => { const x = s.companies[c]; return `${f(x.cap)}/${f(x.safe)} $${f(x.money)} n${teamCount(x)} a${x.age}`; }).join(' | '), `\n    jobs${f(w.jobs)} mean${f(w.meaning)} truth${f(w.truth)} cult${f(s.cult)} tens${f(s.tension)} mis${f(s.mis)} panic${f(s.panic)} shadow${f(s.shadow)} trust${f(s.companies[co].trust)} laws ${['transparency', 'reporting', 'humanloop', 'ubi', 'ban', 'bureaucracy'].map(l => lawCount(s, l)).join('/')} council${s.council} goods${s.goods.length} inc${income(s, co).net.toFixed(1)} c${f(compute(s, co))}`); } }
console.log(s.ended, ev.join(' '));
