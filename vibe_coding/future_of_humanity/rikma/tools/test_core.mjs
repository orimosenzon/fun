// איזון: node tools/test_core.mjs [משחקים לכל אסטרטגיה] [אסטרטגיה]
import { create, step, weave, alive, towns } from '../js/sim.js';
import { rival, player, POLICY } from '../js/bots.js';
import { ENDINGS, STRANDS } from '../js/data.js';
const G = +process.argv[2] || 8, only = process.argv[3], v = process.argv.includes('-v'); let bad = 0; const rate = {};
for (const p of only && POLICY[only] ? [only] : Object.keys(POLICY)) {
  const ends = {}, eras = [], len = []; let good = 0, t0 = Date.now(), ticks = 0;
  for (let g = 0; g < G; g++) {
    const s = create({ seed: 100 + g * 17, people: g % 4 }), at = [0, 0, 0, 0, 0, 0, 0]; let e = 1;
    while (!s.ended && s.t < 5400) { step(s, { rival, player: player(p) }); ticks++; if (s.nations[0].era > e) at[e = s.nations[0].era] = s.t | 0; if (v && g === 0 && s.n % 300 === 0) { const n = s.nations[0]; console.log((s.t | 0) + 's', 'עידן', n.era, 'אנשים', n.pop | 0, 'יישובים', towns(s, 0).length, STRANDS.map(k => n.strand[k] | 0).join('/'), 'אוכל', n.res.food | 0, (n.rate.food || 0).toFixed(1), 'חומר', n.res.mat | 0, (n.rate.mat || 0).toFixed(1), 'ידע', n.res.know | 0, (n.rate.know || 0).toFixed(1), 'עובדים', n.workers, '/', n.jobs, 'יריבים', s.nations.slice(1).map(o => o.alive ? o.era : 'x').join(''), n.ai ? `AI ${n.ai.cap | 0}/${n.ai.safe | 0} auto ${n.ai.auto | 0}-${n.ai.adapt | 0} cult ${s.cult | 0} ten ${s.tension | 0} mis ${s.mis | 0} c${s.council}` : ''); } }
    for (const n of s.nations) for (const k of STRANDS) if (!Number.isFinite(n.strand[k])) { console.log('NaN!', p, g, k); bad++; }
    const id = s.ended?.id || 'timeout'; ends[id] = (ends[id] || 0) + 1; if (ENDINGS[id]?.good) good++; eras.push(at.slice(2)); len.push(s.t / 60);
  }
  rate[p] = good / G; const med = i => { const a = eras.map(e => e[i]).filter(Boolean).sort((a, b) => a - b); return a.length ? a[a.length >> 1] : '-'; };
  console.log(`${p.padEnd(10)} טוב ${(rate[p] * 100).toFixed(0)}%`, JSON.stringify(ends), 'עידנים:', [0, 1, 2, 3, 4].map(med).join(' '), `אורך ${(len.reduce((a, b) => a + b) / G).toFixed(1)} דק׳`, `${((Date.now() - t0) / ticks).toFixed(2)}ms לצעד`);
}
if (!only) { const ok = rate.weaver >= .7 && rate.partial < rate.weaver && rate.racer <= .1 && rate.banner <= .2 && rate.conqueror <= .2 && rate.homesafe < rate.weaver; console.log(ok ? 'האיזון עובד' : 'האיזון לא עובד'); process.exit(ok && !bad ? 0 : 1); }
