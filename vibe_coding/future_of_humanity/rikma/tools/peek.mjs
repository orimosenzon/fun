// מצב העולם בסוף משחק: node tools/peek.mjs [אסטרטגיה] [משחקים]
import { create, step, lawShare, weave } from '../js/sim.js'; import { rival, player } from '../js/bots.js';
const p = process.argv[2] || 'partial';
for (let g = 0; g < (+process.argv[3] || 5); g++) { const s = create({ seed: 100 + g * 17, people: g % 4 }); while (!s.ended && s.t < 5400) step(s, { rival, player: player(p) });
  console.log(s.ended?.id, 'בינה', (s.t - s.aiStart) | 0, 's', s.nations.map(n => n.alive ? n.ai ? `${n.ai.cap | 0}/${n.ai.safe | 0}` : 'e' + n.era : 'x').join(' '), 'cult', s.cult | 0, 'ten', s.tension | 0, 'mis', s.mis | 0, 'c', s.council, 'tr', lawShare(s, 'transparency').toFixed(2), 'goods', s.goods.length, 'R', s.nations.map(n => weave(n).R | 0).join('/'), 'unemp', s.nations[0].unemp | 0, 'rel', s.nations[0].rel.map(x => x | 0).join('/'), 'war', s.nations.map(n => n.dip.filter(d => d === 'war').length).join('')); }
