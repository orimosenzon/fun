// האם המשחק שבסרטון מתאים לקריינות: node tools/demo/check.mjs [זרעים...]
import { S, SEED, step } from './plan.js';
for (const seed of process.argv.length > 2 ? process.argv.slice(2).map(Number) : [SEED]) {
  const s = S.create({ seed, people: 0 }), era = {}; let join = 0, shock = '', lost = 0, wars = 0; while (!s.ended && s.t < 3000) { const j = s.log.length; step(s); era[s.nations[0].era] ??= s.t | 0; for (const f of s.fx) if (!f.z9) { f.z9 = 1; if (f.k === 'join') join ||= s.t | 0; if (f.k === 'shock') shock += f.id + '@' + (s.t | 0) + '(' + (f.lost | 0) + ') '; } }
  console.log(seed, s.ended?.id, 'סוף', s.t | 0, 'עידנים', Object.values(era).join(' '), 'כפר', join, '|', shock, '| אמנות', s.council, 'חיים', s.nations.filter(n => n.alive).length, 'יישובים', S.towns(s, 0).length, 'אירועים', s.marks.filter(m => m.text.includes('הנאום')).length);
}
