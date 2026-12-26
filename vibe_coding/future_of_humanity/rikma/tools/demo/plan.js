// השחקן של סרטון ההסבר. הבמאי לוחץ על מה שהקריינות מסבירה, והשאר משוחק כאן, בכללי המשחק הרגילים.
import * as S from '../../js/sim.js';
import { rival, player } from '../../js/bots.js';
export { S };
export const SEED = 7, hold = new Set(), KEEP = ['goal', 'fake', 'govern'], me = player('weaver');
// פעולה מוחזקת שמורה ללחיצה של הבמאי, ולכן השחקן האוטומטי לא מקדים אותו
for (const k of ['discover', 'advance', 'law', 'propose', 'treaty', 'companion']) { const f = S.act[k]; S.act[k] = (s, i, ...a) => i === 0 && hold.has(k) && !S.act.live ? 'מוחזק' : f(s, i, ...a); }
export function step(s, keep = []) { S.step(s, { rival }); if (s.ended || keep.includes(s.queue[0]?.id)) return; if (s.n % 12 === 0 || s.queue.length) me(s, 0); }
