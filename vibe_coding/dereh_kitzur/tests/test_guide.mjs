/* The audio guide's decisions, walked in Node: web/guide_core.js, which has
 * no page under it.
 *
 *     node tests/test_guide.mjs
 *
 * A walker goes down a street past three places with a clip. What is checked
 * is what they would notice: a place is offered when they come near and not
 * before, the nearest of two wins, one that was heard is not offered again,
 * one that was walked past comes back only after a while, a vague fix offers
 * nothing, and nothing is offered over a clip that is playing.
 */
import { createRequire } from 'module';
const require = createRequire(import.meta.url);
const G = require('../web/guide_core.js');

let fails = 0;
const check = (name, ok, detail = '') => {
  console.log((ok ? '  ok   ' : '  FAIL ') + name + (ok ? '' : '   ' + JSON.stringify(detail)));
  if (!ok) fails++;
};

// A street running north: a metre of latitude is 1/111320 of a degree.
const at = (m, east = 0) => ({ lat: 32.47 + m / 111320, lng: 34.97 + east / 93900 });
const items = [
  { id: 'a', name: 'א', ...at(0) },
  { id: 'b', name: 'ב', ...at(200) },
  { id: 'c', name: 'ג', ...at(215), approx: true },
  { id: 'nowhere', name: 'בלי סיכה', lat: null, lng: null }
];
const now = 1_800_000_000_000;

check('distance: 100 m is 100 m', Math.abs(G.distance(at(0), at(100)) - 100) < 0.5, G.distance(at(0), at(100)));

// Coming near.
check('nothing is offered from 120 m', G.offer({ here: at(-120), accuracy: 10, items, now }) === null);
const o1 = G.offer({ here: at(-40), accuracy: 10, items, now });
check('a place 40 m away is offered', o1 && o1.item.id === 'a' && Math.abs(o1.d - 40) < 1, o1);
check('60 m is outside a precise pin', G.offer({ here: at(-60), accuracy: 10, items, now }) === null);
const o2 = G.offer({ here: at(215 + 62), accuracy: 10, items, now });
check('a guessed pin reaches 70 m', o2 && o2.item.id === 'c', o2);
const o3 = G.offer({ here: at(206), accuracy: 10, items, now });
check('of two near places the nearer wins', o3 && o3.item.id === 'b', o3);
check('a place with no pin is never offered and breaks nothing',
  G.offer({ here: at(0), accuracy: 10, items: [items[3]], now }) === null);

// What stops an offer.
check('a vague fix offers nothing', G.offer({ here: at(-10), accuracy: 150, items, now }) === null);
check('a fix with no accuracy is trusted', !!G.offer({ here: at(-10), items, now }));
check('nothing over a clip that is playing', G.offer({ here: at(-10), accuracy: 10, items, now, busy: true }) === null);
check('no position, no offer', G.offer({ here: null, items, now }) === null);

// Memory.
check('a place that was heard is not offered again',
  G.offer({ here: at(-10), accuracy: 10, items, now, heard: { a: now - 3600e3 } }) === null);
check('until a month has gone by',
  !!G.offer({ here: at(-10), accuracy: 10, items, now, heard: { a: now - G.HEARD_MS - 1 } }));
check('one that was walked past waits twenty minutes',
  G.offer({ here: at(-10), accuracy: 10, items, now, snoozed: { a: now - 5 * 60e3 } }) === null);
check('and then comes back',
  !!G.offer({ here: at(-10), accuracy: 10, items, now, snoozed: { a: now - 21 * 60e3 } }));
const o4 = G.offer({ here: at(206), accuracy: 10, items, now, heard: { b: now } });
check('with the nearer one heard, the next is offered', o4 && o4.item.id === 'c', o4);

// Leaving.
check('at the edge the offer holds', G.gone(at(-80), items[0]) === false);
check('well past it, the walker is gone', G.gone(at(-130), items[0]) === true);
check('a guessed pin lets go later', G.gone(at(215 + 150), items[2]) === false && G.gone(at(215 + 180), items[2]) === true);

// Around me.
const near = G.around(at(100), items, 10);
check('around me: nearest first, the unpinned left out',
  near.map((x) => x.item.id).join() === 'a,b,c' && near[0].d <= near[1].d, near.map((x) => [x.item.id, Math.round(x.d)]));
check('around me: a limit is a limit', G.around(at(100), items, 2).length === 2);
check('around me: nothing from the next town', G.around(at(30000), items).length === 0);
check('around me: no position, no list', G.around(null, items).length === 0);

// Small things.
check('clock', G.clock(56) === '0:56' && G.clock(75.4) === '1:15' && G.clock(0) === '0:00' && G.clock(undefined) === '0:00',
  [G.clock(56), G.clock(75.4)]);
const kept = G.prune({ old: now - G.HEARD_MS - 5, fresh: now - 1000 }, now);
check('prune keeps what is fresh only', 'fresh' in kept && !('old' in kept), kept);

console.log(fails ? `\n${fails} נכשלו` : '\nהכול עבר');
process.exit(fails ? 1 : 0);
