/* GuideCore - the audio guide's decisions, with no page under them.
 *
 * guide.js owns the sound, the buttons and the GPS. What is decided from them
 * lives here, so that it can be walked in Node (tests/test_guide.mjs) without
 * a phone and a pair of shoes:
 *
 *   around   which places with a clip are near, nearest first
 *   offer    whether to offer one now, and which
 *   gone     whether the walker has left the place that was offered
 *
 * An item is anything with {id, lat, lng} and, when its pin is only a guess,
 * `approx`. A clip is offered once: `heard` remembers what was listened to or
 * waved away (for a month), `snoozed` what was offered and walked past (for
 * twenty minutes, so the way back offers it again but a pause on a bench does
 * not).
 */
'use strict';

const GuideCore = (() => {

  const RADIUS = 50;                 // metres: this near, a place is "here"
  const RADIUS_APPROX = 70;          // a guessed pin is given more room
  const MAX_ACCURACY = 60;           // a fix worse than this places nobody anywhere
  const AROUND_M = 1500;             // how far "around me" reaches
  const SNOOZE_MS = 20 * 60 * 1000;
  const HEARD_MS = 30 * 24 * 60 * 60 * 1000;

  function distance(a, b) {
    const R = 6371000, rad = Math.PI / 180;
    const dLat = (b.lat - a.lat) * rad, dLng = (b.lng - a.lng) * rad;
    const s = Math.sin(dLat / 2) ** 2 +
      Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(dLng / 2) ** 2;
    return 2 * R * Math.asin(Math.sqrt(s));
  }

  const placed = (it) => it && it.lat != null && it.lng != null;
  const radiusOf = (it) => (it.approx ? RADIUS_APPROX : RADIUS);

  /** Places near `here`, nearest first, as [{item, d}]. */
  function around(here, items, limit = 12, within = AROUND_M) {
    if (!here) return [];
    return items.filter(placed)
      .map((item) => ({ item, d: distance(here, item) }))
      .filter((x) => x.d <= within)
      .sort((a, b) => a.d - b.d)
      .slice(0, limit);
  }

  const fresh = (stamp, now, age) => stamp != null && now - stamp < age;

  /** The place to offer now, as {item, d}, or null. Nothing is offered over a
   *  clip that is playing (`busy`), nor on a fix too vague to say where the
   *  walker is. */
  function offer({ here, accuracy, items, heard = {}, snoozed = {}, now = Date.now(), busy = false }) {
    if (!here || busy) return null;
    if (accuracy != null && accuracy > MAX_ACCURACY) return null;
    const near = items.filter(placed)
      .map((item) => ({ item, d: distance(here, item) }))
      .filter((x) => x.d <= radiusOf(x.item))
      .filter((x) => !fresh(heard[x.item.id], now, HEARD_MS) && !fresh(snoozed[x.item.id], now, SNOOZE_MS))
      .sort((a, b) => a.d - b.d);
    return near[0] || null;
  }

  /** Whether the walker has left an offered place behind: well past its
   *  radius, so that a GPS wobble at the edge does not flick the offer. */
  const gone = (here, item) => !here || !placed(item) || distance(here, item) > radiusOf(item) * 2.5;

  /** Drop what is too old to matter, so the remembered list does not grow for
   *  ever on a phone that walks the moshava every day. */
  function prune(stamps, now = Date.now(), age = HEARD_MS) {
    const out = {};
    Object.keys(stamps || {}).forEach((id) => { if (fresh(stamps[id], now, age)) out[id] = stamps[id]; });
    return out;
  }

  /** 56 -> "0:56", 75.4 -> "1:15". */
  function clock(seconds) {
    const s = Math.max(0, Math.round(seconds || 0));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  }

  return { RADIUS, RADIUS_APPROX, MAX_ACCURACY, AROUND_M, SNOOZE_MS, HEARD_MS,
           distance, radiusOf, around, offer, gone, prune, clock };
})();

if (typeof module !== 'undefined' && module.exports) module.exports = GuideCore;
