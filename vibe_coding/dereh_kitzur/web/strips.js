/* Strips - ground a plan set aside for a path, that is already public, and
 * that nobody can walk through today.
 *
 * Yoav asked for it on 26/12/2026, in the conversation with Claude: the list
 * build_gaps.py works out ("closed" in data/gaps.json), on the map, to go out
 * with and check. It is a layer for the editors only (`private` in layers.js,
 * and see there for what that does and does not hide), so its file is fetched
 * once somebody is known to be one and never by a visitor.
 *
 * Ordinary places and not a grid like the parcels: there are under two hundred
 * of them, and as places they get for free what somebody standing in the
 * street needs - the nearest one first in the list, a route to it, and a photo
 * and a note that are saved for the other editors. The note is left empty here
 * for that: what the data says is on the `address` line, and the note is what
 * was found. */
const Strips = (() => {
  'use strict';

  const FILE = 'data/gaps.json';
  const THROUGH = 'יוצאת לשני הצדדים';
  const BLIND = 'לא יוצאת לשני הצדדים';
  const GROUPS = [
    { name: THROUGH, color: '#e8590c' },
    { name: BLIND, color: '#8d5a97' }
  ];
  const SAVES = 15;                 // m: less than this is inside the error
  let loading = null;

  const n = (x) => Number(x || 0).toLocaleString('he-IL');

  function owner(p) {
    const whole = p.pub >= 0.95 ? '' : ` (${Math.round(p.pub * 100)}% ממנה ציבורית)`;
    return (p.mun >= 0.5 ? 'הקרקע של המועצה' : 'הקרקע של המדינה (רמ"י)') + whole;
  }

  function says(p) {
    const plans = p.plans.filter(Boolean);
    const out = [`${owner(p)}, ומיועדת לשביל${plans.length
      ? ` ב${plans.length > 1 ? 'תכניות' : 'תכנית'} ${plans.join(', ')}` : ''}.`,
    `אורך ${n(p.len)} מ׳, שטח ${n(p.a)} מ"ר.`];
    if (p.save >= SAVES) out.push(`היום הולכים מצד לצד ${n(p.net)} מ׳ ברחובות ובשבילים.`);
    if (p.ends === 1) out.push('רק קצה אחד שלה מגיע לרחוב או לשביל.');
    if (p.ends === 0) out.push('אף קצה שלה לא מגיע לרחוב או לשביל.');
    if (p.built >= 0.02) out.push(`${Math.round(p.built * 100)}% ממנה מתחת לבניין, ואולי זו פלישה.`);
    return out.join(' ');
  }

  function toItem(f) {
    const p = f.properties;
    const many = f.geometry.type === 'MultiPolygon';
    const parts = many ? f.geometry.coordinates : [f.geometry.coordinates];
    const group = GROUPS[p.ends === 2 ? 0 : 1];
    const [lat, lng] = p.at;
    return {
      id: p.id,
      name: p.st ? `ליד ${p.st}` : 'בלי רחוב קרוב',
      group: group.name,
      color: group.color,
      length: p.len,
      kind: p.save >= SAVES ? `חוסכת ${n(p.save)} מ׳ הליכה` : '',
      address: says(p),
      cats: ['רצועה'].concat(p.plans.filter(Boolean)),
      note: '',
      photos: [],
      url: `https://www.google.com/maps/@${lat},${lng},90m/data=!3m1!1e3?hl=iw`,
      geo: { lat, lng, source: 'strips' },
      geoSource: 'strips',
      lat,
      lng,
      place: true,
      shape: parts.slice().sort((a, b) => b[0].length - a[0].length)[0],
      shapes: many ? parts : undefined
    };
  }

  /** Fill the layer, once. Resolves to whether it has anything in it. */
  function load() {
    if (!loading) {
      loading = fetch(FILE, { cache: 'no-cache' })
        .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
        .then((doc) => {
          const layer = Layers.byId(Layers.STRIPS_ID);
          if (!layer) return false;
          layer.waypoints = doc.features
            .filter((f) => f.properties.c === 'closed' && f.properties.id).map(toItem);
          layer.updated = doc.updated;
          Layers.refresh(layer.id);
          return layer.waypoints.length > 0;
        })
        .catch((err) => {
          loading = null;            // the next change of editor asks again
          console.info('דרך קיצור: רצועות לבדיקה לא נטענו', err);
          return false;
        });
    }
    return loading;
  }

  return { load, GROUPS };
})();
