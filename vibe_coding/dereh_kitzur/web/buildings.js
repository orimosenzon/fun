/* Buildings - the card of a house, or of something planned, under a tap.
 *
 * Two grid layers (layers.js, Ori 23/12/2026): data/buildings.json, every
 * footprint in the moshava with its height (`h`, metres), an estimated number
 * of floors (`f`), its area (`a`, m²) and the designation of the ground it
 * stands on (`u`); and data/planned.json, whose features are of four kinds
 * (`k`): an empty building lot (`lot`), a building line of a plan in process
 * (`line`), a building a plan draws (`new`) and a standing house a plan says
 * goes (`gone`). Since 24/12/2026 the last kind is a layer of its own,
 * data/demolish.json, whose features keep `k: 'gone'`. All three are built by
 * build_buildings.py.
 *
 * As with the parcels and the land uses, a tap makes the feature under the
 * finger the layer's one item and selects it, so it gets the ordinary card. */
const Buildings = (() => {
  'use strict';

  const COMMITTEE = 'https://vaada.phk.org.il/PlaceLotCityPlanSearchResults';
  const XPLAN = 'https://ags.iplan.gov.il/xplan/';
  const files = {};                // url -> promise of Map(id -> feature)

  function load(url) {
    if (!files[url]) {
      files[url] = fetch(url)
        .then((res) => { if (!res.ok) throw new Error(url + ' ' + res.status); return res.json(); })
        .then((doc) => new Map((doc.features || []).map((f) => [f.id, f])))
        .catch((err) => { delete files[url]; throw err; });
    }
    return files[url];
  }

  /** The outer ring of a polygon (the piece under the tap if it came in
   *  pieces), or null for a line. */
  function rings(geometry, at) {
    if (!geometry) return null;
    if (geometry.type === 'Polygon') return geometry.coordinates;
    if (geometry.type !== 'MultiPolygon') return null;
    const inside = (ring, x, y) => {
      let hit = false;
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [xi, yi] = ring[i], [xj, yj] = ring[j];
        if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) hit = !hit;
      }
      return hit;
    };
    const parts = geometry.coordinates || [];
    return (at && parts.find((p) => inside(p[0], at.lng, at.lat)))
      || parts.slice().sort((a, b) => b[0].length - a[0].length)[0] || null;
  }

  function middle(ring) {
    let x = 0, y = 0, n = 0;
    (ring || []).forEach((p) => { x += p[0]; y += p[1]; n += 1; });
    return n ? [x / n, y / n] : null;
  }

  const m2 = (a) => Number(a || 0).toLocaleString('he-IL');

  function houseItem(id, p, shape, at) {
    const mid = middle(shape[0]) || [at.lng, at.lat];
    const floors = Number(p.f) || 1;
    const word = floors === 1 ? 'קומה אחת' : floors === 2 ? 'שתי קומות' : `${floors} קומות`;
    const about = floors <= 2 ? `כ${word}` : `כ-${word}`;
    const key = Layers.BUILDINGS_KEY.find((k) => floors <= k.max) || Layers.BUILDINGS_KEY[0];
    return {
      id: `building-${id}`,
      name: `בניין, ${about}`,
      group: '',
      cats: ['בניין', word, p.u].filter(Boolean),
      photos: [],
      url: `https://www.openstreetmap.org/?mlat=${mid[1].toFixed(6)}&mlon=${mid[0].toFixed(6)}#map=19/${mid[1].toFixed(6)}/${mid[0].toFixed(6)}`,
      geo: { lat: mid[1], lng: mid[0], source: 'buildings' },
      lat: mid[1],
      lng: mid[0],
      place: true,
      color: key.color,
      shape,
      note: `גובה משוער ${String(p.h)} מטר, כלומר ${about}. `
        + (p.a ? `שטח הבניין על הקרקע כ-${m2(p.a)} מ"ר. ` : '')
        + (p.u ? `הוא עומד על קרקע שייעודה ${p.u}. ` : '')
        + 'הגובה הוא הערכה מצילומי לוויין ולא מדידה, ומספר הקומות הוא הגובה '
        + 'חלקי 3.2 מטר. קו המתאר מ-OpenStreetMap או מ-Microsoft.'
    };
  }

  const KIND_NAME = {
    lot: 'מגרש לבנייה שעוד לא נבנה',
    line: 'קו בניין בתכנית שבתהליך',
    new: 'מבנה מוצע בתכנית',
    gone: 'בניין שתכנית קובעת להרוס'
  };

  function planItem(layerId, id, p, geometry, at) {
    const shape = rings(geometry, at);
    // A line has no ring: the card's point is where the finger was.
    const mid = (shape && middle(shape[0])) || [at.lng, at.lat];
    const key = p.k === 'gone'
      ? Layers.DEMOLISH_KEY[p.ok ? 0 : 1]
      : Layers.PLANNED_KEY.find((k) => k.key === p.k) || Layers.PLANNED_KEY[0];
    const plan = p.t ? `תכנית ${p.t}` : '';
    let note, url, linkTitle;
    if (p.k === 'lot') {
      url = `${COMMITTEE}?1=1&PlanID=${encodeURIComponent(p.t || '')}&lot=${encodeURIComponent(p.l || '')}`;
      linkTitle = 'המגרש באתר ההנדסי של הוועדה';
      note = `המגרש מיועד ל${p.use || p.g}, לפי ${plan}${p.l ? `, מגרש ${p.l}` : ''}, `
        + `ושטחו כ-${m2(p.a)} מ"ר. אין עליו היום בניין, לפי קווי המתאר של הבניינים `
        + '(OpenStreetMap ו-Microsoft), ולכן כאן צפוי לקום בניין. ייתכן שכבר נבנה '
        + 'בניין שעוד לא נכנס לנתונים, או שהמגרש משמש חניה או גינה. כמה מותר '
        + 'לבנות בו אומר המידע התכנוני של הוועדה.';
    } else {
      url = p.url || XPLAN;
      linkTitle = 'התכנית במבא"ת';
      const status = p.s ? `סטטוס התכנית: ${p.s}. ` : '';
      const name = p.n ? `"${p.n}". ` : '';
      note = p.k === 'line'
        ? `קו בניין מ${plan}, ${name}${status}קו בניין הוא הגבול שבניין לא יחרוג ממנו, `
          + 'ולכן בתכנית שעוד לא אושרה הוא מסמן איפה ייבנה הבניין החדש. התכנית יכולה '
          + 'עוד להשתנות עד האישור.'
        : p.k === 'new'
          ? `מבנה ש${plan} משרטטת, ${name}${status}`
          : `בניין שעומד היום, ו${plan} קובעת שייהרס. ${name}${status}`
            + 'בדרך כלל זה מפנה מקום לדרך, לשטח ציבורי או לבנייה חדשה. '
            + (p.ok ? 'התכנית אושרה, אבל הריסה בפועל תלויה בביצוע.' : 'התכנית עוד לא אושרה.');
    }
    return {
      id: `${layerId}-${id}`,
      name: KIND_NAME[p.k] || 'מתוכנן',
      group: '',
      cats: [p.k === 'gone' ? 'להריסה' : 'מתוכנן', KIND_NAME[p.k], p.t, p.use].filter(Boolean),
      num: p.l || undefined,
      photos: [],
      url,
      linkTitle,
      geo: { lat: mid[1], lng: mid[0], source: 'planned' },
      lat: mid[1],
      lng: mid[0],
      place: true,
      color: key.color,
      shape: shape || undefined,
      note
    };
  }

  /** A tap landed on a feature of one of the two grids. */
  async function pick(layerId, id, props, at, use) {
    const layer = Layers.byId(layerId);
    if (!layer || id == null) return;
    let f = null;
    try {
      f = (await load(layer.grid)).get(id);
    } catch (err) {
      console.info('דרך קיצור: לא הצלחתי לקרוא את קובץ המבנים', err);
    }
    if (!f) return;
    let it;
    if (layerId === Layers.BUILDINGS_ID) {
      const shape = rings(f.geometry, at);
      if (!shape) return;
      it = houseItem(id, f.properties, shape, at);
    } else {
      it = planItem(layerId, id, f.properties, f.geometry, at);
      if (use && f.properties.k !== 'lot' && typeof LandUse !== 'undefined') {
        it.note += ' ' + LandUse.sentence(use);
      }
    }
    layer.waypoints = [it];
    Layers.refresh(layerId);
    select(it.id, false);
  }

  return { pick };
})();
