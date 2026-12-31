/* Layers - the map is no longer one dataset.
 *
 * Four kinds of layer share one registry:
 *   trails   the initiative's own shortcuts, plus any further trail layer an
 *            editor has made. A trail carries the id of its layer; the ones
 *            that carry none belong to the initiative's original layer.
 *   network  the moshava's cycling-network plan, existing and proposed
 *   places   points somebody else already wrote up, each carrying that source's
 *            own words, photos and a link back. Two of them: the pardespedia
 *            articles, and the אמנות במושבה festival map.
 *   drafts   trails recorded on this device, held by draft.js
 *   raster   a picture draped over the ground - the tree canopy. It has no
 *            items at all: nothing to list, search or select, only to switch
 *            on and off. The one kind here that is a look at the map rather
 *            than things on it.
 *
 * Everything downstream - the list, the search, the detail pane, navigation -
 * reads from `visibleSegments()` and `visibleWaypoints()`, so turning a layer
 * off removes it from the whole app rather than only from the map.
 *
 * These files are plain scripts with no bundler, so they share one global
 * scope: `map`, `select`, `escapeHtml` and friends come from app.js, which is
 * loaded last and calls in here only after its data has arrived.
 */
'use strict';

const Layers = (() => {

  const list = [];                    // draw order, bottom first
  const index = new Map();            // segment/waypoint id -> {layer, item}
  const feature = new Map();          // item id -> {src, fid} for feature-state
  const shapeFeature = new Map();     // the same, for the layers drawn as areas

  /* Which item the map is lit for. Kept here rather than asked of app.js when
   * needed, because every rebuild of a source has to be able to put the
   * highlight back on its own - see paintHighlight. */
  let litId = null;

  let onChange = () => {};            // set by app.js, re-renders the list

  const byId = (id) => list.find((l) => l.id === id);
  const item = (id) => (index.get(id) || {}).item;
  const layerOf = (id) => (index.get(id) || {}).layer;

  const TRAILS_ID = 'trails';
  const PLACES_ID = 'places';
  const PENDING_ID = 'pending';
  const ART_ID = 'art2026';
  const SHIMUR_ID = 'shimur';
  const MAKOM_ID = 'makom-shamur';
  const PLANS_ID = 'plans';
  const BLOCKS_ID = 'blocks';
  const HOODS_ID = 'hoods';
  const PARCELS_ID = 'parcels';
  const PUBLIC_ID = 'public-land';
  const LANDUSE_ID = 'landuse';
  const OWNERSHIP_ID = 'ownership';
  const CANOPY_ID = 'canopy';
  const HOUTEN_ID = 'houten';
  const HANADIV_ID = 'hanadiv';
  const TREES_ID = 'trees';
  const MARKED_ID = 'marked';
  const DOGS_ID = 'dogparks';
  const STRIPS_ID = 'strips';

  /* The marked trails' key: the four colours of the Israel Trails Committee,
   * each a stripe between two white ones on the ground, and the long trails
   * with marks of their own. build_marked.py writes the same hues. */
  const MARKED_KEY = [
    { name: 'שביל מסומן אדום', dash: true, color: '#e53935' },
    { name: 'שביל מסומן כחול', dash: true, color: '#1e88e5' },
    { name: 'שביל מסומן ירוק', dash: true, color: '#2e9e44' },
    { name: 'שביל מסומן שחור', dash: true, color: '#222222' },
    { name: 'שביל ישראל', color: '#fb8c00', stripe: '#1e88e5' },
    { name: 'שבילים ארוכים אחרים, בסימון משלהם', color: '#8e24aa' }
  ];

  /* The land-use layer's legend: one row per group build_landuse.py files
   * every designation under, in the colours of the planning administration's
   * own renderer. `stripe` is the hatch a mixed or hatched use is drawn with;
   * the rows show the group's commonest look, and a tap on the map gives the
   * exact designation. Keys must match GROUPS in build_landuse.py. */
  const LANDUSE_GROUPS = [
    { key: 'res_a', name: "מגורים א'", color: '#ffff00' },
    { key: 'res_b', name: "מגורים ב'", color: '#ffbf00' },
    { key: 'res_c', name: "מגורים ג' וד'", color: '#ff7f00' },
    { key: 'res', name: 'מגורים, בלי צפיפות בשם', color: '#ffdf7f' },
    { key: 'rural', name: 'משק עזר', color: '#ffdf7f', stripe: '#9e8a4e' },
    { key: 'mixed', name: 'מגורים ושימוש נוסף', color: '#ffdf7f', stripe: '#adadad' },
    { key: 'public', name: 'מבנים ומוסדות ציבור', color: '#cc9966' },
    { key: 'open', name: 'שטח ציבורי פתוח, ספורט ונופש', color: '#bfff00' },
    { key: 'private', name: 'שטח פרטי פתוח', color: '#bfff00', stripe: '#1b5e20' },
    { key: 'trade', name: 'מסחר ותיירות', color: '#adadad' },
    { key: 'work', name: 'תעסוקה ומשרדים', color: '#ff00c5' },
    { key: 'industry', name: 'תעשייה ומלאכה', color: '#cc66cc' },
    { key: 'road', name: 'דרך קיימת או מאושרת', color: '#ccb266' },
    { key: 'newroad', name: 'דרך מוצעת', color: '#ff003f' },
    { key: 'path', name: 'שביל וחניון', color: '#009972' },
    { key: 'farm', name: 'קרקע חקלאית ומבני משק', color: '#7fff7f', stripe: '#4e9e4e' },
    { key: 'nature', name: 'שמורה, יער ונחל', color: '#72994c', stripe: '#465e2f' },
    { key: 'infra', name: 'מתקנים הנדסיים, מסילה ותשתיות', color: '#7f7fff' },
    { key: 'cemetery', name: 'בית עלמין', color: '#ffff00', stripe: '#9e9e00' },
    { key: 'other', name: 'אחר', color: '#848484', stripe: '#515151' }
  ];

  /* The ownership layer's key: the land registry's kinds of owner, as govmap's
   * "סוג בעלות בחלקות רשומות" gives them, with the ground of מקרקעי ישראל that
   * is leased for generations split off by its land use, and קק"ל's forests
   * drawn over them as an outline. Codes and colours must match KINDS and
   * LEASE in build_ownership.py. The state and קק"ל are one row because the
   * registry's published summary makes them one; see the layer's note.
   *
   * `alpha` is how strongly each is filled on the map, and the key mixes its
   * patch with the same share of white, so the key looks like the map does
   * rather than like the colour at full strength (Ori, 21/10/2026: the key
   * did not match the map). Leased ground is next to private ground in colour
   * and in the list, because to whoever lives on it that is what it is like. */
  const OWNERSHIP_KEY = [
    { key: 'm', name: 'המועצה המקומית', color: '#1565c0', alpha: 0.6 },
    { key: 'i', name: 'מקרקעי ישראל: מדינה, קק"ל, רשות הפיתוח (רמ"י)', color: '#d32f2f', alpha: 0.6 },
    { key: 'l', name: 'מקרקעי ישראל בחכירה לדורות (משוער לפי הייעוד)', color: '#fb8c00', alpha: 0.6 },
    { key: 'p', name: 'פרטית', color: '#ffd54f', alpha: 0.65 },
    { key: 'x', name: 'מעורבת: כמה סוגי בעלים בחלקה אחת', color: '#8e24aa', alpha: 0.6 },
    { key: 'o', name: 'אחרת', color: '#6d4c41', alpha: 0.6 },
    { key: 'u', name: 'לא ידוע', color: '#9e9e9e', alpha: 0.6 }
  ];
  const OWNERSHIP_FOREST = '#1b5e20';

  /* The buildings (Ori, 23/12/2026): what stands, coloured by its estimated
   * number of floors, and what the plans mean to build. See
   * build_buildings.py for where each comes from and what it leaves out.
   * `f` is the floors estimate in buildings.json; `k` the kind in planned.json. */
  const BUILDINGS_ID = 'buildings';
  const PLANNED_ID = 'planned';
  /* What the plans say goes (Ori, 24/12/2026): until then one of the four
   * kinds in "planned", where some 290 red outlines were lost among 700 green
   * lots, and "what will disappear" is its own question. data/demolish.json,
   * also from build_buildings.py; `ok` is whether the plan is approved. */
  const DEMOLISH_ID = 'demolish';
  const BUILDINGS_KEY = [
    { max: 1, name: 'קומה אחת', color: '#ffe0b2' },
    { max: 2, name: 'שתי קומות', color: '#ffb74d' },
    { max: 3, name: 'שלוש קומות', color: '#f57c00' },
    { max: 5, name: 'ארבע עד חמש קומות', color: '#c62828' },
    { max: 99, name: 'שש קומות ומעלה', color: '#6a1b9a' }
  ];
  const PLANNED_KEY = [
    { key: 'lot', name: 'מגרש לבנייה שעוד לא נבנה', color: '#00897b', area: true },
    { key: 'line', name: 'קו בניין בתכנית שבתהליך', color: '#e65100', line: true, dash: true },
    { key: 'new', name: 'מבנה מוצע בתכנית', color: '#1565c0', area: true }
  ];
  const DEMOLISH_KEY = [
    { key: 'ok', name: 'בתכנית מאושרת', color: '#c62828', area: true },
    { key: 'proc', name: 'בתכנית שעוד בתהליך', color: '#f57c00', line: true, dash: true }
  ];

  /* Labels (Ori, 23/12/2026): a switch that takes every name off the map -
   * the streets', the basemap's and this app's own. app.js owns the switch
   * and the basemap's labels; this keeps the app's text layers in step with
   * it, including the ones a layer adds later. */
  let labelsOn = true;

  /* The circular route around the moshava, imported from off-road.io. Unlike
   * the rest of that file it is not a plan on paper but a marked route people
   * walk, so it belongs in the opening view rather than behind a toggle. */
  const SOVEV_ID = 'offroad-6177368023236608';

  /* Stored per browser, so a visitor who turns the cycling plan on keeps it on.
   * Only the on/off flags are stored - never the data itself, which is rebuilt
   * from the JSON on every load.
   *
   * The version in the key is how a change of defaults reaches somebody who has
   * been here before: savePrefs writes a flag for every layer at once, so an
   * earlier visitor carries an explicit `false` for a layer that has since
   * become one of the defaults and would never see the change. Bumped 29/8/2026,
   * when the circular route joined the opening view, and again 10/9/2026, when
   * the opening view narrowed to three layers and a returning visitor would
   * otherwise have kept an editor's trail layers switched on. */
  const PREF = 'dk.layers.v3';

  function loadPrefs() {
    try {
      return JSON.parse(localStorage.getItem(PREF) || '{}');
    } catch (err) {
      return {};
    }
  }

  /* A link is the second place a layer choice lives. The address bar always
   * names the layers currently switched on, so copying whatever is up there and
   * sending it to somebody opens the map on that exact combination instead of
   * on their own - which is the only way to say "look at the shortcuts together
   * with the festival" in a message.
   *
   * Only the layers everybody has are named. The drafts on this device and the
   * review queue mean nothing to whoever opens the link, and a link that
   * switched somebody's own recordings off would be a nasty surprise. */
  const URL_KEY = 'layers';
  const shareable = (l) => (l.kind === 'trails' || l.kind === 'network'
    || l.kind === 'places' || l.kind === 'trips' || l.kind === 'waypoints'
    || l.kind === 'raster')
    // A private layer's id in a link would be a hint that it exists, and the
    // link would do nothing for whoever opens it anyway.
    && !l.private;

  /** The layers a link asks for, or null when the URL says nothing about them -
   *  which is the difference between "show none of these" and "use whatever
   *  this browser chose last time". */
  function urlPrefs() {
    const raw = new URLSearchParams(location.search).get(URL_KEY);
    return raw === null ? null : new Set(raw.split(',').filter(Boolean));
  }

  /** Put the current choice back in the address bar, replacing the entry rather
   *  than adding one: the back button belongs to the map, not to a checkbox. */
  function syncUrl() {
    const params = new URLSearchParams(location.search);
    params.set(URL_KEY, list.filter((l) => l.on && shareable(l))
      .map((l) => l.id).join(','));
    // A comma is legal in a query string and URLSearchParams escapes it anyway,
    // which turns a link somebody is about to paste into a message into a wall
    // of %2C. Ours are the only commas here, so it is safe to put them back.
    const query = params.toString().replace(/%2C/g, ',');
    try {
      history.replaceState(null, '', `${location.pathname}?${query}${location.hash}`);
    } catch (err) {
      /* opened straight off the filesystem; the toggles still work */
    }
  }

  /** Both places the choice is kept: this browser, and the link. */
  function savePrefs() {
    const on = {};
    list.forEach((l) => { on[l.id] = l.on; });
    try {
      localStorage.setItem(PREF, JSON.stringify(on));
    } catch (err) {
      /* private mode: the toggles simply do not persist */
    }
    syncUrl();
  }

  /* ---------- registry ---------- */

  function add(layer) {
    layer.segments = layer.segments || [];
    layer.waypoints = layer.waypoints || [];
    list.push(layer);
    return layer;
  }

  /* ---------- the media side-car ----------
   *
   * Every layer but the trails is a file some script rebuilds, so a photo
   * somebody attached cannot be stored inside it. `data/media.json` holds those
   * attachments keyed by item id, and they are merged onto the items here -
   * inside `reindex`, which is the one place every layer's items pass through,
   * on the way in and after every rebuild.
   *
   * `mediaBase` is the item's own list as its source shipped it, kept so that
   * merging twice adds nothing twice. It is also what tells the detail pane
   * where a given picture in the gallery is actually filed: everything before
   * `mediaBase.length` belongs to the source document, everything after it to
   * the side-car, and removing one has to go to the right file.
   */

  let media = { items: {} };

  const setMedia = (doc) => { media = doc && doc.items ? doc : { items: {} }; };

  /** The gallery half of the merge: what the source shipped, then what an
   *  editor attached.
   *
   *  Split out of `merge` because a layer takes this half and not the other
   *  two. A layer's note is its description, written by the script that builds
   *  it or edited in the layer form, and letting the side-car overwrite that
   *  would give one line two owners and no way to tell which won. */
  function mergePhotos(it) {
    if (it.mediaBase === undefined) it.mediaBase = it.photos || [];
    const extra = media.items[it.id] || {};
    it.photos = (extra.photos || []).length
      ? [...it.mediaBase, ...extra.photos] : it.mediaBase;
  }

  function merge(it) {
    mergePhotos(it);
    if (it.linksBase === undefined) it.linksBase = it.links || [];
    const extra = media.items[it.id] || {};

    // Links join rather than replace. A pardespedia place arrives carrying the
    // article's own external links, and an editor adding one more meant to add
    // one more - replacing them would quietly delete the article's. Deduped by
    // address, so attaching a link the source already had shows one.
    it.linksExtra = (extra.links || []).filter(
      (l) => !it.linksBase.some((b) => b.url === l.url));
    it.links = it.linksExtra.length ? [...it.linksBase, ...it.linksExtra]
      : it.linksBase;

    // A note does replace. Unlike a link it is not an item in a list but the
    // one line under the name, and somebody writes one because what the source
    // said was missing or wrong; showing both would show the wrong one too.
    if (it.noteBase === undefined) it.noteBase = it.note || '';
    it.noteExtra = extra.note || '';
    it.note = it.noteExtra || it.noteBase;
  }

  function reindex() {
    index.clear();
    const some = Object.keys(media.items || {}).length > 0;
    list.forEach((layer) => {
      // A layer has a gallery of its own, and it is not a convenience: a video
      // that explains what Houten is explains the *layer*, not any one of its
      // three hundred segments, and before 8/9/2026 there was nowhere to put
      // one. Keyed in the same side-car by the layer's own id, which cannot
      // collide with an item's - an item id is its layer's id and a hash.
      //
      // Not put in `index`, which answers "which item is this", and a layer is
      // not one of its own items.
      if (some || layer.mediaBase !== undefined) mergePhotos(layer);
      layer.segments.forEach((s) => {
        index.set(s.id, { layer, item: s });
        if (some || s.mediaBase !== undefined) merge(s);
      });
      layer.waypoints.forEach((w) => {
        index.set(w.id, { layer, item: w });
        if (some || w.mediaBase !== undefined) merge(w);
      });
    });
  }

  /** An article or a festival entry turned into something the list and the
   *  detail pane can treat like any other point on the map.
   *
   *  The position lives under `geo` in the file, because build_places.py has to
   *  tell a hand-dropped pin from one it guessed off an address, and only ever
   *  overwrite the guesses. The rest of the app just wants lat and lng. */
  function toPlace(raw, colours, fallback) {
    const geo = raw.geo || null;
    return {
      ...raw,
      lat: geo ? geo.lat : null,
      lng: geo ? geo.lng : null,
      unplaced: !geo,
      // `spread` means the builder nudged this off a pile it shared with its
      // neighbours so that all of them stay clickable. The pin is then a few
      // metres from where its source put it, and saying so is the honest thing:
      // "מיקום מקורב" is exactly what it now is.
      approx: !!geo && (geo.source === 'nearby' || geo.source === 'street' || !!geo.spread),
      // A narrower claim than `approx`, and the one the map draws. `spread`
      // moves a pin a few metres and covers half of some layers, so drawing on
      // it would empty out the festival and most of pardespedia over what is a
      // drawing device. These four are the sources that do not know where the
      // place is at all: a street with no house number, a spot mentioned
      // alongside it, a neighbouring parcel. That is worth showing.
      vague: !!geo && ['nearby', 'street', 'neighbour'].includes(geo.source),
      geoSource: geo ? geo.source : null,
      place: true,
      // A source that sorts its places into groups colours them by group. One
      // that does not - the cadastral blocks are all the same kind of thing -
      // takes the layer's own colour, and the purple is the last resort for a
      // place whose group is not in the document's list at all.
      // A place with a colour of its own keeps it: each neighbourhood has one
      // (the wiki's), while its group is only its district.
      color: raw.color || colours[raw.group] || fallback || '#6a1b9a'
    };
  }

  /** One layer of places, from a document shaped like places.json.
   *
   *  Two of these exist and they differ in one way that matters: whose map it
   *  is. The pardespedia places have no coordinates in the wiki at all, so this
   *  app is where their positions are decided and an editor may drag them. The
   *  festival placed its own pins on its own map, and those are not ours to
   *  move - hence `pinnable`, which gates every editing affordance the detail
   *  pane and the layer sheet offer for places.
   *
   *  Each caller also names its source twice over: `linkTitle` for the link at
   *  the head of the detail pane, `sourceLine` for the credit at the foot. */
  function addPlaceLayer(id, doc, opts) {
    if (!doc || !doc.places || !doc.places.length) return null;
    const colours = {};
    (doc.groups || []).forEach((g) => { colours[g.name] = g.color; });
    return add({
      ...opts,
      id,
      kind: 'places',
      pinnable: !!opts.pinnable,
      groups: doc.groups || [],
      waypoints: doc.places.map((p) => toPlace(p, colours, opts.color))
    });
  }

  /* ---------- trips ----------
   *
   * A trip is a continuous route through the moshava that chains shortcuts
   * already on the map together with pieces drawn between them. It is stored
   * as what it is made of and never as what it looks like:
   *
   *     parts: [ {trail:'p52', reversed:true}, {draw:[[lat,lng],…]}, {trail:'p13'} ]
   *
   * so that correcting a shortcut's geometry corrects every trip that walks
   * through it, and so that a trip can say which shortcuts it uses and a
   * shortcut can say which trips pass along it. The price is that a shortcut
   * somebody deletes leaves a hole in every trip built on it, and a hole has
   * to be visible rather than quietly closed with a straight line - hence
   * `missing`, which the detail pane says out loud.
   */

  const TRIPS_ID = 'trips';
  const SPOTS_ID = 'kitzur-spots';
  /* Hazards (29/11/2026): a blocked path, an open pit, a broken step. They
   * arrive in the same `waypoints` array as the spots and are told apart by a
   * `hazard` field naming which kind, so the worker, the export and every
   * older copy of this app go on reading one list. A layer of their own,
   * because "what is in my way" and "what is worth a look" are opposite
   * questions and one of them is urgent. */
  const HAZARDS_ID = 'kitzur-hazards';
  const HAZARD_RED = '#d32f2f';

  /** How far apart two ends may be and still count as the same place. Below
   *  this it is the imprecision of where somebody stopped recording; above it,
   *  it is ground nobody has walked, and the trip editor makes you draw it. */
  const TRIP_GAP_M = 25;

  /** Whether a walk brings you back to where you left the car, which is the
   *  first thing somebody choosing one wants to know.
   *
   *  The threshold has to scale with the walk or it says silly things at both
   *  ends: a flat 150 m calls a 165 m stroll circular because its ends happen
   *  to be near, and would call a twelve-kilometre round trip point-to-point
   *  over a couple of streets. A quarter of the distance, capped, is the rule -
   *  "the ends are close compared to how far you walked". */
  const LOOP_M = 150;
  const isLoop = (path, length) => path.length > 1
    && metres(path[0], path[path.length - 1])
       <= Math.min(LOOP_M, (length != null ? length : pathLength(path)) / 4);

  const DIFFICULTY = [
    { name: 'קל', color: '#2e7d32' },
    { name: 'בינוני', color: '#ef6c00' },
    { name: 'מאתגר', color: '#c62828' }
  ];

  const metres = (a, b) => distance({ lat: a[0], lng: a[1] }, { lat: b[0], lng: b[1] });
  const same = (a, b) => Math.abs(a[0] - b[0]) < 1e-6 && Math.abs(a[1] - b[1]) < 1e-6;

  function pathLength(path) {
    let sum = 0;
    for (let i = 1; i < path.length; i++) sum += metres(path[i - 1], path[i]);
    return Math.round(sum);
  }

  /** A recipe turned into a line, plus what it turned out to be made of.
   *
   *  `lookup` is passed in because this runs against three different sets of
   *  trails: the published ones for a trip on the map, the same for a draft on
   *  this device, and the document being written for one going through the
   *  queue. */
  function resolveTrip(parts, lookup) {
    const find = lookup || ((id) => {
      const it = item(id);
      return it && it.path ? it : null;
    });
    const path = [];
    const uses = [];
    const missing = [];

    (parts || []).forEach((part) => {
      let piece;
      if (part.trail) {
        const seg = find(part.trail);
        if (!seg || !seg.path || seg.path.length < 2) { missing.push(part.trail); return; }
        piece = part.reversed ? seg.path.slice().reverse() : seg.path;
        uses.push({ id: part.trail, name: seg.name, reversed: !!part.reversed });
      } else {
        piece = part.draw || [];
      }
      if (!piece.length) return;
      // Two parts that meet at a point would otherwise store it twice: harmless
      // on the map, wrong in every count and in the length.
      const last = path[path.length - 1];
      const from = last && same(last, piece[0]) ? 1 : 0;
      for (let i = from; i < piece.length; i++) path.push(piece[i]);
    });

    return { path, uses, missing };
  }

  /** One stored trip, presented the way the rest of the app expects a segment. */
  function toTrip(raw, lookup) {
    const { path, uses, missing } = resolveTrip(raw.parts, lookup);
    const length = pathLength(path);
    const colours = {};
    DIFFICULTY.forEach((d) => { colours[d.name] = d.color; });
    return {
      ...raw,
      path,
      uses,
      missing,
      length,
      trip: true,
      group: raw.difficulty || '',
      // A number the walker can plan around. Four km/h is a flat-ground pace
      // and the moshava is flat; anybody who knows better types their own.
      minutes: raw.minutes || Math.round((length / 1000) * 15),
      loop: isLoop(path, length),
      color: raw.color || colours[raw.difficulty] || '#00695c',
      entries: path.length > 1
        ? [{ lat: path[0][0], lng: path[0][1] },
           { lat: path[path.length - 1][0], lng: path[path.length - 1][1] }]
        : []
    };
  }

  /** Every trip in the trails document, resolved against that same document's
   *  shortcuts rather than against the index, which is not built yet. */
  function buildTrips(trails) {
    const segs = new Map((trails.segments || []).map((s) => [s.id, s]));
    return (trails.trips || [])
      .map((t) => toTrip(t, (id) => segs.get(id)))
      .filter((t) => t.path.length > 1);
  }

  /** The map layers a tap can land on and mean "this shortcut" - what the trip
   *  editor asks before deciding a tap was a point it should draw. Drafts are
   *  left out: a trip may only be built out of what is actually on the map. */
  const trailHitLayers = () => list
    .filter((l) => l.kind === 'trails' && l.on && l.id !== 'drafts')
    .map((l) => hitId(l.id))
    .filter((id) => typeof map !== 'undefined' && map && map.getLayer(id));

  /** Switch a layer on from code, as the trip editor does with the shortcuts:
   *  you cannot chain what you cannot see. */
  function turnOn(id) {
    const layer = byId(id);
    if (!layer || layer.on) return false;
    layer.on = true;
    savePrefs();
    applyVisibility();
    onChange();
    return true;
  }

  /** Everything off, in one press.
   *
   *  Switching a layer on is one tick; getting back to a clean map after
   *  looking at four of them is four, spread over four folded categories, and
   *  finding the fourth means remembering which ones you opened.
   *
   *  Everything and not "everything except the shortcuts", tempting as that is:
   *  a button that says all and means most is a button you have to learn. The
   *  shortcuts are one tick away again, and the sheet that opens over an empty
   *  map shows fifteen unticked boxes, which says what happened. */
  function clearAll() {
    const was = list.filter((l) => l.on);
    if (!was.length) return 0;
    was.forEach((l) => { l.on = false; });
    savePrefs();
    applyVisibility();
    onChange();
    render();
    return was.length;
  }

  /** Layers a view preset decides about (modes.js). Not the queue or the
   *  drafts, which are this device's own business; not a private layer, which
   *  only an editor sees and no preset should switch on behind their back. */
  const presettable = (l) => l.kind !== 'pending' && l.kind !== 'drafts' && !l.private;

  /** Exactly these on, every other presettable layer off, in one repaint. */
  function setOnly(ids) {
    const want = new Set(ids);
    list.filter(presettable).forEach((l) => { l.on = want.has(l.id); });
    savePrefs();
    applyVisibility();
    onChange();
    if (!document.getElementById('layer-sheet').hidden) render();
  }

  /** The presettable layers that are on, for telling which preset is showing. */
  const onIds = () => list.filter((l) => presettable(l) && l.on).map((l) => l.id);

  /** The trips that walk along one shortcut, for its detail pane. Deleting a
   *  shortcut is not a local act once a trip is built on it. */
  const tripsUsing = (trailId) => {
    const layer = byId(TRIPS_ID);
    return layer ? layer.segments.filter(
      (t) => (t.uses || []).some((u) => u.id === trailId)) : [];
  };

  /** The trail layers, rebuilt from the document.
   *
   *  `on` comes from a lookup rather than a stored map so the same code serves
   *  the first load, where it reads the browser's preferences, and a reload
   *  after a write, where it reads whatever is currently switched on. */
  /** The layers that come out of trails.json, rebuilt whenever it is rewritten.
   *
   *  Everything added here is stamped `built`, and `resetTrails` throws away
   *  exactly what carries that stamp. It used to throw away `kind === 'trails'`
   *  instead, which is not the same set: the waypoints layer is built here and
   *  is not of that kind, so it survived the cull *and* was created again, and
   *  every publish or photo upload left one more copy of "מקומות של דרך קיצור"
   *  in the sheet. Three uploads, three layers, and switching one off left the
   *  pins on the map because the other two were still drawing them.
   *
   *  A stamp rather than a list of ids, so that a layer added here later cannot
   *  quietly reintroduce the same bug. */
  function buildTrailLayers(trails, isOn) {
    const before = list.length;
    const custom = trails.layers || [];
    const mine = new Set(custom.map((l) => l.id));

    // A trail whose layer was deleted, or which names a layer this app has
    // never heard of, belongs with the initiative's own rather than nowhere.
    const home = (it) => (it.layer && mine.has(it.layer) ? it.layer : TRAILS_ID);

    add({
      id: TRAILS_ID,
      kind: 'trails',
      category: 'trails',
      name: 'דרכי קיצור',
      short: 'קיצור',
      // One colour for all of them. They arrived from My Maps in seven, which
      // was that map's own sorting and meant nothing here, and a shortcut is a
      // shortcut. A trail may still be given a colour of its own from its page,
      // and that stays an exception rather than the rule. Gold, and drawn as a
      // glow (see addLineLayers): the flight mode lights the trails this way
      // and Ori wanted the map to say the same thing (19/9/2026).
      color: theme === 'dark' ? TRAIL_GOLD : TRAIL_GREEN,
      note: 'קיצורי הדרך שמופו על ידי יוזמת דרך קיצור.',
      source: trails.source,
      on: isOn(TRAILS_ID),                 // the point of the app; on unless muted
      // A shortcut is drawn in the layer's colour, full stop. A `color` a
      // segment may still carry in the file - from the years the form
      // preselected one, or set by hand - is dropped here, so nothing can
      // come up purple among the gold (Ori, 19/9/2026, after the first
      // clean-up left four "deliberate" ones and he saw them at once).
      segments: trails.segments.filter((s) => home(s) === TRAILS_ID)
        .map((s) => (s.color ? { ...s, color: '' } : s)),
      waypoints: []                        // they have their own layer, below
    });

    // The initiative's own waypoints, which are not shortcuts at all: a tree, a
    // shelter, a bench, a gap in a fence. They sat inside the shortcuts layer
    // because they arrived in the same file, and that made "show me the
    // shortcuts" mean "show me the shortcuts and eleven other things". Their own
    // layer, switched on by default because that is where they already were.
    add({
      id: SPOTS_ID,
      kind: 'waypoints',
      category: 'places',
      name: 'מקומות של דרך קיצור',
      short: 'מקום קיצור',
      unit: 'מקומות',
      color: '#8d6e63',                    // the colour the pins are drawn in
      note: 'נקודות שהיוזמה סימנה בדרך: עצים, מקלטים, ספסלים, מעברים חסומים. '
        + 'לא שבילים, ולכן לא בשכבת דרכי הקיצור.',
      on: isOn(SPOTS_ID),                  // the caller decides; see init()
      segments: [],
      waypoints: trails.waypoints.filter((w) => home(w) === TRAILS_ID && !w.hazard)
    });

    add({
      id: HAZARDS_ID,
      kind: 'waypoints',
      category: 'places',
      name: 'מפגעים בדרך',
      short: 'מפגע',
      unit: 'מפגעים',
      color: HAZARD_RED,
      note: 'מה שמפריע ללכת: שביל חסום, בור פתוח, מדרגה שבורה, חושך. '
        + 'כל אחד יכול לדווח מהכפתור "הוסף למפה", ומפגע שטופל יורד מהמפה.',
      on: isOn(HAZARDS_ID),
      segments: [],
      waypoints: trails.waypoints.filter((w) => home(w) === TRAILS_ID && w.hazard)
        .map((w) => ({ ...w, color: HAZARD_RED }))
    });

    custom.forEach((l) => add({
      ...l,
      kind: 'trails',
      category: 'trails',
      own: true,                           // made in the app, so it can be edited here
      on: isOn(l.id),
      segments: trails.segments.filter((s) => home(s) === l.id),
      waypoints: trails.waypoints.filter((w) => home(w) === l.id)
    }));

    for (let i = before; i < list.length; i++) list[i].built = true;
  }

  /* What a visitor sees on arrival, before touching anything: the initiative's
   * own shortcuts and the circular route. The cycling plan and the several
   * hundred pardespedia pins are a tap away in the layer sheet, and putting
   * them all on the map at once buries the shortcuts under them. */
  /* One object rather than a dozen positional arguments. It is exactly what
   * `Store.load()` returns, so a document added there arrives here without a
   * call site in between having to be kept in the same order. */
  /** '2026-10-29' -> '29.10.2026', for a layer note; a Date would bring the
   *  time zone into a day that has none. */
  const hebrewDate = (iso) => {
    const [y, m, d] = String(iso || '').split('-');
    return d ? `${+d}.${+m}.${y}` : iso;
  };

  function init(data) {
    const { trails, network, places, art, shimur, makom, plans, blocks,
            publicLand, houten, curitiba, hanadiv, canopy, trees, hoods, dogparks } = data;
    setMedia(data.media);
    const prefs = loadPrefs();
    const link = urlPrefs();
    /** What the link asks for, else what this browser chose, else the default
     *  for a layer nobody has touched.
     *
     *  A link names its layers in full, so it decides both halves: a layer it
     *  leaves out is off even if this browser had it on. `fromLink` is false
     *  for the layers that live on this device only, which no link may touch. */
    const isOn = (id, byDefault, fromLink = true) => (
      link && fromLink ? link.has(id)
        : typeof prefs[id] === 'boolean' ? prefs[id] : byDefault);

    // The shortcuts are the point of the app, and the initiative's own pins are
    // part of the same survey rather than a layer of their own subject, so both
    // arrive on. A trail layer an editor made later does not: it is a sorting
    // of this material that means something to whoever made it, and somebody
    // opening the app for the first time should meet the shortcuts, not
    // somebody else's filing.
    buildTrailLayers(trails, (id) => isOn(id, id === TRAILS_ID || id === SPOTS_ID
      || id === HAZARDS_ID));

    // Walks made of those shortcuts. Off by default like everything else that
    // is not a shortcut, and drawn under them as a wide band rather than over,
    // so that turning it on shows you which shortcuts a walk threads together
    // instead of covering them up.
    add({
      id: TRIPS_ID,
      kind: 'trips',
      category: 'trails',
      name: 'טיולים',
      short: 'טיול',
      unit: 'טיולים',
      color: '#00695c',
      groups: DIFFICULTY,
      note: 'מסלולי הליכה רציפים, שרובם משרשרים קיצורי דרך שכבר על המפה עם '
        + 'קטעים מצוירים ביניהם. הצבע לפי דרגת הקושי. כדי להוסיף טיול צריך '
        + 'ששכבת דרכי הקיצור תהיה דלוקה, כי משרשרים בלחיצה עליהן.',
      on: isOn(TRIPS_ID, false),
      segments: buildTrips(trails)
    });

    (network ? network.layers : []).forEach((l) => add({
      ...l,
      kind: 'network',
      category: 'trails',
      on: isOn(l.id, l.id === SOVEV_ID)    // the rest is planning data, opt-in
    }));

    // Every marked hiking trail in the country (Ori, 17/10/2026): the Israel
    // Trails Committee's red, blue, green and black, and the long trails -
    // שביל ישראל, שביל ישו, שביל הגולן, שביל הים and the rest. From
    // OpenStreetMap, rebuilt every night by build_marked.py into the data
    // repo, so a trail mapped yesterday is here today. Eleven thousand
    // kilometres are not list items: the file is drawn as a grid, fetched
    // only once the layer is on, and a tap makes the trail under the finger
    // the layer's one segment (Marked in app.js), which is what the detail
    // pane, the highlight and navigation work from.
    add({
      id: MARKED_ID,
      kind: 'network',
      category: 'trails',
      name: 'שבילים מסומנים בישראל',
      short: 'שביל מסומן',
      unit: 'שבילים',
      color: '#e53935',
      markedKey: MARKED_KEY,
      segments: [],                        // only the trail last tapped
      waypoints: [],
      grid: (typeof Store !== 'undefined' ? Store.RAW : './') + 'data/marked.json',
      gridStyle: 'marked',
      note: 'כל השבילים המסומנים בארץ: האדומים, הכחולים, הירוקים והשחורים של '
        + 'הוועדה לשבילי ישראל, שבשטח מסומנים בפס צבעוני בין שני פסים לבנים, '
        + 'והשבילים הארוכים בסימון משלהם: שביל ישראל, שביל ישו, שביל הגולן, '
        + 'שביל הים, שביל הסנהדרין, שביל השרון ועוד. הנתונים מ-OpenStreetMap, '
        + 'שם קהילת ישראל הייקינג מעדכנת אותם לפי הסימון בשטח, והשכבה נבנית '
        + 'מהם מחדש בכל לילה. לחיצה על שביל מראה את שמו, את אורכו ומה עוד עובר '
        + 'באותה נקודה. הסימון בשטח קובע: שביל שסומן מחדש בשבוע שעבר אולי עוד '
        + 'לא עודכן כאן.',
      noteLinks: { 'ישראל הייקינג': 'https://israelhiking.osm.org.il/' },
      credit: 'OpenStreetMap · ישראל הייקינג · הוועדה לשבילי ישראל',
      on: isOn(MARKED_ID, false)
    });

    addPlaceLayer(PLACES_ID, places, {
      name: 'מקומות מפרדספדיה',
      category: 'places',
      short: 'מקום',
      color: '#7b1fa2',
      note: 'בתי קפה, גנים, מוסדות ואתרי הנצחה, עם התקציר והתמונה מהערך בוויקי.',
      credit: 'pardespedia.info',
      sourceName: 'פרדספדיה, הוויקי של המושבה',
      sourceLine: 'הטקסט והתמונה מתוך פרדספדיה, הוויקי של המושבה',
      linkTitle: 'הערך המלא בפרדספדיה',
      pinnable: true,                      // the wiki holds no coordinates
      on: isOn(PLACES_ID, false)           // hundreds of pins; opt-in
    });

    // The festival's own map, read once a year by build_art.py. It is a
    // fortnight in the life of the moshava rather than part of its furniture,
    // so it is off until somebody asks for it - but everything in it is within
    // walking distance of everything else, which is the whole point of pairing
    // it with the shortcuts.
    addPlaceLayer(ART_ID, art, {
      name: (art && art.name) || 'אמנות במושבה 2026',
      category: 'places',
      short: 'אמנות',
      color: '#c2185b',
      note: 'סטודיואים פתוחים, תערוכות, מוזיקה ואוכל בפסטיבל אמנות במושבה. '
        + 'הטקסט, התמונות ופרטי הקשר מגיעים מהמפה של הפסטיבל.',
      credit: 'אמנות במושבה · pardesart.co.il',
      sourceName: 'אמנות במושבה',
      sourceLine: 'הטקסט והתמונות מתוך המפה של אמנות במושבה',
      linkTitle: 'הדף המלא באתר הפסטיבל',
      pinnable: false,                     // the festival placed these itself
      on: isOn(ART_ID, false)
    });

    // Three days at the end of October when the moshava opens its living
    // rooms: forty-odd events in twenty-odd houses, studios and yards, read
    // off the festival's own API by build_hanadiv.py. One pin per event and
    // not per venue, because an event is the thing you go to and it has a
    // time; nine at the community centre sit on a ring around it. Positions
    // are the festival's, checked and in a few cases corrected against
    // OpenStreetMap, the cadastre and a second geocoder - see the builder.
    addPlaceLayer(HANADIV_ID, hanadiv, {
      name: (hanadiv && hanadiv.name) || 'אירועי דרך הנדיב',
      category: 'places',
      short: 'דרך הנדיב',
      unit: 'אירועים',
      color: '#f6a11b',
      note: 'האירועים של פסטיבל דרך הנדיב, פסטיבל האירוח הביתי של המושבה: '
        + 'הופעות, סדנאות, הרצאות ושעות סיפור בבתים, בסטודיואים ובחצרות, '
        + (hanadiv && hanadiv.festival
          ? `${hebrewDate(hanadiv.festival.from)} עד ${hebrewDate(hanadiv.festival.until)}. `
          : '') + 'סיכה לכל אירוע, בצבע לפי הסוג. הטקסט והתמונות מהאתר של הפסטיבל.',
      credit: 'פסטיבל דרך הנדיב · hanadiv.org',
      sourceName: 'פסטיבל דרך הנדיב',
      sourceLine: 'הטקסט והתמונות מתוך האתר של פסטיבל דרך הנדיב',
      linkTitle: 'עמוד האירוע באתר הפסטיבל',
      pinnable: false,                     // the festival's addresses, checked by the builder
      on: isOn(HANADIV_ID, false)
    });

    // What the moshava has decided is worth keeping. Two lists rather than
    // one, because they do not mean the same thing: the appendix is the law
    // and מקום שמור is an argument, and merging them would quietly promote
    // somebody's proposal into a statutory grade. Both are off by default -
    // walking routes are what the app is for - and both pair naturally with
    // the shortcuts, which is how you end up walking past a water tower.
    addPlaceLayer(SHIMUR_ID, shimur, {
      name: 'אתרים לשימור: תוכנית המתאר',
      category: 'places',
      short: 'שימור',
      color: '#ef6c00',
      note: 'האתרים שנקבעו לשימור בנספח השימור של תוכנית המתאר הכוללנית: '
        + 'מבנים, מגדלי מים, שדרות עצים ומתחמים היסטוריים. לכל אתר דרגת השימור '
        + 'שנקבעה לו. הצבעים לפי הנרטיב שאליו האתר משויך בנספח. '
        + 'הנספח מוסר גוש וחלקה ולא נקודה, ולכן כל נקודה כאן היא מרכז החלקה '
        + 'ולא המבנה עצמו.',
      credit: 'נספח השימור, תכנית 353-0138586',
      sourceName: 'נספח השימור של תוכנית המתאר הכוללנית',
      sourceLine: 'מתוך נספח השימור של תוכנית המתאר הכוללנית (ד"ר הדס שדר, 2017)',
      linkTitle: 'נספח השימור המלא באתר מנהל התכנון',
      pinnable: false,                     // positions come off the cadastre
      on: isOn(SHIMUR_ID, false)
    });

    addPlaceLayer(MAKOM_ID, makom, {
      name: 'מקום שמור',
      category: 'places',
      short: 'מקום שמור',
      color: '#ad1457',
      note: 'רשימת האתרים של פרויקט מקום שמור, פרויקט התיעוד של אילנה פלדה. '
        + 'הרשימה היא הצעה ואין לה מעמד סטטוטורי, והיא כוללת גם מבנים שלא נכללו '
        + 'בנספח השימור. רוב האתרים עוד לא מוקמו. התמונות מגיעות מהערכים של '
        + 'הפרויקט עצמו, והכיתוב שמתחת לכל אחת הוא הכיתוב שהפרויקט כתב לה, '
        + 'עם הצלם והארכיון שממנו היא הגיעה.',
      credit: 'מקום שמור · makomshamur.com',
      sourceName: 'מקום שמור',
      sourceLine: 'מתוך פרויקט מקום שמור, אילנה פלדה',
      linkTitle: 'הדף באתר מקום שמור',
      pinnable: false,                     // no arrange tool for this one yet
      on: isOn(MAKOM_ID, false)
    });

    // Where a dog may be let off the lead (Ori, 9/12/2026). The pins are the
    // council's: it keeps a map of its fenced dog parks, eleven of them, and
    // nobody knows better where it put a fence. The words are pardespedia's,
    // which describes four of them inside the article of the garden or the
    // neighbourhood each belongs to, and build_dogparks.py pulls each section
    // as it stands. The other seven say only that the council lists them,
    // because that is all anybody has written down. One colour: they are all
    // the same kind of thing.
    addPlaceLayer(DOGS_ID, dogparks, {
      name: 'גינות כלבים',
      category: 'places',
      short: 'גינת כלבים',
      unit: 'גינות',
      color: '#3949ab',
      note: 'שטחים מגודרים שבהם אפשר לשחרר כלב מהרצועה. המיקומים מהמפה של '
        + 'המועצה' + (dogparks && dogparks.map && dogparks.map.asOf
          ? `, שהמידע בה עדכני ל-${dogparks.map.asOf}` : '')
        + '. התיאורים, היכן שיש, מהערכים בפרדספדיה.',
      credit: 'המועצה המקומית · פרדספדיה',
      sourceName: 'פרדספדיה',
      sourceLine: 'המיקום ממפת גינות הכלבים של המועצה, התיאור מפרדספדיה',
      linkTitle: 'הערך בפרדספדיה',
      pinnable: false,                     // the council's own pins
      on: isOn(DOGS_ID, false)
    });

    // Almost two thousand trees in the moshava's public space, each measured
    // and judged one by one in 2018-2019, as pardespedia publishes the survey.
    // Coloured by how each tree was doing, because that is the question a tree
    // guardian walks out with; trees.js lets you colour and filter by anything
    // else the survey recorded. Seven years old, and the note says so before
    // anybody reads a "בריא" as today's verdict. No labels: a species name on
    // every pin would bury the streets.
    if (trees && trees.places) trees.places.forEach((p) => { p.url = p.url || trees.source; });
    addPlaceLayer(TREES_ID, trees, {
      name: (trees && trees.name) || 'עצים: סקר 2018–2019',
      category: 'places',
      short: 'עץ',
      unit: 'עצים',
      color: '#2e7d32',
      labels: false,
      icons: true,                         // little trees, drawn by drawTree
      note: 'כל עץ שנמדד בסקר העצים של המושבה, אוקטובר 2018 עד יולי 2019: מין, '
        + 'גובה, גזע, גיל, מצב בריאות ומה הוא צריך. הצבע לפי מצב העץ בזמן הסקר, '
        + 'וב"סייר העצים" אפשר לצבוע ולסנן לפי כל השאר. זו תמונה של לפני שבע '
        + 'שנים: חלק מהעצים נכרתו מאז, ומצבם של אחרים השתנה.',
      credit: 'סקר העצים 2018–2019 · פרדספדיה',
      sourceName: 'סקר העצים בפרדס חנה-כרכור',
      sourceLine: 'הנתונים מתוך סקר העצים 2018–2019, כפי שפורסם בפרדספדיה',
      linkTitle: 'הסקר המלא בפרדספדיה',
      pinnable: false,                     // the survey's own coordinates
      on: isOn(TREES_ID, false)
    });

    // What somebody is trying to build here. Unlike everything else on this map
    // it is about the future rather than the ground, and unlike the conservation
    // layers it changes every few weeks - a plan moves from one stage to the
    // next, and the fortnight it spends open to objections is the only stretch
    // when a resident can do anything about it. Drawn as areas, because a plan
    // is an area: the blue line is most of what it says.
    addPlaceLayer(PLANS_ID, plans, {
      name: 'תכניות בתהליך',
      category: 'other',
      short: 'תכנית',
      unit: 'תכניות',
      labels: false,                       // see addPlaceLayers
      color: '#01579b',
      note: 'תכניות בנייה שנמצאות בהליך תכנוני בפרדס חנה-כרכור, מהגשה ועד '
        + 'אישור, לפי מאגר מנהל התכנון. הצבע לפי השלב, והכהה שבהם הוא ההפקדה, '
        + 'התקופה שבה אפשר להגיש התנגדות. הגבול הוא הקו הכחול של התכנית. '
        + 'תכניות שכבר אושרו ותיקים שנסגרו אינם בשכבה הזאת.',
      credit: 'מנהל התכנון · Xplan',
      sourceName: 'מנהל התכנון',
      sourceLine: 'מתוך מאגר התכניות המקוונות של מנהל התכנון',
      linkTitle: 'התכנית המלאה במבא"ת',
      pinnable: false,                     // the boundary comes off the register
      on: isOn(PLANS_ID, false)
    });

    // What a plan takes off each parcel - so many square metres for a road, so
    // many for a path, for a שצ"פ - is the one thing about it nobody publishes
    // as a table, and it is what a resident standing on the parcel wants to
    // know. GoInfo works it out per plan by crossing the plan's own land-use
    // sheet with the cadastre, on request, for any plan number. One link on
    // each plan, then, rather than a layer of our own: it is their computation
    // and it runs live. Added here and not in build_plans.py because it is not
    // a fact about the plan but a tool for reading one, and because the plans
    // document is published to the data repo separately from this app.
    const plansLayer = byId(PLANS_ID);
    if (plansLayer) plansLayer.waypoints.forEach((p) => {
      if (!p.num) return;
      p.links = [...(p.links || []), {
        title: 'כמה נגרע מכל חלקה לדרך, לשביל ולשצ"פ',
        url: 'https://goinfo.co.il/hafkaot-map.html?plan=' + encodeURIComponent(p.num)
      }];
    });

    // The reference grid the planning layer's names are written in. Every plan
    // is called after a block and a parcel - "תוספת זכויות בניה בגוש 10105
    // חלקה 203" - and without this there is no way to find out from the map
    // which block you are standing in. Dashed, because a block boundary is a
    // line in a register and not a thing you can walk into.
    addPlaceLayer(BLOCKS_ID, blocks, {
      name: 'גושים',
      category: 'other',
      short: 'גוש',
      unit: 'גושים',
      color: '#8d6e63',
      dash: true,                          // drawn as a grid: outline, no fill
      dots: false,                         // the outline is the block, not a point
      note: 'גבולות הגושים של הקדסטר הארצי, עם מספר הגוש. שמות התכניות בשכבת '
        + 'התכניות מפנים לגוש ולחלקה, וזו הדרך למצוא אותם על הקרקע. '
        + 'החלקות עצמן אינן כאן: יש מעל עשרת אלפים מהן במושבה.',
      credit: 'הקדסטר הארצי · govmap',
      sourceName: 'הקדסטר הארצי',
      sourceLine: 'גבולות הגושים מתוך הקדסטר הארצי, govmap',
      linkTitle: 'govmap',
      pinnable: false,                     // the boundary comes off the cadastre
      on: isOn(BLOCKS_ID, false)
    });

    // The neighbourhoods (Ori, 21/11/2026): the division Irit Rotem drew and
    // pardespedia adopted the same day, in the colours of the wiki's map so
    // the two read as one. build_hoods.py writes it from pardespedia's own
    // file. Unlike the plans, these tile the town and do not overlap, so they
    // are drawn as `area`: a fill strong enough to tell them apart and the
    // name written large across each, the way a map of districts looks. A tap
    // anywhere inside opens it: its neighbours and the shortcuts in it, as
    // buttons to go on to (hoodBlock in app.js).
    addPlaceLayer(HOODS_ID, hoods, {
      name: 'שכונות',
      category: 'places',
      short: 'שכונה',
      unit: 'שכונות',
      color: '#5d574b',
      area: true,
      dots: false,
      note: 'החלוקה החדשה של המושבה ל-16 שכונות, תשע בפרדס חנה ושבע בכרכור, '
        + 'כפי ששורטטה בנובמבר 2026 ונכנסה לפרדספדיה, באותם צבעים כמו המפה שם. '
        + 'לחיצה על שכונה מראה את השכונות הגובלות בה ואת דרכי הקיצור שעוברות בה, '
        + 'ומקשרת לערך שלה בפרדספדיה.',
      credit: 'פרדספדיה · חלוקת השכונות של עירית רותם',
      sourceName: 'פרדספדיה',
      sourceLine: 'הערך בפרדספדיה',
      linkTitle: 'פרדספדיה',
      pinnable: false,
      on: isOn(HOODS_ID, false)
    });

    // The parcels inside those blocks: all 9,126 of them, tiling the moshava.
    // They do not go through this file's item machinery - 9,126 list rows made
    // the list and the search unusable - but are drawn as a grid of their own
    // straight from data/parcels.json (build_parcels.py), which MapLibre
    // fetches and parses in its worker, and only once the layer is switched
    // on. A parcel becomes an ordinary item of this layer when it is tapped,
    // so the detail pane and the highlight work as for anything else. See
    // `grid` below and Parcels in app.js.
    //
    // It earns its complication: a plan is written in blocks and parcels, and
    // "גוש 10102 חלקה 109" is a sentence a resident can do nothing with until
    // they can see which plot on their street that is.
    add({
      id: PARCELS_ID,
      kind: 'places',
      category: 'other',
      name: 'חלקות',
      short: 'חלקה',
      unit: 'חלקות',
      color: '#5d4037',
      dash: true,                          // a reference grid, like the blocks
      dots: false,
      labels: false,                       // the number is in the detail pane
      groups: [],
      waypoints: [],                       // only the parcel last tapped
      grid: 'data/parcels.json',
      note: 'כל 9,126 החלקות של המושבה מהקדסטר הארצי, בכל רמות הזום. מספרי '
        + 'החלקות מופיעים כשמתקרבים, ולחיצה בכל נקודה אומרת באיזה גוש ובאיזו '
        + 'חלקה היא נמצאת. גוש וחלקה הם השפה שבה כתובות התכניות, וזו הדרך '
        + 'לראות על הקרקע על מה בדיוק תכנית מדברת. חלקות שחלה עליהן תכנית '
        + 'שפתוחה עכשיו להתנגדות צבועות באדום זוהר, ולחיצה עליהן אומרת עד מתי '
        + 'ואיפה מגישים.',
      credit: 'הקדסטר הארצי · govmap · מינהל התכנון',
      sourceName: 'הקדסטר הארצי',
      sourceLine: 'גבולות החלקות מתוך הקדסטר הארצי, govmap',
      linkTitle: 'govmap',
      pinnable: false,
      on: isOn(PARCELS_ID, false)
    });

    // What every piece of ground in the moshava is designated for, in the
    // colours of a תשריט (Ori, 1/10/2026). The local committee's compilation of
    // all its plans, old ones included, with the national register's newer
    // plans over it - see build_landuse.py. A grid like the parcels: ten
    // thousand polygons are not list items, the file is fetched only once the
    // layer is on, and a tap makes the one under the finger an item (LandUse
    // in app.js).
    add({
      id: LANDUSE_ID,
      kind: 'places',
      category: 'other',
      name: 'ייעודי קרקע',
      short: 'ייעוד',
      unit: 'תאי שטח',
      color: '#0d47a1',                    // the outline of the cell tapped
      dots: false,
      labels: false,
      groups: [],
      landuseGroups: LANDUSE_GROUPS,
      waypoints: [],                       // only the cell last tapped
      grid: 'data/landuse.json',
      gridStyle: 'landuse',
      note: 'לכל חלקת קרקע במושבה, הייעוד שהתכנית התקפה קבעה לה, בצבעים של '
        + 'תשריט: צהוב למגורים, חום למבני ציבור, ירוק לשטח ציבורי פתוח, אדום '
        + 'לדרך מוצעת. המקור הוא הקומפילציה של הוועדה המקומית, שמאחדת את כל '
        + 'התכניות, גם הישנות שאינן במאגר המקוון, ומעליה תכניות חדשות ממנהל '
        + 'התכנון שעוד לא נכנסו אליה. ייעוד הוא מה שהתכנית קובעת, לא מי '
        + 'הבעלים ולא היתר להיכנס. בתכניות הישנות רחובות קיימים רבים עדיין '
        + 'מסומנים "דרך מוצעת". הפסים הירוקים הכהים על שטח פרטי פתוח הם '
        + 'תוספת שלנו: בתשריט הוא באותו צבע כמו שצ"פ. לחיצה על שטח אומרת מה '
        + 'הייעוד, לפי איזו תכנית ובאיזה מגרש, ומקשרת לאתר ההנדסי של הוועדה.',
      credit: 'הוועדה המקומית פרדס חנה-כרכור · מינהל התכנון',
      sourceName: 'הוועדה המקומית לתכנון ובנייה',
      sourceLine: 'ייעודי הקרקע מהקומפילציה של הוועדה המקומית, ומהמאגר המקוון של מנהל התכנון',
      linkTitle: 'המגרש באתר ההנדסי של הוועדה',
      pinnable: false,
      on: isOn(LANDUSE_ID, false)
    });

    // Who owns the ground (Ori, 20/10/2026): every registered parcel coloured
    // by the land registry's kind of owner, off govmap's ownership layer, and
    // קק"ל's forests outlined over them - see build_ownership.py. A grid like
    // the parcels, whose outlines it shares; a tap makes the parcel under the
    // finger an item (Ownership in app.js).
    add({
      id: OWNERSHIP_ID,
      kind: 'places',
      category: 'other',
      name: 'בעלות קרקע',
      short: 'בעלות',
      unit: 'חלקות',
      color: '#263238',                    // the outline of the parcel tapped
      dots: false,
      labels: false,
      groups: [],
      ownershipKey: OWNERSHIP_KEY,
      waypoints: [],                       // only the parcel last tapped
      grid: 'data/ownership.json',
      gridStyle: 'ownership',
      note: 'מי הבעלים הרשום של כל חלקה במושבה, לפי פנקסי המקרקעין (הטאבו): '
        + 'כחול לקרקע של המועצה, אדום למקרקעי ישראל, צהוב לפרטית, סגול '
        + 'לחלקה שיש בה כמה סוגי בעלים. "מקרקעי ישראל" הם שלושה בעלים שרמ"י '
        + 'מנהלת יחד: המדינה, קק"ל ורשות הפיתוח. הסיכום שהמדינה מפרסמת לא '
        + 'מפריד ביניהם, ולכן גם המפה לא. את הבעלים המדויק נותן רק נסח טאבו. '
        + 'מקרקעי ישראל שרובם באזור מגורים, מסחר או תעסוקה צבועים כתום, '
        + 'בין הצהוב של הפרטית לאדום של המדינה: קרקע כזאת רמ"י מחכירה לדורות למי שגר או עובד עליה, '
        + 'ובפועל היא קרובה לפרטית. זו הערכה לפי הייעוד, כי רשימת החכירות '
        + 'לא מתפרסמת. '
        + 'בקו ירוק מקווקו: יערות שקק"ל מנהלת, שזה ניהול ולא בהכרח בעלות. '
        + 'דרכים ושבילים שעוד לא נרשמו כחלקה נשארים בלי צבע. לחיצה על חלקה '
        + 'אומרת מי הבעלים, מה השטח הרשום ואיך מזמינים נסח.',
      credit: 'הרשות לרישום והסדר זכויות במקרקעין · govmap · קק"ל',
      sourceName: 'פנקסי המקרקעין',
      sourceLine: 'סוג הבעלות בחלקות הרשומות, מהשכבה של govmap; יערות קק"ל מהשירות הפתוח של קק"ל',
      linkTitle: 'הזמנת נסח טאבו',
      pinnable: false,
      on: isOn(OWNERSHIP_ID, false)
    });

    // The buildings that stand (Ori, 23/12/2026): every footprint in the
    // moshava, coloured by an estimated number of floors. A grid like the
    // parcels; a tap makes the house under the finger an item (Buildings in
    // buildings.js). The same file draws the plain footprints of the street
    // map, which are on whatever this layer is set to (app.js).
    add({
      id: BUILDINGS_ID,
      kind: 'places',
      category: 'other',
      name: 'מבנים קיימים',
      short: 'מבנים',
      unit: 'מבנים',
      color: '#263238',
      dots: false,
      labels: false,
      groups: [],
      buildingsKey: BUILDINGS_KEY,
      waypoints: [],
      grid: 'data/buildings.json',
      gridStyle: 'buildings',
      note: 'כל הבניינים שעומדים במושבה, כעשרת אלפים, צבועים לפי מספר הקומות '
        + 'המשוער: מבית חד-קומתי בצבע בהיר ועד בניין של שש קומות ומעלה בסגול. '
        + 'הוועדה המקומית לא מפרסמת כרגע את שכבת המבנים שלה: ב-GIS שלה כתוב '
        + 'ש"חלק מהשכבות לא זמינות בשל המצב הבטחוני". לכן קווי המתאר באים '
        + 'מ-OpenStreetMap ומ-Microsoft, והגובה הוא הערכה מצילומי לוויין '
        + '(GHSL ו-GlobalBuildingAtlas), אותם נתונים שבונים את המושבה בתלת-ממד. '
        + 'מספר הקומות הוא הגובה חלקי 3.2 מטר, ולכן הוא הערכה ולא נתון רשמי. '
        + 'בניינים שנבנו בשנתיים האחרונות עלולים לחסור. לחיצה על בניין אומרת '
        + 'את הגובה, את שטח הקרקע שלו ועל איזה ייעוד הוא עומד.',
      credit: 'OpenStreetMap · Microsoft Building Footprints · GHSL · GlobalBuildingAtlas',
      sourceName: 'פרדס חנה תלת-ממד',
      sourceLine: 'קווי המתאר מ-OpenStreetMap ומ-Microsoft, הגבהים מכוילים מ-GHSL ומ-GlobalBuildingAtlas',
      linkTitle: 'הבניין ב-OpenStreetMap',
      pinnable: false,
      on: isOn(BUILDINGS_ID, false)
    });

    // What the plans mean to build (Ori, 23/12/2026). There is no public list
    // of buildings to come, so it is put together (build_buildings.py): lots
    // designated for building with nothing on them, the building lines of
    // plans still in process, the few buildings a plan draws, and the houses
    // that stand where an approved plan says they go.
    add({
      id: PLANNED_ID,
      kind: 'places',
      category: 'other',
      name: 'מבנים מתוכננים',
      short: 'מתוכנן',
      unit: 'פריטים',
      color: '#004d40',
      dots: false,
      labels: false,
      groups: [],
      plannedKey: PLANNED_KEY,
      waypoints: [],
      grid: 'data/planned.json',
      gridStyle: 'planned',
      note: 'איפה עומדים לקום בניינים חדשים. אין מקור ציבורי שמפרט "בניינים '
        + 'מתוכננים": מאגר בקשות ההיתר של הוועדה המקומית סגור לשליפה, ושכבות '
        + 'המבנים שלה מושבתות. לכן השכבה מורכבת משלושה דברים שכן מתפרסמים. '
        + 'בירוק: מגרש שהתכנית התקפה מייעדת לבנייה (מגורים, מבני ציבור, מסחר, '
        + 'תעסוקה) ואין עליו היום בניין, לפי הקומפילציה של הוועדה מול קווי המתאר '
        + 'של הבניינים. שם ייבנו הבתים הבאים, אבל בניין שהושלם לאחרונה יכול להשאיר '
        + 'מגרש "ריק". בכתום מקווקו: קווי הבניין של תכניות שעוד בתהליך, מהמאגר '
        + 'של מנהל התכנון. זה התחום שבו מותר יהיה לבנות. בכחול: מבנה שתכנית '
        + 'משרטטת במפורש. הבניינים שתכניות קובעות להרוס הם שכבה משלהם, '
        + '"מבנים להריסה". לחיצה אומרת מה הייעוד, לפי איזו תכנית, ומקשרת אליה.',
      credit: 'מינהל התכנון (Xplan) · הוועדה המקומית פרדס חנה-כרכור',
      sourceName: 'מינהל התכנון',
      sourceLine: 'קווי בניין ומבנים מהמאגר המקוון של מנהל התכנון; מגרשים מהקומפילציה של הוועדה המקומית',
      linkTitle: 'התכנית',
      pinnable: false,
      on: isOn(PLANNED_ID, false)
    });

    add({
      id: DEMOLISH_ID,
      kind: 'places',
      category: 'other',
      name: 'מבנים להריסה',
      short: 'להריסה',
      unit: 'מבנים',
      color: '#b71c1c',
      dots: false,
      labels: false,
      groups: [],
      plannedKey: DEMOLISH_KEY,
      waypoints: [],
      grid: 'data/demolish.json',
      gridStyle: 'demolish',
      note: 'בניינים שעומדים היום, ותכנית קובעת שייהרסו: כ-290 בכל המושבה, מתוך '
        + 'כ-94 תכניות. בדרך כלל זה מפנה מקום לדרך, לשטח ציבורי או לבנייה חדשה, '
        + 'ולפעמים זה רק מחסן או תוספת. באדום: התכנית אושרה. בכתום מקווקו: התכנית '
        + 'עוד בתהליך ויכולה להשתנות. גם תכנית מאושרת לא אומרת שההריסה קרובה: '
        + 'היא תלויה בביצוע, ובתכניות ישנות היא מחכה לפעמים עשרות שנים. '
        + 'הסימון מגיע מתשריטי התכניות במאגר של מנהל התכנון, ונשארו רק סימונים '
        + 'שבמקומם עדיין עומד בניין, לפי קווי מתאר שבחלק מהמקומות הם בני כמה שנים. '
        + 'לחיצה על בניין אומרת לפי איזו תכנית ומקשרת אליה.',
      credit: 'מינהל התכנון (Xplan)',
      sourceName: 'מינהל התכנון',
      sourceLine: '"מבנה להריסה" מתשריטי התכניות במאגר המקוון של מנהל התכנון',
      linkTitle: 'התכנית',
      pinnable: false,
      on: isOn(DEMOLISH_ID, false)
    });

    // Public ground a plan meant for a path and nobody can walk through (Yoav,
    // 26/12/2026): a list to go out with, for the editors. Empty until one is
    // known to be here; strips.js fetches it then and fills it. No link may
    // switch it, as no link names it, so the choice is this browser's alone.
    add({
      id: STRIPS_ID,
      kind: 'places',
      category: 'trails',
      private: true,
      bold: true,
      name: 'רצועות לבדיקה בשטח',
      short: 'רצועה',
      unit: 'רצועות',
      color: '#e8590c',
      labels: false,
      groups: typeof Strips !== 'undefined' ? Strips.GROUPS : [],
      waypoints: [],
      note: 'קרקע ציבורית שתכנית ייעדה לשביל, ולפי הנתונים אין בה היום מעבר. '
        + 'זו רשימה לצאת איתה לשטח, לא שבילים קיימים. מצאת מעבר פתוח? הקלט אותו '
        + 'כרגיל. חסום? אפשר להוסיף לרצועה תמונה והערה, והן נשמרות לכל העורכים. '
        + 'החישוב לא רואה גדרות, והחיסכון בהליכה הוא מול הרחובות והשבילים שכבר '
        + 'במפה. רצועה שממופה בה שביל יורדת מהרשימה בחישוב הבא.',
      credit: 'ייעודי הקרקע של הוועדה המקומית ו-Xplan · פנקסי המקרקעין · OpenStreetMap',
      sourceName: 'חישוב של דרך קיצור',
      sourceLine: 'הצלבה של ייעודי הקרקע, הבעלות הרשומה והדרכים שאפשר ללכת בהן',
      linkTitle: 'תצלום אוויר בגוגל',
      pinnable: false,
      on: isOn(STRIPS_ID, false, false)
    });

    // Which ground is public, which is the question every shortcut eventually
    // runs into: a path across a שצ"פ is a path across land set aside for it,
    // and the same line across somebody's plot lasts as long as they put up
    // with it. Areas with no dots and no labels - the polygon *is* the answer,
    // and three hundred and seventy-seven names across the moshava would bury
    // the streets under text.
    addPlaceLayer(PUBLIC_ID, publicLand, {
      name: 'שטחים ציבוריים',
      category: 'other',
      short: 'ייעוד',
      unit: 'תאי שטח',
      labels: false,
      dots: false,
      color: '#2e7d32',
      note: 'ייעודי הקרקע הציבוריים לפי התכניות המאושרות במאגר מנהל התכנון: '
        + 'שצ"פ, מבני ציבור, דרכים ושבילים, שמורות וחניונים. הכתום הוא ההפך - '
        + 'שטח פרטי פתוח, שנראה כמו שצ"פ ואיננו. '
        + 'ייעוד הוא מה שהתכנית קובעת שהקרקע מיועדת לו, ולא מי הבעלים שלה '
        + 'ולא היתר להיכנס אליה. '
        + 'שטח שאינו צבוע אינו בהכרח פרטי: על חלק גדול מהמושבה חלות תכניות '
        + 'ישנות שאינן במאגר המקוון, ושם פשוט אין תשובה.',
      credit: 'מנהל התכנון · ייעודי קרקע',
      sourceName: 'מנהל התכנון',
      sourceLine: 'ייעודי קרקע מאושרים, מתוך מאגר התכניות המקוונות של מנהל התכנון',
      linkTitle: 'התכנית שקבעה את הייעוד, במבא"ת',
      pinnable: false,                     // the outline comes off the register
      on: isOn(PUBLIC_ID, false)
    });

    // What is over your head rather than under your feet. Every tree canopy in
    // the moshava, as the Survey of Israel's model outlined it off the 2021
    // aerial photographs, drawn as a picture at about four metres a pixel -
    // which is what it is, and thousands of polygons would only pretend
    // otherwise. For somebody choosing between two shortcuts in August this is
    // the layer that decides. It has no items: nothing to list, nothing to
    // select, a green you switch on and look at. build_canopy.py writes it,
    // as a small pyramid of tiles - see there for why not one image.
    if (canopy && canopy.tiles && canopy.bounds) add({
      id: CANOPY_ID,
      kind: 'raster',
      category: 'other',
      name: canopy.name || 'צל עצים',
      short: 'צל',
      color: canopy.color || '#1b5e20',
      // Relative to the page, as build_canopy.py wrote it; MapLibre fetches
      // tiles by absolute address, and resolving here rather than trusting
      // the fetch to means the same files whatever the page's own URL is.
      // The page's own folder and then the template as it is: `new URL` on
      // the template itself would escape the braces and MapLibre would ask
      // for a file literally called %7Bz%7D.
      tiles: new URL('.', location.href).href + canopy.tiles,
      tileSize: canopy.tileSize || 512,
      minzoom: canopy.minzoom,
      maxzoom: canopy.maxzoom,
      // Not `bounds`: that field is the sheet's cue to fly to a layer that
      // lives somewhere else, and this one lives here.
      tileBounds: canopy.bounds,
      stats: canopy.stats || {},
      note: 'חופות העצים של המושבה, כפי שמודל של המרכז למיפוי ישראל סימן אותן '
        + 'על צילומי האוויר של 2021, בדיוק של כארבעה מטרים. הירוק הוא צל: '
        + 'שביל שעובר בתוכו מוצל, ושביל שלא, לא. עצים שניטעו או נכרתו מאז אינם '
        + 'כאן. התמונה והמספרים מתוך מפת העצים והחום של GoInfo.',
      // The one word in the note that is a place to go: the page the tiles
      // were taken from, as build_canopy.py recorded it.
      noteLinks: canopy.via && canopy.via.url ? { GoInfo: canopy.via.url } : {},
      credit: 'מפ"י, סקר חופות העצים 2021 · GoInfo (CC BY 4.0)',
      on: isOn(CANOPY_ID, false)
    });

    // Houten, and it is the only thing on this map that is not the moshava.
    //
    // A Dutch town of fifty thousand, laid out from 1979 on one rule: the bike
    // goes through the middle, the car goes around the outside. Every
    // neighbourhood hangs off a ring road a driver has to come back out to in
    // order to reach the next one, while the bike paths run straight across. So
    // inside the town the bike is not the virtuous way to travel, it is the
    // short one - which is this app's own name, applied to a whole town at once.
    //
    // It carries the car ring road as well as the bike network, because the mesh
    // on its own is just a mesh: the point is only visible in the contrast.
    //
    // build_houten.py writes it straight from OpenStreetMap, so unlike every
    // other layer here nobody edits it and nothing is ever published back.
    // Curitiba, the second one, and the reason the category is plural. Houten
    // is the idea at the scale of a small town built from scratch; Curitiba is
    // the same argument made inside a Brazilian city of two million that was
    // already there, by a mayor who was an architect and had to work with what
    // existed. Two examples say "this is a way of laying out a place"; one says
    // "there is a town in the Netherlands".
    [houten, curitiba].forEach((doc) => (doc ? doc.layers : []).forEach((l) => add({
      ...l,
      kind: 'network',            // a reference mesh, drawn thin and underneath
      category: 'world',
      on: isOn(l.id, false)
    })));

    // Populated from the worker. An editor gets the whole queue; everybody else
    // gets the trails they sent in themselves and nothing else, which is what
    // makes "your trail is waiting" something you can see rather than a sentence
    // you were once shown. A trail nobody has looked at yet is still not part of
    // the map, so for a visitor who has sent nothing this layer stays empty and
    // never appears at all.
    add({
      id: PENDING_ID,
      kind: 'pending',
      category: 'trails',
      name: 'ממתינים לאישור',
      short: 'ממתין',
      color: '#f9a825',
      dash: true,
      note: 'תור: שבילים שתושבים שלחו דרך "שלח ליוזמה" וממתינים שתאשר אותם. '
        + 'שביל שאתה מפרסם בעצמך לא עובר דרך כאן. גלוי רק במצב עריכה.',
      on: true,
      segments: []
    });

    // Populated by draft.js once IndexedDB answers.
    add({
      id: 'drafts',
      kind: 'drafts',
      category: 'trails',
      name: 'הטיוטות שלי',
      // The badge on the row says the state and not the filing cabinet.
      // "טיוטות" named where the trail is kept, which is a fact about this app;
      // "לא נשלח" says the one thing its owner has to act on.
      short: 'לא נשלח',
      color: '#8e24aa',
      dash: true,
      note: 'שבילים שהקלטת או ציירת ומקומות שסימנת במכשיר הזה. נשמרים כאן בלבד, עד שתשלח אותם.',
      // Somebody's own recording, on their own device. Hiding it by default
      // would mean walking a trail and not seeing it come out on the map, and
      // a link somebody else sent has no business hiding it either.
      on: isOn('drafts', true, false),
      segments: []
    });

    // The list is drawn bottom-first, but the plan should sit *under* the
    // trails on the map, so the map order is the reverse of the panel order.
    list.sort((a, b) => order(a) - order(b));
    reindex();
    // From here on the address bar is a truthful copy of what is on screen,
    // including on a first visit that arrived with a bare URL.
    syncUrl();

    const legendBtn = document.getElementById('legend-btn');
    if (legendBtn) legendBtn.addEventListener('click', toggleLegend);
    renderLegend();
  }

  const RANK = { network: 0, places: 1, trips: 1.5, trails: 2,
                 waypoints: 2.5, pending: 3, drafts: 4 };
  // The plans are a places layer that draws areas, and an area belongs under
  // every dot on the map rather than washing the colour out of the ones that
  // happen to fall inside it. The land uses go below even the blocks: they are
  // the only layer here that tints the ground itself, and everything else on
  // the map is something standing on it. The canopy sits just above them -
  // trees stand on the ground too - and below the block lines, which are
  // drawn on top of everything that has an area.
  const order = (l) => (l.id === LANDUSE_ID ? 0.05
    : l.id === OWNERSHIP_ID ? 0.07
    : l.id === PUBLIC_ID ? 0.1
    : l.id === CANOPY_ID ? 0.15
    // The neighbourhoods tint the ground like the land uses, and over them:
    // they are the coarser of the two and the one somebody turns on to find
    // their way, but still under every line and dot standing on the ground.
    : l.id === HOODS_ID ? 0.2
    : l.id === BLOCKS_ID ? 0.25
    // Parcels sit just inside their blocks: the block outline has to stay
    // readable over the finer grid, not under it.
    : l.id === PARCELS_ID ? 0.3
    // Houses stand on the parcels; what is planned is drawn over what stands,
    // since a building to be demolished is an outline around one.
    : l.id === BUILDINGS_ID ? 0.32
    : l.id === PLANNED_ID ? 0.34
    : l.id === DEMOLISH_ID ? 0.35
    : l.id === PLANS_ID ? 0.5 : RANK[l.kind]);

  /** Rebuild the trail layers after a write, without disturbing the drafts
   *  layer or anyone's on/off choices. */
  function resetTrails(trails) {
    const was = {};
    list.forEach((l) => { if (l.built) was[l.id] = l.on; });

    const others = list.filter((l) => !l.built);
    list.length = 0;
    buildTrailLayers(trails, (id) => was[id] !== false);
    others.forEach((l) => list.push(l));

    // A trip is a recipe over these very shortcuts, so a write that moves one
    // of them moves every trip that walks along it. Rebuilding the lines here
    // is what makes "fix the shortcut, fix the trips" true.
    const trips = byId(TRIPS_ID);
    if (trips) {
      trips.segments = buildTrips(trails);
      if (typeof map !== 'undefined' && map && map.getSource(srcId(TRIPS_ID))) {
        map.getSource(srcId(TRIPS_ID)).setData(geojson(trips));
      }
    }
    list.sort((a, b) => order(a) - order(b));
    reindex();
    savePrefs();
    if (typeof map !== 'undefined' && map) addToMap();
    onChange();
  }

  /** Fill the review queue layer from what the worker holds. */
  function setPending(items, opts = {}) {
    const layer = byId(PENDING_ID);
    if (!layer) return;
    // `mine` marks the trails this browser sent in. It rides on the item rather
    // than being worked out again at render time, because the ledger that knows
    // it lives in store.js and the detail pane would otherwise have to ask on
    // every repaint.
    const mine = !!opts.mine;
    layer.segments = (items || [])
      .map((it) => (it.parts ? toTrip(it) : it))
      .filter((it) => it.path && it.path.length > 1)
      .map((it) => ({ ...it, color: '#f9a825', pending: true, mine }));
    // A place or a hazard somebody sent in: a position and no line. It waits
    // in the same queue and is drawn as a pin, by app.js.
    layer.waypoints = (items || [])
      .filter((it) => !it.path && !it.parts && it.lat != null && it.lng != null)
      .map((it) => ({ ...it, color: it.hazard ? HAZARD_RED : '#f9a825',
                      spot: true, pending: true, mine }));
    layer.name = mine ? 'מה ששלחת' : 'ממתינים לאישור';
    layer.note = mine
      ? 'שבילים, מקומות ומפגעים ששלחת מהמכשיר הזה וממתינים שמישהו מהיוזמה '
        + 'יאשר אותם. רק אתה רואה אותם. אפשר להוסיף להם תמונות בינתיים.'
      : 'תור: שבילים, מקומות ומפגעים שתושבים שלחו וממתינים שתאשר אותם. '
        + 'מה שאתה מפרסם בעצמך לא עובר דרך כאן. גלוי רק במצב עריכה.';
    reindex();
    if (typeof map !== 'undefined' && map && map.getSource(srcId(PENDING_ID))) {
      map.getSource(srcId(PENDING_ID)).setData(geojson(layer));
      paintHighlight();
    }
    applyVisibility();
    onChange();
  }

  /** Take the side-car again after a write and re-merge it, without touching a
   *  single layer's geometry or anybody's on/off choices: what changed is a
   *  photo on one item, not what is on the map. */
  function resetMedia(doc) {
    setMedia(doc);
    reindex();
    onChange();
  }

  /** Rebuild the places layer in place, after a pin is dropped or removed. */
  function resetPlaces(places) {
    const layer = byId(PLACES_ID);
    if (!layer || !places) return;
    const colours = {};
    (places.groups || []).forEach((g) => { colours[g.name] = g.color; });
    layer.waypoints = places.places.map((p) => toPlace(p, colours));
    reindex();
    if (typeof map !== 'undefined' && map && map.getSource(srcId(PLACES_ID))) {
      map.getSource(srcId(PLACES_ID)).setData(geojson(layer));
      paintHighlight();
    }
    onChange();
  }

  /* ---------- what the rest of the app sees ---------- */

  /* The queue is an editor's working surface, and for everybody else it holds
   * only what they sent in themselves - so it is shown to an editor always, and
   * to anybody else exactly when there is something of theirs in it. Empty and
   * visible would be a layer called "מה ששלחת" offered to somebody who has
   * never sent anything. */
  const pendingShown = (l) => Store.isEditor() || l.segments.length + l.waypoints.length > 0;

  /* A private trail layer (12/9/2026) exists for everybody and is shown to the
   * editors only: not on the map, not in the list, not in the search, not in
   * the sheet, not in a link. The first one holds paths somebody has fenced off
   * and annexed, which the initiative wants mapped before it wants argued
   * about - and a public map that says "this is yours to open" to the person
   * whose fence it is starts the argument.
   *
   * What this is: the same gate as the queue's, and nothing stronger. The data
   * repo is public, so the layer is in the JSON anybody can fetch; what is
   * hidden is what the app shows. That is the threat here - a neighbour with
   * the app, not somebody reading raw JSON on GitHub - and it is the honest
   * description of the guard. */
  const privateHidden = (l) => !!l.private && !Store.isEditor();
  const hidden = (l) => (l.kind === 'pending' && !pendingShown(l)) || privateHidden(l);
  const shown = (l) => l.on && !hidden(l);
  const visible = () => list.filter(shown);
  const visibleSegments = () => visible().flatMap((l) => l.segments);
  const visibleWaypoints = () => visible().flatMap((l) => l.waypoints.filter((p) => !p.hidden));

  /** Waypoints drawn as HTML markers, which is the initiative's own handful.
   *  Places are hundreds of points and go through a GL layer instead. */
  const markerWaypoints = () =>
    visible().filter((l) => l.kind !== 'places').flatMap((l) => l.waypoints);

  const trailLayers = () => list.filter((l) => l.kind === 'trails' && l.id !== 'drafts');

  function stats() {
    // The queue is not part of the map yet, so it gets its own number rather
    // than inflating the count of what is actually out there.
    const segs = visible().filter((l) => l.kind !== 'pending').flatMap((l) => l.segments);
    const waiting = visible().filter((l) => l.kind === 'pending')
      .reduce((n, l) => n + l.segments.length + l.waypoints.length, 0);
    // The initiative's own pins. What waits in the queue or sits in a draft
    // is not on the map yet and is counted where the trails like it are.
    const wps = visible().filter((l) => l.kind === 'waypoints' || l.kind === 'trails'
      || l.kind === 'network').flatMap((l) => l.waypoints);
    const places = visible().filter((l) => l.kind === 'places').flatMap((l) => l.waypoints);
    return {
      segments: segs.length,
      length: segs.reduce((sum, s) => sum + (s.length || 0), 0),
      waiting,
      waypoints: wps.length,
      places: places.length,
      unplaced: places.filter((p) => p.unplaced).length,
      photos: [...segs, ...wps, ...places]
        .reduce((sum, s) => sum + (s.photos ? s.photos.length : 0), 0)
    };
  }

  /* ---------- map ---------- */

  const srcId = (id) => `src-${id}`;
  const lineId = (id) => `ln-${id}`;
  const haloId = (id) => `gl-${id}`;    // the glow under a shortcut
  const coreId = (id) => `hl-${id}`;    // the bright filament on top of it
  const dotId = (id) => `pt-${id}`;
  const labelId = (id) => `lb-${id}`;
  const hitId = (id) => `hit-${id}`;
  const iconId = (id) => `ic-${id}`;
  const shapeSrc = (id) => `shp-${id}`;
  const fillId = (id) => `fl-${id}`;
  const edgeId = (id) => `eg-${id}`;
  const rasterId = (id) => `ras-${id}`;

  /** Whether a places layer also carries an outline for each of its points.
   *  Only the planning schemes do: a plan is an area, and its boundary - the
   *  blue line - is most of what it says. */
  const hasShapes = (layer) => layer.kind === 'places'
    && layer.waypoints.some((p) => p.shape && p.shape.length);

  /* A layer too big to be items - the parcels - drawn from a file of its own. */
  const gridSrc = (id) => `grd-${id}`;
  const gridFillId = (id) => `pgf-${id}`;
  const gridLineId = (id) => `pgl-${id}`;
  const gridNumId = (id) => `pgn-${id}`;
  const gridPatId = (id) => `pgp-${id}`;
  /* The parcels open to objection, glowing red over the grid: a fill, a wide
   * blurred halo and a pale core on the grid's own source, the plan's blue
   * line as a fallback for a plan with no parcel in the file, and a blurred
   * disc on each plan so that the whole moshava can be taken in at a glance -
   * a plot of 500 m² is two pixels at zoom 13, and a disc is not. */
  const OBJ_PTS = 'obj-pts';
  const OBJ_SHAPES = 'obj-shapes';
  const objIds = (id) => [`pgo-f-${id}`, `pgo-h-${id}`, `pgo-c-${id}`,
    `pgo-sf-${id}`, `pgo-sh-${id}`, `pgo-p-${id}`, `pgo-d-${id}`];
  const gridStripeId = (id) => `pgs-${id}`;
  const gridDashId = (id) => `pgd-${id}`;
  const gridIds = (layer) => (layer.grid
    ? [gridFillId(layer.id), gridPatId(layer.id), gridLineId(layer.id),
      gridDashId(layer.id), gridStripeId(layer.id), gridNumId(layer.id)]
      .concat(objIds(layer.id))
    : []);

  /* A lines layer can be a grid too - the marked trails - and then it is the
   * grid's GL layers plus its own, which draw the one trail last tapped. */
  const drawnIds = (layer) => (layer.grid && layer.kind === 'network'
    ? gridIds(layer).concat(ownIds(layer)) : ownIds(layer));
  const ownIds = (layer) => (layer.kind === 'waypoints' ? []
    : layer.kind === 'raster' ? [rasterId(layer.id)]
    : layer.kind === 'places'
    ? gridIds(layer)
      .concat(hasShapes(layer) ? [fillId(layer.id), edgeId(layer.id)] : [])
      .concat([dotId(layer.id), labelId(layer.id), hitId(layer.id)])
      .concat(layer.icons ? [iconId(layer.id)] : [])
    : glows(layer)
    ? [haloId(layer.id), lineId(layer.id), coreId(layer.id), hitId(layer.id)]
    : [lineId(layer.id), hitId(layer.id)]);

  /* ---------- the glow ----------
   *
   * The shortcuts are what the app is for, and until 19/9/2026 they were a
   * flat purple line like any reference layer. Ori asked for the glowing gold
   * of the flight mode: the trail as a light on the ground, not a stroke on
   * a map. That look is three lines on one geometry: a wide, blurred halo
   * underneath, the line itself, and a thin pale filament on top, the way a
   * neon tube is brightest at its core.
   *
   * What the three are made of depends on what is under them. On the
   * satellite picture the halo carries the colour and the filament is nearly
   * white - the flight mode's own recipe, a lamp seen from above. On the
   * street map the ground is white and pale yellow, a white filament would
   * vanish and a pale halo would bleed into the roads, so there the line and
   * the halo are the saturated colour and the filament only a hint of white.
   * app.js says which through setTheme, before it asks for the layers. */
  let theme = 'light';
  /* The colour itself changes with the ground too. Gold is the flight mode's
   * and it is right over the satellite picture; over the street map it is the
   * colour of the main roads (liberty draws them in yellow with an orange
   * casing), and a shortcut that looks like a road is worse than a purple
   * one. There the shortcuts are green: the app's own colour, and nothing on
   * that map is a saturated green line. Trails with a colour of their own keep
   * it on both. */
  const TRAIL_GOLD = '#f2a900';
  const TRAIL_GREEN = '#00c853';
  function setTheme(t) {
    theme = t === 'dark' ? 'dark' : 'light';
    const trails = byId(TRAILS_ID);
    if (trails) trails.color = theme === 'dark' ? TRAIL_GOLD : TRAIL_GREEN;
  }
  /** The shortcut layers glow; the planned network, the trips' bands and the
   *  dashed drafts keep their plain strokes, so a shortcut still stands out
   *  among them. */
  const glows = (layer) => layer.kind === 'trails' && !layer.dash;

  function geojson(layer) {
    if (layer.kind === 'places') {
      let i = 0;
      return {
        type: 'FeatureCollection',
        // `hidden` is a filter somebody set in the tree explorer (trees.js).
        features: layer.waypoints.filter((p) => !p.unplaced && !p.hidden).map((p) => {
          feature.set(p.id, { src: srcId(layer.id), fid: i });
          return {
            type: 'Feature',
            id: i++,
            properties: { id: p.id, color: p.color, name: p.name, vague: !!p.vague,
              ...(p.icon ? { icon: p.icon } : {}) },
            geometry: { type: 'Point', coordinates: [p.lng, p.lat] }
          };
        })
      };
    }
    return {
      type: 'FeatureCollection',
      // A line needs two points. A trip whose shortcuts have all gone missing
      // has none, and it still belongs in the list and the detail pane - it is
      // only the map that cannot show it. Filtering here rather than upstream
      // is what keeps those two facts from fighting.
      // The trail open in the shape editor is drawn by the editor instead
      // (shape.js), and the stored line under it would read as a second trail.
      features: layer.segments.filter((s) => s.path && s.path.length > 1
          && s.id !== shapingId).map((seg, i) => {
        feature.set(seg.id, { src: srcId(layer.id), fid: i });
        return {
          type: 'Feature',
          id: i,
          properties: { id: seg.id, color: seg.color || layer.color },
          // A marked trail can come in pieces; `path` is then its longest one,
          // which is what navigation and the ends work from.
          geometry: seg.pieces ? {
            type: 'MultiLineString',
            coordinates: seg.pieces.map((p) => p.map(([lat, lng]) => [lng, lat]))
          } : {
            type: 'LineString',
            coordinates: seg.path.map(([lat, lng]) => [lng, lat])
          }
        };
      })
    };
  }

  /** The outlines of a layer that has them, as their own source.
   *
   *  A second source rather than polygons in the first, because the dots are
   *  drawn from `geojson` and a circle layer over a polygon source would draw
   *  nothing. The feature ids are kept in their own map for the same reason:
   *  one item is now two features in two sources, and highlighting has to reach
   *  both. */
  function shapeGeojson(layer) {
    let i = 0;
    return {
      type: 'FeatureCollection',
      features: layer.waypoints.filter((p) => p.shape && p.shape.length).map((p) => {
        shapeFeature.set(p.id, { src: shapeSrc(layer.id), fid: i });
        return {
          type: 'Feature',
          id: i++,
          properties: { id: p.id, color: p.color },
          geometry: p.shapes
            ? { type: 'MultiPolygon', coordinates: p.shapes }
            : { type: 'Polygon', coordinates: p.shape }
        };
      })
    };
  }

  function addShapeLayers(layer) {
    const src = shapeSrc(layer.id);
    const sel = ['boolean', ['feature-state', 'sel'], false];
    const dim = ['boolean', ['feature-state', 'dim'], false];

    if (map.getSource(src)) map.getSource(src).setData(shapeGeojson(layer));
    else map.addSource(src, { type: 'geojson', data: shapeGeojson(layer) });

    // A dashed area is a reference grid rather than something on the ground -
    // the cadastral blocks - and it draws as an outline with no fill at all,
    // because sixty of them tile the entire town and any fill would tint every
    // other layer through it. A solid one is content: a plan, faint enough that
    // ninety-five overlapping ones still leave the streets underneath readable.
    const grid = !!layer.dash;

    // A layer that only means anything close up says so once, here, and both
    // of its GL layers inherit it. The parcels are the case: ten thousand
    // outlines at z13 are a brown smear that hides the town.
    const near = layer.minzoom ? { minzoom: layer.minzoom } : {};

    // An `area` layer tiles the town without overlaps - the neighbourhoods -
    // so it can afford colour: the wiki's pastels at half strength still let
    // the streets show through, and a white seam between neighbours reads as
    // a border the way it does on the wiki's map. Selected, one deepens and
    // gets a dark outline; the rest step back. Fainter when zoomed in, where
    // what matters is the street under the finger and not the district.
    const area = !!layer.area;
    // MapLibre takes ['zoom'] only at the top of an expression, so the
    // selection cases go inside each stop rather than around the ramp.
    const areaFill = ['interpolate', ['linear'], ['zoom'],
      13, ['case', sel, 0.7, dim, 0.18, 0.5],
      17, ['case', sel, 0.55, dim, 0.12, 0.3]];

    map.addLayer(Object.assign({
      id: fillId(layer.id),
      type: 'fill',
      source: src,
      paint: {
        'fill-color': ['get', 'color'],
        'fill-opacity': area
          ? areaFill
          : grid
          ? ['case', sel, 0.14, 0]
          // A strip is two metres wide, and a faint wash of that is nothing.
          : layer.bold ? ['case', sel, 0.7, dim, 0.2, 0.45]
          : ['case', sel, 0.32, dim, 0.05, 0.14]
      }
    }, near));

    map.addLayer(Object.assign({
      id: edgeId(layer.id),
      type: 'line',
      source: src,
      layout: { 'line-join': 'round' },
      paint: area ? {
        'line-color': ['case', sel, '#3b3a36', '#ffffff'],
        'line-width': ['case', sel, 3.5, 2.2],
        'line-opacity': ['case', sel, 1, 0.9]
      } : Object.assign({
        'line-color': ['get', 'color'],
        'line-width': ['case', sel, 3.5, grid ? 1 : layer.bold ? 2.4 : 1.6],
        'line-opacity': ['case', sel, 1, dim, 0.25, grid ? 0.5 : 0.8]
      }, grid ? { 'line-dasharray': [3, 2] } : {})
    }, near));
    // Tapping anywhere inside a plan selects it; see wirePicking.
  }

  function addPlaceLayers(layer) {
    const src = srcId(layer.id);
    const sel = ['boolean', ['feature-state', 'sel'], false];
    const dim = ['boolean', ['feature-state', 'dim'], false];
    // A point the builder could not put on its own spot - it went to a
    // neighbouring parcel, or to the street the address names. Drawn hollow:
    // pale fill, the group's colour moved out to the ring. Same hue, so it
    // still reads as its group, and visibly less certain than the rest.
    const soft = ['boolean', ['get', 'vague'], false];

    // A dot at the centre of a cadastral block means nothing - the block is its
    // outline, and the point is only there to hang the number on. The invisible
    // hit circle below stays, so the number is still something you can tap.
    // A layer drawn as little pictures (the trees) keeps its circle only as the
    // ring that says "this one is selected"; the picture is drawn above it.
    if (layer.icons) map.addLayer({
      id: dotId(layer.id),
      type: 'circle',
      source: src,
      paint: {
        'circle-color': ['get', 'color'],
        'circle-radius': ['interpolate', ['linear'], ['zoom'], 12, 9, 15, 14, 18, 22],
        'circle-opacity': ['case', sel, 0.25, 0],
        'circle-stroke-color': ['get', 'color'],
        'circle-stroke-width': ['case', sel, 3, 0]
      }
    });
    else if (layer.dots !== false) map.addLayer({
      id: dotId(layer.id),
      type: 'circle',
      source: src,
      paint: {
        'circle-color': ['get', 'color'],
        // A zoom expression has to be the outermost one: MapLibre rejects a
        // ["zoom"] nested inside a ["case"], so the selected state is decided
        // at each stop rather than around the whole thing.
        'circle-radius': ['interpolate', ['linear'], ['zoom'],
          12, ['case', sel, 7, 3.5],
          15, ['case', sel, 9, 5.5],
          18, ['case', sel, 12, 8]],
        'circle-opacity': ['case', dim, 0.45, soft, 0.3, 0.9],
        'circle-stroke-color': ['case', soft, ['get', 'color'], '#fff'],
        'circle-stroke-width': ['case', sel, 3, soft, 2, 1.5]
      }
    });

    // Hebrew labels need the style's glyph set to carry the Hebrew range.
    // OpenFreeMap's Noto Sans does, and the satellite style in app.js points
    // its `glyphs` at the same endpoint so both look the same.
    //
    // The planning layer asks for none, and it is right to. Its names are
    // sentences - "תוספת זכויות בניה ויח״ד בגוש 10105 חלקה 203, רח' הנדיב" -
    // and forty of them across the middle of the moshava bury the streets under
    // text that is nearly the same on every one. The outline says where, the
    // colour says which stage, and a tap says the rest.
    // A district's name is the point of drawing it, and it goes large in the
    // middle of it (build_hoods.py puts the point where the shape is widest)
    // from the zoom that shows the whole moshava. It grows with the zoom, and
    // never yields to a dot: a neighbourhood with no name on it is a patch of
    // colour. Bold, with a wide white halo, so it reads over any of the
    // pastels and over the satellite picture alike.
    if (layer.labels !== false && layer.area) map.addLayer({
      id: labelId(layer.id),
      type: 'symbol',
      source: src,
      minzoom: 12,
      layout: {
        'text-field': ['get', 'name'],
        'text-font': ['Noto Sans Bold'],
        'text-size': ['interpolate', ['linear'], ['zoom'], 12, 13, 14, 19, 16, 28],
        'text-anchor': 'center',
        'text-max-width': 7,
        'text-padding': 2,
        'text-allow-overlap': false,
        'symbol-sort-key': 0
      },
      paint: {
        'text-color': ['case', ['boolean', ['feature-state', 'sel'], false], '#000000', '#2f2d28'],
        'text-halo-color': 'rgba(255,255,255,0.92)',
        'text-halo-width': 2.4,
        'text-opacity': ['case', ['boolean', ['feature-state', 'dim'], false], 0.45, 1]
      }
    });
    else if (layer.labels !== false) map.addLayer({
      id: labelId(layer.id),
      type: 'symbol',
      source: src,
      minzoom: 14.5,
      layout: {
        'text-field': ['get', 'name'],
        'text-font': ['Noto Sans Regular'],
        'text-size': 12,
        'text-anchor': 'top',
        'text-offset': [0, 0.8],
        'text-max-width': 9,
        'text-padding': 4,
        'text-optional': true          // a label that will not fit is dropped,
      },                               // the dot stays
      paint: {
        'text-color': '#2b2b2b',
        'text-halo-color': 'rgba(255,255,255,0.9)',
        'text-halo-width': 1.6,
        'text-opacity': ['case', ['boolean', ['feature-state', 'dim'], false], 0.5, 1]
      }
    });

    if (layer.icons) {
      if (!treeIcons) {
        map.on('styleimagemissing', treeIconMissing);
        treeIcons = true;
      }
      map.addLayer({
        id: iconId(layer.id),
        type: 'symbol',
        source: src,
        layout: {
          'icon-image': ['get', 'icon'],
          // Small enough at the moshava's scale that two thousand of them read
          // as a texture, big enough up close to tell a sick tree from a hollow one.
          'icon-size': ['interpolate', ['linear'], ['zoom'], 12, 0.38, 15, 0.65, 18, 1.05],
          'icon-anchor': 'bottom',
          'icon-allow-overlap': true,
          'icon-ignore-placement': true
        },
        paint: { 'icon-opacity': ['case', dim, 0.45, 1] }
      });
    }

    map.addLayer({
      id: hitId(layer.id),
      type: 'circle',
      source: src,
      paint: { 'circle-color': '#000', 'circle-opacity': 0, 'circle-radius': 16 }
    });
  }

  /* ---------- tree pictures ----------
   *
   * Ori, 12/10/2026: little drawings of trees rather than dots. 13/10/2026: the
   * shape is the kind of tree and the colour is how it was doing, so a cypress
   * reads as a cypress and a sick one as sick. The colour is whatever the tree
   * explorer is colouring by, which is health unless somebody picks otherwise.
   *
   * Ninety-odd species cannot be ninety shapes anyone tells apart at this
   * size, so a shape is a way of growing: a column, a palm, a wide low dome,
   * an open crown on a pale trunk. trees.js decides which species grows which
   * way. Each shape is a few circles, ellipses and polygons in a 32x40 box,
   * ground at the bottom.
   *
   * Made on demand like the land-use stripes: a feature asks for
   * `tree-<form>-<s|g>-<rrggbb>` (g: an avenue or a grove, drawn as three),
   * and MapLibre asks here for any it has not got. */
  let treeIcons = false;
  const TREE_W = 32, TREE_H = 40;
  const TREE_FORMS = ['cypress', 'conifer', 'palm', 'grevillea', 'oak', 'eucalyptus', 'weeping',
    'vase', 'ficus', 'pine', 'umbrella', 'olive', 'round'];

  /* Each form as parts: `c` circle [x, y, r], `e` ellipse [x, y, rx, ry],
   * `p` polygon [[x, y]...], `t` trunk [x, y, w, h], `s` stem [[x, y]...]
   * drawn as a thick line, `f` a palm frond (a stroked curve in the crown's
   * colour). The first crown part gets the light spot that makes it round. */
  const FORM_PARTS = {
    // Cupressus sempervirens: a dark flame, much taller than wide.
    cypress: [['t', 14.8, 33, 2.4, 6], ['e', 16, 20, 5, 15], ['p', [[16, 1.5], [12.6, 13], [19.4, 13]]]],
    // Other conifers (Arizona cypress, thuja, araucaria, casuarina): a cone.
    conifer: [['t', 14.5, 32, 3, 7], ['p', [[16, 3], [6.5, 33], [25.5, 33]]]],
    // Canary palm: a thick trunk and a round head of arching fronds.
    palm: [['t', 13.5, 15, 5, 24],
      ['f', [16, 14], [6, 9], [1.5, 17]], ['f', [16, 14], [26, 9], [30.5, 17]],
      ['f', [16, 14], [9, 4], [3, 7]], ['f', [16, 14], [23, 4], [29, 7]],
      ['f', [16, 14], [14, 3], [10, 1.5]], ['f', [16, 14], [18, 3], [22, 1.5]],
      ['f', [16, 14], [8, 15], [5, 22]], ['f', [16, 14], [24, 15], [27, 22]],
      ['c', 16, 14, 3.2]],
    // Silk oak: tall and narrow, the crown ragged at the edges.
    grevillea: [['t', 14.8, 27, 2.4, 12], ['e', 16, 17, 6, 8], ['c', 16, 6.5, 3.6],
      ['c', 12.5, 12, 3.8], ['c', 19.8, 11, 3.8], ['c', 11.5, 21, 4], ['c', 20.5, 22, 4], ['c', 16, 25, 4.2]],
    // Mount Tabor oak: a wide, low dome on a thick trunk, wider than tall.
    oak: [['s', [[16, 39], [16, 27], [10, 21]], 4], ['s', [[16, 28], [23, 21]], 3.2],
      ['e', 16, 18, 15, 6.5], ['e', 16, 14, 10, 6], ['c', 4.5, 20.5, 3.5], ['c', 27.5, 20.5, 3.5]],
    // Eucalyptus: a tall pale trunk that forks, and loose clumps of leaves.
    eucalyptus: [['s', [[16, 39], [16, 22], [11, 11]], 3.2, 'pale'], ['s', [[16, 24], [22, 9]], 2.6, 'pale'],
      ['s', [[16, 30], [23, 22]], 1.8, 'pale'],
      ['c', 21.5, 7, 5.2], ['c', 10.5, 9, 5], ['c', 16, 4, 3.6], ['c', 25.5, 16, 3.6], ['c', 7, 15.5, 3.4]],
    // Acacias (the blue-leaved wattle above all): a dome that hangs down.
    weeping: [['t', 14.5, 24, 3, 15], ['e', 16, 13, 10, 7],
      ['f', [8, 13], [4, 18], [4.5, 28]], ['f', [11, 16], [8.5, 22], [9, 30]],
      ['f', [24, 13], [28, 18], [27.5, 28]], ['f', [21, 16], [23.5, 22], [23, 30]],
      ['f', [16, 18], [15, 22], [16.5, 27]]],
    // Jacaranda: a trunk that splits into a V under a wide, airy crown.
    vase: [['s', [[16, 39], [16, 27], [9.5, 16]], 2.8], ['s', [[16, 27], [22.5, 15]], 2.6],
      ['e', 16, 11, 13, 5.5], ['c', 9, 12.5, 5], ['c', 23, 12, 5.5], ['c', 16, 8, 5]],
    // Figs: a huge dense dome, several trunks and roots under it.
    ficus: [['t', 11, 25, 3, 14], ['t', 18, 25, 3, 14], ['t', 14.6, 27, 2.6, 12],
      ['c', 16, 13, 9.5], ['c', 6.5, 18, 6], ['c', 25.5, 18, 6], ['e', 16, 20, 14, 6]],
    // Pines: a leaning trunk and flat layers of needles.
    pine: [['s', [[17, 39], [15.5, 27], [16.5, 12]], 3], ['s', [[15.8, 25], [9, 20]], 1.8], ['s', [[16.2, 20], [23, 15]], 1.8],
      ['e', 16.5, 8.5, 8, 4.2], ['e', 10.5, 14.5, 7.5, 4], ['e', 22, 15, 7.5, 4], ['e', 15.5, 19.5, 6.5, 3.4]],
    // Tipu tree, poinciana, albizia, stone pine: a flat umbrella on a tall trunk.
    umbrella: [['s', [[16, 39], [16, 18], [9, 12]], 3.2], ['s', [[16, 19], [23, 12]], 2.6],
      ['e', 16, 10, 14.5, 5], ['e', 16, 6.5, 9, 4]],
    // Olive: a short trunk twisted in two, a loose grey crown.
    olive: [['s', [[14, 39], [12.5, 30], [14.5, 22]], 3.2], ['s', [[17.5, 39], [19.5, 30], [17.5, 21]], 3],
      ['c', 20, 13, 6.5], ['c', 11, 15, 6], ['c', 16, 9, 5], ['c', 24.5, 18, 4], ['c', 7, 20, 3.6]],
    // Everything else: the round broadleaf tree.
    round: [['t', 13.5, 20, 5, 19], ['c', 16, 13, 9], ['c', 9.5, 18, 6.5], ['c', 22.5, 18, 6.5], ['c', 16, 20, 7]]
  };

  /** Draw one tree on a 2D context, `TREE_W` by `TREE_H` logical pixels. */
  function drawTree(g, form, color, grove = false) {
    const parts = FORM_PARTS[form] || FORM_PARTS.round;
    const trunk = '#4e342e', pale = '#e6dccd';
    const lighter = (hex, k) => {
      const n = parseInt(hex.slice(1), 16);
      const c = [n >> 16, (n >> 8) & 255, n & 255].map((v) => Math.round(v + (255 - v) * k));
      return `rgb(${c.join(',')})`;
    };
    g.lineJoin = 'round';
    g.lineCap = 'round';

    const one = (dx, k) => {
      const X = (x) => dx + 16 + (x - 16) * k;
      const Y = (y) => 40 - (40 - y) * k;
      const shape = (p) => {
        g.beginPath();
        if (p[0] === 'c') g.arc(X(p[1]), Y(p[2]), p[3] * k, 0, Math.PI * 2);
        else if (p[0] === 'e') g.ellipse(X(p[1]), Y(p[2]), p[3] * k, p[4] * k, 0, 0, Math.PI * 2);
        else if (p[0] === 'p') { p[1].forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)))); g.closePath(); }
        else if (p[0] === 't') g.rect(X(p[1]), Y(p[2]), p[3] * k, p[4] * k);
        else if (p[0] === 's') p[1].forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))));
        else if (p[0] === 'f') { g.moveTo(X(p[1][0]), Y(p[1][1])); g.quadraticCurveTo(X(p[2][0]), Y(p[2][1]), X(p[3][0]), Y(p[3][1])); }
      };
      const wood = (p) => p[0] === 't' || p[0] === 's';
      const lined = (p) => p[0] === 's' || p[0] === 'f';
      const width = (p) => (p[0] === 's' ? p[2] : 2.4) * k;

      // Every part twice: first a fat white outline, so the tree stands off
      // the satellite picture and off its neighbours, then the part itself.
      parts.forEach((p) => {
        shape(p);
        g.strokeStyle = '#fff';
        g.lineWidth = lined(p) ? width(p) + 2.6 : 3;
        g.stroke();
      });
      // Wood under leaves, in the order given.
      parts.filter(wood).forEach((p) => {
        shape(p);
        if (!lined(p)) { g.fillStyle = trunk; g.fill(); return; }
        // A pale trunk gets a thin brown edge, or it vanishes into the white.
        if (p[3] === 'pale') { g.strokeStyle = '#8d6e63'; g.lineWidth = width(p) + 1.2 * k; g.stroke(); }
        g.strokeStyle = p[3] === 'pale' ? pale : trunk;
        g.lineWidth = width(p);
        g.stroke();
      });
      const leaves = parts.filter((p) => !wood(p));
      leaves.forEach((p) => {
        shape(p);
        if (p[0] === 'f') { g.strokeStyle = color; g.lineWidth = width(p); g.stroke(); }
        else { g.fillStyle = color; g.fill(); }
      });
      // A light spot up and to the right on the first solid crown part.
      const top = leaves.find((p) => p[0] === 'c' || p[0] === 'e');
      if (top && form !== 'palm') {
        const r = (top[0] === 'c' ? top[3] : Math.min(top[3], top[4]));
        g.beginPath();
        g.arc(X(top[1]) + r * 0.3 * k, Y(top[2]) - r * 0.35 * k, r * 0.33 * k, 0, Math.PI * 2);
        g.fillStyle = lighter(color, 0.42);
        g.fill();
      }
    };
    if (grove) { one(-8, 0.6); one(8, 0.6); one(0, 0.78); } else one(0, 1);
  }

  /** A canvas with one tree on it, for HTML (the explorer's key). */
  function treeCanvas(form, color, scale = 0.6, grove = false) {
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const c = document.createElement('canvas');
    c.width = Math.round(TREE_W * scale * ratio);
    c.height = Math.round(TREE_H * scale * ratio);
    c.style.width = `${TREE_W * scale}px`;
    c.style.height = `${TREE_H * scale}px`;
    const g = c.getContext('2d');
    g.scale(scale * ratio, scale * ratio);
    drawTree(g, form, color, grove);
    return c;
  }

  const TREE_ICON = new RegExp(`^tree-(${TREE_FORMS.join('|')})-([sg])-([0-9a-f]{6})$`);

  function treeIconMissing(e) {
    const m = TREE_ICON.exec(e.id);
    if (!m || map.hasImage(e.id)) return;
    const ratio = 2;
    const c = document.createElement('canvas');
    c.width = TREE_W * ratio;
    c.height = TREE_H * ratio;
    const g = c.getContext('2d');
    g.scale(ratio, ratio);
    drawTree(g, m[1], '#' + m[3], m[2] === 'g');
    map.addImage(e.id, g.getImageData(0, 0, c.width, c.height), { pixelRatio: ratio });
  }

  function addLineLayers(layer) {
    const src = srcId(layer.id);
    const sel = ['boolean', ['feature-state', 'sel'], false];
    const dim = ['boolean', ['feature-state', 'dim'], false];
    // A trip is a band under the shortcuts it threads together, not another
    // line among them: the point of turning it on is to see which shortcuts a
    // walk strings together, so it has to be wide enough to show either side
    // of a five-pixel trail at every zoom, and pale enough to read through.
    // A fixed nine pixels is wider than a trail at z18 and invisible under one
    // at z13, which is where the first attempt at this went wrong.
    const band = layer.kind === 'trips';
    const paint = {
      'line-color': ['get', 'color'],
      'line-width': band
        ? ['interpolate', ['linear'], ['zoom'],
            12, ['case', sel, 10, 7],
            15, ['case', sel, 16, 12],
            18, ['case', sel, 26, 20]]
        : ['case', sel, 8, layer.kind === 'network' ? 3.5 : 5],
      // Unselected lines stay clearly readable: picking one trail should not
      // stop you browsing straight on to the next one from the map.
      'line-opacity': ['case', sel, band ? 0.75 : 1, dim, band ? 0.22 : 0.55,
        layer.kind === 'network' ? 0.75 : band ? 0.55 : 0.82]
    };
    // A dashed line reads as "not there yet" for the proposed network, and as
    // "not published yet" for a draft.
    if (layer.dash) paint['line-dasharray'] = [2, 1.6];

    // One zoom curve per property is all MapLibre allows, so the selected
    // width sits inside the curve's stops rather than around it.
    const z = (on, off) => ['interpolate', ['linear'], ['zoom'],
      12, ['case', sel, on[0], off[0]], 15, ['case', sel, on[1], off[1]], 18, ['case', sel, on[2], off[2]]];
    if (glows(layer)) {
      const dark = theme === 'dark';
      map.addLayer({
        id: haloId(layer.id),
        type: 'line',
        source: src,
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': ['get', 'color'],
          'line-width': z(dark ? [16, 26, 40] : [14, 22, 32], dark ? [10, 18, 28] : [8, 13, 20]),
          'line-blur': z(dark ? [7, 11, 16] : [6, 9, 13], dark ? [5, 9, 14] : [4, 6, 9]),
          // The others stay lit when one is picked: browsing on from the map
          // to the next trail is the point (see the plain stroke's note).
          'line-opacity': ['case', sel, 0.95, dim, dark ? 0.35 : 0.22, dark ? 0.85 : 0.5]
        }
      });
      paint['line-color'] = dark ? '#ffe9a8' : ['get', 'color'];
      paint['line-width'] = z([5, 7, 9], [2.8, 4, 5.5]);
      paint['line-opacity'] = ['case', sel, 1, dim, 0.55, dark ? 0.95 : 1];
    }

    map.addLayer({
      id: lineId(layer.id),
      type: 'line',
      source: src,
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint
    });

    if (glows(layer)) {
      map.addLayer({
        id: coreId(layer.id),
        type: 'line',
        source: src,
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#ffffff',
          'line-width': z([2, 2.6, 3.4], [1, 1.4, 2]),
          'line-opacity': ['case', dim, 0.3, theme === 'dark' ? 0.9 : 0.45]
        }
      });
    }

    // A fat transparent line on top, so a fingertip does not have to land on
    // the stroke itself.
    map.addLayer({
      id: hitId(layer.id),
      type: 'line',
      source: src,
      paint: { 'line-color': '#000', 'line-opacity': 0, 'line-width': 22 }
    });
  }

  /** The first label layer of the base style, or nothing for a style that has
   *  none - the satellite one. A picture draped over the ground goes in under
   *  the labels, or the street names inside it would be read through green.
   *  Everything else this file draws goes on top of the labels, as it always
   *  has: a line is thin and a dot is small, and a canopy is neither. */
  function underLabels() {
    const first = map.getStyle().layers.find((gl) => gl.type === 'symbol');
    return first ? first.id : undefined;
  }

  /** The grid of a layer too big to be items - the parcels - straight from its
   *  file. Called when the layer is first shown, not at build time, so that
   *  nobody who never turns the parcels on downloads three megabytes of them.
   *
   *  Three GL layers: a fill that is never seen and is there to be tapped (a
   *  tap inside a parcel is a tap on the parcel, not only on its outline), the
   *  outlines, thin from afar and firmer close in, and the parcel numbers once
   *  there is room for them. The numbers are digits only, so the style's
   *  glyphs cover them whatever it thinks of Hebrew. */
  function addGrid(layer) {
    const src = gridSrc(layer.id);
    if (!map.getSource(src)) map.addSource(src, { type: 'geojson', data: layer.grid });
    if (map.getLayer(gridLineId(layer.id))) return;

    // Under the first layer that should be above this one, as addToMap would
    // have ordered it; failing that, under the basemap's own labels.
    const above = list.filter((l) => order(l) > order(layer))
      .flatMap(drawnIds).find((gl) => map.getLayer(gl)) || underLabels();
    if (layer.gridStyle === 'landuse') { addLandUseGrid(layer, src, above); return; }
    if (layer.gridStyle === 'marked') { addMarkedGrid(layer, src, above); return; }
    if (layer.gridStyle === 'ownership') { addOwnershipGrid(layer, src, above); return; }
    if (layer.gridStyle === 'buildings') { addBuildingsGrid(layer, src, above); return; }
    if (layer.gridStyle === 'planned') { addPlannedGrid(layer, src, above); return; }
    if (layer.gridStyle === 'demolish') { addDemolishGrid(layer, src, above); return; }

    map.addLayer({
      id: gridFillId(layer.id),
      type: 'fill',
      source: src,
      paint: { 'fill-color': layer.color, 'fill-opacity': 0 }
    }, above);
    // Brown on the street map; on the satellite a brown line vanishes into the
    // roofs and the orchards, so it goes white there, lines and numbers both
    // (Ori, 26/9/2026: the look of a surveyor's overlay on an aerial photo,
    // and the flight, which is always over the satellite, draws the same). A
    // basemap switch rebuilds every layer, so the choice is made afresh each
    // time.
    const dark = theme === 'dark';
    map.addLayer({
      id: gridLineId(layer.id),
      type: 'line',
      source: src,
      paint: {
        'line-color': dark ? '#ffffff' : layer.color,
        'line-width': ['interpolate', ['linear'], ['zoom'], 12, 0.3, 15, 0.7, 18, 1.4],
        'line-opacity': ['interpolate', ['linear'], ['zoom'], 12, dark ? 0.45 : 0.35, 16, dark ? 0.8 : 0.75]
      }
    }, above);
    map.addLayer({
      id: gridNumId(layer.id),
      type: 'symbol',
      source: src,
      minzoom: 16.5,
      layout: {
        'text-field': ['to-string', ['get', 'p']],
        'text-font': ['Noto Sans Regular'],
        'text-size': ['interpolate', ['linear'], ['zoom'], 16.5, 10, 19, 13],
        'text-padding': 2
      },
      paint: {
        'text-color': dark ? '#ffffff' : '#4e342e',
        'text-halo-color': dark ? 'rgba(0,0,0,0.75)' : 'rgba(255,255,255,0.85)',
        'text-halo-width': 1.2
      }
    }, above);
    addObjectionGlow(layer);
  }

  /** The marked trails as they look on a rock: the trail's colour between two
   *  white stripes, which here is a coloured line in a white casing. A long
   *  trail is wider, and where its mark has a second colour (שביל ישראל's
   *  blue, שביל הגולן's) that runs down its middle. Names along the named
   *  ones once there is room, the long trails from further out. Under them a
   *  wide line nobody sees, for a finger to land on.
   *
   *  The layer's own line layers, which draw the trail last tapped, were added
   *  with the rest of the map and so sit under this grid; they are moved back
   *  on top, or the highlighted trail would be covered by its own copy. */
  function addMarkedGrid(layer, src, above) {
    const long = ['==', ['get', 'k'], 'l'];
    const w = (z7, z10, z13, z16, z18, k = 1) => ['interpolate', ['linear'], ['zoom'],
      7, ['case', long, z7 * 1.8 * k, z7 * k], 10, ['case', long, z10 * 1.7 * k, z10 * k],
      13, ['case', long, z13 * 1.6 * k, z13 * k], 16, ['case', long, z16 * 1.5 * k, z16 * k],
      18, ['case', long, z18 * 1.4 * k, z18 * k]];
    map.addLayer({
      id: gridFillId(layer.id),
      type: 'line',
      source: src,
      layout: { 'line-cap': 'round' },
      paint: { 'line-color': '#000', 'line-opacity': 0, 'line-width': 16 }
    }, above);
    map.addLayer({
      id: gridPatId(layer.id),
      type: 'line',
      source: src,
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: {
        'line-color': '#ffffff',
        'line-width': w(1.6, 2.6, 4.2, 6, 8),
        'line-opacity': ['interpolate', ['linear'], ['zoom'], 7, 0.55, 12, 0.9]
      }
    }, above);
    // The ordinary trails dashed, as hiking maps draw them (Ori, 17/10/2026),
    // over a solid white casing - so the gaps come out white, which is the
    // mark itself: colour, white, colour. The long trails stay solid. Two
    // layers, because a dash pattern cannot vary by feature.
    map.addLayer({
      id: gridLineId(layer.id),
      type: 'line',
      source: src,
      filter: long,
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: {
        'line-color': ['get', 'c'],
        'line-width': w(0.7, 1.2, 2.2, 3.2, 4.4)
      }
    }, above);
    map.addLayer({
      id: gridDashId(layer.id),
      type: 'line',
      source: src,
      filter: ['!', long],
      layout: { 'line-join': 'round' },
      paint: {
        'line-color': ['get', 'c'],
        'line-width': w(0.7, 1.2, 2.2, 3.2, 4.4),
        'line-dasharray': [2.5, 1.5]
      }
    }, above);
    map.addLayer({
      id: gridStripeId(layer.id),
      type: 'line',
      source: src,
      filter: ['has', 's'],
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: {
        'line-color': ['get', 's'],
        'line-width': w(0.3, 0.5, 0.8, 1.2, 1.6)
      }
    }, above);
    map.addLayer({
      id: gridNumId(layer.id),
      type: 'symbol',
      source: src,
      minzoom: 9,
      filter: ['!=', ['get', 'n'], ''],
      layout: {
        'symbol-placement': 'line',
        // The long trails' names from zoom 9, everybody else's from 13.
        'text-field': ['step', ['zoom'], ['case', long, ['get', 'n'], ''], 13, ['get', 'n']],
        'text-font': ['Noto Sans Regular'],
        'text-size': ['interpolate', ['linear'], ['zoom'], 9, 11, 16, 13],
        'symbol-spacing': 320,
        'text-max-angle': 30
      },
      paint: {
        'text-color': ['get', 'c'],
        'text-halo-color': 'rgba(255,255,255,0.92)',
        'text-halo-width': 1.6
      }
    }, above);
    [lineId(layer.id), hitId(layer.id)].forEach((id) => {
      if (map.getLayer(id)) map.moveLayer(id, above);
    });
  }

  /** The land uses: each cell in its colour, a hatched or mixed one striped
   *  over it, and the cell boundaries in the blue a תשריט draws them in once
   *  the cells are big enough to tell apart.
   *
   *  The colours are opaque on paper. Here they are washed enough to leave the
   *  street names and the houses readable underneath - less on the satellite,
   *  where a strong yellow over the roofs is all you would see - and they
   *  thin out as you come close, where the houses are what you look at. */
  let patterns = false;
  function addLandUseGrid(layer, src, above) {
    const dark = theme === 'dark';
    // Before the layer that asks for the stripes: an image MapLibre found
    // missing before anybody was listening stays missing until the next
    // layout, and the first view came up with its farmland unstriped.
    if (!patterns) {
      map.on('styleimagemissing', landUsePattern);
      // The key follows the view: whenever the map comes to rest, or the file
      // has finished arriving, the land uses on screen are counted again.
      map.on('moveend', landUseKeyLater);
      map.on('sourcedata', (e) => {
        if (e.sourceId === gridSrc(LANDUSE_ID) && e.isSourceLoaded) landUseKeyLater();
      });
      patterns = true;
    }
    map.addLayer({
      id: gridFillId(layer.id),
      type: 'fill',
      source: src,
      paint: {
        'fill-color': ['get', 'f'],
        'fill-opacity': ['interpolate', ['linear'], ['zoom'],
          12, dark ? 0.5 : 0.62, 17, dark ? 0.32 : 0.45, 19, dark ? 0.22 : 0.32]
      }
    }, above);
    map.addLayer({
      id: gridPatId(layer.id),
      type: 'fill',
      source: src,
      filter: ['has', 'p'],
      paint: {
        'fill-pattern': ['get', 'p'],
        'fill-opacity': ['interpolate', ['linear'], ['zoom'],
          12, dark ? 0.6 : 0.75, 19, dark ? 0.35 : 0.5]
      }
    }, above);
    map.addLayer({
      id: gridLineId(layer.id),
      type: 'line',
      source: src,
      minzoom: 14,
      paint: {
        'line-color': dark ? '#90caf9' : '#1f4fff',
        'line-width': ['interpolate', ['linear'], ['zoom'], 14, 0.3, 16, 0.7, 19, 1.3],
        'line-opacity': ['interpolate', ['linear'], ['zoom'], 14, 0.25, 16.5, 0.7]
      }
    }, above);
  }

  /** Ownership: each parcel washed in its owner's colour, its outline in the
   *  same colour darkened once there is room, and קק"ל's forests as a dashed
   *  green line with their names along it. The fill answers taps for the
   *  parcels only; a forest is drawn over them and is not itself a target,
   *  since what is under the finger is still somebody's parcel. */
  function addOwnershipGrid(layer, src, above) {
    const dark = theme === 'dark';
    const parcel = ['has', 'o'];
    const forest = ['==', ['get', 'k'], 'f'];
    const colour = ['match', ['get', 'o'],
      ...OWNERSHIP_KEY.flatMap((k) => [k.key, k.color]), '#9e9e9e'];
    const alpha = ['match', ['get', 'o'],
      ...OWNERSHIP_KEY.flatMap((k) => [k.key, k.alpha]), 0.6];
    map.addLayer({
      id: gridFillId(layer.id),
      type: 'fill',
      source: src,
      filter: parcel,
      paint: {
        'fill-color': colour,
        // Each kind's own strength, which the key copies, up to street level;
        // closer in it thins so the houses and the paths show through.
        'fill-opacity': ['interpolate', ['linear'], ['zoom'],
          15, alpha, 18, ['*', alpha, 0.6]]
      }
    }, above);
    map.addLayer({
      id: gridLineId(layer.id),
      type: 'line',
      source: src,
      filter: parcel,
      minzoom: 14,
      paint: {
        'line-color': colour,
        'line-width': ['interpolate', ['linear'], ['zoom'], 14, 0.3, 16, 0.8, 19, 1.5],
        'line-opacity': ['interpolate', ['linear'], ['zoom'], 14, 0.4, 16.5, 0.9]
      }
    }, above);
    map.addLayer({
      id: gridDashId(layer.id),
      type: 'line',
      source: src,
      filter: forest,
      layout: { 'line-join': 'round' },
      paint: {
        'line-color': dark ? '#a5d6a7' : OWNERSHIP_FOREST,
        'line-width': ['interpolate', ['linear'], ['zoom'], 12, 1.4, 16, 2.6],
        'line-dasharray': [3, 2]
      }
    }, above);
    map.addLayer({
      id: gridNumId(layer.id),
      type: 'symbol',
      source: src,
      filter: forest,
      minzoom: 13,
      layout: {
        'symbol-placement': 'line',
        'text-field': ['concat', 'יער קק"ל ', ['get', 'n']],
        'text-font': ['Noto Sans Regular'],
        'text-size': 12,
        'symbol-spacing': 400
      },
      paint: {
        'text-color': dark ? '#c8e6c9' : OWNERSHIP_FOREST,
        'text-halo-color': dark ? 'rgba(0,0,0,0.75)' : 'rgba(255,255,255,0.9)',
        'text-halo-width': 1.4
      }
    }, above);
  }

  /** Where a layer about houses goes so that the street map's own houses do
   *  not cover it: the app's layers go under the style's first symbol, which
   *  on liberty is a one-way arrow below its buildings. Above those, then. */
  function overHouses(above) {
    const layers = map.getStyle().layers;
    const at = (id) => layers.findIndex((gl) => gl.id === id);
    const houses = at('building');
    if (houses < 0 || (above !== undefined && at(above) > houses)) return above;
    return layers[houses + 1] ? layers[houses + 1].id : undefined;
  }

  /** The buildings that stand: each footprint in the colour of its floors,
   *  firm enough to read from the whole moshava and outlined once there is
   *  room. The same strength on both grounds - over the satellite a house
   *  is a roof, and the colour on it is the only thing this layer adds. */
  function addBuildingsGrid(layer, src, above) {
    above = overHouses(above);
    const colour = ['step', ['get', 'f'],
      BUILDINGS_KEY[0].color,
      ...BUILDINGS_KEY.slice(1).flatMap((k, i) => [BUILDINGS_KEY[i].max + 1, k.color])];
    map.addLayer({
      id: gridFillId(layer.id),
      type: 'fill',
      source: src,
      paint: {
        'fill-color': colour,
        'fill-opacity': ['interpolate', ['linear'], ['zoom'], 13, 0.9, 18, 0.75]
      }
    }, above);
    map.addLayer({
      id: gridLineId(layer.id),
      type: 'line',
      source: src,
      minzoom: 15,
      paint: {
        'line-color': 'rgba(60,40,20,0.55)',
        'line-width': ['interpolate', ['linear'], ['zoom'], 15, 0.3, 18, 1]
      }
    }, above);
  }

  /** What is planned: empty building lots washed in green with a firm edge,
   *  a proposed building in blue, building lines of plans in process as an
   *  orange dash, and a standing house a plan says goes outlined in red. The
   *  fill answers taps for the areas; the lines answer through their own
   *  layer (see the click handler). */
  function addPlannedGrid(layer, src, above) {
    above = overHouses(above);
    const dark = theme === 'dark';
    const kind = (k) => ['==', ['get', 'k'], k];
    const col = (k) => PLANNED_KEY.find((x) => x.key === k).color;
    map.addLayer({
      id: gridFillId(layer.id),
      type: 'fill',
      source: src,
      filter: ['in', ['get', 'k'], ['literal', ['lot', 'new']]],
      paint: {
        'fill-color': ['match', ['get', 'k'], 'lot', col('lot'), col('new')],
        'fill-opacity': ['match', ['get', 'k'], 'lot', dark ? 0.45 : 0.35, 0.6]
      }
    }, above);
    map.addLayer({
      id: gridPatId(layer.id),
      type: 'line',
      source: src,
      filter: ['in', ['get', 'k'], ['literal', ['lot', 'new']]],
      paint: {
        'line-color': ['match', ['get', 'k'], 'lot', dark ? '#80cbc4' : col('lot'), col('new')],
        'line-width': ['interpolate', ['linear'], ['zoom'], 13, 0.6, 17, 1.8]
      }
    }, above);
    map.addLayer({
      id: gridLineId(layer.id),
      type: 'line',
      source: src,
      filter: kind('line'),
      layout: { 'line-cap': 'round' },
      paint: {
        'line-color': dark ? '#ffb74d' : col('line'),
        'line-width': ['interpolate', ['linear'], ['zoom'], 13, 1, 17, 2.4],
        'line-dasharray': [2, 1.5]
      }
    }, above);
  }

  /** The houses a plan says go: washed and outlined in red where the plan is
   *  approved, a dashed orange outline where it is still in process. Over the
   *  houses, since each one is an outline around a house that stands. */
  function addDemolishGrid(layer, src, above) {
    above = overHouses(above);
    const dark = theme === 'dark';
    const col = (k) => DEMOLISH_KEY.find((x) => x.key === k).color;
    const ok = ['==', ['get', 'ok'], true];
    map.addLayer({
      id: gridFillId(layer.id),
      type: 'fill',
      source: src,
      paint: {
        'fill-color': ['case', ok, col('ok'), col('proc')],
        'fill-opacity': ['case', ok, dark ? 0.4 : 0.3, 0.15]
      }
    }, above);
    map.addLayer({
      id: gridLineId(layer.id),
      type: 'line',
      source: src,
      filter: ok,
      paint: {
        'line-color': dark ? '#ff8a80' : col('ok'),
        'line-width': ['interpolate', ['linear'], ['zoom'], 13, 1, 17, 2.4]
      }
    }, above);
    map.addLayer({
      id: gridDashId(layer.id),
      type: 'line',
      source: src,
      filter: ['!', ok],
      paint: {
        'line-color': dark ? '#ffb74d' : col('proc'),
        'line-width': ['interpolate', ['linear'], ['zoom'], 13, 1, 17, 2.4],
        'line-dasharray': [1.5, 1]
      }
    }, above);
  }

  /* The stripes of a hatched or mixed land use, made on demand: the file names
   * each as `lu-<fill>-<stripe>` and MapLibre asks for any image it has not
   * got. A diagonal stripe over transparency, drawn over the cell's own fill,
   * so a mixed use reads as its first colour striped with its second - which
   * is how a תשריט draws one. */
  function landUsePattern(e) {
    const m = /^lu-([0-9a-f]{6})-([0-9a-f]{6})$/.exec(e.id);
    if (!m || map.hasImage(e.id)) return;
    const size = 12;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const px = size * ratio;
    const c = document.createElement('canvas');
    c.width = c.height = px;
    const g = c.getContext('2d');
    g.strokeStyle = '#' + m[2];
    g.lineWidth = 2.2 * ratio;
    g.lineCap = 'square';
    // Down-left to up-right, and the two corners again so the tile repeats
    // without a seam.
    [[0, px, px, 0], [-px / 2, px / 2, px / 2, -px / 2], [px / 2, px * 1.5, px * 1.5, px / 2]]
      .forEach(([x0, y0, x1, y1]) => { g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); });
    map.addImage(e.id, g.getImageData(0, 0, px, px), { pixelRatio: ratio });
  }

  /* ---------- the land-use key: what is on the screen ----------
   *
   * Ori, 2/10/2026: twenty groups, each shown by its commonest look, left the
   * striped mixes out of the key altogether - the grey-and-magenta of מסחר
   * ותעסוקה by Café Tavori was in no row - and a group's swatch told you
   * nothing about which of its four looks you were facing. So the key lists
   * what is actually in view: one row for every look drawn on the screen, in
   * the name the plan gives it, the most plots first. Moving the map changes
   * it; the twenty groups are the fallback before anything has been drawn. */
  let luInView = null;
  let luTimer = null;

  function landUseKeyLater() {
    clearTimeout(luTimer);
    luTimer = setTimeout(() => {
      const layer = byId(LANDUSE_ID);
      if (!layer || !layer.on) return;
      luInView = landUseInView();
      renderLegend();
    }, 250);
  }

  function landUseInView() {
    const fill = gridFillId(LANDUSE_ID);
    if (typeof map === 'undefined' || !map || !map.getLayer(fill)) return null;
    const seen = new Set();
    const looks = new Map();
    // Tilted, the top of the screen is the horizon: a strip of orchards
    // kilometres off that would head the key. Only the near ground counts then.
    const { width, height } = map.getCanvas().getBoundingClientRect();
    const tilt = map.getPitch() > 20;
    const area = tilt ? [[width * 0.1, height * 0.35], [width * 0.9, height]]
      : [[0, 0], [width, height]];
    map.queryRenderedFeatures(area, { layers: [fill] }).forEach((f) => {
      // A polygon crossing a tile edge comes back once per tile.
      if (seen.has(f.id)) return;
      seen.add(f.id);
      const p = f.properties;
      const key = `${p.f}|${p.s || ''}`;
      const name = (p.m || p.u || '').trim();
      // By plots rather than by area: a single field of forty dunam is not
      // more of what you are looking at than the twenty houses beside it.
      const weight = 1 + Math.min(Number(p.a) || 0, 3000) / 3000;
      let look = looks.get(key);
      if (!look) {
        look = { color: p.f, stripe: p.s || undefined, weight: 0, names: new Map() };
        looks.set(key, look);
      }
      look.weight += weight;
      look.names.set(name, (look.names.get(name) || 0) + weight);
    });
    if (!looks.size) return null;
    return [...looks.values()].sort((a, b) => b.weight - a.weight).map((look) => {
      const names = [...look.names.entries()].sort((a, b) => b[1] - a[1]).map(([n]) => n);
      const more = names.length > 2 ? ` ועוד ${names.length - 2}` : '';
      return { name: names.slice(0, 2).join(' / ') + more, color: look.color,
        stripe: look.stripe, area: true };
    });
  }

  /* ---------- open to objection: the red glow ----------
   *
   * Ori, 27/9/2026: the parcels on which a plan can be objected to right now,
   * in glowing red, so that one look at the whole moshava shows them. A plan
   * is open for two months, after which nothing a resident says counts, and
   * the only notices are a sign on the plot and small print in the papers.
   *
   * Which parcels those are comes from data/objections.json, which
   * watch_objections.py writes every morning from Xplan and מבא"ת (Xplan on
   * its own knew five of the nine open that day). plan_here.js reads it and
   * hands the result here through setObjections. The glow lives with the
   * parcels because that is what it marks, and it goes on and off with them. */
  const OBJ_RED = '#ff1744';
  let objections = { ids: [], points: [], shapes: [], rows: [] };
  let pulseOn = false;

  const objFilter = () => ['in', ['id'], ['literal', objections.ids]];
  const objPoints = () => ({
    type: 'FeatureCollection',
    features: objections.points.map((p) => ({
      type: 'Feature', properties: { num: p.num },
      geometry: { type: 'Point', coordinates: p.at }
    }))
  });
  const objShapes = () => ({
    type: 'FeatureCollection',
    features: objections.shapes.map((s) => ({
      type: 'Feature', properties: { num: s.num },
      geometry: { type: 'Polygon', coordinates: s.rings }
    }))
  });

  /** Width of the halo, the same at every zoom in pixels of ground: thin
   *  enough far out not to swallow the street, wide enough close in to read
   *  as light rather than as a thick line. */
  const haloWidth = ['interpolate', ['linear'], ['zoom'], 12, 4, 15, 9, 17, 16, 19, 26];

  function addObjectionGlow(layer) {
    if (layer.id !== PARCELS_ID) return;
    const id = layer.id;
    const src = gridSrc(id);
    const before = map.getLayer(gridNumId(id)) ? gridNumId(id) : undefined;
    if (map.getLayer(`pgo-f-${id}`)) return;
    if (!map.getSource(OBJ_PTS)) map.addSource(OBJ_PTS, { type: 'geojson', data: objPoints() });
    if (!map.getSource(OBJ_SHAPES)) map.addSource(OBJ_SHAPES, { type: 'geojson', data: objShapes() });

    // The parcels themselves.
    map.addLayer({ id: `pgo-f-${id}`, type: 'fill', source: src, filter: objFilter(),
      paint: { 'fill-color': OBJ_RED, 'fill-opacity': 0.45 } }, before);
    map.addLayer({ id: `pgo-h-${id}`, type: 'line', source: src, filter: objFilter(),
      layout: { 'line-join': 'round' },
      paint: { 'line-color': OBJ_RED, 'line-width': haloWidth, 'line-blur': haloWidth,
               'line-opacity': 0.9 } }, before);
    map.addLayer({ id: `pgo-c-${id}`, type: 'line', source: src, filter: objFilter(),
      layout: { 'line-join': 'round' },
      paint: { 'line-color': '#ffd6dc',
               'line-width': ['interpolate', ['linear'], ['zoom'], 12, 0.8, 16, 1.6, 19, 2.4] } },
      before);
    // A plan with no parcel in the file: its blue line, drawn the same way.
    map.addLayer({ id: `pgo-sf-${id}`, type: 'fill', source: OBJ_SHAPES,
      paint: { 'fill-color': OBJ_RED, 'fill-opacity': 0.45 } }, before);
    map.addLayer({ id: `pgo-sh-${id}`, type: 'line', source: OBJ_SHAPES,
      layout: { 'line-join': 'round' },
      paint: { 'line-color': OBJ_RED, 'line-width': haloWidth, 'line-blur': haloWidth,
               'line-opacity': 0.9 } }, before);
    // The disc, for the view of the whole moshava. It fades as the parcels
    // grow big enough to be seen for themselves, and is gone by the time the
    // parcel numbers come in.
    map.addLayer({ id: `pgo-p-${id}`, type: 'circle', source: OBJ_PTS,
      paint: {
        'circle-color': OBJ_RED,
        'circle-radius': ['interpolate', ['linear'], ['zoom'], 11, 17, 13, 24, 15, 32, 16.5, 40],
        'circle-blur': 0.85,
        'circle-opacity': ['interpolate', ['linear'], ['zoom'], 11, 0.95, 15, 0.7, 16.5, 0]
      } }, before);
    map.addLayer({ id: `pgo-d-${id}`, type: 'circle', source: OBJ_PTS,
      paint: {
        'circle-color': '#ffe3e7',
        'circle-radius': ['interpolate', ['linear'], ['zoom'], 11, 2.5, 15, 3.5],
        'circle-stroke-color': OBJ_RED,
        'circle-stroke-width': 1.5,
        'circle-opacity': ['interpolate', ['linear'], ['zoom'], 11, 1, 15, 0.9, 16, 0],
        'circle-stroke-opacity': ['interpolate', ['linear'], ['zoom'], 11, 1, 15, 0.9, 16, 0]
      } }, before);
    startPulse();
  }

  /** What is open, from plan_here.js: parcel ids, a point for each plan, and
   *  the blue lines of plans the file had no parcel for. Safe to call before
   *  the map or the grid exist; the glow picks it up when it is built. */
  function setObjections(next) {
    objections = {
      ids: (next && next.ids) || [],
      points: (next && next.points) || [],
      shapes: (next && next.shapes) || [],
      rows: (next && next.rows) || []        // the plans themselves, for a tap on a parcel
    };
    if (typeof map === 'undefined' || !map || !map.getStyle()) return;
    const id = PARCELS_ID;
    ['pgo-f-', 'pgo-h-', 'pgo-c-'].forEach((pre) => {
      if (map.getLayer(pre + id)) map.setFilter(pre + id, objFilter());
    });
    if (map.getSource(OBJ_PTS)) map.getSource(OBJ_PTS).setData(objPoints());
    if (map.getSource(OBJ_SHAPES)) map.getSource(OBJ_SHAPES).setData(objShapes());
    startPulse();
  }

  const objectionsNow = () => objections;

  /* A slow breath, about two seconds a cycle, so the eye finds the red on a
   * busy satellite picture. Twelve frames a second is plenty for something
   * this slow, and it stops whenever there is nothing to see: parcels off,
   * nothing open, the tab in the background. Still for anybody who asked
   * their system for less motion. */
  const stillPlease = typeof matchMedia === 'function'
    && matchMedia('(prefers-reduced-motion: reduce)').matches;

  function startPulse() {
    if (pulseOn || stillPlease) return;
    pulseOn = true;
    let last = 0;
    const tick = (t) => {
      const id = PARCELS_ID;
      const f = `pgo-f-${id}`;
      const live = typeof map !== 'undefined' && map && map.getLayer(f)
        && (objections.ids.length || objections.points.length);
      if (!live) { pulseOn = false; return; }
      if (t - last > 80 && !document.hidden
          && map.getLayoutProperty(f, 'visibility') !== 'none') {
        last = t;
        const k = 0.5 + 0.5 * Math.sin(t / 2000 * Math.PI * 2);     // 0..1
        map.setPaintProperty(f, 'fill-opacity', 0.38 + 0.3 * k);
        map.setPaintProperty(`pgo-sf-${id}`, 'fill-opacity', 0.38 + 0.3 * k);
        map.setPaintProperty(`pgo-h-${id}`, 'line-opacity', 0.55 + 0.45 * k);
        map.setPaintProperty(`pgo-sh-${id}`, 'line-opacity', 0.55 + 0.45 * k);
        map.setPaintProperty(`pgo-p-${id}`, 'circle-opacity', ['interpolate', ['linear'], ['zoom'],
          11, 0.7 + 0.3 * k, 15, 0.45 + 0.3 * k, 16.5, 0]);
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /** A raster layer: a pyramid of picture tiles, no items. Its source is
   *  tiles rather than geojson, so it takes the whole of a layer's map work
   *  on its own instead of threading through the geojson path with a special
   *  case at every turn.
   *
   *  Tiles and not a single image with four corners, which is what the first
   *  version was: MapLibre 4.7 paints the map into the terrain's tiles when
   *  the terrain is on, and past zoom 16 some of those never found the one
   *  image, so the canopy stopped along a straight line through town. Tiles
   *  are what the satellite basemap is, and it has never had that problem.
   *  `bounds` keeps the map from asking for tiles outside the picture at
   *  all, so a pan to the sea costs no 404s. */
  function addRasterLayer(layer) {
    const src = srcId(layer.id);
    if (!map.getSource(src)) {
      map.addSource(src, {
        type: 'raster',
        tiles: [layer.tiles],
        tileSize: layer.tileSize,
        minzoom: layer.minzoom,
        maxzoom: layer.maxzoom,
        bounds: layer.tileBounds
      });
    }
    if (map.getLayer(rasterId(layer.id))) return;
    map.addLayer({
      id: rasterId(layer.id),
      type: 'raster',
      source: src,
      paint: {
        // Solid enough to read as shade, thin enough to see the street under
        // it. The fade is off because a picture that dissolves in over a
        // second reads as the map loading, not as a layer arriving.
        'raster-opacity': 0.62,
        'raster-fade-duration': 0
      }
    }, underLabels());
  }

  /** Build every source and layer. Re-run after each style change, because
   *  setStyle drops anything we added. */
  function addToMap() {
    if (typeof map === 'undefined' || !map) return;
    // Both of them: a layer that has since lost its areas would otherwise
    // leave shapeFeature pointing at positions nothing occupies any more.
    feature.clear();
    shapeFeature.clear();

    // A layer deleted since the last run leaves its GL layers and its source
    // behind. Sources go last: removing one still in use throws.
    const live = new Set(list.map((l) => l.id));
    const gone = new Set();
    map.getStyle().layers.forEach((gl) => {
      const match = /^(?:ln|gl|hl|pt|lb|hit|ras)-(.+)$/.exec(gl.id);
      if (match && !live.has(match[1]) && map.getLayer(gl.id)) {
        map.removeLayer(gl.id);
        gone.add(match[1]);
      }
    });
    gone.forEach((id) => {
      if (map.getSource(srcId(id))) map.removeSource(srcId(id));
    });

    list.forEach((layer) => {
      // Nothing of a waypoints layer is drawn through WebGL - its pins are HTML
      // markers that app.js places from markerWaypoints - so it wants neither a
      // source nor a layer, and an empty line layer would only sit there
      // collecting click handlers for features that never exist.
      if (layer.kind === 'waypoints') return;
      // And nothing of a raster layer is geojson.
      if (layer.kind === 'raster') { addRasterLayer(layer); return; }

      const src = srcId(layer.id);
      if (map.getSource(src)) {
        map.getSource(src).setData(geojson(layer));
      } else {
        map.addSource(src, { type: 'geojson', data: geojson(layer) });
      }
      if (map.getLayer(hitId(layer.id))) return;

      // Areas first, so the dots and their labels land on top of them.
      if (hasShapes(layer)) addShapeLayers(layer);
      if (layer.kind === 'places') addPlaceLayers(layer);
      else addLineLayers(layer);
      // No per-layer handlers here, for the click or for the hover cursor:
      // both are one listener over every layer, see wirePicking.
    });
    wirePicking();

    applyVisibility();
    // Every source here is either brand new - setStyle threw the old ones away
    // - or has just been handed a fresh array. Either way the highlight has to
    // be put back on; see paintHighlight.
    paintHighlight();
  }

  /* ---------- picking a line with a finger ----------
   *
   * A tap has to end up on one trail, and several can answer it at once. The
   * hit line is a flat 22 pixels so that a fingertip need not land on the
   * stroke itself, but 22 pixels is 15 metres of ground at z18 and seventy at
   * z15 - so at a junction, or anywhere two shortcuts run alongside, three of
   * them are under the finger together.
   *
   * MapLibre hands those back in the order it drew them, which is the order
   * they sit in the tile and has nothing to do with where the finger was. One
   * listener per layer made it worse still: several fired for the same tap and
   * the last one registered won. Between them, tapping a trail would open the
   * one next to it - the pane naming one shortcut while another glowed (Ori,
   * 24/9/2026, on the satellite background where the trails are easiest to aim
   * at and so the miss is plainest).
   *
   * One listener over every layer, and the nearest line wins. */

  /** How far a tap is from a line, in units proportional to metres.
   *
   *  Degrees, with longitude squeezed by the latitude - not pixels. The map
   *  can be tilted over terrain, where a pixel near the horizon is a hundred
   *  metres and a pixel underfoot is one, and the question here is which trail
   *  the finger was nearest to on the ground. */
  function tapDistance(lngLat, geom) {
    const k = Math.cos(lngLat.lat * Math.PI / 180);
    const px = lngLat.lng * k;
    const py = lngLat.lat;
    // A dot has one position and no length, so it is measured to itself. It
    // competes with the lines on the same footing: a place ten metres off does
    // not outrank the trail under the finger.
    if (geom.type === 'Point') {
      return Math.hypot(geom.coordinates[0] * k - px, geom.coordinates[1] - py);
    }
    const lines = geom.type === 'MultiLineString' ? geom.coordinates
      : geom.type === 'LineString' ? [geom.coordinates] : null;
    if (!lines) return 0;             // an area answered a tap inside it: already exact
    let best = Infinity;
    lines.forEach((line) => {
      for (let i = 1; i < line.length; i++) {
        const ax = line[i - 1][0] * k, ay = line[i - 1][1];
        const bx = line[i][0] * k, by = line[i][1];
        const dx = bx - ax, dy = by - ay;
        const len = dx * dx + dy * dy;
        let t = len ? ((px - ax) * dx + (py - ay) * dy) / len : 0;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const ox = ax + t * dx - px, oy = ay + t * dy - py;
        best = Math.min(best, Math.sqrt(ox * ox + oy * oy));
      }
    });
    return best;
  }

  /* ---------- one query per gesture, not one per layer ----------
   *
   * Until 24/9/2026 every layer bound its own mouseenter and mouseleave for the
   * pointer cursor, and every plan-like layer its own click. MapLibre answers
   * each layer-scoped listener with a queryRenderedFeatures of its own, on
   * every mouse event - and with the terrain on, each of those reads pixels
   * back from the GPU twice per source, a stall of a whole display frame
   * apiece. Measured in a real Chrome window: 124 such reads over four taps,
   * two to three seconds of frozen main thread per tap, while drawing a trail.
   * A phone pays it too, since a tap is followed by synthetic mouse events.
   *
   * Now there is one click listener and one hover listener for the whole map,
   * and the hover asks only once the mouse has come to rest. */

  const HOVER_REST_MS = 80;

  /** The map layers a tap or a hover can land on, in the order they win it:
   *  lines and dots; then solid areas, the plans; then the parcel grid; then
   *  dashed areas, the blocks. A parcel is the more particular answer than
   *  the block around it, and a plan the more particular than the parcels it
   *  is drawn over. The parcels' own item layer is left out: the one parcel
   *  in it lies exactly on the grid, which already answers for it. */
  function pickLayers() {
    const have = (id) => map.getLayer(id);
    const lines = list.map((l) => hitId(l.id)).filter(have);
    const shaped = list.filter((l) => hasShapes(l) && !l.grid);
    const solid = shaped.filter((l) => !l.dash).map((l) => fillId(l.id)).filter(have);
    const dashed = shaped.filter((l) => l.dash).map((l) => fillId(l.id)).filter(have);
    const grids = list.filter((l) => l.grid).map((l) => gridFillId(l.id)).filter(have);
    return { lines, areas: solid, grids, dashed };
  }

  /** Nothing on the map is for picking while these have the map's taps. */
  function mapIsBusy() {
    return (typeof Drafts !== 'undefined' && Drafts.isDrafting())
      || (typeof Shape !== 'undefined' && Shape.isOn())
      || (typeof Split !== 'undefined' && Split.isOn())
      || (typeof PlanHere !== 'undefined' && PlanHere.isArmed())
      || (typeof Route !== 'undefined' && Route && Route.isPicking());
  }

  /** A red disc, from far out: the plan under it, in the list of what is
   *  open. Ahead of the trails, but only for a tap on the disc's middle: the
   *  disc is wide and soft, and a trail passing through its glow is still the
   *  trail. Only while the disc is visible - MapLibre answers for a circle it
   *  has faded to nothing, and close in the tap belongs to the parcel. */
  function tapOnDisc(e) {
    const disc = `pgo-p-${PARCELS_ID}`;
    if (!map.getLayer(disc) || map.getZoom() >= 15.5 || typeof PlanHere === 'undefined'
        || map.getLayoutProperty(disc, 'visibility') === 'none') return false;
    let best = null, bestD = 16;
    map.queryRenderedFeatures(e.point, { layers: [disc] }).forEach((f) => {
      const p = map.project(f.geometry.coordinates);
      const d = Math.hypot(p.x - e.point.x, p.y - e.point.y);
      if (d <= bestD) { bestD = d; best = f; }
    });
    if (!best) return false;
    PlanHere.showOpen(best.properties.num);
    return true;
  }

  /** The designation under a resting mouse, in a small label beside it - the
   *  answer to "what is this colour" without a tap, which on a desktop is the
   *  one question the key cannot settle for a single plot. */
  let tip = null;
  function landUseTip(point) {
    // The land use if it is on, else the owner: the same label answers "what
    // is this colour" for either layer.
    const live = (id) => {
      const layer = byId(id);
      return point && layer && layer.on && map.getLayer(gridFillId(id)) && !map.isMoving();
    };
    const use = live(LANDUSE_ID)
      && map.queryRenderedFeatures(point, { layers: [gridFillId(LANDUSE_ID)] })[0];
    const own = !use && live(OWNERSHIP_ID)
      && map.queryRenderedFeatures(point, { layers: [gridFillId(OWNERSHIP_ID)] })[0];
    const f = use || own;
    if (!f) { if (tip) tip.hidden = true; return; }
    if (!tip) {
      tip = document.createElement('div');
      tip.className = 'lu-tip';
      map.getContainer().appendChild(tip);
    }
    const p = f.properties;
    if (own) {
      const kind = OWNERSHIP_KEY.find((k) => k.key === p.o);
      tip.innerHTML = `<b>בעלות: ${escapeHtml(kind ? kind.name : 'לא ידועה')}</b>`
        + `<span>גוש ${escapeHtml(p.g)} חלקה ${escapeHtml(p.p)}</span>`;
    } else {
      const also = p.m && p.m !== p.u ? ` (${p.m})` : '';
      tip.innerHTML = `<b>${escapeHtml(p.u)}</b>${escapeHtml(also)}`
        + `<span>תכנית ${escapeHtml(p.t)}${p.l ? ` · מגרש ${escapeHtml(p.l)}` : ''}</span>`;
    }
    tip.style.left = `${point[0]}px`;
    tip.style.top = `${point[1]}px`;
    tip.hidden = false;
  }

  let picking = false;
  function wirePicking() {
    if (picking || typeof map === 'undefined' || !map) return;
    picking = true;
    map.on('click', (e) => {
      // "מה מתוכנן כאן?" has armed the next tap. It asks about the ground, so
      // a trail lying over that ground must not swallow the tap. app.js holds
      // the same guard for the clear-the-selection handler; whichever of the
      // two listeners MapLibre reaches first, the answer is the same. The
      // drafts editor owns every tap while it is open, in the same way.
      if (mapIsBusy()) return;
      // A faded alternative walking route: app.js makes the tap choose it.
      if (typeof Route !== 'undefined' && Route && Route.altAt(e.point) != null) return;
      if (tapOnDisc(e)) return;
      const { lines, areas, grids, dashed } = pickLayers();
      const found = lines.length ? map.queryRenderedFeatures(e.point, { layers: lines }) : [];
      if (found.length) {
        let best = found[0];
        let bestD = tapDistance(e.lngLat, best.geometry);
        found.forEach((f) => {
          const d = tapDistance(e.lngLat, f.geometry);
          if (d < bestD) { bestD = d; best = f; }
        });
        select(best.properties.id, false);
        return;
      }
      // Tapping anywhere inside a plan selects it, which is how you ask "what
      // is planned for my street" without having to find its centre dot. Only
      // when no line or dot answered: a plan's area lies under the trails in
      // it, and a trail is the more particular thing to have meant.
      const inside = areas.length ? map.queryRenderedFeatures(e.point, { layers: areas }) : [];
      if (inside.length) { select(inside[0].properties.id, false); return; }
      // With the parcels on, every point in the moshava is in one of them.
      // Parcels in app.js turns the grid feature into an item and selects it.
      // The land uses tile it too. A parcel is the more particular answer, so
      // with both on it wins, and its card says what the ground under it is
      // designated for; with only the land uses on, the cell is the answer.
      const under = grids.length ? map.queryRenderedFeatures(e.point, { layers: grids }) : [];
      // A marked trail is a line, and wins over the ground it crosses. Every
      // trail under the finger goes along: the nearest is the one opened, the
      // rest are named in its card, since a red trail and שביל ישראל often
      // share the same path.
      const trails = under.filter((f) => f.layer.id === gridFillId(MARKED_ID));
      if (trails.length && typeof Marked !== 'undefined') {
        const d = (f) => tapDistance(e.lngLat, f.geometry);
        Marked.pick(trails.slice().sort((a, b) => d(a) - d(b)).map((f) => f.properties));
        return;
      }
      const use = under.find((f) => f.layer.id === gridFillId(LANDUSE_ID));
      // What is planned, then the house: both are more particular than the
      // ground they stand on. A building line is thin, so it is looked for in
      // a small box around the finger rather than under it.
      if (typeof Buildings !== 'undefined') {
        const planLine = gridLineId(PLANNED_ID);
        const near = map.getLayer(planLine) && map.getLayoutProperty(planLine, 'visibility') !== 'none'
          ? map.queryRenderedFeatures([[e.point.x - 6, e.point.y - 6], [e.point.x + 6, e.point.y + 6]],
            { layers: [planLine] }) : [];
        // A house to be demolished is the most particular of the three: it
        // is drawn around one house, inside the lot a plan has in mind.
        const doomed = under.find((f) => f.layer.id === gridFillId(DEMOLISH_ID));
        if (doomed) { Buildings.pick(DEMOLISH_ID, doomed.id, doomed.properties, e.lngLat, use ? use.properties : null); return; }
        const plan = near[0] || under.find((f) => f.layer.id === gridFillId(PLANNED_ID));
        if (plan) { Buildings.pick(PLANNED_ID, plan.id, plan.properties, e.lngLat, use ? use.properties : null); return; }
        const house = under.find((f) => f.layer.id === gridFillId(BUILDINGS_ID));
        if (house) { Buildings.pick(BUILDINGS_ID, house.id, house.properties, e.lngLat, null); return; }
      }
      const parcel = under.find((f) => f.layer.id === gridFillId(PARCELS_ID));
      // Ownership is per parcel, so with the parcels on it is one more line
      // in the parcel's card; on its own it is the parcel, by owner.
      const own = under.find((f) => f.layer.id === gridFillId(OWNERSHIP_ID));
      if (parcel && typeof Parcels !== 'undefined') {
        Parcels.pick(parcel.properties, use ? use.properties : null,
          own ? own.properties : null);
        return;
      }
      if (own && typeof Ownership !== 'undefined') {
        Ownership.pick(own.properties, use ? use.properties : null);
        return;
      }
      if (use && typeof LandUse !== 'undefined') {
        LandUse.pick(use.id, use.properties, e.lngLat);
        return;
      }
      const block = dashed.length ? map.queryRenderedFeatures(e.point, { layers: dashed }) : [];
      if (block.length) select(block[0].properties.id, false);
      // Otherwise empty ground; app.js clears the selection.
    });

    // The pointer cursor over anything pickable. A mouse only - a finger has
    // no cursor - and only once it rests, so that sweeping across the map
    // costs one query at the end rather than one per frame on the way.
    const canvas = map.getCanvas();
    let rest = null;
    canvas.addEventListener('pointermove', (e) => {
      if (e.pointerType !== 'mouse') return;
      clearTimeout(rest);
      if (e.buttons) return;                   // dragging the map
      const box = canvas.getBoundingClientRect();
      const point = [e.clientX - box.left, e.clientY - box.top];
      rest = setTimeout(() => {
        landUseTip(point);
        if (mapIsBusy() || map.isMoving()) { canvas.style.cursor = ''; return; }
        const { lines, areas, grids, dashed } = pickLayers();
        const layers = lines.concat(areas, grids, dashed);
        const over = layers.length && map.queryRenderedFeatures(point, { layers }).length;
        canvas.style.cursor = over ? 'pointer' : '';
      }, HOVER_REST_MS);
    });
    canvas.addEventListener('pointerleave', () => {
      clearTimeout(rest);
      landUseTip(null);
      canvas.style.cursor = '';
    });
  }

  /* While the arrange tool is open it draws its own draggable marker for every
   * place, and the layer's dots would sit underneath every one of them. */
  let arranging = false;
  const setArranging = (value) => { arranging = value; applyVisibility(); };


  function applyVisibility() {
    // Ahead of the map guard: the legend is HTML, and it has to be right on a
    // first load that reaches here before the style has finished loading.
    renderLegend();
    if (typeof map === 'undefined' || !map) return;
    // A grid is built the first time its layer is shown, and again after a
    // basemap switch has thrown it away. Before the loop, so that the loop
    // below finds its GL layers and gives them the layer's visibility.
    list.forEach((layer) => {
      if (!layer.grid || !layer.on || hidden(layer) || map.getLayer(gridLineId(layer.id))) return;
      try {
        addGrid(layer);
      } catch (err) {
        // Mid-way through a basemap switch the style refuses new sources;
        // addToMap runs again once it has loaded, and calls back here.
      }
    });
    list.forEach((layer) => {
      const hide = (arranging && layer.pinnable) || hidden(layer);
      const v = layer.on && !hide ? 'visible' : 'none';
      drawnIds(layer).forEach((id) => {
        if (!map.getLayer(id)) return;
        map.setLayoutProperty(id, 'visibility', !labelsOn && isText(id) ? 'none' : v);
      });
    });
  }

  /** A layer that writes names on the map, as opposed to dots or icons. The
   *  parcel numbers are not names but the layer itself, turned on to be read,
   *  and the flight draws them standing up: the switch leaves them be. */
  function isText(id) {
    if (id.startsWith('pgn-')) return false;
    const gl = map.getLayer(id);
    return !!gl && gl.type === 'symbol' && !!map.getLayoutProperty(id, 'text-field')
      && !map.getLayoutProperty(id, 'icon-image');
  }

  /** The labels switch, from app.js: the app's own words go with the
   *  basemap's. Turning them back on is the ordinary visibility pass. */
  function setLabels(on) {
    labelsOn = !!on;
    if (typeof map !== 'undefined' && map && map.getStyle()) applyVisibility();
  }

  /** Take one trail off the map while the shape editor holds it, or put it
   *  back with null. Only the drawing: it stays in the list and the index. */
  let shapingId = null;
  function setShaping(id) {
    const prev = shapingId;
    shapingId = id || null;
    [prev, shapingId].forEach((x) => {
      const l = x && layerOf(x);
      if (l) refresh(l.id);
    });
  }

  /** A layer whose colours or filter changed from outside (the tree explorer):
   *  the dots, the key and the list all follow. */
  function restyle(id) {
    refresh(id);
    renderLegend();
    onChange();
  }

  /** Push a layer's items back into its map source, after drafts change. */
  function refresh(id) {
    const layer = byId(id);
    if (!layer) return;
    reindex();
    if (typeof map !== 'undefined' && map && map.getSource(srcId(id))) {
      map.getSource(srcId(id)).setData(geojson(layer));
      // The areas live in a source of their own (see addShapeLayers), and
      // until the parcels arrived no layer ever gained or lost one after the
      // first build - so this used to redraw the dots and leave the outlines
      // as they were. The parcels layer starts with no areas at all and fills
      // from the viewport, so both cases have to work: push new shapes into an
      // existing source, and build the source the first time there is one.
      if (hasShapes(layer)) {
        const shp = shapeSrc(layer.id);
        if (map.getSource(shp)) map.getSource(shp).setData(shapeGeojson(layer));
        else {
          addShapeLayers(layer);
          // addLayer puts them on top of everything, which for a reference
          // grid is the wrong end of the map: a brown dashed net over the
          // shortcuts. Slide them back under the first layer that should be
          // above them, which is what addToMap's ordering would have done had
          // the areas existed at build time.
          const above = list.filter((l) => order(l) > order(layer))
            .flatMap(drawnIds).find((gl) => map.getLayer(gl));
          if (above) {
            map.moveLayer(fillId(layer.id), above);
            map.moveLayer(edgeId(layer.id), above);
          }
          applyVisibility();               // the new GL layers take the layer's on/off
        }
      }
      paintHighlight();
    }
    onChange();
  }

  /** Highlight one item and dim the rest, across every layer. */
  function highlight(id) {
    litId = id;
    paintHighlight();
  }

  /** Paint the current selection onto the sources.
   *
   *  Feature state lives inside the source and is keyed by the numeric feature
   *  id, which is nothing but a position in the array handed to setData. Two
   *  things follow, and both of them were bugs (Ori, 24/9/2026, from a trail
   *  named in the pane while its neighbour glowed on the map):
   *
   *  A state survives setData. A rebuild that adds or drops one item shifts
   *  every position after it, and the old states stay behind on whatever now
   *  sits at those numbers - so the trail lit is the one next to the trail
   *  chosen. Clearing each source first is what keeps the two from drifting.
   *
   *  And setStyle throws the sources away entirely, so after a basemap switch
   *  nothing was lit and nothing was dimmed at all. Hence this is called from
   *  every place that rebuilds a source, not only from select(). */
  function paintHighlight() {
    if (typeof map === 'undefined' || !map) return;
    const sources = new Set();
    [feature, shapeFeature].forEach((where) => {
      where.forEach(({ src }) => { if (map.getSource(src)) sources.add(src); });
    });
    sources.forEach((src) => map.removeFeatureState({ source: src }));
    if (litId == null) return;      // cleared is exactly what "nothing chosen" looks like
    [feature, shapeFeature].forEach((where) => {
      where.forEach(({ src, fid }, ourId) => {
        if (!map.getSource(src)) return;
        map.setFeatureState({ source: src, id: fid },
          { sel: ourId === litId, dim: ourId !== litId });
      });
    });
  }

  /* ---------- categories ----------
   *
   * Until 24/12/2026 there were four sections, and two of them held ten layers
   * each: "שבילים" mixed the initiative's own shortcuts with the bicycle plan
   * and the national marked trails, and "אחרים" was everything else. Ori asked
   * for sections of no more than four, by what a layer is about, so that the
   * name of a section is enough to know whether what you want is inside it.
   *
   * Only the initiative's own section is open on arrival. Somebody who opens
   * the sheet is usually there for the shortcuts, and the rest are one tap
   * away. Which section a layer is in is decided here, by id, rather than on
   * each layer: the layers are built in several places (some from the worker),
   * and the grouping is a fact about the sheet, not about the data. */

  const CATEGORIES = [
    { id: 'kitzur', name: 'דרך קיצור', note: 'השבילים והמקומות של היוזמה' },
    { id: 'mine', name: 'שלי', note: 'מה שהקלטת או שלחת' },
    { id: 'routes', name: 'מסלולים', note: 'מסלולים שמישהו הכין' },
    { id: 'ride', name: 'שבילים ואופניים', note: 'שבילים מסומנים ותוכנית האופניים' },
    { id: 'heritage', name: 'מורשת', note: 'שימור ותיעוד' },
    { id: 'events', name: 'מקומות ואירועים', note: 'מה יש ומה קורה' },
    { id: 'nature', name: 'עצים וגינות', note: 'עצים, צל וגינות כלבים' },
    { id: 'buildings', name: 'מבנים ותכניות', note: 'מה עומד, מה ייבנה ומה ייהרס' },
    { id: 'land', name: 'קרקע', note: 'ייעוד ובעלות' },
    { id: 'bounds', name: 'גבולות', note: 'שכונות, גושים וחלקות' },
    // The one section that is not about the moshava. It has to be its own,
    // because every other layer here answers "what is around me" and this one
    // answers "how did somebody else solve this" - and because a layer three
    // thousand kilometres away sitting among the local ones reads as a bug.
    { id: 'world', name: 'מהעולם', note: 'ערים ללמוד מהן' }
  ];

  const CAT_OF_ID = {
    [STRIPS_ID]: 'kitzur',
    [TRAILS_ID]: 'kitzur', [TRIPS_ID]: 'kitzur', [SPOTS_ID]: 'kitzur', [HAZARDS_ID]: 'kitzur',
    drafts: 'mine', [PENDING_ID]: 'mine',
    [MARKED_ID]: 'ride', 'bike-existing': 'ride', 'bike-proposed': 'ride',
    maabarot: 'heritage', [MAKOM_ID]: 'heritage', [SHIMUR_ID]: 'heritage',
    [PLACES_ID]: 'events', [HANADIV_ID]: 'events', [ART_ID]: 'events',
    [TREES_ID]: 'nature', [CANOPY_ID]: 'nature', [DOGS_ID]: 'nature',
    [BUILDINGS_ID]: 'buildings', [PLANNED_ID]: 'buildings', [DEMOLISH_ID]: 'buildings',
    [PLANS_ID]: 'buildings',
    [LANDUSE_ID]: 'land', [PUBLIC_ID]: 'land', [OWNERSHIP_ID]: 'land',
    [HOODS_ID]: 'bounds', [BLOCKS_ID]: 'bounds', [PARCELS_ID]: 'bounds'
  };

  /* A layer the table does not name goes by the section it asked for: a new
   * trail layer, an editor's (`tl-`) or a recording (`offroad-`), is a route;
   * a new places layer is a place; anything else from planning is land. */
  const CAT_FALLBACK = { trails: 'routes', places: 'events', other: 'land', world: 'world' };

  const CAT_PREF = 'dk.cats.v2';

  /* Open on arrival: the initiative's own section only, and after that each
   * is remembered per browser once somebody has folded or unfolded it. A new
   * key, because the old one's sections are gone. */
  const catOpen = (() => {
    const fresh = Object.fromEntries(CATEGORIES.map((c) => [c.id, c.id === 'kitzur']));
    try {
      const kept = JSON.parse(localStorage.getItem(CAT_PREF) || 'null');
      return kept && typeof kept === 'object' ? { ...fresh, ...kept } : fresh;
    } catch (err) {
      return fresh;
    }
  })();

  function saveCats() {
    try {
      localStorage.setItem(CAT_PREF, JSON.stringify(catOpen));
    } catch (err) {
      /* private mode: the sections simply open at their defaults next time */
    }
  }

  /** Which section a layer belongs to. */
  const catOf = (layer) => CAT_OF_ID[layer.id]
    || CAT_FALLBACK[layer.category] || 'routes';

  /* Inside a section, in the table's order, which reads as a sentence: what
   * stands, what will be built, what will go, the plans behind them. Layers
   * the table does not name keep the list's order, after those it does. */
  const CAT_RANK = Object.keys(CAT_OF_ID);
  const catMembers = (layers, cat) => layers
    .filter((l) => catOf(l) === cat)
    .map((l, i) => [l, CAT_RANK.indexOf(l.id), i])
    .sort((a, b) => ((a[1] < 0 ? 1e3 : a[1]) - (b[1] < 0 ? 1e3 : b[1])) || a[2] - b[2])
    .map(([l]) => l);

  /* ---------- the legend ---------- */

  /* A layer is drawn in one colour only when its source has nothing to sort its
   * points by. The four places layers all do have something - the appendix's
   * seven narratives, pardespedia's eight kinds of place - and the layer sheet
   * showed a single swatch for each, so the colours on the map meant nothing to
   * anybody who had not read the builder. This is the key to them. */

  const LEGEND_PREF = 'dk.legend.open.v1';

  let legendOpen = (() => {
    try {
      return localStorage.getItem(LEGEND_PREF) === '1';
    } catch (err) {
      return false;
    }
  })();

  /** What one layer contributes: its groups when its source sorts its points
   *  into any, otherwise the single colour it is drawn in.
   *
   *  Only groups with a point actually on the map are listed. A group whose
   *  places are all still unplaced - most of מקום שמור - would otherwise be a
   *  colour in the key that appears nowhere on the map. */
  function legendRows(layer) {
    // The land uses have no members to count until one is tapped, and every
    // colour is on the map the moment the layer is: the whole key, always.
    if (layer.markedKey) {
      return layer.markedKey.map((g) => ({ name: g.name, color: g.color, line: true, dash: g.dash }));
    }
    if (layer.buildingsKey) {
      return layer.buildingsKey.map((k) => ({ name: k.name, color: k.color, area: true }));
    }
    if (layer.plannedKey) {
      return layer.plannedKey.map((k) => ({ name: k.name, color: k.color,
        area: !!k.area, line: !!k.line, dash: !!k.dash }));
    }
    if (layer.ownershipKey) {
      return layer.ownershipKey.map((k) => ({ name: k.name, color: k.color, area: true, alpha: k.alpha }))
        .concat([{ name: 'יער בניהול קק"ל', color: OWNERSHIP_FOREST, line: true, dash: true }]);
    }
    if (layer.landuseGroups) {
      if (luInView && luInView.length) return luInView;
      return layer.landuseGroups.map((g) => ({
        name: g.name, color: g.color, stripe: g.stripe, area: true }));
    }
    // Every neighbourhood has its name written across it on the map, and one
    // grey row called "שכונות" explained none of the sixteen colours.
    if (layer.id === HOODS_ID) return [];
    const placed = layer.waypoints.filter((p) => !p.unplaced && !p.hidden);
    // Segments as well as places, because trips are sorted into groups too -
    // by how hard they are - and they are lines.
    const members = placed.concat(layer.segments);
    if ((layer.groups || []).length) {
      const rows = layer.groups
        .map((g) => ({
          name: g.name,
          color: g.color,
          line: layer.kind !== 'places',
          n: members.filter((m) => m.group === g.name).length
        }))
        .filter((r) => r.n);
      // A grouped layer whose members have all been left ungrouped still has
      // to appear, or the colour on the map answers to nothing.
      if (rows.length) return rows;
    }
    // A picture has no members to count, and it is on the map the moment it
    // is on: one row in its own colour, so that the green has a name.
    if (layer.kind === 'raster') {
      return [{ name: layer.name, color: layer.color, line: false, whole: true }];
    }
    if (!layer.segments.length && !placed.length) return [];
    // A trail is a line on the map, a place is a dot, and a layer drawn as
    // areas is the edge of one. The key has to be the same shape as the thing
    // it stands for.
    return [{
      name: layer.name,
      color: layer.color,
      line: layer.kind !== 'places' || hasShapes(layer),
      dash: layer.dash,
      whole: true
    }];
  }

  function renderLegend() {
    const box = document.getElementById('legend');
    if (!box) return;

    const all = list.slice().reverse().filter(shown)
      .map((layer) => ({ layer, rows: legendRows(layer) }))
      .filter((s) => s.rows.length);

    // Lines first, then the layers that break into groups. Interleaved by draw
    // order they read as a jumble: a bare row, a heading and its seven colours,
    // then another bare row with nothing to say which layer it belonged to.
    const sections = [...all.filter((s) => s.rows[0].whole),
      ...all.filter((s) => !s.rows[0].whole)];

    box.hidden = !sections.length;
    if (!sections.length) return;

    const approx = sections.some((s) =>
      s.layer.waypoints.some((p) => p.vague && !p.unplaced));

    document.getElementById('legend-body').innerHTML = sections.map(({ layer, rows }) => {
      // A one-colour layer names itself in its only row, so a heading above it
      // would just say the same thing twice.
      const title = layer.landuseGroups && luInView && luInView.length
        ? `${layer.name} · מה שעל המסך` : layer.name;
      const head = rows[0].whole ? ''
        : `<p class="lg-layer">${escapeHtml(title)}</p>`;
      return head + `<ul class="lg-rows">${rows.map((r) => `<li>
        <span class="lg-dot${r.line ? ' line' : ''}${r.dash ? ' dash' : ''}${r.area ? ' area' : ''}${r.stripe ? ' striped' : ''}${r.alpha ? ' tint' : ''}"
              style="--c:${r.color}${r.stripe ? `;--s:${r.stripe}` : ''}${r.alpha ? `;--a:${Math.round(r.alpha * 100)}%` : ''}"></span>
        <span class="lg-nm">${escapeHtml(r.name)}</span>
        ${r.n ? `<span class="lg-n">${r.n}</span>` : ''}
      </li>`).join('')}</ul>`;
    }).join('') + (approx ? `<p class="lg-foot">
      <span class="lg-dot approx" style="--c:#667571"></span>
      עיגול חיוור בטבעת צבעונית: מיקום מקורב, לפי הרחוב בלבד, לפי מקום סמוך או
      לפי חלקה שכנה. הנקודה בסביבה הנכונה ולא על המקום עצמו.</p>` : '');

    document.getElementById('legend-body').hidden = !legendOpen;
    document.getElementById('legend-btn')
      .setAttribute('aria-expanded', legendOpen ? 'true' : 'false');
    box.classList.toggle('open', legendOpen);
  }

  const legendIsOpen = () => legendOpen;
  /** A link says whether the key was open; it does not become this browser's
   *  own preference. */
  function setLegendOpen(open) {
    legendOpen = !!open;
    renderLegend();
  }

  function toggleLegend() {
    legendOpen = !legendOpen;
    try {
      localStorage.setItem(LEGEND_PREF, legendOpen ? '1' : '0');
    } catch (err) {
      /* private mode: it simply opens closed next time */
    }
    renderLegend();
  }

  /* ---------- the layer sheet ---------- */

  function summary(layer) {
    // Its items are only the parcel last tapped, so counting them would say
    // "1 חלקות" about a layer of nine thousand. The file is not read here.
    if (layer.gridStyle === 'landuse') return 'כל המושבה, לפי התכניות התקפות';
    if (layer.gridStyle === 'marked') return 'כל הארץ, מתעדכן כל לילה';
    if (layer.gridStyle === 'ownership') return 'כל החלקות הרשומות, לפי הטאבו';
    if (layer.gridStyle === 'buildings') return 'כל הבניינים במושבה, לפי מספר קומות משוער';
    if (layer.gridStyle === 'planned') return 'מגרשים ריקים, קווי בניין ומבנים מהתכניות';
    if (layer.gridStyle === 'demolish') return 'בניינים שתכנית קובעת להרוס';
    if (layer.grid) return `כל ה${layer.unit} במושבה`;
    if (layer.id === STRIPS_ID) {
      return layer.waypoints.length
        ? `${layer.waypoints.length} רצועות · חושב ב-${hebrewDate(layer.updated)}` : 'נטען…';
    }
    if (layer.kind === 'places') {
      const n = layer.waypoints.length;
      const missing = layer.waypoints.filter((p) => p.unplaced).length;
      return `${n} ${layer.unit || 'מקומות'}`
        + (missing ? ` · ${missing} עוד לא ממוקמים` : '');
    }
    // A trip is one walk, not a run of segments, so it is counted as itself.
    if (layer.kind === 'trips') {
      const metresTotal = layer.segments.reduce((sum, t) => sum + (t.length || 0), 0);
      const broken = layer.segments.filter((t) => (t.missing || []).length).length;
      if (!layer.segments.length) return 'אין עדיין טיולים. אפשר להוסיף אחד.';
      return (layer.segments.length === 1 ? 'טיול אחד'
        : `${layer.segments.length} ${layer.unit || 'טיולים'}`)
        + (metresTotal ? ` · ${(metresTotal / 1000).toFixed(1)} ק"מ סך הכל` : '')
        + (broken ? ` · ${broken} עם שביל חסר` : '');
    }

    if (layer.kind === 'waypoints') {
      const n = layer.waypoints.length;
      const shot = layer.waypoints.reduce((sum, w) => sum + (w.photos || []).length, 0);
      if (!n) return 'ריק';
      return `${n === 1 ? 'מקום אחד' : `${n} ${layer.unit || 'מקומות'}`}`
        + (shot ? ` · ${shot} תמונות` : '');
    }

    // The canopy's numbers are the survey's, not a count of anything here.
    if (layer.kind === 'raster') {
      const s = layer.stats || {};
      const bits = [];
      if (s.pct != null) bits.push(`${s.pct}% מהמושבה תחת עצים`);
      if (s.trees) bits.push(`${s.trees.toLocaleString('he-IL')} עצים`);
      return bits.join(' · ') || 'תמונה';
    }

    const n = layer.segments.length + layer.waypoints.length;
    if (!n) {
      if (layer.kind === 'drafts') return 'אין עדיין. הקלט או צייר שביל, או סמן מקום.';
      // "ריק" on the queue reads like something is broken. It is the ordinary
      // state: nobody has sent a trail in since the last one was dealt with.
      if (layer.kind === 'pending') return 'אין מה שממתין כרגע.';
      return 'ריק';
    }
    const metres = layer.segments.reduce((sum, s) => sum + (s.length || 0), 0);
    const bits = layer.segments.length || !layer.waypoints.length
      ? [`${layer.segments.length} מקטעים`] : [];
    if (metres) bits.push(metres >= 1000 ? (metres / 1000).toFixed(1) + ' ק"מ' : metres + ' מ׳');
    if (layer.waypoints.length) bits.push(`${layer.waypoints.length} נקודות`);
    return bits.join(' · ');
  }

  /** A layer's own pictures and clips, under its row in the sheet.
   *
   *  The same strip the detail pane draws for an item, and deliberately the
   *  same classes: a tile that plays gets the play triangle, a tile the
   *  side-car owns gets the remove button, and clicking one opens the same
   *  lightbox. What is different is only what it hangs off.
   *
   *  Everything before `mediaBase.length` came with the layer - `build_houten.py`
   *  writes those - and this app may not remove it, exactly as on a segment.
   *  Everything after it is in `data/media.json` and is ours.
   *
   *  The markup carries the layer's id and an index and nothing more; app.js
   *  owns the lightbox and the writes, and finds the layer by that id. */
  function layerMedia(layer, editable) {
    // The two layers that are not part of the map. The drafts live in this
    // browser's IndexedDB and nobody else has them; the queue is trails waiting
    // to be looked at and is empty most of the time. Media attached to either
    // would be filed in the shared side-car under a layer that is scaffolding,
    // and shown to every other editor for as long as it stayed there.
    if (layer.kind === 'drafts' || layer.kind === 'pending') return '';
    const photos = layer.photos || [];
    const base = (layer.mediaBase || photos).length;
    if (!photos.length && !editable) return '';
    const name = escapeHtml(layer.name);
    return `
      <div class="lay-media">
        ${photos.length ? `<div class="gallery${editable ? ' editable' : ''}">
          ${photos.map((p, i) => `<span class="shot${p.yt ? ' video' : ''}">
            <img src="${p.thumb}" data-shot="${escapeHtml(layer.id)}" data-i="${i}"
                 title="${escapeHtml(p.cap || '') || (p.yt ? 'סרטון · ' : '') + name}"
                 alt="${escapeHtml(p.cap || '') || name}" loading="lazy"
                 referrerpolicy="no-referrer">
            ${editable && i >= base ? `<button class="shot-x" data-i="${i}"
              data-lay-drop="${escapeHtml(layer.id)}"
              aria-label="${p.yt ? 'הסרת הסרטון' : 'הסרת התמונה'}">&times;</button>` : ''}
          </span>`).join('')}
        </div>` : ''}
        ${editable ? `<div class="lay-media-acts">
          <button class="lay-edit" data-lay-video="${escapeHtml(layer.id)}"
            title="סרטון שמסביר את ${name} כולה, ולא שביל אחד בתוכה">+ סרטון לשכבה</button>
          <label class="lay-edit" title="תמונות על ${name} כולה, ולא על שביל אחד בתוכה">
            + תמונות לשכבה
            <input type="file" accept="image/*" multiple hidden
                   data-lay-photos="${escapeHtml(layer.id)}"></label>
        </div>` : ''}
      </div>`;
  }

  /** The note as HTML: escaped text, with the few names a layer points at
   *  (`noteLinks`, name → URL) turned into links that open in a new tab.
   *  Notes are plain text everywhere else - residents type their own into a
   *  textarea - so the escaping comes first and the links are laid over it,
   *  never read out of it. Inside the row's label, and a link is interactive
   *  content, so clicking it follows the link without toggling the layer. */
  function noteHtml(layer) {
    let html = escapeHtml(layer.note || '');
    Object.entries(layer.noteLinks || {}).forEach(([name, url]) => {
      html = html.split(escapeHtml(name)).join(
        `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(name)}</a>`);
    });
    return html;
  }

  /** One layer's row, and whatever hangs off it. */
  function layerRow(layer, editable) {
    const rows = legendRows(layer);
    return `
      <div class="lay-row">
        <label class="lay${layer.on ? ' on' : ''}" data-id="${layer.id}">
          <input type="checkbox" ${layer.on ? 'checked' : ''}>
          <span class="lay-swatch${layer.dash ? ' dash' : ''}"
                style="--c:${layer.color}"></span>
          <span class="lay-txt">
            <span class="lay-nm">${layer.private
              ? '<span class="tag lock" title="גלויה רק למי שנכנס עם סיסמת עריכה">רק לעורכים</span>'
              : ''}${escapeHtml(layer.name)}</span>
            <span class="lay-sub">${escapeHtml(summary(layer))}</span>
            <span class="lay-note">${noteHtml(layer)}</span>
          </span>
        </label>
        ${editable && layer.own ? `<button class="lay-edit" data-edit="${layer.id}"
          aria-label="עריכת השכבה ${escapeHtml(layer.name)}">עריכה</button>` : ''}
        ${layer.on && layer.bounds ? `<button class="lay-edit" data-fly="${layer.id}"
          aria-label="הצג את ${escapeHtml(layer.name)} על המפה">טוס לשם</button>` : ''}
      </div>
      ${layer.on && rows.length && !rows[0].whole ? `
        <ul class="lay-legend">${rows.map((r) => `<li>
          <span class="lg-dot" style="--c:${r.color}"></span>${escapeHtml(r.name)}
        </li>`).join('')}</ul>` : ''}
      ${layer.id === TREES_ID && layer.on ? `
        <button class="lay-add places" data-trees="1">סייר העצים: צבע, סינון וחתכים${
          layer.filtered ? ' · מסונן' : ''}</button>` : ''}
      ${editable && layer.pinnable ? `
        <button class="lay-add places" data-arrange="1">סידור מיקומי המקומות${
          layer.waypoints.filter((p) => p.unplaced).length
            ? ` · ${layer.waypoints.filter((p) => p.unplaced).length} עוד לא ממוקמים` : ''}
        </button>` : ''}
      ${layerMedia(layer, editable)}`;
  }

  /** What a folded section says about itself.
   *
   *  The count and the swatches matter more than they look: without them,
   *  somebody switches a layer on, folds the section, and has no way to tell
   *  from the sheet why the map is covered in pins. */
  function catHead(cat, members) {
    const on = members.filter((l) => l.on);
    const open = !!catOpen[cat.id];
    return `
      <button class="cat-head${open ? ' open' : ''}" data-cat="${cat.id}"
              aria-expanded="${open}" aria-controls="cat-${cat.id}">
        <span class="cat-tw" aria-hidden="true"></span>
        <span class="cat-txt">
          <span class="cat-nm">${escapeHtml(cat.name)}</span>
          <span class="cat-sub">${on.length
            ? (members.length === 1 ? 'דלוקה' : `${on.length} מתוך ${members.length} דלוקות`)
            : `${members.length === 1 ? 'שכבה אחת' : `${members.length} שכבות`} · ${escapeHtml(cat.note)}`}</span>
        </span>
        <span class="cat-dots" aria-hidden="true">${on.slice(0, 6).map((l) =>
          `<span class="lg-dot${l.dash ? ' line dash' : ''}" style="--c:${l.color}"></span>`
        ).join('')}</span>
      </button>`;
  }

  /** The layers the sheet lists. The queue is listed for an editor, and for a
   *  resident only once they have something of their own waiting in it, which
   *  is why the count on the clear button and the rows underneath it are drawn
   *  off the same list. */
  const inSheet = () => list.slice().reverse()
    .filter((layer) => layer.kind !== 'pending' || pendingShown(layer))
    // A private layer is not offered to somebody who may not see it: a row
    // with its name would be the whole secret.
    .filter((layer) => !privateHidden(layer));

  /** Nothing at all while there is nothing to clear. A permanent button that
   *  does nothing most of the time is one that reads as broken the first time
   *  somebody presses it on an empty map. */
  function clearButton() {
    const lit = inSheet().filter((l) => l.on).length;
    if (!lit) return '';
    return '<button class="lay-clear" data-clearall="1">כיבוי כל השכבות'
      + `<span class="lay-clear-n">${lit === 1 ? 'שכבה אחת דלוקה'
        : `${lit} שכבות דלוקות`}</span></button>`;
  }

  function render() {
    const box = document.getElementById('layer-list');
    const editable = Store.isEditor();

    const shownLayers = inSheet();

    // The button lives in a slot that survives, so that a tick can repaint it
    // alone. Replacing the whole list on every tick would cost the scroll
    // position and the row being looked at - the same reason `paintHeads`
    // exists.
    box.innerHTML = `<div id="lay-clear-slot">${clearButton()}</div>`
      + CATEGORIES.map((cat) => {
      const members = catMembers(shownLayers, cat.id);
      if (!members.length) return '';
      const open = !!catOpen[cat.id];
      return `<section class="lay-cat${open ? ' open' : ''}">
        ${catHead(cat, members)}
        <div class="cat-body" id="cat-${cat.id}"${open ? '' : ' hidden'}>
          ${members.map((l) => layerRow(l, editable)).join('')}
          ${editable && cat.id === 'routes'
            ? '<button class="lay-add" data-newlayer="1">+ שכבת שבילים חדשה</button>'
            : ''}
        </div>
      </section>`;
    }).join('');

    // The headers summarise what is on inside them, so they go stale the moment
    // a checkbox moves. Repainting only the headers leaves the row somebody is
    // still looking at, and the scroll position, exactly where they were.
    const paintHeads = () => {
      box.querySelectorAll('.lay-cat').forEach((section) => {
        const head = section.querySelector('.cat-head');
        const cat = CATEGORIES.find((c) => c.id === head.dataset.cat);
        head.outerHTML = catHead(cat, catMembers(shownLayers, cat.id));
      });
    };

    // Same story for the clear button, which carries a count and disappears
    // when the last layer goes out. Its slot stays put, so this is one
    // innerHTML and no listener to rebind.
    const paintClear = () => {
      const slot = document.getElementById('lay-clear-slot');
      if (slot) slot.innerHTML = clearButton();
    };

    box.querySelectorAll('.lay input').forEach((tick) => {
      tick.addEventListener('change', () => {
        const layer = byId(tick.closest('.lay').dataset.id);
        layer.on = tick.checked;
        tick.closest('.lay').classList.toggle('on', layer.on);
        savePrefs();
        applyVisibility();
        onChange();
        paintHeads();
        paintClear();
        // A layer that lives somewhere else is nothing at all until the map
        // goes there. Switching it on is the request to look at it.
        if (layer.on && layer.bounds) frameLayer(layer, false);
      });
    });

    const credits = list.filter((l) => l.on && l.credit).map((l) => l.credit);
    document.getElementById('layer-credit').textContent =
      credits.length ? 'מקורות: ' + credits.join(' · ') : '';
  }

  /* Bound once on the container, so repainting a header - which replaces the
   * element - never costs it its click handler. */
  let foldWired = false;
  function wireFolding() {
    if (foldWired) return;
    foldWired = true;
    document.getElementById('layer-list').addEventListener('click', (e) => {
      const head = e.target.closest('.cat-head');
      if (!head) return;
      catOpen[head.dataset.cat] = !catOpen[head.dataset.cat];
      saveCats();
      render();
    });
  }

  function openSheet() {
    wireFolding();
    render();
    document.getElementById('layer-sheet').hidden = false;
  }

  const closeSheet = () => { document.getElementById('layer-sheet').hidden = true; };

  return {
    list, init, add, byId, item, layerOf, reindex, resetTrails, resetPlaces,
    resetMedia,
    shown, visible, visibleSegments, visibleWaypoints, markerWaypoints, trailLayers, stats,
    addToMap, applyVisibility, refresh, restyle, highlight, treeCanvas, TREE_FORMS, setArranging, setShaping, setPending, setTheme, setLabels, isText,
    legendIsOpen, setLegendOpen,
    openSheet, closeSheet, render, clearAll, setOnly, onIds,
    TRAILS_ID, SPOTS_ID, HAZARDS_ID, HAZARD_RED, PLACES_ID, PENDING_ID, ART_ID, SHIMUR_ID, MAKOM_ID, PLANS_ID,
    BLOCKS_ID, HOODS_ID, PARCELS_ID, PUBLIC_ID, LANDUSE_ID, OWNERSHIP_ID, CANOPY_ID, HANADIV_ID, TREES_ID, MARKED_ID, DOGS_ID, STRIPS_ID, TRIPS_ID, TRIP_GAP_M, DIFFICULTY,
    SOVEV_ID, BUILDINGS_ID, PLANNED_ID, DEMOLISH_ID, BUILDINGS_KEY, PLANNED_KEY, DEMOLISH_KEY,
    resolveTrip, toTrip, pathLength, metres, isLoop,
    trailHitLayers, turnOn, tripsUsing, setObjections, objectionsNow,
    set onChange(fn) { onChange = fn; }
  };
})();
