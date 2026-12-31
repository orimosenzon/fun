/* Drafts - adding a trail from inside the app.
 *
 * Two ways in, because they suit different moments:
 *   walking  the phone records the trail while you walk it. This is the honest
 *            one here: 41 of the 49 known shortcuts exist in no map at all, so
 *            there is nothing on screen to trace over.
 *   drawing  tap the corners on the map, for a trail you already know.
 *
 * Drafts live in IndexedDB on this device only, with their photos and links,
 * until somebody does something with them. An editor publishes one straight
 * into the shared dataset; everyone else sends it as a KML or GPX file and an
 * editor opens it here and publishes it. That is the same review queue either
 * way, carried by WhatsApp rather than by a server this app does not have.
 */
'use strict';

const Drafts = (() => {

  const DB = 'derech-kitzur';
  const STORE = 'drafts';
  const MAX_PX = 1600;              // photos are resized before they are stored
  const MIN_STEP_M = 4;             // GPS noise below this is not movement
  const MAX_ACC_M = 30;             // a fix vaguer than this is not a position
  /* Android hands a site that was given only "approximate location" a point
   * snapped to a grid with an accuracy of exactly 2000 m, and few updates of
   * it. Waiting does not help, so that case is told apart and explained.
   * Seen on Ori's phone on 11/10/2026: one fix at 2000 m, then silence. */
  const COARSE_M = 500;

  const MODE_TEXT = {
    walk: 'הוקלט בהליכה',
    draw: 'שורטט על המפה',
    import: 'התקבל כקובץ',
    trip: 'טיול משורשר'
  };

  /* How near a tap has to land on a shortcut to mean it. The hit line under
   * each trail is 22px wide, and a finger is wider than a tap point. */
  const TAP_PX = 10;

  /* How far the pointer may travel between press and release and still be a
   * tap rather than a pan.
   *
   * MapLibre's own `click` allows three pixels, and cancels the event outright
   * beyond that. Measured on this map: six taps with 3px of drift produced six
   * pointer-downs and *zero* clicks. That is not a slow tap, it is a lost one -
   * nothing appears, so the person taps again, and again. A fingertip drifts
   * more than three pixels nearly every time, and so does a trackpad.
   *
   * These are the ordinary platform figures instead: about ten pixels for a
   * mouse, and the wider touch slop for a finger. The cost is that a very
   * short deliberate pan now also drops a point, which "בטל נקודה" takes back
   * immediately - much the better way round. */
  const SLOP_MOUSE = 10;
  const SLOP_TOUCH = 18;

  /** Acknowledge a tap where the finger landed, straight away.
   *
   *  The point itself is drawn by MapLibre, into WebGL, on the map's own render
   *  loop - so how fast it appears is not this app's to decide. Measured on a
   *  machine falling back to software rendering, a single map frame took about
   *  a second and blocked the main thread, and the new point trailed the tap by
   *  a second or two. Somebody watching that has no way to tell a slow tap from
   *  a lost one, so they tap again, and again, and end up with four points they
   *  did not ask for.
   *
   *  This is an ordinary DOM element instead. It costs nothing, it does not
   *  wait for a map frame, and it paints on the compositor as soon as the main
   *  thread yields - always sooner than the point it is promising. It says one
   *  thing only, and it is the thing that was missing: "your tap landed". */
  function ping(point) {
    const host = document.getElementById('map');
    if (!host) return;
    const dot = document.createElement('span');
    dot.className = 'tap-ping';
    dot.style.left = point.x + 'px';
    dot.style.top = point.y + 'px';
    host.appendChild(dot);
    // Belt and braces: animationend does not fire if the animation is skipped
    // for a person who asked for reduced motion.
    dot.addEventListener('animationend', () => dot.remove());
    setTimeout(() => dot.remove(), 900);
  }

  /** Taps on the map, bound ourselves rather than through MapLibre's `click`.
   *  Returns the function that unbinds them.
   *
   *  A second finger means a pinch and never a tap, so any pointer arriving
   *  while one is already down abandons the gesture. */
  function onMapTap(handler) {
    const canvas = map.getCanvas();
    let start = null;
    let down = 0;

    const press = (e) => {
      down += 1;
      if (down > 1 || (e.button != null && e.button !== 0)) { start = null; return; }
      start = { x: e.clientX, y: e.clientY, touch: e.pointerType === 'touch' };
    };

    const release = (e) => {
      down = Math.max(0, down - 1);
      const from = start;
      start = null;
      if (!from || down) return;
      const slop = from.touch ? SLOP_TOUCH : SLOP_MOUSE;
      if (Math.hypot(e.clientX - from.x, e.clientY - from.y) > slop) return;
      const box = canvas.getBoundingClientRect();
      // A plain {x, y} is a PointLike everywhere this is passed on to.
      const point = { x: e.clientX - box.left, y: e.clientY - box.top };
      ping(point);
      handler({ point, lngLat: map.unproject([point.x, point.y]) });
    };

    const abandon = () => { down = 0; start = null; };

    canvas.addEventListener('pointerdown', press);
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', abandon);
    return () => {
      canvas.removeEventListener('pointerdown', press);
      canvas.removeEventListener('pointerup', release);
      canvas.removeEventListener('pointercancel', abandon);
    };
  }

  let db = null;
  let rows = [];                    // raw records, newest first
  let urls = [];                    // object URLs to revoke on rebuild
  let ed = null;                    // the live editor, see startEditor()
  let ready = null;                 // init()'s promise, awaited by restore()

  /* ---------- storage ---------- */

  function open() {
    return new Promise((done, fail) => {
      const req = indexedDB.open(DB, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(STORE)) {
          req.result.createObjectStore(STORE, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => done(req.result);
      req.onerror = () => fail(req.error);
    });
  }

  function tx(mode, run) {
    return new Promise((done, fail) => {
      const t = db.transaction(STORE, mode);
      const out = run(t.objectStore(STORE));
      t.oncomplete = () => done(out && out.result !== undefined ? out.result : out);
      t.onerror = () => fail(t.error);
    });
  }

  const put = (rec) => tx('readwrite', (s) => s.put(rec));
  const drop = (id) => tx('readwrite', (s) => s.delete(id));
  const readAll = () => tx('readonly', (s) => s.getAll());

  /* ---------- geometry ---------- */

  /* A walk's path only grows, and the bar asks for its length on every paint,
   * so the sum so far is remembered and only the new points are added. Kept
   * per array, and checked against the last point it counted, so a path that
   * was cut back (an undo) is summed afresh. */
  const lengthSoFar = new WeakMap();

  function pathLength(path) {
    const seen = lengthSoFar.get(path);
    let sum = 0;
    let from = 1;
    if (seen && seen.n <= path.length && path[seen.n - 1] === seen.last) {
      sum = seen.sum;
      from = seen.n;
    }
    for (let i = from; i < path.length; i++) {
      sum += distance({ lat: path[i - 1][0], lng: path[i - 1][1] },
                      { lat: path[i][0], lng: path[i][1] });
    }
    if (path.length) lengthSoFar.set(path, { n: path.length, last: path[path.length - 1], sum });
    return Math.round(sum);
  }

  /** A stored record, presented the way the rest of the app expects a segment. */
  function toSegment(rec) {
    const photos = (rec.photos || []).map((blob, i) => {
      const url = URL.createObjectURL(blob);
      urls.push(url);
      const at = (rec.photoAt || [])[i];
      return at ? { thumb: url, full: url, at } : { thumb: url, full: url };
    });
    // A video is not a file to store, only an id to remember, so it lives in a
    // second field on the record and joins the pictures here - one gallery, one
    // browsing order, exactly as on a trail that is already on the map. Kept
    // apart in storage so that `rec.photos` stays a list of blobs and nothing
    // that walks it has to ask which kind of thing it is holding.
    const videos = rec.videos || [];
    // A place or a hazard (spot.js): a position and no line. It goes into the
    // layer's waypoints, see sync(), and app.js draws it as a pin.
    if (rec.spot) {
      return {
        id: rec.id,
        name: rec.name,
        note: rec.note || '',
        photos: [...photos, ...videos],
        videos,
        links: rec.links || [],
        lat: rec.lat,
        lng: rec.lng,
        hazard: rec.hazard || '',
        color: rec.hazard ? Layers.HAZARD_RED : '',
        spot: true,
        draft: true,
        mode: 'spot',
        created: rec.created
      };
    }
    // A trip draft holds its recipe and not its line, exactly like a published
    // one, so it is resolved here against whatever the shortcuts look like now.
    //
    // That resolution can come back empty - every shortcut it names is gone, or
    // the trails index is not populated at this instant - and this function
    // used to reach straight into path[0] for its entries. One such record threw,
    // `sync` threw with it, and *every* draft on the device vanished from the
    // list at once. A draft is somebody's unrepeatable afternoon: nothing here
    // may throw, and a record that cannot be drawn still has to be listed so
    // its owner can see it and decide what to do with it.
    const built = rec.parts ? Layers.resolveTrip(rec.parts) : null;
    const path = (built ? built.path : rec.path) || [];
    const ends = path.length
      ? [{ lat: path[0][0], lng: path[0][1] },
         { lat: path[path.length - 1][0], lng: path[path.length - 1][1] }]
      : [];
    return {
      id: rec.id,
      name: rec.name,
      note: rec.note || '',
      photos: [...photos, ...videos],
      videos,
      links: rec.links || [],
      layer: rec.layer || '',
      path,
      ...(rec.parts ? {
        trip: true,
        parts: rec.parts,
        uses: built.uses,
        missing: built.missing,
        difficulty: rec.difficulty || '',
        group: rec.difficulty || '',
        minutes: rec.minutes || Math.round((pathLength(path) / 1000) * 15),
        loop: Layers.isLoop(path)
      } : {}),
      length: pathLength(path),
      // Empty leaves it to the drafts layer's own purple, which is how a draft
      // recorded before a colour could be picked still looks.
      color: rec.color || '',
      draft: true,
      mode: rec.mode,
      created: rec.created,
      entries: ends
    };
  }

  /** Rebuild the drafts layer from storage and tell the app to repaint.
   *
   *  Every record is converted inside its own try, so that one that cannot be
   *  converted costs its owner that one draft rather than all of them. A record
   *  that fails is left in storage untouched and reported to the console; it is
   *  never dropped from IndexedDB on the strength of a rendering error. */
  function sync() {
    urls.forEach(URL.revokeObjectURL);
    urls = [];
    const layer = Layers.byId('drafts');
    const all = rows.map((rec) => {
      try {
        return toSegment(rec);
      } catch (err) {
        console.error('דרך קיצור: טיוטה שלא ניתן להציג', rec && rec.id, err);
        return null;
      }
    }).filter(Boolean);
    layer.segments = all.filter((it) => !it.spot);
    layer.waypoints = all.filter((it) => it.spot);
    Layers.refresh('drafts');
  }

  async function reload() {
    rows = (await readAll()).filter((r) => r.id !== LIVE_SHOTS).sort((a, b) => b.created - a.created);
    sync();
  }

  /* ---------- building a trip ----------
   *
   * A trip is a continuous route that chains shortcuts already on the map with
   * pieces drawn between them, so the editor has to tell two taps apart on the
   * same map: one that means "walk along this shortcut" and one that means
   * "the route goes through here". A tap that lands on a visible shortcut is
   * the first; everything else is the second.
   *
   * What is kept is the recipe - which shortcut, which way round, which drawn
   * points - and never the line it produces. layers.js resolves it. */

  /** The shortcut under a tap, if the tap was on one. */
  function trailUnder(point) {
    const layers = Layers.trailHitLayers();
    // An empty list would ask MapLibre for every layer on the map, which would
    // make a tap on a plan or a cadastral block chain something absurd.
    if (!layers.length) return null;
    const box = [[point.x - TAP_PX, point.y - TAP_PX],
                 [point.x + TAP_PX, point.y + TAP_PX]];
    const hits = map.queryRenderedFeatures(box, { layers });
    return hits.length ? hits[0].properties.id : null;
  }

  /** Re-resolve the recipe into the line the bar and the map are showing. */
  function rebuildTrip() {
    const built = Layers.resolveTrip(ed.parts);
    ed.path = built.path;
    ed.uses = built.uses;
    paintEditor();
  }

  function pushDrawn(pt) {
    ed.gap = null;
    const last = ed.parts[ed.parts.length - 1];
    // Consecutive taps extend the same drawn run rather than each becoming a
    // part of its own, so that undo takes back a point and not a whole piece.
    if (last && last.draw) last.draw.push(pt);
    else ed.parts.push({ draw: [pt] });
    rebuildTrip();
  }

  /** Add a shortcut to the end of the trip, whichever way round it has to go.
   *
   *  A trail carries a direction - the order its path was recorded in - and a
   *  trip almost never wants all of them the same way. The end nearer to where
   *  the trip currently stops is the end it joins by, and if that is the far
   *  end of the trail then the trail goes in reversed. */
  function chainTrail(id) {
    const seg = Layers.item(id);
    if (!seg || !seg.path || seg.path.length < 2) return;

    if (!ed.path.length) {
      ed.gap = null;
      ed.parts.push({ trail: id });
      rebuildTrip();
      return;
    }

    const end = ed.path[ed.path.length - 1];
    const toStart = Layers.metres(end, seg.path[0]);
    const toEnd = Layers.metres(end, seg.path[seg.path.length - 1]);
    const reversed = toEnd < toStart;
    const gap = Math.min(toStart, toEnd);

    // Beyond the threshold this is ground nobody has walked, and joining it
    // with a straight line would draw a trip through back gardens. Say what is
    // missing and let the person draw it.
    if (gap > Layers.TRIP_GAP_M) {
      ed.gap = { name: seg.name, m: Math.round(gap) };
      paintBar();
      return;
    }
    ed.gap = null;
    ed.parts.push(reversed ? { trail: id, reversed: true } : { trail: id });
    rebuildTrip();
  }

  /** Take back the last thing added: a point from the run being drawn, or the
   *  whole shortcut that was chained. */
  function undoTrip() {
    const last = ed.parts[ed.parts.length - 1];
    if (!last) return;
    if (last.draw && last.draw.length > 1) last.draw.pop();
    else ed.parts.pop();
    ed.gap = null;
    rebuildTrip();
  }

  /* ---------- surviving a reload ----------
   *
   * Everything above this line lives in `ed`, which is memory and nothing else.
   * A saved draft is safe in IndexedDB, but the stretch *before* the first save
   * was not safe anywhere: a phone that locks and drops the tab, a refresh, a
   * browser reclaiming memory from a backgrounded page, and an afternoon of
   * walking or a trip chained shortcut by shortcut is gone with no trace.
   *
   * That stretch is also the longest one. Recording a walk means holding the
   * page open for the whole walk, and building a trip means tapping twenty
   * shortcuts in a row - both are far more exposed than the seconds between
   * pressing "סיום" and typing a name.
   *
   * So the live editor is mirrored into localStorage on every change and the
   * app offers it back on the next load. localStorage and not IndexedDB on
   * purpose: this write happens on every GPS fix and every tap, and it has to
   * be synchronous and cheap. What is stored is small - a recipe or a list of
   * points - and it is a mirror, never the record itself. `save()` still writes
   * the draft to IndexedDB exactly as before, and clears this on the way out.
   */

  const LIVE = 'dk.editor.v1';

  /** Older than this and the offer is noise rather than a rescue: whatever it
   *  was, the person has moved on and does not want to be asked about it. */
  const LIVE_MAX_MS = 24 * 60 * 60 * 1000;

  function saveLive() {
    try {
      if (!ed) { localStorage.removeItem(LIVE); return; }
      localStorage.setItem(LIVE, JSON.stringify({
        mode: ed.mode,
        path: ed.mode === 'trip' ? [] : ed.path,
        parts: ed.mode === 'trip' ? ed.parts : [],
        // Only the id: the record itself is in IndexedDB and re-read on restore,
        // so a name typed and a photo attached are not duplicated here.
        editingId: (ed.editing && ed.editing.id) || '',
        // The photos themselves are in IndexedDB, see keepShots().
        shots: (ed.shots || []).length,
        at: Date.now()
      }));
    } catch (err) {
      /* private mode or a full quota: the editor still works, unmirrored */
    }
  }

  /** The mirrored session, if there is one worth offering back. */
  function liveRecord() {
    try {
      const rec = JSON.parse(localStorage.getItem(LIVE) || 'null');
      if (!rec || !rec.mode) return null;
      const size = (rec.shots || 0) + (rec.mode === 'trip'
        ? (rec.parts || []).length : (rec.path || []).length);
      // Nothing was drawn yet, so there is nothing to lose and nothing to ask
      // about - the editor was merely open. Dropped rather than left behind,
      // or an empty record from a tab that opened the editor and closed it
      // would sit in storage for good.
      if (!size) { localStorage.removeItem(LIVE); return null; }
      if (Date.now() - (rec.at || 0) > LIVE_MAX_MS) {
        localStorage.removeItem(LIVE);
        return null;
      }
      return rec;
    } catch (err) {
      return null;
    }
  }

  function liveDescription(rec) {
    const shots = rec.shots ? ` ו${rec.shots === 1 ? 'תמונה אחת' : `-${rec.shots} תמונות`}` : '';
    return liveLine(rec) + shots;
  }

  function liveLine(rec) {
    if (rec.mode === 'trip') {
      const trails = rec.parts.filter((p) => p.trail).length;
      const drawn = rec.parts.filter((p) => p.draw).length;
      const bits = [];
      if (trails) bits.push(`${trails} ${trails === 1 ? 'דרך קיצור' : 'דרכי קיצור'}`);
      if (drawn) bits.push(`${drawn} ${drawn === 1 ? 'קטע מצויר' : 'קטעים מצוירים'}`);
      return `טיול עם ${bits.join(' ו')}`;
    }
    const n = rec.path.length;
    return rec.mode === 'walk'
      ? `הקלטה בהליכה עם ${n} נקודות` : `תוואי מצויר עם ${n} נקודות`;
  }

  /** Offer an interrupted session back. Called by the app once the map is up,
   *  and not from init(): reopening the editor touches the map, and at the
   *  moment the drafts load the style may not be there to touch. */
  async function restore() {
    await ready;
    const rec = liveRecord();
    if (!rec || ed) {
      if (!rec && !ed && db) drop(LIVE_SHOTS).catch(() => {});
      if (Native.isApp) glog('restore', rec ? 'skipped (editor already open)' : 'nothing to restore');
      return;
    }
    const when = new Date(rec.at).toLocaleTimeString('he-IL',
      { hour: '2-digit', minute: '2-digit' });
    glog('restore offered', liveDescription(rec), `savedAt=${when}`);
    if (!confirm(`נשארה עבודה שלא נשמרה מ-${when}: ${liveDescription(rec)}.\n\n`
               + 'להמשיך מאיפה שהפסקת?')) {
      glog('restore declined');
      localStorage.removeItem(LIVE);
      if (db) drop(LIVE_SHOTS).catch(() => {});
      return;
    }
    glog('restore accepted');
    const shots = await readShots();
    // The draft being edited comes back from IndexedDB, so the name, the note
    // and the photos already on it are all still there; only the geometry is
    // taken from the mirror, because the mirror is the newer of the two.
    const base = rec.editingId ? rows.find((r) => r.id === rec.editingId) : null;
    startEditor(rec.mode, {
      ...(base || {}),
      ...(rec.editingId ? { id: rec.editingId } : {}),
      path: rec.path || [],
      parts: rec.parts || []
    });
    if (ed && shots.length) {
      ed.shots = shots.map((s) => ({ ...s, url: URL.createObjectURL(s.blob) }));
      keepShots();
      paintShots();
      saveLive();
    }
  }

  /* ---------- photographing on the way (30/12/2026) ----------
   *
   * The camera button that is on screen for as long as a trail is being made.
   * What it takes joins the new trail by itself, on the spot it was taken.
   *
   * The camera is the phone's own, opened by a file input with `capture`: its
   * focus and its flash are better than anything a page can draw, and it asks
   * for no permission of ours.
   *
   * The spot comes from the GPS the recorder is already listening to, and not
   * from the file: most phones hand a page a photo with its location removed.
   * A fix is worth its own accuracy plus however far a person walks between it
   * and the shutter, in metres, and the photo goes where the best one says.
   * Fixes that come later keep competing, so a photo taken before the GPS had
   * settled, or while a browser page was hidden behind the camera and deaf, is
   * put right by the first good fix after it.
   *
   * Until the trail is saved the photos are kept in one row of their own in
   * IndexedDB, beside the drafts: Android may drop a page while the camera is
   * over it, and the photos have to come back with the line. */

  const LIVE_SHOTS = 'live-shots';
  const WALK_MPS = 1.2;
  const SHOT_ERR_M = 40;            // a position worse than this is not given
  const EXIF_ERR_M = 25;            // what a location in the file is taken to be worth
  const FIX_KEEP_MS = 5 * 60 * 1000;

  /** A phone, where a camera button opens a camera. */
  const canShoot = () => Native.isApp || matchMedia('(any-pointer: coarse)').matches;

  async function readShots() {
    if (!db) return [];
    try {
      const row = await tx('readonly', (s) => s.get(LIVE_SHOTS));
      return (row && row.shots) || [];
    } catch (err) { return []; }
  }

  function keepShots() {
    if (!db || !ed) return;
    const shots = ed.shots.map(({ blob, at, err, t }) => ({ blob, at, err, t }));
    (shots.length ? put({ id: LIVE_SHOTS, shots }) : drop(LIVE_SHOTS))
      .catch((err) => glog('shots not mirrored', err && err.message));
  }

  function placeShot(shot, fix) {
    if (!shot.t) return false;      // not taken just now: only its file knows where
    const err = fix.acc + (Math.abs(shot.t - fix.t) / 1000) * WALK_MPS;
    if (err > SHOT_ERR_M || err >= shot.err) return false;
    shot.at = [+fix.lat.toFixed(6), +fix.lng.toFixed(6)];
    shot.err = err;
    return true;
  }

  /** Every fix heard while the editor is open, good or not, comes through. */
  function noteFix(fix) {
    if (!ed || !ed.fixes) return;
    ed.fixes.push(fix);
    while (ed.fixes.length && fix.t - ed.fixes[0].t > FIX_KEEP_MS) ed.fixes.shift();
    const moved = ed.shots.filter((s) => placeShot(s, fix));
    if (!moved.length) return;
    moved.forEach((s) => glog('shot placed', s.at.join(','), `±${Math.round(s.err)}`));
    keepShots();
    paintShots();
  }

  /** Drawing, chaining and a finished walk have no GPS running, so a photo asks
   *  for one fix. */
  function askFix() {
    if (!navigator.geolocation) return;
    const mine = ed;
    navigator.geolocation.getCurrentPosition((pos) => {
      if (ed === mine) noteFix(fixOf(pos));
    }, (err) => glog('shot fix failed', err.message),
      { enableHighAccuracy: true, maximumAge: 0, timeout: 20000 });
  }

  const fixOf = (pos) => ({ lat: pos.coords.latitude, lng: pos.coords.longitude,
                            acc: pos.coords.accuracy, t: pos.timestamp || Date.now() });

  /** When the shutter was pressed, or null for a picture that was not taken
   *  now: where there is no camera the same button opens the gallery, and last
   *  year's photo was not taken here. */
  function shutterTime(file, exif, openedAt) {
    const fresh = (t) => t >= openedAt - 2000 && t <= Date.now() + 2000;
    const m = /^(\d{4}):(\d\d):(\d\d) (\d\d):(\d\d):(\d\d)/.exec((exif && exif.taken) || '');
    if (m) {
      const t = new Date(+m[1], m[2] - 1, +m[3], +m[4], +m[5], +m[6]).getTime();
      return fresh(t) ? t : null;
    }
    if (file.lastModified > 1e12 && !fresh(file.lastModified)) return null;
    return file.lastModified > 1e12 ? file.lastModified : Date.now();
  }

  /** Photos into the trail being made. `openedAt` is when the camera was
   *  opened; without it these were picked from the gallery. */
  function addShots(files, openedAt) {
    const mine = ed;
    if (!mine || !mine.shots) return;
    mine.shotWork = (mine.shotWork || Promise.resolve()).then(async () => {
      for (const file of files) {
        const exif = await Exif.read(file);
        const at = (exif && exif.at) || null;
        const t = openedAt ? shutterTime(file, exif, openedAt) : null;
        const blob = await shrink(file);
        if (ed !== mine) return;
        const shot = { blob, at, err: at ? EXIF_ERR_M : Infinity, t, url: URL.createObjectURL(blob) };
        mine.fixes.forEach((f) => placeShot(shot, f));
        mine.shots.push(shot);
        glog('shot', openedAt ? 'camera' : 'gallery', `taken=${t ? new Date(t).toLocaleTimeString('en-GB') : '?'}`,
          `file=${at ? 'located' : 'no location'}`,
          shot.at ? `${shot.at.join(',')} ±${Math.round(shot.err)}` : 'not placed yet');
        if (t && mine.watch == null && !mine.unwatch) askFix();
        keepShots();
        paintShots();
        saveLive();
      }
    }).catch((err) => glog('shot failed', err && err.message));
  }

  function dropShot(i) {
    if (!ed || !ed.shots[i]) return;
    const [gone] = ed.shots.splice(i, 1);
    URL.revokeObjectURL(gone.url);
    if (gone.mark) gone.mark.remove();
    keepShots();
    paintShots();
    saveLive();
  }

  function shotsHtml() {
    const n = ed.shots.length;
    return `${ed.shots.map((s, i) => `
      <span class="sp-shot"><img src="${s.url}" alt="">
        ${s.at ? '<i class="sp-at" title="תופיע על המפה במקום שבו צולמה">📍</i>' : ''}
        <button class="shot-x" data-act="unshot" data-i="${i}" aria-label="הסרת התמונה">&times;</button></span>`).join('')}
      ${canShoot() ? `<label class="sp-add${n ? '' : ' half'}"><span aria-hidden="true">📷</span>
        <b>צלם</b><input type="file" accept="image/*" capture="environment" hidden data-shoot></label>` : ''}
      <label class="sp-add${n ? '' : canShoot() ? ' half' : ' wide'}"><span aria-hidden="true">🖼️</span>
        <b>${n ? 'עוד' : 'מהגלריה'}</b><input type="file" accept="image/*" multiple hidden data-pick></label>`;
  }

  /** The count on the camera button, the pictures on the map and the row of
   *  them in the form, all from ed.shots. */
  function paintShots() {
    if (!ed || !ed.shots) return;
    const n = ed.shots.length;
    el('draft-shots-n').textContent = n;
    el('draft-shots-n').hidden = !n;
    const box = el('d-shots');
    if (box) box.innerHTML = shotsHtml();
    if (!map) return;
    ed.shots.forEach((s) => {
      if (!s.at) return;
      if (s.mark) { s.mark.setLngLat([s.at[1], s.at[0]]); return; }
      const node = document.createElement('div');
      node.className = 'photo-pin own';
      node.innerHTML = `<img src="${s.url}" alt="">`;
      s.mark = new maplibregl.Marker({ element: node }).setLngLat([s.at[1], s.at[0]]).addTo(map);
    });
  }

  /** Both camera buttons, the one over the map and the one in the form. */
  function wireShoot(root) {
    root.addEventListener('click', (e) => {
      if (!ed || !e.target.matches('input[data-shoot]')) return;
      ed.shotAt = Date.now();
      glog('camera open');
    });
    root.addEventListener('change', (e) => {
      const input = e.target;
      if (!ed || !input.files || !input.files.length) return;
      if (input.matches('input[data-shoot]')) addShots([...input.files], ed.shotAt || Date.now());
      else if (input.matches('input[data-pick]')) addShots([...input.files]);
      else return;
      input.value = '';             // or the same photo twice raises no change
    });
  }

  /* ---------- the editor ---------- */

  const EDIT_SRC = 'src-editor';

  function editorGeoJSON() {
    const line = ed.path.map(([lat, lng]) => [lng, lat]);
    // A walk gets a point every few metres, thousands of them by the end, and
    // a dot on each is a smear along the line that costs the map a feature
    // apiece. It shows its two ends only; a drawn line keeps a dot per tap,
    // because those are the handles the drawer placed.
    const n = ed.path.length;
    const dotted = ed.mode !== 'walk' ? ed.path
      : n > 1 ? [ed.path[0], ed.path[n - 1]] : ed.path;
    return {
      type: 'FeatureCollection',
      features: [
        { type: 'Feature', geometry: { type: 'LineString', coordinates: line }, properties: {} },
        ...dotted.map(([lat, lng], i) => ({
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [lng, lat] },
          properties: { end: i === 0 || i === ed.path.length - 1 ? 1 : 0 }
        }))
      ]
    };
  }

  /* ---------- the line before the map has it ----------
   *
   * A point added to a GeoJSON source does not reach the screen when setData
   * is called. The data is posted to MapLibre's worker, which re-cuts the
   * source into tiles, and only then does a frame draw it - and that worker is
   * shared with every tile the map is loading, so after a pan the point waits
   * behind them. Measured on 24/9/2026 in Chrome on a desktop GPU with the
   * terrain on: the map drew the point 200-450ms after the tap, the overlay in
   * the tap's own frame. (The seconds-long delay reported that day was a
   * different thing, the hover queries - see wirePicking in layers.js.)
   *
   * So while the map catches up, the same line and dots are drawn as SVG over
   * it, synchronously, in the tap's own frame. The overlay follows the camera
   * on every `move`, and steps aside once the map is idle again - by then the
   * map is drawing exactly what it showed. Drawing and trips only: a walk adds
   * points at the GPS's pace, and nobody is waiting on a tap there. */

  const SVG_NS = 'http://www.w3.org/2000/svg';
  let ghost = null;                 // { svg, line, dots, seq } while shown
  let ghostSeq = 0;

  function ghostPaint() {
    if (!ghost || !ed) return;
    const pts = ed.path.map(([lat, lng]) => map.project([lng, lat]));
    ghost.line.setAttribute('points',
      pts.map((p) => p.x.toFixed(1) + ',' + p.y.toFixed(1)).join(' '));
    const dots = ghost.dots;
    while (dots.childElementCount > pts.length) dots.lastChild.remove();
    while (dots.childElementCount < pts.length) {
      dots.appendChild(document.createElementNS(SVG_NS, 'circle'));
    }
    pts.forEach((p, i) => {
      const dot = dots.children[i];
      dot.setAttribute('cx', p.x.toFixed(1));
      dot.setAttribute('cy', p.y.toFixed(1));
      dot.setAttribute('r', i === 0 || i === pts.length - 1 ? 6 : 3.5);
    });
  }

  function showGhost() {
    if (!map || !ed || ed.mode === 'walk') return;
    if (!ghost) {
      const svg = document.createElementNS(SVG_NS, 'svg');
      svg.setAttribute('class', 'editor-ghost');
      svg.setAttribute('aria-hidden', 'true');
      const line = document.createElementNS(SVG_NS, 'polyline');
      line.setAttribute('class', 'ghost-line');
      const dots = document.createElementNS(SVG_NS, 'g');
      dots.setAttribute('class', 'ghost-dots');
      svg.append(line, dots);
      map.getContainer().appendChild(svg);
      ghost = { svg, line, dots };
      map.on('move', ghostPaint);
    }
    ghostPaint();
    // Only the idle that follows the latest change may take the overlay away;
    // an earlier one would uncover a map that has not drawn that change yet.
    const seq = ++ghostSeq;
    map.once('idle', () => { if (seq === ghostSeq) hideGhost(); });
  }

  function hideGhost() {
    if (!ghost) return;
    map.off('move', ghostPaint);
    ghost.svg.remove();
    ghost = null;
  }

  function paintEditor() {
    // Ahead of the map check on purpose. Every change to the editor funnels
    // through here - a GPS fix, a tap, an undo, a chained shortcut - which
    // makes this the one place the mirror has to be written, and a browser
    // without WebGL still has work in `ed` that is worth not losing.
    saveLive();
    if (!map) return;
    showGhost();
    if (!map.getSource(EDIT_SRC)) {
      map.addSource(EDIT_SRC, { type: 'geojson', data: editorGeoJSON() });
      map.addLayer({
        id: 'editor-line',
        type: 'line',
        source: EDIT_SRC,
        filter: ['==', ['geometry-type'], 'LineString'],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#8e24aa', 'line-width': 5, 'line-opacity': 0.95 }
      });
      map.addLayer({
        id: 'editor-pts',
        type: 'circle',
        source: EDIT_SRC,
        filter: ['==', ['geometry-type'], 'Point'],
        paint: {
          'circle-radius': ['case', ['==', ['get', 'end'], 1], 6, 3.5],
          'circle-color': '#fff',
          'circle-stroke-color': '#8e24aa',
          'circle-stroke-width': 2.5
        }
      });
    } else {
      map.getSource(EDIT_SRC).setData(editorGeoJSON());
    }
    paintBar();
  }

  function clearEditorLayers() {
    if (!map) return;
    hideGhost();
    ['editor-line', 'editor-pts'].forEach((id) => {
      if (map.getLayer(id)) map.removeLayer(id);
    });
    if (map.getSource(EDIT_SRC)) map.removeSource(EDIT_SRC);
  }

  function paintBar() {
    if (!ed) return;
    const bar = el('draft-bar');
    const len = pathLength(ed.path);
    el('draft-len').textContent = len >= 1000
      ? (len / 1000).toFixed(2) + ' ק"מ' : len + ' מ׳';

    let state;
    if (ed.mode === 'walk') {
      state = ed.paused ? 'מושהה. לחץ המשך כדי לחזור להקליט.'
        : (ed.path.length ? `מקליט · ${ed.path.length} נקודות` : 'מחפש מיקום מדויק…');
      // The number is what tells "the GPS is warming up" (it falls) apart
      // from "this phone only gives a rough location" (it sits in hundreds).
      // The bar is narrow on a phone and cuts its text with an ellipsis, so
      // the number goes first where it cannot be the part that is cut.
      if (ed.weak && !ed.paused) state = ed.acc >= COARSE_M
        ? 'מיקום משוער בלבד, צריך מדויק'
        : `דיוק ±${ed.acc} מ׳, מחכה לטוב יותר…`;
    } else if (ed.mode === 'trip') {
      const n = (ed.uses || []).length;
      state = ed.gap
        ? `פער ${ed.gap.m} מ׳ עד "${ed.gap.name}". צייר אותו קודם.`
        : !ed.path.length
          ? 'לחץ על דרך קיצור לשרשור, או על המפה לציור'
          : n
            ? `${n} ${n === 1 ? 'שביל משורשר' : 'שבילים משורשרים'}`
            : 'קטע מצויר. אפשר לשרשר עכשיו דרך קיצור.';
    } else {
      // The bar shares its width with three buttons, so the wording stays
      // short enough not to be cut off on a narrow phone.
      state = ed.path.length < 2
        ? 'לחץ על המפה לסימון התוואי'
        : `${ed.path.length} נקודות סומנו`;
    }
    el('draft-state').textContent = state;
    // A gap is not an error state, but it is the one thing in the bar that
    // wants to be noticed, and `paused` is already the bar's "look here".
    bar.classList.toggle('paused', !!ed.paused || !!(ed.gap));
    el('draft-undo').hidden = ed.mode !== 'draw' && ed.mode !== 'trip';
    el('draft-pause').hidden = ed.mode !== 'walk';
    el('draft-pause').textContent = ed.paused ? 'המשך' : 'השהה';
    el('draft-done').disabled = ed.path.length < 2;
  }

  /* ---------- the walk log ----------
   *
   * Recording a walk is the one thing here that cannot be tried at a desk, so
   * every fix the phone hands over is written down on the phone, with what the
   * recorder made of it. Open the app with ?gpslog to read the log, copy it or
   * share it. It stays on this device: it is a trace of where somebody walked,
   * and nothing sends it anywhere unless they press share. */

  const GPS_LOG = 'dk.gpslog.v1';
  const GPS_LOG_MAX = 3000;         // lines; a few hours of walking

  /* Inside the app every line also goes to the app's own log file (see
   * Native.log), marked P for page; the app's own lines there are marked N. */
  /* The lines are kept in memory and written out together, at most every two
   * seconds and whenever the page may be about to go. Until 21/11/2026 every
   * line parsed and rewrote the whole stored log, up to 3000 lines, and a walk
   * logs a line per GPS fix: after a long walk with the screen off, the fixes
   * that had waited for the page arrived together and each paid that price,
   * and the app stood still for minutes (tests/test_walk_backlog.py). */
  let glogBuf = null;               // the stored lines, once read, plus new ones
  let glogTimer = 0;

  function glog(...parts) {
    const t = new Date().toLocaleTimeString('en-GB', { hour12: false });
    const line = `${t} P ${parts.join(' ')}`;
    Native.log(line);
    try {
      if (!glogBuf) glogBuf = JSON.parse(localStorage.getItem(GPS_LOG) || '[]');
      glogBuf.push(line);
      if (glogBuf.length > GPS_LOG_MAX + 500) glogBuf = glogBuf.slice(-GPS_LOG_MAX);
      if (!glogTimer) glogTimer = setTimeout(glogFlush, 2000);
    } catch (err) {
      /* a log is never allowed to be why the recording fails */
    }
  }

  function glogFlush() {
    clearTimeout(glogTimer);
    glogTimer = 0;
    if (!glogBuf) return;
    try {
      localStorage.setItem(GPS_LOG, JSON.stringify(glogBuf.slice(-GPS_LOG_MAX)));
    } catch (err) { /* as above */ }
  }

  /* What happens to the page itself, logged in the app always (it is the
   * suspect when a walk with the screen off is forgotten), and in a browser
   * only while a walk is on. */
  function wireLifecycle() {
    const nav = (performance.getEntriesByType && performance.getEntriesByType('navigation')[0]) || {};
    if (Native.isApp) {
      glog('==== page boot', `nav=${nav.type || '?'}`, `fileLog=${Native.hasFileLog()}`,
        `mirror=${(() => { const r = liveRecord(); return r ? liveDescription(r) : 'none'; })()}`);
    }
    const note = (what) => () => {
      if (Native.isApp || (ed && ed.mode === 'walk')) glog(what, `visibility=${document.visibilityState}`);
      // The page may not get another chance: what is buffered goes out now.
      glogFlush();
      if (ed && ed.mode === 'walk') saveLive();
    };
    document.addEventListener('freeze', note('page freeze'));
    document.addEventListener('resume', note('page resume'));
    window.addEventListener('pagehide', note('pagehide'));
    window.addEventListener('pageshow', note('pageshow'));
    document.addEventListener('visibilitychange', () => {
      if (Native.isApp && !(ed && ed.mode === 'walk')) glog('visibility', document.visibilityState);
      if (document.hidden) {
        glogFlush();
        if (ed && ed.mode === 'walk') saveLive();
      }
    });
  }

  async function showGpsLog() {
    glogFlush();
    let lines = [];
    try { lines = JSON.parse(localStorage.getItem(GPS_LOG) || '[]'); } catch (err) { /* empty */ }
    const file = await Native.readLog();
    const text = file != null
      ? (file.trim() || '(הלוג ריק.)')
      : lines.length ? lines.join('\n') : '(הלוג ריק. עוד לא הוקלטה הליכה בטלפון הזה.)';
    const box = document.createElement('div');
    box.className = 'dk-modal';
    box.style.cssText = 'position:fixed;inset:0;z-index:9999;background:#fff;color:#111;'
      + 'display:flex;flex-direction:column;padding:12px;gap:8px';
    box.innerHTML = '<div style="display:flex;gap:8px;flex-wrap:wrap">'
      + '<button data-a="share">שתף</button><button data-a="copy">העתק</button>'
      + '<button data-a="clear">נקה</button><button data-a="close">סגור</button></div>'
      + '<pre dir="ltr" style="flex:1;overflow:auto;margin:0;font:11px/1.4 monospace;'
      + 'white-space:pre-wrap;background:#f4f4f4;padding:8px"></pre>';
    box.querySelector('pre').textContent = text;
    box.addEventListener('click', async (e) => {
      const a = e.target.dataset && e.target.dataset.a;
      if (a === 'close') box.remove();
      if (a === 'clear' && confirm('למחוק את הלוג?')) {
        glogBuf = null;
        clearTimeout(glogTimer);
        glogTimer = 0;
        try { localStorage.removeItem(GPS_LOG); } catch (err) { /* nothing to drop */ }
        await Native.clearLog();
        box.remove();
      }
      if (a === 'copy') {
        try { await navigator.clipboard.writeText(text); e.target.textContent = 'הועתק'; }
        catch (err) { alert('ההעתקה לא הצליחה. אפשר לסמן את הטקסט ידנית.'); }
      }
      if (a === 'share') {
        // In the app: Android's own share sheet, the log as a file. The
        // WebView has no navigator.share, so on an older APK the button did
        // nothing at all (18/11/2026); there it now says so and copies.
        if (Native.isApp) {
          if (await Native.shareLog()) return;
          try { await navigator.clipboard.writeText(text); } catch (err) { /* told below */ }
          alert('בגרסה הזו של האפליקציה אין שיתוף. הלוג הועתק, אפשר להדביק אותו במייל. '
            + 'אחרי עדכון האפליקציה הכפתור ישלח אותו כקובץ.');
          return;
        }
        if (!navigator.share) {
          alert('אין כאן שיתוף. אפשר ללחוץ "העתק" ולהדביק במייל.');
          return;
        }
        try { await navigator.share({ title: 'לוג GPS - דרך קיצור', text }); }
        catch (err) { /* cancelled */ }
      }
    });
    document.body.appendChild(box);
  }

  /* A phone dims and locks its screen after half a minute, and a locked
   * screen stops a web page from hearing the GPS at all. So the screen is
   * held on for as long as a walk is being recorded. The browser lets go of
   * the hold whenever the tab is hidden, so it is taken again on return. */
  async function holdScreen() {
    if (!ed || ed.mode !== 'walk' || ed.lock || document.hidden || Native.isApp) return;
    if (!('wakeLock' in navigator)) { glog('wakelock unsupported'); return; }
    const mine = ed;
    try {
      const lock = await navigator.wakeLock.request('screen');
      if (ed !== mine) { lock.release(); return; }
      ed.lock = lock;
      glog('wakelock on');
      lock.addEventListener('release', () => {
        glog('wakelock released');
        if (mine.lock === lock) mine.lock = null;
      });
    } catch (err) {
      glog('wakelock failed', err.name, err.message);
    }
  }

  /* The page cannot switch precise location on; only the phone's settings
   * can. What it can try on Android is to open Chrome's own settings screen
   * through an intent link, which leaves two taps instead of a hunt. Whether
   * Chrome lets a page open that screen is not known yet (11/10/2026: to be
   * tried on Ori's phone), so the written path stays in the box either way. */
  const CHROME_SETTINGS = 'intent:com.android.chrome#Intent;scheme=package;'
    + 'action=android.settings.APPLICATION_DETAILS_SETTINGS;end';

  function tellCoarse(acc) {
    const box = document.createElement('div');
    box.className = 'dk-modal';
    box.style.cssText = 'position:fixed;inset:0;z-index:9999;background:rgba(0,0,0,.45);'
      + 'display:flex;align-items:center;justify-content:center;padding:16px';
    const android = /Android/i.test(navigator.userAgent);
    const where = Native.isIOS
      ? 'כדי לתקן: בהגדרות של האפליקציה ← מיקום, '
      : Native.isApp
      ? 'כדי לתקן: בהגדרות של האפליקציה ← הרשאות ← מיקום, '
      : 'כדי לתקן: הגדרות הטלפון ← אפליקציות ← Chrome ← הרשאות ← מיקום, ';
    box.innerHTML = '<div dir="rtl" style="background:#fff;color:#111;border-radius:14px;'
      + 'padding:18px;max-width:380px;font-size:15px;line-height:1.5">'
      + '<b style="display:block;font-size:17px;margin-bottom:6px">צריך מיקום מדויק</b>'
      + `<p style="margin:0 0 8px">הטלפון נותן ${Native.isApp ? 'לאפליקציה' : 'לדפדפן'} רק מיקום משוער (דיוק של כ-${Math.round(acc)} מ׳), `
      + 'ואיתו אי אפשר להקליט שביל.</p>'
      + `<p style="margin:0 0 14px">${where}`
      + `ולהדליק "${Native.isIOS ? 'מיקום מדויק' : 'השתמש במיקום מדויק'}". אחר כך לחזור לכאן, וההקלטה ממשיכה לבד.</p>`
      + '<div style="display:flex;gap:8px;justify-content:flex-start;flex-wrap:wrap">'
      + (android || Native.isApp ? `<button data-a="open" style="border:0;border-radius:10px;padding:10px 14px;font:inherit;font-weight:600;background:#6a1b9a;color:#fff">${Native.isApp ? 'פתח את ההגדרות' : 'פתח את הגדרות כרום'}</button>` : '')
      + '<button data-a="close" style="border:0;border-radius:10px;padding:10px 14px;font:inherit;font-weight:600;background:#eee;color:#333">הבנתי</button></div></div>';
    box.addEventListener('click', (e) => {
      const a = e.target.dataset && e.target.dataset.a;
      if (a === 'open') {
        glog('open settings', Native.isApp ? 'app' : 'chrome');
        if (Native.isApp) Native.openSettings(); else location.href = CHROME_SETTINGS;
      }
      if (a === 'close' || e.target === box) box.remove();
    });
    document.body.appendChild(box);
  }

  /* In a browser a walk stops being heard the moment the screen goes off, and
   * the next fix after it comes back is joined to the last one by a straight
   * line. The page cannot prevent that; it can say so, on the button that
   * starts a walk (Spots.ask) and here after a gap, and point Android walkers
   * to the app, which records with the screen off. */
  const SETUP_APK = 'setup.html?os=apk';
  const OFF_GAP_MS = 20000;

  function tellScreen(after) {
    const android = /Android/i.test(navigator.userAgent);
    const box = document.createElement('div');
    box.className = 'dk-modal';
    box.style.cssText = 'position:fixed;inset:0;z-index:9999;background:rgba(0,0,0,.45);'
      + 'display:flex;align-items:center;justify-content:center;padding:16px';
    const head = `ההקלטה עצרה ל-${after < 2 ? 'כדקה' : `כ-${after} דקות`}`;
    const why = 'כשהמסך כבה הדפדפן הפסיק לקבל מיקום, אז הקטע מאז הוא קו ישר ולא הדרך שהלכת.';
    box.innerHTML = '<div dir="rtl" style="background:#fff;color:#111;border-radius:14px;'
      + 'padding:18px;max-width:380px;font-size:15px;line-height:1.5">'
      + `<b style="display:block;font-size:17px;margin-bottom:6px">${head}</b>`
      + `<p style="margin:0 0 8px">${why}</p>`
      + (android
        ? '<p style="margin:0 0 14px">באפליקציית האנדרואיד של דרך קיצור ההקלטה <b>ממשיכה גם כשהמסך כבוי</b> והטלפון בכיס.</p>'
        : '<p style="margin:0 0 14px">בינתיים: להשאיר את המסך דלוק עד סוף ההליכה.</p>')
      + '<div style="display:flex;gap:8px;justify-content:flex-start;flex-wrap:wrap">'
      + (android ? '<button data-a="app" style="border:0;border-radius:10px;padding:10px 14px;font:inherit;font-weight:600;background:#6a1b9a;color:#fff">התקנת האפליקציה</button>' : '')
      + '<button data-a="close" style="border:0;border-radius:12px;padding:12px 22px;font:inherit;font-size:15px;font-weight:700;background:#1b5e20;color:#fff">הבנתי</button></div></div>';
    box.addEventListener('click', (e) => {
      const a = e.target.dataset && e.target.dataset.a;
      if (a === 'app') { glog('open setup apk'); window.open(SETUP_APK, '_blank'); }
      if (a === 'app' || a === 'close' || e.target === box) box.remove();
    });
    document.body.appendChild(box);
  }

  function onVisibility() {
    glog('visibility', document.visibilityState);
    if (!ed || ed.mode !== 'walk' || Native.isApp) return;
    if (document.hidden) { ed.hiddenAt = Date.now(); return; }
    holdScreen();
    const gone = ed.hiddenAt ? Date.now() - ed.hiddenAt : 0;
    // Hidden behind the camera this page opened: the walker stood still and
    // took a photo, and there is no missing stretch to tell them about.
    const camera = ed.shotAt && Math.abs(ed.hiddenAt - ed.shotAt) < 5000 && gone < 3 * 60000;
    ed.hiddenAt = 0;
    if (gone > OFF_GAP_MS && !camera && !ed.paused && ed.path.length) {
      glog('back after', `${Math.round(gone / 1000)}s`);
      tellScreen(Math.max(1, Math.round(gone / 60000)));
    }
  }

  function startEditor(mode, existing) {
    stopEditor(true);
    stopNav();          // the three share the top bar, and a tap on the map
    Arrange.close(true);
    deselect();         // the panel shrinks away; leave nothing stale behind it
    ed = {
      mode,
      path: existing && existing.path ? existing.path.slice() : [],
      editing: existing || null,
      paused: false,
      watch: null,
      weak: false,
      offTap: null,
      parts: [],
      uses: [],
      gap: null,
      shots: [],                    // {blob, at, err, t, url, mark}, see addShots
      fixes: [],                    // {lat, lng, acc, t}, the last few minutes
      shotAt: 0
    };
    document.body.classList.add('drafting');
    el('draft-bar').hidden = false;
    el('draft-shoot').hidden = !canShoot();
    paintShots();
    paintEditor();
    // The street names the trail will be offered as a name (askDetails), asked
    // for while there is still reception.
    if (mode !== 'trip') Split.nameFor([]).catch(() => {});
    // Counted when the editor opens rather than when it is saved, because the
    // gap between the two is the thing worth knowing: people who start and do
    // not finish are the ones the app is failing.
    if (!existing) Store.stat(mode === 'trip' ? 'trip' : 'draft');

    if (mode === 'draw') {
      if (map) ed.offTap = onMapTap((e) => {
        ed.path.push([+e.lngLat.lat.toFixed(6), +e.lngLat.lng.toFixed(6)]);
        paintEditor();
      });
      if (map && existing && existing.path.length) fitTo(existing.path);
      return;
    }

    if (mode === 'trip') {
      // You cannot chain what you cannot see, so the shortcuts come on whether
      // or not this browser had them on. Nothing is turned off again at the
      // end: having switched them on is a choice the person can now unmake.
      Layers.turnOn(Layers.TRAILS_ID);
      ed.parts = existing && existing.parts
        ? existing.parts.map((part) => ({ ...part,
            ...(part.draw ? { draw: part.draw.map((pt) => pt.slice()) } : {}) }))
        : [];
      rebuildTrip();
      if (map) ed.offTap = onMapTap((e) => {
        const id = trailUnder(e.point);
        if (id) chainTrail(id);
        else pushDrawn([+e.lngLat.lat.toFixed(6), +e.lngLat.lng.toFixed(6)]);
      });
      if (map && ed.path.length) fitTo(ed.path);
      return;
    }

    if (!navigator.geolocation) {
      alert('הדפדפן לא תומך באיתור מיקום, אז אי אפשר להקליט בהליכה. אפשר לצייר על המפה במקום.');
      stopEditor();
      return;
    }

    glog('---- walk start', existing ? `resumed ${ed.path.length}pts` : 'new',
      `visibility=${document.visibilityState}`, navigator.userAgent);
    if (navigator.permissions) {
      navigator.permissions.query({ name: 'geolocation' })
        .then((p) => glog('permission', p.state), () => {});
    }
    document.addEventListener('visibilitychange', onVisibility);
    holdScreen();

    const mine = ed;
    // A beat every 30 s while the walk is on. Beats with no fixes between them
    // mean the page is alive but deaf; no beats at all mean the page itself
    // was frozen or gone.
    ed.beat = setInterval(() => {
      if (ed !== mine) return;
      const since = mine.lastFixAt ? `${Math.round((Date.now() - mine.lastFixAt) / 1000)}s ago` : 'never';
      glog('js beat', `pts=${mine.path.length}`, `lastFix=${since}`, `visibility=${document.visibilityState}`);
    }, 30000);
    /* A fix does only what it must: decide, keep the point, write a log line.
     * Painting (the dot, the camera, the line, the bar) and the live mirror
     * wait for a quiet moment, so fixes that arrive together, as they do when
     * the phone wakes after a long time with the screen off, are painted once
     * and not once each. Before 21/11/2026 every fix repainted the whole walk
     * and rewrote it to storage, and a pile of fixes after a long walk froze
     * the app for minutes (tests/test_walk_backlog.py). */
    let paintSoon = 0;
    let savedAt = 0;
    const walkPaint = () => {
      paintSoon = 0;
      if (ed !== mine) return;
      saveLive();
      savedAt = Date.now();
      // A hidden page draws nothing anyway; the map catches up when it shows.
      if (map && here && !document.hidden) {
        drawMe();
        if (ed.path.length < 2) map.easeTo({ center: [here.lng, here.lat], zoom: 18, duration: 500 });
        // Past the first points the map is the walker's to pan, so it only
        // follows once they have walked off the edge of it.
        else if (!map.getBounds().contains([here.lng, here.lat])) {
          map.easeTo({ center: [here.lng, here.lat], duration: 500 });
        }
        paintEditor();
      } else {
        paintBar();
      }
    };
    const walkSoon = () => {
      // The mirror is the rescue if the page is killed, so a steady stream of
      // fixes may not keep pushing it back for ever.
      if (Date.now() - savedAt > 5000) { saveLive(); savedAt = Date.now(); }
      if (!paintSoon) paintSoon = setTimeout(walkPaint, 250);
    };
    ed.walkShown = () => { if (ed === mine && !document.hidden) walkSoon(); };
    document.addEventListener('visibilitychange', ed.walkShown);

    const onFix = (pos) => {
      if (ed !== mine) return;        // a native fix still on its way after stop
      ed.lastFixAt = Date.now();
      const { latitude: lat, longitude: lng, accuracy: acc } = pos.coords;
      const age = Date.now() - pos.timestamp;
      const note = (verdict) => glog('fix', `acc=${Math.round(acc)}`,
        `${lat.toFixed(5)},${lng.toFixed(5)}`, `age=${age}ms`, verdict);
      here = { lat, lng };
      noteFix(fixOf(pos));

      // A vague fix is worse than no fix: it bends the trail sideways by more
      // than the trail is wide, and that error is then stored for good.
      ed.acc = Math.round(acc);
      ed.weak = acc > MAX_ACC_M;
      if (ed.weak && acc >= COARSE_M && !ed.toldCoarse) {
        ed.toldCoarse = true;
        glog('coarse location');
        tellCoarse(acc);
      }
      if (ed.paused || ed.weak) { note(ed.paused ? 'paused' : 'weak'); walkSoon(); return; }

      const last = ed.path[ed.path.length - 1];
      if (last && distance({ lat: last[0], lng: last[1] }, { lat, lng }) < MIN_STEP_M) {
        note('still');
        walkSoon();
        return;                       // standing still, not walking
      }
      ed.path.push([+lat.toFixed(6), +lng.toFixed(6)]);
      note(`push #${ed.path.length}`);
      walkSoon();
    };
    const onError = (err) => {
      if (ed !== mine) return;
      glog('error', `code=${err.code}`, err.message);
      // A timeout is not the end of a watch: the phone keeps looking, and a
      // fix that arrives later repaints the bar over this text.
      const denied = err.code === 1 || err.code === 'NOT_AUTHORIZED';
      el('draft-state').textContent = !denied ? 'הטלפון עדיין לא מוצא מיקום. ממשיך לחפש…'
        : Native.isApp ? 'אין הרשאה למיקום. צריך לאשר אותה בהגדרות האפליקציה.'
        : 'אין הרשאה למיקום. צריך לאשר אותה בהגדרות הדפדפן.';
      el('draft-bar').classList.add('paused');
      if (denied && Native.isApp && !ed.toldDenied) {
        ed.toldDenied = true;
        if (confirm('בלי הרשאה למיקום אי אפשר להקליט בהליכה. לפתוח את הגדרות האפליקציה?')) {
          Native.openSettings();
        }
      }
    };

    ed.listen = () => {
      if (mine.unwatch || mine.watch != null) return;
      if (Native.isApp) {
        // The app's own watcher, which keeps going with the screen off.
        mine.unwatch = Native.watchWalk(onFix, onError).catch((err) => {
          glog('native watch failed', err && err.message);
          onError({ code: 2, message: String(err && err.message) });
          return null;
        });
        return;
      }
      mine.watch = navigator.geolocation.watchPosition(onFix, onError,
        { enableHighAccuracy: true, maximumAge: 0, timeout: 20000 });
    };
    ed.listen();
  }

  /** Stop hearing the GPS. "סיום" does it, and not only the send after it:
   *  until 31/12/2026 the phone went on taking the location, behind a
   *  notification that says "recording", for as long as the form was open.
   *  Going back to the line and pressing "המשך" starts it again. */
  function hush() {
    if (!ed) return;
    if (ed.watch != null) navigator.geolocation.clearWatch(ed.watch);
    if (ed.unwatch) ed.unwatch.then((stop) => stop && stop());
    ed.watch = null;
    ed.unwatch = null;
  }

  function stopEditor(quiet) {
    if (ed && ed.mode === 'walk') { glog('---- walk stop', `${ed.path.length}pts`); glogFlush(); }
    document.removeEventListener('visibilitychange', onVisibility);
    if (ed && ed.walkShown) document.removeEventListener('visibilitychange', ed.walkShown);
    if (ed && ed.beat) clearInterval(ed.beat);
    if (ed && ed.lock) { const lock = ed.lock; ed.lock = null; lock.release().catch(() => {}); }
    hush();
    if (ed && ed.offTap) ed.offTap();
    if (ed && ed.shots && ed.shots.length) {
      ed.shots.forEach((s) => { URL.revokeObjectURL(s.url); if (s.mark) s.mark.remove(); });
      if (db) drop(LIVE_SHOTS).catch(() => {});
    }
    el('draft-shoot').hidden = true;
    ed = null;
    saveLive();          // no editor, so this drops the mirror
    clearEditorLayers();
    document.body.classList.remove('drafting');
    const bar = el('draft-bar');
    if (bar) { bar.hidden = true; bar.classList.remove('paused'); }
    if (!quiet) closeSheet();
  }

  function fitTo(path) {
    const b = new maplibregl.LngLatBounds();
    path.forEach(([lat, lng]) => b.extend([lng, lat]));
    map.fitBounds(b, { padding: 70, maxZoom: 18, duration: 600 });
  }

  /* ---------- photos ---------- */

  /** Downscale before storing. Phone photos are 3-6 MB each and IndexedDB is
   *  the user's own disk quota, so full-size originals would fill it fast. */
  function shrink(file) {
    return new Promise((done) => {
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, MAX_PX / Math.max(img.width, img.height));
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
        URL.revokeObjectURL(img.src);
        // Store.squeeze, not toBlob('image/webp'): Safari answers that with a
        // PNG several megabytes big. See the note there.
        Store.squeeze(canvas, 0.82).then(done, () => done(file));
      };
      img.onerror = () => done(file);
      img.src = URL.createObjectURL(file);
    });
  }

  async function attachPhotos(id, files) {
    const rec = rows.find((r) => r.id === id);
    if (!rec) return;
    rec.photos = rec.photos || [];
    // A parallel list rather than a field on each entry, so that `rec.photos`
    // stays a list of blobs. The location is read now because shrink() is
    // where it is lost.
    rec.photoAt = rec.photoAt || [];
    for (const file of files) {
      rec.photoAt[rec.photos.length] = await Exif.locate(file);
      rec.photos.push(await shrink(file));
    }
    rec.updated = Date.now();
    await put(rec);
    await reload();
  }

  /** A draft's photos as Store.uploadAll takes them: each blob with the
   *  location attachPhotos read off the original. */
  const uploads = (rec) => ((rec && rec.photos) || [])
    .map((blob, i) => ({ blob, at: (rec.photoAt || [])[i] || null }));

  /** A video on a draft: nothing is downloaded and nothing is stored but the
   *  id, so this works offline and costs the device nothing. It travels with
   *  the trail when it is sent in or published. */
  async function addVideo(seg) {
    const url = prompt('כתובת של סרטון יוטיוב:', '');
    if (url === null) return;
    const yt = Store.youtubeId(url);
    if (!yt) { alert('זו לא כתובת של סרטון יוטיוב.'); return; }

    const rec = rows.find((r) => r.id === seg.id);
    if (!rec) return;
    rec.videos = rec.videos || [];
    if (rec.videos.some((v) => v.yt === yt)) { alert('הסרטון הזה כבר משובץ כאן.'); return; }
    rec.videos.push({ yt, thumb: Store.youtubeThumb(yt) });
    rec.updated = Date.now();
    await put(rec);
    await reload();
    select(seg.id, false);
  }

  /* ---------- export ---------- */

  // KML wants aabbggrr, which is neither the order nor the position of the
  // alpha channel that CSS uses.
  function kmlColour(hex) {
    const h = hex.replace('#', '');
    return 'ff' + h.slice(4, 6) + h.slice(2, 4) + h.slice(0, 2);
  }

  const xml = (s) => String(s || '').replace(/[&<>]/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

  function toKML(segs) {
    const places = segs.map((s) => `  <Placemark>
    <name>${xml(s.name)}</name>
    <description>${xml([s.note, `אורך ${s.length} מ׳`,
      MODE_TEXT[s.mode] || MODE_TEXT.draw,
      'נוסף דרך אפליקציית דרך קיצור'].filter(Boolean).join(' · '))}</description>
    <styleUrl>#dk</styleUrl>
    <LineString><tessellate>1</tessellate><coordinates>
      ${s.path.map(([lat, lng]) => `${lng},${lat},0`).join(' ')}
    </coordinates></LineString>
  </Placemark>`).join('\n');

    return `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
  <name>דרך קיצור · שבילים חדשים</name>
  <description>${xml(`${segs.length} שבילים שנוספו מהאפליקציה, ${new Date().toLocaleDateString('he-IL')}`)}</description>
  <Style id="dk"><LineStyle><color>${kmlColour('#8e24aa')}</color><width>4</width></LineStyle></Style>
${places}
</Document>
</kml>
`;
  }

  function toGPX(segs) {
    const tracks = segs.map((s) => `  <trk><name>${xml(s.name)}</name><trkseg>
${s.path.map(([lat, lng]) => `    <trkpt lat="${lat}" lon="${lng}"/>`).join('\n')}
  </trkseg></trk>`).join('\n');
    return `<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="דרך קיצור" xmlns="http://www.topografix.com/GPX/1/1">
${tracks}
</gpx>
`;
  }

  async function share(segs, format) {
    if (!segs.length) return;
    const kml = format === 'gpx';
    const text = kml ? toGPX(segs) : toKML(segs);
    const name = kml ? 'derech-kitzur.gpx' : 'derech-kitzur.kml';
    const type = kml ? 'application/gpx+xml' : 'application/vnd.google-earth.kml+xml';
    const file = new File([text], name, { type });

    // On a phone the share sheet reaches WhatsApp directly, which is how these
    // actually get to Yoav. On a desktop it falls back to a download.
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: 'שבילים חדשים · דרך קיצור' });
        return;
      } catch (err) {
        if (err && err.name === 'AbortError') return;
      }
    }
    const url = URL.createObjectURL(file);
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  /* ---------- sheets ---------- */

  /* The rename form borrows `ed` to reuse the save path, with no editor on
   * screen. However that form goes away - back, the x, a tap outside it - the
   * borrowed editor has to go with it. Left behind, it was an editor nobody
   * could see: on 18/12/2026 a switch to satellite repainted its line and
   * dots (app.js repaints any live editor after a basemap change), and Yoav
   * was left looking at a line with points on it and no bar, so no
   * "בטל נקודה" and no way out. */
  const closeSheet = () => {
    el('draft-sheet').hidden = true;
    if (ed && ed.renaming) stopEditor(true);
  };

  function openSheet(html) {
    el('draft-card').innerHTML = html;
    el('draft-sheet').hidden = false;
  }

  /** The extra three a trip carries and a trail does not: how far and how long,
   *  how hard, and whether it brings you back to where you left the car.
   *
   *  The minutes are pre-filled from the distance at a flat-ground pace and are
   *  a suggestion, not a claim: the field is editable and whatever is typed
   *  wins. Circular or point-to-point is not asked at all - the two ends either
   *  meet or they do not, and asking somebody to confirm what the map already
   *  knows is a question with a right answer. */
  function tripFields(cur) {
    const len = pathLength(ed.path);
    const uses = ed.uses || [];
    const loop = Layers.isLoop(ed.path, len);
    const mins = cur.minutes || Math.round((len / 1000) * 15);
    const hard = cur.difficulty || 'קל';

    return `
      <p class="sheet-lead">${len >= 1000 ? (len / 1000).toFixed(2) + ' ק"מ' : len + ' מ׳'}
        · ${loop ? 'מסלול מעגלי' : 'מקצה לקצה'}${uses.length
          ? ` · עובר ב-${uses.length} ${uses.length === 1 ? 'דרך קיצור' : 'דרכי קיצור'}`
          : ' · מצויר ביד'}</p>
      ${uses.length ? `<p class="sheet-credit trip-uses">${
        uses.map((u) => escapeHtml(u.name)).join(' ← ')}</p>` : ''}
      <div class="fld"><span>דרגת קושי</span>
        <div class="picks tight" id="d-hard-pick">
          ${Layers.DIFFICULTY.map((d) => `<label class="pick${d.name === hard ? ' on' : ''}">
            <input type="radio" name="hard" value="${d.name}" ${d.name === hard ? 'checked' : ''}>
            <span class="lay-swatch" style="--c:${d.color}"></span>
            <span>${d.name}</span></label>`).join('')}
        </div>
        <input type="hidden" id="d-hard" value="${escapeHtml(hard)}">
      </div>
      <label class="fld"><span>זמן הליכה משוער (דקות)</span>
        <input id="d-mins" type="number" min="1" max="900" value="${mins}"></label>`;
  }

  /** The one screen between a finished line and the initiative's queue.
   *
   *  Until 30/12/2026 a new trail went through three: this form ended in
   *  "שמור", which led to the draft's page, whose button led to a sheet asking
   *  for a name. Now this screen sends. What has to be asked is on it (what to
   *  call the trail, and once per phone what to call the sender), what may be
   *  added is folded away, and keeping the trail for later is the small button.
   *
   *  A draft that already exists comes here to have its words fixed, and for it
   *  the screen only saves. */
  function askDetails() {
    const cur = ed.editing || {};
    const fresh = !cur.id;
    const trip = ed.mode === 'trip';
    const editor = Store.isEditor();
    const offline = Store.writable() === false;
    const what = trip ? 'הטיול' : 'השביל';
    const len = pathLength(ed.path);

    // A layer to publish into is only worth asking about once an editor has
    // made one, and only to somebody who can publish at all.
    const targets = editor && !trip ? Layers.trailLayers() : [];
    const picker = targets.length > 1 ? `
      <label class="fld"><span>שכבה</span>
        <select id="d-layer">
          ${targets.map((l) => `<option value="${l.id === Layers.TRAILS_ID ? '' : l.id}"
            ${l.id === (cur.layer || Layers.TRAILS_ID) ? 'selected' : ''}
            >${escapeHtml(l.name)}</option>`).join('')}
        </select></label>` : '';
    /* Only for a trail bound for a layer of its own. The shortcuts layer is
     * one colour and nothing else, and the picker is not offered for it at
     * all: until 19/9/2026 it came with the green preselected, and every trail
     * added through the app carried a colour of its own without anybody
     * choosing one. */
    const colour = trip ? '' : `
      <div class="fld" id="d-colour" ${cur.layer && cur.layer !== Layers.TRAILS_ID ? '' : 'hidden'}>
        <span>צבע השביל (לא חובה)</span>
        ${Swatches.html(TRAIL_COLOURS, cur.color || '', true)}
      </div>`;

    const more = `
      <label class="fld"><span>הערה</span>
        <textarea id="d-note" rows="2" maxlength="240"
                  placeholder="${trip ? 'מתאים לעגלה, צל רוב הדרך, יש ברזייה באמצע…'
                    : 'מדרגות בקצה, חסום בחורף, מתאים לעגלה…'}"
                  >${escapeHtml(cur.note || '')}</textarea></label>
      <div class="fld"><span>קישורים</span>
        ${LinkRows.html(cur.links)}</div>`;

    const by = Store.named();
    const who = !fresh || editor || offline ? '' : by ? `
      <p class="by-line" id="d-by-line">יישלח על שם <b>${escapeHtml(by)}</b>
        <button type="button" data-act="other-name">שינוי</button></p>` : byField('');

    const go = editor
      ? '<b>פרסם למפה</b><span>ייכנס מיד לכל מי שפותח את האפליקציה</span>'
      : '<b>שלח ליוזמה</b><span>ייכנס למפה אחרי שמישהו מהיוזמה יאשר</span>';

    openSheet(`
      <header class="sheet-head">
        <h2>${fresh ? (trip ? 'טיול חדש' : 'שביל חדש') : `עדכון ${what}`}</h2>
        <button class="sheet-x" data-act="back" aria-label="חזרה">&times;</button>
      </header>
      ${trip ? tripFields(cur) : `<p class="sheet-lead">${
        len >= 1000 ? (len / 1000).toFixed(2) + ' ק"מ' : len + ' מ׳'}</p>`}
      <label class="fld"><span>שם ${what}</span>
        <input id="d-name" type="text" maxlength="60" value="${escapeHtml(cur.name || '')}"
               placeholder="${trip ? 'למשל: סובב שמורת החורש' : 'למשל: מהצפירה לבית הכנסת'}"></label>
      ${ed.shots ? `<div class="fld"><span>תמונות (לא חובה)</span>
        <div class="sp-shots" id="d-shots">${shotsHtml()}</div></div>` : ''}
      ${picker}${colour}
      ${fresh ? `<details class="more-fld"><summary>הערה וקישורים</summary>${more}</details>` : more}
      ${who}
      <p id="d-msg" class="pub-msg" hidden></p>
      ${!fresh ? '<button class="big-act primary" data-act="save"><b>שמור</b></button>'
        : offline ? `<button class="big-act primary" data-act="save"><b>שמור במכשיר</b>
            <span>אין חיבור כרגע. אפשר לשלוח אחר כך</span></button>`
        : `<button class="big-act primary" data-act="finish">${go}</button>`}
      ${ed.renaming ? '' : `<div class="small-acts">
        <button data-act="resume">חזרה לתוואי</button>
        ${fresh && !offline ? `<button data-act="save">${editor ? 'שמור כטיוטה' : 'שמור אצלי, אשלח אחר כך'}</button>` : ''}
      </div>`}`);

    // The picker follows the layer chosen in the select.
    const sel = el('d-layer');
    if (sel) sel.addEventListener('change', () => { el('d-colour').hidden = !sel.value; });

    if (fresh && !trip) offerName();
    else setTimeout(() => { const n = el('d-name'); if (n) n.focus(); }, 60);
  }

  const byField = (name) => `
      <label class="fld"><span>איך לקרוא לך</span>
        <input id="d-by" type="text" maxlength="40" value="${escapeHtml(name)}"
               placeholder="השם שייכתב ליד השביל, גם כינוי"></label>`;

  /** A name to start from, after the streets at the two ends, the way most
   *  trails on this map are named. With one in place the keyboard stays down
   *  and the send button is in view; without one the field is what is missing,
   *  so it takes the focus. */
  async function offerName() {
    const field = el('d-name');
    let name = '';
    try {
      name = await Promise.race([Split.nameFor(ed.path),
        new Promise((done) => setTimeout(done, 2500, ''))]);
    } catch (err) { /* no reception: the field stays empty */ }
    if (el('d-name') !== field || field.value) return;
    if (!name) { if (document.activeElement === document.body) field.focus(); return; }
    field.value = name.slice(0, 60);
    // Typed over in one go by somebody with a better one.
    field.addEventListener('focus', () => field.select(), { once: true });
    if (document.activeElement === field) field.select();
  }

  function formSay(text, bad) {
    const msg = el('d-msg');
    if (!msg) return;
    msg.hidden = false;
    msg.textContent = text;
    msg.className = bad ? 'pub-msg bad' : 'pub-msg';
  }

  function named() {
    if (el('d-name').value.trim()) return true;
    formSay('צריך שם. אפשר לשנות אותו אחר כך.', true);
    el('d-name').focus();
    return false;
  }

  /** The form into IndexedDB, photos and all, and the editor put away. */
  async function store() {
    const mine = ed;
    if (mine.shotWork) await mine.shotWork;      // a photo still being shrunk
    const old = mine.editing && mine.editing.id
      ? rows.find((r) => r.id === mine.editing.id) : null;
    // A copy, so that a write that fails leaves nothing half changed.
    const rec = old ? { ...old } : { id: 'draft-' + Date.now(), created: Date.now(), photos: [] };

    rec.name = el('d-name').value.trim();
    rec.note = el('d-note').value.trim();
    rec.links = LinkRows.read(el('draft-card'));
    rec.layer = el('d-layer') ? el('d-layer').value : (rec.layer || '');
    // The shortcuts layer is one colour, and a trip has none to pick.
    rec.color = rec.layer && mine.mode !== 'trip' ? Swatches.read(el('draft-card')) : '';
    if (mine.mode === 'trip') {
      rec.parts = mine.parts;
      delete rec.path;                 // the recipe is the record; the line is not
      rec.difficulty = (el('d-hard') || {}).value || '';
      const typed = parseInt((el('d-mins') || {}).value, 10);
      rec.minutes = Number.isFinite(typed) && typed > 0 ? typed : 0;
    } else {
      rec.path = mine.path;
    }
    rec.photos = [...(rec.photos || [])];
    rec.photoAt = [...(rec.photoAt || [])];
    (mine.shots || []).forEach((s) => {
      rec.photoAt[rec.photos.length] = s.at || null;
      rec.photos.push(s.blob);
    });
    rec.mode = mine.mode;
    rec.updated = Date.now();

    await put(rec);
    stopEditor(true);
    await reload();
    return rec.id;
  }

  /** Keep it on this phone and open its page. */
  async function save() {
    if (!named()) return;
    try {
      const id = await store();
      closeSheet();
      select(id);
    } catch (err) {
      formSay('לא הצלחתי לשמור: ' + err.message, true);
    }
  }

  /** Save and send in one press. On the phone first: whatever the network does
   *  next, the walk exists. */
  async function finish() {
    if (!named()) return;
    const by = el('d-by');
    if (by && !Store.setName(by.value)) {
      formSay('צריך שם. הוא מה שייכתב ליד השביל.', true);
      by.focus();
      return;
    }
    if (!(await Safety.ask())) return;     // the form stays as it was
    const name = el('d-name').value.trim();
    const lock = (on) => el('draft-card').querySelectorAll('button, input, textarea, select')
      .forEach((b) => { b.disabled = on; });
    lock(true);
    formSay('שומר…');
    let id;
    try {
      id = await store();
    } catch (err) {
      lock(false);
      formSay('לא הצלחתי לשמור: ' + err.message, true);
      return;
    }
    try {
      await deliver(id, formSay);
    } catch (err) {
      openSheet(`
        <header class="sheet-head">
          <h2>נשמר, עוד לא נשלח</h2>
          <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
        </header>
        <p class="sheet-lead"><b>${escapeHtml(name)}</b> שמור במכשיר שלך, אבל השליחה
          לא הצליחה (${escapeHtml(err.message)}). זה קורה בלי קליטה.</p>
        <p class="sheet-credit">הוא מחכה ברשימה, מסומן "לא נשלח". כשתהיה קליטה,
          פותחים אותו ולוחצים על כפתור השליחה.</p>
        <button class="big-act primary" data-act="close"><b>הבנתי</b></button>`);
      select(id, false);
    }
  }

  /** A saved draft on its way: onto the map for an editor, into the queue for
   *  anybody else. The local copy is dropped only once the write has come
   *  back, so a failure leaves the walk exactly where it was. */
  async function deliver(id, tell) {
    const seg = Layers.item(id);
    const rec = rows.find((r) => r.id === id);
    if (!seg || !rec) throw new Error('הטיוטה לא נמצאה.');
    if (!Store.isEditor()) {
      await Store.submit(seg, uploads(rec), tell);
      await drop(id);
      deselect();
      await reload();
      await refreshQueue();
      sentSheet(seg, Store.named());
      return;
    }
    const { id: liveId, doc } = seg.trip
      ? await Store.publishTrip(seg, uploads(rec), tell)
      : await Store.publish(seg, uploads(rec), tell);
    await drop(id);
    await reload();
    closeSheet();
    await reloadShared(doc);
    // Publishing consumes the draft, and a trip lands in a layer that is off
    // by default - so without this the thing you just published vanishes from
    // the screen at the moment you publish it. That is exactly what it looks
    // like when work is lost, and it is how the first published trip was
    // mistaken for a trip that had been eaten.
    if (seg.trip) Layers.turnOn(Layers.TRIPS_ID);
    select(liveId);            // open it in its new life as a published trail
  }

    /* ---------- detail pane, rendered by app.js ---------- */

  /** True once a trail with the same name shows up in the initiative's own
   *  layer, meaning the hand-off to My Maps has come full circle. */
  function landed(seg) {
    const trails = Layers.byId('trails');
    return trails.segments.some((s) => s.name.trim() === seg.name.trim());
  }

  /* ---------- a draft's page ----------
   *
   * Rewritten 10/9/2026, after somebody drew two trails and did not send either.
   *
   * The old order opened on **הגעה · נווט אליי לכאן** - offering to navigate to
   * a trail its owner had walked five seconds earlier - and put "שלח ליוזמה"
   * halfway down, in the same grey box and the same weight as "ייצוא GPX". The
   * page read as a finished thing with some options attached, and nothing on it
   * said the trail was still nowhere.
   *
   * Now it opens on the two facts that matter and nothing else: this is only on
   * your phone, and here is the one button that changes that. Everything the
   * old page offered is still here, underneath.
   *
   * `extras` is the navigation block, built by app.js because it shares that
   * code with every other kind of item. It arrives as a parameter rather than
   * being pasted above this, which is where it used to sit and what put it
   * first on the page.
   */
  function detailExtras(seg, extras = '') {
    if (seg.spot) return Spots.detailExtras(seg, extras);
    const done = landed(seg);
    const editor = Store.isEditor();
    const offline = Store.writable() === false;

    // With edit mode on, a trail goes straight onto the map. Without it, it
    // goes into the queue - which needs nothing from the sender, no account
    // and no key. Until the worker existed this hand-off was a file sent over
    // WhatsApp, and a file in a chat is a thing somebody has to remember.
    const cta = editor ? `
      <button class="send-cta" data-draft="publish">
        <span class="send-ic" aria-hidden="true">
          <svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
        </span>
        <span class="send-txt"><b>פרסם למפה</b>
          <span>ייכנס מיד לכל מי שפותח את האפליקציה</span></span>
      </button>` : `
      <button class="send-cta" data-draft="submit"${offline ? ' disabled' : ''}>
        <span class="send-ic" aria-hidden="true">
          <svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
        </span>
        <span class="send-txt"><b>שלח ליוזמה</b>
          <span>${offline
            ? 'אין חיבור כרגע. השביל נשמר אצלך ואפשר לשלוח אחר כך'
            : 'בלי הרשמה ובלי סיסמה. רק שם שייכתב לידו'}</span></span>
      </button>`;

    // The banner, and it is deliberately blunt. "טיוטה" is a word from word
    // processors and somebody reading it fast takes it to mean "saved". What
    // they need to know is that nobody else can see this.
    const state = done ? `<p class="landed">השביל הזה כבר מופיע במסד המשותף, אז אפשר
      למחוק את הטיוטה.</p>` : `
      <p class="draft-state">
        <b>${editor ? 'עוד לא פרסמת את השביל הזה.' : 'השביל הזה עוד לא נשלח.'}</b>
        הוא שמור במכשיר שלך בלבד, הוא לא על המפה, ואף אחד חוץ ממך לא רואה אותו.
        ${editor ? '' : 'כשתשלח, מישהו מהיוזמה יאשר אותו והוא ייכנס למפה של כולם.'}
      </p>`;

    return `
      ${state}
      ${cta}
      <p id="pub-msg" class="pub-msg" hidden></p>
      <h3>${done ? 'עריכה' : 'להשלים לפני השליחה'}</h3>
      <div class="acts">
        <label class="act" style="cursor:pointer"><span class="lbl">הוספת תמונות
          <span class="hint">נשמרות במכשיר ונוסעות עם השביל</span></span>
          <input type="file" accept="image/*" multiple hidden data-draft="photos"></label>
        <button class="act" data-draft="video"><span class="lbl">הוספת סרטון
          <span class="hint">${(seg.videos || []).length
            ? plural(seg.videos.length, 'סרטון אחד מצורף', 'סרטונים מצורפים')
            : 'קישור ליוטיוב, נוסע עם השביל כשתשלח אותו'}</span></span></button>
        <button class="act" data-draft="rename"><span class="lbl">שם, הערה וקישורים
          <span class="hint">${(seg.links || []).length
            ? plural(seg.links.length, 'קישור אחד', 'קישורים') : 'אתר, כתבה, ערך בוויקי'}</span></span></button>
        <button class="act" data-draft="edit"><span class="lbl">עריכת התוואי
          <span class="hint">${seg.trip ? 'לשרשר או להסיר שבילים'
            : 'לגרור, להוסיף ולמחוק נקודות וקטעים'}</span></span></button>
        ${Split.canSplit(seg) ? `<button class="act" data-draft="split"><span class="lbl">פירוק למסלולים
          <span class="hint">הקלטה ארוכה: מוצא לבד את הקטעים שמחוץ לרחובות</span></span></button>` : ''}
      </div>
      ${extras}
      <h3>עוד</h3>
      <div class="acts">
        <button class="act act-sub" data-draft="kml">
          <span class="lbl">ייצוא KML<span class="hint">קובץ, לייבוא ידני ל-My Maps</span></span></button>
        <button class="act act-sub" data-draft="gpx"><span class="lbl">ייצוא GPX
          <span class="hint">לאפליקציות הליכה וניווט</span></span></button>
        <button class="act danger" data-draft="delete"><span class="lbl">מחיקת הטיוטה</span></button>
      </div>
      <p class="src">נוצר ${new Date(seg.created).toLocaleDateString('he-IL')} ·
        ${MODE_TEXT[seg.mode] || MODE_TEXT.draw} · שמור במכשיר הזה בלבד</p>`;
  }

  /** The publish button on a draft's page. */
  async function publish(seg, btn) {
    const msg = el('pub-msg');
    const say = (text) => { msg.hidden = false; msg.textContent = text; msg.className = 'pub-msg'; };

    btn.disabled = true;
    say('מפרסם…');
    try {
      await deliver(seg.id, say);
    } catch (err) {
      btn.disabled = false;
      msg.className = 'pub-msg bad';
      msg.hidden = false;
      msg.textContent = 'הפרסום נכשל: ' + err.message + ' הטיוטה נשארה אצלך.';
    }
  }

  /* ---------- sending it in ----------
   *
   * For a draft that was kept for later; a new trail is sent from the form
   * itself, see finish(). One sheet rather than a button that fires straight
   * away, for one reason: the name. A trail on this map carries a credit, and the person who walked
   * it is the one who should choose what that credit says - so the field is
   * asked for here, at the moment it means something, rather than buried in a
   * settings screen nobody opens. It is remembered, so the second trail asks
   * nothing new.
   *
   * The sheet is also where "it is waiting for approval" is said, and said on
   * the screen the sender is already looking at. Until 10/9/2026 that sentence
   * was an alert(), the draft was consumed the same instant, and the trail
   * disappeared from their map with nothing left to look at.
   */

  let sending = null;                   // the draft the send sheet is about

  /** What is travelling with the trail. Counted apart rather than off
   *  `seg.photos`, which holds both kinds by then, because "נשלח יחד עם תמונה
   *  אחת" over a trail carrying one video and no photograph is simply wrong. */
  function mediaLine(seg) {
    const clips = (seg.videos || []).length;
    const shots = (seg.photos || []).length - clips;
    const bits = [];
    if (shots) bits.push(plural(shots, 'תמונה אחת', 'תמונות'));
    if (clips) bits.push(plural(clips, 'סרטון אחד', 'סרטונים'));
    return bits.length ? 'נשלח יחד עם ' + bits.join(' ו')
      : 'אפשר להוסיף תמונות וסרטונים גם אחרי השליחה';
  }

  function askSend(seg) {
    sending = seg;
    const what = seg.trip ? 'הטיול' : 'השביל';
    openSheet(`
      <header class="sheet-head">
        <h2>שליחה ליוזמה</h2>
        <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
      </header>
      <p class="sheet-lead">${escapeHtml(seg.name)} ייכנס לתור, ומישהו מהיוזמה
        יאשר אותו למפה. אין הרשמה, אין חשבון ואין סיסמה.</p>
      <label class="fld"><span>איך לקרוא לך</span>
        <input id="d-by" type="text" maxlength="40" value="${escapeHtml(Store.named())}"
               placeholder="השם שיופיע ליד ${what}"></label>
      <p class="sheet-credit">זה השם שייכתב כקרדיט ליד ${what} על המפה. אפשר שם
        פרטי, כינוי, מה שתרצה. הוא נשמר במכשיר שלך לפעם הבאה.</p>
      <p id="d-send-msg" class="pub-msg" hidden></p>
      <button class="big-act primary" data-act="send-now"><b>שלח את ${what}</b>
        <span>${mediaLine(seg)}</span></button>`);
    setTimeout(() => el('d-by').focus(), 60);
  }

  async function send() {
    const seg = sending;
    if (!seg) return;
    const btn = el('draft-card').querySelector('[data-act="send-now"]');
    const msg = el('d-send-msg');
    const field = el('d-by');
    const say = (text, bad) => {
      msg.hidden = false;
      msg.textContent = text;
      msg.className = bad ? 'pub-msg bad' : 'pub-msg';
    };

    const who = Store.setName(field.value);
    if (!who) { say('צריך שם. הוא מה שייכתב ליד השביל.', true); field.focus(); return; }
    if (!(await Safety.ask())) return;

    btn.disabled = true;
    field.disabled = true;
    say('שולח…');
    try {
      await deliver(seg.id, (t) => say(t));
      sending = null;
    } catch (err) {
      btn.disabled = false;
      field.disabled = false;
      say('השליחה נכשלה: ' + err.message + ' הטיוטה נשארה אצלך.', true);
    }
  }

  /** What waiting for approval looks like, on the screen they are already on. */
  function sentSheet(seg, who) {
    const what = seg.trip ? 'הטיול' : 'השביל';
    openSheet(`
      <header class="sheet-head">
        <h2>נשלח. תודה 🥾</h2>
        <button class="sheet-x" data-act="close" aria-label="סגירה">&times;</button>
      </header>
      <p class="sheet-lead"><b>${escapeHtml(seg.name)}</b> ממתין לאישור, על שם
        ${escapeHtml(who)}. מישהו מהיוזמה יעבור עליו ויוסיף אותו למפה, ומאותו
        רגע כל מי שפותח את האפליקציה יראה אותו.</p>
      <p class="sheet-credit">בינתיים ${what} מסומן על המפה בצהוב מקווקו, בשכבה
        "מה ששלחת", ורק אתה רואה אותו. אפשר להיכנס אליו ולהוסיף לו תמונות
        וסרטונים גם עכשיו.</p>
      <button class="big-act primary" data-act="close"><b>סגירה</b></button>`);
  }

  /* ---------- importing a trail somebody sent ---------- */

  function parseIncoming(text, filename) {
    const trails = [];

    if (/^\s*\{/.test(text)) {                     // our own JSON export
      const doc = JSON.parse(text);
      (doc.segments || [doc]).forEach((s) => {
        if (s.path && s.path.length > 1) trails.push({ name: s.name, note: s.note, path: s.path });
      });
      return trails;
    }

    const doc = new DOMParser().parseFromString(text, 'application/xml');
    if (doc.querySelector('parsererror')) throw new Error('הקובץ לא נקרא כ-KML או GPX תקין.');

    // KML: <Placemark><LineString><coordinates>lng,lat,alt ...
    doc.querySelectorAll('Placemark').forEach((pm) => {
      const coords = pm.querySelector('LineString > coordinates');
      if (!coords) return;
      const path = coords.textContent.trim().split(/\s+/).map((t) => {
        const [lng, lat] = t.split(',').map(Number);
        return [lat, lng];
      }).filter(([lat, lng]) => isFinite(lat) && isFinite(lng));
      if (path.length > 1) {
        trails.push({
          name: (pm.querySelector('name') || {}).textContent || filename,
          note: (pm.querySelector('description') || {}).textContent || '',
          path
        });
      }
    });

    // GPX: <trk><trkseg><trkpt lat lon>
    doc.querySelectorAll('trk').forEach((trk) => {
      const path = [...trk.querySelectorAll('trkpt')]
        .map((p) => [+p.getAttribute('lat'), +p.getAttribute('lon')]);
      if (path.length > 1) {
        trails.push({ name: (trk.querySelector('name') || {}).textContent || filename, note: '', path });
      }
    });

    if (!trails.length) throw new Error('לא מצאתי בקובץ אף תוואי.');
    return trails;
  }

  /** Bring a received file in as ordinary drafts, so an editor can look at it
   *  on the map, fix the name, and publish or discard it. */
  async function importFile(file) {
    const text = await file.text();
    const found = parseIncoming(text, file.name.replace(/\.[^.]+$/, ''));
    let last = null;
    for (const t of found) {
      const rec = {
        id: 'draft-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 6),
        name: (t.name || '').trim() || 'שביל שהתקבל',
        note: (t.note || '').trim(),
        path: t.path,
        mode: 'import',
        created: Date.now(),
        updated: Date.now(),
        photos: []
      };
      await put(rec);
      last = rec.id;
    }
    await reload();
    closeSheet();
    if (last) select(last);
    return found.length;
  }

  /** Wire the buttons detailExtras() just wrote. */
  function wireDetail(seg, root) {
    if (seg.spot) { Spots.wireDetail(seg, root); return; }
    root.querySelectorAll('[data-draft]').forEach((node) => {
      const act = node.dataset.draft;
      if (act === 'photos') {
        node.addEventListener('change', async () => {
          if (node.files && node.files.length) {
            await attachPhotos(seg.id, [...node.files]);
            select(seg.id, false);
          }
        });
        return;
      }
      node.addEventListener('click', async () => {
        if (act === 'kml' || act === 'gpx') return share([seg], act);
        if (act === 'publish') return publish(seg, node);
        if (act === 'submit') return askSend(seg);
        if (act === 'video') return addVideo(seg);
        if (act === 'split') { Split.open(seg); return; }
        if (act === 'edit') {
          // A trip is a recipe and goes back to the chaining editor; any
          // other line opens in the shape editor (shape.js), where its points
          // can be dragged, added and deleted rather than only appended.
          if (seg.trip || !Shape.canShape(seg)) {
            deselect();
            startEditor(seg.mode === 'walk' ? 'draw' : seg.mode, seg);
          } else Shape.open(seg);
          return;
        }
        if (act === 'rename') {
          stopEditor(true);
          ed = { mode: seg.mode, path: seg.path.slice(), editing: seg, paused: true, renaming: true };
          askDetails();
          return;
        }
        if (act === 'delete') {
          if (!confirm(`למחוק את "${seg.name}"? אין דרך לשחזר.`)) return;
          await drop(seg.id);
          deselect();
          await reload();
        }
      });
    });
  }

  /** The shape editor's answer for a draft (see shape.js). One piece replaces
   *  the line; several mean the trail was cut, and each extra piece becomes a
   *  draft of its own with the same name and a number, the way Store.reshape
   *  treats a published trail. The photos stay with the longest. */
  async function reshape(id, pieces) {
    const rec = rows.find((r) => r.id === id);
    if (!rec) throw new Error('הטיוטה כבר לא נמצאת במכשיר.');
    const sorted = pieces.filter((p) => p.length > 1)
      .sort((a, b) => pathLength(b) - pathLength(a));
    if (!sorted.length) throw new Error('אין תוואי לשמור.');
    rec.path = sorted[0];
    rec.updated = Date.now();
    await put(rec);
    for (let k = 1; k < sorted.length; k++) {
      await put({
        id: 'draft-' + Date.now().toString(36) + '-' + k,
        name: `${rec.name} (${k + 1})`,
        note: rec.note || '',
        path: sorted[k],
        mode: rec.mode === 'walk' ? 'walk' : 'draw',
        layer: rec.layer || '',
        color: rec.color || '',
        created: Date.now() + k,
        updated: Date.now(),
        photos: []
      });
    }
    await reload();
  }

  /** A recording split into the trails inside it (split.js): a draft per
   *  piece, named. The original goes unless asked to stay. */
  async function splitOut(id, pieces, keepOrig) {
    const rec = rows.find((r) => r.id === id);
    if (!rec) throw new Error('הטיוטה כבר לא נמצאת במכשיר.');
    const ids = [];
    const stamp = Date.now();
    for (let k = 0; k < pieces.length; k++) {
      const p = pieces[k];
      if (!p.path || p.path.length < 2) continue;
      const row = {
        id: 'draft-' + stamp.toString(36) + '-s' + k,
        name: p.name,
        note: '',
        path: p.path,
        mode: rec.mode === 'walk' ? 'walk' : 'draw',
        layer: '',
        color: '',
        // Newest first in the list, so the first piece is created last and
        // the pieces read in walking order.
        created: stamp + pieces.length - k,
        updated: stamp,
        photos: []
      };
      await put(row);
      ids.push(row.id);
    }
    if (!keepOrig) await drop(id);
    await reload();
    return ids;
  }

  /* ---------- wiring ---------- */

  function wire() {
    // The sheet itself is in spot.js; what it offers for a trail comes back
    // here as data-act.
    el('add').addEventListener('click', () => Spots.ask());
    LinkRows.wire(el('draft-sheet'));
    Swatches.wire(el('draft-sheet'));
    wireShoot(el('draft-sheet'));
    wireShoot(el('draft-shoot'));

    el('draft-sheet').addEventListener('change', async (e) => {
      if (e.target.id !== 'd-import' || !e.target.files.length) return;
      try {
        const n = await importFile(e.target.files[0]);
        if (n > 1) alert(`נפתחו ${n} תוואים מהקובץ. כולם ברשימה תחת הטיוטות שלך.`);
      } catch (err) {
        alert('לא הצלחתי לקרוא את הקובץ. ' + err.message);
      }
    });

    el('draft-sheet').addEventListener('click', async (e) => {
      if (e.target.id === 'draft-sheet') { sending = null; closeSheet(); return; }
      const btn = e.target.closest('[data-act]');
      if (!btn) return;
      const act = btn.dataset.act;
      if (act === 'close') { sending = null; closeSheet(); }
      else if (act === 'walk' || act === 'draw' || act === 'trip') {
        closeSheet(); startEditor(act);
      }
      else if (act === 'send-now') send();
      else if (act === 'finish') finish();
      else if (act === 'unshot') dropShot(+btn.dataset.i);
      else if (act === 'other-name') {
        el('d-by-line').outerHTML = byField(Store.named());
        el('d-by').focus();
      }
      else if (act === 'save') save();
      else if (act === 'resume' || act === 'back') {
        // Coming back from the rename form, there is no live editor to return
        // to, and closeSheet puts the borrowed one away.
        closeSheet();
      }
    });

    // The difficulty picker writes into the hidden field the save reads, and
    // paints the chosen one, the same way the colour swatches do.
    el('draft-sheet').addEventListener('change', (e) => {
      if (e.target.name !== 'hard') return;
      el('d-hard').value = e.target.value;
      el('d-hard-pick').querySelectorAll('.pick').forEach((p) => {
        p.classList.toggle('on', p.contains(e.target));
      });
    });

    el('draft-undo').addEventListener('click', () => {
      if (!ed) return;
      if (ed.mode === 'trip') { undoTrip(); return; }
      ed.path.pop();
      paintEditor();
    });

    el('draft-pause').addEventListener('click', () => {
      if (!ed) return;
      ed.paused = !ed.paused;
      if (!ed.paused && ed.listen) ed.listen();
      paintBar();
    });

    el('draft-done').addEventListener('click', () => {
      if (!ed || ed.path.length < 2) return;
      ed.paused = true;
      hush();
      askDetails();
    });

    el('draft-cancel').addEventListener('click', () => {
      const n = ed ? ed.shots.length : 0;
      if (ed && (ed.path.length > 1 || n)
          && !confirm(`לבטל את השביל? מה שנרשם יימחק${n ? ', וגם התמונות שצילמת' : ''}.`)) return;
      stopEditor();
    });
  }

  /** Ask the browser to stop treating this storage as disposable.
   *
   *  Without this, IndexedDB is "best effort": a browser under disk pressure
   *  may clear it, and a trail somebody walked and photographed is gone with
   *  no warning and no copy anywhere. Chrome grants the request silently to a
   *  site the person actually uses, and refusing costs nothing - the drafts
   *  keep working either way, they are merely evictable again. */
  async function keepStorage() {
    try {
      if (navigator.storage && navigator.storage.persist) {
        const already = await navigator.storage.persisted();
        if (!already) await navigator.storage.persist();
      }
    } catch (err) {
      /* not offered here; the drafts still save */
    }
  }

  function init() {
    wire();
    wireLifecycle();
    if (new URLSearchParams(location.search).has('gpslog')) showGpsLog();
    // In the app there is no address bar to add ?gpslog to, so it is in ☰.
    const logBtn = el('gpslog-btn');
    if (logBtn && Native.isApp) {
      logBtn.hidden = false;
      logBtn.addEventListener('click', () => showGpsLog());
    }
    keepStorage();                    // not awaited: the drafts must not wait on it
    // Held so that restore(), which the app calls later and from outside, can
    // wait for the stored drafts rather than race them.
    ready = (async () => {
      try {
        db = await open();
        await reload();
      } catch (err) {
        console.error('drafts unavailable', err);
      }
    })();
    return ready;
  }

  /* What spot.js needs of the drafts store: a place is kept in the same
   * IndexedDB store as a trail, so that one list, one "not sent yet" strip
   * and one layer hold everything that is waiting on this phone. */
  const record = (id) => rows.find((r) => r.id === id) || null;
  async function keep(rec) { rec.updated = Date.now(); await put(rec); await reload(); }
  async function discard(id) { await drop(id); await reload(); }

  return { init, restore, detailExtras, wireDetail, share, splitOut, isDrafting: () => !!ed,
           paintEditor, reshape, stop: () => stopEditor(),
           openSheet, closeSheet, record, keep, discard, shrink, attachPhotos,
           uploads: (id) => uploads(record(id)) };
})();
