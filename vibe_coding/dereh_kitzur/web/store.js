/* Store - where the trails and the places actually live.
 *
 * Until 22/8/2026 the initiative's Google My Maps layer was the source of
 * truth, and this app was a read-only view of it. Google offers no way to
 * write to a My Maps layer from code, so every new trail needed a manual
 * import and the app could never be the place you added one.
 *
 * So the direction is reversed. The dataset lives in its own public repo,
 * this app reads it and writes to it, and My Maps now receives a generated
 * copy instead of feeding us.
 *
 * Three documents in that repo:
 *   data/trails.json   the initiative's trails, its waypoints, and the trail
 *                      layers an editor has created. Written from the app.
 *   data/layers.json   the moshava's cycling plan. Written by build_network.py.
 *   data/places.json   places drawn from pardespedia. Written by
 *                      build_places.py, except for the positions, which an
 *                      editor pins by hand from the map - the wiki has no
 *                      coordinates at all, so a good half of them can only be
 *                      placed by someone who knows where the place is.
 *   data/art2026.json  the אמנות במושבה festival map. Written by build_art.py,
 *                      positions included: the festival placed its own pins and
 *                      this app never writes to this file.
 *   data/shimur.json   the conservation appendix of the master plan, and
 *   data/makom_shamur.json  the מקום שמור documentation project. Both written
 *                      by build_shimur.py; neither is written from the app.
 *   data/houten.json   the bike network of Houten in the Netherlands, and
 *   data/curitiba.json the bike network and busways of Curitiba in Brazil.
 *                      Written by build_houten.py and build_curitiba.py off
 *                      OpenStreetMap. The two documents here that are not about
 *                      the moshava at all: worked examples of the idea this
 *                      whole app is named after, kept for comparison.
 *   data/hanadiv.json  the events of פסטיבל דרך הנדיב, one pin per event.
 *                      Written by build_hanadiv.py off the festival's own API;
 *                      never written from the app.
 *   data/media.json    photos, videos, links and notes an editor has attached
 *                      to an item in any of the layers above. See below.
 *
 * And one document that is not in that repo: data/canopy.json, the frame of
 * the tree-canopy picture build_canopy.py writes next to the app. Read from
 * here only, never from the data repo - see load().
 *
 * Why that last one exists. Every layer except the trails is a file some script
 * writes and this app only reads, so a photo stored inside it would be erased
 * by the next rebuild - which is why until 7/9/2026 the app simply offered no
 * way to add one, and adding a video to a Houten path was impossible. The
 * side-car keeps the two apart: the script owns the geometry, the side-car owns
 * what people attached to it, and `media.json` is keyed by item id so a rebuild
 * that leaves an id alone leaves its photos alone.
 *
 * That makes the id the contract. `build_houten.py` and `build_network.py`
 * numbered their segments in the order they came out of Overpass, which meant
 * one new bike path in Utrecht province could shift every id after it and move
 * a photo onto a different road. Both now derive the id from the geometry
 * itself, so it survives a rebuild and changes only when the line does.
 *
 * Reading needs nothing at all: the files are public and come straight off a
 * CDN. Writing goes through a small Cloudflare worker that holds the only
 * GitHub credential involved.
 *
 * There is no login. Until 25/8/2026 each editor pasted their own fine-grained
 * token, which worked and meant every editor needed a GitHub account - so in
 * practice there was one editor and there was only ever going to be one. The
 * point of a community map is that the community can edit it, so the credential
 * moved to the worker and the barrier came down. What the worker will and will
 * not accept is in worker/README.md; every write is still a commit, so nothing
 * is ever really lost.
 */
'use strict';

const Store = (() => {

  const OWNER = 'orimosenzon';
  const REPO = 'derech-kitzur-data';
  const BRANCH = 'main';

  /* Reading the data that sits next to the app instead of the published repo
   * is the only way to look at a data change - a new layer, a rebuilt network -
   * before pushing it. Two ways in, because a console-only switch is no use
   * when you just want to open a link: `?local` on the URL, or `window.DK_RAW`
   * for a script driving the page.
   *
   * Read side only, and it grants nothing: everything it can reach is already
   * public. It also refuses to engage off localhost, so a `?local` link that
   * escapes into the wild shows the real data rather than a stale copy. */
  const onLocalhost = typeof location !== 'undefined' &&
    /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
  const askedLocal = typeof location !== 'undefined' &&
    new URLSearchParams(location.search).has('local');

  const RAW = (typeof window !== 'undefined' && window.DK_RAW) ||
    (askedLocal && onLocalhost ? './' :
      `https://raw.githubusercontent.com/${OWNER}/${REPO}/${BRANCH}/`);

  if (RAW === './') console.info('דרך קיצור: נתונים מקומיים, לא מהריפו המפורסם');

  /* Every write goes through here. The app carries no GitHub credential at
   * all: it cannot, because everything shipped to a browser is public. The
   * worker holds one and checks what may be written. See worker/README.md for
   * what that protects and what it deliberately does not.
   *
   * Deployed 27/8/2026. Empty here would mean read-only for everyone, which is
   * what the app did between the rewrite and the deploy.
   *
   * `window.DK_WORKER` points this at a `wrangler dev` on localhost while
   * working on the write path. It is not a way in: the worker accepts no
   * credential from anyone, so choosing a different one grants nothing that
   * curl would not. */
  const WORKER = (typeof window !== 'undefined' && window.DK_WORKER) ||
    'https://derech-kitzur.orimosenzon.workers.dev';

  const TRAILS = 'data/trails.json';
  const PLACES = 'data/places.json';
  const ART = 'data/art2026.json';
  const SHIMUR = 'data/shimur.json';
  const MAKOM = 'data/makom_shamur.json';
  const PLANS = 'data/plans.json';
  const BLOCKS = 'data/blocks.json';
  const PUBLIC = 'data/public.json';
  const HOUTEN = 'data/houten.json';
  const CURITIBA = 'data/curitiba.json';
  const HANADIV = 'data/hanadiv.json';
  const MEDIA = 'data/media.json';

  const K_TRAILS = 'dk.cache.trails.v2';
  const K_NET = 'dk.cache.network.v2';
  const K_PLACES = 'dk.cache.places.v1';
  const K_ART = 'dk.cache.art.v1';
  const K_SHIMUR = 'dk.cache.shimur.v1';
  const K_MAKOM = 'dk.cache.makom.v1';
  const K_PLANS = 'dk.cache.plans.v1';
  const K_BLOCKS = 'dk.cache.blocks.v1';
  const K_PUBLIC = 'dk.cache.public.v1';
  const K_HOUTEN = 'dk.cache.houten.v1';
  const K_CURITIBA = 'dk.cache.curitiba.v1';
  const K_HANADIV = 'dk.cache.hanadiv.v1';
  const K_MEDIA = 'dk.cache.media.v1';
  const K_ON = 'dk.editing.v1';         // the edit toggle, per browser
  const K_NAME = 'dk.name.v1';          // what to write in `by`, if given
  const K_KEY = 'dk.key.v1';            // the editor's password, once verified

  // `approved` starts false and only the worker can turn it true, so every
  // path that asks "may this browser edit" is closed until it has answered.
  const state = { offline: false, writable: null, checked: false, approved: false };

  /* Photo paths are stored relative to the data repo, so they resolve the same
   * whether the app is served from Pages, from localhost, or from a file the
   * editor is reviewing before publishing. Pardespedia photos arrive as
   * absolute URLs and pass straight through. */
  const asset = (p) => (!p || /^(https?:|blob:|data:)/.test(p) ? p : RAW + p);

  /* Every array in the document that can hold photos, and `trips` is one of
   * them. It was missing here until 3/9/2026, so a photo published onto a trip
   * kept its repo-relative path, the browser resolved it against the app's own
   * address, and every picture on that trip came out broken - while the file
   * itself sat in the data repo, uploaded correctly, answering 200.
   *
   * It stayed hidden because the only trip on the map had no photos, and
   * because a video's thumbnail is an absolute URL that passes through `asset`
   * untouched: on a trip carrying both, the videos worked and the photos did
   * not, which reads like a problem with the upload and is not one. */
  const withPhotos = (doc) => [
    ...(doc.segments || []), ...(doc.waypoints || []),
    ...(doc.places || []), ...(doc.trips || []),
    // A network document - the cycling plan, Houten, Curitiba - is a list of
    // layers each holding its own segments, so the items are one level deeper.
    // Missing this meant a photo in such a layer kept its repo-relative path
    // and came out broken, the same way trips did.
    //
    // The layer object itself is in the list too, and not only its contents:
    // since 8/9/2026 a layer carries a gallery of its own, for the picture or
    // the clip that is about the whole of it rather than about one line in it.
    ...(doc.layers || []).flatMap((l) => [l, ...(l.segments || []), ...(l.waypoints || [])]),
    // And the side-car, whose items are keyed by id rather than listed.
    ...Object.values(doc.items && !Array.isArray(doc.items) ? doc.items : {})
  ];

  function absolutise(doc) {
    if (!doc) return doc;
    withPhotos(doc).forEach((it) => {
      (it.photos || []).forEach((ph) => {
        ph.thumb = asset(ph.thumb);
        ph.full = asset(ph.full);
      });
    });
    return doc;
  }

  /* ---------- reading ---------- */

  function cached(key) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : null;
    } catch (err) {
      return null;
    }
  }

  function cache(key, doc) {
    try {
      localStorage.setItem(key, JSON.stringify(doc));
    } catch (err) {
      /* quota or private mode: the app simply refetches next time */
    }
  }

  async function fetchJson(path) {
    const res = await fetch(RAW + path, { cache: 'no-cache' });
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    return res.json();
  }

  /** raw.githubusercontent serves from a CDN with a five minute cache, which
   *  is fine for a visitor and wrong for the person who just published: their
   *  own trail would disappear for five minutes. Somebody with editing switched
   *  on reads through the worker instead, which is always current.
   *
   *  Two things this asks that look wrong and are not:
   *
   *  `editing()` and not `isEditor()`, because the worker has not answered yet
   *  when the app first loads - approval arrives a moment later - so the first
   *  read of the session, the one right after a save, would be the stale one.
   *  That is the exact case this function exists for. Reading through the
   *  worker is ungated, so it needs no approval to ask.
   *
   *  And `?local` wins over both, because it is an explicit request to look at
   *  the files sitting next to the app rather than at the published dataset. */
  async function canonical(path) {
    if (RAW !== './' && editing()) {
      try {
        const { json } = await getFile(path);
        if (json) return json;
      } catch (err) {
        /* worker down or offline; the public copy still works */
      }
    }
    return fetchJson(path);
  }

  /** The canonical data, with three fallbacks so the app opens on a dead
   *  connection: the live repo, then the last copy we saw, then the seed
   *  bundled with the app itself. */
  async function load() {
    let trails = null;
    let network = null;
    let places = null;
    let art = null;
    let shimur = null;
    let makom = null;
    let plans = null;
    let blocks = null;
    // `publicLand` and not `public`, which is a reserved word under 'use strict'.
    let publicLand = null;
    let houten = null;
    let curitiba = null;
    let hanadiv = null;
    let media = null;
    try {
      [trails, network, places, art, shimur, makom, plans, blocks, publicLand,
       houten, curitiba, hanadiv, media] = await Promise.all([
        canonical(TRAILS),
        fetchJson('data/layers.json').catch(() => null),
        // The places file is younger than the repo, and a copy also ships with
        // the app, so a miss here is ordinary rather than a failure.
        canonical(PLACES).catch(() => bundled('data/places.json')),
        // Nothing writes to the festival file from here, so it never needs the
        // worker's always-current read - the CDN copy is the current one.
        fetchJson(ART).catch(() => bundled('data/art2026.json')),
        // Same for the two conservation layers: build_shimur.py writes them,
        // the app only reads them.
        fetchJson(SHIMUR).catch(() => bundled('data/shimur.json')),
        fetchJson(MAKOM).catch(() => bundled('data/makom_shamur.json')),
        // And the planning schemes, which build_plans.py writes.
        fetchJson(PLANS).catch(() => bundled('data/plans.json')),
        // The cadastral blocks, which build_cadastre.py writes.
        fetchJson(BLOCKS).catch(() => bundled('data/blocks.json')),
        // And the land the approved plans designate public, from build_public.py.
        fetchJson(PUBLIC).catch(() => bundled('data/public.json')),
        // Houten and Curitiba, which build_houten.py and build_curitiba.py
        // write off OpenStreetMap.
        fetchJson(HOUTEN).catch(() => bundled('data/houten.json')),
        fetchJson(CURITIBA).catch(() => bundled('data/curitiba.json')),
        // The festival's events, which build_hanadiv.py writes once a year.
        fetchJson(HANADIV).catch(() => bundled('data/hanadiv.json')),
        // The side-car. Written from the app, so an editor reads it through the
        // worker for the same reason as the trails: their own photo would
        // otherwise be five minutes behind them. A miss is ordinary - the file
        // does not exist until somebody attaches the first thing.
        canonical(MEDIA).catch(() => bundled('data/media.json'))
      ]);
      cache(K_TRAILS, trails);
      if (network) cache(K_NET, network);
      if (places) cache(K_PLACES, places);
      if (art) cache(K_ART, art);
      if (shimur) cache(K_SHIMUR, shimur);
      if (makom) cache(K_MAKOM, makom);
      if (plans) cache(K_PLANS, plans);
      if (blocks) cache(K_BLOCKS, blocks);
      if (publicLand) cache(K_PUBLIC, publicLand);
      if (houten) cache(K_HOUTEN, houten);
      if (curitiba) cache(K_CURITIBA, curitiba);
      if (hanadiv) cache(K_HANADIV, hanadiv);
      if (media) cache(K_MEDIA, media);
    } catch (err) {
      state.offline = true;
      trails = cached(K_TRAILS);
      network = cached(K_NET);
      places = cached(K_PLACES);
      art = cached(K_ART);
      shimur = cached(K_SHIMUR);
      makom = cached(K_MAKOM);
      plans = cached(K_PLANS);
      blocks = cached(K_BLOCKS);
      publicLand = cached(K_PUBLIC);
      houten = cached(K_HOUTEN);
      curitiba = cached(K_CURITIBA);
      hanadiv = cached(K_HANADIV);
      media = cached(K_MEDIA);
      if (!trails) {
        // First ever visit, with no connection. The copy shipped with the app
        // is stale by definition, but it beats an empty map.
        trails = await bundled('data/trails.json');
        network = await bundled('data/layers.json');
        places = await bundled('data/places.json');
        art = await bundled('data/art2026.json');
        shimur = await bundled('data/shimur.json');
        makom = await bundled('data/makom_shamur.json');
        plans = await bundled('data/plans.json');
        blocks = await bundled('data/blocks.json');
        publicLand = await bundled('data/public.json');
        houten = await bundled('data/houten.json');
        curitiba = await bundled('data/curitiba.json');
        hanadiv = await bundled('data/hanadiv.json');
        media = await bundled('data/media.json');
      }
    }
    // The tree canopy. Not in the list above because it is not in the data
    // repo at all: build_canopy.py writes a picture and its frame, and a
    // picture the map drapes over the ground is served from next to the app
    // like its CSS - a build product, not something an editor changes. A miss
    // is ordinary: the map simply has no shade layer to offer.
    //
    // The tree survey is the same kind of thing: build_trees.py reads it off
    // pardespedia and writes it next to the app, and nothing here edits it.
    // And the neighbourhoods, which build_hoods.py writes off pardespedia's
    // division of the moshava (21/11/2026).
    // And the dog parks (9/12/2026), which build_dogparks.py writes from the
    // council's own map of them and pardespedia's descriptions.
    const [canopy, trees, hoods, dogparks] = await Promise.all([
      bundled('data/canopy.json'), bundled('data/trees.json'), bundled('data/hoods.json'),
      bundled('data/dogparks.json')]);
    return {
      trails: absolutise(trails),
      network,
      places: absolutise(places),
      art: absolutise(art),
      shimur: absolutise(shimur),
      makom: absolutise(makom),
      plans: absolutise(plans),
      blocks: absolutise(blocks),
      publicLand: absolutise(publicLand),
      houten: absolutise(houten),
      curitiba: absolutise(curitiba),
      hanadiv: absolutise(hanadiv),
      media: absolutise(media || { items: {} }),
      canopy,
      trees,
      hoods,
      dogparks,
      offline: state.offline
    };
  }

  const bundled = (path) => fetch(path).then((r) => r.json()).catch(() => null);

  /* ---------- editing ----------
   *
   * Contributing needs nothing: a resident who walked a shortcut records it and
   * sends it in, with no account, no password and no GitHub. That path is the
   * point of the whole app and it stays wide open.
   *
   * Deciding what goes *on the map* is a different act, and since 28/8/2026 it
   * takes a password. Until then edit mode was a switch in localStorage, which
   * meant anybody who opened the app could publish, approve and delete - and
   * the worker, taking no credential at all, accepted the same from curl.
   *
   * The password is held by the worker as a secret and never travels except as
   * a header on a write. This app only ever learns whether the one it holds is
   * the right one, from /health.
   *
   * The name stays optional and unverified. It goes in the commit and in `by`,
   * so a change has a face rather than being anonymous by default.
   */

  const editing = () => localStorage.getItem(K_ON) === 'yes';
  const named = () => localStorage.getItem(K_NAME) || '';
  const keyed = () => localStorage.getItem(K_KEY) || '';
  /** What says this is an editor, for the other modules that ask the worker. */
  const keyHeader = () => (keyed() ? { 'X-DK-Key': keyed() } : {});

  /** The name that goes in `by` and in the commit, set by anybody.
   *
   *  Separate from `enable`, which stores the same field but is the editor's
   *  door and returns false to somebody without the password - so a resident
   *  choosing what to be credited as would have been told they had failed at
   *  something they were not attempting. */
  function setName(name) {
    const clean = String(name || '').trim().slice(0, 40);
    if (clean) localStorage.setItem(K_NAME, clean);
    else localStorage.removeItem(K_NAME);
    return clean;
  }

  /** May this browser change the map: the switch is on, a worker is up, and it
   *  has confirmed the password this browser holds. */
  const isEditor = () => editing() && !!WORKER && state.writable !== false
    && state.approved;
  const editor = () => (isEditor() ? (named() || 'עורך') : null);

  /** Ask the worker about a password without storing it. */
  async function verify(key) {
    if (!WORKER || !key) return false;
    try {
      const res = await fetch(`${WORKER}/health`,
        { cache: 'no-store', headers: { 'X-DK-Key': key } });
      const body = res.ok ? await res.json() : null;
      return !!body && body.editor === true;
    } catch (err) {
      return false;                     // offline: not a wrong password, but
    }                                   // not something we can act on either
  }

  /** Turn edit mode on, or just update the name once it is already on.
   *
   *  Async, and false means refused: the password is checked with the worker
   *  before anything is stored, so a typo is caught here rather than at the end
   *  of a walk when there is a trail to publish. */
  async function enable(name, key) {
    if (name != null) localStorage.setItem(K_NAME, String(name).trim().slice(0, 40));
    if (key != null && String(key).trim()) {
      const trimmed = String(key).trim();
      if (!(await verify(trimmed))) return false;
      localStorage.setItem(K_KEY, trimmed);
      state.approved = true;
    }
    if (!state.approved) return false;
    localStorage.setItem(K_ON, 'yes');
    return true;
  }

  /** Leaving edit mode forgets the password too.
   *
   *  This is a phone that goes out on trails, so "off" should mean the next
   *  person holding it cannot turn it back on. Getting back in is one paste. */
  function disable() {
    localStorage.removeItem(K_ON);
    localStorage.removeItem(K_KEY);
    state.approved = false;
  }

  /** Ask the worker whether it is alive and accepting writes.
   *
   *  A worker that is down, or switched to read-only, should present as "you
   *  cannot publish right now" rather than letting somebody record a walk and
   *  discover at the last step that it cannot be saved. */
  async function resume() {
    if (!WORKER) { state.writable = false; state.checked = true; return null; }
    try {
      const res = await fetch(`${WORKER}/health`,
        { cache: 'no-store', ...(keyed() ? { headers: { 'X-DK-Key': keyed() } } : {}) });
      const body = res.ok ? await res.json() : null;
      state.writable = !!body && body.ok && !body.readOnly;
      state.approved = !!body && body.editor === true;
      // A key the worker no longer recognises - rotated, or typed into a phone
      // that has since been handed on - should stop presenting as edit mode.
      if (keyed() && body && body.editor === false) disable();
    } catch (err) {
      state.writable = false;         // offline, or no worker deployed yet
    }
    state.checked = true;
    return editor();
  }

  const writable = () => state.writable;

  /* ---------- writing ---------- */

  function b64(bytes) {
    let s = '';
    // String.fromCharCode chokes on a whole megabyte of arguments at once.
    for (let i = 0; i < bytes.length; i += 0x8000) {
      s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    }
    return btoa(s);
  }

  const b64text = (text) => b64(new TextEncoder().encode(text));

  async function sha1(buf) {
    const digest = await crypto.subtle.digest('SHA-1', buf);
    return [...new Uint8Array(digest)]
      .map((b) => b.toString(16).padStart(2, '0')).join('');
  }

  /** Read a file through the worker, which reads it through the GitHub API and
   *  so always answers with the current version.
   *
   *  raw.githubusercontent is a CDN with a five minute cache, which is right
   *  for a visitor and wrong for somebody who is about to merge an edit into
   *  what they just read. */
  async function readFile(path) {
    if (!WORKER) throw new Error('אין שרת כתיבה מוגדר.');
    const res = await fetch(`${WORKER}/file?path=${encodeURIComponent(path)}`,
                            { cache: 'no-store' });
    if (!res.ok) throw new Error(`קריאה נכשלה (${res.status})`);
    return res.json();
  }

  async function getFile(path) {
    const body = await readFile(path);
    if (!body.content) return { sha: null, json: null };
    const text = new TextDecoder().decode(
      Uint8Array.from(atob(body.content.replace(/\n/g, '')), (c) => c.charCodeAt(0)));
    return { sha: body.sha, json: JSON.parse(text) };
  }

  /** Is this file already in the repo, and under which sha?
   *
   *  Deliberately not getFile: that one parses what it read as JSON, which is
   *  right for the three data documents and throws on the bytes of a photo. A
   *  caller asking only whether a file exists would read that throw as "no",
   *  try to create a file that is already there, and be told - by GitHub, then
   *  by the worker, then by the app - "conflict", forever. */
  async function fileSha(path) {
    try {
      return (await readFile(path)).sha || null;
    } catch (err) {
      return null;
    }
  }

  /** One PUT to the worker, whatever shape of write it carries. */
  async function send(body) {
    if (!WORKER) throw new Error('אין שרת כתיבה מוגדר.');
    const res = await fetch(`${WORKER}/file`, {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json',
        // Sent whenever this browser holds one. Submitting a trail needs no key
        // and the worker asks for none on that path, so one code serves both.
        ...(keyed() ? { 'X-DK-Key': keyed() } : {})
      },
      body: JSON.stringify({
        ...body,
        message: `${body.message}${named() ? ` (${named()})` : ''}`
      })
    });
    if (res.status === 409) {
      // `conflict` is the flag withDoc retries on. The wording is for the one
      // case that reaches a person: three retries that all lost the race, or a
      // write outside withDoc, where the bare English word said nothing.
      const err = new Error('מישהו אחר כתב באותו רגע.');
      err.conflict = true;
      throw err;
    }
    if (!res.ok) {
      // The worker explains its refusals in Hebrew - too big, too fast, does
      // not look like the document it replaces - and those are worth showing.
      const info = await res.json().catch(() => null);
      const err = new Error((info && info.error) || `כתיבה נכשלה (${res.status})`);
      err.malformed = res.status === 400;
      throw err;
    }
    return res.json();
  }

  const putFile = (path, base64, message, sha) =>
    send({ path, content: base64, sha: sha || null, message });

  /** Several files in one commit, and - the point of it - one write.
   *
   *  The worker's rate limit counts writes and not files, and a photo is two
   *  files: the full image and its thumbnail. At two writes each, a dozen
   *  photos on one trail spent twenty-five of the forty writes the window
   *  allows, and the upload died partway through with "יותר מדי שינויים בזמן
   *  קצר" - which reads like a flood and was one person adding photos.
   *
   *  The fallback is for the minutes after a deploy, when this page is the new
   *  one and the worker answering it is not yet: a worker that predates batch
   *  writes sees a body with no `path` and calls it malformed. Two single
   *  writes still work there, at the old price. */
  async function putFiles(files, message) {
    if (!files.length) return null;
    try {
      return await send({ files, message });
    } catch (err) {
      if (!err.malformed) throw err;
      for (const file of files) await putFile(file.path, file.content, message);
      return null;
    }
  }

  /** Read a document, let the caller change it, write it back.
   *
   *  Two editors publishing at the same second would otherwise have the second
   *  write silently drop the first trail, so a rejected sha is retried against
   *  freshly read content rather than forced through. */
  async function withDoc(path, key, mutate, message, after, seed) {
    for (let attempt = 0; attempt < 3; attempt++) {
      let { sha, json } = await getFile(path);
      if (!json) {
        // The file is not in the repo yet. The copy shipped with the app is
        // the right starting point: it is what every reader is already seeing.
        json = await bundled(path) || seed;
        if (!json) throw new Error(`${path} חסר בריפו הנתונים.`);
      }
      const doc = json;
      mutate(doc);
      if (after) after(doc);
      doc.updated = new Date().toISOString().replace(/\.\d+Z$/, 'Z');
      try {
        await putFile(path, b64text(JSON.stringify(doc)), message, sha);
        cache(key, doc);
        return doc;
      } catch (err) {
        if (!err.conflict || attempt === 2) throw err;
      }
    }
    return null;
  }

  const withTrails = (mutate, message) =>
    withDoc(TRAILS, K_TRAILS, mutate, message, restat);

  /* ---------- the media side-car ----------
   *
   * `data/media.json` is a flat map from item id to whatever somebody attached
   * to that item:
   *
   *   { "items": { "houten-a41f9c": { "photos": [...], "links": [...],
   *                                   "note": "...", "by": "...", "at": "..." } } }
   *
   * One file for every layer rather than one per layer, because the thing being
   * stored is the same thing in all of them and an id names its item without
   * help. It also means attaching a photo is one write against one sha, so two
   * editors working on different layers at the same second still merge.
   *
   * A trail keeps its photos inside `trails.json` and does not come through
   * here. That file is the initiative's own and nothing rebuilds it, `restat`
   * counts the photos in it, and `export_mymaps.py` reads it - splitting a
   * trail's pictures across two documents would have broken all three to no
   * purpose. So: the side-car is for the layers this app does not own.
   */

  const withMedia = (mutate, message) =>
    withDoc(MEDIA, K_MEDIA, mutate, message, null, { items: {} });

  /** The entry for one item, made on demand. */
  function slot(doc, id) {
    doc.items = doc.items || {};
    doc.items[id] = doc.items[id] || {};
    return doc.items[id];
  }

  /** Drop an entry that no longer carries anything.
   *
   *  Without this the file fills with `{}` under the id of every item anybody
   *  ever attached a photo to and then thought better of, and the next reader
   *  downloads all of them. */
  function prune(doc, id) {
    const it = doc.items[id];
    if (!it) return;
    if (!(it.photos || []).length && !(it.links || []).length && !it.note) {
      delete doc.items[id];
    }
  }

  /** Stamp who touched it, the same way a trail records who walked it. */
  function signed(entry) {
    entry.by = named() || entry.by || '';
    entry.at = new Date().toISOString().replace(/\.\d+Z$/, 'Z');
    return entry;
  }

  /** Change one item wherever its media lives.
   *
   *  `home` is decided by the caller, which knows the layer: 'trails' for the
   *  initiative's own, 'places' for a pardespedia video written before the
   *  side-car existed, 'media' for everything else. One function so that every
   *  operation - photo, video, link, note, removal - routes the same way and
   *  cannot drift apart. */
  async function onItem(home, id, mutate, message) {
    if (home === 'media') {
      return absolutise(await withMedia((doc) => {
        mutate(signed(slot(doc, id)));
        prune(doc, id);
      }, message));
    }
    if (home === 'places') {
      return absolutise(await withPlaces(
        (doc) => mutate((doc.places || []).find((p) => p.id === id) || {}), message));
    }
    return absolutise(await withTrails((doc) => mutate(find(doc, id) || {}), message));
  }

  const withPlaces = (mutate, message) =>
    withDoc(PLACES, K_PLACES, mutate, message, (doc) => {
      doc.stats = {
        places: doc.places.length,
        located: doc.places.filter((p) => p.geo).length,
        photos: doc.places.reduce((n, p) => n + (p.photos || []).length, 0)
      };
    });

  function restat(doc) {
    const segs = doc.segments;
    doc.stats = {
      segments: segs.length,
      trips: (doc.trips || []).length,
      waypoints: doc.waypoints.length,
      total_length: segs.reduce((n, s) => n + (s.length || 0), 0),
      // Trips counted here too, and for the same reason they belong in
      // `absolutise`: a photo on a trip is a photo on the map. Leaving them out
      // was the same omission, and it made the count quietly too low.
      photos: [...segs, ...doc.waypoints, ...(doc.trips || [])]
        .reduce((n, s) => n + (s.photos || []).length, 0)
    };
    const pts = [...segs.flatMap((s) => s.path),
                 ...doc.waypoints.map((w) => [w.lat, w.lng])];
    doc.bounds = [
      [Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1]))],
      [Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1]))]
    ];
  }

  /** The one item with this id, wherever it is in the document.
   *
   *  Trips are the third array, and they belong here for the same reason as
   *  the other two: renaming, recolouring, adding a link or a photo and
   *  deleting all reach an item through this, and a trip that could be
   *  published and then never touched again would be a dead end. */
  const find = (doc, id) =>
    (doc.segments || []).find((s) => s.id === id) ||
    (doc.waypoints || []).find((w) => w.id === id) ||
    (doc.trips || []).find((t) => t.id === id);

  /* ---------- photos ---------- */

  /** A canvas as a small photo file: webp where the browser can write it,
   *  JPEG where it cannot.
   *
   *  Safari, on the iPhone and on the Mac, decodes webp but cannot encode it.
   *  Asked for one, toBlob does not fail: it quietly hands back a PNG. A PNG of
   *  a 1600-pixel photo of trees is 4-5 MB, base64 makes it a third bigger,
   *  and the worker refused the upload as "הבקשה גדולה מדי" - so until
   *  24/12/2026 no photo from an iPhone ever reached the map. The type of what
   *  came back is the only honest test; the user agent says nothing useful. */
  function squeeze(canvas, quality) {
    return new Promise((done, fail) => {
      canvas.toBlob((out) => {
        if (out && out.type === 'image/webp') return done(out);
        canvas.toBlob((jpg) => (jpg ? done(jpg) : fail(new Error('encode failed'))),
                      'image/jpeg', quality);
      }, 'image/webp', quality);
    });
  }

  /** The file extension for what squeeze produced. */
  const extOf = (blob) => (blob.type === 'image/webp' ? 'webp' : 'jpg');

  /** Re-encode to the same two renditions build_data.py writes, and name the
   *  file after a hash of its bytes exactly as that script does. Content
   *  addressing means republishing the same photo cannot duplicate it. */
  function encodeImage(blob, longest, quality) {
    return new Promise((done, fail) => {
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, longest / Math.max(img.width, img.height));
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
        URL.revokeObjectURL(img.src);
        squeeze(canvas, quality).then(done, fail);
      };
      img.onerror = () => fail(new Error('לא הצלחתי לקרוא את התמונה'));
      img.src = URL.createObjectURL(blob);
    });
  }

  async function uploadPhoto(blob, name, onStep) {
    const full = await encodeImage(blob, 1600, 0.82);
    const fullBytes = new Uint8Array(await full.arrayBuffer());
    const key = (await sha1(fullBytes)).slice(0, 14);

    const thumb = await encodeImage(blob, 500, 0.78);
    const thumbBytes = new Uint8Array(await thumb.arrayBuffer());

    const rel = { thumb: `img/${key}_t.${extOf(thumb)}`, full: `img/${key}.${extOf(full)}` };

    // An identical photo published before already sits there under these names,
    // and its bytes are these bytes - the name is their hash - so there is
    // nothing to write. The two are asked about separately because a publish
    // that died between them left the full image in the repo and no thumbnail,
    // and this is where that heals.
    const [hasFull, hasThumb] = await Promise.all(
      [fileSha(rel.full), fileSha(rel.thumb)]);
    if (hasFull && hasThumb) return rel;

    if (onStep) onStep(`מעלה תמונה…`);
    // Both renditions in one commit, so that a photo costs one write and not
    // two - and so that the half-written state the paragraph above heals cannot
    // be created here in the first place.
    const files = [];
    if (!hasFull) files.push({ path: rel.full, content: b64(fullBytes) });
    if (!hasThumb) files.push({ path: rel.thumb, content: b64(thumbBytes) });
    await putFiles(files, `תמונה לשביל ${name}`);
    return rel;
  }

  /** Each entry is a picked file, or `{ blob, at }` from a draft, which shrank
   *  its photos on the way into IndexedDB and read their location first
   *  because shrinking loses it. A file is asked for its location here, before
   *  encodeImage does the same. */
  async function uploadAll(blobs, name, onStep) {
    const photos = [];
    let n = 0;
    for (const entry of blobs || []) {
      n++;
      const blob = entry instanceof Blob ? entry : entry.blob;
      const at = (entry instanceof Blob ? null : entry.at) || await Exif.locate(blob);
      if (onStep && (blobs.length > 1)) onStep(`מעלה תמונה ${n} מתוך ${blobs.length}…`);
      const rel = await uploadPhoto(blob, name, onStep);
      photos.push(at ? { ...rel, at } : rel);
    }
    return photos;
  }

  /** The content hash a photo is stored under, from either of its paths. */
  const photoKey = (p) => ((p && (p.full || p.thumb)) || '').match(/([0-9a-f]{14})(?:_t)?\.(?:webp|jpg)/)?.[1] || null;

  /** Locations for photos already on an item, keyed by photoKey: what
   *  `placeFromOriginals` in app.js found by matching the original files
   *  against the uploaded ones. A null clears a location. */
  const setPhotoPlaces = (id, places, name, home = 'trails') =>
    onItem(home, id, (it) => {
      (it.photos || []).forEach((p) => {
        const k = photoKey(p);
        if (!k || !(k in places)) return;
        if (places[k]) p.at = places[k]; else delete p.at;
      });
    }, `מיקום תמונות: ${name}`);

  /* ---------- links ---------- */

  /** Only http(s) survives. A javascript: or data: URL in a shared dataset is
   *  a script anyone can run in everybody else's browser, and this is a file
   *  several people write to. */
  function cleanLinks(links) {
    return (links || []).map((l) => {
      let url = String(l.url || '').trim();
      if (!url) return null;
      if (!/^https?:\/\//i.test(url)) {
        if (/^[a-z][a-z0-9+.-]*:/i.test(url)) return null;   // some other scheme
        url = 'https://' + url;
      }
      let host = '';
      try {
        host = new URL(url).hostname.replace(/^www\./, '');
      } catch (err) {
        return null;
      }
      return { url, title: String(l.title || '').trim().slice(0, 60) || host };
    }).filter(Boolean).slice(0, 8);
  }

  /* ---------- the operations the app offers ---------- */

  /** Publish a local draft into the shared dataset. */
  async function publish(draft, blobs, onStep) {
    const photos = await uploadAll(blobs, draft.name, onStep);
    if (onStep) onStep('מוסיף למסד…');

    const seg = {
      id: 'app-' + Date.now().toString(36),
      name: draft.name,
      note: draft.note || '',
      photos: [...photos, ...(draft.videos || [])],
      links: cleanLinks(draft.links),
      path: draft.path,
      length: draft.length,
      // No colour means "draw me in my layer's colour", so the field is left
      // out rather than written empty. And the shortcuts layer is one colour,
      // so only a trail bound for a layer of its own may carry one.
      ...(draft.color && draft.layer ? { color: draft.color } : {}),
      connects: [],
      entries: [
        { lat: draft.path[0][0], lng: draft.path[0][1] },
        { lat: draft.path[draft.path.length - 1][0], lng: draft.path[draft.path.length - 1][1] }
      ],
      origin: 'app',
      mode: draft.mode,
      added: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
      by: named()
    };
    if (draft.layer) seg.layer = draft.layer;

    // Hand the caller the document we just wrote. Re-reading it would go
    // through the CDN and come back without the trail that was just added.
    const doc = await withTrails((doc2) => { doc2.segments.push(seg); },
      `שביל חדש: ${draft.name}`);
    return { id: seg.id, doc: absolutise(doc) };
  }

  /* ---------- places and hazards (29/11/2026) ----------
   *
   * A point and not a line: a bench worth knowing about, or a pit somebody
   * should not walk into. Both are entries in `waypoints`, where the
   * initiative's own pins already are. A hazard carries `hazard`, the key of
   * its kind (the list is in spot.js); a place of interest carries nothing
   * extra, and that absence is what files it with the spots.
   */

  const now = () => new Date().toISOString().replace(/\.\d+Z$/, 'Z');

  /** What a point is, from whichever record describes it: a draft on its way
   *  out, or a queued item on its way onto the map. */
  const spotOf = (src, extra) => ({
    id: 'spot-' + Date.now().toString(36),
    name: src.name,
    note: src.note || '',
    photos: src.photos || [],
    links: cleanLinks(src.links),
    lat: src.lat,
    lng: src.lng,
    ...(src.hazard ? { hazard: src.hazard } : {}),
    origin: 'app',
    added: now(),
    ...extra
  });

  /** A place or a hazard straight onto the map. Only an editor gets here. */
  async function publishSpot(draft, blobs, onStep) {
    const photos = await uploadAll(blobs, draft.name, onStep);
    if (onStep) onStep('מוסיף למפה…');
    const spot = spotOf({ ...draft, photos: [...photos, ...(draft.videos || [])] },
      { by: named() });
    const doc = await withTrails((d) => { d.waypoints.push(spot); },
      `${spot.hazard ? 'מפגע חדש' : 'מקום חדש'}: ${spot.name}`);
    return { id: spot.id, doc: absolutise(doc) };
  }

  /** Delete a trail or a trip. Both arrays are filtered rather than the caller
   *  having to say which kind it was; an id lives in exactly one of them.
   *  The waypoints are a third such array: until 29/11/2026 this skipped them,
   *  so "remove" on one of the initiative's pins wrote a commit that removed
   *  nothing.
   *
   *  Deleting a *trail* that trips walk along is allowed and leaves them each
   *  short of a piece, which their own page then says out loud. The place to
   *  stop somebody doing that by accident is the trail's page, which lists the
   *  trips that pass through it, not here. */
  const remove = async (id, name) => absolutise(await withTrails((doc) => {
    doc.segments = doc.segments.filter((s) => s.id !== id);
    if (doc.trips) doc.trips = doc.trips.filter((t) => t.id !== id);
    doc.waypoints = (doc.waypoints || []).filter((w) => w.id !== id);
  }, `הסרה: ${name}`));

  /** A point put somewhere else, by an editor who saw it was off. */
  const moveSpot = async (id, lat, lng, name) => absolutise(await withTrails((doc) => {
    const spot = (doc.waypoints || []).find((w) => w.id === id);
    if (!spot) throw new Error('המקום כבר לא במסד.');
    spot.lat = lat;
    spot.lng = lng;
    delete spot.entries;               // they described where it used to be
  }, `הזזת מקום: ${name}`));

  /** A published trail's line, redrawn in the shape editor (shape.js).
   *
   *  `pieces` is one line or several. Several means the editor cut the trail -
   *  a stretch in the middle was deleted, or it was split on purpose - and the
   *  answer is one trail per piece: the longest keeps the id, and with it the
   *  photos, the links, the trips that walk it and every link anybody shared;
   *  the rest become trails of their own, named after it, with nothing attached
   *  yet. Writing several lines into one trail is not an option, because
   *  everything downstream - navigation, the router, the export - reads `path`
   *  as one continuous walk.
   *
   *  The street names in `connects` describe where the two entrances are. Once
   *  an end has moved further than a front garden they describe somewhere else,
   *  and a stale name is worse than none: the detail page then falls back to
   *  "כניסה 1". */
  async function reshape(id, pieces, name) {
    const clean = (pieces || [])
      .map((p) => p.map(([lat, lng]) => [+(+lat).toFixed(6), +(+lng).toFixed(6)]))
      .filter((p) => p.length > 1)
      .sort((a, b) => Layers.pathLength(b) - Layers.pathLength(a));
    if (!clean.length) throw new Error('אין תוואי לשמור.');
    const now = new Date().toISOString().replace(/\.\d+Z$/, 'Z');
    const ends = (p) => [{ lat: p[0][0], lng: p[0][1] },
                         { lat: p[p.length - 1][0], lng: p[p.length - 1][1] }];
    const fit = (seg, p) => {
      seg.path = p;
      seg.length = Layers.pathLength(p);
      seg.entries = ends(p);
    };
    const doc = await withTrails((d) => {
      const seg = (d.segments || []).find((s) => s.id === id);
      if (!seg) throw new Error('השביל כבר לא במסד.');
      const was = seg.path && seg.path.length ? ends(seg.path) : [];
      fit(seg, clean[0]);
      if (was.length && (Layers.metres([was[0].lat, was[0].lng], clean[0][0]) > 25
          || Layers.metres([was[1].lat, was[1].lng], clean[0][clean[0].length - 1]) > 25)) {
        seg.connects = [];
      }
      seg.reshaped = { by: named(), at: now };
      clean.slice(1).forEach((p, k) => {
        const part = {
          id: 'app-' + Date.now().toString(36) + k,
          name: `${seg.name} (${k + 2})`,
          note: seg.note || '',
          photos: [],
          links: [],
          connects: [],
          origin: 'app',
          mode: 'split',
          added: now,
          by: named()
        };
        if (seg.layer) part.layer = seg.layer;
        if (seg.color) part.color = seg.color;
        fit(part, p);
        d.segments.push(part);
      });
    }, clean.length > 1 ? `פיצול שביל: ${name}` : `עדכון תוואי: ${name}`);
    return absolutise(doc);
  }

  /** A long recording, split into the trails inside it (split.js).
   *
   *  Each piece becomes a trail of the shortcuts layer, credited to whoever
   *  made the recording, since they are the ones who walked it. The recording
   *  either stays, noting what it became, or goes. Unlike reshape() nothing is
   *  carried over from it: its photos and links belong to the whole walk, and
   *  which twelfth of it a photo was taken on is not something this knows. */
  async function splitOut(id, pieces, keepOrig, name) {
    const now = new Date().toISOString().replace(/\.\d+Z$/, 'Z');
    const stamp = Date.now().toString(36);
    let ids = [];
    const doc = await withTrails((d) => {
      const seg = (d.segments || []).find((s) => s.id === id);
      if (!seg) throw new Error('ההקלטה כבר לא במסד.');
      ids = [];
      pieces.forEach((p, k) => {
        const path = p.path.map(([lat, lng]) => [+(+lat).toFixed(6), +(+lng).toFixed(6)]);
        if (path.length < 2) return;
        const part = {
          id: `app-${stamp}s${k}`,
          name: String(p.name || '').trim().slice(0, 80) || `${seg.name} (${k + 1})`,
          note: '',
          photos: [],
          links: [],
          connects: [],
          origin: 'app',
          mode: 'split',
          from: id,
          path,
          length: Layers.pathLength(path),
          entries: [{ lat: path[0][0], lng: path[0][1] },
                    { lat: path[path.length - 1][0], lng: path[path.length - 1][1] }],
          added: now,
          by: seg.by || named()
        };
        d.segments.push(part);
        ids.push(part.id);
      });
      if (!ids.length) throw new Error('אין קטעים לשמור.');
      if (keepOrig) seg.splitInto = { at: now, by: named(), ids: ids.slice() };
      else {
        d.segments = d.segments.filter((s) => s.id !== id);
        if (d.trips) d.trips = d.trips.filter((t) => t.id !== id);
      }
    }, `פירוק הקלטה: ${name}, ${pieces.length} שבילים`);
    return { doc: absolutise(doc), ids };
  }

  const rename = async (id, name, note) => absolutise(await withTrails((doc) => {
    const it = find(doc, id);
    if (it) { it.name = name; it.note = note; }
  }, `עדכון שביל: ${name}`));

  /** The colour one trail is drawn in.
   *
   *  Empty removes the field, and the trail then takes its layer's colour -
   *  which is what a trail that carries no colour at all has always done.
   *
   *  The value is checked rather than trusted: it ends up inside a style
   *  attribute in everyone's browser, and this file is one several people
   *  write to. */
  const setColor = async (id, color, name) => {
    if (color && !/^#[0-9a-f]{6}$/i.test(color)) throw new Error('צבע לא תקין.');
    return absolutise(await withTrails((doc) => {
      const it = find(doc, id);
      if (!it) return;
      if (color) it.color = color;
      else delete it.color;
    }, `צבע השביל: ${name}`));
  };

  /** Links on any item on the map. */
  const setLinks = (id, links, name, home = 'trails') => onItem(home, id, (it) => {
    it.links = cleanLinks(links);
  }, `קישורים: ${name}`);

  /** A line of explanation on an item in a layer this app does not own.
   *
   *  Only the side-car takes one. A trail's note is edited together with its
   *  name, in the same form and the same write, and a second way in would be a
   *  second thing to keep straight. Elsewhere the note is whatever the script
   *  wrote - the group's description on a Houten path, the planning stage on a
   *  scheme - and this is somebody saying something the source did not. */
  const setNote = (id, note, name) => onItem('media', id, (it) => {
    const text = String(note || '').trim().slice(0, 600);
    if (text) it.note = text; else delete it.note;
  }, `הערה: ${name}`);

  /** Photos onto any item on the map. */
  async function addPhotos(id, blobs, name, onStep, home = 'trails') {
    const photos = await uploadAll(blobs, name, onStep);
    if (onStep) onStep('משייך…');
    return onItem(home, id, (it) => {
      it.photos = [...(it.photos || []), ...photos];
    }, `תמונות: ${name}`);
  }

  /* ---------- video ----------
   *
   * A video is filed inside `photos`, as `{yt, thumb}` with no `full`, rather
   * than in a `videos` array of its own.
   *
   * That is the whole design decision, and it is what makes the feature small:
   * the gallery, the counter, the browsing arrows, the swipe and the keyboard
   * all walk one list, and a video dropped into that list is browsed with the
   * photos for free. A second array would have meant a second strip, a second
   * index and a second set of arrows, and the one thing asked for - reach the
   * video by paging through the pictures - would have been the hard part.
   *
   * Only the id is kept. Not the title, not the channel, not the duration:
   * those live on YouTube, they change, and a stale copy of somebody else's
   * metadata is worse than none. The thumbnail is derived from the id.
   */

  /** The video id out of whatever was pasted, or '' if that was not a video.
   *
   *  Accepts what people actually paste: a watch link with the id in `v`, a
   *  youtu.be short link, an embed or shorts or live path, a link carrying a
   *  playlist or a `t=` timestamp, and the bare id. */
  function youtubeId(input) {
    const text = String(input || '').trim();
    if (/^[\w-]{11}$/.test(text)) return text;

    let url;
    try {
      url = new URL(text.includes('://') ? text : 'https://' + text);
    } catch (err) {
      return '';
    }
    const host = url.hostname.replace(/^(www|m|music)\./, '');
    const ok = (id) => (/^[\w-]{11}$/.test(id || '') ? id : '');

    if (host === 'youtu.be') return ok(url.pathname.slice(1).split('/')[0]);
    if (host !== 'youtube.com' && host !== 'youtube-nocookie.com') return '';

    const v = url.searchParams.get('v');
    if (v) return ok(v);
    const path = url.pathname.match(/^\/(?:embed|shorts|live|v)\/([^/?#]+)/);
    return path ? ok(path[1]) : '';
  }

  /* i.ytimg.com serves the thumbnail with no key and no referrer check.
   * `hqdefault` and not `maxresdefault`: the high-resolution one exists only
   * for videos uploaded above a certain size and 404s for the rest, which in a
   * gallery is a broken tile rather than a missing nicety. */
  const youtubeThumb = (id) => `https://i.ytimg.com/vi/${id}/hqdefault.jpg`;

  /** File a video with the pictures, on any item on the map. */
  const addVideo = (id, url, name, home = 'trails') => {
    const yt = youtubeId(url);
    if (!yt) throw new Error('זו לא כתובת של סרטון יוטיוב.');
    return onItem(home, id, (it) => {
      if ((it.photos || []).some((p) => p.yt === yt)) {
        throw new Error('הסרטון הזה כבר משובץ כאן.');
      }
      it.photos = [...(it.photos || []), { yt, thumb: youtubeThumb(yt) }];
    }, `סרטון: ${name}`);
  };

  /** Drop a photo or a video from wherever it is filed.
   *
   *  `index` counts within that document's own list, which is not the position
   *  in the gallery: an item can show the pictures its source shipped followed
   *  by the ones an editor attached, and those live in two different files.
   *  Whoever calls this works out which list and which position, because only
   *  the caller knows how the two were joined.
   *
   *  The image file itself stays in the repo. Names are a hash of the bytes, so
   *  the same photo published twice is one file, and deleting it here could
   *  blank it somewhere else. An orphan webp costs a few hundred kilobytes; a
   *  missing one costs a photo. */
  const removePhoto = (id, index, name, home = 'trails') =>
    onItem(home, id, (it) => {
      if (it.photos) it.photos.splice(index, 1);
    }, `הסרת תמונה: ${name}`);

  /* ---------- trail layers ----------
   *
   * Every trail used to land in one layer. A layer here is just a named,
   * coloured bucket recorded in trails.json, and a trail carries the id of its
   * bucket - so making one and moving trails into it are ordinary edits to the
   * same file, in the same commit stream, rather than a second thing to keep
   * in sync.
   */

  const addLayer = async (layer) => absolutise(await withTrails((doc) => {
    doc.layers = doc.layers || [];
    doc.layers.push({
      id: 'tl-' + Date.now().toString(36),
      name: layer.name,
      short: layer.short || layer.name.split(' ')[0].slice(0, 10),
      color: layer.color,
      note: layer.note || '',
      dash: !!layer.dash,
      // Shown to editors only. The gate is in layers.js; this is just the
      // flag, and it is one field on a public document - see there for what
      // that does and does not hide.
      private: !!layer.private,
      added: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
      by: named()
    });
  }, `שכבה חדשה: ${layer.name}`));

  const editLayer = async (id, patch) => absolutise(await withTrails((doc) => {
    const layer = (doc.layers || []).find((l) => l.id === id);
    if (layer) Object.assign(layer, patch);
  }, `עדכון שכבה: ${patch.name || id}`));

  /** Remove a layer. Its trails move back to the initiative's own layer rather
   *  than disappearing with it - deleting a bucket should never delete walks. */
  const removeLayer = async (id, name) => absolutise(await withTrails((doc) => {
    doc.layers = (doc.layers || []).filter((l) => l.id !== id);
    doc.segments.forEach((s) => { if (s.layer === id) delete s.layer; });
    (doc.waypoints || []).forEach((w) => { if (w.layer === id) delete w.layer; });
  }, `הסרת שכבה: ${name}`));

  const setLayer = async (id, layerId, name) => absolutise(await withTrails((doc) => {
    const it = find(doc, id);
    if (!it) return;
    if (layerId) it.layer = layerId;
    else {
      delete it.layer;
      delete it.color;   // the shortcuts layer is one colour; a colour of its own does not come along
    }
  }, `העברת ${name} לשכבה אחרת`));

  /* ---------- places ---------- */

  /** Pin a pardespedia place onto the map, or move a pin that is off.
   *
   *  build_places.py marks how it derived a position - a name that matched
   *  OpenStreetMap, an address it geocoded, a neighbour it borrowed from - and
   *  never touches one marked manual. So a pin dropped here is permanent, and
   *  a rebuild that would otherwise re-guess leaves it alone. */
  const pinPlace = async (id, lat, lng, name) => absolutise(await withPlaces((doc) => {
    const place = doc.places.find((p) => p.id === id);
    if (place) {
      place.geo = {
        lat: +lat.toFixed(6),
        lng: +lng.toFixed(6),
        source: 'manual',
        by: named(),
        at: new Date().toISOString().replace(/\.\d+Z$/, 'Z')
      };
    }
  }, `מיקום ידני: ${name}`));

  /** Take a pin off, back to whatever the next rebuild works out. */
  const unpinPlace = async (id, name) => absolutise(await withPlaces((doc) => {
    const place = doc.places.find((p) => p.id === id);
    if (place) delete place.geo;
  }, `ביטול מיקום: ${name}`));

  /** Many pins at once, in one commit.
   *
   *  Correcting these positions is bulk work - most of them are wrong and only
   *  a person who lives here can say where they belong. A write per drag would
   *  mean a round trip per drag and a commit log of several hundred entries for
   *  one afternoon's work. */
  /* ---------- counting ----------
   *
   * Whether anybody out there opens this was a question the project had no way
   * to answer, and every argument about what to build next was being settled
   * without it.
   *
   * One beacon per event, sent and forgotten - no reply is read and a failure
   * is ignored. What leaves the browser is the name of the event and nothing
   * else: one of four fixed words. The worker keeps a tally per day and stores
   * no address, no cookie and no identifier of any kind, which is the only
   * version of this worth having on a map of where residents walk.
   */

  const COUNTED = 'dk.counted.v1';

  function stat(event) {
    // `?local` is somebody reading files off their own disk, and `editing` is
    // the editor at work rather than a visit. Ori opens this app more often
    // than anyone in the moshava does, and a number he dominates answers a
    // different question from the one being asked.
    if (!WORKER || RAW === './' || editing()) return;
    try {
      // text/plain keeps the beacon a simple request, which is the only kind
      // sendBeacon can make cross-origin without a preflight.
      const body = new Blob([JSON.stringify({ event })], { type: 'text/plain' });
      if (navigator.sendBeacon) navigator.sendBeacon(`${WORKER}/stat`, body);
      else fetch(`${WORKER}/stat`, { method: 'POST', body, keepalive: true });
    } catch (err) {
      /* counting is never allowed to be why the app misbehaves */
    }
  }

  /** The visit itself: once per tab, not once per reload of the layer list. */
  function statVisit() {
    try {
      if (sessionStorage.getItem(COUNTED)) return;
      sessionStorage.setItem(COUNTED, '1');
    } catch (err) {
      /* private mode: counted once per load, which is close enough */
    }
    stat('open');
  }

  /* ---------- the queue ----------
   *
   * A trail somebody sent in, not yet on the map. Before the worker this queue
   * ran on WhatsApp: export a file, send it, and an editor imported it by hand.
   * That worked and it lost trails, because a file in a chat is a thing
   * somebody has to remember.
   *
   * Approving is deliberately two writes rather than one, in this order: add
   * to trails first, drop from pending second. If the second fails the trail is
   * on the map twice over, which somebody will notice and can fix. The other
   * order loses a walk.
   */

  const PENDING = 'data/pending.json';
  const K_PENDING = 'dk.cache.pending.v1';
  const K_SENT = 'dk.sent.v1';          // what this browser sent in, and when
  const emptyQueue = () => ({ version: 1, updated: '', items: [] });

  const withPending = (mutate, message) =>
    withDoc(PENDING, K_PENDING, mutate, message, null, emptyQueue());

  /* ---------- what this browser sent ----------
   *
   * The queue is a shared file with no notion of who is reading it, so without
   * a local note of "these ids are mine" a sender has no way to be shown their
   * own trail waiting - and before this, sending consumed the draft and the
   * trail simply vanished from their screen with an alert as the only trace.
   *
   * Kept in localStorage rather than in the queue itself: an id in a public
   * file that says which device sent it is worth nothing to the map and is a
   * small fact about a person. The queue keeps the name they chose, which is
   * what a credit is, and nothing else.
   */

  function sent() {
    try {
      const rows = JSON.parse(localStorage.getItem(K_SENT) || '[]');
      return Array.isArray(rows) ? rows : [];
    } catch (err) {
      return [];
    }
  }

  function keepSent(rows) {
    try {
      // Twenty is generous for one person and stops a browser that has been
      // used for a mapping day from carrying an unbounded list forever.
      localStorage.setItem(K_SENT, JSON.stringify(rows.slice(-20)));
    } catch (err) {
      /* private mode: the sender simply is not shown their own queue */
    }
  }

  const remember = (id, name) => keepSent([...sent(), {
    id, name, at: new Date().toISOString()
  }]);

  const forget = (id) => keepSent(sent().filter((r) => r.id !== id));

  /** The queue as it stands. Throws when it could not be read.
   *
   *  An empty queue and an unreachable one used to come back identical, and
   *  that stopped being harmless once a sender is told what became of the trail
   *  they sent: "not in the queue any more" would have been announced to
   *  everybody the first time the worker was down. No worker at all is still
   *  not an error - there is genuinely no queue then. */
  async function queue() {
    if (!WORKER) return emptyQueue();
    const { json } = await getFile(PENDING);
    return json || emptyQueue();
  }

  /** A trip straight onto the map. Only an editor gets here.
   *
   *  What is written is the recipe and not the line: which shortcut, which way
   *  round, which drawn points. `trips` is a second array in the same document
   *  as the shortcuts it names, so a trail and the trips built on it are always
   *  written and read together and can never disagree about what exists. */
  async function publishTrip(draft, blobs, onStep) {
    const photos = await uploadAll(blobs, draft.name, onStep);
    if (onStep) onStep('מוסיף למסד…');

    const trip = {
      id: 'trip-' + Date.now().toString(36),
      name: draft.name,
      note: draft.note || '',
      photos: [...photos, ...(draft.videos || [])],
      links: cleanLinks(draft.links),
      parts: draft.parts,
      ...(draft.difficulty ? { difficulty: draft.difficulty } : {}),
      ...(draft.minutes ? { minutes: draft.minutes } : {}),
      origin: 'app',
      added: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
      by: named()
    };
    const doc = await withTrails((d) => { (d.trips = d.trips || []).push(trip); },
      `טיול חדש: ${draft.name}`);
    return { id: trip.id, doc: absolutise(doc) };
  }

  /** Send a trail in for review. Needs nothing from the sender but a name to
   *  be credited by, and that name is theirs to make up. */
  async function submit(draft, blobs, onStep) {
    await Safety.need();
    const photos = await uploadAll(blobs, draft.name, onStep);
    if (onStep) onStep('שולח…');
    const item = {
      id: 'sub-' + Date.now().toString(36),
      name: draft.name,
      note: draft.note || '',
      // A video is filed with the pictures, the way it is everywhere else on
      // this map: same gallery, same browsing order, a `yt` instead of a file.
      photos: [...photos, ...(draft.videos || [])],
      links: cleanLinks(draft.links),
      // A trip goes into the queue as its recipe, a trail as its line. The
      // reviewer sees both drawn the same way; only the approval differs.
      ...(draft.parts
        ? { parts: draft.parts,
            ...(draft.difficulty ? { difficulty: draft.difficulty } : {}),
            ...(draft.minutes ? { minutes: draft.minutes } : {}) }
        // A place or a hazard is a position and nothing else. An older copy
        // of this app looks for a line, finds none, and leaves the item alone.
        : draft.spot
          ? { lat: draft.lat, lng: draft.lng,
              ...(draft.hazard ? { hazard: draft.hazard } : {}) }
          : { path: draft.path }),
      ...(draft.spot ? {} : { length: draft.length }),
      // The colour the sender picked, carried through to approval. The queue
      // draws every item in its own yellow regardless, so this is not what it
      // looks like while it waits.
      ...(draft.color ? { color: draft.color } : {}),
      mode: draft.mode,
      submitted: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
      by: named()
    };
    await withPending((doc) => { doc.items.push(item); },
      `${draft.parts ? 'טיול' : draft.spot ? (draft.hazard ? 'מפגע' : 'מקום') : 'שביל'} שהתקבל: ${draft.name}`);
    // Noted only once the write has come back, so a failed send never leaves
    // this browser waiting on a trail that is not in the queue.
    remember(item.id, item.name);
    stat('send');
    return item.id;
  }

  /** A passer-by saying a hazard is gone. A queue item that names the hazard
   *  it settles; approving it removes that hazard (see approve). Not noted
   *  in this browser's ledger: there is nothing for the sender to come back
   *  to, and a second pin over the first would only confuse. */
  async function submitFixed(hazard, note) {
    await Safety.need();
    const item = {
      id: 'sub-' + Date.now().toString(36),
      name: `טופל: ${hazard.name}`,
      note: String(note || '').trim().slice(0, 240),
      photos: [],
      links: [],
      lat: hazard.lat,
      lng: hazard.lng,
      hazard: hazard.hazard,
      resolves: hazard.id,
      submitted: now(),
      by: named()
    };
    await withPending((doc) => { doc.items.push(item); }, `דיווח שטופל: ${hazard.name}`);
    stat('send');
    return item.id;
  }

  /* ---------- a sender's own trail, while it waits ----------
   *
   * `data/pending.json` and `img/` are the two paths the worker leaves ungated,
   * so somebody who sent a trail in can keep working on it without a password:
   * the photographs of a shortcut are usually taken on a second walk, and the
   * alternative was sending the same trail twice.
   *
   * Only what is attached, never the line and never the name: a queued trail is
   * a claim about the ground that somebody is about to review, and letting it
   * change underneath them would make the review meaningless.
   */

  const onPending = (id, mutate, message) => withPending((doc) => {
    const item = (doc.items || []).find((i) => i.id === id);
    if (!item) throw new Error('השביל כבר לא בתור. ייתכן שהוא כבר אושר.');
    mutate(item);
  }, message);

  async function addPendingPhotos(id, files, name, onStep) {
    await Safety.need();
    const photos = await uploadAll(files, name, onStep);
    if (onStep) onStep('מצרף…');
    await onPending(id, (item) => {
      item.photos = [...(item.photos || []), ...photos];
    }, `תמונות לשביל שממתין: ${name}`);
    return photos.length;
  }

  async function addPendingVideo(id, url, name) {
    const yt = youtubeId(url);
    if (!yt) throw new Error('זו לא כתובת של סרטון יוטיוב.');
    await Safety.need();
    return onPending(id, (item) => {
      if ((item.photos || []).some((p) => p.yt === yt)) {
        throw new Error('הסרטון הזה כבר משובץ כאן.');
      }
      item.photos = [...(item.photos || []), { yt, thumb: youtubeThumb(yt) }];
    }, `סרטון לשביל שממתין: ${name}`);
  }

  /** Move a queued trail onto the map. */
  async function approve(id) {
    const doc = await queue();
    const item = (doc.items || []).find((i) => i.id === id);
    if (!item) throw new Error('השביל כבר לא בתור.');

    // A queued trip is approved into the trips array. Everything else about
    // the queue - who sent it, its photos, dropping it afterwards - is the
    // same, so only the shape of what is appended differs.
    if (item.parts) {
      const trip = {
        id: 'trip-' + Date.now().toString(36),
        name: item.name,
        note: item.note || '',
        photos: item.photos || [],
        links: item.links || [],
        parts: item.parts,
        ...(item.difficulty ? { difficulty: item.difficulty } : {}),
        ...(item.minutes ? { minutes: item.minutes } : {}),
        origin: 'app',
        added: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
        by: item.by || '',
        approved_by: named()
      };
      const withTrip = await withTrails((d) => { (d.trips = d.trips || []).push(trip); },
        `אישור טיול: ${item.name}`);
      await withPending((d) => { d.items = d.items.filter((i) => i.id !== id); },
        `הוסר מהתור: ${item.name}`);
      return { id: trip.id, doc: absolutise(withTrip) };
    }

    // "It has been dealt with": the hazard it names comes off the map.
    if (item.resolves) {
      const cleared = await withTrails((d) => {
        d.waypoints = (d.waypoints || []).filter((w) => w.id !== item.resolves);
      }, `מפגע שטופל: ${item.name.replace(/^טופל: /, '')}`);
      await withPending((d) => { d.items = d.items.filter((i) => i.id !== id); },
        `הוסר מהתור: ${item.name}`);
      return { id: null, doc: absolutise(cleared) };
    }

    if (!item.path) {
      const spot = spotOf(item, { by: item.by || '', approved_by: named() });
      const withSpot = await withTrails((d) => { d.waypoints.push(spot); },
        `אישור ${spot.hazard ? 'מפגע' : 'מקום'}: ${item.name}`);
      await withPending((d) => { d.items = d.items.filter((i) => i.id !== id); },
        `הוסר מהתור: ${item.name}`);
      return { id: spot.id, doc: absolutise(withSpot) };
    }

    const seg = {
      id: 'app-' + Date.now().toString(36),
      name: item.name,
      note: item.note || '',
      photos: item.photos || [],
      links: item.links || [],
      path: item.path,
      length: item.length,
      // An approved trail joins the shortcuts layer, which is one colour: the
      // colour a sender may have picked stays in the queue.
      connects: [],
      entries: [
        { lat: item.path[0][0], lng: item.path[0][1] },
        { lat: item.path[item.path.length - 1][0], lng: item.path[item.path.length - 1][1] }
      ],
      origin: 'app',
      mode: item.mode,
      added: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
      by: item.by || '',
      approved_by: named()
    };
    const trails = await withTrails((d) => { d.segments.push(seg); },
      `אישור שביל: ${item.name}`);
    await withPending((d) => { d.items = d.items.filter((i) => i.id !== id); },
      `הוסר מהתור: ${item.name}`);
    return { id: seg.id, doc: absolutise(trails) };
  }

  const reject = (id, name) => withPending(
    (d) => { d.items = d.items.filter((i) => i.id !== id); },
    `נדחה מהתור: ${name}`);

  const movePlaces = async (changes) => absolutise(await withPlaces((doc) => {
    const at = new Date().toISOString().replace(/\.\d+Z$/, 'Z');
    const byId = new Map(doc.places.map((p) => [p.id, p]));
    changes.forEach(({ id, lat, lng }) => {
      const place = byId.get(id);
      if (!place) return;
      place.geo = { lat, lng, source: 'manual', by: named(), at };
    });
  }, `עדכון מיקומים: ${changes.length} מקומות`));

  return {
    RAW, OWNER, REPO, WORKER,
    squeeze, load, asset, cleanLinks, stat, statVisit,
    isEditor, editor, editing, named, setName, enable, disable, resume, writable,
    publish, publishTrip, publishSpot, moveSpot, remove, reshape, splitOut, rename, setLinks, setNote, setColor,
    addPhotos, removePhoto, addVideo, youtubeId, youtubeThumb, photoKey, setPhotoPlaces,
    addLayer, editLayer, removeLayer, setLayer,
    pinPlace, unpinPlace, movePlaces,
    keyHeader,
    queue, submit, submitFixed, approve, reject,
    sent, forget, addPendingPhotos, addPendingVideo,
    get offline() { return state.offline; }
  };
})();
