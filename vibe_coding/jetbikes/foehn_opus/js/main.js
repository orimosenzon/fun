// FÖHN: boot, render loop, cameras, menus.
import { Scaler } from './render/scaler.js';
import * as THREE from '../lib/three.module.min.js';
import { initTerrain, groundAt, surfaceAt, T } from './sim/terrain.js';
import { buildScenery, treeBeside } from './sim/scenery.js';
import { Game } from './sim/game.js';
import { Autopilot } from './sim/autopilot.js';
import { Recorder } from './sim/replay.js';
import { planReplay } from './sim/director.js';
import { flights } from './ui/history.js';
import { StepFilm, LiveFilm, filmCaps, FPS } from './ui/film.js';
import { EVENTS, FREE, eventById } from './sim/courses.js';
import { len, yprOf, qrot, clamp, lerp } from './sim/vmath.js';
import { G, REAR } from './sim/bike.js';
import { ChaseRig, tremble, poseBetween } from './sim/chase.js';
import { U, TIMES, WEATHER, setTime, makeNoiseTexture, skyColor } from './render/env.js';
import { buildWeather } from './render/weather.js';
import { FEEL, FEEL_DEFAULT } from './sim/fcs.js';
import { buildTerrain, updateTerrain, bakeSunShadow } from './render/terrain.js';
import { buildSky } from './render/sky.js';
import { Clouds } from './render/clouds.js';
import { buildWater, renderReflection, water } from './render/water.js';
import { buildForest, updateForest, forest } from './render/forest.js';
import { buildGrass } from './render/grass.js';
import { Fauna } from './sim/fauna.js';
import { buildFauna } from './render/fauna.js';
import { buildFlora } from './render/flora.js';
import { buildProps, Gates } from './render/props.js';
import { buildSwiss } from './render/swiss.js';
import { buildSiteMap } from './render/siteMap.js';
import { buildHorn } from './render/matterhorn.js';
import { buildLife } from './render/life.js';
import { Targets } from './render/targets.js';
import { buildCastleMesh } from './render/castle.js';
import { W as SW } from './sim/swiss.js';
import { hitCastle, nearCastle, indoor } from './sim/castle.js';
import { MouseAim } from './sim/aim.js';
import { flipFor } from './sim/stunts.js';
import { buildTunnel } from './render/tunnel.js';
import { hitTunnel, syncUnder, RING } from './sim/tunnel.js';
import { buildBike } from './render/bikeModel.js';
import { FX } from './render/fx.js';
import { Post } from './render/post.js';
import { Input } from './ui/input.js';
import { Audio, renderSound } from './ui/audio.js';
import { Hud, fmtTime } from './ui/hud.js';
import { t, tf, esc, evName, evTag, lang, setLang, langUrl } from './i18n.js';
import { encodeChallenge, decodeChallenge, challengeHash, challengeFromHash, cleanName } from './sim/challenge.js';
import { playStory } from './ui/story.js';

const $ = (id) => document.getElementById(id);
const Q = new URLSearchParams(location.search);
const load = (p, text) => { $('lbar').firstElementChild.style.width = Math.round(p * 100) + '%'; if (text) $('ltxt').textContent = text; return new Promise((r) => setTimeout(r, 0)); };

// ---------------- persistent state ----------------
const KEY = 'foehn-opus.v1';
const save = (() => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } })();
save.best = save.best || {}; save.set = Object.assign({ time: 'afternoon', quality: matchMedia('(pointer: coarse)').matches ? 'medium' : 'high', invert: false, weather: 'clear', wind: 1 }, save.set || {});
// (while an event runs its own day, the rider's own hour, weather and wind are held here and are what is kept)
let envHold = null;
const persist = () => { try { localStorage.setItem(KEY, JSON.stringify(envHold ? { ...save, set: { ...save.set, ...envHold } } : save)); } catch { /* private mode */ } };
const b64 = (f32) => { const u = new Uint8Array(f32.buffer); let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(s); };
const unb64 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); };
const bestOf = (id) => { const b = save.best[id]; if (!b) return null; if (!b._g && b.ghost) { try { b._g = unb64(b.ghost); } catch { b._g = null; } } return { time: b.time, splits: b.splits, ghost: b._g, medal: b.medal }; };
if (Q.get('time') && TIMES[Q.get('time')]) save.set.time = Q.get('time');
if (Q.get('q')) save.set.quality = Q.get('q');
if (WEATHER[Q.get('wx')]) save.set.weather = Q.get('wx');
if (Q.has('wind')) save.set.wind = Math.max(0, Math.min(3, +Q.get('wind') | 0));
if (!WEATHER[save.set.weather]) save.set.weather = 'clear';

async function boot() {
  await load(0.03, t('load.valley'));
  const [meta, buf] = await Promise.all([fetch('assets/meta.json').then((r) => r.json()), fetch('assets/terrain.bin').then((r) => r.arrayBuffer())]);
  initTerrain(buf, meta);
  await load(0.12, t('load.trees'));
  buildScenery();
  await load(0.25, t('load.mountains'));

  // ---------------- renderer ----------------
  const canvas = $('c');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance', stencil: false });
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.NoToneMapping; renderer.autoClear = true; renderer.info.autoReset = true;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(64, 1, 0.3, 60000);
  const QUAL = { low: { scale: 0.7, msaa: 0, refl: false, shadow: 1024, area: 60, forest: 0.6, grass: 0, cloud: [5, 16] }, medium: { scale: 0.85, msaa: 2, refl: true, shadow: 2048, area: 95, forest: 0.8, grass: 0.4, cloud: [4, 24] }, high: { scale: 1, msaa: 4, refl: true, shadow: 3072, area: 140, forest: 1, grass: 1, cloud: [3, 36] } };
  let qual = QUAL[save.set.quality] || QUAL.high;
  makeNoiseTexture();
  const post = new Post(renderer), clouds = new Clouds(renderer);
  const scaler = new Scaler();
  let dynScale = 1, viewW = 1, viewH = 1;
  function resize() {
    viewW = innerWidth; viewH = innerHeight;
    const pr = Math.min(devicePixelRatio || 1, 1.5) * qual.scale * dynScale * (+Q.get('scale') || 1);
    renderer.setPixelRatio(1); renderer.setSize(Math.round(viewW * pr), Math.round(viewH * pr), false);
    post.msaa = qual.msaa; post.setSize(Math.round(viewW * pr), Math.round(viewH * pr)); clouds.setSize(post.w, post.h, ...qual.cloud);
    camera.aspect = viewW / viewH; camera.updateProjectionMatrix();
  }
  addEventListener('resize', resize);

  let sunInfo = setTime(save.set.time, renderer);
  const sun = new THREE.DirectionalLight(0xffffff, Math.PI); sun.castShadow = true;
  sun.shadow.mapSize.set(qual.shadow, qual.shadow); sun.shadow.camera.near = 1; sun.shadow.camera.far = 900;
  // the square of real shadows, wide enough that the trees one flies towards already have theirs
  function shadowArea() {
    const SH = qual.area; Object.assign(sun.shadow.camera, { left: -SH, right: SH, top: SH, bottom: -SH }); sun.shadow.camera.updateProjectionMatrix();
    if (sun.shadow.mapSize.x !== qual.shadow) { sun.shadow.mapSize.set(qual.shadow, qual.shadow); if (sun.shadow.map) { sun.shadow.map.dispose(); sun.shadow.map = null; U.uShadowOn.value = 0; } }
    U.uShadowPx.value = 1 / qual.shadow;
  }
  sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.03; shadowArea();
  scene.add(sun, sun.target);
  const hemi = new THREE.HemisphereLight(0xffffff, 0xffffff, Math.PI * 0.75); scene.add(hemi);
  scene.fog = new THREE.FogExp2(0x8899aa, 0.00004);

  await buildTerrain(scene, (p) => load(0.25 + 0.3 * p));
  await load(0.56, t('load.shadows'));
  const sky = buildSky(scene);
  buildWater(scene, renderer);
  await load(0.62, t('load.forest'));
  buildForest(scene); forest.soft(qual.msaa > 0);
  const grass = buildGrass(scene);
  // the animals: placed at once, drawn as soon as their models have arrived
  const fauna = new Fauna(), ZERO3 = [0, 0, 0]; let herds = { update() {}, meshes: [] };
  buildFauna(scene, fauna).then((h) => { herds = h; }).catch((e) => console.warn('no animals:', e));
  let flora = { update() {} };
  buildFlora(scene, fauna).then((f) => { flora = f; }).catch((e) => console.warn('no plants:', e));
  await load(0.7, t('load.village'));
  buildProps(scene); const site = buildSiteMap(); buildHorn(scene); const swiss = buildSwiss(scene), life = buildLife(scene); SW.t = +Q.get('clock') || 9;
  const lifeOpt = { gun: false, dust: (p) => { for (let i = 0; i < 3; i++) fx.soft.spawn([p[0] + Math.random() - 0.5, p[1], p[2] + Math.random() - 0.5], [0, 1.2, 0], [0.42, 0.36, 0.26], 0.3, 0.6, 1.1, 1.6, 1.2, 0.4); },
    fire: (p, d) => { const r = Math.random; for (let i = 0; i < 9; i++) { const v = 44 + 20 * r(); fx.fire.spawn([p.x + d.x * i * 0.5, p.y + d.y * i * 0.5, p.z + d.z * i * 0.5], [d.x * v + (r() - 0.5) * 8, d.y * v + (r() - 0.5) * 8, d.z * v + (r() - 0.5) * 8], [3.4, 1.1 + 0.8 * r(), 0.2], 0.85, 0.9 + r(), 0.55 + 0.5 * r(), 7, 1.1, -3); } } };
  const castle = buildCastleMesh(scene), castleOpt = { bike: null, cam: camera.position, quiet: false, fire: lifeOpt.fire, spark: (p) => { const r = Math.random; fx.fire.spawn(p, [(r() - 0.5) * 3 - 1, 2.5 + 4 * r(), (r() - 0.5) * 3], [3.2, 1.2 + 0.6 * r(), 0.25], 0.9, 0.07 + 0.06 * r(), 0.7 + 0.9 * r(), 0, 0.9, 4); } };
  const tunnel = buildTunnel(scene);      // the ring under the second lake
  let deep = 0;                           // 0 in the open .. 1 under the earth: where the camera is
  const gates = new Gates(scene), targets = new Targets(scene);
  const model = buildBike(); scene.add(model.root);
  const ghost = buildBike(true); ghost.root.visible = false; scene.add(ghost.root);                   // my own best run
  const rival = buildBike(true, 0xffa040); rival.root.visible = false; scene.add(rival.root);         // a friend's, from a challenge link
  const fx = new FX(scene, model);
  const weather = buildWeather(scene);
  const pmrem = new THREE.PMREMGenerator(renderer);
  let envRT = null;

  function applyTime(key) {
    const wx = WEATHER[save.set.weather];
    sunInfo = setTime(key, renderer, wx);
    bakeSunShadow(sunInfo.sun); site.shade(sunInfo.sun, wx.ov);
    weather.set(save.set.weather); scene.fog.density = wx.fog2; rays = 1 - wx.ov;
    sun.color.copy(U.uSunCol.value); hemi.color.copy(U.uAmbSky.value); hemi.groundColor.copy(U.uAmbGnd.value);
    const hz = skyColor(U.uSunAz.value + 1.6, 0.03); scene.fog.color.setRGB(hz[0], hz[1], hz[2]);
    swiss.setNight(sunInfo.night || clamp(1 - sunInfo.sun[1] / 0.16, 0, 1)); castle.setNight(sunInfo.night || clamp(1 - sunInfo.sun[1] / 0.24, 0, 1));
    // reflections on the bike: the sky itself
    clouds.off();
    const es = new THREE.Scene(); const s2 = sky.clone(); es.add(s2);
    if (envRT) envRT.dispose();
    envRT = pmrem.fromScene(es, 0, 1, 70000); scene.environment = envRT.texture; scene.environmentIntensity = 0.55;
    exposure = ({ morning: 1.0, noon: 0.8, afternoon: 0.9, golden: 1.05, dusk: 1.6, night: 1.9 }[key] || 1) * (wx.ov ? 1.25 : 1);
  }
  let exposure = 1, rays = 1;
  await load(0.78, t('load.sun'));
  applyTime(save.set.time);

  // ---------------- game ----------------
  const game = new Game(), input = new Input(), audio = new Audio(), hud = new Hud();
  input.invert = save.set.invert;
  // ---- the mouse (sim/aim.js): it points, the computer flies there ----
  const MOUSE_LV = [0, 0.6, 1, 1.6], aim = new MouseAim(), mouseSay = (k) => t('mouse.' + k);
  if (save.set.mouse === undefined) save.set.mouse = 2;                       // off, fine, normal, quick
  const setMouse = () => { aim.sens = MOUSE_LV[save.set.mouse] || 1; };
  setMouse();
  const mouseWanted = () => save.set.mouse > 0 && !touchUI && mode === 'play' && !paused && !brief && game.state !== 'finished' && !$('help').classList.contains('on');
  let escT = 0;
  const rec = new Recorder(game);
  // the sound switch in the corner (and the M key); the choice is kept for the next visit
  const setMute = (m) => { audio.setMuted(m); save.set.muted = m; persist(); const b = $('mute'); b.classList.toggle('muted', m); b.title = t(m ? 'mute.off' : 'mute.on'); b.setAttribute('aria-label', b.title); };
  setMute(!!save.set.muted);
  $('mute').onclick = (e) => { setMute(!audio.muted); e.currentTarget.blur(); };
  let fcaps = null; filmCaps().then((c) => { fcaps = c; });      // how this browser can make a video file, if at all
  let rp = null;                          // the replay that is on screen now, if any
  let auto = null, mode = 'menu', paused = false, camMode = Q.get('cam') || 'chase', time = 0, flash = 0;
  const CAMS = ['chase', 'close', 'cockpit', 'cine'];
  const camPos = new THREE.Vector3(), camLook = new THREE.Vector3(), cine = { p: new THREE.Vector3(), t: 0 };
  let camInit = false, fov = 64, lean = 0, lastCtl = { turn: 0, pitch: 0 };
  const lookA = [0, 0, 0]; let stuntCam = 0;
  const camBike = [0, 0, 0], camUp = new THREE.Vector3(0, 1, 0); let acroCam = 0, camInvT = 0, camInv = false, acroSeen = false;      // the chase camera in aerobatic mode
  const touchUI = Q.has('touch') || matchMedia('(pointer: coarse)').matches;
  if (!touchUI) input.enableMouse(document.body, mouseWanted, () => { if (mode === 'play' && !paused && game.state !== 'finished') { escT = performance.now(); setPause(true); } });
  if (touchUI) input.enableTouch($('touch'));
  $('touch').classList.remove('on');

  // ---- a challenge link (sim/challenge.js) ----
  // #c=... in the address is a friend's record: event, time, splits, name and ghost. It is kept
  // for the visit: every run of that event races the friend's ghost (orange; my own best stays
  // beside it in blue), the gates are timed against the friend, and the finish says who won. My
  // own record is measured and kept exactly as always.
  let chal = null, racing = null, myBest = null, invited = false, gate = 'brief';     // the record from the link; the one being raced now; my own for this event; the gate that holds the start

  // ---- an event may carry the hour, the weather and the wind with it ('day': they change as it goes) ----
  const envKey = (e) => e.time + '/' + e.weather + '/' + e.wind;
  const envNow = () => ({ time: save.set.time, weather: save.set.weather, wind: save.set.wind });
  function setEnv(e) {
    if (!envHold) envHold = envNow();
    if (envKey(e) === envKey(envNow())) return;
    const sky = e.time !== save.set.time || e.weather !== save.set.weather;
    save.set.time = e.time; save.set.weather = e.weather; save.set.wind = e.wind;
    if (sky) applyTime(e.time);
    game.setWind(e.wind);
  }
  function restoreEnv() { if (!envHold) return; const e = envHold; envHold = null; const sky = e.time !== save.set.time || e.weather !== save.set.weather; Object.assign(save.set, e); if (sky) applyTime(e.time); }
  const envText = (e) => t('time.' + e.time) + ' · ' + t('wx.' + e.weather) + ' · ' + t('set.wind') + t('wind.' + e.wind);
  function startEvent(id, demo = false) {
    restoreEnv();
    game.windLevel = save.set.wind; game.windSeed = Q.has('seed') ? +Q.get('seed') : 1 + Math.floor(Math.random() * 1e6);   // no two runs get the same gusts
    if (mode === 'play') saveRun();                  // the run that is being left goes into the history
    racing = !demo && chal && chal.ev === id ? chal : null; myBest = demo ? null : bestOf(id);
    game.load(id, demo ? null : racing ? { time: racing.time, splits: racing.splits, ghost: racing.ghost } : myBest); fauna.reset();
    // an event of the story opens with its page of the story (once a visit; ?brief shows it always, ?nobrief never);
    // the event of a challenge link opens with the invitation instead, the first time
    brief = !demo && !!game.ev.story && !briefSeen[id] && (Q.has('brief') || (!Q.has('nobrief') && !navigator.webdriver));
    if (racing && !invited) { invited = true; brief = true; gate = 'inv'; showInvite(); } else { gate = 'brief'; if (brief) briefSeen[id] = true; }
    $('brief').classList.toggle('on', brief && gate === 'brief'); $('inv').classList.toggle('on', brief && gate === 'inv');
    if (game.ev.env) setEnv(game.ev.env);              // an event with a day of its own begins at its own hour
    rec.reset(); run = demo ? 0 : Date.now(); runN = 0;
    auto = demo ? new Autopilot(game) : null;
    gates.setEvent(game.build); targets.setEvent(game); hud.setEvent(game, racing && { name: racing.name, time: racing.time, mine: myBest });
    $('tFire').style.display = !demo && game.gunOn ? '' : 'none';
    mode = demo ? 'menu' : 'play'; paused = false; camInit = false; audio.streak = 0; aim.drop(); trick = null; hud.chainEnd(null);
    if (!demo) { camMode = camMode === 'cine' ? 'chase' : camMode; hud.show(true); ['menu', 'pause', 'finish', 'help'].forEach((m) => $(m).classList.remove('on')); if (touchUI) $('touch').classList.add('on'); hintFor(id); }
    else { hud.show(false); game.stateT = 0.01; camMode = 'cine'; cine.t = 0; }
    ghost.root.visible = rival.root.visible = false;
  }
  let brief = false; const briefSeen = {};
  $('briefGo').onclick = (e) => { brief = false; $('brief').classList.remove('on'); e.currentTarget.blur(); };
  // the invitation: who challenges, to what, in how much, and how I stand
  function showInvite() {
    const who = chal.name ? `<b>${esc(chal.name)}</b>` : '', mine = bestOf(chal.ev);
    $('invTitle').textContent = t('inv.title'); $('invEv').textContent = evName(game.ev);
    $('invFrom').innerHTML = tf(chal.name ? 'inv.from' : 'inv.anon', { name: who }); $('invTime').textContent = fmtTime(chal.time);
    $('invMine').innerHTML = mine ? `${t('hud.best')}<span class="num">${fmtTime(mine.time)}</span>` : (game.ev.medals ? t('hud.noBest') : '');
    $('invHow').style.display = ''; $('invGo').style.display = '';
  }
  // a link that is not a challenge of ours (broken, tampered with, another version, an event we do not have)
  function showBadLink(key) {
    $('invTitle').textContent = t('inv.badTitle'); $('invEv').textContent = t(key); $('invFrom').textContent = $('invTime').textContent = $('invMine').textContent = '';
    $('invHow').style.display = 'none'; $('invGo').style.display = 'none'; $('inv').classList.add('on');
  }
  $('invGo').onclick = (e) => { brief = false; $('inv').classList.remove('on'); e.currentTarget.blur(); audio.start(); };
  $('invMenu').onclick = () => { brief = false; $('inv').classList.remove('on'); if (mode === 'play') toMenu(); };
  function hintFor(id) {
    const first = !save.best[id];
    if (id === 'first' && first) hud.hint(t('hint.first'));
    else if (id === 'free') hud.hint(t('hint.free'));
    else if (id === 'castle' && first) hud.hint(t('hint.castle'));
    else if (id === 'hunt') hud.hint(t('hint.hunt'));
    else if (id === 'ring') hud.hint(t('hint.ring'));
    else hud.hint('');
    setTimeout(() => hud.hint(''), 14000);
  }
  function toMenu() {
    startEvent('tour', true); buildCards();
    $('menu').classList.add('on'); ['pause', 'finish', 'help'].forEach((m) => $(m).classList.remove('on')); $('touch').classList.remove('on');
  }
  function buildCards() {
    const el = $('cards'); el.innerHTML = '';
    for (const ev of [...EVENTS, FREE]) {
      // (a div, not a button: the little "challenge" button beside the record lives inside it)
      const b = save.best[ev.id], card = document.createElement('div'); card.className = 'card panel'; card.setAttribute('role', 'button'); card.tabIndex = 0;
      const medals = ev.medals ? [1, 2, 3].map((k) => `<i class="medal ${b && b.medal >= k ? 'g' + k : ''}"></i>`).join('') : '';
      const from = chal && chal.ev === ev.id ? `<div class="meta from rival">${tf('card.chalFrom', { name: chal.name ? esc(chal.name) : t('chal.anon') })}</div>` : '';
      card.innerHTML = `<h3><span>${evName(ev)}</span><span>${medals}</span></h3><p>${evTag(ev)}</p><div class="meta"><span>${ev.medals ? t('card.gold') + '<span class="num">' + fmtTime(ev.medals[0]) + '</span>' : t('card.noClock')}</span><span>${b ? t('card.best') + '<span class="num">' + fmtTime(b.time) + '</span>' + (ev.medals && b.splits ? `<button class="b chal" type="button">${t('card.chal')}</button>` : '') : ''}</span></div>${from}`;
      card.onclick = (e) => { if (e.target.closest('.chal')) return; audio.start(); audio.click(); startEvent(ev.id); };
      card.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); card.click(); } };
      const cb = card.querySelector('.chal'); if (cb) cb.onclick = (e) => { e.stopPropagation(); audio.start(); openChallenge(ev); };
      el.appendChild(card);
    }
    $('bTime').textContent = t('set.time') + t('time.' + save.set.time);
    $('bWx').textContent = t('set.wx') + t('wx.' + save.set.weather); $('bWind').textContent = t('set.wind') + t('wind.' + save.set.wind);
    $('bQual').textContent = t('set.quality') + t('q.' + save.set.quality);
    $('bInv').textContent = t('set.axis') + t(save.set.invert ? 'axis.inv' : 'axis.norm');
    $('bMouse').textContent = t('set.mouse') + t('mouse.' + save.set.mouse); $('bMInv').textContent = t('set.mInv') + t(save.set.mInv ? 'mInv.inv' : 'mInv.norm');
    $('bMouse').style.display = touchUI ? 'none' : ''; $('bMInv').style.display = touchUI || !save.set.mouse ? 'none' : '';
    $('bLang').textContent = t('lang.other'); $('bShare').textContent = t('share');
  }
  $('bTime').onclick = () => { const k = Object.keys(TIMES); save.set.time = k[(k.indexOf(save.set.time) + 1) % k.length]; persist(); applyTime(save.set.time); buildCards(); };
  $('bWx').onclick = () => { const k = Object.keys(WEATHER); save.set.weather = k[(k.indexOf(save.set.weather) + 1) % k.length]; persist(); applyTime(save.set.time); buildCards(); };
  $('bWind').onclick = () => { save.set.wind = (save.set.wind + 1) % 4; persist(); game.setWind(save.set.wind); buildCards(); };
  $('bQual').onclick = () => { const k = ['low', 'medium', 'high']; save.set.quality = k[(k.indexOf(save.set.quality) + 1) % 3]; qual = QUAL[save.set.quality]; persist(); shadowArea(); forest.soft(qual.msaa > 0); forest.mat.needsUpdate = true; resize(); buildCards(); };
  $('bInv').onclick = () => { save.set.invert = !save.set.invert; input.invert = save.set.invert; persist(); buildCards(); };
  $('bMouse').onclick = () => { save.set.mouse = (save.set.mouse + 1) % 4; setMouse(); persist(); buildCards(); };
  $('bMInv').onclick = () => { save.set.mInv = !save.set.mInv; persist(); buildCards(); };
  $('bLang').onclick = () => { setLang(lang === 'he' ? 'en' : 'he'); buildCards(); hud.setEvent(game, racing && { name: racing.name, time: racing.time, mine: myBest }); };
  $('bShare').onclick = async () => {
    const url = langUrl().replace(/#.*$/, '');            // (the game itself, not the challenge that may have brought us here)
    if (navigator.share) { try { await navigator.share({ title: 'FÖHN', text: t('share.text'), url }); return; } catch (e) { if (e.name === 'AbortError') return; } }
    try { await navigator.clipboard.writeText(url); } catch { prompt('', url); return; }
    const b = $('bShare'); b.textContent = t('share.copied'); setTimeout(() => (b.textContent = t('share')), 1800);
  };
  $('bHelp').onclick = $('pHelp').onclick = () => $('help').classList.add('on');
  $('hClose').onclick = () => $('help').classList.remove('on');
  $('pResume').onclick = () => setPause(false);
  $('pReplay').onclick = $('fReplay').onclick = () => startReplay();
  $('rExit').onclick = () => stopReplay();
  $('rSave').onclick = () => startFilm();
  $('fFilm').onclick = () => startReplay({ video: true });
  $('bHist').onclick = () => openHistory();
  $('hiClose').onclick = () => $('hist').classList.remove('on');
  $('bCred').onclick = () => $('cred').classList.add('on');
  // the opening film: once on the first visit, and again from the menu
  let story = null;
  const runStory = (from = 0, gate = false, first = true) => { if (story || mode !== 'menu') return; try { localStorage.setItem('foehn-opus.story', '1'); } catch { /* private mode */ } story = playStory({ lang, audio, from, gate, first, draft: !first, wake: () => audio.start(), onEnd: () => { story = null; if (mode === 'menu' && camMode === 'chase') { camMode = 'cine'; cine.t = 0; camInit = false; } }, onScene: (id) => { if (id === 'fly' && mode === 'menu') { startEvent('tour', true); camMode = 'chase'; camInit = false; } } }); };   // (the last scene is the real valley: the bike lifts off the pad as the drawing dissolves)
  $('bStory').onclick = (e) => { e.currentTarget.blur(); audio.start(); setTimeout(() => runStory(0, true, false), 60); };   // (from the menu: the film, or the draft of the live-action one)
  $('cClose').onclick = () => $('cred').classList.remove('on');
  addEventListener('pagehide', () => saveRun());
  $('pRestart').onclick = $('fRetry').onclick = () => startEvent(game.ev.id);
  $('pMenu').onclick = $('fMenu').onclick = toMenu;
  $('fNext').onclick = () => { const i = EVENTS.findIndex((e) => e.id === game.ev.id); startEvent(i >= 0 && i < EVENTS.length - 1 ? EVENTS[i + 1].id : 'free'); };
  // ---- the trick key: E (or the wheel of the mouse pressed) and a direction, from the arrows or from a flick of the mouse ----
  // The direction counts if it was already held, or comes while the key is down. The key alone is a backflip.
  const PAD_FLIP = { PadBack: 'back', PadFront: 'front', PadLeft: 'rollL', PadRight: 'rollR' };
  let trick = null;                       // { t, x, y }: the key is down and waits for a direction
  const keyDir = () => { const K = (c) => (input.keys.has(c) ? 1 : 0), tc = input.touch; return { x: K('ArrowRight') - K('ArrowLeft') + (tc.on ? tc.turn : 0), y: K('ArrowDown') - K('ArrowUp') + (tc.on ? tc.pitch : 0), s: K('KeyD') - K('KeyA') }; };
  function trickStart() { if (game.state !== 'fly') return; if (game.sim.fcs.stunt) { game.stunts.flip(game.sim.fcs.stunt.kind); return; } trick = { t: 0, x: 0, y: 0, k: null, kt: 0 }; }
  function trickStep(dt, m) {
    if (!trick) return;
    trick.t += dt; trick.x += m.dx; trick.y -= m.dy * (save.set.mInv ? -1 : 1);
    const d = keyDir(), l = Math.hypot(trick.x, trick.y); let k = flipFor(d.x, d.y, d.s);
    if (k && trick.kt < 0.07 && k !== trick.k) { trick.k = k; trick.kt = 0; }         // (a moment for the second arrow of a slanting one)
    if (trick.k) { trick.kt += dt; if (trick.kt < 0.07) return; k = trick.k; }
    else if (l > 42) k = flipFor(trick.x / l, trick.y / l);
    if (!k && !input.keys.has('KeyE') && trick.t > 0.05) k = 'back';
    if (k) { trick = null; game.stunts.flip(k); }
  }
  const poseKey = () => { for (let i = 1; i <= 8; i++) if (input.keys.has('Digit' + i) || input.keys.has('Numpad' + i)) return i; return 0; };
  let armT = 9;                            // s since the arrows (or a pad) were last used
  // the stick for this frame: the keys, and where they are quiet, the mouse
  function hands(dt) {
    const ctl = input.read(dt, game.acro ? 0 : FEEL.ease), m = input.takeMouse(), b = game.bike;
    trickStep(dt, m); game.stunts.pose(poseKey());
    if (trick) { m.dx = m.dy = 0; ctl.turn = ctl.pitch = 0; ctl.strafe = 0; }                         // (the hand is showing a direction, not steering)
    if (!input.mouse.locked) { if (aim.on) aim.drop(); return ctl; }
    if (m.right || (m.left && !game.gunOn)) ctl.boost = true; if (m.left && game.gunOn) ctl.fire = true;
    if (m.wheel) ctl.dvt = m.wheel / 100 * (10 / 3.6);
    if (game.state === 'crashed' || game.sim.fcs.stunt || game.sim.fcs.rec) { aim.drop(); return ctl; }
    if (ctl.stick) { armT = 0; if (aim.on) aim.drop(); return ctl; }
    // (straight after the arrows the bike is still coming out of their turn: a nudge of the table does not take it over yet)
    armT += dt; if (armT < 0.25 && !aim.on) return ctl;
    if (!aim.on && Math.hypot(m.dx, m.dy) < 1.5) return ctl;
    aim.move(m.dx, m.dy, b, game.acro, !!save.set.mInv);
    if (b.contactN > 0 && aim.gam < 0) aim.gam = 0;                                                   // (landed: the mark that pointed at the ground comes up level)
    const s = aim.read(dt, b, game.acro); if (s) { ctl.turn = s.turn; ctl.pitch = s.pitch; ctl.aimed = true; }
    return ctl;
  }
  function setPause(p) { if (mode !== 'play') return; paused = p; $('pause').classList.toggle('on', p); if (audio.ctx) p ? audio.ctx.suspend() : audio.ctx.resume(); }
  addEventListener('visibilitychange', () => { if (document.hidden && mode === 'play' && game.state === 'fly') setPause(true); });

  const REC_EVENTS = ['go', 'gate', 'land', 'crash', 'respawn', 'shot', 'shotEnd', 'pop'];
  // what the gun does to eyes and ears, in the flight and again in its replay
  function gunFx(e) {
    const r = Math.random;
    if (e.type === 'shot') {
      audio.shot(); fx.shake = Math.max(fx.shake, 0.25);
      for (let i = 0; i < 10; i++) fx.fire.spawn(e.p, [e.v[0] * 0.06 + (r() - 0.5) * 5, e.v[1] * 0.06 + (r() - 0.5) * 5, e.v[2] * 0.06 + (r() - 0.5) * 5], [3, 2, 0.8], 0.9, 0.35 + 0.3 * r(), 0.09 + 0.07 * r(), 3, 3);
      const bv = game.bike.v;                                             // the puff of the muzzle leaves with the bike, or the rider flies through it
      for (let i = 0; i < 3; i++) fx.soft.spawn(e.p, [bv[0] + (e.v[0] - bv[0]) * 0.03 + (r() - 0.5) * 2, bv[1] + 0.5 + r(), bv[2] + (e.v[2] - bv[2]) * 0.03 + (r() - 0.5) * 2], [0.8, 0.8, 0.8], 0.16, 0.12 + 0.1 * r(), 0.35 + 0.25 * r(), 1.2, 2.5);
    } else if (e.type === 'pop') {
      audio.pop();
      for (let i = 0; i < 46; i++) { const a = r() * 6.283, u = r() * 2 - 1, q = Math.sqrt(1 - u * u), sp = 6 + 16 * r(); fx.soft.spawn(e.p, [Math.cos(a) * q * sp, u * sp, Math.sin(a) * q * sp], i % 3 ? [0.95, 0.25, 0.15] : [1, 0.85, 0.5], 0.9, 0.25 + 0.35 * r(), 0.5 + 0.6 * r(), 0.6, 2.2, 6); }
    } else if (e.type === 'shotEnd' && (e.end === 'ground' || e.end === 'water' || e.end === 'wall')) {
      const w = e.end === 'water', c = w ? [0.85, 0.9, 0.95] : [0.5, 0.44, 0.34];
      if (camera.position.distanceTo(tmpV.set(e.p[0], e.p[1], e.p[2])) < 400) audio.thud(w);
      for (let i = 0; i < 16; i++) fx.soft.spawn(e.p, [(r() - 0.5) * 6, 3 + 9 * r(), (r() - 0.5) * 6], c, 0.6, 0.4 + 0.5 * r(), 0.7 + 0.7 * r(), 2.5, 1.2, w ? 9 : 3);
    }
  }
  function onEvents() {
    for (const e of game.events) {
      if (mode !== 'play') { if (e.type === 'crash') fx.explode(e.p, e.v, e.water); if (e.type === 'respawn' && auto) auto.reset(); if (e.type === 'finish') setTimeout(() => mode === 'menu' && startEvent('tour', true), 2500); continue; }
      if (REC_EVENTS.includes(e.type)) rec.mark(e.type, e);
      if (e.type === 'stage') { setEnv(e.env); rec.mark('stage', { env: e.env }); hud.message('', envText(e.env), 3.2); }      // the day moves on
      switch (e.type) {
        case 'count': hud.message(String(e.n), '', 0.8); audio.count(false); break;
        case 'go': if (game.ev.medals) { hud.message(t('go'), '', 0.9); audio.count(true); } break;
        case 'gate': audio.gate(e.perfect, e.last); hud.delta(e.delta); if (said(e)) { /* the story speaks */ } else if (e.perfect) hud.message('', t('perfect'), 0.7); flash = 0.06; break;
        case 'land': audio.gate(e.perfect, e.last); hud.delta(e.delta); if (!e.last && !said(e)) hud.message(t('landed'), t('landed.sub'), 1.4); break;
        case 'miss': audio.miss(); hud.message('', t('missed'), 2.2); break;
        case 'wrongway': audio.miss(); hud.message('', t('wrongway'), 2.2); break;
        case 'crash': fx.explode(e.p, e.v, e.water); audio.crash(e.water); hud.crash(e.reason); break;
        case 'warn': if (e.text === 'offpad') hud.message('', t('warn.offpad'), 1.2); else { hud.warn(t('warn.back')); audio.warn(); } break;
        case 'finish': onFinish(e); break;
        case 'shot': case 'pop': case 'shotEnd': gunFx(e); break;
        case 'shotMiss': hud.message('', t('gun.miss'), 0.9); break;
        // aerobatic mode: on, off (the rider, the safety net, the ground), and the figures flown
        case 'acro':
          if (e.on) { hud.message('', t('acro.on') + (acroSeen ? '' : '<br>' + t('acro.keys')), acroSeen ? 1.2 : 5); acroSeen = true; audio.click(); }
          else if (e.why === 'net') { hud.message('', t('acro.net'), 2.2); audio.warn(); }
          else if (e.why === 'air') hud.message('', t('acro.air'), 1.6);
          else hud.message('', t('acro.off'), 1.2);
          break;
        case 'trick': hud.chain(e); audio.gate(true, false); input.rumble(0.3, 0.6, 120); break;
        case 'chain': hud.chainEnd(e); break;
        case 'stunt': if (e.no) hud.message('', t('stunt.' + e.no), 1.3); else if (e.go) fx.shake = Math.max(fx.shake, 0.18); break;
      }
    }
    game.events.length = 0;
  }
  // a check-point of a story event may have something to say when it is passed
  const said = (e) => { const c = game.cps[e.index]; if (!c || !c.say) return false; hud.message(c.say.t ? t(c.say.t) : '', t(c.say.s), 5); return true; };
  function onFinish(r) {
    const id = game.ev.id, mine = run, prev = bestOf(id);
    const isBest = !prev || r.time < prev.time;                 // against my own record (game.best is the friend's when a challenge is raced), never a friend's
    $('fstory').textContent = game.ev.story ? t(id + '.end') : '';
    setTimeout(() => run === mine && saveRun(), 7600);          // once the seconds after the line are on tape too
    if (isBest) { save.best[id] = { time: r.time, splits: r.splits, medal: Math.max(r.medal, (save.best[id] || {}).medal || 0), ghost: r.ghost.length < 60000 ? b64(r.ghost) : null, _g: r.ghost }; }
    else save.best[id].medal = Math.max(save.best[id].medal || 0, r.medal);
    try { const c = { ...save, best: Object.fromEntries(Object.entries(save.best).map(([k, v]) => [k, { time: v.time, splits: v.splits, medal: v.medal, ghost: v.ghost }])) }; localStorage.setItem(KEY, JSON.stringify(c)); } catch { /* quota */ }
    $('fname').textContent = evName(game.ev); $('ftime').textContent = fmtTime(r.time);
    $('fmedal').innerHTML = r.medal ? `<i class="medal g${r.medal}" style="width:20px;height:20px"></i> ${t('medal.' + r.medal)}` : t('medal.none');
    $('fbest').innerHTML = isBest ? (prev ? `${t('fin.newBest')}<span class="num">${fmtTime(prev.time)}</span>` : t('fin.firstBest')) : `${t('fin.best')}<span class="num">${fmtTime(prev.time)}</span>`;
    // a challenge: who won, and by how much
    if (racing) { const d = r.time - racing.time, who = racing.name ? esc(racing.name) : t('chal.anon'); $('fchal').innerHTML = Math.abs(d) < 0.005 ? tf('fin.tie', { name: who }) : tf(d < 0 ? 'fin.won' : 'fin.lost', { name: who, d: `<span class="num">${Math.abs(d).toFixed(2)}</span>` }); $('fchal').className = d < 0 ? 'good' : d > 0 ? 'bad' : ''; }
    else $('fchal').textContent = '';
    $('fChal').textContent = t(racing ? 'chal.back' : 'chal.btn'); $('fChal').style.display = game.ev.medals ? '' : 'none';
    const m = game.ev.medals, nextT = r.medal < 3 ? m[2 - r.medal] : null;
    $('fstat').innerHTML = (game.ev.gun ? `${t('fin.shots')}${r.shots} · ${t('fin.crashes')}${r.crashes}` : `${t('fin.crashes')}${r.crashes} · ${t('fin.misses')}${r.misses}`) + (nextT ? ` · ${t('fin.next')}<span class="num">${fmtTime(nextT)}</span>` : '');
    setTimeout(() => { if (mode === 'play' && game.state === 'finished') { $('finish').classList.add('on'); $('touch').classList.remove('on'); } }, 1800);
  }

  // ---------------- replay ----------------
  // The run that was just flown, cut like a film (sim/director.js). Nothing is simulated again:
  // the recorded state is written into the bike frame by frame, and put back when it is over.
  function startReplay(opts = {}) {
    if (rp || rec.duration < 2 || (mode !== 'play' && !opts.library)) return;
    if (opts.video && !fcaps) { alert(t('v.unsupported')); return; }
    rp = { saved: rec.snapshot(), wasPaused: paused, lean, plan: planReplay(rec, game.cps, game.bike.mp.cg), t: rec.t0, hold: false, o: {}, ending: false, sec: -1, library: !!opts.library, meta: opts.meta || runMeta(), film: null, popped: new Set(), flying: [],
      shots: rec.events.filter((e) => e.type === 'shot').map((e) => ({ t: e.t, p: e.p, v: e.v, end: (rec.events.find((x) => x.type === 'shotEnd' && x.id === e.id && x.t >= e.t) || { t: e.t + 4 }).t })) };
    rp.envLive = game.ev.env ? envNow() : null;
    mode = 'replay'; paused = false; if (audio.ctx) audio.ctx.resume();
    ['pause', 'finish', 'help', 'touch'].forEach((m) => $(m).classList.remove('on')); hud.show(false); ghost.root.visible = rival.root.visible = false;
    $('replay').classList.add('on'); $('rfade').classList.add('on');
    requestAnimationFrame(() => requestAnimationFrame(() => $('rfade').classList.remove('on')));      // fade in from black
    if (opts.video) startFilm();
  }
  function stopReplay() {
    if (!rp) return;
    if (rp.film) rp.film.cancel();
    audio.tape = null;
    rec.restore(rp.saved); lean = rp.lean;
    if (rp.envLive) { if (rp.library) envHold = null; else setEnv(rp.envLive); }      // the day as it was when the replay began (a flight from the history puts its own back below)
    const wasPaused = rp.wasPaused, library = rp.library; rp = null; mode = 'play'; camInit = false;
    $('replay').classList.remove('on'); $('rfade').classList.remove('on'); $('replay').classList.remove('hold', 'film');
    if (library) {                                   // a flight from the history: back to the list, and the day as it was set
      save.set.weather = libEnv.weather; applyTime(libEnv.time);
      mode = 'menu'; toMenu(); openHistory(); return;
    }
    hud.show(true);
    if (game.state === 'finished') $('finish').classList.add('on'); else if (wasPaused) setPause(true); else if (touchUI) $('touch').classList.add('on');
  }
  function replaySeek(t) { rp.t = clamp(t, rec.t0, rec.t1 - 0.5); lean = rec.apply(rp.t); }
  // one frame of the replay; returns the time that passed in the recording (less than dt in slow motion)
  function replayStep(dt) {
    const sdt = dt * rp.plan.rate(rp.t), was = rp.t;
    rp.t = Math.min(rp.t + sdt, rec.t1);
    lean = rec.apply(rp.t);
    for (const e of rec.events) {
      if (e.t <= was || e.t > rp.t) continue;
      if (e.type === 'crash') { fx.explode(e.p, e.v, e.water); audio.crash(e.water); }
      else if (e.type === 'gate' || e.type === 'land') { audio.gate(e.perfect, e.last); flash = 0.06; }
      else if (e.type === 'shot' || e.type === 'pop' || e.type === 'shotEnd') gunFx(e);
    }
    // balloons already shot at this moment of the film, and the rounds in the air (their flight is plain ballistics)
    if (rp.envLive) {                                // the hour and the weather of this moment of the film
      let e = game.ev.env; for (const x of rec.events) if (x.type === 'stage' && x.t <= rp.t) e = x.env;
      setEnv(e);
    }
    rp.popped.clear(); for (const e of rec.events) if (e.type === 'pop' && e.t <= rp.t) rp.popped.add(e.k);
    rp.flying.length = 0;
    for (const sh of rp.shots) { const u = rp.t - sh.t; if (u >= 0 && rp.t < sh.end) rp.flying.push({ p: [sh.p[0] + sh.v[0] * u, sh.p[1] + sh.v[1] * u - 0.5 * G * u * u, sh.p[2] + sh.v[2] * u], v: [sh.v[0], sh.v[1] - G * u, sh.v[2]] }); }
    if (rp.t >= rec.t1 && !rp.ending && rp.film && rp.film.step) { rp.ending = true; rp.last = true; }      // the film ends on this very frame
    else if (rp.t >= rec.t1 && !rp.ending) { const me = rp; rp.ending = true; $('rfade').classList.add('on'); setTimeout(() => rp === me && (me.film ? endFilm() : stopReplay()), 650); }
    const sec = Math.floor(rp.t - rec.t0);
    if (sec !== rp.sec) { rp.sec = sec; $('rtime').textContent = fmtTime(sec).replace(/\.\d+$/, ''); }
    $('rprog').style.width = (100 * (rp.t - rec.t0) / Math.max(1, rec.duration)).toFixed(2) + '%';
    return sdt;
  }
  // ---- the replay as a video file ----
  function startFilm() {
    if (!rp || rp.film) return;
    if (!fcaps) { alert(t('v.unsupported')); return; }
    audio.start();
    rp.t = rec.t0; rp.ending = false; rp.hold = false; rp.sec = -1; lean = rec.apply(rp.t);
    $('rfade').classList.remove('on'); $('replay').classList.remove('hold'); $('replay').classList.add('film');
    const m = rp.meta, d = new Date(m.id), z = (n) => String(n).padStart(2, '0');
    const cap = { text: flightTitle(m) + ' · ' + d.toLocaleDateString(lang === 'he' ? 'he-IL' : 'en-GB'), rtl: lang === 'he' };
    $('rrec').innerHTML = t('r.rec');
    if (fcaps.step) {
      // made frame by frame (ui/film.js): count the frames first, slow motion and all
      let n = 0; for (let u = rec.t0; u < rec.t1; u += Math.max(0.05, rp.plan.rate(u)) / FPS) n++;
      rp.film = new StepFilm(canvas, cap, fcaps.step, n / FPS);
      audio.tape = []; audio.tapeT = 0; audio.streak = 0;
    } else rp.film = new LiveFilm(canvas, cap, fcaps.live, audio.tap());
    rp.name = `foehn-${m.ev}-${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}.${rp.film.ext}`;
  }
  async function endFilm() {
    const me = rp, film = rp.film, name = rp.name, tape = audio.tape; audio.tape = null;
    rp.wrap = true; rp.last = false; $('rrec').innerHTML = t('r.wrap'); $('rfade').classList.add('on');
    let blob = null;
    try { blob = film.step ? await film.finish(await renderSound(tape, film.time)) : await film.finish(); } catch (e) { console.error(e); if (rp === me) alert(t('v.failed')); }
    if (rp !== me) return;                           // cancelled while the file was being closed
    rp.film = null; stopReplay();
    if (blob && blob.size) showFilm(blob, name);
  }
  let filmUrl = null;
  function showFilm(blob, name) {
    if (filmUrl) URL.revokeObjectURL(filmUrl);
    filmUrl = URL.createObjectURL(blob);
    const a = $('vSave'); a.href = filmUrl; a.download = name;
    $('vNote').textContent = `${name} · ${(blob.size / 1048576).toFixed(1)} MB`;
    const file = new File([blob], name, { type: blob.type }), can = !!(navigator.canShare && navigator.canShare({ files: [file] }));
    $('vShare').style.display = can ? '' : 'none';
    $('vShare').onclick = () => navigator.share({ files: [file], title: 'FÖHN', text: t('share.text') }).catch(() => {});
    $('vid').classList.add('on');
    a.click();                                        // straight into the downloads folder; the button is there to do it again
  }
  $('vClose').onclick = () => { $('vid').classList.remove('on'); if (filmUrl) { URL.revokeObjectURL(filmUrl); filmUrl = null; } };

  // ---- challenge a friend: my record for an event as a link ----
  // The link is made when the box opens and again whenever the name changes, so that the share
  // button fires inside the tap that pressed it (a phone will not share otherwise).
  let chalEv = null, chalLink = null, chalMaking = null;
  const shareLabel = () => t(navigator.share ? 'chal.share' : 'chal.copy');
  function openChallenge(ev) {
    const b = bestOf(ev.id); if (!b) return;
    chalEv = ev; chalLink = null;
    $('chalName').value = save.set.name || ''; $('chalName').placeholder = t('chal.name');
    $('chalIntro').innerHTML = `${t('chal.intro')}<b>${evName(ev)}</b> · <span class="num">${fmtTime(b.time)}</span>`;
    $('chalNote').textContent = ''; $('chalShare').textContent = shareLabel();
    $('chal').classList.add('on'); makeLink();
  }
  async function makeLink() {
    const b = bestOf(chalEv.id), rec = { ev: chalEv.id, time: b.time, splits: b.splits, name: cleanName($('chalName').value), ghost: b.ghost };
    const job = encodeChallenge(rec); chalMaking = job;
    let payload = null; try { payload = await job; } catch (e) { console.warn('challenge link', e); }
    if (chalMaking !== job) return;                    // the name changed meanwhile: a newer link is on its way
    chalMaking = null; if (!payload) return;
    const u = new URL(location.href); u.search = ''; u.searchParams.set('lang', lang); u.hash = challengeHash(payload);
    chalLink = { url: u.href, rec };
    $('chalNote').textContent = (rec.ghost ? '' : t('chal.noGhost') + ' · ') + t('chal.len') + payload.length.toLocaleString() + t('chal.chars');
  }
  $('chalName').oninput = () => { save.set.name = cleanName($('chalName').value); persist(); makeLink(); };
  $('chalName').onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); $('chalShare').click(); } else if (e.key === 'Escape') $('chalClose').click(); };
  $('chalShare').onclick = async () => {
    if (!chalLink && chalMaking) { try { await chalMaking; } catch { /* reported above */ } }
    if (!chalLink) return;
    const { url, rec } = chalLink, text = tf(rec.name ? 'chal.text' : 'chal.textAnon', { name: rec.name, ev: evName(chalEv), time: fmtTime(rec.time) });
    if (navigator.share) { try { await navigator.share({ title: 'FÖHN', text, url }); return; } catch (e) { if (e.name === 'AbortError') return; } }
    try { await navigator.clipboard.writeText(url); } catch { prompt('', url); return; }
    const b = $('chalShare'); b.textContent = t('chal.copied'); setTimeout(() => (b.textContent = shareLabel()), 1800);
  };
  $('chalClose').onclick = () => { $('chal').classList.remove('on'); $('chalName').blur(); };
  $('fChal').onclick = () => openChallenge(game.ev);

  // ---- the history of flights ----
  // Every run of ten seconds or more is kept in this browser (ui/history.js), finished or not.
  let run = 0, runN = 0, libEnv = null;      // the id (start time) of the run being flown, and how much of it is saved
  const runMeta = () => {
    const r = (rp ? rp.saved.state : game.state) === 'finished' ? game.result : null;
    return { id: run || Date.now(), ev: game.ev.id, done: !!r, time: r ? r.time : null, medal: r ? r.medal : 0, crashes: game.crashes, misses: game.misses, dur: rec.duration, wx: save.set.weather, tod: save.set.time, wind: save.set.wind, score: Math.round(game.score) };
  };
  function saveRun() {
    const cnt = rec.n - rec.base;
    if (!run || cnt === runN || rec.duration < 10) return;
    runN = cnt;
    flights.put(runMeta(), rec.dump()).catch((e) => console.warn('flight not saved', e));
  }
  const flightTitle = (m) => { const ev = eventById(m.ev); return (ev ? evName(ev) : m.ev) + (m.done && m.time != null ? ' · ' + fmtTime(m.time) : ''); };
  async function openHistory() {
    const el = $('hlist'); $('hist').classList.add('on');
    let list = [];
    try { list = await flights.list(); } catch { /* no storage here */ }
    if (!list.length) { el.innerHTML = `<p style="opacity:.75">${t('hi.empty')}</p>`; return; }
    el.innerHTML = '';
    for (const m of list) {
      const row = document.createElement('div'); row.className = 'hrow';
      const when = new Date(m.id).toLocaleString(lang === 'he' ? 'he-IL' : 'en-GB', { dateStyle: 'short', timeStyle: 'short' });
      const medal = m.medal ? ` <i class="medal g${m.medal}"></i>` : '', mm = Math.floor(m.dur / 60), ss = String(Math.floor(m.dur % 60)).padStart(2, '0');
      row.innerHTML = `<div><b>${flightTitle(m)}</b>${medal}${m.done || m.ev === 'free' ? '' : ` <span class="und">${t('hi.undone')}</span>`}<br><small><span class="num">${when}</span> · <span class="num">${mm}:${ss}</span> · ${t('wx.' + m.wx)} · ${t('set.wind')}${t('wind.' + m.wind)}</small></div>`
        + `<div class="hb"><button class="b" data-a="w">${t('hi.watch')}</button><button class="b" data-a="v">${t('hi.film')}</button><button class="b" data-a="d" aria-label="delete">✕</button></div>`;
      row.querySelector('[data-a=w]').onclick = () => watchFlight(m, false);
      row.querySelector('[data-a=v]').onclick = () => watchFlight(m, true);
      row.querySelector('[data-a=d]').onclick = async () => { if (!confirm(t('hi.delq'))) return; await flights.del(m.id).catch(() => {}); openHistory(); };
      el.appendChild(row);
    }
  }
  async function watchFlight(m, video) {
    if (rp || mode !== 'menu') return;
    if (video && !fcaps) { alert(t('v.unsupported')); return; }
    audio.start();
    let d = null; try { d = await flights.get(m.id); } catch { /* gone */ }
    if (!d || !eventById(m.ev) || rp || mode !== 'menu') return;
    run = 0;
    game.load(m.ev, null); game.events.length = 0; auto = null; gates.setEvent(game.build); targets.setEvent(game);
    if (!rec.load(d)) { toMenu(); return; }
    libEnv = { weather: save.set.weather, time: save.set.time };            // the film gets the weather and the hour it was flown in
    if (m.wx !== save.set.weather || m.tod !== save.set.time) { save.set.weather = WEATHER[m.wx] ? m.wx : 'clear'; applyTime(TIMES[m.tod] ? m.tod : save.set.time); }
    ['menu', 'hist'].forEach((x) => $(x).classList.remove('on'));
    startReplay({ library: true, video, meta: m });
  }

  function replayCamera() {
    const b = game.bike, o = rp.o; o.on = false;
    rp.plan.shotAt(rp.t).cam(rp.t, o);
    camera.position.set(o.p[0], o.p[1], o.p[2]); camera.up.set(o.up[0], o.up[1], o.up[2]); camera.lookAt(o.l[0], o.l[1], o.l[2]);
    // a camera bolted to the bike shakes with it; one on the ground shakes when the bike thunders past
    const d = Math.hypot(o.p[0] - b.p[0], o.p[1] - b.p[1], o.p[2] - b.p[2]), alive = game.state !== 'crashed';
    const shake = fx.shake * 0.5 + (!alive ? 0 : o.on ? b.abOut * 0.03 + Math.max(0, len(b.v) - 80) * 0.0004 : Math.min(0.1, b.thrust / 14000 * 60 / (d * d + 60) * 0.12));
    if (shake > 0.001) { camera.position.x += (Math.random() - 0.5) * shake; camera.position.y += (Math.random() - 0.5) * shake; camera.position.z += (Math.random() - 0.5) * shake; }
    fov = o.fov; camera.fov = fov; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  }

  // ---------------- between two steps of the physics ----------------
  // The physics goes in steps of 1/120 s and the screen in its own time. Drawn as it is, the bike at 450 km/h
  // stands still for one frame and jumps two metres in the next. So every frame is drawn at its own moment
  // between the last two steps, and the true state is put back when the frame is done.
  const pose = { p: [0, 0, 0], q: [1, 0, 0, 0], v: [0, 0, 0] }, real = { p: null, q: null, v: null, on: false };
  function poseIn() { const b = game.bike; if (real.on || rp) return; poseBetween(game.sim, pose); real.p = b.p; real.q = b.q; real.v = b.v; b.p = pose.p; b.q = pose.q; b.v = pose.v; real.on = true; }
  function poseOut() { if (!real.on) return; const b = game.bike; if (b.p === pose.p) b.p = real.p; if (b.q === pose.q) b.q = real.q; if (b.v === pose.v) b.v = real.v; real.on = false; }
  // how hard the ground is rushing by underneath, 0..1
  const rushOf = (b) => clamp((len(b.v) - 30) / 60, 0, 1) * clamp(1 - b.agl / 14, 0, 1) ** 1.5;
  let passTree = -1, passT = 0;
  function nearBy(b, dt) {
    passT -= dt; const V = len(b.v), g = Math.hypot(b.acc[0], b.acc[1] + G, b.acc[2]) / G;
    if (V > 28 && passT <= 0 && mode === 'play') {
      const n = treeBeside(b.p, 7);
      if (n && n[3] !== passTree) { const f = qrot(b.q, [1, 0, 0]), dx = n[1] - b.p[0], dz = n[2] - b.p[2]; if (dx * f[0] + dz * f[2] < V * 0.04) { passTree = n[3]; passT = 0.07; audio.whoosh(Math.sign(-dx * f[2] + dz * f[0]), clamp((1.1 - n[0] / 7) * V / 80, 0.1, 1)); } }
    }
    if (mode === 'play') input.rumble(b.abOut * 0.35 + clamp((g - 2) * 0.22, 0, 0.5) + fx.shake, 0.10 * b.abOut + 0.4 * rushOf(b));
  }

  // ---------------- cameras ----------------
  const rig = new ChaseRig(), trem = [0, 0, 0]; let tremT = 0;
  const tmpV = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), tmpV2 = new THREE.Vector2();
  camera.worldToScreen = (x, y, z) => { tmpV.set(x, y, z).applyMatrix4(camera.matrixWorldInverse); const behind = tmpV.z > 0; tmpV.applyMatrix4(camera.projectionMatrix); return { x: tmpV.x, y: tmpV.y, behind }; };
  function updateCamera(dt) {
    if (rp) return replayCamera();
    const b = game.bike, V = len(b.v), [yaw] = yprOf(b.q);
    const fw = qrot(b.q, [1, 0, 0]), up = qrot(b.q, [0, 1, 0]);
    // direction of travel, blending from heading (hover) to velocity (flight)
    const k = clamp((V - 6) / 20, 0, 1), fh = [Math.cos(yaw), 0, -Math.sin(yaw)];
    let dir = [lerp(fh[0], b.v[0] / (V || 1), k), lerp(0, b.v[1] / (V || 1), k) * 0.6, lerp(fh[2], b.v[2] / (V || 1), k)];
    const dl = Math.hypot(dir[0], dir[1], dir[2]) || 1; dir = dir.map((v) => v / dl);
    // the camera feels the after-burner, the speed, and the ground rushing by close underneath
    const rush = rushOf(b), gl = Math.hypot(b.acc[0], b.acc[1] + G, b.acc[2]) / G;
    const shake = fx.shake * 0.55 + b.abOut * 0.026 + Math.max(0, V - 70) * 0.0004 + rush * 0.034 + clamp(gl - 2.2, 0, 2) * 0.014;
    let targetFov = rig.fov(V, b.abOut, rush);
    model.inside(camMode === 'cockpit');
    if (camMode === 'free') { /* placed by hand (debug, screenshots) */ } else if (camMode === 'cockpit') {
      const p = b.toWorld([0.13, 1.43, 0]);
      camera.position.set(p[0], p[1], p[2]);
      tmpQ.set(b.q[1], b.q[2], b.q[3], b.q[0]);
      camera.quaternion.copy(tmpQ).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0, -Math.PI / 2, 0))).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.10, -lean * 0.25, 0)));
      targetFov += 12;
    } else if (camMode === 'cine') {
      cine.t -= dt;
      const d = cine.p.distanceTo(tmpV.set(b.p[0], b.p[1], b.p[2]));
      if (cine.t <= 0 || d > 560 || !camInit) {
        // a new vantage point ahead of the bike, beside its path, low over the ground
        // (never further ahead than the bike can be followed from: at 450 km/h a point 3 s ahead was already out of range, and the view jumped every frame)
        const side = Math.random() < 0.5 ? -1 : 1, ahead = Math.min(2.2 + Math.random() * 1.5, 300 / Math.max(V, 1)), und = T.under !== null;      // (in the tunnel: close to its middle, under its roof)
        const off = und ? 1 + Math.random() * 4 : 14 + Math.random() * 40, on = und ? 0 : 40;
        const x = b.p[0] + b.v[0] * ahead + fw[2] * side * off + fh[0] * on, z = b.p[2] + b.v[2] * ahead - fw[0] * side * off + fh[2] * on;
        const y = und ? T.under + 1.5 + Math.random() * 4 : Math.max(surfaceAt(x, z) + 2.5 + Math.random() * 10, b.p[1] + b.v[1] * ahead - 12 + Math.random() * 16);
        cine.p.set(x, y, z); cine.t = 5 + Math.random() * 3;
        if (hitCastle([x, y, z], 2) || hitTunnel([x, y, z], 1)) cine.t = 0;                 // inside a wall: pick again next frame
        if (!camInit) camLook.copy(tmpV); camInit = true;
      }
      camera.position.copy(cine.p); camLook.lerp(tmpV, 1 - Math.exp(-dt * 9)); camera.up.set(0, 1, 0); camera.lookAt(camLook);
      targetFov = clamp(2200 / (d + 30), 16, 55);
    } else {
      const h = camMode === 'close' ? 0.95 : 1.5;
      // Aerobatic mode. The camera stays behind the bike on its true line of flight, over the top of
      // a loop as well, and its own "up" is carried along that line: so a loop turns the world over,
      // and a roll does not (the bike rolls in front of a steady horizon). The horizon is then eased
      // level again, the right way up or, when the bike has been on its back for a moment, upside down.
      const fc = game.sim.fcs;
      acroCam += ((fc.acro ? 1 : 0) - acroCam) * Math.min(1, dt * (fc.acro ? 6 : 2.5));
      if (!fc.acro && acroCam < 0.003) { acroCam = 0; camUp.set(0, 1, 0); camInvT = 0; camInv = false; }
      let ox = 0, oy = h, oz = 0;
      if (acroCam > 0) {
        const dA = [lerp(fw[0], b.v[0] / (V || 1), k), lerp(fw[1], b.v[1] / (V || 1), k), lerp(fw[2], b.v[2] / (V || 1), k)];
        dir = [lerp(dir[0], dA[0], acroCam), lerp(dir[1], dA[1], acroCam), lerp(dir[2], dA[2], acroCam)];
        const l = Math.hypot(dir[0], dir[1], dir[2]) || 1; dir = dir.map((v) => v / l);
        const D = tmpV.set(dir[0], dir[1], dir[2]);
        camUp.addScaledVector(D, -camUp.dot(D));
        if (camUp.lengthSq() < 1e-4) camUp.set(up[0], up[1], up[2]).addScaledVector(D, -(up[0] * dir[0] + up[1] * dir[1] + up[2] * dir[2]));
        camUp.normalize();
        // level horizon: world up, seen square to the line of flight (it means nothing when flying straight up or down)
        const hx = -dir[1] * dir[0], hy = 1 - dir[1] * dir[1], hz = -dir[1] * dir[2], hl = Math.hypot(hx, hy, hz);
        if (hl > 0.25) {
          const s = (up[0] * hx + up[1] * hy + up[2] * hz) / hl;
          camInvT = clamp(camInvT + (s < -0.35 ? dt : s > 0.35 ? -dt : 0), 0, 0.5);
          if (camInvT >= 0.5) camInv = true; else if (camInvT <= 0) camInv = false;
          const g = (camInv ? -1 : 1) / hl, tx = hx * g, ty = hy * g, tz = hz * g;
          const c = camUp.x * tx + camUp.y * ty + camUp.z * tz;
          const sn = dir[0] * (camUp.y * tz - camUp.z * ty) + dir[1] * (camUp.z * tx - camUp.x * tz) + dir[2] * (camUp.x * ty - camUp.y * tx);
          let ang = Math.atan2(sn, c);
          if (Math.abs(ang) > 2.9) ang = Math.abs(ang) * (b.w[0] < 0 ? -1 : 1);          // right over: turn the way the bike rolls
          const st = clamp(ang, -2.4 * dt, 2.4 * dt) * clamp((hl - 0.25) / 0.35, 0, 1), cs = Math.cos(st), sj = Math.sin(st);
          camUp.set(camUp.x * cs + (dir[1] * camUp.z - dir[2] * camUp.y) * sj, camUp.y * cs + (dir[2] * camUp.x - dir[0] * camUp.z) * sj, camUp.z * cs + (dir[0] * camUp.y - dir[1] * camUp.x) * sj).normalize();
        }
        ox = camUp.x * h * acroCam; oy = lerp(h, camUp.y * h, acroCam); oz = camUp.z * h * acroCam;
      }
      // (js/sim/chase.js: where the camera hangs behind the bike)
      const jump = Math.hypot(b.p[0] - camBike[0], b.p[1] - camBike[1], b.p[2] - camBike[2]) > 20 + V * 0.2; camBike[0] = b.p[0]; camBike[1] = b.p[1]; camBike[2] = b.p[2];
      if (!camInit || jump) { rig.reset(); camInit = true; }                       // (a start, or back from a crash: no swing across the valley)
      const roll = fc.stunt ? 0 : yprOf(b.q)[2], R = rig.update(dt, b, dir, roll, camMode === 'close', 1 - 0.6 * acroCam);
      camPos.set(b.p[0] + R.off[0] + ox, b.p[1] + R.off[1] + oy, b.p[2] + R.off[2] + oz);
      camPos.y = Math.max(camPos.y, surfaceAt(camPos.x, camPos.z) + 0.9);
      if (nearCastle(b.p) || T.under !== null || (T.hole && Math.hypot(b.p[0] - T.hole.x, b.p[2] - T.hole.z) < 40)) {
        // between walls: never let masonry come between the camera and the bike
        const ax = b.p[0], ay = b.p[1] + 0.9, az = b.p[2];
        for (let k = 1; k <= 12; k++) {
          const u = k / 12;
          const cq = [ax + (camPos.x - ax) * u, ay + (camPos.y - ay) * u, az + (camPos.z - az) * u];
          if (hitCastle(cq, 0.45) || hitTunnel(cq, 0.45)) { const f = Math.max(0.12, (k - 1) / 12); camPos.set(ax + (camPos.x - ax) * f, ay + (camPos.y - ay) * f, az + (camPos.z - az) * f); break; }
        }
      }
      camera.position.copy(camPos);
      // with the mouse the eye goes a little to where the hand points; a stunt is watched from further back
      { const q = 1 - Math.exp(-dt * 7), w = aim.on && !aim.acro ? aim.dir() : null, k = w ? 0.34 : 0; for (let i = 0; i < 3; i++) lookA[i] += ((w ? clamp(w[i] - dir[i], -0.6, 0.6) * k : 0) - lookA[i]) * q; }
      stuntCam += ((game.sim.fcs.stunt || b.poseK > 0.3 ? 1 : 0) - stuntCam) * (1 - Math.exp(-dt * 4));
      if (stuntCam > 0.01) camera.position.set(camPos.x - R.look[0] * 1.7 * stuntCam, camPos.y - R.look[1] * 1.7 * stuntCam + 0.35 * stuntCam, camPos.z - R.look[2] * 1.7 * stuntCam);
      R.look[0] += lookA[0]; R.look[1] += lookA[1]; R.look[2] += lookA[2];
      camLook.set(b.p[0] + R.look[0] * 11 + ox / h, b.p[1] + R.look[1] * 11 + oy / h, b.p[2] + R.look[2] * 11 + oz / h);
      // bank a little with the bike
      camera.up.set(Math.sin(R.roll) * fh[2] * -1, Math.cos(R.roll), Math.sin(R.roll) * fh[0]).normalize();
      if (acroCam > 0) camera.up.lerp(camUp, acroCam).normalize();
      camera.lookAt(camLook);
    }
    if (shake > 0.001 && camMode !== 'free' && camMode !== 'cine') {
      tremT += dt; tremble(tremT, shake, trem); camera.position.x += trem[0]; camera.position.y += trem[1]; camera.position.z += trem[2];
      camera.rotateZ(trem[0] * 0.10); camera.rotateX(trem[1] * 0.05);
    }
    if (camMode !== 'free') fov += (targetFov - fov) * (1 - Math.exp(-dt * (targetFov > fov ? 4.5 : 2.2)));      // (the push comes at once, and lets go slowly)
    camera.fov = fov; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  }

  // ---------------- frame ----------------
  resize();
  let last = performance.now(), fpsAcc = 0, fpsN = 0;
  const shA = new THREE.Vector3(), shB = new THREE.Vector3(), shC = new THREE.Vector3();
  const hideInRefl = [grass.mesh, model.root, ghost.root, rival.root, fx.soft.pts, fx.fire.pts, gates.group, gates.beam, ...weather.objects];
  function frame(now) {
    requestAnimationFrame(frame);
    let dt = Math.min(0.05, (now - last) / 1000); last = now;
    // keys
    for (const k of input.pressed) {
      if (k === 'KeyM') setMute(!audio.muted);
      if (k === 'KeyU' && !(rp && rp.film)) { const on = document.body.classList.toggle('clean'), tip = $('cleanTip'); tip.textContent = t(on ? 'clean.on' : 'clean.off'); tip.classList.remove('on'); void tip.offsetWidth; tip.classList.add('on'); }
      if (mode === 'replay') {
        if (k === 'Escape' || ((k === 'Enter' || k === 'KeyV' || k === 'PadA') && !rp.film)) stopReplay();
        else if (rp.film) { /* nothing else while the film is being recorded */ }
        else if (k === 'KeyS') startFilm();
        else if (k === 'Space' || k === 'KeyP') { rp.hold = !rp.hold; $('replay').classList.toggle('hold', rp.hold); }
        else if (k === 'ArrowRight') replaySeek(rp.t + 5);
        else if (k === 'ArrowLeft') replaySeek(rp.t - 5);
        else if (k === 'KeyC') { const sh = rp.plan.shotAt(rp.t); if (sh.b < rec.t1 - 0.6) replaySeek(sh.b + 0.01); }
      } else if (mode === 'play') {
        if (brief) { if (k === 'Enter' || k === 'Space' || k === 'Escape' || k === 'PadA') $(gate === 'inv' ? 'invGo' : 'briefGo').click(); continue; }
        if (k === 'KeyV' && (paused || game.state === 'finished')) { startReplay(); continue; }
        if (k === 'Escape' && performance.now() - escT < 400) continue;             // (the same press that has just freed the mouse and stopped the game)
        if (k === 'Escape' || k === 'KeyP') { if ($('help').classList.contains('on')) $('help').classList.remove('on'); else setPause(!paused); }
        if (k === 'KeyR') startEvent(game.ev.id);
        if (k === 'KeyQ' && !paused) game.toggleAcro();
        if (k === 'KeyE' && !paused) trickStart();
        if (PAD_FLIP[k] && !paused) game.stunts.flip(PAD_FLIP[k]);
        if (k === 'KeyC') { camMode = CAMS[(CAMS.indexOf(camMode) + 1) % CAMS.length]; camInit = false; }
        if (k === 'KeyH') $('help').classList.toggle('on');
        if ((k === 'Enter' || k === 'PadA') && game.state === 'finished') startEvent(game.ev.id);
      }
    }
    input.pressed.length = 0;
    if (input.mouse.locked && !mouseWanted()) input.freeMouse();
    const stepping = rp && rp.film && rp.film.step && !rp.wrap;     // a film is being made: every frame is 1/60 s of it, however long it took
    if (stepping) { dt = 1 / FPS; audio.tapeT = rp.film.time; }
    if (!paused && !brief && !(rp && rp.hold) && !(stepping && rp.film.full)) {
      const realDt = dt;
      let ctl = lastCtl;
      if (rp) dt = replayStep(realDt);
      else {
        ctl = auto ? auto.update() : hands(dt);      // (aerobatics: the key as it is, its notches are tuned to that)
        lastCtl = ctl;
        game.update(dt, ctl);
        onEvents();
        poseIn();                                       // from here to the end of the frame the bike is where this frame falls between two steps
        if (mode === 'play') rec.push(dt, lean);
        lean += ((ctl.turn || 0) - lean) * Math.min(1, dt * 5);
      }
      time += dt; U.uTime.value = time;
      const b = game.bike, alive = game.state !== 'crashed';
      syncUnder(b.p);                                   // (a replay writes the bike's place without the game's rules running)
      model.root.visible = alive; model.update(b, time, lean, dt);
      // the ghosts: the record being raced (a friend's from a challenge link, else my own best), and my own best beside a friend's
      const fly = mode === 'play' && game.state === 'fly', gp = fly ? game.ghostAt(game.total) : null;
      const own = racing ? (fly && myBest && myBest.ghost ? game.ghostAt(game.total, myBest.ghost) : null) : gp;
      rival.root.visible = !!(racing && gp); if (racing && gp) rival.setPose(gp);
      ghost.root.visible = !!own; if (own) ghost.setPose(own);
      fx.update(dt, b, game.sim.windW, alive);
      if (T.under === null) fauna.update(dt, b.p, alive ? b.v : ZERO3);      // (nobody grazing above hears a bike in the tunnel)
      lifeOpt.gun = !!game.ev.gun; life.update(dt, camera, lifeOpt);
      water.wash.set(fx.washPos[0], fx.washPos[1], 6, fx.washStrength);
      targets.update(time, rp ? (k) => !rp.popped.has(k) : (k) => !game.cps0[k].popped, rp || game.state === 'finished' ? null : game.nextCp, rp ? rp.flying : game.gun.shots);
      gates.update(game, time); gates.matDisc.visible = !rp; if (rp || deep > 0.02) gates.beam.visible = false;      // the beacon and the glass of the next ring are for the rider, not for the film
      castleOpt.bike = alive ? b.p : null; castleOpt.quiet = !!game.ev.gun || mode === 'menu'; castle.update(time, game.sim.windW, camera.position, renderer.getDrawingBufferSize(tmpV2).y, camera.fov, dt, castleOpt);
      if (!rp && alive) nearBy(b, dt);
      audio.near(alive ? rushOf(b) : 0, Math.hypot(b.acc[0], b.acc[1] + G, b.acc[2]) / G, b.airspeed, alive && mode !== 'menu');
      audio.engine(b, alive && mode !== 'menu', camera.position.distanceTo(model.root.position), rp ? !!rp.o.on : camMode === 'cockpit');
      if (mode === 'play') {
        if (b.abLock && Math.floor(time * 4) % 2 === 0 && ctl.boost) hud.warn(t('warn.heat'));
        else if (b.stall > 0.6 && b.airspeed > 30) hud.warn(t('warn.stall'));
        else if (b.fuel < 8 && Math.floor(time * 2) % 2 === 0) hud.warn(t('warn.fuel'));
      }
      updateCamera(dt);
      dt = realDt;
      tunnel.update(camera, b, qrot(b.q, [1, 0, 0]));
      deep = tunnel.depth([camera.position.x, camera.position.y, camera.position.z]);
      const roof = Math.max(deep, indoor([camera.position.x, camera.position.y, camera.position.z])), wNow = game.sim.windW;
      weather.update(dt, camera, wNow, roof, renderer.getDrawingBufferSize(tmpV2).y);
      audio.weather(save.set.weather === 'rain' ? 1 - 0.7 * roof : 0, Math.hypot(wNow[0], wNow[1], wNow[2]) * (1 - 0.6 * roof), mode !== 'menu');
    }
    // ---- render ----
    const b = game.bike;
    const und = T.under; T.under = null;              // what grows and grazes is placed on the real ground, wherever the bike is
    updateTerrain(camera); updateForest(camera, qual.forest); herds.update(camera, 1500 * qual.forest); flora.update(camera, qual.forest); swiss.update(camera, qual.forest);
    grass.update(camera, deep > 0 ? 0 : qual.grass, camera.position.y - groundAt(camera.position.x, camera.position.z), game.sim.windW, fx.press);
    T.under = und;
    sky.position.copy(camera.position); sky.updateMatrix();
    // shadow frustum follows the bike
    const film = !!rp || camMode === 'cine', s = sunInfo.sun;
    // (ahead of the bike, where the eye is, and moved by whole texels of the map: the edges of the shadows stand still)
    const ah = und !== null ? 0 : qual.area * 0.5, cd = camera.getWorldDirection(tmpV), cl = Math.hypot(cd.x, cd.z) || 1, tx = 2 * qual.area / qual.shadow;
    const sx = b.p[0] + cd.x / cl * ah, sz = b.p[2] + cd.z / cl * ah, e1 = shA.set(-s[2], 0, s[0]).normalize(), e2 = shB.set(s[0], s[1], s[2]).cross(e1);
    const cx = shC.set(sx, b.p[1], sz), q1 = cx.dot(e1), q2 = cx.dot(e2); cx.addScaledVector(e1, Math.round(q1 / tx) * tx - q1).addScaledVector(e2, Math.round(q2 / tx) * tx - q2);
    sun.target.position.copy(cx); sun.position.set(cx.x + s[0] * 450, cx.y + s[1] * 450, cx.z + s[2] * 450); sun.target.updateMatrixWorld();
    // no daylight under the earth: what lights the bike there is the lamp of the tunnel (render/tunnel.js)
    const dk = tunnel.depth(b.p);
    sun.intensity = s[1] > 0.02 ? Math.PI * (1 - dk) : 0; hemi.intensity = Math.PI * 0.75 * (1 - 0.94 * dk); scene.environmentIntensity = 0.55 * (1 - 0.9 * dk);
    if (qual.refl) renderReflection(renderer, scene, camera, hideInRefl, (v, w, h) => { updateTerrain(v, 2.5); clouds.render(v, w, h, true); });
    else water.lakes[0].material.uniforms.uHasRefl.value = 0;
    updateTerrain(camera);
    if (deep < 0.98) clouds.render(camera, post.w, post.h); else clouds.off();
    renderer.setRenderTarget(post.main); renderer.clear(); renderer.render(scene, camera);
    if (sun.shadow.map) { U.uShadowMap.value = sun.shadow.map.texture; U.uShadowMat.value.copy(sun.shadow.matrix); U.uShadowOn.value = 1; }
    flash = Math.max(0, flash - dt * 0.5);
    // the hot air of the main nozzle, five metres of it
    const jr = game.state !== 'crashed' ? clamp(b.R / 6000, 0, 1) * 0.55 + b.abOut * 0.6 : 0, jd = REAR.cant + b.rp, jl = 3.5 + 4 * b.abOut;
    const jet = { a: b.toWorld([REAR.p[0] - 0.15, REAR.p[1], 0]), b: b.toWorld([REAR.p[0] - jl * Math.cos(jd), REAR.p[1] - jl * Math.sin(jd), 0]), w: 0.75, s: Math.min(1, jr) };
    // (the shutter is open for a fixed time, 1/120 s, whatever the frame rate: a slow machine does not smear more)
    post.finish(camera, s, { jet, blur: (film ? 0.3 : 0.5) * clamp((1 / 60) / Math.max(dt, 1e-3), 0.2, 2.5), speed: clamp((b.airspeed - 35) / 80, 0, 1) * (film ? 0 : 1) + b.abOut * (film ? 0 : 0.3), time, exposure: lerp(exposure, 1.15, deep), flash: Math.min(0.6, flash + Math.max(0, fx.flashT - 0.42) * 6), rays: rays * (1 - deep) });
    if (rp && rp.film && !rp.wrap && !(stepping && rp.film.full)) { rp.film.grab(Math.max(1 - (rp.t - rec.t0) / 0.5, 1 - (rec.t1 - rp.t) / 0.6, 0)); if (rp.last) endFilm(); }
    if (!paused && !rp) { hud.update(dt, game, camera, viewW, viewH); hud.mouse(aim, input.mouse.locked, game, camera, viewW, viewH, trick, save.set.mouse > 0 && !touchUI && mode === 'play'); }
    poseOut();
    // adaptive resolution
    fpsAcc += dt; fpsN++;
    if (fpsAcc > 1.5) {
      const fps = fpsN / fpsAcc; game.fps = fps; fpsAcc = 0; fpsN = 0;
      if (!Q.has('fixed')) {
        if (!document.hidden && scaler.step(fps, 1.5)) { dynScale = scaler.k; resize(); }
      }
    }
  }

  // ---------------- ?tune: the numbers of the ride, as sliders ----------------
  if (Q.has('tune')) {
    const TKEY = 'foehn-opus.feel';
    try { Object.assign(FEEL, JSON.parse(localStorage.getItem(TKEY)) || {}); } catch { /* nothing saved */ }
    const rows = [['ease', 'ריכוך המקש (שנ\')', 0, 0.4, 0.01], ['stick', 'עיכוב המוט (שנ\')', 0.02, 0.2, 0.01], ['rollRate', 'קצב גלגול', 1.5, 6, 0.1], ['rollAcc', 'תאוצת גלגול', 5, 30, 1], ['yawRate', 'קצב סבסוב', 1, 3.5, 0.1], ['yawAcc', 'תאוצת סבסוב', 2, 14, 0.5],
      ['bank', 'הטיה מרבית (רדיאן)', 1.0, 1.33, 0.01], ['kick', 'בעיטת צד (מ/שנ²)', 0, 20, 1], ['strafe', 'הזזה בריחוף (מ/שנ\')', 5, 14, 1], ['gust', 'בלימת משבים', 0, 1, 0.05], ['hairpin', 'פניית סיכה אוטומטית', 0, 1, 1], ['recoil', 'רתע הירייה (מ/שנ\')', 0, 4, 0.1], ['muzzle', 'מהירות הכדור (מ/שנ\')', 120, 600, 10],
      ['acroRoll', 'אירובטי: קצב גלגול', 2, 7, 0.1], ['acroPitch', 'אירובטי: קצב עלרוד', 0.8, 3, 0.1], ['acroYaw', 'אירובטי: הגה', 0.3, 2, 0.1], ['detent', 'אירובטי: מגרעת (מעלות)', 0, 15, 1], ['net', 'אירובטי: רשת ביטחון', 0, 1, 1], ['dive', 'צלילה: הגה גובה (0 = רק מכבה הרמה)', 0, 1, 0.05]];
    const el = document.createElement('div'); el.id = 'tune'; el.className = 'panel'; document.body.appendChild(el);
    const draw = () => {
      el.innerHTML = '<b>תחושת הרכיבה</b>' + rows.map(([k, name, a, b, st]) => `<label><span>${name}</span><span class="num" id="tv_${k}">${FEEL[k]}</span></label><input type="range" data-k="${k}" min="${a}" max="${b}" step="${st}" value="${FEEL[k]}">`).join('') + '<div class="rowbtn"><button class="b" id="tReset">איפוס</button><button class="b" id="tCopy">העתקה</button></div>';
      for (const i of el.querySelectorAll('input')) i.oninput = () => { FEEL[i.dataset.k] = +i.value; $('tv_' + i.dataset.k).textContent = i.value; try { localStorage.setItem(TKEY, JSON.stringify(FEEL)); } catch { /* private mode */ } };
      $('tReset').onclick = () => { Object.assign(FEEL, FEEL_DEFAULT); try { localStorage.removeItem(TKEY); } catch { /* private mode */ } draw(); };
      $('tCopy').onclick = async () => { const s = JSON.stringify(FEEL); try { await navigator.clipboard.writeText(s); $('tCopy').textContent = 'הועתק'; } catch { prompt('', s); } };
    };
    draw();
    el.addEventListener('pointerup', () => document.activeElement && document.activeElement.blur());   // or the arrow keys would move the slider instead of the bike
  }

  // ---------------- go ----------------
  await load(0.9, t('load.engines'));
  // a challenge link? (anything that is not one of ours is refused quietly, and the menu opens as usual)
  let badLink = null;
  const payload = challengeFromHash(location.hash);
  if (payload) { chal = await decodeChallenge(payload); if (!chal) badLink = 'inv.bad'; else if (!eventById(chal.ev) || !eventById(chal.ev).medals) { chal = null; badLink = 'inv.noEvent'; } }
  toMenu();
  const first = chal ? chal.ev : Q.get('event');
  if (first && [...EVENTS, FREE].some((e) => e.id === first)) { startEvent(first); if (Q.has('demo')) { auto = new Autopilot(game); game.stateT = 0.01; } }
  if (badLink) showBadLink(badLink);
  frame(performance.now());
  await load(1, '');
  $('load').classList.add('off');
  { let seen = true; try { seen = !!localStorage.getItem('foehn-opus.story'); } catch { /* private mode */ }
    if (Q.has('story') || (!seen && !navigator.webdriver && !Q.has('event') && !chal && !badLink && !Q.has('nostory') && !Q.has('tune'))) runStory(+Q.get('story') || 0, !Q.has('story') || Q.get('story') === 'first'); }   // (?story=N: from scene N. ?story=first: as on a first visit)
  addEventListener('pointerdown', () => audio.start(), { once: true }); addEventListener('keydown', () => audio.start(), { once: true });
  window.game = game; window.dbg = { life, SW, fx, get scale() { return dynScale; }, poseOut, input, aim, hands, get story() { return story; }, fauna, get herds() { return herds; }, get flora() { return flora; }, scene, camera, renderer, post, setCam: (m) => { camMode = m; camInit = false; }, free: (x, y, z, lx, ly, lz, f = 55) => { camMode = 'free'; camera.position.set(x, y, z); camera.up.set(0, 1, 0); camera.lookAt(lx, ly, lz); fov = f; }, hud: (on) => hud.show(on), applyTime, get mode() { return mode; }, startEvent, startReplay, stopReplay, rec, flights, openHistory, get rp() { return rp; }, U, sun };
}
if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
boot().catch((e) => { const el = $('err'); el.style.display = 'block'; el.textContent += (e.stack || e) + '\n'; console.error(e); });
