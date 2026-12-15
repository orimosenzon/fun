import {hangar,bikeId,labelFor} from './ui/hangar.js';
import {valley} from './alps/valley.js';
import { poster } from './ui/landscape.js';
// ASTRAJET 1: boot, render loop, cameras, menus.
import { Boom } from './ui/ride.js';
import * as THREE from '../lib/three.module.min.js';
import { initTerrain, groundAt, surfaceAt, T } from './sim/terrain.js';
import { buildScenery } from './sim/scenery.js';
import { Game } from './sim/game.js';
import { Autopilot } from './sim/autopilot.js';
import { Recorder } from './sim/replay.js';
import { planReplay } from './sim/director.js';
import { flights } from './ui/history.js';
import { StepFilm, LiveFilm, filmCaps, FPS } from './ui/film.js';
import { EVENTS as CLASSIC, FREE, MX, ALPS, GLACIER, eventById } from './sim/courses.js';
const EVENTS=[GLACIER,...CLASSIC];
import { len, yprOf, qrot, clamp, lerp } from './sim/vmath.js';
import { G } from './sim/bike.js';
import { U, TIMES, WEATHER, setTime, makeNoiseTexture, skyColor } from './render/env.js';
import { buildWeather } from './render/weather.js';
import { FEEL, FEEL_DEFAULT } from './sim/fcs.js';
import { terrain, buildTerrain, updateTerrain, bakeSunShadow } from './render/terrain.js';
import { buildAlpine } from './render/alpine.js';
import { buildSky } from './render/sky.js';
import { buildWater, renderReflection, water } from './render/water.js';
import { buildForest, updateForest } from './render/forest.js';
import { Fauna } from './sim/fauna.js';
import { buildFauna } from './render/fauna.js';
import { buildFlora } from './render/flora.js';
import { buildProps, Gates } from './render/props.js';
import { Targets } from './render/targets.js';
import { buildCastleMesh } from './render/castle.js';
import { hitCastle, nearCastle, indoor } from './sim/castle.js';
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
const KEY = 'astrajet1.v1';
const save = (() => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } })();
// Preserve the old two-bike preference for existing riders and recordings.
const currentBike=save.set?bikeId(save.set):'astra';
save.best = save.best || {}; save.set = Object.assign({ time: 'noon', quality: 'high', steady: matchMedia('(prefers-reduced-motion: reduce)').matches, invert: false, weather: 'clear', wind: 1 }, save.set || {});
save.set.bike=currentBike;delete save.set.classicBike;
// (while an event runs its own day, the rider's own hour, weather and wind are held here and are what is kept)
let envHold = null;
const persist = () => {
  const data = envHold ? { ...save, set: { ...save.set, ...envHold } } : save;
  // _g is the decoded Float32Array, already stored as compact base64 in ghost.
  try { localStorage.setItem(KEY, JSON.stringify(data, (key,value) => key === '_g' ? undefined : value)); }
  catch { /* storage full or private browsing */ }
};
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
  const canvas = $('view');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance', stencil: false });
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.NoToneMapping; renderer.autoClear = true; renderer.info.autoReset = true;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(64, 1, 0.3, 60000);
  const QUAL = { low: { scale: 0.7, msaa: 0, refl: false, shadow: 1024, forest: 0.6 }, medium: { scale: 0.85, msaa: 2, refl: true, shadow: 2048, forest: 0.8 }, high: { scale: 1, msaa: 4, refl: true, shadow: 2048, forest: 1 } };
  let qual = QUAL[save.set.quality] || QUAL.high;
  const post = new Post(renderer);
  let dynScale = 1, viewW = 1, viewH = 1;
  function resize() {
    viewW = canvas.clientWidth || innerWidth; viewH = canvas.clientHeight || innerHeight;
    const pr = Math.min(devicePixelRatio || 1, 1.5) * qual.scale * dynScale * (+Q.get('scale') || 1);
    renderer.setPixelRatio(1); renderer.setSize(Math.round(viewW * pr), Math.round(viewH * pr), false);
    post.msaa = qual.msaa; post.setSize(Math.round(viewW * pr), Math.round(viewH * pr));
    camera.aspect = viewW / viewH; camera.updateProjectionMatrix();
  }
  addEventListener('resize', resize);

  makeNoiseTexture();
  let sunInfo = setTime(save.set.time, renderer);
  const sun = new THREE.DirectionalLight(0xffffff, Math.PI); sun.castShadow = true;
  sun.shadow.mapSize.set(qual.shadow, qual.shadow); sun.shadow.camera.near = 1; sun.shadow.camera.far = 900;
  const SH = 70; Object.assign(sun.shadow.camera, { left: -SH, right: SH, top: SH, bottom: -SH }); sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.03;
  scene.add(sun, sun.target);
  const hemi = new THREE.HemisphereLight(0xffffff, 0xffffff, Math.PI * 0.75); scene.add(hemi);
  scene.fog = new THREE.FogExp2(0x8899aa, 0.00004);

  await buildTerrain(scene, (p) => load(0.25 + 0.3 * p));
  await load(0.56, t('load.shadows'));
  const sky = buildSky(scene);
  buildWater(scene, renderer);
  await load(0.62, t('load.forest'));
  buildForest(scene);
  const updateAlpine=buildAlpine(scene);
  // the animals: placed at once, drawn as soon as their models have arrived
  const fauna = new Fauna(), ZERO3 = [0, 0, 0]; let herds = { update() {}, meshes: [] };
  buildFauna(scene, fauna).then((h) => { herds = h; }).catch((e) => console.warn('no animals:', e));
  let flora = { update() {} };
  buildFlora(scene, fauna).then((f) => { flora = f; }).catch((e) => console.warn('no plants:', e));
  await load(0.7, t('load.village'));
  const props = buildProps(scene);
  const castle = buildCastleMesh(scene);
  const tunnel = buildTunnel(scene);      // the ring under the second lake
  let deep = 0;                           // 0 in the open .. 1 under the earth: where the camera is
  const gates = new Gates(scene), targets = new Targets(scene);
  const model = buildBike(); scene.add(model.root);
  const ghost = buildBike(true); ghost.root.visible = false; scene.add(ghost.root);                   // my own best run
  const rival = buildBike(true, 0xffa040); rival.root.visible = false; scene.add(rival.root);         // a friend's, from a challenge link
  const fx = new FX(scene, model);
  const weather = buildWeather(scene);
  let aj;
  function region(id,record){
    aj.connect(id,record);
    weather.set(save.set.weather);
    camera.near=aj.active?.075:.3;camera.far=aj.active?12000:60000;
    camera.updateProjectionMatrix();
    renderer.setRenderTarget(null);
  }
  const pmrem = new THREE.PMREMGenerator(renderer);
  let envRT = null;

  function applyTime(key) {
    const wx = WEATHER[save.set.weather];
    sunInfo = setTime(key, renderer, wx);
    const region=T.ext;T.ext=null;
    try{bakeSunShadow(sunInfo.sun)}finally{T.ext=region}
    weather.set(save.set.weather); scene.fog.density = wx.fog2; rays = 1 - wx.ov;
    sun.color.copy(U.uSunCol.value); hemi.color.copy(U.uAmbSky.value); hemi.groundColor.copy(U.uAmbGnd.value);
    const hz = skyColor(U.uSunAz.value + 1.6, 0.03); scene.fog.color.setRGB(hz[0], hz[1], hz[2]);
    props.setNight(clamp(1 - sunInfo.sun[1] / 0.16, 0, 1)); castle.setNight(clamp(1 - sunInfo.sun[1] / 0.24, 0, 1));
    // reflections on the bike: the sky itself
    const es = new THREE.Scene(); const s2 = sky.clone(); es.add(s2);
    if (envRT) envRT.dispose();
    envRT = pmrem.fromScene(es, 0, 1, 70000); scene.environment = envRT.texture; scene.environmentIntensity = 0.55;
    exposure = ({ morning: 1.0, noon: 0.8, afternoon: 0.9, golden: 1.05, dusk: 1.6 }[key] || 1) * (wx.ov ? 1.25 : 1);
  }
  let exposure = 1, rays = 1;
  await load(0.78, t('load.sun'));
  applyTime(save.set.time);

  // ---------------- game ----------------
  const game = new Game(), input = new Input(), audio = new Audio(), hud = new Hud();
  await load(.86,'ASTRAJET 1');
  aj=await valley(renderer,game,audio,scene,model,[gates.group,gates.beam,ghost.root,rival.root,fx.soft.pts,...weather.objects],()=>{
    input.keys.clear();input.pressed.length=0;resize();startEvent('alps');
  });
  for(const lake of water.lakes)Object.assign(lake.material.uniforms,{
    slopes:aj.land.u.slopes,windScale:aj.land.u.windScale
  });
  input.invert=save.set.invert;input.swap=!!save.set.swap;
  input.blocked=()=>aj.editor.active||!!document.querySelector('dialog[open]');
  let standby=false;
  const wake=()=>{if(standby){standby=false;audio.start()}};
  aj.freeLook(camera,()=>mode==='play'&&!paused&&!brief&&!aj.editor.active&&game.ev.id==='alps',wake);
  const rec = new Recorder(game);
  // the sound switch in the corner (and the M key); the choice is kept for the next visit
  const setMute = (m) => { audio.setMuted(m); $('waves').setAttribute('d',m?'M15 9l6 6m0-6-6 6':'M15.6 8.4a5.1 5.1 0 0 1 0 7.2M18.5 5.4a9.2 9.2 0 0 1 0 13.2'); save.set.muted = m; persist(); const b = $('mute'); b.classList.toggle('muted', m); b.title = t(m ? 'mute.off' : 'mute.on'); b.setAttribute('aria-label', b.title); };
  setMute(!!save.set.muted);
  $('mute').onclick = (e) => { setMute(!audio.muted); e.currentTarget.blur(); };
  let fcaps = null; filmCaps().then((c) => { fcaps = c; });      // how this browser can make a video file, if at all
  let rp = null;                          // the replay that is on screen now, if any
  let auto = null, mode = 'menu', paused = false, camMode = Q.get('cam') || 'chase', time = 0, flash = 0;
  const CAMS = ['chase', 'cockpit','wide','close','cine'];
  const boom = new Boom();
  let profile = 0, revealAngle = 0, lookTurn = 0, bankCam = 0, surge = 0, lift = 0;
  const camPos = new THREE.Vector3(), camLook = new THREE.Vector3(), cine = { p: new THREE.Vector3(), t: 0 };
  let camInit = false, fov = 64, lean = 0, lastCtl = { turn: 0, pitch: 0 };
  const camUp = new THREE.Vector3(0, 1, 0); let acroCam = 0, camInvT = 0, camInv = false, acroSeen = false;      // the chase camera in aerobatic mode
  input.enableTouch($('touch'));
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
    if(mode==='play')saveRun();
    restoreEnv();
    input.stick.reset();
    game.windLevel = save.set.wind; game.windSeed = Q.has('seed') ? +Q.get('seed') : 1 + Math.floor(Math.random() * 1e6);   // no two runs get the same gusts
    racing = !demo && chal && chal.ev === id ? chal : null; myBest = demo ? null : bestOf(id);
    document.body.classList.toggle('motox', id==='mx');
    region(id);
    standby=id==='alps'&&!demo;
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
    if(standby){game.state='fly';game.sim.fcs.idle=false;game.sim.fcs.downT=0}
    aj.f.sync(game);input.mapKey=id==='alps';
    $('fire').hidden=id!=='alps'&&!game.gunOn;$('cut').hidden=!!(game.ev.medals||game.bike.mx);
    $('build').hidden=id!=='alps';$('map').hidden=!aj.active;
    $('map').disabled=id!=='alps';
    $('pMap').hidden=id!=='alps';$('pEdit').hidden=id!=='alps';
    $('pAlps').hidden=id==='alps';
    $('msg').classList.remove('on');$('warn').classList.remove('on');
    $('region').textContent=aj.active?'SWISS ALPS':'FÖHN VALLEY';
    $('sight').toggleAttribute('hidden',true);
    $('sector').textContent=id==='alps'&&aj.land.takeoff?aj.land.title.slice(0,24):evName(game.ev);
    $('pWind').disabled=!!game.ev.env;
    $('pAssist').hidden=id!=='alps'&&id!=='free';
    $('view').focus({preventScroll:true});
    $('touch').classList.remove('on');
    mode = demo ? 'menu' : 'play'; paused = false; camInit = false; audio.streak = 0;
    if (!demo) { post.first = true; if (audio.ctx?.state === 'suspended') audio.ctx.resume(); camMode = camMode === 'cine' ? 'chase' : camMode; hud.show(true); ['menu', 'pause', 'finish', 'help'].forEach((m) => $(m).classList.remove('on')); $('touch').classList.add('on'); hintFor(id); }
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
    else if (id === 'mx') hud.hint(tr('<kbd>W</kbd> האצה · זינוק אוטומטי בתלוליות · <kbd>E</kbd> זינוק ידני · <kbd>1 2 3</kbd> תעלולים','<kbd>W</kbd> throttle · Auto jump at ramps · <kbd>E</kbd> jump · <kbd>1 2 3</kbd> tricks'));
    else if (id === 'free') hud.hint(t('hint.free'));
    else if (id === 'castle' && first) hud.hint(t('hint.castle'));
    else if (id === 'hunt') hud.hint(t('hint.hunt'));
    else if (id === 'ring') hud.hint(t('hint.ring'));
    else hud.hint('');
    if (input.invert && id === 'first' && first) hud.hint(t('hint.first').replaceAll(/[↑↓]/g, c => c === '↑' ? '↓' : '↑'));
    clearTimeout(hintFor.timer);
    hintFor.timer = setTimeout(() => hud.hint(''), 11000);
  }
  function leaveControls(){
    input.keys.clear();input.pressed.length=0;input.stick.reset();
    Object.assign(input.touch,{turn:0,pitch:0,strafe:0,throttle:0,boost:false,brake:false,fire:false,cut:false});
    $('stick').firstElementChild.style.transform='';
    document.querySelectorAll('#touch .act').forEach(x=>x.classList.remove('act'));
  }
  function toMenu() {
    leaveControls();
    const previous = EVENTS.findIndex(e => e.id === game.ev?.id);
    if (previous >= 0) selection = previous;
    startEvent('tour', true);
    audio.engine(game.bike, false); audio.weather(0, 0, false);
    if (audio.ctx?.state === 'suspended') audio.ctx.resume();
    $('menu').classList.add('on'); buildCards(); ['pause', 'finish', 'help'].forEach((m) => $(m).classList.remove('on')); $('touch').classList.remove('on');
  }
  let selection = 0;
  const tr = (he, en) => lang === 'he' ? he : en;
  function selectCourse(index, scroll = true) {
    selection = (index + EVENTS.length) % EVENTS.length;
    const ev = EVENTS[selection], cards = [...$('cards').children];
    cards.forEach((el,i) => el.setAttribute('aria-pressed', String(i === selection)));
    if (scroll) cards[selection].scrollIntoView({block:'nearest',inline:'nearest',behavior:'smooth'});
    const best = save.best[ev.id];
    $('mission').innerHTML = '<h2>' + evName(ev) + '</h2><p>' + evTag(ev) + '</p>';
    if (best) {
      const line = document.createElement('div');
      line.textContent = t('card.best') + fmtTime(best.time);
      if (best.splits && ev.medals) {
        const link = document.createElement('button');
        link.textContent = t('card.chal'); link.onclick = () => openChallenge(ev);
        line.append(link);
      }
      $('mission').append(line);
    }
    if (chal?.ev === ev.id) {
      const line = document.createElement('div');
      line.textContent = tf('card.chalFrom', { name: chal.name || t('chal.anon') });
      $('mission').append(line);
    }
    document.querySelector('.courseTitle small').textContent = String(selection+1).padStart(2,'0') + ' / ' + EVENTS.length;
  }
  function fly(id) {
    document.activeElement?.blur(); audio.start(); audio.click(); startEvent(id);
  }
  $('launch').onclick = () => fly(EVENTS[selection].id);
  function openWorkshop(){
    if(mode!=='play'||game.ev.id!=='alps'||aj.editor.active||rp)return;
    saveRun();run=0;
    leaveControls();$('overlay').hidden=true;setPause(false);
    aj.edit();resize();if(audio.ctx)audio.ctx.suspend();
  }
  function mapView(){
    if(game.ev.id!=='alps'||mode!=='play'||aj.editor.active)return;
    if(!$('overlay').hidden){$('overlay').hidden=true;setPause(false);return}
    setPause(true);$('pause').classList.remove('on');
    $('overlay').hidden=false;
    aj.hud.guide(i=>{aj.f.start=i;startEvent('alps')});
  }
  $('routes').onclick=()=>{if(mode==='play')toMenu()};
  $('alps').onclick=$('pAlps').onclick=()=>fly('alps');
  $('makeWorld').onclick=()=>{fly('alps');openWorkshop()};
  $('hold').onclick=()=>setPause(true);
  // On a touchscreen, hold the action button to switch to the follow camera.
  let followTimer;
  $('fire').addEventListener('pointerdown',e=>{
    if(e.pointerType==='mouse'||game.ev.id!=='alps')return;
    clearTimeout(followTimer);
    if(aj.fx.tracking){input.touch.fire=false;input.pressed.push('KeyV');return}
    followTimer=setTimeout(()=>{
      if(input.touch.fire&&!paused&&!aj.editor.active&&game.ev.id==='alps')input.pressed.push('KeyV');
    },380);
  });
  for(const event of ['pointerup','pointerleave','pointercancel'])
    $('fire').addEventListener(event,()=>clearTimeout(followTimer));
  $('audio').onclick=()=>{audio.start();setMute(!audio.muted)};
  $('camera').onclick=()=>input.pressed.push('KeyC');
  $('build').onclick=$('pEdit').onclick=openWorkshop;
  $('again').onclick=()=>startEvent(game.ev.id);
  $('pMap').onclick=$('map').onclick=$('resume').onclick=$('close').onclick=mapView;
  $('overlay').onclick=e=>{if(e.target===$('overlay'))mapView()};
  $('pSettings').onclick=()=>{buildCards();$('settings').showModal()};
  $('pWind').onclick=()=>$('bWind').click();
  $('pDash').onclick=()=>document.body.classList.toggle('telemetry');
  let fromSettings=false,wasRunning=false;
  const bay=hangar(renderer,aj.land,()=>lang,id=>{
    if(id){save.set.bike=id;persist();refreshModelLabels()}
    leaveControls();
    if(fromSettings)$('settings').showModal();
    else if(wasRunning&&!paused){
      $('view').focus({preventScroll:true});
      if(audio.ctx)audio.ctx.resume();
    }
    post.first=true;
  });
  function openBay(preview){
    if(bay.open||rp||brief||story||aj.editor.active||!$('overlay').hidden||
       document.querySelector('#help.on,#hist.on,#cred.on,#vid.on,#finish.on,#inv.on,#chal.on'))return;
    fromSettings=$('settings').open;
    if(fromSettings)$('settings').close();
    wasRunning=mode==='play'&&!paused;
    if(wasRunning&&audio.ctx)audio.ctx.suspend();
    leaveControls();bay.show(save.set.bike,preview);
  }
  function refreshModelLabels(){
    const name=labelFor(save.set.bike);
    for(const key of ['fleet','menuFleet','pBike']){
      const b=$(key);b.title=tr('בחירת אופנוע','Choose bike')+' · J';
      b.querySelector('span').textContent=tr('אופנועים','Bikes');
      const tag=b.querySelector('bdi');if(tag)tag.textContent=name;
    }
    $('bBike').textContent=tr('בחירת אופנוע · ','Choose bike · ')+name;
  }
  for(const id of ['fleet','menuFleet','pBike','bBike'])$(id).onclick=()=>openBay();
  $('bSwap').onclick=()=>{input.swap=save.set.swap=!save.set.swap;persist();buildCards()};
  $('pAssist').onclick=$('bRadar').onclick=()=>{save.set.manual=!save.set.manual;persist();buildCards()};
  $('mx').onclick = () => fly('mx');
  $('free').onclick = () => fly('free');
  $('prev').onclick = () => selectCourse(selection - 1);
  $('next').onclick = () => selectCourse(selection + 1);
  $('options').onclick = () => $('settings').showModal();
  $('done').onclick = () => $('settings').close();
  for (const id of ['direct','steady']) $(id).onclick = () => {
    save.set[id] = !save.set[id]; persist(); buildCards();
  };
  addEventListener('keydown', e => {
    if (mode !== 'menu' || story || document.querySelector('dialog[open],.on.box,#help.on,#hist.on,#cred.on,#inv.on,#chal.on,#vid.on')) return;
    if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
      selectCourse(selection + ((e.code === 'ArrowLeft') === (lang === 'he') ? 1 : -1));
      $('cards').children[selection].focus({preventScroll:true});
    } else if (e.code === 'Enter' && e.target === document.body) $('launch').click();
  });
  function buildCards() {
    const el = $('cards'); el.innerHTML = '';
    EVENTS.forEach((ev,i) => {
      const card = document.createElement('button'), best = save.best[ev.id];
      card.className = 'course'; card.title = evTag(ev);
      card.innerHTML = poster(i===0?CLASSIC.length:i-1) + '<em>' + String(i+1).padStart(2,'0') + '</em><b>' + evName(ev) +
        '</b><small>' + (ev.medals ? t('card.gold') + '<bdi dir="ltr">' + fmtTime(ev.medals[0]) + '</bdi>' : t('card.noClock')) +
        '</small>' + [1,2,3].map(n=>'<i class="medal '+(best?.medal>=n?'g'+n:'')+'"></i>').join('');
      card.onclick = () => i === selection ? $('launch').click() : selectCourse(i);
      el.append(card);
    });
    selectCourse(selection, false);
    el.children[selection].scrollIntoView({inline:'nearest',block:'nearest'});
    document.querySelector('.courseTitle strong').textContent = tr('בחירת מסלול','Select course');
    $('launch').firstElementChild.textContent = tr('יציאה לטיסה','Start flight');
    $('mx').lastElementChild.textContent=evName(MX);
    if(save.mxBest) $('mx').lastElementChild.textContent+=' · '+save.mxBest.toLocaleString('en');
    $('mx').title=tr('ארבע מקפצות בדרך לכפר · סיוע בהיגוי עם G','Four jumps to the village · G toggles steering assist');
    $('free').lastElementChild.textContent = tr('עמק פן','Föhn valley');
    $('alps').textContent=tr('העמק השווייצרי','Swiss valley');
    $('makeWorld').textContent=tr('עורך עולמות','World editor');
    $('routes').lastElementChild.textContent=tr('מסלולים','Courses');
    $('pWind').textContent=t('set.wind')+t('wind.'+save.set.wind);
    $('pSettings').textContent=tr('הגדרות טיסה','Flight settings');
    $('pAlps').textContent=$('alps').textContent;
    $('pEdit').textContent=tr('עורך עולמות · B','World editor · B');
    $('pDash').textContent=tr('נתוני מנוע · I','Engine data · I');
    $('pMap').textContent=tr('מפת העמק · Tab','Valley map · Tab');
    refreshModelLabels();
    $('bSwap').textContent=save.set.swap?tr('פנייה עם A / D','Turn with A / D'):tr('פנייה עם החצים','Turn with arrows');
    $('pAssist').textContent=tr('סיוע גובה · ','Altitude assist · ')+(save.set.manual?tr('כבוי','Off'):tr('פעיל','On'));
    $('bRadar').textContent=tr('סיוע גובה בטיסה חופשית · ','Free flight terrain assist · ')+(save.set.manual?tr('כבוי','Off'):tr('פעיל','On'));
    $('extraHelp').textContent=tr('לחצו על J לבחירת אופנוע, T לבחירת מסלול או B לפתיחת העורך בטיסה חופשית בעמק השווייצרי. אפשר לגרור בעכבר כדי להביט סביב.','Press J to choose a bike, T to choose a course. In Swiss free flight, press B to edit the world or drag to look around.');
    for(const [action,keys] of [['turn',save.set.swap?'A D':'← →'],['strafe',save.set.swap?'← →':'A D'],['pitch',save.set.invert?'↑ ↓':'↓ ↑']]){
      const cell=document.querySelector('[data-i18n="h.'+action+'"]').previousElementSibling;
      cell.innerHTML=keys.split(' ').map(k=>'<kbd>'+k+'</kbd>').join(' ');
    }
    $('hints').innerHTML=[['W S',tr('מהירות','Speed')],[save.set.swap?'A D':'← →',tr('פנייה','Turn')],[save.set.invert?'↑':'↓',tr('טיפוס','Climb')],[save.set.invert?'↓':'↑',tr('הנמכה','Dive')],['SPACE',tr('דחף','Boost')],['Q',tr('אווירובטיקה','Acro')]].map(([key,label])=>'<span>'+key.split(' ').map(k=>'<kbd>'+k+'</kbd>').join('')+label+'</span>').join('');
    $('hints').dir=lang==='he'?'rtl':'ltr';
    $('options').title = $('settings').querySelector('h2').textContent = tr('הגדרות טיסה','Flight settings');
    for (const id of ['bStory','bHist','bHelp']) $(id).setAttribute('aria-label', $(id).textContent.trim());
    $('prev').title = tr('המסלול הקודם','Previous course');
    $('next').title = tr('המסלול הבא','Next course');
    $('direct').textContent = save.set.direct ? tr('היגוי מקלדת ישיר','Direct keyboard steering') : tr('היגוי מקלדת הדרגתי','Progressive keyboard steering');
    $('steady').textContent = save.set.steady ? tr('מצלמה יציבה','Steady camera') : tr('מצלמה דינמית','Dynamic camera');
    $('bTime').textContent = t('set.time') + t('time.' + save.set.time);
    $('bWx').textContent = t('set.wx') + t('wx.' + save.set.weather); $('bWind').textContent = t('set.wind') + t('wind.' + save.set.wind);
    $('bQual').textContent = t('set.quality') + t('q.' + save.set.quality);
    $('bInv').textContent = t('set.axis') + t(save.set.invert ? 'axis.inv' : 'axis.norm');
    $('bLang').textContent = t('lang.other'); $('bShare').textContent = t('share');
  }
  $('bTime').onclick = () => { const k = Object.keys(TIMES); save.set.time = k[(k.indexOf(save.set.time) + 1) % k.length]; persist(); applyTime(save.set.time); buildCards(); };
  $('bWx').onclick = () => { const k = Object.keys(WEATHER); save.set.weather = k[(k.indexOf(save.set.weather) + 1) % k.length]; persist(); applyTime(save.set.time); buildCards(); };
  $('bWind').onclick = () => { save.set.wind = (save.set.wind + 1) % 4; persist(); game.setWind(save.set.wind); buildCards(); };
  $('bQual').onclick = () => { const k = ['low', 'medium', 'high']; save.set.quality = k[(k.indexOf(save.set.quality) + 1) % 3]; qual = QUAL[save.set.quality]; persist(); resize(); buildCards(); };
  $('bInv').onclick = () => { save.set.invert = !save.set.invert; input.invert = save.set.invert; persist(); buildCards(); };
  $('bLang').onclick = () => { setLang(lang === 'he' ? 'en' : 'he'); buildCards(); hud.setEvent(game, racing && { name: racing.name, time: racing.time, mine: myBest }); };
  $('bShare').onclick = async () => {
    const url = langUrl().replace(/#.*$/, '');            // (the game itself, not the challenge that may have brought us here)
    if (navigator.share) { try { await navigator.share({ title: 'ASTRAJET 1', text: t('share.text'), url }); return; } catch (e) { if (e.name === 'AbortError') return; } }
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
  $('bCred').onclick = () => { $('settings').close(); $('cred').classList.add('on'); };
  // Optional opening film, available from the menu or a direct link.
  let story = null;
  const runStory = (from = 0, gate = false, first = true) => { if (story || mode !== 'menu') return; $('menu').classList.remove('on'); story = playStory({ lang, audio, from, gate, first, draft: !first, wake: () => audio.start(), onEnd: () => { story = null; $('menu').classList.add('on'); if (mode === 'menu' && camMode === 'chase') { camMode = 'cine'; cine.t = 0; camInit = false; } }, onScene: (id) => { if (id === 'fly' && mode === 'menu') { startEvent('tour', true); camMode = 'chase'; camInit = false; } } }); };   // (the last scene is the real valley: the bike lifts off the pad as the drawing dissolves)
  $('bStory').onclick = (e) => { e.currentTarget.blur(); audio.start(); setTimeout(() => runStory(0, true, false), 60); };   // (from the menu: the film, or the draft of the live-action one)
  $('cClose').onclick = () => $('cred').classList.remove('on');
  addEventListener('pagehide', () => saveRun());
  $('pRestart').onclick = $('fRetry').onclick = () => startEvent(game.ev.id);
  $('pMenu').onclick = $('fMenu').onclick = toMenu;
  $('fNext').onclick = () => { const i = EVENTS.findIndex((e) => e.id === game.ev.id); startEvent(i >= 0 && i < EVENTS.length - 1 ? EVENTS[i + 1].id : 'free'); };
  function setPause(p) { if (mode !== 'play'||aj.editor.active) return;
    leaveControls();paused=p;
    $('touch').classList.toggle('on',!paused&&game.state!=='finished');
    if(p){
      $('pReplay').disabled=rec.duration<2;
      $('pReplay').title=rec.duration<2?tr('זמין אחרי שתי שניות טיסה','Available after two seconds of flight'):'';
      $('pWind').textContent=t('set.wind')+t('wind.'+save.set.wind);
    }else $('view').focus({preventScroll:true});
    $('pause').classList.toggle('on',p);
    if(audio.ctx)p?audio.ctx.suspend():audio.ctx.resume();
  }
  addEventListener('visibilitychange', () => { if (document.hidden && mode === 'play' && game.state === 'fly' && !bay.open) setPause(true); });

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
        case 'crash':
          if(aj.active)aj.crash(e,camera,false);else{fx.explode(e.p,e.v,e.water);audio.crash(e.water)}
          if(game.ev.id!=='alps')hud.crash(e.reason);break;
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
        case 'jump': audio.burst(0.42,950,120,0.31); break;
        case 'pose': audio.blip(390,0.16,'sine',0.09,1.6); break;
        case 'combo': audio.gate(true,false); break;
        case 'bank':
          hud.message('', (e.bonus?tr('נחיתה על השביל','On the trail'):tr('חזרה בשליטה','Clean recovery'))+' <bdi>+'+e.points+'</bdi>',1.65);
          audio.gate(true,true); break;
        case 'mxEnd': {
          const record=e.score>(save.mxBest||0);
          save.mxBest=Math.max(save.mxBest||0,e.score); persist();
          $('fname').textContent=evName(game.ev);
          $('ftime').textContent=e.score.toLocaleString('en');
          $('fmedal').textContent=record?tr('שיא נקודות חדש','New high score'):tr('נקודות','Points');
          $('fbest').textContent=tr('שיא אישי ','Personal best ')+save.mxBest.toLocaleString('en');
          $('fstat').textContent=tr('תרגילים שונים ברצפים ','Moves landed ')+game.style.landed+' · '+tr('זינוקים מהשביל ','Ramp jumps ')+game.style.jumps+tr(' · זמן אוויר מרבי ',' · Longest air ')+game.style.maxAir.toFixed(1)+'s · '+fmtTime(game.result.time);
          $('fstory').textContent=$('fchal').textContent='';
          $('fChal').style.display='none';
          $('fNext').textContent=evName(FREE);
          $('finish').classList.add('on'); $('touch').classList.remove('on');
          saveRun();
          audio.gate(true,true); break;
        }
        case 'missPose': hud.message('',tr('הנחיתה קטעה את הרצף','Combo lost on landing'),1.4); break;
        case 'tooLow': hud.message('',tr('צריך עוד גובה לתרגיל','Climb higher for tricks'),1); break;
        case 'trick': hud.message('', t('trick.' + e.kind) + (e.n > 1 ? ' ×' + e.n : ''), 1.1); audio.gate(true, false); break;
      }
    }
    game.events.length = 0;
  }
  // a check-point of a story event may have something to say when it is passed
  const said = (e) => { const c = game.cps[e.index]; if (!c || !c.say) return false; hud.message(c.say.t ? t(c.say.t) : '', t(c.say.s), 5); return true; };
  function onFinish(r) {
    $('fNext').textContent=lang==='he'?'האירוע הבא':t('f.next');
    const id = game.ev.id, mine = run, prev = bestOf(id);
    const isBest = !prev || r.time < prev.time;                 // against my own record (game.best is the friend's when a challenge is raced), never a friend's
    $('fstory').textContent = game.ev.story ? t(id + '.end') : '';
    setTimeout(() => run === mine && saveRun(), 7600);          // once the seconds after the line are on tape too
    if (isBest) { save.best[id] = { time: r.time, splits: r.splits, medal: Math.max(r.medal, (save.best[id] || {}).medal || 0), ghost: r.ghost.length < 60000 ? b64(r.ghost) : null, _g: r.ghost }; }
    else save.best[id].medal = Math.max(save.best[id].medal || 0, r.medal);
    persist();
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
    rp.crash=aj.f.crash;
    aj.sound.mute(true);aj.fx.clear();$('crash').hidden=true;mode = 'replay'; paused = false; if (audio.ctx) audio.ctx.resume();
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
    aj.f.crash=rp.crash;aj.fx.clear();
    if (rp.envLive) { if (rp.library) envHold = null; else setEnv(rp.envLive); }      // the day as it was when the replay began (a flight from the history puts its own back below)
    const wasPaused = rp.wasPaused, library = rp.library; rp = null; mode = 'play'; camInit = false;
    $('replay').classList.remove('on'); $('rfade').classList.remove('on'); $('replay').classList.remove('hold', 'film');
    if (library) {                                   // a flight from the history: back to the list, and the day as it was set
      Object.assign(save.set,libEnv);applyTime(libEnv.time);
      mode = 'menu'; toMenu(); openHistory(); return;
    }
    hud.show(true);
    if (game.state === 'finished') $('finish').classList.add('on'); else if (wasPaused) setPause(true); else $('touch').classList.add('on');
  }
  function replaySeek(t) { rp.t = clamp(t, rec.t0, rec.t1 - 0.5); lean = rec.apply(rp.t); }
  // one frame of the replay; returns the time that passed in the recording (less than dt in slow motion)
  function replayStep(dt) {
    const sdt = dt * rp.plan.rate(rp.t), was = rp.t;
    rp.t = Math.min(rp.t + sdt, rec.t1);
    lean = rec.apply(rp.t);
    for (const e of rec.events) {
      if (e.t <= was || e.t > rp.t) continue;
      if (e.type === 'crash') { if(aj.active)aj.crash(e,camera,true);else fx.explode(e.p,e.v,e.water);audio.crash(e.water); }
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
    rp.name = `astrajet1-${m.ev}-${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}.${rp.film.ext}`;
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
    $('vShare').onclick = () => navigator.share({ files: [file], title: 'ASTRAJET 1', text: t('share.text') }).catch(() => {});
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
    if (navigator.share) { try { await navigator.share({ title: 'ASTRAJET 1', text, url }); return; } catch (e) { if (e.name === 'AbortError') return; } }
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
    return { id: run || Date.now(), ev: game.ev.id, bike: save.set.bike, done: !!r, time: r ? r.time : null, medal: r ? r.medal : 0, crashes: game.crashes, misses: game.misses, dur: rec.duration, wx: save.set.weather, tod: save.set.time, wind: save.set.wind, score: Math.round(game.score) };
  };
  function saveRun() {
    const cnt = rec.n - rec.base;
    if (!run || cnt === runN || rec.duration < 10) return;
    runN = cnt;
    flights.put(runMeta(), {...rec.dump(),alpine:aj.snapshot()}).catch((e) => console.warn('flight not saved', e));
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
      row.innerHTML = `<div><b>${flightTitle(m)}</b>${medal}${m.done || m.ev === 'alps' || m.ev === 'free' || m.ev === 'mx' ? '' : ` <span class="und">${t('hi.undone')}</span>`}<br><small><span class="num">${when}</span> · <span class="num">${mm}:${ss}</span> · ${t('wx.' + m.wx)} · ${t('set.wind')}${t('wind.' + m.wind)}</small></div>`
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
    region(m.ev,d.alpine);game.windLevel=m.wind??1;standby=false;game.load(m.ev, null); game.events.length = 0; auto = null; gates.setEvent(game.build); targets.setEvent(game);
    if (!rec.load(d)) { toMenu(); return; }
    libEnv = { weather: save.set.weather, time: save.set.time, wind: save.set.wind, bike: save.set.bike };            // the film gets the weather and the hour it was flown in
    save.set.bike=bikeId(m);save.set.wind=game.windLevel;
    if (m.wx !== save.set.weather || m.tod !== save.set.time) {
      save.set.weather=WEATHER[m.wx]?m.wx:'clear';
      if(TIMES[m.tod])save.set.time=m.tod;
      applyTime(save.set.time);
    }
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
    if (shake > 0.001 && camMode !== 'free') {
      camera.translateX(shake * (0.32*Math.sin(57*time) + 0.17*Math.sin(81*time)));
      camera.translateY(shake * (0.4*Math.sin(69*time) + 0.21*Math.sin(43*time)));
    }
    fov = o.fov; camera.fov = fov; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  }

  // ---------------- cameras ----------------
  const tmpV = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), tmpV2 = new THREE.Vector2();
  camera.worldToScreen = (x, y, z) => { tmpV.set(x, y, z).applyMatrix4(camera.matrixWorldInverse); const behind = tmpV.z > 0; tmpV.applyMatrix4(camera.projectionMatrix); return { x: tmpV.x, y: tmpV.y, behind }; };
  function updateCamera(dt) {
    if (rp) return replayCamera();
    const b = game.bike, V = len(b.v), [yaw] = yprOf(b.q);
    const fw = qrot(b.q, [1, 0, 0]), up = qrot(b.q, [0, 1, 0]);
    // direction of travel, blending from heading (hover) to velocity (flight)
    const k = clamp((V - 6) / 20, 0, 1), fh = [Math.cos(yaw), 0, -Math.sin(yaw)];
    let dir = [lerp(fh[0], b.v[0] / (V || 1), k), lerp(0, b.v[1] / (V || 1), k) * 0.6, lerp(fh[2], b.v[2] / (V || 1), k)];
    // At vertical takeoff a few cm/s of drift must not spin the camera.
    const horizon = clamp((18 - Math.hypot(b.v[0],b.v[2])) / 14, 0, 1);
    dir[0] = lerp(dir[0],fh[0],horizon);
    dir[2] = lerp(dir[2],fh[2],horizon);
    dir[1] *= 1 - 0.8 * horizon;
    const dl = Math.hypot(dir[0], dir[1], dir[2]) || 1; dir = dir.map((v) => v / dl);
    // the camera feels the after-burner, the speed, and the ground rushing by close underneath
    const rush = clamp((V - 35) / 60, 0, 1) * clamp(1 - b.agl / 14, 0, 1);
    const motion = save.set.steady ? 0 : 1;
    const shake = motion * (fx.shake * 0.42 + b.abOut * 0.025 + rush * 0.016);
    const follow = (v, goal, hz) => camInit ? lerp(v, goal, 1 - Math.exp(-dt * hz)) : goal;
    surge = follow(surge, clamp((b.acc[0]*fh[0]+b.acc[2]*fh[2])/18,-1,1), 7);
    lift = follow(lift, clamp(b.acc[1]/17,-1,1), 8);
    let targetFov = 58 + Math.min(12, V * 0.135) + motion * (b.abOut * 6 + rush * 3 + surge * 2);
    if (camMode === 'free') { /* placed by hand (debug, screenshots) */ } else if (camMode === 'cockpit') {
      // Rider's eyes: brace under braking and lean towards the exit of a bend.
      // Resist some bank, but keep loops and rolls fully body-relative.
      const acro = game.sim.fcs.acro;
      const p = b.toWorld([0.18 - motion*surge*0.045, 1.51 - motion*lift*0.035, 0.085*lean]);
      camera.position.set(...p);
      tmpQ.set(b.q[1], b.q[2], b.q[3], b.q[0]);
      bankCam = follow(bankCam, acro ? 0 : clamp(yprOf(b.q)[2],-1.3,1.3), 7);
      camera.quaternion.copy(tmpQ);
      camera.rotateY(-Math.PI/2 - lean * (acro ? 0.035 : 0.21));
      camera.rotateX(-0.105 - motion * surge * 0.018);
      camera.rotateZ(bankCam * (motion ? 0.26 : 0.6));
      targetFov += 15;
      if (!camInit) fov = targetFov;
      camInit = true;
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
      const close = camMode === 'close';
      const dist = (close ? 3.25 : camMode==='wide'?10.7:(b.mx ? 4.12 : aj.active?6.1:4.65))*Math.max(1,.88/camera.aspect) + Math.min(0.65, V * 0.007) + motion * surge * 0.35;
      const h = (close ? 1.1 : camMode==='wide'?4.4:b.mx ? 1.31 : aj.active?2.52:1.63) - motion * lift * 0.13;
      // Aerobatic mode. The camera stays behind the bike on its true line of flight, over the top of
      // a loop as well, and its own "up" is carried along that line: so a loop turns the world over,
      // and a roll does not (the bike rolls in front of a steady horizon). The horizon is then eased
      // level again, the right way up or, when the bike has been on its back for a moment, upside down.
      const fc = game.sim.fcs;
      acroCam += ((fc.acro ? 1 : 0) - acroCam) * Math.min(1, dt * (fc.acro ? 6 : 2.5));
      if (!fc.acro && acroCam < 0.003) { acroCam = 0; camUp.set(0, 1, 0); camInvT = 0; camInv = false; }
      let ox = 0, oy = h, oz = 0;
      // Swing to a rear three-quarter view to show the rider's silhouette.
      // Keep the same side of the rider through a combo. Let the camera
      // drift back when the hands and feet are on the bike again.
      const posing = game.style.timer>0 || b.extension>0.03;
      const angle = posing ? (close ? 0.28 : b.figure===3 ? 1.10 : 0.91) : 0;
      revealAngle=follow(revealAngle,angle,posing?4.8:2.6);
      // Hold Z for a tracking shot from the side. Keep the centre rider-
      // relative even when the direction of travel is almost vertical.
      profile=follow(profile,input.keys.has('KeyZ') && !auto ? 1 : 0,5.2);
      const reveal = lerp(revealAngle * motion,1.51,profile) * (1-acroCam);
      targetFov = lerp(targetFov,close?51:43,profile);
      if(reveal) {
        const [x,y,z]=dir;
        dir=[x*Math.cos(reveal)-z*Math.sin(reveal), y, x*Math.sin(reveal)+z*Math.cos(reveal)];
      }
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
      tmpV.set(b.p[0] - dir[0] * dist + ox, b.p[1] - dir[1] * dist + oy, b.p[2] - dir[2] * dist + oz);
      const reset = !camInit || camPos.distanceToSquared(tmpV) > 625;
      boom.follow(camPos, tmpV, b.p, dt, reset);
      if (reset) { bankCam = lookTurn = 0; fov = targetFov; }
      camInit = true;
      // stay close enough at speed, and above the ground
      const dx = camPos.x - b.p[0], dy = camPos.y - b.p[1], dz = camPos.z - b.p[2], dd = Math.hypot(dx, dy, dz), mx = dist + 2.5;
      if (dd > mx) camPos.set(b.p[0] + dx / dd * mx, b.p[1] + dy / dd * mx, b.p[2] + dz / dd * mx);
      camPos.y = Math.max(camPos.y, surfaceAt(camPos.x, camPos.z) + 0.9);
      if (!aj.active && (nearCastle(b.p) || T.under !== null || (T.hole && Math.hypot(b.p[0] - T.hole.x, b.p[2] - T.hole.z) < 40))) {
        // between walls: never let masonry come between the camera and the bike
        const ax = b.p[0], ay = b.p[1] + 0.9, az = b.p[2];
        for (let k = 1; k <= 12; k++) {
          const u = k / 12;
          const cq = [ax + (camPos.x - ax) * u, ay + (camPos.y - ay) * u, az + (camPos.z - az) * u];
          if (hitCastle(cq, 0.45) || hitTunnel(cq, 0.45)) { const f = Math.max(0.12, (k - 1) / 12); camPos.set(ax + (camPos.x - ax) * f, ay + (camPos.y - ay) * f, az + (camPos.z - az) * f); break; }
        }
      }
      camera.position.copy(camPos);
      // Anchor the rider in screen space so a rapid climb, a wall that
      // compresses the boom or a sudden stop cannot push it under the gauges.
      camLook.set(...b.p);
      lookTurn = follow(lookTurn, lean * (1 - acroCam) * k, 9);
      bankCam = follow(bankCam, clamp(yprOf(b.q)[2], -1.3, 1.3) * (1 - acroCam), 6);
      const bank = bankCam * (motion ? 0.24 : 0);
      camera.up.set(-Math.sin(bank) * fh[2], Math.cos(bank), Math.sin(bank) * fh[0]);
      if (acroCam > 0) camera.up.lerp(camUp, acroCam).normalize();
      camera.lookAt(camLook);
      camera.rotateX(Math.atan(lerp(close ? 0.17 : 0.22,0.04,profile) * Math.tan(targetFov * Math.PI / 360)));
      camera.rotateY(-(1-profile) * lookTurn * Math.min(0.115, camera.aspect * 0.105));
    }
    if (shake > 0.001 && camMode !== 'free') {
      camera.translateX(shake * (0.32*Math.sin(57*time) + 0.17*Math.sin(81*time)));
      camera.translateY(shake * (0.4*Math.sin(69*time) + 0.21*Math.sin(43*time)));
    }
    if (camMode !== 'free') fov += (targetFov - fov) * (1 - Math.exp(-dt * 5));
    camera.fov = fov; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  }

  // ---------------- frame ----------------
  resize();
  let last = performance.now(), fpsAcc = 0, fpsN = 0;
  const hideInRefl = [model.root, aj.zero, aj.astra, ghost.root, rival.root, fx.soft.pts, fx.fire.pts, gates.group, gates.beam, ...weather.objects];
  function frame(now) {
    requestAnimationFrame(frame);
    // The first animation callback can be timestamped before the synchronous boot frame.
    let dt = clamp((now - last) / 1000, 0, 0.05); last = Math.max(last, now);
    if(bay.open){bay.frame(dt);return}
    if(aj.editor.active){
      input.pressed.length=0;time+=dt;aj.workshopFrame(dt,time,save.set.quality);return;
    }
    // Keep polling gamepad edges while paused so Start can also resume.
    if (mode === 'play' && (paused || brief)) input.read(dt, false);
    // keys
    for (const k of input.pressed) {
      if(k==='KeyJ'){openBay();if(bay.open)return}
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
        if(!$('overlay').hidden){if(['Tab','Escape','KeyP'].includes(k))mapView();continue}
        if(k==='KeyT'){toMenu();continue}
        if(k==='KeyB'&&game.ev.id==='alps'){openWorkshop();return}
        if(k==='Tab'&&game.ev.id==='alps'){mapView();continue}
        if(k==='KeyI')$('pDash').click();
        if(!paused&&game.state==='fly'&&game.ev.id==='alps'){
          if(['KeyQ','KeyF','KeyX','KeyV','Digit1','Digit2','Digit3','Enter'].includes(k))wake();
          if(k==='Enter')game.vt=Math.max(game.vt,37);
          if(k==='KeyV'||(k==='KeyC'&&aj.fx.tracking)){aj.fx.toggle(camera,camMode==='cockpit'?0:.176);continue}
          if(k==='KeyF'&&!aj.fx.tracking)aj.fx.fire(camera,0,camMode==='cockpit'?0:.176);
        }
        if (k==='Escape' && game.state==='finished') { toMenu(); continue; }
        if (k === 'KeyV' && (paused || game.state === 'finished')) { startReplay(); continue; }
        if (k === 'Escape' || k === 'KeyP') { if ($('help').classList.contains('on')) $('help').classList.remove('on'); else setPause(!paused); }
        if (k === 'KeyR') startEvent(game.ev.id);
        if (!paused && game.state==='fly') {
          if (k==='KeyG' && game.bike.mx) game.style.assist=!game.style.assist;
          if (k==='KeyE' && !game.style.jump(game)) hud.message('',game.bike.mx ? tr('זינוק ברכיבה נמוכה מעל 36 קמ״ש','Jump near the ground above 36 km/h') : tr('זינוק זמין במוטוקרוס','Jump is available in MX'),1.25);
          if (/^Digit[123]$/.test(k)) game.style.pose(game,Number(k.at(-1)));
        }
        if (k === 'KeyQ' && !paused) game.toggleAcro();
        if (k === 'KeyC') { post.first = true; camMode = CAMS[(CAMS.indexOf(camMode) + 1) % CAMS.length]; camInit = false; }
        if (k === 'KeyH') {
          if (!paused) setPause(true);
          $('help').classList.toggle('on');
        }
        if ((k === 'Enter' || k === 'PadA') && game.state === 'finished') startEvent(game.ev.id);
      }
    }
    input.pressed.length = 0;
    // The poster covers the entire canvas. Let the GPU rest until a launch or film.
    if (mode === 'menu' && !story) return;
    const stepping = rp && rp.film && rp.film.step && !rp.wrap;     // a film is being made: every frame is 1/60 s of it, however long it took
    if (stepping) { dt = 1 / FPS; audio.tapeT = rp.film.time; }
    if (!paused && !brief && !(rp && rp.hold) && !(stepping && rp.film.full)) {
      const realDt = dt;
      let ctl = lastCtl;
      if (rp) dt = replayStep(realDt);
      else {
        ctl = auto ? auto.update() : input.read(dt, !save.set.direct && !game.sim.fcs.acro && game.state === 'fly');
        lastCtl = ctl;
        if(standby&&(ctl.turn||ctl.pitch||ctl.strafe||ctl.throttle||ctl.boost||ctl.brake||ctl.fire||ctl.cut))wake();
        if(game.ev.id==='alps'&&ctl.fire&&!aj.fx.tracking)aj.fx.fire(camera,0,camMode==='cockpit'?0:.176);
        ctl.noFloor=!!save.set.manual&&!game.ev.medals&&!game.bike.mx;
        if(!standby)game.update(dt, ctl);
        if (mode === 'play'&&!standby) rec.push(dt, lean);
        onEvents();
        lean += ((game.bike.mx ? game.sim.fcs.turn : ctl.turn || 0) - lean) * Math.min(1, dt * 5);
      }
      time += dt; U.uTime.value = time;
      const b = game.bike, alive = game.state !== 'crashed';
      syncUnder(b.p);                                   // (a replay writes the bike's place without the game's rules running)
      model.update(b, time, lean, dt);
      // the ghosts: the record being raced (a friend's from a challenge link, else my own best), and my own best beside a friend's
      const fly = mode === 'play' && game.state === 'fly', gp = fly ? game.ghostAt(game.total) : null;
      const own = racing ? (fly && myBest && myBest.ghost ? game.ghostAt(game.total, myBest.ghost) : null) : gp;
      rival.root.visible = !!(racing && gp); if (racing && gp) rival.setPose(gp);
      ghost.root.visible = !!own; if (own) ghost.setPose(own);
      fx.update(dt, b, game.sim.windW, alive);
      if (!aj.active&&T.under === null) fauna.update(dt, b.p, alive ? b.v : ZERO3);      // (nobody grazing above hears a bike in the tunnel)
      water.wash.set(fx.washPos[0], fx.washPos[1], 6, fx.washStrength);
      targets.update(time, rp ? (k) => !rp.popped.has(k) : (k) => !game.cps0[k].popped, rp || game.state === 'finished' ? null : game.nextCp, rp ? rp.flying : game.gun.shots);
      gates.update(game, time); gates.matDisc.visible = !rp; if (rp || deep > 0.02) gates.beam.visible = false;      // the beacon and the glass of the next ring are for the rider, not for the film
      if(!aj.active)castle.update(time, game.sim.windW, camera.position, renderer.getDrawingBufferSize(tmpV2).y, camera.fov);
      audio.engine(b, alive && mode !== 'menu' && (!aj.active||!!rp), camera.position.distanceTo(model.root.position), rp ? !!rp.o.on : camMode === 'cockpit');
      if (mode === 'play') {
        if (b.abLock && Math.floor(time * 4) % 2 === 0 && ctl.boost) hud.warn(t('warn.heat'));
        else if (b.stall > 0.6 && b.airspeed > 30) hud.warn(t('warn.stall'));
        else if (b.fuel < 8 && Math.floor(time * 2) % 2 === 0) hud.warn(t('warn.fuel'));
      }
      aj.f.sync(game);
      updateCamera(dt);
      aj.camera(camera,dt,time,camMode,rp,save.set.bike);
      model.head.visible=rp ? !rp.o.on : camMode!=='cockpit';
      dt = realDt;
      if(!aj.active)tunnel.update(camera, b, qrot(b.q, [1, 0, 0]));
      deep = aj.active?0:tunnel.depth([camera.position.x, camera.position.y, camera.position.z]);
      const roof = aj.active?0:Math.max(deep, indoor([camera.position.x, camera.position.y, camera.position.z])), wNow = game.sim.windW;
      weather.update(dt, camera, wNow, roof, renderer.getDrawingBufferSize(tmpV2).y);
      audio.weather(save.set.weather === 'rain' ? 1 - 0.7 * roof : 0, Math.hypot(wNow[0], wNow[1], wNow[2]) * (1 - 0.6 * roof), mode !== 'menu');
    }
    // ---- render ----
    aj.placeBike(time,camMode,rp,save.set.bike);
    aj.land.u.windScale.value=[0,1,2.6,4][game.windLevel]??1;
    const b = game.bike;
    if(aj.active){
      aj.render(camera,(paused||brief||rp?.hold)?0:dt,time,camMode,save.set,rp,standby);
    }else{
    const und = T.under; T.under = null;              // what grows and grazes is placed on the real ground, wherever the bike is
    terrain.mat.uniforms.uBikeShadow.value.set(...b.p,game.state==='crashed'?0:1);
    updateAlpine(time,b.p,qual.forest);
    updateTerrain(camera); updateForest(camera, qual.forest); herds.update(camera, 1500 * qual.forest); flora.update(camera, qual.forest);
    T.under = und;
    sky.position.copy(camera.position); sky.updateMatrix();
    // shadow frustum follows the bike
    const film = !!rp || camMode === 'cine', s = sunInfo.sun, fx0 = b.p[0], fy0 = b.p[1], fz0 = b.p[2];
    sun.target.position.set(fx0, fy0, fz0); sun.position.set(fx0 + s[0] * 400, fy0 + s[1] * 400, fz0 + s[2] * 400); sun.target.updateMatrixWorld();
    // no daylight under the earth: what lights the bike there is the lamp of the tunnel (render/tunnel.js)
    const dk = tunnel.depth(b.p);
    sun.intensity = s[1] > 0.02 ? Math.PI * (1 - dk) : 0; hemi.intensity = Math.PI * 0.75 * (1 - 0.94 * dk); scene.environmentIntensity = 0.55 * (1 - 0.9 * dk);
    if (qual.refl) renderReflection(renderer, scene, camera, hideInRefl, (v) => { updateTerrain(v, 2.5); });
    else water.lakes[0].material.uniforms.uHasRefl.value = 0;
    updateTerrain(camera);
    renderer.setRenderTarget(post.main); renderer.clear(); renderer.render(scene, camera);
    if (sun.shadow.map) { U.uShadowMap.value = sun.shadow.map.texture; U.uShadowMat.value.copy(sun.shadow.matrix); U.uShadowOn.value = 1; }
    flash = Math.max(0, flash - dt * 0.5);
    post.finish(camera, s, { blur: film ? 0.3 : save.set.steady ? 0 : Math.min(0.55, 0.006 / Math.max(dt, 0.001)), speed: save.set.steady ? 0 : clamp((b.airspeed - 35) / 80, 0, 1) * (film ? 0 : 1) + b.abOut * (film ? 0 : 0.3), time, exposure: lerp(exposure, 1.15, deep), flash: Math.min(0.6, flash + Math.max(0, fx.flashT - 0.42) * 6), rays: rays * (1 - deep) });
    }
    if (rp && rp.film && !rp.wrap && !(stepping && rp.film.full)) { rp.film.grab(Math.max(1 - (rp.t - rec.t0) / 0.5, 1 - (rec.t1 - rp.t) / 0.6, 0)); if (rp.last) endFilm(); }
    if(!paused&&!rp){
      hud.update(dt,game,camera,viewW,viewH,camMode);
      aj.hud.draw(aj.active,game);
      $('heatLine').firstElementChild.style.width=(100*b.heat)+'%';
      $('heatLine').hidden=b.heat<.08;
      $('score').hidden=game.score<1;
    }
    // adaptive resolution
    fpsAcc += dt; fpsN++;
    if (fpsAcc > 1.5) {
      const fps = fpsN / fpsAcc; game.fps = fps; fpsAcc = 0; fpsN = 0;
      if (!Q.has('fixed')) {
        if (fps < 44 && dynScale > 0.6) { dynScale = Math.max(0.6, dynScale - 0.1); resize(); } else if (fps > 58 && dynScale < 1) { dynScale = Math.min(1, dynScale + 0.05); resize(); }
      }
    }
  }

  // ---------------- ?tune: the numbers of the ride, as sliders ----------------
  if (Q.has('tune')) {
    const TKEY = 'astrajet1.feel';
    try { Object.assign(FEEL, JSON.parse(localStorage.getItem(TKEY)) || {}); } catch { /* nothing saved */ }
    const rows = [['stick', 'עיכוב המוט (שנ\')', 0.02, 0.2, 0.01], ['rollRate', 'קצב גלגול', 1.5, 6, 0.1], ['rollAcc', 'תאוצת גלגול', 5, 30, 1], ['yawRate', 'קצב סבסוב', 1, 3.5, 0.1], ['yawAcc', 'תאוצת סבסוב', 2, 14, 0.5],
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
  const first = chal ? chal.ev : Q.get('event')||(Q.has('demo')?'glacier':null)||(!Q.has('menu')&&!Q.has('story')&&!badLink?'alps':null);
  if (first && [...EVENTS, FREE, MX, ALPS].some((e) => e.id === first)) { startEvent(first); if (Q.has('demo')&&game.ev.medals) { auto = new Autopilot(game); game.stateT = 0.01; } }
  if (badLink) showBadLink(badLink);
  if(Q.has('garage'))openBay(Q.get('garage'));
  frame(performance.now());
  await load(1, '');
  $('load').classList.add('off');
  if (Q.has('story')) runStory(+Q.get('story') || 0, Q.get('story') === 'first');
  addEventListener('pointerdown', () => audio.start(), { once: true }); addEventListener('keydown', () => audio.start(), { once: true });
  window.game = game; window.astrajet1=Object.assign(aj,{game,renderer,viewCamera:camera,reset:i=>{aj.f.start=i;startEvent('alps')}});
  Object.defineProperties(aj,{standby:{get:()=>standby},paused:{get:()=>paused}});
  window.dbg = {aj, get story() { return story; }, fauna, get herds() { return herds; }, get flora() { return flora; }, scene, camera, renderer, post, setCam: (m) => { camMode = m; camInit = false; }, free: (x, y, z, lx, ly, lz, f = 55) => { camMode = 'free'; camera.position.set(x, y, z); camera.up.set(0, 1, 0); camera.lookAt(lx, ly, lz); fov = f; }, hud: (on) => hud.show(on), applyTime, get mode() { return mode; }, startEvent, startReplay, stopReplay, rec, flights, openHistory, get rp() { return rp; }, U, sun };
}
if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
boot().catch((e) => { const el = $('err'); el.style.display = 'block'; el.textContent += (e.stack || e) + '\n'; console.error(e); });
