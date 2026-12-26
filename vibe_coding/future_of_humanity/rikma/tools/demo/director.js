// הבמאי של סרטון ההדגמה: מפעיל את המשחק האמיתי בתוך iframe, עם שעון וירטואלי. render.py קורא ל-tick לכל פריים.
import { SEED } from './plan.js';
const $ = q => document.querySelector(q), F = $('#game'), W = 1536, H = 768;
let T = 0, G, D, plan, S, waits = [], events = [], cam = { x: W / 2, y: H / 2, z: 1 }, camTo = { ...cam }, cur = { x: 900, y: 500, o: 0 }, curTo = null, ringEl = null, ringO = 0, rip = 9, ff = null, over = 0, overTo = 0, badge = 0;
const ease = u => u < .5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2;
const wait = s => new Promise(r => waits.push([T + s, r])), until = f => new Promise(r => waits.push([f, r])), log = (k, v) => events.push([+T.toFixed(3), k, v]);
const el = q => typeof q === 'string' ? D.querySelector(q) : q, box = q => { const e = el(q); if (!e) throw Error('אין ' + q); return e.getBoundingClientRect(); };
// ---- כלי הצילום
const shot = (q, z, dx = 0, dy = 0) => { if (!q) { camTo = { x: W / 2, y: H / 2, z: 1 }; return; } const r = Array.isArray(q) ? { left: q[0], top: q[1], width: 0, height: 0 } : box(q); camTo = { x: r.left + r.width / 2 + dx, y: r.top + r.height / 2 + dy, z }; };
const ring = q => { ringEl = q || null; };
async function moveTo(x, y, s = .8) { cur.o = 1; curTo = { x0: cur.x, y0: cur.y, x, y, t0: T, s }; await wait(s + .05); }
async function click(q, s = .8) {
  let r = box(q); await moveTo(r.left + r.width / 2, r.top + Math.min(r.height / 2, 60), s); const e = el(q); if (e.disabled) throw Error('כבוי: ' + q);
  r = e.getBoundingClientRect(); const x = r.left + r.width / 2, y = r.top + Math.min(r.height / 2, 60), hit = D.elementFromPoint(x, y); if (!e.contains(hit)) throw Error('מוסתר: ' + q + ' על ידי ' + (hit?.id || hit?.className)); rip = 0; log('click'); e.click(); await wait(.35);
}
const g = () => G.G, st = () => G.G.s;
// secs שניות בסרטון מריצות gameSecs שניות משחק, או עד שהתנאי מתקיים
async function fast(gameSecs, secs, stop, keep) { st().jumping = true; ff = { per: gameSecs / secs, acc: 0, end: st().t + gameSecs, stop, keep: keep || plan.KEEP }; await until(() => !ff); if (stop && !stop()) throw Error('התנאי לא התקיים עד ' + st().t.toFixed(0) + ' ' + JSON.stringify({ q: st().queue.map(q => q.id), end: st().ended, n: st().nations.map(n => [n.era, n.alive, !!n.ai, Object.keys(n.laws).join()]), lab: plan.S.own(st(), 0, 'lab'), mat: st().nations[0].res.mat | 0, know: st().nations[0].res.know | 0, block: plan.S.treatyBlock(st(), 0) })); }
const ptr = (type, x, y, button = 0) => { const c = D.querySelector('#world'); c.dispatchEvent(new G.PointerEvent(type, { clientX: x, clientY: y, button, buttons: type === 'pointerup' ? 0 : 1, pointerId: 1, pointerType: 'mouse', bubbles: true })); };
const at = (x, z) => g().V.screen(x, Math.max(0, g().V.height(x, z)), z);
// ---- כתוביות: לפי פסוקים, בקצב הדיבור
let caps = [];
function chunks(t) { const parts = t.match(/[^.?!:]+[.?!:]?/g).map(x => x.trim()).filter(Boolean), out = []; for (const p of parts) { if (p.length > 92) { const c = p.split(/(?<=,) /); let b = ''; for (const x of c) { if (b && (b + ' ' + x).length > 80) { out.push(b); b = x; } else b = b ? b + ' ' + x : x; } out.push(b); } else if (out.length && (out.at(-1) + ' ' + p).length <= 72) out[out.length - 1] += ' ' + p; else out.push(p); } return out; }
let script, dur;
async function scene(id, acts, { pad = .45, lead = 0 } = {}) {
  await wait(lead); const x = script.find(q => q.id === id), d = dur[id], c = chunks(x.text), n = c.reduce((a, b) => a + b.length + 6, 0); let t = T; caps = c.map(k => { const q = [t, k]; t += d * (k.length + 6) / n; return q; }); log('say', id);
  const end = T + d + pad; await acts(d); if (T < end) await wait(end - T); caps = [];
}
const look = (x, z, d) => g().V.center(x, z, d);
// ---- התסריט
let track = false;
async function place(type, wrong) {
  await click(`[data-do="place:${type}"]`, .7); const h = plan.S.towns(st(), 0)[0], q = plan.S.findSpot(st(), 0, type, h.x, h.z, 9); track = true;
  if (wrong) { const [a, b] = at(h.x, h.z); await moveTo(a, b, .9); await wait(wrong); }
  const [x, y] = at(q[0] + .5, q[1] + .5); await moveTo(x, y, .9); await wait(wrong ? 1.3 : .35); const n = plan.S.all(st(), 0, type); rip = 0; log('build'); ptr('pointerdown', x, y); ptr('pointerup', x, y); track = false; g().V.hover.type = null; await wait(.3); if (plan.S.all(st(), 0, type) !== n + 1) throw Error('לא נבנה ' + type);
}
const live = f => { plan.S.act.live = true; try { return f(); } finally { plan.S.act.live = false; } };
const uiClick = async (q, s) => { plan.S.act.live = true; await click(q, s); plan.S.act.live = false; };
async function movie() {
  const n0 = () => st().nations[0], own = (k) => plan.S.own(st(), 0, k), home = () => plan.S.towns(st(), 0)[0]; for (const k of ['discover', 'advance', 'law', 'propose', 'treaty', 'companion']) plan.hold.add(k);
  overTo = over = 1; $('#black').innerHTML = ''; overTo = 0;
  await scene('intro', async () => { await wait(4); });
  await scene('pick', async () => { for (let i = 3; i >= 0; i--) { ring(`[data-do="pick:${i}"]`); await wait(.8); } await click('[data-do="pick:0"]', .6); ring(); await click('[data-do=begin]', 1); await until(() => g()?.s); });
  D.querySelector('#guide').style.visibility = 'hidden'; const c = D.querySelector('#world'); c.setPointerCapture = () => { }; D.querySelector('#mini').setPointerCapture = () => { };
  await scene('move', async () => { const h = home(); look(h.x, h.z + 1, 30); await wait(3.4); look(h.x, h.z + 1, 16); await wait(2); look(h.x, h.z, 46); await wait(1.8); look(h.x + 6, h.z + 3, 32); await wait(1.4); });
  await scene('pause', async () => { const h = home(); look(h.x, h.z + 2, 24); shot('.ctl', 2, 120, 90); await click('[data-do=pause]', .7); await wait(2); await click('[data-do=pause]', .5); await wait(.8); shot(); });
  await scene('weave', async () => { shot('#weave', 1.75, 0, 0); await wait(3.4); const L = [...D.querySelectorAll('#weave svg g')].length; for (let i = 0; i < L; i++) { ring(`#weave svg g:nth-of-type(${i + 1})`); await wait(.75); } ring(); await wait(2.7); ring('#weave h3'); await wait(2.4); ring('#weave p'); await wait(3); ring(); });
  shot(); await scene('build', async () => { ring('#deck'); await wait(1.6); ring(); await wait(1); await place('field', 2.4); });
  await scene('more', async () => { await place('yard'); await place('school'); });
  { const h = home(); look(h.x, h.z + 3, 30); } await fast(150, 7, () => n0().res.know > 17 && own('school')); D.querySelector('[data-do="tab:disc"]') || g().panels();
  await scene('disc', async () => { await uiClick('[data-do="tab:disc"]', .7); await wait(.6); ring('[data-do="disc:seeds"]'); await wait(1); ring(); if (n0().res.know < plan.S.discCost(st(), 0, 'seeds')) throw Error('חסר ידע ' + n0().res.know); await uiClick('[data-do="disc:seeds"]', .7); await wait(1.2); }); shot();
  plan.hold.delete('discover'); await fast(260, 9, () => !plan.S.advanceBlock(st(), 0)); await wait(.3);
  await scene('era', async () => { shot('#weave', 1.6); await wait(1); ring('[data-do=advance]'); await wait(4.2); ring(); shot(); await wait(.7); st().jumping = false; await uiClick('[data-do=advance]', .7); }); await wait(.9); await click('#modal [data-do=close]', .7); plan.hold.delete('advance');
  await fast(70, 4, () => own('camp')); { n0().res.food = Math.max(n0().res.food, 60); }
  await scene('army', async () => {
    const all = st().units.filter(u => u.owner === 0), near = u => all.filter(v => Math.hypot(u.x - v.x, u.z - v.z) < 9), h0 = all.sort((a, b) => near(b).length - near(a).length)[0], us = near(h0), h = { x: h0.x, z: h0.z }; look(h.x + 1, h.z + 2, 32); await uiClick('[data-do="tab:army"]', .5); if (!plan.S.act.train(st(), 0, 'line')) await wait(.1); const e = D.querySelector('[data-do="train:line"]'); ring(e); await wait(.9); ring();
    const P = us.map(u => at(u.x, u.z)).filter(p => p[0] > 270 && p[0] < 1180 && p[1] > 90 && p[1] < 520), xs = P.map(p => p[0]), ys = P.map(p => p[1]); if (!P.length) throw Error('אין יחידות במסך'); const a = [Math.min(...xs) - 60, Math.min(...ys) - 55], b = [Math.max(...xs) + 60, Math.max(...ys) + 45];
    await moveTo(...a, .7); ptr('pointerdown', ...a); track = true; await moveTo(...b, .9); ptr('pointerup', ...b); track = false; await wait(1); const [x, y] = at(h.x + 5, h.z + 4); await moveTo(x, y, .7); rip = 0; log('click'); ptr('pointerdown', x, y, 2); ptr('pointerup', x, y, 2); await wait(1.4);
  }); g().DO.desel(); g().DO.tab('build');
  { const t = st().t, was = () => st().fx.some(f => f.k === 'shock' && f.t > t); plan.hold.delete('law'); look(home().x + 1, home().z + 4, 40); await fast(450, 8, was); log('note', 'משבר ' + st().t.toFixed(0)); }
  await scene('shock', async () => { await wait(1); shot('#weave', 1.6); await wait(7); shot(); }, { lead: .2 });
  await scene('years', async d => { const h = home(); look(h.x + 3, h.z + 4, 46); plan.hold.delete('law'); await fast(760, d + 5, () => st().marks.some(m => m.text.includes('בחר להצטרף'))); log('note', 'כפר ' + st().t.toFixed(0)); });
  plan.hold.add('law'); { const h = home(); look(h.x + 4, h.z + 6, 56); } await fast(600, 11, () => n0().era === 6, []); log('note', 'בינה ' + st().t.toFixed(0)); st().jumping = false; st().fx.push({ k: 'era', n: 0, t: st().t }); await wait(2.6); await click('#modal [data-do=close]', .7); await wait(.6);
  if (st().queue[0]?.id === 'goal') { await wait(2.2); await click('#modal [data-do="opt:3"]', .9); await wait(.3); }
  await fast(420, 8, () => own('lab') && st().nations.slice(1).some(n => n.alive && n.ai && !n.laws.transparency)); log('note', 'מעבדה ' + st().t.toFixed(0)); { const h = home(); look(h.x, h.z + 4, 32); }
  await scene('ai', async () => { shot('#globe', 1.8); await wait(2.4); ring('#globe .gauge'); await wait(1); ring('#globe .gauge:nth-of-type(2)'); await wait(.9); ring(); const r = [...D.querySelectorAll('#globe .race')].find(e => e.textContent.includes('?')); if (r) ring(`#globe .race[data-tip="${r.dataset.tip}"]`); else log('note', 'אין סימן שאלה!'); await wait(5); ring(); });
  await scene('lab', async () => { await click('[data-do="tab:lab"]', .6); shot('.stepper', 1.7, -260, -60); await wait(3.4); ring('.stepper'); await wait(1.2); ring(); await click('[data-do="share:safe:1"]', .6); await click('[data-do="share:safe:1"]', .3); }); shot();
  n0().res.know = Math.max(n0().res.know, 0); if (n0().res.know < 190) await fast(200, 5, () => n0().res.know > 190);
  await scene('laws', async () => { await click('[data-do="tab:laws"]', .6); await uiClick('[data-do="law:transparency"]', .8); if (!n0().laws.transparency) throw Error('החוק לא עבר'); await wait(.6); await uiClick('[data-do="tab:folk"]', .5); await wait(.3); const q = D.querySelector('[data-do^="propose:"][data-do$="transparency"]'); if (!q) log('note', 'אין למי להציע'); else { q.scrollIntoView({ inline: 'center' }); await uiClick(`[data-do="${q.dataset.do}"]`, .7); } });
  for (const k of ['law', 'propose']) plan.hold.delete(k); { const h = home(); look(h.x + 4, h.z + 5, 48); }
  await fast(260, 8, () => st().queue[0]?.id === 'fake'); await wait(.5); await scene('event', async () => { shot('#modal .sheet', 1.25); await wait(3.6); await click('#modal [data-do="opt:0"]', .8); await wait(.1); }); shot();
  const ready = () => !plan.S.treatyBlock(st(), 0) && n0().res.know > 145; if (!ready()) await fast(260, 6, ready);
  await scene('treaty', async () => { await click('[data-do="tab:folk"]', .5); await wait(.4); await uiClick('[data-do=treaty]', .8); log('note', 'אמנה ' + st().council); plan.hold.delete('treaty'); await wait(.2); { const [x, z] = g().V.houseSpot(); look(x, z + 2, 42); } g().DO.tab('build'); await fast(420, 7, () => st().queue[0]?.id === 'govern', ['govern']); }); await wait(1.2); await click('#modal [data-do="opt:0"]', .9); { const [x, z] = g().V.houseSpot(); look(x, z + .5, 28); } await wait(2.6); look(48, 48, 78);
  await fast(700, 9, () => st().ended, []); log('note', 'סוף ' + st().ended.id + ' ' + st().t.toFixed(0)); if (st().ended.id !== 'prosperity') throw Error('סוף אחר'); await until(() => D.querySelector('.sheet.end')); await wait(.2);
  await scene('end', async () => { cur.o = 0; shot('#modal .sheet', 1.1); await wait(3.2); ring('.chart'); await wait(2.4); ring('.tl'); await wait(2); ring(); }, { pad: .8 });
  $('#black').innerHTML = '<h1>רקמה</h1><p>עכשיו תורכם</p>'; overTo = 1; await wait(.4); await scene('outro', async () => { }, { pad: 1.4 });
}
// ---- שעון
function anims(doc, dt) { for (const a of doc.getAnimations()) { try { if (a.playState === 'finished') continue; a.pause(); const end = a.effect.getComputedTiming().endTime, t = (a.currentTime || 0) + dt * 1000; if (t >= end) a.finish(); else a.currentTime = t; } catch { } } }
let done = false, fail = null;
window.tick = async dt => {
  T += dt;
  if (ff) { const s = st(); ff.acc += ff.per * dt; while (ff && ff.acc >= .2) { if (ff.stop?.() || s.ended || s.t >= ff.end || ff.keep.includes(s.queue[0]?.id)) { ff = null; break; } ff.acc -= .2; plan.step(s, ff.keep); } }
  else if (window.G0?.s && st() && !st().ended) { const s = st(); if (s.queue.length && !plan.KEEP.includes(s.queue[0].id)) plan.me(s, 0); } // אירוע שהקריינות לא מזכירה
  for (let k = 0; k < 6; k++) { const now = waits.filter(w => typeof w[0] === 'function' ? w[0]() : w[0] <= T + 1e-6); if (!now.length) break; waits = waits.filter(w => !now.includes(w)); now.forEach(w => w[1]()); await new Promise(r => G.__native.setTimeout(r, 0)); }
  G.__tick(dt * 1000); anims(D, dt);
  const e = 1 - Math.exp(-dt * 4.2); for (const k of ['x', 'y', 'z']) cam[k] += (camTo[k] - cam[k]) * e;
  const z = cam.z, hx = W / 2 / z, hy = H / 2 / z, x = Math.max(hx, Math.min(W - hx, cam.x)), y = Math.max(hy, Math.min(H - hy, cam.y)); $('#cam').style.transform = z < 1.002 ? 'none' : `scale(${z}) translate(${-(x - hx)}px,${-(y - hy)}px)`;
  if (curTo) { const u = Math.min(1, (T - curTo.t0) / curTo.s), v = ease(u); cur.x = curTo.x0 + (curTo.x - curTo.x0) * v; cur.y = curTo.y0 + (curTo.y - curTo.y0) * v; if (track) ptr('pointermove', cur.x, cur.y); if (u >= 1) curTo = null; }
  const c = $('#cur'); c.style.transform = `translate(${cur.x - 5}px,${cur.y - 3}px) scale(${1 / Math.sqrt(z)})`; c.style.transformOrigin = '5px 3px'; c.style.opacity = +c.style.opacity + (cur.o - +c.style.opacity) * .2;
  rip += dt * 2.4; const R = $('#rip'); R.style.left = cur.x + 'px'; R.style.top = cur.y + 'px'; R.style.opacity = rip < 1 ? 1 - rip : 0; R.style.transform = `scale(${.3 + Math.min(1, rip) * .8})`;
  const rg = $('#ring'), re = ringEl && el(ringEl); ringO += ((re ? 1 : 0) - ringO) * .22; rg.style.opacity = ringO; if (re) { const b = re.getBoundingClientRect(); Object.assign(rg.style, { left: b.left - 6 + 'px', top: b.top - 6 + 'px', width: b.width + 12 + 'px', height: b.height + 12 + 'px' }); }
  badge = D.querySelector('#modal').hidden ? badge + ((ff && cam.z < 1.05 ? 1 : 0) - badge) * .15 : 0; $('#badge').style.opacity = badge; over += Math.sign(overTo - over) * Math.min(Math.abs(overTo - over), dt * 2.2); $('#black').style.opacity = over;
  let k = ''; for (const q of caps) if (q[0] <= T) k = q[1]; if ($('#cap').textContent !== k) $('#cap').textContent = k;
  if (fail) throw fail; const ev = events; events = []; return { T, done, ev, t: G.G?.s?.t };
};
window.setup = async (sc, du) => {
  script = sc; dur = du; F.src = '../../index.html?seed=' + (new URLSearchParams(location.search).get('seed') || SEED); await new Promise(r => F.onload = r); G = F.contentWindow; D = F.contentDocument; while (!G.menuReady) await new Promise(r => setTimeout(r, 100)); await D.fonts.ready; await document.fonts.ready;
  // אותו מודול מנוע שהמשחק טען, מתוך ה-iframe, כדי שהמצב יהיה משותף
  plan = await G.eval("import('/tools/demo/plan.js').then(m => ({ S: m.S, hold: m.hold, KEEP: m.KEEP, me: m.me, step: m.step }))"); window.G0 = { get s() { return G.G?.s; } }; G.localStorage.clear(); const css = D.createElement('style'); css.textContent = ':focus-visible{outline:none!important}'; D.head.append(css); G.__virtual(); await new Promise(r => setTimeout(r, 200)); movie().then(() => done = true, e => fail = e); return true;
};
