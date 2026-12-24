// הבמאי של סרטון ההדגמה: מפעיל את המשחק האמיתי בתוך iframe, עם שעון וירטואלי. render.py קורא ל-tick לכל פריים.
import { COMPANY, SEED } from './plan.js';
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
const run = (play, months, secs, keep, stop) => { ff = { play, per: months / secs, acc: 0, keep: keep || [], stop, n: 0 }; }; // months בתוך secs שניות
const fast = async (play, to, secs, keep, stop) => { const s = G.G$.s; run(play, to - s.t, secs, keep, stop); await until(() => !ff || s.t >= to - .06); ff = null; };
// ---- כתוביות: לפי פסוקים, בקצב הדיבור
let caps = [];
function chunks(t) { const parts = t.match(/[^.?!:]+[.?!:]?/g).map(x => x.trim()).filter(Boolean), out = []; for (const p of parts) { if (p.length > 92) { const c = p.split(/(?<=,) /); let b = ''; for (const x of c) { if (b && (b + ' ' + x).length > 80) { out.push(b); b = x; } else b = b ? b + ' ' + x : x; } out.push(b); } else if (out.length && (out.at(-1) + ' ' + p).length <= 72) out[out.length - 1] += ' ' + p; else out.push(p); } return out; }
let script, dur;
async function scene(id, acts, { pad = .45, lead = 0 } = {}) {
  await wait(lead); const x = script.find(q => q.id === id), d = dur[id], c = chunks(x.text), n = c.reduce((a, b) => a + b.length + 6, 0); let t = T; caps = c.map(k => { const q = [t, k]; t += d * (k.length + 6) / n; return q; }); log('say', id);
  const end = T + d + pad; await acts(d); if (T < end) await wait(end - T); caps = [];
}
const map = (x, y, z) => { G.V.focus(x, y, z); }; // תנועת המצלמה של המשחק עצמו
const slow = k => { G.V._k = k; };
const dismiss = async () => { if (!D.querySelector('#modal').hidden) throw Error('חלון פתוח שלא תוכנן: ' + D.querySelector('#modal h2')?.textContent); };
const closeEvent = async i => { await click(`#modal [data-o="${i}"]`, .9); };
// ---- התסריט
async function movie() {
  const s = () => G.G$.s;
  overTo = over = 1; $('#black').innerHTML = ''; overTo = 0;
  await scene('intro', async d => { await wait(5.2); ring('.pickc'); await wait(3); ring(); });
  await scene('pick', async () => { await click(`[data-c=${COMPANY}]`, 1); await wait(1.1); const old = G.Math.random; G.Math.random = () => SEED / 1e9 + 1e-12; await click('[data-a=new]', .9); G.Math.random = old; await wait(.3); if (s().player !== COMPANY || s().rng === undefined) throw Error('לא התחיל'); G.G$.set('speed', 0); });
  await click('#modal [data-a=close]', .7); G.G$.set('speed', 0); G.G$.refresh();
  await scene('map', async () => { map(3560, 1020, 1.05); await wait(3.2); map(4900, 1080, .5); await wait(2.6); map(3560, 1020, .8); });
  await scene('teams', async d => {
    shot('#lab', 1.75, 0, -110); await wait(.5); ring('#lab .card'); const tm = i => `#lab .tm:nth-of-type(${i})`; await wait(.6); for (let i = 1; i <= 4; i++) { ring(tm(i)); await wait([1.5, 1.7, 2.1, 2.3][i - 1]); } ring();
    await click('[data-k=psafety]', .6); await wait(.5); await click('[data-k=mproduct]', .5); await click('[data-k=pbenefit]', .5);
  });
  await scene('build', async () => { shot('#d3', 1.5, 60, -90); await wait(2.6); await click('[data-k=bplant]', .8); shot(); map(3540, 1000, 1.05); await wait(2); });
  await scene('fog', async () => { shot(); map(6440, 1120, .8); await wait(3.6); await wait(3.2); shot('#lab .card:nth-of-type(2)', 1.9, 0, 40); ring('#lab .card:nth-of-type(2) .g:nth-of-type(2)'); await wait(4.6); });
  ring(); map(3560, 1000, .72);
  await scene('law', async () => {
    shot('#d2', 1.4, 0, -110); await wait(.9); for (let i = 0; i < 9 && !s().regions.eu.laws.transparency; i++) { await click('[data-k=ltransparency]', i ? .15 : .7); if (s().regions.eu.laws.transparency) break; await fast(plan.idle, s().t + 1.1, .5); }
    if (!s().regions.eu.laws.transparency) throw Error('החוק לא עבר'); log('note', 'חוק ' + s().t.toFixed(1)); shot(); map(3560, 960, .9); await wait(2.6);
  });
  const C = plan.S.COUNCIL, ready = n => () => s().council === n && plan.S.councilReady(s()) && s().companies[COMPANY].money > C[n].cost;
  await scene('years', async d => { map(4300, 1080, .42); await fast(plan.good, 70, d * 2, [], ready(0)); log('note', 'אמנה ' + s().t.toFixed(1)); if (!ready(0)()) throw Error('אין אמנה'); });
  await scene('treaty', async () => { shot('#d1', 1.6, 0, -60); ring('[data-k=council]'); await wait(2.4); await click('[data-k=council]', .8); ring(); shot(); await wait(4); });
  await scene('race', async () => { shot('#race', 1.6, 0, 130); await wait(.5); ring('#race'); await wait(4.2); });
  ring();
  shot(); map(3600, 1000, .6); await wait(.3);
  await fast(plan.good, 80, 1.3 * 40 / 6, ['good'], () => s().queue.length); await wait(.5); log('note', 'תרופות ' + s().t.toFixed(1));
  await scene('medicine', async () => { shot('#modal .dlg', 1.25); await wait(3); await closeEvent(0); }); shot(); map(3600, 1000, .7);
  await fast(plan.good, 80, 12, ['cyber'], () => s().queue.length); await wait(.5);
  await scene('cyber', async () => { shot('#modal .dlg', 1.25); await wait(5.2); await closeEvent(0); }); shot(); map(1500, 1100, .6);
  await fast(plan.good, 90, 14, ['goal'], () => s().queue.length); await wait(.5); log('note', 'מטרה ' + s().t.toFixed(1));
  await scene('goal', async () => { shot('#modal .dlg', 1.2); await wait(3.4); ring('#modal [data-o="0"]'); await wait(1); ring('#modal [data-o="1"]'); await wait(1.3); ring(); await wait(2.7); await closeEvent(3); }); shot(); map(4300, 1080, .42);
  await fast(plan.good, 90, 14, ['govern'], ready(2)); log('note', 'ממשל ' + s().t.toFixed(1)); map(3000, 1050, .6);
  await click('[data-k=council]', .9); await wait(.6);
  await scene('govern', async () => { shot('#modal .dlg', 1.25); await wait(3.6); ring('#modal [data-o="1"]'); await wait(2.4); ring(); await closeEvent(0); await wait(.4); shot(); }); map(3560, 1000, .5);
  await fast(plan.good, 130, 22, [], () => s().ended); await wait(.7); log('note', 'סוף ' + s().ended.id + ' ' + s().t.toFixed(1)); if (s().ended.id !== 'prosperity') throw Error('סוף אחר');
  await scene('end', async () => { cur.o = 0; shot('#modal .dlg', 1.12, 0, -30); await wait(3.4); shot('#chart', 1.45); ring('#chart'); await wait(1); }, { pad: 1 }); ring();
  // אותו עולם, אותה חברה, רק מירוץ
  overTo = 1; await wait(.6); shot(); D.querySelector('#modal [data-a=again]').click(); G.G$.begin(plan.S.newGame(COMPANY, SEED)); G.G$.set('speed', 0); map(4300, 1080, .42); await wait(.5); overTo = 0;
  await scene('bad', async d => { run(plan.bad, 44, 4.4); await until(() => s().t >= 44); ff = null; map(6440, 1120, .55); run(plan.bad, 18, 7.4); await wait(3.6); map(3560, 1000, .6); await until(() => s().ended); ff = null; await wait(.8); shot('#modal .dlg', 1.12, 0, -30); await wait(1.6); });
  log('note', 'סוף ' + s().ended.id); if (s().ended.id !== 'beloved') throw Error('סוף אחר ' + s().ended.id); shot('#chart', 1.4); await wait(2.6);
  $('#black').innerHTML = '<h1>עתיד האנושות</h1><p>עכשיו תורכם</p>'; overTo = 1; await wait(.4);
  await scene('outro', async () => { }, { pad: 1.6 });
}
// ---- שעון
function anims(doc, dt) { for (const a of doc.getAnimations()) { try { if (a.playState === 'finished') continue; a.pause(); const end = a.effect.getComputedTiming().endTime, t = (a.currentTime || 0) + dt * 1000; if (t >= end) a.finish(); else a.currentTime = t; } catch { } } }
let done = false, fail = null;
window.tick = async dt => {
  T += dt;
  if (ff) { const s = G.G$.s; ff.acc += ff.per * dt; let q = 0; while (ff && ff.acc >= .1 && !s.ended) { if (ff.stop?.()) { ff = null; break; } ff.acc -= .1; plan.step(s, ff.play, ff.keep); q++; if (s.queue.length) { ff = null; break; } } if (q) G.G$.refresh(); if (s.ended) ff = null; }
  for (let k = 0; k < 6; k++) { const now = waits.filter(w => typeof w[0] === 'function' ? w[0]() : w[0] <= T + 1e-6); if (!now.length) break; waits = waits.filter(w => !now.includes(w)); now.forEach(w => w[1]()); await new Promise(r => G.__native.setTimeout(r, 0)); }
  G.__tick(dt * 1000); anims(D, dt);
  const e = 1 - Math.exp(-dt * 4.2); for (const k of ['x', 'y', 'z']) cam[k] += (camTo[k] - cam[k]) * e;
  const z = cam.z, hx = W / 2 / z, hy = H / 2 / z, x = Math.max(hx, Math.min(W - hx, cam.x)), y = Math.max(hy, Math.min(H - hy, cam.y)); $('#cam').style.transform = z < 1.002 ? 'none' : `scale(${z}) translate(${-(x - hx)}px,${-(y - hy)}px)`;
  if (curTo) { const u = Math.min(1, (T - curTo.t0) / curTo.s), v = ease(u); cur.x = curTo.x0 + (curTo.x - curTo.x0) * v; cur.y = curTo.y0 + (curTo.y - curTo.y0) * v; if (u >= 1) curTo = null; }
  const c = $('#cur'); c.style.transform = `translate(${cur.x - 5}px,${cur.y - 3}px) scale(${1 / Math.sqrt(z)})`; c.style.transformOrigin = '5px 3px'; c.style.opacity = +c.style.opacity + (cur.o - +c.style.opacity) * .2;
  rip += dt * 2.4; const R = $('#rip'); R.style.left = cur.x + 'px'; R.style.top = cur.y + 'px'; R.style.opacity = rip < 1 ? 1 - rip : 0; R.style.transform = `scale(${.3 + Math.min(1, rip) * .8})`;
  const rg = $('#ring'), re = ringEl && el(ringEl); ringO += ((re ? 1 : 0) - ringO) * .22; rg.style.opacity = ringO; if (re) { const b = re.getBoundingClientRect(); Object.assign(rg.style, { left: b.left - 6 + 'px', top: b.top - 6 + 'px', width: b.width + 12 + 'px', height: b.height + 12 + 'px' }); }
  badge = D.querySelector('#modal').hidden ? badge + ((ff && cam.z < 1.05 ? 1 : 0) - badge) * .15 : 0; $('#badge').style.opacity = badge; over += Math.sign(overTo - over) * Math.min(Math.abs(overTo - over), dt * 2.2); $('#black').style.opacity = over;
  let k = ''; for (const q of caps) if (q[0] <= T) k = q[1]; if ($('#cap').textContent !== k) $('#cap').textContent = k;
  if (fail) throw fail; const ev = events; events = []; return { T, done, ev, t: G.G$.s?.t };
};
window.setup = async (sc, du) => {
  script = sc; dur = du; F.src = '../../index.html'; await new Promise(r => F.onload = r); G = F.contentWindow; D = F.contentDocument; while (!G.ready) await new Promise(r => setTimeout(r, 100)); await D.fonts.ready; await document.fonts.ready;
  // אותו מודול מנוע שהמשחק טען, מתוך ה-iframe, כדי שהמצב יהיה משותף
  plan = await G.eval("import('/tools/demo/plan.js').then(m=>({good:m.good,bad:m.bad,idle:m.idle,step:m.step,S:G$.S}))"); const st = D.createElement('style'); st.textContent = ':focus-visible{outline:none!important}'; D.head.append(st); G.__virtual(); await new Promise(r => setTimeout(r, 200)); movie().then(() => done = true, e => fail = e); return true;
};
