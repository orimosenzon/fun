// ציור העולם: מפה, מבנים, יחידות, ערפל ולילה. קורא את מצב המשחק ולא משנה אותו.
import { GEO } from './geo.js';
import { ATLAS, PAGES } from './atlas.js';
import { COMPANIES, REGIONS } from './data.js';
import { RID } from './sim.js';
const img = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(Error('לא נטען: ' + src)); i.src = src; });
const TOP = 96, W = GEO.W, H = GEO.H, CE = Math.cos(38 * Math.PI / 180), SE = Math.sin(38 * Math.PI / 180);
const hash = n => { let x = Math.sin(n * 127.1 + 11.7) * 43758.5453; return x - Math.floor(x); };
const PLANTS = { usa: ['plant_gas', 'plant_nuclear', 'plant_solar'], eu: ['plant_wind', 'plant_nuclear'], china: ['plant_nuclear', 'plant_solar', 'plant_gas'], india: ['plant_solar', 'plant_gas'], russia: ['plant_gas', 'plant_nuclear'], saudi: ['plant_solar'] };
export const plantArt = r => PLANTS[r][0];
const HQ = Object.fromEntries(GEO.cities.filter(c => c.hq).map(c => [c.hq, c]));
export const hqAt = r => HQ[r];
const GENEVA = { x: 3725, y: 1010 };

export class View {
  constructor(cv) { this.cv = cv; this.g = cv.getContext('2d', { alpha: false }); this.cam = { x: 2600, y: 1150, z: .34, tx: 2600, ty: 1150, tz: .34 }; this.t = 0; this.gloom = 0; this.fogA = {}; this.slot = new Map(); this.used = {}; this.puffs = []; this.sel = null; this.hover = null; this.flash = []; this.resize(); }
  async load(tick) {
    const names = [0, 1, 2, 3].map(i => `img/world_${i}.webp`).concat(...Array.from({ length: PAGES }, (_, i) => [`img/sprites_${i}.webp`, `img/lights_${i}.webp`])); let n = 0;
    const r = await Promise.all(names.map(s => img(s).then(i => { tick?.(++n / names.length); return i; })));
    // גרסאות מוקטנות, כדי שהמפה תישאר חלקה במבט רחוק
    const shrink = (i, k) => { const c = document.createElement('canvas'); c.width = i.width * k; c.height = i.height * k; const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(i, 0, 0, c.width, c.height); return c; };
    this.tiles = r.slice(0, 4).map(i => { const h = shrink(i, .5); return [i, h, shrink(h, .5)]; });
    this.day = []; this.night = []; for (let i = 0; i < PAGES; i++) { const a = r[4 + i * 2], b = r[5 + i * 2]; const ha = shrink(a, .5), hb = shrink(b, .5); this.day.push([a, ha, shrink(ha, .5)]); this.night.push([b, hb, shrink(hb, .5)]); }
    this.clouds = Array.from({ length: 5 }, (_, i) => cloud(i)); this.paths = {};
    for (const r of RID) { const p = new Path2D(); for (const q of GEO.regions[r].polys) { q.forEach((v, i) => i ? p.lineTo(...v) : p.moveTo(...v)); p.closePath(); } this.paths[r] = p; this.fogA[r] = 1; const sl = GEO.regions[r].slots, step = r === 'russia' ? 9 : 4; this.puffs.push(...sl.filter((_, i) => i % step === 0).map((s, i) => ({ r, x: s[0], y: s[1], k: 1 + hash(i + r.length * 9) * .7, c: i % 5, ph: hash(i * 3 + 1) * 6.28 }))); }
    this.route = GEO.sea.map(p => { const L = [0]; for (let i = 1; i < p.length; i++) L.push(L[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1])); return { p, L, len: L.at(-1) }; });
    this.air = Array.from({ length: 9 }, (_, i) => this.newFlight(i));
  }
  newFlight(i) { const c = GEO.cities, a = c[Math.floor(hash(this.t + i * 7.3) * c.length)], b = c[Math.floor(hash(this.t * 1.7 + i * 3.1 + 5) * c.length)]; return { a, b: a === b ? c[(c.indexOf(a) + 5) % c.length] : b, u: this.t ? 0 : hash(i) }; }
  resize() { const d = this.dpr = Math.min(2, window.devicePixelRatio || 1); this.w = innerWidth; this.h = innerHeight; this.cv.width = this.w * d; this.cv.height = this.h * d; this.minZ = Math.max(this.w / W, this.h / (H - TOP)); }
  clampCam() { const c = this.cam; c.tz = Math.max(this.minZ, Math.min(1.9, c.tz)); const hw = this.w / 2 / c.tz, hh = this.h / 2 / c.tz; c.tx = Math.max(hw, Math.min(W - hw, c.tx)); c.ty = Math.max(TOP + hh, Math.min(H - hh + (this.pad || 0) / c.tz, c.ty)); }
  pan(dx, dy) { const c = this.cam; c.tx -= dx / c.z; c.ty -= dy / c.z; c.x = c.tx; c.y = c.ty; this.clampCam(); c.x = c.tx; c.y = c.ty; }
  zoom(f, mx = this.w / 2, my = this.h / 2) { const c = this.cam, wx = c.tx + (mx - this.w / 2) / c.tz, wy = c.ty + (my - this.h / 2) / c.tz; c.tz *= f; c.tz = Math.max(this.minZ, Math.min(1.9, c.tz)); c.tx = wx - (mx - this.w / 2) / c.tz; c.ty = wy - (my - this.h / 2) / c.tz; this.clampCam(); }
  focus(x, y, z) { const c = this.cam; if (z) c.tz = z; c.tx = x; c.ty = y + (this.pad || 0) * .4 / c.tz; this.clampCam(); }
  toWorld(mx, my) { const c = this.cam; return [c.x + (mx - this.w / 2) / c.z, c.y + (my - this.h / 2) / c.z]; }
  regionAt(mx, my) { const [x, y] = this.toWorld(mx, my); for (const r of RID) { const h = HQ[r]; if (Math.abs(x - h.x) < 75 && y < h.y + 40 && y > h.y - 110) return r; } this.g.setTransform(1, 0, 0, 1, 0, 0); for (const r of RID) if (this.g.isPointInPath(this.paths[r], x, y)) return r; return null; }
  hit(mx, my) { for (let i = (this.hits || []).length - 1; i >= 0; i--) { const h = this.hits[i]; if (Math.abs(mx - h.x) < h.w && my > h.y - h.h && my < h.y + h.w * .5) return h; } return null; }
  slotOf(r, b) { let s = this.slot.get(b.id); if (s) return s; const u = this.used[r] ||= 0, L = GEO.regions[r].slots; if (u >= L.length) return null; s = L[u]; this.used[r]++; this.slot.set(b.id, s); return s; }
  reset() { this.slot.clear(); this.used = {}; for (const r of RID) this.fogA[r] = 1; }
  spr(name, x, y, k, a = 1, list = this.q) { const s = ATLAS[name]; if (s) list.push([y, name, x, y, k, a]); }
  blit(name, x, y, k, a, src) {
    const s = ATLAS[name], c = this.cam, z = c.z * k, sx = (x - c.x) * c.z + this.w / 2 - s[5] * z, sy = (y - c.y) * c.z + this.h / 2 - s[6] * z, w = s[3] * z, h = s[4] * z;
    if (sx > this.w || sy > this.h || sx + w < 0 || sy + h < 0) return false; const px = z * this.dpr, l = px > .62 ? 0 : px > .31 ? 1 : 2, d = 1 << l; this.g.globalAlpha = a; this.g.drawImage(src[s[0]][l], s[1] / d, s[2] / d, s[3] / d, s[4] / d, sx, sy, w, h); return true;
  }
  // נקודה על מודל (ביחידות המודל) לפיקסלים במסך
  model(name, X, Y, k, x, y, z) { const s = ATLAS[name], c = this.cam; return [(X + (x - z) * .7071 * s[7] * k - c.x) * c.z + this.w / 2, (Y - (y * CE - (x + z) * .7071 * SE) * s[7] * k - c.y) * c.z + this.h / 2]; }

  draw(s, dt, speed) {
    const { g, cam: c, dpr } = this; this.t += dt; const e = 1 - Math.exp(-dt * 9); c.x += (c.tx - c.x) * e; c.y += (c.ty - c.y) * e; c.z += (c.tz - c.z) * e;
    const danger = s ? Math.max(s.cult, s.tension, s.mis, s.panic * .8, (78 - s.regions.usa.jobs) * 1.8) / 100 : 0; this.gloom += ((s?.ended ? .85 : Math.max(0, danger - .2) * 1.05) - this.gloom) * Math.min(1, dt * .6); const gl = Math.min(.82, this.gloom);
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.globalAlpha = 1; g.globalCompositeOperation = 'source-over'; g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'medium'; g.fillStyle = '#1f5f8c'; g.fillRect(0, 0, this.w, this.h);
    const l = c.z * dpr > .62 ? 0 : c.z * dpr > .31 ? 1 : 2, tw = W / 4; for (let i = 0; i < 4; i++) { const x = (i * tw - c.x) * c.z + this.w / 2; if (x > this.w || x + tw * c.z < 0) continue; g.drawImage(this.tiles[i][l], x, -c.y * c.z + this.h / 2, tw * c.z + .7, H * c.z); }
    const world = () => g.setTransform(dpr * c.z, 0, 0, dpr * c.z, dpr * (this.w / 2 - c.x * c.z), dpr * (this.h / 2 - c.y * c.z)), screen = () => g.setTransform(dpr, 0, 0, dpr, 0, 0);
    world(); for (const r of new Set([this.hover, this.sel].filter(Boolean))) { g.globalAlpha = r === this.sel ? .16 : .08; g.fillStyle = '#ffe08a'; g.fill(this.paths[r]); g.globalAlpha = r === this.sel ? .95 : .5; g.strokeStyle = '#ffd34d'; g.lineWidth = (r === this.sel ? 2.2 : 1.4) / c.z; g.stroke(this.paths[r]); }
    screen(); if (!s) { this.q = []; this.hits = []; for (const q of GEO.cities) this.spr(q.s, q.x, q.y, q.k * .5); this.flush(0); this.sky(0, dt); return; }
    this.q = []; this.hits = []; this.lab = []; const B = Math.max(1, Math.min(1.7, Math.pow(.55 / c.z, .5))), own = [], fogged = [], units = [], t = this.t;
    // ספינות
    this.route.forEach((R, i) => { const stop = s.chip > 0 && (i === 4 || i === 5); for (let k = 0; k < 3; k++) { const v = (stop ? R.len * (.35 + k * .12) : t * 5 + k * R.len * .66 + i * 137) % (R.len * 2), d = v > R.len ? 2 * R.len - v : v; let j = 1; while (j < R.L.length - 1 && R.L[j] < d) j++; const f = (d - R.L[j - 1]) / (R.L[j] - R.L[j - 1]), a = R.p[j - 1], b = R.p[j], x = a[0] + (b[0] - a[0]) * f, y = a[1] + (b[1] - a[1]) * f, q = v > R.len ? -1 : 1; this.spr('ship' + dir8((b[0] - a[0]) * q, (b[1] - a[1]) * q), x, y, .42 * B); } });
    for (const q of GEO.cities) { if (q.un && s.council >= 3) { this.spr('geneva', q.x, q.y, .62 * B); continue; } this.spr(q.s, q.x, q.y, q.k * .5 * Math.min(1.35, B), 1, own); }
    if (s.council) this.spr('geneva', GENEVA.x, GENEVA.y, (.3 + s.council * .06) * B, 1, own);
    const robots = [], drones = [];
    for (const r of RID) {
      const R = s.regions[r], h = HQ[r]; this.fogA[r] += ((R.laws.transparency ? 0 : 1) - this.fogA[r]) * Math.min(1, dt * .8); let np = 0;
      for (const b of R.buildings) { const p = this.slotOf(r, b); if (!p) continue; const mine = b.owner === s.player, L = mine ? own : fogged, done = b.left <= 0, k = .23 * B;
        const n = !done ? 'site' : b.type === 'datacenter' ? (b.at < 26 ? 'dc1' : b.at < 52 ? 'dc2' : 'dc3') : b.type === 'plant' ? PLANTS[r][np++ % PLANTS[r].length] : b.type;
        this.spr(n, p[0], p[1], k * (n === 'dc3' ? .9 : 1), R.laws.ban && done && b.type === 'datacenter' ? .5 : 1, L);
        const sx = (p[0] - c.x) * c.z + this.w / 2, sy = (p[1] - c.y) * c.z + this.h / 2; if (sx > -80 && sy > -80 && sx < this.w + 80 && sy < this.h + 90) { this.hits.push({ x: sx, y: sy, w: 32 * k / .23 * c.z, h: 40 * k / .23 * c.z, b, r }); this.lab.push([sx, sy, b, mine, k * c.z, this.fogA[r]]); }
        if (done && b.type === 'robotfab') robots.push([p, b]); if (done && b.type === 'dronefab') drones.push([p, b, s.companies[b.owner].arms]); if (done && (n === 'plant_gas' || n === 'plant_nuclear')) this.smoke(n, p[0], p[1], k, b.id, dt); }
      const mad = Math.max((80 - R.jobs) / 9, (s.panic - 42) / 14); for (let i = 0; i < Math.min(5, mad); i++) this.spr('crowd', h.x + [-62, 66, -40, 48, 0][i], h.y + [34, 30, 58, 62, 76][i], .46 * B, 1, units);
      if (s.cult >= 45 && REGIONS[r].weight * 100 > 30 - s.cult * .3) this.spr('prophet', h.x + 92, h.y + 26, (.28 + s.cult / 400) * B, 1, own);
      if (s.tension > 40 && REGIONS[r].weight > .06) for (let i = 0; i < (s.tension - 25) / 25; i++) this.spr('battery', h.x - 96 - i * 40, h.y + 24 + i * 26, .27 * B, 1, units);
    }
    robots.slice(-14).forEach(([p, b], j) => { for (let i = 0; i < 5; i++) { const a = t * .12 + i * 1.257 + j, x = p[0] + Math.cos(a) * (38 + i * 4) * B, y = p[1] + Math.sin(a) * 22 * B + 6; this.spr(`robot${1 + Math.floor(t * 3 + i) % 2}_${dir4(-Math.sin(a), Math.cos(a))}`, x, y, .34 * B, 1, units); } });
    this.q.push(...fogged); this.flush(gl); this.fog(dt); this.q = own; this.flush(gl); this.q = units; this.flush(gl);
    // כתם סגול סביב התנועה של הנביא
    if (s.cult > 14) { g.globalCompositeOperation = 'screen'; for (const r of RID) { const h = HQ[r], x = (h.x - c.x) * c.z + this.w / 2, y = (h.y - c.y) * c.z + this.h / 2, q = (70 + s.cult * 4.2) * c.z * (1 + .05 * Math.sin(t * 1.3 + h.x)); const G = g.createRadialGradient(x, y, 0, x, y, q); G.addColorStop(0, `rgba(168,92,230,${Math.min(.55, s.cult / 150)})`); G.addColorStop(1, 'rgba(120,60,200,0)'); g.globalAlpha = 1; g.fillStyle = G; g.save(); g.translate(0, y * .38); g.scale(1, .62); g.fillRect(x - q, y - q, q * 2, q * 2); g.restore(); } g.globalCompositeOperation = 'source-over'; }
    // רחפנים באוויר
    this.q = []; drones.slice(-10).forEach(([p, , war], j) => { for (let i = 0; i < 4; i++) { const a = t * .5 + i * 1.57 + j; this.spr(war ? 'quad_war' : 'quad', p[0] + Math.cos(a) * 52 * B, p[1] - 22 + Math.sin(a * 1.3) * 22 * B, .27 * B); } });
    if (s.tension > 34) { const ks = ['usa', 'china', 'russia', 'eu', 'india', 'saudi'], n = Math.min(16, (s.tension - 30) / 3.5); for (let i = 0; i < n; i++) { const h = HQ[ks[i % 6]], a = t * .16 + i * 2.4, R = 130 + i * 9; this.spr('uav' + dir8(-Math.sin(a), Math.cos(a) * .62), h.x + Math.cos(a) * R, h.y + Math.sin(a) * R * .6 - 40, .4 * B); } }
    this.flush(gl); this.sky(gl, dt); this.badges(s); this.effects(dt);
  }
  flush(gl) { const g = this.g; this.q.sort((a, b) => a[0] - b[0]); const vis = this.q.filter(q => this.blit(q[1], q[2], q[3], q[4], q[5], this.day)); g.globalAlpha = 1; if (gl > .02) { this.glow ||= []; this.glow.push(...vis); } }
  smoke(n, X, Y, k, id, dt) { const g = this.g; (this.smk ||= []).push([n, X, Y, k, id]); }
  fog(dt) {
    const { g, cam: c, t } = this; for (const p of this.puffs) { const a = this.fogA[p.r]; if (a < .02) continue; const k = p.k * c.z * .62, x = (p.x + Math.sin(t * .05 + p.ph) * 26 + (1 - a) * 160 * Math.cos(p.ph) - c.x) * c.z + this.w / 2, y = (p.y - 14 + Math.cos(t * .04 + p.ph) * 8 - c.y) * c.z + this.h / 2, im = this.clouds[p.c], w = im.width * k, h = im.height * k; if (x + w / 2 < 0 || y + h / 2 < 0 || x - w / 2 > this.w || y - h / 2 > this.h) continue; g.globalAlpha = a * (.5 + .1 * Math.sin(t * .3 + p.ph)); g.drawImage(im, x - w / 2, y - h / 2, w, h); } g.globalAlpha = 1;
  }
  sky(gl, dt) {
    const { g, cam: c, t } = this;
    for (const [n, X, Y, k, id] of this.smk || []) { const vents = n === 'plant_gas' ? [[.55, 1.45, -.75], [.83, 1.45, -.75], [1.11, 1.45, -.75]] : [[-.75, 1.35, -.6], [.25, 1.35, -.72]]; for (const v of vents) { const [x, y] = this.model(n, X, Y, k, ...v), R = (n === 'plant_gas' ? 5 : 11) * k / .3 * c.z; if (x < -60 || y < -80 || x > this.w + 60 || y > this.h + 60) continue; for (let i = 0; i < 5; i++) { const u = (t * .16 + i / 5 + hash(id + v[0])) % 1; g.globalAlpha = .55 * (1 - u) * Math.min(1, u * 6); g.fillStyle = n === 'plant_gas' ? '#cfcac2' : '#fbfdfe'; g.beginPath(); g.ellipse(x + u * u * R * 3.2, y - u * R * 5.5, R * (.55 + u * 1.5), R * (.45 + u * 1.2), 0, 0, 7); g.fill(); } } } this.smk = []; g.globalAlpha = 1;
    this.q = []; this.air.forEach((f, i) => { const d = Math.hypot(f.b.x - f.a.x, f.b.y - f.a.y); f.u += dt * 26 / d; if (f.u >= 1) { this.air[i] = this.newFlight(i); return; } const x = f.a.x + (f.b.x - f.a.x) * f.u, y = f.a.y + (f.b.y - f.a.y) * f.u, up = Math.min(1, Math.min(f.u, 1 - f.u) * 6); this.blit('plane' + dir8(f.b.x - f.a.x, f.b.y - f.a.y), x, y - 60 * up, .5 * Math.max(1, Math.min(1.6, Math.pow(.55 / c.z, .5))), .95, this.day); });
    if (gl > .02) { g.globalAlpha = 1; g.globalCompositeOperation = 'multiply'; const m = v => Math.round(255 * (1 - gl) + v * gl); g.fillStyle = `rgb(${m(38)},${m(44)},${m(104)})`; g.fillRect(0, 0, this.w, this.h); g.globalCompositeOperation = 'lighter'; for (const q of this.glow || []) this.blit(q[1], q[2], q[3], q[4], Math.min(1, gl * 1.5), this.night); g.globalCompositeOperation = 'source-over'; } this.glow = []; g.globalAlpha = 1;
  }
  badges(s) {
    const g = this.g; g.textAlign = 'center'; g.textBaseline = 'middle';
    for (const [x, y, b, mine, k, fog] of this.lab) { const z = k / .25, a = mine ? 1 : 1 - fog * .55; g.globalAlpha = a; const top = y - 52 * z; if (z > .2) { g.fillStyle = '#e9eef0'; g.fillRect(x - .7, top, 1.4, 22 * z); g.fillStyle = COMPANIES[b.owner].color; const f = Math.sin(this.t * 3 + b.id) * 1.2; g.beginPath(); g.moveTo(x, top); g.quadraticCurveTo(x + 7 * z, top + f, x + 15 * z, top + 1); g.lineTo(x + 15 * z, top + 9 * z); g.quadraticCurveTo(x + 7 * z, top + 9 * z + f, x, top + 9 * z); g.fill(); if (mine) { g.strokeStyle = '#fff3c9'; g.lineWidth = 1.2; g.stroke(); } }
      if (b.left > 0) { const w = Math.max(20, 40 * z), u = 1 - b.left / b.total; g.fillStyle = 'rgba(8,30,44,.85)'; g.fillRect(x - w / 2 - 1, y + 14 * z, w + 2, 6); g.fillStyle = '#ffc83d'; g.fillRect(x - w / 2, y + 14 * z + 1, w * u, 4); } }
    g.globalAlpha = 1; if (this.cam.z > .3) { g.font = '600 13px Assistant, sans-serif'; g.lineJoin = 'round'; for (const q of GEO.cities) if (q.n && (this.cam.z > .5 || q.hq || q.un)) { const x = (q.x - this.cam.x) * this.cam.z + this.w / 2, y = (q.y + 46 * q.k - this.cam.y) * this.cam.z + this.h / 2 + 8; if (x < 0 || y < 0 || x > this.w || y > this.h) continue; g.lineWidth = 4; g.strokeStyle = 'rgba(9,34,50,.8)'; g.strokeText(q.n, x, y); g.fillStyle = '#fff6dc'; g.fillText(q.n, x, y); } }
  }
  pulse(r, color) { const h = HQ[r]; if (h) this.flash.push({ x: h.x, y: h.y, u: 0, color }); }
  effects(dt) { const { g, cam: c } = this; this.flash = this.flash.filter(f => (f.u += dt * .55) < 1); for (const f of this.flash) { const x = (f.x - c.x) * c.z + this.w / 2, y = (f.y - c.y) * c.z + this.h / 2; for (const o of [0, .18]) { const u = f.u - o; if (u <= 0) continue; g.globalAlpha = (1 - u) * .9; g.strokeStyle = f.color; g.lineWidth = 5 * (1 - u) + 1; g.beginPath(); g.ellipse(x, y, u * 420 * c.z + 14, u * 250 * c.z + 8, 0, 0, 7); g.stroke(); } } g.globalAlpha = 1; }
}
const dir8 = (dx, dy) => { const X = dx + dy / SE, Z = -dx + dy / SE; return ((Math.round(Math.atan2(X, Z) / (Math.PI / 4)) % 8) + 8) % 8; };
const dir4 = (dx, dy) => { const X = dx + dy / SE, Z = -dx + dy / SE; return ((Math.round((Math.atan2(X, Z) - Math.PI / 4) / (Math.PI / 2)) % 4) + 4) % 4; };
function cloud(n) { const w = 420, h = 230, c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d'); for (const [col, dy, a] of [['120,140,165', 16, .10], ['214,226,236', 3, .16], ['255,255,255', -10, .2]]) for (let i = 0; i < 46; i++) { const u = hash(i + n * 53), v = hash(i * 2.7 + n * 19), x = w * (.2 + .6 * u), y = h * (.36 + .3 * v) + dy, r = 26 + 44 * hash(i * 5.1 + n) * (1 - Math.abs(u - .5) * 1.1); const G = g.createRadialGradient(x, y, 0, x, y, r); G.addColorStop(0, `rgba(${col},${a})`); G.addColorStop(.6, `rgba(${col},${a * .55})`); G.addColorStop(1, `rgba(${col},0)`); g.fillStyle = G; g.fillRect(x - r, y - r, r * 2, r * 2); } return c; }
// תמונה קטנה של ציור, ללחצנים ולאירועים
export function thumb(view, name, w, h, zoom = 1) { const s = ATLAS[name], c = document.createElement('canvas'), d = Math.min(2, window.devicePixelRatio || 1); c.width = w * d; c.height = h * d; c.style.width = w + 'px'; c.style.height = h + 'px'; const g = c.getContext('2d'), k = Math.min(c.width / s[3], c.height / s[4]) * zoom; g.imageSmoothingQuality = 'high'; g.drawImage(view.day[s[0]][0], s[1], s[2], s[3], s[4], (c.width - s[3] * k) / 2, (c.height - s[4] * k) / 2, s[3] * k, s[4] * k); return c; }
