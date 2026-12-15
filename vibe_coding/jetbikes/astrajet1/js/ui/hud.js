// Heads-up display (DOM overlay) and the mini-map.
import { lineZ,startX,finishX,moves,lips } from '../sim/mx.js';
import { T } from '../sim/terrain.js';
import { G, FUEL0, ENG, SIDE_MAX } from '../sim/bike.js';
import { V_MAX } from '../sim/fcs.js';
import { len, yprOf, qrot } from '../sim/vmath.js';
import { GUN } from '../sim/gun.js';
import { t, esc, evName } from '../i18n.js';

const $ = (id) => document.getElementById(id);
export const fmtTime = (t) => { const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s < 10 ? '0' : ''}${s.toFixed(2)}`; };

export class Hud {
  constructor() {
    this.el = $('hud'); this.msgT = 0; this.warnT = 0; this.acc = 0;
    this.mapC = document.querySelector('#raceMap canvas'); this.mapG = this.mapC.getContext('2d');
    this.base = this.makeMap();
  }
  makeMap() {
    const n = T.n, s = 2, w = (n - 1) / s, c = document.createElement('canvas'); c.width = c.height = w;
    const g = c.getContext('2d'), img = g.createImageData(w, w), H = T.H, lakes = T.lakes;
    for (let j = 0; j < w; j++) for (let i = 0; i < w; i++) {
      const k = j * s * n + i * s, h = H[k];
      const sh = Math.max(0, Math.min(1, 0.62 + ((H[k] - H[k + s]) * 0.6 + (H[k] - H[k + s * n]) * 0.5) / (T.cell * s)));
      let col = h < 1500 ? [58, 92, 50] : h < 2100 ? [96, 104, 68] : h < 2380 ? [118, 114, 106] : [226, 232, 240];
      const x = -T.half + i * s * T.cell, z = -T.half + j * s * T.cell;
      for (const L of lakes) if (h < L.level && x > L.x0 && x < L.x1 && z > L.z0 && z < L.z1) col = [44, 120, 150];
      const q = (j * w + i) * 4; img.data[q] = col[0] * (0.35 + 0.8 * sh); img.data[q + 1] = col[1] * (0.35 + 0.8 * sh); img.data[q + 2] = col[2] * (0.35 + 0.8 * sh); img.data[q + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    g.strokeStyle = '#3d93b8'; g.lineWidth = 1.5;
    for (const r of T.meta.rivers) { g.beginPath(); r.pts.forEach((p, i) => { const x = (p[0] + T.half) / (T.cell * s), y = (p[2] + T.half) / (T.cell * s); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke(); }
    g.fillStyle = '#ffffff';
    for (const p of Object.values(T.meta.pads)) { g.beginPath(); g.arc((p[0] + T.half) / (T.cell * s), (p[2] + T.half) / (T.cell * s), 2.5, 0, 7); g.fill(); }
    return c;
  }
  show(on) { this.el.classList.toggle('on', on); }
  // chal: a friend's record being raced from a challenge link, { name, time, mine } (game.best is then the friend's; mine is my own)
  setEvent(game, chal = null) {
    const ev = game.ev, m = ev.medals, mine = chal ? chal.mine : game.best;
    let h = `<b>${evName(ev)}</b><br>`;
    if (m) h += `<span class="m"><i class="medal g3"></i> <span class="num">${fmtTime(m[0])}</span></span><span class="m"><i class="medal g2"></i> <span class="num">${fmtTime(m[1])}</span></span><span class="m"><i class="medal g1"></i> <span class="num">${fmtTime(m[2])}</span></span><br>`;
    if (chal) h += `<span class="rival">${t('hud.chal')}, ${chal.name ? esc(chal.name) : t('chal.anon')}: <span class="num">${fmtTime(chal.time)}</span></span><br>`;
    if (mine) h += `${t('hud.best')}<span class="num">${fmtTime(mine.time)}</span>`;
    else if (m) h += t('hud.noBest');
    $('evt').innerHTML = h;
    $('top').style.display = m ? '' : 'none'; $('score').style.display = m ? 'none' : '';
    $('delta').textContent = '';
  }
  message(text, sub = '', dur = 1.6) { const e = $('msg'); e.innerHTML = text + (sub ? `<small>${sub}</small>` : ''); e.classList.add('on'); this.msgT = dur; }
  warn(text) { const e = $('warn'); e.textContent = text; e.classList.add('on'); this.warnT = 0.5; }
  crash(reason) { this.message('💥', t('reason.' + reason), 2.2); }
  delta(d) {
    const e = $('delta');
    if (d === null || d === undefined) { e.textContent = ''; return; }
    e.textContent = (d <= 0 ? '−' : '+') + Math.abs(d).toFixed(2); e.className = 'num ' + (d <= 0 ? 'good' : 'bad');
    e.style.opacity = 1; clearTimeout(this._dt); this._dt = setTimeout(() => (e.style.opacity = 0), 2600);
  }
  hint(html) { $('hint').innerHTML = html || ''; }

  update(dt, game, cam, viewW, viewH, cameraMode) {
    const tape = $('heading');
    tape.hidden = cameraMode !== 'cockpit';
    if (!tape.hidden) {
      const heading = (450 - yprOf(game.bike.q)[0] * 180 / Math.PI) % 360;
      const centre = Math.round(heading / 10);
      tape.firstElementChild.style.transform = 'translateX(' + (centre * 10 - heading) * 5 + 'px)';
      if (this.heading !== centre) {
        this.heading = centre;
        tape.firstElementChild.innerHTML = Array.from({length:9}, (_,i) => {
          const n = (centre + i - 4 + 36) % 36;
          return '<span>' + (['N','E','S','W'][n/9] || String(n*10).padStart(3,'0')) + '</span>';
        }).join('');
      }
      tape.lastElementChild.textContent = String(Math.round(heading)%360).padStart(3,'0') + '°';
    }
    if (this.msgT > 0 && (this.msgT -= dt) <= 0) $('msg').classList.remove('on');
    if (this.warnT > 0 && (this.warnT -= dt) <= 0) $('warn').classList.remove('on');
    const b = game.bike;
    // next check-point arrow (every frame, it has to be smooth)
    const cp = game.nextCp, ar = $('arrow');
    const marker = $('pathMark'), range = $('range');
    marker.style.display = range.style.display = 'none';
    // Ground-track vector, including crosswind and side-slip, projected through
    // the current camera. A short horizon keeps parallax small near a gate.
    const speed = len(b.v);
    if (game.state === 'fly' && speed > 8 && !game.ev.gun) {
      const seconds = cp ? Math.min(2, Math.hypot(...cp.p.map((u,i) => u-b.p[i])) / speed) : 2;
      const at = cam.worldToScreen(...b.p.map((u,i) => u + b.v[i] * seconds));
      if (seconds * speed > 9 && !at.behind && Math.abs(at.x)<0.94 && Math.abs(at.y)<0.86) {
        marker.style.display = 'block';
        marker.style.left = (1 + at.x) * 50 + '%';
        marker.style.top = (1 - at.y) * 50 + '%';
        marker.style.opacity = Math.min(0.82, (speed-8)/12);
      }
    }
    if (cp && (game.state === 'fly' || game.state === 'countdown')) {
      const v = cam.worldToScreen(cp.p[0], cp.p[1] + (cp.type === 'land' ? 2 : 0), cp.p[2]);
      const dist = Math.hypot(cp.p[0] - b.p[0], cp.p[1] - b.p[1], cp.p[2] - b.p[2]);
      const off = v.behind || Math.abs(v.x) > 0.92 || Math.abs(v.y) > 0.88;
      if (!off && cp.type !== 'target' && dist > 42) {
        const offset = cp.r * viewH / (2 * dist * Math.tan(cam.fov * Math.PI / 360)) + 22;
        const y = (1-v.y) * viewH / 2 - offset;
        if (y > 94 && offset < viewH * 0.3) {
          range.style.display = 'block';
          range.style.left = (1+v.x) * 50 + '%'; range.style.top = y + 'px';
          range.textContent = dist > 999 ? (dist/1000).toFixed(1)+' km' : Math.round(dist)+' m';
        }
      }
      if (off) {
        let x = v.x, y = v.y; if (v.behind) { x = -x; y = -y; if (Math.abs(x) < 0.2 && Math.abs(y) < 0.2) y = -1; }
        const k = 0.86 / Math.max(Math.abs(x), Math.abs(y), 1e-3); x *= k; y *= k;
        ar.style.opacity = 1; ar.style.left = (x * 0.5 + 0.5) * viewW + 'px'; ar.style.top = (-y * 0.5 + 0.5) * viewH + 'px';
        ar.firstElementChild.style.transform = `rotate(${Math.atan2(-y, x) * 180 / Math.PI + 45}deg)`;
        ar.lastElementChild.textContent = dist > 999 ? (dist / 1000).toFixed(1) + ' km' : dist.toFixed(0) + ' m';
      } else ar.style.opacity = 0;
    } else ar.style.opacity = 0;

    // the gun: where the barrel points 300 m out, and a mark on every balloon still up
    const gun = game.gunOn && game.state === 'fly', aim = $('aim'), marks = $('tmarks').children;
    aim.style.opacity = gun ? 1 : 0;
    let nm = 0;
    if (gun) {
      const f = qrot(b.q, [1, 0, 0]), v = cam.worldToScreen(b.p[0] + f[0] * 300, b.p[1] + f[1] * 300, b.p[2] + f[2] * 300);
      if (v.behind) aim.style.opacity = 0; else { aim.style.left = (v.x * 0.5 + 0.5) * viewW + 'px'; aim.style.top = (-v.y * 0.5 + 0.5) * viewH + 'px'; }
      aim.classList.toggle('wait', game.gun.cool > 0 || b.abLock);
      aim.style.setProperty('--load', (1 - game.gun.cool / GUN.period).toFixed(2));
      for (let k = game.cp; k < game.cps.length && nm < marks.length; k++) {
        const c = game.cps[k]; if (c.type !== 'target') continue;
        const s = cam.worldToScreen(c.p[0], c.p[1], c.p[2]); if (s.behind || Math.abs(s.x) > 1 || Math.abs(s.y) > 1) continue;
        const d = Math.hypot(c.p[0] - b.p[0], c.p[1] - b.p[1], c.p[2] - b.p[2]); if (d > 650 && k !== game.cp) continue;       // far ones would only clutter the view
        const m = marks[nm++];
        m.style.display = 'block'; m.style.left = (s.x * 0.5 + 0.5) * viewW + 'px'; m.style.top = (-s.y * 0.5 + 0.5) * viewH + 'px';
        m.firstElementChild.textContent = d.toFixed(0);
      }
    }
    for (; nm < marks.length; nm++) marks[nm].style.display = 'none';

    this.acc += dt; if (this.acc < 0.066) return; this.acc = 0;
    const V = len(b.v);
    $('kmh').textContent = (V * 3.6).toFixed(0);
    $('agl').textContent = Math.max(0, b.agl).toFixed(b.agl < 20 ? 1 : 0);
    $('vs').textContent = (b.v[1] >= 0 ? '+' : '') + b.v[1].toFixed(0);
    $('gg').textContent = (Math.hypot(b.acc[0], b.acc[1] + G, b.acc[2]) / G).toFixed(1);
    const vmax = V_MAX + 30;
    $('vt').firstElementChild.style.width = Math.min(100, V / vmax * 100) + '%';
    $('vt').lastElementChild.style.left = Math.max(0, Math.min(100, game.vt / vmax * 100)) + '%';
    for (let i = 0; i < 4; i++) $('e' + i).style.height = Math.min(100, b.L[i] / 20) + '%';
    $('e4').style.height = Math.min(100, b.R / (ENG.tmax * (1 + ENG.abGain)) * 100) + '%'; $('e4').style.background = b.abOut > 0.3 ? 'linear-gradient(#bfe8ff,#7a6bff)' : '';
    for (let i = 0; i < 2; i++) {
      const e = $('s' + i), w = Math.min(50, Math.abs(b.sd[i]) / SIDE_MAX * 50);      // the bar grows the way the bike is pushed
      e.style.width = w + '%'; e.style.left = (b.sd[i] >= 0 ? 50 : 50 - w) + '%'; e.style.background = b.kick > 0.3 ? 'linear-gradient(90deg,#bfe8ff,#7a6bff)' : '';
    }
    // the wind right now: how hard, and which way it pushes (up = from behind)
    const w = game.sim.windW, ws = Math.hypot(w[0], w[2]), [yw] = yprOf(b.q);
    $('wnd').classList.toggle('on', game.windLevel > 0);
    $('wspd').textContent = (ws * 3.6).toFixed(0);
    $('wdir').style.transform = `rotate(${Math.atan2(w[0] * Math.sin(yw) + w[2] * Math.cos(yw), w[0] * Math.cos(yw) - w[2] * Math.sin(yw)) * 180 / Math.PI}deg)`;
    $('wdir').style.color = ws > 16 ? '#ff7d6b' : ws > 9 ? '#ffcf5a' : '';
    $('rpm').textContent = Math.round(b.eng.N * 100);
    $('nozA').setAttribute('transform', `rotate(${b.tilt * 180 / Math.PI})`);
    $('heat').firstElementChild.style.width = b.heat * 100 + '%'; $('heat').classList.toggle('lock', b.abLock);
    const fc = game.sim.fcs, ab = $('acroB');
    ab.classList.toggle('on', fc.acro && game.state === 'fly'); ab.classList.toggle('rec', fc.rec);
    if (fc.acro) ab.textContent = t(fc.rec ? 'acro.rec' : 'acro.badge');
    if (game.ev.medals) {
      $('timer').textContent = fmtTime(game.total);
      $('cpn').innerHTML = `${t(game.ev.gun ? 'hud.balloons' : 'hud.cp')} <span class="num">${Math.min(game.cp + 1, game.cps.length)} / ${game.cps.length}</span>` + (game.penalty ? ` · ${t('hud.penalty')} <span class="num">+${game.penalty}</span>` : '');
    } else $('score').innerHTML = `${Math.floor(game.score).toLocaleString('en')} ${t('hud.pts')}` + (game.combo > 1 ? ` · <span style="color:#ffc440">×${game.combo}</span>` : '');
    const style=game.style, strip=$('styleHUD');
    const message=[];
    if (b.mx) {
      const next=lips.find(x=>x>b.p[0]);
      message.push('MX '+(style.assist?'• ASSIST':'• MANUAL')+'  '+(style.finished?'FINISH':Math.max(0,Math.round((next??finishX)-b.p[0]))+' m'));
    }
    if (style.timer) message.push(moves[b.figure]+(style.queued?' › '+moves[style.queued]:''));
    else if (style.pending && !b.mx) message.push('↓ < 6 m');
    else if (b.mx && style.air>0) message.push(style.air.toFixed(1)+'s  •  1 / 2 / 3');
    if (style.pending) message.push('×'+style.chain+'  +'+style.pending);
    strip.textContent=message.join('   |   ');
    if(!game.ev.alpine)this.drawMap(game);
  }
  drawMap(game) {
    const g = this.mapG, W = this.mapC.width, b = game.bike, s = this.base.width / (2 * T.half);
    const span = 2600, px = (b.p[0] + T.half) * s, pz = (b.p[2] + T.half) * s, r = span * s / 2;
    g.fillStyle = '#10161d'; g.fillRect(0, 0, W, W);
    g.drawImage(this.base, px - r, pz - r, 2 * r, 2 * r, 0, 0, W, W);
    const k = W / span, tx = (x) => (x - b.p[0]) * k + W / 2, tz = (z) => (z - b.p[2]) * k + W / 2;
    if (b.mx) {
      g.beginPath();
      for(let x=startX;x<=finishX;x+=6) g.lineTo(tx(x),tz(lineZ(x)));
      g.strokeStyle='#ff7936'; g.lineWidth=5; g.stroke();
      g.fillStyle='#ffe278';
      for(const x of lips) g.fillRect(tx(x)-5,tz(lineZ(x))-5,10,10);
    }
    game.cps.forEach((c, i) => {
      if (i < game.cp) return;
      const x = tx(c.p[0]), y = tz(c.p[2]); if (x < -8 || y < -8 || x > W + 8 || y > W + 8) return;
      g.beginPath(); g.arc(x, y, i === game.cp ? 9 : 5, 0, 7);
      g.fillStyle = i === game.cp ? '#ffc440' : c.type === 'target' ? 'rgba(255,110,90,.95)' : 'rgba(120,225,255,.85)'; g.fill();
      if (c.type === 'land') { g.strokeStyle = '#fff'; g.lineWidth = 2; g.stroke(); }
    });
    const [yaw] = yprOf(b.q);
    g.save(); g.translate(W / 2, W / 2); g.rotate(-yaw);
    g.beginPath(); g.moveTo(15, 0); g.lineTo(-10, -9); g.lineTo(-5, 0); g.lineTo(-10, 9); g.closePath(); g.fillStyle = '#fff'; g.strokeStyle = '#000'; g.lineWidth = 2; g.stroke(); g.fill(); g.restore();
  }
}
