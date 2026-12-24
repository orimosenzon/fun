// Keyboard, mouse, gamepad and touch -> one control state. (What the mouse means is in sim/aim.js.)
import { easeKey } from '../sim/chase.js';
const clampW = (v) => Math.max(-300, Math.min(300, v));
export class Input {
  constructor() {
    this.keys = new Set(); this.pressed = [];        // key-down edges, drained by the game
    this.invert = false; this.touch = { turn: 0, pitch: 0, throttle: 0, strafe: 0, boost: false, brake: false, on: false };
    const typing = (e) => e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') && e.target.type !== 'range';   // a name being typed into a box is not flying
    addEventListener('keydown', (e) => {
      if (e.repeat || typing(e)) return;
      if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) e.preventDefault();
      this.keys.add(e.code); this.pressed.push(e.code);
    });
    addEventListener('keyup', (e) => { if (!typing(e)) this.keys.delete(e.code); });
    addEventListener('blur', () => this.keys.clear());
    this.padPrev = []; this.k = { turn: 0, pitch: 0, strafe: 0 }; this.hands = 'keys';
    // the mouse, once the page has it (pointer lock): pixels and clicks since the last frame
    this.mouse = { locked: false, dx: 0, dy: 0, wheel: 0, left: false, right: false, moved: 0 };
  }
  // The page takes the mouse while one flies, and gives it back at every menu. wanted(): is it to be taken
  // now? A browser only gives it to a click or a key, so it is asked for at those. onLost(): the rider
  // pressed Esc (the browser frees the mouse and swallows the key).
  enableMouse(el, wanted, onLost) {
    const m = this.mouse; this.mWanted = wanted; let ours = false, wait = 0;
    const got = () => document.pointerLockElement === el;
    const ask = async (e) => {
      if (m.locked || !wanted() || (e && e.target && e.target.closest && e.target.closest('#mute, #tune'))) return;
      // (without the acceleration of the desktop, where the browser can: the same movement is then always the same angle)
      try { await el.requestPointerLock({ unadjustedMovement: true }); } catch { try { await el.requestPointerLock(); } catch { wait = performance.now(); } }
    };
    this.freeMouse = () => { if (m.locked) { ours = true; document.exitPointerLock(); } };
    addEventListener('click', ask); addEventListener('keydown', (e) => { if (!e.repeat && e.code !== 'Escape') setTimeout(() => ask(), 0); });
    document.addEventListener('pointerlockchange', () => {
      const was = m.locked; m.locked = got(); m.dx = m.dy = m.wheel = 0; m.left = m.right = false;
      document.body.classList.toggle('mlock', m.locked);
      if (was && !m.locked && !ours) onLost();
      ours = false;
    });
    addEventListener('mousemove', (e) => {
      if (!m.locked) return;
      // (some browsers now and then report one wild jump, when the hidden cursor is put back: no hand does that)
      if (Math.abs(e.movementX) > 700 || Math.abs(e.movementY) > 700) return;
      m.dx += e.movementX; m.dy += e.movementY; m.moved++;
    });
    const btn = (e, v) => { if (!m.locked) return; e.preventDefault(); if (e.button === 0) m.left = v; else if (e.button === 2) m.right = v; else if (v && e.button === 1) this.pressed.push('KeyE'); if (e.button === 1) v ? this.keys.add('KeyE') : this.keys.delete('KeyE'); };
    addEventListener('mousedown', (e) => btn(e, true)); addEventListener('mouseup', (e) => btn(e, false));
    addEventListener('auxclick', (e) => { if (m.locked) e.preventDefault(); }); addEventListener('contextmenu', (e) => { if (m.locked) e.preventDefault(); });
    addEventListener('wheel', (e) => { if (!m.locked) return; e.preventDefault(); m.wheel -= clampW(e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY); }, { passive: false });
  }
  // what the mouse did since the last call
  takeMouse() { const m = this.mouse, o = { dx: m.dx, dy: m.dy, wheel: m.wheel, left: m.left, right: m.right }; m.dx = m.dy = m.wheel = 0; return o; }
  // ease: how long a key takes to full travel (FEEL.ease), dt: since the last frame
  read(dt = 0, ease = 0) {
    const k = (c) => this.keys.has(c);
    const c = {
      turn: (k('ArrowRight') ? 1 : 0) - (k('ArrowLeft') ? 1 : 0),
      pitch: ((k('ArrowDown') ? 1 : 0) - (k('ArrowUp') ? 1 : 0)) * (this.invert ? -1 : 1),
      strafe: (k('KeyD') ? 1 : 0) - (k('KeyA') ? 1 : 0),
      throttle: (k('KeyW') ? 1 : 0) - (k('KeyS') ? 1 : 0),
      boost: k('Space'), brake: k('ShiftLeft') || k('ShiftRight') || k('KeyB'), fire: k('KeyF') || k('KeyX'),
    };
    c.stick = c.turn !== 0 || c.pitch !== 0;                  // is a hand on the arrows (or on a pad)? Then the mouse waits
    for (const a of ['turn', 'pitch', 'strafe']) c[a] = this.k[a] = easeKey(this.k[a], c[a], ease, dt);
    // gamepad: left stick turn / pitch, right stick x side-step, triggers throttle, A boost, B brake
    const gp = navigator.getGamepads ? [...navigator.getGamepads()].find((g) => g && g.connected) : null;
    if (gp) {
      const dz = (v) => (Math.abs(v) < 0.12 ? 0 : (v - Math.sign(v) * 0.12) / 0.88);
      const tx = dz(gp.axes[0] || 0), ty = dz(gp.axes[1] || 0), sx = dz(gp.axes[2] || 0);
      if (tx) c.turn = tx; if (ty) c.pitch = ty * (this.invert ? -1 : 1) * -1 * -1; if (sx) c.strafe = sx; if (tx || ty) c.stick = true;
      const rt = gp.buttons[7] ? gp.buttons[7].value : 0, lt = gp.buttons[6] ? gp.buttons[6].value : 0;
      if (rt > 0.05 || lt > 0.05) c.throttle = rt - lt;
      if (gp.buttons[0] && gp.buttons[0].pressed) c.boost = true;
      if (gp.buttons[1] && gp.buttons[1].pressed) c.brake = true;
      if (gp.buttons[5] && gp.buttons[5].pressed) c.fire = true;
      const edge = (i, code) => { const p = gp.buttons[i] && gp.buttons[i].pressed; if (p && !this.padPrev[i]) this.pressed.push(code); this.padPrev[i] = p; };
      edge(3, 'KeyC'); edge(2, 'KeyR'); edge(9, 'Escape'); edge(0, 'PadA'); edge(4, 'KeyQ');
      edge(13, 'PadBack'); edge(12, 'PadFront'); edge(14, 'PadLeft'); edge(15, 'PadRight');      // the cross: flips and rolls (sim/stunts.js)
    }
    const t = this.touch;
    if (t.on) { if (t.turn) c.turn = t.turn; if (t.pitch) c.pitch = t.pitch; if (t.throttle) c.throttle = t.throttle; if (t.strafe) c.strafe = t.strafe; c.boost = c.boost || t.boost; c.brake = c.brake || t.brake; c.fire = c.fire || !!t.fire; }
    return c;
  }
  // what the hands feel, on a gamepad that can: strong = the slow heavy motor, weak = the fast light one (0..1)
  rumble(strong, weak, ms = 90) {
    const now = performance.now(); if (now < (this.rumT || 0) && strong < 0.9) return; this.rumT = now + ms * 0.8;
    if (strong < 0.03 && weak < 0.03) return;
    const gp = navigator.getGamepads ? [...navigator.getGamepads()].find((g) => g && g.connected && g.vibrationActuator) : null;
    if (gp) try { const r = gp.vibrationActuator.playEffect('dual-rumble', { duration: ms, strongMagnitude: Math.min(1, strong), weakMagnitude: Math.min(1, weak) }); if (r && r.catch) r.catch(() => {}); } catch { /* not this one */ }
  }
  // on-screen stick and buttons for phones
  enableTouch(root) {
    const t = this.touch; t.on = true; root.classList.add('on');
    const stick = root.querySelector('.stick'), knob = stick.querySelector('i');
    const move = (e) => { const r = stick.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * 2 - 1, y = (e.clientY - r.top) / r.height * 2 - 1; const l = Math.max(1, Math.hypot(x, y)); t.turn = x / l; t.pitch = y / l * (this.invert ? -1 : 1); knob.style.transform = `translate(${x / l * 40}px,${y / l * 40}px)`; };
    stick.addEventListener('pointerdown', (e) => { stick.setPointerCapture(e.pointerId); move(e); });
    stick.addEventListener('pointermove', (e) => { if (e.buttons || e.pointerType === 'touch') move(e); });
    const end = () => { t.turn = t.pitch = 0; knob.style.transform = ''; };
    stick.addEventListener('pointerup', end); stick.addEventListener('pointercancel', end);
    for (const b of root.querySelectorAll('[data-k]')) {
      const k = b.dataset.k, set = (v) => { if (k === 'up') t.throttle = v ? 1 : 0; else if (k === 'down') t.throttle = v ? -1 : 0; else if (k === 'sl' || k === 'sr') t.strafe = v ? (k === 'sl' ? -1 : 1) : 0; else if (k === 'key') { if (v) this.pressed.push(b.dataset.code); } else t[k] = v; b.classList.toggle('act', v); };
      b.addEventListener('pointerdown', (e) => { e.preventDefault(); set(true); }); b.addEventListener('pointerup', () => set(false)); b.addEventListener('pointercancel', () => set(false)); b.addEventListener('pointerleave', () => set(false));
    }
  }
}
