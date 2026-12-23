// The picture's size against the frame rate, on machines made of numbers.
import { Scaler } from '../js/render/scaler.js';
let bad = 0; const ok = (c, n, m) => { console.log((c ? 'ok   ' : 'FAIL ') + n, m); if (!c) bad++; };
const run = (fpsOf, secs = 180) => { const s = new Scaler(); let ch = 0, sum = 0, n = 0; for (let t = 0; t < secs; t += 1.5) { const f = Math.min(60, fpsOf(s.k, t)); if (s.step(f, 1.5)) ch++; if (t > 15) { sum += s.k; n++; } } return { k: s.k, mean: sum / n, ch, fps: Math.min(60, fpsOf(s.k, secs)) }; };
const show = (r) => `size ${r.k.toFixed(2)} (mean ${r.mean.toFixed(2)}), ${r.fps.toFixed(0)} fps, ${r.ch} changes in 3 minutes`;
let r = run(() => 75); ok(r.ch === 0 && r.k === 1, 'a fast card is left alone:', show(r));
r = run((k) => 1000 / (4 + 17 * k * k)); ok(r.fps >= 56 && r.k > 0.8, 'a card short by a fifth ends smooth, and still sharp:', show(r)); ok(r.ch < 20, 'and does not keep changing its mind:', r.ch);
r = run((k) => 1000 / (4 + 40 * k * k)); ok(r.k < 0.65, 'a weak card gives up what it may:', show(r));
r = run(() => 48); ok(r.mean > 0.95, 'when the pixels are not to blame the picture stays sharp:', show(r));
r = run((k, t) => (t > 30 && t < 45 ? 1000 / (4 + 20 * k * k) : 70), 300); ok(r.k > 0.95, 'a hard stretch passes and the sharpness returns:', show(r));
console.log(bad ? 'FAILED' : 'ALL PASS'); process.exit(bad ? 1 : 0);
