// The challenge link, headless. node tests/challenge.mjs [id] [-v]
// Flies events with the demo rider, packs each record into a link, and checks that the link is
// small enough for a chat message, that it unpacks to the same event, time, splits and name, and
// that the ghost that comes out flies where the one that went in flew (at the kept samples and
// between them). Then feeds the decoder things that are not links. -v prints the size at every
// thinning, and a payload to paste into the game.
import { loadWorld } from './util.mjs';
import { Game } from '../js/sim/game.js';
import { Autopilot } from '../js/sim/autopilot.js';
import { buildScenery } from '../js/sim/scenery.js';
import { encodeChallenge, decodeChallenge, challengeHash, challengeFromHash, CHAL_V } from '../js/sim/challenge.js';
import { len, sub, qrot } from '../js/sim/vmath.js';
loadWorld(); buildScenery();
const only = process.argv[2] && !process.argv[2].startsWith('-') ? process.argv[2] : null, verbose = process.argv.includes('-v');
let fail = 0;
const ok = (c, m) => { if (!c) fail++; console.log(`${c ? 'ok  ' : 'FAIL'} ${m}`); };
const ang = (qa, qb) => { const a = qrot(qa, [1, 0, 0]), b = qrot(qb, [1, 0, 0]), u = qrot(qa, [0, 1, 0]), w = qrot(qb, [0, 1, 0]); return Math.max(Math.acos(Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])), Math.acos(Math.min(1, u[0] * w[0] + u[1] * w[1] + u[2] * w[2]))) * 180 / Math.PI; };

const sizes = [];
for (const [id, level] of [['first', 1], ['lake', 2], ['castle', 1], ['gorge', 1], ['tour', 1]]) {
  if (only && id !== only) continue;
  const g = new Game(); g.windLevel = level; g.load(id);
  const ap = new Autopilot(g);
  while (g.state !== 'finished' && g.total < 700) { g.update(1 / 60, ap.update()); for (const e of g.events) if (e.type === 'respawn') ap.reset(); g.events.length = 0; }
  if (g.state !== 'finished') { ok(false, `${id}: the demo rider did not finish`); continue; }
  const r = g.result, rec = { ev: id, time: r.time, splits: r.splits, name: 'אורי מ.', ghost: r.ghost };
  const t0 = Date.now(), link = await encodeChallenge(rec), ms = Date.now() - t0;
  const d = await decodeChallenge(link);
  ok(!!d, `${id}: the link decodes`); if (!d) continue;
  ok(d.ev === id && Math.abs(d.time - r.time) < 0.006 && d.name === rec.name, `${id}: event, time and name come back (${d.ev} ${d.time.toFixed(2)} "${d.name}")`);
  ok(d.splits.length === r.splits.length && d.splits.every((s, i) => Math.abs(s - r.splits[i]) < 0.006), `${id}: ${d.splits.length} splits come back`);
  // the ghost: same length, close at every sample, and close in between (the link thins and interpolates)
  const n = r.ghost.length / 7, m = d.ghost ? d.ghost.length / 7 : 0;
  ok(m > 0 && n - m < d.k, `${id}: ghost has ${m} of ${n} samples back (k=${d.k})`);
  // (a respawn after a crash is a jump of hundreds of metres between two samples; the link puts it
  //  somewhere inside the interval it fell in, so those intervals are not held against it)
  const jumpAt = (i) => len(sub(r.ghost.subarray(i * 7, i * 7 + 3), r.ghost.subarray(i * 7 + 7, i * 7 + 10))) > 15;
  let ePos = 0, eAng = 0, eMid = 0, jumps = 0;
  for (let i = 0; i < m; i++) {
    const o = i * 7, p = [r.ghost[o], r.ghost[o + 1], r.ghost[o + 2]], q = [d.ghost[o], d.ghost[o + 1], d.ghost[o + 2]];
    const e = len(sub(p, q)), a = ang([r.ghost[o + 3], r.ghost[o + 4], r.ghost[o + 5], r.ghost[o + 6]], [d.ghost[o + 3], d.ghost[o + 4], d.ghost[o + 5], d.ghost[o + 6]]);
    if (i % d.k === 0) { ePos = Math.max(ePos, e); eAng = Math.max(eAng, a); }
    else { const i0 = i - (i % d.k); let jump = false; for (let j = i0; j < Math.min(i0 + d.k, n - 1); j++) if (jumpAt(j)) jump = true; if (jump) jumps++; else eMid = Math.max(eMid, e); }
  }
  ok(ePos < 0.1, `${id}: kept samples within ${ePos.toFixed(3)} m`);
  ok(eAng < 0.4, `${id}: kept samples within ${eAng.toFixed(2)}° (yaw, pitch and roll on a 1/1024 grid)`);
  ok(eMid < 0.45 * d.k, `${id}: samples in between within ${eMid.toFixed(2)} m of the real flight${jumps ? ` (${jumps} beside a respawn not counted)` : ''}`);
  ok(link.length <= 6000, `${id}: ${r.time.toFixed(0)} s, ${n} samples -> ${link.length} characters (k=${d.k}, ${ms} ms)`);
  sizes.push({ id, t: r.time, n, len: link.length, k: d.k });
  if (verbose) {
    for (const k of [1, 2, 3, 4, 5, 6, 8]) { const s = await encodeChallenge(rec, { k }); const dd = await decodeChallenge(s); let mx = 0; for (let i = 0; i < dd.ghost.length / 7; i++) { let jump = false; for (let j = i - (i % k); j < Math.min(i - (i % k) + k, n - 1); j++) if (jumpAt(j)) jump = true; if (!jump) mx = Math.max(mx, Math.hypot(r.ghost[i * 7] - dd.ghost[i * 7], r.ghost[i * 7 + 1] - dd.ghost[i * 7 + 1], r.ghost[i * 7 + 2] - dd.ghost[i * 7 + 2])); } console.log(`      k=${k} (${(20 / k).toFixed(1)} Hz): ${s.length} characters, worst ${mx.toFixed(2)} m`); }
    const bare = await encodeChallenge({ ...rec, ghost: null }); console.log(`      without a ghost: ${bare.length} characters`);
    if (id === 'first') console.log(`      ${challengeHash(link)}`);
  }
}
// --- a link without a ghost, and things that are not links at all ---
{
  const bare = await decodeChallenge(await encodeChallenge({ ev: 'day', time: 455.5, splits: [10, 20.25], name: '  Yakir  ' }));
  ok(bare && bare.ev === 'day' && bare.ghost === null && bare.name === 'Yakir' && bare.splits[1] === 20.25, 'a record without a ghost travels too (name trimmed)');
  const longName = await decodeChallenge(await encodeChallenge({ ev: 'lake', time: 80, splits: [], name: 'x'.repeat(60) + '\u0007' }));
  ok(longName && longName.name.length === 24, 'a long name is cut to 24 characters, control characters dropped');
  const good = await encodeChallenge({ ev: 'lake', time: 80.1, splits: [20, 40], name: 'a', ghost: new Float32Array([0, 1000, 0, 1, 0, 0, 0, 10, 1001, 2, 1, 0, 0, 0, 20, 1002, 4, 1, 0, 0, 0]) });
  ok((await decodeChallenge(good)) !== null, 'a tiny real link decodes');
  for (const [what, bad] of [['garbage', 'hello-world_123'], ['truncated', good.slice(0, good.length >> 1)], ['one character flipped', good.slice(0, 5) + (good[5] === 'A' ? 'B' : 'A') + good.slice(6)], ['empty', ''], ['not base64url', good + '!'], ['nothing', undefined]]) {
    let r = 1; try { r = await decodeChallenge(bad); } catch { r = 'threw'; }
    ok(r === null, `${what}: null, no exception`);
  }
  // a link from a newer layout: the version is the first byte before deflate, so make one by hand
  const cs = new CompressionStream('deflate-raw'), w = cs.writable.getWriter(); w.write(new Uint8Array([CHAL_V + 1, 0, 4, 108, 97, 107, 101, 0, 0, 0])); w.close();
  const future = btoa(String.fromCharCode(...new Uint8Array(await new Response(cs.readable).arrayBuffer()))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  ok((await decodeChallenge(future)) === null, 'a link of a newer version is refused quietly');
  ok(challengeFromHash('#c=abc_-9') === 'abc_-9' && challengeFromHash('#x=1') === null && challengeFromHash('') === null && challengeFromHash(challengeHash(good)) === good, 'the hash is read back');
}
if (sizes.length) console.log('sizes: ' + sizes.map((s) => `${s.id} ${s.t.toFixed(0)}s ${s.len}ch(k${s.k})`).join(' · '));
console.log(fail ? `${fail} FAILED` : 'challenge: all good');
process.exit(fail ? 1 : 0);
