// A challenge link: one record (event, time, splits, the rider's name and the ghost of the
// run) packed into the hash of a URL, small enough to travel in a chat message. Nothing goes
// to a server; the game that opens the link unpacks it. Free of any DOM: node tests/challenge.mjs
//
// Layout (version 1). Every integer is a zig-zag varint; the whole thing is deflate-raw, then
// base64url (no '+', '/' or '=', so the link survives a chat app):
//   version, flags (1: a ghost follows), event id, time (centiseconds), name (UTF-8),
//   splits (centiseconds, each as the difference from the one before),
//   ghost: thinning k, n samples, then six streams, one per quantity (x, y, z at 0.1 m; yaw,
//   pitch, roll at 1/1024 of a turn), each written as second differences. The motion is
//   smooth, so those are mostly 0 and ±1 and deflate packs them into a couple of bits each.
// The game records its ghost at 20 Hz. The link keeps every k-th sample, and the decoder puts
// the 20 Hz back by interpolation (Catmull-Rom for the place, so a bend stays round), so what
// comes out has the very layout the game plays: 7 numbers a sample, [x, y, z, qw, qx, qy, qz].
import { qFromYPR, yprOf } from './vmath.js';

export const CHAL_V = 1;
export const GHOST_HZ = 20;
const POS_Q = 10, ANG_N = 1024, NAME_MAX = 24;
const SIZE_MAX = 6000;                 // characters: what we aim to stay under (WhatsApp takes far more, but a link should still look like a link)
const N_MAX = 400000;                  // a corrupt link does not get to ask for a gigabyte

// ---- bytes ----
class Out {
  constructor() { this.b = new Uint8Array(4096); this.n = 0; }
  byte(v) { if (this.n === this.b.length) { const nb = new Uint8Array(this.b.length * 2); nb.set(this.b); this.b = nb; } this.b[this.n++] = v; }
  uint(v) { while (v > 127) { this.byte((v & 127) | 128); v = Math.floor(v / 128); } this.byte(v); }
  int(v) { this.uint(v < 0 ? -2 * v - 1 : 2 * v); }                  // zig-zag: small either side of zero stays small
  str(s) { const u = new TextEncoder().encode(s); this.uint(u.length); for (const c of u) this.byte(c); }
  bytes() { return this.b.subarray(0, this.n); }
}
class In {
  constructor(b) { this.b = b; this.i = 0; }
  byte() { if (this.i >= this.b.length) throw new Error('short'); return this.b[this.i++]; }
  uint() { let v = 0, m = 1, c; do { c = this.byte(); v += (c & 127) * m; m *= 128; } while (c & 128); return v; }
  int() { const u = this.uint(); return u % 2 ? -(u + 1) / 2 : u / 2; }
  str() { const n = this.uint(); if (this.i + n > this.b.length) throw new Error('short'); const s = new TextDecoder().decode(this.b.subarray(this.i, this.i + n)); this.i += n; return s; }
}
async function deflate(bytes, dir) {
  const cs = dir === 'in' ? new CompressionStream('deflate-raw') : new DecompressionStream('deflate-raw');
  const w = cs.writable.getWriter(), fed = w.write(bytes).then(() => w.close());      // (awaited together: a corrupt stream rejects both, and neither is left unhandled)
  const [buf] = await Promise.all([new Response(cs.readable).arrayBuffer(), fed]);
  return new Uint8Array(buf);
}
const b64url = (u) => { let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, ''); };
const unb64url = (s) => { const bin = atob(s.replace(/-/g, '+').replace(/_/g, '/')), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; };

// ---- the ghost as integers ----
const wrapN = (a) => ((a % ANG_N) + ANG_N) % ANG_N;                                         // into [0, N)
const wrapD = (d) => { d = wrapN(d); return d >= ANG_N / 2 ? d - ANG_N : d; };              // the short way round, into [-N/2, N/2)
// one stream of second differences (angles: the first differences go the short way round)
function writeStream(out, q, ang) {
  let p1 = 0, d1 = 0;
  for (let i = 0; i < q.length; i++) {
    if (i === 0) out.int(q[0]);
    else { const d = ang ? wrapD(q[i] - p1) : q[i] - p1; out.int(i === 1 ? d : d - d1); d1 = d; }
    p1 = q[i];
  }
}
function readStream(inp, n, ang) {
  const q = new Int32Array(n);
  let d1 = 0;
  for (let i = 0; i < n; i++) {
    if (i === 0) q[0] = inp.int();
    else { const d = i === 1 ? inp.int() : d1 + inp.int(); q[i] = ang ? wrapN(q[i - 1] + d) : q[i - 1] + d; d1 = d; }
  }
  return q;
}
// the ghost (7 floats a sample at 20 Hz) thinned to every k-th sample, as six integer streams
function quantize(ghost, k) {
  const n = Math.floor((ghost.length / 7 - 1) / k) + 1, s = [[], [], [], [], [], []];
  for (let i = 0; i < n; i++) {
    const o = i * k * 7, ypr = yprOf([ghost[o + 3], ghost[o + 4], ghost[o + 5], ghost[o + 6]]);
    for (let a = 0; a < 3; a++) s[a].push(Math.round(ghost[o + a] * POS_Q));
    for (let a = 0; a < 3; a++) s[3 + a].push(wrapN(Math.round(ypr[a] / (2 * Math.PI) * ANG_N)));
  }
  return s;
}
// back to 7 floats a sample at 20 Hz: Catmull-Rom through the places, the orientation blended between neighbours
function expand(s, k) {
  const n = s[0].length, N = (n - 1) * k + 1, out = new Float32Array(N * 7);
  const P = (a, i) => s[a][i < 0 ? 0 : i >= n ? n - 1 : i] / POS_Q;
  // a step longer than the bike can fly in k samples is a respawn after a crash: the curve must
  // not swing out towards it, so across such a step the place goes straight, and a jump next
  // door does not pull at the tangent
  const JUMP = 20 + 4.5 * k, jump = (i) => i < 0 || i + 1 >= n ? true : Math.hypot(P(0, i + 1) - P(0, i), P(1, i + 1) - P(1, i), P(2, i + 1) - P(2, i)) > JUMP;
  const Q = Array.from({ length: n }, (_, i) => qFromYPR(...[0, 1, 2].map((a) => { let v = s[3 + a][i] / ANG_N * 2 * Math.PI; if (a === 1 && v > Math.PI) v -= 2 * Math.PI; return v; })));
  for (let j = 0; j < N; j++) {
    const i = Math.min(Math.floor(j / k), n - 1), u = j / k - i, o = j * 7;
    const straight = jump(i), j0 = jump(i - 1), j3 = jump(i + 1);
    for (let a = 0; a < 3; a++) {
      const p1 = P(a, i), p2 = P(a, i + 1), p0 = j0 ? p1 : P(a, i - 1), p3 = j3 ? p2 : P(a, i + 2);
      out[o + a] = u === 0 ? p1 : straight ? p1 + (p2 - p1) * u : 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u * u * u);
    }
    const qa = Q[i], qb = Q[Math.min(i + 1, n - 1)], sg = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3] < 0 ? -1 : 1;
    let l = 0; const q = [0, 1, 2, 3].map((c) => qa[c] + (sg * qb[c] - qa[c]) * u); for (const c of q) l += c * c; l = Math.sqrt(l) || 1;
    for (let c = 0; c < 4; c++) out[o + 3 + c] = q[c] / l;
  }
  return out;
}

// ---- the link ----
export const cleanName = (s) => String(s || '').replace(/[\u0000-\u001f\u007f]/g, '').trim().slice(0, NAME_MAX);
// rec: { ev, time, splits, name, ghost } (ghost: Float32Array of 7 a sample at 20 Hz, or null).
// Returns the payload for the hash. k: keep every k-th ghost sample; by default the smallest
// k that keeps the link under SIZE_MAX characters (a long event thins more).
export async function encodeChallenge(rec, opts = {}) {
  const ghost = rec.ghost && rec.ghost.length >= 14 ? rec.ghost : null;
  const pack = async (k) => {
    const out = new Out();
    out.uint(CHAL_V); out.uint(ghost ? 1 : 0); out.str(rec.ev); out.uint(Math.max(0, Math.round(rec.time * 100))); out.str(cleanName(rec.name));
    const sp = rec.splits || []; out.uint(sp.length); let prev = 0;
    for (const s of sp) { const c = Math.round(s * 100); out.int(c - prev); prev = c; }
    if (ghost) { const s = quantize(ghost, k); out.uint(k); out.uint(s[0].length); s.forEach((q, a) => writeStream(out, q, a >= 3)); }
    return b64url(await deflate(out.bytes(), 'in'));
  };
  if (opts.k) return pack(opts.k);
  let k = 2, s = await pack(k);                                     // 10 Hz: more than enough for a ghost that is interpolated
  while (ghost && s.length > (opts.max || SIZE_MAX) && k < 10) s = await pack(++k);
  return s;
}
// The record back, or null for anything that is not a link of ours (a broken one, a newer
// version of the layout, a tampered one). Never throws.
export async function decodeChallenge(payload) {
  try {
    if (typeof payload !== 'string' || payload.length < 4 || payload.length > 400000 || /[^A-Za-z0-9_-]/.test(payload)) return null;
    const inp = new In(await deflate(unb64url(payload), 'out'));
    const v = inp.uint(); if (v !== CHAL_V) return null;
    const flags = inp.uint(), ev = inp.str(), time = inp.uint() / 100, name = cleanName(inp.str());
    const ns = inp.uint(); if (ns > 1000) return null;
    const splits = []; let prev = 0; for (let i = 0; i < ns; i++) { prev += inp.int(); splits.push(prev / 100); }
    let ghost = null, k = 0;
    if (flags & 1) {
      k = inp.uint(); const n = inp.uint(); if (k < 1 || k > 64 || n < 2 || n * k > N_MAX) return null;
      const s = [0, 1, 2, 3, 4, 5].map((a) => readStream(inp, n, a >= 3));
      ghost = expand(s, k);
    }
    if (!ev || !/^[a-z0-9_-]{1,32}$/.test(ev) || !(time >= 0 && time < 36000) || !splits.every((x) => x >= 0 && x <= time + 0.011)) return null;
    return { v, ev, time, splits, name, ghost, k };
  } catch { return null; }
}
// the hash of a link, and the payload out of one ('#c=...' or just the payload)
export const challengeHash = (payload) => '#c=' + payload;
export const challengeFromHash = (hash) => { const m = /^#?c=([A-Za-z0-9_-]+)$/.exec(hash || ''); return m ? m[1] : null; };
