"""Carve the figures and pack them for the game:  python3 tools/sculpt/build.py [name ...]   (or: pack)
Needs numpy, scikit-image and fast-simplification. Each figure is kept in tools/sculpt/out/ (not in
git), so only the ones named are carved again; assets/models/fantasy.bin holds them all:
  uint32 length of the header, the header (JSON), then for each figure: position 3 x uint16 over its
  box, normal 3 x int8, shade uint8, and with `parts` two more uint8; then the triangles (uint16 or uint32)."""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); BIN = os.path.join(HERE, '../../assets/models/fantasy.bin'); sys.path.insert(0, HERE)
from sdf import mesh, ev, F
from figures import FIGURES, WTIPS, ENT
def carve(n):
    f = FIGURES[n]; t = time.time(); s = f['hi'][1] - f['lo'][1]; print(n, flush=True)
    V, N, A, T = mesh(f['fn'], f['lo'], f['hi'], f['cell'], f['tris'], slack=f.get('slack', 1.0), shade=f.get('shade', (s * .012, s * .04, s * .12)))
    if 'extra' in f:                         # a thin sheet that comes as triangles already; `parts` then says which corners are sheet
        v2, n2, t2 = f['extra'](); K = np.zeros((len(V) + len(v2), 2)); K[len(V):, 0] = 1; T = np.concatenate([T, t2 + len(V)]); V = np.concatenate([V, v2]); N = np.concatenate([N, n2]); A = np.concatenate([A, np.full(len(v2), .8)])
    else: K = np.stack(f['parts'](V.astype(F)), 1) if 'parts' in f else np.zeros((len(V), 0))
    np.savez(os.path.join(OUT, n + '.npz'), V=V, N=N, A=A, T=T, K=K); print(f'   {n}: {time.time() - t:.0f} s', flush=True)
def order(T, n):
    """corners in the order the triangles meet them"""
    f = T.reshape(-1); _, ix = np.unique(f, return_index=True); o = f[np.sort(ix)]; m = np.full(n, -1); m[o] = np.arange(len(o)); return o, m[T]
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(BIN), exist_ok=True); names = sys.argv[1:] or list(FIGURES)
    if names != ['pack']:
        with Pool(3) as p: p.map(carve, names, 1)
    head, blob = {}, b''
    for n in FIGURES:
        fn = os.path.join(OUT, n + '.npz')
        if not os.path.exists(fn): continue
        z = np.load(fn); o, T = order(z['T'], len(z['V'])); V, N, A, K = z['V'][o], z['N'][o], z['A'][o], z['K'][o]; lo, hi = V.min(0), V.max(0); big = len(V) > 65535
        def add(a):
            global blob
            blob += b'\0' * (-len(blob) % 4); at = len(blob); blob += a.tobytes(); return at
        e = dict(n=len(V), t=len(T), lo=[round(float(q), 4) for q in lo], hi=[round(float(q), 4) for q in hi], big=big, p=add(np.round((V - lo) / (hi - lo) * 65535).astype('<u2')), q=add(np.concatenate([np.round(N * 127).astype(np.int8), np.round(A * 255).astype(np.uint8).view(np.int8)[:, None]], 1)))
        if K.shape[1]: e['k'] = add(np.round(K * 255).astype(np.uint8))
        e['i'] = add(T.astype('<u4' if big else '<u2')); head[n] = e
    head['tips'] = [[round(float(c), 2) for c in q] for q in WTIPS]; head['etips'] = [[round(float(c), 2) for c in P[-1][:3]] for P, dep in ENT if dep == 0]; h = json.dumps(head, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    open(BIN, 'wb').write(np.uint32(len(h)).tobytes() + h + blob); print(f'{BIN}: {os.path.getsize(BIN) / 1e6:.2f} MB, {sum(e["t"] for e in head.values() if isinstance(e, dict))} triangles')
