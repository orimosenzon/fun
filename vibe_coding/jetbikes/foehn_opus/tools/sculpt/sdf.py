"""A small chisel. A figure is one function that says how far any point is from its surface; the
primitives here are merged softly into one another, as clay is. The surface is then found on a fine
grid (only near where it can be), cut down to a sensible number of triangles, and every corner gets
its normal and its shade (how much of the sky the figure itself hides from it) from the same function.
Points are arrays of shape (n, 3): x forward, y up, z to the figure's right. Units are metres."""
import numpy as np
F = np.float32
def v(*a): return np.array(a, F)
def length(p): return np.sqrt(np.einsum('ij,ij->i', p, p))
def smin(a, b, k):
    if a is None: return b
    if k <= 0: return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25
def smax(a, b, k): return -smin(-a, -b, k)
def sphere(p, c, r): return length(p - v(*c)) - r
def rot(p, c, yaw=0, pitch=0, roll=0):
    """into the frame of a part that sits at c, turned (radians) about y, then z, then x"""
    q = p - v(*c)
    for ang, (i, j) in ((-yaw, (2, 0)), (-pitch, (0, 1)), (-roll, (1, 2))):
        if ang:
            s, k = np.sin(ang), np.cos(ang); a, b = q[:, i] * k - q[:, j] * s, q[:, i] * s + q[:, j] * k; q = q.copy(); q[:, i], q[:, j] = a, b
    return q
def ellipsoid(p, c, r, yaw=0, pitch=0, roll=0):
    q = rot(p, c, yaw, pitch, roll); r = v(*r); k0 = length(q / r); k1 = length(q / (r * r)); return np.where(k1 > 1e-9, k0 * (k0 - 1) / np.maximum(k1, 1e-9), -r.min())
def box(p, c, h, rnd=0.0, yaw=0, pitch=0, roll=0):
    d = np.abs(rot(p, c, yaw, pitch, roll)) - v(*h) + rnd; return length(np.maximum(d, 0)) + np.minimum(d.max(1), 0) - rnd
def cone(p, a, b, ra, rb):
    """a bar with round ends, thicker at one of them"""
    a, b = v(*a), v(*b); ba = b - a; pa = p - a; h = np.clip(pa @ ba / max(float(ba @ ba), 1e-9), 0, 1); return length(pa - h[:, None] * ba) - (ra + (rb - ra) * h)
def spline(P, n=6):
    """a smooth line through points [x, y, z, r, ...]"""
    P = np.array(P, float); out = []
    for i in range(len(P) - 1):
        a, b, c, d = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
        for t in np.linspace(0, 1, n, endpoint=False): out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [P[-1]])
FAR = [1.5]                      # beyond this a figure does not care how far a part is, only that it is far
def away(p, lo, hi):
    """how far, at least, all these points are from a box"""
    return float(np.linalg.norm(np.maximum(np.maximum(np.asarray(lo) - p.max(0), p.min(0) - np.asarray(hi)), 0)))
def tube(p, P, n=6, k=0.0, want_t=False):
    """a limb along a smooth line; P: [x, y, z, r]. want_t: also how far along it (0..1) the nearest part is"""
    S = spline(P, n)
    if not want_t:
        r = S[:, 3].max(); w = away(p, S[:, :3].min(0) - r, S[:, :3].max(0) + r)
        if w > FAR[0]: return np.full(len(p), w, F)
    d = None; best = np.full(len(p), 1e9, F); tt = np.zeros(len(p), F); m = len(S) - 1
    for i in range(m):
        a, b = v(*S[i][:3]), v(*S[i + 1][:3]); ba = b - a; pa = p - a; h = np.clip(pa @ ba / max(float(ba @ ba), 1e-9), 0, 1); q = length(pa - h[:, None] * ba) - (S[i][3] + (S[i + 1][3] - S[i][3]) * h).astype(F)
        if want_t: w = q < best; best = np.where(w, q, best); tt = np.where(w, (i + h) / m, tt)
        d = q if d is None else (smin(d, q, k) if k else np.minimum(d, q))
    return (d, tt) if want_t else d
def tri(p, a, b, c, th):
    a, b, c = v(*a), v(*b), v(*c); ba, cb, ac = b - a, c - b, a - c; n = np.cross(ba, ac); pa, pb, pc = p - a, p - b, p - c
    ins = np.sign(pa @ np.cross(ba, n)) + np.sign(pb @ np.cross(cb, n)) + np.sign(pc @ np.cross(ac, n)) < 2
    e = lambda q, w: np.einsum('ij,ij->i', *(lambda r: (r, r))(w * np.clip(q @ w / float(w @ w), 0, 1)[:, None] - q))
    return np.sqrt(np.where(ins, np.minimum(np.minimum(e(pa, ba), e(pb, cb)), e(pc, ac)), (pa @ n) ** 2 / float(n @ n))) - th
# --- noise ---
_T = np.random.RandomState(7).rand(64, 64, 64).astype(F)
def noise(p):
    i = np.floor(p).astype(np.int32); f = p - i; f = f * f * (3 - 2 * f); i &= 63; j = (i + 1) & 63; X, Y, Z = f[:, 0], f[:, 1], f[:, 2]; g = lambda a, b, c: _T[a, b, c]
    x0, y0, z0, x1, y1, z1 = i[:, 0], i[:, 1], i[:, 2], j[:, 0], j[:, 1], j[:, 2]; L = lambda a, b, t: a + (b - a) * t
    return L(L(L(g(x0, y0, z0), g(x1, y0, z0), X), L(g(x0, y1, z0), g(x1, y1, z0), X), Y), L(L(g(x0, y0, z1), g(x1, y0, z1), X), L(g(x0, y1, z1), g(x1, y1, z1), X), Y), Z) * 2 - 1
def fbm(p, o=4):
    s, a = 0, 0.5
    for _ in range(o): s = s + a * noise(p); p = p * 2.03 + 11.7; a *= 0.5
    return s
def cells(p):
    """distance to the nearest and the second nearest of scattered points: scales, cracks"""
    i = np.floor(p).astype(np.int32); f = p - i; d1 = np.full(len(p), 9, F); d2 = d1.copy()
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                j = (i + np.array([a, b, c])) & 63; o = np.stack([_T[j[:, 0], j[:, 1], j[:, 2]], _T[j[:, 1], j[:, 2], j[:, 0]], _T[j[:, 2], j[:, 0], j[:, 1]]], 1) * 0.8 + 0.1 + np.array([a, b, c], F) - f
                d = np.einsum('ij,ij->i', o, o); d2 = np.where(d < d1, d1, np.minimum(d2, d)); d1 = np.minimum(d1, d)
    return np.sqrt(d1), np.sqrt(d2)
def clamp(x, a=0.0, b=1.0): return np.clip(x, a, b)
def step(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mirror(p, z0=0.0): q = p.copy(); q[:, 2] = np.abs(q[:, 2]) + z0; return q

def ev(fn, p, n=16000): return np.concatenate([fn(p[i:i + n].astype(F)) for i in range(0, len(p), n)]) if len(p) else np.zeros(0, F)
def mesh(fn, lo, hi, cell, tris, block=24, slack=1.0, shade=(0.6, 1.8, 5.0), sky=1.0):
    """fn: the figure. Returns points, normals, shade (0..1) and triangles"""
    from skimage.measure import marching_cubes
    import fast_simplification
    FAR[0] = max(shade) * 1.05; lo, hi = np.array(lo, float), np.array(hi, float); nb = np.ceil((hi - lo) / (cell * block)).astype(int); half = cell * block / 2
    I = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing='ij'), -1).reshape(-1, 3); near = np.abs(ev(fn, lo + (I + 0.5) * cell * block)) < half * 1.7321 * (1 + slack) + cell
    vs, fs, off = [], [], 0; g = np.stack(np.meshgrid(*[np.arange(block + 1)] * 3, indexing='ij'), -1).reshape(-1, 3)
    for b in I[near]:
        o = lo + b * cell * block; d = ev(fn, o + g * cell).reshape([block + 1] * 3)
        if d.min() >= 0 or d.max() <= 0: continue
        vv, ff, _, _ = marching_cubes(d, 0.0); vs.append(o + vv * cell); fs.append(ff + off); off += len(vv)
    if not vs: raise SystemExit('nothing there')
    V, T = np.concatenate(vs), np.concatenate(fs)
    # the seams between the blocks: the same corner twice
    key = np.round(V / (cell * 1e-3)).astype(np.int64); _, ix, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); V = V[ix]; T = inv.reshape(-1)[T]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]; n0 = len(T)
    if len(T) > tris: V, T = fast_simplification.simplify(V.astype(F), T.astype(np.int32), target_count=tris, agg=6)
    c = np.floor((V - lo) / (cell * block)).astype(int); o = np.lexsort((c[:, 2], c[:, 1], c[:, 0])); m = np.empty(len(o), int); m[o] = np.arange(len(o)); V = V[o]; T = m[T]      # neighbours together
    # onto the true surface again, then its slope there
    e = cell * 0.75; E = np.eye(3) * e; G = lambda P: np.stack([ev(fn, P + E[k]) - ev(fn, P - E[k]) for k in range(3)], 1) / (2 * e)
    N = G(V); l = np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6); N = N / l
    d = ev(fn, V)[:, None]; V = V - N * np.clip(d / np.maximum(l, 0.5), -cell * 0.6, cell * 0.6)
    # crumbs that hang in the air
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, lab = connected_components(coo_matrix((np.ones(len(T) * 2), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), shape=(len(V), len(V))), directed=False); big = np.bincount(lab[T[:, 0]]) ; T = T[big[lab[T[:, 0]]] > max(24, len(T) * .002)]
    # which way round the triangles run
    c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); w = np.einsum('ij,ij->i', c, N[T].sum(1)) < 0; T[w] = T[w][:, ::-1]
    A = np.ones(len(V))
    for i, h in enumerate(shade):
        q = clamp(ev(fn, V + N * h) / h, 0, 1); up = clamp(ev(fn, V + (N * 0.6 + np.array([0, 0.8 * sky, 0])) * h) / h, 0, 1); A *= 0.35 + 0.65 * (0.5 * q + 0.5 * up) if i else 0.45 + 0.55 * q
    print(f'   {n0} -> {len(T)} triangles, {len(V)} corners', flush=True)
    return V, N, clamp((A - 0.12) / 0.75), T
