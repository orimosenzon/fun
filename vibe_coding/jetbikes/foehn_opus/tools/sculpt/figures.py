"""The figures of the fortress. x forward, y up, z to the figure's right; metres, feet at y = 0
unless it says otherwise. Each entry of FIGURES gives the function, the box it fits in, the grid,
the number of triangles, and what is painted on each corner."""
from sdf import *
S = np.sin; C = np.cos; pi = np.pi
def ang(p): return np.arctan2(p[:, 2], p[:, 0])
def lerp(y, ys, rs): return np.interp(y, ys, rs).astype(F)
def gown(p, ys, rx, rz, folds, amp, wob=0.6, cx=None, seed=0.0):
    """cloth hanging round a body: an oval that widens downwards, in folds that deepen on the way"""
    y = p[:, 1]; q = p.copy()
    if cx is not None: q[:, 0] -= lerp(y, ys, cx)
    a = ang(q); X, Z = lerp(y, ys, rx), lerp(y, ys, rz); k = np.sqrt((q[:, 0] / X) ** 2 + (q[:, 2] / Z) ** 2); r = np.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2)
    w = noise(np.stack([C(a) * 1.3 + seed, y * 0.35, S(a) * 1.3], 1)) * wob * 3
    u = a * folds + w; f = 1 - np.abs(S(u * 0.5)); f2 = S(a * folds * 1.7 + 2 * w + seed)
    d = r - r / np.maximum(k, 1e-4) - lerp(y, ys, amp) * (0.5 - 1.5 * f * f + 0.25 * f2)
    d = d * 0.72
    return smax(d, np.maximum(y - ys[-1], ys[0] - y), 0.08)
def head(p, c, s, yaw=0, pitch=0, stern=1.0, slim=0.0, lid=0.35):
    """a carved face, s = chin to crown"""
    q = mirror(rot(p, c, yaw, pitch) / s); w = 1 - 0.12 * slim
    d = ellipsoid(q, (-.02, .14, 0), (.42, .43, .345 * w)); d = smin(d, ellipsoid(q, (.13, -.20, 0), (.27, .30, .235 * w)), .16)
    d = smin(d, ellipsoid(q, (.27, -.06, .19 * w), (.11, .09, .09)), .10)
    d = smin(d, ellipsoid(q, (.34, .115 - .015 * stern, .14), (.09, .035 + .012 * stern, .14), roll=.22 * stern), .06)
    d = smax(d, -ellipsoid(q, (.425, .035, .145), (.10, .062, .095)), .05)
    eye = sphere(q, (.312, .03, .142), .078); d = np.minimum(d, eye)
    d = np.minimum(d, smax(sphere(q, (.312, .03, .142), .092), -(q[:, 1] - .03 - .09 * lid * 0.6 + .25 * (q[:, 0] - .36)), .01))   # the upper lid
    d = np.minimum(d, smax(sphere(q, (.312, .03, .142), .088), q[:, 1] + .012, .01))
    d = smin(d, cone(q, (.36, .11, 0), (.485, -.105, 0), .035, .048), .045); d = smin(d, sphere(q, (.44, -.115, .042), .036), .025)
    d = smin(d, ellipsoid(q, (.375, -.225, 0), (.055, .022, .10)), .02); d = smin(d, ellipsoid(q, (.37, -.275, 0), (.05, .025, .08)), .02); d = smax(d, -ellipsoid(q, (.435, -.249, 0), (.05, .006, .10)), .012)
    d = smin(d, ellipsoid(q, (.33, -.40, 0), (.085, .07, .085)), .05)
    d = smin(d, ellipsoid(q, (-.02, -.02, .35 * w), (.075, .12, .03), yaw=.35), .02)
    return d * s
def strands(p, f, amp, along=1): return amp * (1 - 2 * np.abs(S(f * (p[:, 2] + 0.25 * p[:, 0]) + 2.2 * noise(p * np.array([1.6, .8, 1.6], F)) + 1.1 * S(p[:, 1] * 2.3))))
def fist(p, c, s, side):
    """a hand closed round an upright bar at c; the knuckles look forward"""
    d = ellipsoid(p, (c[0] - .04 * s, c[1], c[2] + side * .16 * s), (.17 * s, .24 * s, .14 * s))
    for i in range(4):
        y = c[1] + (.17 - i * .115) * s; r = .066 * s
        d = smin(d, cone(p, (c[0] + .05 * s, y, c[2] + side * .24 * s), (c[0] + .20 * s, y - .01 * s, c[2] + side * .06 * s), r, r), .03 * s); d = smin(d, cone(p, (c[0] + .20 * s, y - .01 * s, c[2] + side * .06 * s), (c[0] + .12 * s, y - .02 * s, c[2] - side * .14 * s), r, r * .9), .025 * s)
    return smin(d, cone(p, (c[0] - .05 * s, c[1] + .16 * s, c[2] + side * .10 * s), (c[0] + .10 * s, c[1] + .27 * s, c[2] - side * .06 * s), .075 * s, .06 * s), .03 * s)

# ------------------------------------------------------------------ the king who guards the bridge
def king(p):
    y = p[:, 1]; m = mirror(p)
    d = gown(p, [0, 1.5, 3.5, 5.7], [1.62, 1.42, 1.12, .92], [1.75, 1.55, 1.28, 1.12], 15, [.20, .16, .10, .03])
    d = smin(d, box(p, (1.2, .16, .55), (.52, .20, .27), .16), .05); d = smin(d, box(p, (1.2, .16, -.55), (.52, .20, .27), .16), .05)
    # a breastplate with a keel, a rim and a star on it, over a coat of scales
    def scales(q, u, y, n, h, amp): r = np.floor(y / h); c = np.abs(C(u * n + (r % 2) * pi / 2)); return amp * np.maximum(1 - (y / h - r) - .55 * (1 - c), -.35)
    g = np.abs(p[:, 2]); t = ellipsoid(p, (0, 6.75, 0), (.96, 1.75, 1.20)); mail = t - scales(p, ang(p), y, 10, .23, .13)
    low = 6.55 - .42 * clamp(1 - g / .8); plate = ellipsoid(p, (0, 7.05, 0), (1.10, 1.72, 1.32)) - .16 * clamp(1 - g / .55) * step(6.0, 6.6, y); d = smin(d, mail, .04); d = np.minimum(d, smax(plate, low - y, .03))
    d = np.minimum(d, smax(plate - .075, np.abs(y - low - .06) - .075, .03)); d = np.minimum(d, smax(plate - .07, np.abs(length((p - v(1, 8.35, 0)) * v(0, 1, .9)) - .92) - .065, .03))
    s = p - v(0, 7.02, 0); r = np.sqrt(s[:, 1] ** 2 + s[:, 2] ** 2); w = np.abs(((np.arctan2(s[:, 1], s[:, 2]) / (2 * pi) * 8 + .5) % 1) - .5) * 2; d = np.minimum(d, smax(smax(plate - .085, (r - (.40 - .30 * w)) * .6, .02), -p[:, 0], .02))
    # belt, buckle and the long front panel with the star
    d = smin(d, smax(np.abs(gown(p, [5.3, 6.1], [1.02, .99], [1.22, 1.19], 1, [0, 0])) - .06, np.abs(y - 5.72) - .17, .03), .02)
    d = np.minimum(d, box(p, (1.05, 5.72, 0), (.10, .26, .30), .04))
    px = .98 + (5.6 - y) * .125; panel = smax(smax(np.abs(p[:, 0] - px - .05 * S(p[:, 2] * 5 + y)) - .06, np.abs(p[:, 2]) - .50, .03), np.maximum(y - 5.6, .75 + .5 * np.abs(p[:, 2]) - y), .03); d = smin(d, panel, .02)
    # the mantle: open in front, thrown back over the shoulders
    c = gown(p, [.02, 2, 5, 7.6, 8.55], [2.15, 1.85, 1.45, 1.30, .72], [2.35, 2.12, 1.78, 1.62, .85], 11, [.26, .22, .15, .06, 0], cx=[-.25, -.15, -.05, 0, 0], seed=4.0)
    c = smax(np.abs(c + .06) - .075, p[:, 0] - (.05 + .28 * S(y * .9) * .3 - .1 * clamp(5 - y, 0, 5) * .4), .08); d = smin(d, c, .06)
    # pauldrons, three plates each, and the fur collar
    for r, yy, zz, cut in ((.86, 7.95, 1.30, 7.98), (.80, 7.72, 1.42, 7.62), (.72, 7.45, 1.54, 7.27)):
        e = ellipsoid(m, (.02, yy, zz), (r, r * .86, r * .84)); lim = cut + .35 * (1.7 - m[:, 2]) - .12 * np.abs(p[:, 0]) - y; d = np.minimum(d, smax(e, lim, .03)); d = np.minimum(d, smax(e - .055, np.abs(lim + .06) - .055, .03))
    fur = tube(m, [[.62, 7.75, 0, .20], [.50, 8.05, .55, .26], [.05, 8.36, .92, .30], [-.55, 8.45, .55, .30], [-.68, 8.45, 0, .30]], 5, .05); fur = fur - .05 * noise(p * v(5, 3, 5)) - .03 * noise(p * v(11, 6, 11)); d = smin(d, fur, .05)
    # arms in wide sleeves, gauntlets, both fists on the hilt
    for sd, hy in ((1, 6.38), (-1, 5.92)):
        d = smin(d, tube(p, [[0, 7.85, sd * 1.32, .46], [.22, 6.95, sd * 1.72, .43], [.62, 6.30, sd * 1.62, .40]], 5, .05) - scales(p, ang(p - v(.2, 0, sd * 1.65)), y, 5, .23, .10), .05)
        a = tube(p, [[.55, 6.30, sd * 1.62, .40], [1.10, hy - .05, sd * 1.02, .36], [1.42, hy, sd * .50, .27]], 5, .04); l = (p[:, 0] - p[:, 2] * sd) * 1.05; a = a - .05 * (((l * 2.6) % 1) - .5) - .07 * step(.02, .0, np.abs(l - .85) - .10); d = smin(d, a, .07)
        d = np.minimum(d, cone(p, (1.30, hy, sd * .68), (1.44, hy, sd * .42), .30, .25)); d = smin(d, fist(p, (1.62, hy, 0), 1.0, sd), .04)
    # the sword, point down between the feet
    w = np.minimum(sphere(p, (1.62, 7.02, 0), .20), cone(p, (1.62, 6.9, 0), (1.62, 5.5, 0), .105, .125)); g = np.abs(p[:, 2])
    w = np.minimum(w, box(p, (1.62, 5.42, 0), (.13, .12, .55), .05)); w = np.minimum(w, tube(m, [[1.62, 5.42, .5, .13], [1.62, 5.36, .9, .12], [1.62, 5.12, 1.12, .17]], 4))
    bl = np.maximum(g - lerp(y, [0.0, .5, 5.3], [.02, .30, .36]), np.abs(p[:, 0] - 1.62) + .32 * g - .15); bl = smax(bl, -(np.maximum(g - .075, .115 - np.abs(p[:, 0] - 1.62))), .02); w = np.minimum(w, np.maximum(bl * .9, np.maximum(y - 5.4, .02 - y))); d = np.minimum(d, w)
    # head, hair, beard, crown
    hc = (.16, 9.12, 0); d = smin(d, cone(p, (-.05, 8.0, 0), (.02, 8.9, 0), .52, .40), .12); h = head(p, hc, 1.12, pitch=-.10, stern=1.2)
    st = strands(p, 21, .022)
    hair = smin(ellipsoid(p, (-.13, 9.28, 0), (.50, .50, .47)), tube(m, [[-.12, 9.25, .40, .20], [-.20, 8.75, .52, .25], [-.02, 8.25, .62, .24], [.10, 7.90, .60, .10]], 5, .05), .12); hair = smax(hair, p[:, 0] - .30 + .5 * clamp(9.0 - y) - .6 * clamp(8.8 - y), .06)
    be = tube(p, [[.42, 8.72, 0, .24], [.62, 8.35, 0, .33], [.78, 7.85, 0, .30], [.90, 7.35, 0, .17], [.94, 6.98, 0, .04]], 5, .06); be = smin(be, tube(m, [[.22, 8.95, .33, .10], [.40, 8.70, .28, .17], [.60, 8.35, .16, .22]], 4, .04), .10); be = smax(be, -ellipsoid(p, (.75, 8.80, 0), (.18, .05, .15)), .03)
    mu = tube(m, [[.71, 8.90, .03, .065], [.70, 8.83, .16, .075], [.62, 8.66, .27, .055], [.60, 8.48, .30, .02]], 4, .03)
    h = smin(h, np.minimum(np.minimum(hair + st, be + st), mu + st * .5), .03); d = smin(d, h, .03)
    q = rot(p, hc, 0, -.10) / 1.12; r = np.sqrt((q[:, 0] + .02) ** 2 / 1.15 + q[:, 2] ** 2); a = np.arctan2(q[:, 2], q[:, 0]); k = np.abs(((a / (2 * pi) * 9) % 1) - .5) * 2
    top = .36 + .36 * k ** 2.2; cr = smax(np.abs(r - .455 - .10 * clamp(q[:, 1] - .28)) - .035, np.maximum(q[:, 1] - top, .27 - q[:, 1]), .015) * .8; cr = np.minimum(cr, smax(np.abs(r - .47) - .05, np.abs(q[:, 1] - .29) - .035, .02)); d = np.minimum(d, cr * 1.12)
    return d

# ------------------------------------------------------------------ the lady with the fire
def queen(p):
    y = p[:, 1]; m = mirror(p)
    d = gown(p, [0, .5, 2.5, 5.0, 6.0], [1.75, 1.45, 1.10, .82, .60], [1.85, 1.55, 1.18, .90, .72], 21, [.20, .17, .12, .06, .02], cx=[.1, .05, 0, 0, .02], seed=2.0)
    t = ellipsoid(p, (0, 7.0, 0), (.60, 1.35, .86)); t = smin(t, ellipsoid(m, (.34, 7.22, .32), (.34, .36, .33)), .16); d = smin(d, t, .20)
    d = smin(d, tube(m, [[.78, 4.6, 0, .10], [.70, 5.35, .28, .09], [.35, 5.95, .72, .08], [-.4, 6.1, .74, .08]], 5), .02)       # the girdle, hanging low in front
    d = np.minimum(d, tube(p, [[.80, 4.6, 0, .08], [1.0, 3.4, .02, .08], [1.12, 2.5, 0, .11]], 4) - .02 * S(y * 26))
    d = smin(d, tube(m, [[0, 7.95, .15, .34], [0, 7.95, .85, .34]], 3), .16)
    # the cloak, hood up
    c = gown(p, [.02, 2, 5, 7.3, 8.45], [2.2, 1.75, 1.22, 1.08, .55], [2.15, 1.82, 1.42, 1.28, .60], 13, [.26, .22, .14, .06, 0], cx=[-.45, -.32, -.18, -.08, -.1], seed=9.0)
    c = smax(np.abs(c + .05) - .065, p[:, 0] - (.12 - .10 * clamp(6 - y, 0, 6)), .08); d = smin(d, c, .05)
    hd = smin(ellipsoid(p, (-.14, 9.22, 0), (.72, .78, .66)), ellipsoid(p, (-.30, 8.55, 0), (.62, .70, .72)), .30); hd = smax(np.abs(hd) - .05, -ellipsoid(p, (.62, 9.05, 0), (.72, .72, .47)), .06) - .025 * S(y * 7 + 5 * np.abs(p[:, 2])) * clamp(9.2 - y); d = smin(d, hd, .05)
    # wide sleeves, bare hands under a bowl
    for sd in (1, -1):
        d = smin(d, tube(p, [[0, 7.90, sd * .92, .31], [.30, 7.0, sd * 1.20, .27], [.55, 6.45, sd * 1.12, .25]], 5, .03), .08)
        a = tube(p, [[.50, 6.45, sd * 1.12, .26], [1.0, 6.62, sd * .92, .30], [1.38, 6.78, sd * .72, .33]], 5, .04); d = smin(d, smax(a, -tube(p, [[1.30, 6.80, sd * .72, .18], [1.70, 6.95, sd * .6, .28]], 3), .05), .05)
        sl = tri(p, (1.42, 6.62, sd * .74), (.45, 6.3, sd * 1.15), (.80, 4.55 , sd * 1.22), .06) - .05 * S(p[:, 0] * 9 + y * 3); d = smin(d, sl * .8, .10)
        d = smin(d, tube(p, [[1.1, 6.74, sd * .82, .14], [1.72, 6.98, sd * .56, .115]], 3), .03); d = smin(d, ellipsoid(p, (1.88, 7.02, sd * .46), (.22, .08, .15), pitch=.1), .06)
        for i in range(4): d = smin(d, tube(p, [[2.0, 7.02, sd * (.52 - .09 * i), .045], [2.16 + .02 * i, 7.08, sd * (.45 - .10 * i), .042], [2.28 + .03 * i, 7.20, sd * (.40 - .10 * i), .034]], 3), .02)
    b = p - v(1.98, 7.28, 0); r = np.sqrt(b[:, 0] ** 2 + b[:, 2] ** 2); bw = smax(np.abs(ellipsoid(p, (1.98, 7.75, 0), (.82, .62, .82))) - .05, b[:, 1] - .44, .03); bw = np.minimum(bw, smax(np.abs(r - .82) - .06, np.abs(b[:, 1] - .42) - .055, .03)); bw = np.minimum(bw, smax(r - .30, np.abs(b[:, 1] + .13) - .06, .03)); bw = np.minimum(bw, smax(r - .74, np.abs(b[:, 1] - .30) - .05, .03)); d = np.minimum(d, bw)
    hc = (.12, 9.08, 0); d = smin(d, cone(p, (-.02, 8.1, 0), (.04, 8.85, 0), .26, .23), .10); d = smin(d, head(p, hc, .98, pitch=-.22, stern=.35, slim=1, lid=.1), .03)
    st = strands(p, 26, .016); d = smin(d, tube(m, [[.22, 9.52, .05, .13], [.30, 9.25, .33, .12], [.20, 8.75, .42, .14], [.42, 8.15, .42, .16], [.52, 7.45, .44, .15], [.50, 6.75, .42, .05]], 5, .04) + st, .03)
    hr = smax(ellipsoid(p, (-.03, 9.28, 0), (.50, .47, .42)), -(ellipsoid(p, (.62, 8.98, 0), (.46, .42, .30))), .05); d = smin(d, hr + st, .02)
    q = rot(p, hc, 0, -.22); d = np.minimum(d, tube(mirror(q), [[.50, .36, 0, .045], [.40, .30, .24, .030], [.1, .26, .40, .025]], 4)); d = np.minimum(d, ellipsoid(q, (.52, .42, 0), (.05, .13, .06)))
    return d

# ------------------------------------------------------------------ a troll that sunrise caught
def troll(p):
    y = p[:, 1]
    d = ellipsoid(p, (-.05, 2.35, 0), (1.25, 1.35, 1.35)); d = smin(d, ellipsoid(p, (-.25, 3.65, 0), (1.10, 1.05, 1.55)), .6); d = smin(d, ellipsoid(p, (.55, 2.05, .05), (.95, .92, 1.0)), .5); d = smin(d, ellipsoid(p, (-.55, 4.15, 0), (.8, .65, 1.1)), .4)
    # crouching legs with broad toes
    for s, fx in ((1, .75), (-1, .25)):
        d = smin(d, tube(p, [[0, 1.55, s * .80, .62], [fx + .55, 1.72, s * 1.18, .52], [fx + .28, .75, s * 1.22, .40], [fx + .15, .28, s * 1.22, .42]], 4, .06), .22); d = smin(d, ellipsoid(p, (fx + .55, .22, s * 1.28), (.72, .26, .46)), .14)
        for i in range(3): d = smin(d, ellipsoid(p, (fx + 1.18 - .06 * abs(i - 1), .17, s * (.98 + .30 * i)), (.22, .18, .16)), .05)
    # one arm up against the light, the other hand on the ground
    d = smin(d, tube(p, [[-.2, 4.05, 1.35, .60], [.25, 4.95, 1.95, .46], [1.05, 5.75, 1.45, .38], [1.35, 6.05, .95, .30]], 5, .06), .28)
    for i in range(4): d = smin(d, tube(p, [[1.40, 6.05, .95 - .02 * i, .24], [1.55 + .1 * i, 6.45 - .17 * i, .45, .15], [1.45 + .12 * i, 6.52 - .24 * i, -.05, .12], [1.30 + .12 * i, 6.42 - .26 * i, -.38, .08]], 4), .10)
    d = smin(d, tube(p, [[-.2, 4.0, -1.35, .60], [.15, 2.75, -2.05, .46], [.85, 1.45, -2.0, .42], [1.05, .45, -1.95, .33]], 5, .06), .28)
    for i in range(4): d = smin(d, tube(p, [[1.05, .42, -1.95, .28], [1.45, .28, -2.32 + .24 * i, .17], [1.85, .12, -2.45 + .30 * i, .10]], 4), .10)
    # the head sunk between the shoulders: brow, long nose, jaw, tusks, ears
    q = rot(p, (.85, 4.35, -.05), 0, .10); m = mirror(q)
    h = ellipsoid(q, (0, .12, 0), (.72, .66, .60)); h = smin(h, ellipsoid(q, (.38, -.38, 0), (.55, .40, .52)), .22); h = smin(h, ellipsoid(m, (.52, .24, .24), (.26, .13, .30), roll=.25), .10); h = smax(h, -ellipsoid(m, (.74, .06, .27), (.16, .09, .13)), .05); h = np.minimum(h, sphere(m, (.60, .06, .26), .10))
    h = smin(h, tube(q, [[.62, .22, 0, .12], [.92, -.02, .02, .17], [1.02, -.25, .03, .20], [.92, -.36, .02, .14]], 4, .03), .07); h = smax(h, -ellipsoid(q, (.86, -.44, 0), (.35, .045, .42)), .05)
    for t in (.24, .34): h = np.minimum(h, tube(m, [[.80, -.50, t, .06], [.92, -.36, t + .02, .05], [.92, -.24, t + .03, .015]], 3))
    h = smin(h, smax(ellipsoid(m, (-.10, .10, .85), (.22, .12, .42), yaw=.35, roll=-.35), -ellipsoid(m, (.02, .14, .85), (.18, .07, .30), yaw=.35, roll=-.35), .04), .08); d = smin(d, h, .20)
    # loincloth, a club, and what a few hundred winters did
    d = smin(d, gown(p, [.75, 1.7, 2.0], [1.32, 1.22, 1.1], [1.55, 1.45, 1.3], 9, [.16, .08, .02]), .05)
    d = smin(d, tube(p, [[.9, .22, 2.5, .16], [0, .30, 2.75, .20], [-1.4, .42, 2.95, .36], [-2.1, .48, 3.05, .42]], 4, .05), .05)
    n = fbm(p * 1.1, 4); a, b = cells(p * .75 + n[:, None] * .5); d = d - .10 * n - .05 * fbm(p * 4.5, 3) + .07 * step(.10, 0, b - a)
    return smax(d, .0 - y, .05)

# ------------------------------------------------------------------ the shepherd of the trees
def _ent():
    r = np.random.RandomState(5); L = []
    def br(a, dirv, ln, rad, dep):
        d = np.array(dirv, float); d /= np.linalg.norm(d); b = a + d * ln * .5 + r.randn(3) * ln * .08; e = a + d * ln + np.array([0, ln * .12, 0]) + r.randn(3) * ln * .10; L.append(([[*a, rad], [*b, rad * .80], [*e, rad * .58]], dep))
        if dep:
            for k in range(3 if dep > 1 else 2): br(a + (e - a) * (.55 + .45 * k / 2), d * .8 + np.array([0, .25, 0]) + r.randn(3) * .65, ln * .66, rad * .52, dep - 1)
    for k in range(7): t = k / 7 * 2 * pi + .35; br(np.array([-.25 + .55 * C(t), 11.3, .60 * S(t)]), [C(t) * .85 - .15, .95, S(t) * .9], 2.0, .26, 2)
    return L
ENT = _ent()
def ent(p):
    y = p[:, 1]; d = tube(p, [[0, 2.7, 0, 1.05], [-.12, 5.2, 0, 1.12], [-.05, 7.6, 0, 1.30], [.0, 8.8, 0, 1.02], [.12, 10.2, 0, .98], [.02, 11.4, 0, .90]], 5, .2)
    for s in (1, -1):
        fx = .9 if s > 0 else -.75
        d = smin(d, tube(p, [[0, 3.5, s * .55, .85], [.35 + fx * .4, 2.2, s * 1.05, .66], [fx, .9, s * 1.25, .60], [fx + .1, .25, s * 1.3, .62]], 5, .1), .30)
        for i in range(6): t = (i / 6 * 2 * pi) + .4 * s; d = smin(d, tube(p, [[fx + .2 * C(t), .55, s * 1.3 + .2 * S(t), .36], [fx + 1.0 * C(t), .20, s * 1.3 + .9 * S(t), .24], [fx + 1.75 * C(t + .2), .06, s * 1.3 + 1.5 * S(t + .2), .13], [fx + 2.5 * C(t + .1), -.12, s * 1.3 + 2.2 * S(t + .1), .06]], 4, .03), .14)
    # one arm raised as if to speak, the other hanging, long root fingers
    A = [[0, 8.15, 1.05, .55], [.45, 7.6, 2.35, .42], [1.55, 7.9, 3.0, .36], [2.55, 9.0, 2.75, .27]]; B = [[0, 8.15, -1.05, .55], [-.05, 6.6, -2.2, .43], [.55, 4.9, -2.5, .36], [1.15, 3.45, -2.35, .27]]
    d = smin(d, tube(p, A, 6, .05), .32); d = smin(d, tube(p, B, 6, .05), .32)
    for i in range(5):
        u = (i - 2) * .30; d = smin(d, tube(p, [[2.5, 8.95, 2.75, .20], [2.85 + .1 * C(u * 3), 9.45, 2.75 + u * .8, .13], [3.05, 10.0, 2.75 + u * 1.7, .09], [3.30, 10.35 - abs(u) * .4, 2.75 + u * 2.1, .035]], 4), .07)
        d = smin(d, tube(p, [[1.12, 3.5, -2.35, .20], [1.40, 3.0, -2.35 + u * .7, .13], [1.55, 2.4, -2.35 + u * 1.1, .09], [1.45, 1.95 + abs(u) * .4, -2.35 + u * 1.3, .035]], 4), .07)
    # the face: deep eyes, a long nose like a broken bough, a beard of roots and moss
    q = p - v(.12, 10.0, 0); m = mirror(q); d = smin(d, ellipsoid(m, (.80, .52, .38), (.34, .17, .42), roll=.30), .10); d = smax(d, -ellipsoid(m, (1.08, .24, .38), (.32, .17, .22)), .09); d = np.minimum(d, sphere(m, (.80, .24, .38), .16))
    d = smin(d, tube(q, [[.86, .55, 0, .17], [1.16, .10, .02, .20], [1.36, -.28, .03, .26], [1.22, -.45, .02, .20]], 5, .04), .10); d = smin(d, ellipsoid(m, (.72, -.12, .56), (.30, .22, .24)), .12); d = smax(d, -ellipsoid(q, (1.0, -.68, 0), (.35, .07, .44)), .08); d = smin(d, ellipsoid(q, (.90, -.86, 0), (.26, .13, .38)), .08)
    for i in range(9): u = (i - 4) * .155; d = smin(d, tube(q, [[.92 - abs(u) * .55, -.85 - abs(u) * .1, u, .13], [1.18 - abs(u) * .5, -1.5, u * 1.25, .11], [1.02 + .1 * S(i * 2.1), -2.2, u * 1.35 + .08 * S(i * 1.7), .075], [1.14, -2.9 + abs(u) * 1.3 + .3 * S(i * 3.0), u * 1.1, .02]], 5, .02), .05)
    for P, dep in ENT:
        d = smin(d, tube(p, P, 3), .10)
    # bark: long ridges that run with the trunk
    w = fbm(p * v(.5, .25, .5), 3); a = ang(p); g = np.abs(S(a * 11 + w * 7 + 1.2 * S(y * .8))); n = noise(p * v(3.2, .8, 3.2)); k = clamp((12.4 - y) / 1.5); return d + k * (.085 * (1 - g) ** 1.5 * step(.35, .7, length(p * v(1, 0, 1))) - .07 * np.abs(n)) - .03 * fbm(p * v(7, 2.5, 7), 3)

# ------------------------------------------------------------------ the dragon: lying along a ridge at y = 0 that runs with z
NECK = [[1.5, 3.2, -7.2, 2.25], [2.6, 5.3, -10.2, 1.95], [5.4, 8.9, -11.0, 1.65], [9.0, 11.8, -8.8, 1.45], [12.6, 12.6, -5.2, 1.32], [15.2, 11.7, -2.2, 1.25]]
BODY = [[0, 2.4, 10.5, 1.55], [0, 2.9, 7.0, 2.45], [0, 3.1, 2.5, 2.75], [.3, 3.4, -2.5, 3.0], [1.2, 3.4, -6.4, 2.6]]
TAIL = [[0, 2.5, 9.5, 1.75], [-.4, 1.6, 14.0, 1.35], [-2.6, -1.2, 17.0, 1.05], [-6.5, -5.6, 16.4, .82], [-9.6, -9.4, 12.0, .62], [-11.6, -11.6, 6.2, .44], [-13.2, -12.4, 1.0, .28], [-14.2, -11.0, -3.6, .15]]
HEAD = (16.0, 11.3, -1.5); HYAW, HPIT = 0.05, -.34
HS = 1.28
def dhead(p):
    if away(p, (9, 5, -7), (25, 18, 4)) > FAR[0]: return np.full(len(p), 9.0, F)
    q = rot(p, HEAD, HYAW, HPIT) / HS; m = mirror(q)
    d = ellipsoid(q, (.1, .1, 0), (1.55, .95, 1.05)); up = tube(q, [[.6, .10, 0, .95], [2.2, -.02, 0, .70], [3.7, -.10, 0, .56], [4.55, -.16, 0, .46]], 4, .1); d = smin(d, up, .3)
    d = smin(d, ellipsoid(m, (.95, .62, .62), (.95, .24, .30), pitch=-.10, roll=.3), .16); d = smin(d, ellipsoid(m, (4.35, .20, .26), (.42, .24, .20)), .12); d = smax(d, -ellipsoid(m, (4.62, .26, .30), (.20, .09, .09)), .05)   # brows, nostrils
    d = smax(d, -ellipsoid(m, (1.60, .30, .86), (.46, .24, .30), yaw=.18), .07); d = np.minimum(d, sphere(m, (1.50, .30, .62), .27))
    mouth = ellipsoid(q, (3.5, -.55, 0), (2.9, .24, 1.3)); d = smax(d, -mouth, .06)
    j = tube(q, [[-.2, -.55, 0, .62], [1.4, -1.02, 0, .52], [3.2, -1.30, 0, .40], [4.35, -1.38, 0, .33]], 4, .08); j = smax(j, -ellipsoid(q, (2.9, -.80, 0), (2.2, .34, .36), pitch=-.10), .08); d = smin(d, j, .12)
    d = smin(d, ellipsoid(m, (-.2, -.35, .72), (.85, .62, .38)), .2)
    for i in range(8):                       # teeth
        x = 1.75 + i * .40; w = .47 - .024 * i; L = (.42, .30, .46, .28, .38, .30, .55, .36)[i]; d = np.minimum(d, cone(m, (x, -.36 - .01 * i, w), (x + .05, -.36 - L, w * 1.02), .095, .012)); d = np.minimum(d, cone(m, (x + .2, -.98 - .035 * i, w * .92), (x + .22, -.98 - .035 * i + L * .8, w * .98), .085, .012))
    d = np.minimum(d, tube(q, [[1.2, -.78, 0, .24], [2.6, -.98, 0, .20], [3.7, -.92, .05, .12], [4.1, -.80, .06, .05]], 4))          # tongue
    for (a, b, c, e) in (([-.5, .62, .55, .36], [-2.0, 1.15, .95, .27], [-3.6, 1.25, 1.25, .17], [-5.0, 1.9, 1.35, .02]), ([-.6, .1, .95, .24], [-1.6, .22, 1.5, .17], [-2.5, .2, 1.8, .10], [-3.3, .5, 1.95, .015]), ([-.2, -.55, 1.0, .20], [-1.0, -.72, 1.42, .13], [-1.7, -.72, 1.62, .015], [-1.75, -.72, 1.63, .012])):
        h = tube(m, [a, b, c, e], 5); d = smin(d, h - .02 * S(length(m - v(*a[:3])) * 11), .10)
    for i in range(3): d = smin(d, cone(m, (1.9 + i * .75, .55 - .13 * i, .12), (1.65 + i * .75, .95 - .17 * i, .14), .15 - .02 * i, .015), .05)
    for i in range(4): d = smin(d, cone(m, (.3 + i * .85, -1.10 - .10 * i, .34 - .03 * i), (.05 + i * .85, -1.62 - .08 * i, .42), .12, .015), .05)
    a, b = cells(q * 3.1); bony = step(.0, .5, np.abs(q[:, 2]) + clamp(1.6 - q[:, 0]) * .4); d = d - .045 * clamp((b - a) * 2.4) * clamp(1.9 - np.abs(d) * 6) * bony * step(-.9, -.5, q[:, 1])
    return d * HS
def spikes(p, P, n, h0, h1, i0=0.0, i1=1.0, lean=.6):
    Q = spline(P, 8); d = np.full(len(p), 9.0, F); m = len(Q) - 1
    for i in range(n):
        t = i0 + (i1 - i0) * i / (n - 1); f = t * m; a = int(min(f, m - 1)); c = Q[a] + (Q[a + 1] - Q[a]) * (f - a); u = Q[a + 1][:3] - Q[a][:3]; u /= np.linalg.norm(u); up = np.array([0, 1.0, 0]) - u * u[1]; up /= max(np.linalg.norm(up), .2); h = h0 + (h1 - h0) * i / (n - 1); b = c[:3] + up * c[3] * .82; e = c[:3] + up * (c[3] + h) + u * h * lean
        w = h * .62; d = np.minimum(d, tri(p, b - u * w, b + u * w * .8, e, .05 + .03 * h))
    return d
def dragon(p):
    m = p
    body, tb = tube(p, BODY, 6, .3, True); d = body; d = smin(d, ellipsoid(p, (.6, 2.6, -4.6), (2.9, 2.9, 3.6)), .5); d = smax(d, -(p[:, 1] - .05 - .0 * p[:, 2]) - 1.2, .5)
    nk, tn = tube(p, NECK, 6, .12, True); tl, tt = tube(p, TAIL, 7, .1, True); d = smin(d, nk, .8); d = smin(d, tl, .6)
    # haunches and feet astride the ridge; the roof falls away at 46 degrees on both sides
    for s in (1, -1):
        d = smin(d, tube(p, [[s * 1.3, 2.7, 7.4, 1.75], [s * 3.3, 2.0, 5.0, 1.45], [s * 4.1, -.9, 6.9, .82], [s * 4.3, -3.2, 5.9, .58]], 5, .15), .55); d = smin(d, tube(p, [[s * 1.6, 3.1, -5.2, 1.35], [s * 3.3, 1.7, -4.4, .95], [s * 3.9, -1.0, -5.6, .66], [s * 4.5, -3.3, -6.6, .52]], 5, .12), .5)
        for z0, z1 in ((5.9, 4.0), (-6.6, -8.4)):
            for i in range(4):
                u = (i - 1.5) * .72; d = smin(d, tube(p, [[s * 4.4, -3.3, z0, .50], [s * (4.9 + .1 * i), -3.65, (z0 + z1) / 2 + u * .7, .36], [s * (5.4 + .2 * i), -4.55, z1 + u, .30], [s * (5.55 + .2 * i), -4.95, z1 - .1 + u, .26]], 4, .03), .16); d = np.minimum(d, tube(p, [[s * (5.55 + .2 * i), -4.9, z1 - .05 + u, .23], [s * (5.95 + .2 * i), -5.1, z1 - .45 + u, .15], [s * (6.1 + .2 * i), -5.75, z1 - .7 + u, .02]], 3))
    # belly plates and scales
    n = noise(p * .5); a, b = cells(p * 1.15); d = d - .075 * clamp((b - a) * 2.2) - .05 * n
    bel = clamp((-(p[:, 1] - lerp(tn, [0, 1], [3, 12])) ) , 0, 1); rib = np.where(nk < body, 1 - 2 * np.abs(S(tn * 58)), 0) * clamp(1.2 - np.abs(nk), 0, 1); d = d - .05 * rib * bel
    d = np.minimum(d, spikes(p, BODY[::-1], 9, 1.7, 1.5, .10, .95)); d = np.minimum(d, spikes(p, NECK, 13, 1.7, .75, .0, .97, -.6)); d = np.minimum(d, spikes(p, TAIL, 26, 1.35, .30, .06, .96))
    d = np.minimum(d, np.minimum(tri(p, (-14.0, -11.2, -3.0), (-14.4, -10.3, -6.4), (-15.6, -9.4, -4.4), .07), tri(p, (-14.0, -11.2, -3.0), (-14.4, -10.3, -6.4), (-13.0, -10.2, -4.9), .07)))
    return smin(d, dhead(p), .35)
def dparts(p):
    """how far along the neck, how much of the tail tip"""
    nk, tn = tube(p, NECK, 6, 0, True); tl, tt = tube(p, TAIL, 6, 0, True); hd = ellipsoid(p, HEAD, (6, 4, 4)); bd = tube(p, BODY, 4)
    k = np.where((nk < tl) & (nk < bd), tn, 0); k = np.where((hd < 0) & (p[:, 0] > 9), np.maximum(k, clamp((p[:, 0] - 9) / 5, 0, 1)), k); k = np.where(p[:, 0] > 14, 1, k); t = np.where((tl < nk) & (tl < bd), tt, 0); return k, t
# a wing, spread from the shoulder at the origin: x outwards, y up, z back. Bones, and skin sagging between them
WEL, WWR = (4.6, 5.4, 1.6), (6.4, 13.0, -1.4); TIPS = [(17.5, 17.0, 1.5), (18.2, 9.4, 6.6), (14.4, 3.4, 9.4), (8.2, .4, 9.8)]
FING = [[[*WWR, .30], [*((np.array(WWR) + T) / 2 + np.array([.9, 1.7, -.3]) * (1 - .2 * i)), .19], [*T, .05]] for i, T in enumerate(np.array(TIPS))]
def wing(p):
    d = tube(p, [[-.6, -.5, .3, .95], [2.2, 2.4, 1.2, .72], [*WEL, .50]], 5, .05); d = smin(d, tube(p, [[*WEL, .50], [5.2, 9.2, .3, .40], [*WWR, .38]], 5), .2); d = smin(d, sphere(p, WEL, .62), .2); d = smin(d, sphere(p, WWR, .55), .2)
    d = smin(d, tube(p, [[*WWR, .30], [6.0, 14.3, -1.7, .20], [5.0, 15.3, -2.6, .03]], 4), .12)
    for P in FING: d = smin(d, tube(p, P, 6), .08)
    return d - .03 * noise(p * 1.8)
def skin():
    """the membrane: a sheet from finger to finger that sags in the wind and is scalloped at its edge"""
    L = [spline(q, 9)[:, :3] for q in FING] + [spline([[*WEL], [3.2, 2.6, 4.2], [1.0, -1.4, 7.4]], 18)[:, :3]]; W = np.array(WWR); V, T = [], []
    for A, B in zip(L[:-1], L[1:]):
        m, k, o = len(A), 9, len(V)
        for i in range(m):
            t = i / (m - 1)
            for j in range(k):
                u = j / (k - 1); c = A[i] + (B[i] - A[i]) * u; s = np.sin(u * pi); w = np.linalg.norm(A[i] - B[i]); V.append(c + np.array([-.50, .12, -.30]) * s * w * .20 + (W - c) * s * .20 * t ** 3 + np.array([1, 0, 0]) * .05 * np.sin(u * 19 + i * .5) * s * t)
        T += [q for i in range(m - 1) for j in range(k - 1) for q in ([o + i * k + j, o + i * k + j + 1, o + (i + 1) * k + j], [o + i * k + j + 1, o + (i + 1) * k + j + 1, o + (i + 1) * k + j])]
    V, T = np.array(V), np.array(T); N = np.zeros_like(V); c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for i in range(3): np.add.at(N, T[:, i], c)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); T = T[np.linalg.norm(c, axis=1) > 1e-7]; return V, N, T

# ------------------------------------------------------------------ a gargoyle, crouching at the edge of a wall
def gargoyle(p):
    m = mirror(p); d = ellipsoid(p, (-.05, .95, 0), (.42, .62, .42), pitch=-.35); d = smin(d, ellipsoid(p, (.15, 1.35, 0), (.40, .40, .48)), .2)
    d = smin(d, tube(m, [[-.15, .55, .28, .30], [.42, .82, .50, .22], [.18, .28, .52, .15], [.35, .08, .52, .13]], 4, .03), .10); d = smin(d, tube(m, [[.15, 1.45, .42, .20], [.38, 1.0, .58, .15], [.62, .45, .30, .12], [.68, .12, .24, .11]], 4, .03), .08)
    for i in range(3): d = smin(d, tube(m, [[.68, .10, .16 + .08 * i, .06], [.84, .06, .12 + .12 * i, .05], [.92, -.08, .12 + .13 * i, .02]], 3), .02); d = smin(d, tube(m, [[.38, .08, .44 + .08 * i, .06], [.56, .05, .42 + .12 * i, .05], [.64, -.06, .42 + .13 * i, .02]], 3), .02)
    q = rot(p, (.55, 1.62, 0), 0, -.12); h = mirror(q); g = ellipsoid(q, (0, .05, 0), (.28, .24, .23)); g = smin(g, ellipsoid(q, (.22, -.06, 0), (.24, .14, .15)), .08); g = smin(g, ellipsoid(h, (.17, .13, .10), (.13, .05, .09), roll=.35), .04); g = smax(g, -ellipsoid(h, (.24, .06, .12), (.07, .045, .06)), .03); g = np.minimum(g, sphere(h, (.19, .055, .11), .045)); g = smax(g, -ellipsoid(q, (.36, -.12, 0), (.22, .055, .15)), .03); g = smin(g, ellipsoid(q, (.20, -.21, 0), (.22, .06, .12)), .04)
    for x in (.28, .36, .42): g = np.minimum(g, cone(h, (x, -.06, .10 - .1 * (x - .28)), (x + .01, -.16, .10), .022, .004))
    g = smin(g, tube(h, [[-.05, .20, .14, .075], [-.18, .40, .20, .055], [-.12, .60, .24, .012]], 4), .03); g = smin(g, smax(ellipsoid(h, (-.10, .10, .33), (.10, .10, .20), roll=-.5), -ellipsoid(h, (-.04, .12, .34), (.07, .06, .15), roll=-.5), .02), .03); d = smin(d, g, .10)
    # bat wings folded upwards
    d = smin(d, tube(m, [[-.25, 1.45, .22, .12], [-.55, 1.95, .55, .085], [-.75, 2.60, .72, .06], [-.62, 2.85, .74, .015]], 4), .05)
    for T in ((-.95, 1.55, 1.10), (-1.0, .95, .80), (-.85, .55, .45)): d = smin(d, tube(m, [[-.74, 2.55, .71, .05], [(-.74 + T[0]) / 2 - .14, (2.55 + T[1]) / 2, (.71 + T[2]) / 2 + .12, .04], [*T, .015]], 4), .02)
    W = [(-.55, 1.95, .55), (-.74, 2.55, .71), (-.95, 1.55, 1.10), (-1.0, .95, .80), (-.85, .55, .45), (-.25, 1.2, .15)]
    for a, b, c in ((0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)): d = smin(d, tri(m, W[a], W[b], W[c], .025), .04)
    d = smin(d, tube(p, [[-.35, .45, 0, .12], [-.75, .25, .25, .09], [-.65, .10, .75, .06], [-.2, .08, .95, .03]], 5), .06); return d - .02 * fbm(p * 5, 3)

# ------------------------------------------------------------------ the spider in the alley, belly down at y = 0
def spider(p):
    m = mirror(p); d = ellipsoid(p, (-1.55, .35, 0), (1.35, .98, 1.12), pitch=-.18); d = smin(d, ellipsoid(p, (.10, 0, 0), (.78, .42, .66)), .12); d = smin(d, ellipsoid(p, (.72, .06, 0), (.38, .34, .42)), .12); d = d - .05 * np.abs(noise(p * 3.5))
    for x, y, z, r in ((1.02, .20, .10, .10), (.98, .30, .24, .08), (.95, .06, .27, .08), (.80, .36, .12, .06)): d = np.minimum(d, sphere(m, (x, y, z), r))
    d = smin(d, tube(m, [[.92, -.10, .16, .16], [1.10, -.42, .18, .13], [1.02, -.78, .12, .05], [.90, -.92, .06, .01]], 4), .05); d = smin(d, tube(m, [[.85, -.05, .36, .10], [1.35, .10, .55, .08], [1.60, -.45, .48, .05]], 4), .05)
    for a, L, h in ((.75, 1.1, 1.0), (.25, .95, 1.15), (-.22, .95, 1.1), (-.72, 1.2, 1.0)):
        c, s = C(a), S(a); g = lambda r, y, w: [.15 + s * r * 1.05, y, .35 + c * r, w]; d = smin(d, tube(m, [g(.1, .0, .17), g(1.0 * L, 1.25 * h, .13), g(1.35 * L, 1.45 * h, .15), g(2.5 * L, .35, .09), g(3.0 * L, -.55, .08), g(3.5 * L, -1.35, .02)], 5), .05)
    return d
# ------------------------------------------------------------------ the head of the ram: a wolf's, cast in iron
def wolf(p):
    m = mirror(p); d = ellipsoid(p, (0, .05, 0), (.85, .72, .68)); d = smin(d, tube(p, [[.4, .05, 0, .52], [1.25, -.10, 0, .34], [1.75, -.14, 0, .27]], 4, .05), .2); d = smin(d, ellipsoid(m, (.62, .36, .28), (.48, .13, .22), pitch=-.3, roll=.35), .08); d = smax(d, -ellipsoid(m, (.88, .20, .40), (.22, .09, .14), yaw=.3), .05); d = np.minimum(d, sphere(m, (.78, .19, .33), .10)); d = smin(d, ellipsoid(p, (1.98, -.02, 0), (.15, .13, .18)), .05)
    d = smax(d, -ellipsoid(p, (1.45, -.34, 0), (1.0, .13, .5)), .05); d = smin(d, tube(p, [[.1, -.45, 0, .36], [1.0, -.60, 0, .24], [1.62, -.62, 0, .18]], 4, .05), .06)
    for x, L in ((1.80, .34), (1.55, .16), (1.35, .16), (1.15, .18)): d = np.minimum(d, cone(m, (x, -.28, .17), (x, -.28 - L, .18), .055, .006)); d = np.minimum(d, cone(m, (x - .12, -.50, .14), (x - .12, -.50 + L * .8, .15), .05, .006))
    d = smin(d, smax(cone(m, (-.25, .45, .42), (-.42, 1.25, .52), .27, .03), -cone(m, (-.05, .50, .47), (-.30, 1.15, .53), .17, .02), .04), .08)
    fur = clamp((.3 - p[:, 0]) * 1.5) * clamp((.6 - p[:, 1]) * 4); return d - fur * .10 * np.abs(noise(p * v(1.6, 5, 5))) * 1.6 - .015 * noise(p * 9)
# ------------------------------------------------------------------ the white tree
def _white():
    r = np.random.RandomState(11); L = []; T = []
    def br(a, d, ln, rad, dep):
        d = d / np.linalg.norm(d); n = np.cross(d, [0, 1, 0]); n = n / max(np.linalg.norm(n), .1); b = a + d * ln * .5 + n * ln * .14 * r.choice([-1, 1]) + r.randn(3) * ln * .05; e = a + d * ln + r.randn(3) * ln * .10; rad = max(rad, .062); L.append([[*a, rad], [*b, rad * .80], [*e, rad * .62 if dep else .03]])
        if dep == 0: T.append(e); return
        k = 3 if dep > 2 else 2
        for i in range(k): br(e if i == 0 else a + (e - a) * r.uniform(.6, .95), d * .75 + np.array([0, .12 if dep > 1 else -.05, 0]) + r.randn(3) * .52, ln * r.uniform(.66, .80), rad * (.60 if i == 0 else .46), dep - 1)
    for k in range(6): t = k / 6 * 2 * pi + .3; br(np.array([.25 * C(t), 3.9 + .25 * (k % 3), .25 * S(t)]), np.array([C(t), .75 + .35 * (k % 2), S(t)]), 2.7, .36, 3)
    return L, np.array(T)
WHITE, WTIPS = _white()
def white(p):
    d = tube(p, [[.1, -.2, 0, 1.05], [-.12, 1.2, .1, .70], [.16, 2.6, -.05, .62], [0, 4.2, 0, .66]], 6, .1)
    for i in range(8): t = i / 8 * 2 * pi + .2; d = smin(d, tube(p, [[.45 * C(t), .75, .45 * S(t), .34], [1.15 * C(t + .15), .22, 1.15 * S(t + .15), .24], [2.0 * C(t + .1), .04, 2.0 * S(t + .1), .14], [2.9 * C(t + .3), -.12, 2.9 * S(t + .3), .05]], 5, .02), .22)
    for P in WHITE:
        d = smin(d, tube(p, P, 3), .10)
    a = ang(p); return d - .05 * S(a * 5 + p[:, 1] * 1.6) * clamp(4.4 - p[:, 1]) - .02 * noise(p * v(5, 1.5, 5))

# ------------------------------------------------------------------ one of the watch that walks at night, two metres, a lantern held out before it
def wraith(p):
    d = gown(p, [0, .35, .9, 1.35, 1.60, 1.72], [.56, .44, .33, .27, .20, .10], [.58, .46, .36, .34, .29, .12], 9, [.10, .08, .05, .03, .015, .0], .5, cx=[-.16, -.08, 0, .02, .02, .02])
    h = ellipsoid(p, (.03, 1.80, 0), (.205, .25, .185), pitch=-.10); h = smin(h, tube(p, [[-.06, 1.98, 0, .11], [-.20, 1.96, 0, .06], [-.30, 1.84, 0, .02]], 4), .08); h = smin(h, ellipsoid(p, (0, 1.58, 0), (.22, .13, .30)), .10)
    h = smax(h, -ellipsoid(p, (.20, 1.76, 0), (.17, .185, .115)), .03); d = smin(d, h, .05)                      # the hood is empty
    for z, P in ((1, [[.0, 1.45, .26, .11], [.18, 1.18, .34, .12], [.52, 1.22, .22, .13]]), (-1, [[.0, 1.45, -.26, .11], [.10, 1.10, -.36, .12], [.30, .95, -.20, .12]])):
        d = smin(d, tube(p, P, 6), .06); x, y, w, _ = P[2]; d = smin(d, smax(ellipsoid(p, (x, y - .16, w), (.10, .26, .07)), p[:, 1] - y - .06, .03), .06); d = smin(d, sphere(p, (x + .13, y, w), .045), .03)
    d = np.minimum(d, tube(p, [[.65, 1.22, .22, .016], [.68, 1.10, .22, .016]], 3)); q = p - v(.68, .92, .22); r = np.maximum(np.abs(q[:, 0]) * .866 + np.abs(q[:, 2]) * .5, np.abs(q[:, 2]))
    d = np.minimum(d, smax(r - .085, np.abs(q[:, 1]) - .10, .01)); d = np.minimum(d, cone(p, (.68, 1.02, .22), (.68, 1.11, .22), .105, .02)); return np.minimum(d, box(p, (.68, .81, .22), (.09, .015, .09), .01)) - .006 * fbm(p * 7, 3)
# ------------------------------------------------------------------ the rock that holds the sword, split by frost, with the slit in its crown
def boulder(p):
    q = p + .16 * np.stack([noise(p * 1.1 + 3), noise(p * 1.1 + 17), noise(p * 1.1 + 31)], 1); d = ellipsoid(q, (0, .35, 0), (2.0, 1.65, 1.75))
    for nx, ny, nz, h in ((.25, .95, .1, 1.62), (.9, .35, .3, 1.55), (-.7, .5, .55, 1.50), (.1, .4, -.95, 1.42), (-.55, .6, -.6, 1.48), (.4, .45, .8, 1.52)): L = (nx * nx + ny * ny + nz * nz) ** .5; d = smax(d, (q[:, 0] * nx + q[:, 1] * ny + q[:, 2] * nz) / L - h, .10)
    for c, r in (((1.75, .10, 1.15), (.85, .62, .75)), ((-1.55, .05, 1.35), (.70, .50, .62)), ((-1.5, .0, -1.2), (.55, .42, .6)), ((1.0, .0, -1.75), (.5, .36, .42))): d = smin(d, ellipsoid(q, c, r), .10)
    a, b = cells(q * v(.9, 1.5, .9) + 5); d = d + .075 * np.exp(-((b - a) / .07) ** 2) - .07 * fbm(p * 2.2, 4) + .02 * np.abs(noise(q * v(2, 9, 2)))
    return smax(d, -box(p, (.05, 1.75, 0), (.20, .5, .06), .01, yaw=-.5), .03)
FIGURES = {
    'king': dict(fn=king, lo=(-2.6, -.05, -2.9), hi=(2.4, 10.4, 2.9), cell=.040, tris=40000),
    'queen': dict(fn=queen, lo=(-2.9, -.05, -2.6), hi=(3.1, 10.3, 2.6), cell=.042, tris=34000),
    'troll': dict(fn=troll, lo=(-2.9, -.05, -3.2), hi=(2.6, 7.0, 3.8), cell=.045, tris=11000),
    'ent': dict(fn=ent, lo=(-6.5, -.3, -6.5), hi=(6.5, 18.5, 6.5), cell=.075, tris=26000, shade=(.2, .6, 1.4)),
    'dragon': dict(fn=dragon, lo=(-17, -14, -14), hi=(23, 17, 19), cell=.12, tris=46000, parts=dparts, slack=1.6, shade=(.4, 1.1, 2.6)),
    'wing': dict(fn=wing, lo=(-2, -4, -4), hi=(20, 20, 11), cell=.09, tris=4000, shade=(.3, .8), extra=skin),
    'gargoyle': dict(fn=gargoyle, lo=(-1.2, -.2, -1.3), hi=(1.1, 3.0, 1.3), cell=.020, tris=3600, shade=(.1, .3, .8)),
    'spider': dict(fn=spider, lo=(-3.8, -1.6, -4.6), hi=(4.0, 1.9, 4.6), cell=.032, tris=5200, shade=(.15, .5, 1.2)),
    'wolf': dict(fn=wolf, lo=(-1.2, -1.2, -1.0), hi=(2.4, 1.5, 1.0), cell=.024, tris=4200, shade=(.1, .3, .8)),
    'wraith': dict(fn=wraith, lo=(-.75, -.05, -.75), hi=(.95, 2.15, .75), cell=.017, tris=3400, shade=(.05, .15, .4)),
    'boulder': dict(fn=boulder, lo=(-2.6, -.3, -2.7), hi=(2.9, 2.4, 2.5), cell=.035, tris=5200, shade=(.1, .3, .9)),
    'white': dict(fn=white, lo=(-9, -.3, -9), hi=(9, 14, 9), cell=.06, tris=17000, shade=(.15, .5, 1.2)),
}
