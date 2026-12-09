/* עופות דורסים - birds of prey, for the balloon to share the air with and for
 * the visitor to become (Ori, 9/12/2026).
 *
 * Two requests in one message. The first: "raptors that fly beside the balloon
 * and sometimes rest on the basket". The second: one more aircraft, a hawk,
 * "so the user sees the world through the eyes of the raptors they saw from
 * the balloon". So this file is one bird, used twice:
 *
 *   makeFlock    the birds around the basket. They live in balloon.js's scene,
 *                under its dawn light, and are flown here: they circle in the
 *                air the balloon drifts in, come past close, and now and then
 *                one of them turns in, flares, and lands on the rim a metre
 *                from your hands. It looks about, it looks at you, and when
 *                the burner roars it flinches or leaves.
 *   makeHawkRig  the same bird with a camera on its back, between the
 *                shoulders, the way the famous films from the backs of eagles
 *                are shot: the head ahead of you, turning into the turn and
 *                staying level while the world banks, a wing on either side
 *                beating when you beat. explore.js flies it; this draws it.
 *
 * The birds are the four a person in Pardes Hanna actually sees overhead:
 * the sparrowhawk (נץ מצוי), the kestrel (בז מצוי), the buzzard (עקב חורף)
 * and the black kite (דיה שחורה). Their sizes are the real ones, which is
 * most of what tells them apart at a distance, and each is painted in its own
 * colours: barred breast, banded tail, the dark wrist patch under a buzzard's
 * wing, the kite's fork.
 *
 * Like the basket, everything is made here. No model files, no pictures: a
 * body is a lathe, a wing is two flat panels hinged at the wrist with the
 * outline of the feathers cut out of them by a texture drawn at load, a tail
 * is seven feathers on one pivot that fan and close. A wing as a cut-out is
 * the right amount of bird for something seen from across the air, and close
 * up, on the rim, the wings are folded and it is the body, the head and the
 * eye that are looked at.
 *
 * Three.js is handed in by whoever calls (balloon.js has already fetched it).
 */
'use strict';

const Raptor = (() => {
  const RAD = Math.PI / 180;
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
  const wrap = (a) => { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; };

  /* ---------- the four birds ----------
   *
   * span and len are metres, the middle of each species' range. `wing` is the
   * outline: 'round' is the broad fingered wing of a soaring or a woodland
   * bird, 'point' the falcon's. `dihedral` is how the wings are held in a
   * glide, degrees above flat: a buzzard soars in a shallow V, a kite flat
   * and a little arched. `sweep` is how far the hand is carried back from
   * the wrist while gliding, which is the kite's whole silhouette. */
  const SPECIES = {
    hawk: {
      name: 'נץ מצוי', span: 0.72, len: 0.36, wing: 'round', chord: 0.30, fingers: 5,
      top: [96, 92, 90], dark: [58, 56, 56], under: [240, 234, 224], bar: [128, 84, 58], barStyle: 'bars',
      head: [104, 100, 98], throat: [236, 230, 220], iris: [244, 196, 34], cere: [226, 196, 52], legs: [234, 198, 58],
      tail: { len: 0.19, w: 0.045, n: 7, fork: 0, bands: 4, tip: [236, 232, 224] },
      dihedral: 3, sweep: 0.12, flapHz: 5.2, glide: 0.55, v: 10.5
    },
    kestrel: {
      name: 'בז מצוי', span: 0.76, len: 0.34, wing: 'point', chord: 0.24, fingers: 0,
      top: [168, 96, 52], dark: [44, 36, 32], under: [236, 214, 176], bar: [84, 58, 40], barStyle: 'streaks',
      head: [126, 134, 146], throat: [240, 226, 196], iris: [40, 30, 24], cere: [232, 200, 48], legs: [236, 200, 54],
      tail: { len: 0.17, w: 0.04, n: 7, fork: 0, bands: 1, tip: [232, 228, 220], base: [140, 148, 160] },
      dihedral: 2, sweep: 0.2, flapHz: 6.0, glide: 0.4, v: 10
    },
    buzzard: {
      name: 'עקב חורף', span: 1.24, len: 0.54, wing: 'round', chord: 0.29, fingers: 5,
      top: [104, 78, 54], dark: [56, 42, 32], under: [226, 208, 178], bar: [112, 80, 52], barStyle: 'blotch',
      head: [98, 74, 52], throat: [214, 194, 164], iris: [60, 40, 26], cere: [228, 200, 60], legs: [230, 198, 62],
      tail: { len: 0.21, w: 0.07, n: 7, fork: 0, bands: 6, tip: [208, 190, 160] },
      dihedral: 9, sweep: 0.04, flapHz: 3.4, glide: 0.85, v: 11, carpal: true
    },
    /* The one that is flown (9/12/2026, the second version). The first hawk
     * you could be was the sparrowhawk, true to the word נץ and wrong for the
     * wish: 72 cm of wing beating five times a second is a hummingbird from
     * behind, and Ori said so. What he wanted was to soar. Bonelli's eagle,
     * עיט ניצי, "the hawk-eagle", has the word in its name and the wings for
     * it: a metre and two thirds across, held flat, beaten slowly and seldom.
     * It nests in Israel, and it hunts the way the wish was put: from high
     * up, in a stoop, onto partridges and hares. Dark above with a pale patch
     * on the back, white below and streaked, a dark band along the underside
     * of each wing, a grey tail with a broad black end. */
    eagle: {
      name: 'עיט ניצי', span: 1.66, len: 0.68, wing: 'round', chord: 0.25, fingers: 7,
      top: [86, 66, 50], dark: [38, 30, 26], under: [240, 234, 222], bar: [70, 52, 40], barStyle: 'streaks',
      head: [96, 76, 58], throat: [232, 222, 204], iris: [236, 190, 60], cere: [232, 204, 70], legs: [236, 206, 80],
      tail: { len: 0.27, w: 0.055, n: 9, fork: 0, bands: 1, tip: [214, 206, 192], base: [112, 100, 90] },
      dihedral: 3, sweep: 0.06, flapHz: 2.1, glide: 0.95, v: 13, carpal: true, mantle: true, girth: 0.8
    },
    kite: {
      name: 'דיה שחורה', span: 1.48, len: 0.56, wing: 'round', chord: 0.23, fingers: 6,
      top: [84, 62, 46], dark: [44, 34, 28], under: [112, 84, 62], bar: [60, 44, 34], barStyle: 'streaks',
      head: [136, 122, 108], throat: [150, 132, 114], iris: [196, 168, 110], cere: [226, 198, 62], legs: [226, 194, 60],
      tail: { len: 0.27, w: 0.06, n: 7, fork: 0.22, bands: 5, tip: [104, 80, 60] },
      dihedral: 0, sweep: 0.3, flapHz: 2.8, glide: 0.9, v: 10.5, window: true
    }
  };

  /* ---------- paint ---------- */

  function rng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
  const mix = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];

  function canvasOf(w, h) {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    return c;
  }

  /** The body's coat, unrolled: across is around the bird, with the middle of
   *  the picture the back and both edges meeting along the belly; up is from
   *  the tail to the neck. Dark and scalloped above, pale below with the
   *  species' own marks - a sparrowhawk's fine bars, a kestrel's streaks, a
   *  buzzard's blotches under a paler band across the chest. */
  function coat(sp, seed) {
    const W = 256, H = 256;
    const c = canvasOf(W, H);
    const g = c.getContext('2d');
    const r = rng(seed);
    g.fillStyle = css(sp.under);
    g.fillRect(0, 0, W, H);
    // the marks on the underside, drawn across the whole width and then
    // covered where the back is
    g.strokeStyle = css(sp.bar, 0.85);
    g.fillStyle = css(sp.bar, 0.8);
    if (sp.barStyle === 'bars') {
      for (let y = 6; y < H; y += 9) {
        g.lineWidth = 2.6;
        g.beginPath();
        for (let x = 0; x <= W; x += 8) g.lineTo(x, y + 2.2 * Math.sin(x * 0.11 + y) + (r() - 0.5) * 1.6);
        g.stroke();
      }
    } else if (sp.barStyle === 'streaks') {
      for (let i = 0; i < 420; i++) {
        const x = r() * W, y = r() * H, l = 5 + r() * 9;
        g.beginPath();
        g.ellipse(x, y, 1.3 + r() * 1.1, l / 2, 0, 0, 6.3);
        g.fill();
      }
    } else {
      for (let i = 0; i < 520; i++) {
        const x = r() * W, y = r() * H;
        // a buzzard's pale band: fewer blotches across the upper chest
        const v = 1 - y / H;
        if (v > 0.52 && v < 0.68 && r() < 0.8) continue;
        g.beginPath();
        g.ellipse(x, y, 3 + r() * 4, 2.5 + r() * 4, r() * 3, 0, 6.3);
        g.fill();
      }
    }
    // the back: a soft-edged dark saddle over the middle, with pale-edged
    // scallops that read as rows of feathers
    const back = g.createLinearGradient(0, 0, W, 0);
    const edge = sp.backEdge || 0.2;
    back.addColorStop(0, css(sp.top, 0));
    back.addColorStop(edge, css(sp.top, 0));
    back.addColorStop(edge + 0.07, css(sp.top, 1));
    back.addColorStop(1 - edge - 0.07, css(sp.top, 1));
    back.addColorStop(1 - edge, css(sp.top, 0));
    back.addColorStop(1, css(sp.top, 0));
    g.fillStyle = back;
    g.fillRect(0, 0, W, H);
    if (sp.mantle) {             // the pale patch between a Bonelli's eagle's shoulders
      const m = g.createRadialGradient(W / 2, H * 0.36, 2, W / 2, H * 0.36, W * 0.11);
      m.addColorStop(0, css([226, 216, 198], 0.85));
      m.addColorStop(1, css([226, 216, 198], 0));
      g.fillStyle = m;
      g.fillRect(0, 0, W, H);
    }
    for (let row = 0; row < 15; row++) {
      for (let k = 0; k < 9; k++) {
        const x = W * (edge + 0.05) + (k + (row % 2) * 0.5) * (W * (1 - 2 * edge - 0.1) / 8.5);
        const y = row * (H / 14) + 4;
        g.strokeStyle = css(mix(sp.top, [255, 255, 255], 0.2), 0.55);
        g.lineWidth = 1.2;
        g.beginPath();
        g.arc(x, y, 9, 0.15 * Math.PI, 0.85 * Math.PI);
        g.stroke();
        g.fillStyle = css(sp.dark, 0.22);
        g.beginPath();
        g.arc(x, y - 3, 8, 0, Math.PI);
        g.fill();
      }
    }
    return c;
  }

  /** One wing, root at the left and tip at the right, leading edge up. The
   *  outline is the alpha: the wrist, the long hand, and at the tip the
   *  primaries standing apart like fingers, which is what anyone looking up
   *  at a soaring bird actually sees. `under` paints the paler side. */
  function wingPaint(sp, under, seed) {
    const W = 512, H = 256;
    const c = canvasOf(W, H);
    const g = c.getContext('2d');
    const r = rng(seed);
    const pointed = sp.wing === 'point';
    const X = (u) => u * W, Y = (v) => v * H;

    // the outline
    g.beginPath();
    g.moveTo(X(0), Y(0.20));
    g.quadraticCurveTo(X(0.25), Y(0.05), X(0.46), Y(0.07));            // arm, up to the wrist
    if (pointed) {
      g.quadraticCurveTo(X(0.80), Y(0.10), X(0.995), Y(0.40));          // the hand, to a point
      g.quadraticCurveTo(X(0.80), Y(0.52), X(0.60), Y(0.66));
    } else {
      g.quadraticCurveTo(X(0.70), Y(0.08), X(0.84), Y(0.22));           // the hand, to where the fingers start
      g.lineTo(X(0.80), Y(0.62));
    }
    g.quadraticCurveTo(X(0.52), Y(0.86), X(0.30), Y(0.92));             // secondaries: the full part of the wing
    g.quadraticCurveTo(X(0.12), Y(0.94), X(0), Y(0.80));
    g.closePath();
    const base = under ? sp.under : sp.top;
    g.fillStyle = css(base);
    g.fill();

    // the fingers: primaries fanned from the hand, each one a blade
    const fingers = [];
    if (!pointed) {
      const n = sp.fingers;
      for (let i = 0; i < n; i++) {
        const t = i / (n - 1);
        const ang = lerp(-0.10, 1.05, t);                      // from along the wing to nearly straight back
        const len = lerp(0.20, 0.13, t) * W;
        const ox = X(lerp(0.82, 0.78, t)), oy = Y(lerp(0.20, 0.56, t));
        fingers.push({ ox, oy, ang, len });
      }
      g.fillStyle = css(under ? mix(sp.under, sp.dark, 0.55) : sp.dark);
      for (const f of fingers) {
        g.save();
        g.translate(f.ox, f.oy);
        g.rotate(f.ang);
        g.beginPath();
        g.moveTo(-0.03 * W, -0.022 * W);
        g.quadraticCurveTo(f.len * 0.6, -0.030 * W, f.len, 0);
        g.quadraticCurveTo(f.len * 0.6, 0.026 * W, -0.03 * W, 0.022 * W);
        g.closePath();
        g.fill();
        g.restore();
      }
    }

    // everything from here is painted only where there is already wing
    g.globalCompositeOperation = 'source-atop';
    // coverts: the front third, in the body's colour, grading into the
    // flight feathers behind
    const cov = g.createLinearGradient(0, 0, 0, H);
    if (under) {
      cov.addColorStop(0, css(mix(sp.under, sp.bar, 0.25), 1));
      cov.addColorStop(0.42, css(sp.under, 0.6));
      cov.addColorStop(0.5, css(sp.under, 0));
    } else {
      cov.addColorStop(0, css(mix(sp.top, [255, 255, 255], 0.08), 1));
      cov.addColorStop(0.4, css(sp.top, 0.5));
      cov.addColorStop(0.62, css(sp.dark, 0.55));
      cov.addColorStop(1, css(sp.dark, 0.85));
    }
    g.fillStyle = cov;
    g.fillRect(0, 0, W, H);
    // covert spots, as the body's
    g.fillStyle = css(under ? sp.bar : sp.dark, under ? 0.55 : 0.35);
    for (let i = 0; i < 150; i++) {
      const x = r() * W * 0.8, y = r() * H * 0.42;
      g.beginPath();
      g.ellipse(x, y, 2 + r() * 3, 1.5 + r() * 2.5, 0, 0, 6.3);
      g.fill();
    }
    // the flight feathers: one line for each, running back from the coverts,
    // and bars across them on the underside
    g.strokeStyle = css(sp.dark, under ? 0.35 : 0.5);
    g.lineWidth = 1.4;
    for (let i = 1; i < 19; i++) {
      const u = i / 19 * 0.8;
      g.beginPath();
      g.moveTo(X(u + 0.015), Y(0.40));
      g.lineTo(X(u - 0.01), Y(0.97));
      g.stroke();
    }
    if (under) {
      g.strokeStyle = css(sp.bar, 0.55);
      g.lineWidth = 3;
      for (const v of [0.50, 0.60, 0.70]) {
        g.beginPath();
        g.moveTo(X(0.02), Y(v + 0.06));
        g.quadraticCurveTo(X(0.4), Y(v), X(0.82), Y(v - 0.18));
        g.stroke();
      }
      // the dark trailing edge every one of these birds has from below
      g.strokeStyle = css(sp.dark, 0.75);
      g.lineWidth = 11;
      g.beginPath();
      g.moveTo(X(0), Y(0.84));
      g.quadraticCurveTo(X(0.12), Y(0.955), X(0.30), Y(0.935));
      g.quadraticCurveTo(X(0.52), Y(0.875), X(0.80), Y(0.635));
      g.stroke();
      if (sp.carpal) {              // the buzzard's dark wrist patch
        g.fillStyle = css(sp.dark, 0.85);
        g.beginPath();
        g.ellipse(X(0.47), Y(0.20), W * 0.055, H * 0.10, 0.2, 0, 6.3);
        g.fill();
      }
      if (sp.window) {              // the kite's pale panel at the base of the primaries
        g.fillStyle = css([188, 160, 128], 0.55);
        g.beginPath();
        g.ellipse(X(0.66), Y(0.36), W * 0.09, H * 0.13, 0.5, 0, 6.3);
        g.fill();
      }
    } else if (sp.wing === 'point') {
      // a kestrel from above: chestnut arm, black hand
      const hand = g.createLinearGradient(X(0.45), 0, X(0.62), 0);
      hand.addColorStop(0, css(sp.dark, 0));
      hand.addColorStop(1, css(sp.dark, 0.92));
      g.fillStyle = hand;
      g.fillRect(X(0.45), 0, W, H);
    }
    g.globalCompositeOperation = 'source-over';
    return c;
  }

  /** One tail feather: banded, a broad dark band near the end, a pale tip. */
  function tailPaint(sp) {
    const W = 32, H = 128;
    const c = canvasOf(W, H);
    const g = c.getContext('2d');
    const t = sp.tail;
    g.beginPath();
    g.moveTo(W * 0.3, 0);
    g.lineTo(W * 0.7, 0);
    g.quadraticCurveTo(W * 1.0, H * 0.6, W * 0.82, H * 0.95);
    g.quadraticCurveTo(W * 0.5, H * 1.03, W * 0.18, H * 0.95);
    g.quadraticCurveTo(0, H * 0.6, W * 0.3, 0);
    g.closePath();
    g.fillStyle = css(t.base || mix(sp.top, sp.under, 0.25));
    g.fill();
    g.globalCompositeOperation = 'source-atop';
    g.fillStyle = css(sp.dark, 0.8);
    for (let i = 0; i < t.bands; i++) {
      const y = H * (0.9 - (i + 0.5) * 0.8 / Math.max(t.bands, 1) - (i === 0 ? 0 : 0));
      g.fillRect(0, y - (i === 0 ? 9 : 3.5), W, i === 0 ? 18 : 7);
    }
    g.fillStyle = css(t.tip);
    g.fillRect(0, H * 0.93, W, H * 0.07);
    g.strokeStyle = css(sp.dark, 0.6);
    g.lineWidth = 1.2;
    g.beginPath();
    g.moveTo(W / 2, 0);
    g.lineTo(W / 2, H);
    g.stroke();
    g.globalCompositeOperation = 'source-over';
    return c;
  }

  /* ---------- one bird ----------
   *
   * Faces -z, y up, +x its right wing. `root` sits where the feet are, or
   * would be: a bird in the air is placed by the point under its belly its
   * legs fold up into. The torso pivots about that point, which is what
   * standing up on a perch is. */
  function makeBird(THREE, key, opts = {}) {
    const sp = SPECIES[key] || SPECIES.hawk;
    const L = sp.len, S = sp.span;
    const seed = opts.seed || 7;
    const cast = opts.cast || ((m) => m);

    const texOf = (canvas, alpha) => {
      const t = new THREE.CanvasTexture(canvas);
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = 4;
      if (alpha) t.premultiplyAlpha = false;
      return t;
    };
    const coatT = texOf(coat(sp, seed));
    const matBody = new THREE.MeshStandardMaterial({ map: coatT, roughness: 0.9, metalness: 0, side: THREE.DoubleSide, envMapIntensity: 0.35 });
    const flat = (c, rough = 0.85) => new THREE.MeshStandardMaterial({
      color: new THREE.Color(c[0] / 255, c[1] / 255, c[2] / 255).convertSRGBToLinear(), roughness: rough, metalness: 0, envMapIntensity: 0.35
    });
    const matHead = flat(sp.head), matThroat = flat(sp.throat), matTop = flat(sp.top), matDark = flat(sp.dark);
    const matCere = flat(sp.cere, 0.5), matLeg = flat(sp.legs, 0.6), matHorn = flat([34, 30, 30], 0.35);
    const matIris = flat(sp.iris, 0.25), matPupil = flat([8, 8, 8], 0.1);

    const root = new THREE.Group();
    root.rotation.order = 'YXZ';
    const pivot = new THREE.Group();                 // stands the bird up: rotation.x is the posture
    root.add(pivot);
    const torso = new THREE.Group();
    pivot.add(torso);
    // The legs meet the body a little behind the middle and under it; that
    // point is the pivot's origin.
    const HIP = [0, -0.125 * L, 0.06 * L];
    torso.position.set(-HIP[0], -HIP[1], -HIP[2]);

    /* The body: a lathe along the bird, from the root of the tail to the
     * front of the neck, deepest at the chest. */
    {
      const prof = [
        [0.44, 0.030], [0.40, 0.055], [0.32, 0.095], [0.20, 0.140], [0.08, 0.170],
        [-0.04, 0.182], [-0.14, 0.170], [-0.22, 0.140], [-0.28, 0.108], [-0.33, 0.085], [-0.37, 0.06]
      ];
      const girth = sp.girth || 1;                   // a big eagle is a longer, leaner body than a small hawk's
      const curve = new THREE.SplineCurve(prof.map(([z, rr]) => new THREE.Vector2(rr * L * girth, z * L)));
      const geo = new THREE.LatheGeometry(curve.getPoints(28), 28);
      const body = cast(new THREE.Mesh(geo, matBody));
      body.rotation.x = Math.PI / 2;                 // the lathe's axis along the bird, its seam along the belly
      body.scale.set(1, 1, 1.08);
      torso.add(body);
      const cap = cast(new THREE.Mesh(new THREE.SphereGeometry(0.031 * L, 10, 8), matTop));
      cap.position.set(0, 0, 0.44 * L);
      torso.add(cap);
    }

    /* The head, on a neck that keeps it level whatever the body is doing. */
    const neck = new THREE.Group();                  // undoes the body's posture,
    neck.position.set(0, 0.035 * L, -0.33 * L);
    torso.add(neck);
    const head = new THREE.Group();                  // and the head turns on a level neck
    head.rotation.order = 'YXZ';
    neck.add(head);
    {
      const skull = cast(new THREE.Mesh(new THREE.SphereGeometry(0.1 * L, 20, 14), matHead));
      skull.scale.set(0.95, 0.9, 1.12);
      skull.position.set(0, 0.012 * L, -0.045 * L);
      head.add(skull);
      const chin = cast(new THREE.Mesh(new THREE.SphereGeometry(0.085 * L, 16, 12), matThroat));
      chin.scale.set(1.0, 0.8, 1.1);
      chin.position.set(0, -0.034 * L, -0.052 * L);
      head.add(chin);
      // the cere, yellow, and the hooked bill coming out of it
      const cere = cast(new THREE.Mesh(new THREE.SphereGeometry(0.036 * L, 12, 10), matCere));
      cere.scale.set(0.85, 0.75, 1.2);
      cere.position.set(0, -0.004 * L, -0.145 * L);
      head.add(cere);
      const bill = cast(new THREE.Mesh(new THREE.ConeGeometry(0.027 * L, 0.085 * L, 10), matHorn));
      bill.geometry.translate(0, 0.0425 * L, 0);
      bill.rotation.set(-Math.PI / 2 - 0.85, 0, 0);  // out of the face and turned down: the hook
      bill.scale.set(0.8, 1, 1);
      bill.position.set(0, -0.006 * L, -0.168 * L);
      head.add(bill);
      for (const s of [-1, 1]) {
        const eye = new THREE.Group();
        eye.position.set(s * 0.06 * L, 0.03 * L, -0.107 * L);
        eye.rotation.y = -s * 0.72;                  // forward and a little out: a hunter's eyes
        const iris = new THREE.Mesh(new THREE.SphereGeometry(0.031 * L, 14, 10), matIris);
        iris.scale.set(1, 1, 0.5);
        const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.0165 * L, 10, 8), matPupil);
        pupil.position.z = -0.0125 * L;
        pupil.scale.set(1, 1, 0.5);
        eye.add(iris, pupil);
        head.add(eye);
        // the brow: a ridge of bone over the eye, which is the whole of a
        // raptor's expression
        const brow = cast(new THREE.Mesh(new THREE.CapsuleGeometry(0.012 * L, 0.04 * L, 4, 8), matHead));
        brow.rotation.set(Math.PI / 2 + 0.18, 0, -s * 0.62);
        brow.position.set(s * 0.05 * L, 0.06 * L, -0.103 * L);
        head.add(brow);
      }
    }

    /* The wings: an arm and a hand, hinged at the shoulder and at the wrist.
     * Two sides to each panel, because a bird from below is a different
     * colour. */
    const wingTop = texOf(wingPaint(sp, false, seed + 1), true);
    const wingUnder = texOf(wingPaint(sp, true, seed + 2), true);
    const wingMat = (map, side, glow) => new THREE.MeshStandardMaterial({
      map, alphaTest: 0.4, side, roughness: 0.9, metalness: 0, envMapIntensity: 0.3,
      // A spread wing is not opaque: seen from below against the sky it is
      // lit through, which is why the bars under a hawk's wing can be read
      // from the ground at all.
      emissive: new THREE.Color(glow, glow, glow), emissiveMap: glow ? map : null
    });
    const mTop = wingMat(wingTop, THREE.FrontSide, 0), mUnder = wingMat(wingUnder, THREE.BackSide, 0.42);
    const half = S / 2 - 0.06 * L;                   // shoulder to tip
    const CH = sp.chord * S;                         // the picture's height, in metres of chord
    const SPLIT = 0.46;
    // The hand is three panels and not one, each hinged on the one before
    // along its chord. A wing under load is a curve, tips highest, and a
    // beat is a wave that runs out along it; one stiff panel can do neither,
    // and from behind, which is where the eagle is seen from, that curve is
    // most of what says "large bird".
    const HAND = [SPLIT, 0.66, 0.84, 1];
    /** A flat panel of the wing between two fractions of its span, lying in
     *  the x-z plane with its root at x = 0. */
    const panel = (s, u0, u1) => {
      const x1 = s * (u1 - u0) * half;
      const zf = -0.30 * CH, zb = 0.70 * CH;         // the leading edge is a little ahead of the shoulder
      const g = new THREE.BufferGeometry();
      const P = [0, 0, zf, x1, 0, zf, x1, 0, zb, 0, 0, zb];
      const UV = [u0, 1, u1, 1, u1, 0, u0, 0];
      g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
      g.setAttribute('uv', new THREE.Float32BufferAttribute(UV, 2));
      g.setIndex(s > 0 ? [0, 2, 1, 0, 3, 2] : [0, 1, 2, 0, 2, 3]);   // facing up on either side
      g.computeVertexNormals();
      const grp = new THREE.Group();
      grp.add(cast(new THREE.Mesh(g, mTop)), new THREE.Mesh(g, mUnder));
      return grp;
    };
    const wings = [];
    for (const s of [-1, 1]) {
      const shoulder = new THREE.Group();
      shoulder.position.set(s * 0.07 * L, 0.06 * L, -0.15 * L);
      shoulder.rotation.order = 'YZX';
      torso.add(shoulder);
      const arm = panel(s, 0, SPLIT + 0.06);
      shoulder.add(arm);
      const wrist = new THREE.Group();
      wrist.position.set(s * SPLIT * half, 0, 0);
      wrist.rotation.order = 'YZX';
      shoulder.add(wrist);
      const joints = [];
      let at = wrist;
      for (let i = 0; i + 1 < HAND.length; i++) {
        at.add(panel(s, HAND[i], HAND[i + 1]));
        if (i + 2 < HAND.length) {
          const j = new THREE.Group();
          j.position.set(s * (HAND[i + 1] - HAND[i]) * half, 0, 0);
          at.add(j);
          joints.push(j);
          at = j;
        }
      }
      // Folded, the wing is not a panel but a shape on the bird's side: the
      // long closed blade of it lying along the back, its tip out past the
      // root of the tail.
      const shell = cast(new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), matTop));
      shell.scale.set(0.05 * L, 0.115 * L, 0.34 * L);
      shell.position.set(s * 0.128 * L, 0.035 * L, 0.12 * L);
      shell.rotation.set(-0.16, s * 0.1, s * 0.22);
      shell.visible = false;
      torso.add(shell);
      const tipFold = cast(new THREE.Mesh(new THREE.ConeGeometry(0.04 * L, 0.3 * L, 8), matDark));
      tipFold.scale.set(0.5, 1, 1);
      tipFold.rotation.set(Math.PI / 2 - 0.2, 0, 0);
      tipFold.position.set(s * 0.085 * L, 0.02 * L, 0.5 * L);
      tipFold.visible = false;
      torso.add(tipFold);
      wings.push({ s, shoulder, wrist, joints, shell, tipFold });
    }

    /* The tail: feathers on one pivot. */
    const tail = new THREE.Group();
    tail.position.set(0, 0.012 * L, 0.40 * L);
    tail.rotation.order = 'ZXY';
    torso.add(tail);
    const feathers = [];
    {
      const t = sp.tail;
      const tex = texOf(tailPaint(sp), true);
      const mat = new THREE.MeshStandardMaterial({ map: tex, alphaTest: 0.4, side: THREE.DoubleSide, roughness: 0.9, envMapIntensity: 0.3,
        emissive: new THREE.Color(0.22, 0.22, 0.22), emissiveMap: tex });
      const TL = t.len, TW = t.w;
      for (let i = 0; i < t.n; i++) {
        const k = i / (t.n - 1) * 2 - 1;             // -1 .. 1 across the tail
        const len = TL * (1 + t.fork * Math.abs(k));
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.Float32BufferAttribute([-TW / 2, 0, 0, TW / 2, 0, 0, TW / 2, 0, len, -TW / 2, 0, len], 3));
        g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2));
        g.setIndex([0, 2, 1, 0, 3, 2]);
        g.computeVertexNormals();
        const f = cast(new THREE.Mesh(g, mat));
        f.position.y = -Math.abs(k) * 0.004;         // the outer ones tuck under the inner
        tail.add(f);
        feathers.push({ f, k });
      }
    }

    /* The legs: feathered to the knee, bare yellow below, three toes forward
     * and one back, black talons. They belong to the root and not to the
     * torso, so they stay under the bird when it stands up. */
    const legs = new THREE.Group();
    root.add(legs);
    const HIPH = 0.19 * L;                           // how high the pivot stands over the feet
    {
      for (const s of [-1, 1]) {
        const leg = new THREE.Group();
        leg.position.set(s * 0.055 * L, 0, 0);
        const thigh = cast(new THREE.Mesh(new THREE.ConeGeometry(0.05 * L, 0.15 * L, 10), matThroat));
        thigh.rotation.x = Math.PI;
        thigh.position.y = HIPH - 0.045 * L;
        const shank = cast(new THREE.Mesh(new THREE.CylinderGeometry(0.014 * L, 0.016 * L, 0.12 * L, 8), matLeg));
        shank.position.y = 0.065 * L;
        leg.add(thigh, shank);
        const toe = (yaw, len) => {
          const t = new THREE.Group();
          t.rotation.y = yaw;
          const a = cast(new THREE.Mesh(new THREE.CapsuleGeometry(0.011 * L, len * L, 3, 6), matLeg));
          a.rotation.x = Math.PI / 2;
          a.position.set(0, 0.012 * L, -(len / 2 + 0.01) * L);
          const claw = cast(new THREE.Mesh(new THREE.ConeGeometry(0.009 * L, 0.04 * L, 6), matHorn));
          claw.rotation.x = -Math.PI / 2 - 0.9;
          claw.position.set(0, 0.004 * L, -(len + 0.03) * L);
          t.add(a, claw);
          return t;
        };
        leg.add(toe(0, 0.07), toe(0.55, 0.06), toe(-0.55, 0.06), toe(Math.PI, 0.045));
        legs.add(leg);
      }
    }

    /* ----- the pose ----- */
    const pose = {
      up: sp.dihedral * RAD,     // the arm's angle above flat, radians
      flex: 0,                   // the hand's, on top of it
      curl: 0,                   // and each further part of the hand on the one before: the tips riding up
      sweep: sp.sweep,           // the hand carried back from the wrist, 0..1
      tuck: 0,                   // the whole wing drawn in against the body, 0..1: a stoop
      fold: 0,                   // 0 a wing, 1 folded on the back: perched
      tail: 0.25,                // 0 closed .. 1 fanned
      twist: 0,                  // the tail rolled about the body, radians: how a kite steers
      legs: 0,                   // 0 tucked .. 1 down
      stand: 0,                  // the torso's posture, radians nose up
      headYaw: 0, headPitch: 0, headRoll: 0,
      skew: 0                    // one wing higher than the other, radians: the roll in a turn
    };

    function apply() {
      const fold = smooth(pose.fold);
      const shown = fold < 0.85;
      for (const w of wings) {
        const s = w.s;
        const tuck = Math.max(pose.tuck, fold);
        // up and down about the body's long axis; drawn back as it tucks
        w.shoulder.rotation.set(0, -s * tuck * 62 * RAD, s * (pose.up + s * pose.skew) * (1 - 0.8 * tuck), 'YZX');
        w.shoulder.rotation.x = -tuck * 0.25;
        const sw = clamp(pose.sweep + tuck * 1.6, 0, 2.3);
        w.wrist.rotation.set(0, -s * sw * 55 * RAD, s * pose.flex * (1 - tuck), 'YZX');
        for (const j of w.joints) j.rotation.z = s * pose.curl * (1 - tuck);
        w.shoulder.visible = shown;
        w.shell.visible = !shown;
        w.tipFold.visible = !shown;
      }
      const spread = lerp(16, 118, clamp(pose.tail, 0, 1)) * RAD;
      for (const { f, k } of feathers) f.rotation.y = -k * spread / 2;
      tail.rotation.set(-0.06 - 0.25 * fold, 0, pose.twist, 'ZXY');
      const lg = smooth(pose.legs);
      legs.visible = lg > 0.02;
      legs.scale.set(1, Math.max(lg, 0.02), 1);
      legs.position.set(0, 0, 0);
      pivot.position.set(0, HIPH * lg, 0);
      pivot.rotation.x = pose.stand;
      // the head stays as it was told, whatever the body under it is doing
      neck.rotation.x = -pose.stand * 0.92;
      head.rotation.set(pose.headPitch, pose.headYaw, pose.headRoll, 'YXZ');
    }
    apply();

    return { key, sp, root, torso, head, neck, wings, tail, legs, pose, apply, L, S, HIPH };
  }

  /** The wings through one beat. `ph` is the phase, radians; `amp` the depth
   *  of the stroke, radians. The hand lags the arm, and on the way up it is
   *  drawn back and in, which is what makes a beat look like rowing and not
   *  like a hinge. */
  function beat(bird, ph, amp, rest) {
    const p = bird.pose;
    const sp = bird.sp;
    const s = Math.sin(ph), c = Math.cos(ph);
    p.up = lerp(rest, sp.dihedral * RAD + 0.12 + amp * s, clamp(amp * 3, 0, 1));
    p.flex = amp * 0.5 * Math.sin(ph - 0.9) - 0.04;
    // The wave goes on out along the hand: each part a little later than
    // the one before, so the tips are still going up as the arm starts down.
    p.curl = amp * 0.4 * Math.sin(ph - 1.7) + 0.05;
    p.sweep = sp.sweep + 0.42 * Math.max(0, c) * clamp(amp * 2, 0, 1);
  }

  /* ---------- the flock around the basket ----------
   *
   * The birds are flown in the air's frame, north up, centred on the basket:
   * the balloon drifts with the wind and so do they, so what is left between
   * them and you is their circling, and that is all that is integrated. When
   * the basket turns they stay where they were in the sky, which is what
   * sells them as being out there and not painted on the lens. A bird that
   * comes in to land changes frames, to the basket's, at the moment it
   * commits. */
  function makeFlock(THREE, opts) {
    const { scene, G } = opts;
    const cast = opts.cast || ((m) => m);
    const wide = opts.wide || (() => true);
    const air = new THREE.Group();
    scene.add(air);
    const perchers = new THREE.Group();              // the basket's own frame
    scene.add(perchers);

    const rnd = rng(opts.seed || 20261209);
    const RIM_Y = G.H + G.RIM * 1.05;
    /* Where a bird can sit: the two front corners of the rim, in front of
     * you and to either side, so the middle of the picture stays the view. */
    const slots = [-1, 1].map((s) => ({ s, bird: null }));
    const slotPos = (slot, out) => {
      const x = slot.s * (wide() ? 0.52 : 0.25);     // a tall screen is narrow: nearer the middle
      return out.set(x, RIM_Y, -G.D / 2 + 0.01);
    };

    const KINDS = opts.kinds || ['buzzard', 'kite', 'kestrel', 'hawk'];
    const birds = KINDS.map((key, i) => {
      const bird = makeBird(THREE, key, { seed: 11 + i * 7, cast });
      const b = {
        bird, key, sp: bird.sp, i,
        mode: 'soar',
        p: new THREE.Vector3(), psi: rnd() * 6.28, v: bird.sp.v, vy: 0, bank: 0, pitch: 0,
        dir: rnd() < 0.5 ? 1 : -1,
        R0: 7.5 + i * 3.4 + rnd() * 3, R1: 2.5 + rnd() * 3, h0: 0.8 - i * 0.9 + rnd() * 1.5, h1: 1.4 + rnd() * 1.6,
        w1: 0.07 + rnd() * 0.06, w2: 0.05 + rnd() * 0.05, ph1: rnd() * 6.28, ph2: rnd() * 6.28,
        flap: 0, flapT: 1 + rnd() * 4, ph: rnd() * 6.28, amp: 0,
        wantPerch: 14 + i * 9 + rnd() * 14,          // seconds until it first thinks of the rim
        t: 0, slot: null, land: null, look: { yaw: 0, pitch: 0, t: 0, stare: 0 }, face: 0, faceWant: 0,
        flinch: 0, perchFor: 0, leaveT: 0, pass: 0, cry: 12 + rnd() * 50
      };
      const a = rnd() * 6.28;
      b.p.set(Math.sin(a) * b.R0, b.h0 + 1.4, -Math.cos(a) * b.R0);
      air.add(bird.root);
      return b;
    });

    let time = 0, enabled = true, burningWas = false, bearingWas = null;
    const events = [];                               // what happened this frame, for the sound: 'cry', 'flap', 'land'
    const v3 = new THREE.Vector3(), v3b = new THREE.Vector3();

    /** Steer `b` in a horizontal plane towards a heading, and climb or sink
     *  towards a height; returns nothing, moves the bird. */
    function fly(b, wantPsi, wantY, dt, maxTurn) {
      const d = wrap(wantPsi - b.psi);
      const turn = clamp(d * 2.2, -maxTurn, maxTurn);
      b.psi += turn * dt;
      b.bank += (Math.atan(b.v * turn / 9.81) - b.bank) * clamp(dt * 4, 0, 1);
      const vy = clamp((wantY - b.p.y) * 0.9, -2.8, 2.2);
      b.vy += (vy - b.vy) * clamp(dt * 2, 0, 1);
      b.p.x += Math.sin(b.psi) * b.v * dt;
      b.p.z -= Math.cos(b.psi) * b.v * dt;
      b.p.y += b.vy * dt;
      b.pitch += (Math.atan2(b.vy, b.v) - b.pitch) * clamp(dt * 3, 0, 1);
    }

    /** Wings, tail and head for a bird in the air. */
    function airPose(b, dt, braking) {
      const p = b.bird.pose, sp = b.sp;
      // Beating comes in bouts: a climb needs it, and otherwise each kind
      // beats as much as its kind does - a kestrel most of the time, a
      // buzzard a few deep strokes and then a long glide.
      b.flapT -= dt;
      if (b.flapT <= 0) {
        b.flap = b.flap ? 0 : 1;
        b.flapT = b.flap ? 0.7 + rnd() * 1.6 * (1 - sp.glide) + 0.5 : 1.2 + rnd() * 7 * sp.glide;
      }
      const need = braking ? 1 : (b.vy > 0.7 || b.flap) ? 1 : 0;
      b.amp += (need * (braking ? 0.95 : 0.62) - b.amp) * clamp(dt * (need ? 6 : 2.5), 0, 1);
      b.ph += 2 * Math.PI * sp.flapHz * (braking ? 1.25 : 1) * dt;
      if (b.amp > 0.3 && Math.sin(b.ph) > 0.99) events.push({ what: 'flap', b });
      beat(b.bird, b.ph, b.amp, sp.dihedral * RAD + 0.03 * Math.sin(time * 1.3 + b.i));
      if (b.amp < 0.05) {
        // a glide: the hand a little up or down, the tips working
        p.flex = (sp.dihedral > 5 ? 0.12 : -0.04) + 0.03 * Math.sin(time * 2.1 + b.i * 3);
        p.curl = (sp.dihedral > 5 ? 0.1 : 0.05) + 0.02 * Math.sin(time * 1.7 + b.i);
        p.sweep = sp.sweep;
      }
      p.skew = -b.bank * 0.12;
      p.tail = lerp(0.25, 0.8, clamp(Math.abs(b.bank) * 1.6 + (braking ? 1 : 0), 0, 1));
      p.twist = -b.bank * (b.key === 'kite' ? 0.9 : 0.3);
      p.tuck = 0; p.fold = 0;
      // the head: level, and looking where it is going, and now and then at you
      b.look.t -= dt;
      if (b.look.t <= 0) {
        b.look.t = 0.6 + rnd() * 2.2;
        b.look.yaw = (rnd() - 0.5) * 1.2;
        b.look.pitch = -0.1 - rnd() * 0.5;           // down: it is hunting
      }
      p.headYaw += (b.look.yaw - p.headYaw) * clamp(dt * 9, 0, 1);
      p.headPitch += (b.look.pitch - b.pitch - p.headPitch) * clamp(dt * 9, 0, 1);
      p.headRoll = b.bank * 0.85;
    }

    function place(b) {
      const r = b.bird.root;
      r.position.copy(b.p);
      r.rotation.set(b.pitch, -b.psi, -b.bank, 'YXZ');
    }

    function soar(b, dt, s) {
      // The circle it is on wanders: wider and tighter, higher and lower,
      // and now and then it is pulled in for a pass close by the basket.
      b.pass -= dt;
      let R = b.R0 + b.R1 * Math.sin(time * b.w1 + b.ph1);
      let h = b.h0 + 1.4 + b.h1 * Math.sin(time * b.w2 + b.ph2);
      if (b.pass < 0 && b.pass > -7) { R = 5.2; h = 1.5 + 0.4 * Math.sin(b.i); }
      if (b.pass < -7) b.pass = 18 + rnd() * 30;
      // The envelope is overhead, nine metres across: nothing flies through it.
      if (h > 3.2) R = Math.max(R, 12);
      const r = Math.hypot(b.p.x, b.p.z) || 1;
      const er = [b.p.x / r, b.p.z / r];
      const et = [-er[1] * b.dir, er[0] * b.dir];
      const k = clamp((R - r) / 6, -1.2, 1.2);
      const wx = et[0] + k * er[0], wz = et[1] + k * er[1];
      fly(b, Math.atan2(wx, -wz), h, dt, 1.25);
      airPose(b, dt, false);
      place(b);

      b.cry -= dt;
      // A call now and then, and only from near by. Seldom: the silence
      // between burns is half of what a balloon is.
      if (b.cry <= 0) { b.cry = 40 + rnd() * 70; if (r < 16) events.push({ what: 'cry', b }); }

      // To the rim, if there is room on it and nobody is burning.
      b.wantPerch -= dt;
      if (b.wantPerch <= 0) {
        const free = slots.filter((sl) => !sl.bird);
        if (!free.length || s.burning || s.vent) { b.wantPerch = 5 + rnd() * 8; return; }
        // the corner it can reach without crossing the basket
        air.updateMatrixWorld();
        v3.copy(b.p).applyMatrix4(air.matrixWorld);
        const slot = free.length > 1 ? (v3.x < 0 ? slots[0] : slots[1]) : free[0];
        if (slot.bird) { b.wantPerch = 4; return; }
        slot.bird = b;
        b.slot = slot;
        b.mode = 'approach';
        b.t = 0;
        // change frames: from the air's to the basket's
        b.p.copy(v3);
        b.psi = wrap(b.psi - air.rotation.y);
        perchers.add(b.bird.root);
      }
    }

    function approach(b, dt, s) {
      b.t += dt;
      const sl = slotPos(b.slot, v3);
      // The gate: out in front of the corner and a little above it. The bird
      // flies to the gate and lands from there, so it always arrives from
      // outside and never through the uprights.
      const gx = sl.x * 1.6, gy = sl.y + 1.1, gz = sl.z - 3.4;
      const dx = gx - b.p.x, dz = gz - b.p.z;
      const d = Math.hypot(dx, dz);
      b.v += (clamp(d * 1.1, 4.5, b.sp.v) - b.v) * clamp(dt * 2, 0, 1);
      fly(b, Math.atan2(dx, -dz), gy, dt, 1.7);
      airPose(b, dt, false);
      place(b);
      if (s.burning || b.t > 14) { release(b); toAir(b); b.wantPerch = 8 + rnd() * 10; return; }
      if (d < 1.3 && Math.abs(gy - b.p.y) < 1.2) {
        // Committed. The rest is one curve from here to the rim, arriving
        // slow, with the body standing up into the flare as it goes.
        const T = 1.25;
        b.land = {
          t: 0, T,
          p0: b.p.clone(),
          v0: new THREE.Vector3(Math.sin(b.psi) * b.v, b.vy, -Math.cos(b.psi) * b.v),
          p1: slotPos(b.slot, new THREE.Vector3()),
          psi0: b.psi
        };
        b.mode = 'land';
      }
    }

    function land(b, dt) {
      const L = b.land;
      L.t += dt;
      const u = clamp(L.t / L.T, 0, 1);
      // cubic Hermite, from where it is and how it is moving to a stop on the rim
      const u2 = u * u, u3 = u2 * u;
      const h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u, h01 = -2 * u3 + 3 * u2;
      b.p.set(
        h00 * L.p0.x + h10 * L.T * L.v0.x + h01 * L.p1.x,
        h00 * L.p0.y + h10 * L.T * L.v0.y + h01 * L.p1.y + Math.sin(u * Math.PI) * 0.12,
        h00 * L.p0.z + h10 * L.T * L.v0.z + h01 * L.p1.z);
      // Facing: in towards the basket by the time it is down.
      const inward = Math.atan2(-L.p1.x * 0.3, 1) + Math.PI;           // towards +z, a little towards the middle
      b.psi = L.psi0 + wrap(inward - L.psi0) * smooth(u);
      const flare = smooth((u - 0.25) / 0.6);
      b.pitch = lerp(b.pitch, 0, clamp(dt * 6, 0, 1));
      b.bank *= 1 - clamp(dt * 5, 0, 1);
      airPose(b, dt, true);
      const p = b.bird.pose;
      p.stand = flare * 0.95;
      p.legs = smooth((u - 0.15) / 0.5);
      p.tail = 1;
      place(b);
      if (u >= 1) {
        b.mode = 'perch';
        b.t = 0;
        b.perchFor = 18 + rnd() * 30;
        b.face = b.psi;
        b.faceWant = b.psi;
        b.flinch = 0;
        b.look.t = 0;
        events.push({ what: 'land', b });
      }
    }

    function perch(b, dt, s, eye) {
      b.t += dt;
      const p = b.bird.pose;
      // Settling: the wings close, the tail closes, the body comes to the
      // upright a raptor sits at.
      p.fold += (1 - p.fold) * clamp(dt * 5, 0, 1);
      p.tuck = 0; p.up = 0.1; p.flex = 0; p.sweep = b.sp.sweep; p.skew = 0;
      p.tail += (0.05 - p.tail) * clamp(dt * 4, 0, 1);
      p.twist = 0;
      p.legs = 1;
      // After a moment it turns to stand across the rim, one eye on you and
      // one on the ground, and now and then shuffles round.
      if (b.t > 1.4 && b.faceWant === b.face && b.t < 1.6) b.faceWant = b.face + (b.slot.s > 0 ? -1 : 1) * (1.1 + rnd() * 0.5);
      if (rnd() < dt * 0.06) b.faceWant += (rnd() - 0.5) * 1.2;
      b.face += wrap(b.faceWant - b.face) * clamp(dt * 3.5, 0, 1);
      // The burner: it ducks, half opens its wings to keep its feet, and
      // looks up at the fire. Sometimes that is enough and it goes.
      b.flinch = Math.max(0, b.flinch - dt);
      const fl = smooth(b.flinch / 0.7);
      p.fold = Math.min(p.fold, 1 - 0.5 * fl);
      p.stand = lerp(1.0, 0.62, fl) + 0.03 * Math.sin(time * 1.1 + b.i);
      // The basket swings; the bird keeps its head where it was and rides
      // the swing with its legs.
      const sway = (s.roll || 0) * RAD;
      // Looking about: a bird moves its head in jumps, and holds between.
      b.look.t -= dt;
      if (b.look.t <= 0) {
        b.look.t = 0.5 + rnd() * 2.4;
        b.look.stare = rnd() < 0.3 ? 1 : 0;
        b.look.yaw = (rnd() - 0.5) * 2.6;
        b.look.pitch = (rnd() - 0.6) * 0.7;
      }
      let yaw = b.look.yaw, pit = b.look.pitch;
      if (b.look.stare || fl > 0.2) {
        // at you; or, flinching, up at the burner
        const tx = fl > 0.2 ? 0 : eye.x, ty = fl > 0.2 ? G.COIL_TOP : eye.y, tz = fl > 0.2 ? 0 : eye.z;
        const hx = b.p.x, hy = b.p.y + b.bird.L * 0.75, hz = b.p.z;
        const want = Math.atan2(tx - hx, -(tz - hz));
        yaw = clamp(wrap(want - b.face), -2.6, 2.6);
        pit = Math.atan2(ty - hy, Math.hypot(tx - hx, tz - hz));
      }
      p.headYaw += (-yaw - p.headYaw) * clamp(dt * 14, 0, 1);
      p.headPitch += (pit - p.headPitch) * clamp(dt * 14, 0, 1);
      p.headRoll = sway * 0.6;
      const r = b.bird.root;
      slotPos(b.slot, b.p);
      r.position.copy(b.p);
      r.rotation.set(0, -b.face, -sway * 0.5, 'YXZ');

      if (b.cry > 0) b.cry -= dt;
      if (b.t > b.perchFor) leave(b);
    }

    function leave(b) {
      b.mode = 'leave';
      b.t = 0;
      b.leaveT = 0.28;
    }

    function leaving(b, dt) {
      b.t += dt;
      const p = b.bird.pose;
      if (b.t < b.leaveT) {
        // the crouch, and the turn to face out
        p.stand += (0.55 - p.stand) * clamp(dt * 12, 0, 1);
        p.fold += (0 - p.fold) * clamp(dt * 9, 0, 1);
        b.face += wrap(0 - b.face) * clamp(dt * 10, 0, 1);   // out: away from the basket
        b.bird.root.rotation.set(0, -b.face, 0, 'YXZ');
        b.psi = b.face;
        return;
      }
      // off: out and up, beating hard
      if (b.t - dt < b.leaveT) {
        b.v = 3.5; b.vy = 1.6; b.pitch = 0.5; b.bank = 0;
        b.psi = b.face;
        b.amp = 0.9;
      }
      b.v += (b.sp.v - b.v) * clamp(dt * 1.2, 0, 1);
      fly(b, Math.atan2(b.slot ? b.slot.s * 0.5 : 0, 1), b.p.y + 2, dt, 1.0);
      airPose(b, dt, b.t < b.leaveT + 0.9);
      p.stand += (0 - p.stand) * clamp(dt * 5, 0, 1);
      p.legs += (0 - p.legs) * clamp(dt * 3, 0, 1);
      place(b);
      if (b.t > b.leaveT + 1.6) {
        release(b);
        toAir(b);
        b.wantPerch = 25 + rnd() * 35;
      }
    }

    function release(b) {
      if (b.slot) { b.slot.bird = null; b.slot = null; }
    }

    /** Back from the basket's frame to the air's. */
    function toAir(b) {
      air.updateMatrixWorld();
      v3b.copy(b.p);
      air.worldToLocal(v3b);
      b.p.copy(v3b);
      b.psi = wrap(b.psi + air.rotation.y);
      air.add(b.bird.root);
      b.mode = 'soar';
      b.bird.pose.stand = 0;
      b.bird.pose.legs = 0;
      b.bird.pose.fold = 0;
      b.v = b.sp.v;
    }

    /** One frame. `s` is what balloon.js's update gets; `eye` is where the
     *  camera is, for a bird to look at. */
    function update(s, dt, eye) {
      events.length = 0;
      if (!enabled) return events;
      time += dt;
      // The air's frame is north up; the basket faces `bearing`.
      air.rotation.y = (s.bearing || 0) * RAD;
      // The burner lighting, for whoever is on the rim.
      if (s.burning && !burningWas) {
        for (const b of birds) {
          if (b.mode !== 'perch') continue;
          b.flinch = 0.7;
          if (rnd() < 0.4) { b.perchFor = Math.min(b.perchFor, b.t + 0.35 + rnd() * 0.4); }
        }
      }
      burningWas = !!s.burning;
      for (const b of birds) {
        if (b.mode === 'soar') soar(b, dt, s);
        else if (b.mode === 'approach') approach(b, dt, s);
        else if (b.mode === 'land') land(b, dt);
        else if (b.mode === 'perch') perch(b, dt, s, eye);
        else leaving(b, dt);
        b.bird.apply();
      }
      return events;
    }

    function setEnabled(v) {
      enabled = !!v;
      air.visible = enabled;
      perchers.visible = enabled;
    }

    /** For the tests and the tuning page. */
    function debug() {
      return birds.map((b) => ({ key: b.key, mode: b.mode, x: +b.p.x.toFixed(2), y: +b.p.y.toFixed(2), z: +b.p.z.toFixed(2),
        slot: b.slot ? b.slot.s : 0, fold: +b.bird.pose.fold.toFixed(2), stand: +b.bird.pose.stand.toFixed(2) }));
    }
    /** For the tests: send a bird to the rim now, or off it. */
    function callIn(i = 0) { const b = birds[i]; if (b && b.mode === 'soar') { b.wantPerch = 0; b.pass = 20; } }
    function shoo() { for (const b of birds) if (b.mode === 'perch') b.perchFor = 0; }
    /** Put one on the rim at once, settled: for a picture. */
    function seat(i = 0, side = 1) {
      const b = birds[i];
      if (!b) return;
      release(b);
      const slot = slots.find((sl) => sl.s === side) || slots[0];
      if (slot.bird && slot.bird !== b) return;
      slot.bird = b; b.slot = slot;
      perchers.add(b.bird.root);
      slotPos(slot, b.p);
      b.mode = 'perch'; b.t = 2; b.perchFor = 1e9;
      b.face = Math.PI + side * -1.2; b.faceWant = b.face;
      const p = b.bird.pose;
      p.fold = 1; p.stand = 1; p.legs = 1; p.tail = 0.05; p.tuck = 0;
    }

    return { update, setEnabled, isEnabled: () => enabled, birds, debug, callIn, shoo, seat, air, perchers };
  }

  /* ---------- the hawk you are ----------
   *
   * A camera on the bird's back. The map under it is explore.js's and is
   * drawn through its own long lens; this is laid over it through a wide
   * one, as the basket is. Nothing here has to meet the ground, and the one
   * thing the two pictures must agree on, the horizon, is carried by the
   * head: it stays level with the world while the body under the camera
   * banks, exactly as a real bird's does. */
  const HAWK_LENS = {
    VFOV: 50,                // degrees, on a wide screen
    HFOV_MIN: 64,            // a tall screen is given this much across, so both wing tips stay in it
    VFOV_MAX: 98,
    // Where the camera rides, in metres from the point under the eagle's
    // belly. Close enough that the wings fill most of the width of the
    // screen and their bending can be watched; far enough that all of the
    // bird is there, head to tail, in the lower third of the picture, with
    // the middle of the screen, where you are looking, clear. (The first
    // place tried was on the back itself, as the films from eagles' backs
    // are shot: at that range a wing is a brown wall.)
    // And above it, by a good deal. From level behind, a wing held flat is
    // seen edge on, a line, and the bird is the round end of its body with a
    // tail under it: fat, small-winged, which is what the first eagle looked
    // like. From thirty degrees above, the wings are the shape they are,
    // long and fingered, and the body is long too.
    CAM: [0, 1.12, 1.78],
    PITCH: -21               // and it looks down over the bird
  };

  function makeHawkRig(THREE, canvas, opts = {}) {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, premultipliedAlpha: true });
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(HAWK_LENS.VFOV, 1, 0.05, 30);
    camera.rotation.order = 'YXZ';

    // The same dawn the basket stands in: sky above, warm low sun, and the
    // ground's light from below, which is what lights the underside of a wing.
    const hemi = new THREE.HemisphereLight(0xc4d4f0, 0x8a7a5e, 1.7);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xffdcb0, 3.6);
    scene.add(sun, sun.target);

    const key = opts.species || 'eagle';
    const bird = makeBird(THREE, key, { seed: 5 });
    scene.add(bird.root);
    const k = bird.S / SPECIES.eagle.span;           // the camera stands off in proportion to the wings
    // What it has caught, in its feet.
    const quarry = new THREE.Mesh(new THREE.SphereGeometry(1, 12, 10),
      new THREE.MeshStandardMaterial({ color: 0x6b5238, roughness: 0.95 }));
    quarry.scale.set(0.07, 0.06, 0.13);
    quarry.position.set(0, -0.05, 0.02);
    quarry.visible = false;
    bird.root.add(quarry);

    const state = { ph: 0, amp: 0, tuck: 0, fold: 0, headYaw: 0, headPitch: 0, t: 0, beats: 0, curl: 0.06, strike: 0, roll: 0 };
    let fov0 = HAWK_LENS.VFOV;

    function resize(w, h, dpr) {
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
      const aspect = w / h;
      const vForH = 2 * Math.atan(Math.tan(HAWK_LENS.HFOV_MIN / 2 * RAD) / aspect) / RAD;
      fov0 = clamp(Math.max(HAWK_LENS.VFOV, vForH), HAWK_LENS.VFOV, HAWK_LENS.VFOV_MAX);
      camera.fov = fov0;
      camera.aspect = aspect;
      camera.updateProjectionMatrix();
    }

    /** One frame. `s`, from explore.js: flap 0..1 (how hard it is beating),
     *  stoop 0..1 (wings folded for the dive), bank in degrees (right wing
     *  down is positive), roll the part of that bank the picture does not
     *  share and the bird is therefore seen to have, bankRate in degrees a
     *  second, turn -1..1 (what the stick asks), speed in m/s, load in g
     *  (what the wings are carrying), bearing in degrees, perched, look
     *  -1..1 (the eyes down or up), strike 0..1 (the feet thrown forward at
     *  the prey) and carry (something in them). Returns true on the frame a
     *  downstroke begins, for the sound of it. */
    function update(s, dt) {
      state.t += dt;
      const p = bird.pose, sp = bird.sp;
      const flap = clamp(s.flap || 0, 0, 1);
      const stoop = clamp(s.stoop || 0, 0, 1);
      // A large bird's beat is deep and slow, and it does not start or stop
      // at once: the wings come up to it over a stroke and die away over two.
      state.amp += ((s.perched ? 0 : flap) * 0.72 - state.amp) * clamp(dt * (flap ? 5 : 2.2), 0, 1);
      const was = Math.sin(state.ph);
      state.ph += 2 * Math.PI * sp.flapHz * (0.9 + 0.2 * flap) * dt;
      const struck = state.amp > 0.25 && was <= 0.95 && Math.sin(state.ph) > 0.95;
      if (struck) state.beats++;
      // Gliding, the wings are never still: they breathe with the air, the
      // tips ride up under the load, and the wing on the inside of a turn drops.
      const load = clamp(s.load || 1, 0.3, 3);
      const rest = sp.dihedral * RAD + 0.03 + 0.03 * Math.sin(state.t * 1.1) + 0.012 * Math.sin(state.t * 2.9);
      beat(bird, state.ph, state.amp, rest);
      const curlWant = 0.05 + 0.11 * (load - 1) + 0.025 * Math.sin(state.t * 1.6 + 1);
      state.curl += (curlWant - state.curl) * clamp(dt * 5, 0, 1);
      if (state.amp < 0.05) {
        p.flex = 0.04 + 0.5 * state.curl + 0.02 * Math.sin(state.t * 2.3);
        p.curl = state.curl;
        // Faster, the hands come back: a wing set for speed is a narrower wing.
        p.sweep = sp.sweep + clamp(((s.speed || 13) - 13) / 26, 0, 0.55);
      } else {
        p.curl += state.curl * (1 - state.amp);
      }
      p.skew = clamp(-(s.bankRate || 0) * 0.003, -0.22, 0.22);
      state.tuck += (stoop - state.tuck) * clamp(dt * 4, 0, 1);
      p.tuck = state.tuck * 0.9;
      state.fold += ((s.perched ? 1 : 0) - state.fold) * clamp(dt * 4, 0, 1);
      p.fold = state.fold;
      // The tail is the rudder and the brake: it opens in a turn and when
      // the bird slows, and closes to a blade in the stoop.
      const bank = (s.bank || 0) * RAD;
      p.tail = clamp(0.16 + Math.abs(bank) * 0.55 + 0.4 * (load - 1) - stoop * 0.3, 0.04, 0.95);
      p.twist = -bank * 0.3;
      // The feet: down and forward for the strike, down under it standing.
      state.strike += (clamp(s.strike || 0, 0, 1) - state.strike) * clamp(dt * 10, 0, 1);
      p.legs = Math.max(state.fold, state.strike, s.carry ? 0.8 : 0);
      p.stand = smooth(state.fold) * 0.95;
      quarry.visible = !!s.carry;
      // The head. Level with the world whatever the body is doing, turned
      // into the turn, and looking where the eyes are looking.
      const yawWant = clamp((s.turn || 0) * 0.6, -0.75, 0.75) + 0.06 * Math.sin(state.t * 0.6);
      state.headYaw += (yawWant - state.headYaw) * clamp(dt * 5, 0, 1);
      const pitWant = -0.14 + clamp(s.look || 0, -1, 1) * 0.3 - stoop * 0.25;
      state.headPitch += (pitWant - state.headPitch) * clamp(dt * 5, 0, 1);
      p.headYaw = -state.headYaw;
      p.headPitch = state.headPitch;
      p.headRoll = bank * 0.9;
      bird.apply();

      // The body: banked by what the picture has not already tilted, nose
      // down a little in the dive, thrown back for the strike, and breathing
      // up and down with each beat as a body under big wings does.
      const st = smooth(state.tuck);
      state.roll += ((s.roll || 0) * RAD - state.roll) * clamp(dt * 8, 0, 1);
      bird.root.rotation.set(-st * 0.2 + state.strike * 0.55 + 0.03 * state.amp * Math.sin(state.ph), 0, -state.roll, 'YXZ');
      bird.root.position.set(0, -0.06 * state.amp * Math.sin(state.ph - 0.5) - state.fold * 0.18, 0);

      // The sun, low in the east; the bird faces `bearing`.
      const az = (90 - (s.bearing || 0)) * RAD, el = 22 * RAD;
      sun.position.set(Math.sin(az) * Math.cos(el) * 5, Math.sin(el) * 5, -Math.cos(az) * Math.cos(el) * 5);

      // In the stoop the camera climbs over the bird and looks down its back.
      // Two other ways were tried and both were wrong. From straight behind,
      // an eagle with its wings shut is a ball. And pointing the bird down
      // the way it falls, which is what it does, turns its belly to a camera
      // that stays behind it. From above it is the dart it is, over ground
      // the map is by then looking steeply down at too.
      camera.position.set(HAWK_LENS.CAM[0] * k, (HAWK_LENS.CAM[1] + 0.5 * st) * k, (HAWK_LENS.CAM[2] - 0.6 * st) * k);
      camera.rotation.set((HAWK_LENS.PITCH + clamp(s.look || 0, -1, 1) * 3 - st * 22) * RAD, 0, 0);
      return struck;
    }

    function render() { renderer.render(scene, camera); }

    /** For the tests: draw, and read how opaque the picture is at these
     *  places (fractions of the canvas from its top left). */
    function alphaAt(pts) {
      renderer.render(scene, camera);
      const gl = renderer.getContext();
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      const px = new Uint8Array(4);
      return pts.map(([x, y]) => {
        gl.readPixels(Math.floor(x * (w - 1)), Math.floor((1 - y) * (h - 1)), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        return px[3];
      });
    }

    return { renderer, scene, camera, bird, resize, update, render, alphaAt, state, LENS: HAWK_LENS };
  }

  return { SPECIES, makeBird, makeFlock, makeHawkRig, beat, HAWK_LENS };
})();
