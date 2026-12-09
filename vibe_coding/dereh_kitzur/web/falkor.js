/* פאלקור - the luck dragon, as something to fly (Ori, 9/12/2026).
 *
 * "One more aircraft, and a harder one: Falkor, the luck dragon of The
 * NeverEnding Story. The way he flies is very much his own."
 *
 * It is. He has no wings. Ende's book says luck dragons are creatures of air
 * and warmth who swim through the sky the way fish swim through water, and
 * the film (1984) shows exactly that: thirteen metres of pearl-scaled body
 * going through the air in long vertical waves, a wave starting behind the
 * head and running down to the tail, the head itself held almost still at
 * the front of it, the short legs trailing, and a child sitting behind the
 * ears holding on to the fur. So nothing here flaps and nothing here banks
 * like an aeroplane. The whole of the flight is three things:
 *
 *   - the wave. A travelling sine along the spine, small at the neck and
 *     nearly a metre at the tail, slower than a wingbeat and never stopping.
 *     Faster flight is a faster, shallower wave, as it is for anything that
 *     swims.
 *   - the body follows the head. Each point of the spine is where the head
 *     was a moment ago: the rig keeps the head's heading and climb for the
 *     last few seconds and lays the body back along them. Turn, and the
 *     turn runs down the dragon; climb, and he is an S in the air.
 *   - the head leads, steady, ears streaming back.
 *
 * A wide lens of its own over the map's long one, as for the basket and the
 * eagle (balloon.js, raptor.js). Two places to see him from: riding the air
 * behind and above him, where all of him is in the picture and the wave can
 * be watched going down his back; and from the rider's seat, behind the
 * ears. Everything is made here, no model files and no pictures: the body
 * is a tube rebuilt every frame from the spine, the scales are drawn into a
 * canvas at load.
 *
 * He is drawn from the description above and not copied from a frame of the
 * film: a long white dragon with a dog's kind face. The name is the film's.
 *
 * Three.js is handed in by whoever calls (balloon.js has already fetched it).
 */
'use strict';

const Falkor = (() => {
  const RAD = Math.PI / 180;
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
  const wrap = (a) => { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; };

  const LEN = 13;            // metres, the back of the head to the tip of the tail
  const N = 46;              // points along the spine
  const RING = 14;           // and around each
  const DS = LEN / (N - 1);

  /* How thick he is along his length, metres of radius against the fraction
   * of the way down: a neck, a chest where the forelegs are, a long barrel,
   * hips, and then a tail that is nearly half of him. */
  const GIRTH = [[0, 0.33], [0.05, 0.36], [0.15, 0.53], [0.3, 0.5], [0.48, 0.47], [0.57, 0.45],
    [0.7, 0.31], [0.85, 0.16], [0.95, 0.08], [1, 0.04]];
  function girth(u) {
    for (let i = 1; i < GIRTH.length; i++) {
      if (u <= GIRTH[i][0]) {
        const [u0, r0] = GIRTH[i - 1], [u1, r1] = GIRTH[i];
        return lerp(r0, r1, smooth((u - u0) / (u1 - u0)));
      }
    }
    return 0.04;
  }

  const WAVE = {
    LEN: 7.5,                // metres from crest to crest
    HZ0: 0.42, HZ_V: 0.012,  // beats a second standing still, and more for each m/s
    A_HEAD: 0.07,            // metres of rise and fall at the neck,
    A_TAIL: 0.95,            // and at the tail, when ambling;
    FAST: 0.55,              // at full speed the wave is this share as deep
    SIDE: 0.5                // and half of it goes sideways, a quarter of a wave behind: seen from behind he is an S
  };

  const LENS = {
    VFOV: 44,
    HFOV_MIN: 58,
    VFOV_MAX: 92,
    // Behind and above the tail and a little off to one side, looking up
    // his back at the head: all of him is in the lower half of the picture,
    // the wave is seen running away from you, and the middle of the screen
    // is the sky he is going into.
    CAM: [3.6, 4.9, LEN + 0.6],
    LOOK: [-0.5, 1.5, 0.6],
    // The rider's seat: behind the ears, the neck and the head ahead.
    RIDE: [0, 1.25, 1.55],
    RIDE_LOOK: [0, 0.15, -3],
    RIDE_VFOV: 72
  };

  /* ---------- paint ---------- */

  function canvasOf(w, h) {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    return c;
  }

  /** Scales, as a tile: rows of overlapping rounded plates, each a little
   *  shell of mother-of-pearl - white, with pink in the shadow under its
   *  edge and a cold highlight on its shoulder. */
  function scales() {
    const S = 256, ROWS = 8, COLS = 8;
    const c = canvasOf(S, S);
    const g = c.getContext('2d');
    g.fillStyle = '#f4ebe6';
    g.fillRect(0, 0, S, S);
    const w = S / COLS, h = S / ROWS;
    for (let row = -1; row <= ROWS; row++) {
      for (let col = -1; col <= COLS; col++) {
        const x = (col + (row & 1 ? 0.5 : 0)) * w + w / 2, y = row * h + h * 0.5;
        const tint = (Math.sin(row * 12.9 + col * 78.2) * 43758.5) % 1;
        const grd = g.createRadialGradient(x - w * 0.12, y - h * 0.1, 1, x, y, w * 0.72);
        grd.addColorStop(0, '#ffffff');
        grd.addColorStop(0.55, tint > 0.5 || tint < -0.5 ? '#f6e9ea' : '#f3eef0');
        grd.addColorStop(1, '#e3c5cb');
        g.fillStyle = grd;
        g.beginPath();
        g.ellipse(x, y, w * 0.6, h * 0.72, 0, 0, 6.3);
        g.fill();
        g.strokeStyle = 'rgba(196, 150, 160, .55)';
        g.lineWidth = 1.4;
        g.beginPath();
        g.ellipse(x, y, w * 0.6, h * 0.72, 0, 0.1 * Math.PI, 0.9 * Math.PI);
        g.stroke();
      }
    }
    return c;
  }

  /** A fringe of fur: strands standing up out of the bottom edge, for the
   *  mane along his back. Alpha is the outline. */
  function fringe() {
    const W = 256, H = 64;
    const c = canvasOf(W, H);
    const g = c.getContext('2d');
    for (let i = 0; i < 150; i++) {
      const x = (i / 150) * W + Math.sin(i * 7.1) * 3;
      const top = H * (0.05 + 0.5 * Math.abs(Math.sin(i * 3.3 + 1)));
      const lean = Math.sin(i * 1.7) * 10 + 12;
      g.strokeStyle = i % 3 ? 'rgba(255,255,255,.96)' : 'rgba(244,228,224,.96)';
      g.lineWidth = 2.4 + (i % 4);
      g.lineCap = 'round';
      g.beginPath();
      g.moveTo(x, H);
      g.quadraticCurveTo(x + lean * 0.3, (H + top) / 2, x + lean, top);
      g.stroke();
    }
    g.fillStyle = 'rgba(255,255,255,.98)';
    g.fillRect(0, H * 0.72, W, H * 0.28);
    return c;
  }

  /* ---------- the rig ---------- */

  function makeRig(THREE, canvas) {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, premultipliedAlpha: true });
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(LENS.VFOV, 1, 0.1, 120);

    scene.add(new THREE.HemisphereLight(0xcfe0fa, 0x9a8c74, 1.5));
    const sun = new THREE.DirectionalLight(0xffe2bd, 3.2);
    scene.add(sun, sun.target);

    const texOf = (cv, rx, ry) => {
      const t = new THREE.CanvasTexture(cv);
      t.colorSpace = THREE.SRGBColorSpace;
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.repeat.set(rx || 1, ry || 1);
      t.anisotropy = 4;
      return t;
    };
    const col = (hex) => new THREE.Color(hex);
    const matScale = new THREE.MeshStandardMaterial({
      map: texOf(scales(), 5, 26), roughness: 0.42, metalness: 0.05, vertexColors: true,
      emissive: col(0x3a2a2c), emissiveIntensity: 0.35          // pearl: it is never quite in shadow
    });
    const fur = (hex, rough = 0.95) => new THREE.MeshStandardMaterial({ color: col(hex), roughness: rough, metalness: 0 });
    const matFur = fur(0xf6f1ea), matCream = fur(0xf1dfd3), matPink = fur(0xe9b7b0), matNose = fur(0x4a2f25, 0.5);
    const matEye = new THREE.MeshStandardMaterial({ color: col(0x5c1d17), roughness: 0.15, metalness: 0.1 });
    const matGlint = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const matMane = new THREE.MeshStandardMaterial({
      map: texOf(fringe(), 14, 1), alphaTest: 0.45, side: THREE.DoubleSide, roughness: 1,
      emissive: col(0x555555), emissiveIntensity: 0.25
    });

    const dragon = new THREE.Group();
    scene.add(dragon);

    /* The body: a tube of N rings, rebuilt each frame from the spine. */
    const R1 = RING + 1;
    const pos = new Float32Array(N * R1 * 3), nor = new Float32Array(N * R1 * 3);
    const uv = new Float32Array(N * R1 * 2), tint = new Float32Array(N * R1 * 3);
    const idx = [];
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < R1; j++) {
        const k = i * R1 + j;
        uv[k * 2] = j / RING;
        uv[k * 2 + 1] = i / (N - 1);
        // Paler and warmer underneath, where there is fur and not scale.
        const a = (j / RING) * 2 * Math.PI;
        const belly = smooth((-Math.sin(a) - 0.25) / 0.6);
        tint[k * 3] = 1; tint[k * 3 + 1] = lerp(1, 0.95, belly); tint[k * 3 + 2] = lerp(1, 0.9, belly);
      }
      if (i + 1 < N) {
        for (let j = 0; j < RING; j++) {
          const a = i * R1 + j, b = a + 1, c = a + R1, d = c + 1;
          idx.push(a, c, b, b, c, d);
        }
      }
    }
    const bodyGeo = new THREE.BufferGeometry();
    bodyGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    bodyGeo.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
    bodyGeo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    bodyGeo.setAttribute('color', new THREE.BufferAttribute(tint, 3));
    bodyGeo.setIndex(idx);
    const body = new THREE.Mesh(bodyGeo, matScale);
    body.frustumCulled = false;
    dragon.add(body);

    /* The mane: a ribbon of fur standing along the spine, from the back of
     * the head to where the tail begins to thin. */
    const MANE = Math.floor(N * 0.9);
    const mpos = new Float32Array(MANE * 2 * 3), muv = new Float32Array(MANE * 2 * 2);
    const midx = [];
    for (let i = 0; i < MANE; i++) {
      muv[i * 4] = i / (MANE - 1); muv[i * 4 + 1] = 0;
      muv[i * 4 + 2] = i / (MANE - 1); muv[i * 4 + 3] = 1;
      if (i + 1 < MANE) midx.push(i * 2, i * 2 + 2, i * 2 + 1, i * 2 + 1, i * 2 + 2, i * 2 + 3);
    }
    const maneGeo = new THREE.BufferGeometry();
    maneGeo.setAttribute('position', new THREE.BufferAttribute(mpos, 3));
    maneGeo.setAttribute('uv', new THREE.BufferAttribute(muv, 2));
    maneGeo.setIndex(midx);
    const mane = new THREE.Mesh(maneGeo, matMane);
    mane.frustumCulled = false;
    dragon.add(mane);

    /* The head. A long soft muzzle, a big dark nose, heavy white brows over
     * warm dark eyes, and ears that hang when he is still and stream back
     * when he flies. A dog's face, a kind one: that is who he is. */
    const head = new THREE.Group();
    dragon.add(head);
    const ball = (r, mat, sx, sy, sz, x, y, z, parent = head) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), mat);
      m.scale.set(sx, sy, sz);
      m.position.set(x, y, z);
      parent.add(m);
      return m;
    };
    ball(0.44, matFur, 1.0, 0.88, 1.12, 0, 0.14, -0.2);                  // skull
    ball(0.4, matFur, 0.95, 0.8, 1.0, 0, 0.02, 0.22);                    // into the neck
    ball(0.28, matCream, 0.98, 0.74, 1.95, 0, 0.03, -0.86);              // muzzle
    ball(0.2, matFur, 1.5, 0.62, 1.2, 0, 0.19, -0.6);                    // the bridge of the nose
    ball(0.105, matNose, 1.25, 0.85, 0.9, 0, 0.1, -1.36);                // nose
    const jaw = new THREE.Group();
    jaw.position.set(0, -0.08, -0.38);
    head.add(jaw);
    ball(0.22, matCream, 0.86, 0.42, 1.75, 0, -0.07, -0.4, jaw);
    ball(0.12, matPink, 1.0, 0.25, 1.6, 0, 0.0, -0.42, jaw);             // the tongue, when he laughs
    const ears = [];
    for (const s of [-1, 1]) {
      ball(0.3, matFur, 0.8, 0.8, 0.9, s * 0.3, -0.05, -0.42);           // cheek
      ball(0.09, matEye, 1, 1, 0.7, s * 0.25, 0.27, -0.55);              // eye
      ball(0.022, matGlint, 1, 1, 1, s * 0.25 - 0.02, 0.3, -0.615);
      ball(0.15, matFur, 1.35, 0.6, 1.0, s * 0.25, 0.39, -0.5).rotation.z = -s * 0.3;   // brow
      const ear = new THREE.Group();
      ear.position.set(s * 0.38, 0.34, -0.02);
      head.add(ear);
      ball(0.3, matFur, 0.3, 1.0, 0.62, s * 0.04, -0.27, 0.02, ear);
      ball(0.22, matPink, 0.12, 0.85, 0.5, -s * 0.03, -0.27, 0.02, ear);
      ears.push({ s, ear, ph: s > 0 ? 0 : 1.3 });
    }
    for (let i = 0; i < 5; i++) {                                         // the tuft between the ears
      const t = ball(0.13, matFur, 0.7, 1.5, 0.7, (i - 2) * 0.09, 0.5 - Math.abs(i - 2) * 0.03, 0.02 + (i % 2) * 0.12);
      t.rotation.x = 0.5;
    }

    /* Four short legs, carried back along the body the way an otter carries
     * them, paddling a little. */
    const legs = [];
    const mkLeg = (u, s) => {
      const g = new THREE.Group();
      dragon.add(g);
      const swing = new THREE.Group();
      g.add(swing);
      const upper = new THREE.Mesh(new THREE.SphereGeometry(0.24, 14, 10), matFur);
      upper.scale.set(0.85, 1.5, 1.0);
      upper.position.y = -0.2;
      const paw = new THREE.Mesh(new THREE.SphereGeometry(0.2, 14, 10), matCream);
      paw.scale.set(1, 0.65, 1.35);
      paw.position.set(0, -0.5, -0.1);
      swing.add(upper, paw);
      for (let k = -1; k <= 1; k++) {
        const toe = new THREE.Mesh(new THREE.SphereGeometry(0.075, 8, 6), matFur);
        toe.position.set(k * 0.11, -0.53, -0.33);
        swing.add(toe);
      }
      legs.push({ u, s, g, swing, ph: u * 9 + (s > 0 ? 0 : 2) });
    };
    for (const s of [-1, 1]) { mkLeg(0.17, s); mkLeg(0.56, s); }

    /* The end of the tail: a plume. */
    const plume = new THREE.Group();
    dragon.add(plume);
    for (let i = 0; i < 4; i++) {
      const p = new THREE.Mesh(new THREE.SphereGeometry(0.16, 10, 8), matFur);
      p.scale.set(0.7 - i * 0.1, 0.7 - i * 0.1, 1.9);
      p.position.set(Math.sin(i * 2.4) * 0.05, Math.cos(i * 2.4) * 0.05, 0.22 + i * 0.2);
      plume.add(p);
    }

    /* The rider: somebody small, sitting behind the ears and holding on.
     * Nobody in particular. */
    const rider = new THREE.Group();
    dragon.add(rider);
    {
      const skin = fur(0xd6a67a, 0.7), cloth = fur(0x9a6b3e, 0.9), hair = fur(0x2c1e15, 0.8), trousers = fur(0x6d7b62, 0.9);
      const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.15, 0.3, 4, 10), cloth);
      torso.position.set(0, 0.36, 0);
      torso.rotation.x = -0.35;                                           // leaning into it
      const hd = new THREE.Mesh(new THREE.SphereGeometry(0.125, 14, 10), skin);
      hd.position.set(0, 0.7, -0.14);
      const hr = new THREE.Mesh(new THREE.SphereGeometry(0.135, 14, 10), hair);
      hr.scale.set(1, 0.9, 1.05);
      hr.position.set(0, 0.74, -0.1);
      rider.add(torso, hd, hr);
      for (const s of [-1, 1]) {
        const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.07, 0.36, 4, 8), trousers);
        leg.position.set(s * 0.26, 0.03, -0.04);
        leg.rotation.set(0.5, 0, s * 0.75);
        const arm = new THREE.Mesh(new THREE.CapsuleGeometry(0.05, 0.36, 4, 8), cloth);
        arm.position.set(s * 0.17, 0.36, -0.3);
        arm.rotation.set(1.25, 0, -s * 0.2);
        rider.add(leg, arm);
      }
    }

    /* Luck: a few points of light that ride along him and go out, more of
     * them the faster he goes. Additive, so they are only ever light. */
    const SPARK = 70;
    const sp = new Float32Array(SPARK * 3), sc = new Float32Array(SPARK * 3);
    const sparkGeo = new THREE.BufferGeometry();
    sparkGeo.setAttribute('position', new THREE.BufferAttribute(sp, 3));
    sparkGeo.setAttribute('color', new THREE.BufferAttribute(sc, 3));
    // Light only: colour is added to what is behind and the picture's
    // opacity is left alone, so over the map a spark is a glint and never a
    // square of anything.
    const dot = canvasOf(32, 32);
    {
      const g = dot.getContext('2d');
      const grd = g.createRadialGradient(16, 16, 0, 16, 16, 16);
      grd.addColorStop(0, '#ffffff'); grd.addColorStop(0.3, '#bbbbbb'); grd.addColorStop(1, '#000000');
      g.fillStyle = grd;
      g.fillRect(0, 0, 32, 32);
    }
    const sparks = new THREE.Points(sparkGeo, new THREE.PointsMaterial({
      size: 0.22, map: new THREE.CanvasTexture(dot), vertexColors: true, transparent: true, depthWrite: false, sizeAttenuation: true,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
      blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor
    }));
    sparks.frustumCulled = false;
    dragon.add(sparks);
    const sparkT = new Float32Array(SPARK).map((_, i) => i / SPARK);
    const sparkAt = new Float32Array(SPARK * 4);                          // node, angle, out, speed

    /* ----- the spine ----- */
    const P = [];                       // where each point is, in the head's frame: -z ahead, y up
    const Rv = [], Uv = [], Tv = [];    // and its own right, up and ahead
    for (let i = 0; i < N; i++) {
      P.push(new THREE.Vector3(0, 0, i * DS));
      Rv.push(new THREE.Vector3(1, 0, 0)); Uv.push(new THREE.Vector3(0, 1, 0)); Tv.push(new THREE.Vector3(0, 0, -1));
    }
    // What the head has been doing: its heading and its climb, by the clock.
    const hist = [];
    const state = { t: 0, ph: 0, psi: 0, psiLast: null, laugh: 0, view: 0, viewK: 0, roll: 0, gamma: 0, speed: 20, boost: 0 };
    const basis = new THREE.Matrix4(), v = new THREE.Vector3(), eye = new THREE.Vector3(), aim = new THREE.Vector3();
    let fov0 = LENS.VFOV, aspect = 1.6;

    function resize(w, h, dpr) {
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
      aspect = w / h;
      const vForH = 2 * Math.atan(Math.tan(LENS.HFOV_MIN / 2 * RAD) / aspect) / RAD;
      fov0 = clamp(Math.max(LENS.VFOV, vForH), LENS.VFOV, LENS.VFOV_MAX);
      camera.aspect = aspect;
      camera.fov = fov0;
      camera.updateProjectionMatrix();
    }

    /** What the head was doing `tau` seconds ago. */
    function past(tau, out) {
      const t = state.t - tau;
      let k = hist.length - 1;
      while (k > 0 && hist[k - 1].t > t) k--;
      const b = hist[k], a = hist[Math.max(k - 1, 0)];
      const f = b.t > a.t ? clamp((t - a.t) / (b.t - a.t), 0, 1) : 1;
      out.psi = lerp(a.psi, b.psi, f); out.gamma = lerp(a.gamma, b.gamma, f); out.roll = lerp(a.roll, b.roll, f);
      return out;
    }
    const was = { psi: 0, gamma: 0, roll: 0 };

    /** One frame. `s`, from explore.js: speed in m/s, bearing in degrees,
     *  gamma the climb angle in radians (up is positive), bank in degrees
     *  (right side down is positive) and roll the share of it the picture
     *  has not already taken, boost 0..1 (how hard he is being asked to
     *  go), view 0 from behind or 1 from the rider's seat. */
    function update(s, dt) {
      state.t += dt;
      const speed = Math.max(s.speed || 0, 0);
      state.speed = speed;
      state.boost += (clamp(s.boost || 0, 0, 1) - state.boost) * clamp(dt * 3, 0, 1);
      // The heading, unwound, so that north through north is not a spin.
      const brg = (s.bearing || 0) * RAD;
      if (state.psiLast === null) state.psiLast = brg;
      state.psi += wrap(brg - state.psiLast);
      state.psiLast = brg;
      state.gamma += ((s.gamma || 0) - state.gamma) * clamp(dt * 5, 0, 1);
      state.roll += ((s.bank || 0) * RAD - state.roll) * clamp(dt * 4, 0, 1);
      hist.push({ t: state.t, psi: state.psi, gamma: state.gamma, roll: state.roll });
      while (hist.length > 2 && hist[1].t < state.t - 4) hist.shift();

      // The wave: faster and shallower with speed.
      const fast = clamp((speed - 12) / 30, 0, 1);
      state.ph += 2 * Math.PI * (WAVE.HZ0 + WAVE.HZ_V * speed) * dt;
      const deep = lerp(1, WAVE.FAST, fast);
      const kw = 2 * Math.PI / WAVE.LEN;
      const vEff = Math.max(speed, 7);

      // Lay the body back along where the head has been.
      P[0].set(0, 0, 0);
      for (let i = 0; i < N; i++) {
        const dist = i * DS;
        past(dist / vEff, was);
        const dpsi = was.psi - state.psi;
        // The climb each part of him is in, against the head's.
        const dg = was.gamma - state.gamma;
        if (i + 1 < N) {
          P[i + 1].set(
            P[i].x - DS * Math.sin(dpsi) * Math.cos(dg),
            P[i].y - DS * Math.sin(dg),
            P[i].z + DS * Math.cos(dpsi) * Math.cos(dg));
        }
        Uv[i].set(0, 1, 0);
        Rv[i].x = was.roll;                                               // kept here for the frame, below
      }
      // And the wave on top of that, up and down and a little from side to
      // side, growing from the neck to the tail.
      for (let i = 0; i < N; i++) {
        const u = i / (N - 1), dist = i * DS;
        const amp = lerp(WAVE.A_HEAD, WAVE.A_TAIL, Math.pow(u, 0.85)) * deep;
        P[i].y += amp * Math.sin(state.ph - kw * dist);
        P[i].x += amp * WAVE.SIDE * Math.cos(state.ph - kw * dist) * (1 - Math.pow(1 - u, 6));
      }
      // Each point's own frame: ahead along the spine, up as near to up as
      // that leaves, rolled by the bank that part of him was in.
      for (let i = 0; i < N; i++) {
        const a = P[Math.max(i - 1, 0)], b = P[Math.min(i + 1, N - 1)];
        const roll = Rv[i].x;
        Tv[i].copy(a).sub(b).normalize();
        Rv[i].crossVectors(Tv[i], v.set(0, 1, 0)).normalize();
        Uv[i].crossVectors(Rv[i], Tv[i]).normalize();
        const c = Math.cos(roll), sn = Math.sin(roll);
        v.copy(Uv[i]);
        Uv[i].multiplyScalar(c).addScaledVector(Rv[i], sn);
        Rv[i].multiplyScalar(c).addScaledVector(v, -sn);
      }

      // The skin.
      for (let i = 0; i < N; i++) {
        const r = girth(i / (N - 1));
        for (let j = 0; j < R1; j++) {
          const a = (j / RING) * 2 * Math.PI, ca = Math.cos(a), sa = Math.sin(a);
          const k = (i * R1 + j) * 3;
          const nx = Rv[i].x * ca + Uv[i].x * sa, ny = Rv[i].y * ca + Uv[i].y * sa, nz = Rv[i].z * ca + Uv[i].z * sa;
          pos[k] = P[i].x + r * (Rv[i].x * ca + Uv[i].x * sa * 0.92);
          pos[k + 1] = P[i].y + r * (Rv[i].y * ca + Uv[i].y * sa * 0.92);
          pos[k + 2] = P[i].z + r * (Rv[i].z * ca + Uv[i].z * sa * 0.92);
          nor[k] = nx; nor[k + 1] = ny; nor[k + 2] = nz;
        }
      }
      bodyGeo.attributes.position.needsUpdate = true;
      bodyGeo.attributes.normal.needsUpdate = true;

      // The mane, streaming: it leans back with speed and shivers.
      for (let i = 0; i < MANE; i++) {
        const u = i / (N - 1), r = girth(u);
        const h = lerp(0.36, 0.1, smooth((u - 0.35) / 0.6)) + (i < 3 ? 0.12 : 0);
        const k = i * 6;
        const bx = P[i].x + Uv[i].x * r * 0.86, by = P[i].y + Uv[i].y * r * 0.86, bz = P[i].z + Uv[i].z * r * 0.86;
        const back = 0.25 + 0.5 * fast, shiver = 0.05 * Math.sin(state.t * 9 + i * 1.3);
        mpos[k] = bx; mpos[k + 1] = by; mpos[k + 2] = bz;
        mpos[k + 3] = bx + Uv[i].x * h - Tv[i].x * h * back + Rv[i].x * shiver;
        mpos[k + 4] = by + Uv[i].y * h - Tv[i].y * h * back + Rv[i].y * shiver;
        mpos[k + 5] = bz + Uv[i].z * h - Tv[i].z * h * back + Rv[i].z * shiver;
      }
      maneGeo.attributes.position.needsUpdate = true;
      maneGeo.computeVertexNormals();

      const frame = (obj, i, side, down, along) => {
        basis.makeBasis(Rv[i], Uv[i], v.copy(Tv[i]).negate());
        obj.quaternion.setFromRotationMatrix(basis);
        obj.position.copy(P[i]).addScaledVector(Rv[i], side).addScaledVector(Uv[i], down).addScaledVector(Tv[i], along);
      };

      // The head: at the front of the spine, level, looking where he goes,
      // tipped a little into a turn. It hardly rides the wave at all.
      frame(head, 0, 0, 0.06, 0.25);
      const turning = clamp(-(past(0.35, was).psi - state.psi) * 1.2, -0.5, 0.5);
      head.rotateY(-turning * 0.5);
      head.rotateZ(-state.roll * 0.35);
      // He laughs when he is asked to go.
      state.laugh += ((state.boost > 0.5 ? 1 : 0) - state.laugh) * clamp(dt * 4, 0, 1);
      jaw.rotation.x = 0.06 + state.laugh * (0.32 + 0.08 * Math.sin(state.t * 13));
      for (const e of ears) {
        // Hanging at rest; streaming back, and flapping, at speed.
        const backSwept = lerp(0.25, 1.25, clamp(speed / 30, 0, 1)) + 0.12 * Math.sin(state.t * 8 + e.ph) * clamp(speed / 15, 0.2, 1);
        e.ear.rotation.set(backSwept, 0, e.s * (0.25 + 0.15 * Math.sin(state.t * 5.5 + e.ph)));
      }
      for (const l of legs) {
        const i = Math.round(l.u * (N - 1)), r = girth(l.u);
        frame(l.g, i, l.s * r * 0.72, -r * 0.45, 0);
        l.swing.rotation.set(-(1.15 + 0.22 * Math.sin(state.ph * 0.5 + l.ph)), 0, l.s * 0.25);
      }
      frame(plume, N - 1, 0, 0, 0);
      {
        const i = 2;
        frame(rider, i, 0, girth(i / (N - 1)) * 0.8, 0.1);
        rider.visible = state.view < 0.5;
      }

      // Luck.
      const lit = 0.25 + 0.75 * state.boost;
      for (let k = 0; k < SPARK; k++) {
        sparkT[k] += dt * (0.6 + sparkAt[k * 4 + 3]);
        if (sparkT[k] >= 1) {
          sparkT[k] = 0;
          sparkAt[k * 4] = Math.floor(Math.random() * (N - 2));
          sparkAt[k * 4 + 1] = Math.random() * 6.28;
          sparkAt[k * 4 + 2] = 0.2 + Math.random() * 0.9;
          sparkAt[k * 4 + 3] = Math.random() * 0.9;
        }
        const i = sparkAt[k * 4] | 0, a = sparkAt[k * 4 + 1], out = girth(i / (N - 1)) + sparkAt[k * 4 + 2] * (0.4 + sparkT[k]);
        sp[k * 3] = P[i].x + (Rv[i].x * Math.cos(a) + Uv[i].x * Math.sin(a)) * out;
        sp[k * 3 + 1] = P[i].y + (Rv[i].y * Math.cos(a) + Uv[i].y * Math.sin(a)) * out;
        sp[k * 3 + 2] = P[i].z + (Rv[i].z * Math.cos(a) + Uv[i].z * Math.sin(a)) * out + sparkT[k] * 1.5;
        const b = Math.sin(sparkT[k] * Math.PI) * lit * (0.6 + 0.4 * Math.sin(state.t * 30 + k));
        sc[k * 3] = b; sc[k * 3 + 1] = b * 0.92; sc[k * 3 + 2] = b * 0.7;
      }
      sparkGeo.attributes.position.needsUpdate = true;
      sparkGeo.attributes.color.needsUpdate = true;

      // All of him: nose up in a climb and down in a dive, and leaning by
      // the part of the bank the picture has not already taken.
      dragon.rotation.set(state.gamma * 0.7, 0, -(s.roll || 0) * RAD, 'YXZ');

      // The sun, low in the east; he faces `bearing`.
      const az = (90 - (s.bearing || 0)) * RAD, el = 24 * RAD;
      sun.position.set(Math.sin(az) * Math.cos(el) * 20, Math.sin(el) * 20, -Math.cos(az) * Math.cos(el) * 20);

      // Where he is seen from.
      state.view = s.view ? 1 : 0;
      state.viewK += (state.view - state.viewK) * clamp(dt * 3.5, 0, 1);
      const kV = smooth(state.viewK);
      // On a tall screen the camera stands further back, so that the whole
      // of his length still fits across less width.
      const back = aspect < 1 ? 1.25 : 1;
      eye.set(lerp(LENS.CAM[0] * back, LENS.RIDE[0], kV), lerp(LENS.CAM[1] * back, LENS.RIDE[1], kV), lerp(LENS.CAM[2] * back, LENS.RIDE[2], kV));
      aim.set(lerp(LENS.LOOK[0], LENS.RIDE_LOOK[0], kV), lerp(LENS.LOOK[1], LENS.RIDE_LOOK[1], kV), lerp(LENS.LOOK[2], LENS.RIDE_LOOK[2], kV));
      // The rider's seat rides the neck.
      eye.addScaledVector(P[2], kV);
      aim.addScaledVector(P[0], kV);
      dragon.updateMatrixWorld(true);
      camera.position.copy(eye).applyMatrix4(dragon.matrixWorld).lerp(eye, 1 - kV);
      v.copy(aim).applyMatrix4(dragon.matrixWorld).lerp(aim, 1 - kV);
      camera.up.set(0, 1, 0);
      camera.lookAt(v);
      const fov = lerp(fov0, Math.max(fov0, LENS.RIDE_VFOV), kV);
      if (Math.abs(fov - camera.fov) > 0.01) { camera.fov = fov; camera.updateProjectionMatrix(); }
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

    /** For the tests: where the points of the spine are, and where on the
     *  screen the head and the tail fall. */
    function debug() {
      dragon.updateMatrixWorld(true);
      const on = (p) => { const q = v.copy(p).applyMatrix4(dragon.matrixWorld).project(camera); return [+((q.x + 1) / 2).toFixed(3), +((1 - q.y) / 2).toFixed(3)]; };
      return { spine: P.map((p) => [+p.x.toFixed(2), +p.y.toFixed(2), +p.z.toFixed(2)]), head: on(P[0]), mid: on(P[N >> 1]), tail: on(P[N - 1]),
        ph: state.ph, view: state.view, laugh: state.laugh, rider: rider.visible };
    }

    return { renderer, scene, camera, dragon, resize, update, render, alphaAt, debug, state, LENS, WAVE };
  }

  return { makeRig, LENS, WAVE, LEN, N };
})();
