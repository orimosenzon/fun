// What the old tales left in the fortress: where each thing stands, and what of it one can hit. The
// modelling is in js/render/fantasy.js (what stands still) and js/render/fantasyLive.js (what does not).
// Same coordinates as js/sim/castle.js. `fig` is one of the carved figures of assets/models/fantasy.bin,
// looking along (fx, fz).
export const BEACONS = [];               // the signal fires on the peaks round about: world [x, y, z], filled by buildCastle
export function fantasy({ S, D, box, cyl, arch, gable, dbox, hide, hbox, torch }) {
  const fig = (k, x, y, z, fx, fz, s, o = {}) => D.push({ t: 'fig', k, x, y, z, yaw: Math.atan2(-fz, fx), s, ...o });
  const put = (t, x, y, z, o = {}) => D.push({ t: 'f_' + t, x, y, z, ...o });

  // ----- the two who guard the bridge: a king on his sword, a lady with a fire in a bowl, forty metres each -----
  for (const [k, sg] of [['king', 1], ['queen', -1]]) {
    const z = 34 * sg, x = -222;
    box(x - 8, x + 8, -16, 4.6, z - 8, z + 8, { tone: 0.92 }); dbox(x - 8.7, x + 8.7, -16, 0.7, z - 8.7, z + 8.7, { tone: 0.86 }); dbox(x - 8.5, x + 8.5, 4.6, 5.4, z - 8.5, z + 8.5, { tone: 1.02 }); box(x - 7.4, x + 7.4, 4.6, 6.6, z - 7.4, z + 7.4, { tone: 0.95 });
    fig(k, x, 6.5, z, -1, -0.22 * sg, 4); hide(x, z, 7.2, 6.6, 16); hide(x, z, 5.8, 16, 38); hide(x, z, 2.6, 38, 47); if (sg > 0) hide(x - 6.4, z - 1.4, 1.3, 6, 35); else hide(x - 7.8, z + 1.7, 3.4, 33, 38);
    put('runeband', x - 8.05, 2.7, z, { w: 13, h: 1.3, nx: -1, nz: 0, c: 0 });
    if (sg < 0) put('bowlfire', x - 7.75, 37.4, z + 1.7);
  }
  put('gaterunes', -164.62, 0, 0);
  // ----- the dragon asleep-with-one-eye-open on the roof of the gatehouse -----
  D.push({ t: 'dragon', x: -150, y: 55, z: 0 });
  hbox(-153.4, -146.6, 54, 62, -11, 8); hbox(-161, -151, 58, 69, 7, 13); hbox(-171, -160, 64, 69, -1, 8);
  // ----- lanterns that no smith of ours has made -----
  [[-219.5, -10.6, 0], [-219.5, 10.6, 0], [-112, -6, 1], [-84, 8, 2], [-62, 28, 0], [-42, 66, 1], [-108, 28, 2], [-10, 14, 0], [-12, -8, 1], [22, -20, 2], [-10, -84, 0], [30, 14, 1], [100, 34, 2], [114, 24, 0], [54, -34, 0], [92, -70, 1]].forEach(([x, z, c]) => { put('lantern', x, 0, z, { c }); hide(x, z, 0.3, 0, 4.9); });

  // ===== the outer ward =====
  // the shepherd of the trees, with toadstools between its toes
  fig('ent', -76, 0, -34, -0.45, 1, 1.15); hide(-76, -34, 2.3, 0, 14); hide(-76, -34, 6, 14, 20.5);
  [[-80.5, -30.5, 1.5], [-81.6, -32.2, 0.9], [-71.6, -31, 1.1], [-72.6, -29.3, 0.7], [-79.6, -28.4, 0.6], [-70.9, -36.5, 1.6], [-69.6, -34.9, 0.8]].forEach(([x, z, s]) => put('toadstool', x, 0, z, { s }));
  // a troll that the sunrise caught on its way home
  fig('troll', -58, 0, 4, -1, 0.35, 1.3); hide(-58, 4, 3, 0, 6.6); hide(-59, 6.4, 1, 6, 8.4);
  // the ring of standing stones, and the thing that floats in it
  for (let i = 0; i < 9; i++) { const a = i / 9 * 6.2832 + 0.2, x = -116 + 10 * Math.cos(a), z = 46 + 10 * Math.sin(a), h = 4.3 + 1.3 * ((i * 7) % 5) / 4; put('menhir', x, 0, z, { a, h, i }); hide(x, z, 0.95, 0, h); }
  cyl(-116, 46, 2.6, 0, 0.35, { n: 9 }); cyl(-116, 46, 1.9, 0.35, 0.7, { n: 9, tone: 1.05 }); D.push({ t: 'crystal', x: -116, y: 5.2, z: 46, r: 1.35, c: 0, beam: 34, shards: 7 }); hide(-116, 46, 1.6, 3, 7.4);
  // engines of war: two trebuchets, and a ram with a wolf's head
  for (const x of [-90, -64]) { put('trebuchet', x, 0, 60); hbox(x - 6, x + 6, 0, 4, 57.4, 62.6); hbox(x - 1.6, x + 1.6, 4, 9, 57.6, 62.4); }
  put('ram', -123, 0, 22); fig('wolf', -129.4, 2.05, 22, -1, 0, 0.85, { iron: 1 }); hbox(-130, -117.6, 0, 5.2, 19.8, 24.2);
  // the smithy of the dwarves: a furnace against the wall, and a runnel of molten iron
  arch('x', -42, -30, 0, 10, -31, -17, -24, 2.6, 2.4, { yb: 0.9, tone: 0.82 }); box(-41, -31, 10, 13, -29, -19, { tone: 0.8 }); box(-39.5, -33.5, 13, 41, -27, -21, { tone: 0.86 }); dbox(-40.1, -32.9, 41, 42.2, -27.6, -20.4);
  dbox(-42.5, -42, 5.6, 6.5, -28, -20, { tone: 1.1 }); put('smithy', -42, 0, -24); hbox(-53, -42, 5.4, 9.4, -32, -16); hide(-47.4, -18.6, 0.8, 0, 1.2); for (const z of [-31.4, -16.6]) hide(-52.4, z, 0.35, 0, 5.4);
  // the round door in the hill
  put('burrow', -126, 0, -50); hide(-126, -50, 8.6, 0, 1.6); S.push({ t: 'cyl', x: -126, z: -50, r: 8.4, r1: 3, y0: 1.6, y1: 5.4, m: 'hide' });
  put('cauldron', -64, 0, -64); hide(-64, -64, 1.1, 0, 1.6);
  // the market under the inner wall
  ['potions', 'maps', 'blades', 'pumpkins'].forEach((k, i) => { const z = 1 + 9.2 * i; put('stall', -35, 0, z, { k, i }); hbox(-38.4, -32.4, 0, 4.4, z - 3, z + 3); });
  // on the walls: ballistae, and fires ready to be lit
  for (const z of [-52, 52]) { put('ballista', -145, 24, z, { yaw: Math.PI }); hbox(-148, -142, 24, 26.4, z - 1.6, z + 1.6); } put('ballista', 145, 24, 70, { yaw: 0 }); put('ballista', 145, 24, -70, { yaw: 0 });
  for (const z of [-74, 74]) { put('pyre', -145, 24, z); hide(-145, z, 2.6, 24, 30); }

  // ===== the inner ward =====
  // the white tree: the course swings round it
  fig('white', 16, 0.4, -46, 1, 0.2, 1.3); cyl(16, -46, 5.4, 0, 0.5, { n: 28, tone: 1.12 }); hide(16, -46, 1.2, 0, 8); hide(16, -46, 8.5, 9, 17);
  // the sword that waits for its owner, a heaven of brass, the door to elsewhere, and what the dragon sits on when nobody looks
  put('swordstone', 62, 0, -52); D.push({ t: 'fig', k: 'boulder', x: 62, y: 0, z: -52, yaw: 0, s: 1 }); hide(62, -52, 2.2, 0, 1.9); hide(62, -52, 0.3, 1.9, 4.6);
  put('armillary', 101, 0, -54); hide(101, -54, 2.4, 0, 3.2); hide(101, -54, 5.2, 4.6, 14.6);
  arch('z', 74.4, 85.6, 0, 11.4, -65.2, -62.8, 80, 3.8, 5.2, { tone: 1.08 }); cyl(80, -64, 7.2, 0, 0.25, { n: 24, tone: 1.05 }); D.push({ t: 'portal', x: 80, y: 0, z: -64, r: 3.8, ys: 5.2 });
  put('hoard', 113, 0, -66); S.push({ t: 'cyl', x: 113, z: -66, r: 5, r1: 0.6, y0: 0, y1: 2.6, m: 'hide' });
  put('seeing', 20, 0, 12); hide(20, 12, 1.5, 0, 4.4); D.push({ t: 'orb', x: 20, y: 3.35, z: 12, r: 0.95 });
  // the alley: something has moved in between two of the arches
  D.push({ t: 'web', x0: 63, x1: 72, y: 17, z0: 16.4, z1: 39.6 }, { t: 'spider', x: 67.4, y: 15.4, z: 27, s: 1.45 }); hide(67.4, 27, 3, 13.8, 17); put('cocoon', 64.6, 13.4, 35.2, { h: 3.4 }); put('cocoon', 70.6, 14.2, 20.4, { h: 2.6 });
  // the hall is laid for a feast, and the candles hang in the air
  for (const z of [51.6, 60.4]) for (const x0 of [20, 42, 64, 86]) { put('feast', x0, 0, z, { L: 11, sg: z < 56 ? 1 : -1 }); hbox(x0, x0 + 11, 0, 1.3, z - 1.5, z + 1.5); }
  D.push({ t: 'candles', x0: 17, x1: 100, y0: 13.2, y1: 18.2, z0: 50, z1: 62, n: 170 });
  // the wizard's tower: no roof, four horns of stone, and a light that is seen from the lake
  for (let k = 0; k < 4; k++) { const a = (k + 0.5) * 1.5708, x = 126 + 9 * Math.cos(a), z = 86 + 9 * Math.sin(a); put('horn', x, 99, z, { a }); hide(x, z, 1.7, 99, 108); hide(x + 1.2 * Math.cos(a), z + 1.2 * Math.sin(a), 1.2, 108, 116); }
  D.push({ t: 'crystal', x: 126, y: 112, z: 86, r: 4.6, c: 0, beam: 0, shards: 9, rings: 3 }); hide(126, 86, 4, 104, 120); put('orbstand', 126, 99, 86);
  // stone beasts at the edges of the roofs, looking down
  const beast = (x, y, z, fx, fz, s = 1.35) => { fig('gargoyle', x, y, z, fx, fz, s); hide(x, z, 0.8 * s, y, y + 1.9 * s); };
  for (const [x, z, fx, fz] of [[39.4, -25.6, -1, -1], [39.4, 17.6, -1, 1], [82.6, 17.6, 1, 1]]) beast(x, 84.2, z, fx, fz, 2.2);
  for (const z of [38.4, 73.6]) for (const x of [9.0, 107.0]) beast(x, 24.3, z, x < 50 ? -1 : 1, z < 56 ? -0.6 : 0.6);
  for (const x of [36, 47, 58, 69, 80, 91]) beast(x, 20, 74.6, 0, 1);
  for (const z of [-22.4, 22.4]) beast(-164, 38.4, z, -1, z < 0 ? -0.5 : 0.5, 1.8);
  for (const z of [-60, -39, -18, 3]) beast(121.8, 18.7, z, -1, 0, 1.1);
}
