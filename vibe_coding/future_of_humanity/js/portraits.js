// דיוקנאות מאוירים ופשוטים. איור סמלי ולא דמיון מצולם, לפי כללי הפרויקט.
const P = {
  openai: { skin: '#eec3a0', hair: '#6d4a32', h: 'tousle', wear: '#4a5a66', bg: '#bfe3d8' },
  anthropic: { skin: '#e9b996', hair: '#3d2a20', h: 'curly', glasses: 1, wear: '#5a6f86', bg: '#f3cdb8' },
  xai: { skin: '#efc6a6', hair: '#40302a', h: 'short', wear: '#17191d', tee: 1, bg: '#c8cfec' },
  google: { skin: '#d9a883', hair: '#2a211e', h: 'crop', glasses: 1, wear: '#2e3c50', bg: '#c4daf5' },
  meta: { skin: '#f0cbb0', hair: '#7a4f33', h: 'curly', wear: '#2b2f36', tee: 1, chain: 1, bg: '#c2cff0' },
  deepseek: { skin: '#eec59c', hair: '#17181c', h: 'side', glasses: 1, wear: '#3b4351', bg: '#d6c9f2' },
  mistral: { skin: '#efc7a8', hair: '#5b3d2a', h: 'wave', stubble: 1, wear: '#3a4a5e', shirt: 1, bg: '#f5dcb4' },
  nvidia: { skin: '#e6b98f', hair: '#a9adb0', h: 'side', glasses: 1, wear: '#15161a', tee: 1, jacket: 1, bg: '#cfe3b4' },
  usa: { skin: '#eeb082', hair: '#eac25f', h: 'sweep', wear: '#22355e', tie: '#c9302c', bg: '#cfdcec' },
  eu: { skin: '#f2cdb1', hair: '#e6cc92', h: 'bob', wear: '#2f57a8', woman: 1, bg: '#d4dcf4' },
  china: { skin: '#e8bd93', hair: '#1b1c20', h: 'full', wear: '#20283a', tie: '#8c2430', bg: '#f0cfc6' },
  india: { skin: '#c79064', hair: '#eceae4', h: 'crop', beard: '#f3f1ec', glasses: 1, wear: '#e39a45', kurta: 1, bg: '#fbe0bd' },
  russia: { skin: '#edc6a6', hair: '#bca27c', h: 'thin', wear: '#272b36', tie: '#5d2b38', bg: '#d8dbe2' },
  saudi: { skin: '#c99468', hair: '#1c1815', h: 'ghutra', beard: '#1c1815', wear: '#f4efe4', kurta: 1, bg: '#cfe5cf' },
};
const HAIR = {
  tousle: c => `<path d="M27 47c-5-24 8-34 24-34 17 0 27 11 22 33l-4-12c-5-1-8-4-9-7-4 5-11 7-17 6-5 1-9 4-11 4z" fill="${c}"/><path d="M35 17l3-6 5 5 6-7 4 6 8-3-1 7z" fill="${c}"/>`,
  curly: c => [[30, 34], [33, 24], [41, 17], [50, 15], [59, 17], [67, 24], [70, 34], [45, 23], [55, 23], [37, 29], [63, 29]].map(p => `<circle cx="${p[0]}" cy="${p[1]}" r="7.4" fill="${c}"/>`).join(''),
  short: c => `<path d="M28 42c-3-20 7-28 22-28s25 8 22 28l-3-9c-3-6-8-8-19-8s-16 2-19 8z" fill="${c}"/>`,
  crop: c => `<path d="M29 38c-1-15 8-22 21-22s22 7 21 22l-3-7c-6-7-30-7-36 0z" fill="${c}"/>`,
  side: c => `<path d="M27 44c-4-22 8-31 24-31 15 0 25 9 22 31l-4-11c-12 0-24-3-30-9 0 5-6 9-9 10z" fill="${c}"/>`,
  wave: c => `<path d="M26 52c-6-26 6-39 24-39s30 12 24 39c-1-7-3-13-6-17-7 0-17-3-22-9-3 6-10 9-14 10-3 4-5 9-6 16z" fill="${c}"/>`,
  sweep: c => `<path d="M26 43c-5-18 5-30 25-30 18 0 27 9 23 29l-4-9c-9 2-24 0-37-6 3 5 1 9-3 10z" fill="${c}"/><path d="M29 27c12-13 34-11 43 2-14-4-28-3-43-2z" fill="#f4d680"/>`,
  bob: c => `<path d="M24 58c-5-30 5-46 26-46s31 16 26 46c-2 5-7 5-8 0 1-12-1-20-5-25-9 1-19-1-24-6-1 8-6 14-7 31-1 5-6 5-8 0z" fill="${c}"/>`,
  full: c => `<path d="M27 42c-4-20 7-29 23-29s27 9 23 29l-4-10c-10-4-28-4-38 0z" fill="${c}"/>`,
  thin: c => `<path d="M28 42c-2-12 1-19 5-22 9-5 25-5 34 0 4 3 7 10 5 22l-4-12c-6-6-30-6-36 0z" fill="${c}" opacity=".85"/>`,
  ghutra: () => `<path d="M22 78c-3-40 6-66 28-66s31 26 28 66l-9 4c3-24 1-42-3-48-8-4-24-4-32 0-4 6-6 24-3 48z" fill="#fbf7f0"/><path d="M27 34l8-10M24 48l9-14M23 62l7-14M73 34l-8-10M76 48l-9-14M77 62l-7-14M38 16l5 9M62 16l-5 9M50 13v11" stroke="#c4483d" stroke-width="2.4" fill="none"/><path d="M28 31c10-7 34-7 44 0" stroke="#17181b" stroke-width="4.5" fill="none"/>`,
};
export function portrait(id, size = 64) {
  const p = P[id], dark = '#2b2320';
  return `<svg viewBox="0 0 100 100" width="${size}" height="${size}" aria-hidden="true"><rect width="100" height="100" fill="${p.bg}"/>
  <path d="M8 102c2-20 16-27 31-29h22c15 2 29 9 31 29z" fill="${p.wear}"/>${p.jacket ? '<path d="M39 73l-9 6 8 23M61 73l9 6-8 23" stroke="#4b4e55" stroke-width="2.5" fill="none"/>' : ''}
  <path d="M41 62h18v13c-4 7-14 7-18 0z" fill="${p.skin}"/><path d="M41 67c5 5 13 5 18 0v4c-5 5-13 5-18 0z" fill="#000" opacity=".13"/>
  ${p.tie ? `<path d="M40 73l10 10 10-10 4 5-12 24h-4L36 78z" fill="#f7f7f4"/><path d="M47 81h6l3 21H44z" fill="${p.tie}"/>` : p.kurta ? '<path d="M45 76h10v26H45z" fill="#000" opacity=".1"/>' : p.tee ? `<path d="M38 74c6 8 18 8 24 0" stroke="#fff" stroke-opacity=".18" stroke-width="2.5" fill="none"/>` : p.woman ? '<path d="M40 74l10 14 10-14z" fill="#f6f1ea"/>' : '<path d="M39 73l11 13 11-13 4 4-15 18-15-18z" fill="#f1f3f3"/>'}
  ${p.chain ? '<path d="M37 76c6 13 20 13 26 0" stroke="#e8c04d" stroke-width="2" fill="none"/>' : ''}
  <ellipse cx="29.500" cy="46" rx="4" ry="6" fill="${p.skin}"/><ellipse cx="70.500" cy="46" rx="4" ry="6" fill="${p.skin}"/>
  <path d="M30 40c0-15 8-22 20-22s20 7 20 22c0 17-8 29-20 29S30 57 30 40z" fill="${p.skin}"/><path d="M58 20c8 3 12 10 12 20 0 17-8 29-20 29 10-6 15-24 8-49z" fill="#000" opacity=".06"/>
  ${p.stubble ? '<path d="M32 50c2 13 9 19 18 19s16-6 18-19c-4 7-9 6-18 6s-14 1-18-6z" fill="#4a3426" opacity=".28"/>' : ''}
  ${p.beard ? `<path d="M30 44c0 19 8 29 20 29s20-10 20-29c-3 9-8 9-11 8-5-2-13-2-18 0-3 1-8 1-11-8z" fill="${p.beard}"/>` : ''}
  ${HAIR[p.h](p.hair)}
  <path d="M37 39c2-2 6-2 8-.5M55 38.500c2-1.500 6-1.500 8 .5" stroke="${p.h === 'ghutra' ? '#1c1815' : p.beard ? '#8f8a80' : p.hair}" stroke-width="2.200" fill="none" stroke-linecap="round"/><circle cx="41.500" cy="44.500" r="2.200" fill="${dark}"/><circle cx="58.500" cy="44.500" r="2.200" fill="${dark}"/>
  <path d="M50 45l-2.500 8h4" stroke="#000" stroke-opacity=".28" stroke-width="1.600" fill="none" stroke-linecap="round"/><path d="M43.500 59.500c4 2.600 9 2.600 13 0" stroke="${p.woman ? '#b8494a' : '#8c4a3c'}" stroke-width="2.200" fill="none" stroke-linecap="round"/>
  ${p.glasses ? `<g fill="#fff" fill-opacity=".16" stroke="#26262a" stroke-width="1.800"><rect x="34.500" y="39.500" width="13" height="10.500" rx="4"/><rect x="52.500" y="39.500" width="13" height="10.500" rx="4"/><path d="M47.500 43.500h5M34.500 43l-4-1.500M65.500 43l4-1.500" fill="none"/></g>` : ''}</svg>`;
}
