// סמלים בתפר צלב. כל תו הוא תפר אחד.
const G = {
  bread: ['....a....', '...aba...', '..a.a.a..', '..baaab..', '..a.a.a..', '..baaab..', '....a....', '....c....', '....c....'],
  mat: ['.........', '..aaaaa..', '.abbbbba.', '.aaaaaaa.', '..ccccc..', '.cdddddc.', '.ccccccc.', '.........', '.........'],
  knowledge: ['.........', 'aaa...aaa', 'abbaaabba', 'abbbabbba', 'abbbabbba', 'abbbabbba', 'aaabababa', '..aaaaa..', '.........'],
  energy: ['.....aa..', '....aa...', '...aa....', '..aaaaa..', '....aa...', '...aa....', '..aa.....', '..a......', '.........'],
  compute: ['.a.a.a.a.', 'aaaaaaaaa', '.abbbbba.', 'aabcccbaa', '.abcccba.', 'aabcccbaa', '.abbbbba.', 'aaaaaaaaa', '.a.a.a.a.'],
  pop: ['...aaa...', '...aaa...', '....a....', '..bbbbb..', '.b.bbb.b.', '...bbb...', '...b.b...', '..bb.bb..', '.........'],
  shield: ['aaaaaaaaa', 'abbbbbbba', 'abbbabbba', 'abbaaabba', 'abbbabbba', '.abbbbba.', '..abbba..', '...aba...', '....a....'],
  community: ['.aa...aa.', 'abba.abba', 'abbbabbba', 'abbbbbbba', '.abbbbba.', '..abbba..', '...aba...', '....a....', '.........'],
  trust: ['..aa.bb..', '.a..a..b.', 'a..b.a..b', 'a.b...a.b', 'a.b...a.b', 'a..b.a..b', '.a..b..b.', '..aa.bb..', '.........'],
  cult: ['..aaaaa..', '.a.....a.', '..aaaaa..', '....b....', '...bbb...', '...bbb...', '..bbbbb..', '..bbbbb..', '.bbbbbbb.'],
  tension: ['aa.....aa', 'aa.bbb.aa', '..bbbbb..', '.bbcbcbb.', '..bbbbb..', 'aa.bbb.aa', 'aa.....aa', '.........', '.........'],
  mis: ['..aaaaa..', '.abbbbba.', 'abbcccbba', 'abccdccba', 'abbcccbba', '.abbbbba.', '..aaaaa..', '.........', '.........'],
  house: ['....a....', '...aaa...', '..aaaaa..', '.aaaaaaa.', '..bbbbb..', '..bcbcb..', '..bbbbb..', '..bbcbb..', '.........'],
};
const PAL = { bread: ['#d99a2b', '#f0c65a', '#8a6a2c'], mat: ['#9a6b43', '#c99a68', '#7c5233', '#b98a5a'], knowledge: ['#3f6fa8', '#f3ead4'], energy: ['#e0a21c'], compute: ['#5b4a86', '#a993dc', '#e7dcff'], pop: ['#d9a47c', '#b8433a'], shield: ['#4a7a3a', '#a8c98a'], community: ['#a8392e', '#d9604c'], trust: ['#7d5aa0', '#b093cf'], cult: ['#e0b23c', '#9a6bd0'], tension: ['#5b5560', '#b8433a', '#ffd9a0'], mis: ['#2a2e52', '#6d79b8', '#f1ecff', '#1a1430'], house: ['#b8433a', '#e9d3a2', '#7c5233'] };
const cache = {};
export const icon = (k, size = 20) => { cache[k] ??= G[k].flatMap((r, y) => [...r].map((c, x) => c === '.' ? '' : `<path d="M${x + .12} ${y + .12}l.76.76M${x + .88} ${y + .12}l-.76.76" stroke="${PAL[k][c.charCodeAt(0) - 97]}"/>`)).join(''); return `<svg class="ic" width="${size}" height="${size}" viewBox="0 0 9 9" stroke-width=".44" stroke-linecap="round" aria-hidden="true">${cache[k]}</svg>`; };
