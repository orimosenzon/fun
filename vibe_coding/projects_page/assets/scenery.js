// Drawings live in the empty spaces. A project's thumbnail and text are never painted over.
(() => {
  const $ = id => document.getElementById(id);
  const root = document.documentElement;
  const gallery = $('gallery'), lanes = $('lanes'), stage = $('stage');
  const sky = document.querySelector('.skyway');
  const button = $('motion'), media = matchMedia('(prefers-reduced-motion: reduce)');
  const subjects = {
    pilot: 'foehn astrajet1 jetbike_game fable stealth',
    astronaut: 'orbit',
    planet: 'solar mandelbrot mandelscape surfaces zeta',
    music: 'letras claudia wikivoice',
    robot: 'optimus phonebot golem sidekick g4 one_prompt openclaw dragon-cloud agents-101',
    sparrow: 'birdman free_network karina',
    balloon: 'dereh_kitzur shchunot photomap academics ori empires pardes3d manhattan_project',
    road: 'roadster road-to-recovery hanadiv claude-auto',
    book: 'pardespedia deepcourse haskala remez embedding pipin hazia',
    paper: 'transparency coalition26 coalition information_theory transparency-ma-bonim',
    pencil: 'animate inbal',
    movie: 'vedit',
    numbers: '2048',
    karate: 'karate',
    coin: 'transparency-budget transparency-state_budget jerusalem_budget nudge',
    knight: 'pgn2study archon nash mmx',
    bee: 'bloom adamama',
    tiles: 'soduku high_school_math high_school_math-2 high_school_math-3 lagrange math_sims primes esla_vibe battery_density_chart'
  };
  const art = new Map();
  for (const [id, keys] of Object.entries(subjects)) {
    for (const key of keys.split(' ')) art.set(key, id);
  }
  function sprite(id) {
    const name = art.get(id) || 'paper';
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 168 106');
    svg.setAttribute('class', 'actor ' + name);
    const drawing = $('drawings').querySelector('#prop-' + name).cloneNode(true);
    drawing.removeAttribute('id');
    svg.append(drawing);
    return svg;
  }

  // The sky above the bay follows the carousel, even when it is enlarged.
  function showInSky(id) {
    if (!id || sky.dataset.project === id) return;
    sky.dataset.project = id;
    const flight = document.createElement('div');
    flight.className = 'flight';
    flight.append(sprite(id));
    sky.querySelector('.flight')?.remove();
    sky.append(flight);
  }
  stage?.addEventListener('stagechange', event => showInSky(event.detail));

  // Position one crossing in the gap after each visible grid row. Only mount
  // nearby crossings. Sorting/filtering can change rows without a window resize.
  const groups = new Map();
  const nearby = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const lane = entry.target;
      if (!lane.isConnected) continue;
      if (entry.isIntersecting) {
        if (!lane.firstChild && !gallery.classList.contains('list')) travel(lane, lane.cards[0]);
      } else {
        lane.replaceChildren();
      }
    }
  }, {rootMargin:'80px'});
  function travel(lane, card, selected = false) {
    if (!card || !lane) return;
    const walker = document.createElement('div');
    walker.className = 'walker';
    walker.dataset.project = card.id;
    const midpoint = (card.offsetLeft + card.offsetWidth / 2) / gallery.clientWidth;
    const reverse = lane.cards.length > 1 ? midpoint > .5 : lane.reverse;
    const start = selected ? midpoint : reverse ? .88 : .12;
    const end = reverse ? .10 : .90;
    walker.style.setProperty('--start', 100 * start + 'cqi');
    walker.style.setProperty('--end', 100 * end + 'cqi');
    const duration = selected ? 5.4 : lane.duration;
    walker.style.setProperty('--speed', (gallery.clientWidth < 540 ? duration * .74 : duration) + 's');
    const body = document.createElement('span');
    body.className = 'rider';
    if (reverse && !['coin','tiles','knight','numbers','music'].includes(art.get(card.id))) body.classList.add('reverse');
    body.append(sprite(card.id));
    walker.append(body);
    walker.addEventListener('animationend', e => {
      if (e.target !== walker || e.animationName !== 'cross' || !walker.isConnected) return;
      lane.reverse = !lane.reverse;
      if (gallery.classList.contains('list')) { lane.replaceChildren(); return; }
      const next = (lane.cards.indexOf(card) + 1) % lane.cards.length;
      travel(lane, lane.cards[next]);
    });
    lane.replaceChildren(walker);
  }
  function layout() {
    const rows = new Map();
    for (const card of gallery.children) {
      if (card.hidden) continue;
      const y = card.offsetTop + card.offsetHeight;
      if (!rows.has(y)) rows.set(y, []);
      rows.get(y).push(card);
    }
    const buffer = document.createDocumentFragment();
    nearby.disconnect();
    groups.clear();
    let i = 0;
    for (const [y,cards] of rows) {
      const lane = document.createElement('div');
      lane.className = 'crossing';
      lane.style.top = y + 'px';
      lane.cards = cards;
      lane.reverse = i % 2 === 0;
      lane.duration = 8 + i % 4;
      for (const card of cards) groups.set(card, lane);
      buffer.append(lane);
      nearby.observe(lane);
      i++;
    }
    lanes.replaceChildren(buffer);
  }
  let queued;
  function refresh() {
    cancelAnimationFrame(queued);
    queued = requestAnimationFrame(layout);
  }
  new ResizeObserver(refresh).observe(gallery);
  new MutationObserver(refresh).observe(gallery, {
    childList:true, subtree:true, attributes:true, attributeFilter:['hidden','class']
  });
  const heroVisible = new IntersectionObserver(entries => {
    const seen = entries[0].isIntersecting;
    root.classList.toggle('in-gallery', !seen);
    sky.classList.toggle('rest', !seen);
  });
  heroVisible.observe(document.querySelector('.hero'));

  let dwell;
  function greet(event) {
    const card = event.target.closest('.project-card');
    if (!card || card.contains(event.relatedTarget)) return;
    clearTimeout(dwell);
    dwell = setTimeout(() => {
      if (card.hidden || !groups.has(card) || root.classList.contains('calm')) return;
      const after = groups.get(card);
      let lane = after;
      if (after.getBoundingClientRect().top > innerHeight - 50) {
        if (after.previousElementSibling) lane = after.previousElementSibling;
        else if (!root.classList.contains('in-gallery')) { showInSky(card.id); return; }
      }
      travel(lane,card,true);
    }, event.type === 'focusin' ? 0 : 110);
  }
  function leave(event) {
    const card = event.target.closest('.project-card');
    if (!card || card.contains(event.relatedTarget)) return;
    clearTimeout(dwell);
    if (!event.relatedTarget?.closest?.('.project-card')) showInSky(stage?.dataset.project);
  }
  gallery.addEventListener('pointerover', event => { if (event.pointerType !== 'touch') greet(event); });
  gallery.addEventListener('pointerout',leave);
  gallery.addEventListener('focusin',greet);
  gallery.addEventListener('focusout',leave);

  // The landscape is a still painting. Only the wildlife, light and sky move.
  const air = document.querySelector('.atmosphere');
  for (let i = 0; i < 34; i++) {
    const mote = document.createElement('i');
    mote.className = i < 15 ? 'glint' : 'pollen';
    mote.style.left = ((i * 73 + 18) % 100) + '%';
    mote.style.top = (i < 15 ? 59 + (i * 13 % 11) : 12 + (i * 11 % 87)) + '%';
    mote.style.setProperty('--delay', (-i * 1.37) + 's');
    mote.style.setProperty('--period', (i < 15 ? 2.1 + i % 3 : 12 + i % 9) + 's');
    air.append(mote);
  }
  function motion() {
    let enabled = !media.matches;
    try {
      const choice = localStorage.getItem('ori-motion');
      if (choice === 'off') enabled = false;
    } catch {}
    setMotion(enabled);
  }
  function setMotion(enabled) {
    root.classList.toggle('calm', !enabled);
    button.setAttribute('aria-pressed', String(enabled));
    button.title = enabled ? 'עצירת אנימציות הרקע' : 'הפעלת אנימציות הרקע';
  }
  button.onclick = () => {
    const enabled = root.classList.contains('calm');
    setMotion(enabled);
    try { localStorage.setItem('ori-motion', enabled ? 'on' : 'off'); } catch {}
  };
  media.addEventListener('change',motion);
  motion();
  function suspend() {
    root.classList.toggle('rest',document.hidden || !!document.querySelector('dialog[open]'));
  }
  document.addEventListener('visibilitychange',suspend);
  document.querySelectorAll('dialog').forEach(panel => {
    panel.addEventListener('opened',suspend);
    panel.addEventListener('close',suspend);
  });
})();
