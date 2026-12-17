// A filtered URL is shareable. Existing #project links keep working on their own.
window.vcStats = fetch('projects_page/stats.json', {cache: 'no-cache'})
  .then(r => r.ok ? r.json() : null)
  .catch(() => null);

(() => {
  const $ = id => document.getElementById(id);
  const query = $('query'), order = $('order'), gallery = $('gallery');
  const cards = [...gallery.children], byId = new Map(cards.map(card => [card.id, card]));
  const categories = [...$('categories').children];
  const dialogs = new Map([['stage','slideshow'], ['stats','analytics'], ['toc','contents']]);
  const modes = document.querySelectorAll('[data-mode]');
  const title = document.title;
  const name = card => card.querySelector('.read').textContent;
  const collator = new Intl.Collator(['he', 'en'], {numeric: true, sensitivity: 'base'});
  const normalize = text => text.toLowerCase().normalize('NFKD')
    .replace(/[\u0300-\u036f\u0591-\u05c7"'״׳’]/g, '').replace(/[-_־–—]/g,' ');
  const searchable = new Map(cards.map(card => [card, normalize(card.id + ' ' + card.textContent)]));
  const read = key => { try { return localStorage.getItem('ori-' + key); } catch { return null; } };
  function write(key, value) {
    try { localStorage.setItem('ori-' + key, value); return true; } catch { return false; }
  }
  function getSaved() {
    try {
      const ids = JSON.parse(read('saved'));
      if (Array.isArray(ids)) return new Set(ids.filter(id => byId.has(id)));
    } catch {}
    return new Set();
  }
  let saved = getSaved(), category = '', scope = '', current = null, visible = cards;
  let views = null, sort = '', lastChoice, toastTimer;

  function setTheme(dark) {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    $('theme').title = dark ? 'מצב בהיר' : 'מצב כהה';
    $('theme').setAttribute('aria-label', $('theme').title);
  }
  setTheme(read('theme') === 'dark');
  $('theme').onclick = () => {
    setTheme(document.documentElement.dataset.theme !== 'dark');
    write('theme', document.documentElement.dataset.theme);
  };
  function mode(value) {
    const list = value === 'list';
    gallery.classList.toggle('list', list);
    modes.forEach(b => b.setAttribute('aria-pressed', (b.dataset.mode === 'list') === list));
  }
  mode(read('mode'));
  modes.forEach(b => b.onclick = () => { mode(b.dataset.mode); write('mode', b.dataset.mode); });

  function sortCards() {
    if (sort === order.value) return;
    sort = order.value;
    const sorted = [...cards];
    if (sort === 'az' || sort === 'za') {
      sorted.sort((a,b) => collator.compare(name(a), name(b)) * (sort === 'az' ? 1 : -1));
    } else if (sort === 'popular' && views) {
      sorted.sort((a,b) => (views[b.id]?.[1] || 0) - (views[a.id]?.[1] || 0));
    }
    gallery.append(...sorted);
  }
  function render(updateURL = true) {
    sortCards();
    const text = query.value.trim(), words = normalize(text).split(/\s+/).filter(Boolean);
    const onlySaved = scope === 'saved';
    const scopes = {saved:'שמורים', try:'זמינים בדפדפן', ai:'עם רכיב AI'};
    visible = [];
    for (const card of gallery.children) {
      card.hidden = (category && card.dataset.category !== category) ||
        (onlySaved && !saved.has(card.id)) || (scope === 'try' && card.dataset.live !== '1') ||
        (scope === 'ai' && card.dataset.ai !== '1') ||
        !words.every(w => searchable.get(card).includes(w));
      if (!card.hidden) visible.push(card);
    }
    categories.forEach(b => b.setAttribute('aria-pressed', b.dataset.category === category));
    const section = onlySaved ? 'saved' : scope === 'try' ? 'try' : 'home';
    for (const id of ['home', 'saved', 'try']) {
      if (id === section) $(id).setAttribute('aria-current', 'page');
      else $(id).removeAttribute('aria-current');
    }
    const n = visible.length, noneSaved = onlySaved && saved.size === 0;
    $('results').hidden = !n || !(text || category || scope);
    $('results').querySelector('strong').textContent = [scopes[scope],
      n === 1 ? 'פרויקט אחד' : n + ' פרויקטים'].filter(Boolean).join(' · ');
    $('empty').hidden = n > 0;
    $('empty').querySelector('h2').textContent = noneSaved ? 'עוד אין פרויקטים שמורים' : 'לא נמצאו פרויקטים';
    $('empty').querySelector('p').textContent = noneSaved ? 'לחצו על הסימנייה בכרטיס כדי לשמור אותו בדפדפן הזה.' : 'נסו מילה אחרת או קטגוריה נוספת.';
    $('random').disabled = !n;
    if (!updateURL) return;
    const url = new URL(location.href);
    for (const [key, value] of Object.entries({q: text, cat: category, in: scope, sort: sort === 'chosen' ? '' : sort})) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    url.hash = '';
    history.replaceState(null, '', url);
  }
  function restore() {
    const p = new URLSearchParams(location.search);
    query.value = p.get('q') || '';
    category = categories.find(b => b.dataset.category === p.get('cat'))?.dataset.category || '';
    scope = ['saved','ai','try'].includes(p.get('in')) ? p.get('in') : '';
    order.value = [...order.options].find(o => o.value === p.get('sort') && !o.disabled)?.value || 'chosen';
    render(false);
  }
  function reset(filter = '', cat = '') {
    query.value = '';
    scope = filter;
    category = cat;
    $('categories').scrollLeft = 0;
    render();
  }
  query.addEventListener('input', () => render());
  query.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.isComposing) {
      e.preventDefault();
      query.blur();
      if (visible.length === 1) openHash(visible[0].id);
      else $('catalog').scrollIntoView();
    }
  });
  $('clear').onclick = () => { query.value = ''; render(); query.focus(); };
  order.onchange = () => render();
  categories.forEach(b => b.onclick = () => {
    category = b.dataset.category;
    render();
  });
  document.querySelectorAll('.reset').forEach(b => b.onclick = () => reset());
  $('random').onclick = () => {
    const choices = visible.filter(c => c !== lastChoice);
    lastChoice = choices[Math.floor(Math.random() * choices.length)] || visible[0];
    if (lastChoice) openHash(lastChoice.id);
  };

  function updateSaves() {
    function mark(button, card) {
      button.setAttribute('aria-pressed', saved.has(card.id));
      button.title = saved.has(card.id) ? 'הסרה מהשמורים' : 'שמירה';
      button.setAttribute('aria-label', button.title + ' · ' + name(card));
    }
    cards.forEach(c => mark(c.querySelector('.save'), c));
    const count = $('saved').querySelector('span');
    count.hidden = !saved.size;
    count.textContent = saved.size;
    if (current) mark($('project').querySelector('.save'), current);
  }
  function toggle(card) {
    const kept = !saved.has(card.id);
    if (kept) saved.add(card.id); else saved.delete(card.id);
    const ok = write('saved', JSON.stringify([...saved]));
    updateSaves();
    if (scope === 'saved') render(false);
    const toast = $('message');
    ($('project').open ? $('project') : document.body).append(toast);
    toast.textContent = !ok ? 'האחסון חסום. השינוי יישמר עד לרענון.' :
      kept ? 'נוסף לשמורים' : 'הוסר מהשמורים';
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.textContent = ''; }, 1600);
  }
  cards.forEach(c => c.querySelector('.save').onclick = () => toggle(c));
  $('project').querySelector('.save').onclick = () => toggle(current);
  window.addEventListener('storage', e => {
    if (e.key !== 'ori-saved' && e.key !== null) return;
    saved = getSaved();
    updateSaves();
    render(false);
  });

  function details(card) {
    current = card;
    const content = card.querySelector('.full').cloneNode(true);
    content.className = 'description';
    content.querySelector('h2').id = 'detail-title';
    const media = card.querySelector('.art')?.cloneNode(true);
    if (media && card.dataset.shot) {
      const img = new Image();
      img.alt = 'צילום מסך של ' + name(card);
      img.onload = () => {
        media.className = 'screenshot';
        media.removeAttribute('aria-hidden');
        media.replaceChildren(img);
      };
      img.src = card.dataset.shot;
    }
    $('detail').replaceChildren(content);
    if (media) $('detail').prepend(media);
    $('project').querySelector('.copy span').textContent = 'העתקת קישור';
    updateSaves();
    document.title = name(card) + ' · ' + title;
  }
  $('project').querySelector('.copy').onclick = async function () {
    const url = new URL(location.href);
    url.search = '';
    try {
      await navigator.clipboard.writeText(url.href);
      this.querySelector('span').textContent = 'הקישור הועתק';
    } catch { window.prompt('קישור לפרויקט', url.href); }
  };

  // The hash represents an open dialog, including links from the chart and the index.
  function route() {
    let hash;
    try { hash = decodeURIComponent(location.hash.slice(1)); } catch { hash = ''; }
    const card = byId.get(hash);
    const panel = card ? $('project') : $(dialogs.get(hash));
    const open = document.querySelector('dialog[open]');
    if (open && open !== panel) open.close();
    $('message').textContent = '';
    document.title = title;
    if (card) details(card); else current = null;
    if (panel) {
      if (!panel.open) panel.showModal();
      panel.scrollTop = 0;
      panel.dispatchEvent(new Event('opened'));
    } else if (['saved','try','ai'].includes(hash) || categories.some(b => hash && hash === b.dataset.category)) {
      reset(hash.startsWith('cat-') ? '' : hash, hash.startsWith('cat-') ? hash : '');
      $('catalog').scrollIntoView();
    }
  }
  function openHash(hash) {
    history.pushState({panel: true}, '', '#' + encodeURIComponent(hash));
    route();
  }
  function closePanel() {
    if (history.state?.panel) history.back();
    else {
      history.replaceState(null, '', location.pathname + location.search);
      route();
    }
  }
  document.querySelectorAll('dialog').forEach(panel => {
    panel.addEventListener('cancel', e => { e.preventDefault(); closePanel(); });
    panel.querySelector('.close').onclick = closePanel;
    panel.addEventListener('click', e => {
      if (e.target !== panel) return;
      const r = panel.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) closePanel();
    });
  });
  document.addEventListener('click', e => {
    const a = e.target.closest('a[href^="#"]');
    if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.defaultPrevented) return;
    const hash = a.getAttribute('href').slice(1);
    if (dialogs.has(hash) || byId.has(hash)) {
      e.preventDefault();
      openHash(hash);
    } else if (a.id === 'home' || ['saved','try','ai'].includes(hash) || hash.startsWith('cat-')) {
      e.preventDefault();
      const modal = document.querySelector('dialog[open]');
      if (modal) modal.close();
      document.title = title;
      reset(['saved','try','ai'].includes(hash) ? hash : '', hash.startsWith('cat-') ? hash : '');
      if (modal || !a.closest('.mast')) $('catalog').scrollIntoView();
      else window.scrollTo(0, 0);
    }
  });
  document.addEventListener('keydown', e => {
    if (e.key === '/' && !e.ctrlKey && !e.metaKey && !e.altKey &&
        document.activeElement !== query && !document.querySelector('dialog[open]')) {
      e.preventDefault(); query.focus(); query.select();
    }
  });
  window.addEventListener('popstate', () => { restore(); route(); });
  window.addEventListener('scroll', () => { $('quick').hidden = scrollY < 720; }, {passive:true});
  window.vcStats.then(data => {
    if (!data?.daily?.dates?.length) $('stats-status').textContent = 'נתוני הצפייה אינם זמינים כעת.';
    if (data?.apps) {
      views = data.apps;
      order.querySelector('[value=popular]').disabled = false;
      if (new URLSearchParams(location.search).get('sort') === 'popular') {
        order.value = 'popular';
        render(false);
      }
    }
  });
  updateSaves();
  restore();
  // Initialize after the slideshow and analytics scripts have bound their controls.
  document.addEventListener('DOMContentLoaded', route);
})();
