/* The original station photograph remains untouched. The second exposure
   only occupies the photographed mirror; none of its pixels are exported. */
const room = document.querySelector('[data-mirror]');
if (room) {
  const switcher = room.querySelector('.mirror-stops');
  const buttons = [...switcher.querySelectorAll('button[data-scene]')];
  const stamps = [...room.querySelectorAll('[data-entry]')];
  const next = room.querySelector('.mirror-next');
  const pane = room.querySelector('.mirror-pane');
  const hint = room.querySelector('[data-imprint]');
  const originals = hint.textContent;
  let current = 0, request = 0;
  const loaded = new Map();
  const effects = matchMedia('(prefers-reduced-motion: reduce)');
  function stamp(index) {
    const item = buttons[index];
    return item.dataset.image || '';
  }
  function frame(url) {
    if (loaded.has(url)) return loaded.get(url);
    const image = new Image();
    image.decoding = 'async';
    image.className = 'mirror-inset';
    image.alt = '';
    const ready = new Promise((resolve, reject) => {
      image.onload = () => resolve(image);
      image.onerror = reject;
      image.src = url;
    });
    loaded.set(url, ready);
    return ready;
  }
  async function choose(index) {
    const token = ++request;
    current = (index + buttons.length) % buttons.length;
    const page = buttons[current];
    const target = page.dataset.scene;
    next.setAttribute('aria-label', '镜中换一页：' + buttons[(current+1)%buttons.length].textContent);
    buttons.forEach((b,i) => b.setAttribute('aria-pressed', String(i === current)));
    stamps.forEach(s => { s.hidden = s.dataset.entry !== target; });
    room.dataset.page = target;
    const url = stamp(current);
    if (!url) {
      pane.replaceChildren();
      hint.textContent = originals;
      return;
    }
    const note = target === 'reel' ? '伊豆热川 · 镜中为重建的海边道口' : '伊豆热川 · 镜中叠印：' + page.textContent;
    hint.textContent = note;
    try {
      const image = await frame(url);
      if (token !== request) return;
      pane.replaceChildren(image);
      if (!effects.matches && image.animate) {
        image.animate([{opacity:0, transform:'translateY(2.5%) scale(1.015)'}, {opacity:1, transform:'none'}],
          {duration:410, easing:'cubic-bezier(.18,.68,.21,1)'});
      }
    } catch {
      if (token !== request) return;
      pane.replaceChildren();
      hint.textContent = '镜中暂时留在热川，原文仍可打开。';
      loaded.delete(url);
    }
  }
  buttons.forEach((el,i) => el.addEventListener('click', () => choose(i)));
  switcher.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const step = {ArrowLeft:-1, ArrowRight:1}[event.key];
    if (!step) return;
    event.preventDefault();
    const pos = buttons.indexOf(event.target);
    choose((pos < 0 ? current : pos) + step);
    buttons[current].focus();
  });
  next.addEventListener('click', () => choose(current + 1));
  switcher.hidden = false;
  next.hidden = false;
  hint.hidden = false;
  choose(0);
}
