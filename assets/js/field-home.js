/* The profile, all work and all links are server rendered. Enhancement is optional. */
const sheet = document.querySelector('.field-home');
if (sheet) {
  const index = sheet.querySelector('[data-sections]');
  const entries = Array.from(sheet.querySelectorAll('.field-text > h2[id]'));
  if (index && entries.length) {
    const links = entries.map(heading => {
      const anchor = document.createElement('a');
      anchor.href = '#' + encodeURIComponent(heading.id);
      anchor.textContent = heading.textContent.trim();
      index.append(anchor);
      return anchor;
    });
    sheet.querySelector('.field-sections').hidden = false;
    sheet.querySelector('.field-pages').classList.add('is-indexed');
    let selected = -1, pending = false;
    function follow() {
      let k = -1;
      const line = Math.min(window.innerHeight * .32, 240);
      for (let j = 0; j < entries.length; j++) {
        if (entries[j].getBoundingClientRect().top <= line) k = j;
      }
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 3) k = entries.length - 1;
      if (selected !== k) {
        links[selected]?.removeAttribute('aria-current');
        links[k]?.setAttribute('aria-current', 'location');
        selected = k;
      }
      pending = false;
    }
    function request() { if (!pending) { pending = true; requestAnimationFrame(follow); } }
    addEventListener('scroll', request, {passive:true});
    addEventListener('resize', request);
    follow();
  }

  const figure = sheet.querySelector('[data-print]');
  if (figure) {
    const reverse = figure.querySelector('[data-reverse]');
    const flip = figure.querySelector('[data-turn]');
    const place = figure.querySelector('[data-place]');
    const print = reverse.querySelector('img');
    const original = place.textContent;
    const portrait = figure.querySelector('img[itemprop="image"]');
    flip.hidden = false;
    const restore = () => {
      reverse.hidden = true;
      portrait.removeAttribute('aria-hidden');
      place.textContent = original;
      flip.setAttribute('aria-pressed', 'false');
      flip.textContent = 'Turn over';
    };
    print.addEventListener('error', () => { restore(); flip.hidden = true; }, {once:true});
    flip.addEventListener('click', () => {
      if (!reverse.hidden) { restore(); return; }
      if (!print.hasAttribute('src')) print.src = print.dataset.src;
      reverse.hidden = false;
      portrait.setAttribute('aria-hidden','true');
      place.textContent = 'Izu-Atagawa';
      flip.setAttribute('aria-pressed', 'true');
      flip.textContent = 'Turn back';
    });
  }
}
