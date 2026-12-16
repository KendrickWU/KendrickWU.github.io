/* Two contact prints, one opt-in take. No audio, animation loop, imported
   module, or model download until a visitor deliberately uses the controls.
   Both angles share the original CSS-pixel lens, its geometry and its time. */
const root = document.querySelector('[data-duet]');
if (root) {
  const play = root.querySelector('[data-play]');
  const match = root.querySelector('[data-match]');
  const scrub = root.querySelector('[data-seek]');
  const status = root.querySelector('[data-status]');
  const prints = [...root.querySelectorAll('.duet-frame img')];
  const copies = [...root.querySelectorAll('[data-view]')];
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  let moment = 2.25 + 11.94 / 10.91, end = 8.3, time = moment;
  let lens, screen, request, timer, run, last, paint, task = 0;
  let phase = 'still', playing = false, lastNotes = '', elapsed = 0, captured = false;
  function note(text) { if (text !== lastNotes) { status.textContent = text; lastNotes = text; } }
  function locate(t) {
    return Math.abs(t - moment) < .0167 ? '车窗相对' :
      t < 1.55 ? '列车还没到' : t < 3.2 ? '车头经过' :
      t < 4.8 ? '车厢经过' : t < 6.65 ? '车尾驶过' : '列车已经驶远';
  }
  function progress() {
    scrub.value = String(Math.round(time * 1000));
    scrub.setAttribute('aria-valuetext',locate(time) + '，' + time.toFixed(2) + ' 秒');
    scrub.style.setProperty('--at',(time / end * 100) + '%');
  }
  function stop() {
    playing = false;
    if (run) cancelAnimationFrame(run);
    run = 0;
    last = 0;
  }
  function drop() {
    ++task;
    stop();
    if (timer) clearTimeout(timer);
    timer = 0;
    request?.abort();
    request = null;
    if (paint) cancelAnimationFrame(paint);
    paint = 0;
    if (lens) { lens.dispose(); lens = null; }
    screen?.remove();screen = null;
    copies.forEach(c => { c.hidden = true; c.width = c.height = 1; });
    root.removeAttribute('aria-busy');
  }
  function zoom(value) {
    const p = Math.max(0, Math.min(100, value));
    const n = 1 + p / 125;
    prints.forEach(image => image.style.transform = 'scale(' + n + ')');
    scrub.value = String(p);
    scrub.setAttribute('aria-valuetext', Math.round(n * 100) + '%');
    scrub.style.setProperty('--at',p + '%');
    play.textContent = p >= 50 ? '看全景' : '看近一点';
  }
  function still() {
    phase = 'print';
    drop();
    root.dataset.mode = 'print';
    scrub.max = '100';
    scrub.setAttribute('aria-label', '同时放大两张定格画面');
    match.textContent = '复位';
    zoom(0);
    note('这里用同一刻的两张定格，拖动可放大。');
  }
  function render() {
    if (phase !== 'live' || !lens) return;
    if (!screen.clientWidth || !screen.clientHeight) return;
    try {
      for (const c of copies) {
        lens.render(time, c.dataset.view, 0, time, reduce.matches, playing);
        const ctx = c.getContext('2d', { alpha:false });
        if (!ctx) throw new Error('No drawing surface');
        if (c.width !== screen.width || c.height !== screen.height) {
          c.width = screen.width;
          c.height = screen.height;
        }
        // Copy during this task, before the non-preserved GPU buffer clears.
        ctx.drawImage(screen, 0, 0);
      }
      copies.forEach(c => { c.hidden = false; });
      root.dataset.instant = time.toFixed(5);
      progress();
    } catch { still(); }
  }
  function deferRender() {
    if (!paint) paint = requestAnimationFrame(() => { paint = 0; render(); });
  }
  function afterStop() {
    if (phase !== 'live') return;
    play.textContent = time >= end - .005 ? '重播' : '继续';
    note(locate(time) + '　' + time.toFixed(2) + ' s');
  }
  // At a real crossing the sightline lasts just a third of a second.
  // Retiming the shared clock, not the cameras, holds the two views together.
  // The slider and accessible seconds always show physical scene time.
  function clock(t) {
    return .445 * t + 2.35 * (1 + Math.tanh((t - moment) / .147));
  }
  function exposure(s) {
    let low = 0, high = end;
    for (let pass = 0; pass < 20; ++pass) {
      const mid = (low + high) / 2;
      if (clock(mid) < s) low = mid;
      else high = mid;
    }
    return (low + high) / 2;
  }
  function step(now) {
    run = 0;
    if (!playing || document.hidden || phase !== 'live') return;
    if (last && now - last < 1000 / 30 - 1.7) {
      run = requestAnimationFrame(step);
      return;
    }
    if (last) elapsed += Math.min(.15, (now - last) / 1000);
    last = now;
    // As the train leaves, keep the two contact prints instead of a view of
    // an empty wall. The replay button starts a new take, never an auto-loop.
    if (elapsed >= clock(end)) {
      stop();
      captured = true;
      time = moment;
      play.textContent = '重播';
      note('车开走了，留下这两张。');
    } else time = exposure(elapsed);
    render();
    if (playing) run = requestAnimationFrame(step);
  }
  function start(restart) {
    if (phase !== 'live') return;
    stop();
    if (captured || restart || time >= end - .005) time = .69;
    captured = false;
    elapsed = clock(time);
    playing = true;
    play.textContent = '停在这里';
    note('到道口时，慢放。');
    run = requestAnimationFrame(step);
  }
  function move(t) {
    stop();
    captured = false;
    time = Math.max(0, Math.min(end, t));
    deferRender();
    progress();
    afterStop();
  }
  async function prepare(kind) {
    if (phase !== 'still') return;
    if (navigator.connection?.saveData || !window.WebGL2RenderingContext || !window.AbortController) {
      still();
      if (kind === 'play') zoom(75);
      return;
    }
    phase = 'loading';
    const id = ++task;
    const controller = request = new AbortController();
    root.setAttribute('aria-busy', 'true');
    play.textContent = '取消';
    note('正在装入这班车…');
    timer = setTimeout(() => { if (task === id) still(); }, 14500);
    try {
      const module = await import(root.dataset.lens);
      if (id !== task) return;
      moment = module.CATCH;
      end = module.END;
      scrub.max = String(Math.round(end * 1000));
      screen = document.createElement('canvas');
      screen.className = 'duet-buffer';
      screen.setAttribute('aria-hidden','true');
      copies[0].before(screen);
      const camera = await module.Lens.open(screen, controller.signal, () => {
        if (task === id) still();
      });
      if (id !== task) {camera.dispose(); return;}
      lens = camera;
      clearTimeout(timer); timer = 0;
      root.removeAttribute('aria-busy');
      root.dataset.mode = phase = 'live';
      if (kind === 'play' && !document.hidden) start(true);
      else move(time);
    } catch { if (task === id) still(); }
  }
  function reset() {
    drop();
    phase = 'still';root.dataset.mode = phase;
    time = moment;
    captured = false;
    delete root.dataset.instant;
    scrub.max = String(Math.round(end * 1000));
    scrub.setAttribute('aria-label','同时移动两边的画面');
    prints.forEach(p => { p.style.transform = ''; });
    play.textContent = '等车经过';
    match.textContent = '相遇';
    note('同一班车，两边同时看。');
    progress();
  }
  function suspend() {
    if (phase === 'loading') reset();
    else if (playing) {stop(); afterStop();}
  }
  play.addEventListener('click', () => {
    if (phase === 'print') { zoom(Number(scrub.value) >= 50 ? 0 : 75); return; }
    if (phase === 'loading') { reset(); return; }
    if (phase === 'still') { prepare('play'); return; }
    if (playing) { stop(); afterStop(); }
    else start(false);
  });
  scrub.addEventListener('input', () => {
    if (phase === 'print') { zoom(Number(scrub.value)); return; }
    time = Number(scrub.value) / 1000;
    if (phase === 'still') prepare('seek');
    else if (phase === 'live') move(time);
  });
  scrub.addEventListener('keydown', e => {
    if (phase === 'print' || e.altKey || e.metaKey || e.ctrlKey) return;
    const direction = {ArrowLeft:-1,ArrowDown:-1,ArrowRight:1,ArrowUp:1}[e.key];
    if (direction) {
      e.preventDefault();
      scrub.value = String(Math.round(time * 1000) + direction * (e.shiftKey ? 500 : 67));
      scrub.dispatchEvent(new Event('input'));
    }
  });
  match.addEventListener('click', () => {
    if (phase === 'print') { zoom(0); return; }
    if (phase === 'loading') { reset(); return; }
    if (phase === 'still') { note('这两帧，正是车窗相对的一刻。'); return; }
    move(moment);
  });
  if (window.ResizeObserver) new ResizeObserver(deferRender).observe(copies[0].parentElement);
  if (window.IntersectionObserver) new IntersectionObserver(entries => {
    if (!entries[0].isIntersecting) suspend();
  }).observe(root);
  document.addEventListener('visibilitychange', () => {if (document.hidden) suspend();});
  addEventListener('pagehide', reset);
  reduce.addEventListener?.('change', () => { if (reduce.matches) suspend(); });
  root.querySelector('.duet-track').hidden = false;
  progress();
}
