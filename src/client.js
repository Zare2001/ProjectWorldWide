/* Page behaviour. One clock (GSAP), one ease, one driver: the round the gauge is on. */
window.__pww = true;
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const html = document.documentElement;
/* a page that reloaded itself for a new round arrives in place, without the entrance */
const STILL = RM || html.classList.contains('quiet');
const put = (el, text) => { if (el && el.textContent !== text) el.textContent = text; };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
gsap.defaults({ ease: 'expo.out', duration: 0.5, overwrite: 'auto' });

/* ---------- page change: the gauge line sweeps the page away, left to right ---------- */
const curtain = $('.curtain'), curtainTag = $('.curtain .tag');
const VT = 'onpagereveal' in window;
const arriving = html.classList.contains('arriving') || html.classList.contains('swept');
/* the header stays put: only what is under it is swept, so the shell never leaves the screen */
const under = () => { curtain.style.top = `${Math.max(0, Math.round($('.top').getBoundingClientRect().bottom))}px`; };
if (html.classList.contains('arriving')) under();
if (html.classList.contains('arriving')) {
  gsap.fromTo(curtain, { xPercent: 0, visibility: 'visible' }, {
    xPercent: 100.5, duration: 0.7, delay: 0.05,
    onComplete() { html.classList.remove('arriving'); gsap.set(curtain, { visibility: 'hidden' }); },
  });
}
document.addEventListener('click', (e) => {
  const a = e.target.closest('a[href]');
  if (!a || e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || a.target) return;
  const u = new URL(a.href);
  if (u.origin !== location.origin || u.pathname === location.pathname || RM) return;
  try { sessionStorage.setItem('pww-arrive', '1'); } catch (err) { /* private mode: arrive without the sweep */ }
  if (VT) return;   /* the browser wipes the next document in; see @view-transition in the stylesheet */
  e.preventDefault();
  const to = $$('.nav a').find((l) => new URL(l.href).pathname === u.pathname);
  curtainTag.textContent = to ? to.textContent : '';
  under();
  /* the bar the link sits in moves its mark at once; the other bar is left as it is */
  const bar = a.closest('.nav');
  if (bar) for (const l of $$('a', bar)) { if (l === a) l.setAttribute('aria-current', 'page'); else l.removeAttribute('aria-current'); }
  gsap.fromTo(curtain, { xPercent: -100.5, visibility: 'visible' }, { xPercent: 0, duration: 0.5, onComplete() { location.href = a.href; } });
});
addEventListener('pageshow', (e) => {
  if (!e.persisted) return;
  html.classList.remove('arriving'); gsap.set(curtain, { visibility: 'hidden', xPercent: -100.5 });
  try { sessionStorage.removeItem('pww-arrive'); } catch (err) { /* nothing to clear */ }
});

/* ---------- rules and bars draw downstream as they come into view ---------- */
const draws = $$('.rule, .wbar, .bed'), strips = $$('.strip svg');
if (STILL) { /* everything is already in place */ } else if ('IntersectionObserver' in window) {
  const seen = new IntersectionObserver((entries) => {
    const now = entries.filter((x) => x.isIntersecting).map((x) => x.target);
    if (!now.length) return;
    now.forEach((el) => seen.unobserve(el));
    const d = arriving ? 0.3 : 0.05, lines = now.filter((el) => !strips.includes(el)), rivers = now.filter((el) => strips.includes(el));
    if (lines.length) gsap.to(lines, { scaleX: 1, duration: 0.5, stagger: 0.02, delay: d, transformOrigin: 'left center' });
    /* each run's small river flows in from its source, like the large one */
    if (rivers.length) gsap.fromTo(rivers, { clipPath: 'inset(0% 100% 0% 0%)' }, { clipPath: 'inset(0% 0% 0% 0%)', duration: 0.6, stagger: 0.03, delay: d, onComplete() { rivers.forEach((el) => { el.style.clipPath = 'none'; }); } });
  }, { rootMargin: '0px 0px -6% 0px' });
  [...draws, ...strips].forEach((el) => seen.observe(el));
} else { gsap.set(draws, { scaleX: 1 }); gsap.set(strips, { clipPath: 'none' }); }

/* ---------- the driver: every reading follows the gauge ---------- */
let busy = () => false;
const fig = $('.fig');
if (fig && window.RUN) {
  const R = window.RUN, rd = reader(R), focus = fig.dataset.site || fig.dataset.view || null;
  const gauge = $('.gauge', fig), river = $('.river svg', fig);
  const latest = $('[data-latest]'), earlier = $('[data-step="-1"]'), later = $('[data-step="1"]');
  const slot = {
    tag: $('[data-r=tag]'), stamp: $('[data-r=stamp]'), sentence: $('[data-r=sentence]'), lede: $('[data-r=lede]'),
    readings: Object.fromEntries($$('[data-k]').map((el) => [el.dataset.k, { v: $('.v', el), u: $('.u', el) }])),
    rows: $$('.row[data-site]').map((el) => ({ el, id: el.dataset.site, label: $('[data-r=label]', el), value: $('[data-r=value]', el), unit: $('[data-r=unit]', el) })),
  };
  const clamp = (i) => Math.max(0, Math.min(rd.last, Math.round(i)));
  const state = { i: rd.last, shown: rd.last, key: `r${rd.last}`, gap: null, f: rd.frac(rd.last) };
  let width = fig.clientWidth;
  gsap.set(gauge, { left: 0, x: state.f * width });

  function place(f) { state.f = f; gsap.set(gauge, { x: f * width }); gauge.classList.toggle('flip', f < 0.5); }
  function render(v) {
    put(slot.tag, v.tag); put(slot.stamp, v.stamp);
    put(slot.sentence, v.sentence); put(slot.lede, v.lede);
    for (const r of v.readings) {
      const s = slot.readings[r.key]; if (!s) continue;
      s.u.classList.toggle('vh', !!r.quiet);
      if (r.why) { if (!s.v.classList.contains('none')) { s.v.classList.add('none'); s.v.innerHTML = DASH; } put(s.u, r.why); }
      else { s.v.classList.remove('none'); put(s.v, r.value); put(s.u, r.unit); }
    }
    for (const row of slot.rows) {
      const x = v.rows[row.id];
      if (row.el.dataset.state !== x.state) row.el.dataset.state = x.state;
      put(row.label, x.label); put(row.value, x.value); put(row.unit, x.unit);
    }
    fig.setAttribute('aria-valuenow', state.shown + 1); fig.setAttribute('aria-valuetext', v.tag);
    latest.hidden = state.key === `r${rd.last}`;
    slot.stamp.classList.toggle('past', !latest.hidden);
    earlier.disabled = state.shown === 0 && !state.gap; later.disabled = state.shown === rd.last && !state.gap;
  }
  function showRound(i) {
    i = clamp(i); state.gap = null; place(rd.frac(i));
    if (state.key === `r${i}`) return;
    state.key = `r${i}`; state.shown = i; render(rd.view(i, focus));
  }
  /* inside a stretch without rounds the page says so, and borrows nothing from the rounds beside it */
  function showGap(g, f) {
    state.i = g.a; state.shown = g.a; state.gap = g; place(f);
    const v = rd.gapView(g, f, focus);
    if (state.key === `g${g.a}`) { put(slot.tag, v.tag); return; }
    state.key = `g${g.a}`; render(v);
  }
  function go(i) { gsap.killTweensOf(state); state.i = clamp(i); showRound(state.i); }
  function home() {
    gsap.killTweensOf(state);
    if (RM || state.key === `r${rd.last}`) { go(rd.last); return; }
    gsap.to(state, { i: rd.last, duration: 0.6, onUpdate: () => showRound(state.i), onComplete: () => go(rd.last) });
  }
  function point(e) {
    const b = fig.getBoundingClientRect(), f = Math.max(0, Math.min(1, (e.clientX - b.left) / b.width)), g = rd.gapAt(f);
    gsap.killTweensOf(state);
    if (g) showGap(g, f); else { state.i = rd.nearest(f); showRound(state.i); }
  }

  /* Only a pointer that really moved scrubs. Scrolling the page under a resting pointer does not. */
  /* A click holds the round, so the rows further down can be read for it. */
  let held = false, scrubbing = false, pinned = false, ready = STILL, lx = -1, ly = -1;
  busy = () => held || scrubbing || pinned || state.key !== `r${rd.last}`;
  addEventListener('pointermove', (e) => {
    const moved = e.movementX !== 0 || e.movementY !== 0 || (lx !== -1 && (e.clientX !== lx || e.clientY !== ly));
    lx = e.clientX; ly = e.clientY;
    if (!moved || !ready) return;
    if (e.pointerType === 'mouse' ? fig.contains(e.target) : held) { scrubbing = e.pointerType === 'mouse'; point(e); }
    else if (scrubbing && e.pointerType === 'mouse') { scrubbing = false; if (!pinned) home(); }
  }, { passive: true });
  html.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse' && scrubbing) { scrubbing = false; if (!pinned) home(); } });
  fig.addEventListener('pointerdown', (e) => { if (e.pointerType !== 'mouse') { held = true; fig.setPointerCapture(e.pointerId); } else pinned = true; point(e); });
  fig.addEventListener('pointerup', () => { held = false; });
  fig.addEventListener('pointercancel', () => { held = false; });
  const step = (d) => go(state.gap ? (d < 0 ? state.gap.a : state.gap.a + 1) : state.shown + d);
  fig.addEventListener('keydown', (e) => {
    const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10 }[e.key];
    if (d) step(d); else if (e.key === 'Home') go(0); else if (e.key === 'End') go(rd.last); else if (e.key === 'Escape') { pinned = false; home(); } else return;
    e.preventDefault();
  });
  earlier.addEventListener('click', () => step(-1));
  later.addEventListener('click', () => step(1));
  latest.addEventListener('click', () => { pinned = false; home(); fig.focus({ preventScroll: true }); });
  new ResizeObserver(() => { width = fig.clientWidth; place(state.f); }).observe(fig);

  /* intro: the river flows in from its source and the gauge rides the front */
  if (STILL) place(state.f); else if (html.classList.contains('swept')) {
    /* arriving behind the gauge sweep: the river is already whole, so the wipe uncovers the finished figure */
    gsap.set(river, { clipPath: 'none' }); gsap.set(gauge, { visibility: 'visible' }); place(state.f); ready = true;
  } else {
    const d = arriving ? 0.3 : 0.05, f = state.f;
    gsap.set(gauge, { visibility: 'visible', x: 0 });
    gsap.fromTo(river, { clipPath: 'inset(0% 100% 0% 0%)' }, { clipPath: 'inset(0% 0% 0% 0%)', duration: 0.7, delay: d, onComplete() { gsap.set(river, { clipPath: 'none' }); } });
    gsap.to(gauge, { x: f * width, duration: 0.7, delay: d, onComplete() { ready = true; place(state.f); } });
  }

  /* idle: a current runs through every stream that is live at the latest round */
  if (!RM) {
    const flows = $$('.cur', fig).map((p) => gsap.to(p, { strokeDashoffset: -16, duration: 1.15 / (+p.dataset.speed || 1), ease: 'none', repeat: -1, paused: true }));
    new IntersectionObserver(([x]) => flows.forEach((t) => (x.isIntersecting ? t.play() : t.pause()))).observe(fig);
  }
}

/* ---------- the feed: ages keep counting, and a page moves on when its run gets a new round ---------- */
const meta = document.body.dataset, feedEls = $$('[data-feed]'), agoEl = $('[data-ago]');
let feed = null, due = false;
function ages() {
  const t = Date.now() / 1000;
  if (feed) {
    const age = t - (feed.read_at || 0), bad = !feed.read_at || age > 240;
    for (const el of feedEls) el.classList.toggle('late', bad);
    for (const el of feedEls) put(el, !feed.read_at ? 'W&B not read yet.' : bad ? `W&B not read for ${dur(age)}.` : `W&B read ${dur(age)} ago.`);
    /* a live page that can no longer be refreshed dims what it shows */
    html.classList.toggle('feed-stale', bad && meta.live === '1');
  }
  if (agoEl && meta.live === '1') {
    const a = t - +meta.last, late = a > 2.5 * +meta.med;
    const lost = html.classList.contains('feed-stale');
    put(agoEl, lost ? `Feed stopped: W&B not read for ${dur(t - (feed.read_at || 0))}, so this page may be behind.`
      : late ? `No round for ${dur(a)}. Rounds came about every ${dur(+meta.med)}.` : `Last round ${dur(a)} ago.`);
  }
}
function check() {
  Promise.all(['/feed.json', '/build.json'].map((u) => fetch(u, { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null)))).then(([f, b]) => {
    if (f) feed = f;
    if (b) due = meta.kind === 'run' ? b.runs[meta.run] !== meta.build || (meta.home === '1' && b.current !== meta.current) : meta.kind === 'runs' ? b.list !== meta.build : false;
  }).catch(() => { /* offline: the ages keep counting, so the page still says how old it is */ }).then(() => {
    ages();
    if (!due || document.hidden || busy()) return;   /* never under a reader who is holding an older round */
    try { sessionStorage.setItem('pww-quiet', '1'); } catch (err) { /* reloads with the entrance instead */ }
    location.reload();
  });
}
if (feedEls.length) {
  const loop = () => { check(); gsap.delayedCall(20, loop); };
  loop();
  document.addEventListener('visibilitychange', () => { if (!document.hidden) check(); });
}
