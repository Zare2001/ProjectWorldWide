(function(){'use strict';
/* Shared by the build (Node) and the page (browser). Every sentence and reading on a page is
   produced here, so the HTML the server sends and what the gauge writes later always agree. */

const SITES = [
  { id: 'lumi', name: 'LUMI' },
  { id: 'snellius', name: 'Snellius' },
  { id: 'frontier', name: 'Frontier' },
];
const siteName = (id) => SITES.find((s) => s.id === id).name;

/** The mark for a value the source does not hold. The reason always follows it as text. */
const DASH = '<span class="dash" aria-hidden="true"></span><span class="vh">No value.</span>';

const grp = (v) => Math.round(v).toLocaleString('en-US');

function dur(s) {
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.round((s % 3600) / 60);
  if (d) return h ? `${d} d ${h} h` : `${d} d`;
  if (h) return m ? `${h} h ${m} min` : `${h} h`;
  if (m) return `${m} min`;
  return `${s} s`;
}

const fmtDay = new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Amsterdam', day: 'numeric', month: 'short' });
const fmtTime = new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Amsterdam', hour: '2-digit', minute: '2-digit', hour12: false });
const day = (ts) => fmtDay.format(ts * 1000);
const time = (ts) => fmtTime.format(ts * 1000);
const when = (ts) => `${day(ts)}, ${time(ts)}`;
const year = (ts) => new Date(ts * 1000).getUTCFullYear();

const list = (names) => (names.length < 2 ? names[0] : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`);

/** Everything the pages say about round i of run R. */
function reader(R) {
  const last = R.n - 1;
  const present = (id, i) => R.tok[id][i] != null;
  const members = (i) => SITES.filter((s) => present(s.id, i)).map((s) => s.id);
  const lastSeen = (id, i) => { for (let k = i; k >= 0; k--) if (present(id, k)) return k; return -1; };
  const rounds = (id, i) => { let c = 0; for (let k = 0; k <= i; k++) if (present(id, k)) c++; return c; };
  const mtok = (v) => `${(v / 1e6).toFixed(2)}`;

  /** Headline of the overview. */
  function sentence(i) {
    const m = members(i).map(siteName), now = i === last;
    if (m.length === 1) return `${m[0]} ${now ? 'is' : 'was'} training alone.`;
    return `${list(m)} ${now ? 'are' : 'were'} training together.`;
  }

  /** Line under the status: which round the page is reading. */
  function stamp(i) {
    return i === last
      ? `Latest round, ${i + 1} of ${R.n}. ${day(R.ts[i])} ${year(R.ts[i])}, ${time(R.ts[i])} CEST.`
      : `Round ${i + 1} of ${R.n}. ${day(R.ts[i])} ${year(R.ts[i])}, ${time(R.ts[i])} CEST.`;
  }
  const tag = (i) => `Round ${i + 1} · ${when(R.ts[i])}`;

  /** One site at round i: state is federated, solo or absent. */
  function site(id, i) {
    const now = i === last;
    if (present(id, i)) {
      const others = members(i).filter((x) => x !== id).map(siteName);
      return {
        state: others.length ? 'federated' : 'solo',
        label: others.length ? `Training with ${list(others)}` : 'Training alone',
        value: mtok(R.tok[id][i]), unit: 'M tok this round',
        line: others.length
          ? `${now ? 'Training' : 'Was training'} with ${list(others)}.`
          : `${now ? 'Training' : 'Was training'} alone.`,
      };
    }
    const k = lastSeen(id, i);
    if (k < 0) return { state: 'absent', label: 'Not joined yet', value: '', unit: 'No round from this site so far', line: 'Had not joined yet.' };
    const gone = dur(R.ts[i] - R.ts[k]);
    return {
      state: 'absent', label: `Absent since round ${k + 1}`, value: '', unit: `Last round ${gone} earlier`,
      line: `${now ? 'Absent.' : 'Was absent.'} Its last round was ${k + 1}, ${gone} earlier.`,
    };
  }

  /** The four readings of the overview. `why` replaces a value the source does not hold. */
  function readings(i) {
    return [
      { key: 'loss', label: 'Train loss', value: R.loss[i].toFixed(3), unit: 'nat' },
      R.evl[i] == null
        ? { key: 'eval', label: 'Eval loss', value: '', why: 'Not evaluated' }
        : { key: 'eval', label: 'Eval loss', value: R.evl[i].toFixed(3), unit: 'nat' },
      { key: 'tput', label: 'Combined throughput', value: grp(R.tput[i]), unit: 'tok/s' },
      { key: 'cum', label: 'Tokens trained', value: (R.cum[i] / 1e9).toFixed(2), unit: 'B tok' },
    ];
  }

  /** The three readings of a site page. */
  function siteReadings(id, i) {
    const p = present(id, i);
    return [
      p ? { key: 'tok', label: 'Tokens this round', value: mtok(R.tok[id][i]), unit: 'M tok' }
        : { key: 'tok', label: 'Tokens this round', value: '', why: 'Absent' },
      p && R.drift[id][i] != null
        ? { key: 'drift', label: 'Drift ratio', value: (R.drift[id][i] * 100).toFixed(4), unit: '%' }
        : { key: 'drift', label: 'Drift ratio', value: '', why: 'Absent' },
      { key: 'rounds', label: 'Rounds taken part in', value: String(rounds(id, i)), unit: `of ${i + 1}` },
    ];
  }

  /** Round whose time is nearest to fraction f of the axis. */
  function nearest(f) {
    const t = R.t0 + f * (R.t1 - R.t0);
    let best = 0, d = Infinity;
    for (let i = 0; i < R.n; i++) { const e = Math.abs(R.ts[i] - t); if (e < d) { d = e; best = i; } }
    return best;
  }
  const frac = (i) => (R.ts[i] - R.t0) / (R.t1 - R.t0);

  /** The stretch without rounds that fraction f of the axis falls in, if any. */
  const gapAt = (f) => { const t = R.t0 + f * (R.t1 - R.t0); return (R.gaps || []).find((g) => t > g.t0 && t < g.t1) || null; };

  /** Everything a page says for round i. `focus` is the site of a site page. */
  function view(i, focus) {
    const v = { tag: tag(i), stamp: stamp(i), rows: {} };
    if (focus) { v.lede = site(focus, i).line; v.readings = siteReadings(focus, i); } else { v.sentence = sentence(i); v.readings = readings(i); }
    for (const s of SITES) v.rows[s.id] = site(s.id, i);
    return v;
  }
  /** The same for a moment inside a stretch without rounds: nothing is carried over from its neighbours. */
  function gapView(g, f, focus) {
    const keys = focus ? ['tok', 'drift', 'rounds'] : ['loss', 'eval', 'tput', 'cum'];
    const row = { state: 'absent', label: 'No round logged', value: '', unit: '' };
    return {
      tag: `No round · ${when(R.t0 + f * (R.t1 - R.t0))}`,
      stamp: `Between round ${g.a + 1} and round ${g.a + 2}. No round for ${dur(g.s)}.`,
      sentence: 'No round was logged.', lede: 'No round was logged.',
      readings: keys.map((key) => ({ key, why: 'No round' })), rows: Object.fromEntries(SITES.map((s) => [s.id, row])),
    };
  }

  return { last, present, members, rounds, sentence, stamp, tag, site, readings, siteReadings, nearest, frac, gapAt, view, gapView };
}

/* Page behaviour. One clock (GSAP), one ease, one driver: the round the gauge is on. */
window.__pww = true;
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const html = document.documentElement;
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
  const to = SITES.find((s) => u.pathname === `/${s.id}/`);
  curtainTag.textContent = to ? to.name : 'Overview';
  under();
  for (const l of $$('.nav a')) { if (new URL(l.href).pathname === u.pathname) l.setAttribute('aria-current', 'page'); else l.removeAttribute('aria-current'); }
  gsap.fromTo(curtain, { xPercent: -100.5, visibility: 'visible' }, { xPercent: 0, duration: 0.5, onComplete() { location.href = a.href; } });
});
addEventListener('pageshow', (e) => {
  if (!e.persisted) return;
  html.classList.remove('arriving'); gsap.set(curtain, { visibility: 'hidden', xPercent: -100.5 });
  try { sessionStorage.removeItem('pww-arrive'); } catch (err) { /* nothing to clear */ }
});

/* ---------- rules and bars draw downstream as they come into view ---------- */
const draws = $$('.rule, .bar span, .wbar, .bed');
if (RM) { /* everything is already in place */ } else if ('IntersectionObserver' in window) {
  const seen = new IntersectionObserver((entries) => {
    const now = entries.filter((x) => x.isIntersecting).map((x) => x.target);
    if (!now.length) return;
    now.forEach((el) => seen.unobserve(el));
    gsap.to(now, { scaleX: 1, duration: 0.8, stagger: 0.05, delay: arriving ? 0.3 : 0.05, transformOrigin: 'left center' });
  }, { rootMargin: '0px 0px -6% 0px' });
  draws.forEach((el) => seen.observe(el));
} else gsap.set(draws, { scaleX: 1 });

/* ---------- the driver: every reading follows the gauge ---------- */
const fig = $('.fig');
if (fig && window.RUN) {
  const R = window.RUN, rd = reader(R), focus = fig.dataset.site || null;
  const gauge = $('.gauge', fig), river = $('.river svg', fig);
  const latest = $('[data-latest]'), earlier = $('[data-step="-1"]'), later = $('[data-step="1"]');
  const slot = {
    tag: $('[data-r=tag]'), stamp: $('[data-r=stamp]'), sentence: $('[data-r=sentence]'), lede: $('[data-r=lede]'),
    readings: Object.fromEntries($$('.reading').map((el) => [el.dataset.k, { v: $('.v', el), u: $('.u', el) }])),
    rows: $$('.row[data-site]').map((el) => ({ el, id: el.dataset.site, label: $('[data-r=label]', el), value: $('[data-r=value]', el), unit: $('[data-r=unit]', el) })),
  };
  const put = (el, text) => { if (el && el.textContent !== text) el.textContent = text; };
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
  let held = false, scrubbing = false, pinned = false, ready = RM, lx = -1, ly = -1;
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
  if (RM) place(state.f); else if (html.classList.contains('swept')) {
    /* arriving behind the gauge sweep: the river is already whole, so the wipe uncovers the finished figure */
    gsap.set(river, { clipPath: 'none' }); gsap.set(gauge, { visibility: 'visible' }); place(state.f); ready = true;
  } else {
    const d = arriving ? 0.3 : 0.05, f = state.f;
    gsap.set(gauge, { visibility: 'visible', x: 0 });
    gsap.fromTo(river, { clipPath: 'inset(0% 100% 0% 0%)' }, { clipPath: 'inset(0% 0% 0% 0%)', duration: 1.1, delay: d, onComplete() { gsap.set(river, { clipPath: 'none' }); } });
    gsap.to(gauge, { x: f * width, duration: 1.1, delay: d, onComplete() { ready = true; place(state.f); } });
  }

  /* idle: a current runs through every stream that is live at the latest round */
  if (!RM) {
    const flows = $$('.cur', fig).map((p) => gsap.to(p, { strokeDashoffset: -16, duration: 1.15 / (+p.dataset.speed || 1), ease: 'none', repeat: -1, paused: true }));
    new IntersectionObserver(([x]) => flows.forEach((t) => (x.isIntersecting ? t.play() : t.pause()))).observe(fig);
  }
}

})();
