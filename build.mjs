#!/usr/bin/env node
// Builds the static site into dist/ from the runs the poller wrote into data/. Every figure and sentence
// is rendered here, so the pages are complete without JavaScript.   node build.mjs
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { siteList, reader, grp, dur, when, day, time, date, zone, hourOf, DASH, STATE } from './src/core.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const DATA = path.resolve(ROOT, process.env.PWW_DATA || 'data');
const DIST = path.resolve(ROOT, process.env.PWW_OUT || 'dist');   /* PWW_OUT=stage builds a copy to check before it is served */
const OUT = `${DIST}.next`;
const BASE = (process.env.SITE_URL || 'http://pwwgui.advisorssrcdemo.src.surf-hosted.nl:8080').replace(/\/$/, '');
const json = (f, d) => { try { return JSON.parse(fs.readFileSync(f, 'utf8')); } catch { return d; } };
const INDEX = json(path.join(DATA, 'index.json'), null);
if (!INDEX) { console.error('No data/index.json yet. Run: python3 poller/poll.py'); process.exit(1); }
const FEED = json(path.join(DATA, 'feed.json'), {});
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const f1 = (v) => +v.toFixed(2);
const sha = (s) => crypto.createHash('sha1').update(s).digest('hex').slice(0, 8);
const dot = (hue) => `<span class="dot ${hue}" aria-hidden="true"></span>`;
const glyph = '<svg class="glyph" viewBox="0 0 12 12" aria-hidden="true"><rect class="gf" width="12" height="12" fill="currentColor"/><rect x=".5" y=".5" width="11" height="11" fill="none" stroke="currentColor"/><path class="gt" d="M2.6 6.3l2.3 2.3 4.5-5" fill="none" stroke="#f3f4f0" stroke-width="1.6"/></svg>';
/** Run state as a shape: a full disc while live, a ticked box when finished, a crossed box otherwise. */
const sglyph = (state) => `<svg class="glyph" viewBox="0 0 12 12" aria-hidden="true">${state === 'running'
  ? '<circle cx="6" cy="6" r="5.5" fill="currentColor"/>'
  : `<rect x=".5" y=".5" width="11" height="11" fill="none" stroke="currentColor"/><path d="${state === 'finished' ? 'M2.6 6.3l2.3 2.3 4.5-5' : 'M3 3l6 6M9 3l-6 6'}" fill="none" stroke="currentColor" stroke-width="1.4"/>`}</svg>`;
const reading = (r) => `<div class="reading" data-k="${r.key}"><span class="rule" aria-hidden="true"></span><dt class="small">${r.label}</dt><dd><span class="v display${r.why ? ' none' : ''}">${r.why ? DASH : r.value}</span><span class="u">${r.why || r.unit}</span></dd></div>`;
const feedLine = () => `<span class="feed" data-feed>${FEED.read_at ? `W&amp;B read ${when(FEED.read_at)} ${zone(FEED.read_at)}.` : 'W&amp;B not read yet.'}</span>`;

/* ====================== one run ====================== */
function makeRun(D, raw) {
  const n = D.ts.length;
  const ts = D.ts.map(Math.round);
  const dts = ts.slice(1).map((t, i) => t - ts[i]).sort((a, b) => a - b);
  const MED = Math.max(1, dts[dts.length >> 1]);
  const BREAK = 2.5 * MED;
  const SITES = siteList(Object.keys(D.sites));
  const live = D.state === 'running';
  const pick = (k) => Object.fromEntries(SITES.map((s) => [s.id, D.sites[s.id][k]]));
  const R = {
    n, t0: ts[0] - MED, t1: ts[n - 1], ts, med: MED, live, sites: SITES,
    loss: D.loss, evl: D.evl, tput: D.tput.map((v) => (v == null ? null : Math.round(v))), cum: D.cum, step: D.step,
    tok: pick('tok'), drift: pick('drift'),
    hw: Object.fromEntries(SITES.map((s) => [s.id, { tps: D.sites[s.id].tps, mfu: D.sites[s.id].mfu, mem: D.sites[s.id].mem, watts: D.sites[s.id].watts }])),
  };
  const rd = reader(R);
  const LAST = n - 1;
  const short = D.name.replace(/^central-(aggregator-)?/, '');
  const base = `/runs/${D.id}/`;

  /* ---------- geometry (viewBox 1000 wide; heights 200 and 100) ---------- */
  const X = (t) => ((t - R.t0) / (R.t1 - R.t0)) * 1000;
  const segs = [];
  for (let i = 0, a = 0; i < n; i++) if (i === LAST || ts[i + 1] - ts[i] > BREAK) { segs.push([a, i]); a = i + 1; }
  const total = (i) => SITES.reduce((a, s) => a + (R.tok[s.id][i] || 0), 0);
  const TOP = Math.max(1, ...SITES.flatMap((s) => R.tok[s.id].map((v) => v || 0)));
  /* per run: its widest round fills the river, but one site alone never takes more than half of it, so a one-site run reads as one stream */
  const UNIT = Math.min(160 / Math.max(1, ...Array.from({ length: n }, (_, i) => total(i))), 80 / TOP);
  /** A hairline at every tenth round, so a steady stream still shows its rounds. */
  function tenths() {
    let s = '';
    for (const [a, b] of segs) for (let i = a; i < b; i++) {
      if ((i + 1) % 10) continue;
      const x = f1(X(ts[i])), ys = SITES.filter((q) => R.tok[q.id][i] != null).map((q) => stacks[i][q.id]);
      if (ys.length) s += `<path class="tenth" d="M${x} ${f1(Math.min(...ys.map((y) => y[0])))}L${x} ${f1(Math.max(...ys.map((y) => y[1])))}"/>`;
    }
    return s;
  }
  const GAP = 2;
  function stack(i) {
    const m = SITES.filter((s) => R.tok[s.id][i] != null);
    const sum = m.reduce((a, s) => a + R.tok[s.id][i] * UNIT, 0) + GAP * Math.max(0, m.length - 1);
    let y = 100 - sum / 2, first = true;
    const out = {};
    for (const s of SITES) {
      const v = R.tok[s.id][i];
      if (v == null) { out[s.id] = [y, y]; continue; }
      if (!first) y += GAP;
      out[s.id] = [y, y + v * UNIT]; y += v * UNIT; first = false;
    }
    return out;
  }
  const stacks = Array.from({ length: n }, (_, i) => stack(i));
  const span = (i, a) => [X(i === a ? ts[i] - MED : ts[i - 1]), X(ts[i])];
  function runs(id, a, b, which) {
    const r = [];
    for (let i = a; i <= b; i++) {
      const [xa, xb] = span(i, a), y = stacks[i][id][which], l = r[r.length - 1];
      if (l && l.y === y) l.xb = xb; else r.push({ xa, xb, y });
    }
    return r;
  }
  const ease = (c, o) => Math.min(3, (c.xb - c.xa) * 0.45, (o.xb - o.xa) * 0.45);
  function fwd(r) {
    let s = `${f1(r[0].xa)} ${f1(r[0].y)}`;
    for (let k = 0; k < r.length; k++) {
      const c = r[k], o = r[k + 1];
      if (!o) { s += `L${f1(c.xb)} ${f1(c.y)}`; break; }
      const e = ease(c, o);
      s += `L${f1(c.xb - e)} ${f1(c.y)}C${f1(c.xb)} ${f1(c.y)} ${f1(c.xb)} ${f1(o.y)} ${f1(c.xb + e)} ${f1(o.y)}`;
    }
    return s;
  }
  function back(r) {
    let s = `${f1(r[r.length - 1].xb)} ${f1(r[r.length - 1].y)}`;
    for (let k = r.length - 1; k >= 0; k--) {
      const c = r[k], o = r[k - 1];
      if (!o) { s += `L${f1(c.xa)} ${f1(c.y)}`; break; }
      const e = ease(c, o);
      s += `L${f1(c.xa + e)} ${f1(c.y)}C${f1(c.xa)} ${f1(c.y)} ${f1(c.xa)} ${f1(o.y)} ${f1(c.xa - e)} ${f1(o.y)}`;
    }
    return s;
  }
  /** One filled shape per site and stretch. On a site page every other site is drawn as a ghost. */
  function bands(focus) {
    let s = '';
    for (const [a, b] of segs) for (const site of SITES) {
      let any = false; for (let i = a; i <= b; i++) if (R.tok[site.id][i] != null) any = true;
      if (!any) continue;
      s += `<path class="band ${site.hue}${focus && focus !== site.id ? ' off' : ''}" d="M${fwd(runs(site.id, a, b, 0))}L${back(runs(site.id, a, b, 1))}Z"/>`;
    }
    return s;
  }
  /** Centre lines of the streams that are flowing right now: only a live run has any. */
  function currents() {
    if (!live) return '';
    let s = '';
    for (const site of SITES) {
      if (R.tok[site.id][LAST] == null) continue;
      let from = LAST; while (from > 0 && R.tok[site.id][from - 1] != null) from--;
      for (const [a, b] of segs) {
        const lo = Math.max(a, from); if (lo > b) continue;
        const p = [];
        for (let i = lo; i <= b; i++) {
          const [xa, xb] = span(i, a), y = (stacks[i][site.id][0] + stacks[i][site.id][1]) / 2, l = p[p.length - 1];
          if (l && l.y === y) l.xb = xb; else p.push({ xa: xa + 1.5, xb, y });
        }
        s += `<path class="cur" data-speed="${f1(Math.max(0.4, R.tok[site.id][LAST] / TOP))}" d="${p.map((q) => `M${f1(q.xa)} ${f1(q.y)}L${f1(q.xb - 1.5)} ${f1(q.y)}`).join('')}"/>`;
      }
    }
    return s;
  }
  const gaps = segs.slice(1).map(([b], k) => { const a = segs[k][1]; return { a, x0: X(ts[a]), x1: X(ts[b] - MED), t0: ts[a], t1: ts[b] - MED, s: ts[b] - ts[a] }; });
  /* a stretch long enough to stop on: the gauge reads "no round" inside it */
  R.gaps = gaps.filter((g) => g.s >= Math.max(1200, 5 * MED)).map(({ a, t0, t1, s }) => ({ a, t0, t1, s }));
  const dry = () => gaps.map((g) => `<path class="dry" d="M${f1(g.x0)} 100L${f1(g.x1)} 100"/>`).join('');
  const dryLabels = () => gaps.filter((g) => g.x1 - g.x0 >= 70 && g.s >= Math.max(1200, 5 * MED))
    .map((g) => `<span class="drylab small${g.x1 - g.x0 < 220 ? ' tight' : ''}${g.x1 - g.x0 < 240 ? ' thin' : ''}" style="left:${f1((g.x0 + g.x1) / 20)}%"><span class="long">No round logged for </span>${dur(g.s)}</span>`).join('');

  const pts = (p) => p.map(([x, y]) => `${f1(x)} ${f1(y)}`).join('L');
  const losses = R.loss.filter((v) => v != null);
  const LMAX = Math.max(...losses), LMIN = Math.min(...losses) * 0.97;
  const LY = (v) => (Math.log(LMAX / v) / Math.log(LMAX / LMIN)) * 100;
  const lossPaths = () => segs.map(([a, b]) => { const p = []; for (let i = a; i <= b; i++) if (R.loss[i] != null) p.push([X(ts[i]), LY(R.loss[i])]); return p.length > 1 ? `<path d="M${pts(p)}"/>` : ''; }).join('');
  let lossGrid = [3, 4, 5, 7, 10].filter((v) => v > LMIN * 1.03 && v <= LMAX);
  if (lossGrid.length < 2) lossGrid = Array.from({ length: 30 }, (_, k) => 2 + k * 0.5).filter((v) => v > LMIN * 1.02 && v <= LMAX).slice(0, 4);
  const pulls = () => { let s = ''; for (let i = 1; i < n; i++) if (R.step[i] != null && R.step[i - 1] != null && R.step[i] < R.step[i - 1]) s += `<span class="pull" style="left:${f1(X(ts[i]) / 10)}%"><span class="small">Step went from ${grp(R.step[i - 1])} to ${grp(R.step[i])}</span></span>`; return s; };

  /** Up to six marks on whole hours of the local clock: midnights carry the date. */
  function ticks() {
    const hours = (R.t1 - R.t0) / 3600;
    const every = [1, 2, 3, 6, 12, 24, 48, 96, 168, 336].find((h) => hours / h <= 6) || 672;
    const out = [];
    let days = 0;
    for (let t = Math.ceil(R.t0 / 3600) * 3600; t < R.t1; t += 3600) {
      const h = hourOf(t);
      if (every >= 24) { if (h === 0 && days++ % (every / 24) === 0) out.push({ x: X(t), label: day(t) }); } else if (h % every === 0) out.push({ x: X(t), label: h === 0 ? day(t) : time(t) });
    }
    return out.filter((k) => k.x > 30 && k.x < 880);
  }

  const first = R.loss.find((v) => v != null), lastLoss = [...R.loss].reverse().find((v) => v != null);
  function figure(focus) {
    const me = focus && SITES.find((s) => s.id === focus);
    const legend = focus
      ? `<li>${dot(me.hue)}${me.name}</li>${SITES.length > 1 ? '<li><span class="dot" style="background:var(--ghost)" aria-hidden="true"></span>Other sites</li>' : ''}`
      : SITES.map((s) => `<li>${dot(s.hue)}${s.name}</li>`).join('');
    return `
<div class="figure" data-panel>
  <ul class="legend small">${legend}
  </ul>
  <div class="fig" tabindex="0" role="slider" aria-label="Round the page reads" aria-valuemin="1" aria-valuemax="${n}" aria-valuenow="${n}" aria-valuetext="${esc(rd.tag(LAST))}"${focus ? ` data-site="${focus}"` : ''}>
    <div class="river">
      <svg viewBox="0 0 1000 200" preserveAspectRatio="none" role="img" aria-label="Tokens per round from each site over the run. ${SITES.map((s) => `${s.name} took part in ${rd.rounds(s.id, LAST)} of ${n} rounds`).join(', ')}.">${bands(focus)}${tenths()}${dry()}${currents()}</svg>
      ${dryLabels()}
    </div>
    ${focus ? '' : `<div class="loss"><span class="ytitle small muted">Train loss per round, log scale</span><div class="plot">
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="Train loss per round, from ${first.toFixed(2)} nat at the first round to ${lastLoss.toFixed(2)} nat at round ${n}.">${lossGrid.map((v) => `<line class="grid" x1="0" x2="1000" y1="${f1(LY(v))}" y2="${f1(LY(v))}" vector-effect="non-scaling-stroke"/>`).join('')}${lossPaths()}</svg>
      ${lossGrid.map((v) => `<span class="ylab small muted" style="top:${f1(LY(v))}%"><span class="n">${v}</span> nat</span>`).join('')}
      ${pulls()}
    </div></div>`}
    <div class="axis small muted" aria-hidden="true">${ticks().map((k, i) => `<span${k.x > 560 || i % 2 ? ' class="late"' : ''} style="left:${f1(k.x / 10)}%">${k.label}</span>`).join('')}<span class="end" style="left:100%"><span class="short">${day(R.t1)}, </span>${time(R.t1)}<span class="long"> ${zone(R.t1)}</span></span></div>
    <div class="gauge" aria-hidden="true" style="left:100%"><span class="tag small" data-r="tag">${esc(rd.tag(LAST))}</span></div>
  </div>
  <div class="capact">
    <p class="cap small muted"><span class="by-mouse">Move along the river to read any round, and click to hold one.</span><span class="by-touch">Drag along the river to read any round.</span> Width is tokens per round. A fine line marks every tenth round. A dotted line is a stretch with no round.${live ? ' White dashes run through the streams that are training now.' : ''} ${focus ? 'Drift ratio is the size of this site\'s weight change in a round, relative to the weights it started from.' : 'Loss is in nats, the natural-log unit of cross-entropy.'}</p>
    <div class="steps small"><button class="latest" type="button" data-latest hidden>Back to the ${live ? 'latest' : 'last'} round</button><button class="step" type="button" data-step="-1" aria-label="Earlier round"><span aria-hidden="true">←</span></button><button class="step" type="button" data-step="1" aria-label="Later round" disabled><span aria-hidden="true">→</span></button></div>
  </div>
</div>`;
  }
  /** The same river, small, for the list of runs. */
  const thumb = () => `<svg class="thumb" viewBox="0 0 1000 200" preserveAspectRatio="none" aria-hidden="true">${bands(null)}${tenths()}${dry()}</svg>`;

  const word = (STATE[D.state] || D.state).toLowerCase();
  /** First line of a run page: is this live, and which run is it. */
  function status(home) {
    if (live) return `<span class="runstate">${sglyph('running')}<span>Live run ${esc(short)}.</span> <span data-ago>Last round ${when(R.t1)} ${zone(R.t1)}.</span></span>`;
    return `<span class="runstate">${sglyph(D.state)}<span>${home ? `No run is live. This is the most recent one, ${esc(short)}, which W&amp;B marks ${word}.` : `Run ${esc(short)}, ${word}. Not live.`}</span></span>`;
  }

  function siteRow(s) {
    const v = rd.site(s.id, LAST);
    return `<li><a class="row" href="${base}${s.id}/" data-site="${s.id}" data-state="${v.state}">
    <span class="nm display">${dot(s.hue)}<span>${s.name}</span></span>
    <span class="st">${glyph}<span data-r="label">${v.label}</span></span>
    <span class="val"><span class="v display" data-r="value">${v.value}</span> <span class="u" data-r="unit">${v.unit}</span></span>
    <span class="ar" aria-hidden="true">→</span></a></li>`;
  }

  function overview(home) {
    return `
<section class="state wrap">
  <p class="stamp small muted">${status(home)}<span data-r="stamp">${rd.stamp(LAST)}</span>${feedLine()}</p>
  <div class="hero" data-panel>
    <h1 class="h1 display" data-r="sentence">${rd.sentence(LAST)}</h1>
    <dl class="readings">${rd.readings(LAST).map(reading).join('')}</dl>
  </div>
  ${figure(null)}
</section>
<section class="sec wrap" aria-labelledby="sites">
  <div class="sechead"><h2 class="h2 display" id="sites">${SITES.length === 1 ? 'Site' : 'Sites'}</h2><p class="small muted">${SITES.length === 1 ? 'The row follows' : 'Each row follows'} the round the gauge is on.</p></div>
  <ul class="rows" data-panel>${SITES.map(siteRow).join('')}</ul>
</section>
<div class="wrap"><a class="next" href="/runs/"><span class="go"><span class="small muted">Every run in the project</span><br><span class="nm display"><span>Runs</span></span></span><span class="ar" aria-hidden="true">→</span></a></div>`;
  }

  function sitePage(s) {
    const v = rd.site(s.id, LAST), all = rd.siteReadings(s.id, LAST);
    const k = SITES.findIndex((x) => x.id === s.id), nx = SITES[k + 1];
    const hw = Object.values(R.hw[s.id]).some((a) => a && a.some((x) => x != null));
    return `
<section class="state wrap">
  <p class="stamp small muted">${status(false)}<span data-r="stamp">${rd.stamp(LAST)}</span>${feedLine()}</p>
  <div class="hero site" data-panel>
    <div class="who"><h1 class="h1 name display">${dot(s.hue)}<span>${s.name}</span></h1>
    <p class="lede" data-r="lede">${v.line}</p></div>
    <dl class="readings three">${all.slice(0, 3).map(reading).join('')}</dl>
  </div>
  ${figure(s.id)}
</section>${hw ? `
<section class="sec wrap" aria-labelledby="hardware">
  <div class="sechead"><h2 class="h2 display" id="hardware">Hardware</h2><p class="small muted">As ${s.name} reported it with the round the gauge is on.</p></div>
  <dl class="readings four" data-panel>${all.slice(3).map(reading).join('')}</dl>
  <p class="small muted note">Model FLOPs utilisation is the share of the GPU's peak arithmetic the training used. Memory is the most the job reserved on a GPU. Power is one GPU's draw when the round was reported.</p>
</section>` : ''}
<div class="wrap"><a class="next${nx ? '' : ' is-back'}" href="${nx ? `${base}${nx.id}/` : base}"><span class="go"><span class="small muted">${nx ? 'Next site' : 'Back to'}</span><br><span class="nm display">${nx ? dot(nx.hue) : ''}<span>${nx ? nx.name : 'Overview'}</span></span></span><span class="ar${nx ? '' : ' back'}" aria-hidden="true">${nx ? '→' : '←'}</span></a></div>`;
  }

  function row() {
    return `<li><a class="row run" href="${base}">
    <span class="who"><span class="nm display">${esc(short)}</span><span class="small muted">${date(ts[0])} · ${n} rounds over ${dur(ts[LAST] - ts[0])}</span>
      <span class="small sitesof">${SITES.map((s) => `<span>${dot(s.hue)}${s.name}</span>`).join('')}</span></span>
    <span class="strip">${thumb()}</span>
    <span class="val"><span class="v display">${lastLoss.toFixed(3)}</span> <span class="u">nat<span class="only-phone"> train loss at the end</span></span></span>
    <span class="st">${sglyph(D.state)}<span>${STATE[D.state] || esc(D.state)}</span></span>
    <span class="ar" aria-hidden="true">→</span></a></li>`;
  }

  const round = (a, d) => (a ? a.map((x) => (x == null ? null : +x.toFixed(d))) : null);
  const each = (o, f) => Object.fromEntries(Object.entries(o).map(([k, a]) => [k, f(a)]));
  const runjs = `window.RUN=${JSON.stringify({ ...R, step: undefined, loss: round(R.loss, 4), evl: round(R.evl, 4), drift: each(R.drift, (a) => round(a, 7)),
    hw: each(R.hw, (h) => ({ tps: round(h.tps, 0), mfu: round(h.mfu, 1), mem: round(h.mem, 1), watts: round(h.watts, 0) })) })};`;

  return { id: D.id, name: D.name, short, state: D.state, live, base, n, sites: SITES, t0: ts[0], t1: ts[LAST], med: MED, segs: segs.length,
    hash: sha(raw + D.state), overview, sitePage, row, runjs };
}

/* ====================== all runs ====================== */
const LOADED = INDEX.runs.filter((r) => !r.skip).map((r) => {
  const raw = fs.readFileSync(path.join(DATA, 'runs', `${r.id}.json`), 'utf8');
  return { raw, D: { ...JSON.parse(raw), state: r.state } };
});
const RUNS = LOADED.map(({ D, raw }) => makeRun(D, raw)).sort((a, b) => b.t1 - a.t1);
if (!RUNS.length) { console.error('W&B holds no aggregator run with rounds.'); process.exit(1); }
const LIVE = RUNS.filter((r) => r.live);
const CURRENT = LIVE[0] || RUNS[0];
const skipped = (why) => INDEX.runs.filter((r) => r.skip === why).length;
const LIST_HASH = sha(RUNS.map((r) => r.hash).join(''));
const count = (k, one, many = `${one}s`) => `${k} ${k === 1 ? one : many}`;

function runsPage() {
  const none = [];
  if (skipped('worker')) none.push(`${count(skipped('worker'), 'worker run')} that hold one site's own training steps`);
  if (skipped('no rounds')) none.push(`${count(skipped('no rounds'), 'aggregator run')} that logged no round`);
  if (skipped('backfilled')) none.push(`${count(skipped('backfilled'), 'run')} written afterwards without round times`);
  return `
<section class="state wrap">
  <p class="stamp small muted"><span>W&amp;B project ${esc(INDEX.project)}.</span>${feedLine()}</p>
  <h1 class="h1 display runs-h">${count(RUNS.length, 'run')}, ${LIVE.length ? `${LIVE.length === 1 ? 'one' : LIVE.length} live` : 'none live'}.</h1>
</section>
<section class="wrap runlist" aria-label="Runs, newest first">
  <p class="rhead small muted" aria-hidden="true"><span>Run</span><span>Tokens per round, by site. Each strip spans its own run.</span><span>Train loss at the end</span><span>State</span><span></span></p>
  <ul class="rows">${RUNS.map((r) => r.row()).join('')}</ul>
  <p class="small muted note">Each strip has its own scales: it runs from that run's first round to its last, and its widest round sets the width.${none.length ? ` Not listed: ${none.join(', ')}.` : ''}</p>
</section>`;
}

const lost = () => `
<section class="wrap lost">
  <p class="small muted">Error 404</p>
  <h1 class="h1 name display">This stream runs dry.</h1>
  <div class="bed" aria-hidden="true"></div>
  <p class="lede" style="min-height:0">No page lives at this address.</p>
  <p><a class="next is-back" href="/" style="margin-top:0"><span class="go nm display"><span>Overview</span></span><span class="ar back" aria-hidden="true">←</span></a></p>
</section>`;

function footer(run) {
  return `
<footer class="foot small">
  <div><h2>Source</h2><p class="muted">ProjectWorldWide trains one language model across several supercomputers. Data: Weights &amp; Biases project ${esc(INDEX.project)}. A run here is one central aggregator, the job that merges the sites' weights after every round.${run ? ` This one is ${esc(run.name)}, run id ${esc(run.id)}.` : ''}</p></div>
  <div><h2>Feed</h2><p class="muted">A poller on this machine reads W&amp;B once a minute and rebuilds a page when a round arrives. A run is live while W&amp;B reports it running. W&amp;B marks a run crashed when it stopped reporting without being closed.</p></div>
  <div><h2>Left out</h2><p class="muted">Corpus progress and queue waits: the services that hold them cannot be reached from this machine. A value W&amp;B does not hold is shown as a dash with the reason.</p></div>
</footer>`;
}

/* ====================== shell ====================== */
const assets = {};
function emit(rel, body) {
  const f = path.join(OUT, rel); fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, body);
  assets[rel] = sha(body);
}
const v = (rel) => `/${rel}?v=${assets[rel]}`;
const page = (rel, html) => { const f = path.join(OUT, rel, 'index.html'); fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, html); };
const urls = [];

function shell({ url, title, desc, body, nav, current, name, run = null, kind = 'other', home = false, index = true }) {
  if (index) urls.push(url);
  const data = `data-kind="${kind}" data-build="${kind === 'runs' ? LIST_HASH : run ? run.hash : ''}" data-current="${CURRENT.id}"${run ? ` data-run="${run.id}"` : ''}${home ? ' data-home="1"' : ''}${run && run.live ? ` data-live="1" data-last="${run.t1}" data-med="${run.med}"` : ''}`;
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(title)}</title>
<meta name="description" content="${esc(desc)}">
${index ? `<link rel="canonical" href="${BASE}${url}">` : '<meta name="robots" content="noindex">'}
<meta property="og:type" content="website">
<meta property="og:title" content="${esc(title)}">
<meta property="og:description" content="${esc(desc)}">
<meta property="og:image" content="${BASE}/og.png">
<meta property="og:url" content="${BASE}${url}">
<meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="#f3f4f0">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="icon" href="/favicon-32.png" sizes="32x32" type="image/png">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="preload" href="/fonts/instrument-sans.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="${v('assets/site.css')}">
<script>(function(d){d.classList.add('js');setTimeout(function(){if(!window.__pww)d.classList.remove('js','anim','arriving','swept')},3500);try{if(sessionStorage.getItem('pww-quiet')){sessionStorage.removeItem('pww-quiet');d.classList.add('quiet');return}}catch(e){}if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;d.classList.add('anim');var vt='onpagereveal' in window;try{if(sessionStorage.getItem('pww-arrive')){sessionStorage.removeItem('pww-arrive');d.classList.add(vt?'swept':'arriving')}}catch(e){}if(vt)addEventListener('pagereveal',function(e){var done=function(){d.classList.remove('swept')};if(e.viewTransition)e.viewTransition.finished.then(done,done);else done()})})(document.documentElement)</script>
<style>.anim:not(.swept) .river svg{clip-path:inset(0 100% 0 0)}.swept .gauge{visibility:visible!important}.anim .rule,.anim .wbar,.anim .bed{transform:scaleX(0)}.anim .strip svg{clip-path:inset(0 100% 0 0)}.anim .gauge{visibility:hidden}</style>
<script type="application/ld+json">${JSON.stringify({ '@context': 'https://schema.org', '@type': 'WebSite', name: 'ProjectWorldWide monitor', url: `${BASE}/`, description: 'Training monitor for one language model pre-trained across several supercomputers.' })}</script>
</head>
<body ${data}>
<a class="skip" href="#main">Skip to content</a>
<header class="top">
  <a class="brand" href="/">ProjectWorldWide <span>monitor</span></a>
  <nav class="nav" aria-label="Pages"><ul>${nav.map((l) => `<li><a href="${l.href}"${l.id === current ? ' aria-current="page"' : ''}>${l.hue ? dot(l.hue) : ''}<span class="in">${l.label}</span></a></li>`).join('')}</ul></nav>
</header>
<main id="main" tabindex="-1">${body}
</main>
${footer(run)}
<div class="curtain" aria-hidden="true"><span class="tag small"></span></div>
<div class="sweep" aria-hidden="true"><span class="tag small">${esc(name)}</span></div>
<script src="${v('assets/gsap.min.js')}" defer></script>
${run && kind === 'run' ? `<script src="${v(`runs/${run.id}/run.js`)}" defer></script>` : ''}
<script src="${v('assets/site.js')}" defer></script>
</body>
</html>
`;
}

/* ====================== write ====================== */
fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(path.join(OUT, 'fonts'), { recursive: true });
fs.copyFileSync(path.join(ROOT, 'fonts/instrument-sans-400_700-normal.woff2'), path.join(OUT, 'fonts/instrument-sans.woff2'));
emit('assets/site.css', fs.readFileSync(path.join(ROOT, 'src/site.css')));
emit('assets/gsap.min.js', fs.readFileSync(path.join(ROOT, 'node_modules/gsap/dist/gsap.min.js')));
const core = fs.readFileSync(path.join(ROOT, 'src/core.js'), 'utf8').replace(/^export /gm, '');
emit('assets/site.js', `(function(){'use strict';\n${core}\n${fs.readFileSync(path.join(ROOT, 'src/client.js'), 'utf8')}\n})();\n`);

const plain = [{ href: '/', label: 'Overview', id: 'home' }, { href: '/runs/', label: 'Runs', id: 'runs' }];
const machines = (r) => (r.sites.length === 1 ? r.sites[0].name : `${r.sites.slice(0, -1).map((s) => s.name).join(', ')} and ${r.sites[r.sites.length - 1].name}`);
for (const r of RUNS) {
  emit(`runs/${r.id}/run.js`, r.runjs);
  const navOf = (home) => [{ href: home ? '/' : r.base, label: 'Overview', id: 'overview' }, ...r.sites.map((s) => ({ href: `${r.base}${s.id}/`, label: s.name, id: s.id, hue: s.hue })), { href: '/runs/', label: 'Runs', id: 'runs' }];
  const desc = `${r.n} rounds on ${machines(r)} from ${date(r.t0)}: run ${r.short} of ProjectWorldWide, with tokens, loss and throughput for every round.`;
  page(`runs/${r.id}`, shell({ url: r.base, current: 'overview', name: 'Overview', nav: navOf(false), run: r, kind: 'run', title: `${r.short} · ProjectWorldWide monitor`, desc, body: r.overview(false) }));
  for (const s of r.sites) {
    page(`runs/${r.id}/${s.id}`, shell({
      url: `${r.base}${s.id}/`, current: s.id, name: s.name, nav: navOf(false), run: r, kind: 'run', title: `${s.name} in ${r.short} · ProjectWorldWide monitor`,
      desc: `${s.name} in run ${r.short} of ProjectWorldWide: the rounds it took part in, the tokens it added per round, its drift and what its hardware reported.`, body: r.sitePage(s),
    }));
  }
  if (r === CURRENT) {
    page('', shell({ url: '/', current: 'overview', name: 'Overview', nav: navOf(true), run: r, kind: 'run', home: true, title: 'ProjectWorldWide monitor: one model, several supercomputers',
      desc: `One language model, pre-trained across supercomputers. ${r.live ? 'A run is live' : 'No run is live'}: see which sites trained, the loss, the throughput and every earlier run.`, body: r.overview(true) }));
  }
}
page('runs', shell({ url: '/runs/', current: 'runs', name: 'Runs', nav: plain, kind: 'runs', title: 'Runs · ProjectWorldWide monitor',
  desc: `Every aggregator run of ProjectWorldWide that logged a round: ${RUNS.length} runs with their sites, rounds, final loss and state. ${LIVE.length ? 'One is live.' : 'None is live.'}`, body: runsPage() }));
fs.writeFileSync(path.join(OUT, '404.html'), shell({ url: '/404', current: '', name: 'Not found', nav: plain, title: 'Page not found · ProjectWorldWide monitor', desc: 'No page lives at this address of the ProjectWorldWide monitor. The overview is one step back.', body: lost(), index: false }));

/* what open pages poll: which build each run page is on, and when W&B was last read */
fs.writeFileSync(path.join(OUT, 'build.json'), JSON.stringify({ current: CURRENT.id, list: LIST_HASH, runs: Object.fromEntries(RUNS.map((r) => [r.id, r.hash])) }));
fs.writeFileSync(path.join(OUT, 'feed.json'), JSON.stringify(FEED));
fs.writeFileSync(path.join(OUT, 'favicon.svg'), '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" fill="#f3f4f0"/><rect x="4" y="6" width="17" height="6" fill="#007aff"/><rect x="11" y="13" width="17" height="6" fill="#b97a00"/><rect x="4" y="20" width="24" height="6" fill="#c2187a"/></svg>\n');
// An internal instrument: keep crawlers out, but still describe the site properly.
fs.writeFileSync(path.join(OUT, 'robots.txt'), `User-agent: *\nDisallow: /\n\nSitemap: ${BASE}/sitemap.xml\n`);
fs.writeFileSync(path.join(OUT, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.map((u) => `  <url><loc>${BASE}${u}</loc></url>`).join('\n')}\n</urlset>\n`);
for (const f of ['og.png', 'favicon-32.png', 'apple-touch-icon.png']) if (fs.existsSync(path.join(ROOT, 'static', f))) fs.copyFileSync(path.join(ROOT, 'static', f), path.join(OUT, f));

/* swap the finished build in, so the server never sees a half-written site */
const PREV = `${DIST}.prev`;
fs.rmSync(PREV, { recursive: true, force: true });
if (fs.existsSync(DIST)) fs.renameSync(DIST, PREV);
fs.renameSync(OUT, DIST);
fs.rmSync(PREV, { recursive: true, force: true });

const size = (f) => fs.statSync(path.join(DIST, f)).size;
console.log(`built dist/: ${RUNS.length} runs, ${urls.length} pages; current ${CURRENT.short} (${CURRENT.live ? 'live' : CURRENT.state}); index ${size('index.html')} B, runs ${size('runs/index.html')} B, site.js ${size('assets/site.js')} B`);
