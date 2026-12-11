#!/usr/bin/env node
// Builds the static site into dist/. Every figure and sentence is rendered here from src/data.json,
// so the pages are complete without JavaScript.   node build.mjs
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { SITES, siteName, reader, grp, dur, when, day, time, DASH } from './src/core.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(ROOT, 'dist');
const BASE = (process.env.SITE_URL || 'http://pwwgui.advisorssrcdemo.src.surf-hosted.nl:8080').replace(/\/$/, '');
const D = JSON.parse(fs.readFileSync(path.join(ROOT, 'src/data.json'), 'utf8'));
const H = D.wandb.history;
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const f1 = (v) => +v.toFixed(2);

/* ---------- the run, compact ---------- */
const n = H.round.length;
const ts = H._timestamp.map(Math.round);
const dts = ts.slice(1).map((t, i) => t - ts[i]).sort((a, b) => a - b);
const MED = dts[dts.length >> 1];
const BREAK = 2.5 * MED;
const R = {
  n, t0: ts[0] - MED, t1: ts[n - 1], ts,
  loss: H['train/loss'], evl: H['eval/loss'], tput: H['throughput/tokens_per_s_combined'].map(Math.round),
  cum: H['train/cum_tokens'], step: H['train/step'],
  tok: Object.fromEntries(SITES.map((s) => [s.id, H[`cluster/${s.id}/tokens_this_round`]])),
  drift: Object.fromEntries(SITES.map((s) => [s.id, H[`cluster/${s.id}/drift_ratio`]])),
};
const rd = reader(R);
const LAST = n - 1;
const T_FIX = D.captured_at;

/* ---------- geometry (viewBox 1000 wide; heights 200 and 100) ---------- */
const X = (t) => ((t - R.t0) / (R.t1 - R.t0)) * 1000;
const segs = [];
for (let i = 0, a = 0; i < n; i++) if (i === LAST || ts[i + 1] - ts[i] > BREAK) { segs.push([a, i]); a = i + 1; }
const UNIT = 160 / Math.max(...H['train/tokens_this_round']);
const GAP = 2;
function stack(i) {
  const m = SITES.filter((s) => R.tok[s.id][i] != null);
  const total = m.reduce((a, s) => a + R.tok[s.id][i] * UNIT, 0) + GAP * (m.length - 1);
  let y = 100 - total / 2, first = true;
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
function simplify(p) {
  return p.filter((q, k) => k === 0 || k === p.length - 1 || !(p[k - 1][1] === q[1] && p[k + 1][1] === q[1]));
}
function edge(id, a, b, which) {
  const p = [];
  for (let i = a; i <= b; i++) {
    const [xa, xb] = span(i, a), e = Math.min(1.2, (xb - xa) * 0.4), y = stacks[i][id][which];
    p.push([i === a ? xa : xa + e, y], [i === b ? xb : xb - e, y]);
  }
  return simplify(p);
}
const pts = (p) => p.map(([x, y]) => `${f1(x)} ${f1(y)}`).join('L');
function bands() {
  let s = '';
  for (const [a, b] of segs) for (const site of SITES) {
    let any = false; for (let i = a; i <= b; i++) if (R.tok[site.id][i] != null) any = true;
    if (!any) continue;
    s += `<path class="band ${site.id}" d="M${fwd(runs(site.id, a, b, 0))}L${back(runs(site.id, a, b, 1))}Z"/>`;
  }
  return s;
}
/** Centre lines of the streams that are still flowing at the latest round. */
function currents() {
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
      s += `<path class="cur ${site.id}" data-speed="${f1(R.tok[site.id][LAST] / 13107200)}" d="${p.map((q) => `M${f1(q.xa)} ${f1(q.y)}L${f1(q.xb - 1.5)} ${f1(q.y)}`).join('')}"/>`;
    }
  }
  return s;
}
const gaps = segs.slice(1).map(([a], k) => ({ x0: X(ts[segs[k][1]]), x1: X(ts[a] - MED), s: ts[a] - ts[segs[k][1]] }));
R.gaps = gaps.filter((g) => g.s >= 3600).map((g) => { const k = segs.findIndex(([a]) => X(ts[a] - MED) === g.x1); return { a: segs[k - 1][1], t0: ts[segs[k - 1][1]], t1: ts[segs[k][0]] - MED, s: g.s }; });
const dry = () => gaps.map((g) => `<path class="dry" d="M${f1(g.x0)} 100L${f1(g.x1)} 100"/>`).join('');
const dryLabels = () => gaps.filter((g) => g.s >= 3600)
  .map((g) => `<span class="drylab small" style="left:${f1((g.x0 + g.x1) / 20)}%"><span class="long">No round logged for </span>${dur(g.s)}</span>`).join('');

const LMAX = 7.6, LMIN = 3;
const LY = (v) => (Math.log(LMAX / v) / Math.log(LMAX / LMIN)) * 100;
const lossPaths = () => segs.map(([a, b]) => { const p = []; for (let i = a; i <= b; i++) p.push([X(ts[i]), LY(R.loss[i])]); return `<path d="M${pts(p)}"/>`; }).join('');
const lossGrid = [4, 5, 6, 7];
const pulls = () => { let s = ''; for (let i = 1; i < n; i++) if (R.step[i] < R.step[i - 1]) s += `<span class="pull" style="left:${f1(X(ts[i]) / 10)}%"><span class="small">Step went from ${grp(R.step[i - 1])} to ${grp(R.step[i])}</span></span>`; return s; };

function ticks() {
  const out = [];
  const hour = new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Amsterdam', hour: '2-digit', hour12: false });
  for (let t = Math.ceil(R.t0 / 3600) * 3600; t < R.t1; t += 3600) {
    const h = +hour.format(t * 1000) % 24;
    if (h === 0) out.push({ x: X(t), label: day(t) }); else if (h === 12) out.push({ x: X(t), label: time(t) });
  }
  return out.filter((k) => k.x > 40 && k.x < 915);
}

/* ---------- pieces ---------- */
const glyph = '<svg class="glyph" viewBox="0 0 12 12" aria-hidden="true"><rect class="gf" width="12" height="12" fill="currentColor"/><rect x=".5" y=".5" width="11" height="11" fill="none" stroke="currentColor"/><path class="gt" d="M2.6 6.3l2.3 2.3 4.5-5" fill="none" stroke="#f3f4f0" stroke-width="1.6"/></svg>';
const dot = (id) => `<span class="dot ${id}" aria-hidden="true"></span>`;

function figure(focus) {
  const legend = focus
    ? `<li>${dot(focus)}${siteName(focus)}</li><li><span class="dot" style="background:var(--ghost)" aria-hidden="true"></span>Other sites</li>`
    : SITES.map((s) => `<li>${dot(s.id)}${s.name}</li>`).join('');
  return `
<div class="figure">
  <ul class="legend small">${legend}
  </ul>
  <div class="fig" tabindex="0" role="slider" aria-label="Round the page reads" aria-valuemin="1" aria-valuemax="${n}" aria-valuenow="${n}" aria-valuetext="${esc(rd.tag(LAST))}"${focus ? ` data-site="${focus}"` : ''}>
    <div class="river"${focus ? ` data-focus="${focus}"` : ''}>
      <svg viewBox="0 0 1000 200" preserveAspectRatio="none" role="img" aria-label="Tokens per round from each site over the run. ${SITES.map((s) => `${s.name} took part in ${rd.rounds(s.id, LAST)} of ${n} rounds`).join(', ')}.">${bands()}${dry()}${currents()}</svg>
      ${dryLabels()}
    </div>
    ${focus ? '' : `<div class="loss"><span class="ytitle small muted">Train loss per round, log scale</span><div class="plot">
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="Train loss per round, from ${R.loss[0].toFixed(2)} nat at round 1 to ${R.loss[LAST].toFixed(2)} nat at round ${n}.">${lossGrid.map((v) => `<line class="grid" x1="0" x2="1000" y1="${f1(LY(v))}" y2="${f1(LY(v))}" vector-effect="non-scaling-stroke"/>`).join('')}${lossPaths()}</svg>
      ${lossGrid.map((v) => `<span class="ylab small muted" style="top:${f1(LY(v))}%"><span class="n">${v}</span> nat</span>`).join('')}
      ${pulls()}
    </div></div>`}
    <div class="axis small muted" aria-hidden="true">${ticks().map((k) => `<span${k.x > 700 ? ' class="late"' : ''} style="left:${f1(k.x / 10)}%">${k.label}</span>`).join('')}<span class="end" style="left:100%"><span class="short">${day(R.t1)}, </span>${time(R.t1)}<span class="long"> CEST</span></span></div>
    <div class="gauge" aria-hidden="true" style="left:100%"><span class="tag small" data-r="tag">${esc(rd.tag(LAST))}</span></div>
  </div>
  <div class="capact">
    <p class="cap small muted"><span class="by-mouse">Move along the river to read any round, and click to hold one.</span><span class="by-touch">Drag along the river to read any round.</span> Width is tokens per round. A dotted line is a stretch with no round. White dashes run through the streams still training at the latest round. ${focus ? 'Drift ratio is the size of this site\'s weight change in a round, relative to the weights it started from.' : 'Loss is in nats, the natural-log unit of cross-entropy.'}</p>
    <div class="steps small"><button class="latest" type="button" data-latest hidden>Back to the latest round</button><button class="step" type="button" data-step="-1" aria-label="Earlier round"><span aria-hidden="true">←</span></button><button class="step" type="button" data-step="1" aria-label="Later round" disabled><span aria-hidden="true">→</span></button></div>
  </div>
</div>`;
}

const reading = (r) => `<div class="reading" data-k="${r.key}"><span class="rule" aria-hidden="true"></span><dt class="small">${r.label}</dt><dd><span class="v display${r.why ? ' none' : ''}">${r.why ? DASH : r.value}</span><span class="u">${r.why || r.unit}</span></dd></div>`;

function siteRow(s) {
  const v = rd.site(s.id, LAST);
  return `<li><a class="row" href="/${s.id}/" data-site="${s.id}" data-state="${v.state}">
    <span class="nm display">${dot(s.id)}<span>${s.name}</span></span>
    <span class="st">${glyph}<span data-r="label">${v.label}</span></span>
    <span class="val"><span class="v display" data-r="value">${v.value}</span> <span class="u" data-r="unit">${v.unit}</span></span>
    <span class="ar" aria-hidden="true">→</span></a></li>`;
}

function corpus() {
  const d = D.darl_status, c = d.clusters, rest = d.num_blocks - d.committed - d.leased;
  const age = dur(R.t1 - T_FIX);
  return `
<section class="sec wrap" aria-labelledby="corpus">
  <div class="sechead"><h2 class="h2 display" id="corpus">Corpus</h2>
    <p class="stale small"><i aria-hidden="true"></i><span>Stale, so the bar is dimmed. Ledger read ${when(T_FIX)} CEST, ${age} before the latest round.</span></p></div>
  <div class="split">
    <p class="big"><span class="v display">${grp(d.committed)}</span> <span class="u">of ${grp(d.num_blocks)} blocks committed</span></p>
    <div class="barcol">
      <div class="bar old" role="img" aria-label="LUMI committed ${grp(c.lumi.blocks_committed)} blocks, Snellius ${grp(c.snellius.blocks_committed)}, ${grp(rest)} unassigned.">
        <span class="lumi" style="flex:${c.lumi.blocks_committed}"></span><span class="snellius" style="flex:${c.snellius.blocks_committed}"></span><span class="rest" style="flex:${rest}"></span></div>
      <ul class="keys small">
        <li>${dot('lumi')}LUMI <span class="n">${grp(c.lumi.blocks_committed)}</span> <span class="muted">blocks</span></li>
        <li>${dot('snellius')}Snellius <span class="n">${grp(c.snellius.blocks_committed)}</span> <span class="muted">blocks</span></li>
        <li><i aria-hidden="true"></i>Unassigned <span class="n">${grp(rest)}</span> <span class="muted">blocks</span></li>
        <li class="muted"><span>One block is 2,097,152 tok. The ledger holds no entry for Frontier.</span></li>
      </ul>
    </div>
  </div>
</section>`;
}

function footer() {
  return `
<footer class="foot small">
  <div><h2>Run</h2><p class="muted">Weights &amp; Biases export of ${esc(D.wandb.run)}, the job that merges the sites' weights after every round. ${n} rounds from ${when(ts[0])} to ${when(ts[LAST])} CEST. The page reads this recorded export and has no live feed.</p></div>
  <div><h2>Queue and corpus</h2><p class="muted">The scanner submits probe jobs to measure queue waits. DARL is the ledger that leases corpus blocks to sites. Both were read ${when(T_FIX)} CEST, before the run began, so they are marked stale wherever they appear.</p></div>
  <div><h2>Left out</h2><p class="muted">Whatever these sources do not hold: GPU utilisation, walltime left, and any queue or speed figure for Frontier.</p></div>
</footer>`;
}

/* ---------- pages ---------- */
function overview() {
  return `
<section class="state wrap">
  <p class="stamp small muted"><span data-r="stamp">${rd.stamp(LAST)}</span><span>One language model, pre-trained across three supercomputers. Recorded export, not a live feed.</span></p>
  <div class="hero">
    <h1 class="h1 display" data-r="sentence">${rd.sentence(LAST)}</h1>
    <dl class="readings">${rd.readings(LAST).map(reading).join('')}</dl>
  </div>
  ${figure(null)}
</section>
<section class="sec wrap" aria-labelledby="sites">
  <div class="sechead"><h2 class="h2 display" id="sites">Sites</h2><p class="small muted">Each row follows the round the gauge is on.</p></div>
  <ul class="rows">${SITES.map(siteRow).join('')}</ul>
</section>
${corpus()}`;
}

function queue(id) {
  const rows = D.waits.filter((w) => w.cluster === id);
  if (!rows.length) return `
<section class="sec wrap" aria-labelledby="queue">
  <div class="sechead"><h2 class="h2 display" id="queue">Queue</h2><p class="small muted">No scanner reading for this site.</p></div>
  <ul class="tbl">
    <li class="tr th small muted" aria-hidden="true"><span>Job shape</span><span>Median wait</span><span></span></li>
    <li class="tr"><span class="what"><span class="nm">Not probed</span><span class="small muted">The scanner does not watch ${siteName(id)}, so no wait is known.</span></span>
      <span class="amt"><span class="v display none">${DASH}</span></span>
      <span class="track" aria-hidden="true"><span class="wbar nodata" style="width:100%"></span></span></li>
  </ul>
</section>`;
  const pick = D.plan.selection.find((s) => s.site === id)?.shape.name;
  const max = Math.max(...rows.map((w) => w.p50_eff_s));
  const at = Math.max(...rows.map((w) => w.collected_at));
  return `
<section class="sec wrap" aria-labelledby="queue">
  <div class="sechead"><h2 class="h2 display" id="queue">Queue</h2>
    <p class="stale small"><i aria-hidden="true"></i><span>Stale. Probed ${when(at)} CEST, ${dur(R.t1 - at)} before the latest round.</span></p></div>
  <ul class="tbl">
    <li class="tr th small muted" aria-hidden="true"><span>Job shape</span><span>Median wait</span><span></span></li>${rows.map((w) => `
    <li class="tr"><span class="what"><span class="nm">${esc(w.name)}${w.name === pick ? '<span class="pick small">Planner pick</span>' : ''}</span>
      <span class="small muted">${w.devices} ${w.devices === 1 ? 'GPU' : 'GPUs'} on ${w.nodes} ${w.nodes === 1 ? 'node' : 'nodes'} for ${dur(w.walltime_s)}</span></span>
      <span class="amt"><span class="v display">${dur(w.p50_eff_s)}</span><span class="vh"> median wait</span></span>
      <span class="track" aria-hidden="true"><span class="wbar old${w.p50_eff_s ? '' : ' zero'}" style="width:${w.p50_eff_s ? f1((w.p50_eff_s / max) * 100) + '%' : '1px'}"></span></span></li>`).join('')}
  </ul>
  <p class="small muted note">Median wait of the scanner's probe jobs for each job shape, discounted by the project's recent usage. Planner pick is the shape the planner chose for this site.</p>
</section>`;
}

function speed(id) {
  const t = D.throughput_fixture[id];
  const max = Math.max(...Object.values(D.throughput_fixture).flatMap((o) => Object.values(o).map((v) => v.tput_seq_s)));
  const tiles = t
    ? Object.entries(t).map(([g, v]) => `
    <li class="tile"><p class="small muted">${g} ${g === '1' ? 'GPU' : 'GPUs'}, batch of ${v.batch_seq} seq</p>
      <p class="fig-v"><span class="v display">${v.tput_seq_s}</span> <span class="u">seq/s</span></p>
      <span class="track thin" aria-hidden="true"><span class="wbar ${id}" style="width:${f1((v.tput_seq_s / max) * 100)}%"></span></span></li>`).join('')
    : `
    <li class="tile wide"><p class="small muted">No entry. The throughput registry holds no measurement for ${siteName(id)}.</p>
      <p class="fig-v"><span class="v display none">${DASH}</span></p>
      <span class="track thin" aria-hidden="true"><span class="wbar nodata" style="width:100%"></span></span></li>`;
  return `
<section class="sec wrap" aria-labelledby="speed">
  <div class="sechead"><h2 class="h2 display" id="speed">Measured speed</h2><p class="small muted">${t ? `From the throughput registry, end to end. Bars share one scale across sites, up to ${max} seq/s.` : 'No registry entry for this site.'}</p></div>
  <ul class="pair">${tiles}
  </ul>
</section>`;
}

const unmeasured = (id) => `
<section class="sec wrap" aria-labelledby="unmeasured">
  <div class="sechead"><h2 class="h2 display" id="unmeasured">Queue and speed</h2><p class="small muted">No source covers ${siteName(id)}.</p></div>
  <ul class="tbl">${[['Queue: not probed', `The scanner does not watch ${siteName(id)}, so no wait is known.`], ['Measured speed: no entry', `The throughput registry holds no measurement for ${siteName(id)}.`]].map(([a, b]) => `
    <li class="tr"><span class="what"><span class="nm">${a}</span><span class="small muted">${b}</span></span>
      <span class="amt"><span class="v display none">${DASH}</span></span>
      <span class="track" aria-hidden="true"><span class="wbar nodata" style="width:100%"></span></span></li>`).join('')}
  </ul>
</section>`;

function sitePage(s) {
  const v = rd.site(s.id, LAST);
  const k = SITES.findIndex((x) => x.id === s.id), nx = SITES[k + 1];
  return `
<section class="state wrap">
  <p class="stamp small muted"><span data-r="stamp">${rd.stamp(LAST)}</span><span>Recorded export, not a live feed.</span></p>
  <div class="hero site">
    <div class="who"><h1 class="h1 name display">${dot(s.id)}<span>${s.name}</span></h1>
    <p class="lede" data-r="lede">${v.line}</p></div>
    <dl class="readings three">${rd.siteReadings(s.id, LAST).map(reading).join('')}</dl>
  </div>
  ${figure(s.id)}
</section>
${D.waits.some((w) => w.cluster === s.id) || D.throughput_fixture[s.id] ? queue(s.id) + speed(s.id) : unmeasured(s.id)}
<div class="wrap"><a class="next${nx ? '' : ' is-back'}" href="${nx ? `/${nx.id}/` : '/'}"><span class="go"><span class="small muted">${nx ? 'Next site' : 'Back to'}</span><br><span class="nm display">${nx ? dot(nx.id) : ''}<span>${nx ? nx.name : 'Overview'}</span></span></span><span class="ar${nx ? '' : ' back'}" aria-hidden="true">${nx ? '→' : '←'}</span></a></div>`;
}

const lost = () => `
<section class="wrap lost">
  <p class="small muted">Error 404</p>
  <h1 class="h1 name display">This stream runs dry.</h1>
  <div class="bed" aria-hidden="true"></div>
  <p class="lede" style="min-height:0">No page lives at this address.</p>
  <p><a class="next is-back" href="/" style="margin-top:0"><span class="go nm display"><span>Overview</span></span><span class="ar back" aria-hidden="true">←</span></a></p>
</section>`;

/* ---------- shell ---------- */
const assets = {};
function emit(rel, body) {
  const f = path.join(OUT, rel); fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, body);
  assets[rel] = crypto.createHash('sha1').update(body).digest('hex').slice(0, 8);
}
const v = (rel) => `/${rel}?v=${assets[rel]}`;

function shell({ url, title, desc, body, current, run = true, index = true }) {
  const nav = [{ href: '/', label: 'Overview', id: 'home' }, ...SITES.map((s) => ({ href: `/${s.id}/`, label: s.name, id: s.id, dot: true }))];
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
<script>(function(d){d.classList.add('js');setTimeout(function(){if(!window.__pww)d.classList.remove('js','anim','arriving','swept')},3500);if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;d.classList.add('anim');var vt='onpagereveal' in window;try{if(sessionStorage.getItem('pww-arrive')){sessionStorage.removeItem('pww-arrive');d.classList.add(vt?'swept':'arriving')}}catch(e){}if(vt)addEventListener('pagereveal',function(e){var done=function(){d.classList.remove('swept')};if(e.viewTransition)e.viewTransition.finished.then(done,done);else done()})})(document.documentElement)</script>
<style>.anim:not(.swept) .river svg{clip-path:inset(0 100% 0 0)}.swept .gauge{visibility:visible!important}.anim .rule,.anim .bar span,.anim .wbar,.anim .bed{transform:scaleX(0)}.anim .gauge{visibility:hidden}</style>
<script type="application/ld+json">${JSON.stringify({ '@context': 'https://schema.org', '@type': 'WebSite', name: 'ProjectWorldWide monitor', url: `${BASE}/`, description: 'Training monitor for one language model pre-trained across LUMI, Snellius and Frontier.' })}</script>
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="top">
  <a class="brand" href="/">ProjectWorldWide <span>monitor</span></a>
  <nav class="nav" aria-label="Pages"><ul>${nav.map((l) => `<li><a href="${l.href}"${l.id === current ? ' aria-current="page"' : ''}>${l.dot ? dot(l.id) : ''}<span class="in">${l.label}</span></a></li>`).join('')}</ul></nav>
</header>
<main id="main" tabindex="-1">${body}
</main>
${footer()}
<div class="curtain" aria-hidden="true"><span class="tag small"></span></div>
<div class="sweep" aria-hidden="true"><span class="tag small">${current === 'home' ? 'Overview' : current ? siteName(current) : 'Not found'}</span></div>
<script src="${v('assets/gsap.min.js')}" defer></script>
${run ? `<script src="${v('assets/run.js')}" defer></script>` : ''}
<script src="${v('assets/site.js')}" defer></script>
</body>
</html>
`;
}

/* ---------- write ---------- */
fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(path.join(OUT, 'fonts'), { recursive: true });
fs.copyFileSync(path.join(ROOT, 'fonts/instrument-sans-400_700-normal.woff2'), path.join(OUT, 'fonts/instrument-sans.woff2'));
emit('assets/site.css', fs.readFileSync(path.join(ROOT, 'src/site.css')));
emit('assets/gsap.min.js', fs.readFileSync(path.join(ROOT, 'node_modules/gsap/dist/gsap.min.js')));
const round = (a, d) => a.map((x) => (x == null ? null : +x.toFixed(d)));
emit('assets/run.js', `window.RUN=${JSON.stringify({ ...R, gaps: R.gaps, loss: round(R.loss, 4), evl: round(R.evl, 4), step: undefined, drift: Object.fromEntries(Object.entries(R.drift).map(([k, a]) => [k, round(a, 7)])) })};`);
const core = fs.readFileSync(path.join(ROOT, 'src/core.js'), 'utf8').replace(/^export /gm, '');
emit('assets/site.js', `(function(){'use strict';\n${core}\n${fs.readFileSync(path.join(ROOT, 'src/client.js'), 'utf8')}\n})();\n`);

const DESC = 'One language model, pre-trained across LUMI, Snellius and Frontier. See which sites are training, the loss, the throughput and what is left.';
fs.writeFileSync(path.join(OUT, 'index.html'), shell({ url: '/', current: 'home', title: 'ProjectWorldWide monitor: one model, three supercomputers', desc: DESC, body: overview() }));
for (const s of SITES) {
  fs.mkdirSync(path.join(OUT, s.id), { recursive: true });
  fs.writeFileSync(path.join(OUT, s.id, 'index.html'), shell({
    url: `/${s.id}/`, current: s.id, title: `${s.name} · ProjectWorldWide monitor`,
    desc: `${s.name} in the ProjectWorldWide run: when it trained, how many tokens it adds per round, its queue and its measured speed.`, body: sitePage(s),
  }));
}
fs.writeFileSync(path.join(OUT, '404.html'), shell({ url: '/404', current: '', title: 'Page not found · ProjectWorldWide monitor', desc: 'No page lives at this address of the ProjectWorldWide monitor. The overview is one step back.', body: lost(), run: false, index: false }));

fs.writeFileSync(path.join(OUT, 'favicon.svg'), '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" fill="#f3f4f0"/><rect x="4" y="6" width="17" height="6" fill="#007aff"/><rect x="11" y="13" width="17" height="6" fill="#b97a00"/><rect x="4" y="20" width="24" height="6" fill="#c2187a"/></svg>\n');
// An internal instrument: keep crawlers out, but still describe the site properly.
fs.writeFileSync(path.join(OUT, 'robots.txt'), `User-agent: *\nDisallow: /\n\nSitemap: ${BASE}/sitemap.xml\n`);
fs.writeFileSync(path.join(OUT, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${['/', ...SITES.map((s) => `/${s.id}/`)].map((u) => `  <url><loc>${BASE}${u}</loc></url>`).join('\n')}\n</urlset>\n`);
for (const f of ['og.png', 'favicon-32.png', 'apple-touch-icon.png']) if (fs.existsSync(path.join(ROOT, 'static', f))) fs.copyFileSync(path.join(ROOT, 'static', f), path.join(OUT, f));

const size = (f) => fs.statSync(path.join(OUT, f)).size;
console.log(`built dist/: index ${size('index.html')} B, site.js ${size('assets/site.js')} B, run.js ${size('assets/run.js')} B; ${segs.length} segments, median round interval ${MED} s`);
