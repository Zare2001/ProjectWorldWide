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
/* the poller may follow several W&B projects; every run and every worker run belongs to one of them */
const PROJECTS = INDEX.projects && INDEX.projects.length ? INDEX.projects : [INDEX.project];
const projectOf = Object.fromEntries(INDEX.runs.map((r) => [r.id, r.project || PROJECTS[PROJECTS.length - 1]]));
const WORKERS = Object.entries(json(path.join(DATA, 'workers.json'), {})).filter(([, w]) => w && Object.keys(w).length);
const workersOf = (p) => WORKERS.filter(([id]) => projectOf[id] === p).map(([, w]) => w);
/** For one project: a setting every worker run in it agrees on, or null. Worker runs log each site's own steps. */
const sameIn = (p) => { const W = workersOf(p); return (k) => (W.length && W[0][k] !== undefined && W.every((w) => JSON.stringify(w[k]) === JSON.stringify(W[0][k])) ? W[0][k] : null); };
const listed = (a) => a.filter(Boolean).join(', ');
const num = (v) => (typeof v === 'number' ? v.toLocaleString('en-US') : v);
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const f1 = (v) => +v.toFixed(2);
const sha = (s) => crypto.createHash('sha1').update(s).digest('hex').slice(0, 8);
const dot = (hue) => `<span class="dot ${hue}" aria-hidden="true"></span>`;
const glyph = '<svg class="glyph" viewBox="0 0 12 12" aria-hidden="true"><rect class="gf" width="12" height="12" fill="currentColor"/><rect x=".5" y=".5" width="11" height="11" fill="none" stroke="currentColor"/><path class="gt" d="M2.6 6.3l2.3 2.3 4.5-5" fill="none" stroke="#f3f4f0" stroke-width="1.6"/></svg>';
/** Run state as a shape: a full disc while live, a ticked box when finished, a crossed box otherwise. */
const sglyph = (state) => `<svg class="glyph" viewBox="0 0 12 12" aria-hidden="true">${state === 'running'
  ? '<circle cx="6" cy="6" r="5.5" fill="currentColor"/>'
  : `<rect x=".5" y=".5" width="11" height="11" fill="none" stroke="currentColor"/><path d="${state === 'finished' ? 'M2.6 6.3l2.3 2.3 4.5-5' : 'M3 3l6 6M9 3l-6 6'}" fill="none" stroke="currentColor" stroke-width="1.4"/>`}</svg>`;
const reading = (r) => `<div class="reading${r.key === 'split' ? ' wide' : ''}" data-k="${r.key}"><span class="rule" aria-hidden="true"></span><dt class="small">${r.label}</dt><dd><span class="v display${r.why ? ' none' : ''}">${r.why ? DASH : r.value}</span><span class="u">${r.why || r.unit}</span></dd></div>`;
const fact = (label, value, unit = '') => (value == null || value === '' ? '' : `<div class="fact"><dt>${label}</dt><dd><span class="v${/^[\d.,]+$/.test(String(value)) ? ' display' : ''}">${esc(value)}</span>${unit ? ` <span class="u">${unit}</span>` : ''}</dd></div>`);
const feedLine = () => `<span class="feed" data-feed>${FEED.read_at ? `W&amp;B read ${when(FEED.read_at)} ${zone(FEED.read_at)}.` : 'W&amp;B not read yet.'}</span>`;

/* ====================== one run ====================== */
function makeRun(D, raw) {
  const same = sameIn(D.project);
  const n = D.ts.length;
  const ts = D.ts.map(Math.round);
  const dts = ts.slice(1).map((t, i) => t - ts[i]).sort((a, b) => a - b);
  const MED = Math.max(1, dts[dts.length >> 1]);
  const BREAK = 2.5 * MED;
  const SITES = siteList(Object.keys(D.sites));
  const live = D.state === 'running';
  const pick = (k) => Object.fromEntries(SITES.map((s) => [s.id, D.sites[s.id][k]]));
  /* the rounds the sites' own schedule allows: their planned steps over the steps of a round, when every round had the same */
  const perRound = [...new Set(D.steps.filter((v) => v != null))], LIMIT = (D.conf && D.conf.num_rounds) || 0;
  const PLAN = perRound.length === 1 && typeof same('training.steps') === 'number' ? Math.min(Math.round(same('training.steps') / perRound[0]), LIMIT || Infinity) : 0;
  const R = {
    n, t0: ts[0] - MED, t1: ts[n - 1], ts, med: MED, live, sites: SITES,
    gbs: D.gbs, gbt: D.gbt, lr: D.lr, steps: D.steps,
    loss: D.loss, evl: D.evl, tput: D.tput.map((v) => (v == null ? null : Math.round(v))), cum: D.cum, step: D.step,
    tok: pick('tok'), drift: pick('drift'), bs: pick('bs'), plan: PLAN,
    hw: Object.fromEntries(SITES.map((s) => [s.id, { tps: D.sites[s.id].tps, mfu: D.sites[s.id].mfu, mem: D.sites[s.id].mem, wsrc: D.sites[s.id].wsrc, wmax: D.sites[s.id].wmax, wsite: D.sites[s.id].wsite, sens: D.sites[s.id].sens, tfl: D.sites[s.id].tfl, ranks: D.sites[s.id].ranks }])),
  };
  /* the corpus at every round: the last row the corpus server logged up to that round, if one is close enough */
  const CP = corpusOf(D);
  if (CP) {
    const at = ts.map((t) => { let j = -1; for (let k = 0; k < CP.ts.length && CP.ts[k] <= t + 45; k++) j = k; return j >= 0 && t - CP.ts[j] <= 150 ? j : -1; });
    /* the latest round of a run that is live shows the corpus as it is now, with the time of that row */
    if (D.state === 'running') at[at.length - 1] = CP.ts.length - 1;
    const pick = (a) => at.map((j) => (j < 0 || !a || a[j] == null ? null : a[j]));
    const cf = CP.conf || {};
    /* every pass that ended: the first row in which all blocks were committed or quarantined, and the pass's last row */
    const done = [];
    for (let k = 0; k < CP.ts.length; k++) {
      const p = CP.pass[k], nx = CP.pass[k + 1];
      if (p == null || (nx === p)) continue;
      if (nx == null && !(cf.num_blocks && CP.com[k] + CP.quar[k] >= cf.num_blocks)) continue;
      let e = k; while (e > 0 && CP.pass[e - 1] === p && cf.num_blocks && CP.com[e - 1] + CP.quar[e - 1] >= cf.num_blocks) e--;
      done.push({ pass: p + 1, at: Math.round(CP.ts[e]), com: CP.com[k], quar: CP.quar[k] });
    }
    R.corpus = { done, from: Math.round(CP.ts[0]), blocks: cf.num_blocks ?? null, bsize: cf.block_size ?? null, seq: cf.seq_len ?? null, passes: cf.max_epochs ?? null, now: D.state === 'running', newest: Math.round(CP.ts[CP.ts.length - 1]), step: Math.round([...CP.ts.slice(1).map((t, k) => t - CP.ts[k])].sort((p, q) => p - q)[Math.floor((CP.ts.length - 1) / 2)] || 60), at: at.map((j) => (j < 0 ? null : Math.round(CP.ts[j]))),
      com: pick(CP.com), pend: pick(CP.pend), leased: pick(CP.leased), unas: pick(CP.unas), quar: pick(CP.quar), pass: pick(CP.pass), pp: pick(CP.pp), rp: pick(CP.rp),
      sites: Object.fromEntries(Object.entries(CP.sites || {}).map(([id, x]) => [id, { granted: pick(x.granted), com: pick(x.com), hand: pick(x.hand), lost: pick(x.lost), unmerged: pick(x.unmerged), exp: pick(x.exp), by: pick(x.by), from: pick(x.from) }])) };
  }
  const STALL = live && n > 1 && Date.now() / 1000 - ts[n - 1] > 2.5 * MED;
  R.stalled = STALL;
  const rd = reader(R);
  const LAST = n - 1;
  const short = D.name.replace(/^central-(aggregator-)?/, '');
  const base = `/runs/${D.id}/`;

  /* ---------- the corpus: one bar of all its blocks, and the counts beside it ---------- */
  const CS = [['com', 'Committed'], ['pend', 'Pending'], ['leased', 'Leased'], ['unas', 'Unassigned'], ['quar', 'Quarantined']];
  const CROWS = [['cm', 'Blocks committed, of granted'], ['ch', 'Blocks in hand'], ['cl', 'Blocks lost · blocks unmerged · leases expired'], ['cs', 'Blocks taken over from others · by others']];
  const CNOTE = 'Committed blocks are merged into the model. Pending blocks are trained and wait for the merge. Leased blocks are held by a site. Unassigned blocks are free. Quarantined blocks were taken back several times without a merge and are set aside.';
  const CSITE = 'Per site: lost is the number of blocks taken back when leases ran out, unmerged is the number of blocks trained and then returned because the update was not merged, and expired is the number of leases that ran out. Taken over is the blocks this site took over from other sites, then the blocks other sites took over from it.';
  const cslot = (r, cls = '') => `<span class="v${cls}${r.why ? ' none' : ''}">${r.why ? DASH : r.value}</span> <span class="u${r.why && r.quiet ? ' vh' : ''}">${r.why || r.unit || ''}</span>`;
  function corpusParts() {
    const c = R.corpus, all = Object.fromEntries(rd.corpusReadings(LAST).map((r) => [r.key, r])), share = rd.corpusShare(LAST);
    const bar = `<div class="cbar${share ? '' : ' none'}" data-cbar role="img" aria-label="The blocks of the corpus by state, for the round the gauge is on. The counts follow as text.">${CS.map(([k]) => `<span class="cs ${k}" data-cseg="${k}" style="flex-grow:${share ? share[k] : 0}"></span>`.replace('class="cs', share && share[k] ? 'class="has cs' : 'class="cs')).join('')}</div>`;
    const key = `<ul class="ckey small">${CS.map(([k, name]) => `<li data-k="c:${k}"><span class="sw ${k}" aria-hidden="true"></span>${name} ${cslot(all[`c:${k}`])}</li>`).join('')}${c.blocks ? `<li class="muted">of ${grp(c.blocks)} blocks</li>` : ''}<li class="muted cat" data-k="c:at">corpus log of ${cslot(all['c:at'])}${c.now ? ` <span class="cago" data-cago="${c.newest}" data-step="${c.step}">· ${dur(Math.max(0, Date.now() / 1000 - c.newest))} ago</span>` : ''}</li></ul>`;
    const size = c.blocks && c.bsize && c.seq ? `A block is ${grp(c.bsize)} sequences of ${grp(c.seq)} tokens. One pass is all ${grp(c.blocks)} blocks, ${((c.blocks * c.bsize * c.seq) / 1e9).toFixed(2)} B tokens.` : '';
    /* the passes that ended, as their own rows say: the gauge never sits on a round at the end of a pass when no site was training then */
    const ended = (c.done || []).map((d) => `Pass ${d.pass} ended ${when(d.at)}, with ${grp(d.com)} committed and ${d.quar ? `${grp(d.quar)} quarantined` : 'none quarantined'}.`);
    const done = ended.length ? `<p class="cdone small"><span class="muted">${ended.length === 1 ? 'Finished pass' : 'Finished passes'}, each counted from zero:</span> ${ended.map((t) => `<span>${t}</span>`).join(' ')}</p>` : '';
    return { c, all, bar, key, size, done };
  }

  /* ---------- geometry (viewBox 1000 wide; heights 200 and 100) ---------- */
  const X = (t) => ((t - R.t0) / (R.t1 - R.t0)) * 1000;
  /* The charts are drawn twice: on time, and on tokens trained. AX says which one the drawing code is on. */
  let AX = 'time';
  const K0 = rd.k0, KT = rd.tokOk ? R.cum[LAST] - K0 : 1;
  const XK = (v) => ((v - K0) / KT) * 1000;
  const XP = (i) => (AX === 'tok' ? XK(R.cum[i]) : X(ts[i]));
  const SEGS = () => (AX === 'tok' ? [[0, LAST]] : segs);
  const segs = [];
  for (let i = 0, a = 0; i < n; i++) if (i === LAST || ts[i + 1] - ts[i] > BREAK) { segs.push([a, i]); a = i + 1; }
  const total = (i) => SITES.reduce((a, s) => a + (R.tok[s.id][i] || 0), 0);
  const TOP = Math.max(1, ...SITES.flatMap((s) => R.tok[s.id].map((v) => v || 0)));
  /* per run: its widest round fills the river, but one site alone never takes more than half of it, so a one-site run reads as one stream */
  const UNIT = Math.min(160 / Math.max(1, ...Array.from({ length: n }, (_, i) => total(i))), 80 / TOP);
  /** A hairline at every tenth round, so a steady stream still shows its rounds. */
  function tenths() {
    let s = '';
    for (const [a, b] of SEGS()) for (let i = a; i < b; i++) {
      if ((i + 1) % 10) continue;
      const x = f1(XP(i)), ys = SITES.filter((q) => R.tok[q.id][i] != null).map((q) => stacks[i][q.id]);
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
  const span = (i, a) => (AX === 'tok' ? [XK(i === 0 ? K0 : R.cum[i - 1]), XK(R.cum[i])] : [X(i === a ? ts[i] - MED : ts[i - 1]), X(ts[i])]);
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
    for (const [a, b] of SEGS()) for (const site of SITES) {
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
      for (const [a, b] of SEGS()) {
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
  /* every stretch, long or short: the gauge label names the one it stands at on the token axis */
  R.stops = gaps.map(({ a, s }) => ({ a, s: Math.round(s) }));
  R.gaps = gaps.filter((g) => g.s >= Math.max(1200, 5 * MED)).map(({ a, t0, t1, s }) => ({ a, t0, t1, s }));
  const dryTime = () => gaps.map((g) => `<path class="dry" d="M${f1(g.x0)} 100L${f1(g.x1)} 100"/>`).join('');
  /* On the token axis a stretch without rounds has no width. A dotted line crosses every chart where one was,
     and a long one carries its length in words, as it does on the time axis. */
  const gapLines = (h = 100) => (AX === 'tok' ? gaps.map((g) => `<path class="dry was" d="M${f1(XK(R.cum[g.a]))} 0L${f1(XK(R.cum[g.a]))} ${h}"/>`).join('') : '');
  const dry = () => (AX === 'tok' ? gapLines(200) : dryTime());
  /* every stretch says how long it was, in a row of its own above the band. Where two labels would touch, the longer stretch keeps
     its label; the page shows the other one while the gauge stands at its line. */
  const tokLabels = () => {
    const lab = gaps.map((g) => { const x = XK(R.cum[g.a]) / 10, text = dur(g.s), w = text.length * CHARW + 1.6, side = x < w / 2 ? 'l' : x > 100 - w / 2 ? 'r' : ''; return { g, x, text, w, side, from: side === 'l' ? x : side === 'r' ? x - w : x - w / 2 }; });
    const kept = [];
    for (const l of [...lab].sort((p, q) => q.g.s - p.g.s)) { l.hid = kept.some((k) => l.from < k.from + k.w + 0.6 && l.from + l.w > k.from - 0.6); if (!l.hid) kept.push(l); }
    return lab.map((l) => `<span class="drylab was small${l.side ? ` ${l.side}` : ''}${l.hid ? ' hid' : ''}" data-a="${l.g.a}" data-s="${Math.round(l.g.s)}" style="left:${f1(l.x)}%">${l.text}</span>`).join('');
  };
  const dryLabels = () => gaps.filter((g) => g.x1 - g.x0 >= 70 && g.s >= Math.max(1200, 5 * MED))
    .map((g) => `<span class="drylab small${g.x1 - g.x0 < 220 ? ' tight' : ''}${g.x1 - g.x0 < 240 ? ' thin' : ''}" style="left:${f1((g.x0 + g.x1) / 20)}%"><span class="long">No round logged for </span>${dur(g.s)}</span>`).join('');

  const pts = (p) => p.map(([x, y]) => `${f1(x)} ${f1(y)}`).join('L');
  const losses = [...R.loss, ...R.evl].filter((v) => v != null);
  const hasEval = R.evl.some((v) => v != null);
  const LMAX = Math.max(...losses), LMIN = Math.min(...losses) * 0.97;
  const LY = (v) => (Math.log(LMAX / v) / Math.log(LMAX / LMIN)) * 100;
  const lossLine = (arr, cls) => SEGS().map(([a, b]) => { const q = []; for (let i = a; i <= b; i++) if (arr[i] != null) q.push([XP(i), LY(arr[i])]); return q.length > 1 ? `<path${cls ? ` class="${cls}"` : ''} d="M${pts(q)}"/>` : q.length && !cls ? `<path class="pt" d="M${pts(q)}h0"/>` : ''; }).join('');
  const lossPaths = () => (hasEval ? lossLine(R.evl, 'ev') : '') + lossLine(R.loss, '');
  let lossGrid = [3, 4, 5, 7, 10].filter((v) => v > LMIN * 1.03 && v <= LMAX);
  if (lossGrid.length < 2) lossGrid = Array.from({ length: 30 }, (_, k) => 2 + k * 0.5).filter((v) => v > LMIN * 1.02 && v <= LMAX).slice(0, 4);
  const pulls = () => { let s = ''; for (let i = 1; i < n; i++) if (R.step[i] != null && R.step[i - 1] != null && R.step[i] < R.step[i - 1]) s += `<span class="pull" style="left:${f1(XP(i) / 10)}%"><span class="small">Step went from ${grp(R.step[i - 1])} to ${grp(R.step[i])}</span></span>`; return s; };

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

  /** The token axis: marks on round amounts of tokens trained, each with the time that amount was reached, and the total at its end. */
  function tokAxis(focus) {
    const T = R.cum[LAST];
    const st = [5e6, 1e7, 2e7, 2.5e7, 5e7, 1e8, 2e8, 2.5e8, 5e8, 1e9, 2e9, 5e9, 1e10, 2e10, 5e10, 1e11].find((q) => KT / q <= 6) || KT;
    const out = [], two = (t) => (day(R.t0) === day(R.t1) ? time(t) : `${day(t)}<br>${time(t)}`);
    for (let v = Math.ceil((K0 + 1) / st) * st; v < T; v += st) {
      const i = R.cum.findIndex((c) => c >= v);
      out.push({ x: XK(v), label: `${+(v / 1e9).toFixed(3)} B`, at: day(R.t0) === day(R.t1) ? time(ts[i]) : when(ts[i]), at2: two(ts[i]) });
    }
    const endText = `${(T / 1e9).toFixed(2)} B tok trained${focus && SITES.length > 1 ? ', all sites' : ''}`, endAt = 1000 - (endText.length * CHARW + 1.5) * 10;
    const named = (k) => k.x + (k.label.length * CHARW + 2) * 10 < endAt;
    const marks = out.filter((k) => k.x > 30 && named(k));
    const fits = (k, stop) => k.x + ((k.label.length + 9 + k.at.length) * CHARW + 2) * 10 < stop;
    const lastMark = marks[marks.length - 1], endShort = 1000 - (`${(T / 1e9).toFixed(2)} B tok`.length * CHARW + 1.5) * 10;
    const trim = !!lastMark && !fits(lastMark, endAt) && fits(lastMark, endShort);
    const room = (k, i) => fits(k, marks[i + 1] ? marks[i + 1].x : trim ? endShort : endAt);
    return `<div class="axis small muted" aria-hidden="true">${K0 === 0 ? '<span style="left:0%">0</span>' : ''}${marks.map((k, i) => `<span class="tk${k.x > 600 ? ' late' : ''}${room(k, i) ? '' : ' nolong'}" style="left:${f1(k.x / 10)}%">${k.label}<span class="long"> reached ${k.at}</span><span class="at2">${k.at2}</span></span>`).join('')}<span class="end${trim ? ' nolong' : ''}" style="left:100%">${(T / 1e9).toFixed(2)} B tok<span class="long"> trained${focus && SITES.length > 1 ? ', all sites' : ''}</span><span class="at2">${two(ts[LAST])}</span></span></div>`;
  }

  const first = R.loss.find((v) => v != null), lastLoss = [...R.loss].reverse().find((v) => v != null);
  /** One chart under the river, on the river's time axis. `series` is one line per entry; `step` draws a level per round. */
  function track({ title, unit, series, step = false, fmt = grp, aria, size = '' }) {
    const all = series.flatMap((q) => (q.arr || []).filter((v) => v != null));
    if (!all.length) return `<div class="loss"><span class="ytitle small muted">${title}</span><div class="plot none"><p class="small muted">${DASH} Not logged in this run.</p></div></div>`;
    const max = Math.max(...all), top = max * 1.14, Y = (v) => 100 - (v / top) * 100;
    const p10 = 10 ** Math.floor(Math.log10(max / 2)), unitStep = [5, 2.5, 2, 1].map((m) => m * p10).find((v) => v <= max / 2) || p10;
    const levels = [...new Set(all)].sort((x, y) => x - y);
    /* a level chart names its own levels; any other chart gets round numbers */
    const grid = step && levels.length <= 4 ? levels : [1, 2, 3, 4].map((k) => +(k * unitStep).toPrecision(6)).filter((v) => v <= max * 1.001).slice(-3);
    let paths = '';
    for (const q of series) for (const [a2, b2] of SEGS()) {
      let run = [];
      const flush = () => { if (run.length) paths += `<path class="ln${run.length === 1 ? ' pt' : ''}${q.hue ? ` ${q.hue}` : ''}" d="M${pts(run)}${run.length === 1 ? 'h0' : ''}"/>`; run = []; };
      for (let i = a2; i <= b2; i++) {
        const v = q.arr ? q.arr[i] : null;
        if (v == null) { flush(); continue; }
        if (step) run.push([span(i, a2)[0], Y(v)], [XP(i), Y(v)]); else { if (!run.length && i === a2) run.push([span(i, a2)[0], Y(v)]); run.push([XP(i), Y(v)]); }
      }
      flush();
    }
    /* two labels that would touch keep the upper one */
    const named = [...grid].reverse().filter((v, k, a) => k === 0 || a.slice(0, k).every((u) => Math.abs(Y(u) - Y(v)) >= 15));
    return `<div class="loss${size ? ` ${size}` : ''}"><span class="ytitle small muted">${title}</span><div class="plot">
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="${esc(aria)}">${grid.map((v) => `<line class="grid" x1="0" x2="1000" y1="${f1(Y(v))}" y2="${f1(Y(v))}" vector-effect="non-scaling-stroke"/>`).join('')}${paths}${gapLines()}</svg>
      ${named.map((v) => `<span class="ylab small muted" style="top:${f1(Y(v))}%"><span class="n">${fmt(v)}</span> ${unit}</span>`).join('')}
    </div></div>`;
  }
  const lossTrack = (tall = false) => `<div class="loss${tall === 'mid' ? ' mid' : tall ? ' tall' : ''}"><span class="ytitle small muted">${hasEval ? 'Loss, log scale. Train solid, eval dashed.' : 'Train loss per round, log scale'}</span><div class="plot">
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="${hasEval ? 'Train and eval loss' : 'Train loss'} per round. Train loss went from ${first.toFixed(2)} nat at the first round to ${lastLoss.toFixed(2)} nat at round ${n}.">${lossGrid.map((v) => `<line class="grid" x1="0" x2="1000" y1="${f1(LY(v))}" y2="${f1(LY(v))}" vector-effect="non-scaling-stroke"/>`).join('')}${lossPaths()}${gapLines()}</svg>
      ${lossGrid.map((v) => `<span class="ylab small muted" style="top:${f1(LY(v))}%"><span class="n">${v}</span> nat</span>`).join('')}
      ${pulls()}
    </div></div>`;

  /** The river with the charts that share its time axis. `strip` shrinks the river to a band. */
  function figure({ focus = null, view = null, strip = false, labels = !strip, tracks = [], cap = '' }) {
    const me = focus && SITES.find((s) => s.id === focus);
    const legend = focus
      ? `<li>${dot(me.hue)}${me.name}</li>${SITES.length > 1 ? '<li><span class="dot" style="background:var(--ghost)" aria-hidden="true"></span>Other sites</li>' : ''}`
      : SITES.length > 1 ? SITES.map((s) => `<li>${dot(s.hue)}${s.name}</li>`).join('') : '';
    /* `tracks` is a function, so the charts can be drawn once per axis */
    const tr = typeof tracks === 'function' ? tracks : () => tracks;
    const TOK = rd.tokOk && typeof tracks === 'function';
    const layer = (ax) => {
      AX = ax;
      const h = `<div class="ax ax-${ax}">
    <div class="river${strip ? ' strip' : ''}${strip && !view && !focus && SITES.length === 1 ? ' solo' : ''}">
      <svg viewBox="0 0 1000 200" preserveAspectRatio="none" role="img" aria-label="Tokens per round from each site over the run. ${SITES.map((s) => `${s.name} took part in ${rd.rounds(s.id, LAST)} of ${n} rounds`).join(', ')}.">${bands(focus)}${tenths()}${dry()}${currents()}</svg>
      ${ax === 'tok' ? tokLabels() : labels ? dryLabels() : ''}
    </div>
    ${tr().join('\n    ')}
    ${ax === 'tok' ? tokAxis(focus) : `<div class="axis small muted" aria-hidden="true">${ticks().map((k, i) => `<span${k.x > 560 || i % 2 ? ' class="late"' : ''} style="left:${f1(k.x / 10)}%">${k.label}</span>`).join('')}<span class="end" style="left:100%"><span class="short">${day(R.t1)}, </span>${time(R.t1)}<span class="long"> ${zone(R.t1)}</span></span></div>`}
    </div>`;
      AX = 'time';
      return h;
    };
    return `
<div class="figure${TOK ? ' has-tok' : ''}${TOK && gaps.length ? ' has-gaps' : ''}" data-panel>
  <div class="figtop">
  <ul class="legend small"${legend ? '' : ' aria-hidden="true"'}>${legend}
  </ul>
  ${TOK ? '<div class="axsw small" role="group" aria-label="Horizontal axis of the charts"><span class="muted">Horizontal axis</span><span class="seg"><button type="button" data-set-axis="time" aria-pressed="true">Time</button><button type="button" data-set-axis="tok" aria-pressed="false">Tokens trained</button></span></div>' : ''}
  </div>
  <div class="fig" tabindex="0" role="slider" aria-label="Round the page reads" aria-valuemin="1" aria-valuemax="${n}" aria-valuenow="${n}" aria-valuetext="${esc(rd.tag(LAST))}"${focus ? ` data-site="${focus}"` : ''}${view ? ` data-view="${view}"` : ''}>
    ${layer('time')}${TOK ? layer('tok') : ''}
    <div class="gauge" aria-hidden="true" style="left:100%"><span class="tag small" data-r="tag">${esc(rd.tag(LAST))}</span></div>
  </div>
  <div class="capact">
    <p class="cap small muted"><span class="by-mouse">Move along the ${strip ? 'charts' : 'river'} to read any round, and click to hold one.</span><span class="by-touch">Drag along the ${strip ? 'charts' : 'river'} to read any round.</span> ${TOK ? cap.replace(' A dotted line is a stretch with no round.', '') : cap}${live && !/dashes/.test(cap) ? ' The dashes along a stream mark a site that is training now.' : ''}${TOK && gaps.length ? ` <span class="capx"><span class="only-time">A dotted line is a stretch with no round.</span><span class="only-tok">A dashed line is a stretch with no round. ${gaps.length > 1 ? 'Its length is above it where there is room, and in the gauge label at the rounds beside it.' : 'Its length is above it.'}</span></span>` : ''}</p>
    <div class="steps small"><button class="latest" type="button" data-latest hidden>Back to the ${live ? 'latest' : 'last'} round</button><button class="step" type="button" data-step="-1" aria-label="Earlier round"><span aria-hidden="true">←</span></button><button class="step" type="button" data-step="1" aria-label="Later round" disabled><span aria-hidden="true">→</span></button></div>
  </div>
</div>`;
  }
  /** The same river, small, for the list of runs. */
  const thumb = () => `<svg class="thumb" viewBox="0 0 1000 200" preserveAspectRatio="none" aria-hidden="true">${bands(null)}${tenths()}${dry()}</svg>`;

  const word = (STATE[D.state] || D.state).toLowerCase();
  /** First line of a run page: is this live, and which run is it. */
  function status(home) {
    if (live) return `<span class="runstate">${sglyph('running')}<span data-stall="Live run ${esc(short)}, waiting for a round." data-going="Live run ${esc(short)}.">Live run ${esc(short)}${STALL ? ', waiting for a round' : ''}.</span> <span data-ago>Last round ${when(R.t1)} ${zone(R.t1)}.</span></span>`;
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

  /** The views of one run. They sit with the run, so the top bar can stay the same on every page. */
  const tabs = (cur, home = false, here = null) => `<nav class="nav tabs small" aria-label="Views of this run"><ul>${[['river', home ? '/' : base, 'River'], ['training', `${base}training/`, 'Training'], ['hardware', `${base}hardware/`, 'Hardware']]
    .map(([id, href, label]) => `<li><a href="${href}"${id === cur ? ' aria-current="page"' : ''}><span class="in">${label}</span></a></li>`).join('')}${here ? `<li><a href="${base}${here.id}/" aria-current="page">${dot(here.hue)}<span class="in">${here.name}</span></a></li>` : ''}</ul></nav>`;
  const next = (href, hint, label) => `<div class="wrap"><a class="next" href="${href.startsWith('/') ? href : base + href}"><span class="go"><span class="small muted">${hint}</span><br><span class="nm display"><span>${label}</span></span></span><span class="ar" aria-hidden="true">→</span></a></div>`;
  const stampLine = (home = false) => `<p class="stamp small muted">${status(home)}<span data-r="stamp">${rd.stamp(LAST)}</span>${feedLine()}</p>`;
  const BAND = 'The band on top is tokens per round, by site.';

  function corpusSection() {
    if (!R.corpus) return `<section class="sec wrap corpus-off" aria-labelledby="corpus"><h2 class="small" id="corpus">Corpus</h2><p class="small muted">${DASH} No corpus run was logged for this run.</p></section>`;
    const { all, bar, key, size, done } = corpusParts();
    const td = (r) => `<td data-k="${r.key}">${cslot(r)}</td>`;
    return `<section class="sec wrap" aria-labelledby="corpus">
  <div class="sechead"><h2 class="h2 display" id="corpus">Corpus</h2><p class="small muted">Where the corpus server had its blocks at the round the gauge is on. ${size}</p></div>
  <div class="corpus" data-panel>
    ${bar.replace('class="cbar', 'class="cbar big')}
    ${key}
    ${done}
    <dl class="readings three">${['c:pass', 'c:pp', 'c:rp'].map((k) => reading(all[k])).join('')}</dl>
    <table class="ctab">
      <caption class="vh">Corpus blocks of every site, for the round the gauge is on</caption>
      <thead><tr><th scope="col" class="small muted">Blocks by site</th>${SITES.map((q) => `<th scope="col">${dot(q.hue)}${q.name}</th>`).join('')}</tr></thead>
      <tbody>${CROWS.filter(([k]) => k !== 'cs' || SITES.length > 1).map(([k, label]) => `<tr><th scope="row">${label}</th>${SITES.map((q) => td(all[`${k}:${q.id}`])).join('')}</tr>`).join('')}</tbody>
    </table>
  </div>
  <p class="small muted note">${CNOTE} ${SITES.length > 1 ? CSITE : CSITE.slice(0, CSITE.indexOf(' Taken over'))}</p>
</section>`;
  }
  function overview(home) {
    const one = SITES.length === 1;
    return `
<section class="state wrap">
  ${tabs('river', home)}
  ${stampLine(home)}
  <div class="hero" data-panel>
    <h1 class="h1 display" data-r="sentence">${rd.sentence(LAST)}</h1>
    <dl class="readings">${rd.readings(LAST).map(reading).join('')}</dl>
  </div>
  ${figure({ strip: one, labels: true, tracks: () => [lossTrack(one || 'mid')], cap: `${one ? 'The band on top is tokens per round.' : 'Thickness is tokens per round.'} A fine line marks every tenth round. A dotted line is a stretch with no round.${live ? ' White dashes run through the streams that are training now.' : ''}` })}
</section>
${corpusSection()}
<section class="sec wrap" aria-labelledby="sites">
  <div class="sechead"><h2 class="h2 display" id="sites">${one ? 'Site' : 'Sites'}</h2><p class="small muted">${one ? 'The row follows' : 'Each row follows'} the round the gauge is on.</p></div>
  <ul class="rows" data-panel>${SITES.map(siteRow).join('')}</ul>
  <p class="small muted note">A ticked box is a site that took part in the round, an empty box one that did not. Drift ratio is the size of a site's weight change in a round, relative to the weights it started from.</p>
</section>
${next('training/', 'Loss, batch size and learning rate', 'Training')}`;
  }

  const POWER = 'Power is only what the GPUs drew while they trained. Newer training code reads every GPU every 10 steps. For older rounds it comes from W&B\u2019s monitoring of the same node, every 15 seconds or faster, counting only the moments its GPUs were busy; a site spread over more nodes than W&B watched is left out. A reading taken when a round was reported is not shown: the GPUs wait idle then. A site whose W&B runs carry no GPU monitoring, such as Frontier, has no power for older rounds. On LUMI one sensor covers a card of two GPUs.';
  function sitePage(s) {
    const v = rd.site(s.id, LAST), all = rd.siteReadings(s.id, LAST);
    const k = SITES.findIndex((x) => x.id === s.id), nx = SITES[k + 1];
    const hw = Object.values(R.hw[s.id]).some((a) => a && a.some((x) => x != null));
    const whole = R.hw[s.id].wsite && R.hw[s.id].wsite.some((x) => x != null);
    return `
<section class="state wrap">
  ${tabs('', false, s)}
  ${stampLine()}
  <div class="hero site" data-panel>
    <div class="who"><h1 class="h1 name display">${dot(s.hue)}<span>${s.name}</span></h1>
    <p class="lede" data-r="lede">${v.line}</p></div>
    <dl class="readings">${all.slice(0, 4).map(reading).join('')}</dl>
  </div>
  ${figure({ focus: s.id, tracks: () => [whole ? track({ title: `Power of the whole ${s.name} site per round`, unit: 'kW', fmt: (v) => (v / 1000).toFixed(1), series: [{ hue: s.hue, arr: R.hw[s.id].wsite }], aria: `Power of the whole ${s.name} site per round, in kilowatts.` }) : ''].filter(Boolean),
    cap: 'Thickness is tokens per round. Drift ratio is the size of this site\'s weight change in a round, relative to the weights it started from.' })}
</section>${hw ? `
<section class="sec wrap" aria-labelledby="hardware">
  <div class="sechead"><h2 class="h2 display" id="hardware">Hardware</h2><p class="small muted">As ${s.name} reported it with the round the gauge is on.</p></div>
  <dl class="readings six${all.length > 10 ? ' eight' : ''}" data-panel>${all.slice(4).map(reading).join('')}</dl>
  <p class="small muted note">Model FLOPs utilisation is the share of the GPU's peak arithmetic the training used. Memory is the most the job reserved on a GPU. A rank is one training process, normally on one GPU, and compute per rank is its arithmetic in trillions of floating-point operations a second. ${POWER}</p>
</section>` : ''}
<div class="wrap"><a class="next${nx ? '' : ' is-back'}" href="${nx ? `${base}${nx.id}/` : base}"><span class="go"><span class="small muted">${nx ? 'Next site' : 'Back to'}</span><br><span class="nm display">${nx ? dot(nx.hue) : ''}<span>${nx ? nx.name : 'River'}</span></span></span><span class="ar${nx ? '' : ' back'}" aria-hidden="true">${nx ? '→' : '←'}</span></a></div>`;
  }

  /** Training: is it learning, and what was a step made of. Ends with what is trained and how it was set up. */
  function training() {
    const lrx = (v) => String(+(v * 1e4).toFixed(2));
    const peak = Math.max(...R.lr.filter((v) => v != null), 0), sizes = [...new Set(R.gbs.filter((v) => v != null))];
    const moves = sizes.length > 1;
    return `
<section class="state wrap">
  ${tabs('training')}
  ${stampLine()}
  <div class="hero sub" data-panel>
    <h1 class="h1 display" data-r="sentence">${rd.batchSentence(LAST)}</h1>
    <dl class="readings">${rd.trainingReadings(LAST).map(reading).join('')}</dl>
  </div>
  ${figure({ view: '@training', strip: true, tracks: () => [
    lossTrack('mid'),
    moves ? track({ title: 'Global batch size per round', unit: 'seq', series: [{ arr: R.gbs }], step: true, aria: `Global batch size per round. It took ${sizes.length} different values, from ${grp(Math.min(...sizes))} to ${grp(Math.max(...sizes))} sequences.` }) : '',
    track({ title: 'Learning rate per round', unit: '× 10⁻⁴', fmt: lrx, series: [{ arr: R.lr }], aria: `Learning rate per round, with a peak of ${lrx(peak)} times ten to the minus four.` }),
  ].filter(Boolean), cap: `${BAND}${moves ? ' The global batch is the sum of the batches of the sites in a round, so it steps when a site joins or leaves.' : sizes.length ? ` The global batch size stayed at ${grp(sizes[0])} sequences for the whole run.` : ''}` })}
</section>
${settings()}
${next('hardware/', 'Tokens a second and TFLOP/s, site by site', 'Hardware')}`;
  }

  /** Hardware: is it running. One chart, then every site side by side for the round the gauge is on. */
  function hardware() {
    const all = rd.hardwareReadings(LAST);
    const cell = (r) => `<span class="cell" data-k="${r.key}"><span class="lab small muted">${r.label}</span><span><span class="v display${r.why ? ' none' : ''}">${r.why ? DASH : r.value}</span> <span class="u">${r.why || r.unit}</span></span></span>`;
    return `
<section class="state wrap">
  ${tabs('hardware')}
  ${stampLine()}
  <div class="hero sub solo" data-panel>
    <h1 class="h1 display" data-r="sentence">${rd.speedSentence(LAST)}</h1>
  </div>
  ${figure({ view: '@hardware', strip: true, tracks: () => [
    track({ size: 'mid', title: `Throughput per ${SITES.length === 1 ? 'round' : 'site'}`, unit: 'tok/s', series: SITES.map((q) => ({ hue: q.hue, arr: R.hw[q.id].tps })), aria: `Throughput per round for ${SITES.map((q) => q.name).join(', ')}, in tokens a second.` }),
  ], cap: BAND })}
</section>
<section class="sec wrap" aria-labelledby="persite">
  <div class="sechead"><h2 class="h2 display" id="persite">${SITES.length === 1 ? 'The site' : 'Site by site'}</h2><p class="small muted">As reported with the round the gauge is on.</p></div>
  <p class="rhead hwhead small muted" aria-hidden="true"><span>Site</span><span>Throughput</span><span>Compute per rank</span><span>Model FLOPs utilisation</span><span>Power</span><span>Ranks</span><span></span></p>
  <ul class="rows" data-panel>${SITES.map((q, k) => `<li><a class="row hw" href="${base}${q.id}/" data-site="${q.id}" data-state="${rd.site(q.id, LAST).state}">
    <span class="nm display">${dot(q.hue)}<span>${q.name}</span></span>${all.slice(k * 5, k * 5 + 5).map(cell).join('')}
    <span class="ar" aria-hidden="true">→</span></a></li>`).join('')}</ul>
  <p class="small muted note">A rank is one training process, normally on one GPU. Compute per rank is the arithmetic one rank did, in trillions of floating-point operations a second (TFLOP/s). Model FLOPs utilisation is the share of the GPU's peak arithmetic the training used. ${POWER} Each site's page has its GPU memory and its power over the run.</p>
</section>
${next('/runs/', 'Every run in the project', 'Runs')}`;
  }

  /** How this run was set up, from the aggregator's own config and log. The model is the same in every run, so it sits with the list of runs. */
  function settings() {
    const c = D.conf || {};
    const steps = [...perRound].sort((x, y) => x - y);
    const name = same('model.name'), flavour = same('model.flavor');
    return `
<section class="sec wrap" aria-labelledby="settings">
  <div class="sechead"><h2 class="h2 display" id="settings">Settings of this run</h2><p class="small muted">From the aggregator's own settings and what it logged. They do not change during a run.</p></div>
  <dl class="facts">${fact('Steps per round', steps.length ? (steps.length === 1 ? grp(steps[0]) : `${grp(steps[0])} to ${grp(steps[steps.length - 1])}`) : null, 'steps')}${fact('Rounds the sites\' schedule allows', PLAN ? grp(PLAN) : null, 'rounds')}${fact('Round limit of the aggregator', LIMIT ? grp(LIMIT) : null, 'rounds')}${fact('Aggregator learning rate', c.server_learning_rate)}${fact('Aggregator momentum', c.server_momentum)}${fact('Sites needed for a round', c.min_clients)}${fact('Round timeout', num(c.round_timeout), 's')}${fact('Link to the sites', listed([c.protocol, c.transport && `weights by ${c.transport}`]))}${fact('Config file', c.config)}</dl>
  ${name ? `<p class="small muted note">Every run in this project trains the same model, ${esc(name)}${flavour ? ` in its ${esc(flavour)} flavour` : ''}. <a href="/runs/#model-${esc(D.project)}">The model and its optimizer are with the list of runs.</a></p>` : ''}
</section>`;
  }

  const trained = [...R.cum].reverse().find((v) => v != null);
  const C = D.conf || {};
  const differs = listed([C.server_learning_rate != null && `Aggregator learning rate ${C.server_learning_rate}`, C.server_momentum != null && `momentum ${C.server_momentum}`, perRound.length === 1 && `${grp(perRound[0])} steps a round`, C.protocol]);
  function row() {
    return `<li><a class="row run" href="${base}">
    <span class="who"><span class="nm display">${esc(short)}</span><span class="small muted">${date(ts[0])} · ${n} rounds${trained != null ? ` and ${(trained / 1e9).toFixed(2)} B tok` : ''} over ${dur(ts[LAST] - ts[0])}</span>
      ${differs ? `<span class="small muted">${differs}</span>` : ''}
      <span class="small sitesof">${SITES.map((s) => `<span>${dot(s.hue)}${s.name}</span>`).join('')}</span></span>
    <span class="strip">${thumb()}</span>
    <span class="val"><span class="v display">${lastLoss.toFixed(3)}</span> <span class="u">nat<span class="only-phone"> train loss at the end</span></span></span>
    <span class="st${STALL ? ' waiting' : ''}"${live ? ` data-stallrow data-last="${ts[LAST]}" data-med="${MED}"` : ''}>${sglyph(D.state)}<span>${STALL ? 'Live, waiting' : STATE[D.state] || esc(D.state)}</span></span>
    <span class="ar" aria-hidden="true">→</span></a></li>`;
  }

  const round = (a, d) => (a ? a.map((x) => (x == null ? null : +x.toFixed(d))) : null);
  const each = (o, f) => Object.fromEntries(Object.entries(o).map(([k, a]) => [k, f(a)]));
  const runjs = `window.RUN=${JSON.stringify({ ...R, step: undefined, loss: round(R.loss, 4), evl: round(R.evl, 4), drift: each(R.drift, (a) => round(a, 7)),
    hw: each(R.hw, (h) => ({ tps: round(h.tps, 0), mfu: round(h.mfu, 1), mem: round(h.mem, 1), wsrc: h.wsrc, wmax: round(h.wmax, 0), wsite: round(h.wsite, 0), sens: h.sens, tfl: round(h.tfl, 1), ranks: h.ranks })),
    lr: round(R.lr, 8) })};`;

  const inLast = SITES.filter((s) => R.tok[s.id][LAST] != null);
  return { id: D.id, project: D.project, name: D.name, short, state: D.state, live, stalled: STALL, base, n, sites: SITES, t0: ts[0], t1: ts[LAST], med: MED, segs: segs.length, lastLoss, inLast,
    hash: sha(raw + D.state), overview, sitePage, training, hardware, row, runjs };
}

/* ====================== all runs ====================== */
/* The corpus server logs its own W&B run, one row a minute. It belongs to the training run that carries the same name after its prefix. */
/* a rough width of one small character, in percent of a chart: enough to keep two labels off each other */
const CHARW = 0.52;
const CORPORA = fs.existsSync(path.join(DATA, 'corpus')) ? fs.readdirSync(path.join(DATA, 'corpus')).filter((f) => f.endsWith('.json')).map((f) => json(path.join(DATA, 'corpus', f), null)).filter((c) => c && c.ts && c.ts.length) : [];
const corpusOf = (D) => CORPORA.find((c) => (c.project || D.project) === D.project && c.name.replace(/^darl-corpus-progress-/, '') === D.name.replace(/^central-(aggregator-)?/, '')) || null;
/* Power while training: the training code's own figures where it sent them, else the ones the poller took from
   W&B's GPU monitoring of the site's node (data/power/<run>.json). wsrc says which, per round. */
function mergePower(D, P) {
  for (const [sid, s] of Object.entries(D.sites || {})) {
    const p = (P || {})[sid] || {}, n = (s.tok || []).length, code = (i) => s.wsite && s.wsite[i] != null, sys = (i) => p.wsite && p.wsite[i] != null;
    const take = (k, i) => (code(i) ? s[k] && s[k][i] : sys(i) ? p[k] && p[k][i] : null) ?? null;
    s.wsrc = Array.from({ length: n }, (_, i) => (code(i) ? 'code' : sys(i) ? 'wandb' : null));
    const w = Array.from({ length: n }, (_, i) => take('wsite', i)), m = Array.from({ length: n }, (_, i) => take('wmax', i)), c = Array.from({ length: n }, (_, i) => take('sens', i));
    s.wsite = w; s.wmax = m; s.sens = c;
  }
  return D;
}
const LOADED = INDEX.runs.filter((r) => !r.skip).map((r) => {
  const raw = fs.readFileSync(path.join(DATA, 'runs', `${r.id}.json`), 'utf8');
  return { raw, D: mergePower({ ...JSON.parse(raw), state: r.state, project: projectOf[r.id] }, json(path.join(DATA, 'power', `${r.id}.json`), {})) };
});
const RUNS = LOADED.map(({ D, raw }) => makeRun(D, raw)).sort((a, b) => b.t1 - a.t1);
/* newest start first: with two live runs the overview stays on the one that started last instead of the one that merged last */
const LIVE = RUNS.filter((r) => r.live).sort((a, b) => b.t0 - a.t0);
const CURRENT = LIVE[0] || RUNS[0] || null;
/* a run W&B reports as running that has not logged two rounds yet: it has no page, but the site says it is there */
const WAITING = INDEX.runs.filter((r) => r.skip === 'no rounds' && r.state === 'running');
const WAIT_HASH = sha(WAITING.map((r) => r.id).join(','));
const shortOf = (name) => name.replace(/^central-(aggregator-)?/, '');
const startOf = (r) => { const t = Date.parse(/Z|[+-]\d\d:?\d\d$/.test(r.created) ? r.created : `${r.created}Z`) / 1000; return Number.isFinite(t) ? `started ${when(t)} ${zone(t)}` : 'has no start time in W&amp;B'; };
const sourceOf = (run) => (run ? `project ${esc(run.project)}` : PROJECTS.length > 1 ? `projects ${PROJECTS.map(esc).join(' and ')}` : `project ${esc(PROJECTS[0])}`);
/** Shown on the overview while a live run has nothing to draw yet. */
const waitNote = () => (WAITING.length ? `<section class="wrap waitnote" aria-label="Live runs without a round"><p class="small">${WAITING.map((r) => `Run ${esc(shortOf(r.name))} in ${esc(projectOf[r.id])} is live and has not logged a round yet. It ${startOf(r)}.`).join(' ')}${CURRENT && !(LIVE.length > 1) ? (CURRENT.live ? ' Below is the live run that has rounds.' : ' Below is the most recent run that has rounds.') : ''}</p></section>` : '');
const listed2 = (a) => (a.length < 2 ? a.join('') : `${a.slice(0, -1).join(', ')} and ${a[a.length - 1]}`);
/** With more than one live run, the overview names them all: the one below and a way to each other one. */
const liveNote = () => (LIVE.length > 1 ? `<section class="wrap livenote" aria-labelledby="livehead"><h2 class="small livehead" id="livehead">${LIVE.length + WAITING.length} runs are live at the same time${WAITING.length ? `, ${WAITING.length === 1 ? 'one' : WAITING.length} without a round yet` : ''}</h2><ul class="livelist">${LIVE.map((r) => `<li${r === CURRENT ? ' aria-current="true"' : ''}><span class="lname display">${esc(r.short)}</span><span class="lfact">Round ${r.n}, ${when(r.t1)} ${zone(r.t1)}${r.stalled ? ', waiting for the next' : ''}</span><span class="lfact">${r.inLast.length ? `${listed2(r.inLast.map((s) => `${dot(s.hue)}${s.name}`))} took part` : 'No site took part'}</span><span class="lfact">Train loss ${r.lastLoss.toFixed(3)} nat</span>${r === CURRENT ? '<span class="lgo here">Shown below</span>' : `<a class="lgo" href="${r.base}">Open ${esc(r.short)}<span class="arr" aria-hidden="true"> →</span></a>`}</li>`).join('')}</ul><p class="small muted">The overview shows the run that started last. Each run has its own pages under Runs.</p></section>` : '');
const LIST_HASH = sha(RUNS.map((r) => r.hash).join('') + WAIT_HASH);
const count = (k, one, many = `${one}s`) => `${k} ${k === 1 ? one : many}`;

/** What every run of one project trains. Shown once per project, with its runs. */
function modelSection(p) {
  const W = workersOf(p), same = sameIn(p);
  const name = same('model.name'), b1 = same('optimizer.beta1'), b2 = same('optimizer.beta2'), wd = same('optimizer.weight_decay'), clip = same('training.max_norm');
  if (!W.length || !name) return '';
  return `
<section class="sec wrap" aria-labelledby="model-${esc(p)}">
  <div class="sechead"><h2 class="h2 display" id="model-${esc(p)}">The model${PROJECTS.length > 1 ? ` of ${esc(p)}` : ''}</h2><p class="small muted">From the worker runs, which log each site's own steps. ${W.length === 1 ? 'The one worker run of the project sets these.' : `All ${W.length} in the project agree on these.`}</p></div>
  <dl class="facts">${fact('Model', listed([name, same('model.flavor') && `${same('model.flavor')} flavour`]))}${fact('Tokenizer', same('model.hf_assets_path'))}${fact('Sequence length', num(same('training.seq_len')), 'tok')}${fact('Dataset', same('training.dataset_path'))}${fact('Training precision', same('training.dtype'))}${fact('Optimizer', same('optimizer.name') ? listed([same('optimizer.name'), b1 != null && b2 != null && `betas ${b1} and ${b2}`, wd != null && `weight decay ${wd}`, clip != null && `gradient clip ${clip}`]) : null)}${fact('Learning-rate schedule', same('lr_scheduler.decay_type'))}${fact('Steps planned per site', num(same('training.steps')), 'steps')}</dl>
</section>`;
}

function runsPage() {
  const skippedIn = (p, why) => INDEX.runs.filter((r) => projectOf[r.id] === p && r.skip === why && !WAITING.includes(r)).length;
  const group = (p) => {
    const mine = RUNS.filter((r) => r.project === p), live = mine.filter((r) => r.live), wait = WAITING.filter((r) => projectOf[r.id] === p);
    const none = [];
    if (skippedIn(p, 'corpus')) none.push(`${count(skippedIn(p, 'corpus'), 'corpus progress run')} shown on the page of ${skippedIn(p, 'corpus') === 1 ? 'its' : 'their'} training run`);
    if (skippedIn(p, 'worker')) none.push(`${count(skippedIn(p, 'worker'), 'worker run')} that ${skippedIn(p, 'worker') === 1 ? 'holds' : 'hold'} one site's own training steps`);
    if (skippedIn(p, 'no rounds')) none.push(`${count(skippedIn(p, 'no rounds'), 'aggregator run')} that logged no round`);
    if (skippedIn(p, 'backfilled')) none.push(`${count(skippedIn(p, 'backfilled'), 'run')} written afterwards without round times`);
    const say = [mine.length ? `${count(mine.length, 'run')} with rounds` : 'No run with rounds yet', live.length ? `${live.length === 1 ? 'one' : live.length} live` : '',
      wait.length ? `${wait.length === 1 ? 'one live run' : `${wait.length} live runs`} without a round yet` : ''].filter(Boolean).join(', ');
    return `
<section class="wrap runlist" aria-labelledby="p-${esc(p)}">
  <div class="sechead"><h2 class="h2 display" id="p-${esc(p)}">${esc(p)}</h2><p class="small muted">${say}.</p></div>
  ${wait.length ? `<ul class="waitlist">${wait.map((r) => `<li><span class="nm display">${esc(shortOf(r.name))}</span><span class="small muted">No round logged yet. It ${startOf(r)}.</span><span class="st">${sglyph('running')}<span>Live</span></span></li>`).join('')}</ul>` : ''}
  ${mine.length ? `<p class="rhead small muted" aria-hidden="true"><span>Run</span><span>Tokens per round, by site. Each strip spans its own run, over time.</span><span>Train loss at the end</span><span>State</span><span></span></p>
  <ul class="rows">${mine.map((r) => r.row()).join('')}</ul>` : ''}
  ${none.length ? `<p class="small muted note">Not listed: ${none.join(', ')}.</p>` : ''}
</section>
${modelSection(p)}`;
  };
  return `
<section class="state wrap">
  <p class="stamp small muted"><span>W&amp;B ${sourceOf(null)}.</span>${feedLine()}</p>
  <h1 class="h1 display runs-h">${count(RUNS.length, 'run')}${PROJECTS.length > 1 ? ` in ${PROJECTS.length} projects` : ''}, ${LIVE.length ? `${LIVE.length === 1 ? 'one' : LIVE.length} live` : 'none live'}.</h1>
  <p class="small muted note">${WAITING.length ? `<span style="color:var(--ink)">${WAITING.length === 1 ? 'One more run is' : `${WAITING.length} more runs are`} live and ${WAITING.length === 1 ? 'has' : 'have'} not logged a round yet.</span> ` : ''}Each strip has its own scales: it runs from that run's first round to its last, and its widest round sets the width. The line under a run's name holds the settings that differ between runs.</p>
</section>
${PROJECTS.map(group).join('')}`;
}

/** The overview when no run of any project has rounds to draw. */
const emptyHome = () => `
<section class="state wrap">
  <p class="stamp small muted"><span>W&amp;B ${sourceOf(null)}.</span>${feedLine()}</p>
  <h1 class="h1 display runs-h">No run has logged a round yet.</h1>
</section>
${waitNote()}`;

const lost = () => `
<section class="wrap lost">
  <p class="small muted">Error 404</p>
  <h1 class="h1 name display">This stream runs dry.</h1>
  <div class="bed" aria-hidden="true"></div>
  <p class="lede" style="min-height:0">No page lives at this address.</p>
  <p><a class="next is-back" href="/" style="margin-top:0"><span class="go nm display"><span>Overview</span></span><span class="ar back" aria-hidden="true">←</span></a></p>
</section>`;

function footer(run, home) {
  const which = run ? ` This run is ${esc(run.name)}, id ${esc(run.id)}.` : '';
  const left = '<div><h2>Left out</h2><p class="muted">Queue waits: the service that holds them cannot be reached from this machine. A value W&amp;B does not hold is shown as a dash with the reason.</p></div>';
  if (!home) return `
<footer class="foot small">
  <div><h2>Source</h2><p class="muted">Weights &amp; Biases ${sourceOf(run)}.${which}</p></div>
  <div><h2>Feed</h2><p class="muted">Read from W&amp;B once a minute. Loss is in nats, the natural-log unit of cross-entropy.</p></div>
  ${left}
</footer>`;
  return `
<footer class="foot small">
  <div><h2>Source</h2><p class="muted">ProjectWorldWide trains one language model across several supercomputers. Data: Weights &amp; Biases ${sourceOf(run)}. A run here is one central aggregator, the job that merges the sites' weights after every round.${which}</p></div>
  <div><h2>Feed</h2><p class="muted">A poller on this machine reads W&amp;B once a minute and rebuilds a page when a round arrives. A run is live while W&amp;B reports it running. W&amp;B marks a run crashed when it stopped reporting without being closed. Loss is in nats, the natural-log unit of cross-entropy.</p></div>
  ${left}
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
  const data = `data-kind="${kind}" data-build="${kind === 'runs' ? LIST_HASH : run ? run.hash : ''}" data-current="${CURRENT ? CURRENT.id : ''}"${home ? ` data-wait="${WAIT_HASH}"` : ''}${run ? ` data-run="${run.id}"` : ''}${home ? ' data-home="1"' : ''}${run && run.live ? ` data-live="1" data-last="${run.t1}" data-med="${run.med}"${run.stalled ? ' data-stalled="1"' : ''}` : ''}`;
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
<script>(function(d){d.classList.add('js');try{if(localStorage.getItem('pww-axis')==='tok')d.dataset.axis='tok'}catch(e){}setTimeout(function(){if(!window.__pww)d.classList.remove('js','anim','arriving','swept')},3500);try{if(sessionStorage.getItem('pww-quiet')){sessionStorage.removeItem('pww-quiet');d.classList.add('quiet');return}}catch(e){}if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;d.classList.add('anim');var vt='onpagereveal' in window;try{if(sessionStorage.getItem('pww-arrive')){sessionStorage.removeItem('pww-arrive');d.classList.add(vt?'swept':'arriving')}}catch(e){}if(vt)addEventListener('pagereveal',function(e){var done=function(){d.classList.remove('swept')};if(e.viewTransition)e.viewTransition.finished.then(done,done);else done()})})(document.documentElement)</script>
<style>.anim:not(.swept) .river svg{clip-path:inset(0 100% 0 0)}.swept .gauge{visibility:visible!important}.anim .rule,.anim .wbar,.anim .bed{transform:scaleX(0)}.anim .strip svg{clip-path:inset(0 100% 0 0)}.anim .gauge{visibility:hidden}</style>
<script type="application/ld+json">${JSON.stringify({ '@context': 'https://schema.org', '@type': 'WebSite', name: 'ProjectWorldWide monitor', url: `${BASE}/`, description: 'Training monitor for one language model pre-trained across several supercomputers.' })}</script>
</head>
<body ${data}>
<a class="skip" href="#main">Skip to content</a>
<header class="top">
  <a class="brand" href="/"><span class="n">ProjectWorld</span><span class="w">Wide</span> <span>monitor</span></a>
  <nav class="nav" aria-label="Pages"><ul>${nav.map((l) => `<li><a href="${l.href}"${l.id === current ? ' aria-current="page"' : ''}>${l.hue ? dot(l.hue) : ''}<span class="in">${l.label}</span></a></li>`).join('')}</ul></nav>
</header>
<main id="main" tabindex="-1">${body}
</main>
${footer(run, home)}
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

const plain = [{ href: '/', label: 'Overview', id: 'overview' }, { href: '/runs/', label: 'Runs', id: 'runs' }];
const machines = (r) => (r.sites.length === 1 ? r.sites[0].name : `${r.sites.slice(0, -1).map((s) => s.name).join(', ')} and ${r.sites[r.sites.length - 1].name}`);
for (const r of RUNS) {
  emit(`runs/${r.id}/run.js`, r.runjs);
  const desc = `${r.n} rounds on ${machines(r)} from ${date(r.t0)}: run ${r.short} of ProjectWorldWide, with tokens, loss and throughput for every round.`;
  const of = (o) => shell({ nav: plain, current: 'runs', run: r, kind: 'run', ...o });
  page(`runs/${r.id}`, of({ url: r.base, name: 'River', title: `${r.short} · ProjectWorldWide monitor`, desc, body: r.overview(false) }));
  page(`runs/${r.id}/training`, of({ url: `${r.base}training/`, name: 'Training', title: `Training in ${r.short} · ProjectWorldWide monitor`,
    desc: `Loss, global batch size and learning rate for every round of run ${r.short}, with the model and the settings it trained with.`, body: r.training() }));
  page(`runs/${r.id}/hardware`, of({ url: `${r.base}hardware/`, name: 'Hardware', title: `Hardware in ${r.short} · ProjectWorldWide monitor`,
    desc: `Tokens a second, TFLOP a second per rank and model FLOPs utilisation for every site and round of run ${r.short}.`, body: r.hardware() }));
  for (const s of r.sites) {
    page(`runs/${r.id}/${s.id}`, of({ url: `${r.base}${s.id}/`, name: s.name, title: `${s.name} in ${r.short} · ProjectWorldWide monitor`,
      desc: `${s.name} in run ${r.short} of ProjectWorldWide: the rounds it took part in, the tokens it added per round, its drift and what its hardware reported.`, body: r.sitePage(s) }));
  }
  if (r === CURRENT) {
    page('', shell({ url: '/', current: 'overview', name: 'Overview', nav: plain, run: r, kind: 'run', home: true, title: 'ProjectWorldWide monitor: one model, several supercomputers',
      desc: `One language model, pre-trained across supercomputers. ${LIVE.length > 1 ? `${LIVE.length} runs are live` : r.live ? 'A run is live' : 'No run is live'}: see which sites trained, the loss, the throughput and every earlier run.`, body: waitNote() + liveNote() + r.overview(true) }));
  }
}
if (!CURRENT) page('', shell({ url: '/', current: 'overview', name: 'Overview', nav: plain, kind: 'runs', home: true, title: 'ProjectWorldWide monitor: one model, several supercomputers', desc: 'One language model, pre-trained across supercomputers. No run has logged a round yet.', body: emptyHome() }));
page('runs', shell({ url: '/runs/', current: 'runs', name: 'Runs', nav: plain, kind: 'runs', title: 'Runs · ProjectWorldWide monitor',
  desc: `Every aggregator run of ProjectWorldWide that logged a round: ${RUNS.length} runs with their sites, rounds, final loss and state. ${LIVE.length ? (LIVE.length === 1 ? 'One is live.' : `${LIVE.length} are live.`) : 'None is live.'}`, body: runsPage() }));
fs.writeFileSync(path.join(OUT, '404.html'), shell({ url: '/404', current: '', name: 'Not found', nav: plain, title: 'Page not found · ProjectWorldWide monitor', desc: 'No page lives at this address of the ProjectWorldWide monitor. The overview is one step back.', body: lost(), index: false }));

/* what open pages poll: which build each run page is on, and when W&B was last read */
fs.writeFileSync(path.join(OUT, 'build.json'), JSON.stringify({ current: CURRENT ? CURRENT.id : null, wait: WAIT_HASH, list: LIST_HASH, runs: Object.fromEntries(RUNS.map((r) => [r.id, r.hash])) }));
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
console.log(`built dist/: ${RUNS.length} runs, ${urls.length} pages; current ${CURRENT ? `${CURRENT.short} (${CURRENT.live ? 'live' : CURRENT.state})` : 'none'}; waiting ${WAITING.length}; index ${size('index.html')} B, runs ${size('runs/index.html')} B, site.js ${size('assets/site.js')} B`);
