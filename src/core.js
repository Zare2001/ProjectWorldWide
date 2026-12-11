/* Shared by the build (Node) and the page (browser). Every sentence and reading on a page is
   produced here, so the HTML the server sends and what the gauge writes later always agree. */

/* Hue belongs to the machine. Two allocations on LUMI share its blue at two depths. */
const KNOWN = {
  lumi: ['LUMI', 'lumi'], 'lumi-a': ['LUMI A', 'lumi'], 'lumi-b': ['LUMI B', 'lumi2'],
  snellius: ['Snellius', 'snellius'], frontier: ['Frontier', 'frontier'],
};
const ORDER = Object.keys(KNOWN);
/** Sites of a run, in a fixed order, from the cluster ids W&B holds. An id nobody named yet keeps its id. */
export function siteList(ids) {
  const rank = (id) => (ORDER.includes(id) ? ORDER.indexOf(id) : ORDER.length);
  return [...ids].sort((a, b) => rank(a) - rank(b) || (a < b ? -1 : 1))
    .map((id) => ({ id, name: KNOWN[id] ? KNOWN[id][0] : id, hue: KNOWN[id] ? KNOWN[id][1] : 'other' }));
}

/** The mark for a value the source does not hold. The reason always follows it as text. */
export const DASH = '<span class="dash" aria-hidden="true"></span><span class="vh">No value.</span>';

export const grp = (v) => Math.round(v).toLocaleString('en-US');

export function dur(s) {
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.round((s % 3600) / 60);
  if (d) return h ? `${d} d ${h} h` : `${d} d`;
  if (h) return m ? `${h} h ${m} min` : `${h} h`;
  if (m) return `${m} min`;
  return `${s} s`;
}

const TZ = 'Europe/Amsterdam';
const fmtDay = new Intl.DateTimeFormat('en-GB', { timeZone: TZ, day: 'numeric', month: 'short' });
const fmtTime = new Intl.DateTimeFormat('en-GB', { timeZone: TZ, hour: '2-digit', minute: '2-digit', hour12: false });
const fmtHour = new Intl.DateTimeFormat('en-GB', { timeZone: TZ, hour: '2-digit', hour12: false });
export const day = (ts) => fmtDay.format(ts * 1000);
export const time = (ts) => fmtTime.format(ts * 1000);
export const when = (ts) => `${day(ts)}, ${time(ts)}`;
export const hourOf = (ts) => +fmtHour.format(ts * 1000) % 24;
export const year = (ts) => new Date(ts * 1000).getUTCFullYear();
/** CET or CEST at that moment, from the clock offset itself. */
export const zone = (ts) => (((hourOf(ts) - new Date(ts * 1000).getUTCHours() + 24) % 24) === 2 ? 'CEST' : 'CET');
export const date = (ts) => `${day(ts)} ${year(ts)}`;

const list = (names) => (names.length < 2 ? names[0] : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`);

/** How W&B's run state reads on a page. */
export const STATE = { running: 'Live', finished: 'Finished', crashed: 'Crashed', failed: 'Failed', killed: 'Stopped' };

/** Everything the pages say about round i of run R. */
export function reader(R) {
  const SITES = R.sites, last = R.n - 1;
  const name = (id) => SITES.find((s) => s.id === id).name;
  const present = (id, i) => R.tok[id][i] != null;
  const members = (i) => SITES.filter((s) => present(s.id, i)).map((s) => s.id);
  const lastSeen = (id, i) => { for (let k = i; k >= 0; k--) if (present(id, k)) return k; return -1; };
  const rounds = (id, i) => { let c = 0; for (let k = 0; k <= i; k++) if (present(id, k)) c++; return c; };
  const mtok = (v) => `${(v / 1e6).toFixed(2)}`;
  /* present tense only for the newest round of a run that is still going */
  const isNow = (i) => i === last && R.live;

  /** Headline of the overview. */
  function sentence(i) {
    const m = members(i).map(name), now = isNow(i);
    if (!m.length) return 'No site reported this round.';
    if (m.length === 1) return `${m[0]} ${now ? 'is' : 'was'} training alone.`;
    return `${list(m)} ${now ? 'are' : 'were'} training together.`;
  }

  /** Line under the status: which round the page is reading. */
  function stamp(i) {
    /* the newest round is read against the plan, so a run that stopped early does not look complete */
    const lead = i === last ? `${R.live ? 'Latest' : 'Last'} round, ${i + 1} of ${R.plan >= R.n ? `${grp(R.plan)} planned` : R.n}.` : `Round ${i + 1} of ${R.n}.`;
    return `${lead} ${date(R.ts[i])}, ${time(R.ts[i])} ${zone(R.ts[i])}.`;
  }
  const tag = (i) => `Round ${i + 1} · ${when(R.ts[i])}`;

  /** One site at round i: state is federated, solo or absent. */
  function site(id, i) {
    const now = isNow(i);
    if (present(id, i)) {
      const others = members(i).filter((x) => x !== id).map(name);
      const was = now ? 'Training' : 'Was training';
      return {
        state: others.length ? 'federated' : 'solo',
        label: R.drift[id][i] == null ? 'In this round' : `Drift ratio ${(R.drift[id][i] * 100).toFixed(4)} %`,
        value: mtok(R.tok[id][i]), unit: others.length ? `M of ${mtok(members(i).reduce((t, x) => t + R.tok[x][i], 0))} M tok this round` : 'M tok this round',
        line: others.length ? `${was} with ${list(others)}.` : `${was} alone.`,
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

  /* tokens a site has added up to and including round i: the sum of its logged rounds */
  const sums = {};
  function given(id, i) {
    if (!sums[id]) { let t = 0; sums[id] = R.tok[id].map((v) => (t += v || 0)); }
    return sums[id][i];
  }

  const val = (key, label, v, fmt, unit, why = 'Not logged') => (v == null ? { key, label, value: '', why } : { key, label, value: fmt(v), unit });

  /** The four readings of the overview. `why` replaces a value the source does not hold. */
  function readings(i) {
    return [
      val('loss', 'Train loss', R.loss[i], (v) => v.toFixed(3), 'nat'),
      val('eval', 'Eval loss', R.evl[i], (v) => v.toFixed(3), 'nat', 'Not evaluated'),
      val('tput', SITES.length > 1 ? 'Combined throughput' : 'Throughput', R.tput[i], grp, 'tok/s'),
      val('cum', 'Tokens trained', R.cum[i], (v) => (v / 1e9).toFixed(2), 'B tok'),
    ];
  }

  /** The readings of a site page: three beside its name, then what its hardware reported. */
  function siteReadings(id, i) {
    const p = present(id, i), why = p ? 'Not logged' : 'Absent', h = R.hw[id];
    const at = (a) => (p && a ? a[i] : null);
    /* a site's number is read against the total it is part of, when there is more than one site */
    const many = SITES.length > 1, all = members(i).reduce((t, x) => t + R.tok[x][i], 0);
    return [
      val('tok', 'Tokens this round', at(R.tok[id]), mtok, many && all ? `M of ${mtok(all)} M tok` : 'M tok', why),
      val('drift', 'Drift ratio', at(R.drift[id]), (v) => (v * 100).toFixed(4), '%', why),
      { key: 'rounds', label: 'Rounds taken part in', value: String(rounds(id, i)), unit: `of ${i + 1}` },
      val('given', 'Tokens contributed so far', given(id, i), (v) => (v / 1e9).toFixed(2), many && R.cum[i] != null ? `B of ${(R.cum[i] / 1e9).toFixed(2)} B tok` : 'B tok'),
      val('tps', 'Throughput', at(h.tps), grp, many && R.tput[i] != null ? `tok/s of ${grp(R.tput[i])}` : 'tok/s', why),
      val('tfl', 'Compute per rank', at(h.tfl), (v) => v.toFixed(1), 'TFLOP/s', why),
      val('mfu', 'Model FLOPs utilisation', at(h.mfu), (v) => v.toFixed(1), '%', why),
      val('mem', 'Peak GPU memory', at(h.mem), (v) => v.toFixed(1), 'GiB', why),
      val('watts', 'Power of one GPU', at(h.watts), grp, 'W', why),
      val('ranks', 'Ranks', at(h.ranks), String, 'ranks', why),
    ];
  }

  /** Training tab: what one optimiser step was made of. It changes when a site joins or leaves. */
  const few = ['no', 'one', 'two', 'three', 'four', 'five', 'six'];
  function batchSentence(i) {
    const m = members(i).length, b = R.gbs[i];
    if (b == null) return 'No batch size was logged this round.';
    return `Each step ${isNow(i) ? 'draws' : 'drew'} ${grp(b)} sequences from ${few[m] || m} ${m === 1 ? 'site' : 'sites'}.`;
  }
  function trainingReadings(i) {
    const m = SITES.filter((s) => present(s.id, i) && R.bs[s.id] && R.bs[s.id][i] != null);
    const [loss, evl] = readings(i);
    return [
      loss, evl,
      val('lr', 'Learning rate', R.lr[i], (v) => (v * 1e4).toFixed(2), '× 10⁻⁴'),
      val('split', 'Batch size by site', m.length ? m : null, (a) => a.map((s) => grp(R.bs[s.id][i])).join(' + '), m.length ? `seq, ${m.map((s) => s.name).join(' + ')}` : ''),
    ];
  }

  /** Hardware tab: what every site's machines reported with the round. */
  function speedSentence(i) {
    const m = members(i).map(name), now = isNow(i), v = R.tput[i];
    if (!m.length || v == null) return sentence(i);
    return `${list(m)} ${m.length === 1 ? (now ? 'is' : 'was') : (now ? 'are' : 'were')} processing ${grp(v)} tokens a second.`;
  }
  function hardwareReadings(i) {
    return SITES.flatMap((s) => {
      const p = present(s.id, i), why = p ? 'Not logged' : 'Absent in this round', h = R.hw[s.id], at = (a) => (p && a ? a[i] : null);
      return [
        val(`tps:${s.id}`, 'Throughput', at(h.tps), grp, 'tok/s', why),
        val(`tfl:${s.id}`, 'Compute per rank', at(h.tfl), (v) => v.toFixed(1), 'TFLOP/s', why),
        val(`mfu:${s.id}`, 'Model FLOPs utilisation', at(h.mfu), (v) => v.toFixed(1), '%', why),
        val(`watts:${s.id}`, 'Power of one GPU', at(h.watts), grp, 'W', why),
        val(`ranks:${s.id}`, 'Ranks', at(h.ranks), String, 'ranks', why),
      ];
    });
  }

  /** Dashboard: everything the run reported for round i. Nine readings for the run, then thirteen cells for every site. */
  function dashReadings(i) {
    const gap = i > 0 ? R.ts[i] - R.ts[i - 1] : 0;
    /* is it learning: the loss of this round against the lowest one up to here */
    const low = Math.min(...R.loss.slice(0, i + 1).filter((v) => v != null), Infinity);
    const m = SITES.filter((s) => present(s.id, i) && R.bs[s.id] && R.bs[s.id][i] != null);
    const out = [
      ...readings(i).map((r) => (r.key === 'tput' && r.label.startsWith('Combined') ? { ...r, label: 'Total throughput' } : r.key === 'loss' && !r.why ? { ...r, unit: R.loss[i] <= low ? 'nat, the lowest so far' : `nat, lowest ${low.toFixed(3)}` } : r)),
      val('lr', 'Site learning rate', R.lr[i], (v) => v.toExponential(2), ''),
      val('gbs', 'Global batch size', R.gbs[i], grp, m.length > 1 ? `seq, from ${m.length} sites` : 'seq'),
      /* the logged round time is shorter than the wait between two rounds, so the figure carries both */
      val('secs', 'Round time', R.secs ? R.secs[i] : null, (v) => (Math.round(v) / 60).toFixed(1), 'min'),
      i > 0 ? { key: 'gap', label: 'Round interval', value: gap < 3600 ? (gap / 60).toFixed(1) : dur(gap), unit: gap < 3600 ? 'min' : '' } : { key: 'gap', label: 'Round interval', value: '', why: 'First round' },
      /* how much is left: the plan is the sites' own schedule; the time is an estimate from the usual round time, and only while the run is live */
      val('left', 'Rounds left', R.plan ? Math.max(0, R.plan - (i + 1)) : null, grp, isNow(i) && R.plan > i + 1 ? `of ${grp(R.plan)}, about ${dur((R.plan - (i + 1)) * R.med)}` : i === last && !R.live && R.plan > i + 1 ? `of ${grp(R.plan)}, the run ended` : `of ${grp(R.plan)} planned`, 'No plan logged'),
    ];
    for (const s of SITES) {
      const p = present(s.id, i), h = R.hw[s.id], at = (a) => (p && a ? a[i] : null), k = `:${s.id}`;
      /* an absent site's column says so once, in its state cell; its other cells are a dash that screen readers hear as absent */
      const cell = (key, v, fmt) => (v == null ? { key: key + k, value: '', why: p ? 'not logged' : 'absent', quiet: !p } : { key: key + k, value: fmt(v), unit: '' });
      out.push(
        { key: `st${k}`, value: p ? 'In round' : lastSeen(s.id, i) < 0 ? 'Not joined' : 'Absent', unit: '' },
        cell('tok', at(R.tok[s.id]), mtok), cell('bs', at(R.bs[s.id]), grp), cell('drift', at(R.drift[s.id]), (v) => (v * 100).toFixed(4)),
        cell('tps', at(h.tps), grp), cell('tfl', at(h.tfl), (v) => v.toFixed(1)), cell('mfu', at(h.mfu), (v) => v.toFixed(1)),
        cell('watts', at(h.watts), grp), cell('mem', at(h.mem), (v) => v.toFixed(1)), cell('ranks', at(h.ranks), String),
        { key: `rounds${k}`, value: `${rounds(s.id, i)} of ${i + 1}`, unit: '' },
        lastSeen(s.id, i) < 0 ? { key: `last${k}`, value: '', why: 'not joined', quiet: true } : { key: `last${k}`, value: String(lastSeen(s.id, i) + 1), unit: '' },
        { key: `given${k}`, value: (given(s.id, i) / 1e9).toFixed(2), unit: '' },
      );
    }
    return out;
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
    if (focus === '@dash') { v.sentence = sentence(i); v.readings = dashReadings(i); if (R.loss[i] != null) v.tag = `${tag(i)} · loss ${R.loss[i].toFixed(3)}`; }
    else if (focus === '@training') { v.sentence = batchSentence(i); v.readings = trainingReadings(i); }
    else if (focus === '@hardware') { v.sentence = speedSentence(i); v.readings = hardwareReadings(i); }
    else if (focus) { v.lede = site(focus, i).line; v.readings = siteReadings(focus, i); } else { v.sentence = sentence(i); v.readings = readings(i); }
    for (const s of SITES) v.rows[s.id] = site(s.id, i);
    return v;
  }
  /** The same for a moment inside a stretch without rounds: nothing is carried over from its neighbours. */
  function gapView(g, f, focus) {
    const keys = view(last, focus).readings.map((r) => r.key);
    const row = { state: 'absent', label: 'No round logged', value: '', unit: '' };
    return {
      tag: `No round · ${when(R.t0 + f * (R.t1 - R.t0))}`,
      stamp: `Between round ${g.a + 1} and round ${g.a + 2}. No round for ${dur(g.s)}.`,
      sentence: 'No round was logged.', lede: 'No round was logged.',
      readings: keys.map((key) => ({ key, why: 'No round', quiet: key.includes(':') && !key.startsWith('st:') })), rows: Object.fromEntries(SITES.map((s) => [s.id, row])),
    };
  }

  return { last, name, present, members, rounds, sentence, stamp, tag, site, readings, siteReadings, trainingReadings, hardwareReadings, dashReadings, batchSentence, speedSentence, nearest, frac, gapAt, view, gapView };
}
