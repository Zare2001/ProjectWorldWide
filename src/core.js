/* Shared by the build (Node) and the page (browser). Every sentence and reading on a page is
   produced here, so the HTML the server sends and what the gauge writes later always agree. */

/* Hue belongs to the machine. W&B names an allocation of a machine "<machine>-<part>", such as lumi-b or frontier-a:
   it is written "<Machine> <PART>" in the machine's hue, and a B part takes the deeper shade of that hue, so two
   allocations of one machine in the same run stay apart. A machine nobody named yet keeps its id, in grey. */
const MACHINES = { lumi: ['LUMI', 'lumi'], snellius: ['Snellius', 'snellius'], frontier: ['Frontier', 'frontier'], etp: ['etp', 'etp'] };
const ORDER = Object.keys(MACHINES);
function machineOf(id) {
  const m = /^(.+?)[-_]([a-z0-9]{1,3})$/i.exec(id), whole = MACHINES[id.toLowerCase()] ? id.toLowerCase() : null;
  if (whole || !m) return { base: whole, part: '', raw: id };
  const base = MACHINES[m[1].toLowerCase()] ? m[1].toLowerCase() : null;
  return { base, part: m[2].toUpperCase(), raw: m[1] };
}
/** Sites of a run, in a fixed order, from the cluster ids W&B holds. */
export function siteList(ids) {
  const P = Object.fromEntries([...ids].map((id) => [id, machineOf(id)]));
  const rank = (id) => (P[id].base ? ORDER.indexOf(P[id].base) : ORDER.length);
  return [...ids].sort((a, b) => rank(a) - rank(b) || (a < b ? -1 : 1)).map((id) => {
    const p = P[id];
    if (!p.base) return { id, name: p.part ? `${p.raw} ${p.part}` : id, hue: 'other' };
    const [label, hue] = MACHINES[p.base];
    return { id, name: p.part ? `${label} ${p.part}` : label, hue: p.part === 'B' || p.part === '2' ? `${hue}2` : hue };
  });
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
  /* A live run that has sent no round for much longer than its usual interval is waiting: the latest round is then
     told in the past tense, and the headline says what the run is waiting for. The page sets this from its clock. */
  let stalled = !!R.stalled;
  const setStalled = (b) => { const was = stalled; stalled = !!b && !!R.live; return was !== stalled; };
  const isNow = (i) => i === last && R.live && !stalled;

  /** Headline of the overview. */
  function sentence(i) {
    const m = members(i).map(name), now = isNow(i);
    if (stalled && i === last) return m.length ? `Waiting for the next round from ${list(m)}.` : 'Waiting for the next round.';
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
  /* the gauge names its place on the axis it is on: the time of the round, or the tokens trained up to it */
  const tokText = (v) => `${(v / 1e9).toFixed(2)} B tok`;
  /* on the token axis a stretch without rounds is only a line: the rounds on either side of it say how long it was */
  const stopText = (i) => {
    if (axis !== 'tok' || !R.stops) return '';
    const then = R.stops.find((g) => g.a === i), after = R.stops.find((g) => g.a + 1 === i);
    return then ? ` · then no round for ${dur(then.s)}` : after ? ` · after ${dur(after.s)} with no round` : '';
  };
  const tag = (i) => `Round ${i + 1} · ${axis === 'tok' ? `${tokText(R.cum[i])} · ` : ''}${when(R.ts[i])}${stopText(i)}`;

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

  /* ---------- the corpus: where its blocks were when round i was logged ---------- */
  const CSTATES = ['com', 'pend', 'leased', 'unas', 'quar'];
  /** Block counts by state at round i, or null when the corpus server logged nothing near that round. */
  function corpusShare(i) {
    const c = R.corpus;
    if (!c || c.com[i] == null) return null;
    return Object.fromEntries(CSTATES.map((k) => [k, c[k][i] || 0]));
  }
  /** Pass, progress and the five block states for the run, then four cells for every site. */
  function corpusReadings(i) {
    const c = R.corpus;
    if (!c) return [];
    const why = R.ts[i] < c.from - 45 ? `Not logged before ${when(c.from)}` : 'Not logged at this round';
    const full = (a) => (a.every((x) => x != null) ? a : null);
    const out = [
      val('c:pass', 'Pass', c.pass[i], (v) => String(v + 1), c.passes ? `of ${c.passes}` : '', why),
      val('c:pp', 'Committed', c.pp[i], (v) => v.toFixed(1), '% of this pass', why),
      val('c:rp', 'Overall', c.rp[i], (v) => v.toFixed(1), c.passes ? `% of all ${c.passes} passes` : '% of all passes', why),
      ...CSTATES.map((k) => ({ ...val(`c:${k}`, k, c[k][i], grp, '', why), quiet: true })),
      val('c:at', 'Corpus log', c.at ? c.at[i] : null, when, c.now && i === last ? '· the latest row' : '· the row of this round', why),
    ];
    for (const s of SITES) {
      const x = c.sites[s.id], w = x ? why : 'Not in the corpus log', at = (a) => (x && a ? a[i] : null);
      out.push(
        { ...val(`cm:${s.id}`, 'Blocks committed, of granted', full([at(x && x.com), at(x && x.granted)]), ([a, b]) => `${grp(a)} of ${grp(b)}`, '', w), quiet: true },
        { ...val(`ch:${s.id}`, 'Blocks in hand', at(x && x.hand), grp, '', w), quiet: true },
        { ...val(`cl:${s.id}`, 'Blocks lost, blocks unmerged, leases expired', full([at(x && x.lost), at(x && x.unmerged), at(x && x.exp)]), (a) => a.map(grp).join(' · '), '', w), quiet: true },
        { ...val(`cs:${s.id}`, 'Blocks taken over from others, by others', full([at(x && x.by), at(x && x.from)]), (a) => a.map(grp).join(' · '), '', w), quiet: true },
      );
    }
    return out;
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
  /* Power. Newer training code samples every GPU through the round and adds them up; older code sent one
     reading of one GPU when the round was reported. A round says which of the two it carries. */
  const kw = (v) => (v / 1000).toFixed(1);
  /* power readings appear on every site of a run once any site in it has power measured while training */
  const newPower = () => SITES.some((q) => R.hw[q.id] && R.hw[q.id].wsite && R.hw[q.id].wsite.some((x) => x != null));
  function power(h, at, why) {
    const site = at(h.wsite), n = at(h.sens), old = why === 'Not logged' ? 'Not measured while training' : why;
    /* only power measured while the GPUs trained; a run with none shows no power at all */
    const by = at(h.wsrc) === 'wandb' ? ', W&B monitoring' : '';
    return newPower(h) ? [
      val('wsite', 'Power of the whole site', site, kw, n ? `kW from ${n} ${n === 1 ? 'sensor' : 'sensors'}${by}` : 'kW', old),
      val('wmax', 'Highest GPU reading', at(h.wmax), grp, `W${by}`, old),
    ] : [];
  }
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
      ...power(h, at, why),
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
        val(`watts:${s.id}`, 'Power', at(h.wsite), kw, at(h.wsrc) === 'wandb' ? 'kW, whole site, W&B' : 'kW, whole site', p ? 'Not measured while training' : why),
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
        cell('wsite', at(h.wsite), kw), cell('wmax', at(h.wmax), grp), cell('mem', at(h.mem), (v) => v.toFixed(1)), cell('ranks', at(h.ranks), String),
        { key: `rounds${k}`, value: `${rounds(s.id, i)} of ${i + 1}`, unit: '' },
        lastSeen(s.id, i) < 0 ? { key: `last${k}`, value: '', why: 'not joined', quiet: true } : { key: `last${k}`, value: String(lastSeen(s.id, i) + 1), unit: '' },
        { key: `given${k}`, value: (given(s.id, i) / 1e9).toFixed(2), unit: '' },
      );
    }
    return out;
  }

  /* The horizontal axis: time, or tokens trained. The token axis needs cumulative tokens that only grow.
     It starts where the first round started, so a stretch without rounds takes no room on it. */
  const tokOk = !!R.cum && R.cum.length === R.n && R.cum.every((v, i) => v != null && (i === 0 || v >= R.cum[i - 1]))
    && R.cum[last] > Math.max(0, R.cum[0] - SITES.reduce((a, s) => a + ((R.tok[s.id] && R.tok[s.id][0]) || 0), 0));
  const k0 = tokOk ? Math.max(0, R.cum[0] - SITES.reduce((a, s) => a + ((R.tok[s.id] && R.tok[s.id][0]) || 0), 0)) : 0;
  let axis = 'time';
  const setAxis = (a) => { axis = a === 'tok' && tokOk ? 'tok' : 'time'; return axis; };

  /** Round whose point is nearest to fraction f of the axis. */
  function nearest(f) {
    const tok = axis === 'tok', at = tok ? R.cum : R.ts, t = tok ? k0 + f * (R.cum[last] - k0) : R.t0 + f * (R.t1 - R.t0);
    let best = 0, d = Infinity;
    for (let i = 0; i < R.n; i++) { const e = Math.abs(at[i] - t); if (e < d) { d = e; best = i; } }
    return best;
  }
  const frac = (i) => (axis === 'tok' ? (R.cum[i] - k0) / (R.cum[last] - k0) : (R.ts[i] - R.t0) / (R.t1 - R.t0));

  /** The stretch without rounds that fraction f of the axis falls in, if any. */
  const gapAt = (f) => { if (axis === 'tok') return null; const t = R.t0 + f * (R.t1 - R.t0); return (R.gaps || []).find((g) => t > g.t0 && t < g.t1) || null; };

  /** Everything a page says for round i. `focus` is the site of a site page. */
  function view(i, focus) {
    const v = { tag: tag(i), stamp: stamp(i), rows: {} };
    if (focus === '@dash') { v.sentence = sentence(i); v.readings = dashReadings(i); if (R.loss[i] != null) v.tag = `${tag(i)} · loss ${R.loss[i].toFixed(3)}`; }
    else if (focus === '@training') { v.sentence = batchSentence(i); v.readings = trainingReadings(i); }
    else if (focus === '@hardware') { v.sentence = speedSentence(i); v.readings = hardwareReadings(i); }
    else if (focus) { v.lede = site(focus, i).line; v.readings = siteReadings(focus, i); } else { v.sentence = sentence(i); v.readings = readings(i); }
    for (const s of SITES) v.rows[s.id] = site(s.id, i);
    if (R.corpus) { v.readings = v.readings.concat(corpusReadings(i)); v.corpus = corpusShare(i); }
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

  return { setStalled, last, name, present, members, rounds, sentence, stamp, tag, site, readings, siteReadings, trainingReadings, hardwareReadings, dashReadings, batchSentence, speedSentence, corpusReadings, corpusShare, nearest, frac, setAxis, tokOk, k0, gapAt, view, gapView };
}
