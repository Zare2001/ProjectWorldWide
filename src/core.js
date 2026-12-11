/* Shared by the build (Node) and the page (browser). Every sentence and reading on a page is
   produced here, so the HTML the server sends and what the gauge writes later always agree. */

export const SITES = [
  { id: 'lumi', name: 'LUMI' },
  { id: 'snellius', name: 'Snellius' },
  { id: 'frontier', name: 'Frontier' },
];
export const siteName = (id) => SITES.find((s) => s.id === id).name;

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

const fmtDay = new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Amsterdam', day: 'numeric', month: 'short' });
const fmtTime = new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Amsterdam', hour: '2-digit', minute: '2-digit', hour12: false });
export const day = (ts) => fmtDay.format(ts * 1000);
export const time = (ts) => fmtTime.format(ts * 1000);
export const when = (ts) => `${day(ts)}, ${time(ts)}`;
const year = (ts) => new Date(ts * 1000).getUTCFullYear();

const list = (names) => (names.length < 2 ? names[0] : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`);

/** Everything the pages say about round i of run R. */
export function reader(R) {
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
