"""Power while training, for rounds whose training code did not report it.

The older training code sent one reading of one GPU when the round was reported. At that moment the
site is waiting for the merge and its GPUs are idle, so the figure says nothing about training. W&B's
own system monitor, though, samples every GPU on the node of the process that logs (rank 0) every
15 s or faster, and every worker run carries those samples. From them:

* the GPUs that trained are the ones that were busy over the run (an idle GPU on a shared node is not
  part of the site);
* a sample counts only when those GPUs were busy, so pauses for the merge, a checkpoint or a restart
  are left out;
* a sensor is a GPU whose power reads above zero: on an MI250X the second GCD of a card reads 0 and
  the card's power sits on the first, so a card is counted once.

Only one node is monitored, so a site with more ranks than GPUs on that node is left out rather than
undercounted.

Per worker run the samples are cached in data/gpu/<run id>.json; per aggregator run the rounds go to
data/power/<run id>.json, aligned with its rounds. The build prefers the training code's own figures
and uses these where the code has none.
"""

from __future__ import annotations

import json
import os
import re
import time

import wb

EV = '''query($e:String!,$p:String!,$n:String!){ project(name:$p, entityName:$e){ run(name:$n){ config events(samples: 50000) } } }'''
BUSY_RUN = 20.0      # % utilisation, at the 90th percentile of the run, that marks a GPU the site trained on
BUSY_NOW = 50.0      # % mean utilisation of those GPUs that marks a sample as training
KEY = re.compile(r'^system\.gpu\.(\d+)\.(powerWatts|gpu)$')


def site_of(config_text: str) -> str | None:
    """The site id the worker trained as: its DARL cluster id, else its site. Names only."""
    try:
        c = json.loads(config_text or '{}')
    except ValueError:
        return None
    darl = c.get('darl', {})
    darl = darl.get('value', darl) if isinstance(darl, dict) else {}
    for k in ('cluster_id', 'site'):
        v = darl.get(k) if isinstance(darl, dict) else None
        if isinstance(v, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,40}', v or ''):
            return v
    return None


def p90(xs: list) -> float:
    xs = sorted(xs)
    return xs[int(len(xs) * 0.9)] if xs else 0.0


def summarise(rows: list[dict]) -> dict:
    """Training samples of one worker run: [t, site watts, highest GPU watts], and which GPUs counted."""
    per: dict[int, dict[str, list]] = {}
    for r in rows:
        for k, v in r.items():
            m = KEY.match(k)
            if m and isinstance(v, (int, float)):
                per.setdefault(int(m.group(1)), {'powerWatts': [], 'gpu': []})[m.group(2)].append(v)
    seen = sorted(per)
    # the 90th percentile, not the median: a worker that waited most of its run (a late join, the other
    # site's round) still trained, and its median is 0
    train = [g for g in seen if per[g]['gpu'] and p90(per[g]['gpu']) >= BUSY_RUN]
    sensors = [g for g in train if per[g]['powerWatts'] and p90(per[g]['powerWatts']) > 0]
    out = []
    for r in rows:
        t = r.get('_timestamp')
        util = [r.get(f'system.gpu.{g}.gpu') for g in train]
        watts = [r.get(f'system.gpu.{g}.powerWatts') for g in sensors]
        if t is None or not train or not sensors or any(u is None for u in util) or any(w is None for w in watts):
            continue
        if sum(util) / len(util) < BUSY_NOW:
            continue
        out.append([round(t, 1), round(sum(watts), 1), round(max(watts), 1)])
    out.sort()
    return {'seen': len(seen), 'train': len(train), 'sensors': len(sensors), 'samples': out}


def refresh(cfg: dict, data: str, workers: list[dict]) -> bool:
    """Fetch the GPU samples of worker runs that are new or still running. True if anything changed."""
    folder = os.path.join(data, 'gpu')
    os.makedirs(folder, exist_ok=True)
    changed = False
    for node in workers:
        path = os.path.join(folder, node['id'] + '.json')
        old = None
        try:
            with open(path) as f:
                old = json.load(f)
        except (OSError, ValueError):
            pass
        if old and old.get('state') == node['state'] and old.get('heartbeat') == node['heartbeat']:
            continue
        if old and node['state'] == 'running' and time.time() - old.get('fetched', 0) < 300:
            continue   # a running worker is read at most every five minutes
        got = wb.gql(EV, {'e': cfg['WANDB_ENTITY'], 'p': node['project'], 'n': node['id']}, timeout=120)['project']['run']
        rows = [json.loads(x) for x in (got.get('events') or [])]
        s = summarise(rows)
        s.update(site=site_of(got.get('config')), state=node['state'], heartbeat=node['heartbeat'], fetched=int(time.time()))
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(s, f, separators=(',', ':'))
        os.replace(tmp, path)
        changed = True
    return changed


def rounds(data: str, run: dict) -> dict:
    """Whole-site power, highest GPU reading and sensors per round of one aggregator run, from the cache."""
    folder = os.path.join(data, 'gpu')
    by_site: dict[str, list[dict]] = {}
    for name in os.listdir(folder) if os.path.isdir(folder) else []:
        try:
            with open(os.path.join(folder, name)) as f:
                w = json.load(f)
        except (OSError, ValueError):
            continue
        if w.get('site') and w.get('samples'):
            by_site.setdefault(w['site'], []).append(w)
    ts = run.get('ts') or []
    n = len(ts)
    gaps = sorted(b - a for a, b in zip(ts, ts[1:]) if a is not None and b is not None)
    med = gaps[len(gaps) // 2] if gaps else 600
    out = {}
    for sid, s in (run.get('sites') or {}).items():
        site_w, site_m, site_n = [None] * n, [None] * n, [None] * n
        sources = by_site.get(sid, [])
        if not sources:
            continue
        for i in range(n):
            if ts[i] is None or (s.get('tok') or [None] * n)[i] is None:
                continue
            ranks = (s.get('ranks') or [None] * n)[i]
            start = ts[i - 1] if i > 0 and ts[i - 1] is not None else ts[i] - med
            start = max(start, ts[i] - 3 * med)
            pick, sens = [], None
            for w in sources:
                if ranks and w['seen'] < ranks:
                    continue   # more ranks than GPUs on the monitored node: the rest of the site is not in these samples
                got = [x for x in w['samples'] if start < x[0] <= ts[i]]
                if got:
                    pick += got
                    sens = w['sensors']
            if pick:
                site_w[i] = round(sum(x[1] for x in pick) / len(pick), 1)
                site_m[i] = round(max(x[2] for x in pick), 1)
                site_n[i] = sens
        if any(v is not None for v in site_w):
            out[sid] = {'wsite': site_w, 'wmax': site_m, 'sens': site_n}
    return out
