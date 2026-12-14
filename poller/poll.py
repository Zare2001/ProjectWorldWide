#!/usr/bin/env python3
"""Reads the aggregator runs of the W&B project and writes one compact file per run into data/.
Then rebuilds the site when something changed.

    python3 poller/poll.py            one pass
    python3 poller/poll.py --loop 60  keep going, one pass a minute

Only fields that W&B holds are written. A value W&B does not hold stays null."""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wb  # noqa: E402
import gpupower  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RUNS = os.path.join(DATA, 'runs')
CORPUS = os.path.join(DATA, 'corpus')
POWER = os.path.join(DATA, 'power')
SCHEMA = 4   # raise to refetch every run

LIST = '''query($e:String!,$p:String!,$c:String){ project(name:$p, entityName:$e){ runCount
  runs(first:100, after:$c, order:"-created_at"){ pageInfo{ hasNextPage endCursor }
    edges{ node{ name displayName state createdAt heartbeatAt historyLineCount } } } } }'''
KEYS = '''query($e:String!,$p:String!,$n:String!){ project(name:$p, entityName:$e){ run(name:$n){ historyKeys config } } }'''
CONF = '''query($e:String!,$p:String!,$n:String!){ project(name:$p, entityName:$e){ run(name:$n){ config } } }'''
HIST = '''query($e:String!,$p:String!,$n:String!,$a:Int64!,$b:Int64!,$s:Int!){ project(name:$p, entityName:$e){
  run(name:$n){ history(minStep:$a, maxStep:$b, samples:$s) } } }'''

RUN_FIELDS = {'round': 'round', 'ts': '_timestamp', 'loss': 'train/loss', 'evl': 'eval/loss',
              'tput': 'throughput/tokens_per_s_combined', 'cum': 'train/cum_tokens', 'step': 'train/step',
              'secs': 'train/round_seconds', 'total': 'train/tokens_this_round', 'gbs': 'train/global_batch_size',
              'gbt': 'train/global_batch_tokens', 'lr': 'train/lr', 'steps': 'train/steps_this_round'}
SITE_FIELDS = {'tok': 'tokens_this_round', 'drift': 'drift_ratio', 'tps': 'tokens_per_s', 'mfu': 'mfu_pct',
               'mem': 'peak_memory_gib', 'watts': 'power_watts', 'tfl': 'tflops_per_rank', 'ranks': 'dp_degree', 'bs': 'batch_size',
               # power from the newer training code: the round's mean per sensor, its highest reading, the site's sum
               'wmax': 'power_watts_max', 'wsite': 'power_watts_site', 'sens': 'power_sensors'}
# what a run page says about the aggregator itself, and what the worker runs say about the model they train
AGG_CONF = ['server_learning_rate', 'server_momentum', 'protocol', 'transport', 'num_rounds', 'round_timeout', 'min_clients', 'config']
WORKER_CONF = ['model.name', 'model.flavor', 'model.hf_assets_path', 'training.seq_len', 'training.dataset_path', 'training.dtype',
               'training.steps', 'training.max_norm', 'optimizer.name', 'optimizer.beta1', 'optimizer.beta2', 'optimizer.weight_decay',
               'lr_scheduler.decay_type', 'flower.wire_dtype']


# The corpus server (DARL) logs its own run, one row a minute: where every block of the corpus is, and what each site holds.
CORPUS_FIELDS = {'ts': '_timestamp', 'com': 'darl/committed', 'leased': 'darl/leased', 'pend': 'darl/pending', 'unas': 'darl/unassigned',
                 'quar': 'darl/quarantined', 'pass': 'darl/pass', 'pp': 'darl/pass_percent', 'done': 'darl/passes_done', 'rp': 'darl/run_percent',
                 'tokc': 'darl/tokens_committed', 'bps': 'darl/blocks_per_s', 'leases': 'darl/active_leases'}
CORPUS_SITE = {'granted': 'granted', 'com': 'committed', 'hand': 'in_hand', 'lost': 'lost', 'unmerged': 'unmerged', 'exp': 'expiries',
               'by': 'stolen_by', 'from': 'stolen_from', 'seen': 'seconds_since_seen'}
CORPUS_CONF = ['num_blocks', 'block_size', 'max_epochs', 'seq_len']   # never the address of the corpus server


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, separators=(',', ':'))
    os.replace(tmp, path)


def read(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def flat(o, pre=''):
    out = {}
    for k, x in o.items():
        if isinstance(x, dict) and set(x) <= {'value', 'desc'}:
            x = x.get('value')
        if isinstance(x, dict):
            out.update(flat(x, pre + k + '.'))
        else:
            out[pre + k] = x
    return out


def conf(text, keys):
    """The chosen settings of a run's W&B config. A path keeps only its last part: the rest names people and projects."""
    c = flat({k: x for k, x in json.loads(text or '{}').items() if not k.startswith('_')})
    return {k: (os.path.basename(c[k].rstrip('/')) if isinstance(c[k], str) and '/' in c[k] else c[k]) for k in keys if c.get(k) is not None}


def projects(cfg):
    """WANDB_PROJECT may name several projects, separated by commas. The first is the one in use now."""
    return [p.strip() for p in cfg['WANDB_PROJECT'].split(',') if p.strip()]


def list_runs(cfg, project):
    out, cursor, count = [], None, 0
    while True:
        p = wb.gql(LIST, {'e': cfg['WANDB_ENTITY'], 'p': project, 'c': cursor})['project']
        if p is None:
            raise RuntimeError(f'W&B: project {project} not found or not readable with this key')
        count = p['runCount']
        out += [e['node'] for e in p['runs']['edges']]
        if not p['runs']['pageInfo']['hasNextPage']:
            return out, count
        cursor = p['runs']['pageInfo']['endCursor']


def fetch(cfg, node):
    """Full history of one run, or the reason it is not an aggregator run with rounds."""
    v = {'e': cfg['WANDB_ENTITY'], 'p': node['project'], 'n': node['name']}
    got = wb.gql(KEYS, v)['project']['run']
    hk = got['historyKeys'] or {}
    keys = hk.get('keys') or {}
    sites = sorted(k.split('/')[1] for k in keys if k.startswith('cluster/') and k.endswith('/tokens_this_round'))
    if any(k.startswith('darl/') for k in keys):
        last, rows, a = int(hk.get('lastStep') or 0), [], 0
        while a <= last:
            h = wb.gql(HIST, dict(v, a=a, b=a + 2000, s=2000), timeout=90)['project']['run']['history']
            rows += [json.loads(x) for x in h]
            a += 2000
        rows = sorted((r for r in rows if r.get('_timestamp') is not None and r.get('darl/committed') is not None), key=lambda r: r['_timestamp'])
        col = lambda k: [r.get(k) for r in rows]
        c = {name: col(key) for name, key in CORPUS_FIELDS.items()}
        c['conf'] = conf(got['config'], CORPUS_CONF)
        ids = sorted(k.split('/')[1] for k in keys if k.startswith('darl/') and k.endswith('/granted') and k.count('/') == 2)
        c['sites'] = {s: {name: col(f'darl/{s}/{key}') for name, key in CORPUS_SITE.items()} for s in ids}
        return {'corpus': c}, 'corpus'
    if 'round' not in keys or not sites:
        if (node.get('displayName') or '').startswith('central'):
            return None, 'no rounds'   # an aggregator that has logged something, but no round yet
        return {'worker': conf(got['config'], WORKER_CONF)}, 'worker'
    last, rows, a = int(hk.get('lastStep') or 0), [], 0
    while a <= last:
        h = wb.gql(HIST, dict(v, a=a, b=a + 2000, s=2000), timeout=90)['project']['run']['history']
        rows += [json.loads(x) for x in h]
        a += 2000
    rows = sorted((r for r in rows if r.get('round') is not None and r.get('_timestamp') is not None), key=lambda r: r['_step'])
    if len(rows) < 2:
        return None, 'no rounds'
    if rows[-1]['_timestamp'] - rows[0]['_timestamp'] < len(rows):
        return None, 'backfilled'   # every round stamped in the same second: no timing to draw
    col = lambda k: [r.get(k) for r in rows]
    run = {name: col(key) for name, key in RUN_FIELDS.items()}
    run['conf'] = conf(got['config'], AGG_CONF)
    run['sites'] = {s: {name: col(f'cluster/{s}/{key}') for name, key in SITE_FIELDS.items()} for s in sites}
    return run, None


def one_pass(cfg):
    now = int(time.time())
    index = read(os.path.join(DATA, 'index.json'), {}) or {}
    known = {r['id']: r for r in index.get('runs', [])} if index.get('schema') == SCHEMA else {}
    workers = (read(os.path.join(DATA, 'workers.json'), {}) or {}) if known else {}
    nodes, count = [], 0
    for p in projects(cfg):
        ns, c = list_runs(cfg, p)
        nodes += [dict(n, project=p) for n in ns]
        count += c
    runs, changed = [], False
    for node in nodes:
        rid, old = node['name'], known.get(node['name'])
        meta = {'id': rid, 'project': node['project'], 'name': node['displayName'], 'state': node['state'], 'created': node['createdAt'],
                'heartbeat': node['heartbeatAt'], 'rows': node['historyLineCount']}
        same = old and old['rows'] == meta['rows'] and old['state'] == meta['state'] and old.get('project', meta['project']) == meta['project']
        if same and (old.get('skip') or os.path.exists(os.path.join(RUNS, rid + '.json'))):
            meta['skip'] = old.get('skip')
        elif not node['historyLineCount']:
            meta['skip'] = 'no rounds'
            changed = changed or not same
        else:
            run, why = fetch(cfg, node)
            meta['skip'] = why
            if run and why == 'worker':
                workers[rid] = run['worker']
            elif run and why == 'corpus':
                workers.pop(rid, None)
                write(os.path.join(CORPUS, rid + '.json'), dict(run['corpus'], **{k: meta[k] for k in ('id', 'project', 'name', 'state', 'created', 'heartbeat')}))
            else:
                workers.pop(rid, None)   # an aggregator that was read before it had rounds is no worker
                if run:
                    write(os.path.join(RUNS, rid + '.json'), dict(run, **{k: meta[k] for k in ('id', 'name', 'state', 'created', 'heartbeat')}))
            changed = True
        if old and old.get('heartbeat') != meta['heartbeat'] and meta['state'] == 'running':
            pass   # a heartbeat alone does not change a page
        runs.append(meta)
    if set(known) != {r['id'] for r in runs}:
        changed = True
    write(os.path.join(DATA, 'workers.json'), {k: v for k, v in workers.items() if k in {r['id'] for r in runs}})
    # power while training, from W&B's GPU monitoring of the workers, for rounds whose training code did not send it
    try:
        fresh = gpupower.refresh(cfg, DATA, [r for r in runs if r.get('skip') == 'worker'])
    except Exception as e:  # the monitor samples are an extra: a failed read keeps the last ones and the pages go on
        print('GPU samples not read:', type(e).__name__, str(e)[:200], flush=True)
        fresh = False
    if fresh or changed or not os.path.isdir(POWER):
        for r in runs:
            if not r.get('skip') and os.path.exists(os.path.join(RUNS, r['id'] + '.json')):
                p = gpupower.rounds(DATA, read(os.path.join(RUNS, r['id'] + '.json'), {}) or {})
                if p != read(os.path.join(POWER, r['id'] + '.json')):
                    write(os.path.join(POWER, r['id'] + '.json'), p)
                    changed = True
    write(os.path.join(DATA, 'index.json'), {'schema': SCHEMA, 'project': ', '.join(projects(cfg)), 'projects': projects(cfg), 'count': count, 'runs': runs})
    return changed, now


def feed(ok, at, error=None):
    """What the open pages poll: when W&B was last read, and whether that read worked."""
    prev = read(os.path.join(DATA, 'feed.json'), {}) or {}
    f = {'read_at': at if ok else prev.get('read_at'), 'tried_at': at, 'ok': ok, 'error': error, 'build': prev.get('build')}
    write(os.path.join(DATA, 'feed.json'), f)
    return f


def build():
    r = subprocess.run(['node', os.path.join(ROOT, 'build.mjs')], cwd=ROOT, capture_output=True, text=True, timeout=300)
    print((r.stdout or r.stderr).strip()[-400:], flush=True)
    return r.returncode == 0


def publish_feed():
    """Copy the feed beside the pages without a rebuild."""
    src, dst = os.path.join(DATA, 'feed.json'), os.path.join(ROOT, 'dist', 'feed.json')
    if os.path.isdir(os.path.dirname(dst)):
        write(dst, read(src, {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--loop', type=int, default=0, help='seconds between passes; 0 runs once')
    ap.add_argument('--no-build', action='store_true')
    a = ap.parse_args()
    first = True
    while True:
        at = int(time.time())
        try:
            changed, at = one_pass(wb.settings())
            feed(True, at)
            if (changed or first) and not a.no_build:
                build()
            publish_feed()
            print(time.strftime('%H:%M:%S'), 'read W&B,', 'changed' if changed else 'no change', flush=True)
        except Exception as e:  # network, W&B or a malformed row: say so on the page, try again next pass
            feed(False, at, str(e)[:200])
            publish_feed()
            print(time.strftime('%H:%M:%S'), 'failed:', str(e)[:200], flush=True)
        first = False
        if not a.loop:
            return
        time.sleep(a.loop)


if __name__ == '__main__':
    main()
