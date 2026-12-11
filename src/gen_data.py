import json, sys, csv, re, math, dataclasses
R='/data/gui/ProjectWorldWide'
sys.path.insert(0, R+'/src')
from pww.plan import inputs as io
fx=json.load(open(R+'/tests/fixtures/plan/two-site.json'))
sc=json.load(open(R+'/tests/fixtures/scanner_snapshot.json'))
plan=json.load(open(sys.argv[1]))
cap=fx['_captured_at']
D={'captured_at':cap,'scanner_source':fx['_source'],'darl_url':fx['darl']['url']}
# --- scanner
D['clusters']=fx['clusters']['clusters']
D['healthz']=fx['healthz']
D['overview']=[{k:r[k] for k in ('cluster','shape','args','collected_at','age_sec','ok','estimated_wait_sec','partition','used_ratio','used_ratio_n_jobs','used_ratio_window_hours')} for r in fx['overview']['rows']]
D['probes']=[[r['cluster'],r['name'],r['collected_at'],r['estimated_wait_sec'],1 if r['ok'] else 0] for r in sorted(fx['probes']['rows'],key=lambda r:r['collected_at'])]
D['usage']=[[r['cluster'],r['partition'],r['collected_at'],r['used_ratio'],r['n_jobs']] for r in sorted(sc['usage']['rows'],key=lambda r:r['collected_at'])]
waits=[]
def devices(args):
    m=re.search(r'--gpus=(\d+)',args)
    if m: return int(m.group(1)),1
    n=re.search(r'-N (\d+)',args); g=re.search(r'--gpus-per-node (\d+)',args)
    nn=int(n.group(1)) if n else 1
    return nn*int(g.group(1)),nn
for c in ('lumi','snellius'):
    pr=[r for r in fx['probes']['rows'] if r['cluster']==c]; us=[r for r in fx['usage']['rows'] if r['cluster']==c]
    shapes,w,ex=io.build_shapes(c,pr,us,now=cap)
    names=sorted({r['name'] for r in pr})
    for n in names:
        hist=sorted([r for r in pr if r['name']==n],key=lambda r:r['collected_at']); new=hist[-1]
        dev,nodes=devices(new['args']); t=io.parse_slurm_time(re.search(r'-t (\S+)',new['args']).group(1))
        part=re.search(r'-p (\S+)',new['args']).group(1)
        if n in w:
            e=w[n]; d=dict(p50_raw_s=e.p50_raw_s,p90_raw_s=e.p90_raw_s,p50_eff_s=e.p50_eff_s,p90_eff_s=e.p90_eff_s,samples=e.samples,probe_age_s=e.probe_age_s,used_ratio=e.used_ratio,discounted=e.discounted,probed_by_user=e.probed_by_user,ok=e.ok,planner='admitted')
        else:
            s=[float(r['estimated_wait_sec']) for r in hist if r['ok'] and r['estimated_wait_sec'] is not None]
            u=max([x for x in us if x['partition']==new['placed_partition']],key=lambda x:x['collected_at'],default=None)
            ur=u['used_ratio'] if u else None
            p50,p90=io._percentile(s,.5),io._percentile(s,.9)
            d=dict(p50_raw_s=p50,p90_raw_s=p90,p50_eff_s=io._discount(p50,ur,.5),p90_eff_s=io._discount(p90,ur,.5),samples=len(s),probe_age_s=cap-new['collected_at'],used_ratio=ur,discounted=ur is not None and 0<ur<=1,probed_by_user=new['probed_by_user'],ok=bool(new['ok']),planner='unparseable_shape')
        d.update(cluster=c,name=n,args=new['args'],partition=part,devices=dev,nodes=nodes,walltime_s=t,collected_at=new['collected_at'])
        waits.append(d)
D['waits']=waits
D['probe_config']={}
for c in ('lumi','snellius'):
    cfg=json.load(open(f'{R}/configs/slurm_probe/{c}.json'))
    D['probe_config'][c]=[]
    for s in cfg['shapes']:
        a=' '.join(s['args']); dev,nodes=devices(a)
        D['probe_config'][c].append({'name':s['name'],'args':a,'partition':re.search(r'-p (\S+)',a).group(1),'devices':dev,'nodes':nodes,'walltime_s':io.parse_slurm_time(re.search(r'-t (\S+)',a).group(1))})
# --- darl
D['darl_status']=fx['darl']['status']
# --- registry
reg={}
for line in open(R+'/configs/site_throughput.env'):
    m=re.match(r'^(PWW_(?:TPUT|BATCH)_[A-Z0-9_]+)=([\d.]+)',line)
    if m: reg[m.group(1)]=float(m.group(2))
D['registry']=reg
D['throughput_fixture']=fx['throughput']
# --- planner
t=plan['timeline']
D['plan']={'describe':plan['derived']['describe'],'config':{k:plan['config'][k] for k in ('alpha','horizon_s','inner_steps','num_rounds','wait_quantile','discount_strength','max_probe_age_s','balance')},
 'alpha_star':plan['alpha_star'],'recommended_num_rounds':plan['recommended_num_rounds'],'score':plan['score'],
 'derived':{k:plan['derived'][k] for k in ('darl_exhausted_h','first_federated_h','idle_fraction','run_end_h','tokens_per_gpu_hour','per_site','rankable')},
 'links':t['links'],'intervals':t['intervals'],'ledgers':t['ledgers'],'run_end_s':t['run_end_s'],'first_federated_s':t['first_federated_s'],'last_federated_s':t['last_federated_s'],
 'selection':[{'site':s['site'],'begin_s':s['begin_s'],'chain':s['chain'],'lanes':s['lanes'],'links_per_lane':s['links_per_lane'],'shape':s['candidate']['shape'],'geometry':s['candidate']['geometry'],'startup_s':s['candidate']['startup_s'],'overhead_s':s['candidate']['overhead_s'],'overhead_quality':s['candidate']['overhead_quality']} for s in plan['selection']],
 'exclusions':[{'code':e['code'],'subject':e['subject']} for e in plan['exclusions']]}
# --- W&B export (local, not a fixture)
rows=list(csv.DictReader(open('/data/gui/3site-http-wandb-history.csv')))
cols=list(rows[0].keys())
def num(v):
    if v=='' or v is None: return None
    f=float(v); return int(f) if f==int(f) and abs(f)<1e15 and 'e' not in v.lower() and '.' not in v.rstrip('0').rstrip('.') else float(f'{f:.6g}')
wb={c:[num(r[c]) for r in rows] for c in cols}
wb['_timestamp']=[round(float(r['_timestamp'])) for r in rows]
D['wandb']={'run':'central-aggregator','file':'3site-http-wandb-history.csv','rows':len(rows),'history':wb}
# --- DARL on-disk snapshot (local, lease specimen)
ds=json.load(open('/data/gui/twosite-lumi-darl-snapshot.json'))
cnt={0:0,1:0,2:0,3:0}
for st,n in ds['state_rle']: cnt[st]+=n
D['darl_local']={'file':'twosite-lumi-darl-snapshot.json','saved_at':ds['saved_at'],'num_blocks':ds['num_blocks'],'unassigned':cnt[0],'leased':cnt[1],'committed':cnt[2],'quarantined':ds['quarantined'],'active_leases':len(ds['leases']),'leases':[{'cluster':l['cluster'],'start':l['start'],'end':l['end']} for l in ds['leases']],'clusters':{k:{'blocks_committed':v['blocks_committed'],'blocks_lost':v['blocks_lost'],'ranks':v['ranks'],'last_seen':v['last_seen']} for k,v in ds['clusters'].items()}}
# --- sinfo quoted in README (measured 2026-08-12, not a fixture)
D['sinfo_readme']={'measured':'2026-08-12','source':'README.md "Partitions"','rows':[['lumi','dev-g',15,34,49],['lumi','small-g',195,1,199],['lumi','standard-g',2663,25,2728]]}
json.dump(D,open(sys.argv[2],'w'),separators=(',',':'))
print(len(json.dumps(D,separators=(',',':'))))
for w_ in waits: print(w_['cluster'],w_['name'],w_['partition'],w_['devices'],w_['walltime_s'],round(w_['p50_raw_s']),round(w_['p50_eff_s']),w_['samples'],w_['probe_age_s'],w_['discounted'],w_['planner'])
print(reg); print(D['darl_local']); print(cnt)
