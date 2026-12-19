"""Recompute the table from complete waves only. No prompts or returned text in the data."""
import json, math, sys
from pathlib import Path
from statistics import median
def pct(x,q):return sorted(x)[math.ceil(len(x)*q)-1]
rows=[json.loads(line) for line in Path(sys.argv[1] if len(sys.argv)>1 else 'raw.jsonl').read_text().splitlines()]
summary=[]
seen=set()
for r in rows:
 key=tuple(r[k] for k in ('mode','c','rep','wave'))
 assert key not in seen
 seen.add(key)
 assert len(r['requests'])==r['metrics']['requests_started_total']==r['c']
 assert sum(x['gen'] for x in r['requests'])==r['metrics']['generation_tokens_total']
 assert sum(x['prompt'] for x in r['requests'])==r['metrics']['prompt_tokens_total']
 assert all(x['stream_s']==sorted(x['stream_s']) and x['last']<=x['elapsed'] for x in r['requests'])
 assert r['lanes']==2
def fold(mode,c,g):
 req=[x for w in g for x in w['requests']]
 times=[x['ttft'] for x in req]
 tt=[x['elapsed'] for x in req]
 d={k:sum(w['metrics'][k] for w in g) for k in g[0]['metrics']}
 wall=sum(w['wall'] for w in g)
 per=[(x['gen']-1)/(x['last']-x['ttft']) for x in req if x['last']>x['ttft']]
 n=d['generation_tokens_total']
 comp=d['prompt_tokens_total']-d['prompt_tokens_cached_total']
 return dict(mode=mode,c=c,requests=len(req),trials=len(req)//4,seconds_per_four=wall/(len(req)/4),wall_s=wall,
  end_to_end_tps=n/wall,stream_median_tps=median(per),ttft_median_s=median(times),ttft_p95_s=pct(times,.95),ttft_max_s=max(times),
  latency_median_s=median(tt),latency_max_s=max(tt),
  max_gap_s=max(b-a for x in req for a,b in zip(x['stream_s'],x['stream_s'][1:])),
  peak_running=max(x[1] for w in g for x in w['obs']),peak_waiting=max(x[2] for w in g for x in w['obs']),
  peak_decoding=max(x[3] for w in g for x in w['obs']),peak_prefill=max(x[4] for w in g for x in w['obs']),
  prefill_computed=comp,prefill_tps=comp/d['prefill_busy_seconds_total'] if d['prefill_busy_seconds_total'] else None,
  counters=d)
ref={x['case']:x['sha256'] for w in rows if w['rep']==0 and w['mode']=='greedy' and w['c']==1 for x in w['requests']}
for mode in ('greedy','sample','long'):
 for c in (1,2,4):
  g=[r for r in rows if r['mode']==mode and r['c']==c]
  ts=[]
  for rep in range(3):
   a=[w for w in g if w['rep']==rep]
   if len(a)==4//c:
    assert sorted(x['case'] for w in a for x in w['requests'])==['code','copy','en','fr']
    ts.append(a)
  if not ts:continue
  group=sum(ts,[])
  stats=fold(mode,c,group)
  stats['trial_tps']=[fold(mode,c,x)['end_to_end_tps'] for x in ts]
  if mode=='greedy':
   stats['same_as_C1_first']=sum(x['sha256']==ref[x['case']] for w in group for x in w['requests'])
  summary.append(stats)
  print(mode,c,'n',stats['requests'],'agg/flow/TTFTmed/max/e2e4',*[round(stats[k],3) for k in ('end_to_end_tps','stream_median_tps','ttft_median_s','ttft_max_s','seconds_per_four')], 'draft',int(stats['counters']['mtp_drafted_total']),'cached',int(stats['counters']['prompt_tokens_cached_total']),'matches',stats.get('same_as_C1_first','-'))
if len(rows)==49:
 assert len(summary)==9 and sum(s['requests'] for s in summary)==84
 Path('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
