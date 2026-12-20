"""Warm sampled snapshots, mixed B2->B1 streaming, repeated C2 sampling. No client text saved."""
import argparse, json, statistics, sys
from pathlib import Path
from bench_suite import run_wave,reset_slots,summarize_wave,CASES
parser=argparse.ArgumentParser()
parser.add_argument('--base', default='http://127.0.0.1:8888')
parser.add_argument('--out',required=True)
parser.add_argument('--expect-seed',action='store_true')
args=parser.parse_args()
def run(name,items,n,temp,seed=4213):
    wave=run_wave(args.base,items,n,temp,0.95 if temp else 1.0,seed)
    assert wave['metrics']['requests_started_total']==len(items)
    return summarize_wave(name,wave)
reset_slots(args.base,'nano-probe')
prompt=[('seed','Invent a list of unusual place names and their origin. '+('Use precise details. '*24))]
cold,warm,other=[run(label,prompt,48,0.9,seed) for label,seed in [('cold',4213),('warm',4213),('changed',4214)]]
assert cold['cached']==0 and warm['cached']==other['cached']==cold['prompt']
repeat=cold['hashes']==warm['hashes']
changed=other['hashes']!=warm['hashes']
paired=[run(f'pair{i}',list(CASES.items())[:2],96,0.7) for i in range(3)]
# Early EOS on the short task should leave one slot decoding.
mixed=run('transition',[('short','Reply only with the number 391.'),('code',CASES['code'])],128,0.)
result=dict(cache=[cold,warm,other],same_seed_matches=repeat,changed_seed_differs=changed,
            c2_median=statistics.median(w['agg_tok_s'] for w in paired),pairs=paired,mixed=mixed)
Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
if args.expect_seed and not (repeat and changed):
    raise SystemExit('Sampled reuse test failed')
