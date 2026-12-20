"""Measure the optional per-request MTP policy on the same weights and warmed prompts."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from bench_suite import CASES, health, metrics, run_wave

def idle(base):
    h = health(base)
    return not (h['requests_running'] or h['requests_waiting'])

def measure(base,key,policy,limit):
    w = run_wave(base, [(key,CASES[key])], limit, 0., 1., speed_policy=policy)
    m,r=w['metrics'],w['requests'][0]
    assert m['requests_started_total']==1 and m['generation_tokens_total']==r['gen']==limit
    assert r['finish']=='length'
    adaptive=m['mtp_adaptive_rounds_total']
    active=m['mtp_speed_rounds_total']
    restricted=m['mtp_speed_limited_total']
    assert (active==adaptive if policy else active==0) and 0<=restricted<=active
    return dict(policy=policy, sha256=r['sha256'], gen=r['gen'], prompt=r['prompt'],
                cached=m['prompt_tokens_cached_total'], ttft=r['ttft'], max_gap=r['max_gap'],
                elapsed=r['elapsed'], decode_s=m['request_decode_seconds_sum'], stream_tps=r['decode_tps'],
                rounds=m['decode_rounds_total'],adaptive=adaptive,active=active,restricted=restricted,
                drafted=m['mtp_drafted_total'],accepted=m['mtp_accepted_total'])

def summarize(records,reference):
    result={}
    for key in CASES:
        pairs = [p for p in records if p['key']==key]
        if not pairs: continue
        baseline=[p['off'] for p in pairs]
        policy=[p['on'] for p in pairs]
        def tps(run):
            return (run['gen']-1)/run['decode_s']
        ratio=[tps(y)/tps(x) for x,y in zip(baseline,policy)]
        result[key]=dict(pairs=len(pairs),off=statistics.median(map(tps,baseline)),
            on=statistics.median(map(tps,policy)),median_delta_pct=100*(statistics.median(ratio)-1),
            wins=sum(y>1 for y in ratio),equal=sum(x['sha256']==y['sha256'] for x,y in zip(baseline,policy)),
            baseline_reference=sum(x['sha256']==reference[key] for x in baseline),
            policy_reference=sum(x['sha256']==reference[key] for x in policy),
            active=sum(x['active'] for x in policy),limited=sum(x['restricted'] for x in policy))
    if not records: return result
    off=sum(r['off']['decode_s'] for r in records)
    on=sum(r['on']['decode_s'] for r in records)
    tokens=sum(r['off']['gen']-1 for r in records)
    result['all']=dict(off=tokens/off,on=tokens/on,delta_pct=(off/on-1)*100,
                       total=len(records),wins=sum(r['wins'] for r in result.values()),
                       equal=sum(r['equal'] for r in result.values()))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',default='http://127.0.0.1:8888')
    parser.add_argument('--out',type=Path,default=Path('pairs.json'))
    parser.add_argument('--repeats',type=int,default=4)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    base=args.base
    assert args.repeats>0 and args.repeats%2==0
    assert 'mtp_speed_default' in metrics(base)
    cases=json.loads(Path(__file__).resolve().parents[2].joinpath("results/p25/7d.json").read_text())['results']
    reference={k:v for r in cases if r['name'].startswith('c1_greedy') for k,v in r['hashes'].items()}
    assert set(reference)==set(CASES)
    records=[]
    discarded=0
    if args.resume and args.out.exists():
        previous=json.loads(args.out.read_text())
        records=previous['records']
        discarded=previous['discarded']
        if any(r['index']>=args.repeats for r in records):
            raise ValueError('repeats smaller than existing record count')
    for i,key in enumerate(CASES):
        for j in range(args.repeats):
            if any(r['key']==key and r['index']==j for r in records):
                continue
            # Two passes in each order. Only compare fully cached requests.
            first=bool((i+j)%2)
            deadline=time.monotonic()+240
            warm_needed=(j==0 or args.resume)
            while time.monotonic()<deadline:
                if not idle(base):
                    time.sleep(2)
                    continue
                try:
                    if warm_needed:
                        measure(base,key,False,16)
                    pair={}
                    for policy in [first,not first]:
                        if not idle(base): raise RuntimeError('busy')
                        trial=measure(base,key,policy,128)
                        if trial['cached']!=trial['prompt']: raise RuntimeError('cache miss')
                        pair['on' if policy else 'off']=trial
                except RuntimeError as err:
                    discarded+=1
                    warm_needed=True
                    print('discard',key,j,err,flush=True)
                    time.sleep(1)
                    continue
                records.append(dict(key=key,index=j,on_first=first,**pair))
                summary=summarize(records,reference)
                args.out.write_text(json.dumps(dict(records=records,summary=summary,discarded=discarded),indent=2)+'\n')
                print(key,j,summary[key],flush=True)
                break
            else:
                raise SystemExit('No idle window')
    print(summarize(records,reference)['all'])

if __name__=='__main__': main()
