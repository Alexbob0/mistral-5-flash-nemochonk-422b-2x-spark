"""Measure four fixed requests per trial on the production agent API. Standard library only."""
import concurrent.futures as cf, hashlib, json, statistics, sys, threading, time, urllib.request as http
from pathlib import Path
from datetime import datetime
now=time.perf_counter
base='http://127.0.0.1:8888'
cases=dict(fr='Décris en détail le cycle de vie des abeilles en 400 mots.',en='Explain how a compiler optimizes loops, with three examples. Use 400 words.',code='Implement a complete LRU cache with type hints, tests and docstrings in Python.',copy='Output this Python file verbatim and then add one test.\n'+''.join(f'def square_{i}(x):\n    return (x + {i}) ** 2\n\n' for i in range(12)))
def get(path):
 with http.urlopen(base+path,timeout=8) as r:return r.read()
def metrics():
 return {k[11:]:float(v) for line in get('/metrics').decode().splitlines() if line.startswith('tensorfold:') for k,v in [line.split()]}
def health():
 h=json.loads(get('/health'))
 assert 'dgx-spark' in h['model_ids'] and h['status']=='ok' and not h['warming']
 return h
def call(item,sync,mode):
 key,prompt=item
 body=dict(model='dgx-spark',messages=[dict(role='user',content=prompt)],stream=True,max_tokens=128 if mode!='long' else 32,enable_thinking=False,temperature=0.7 if mode=='sample' else 0.,top_p=0.95 if mode=='sample' else 1.,seed=42)
 req=http.Request(base+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
 sync.wait(10)
 t=now()
 times=[];result=hashlib.sha256();done=False;u=None;reason=None
 with http.urlopen(req,timeout=500) as r:
  for line in r:
   if not line.startswith(b'data: '):continue
   if line.strip()==b'data: [DONE]':
    done=True;break
   x=json.loads(line[6:])
   assert x['model']=='dgx-spark'
   ch=x['choices'][0]
   txt=ch['delta'].get('content','')
   if txt:
    times.append(now()-t)
    result.update(txt.encode())
   if 'usage' in x:u=x['usage'];reason=ch['finish_reason']
 dt=now()-t
 assert done and u and times and reason in ('length','stop')
 return dict(case=key,start=t,elapsed=dt,ttft=times[0],last=times[-1],stream_s=times,gen=u['completion_tokens'],prompt=u['prompt_tokens'],finish=reason,sha256=result.hexdigest())
class Busy(Exception):pass
def wave(items,mode,c,rep,idx):
 h=health()
 if h['requests_running'] or h['requests_waiting']:raise Busy('other work active')
 before=metrics();sync=threading.Barrier(c);obs=[];stamp=datetime.now().astimezone().isoformat()
 with cf.ThreadPoolExecutor(c) as pool:
  tasks=[pool.submit(call,item,sync,mode) for item in items]
  while not all(x.done() for x in tasks):
   h=health()
   row=[h['requests_running'],h['requests_waiting'],h['streams']['decoding'],h['streams']['prefilling']]
   if not obs or row!=obs[-1][1:]:obs.append([now(),*row])
   time.sleep(.05)
  results=[x.result() for x in tasks]
 after=metrics();start=min(r['start'] for r in results)
 for r in results:r['start']-=start
 for x in obs:x[0]-=start
 keys=['requests_started_total','generation_tokens_total','prompt_tokens_total','prompt_tokens_cached_total','request_prefill_seconds_sum','request_decode_seconds_sum','decode_rounds_total','mtp_drafted_total','mtp_accepted_total','prefill_busy_seconds_total']
 d={k:after[k]-before[k] for k in keys}
 if not (d['requests_started_total']==c and d['prompt_tokens_total']==sum(x['prompt'] for x in results) and d['generation_tokens_total']==sum(x['gen'] for x in results)):raise Busy('mixed counters')
 wall=max(r['start']+r['elapsed'] for r in results)
 return dict(time=stamp,mode=mode,c=c,rep=rep,wave=idx,lanes=h['lanes'],wall=wall,metrics=d,obs=obs,requests=results)
def main():
 output=Path(sys.argv[1])
 seen=set()
 if output.exists():
  for line in output.read_text().splitlines():
   w=json.loads(line)
   seen.add((w['mode'],w['rep'],w['c'],w['wave']))
 with output.open('a') as out:
  for mode in sys.argv[2:] or ['greedy','sample','long']:
   assert mode in ('greedy','sample','long')
   for rep,order in enumerate([(1,2,4),(2,4,1),(4,1,2)][:1 if mode=='long' else 3]):
    for c in order:
     items=list(cases.items())
     if mode=='long':items=[(k,'Reference '+k+'. Ignore the filler below.\n'+(' hello'*12400)+'\n'+v) for k,v in items]
     for idx in range(0,len(items),c):
      if (mode,rep,c,idx//c) in seen:continue
      while True:
       try:
        w=wave(items[idx:idx+c],mode,c,rep,idx//c)
        break
       except Busy as e:
        print(datetime.now().isoformat(),str(e),mode,rep,c,idx,'retry after idle',flush=True)
        while True:
         time.sleep(6)
         h=health()
         if not h['requests_running'] and not h['requests_waiting']:break
      print(json.dumps(w),file=out,flush=True)
      print(w['time'],mode,rep,c,idx,round(w['wall'],2),w['metrics']['generation_tokens_total'],w['metrics']['prompt_tokens_cached_total'],flush=True)
if __name__=='__main__':main()
