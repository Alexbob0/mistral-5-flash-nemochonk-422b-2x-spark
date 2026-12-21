"""Reproducible client-side study of synthetic agent traffic. Never executes tools."""
import argparse, concurrent.futures as cf, hashlib, json, statistics, threading, time, urllib.request as http, urllib.error, random, re, sys, os, math
from pathlib import Path
from time import perf_counter as clock
def get(path):
    with http.urlopen(base+'/'+path,timeout=10) as r: return r.read()
def metrics():
    return {k:float(v) for k,v in re.findall(r'^tensorfold:([a-z0-9_]+) ([.0-9e+-]+)$',get('metrics').decode(),re.M)}
def sha(x): return hashlib.sha256(x.encode()).hexdigest()[:16]
def q(x,p):
    return round(sorted(x)[max(0,math.ceil(p*len(x))-1)],5) if x else None
def run(body,barrier=None,delay=0):
    raw=json.dumps(body,ensure_ascii=False,separators=(',',':'))
    req=http.Request(base+'/v1/chat/completions',raw.encode(),{'Content-Type':'application/json'})
    if barrier: barrier.wait(15)
    if delay: time.sleep(delay)
    t0=clock()
    content=[];thinking=[];pings=[];events=[];ds={};times=[];finish=None;calls={};usage={};net=[]
    try:
        rsp=http.urlopen(req,timeout=args.timeout)
    except urllib.error.HTTPError as e: raise RuntimeError(e.code,e.read()[:512])
    headers=clock()-t0
    with rsp as r:
        for line in r:
            now=clock()-t0
            if line.strip(): net.append(now)
            if line.startswith(b':'): pings.append(round(now,4))
            if not line.startswith(b'data:'): continue
            if line[5:].strip()==b'[DONE]':break
            event=json.loads(line[5:])
            if 'error' in event: raise ValueError(event['error'])
            if event.get('usage'): usage=event['usage']
            if 'tensorfold' in event:ds=event['tensorfold']
            for c in event['choices']:
                events.append(now)
                d=c.get('delta',{})
                if d.get('content'):content.append(d['content'])
                if d.get('reasoning_content'):thinking.append(d['reasoning_content'])
                for call in d.get('tool_calls') or []:
                    f=call.get('function',{})
                    rec=calls.setdefault(call.get('index',0),['',''])
                    rec[0]+=f.get('name') or ''
                    rec[1]+=f.get('arguments') or ''
                if d.get('content') or d.get('reasoning_content') or d.get('tool_calls'): times.append(now)
                if c.get('finish_reason'):finish=c['finish_reason']
        else: raise RuntimeError('no DONE')
    end=clock()-t0
    assert finish and usage and times,(finish,usage,events[:3])
    text=''.join(content); thought=''.join(thinking)
    output=usage['completion_tokens']; prompt=usage['prompt_tokens']
    obs=output-1
    dur=end-times[0]
    gaps=[y-x for x,y in zip(times,times[1:])]
    cached=usage.get('prompt_tokens_details',{}).get('cached_tokens')
    srv={k:ds[k] for k in ('cached','ttft_s','decode_s','rounds','drafted','accepted','enable_thinking') if k in ds}
    info=dict(rid=event.get('id'),input_hash=sha(raw),output_hash=sha(text+thought+str(calls)),prompt=prompt,output=output,cached=cached,srv=srv,
              finish=finish,headers=round(headers,5),first_event=round(events[0],5),first=round(times[0],5),wall=round(end,5),
              tok_s=round(obs/dur,2) if dur>.01 and output>1 else None,chars=len(text),chars_s=round(len(text)/end,2),
              p95gap=q(gaps,.95),maxgap=q(gaps,1),pings=pings,max_silence=q([y-x for x,y in zip([0]+net,net)],1),
              think=len(thought),chunks=len(times),calls=len(calls))
    return t0,info,text,calls
def wave(name,bodies,delay=0,validator=None):
    before=metrics()
    assert before['requests_running']==before['requests_waiting']==0
    n=len(bodies)
    sync=threading.Barrier(n)
    with cf.ThreadPoolExecutor(n) as pool:
        futures=[pool.submit(run,body,sync,i*delay) for i,body in enumerate(bodies)]
        results=[f.result() for f in futures]
    after=metrics()
    delta={k:round(v-before[k],6) for k,v in after.items() if k in before and v!=before[k] and (k.endswith(('_total','_sum','_count')))}
    origin=min(r[0] for r in results)
    rows=[]
    for i,(start,info,text,calls) in enumerate(results):
        info['offset']=round(start-origin,5)
        if validator:info['check']=validator(i,text,calls)
        rows.append(info)
        if args.save:
            with open(args.save,'a') as f:print(json.dumps(dict(test=name,i=i,content=text,calls=calls)),file=f)
    wall=max(r['wall']+r['offset'] for r in rows)
    out=sum(r['output'] for r in rows);pr=sum(r['prompt'] for r in rows)
    assert delta.get('prompt_tokens_total')==pr,(delta,pr)
    cached=delta.get('prompt_tokens_cached_total',0)
    if name.startswith('cold-') and cached: raise RuntimeError(f'{name} reused {cached} tokens')
    if n==1 and rows[0]['cached'] is None:rows[0]['cached']=int(cached)
    record=dict(name=name,time=time.strftime('%FT%T%z'),rows=rows,wall=round(wall,4),total_tok_s=round(out/wall,2),delta=delta)
    print(json.dumps(record),flush=True)
    print(name, 'in',pr,'cached',int(cached),'first',[r['first'] for r in rows], 't/s',[r['tok_s'] for r in rows],'Σ wall',record['total_tok_s'],'check',[r.get('check') for r in rows],'sec',round(wall,1),file=sys.stderr,flush=True)
    return [r[2] for r in results]
tickets=['350682','465782','225413','976149']
words='the cat saw a red bird at noon during spring with some rain and one large dog he came back from his house after many days before it was time for people to get a new home at night blue green world small high low work test board lead use left right network open close now long short code result hand tree river in this next report table first second last more less than we can see field for each row how may write only show me find by all its name is of it run every sort day over near water good take just then also read here on there line point data white dark'.split()
def filler(seed,n):
    return ''.join(' '+x for x in random.Random(seed).choices(words,k=n))
def chat(msg,count=192):
    if isinstance(msg,str):msg=[dict(role='user',content=msg)]
    return dict(model='dgx-spark',temperature=args.temp,top_p=1.0,seed=423,enable_thinking=False,stream=True,stream_options={'include_usage':True},max_tokens=count,messages=msg)
def job(kind,i,variant=0):
    label=['orange','indigo','amber','violet'][i]
    head=f'Assignment {variant} in the {label} project. '
    if kind=='code':
        prompt='Write a Python module to merge sorted iterators of timestamped events, remove duplicate IDs, support time windows and stable ordering, and include at least 6 unit tests. Return Python source only.'
    elif kind=='prose':
        prompt='Rédige un rapport technique en français de 800 mots sur le choix entre un train de nuit et un avion pour relier deux villes côtières en hiver. Traite des horaires, des coûts et de la météo. Rédige des paragraphes complets sans titres.'
    elif kind=='json':
        prompt='Return only a JSON array with 40 different records. Each record must have a sequential numeric id, the color "'+label+'", a different city in Europe and a reason of 12 words to visit it. No markdown.'
    elif kind=='copy':
        prompt='Return the following data exactly as written, without tags or comments.\n<data>'+filler(123+i,320).lstrip()+'</data>'
    else: raise ValueError(kind)
    return head+prompt
def check_ticket(i,t,c):return re.findall(r'\d+',t)==[tickets[i]]
def history(i,length):
    return [dict(role='user',content=f'Project {i}. Your permanent six digit ticket is {tickets[i]}. Ignore the following archive.\n<archive>'+filler(100+i,length)+'</archive>\nReply with only your six digit ticket.')]
def suite():
    for suite in args.tests.split(','):
        if suite=='smoke':
            wave('smoke',[chat('Give the result of 17 * 23 in digits only.',16)],validator=lambda i,t,c:t.strip()=='391')
        elif suite=='short':
            for j in range(args.repeat):
                for kind in args.kind.split(','):
                    for n in args.lanes:
                        wave(f'{kind}-{j}-n{n}',[chat(job(kind,i,j),args.tokens) for i in range(n)])
        elif suite=='long':
            # Evict all four retired histories, including the 27k mixed request,
            # before measuring cold input. Check actual token counters as well.
            wave('flush-before-long',[chat(f'Temporary inventory reset {i}. Return only OK.',4) for i in range(4)])
            histories=[history(i,n) for i,n in enumerate(args.lengths)]
            for i,h in enumerate(histories):
                resp=wave('cold-'+str(i),[chat(h,24)],validator=lambda _,t,c:check_ticket(i,t,c))
                h.append(dict(role='assistant',content=resp[0]))
            for j,extra in enumerate(args.add):
                for i,h in enumerate(histories):
                    msg=f'Turn {j}. Ignore the new archive. <archive>'+filler(1000+j*10+i,extra)+'</archive>\nReply with only your original permanent ticket.'
                    h.append(dict(role='user',content=msg))
                res=wave(f'append-{j}-{extra}',[chat(h,24) for h in histories],validator=check_ticket)
                for h,t in zip(histories,res):h.append(dict(role='assistant',content=t))
            for j,back in enumerate(args.back):
                for i,h in enumerate(histories):
                    source=history(i,args.lengths[i]-back)[0]['content']
                    h[:]=[dict(role='user',content=source.replace('</archive>',f' changed {j}'+filler(5000+i*10+j,210)+'</archive>'))]
                wave(f'edit-{j}-{back}',[chat(h,24) for h in histories],validator=check_ticket)
            for j in range(args.repeat):
                for n in args.lanes:
                    if n<=len(histories):
                        bodies=[chat(h+[dict(role='assistant',content=tickets[i]),dict(role='user',content=job('code',i,j))],args.tokens) for i,h in enumerate(histories[:n])]
                        wave(f'longcode-{j}-n{n}',bodies)
        elif suite=='mixed':
            wave('mixed',[chat(job('prose',0),384),chat(history(1,27000),24)],.55)
        else:raise ValueError(suite)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8888)
    p.add_argument('--tests',default='smoke,short')
    p.add_argument('--lanes',type=int,nargs='+',default=[1,2,4])
    p.add_argument('--tokens',type=int,default=192)
    p.add_argument('--kind',default='code,prose,json,copy')
    p.add_argument('--temp',type=float,default=0)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--lengths',type=int,nargs='+',default=[80000,120000,140000,82000])
    p.add_argument('--add',type=int,nargs='+',default=[200,1400,6000])
    p.add_argument('--back',type=int,nargs='+',default=[128,2700,8500])
    p.add_argument('--timeout',type=int,default=480)
    p.add_argument('--save')
    args=p.parse_args()
    base='http://127.0.0.1:'+str(args.port)
    print(json.loads(get('health'))['model'],file=sys.stderr)
    suite()
