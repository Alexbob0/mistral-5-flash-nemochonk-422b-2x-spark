"""Small non-streaming checks before long benchmarks. Do not retain response text."""
from pathlib import Path
import hashlib,json,sys,time
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from bench_suite import metrics, health
base='http://127.0.0.1:8888'
def post(path, body, expected=200):
    req=Request(base+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    try:
        with urlopen(req, timeout=90) as r:
            status=r.status
            obj=json.load(r)
    except HTTPError as err:
        status=err.code
        obj=json.load(err)
    if status!=expected:
        raise RuntimeError(f'{path} expected {expected} got {status}')
    if expected!=200:
        assert 'error' in obj
        return status
    text=obj['choices'][0]['message']['content'] if 'messages' in body else obj['choices'][0]['text']
    assert obj['model']=='dgx-spark' and text
    return dict(hash=hashlib.sha256(text.encode()).hexdigest(),usage=obj['usage'])
def main():
    before=metrics(base)
    assert 'mtp_speed_default' in before
    h=health(base)
    if h['requests_running'] or h['requests_waiting']: sys.exit(75)
    data={'model':'dgx-spark','messages':[{'role':'user','content':'List 50 uncommon last names for a fictional character.'}],
          'max_tokens':12,'temperature':0.9,'enable_thinking':False}
    chat='/v1/chat/completions'
    plain={k:v for k,v in data.items() if k!='messages'}
    plain['prompt']='The twelve unexpected things I saw today were'
    invalid=[{'seed':True},{'seed':-2.5},{'seed':'43'},{'seed':2**63},{'tf_m5_speed_policy':1}]
    checks={'invalid':[post(chat,data|v,400) for v in invalid]}
    for path,body in ((chat,data),('/v1/completions',plain)):
        trials=[post(path,body|dict(seed=s)) for s in [0,0,-1,-1,-2**63,2**63-1,None]]
        assert trials[0]['hash']==trials[1]['hash'] and trials[2]['hash']==trials[3]['hash']
        assert trials[0]['hash']!=trials[2]['hash']
        checks[path]=trials
    checks['tiny']=[]
    for n in (1,2,3,7,8):
        pair=[post(chat,data|dict(temperature=0,max_tokens=n,tf_m5_speed_policy=option)) for option in (False,True)]
        assert all(x['usage']['completion_tokens']==n for x in pair)
        checks['tiny'].append(dict(n=n,equal=pair[0]['hash']==pair[1]['hash']))
    after=metrics(base)
    checks['counters']={k:after[k]-before[k] for k in ('mtp_speed_rounds_total','mtp_speed_limited_total','requests_started_total')}
    assert checks['counters']['mtp_speed_rounds_total']>0
    assert checks['counters']['requests_started_total']==24
    Path('api.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks['tiny'],checks['counters'])
if __name__=='__main__': main()
