"""One real, near-full independent context in every slot. No tools or text are executed."""
import argparse,sys,json,urllib.error,urllib.request as http
import bench as b
p=argparse.ArgumentParser()
p.add_argument('--port',type=int,default=8888)
p.add_argument('--timeout',type=int,default=30)
p.add_argument('--temp',type=float,default=0)
p.add_argument('--save')
p.add_argument('--margin',type=int,default=64)
p.add_argument('--length',type=int,default=262144)
args=b.args=p.parse_args()
b.base='http://127.0.0.1:'+str(args.port)
health=json.loads(b.get('health'))
limit=health['context_length']
assert health['lanes']==4 and limit==262144 and args.length<=limit
assert 32<=args.margin<=512
assert health['pool_tokens']==4*limit
def make(i,n,extra=''):
    # Keep a nonce near the beginning that is distinct from the 80k test.
    h=b.history(i,n)
    h[0]['content']=h[0]['content'].replace('Project ', 'Task ',1)
    if extra:h[0]['content']=h[0]['content'].replace('</archive>',extra+'</archive>')
    return h
def request(i,n,cap=16):
    return b.chat(make(i,n),cap)
for i in range(4):
    _,m,text,calls=b.run(request(i,80))
    assert m['prompt']==118,(i,m['prompt'])
    assert b.check_ticket(i,text,calls)
size=args.length-args.margin-38
def validate(i,text,calls):return b.check_ticket(i,text,calls)and not calls
def measure(name,items,expect=None):
    before=b.metrics()
    ans=b.wave(name,items,validator=validate)
    m=b.metrics()
    tokens=int(m['prompt_tokens_total']-before['prompt_tokens_total'])
    cached=int(m['prompt_tokens_cached_total']-before['prompt_tokens_cached_total'])
    if expect is not None:assert tokens==expect,(tokens,expect)
    print('all correct',name,all(validate(i,t,{})for i,t in enumerate(ans)),'computed',tokens-cached,file=sys.stderr,flush=True)
    return ans,tokens-cached
base=[request(i,size)for i in range(4)]
goal=(args.length-args.margin)*4
ans,work=measure('cold-near-limit',base,goal)
assert work==goal
again,work=measure('warm-near-limit',base,goal)
assert work==0 and again==ans
edits=[b.chat(make(i,size,extra=b.filler(71525+i,12)),16)for i in range(4)]
after,work=measure('edit-near-limit',edits,goal+4*12)
assert work<=4*1024,work
if args.length==limit:
    # Only two positions available, despite max_tokens being set to 16.
    end=[request(i,limit-38-2)for i in range(4)]
    last,work=measure('two-tokens-left',end,4*(limit-2))
    assert work<=4*1024,work
    for extra in [0,1]:
        body=request(0,limit-38+extra)
        req=http.Request(b.base+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
        try:
            with http.urlopen(req,timeout=args.timeout)as resp:
                raise RuntimeError('oversized input was accepted',resp.status)
        except urllib.error.HTTPError as ex:
            assert ex.code==400,(ex.code,ex.read()[:64])
            print('rejected',limit+extra,ex.code,file=sys.stderr,flush=True)
    assert all(validate(i,t,{})for group in [ans,again,after,last]for i,t in enumerate(group))
