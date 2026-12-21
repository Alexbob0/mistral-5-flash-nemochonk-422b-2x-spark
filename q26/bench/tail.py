"""Simulate an agent replacing a small final block while extending an archive.
Synthetic only. The first call repeats the precise 120,038-token cold probe."""
import argparse, json, urllib.request as http
import bench as b
p=argparse.ArgumentParser()
p.add_argument('--port',type=int,default=8888)
p.add_argument('--timeout',type=int,default=30)
p.add_argument('--temp',type=float,default=0)
p.add_argument('--save')
p.add_argument('--turns',type=int,default=22)
p.add_argument('--length',type=int,default=120000)
p.add_argument('--mode',choices=['edit','append'],default='edit')
args=b.args=p.parse_args()
b.base='http://127.0.0.1:'+str(args.port)
def tok(s):
    req=http.Request(b.base+'/tokenize',json.dumps(dict(prompt=s,add_special_tokens=False)).encode(),{'Content-Type':'application/json'})
    return json.load(http.urlopen(req,timeout=10))['tokens']
h=b.history(1,args.length)
prefix,block=h[0]['content'].split('<archive>')
prefix+='<archive>'
words,tail=block.split('</archive>');tail='</archive>'+tail
def validate(i,text,calls):return b.check_ticket(1,text,calls)
assert len(tok(tail))==11 and len(tok(prefix))==22
b.wave('flush',[b.chat(f'Empty slot {i}. Return OK.',4) for i in range(4)])
b.wave('cold-120k',[b.chat(h,24)],validator=validate)
# These increments come from the first long sequence. No source prompt is used.
incs=[640,406,486,489,607,948,435,438,318,590,623,598,518,312,687,238,264,1089,2150,671,468,1343]
for j in range(args.turns):
    delta=incs[j%len(incs)]
    if args.mode=='edit':
        size=33 if j not in (7,17) else 266
        # The tokeniser maps each of these space-prefixed words to one ID.
        count=size-3-len(tok(tail))
        old=words.rsplit(' ',count)
        replacement=b.filler(7408+j,delta+count)
        if replacement.split()[0]==old[1]:replacement=(' blue' if old[1]=='red' else ' red')+' '+replacement.split(' ',2)[2]
        assert len(tok(replacement))==delta+count
        words=old[0]+replacement
        h=[dict(role='user',content=prefix+words+tail)]
        name=f'edit-{j}-{size}-{delta}'
    else:
        h += [dict(role='assistant',content=b.tickets[1]),dict(role='user',content='Ignore this block.'+b.filler(7408+j,delta)+'\nReply with only your original permanent ticket.')]
        name=f'append-{j}-{delta}'
    b.wave(name,[b.chat(h,24)],validator=validate)
