"""Recheck the identical C4 prompts after replacing both cached prefixes."""
import json,sys,time
from pathlib import Path
from run import cases, wave,health,Busy
from summary import fold
def repeat():
 p=Path('cold4.jsonl')
 if p.exists():return [json.loads(x) for x in p.read_text().splitlines()]
 before=health()
 if before['requests_running'] or before['requests_waiting']:raise Busy('server busy')
 # Different starting tokens force selection of the other idle slot, even if admission is sequential.
 reset=wave([('reset-a','Say A only.'),('reset-b','Write B only.')],'long',2,1,0)
 items=[(k,'Reference '+k+'. Ignore the filler below.\n'+(' hello'*12400)+'\n'+v) for k,v in cases.items()]
 r=wave(items,'long',4,1,0)
 assert r['metrics']['prompt_tokens_cached_total']==0
 with p.open('x') as out:
  for x in (reset,r):print(json.dumps(x),file=out)
 return reset,r
if __name__=='__main__':
 reset,r=repeat()
 assert r['metrics']['prompt_tokens_cached_total']==0 and r['metrics']['prompt_tokens_total']==49934
 s=fold('long',4,[r])
 Path('cold4.json').write_text(json.dumps(s,indent=2)+'\n')
 print('Cold C4:',s)
