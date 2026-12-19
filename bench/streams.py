import json,threading,time,urllib.request
from concurrent.futures import ThreadPoolExecutor

def streams(base,bodies,check_words,words):
 gate=threading.Barrier(2)
 def worker(i):
  data=json.dumps(dict(bodies[i],stream=True,temperature=[0.0,0.2][i],max_tokens=[31,67][i])).encode()
  req=urllib.request.Request(base+'/v1/chat/completions',data,{'Content-Type':'application/json'})
  times=[]
  text=''
  usage=None
  done=False
  gate.wait(5)
  with urllib.request.urlopen(req,timeout=60) as response:
   for row in response:
    if not row.startswith(b'data: '):continue
    if row.strip()==b'data: [DONE]':
     done=True
     break
    d=json.loads(row[6:])
    assert d['model']=='dgx-spark'
    if 'usage' in d:usage=d['usage']
    piece=d['choices'][0]['delta'].get('content')
    if piece:
     times.append(time.monotonic())
     text+=piece
  assert done and usage and len(times)>3
  return times,text,usage['completion_tokens']
 with ThreadPoolExecutor(max_workers=2) as pool:
  result=list(pool.map(worker,range(2)))
 check_words(words,[x[1] for x in result])
 overlap=min(x[0][-1] for x in result)-max(x[0][0] for x in result)
 print('SSE mixed sampling overlap_s',round(overlap,3),'tokens',[x[2] for x in result])
 assert overlap>0
