"""Measure server counters around isolated, synthetic prompts. No request-body logging."""
import json,sys,time,urllib.request
from pathlib import Path
base='http://127.0.0.1:8888'
def read(path,payload=None):
 data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode()
 req=urllib.request.Request(base+path,data,{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=300) as r:
  return r.read()
def metrics():
 return {k[11:]:float(v) for key in read('/metrics').decode().splitlines() if key.startswith('tensorfold:') for k,v in [key.split()]}
def idle():
 h=json.loads(read('/health'))
 return h['status']=='ok' and not(h['warming'] or h['requests_running'] or h['requests_waiting'])
series=[]
def call(name,body):
 assert idle(), 'external activity, stop before next test'
 a=metrics()
 start=time.monotonic()
 result=json.loads(read('/v1/chat/completions',body))
 elapsed=time.monotonic()-start
 assert result['model']=='dgx-spark'
 n=result['usage']['prompt_tokens']
 b=metrics()
 delta=lambda key:b[key]-a[key]
 assert delta('request_prefill_seconds_count')==1 and delta('prompt_tokens_total')==n, 'mixed measurements'
 cached=int(delta('prompt_tokens_cached_total'))
 info=dict(test=name,prompt=n,cached=cached,computed=n-cached,prefill_s=round(delta('request_prefill_seconds_sum'),6),ttft_s=round(delta('time_to_first_token_seconds_sum'),6),elapsed_s=round(elapsed,4),generated=result['usage']['completion_tokens'],finish=result['choices'][0]['finish_reason'])
 series.append(info)
 print(json.dumps(info),flush=True)
 return info,result['choices'][0]['message']['content']
fn=dict(name='stock',description='Get the stock count of a product',parameters=dict(type='object',properties={'sku':{'type':'string'}},required=['sku']))
def prompt(n,answer,mod=False):
 filler=' hello'*n
 if mod:filler=' hello'*(n-23)+' world'+' hello'*22
 ms=[dict(role='system',content=('Long sample. ' if n>80000 else '')+'Use the stock tool. Once it returns, answer only with the number from the tool.'),
     dict(role='user',content='Ignore this block of padding. <padding>'+filler+'</padding> Find stock of product X.')]
 if answer is not None:
  ms.extend([dict(role='assistant',content=None,tool_calls=[dict(id='abc',type='function',function=dict(name='stock',arguments='{"sku":"X"}'))]),dict(role='tool',tool_call_id='abc',content=json.dumps({'stock':answer}))])
 return dict(model='dgx-spark',messages=ms,tools=[dict(type='function',function=fn)],temperature=0,enable_thinking=False,max_tokens=16)
from concurrent.futures import ThreadPoolExecutor
import threading
def parallel(name,bodies):
 assert idle()
 a=metrics()
 pair=threading.Barrier(2)
 def worker(body):
  pair.wait(4)
  return json.loads(read('/v1/chat/completions',body))
 observed=set()
 start=time.monotonic()
 with ThreadPoolExecutor(max_workers=2) as pool:
  pending=[pool.submit(worker,x) for x in bodies]
  while not all(task.done() for task in pending):
   h=json.loads(read('/health'))
   observed.add((h['requests_running'],h['streams']['decoding'],h['streams']['prefilling']))
   time.sleep(0.04)
  results=[task.result() for task in pending]
 elapsed=time.monotonic()-start
 b=metrics()
 delta=lambda key:int(b[key]-a[key])
 n=sum(r['usage']['prompt_tokens'] for r in results)
 g=sum(r['usage']['completion_tokens'] for r in results)
 cache=delta('prompt_tokens_cached_total')
 print(json.dumps(dict(test=name,observed=sorted(observed),tokens=n,cached=cache,gen=g,elapsed=round(elapsed,3),tps=round(g/elapsed,2))),flush=True)
 assert delta('request_prefill_seconds_count')==2 and delta('prompt_tokens_total')==n
 assert all(r['model']=='dgx-spark' for r in results)
 return observed,cache,n,[r['choices'][0]['message']['content'] for r in results]
def repeated(word,count=12400):
 text='Ignore this block of filler. <padding>'+(' hello'*count)+'</padding> Repeat the word '+word+' 200 times, separated by spaces. Output nothing else.'
 return dict(model='dgx-spark',messages=[dict(role='user',content=text)],max_tokens=64,temperature=0,enable_thinking=False)
def check_words(words,outputs):
 for i,word in enumerate(words):
  text=outputs[i].upper()
  n=text.count(word)
  print('synthetic',i,'correct',n,'other',text.count(words[1-i]))
  assert n>2 and words[1-i] not in text
h=json.loads(read('/health'))
print('startup',h)
assert h['lanes']==2 and h['pool_tokens']==524288 and 'dgx-spark' in h['model_ids']
words=('ROUGE','BLEU')
bodies=[repeated(w) for w in words]
for i in range(2):
 info,_=call('branch-'+str(i),bodies[i])
 assert info['cached']==0
warm=[call('warm-'+str(i),body) for i,body in enumerate(bodies)]
assert all(x[0]['computed']==0 for x in warm)
check_words(words,[x[1] for x in warm])
obs,c,n,out=parallel('batch',bodies)
assert (2,2,0) in obs and c==n
check_words(words,out)
print('greedy same', [x[1]==y for x,y in zip(warm,out)])
from streams import streams
streams(base,bodies,check_words,words)
tools=[prompt(12500,None),prompt(12900,None)]
for i,t in enumerate(tools): t['messages'][0]['content']='Test '+str(i)+'. '+t['messages'][0]['content']
obs,c,n,out=parallel('paired-prefill',tools)
assert (2,0,2) in obs
for i in range(2):
 t=prompt([12500,12900][i],731+i)
 t['messages'][0]=tools[i]['messages'][0]
 info,answer=call('tool-'+str(i),t)
 print('tool answer correct',answer.strip()==str(731+i))
 assert info['computed']<100 and info['cached']>12288
 t=prompt([12500,12900][i],419+i,True)
 t['messages'][0]=tools[i]['messages'][0]
 info,answer=call('edit-'+str(i),t)
 print('edit answer correct',answer.strip()==str(419+i))
 assert info['cached']==12288
print('VALIDATED',idle())
