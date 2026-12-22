"""Measure full chat including transfer and vision, validate emitted words and BF16 artifacts."""
import concurrent.futures,urllib.request as u,base64,json,time,hashlib,io,threading,statistics
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from unit import packed
base='http://127.0.0.1:18889'
cache=Path('recipe/runtime/vision-cache')
def status():
    with u.urlopen(base+'/vision/status',timeout=6) as f:return json.load(f)
def send(url,label,n,bar=None):
    body=dict(model='dgx-spark',messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=url)),dict(type='text',text='Read the printed word. Reply with the word only.')])],temperature=0,enable_thinking=False,stream=True,max_tokens=30)
    raw=json.dumps(body).encode()
    if bar:bar.wait(20)
    t=time.monotonic()
    text=''; first=None; done=False;finish=None
    with u.urlopen(u.Request(base+'/v1/chat/completions',data=raw,headers={'Content-Type':'application/json'}),timeout=125) as f:
        for line in f:
            if not line.startswith(b'data: '):continue
            if line.strip()==b'data: [DONE]':done=True;break
            packet=json.loads(line[6:])
            if not packet.get('choices'):continue
            choice=packet['choices'][0]
            s=choice.get('delta',{}).get('content') or ''
            if s and first is None:first=time.monotonic()-t
            text+=s
            finish=choice.get('finish_reason') or finish
    elapsed=time.monotonic()-t
    assert done and first is not None
    return dict(name=label,n=n,answer=text,ok=text.strip()=='MAPLE' and finish=='stop',first=first,elapsed=elapsed,source=hashlib.sha256(raw).hexdigest())
def image(n):
    im=Image.new('RGB',(n,n//2),'white')
    ImageDraw.Draw(im).text((n//2,n//4),'MAPLE',anchor='mm',font=ImageFont.truetype('DejaVuSans-Bold.ttf',n//6),fill='black')
    return im
def record(label,url,n):
    before=status()
    row=send(url,label,n)
    now=status()
    assert now['healthy']
    seq=int((cache/'counter').read_text())
    row.update(miss=now['misses']-before['misses'],hit=now['hits']-before['hits'],pixel_hit=now.get('pixel_hits',0)-before.get('pixel_hits',0),
      projection=hashlib.sha256((cache/f'{seq}.bf16').read_bytes()).hexdigest())
    print(json.dumps(row),flush=True)
def main():
    assert status()['healthy'] and not status()['entries']
    for n in (336,672,896):
        im=image(n)
        record('cold',packed(im),n)
        record('raw',packed(im),n)
        for tag in range(1,5):record('metadata',packed(im,tag=tag),n)
        record('webp',packed(im,'WEBP',lossless=True),n)
        im.putpixel((8,8),(10,10,10))
        record('changed',packed(im),n)
    before=status()
    inputs=[packed(image(784),tag=j) for j in range(4)]
    bar=threading.Barrier(4)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(lambda url:send(url,'parallel',784,bar),inputs))
    after=status()
    print(json.dumps(dict(name='group',ok=all(r['ok'] for r in rows),rows=rows,elapsed=max(r['elapsed'] for r in rows),miss=after['misses']-before['misses'],hit=after['hits']-before['hits'])),flush=True)
if __name__=='__main__':main()
