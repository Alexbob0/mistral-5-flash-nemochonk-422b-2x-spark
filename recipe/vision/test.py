"""Local synthetic vision checks. No screenshots leave the cluster."""
import argparse,base64,concurrent.futures,io,json,statistics,sys,threading
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser()
p.add_argument('source')
p.add_argument('url')
p.add_argument('suite',choices=['probe','accuracy','throughput','history','regression','panel','adjacent','eight','solo'])
args=p.parse_args()
sys.path.insert(0,args.source+'/q26/bench')
import bench
bench.base=args.url
bench.args=argparse.Namespace(timeout=240)
def pic(im):
    buf=io.BytesIO()
    im.save(buf,format="PNG")
    return dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()))
def request(images,text,maxout=32):
    return dict(model='NemoChonk-Flash-422B-A24B-Preview',messages=[dict(role='user',content=[*map(pic,images),dict(type='text',text=text)])],stream=True,temperature=0,enable_thinking=False,max_tokens=maxout,stream_options={'include_usage':True})
def one(name,images,prompt,expected):
    _,r,text,_=bench.run(request(images,prompt))
    ok=text.strip().strip(' .!\n*').lower()==expected.lower()
    print(json.dumps(dict(name=name,expected=expected,answer=text,ok=ok,ttft=r['first'],prompt=r['prompt'],cached=r['cached'])),flush=True)
    return ok
def ocr(word):
    im=Image.new("RGB",(504,196),"white")
    ImageDraw.Draw(im).text((252,98),word,anchor="mm",font=ImageFont.truetype("DejaVuSans-Bold.ttf",76),fill="black")
    return im
def solid(color):
    return Image.new('RGB',(224,224),color)
if args.suite == 'solo':
    one('solo', [ocr('61539')], 'Read the printed text. Reply with just the text on this new image.', '61539')
elif args.suite == 'eight':
    words = ['BOX', '6418', 'GLASS', '9923', 'BIRCH', '87304', 'PINE', '61539']
    for phase in ('new', 'repeat'):
        sync = threading.Barrier(8)
        def read_word(word):
            body = request([ocr(word)], 'Read the printed text. Reply with just the text on this new image.')
            _, row, text, _ = bench.run(body, sync)
            return dict(phase=phase, expected=word, answer=text, ok=text.strip() == word,
                        characters_ok=''.join(text.split()) == word,
                        cached=row['cached'], prompt=row['prompt'], ttft=row['first'])
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(read_word, words))
        print(json.dumps(results), flush=True)
        if not all(r['characters_ok'] for r in results):
            sys.exit('Concurrent OCR mismatch')
elif args.suite in ('probe','accuracy'):
    results=[]
    for c in ['blue','red','yellow','green']:
        results.append(one(c,[solid(c)],'What color fills the entire image? Reply with one word.',c))
    if args.suite=='accuracy':
        for word in ['SPARK','73195','PALM','CUBE','49206','Q45']:
            results.append(one('ocr',[ocr(word)],'Read the printed text. Output exactly that text and nothing else.',word))
        for side in ['left','right']:
            im=Image.new("RGB",(448,224),"white")
            d=ImageDraw.Draw(im)
            d.ellipse((24,24,200,200),"red");d.rectangle((248,24,424,200),"blue")
            if side=='right': im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            results.append(one('spatial',[im],'Which side contains the red circle? Reply only left or right.',side))
        for a,b in [('red','blue'),('blue','red')]:
            results.append(one('two images',[solid(a),solid(b)],'Name the color of the SECOND image only. Reply in one word.',b))
        results.append(one('max size',[Image.new('RGB',(896,896),'purple')],'Name this color in one word.','purple'))
    print('score',sum(results),len(results),file=sys.stderr)
elif args.suite=='regression':
    # Interleave previous screenshots with completed turns. Change only the final
    # image, holding resolution, requests and all earlier images constant.
    def check(name,body,expected):
        _,r,text,_=bench.run(body)
        print(json.dumps(dict(name=name,answer=text,expected=expected,ok=text.strip().strip('* .')==expected,
            prompt=r['prompt'],ttft=r['first'],cached=r['cached'])),flush=True)
    def screen(word):
        return request([ocr(word)],"Read the printed text. Reply with just the text on this new image.")['messages'][0]
    history=[]
    for i in range(50):
        word=f'{21804+37*i}'
        history.extend([screen(word),dict(role='assistant',content=word)])
    for word in ('87304','61539','61539'):
        body=request([],'')
        body['messages']=history+[screen(word)]
        check('51-screens',body,word)
    # Same geometry, different pixels in four simultaneously submitted requests.
    def lane(word):
        body=request([],'')
        body['messages']=[screen(word)]
        check('concurrent OCR',body,word)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(lane,['BOX','6418','GLASS','9923']))
    for color in ('red','blue','purple'):
        one('896-square',[Image.new('RGB',(896,896),color)],'What color fills the entire image? Reply with one word.',color)
    one('224-purple',[solid('purple')],'Name this color in one word.','purple')
elif args.suite=='panel':
    for i,(code,color) in enumerate(zip(['PINE','89123','CRANE','74289'],['blue','purple','orange','red'])):
        im=Image.new('RGB',(896,896),'#efefef')
        d=ImageDraw.Draw(im)
        def label(x,y,word,n,fill):
            d.text((x,y),word,anchor="mm",font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill=fill)
        d.rectangle((0,0,895,92),'#232934')
        label(448,46,'System overview',32,'white')
        for j in range(5):
            y=132+j*128
            d.rounded_rectangle((48,y,848,y+102),radius=10,fill='white')
            label(240,y+51,['Desktop','Render','Service','Export','Storage'][j],28,'#222222')
            label(652,y+51,['ALPHA','49170',code,'BETA','72560'][j],32,'#222222')
        d.rounded_rectangle((300,780,596,870),radius=14,fill=color)
        label(448,825,'Apply',30,'white')
        one('panel OCR',[im],'What is the exact value on the Service row? Respond with the value alone.',code)
        one('panel button',[im],'What is the background color of the Apply button? Answer in one word.',color)
elif args.suite=='adjacent':
    one('51 adjacent OCR',[ocr(f'{21804+37*i}') for i in range(50)]+[ocr('54812')],
        'Read the printed number on the LAST image. Respond with the number alone.', '54812')
elif args.suite=='history':
    one('history',[solid('red')]*50+[solid('blue')],'What color is the LAST image? Respond with one word.','blue')
else:
    for n in (1,2,4):
        bodies=[]
        for i in range(n):
            im=Image.new('RGB',(672,448),'white')
            d=ImageDraw.Draw(im)
            for j in range(10):
                x=35+j*60
                d.rectangle((x,386-(17*j+37*i+9*n)%300-20,x+42,386),fill=(20+j*12,77+12*i,151+8*n))
            bodies.append(request([im],"Describe this chart in detail. Write 300 words on the colors, trends and relative heights of the bars.",128))
        for phase in ('cold','repeat'):
            bar=threading.Barrier(n)
            with concurrent.futures.ThreadPoolExecutor(n) as pool:
                batch=list(pool.map(lambda b:bench.run(b,bar),bodies))
            elapsed=max(t+r['wall'] for t,r,*_ in batch)-min(t+r['first'] for t,r,*_ in batch)
            rows=[r for t,r,*_ in batch]
            print(json.dumps(dict(n=n,phase=phase,ttft=statistics.median(r['first'] for r in rows),
                aggregate=round(sum(r['output']-1 for r in rows)/elapsed,2),rows=rows)),flush=True)
