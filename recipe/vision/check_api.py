# Adapted from @palmsnipe, Apache 2.0. Validate four lanes and an independent pool capacity.
"""Small non-streaming protocol and image/tool integration checks."""
import base64
import io
import json
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image, ImageDraw, ImageFont

base = sys.argv[1].rstrip('/')
model = "NemoChonk-Flash-422B-A24B-Preview"

def get(path):
    with urlopen(base + path, timeout=10) as f:
        return json.load(f)

def send(part, tools=None, expect=200):
    content = [part, dict(type="text", text="Read the printed word. " +
        ("Call record with that word." if tools else "Reply with the word only."))]
    req = dict(model=model, messages=[dict(role='user', content=content)], temperature=0,
               max_tokens=96, enable_thinking=False, stream=False)
    if tools:
        req['tools'] = tools
    try:
        with urlopen(Request(base + '/v1/chat/completions', data=json.dumps(req).encode(),
                             headers={'Content-Type':'application/json'}), timeout=120) as f:
            assert f.status == expect
            return json.load(f)['choices'][0]['message']
    except HTTPError as e:
        if e.code != expect:
            raise
        assert json.load(e)['error']

def url(u):
    return dict(type="image_url", image_url={"url": u})

h = get('/health')
ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 1048576
assert ctx in (393216, 524288, 1048576)
lanes = 4
pool = int(sys.argv[3])
assert (h['lanes'], h['context_length'], h['pool_tokens']) == (lanes, ctx, pool)
assert get('/vision/status')['healthy']
assert model in [m['id'] for m in get('/v1/models')['data']]
send(url('https://example.invalid/image.png'), expect=400)
send(url('data:image/png;base64,AA=='), expect=400)
send(dict(type='q45_pixels', entry=1, rows=8, cols=8), expect=400)
print('Health, model and invalid-input checks passed')
im = Image.new('RGB',(560,224),'white')
ImageDraw.Draw(im).text((280,112),'BIRCH',anchor='mm',font=ImageFont.truetype('DejaVuSans-Bold.ttf',88),fill='black')
for fmt in ('JPEG','WEBP','PNG'):
    b = io.BytesIO()
    im.save(b,format=fmt)
    part = url('data:image/'+fmt.lower()+';base64,'+base64.b64encode(b.getvalue()).decode())
    answer = send(part)['content'].strip()
    print(fmt, answer)
    assert answer == 'BIRCH'
tool = dict(type='function',function=dict(name='record',description='Record a word from the image',
    parameters=dict(type='object',properties={'word':{'type':'string'}}, required=['word'])))
call = send(part,[tool])['tool_calls'][0]['function']
print(call)
assert call['name']=='record' and json.loads(call['arguments'])['word']=='BIRCH'
