"""Lossless cache boundaries. Mock only the encoder, preserve image processing and real file lifecycle."""
import base64,collections,contextlib,hashlib,io,tempfile,os,importlib.util,concurrent.futures,threading
from pathlib import Path
from PIL import Image,ImageOps,PngImagePlugin
def packed(im,method='PNG',tag=0,**opts):
    out=io.BytesIO()
    if method=='PNG':
        meta=PngImagePlugin.PngInfo()
        meta.add_text('seed',str(tag))
        opts.update(pnginfo=meta)
    im.save(out,method,**opts)
    return 'data:image/'+method.lower()+';base64,'+base64.b64encode(out.getvalue()).decode()
def test():
    im=Image.new('RGB',(84,56),'white')
    im.putpixel((8,10),(0,128,255))
    calls=[]
    def mock(px,w,h):
        calls.append((w,h,hashlib.sha256(px).hexdigest()))
        return b'X'*(w*h*2816)
    g.encode=mock
    inputs=[packed(im,tag=j) for j in range(12)]
    assert len(set(inputs))==12
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        held=[[] for _ in range(12)]
        r=list(pool.map(lambda j:g.image(inputs[j],held[j]),range(len(held))))
    assert all(v==r[0] for v in r) and len(calls)==1 and g.refs[1]==12 and g.pixel_hits==11
    ident=lambda url:g.image(url,[])['entry']
    assert ident(packed(im))==1 and g.pixel_hits==11
    assert ident(packed(im,'WEBP',lossless=True))==1
    assert ident(packed(im.convert('RGBA')))==1
    alpha=im.convert('RGBA');alpha.putpixel((1,1),(255,0,0,0))
    assert ident(packed(alpha))==1
    flipped=ImageOps.flip(im)
    exif=Image.Exif();exif[274]=4
    assert ident(packed(flipped,exif=exif))==1
    assert ident(packed(flipped))!=1
    changed=im.copy();changed.putpixel((8,10),(1,128,255))
    assert ident(packed(changed))!=1
    assert ident(packed(im,'JPEG',quality=82))!=1
    try:ident(packed(im,save_all=True,append_images=[changed]))
    except ValueError:pass
    else:raise AssertionError('animation accepted')
    g.MAX_ALIASES=len(g.aliases)
    g.MAX_CACHE=6*4*2816
    try:ident(packed(ImageOps.mirror(im)))
    except ValueError:pass
    else:raise AssertionError('replaced an active entry')
    g.refs.clear()
    new=ident(packed(ImageOps.mirror(im)))
    assert not g.path(1).exists() and len(g.entries)==1
    g.refs.clear()
    assert ident(packed(im))>new and g.path(g.sequence).exists()
    assert len(g.aliases)<=g.MAX_ALIASES
    g.refs.clear()
    old=g.sequence
    def fail(*args):raise RuntimeError('transient')
    g.encode=fail
    try:ident(packed(flipped))
    except RuntimeError:pass
    else:raise AssertionError()
    assert not g.entries and old==g.sequence
    g.encode=mock
    assert ident(packed(flipped))==old+1
    print('PASS concurrent metadata, WebP, alpha, EXIF, one-pixel difference, JPEG, animation, eviction, stale alias, restart after failure')
if __name__=='__main__':
    source=Path(__file__).resolve().with_name('gateway.py')
    with tempfile.TemporaryDirectory() as t:
        os.chdir(t)
        Path('runtime').mkdir()
        spec=importlib.util.spec_from_file_location('gateway',source)
        g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
        test()
