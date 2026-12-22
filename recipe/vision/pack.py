"""Repack only the 276 BF16 Pixtral tensors in sequential inference order."""
from pathlib import Path
import hashlib, json, os, struct, sys
SOURCE_SHA = "97b9152b6ad1a3af80d43fbc2bc3923c4afa15f07c0d80a2ba64942b3b213f37"
root=Path('runtime')
def tensors(rank):
    if rank==0:
        yield 'vision_encoder.patch_conv', (2048,3,14,14)
        yield 'vision_encoder.ln_pre', (2048,)
    for i in range(rank*15,rank*15+15):
        prefix=f'vision_encoder.transformer.layers.{i}.'
        yield prefix+'attention_norm', (2048,)
        for x in 'qkvo':
            yield prefix+'attention.w'+x, (2048,2048)
        yield prefix+'ffn_norm', (2048,)
        for x in '132':
            yield prefix+'feed_forward.w'+x, ((2048,6144) if x=='2' else (6144,2048))
    if rank==1:
        yield 'pre_mm_projector_norm', (2048,)
        yield 'patch_merger.merging_layer', (2048,8192)
        yield 'vision_language_adapter.w_in', (5632,2048)
        yield 'vision_language_adapter.w_out', (5632,5632)

with open(sys.argv[1],'rb') as src:
    sha=hashlib.sha256()
    for b in iter(lambda:src.read(8<<20),b''): sha.update(b)
    if sha.hexdigest()!=SOURCE_SHA: sys.exit("Unexpected Mistral shard")
    src.seek(0)
    meta=json.loads(src.read(struct.unpack('<Q',src.read(8))[0]))
    offset=src.tell()
    for rank in (0,1):
        path=root/f'pixtral{rank}.bin'
        tmp=path.with_suffix('.partial')
        digest=hashlib.sha256()
        with tmp.open('wb') as out:
            for name,shape in tensors(rank):
                info=meta[name+'.weight']
                if info['dtype']!='BF16' or tuple(info['shape'])!=shape: raise ValueError(name)
                a,b=info['data_offsets']; src.seek(offset+a)
                data=src.read(b-a)
                if len(data)!=b-a: raise EOFError(name)
                out.write(data); digest.update(data)
        os.replace(tmp,path)
        (root/f'pixtral{rank}.sha256').write_text(f'{digest.hexdigest()}  {path}\n')
        print(path,path.stat().st_size,digest.hexdigest())
