"""One fixed input per expert. Compare full and compact native MXFP4 computations."""
import argparse, csv, ctypes as ct, os, subprocess, sys, tempfile
from pathlib import Path
from probe import header

def main():
    if not __debug__:
        raise SystemExit("Run without -O so tensor checks are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shards',type=Path)
    parser.add_argument('mask',type=Path)
    parser.add_argument('--layer',default='12')
    parser.add_argument("--align",type=int,choices=(32,128),default=128)
    args=parser.parse_args()
    with args.mask.open('rb') as f:
        masks,_=header(f)
        bits=f.read()
    rows=csv.writer(sys.stdout,lineterminator='\n')
    rows.writerow(['layer','expert','live','equal_f32'])
    src=Path(__file__).parent
    found=set()
    with tempfile.TemporaryDirectory() as td:
        so=td+'/expert.so'
        subprocess.run(['cc','-shared','-fPIC','-O3','-ffp-contract=off',f'-DALIGN={args.align}',str(src/'scales.c'),str(src/'expert.c'),'-lm','-o',so],check=True)
        lib=ct.CDLL(so)
        lib.check.argtypes=[ct.c_void_p]*6
        buf=ct.create_string_buffer(12*1024*1024)
        for p in sorted(args.shards.glob('consolidated-*.safetensors')):
            with p.open('rb') as f:
                h,off=header(f)
                def tensor(key,shape):
                    t=h[key]
                    a,b=t['data_offsets']
                    assert t['dtype']=='U8' and t['shape']==shape
                    raw=os.pread(f.fileno(),b-a,off+a)
                    assert len(raw)==b-a==shape[0]*shape[1]
                    return raw
                for key in h:
                    if not key.startswith('layers.'+args.layer+'.experts.') or not key.endswith('.w1.weight'): continue
                    prefix=key[:-len('.w1.weight')]
                    if prefix+'.w2.weight_scale' not in h: continue
                    a,b=masks[prefix+'.w2.zero_col_mask']['data_offsets']
                    assert b-a==896
                    live=lib.check(tensor(key,[7168,768]),tensor(key+'_scale',[7168,48]),
                        tensor(prefix+'.w2.weight',[1536,3584]),tensor(prefix+'.w2.weight_scale',[1536,224]),bits[a:b],buf)
                    assert live>0,(key,live)
                    expert=int(prefix.split('.')[3])
                    assert expert not in found
                    found.add(expert)
                    rows.writerow([args.layer,expert,live,1536])
        assert found==set(range(512)), 'expected 512 complete experts'
if __name__=='__main__': main()
