"""Measure compact MXFP4 exponent storage on locally available native experts."""
from pathlib import Path
import ctypes as ct
import argparse, csv, json, os, struct, subprocess, sys, tempfile

def header(f):
    n, = struct.unpack('<Q', f.read(8))
    return json.loads(f.read(n)), n + 8

def probe(lib, base, mask, align):
    with mask.open('rb') as f:
        masks, _ = header(f)
        bits = f.read()
    rows = csv.writer(sys.stdout, lineterminator='\n')
    rows.writerow(['layer','expert','live','raw','fixed','adaptive'])
    for p in sorted(base.glob('consolidated-*.safetensors')):
        with p.open('rb') as f:
            h, off = header(f)
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_RANDOM)
            def scales(key):
                t = h[key]
                a,b = t['data_offsets']
                assert t['dtype']=='U8' and b-a == 344064
                buf = os.pread(f.fileno(), b-a, off+a)
                assert len(buf)==b-a
                return buf
            for key in h:
                if '.experts.' not in key or not key.endswith('.w1.weight_scale'): continue
                prefix = key[:-len('.w1.weight_scale')]
                if prefix+'.w2.weight_scale' not in h: continue
                a,b = masks[prefix+'.w2.zero_col_mask']['data_offsets']
                assert b-a==896
                m = bits[a:b]
                w = scales(key)
                active = [j for j in range(7168) if not m[j//8] & (1 << (j%8))]
                x = b''.join(w[j*48:j*48+48] for j in active) + bytes([127])*((-len(active))%align*48)
                y = scales(prefix+'.w2.weight_scale')
                sizes = []
                for adaptive in (0,1):
                    sizes.append(sum(check(lib,t,adaptive) for t in (x,y)))
                kind,layer,_,expert = prefix.split('.')
                rows.writerow([layer if kind=='layers' else 'MTP',expert,len(active),len(x)+len(y),*sizes])

def check(lib,data,mode):
    size = lib.test(data,len(data),mode)
    assert size > 0
    return size

def main():
    if not __debug__:
        raise SystemExit("Run without -O so tensor checks are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shards',type=Path,nargs='?')
    parser.add_argument('mask',type=Path,nargs='?')
    parser.add_argument("--align",type=int,choices=(32,128),default=128)
    args = parser.parse_args()
    if bool(args.shards)!=bool(args.mask): parser.error('pass both shards and mask')
    with tempfile.TemporaryDirectory() as d:
        path = d+'/probe.so'
        subprocess.run(['cc','-shared','-fPIC','-O3',str(Path(__file__).with_name('scales.c')),'-o',path], check=True)
        lib = ct.CDLL(path)
        lib.test.argtypes = [ct.c_char_p,ct.c_int,ct.c_int]
        for bits in (0,1,2,3,4,8):
            row = bytes([0,(1<<bits)-1])*32
            assert check(lib,row,1)==4+bits*8
        assert check(lib,bytes([255])*344064,1)==21504
        assert check(lib,bytes(range(256))*1344,1)==365568
        assert lib.test(b'abc',3,1)<0
        if args.shards: probe(lib,args.shards,args.mask,args.align)
        else: print('Adaptive scale codec tests passed')
if __name__=='__main__': main()
