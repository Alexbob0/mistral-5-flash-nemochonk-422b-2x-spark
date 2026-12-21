"""Generate W2 zero-column masks from available native MXFP4 shards, CPU only."""
import argparse
import json
import os
from pathlib import Path
import struct
from probe import header


def mask(w2):
    # Each nibble is E2M1. Treat both signs of zero as zero.
    seen = 0
    for i in range(0, len(w2), 3584):
        seen |= int.from_bytes(w2[i:i+3584], 'little')
    row = seen.to_bytes(3584, 'little')
    bits = bytearray(896)
    for i, t in enumerate(row):
        pair = int((t & 7) == 0) | (int((t & 112) == 0) << 1)
        bits[i//4] |= pair << (2*(i%4))
    return bits


def main():
    if not __debug__:
        raise SystemExit("Run without -O so tensor checks are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shards', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--layer', help='Only one numbered backbone layer')
    args = parser.parse_args()
    descriptors, data = {}, bytearray()
    for path in sorted(args.shards.glob('consolidated-*.safetensors')):
        with path.open('rb') as f:
            entries, offset = header(f)
            for k, t in entries.items():
                if '.experts.' not in k or not k.endswith('.w2.weight'):
                    continue
                if args.layer and not k.startswith(f'layers.{args.layer}.'):
                    continue
                assert t['dtype']=='U8' and t['shape']==[1536,3584]
                name = k.removesuffix('.weight')+'.zero_col_mask'
                a,b = t['data_offsets']
                assert b-a==1536*3584 and name not in descriptors
                w2 = os.pread(f.fileno(), b-a, offset+a)
                assert len(w2)==b-a
                descriptors[name] = dict(dtype='U8',shape=[896],data_offsets=[len(data),len(data)+896])
                data.extend(mask(w2))
    if not descriptors:
        parser.error('No matching native experts')
    raw = json.dumps(descriptors,separators=(',',':')).encode()
    raw += b' '*(-len(raw)%8)
    with args.output.open('xb') as f:
        f.write(struct.pack('<Q',len(raw)))
        f.write(raw)
        f.write(data)
    print(len(descriptors),'masks,',int.from_bytes(data,'little').bit_count(),'zero channels')


if __name__ == '__main__':
    main()
