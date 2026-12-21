"""Feed 8 resident layer-12 experts at a time to the isolated CUDA benchmark."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import os
import subprocess
from probe import header


def tensor(f, h, start, key, shape):
    row = h[key]
    a, b = row['data_offsets']
    if row['dtype'] != 'U8' or row['shape'] != shape or b-a != shape[0]*shape[1]:
        raise ValueError(f'Bad tensor {key}')
    raw = os.pread(f.fileno(), b-a, start+a)
    if len(raw) != b-a:
        raise IOError(key)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shards', type=Path)
    parser.add_argument('ttgai', type=Path)
    parser.add_argument('cubin', type=Path)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--groups', type=int, default=64, choices=range(1,65))
    args = parser.parse_args()
    with ExitStack() as stack:
        sources = {}
        for path in sorted(args.shards.glob('consolidated-*.safetensors')):
            f = stack.enter_context(path.open('rb'))
            h, start = header(f)
            for key in h:
                if key.startswith('layers.12.experts.') and key.endswith('.w1.weight'):
                    expert = int(key.split('.')[3])
                    if expert in sources:
                        raise ValueError('Duplicate expert')
                    sources[expert] = f, h, start
        if set(sources) != set(range(512)):
            raise ValueError('Need all 512 L12 experts')
        f = stack.enter_context(args.ttgai.open('rb'))
        fixed = (f, *header(f))
        proc = stack.enter_context(subprocess.Popen(
            [str(args.executable.resolve()), str(args.cubin), str(args.groups)], stdin=subprocess.PIPE))
        with proc.stdin:
            for e in range(8*args.groups):
                prefix = f'layers.12.experts.{e}.'
                for source, width in ((sources[e],7168),(fixed,1920)):
                    for name, shape in [('w1.weight',[width,768]),('w1.weight_scale',[width,48]),
                                        ('w2.weight',[1536,width//2]),('w2.weight_scale',[1536,width//32])]:
                        proc.stdin.write(tensor(*source,prefix+name,shape))
        if proc.wait():
            raise SystemExit(proc.returncode)


if __name__ == '__main__':
    main()
