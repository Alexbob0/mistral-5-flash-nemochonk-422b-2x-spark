"""Generate a separate hybrid configuration and one TP2 manifest."""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import prepare as mia

# Checksums from TTGAI revision ad015955e04c32b54ed38f74f515667fb73bdd0e
LAYERS = {
    5: (2560, "f78dd37fc4bdaba85252862c23514605f23964b6c107846be7b5be48a6450421"),
    12: (1920, "4d3c8314825d60416a01ec8e3536d8ae79bb3a4c2d5f5a914ea657cae77e9afe"),
    16: (1792, "10263ddf439045131cb6c43dc6b9dceff195dfb81929ade14ede85c8bd36ffa0"),
}


def hybrid(mapping, sparse, rank):
    result = {k: v for k, v in mapping.items()
              if not (mia.EXPERT.match(k) and int(k.split('.')[1]) in LAYERS)}
    if len(mapping) - len(result) != 6144:
        raise ValueError("Expected three complete EXL3 layers")
    for layer, (_, expected) in LAYERS.items():
        path = sparse / f"moe-L{layer:02d}.safetensors"
        if mia.sha(path) != expected:
            raise ValueError(f"Unexpected TTGAI file {path}")
        for expert in range(256 * rank, 256 * (rank + 1)):
            for suffix in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                result[f"layers.{layer}.experts.{expert}.{suffix}"] = str(path.resolve())
    if len(result) != 74840:
        raise ValueError("Unexpected hybrid tensor count")
    return result


def config(model, output):
    params = json.loads((model / 'params.json').read_text())
    params['mxfp4_pruned_experts'] = {str(k): v[0] for k, v in LAYERS.items()}
    (output / 'params.json').write_text(json.dumps(params, indent=2) + '\n')
    shutil.copyfile(model / 'tekken.json', output / 'tekken.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('rank', type=int, choices=(0, 1))
    parser.add_argument('mtp', type=Path)
    parser.add_argument('sparse', type=Path)
    parser.add_argument('output', type=Path, help='New directory on this rank')
    args = parser.parse_args()
    model = args.model.resolve()
    mia.verify(model, full=True)
    mapping = {k: str(model / v) for k, v in mia.main_map(model, args.rank).items()}
    mia.add_mtp(mapping, args.mtp, args.rank)
    data = dict(schema='tensorfold.mistral5.multi_root_manifest.v2', rank=args.rank,
                model='NemoChonk-Flash-422B-A24B-Preview-Hybrid-EXL3-33L-MXFP4-3L',
                revision=mia.LOCK['revision'], weight_map=hybrid(mapping, args.sparse, args.rank))
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    config(model, args.output)
    (args.output / 'manifest.json').write_text(json.dumps(data, separators=(',', ':')))
    print('Hybrid configuration written to', args.output)


if __name__ == '__main__':
    main()
