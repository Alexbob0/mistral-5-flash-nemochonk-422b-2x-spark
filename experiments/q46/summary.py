"""Recompute the L12 comparisons from raw CUDA event samples, without a GPU."""
import csv
from math import ceil, isfinite, sqrt
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / 'gpu-data'
MODES = ('native','fixed','q45','raw32','packed128','packed32','vector32','hw32')


def read(name):
    with name.open() as f:
        rows = list(csv.DictReader(f))
    items = {(r['mode'],int(r['group'])): r for r in rows}
    assert len(items) == len(rows) == 64*len(MODES)
    return items


def values(row):
    times = [float(row[f'us{i}']) for i in range(8)]
    assert all(0 < t < 100000 for t in times)
    return median(times)


def metrics(row):
    v = tuple(float(row[k]) for k in ('reference_sq','error_sq','max_abs','unequal'))
    assert all(isfinite(x) and x >= 0 for x in v)
    assert v[0] > 0 and v[3] <= 8*1536*4
    return v


def summary():
    ref = read(DATA / 'run1-0.csv')
    totals = {}
    for mode in MODES:
        stats = [metrics(ref[mode,g]) for g in range(64)]
        for g,v in enumerate(stats):
            assert v[0] == metrics(ref['native',g])[0]
            if mode == 'native':
                assert v[1:] == (0,0,0)
            if mode in MODES[3:]:
                assert v == metrics(ref['raw32',g])
        err = sqrt(sum(v[1] for v in stats)/sum(v[0] for v in stats))
        assert mode not in MODES[3:] or err < 1e-6
        totals[mode] = [err, max(v[2] for v in stats), int(sum(v[3] for v in stats))]
    print('L12 relative L2 / max absolute / unequal of 3145728',totals)
    for host in (0,1):
        times = {key: [] for key in MODES}
        for rep in (1,2,3):
            run = read(DATA / f'run{rep}-{host}.csv')
            for key in ref:
                assert metrics(run[key]) == metrics(ref[key])
                times[key[0]].append(values(run[key]))
        med = {key: median(group) for key, group in times.items()}
        for key in MODES:
            p95 = sorted(times[key])[ceil(len(times[key])*.95)-1]
            print(f'GB10 {host} {key:10s} median {med[key]:.2f} p95 {p95:.2f} us')
        for key, base in [('vector32','packed32'),('hw32','packed32'),('hw32','vector32'),
                          ('hw32','raw32'),('hw32','q45'),('hw32','native')]:
            wins = sum(a < b for a,b in zip(times[key],times[base]))
            print(f'{key} vs {base}: {100*(med[key]/med[base]-1):+.2f}% time, faster on {wins}/192 groups')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    summary()
