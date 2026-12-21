"""Run three matched B1/B2/B4 sequences per task on a quiet Q45 service."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'q26/bench'))
import bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8888)
    args = parser.parse_args()
    bench.base = f'http://127.0.0.1:{args.port}'
    bench.args = argparse.Namespace(timeout=120, temp=0.0, save=None)
    health = json.loads(bench.get('health'))
    if health['lanes'] != 4 or health['context_length'] != 1048576:
        raise RuntimeError('Expected four lanes and shared 1M pool')
    counter = bench.metrics()['requests_started_total']
    for rep in range(1,4):
        for kind, temp, top_p in [('json',0.0,1.0), ('code',0.6,0.95)]:
            bench.args.temp = temp
            for n in (1,2,4):
                before = bench.metrics()
                if before['requests_started_total'] != counter or before['requests_running'] or before['requests_waiting']:
                    raise RuntimeError('Concurrent traffic detected')
                bodies = [dict(bench.chat(bench.job(kind,i,int(temp>0)),192),
                               temperature=temp, top_p=top_p) for i in range(n)]
                bench.wave(f'r{rep}-{kind}-n{n}',bodies)
                counter += n
                if bench.metrics()['requests_started_total'] != counter:
                    raise RuntimeError('Unexpected request count')


if __name__ == '__main__':
    main()
