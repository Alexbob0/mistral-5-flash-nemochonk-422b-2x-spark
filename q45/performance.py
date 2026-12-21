"""Measure short streaming workloads on a quiet four-slot server. JSONL on stdout."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "q26/bench"))
import bench


def load():
    return json.loads(bench.get("v1/load"))


def matrix(sample, repeats):
    bench.args.temp = 0.6 if sample else 0  # Q5 serialized temperature as an integer.
    mode = "sample" if sample else "greedy"
    for rep in range(repeats):
        for kind in ("code", "prose", "json", "copy"):
            for count in (1, 2, 4):
                bodies = [bench.chat(bench.job(kind, i, int(sample)), 192) for i in range(count)]
                if sample:
                    for body in bodies:
                        body["top_p"] = 0.95
                before = load()
                bench.wave(f"{mode}-{kind}-{rep}-n{count}", bodies)
                if load()["requests_started"] - before["requests_started"] != count:
                    raise RuntimeError("Other traffic detected. Discard this run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    bench.base = f"http://127.0.0.1:{args.port}"
    bench.args = argparse.Namespace(timeout=600, save=None)
    matrix(args.sample, args.repeats)
