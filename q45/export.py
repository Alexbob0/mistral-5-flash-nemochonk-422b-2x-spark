"""Convert the synthetic benchmark JSONL files to two CSVs. Never exports replies."""
import argparse
import csv
import json
from pathlib import Path


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def decode(root, history):
    files = [("Q45", root / (mode + ".jsonl")) for mode in ("greedy", "sample")]
    if history:
        files.insert(0, ("Q5", history))
    for build, path in files:
        for group in records(path):
            name = group["name"]
            if build == "Q5":
                if name == "mixed":
                    continue
                name = "greedy-" + name
            mode, task, rep, c = name.split("-")
            delta = group["delta"]
            assert len(group["rows"]) == int(c[1:]) == delta["requests_started_total"]
            for i, row in enumerate(group["rows"]):
                yield dict(build=build, mode=mode, task=task, c=c[1:], rep=rep, client=i,
                           batch_cached=int(delta.get("prompt_tokens_cached_total", 0)),
                           **{key: row[key] for key in ("input_hash", "output_hash", "prompt",
                                                      "output", "offset", "first", "wall", "finish")})


def write(path, rows):
    rows = list(rows)
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--history", type=Path, help="Optional original Q5 short.jsonl")
    args = parser.parse_args()
    write(args.folder / "decode.csv", decode(args.folder, args.history))
    write(args.folder / "context.csv", (row for suite in ("p4", "ladder")
                                       for row in records(args.folder / (suite + ".jsonl"))))
