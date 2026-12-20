"""Recompute the prefill milestones and the matched P23/P24 decode table."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / ".github/prefill.svg"


def read(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


def measure():
    groups = defaultdict(list)
    for row in read("prefill.csv"):
        groups[row["version"]].append(row)
    scores = {}
    print("Version       Input tok/s  Time (s)  TTFT at 20,175 (s)")
    for name, rows in groups.items():
        lengths = [int(x["input_tokens"]) for x in rows]
        assert [int(x["prompt_id"]) for x in rows] == list(range(1, 12))
        assert lengths == [3602,10988,20175,11010,10973,4365,4336,4348,15859,15885,15838]
        assert all(int(x["cached_tokens"]) == 0 for x in rows)
        assert all(x["checkpoint"] == ("MiaAI-Lab" if name.startswith(("P23","P24")) else "earlier-local") for x in rows)
        duration = sum(float(x["prefill_s"]) for x in rows)
        scores[name] = sum(lengths) / duration
        print(f'{name:13} {scores[name]:11,.2f} {duration:9.2f} {float(rows[2]["ttft_s"]):19.2f}')
    assert len(scores) == 24
    print(f"Earlier quant, P5.2 to P20: {scores['P20']/scores['P5.2']:.3f}x")
    print(f"P8 to P9: {scores['P9']/scores['P8'] - 1:+.1%}")
    print(f"Warm P22 to P23: {scores['P23 warm']/scores['P22 warm'] - 1:+.2%}")
    quality = json.loads((ROOT / "results/quality/checkpoints.json").read_text())
    assert all(row["n"] == 6536 and row["reference"] == "local MXFP4" for row in quality.values())
    old, mia = quality["P22"], quality["P23"]
    print(f"P22 to P23 KL: {mia['kl']/old['kl'] - 1:+.1%}  Extra top-1 matches: {round((mia['top1'] - old['top1']) * old['n'])}")
    print("Decode        P23       P24     Change   Same outputs")
    pairs = defaultdict(list)
    for row in read("decode.csv"):
        pairs[row["case"], row["version"]].append(row)
    assert len(pairs) == 12
    for case in ("fr", "en", "code", "copy", "mid", "dsa"):
        prompts = [sorted((x["run"], x["prompt_tokens"]) for x in pairs[case, v]) for v in ("P23","P24")]
        assert prompts[0] == prompts[1]
        def rate(version):
            rows = pairs[case, version]
            assert sorted(x["run"] for x in rows) == ["0","1"]
            assert all(int(x["completion_tokens"]) == 128 for x in rows)
            return sum(int(x["completion_tokens"]) - 1 for x in rows) / sum(float(x["decode_s"]) for x in rows)
        before, after = rate("P23"), rate("P24")
        same = sum(int(x["matches_p23"]) for x in pairs[case,"P24"])
        print(f'{case:8} {before:9.2f} {after:9.2f} {after/before-1:+10.2%} {same:8}/2')
    return scores


def chart(scores):
    from charts import history
    return history(scores)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to keep validation enabled.")
    content = chart(measure())
    if sys.argv[1:] == ["--write"]:
        CHART.write_text(content)
    elif not CHART.exists() or CHART.read_text() != content:
        sys.exit("Chart differs from results. Run python3 tools/progress.py --write")
