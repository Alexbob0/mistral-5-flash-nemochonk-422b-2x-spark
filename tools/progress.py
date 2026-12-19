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
    names = ["P5.2", "P6 V3", "P8", "P9", "P12", "P14 large", "P18 small", "P20", "P23", "P24"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="362" viewBox="0 0 1200 362" role="img" aria-labelledby="title desc">',
           '<title id="title">Mistral 5 Flash prefill throughput on two GB10 GPUs</title>',
           '<desc id="desc">Selected versions from 783 to 1,655 tokens per second. MiaAI Lab EXL3 starts at P23.</desc>',
           '<rect width="1200" height="362" rx="18" fill="#101925"/>',
           '<rect x="938" y="12" width="250" height="338" rx="12" fill="#2c2827"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']
    def label(x, y, text, size, color, weight=400, anchor="middle"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{text}</text>')
    label(32, 46, "Prefill · tokens/s", 28, "#f5f8fc", 700, "start")
    label(32, 78, "11 prompts  /  117,379 input tokens  /  no prefix hits", 18, "#bbc8d8", 400, "start")
    label(914, 46, "Earlier local quant", 21, "#83dece", 700, "end")
    label(1063, 46, "MiaAI Lab", 22, "#ffbd72", 700)
    label(1063, 77, "EXL3 · 3.0 bpw", 18, "#fbdabc")
    for y in (138,193,248,303):
        svg.append(f'<path d="M32 {y}H1168" stroke="#92a5ba" stroke-opacity="0.18"/>')
    for i, name in enumerate(names):
        x = 81 + 112*i if i < 8 else 1006 + 113*(i-8)
        height = round(scores[name]*0.11, 1)
        y = round(303-height, 1)
        color = "#6bd5c3" if i < 8 else "#ffb664"
        svg.append(f'<path d="M{x-35} 303 V{y+5:.1f} q0 -5 5 -5 h60 q5 0 5 5 V303Z" fill="{color}"/>')
        label(x, round(y-12, 1), f"{scores[name]:,.0f}", 22, "#f5f8fc", 700)
        label(x, 332, name.replace("large","L").replace("small","S"), 19, color, 700)
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to keep validation enabled.")
    content = chart(measure())
    if sys.argv[1:] == ["--write"]:
        CHART.write_text(content)
    elif not CHART.exists() or CHART.read_text() != content:
        sys.exit("Chart differs from results. Run python3 tools/progress.py --write")
