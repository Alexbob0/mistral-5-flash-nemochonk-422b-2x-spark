"""Generate the P25 README figure from the warm-engine, uncached HTTP runs."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
data = json.loads((root / "results/p25/7d.json").read_text())
runs = {r["name"]: r for r in data["results"]}
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="308" viewBox="0 0 1200 308" role="img" aria-labelledby="title desc">',
    '<title id="title">P25 7d prefill on two GB10 GPUs</title>',
    '<desc id="desc">Prompt throughput and mean time to first token with no cached tokens.</desc>',
    '<rect width="1200" height="308" rx="18" fill="#101925"/>',
    '<g font-family="DejaVu Sans, Arial, sans-serif">',
]


def label(x, y, text, size=20, fill="#f5f8fc", anchor="start", weight=400):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
               f'font-weight="{weight}" fill="{fill}">{text}</text>')


label(34, 46, "P25 7d   /   Prefill", 29, weight=700)
label(1166, 45, "MiaAI Lab EXL3    ·    2 × GB10    ·    local MTP", 21, "#ffbd72", "end", 700)
for x, title, anchor in [(34, "Clients", "start"), (295, "Input tokens", "end"),
                         (338, "Input tok/s", "start"), (1166, "Mean first token", "end")]:
    label(x, 90, title, 19, "#bbc8d8", anchor)
for i, key in enumerate(("cold_prefill_12k", "cold_prefill_20k", "cold4_long")):
    row = runs[key]
    assert row["cached"] == 0
    y = 132 + i * 50
    label(34, y, "4 clients" if i == 2 else "1 client", 21)
    label(295, y, f'{row["prompt"]:,.0f}', 22, anchor="end")
    width = round(row["pf_tps"] * 0.19)
    svg.append(f'<rect x="338" y="{y-20}" width="{width}" height="22" rx="5" fill="#83dece"/>')
    label(356 + width, y, f'{row["pf_tps"]:,.0f}', 23, "#83dece", weight=700)
    label(1166, y, f'{row["ttft_avg"]:.2f} s', 22, anchor="end")
label(34, 282, "Warm engine    /    No prefix hits    /    Two slots    /    Input tokens summed across clients", 18, "#bbc8d8")
svg.append("</g></svg>")
(root / ".github/p25.svg").write_text("\n".join(svg) + "\n")
