"""Recompute the v1.0 performance tables and figures without a GPU."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/v1"
TASKS = ("prose", "code", "json", "copy")
CONCURRENCY = (1, 2, 4)
MODES = (("Q5", "greedy", 1), ("Q45", "greedy", 3), ("Q45", "sample", 1))


def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def measure(batch):
    start = min(float(r["offset"]) + float(r["first"]) for r in batch)
    end = max(float(r["offset"]) + float(r["wall"]) for r in batch)
    stream = median((int(r["output"]) - 1) / (float(r["wall"]) - float(r["first"])) for r in batch)
    aggregate = sum(int(r["output"]) - 1 for r in batch) / (end - start)
    ttft = median(float(r["first"]) * 1000 for r in batch)
    return aggregate, stream, ttft


def matrix():
    batches = defaultdict(list)
    for r in read("decode.csv"):
        key = r["build"], r["mode"], r["task"], int(r["c"]), int(r["rep"])
        assert 0 < float(r["first"]) < float(r["wall"]) and float(r["offset"]) >= 0
        assert 1 <= int(r["output"]) <= 192
        if r["finish"] != "length" or int(r["output"]) != 192:
            assert r["mode"] == "sample" and r["finish"] == "stop"
        batches[key].append(r)
    references, results = {}, {}
    for build, mode, count in MODES:
        for task in TASKS:
            for c in CONCURRENCY:
                runs = []
                for rep in range(count):
                    batch = batches.pop((build, mode, task, c, rep))
                    assert [int(r["client"]) for r in batch] == list(range(c))
                    assert min(float(r["offset"]) for r in batch) == 0
                    cached = sum(int(r["prompt"]) for r in batch[:c // 2])
                    totals = {int(r["batch_cached"]) for r in batch}
                    assert len(totals) == 1 and 0 <= min(totals) <= sum(int(r["prompt"]) for r in batch)
                    if mode == "greedy":
                        assert totals == {cached}, (build, task, c, rep)
                    for r in batch:
                        sig = r["input_hash"], r["prompt"]
                        assert references.setdefault((mode, task, r["client"]), sig) == sig
                    if all(int(r["output"]) == 192 for r in batch):
                        runs.append(measure(batch))
                results[build, mode, task, c] = tuple(map(median, zip(*runs))) if len(runs) == count else None
    assert not batches
    return results


def context():
    rows = read("context.csv")
    assert len(rows) == 18
    results = {}
    for r in rows:
        key = r["name"]
        assert key not in results and int(r["cached"]) == 0
        assert float(r["wall"]) >= float(r["first"]) > 0
        tokens = int(r["prompt"])
        dec = (int(r["output"]) - 1) * 1e6 / int(r["decode_us"])
        pref = tokens * 1e6 / int(r["prefill_us"])
        results[key] = tokens, dec, pref, float(r["first"]), r["exact"]
    return results


def number(n, fr, places=1):
    s = f"{n:,.{places}f}"
    return s.replace(",", " ").replace(".", ",") if fr else s


def tables(rates, ctx, early, fr):
    def n(v, p=1):
        return number(v, fr, p)

    def lang(en, french):
        return french if fr else en

    names = [lang("French prose", "Prose FR"), "Python", "JSON", lang("Copy", "Copie")]
    rows = []
    for label, task in zip(names, TASKS):
        for c in CONCURRENCY:
            old = rates["Q5", "greedy", task, c][0]
            current, stream, first = rates["Q45", "greedy", task, c]
            change = 100 * (current / old - 1)
            sign = "+" if change > 0 else ""
            rows.append(f"| {label} | C{c} | {n(old)} | **{n(current)}** | {sign}{n(change)}% | {n(stream)} | {n(first, 0)} ms |")
    yield "matrix", rows

    rows = []
    for label, task in zip(names, TASKS):
        values = [rates["Q45", "sample", task, c] for c in CONCURRENCY]
        cells = [f"**{n(v[0])}** / {n(v[1])}" if v else "—" for v in values]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    yield "sample", rows

    rows = []
    labels = [names[0], lang("English prose", "Prose EN"), "Python · LRU + TTL",
              lang("Python refactor", "Refactorisation Python"), lang("Sampled French", "Prose FR échantillonnée")]
    for label, task in zip(labels, ("fr", "en", "code", "ide", "sampled")):
        initial = n(early[0][task], 2) if task in early[0] else "—"
        rows.append(f"| {label} | {initial} | {n(early[2][task], 2)} | **{n(ctx[task][1], 2)}** |")
    yield "initial", rows

    rows = []
    for key, (tokens, rate) in zip(("PF1K", "PF4K", "NDL4K", "NDL16K", "PF32K"), early[2]["short_prefill"] + early[2]["prefill"]):
        actual, _, now, first, check = ctx[key]
        assert actual == tokens and check == "True", key
        rows.append(f"| {n(tokens, 0)} | {n(actual, 0)} | {n(rate)} | **{n(now)}** | {n(now/rate, 2)}× | {n(first, 2)} s |")
    yield "prefill", rows

    rows = []
    for i in range(1, 9):
        key = f"{2**i}k"
        tokens, _, rate, first, check = ctx[key]
        assert check in ("True", "False")
        status = "✓" if check == "True" else "✗"
        rows.append(f"| {key.upper()} | {n(tokens, 0)} | **{n(rate)}** | {n(first, 2)} s | {status} |")
    yield "ladder", rows


def chart(rates, ctx, early, fr):
    def tr(en, french):
        return french if fr else en

    def n(v, places=1):
        return number(v, fr, places)

    white, muted, line = "#f4f7fc", "#a9bbd0", "#2c4259"
    old, mint, gold = "#92a9c5", "#5de2c0", "#ffbe68"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
           '<title>Mistral 5 Flash · 2 × GB10 · v1.0</title>',
           '<rect width="1600" height="900" fill="#091624"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size, color=white, weight=400, align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{text}</text>')

    def bar(x, y, width, height, color, radius=5):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{color}"/>')

    label(64, 71, "MISTRAL 5 FLASH    /    422B A24B", 39, white, 700)
    label(64, 120, "2 × NVIDIA GB10     ·     TP2 / RoCE     ·     EXL3 + MXFP4     ·     MTP", 26, muted)
    label(1536, 74, tr("RECIPE", "RECETTE") + "   v1.0", 33, mint, 700, "end")
    label(1536, 119, "Alexbob0   /   Q45", 24, muted, 400, "end")
    bar(64, 156, 1472, 2, line)
    bar(799, 201, 2, 530, line)
    for side in range(2):
        x = 64 + 784 * side
        color = gold if side else mint
        if side:
            title = tr("Cold prefill", "Préremplissage à froid")
            subtitle = tr("Input tok/s  ·  one run per length", "Tokens/s en entrée  ·  un essai par taille")
            pairs = [(n(tokens, 0), speed, ctx[key][2])
                     for key, (tokens, speed) in zip(("NDL4K", "NDL16K", "PF32K"), early[2]["prefill"])]
        else:
            title = tr("Decode  /  French prose", "Décodage  /  prose FR")
            subtitle = tr("Aggregate output tok/s  ·  greedy", "Tokens/s cumulés en sortie  ·  T = 0")
            pairs = [(f"C{c}", rates["Q5", "greedy", "prose", c][0],
                      rates["Q45", "greedy", "prose", c][0]) for c in CONCURRENCY]
        label(x, 236, title, 40, white, 700)
        label(x, 281, subtitle, 26, muted)
        bar(x, 325, 29, 15, old)
        label(x+42, 342, (("P4" if side else "Q5") + tr("  ·  start", "  ·  départ")), 25, old, 700)
        bar(x+265, 325, 29, 15, color)
        label(x+307, 342, tr("Q45  ·  now", "Q45  ·  actuel"), 25, color, 700)
        scale = (370 if side else 409) / max(max(a, b) for _, a, b in pairs)
        for i, (name, a, b) in enumerate(pairs):
            y = 410 + 121 * i
            label(x, y+28, name, 29, white, 700)
            pad = 133 if side else 87
            for j, (value, fill) in enumerate(((a, old), (b, color))):
                width = round(scale * value)
                bar(x+pad, y-16+j*40, width, 23, fill)
                label(x+pad+width+14, y+5+j*40, n(value), 27, fill, 700)
    bar(64, 762, 1472, 2, line)
    label(64, 816, tr("Q45   /   4 concurrent streams", "Q45   /   4 flux simultanés"), 27, white, 700)
    label(64, 856, tr("192 tokens per stream  ·  median of 3 runs",
                       "192 tokens par flux  ·  médiane de 3 essais"), 23, muted)
    for x, task, name in [(790, "code", "Python"), (1190, "json", "JSON")]:
        label(x, 814, name, 26, muted, 700)
        label(x, 858, n(rates["Q45", "greedy", task, 4][0]) + " tok/s", 35, mint, 700)
    return "\n".join(svg + ["</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rates, ctx = matrix(), context()
    early = json.loads((ROOT / "results/history/early.json").read_text())
    for fr, page, suffix in [(False, "README-v1.0.md", ""), (True, "GUIDE-v1.0.fr.md", ".fr")]:
        doc = ROOT / page
        content = doc.read_text()
        for key, rows in tables(rates, ctx, early, fr):
            start, end = f"<!-- {key} -->\n\n", f"<!-- /{key} -->"
            head, rest = content.split(start)
            section, tail = rest.split(end)
            header = section.splitlines()[:2]
            assert len(header) == 2 and header[1].startswith("|---")
            content = head + start + "\n".join(header + rows) + "\n\n" + end + tail
        svg = ROOT / f".github/recipe{suffix}.svg"
        for path, target in [(doc, content), (svg, chart(rates, ctx, early, fr))]:
            if args.write:
                path.write_text(target)
            else:
                assert path.read_text() == target, f"Run python3 -B tools/recipe.py --write for {path}"
    print("Recipe v1.0 verified. Matched Q5/Q45 requests, context timings and both languages.")


if __name__ == "__main__":
    main()
