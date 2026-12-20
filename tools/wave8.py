"""Recompute the paired prefill timings and quality deltas from public measurements."""
import csv
import json
import math
from pathlib import Path
import random
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "results/wave8"


def rows(filename):
    with (DATA / filename).open() as f:
        return list(csv.DictReader(f))


def verify():
    if not __debug__:
        raise SystemExit("Run without -O to enable validation.")
    summary = json.loads((DATA / "summary.json").read_text())
    perf = summary["performance"]
    trials = rows("trials.csv")
    assert len(trials) == 12
    times = {"control": [], "compact": []}
    for i, row in enumerate(trials):
        on = i % 4 in (1, 2)
        assert int(row["pair"]) == 1 + i // 2
        assert row["mode"] == ("compact" if on else "control")
        assert int(row["layer12_hits"]) == int(row["layer16_hits"]) == int(on)
        assert int(row["input_tokens"]) == 12288
        assert int(row["first_token"]) == perf["tokens"][i]
        slowest = max(float(row[f"rank{r}_ms"]) for r in range(2))
        times[row["mode"]].append(slowest)
    control, compact = times["control"], times["compact"]
    assert control == perf["control_ms"] and compact == perf["compact_ms"]
    savings = [x - y for x, y in zip(control, compact)]
    assert savings == perf["paired_savings_ms"]
    assert median(savings) == perf["median_paired_savings_ms"]
    assert sum(v > 0 for v in savings) == perf["paired_wins"]
    for i, (name, values) in enumerate(times.items()):
        assert math.isclose(12288000 / median(values), perf[f"{name}_tps"])
        assert math.isclose(12288000 * len(values) / sum(values), perf["aggregate_tps"][i])
    for key, fold in [("median", median), ("aggregate", sum)]:
        gain = 100 * (fold(control) / fold(compact) - 1)
        assert math.isclose(gain, perf[f"{key}_gain_pct"])
    q = summary["quality"]
    cases = rows("quality.csv")
    assert [int(r["case"]) for r in cases] == list(range(204))
    baseline = json.loads((DATA.parent / "p25/kl.json").read_text())
    for name in ("overall", "short", "long"):
        subset = [r for r in cases if name == "overall" or (int(r["length"]) > 2048) == (name == "long")]
        group = q["groups"][name]
        n = sum(int(r["positions"]) for r in subset)
        assert n == group["n"] == baseline[name]["n"]
        assert group["kl_compact"] == q["compact_vs_mxfp4"][name]["kl"]
        assert group["top1_compact"] == q["compact_vs_mxfp4"][name]["top1"]
        assert group["kl_control"] == baseline[name]["kl"]
        assert group["top1_control"] == baseline[name]["top1"]
        for field, column in [("kl_control", "ref_to_p25_kl"), ("kl_compact", "ref_to_compact_kl"),
                              ("kl_direct", "p25_to_compact_kl")]:
            avg = math.fsum(int(r["positions"]) * float(r[column]) for r in subset) / n
            assert math.isclose(avg, group[field])
        for field, column in [("top1_control", "p25_ref_matches"), ("top1_compact", "compact_ref_matches")]:
            assert math.isclose(sum(int(r[column]) for r in subset) / n, group[field])
        assert sum(int(r["changed"]) for r in subset) == group["top1_changed"]
        assert math.isclose(group["kl_compact"] - group["kl_control"], group["kl_delta"])

    # Resample whole conversations, then weight by scored positions within the draw.
    diffs = [(int(r["positions"]), float(r["ref_to_compact_kl"]) - float(r["ref_to_p25_kl"])) for r in cases]
    rng = random.Random(810)
    draws = []
    for _ in range(10000):
        sample = rng.choices(diffs, k=len(diffs))
        draws.append(sum(n * d for n, d in sample) / sum(n for n, _ in sample))
    draws.sort()
    for i, bound in zip((249, 9749), q["bootstrap_ci95_delta_kl"]):
        assert math.isclose(draws[i], bound)
    check = json.loads((DATA / "boundary-1024.json").read_text())
    edge = q["edges"]["1024"]
    assert [r["position"] for r in check] == list(range(1016, 1024))
    assert math.isclose(sum(r["kl"] for r in check) / 8, edge["kl"])
    assert sum(r["match"] for r in check) == edge["top1"]
    sizes = summary["memory"]["padded_rows_by_rank"]
    assert len(sizes) == 2 and all(set(rank) == {"12", "16"} for rank in sizes)
    # Two projections, 1,536 bytes per row and one scale byte per 32 weights.
    gib = [sum(rank.values()) * 1536 * 2 * 33 / 32 / 2**30 for rank in sizes]
    assert [round(v, 2) for v in gib] == [3.47, 3.44]
    return summary


if __name__ == "__main__":
    result = verify()
    p = result["performance"]
    g = result["quality"]["groups"]["overall"]
    print(f'Wave 8   {p["paired_wins"]}/6 wins   median {p["median_gain_pct"]:+.2f}%'
          f'   aggregate {p["aggregate_gain_pct"]:+.2f}%   {g["top1_changed"]}/{g["n"]} top-1 changes')
