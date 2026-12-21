"""Recompute the Q26 tables from the public, content-free counters."""
import csv
import math
import json
from decimal import Decimal, ROUND_HALF_UP
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "results/q26"


def read(name):
    with (DATA / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def total(rows, field):
    return sum(int(r[field]) for r in rows)


def times(rows):
    v = sorted(float(r["first_s"]) for r in rows)
    return median(v), v[math.ceil(0.95 * len(v)) - 1], v[-1]


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    prefill = defaultdict(list)
    for r in read("prefill"):
        prefill[int(r["input"])].append(float(r["prefill_s"]))
    for size, seconds in prefill.items():
        assert len(seconds) == 4
        print("prefill", size, round(size / median(seconds), 2), "tok/s")

    groups = defaultdict(list)
    for r in read("groups"):
        groups[r["group"]].append(r)
    for name, g in groups.items():
        assert len(set(r["group_s"] for r in g)) == 1
        assert all(0 <= int(r["reused"]) <= int(r["input"]) for r in g)
        assert all(r["passed"] != "0" for r in g)
        if g[0]["suite"] in ("short", "context", "prediction", "compare"):
            rate = median(Decimal(r["decode_tok_s"]) for r in g).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            aggregate = total(g, "output") / float(g[0]["group_s"])
            if "n4" in name or g[0]["suite"] in ("short", "context"):
                print(name, f"individual {rate:.2f}, aggregate {aggregate:.2f} tok/s")
    for kind, seed in (("split", 7000), ("exact", 7010)):
        a, b = [groups[f"{kind}-{seed+i}-fork{i}-stage0"] for i in range(2)]
        assert len(a) == len(b) == 4 and total(a, "input") == total(b, "input") == 100968
        assert total(a, "reused") == 0
        ratio = float(a[0]["group_s"]) / float(b[0]["group_s"])
        print(kind, "reused", total(b, "reused"), f"{ratio:.3f}x")
        if kind == "split":
            assert total(b, "reused") == 75504 and round(ratio, 2) == 3.64
    for suite, n in (("share", 48), ("window", 16), ("diverge", 12)):
        rows = [r for g in groups.values() for r in g if r["suite"] == suite]
        assert len(rows) == total(rows, "passed") == n
    for name in ("cold-near-limit", "warm-near-limit", "edit-near-limit", "two-tokens-left"):
        g = groups[name]
        assert len(g) == 4 and all(int(r["input"]) + int(r["output"]) <= 262144 for r in g)
        print(name, "computed", total(g, "input") - total(g, "reused"),
              "last first content", times(g)[-1], "wall", g[0]["group_s"])
    assert total(groups["cold-near-limit"], "input") == 1048320
    assert total(groups["warm-near-limit"], "reused") == 1048320

    edits = defaultdict(list)
    for r in read("edits"):
        if int(r["step"]):
            edits[r["profile"]].append(r)
    for tag, g in edits.items():
        assert len(g) == total(g, "passed") == 22
        print(tag, "edits", total(g, "input") - total(g, "reused"), "median/p95/max", times(g))
    replay = defaultdict(list)
    for r in read("synthetic"):
        replay[r["profile"], r["run"]].append(r)
    assert len(replay) == 6
    for key, g in replay.items():
        normal = [r for r in g if int(r["reference_completed"])]
        assert len(normal) == 112 and len(g) == 114 and total(g, "input") == 9126044
        print(key, "reused", total(g, "reused"), "median/p95/max", times(normal),
              "exact", total(g, "exact") if key[1] != "sustained" else "unscored")
        if key[1] == "sustained":
            both = [r for r in normal if min(int(r["output"]), int(r["limit_tokens"])) >= 32]
            assert len(both) == 80 and total(g, "reused") == 8668880
            assert total(g, "output") == 20316 and total(g, "limit_tokens") == 26914
            assert sum(int(r["output"]) < int(r["limit_tokens"]) for r in g) == 33
            assert median(float(r["decode_tok_s"]) for r in both) == 42.8
            assert round(times(normal)[0], 3) == 0.583 and round(times(normal)[1], 3) == 7.114
    for profile, count in (("q21", 13), ("q26", 30)):
        g = [r for r in read("greedy") if r["profile"] == profile]
        assert total(g, "compared") == 30 and total(g, "matched") == count
    assert len(read("exact")) == 12 and total(read("exact"), "passed") == 10
    controls = json.loads((DATA / "controls.json").read_text())
    rotation = controls["rotation"]
    assert len(rotation) == 24 and all(r["exact"] for r in rotation)
    assert sum(r["phase"] == "exact" and r["first"] < .012 for r in rotation) == 12
    assert sum(bool(r["valid_python"]) for r in controls["modules"]) == 3
    assert sum(r["ok"] for r in controls["format_trials"] if r["kind"] != "module") == 45
    assert sum(r["ok"] for r in controls["format_trials"] if r["kind"] == "module") == 1
    print("Q26 checks passed. DeepSeek observations are aggregate references only.")


if __name__ == "__main__":
    main()
