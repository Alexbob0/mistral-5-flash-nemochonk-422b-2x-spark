"""Recompute the release figures offline with Python 3."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
if not __debug__:
    raise RuntimeError("Run without -O")


def read(name, count):
    rows = [json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text().splitlines()]
    assert len(rows) == count and all(x.get("ok", True) for x in rows), name
    return rows


def prefill(name, size):
    rows = read(name, 2 * size)
    pairs = {}
    for a, b in zip(rows[::2], rows[1::2]):
        n = a["prompt"]
        assert a["phase"] == "cold" and b["phase"] == "repeat"
        assert a["cached"] == 0 and b["cached"] == b["prompt"] == n
        assert a["sha256"] == b["sha256"] and a["seed"] == b["seed"]
        assert a["finish"] == b["finish"] == "stop" and a["out"] == b["out"] == 2
        assert a.get("request") == b.get("request")
        pairs[n, a["seed"]] = a
    assert len(pairs) == size
    for n in sorted({k[0] for k in pairs}):
        rates = [n / r["first"] for r in pairs.values() if r["prompt"] == n]
        print(name, n, len(rates), round(median(rates), 2), "tok/s")
    return pairs


private = prefill("prefill", 26)
published = prefill("endpoint", 5)
prefill("startup", 3)
for k, row in published.items():
    assert all(row[field] == private[k][field] for field in ("request", "sha256"))
paired = [k for k in published if k[0] == 262144]
assert len(paired) == 2
p, q = [median(k[0] / group[k]["first"] for k in paired) for group in (private, published)]
print("256K paired change", round(100 * (q / p - 1), 2), "%")
extra, = read("additional", 1)
assert extra["cached"] == 0 and extra["prompt"] == 262144
print("Independent 256K", round(262144 / extra["first"], 2), "tok/s")
restore, = read("restore", 1)
assert restore["restored"] == [1, 1] and restore["prompt"] == restore["cached"] == 81920
print("Restore", round(restore["first"] * 1000), "ms")
decode = read("decode", 6)
for a, b in zip(decode[:3], decode[3:]):
    assert all(a[k] == b[k] for k in ("task", "input_hash", "output_hash", "output", "finish"))
    assert a["prompt"] == a["cached"] == b["prompt"] == b["cached"]
    print(a["task"], round(median([a["tok_s"], b["tok_s"]]), 2), "tok/s")

original, cached = [read(name, 25) for name in ("original", "cached")]
for a, b in zip(original[:-1], cached[:-1]):
    assert all(a[k] == b[k] for k in ("name", "n", "source", "projection", "answer"))
    assert a["miss"] == (a["name"] != "raw")
    assert b["miss"] == (b["name"] in ("cold", "changed"))
    assert b["pixel_hit"] == (b["name"] in ("metadata", "webp"))
for width in (336, 672, 896):
    rates = []
    for group in (original, cached):
        shots = [r for r in group[:-1] if r["n"] == width]
        assert len(shots) == 8 and len({r["projection"] for r in shots[:-1]}) == 1
        assert shots[0]["projection"] != shots[-1]["projection"]
        times = [r["first"] for r in shots if r["name"] in ("metadata", "webp")]
        assert len(times) == 5
        rates.append(round(median(times) * 1000, 1))
    print("Re-encoded", width, *rates, "ms")
x, y = original[-1], cached[-1]
assert (x["miss"], y["miss"], y["hit"]) == (4, 1, 3)
assert len(x["rows"]) == len(y["rows"]) == 4
assert [(r["source"], r["answer"]) for r in x["rows"]] == [(r["source"], r["answer"]) for r in y["rows"]]
print("Four clients", round(x["elapsed"], 3), round(y["elapsed"], 3), "s")
for r in read("vision", 23):
    assert r["expected"].lower() == r["answer"].strip().strip(" .!\n*").lower()

edits = read("edits", 32)
for kind in ("edit", "json"):
    sides = [{r["i"]: r for r in edits if r["kind"] == kind and r["copy"] == flag} for flag in (False, True)]
    a, b = sides
    assert set(a) == set(b) == set(range(8))
    for k in a:
        assert all(a[k][key] == b[k][key] for key in ("common_hash", "output_hash", "output", "prompt"))
        assert a[k]["valid"] and b[k]["valid"] and a[k]["finish"] == b[k]["finish"] == "stop"
        assert sorted([a[k]["cached"], b[k]["cached"]]) == [0, a[k]["prompt"]]
    rates = [median(r["tok_s"] for r in side.values()) for side in sides]
    print(kind, *rates, "tok/s", round(100 * (rates[1] / rates[0] - 1), 2), "%")
print("Recipe 1.1 verified")
