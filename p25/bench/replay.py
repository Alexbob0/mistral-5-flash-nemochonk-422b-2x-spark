"""Verify archived measurements without the checkpoint, GPUs or an HTTP server."""
import json
from pathlib import Path

from compare import CASES, summarize


def read(name):
    path = Path(__file__).resolve().parents[2] / "results" / "p25" / f"{name}.json"
    return json.loads(path.read_text())


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the consistency checks are enabled.")
    results = {r["name"]: r for r in read("7d")["results"]}
    for name in ("cold_prefill_12k", "cold_prefill_20k", "cold4_long"):
        row = results[name]
        assert row["cached"] == 0
        print(f'{name:20} {int(row["prompt"]):6,} tokens   {row["pf_tps"]:7.1f} tok/s')
    assert results["prefix_turn2_reuse"]["cached"] == 12288
    reference = {k: results[f"c1_greedy_{k}"]["hashes"][k] for k in CASES}
    data = read("pairs")
    records = data["records"]
    assert len(records) == 16
    assert {(p["key"], p["index"]) for p in records} == {(k, i) for k in CASES for i in range(4)}
    for pair in records:
        for mode in ("off", "on"):
            trial = pair[mode]
            assert trial["gen"] == 128 and trial["prompt"] == trial["cached"]
            assert trial["policy"] == (mode == "on")
            assert trial["sha256"] == reference[pair["key"]]
    report = summarize(records, reference)
    assert report == data["summary"]
    total = report["all"]
    print(f'Policy off {total["off"]:.2f} tok/s, on {total["on"]:.2f} tok/s '
          f'({total["delta_pct"]:+.2f}%), {total["equal"]}/{total["total"]} equal replies')
    checks = read("quality")
    assert len(checks) == 12
    assert all(r["hashes"][0] == r["hashes"][1] and r["off"] == r["on"] for r in checks)
    print(f'Exact answers in each mode   {sum(r["off"] for r in checks)}/{len(checks)}')
    assert read("api")["invalid"] == [400] * 5
    probe = read("probe")["cache"]
    assert probe[0]["hashes"] == probe[1]["hashes"] != probe[2]["hashes"]
    a, b, c, d = read("sampling-order")
    assert a == c and b == d and a["order"] == b["order"][::-1]
    assert dict(zip(a["order"], a["slots"])) == dict(zip(b["order"], b["slots"]))
    assert all(a["hashes"][k] != b["hashes"][k] for k in a["order"])
    print("Fixed seed reproduced in isolation. Both sampled replies changed with admission order.")
    kl = read("kl")
    assert kl["short"]["n"] + kl["long"]["n"] == kl["overall"]["n"] == 6536
    for group in ("overall", "long"):
        row = kl[group]
        print(f'7d {group:8} {row["n"]:5} positions   KL {row["kl"]:.6f}   top-1 {row["top1"]:.2%}')


if __name__ == "__main__":
    main()
