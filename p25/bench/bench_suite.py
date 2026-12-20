#!/usr/bin/env python3
"""Standardized A/B benchmark suite for Mistral 5 P25 on http://127.0.0.1:8888."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.request as http
from datetime import datetime
from pathlib import Path

now = time.perf_counter

CASES = dict(
    fr="Décris en détail le cycle de vie des abeilles en 400 mots.",
    en="Explain how a compiler optimizes loops, with three examples. Use 400 words.",
    code="Implement a complete LRU cache with type hints, tests and docstrings in Python.",
    copy="Output this Python file verbatim and then add one test.\n"
    + "".join(f"def square_{i}(x):\n    return (x + {i}) ** 2\n\n" for i in range(12)),
)


def get(base, path):
    with http.urlopen(base + path, timeout=10) as r:
        return r.read()


def metrics(base):
    out = {}
    for line in get(base, "/metrics").decode().splitlines():
        if line.startswith("tensorfold:"):
            k, v = line.split()
            out[k[11:]] = float(v)
    return out


def health(base):
    h = json.loads(get(base, "/health"))
    assert h["status"] == "ok" and not h["warming"], h
    return h


def call_one(base, key, prompt, sync, max_tokens, temperature, top_p, seed=42, speed_policy=None):
    body = dict(
        model="dgx-spark",
        messages=[dict(role="user", content=prompt)],
        stream=True,
        max_tokens=max_tokens,
        enable_thinking=False,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    if speed_policy is not None:
        body['tf_m5_speed_policy'] = speed_policy
    req = http.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    if sync is not None:
        sync.wait(15)
    t0 = now()
    times = []
    chunks = []
    h = hashlib.sha256()
    done = False
    u = None
    reason = None
    with http.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            x = json.loads(line[6:])
            ch = x["choices"][0]
            txt = ch["delta"].get("content", "")
            if txt:
                times.append(now() - t0)
                chunks.append(txt)
                h.update(txt.encode())
            if "usage" in x:
                u = x["usage"]
                reason = ch["finish_reason"]
    dt = now() - t0
    assert done and u and times, f"incomplete response for {key}: done={done} u={u}"
    gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
    max_gap = max(gaps) if gaps else 0.0
    decode_s = max(times[-1] - times[0], 1e-6)
    gen = u["completion_tokens"]
    dec_tps = (gen - 1) / decode_s if gen > 1 else 0.0
    return dict(
        case=key,
        start=t0,
        elapsed=dt,
        ttft=times[0],
        last=times[-1],
        max_gap=max_gap,
        decode_tps=dec_tps,
        gen=gen,
        prompt=u["prompt_tokens"],
        finish=reason,
        sha256=h.hexdigest(),
        preview="".join(chunks)[:100],
    )


def run_wave(base, items, max_tokens, temperature, top_p, seed=42, speed_policy=None):
    h = health(base)
    if h["requests_running"] or h["requests_waiting"]:
        raise RuntimeError("Service busy")
    before = metrics(base)
    c = len(items)
    sync = threading.Barrier(c)
    with cf.ThreadPoolExecutor(c) as pool:
        futs = [
            pool.submit(call_one, base, k, p, sync, max_tokens, temperature, top_p, seed, speed_policy)
            for k, p in items
        ]
        results = [f.result() for f in futs]
    after = metrics(base)
    start = min(r["start"] for r in results)
    for r in results:
        r["start"] -= start
    keys = [
        "requests_started_total",
        "generation_tokens_total",
        "prompt_tokens_total",
        "prompt_tokens_cached_total",
        "request_prefill_seconds_sum",
        "request_decode_seconds_sum",
        "decode_rounds_total",
        "mtp_drafted_total",
        "mtp_accepted_total",
        "mtp_adaptive_rounds_total",
        "mtp_speed_rounds_total",
        "mtp_speed_limited_total",
        "prefill_busy_seconds_total",
    ]
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in keys}
    if d["requests_started_total"] != c:
        raise RuntimeError("Other requests during the measurement")
    wall = max(r["start"] + r["elapsed"] for r in results)
    return dict(wall=wall, metrics=d, requests=results)


def reset_slots(base, tag):
    run_wave(
        base,
        [(f"rst-a-{tag}", f"Reset alpha {tag}. Reply A."), (f"rst-b-{tag}", f"Reset beta {tag}. Reply B.")],
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
    )


def summarize_wave(name, w):
    m = w["metrics"]
    reqs = w["requests"]
    gen = m["generation_tokens_total"]
    rounds = m["decode_rounds_total"]
    drafted = m["mtp_drafted_total"]
    acc = m["mtp_accepted_total"]
    prompt = m["prompt_tokens_total"]
    cached = m["prompt_tokens_cached_total"]
    comp = prompt - cached
    pf_s = m["prefill_busy_seconds_total"]
    dec_s = m["request_decode_seconds_sum"]
    max_gap = max(r["max_gap"] for r in reqs)
    avg_ttft = statistics.mean(r["ttft"] for r in reqs)
    dec_tps_list = [r["decode_tps"] for r in reqs]
    tot_gen_s = gen / max(w["wall"], 1e-6)
    pf_tps = comp / pf_s if pf_s > 0 else 0.0
    acc_pct = (100.0 * acc / drafted) if drafted > 0 else 0.0
    tok_per_round = gen / rounds if rounds > 0 else 0.0
    print(
        f"[{name}] wall={w['wall']:.2f}s prompt={int(prompt)}(cached={int(cached)}) "
        f"pf_tps={pf_tps:.1f} gen={int(gen)} agg_tok_s={tot_gen_s:.2f} "
        f"per_req_dec_tps={[round(x,2) for x in dec_tps_list]} "
        f"ttft_avg={avg_ttft:.2f}s max_gap={max_gap:.3f}s "
        f"rounds={int(rounds)} tok/rnd={tok_per_round:.2f} "
        f"mtp={int(acc)}/{int(drafted)}({acc_pct:.1f}%)"
    )
    return dict(
        name=name,
        wall=w["wall"],
        prompt=prompt,
        cached=cached,
        pf_tps=pf_tps,
        gen=gen,
        agg_tok_s=tot_gen_s,
        per_req_dec_tps=dec_tps_list,
        ttft_avg=avg_ttft,
        max_gap=max_gap,
        rounds=rounds,
        tok_per_round=tok_per_round,
        mtp_acc=acc,
        mtp_drafted=drafted,
        hashes={r["case"]: r["sha256"] for r in reqs},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8888")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompt-tag")
    ap.add_argument("--tests", default="prefill,greedy,sample,cold4,prefix")
    args = ap.parse_args()
    tests = set(args.tests.split(","))
    prompt_tag = args.prompt_tag or args.tag
    report = dict(tag=args.tag, prompt_tag=prompt_tag, time=datetime.now().astimezone().isoformat(), results=[])

    if "prefill" in tests:
        # Cold prefill at ~12k tokens and ~25k tokens
        reset_slots(args.base, f"{prompt_tag}-pf0")
        needle = "ORION-8421-SIGMA-77"
        body_12k = (
            f"Run {prompt_tag} pf12k. Remember the code {needle}.\n"
            + (" alpha beta gamma delta" * 3050)
            + "\nRepeat only the exact code above."
        )
        w = run_wave(args.base, [("pf12k", body_12k)], max_tokens=16, temperature=0.0, top_p=1.0)
        s = summarize_wave("cold_prefill_12k", w)
        s["needle_ok"] = needle in w["requests"][0]["preview"]
        print(f"  needle_ok={s['needle_ok']} preview={w['requests'][0]['preview']!r}")
        report["results"].append(s)

        body_20k = (
            f"Run {prompt_tag} pf20k. Remember the code {needle}.\n"
            + (" epsilon zeta eta theta" * 5000)
            + "\nRepeat only the exact code above."
        )
        w = run_wave(args.base, [("pf20k", body_20k)], max_tokens=16, temperature=0.0, top_p=1.0)
        s = summarize_wave("cold_prefill_20k", w)
        s["needle_ok"] = needle in w["requests"][0]["preview"]
        print(f"  needle_ok={s['needle_ok']} preview={w['requests'][0]['preview']!r}")
        report["results"].append(s)

    if "greedy" in tests:
        items = list(CASES.items())
        # C1 greedy (all 4 cases sequentially)
        c1_waves = []
        for k, p in items:
            w = run_wave(args.base, [(k, p)], max_tokens=128, temperature=0.0, top_p=1.0)
            c1_waves.append(summarize_wave(f"c1_greedy_{k}", w))
        report["results"].extend(c1_waves)
        # C2 greedy (2 pairs)
        for i in range(0, 4, 2):
            w = run_wave(args.base, items[i : i + 2], max_tokens=128, temperature=0.0, top_p=1.0)
            report["results"].append(summarize_wave(f"c2_greedy_pair{i//2}", w))

    if "sample" in tests:
        items = list(CASES.items())
        # C1 sampled T=0.7 top_p=0.95
        for k, p in items:
            w = run_wave(args.base, [(k, p)], max_tokens=128, temperature=0.7, top_p=0.95, seed=42)
            report["results"].append(summarize_wave(f"c1_sample_{k}", w))
        # C2 sampled T=0.7 top_p=0.95
        for i in range(0, 4, 2):
            w = run_wave(args.base, items[i : i + 2], max_tokens=128, temperature=0.7, top_p=0.95, seed=42)
            report["results"].append(summarize_wave(f"c2_sample_pair{i//2}", w))

    if "cold4" in tests:
        reset_slots(args.base, f"{prompt_tag}-c4")
        long_items = [
            (k, f"Reference {k} ({prompt_tag}). Ignore the filler below.\n" + (" hello" * 12400) + "\n" + v)
            for k, v in CASES.items()
        ]
        w = run_wave(args.base, long_items, max_tokens=32, temperature=0.0, top_p=1.0)
        report["results"].append(summarize_wave("cold4_long", w))

    if "prefix" in tests:
        # Test prefix resumption across 12288 grid after active interleave
        reset_slots(args.base, f"{prompt_tag}-pfx")
        base_txt = f"PrefixCheck {prompt_tag}.\n" + (" hello" * 12400) + "\n"
        w1 = run_wave(args.base, [("pfx1", base_txt + "Say OK.")], max_tokens=8, temperature=0.0, top_p=1.0)
        report["results"].append(summarize_wave("prefix_turn1", w1))
        w2 = run_wave(args.base, [("pfx2", base_txt + "Now say YES.")], max_tokens=8, temperature=0.0, top_p=1.0)
        report["results"].append(summarize_wave("prefix_turn2_reuse", w2))

    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
