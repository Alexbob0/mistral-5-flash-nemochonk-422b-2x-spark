"""Replay the P4 tasks and measure cold prefill with a six-digit retrieval check."""
import argparse
import json
from pathlib import Path
import sys

from performance import bench, load


def records(words, tag, needle):
    chunks = [f"Record {tag}-{i:05d}: distributed inference telemetry latency bandwidth matrix block verification sequence."
              for i in range(words // 18)]
    if needle:
        chunks.insert(len(chunks) // 2, f"CRITICAL_SECRET_KEY_{tag}: The exact verification code is {needle}. Remember it verbatim.")
        suffix = f"\n\nQuestion: What is the exact verification code for CRITICAL_SECRET_KEY_{tag}? Reply with the code only."
    else:
        suffix = "\n\nReply with the single word OK."
    return " ".join(chunks) + suffix


def measure(name, prompt, limit, expected=None, sample=False):
    before = load()
    if before["running"] or before["waiting"]:
        raise RuntimeError("Server busy")
    body = bench.chat(prompt, limit)
    if sample:
        body.update(temperature=0.7, top_p=0.95)
    _, row, reply, _ = bench.run(body)
    after = load()
    if after["requests_started"] - before["requests_started"] != 1:
        raise RuntimeError("Concurrent traffic")
    cached = after["tokens"]["prefill_cache"] - before["tokens"]["prefill_cache"]
    if cached:
        raise RuntimeError(f"{name} reused {cached} tokens. Start with a fresh prefix store.")
    times = {key + "_us": after["busy_us"][key] - before["busy_us"][key] for key in ("prefill", "decode")}
    result = {k: row[k] for k in ("input_hash", "output_hash", "prompt", "output", "first", "wall", "finish")}
    ok = reply.strip() == expected if expected else None
    data = dict(name=name, **result, **times, cached=cached, exact=ok)
    print(json.dumps(data), flush=True)
    print(name, row["prompt"], round(row["prompt"] * 1e6 / times["prefill_us"], 1), ok, file=sys.stderr)


def replay():
    for name, (prompt, limit) in json.loads(Path(__file__).with_name("p4-prompts.json").read_text()).items():
        measure(name, prompt, limit, sample=name == "sampled")
    for words, tag, needle in [(700, "PF1K", None), (2800, "PF4K", None),
                               (3400, "NDL4K", "ROCE-SM121A-7742-SPARK"),
                               (11200, "NDL16K", "DSA-P4-ALLOPT-9918-GB10"),
                               (22400, "PF32K", None)]:
        measure(tag, records(words, tag, needle), 32 if needle else 8, needle or "OK")


def ladder(tag):
    for power in range(11, 19):
        length = 2 ** power
        msg = bench.history(0, length)
        msg[0]["content"] = f"{tag}-{length}. " + msg[0]["content"]
        measure(f"{length // 1024}k", msg, 16, bench.tickets[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tag", default="Perf45")
    parser.add_argument("suite", choices=["p4", "ladder"])
    args = parser.parse_args()
    bench.base = f"http://127.0.0.1:{args.port}"
    bench.args = argparse.Namespace(timeout=600, temp=0.0, save=None)
    if args.suite == "p4":
        replay()
    else:
        ladder(args.tag)
