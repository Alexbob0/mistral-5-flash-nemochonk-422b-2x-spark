# Recipe v1.0 · Measurement notebook

[English tables](../../README-v1.0.md#performance) · [Tableaux français](../../GUIDE-v1.0.fr.md#performances) · [Per-stream data](decode.csv) · [Context data](context.csv) · [Calculator](../../tools/recipe.py)

All v1.0 runs were collected on 21 December 2026 on two ASUS Ascent GX10 systems over RoCEv2. Both ranks used the [Q45 server and CUDA module](../q45/measured-sha256.json), the hybrid checkpoint and local MTP assets. The tests sent synthetic chat requests to the head over loopback. The server was already running. A cold prompt means zero cached input tokens.

## Where the baselines come from

| Series | Source | What can be compared |
|---|---|---|
| NCCL, then RoCE | [First recorded task rates](../history/early.json) | Single-stream history, with MXFP4 W1 and EXL3 K3 W2. The original NCCL log has no per-request traces. Its counters, transport and draft policy differ from Q45. |
| P4 and Q45 | [P4 text](../../q45/p4-prompts.json) and [input builder](../../q45/context.py) | Same five text generation prompts and five prefill prompts. The original P4 report also recorded 696 and 2,802 tokens, included as `short_prefill`. One observation per build and task. |
| Q5 and Q45 | [Original synthetic client](../../q26/bench/bench.py) and [replay](../../q45/performance.py) | First archived four-slot run on 20 December and three full Q45 repetitions. Same serialized request by client, matched input length and aggregate cached tokens. Different engine and weights. |
| Q45 sampled | [Replay](../../q45/performance.py) | One separate sweep at temperature 0.6 and top_p 0.95. Assignment 1 replaces assignment 0. There is no paired sampled Q5 baseline. |

### Decode

The CSV contains 28 Q5 streams and 112 Q45 streams. Each batch is identified by `build,mode,task,c,rep`. All times are seconds. Client IDs start at zero. `batch_cached` is repeated on each row of a batch. Read it once. Short requests use no thinking, seed 423 and a 192-token output cap. The SHA-256 prefixes use 16 hex characters. Different output hashes are expected across builds.

The order for each task is C1, C2, C4. Each larger batch repeats the prior clients and adds new ones. The matched greedy runs on Q5 and Q45 have the same number of reused tokens per batch. For the unpaired sampled runs, prefix hits can vary. See the recorded totals in the CSV. Actual scheduling varies. A cached reply can start before another request finishes prefill.

- Per stream, divide `output − 1` by `wall − first`. TTFT is `first`, the first nonempty content fragment measured from that client's start.
- For the batch, divide `sum(output − 1)` by `max(offset + wall) − min(offset + first)`. The clock spans all streams, including queueing and prefill still in progress after the first content arrives. End of stream includes HTTP closing overhead.
- Each batch contributes one aggregate, the median stream rate and the median TTFT. For Q45 greedy runs, take the median of each statistic across three batches. Changes use unrounded rates. Machines can schedule requests differently even with matching cache totals.
- The [earlier wall-time suite](../q45/README.md) includes all prefill time and the first generated token. Those rates use a different clock. The JSON task can end mid-record and the copy task can end mid-input. Neither is a correctness test. One sampled copy stream (C4, client 2) stopped after one token. All four records remain in the CSV. The table omits the incomplete batch.

### P4 replay and context length

The historical C1 replay uses `(output − 1) × 1,000,000 / decode_us` and prefill uses `prompt × 1,000,000 / prefill_us`. These are server busy-time deltas from `/v1/load`. Current runs stream to capture TTFT. P4 used non-streaming requests with reasoning effort set to none. Both disable thinking. Sampled output can vary.

The three plain P4 inputs ask for “OK” and the other two place a distinct verification code in the middle. The 2K–256K sweep uses the same six-digit ticket followed by a seeded filler of increasing length. `exact` checks equality after stripping whitespace. No cache hits are accepted. Prompt counts include the template. The sweep does not measure general reasoning or the entire shared pool.

## Reproduce

Run `python3 -B tools/check.py` from the repository root for offline verification. `python3 -B tools/recipe.py --write` regenerates the embedded tables and SVGs from the two CSV files and early summaries.

For a new measurement, use a quiet [Q45 server](../../q45/README.md) with a fresh prefix store. The portable launcher listens on 8888. The measured deployment used its internal port 8080. The suite below sends 130 requests and consumes GPU capacity for several minutes. Use a fresh run directory and a different `--tag` when repeating the long sweep.

```bash
set -e
mkdir -p runs
out=$(mktemp -d runs/v1.XXXXXX)
python3 -B q45/performance.py --port 8888 > "$out/greedy.jsonl"
python3 -B q45/context.py p4 --port 8888 > "$out/p4.jsonl"
python3 -B q45/context.py ladder --port 8888 --tag Perf45 > "$out/ladder.jsonl"
python3 -B q45/performance.py --port 8888 --sample --repeats 1 > "$out/sample.jsonl"
python3 -B q45/export.py "$out"
```

[Export](../../q45/export.py) writes new CSV files inside the run directory. The published decode CSV also includes the 28 archived Q5 rows. Keep those rows for a historical comparison. The exporter omits server identifiers and response bodies.
