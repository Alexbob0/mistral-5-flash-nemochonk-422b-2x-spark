# Q45 measurements · 21 December 2026

[Build](../../q45/README.md) · [Counters](gpu.json) · [Restart data](sessions.csv) · [Quality](kl24.json) · [Measured artifacts](measured-sha256.json)

Two ASUS Ascent GX10 systems, one NVIDIA GB10 per rank, TP2 over RoCE. The hybrid checkpoint used MiaAI Lab EXL3 3.0 bpw for 33 routed layers, TTGAI MXFP4 for layers 5, 12 and 16, and a separate local MTP pack. The weight budget fell from 78.554 GiB per rank in Q42 to 75.064 in Q45. The total estimate including scratch, KV and reserve is 117.100 GiB per rank. These are allocation estimates.

## Restart test

Ten synthetic histories each contain a distinct six-digit code and 24,036 prompt tokens. Q45 started with empty session directories. Each of the ten initial requests had zero cached tokens. We saved active prompts while idle, replaced both containers, and made exactly one request per project in the original order. Each reply had to match its six-digit code exactly. We recorded the cached length from each individual response. Both rank logs reported ten NVMe restores.

| First pass after restart | Fully restored | Reused tokens | First content on hits |
|---|---:|---:|---:|
| Q44 · earlier run, no explicit flush | 6/10 | 144,216 | 189–320 ms |
| Q45 · coordinated checkpoint | 10/10 | 240,360 | 243–380 ms |

Q44 used a weaker substring check for the code. Four of its first visits required 8.97–11.71 s. Its subsequent in-process replay hit all ten. The chart compares first passes under different shutdown policies. A clean restart cannot establish power-loss durability.

**Missing file on one host.** We temporarily moved a synthetic 25,056-token snapshot on rank 1. Rank 0 validated its copy. Both declined the restore, recomputed the prompt and returned the expected code. The next request reused 25,056 tokens. The file was restored. Full quota, truncation and last-byte corruption were tested with CPU fixtures in [retire.zig](../../q45/src/src/families/mistral5/retire.zig).

## Throughput

One pass per initial condition, followed by three repetitions with partial prefix reuse. Cold means no reused prompt tokens on a running server. Input throughput divides the prompt length by server prefill time. The short output test divides 768 generated tokens by elapsed batch time including prefill.

| Uncached input | Prefill | Input tok/s | Decode tok/s |
|---|---:|---:|---:|
| 25,056 | 11.040 s | 2,270 | 39.87 |
| 100,056 | 38.243 s | 2,616 | 39.41 |

Editing the tail of the second input left 104 of 100,088 tokens to compute. First content arrived in 299 ms. The configured pool holds 1,048,576 tokens across all active requests. The [Q26 near-limit test](../q26/README.md) used four independent requests on an earlier scheduler.

| Four clients | Q44 cached inputs | Q44 tok/s | Q45 cached inputs | Q45 tok/s |
|---|---:|---:|---:|---:|
| Code · temperature 0.6, top-p 0.95 | 105/210 | 98.22 | 0/210 | 82.28 |
| JSON · greedy | 116/232 | 121.71 | 0/232 | 110.93 |

The cache states differ. Q44 timings also precede its last server rebuild. These observations cannot isolate a change in decoder performance. No throughput in TFLOPS was measured.

### Repeated four-client measurements

The [repeat client](../../q45/warm.py) ran one, two and then four clients on the same task. Each sequence ran three times. We checked all 18 batches against the archived Q44 input hashes and counts of cached tokens. No additional requests were observed. On an idle test instance, run `python3 -B q45/warm.py` from the repository root. See [all runs](warm.csv).

| Four clients | Input cached | Trial 1 | Trial 2 | Trial 3 | Median tok/s | Earlier Q44, one run |
|---|---:|---:|---:|---:|---:|---:|
| Sampled code | 105/210 | 89.66 | 92.70 | 92.79 | 92.70 | 98.22 |
| Greedy JSON | 116/232 | 104.73 | 118.47 | 120.19 | 118.47 | 121.71 |

The gap is smaller with matched prefix reuse. Q44 was measured earlier and sampled completions can differ. These observations describe elapsed throughput and do not establish a causal slowdown.

## Quality

Teacher forcing, BF16 logits, FP64 divergence against native MXFP4. Top‑1 measures agreement on the next token. Top‑5 counts the reference's first choice among the candidate's five highest scores.

| Profile | Scored positions | Mean KL | Top‑1 | Top‑5 | Perplexity |
|---|---:|---:|---:|---:|---:|
| Native MXFP4 | 6,536 | 0 | 100% | 100% | 2.13813 |
| P25 7d | 6,536 | 0.017092 | 96.36% | 99.98% | 2.12746 |
| Q44 and Q45 | 6,536 | 0.017319 | 96.04% | 99.98% | 2.13397 |

Q45 reproduced Q44’s archived aggregates. Q44's original logits were unavailable for a byte comparison. The suite contains 204 conversations with a 2,296-token maximum. Just two conversations exceed 2,048 tokens, covering 93 scored positions. Long-context retrieval is a separate task. These quality numbers cannot establish fidelity near the pool limit.

## [Reading the archived chart](../../.github/milestones.svg)

The [first comparison](../prefill.csv) uses the same eleven uncached inputs across P5.2 and P24. The checkpoint and engine both changed. The [second](../q26/groups.csv) uses four 25,242-token requests with a shared archive and distinct endings. Only cross-slot sharing changes within Q26. The [third](sessions.csv) counts full restores. Each panel has its own units and denominator. Run `python3 -B tools/check.py` from the repository root to reproduce the figures.
