# Measurements on two GB10 GPUs

## P25 7d · 20 December 2026

[Workload and protocol](p25/README.md) · [Results](results/p25/) · [Offline checks](p25/bench/replay.py)

7d reached 2,535 input tok/s at 12,237 tokens and 2,524 at 25,037, with no prefix hits. Four clients shared two slots at 2,363 input tok/s. The longest gap between streaming events was 0.99 s. The separate post-fix greedy test measured 44.72 decode tok/s with the default policy and 43.44 with the optional cap. These runs used the local MTP pack. The input suite changed since P24.

| Engine | Positions | Mean KL from MXFP4 | Top-1 agreement | Top-5 coverage |
|---|---:|---:|---:|---:|
| [P24](results/quality/checkpoints.json) | 6,536 | 0.014779 | 96.50% | 99.985% |
| [P25 7d](results/p25/kl.json) | 6,536 | 0.017092 | 96.36% | 99.985% |

The quality comparison uses the same 204 cases. Each engine is compared with the same MXFP4 reference. Only two long prompts contributed 93 positions. Matching short greedy replies with the cap on and off cannot establish equivalence between engines.

## P24 measurement record · 19 December 2026

The HTTP concurrency tests used two GB10 hosts, TP=2, two slots of 262,144 tokens, FP8 KV, 12,288-token prefill chunks and [MiaAI Lab’s EXL3 3.0 bpw quantization](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) with the separate local MTP pack. Reasoning was disabled for the HTTP measurements. These are historical results from the deployed binaries. The public launcher binds HTTP to loopback and uses a full model directory on each host.

## Single-slot prefill and decode

[Version history](CHANGELOG.md) · [Input timings](results/prefill.csv) · [Decode timings](results/decode.csv) · [Checkpoint quality](results/quality/checkpoints.json)

The version comparison predates the two-slot scheduler. The same 11 long prompts ran sequentially, with 117,379 computed tokens and zero prefix hits per version. Prompt identities and token counts matched across the archived inputs. Throughput divides the total computed tokens by the sum of server prefill seconds. The first call is included. Warm rows reuse the loaded engine but still compute every prompt token. TTFT uses the one 20,175-token prompt. The data covers 24 configurations and reruns. This is a fixed local workload, independent of SparkDash.

For decode, P23 and P24 ran the same 23 exercises after a fresh start, then generated two 128-token responses per case at temperature zero. The first token was already delivered by prefill. The reported rate is 254 divided by the combined decode seconds of the two runs. Responses match on both runs of the four short cases. Neither longer case has matching responses between versions, and both vary between repeats. Decode rate is sensitive to draft acceptance.

Run `python3 -B tools/progress.py` to print the historical tables and verify the figure. The CSV files contain timings, counters and comparison flags. They omit the prompt and response text.

## Four tasks at three concurrency levels

Each short trial used French prose, English prose, Python generation and copying code. C1 ran four calls in series, C2 ran two successive pairs and C4 released four clients together. The server still had two compute slots. Three trials per setting rotated the concurrency order. Each row represents 12 replies of 128 tokens. One wave that included unrelated traffic was excluded and repeated.

| Sampling | Clients | Aggregate output tok/s | Median stream tok/s | Median TTFT (s) | p95 TTFT (s) | Drafted / accepted |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 1 | 41.17 | 42.77 | 0.189 | 0.532 | 1,620 / 1,017 |
| Greedy | 2 | 34.22 | 18.36 | 0.477 | 0.806 | 36 / 27 |
| Greedy | 4 | 35.16 | 18.00 | 3.943 | 8.074 | 13 / 9 |
| T=0.7, top_p=0.95 | 1 | 21.62 | 22.55 | 0.189 | 0.537 | 0 / 0 |
| T=0.7, top_p=0.95 | 2 | 33.69 | 17.91 | 0.323 | 0.766 | 0 / 0 |
| T=0.7, top_p=0.95 | 4 | 33.77 | 17.43 | 3.933 | 8.166 | 0 / 0 |

All 36 greedy output hashes matched their task's initial C1 reference. The sampled requests sent seed 42, but the original server seeded each request using its request ID. Sampled outputs are not deterministic under this protocol.

Aggregate throughput divides generated tokens by wave wall time including queueing, prefill and generation. Stream rate measures tokens after the first divided by time from first to last content. TTFT includes queueing and ends at the first nonempty SSE content. The nearest-rank p95 equals the maximum for 12 observations. Draft counts combine MTP and n-gram proposals.

## Long requests and prefix reuse

Four synthetic prompts totaled 49,934 tokens and generated 128 tokens per setting. One trial per setting. Computed prefill throughput divides uncached input tokens by the change in the prefill busy-time counter. It excludes time spent queued.

| Clients | Cached input tokens | Computed input tok/s | Four calls (s) | Median TTFT (s) | Worst stream gap (s) |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 1,594.2 | 34.52 | 7.83 | 0.10 |
| 2 | 0 | 1,595.3 | 35.14 | 15.46 | 0.53 |
| 4, original | 12,642 | 1,595.0 | 27.35 | 12.46 | 7.49 |
| 4, cold replay | 0 | 1,601.5 | 35.00 | 24.15 | 7.46 |

The original C4 trial benefited from cache reuse. Two reset calls preceded the cold replay. A CPU build started around two seconds before the end of that replay. In a separate live cache test two 12,434-token histories were fully reused. Each of two tool returns required 20 newly computed tokens. Two edits restored the first 12,288 tokens. The 91K probe uses actual tokenization and simulated device copies.

## Teacher-forced divergence

The quality run used P24 before enabling the second slot, with 204 synthetic conversations and 6,536 scored answer positions. The reference is a local MXFP4 replay that shares some engine kernels. The alternative implementation uses an [adapted ExLlamaV3](https://github.com/turboderp-org/exllamav3/tree/7c6c5b1f0abbce20ef7ef2c33148d8914f3fdbaa) and the same Mia weights. Full-vocabulary log-softmax was calculated in FP64 on the captured logits. KL is in nats, averaged by token in the indicated direction. Top-5 measures whether the first model's top choice appears in the second model's top five.

| Direction | Mean KL | Top-1 agreement | Top-5 inclusion |
|---|---:|---:|---:|
| MXFP4 → adapted ExLlamaV3 | 0.014678 | 95.88% | 99.985% |
| MXFP4 → P24 | 0.014779 | 96.50% | 99.985% |
| Adapted ExLlamaV3 → P24 | 0.003613 | 97.90% | 100% |
| P23 → P24 | 0.000128 | 99.92% | 100% |

ExLlamaV3 and P24 disagree on 137 top choices. The difference in mean KL against MXFP4 was +0.000101, with a paired conversation bootstrap interval of −0.000484 to +0.000673. This sample does not establish equivalence. Just 93 positions come from the two long examples. The first answer token contributes about 35% of the MXFP4 → P24 KL sum. Mia's evaluation used a different corpus and protocol.

## Inspect the evidence

Run `python3 -B tools/replay.py` from the repository root. It regenerates the [summary](results/summary.json) from [49 waves, 84 measured calls](results/raw.jsonl) and the [cold C4 control](results/cold4.jsonl). It independently checks the means in [quality/](results/quality/) from per-position CSV data. This verifies aggregation. Computing new logits requires the original reference models and evaluation inputs, which are outside this repository.

The public source was rebuilt using Zig 0.17.0 and CUDA 13.0.88. The three CPU suites passed 32, 25 and 3 tests, with shared tests across suites. The Tekken probe passed six tests. Both builds matched all 147 executable CUDA sections of the deployed cubin. The rebuilt Zig executable differs from production, including the HTTP binding change. We checked both generated manifests against the original tensor names and filenames. Offline geometry validation used local shards and sparse fixtures containing the remote shards' actual headers and expert mul1 words. This check does not exercise GPU inference.
