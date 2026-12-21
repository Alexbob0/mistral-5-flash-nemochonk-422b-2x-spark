# Measurements on two GB10 GPUs

[Recipe v1.0 · C1/C2/C4 and cold prefill](results/v1/README.md) · [Full decode history](.github/history-decode.svg) · [Full prefill history](.github/history-prefill.svg) · [MXFP4 baseline and timing protocols](results/history/README.md)

[Overview](README.md) · [Data index](results/README.md) · [Wave 8](docs/WAVE8.md) · [Install](docs/INSTALL.md)

## Q45

[Session data and quality](results/q45/README.md) · [Build requirements](q45/README.md) · [Q46 compression experiment](experiments/q46/README.md)

Q45 processed 100,056 uncached tokens in 38.24 seconds and reused all 240,360 tokens across ten project histories after a controlled restart. Four-client throughput reached 82.28 tok/s for sampled code and 110.93 for greedy JSON. With the same prompt hashes and cached input counts as Q44, [three Q45 repetitions](results/q45/warm.csv) reached medians of 92.70 and 118.47 tok/s. Both are below Q44’s single recorded run. The new build matched the archived Q44 KL aggregates over 6,536 scored positions.

## Q46

[GPU timings and error measurements](experiments/q46/GPU.md) · [Per-group samples](experiments/q46/gpu-data/)

For a group of eight L12 experts, the fastest compressed prototype took 167.14 and 169.02 µs on two GB10 hosts. The Q45 kernels took 128.80 and 130.98 µs. The compact path matched the native FP32 calculation with relative L2 error 1.47 × 10⁻⁷. The workload excludes routing, transport and the other layers.

## Q26

[French report](docs/Q26.fr.md) · [PDF](docs/Mistral-5-Flash-Q26.pdf) · [Measurement archive](results/q26/README.md) · [Build requirements](q26/README.md)

Four simultaneous contexts of 262,144 tokens each include the output budget. A cold batch of four independent 262,080-token prompts took 491.90 seconds. All 16 retrieval checks passed across cold loading, exact replay, edits and the two-output-token boundary. The last first content arrived in 244 ms on exact replay.

With a shared document and different endings, one cold batch of four 25,242-token requests took 42.432 seconds with cross-slot copying off and 11.653 seconds with it on. The second run reused 75,504 of 100,968 input tokens. This test isolates a feature within Q26. A separate 22-edit test reduced median first-content latency from 2.426 seconds on Q5 to 0.460 on Q26.

| Four clients | Median decode per response, tok/s | Combined output including prefill, tok/s |
|---|---:|---:|
| Short code | 22.76 | 81.05 |
| Short French prose | 25.31 | 95.85 |
| Short JSON | 32.20 | 116.42 |
| Cached 80k code | 21.55 | 81.38 |
| Cached 80k French prose | 23.56 | 73.52 |
| Cached 80k JSON | 28.57 | 110.09 |

On 114 synthetic calls, 94.99% of input tokens were restored. Median client first content was 0.583 s and p95 was 7.114 s over the 112 normally completed reference positions. Across 80 pairs with at least 32 tokens per output, median decode was 42.80 tok/s on Q26 and 93.16 on the DeepSeek reference. Text, tokenizers, timing and interarrival differed. Q26 passed 10 of 12 strict tasks and matched 30 of 30 deterministic control outputs. One cold tool request needed 47.73 s before its first useful delta. SSE heartbeats do not satisfy an absolute 30 s content deadline.

Q26 uses client decode time after the first useful delta. The bench enabled lab controls with three shared proposals by default and up to four for specific tests. The deployed service locks out lab overrides and caps shared proposals at three. Both used the same local MTP assets.

## Historical measurements through P25

All HTTP measurements used two GB10 GPUs and the separate local MTP draft pack. The public checkpoint alone has no published GPU baseline here. Prefill counts uncached input tokens per second of server prefill work. Aggregate HTTP rates count output tokens per second of client wall time. Decode-only rates exclude the first token and use server decode time.

## P25 7d · 20 December 2026

[Workload and protocol](p25/README.md) · [Results](results/p25/) · [Offline checks](p25/bench/replay.py)

7d reached 2,535 input tok/s at 12,237 tokens and 2,524 at 25,037, with no prefix hits. Four clients shared two slots at 2,363 input tok/s. The longest gap between streaming events was 0.99 s. The separate post-fix greedy test measured 44.72 decode tok/s with the default policy and 43.44 with the optional cap. These runs used the local MTP pack. The input suite changed since P24.

![P25 HTTP prefill throughput and time to first token](.github/p25.svg)

### Concurrency on the 7d baseline

| Generation | One client | Two clients | Two-client output tok/s |
|---|---:|---:|---:|
| Greedy | 512 tokens / 12.77 s | 512 tokens / 9.80 s | 52.24 |
| Sampling | 512 tokens / 14.84 s | 512 tokens / 10.60 s | 48.30 |

![P25 aggregate HTTP rates with one or two active clients](.github/throughput.svg)

For each setting, divide 512 output tokens by the sum of the unrounded wave durations in [7d.json](results/p25/7d.json). One client sent four requests sequentially. Two clients sent two pairs. Each reply was 128 tokens. The single-client rates were 40.10 and 34.50 tok/s. The sampling run used temperature 0.7 and top_p 0.95 before the seed fix. This was one pass with no prefix hits.

### Cached greedy decode after the seed fix

![P25 default and capped MTP decode rates by task](.github/policy.svg)

The [16 paired trials](results/p25/pairs.json) generated 2,032 timed tokens per mode. The per-task rows show medians. The bottom row divides total timed tokens by total server decode time. The cap won 5 of 16 pairs. All output hashes matched their uncapped counterparts. A separate [exact-answer test](results/p25/quality.json) scored 10/12 in each mode.

### Reference agreement

![KL and top-1 agreement by build](.github/quality.svg)

| Engine | Positions | Mean KL from MXFP4 | Top-1 agreement | Top-5 coverage |
|---|---:|---:|---:|---:|
| [P24](results/quality/checkpoints.json) | 6,536 | 0.014779 | 96.50% | 99.985% |
| [P25 7d](results/p25/kl.json) | 6,536 | 0.017092 | 96.36% | 99.985% |
| [Wave 8 trial](results/wave8/summary.json) | 6,536 | 0.017150 | 96.24% | 100.000% |

The quality comparison uses the same 204 cases. Each engine is compared with the same MXFP4 reference. Only two long prompts contributed 93 positions. Matching short greedy replies with the cap on and off cannot establish equivalence between engines.

### Wave 8 experiment

The compact path saved a median of 20.8 ms per pair but took more time in total. Both slow trials are retained. The [full analysis](docs/WAVE8.md) separates the fixed-block test from HTTP performance and compares the two engines directly.

![Six pairs of fixed-block prefill times on the two ranks](.github/wave8.svg)

### P25 build checks

The P25 rebuild passed six Zig suites with 45, 36, 4, 5, 1 and 21 tests respectively. Some tests appear in multiple suites. The Tekken prefix probe passed all seven tests. Both rank manifests passed CPU geometry checks with the local shards and sparse fixtures containing remote headers and expert metadata. All 178 executable sections in the rebuilt CUDA module matched the deployed module byte for byte. The symbol string table differed. Use the same cubin on both hosts. No GPU rate has been measured for the public launch without MTP.

## P24 measurement record · 19 December 2026

The HTTP concurrency tests used two GB10 hosts, TP=2, two slots of 262,144 tokens, FP8 KV, 12,288-token prefill chunks and [MiaAI Lab’s EXL3 3.0 bpw quantization](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) with the separate local MTP pack. Reasoning was disabled for the HTTP measurements. These are historical results from the deployed binaries. The public launcher binds HTTP to loopback and uses a full model directory on each host.

### Single-slot prefill and decode

[Version history](CHANGELOG.md) · [Input timings](results/prefill.csv) · [Decode timings](results/decode.csv) · [Checkpoint quality](results/quality/checkpoints.json)

The version comparison predates the two-slot scheduler. The same 11 long prompts ran sequentially, with 117,379 computed tokens and zero prefix hits per version. Prompt identities and token counts matched across the archived inputs. Throughput divides the total computed tokens by the sum of server prefill seconds. The first call is included. Warm rows reuse the loaded engine but still compute every prompt token. TTFT uses the one 20,175-token prompt. The data covers 24 configurations and reruns. This is a fixed local workload, independent of SparkDash.

For decode, P23 and P24 ran the same 23 exercises after a fresh start, then generated two 128-token responses per case at temperature zero. The first token was already delivered by prefill. The reported rate is 254 divided by the combined decode seconds of the two runs. Responses match on both runs of the four short cases. Neither longer case has matching responses between versions, and both vary between repeats. Decode rate is sensitive to draft acceptance.

Run `python3 -B tools/progress.py` to print the historical tables and verify the figure. The CSV files contain timings, counters and comparison flags. They omit the prompt and response text.

### Prefill · one request at a time

| Engine | Main quant | What changed | Input tok/s | TTFT at 20,175 tokens |
|---|---|---|---:|---:|
| P5.2 | Earlier local | Baseline with 4,096-token chunks | 783 | 27.62 s |
| P6 V3 | Earlier local | Cached projections and rebalanced experts across GPUs | 1,020 | 18.32 s |
| P8 | Earlier local | Shared KV reads across attention heads | 1,111 | 16.30 s |
| **P9** | Earlier local | **Grouped expert routes for rotation, W1 and W2** | **1,411** | **14.00 s** |
| P12 | Earlier local | Fused residual work and split causal index tiles across ranks | 1,502 | 13.26 s |
| P14 L | Earlier local | Optimized GDP recurrence and increased chunks to 12,288 | 1,547 | 12.86 s |
| P18 S | Earlier local | Processed four attention heads per warp | 1,629 | 12.25 s |
| P20 | Earlier local | Reduced expert contributions in a fixed order | 1,655 | 12.10 s |
| P23 | **MiaAI Lab** | Loaded Mia’s EXL3 weights directly, including K5 projections | 1,633 | 12.06 s |
| **P24** | **MiaAI Lab** | **Transposed K5 Tensor Core operations for decode** | **1,655** | **12.15 s** |

P9 saved **22.44 seconds** over P8, a **27.0%** increase in throughput. P24 reached **1,664 tok/s** with the engine warm. Both P24 runs had zero prefix hits. The [full history](CHANGELOG.md) includes intermediate builds, slower variants and the effect of switching checkpoints on quality.

### Decode · same MiaAI Lab quant, P23 → P24

P24 uses one Tensor Core instruction where P23 needed two for the K5 projection. Registers per thread fell from 163 to 114. The [kernel change](review/p23-p24.patch) reduced weighted projection time by 8.2–8.4% in two isolated runs. The table shows the effect on complete generations.

| Greedy workload | P23 tok/s | P24 tok/s | Change | Matching replies |
|---|---:|---:|---:|---:|
| French prose | 36.04 | **37.04** | +2.75% | 2/2 |
| English prose | 40.99 | **42.14** | +2.82% | 2/2 |
| Python | 43.18 | **44.39** | +2.82% | 2/2 |
| Code copy | 58.02 | **59.31** | +2.22% | 2/2 |
| 1,126-token context | 36.46 | 36.31 | −0.43% | 0/2 |
| 2,376-token context | 31.54 | 32.13 | +1.88% | 0/2 |

Each row combines two generations of 128 tokens. The longer cases produced different outputs, so draft acceptance also affects the comparison. [Decode data](results/decode.csv) · [History](CHANGELOG.md)

### Agent throughput · P24 with two resident slots

Sampling used temperature 0.7 and top_p 0.95. Going from one client to two raised sampled throughput by **55.8%** and lowered greedy throughput by **16.9%**. The scheduler only speculates with one active sequence. Four clients share two slots, so queue time increases. These rates include queueing and prefill. [Counters and next experiments](REVIEW.md)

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

### Long requests and prefix reuse

Four synthetic prompts totaled 49,934 tokens and generated 128 tokens per setting. One trial per setting. Computed prefill throughput divides uncached input tokens by the change in the prefill busy-time counter. It excludes time spent queued.

| Clients | Cached input tokens | Computed input tok/s | Four calls (s) | Median TTFT (s) | Worst stream gap (s) |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 1,594.2 | 34.52 | 7.83 | 0.10 |
| 2 | 0 | 1,595.3 | 35.14 | 15.46 | 0.53 |
| 4, original | 12,642 | 1,595.0 | 27.35 | 12.46 | 7.49 |
| 4, cold replay | 0 | 1,601.5 | 35.00 | 24.15 | 7.46 |

The original C4 trial benefited from cache reuse. Two reset calls preceded the cold replay. A CPU build started around two seconds before the end of that replay. In a separate live cache test two 12,434-token histories were fully reused. Each of two tool returns required 20 newly computed tokens. Two edits restored the first 12,288 tokens. The 91K probe uses actual tokenization and simulated device copies.

### Teacher-forced divergence

The quality run used P24 before enabling the second slot, with 204 synthetic conversations and 6,536 scored answer positions. The reference is a local MXFP4 replay that shares some engine kernels. The alternative implementation uses an [adapted ExLlamaV3](https://github.com/turboderp-org/exllamav3/tree/7c6c5b1f0abbce20ef7ef2c33148d8914f3fdbaa) and the same Mia weights. Full-vocabulary log-softmax was calculated in FP64 on the captured logits. KL is in nats, averaged by token in the indicated direction. Top-5 measures whether the first model's top choice appears in the second model's top five.

| Direction | Mean KL | Top-1 agreement | Top-5 inclusion |
|---|---:|---:|---:|
| MXFP4 → adapted ExLlamaV3 | 0.014678 | 95.88% | 99.985% |
| MXFP4 → P24 | 0.014779 | 96.50% | 99.985% |
| Adapted ExLlamaV3 → P24 | 0.003613 | 97.90% | 100% |
| P23 → P24 | 0.000128 | 99.92% | 100% |

ExLlamaV3 and P24 disagree on 137 top choices. The difference in mean KL against MXFP4 was +0.000101, with a paired conversation bootstrap interval of −0.000484 to +0.000673. This sample does not establish equivalence. Just 93 positions come from the two long examples. The first answer token contributes about 35% of the MXFP4 → P24 KL sum. Mia's evaluation used a different corpus and protocol.

### Inspect the evidence

Run `python3 -B tools/replay.py` from the repository root. It regenerates the [summary](results/summary.json) from [49 waves, 84 measured calls](results/raw.jsonl) and the [cold C4 control](results/cold4.jsonl). It independently checks the means in [quality/](results/quality/) from per-position CSV data. This verifies aggregation. Computing new logits requires the original reference models and evaluation inputs, which are outside this repository.

The P24 public source was rebuilt using Zig 0.17.0 and CUDA 13.0.88. The three CPU suites passed 32, 25 and 3 tests, with shared tests across suites. The Tekken probe passed six tests. Both builds matched all 147 executable CUDA sections of the deployed cubin. The rebuilt Zig executable differs from production, including the HTTP binding change. We checked both generated manifests against the original tensor names and filenames. Offline geometry validation used local shards and sparse fixtures containing the remote shards' actual headers and expert mul1 words. This check does not exercise GPU inference.
