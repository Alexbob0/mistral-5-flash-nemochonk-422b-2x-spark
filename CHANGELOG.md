# How Mistral 5 Flash got faster

[Full decode history](.github/history-decode.svg) · [Full prefill history](.github/history-prefill.svg) · [MXFP4 baseline and timing protocols](results/history/README.md)

[Overview](README.md) · [Per-request timings](results/prefill.csv) · [Decode runs](results/decode.csv) · [Recalculate the tables](tools/progress.py)

## 1.1 · 22 December 2026

[Setup](recipe/README.md) · [Raw measurements](results/v1.1/README.md) · [Français](GUIDE.fr.md)

* Added split Pixtral inference and four independent 524,288-token sessions. Thanks to [@palmsnipe](https://github.com/palmsnipe) for the [original implementation and sharding work](experiments/pixtral/README.md).
* Reuse visual projections across lossless re-encodings with identical normalized pixels. Added an eviction and concurrency test.
* Added paired text snapshots, the optional file-edit example and offline checks of the exported measurements.
* Recorded a 6.95% throughput gap at 256K between the private and endpoint runs on two matched prompts. The cause is unresolved.

## Recipe v1.0 · 21 December 2026

The [v1.0 tables](README-v1.0.md#performance) pair 28 archived Q5 streams with 84 greedy Q45 streams. The [new measurements](results/v1/README.md) also include 28 sampled streams, ten P4 replays and eight cold context lengths. The recipe release identifies the Q45 serving profile. No engine or weight changes accompany this release.

## Q45 · 21 December 2026

[Build](q45/README.md) · [Measured results](results/q45/README.md) · [Q46 GPU measurements](experiments/q46/GPU.md) · [CPU experiment](experiments/q46/README.md)

- Q42 gives four slots a shared pool of 1,048,576 tokens. Q43 tests nine MXFP4 layers and fuses decay and beta operations. Q44 narrows the hybrid configuration to three layers and adds four RAM banks plus NVMe.
- Q45 stages reads, validates integrity and coordinates both ranks before swapping active state. A clean checkpoint restored all ten test histories. A one-sided missing file fell back to recomputation.
- Q46 tests adaptive exponent packing and 32-channel alignment against native weights. Expanding four scales per thread and using native FP4 conversion cut the compressed prototype’s median latency by 8.17% and 8.70% on two GB10 GPUs. Q45 remained faster on all paired groups.

## Q26 · 21 December 2026

[Four-slot sources](q26/README.md) · [French report](docs/Q26.fr.md) · [Counters](results/q26/README.md)

- Q1–Q5 correct FP8 scaling and reduction order, select four-slot changes from palmsnipe, revise cache eviction and schedule short prefill slices alongside active decoding.
- Q6–Q11 save state near edited suffixes, batch verified copies and mixed-temperature proposals, and retain two inactive histories.
- Q12–Q21 revise attention selection, EXL3 projections, draft vocabulary scoring and the converted weight cache. Q20 staging was used during experiments only.
- Q22–Q26 share temporary workspace, verify supplied predictions, stabilize small decode projections and copy matching checkpoints across active slots. Q26 uses the Q21 CUDA module.
- The four-slot profile requires compatible local MTP assets. The two-slot P25 release remains available unchanged.

## Wave 8 · 20 December 2026 · experiment only

A compact MXFP8 cache for routed layers 12 and 16 reduced median time on a fixed 12,288-token block. The six-pair test yielded **+0.48%** throughput by median time and **−2.36%** by total time. The most likely token differed from P25 at 163 of 6,536 positions. The public engine stays on P25. [Timing chart and decision](docs/WAVE8.md) · [Data by rank](results/wave8/trials.csv)

## P25 7d · 20 December 2026

P25 adds mixed-precision prefill kernels, overlapping shortcut work, FP8 reduction and TP protocol 6 to check execution settings on both ranks. It disables AR2 splitting during fused FP8 reduction. The API now applies a per-request seed and offers an opt-in adaptive MTP depth cap. The default keeps the existing confidence filter.

[Measured on two GB10s](p25/README.md) with local MTP, 7d processed 12,237 uncached prompt tokens at 2,535 tok/s. After the seed fix, the cap reduced paired greedy decode throughput from 44.72 to 43.44 tok/s. The P25 prompt suite differs from the historical series. Build [P25](p25/rebuild.sh) or [P24](dual24/rebuild.sh) separately.

## P5.2 to P24 · 19 December 2026

On two GB10s the same 11 prompts took **149.98 s on P5.2**, **70.94 s on P20** and **70.92 s on P24**. That is a 2.11× increase in prefill throughput across the development history. P20 already achieved nearly all of it with the earlier local checkpoint. **MiaAI Lab’s EXL3 quantization enters at P23**. It improved agreement with the local reference while retaining most of the prefill performance. P24 focused on decode.

Each prefill run processed 117,379 tokens in sequence without a prefix hit. FP32 below refers to indexed attention. Other operations use mixed precision. The version labels identify experiments from the 19 December 2026 campaign. Both P24 and P25 source snapshots are available.

![Prefill history across the ten selected milestones](.github/prefill.svg)

## 1. Balance work between GPUs and within each warp

| Build | Chunk | Input tok/s | What changed |
|---|---:|---:|---|
| P5.2 | 4,096 | 782.61 | Baseline on the earlier quant |
| P6 V2 | 8,192 | 913.88 | Reused FP8 projection weights in the B1 cache, fused input rotation and specialized indexed attention |
| P6 V3 | 8,192 | 1,020.23 | Swapped 61 expert pairs in memory to rebalance work while retaining 256 experts per rank |
| P6 control | 8,192 | 1,054.29 | Repeated V3 before running P7, showing variation across runs |
| P7 | 8,192 | 1,068.86 | Specialized the M64 expert kernels for Flash dimensions 1,536 and 7,168 |
| P8 | 8,192 | 1,111.27 | Shared KV reads across 16 local heads and computed two heads per warp |

The two P6 V3 runs differed by 3.3%. Use the P6 control when comparing with P7. P8 reduced time to the first token on the 20,175-token prompt from 27.62 s at baseline to 16.30 s.

## 2. Group expert routes and reduce memory traffic

| Build | Chunk | Input tok/s | What changed |
|---|---:|---:|---|
| **P9** | 8,192 | **1,411.01** | Grouped up to 64 routes per expert. Input rotation, W1 and W2 shared the same work list and used the actual height of the last group. |
| P10 | 8,192 | 1,445.94 | Handled the 20- and 60-column projections with independent FP32 operations on BF16 outputs. |
| P11 | 8,192 | 1,469.76 | Wrote residuals and prepared the next layer’s two normalizations in one pass. |
| P12 | 8,192 | 1,502.20 | Skipped noncausal index work and divided full tiles between ranks. Partial tiles stayed replicated. |
| P13 | 8,192 | 1,533.79 | Prefetched GDP recurrence inputs, used warp XOR reductions and unrolled four steps. Tighter B1 padding reduced rows per projection from 125,952 to 118,528. |
| P14 | 8,192 | 1,536.74 | Fused shared and routed expert addition with residual writes and normalization. |
| P14 large | 12,288 | 1,547.21 | Increased prefill chunk size. The chart abbreviates this as P14 L. |

**P8 → P9 saved 22.44 seconds** across the 11 prompts. In an isolated layer-40 check using 38,072 routes, median rotation plus W1 and W2 time fell from 52.755 to 29.172 ms over 23 alternating runs. Intermediate values matched. Atomic summation can still change individual BF16 outputs.

## 3. Improve attention and stabilize reductions

| Build | Chunk | Input tok/s | What changed |
|---|---:|---:|---|
| P14 overlap | 8,192 | 1,509.03 | Overlapping branches was slower than P14 in this test. |
| P17 | 12,288 | 1,507.98 | Tried cuBLASLt plans selected on 14 synthetic matrix shapes. The model-level run regressed. |
| P18 | 12,288 | 1,628.34 | Computed four attention heads per warp in one 128-thread block. One short Python response changed. |
| P18 base | 12,288 | 1,624.75 | Restored the original P14 cuBLASLt choices. The same short response still differed. |
| P18 small | 8,192 | 1,628.63 | Kept four-head attention with smaller chunks. All 23 response texts matched P8. The chart labels it P18 S. |
| **P20** | 12,288 | **1,654.56** | Wrote FP32 contributions per route for grouped K3 batches of 32–128 tokens, then summed in route order before rounding to BF16. |

P15’s shared-memory stride experiment saved less than 1% in an isolated test. P16 explored BF16 Tensor Core attention, reaching 1,715.1 input tok/s in a separate run. That path changed rounding, so it is outside the FP32 attention series. P19’s alternative expert grouping was slower in isolation. P20 builds on P18 base. The stable response set still included a wrong Python answer, leaving 22/23 correct.

## 4. Speed up verification, then switch to MiaAI Lab

P21 assigned one warp per head to small decode and verification batches and vectorized K/V loads. The isolated time across five batch sizes near 2,048 positions dropped from 1.50 ms to 0.30 ms. P22 fused activation with the W1 Hadamard transform for compatible dense layers and shared experts. These microbenchmarks measure only the affected operations.

Starting with P23, the engine consumes [MiaAI Lab’s pinned EXL3 3.0 bpw checkpoint](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/tree/049e2ade35e2faf982ccf68a7064fb4fa31823e9). The loader gained K5 projections, split-K reduction, FP8 and BF16 dequantization, and round-to-nearest-even FP16 to BF16 conversion. EXL3 scales remain FP16. The team changed the engine and kept the published weight files intact.

| Engine and main checkpoint | First pass tok/s | Warm tok/s | Mean KL from MXFP4 | Top-1 agreement |
|---|---:|---:|---:|---:|
| P22 · earlier local | — | 1,674.35 | 0.026931 | 94.72% |
| P23 · MiaAI Lab | 1,633.02 | 1,658.51 | 0.014920 | 96.57% |
| P24 · MiaAI Lab | 1,655.09 | 1,664.22 | 0.014779 | 96.50% |

Moving from P22 to P23 reduced mean KL by **44.6%** and matched the reference’s first choice at 121 additional positions. Warm prefill fell by 0.95%. Both the loader and checkpoint changed. These [local measurements](results/quality/checkpoints.json) use 6,536 teacher-forced positions and a local MXFP4 replay. Mia’s own evaluation uses a different protocol.

## 5. P24 · decode on the same weights

The [K5 kernel diff](review/p23-p24.patch) changes how one to eight input positions use Tensor Cores. P23 duplicated rows across two matrix operations to produce 16 outputs. P24 puts weights on 16 rows and inputs on eight columns. One matrix operation now covers all 16 outputs. The shared-memory write layout also changed to avoid bank conflicts.

- Registers per thread dropped from 163 to 114. The isolated check passed 208 BF16 bit comparisons. Weighted projection time fell 8.17% and 8.39% in two runs.
- Across two replies per short case, generation improved by 2.75% in French, 2.82% in English, 2.82% in Python and 2.22% for code copy. All eight outputs matched. The two longer cases showed −0.43% and +1.88% with different outputs.
- The K5 change targets decode. One first-pass prefill run per version cannot establish that the kernel caused the small prefill difference.

## 6. P24 · keep two agent histories live

The [prefix patch](review/cache.patch) saves state before a tool result changes the final thinking suffix. The [scheduler patch](review/dual.patch) keeps two histories resident and ranks idle slots by restorable length. In the live synthetic check, two 12,434-token prompts were fully reused. Each tool return needed 20 new tokens. Edits restored the first 12,288 tokens.

With two active clients, sampled throughput increased from 21.62 to **33.69 output tok/s**. Greedy throughput decreased from 41.17 to **34.22**. Speculation currently requires a single active sequence. The [review guide](REVIEW.md) describes the verification-row budget and the next experiments. See [the full measurements](RESULTS.md) for queueing, cold runs and quality limitations.
