<h1 align="center">Mistral 5 Flash 422B on 2× DGX Spark</h1>

<p align="center"><b>Recipe v1.0</b> · Alexbob0 · TensorFold Q45 · <a href="GUIDE.fr.md">Français</a></p>

**Experimental vision and parallel sessions** · Thanks to [@palmsnipe](https://github.com/palmsnipe) for the split Pixtral encoder, the sharded Q45 deployment, eight-stream MTP and the optimized sampler. See [integration notes and upstream patches](experiments/pixtral/README.md).

![French prose with one, two and four streams and cold prefill at three prompt lengths, from the first comparable runs to Q45](.github/recipe.svg)

[Performance](#performance) · [Optimization history](#optimization-history) · [Quick start](#quick-start) · [Measurements](results/v1/README.md) · [PDF in French](docs/Recette-v1.0.pdf) · [Chart PNG](docs/recipe.png)

**NemoChonk Flash 422B A24B Preview** on two ASUS Ascent GX10 systems, each with one NVIDIA GB10. Both GPUs serve every request over RoCEv2. The first single-stream French prose result was **25.99 tok/s**. Q45 reached **45.25 tok/s** on the later P4 essay and **96.7 tok/s** across four simultaneous reports.

- **Engine** · TensorFold in Zig and CUDA, TP2, speculative decoding with a separate local MTP pack.
- **Weights** · [MiaAI Lab EXL3 3.0 bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) on 33 expert layers, [TTGAI MXFP4](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) on layers 5, 12 and 16.
- **API** · OpenAI-compatible Chat Completions, four slots sharing 1,048,576 KV tokens, up to 262,144 output tokens within the available budget.

## Performance

### Decode · one stream from the first build

<!-- initial -->

| Workload | First · NCCL | P4 · RoCE | Now · Q45 |
|---|---:|---:|---:|
| French prose | 25.99 | 38.65 | **45.25** |
| English prose | 27.43 | 35.68 | **39.51** |
| Python · LRU + TTL | 39.56 | 47.00 | **52.08** |
| Python refactor | 57.03 | 52.71 | **68.30** |
| Sampled French | — | 23.01 | **32.60** |

<!-- /initial -->

Output tokens/s. The [first log](results/history/README.md) gives reported rates for one stream only. We replayed the [P4 prompts](q45/p4-prompts.json) once on Q45 using the same server decode timer. The refactor used direct generation in the first log and n-gram drafting in P4. Sampling used `T=0.7` and `top_p=0.95`. Other rows used greedy decoding.

### Decode · C1, C2 and C4

**C counts simultaneous requests.** Each stream generated 192 tokens with thinking off and `T=0`. Q5 is the first archived build with all four workloads at all three concurrency levels. The short French report and Python module here differ from the essay and LRU cache above.

<!-- matrix -->

| Workload | Load | Q5 total | Q45 total | Change | Q45 per stream | Q45 TTFT |
|---|---:|---:|---:|---:|---:|---:|
| French prose | C1 | 41.1 | **48.6** | +18.2% | 48.6 | 283 ms |
| French prose | C2 | 61.6 | **74.1** | +20.3% | 38.7 | 297 ms |
| French prose | C4 | 87.7 | **96.7** | +10.3% | 26.1 | 509 ms |
| Python | C1 | 46.3 | **50.5** | +9.0% | 50.5 | 241 ms |
| Python | C2 | 56.3 | **72.2** | +28.3% | 38.5 | 153 ms |
| Python | C4 | 83.9 | **95.7** | +14.1% | 25.6 | 340 ms |
| JSON | C1 | 50.7 | **56.7** | +12.0% | 56.7 | 256 ms |
| JSON | C2 | 70.0 | **86.5** | +23.6% | 44.2 | 288 ms |
| JSON | C4 | 97.4 | **122.6** | +25.8% | 34.0 | 496 ms |
| Copy | C1 | 110.8 | **165.8** | +49.7% | 165.8 | 340 ms |
| Copy | C2 | 77.4 | **193.8** | +150.2% | 108.9 | 377 ms |
| Copy | C4 | 110.2 | **193.0** | +75.2% | 56.0 | 442 ms |

<!-- /matrix -->

All rates are output tokens/s. Total counts tokens after each stream’s first token, from the earliest first content to the last response close. Per-stream speed and time to first content (TTFT) are medians. Q5 ran once. Q45 values are medians of three runs. Identical request hashes and cached token totals were checked for each pair. C1 starts cold. C2 and C4 reuse about half the prompt tokens. [Timings and formulas](results/v1/README.md)

### Cold prefill · first measurements vs today

The same five P4 inputs, one request per length on each build, no prefix hits. Both columns give input tokens/s of server prefill. At **22,404 tokens**, prefill went from **481.3 to 2,604.1 tok/s**.

<!-- prefill -->

| Tokens P4 | Tokens Q45 | P4 | Q45 | Speedup | Q45 TTFT |
|---:|---:|---:|---:|---:|---:|
| 696 | 696 | 376.0 | **1,475.4** | 3.92× | 0.48 s |
| 2,802 | 2,802 | 519.6 | **2,322.3** | 4.47× | 1.21 s |
| 3,633 | 3,633 | 514.6 | **2,356.7** | 4.58× | 1.55 s |
| 11,878 | 11,878 | 486.5 | **2,266.6** | 4.66× | 5.26 s |
| 22,404 | 22,404 | 481.3 | **2,604.1** | 5.41× | 8.62 s |

<!-- /prefill -->

### Cold prefill · 2K to 256K

Q45 read a fresh synthetic archive at each length and returned a six-digit ticket placed before the archive. One trial per length. TTFT includes request handling and the first generated token.

<!-- ladder -->

| Target | Actual tokens | Input tok/s | TTFT | Exact ticket |
|---|---:|---:|---:|---:|
| 2K | 2,092 | **2,218.5** | 0.95 s | ✓ |
| 4K | 4,140 | **2,112.8** | 1.96 s | ✓ |
| 8K | 8,236 | **2,258.4** | 3.65 s | ✓ |
| 16K | 16,428 | **2,624.7** | 6.26 s | ✓ |
| 32K | 32,812 | **2,335.0** | 14.05 s | ✓ |
| 64K | 65,580 | **2,651.2** | 24.74 s | ✓ |
| 128K | 131,116 | **2,527.3** | 51.89 s | ✓ |
| 256K | 262,188 | **2,294.1** | 114.30 s | ✓ |

<!-- /ladder -->

### Sampled decode · additional workloads

**Aggregate / per stream** in output tokens/s, `T=0.6`, `top_p=0.95`, seed 423, thinking off. One Q45 run per cell with a different assignment number. Prefix reuse varies by batch. The copy task repeats supplied text. The sampled C4 copy batch is excluded. One stream stopped after one token.

<!-- sample -->

| Workload | C1 | C2 | C4 |
|---|---:|---:|---:|
| French prose | **35.5** / 35.5 | **66.5** / 35.0 | **91.8** / 25.6 |
| Python | **41.0** / 41.0 | **45.3** / 25.7 | **61.8** / 18.3 |
| JSON | **50.7** / 50.7 | **78.7** / 41.4 | **118.4** / 31.6 |
| Copy | **40.5** / 40.5 | **81.2** / 42.2 | — |

<!-- /sample -->

[Request timings](results/v1/decode.csv) · [Context timings](results/v1/context.csv) · [Repeat these tests](results/v1/README.md) · [Earlier end-to-end rates including prefill](results/q45/README.md)

## Optimization history

| Stage | What changed | Measured effect or purpose |
|---|---|---|
| NCCL → RoCE | Replaced the fixed draft depth and moved reductions to direct RoCEv2 transfers. | French prose rose from 25.99 to 38.63–38.78 tok/s. |
| P4 → P5.2 | Moved W1 to EXL3 K3, cached projections and tested BF16 and FP8 prefill. | The first cold series established the P4 baseline above. |
| P6 → P8 | Rebalanced 61 expert pairs between GPUs and shared KV reads across attention heads. | 782.61 → 1,111.27 input tok/s from P5.2 to P8. |
| P9 → P12 | Grouped up to 64 routes per expert and split complete causal index tiles between ranks. | 1,411.01 at P9, then 1,502.20 tok/s at P12. |
| P13 → P20 | Fused residual and normalization passes, computed four heads per warp and summed routed outputs in order. | 1,654.56 input tok/s at P20. |
| P22 → P24 | Switched to MiaAI Lab EXL3 at P23 and removed duplicate work in small K5 projections at P24. | Mean KL fell 44.6% at P23. P24 improved short decode 2.2–2.8% with 8/8 replies unchanged. |
| P25 | Overlapped shortcut work, used mixed precision for prefill and reduced transfers in FP8. | 2,535 input tok/s on a separate 12,237-token request. |
| Q1 → Q5 | Corrected FP8 scaling, introduced four slots and interleaved short prefill slices with generation. | First complete C1/C2/C4 baseline. |
| Q6 → Q26 | Saved checkpoints near edits, batched verification and reused prefixes across slots. | Sharing cut four related requests from 42.43 to 11.65 s on Q26. |
| Q30 → Q41 | Interleaved mixed batches, parallelized sampled verification and tuned FP8 indexing and W2 reductions. | Added rotating checkpoints and support for longer conversations. |
| Q42 → Q44 | Replaced fixed windows with a shared pool, fused decay and beta, then narrowed the MXFP4 trial from nine layers to three. | Estimated weights fell from 78.554 to 75.064 GiB per GPU. |
| **Q45** | Saved active histories and checked snapshots on both ranks before restoring them. | 10/10 histories fully reused on first access after a controlled restart. |

P5.2 through P20 used [the same eleven inputs](results/prefill.csv), totaling 117,379 uncached tokens. Other stages changed weights, prompts or timing methods. [Full engineering log](CHANGELOG.md) · [Historical decode](.github/history-decode.svg) · [Historical prefill](.github/history-prefill.svg)

### Quality and limits

Against native MXFP4, Q45 matched **96.04%** of first choices across 6,536 scored positions with **0.017319 mean KL**. Only two of 204 conversations exceeded 2,048 tokens. The ticket check tests retrieval alone. The three TTGAI layers also remove some low-energy channels. The [Q46 compression experiment](experiments/q46/GPU.md) ran slower than Q45 and remains separate.

[Quality and restart tests](results/q45/README.md) · [Expert analysis](experiments/q46/README.md) · [Technical report in French](docs/Mistral-5-Flash-Q45.pdf)

## Quick start

**Requirements** · Two Linux AArch64 GB10 hosts with direct RoCE, 115 GiB available per host at launch, CUDA 13, NCCL 2, libibverbs and Zig 0.17.0. The measured profile requires a compatible external [MTP pack](REVIEW.md#mtp-boundary-and-reproduction). Weights and draft assets are separate. With only the public EXL3 checkpoint, use [P25](docs/INSTALL.md) with MTP off.

```bash
git clone --branch v1.0 https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/check.py
bash q45/rebuild.sh
```

1. [Copy the build and configure both ranks](q45/README.md). Set the model, draft, TTGAI and build paths in `local.env` on each host.
2. On each host, run `bash q45/run.sh prepare` once, then `bash q45/run.sh check`.
3. Run `bash q45/run.sh` on rank 0 and immediately on rank 1. Check `curl -fsS http://127.0.0.1:8888/health` on the head. Wait for four lanes and `warming=false`.

The public build passed CPU tests and binary section checks. The measured deployment used split storage and a local launcher. The portable launcher with full local copies still needs a two-host run.

### Settings and troubleshooting

| Setting | Use |
|---|---|
| `dgx-spark` | Model alias for `/v1/chat/completions`. Set `enable_thinking=false` to match these runs. |
| `Q45_SESSIONS` | Optional private NVMe directory. Each host has a 16 GiB quota alongside four extra RAM banks. |
| Missing draft tensors | Check the rank-specific [manifest requirements](q45/README.md) before launch. |
| Unexpectedly low TTFT | Check prefix reuse and other traffic in `/v1/load` before measuring cold prefill. |

[Dataset index](results/README.md) · [Earlier benchmarks](RESULTS.md) · [Build review](REVIEW.md) · [Four fixed slots](q26/README.md) · [Wave 8](docs/WAVE8.md)

## Credits and source

The presentation follows [MiaAI Lab’s DeepSeek V4.1 Flash 1214 recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks). All timings here use our own Mistral workloads.

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) released the base model. 2026 - Mistral. [TTGAI](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) supplied the three narrowed MXFP4 expert layers.
- **[MiaAI Lab](https://huggingface.co/Mia-AiLab)** produced the EXL3 quantization used in 33 of the 36 Q45 expert layers. The checkpoint, tokenizer and optional local draft weights are separate from this repository.
- The [Zig engine](q45/src/src/families/mistral5/) and [CUDA kernels](q45/src/kernels/cuda/) build on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes’ Mistral 5 work](https://github.com/davidkinnes/TensorFold/tree/152b6032a873569beff4ec23c98a9cece6e025c4). The [review patches](review/) are already integrated.
- The optional [draft-depth policy](q45/src/src/families/mistral5/speed-policy.zig) comes from [awlx’s Mistral 5 Nano directory](https://github.com/awlx/dsv41-single-spark/tree/d7bbcc18afa3dd9082d70ff7fa7d9ae72a973fb2/mistral-5-nano). P25 keeps its own scheduler and two-slot TP2 implementation.
- Q26 integrates selected [four-slot changes by palmsnipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/f151fcb864051904be4e527da9cf012609299571) with the Q26 scheduler, CUDA changes and prefix reuse.

[License](LICENSE) · [Notice](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
