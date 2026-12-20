<h1 align="center">Mistral 5 Flash on 2× DGX Spark</h1>

<p align="center">
  <strong>NemoChonk Flash 422B A24B · EXL3 3.0 bpw</strong><br>
  Quantized by <strong><a href="https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw">MiaAI Lab</a></strong> · TensorFold Zig/CUDA engine optimized by <a href="https://github.com/Alexbob0">Alexbob0</a>
</p>

<p align="center">
  <a href="CHANGELOG.md">Optimization history</a> ·
  <a href="docs/INSTALL.md">Installation</a> ·
  <a href="RESULTS.md">Benchmarks</a> ·
  <a href="REVIEW.md">Engine review</a> ·
  <a href="GUIDE.fr.md">Français</a>
</p>

## P25 7d · current build

**2,535 input tok/s** on a 12,237-token request with no prefix hit. **44.72 output tok/s** in a separate cached greedy decode test. Both measurements used two GB10 GPUs and a local MTP draft pack. The public launcher defaults to `--no-mtp`. Its GPU performance remains unmeasured.

![P25 prefill throughput and mean time to first token for three workloads](.github/p25.svg)

The four-client run shared two slots. Its longest streaming gap was **0.99 s**. A separate follow-up reused **12,288 tokens**. Two short greedy pairs reached **51.25 and 53.27 output tok/s** across clients, including prefill and queueing.

- **Quality** · Across 6,536 scored positions, agreement with MXFP4 went from 96.50% on P24 to 96.36% on P25 7d. Mean KL rose from 0.014779 to 0.017092. These measurements do not establish lossless inference.
- **Sampling** · The current build honors `seed`. Changing concurrent request order can still change the output.
- **Optional MTP depth cap** · All 16 greedy pairs matched. The cap reduced decode throughput by 2.85%, so it stays off.

[Install P25](docs/INSTALL.md) · [Measurements and limitations](p25/README.md) · [Recalculate the results](p25/bench/replay.py) · [Raw counters and hashes](results/p25/)

## P5.2 through P24 · historical comparison

These versions share an 11-prompt workload. P25 used different prompts and is shown separately above.

![Prefill rose from 783 to 1,655 tokens/s across versions. Teal shows the earlier local checkpoint. Orange shows P23 and P24 with MiaAI Lab EXL3.](.github/prefill.svg)

**2.11× prefill throughput** · 149.98 s at P5.2 and 70.92 s at P24 for the same 117,379 input tokens on two GB10 GPUs. Most of the speedup came before the switch to MiaAI Lab’s quant. P24 kept that throughput and accelerated decoding on Mia’s weights.

- **Model** · P23 and P24 read [MiaAI Lab’s original 36 EXL3 shards](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/tree/049e2ade35e2faf982ccf68a7064fb4fa31823e9) directly, without requantization.
- **Engine** · Two-way tensor parallelism over RoCE, two independent 262,144-token slots, FP8 KV, system and tool-prefix reuse.
- **API** · OpenAI Chat Completions, streaming and tools at `http://127.0.0.1:8888/v1` with the alias `dgx-spark`.

### Hardware and deployment

Measured on two ASUS Ascent GX10 systems with NVIDIA GB10 GPUs. Historical runs include a separate local MTP draft module. The public launcher defaults to `--no-mtp`. Its compilation and CPU checks passed. GPU performance for that configuration remains unmeasured.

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

Each row combines two generations of 128 tokens. The longer cases produced different outputs, so draft acceptance also affects the comparison. [Decode data](results/decode.csv) · [Protocol](RESULTS.md)

### Agent throughput · P24 with two resident slots

| HTTP clients | Sampling, aggregate tok/s | Greedy, aggregate tok/s | Sampling median TTFT |
|---:|---:|---:|---:|
| 1 | 21.62 | **41.17** | 0.19 s |
| 2 | **33.69** | 34.22 | 0.32 s |
| 4 | 33.77 | 35.16 | 3.93 s |

Sampling used temperature 0.7 and top_p 0.95. Going from one client to two raised sampled throughput by **55.8%** and lowered greedy throughput by **16.9%**. The scheduler only speculates with one active sequence. Four clients share two slots, so queue time increases. These rates include queueing and prefill. [Counters and next experiments](REVIEW.md)

## Quick start

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/progress.py    # version history and chart
python3 -B tools/replay.py      # P24 concurrency and quality checks
python3 -B p25/bench/replay.py  # P25 paired decode, seed and quality checks
```

All three commands run offline with Python 3.10+ and no weights. For inference, follow the [two-node installation guide](docs/INSTALL.md) to compile, download the pinned quant, validate both ranks and start the API.

## Credits and source

- **[MiaAI Lab](https://huggingface.co/Mia-AiLab)** produced the EXL3 quantization used by this recipe. The checkpoint, tokenizer and optional local draft weights are separate from this repository.
- The [Zig engine](p25/src/src/families/mistral5/) and [CUDA kernels](p25/src/kernels/cuda/) build on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes’ Mistral 5 work](https://github.com/davidkinnes/TensorFold/tree/152b6032a873569beff4ec23c98a9cece6e025c4). The [review patches](review/) are already integrated.

- The optional [draft-depth policy](p25/src/src/families/mistral5/speed-policy.zig) comes from [awlx’s Mistral 5 Nano directory](https://github.com/awlx/dsv41-single-spark/tree/d7bbcc18afa3dd9082d70ff7fa7d9ae72a973fb2/mistral-5-nano). Flash keeps its own scheduler and two-slot TP2 implementation.

[License](LICENSE) · [Notice](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
