<h1 align="center">Mistral 5 Flash on 2× DGX Spark</h1>

<p align="center">
  <strong>NemoChonk Flash 422B A24B · EXL3 3.0 bpw</strong><br>
  Quantized by <strong><a href="https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw">MiaAI Lab</a></strong> · TensorFold Zig/CUDA engine optimized by <a href="https://github.com/Alexbob0">Alexbob0</a>
</p>

<p align="center">
  <a href="q26/README.md">Q26</a> ·
  <a href="p25/README.md">P25 7d</a> ·
  <a href="docs/INSTALL.md">Installation</a> ·
  <a href="RESULTS.md">Benchmarks</a> ·
  <a href="docs/WAVE8.md">Wave 8</a> ·
  <a href="CHANGELOG.md">History</a> ·
  <a href="GUIDE.fr.md">Français</a>
</p>

## Q26 · four agents on two GB10 GPUs

**Four independent 262,144-token contexts** with the same MiaAI Lab EXL3 weights. In a cold synthetic test, four clients each read 25,242 tokens with a shared archive and different endings. The batch finished in **11.65 s with cross-slot prefix reuse** and **42.43 s without it** on the same Q26 binary. All four clients retrieved their own six-digit code in both runs. The 3.64× ratio applies to this batch, with one run per setting.

| Workload | Result |
|---|---:|
| Four independent cold inputs of 262,080 tokens each | 1,048,320 input tokens in 491.90 s |
| 22 successive edits to one long history | 0.460 s median to first content |
| Four short JSON outputs of 192 tokens each | 116.42 output tok/s combined |
| 114 synthetic calls with repeated histories | 8,668,880 of 9,126,044 input tokens reused |

**Q26 requires a separate compatible MTP pack on both hosts.** With only the public checkpoint, use the two-slot P25 recipe below. The Q26 sources include the Zig server, CUDA kernels, a four-slot launcher and synthetic test clients. The archive covers the 20 December runs and a separate build verification on 21 December 2026.

[Build Q26](q26/README.md) · [Full report in French](docs/Q26.fr.md) · [PDF](docs/Mistral-5-Flash-Q26.pdf) · [Data and methods](results/q26/README.md) · [English results](RESULTS.md#q26)

## P25 7d · two slots with optional MTP

**P25 7d** runs [MiaAI Lab’s 36 EXL3 shards](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/tree/049e2ade35e2faf982ccf68a7064fb4fa31823e9) on two NVIDIA GB10 GPUs over RoCE. The server keeps two independent 262,144-token contexts with FP8 KV, prefix reuse, streaming and tool calls.

**2,535 input tok/s** on a 12,237-token request with no cache hit and **44.72 decode tok/s** in a separate cached greedy test. Both runs used two ASUS Ascent GX10 systems with a local MTP draft pack. The [public installation](docs/INSTALL.md) uses the original checkpoint and defaults to `--no-mtp`. It passed build and CPU checks. Its GPU throughput remains unmeasured.

P25 recovered the embedded code on both the 12,237-token and 25,037-token inputs. The first token arrived after **4.83 s** and **9.93 s**, respectively. Four clients shared two slots with a longest streaming gap of **0.99 s**. A separate follow-up reused **12,288 tokens**.

## Decode and prefill from the MXFP4 baseline

The earliest two-host setup used **MXFP4 for W1 and EXL3 K3 for W2**. The first recorded French decode rate was **25.99 tok/s** with NCCL and fixed MTP. The first prefill record was **486.5 tok/s** on 11,878 input tokens at P4. These are different runs. Compare rows within each numbered test because prompts, timing methods and cache state changed between campaigns.

[Decode in full size](.github/history-decode.svg) · [Prefill in full size](.github/history-prefill.svg) · [Protocols and data](results/history/README.md)

### Decode

![Decode rates from the MXFP4 NCCL baseline through the P25 request seed fix, grouped by protocol](.github/history-decode.svg)

### Prefill

![Prefill from P4 MXFP4 to P25 and the Wave 8 experiment. Asterisks mark failed retrieval tests.](.github/history-prefill.svg)

## What to run

| Goal | Start here |
|---|---|
| Serve P25 with the public checkpoint | [P25 build and two-host setup](docs/INSTALL.md) · [API and sampling](p25/README.md) |
| Check the numbers without GPUs | [Benchmark archive](results/README.md) · `python3 -B tools/check.py` |
| Review the P25 implementation | [Engine map](REVIEW.md) · [Zig](p25/src/src/families/mistral5/) · [CUDA](p25/src/kernels/cuda/) |
| Rebuild the previous version | [P24 source](p24/) · [Build script](dual24/rebuild.sh) · [History](CHANGELOG.md) |

Use OpenAI Chat Completions at `http://127.0.0.1:8888/v1` with model `dgx-spark`. The current build accepts a signed 64-bit `seed`. Reordering concurrent requests can still change their answers.

## One client or two

Two clients produced **52.24 output tok/s** in greedy mode and **48.30 tok/s** with sampling. Each setting ran once on the same four tasks before the seed fix. These rates include the time spent waiting and processing prompts.

With a fully cached prompt, the optional Nano draft cap reduced single-stream decode throughput from **44.72 to 43.44 tok/s**. All 16 pairs returned matching text. The cap stays off. [Per-task chart and API checks](p25/README.md) · [Measurement details](RESULTS.md)

## Quality and Wave 8

P25 7d agreed with the MXFP4 reference on **96.36%** of 6,536 scored positions. The 204 cases include just two long prompts. Top-1 agreement measures how often two models predict the same next token. Answer correctness requires a separate check. Both draft settings passed 10 of 12 separate exact-answer tasks.

**Wave 8 remains experimental.** The compact expert cache won five of six pairs on a fixed block. Throughput rose **0.48%** by median time and fell **2.36%** across all runs. It also changed the first choice at **163 positions** relative to P25. The public engine keeps the P25 path. [Paired timings and quality analysis](docs/WAVE8.md)

## Earlier versions

P5.2 took 149.98 s and P24 took 70.92 s for the same 117,379 input tokens, a **2.11×** increase in throughput. P25 used different prompts. The chart separates those measurements.

[All optimization steps](CHANGELOG.md) · [P23 and P24 decode comparison](RESULTS.md) · [P24 source review](REVIEW.md)

## Verify the archive

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/check.py
```

The checks run offline with Python 3.10+ and the standard library. They recalculate rates from recorded times, check the archived comparisons and verify every chart. To update the figures after changing data, run `python3 -B tools/charts.py --write`.

## Credits and source

- **[MiaAI Lab](https://huggingface.co/Mia-AiLab)** produced the EXL3 quantization used by this recipe. The checkpoint, tokenizer and optional local draft weights are separate from this repository.
- The [Zig engine](p25/src/src/families/mistral5/) and [CUDA kernels](p25/src/kernels/cuda/) build on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes’ Mistral 5 work](https://github.com/davidkinnes/TensorFold/tree/152b6032a873569beff4ec23c98a9cece6e025c4). The [review patches](review/) are already integrated.
- The optional [draft-depth policy](p25/src/src/families/mistral5/speed-policy.zig) comes from [awlx’s Mistral 5 Nano directory](https://github.com/awlx/dsv41-single-spark/tree/d7bbcc18afa3dd9082d70ff7fa7d9ae72a973fb2/mistral-5-nano). P25 keeps its own scheduler and two-slot TP2 implementation.
- Q26 integrates selected [four-slot changes by palmsnipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/f151fcb864051904be4e527da9cf012609299571) with the Q26 scheduler, CUDA changes and prefix reuse.

[License](LICENSE) · [Notice](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
