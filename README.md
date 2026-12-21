# Mistral 5 Flash on 2× DGX Spark

**NemoChonk Flash 422B A24B** · [MiaAI Lab EXL3](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) + [TTGAI MXFP4](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) · TensorFold Zig/CUDA

[Setup](q45/README.md) · [Benchmarks](results/q45/README.md) · [Expert compression](experiments/q46/README.md) · [Full report · PDF in French](docs/Mistral-5-Flash-Q45.pdf) · [History](CHANGELOG.md) · [Français](GUIDE.fr.md)

Two ASUS Ascent GX10 systems served four concurrent requests from a shared **1,048,576-token KV pool**. Q45 processed a cold 100,056-token prompt at **2,616 input tokens/s**. After a controlled restart, it restored **10 of 10 project histories** from NVMe. Each project returned its own six-digit code without recomputing the prompt.

![Three separate tests. Cold prefill fell from 149.98 to 70.92 seconds. Prefix sharing cut a four-client batch from 42.43 to 11.65 seconds. Complete restores after restart rose from six to ten.](.github/milestones.svg)

[Download chart](docs/milestones.png) · [Prefill timings](results/prefill.csv) · [Shared prompts](results/q26/groups.csv) · [Restart timings](results/q45/sessions.csv)

## Which recipe should I use?

| What you have | Build | Serving profile |
|---|---|---|
| Pinned public MiaAI Lab checkpoint | [P25](docs/INSTALL.md) | Two 262,144-token slots. MTP off by default. |
| Same checkpoint and compatible external MTP pack | [Q26](q26/README.md) | Four fixed slots with cross-request prefix sharing. |
| Both of the above and three TTGAI expert files | [Q45](q45/README.md) | Four slots share a dynamic pool, four more histories in RAM and optional NVMe persistence. |

The measurements used **two GB10 GPUs over RoCE and a local MTP pack**. The public P25 path without MTP has build and CPU checks only. The repository ships source and measurements. Weights, tokenizer and draft assets are separate.

## Q45 measurements

| Workload | Result |
|---|---:|
| Uncached prefill, 100,056 tokens | 38.24 s · 2,616 tok/s |
| Tail edit, 99,984 of 100,088 tokens reused | 299 ms to first content |
| Four clients, cold prefixes · 192 output tokens each | 82.28 tok/s sampled code · 110.93 tok/s greedy JSON |
| Four clients, half the input cached · median of three | **92.70 tok/s sampled code · 118.47 tok/s greedy JSON** |
| First visit after restart, 10 × 24,036 tokens | 240,360 tokens reused · 243–380 ms to first content |
| Next-token agreement with native MXFP4 | 96.04% top‑1 · 0.017319 mean KL |

The four-client rates include prefill. The [repeat runs](results/q45/warm.csv) matched Q44’s prompts and cached token counts. Q44’s single recorded run was faster. The shared pool is a capacity limit. The longest single Q45 input measured here was 100,088 tokens. Only two conversations in the [quality test](results/q45/README.md#quality) exceeded 2,048 tokens.

## What changed

Q45 saves eligible active prompts before shutdown. Both ranks verify each snapshot before replacing the live context. If one file is missing, the two hosts fall back together. The [failure test](results/q45/README.md) completed the request with one copy unavailable.

[Q46 GPU experiment](experiments/q46/GPU.md) · On layer 12, the new compact path reproduced native expert outputs to within 4.77 × 10⁻⁷ on four synthetic probes. Its best compressed variant took **167–169 µs per eight experts**, compared with **129–131 µs for Q45**. Q45 remains the serving profile. These are isolated kernel timings.

## Reproduce the numbers

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/check.py
```

The offline checks use Python 3.10+ and its standard library. See the [data index](results/README.md), [complete benchmark series](RESULTS.md), [Wave 8 experiment](docs/WAVE8.md) and [implementation review](REVIEW.md).

## Credits and source

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) released the base model. 2026 - Mistral. [TTGAI](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) supplied the three narrowed MXFP4 expert layers.
- **[MiaAI Lab](https://huggingface.co/Mia-AiLab)** produced the EXL3 quantization used in 33 of the 36 Q45 expert layers. The checkpoint, tokenizer and optional local draft weights are separate from this repository.
- The [Zig engine](q45/src/src/families/mistral5/) and [CUDA kernels](q45/src/kernels/cuda/) build on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes’ Mistral 5 work](https://github.com/davidkinnes/TensorFold/tree/152b6032a873569beff4ec23c98a9cece6e025c4). The [review patches](review/) are already integrated.
- The optional [draft-depth policy](q45/src/src/families/mistral5/speed-policy.zig) comes from [awlx’s Mistral 5 Nano directory](https://github.com/awlx/dsv41-single-spark/tree/d7bbcc18afa3dd9082d70ff7fa7d9ae72a973fb2/mistral-5-nano). P25 keeps its own scheduler and two-slot TP2 implementation.
- Q26 integrates selected [four-slot changes by palmsnipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/f151fcb864051904be4e527da9cf012609299571) with the Q26 scheduler, CUDA changes and prefix reuse.

[License](LICENSE) · [Notice](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
