# Engine review · P25 7d and P24

[Measurements](RESULTS.md) · [Rebuild the public engine](docs/INSTALL.md) · [Wave 8 decision](docs/WAVE8.md)

## Current code paths

| Area | P25 source | Evidence and open question |
|---|---|---|
| Request seed | [Server](p25/src/src/families/mistral5/server.zig) · [Scheduler](p25/src/src/families/mistral5/scheduler.zig) | [Two concurrent requests](results/p25/sampling-order.json) changed output when admission order reversed. Compare the first differing logits with batch membership held fixed. |
| Draft depth | [Policy](p25/src/src/families/mistral5/speed-policy.zig) · [Verification](p25/src/src/families/mistral5/cuda_mtp.zig) | The cap reduced [paired decode throughput](results/p25/pairs.json) by 2.85%. Check draft acceptance and verify-round cost together. |
| TP settings | [Engine](p25/src/src/families/mistral5/cuda_engine.zig) · [Transport](p25/src/src/families/mistral5/tp_comm.zig) | Protocol 6 checks execution settings across ranks. Use matching binaries and the same CUDA module on both hosts. |
| Expert prefill | [Routed branches](p25/src/src/families/mistral5/cuda_types.zig) · [CUDA](p25/src/kernels/cuda/) | The [Wave 8 comparison](docs/WAVE8.md) combined compaction and conversion. A dense MXFP8 control and repeated P25 runs would help separate these effects. |
| Prefix reuse | [Cache](p25/src/src/families/mistral5/cuda_prefix.zig) · [Probe](p25/prefix_probe.zig) | [7d](results/p25/7d.json) reused 12,288 tokens on the second turn. Check branch edits separately from exact reuse. |

## P24 review for MiaAI Lab

The following questions and code links record the earlier P24 campaign. Its measurements use a different HTTP workload from P25.

**Can we keep two agent histories resident while recovering the single-stream speculative decoding advantage?** [MiaAI Lab](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) produced the EXL3 quantization. P23 and P24 load the original tensors directly. The [measured system](RESULTS.md) also has a separately prepared local MTP module. The public model alone is sufficient to study the target-model paths, cache and ordinary batched decoding.

[What changed from P5.2 to P24](CHANGELOG.md) · [Measured results](RESULTS.md) · [Install the public build](docs/INSTALL.md)

## What to inspect first

1. **Verify two sequences within eight rows.** In [scheduler.zig](p24/src/src/families/mistral5/scheduler.zig#L365), speculation is gated by `B == 1`. Greedy C1 drafted 1,620 candidates for 1,536 generated tokens. Greedy C2 drafted only 36. These counters include n-gram proposals. At B=2 the ordinary decoder maintains draft state for the return to B=1. Time that work separately. [cuda_mtp.zig](p24/src/src/families/mistral5/cuda_mtp.zig) uses depth four plus a target row. Two sequences would need ten rows. [tp_plan.zig](p24/src/src/families/mistral5/tp_plan.zig) caps verification at eight. First test three proposals per stream with two target rows. Simply removing the batch guard would violate the row budget. Inspect graph capture, rank-1 control packets, per-slot rollback, GDP state and rejection recovery. Test unequal output lengths, a rejected first proposal and a cancellation.
2. **Measure short-context decoding at B=2.** [cuda_engine.zig](p24/src/src/families/mistral5/cuda_engine.zig#L1983) selects the short graph for a single sequence below the position threshold. Compare B=1/B=2 at positions 2,047 and 2,048, mixed positions, and B=2 returning to B=1. Disable MTP in both arms first. Compare accepted tokens and wall time before trying this in the speculative path.
3. **Reduce decode stalls during prefill.** Cold C4 reached 1,601 input tok/s with a worst output gap of 7.46 seconds. A 12,288-token chunk at that rate occupies roughly 7.7 seconds. This is a hypothesis about the bottleneck. Measure a shorter scheduling quantum only while another slot is decoding. Preserve absolute checkpoint boundaries in [cuda_prefix.zig](p24/src/src/families/mistral5/cuda_prefix.zig). Report TTFT and the longest gap for a short request arriving during a long prompt, along with computed prefill throughput.
4. **Distinguish a changed suffix from an evicted branch.** A tool result can move the two-token thinking suffix. Saving the state before that suffix fixes this case. When A and B share only a prefix, the scheduler may start a branch cold to protect the other history. Compare A/B/A/B and A/B/C/A. Check KV, DSA indices, GDP accumulators, convolution state and MTP hidden state on both ranks. A raw token match alone does not establish that the matching state is restorable.

## P24 code map

| Change | Review material | What to check |
|---|---|---|
| K5 EXL3 decode | [P23 → P24 CUDA diff](review/p23-p24.patch) · [P24 kernel](p24/src/kernels/cuda/mistral5_exl3.cuh) | Register pressure, projection geometry, effects on numerical agreement |
| Prompt snapshots | [Cache diff](review/cache.patch) · [91K probe](p24/prefix_probe.zig) | Exact reuse, tool returns, grid-aligned edits, cancellation |
| Two resident sequences | [Dual-slot diff](review/dual.patch) · [scheduler](p24/src/src/families/mistral5/scheduler.zig) | Admission, eviction, interleaved chunks, verification-row limits |
| HTTP integration | [Alias diff](review/server.patch) · [server](p24/src/src/families/mistral5/server.zig) | Tool calls, SSE, canonical model name and alias |
| TP manifests | [Builder](tools/prepare.py) · [CPU validator](p24/src/src/families/mistral5/check_manifest.zig) | Tensor identity and expert ownership on both ranks |

The engine parses 92 sublayers comprising 40 GDP, 12 sparse MQA, four dense FFN and 36 MoE operations. Each MoE routes to 10 out of 512 experts. The DSA indexer selects up to 2,048 positions. The [loader](p24/src/src/families/mistral5/cuda_types.zig) reads tensor offsets directly from the named safetensors files. Experts 0–255 belong to rank 0 and 256–511 to rank 1. Both ranks reference the shared tensors.

## MTP boundary and reproduction

The main checkpoint index has 150,051 names. Each rank retains 76,323 names, including 18,432 expert trellis projections. The optional module adds 1,589 entries per rank from six files per rank. Its masks apply only to the auxiliary module. The reference run kept the main weight files unchanged.

- [Rank 0 auxiliary mapping](tools/mtp-rank0.json) and [rank 1 mapping](tools/mtp-rank1.json) list tensor keys and basenames. They contain no weights.
- To use an existing matching P24 pack, set `MTP_DIR` on each host to a directory with its six files and `mtp-masks.safetensors`. The loader checks mask identity, tensor names and expert geometry. These checks do not prove numerical equivalence of a replacement draft model.
- Leave `MTP_DIR` unset for the public checkpoint alone. Matching the historical greedy numbers requires the original auxiliary assets. Sampling at top_p 0.95 disables speculative proposals in the recorded workload, though enabling the auxiliary module can still change runtime costs.

For comparisons, report the exact MTP setting, sampling policy, compiled module identity, cache-hit counts and per-request timing. The P24 cold four-client replay measured 1,601.5 input tok/s over 49,934 tokens. The P25 four-client trial measured 2,363.1 over a different 49,958-token input. A controlled speedup estimate requires the same inputs.
