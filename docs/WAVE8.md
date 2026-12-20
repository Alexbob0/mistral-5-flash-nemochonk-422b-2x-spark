# Wave 8 · compact expert cache

[Current build](../p25/README.md) · [Paired timings](../results/wave8/trials.csv) · [Quality by case](../results/wave8/quality.csv) · [Recalculate](../tools/wave8.py)

**Decision on 20 December 2026 — keep P25 7d.** The extra cache saved a median of 20.8 ms per pair but took longer across the six pairs combined. It used about 3.47 GiB on rank 0 and 3.44 GiB on rank 1. The public package includes measurements and an offline verifier. The experimental kernels and deployment scripts are outside the public engine.

## What changed

Both modes used the same MiaAI Lab EXL3 tensors, expert placement and two GB10 GPUs. The trial retained the original EXL3 weights for decoding. During prefill it used an extra MXFP8 copy of the routed projections in layers 12 and 16. The conversion skipped channels with zero W1 output scale and padded each expert to a multiple of 128 channels. Both ranks recorded 204 uses per layer and 18,604 input tokens per layer on the quality suite.

The comparison measures the combined effect of conversion and compaction. It cannot isolate the contribution of removing zero channels.

## Six pairs on one fixed block

![All twelve times with both slow trials retained](../.github/wave8.svg)

After warming up both modes, the engine processed the same block of 12,288 tokens twelve times. Each pair reversed the order of the previous pair. For each pass, the larger of the two rank times determines throughput. The GPU timer covers prefill and excludes cache construction, HTTP, queueing and decode. The first generated token matched across all passes.

| Throughput calculation | P25 7d | Compact | Change |
|---|---:|---:|---:|
| 12,288 tokens divided by median time | 2,641.5 tok/s | 2,654.1 tok/s | +0.48% |
| 73,728 tokens divided by total time | 2,600.4 tok/s | 2,539.1 tok/s | −2.36% |

The compact mode won five pairs. Its first timed pass took 5,888.2 ms. The slowest P25 pass took 5,099.0 ms. Both are included. The median reflects a typical run while the total includes the full cost of the slow passes. Six pairs on a single input give limited evidence about other workloads. The [HTTP figures](../RESULTS.md) use different prompts and timers.

## Quality against two references

The same 204 conversations supplied 6,536 teacher-forced positions. The evaluation used FP64 log-softmax over the full vocabulary. Each position contributes equally.

| Metric | P25 7d | Compact |
|---|---:|---:|
| Mean KL from MXFP4 in nats | 0.017092 | 0.017150 |
| Top-1 match with MXFP4 | 96.36% | 96.24% |
| Perplexity on the supplied continuation | 2.12746 | 2.12822 |
| Top-1 match on 93 long-context positions | 95.70% | 92.47% |

The change in mean KL was +0.000059. A paired bootstrap with 10,000 draws over conversations gave a 95% interval from −0.000824 to +0.000875. The interval includes zero. It does not establish equivalence. Just two cases exceeded 2,048 tokens.

Comparing P25 directly with the compact path gives a mean KL of 0.007243. The most likely token changed at **163 of 6,536 positions**, including 43 first-answer positions. This counts token disagreements. It does not measure incorrect answers. Repeated P25 runs would help quantify background variation.

## Additional context lengths

Eight more inputs each contributed eight positions. At 1,024 tokens, three of the eight top choices changed, all at the end of the sequence. A [separate CPU calculation](../results/wave8/boundary-1024.json) confirmed the mean direct KL of 0.490235 there. The other seven lengths had identical top choices. These 64 positions have no MXFP4 comparison and are separate from the 6,536 above.

## Check the archive

Run `python3 -B tools/wave8.py` from the repository root. It checks timing order and layer use, recomputes rates, weights per-case measurements by scored positions, repeats the bootstrap and checks the boundary summary. The [archive](../results/wave8/summary.json) contains aggregate statistics. Recomputing model logits requires separate weights and calibration inputs.
