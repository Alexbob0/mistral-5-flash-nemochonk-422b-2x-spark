# P25 7d on two GB10 GPUs

[Build and launch](../docs/INSTALL.md) · [Zig](src/src/families/mistral5/) · [CUDA](src/kernels/cuda/) · [Archived measurements](../results/p25/)

P25 reads the original [MiaAI Lab EXL3 checkpoint](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw). The [launcher](launcher) configures mixed-precision prefill, FP8 reduction, overlapped shortcut work and two interleaved slots. TP protocol 6 checks that both ranks agree on the execution settings. AR2 splitting stays off. Build once and copy the same launcher, binary and cubin to both ranks. Use a separate build directory for [P24](../p24/).

The public recipe defaults to `--no-mtp`. All deployment figures below used an additional local MTP draft pack. The public configuration passed compilation, CPU tests and both ranks' manifest checks. Its GPU throughput is unmeasured. The [Wave 8 compact cache](../docs/WAVE8.md) remains experimental. Its measurements are archived separately.

## 7d baseline · 20 December 2026

These [HTTP measurements](../results/p25/7d.json) preceded the seed fix. The engine was warm and each row had zero cached tokens. Prefill rate divides computed tokens by the server's prefill busy time. The P24 history uses a different set of prompts, so a speedup percentage between the two runs would be misleading.

![P25 prefill rate and time before the first token](../.github/p25.svg)

| Workload | Prompt tokens | Prefill tok/s | Mean time to first token |
|---|---:|---:|---:|
| Single request | 12,237 | 2,535 | 4.83 s |
| Single request | 25,037 | 2,524 | 9.93 s |
| Four clients sharing two slots | 49,958 total | 2,363 | 15.13 s |

Both single requests recovered the embedded code. A separate second turn reused 12,288 tokens. Two greedy pairs reached 51.25 and 53.27 output tokens/s across clients, including prefill and queueing.

![P25 aggregate throughput with one or two active clients](../.github/throughput.svg)

Combining the two greedy pairs gives 512 tokens in 9.80 seconds, or 52.24 tok/s across clients. [HTTP calculation and sampling results](../RESULTS.md)

[Distribution checks](../results/p25/kl.json) compare 7d with the original MXFP4 reference over 204 cases. Mean KL from reference to EXL3 was 0.017092 across 6,536 positions, with 96.36% top-1 agreement. The two prompts longer than 2,048 tokens contributed only 93 positions. Their mean KL was 0.025474 and perplexity rose 3.90%. These results do not establish lossless inference. The archive contains aggregate statistics only. The offline checks cannot regenerate the logits.

## Seed handling and optional MTP depth control

Both completion endpoints accept a signed 64-bit JSON integer for `seed`. Omit it or use `null` to retain the per-request default. In the [isolated test](../results/p25/probe.json), the same seed reproduced the response with and without a cached prompt. Reversing [two concurrent sampled requests](../results/p25/sampling-order.json) changed both responses with seeds and per-prompt slots held fixed. Even [four long greedy requests](../results/p25/order.json) sometimes varied at the same admission order. A seed alone cannot ensure identical results across batches.

The [Nano policy](src/src/families/mistral5/speed-policy.zig) caps the number of drafts on eligible single-sequence greedy rounds. It learns separately for each request. Set `"tf_m5_speed_policy": true` in the request body to try it with MTP. The filter can stop before the cap. The default is **off**.

![Median per-task decode rate with and without the cap](../.github/policy.svg)

| Cached greedy test | Default | Cap enabled |
|---|---:|---:|
| Decode tok/s | 44.72 | 43.44 |
| Outputs matching the 7d baseline | 16/16 | 16/16 |
| Separate exact-answer exercises | 10/12 | 10/12 |

The [paired test](../results/p25/pairs.json) used four prompts, four pairs per prompt, alternating order and 128 generated tokens per reply. Each mode's rate divides 2,032 tokens after the first token by total server decode time. The cap won 5 of 16 pairs and reduced aggregate throughput by 2.85%. One interrupted pair was repeated. Both modes failed the same [two Python exercises](../results/p25/quality.json).

## Reproduce the checks

Run `python3 -B tools/check.py` for the whole archive. From the repository root, run `python3 -B p25/bench/replay.py` to recalculate the paired rates and verify the archived hashes and counts offline. Run `bash p25/rebuild.sh test` for the CPU suites. With the tokenizer available, run `ENGINE=p25 bash tools/prefix-test.sh /path/to/checkpoint`.

For new HTTP measurements, use an idle pair. These commands replace cached prefixes. The prompt tag preserves the original synthetic input text. The fixed seed now applies to sampled requests, so their outputs can differ from the earlier 7d run.

```bash
mkdir -p runs
cd "$(mktemp -d "$PWD/runs/p25.XXXXXXXX")"
python3 -B ../../p25/bench/bench_suite.py --tag local --prompt-tag p25-v7c --out local.json
python3 -B ../../p25/bench/probe.py --expect-seed --out probe.json
python3 -B ../../p25/bench/quality.py
# The next two tests require an active MTP pack.
python3 -B ../../p25/bench/check_api.py
python3 -B ../../p25/bench/compare.py
```

The [public verification record](../RESULTS.md#p25-build-checks) covers the CPU tests, manifests and CUDA section comparison. The optional startup scorer targets an offline calibration environment. The launcher disables it and profiling. No weights, tokenizer, calibration inputs or logits ship here.
