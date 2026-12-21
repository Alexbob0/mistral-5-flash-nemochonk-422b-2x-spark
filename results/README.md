# Benchmark archive

[Main results](../RESULTS.md) · [P25](../p25/README.md) · [Wave 8](../docs/WAVE8.md) · [Version history](../CHANGELOG.md)

Run `python3 -B tools/check.py` from the repository root with Python 3.10 or later. It checks the figures in English and French and runs the offline measurement checks. No model, GPU, network call or Python package installation is required.

| Dataset | Measurement | Files |
|---|---|---|
| [Recipe v1.0](v1/README.md) | C1/C2/C4, P4 replay and cold 2K–256K sweep | [Decode](v1/decode.csv) · [Prefill](v1/context.csv) |
| [Q45](q45/README.md) | Hybrid weights, checkpoint, restart and quality | [First visits](q45/sessions.csv) · [GPU](q45/gpu.json) · [KL24](q45/kl24.json) |
| [Q46](../experiments/q46/README.md) | [Layer 12 on two GB10 GPUs](../experiments/q46/GPU.md) | [CUDA timings](../experiments/q46/gpu-data/) · [Scale sizes](../experiments/q46/scale-sizes32.csv) · [L12](../experiments/q46/l12-32.csv) |
| [Q26](q26/README.md) | Four slots, prefix sharing, synthetic agent replay and regression checks | [Groups](q26/groups.csv) · [Replay](q26/synthetic.csv) · [Checks](../tools/q26.py) |
| [Full performance history](history/README.md) | From W1 MXFP4 to P25 and the Wave 8 trial | [Decode](../.github/history-decode.svg) · [Prefill](../.github/history-prefill.svg) |
| P25 7d before the seed fix | One HTTP pass per configuration, cold prefixes on a warm engine | [Workloads and counters](p25/7d.json) · [KL summaries](p25/kl.json) |
| P25 after the fix | Cached greedy decode with and without the MTP depth cap | [16 pairs](p25/pairs.json) · [12 exact-answer tasks](p25/quality.json) |
| P25 API | Invalid parameters, prefix reuse, seed handling and request order | [API](p25/api.json) · [Probe](p25/probe.json) · [Sampling](p25/sampling-order.json) · [Long greedy](p25/order.json) |
| Wave 8 experiment | 12 passes on one fixed block, separate quality suite | [Timings by rank](wave8/trials.csv) · [204 cases](wave8/quality.csv) · [Summary](wave8/summary.json) · [CPU check](wave8/boundary-1024.json) |
| P5.2 to P24 | Same 11 prompts, 117,379 uncached input tokens | [Prefill](prefill.csv) · [P23 and P24 decode](decode.csv) |
| P24 dual slot | 49 HTTP waves and a separate four-client cold replay | [Raw waves](raw.jsonl) · [Summary](summary.json) · [Cold replay](cold4.jsonl) · [Cold summary](cold4.json) |
| Historical quality | Teacher-forced comparisons with several references | [Checkpoints](quality/checkpoints.json) · [Position records](quality/) · [Paired estimates](quality/paired.json) |

## Reading the numbers

- Rates use the unrounded durations. Aggregate rates divide total tokens by total wall time. HTTP measurements and GPU-only timings have different denominators.
- KL is the mean divergence in nats from the indicated reference distribution to the tested distribution. Lower means closer agreement. Top-1 reports the fraction of scored positions sharing the same most likely token.
- The P25 and Wave 8 archives provide summary statistics and paired measurements. The checks cannot regenerate logits, independently grade hashed responses or infer deployment speed without MTP.
- All public figures are generated from these files. Regenerate with `python3 -B tools/charts.py --write`, then rerun the checks.

## Archived figures

[Prefill, sharing and restart](../.github/milestones.svg) · [Préremplissage, partage et reprise](../.github/milestones.fr.svg)

[Temps avant le premier token](../.github/p25.fr.svg) · [Débit HTTP](../.github/throughput.fr.svg) · [Plafond MTP](../.github/policy.fr.svg) · [Qualité](../.github/quality.fr.svg) · [Wave 8](../.github/wave8.fr.svg) · [Dix jalons historiques](../.github/prefill.fr.svg)
