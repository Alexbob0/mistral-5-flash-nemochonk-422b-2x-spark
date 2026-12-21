# Performance history from MXFP4

[Decode](../../.github/history-decode.svg) · [Prefill](../../.github/history-prefill.svg) · [Décodage](../../.github/history-decode.fr.svg) · [Préremplissage](../../.github/history-prefill.fr.svg)

The charts cover the archived model-level stages on two GB10 GPUs. Read each numbered panel as a separate test. The bar shows the first numerical column in tokens per second. The other columns give task-specific or context-specific measurements, except for the Wave 8 pass count. The inputs, number of timed tokens, instrumentation and model weights changed during development. A single overall speedup would combine these effects.

## Original baseline and K3

[Early measurements](early.json) preserve the reported precision of the original TP2 optimization log, the P4 benchmark record and the four K3 runs. The early setup used **MXFP4 W1, EXL3 K3 W2**. The all-native MXFP4 reference used later for distribution checks has no corresponding serving benchmark in this series.

- The first decode record used NCCL and fixed MTP. The next record used RoCE and adaptive verification. The graph shows the lower endpoint where the original log gives ranges. French prose measured 38.63–38.78, English prose 35.00–35.75 and fresh code 45.79–46.68 tok/s on RoCE. The early IDE exercise differs from the later code-copy test.
- P4 is the first archived prefill measurement in this set. The original table included 696, 2,802, 3,633, 11,878 and 22,404 tokens. The last three feed the historical chart. The [v1.0 replay](../v1/README.md) uses all five. The K3 series used similar lengths, with exact counts in the JSON file. The bars use the middle prompt. P5 K3 denotes the initial unoptimized K3 run. P5.2 prof. includes instrumentation.
- P4 measured served tokens after the first token over decode busy time. The K3 tool counted all completion tokens over server decode time. These early rates are preserved as reported. Later charts explicitly remove the first token from each reply.

## Four and eleven long prompts

[Request timings](requests.csv) include 335 calls. The four preliminary configurations used the first four prompts, totaling 45,775 tokens. The next 29 configurations each processed 11 prompts totaling 117,379 tokens. The two columns labeled 10,988 and 20,175 show individual prompts of those lengths.

- Prefill divides all input tokens by the sum of prefill times. There were no prefix hits. Decode divides the sum of completion tokens minus one per reply by total server decode time. This gives 36 timed tokens in the pilot and 87 in the full test. Such short replies are sensitive to verification rounds.
- TC identifies an alternative BF16 Tensor Core attention path. P6 V1 TC 8k used tracing and profiling. P6 control repeated V3. Warm runs kept the engine loaded. P23 introduced the MiaAI Lab EXL3 checkpoint.
- P15, P19 and P21 have [isolated kernel measurements](../../CHANGELOG.md) only. Their kernel times cannot supply an end-to-end rate. The chart keeps P16 TC separate from the main FP32 attention series.

## Greedy decode and HTTP

[Greedy trials](greedy.csv) cover P5.2, P22, P23 and P24. Each task ran twice with 128 generated tokens. The four-task rate divides 1,016 timed tokens by total server decode time. The task columns use 254 timed tokens each. The two long-context comparisons for P23 and P24 remain in [decode.csv](../decode.csv).

[HTTP runs](http.csv) start from a new P24 control with two slots. P25 labels follow the recorded experiments in run order. D3 combines the interleaving and speculative experiments. Turbo, v3 and All5 are intermediate configurations. A version label represents a run configuration and does not guarantee a single-variable change.

- Prefill bars show a single uncached request of about 12k input tokens. Additional columns show another single request around 25k and four clients sharing about 50k total input tokens. Prompt tags changed the lengths slightly. Turbo failed the retrieval check at 25k. V3 failed at 12k. V5 warm was prefill-only.
- The GPU column divides 12,288 by the median duration in seconds of a full block on rank 0. For 7d these are three calibration passes without per-layer tracing. The earlier durations come from HTTP runs. Dashes denote missing measurements.
- Decode uses one 128-token reply per task. The rate for each task divides 127 by elapsed seconds from first to last content fragment. Four equal token counts make the combined rate the harmonic mean of the four rates. The [post-fix test](../p25/pairs.json) used fully cached inputs and server timing. It is shown separately.
- [Wave 8](../../docs/WAVE8.md) timed prefill only. Each pass uses the slower rank. It provides no additional decode point.

Run `python3 -B tools/check.py` from the repository root to verify the figures against these files. The [generator](../../tools/history.py) cross-checks overlapping records with the original published P24 and P25 data. Early summary rates cannot be recomputed from per-token logs in this archive.
