# Mistral 5 Flash 1.1 · Measurements

[English](../../README.md) · [Français](../../GUIDE.fr.md) · [Build guide](../../recipe/README.md)

Run `python3 -B results/v1.1/check.py` from the repository root to verify the exported observations and recompute the tables without a GPU. The files contain synthetic measurements. No conversation snapshots or model tensors are distributed.

## Image reuse

The same two-host text engine stayed loaded. We restarted the gateway between the [original file cache](original.jsonl) and the [pixel cache](cached.jsonl). Each run used the same requests, sizes and order. The [probe](../../recipe/vision/probe.py) draws a word, sends a new PNG, repeats its exact bytes, changes only metadata four times, sends a lossless WebP, then changes one pixel. Time to first content is measured at the HTTP client. The table reports the median of the five re-encoded requests per width.

| Width | Original | 1.1 |
|---:|---:|---:|
| 336 px | 421.5 ms | 5.2 ms |
| 672 px | 555.7 ms | 7.0 ms |
| 896 px | 763.4 ms | 9.1 ms |

The 24 sequential BF16 projection hashes matched across runs. Changing one visible pixel produced a new projection. The three exact-byte repeats already benefited from the original cache, with median times of 4.8 and 5.1 ms respectively. The new path checks the grid and SHA-256 of normalized RGB input, then reuses the same image ID. Timings include prompt-prefix reuse. New images still require encoding.

Four clients then submitted different PNG encodings of one 784 px image concurrently. The slowest request completed in 2.881 s with four encodes and 0.978 s with one. The [vision suite](vision.jsonl) passed 15 basic and eight panel questions. These are synthetic checks.

## Input speed

Two ASUS Ascent GX10 systems, one GB10 per host, tensor parallelism across RoCEv2, four fixed sessions and Pixtral active. The engine used 12,256-token prefill chunks and 5 GiB of projection cache per device. The client asked for a six-digit value in an archive and received two output tokens. Rates count input tokens divided by seconds from HTTP submission to first content. Replays are checked separately and excluded from cold medians.

| Input | [Private engine](prefill.jsonl) | [Published endpoint](endpoint.jsonl) | Runs |
|---:|---:|---:|---:|
| 2,048 | 1,765.76 | 2,022.92 | 8 / 1 |
| 81,920 | 2,505.98 | 2,516.62 | 8 / 1 |
| 131,072 | 2,423.46 | 2,447.78 | 8 / 1 |
| 262,144 | 2,245.72 | 2,089.58 | 2 / 2 |

The private series used two independent starts, fresh synthetic sessions and a 2 GiB snapshot quota per rank. Each endpoint request matches one private request by hash. Endpoint measurements ran on the head through the published listener after existing sessions returned with an 8 GiB quota per rank. The rows below 256K compare different sample counts. At 256K the same two prompts were **6.95% slower** in the endpoint series. A [third independent prompt](additional.jsonl) reached 2,058.1 tok/s. The observed difference occurred almost entirely within the engine timer. The cause remains unresolved. The protocol does not isolate a gateway effect.

The [startup checks](startup.jsonl) used different prompts before opening the endpoint. The [81,920-token restore](restore.jsonl) reached first content in 447 ms. Both ranks logged a disk restore. This observation is separate from cold prefill and in-memory replay.

## Output speed

The [single-stream test](decode.jsonl) warmed each short prompt, then used temperature zero with thinking off and an output limit of 512. The median of two runs was 41.2 tok/s for Python, 43.6 for prose and 60.0 for JSON. All matched by output hash. Input and output rates measure different work.

[Paired edits](edits.jsonl) supplied the original text in the message in both conditions. Only the optional `prediction` field changed. The [example](../../recipe/edit.py) demonstrates a Python edit. Each task had eight pairs, alternating which condition went first. Four prompts per condition were cold, four fully reused. Generation speed is the median of the per-request rates after first content.

| Task | Without draft | With draft | Gain | Matching outputs |
|---|---:|---:|---:|---:|
| Python | 147.71 tok/s | 165.06 tok/s | +11.75% | 8/8 |
| JSON | 117.32 tok/s | 147.62 tok/s | +25.83% | 8/8 |

The tasks use greedy decoding without tools or thinking. They change one multiplier in Python or one value in JSON. Validation compares Python syntax trees or parsed JSON in addition to response hashes. The Python cases cover four distinct edits twice. Results apply to small edits where most text stays unchanged.
