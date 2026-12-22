# Pixtral and concurrent sessions on two GB10s

The experimental integration builds on [@palmsnipe](https://github.com/palmsnipe)'s [NemoChonk Flash 422B deployment](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242). Thank you, @palmsnipe, for extending this project's Q45 recipe and publishing the code, validation fixtures and measurements.

## Contributions from @palmsnipe

| Component | Source and attribution |
|---|---|
| Split Pixtral encoder, BF16 weight packing, embedding injection, image-aware prompt handling, gateway and tests | [Vision implementation](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242/vision) |
| Four fixed 1M sessions on two GPUs and the local draft shortlist | [Sharded Q45 recipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/148366a35ff62bedf7f9d43f4a329c746b5fc242/q45/README.md) |
| Eight fixed sessions, shared speculative verification, sampled graph capture, grouped draft heads and optimized sampling | [Q45 patches and checks](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242/q45) |
| OCR, chart, long-context and concurrency measurements | [Upstream benchmarks](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242/benchmarks) |

Copyright 2026 palmsnipe and contributors. See [NOTICE](NOTICE.palmsnipe) and the [Apache 2.0 license](../../LICENSE). Original Q45 text inference and KV ownership are from [Alexbob0 v1.0](https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark/tree/v1.0) and its credited TensorFold contributors.

## Scope of the local experiment

The four-stream experiment pairs the upstream vision path with two local text snapshot banks per rank, a joint checkpoint acknowledgement and readback before shutdown. Each rank stores its own six attention pools and its replicated MTP pool. Image-bearing prompts are excluded from persistent text snapshots. The local MTP weights differ from the upstream native draft configuration.

The eight-stream experiment keeps a separate volatile runtime. It uses two drafts per stream at full width to fit the 24-row verification budget. The vision gateway accepts inline PNG, JPEG and WebP data. Image encoding is serialized across the two GPUs.

This branch records provenance for the experiments. The v1.0 launcher still serves the four-slot text configuration. For the original installation instructions see [@palmsnipe's pinned vision guide](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/148366a35ff62bedf7f9d43f4a329c746b5fc242/vision/README.md).
