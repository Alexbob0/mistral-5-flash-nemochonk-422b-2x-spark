# Pixtral in 1.1

Thank you [@palmsnipe](https://github.com/palmsnipe) for extending this project and sharing the implementation, tests and measurements. The [1.1 recipe](../../recipe/README.md) uses the split Pixtral path and four fixed sessions.

| Contribution from @palmsnipe | Original work |
|---|---|
| Split Pixtral, BF16 packing, embedding injection, image-aware prompts, gateway and tests | [Vision sources](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242/vision) |
| Sharded serving and draft shortlist | [Serving recipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/blob/148366a35ff62bedf7f9d43f4a329c746b5fc242/q45/README.md) |
| Additional eight-stream verification and sampling experiments | [Upstream patches](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242/q45) |

The gateway in 1.1 groups files by normalized pixels and grid, protects in-flight entries and keeps bounded aliases for repeated input bytes. Text snapshots use paired checkpoint acknowledgements. Image prompts are excluded from disk snapshots. The local draft pack differs from the original native draft setup. All [1.1 measurements](../../results/v1.1/README.md) were collected on Alexbob0’s two GB10 hosts.

Copyright 2026 palmsnipe and contributors. [Original notice](NOTICE.palmsnipe) · [License](../../LICENSE)
