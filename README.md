# Mistral 5 Flash 422B on two DGX Sparks

**Recipe 1.1** · [Français](GUIDE.fr.md) · [Setup](recipe/README.md) · [Results and raw data](results/v1.1/README.md) · [Three-page PDF](docs/Flash-1.1-EN.pdf)

Run [Mistral’s NemoChonk Flash 422B A24B Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) with text and images on two NVIDIA GB10 systems. We tested on two ASUS Ascent GX10s connected over RoCEv2. Both devices work on each request. The OpenAI-compatible Chat Completions API supports **four concurrent sessions of 524,288 tokens each**. Input and output share each session’s budget, with a ceiling of 262,144 output tokens.

**Thanks to [@palmsnipe](https://github.com/palmsnipe)** for the [split Pixtral encoder, image injection, gateway and sharded serving work](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242). The 1.1 gateway adds reuse across files with identical model input pixels. [Attribution and integration notes](experiments/pixtral/README.md)

![A previously processed 896 px screenshot took 763.4 ms before and 9.1 ms with pixel caching to return first content after lossless re-encoding.](docs/Flash-1.1-EN.png)

## What changes in 1.1

* **Screenshots.** Agents often send the same screen in a new file. The gateway checks the grid and normalized RGB bytes before reusing a projection. The same question on a previously seen 896 px image took **9.1 ms** to first content on the median repeat, including prefix reuse. A new picture still goes through Pixtral.
* **Long sessions.** The two devices split the attention cache. With persistence configured, each host stores its part of eligible text sessions on local NVMe. Restoring one 81,920-token prompt took **447 ms** to first content, confirmed in both device logs. Image-bearing prompts stay out of persistent snapshots.
* **File edits.** Clients already using greedy decoding can send the original file in the optional [prediction field](recipe/edit.py). Median generation speed rose **11.8% for Python** and **25.8% for JSON** across eight paired edits each. All 16 pairs returned identical text. These figures apply to targeted edits.

## Performance

Cold input tokens per second, measured from submission to first content with the model loaded and zero cached prompt tokens. The endpoint column uses the published service from the head host. Each pair of counts shows private runs followed by endpoint runs.

| Prompt tokens | Private engine | Endpoint | Runs |
|---:|---:|---:|---:|
| 2,048 | 1,766 | 2,023 | 8 / 1 |
| 81,920 | 2,506 | 2,517 | 8 / 1 |
| 131,072 | 2,423 | 2,448 | 8 / 1 |
| 262,144 | 2,246 | 2,090 | 2 / 2 |

**At 256K the endpoint median was 7% lower** on the same two prompts. The cause remains open. The other rows compare sets of different sizes. With one warm stream, greedy generation measured 41.2 tok/s for Python, 43.6 for prose and 60.0 for JSON. [Workloads, checks and limitations](results/v1.1/README.md)

## Quick start

The [setup guide](recipe/README.md) covers two Linux AArch64 GB10 hosts, CUDA 13, Zig 0.17.0, model preparation and startup. **A compatible external rank-specific MTP pack is required** to reproduce this configuration. No model weights, tokenizer, draft pack, images from users or compiled binaries are distributed. A [text-only alternative](docs/INSTALL.md) works with the public checkpoint alone.

```bash
git clone --branch v1.1 https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B results/v1.1/check.py
python3 -B recipe/vision/unit.py  # needs Pillow
bash recipe/rebuild.sh            # requires the build toolchain
```

## Credits and source

The [Zig engine](recipe/src/src/families/mistral5/) and [CUDA kernels](recipe/src/kernels/cuda/) build on [TensorFold](https://github.com/ashhart/TensorFold), [David Kinnes](https://github.com/davidkinnes/TensorFold/tree/152b6032a873569beff4ec23c98a9cece6e025c4), [awlx](https://github.com/awlx/dsv41-single-spark/tree/d7bbcc18afa3dd9082d70ff7fa7d9ae72a973fb2) and [@palmsnipe](https://github.com/palmsnipe). The model uses [MiaAI Lab EXL3 3.0 bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) on 33 expert layers and [TTGAI MXFP4](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) on layers 5, 12 and 16. The vision comparison keeps model weights and quantization fixed. The checks cover specific workloads and do not establish equivalence to the original unquantized model.

[Earlier recipe and decode history](README-v1.0.md) · [Changelog](CHANGELOG.md) · [License](LICENSE) · [Notice](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
