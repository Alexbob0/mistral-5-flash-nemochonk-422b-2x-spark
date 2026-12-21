# Q46 · Compact MXFP4 experts on CPU and GPU

[GPU measurements](GPU.md) · [Raw CUDA timings](gpu-data/) · [CPU results](#cpu-results)

**Experimental.** The Q45 service still runs its original 33 EXL3 and three fixed-width MXFP4 expert layers. This experiment targets the [native MXFP4 checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview). It does not edit the checkpoint, the router or the deployed kernels.

## Why preserve the original scale?

A routed expert has 7,168 channels. A W2 column contributes zero for finite activations if all 1,536 E2M1 coefficients have zero magnitude, including negative zero. Drop that column and its matching W1 row. Keep the original order and a bitmap of 896 bytes per expert. The W2 scale index for a surviving column is its **original** index divided by 32, rounded down.

The [local mask counts](masks.csv) give 22,145,703 such channels out of 132,120,576 in 36 backbone layers (16.76%). None of the 4,128,768 original groups of 32 is entirely empty. MTP has a further 2,989 zero columns. Simple tile removal would save nothing.

[TTGAI](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) uses an energy score and one width per layer. For each expert, count the live columns above that width. The sum is a lower bound on omitted nonzero W2 columns. Quality impact depends on the activations.

| Q45 layer | Width | Experts above width | Minimum nonzero columns omitted |
|---|---:|---:|---:|
| 5 | 2,560 | 221 | 121,545 |
| 12 | 1,920 | 81 | 50,629 |
| 16 | 1,792 | 94 | 3,832 |
| Total | | 396 | 176,006 |

## CPU results

[Adaptive encoding](scales.c) stores 64 exponents per block. A four-byte header encodes the minimum, offset and bit width. Each block needs 0, 1, 2, 3 or 4 bit planes, or 64 raw bytes. The fixed control uses 2 bits or raw bytes, following the principle in [ZeroPruned](https://huggingface.co/pastashrimps/NemoChonk-Flash-422B-A24B-Uncensored-MLX-ZeroPruned-MXFP4-BF16-Vision-MTP). Every scale byte was decoded and compared. The test also rejects truncated blocks.

| Alignment | Raw scales | Fixed | Adaptive | Layer 12 payload change vs Q45, ranks 0 / 1 |
|---|---:|---:|---:|---:|
| [128](scale-sizes.csv) | 1,169,719,296 B | 406,710,816 B | 294,863,456 B | +1.03 / −15.39 MiB |
| [32](scale-sizes32.csv) | 1,165,662,720 B | 405,443,136 B | 294,609,920 B | −19.03 / −36.53 MiB |

The scale sample covers 2,116 experts available locally across L9, L12, L14, L16 and MTP. The 27.5% drop from fixed to adaptive at alignment 128 concerns **scales only**. The right column is a separate estimate for L12 only. For each expert, count 1,536 bytes per aligned channel for the two packed matrices, plus 896 bitmap bytes and actual encoded scales. Subtract 1,632 × 1,920 bytes for the Q45 layer 12 payload. Both ranks own 256 experts before rebalancing. Offsets, runtime buffers and GPU decoding costs are excluded.

[Reference calculation](expert.c) compares the full and compact paths for one deterministic vector shared by the 512 L12 experts. We checked all surviving codes, the original scale associations, the clamped squared-ReLU intermediate and all 786,432 final FP32 values per alignment. Both [128](l12.csv) and [32](l12-32.csv) passed. This checks finite CPU arithmetic with the same reduction order. It does not measure end-to-end logits, GPU speed or results under a different rounding order.

## Reproduce

From this directory, use Python 3.10+ and a C compiler on Linux. Use trusted native consolidated shards. The mask generator creates a new file. The numerical test needs a complete L12 on disk.

```bash
python3 -B probe.py
python3 -B make_masks.py "$SHARDS" masks.safetensors
python3 -B probe.py "$SHARDS" masks.safetensors --align 32 > local-scales.csv
python3 -B compare.py "$SHARDS" masks.safetensors --align 32 > local-layer12.csv
```

Repeat with `--align 128` for the other layout. The number of rows in the scale sample follows shard availability. The [offline checks](../../tools/q45.py) validate the published rows without requiring model files.

## Public scan and next steps

The [repository inventory](repos.csv) covers 99 related public Hugging Face repositories and 96 available cards on 21 December 2026. We combined searches for NemoChonk, 422B-A24B, mistral-5-flash and the two base-model relations. The list includes the source, small tests and modified models. The scan reviewed metadata and selected manifests, without downloading every checkpoint.

Eight repositories describe a variant that removes exact W2 zeros. [Modcall](https://huggingface.co/Modcall/NemoChonk-Flash-422B-A24B-Preview-FITQ-t3/blob/main/fitq_t3/manifest.json) and its [sibling](https://huggingface.co/Modcall/NemoChonk-Flash-422B-A24B-Preview-abliterated-FITQ-t3) compact before 3-bit encoding. The first manifest matched 18,944 live counts and 128-aligned widths, including MTP. [MrKingLollipop](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2-Compact/blob/main/compaction_report.json) matched all 37 layer totals. The [BF16](https://huggingface.co/pastashrimps/NemoChonk-Flash-422B-A24B-Uncensored-MLX-ZeroPruned-MXFP4-BF16-Vision-MTP), [8-bit](https://huggingface.co/pastashrimps/NemoChonk-Flash-422B-A24B-Uncensored-MLX-ZeroPruned-MXFP4-8bit-Vision-MTP) and [oQ4e](https://huggingface.co/pastashrimps/NemoChonk-Flash-422B-A24B-Uncensored-MLX-ZeroPruned-oQ4e-Vision-MTP) ZeroPruned releases use a modified MLX base. [botdevhq](https://huggingface.co/botdevhq/Mistral-5-Flash-422B-MLX-256GB) redistributes precision. [infosave](https://huggingface.co/infosave/NemoChonk-Flash-422B-A24B-Preview-cmf) offers compact CMF variants. Subsequent requantization can change live weights.

A nine-layer layout for L5, 12, 16, 19, 21, 23, 26, 28 and 30 with 128 alignment and uncompressed scales projects savings of 2.70 / 2.73 GiB per rank over Q45. The single-layer GPU comparison leaves the full model, throughput and longer-context quality tests open. Extending to nine layers requires additional native shards. The projection is excluded from production benchmarks.
