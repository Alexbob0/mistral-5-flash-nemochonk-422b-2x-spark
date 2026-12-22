# Mistral 5 Flash 1.1 · Setup

[Overview](../README.md) · [Français](../GUIDE.fr.md) · [Measurement protocol](../results/v1.1/README.md)

Use two Linux AArch64 GB10 hosts with CUDA 13, cuBLAS, Zig 0.17.0, libibverbs, NCCL 2, the same checkout path on both hosts and a direct RoCEv2 link. The head needs Python 3, Pillow with WebP and JPEG, DejaVu Sans and noninteractive SSH to the worker. Follow the [network and toolchain instructions](../docs/INSTALL.md). Leave at least 115 GiB available per host at engine startup. Use a dedicated account or service namespace for each rank. Both API listeners bind to loopback.

**Check draft weights before downloading.** Reproducing the measured setup requires an external MTP pack with the DSA indexer, shortlist and masks in the [rank 0](../tools/mtp-rank0.json) and [rank 1](../tools/mtp-rank1.json) layouts. [Draft pack requirements](../REVIEW.md#mtp-boundary-and-reproduction). The public EXL3 checkpoint alone is sufficient for the [older text-only setup](../docs/INSTALL.md).

## 1. Build on the head

Run from the root of a clean checkout. Set `ZIG` to the executable if needed. The script runs CPU tests and compiles the service and the two GPU components, without starting inference. Set `FLASH_TEST_MODEL` to a directory containing the matching `tekken.json` for tokenizer-dependent checks.

```bash
python3 -B results/v1.1/check.py
python3 -B recipe/vision/unit.py
bash recipe/rebuild.sh
```

Set `OUT` to the directory printed by the build. Replace `worker` with the second host’s SSH alias. Both hosts must use the same built files. These commands assume fresh destinations and a checkout path without spaces.

```bash
OUT=/absolute/path/to/replay-flash.XXXXXXXX
install -d -m 700 recipe/runtime/vision-cache
install -m 755 "$OUT"/{mistral5-server-tp2.dual,check-manifest,pixtral} recipe/runtime/
install -m 644 "$OUT/AllOpt.cubin" recipe/runtime/
ssh worker "cd '$PWD' && install -d -m 700 recipe/runtime"
scp recipe/runtime/{mistral5-server-tp2.dual,check-manifest,pixtral,AllOpt.cubin} worker:"$PWD/recipe/runtime/"
```

## 2. Prepare each rank

Copy [local.env.example](../local.env.example) to `local.env`. Set `RANK=0` on the head and `RANK=1` on the worker. Configure the head address, network interfaces and local model directory on each host. Append these variables. Give each new model and build its own fresh manifest and session directories. The build identifier is fixed in the snapshot and will not track local weight replacements.

```bash
MTP_DIR="$HOME/models/mtp-rank$RANK"
TTGAI_DIR="$HOME/models/ttgai"
FLASH_BUILD="$PWD/recipe/runtime"
FLASH_DIR="$PWD/manifests/flash-1.1-rank$RANK"
FLASH_SESSIONS="$HOME/.cache/flash-1.1"  # optional, 8 GiB per rank
```

Use the [pinned EXL3 set](../tools/checkpoint.json) and three [TTGAI expert files](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300/tree/ad015955e04c32b54ed38f74f515667fb73bdd0e). Obtain weights separately under their respective terms. Allow disk space for the full checkpoint, the additional 5.24 GB of expert files, the draft pack, vision weights, sessions and build cache. Skip the downloads if the pinned files are present.

```bash
source ./local.env
python3 -B tools/prepare.py "$MODEL_DIR" "$RANK" --download --full
hf download TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300 \
  moe-L05.safetensors moe-L12.safetensors moe-L16.safetensors \
  --revision ad015955e04c32b54ed38f74f515667fb73bdd0e --local-dir "$TTGAI_DIR"
bash recipe/run.sh prepare
bash recipe/run.sh check
```

The [manifest builder](prepare.py) retains 33 EXL3 expert layers and substitutes narrowed MXFP4 experts on layers 5, 12 and 16. The checker must report a compatible MTP layout on both ranks.

## 3. Prepare Pixtral once on the head

Use shard 13 of the [original checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/bc99044e7a0f40f04f349437a65aa4d4677124fc). The [packer](vision/pack.py) checks the source SHA-256, shapes and BF16 data types. The two workers run 15 blocks each. Keep the two halves on their respective hosts.

```bash
(
  cd recipe
  python3 -B vision/pack.py /absolute/path/to/consolidated-00013-of-00013.safetensors
  sha256sum -c runtime/pixtral0.sha256
  scp runtime/pixtral1.{bin,sha256} worker:"$PWD/runtime/"
  ssh worker "cd '$PWD' && sha256sum -c runtime/pixtral1.sha256"
)
```

## 4. Start and check

Run `bash recipe/run.sh` in the foreground on the head and immediately afterwards on the worker. Wait for `http://127.0.0.1:8080/health` to return `status=ok` with warming off. Only the gateway should handle client requests. In a separate terminal on the head start the gateway from the checkout root.

```bash
(cd recipe && python3 -Bu vision/gateway.py 127.0.0.1 18889 worker 4)
```

The gateway and the head rank share `recipe/runtime/vision-cache`. Keep its counter across gateway restarts. Stop the serving processes before replacing any weight or runtime file. From a third terminal on the head, run the image cache probe first on a fresh instance, with no other clients.

```bash
curl -fsS http://127.0.0.1:18889/vision/status
python3 -B recipe/vision/probe.py
python3 -B recipe/vision/check_api.py http://127.0.0.1:18889 524288 2097152
python3 -B recipe/vision/test.py . http://127.0.0.1:18889 accuracy
python3 -B recipe/vision/test.py . http://127.0.0.1:18889 panel
python3 -B recipe/edit.py
```

Use model `dgx-spark` at `http://127.0.0.1:18889/v1/chat/completions`. Send inline PNG, JPEG or WebP data in an `image_url` part. The gateway also accepts ordinary text requests. A deployment can place its own authenticated frontend in front of this loopback service.

## 5. Preserve sessions

The engine can write eligible text prefixes of 16,384 through 147,456 tokens asynchronously. Each rank stores its own half. Keep the two directories together and private. Treat them as conversation data. Image prompts are excluded. For a planned stop, drain incoming traffic, stop the gateway and check both request counts at `/health` on the engine. With both counts at zero run `bash recipe/checkpoint.sh` on the head in the same service namespace. Stop both ranks only after success. If shutdown is cancelled, use `bash recipe/checkpoint.sh resume` before reopening the gateway.

## Provenance

The [split encoder, weight packer and image protocol](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242/vision) come from [@palmsnipe](https://github.com/palmsnipe). See [their notice](NOTICE.palmsnipe), [TensorFold notice](NOTICE), [license](../LICENSE) and [third-party credits](../THIRD_PARTY_NOTICES.md). This portable layout adapts the paths, launcher and SSH invocation. It was compiled and checked offline. Measurements were collected on the running two-host installation before packaging. The portable launcher has not been through a fresh two-host deployment.
