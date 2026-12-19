# Mistral 5 Flash · NemoChonk 422B A24B on two DGX Sparks

**P24** is a TensorFold Zig/CUDA engine for [Mia's 3.0 bpw EXL3 quantization](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/tree/049e2ade35e2faf982ccf68a7064fb4fa31823e9). It runs one tensor-parallel model across two GB10 GPUs. Two independent 262,144-token slots retain conversation state across interleaved requests. Each limit includes generated tokens.

[Start the technical review](REVIEW.md) · [Results and methodology](RESULTS.md) · [Guide en français](GUIDE.fr.md) · [CUDA kernels](p24/src/kernels/cuda/) · [Zig engine](p24/src/src/families/mistral5/)

### What can be reproduced

| Path | Inputs | Validation |
|---|---|---|
| Offline review | Python 3.10+ | Recalculates 49 benchmark waves, a separate cold C4 run and four quality comparisons |
| Public model | Mia's 36 public shards, tokenizer and configuration | Default launcher passes `--no-mtp`. CPU tests, compilation and both manifest geometry checks passed. GPU serving with this exact wrapper remains untested. |
| Measured P24 configuration | Same main weights plus local auxiliary MTP tensors and masks | Historical two-GB10 run. Those auxiliary weights are separate from Mia's checkpoint and are not distributed here. |

**The main result for review** is that two concurrent requests helped sampling but hurt greedy throughput. Sampling went from 21.62 to 33.69 aggregate output tok/s. Greedy went from 41.17 to 34.22. The scheduler only speculates at batch size one. See [the counters and proposed experiments](REVIEW.md) before comparing the public mode to these measurements.

## Review without GPUs

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/replay.py
```

This checks the supplied measurements entirely offline. To run the server, scheduler and prefix-cache unit tests, set `ZIG` to an executable Zig 0.17.0 or put it on PATH and run `bash dual24/rebuild.sh test`. With a copy of the Mia tokenizer, `bash tools/prefix-test.sh /path/to/checkpoint` adds a 91K-token tool-return test using the real Tekken formatter and simulated GPU state copies.

## Bring up two GB10 hosts

The measured pair was two ASUS Ascent GX10 machines with 121 GiB usable unified RAM each. Use two idle Linux AArch64 GB10 hosts, a direct RoCE link with IPv4 connectivity, a compatible NVIDIA driver, CUDA 13 with cuBLASLt, NCCL 2, libibverbs and matching runtime libraries. The build used Zig 0.17.0, GCC 13, Linux headers and NVCC 13.0.88 targeting `sm_121a`. Install the Hugging Face CLI `hf` on hosts that download weights. Have at least 160 GiB of free disk per node for the complete public checkpoint, plus build and download space.

Use an isolated, trusted interconnect. Rank 0 listens on TCP 29500 for rank 1 on all interfaces. Restrict peer traffic to the two machines. The HTTP server has no authentication and the public build binds it to loopback. Keep the two hosts on the same revision and make sure no other model is using their unified memory.

### 1. Build on one host

```bash
bash dual24/rebuild.sh
```

The first line prints a fresh directory named `replay-p24.XXXXXXXX`. Set `BUILD_DIR` in the head's local settings to that absolute path. Copy the following files from it into a dedicated build directory on the other host. Both sides compare CUDA module hashes at startup, so use **the same cubin**.

```bash
# Replace these paths and SSH target with your own.
export OUT=/absolute/path/to/replay-p24.XXXXXXXX
ssh user@worker 'mkdir -p ~/p24-build'
scp "$OUT"/{mistral5-server-tp2,mistral5-server-tp2.dual,AllOpt.cubin,check-manifest} user@worker:p24-build/
```

The build also produces the original read-only FUSE client for code review. The public launcher needs no FUSE mount. It expects a complete local copy or an already mounted read-only model directory on each host. The original installation split the 36 physical files across its SSDs and read missing files through a private mount. File placement is independent of expert ownership.

### 2. Configure and prepare each rank

Clone this repository on the worker too. In each checkout run the commands below. Each host has its own ignored `local.env`, a trusted Bash file. Set `RANK` to 0 or 1, use rank 0's fabric IPv4 address for `HEAD_IP` on **both** hosts, and check the NIC, HCA names, GID index and absolute build and model paths. Set `BUILD_DIR="$HOME/p24-build"` on the worker if you used the copy command above. Leave `MTP_DIR` unset for a public installation.

```bash
cp local.env.example local.env
${EDITOR:-nano} local.env
./serve.sh download
./serve.sh check
```

The download command pins [revision 049e2ade](tools/checkpoint.json) and checks the SHA-256 of every requested file. For an existing checkpoint, use `python3 tools/prepare.py /path/to/checkpoint 0 --full` with the correct rank instead of downloading again. The check command regenerates the rank manifest, verifies the metadata and file sizes, then runs the engine's own CPU expert-header and DSA checks. It does not allocate GPU memory.

### 3. Start rank 0 and then rank 1 in separate terminals

```bash
./serve.sh
```

Both processes stay in the foreground. Start them close together and wait for rank 0 to report readiness. Stop both after draining clients. The launcher sets the fifth positional argument to two and enables `TF_M5_INTERLEAVE=1`. The two settings must agree on both hosts. Check the [launcher](serve.sh) for all network and kernel options.

### 4. Check the API on the head

```bash
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsSN http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dgx-spark","messages":[{"role":"user","content":"Reply OK."}],"temperature":0,"enable_thinking":false,"max_tokens":12,"stream":true}'
```

Use OpenAI Chat Completions with base URL `http://127.0.0.1:8888/v1`. Both `dgx-spark` and `NemoChonk-Flash-422B-A24B-Preview` work. Tools and streaming are supported. Reasoning defaults to on. Disable it with top-level `enable_thinking=false` or `reasoning_effort="none"`. There is no Responses endpoint. For remote use, forward the port from a client with `ssh -N -L 8888:127.0.0.1:8888 user@head`.

## Run the synthetic tests

Use an idle pair. Check the model name in health first, especially if another engine also uses the alias. These tests replace resident prefixes.

```bash
python3 -B bench/verify.py
mkdir -p runs
out=$(mktemp -d "$PWD/runs/bench.XXXXXXXX")
cd "$out"
python3 -Bu ../../bench/run.py raw.jsonl
python3 -B ../../bench/summary.py raw.jsonl
python3 -B ../../bench/cold4.py
```

The first test exercises two independent histories, streaming, tool returns and branch edits. The benchmark runs the same four tasks sequentially, two at a time, then four clients contending for two slots, rotating order across trials. Use the same settings on both sides of any comparison. A new run without MTP provides a separate baseline.

## Provenance

The engine builds on [TensorFold](https://github.com/ashhart/TensorFold) and [David Kinnes' Mistral 5 work](https://github.com/davidkinnes/TensorFold/tree/152b6032a873569beff4ec23c98a9cece6e025c4). Thanks to [MiaAI Lab](https://huggingface.co/Mia-AiLab) for the quantization. This independent source snapshot includes modifications to the kernels, loader, scheduler, HTTP server and build tooling. The patches under [review/](review/) are already integrated and are included for inspection only.

See [LICENSE](LICENSE), [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md). Model weights and the tokenizer remain subject to the model repository's own terms. No model files, private cluster configuration, chat logs or compiled binaries are included.
