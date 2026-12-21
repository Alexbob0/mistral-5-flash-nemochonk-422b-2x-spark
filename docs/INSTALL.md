# Installation on two GB10 hosts

[Performance](../README.md) · [Version history](../CHANGELOG.md) · [Measurement protocol](../RESULTS.md)

**Checkpoint by [MiaAI Lab](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw)**. The default launcher reads the original files and disables MTP. The auxiliary tensors in the historical measurements are separate. See [MTP requirements](../REVIEW.md#mtp-boundary-and-reproduction) for the optional configuration.

The measured pair was two ASUS Ascent GX10 machines with 121 GiB usable unified RAM each. Use two idle Linux AArch64 GB10 hosts, a direct RoCE link with IPv4 connectivity, a compatible NVIDIA driver, CUDA 13 with cuBLASLt, NCCL 2, libibverbs and matching runtime libraries. The build used Zig 0.17.0, GCC 13, Linux headers and NVCC 13.0.88 targeting `sm_121a`. Install the Hugging Face CLI `hf` on hosts that download weights. Have at least 160 GiB of free disk per node for the complete public checkpoint, plus build and download space.

Use an isolated, trusted interconnect. Rank 0 listens on TCP 29500 for rank 1 on all interfaces. Restrict peer traffic to the two machines. The HTTP server has no authentication and the public build binds it to loopback. Keep the two hosts on the same revision and make sure no other model is using their unified memory.

## Choose the build

| Version | Build command | Output directory |
|---|---|---|
| [Q45 shared pool](../q45/README.md) with TTGAI layers and required external MTP pack | `bash q45/rebuild.sh` | `replay-q45.XXXXXXXX` |
| [Q26 four slots](../q26/README.md) with required external MTP pack | `bash q26/rebuild.sh` | `replay-q26.XXXXXXXX` |
| P25 7d with the seed fix | `bash p25/rebuild.sh` | `replay-p25.XXXXXXXX` |
| P24 for historical runs | `bash dual24/rebuild.sh` | `replay-p24.XXXXXXXX` |

The commands below use P25. For the hybrid Q45 build use the [separate setup and launcher](../q45/README.md). For Q26, use the [four-slot setup](../q26/README.md) including MTP_DIR on both hosts. The optional draft cap defaults to off. [Wave 8](WAVE8.md) is a measured experiment with no public build target. For a CPU-only check of the charts and measurements, run `python3 -B tools/check.py` from the checkout.

## 1. Build on one host

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
```

```bash
bash p25/rebuild.sh
```

The first line prints a fresh directory named `replay-p25.XXXXXXXX`. Set `BUILD_DIR` in the head's local settings to that absolute path. Copy the following files from it into a dedicated build directory on the other host. Both sides compare CUDA module hashes at startup, so use **the same cubin**.

```bash
# Replace these paths and SSH target with your own.
export OUT=/absolute/path/to/replay-p25.XXXXXXXX
ssh user@worker 'mkdir -p ~/p25-build'
scp "$OUT"/{mistral5-server-tp2,mistral5-server-tp2.dual,AllOpt.cubin,check-manifest} user@worker:p25-build/
```

For P24, run `bash dual24/rebuild.sh` and use its separate `replay-p24.XXXXXXXX` output directory. Set `BUILD_DIR` on both hosts to the matching build. Keep each version's launcher with its executable and cubin. Mixed ranks cannot communicate. The [P25 launcher](../p25/launcher) applies P25 kernel settings after the common environment in `serve.sh`.

Only the P24 build also produces the original read-only FUSE client for code review. The public launcher needs no FUSE mount. It expects a complete local copy or an already mounted read-only model directory on each host. The original installation split the 36 physical files across its SSDs and read missing files through a private mount. File placement is independent of expert ownership.

## 2. Configure and prepare each rank

Clone this repository on the worker too. In each checkout run the commands below. Each host has its own ignored `local.env`, a trusted Bash file. Set `RANK` to 0 or 1, use rank 0's fabric IPv4 address for `HEAD_IP` on **both** hosts, and check the NIC, HCA names, GID index and absolute build and model paths. Set `BUILD_DIR="$HOME/p25-build"` on the worker if you used the copy command above. Leave `MTP_DIR` unset for a public installation.

```bash
cp local.env.example local.env
${EDITOR:-nano} local.env
./serve.sh download
./serve.sh check
```

The download command pins [revision 049e2ade](../tools/checkpoint.json) and checks the SHA-256 of every requested file. For an existing checkpoint, use `python3 tools/prepare.py /path/to/checkpoint 0 --full` with the correct rank instead of downloading again. The check command regenerates the rank manifest, verifies the metadata and file sizes, then runs the engine's own CPU expert-header and DSA checks. It does not allocate GPU memory.

## 3. Start rank 0 and then rank 1 in separate terminals

```bash
./serve.sh
```

Both processes stay in the foreground. Start them close together and wait for rank 0 to report readiness. Stop both after draining clients. The launcher sets the fifth positional argument to two and enables `TF_M5_INTERLEAVE=1`. The two settings must agree on both hosts. Check the [launcher](../serve.sh) for all network and kernel options.

## 4. Check the API on the head

```bash
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsSN http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dgx-spark","messages":[{"role":"user","content":"Reply OK."}],"temperature":0,"enable_thinking":false,"max_tokens":12,"stream":true}'
```

Use OpenAI Chat Completions with base URL `http://127.0.0.1:8888/v1`. Both `dgx-spark` and `NemoChonk-Flash-422B-A24B-Preview` work. Tools and streaming are supported. Reasoning defaults to on. Disable it with top-level `enable_thinking=false` or `reasoning_effort="none"`. There is no Responses endpoint. For remote use, forward the port from a client with `ssh -N -L 8888:127.0.0.1:8888 user@head`.

## Check the P25 request options

The following request uses a fixed seed and leaves the draft cap off. The server accepts signed 64-bit integers or `null` for `seed`. Batch membership and admission order can still affect the reply. The optional cap only applies to eligible greedy MTP rounds.

```bash
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dgx-spark","messages":[{"role":"user","content":"Suggest a short title for a book on bees."}],"temperature":0.7,"top_p":0.95,"seed":42,"tf_m5_speed_policy":false,"enable_thinking":false,"max_tokens":24}'
```

## Run the synthetic tests

For the latest suite, follow the [P25 benchmark instructions](../p25/README.md#reproduce-the-checks). The commands below run the historical P24 workloads. Use an idle pair. Check the model name in health first, especially if another engine also uses the alias. These tests replace resident prefixes.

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
