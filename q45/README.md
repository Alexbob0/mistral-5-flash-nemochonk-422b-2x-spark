# Q45 · Four slots with persistent prompt history

[Recipe v1.0](../README.md) · [C1/C2/C4 tests](../results/v1/README.md) · [Measurements](../results/q45/README.md) · [Hardware and network](../docs/INSTALL.md) · [MTP requirements](../REVIEW.md#mtp-boundary-and-reproduction) · [Public checkpoint only](../docs/INSTALL.md)

The two GB10 hosts split each request across both GPUs. Four slots share 1,048,576 tokens, including output budgets. Four extra RAM banks retain recently displaced prompts. An optional private NVMe directory on each host persists eligible prompts across orderly restarts.

**Check the draft pack first.** Q45 needs the rank-specific MTP tensors, DSA indexer, shortlist and masks in the [rank 0](../tools/mtp-rank0.json) and [rank 1](../tools/mtp-rank1.json) layouts. A standard single MTP file does not establish compatibility. Use [P25](../docs/INSTALL.md) if you only have the public checkpoint.

## 1. Build on a GB10 host

Use the [P25 toolchain and RoCE prerequisites](../docs/INSTALL.md). The measured hosts had 121 GiB usable unified RAM each. Q45 checks for 115 GiB available per host before launch. Budget disk for the full pinned EXL3 set, three extra MXFP4 files (5.24 GB total), the MTP pack, compiler cache and optional sessions. Run these commands from the repository root.

```bash
bash q45/rebuild.sh test    # optional CPU tests
bash q45/rebuild.sh         # tests, server, manifest checker and sm_121a cubin
```

Set `ZIG` to the Zig 0.17.0 executable if needed. Set `Q45_TEST_MODEL` to a directory containing the matching tekken.json to include the tokenizer fixture. Copy the three output files from the printed replay directory to the second host. Use the same binaries on both hosts.

```bash
OUT=/absolute/path/to/replay-q45.XXXXXXXX
ssh user@worker 'mkdir -p ~/q45-build'
scp "$OUT"/{mistral5-server-tp2.dual,check-manifest,AllOpt.cubin} user@worker:q45-build/
```

## 2. Configure both ranks

Copy [local.env.example](../local.env.example) to local.env on each machine. Use rank 0 on the head and 1 on the worker. Follow the network instructions in [INSTALL](../docs/INSTALL.md). Add the following local values. Use fresh directories for each weight or build revision. The session format stores the measured build’s model identifier, which does not automatically track replacements in a portable installation.

```bash
MTP_DIR="$HOME/models/mtp-rank$RANK"
TTGAI_DIR="$HOME/models/ttgai"
Q45_BUILD="$HOME/q45-build"  # set this to the real output directory on the head
Q45_DIR="$PWD/manifests/q45-rank$RANK"
Q45_SESSIONS="$HOME/.cache/mistral-q45-v1"  # omit to disable persistence
```

Use the [pinned MiaAI Lab files](../tools/checkpoint.json) and the [TTGAI revision](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300/tree/ad015955e04c32b54ed38f74f515667fb73bdd0e). Follow each model's access terms. The download step uses the Hugging Face CLI. Skip it for files already present.

```bash
source ./local.env
python3 -B tools/prepare.py "$MODEL_DIR" "$RANK" --download --full
hf download TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300 \
  moe-L05.safetensors moe-L12.safetensors moe-L16.safetensors \
  --revision ad015955e04c32b54ed38f74f515667fb73bdd0e --local-dir "$TTGAI_DIR"
bash q45/run.sh prepare
bash q45/run.sh check
```

[Preparation](prepare.py) hashes the EXL3 and TTGAI files and validates MTP keys and mask identity. It creates a new configuration with widths 2,560, 1,920 and 1,792 on layers 5, 12 and 16. The other 33 routed layers stay EXL3. Both manifests should have 74,840 keys. Preparation refuses to overwrite an existing output directory. The TTGAI layers also drop low-energy channels. See [the zero-column study](../experiments/q46/README.md).

## 3. Serve and checkpoint

Run `bash q45/run.sh` first on rank 0, then on rank 1. Keep the two hosts on an isolated interconnect. The unauthenticated API binds to loopback. On the head, check `curl -fsS http://127.0.0.1:8888/health` for four lanes, 1,048,576 pool tokens and warming false. Use the [Chat Completions examples](../docs/INSTALL.md) with model `dgx-spark`. The output ceiling is 262,144 tokens subject to available context.

When persistence is enabled, stop incoming requests and wait for zero running and queued requests. On rank 0, in the same private container or service namespace as the server, request a checkpoint before stopping the two processes.

```bash
(
  set -eu
  cd /tmp
  marker=q45-checkpoint.once
  umask 077
  set -C
  : > "$marker"
  trap 'rm -f -- "$marker"' EXIT
  curl -fsS -X POST -d '' http://127.0.0.1:8888/internal/checkpoint
)
```

Confirm success and the same request counter in `/v1/load` while still idle. If the checkpoint fails, keep both ranks running and investigate before shutdown. A marker allows a single maintenance request. Use a private temporary directory namespace. The archived test used a container orchestrator which checked the counter and paused the head before stopping both processes.

[Cache implementation](src/src/families/mistral5/retire.zig) · [Scheduler](src/src/families/mistral5/scheduler.zig) · [Shared pool](src/src/families/mistral5/kv_pool.zig)

- Prompts from 16,384 through 147,456 tokens are eligible. Each host has a 16 GiB disk quota. Files contain sensitive prompt state. Restrict access to the service account. A crash can lose unsaved prompts.
- A disk prefix must save more than 512 additional tokens over the best in-memory option by default. Both ranks stage reads in reusable banks and agree on the result before changing active state. A failed read can displace an idle RAM entry. A broken transport or CUDA failure remains fatal.
- The file version, model ID, rank, length, checkpoint positions, tokens and Wyhash checksum detect incompatibility or accidental damage. Keep session directories separate by model and revision.

## Verification boundary

The public snapshot passed 17 Zig suites with the tokenizer present. The 222 CUDA and four host executable sections matched the measured binaries on the build host. Check locally with `python3 -B tools/q45.py "$OUT"`. Different compilers can produce different bytes.

The measured deployment used split storage, a local draft pack and a container launcher. We verified the portable hybrid mapping against both deployed key sets and configuration files. The portable launcher with complete local copies has not been run end to end on two GPUs. Existing P25 and Q26 builds are independent.
