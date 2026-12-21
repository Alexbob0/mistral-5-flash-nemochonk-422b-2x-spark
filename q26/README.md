# Q26 · four independent contexts on two GB10 GPUs

[Full report in French](../docs/Q26.fr.md) · [PDF](../docs/Mistral-5-Flash-Q26.pdf) · [Measurements](../results/q26/README.md) · [P25](../p25/README.md)

**Q26 requires a compatible external MTP pack on both hosts**, including the DSA indexer, shortlist and masks. The engine checks for it during initialization. The repository includes no weights or tokenizer. For the original public checkpoint alone, follow the [P25 two-slot instructions](../docs/INSTALL.md). The Q26 target keeps its own launcher and build directory.

## Build and launch

Follow the [hardware and network requirements](../docs/INSTALL.md) and [auxiliary mapping](../REVIEW.md#mtp-boundary-and-reproduction). The measured system used two Linux AArch64 GB10 machines, ~121 GiB usable unified RAM per host and a direct RoCE link. The Q26 run estimated 119.485 GiB per rank including its reserve. Use idle hosts and leave memory checks enabled.

Run from the repository root with Zig 0.17.0, GCC 13 and CUDA 13 targeting sm_121a. To check the six tokenization fixtures too, export `Q26_TEST_MODEL` pointing to a folder containing the matching tekken.json. Otherwise that test is skipped.

```bash
bash q26/rebuild.sh test  # optional CPU tests only
bash q26/rebuild.sh       # tests, server, manifest checker, launcher and CUDA module
```

The first line prints the new `replay-q26.XXXXXXXX` directory. Copy its four files to a dedicated directory on the worker, using your own paths and host.

```bash
OUT=/absolute/path/to/replay-q26.XXXXXXXX
ssh user@worker 'mkdir -p ~/q26-build'
scp "$OUT"/{mistral5-server-tp2,mistral5-server-tp2.dual,AllOpt.cubin,check-manifest} user@worker:q26-build/
```

1. On both machines use the same revision. Configure a separate `local.env` per host using [the example](../local.env.example). Set `BUILD_DIR` to the absolute Q26 build path on that host. Set `MODEL_DIR`, `MTP_DIR`, `RANK`, `HEAD_IP` and your network device settings. Each MTP directory needs the six files in the [rank 0](../tools/mtp-rank0.json) or [rank 1](../tools/mtp-rank1.json) mapping plus mtp-masks.safetensors.
2. Follow [checkpoint preparation](../docs/INSTALL.md). Run `./serve.sh check` on both hosts and check that each reports `MTP compatible=true`. The loader also requires MTP DSA support. Use the same cubin on both hosts.
3. Start `./serve.sh` on rank 0 and then rank 1. The [Q26 launcher](launcher) overrides the common two-slot argument to four, sets a 12,256-token prefill chunk, a 2,048-token active slice, the two idle histories, ordered MoE reduction, tail guard 4, a 15-second SSE heartbeat and shared depth 3. It disables laboratory overrides by default. Keep the loopback HTTP listener and restrict peer connectivity to the trusted hosts.
4. Check `curl -fsS http://127.0.0.1:8888/health` on the head. Expect four lanes, context_length 262144, pool_tokens 1048576 and warming false. Use the [Chat Completions examples](../docs/INSTALL.md) with model dgx-spark. Allow enough time for cold prefill before first content.

## What was verified

On 21 December the public sources passed 14 overlapping Zig suites with the local tokenizer present. We compared executable sections in ELF file order to the deployed 20 December engine. All 205 CUDA and four host sections matched. Differences outside executable sections were confined to string, symbol and debug tables. The auxiliary tokenizer test now accepts a path from the environment. The portable launcher replaces deployment-specific paths and uses the observed disabled value for the optional draft cap. The published wrapper was build-tested separately from the live service. The measurements came from the two-host setup with the local MTP pack.

Run `python3 -B tools/q26_elf.py /path/to/replay-q26.XXXXXXXX` to compare executable bytes with the measured build. Different toolchains may generate different code. The comparison only covers the two compiled artifacts. It does not check the launcher or weights.

## Synthetic tests

Use a dedicated idle test instance. These tests replace resident prefixes. The four-window test can take more than eight minutes. Use a fresh cache for each cold test. For the sharing A/B test start both ranks with `Q26_BENCH_LAB=1 ./serve.sh` so they honor the test controls. Leave this option unset for ordinary service. The comparison changes an initial nonce to prevent cross-run reuse. Pick a fresh `--seed` on subsequent sharing runs.

```bash
python3 -B q26/bench/bench.py --tests smoke,short
python3 -B q26/bench/share.py --kinds split exact --flags 0 1
python3 -B q26/bench/tail.py
python3 -B q26/bench/window.py
```

The [sibling selector](src/src/families/mistral5/sibling.zig) requires at least 4,096 additional matching tokens at a saved boundary. The [copy tests](src/src/families/mistral5/proof.zig) exercise state independence and invalid copies. Also see [idle cache](src/src/families/mistral5/retire.zig), [workspace](src/src/families/mistral5/workspace.zig), [scheduler](src/src/families/mistral5/scheduler.zig), [verified copying](src/src/families/mistral5/verified_copy.zig) and [CUDA sources](src/kernels/cuda/).

## Attribution

This modified TensorFold snapshot builds on the P25 work, including David Kinnes and awlx contributions, and incorporates selected changes from [palmsnipe](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/f151fcb864051904be4e527da9cf012609299571). [MiaAI Lab](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) supplied the EXL3 quantization. [License](../LICENSE) · [Notices](../NOTICE) · [Third-party notices](../THIRD_PARTY_NOTICES.md)
