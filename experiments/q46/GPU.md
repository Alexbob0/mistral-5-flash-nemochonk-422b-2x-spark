# Q46 · Layer 12 on two GB10 GPUs

**Q45 stays in service.** On the same eight-expert workload, the fastest compressed Q46 path took 167.14 and 169.02 µs on the two machines. Q45 took 128.80 and 130.98 µs. Q46 reduced the difference from a dense native-weight FP32 reference substantially, at a cost of 29–30% more GPU time than Q45 on this test.

## Latency per group of eight experts

| Path | GB10 A median | A p95 | GB10 B median | B p95 |
|---|---:|---:|---:|---:|
| Native width 7,168 · FP32 reference | 462.04 | 465.01 | 461.93 | 649.58 |
| TTGAI width 1,920 · same FP32 kernel | 132.90 | 134.43 | 133.09 | 201.52 |
| **Q45 · TTGAI and production kernels** | **128.80** | **133.22** | **130.98** | **165.42** |
| Q46 · raw scales, alignment 32 | 149.98 | 177.38 | 150.79 | 226.61 |
| Q46 · adaptive scales, alignment 128 | 189.75 | 219.34 | 192.17 | 294.43 |
| Q46 · adaptive scales, alignment 32 | 182.00 | 213.54 | 185.14 | 286.91 |
| Q46 · four scales per thread | 171.31 | 200.10 | 172.43 | 262.51 |
| **Q46 · four scales per thread + native FP4 conversion** | **167.14** | **196.26** | **169.02** | **254.26** |

All times in microseconds. The two hosts ran the same work independently. Do not sum the rates. The second host had greater tail variability. All samples are included.

The new decoder expands a nibble from each bit plane into four parallel bytes. The last variant also uses Blackwell E2M1 pair conversion before FP32 accumulation. Relative to the original adaptive path at alignment 32, median time fell **8.17% and 8.70%**. It was faster in 189/192 and 191/192 paired groups, respectively. It never beat the Q45 kernels on a paired group. A raw scale buffer still offers lower latency at higher storage cost.

## Numerical check

Four deterministic 1,536-element probes, seeded 42–45 and rounded to BF16, were applied to every expert. That gives 512 × 4 × 1,536 = **3,145,728 output coordinates** per path per host. Runs reuse the same probes. The reference uses the native MXFP4 weights with FP32 arithmetic and a warp reduction. Relative L2 is the square root of summed squared error divided by summed squared reference values, with the ratio taken inside the square root.

| Comparison to native FP32 path | Relative L2 | Maximum absolute difference |
|---|---:|---:|
| TTGAI with FP32 arithmetic | 0.0534658 | 0.456315 |
| Q45 production kernels, BF16 output | 0.0535180 | 0.453852 |
| Each Q46 path | 1.46934 × 10⁻⁷ | 4.76837 × 10⁻⁷ |

Every decoded scale byte matched the CPU source. All five Q46 paths returned equal values to each other on these probes. Compared with the dense GPU reference, 2,520,054 coordinates differed at floating-point precision. Compaction changes the assignment of terms to warp lanes and hence the order of addition. The [CPU test](README.md#cpu-results) uses the same reduction order on both sides. These differences measure one layer on synthetic inputs. They cannot establish an improvement in model KL, answer quality or generation throughput.

## Protocol

- Each host ran the complete 512-expert sweep three times, with the Q45 service loaded and no incoming requests during the sweeps. We used CUDA 13.0.88, sm_121a, on two ASUS Ascent GX10 systems. No GPU clock lock. Files in [gpu-data](gpu-data/) use suffix 0 for A and 1 for B.
- Each consecutive group has eight distinct experts. Each receives one token with unit weight. The production comparison launches the Q45 W1, split-K W2 and reduction kernels from the measured cubin with preconstructed tiles, B=8 and top-k=1. The model normally routes to ten experts per token. This isolates kernel work from routing and transport.
- The [CUDA harness](gpu.cu) checks four probes first. It then warms up every path for 24 cycles for group zero and two for subsequent groups. CUDA events time eight individual launches of each path on the last probe, rotating the order. The table reports the median and nearest-rank p95 over 192 group medians per host, 64 groups × 3 runs. Each path includes W1, clamped squared-ReLU and W2. Compressed timings include expansion at every invocation.
- Source loading, CPU packing, host transfers, validation and synchronization after the stop event are outside the timed interval. Each layout uses preallocated buffers. The GPU prototype materializes one byte of group index per aligned channel and expands scales into scratch space. The [payload estimates](README.md#cpu-results) assume a compact bitmap. We did not measure resident model savings.
- The Q45 kernels use reduced precision and optimized shapes. The custom FP32 kernels provide controls for the same arithmetic on fixed and native weights. The test does not run full-model inference, the router or inter-node communication.

## Reproduction

From the repository root, build the [Q45 cubin](../../q45/README.md) and obtain the native consolidated shards containing all L12 experts plus the TTGAI layer file. Use trusted matching files. The GPU benchmark allocates separate temporary device buffers and does not start a server.

```bash
bash experiments/q46/gpu-build.sh /tmp/m5-gpu46
for run in 1 2 3; do
  python3 -B experiments/q46/gpu.py "$SHARDS" "$TTGAI_DIR/moe-L12.safetensors" \
    "$Q45_BUILD/AllOpt.cubin" /tmp/m5-gpu46 > "run$run-$HOST_INDEX.csv"
done
```

Set HOST_INDEX to 0 or 1. For partial smoke tests, pass `--groups 2`. To recalculate the published figures offline, run `python3 -B experiments/q46/summary.py`. The [data reader](gpu.py) expects all four tensors for each expert in the same native shard. GPU error measurements use the same FP32 reference per group, with identical aggregates across the six runs.
