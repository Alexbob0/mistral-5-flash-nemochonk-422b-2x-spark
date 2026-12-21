// One-shot dual-HCA ConnectX-7 RoCEv2 AllReduce & Argmax Merge for Mistral 5 Flash TP=2.
// Adapted from TensorFold's b12x "RoCEnante" exchange (zig/kernels/cuda/roce_gather.cu, Apache-2.0):
// 10.4 us @ 4 KiB, 17.4 us @ 64 KiB vs NCCL's 51.5 us -> saves ~5-7 ms/round across ~112 collectives!
// 100% CUDA-Graph-capturable via device-resident epoch counter (counters[K_EPOCH]).
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

namespace ml5_roce {

constexpr int C_SEQ = 0;
constexpr int C_NBYTES = 1;  // C_NBYTES + slot (slot in {0, 1})
constexpr int C_ERROR = 3;
constexpr int C_HCA = 4;
constexpr int FLAG_STRIDE = 128;
constexpr int K_EPOCH = 0;
constexpr int K_POISON = 1;
constexpr int K_CLASSES = 4;  // grid sizes 1, 2, 4, 8

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_relaxed_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ld_relaxed_sys4(const uint4* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t arrive_gpu(uint32_t* p) {
  uint32_t old;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
}
__device__ __forceinline__ void fence_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }
__device__ __forceinline__ void fence_gpu() { asm volatile("fence.sc.gpu;" ::: "memory"); }

__device__ __forceinline__ uint32_t add_bf16x2_det(uint32_t a, uint32_t b, int rank) {
  const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
  const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
  const float s0 = (rank == 0) ? __fadd_rn(fa.x, fb.x) : __fadd_rn(fb.x, fa.x);
  const float s1 = (rank == 0) ? __fadd_rn(fa.y, fb.y) : __fadd_rn(fb.y, fa.y);
  const __nv_bfloat162 r = __floats2bfloat162_rn(s0, s1);
  return *reinterpret_cast<const uint32_t*>(&r);
}

}  // namespace ml5_roce

extern "C" {

// In-place deterministic rank-order BF16 AllReduce over 2-rank dual-HCA RoCEv2.
// packs = bytes / 16 (each uint4 holds 8 BF16 elements). Grid: 1/2/4/8 blocks, Block: 512.
__global__ void __launch_bounds__(512) tf_ml5_roce_allreduce_bf16(
    uint4* __restrict__ data,
    int packs,
    int rank,
    char* __restrict__ recv,
    char* __restrict__ flags,
    char* __restrict__ send,
    uint32_t* __restrict__ ctrl,
    long long slot_bytes,
    uint32_t* __restrict__ counters,
    int klass,
    uint32_t spin_limit,
    int n_hca) {
  using namespace ml5_roce;
  const int tid = threadIdx.x;
  uint32_t* stage = counters + 2 + klass;
  uint32_t* tail = counters + 2 + K_CLASSES + klass;
  if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;

  const uint32_t seq = ld_relaxed_gpu(counters + K_EPOCH) + 1u;
  const uint32_t slot = seq & 1u;
  const int at = blockIdx.x * blockDim.x + tid;
  const int stride = gridDim.x * blockDim.x;

  // 1. Stage local shard into pinned send[slot].
  uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
  for (int i = at; i < packs; i += stride) mine[i] = data[i];
  __syncthreads();

  // 2. Last block to stage publishes nbytes and rings doorbell ctrl[C_SEQ] = seq (lean release doorbell).
  if (tid == 0) {
    fence_sys();
    if ((arrive_gpu(stage) + 1u) % gridDim.x == 0u) {
      st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
      st_release_sys(ctrl + C_SEQ, seq);
    }
  }

  // 3. Wait for every HCA stripe flag from peer (1 thread per HCA).
  if (tid < n_hca) {
    const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + ((long long)slot * n_hca + tid) * FLAG_STRIDE);
    uint32_t polls = 0;
    while (ld_acquire_sys(flag) != seq) {
      if (++polls >= spin_limit) {
        st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
        st_relaxed_sys(ctrl + C_ERROR, seq);
        st_release_gpu(counters + K_POISON, seq);
        break;
      }
    }
  }
  __syncthreads();

  // 4. Deterministic rank-order BF16 sum: rank0 + rank1 on both ranks.
  if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
    const uint4* peer = reinterpret_cast<const uint4*>(recv + (long long)slot * slot_bytes);
    for (int i = at; i < packs; i += stride) {
      const uint4 own = data[i];
      const uint4 other = ld_relaxed_sys4(peer + i);
      data[i] = make_uint4(
          add_bf16x2_det(own.x, other.x, rank),
          add_bf16x2_det(own.y, other.y, rank),
          add_bf16x2_det(own.z, other.z, rank),
          add_bf16x2_det(own.w, other.w, rank));
    }
  }

  // 5. Last block to finish advances epoch so CUDA Graphs replay cleanly.
  fence_gpu();
  __syncthreads();
  if (tid == 0 && (arrive_gpu(tail) + 1u) % gridDim.x == 0u) {
    fence_gpu();
    if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
  }
}

// Fused RoCEv2 deterministic BF16 AllReduce + Wide Residual FP32 stream write!
// Eliminates 56 separate wide_write launches + 56 DRAM round-trips per round across 40 GDP + 12 MQA + 4 Dense layers.
// Matches tf_ml5_roce_allreduce_bf16 + tf_ml5_wide_write bit-for-bit.
__global__ void __launch_bounds__(512) tf_ml5_roce_allreduce_wide_write_bf16(
    const uint4* __restrict__ data,
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int rows,
    int num_res,
    int dim,
    float max_forget,
    int rank,
    char* __restrict__ recv,
    char* __restrict__ flags,
    char* __restrict__ send,
    uint32_t* __restrict__ ctrl,
    long long slot_bytes,
    uint32_t* __restrict__ counters,
    int klass,
    uint32_t spin_limit,
    int n_hca) {
  using namespace ml5_roce;
  const int tid = threadIdx.x;
  uint32_t* stage = counters + 2 + klass;
  uint32_t* tail = counters + 2 + K_CLASSES + klass;
  if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;

  __shared__ float sw[8];
  __shared__ float sr[8];
  if (tid < num_res) {
    const float wl = __bfloat162float(write_logit[tid]);
    const float rl = __bfloat162float(retention_logit[tid]);
    sw[tid] = 2.0f / (1.0f + expf(-wl));
    sr[tid] = 1.0f - max_forget / (1.0f + expf(rl));
  }

  const int d8 = dim >> 3;
  const int packs = rows * d8;
  const uint32_t seq = ld_relaxed_gpu(counters + K_EPOCH) + 1u;
  const uint32_t slot = seq & 1u;
  const int at = blockIdx.x * blockDim.x + tid;
  const int stride = gridDim.x * blockDim.x;

  // 1. Stage local shard into pinned send[slot].
  uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
  for (int i = at; i < packs; i += stride) mine[i] = data[i];
  __syncthreads();

  // 2. Last block to stage publishes nbytes and rings doorbell.
  if (tid == 0) {
    fence_sys();
    if ((arrive_gpu(stage) + 1u) % gridDim.x == 0u) {
      st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
      st_release_sys(ctrl + C_SEQ, seq);
    }
  }

  // 3. Wait for every HCA stripe flag from peer.
  if (tid < n_hca) {
    const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + ((long long)slot * n_hca + tid) * FLAG_STRIDE);
    uint32_t polls = 0;
    while (ld_acquire_sys(flag) != seq) {
      if (++polls >= spin_limit) {
        st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
        st_relaxed_sys(ctrl + C_ERROR, seq);
        st_release_gpu(counters + K_POISON, seq);
        break;
      }
    }
  }
  __syncthreads();

  // 4. Deterministic rank-order BF16 sum directly fused into FP32 wide residual streams!
  if (ld_relaxed_gpu(counters + K_POISON) == 0u) {
    const uint4* peer = reinterpret_cast<const uint4*>(recv + (long long)slot * slot_bytes);
    const int d4 = dim >> 2;
    for (int i = at; i < packs; i += stride) {
      const uint4 own = data[i];
      const uint4 other = ld_relaxed_sys4(peer + i);
      const uint32_t sx = add_bf16x2_det(own.x, other.x, rank);
      const uint32_t sy = add_bf16x2_det(own.y, other.y, rank);
      const uint32_t sz = add_bf16x2_det(own.z, other.z, rank);
      const uint32_t sw_u = add_bf16x2_det(own.w, other.w, rank);
      const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sx));
      const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sy));
      const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sz));
      const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw_u));
      const int row = i / d8;
      const int c8 = i - row * d8;
      float4* base4 = reinterpret_cast<float4*>(streams + (int64_t)row * num_res * dim) + c8 * 2;
      for (int r = 0; r < num_res; ++r) {
        const float w = sw[r];
        const float ret = sr[r];
        float4 s0 = base4[(int64_t)r * d4 + 0];
        s0.x = fmaf(s0.x, ret, u0.x * w);
        s0.y = fmaf(s0.y, ret, u0.y * w);
        s0.z = fmaf(s0.z, ret, u1.x * w);
        s0.w = fmaf(s0.w, ret, u1.y * w);
        base4[(int64_t)r * d4 + 0] = s0;
        float4 s1 = base4[(int64_t)r * d4 + 1];
        s1.x = fmaf(s1.x, ret, u2.x * w);
        s1.y = fmaf(s1.y, ret, u2.y * w);
        s1.z = fmaf(s1.z, ret, u3.x * w);
        s1.w = fmaf(s1.w, ret, u3.y * w);
        base4[(int64_t)r * d4 + 1] = s1;
      }
    }
  }

  // 5. Last block advances epoch.
  fence_gpu();
  __syncthreads();
  if (tid == 0 && (arrive_gpu(tail) + 1u) % gridDim.x == 0u) {
    fence_gpu();
    if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
  }
}

// One-shot RoCEv2 AllGather for vocab-parallel greedy argmax pairs (val[B], id[B]) in ONE single ~10 us RDMA exchange!
// Replaces 2x ncclAllGather (~25-35 us) inside every MTP draft step & base verify step!
// Grid: (1, 1, 1), Block: 64. Supports B <= 64 (packs = (B + 1) / 2 uint4s = 16 bytes per 2 rows).
__global__ void __launch_bounds__(64) tf_ml5_roce_allgather_argmax(
    const float* __restrict__ local_vals,
    const int32_t* __restrict__ local_ids,
    float* __restrict__ all_vals,
    int32_t* __restrict__ all_ids,
    int B,
    int rank,
    char* __restrict__ recv,
    char* __restrict__ flags,
    char* __restrict__ send,
    uint32_t* __restrict__ ctrl,
    long long slot_bytes,
    uint32_t* __restrict__ counters,
    uint32_t spin_limit,
    int n_hca) {
  using namespace ml5_roce;
  const int tid = threadIdx.x;
  if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;

  const uint32_t seq = ld_relaxed_gpu(counters + K_EPOCH) + 1u;
  const uint32_t slot = seq & 1u;
  const int packs = (B + 1) >> 1;  // 8 bytes per row -> 16 bytes per 2 rows (1 uint4)

  // Pack (val[2*i], id[2*i], val[2*i+1], id[2*i+1]) into send[slot].
  uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
  if (tid < packs) {
    const int r0 = tid * 2;
    const int r1 = r0 + 1;
    const uint32_t v0 = __float_as_uint(local_vals[r0]);
    const uint32_t i0 = (uint32_t)local_ids[r0];
    const uint32_t v1 = (r1 < B) ? __float_as_uint(local_vals[r1]) : 0u;
    const uint32_t i1 = (r1 < B) ? (uint32_t)local_ids[r1] : 0u;
    mine[tid] = make_uint4(v0, i0, v1, i1);
  }
  __syncthreads();

  if (tid == 0) {
    fence_sys();
    st_relaxed_sys(ctrl + C_NBYTES + slot, (uint32_t)packs * 16u);
    fence_sys();
    st_release_sys(ctrl + C_SEQ, seq);
  }

  if (tid < n_hca) {
    const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + ((long long)slot * n_hca + tid) * FLAG_STRIDE);
    uint32_t polls = 0;
    while (ld_acquire_sys(flag) != seq) {
      if (++polls >= spin_limit) {
        st_relaxed_sys(ctrl + C_HCA, (uint32_t)tid);
        st_relaxed_sys(ctrl + C_ERROR, seq);
        st_release_gpu(counters + K_POISON, seq);
        break;
      }
    }
  }
  __syncthreads();

  if (ld_relaxed_gpu(counters + K_POISON) == 0u && tid < B) {
    const uint4* peer = reinterpret_cast<const uint4*>(recv + (long long)slot * slot_bytes);
    const uint4 p = ld_relaxed_sys4(peer + (tid >> 1));
    const float pv = __uint_as_float((tid & 1) ? p.z : p.x);
    const int32_t pi = (int32_t)((tid & 1) ? p.w : p.y);
    const int my_off = rank * B + tid;
    const int peer_off = (1 - rank) * B + tid;
    all_vals[my_off] = local_vals[tid];
    all_ids[my_off] = local_ids[tid];
    all_vals[peer_off] = pv;
    all_ids[peer_off] = pi;
  }

  fence_gpu();
  __syncthreads();
  if (tid == 0) {
    if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
  }
}

// One-shot RoCEv2 exchange of (top1, top2, sum_exp) for Confidence-Gated Adaptive MTP + Tree-2 (32 bytes total!).
// Computes exact global ([top1_id, top2_id], [p_top1, p_top2]) bit-identically on BOTH ranks!
// Grid: (1, 1, 1), Block: 32.
__global__ void __launch_bounds__(32) tf_ml5_roce_draft_conf_merge(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals2,
    const int32_t* __restrict__ part_ids2,
    const float* __restrict__ part_sumexp,
    int num_parts,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int rank,
    char* __restrict__ recv,
    char* __restrict__ flags,
    char* __restrict__ send,
    uint32_t* __restrict__ ctrl,
    long long slot_bytes,
    uint32_t* __restrict__ counters,
    uint32_t spin_limit,
    int n_hca) {
  using namespace ml5_roce;
  const int lane = threadIdx.x;
  if (ld_relaxed_gpu(counters + K_POISON) != 0u) return;

  float bv1 = -1e30f, bv2 = -1e30f;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  auto ins = [&](float v, int32_t id) {
    if (id == 0x7fffffff || id == bi1 || id == bi2) return;
    if (v > bv1 || (v == bv1 && id < bi1)) {
      bv2 = bv1; bi2 = bi1;
      bv1 = v;   bi1 = id;
    } else if (v > bv2 || (v == bv2 && id < bi2)) {
      bv2 = v;   bi2 = id;
    }
  };
  for (int i = lane; i < num_parts; i += 32) {
    ins(part_vals[i], part_ids[i]);
    ins(part_vals2[i], part_ids2[i]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, off);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, off);
    const float ov2 = __shfl_xor_sync(0xffffffffu, bv2, off);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, bi2, off);
    ins(ov1, oi1);
    ins(ov2, oi2);
  }
  float z = 0.0f;
  for (int i = lane; i < num_parts; i += 32) {
    const float pz = part_sumexp[i];
    if (pz > 0.0f) z += pz * __expf(part_vals[i] - bv1);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xffffffffu, z, off);

  const uint32_t seq = ld_relaxed_gpu(counters + K_EPOCH) + 1u;
  const uint32_t slot = seq & 1u;
  uint4* mine = reinterpret_cast<uint4*>(send + (long long)slot * slot_bytes);
  if (lane == 0) {
    mine[0] = make_uint4(__float_as_uint(bv1), (uint32_t)bi1, __float_as_uint(z), 0u);
    mine[1] = make_uint4(__float_as_uint(bv2), (uint32_t)bi2, 0u, 0u);
    fence_sys();
    st_relaxed_sys(ctrl + C_NBYTES + slot, 32u);
    fence_sys();
    st_release_sys(ctrl + C_SEQ, seq);
  }
  if (lane < n_hca) {
    const uint32_t* flag = reinterpret_cast<const uint32_t*>(flags + ((long long)slot * n_hca + lane) * FLAG_STRIDE);
    uint32_t polls = 0;
    while (ld_acquire_sys(flag) != seq) {
      if (++polls >= spin_limit) {
        st_relaxed_sys(ctrl + C_HCA, (uint32_t)lane);
        st_relaxed_sys(ctrl + C_ERROR, seq);
        st_release_gpu(counters + K_POISON, seq);
        break;
      }
    }
  }
  __syncwarp();
  if (lane == 0 && ld_relaxed_gpu(counters + K_POISON) == 0u) {
    const uint4* peer = reinterpret_cast<const uint4*>(recv + (long long)slot * slot_bytes);
    const uint4 p0 = ld_relaxed_sys4(peer + 0);
    const uint4 p1 = ld_relaxed_sys4(peer + 1);
    const float pv1 = __uint_as_float(p0.x);
    const int32_t pi1 = (int32_t)p0.y;
    const float pz = __uint_as_float(p0.z);
    const float pv2 = __uint_as_float(p1.x);
    const int32_t pi2 = (int32_t)p1.y;

    const float loc_bv1 = bv1;
    ins(pv1, pi1);
    ins(pv2, pi2);

    const float z0 = (rank == 0) ? (z * __expf(loc_bv1 - bv1)) : (pz * __expf(pv1 - bv1));
    const float z1 = (rank == 0) ? (pz * __expf(pv1 - bv1)) : (z * __expf(loc_bv1 - bv1));
    const float gz = z0 + z1;
    out_ids[0] = bi1;
    out_ids[1] = bi2;
    out_probs[0] = (gz > 0.0f) ? (1.0f / gz) : 0.0f;
    out_probs[1] = (gz > 0.0f && bi2 != 0x7fffffff) ? (__expf(bv2 - bv1) / gz) : 0.0f;
    if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(counters + K_EPOCH, seq);
  }
}

}  // extern "C"
