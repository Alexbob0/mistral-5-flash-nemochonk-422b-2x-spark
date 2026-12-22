// Mistral 5 high-throughput prefill, vectorized MXFP4 MoE, tiled MQA, and GPU sampling kernels.
#pragma once

__device__ __forceinline__ uint32_t ml5_hash32(uint64_t seed, uint32_t a, uint32_t b) {
  uint64_t x = seed ^ ((uint64_t)a * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)b * 0xbf58476d1ce4e5b9ULL);
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return (uint32_t)x;
}

__device__ __forceinline__ float ml5_u01(uint64_t seed, uint32_t a, uint32_t b) {
  const uint32_t h = ml5_hash32(seed, a, b);
  return ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float ml5_dot_mxfp4_blk(
    const uint4 packed16, float sc, const __nv_bfloat16* __restrict__ x32) {
  const uint4* xv = reinterpret_cast<const uint4*>(x32);
  const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed16);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
  half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint4 xq = __ldg(xv + g);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xq);
    half2 xp[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(bp[q]);
      xp[q] = __floats2half2_rn(f.x, f.y);
    }
    uint32_t w0, w1, w2, w3;
    const uint32_t b0 = pb[g * 4 + 0], b1 = pb[g * 4 + 1], b2 = pb[g * 4 + 2], b3 = pb[g * 4 + 3];
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.f16x2.e2m1x2 %0, a; }" : "=r"(w0) : "r"(b0));
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.f16x2.e2m1x2 %0, a; }" : "=r"(w1) : "r"(b1));
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.f16x2.e2m1x2 %0, a; }" : "=r"(w2) : "r"(b2));
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.f16x2.e2m1x2 %0, a; }" : "=r"(w3) : "r"(b3));
    d0 = __hfma2(*reinterpret_cast<const half2*>(&w0), xp[0], d0);
    d1 = __hfma2(*reinterpret_cast<const half2*>(&w1), xp[1], d1);
    d0 = __hfma2(*reinterpret_cast<const half2*>(&w2), xp[2], d0);
    d1 = __hfma2(*reinterpret_cast<const half2*>(&w3), xp[3], d1);
  }
  const float2 f0 = __half22float2(__hadd2(d0, d1));
  return (f0.x + f0.y) * sc;
#else
  float acc = 0.0f;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint4 xq = __ldg(xv + g);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xq);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint8_t p = pb[g * 4 + j];
      const float2 xf = __bfloat1622float2(xp[j]);
      acc = fmaf(fp4_e2m1(p & 0xFu), xf.x, acc);
      acc = fmaf(fp4_e2m1(p >> 4), xf.y, acc);
    }
  }
  return acc * sc;
#endif
}

extern "C" {

// Per-row BF16 -> FP8 E4M3 quantization with zero-padding of rows [M..M_pad) for cuBLASLt alignment.
__global__ void tf_ml5_quant_x_fp8_row(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp8,
    float* __restrict__ x_scales,
    int M, int M_pad, int K) {
  const int row = blockIdx.x;
  if (row >= M_pad) return;
  uint8_t* dst = X_fp8 + (int64_t)row * K;
  if (row >= M) {
    if (threadIdx.x == 0) x_scales[row] = 1.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) dst[k] = 0;
    return;
  }
  __shared__ float smax[256];
  const __nv_bfloat16* src = X + (int64_t)row * K;
  float amax = 0.0f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    amax = fmaxf(amax, fabsf(__bfloat162float(src[k])));
  }
  smax[threadIdx.x] = amax;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
    __syncthreads();
  }
  const float scale = (smax[0] > 0.0f) ? (smax[0] / 448.0f) : 1.0f;
  const float inv = 1.0f / scale;
  if (threadIdx.x == 0) x_scales[row] = scale;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    float v = fminf(fmaxf(__bfloat162float(src[k]) * inv, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(v);
    dst[k] = q.__x;
  }
}

// In-place vectorized BF16x2 scale epilogue after FP8_SCALAR_BF16 cuBLASLt: Y[m, n] *= w_scales[n] * x_scales[m].
__global__ void tf_ml5_epilogue_scale_bf16_inplace(
    __nv_bfloat16* __restrict__ Y,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    int M, int N) {
  const int n2 = N >> 1;
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total2 = (int64_t)M * n2;
  if (idx >= total2) return;
  const int m = (int)(idx / n2);
  const int c2 = (int)(idx - (int64_t)m * n2);
  const float xs = __ldg(x_scales + m);
  const float2 ws = __ldg(reinterpret_cast<const float2*>(w_scales) + c2);
  __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(Y) + idx;
  const float2 yv = __bfloat1622float2(*yp);
  *yp = __floats2bfloat162_rn(yv.x * ws.x * xs, yv.y * ws.y * xs);
}

// Fallback epilogue when cuBLASLt outputs unscaled FP32: Y[m, n] = bf16(in[m, n] * w_scales[n] * x_scales[m]).
__global__ void tf_ml5_epilogue_scale_f32_to_bf16(
    const float* __restrict__ in_f32,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)M * N;
  if (idx >= total) return;
  const int m = (int)(idx / N);
  const int n = (int)(idx - (int64_t)m * N);
  out_bf16[idx] = __float2bfloat16(in_f32[idx] * __ldg(w_scales + n) * __ldg(x_scales + m));
}

// Converts FP32 buffer [n] to BF16 (used after grouped MoE W2 atomic accumulation).
__global__ void tf_ml5_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// Vectorized 128-bit MXFP4 MoE W1 + Clamped ReLU^2 for decode (gridDim.x=(N+3)/4, y=topk, z=B, block=128).
__global__ void tf_ml5_mxfp4_moe_w1_vec(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const int32_t* __restrict__ top_ids,
    __nv_bfloat16* __restrict__ inter,
    int B, int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  const int b = blockIdx.z;
  const int slot = blockIdx.y;
  if (b >= B || slot >= topk) return;
  const int e = top_ids[(int64_t)b * topk + slot];
  if (e < 0) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const int n_blocks = K >> 5;
  const int64_t row_idx = (int64_t)e * N + row;
  const uint4* codes16 = reinterpret_cast<const uint4*>(w1_codes + row_idx * (K >> 1));
  const uint8_t* scales = w1_scales + row_idx * n_blocks;
  const __nv_bfloat16* x_row = X + (int64_t)b * K;

  float acc = 0.0f;
  for (int blk = lane; blk < n_blocks; blk += 32) {
    acc += ml5_dot_mxfp4_blk(__ldg(codes16 + blk), e8m0_to_f32(__ldg(scales + blk)), x_row + blk * 32);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    float c = clamp_scale * tanhf(acc * inv_clamp_scale);
    float r = c > 0.0f ? c : 0.0f;
    inter[((int64_t)b * topk + slot) * N + row] = __float2bfloat16(r * r);
  }
}

// Vectorized 128-bit MXFP4 MoE W2 + weighted accum for decode (gridDim.x=(N+3)/4, y=B, block=128).
__global__ void tf_ml5_mxfp4_moe_w2_vec(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ out,
    int B, int N, int K, int topk) {
  const int b = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (b >= B || row >= N) return;

  const int n_blocks = K >> 5;
  float total = 0.0f;
  for (int slot = 0; slot < topk; ++slot) {
    const int e = top_ids[(int64_t)b * topk + slot];
    if (e < 0) continue;
    const float wt = top_weights[(int64_t)b * topk + slot];
    const int64_t row_idx = (int64_t)e * N + row;
    const uint4* codes16 = reinterpret_cast<const uint4*>(w2_codes + row_idx * (K >> 1));
    const uint8_t* scales = w2_scales + row_idx * n_blocks;
    const __nv_bfloat16* xs = inter + ((int64_t)b * topk + slot) * K;
    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
      acc += ml5_dot_mxfp4_blk(__ldg(codes16 + blk), e8m0_to_f32(__ldg(scales + blk)), xs + blk * 32);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) total = fmaf(wt, acc, total);
  }
  if (lane == 0) out[(int64_t)b * N + row] = __float2bfloat16(total);
}

// Single-block GPU expert bucket builder (E <= 512, blockDim.x = 512) for token-grouped MoE prefill.
__global__ void tf_ml5_moe_build_buckets(
    const int32_t* __restrict__ top_ids,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    int B, int topk, int E) {
  __shared__ int32_t cnt[512];
  __shared__ int32_t pos[512];
  __shared__ int32_t warp_tot[16];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  cnt[tid] = 0;
  __syncthreads();
  const int total = B * topk;
  for (int i = tid; i < total; i += 512) {
    const int e = top_ids[i];
    if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();

  int32_t v = (tid < E) ? cnt[tid] : 0;
  int32_t scan = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int32_t n = __shfl_up_sync(0xffffffffu, scan, off);
    if (lane >= off) scan += n;
  }
  if (lane == 31) warp_tot[warp] = scan;
  __syncthreads();
  if (warp == 0 && lane < 16) {
    int32_t wt = warp_tot[lane];
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      int32_t n = __shfl_up_sync(0x0000ffffu, wt, off);
      if (lane >= off) wt += n;
    }
    warp_tot[lane] = wt;
  }
  __syncthreads();
  const int32_t base = (warp > 0) ? warp_tot[warp - 1] : 0;
  const int32_t excl = base + scan - v;
  if (tid < E) {
    offsets[tid] = excl;
    pos[tid] = excl;
  }
  if (tid == 0) offsets[E] = total;
  __syncthreads();

  for (int i = tid; i < total; i += 512) {
    const int e = top_ids[i];
    if (e >= 0 && e < E) {
      const int p = atomicAdd(&pos[e], 1);
      sorted_tok[p] = i / topk;
      sorted_slot[p] = i % topk;
    }
  }
}

// Token-grouped MXFP4 MoE W1 + Clamped ReLU^2: reads each expert's weights ONCE per 16 assigned tokens!
__global__ void tf_ml5_mxfp4_moe_w1_grouped(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    __nv_bfloat16* __restrict__ inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  const int e = blockIdx.y;
  const int start = offsets[e];
  const int end = offsets[e + 1];
  if (start >= end) return;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const int n_blocks = K >> 5;
  const int64_t row_idx = (int64_t)e * N + row;
  const uint4* codes16 = reinterpret_cast<const uint4*>(w1_codes + row_idx * (K >> 1));
  const uint8_t* scales = w1_scales + row_idx * n_blocks;

  for (int p0 = start; p0 < end; p0 += 16) {
    const int nb = (end - p0 < 16) ? (end - p0) : 16;
    int32_t toks[16];
    for (int bi = 0; bi < nb; ++bi) toks[bi] = sorted_tok[p0 + bi];
    float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = lane; blk < n_blocks; blk += 32) {
      const uint4 p16 = __ldg(codes16 + blk);
      const float sc = e8m0_to_f32(__ldg(scales + blk));
      for (int bi = 0; bi < nb; ++bi) {
        acc[bi] += ml5_dot_mxfp4_blk(p16, sc, X + (int64_t)toks[bi] * K + blk * 32);
      }
    }
    for (int bi = 0; bi < nb; ++bi) {
      float s = warp_reduce_sum(acc[bi]);
      if (lane == 0) {
        float c = clamp_scale * tanhf(s * inv_clamp_scale);
        float r = c > 0.0f ? c : 0.0f;
        const int slot = sorted_slot[p0 + bi];
        inter[((int64_t)toks[bi] * topk + slot) * N + row] = __float2bfloat16(r * r);
      }
    }
  }
}

// Token-grouped MXFP4 MoE W2 + weighted atomicAdd into FP32 latent_out_f32[B, N].
__global__ void tf_ml5_mxfp4_moe_w2_grouped(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ top_weights,
    float* __restrict__ out_f32,
    int topk, int N, int K) {
  const int e = blockIdx.y;
  const int start = offsets[e];
  const int end = offsets[e + 1];
  if (start >= end) return;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const int n_blocks = K >> 5;
  const int64_t row_idx = (int64_t)e * N + row;
  const uint4* codes16 = reinterpret_cast<const uint4*>(w2_codes + row_idx * (K >> 1));
  const uint8_t* scales = w2_scales + row_idx * n_blocks;

  for (int p0 = start; p0 < end; p0 += 16) {
    const int nb = (end - p0 < 16) ? (end - p0) : 16;
    int32_t toks[16];
    int32_t slots[16];
    for (int bi = 0; bi < nb; ++bi) {
      toks[bi] = sorted_tok[p0 + bi];
      slots[bi] = sorted_slot[p0 + bi];
    }
    float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = lane; blk < n_blocks; blk += 32) {
      const uint4 p16 = __ldg(codes16 + blk);
      const float sc = e8m0_to_f32(__ldg(scales + blk));
      for (int bi = 0; bi < nb; ++bi) {
        const __nv_bfloat16* xs = inter + ((int64_t)toks[bi] * topk + slots[bi]) * K + blk * 32;
        acc[bi] += ml5_dot_mxfp4_blk(p16, sc, xs);
      }
    }
    for (int bi = 0; bi < nb; ++bi) {
      float s = warp_reduce_sum(acc[bi]);
      if (lane == 0) {
        const float wt = top_weights[(int64_t)toks[bi] * topk + slots[bi]];
        atomicAdd(&out_f32[(int64_t)toks[bi] * N + row], wt * s);
      }
    }
  }
}

// Tiled MQA-shared FP8 Sparse Attention: one warp per Q head (8 per block) shares 16-token KV tiles in smem.
// head_dim is 128 or 256; a lane owns head_dim/32 consecutive elements.
__global__ void tf_ml5_sparse_mqa_fp8_tiled(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ vs_pool,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int head_dim, int topk, float scale, int sib_last) {
  constexpr int BKV = 16;
  constexpr int HD_MAX = 256;
  constexpr int PL_MAX = HD_MAX / 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.x * 8 + warp;
  const int b = blockIdx.y;
  if (b >= B || head_dim > HD_MAX) return;
  const int pl = head_dim >> 5;

#if defined(TF_M5_MQA_PAD)
  __shared__ float smK[BKV][HD_MAX + 8];
  __shared__ float smV[BKV][HD_MAX + 8];
#else
  __shared__ float smK[BKV][HD_MAX];
  __shared__ float smV[BKV][HD_MAX];
#endif

  const int sl = slot_ids[b];
  const int my_pos = positions[b];
  const int seq_len = my_pos + 1;
  const bool use_idx = (topk_indices != nullptr && seq_len > topk);
  const bool is_sib = (sib_last != 0 && !use_idx && b == B - 1 && B >= 3);
  const int root_pos = is_sib ? positions[0] : 0;
  const int num_active = is_sib ? (root_pos + 2) : ((seq_len <= topk) ? seq_len : topk);
  const int start_pos = (seq_len <= topk) ? 0 : (seq_len - topk);
  const int32_t* b_idx = use_idx ? (topk_indices + (int64_t)b * topk) : nullptr;
  const int64_t sl_base = ml5_slot_base(sl, max_seq);

#if defined(TF_M5_MQA_PAD)
  // For 256 channels, shift each group of 32 floats by one bank.
  const int lane_off = lane * pl + (head_dim == 256 ? lane >> 2 : 0);
#endif
  float q[PL_MAX];
  float o[PL_MAX];
#pragma unroll
  for (int j = 0; j < PL_MAX; ++j) { q[j] = 0.f; o[j] = 0.f; }
  if (h < n_heads) {
    const __nv_bfloat16* qp = Q + ((int64_t)b * n_heads + h) * head_dim + lane * pl;
    for (int j = 0; j < pl; ++j) q[j] = __bfloat162float(qp[j]);
  }
  float m = -1e30f;
  float l = 0.0f;

  for (int t0 = 0; t0 < num_active; t0 += BKV) {
    const int nt = (num_active - t0 < BKV) ? (num_active - t0) : BKV;
    // 256 threads cooperatively load nt x head_dim FP8 K and V into shared memory.
    for (int idx = threadIdx.x; idx < nt * head_dim; idx += 256) {
      const int ti = idx / head_dim;
      const int d = idx - ti * head_dim;
      const int idx_pos = t0 + ti;
      const int kv_pos = use_idx ? __ldg(b_idx + idx_pos) : ((is_sib && idx_pos == root_pos + 1) ? my_pos : (start_pos + idx_pos));
      const int64_t row = sl_base + kv_pos;
      __nv_fp8_e4m3 qk; qk.__x = __ldg(k_pool + row * head_dim + d);
      __nv_fp8_e4m3 qv; qv.__x = __ldg(v_pool + row * head_dim + d);
#if defined(TF_M5_MQA_PAD)
      const int col = d + (head_dim == 256 ? d >> 5 : 0);
      smK[ti][col] = (float)qk * __ldg(ks_pool + row);
      smV[ti][col] = (float)qv * __ldg(vs_pool + row);
#else
      smK[ti][d] = (float)qk * __ldg(ks_pool + row);
      smV[ti][d] = (float)qv * __ldg(vs_pool + row);
#endif
    }
    __syncthreads();

    if (h < n_heads) {
      for (int ti = 0; ti < nt; ++ti) {
#if defined(TF_M5_MQA_PAD)
        const float* kr = smK[ti] + lane_off;
#else
        const float* kr = smK[ti] + lane * pl;
#endif
        float dot = 0.0f;
        for (int j = 0; j < pl; ++j) dot = fmaf(q[j], kr[j], dot);
        dot = warp_reduce_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
#if defined(TF_M5_MQA_PAD)
        const float* vr = smV[ti] + lane_off;
#else
        const float* vr = smV[ti] + lane * pl;
#endif
        for (int j = 0; j < pl; ++j) o[j] = fmaf(p, vr[j], o[j] * alpha);
        l = l * alpha + p;
        m = m_new;
      }
    }
    __syncthreads();
  }

  if (h < n_heads) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    __nv_bfloat16* op = out + ((int64_t)b * n_heads + h) * head_dim + lane * pl;
    for (int j = 0; j < pl; ++j) op[j] = __float2bfloat16(o[j] * inv_l);
  }
}

// Copy 1 FP8 KV + DSA indexer K token from src_pos -> dst_pos (used when Tree-2 sibling wins!).
// Grid: (1, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_mqa_copy_kv_pos(
    uint8_t* __restrict__ k_pool,
    float* __restrict__ ks_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ vs_pool,
    uint8_t* __restrict__ k_idx_pool,
    float* __restrict__ ks_idx_pool,
    int slot, int src_pos, int dst_pos, int max_seq, int head_dim, int idx_dim) {
  const int tid = threadIdx.x;
  const int64_t base_row = ml5_slot_base(slot, max_seq);
  const int64_t s_row = base_row + src_pos;
  const int64_t d_row = base_row + dst_pos;
  if (tid < head_dim) {
    k_pool[d_row * head_dim + tid] = k_pool[s_row * head_dim + tid];
    v_pool[d_row * head_dim + tid] = v_pool[s_row * head_dim + tid];
  }
  if (k_idx_pool != nullptr && tid < idx_dim) {
    k_idx_pool[d_row * idx_dim + tid] = k_idx_pool[s_row * idx_dim + tid];
  }
  if (tid == 0) {
    ks_pool[d_row] = ks_pool[s_row];
    vs_pool[d_row] = vs_pool[s_row];
    if (ks_idx_pool != nullptr) ks_idx_pool[d_row] = ks_idx_pool[s_row];
  }
}

// Exact GPU temperature + min_p + top_p sampling over BF16 logits [B, V] -> out_ids[B] (copies 4B/seq!).
__global__ void tf_ml5_sample_topp_bf16(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_ids,
    int B, int V) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const __nv_bfloat16* row = logits + (int64_t)b * V;
  const float temp = temps[b];
  const float top_p = top_ps[b];
  const float min_p = min_ps[b];
  const uint64_t seed = seeds[b];

  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];

  // Pass 1: find exact max logit and deterministic lower-ID argmax (vectorized uint4 when V%8==0).
  float max_v = -1e30f;
  int32_t max_i = 0x7fffffff;
  if ((V & 7) == 0) {
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    const int v8 = V >> 3;
    for (int i8 = tid; i8 < v8; i8 += 256) {
      const uint4 raw = __ldg(row8 + i8);
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const int base_i = i8 << 3;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(bp[q]);
        const int i0 = base_i + (q << 1);
        if (f.x > max_v || (f.x == max_v && i0 < max_i)) { max_v = f.x; max_i = i0; }
        if (f.y > max_v || (f.y == max_v && (i0 + 1) < max_i)) { max_v = f.y; max_i = i0 + 1; }
      }
    }
  } else {
    for (int i = tid; i < V; i += 256) {
      const float v = __bfloat162float(row[i]);
      if (v > max_v || (v == max_v && i < max_i)) { max_v = v; max_i = i; }
    }
  }
  s_val[tid] = max_v;
  s_idx[tid] = max_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = s_val[tid + s];
      const int32_t oi = s_idx[tid + s];
      if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
        s_val[tid] = ov;
        s_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (temp <= 0.0f) {
    if (tid == 0) out_ids[b] = s_idx[0];
    return;
  }

  const float m_logit = s_val[0];
  const int32_t m_id = s_idx[0];
  __syncthreads();
  const float inv_t = 1.0f / fmaxf(temp, 1e-5f);
  const float thresh = (min_p > 0.0f) ? (m_logit + temp * logf(min_p)) : -1e30f;

  // Determine exact nucleus cutoff `tau`: for top_p >= 0.9999f, tau = thresh;
  // for top_p < 0.9999f, exact binary search over ALL V tokens (zero modulo-256 or top-64 drop!).
  float tau = thresh;
  if (top_p < 0.9999f) {
    float loc_z = 0.0f;
    float loc_min = m_logit;
    if ((V & 7) == 0) {
      const uint4* row8 = reinterpret_cast<const uint4*>(row);
      const int v8 = V >> 3;
      for (int i8 = tid; i8 < v8; i8 += 256) {
        const uint4 raw = __ldg(row8 + i8);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __bfloat1622float2(bp[q]);
          if (f.x >= thresh) { loc_z += expf((f.x - m_logit) * inv_t); if (f.x < loc_min) loc_min = f.x; }
          if (f.y >= thresh) { loc_z += expf((f.y - m_logit) * inv_t); if (f.y < loc_min) loc_min = f.y; }
        }
      }
    } else {
      for (int i = tid; i < V; i += 256) {
        const float v = __bfloat162float(row[i]);
        if (v >= thresh) {
          loc_z += expf((v - m_logit) * inv_t);
          if (v < loc_min) loc_min = v;
        }
      }
    }
    s_val[tid] = loc_z;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) s_val[tid] += s_val[tid + s];
      __syncthreads();
    }
    const float Z = s_val[0];
    __syncthreads();
    s_val[tid] = loc_min;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s && s_val[tid + s] < s_val[tid]) s_val[tid] = s_val[tid + s];
      __syncthreads();
    }
    float lo = s_val[0];
    float hi = m_logit;
    __syncthreads();
    const float target = fminf(fmaxf(top_p, 1e-6f), 1.0f) * Z;
    // Loop invariant: mass(v >= lo) >= target holds at every step -> boundary token is never dropped.
    for (int iter = 0; iter < 24; ++iter) {
#ifdef TF_M5_TOPP_EARLY
      // Uniform bounds. Keep the 24-step reference around signed zero and subnormals.
      if (isfinite(lo) && isfinite(hi) && (lo >= 0x1p-126f || hi <= -0x1p-126f) &&
          __bfloat162float(__float2bfloat16_ru(lo)) ==
          __bfloat162float(__float2bfloat16_rd(hi))) break;
#endif
      const float mid = 0.5f * (lo + hi);
      const float cut = fmaxf(mid, thresh);
      if ((cut - m_logit) * inv_t < -128.f && Z >= target) {
        lo = mid;
        continue;
      }
      float m_sum = 0.0f;
      if ((V & 7) == 0) {
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        const int v8 = V >> 3;
        for (int i8 = tid; i8 < v8; i8 += 256) {
          const uint4 raw = __ldg(row8 + i8);
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(bp[q]);
            if (f.x >= cut) m_sum += expf((f.x - m_logit) * inv_t);
            if (f.y >= cut) m_sum += expf((f.y - m_logit) * inv_t);
          }
        }
      } else {
        for (int i = tid; i < V; i += 256) {
          const float v = __bfloat162float(row[i]);
          if (v >= cut) m_sum += expf((v - m_logit) * inv_t);
        }
      }
      s_val[tid] = m_sum;
      __syncthreads();
      for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_val[tid] += s_val[tid + s];
        __syncthreads();
      }
      if (s_val[0] >= target) {
        lo = mid;
      } else {
        hi = mid;
      }
      __syncthreads();
    }
    tau = fmaxf(thresh, lo);
  }

  // Exact Gumbel-max over all tokens in the exact nucleus/min_p set {i : row[i] >= tau}.
  float best_g = -1e30f;
  int32_t best_i = m_id;
  if ((V & 7) == 0) {
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    const int v8 = V >> 3;
    for (int i8 = tid; i8 < v8; i8 += 256) {
      const uint4 raw = __ldg(row8 + i8);
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const int base_i = i8 << 3;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(bp[q]);
        const int i0 = base_i + (q << 1);
        if (f.x >= tau) {
          const float u = ml5_u01(seed, (uint32_t)b, (uint32_t)i0);
          const float g = (f.x - m_logit) * inv_t - logf(-logf(u));
          if (g > best_g || (g == best_g && i0 < best_i)) { best_g = g; best_i = i0; }
        }
        if (f.y >= tau) {
          const float u = ml5_u01(seed, (uint32_t)b, (uint32_t)(i0 + 1));
          const float g = (f.y - m_logit) * inv_t - logf(-logf(u));
          if (g > best_g || (g == best_g && (i0 + 1) < best_i)) { best_g = g; best_i = i0 + 1; }
        }
      }
    }
  } else {
    for (int i = tid; i < V; i += 256) {
      const float v = __bfloat162float(row[i]);
      if (v >= tau) {
        const float u = ml5_u01(seed, (uint32_t)b, (uint32_t)i);
        const float g = (v - m_logit) * inv_t - logf(-logf(u));
        if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
      }
    }
  }
  s_val[tid] = best_g;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = s_val[tid + s];
      const int32_t oi = s_idx[tid + s];
      if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
        s_val[tid] = ov;
        s_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_ids[b] = s_idx[0];
}

// Exact nucleus (top_p) + min_p cutoff `tau` and exact truncated partition sum `Z_trunc = sum_{v >= tau} exp((v - max_v) * inv_t)`.
// Matches tf_ml5_sample_topp_bf16's exact 24-step (or exact BF16 early-exit) binary search invariant:
// mass(v >= lo) >= target holds at every step, and `z_lo` tracks the exact mass at `lo` with zero extra passes.
__device__ __forceinline__ void ml5_find_topp_cutoff_and_z(
    const __nv_bfloat16* __restrict__ row,
    int V,
    float max_v,
    float inv_t,
    float thresh,
    float top_p,
    float* __restrict__ sm,
    float& out_tau,
    float& out_z) {
  const int tid = threadIdx.x;
  float loc_z = 0.0f;
  float loc_min = max_v;
  if ((V & 7) == 0) {
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    const int v8 = V >> 3;
    for (int i8 = tid; i8 < v8; i8 += 256) {
      const uint4 raw = __ldg(row8 + i8);
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(bp[q]);
        if (f.x >= thresh) { loc_z += expf((f.x - max_v) * inv_t); if (f.x < loc_min) loc_min = f.x; }
        if (f.y >= thresh) { loc_z += expf((f.y - max_v) * inv_t); if (f.y < loc_min) loc_min = f.y; }
      }
    }
  } else {
    for (int i = tid; i < V; i += 256) {
      const float v = __bfloat162float(__ldg(row + i));
      if (v >= thresh) {
        loc_z += expf((v - max_v) * inv_t);
        if (v < loc_min) loc_min = v;
      }
    }
  }
  sm[tid] = loc_z;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  const float Z = sm[0];
  __syncthreads();
  if (top_p >= 0.9999f) {
    out_tau = thresh;
    out_z = Z;
    return;
  }
  sm[tid] = loc_min;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s && sm[tid + s] < sm[tid]) sm[tid] = sm[tid + s];
    __syncthreads();
  }
  float lo = sm[0];
  float hi = max_v;
  float z_lo = Z;
  __syncthreads();
  const float target = fminf(fmaxf(top_p, 1e-6f), 1.0f) * Z;
  for (int iter = 0; iter < 24; ++iter) {
#ifdef TF_M5_TOPP_EARLY
    if (isfinite(lo) && isfinite(hi) && (lo >= 0x1p-126f || hi <= -0x1p-126f) &&
        __bfloat162float(__float2bfloat16_ru(lo)) ==
        __bfloat162float(__float2bfloat16_rd(hi))) break;
#endif
    const float mid = 0.5f * (lo + hi);
    const float cut = fmaxf(mid, thresh);
    if ((cut - max_v) * inv_t < -128.f && Z >= target) {
      lo = mid;
      z_lo = Z;
      continue;
    }
    float m_sum = 0.0f;
    if ((V & 7) == 0) {
      const uint4* row8 = reinterpret_cast<const uint4*>(row);
      const int v8 = V >> 3;
      for (int i8 = tid; i8 < v8; i8 += 256) {
        const uint4 raw = __ldg(row8 + i8);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __bfloat1622float2(bp[q]);
          if (f.x >= cut) m_sum += expf((f.x - max_v) * inv_t);
          if (f.y >= cut) m_sum += expf((f.y - max_v) * inv_t);
        }
      }
    } else {
      for (int i = tid; i < V; i += 256) {
        const float v = __bfloat162float(__ldg(row + i));
        if (v >= cut) m_sum += expf((v - max_v) * inv_t);
      }
    }
    sm[tid] = m_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) sm[tid] += sm[tid + s];
      __syncthreads();
    }
    if (sm[0] >= target) {
      lo = mid;
      z_lo = sm[0];
    } else {
      hi = mid;
    }
    __syncthreads();
  }
  out_tau = fmaxf(thresh, lo);
  out_z = z_lo;
}

// Lossless GPU speculative rejection verifier for sampled MTP (1 block of 256t, B=1, supports exact temp + min_p + top_p).
__global__ void tf_ml5_mtp_verify_sample(
    const __nv_bfloat16* __restrict__ draft_logits, // [depth, V]
    const __nv_bfloat16* __restrict__ base_logits,  // [depth+1, V]
    const int32_t* __restrict__ draft_ids,          // [depth]
    float temp, float top_p, float min_p, uint64_t seed,
    int32_t* __restrict__ out_tokens,               // [depth+1]
    int32_t* __restrict__ out_n_acc,                // [1]
    int V, int depth) {
  const int tid = threadIdx.x;
  __shared__ float sm[256];
  __shared__ int32_t si[256];
  __shared__ int s_accept;
  const float inv_t = 1.0f / fmaxf(temp, 1e-5f);

  for (int k = 0; k < depth; ++k) {
    const __nv_bfloat16* bl = base_logits + (int64_t)k * V;
    const __nv_bfloat16* dl = draft_logits + (int64_t)k * V;
    const int32_t d_id = draft_ids[k];

    // Max of base (with deterministic argmax fallback) and draft logits.
    float mb = -1e30f, md = -1e30f;
    int32_t mbi = 0x7fffffff;
    for (int i = tid; i < V; i += 256) {
      const float vb = __bfloat162float(__ldg(bl + i));
      const float vd = __bfloat162float(__ldg(dl + i));
      if (vb > mb || (vb == mb && i < mbi)) { mb = vb; mbi = i; }
      md = fmaxf(md, vd);
    }
    sm[tid] = mb; si[tid] = mbi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = sm[tid + s];
        const int32_t oi = si[tid + s];
        if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
      }
      __syncthreads();
    }
    const float max_b = sm[0];
    const int32_t max_b_id = si[0];
    __syncthreads();
    sm[tid] = md; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]); __syncthreads(); }
    const float max_d = sm[0];
    __syncthreads();

    const float thresh_b = (min_p > 0.0f) ? (max_b + temp * logf(min_p)) : -1e30f;
    const float thresh_d = (min_p > 0.0f) ? (max_d + temp * logf(min_p)) : -1e30f;

    float tb = thresh_b, Zb = 0.0f;
    float td = thresh_d, Zd = 0.0f;
    ml5_find_topp_cutoff_and_z(bl, V, max_b, inv_t, thresh_b, top_p, sm, tb, Zb);
    ml5_find_topp_cutoff_and_z(dl, V, max_d, inv_t, thresh_d, top_p, sm, td, Zd);

    if (tid == 0) {
      const float vb = __bfloat162float(__ldg(bl + d_id));
      const float vd = __bfloat162float(__ldg(dl + d_id));
      const float pb = (vb >= tb && Zb > 0.0f) ? (expf((vb - max_b) * inv_t) / Zb) : 0.0f;
      const float pd = (vd >= td && Zd > 0.0f) ? (expf((vd - max_d) * inv_t) / Zd) : 0.0f;
      const float u = ml5_u01(seed, (uint32_t)k, 0x9999u);
      s_accept = (pd > 0.0f && u * pd <= pb) ? 1 : 0;
      if (s_accept) out_tokens[k] = d_id;
    }
    __syncthreads();

    if (!s_accept) {
      // Sample exact residual distribution norm(max(0, p(i) - q(i))) via Gumbel-max in log-space!
      float best_g = -1e30f;
      int32_t best_i = max_b_id;
      for (int i = tid; i < V; i += 256) {
        const float vb = __bfloat162float(__ldg(bl + i));
        const float vd = __bfloat162float(__ldg(dl + i));
        const float pb = (vb >= tb && Zb > 0.0f) ? (expf((vb - max_b) * inv_t) / Zb) : 0.0f;
        const float pd = (vd >= td && Zd > 0.0f) ? (expf((vd - max_d) * inv_t) / Zd) : 0.0f;
        const float diff = pb - pd;
        if (diff > 0.0f) {
          const float u = ml5_u01(seed, (uint32_t)(k + 16), (uint32_t)i);
          const float g = logf(diff) - logf(-logf(u));
          if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
        }
      }
      sm[tid] = best_g; si[tid] = best_i; __syncthreads();
      for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
          const float ov = sm[tid + s];
          const int32_t oi = si[tid + s];
          if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
      }
      if (tid == 0) {
        out_tokens[k] = si[0];
        out_n_acc[0] = k;
      }
      return;
    }
  }

  // All `depth` drafts accepted! Sample bonus token from base_logits[depth] with exact (temp, top_p, min_p).
  const __nv_bfloat16* bl = base_logits + (int64_t)depth * V;
  float mb = -1e30f;
  int32_t mi = 0x7fffffff;
  for (int i = tid; i < V; i += 256) {
    const float v = __bfloat162float(__ldg(bl + i));
    if (v > mb || (v == mb && i < mi)) { mb = v; mi = i; }
  }
  sm[tid] = mb; si[tid] = mi; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sm[tid + s];
      const int32_t oi = si[tid + s];
      if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
    }
    __syncthreads();
  }
  const float max_b = sm[0];
  const int32_t m_id = si[0];
  __syncthreads();
  const float thresh_b = (min_p > 0.0f) ? (max_b + temp * logf(min_p)) : -1e30f;
  float tb = thresh_b, Zb = 0.0f;
  ml5_find_topp_cutoff_and_z(bl, V, max_b, inv_t, thresh_b, top_p, sm, tb, Zb);
  float best_g = -1e30f;
  int32_t best_i = m_id;
  for (int i = tid; i < V; i += 256) {
    const float v = __bfloat162float(__ldg(bl + i));
    if (v >= tb) {
      const float u = ml5_u01(seed, 31u, (uint32_t)i);
      const float g = (v - max_b) * inv_t - logf(-logf(u));
      if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
    }
  }
  sm[tid] = best_g; si[tid] = best_i; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sm[tid + s];
      const int32_t oi = si[tid + s];
      if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_tokens[depth] = si[0];
    out_n_acc[0] = depth;
  }
}

// Added in Q31. Tokens before the first negative are accepted. A negative
// stores the one's complement of a residual sample. Only the first such
// sample (or the bonus) is ever consumed. RNG is keyed by position.
struct Ml5SampleParams {
    uint64_t seeds[4];
    float temps[4], top_ps[4], min_ps[4];
};
static_assert(sizeof(Ml5SampleParams) == 80, "param layout mismatch");
__global__ void tf_ml5_mtp_verify_sample_parallel(
    const __nv_bfloat16* __restrict__ draft_logits, // [depth, V] or step-major [depth, n, V]
    const __nv_bfloat16* __restrict__ base_logits,  // [depth+1, V]
    const int32_t* __restrict__ draft_ids,          // [depth]
    const Ml5SampleParams opts,
    int32_t* __restrict__ out_tokens,
    int V, int depth, int step_major) {
  const int sidx = blockIdx.y;
  const int k = blockIdx.x;
  if (sidx >= 4 || k > depth || opts.temps[sidx] <= 0.0f) return;
  const float temp=opts.temps[sidx], top_p=opts.top_ps[sidx], min_p=opts.min_ps[sidx];
  const uint64_t seed=opts.seeds[sidx];
  base_logits += sidx*(int64_t)(depth+1)*V;
  draft_ids += sidx*(depth+1);
  out_tokens += sidx*(depth+1);
  const int tid = threadIdx.x;
  __shared__ float sm[256];
  __shared__ int32_t si[256];
  __shared__ int s_accept;
  const float inv_t = 1.0f / fmaxf(temp, 1e-5f);

  if (k < depth) {
    const __nv_bfloat16* bl = base_logits + (int64_t)k * V;
    const int draft_row = step_major ? (k * (int)gridDim.y + sidx) : (sidx * depth + k);
    const __nv_bfloat16* dl = draft_logits + (int64_t)draft_row * V;
    const int32_t d_id = draft_ids[k];

    // Max of base (with deterministic argmax fallback) and draft logits (vectorized uint4).
    float mb = -1e30f, md = -1e30f;
    int32_t mbi = 0x7fffffff;
    if ((V & 7) == 0) {
      const uint4* bl8 = reinterpret_cast<const uint4*>(bl);
      const uint4* dl8 = reinterpret_cast<const uint4*>(dl);
      const int v8 = V >> 3;
      for (int i8 = tid; i8 < v8; i8 += 256) {
        const uint4 rb = __ldg(bl8 + i8);
        const uint4 rd = __ldg(dl8 + i8);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&rb);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&rd);
        const int base_i = i8 << 3;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 fb = __bfloat1622float2(bp[q]);
          const float2 fd = __bfloat1622float2(dp[q]);
          const int i0 = base_i + (q << 1);
          if (fb.x > mb || (fb.x == mb && i0 < mbi)) { mb = fb.x; mbi = i0; }
          if (fb.y > mb || (fb.y == mb && (i0 + 1) < mbi)) { mb = fb.y; mbi = i0 + 1; }
          md = fmaxf(md, fmaxf(fd.x, fd.y));
        }
      }
    } else {
      for (int i = tid; i < V; i += 256) {
        const float vb = __bfloat162float(__ldg(bl + i));
        const float vd = __bfloat162float(__ldg(dl + i));
        if (vb > mb || (vb == mb && i < mbi)) { mb = vb; mbi = i; }
        md = fmaxf(md, vd);
      }
    }
    sm[tid] = mb; si[tid] = mbi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = sm[tid + s];
        const int32_t oi = si[tid + s];
        if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
      }
      __syncthreads();
    }
    const float max_b = sm[0];
    const int32_t max_b_id = si[0];
    __syncthreads();
    sm[tid] = md; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]); __syncthreads(); }
    const float max_d = sm[0];
    __syncthreads();

    const float thresh_b = (min_p > 0.0f) ? (max_b + temp * logf(min_p)) : -1e30f;
    const float thresh_d = (min_p > 0.0f) ? (max_d + temp * logf(min_p)) : -1e30f;

    float tb = thresh_b, Zb = 0.0f;
    float td = thresh_d, Zd = 0.0f;
    ml5_find_topp_cutoff_and_z(bl, V, max_b, inv_t, thresh_b, top_p, sm, tb, Zb);
    ml5_find_topp_cutoff_and_z(dl, V, max_d, inv_t, thresh_d, top_p, sm, td, Zd);

    if (tid == 0) {
      const float vb = __bfloat162float(__ldg(bl + d_id));
      const float vd = __bfloat162float(__ldg(dl + d_id));
      const float pb = (vb >= tb && Zb > 0.0f) ? (expf((vb - max_b) * inv_t) / Zb) : 0.0f;
      const float pd = (vd >= td && Zd > 0.0f) ? (expf((vd - max_d) * inv_t) / Zd) : 0.0f;
      const float u = ml5_u01(seed, (uint32_t)k, 0x9999u);
      s_accept = (pd > 0.0f && u * pd <= pb) ? 1 : 0;
      if (s_accept) out_tokens[k] = d_id;
    }
    __syncthreads();

    if (!s_accept) {
      // Sample exact residual distribution norm(max(0, p(i) - q(i))) via Gumbel-max in log-space!
      float best_g = -1e30f;
      int32_t best_i = max_b_id;
      for (int i = tid; i < V; i += 256) {
        const float vb = __bfloat162float(__ldg(bl + i));
        const float vd = __bfloat162float(__ldg(dl + i));
        const float pb = (vb >= tb && Zb > 0.0f) ? (expf((vb - max_b) * inv_t) / Zb) : 0.0f;
        const float pd = (vd >= td && Zd > 0.0f) ? (expf((vd - max_d) * inv_t) / Zd) : 0.0f;
        const float diff = pb - pd;
        if (diff > 0.0f) {
          const float u = ml5_u01(seed, (uint32_t)(k + 16), (uint32_t)i);
          const float g = logf(diff) - logf(-logf(u));
          if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
        }
      }
      sm[tid] = best_g; si[tid] = best_i; __syncthreads();
      for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
          const float ov = sm[tid + s];
          const int32_t oi = si[tid + s];
          if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
      }
      if (tid == 0) {
        out_tokens[k] = ~si[0];
      }
    }
    return;
  }

  // Only used when all drafts accepted. Sample bonus token from base_logits[depth] with exact (temp, top_p, min_p).
  const __nv_bfloat16* bl = base_logits + (int64_t)depth * V;
  float mb = -1e30f;
  int32_t mi = 0x7fffffff;
  for (int i = tid; i < V; i += 256) {
    const float v = __bfloat162float(__ldg(bl + i));
    if (v > mb || (v == mb && i < mi)) { mb = v; mi = i; }
  }
  sm[tid] = mb; si[tid] = mi; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sm[tid + s];
      const int32_t oi = si[tid + s];
      if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
    }
    __syncthreads();
  }
  const float max_b = sm[0];
  const int32_t m_id = si[0];
  __syncthreads();
  const float thresh_b = (min_p > 0.0f) ? (max_b + temp * logf(min_p)) : -1e30f;
  float tb = thresh_b, Zb = 0.0f;
  ml5_find_topp_cutoff_and_z(bl, V, max_b, inv_t, thresh_b, top_p, sm, tb, Zb);
  float best_g = -1e30f;
  int32_t best_i = m_id;
  for (int i = tid; i < V; i += 256) {
    const float v = __bfloat162float(__ldg(bl + i));
    if (v >= tb) {
      const float u = ml5_u01(seed, 31u, (uint32_t)i);
      const float g = (v - max_b) * inv_t - logf(-logf(u));
      if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
    }
  }
  sm[tid] = best_g; si[tid] = best_i; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sm[tid + s];
      const int32_t oi = si[tid + s];
      if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_tokens[depth] = si[0];
  }
}

// Batched (S <= 4, grid={S,1,1}) lossless GPU speculative rejection verifier for sampled MTP!
// draft_logits is interleaved [k * S + seq, V]; base_logits is contiguous [seq * (depth+1) + k, V];
// draft_ids is interleaved [k * S + seq]; out_tokens is [seq * (depth+1) + k]; out_n_acc is [seq].
__global__ void tf_ml5_mtp_verify_sample_batch(
    const __nv_bfloat16* __restrict__ draft_logits,
    const __nv_bfloat16* __restrict__ base_logits,
    const int32_t* __restrict__ draft_ids,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_n_acc,
    int S, int V, int depth) {
  const int seq = blockIdx.x;
  if (seq >= S) return;
  const int tid = threadIdx.x;
  __shared__ float sm[256];
  __shared__ int32_t si[256];
  __shared__ int s_accept;

  const float temp = temps[seq];
  const float top_p = top_ps[seq];
  const float min_p = min_ps[seq];
  const uint64_t seed = seeds[seq];
  const float inv_t = 1.0f / fmaxf(temp, 1e-5f);
  const int vk = depth + 1;
  int32_t* seq_out = out_tokens + seq * vk;

  for (int k = 0; k < depth; ++k) {
    const __nv_bfloat16* bl = base_logits + (int64_t)(seq * vk + k) * V;
    const __nv_bfloat16* dl = draft_logits + (int64_t)(k * S + seq) * V;
    const int32_t d_id = draft_ids[k * S + seq];

    float mb = -1e30f, md = -1e30f;
    int32_t mbi = 0x7fffffff;
    if ((V & 7) == 0) {
      const uint4* bl8 = reinterpret_cast<const uint4*>(bl);
      const uint4* dl8 = reinterpret_cast<const uint4*>(dl);
      const int v8 = V >> 3;
      for (int i8 = tid; i8 < v8; i8 += 256) {
        const uint4 rb = __ldg(bl8 + i8);
        const uint4 rd = __ldg(dl8 + i8);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&rb);
        const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&rd);
        const int base_i = i8 << 3;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 fb = __bfloat1622float2(pb[q]);
          const float2 fd = __bfloat1622float2(pd[q]);
          const int i0 = base_i + (q << 1);
          if (fb.x > mb || (fb.x == mb && i0 < mbi)) { mb = fb.x; mbi = i0; }
          if (fb.y > mb || (fb.y == mb && (i0 + 1) < mbi)) { mb = fb.y; mbi = i0 + 1; }
          md = fmaxf(md, fmaxf(fd.x, fd.y));
        }
      }
    } else {
      for (int i = tid; i < V; i += 256) {
        const float vb = __bfloat162float(__ldg(bl + i));
        const float vd = __bfloat162float(__ldg(dl + i));
        if (vb > mb || (vb == mb && i < mbi)) { mb = vb; mbi = i; }
        md = fmaxf(md, vd);
      }
    }
    sm[tid] = mb; si[tid] = mbi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = sm[tid + s];
        const int32_t oi = si[tid + s];
        if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
      }
      __syncthreads();
    }
    const float max_b = sm[0];
    const int32_t max_b_id = si[0];
    __syncthreads();
    sm[tid] = md; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]); __syncthreads(); }
    const float max_d = sm[0];
    __syncthreads();

    const float thresh_b = (min_p > 0.0f) ? (max_b + temp * logf(min_p)) : -1e30f;
    const float thresh_d = (min_p > 0.0f) ? (max_d + temp * logf(min_p)) : -1e30f;
    float tb = thresh_b, Zb = 0.0f;
    float td = thresh_d, Zd = 0.0f;
    ml5_find_topp_cutoff_and_z(bl, V, max_b, inv_t, thresh_b, top_p, sm, tb, Zb);
    ml5_find_topp_cutoff_and_z(dl, V, max_d, inv_t, thresh_d, top_p, sm, td, Zd);

    if (tid == 0) {
      const float vb = __bfloat162float(__ldg(bl + d_id));
      const float vd = __bfloat162float(__ldg(dl + d_id));
      const float pb = (vb >= tb && Zb > 0.0f) ? (expf((vb - max_b) * inv_t) / Zb) : 0.0f;
      const float pd = (vd >= td && Zd > 0.0f) ? (expf((vd - max_d) * inv_t) / Zd) : 0.0f;
      const float u = ml5_u01(seed, (uint32_t)k, 0x9999u);
      s_accept = (pd > 0.0f && u * pd <= pb) ? 1 : 0;
      if (s_accept) seq_out[k] = d_id;
    }
    __syncthreads();

    if (!s_accept) {
      float best_g = -1e30f;
      int32_t best_i = max_b_id;
      for (int i = tid; i < V; i += 256) {
        const float vb = __bfloat162float(__ldg(bl + i));
        const float vd = __bfloat162float(__ldg(dl + i));
        const float pb = (vb >= tb && Zb > 0.0f) ? (expf((vb - max_b) * inv_t) / Zb) : 0.0f;
        const float pd = (vd >= td && Zd > 0.0f) ? (expf((vd - max_d) * inv_t) / Zd) : 0.0f;
        const float diff = pb - pd;
        if (diff > 0.0f) {
          const float u = ml5_u01(seed, (uint32_t)(k + 16), (uint32_t)i);
          const float g = logf(diff) - logf(-logf(u));
          if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
        }
      }
      sm[tid] = best_g; si[tid] = best_i; __syncthreads();
      for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
          const float ov = sm[tid + s];
          const int32_t oi = si[tid + s];
          if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
      }
      if (tid == 0) {
        seq_out[k] = si[0];
        out_n_acc[seq] = k;
      }
      return;
    }
  }

  // All `depth` drafts accepted -> sample bonus token from base_logits[seq * vk + depth]
  const __nv_bfloat16* bl = base_logits + (int64_t)(seq * vk + depth) * V;
  float mb = -1e30f;
  int32_t mi = 0x7fffffff;
  for (int i = tid; i < V; i += 256) {
    const float v = __bfloat162float(__ldg(bl + i));
    if (v > mb || (v == mb && i < mi)) { mb = v; mi = i; }
  }
  sm[tid] = mb; si[tid] = mi; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sm[tid + s];
      const int32_t oi = si[tid + s];
      if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
    }
    __syncthreads();
  }
  const float max_b = sm[0];
  const int32_t m_id = si[0];
  __syncthreads();
  const float thresh_b = (min_p > 0.0f) ? (max_b + temp * logf(min_p)) : -1e30f;
  float tb = thresh_b, Zb = 0.0f;
  ml5_find_topp_cutoff_and_z(bl, V, max_b, inv_t, thresh_b, top_p, sm, tb, Zb);
  float best_g = -1e30f;
  int32_t best_i = m_id;
  for (int i = tid; i < V; i += 256) {
    const float v = __bfloat162float(__ldg(bl + i));
    if (v >= tb) {
      const float u = ml5_u01(seed, 31u, (uint32_t)i);
      const float g = (v - max_b) * inv_t - logf(-logf(u));
      if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
    }
  }
  sm[tid] = best_g; si[tid] = best_i; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sm[tid + s];
      const int32_t oi = si[tid + s];
      if (ov > sm[tid] || (ov == sm[tid] && oi < si[tid])) { sm[tid] = ov; si[tid] = oi; }
    }
    __syncthreads();
  }
  if (tid == 0) {
    seq_out[depth] = si[0];
    out_n_acc[seq] = depth;
  }
}

}  // extern "C"
