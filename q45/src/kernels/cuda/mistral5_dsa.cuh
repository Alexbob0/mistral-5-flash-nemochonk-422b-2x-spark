// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
// Mistral 5 Flash DeepSeek Sparse Attention (DSA) Lightning Indexer CUDA kernels.
// Supports up to 1M context with 0-spill sm_121 compilation, CUDA Graph capture safety,
// and 100% deterministic TP=2 Top-K selection via 4-pass 8-bit Radix Select + recency tie-break.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

extern "C" {

// Batched FP8 E4M3 KV + DSA indexer K cache write into slot pools.
// Grid: (B, 1, 1), Block: 256.
__global__ void tf_ml5_kv_idx_write_fp8_batch(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ k_idx,
    uint8_t* __restrict__ k_pool,
    float* __restrict__ ks_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ vs_pool,
    uint8_t* __restrict__ k_idx_pool,
    float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int head_dim, int idx_dim) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const int sl = slot_ids[b];
  const int pos = positions[b];
  const int64_t row = ml5_slot_base(sl, max_seq) + pos;

  __shared__ float sk[256];
  __shared__ float sv[256];
  __shared__ float si[256];

  const float kv = (tid < head_dim) ? __bfloat162float(k[(int64_t)b * head_dim + tid]) : 0.0f;
  const float vv = (tid < head_dim) ? __bfloat162float(v[(int64_t)b * head_dim + tid]) : 0.0f;
  const float iv = (tid < idx_dim) ? __bfloat162float(k_idx[(int64_t)b * idx_dim + tid]) : 0.0f;
  sk[tid] = fabsf(kv);
  sv[tid] = fabsf(vv);
  si[tid] = fabsf(iv);
  __syncthreads();

  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      sk[tid] = fmaxf(sk[tid], sk[tid + s]);
      sv[tid] = fmaxf(sv[tid], sv[tid + s]);
      si[tid] = fmaxf(si[tid], si[tid + s]);
    }
    __syncthreads();
  }

  const float ks = (sk[0] > 0.0f) ? (sk[0] / 448.0f) : 1.0f;
  const float vs = (sv[0] > 0.0f) ? (sv[0] / 448.0f) : 1.0f;
  const float is = (si[0] > 0.0f) ? (si[0] / 448.0f) : 1.0f;
  if (tid == 0) {
    ks_pool[row] = ks;
    vs_pool[row] = vs;
    ks_idx_pool[row] = is;
  }
  if (tid < head_dim) {
    __nv_fp8_e4m3 qk(fminf(fmaxf(kv / ks, -448.0f), 448.0f));
    __nv_fp8_e4m3 qv(fminf(fmaxf(vv / vs, -448.0f), 448.0f));
    k_pool[row * head_dim + tid] = qk.__x;
    v_pool[row * head_dim + tid] = qv.__x;
  }
  if (tid < idx_dim) {
    __nv_fp8_e4m3 qi(fminf(fmaxf(iv / is, -448.0f), 448.0f));
    k_idx_pool[row * idx_dim + tid] = qi.__x;
  }
}

// Lightning Indexer causal scoring over FP8 k_idx_pool:
//   S[r_local, t] = sum_{h=0..n_heads-1} w_idx[r, h] * ReLU(dot(q_idx[r, h], k_idx[t]) * ks_idx[t])
// Supports n_heads <= 8 and idx_dim == 128. Early-exits when pos < topk (CUDA Graph safe).
// Grid: (min((max_seq + 255) / 256, 512), row_cnt, 1), Block: 256.
__device__ __forceinline__ void ml5_single_score(int r_local,
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk) {
  if (r_local >= row_cnt) return;
  const int r = row_offset + r_local;
  const int pos = positions[r];
  if (pos < topk) return;
  const int t_start = blockIdx.x * 256 + threadIdx.x;
  if (blockIdx.x * 256 > pos) return;

  const int sl = slot_ids[r];
  const int64_t sl_base = ml5_slot_base(sl, max_seq);
  const int nh = (n_heads <= 8) ? n_heads : 8;

  __shared__ float qs[8][128];
  __shared__ float ws[8];

  const __nv_bfloat16* q_row = q_idx + (int64_t)r * n_heads * 128;
  for (int idx = threadIdx.x; idx < nh * 128; idx += 256) {
    qs[idx >> 7][idx & 127] = __bfloat162float(__ldg(q_row + idx));
  }
  if (threadIdx.x < nh) {
    ws[threadIdx.x] = __ldg(w_idx + (int64_t)r * n_heads + threadIdx.x);
  }
  __syncthreads();

  const int stride = gridDim.x * 256;
  float* out_row = scores_out + (int64_t)r_local * max_seq;

  for (int t = t_start; t <= pos; t += stride) {
    const int64_t k_row = sl_base + t;
    const float ks = __ldg(ks_idx_pool + k_row);
    const uint4* kp = reinterpret_cast<const uint4*>(k_idx_pool + k_row * 128);

    float dot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint4 raw = __ldg(kp + c);
      const uint8_t* bp = reinterpret_cast<const uint8_t*>(&raw);
      const int d0 = c * 16;
      float kv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        __nv_fp8_e4m3 qk;
        qk.__x = bp[i];
        kv[i] = (float)qk;
      }
      for (int h = 0; h < nh; ++h) {
        const float* qh = qs[h] + d0;
        float acc = dot[h];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc = fmaf(qh[i], kv[i], acc);
        dot[h] = acc;
      }
    }

    float score = 0.0f;
    for (int h = 0; h < nh; ++h) {
      const float d_val = dot[h] * ks;
      if (d_val > 0.0f) score = fmaf(ws[h], d_val, score);
    }
    out_row[t] = score;
  }
}

__global__ void __launch_bounds__(256) tf_ml5_dsa_index_score_fp8(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk) {
  ml5_single_score(blockIdx.y, q_idx, w_idx, k_idx_pool, ks_idx_pool, slot_ids, positions, scores_out,
      row_offset, row_cnt, max_seq, n_heads, topk);
}

} // extern "C"

template<int NQ>
__device__ __forceinline__ void ml5_multi_score(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk) {
  const int base = blockIdx.y * NQ;
  if (base >= row_cnt) return;
  const int first = base + row_offset;
  // Defensive check for graph replay. The host already routes multi-sequence batches to NQ=1.
  bool uniform_slot = true;
#pragma unroll
  for (int j = 1; j < NQ; ++j)
    if (base + j < row_cnt && slot_ids[first + j] != slot_ids[first]) uniform_slot = false;
  if (!uniform_slot || n_heads != 8) {
    for (int j = 0; j < NQ && base + j < row_cnt; ++j) {
      ml5_single_score(base + j, q_idx, w_idx, k_idx_pool, ks_idx_pool, slot_ids, positions, scores_out,
      row_offset, row_cnt, max_seq, n_heads, topk);
      __syncthreads();
    }
    return;
  }
  const int tid = threadIdx.x;
  int p[NQ], last = -1;
#pragma unroll
  for (int j=0; j<NQ; ++j) {
    p[j] = base+j < row_cnt ? positions[first+j] : -1;
    last = max(last,p[j]);
  }
  if (last < topk || blockIdx.x * 256 > last) return;
  const int64_t slot = ml5_slot_base(slot_ids[first], max_seq);
  __shared__ float qs[NQ][8][128], ws[NQ][8];
#pragma unroll
  for (int j=0; j<NQ; ++j) {
    if (p[j] < topk) continue;
    for (int i=tid; i<1024; i+=256)
      qs[j][i/128][i%128] = __bfloat162float(__ldg(q_idx+(int64_t)(first+j)*1024+i));
    if (tid<8) ws[j][tid] = __ldg(w_idx+(int64_t)(first+j)*8+tid);
  }
  __syncthreads();
  for (int t = blockIdx.x*256+tid; t<=last; t+=gridDim.x*256) {
    const float scale = __ldg(ks_idx_pool+slot+t);
    const uint4* kp = reinterpret_cast<const uint4*>(k_idx_pool+(slot+t)*128);
    bool active[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) active[j] = p[j] >= topk && t <= p[j];
    float dot[NQ][8] = {};
#pragma unroll
    for (int c=0; c<8; ++c) {
      const uint4 raw = __ldg(kp+c);
      const uint8_t* bp = reinterpret_cast<const uint8_t*>(&raw);
      float kv[16];
#pragma unroll
      for (int i=0; i<16; ++i) {
        __nv_fp8_e4m3 v;
        v.__x=bp[i];
        kv[i]=(float)v;
      }
#pragma unroll
      for (int j=0; j<NQ; ++j) {
        if (!active[j]) continue;
#pragma unroll
        for (int h=0; h<8; ++h) {
          float acc=dot[j][h];
#pragma unroll
          for (int i=0; i<16; ++i) acc=fmaf(qs[j][h][16*c+i],kv[i],acc);
          dot[j][h]=acc;
        }
      }
    }
#pragma unroll
    for (int j=0; j<NQ; ++j) {
      if (!active[j]) continue;
      float score=0.f;
#pragma unroll
      for (int h=0; h<8; ++h) {
        const float d=dot[j][h]*scale;
        if (d>0.f) score=fmaf(ws[j][h],d,score);
      }
      scores_out[(int64_t)(base+j)*max_seq+t]=score;
    }
  }
}

extern "C" {
__global__ void __launch_bounds__(256) tf_ml5_dsa_index_score_fp8_nq2(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk) {
  ml5_multi_score<2>(q_idx, w_idx, k_idx_pool, ks_idx_pool, slot_ids, positions, scores_out,
      row_offset, row_cnt, max_seq, n_heads, topk);
}

__global__ void __launch_bounds__(256) tf_ml5_dsa_index_score_fp8_nq4(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk) {
  ml5_multi_score<4>(q_idx, w_idx, k_idx_pool, ks_idx_pool, slot_ids, positions, scores_out,
      row_offset, row_cnt, max_seq, n_heads, topk);
}

// FP8 Tensor Core (m16n8k32) DSA indexer scoring: 8 queries x 8 heads = 64 M-rows, BN=64 keys/step!
// Grid: (grid_x, (row_cnt + 7) / 8, 1), Block: 256 (8 warps = 4 M-tiles x 2 N-halves of 32 keys).
__global__ void __launch_bounds__(256) tf_ml5_dsa_index_score_tc_fp8(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk) {
  const int base = blockIdx.y * 8;
  if (base >= row_cnt) return;
  const int first = base + row_offset;
  bool uniform_slot = true;
#pragma unroll
  for (int j = 1; j < 8; ++j)
    if (base + j < row_cnt && slot_ids[first + j] != slot_ids[first]) uniform_slot = false;
  if (!uniform_slot || n_heads != 8) {
    for (int j = 0; j < 8 && base + j < row_cnt; ++j) {
      ml5_single_score(base + j, q_idx, w_idx, k_idx_pool, ks_idx_pool, slot_ids, positions, scores_out,
          row_offset, row_cnt, max_seq, n_heads, topk);
      __syncthreads();
    }
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;    // 0..7 == head h!
  const int tid4 = lane & 3;  // 0..3 == key pair!

  int p[8];
  int last = -1;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    p[j] = (base + j < row_cnt) ? positions[first + j] : -1;
    last = max(last, p[j]);
  }
  if (last < topk || blockIdx.x * 64 > last) return;
  const int64_t slot = ml5_slot_base(slot_ids[first], max_seq);

  __shared__ uint32_t sQ[64][33];
  __shared__ float sWQ[64];
  __shared__ uint32_t sK[64][33];
  __shared__ float sKs[64];

  for (int row = warp; row < 64; row += 8) {
    const int j = row >> 3;
    const int h = row & 7;
    if (p[j] >= topk) {
      const __nv_bfloat16* qp = q_idx + (int64_t)(first + j) * 1024 + h * 128;
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(qp) + lane);
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(p2[0]);
      const float2 f1 = __bfloat1622float2(p2[1]);
      float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      const float scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
      const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
      __nv_fp8_e4m3 e0(f0.x * inv_s), e1(f0.y * inv_s), e2(f1.x * inv_s), e3(f1.y * inv_s);
      sQ[row][lane] = (uint32_t)e0.__x | ((uint32_t)e1.__x << 8) | ((uint32_t)e2.__x << 16) | ((uint32_t)e3.__x << 24);
      if (lane == 0) sWQ[row] = __ldg(w_idx + (int64_t)(first + j) * 8 + h) * scale;
    } else {
      sQ[row][lane] = 0u;
      if (lane == 0) sWQ[row] = 0.0f;
    }
  }
  __syncthreads();

  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int q0 = wm * 2;
  const int q1 = wm * 2 + 1;
  const int p0 = p[q0], p1 = p[q1];
  const float wq0 = sWQ[q0 * 8 + g];
  const float wq1 = sWQ[q1 * 8 + g];

  uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    a0[ks] = sQ[q0 * 8 + g][ks * 8 + tid4];
    a1[ks] = sQ[q1 * 8 + g][ks * 8 + tid4];
    a2[ks] = sQ[q0 * 8 + g][ks * 8 + tid4 + 4];
    a3[ks] = sQ[q1 * 8 + g][ks * 8 + tid4 + 4];
  }

  for (int t0 = blockIdx.x * 64; t0 <= last; t0 += gridDim.x * 64) {
    const int k_u4 = tid & 7;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_row = kh * 32 + (tid >> 3);
      const int tk = t0 + k_row;
      if (tk <= last) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(k_idx_pool + (slot + tk) * 128) + k_u4);
        sK[k_row][k_u4 * 4 + 0] = raw.x;
        sK[k_row][k_u4 * 4 + 1] = raw.y;
        sK[k_row][k_u4 * 4 + 2] = raw.z;
        sK[k_row][k_u4 * 4 + 3] = raw.w;
        if (k_u4 == 0) sKs[k_row] = __ldg(ks_idx_pool + slot + tk);
      } else {
        sK[k_row][k_u4 * 4 + 0] = 0u;
        sK[k_row][k_u4 * 4 + 1] = 0u;
        sK[k_row][k_u4 * 4 + 2] = 0u;
        sK[k_row][k_u4 * 4 + 3] = 0u;
        if (k_u4 == 0) sKs[k_row] = 0.0f;
      }
    }
    __syncthreads();

#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int k_off = wn * 32 + nb * 16;
      float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
      float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;
      const int kn0 = k_off + g;
      const int kn1 = k_off + 8 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t b00 = sK[kn0][ks * 8 + tid4];
        const uint32_t b01 = sK[kn0][ks * 8 + tid4 + 4];
        asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
          : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
          : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b00), "r"(b01));
        const uint32_t b10 = sK[kn1][ks * 8 + tid4];
        const uint32_t b11 = sK[kn1][ks * 8 + tid4 + 4];
        asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
          : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
          : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b10), "r"(b11));
      }

      float s00 = (d00 > 0.f) ? (d00 * wq0) : 0.f;
      float s01 = (d01 > 0.f) ? (d01 * wq0) : 0.f;
      float s02 = (d02 > 0.f) ? (d02 * wq1) : 0.f;
      float s03 = (d03 > 0.f) ? (d03 * wq1) : 0.f;
      float s10 = (d10 > 0.f) ? (d10 * wq0) : 0.f;
      float s11 = (d11 > 0.f) ? (d11 * wq0) : 0.f;
      float s12 = (d12 > 0.f) ? (d12 * wq1) : 0.f;
      float s13 = (d13 > 0.f) ? (d13 * wq1) : 0.f;
#pragma unroll
      for (int off = 4; off <= 16; off <<= 1) {
        s00 += __shfl_xor_sync(0xffffffffu, s00, off);
        s01 += __shfl_xor_sync(0xffffffffu, s01, off);
        s02 += __shfl_xor_sync(0xffffffffu, s02, off);
        s03 += __shfl_xor_sync(0xffffffffu, s03, off);
        s10 += __shfl_xor_sync(0xffffffffu, s10, off);
        s11 += __shfl_xor_sync(0xffffffffu, s11, off);
        s12 += __shfl_xor_sync(0xffffffffu, s12, off);
        s13 += __shfl_xor_sync(0xffffffffu, s13, off);
      }

      if (g == 0) {
        const int k0a = k_off + tid4 * 2;
        const int k0b = k0a + 1;
        const int k1a = k0a + 8;
        const int k1b = k1a + 1;
        const int t0a = t0 + k0a, t0b = t0 + k0b;
        const int t1a = t0 + k1a, t1b = t0 + k1b;
        const float ks0a = sKs[k0a], ks0b = sKs[k0b];
        const float ks1a = sKs[k1a], ks1b = sKs[k1b];
        if (p0 >= topk) {
          if (t0a <= p0) scores_out[(int64_t)(base + q0) * max_seq + t0a] = s00 * ks0a;
          if (t0b <= p0) scores_out[(int64_t)(base + q0) * max_seq + t0b] = s01 * ks0b;
          if (t1a <= p0) scores_out[(int64_t)(base + q0) * max_seq + t1a] = s10 * ks1a;
          if (t1b <= p0) scores_out[(int64_t)(base + q0) * max_seq + t1b] = s11 * ks1b;
        }
        if (p1 >= topk) {
          if (t0a <= p1) scores_out[(int64_t)(base + q1) * max_seq + t0a] = s02 * ks0a;
          if (t0b <= p1) scores_out[(int64_t)(base + q1) * max_seq + t0b] = s03 * ks0b;
          if (t1a <= p1) scores_out[(int64_t)(base + q1) * max_seq + t1a] = s12 * ks1a;
          if (t1b <= p1) scores_out[(int64_t)(base + q1) * max_seq + t1b] = s13 * ks1b;
        }
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ uint32_t ml5_f32_to_ordered_u32(float f) {
  if (!isfinite(f)) f = (f > 0.0f) ? 3.4028234e38f : -3.4028234e38f;
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exact deterministic Top-K selection over causal scores[0..pos] via 4-pass 8-bit Radix Select.
// Tie-breaks strictly by recency (largest t first), guaranteeing bit-identical Top-K across TP ranks.
// Early-exits when pos < topk (CUDA Graph safe).
// Grid: (row_cnt, 1, 1), Block: 512 (16 warps).
__global__ void __launch_bounds__(512) q11_old_tf_ml5_dsa_topk_select(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ topk_out,
    int row_offset, int row_cnt, int max_seq, int topk) {
  const int r_local = blockIdx.x;
  if (r_local >= row_cnt) return;
  const int r = row_offset + r_local;
  const int pos = positions[r];
  if (pos < topk) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* scores = scores_in + (int64_t)r_local * max_seq;
  int32_t* out = topk_out + (int64_t)r * topk;

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_warp_cnt[16];
  __shared__ uint32_t s_warp_off[16];
  __shared__ uint32_t s_total;

  uint32_t prefix = 0u;
  uint32_t mask = 0u;
  uint32_t rem = (uint32_t)topk;

  // Wider radix bins inspired by TensorFold v1.4.7, PR #10647.
  // Keep all 32 key bits and the original deterministic emission below.
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
    const uint32_t bins = pass == 2 ? 1024u : 2048u;
    const uint32_t digit_mask = bins - 1;
    for (uint32_t bin = tid; bin < bins; bin += 512) s_hist[bin] = 0;
    __syncthreads();

    const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const int n4 = aligned ? ((pos + 1) / 4) : 0;
    const float4* scores4 = reinterpret_cast<const float4*>(scores);
    for (int j = tid; j < n4; j += 512) {
      const float4 f = __ldg(scores4 + j);
      const uint32_t keys[4] = {ml5_f32_to_ordered_u32(f.x),
                                ml5_f32_to_ordered_u32(f.y),
                                ml5_f32_to_ordered_u32(f.z),
                                ml5_f32_to_ordered_u32(f.w)};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t key = keys[k];
        if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & digit_mask], 1u);
      }
    }
    for (int j = 4 * n4 + tid; j <= pos; j += 512) {
      const uint32_t key = ml5_f32_to_ordered_u32(__ldg(scores + j));
      if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & digit_mask], 1u);
    }
    __syncthreads();

    // Each thread searches a descending group of 2 or 4 bins.
    const uint32_t per_thread = bins / 512;
    const uint32_t hi = bins - 1u - tid * per_thread;
    uint32_t count = 0;
    for (uint32_t j = 0; j < per_thread; ++j) count += s_hist[hi - j];
    uint32_t scan = count;
    for (int offset = 1; offset < 32; offset *= 2) {
      const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, offset);
      if (lane >= offset) scan += prev;
    }
    if (lane == 31) s_warp_cnt[warp] = scan;
    __syncthreads();
    uint32_t before = scan - count;
    for (int w = 0; w < warp; ++w) before += s_warp_cnt[w];
    if (before < rem && before + count >= rem) {
      for (uint32_t j = 0; j < per_thread; ++j) {
        const uint32_t value = s_hist[hi - j];
        if (before + value >= rem) {
          s_prefix = prefix | ((hi - j) << shift);
          s_rem = rem - before;
          break;
        }
        before += value;
      }
    }
    __syncthreads();
    prefix = s_prefix;
    rem = s_rem;
    mask |= digit_mask << shift;
    __syncthreads();
  }

  const uint32_t thresh = prefix;
#if defined(TF_M5_DSA_SINGLE_PASS)
  // Scan consecutive groups of 64 keys per warp in reverse chronological
  // order. Pack greater and equal counts into two independent 16-bit lanes.
  // At most 1024 items contribute, so the low half never carries.
  const uint32_t gt_count = (uint32_t)topk - rem;
  uint32_t left = gt_count, filled = 0;
  constexpr int V = 2;
  constexpr int span = 512 * V;
  for (int base = (pos / span) * span; base >= 0; base -= span) {
    const int first = base + span - 1 - warp * (32 * V) - lane;
    uint32_t masks[V], packed = 0;
    const uint32_t lower = (1u << lane) - 1u;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
      const int t = first - i * 32;
      const uint32_t key = t <= pos ? ml5_f32_to_ordered_u32(__ldg(scores + t)) : 0u;
      const bool gt = t <= pos && key > thresh;
      const bool eq = t <= pos && key == thresh && filled < rem;
      const uint32_t bg = __ballot_sync(0xffffffffu, gt);
      const uint32_t be = __ballot_sync(0xffffffffu, eq);
      // Each position is either strictly above or tied, never both.
      masks[i] = gt ? 0x80000000u | ((packed & 65535u) + __popc(bg & lower))
                    : eq ? 0x40000000u | ((packed >> 16) + __popc(be & lower)) : 0u;
      packed += __popc(bg) + (__popc(be) << 16);
    }
    if (lane == 0) s_warp_cnt[warp] = packed;
    __syncthreads();
    if (warp == 0) {
      const uint32_t n = lane < 16 ? s_warp_cnt[lane] : 0u;
      uint32_t scan = n;
      #pragma unroll
      for (int step = 1; step < 16; step *= 2) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, step);
        if (lane >= step) scan += prev;
      }
      if (lane < 16) s_warp_off[lane] = scan - n;
      if (lane == 15) s_total = scan;
    }
    __syncthreads();
    const uint32_t before = s_warp_off[warp], total = s_total;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
      const uint32_t at = masks[i] & 65535u;
      if (masks[i] >> 31) {
        out[left - 1 - (before & 65535u) - at] = first - i * 32;
      } else if (masks[i]) {
        const uint32_t tie = filled + (before >> 16) + at;
        if (tie < rem) out[gt_count + tie] = first - i * 32;
      }
    }
    left -= total & 65535u;
    filled += total >> 16;
    __syncthreads();
    if (!left && filled >= rem) break;
  }
#else
  uint32_t written = 0u;

  // Sub-pass A: deterministically emit all strictly greater keys (t ascending for KV cache locality).
  for (int t_base = 0; t_base <= pos; t_base += 512) {
    const int t = t_base + tid;
    const bool hit = (t <= pos) && (ml5_f32_to_ordered_u32(__ldg(scores + t)) > thresh);
    const uint32_t ballot = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) s_warp_cnt[warp] = (uint32_t)__popc(ballot);
    __syncthreads();
    if (tid == 0) {
      uint32_t sum = 0u;
      for (int w = 0; w < 16; ++w) {
        s_warp_off[w] = sum;
        sum += s_warp_cnt[w];
      }
      s_total = sum;
    }
    __syncthreads();
    if (hit) {
      const uint32_t lane_rank = (uint32_t)__popc(ballot & ((1u << lane) - 1u));
      const uint32_t idx = written + s_warp_off[warp] + lane_rank;
      if (idx < (uint32_t)topk) out[idx] = t;
    }
    written += s_total;
    __syncthreads();
  }

  // Sub-pass B: deterministically fill remaining slots with ties (key == thresh), most recent t first!
  if (written < (uint32_t)topk) {
    const int last_chunk = (pos / 512) * 512;
    for (int t_base = last_chunk; t_base >= 0 && written < (uint32_t)topk; t_base -= 512) {
      // Reverse tid within chunk so larger t gets smaller rank (strict recency priority).
      const int t = t_base + (511 - tid);
      const bool hit = (t <= pos) && (ml5_f32_to_ordered_u32(__ldg(scores + t)) == thresh);
      const uint32_t ballot = __ballot_sync(0xffffffffu, hit);
      if (lane == 0) s_warp_cnt[warp] = (uint32_t)__popc(ballot);
      __syncthreads();
      if (tid == 0) {
        uint32_t sum = 0u;
        for (int w = 0; w < 16; ++w) {
          s_warp_off[w] = sum;
          sum += s_warp_cnt[w];
        }
        s_total = sum;
      }
      __syncthreads();
      if (hit) {
        const uint32_t lane_rank = (uint32_t)__popc(ballot & ((1u << lane) - 1u));
        const uint32_t idx = written + s_warp_off[warp] + lane_rank;
        if (idx < (uint32_t)topk) out[idx] = t;
      }
      written += s_total;
      __syncthreads();
    }
  }
#endif
}

} // extern "C"
