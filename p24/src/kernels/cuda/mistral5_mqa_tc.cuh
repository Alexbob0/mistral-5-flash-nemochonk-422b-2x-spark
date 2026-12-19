// Tensor Core (mma.sync.m16n8k16) Flash-MQA FP8 Sparse Attention prefill kernel (16 heads x head_dim 256).
#pragma once

extern "C" {

// 2-query, 16-head, head_dim-256 Flash-MQA with FP8 KV -> BF16 TC MMA (grid=(B+1)/2, block=128).
// A warp owns one query and one half of the 256 output dims; both warps of a query compute the same
// 16x16 score tile over all 256 dims, so their softmax state is identical. The caller must check 16 x 256.
__global__ void __launch_bounds__(128) tf_ml5_sparse_mqa_fp8_tc(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ vs_pool,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int topk, float scale) {
  constexpr int BKV = 16;
  const int b0 = blockIdx.x * 2;
  if (b0 >= B) return;
  const int nb = (B - b0 < 2) ? (B - b0) : 2;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2; // 0..7
  const int tg = lane & 3;   // 0..3

  const int qi = warp >> 1;      // 0 or 1 (which query in the pair)
  const int d_half = warp & 1;   // 0: output dims 0..127, 1: dims 128..255
  const int b = b0 + qi;
  const bool active = (qi < nb);

  constexpr int HD = 256;
  constexpr int NH = 16;
  __shared__ __nv_bfloat16 smQ[2 * NH][HD];
  __shared__ __nv_bfloat16 smK[BKV][HD];
  __shared__ __nv_bfloat16 smVT[HD][BKV + 2];

  // Cooperatively load Q for b0 (rows 0..15) and b1 (rows 16..31) into smQ, 8 bf16 per load.
  for (int idx = tid; idx < nb * NH * (HD / 8); idx += 128) {
    const int row = idx >> 5;          // 0..31
    const int c8 = (idx & 31) * 8;     // 0..248 step 8
    const int qb = b0 + (row >> 4);
    const int qh = row & 15;
    *reinterpret_cast<uint4*>(&smQ[row][c8]) =
        __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)qb * n_heads + qh) * HD + c8));
  }
  __syncthreads();

  const int sl = slot_ids[b0];
  const int p_first = positions[b0];
  const int p_last = positions[b0 + nb - 1];
  const int seq_last = p_last + 1;
  const int start_min = (p_first + 1 <= topk) ? 0 : (p_first + 1 - topk);
  const int64_t sl_base = (int64_t)sl * max_seq;

  const int my_pos = active ? positions[b] : -1;
  const int my_lo = (my_pos + 1 <= topk) ? 0 : (my_pos + 1 - topk);
  const int my_hi = my_pos;

  // Output accumulators O[16 heads, 128 dims of this warp's half] = 16 N-tiles x 4 floats in registers.
  float o[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d) { o[d][0] = 0.f; o[d][1] = 0.f; o[d][2] = 0.f; o[d][3] = 0.f; }
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f, l1 = 0.0f;

  const int q_row0 = qi * NH + gid;
  const int q_row1 = q_row0 + 8;

  for (int t0 = start_min; t0 < seq_last; t0 += BKV) {
    const int nt = (seq_last - t0 < BKV) ? (seq_last - t0) : BKV;
    // Load nt x 256 FP8 K into smK[BKV][256] and FP8 V transposed into smVT[256][BKV+2].
    for (int idx = tid; idx < BKV * HD; idx += 128) {
      const int ti = idx >> 8;
      const int d = idx & (HD - 1);
      if (ti < nt) {
        const int64_t row = sl_base + t0 + ti;
        __nv_fp8_e4m3 qk; qk.__x = __ldg(k_pool + row * HD + d);
        __nv_fp8_e4m3 qv; qv.__x = __ldg(v_pool + row * HD + d);
        smK[ti][d] = __float2bfloat16((float)qk * __ldg(ks_pool + row));
        smVT[d][ti] = __float2bfloat16((float)qv * __ldg(vs_pool + row));
      } else {
        smK[ti][d] = __float2bfloat16(0.0f);
        smVT[d][ti] = __float2bfloat16(0.0f);
      }
    }
    __syncthreads();

    if (active) {
      // 1. S[16, 16] = Q[16, 256] @ K[16, 256]^T via 2 N-tiles x 16 K-steps of mma.sync.m16n8k16.
      float s[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
#pragma unroll 2
      for (int k0 = 0; k0 < HD; k0 += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[q_row0][k0 + tg * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[q_row1][k0 + tg * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[q_row0][k0 + 8 + tg * 2]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[q_row1][k0 + 8 + tg * 2]);
#pragma unroll
        for (int nt_i = 0; nt_i < 2; ++nt_i) {
          const int kr = nt_i * 8 + gid;
          const uint32_t b0_r = *reinterpret_cast<const uint32_t*>(&smK[kr][k0 + tg * 2]);
          const uint32_t b1_r = *reinterpret_cast<const uint32_t*>(&smK[kr][k0 + 8 + tg * 2]);
          ml5_mma_m16n8k16_bf16(s[nt_i][0], s[nt_i][1], s[nt_i][2], s[nt_i][3], a0, a1, a2, a3, b0_r, b1_r);
        }
      }

      // 2. Apply scale + causal/window mask and exact warp-group (4-lane) online softmax.
      float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
      for (int nt_i = 0; nt_i < 2; ++nt_i) {
        const int kv0 = t0 + nt_i * 8 + tg * 2;
        const int kv1 = kv0 + 1;
        const bool ok0 = (kv0 < t0 + nt) && (kv0 >= my_lo) && (kv0 <= my_hi);
        const bool ok1 = (kv1 < t0 + nt) && (kv1 >= my_lo) && (kv1 <= my_hi);
        s[nt_i][0] = ok0 ? (s[nt_i][0] * scale) : -1e30f;
        s[nt_i][1] = ok1 ? (s[nt_i][1] * scale) : -1e30f;
        s[nt_i][2] = ok0 ? (s[nt_i][2] * scale) : -1e30f;
        s[nt_i][3] = ok1 ? (s[nt_i][3] * scale) : -1e30f;
        rmax0 = fmaxf(rmax0, fmaxf(s[nt_i][0], s[nt_i][1]));
        rmax1 = fmaxf(rmax1, fmaxf(s[nt_i][2], s[nt_i][3]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

      const float m0_new = fmaxf(m0, rmax0);
      const float m1_new = fmaxf(m1, rmax1);
      const float alpha0 = (m0 > -1e29f) ? expf(m0 - m0_new) : 0.0f;
      const float alpha1 = (m1 > -1e29f) ? expf(m1 - m1_new) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        o[d][0] *= alpha0; o[d][1] *= alpha0;
        o[d][2] *= alpha1; o[d][3] *= alpha1;
      }

      const float p00 = (s[0][0] > -1e29f) ? expf(s[0][0] - m0_new) : 0.0f;
      const float p01 = (s[0][1] > -1e29f) ? expf(s[0][1] - m0_new) : 0.0f;
      const float p02 = (s[0][2] > -1e29f) ? expf(s[0][2] - m1_new) : 0.0f;
      const float p03 = (s[0][3] > -1e29f) ? expf(s[0][3] - m1_new) : 0.0f;
      const float p10 = (s[1][0] > -1e29f) ? expf(s[1][0] - m0_new) : 0.0f;
      const float p11 = (s[1][1] > -1e29f) ? expf(s[1][1] - m0_new) : 0.0f;
      const float p12 = (s[1][2] > -1e29f) ? expf(s[1][2] - m1_new) : 0.0f;
      const float p13 = (s[1][3] > -1e29f) ? expf(s[1][3] - m1_new) : 0.0f;

      float psum0 = p00 + p01 + p10 + p11;
      float psum1 = p02 + p03 + p12 + p13;
      psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
      psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
      psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
      psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
      l0 = l0 * alpha0 + psum0;
      l1 = l1 * alpha1 + psum1;
      m0 = m0_new;
      m1 = m1_new;

      const uint32_t pa0 = ml5_pack_bf16x2(p00, p01);
      const uint32_t pa1 = ml5_pack_bf16x2(p02, p03);
      const uint32_t pa2 = ml5_pack_bf16x2(p10, p11);
      const uint32_t pa3 = ml5_pack_bf16x2(p12, p13);

      // 3. O[16, 128] += P[16, 16] @ V[16, this half's 128 dims] via 16 N-tiles x 1 K-step of mma.sync.m16n8k16.
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const int dr = d_half * 128 + d * 8 + gid;
        const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&smVT[dr][tg * 2]);
        const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&smVT[dr][8 + tg * 2]);
        ml5_mma_m16n8k16_bf16(o[d][0], o[d][1], o[d][2], o[d][3], pa0, pa1, pa2, pa3, vb0, vb1);
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int h0 = gid;
    const int h1 = gid + 8;
    __nv_bfloat16* op0 = out + ((int64_t)b * n_heads + h0) * HD + d_half * 128;
    __nv_bfloat16* op1 = out + ((int64_t)b * n_heads + h1) * HD + d_half * 128;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int col = d * 8 + tg * 2;
      op0[col] = __float2bfloat16(o[d][0] * inv0);
      op0[col + 1] = __float2bfloat16(o[d][1] * inv0);
      op1[col] = __float2bfloat16(o[d][2] * inv1);
      op1[col + 1] = __float2bfloat16(o[d][3] * inv1);
    }
  }
}

}  // extern "C"

// Indexed DSA Sparse Flash-MQA Tensor Core (mma.sync.m16n8k16 BF16, 16 heads x head_dim 256).
// 1 query per block (grid=(B,1,1), block=128 = 4 warps x 64 output dims/warp, ~25 KiB smem).
// Supports BOTH DSA topk_indices (when seq_len > topk) AND exact causal window (when seq_len <= topk).
template<int Producers>
__device__ __forceinline__ void ml5_indexed_body(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ vs_pool,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int topk, float scale) {
  constexpr int BKV = 16;
  constexpr int HD = 256;
  constexpr int NH = 16;
  static_assert(Producers == 1 || Producers == 2 || Producers == 4);
  constexpr int Copies = Producers == 4 ? 1 : Producers;
  __shared__ uint4 smP[Copies][32];
  __shared__ float4 smState[Copies][8];
  const int b = blockIdx.x;
  if (b >= B) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3 -> owns output dims [warp*64 .. warp*64+63]
  const int lane = tid & 31;
  const int gid = lane >> 2;   // 0..7
  const int tg = lane & 3;     // 0..3

  __shared__ __align__(16) __nv_bfloat16 smQ[NH][HD+8];
  __shared__ __align__(16) __nv_bfloat16 smK[BKV][HD+8];
  __shared__ __align__(16) __nv_bfloat16 smVT[HD][BKV + 2];
  __shared__ int32_t sm_kv_pos[BKV];

  // Cooperatively load Q[b, 0..15, 0..255] via 512 uint4 loads (4/thread).
  for (int idx = tid; idx < NH * (HD / 8); idx += 128) {
    const int qh = idx >> 5;
    const int c8 = (idx & 31) * 8;
    *reinterpret_cast<uint4*>(&smQ[qh][c8]) =
        __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)b * n_heads + qh) * HD + c8));
  }

  const int sl = slot_ids[b];
  const int my_pos = positions[b];
  const int seq_len = my_pos + 1;
  const bool use_idx = (topk_indices != nullptr && seq_len > topk);
  const int num_active = (seq_len <= topk) ? seq_len : topk;
  const int start_pos = (seq_len <= topk) ? 0 : (seq_len - topk);
  const int32_t* b_idx = use_idx ? (topk_indices + (int64_t)b * topk) : nullptr;
  const int64_t sl_base = (int64_t)sl * max_seq;
  __syncthreads();

  // Each warp holds 8 N-tiles x 4 floats = 32 accumulators (64 output dims).
  float o[8][4];
#pragma unroll
  for (int d = 0; d < 8; ++d) { o[d][0] = 0.f; o[d][1] = 0.f; o[d][2] = 0.f; o[d][3] = 0.f; }
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f, l1 = 0.0f;

  const int q_row0 = gid;
  const int q_row1 = gid + 8;

  for (int t0 = 0; t0 < num_active; t0 += BKV) {
    const int nt = (num_active - t0 < BKV) ? (num_active - t0) : BKV;
    if (tid < BKV) {
      if (tid < nt) {
        const int kp = use_idx ? __ldg(b_idx + t0 + tid) : (start_pos + t0 + tid);
        sm_kv_pos[tid] = (kp >= 0 && kp <= my_pos && kp < max_seq) ? kp : -1;
      } else {
        sm_kv_pos[tid] = -1;
      }
    }
    __syncthreads();

    // Vectorized 4-byte FP8 load of BKV x 256 K and V (1024 uint32_t loads / 128 threads = 8/thread).
    for (int idx = tid; idx < BKV * (HD / 4); idx += 128) {
      const int ti = idx >> 6;
      const int d4 = (idx & 63) << 2;
      const int kp = sm_kv_pos[ti];
      if (kp >= 0) {
        const int64_t row = sl_base + kp;
        const float ks = __ldg(ks_pool + row);
        const float vs = __ldg(vs_pool + row);
        const uint32_t rk = __ldg(reinterpret_cast<const uint32_t*>(k_pool + row * HD + d4));
        const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(v_pool + row * HD + d4));
        __nv_fp8_e4m3 k0, k1, k2, k3, v0, v1, v2, v3;
        k0.__x = static_cast<uint8_t>(rk);
        k1.__x = static_cast<uint8_t>(rk >> 8);
        k2.__x = static_cast<uint8_t>(rk >> 16);
        k3.__x = static_cast<uint8_t>(rk >> 24);
        v0.__x = static_cast<uint8_t>(rv);
        v1.__x = static_cast<uint8_t>(rv >> 8);
        v2.__x = static_cast<uint8_t>(rv >> 16);
        v3.__x = static_cast<uint8_t>(rv >> 24);
        *reinterpret_cast<__nv_bfloat162*>(&smK[ti][d4]) = __floats2bfloat162_rn((float)k0 * ks, (float)k1 * ks);
        *reinterpret_cast<__nv_bfloat162*>(&smK[ti][d4 + 2]) = __floats2bfloat162_rn((float)k2 * ks, (float)k3 * ks);
        smVT[d4][ti] = __float2bfloat16((float)v0 * vs);
        smVT[d4 + 1][ti] = __float2bfloat16((float)v1 * vs);
        smVT[d4 + 2][ti] = __float2bfloat16((float)v2 * vs);
        smVT[d4 + 3][ti] = __float2bfloat16((float)v3 * vs);
      } else {
        *reinterpret_cast<uint64_t*>(&smK[ti][d4]) = 0ull;
        smVT[d4][ti] = __float2bfloat16(0.0f);
        smVT[d4 + 1][ti] = __float2bfloat16(0.0f);
        smVT[d4 + 2][ti] = __float2bfloat16(0.0f);
        smVT[d4 + 3][ti] = __float2bfloat16(0.0f);
      }
    }
    __syncthreads();

    float alpha0, alpha1;
    uint32_t pa0, pa1, pa2, pa3;
    if (warp < Producers) {
      // 1. S[16, 16] = Q[16, 256] @ K[16, 256]^T via 2 N-tiles x 16 K-steps of mma.sync.m16n8k16.
      float s[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
#pragma unroll 2
      for (int k0 = 0; k0 < HD; k0 += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[q_row0][k0 + tg * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[q_row1][k0 + tg * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[q_row0][k0 + 8 + tg * 2]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[q_row1][k0 + 8 + tg * 2]);
#pragma unroll
        for (int nt_i = 0; nt_i < 2; ++nt_i) {
          const int kr = nt_i * 8 + gid;
          const uint32_t b0_r = *reinterpret_cast<const uint32_t*>(&smK[kr][k0 + tg * 2]);
          const uint32_t b1_r = *reinterpret_cast<const uint32_t*>(&smK[kr][k0 + 8 + tg * 2]);
          ml5_mma_m16n8k16_bf16(s[nt_i][0], s[nt_i][1], s[nt_i][2], s[nt_i][3], a0, a1, a2, a3, b0_r, b1_r);
        }
      }

      // 2. Apply scale + validity mask and exact 4-lane warp-group online softmax.
      float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
      for (int nt_i = 0; nt_i < 2; ++nt_i) {
        const int idx0 = nt_i * 8 + tg * 2;
        const bool ok0 = (sm_kv_pos[idx0] >= 0);
        const bool ok1 = (sm_kv_pos[idx0 + 1] >= 0);
        s[nt_i][0] = ok0 ? (s[nt_i][0] * scale) : -1e30f;
        s[nt_i][1] = ok1 ? (s[nt_i][1] * scale) : -1e30f;
        s[nt_i][2] = ok0 ? (s[nt_i][2] * scale) : -1e30f;
        s[nt_i][3] = ok1 ? (s[nt_i][3] * scale) : -1e30f;
        rmax0 = fmaxf(rmax0, fmaxf(s[nt_i][0], s[nt_i][1]));
        rmax1 = fmaxf(rmax1, fmaxf(s[nt_i][2], s[nt_i][3]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

      const float m0_new = fmaxf(m0, rmax0);
      const float m1_new = fmaxf(m1, rmax1);
      alpha0 = (m0 > -1e29f) ? expf(m0 - m0_new) : 0.0f;
      alpha1 = (m1 > -1e29f) ? expf(m1 - m1_new) : 0.0f;
      const float p00 = (s[0][0] > -1e29f) ? expf(s[0][0] - m0_new) : 0.0f;
      const float p01 = (s[0][1] > -1e29f) ? expf(s[0][1] - m0_new) : 0.0f;
      const float p02 = (s[0][2] > -1e29f) ? expf(s[0][2] - m1_new) : 0.0f;
      const float p03 = (s[0][3] > -1e29f) ? expf(s[0][3] - m1_new) : 0.0f;
      const float p10 = (s[1][0] > -1e29f) ? expf(s[1][0] - m0_new) : 0.0f;
      const float p11 = (s[1][1] > -1e29f) ? expf(s[1][1] - m0_new) : 0.0f;
      const float p12 = (s[1][2] > -1e29f) ? expf(s[1][2] - m1_new) : 0.0f;
      const float p13 = (s[1][3] > -1e29f) ? expf(s[1][3] - m1_new) : 0.0f;

      float psum0 = p00 + p01 + p10 + p11;
      float psum1 = p02 + p03 + p12 + p13;
      psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
      psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
      psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
      psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
      l0 = l0 * alpha0 + psum0;
      l1 = l1 * alpha1 + psum1;
      m0 = m0_new;
      m1 = m1_new;

      pa0 = ml5_pack_bf16x2(p00, p01);
      pa1 = ml5_pack_bf16x2(p02, p03);
      pa2 = ml5_pack_bf16x2(p10, p11);
      pa3 = ml5_pack_bf16x2(p12, p13);

      if constexpr (Producers < 4) {
        smP[warp][lane] = make_uint4(pa0, pa1, pa2, pa3);
        if (tg == 0) smState[warp][gid] = make_float4(alpha0, alpha1, l0, l1);
      }
    }
    if constexpr (Producers < 4) {
      __syncthreads();
      if (warp >= Producers) {
        const uint4 p = smP[warp % Producers][lane];
        const float4 state = smState[warp % Producers][gid];
        pa0 = p.x; pa1 = p.y; pa2 = p.z; pa3 = p.w;
        alpha0 = state.x; alpha1 = state.y; l0 = state.z; l1 = state.w;
      }
    }
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      o[d][0] *= alpha0; o[d][1] *= alpha0;
      o[d][2] *= alpha1; o[d][3] *= alpha1;
    }

    // 3. O[16, 64] += P[16, 16] @ V[16, this warp's 64 dims] via 8 N-tiles of mma.sync.m16n8k16.
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int dr = warp * 64 + d * 8 + gid;
      const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&smVT[dr][tg * 2]);
      const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&smVT[dr][8 + tg * 2]);
      ml5_mma_m16n8k16_bf16(o[d][0], o[d][1], o[d][2], o[d][3], pa0, pa1, pa2, pa3, vb0, vb1);
    }
    __syncthreads();
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int h0 = gid;
  const int h1 = gid + 8;
  __nv_bfloat16* op0 = out + ((int64_t)b * n_heads + h0) * HD + warp * 64;
  __nv_bfloat16* op1 = out + ((int64_t)b * n_heads + h1) * HD + warp * 64;
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    const int col = d * 8 + tg * 2;
    op0[col] = __float2bfloat16(o[d][0] * inv0);
    op0[col + 1] = __float2bfloat16(o[d][1] * inv0);
    op1[col] = __float2bfloat16(o[d][2] * inv1);
    op1[col + 1] = __float2bfloat16(o[d][3] * inv1);
  }
}


extern "C" __global__ void __launch_bounds__(128) tf_ml5_sparse_mqa_fp8_tc_indexed(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ vs_pool,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int topk, float scale) {
  ml5_indexed_body<4>(Q, k_pool, ks_pool, v_pool, vs_pool, topk_indices, out, slot_ids,
                         positions, B, max_seq, n_heads, topk, scale);
}

extern "C" __global__ void __launch_bounds__(128) tf_ml5_sparse_mqa_fp8_tc_indexed_pair(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ vs_pool,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int topk, float scale) {
  ml5_indexed_body<2>(Q, k_pool, ks_pool, v_pool, vs_pool, topk_indices, out, slot_ids,
                         positions, B, max_seq, n_heads, topk, scale);
}

extern "C" __global__ void __launch_bounds__(128) tf_ml5_sparse_mqa_fp8_tc_indexed_single(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ vs_pool,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int topk, float scale) {
  ml5_indexed_body<1>(Q, k_pool, ks_pool, v_pool, vs_pool, topk_indices, out, slot_ids,
                         positions, B, max_seq, n_heads, topk, scale);
}
// One CTA handles all 16 heads for this query. Each warp processes heads w
// and w+8 against the same K/V tile. FP32x2 keeps independent accumulators.
// XOR 16,8,4,2,1 replicates lane zero's reduction tree for finite scores.
// Also accept the older two-CTA launch by making blockIdx.x==1 a no-op.
extern "C" __global__ __launch_bounds__(256) void tf_ml5_mqa_strict(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ topk_indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int head_dim, int topk, float scale, int sib_last) {
  constexpr int tile = 8;
  const int b=blockIdx.y, lane=threadIdx.x%32, w=threadIdx.x/32, h=w;
  if (blockIdx.x || b>=B || n_heads!=16 || head_dim!=256 || sib_last) return;
  const int first = (b*16+h)*256 + lane*8;
  const int p=positions[b], count=min(topk,p+1);
  const int64_t base=int64_t(slot_ids[b])*max_seq;
  __shared__ float K[tile][8][32], V[tile][8][32];
  float2 q[8],o[8]={};
#pragma unroll
  for (int j=0;j<8;j++) q[j]=make_float2(__bfloat162float(Q[first+j]),__bfloat162float(Q[first+8*256+j]));
  float2 m={-1e30f,-1e30f},l={};
  for(int t=0;t<count;t+=tile) {
    const int nt=min(tile,count-t);
#pragma unroll
    for(int i=w;i<tile;i+=8) {
      if(i<nt){
        const int pos=p>=topk?topk_indices[b*topk+t+i]:t+i;
        const int64_t row=base+pos;
        const float ks=ks_pool[row],vs=vs_pool[row];
        const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
        const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
#pragma unroll
        for (int j=0;j<8;j+=2) {
          const uint16_t ka=(j<4?rk.x:rk.y)>>((j%4)*8);
          const uint16_t va=(j<4?rv.x:rv.y)>>((j%4)*8);
          const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
          const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(va,__NV_E4M3));
          K[i][j][lane]=ak.x*ks;
          K[i][j+1][lane]=ak.y*ks;
          V[i][j][lane]=av.x*vs;
          V[i][j+1][lane]=av.y*vs;
        }
      }
    }
    __syncthreads();
#pragma unroll 4
    for(int i=0;i<nt;i++){
      float2 dot={};
#pragma unroll
      for(int j=0;j<8;j++){
        float k=K[i][j][lane];
        dot=__ffma2_rn(q[j],make_float2(k,k),dot);
      }
      float2 score;
#pragma unroll
      for(int d=16;d>0;d>>=1){
        float2 r={__shfl_xor_sync(0xffffffffu,dot.x,d),__shfl_xor_sync(0xffffffffu,dot.y,d)};
        dot=__fadd2_rn(dot,r);
      }
      score.x=dot.x*scale;
      score.y=dot.y*scale;
      float2 nm={fmaxf(m.x,score.x),fmaxf(m.y,score.y)};
      float2 alpha={expf(m.x-nm.x),expf(m.y-nm.y)};
      float2 prob={expf(score.x-nm.x),expf(score.y-nm.y)};
#pragma unroll
      for(int j=0;j<8;j++){
        float v=V[i][j][lane];
        o[j]=__ffma2_rn(prob,make_float2(v,v),__fmul2_rn(o[j],alpha));
      }
      l=__ffma2_rn(l,alpha,prob);
      m=nm;
    }
    __syncthreads();
  }
  float2 inv={l.x>0?1.f/l.x:0.f,l.y>0?1.f/l.y:0.f};
#pragma unroll
  for(int j=0;j<8;j++){
    out[first+j]=__float2bfloat16(o[j].x*inv.x);
    out[first+8*256+j]=__float2bfloat16(o[j].y*inv.y);
  }
}

// Four warps share the K/V tile. Each warp covers w, w+4, w+8, w+12.
// Paired shared loads retain the original per-head FP32 operation order.
// Grid (1,B,1), block (128,1,1). Only for indexed, non-sibling prefill.
extern "C" __global__ __launch_bounds__(128) void tf_ml5_mqa_strict_quad(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ topk_indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    int B, int max_seq, int n_heads, int head_dim, int topk, float scale, int sib_last) {
  constexpr int tile = 8;
  const int b=blockIdx.y, lane=threadIdx.x%32, w=threadIdx.x/32, h=w;
  if (blockIdx.x || b>=B || n_heads!=16 || head_dim!=256 || sib_last) return;
  const int first = (b*16+h)*256 + lane*8;
  const int p=positions[b], count=min(topk,p+1);
  const int64_t base=int64_t(slot_ids[b])*max_seq;
  __shared__ float2 K[tile][4][32], V[tile][4][32];
  float2 q[2][8],o[2][8]={};
#pragma unroll
  for(int z=0;z<2;z++) {
#pragma unroll
    for(int j=0;j<8;j++) q[z][j]=make_float2(__bfloat162float(Q[first+z*4*256+j]),__bfloat162float(Q[first+(8+z*4)*256+j]));
  }
  float2 m[2], l[2]={};
#pragma unroll
  for(int z=0;z<2;z++) m[z]=make_float2(-1e30f,-1e30f);
  for(int t=0;t<count;t+=tile) {
    const int nt=min(tile,count-t);
#pragma unroll
    for(int i=w;i<tile;i+=4) {
      if(i<nt){
        const int pos=p>=topk?topk_indices[b*topk+t+i]:t+i;
        const int64_t row=base+pos;
        const float ks=ks_pool[row],vs=vs_pool[row];
        const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
        const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
#pragma unroll
        for (int j=0;j<8;j+=2) {
          const uint16_t ka=(j<4?rk.x:rk.y)>>((j%4)*8);
          const uint16_t va=(j<4?rv.x:rv.y)>>((j%4)*8);
          const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
          const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(va,__NV_E4M3));
          K[i][j/2][lane]=__fmul2_rn(ak,make_float2(ks,ks));
          V[i][j/2][lane]=__fmul2_rn(av,make_float2(vs,vs));
        }
      }
    }
    __syncthreads();
#pragma unroll 4
    for(int i=0;i<nt;i++){
#pragma unroll
      for(int z=0;z<2;z++) {
        float2 dot={};
#pragma unroll
        for(int j=0;j<8;j++){
          float k=(j%2)?K[i][j/2][lane].y:K[i][j/2][lane].x;
          dot=__ffma2_rn(q[z][j],make_float2(k,k),dot);
        }
        float2 score;
#pragma unroll
        for(int d=16;d>0;d>>=1){
          float2 r={__shfl_xor_sync(0xffffffffu,dot.x,d),__shfl_xor_sync(0xffffffffu,dot.y,d)};
          dot=__fadd2_rn(dot,r);
        }
        score.x=dot.x*scale;
        score.y=dot.y*scale;
        float2 nm={fmaxf(m[z].x,score.x),fmaxf(m[z].y,score.y)};
        float2 alpha={expf(m[z].x-nm.x),expf(m[z].y-nm.y)};
        float2 prob={expf(score.x-nm.x),expf(score.y-nm.y)};
#pragma unroll
        for(int j=0;j<8;j++){
          float v=(j%2)?V[i][j/2][lane].y:V[i][j/2][lane].x;
          o[z][j]=__ffma2_rn(prob,make_float2(v,v),__fmul2_rn(o[z][j],alpha));
        }
        l[z]=__ffma2_rn(l[z],alpha,prob);
        m[z]=nm;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for(int z=0;z<2;z++) {
    float2 inv={l[z].x>0?1.f/l[z].x:0.f,l[z].y>0?1.f/l[z].y:0.f};
#pragma unroll
    for(int j=0;j<8;j++){
      out[first+z*4*256+j]=__float2bfloat16(o[z][j].x*inv.x);
      out[first+(8+z*4)*256+j]=__float2bfloat16(o[z][j].y*inv.y);
    }
  }
}

// One warp per head for very small verification batches. No shared-memory
// rendezvous. Preserve the tiled kernel's reduction and softmax order.
extern "C" __global__ __launch_bounds__(32) void tf_ml5_mqa_decode(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
  const int b=blockIdx.y, h=blockIdx.x, lane=threadIdx.x;
  if (b>=B || h>=heads || dim!=256) return;
  const int first=(b*heads+h)*256+lane*8;
  const int p=pos[b];
  const bool indexed=indices && p>=topk;
  const bool fork=sibling && !indexed && b==B-1 && B>=3;
  const int count=fork ? pos[0]+2 : min(p+1,topk);
  const int start=max(p+1-topk,0);
  const int64_t base=int64_t(slots[b])*max_seq;
  float q[8],o[8]={},m=-1e30f,l=0.f;
#pragma unroll
  for(int j=0;j<8;j++) q[j]=__bfloat162float(Q[first+j]);
#pragma unroll 4
  for(int i=0;i<count;i++){
    const int r=indexed ? indices[int64_t(b)*topk+i] : (fork && i==count-1 ? p : start+i);
    const int64_t row=base+r;
    const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
    const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
    const float ks=ks_pool[row],vs=vs_pool[row];
    float dot=0.f;
    float2 values[4];
#pragma unroll
    for(int j=0;j<4;j++) {
      const uint16_t ka=(j<2?rk.x:rk.y)>>((j%2)*16);
      const uint16_t va=(j<2?rv.x:rv.y)>>((j%2)*16);
      const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
      const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(va,__NV_E4M3));
      dot=fmaf(q[2*j],ak.x*ks,dot);
      dot=fmaf(q[2*j+1],ak.y*ks,dot);
      values[j]=__fmul2_rn(av,make_float2(vs,vs));
    }
#pragma unroll
    for(int d=16;d>0;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
    const float score=dot*scale,nm=fmaxf(m,score);
    const float a=expf(m-nm),prob=expf(score-nm);
#pragma unroll
    for(int j=0;j<4;j++) {
      o[2*j]=fmaf(prob,values[j].x,o[2*j]*a);
      o[2*j+1]=fmaf(prob,values[j].y,o[2*j+1]*a);
    }
    l=l*a+prob;
    m=nm;
  }
  const float inv=l>0.f?1.f/l:0.f;
#pragma unroll
  for(int j=0;j<8;j++) out[first+j]=__float2bfloat16(o[j]*inv);
}
