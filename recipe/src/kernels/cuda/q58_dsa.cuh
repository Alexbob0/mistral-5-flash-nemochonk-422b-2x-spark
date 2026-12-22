// Q58 Bit-Exact DSA Lightning Indexer Long-Context Kernel (>= 192K):
// q58_tf_ml5_dsa_index_score_tc_fp8_q32: 32 queries/CTA (8 warps x 4 queries/warp), 64 keys/iter.
// Reuses sQ[128][33] across both 16-query halves -> 0 extra SMEM, 0 spills, 2x less k_idx_pool DRAM traffic!
// Preserves exact bit-identical FP32 addition order (XOR 4, 8, 16) -> 100% bit-exact KL24 parity with Q45.

extern "C" {

__global__ void __launch_bounds__(256) q58_tf_ml5_dsa_index_score_tc_fp8_q32(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk) {
  const int base = blockIdx.y * 32;
  if (base >= row_cnt) return;
  const int first = base + row_offset;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tid4 = lane & 3;

  int p[32];
  int last = -1;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    p[j] = (base + j < row_cnt) ? positions[first + j] : -1;
    last = max(last, p[j]);
  }
  if (last < topk || blockIdx.x * 64 > last) return;
  const int64_t slot = ml5_slot_base(slot_ids[first], max_seq);

  __shared__ uint32_t sQ[128][33];
  __shared__ float sWQ[128];
  __shared__ uint32_t sK[64][33];
  __shared__ float sKs[64];

  auto load_half = [&](int half) {
    const int qb = half * 16;
    for (int row = warp; row < 128; row += 8) {
      const int j = qb + (row >> 3);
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
  };

  load_half(0);
  const int q0 = warp * 2, q1 = warp * 2 + 1;
  const int p0 = p[q0], p1 = p[q1];
  const float wq0 = sWQ[q0 * 8 + g], wq1 = sWQ[q1 * 8 + g];
  uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    a0[ks] = sQ[q0 * 8 + g][ks * 8 + tid4];
    a1[ks] = sQ[q1 * 8 + g][ks * 8 + tid4];
    a2[ks] = sQ[q0 * 8 + g][ks * 8 + tid4 + 4];
    a3[ks] = sQ[q1 * 8 + g][ks * 8 + tid4 + 4];
  }
  __syncthreads();

  load_half(1);
  const int q2 = 16 + warp * 2, q3 = 16 + warp * 2 + 1;
  const int p2 = p[q2], p3 = p[q3];
  const float wq2 = sWQ[(warp * 2) * 8 + g], wq3 = sWQ[(warp * 2 + 1) * 8 + g];
  uint32_t c0[4], c1[4], c2[4], c3[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    c0[ks] = sQ[(warp * 2) * 8 + g][ks * 8 + tid4];
    c1[ks] = sQ[(warp * 2 + 1) * 8 + g][ks * 8 + tid4];
    c2[ks] = sQ[(warp * 2) * 8 + g][ks * 8 + tid4 + 4];
    c3[ks] = sQ[(warp * 2 + 1) * 8 + g][ks * 8 + tid4 + 4];
  }
  __syncthreads();

  const bool second = (g & 1) != 0, high = (g & 2) != 0, odd = (g & 4) != 0;
  const int posA = second ? p1 : p0, rowA = base + (second ? q1 : q0);
  const int posB = second ? p3 : p2, rowB = base + (second ? q3 : q2);

  for (int t0 = blockIdx.x * 64; t0 <= last; t0 += gridDim.x * 64) {
    const int k_u4 = tid & 7;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_row = kh * 32 + (tid >> 3);
      const int tk = t0 + k_row;
      if (tk <= last) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(k_idx_pool + (slot + tk) * 128) + k_u4);
        sK[k_row][k_u4 * 4 + 0] = raw.x; sK[k_row][k_u4 * 4 + 1] = raw.y;
        sK[k_row][k_u4 * 4 + 2] = raw.z; sK[k_row][k_u4 * 4 + 3] = raw.w;
        if (k_u4 == 0) sKs[k_row] = __ldg(ks_idx_pool + slot + tk);
      } else {
        sK[k_row][k_u4 * 4 + 0] = 0u; sK[k_row][k_u4 * 4 + 1] = 0u;
        sK[k_row][k_u4 * 4 + 2] = 0u; sK[k_row][k_u4 * 4 + 3] = 0u;
        if (k_u4 == 0) sKs[k_row] = 0.0f;
      }
    }
    __syncthreads();

#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int k_off = nb * 16;
      const int kn0 = k_off + g, kn1 = k_off + 8 + g;
      float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f, d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;
      float e00 = 0.f, e01 = 0.f, e02 = 0.f, e03 = 0.f, e10 = 0.f, e11 = 0.f, e12 = 0.f, e13 = 0.f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t b00 = sK[kn0][ks * 8 + tid4], b01 = sK[kn0][ks * 8 + tid4 + 4];
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
          : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03) : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b00), "r"(b01));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
          : "+f"(e00), "+f"(e01), "+f"(e02), "+f"(e03) : "r"(c0[ks]), "r"(c1[ks]), "r"(c2[ks]), "r"(c3[ks]), "r"(b00), "r"(b01));
        const uint32_t b10 = sK[kn1][ks * 8 + tid4], b11 = sK[kn1][ks * 8 + tid4 + 4];
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
          : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13) : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b10), "r"(b11));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
          : "+f"(e10), "+f"(e11), "+f"(e12), "+f"(e13) : "r"(c0[ks]), "r"(c1[ks]), "r"(c2[ks]), "r"(c3[ks]), "r"(b10), "r"(b11));
      }
      const int col = k_off + tid4 * 2 + int(odd) + (high ? 8 : 0);
      const float ks_val = sKs[col];
      {
        float s00 = (d00 > 0.f) ? (d00 * wq0) : 0.f, s01 = (d01 > 0.f) ? (d01 * wq0) : 0.f;
        float s02 = (d02 > 0.f) ? (d02 * wq1) : 0.f, s03 = (d03 > 0.f) ? (d03 * wq1) : 0.f;
        float s10 = (d10 > 0.f) ? (d10 * wq0) : 0.f, s11 = (d11 > 0.f) ? (d11 * wq0) : 0.f;
        float s12 = (d12 > 0.f) ? (d12 * wq1) : 0.f, s13 = (d13 > 0.f) ? (d13 * wq1) : 0.f;
        const float ra = (second ? s02 : s00) + __shfl_xor_sync(0xffffffffu, second ? s00 : s02, 4);
        const float rb = (second ? s03 : s01) + __shfl_xor_sync(0xffffffffu, second ? s01 : s03, 4);
        const float rc_ = (second ? s12 : s10) + __shfl_xor_sync(0xffffffffu, second ? s10 : s12, 4);
        const float rd = (second ? s13 : s11) + __shfl_xor_sync(0xffffffffu, second ? s11 : s13, 4);
        const float ev = (high ? rc_ : ra) + __shfl_xor_sync(0xffffffffu, high ? ra : rc_, 8);
        const float od = (high ? rd : rb) + __shfl_xor_sync(0xffffffffu, high ? rb : rd, 8);
        const float sum = (odd ? od : ev) + __shfl_xor_sync(0xffffffffu, odd ? ev : od, 16);
        if (posA >= topk && t0 + col <= posA) {
          scores_out[(int64_t)rowA * max_seq + t0 + col] = sum * ks_val;
        }
      }
      {
        float s00 = (e00 > 0.f) ? (e00 * wq2) : 0.f, s01 = (e01 > 0.f) ? (e01 * wq2) : 0.f;
        float s02 = (e02 > 0.f) ? (e02 * wq3) : 0.f, s03 = (e03 > 0.f) ? (e03 * wq3) : 0.f;
        float s10 = (e10 > 0.f) ? (e10 * wq2) : 0.f, s11 = (e11 > 0.f) ? (e11 * wq2) : 0.f;
        float s12 = (e12 > 0.f) ? (e12 * wq3) : 0.f, s13 = (e13 > 0.f) ? (e13 * wq3) : 0.f;
        const float ra = (second ? s02 : s00) + __shfl_xor_sync(0xffffffffu, second ? s00 : s02, 4);
        const float rb = (second ? s03 : s01) + __shfl_xor_sync(0xffffffffu, second ? s01 : s03, 4);
        const float rc_ = (second ? s12 : s10) + __shfl_xor_sync(0xffffffffu, second ? s10 : s12, 4);
        const float rd = (second ? s13 : s11) + __shfl_xor_sync(0xffffffffu, second ? s11 : s13, 4);
        const float ev = (high ? rc_ : ra) + __shfl_xor_sync(0xffffffffu, high ? ra : rc_, 8);
        const float od = (high ? rd : rb) + __shfl_xor_sync(0xffffffffu, high ? rb : rd, 8);
        const float sum = (odd ? od : ev) + __shfl_xor_sync(0xffffffffu, odd ? ev : od, 16);
        if (posB >= topk && t0 + col <= posB) {
          scores_out[(int64_t)rowB * max_seq + t0 + col] = sum * ks_val;
        }
      }
    }
    __syncthreads();
  }
}

} // extern "C"
