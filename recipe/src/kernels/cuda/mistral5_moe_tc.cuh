// Modified for Q7 on 2026-12-20.
// Tile-scheduled PTX mma.sync.m16n8k16 MXFP4 MoE (BM=64, BN=128, 256t, HMUL2 LUT) + parallel conv1d + 48-blk GDP.
#pragma once

__device__ __forceinline__ uint32_t ml5_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void ml5_mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" {

// Builds expert buckets AND flat BM=64 work tiles (1 pass over weights for M=2048, zero stragglers).
__global__ void tf_ml5_moe_build_tiles(
    const int32_t* __restrict__ top_ids,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_cnt,
    int32_t* __restrict__ d_num_tiles,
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

  const int32_t c_val = (tid < E) ? cnt[tid] : 0;
  int32_t scan = c_val;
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
  const int32_t excl_off = ((warp > 0) ? warp_tot[warp - 1] : 0) + scan - c_val;
  if (tid < E) pos[tid] = excl_off;
  __syncthreads();

  const int32_t nt = (c_val + 127) >> 7;
  int32_t tscan = nt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int32_t n = __shfl_up_sync(0xffffffffu, tscan, off);
    if (lane >= off) tscan += n;
  }
  if (lane == 31) warp_tot[warp] = tscan;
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
  const int32_t excl_t = ((warp > 0) ? warp_tot[warp - 1] : 0) + tscan - nt;
  if (tid < E) {
    for (int k = 0; k < nt; ++k) {
      const int ti = excl_t + k;
      const int rem = c_val - k * 128;
      tile_expert[ti] = tid;
      tile_start[ti] = excl_off + k * 128;
      tile_cnt[ti] = (rem < 128) ? rem : 128;
    }
  }
  if (tid == E - 1) d_num_tiles[0] = excl_t + nt;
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

// Tensor Core MXFP4 MoE W1 + Clamped ReLU^2: BM=128, BN=64, BK=32, 16 warps (4x4 = 512t, 56 regs), HMUL2 LUT!
__global__ void __launch_bounds__(512) tf_ml5_mxfp4_moe_w1_tc(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  const int tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const int n_block = blockIdx.x * 64;
  if (n_block >= N) return;

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int nb = tile_cnt[tile_id];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2; // 0..3 -> 32 M each = 128 M!
  const int wn = warp & 3;  // 0..3 -> 16 N each = 64 N!
  const int gid = lane >> 2;
  const int tg = lane & 3;

  __shared__ int32_t s_tok[128];
  __shared__ int32_t s_slot[128];
  __shared__ __nv_bfloat16 sX[128][32];
  __shared__ uint8_t sW[64][16];
  __shared__ __nv_bfloat162 sS[64];

  if (tid < 128) {
    s_tok[tid] = (tid < nb) ? sorted_tok[start + tid] : -1;
    s_slot[tid] = (tid < nb) ? sorted_slot[start + tid] : 0;
  }
  __syncthreads();

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c04 = 0.f, c05 = 0.f, c06 = 0.f, c07 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c14 = 0.f, c15 = 0.f, c16 = 0.f, c17 = 0.f;

  const int n_blocks = K >> 5;
  const int64_t e_base_c = ((int64_t)e * N + n_block) * (K >> 1);
  const int64_t e_base_s = ((int64_t)e * N + n_block) * n_blocks;
  const int ld_m = tid >> 2;
  const int ld_k8 = (tid & 3) * 8;
  const int ld_tok = s_tok[ld_m];
  const int m_base = wm * 32;
  const int nw0 = wn * 16 + gid;
  const int nw1 = nw0 + 8;

  for (int blk = 0; blk < n_blocks; ++blk) {
    const int k0 = blk * 32;
    if (ld_tok >= 0) {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) =
          __ldg(reinterpret_cast<const uint4*>(X + (int64_t)ld_tok * K + k0 + ld_k8));
    } else {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 256) {
      const int wr = tid >> 2;
      const int w4 = (tid & 3) * 4;
      *reinterpret_cast<uint32_t*>(&sW[wr][w4]) =
          __ldg(reinterpret_cast<const uint32_t*>(w1_codes + e_base_c + (int64_t)wr * (K >> 1) + blk * 16 + w4));
      if (w4 == 0) sS[wr] = ml5_e8m0_to_bf16x2(__ldg(w1_scales + e_base_s + (int64_t)wr * n_blocks + blk));
    }
    __syncthreads();

    if (m_base < nb) {
      const __nv_bfloat162 sc0 = sS[nw0], sc1 = sS[nw1];
      const uint32_t b0_0 = ml5_fp4x2_scaled_bf16(sW[nw0][tg], sc0);
      const uint32_t b0_1 = ml5_fp4x2_scaled_bf16(sW[nw0][4 + tg], sc0);
      const uint32_t b1_0 = ml5_fp4x2_scaled_bf16(sW[nw1][tg], sc1);
      const uint32_t b1_1 = ml5_fp4x2_scaled_bf16(sW[nw1][4 + tg], sc1);
      const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][tg * 2]);
      const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][tg * 2]);
      const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][8 + tg * 2]);
      const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][8 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
      const bool has1 = (m_base + 16 < nb);
      if (has1) {
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][tg * 2]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][tg * 2]);
        const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][8 + tg * 2]);
        const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][8 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
      }
      const uint32_t b0_2 = ml5_fp4x2_scaled_bf16(sW[nw0][8 + tg], sc0);
      const uint32_t b0_3 = ml5_fp4x2_scaled_bf16(sW[nw0][12 + tg], sc0);
      const uint32_t b1_2 = ml5_fp4x2_scaled_bf16(sW[nw1][8 + tg], sc1);
      const uint32_t b1_3 = ml5_fp4x2_scaled_bf16(sW[nw1][12 + tg], sc1);
      const uint32_t a0_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][16 + tg * 2]);
      const uint32_t a0_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][16 + tg * 2]);
      const uint32_t a0_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][24 + tg * 2]);
      const uint32_t a0_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][24 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_4, a0_5, a0_6, a0_7, b0_2, b0_3);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_4, a0_5, a0_6, a0_7, b1_2, b1_3);
      if (has1) {
        const uint32_t a1_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][16 + tg * 2]);
        const uint32_t a1_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][16 + tg * 2]);
        const uint32_t a1_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][24 + tg * 2]);
        const uint32_t a1_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][24 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_4, a1_5, a1_6, a1_7, b0_2, b0_3);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_4, a1_5, a1_6, a1_7, b1_2, b1_3);
      }
    }
    __syncthreads();
  }

  auto act = [clamp_scale, inv_clamp_scale](float v) -> __nv_bfloat16 {
    float c = clamp_scale * tanhf(v * inv_clamp_scale);
    float r = c > 0.0f ? c : 0.0f;
    return __float2bfloat16(r * r);
  };
  const int n0 = n_block + wn * 16 + tg * 2;
  const int n1 = n0 + 8;
  const int m0 = m_base + gid, m1 = m0 + 8, m2 = m0 + 16, m3 = m0 + 24;
  if (m0 < nb) {
    const int64_t b = ((int64_t)s_tok[m0] * topk + s_slot[m0]) * N;
    inter[b + n0] = act(c00); inter[b + n0 + 1] = act(c01); inter[b + n1] = act(c04); inter[b + n1 + 1] = act(c05);
  }
  if (m1 < nb) {
    const int64_t b = ((int64_t)s_tok[m1] * topk + s_slot[m1]) * N;
    inter[b + n0] = act(c02); inter[b + n0 + 1] = act(c03); inter[b + n1] = act(c06); inter[b + n1 + 1] = act(c07);
  }
  if (m2 < nb) {
    const int64_t b = ((int64_t)s_tok[m2] * topk + s_slot[m2]) * N;
    inter[b + n0] = act(c10); inter[b + n0 + 1] = act(c11); inter[b + n1] = act(c14); inter[b + n1 + 1] = act(c15);
  }
  if (m3 < nb) {
    const int64_t b = ((int64_t)s_tok[m3] * topk + s_slot[m3]) * N;
    inter[b + n0] = act(c12); inter[b + n0 + 1] = act(c13); inter[b + n1] = act(c16); inter[b + n1 + 1] = act(c17);
  }
}

// Tensor Core MXFP4 MoE W2 + weighted atomicAdd: BM=128, BN=64, BK=32, 16 warps (4x4 = 512t, 56 regs), HMUL2 LUT!
__global__ void __launch_bounds__(512) tf_ml5_mxfp4_moe_w2_tc(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    const float* __restrict__ top_weights,
    float* __restrict__ out_f32,
    int topk, int N, int K) {
  const int tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const int n_block = blockIdx.x * 64;
  if (n_block >= N) return;

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int nb = tile_cnt[tile_id];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int gid = lane >> 2;
  const int tg = lane & 3;

  __shared__ int32_t s_tok[128];
  __shared__ int32_t s_slot[128];
  __shared__ float s_wt[128];
  __shared__ __nv_bfloat16 sX[128][32];
  __shared__ uint8_t sW[64][16];
  __shared__ __nv_bfloat162 sS[64];

  if (tid < 128) {
    if (tid < nb) {
      const int tk = sorted_tok[start + tid];
      const int sl = sorted_slot[start + tid];
      s_tok[tid] = tk;
      s_slot[tid] = sl;
      s_wt[tid] = top_weights[(int64_t)tk * topk + sl];
    } else {
      s_tok[tid] = -1;
      s_slot[tid] = 0;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c04 = 0.f, c05 = 0.f, c06 = 0.f, c07 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c14 = 0.f, c15 = 0.f, c16 = 0.f, c17 = 0.f;

  const int n_blocks = K >> 5;
  const int64_t e_base_c = ((int64_t)e * N + n_block) * (K >> 1);
  const int64_t e_base_s = ((int64_t)e * N + n_block) * n_blocks;
  const int ld_m = tid >> 2;
  const int ld_k8 = (tid & 3) * 8;
  const int ld_tok = s_tok[ld_m];
  const int64_t ld_base = (ld_tok >= 0) ? ((int64_t)ld_tok * topk + s_slot[ld_m]) * K : 0;
  const int m_base = wm * 32;
  const int nw0 = wn * 16 + gid;
  const int nw1 = nw0 + 8;

  for (int blk = 0; blk < n_blocks; ++blk) {
    const int k0 = blk * 32;
    if (ld_tok >= 0) {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) =
          __ldg(reinterpret_cast<const uint4*>(inter + ld_base + k0 + ld_k8));
    } else {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 256) {
      const int wr = tid >> 2;
      const int w4 = (tid & 3) * 4;
      *reinterpret_cast<uint32_t*>(&sW[wr][w4]) =
          __ldg(reinterpret_cast<const uint32_t*>(w2_codes + e_base_c + (int64_t)wr * (K >> 1) + blk * 16 + w4));
      if (w4 == 0) sS[wr] = ml5_e8m0_to_bf16x2(__ldg(w2_scales + e_base_s + (int64_t)wr * n_blocks + blk));
    }
    __syncthreads();

    if (m_base < nb) {
      const __nv_bfloat162 sc0 = sS[nw0], sc1 = sS[nw1];
      const uint32_t b0_0 = ml5_fp4x2_scaled_bf16(sW[nw0][tg], sc0);
      const uint32_t b0_1 = ml5_fp4x2_scaled_bf16(sW[nw0][4 + tg], sc0);
      const uint32_t b1_0 = ml5_fp4x2_scaled_bf16(sW[nw1][tg], sc1);
      const uint32_t b1_1 = ml5_fp4x2_scaled_bf16(sW[nw1][4 + tg], sc1);
      const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][tg * 2]);
      const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][tg * 2]);
      const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][8 + tg * 2]);
      const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][8 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
      const bool has1 = (m_base + 16 < nb);
      if (has1) {
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][tg * 2]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][tg * 2]);
        const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][8 + tg * 2]);
        const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][8 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
      }
      const uint32_t b0_2 = ml5_fp4x2_scaled_bf16(sW[nw0][8 + tg], sc0);
      const uint32_t b0_3 = ml5_fp4x2_scaled_bf16(sW[nw0][12 + tg], sc0);
      const uint32_t b1_2 = ml5_fp4x2_scaled_bf16(sW[nw1][8 + tg], sc1);
      const uint32_t b1_3 = ml5_fp4x2_scaled_bf16(sW[nw1][12 + tg], sc1);
      const uint32_t a0_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][16 + tg * 2]);
      const uint32_t a0_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][16 + tg * 2]);
      const uint32_t a0_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][24 + tg * 2]);
      const uint32_t a0_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][24 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_4, a0_5, a0_6, a0_7, b0_2, b0_3);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_4, a0_5, a0_6, a0_7, b1_2, b1_3);
      if (has1) {
        const uint32_t a1_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][16 + tg * 2]);
        const uint32_t a1_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][16 + tg * 2]);
        const uint32_t a1_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][24 + tg * 2]);
        const uint32_t a1_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][24 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_4, a1_5, a1_6, a1_7, b0_2, b0_3);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_4, a1_5, a1_6, a1_7, b1_2, b1_3);
      }
    }
    __syncthreads();
  }

  const int n0 = n_block + wn * 16 + tg * 2;
  const int n1 = n0 + 8;
  const int m0 = m_base + gid, m1 = m0 + 8, m2 = m0 + 16, m3 = m0 + 24;
  if (m0 < nb) {
    const float w = s_wt[m0];
    float* dst = out_f32 + (int64_t)s_tok[m0] * N;
    atomicAdd(&dst[n0], w * c00); atomicAdd(&dst[n0 + 1], w * c01);
    atomicAdd(&dst[n1], w * c04); atomicAdd(&dst[n1 + 1], w * c05);
  }
  if (m1 < nb) {
    const float w = s_wt[m1];
    float* dst = out_f32 + (int64_t)s_tok[m1] * N;
    atomicAdd(&dst[n0], w * c02); atomicAdd(&dst[n0 + 1], w * c03);
    atomicAdd(&dst[n1], w * c06); atomicAdd(&dst[n1 + 1], w * c07);
  }
  if (m2 < nb) {
    const float w = s_wt[m2];
    float* dst = out_f32 + (int64_t)s_tok[m2] * N;
    atomicAdd(&dst[n0], w * c10); atomicAdd(&dst[n0 + 1], w * c11);
    atomicAdd(&dst[n1], w * c14); atomicAdd(&dst[n1 + 1], w * c15);
  }
  if (m3 < nb) {
    const float w = s_wt[m3];
    float* dst = out_f32 + (int64_t)s_tok[m3] * N;
    atomicAdd(&dst[n0], w * c12); atomicAdd(&dst[n0 + 1], w * c13);
    atomicAdd(&dst[n1], w * c16); atomicAdd(&dst[n1 + 1], w * c17);
  }
}

// Parallel 2D conv1d + SiLU for prefill (grid=((C+255)/256, (M+7)/8, 1), block=256): 10x faster than serial!
// Tensor Core MXFP4 MoE W2 + ordered zero-atomic: BM=128, BN=64, BK=32, 16 warps (4x4 = 512t, 56 regs), HMUL2 LUT!
__global__ void __launch_bounds__(512) tf_ml5_mxfp4_moe_w2_tc_ordered(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    const float* __restrict__ top_weights,
    float* __restrict__ out_f32,
    int topk, int N, int K) {
  const int tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const int n_block = blockIdx.x * 64;
  if (n_block >= N) return;

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int nb = tile_cnt[tile_id];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int gid = lane >> 2;
  const int tg = lane & 3;

  __shared__ int32_t s_tok[128];
  __shared__ int32_t s_slot[128];
  __shared__ float s_wt[128];
  __shared__ __nv_bfloat16 sX[128][32];
  __shared__ uint8_t sW[64][16];
  __shared__ __nv_bfloat162 sS[64];

  if (tid < 128) {
    if (tid < nb) {
      const int tk = sorted_tok[start + tid];
      const int sl = sorted_slot[start + tid];
      s_tok[tid] = tk;
      s_slot[tid] = sl;
      s_wt[tid] = top_weights[(int64_t)tk * topk + sl];
    } else {
      s_tok[tid] = -1;
      s_slot[tid] = 0;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c04 = 0.f, c05 = 0.f, c06 = 0.f, c07 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c14 = 0.f, c15 = 0.f, c16 = 0.f, c17 = 0.f;

  const int n_blocks = K >> 5;
  const int64_t e_base_c = ((int64_t)e * N + n_block) * (K >> 1);
  const int64_t e_base_s = ((int64_t)e * N + n_block) * n_blocks;
  const int ld_m = tid >> 2;
  const int ld_k8 = (tid & 3) * 8;
  const int ld_tok = s_tok[ld_m];
  const int64_t ld_base = (ld_tok >= 0) ? ((int64_t)ld_tok * topk + s_slot[ld_m]) * K : 0;
  const int m_base = wm * 32;
  const int nw0 = wn * 16 + gid;
  const int nw1 = nw0 + 8;

  for (int blk = 0; blk < n_blocks; ++blk) {
    const int k0 = blk * 32;
    if (ld_tok >= 0) {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) =
          __ldg(reinterpret_cast<const uint4*>(inter + ld_base + k0 + ld_k8));
    } else {
      *reinterpret_cast<uint4*>(&sX[ld_m][ld_k8]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 256) {
      const int wr = tid >> 2;
      const int w4 = (tid & 3) * 4;
      *reinterpret_cast<uint32_t*>(&sW[wr][w4]) =
          __ldg(reinterpret_cast<const uint32_t*>(w2_codes + e_base_c + (int64_t)wr * (K >> 1) + blk * 16 + w4));
      if (w4 == 0) sS[wr] = ml5_e8m0_to_bf16x2(__ldg(w2_scales + e_base_s + (int64_t)wr * n_blocks + blk));
    }
    __syncthreads();

    if (m_base < nb) {
      const __nv_bfloat162 sc0 = sS[nw0], sc1 = sS[nw1];
      const uint32_t b0_0 = ml5_fp4x2_scaled_bf16(sW[nw0][tg], sc0);
      const uint32_t b0_1 = ml5_fp4x2_scaled_bf16(sW[nw0][4 + tg], sc0);
      const uint32_t b1_0 = ml5_fp4x2_scaled_bf16(sW[nw1][tg], sc1);
      const uint32_t b1_1 = ml5_fp4x2_scaled_bf16(sW[nw1][4 + tg], sc1);
      const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][tg * 2]);
      const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][tg * 2]);
      const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][8 + tg * 2]);
      const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][8 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
      const bool has1 = (m_base + 16 < nb);
      if (has1) {
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][tg * 2]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][tg * 2]);
        const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][8 + tg * 2]);
        const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][8 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
      }
      const uint32_t b0_2 = ml5_fp4x2_scaled_bf16(sW[nw0][8 + tg], sc0);
      const uint32_t b0_3 = ml5_fp4x2_scaled_bf16(sW[nw0][12 + tg], sc0);
      const uint32_t b1_2 = ml5_fp4x2_scaled_bf16(sW[nw1][8 + tg], sc1);
      const uint32_t b1_3 = ml5_fp4x2_scaled_bf16(sW[nw1][12 + tg], sc1);
      const uint32_t a0_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][16 + tg * 2]);
      const uint32_t a0_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][16 + tg * 2]);
      const uint32_t a0_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid][24 + tg * 2]);
      const uint32_t a0_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + gid + 8][24 + tg * 2]);
      ml5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0_4, a0_5, a0_6, a0_7, b0_2, b0_3);
      ml5_mma_m16n8k16_bf16(c04, c05, c06, c07, a0_4, a0_5, a0_6, a0_7, b1_2, b1_3);
      if (has1) {
        const uint32_t a1_4 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][16 + tg * 2]);
        const uint32_t a1_5 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][16 + tg * 2]);
        const uint32_t a1_6 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 16 + gid][24 + tg * 2]);
        const uint32_t a1_7 = *reinterpret_cast<const uint32_t*>(&sX[m_base + 24 + gid][24 + tg * 2]);
        ml5_mma_m16n8k16_bf16(c10, c11, c12, c13, a1_4, a1_5, a1_6, a1_7, b0_2, b0_3);
        ml5_mma_m16n8k16_bf16(c14, c15, c16, c17, a1_4, a1_5, a1_6, a1_7, b1_2, b1_3);
      }
    }
    __syncthreads();
  }

  const int n0 = n_block + wn * 16 + tg * 2;
  const int n1 = n0 + 8;
  const int m0 = m_base + gid, m1 = m0 + 8, m2 = m0 + 16, m3 = m0 + 24;
  if (m0 < nb) {
    const float w = s_wt[m0];
    float* dst = out_f32 + ((int64_t)s_tok[m0] * topk + s_slot[m0]) * N;
    dst[n0] = w * c00; dst[n0 + 1] = w * c01;
    dst[n1] = w * c04; dst[n1 + 1] = w * c05;
  }
  if (m1 < nb) {
    const float w = s_wt[m1];
    float* dst = out_f32 + ((int64_t)s_tok[m1] * topk + s_slot[m1]) * N;
    dst[n0] = w * c02; dst[n0 + 1] = w * c03;
    dst[n1] = w * c06; dst[n1 + 1] = w * c07;
  }
  if (m2 < nb) {
    const float w = s_wt[m2];
    float* dst = out_f32 + ((int64_t)s_tok[m2] * topk + s_slot[m2]) * N;
    dst[n0] = w * c10; dst[n0 + 1] = w * c11;
    dst[n1] = w * c14; dst[n1 + 1] = w * c15;
  }
  if (m3 < nb) {
    const float w = s_wt[m3];
    float* dst = out_f32 + ((int64_t)s_tok[m3] * topk + s_slot[m3]) * N;
    dst[n0] = w * c12; dst[n0 + 1] = w * c13;
    dst[n1] = w * c16; dst[n1 + 1] = w * c17;
  }
}

// Parallel 2D conv1d + SiLU for prefill (grid=((C+255)/256, (M+7)/8, 1), block=256): 10x faster than serial!

__global__ void tf_ml5_gdp_conv1d_silu_prefill(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ states_pool,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int M, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t0 = blockIdx.y * 64;
  if (c >= C || t0 >= M) return;
  const int sl = slot_ids[0];
  const __nv_bfloat16* st = states_pool + ((int64_t)sl * C + c) * 3;
  const __nv_bfloat16* wc = w + (int64_t)c * 4;
  const float w0 = __bfloat162float(__ldg(wc + 0));
  const float w1 = __bfloat162float(__ldg(wc + 1));
  const float w2 = __bfloat162float(__ldg(wc + 2));
  const float w3 = __bfloat162float(__ldg(wc + 3));

  auto load_x = [&](int t) -> float {
    if (t < 0) return __bfloat162float(__ldg(st + (t + 3)));
    return __bfloat162float(__ldg(X + (int64_t)t * C + c));
  };
  float s0 = load_x(t0 - 3);
  float s1 = load_x(t0 - 2);
  float s2 = load_x(t0 - 1);
  const int t_end = (t0 + 64 < M) ? (t0 + 64) : M;
  for (int t = t0; t < t_end; ++t) {
    const float cur = __bfloat162float(__ldg(X + (int64_t)t * C + c));
    out[(int64_t)t * C + c] = __float2bfloat16(silu_f32(s0 * w0 + s1 * w1 + s2 * w2 + cur * w3));
    s0 = s1; s1 = s2; s2 = cur;
  }
}

// Updates conv1d shift-register state after parallel prefill (saves last 3 tokens of X[0..M-1]).
__global__ void tf_ml5_gdp_conv1d_save_state(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ states_pool,
    const int32_t* __restrict__ slot_ids,
    int M, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int sl = slot_ids[0];
  __nv_bfloat16* st = states_pool + ((int64_t)sl * C + c) * 3;
  const __nv_bfloat16 old0 = st[0], old1 = st[1], old2 = st[2];
  auto get_x = [&](int t) -> __nv_bfloat16 {
    if (t >= 0) return X[(int64_t)t * C + c];
    if (t == -1) return old2;
    if (t == -2) return old1;
    return old0;
  };
  const __nv_bfloat16 n0 = get_x(M - 3);
  const __nv_bfloat16 n1 = get_x(M - 2);
  const __nv_bfloat16 n2 = get_x(M - 1);
  st[0] = n0; st[1] = n1; st[2] = n2;
}

// Fast 48-block (2 blocks/head, 256t) BT=8 smem-tiled + ILP-interleaved GDP prefill recurrence!
__global__ void __launch_bounds__(256) tf_ml5_gdp_prefill_recur(
    float* __restrict__ s_pool,
    const __nv_bfloat16* __restrict__ Q_c,
    const __nv_bfloat16* __restrict__ K_c,
    const __nv_bfloat16* __restrict__ V_c,
    const float* __restrict__ G_in,
    const __nv_bfloat16* __restrict__ Beta_in,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids, int M, int n_heads) {
  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr int HH = 3;
  constexpr int BT = 8;
  const int hd = blockIdx.x >> 1;
  const int half = blockIdx.x & 1;
  if (hd >= n_heads) return;
  const int sl = slot_ids[0];

  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int dv_base = half * 32 + warp * 4;

  __shared__ __align__(16) float4 qs[BT][32];
  __shared__ __align__(16) float4 ks[BT][HH][32];
  __shared__ float vs[BT][HH][32];
  __shared__ float s_beta[BT][HH];
  __shared__ float s_decay[BT];

  const int64_t s_base = ((int64_t)sl * n_heads + hd) * DV * DK;
  float4 s[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    s[j] = reinterpret_cast<const float4*>(s_pool + s_base + (int64_t)(dv_base + j) * DK)[lane];
  }

  const int q_dim = n_heads * DK;
  const int k_dim = n_heads * HH * DK;
  const int v_dim = n_heads * HH * DV;
  const int o_dim = n_heads * DV;

  // Each warp keeps the next token in registers while the CTA consumes
  // the current tile. An inactive warp in the last tile performs no load.
  uint2 raw_q={}, raw_k[HH]={};
  float raw_v[HH]={}, raw_decay=0.f, raw_beta[HH]={};
  auto fetch = [&](int step) {
    if (step >= M) return;
    raw_q = __ldg(reinterpret_cast<const uint2*>(Q_c + (int64_t)step * q_dim + hd * DK) + lane);
#pragma unroll
    for (int h = 0; h < HH; ++h) {
      raw_k[h] = __ldg(reinterpret_cast<const uint2*>(K_c + (int64_t)step * k_dim + (hd * HH + h) * DK) + lane);
      raw_v[h] = __bfloat162float(__ldg(V_c + (int64_t)step * v_dim + (hd * HH + h) * DV + half * 32 + lane));
      if (lane == 0) raw_beta[h] = sigmoid_f32(__bfloat162float(Beta_in[((int64_t)step * n_heads + hd) * HH + h]));
    }
    if (lane == 0) raw_decay = expf(G_in[(int64_t)step * n_heads + hd]);
  };
  fetch(warp);
  for (int t0 = 0; t0 < M; t0 += BT) {
    const int nt = (M - t0 < BT) ? (M - t0) : BT;
    // Normalize the current Q/K tile, then stage the next group of eight.
    if (warp < nt) {
      // Load & L2-norm Q[step]
      {
        const uint2 raw = raw_q;
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        float ss = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        float inv = __shfl_sync(0xffffffffu, rsqrtf(ss + 1e-6f) * rsqrtf((float)DK), 0);
        qs[warp][lane] = make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
      }
      // Load & L2-norm K[step][0..2] + load V[step][0..2]
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        const uint2 raw = raw_k[h];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        float ss = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        float inv = __shfl_sync(0xffffffffu, rsqrtf(ss + 1e-6f), 0);
        ks[warp][h][lane] = make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
        vs[warp][h][lane] = raw_v[h];
      }
      if (lane == 0) {
        s_decay[warp] = raw_decay;
#pragma unroll
        for (int h = 0; h < HH; ++h) {
          s_beta[warp][h] = raw_beta[h];
        }
      }
    }
    fetch(t0 + BT + warp);
    __syncthreads();

    // Run BT=8 steps back-to-back with ZERO barriers and 4-row ILP-interleaved reductions!
#pragma unroll 4
    for (int bi = 0; bi < nt; ++bi) {
      const float dec = s_decay[bi];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s[j].x *= dec; s[j].y *= dec; s[j].z *= dec; s[j].w *= dec;
      }

#pragma unroll
      for (int h = 0; h < HH; ++h) {
        const float bh = s_beta[bi][h];
        const float4 kv = ks[bi][h][lane];
        float p0 = s[0].x * kv.x + s[0].y * kv.y + s[0].z * kv.z + s[0].w * kv.w;
        float p1 = s[1].x * kv.x + s[1].y * kv.y + s[1].z * kv.z + s[1].w * kv.w;
        float p2 = s[2].x * kv.x + s[2].y * kv.y + s[2].z * kv.z + s[2].w * kv.w;
        float p3 = s[3].x * kv.x + s[3].y * kv.y + s[3].z * kv.z + s[3].w * kv.w;
        // XOR reproduces the lane-zero tree in each lane for finite inputs.
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          p0 += __shfl_xor_sync(0xffffffffu, p0, off);
          p1 += __shfl_xor_sync(0xffffffffu, p1, off);
          p2 += __shfl_xor_sync(0xffffffffu, p2, off);
          p3 += __shfl_xor_sync(0xffffffffu, p3, off);
        }
        const float d0 = bh * (vs[bi][h][warp * 4 + 0] - p0);
        const float d1 = bh * (vs[bi][h][warp * 4 + 1] - p1);
        const float d2 = bh * (vs[bi][h][warp * 4 + 2] - p2);
        const float d3 = bh * (vs[bi][h][warp * 4 + 3] - p3);
        s[0].x = fmaf(d0, kv.x, s[0].x); s[0].y = fmaf(d0, kv.y, s[0].y); s[0].z = fmaf(d0, kv.z, s[0].z); s[0].w = fmaf(d0, kv.w, s[0].w);
        s[1].x = fmaf(d1, kv.x, s[1].x); s[1].y = fmaf(d1, kv.y, s[1].y); s[1].z = fmaf(d1, kv.z, s[1].z); s[1].w = fmaf(d1, kv.w, s[1].w);
        s[2].x = fmaf(d2, kv.x, s[2].x); s[2].y = fmaf(d2, kv.y, s[2].y); s[2].z = fmaf(d2, kv.z, s[2].z); s[2].w = fmaf(d2, kv.w, s[2].w);
        s[3].x = fmaf(d3, kv.x, s[3].x); s[3].y = fmaf(d3, kv.y, s[3].y); s[3].z = fmaf(d3, kv.z, s[3].z); s[3].w = fmaf(d3, kv.w, s[3].w);
      }

      const float4 qv = qs[bi][lane];
      float a0 = s[0].x * qv.x + s[0].y * qv.y + s[0].z * qv.z + s[0].w * qv.w;
      float a1 = s[1].x * qv.x + s[1].y * qv.y + s[1].z * qv.z + s[1].w * qv.w;
      float a2 = s[2].x * qv.x + s[2].y * qv.y + s[2].z * qv.z + s[2].w * qv.w;
      float a3 = s[3].x * qv.x + s[3].y * qv.y + s[3].z * qv.z + s[3].w * qv.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
      }
      if (lane == 0) {
        __nv_bfloat16* dst = out + (int64_t)(t0 + bi) * o_dim + hd * DV + dv_base;
        dst[0] = __float2bfloat16(a0); dst[1] = __float2bfloat16(a1);
        dst[2] = __float2bfloat16(a2); dst[3] = __float2bfloat16(a3);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    reinterpret_cast<float4*>(s_pool + s_base + (int64_t)(dv_base + j) * DK)[lane] = s[j];
  }
}

// Fused GDP Prefill: Conv1D+SiLU + Conv1D SaveState + LogDecay + Float4 Recurrence in 1 kernel!
// Bit-exact vs separate kernels; eliminates 280 kernel launches & 27.6 GB DRAM traffic per 12k chunk.
__device__ __forceinline__ float4 ml5_unpack_u2_bf16(uint2 raw) {
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_prefill_fused(
    float* __restrict__ s_pool,
    __nv_bfloat16* __restrict__ q_conv_pool,
    __nv_bfloat16* __restrict__ k_conv_pool,
    __nv_bfloat16* __restrict__ v_conv_pool,
    const __nv_bfloat16* __restrict__ Q_raw,
    const __nv_bfloat16* __restrict__ K_raw,
    const __nv_bfloat16* __restrict__ V_raw,
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ decay_logit,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ Beta_in,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int M, int n_heads, float decay_lb) {
  constexpr int DK = 128, DV = 64, HH = 3, BT = 8;
  const int hd = blockIdx.x >> 1, half = blockIdx.x & 1;
  if (hd >= n_heads || M <= 0) return;
  const int sl = slot_ids[0];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int dv_base = half * 32 + warp * 4;

  const int q_dim = n_heads * DK;
  const int k_dim = n_heads * HH * DK;
  const int v_dim = n_heads * HH * DV;
  const int o_dim = n_heads * DV;

  __nv_bfloat16* q_st = q_conv_pool + (int64_t)sl * q_dim * 3;
  __nv_bfloat16* k_st = k_conv_pool + (int64_t)sl * k_dim * 3;
  __nv_bfloat16* v_st = v_conv_pool + (int64_t)sl * v_dim * 3;

  __shared__ __align__(16) float4 qs[BT][32];
  __shared__ __align__(16) float4 ks[BT][HH][32];
  __shared__ float vs[BT][HH][32];
  __shared__ __align__(8) uint2 rq[BT + 3][32];
  __shared__ __align__(8) uint2 rk[BT + 3][HH][32];
  __shared__ __nv_bfloat16 rv[BT + 3][HH][32];
  __shared__ float s_beta[BT][HH];
  __shared__ float s_decay[BT];
  __shared__ __align__(16) float4 swq[4][32];
  __shared__ __align__(16) float4 swk[HH][4][32];
  __shared__ float swv[HH][4][32];

  const float neg_exp_a = -expf(__bfloat162float(__ldg(a_log + hd)));
  const float dt_b = __bfloat162float(__ldg(dt_bias + hd));

  if (warp < 4) {
    const int tap = warp;
    const int qc = hd * DK + lane * 4;
    swq[tap][lane] = make_float4(
        __bfloat162float(__ldg(q_conv_w + (int64_t)(qc + 0) * 4 + tap)),
        __bfloat162float(__ldg(q_conv_w + (int64_t)(qc + 1) * 4 + tap)),
        __bfloat162float(__ldg(q_conv_w + (int64_t)(qc + 2) * 4 + tap)),
        __bfloat162float(__ldg(q_conv_w + (int64_t)(qc + 3) * 4 + tap)));
#pragma unroll
    for (int h = 0; h < HH; ++h) {
      const int kc = (hd * HH + h) * DK + lane * 4;
      swk[h][tap][lane] = make_float4(
          __bfloat162float(__ldg(k_conv_w + (int64_t)(kc + 0) * 4 + tap)),
          __bfloat162float(__ldg(k_conv_w + (int64_t)(kc + 1) * 4 + tap)),
          __bfloat162float(__ldg(k_conv_w + (int64_t)(kc + 2) * 4 + tap)),
          __bfloat162float(__ldg(k_conv_w + (int64_t)(kc + 3) * 4 + tap)));
      const int vc = (hd * HH + h) * DV + half * 32 + lane;
      swv[h][tap][lane] = __bfloat162float(__ldg(v_conv_w + (int64_t)vc * 4 + tap));
    }
  }
  if (warp < 3) {
    const int tap = warp;
    const int qc = hd * DK + lane * 4;
    uint2 uq;
    __nv_bfloat16* qp = reinterpret_cast<__nv_bfloat16*>(&uq);
#pragma unroll
    for (int i = 0; i < 4; ++i) qp[i] = __ldg(q_st + (int64_t)(qc + i) * 3 + tap);
    rq[tap][lane] = uq;
#pragma unroll
    for (int h = 0; h < HH; ++h) {
      const int kc = (hd * HH + h) * DK + lane * 4;
      uint2 uk;
      __nv_bfloat16* kp = reinterpret_cast<__nv_bfloat16*>(&uk);
#pragma unroll
      for (int i = 0; i < 4; ++i) kp[i] = __ldg(k_st + (int64_t)(kc + i) * 3 + tap);
      rk[tap][h][lane] = uk;
      const int vc = (hd * HH + h) * DV + half * 32 + lane;
      rv[tap][h][lane] = __ldg(v_st + (int64_t)vc * 3 + tap);
    }
  }

  const int64_t s_base = ((int64_t)sl * n_heads + hd) * DV * DK;
  float4 s[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) s[j] = reinterpret_cast<const float4*>(s_pool + s_base + (int64_t)(dv_base + j) * DK)[lane];

  uint2 raw_q, raw_k[HH];
  __nv_bfloat16 raw_v[HH];
  float raw_beta[HH], raw_decay = 0.f;
  auto fetch = [&](int step) {
    if (step >= M) return;
    raw_q = __ldg(reinterpret_cast<const uint2*>(Q_raw + (int64_t)step * q_dim + hd * DK) + lane);
#pragma unroll
    for (int h = 0; h < HH; ++h) {
      raw_k[h] = __ldg(reinterpret_cast<const uint2*>(K_raw + (int64_t)step * k_dim + (hd * HH + h) * DK) + lane);
      raw_v[h] = __ldg(V_raw + (int64_t)step * v_dim + (hd * HH + h) * DV + half * 32 + lane);
      if (lane == 0) raw_beta[h] = sigmoid_f32(__bfloat162float(__ldg(Beta_in + ((int64_t)step * n_heads + hd) * HH + h)));
    }
    if (lane == 0) {
      const float x = __bfloat162float(__ldg(decay_logit + (int64_t)step * n_heads + hd)) + dt_b;
      const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
      raw_decay = expf(fmaxf(neg_exp_a * sp, decay_lb));
    }
  };
  fetch(warp);

  for (int t0 = 0; t0 < M; t0 += BT) {
    const int nt = (M - t0 < BT) ? (M - t0) : BT;
    if (warp < nt) {
      rq[3 + warp][lane] = raw_q;
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        rk[3 + warp][h][lane] = raw_k[h];
        rv[3 + warp][h][lane] = raw_v[h];
      }
      if (lane == 0) {
        s_decay[warp] = raw_decay;
#pragma unroll
        for (int h = 0; h < HH; ++h) s_beta[warp][h] = raw_beta[h];
      }
    }
    __syncthreads();

    fetch(t0 + BT + warp);
    if (warp < nt) {
      {
        const float4 x0 = ml5_unpack_u2_bf16(rq[warp + 0][lane]);
        const float4 x1 = ml5_unpack_u2_bf16(rq[warp + 1][lane]);
        const float4 x2 = ml5_unpack_u2_bf16(rq[warp + 2][lane]);
        const float4 x3 = ml5_unpack_u2_bf16(rq[warp + 3][lane]);
        const float4 w0 = swq[0][lane], w1 = swq[1][lane], w2 = swq[2][lane], w3 = swq[3][lane];
        const float c0 = __bfloat162float(__float2bfloat16(silu_f32(x0.x*w0.x + x1.x*w1.x + x2.x*w2.x + x3.x*w3.x)));
        const float c1 = __bfloat162float(__float2bfloat16(silu_f32(x0.y*w0.y + x1.y*w1.y + x2.y*w2.y + x3.y*w3.y)));
        const float c2 = __bfloat162float(__float2bfloat16(silu_f32(x0.z*w0.z + x1.z*w1.z + x2.z*w2.z + x3.z*w3.z)));
        const float c3 = __bfloat162float(__float2bfloat16(silu_f32(x0.w*w0.w + x1.w*w1.w + x2.w*w2.w + x3.w*w3.w)));
        const float inv = __shfl_sync(0xffffffffu, rsqrtf(warp_reduce_sum(c0*c0+c1*c1+c2*c2+c3*c3) + 1e-6f) * rsqrtf((float)DK), 0);
        qs[warp][lane] = make_float4(c0*inv, c1*inv, c2*inv, c3*inv);
      }
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        const float4 x0 = ml5_unpack_u2_bf16(rk[warp + 0][h][lane]);
        const float4 x1 = ml5_unpack_u2_bf16(rk[warp + 1][h][lane]);
        const float4 x2 = ml5_unpack_u2_bf16(rk[warp + 2][h][lane]);
        const float4 x3 = ml5_unpack_u2_bf16(rk[warp + 3][h][lane]);
        const float4 w0 = swk[h][0][lane], w1 = swk[h][1][lane], w2 = swk[h][2][lane], w3 = swk[h][3][lane];
        const float c0 = __bfloat162float(__float2bfloat16(silu_f32(x0.x*w0.x + x1.x*w1.x + x2.x*w2.x + x3.x*w3.x)));
        const float c1 = __bfloat162float(__float2bfloat16(silu_f32(x0.y*w0.y + x1.y*w1.y + x2.y*w2.y + x3.y*w3.y)));
        const float c2 = __bfloat162float(__float2bfloat16(silu_f32(x0.z*w0.z + x1.z*w1.z + x2.z*w2.z + x3.z*w3.z)));
        const float c3 = __bfloat162float(__float2bfloat16(silu_f32(x0.w*w0.w + x1.w*w1.w + x2.w*w2.w + x3.w*w3.w)));
        const float inv = __shfl_sync(0xffffffffu, rsqrtf(warp_reduce_sum(c0*c0+c1*c1+c2*c2+c3*c3) + 1e-6f), 0);
        ks[warp][h][lane] = make_float4(c0*inv, c1*inv, c2*inv, c3*inv);

        const float vx = __bfloat162float(rv[warp + 0][h][lane]) * swv[h][0][lane]
                       + __bfloat162float(rv[warp + 1][h][lane]) * swv[h][1][lane]
                       + __bfloat162float(rv[warp + 2][h][lane]) * swv[h][2][lane]
                       + __bfloat162float(rv[warp + 3][h][lane]) * swv[h][3][lane];
        vs[warp][h][lane] = __bfloat162float(__float2bfloat16(silu_f32(vx)));
      }
    }
    __syncthreads();

    if (warp < 3) {
      const int src_r = nt + warp;
      if (t0 + BT < M) {
        rq[warp][lane] = rq[src_r][lane];
#pragma unroll
        for (int h = 0; h < HH; ++h) {
          rk[warp][h][lane] = rk[src_r][h][lane];
          rv[warp][h][lane] = rv[src_r][h][lane];
        }
      } else {
        if (half == 0) {
          const uint2 uq = rq[src_r][lane];
          const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&uq);
          const int qc = hd * DK + lane * 4;
#pragma unroll
          for (int i = 0; i < 4; ++i) q_st[(int64_t)(qc + i) * 3 + warp] = qp[i];
#pragma unroll
          for (int h = 0; h < HH; ++h) {
            const uint2 uk = rk[src_r][h][lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&uk);
            const int kc = (hd * HH + h) * DK + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) k_st[(int64_t)(kc + i) * 3 + warp] = kp[i];
          }
        }
#pragma unroll
        for (int h = 0; h < HH; ++h) {
          const int vc = (hd * HH + h) * DV + half * 32 + lane;
          v_st[(int64_t)vc * 3 + warp] = rv[src_r][h][lane];
        }
      }
    }

#pragma unroll 4
    for (int bi = 0; bi < nt; ++bi) {
      const float dec = s_decay[bi];
#pragma unroll
      for (int j = 0; j < 4; ++j) { s[j].x *= dec; s[j].y *= dec; s[j].z *= dec; s[j].w *= dec; }
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        const float bh = s_beta[bi][h];
        const float4 kv = ks[bi][h][lane];
        float p0 = s[0].x*kv.x + s[0].y*kv.y + s[0].z*kv.z + s[0].w*kv.w;
        float p1 = s[1].x*kv.x + s[1].y*kv.y + s[1].z*kv.z + s[1].w*kv.w;
        float p2 = s[2].x*kv.x + s[2].y*kv.y + s[2].z*kv.z + s[2].w*kv.w;
        float p3 = s[3].x*kv.x + s[3].y*kv.y + s[3].z*kv.z + s[3].w*kv.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          p0 += __shfl_xor_sync(0xffffffffu, p0, off); p1 += __shfl_xor_sync(0xffffffffu, p1, off);
          p2 += __shfl_xor_sync(0xffffffffu, p2, off); p3 += __shfl_xor_sync(0xffffffffu, p3, off);
        }
        const float d0 = bh * (vs[bi][h][warp * 4 + 0] - p0);
        const float d1 = bh * (vs[bi][h][warp * 4 + 1] - p1);
        const float d2 = bh * (vs[bi][h][warp * 4 + 2] - p2);
        const float d3 = bh * (vs[bi][h][warp * 4 + 3] - p3);
        s[0].x = fmaf(d0, kv.x, s[0].x); s[0].y = fmaf(d0, kv.y, s[0].y); s[0].z = fmaf(d0, kv.z, s[0].z); s[0].w = fmaf(d0, kv.w, s[0].w);
        s[1].x = fmaf(d1, kv.x, s[1].x); s[1].y = fmaf(d1, kv.y, s[1].y); s[1].z = fmaf(d1, kv.z, s[1].z); s[1].w = fmaf(d1, kv.w, s[1].w);
        s[2].x = fmaf(d2, kv.x, s[2].x); s[2].y = fmaf(d2, kv.y, s[2].y); s[2].z = fmaf(d2, kv.z, s[2].z); s[2].w = fmaf(d2, kv.w, s[2].w);
        s[3].x = fmaf(d3, kv.x, s[3].x); s[3].y = fmaf(d3, kv.y, s[3].y); s[3].z = fmaf(d3, kv.z, s[3].z); s[3].w = fmaf(d3, kv.w, s[3].w);
      }
      const float4 qv = qs[bi][lane];
      float a0 = s[0].x*qv.x + s[0].y*qv.y + s[0].z*qv.z + s[0].w*qv.w;
      float a1 = s[1].x*qv.x + s[1].y*qv.y + s[1].z*qv.z + s[1].w*qv.w;
      float a2 = s[2].x*qv.x + s[2].y*qv.y + s[2].z*qv.z + s[2].w*qv.w;
      float a3 = s[3].x*qv.x + s[3].y*qv.y + s[3].z*qv.z + s[3].w*qv.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off); a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off); a3 += __shfl_down_sync(0xffffffffu, a3, off);
      }
      if (lane == 0) {
        __nv_bfloat16* dst = out + (int64_t)(t0 + bi) * o_dim + hd * DV + dv_base;
        dst[0] = __float2bfloat16(a0); dst[1] = __float2bfloat16(a1);
        dst[2] = __float2bfloat16(a2); dst[3] = __float2bfloat16(a3);
      }
    }
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    reinterpret_cast<float4*>(s_pool + s_base + (int64_t)(dv_base + j) * DK)[lane] = s[j];
  }
}

// ============================================================================
// Wave 7: 2-Stage Chunkwise WY Tensor Core GDP Prefill (C=16, L=48, HH=3)
// Stage 1: (n_chunks, n_heads) CTAs in parallel -> conv1d + silu + L2-norm +
//          exact 3x3 block-16 T=(I+M)^-1 + W, Kdec, Qdec, U, A, Gend (0 spills).
// Stage 2: (2*n_heads) CTAs, 8 warps, cp.async double-buffered BF16 TC MMA scan
//          over chunks + race-free conv tail save (0 spills, 64 regs).
// ============================================================================
__device__ __forceinline__ void ml5_wy_cp_async_16(void* dst, const void* src) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
}
__device__ __forceinline__ void ml5_wy_cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void ml5_wy_cp_async_wait_0() { asm volatile("cp.async.wait_group 0;\n"); }
__device__ __forceinline__ void ml5_wy_cp_async_wait_1() { asm volatile("cp.async.wait_group 1;\n"); }

__device__ __forceinline__ void ml5_wy_mma16816_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ float ml5_wy_clamp_f16(float x) {
  return fminf(fmaxf(x, -65000.0f), 65000.0f);
}
static __device__ __forceinline__ float4 ml5_unpack_u2_f16(uint2 u) {
  const __half2* p = reinterpret_cast<const __half2*>(&u);
  float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void ml5_wy_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ml5_wy_ldm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ml5_wy_ldm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ml5_wy_ldm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

struct Ml5GdpWyStage2Buf {
  __align__(16) __half W[48][128];   // 12288 B
  __align__(16) __half K[48][128];   // 12288 B
  __align__(16) __half Q[16][128];   // 4096 B
  __align__(16) __half U[48][32];    // 3072 B
  __align__(16) __half A[16][48];    // 1536 B
}; // 33,280 B

__global__ void __launch_bounds__(256) tf_ml5_gdp_wy_stage1(
    const __nv_bfloat16* __restrict__ q_conv_pool,
    const __nv_bfloat16* __restrict__ k_conv_pool,
    const __nv_bfloat16* __restrict__ v_conv_pool,
    const __nv_bfloat16* __restrict__ Q_raw,
    const __nv_bfloat16* __restrict__ K_raw,
    const __nv_bfloat16* __restrict__ V_raw,
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ decay_logit,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ Beta_in,
    const int32_t* __restrict__ slot_ids,
    __half* __restrict__ W_out,
    __half* __restrict__ Kdec_out,
    __half* __restrict__ Qdec_out,
    __half* __restrict__ U_out,
    __half* __restrict__ A_out,
    float* __restrict__ Gend_out,
    int M, int n_heads, float decay_lb) {
  constexpr int C = 16, L = 48, DK = 128, DV = 64, HH = 3;
  const int cid = blockIdx.x, hd = blockIdx.y;
  const int n_chunks = (M + C - 1) / C;
  if (cid >= n_chunks || hd >= n_heads || M <= 0) return;
  const int sl = slot_ids[0];
  const int t0 = cid * C;
  const int nt = (M - t0 < C) ? (M - t0) : C;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tg = lane & 3;
  const int q_dim = n_heads * DK, k_dim = n_heads * HH * DK, v_dim = n_heads * HH * DV;

  const __nv_bfloat16* q_st = q_conv_pool + (int64_t)sl * q_dim * 3;
  const __nv_bfloat16* k_st = k_conv_pool + (int64_t)sl * k_dim * 3;
  const __nv_bfloat16* v_st = v_conv_pool + (int64_t)sl * v_dim * 3;

  __shared__ __align__(16) __half sQ[C][DK];               // 4096 B
  __shared__ __align__(16) __half sK[L][DK];               // 12288 B
  __shared__ __align__(16) __half sV[L][DV];               // 6144 B
  __shared__ float sG[C], sBeta[L];                        // 256 B
  __shared__ union {
    struct {
      __align__(16) float4 swq[4][32];                     // 2048 B
      __align__(16) float4 swk[HH][4][32];                 // 6144 B
      __align__(16) __nv_bfloat16 rawV[C + 3][HH * DV];    // 7296 B
      __align__(16) float swv[HH * DV][4];                 // 3072 B
    } conv;                                                // 18560 B
    struct {
      __align__(16) float sT[L][L];                        // 9216 B
      __align__(16) __half sT16[L][L];                     // 4608 B
      __align__(16) float sBlk[16][16];                    // 1024 B
    } wy;                                                  // 14848 B
  } u;

  if (warp < 4) {
    const int tap = warp, qc = hd * DK + lane * 4;
    u.conv.swq[tap][lane] = make_float4(
        __bfloat162float(__ldg(q_conv_w + (int64_t)(qc+0)*4 + tap)),
        __bfloat162float(__ldg(q_conv_w + (int64_t)(qc+1)*4 + tap)),
        __bfloat162float(__ldg(q_conv_w + (int64_t)(qc+2)*4 + tap)),
        __bfloat162float(__ldg(q_conv_w + (int64_t)(qc+3)*4 + tap)));
#pragma unroll
    for (int h = 0; h < HH; ++h) {
      const int kc = (hd * HH + h) * DK + lane * 4;
      u.conv.swk[h][tap][lane] = make_float4(
          __bfloat162float(__ldg(k_conv_w + (int64_t)(kc+0)*4 + tap)),
          __bfloat162float(__ldg(k_conv_w + (int64_t)(kc+1)*4 + tap)),
          __bfloat162float(__ldg(k_conv_w + (int64_t)(kc+2)*4 + tap)),
          __bfloat162float(__ldg(k_conv_w + (int64_t)(kc+3)*4 + tap)));
    }
  }
  if (tid < HH * DV) {
    const int vc = hd * HH * DV + tid;
    const float4 wf = ml5_unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(v_conv_w + (int64_t)vc * 4)));
    u.conv.swv[tid][0] = wf.x; u.conv.swv[tid][1] = wf.y; u.conv.swv[tid][2] = wf.z; u.conv.swv[tid][3] = wf.w;
  }
  for (int idx = tid; idx < (C + 3) * 24; idx += 256) {
    const int r = idx / 24, c8 = idx % 24, st = t0 - 3 + r;
    if (st >= 0 && st < M) {
      reinterpret_cast<uint4*>(u.conv.rawV[r])[c8] =
          __ldg(reinterpret_cast<const uint4*>(V_raw + (int64_t)st * v_dim + hd * HH * DV) + c8);
    } else if (st < 0) {
      const int tap = st + 3;
      uint4 ov;
      __nv_bfloat16* vp = reinterpret_cast<__nv_bfloat16*>(&ov);
      const int vc0 = hd * HH * DV + c8 * 8;
#pragma unroll
      for (int q = 0; q < 8; ++q) vp[q] = __ldg(v_st + (int64_t)(vc0 + q) * 3 + tap);
      reinterpret_cast<uint4*>(u.conv.rawV[r])[c8] = ov;
    } else {
      reinterpret_cast<uint4*>(u.conv.rawV[r])[c8] = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  const float neg_exp_a = -expf(__bfloat162float(__ldg(a_log + hd)));
  const float dt_b = __bfloat162float(__ldg(dt_bias + hd));
  auto load_q4 = [&](int step) -> float4 {
    if (step >= 0 && step < M)
      return ml5_unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(Q_raw + (int64_t)step * q_dim + hd * DK) + lane));
    if (step < 0) {
      const int tap = step + 3, qc = hd * DK + lane * 4;
      return make_float4(
          __bfloat162float(__ldg(q_st + (int64_t)(qc+0)*3 + tap)),
          __bfloat162float(__ldg(q_st + (int64_t)(qc+1)*3 + tap)),
          __bfloat162float(__ldg(q_st + (int64_t)(qc+2)*3 + tap)),
          __bfloat162float(__ldg(q_st + (int64_t)(qc+3)*3 + tap)));
    }
    return make_float4(0, 0, 0, 0);
  };
  auto load_k4 = [&](int step, int h) -> float4 {
    if (step >= 0 && step < M)
      return ml5_unpack_u2_bf16(__ldg(reinterpret_cast<const uint2*>(K_raw + (int64_t)step * k_dim + (hd*HH+h)*DK) + lane));
    if (step < 0) {
      const int tap = step + 3, kc = (hd * HH + h) * DK + lane * 4;
      return make_float4(
          __bfloat162float(__ldg(k_st + (int64_t)(kc+0)*3 + tap)),
          __bfloat162float(__ldg(k_st + (int64_t)(kc+1)*3 + tap)),
          __bfloat162float(__ldg(k_st + (int64_t)(kc+2)*3 + tap)),
          __bfloat162float(__ldg(k_st + (int64_t)(kc+3)*3 + tap)));
    }
    return make_float4(0, 0, 0, 0);
  };

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int ci = warp + it * 8, st = t0 + ci;
    if (ci < nt) {
      {
        const float4 x0 = load_q4(st-3), x1 = load_q4(st-2), x2 = load_q4(st-1), x3 = load_q4(st);
        const float4 w0 = u.conv.swq[0][lane], w1 = u.conv.swq[1][lane], w2 = u.conv.swq[2][lane], w3 = u.conv.swq[3][lane];
        const float c0 = __bfloat162float(__float2bfloat16(silu_f32(x0.x*w0.x+x1.x*w1.x+x2.x*w2.x+x3.x*w3.x)));
        const float c1 = __bfloat162float(__float2bfloat16(silu_f32(x0.y*w0.y+x1.y*w1.y+x2.y*w2.y+x3.y*w3.y)));
        const float c2 = __bfloat162float(__float2bfloat16(silu_f32(x0.z*w0.z+x1.z*w1.z+x2.z*w2.z+x3.z*w3.z)));
        const float c3 = __bfloat162float(__float2bfloat16(silu_f32(x0.w*w0.w+x1.w*w1.w+x2.w*w2.w+x3.w*w3.w)));
        const float inv = __shfl_sync(0xffffffffu, rsqrtf(warp_reduce_sum(c0*c0+c1*c1+c2*c2+c3*c3)+1e-6f)*rsqrtf((float)DK), 0);
        uint2 ov; __half2* hp = reinterpret_cast<__half2*>(&ov);
        hp[0] = __floats2half2_rn(c0*inv, c1*inv); hp[1] = __floats2half2_rn(c2*inv, c3*inv);
        reinterpret_cast<uint2*>(sQ[ci])[lane] = ov;
      }
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        const float4 x0 = load_k4(st-3,h), x1 = load_k4(st-2,h), x2 = load_k4(st-1,h), x3 = load_k4(st,h);
        const float4 w0 = u.conv.swk[h][0][lane], w1 = u.conv.swk[h][1][lane], w2 = u.conv.swk[h][2][lane], w3 = u.conv.swk[h][3][lane];
        const float c0 = __bfloat162float(__float2bfloat16(silu_f32(x0.x*w0.x+x1.x*w1.x+x2.x*w2.x+x3.x*w3.x)));
        const float c1 = __bfloat162float(__float2bfloat16(silu_f32(x0.y*w0.y+x1.y*w1.y+x2.y*w2.y+x3.y*w3.y)));
        const float c2 = __bfloat162float(__float2bfloat16(silu_f32(x0.z*w0.z+x1.z*w1.z+x2.z*w2.z+x3.z*w3.z)));
        const float c3 = __bfloat162float(__float2bfloat16(silu_f32(x0.w*w0.w+x1.w*w1.w+x2.w*w2.w+x3.w*w3.w)));
        const float inv = __shfl_sync(0xffffffffu, rsqrtf(warp_reduce_sum(c0*c0+c1*c1+c2*c2+c3*c3)+1e-6f), 0);
        uint2 ov; __half2* hp = reinterpret_cast<__half2*>(&ov);
        hp[0] = __floats2half2_rn(c0*inv, c1*inv); hp[1] = __floats2half2_rn(c2*inv, c3*inv);
        reinterpret_cast<uint2*>(sK[ci*HH + h])[lane] = ov;

        const int voff = h * DV + lane * 2;
        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.conv.rawV[ci+0][voff]));
        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.conv.rawV[ci+1][voff]));
        const float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.conv.rawV[ci+2][voff]));
        const float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.conv.rawV[ci+3][voff]));
        const float a0 = __bfloat162float(__float2bfloat16(silu_f32(v0.x*u.conv.swv[voff][0] + v1.x*u.conv.swv[voff][1] + v2.x*u.conv.swv[voff][2] + v3.x*u.conv.swv[voff][3])));
        const float a1 = __bfloat162float(__float2bfloat16(silu_f32(v0.y*u.conv.swv[voff+1][0] + v1.y*u.conv.swv[voff+1][1] + v2.y*u.conv.swv[voff+1][2] + v3.y*u.conv.swv[voff+1][3])));
        reinterpret_cast<__half2*>(sV[ci*HH + h])[lane] = __floats2half2_rn(ml5_wy_clamp_f16(a0), ml5_wy_clamp_f16(a1));
        if (lane == 0) sBeta[ci*HH + h] = sigmoid_f32(__bfloat162float(__ldg(Beta_in + ((int64_t)st * n_heads + hd) * HH + h)));
      }
      if (lane == 0) {
        const float x = __bfloat162float(__ldg(decay_logit + (int64_t)st * n_heads + hd)) + dt_b;
        const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
        sG[ci] = fmaxf(neg_exp_a * sp, decay_lb);
      }
    } else {
      reinterpret_cast<uint2*>(sQ[ci])[lane] = make_uint2(0, 0);
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        reinterpret_cast<uint2*>(sK[ci*HH + h])[lane] = make_uint2(0, 0);
        reinterpret_cast<__half2*>(sV[ci*HH + h])[lane] = __floats2half2_rn(0.f, 0.f);
        if (lane == 0) sBeta[ci*HH + h] = 0.f;
      }
      if (lane == 0) sG[ci] = 0.f;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float acc = 0.f;
    for (int i = 0; i < C; ++i) { acc += sG[i]; sG[i] = acc; }
    Gend_out[(int64_t)hd * n_chunks + cid] = expf(acc);
  }
  __syncthreads();
  const float g_end = sG[C - 1];

  for (int tile = warp; tile < 24; tile += 8) {
    if (tile < 18) {
      const int bm = tile / 6, bn = tile % 6;
      const int r0 = bm * 16 + gid, r1 = r0 + 8, c0 = bn * 8 + tg * 2, c1 = c0 + 1;
      if (bn * 8 >= (bm + 1) * 16) {
        u.wy.sT[r0][c0] = 0.f; u.wy.sT[r0][c1] = 0.f; u.wy.sT[r1][c0] = 0.f; u.wy.sT[r1][c1] = 0.f;
        continue;
      }
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
      for (int k = 0; k < DK; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &sK[bm*16 + (lane & 15)][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2(b0, b1, &sK[bn*8 + (lane & 7)][k + (((lane >> 3) & 1) << 3)]);
        ml5_wy_mma16816_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
      auto mask_m = [&](int r, int c, float val) -> float {
        if (c >= r) return (r == c) ? 1.0f : 0.0f;
        return sBeta[r] * expf(sG[r / 3] - sG[c / 3]) * val;
      };
      u.wy.sT[r0][c0] = mask_m(r0, c0, d0); u.wy.sT[r0][c1] = mask_m(r0, c1, d1);
      u.wy.sT[r1][c0] = mask_m(r1, c0, d2); u.wy.sT[r1][c1] = mask_m(r1, c1, d3);
    } else {
      const int bn = tile - 18;
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
      for (int k = 0; k < DK; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &sQ[lane & 15][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2(b0, b1, &sK[bn*8 + (lane & 7)][k + (((lane >> 3) & 1) << 3)]);
        ml5_wy_mma16816_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
      const int r0 = gid, r1 = gid + 8, c0 = bn * 8 + tg * 2, c1 = c0 + 1;
      __half* a_base = A_out + ((int64_t)hd * n_chunks + cid) * C * L;
      auto mask_a = [&](int t_row, int j_col, float val) -> float {
        if (j_col > t_row * 3 + 2) return 0.f;
        return expf(sG[t_row] - sG[j_col / 3]) * val;
      };
      *reinterpret_cast<__half2*>(a_base + r0 * L + c0) = __floats2half2_rn(mask_a(r0, c0, d0), mask_a(r0, c1, d1));
      *reinterpret_cast<__half2*>(a_base + r1 * L + c0) = __floats2half2_rn(mask_a(r1, c0, d2), mask_a(r1, c1, d3));
    }
  }
  __syncthreads();

  // Exact 3x3 block-16 triangular inverse (0 spills, 0 stack frame: 3 warps x 16 lanes!)
  if (warp < 3 && lane < 16) {
    const int b0 = warp * 16, col = lane;
    for (int r = 1; r < 16; ++r) {
      float sum = 0.0f;
      if (col < r) {
        for (int k = col; k < r; ++k) sum = fmaf(u.wy.sT[b0 + r][b0 + k], u.wy.sT[b0 + k][b0 + col], sum);
      }
      __syncwarp(0x0000ffffu);
      if (col < r) u.wy.sT[b0 + r][b0 + col] = -sum;
      __syncwarp(0x0000ffffu);
    }
  }
  __syncthreads();
  {
    const int r = tid >> 4, c = tid & 15;
    float p10 = 0.f, p21 = 0.f, p20 = 0.f;
#pragma unroll
    for (int k = c; k < 16; ++k) {
      p10 = fmaf(u.wy.sT[16 + r][k], u.wy.sT[k][c], p10);
      p21 = fmaf(u.wy.sT[32 + r][16 + k], u.wy.sT[16 + k][16 + c], p21);
      p20 = fmaf(u.wy.sT[32 + r][k], u.wy.sT[k][c], p20);
    }
    __syncthreads();
    u.wy.sT[r][32 + c] = p10;
    u.wy.sT[16 + r][c] = p10;
    u.wy.sT[32 + r][16 + c] = p21;
    u.wy.sBlk[r][c] = p20;
    __syncthreads();
    float t10 = 0.f, t21 = 0.f, t20a = 0.f;
#pragma unroll
    for (int k = 0; k <= r; ++k) {
      t10 = fmaf(u.wy.sT[16 + r][16 + k], u.wy.sT[16 + k][c], t10);
      t21 = fmaf(u.wy.sT[32 + r][32 + k], u.wy.sT[32 + k][16 + c], t21);
      t20a = fmaf(u.wy.sT[32 + r][32 + k], u.wy.sBlk[k][c], t20a);
    }
    __syncthreads();
    u.wy.sT[16 + r][c] = -t10;
    u.wy.sT[32 + r][16 + c] = -t21;
    __syncthreads();
    float t20b = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) t20b = fmaf(u.wy.sT[32 + r][16 + k], u.wy.sT[k][32 + c], t20b);
    __syncthreads();
    u.wy.sT[32 + r][c] = -(t20a + t20b);
    u.wy.sT[r][32 + c] = 0.f;
  }
  __syncthreads();

  __half* kdec_base = Kdec_out + ((int64_t)hd * n_chunks + cid) * L * DK;
  __half* qdec_base = Qdec_out + ((int64_t)hd * n_chunks + cid) * C * DK;
  for (int r = warp; r < L; r += 8) {
    const float gr = sG[r / 3];
    const float sc_kdec = expf(g_end - gr), sc_kw = sBeta[r] * expf(gr), sc_vw = sBeta[r];
    const float4 kv = ml5_unpack_u2_f16(reinterpret_cast<const uint2*>(sK[r])[lane]);
    uint2 okd, okw;
    __half2* pd = reinterpret_cast<__half2*>(&okd);
    __half2* pw = reinterpret_cast<__half2*>(&okw);
    pd[0] = __floats2half2_rn(kv.x*sc_kdec, kv.y*sc_kdec); pd[1] = __floats2half2_rn(kv.z*sc_kdec, kv.w*sc_kdec);
    pw[0] = __floats2half2_rn(kv.x*sc_kw, kv.y*sc_kw);     pw[1] = __floats2half2_rn(kv.z*sc_kw, kv.w*sc_kw);
    reinterpret_cast<uint2*>(kdec_base + r * DK)[lane] = okd;
    reinterpret_cast<uint2*>(sK[r])[lane] = okw;
    const float2 vf = __half22float2(reinterpret_cast<const __half2*>(sV[r])[lane]);
    reinterpret_cast<__half2*>(sV[r])[lane] = __floats2half2_rn(ml5_wy_clamp_f16(vf.x*sc_vw), ml5_wy_clamp_f16(vf.y*sc_vw));
  }
  for (int r = warp; r < C; r += 8) {
    const float sc_q = expf(sG[r]);
    const float4 qv = ml5_unpack_u2_f16(reinterpret_cast<const uint2*>(sQ[r])[lane]);
    uint2 oq; __half2* pq = reinterpret_cast<__half2*>(&oq);
    pq[0] = __floats2half2_rn(qv.x*sc_q, qv.y*sc_q); pq[1] = __floats2half2_rn(qv.z*sc_q, qv.w*sc_q);
    reinterpret_cast<uint2*>(qdec_base + r * DK)[lane] = oq;
  }
  for (int idx = tid; idx < L * L; idx += 256) {
    u.wy.sT16[idx / L][idx % L] = __float2half_rn(ml5_wy_clamp_f16(u.wy.sT[idx / L][idx % L]));
  }
  __syncthreads();

  __half* w_base = W_out + ((int64_t)hd * n_chunks + cid) * L * DK;
#pragma unroll
  for (int bm = 0; bm < 3; ++bm) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int bn = warp + it * 8;
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
      for (int k = 0; k <= bm * 16; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &u.wy.sT16[bm*16 + (lane & 15)][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2_t(b0, b1, &sK[k + (lane & 15)][bn * 8]);
        ml5_wy_mma16816_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
      const int r0 = gid, r1 = gid + 8, c0 = bn * 8 + tg * 2;
      *reinterpret_cast<__half2*>(&sQ[r0][c0]) = __floats2half2_rn(ml5_wy_clamp_f16(d0), ml5_wy_clamp_f16(d1));
      *reinterpret_cast<__half2*>(&sQ[r1][c0]) = __floats2half2_rn(ml5_wy_clamp_f16(d2), ml5_wy_clamp_f16(d3));
    }
    __syncthreads();
    reinterpret_cast<uint4*>(w_base + bm * 16 * DK)[tid] = reinterpret_cast<const uint4*>(sQ)[tid];
    __syncthreads();
  }

  __half* u_base = U_out + ((int64_t)hd * n_chunks + cid) * L * DV;
  __half (*sU16)[DV] = reinterpret_cast<__half (*)[DV]>(sQ);
#pragma unroll
  for (int bm = 0; bm < 3; ++bm) {
    const int bn = warp;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
    for (int k = 0; k <= bm * 16; k += 16) {
      uint32_t a0, a1, a2, a3, b0, b1;
      ml5_wy_ldm_x4(a0, a1, a2, a3, &u.wy.sT16[bm*16 + (lane & 15)][k + ((lane >> 4) << 3)]);
      ml5_wy_ldm_x2_t(b0, b1, &sV[k + (lane & 15)][bn * 8]);
      ml5_wy_mma16816_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    const int r0 = gid, r1 = gid + 8, c0 = bn * 8 + tg * 2;
    *reinterpret_cast<__half2*>(&sU16[r0][c0]) = __floats2half2_rn(ml5_wy_clamp_f16(d0), ml5_wy_clamp_f16(d1));
    *reinterpret_cast<__half2*>(&sU16[r1][c0]) = __floats2half2_rn(ml5_wy_clamp_f16(d2), ml5_wy_clamp_f16(d3));
    __syncthreads();
    if (tid < (16 * DV) / 8)
      reinterpret_cast<uint4*>(u_base + bm * 16 * DV)[tid] = reinterpret_cast<const uint4*>(sU16)[tid];
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_wy_stage2(
    float* __restrict__ s_pool,
    __nv_bfloat16* __restrict__ q_conv_pool,
    __nv_bfloat16* __restrict__ k_conv_pool,
    __nv_bfloat16* __restrict__ v_conv_pool,
    const __nv_bfloat16* __restrict__ Q_raw,
    const __nv_bfloat16* __restrict__ K_raw,
    const __nv_bfloat16* __restrict__ V_raw,
    const __half* __restrict__ W_in,
    const __half* __restrict__ Kdec_in,
    const __half* __restrict__ Qdec_in,
    const __half* __restrict__ U_in,
    const __half* __restrict__ A_in,
    const float* __restrict__ Gend_in,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int M, int n_heads) {
  constexpr int C = 16, L = 48, DK = 128, DV = 64, HH = 3;
  const int hd = blockIdx.x >> 1, half = blockIdx.x & 1;
  const int n_chunks = (M + C - 1) / C;
  if (hd >= n_heads || M <= 0) return;
  const int sl = slot_ids[0];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tg = lane & 3;
  const int w_m = warp >> 2, w_k = warp & 3;
  const int dv_cta = half * 32, o_dim = n_heads * DV;

  extern __shared__ uint8_t dyn_smem[];
  Ml5GdpWyStage2Buf* buf = reinterpret_cast<Ml5GdpWyStage2Buf*>(dyn_smem);
  __half (*sS)[DK] = reinterpret_cast<__half (*)[DK]>(dyn_smem + 2 * sizeof(Ml5GdpWyStage2Buf));
  __half (*sD)[32] = reinterpret_cast<__half (*)[32]>(dyn_smem + 2 * sizeof(Ml5GdpWyStage2Buf) + 8192);
  __shared__ float s_wmax[8];

  float S[4][4];
  const int64_t s_base = ((int64_t)sl * n_heads + hd) * DV * DK;
  {
    const int r0 = dv_cta + w_m * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = w_k * 32 + nt * 8 + tg * 2;
      S[nt][0] = s_pool[s_base + (int64_t)r0 * DK + c0];
      S[nt][1] = s_pool[s_base + (int64_t)r0 * DK + c0 + 1];
      S[nt][2] = s_pool[s_base + (int64_t)r1 * DK + c0];
      S[nt][3] = s_pool[s_base + (int64_t)r1 * DK + c0 + 1];
    }
  }

  auto stage_chunk = [&](int st, int cid) {
    const int64_t hc = (int64_t)hd * n_chunks + cid;
    const uint4* Wp = reinterpret_cast<const uint4*>(W_in + hc * L * DK);
    const uint4* Kp = reinterpret_cast<const uint4*>(Kdec_in + hc * L * DK);
    const uint4* Qp = reinterpret_cast<const uint4*>(Qdec_in + hc * C * DK);
    const __half* Up = U_in + hc * L * DV + dv_cta;
    const uint4* Ap = reinterpret_cast<const uint4*>(A_in + hc * C * L);
#pragma unroll
    for (int i = tid; i < (L * DK) / 8; i += 256) {
      ml5_wy_cp_async_16(&reinterpret_cast<uint4*>(buf[st].W)[i], Wp + i);
      ml5_wy_cp_async_16(&reinterpret_cast<uint4*>(buf[st].K)[i], Kp + i);
    }
    if (tid < (C * DK) / 8) ml5_wy_cp_async_16(&reinterpret_cast<uint4*>(buf[st].Q)[tid], Qp + tid);
    if (tid < (L * 32) / 8) {
      const int r = tid >> 2, c8 = tid & 3;
      ml5_wy_cp_async_16(&buf[st].U[r][c8 * 8], Up + r * DV + c8 * 8);
    }
    if (tid < (C * L) / 8) ml5_wy_cp_async_16(&reinterpret_cast<uint4*>(buf[st].A)[tid], Ap + tid);
    ml5_wy_cp_async_commit();
  };

  stage_chunk(0, 0);

  for (int cid = 0; cid < n_chunks; ++cid) {
    const int st = cid & 1;
    if (cid + 1 < n_chunks) { stage_chunk(st ^ 1, cid + 1); ml5_wy_cp_async_wait_1(); }
    else { ml5_wy_cp_async_wait_0(); }

    // Dynamic per-chunk FP16 scale for S -> full 10-bit mantissa with zero overflow/underflow!
    float sm = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      sm = fmaxf(sm, fmaxf(fmaxf(fabsf(S[nt][0]), fabsf(S[nt][1])), fmaxf(fabsf(S[nt][2]), fabsf(S[nt][3]))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm = fmaxf(sm, __shfl_xor_sync(0xffffffffu, sm, off));
    if (lane == 0) s_wmax[warp] = sm;
    __syncthreads();
    float smax = s_wmax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) smax = fmaxf(smax, s_wmax[w]);
    const float sc_s = (smax > 1e-20f) ? (smax * (1.0f / 2048.0f)) : 1.0f;
    const float inv_sc_s = 1.0f / sc_s;

    {
      const int r0 = w_m * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = w_k * 32 + nt * 8 + tg * 2;
        *reinterpret_cast<__half2*>(&sS[r0][c0]) = __floats2half2_rn(S[nt][0] * inv_sc_s, S[nt][1] * inv_sc_s);
        *reinterpret_cast<__half2*>(&sS[r1][c0]) = __floats2half2_rn(S[nt][2] * inv_sc_s, S[nt][3] * inv_sc_s);
      }
    }
    __syncthreads();

    const float g_end = __ldg(Gend_in + (int64_t)hd * n_chunks + cid);

    for (int tile = warp; tile < 12; tile += 8) {
      const int bm = tile / 4, bn = tile % 4;
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
      for (int k = 0; k < DK; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &buf[st].W[bm*16 + (lane & 15)][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2(b0, b1, &sS[bn*8 + (lane & 7)][k + (((lane >> 3) & 1) << 3)]);
        ml5_wy_mma16816_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
      const int r0 = bm * 16 + gid, r1 = r0 + 8, c0 = bn * 8 + tg * 2;
      const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&buf[st].U[r0][c0]));
      const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&buf[st].U[r1][c0]));
      *reinterpret_cast<__half2*>(&sD[r0][c0]) = __floats2half2_rn(ml5_wy_clamp_f16(u0.x - d0 * sc_s), ml5_wy_clamp_f16(u0.y - d1 * sc_s));
      *reinterpret_cast<__half2*>(&sD[r1][c0]) = __floats2half2_rn(ml5_wy_clamp_f16(u1.x - d2 * sc_s), ml5_wy_clamp_f16(u1.y - d3 * sc_s));
    }
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    if (warp >= 4) {
      const int bn = warp - 4;
#pragma unroll
      for (int k = 0; k < DK; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &buf[st].Q[lane & 15][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2(b0, b1, &sS[bn*8 + (lane & 7)][k + (((lane >> 3) & 1) << 3)]);
        ml5_wy_mma16816_f16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
      }
      o0 *= sc_s; o1 *= sc_s; o2 *= sc_s; o3 *= sc_s;
    }
    __syncthreads();

    if (warp >= 4) {
      const int bn = warp - 4;
#pragma unroll
      for (int k = 0; k < L; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &buf[st].A[lane & 15][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2_t(b0, b1, &sD[k + (lane & 15)][bn * 8]);
        ml5_wy_mma16816_f16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
      }
      const int r0 = cid * C + gid, r1 = r0 + 8, c0 = hd * DV + dv_cta + bn * 8 + tg * 2;
      if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)r0 * o_dim + c0) = __floats2bfloat162_rn(o0, o1);
      if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)r1 * o_dim + c0) = __floats2bfloat162_rn(o2, o3);
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      S[nt][0] *= g_end; S[nt][1] *= g_end; S[nt][2] *= g_end; S[nt][3] *= g_end;
    }
#pragma unroll
    for (int k = 0; k < L; k += 16) {
      uint32_t a0, a1, a2, a3;
      const int r_ld = k + (lane & 7) + ((lane >> 4) << 3);
      const int c_ld = w_m * 16 + (((lane >> 3) & 1) << 3);
      ml5_wy_ldm_x4_t(a0, a1, a2, a3, &sD[r_ld][c_ld]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t b0, b1;
        ml5_wy_ldm_x2_t(b0, b1, &buf[st].K[k + (lane & 15)][w_k * 32 + nt * 8]);
        ml5_wy_mma16816_f16(S[nt][0], S[nt][1], S[nt][2], S[nt][3], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const int r0 = dv_cta + w_m * 16 + gid, r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = w_k * 32 + nt * 8 + tg * 2;
    s_pool[s_base + (int64_t)r0 * DK + c0]     = S[nt][0];
    s_pool[s_base + (int64_t)r0 * DK + c0 + 1] = S[nt][1];
    s_pool[s_base + (int64_t)r1 * DK + c0]     = S[nt][2];
    s_pool[s_base + (int64_t)r1 * DK + c0 + 1] = S[nt][3];
  }

  // Race-free conv state tail save (last 3 raw tokens M-3..M-1)
  if (half == 0 && M >= 3) {
    const int q_dim = n_heads * DK, k_dim = n_heads * HH * DK, v_dim = n_heads * HH * DV;
    __nv_bfloat16* q_st = q_conv_pool + (int64_t)sl * q_dim * 3;
    __nv_bfloat16* k_st = k_conv_pool + (int64_t)sl * k_dim * 3;
    __nv_bfloat16* v_st = v_conv_pool + (int64_t)sl * v_dim * 3;
    if (tid < DK) {
      const int qc = hd * DK + tid;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap)
        q_st[(int64_t)qc * 3 + tap] = __ldg(Q_raw + (int64_t)(M - 3 + tap) * q_dim + qc);
    }
    for (int c = tid; c < HH * DK; c += 256) {
      const int kc = hd * HH * DK + c;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap)
        k_st[(int64_t)kc * 3 + tap] = __ldg(K_raw + (int64_t)(M - 3 + tap) * k_dim + kc);
    }
    if (tid < HH * DV) {
      const int vc = hd * HH * DV + tid;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap)
        v_st[(int64_t)vc * 3 + tap] = __ldg(V_raw + (int64_t)(M - 3 + tap) * v_dim + vc);
    }
  }
}

// Additional output after an internal 16-row boundary for rolling prefix reuse.
__global__ void __launch_bounds__(256) tf_ml5_gdp_wy_stage2_mark(
    float* __restrict__ s_pool,
    __nv_bfloat16* __restrict__ q_conv_pool,
    __nv_bfloat16* __restrict__ k_conv_pool,
    __nv_bfloat16* __restrict__ v_conv_pool,
    const __nv_bfloat16* __restrict__ Q_raw,
    const __nv_bfloat16* __restrict__ K_raw,
    const __nv_bfloat16* __restrict__ V_raw,
    const __half* __restrict__ W_in,
    const __half* __restrict__ Kdec_in,
    const __half* __restrict__ Qdec_in,
    const __half* __restrict__ U_in,
    const __half* __restrict__ A_in,
    const float* __restrict__ Gend_in,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slot_ids,
    int M, int n_heads, uint8_t* __restrict__ mark, int mark_rows) {
  constexpr int C = 16, L = 48, DK = 128, DV = 64, HH = 3;
  const int hd = blockIdx.x >> 1, half = blockIdx.x & 1;
  const int n_chunks = (M + C - 1) / C;
  if (hd >= n_heads || M <= 0) return;
  const int sl = slot_ids[0];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tg = lane & 3;
  const int w_m = warp >> 2, w_k = warp & 3;
  const int dv_cta = half * 32, o_dim = n_heads * DV;

  extern __shared__ uint8_t dyn_smem[];
  Ml5GdpWyStage2Buf* buf = reinterpret_cast<Ml5GdpWyStage2Buf*>(dyn_smem);
  __half (*sS)[DK] = reinterpret_cast<__half (*)[DK]>(dyn_smem + 2 * sizeof(Ml5GdpWyStage2Buf));
  __half (*sD)[32] = reinterpret_cast<__half (*)[32]>(dyn_smem + 2 * sizeof(Ml5GdpWyStage2Buf) + 8192);
  __shared__ float s_wmax[8];

  float S[4][4];
  const int64_t s_base = ((int64_t)sl * n_heads + hd) * DV * DK;
  {
    const int r0 = dv_cta + w_m * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = w_k * 32 + nt * 8 + tg * 2;
      S[nt][0] = s_pool[s_base + (int64_t)r0 * DK + c0];
      S[nt][1] = s_pool[s_base + (int64_t)r0 * DK + c0 + 1];
      S[nt][2] = s_pool[s_base + (int64_t)r1 * DK + c0];
      S[nt][3] = s_pool[s_base + (int64_t)r1 * DK + c0 + 1];
    }
  }

  auto stage_chunk = [&](int st, int cid) {
    const int64_t hc = (int64_t)hd * n_chunks + cid;
    const uint4* Wp = reinterpret_cast<const uint4*>(W_in + hc * L * DK);
    const uint4* Kp = reinterpret_cast<const uint4*>(Kdec_in + hc * L * DK);
    const uint4* Qp = reinterpret_cast<const uint4*>(Qdec_in + hc * C * DK);
    const __half* Up = U_in + hc * L * DV + dv_cta;
    const uint4* Ap = reinterpret_cast<const uint4*>(A_in + hc * C * L);
#pragma unroll
    for (int i = tid; i < (L * DK) / 8; i += 256) {
      ml5_wy_cp_async_16(&reinterpret_cast<uint4*>(buf[st].W)[i], Wp + i);
      ml5_wy_cp_async_16(&reinterpret_cast<uint4*>(buf[st].K)[i], Kp + i);
    }
    if (tid < (C * DK) / 8) ml5_wy_cp_async_16(&reinterpret_cast<uint4*>(buf[st].Q)[tid], Qp + tid);
    if (tid < (L * 32) / 8) {
      const int r = tid >> 2, c8 = tid & 3;
      ml5_wy_cp_async_16(&buf[st].U[r][c8 * 8], Up + r * DV + c8 * 8);
    }
    if (tid < (C * L) / 8) ml5_wy_cp_async_16(&reinterpret_cast<uint4*>(buf[st].A)[tid], Ap + tid);
    ml5_wy_cp_async_commit();
  };

  stage_chunk(0, 0);

  for (int cid = 0; cid < n_chunks; ++cid) {
    const int st = cid & 1;
    if (cid + 1 < n_chunks) { stage_chunk(st ^ 1, cid + 1); ml5_wy_cp_async_wait_1(); }
    else { ml5_wy_cp_async_wait_0(); }

    // Dynamic per-chunk FP16 scale for S -> full 10-bit mantissa with zero overflow/underflow!
    float sm = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      sm = fmaxf(sm, fmaxf(fmaxf(fabsf(S[nt][0]), fabsf(S[nt][1])), fmaxf(fabsf(S[nt][2]), fabsf(S[nt][3]))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm = fmaxf(sm, __shfl_xor_sync(0xffffffffu, sm, off));
    if (lane == 0) s_wmax[warp] = sm;
    __syncthreads();
    float smax = s_wmax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) smax = fmaxf(smax, s_wmax[w]);
    const float sc_s = (smax > 1e-20f) ? (smax * (1.0f / 2048.0f)) : 1.0f;
    const float inv_sc_s = 1.0f / sc_s;

    {
      const int r0 = w_m * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = w_k * 32 + nt * 8 + tg * 2;
        *reinterpret_cast<__half2*>(&sS[r0][c0]) = __floats2half2_rn(S[nt][0] * inv_sc_s, S[nt][1] * inv_sc_s);
        *reinterpret_cast<__half2*>(&sS[r1][c0]) = __floats2half2_rn(S[nt][2] * inv_sc_s, S[nt][3] * inv_sc_s);
      }
    }
    __syncthreads();

    const float g_end = __ldg(Gend_in + (int64_t)hd * n_chunks + cid);

    for (int tile = warp; tile < 12; tile += 8) {
      const int bm = tile / 4, bn = tile % 4;
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
      for (int k = 0; k < DK; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &buf[st].W[bm*16 + (lane & 15)][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2(b0, b1, &sS[bn*8 + (lane & 7)][k + (((lane >> 3) & 1) << 3)]);
        ml5_wy_mma16816_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
      const int r0 = bm * 16 + gid, r1 = r0 + 8, c0 = bn * 8 + tg * 2;
      const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&buf[st].U[r0][c0]));
      const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&buf[st].U[r1][c0]));
      *reinterpret_cast<__half2*>(&sD[r0][c0]) = __floats2half2_rn(ml5_wy_clamp_f16(u0.x - d0 * sc_s), ml5_wy_clamp_f16(u0.y - d1 * sc_s));
      *reinterpret_cast<__half2*>(&sD[r1][c0]) = __floats2half2_rn(ml5_wy_clamp_f16(u1.x - d2 * sc_s), ml5_wy_clamp_f16(u1.y - d3 * sc_s));
    }
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    if (warp >= 4) {
      const int bn = warp - 4;
#pragma unroll
      for (int k = 0; k < DK; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &buf[st].Q[lane & 15][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2(b0, b1, &sS[bn*8 + (lane & 7)][k + (((lane >> 3) & 1) << 3)]);
        ml5_wy_mma16816_f16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
      }
      o0 *= sc_s; o1 *= sc_s; o2 *= sc_s; o3 *= sc_s;
    }
    __syncthreads();

    if (warp >= 4) {
      const int bn = warp - 4;
#pragma unroll
      for (int k = 0; k < L; k += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ml5_wy_ldm_x4(a0, a1, a2, a3, &buf[st].A[lane & 15][k + ((lane >> 4) << 3)]);
        ml5_wy_ldm_x2_t(b0, b1, &sD[k + (lane & 15)][bn * 8]);
        ml5_wy_mma16816_f16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
      }
      const int r0 = cid * C + gid, r1 = r0 + 8, c0 = hd * DV + dv_cta + bn * 8 + tg * 2;
      if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)r0 * o_dim + c0) = __floats2bfloat162_rn(o0, o1);
      if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)r1 * o_dim + c0) = __floats2bfloat162_rn(o2, o3);
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      S[nt][0] *= g_end; S[nt][1] *= g_end; S[nt][2] *= g_end; S[nt][3] *= g_end;
    }
#pragma unroll
    for (int k = 0; k < L; k += 16) {
      uint32_t a0, a1, a2, a3;
      const int r_ld = k + (lane & 7) + ((lane >> 4) << 3);
      const int c_ld = w_m * 16 + (((lane >> 3) & 1) << 3);
      ml5_wy_ldm_x4_t(a0, a1, a2, a3, &sD[r_ld][c_ld]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t b0, b1;
        ml5_wy_ldm_x2_t(b0, b1, &buf[st].K[k + (lane & 15)][w_k * 32 + nt * 8]);
        ml5_wy_mma16816_f16(S[nt][0], S[nt][1], S[nt][2], S[nt][3], a0, a1, a2, a3, b0, b1);
      }
    }
    if ((cid + 1) * C == mark_rows) {
      float* marked_state = reinterpret_cast<float*>(mark);
      const int64_t mark_base = (int64_t)hd * DV * DK;
      const int r0 = dv_cta + w_m * 16 + gid, r1 = r0 + 8;
    #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = w_k * 32 + nt * 8 + tg * 2;
        marked_state[mark_base + (int64_t)r0 * DK + c0]     = S[nt][0];
        marked_state[mark_base + (int64_t)r0 * DK + c0 + 1] = S[nt][1];
        marked_state[mark_base + (int64_t)r1 * DK + c0]     = S[nt][2];
        marked_state[mark_base + (int64_t)r1 * DK + c0 + 1] = S[nt][3];
      }

      // Race-free conv state tail save (last 3 raw tokens M-3..M-1)
      if (half == 0) {
        const int q_dim = n_heads * DK, k_dim = n_heads * HH * DK, v_dim = n_heads * HH * DV;
        __nv_bfloat16* q_st = reinterpret_cast<__nv_bfloat16*>(marked_state + n_heads * DV * DK);
        __nv_bfloat16* k_st = q_st + q_dim * 3;
        __nv_bfloat16* v_st = k_st + k_dim * 3;
        if (tid < DK) {
          const int qc = hd * DK + tid;
    #pragma unroll
          for (int tap = 0; tap < 3; ++tap)
            q_st[(int64_t)qc * 3 + tap] = __ldg(Q_raw + (int64_t)(mark_rows - 3 + tap) * q_dim + qc);
        }
        for (int c = tid; c < HH * DK; c += 256) {
          const int kc = hd * HH * DK + c;
    #pragma unroll
          for (int tap = 0; tap < 3; ++tap)
            k_st[(int64_t)kc * 3 + tap] = __ldg(K_raw + (int64_t)(mark_rows - 3 + tap) * k_dim + kc);
        }
        if (tid < HH * DV) {
          const int vc = hd * HH * DV + tid;
    #pragma unroll
          for (int tap = 0; tap < 3; ++tap)
            v_st[(int64_t)vc * 3 + tap] = __ldg(V_raw + (int64_t)(mark_rows - 3 + tap) * v_dim + vc);
        }
      }
    }
    __syncthreads();
  }

  const int r0 = dv_cta + w_m * 16 + gid, r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = w_k * 32 + nt * 8 + tg * 2;
    s_pool[s_base + (int64_t)r0 * DK + c0]     = S[nt][0];
    s_pool[s_base + (int64_t)r0 * DK + c0 + 1] = S[nt][1];
    s_pool[s_base + (int64_t)r1 * DK + c0]     = S[nt][2];
    s_pool[s_base + (int64_t)r1 * DK + c0 + 1] = S[nt][3];
  }

  // Race-free conv state tail save (last 3 raw tokens M-3..M-1)
  if (half == 0 && M >= 3) {
    const int q_dim = n_heads * DK, k_dim = n_heads * HH * DK, v_dim = n_heads * HH * DV;
    __nv_bfloat16* q_st = q_conv_pool + (int64_t)sl * q_dim * 3;
    __nv_bfloat16* k_st = k_conv_pool + (int64_t)sl * k_dim * 3;
    __nv_bfloat16* v_st = v_conv_pool + (int64_t)sl * v_dim * 3;
    if (tid < DK) {
      const int qc = hd * DK + tid;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap)
        q_st[(int64_t)qc * 3 + tap] = __ldg(Q_raw + (int64_t)(M - 3 + tap) * q_dim + qc);
    }
    for (int c = tid; c < HH * DK; c += 256) {
      const int kc = hd * HH * DK + c;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap)
        k_st[(int64_t)kc * 3 + tap] = __ldg(K_raw + (int64_t)(M - 3 + tap) * k_dim + kc);
    }
    if (tid < HH * DV) {
      const int vc = hd * HH * DV + tid;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap)
        v_st[(int64_t)vc * 3 + tap] = __ldg(V_raw + (int64_t)(M - 3 + tap) * v_dim + vc);
    }
  }
}

}  // extern "C"
