// Modified for Q36 on 2026-12-20. Portions from palmsnipe 176fe07 (Apache-2.0).
// Mistral 5 Flash Turbo Speculative Decode CUDA kernels (sm_121a, 0-spill):
// 1. tf_ml5_mxfp4_lm_head_argmax_part: fused MXFP4 shortlist draft lm_head (sm_121a cvt.rn.f16x2.e2m1x2 + L1::no_allocate).
// 2. tf_ml5_mxfp4_lm_head_argmax_conf_part: same + online sum_exp for 0-cost exact softmax top-1 confidence!
// 3. tf_ml5_mxfp4_moe_w1_grouped_small: fallback chunked MXFP4 MoE W1 for K != 1536.
// 4. tf_ml5_mxfp4_moe_w1_v3_fused_rot: full-sX coalesced sm_121a MXFP4 MoE W1 + FUSED EXL3 W2 rot_in (K=1536)!
// 5. tf_ml5_exl3_moe_w2_k3_grouped_sk2: AHEAD-pipelined + L1::no_allocate EXL3 K=3 MoE W2 Tensor Core (SK=4).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace ml5_turbo {

__device__ __forceinline__ uint4 ld_noalloc_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint8_t ld_noalloc_u8(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return (uint8_t)v;
}

// Blackwell sm_121a native 1-instruction E2M1x2 -> FP16x2 decode (fallback on older arches).
__device__ __forceinline__ half2 cvt_e2m1x2_f16x2(uint8_t b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
  uint32_t out;
  const uint32_t in = (uint32_t)b;
  asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.f16x2.e2m1x2 %0, a; }" : "=r"(out) : "r"(in));
  return *reinterpret_cast<const half2*>(&out);
#else
  return __floats2half2_rn(fp4_e2m1(b & 0xFu), fp4_e2m1(b >> 4));
#endif
}

}  // namespace ml5_turbo

extern "C" {

// Fused MXFP4 shortlist draft lm_head + partial argmax (sm_121a cvt_e2m1x2_f16x2 + L1::no_allocate -> ~218 GB/s).
// Grid: (num_parts=256, B, 1), Block: 128 (4 warps). Static smem: ~11.5 KiB (K <= 5632).
__global__ void __launch_bounds__(128) tf_ml5_mxfp4_lm_head_argmax_part(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int B, int N, int K, int num_parts) {
  const int part = blockIdx.x;
  const int b = blockIdx.y;
  if (b >= B || part >= num_parts) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ __align__(16) half sX[5632];
  __shared__ float s_wval[4];
  __shared__ int32_t s_wid[4];

  const uint4* x_src = reinterpret_cast<const uint4*>(X + (int64_t)b * K);
  const int n_vec8 = K >> 3;
  for (int i = tid; i < n_vec8; i += 128) {
    const uint4 xb = __ldg(x_src + i);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xb);
    half2 hp[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(bp[q]);
      hp[q] = __floats2half2_rn(f.x, f.y);
    }
    *reinterpret_cast<uint4*>(sX + i * 8) = *reinterpret_cast<const uint4*>(hp);
  }
  __syncthreads();

  const int rows_per_part = (N + num_parts - 1) / num_parts;
  const int r_begin = part * rows_per_part;
  const int r_end = (r_begin + rows_per_part < N) ? (r_begin + rows_per_part) : N;
  const int n_blocks = K >> 5;

  float best_v = -1e30f;
  int32_t best_id = 0x7fffffff;

  for (int row = r_begin + warp; row < r_end; row += 4) {
    const uint4* codes16 = reinterpret_cast<const uint4*>(w_codes + (int64_t)row * (K >> 1));
    const uint8_t* scales = w_scales + (int64_t)row * n_blocks;
    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
      const uint4 packed = ml5_turbo::ld_noalloc_v4(codes16 + blk);
      const float sc = e8m0_to_f32(ml5_turbo::ld_noalloc_u8(scales + blk));
      const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
      const uint4* xv = reinterpret_cast<const uint4*>(sX + blk * 32);
      half2 d0 = __float2half2_rn(0.0f);
      half2 d1 = __float2half2_rn(0.0f);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 xq = xv[g];
        const half2* xp = reinterpret_cast<const half2*>(&xq);
        d0 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 0]), xp[0], d0);
        d1 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 1]), xp[1], d1);
        d0 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 2]), xp[2], d0);
        d1 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 3]), xp[3], d1);
      }
      const float2 f0 = __half22float2(__hadd2(d0, d1));
      acc = fmaf(f0.x + f0.y, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      const int32_t gid = __ldg(token_ids + row);
      if (acc > best_v || (acc == best_v && gid < best_id)) {
        best_v = acc;
        best_id = gid;
      }
    }
  }

  if (lane == 0) {
    s_wval[warp] = best_v;
    s_wid[warp] = best_id;
  }
  __syncthreads();

  if (tid == 0) {
    float bv = s_wval[0];
    int32_t bi = s_wid[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (s_wval[w] > bv || (s_wval[w] == bv && s_wid[w] < bi)) {
        bv = s_wval[w];
        bi = s_wid[w];
      }
    }
    part_vals[(int64_t)b * num_parts + part] = bv;
    part_ids[(int64_t)b * num_parts + part] = bi;
  }
}

// Same fused MXFP4 shortlist draft lm_head + online log-sum-exp denominator + FREE Top-2 sibling!
// Outputs part_vals[b, part] (top-1), part_ids[b, part], part_vals2[b, part] (top-2), part_ids2[b, part], part_sumexp[b, part].
__global__ void __launch_bounds__(128) tf_ml5_mxfp4_lm_head_argmax_conf_part(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals2,
    int32_t* __restrict__ part_ids2,
    float* __restrict__ part_sumexp,
    int B, int N, int K, int num_parts) {
  const int part = blockIdx.x;
  const int b = blockIdx.y;
  if (b >= B || part >= num_parts) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ __align__(16) half sX[5632];
  __shared__ float s_wval[4];
  __shared__ int32_t s_wid[4];
  __shared__ float s_wval2[4];
  __shared__ int32_t s_wid2[4];
  __shared__ float s_wsum[4];

  const uint4* x_src = reinterpret_cast<const uint4*>(X + (int64_t)b * K);
  const int n_vec8 = K >> 3;
  for (int i = tid; i < n_vec8; i += 128) {
    const uint4 xb = __ldg(x_src + i);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xb);
    half2 hp[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(bp[q]);
      hp[q] = __floats2half2_rn(f.x, f.y);
    }
    *reinterpret_cast<uint4*>(sX + i * 8) = *reinterpret_cast<const uint4*>(hp);
  }
  __syncthreads();

  const int rows_per_part = (N + num_parts - 1) / num_parts;
  const int r_begin = part * rows_per_part;
  const int r_end = (r_begin + rows_per_part < N) ? (r_begin + rows_per_part) : N;
  const int n_blocks = K >> 5;

  float best_v = -1e30f;
  int32_t best_id = 0x7fffffff;
  float best2_v = -1e30f;
  int32_t best2_id = 0x7fffffff;
  float sum_exp = 0.0f;

  for (int row = r_begin + warp; row < r_end; row += 4) {
    const uint4* codes16 = reinterpret_cast<const uint4*>(w_codes + (int64_t)row * (K >> 1));
    const uint8_t* scales = w_scales + (int64_t)row * n_blocks;
    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
      const uint4 packed = ml5_turbo::ld_noalloc_v4(codes16 + blk);
      const float sc = e8m0_to_f32(ml5_turbo::ld_noalloc_u8(scales + blk));
      const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
      const uint4* xv = reinterpret_cast<const uint4*>(sX + blk * 32);
      half2 d0 = __float2half2_rn(0.0f);
      half2 d1 = __float2half2_rn(0.0f);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 xq = xv[g];
        const half2* xp = reinterpret_cast<const half2*>(&xq);
        d0 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 0]), xp[0], d0);
        d1 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 1]), xp[1], d1);
        d0 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 2]), xp[2], d0);
        d1 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 3]), xp[3], d1);
      }
      const float2 f0 = __half22float2(__hadd2(d0, d1));
      acc = fmaf(f0.x + f0.y, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      const int32_t gid = __ldg(token_ids + row);
      if (acc > best_v) {
        sum_exp = sum_exp * __expf(best_v - acc) + 1.0f;
        best2_v = best_v;
        best2_id = best_id;
        best_v = acc;
        best_id = gid;
      } else {
        sum_exp += __expf(acc - best_v);
        if (acc == best_v && gid < best_id) {
          best2_v = best_v;
          best2_id = best_id;
          best_id = gid;
        } else if (acc > best2_v || (acc == best2_v && gid < best2_id)) {
          best2_v = acc;
          best2_id = gid;
        }
      }
    }
  }

  if (lane == 0) {
    s_wval[warp] = best_v;
    s_wid[warp] = best_id;
    s_wval2[warp] = best2_v;
    s_wid2[warp] = best2_id;
    s_wsum[warp] = sum_exp;
  }
  __syncthreads();

  if (tid == 0) {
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
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      ins(s_wval[w], s_wid[w]);
      ins(s_wval2[w], s_wid2[w]);
    }
    float z = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (s_wsum[w] > 0.0f) z += s_wsum[w] * __expf(s_wval[w] - bv1);
    }
    const int64_t out_idx = (int64_t)b * num_parts + part;
    part_vals[out_idx] = bv1;
    part_ids[out_idx] = bi1;
    part_vals2[out_idx] = bv2;
    part_ids2[out_idx] = bi2;
    part_sumexp[out_idx] = z;
  }
}

// High-occupancy deduplicated multi-token MXFP4 MoE W1 + Clamped ReLU^2 for B = 2..31 (generic K fallback).
// Grid: ((N + 15) / 16, max_tiles, 1), Block: 128.
__global__ void __launch_bounds__(128) tf_ml5_mxfp4_moe_w1_grouped_small(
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
  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int row0 = blockIdx.x * 16 + hw * 2;

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int nb = tile_cnt[tile_id];
  const int n_blocks = K >> 5;
  const int k_half = K >> 1;

  __shared__ __align__(16) half sX[8][512];
  __shared__ int32_t s_tok[8];
  __shared__ int32_t s_slot[8];

  for (int m0 = 0; m0 < nb; m0 += 8) {
    const int rn = (nb - m0 < 8) ? (nb - m0) : 8;
    if (tid < rn) {
      s_tok[tid] = sorted_tok[start + m0 + tid];
      s_slot[tid] = sorted_slot[start + m0 + tid];
    }
    __syncthreads();

    float acc0[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    float acc1[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    for (int k0 = 0; k0 < K; k0 += 512) {
      const int chunk_k = (K - k0 < 512) ? (K - k0) : 512;
      const int n_vec8 = chunk_k >> 3;
      for (int m = 0; m < rn; ++m) {
        const uint4* x_src = reinterpret_cast<const uint4*>(X + (int64_t)s_tok[m] * K + k0);
        for (int i = tid; i < n_vec8; i += 128) {
          const uint4 xb = __ldg(x_src + i);
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xb);
          half2 hp[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(bp[q]);
            hp[q] = __floats2half2_rn(f.x, f.y);
          }
          *reinterpret_cast<uint4*>(sX[m] + i * 8) = *reinterpret_cast<const uint4*>(hp);
        }
      }
      __syncthreads();

      const int blk = (k0 >> 5) + hlane;
      if (blk < n_blocks) {
        const int sx_off = hlane * 32;
        if (row0 < N) {
          const int64_t ridx = (int64_t)e * N + row0;
          const uint4 packed = ml5_turbo::ld_noalloc_v4(reinterpret_cast<const uint4*>(w1_codes + ridx * k_half) + blk);
          const float sc = e8m0_to_f32(ml5_turbo::ld_noalloc_u8(w1_scales + ridx * n_blocks + blk));
          const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
          half2 w[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) w[i] = ml5_turbo::cvt_e2m1x2_f16x2(pb[i]);
          for (int m = 0; m < rn; ++m) {
            const uint4* xv = reinterpret_cast<const uint4*>(sX[m] + sx_off);
            half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const uint4 xq = xv[g];
              const half2* xp = reinterpret_cast<const half2*>(&xq);
              d0 = __hfma2(w[g * 4 + 0], xp[0], d0);
              d1 = __hfma2(w[g * 4 + 1], xp[1], d1);
              d0 = __hfma2(w[g * 4 + 2], xp[2], d0);
              d1 = __hfma2(w[g * 4 + 3], xp[3], d1);
            }
            const float2 f0 = __half22float2(__hadd2(d0, d1));
            acc0[m] = fmaf(f0.x + f0.y, sc, acc0[m]);
          }
        }
        if (row0 + 1 < N) {
          const int64_t ridx = (int64_t)e * N + (row0 + 1);
          const uint4 packed = ml5_turbo::ld_noalloc_v4(reinterpret_cast<const uint4*>(w1_codes + ridx * k_half) + blk);
          const float sc = e8m0_to_f32(ml5_turbo::ld_noalloc_u8(w1_scales + ridx * n_blocks + blk));
          const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
          half2 w[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) w[i] = ml5_turbo::cvt_e2m1x2_f16x2(pb[i]);
          for (int m = 0; m < rn; ++m) {
            const uint4* xv = reinterpret_cast<const uint4*>(sX[m] + sx_off);
            half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const uint4 xq = xv[g];
              const half2* xp = reinterpret_cast<const half2*>(&xq);
              d0 = __hfma2(w[g * 4 + 0], xp[0], d0);
              d1 = __hfma2(w[g * 4 + 1], xp[1], d1);
              d0 = __hfma2(w[g * 4 + 2], xp[2], d0);
              d1 = __hfma2(w[g * 4 + 3], xp[3], d1);
            }
            const float2 f0 = __half22float2(__hadd2(d0, d1));
            acc1[m] = fmaf(f0.x + f0.y, sc, acc1[m]);
          }
        }
      }
      __syncthreads();
    }

    if (row0 < N) {
      for (int m = 0; m < rn; ++m) {
        float v = acc0[m];
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hlane == 0) {
          const float c = clamp_scale * tanhf(v * inv_clamp_scale);
          const float r = c > 0.0f ? c : 0.0f;
          const int out_row = s_tok[m] * topk + s_slot[m];
          inter[(int64_t)out_row * N + row0] = __float2bfloat16(r * r);
        }
      }
    }
    if (row0 + 1 < N) {
      for (int m = 0; m < rn; ++m) {
        float v = acc1[m];
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hlane == 0) {
          const float c = clamp_scale * tanhf(v * inv_clamp_scale);
          const float r = c > 0.0f ? c : 0.0f;
          const int out_row = s_tok[m] * topk + s_slot[m];
          inter[(int64_t)out_row * N + (row0 + 1)] = __float2bfloat16(r * r);
        }
      }
    }
    __syncthreads();
  }
}

// Fast-path K=1536 MXFP4 MoE W1 + Clamped ReLU^2 + FUSED EXL3 W2 rot_in (204 GB/s, 64 regs, 0 spills)!
// Eliminates all 36 exl3_moe_w2_rot_in_inplace launches and 77 MB DRAM round-trips per verify round!
// Grid: (N / 128, max_tiles, 1), Block: 256 (16 half-warps = 8 warps).
__global__ void __launch_bounds__(256) tf_ml5_mxfp4_moe_w1_v3_fused_rot(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    half* __restrict__ out_xh,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  const int tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const int col0_blk = blockIdx.x * 128;
  if (col0_blk >= N) return;

  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int nb = tile_cnt[tile_id];
  const int n_blocks = K >> 5;
  const int k_half = K >> 1;

  __shared__ __align__(16) half sX[8][1536];
  __shared__ __align__(16) float sOut[8][128];
  __shared__ int32_t s_tok[8];
  __shared__ int32_t s_slot[8];

  for (int m0 = 0; m0 < nb; m0 += 8) {
    const int rn = (nb - m0 < 8) ? (nb - m0) : 8;
    if (tid < rn) {
      s_tok[tid] = sorted_tok[start + m0 + tid];
      s_slot[tid] = sorted_slot[start + m0 + tid];
    }
    __syncthreads();

    const int n_vec8 = K >> 3;
    for (int idx = tid; idx < rn * n_vec8; idx += 256) {
      const int m = idx / n_vec8;
      const int v = idx - m * n_vec8;
      const uint4 xb = __ldg(reinterpret_cast<const uint4*>(X + (int64_t)s_tok[m] * K) + v);
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xb);
      half2 hp[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(bp[q]);
        hp[q] = __floats2half2_rn(f.x, f.y);
      }
      *reinterpret_cast<uint4*>(sX[m] + v * 8) = *reinterpret_cast<const uint4*>(hp);
    }
    __syncthreads();

    for (int p = 0; p < 8; ++p) {
      const int r_local = p * 16 + hw;
      const int row = col0_blk + r_local;
      const int64_t ridx = (int64_t)e * N + row;
      const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_codes + ridx * k_half);
      const uint8_t* s_ptr = w1_scales + ridx * n_blocks;
      float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
      for (int b0 = 0; b0 < 48; b0 += 16) {
        const int blk = b0 + hlane;
        const uint4 packed = ml5_turbo::ld_noalloc_v4(w_ptr + blk);
        const float sc = e8m0_to_f32(ml5_turbo::ld_noalloc_u8(s_ptr + blk));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
        half2 w[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = ml5_turbo::cvt_e2m1x2_f16x2(pb[i]);
        const int sx_off = blk * 32;
        for (int m = 0; m < rn; ++m) {
          const uint4* xv = reinterpret_cast<const uint4*>(sX[m] + sx_off);
          half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const uint4 xq = xv[g];
            const half2* xp = reinterpret_cast<const half2*>(&xq);
            d0 = __hfma2(w[g * 4 + 0], xp[0], d0);
            d1 = __hfma2(w[g * 4 + 1], xp[1], d1);
            d0 = __hfma2(w[g * 4 + 2], xp[2], d0);
            d1 = __hfma2(w[g * 4 + 3], xp[3], d1);
          }
          const float2 f0 = __half22float2(__hadd2(d0, d1));
          acc[m] = fmaf(f0.x + f0.y, sc, acc[m]);
        }
      }
      for (int m = 0; m < rn; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hlane == 0) {
          const float c = clamp_scale * tanhf(v * inv_clamp_scale);
          const float r = c > 0.0f ? c : 0.0f;
          sOut[m][r_local] = __bfloat162float(__float2bfloat16(r * r));
        }
      }
    }
    __syncthreads();

    if (w2_suh == nullptr) {
      if (warp < rn) {
        const float4 x4 = *reinterpret_cast<const float4*>(&sOut[warp][4 * lane]);
        const int out_row = s_tok[warp] * topk + s_slot[warp];
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out_xh) + ((int64_t)out_row * N + col0_blk) / 2 + 2 * lane;
        out2[0] = __floats2bfloat162_rn(x4.x, x4.y);
        out2[1] = __floats2bfloat162_rn(x4.z, x4.w);
      }
    } else {
      float su[4];
      ml5_exl3::load4_f16(w2_suh + (int64_t)e * N + col0_blk + 4 * lane, su);
      if (warp < rn) {
        const float4 x4 = *reinterpret_cast<const float4*>(&sOut[warp][4 * lane]);
        float v[4] = { x4.x * su[0], x4.y * su[1], x4.z * su[2], x4.w * su[3] };
        ml5_exl3::fwht128(v, lane);
        v[0] *= ml5_exl3::HAD_SCALE;
        v[1] *= ml5_exl3::HAD_SCALE;
        v[2] *= ml5_exl3::HAD_SCALE;
        v[3] *= ml5_exl3::HAD_SCALE;
        const int out_row = s_tok[warp] * topk + s_slot[warp];
        ml5_exl3::store4_f16(out_xh + (int64_t)out_row * N + col0_blk + 4 * lane, v);
      }
    }
    __syncthreads();
  }
}

// Deduplicated multi-token EXL3 K=3 MoE W2 Tensor Core with MiaAI AHEAD pipelining + L1::no_allocate + SK=4!
// Measured on GB10: 200.6 GB/s (vs 147.3 GB/s -> -4.56 ms/round across 36 MoE layers, cos=0.9999999, 0 spills).
// Grid: (N / 128, 4, max_tiles), Block: 128 (4 warps). Static smem: 16 KiB.
__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w2_k3_grouped_sk2(
    const half* __restrict__ moe_inter_xh,
    const uint32_t* __restrict__ w2_trellis,
    const half* __restrict__ w2_svh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    const float* __restrict__ top_weights,
    float* __restrict__ out_f32,
    int topk, int N, int K) {
  constexpr int TW = ml5_exl3::tile_words<3>();
  constexpr int LW = ml5_exl3::lane_words<3>();
  constexpr int WK = 4;
  const int SK = gridDim.y;

  const int tile_id = blockIdx.z;
  if (tile_id >= d_num_tiles[0]) return;
  const int nb_col = blockIdx.x;
  const int split = blockIdx.y;
  if (nb_col * 128 >= N || split >= SK) return;

  __shared__ __align__(16) float red[WK][8][128];
  __shared__ int32_t s_tok[8];
  __shared__ int32_t s_slot[8];
  __shared__ float s_wt[8];

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int cnt = tile_cnt[tile_id];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int k_tiles = K >> 4;
  const int n_tiles = N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int64_t exp_words = (int64_t)k_tiles * stride_k;
  const uint32_t* T = w2_trellis + (int64_t)e * exp_words + (int64_t)(nb_col * 8) * TW;
  const int col0 = nb_col * 128;

  const int total_workers = SK * WK;
  const int worker_id = split * WK + warp;
  const int kt_begin = (worker_id * k_tiles) / total_workers;
  const int kt_end = ((worker_id + 1) * k_tiles) / total_workers;

  ml5_exl3::CachePolicy<TF_M5_L2> policy;
  if constexpr (TF_M5_L2 == 4) {
    // More than eight routes reuse this tile in a second iteration.
    if (cnt > 8) policy.first = policy.last;
  }
  for (int m0 = 0; m0 < cnt; m0 += 8) {
    const int rn = (cnt - m0 < 8) ? (cnt - m0) : 8;
    if (tid < rn) {
      const int tok = sorted_tok[start + m0 + tid];
      const int sl = sorted_slot[start + m0 + tid];
      s_tok[tid] = tok;
      s_slot[tid] = sl;
      s_wt[tid] = top_weights[(int64_t)tok * topk + sl];
    }
    __syncthreads();

    const int r_idx = (g < rn) ? g : (rn - 1);
    const half* x0 = moe_inter_xh + (int64_t)(s_tok[r_idx] * topk + s_slot[r_idx]) * K;

    float acc[8][2][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][h][c] = 0.0f;

    if (kt_begin < kt_end) {
      uint32_t cur[8 * LW], nxt[8 * LW];
      ml5_exl3::load_step_words<3>(T + (int64_t)kt_begin * stride_k, lane, cur, policy);
#pragma unroll 1
      for (int kt = kt_begin; kt < kt_end; ++kt) {
        if (kt + 1 < kt_end) {
          ml5_exl3::load_step_words<3>(T + (int64_t)(kt + 1) * stride_k, lane, nxt, policy);
        }
        const uint32_t x_lo = policy.activation(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
        const uint32_t x_hi = policy.activation(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
        const uint32_t a[4] = { x_lo, x_lo, x_hi, x_hi };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b0[2], b1[2];
          ml5_exl3::decode_lane_from_raw<3>(cur, j, lane, b0, b1);
          ml5_exl3::mma16816_f16(acc[j][0], a, b0);
          ml5_exl3::mma16816_f16(acc[j][1], a, b1);
        }
        if (kt + 1 < kt_end) {
#pragma unroll
          for (int q = 0; q < 8 * LW; ++q) cur[q] = nxt[q];
        }
      }
    }

    if (g < rn) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = j * 16 + h * 8 + 2 * t;
          *reinterpret_cast<float2*>(&red[warp][g][col]) = make_float2(acc[j][h][0], acc[j][h][1]);
        }
      }
    }
    __syncthreads();

    for (int r = warp; r < rn; r += WK) {
      float4 s = *reinterpret_cast<const float4*>(&red[0][r][4 * lane]);
#pragma unroll
      for (int w = 1; w < WK; ++w) {
        const float4 q = *reinterpret_cast<const float4*>(&red[w][r][4 * lane]);
        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
      }
      float v[4] = { s.x, s.y, s.z, s.w };
      ml5_exl3::fwht128(v, lane);
      float sv[4];
      ml5_exl3::load4_f16(w2_svh + (int64_t)e * N + col0 + 4 * lane, sv);
      const float wt = s_wt[r] * ml5_exl3::HAD_SCALE;
      // Atomic-free deterministic per-(slot, split) float4 store; reduced in fixed order by moe_reduce_slots_f32_to_bf16!
      const int slot_p = s_tok[r] * topk + s_slot[r];
      float* dst = out_f32 + (int64_t)(slot_p * SK + split) * N + col0 + 4 * lane;
      *reinterpret_cast<float4*>(dst) = make_float4(
          v[0] * wt * sv[0], v[1] * wt * sv[1], v[2] * wt * sv[2], v[3] * wt * sv[3]);
    }
    __syncthreads();
  }
}

} // extern "C"

namespace ml5_turbo {

// Deduplicated multi-token EXL3 (K=2 or K=3) MoE W1 Tensor Core + Clamped ReLU^2 + FUSED EXL3 W2 rot_in!
// Input `x_xh` [B, K] (FP16) is pre-rotated ONCE per layer with shared `w1_suh[K]` via `exl3_rot_in_bf16`.
// Eliminates redundant per-expert input rotations AND writes ready-to-MMA FP16 `moe_inter_xh` directly!
// Grid: (N / 128, max_tiles, 1), Block: 128 (4 warps). Static smem: 16 KiB.
template <int K_BITS, int Mode = TF_M5_L2>
__device__ __forceinline__ void exl3_moe_w1_grouped_fused_rot_body(
    const half* __restrict__ x_xh,
    const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  constexpr int TW = ml5_exl3::tile_words<K_BITS>();
  constexpr int LW = ml5_exl3::lane_words<K_BITS>();
  constexpr int WK = 4;

  const int tile_id = blockIdx.y;
  if (tile_id >= d_num_tiles[0]) return;
  const int nb_col = blockIdx.x;
  if (nb_col * 128 >= N) return;

  __shared__ __align__(16) float red[WK][8][128];
  __shared__ int32_t s_tok[8];
  __shared__ int32_t s_slot[8];

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int cnt = tile_cnt[tile_id];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int k_tiles = K >> 4;
  const int n_tiles = N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int64_t exp_words = (int64_t)k_tiles * stride_k;
  const uint32_t* T = w1_trellis + (int64_t)e * exp_words + (int64_t)(nb_col * 8) * TW;
  const int col0 = nb_col * 128;

  const int kt_begin = (warp * k_tiles) / WK;
  const int kt_end = ((warp + 1) * k_tiles) / WK;

  ml5_exl3::CachePolicy<Mode> policy;
  if constexpr (Mode == 4 && K_BITS == 3) {
    // More than eight routes reuse this tile in a second iteration.
    if (cnt > 8) policy.first = policy.last;
  }
  for (int m0 = 0; m0 < cnt; m0 += 8) {
    const int rn = (cnt - m0 < 8) ? (cnt - m0) : 8;
    if (tid < rn) {
      s_tok[tid] = sorted_tok[start + m0 + tid];
      s_slot[tid] = sorted_slot[start + m0 + tid];
    }
    __syncthreads();

    const int r_idx = (g < rn) ? g : (rn - 1);
    const half* x0 = x_xh + (int64_t)(s_tok[r_idx] * topk + s_slot[r_idx]) * K;

    float acc[8][2][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][h][c] = 0.0f;

    if (kt_begin < kt_end) {
      uint32_t cur[8 * LW], nxt[8 * LW];
      ml5_exl3::load_step_words<K_BITS>(T + (int64_t)kt_begin * stride_k, lane, cur, policy);
#pragma unroll 1
      for (int kt = kt_begin; kt < kt_end; ++kt) {
        if (kt + 1 < kt_end) {
          ml5_exl3::load_step_words<K_BITS>(T + (int64_t)(kt + 1) * stride_k, lane, nxt, policy);
        }
        const uint32_t x_lo = policy.activation(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
        const uint32_t x_hi = policy.activation(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
        const uint32_t a[4] = { x_lo, x_lo, x_hi, x_hi };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b0[2], b1[2];
          ml5_exl3::decode_lane_from_raw<K_BITS>(cur, j, lane, b0, b1);
          ml5_exl3::mma16816_f16(acc[j][0], a, b0);
          ml5_exl3::mma16816_f16(acc[j][1], a, b1);
        }
        if (kt + 1 < kt_end) {
#pragma unroll
          for (int q = 0; q < 8 * LW; ++q) cur[q] = nxt[q];
        }
      }
    }

    if (g < rn) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = j * 16 + h * 8 + 2 * t;
          *reinterpret_cast<float2*>(&red[warp][g][col]) = make_float2(acc[j][h][0], acc[j][h][1]);
        }
      }
    }
    __syncthreads();

    float sv[4];
    ml5_exl3::load4_f16(w1_svh + (int64_t)e * N + col0 + 4 * lane, sv);
    float su2[4];
    if (w2_suh != nullptr) {
      ml5_exl3::load4_f16(w2_suh + (int64_t)e * N + col0 + 4 * lane, su2);
    }

    for (int r = warp; r < rn; r += WK) {
      float4 s = *reinterpret_cast<const float4*>(&red[0][r][4 * lane]);
#pragma unroll
      for (int w = 1; w < WK; ++w) {
        const float4 q = *reinterpret_cast<const float4*>(&red[w][r][4 * lane]);
        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
      }
      float v[4] = { s.x, s.y, s.z, s.w };
      ml5_exl3::fwht128(v, lane);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float pre = v[q] * (ml5_exl3::HAD_SCALE * sv[q]);
        const float c = clamp_scale * tanhf(pre * inv_clamp_scale);
        const float rv = c > 0.0f ? c : 0.0f;
        v[q] = __bfloat162float(__float2bfloat16(rv * rv));
      }
      const int out_row = s_tok[r] * topk + s_slot[r];
      if (w2_suh != nullptr) {
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] *= su2[q];
        ml5_exl3::fwht128(v, lane);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] *= ml5_exl3::HAD_SCALE;
        ml5_exl3::store4_f16(reinterpret_cast<half*>(out_inter) + (int64_t)out_row * N + col0 + 4 * lane, v);
      } else {
        ml5_exl3::store4_bf16(reinterpret_cast<__nv_bfloat16*>(out_inter) + (int64_t)out_row * N + col0 + 4 * lane, v);
      }
    }
    __syncthreads();
  }
}

// K3 occupies 24 words per 16x16 tile. Select the same two words as
// lane_start<3> with one conditional wrap and keep the loads cacheable.

__device__ __forceinline__ void decode_k3_cached(const uint32_t* tile, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
  const int bit = (lane * 24 + 768 - 13);
  const int word = bit >> 5;
  const int off = bit & 31;
  const int i = word >= 24 ? word - 24 : word;
  const int j = i == 23 ? 0 : i + 1;
  const uint32_t a = __ldg(tile+i);
  const uint32_t b = __ldg(tile+j);
  uint32_t hi = __funnelshift_l(b,a,off);
  uint32_t mid = b << off;
  uint32_t s[8];
#pragma unroll
  for (int q=0;q<8;q++) s[q]=ml5_exl3::window16(hi,mid,0,q*3);
  b0[0]=ml5_exl3::decode2_mul1(s[0],s[1]);
  b0[1]=ml5_exl3::decode2_mul1(s[2],s[3]);
  b1[0]=ml5_exl3::decode2_mul1(s[4],s[5]);
  b1[1]=ml5_exl3::decode2_mul1(s[6],s[7]);
}
// B2-b: Native Large-M (BM=32 or BM=64) EXL3 MoE W1 Prefill Tensor Core + Clamped ReLU^2 + Fused W2 rot_in!
// 4 warps split across N=128 (32 cols/warp = 2 trellis tiles/warp); each decoded weight multiplies M_SUB=BM/16
// activation tiles (4x-8x less trellis decoding than M=8), with ZERO __syncthreads() inside the K loop and 4 KiB smem!
template <int K_BITS, int BM, bool Flash = false, bool Packed = false>
__device__ __forceinline__ void exl3_moe_w1_prefill_bm_body(
    const half* __restrict__ x_xh,
    const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  constexpr int TW = ml5_exl3::tile_words<K_BITS>();
  constexpr int M_SUB = BM / 16;
  __shared__ __align__(16) float red[8][128];
  __shared__ int s_p[BM];

  const int nb_col = blockIdx.x;
  const int tile_idx = blockIdx.y;
  if (nb_col * 128 >= N || tile_idx >= d_num_tiles[0]) return;

  const int e = tile_expert[tile_idx];
  const int start = tile_start[tile_idx];
  const int cnt = tile_cnt[tile_idx];
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_tiles = Flash ? 96 : K >> 4;
  const int n_tiles = Flash ? 448 : N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int64_t exp_words = (int64_t)k_tiles * stride_k;
  const uint32_t* T = w1_trellis + (int64_t)e * exp_words + (int64_t)(nb_col * 8 + warp * 2) * TW;
  const int col0 = nb_col * 128;

  for (int m0 = 0; m0 < cnt; m0 += BM) {
    const int R = (cnt - m0 < BM) ? (cnt - m0) : BM;
    if (tid < BM) {
      const int idx = start + m0 + ((tid < R) ? tid : (R - 1));
      s_p[tid] = Packed ? min(tid, R - 1) : sorted_tok[idx] * topk + sorted_slot[idx];
    }
    __syncthreads();

    const half* x0[M_SUB];
    const half* x1[M_SUB];
#pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
      x0[mi] = Packed ? x_xh + (int64_t)(start + m0) * K + s_p[mi * 16 + g] * 16
                       : x_xh + (int64_t)s_p[mi * 16 + g] * K;
      x1[mi] = Packed ? x_xh + (int64_t)(start + m0) * K + s_p[mi * 16 + g + 8] * 16
                       : x_xh + (int64_t)s_p[mi * 16 + g + 8] * K;
    }

    float acc[M_SUB][2][2][4];
#pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[mi][j][h][c] = 0.0f;

    auto run_kloop = [&]<int M_ACT>() {
      constexpr int unroll_k = Flash ? 4 : 1;
#pragma unroll unroll_k
      for (int kt = 0; kt < k_tiles; ++kt) {
        uint32_t a[M_ACT][4];
#pragma unroll
        for (int mi = 0; mi < M_ACT; ++mi) {
          a[mi][0] = __ldg(reinterpret_cast<const uint32_t*>(x0[mi] + kt * 16 * (Packed ? R : 1) + 2 * t));
          a[mi][2] = __ldg(reinterpret_cast<const uint32_t*>(x0[mi] + kt * 16 * (Packed ? R : 1) + 2 * t + 8));
          a[mi][1] = __ldg(reinterpret_cast<const uint32_t*>(x1[mi] + kt * 16 * (Packed ? R : 1) + 2 * t));
          a[mi][3] = __ldg(reinterpret_cast<const uint32_t*>(x1[mi] + kt * 16 * (Packed ? R : 1) + 2 * t + 8));
        }
        const uint32_t* t_row = T + (int64_t)kt * stride_k;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t b0[2], b1[2];
          if constexpr (Flash) decode_k3_cached(t_row + (int64_t)j * TW, lane, b0, b1);
          else ml5_exl3::ldg_decode_lane<K_BITS>(t_row + (int64_t)j * TW, lane, b0, b1);
#pragma unroll
          for (int mi = 0; mi < M_ACT; ++mi) {
            ml5_exl3::mma16816_f16(acc[mi][j][0], a[mi], b0);
            ml5_exl3::mma16816_f16(acc[mi][j][1], a[mi], b1);
          }
        }
      }
    };
    if (M_SUB >= 4 && R > 48) {
      run_kloop.template operator()<M_SUB>();
    } else if (M_SUB >= 3 && R > 32) {
      run_kloop.template operator()<(M_SUB >= 3 ? 3 : M_SUB)>();
    } else if (M_SUB >= 2 && R > 16) {
      run_kloop.template operator()<(M_SUB >= 2 ? 2 : M_SUB)>();
    } else {
      run_kloop.template operator()<1>();
    }

    float sv[4];
    ml5_exl3::load4_f16(w1_svh + (int64_t)e * N + col0 + 4 * lane, sv);
    float su2[4];
    if (w2_suh != nullptr) {
      ml5_exl3::load4_f16(w2_suh + (int64_t)e * N + col0 + 4 * lane, su2);
    }

#pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int rlo = mi * 16 + hi * 8;
        if (rlo < R) {
          const int rn = (R - rlo < 8) ? (R - rlo) : 8;
          __syncthreads();
#pragma unroll
          for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = warp * 32 + j * 16 + h * 8 + 2 * t;
              *reinterpret_cast<float2*>(&red[g][col]) =
                  hi ? make_float2(acc[mi][j][h][2], acc[mi][j][h][3])
                     : make_float2(acc[mi][j][h][0], acc[mi][j][h][1]);
            }
          }
          __syncthreads();
          for (int r = warp; r < rn; r += 4) {
            const float4 s = *reinterpret_cast<const float4*>(&red[r][4 * lane]);
            float v[4] = { s.x, s.y, s.z, s.w };
            ml5_exl3::fwht128(v, lane);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float pre = v[q] * (ml5_exl3::HAD_SCALE * sv[q]);
              const float c = clamp_scale * tanhf(pre * inv_clamp_scale);
              const float rv = c > 0.0f ? c : 0.0f;
              v[q] = __bfloat162float(__float2bfloat16(rv * rv));
            }
            const int out_row = s_p[rlo + r];
            if (w2_suh != nullptr) {
#pragma unroll
              for (int q = 0; q < 4; ++q) v[q] *= su2[q];
              ml5_exl3::fwht128(v, lane);
#pragma unroll
              for (int q = 0; q < 4; ++q) v[q] *= ml5_exl3::HAD_SCALE;
              // All rows of a 16-column group are adjacent. Short tiles use
              // their actual height, so padding never consumes another route.
              const int64_t dst = Packed
                  ? (int64_t)(start + m0) * N + (col0 + 16 * (lane / 4)) * R
                        + (rlo + r) * 16 + 4 * (lane % 4)
                  : (int64_t)out_row * N + col0 + 4 * lane;
              ml5_exl3::store4_f16(reinterpret_cast<half*>(out_inter) + dst, v);
            } else {
              ml5_exl3::store4_bf16(reinterpret_cast<__nv_bfloat16*>(out_inter) + (int64_t)out_row * N + col0 + 4 * lane, v);
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

// B2-b: Native Large-M (BM=32 or BM=64) EXL3 K=3 MoE W2 Prefill Tensor Core!
// 4 warps split across N=128 (32 cols/warp), ZERO __syncthreads() in K loop, 4 KiB smem.
template <int BM, bool Flash = false, bool Packed = false, bool Ordered = false>
__device__ __forceinline__ void exl3_moe_w2_k3_prefill_bm_body(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ w2_trellis,
    const half* __restrict__ w2_svh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ num_tiles,
    const float* __restrict__ top_weights,
    float* __restrict__ out_f32,
    int topk, int N, int K) {
  constexpr int TW = ml5_exl3::tile_words<3>();
  constexpr int M_SUB = BM / 16;
  __shared__ __align__(16) float red[8][128];
  __shared__ int s_tok[BM];
  __shared__ int s_p[BM];
  __shared__ float s_wt[BM];

  const int nb = blockIdx.x;
  const int tile_idx = blockIdx.y;
  if (nb * 128 >= N || tile_idx >= num_tiles[0]) return;

  const int e = tile_expert[tile_idx];
  const int start = tile_start[tile_idx];
  const int cnt = tile_cnt[tile_idx];
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_tiles = Flash ? 448 : K >> 4;
  const int n_tiles = Flash ? 96 : N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const uint32_t* T = w2_trellis + (int64_t)e * (int64_t)k_tiles * stride_k + (int64_t)(nb * 8 + warp * 2) * TW;
  const int col0 = nb * 128;

  for (int m0 = 0; m0 < cnt; m0 += BM) {
    const int R = (cnt - m0 < BM) ? (cnt - m0) : BM;
    if (tid < BM) {
      const int idx = start + m0 + ((tid < R) ? tid : (R - 1));
      const int tok = sorted_tok[idx];
      const int sl = sorted_slot[idx];
      const int p = tok * topk + sl;
      s_tok[tid] = Ordered ? p : tok;
      s_p[tid] = Packed ? min(tid, R - 1) : p;
      s_wt[tid] = __ldg(top_weights + p);
    }
    __syncthreads();

    float acc[M_SUB][2][2][4];
#pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[mi][j][h][c] = 0.0f;

    auto run_kloop = [&]<int M_ACT>() {
      const half* lx0[M_ACT];
      const half* lx1[M_ACT];
#pragma unroll
      for (int mi = 0; mi < M_ACT; ++mi) {
        lx0[mi] = Packed ? xh + (int64_t)(start + m0) * K + s_p[mi * 16 + g] * 16
                       : xh + (int64_t)s_p[mi * 16 + g] * K;
        lx1[mi] = Packed ? xh + (int64_t)(start + m0) * K + s_p[mi * 16 + g + 8] * 16
                       : xh + (int64_t)s_p[mi * 16 + g + 8] * K;
      }
      constexpr int unroll_k = Flash ? 4 : 1;
#pragma unroll unroll_k
      for (int kt = 0; kt < k_tiles; ++kt) {
        uint32_t a[M_ACT][4];
#pragma unroll
        for (int mi = 0; mi < M_ACT; ++mi) {
          a[mi][0] = __ldg(reinterpret_cast<const uint32_t*>(lx0[mi] + kt * 16 * (Packed ? R : 1) + 2 * t));
          a[mi][2] = __ldg(reinterpret_cast<const uint32_t*>(lx0[mi] + kt * 16 * (Packed ? R : 1) + 2 * t + 8));
          a[mi][1] = __ldg(reinterpret_cast<const uint32_t*>(lx1[mi] + kt * 16 * (Packed ? R : 1) + 2 * t));
          a[mi][3] = __ldg(reinterpret_cast<const uint32_t*>(lx1[mi] + kt * 16 * (Packed ? R : 1) + 2 * t + 8));
        }
        const uint32_t* t_row = T + (int64_t)kt * stride_k;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t b0[2], b1[2];
          if constexpr (Flash) decode_k3_cached(t_row + (int64_t)j * TW, lane, b0, b1);
          else ml5_exl3::ldg_decode_lane<3>(t_row + (int64_t)j * TW, lane, b0, b1);
#pragma unroll
          for (int mi = 0; mi < M_ACT; ++mi) {
            ml5_exl3::mma16816_f16(acc[mi][j][0], a[mi], b0);
            ml5_exl3::mma16816_f16(acc[mi][j][1], a[mi], b1);
          }
        }
      }
    };
    if (M_SUB >= 4 && R > 48) {
      run_kloop.template operator()<M_SUB>();
    } else if (M_SUB >= 3 && R > 32) {
      run_kloop.template operator()<(M_SUB >= 3 ? 3 : M_SUB)>();
    } else if (M_SUB >= 2 && R > 16) {
      run_kloop.template operator()<(M_SUB >= 2 ? 2 : M_SUB)>();
    } else {
      run_kloop.template operator()<1>();
    }

    float sv[4];
    ml5_exl3::load4_f16(w2_svh + (int64_t)e * N + col0 + 4 * lane, sv);

#pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int rlo = mi * 16 + hi * 8;
        if (rlo < R) {
          const int rn = (R - rlo < 8) ? (R - rlo) : 8;
          __syncthreads();
#pragma unroll
          for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = warp * 32 + j * 16 + h * 8 + 2 * t;
              *reinterpret_cast<float2*>(&red[g][col]) =
                  hi ? make_float2(acc[mi][j][h][2], acc[mi][j][h][3])
                     : make_float2(acc[mi][j][h][0], acc[mi][j][h][1]);
            }
          }
          __syncthreads();
          for (int r = warp; r < rn; r += 4) {
            const float4 s = *reinterpret_cast<const float4*>(&red[r][4 * lane]);
            float v[4] = { s.x, s.y, s.z, s.w };
            ml5_exl3::fwht128(v, lane);
            const float wt = s_wt[rlo + r] * ml5_exl3::HAD_SCALE;
            float* dst = out_f32 + (int64_t)s_tok[rlo + r] * N + col0 + 4 * lane;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float contribution = v[q] * wt * sv[q];
              if constexpr (Ordered) dst[q] = contribution;
              else atomicAdd(dst + q, contribution);
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

} // namespace ml5_turbo

extern "C" {

// Per-expert input rotation for EXL3 MoE W1: latent_in[tok, K] (BF16) * w1_suh[e, K] -> fwht128 -> out_xh[p, K] (FP16).
// Grid: ((K + 511) / 512, routes_per_page, pages), Block: 128.
__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w1_rot_in(
    const __nv_bfloat16* __restrict__ latent_in,
    const half* __restrict__ w1_suh,
    const int32_t* __restrict__ top_ids,
    half* __restrict__ out_xh,
    int total_slots, int topk, int K) {
  const int p = blockIdx.y + blockIdx.z * gridDim.y;
  if (p >= total_slots) return;
  const int e = top_ids[p];
  if (e < 0) return;
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk * 128 >= K) return;
  const int k = blk * 128 + 4 * lane;
  const int tok = p / topk;
  float v[4], s[4];
  ml5_exl3::load4_bf16(latent_in + (int64_t)tok * K + k, v);
  ml5_exl3::load4_f16(w1_suh + (int64_t)e * K + k, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= s[j];
  ml5_exl3::fwht128(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= ml5_exl3::HAD_SCALE;
  ml5_exl3::store4_f16(out_xh + (int64_t)p * K + k, v);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w1_k3_grouped_fused_rot(
    const half* __restrict__ x_xh,
    const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  ml5_turbo::exl3_moe_w1_grouped_fused_rot_body<3>(
      x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
      tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w1_k2_grouped_fused_rot(
    const half* __restrict__ x_xh,
    const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  ml5_turbo::exl3_moe_w1_grouped_fused_rot_body<2>(
      x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
      tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w1_k3_prefill(
    const half* __restrict__ x_xh,
    const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  ml5_turbo::exl3_moe_w1_grouped_fused_rot_body<3, 0>(
      x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
      tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w1_k2_prefill(
    const half* __restrict__ x_xh,
    const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter,
    int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  ml5_turbo::exl3_moe_w1_grouped_fused_rot_body<2, 0>(
      x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
      tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128, 4) tf_ml5_exl3_moe_w1_k3_prefill_m32(
    const half* __restrict__ x_xh, const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh, const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter, int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  ml5_turbo::exl3_moe_w1_prefill_bm_body<3, 32>(
      x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
      tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w1_k3_prefill_m64(
    const half* __restrict__ x_xh, const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh, const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter, int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  if (N == 7168 && K == 1536) {
    ml5_turbo::exl3_moe_w1_prefill_bm_body<3, 64, true>(
        x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
        tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
    return;
  }
  ml5_turbo::exl3_moe_w1_prefill_bm_body<3, 64>(
      x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
      tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128, 4) tf_ml5_exl3_moe_w1_k2_prefill_m32(
    const half* __restrict__ x_xh, const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh, const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter, int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  ml5_turbo::exl3_moe_w1_prefill_bm_body<2, 32>(
      x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
      tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w1_k2_prefill_m64(
    const half* __restrict__ x_xh, const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh, const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter, int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
  ml5_turbo::exl3_moe_w1_prefill_bm_body<2, 64>(
      x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
      tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w2_k3_prefill_m32(
    const half* __restrict__ xh, const uint32_t* __restrict__ w2_trellis,
    const half* __restrict__ w2_svh, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start, const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ num_tiles, const float* __restrict__ top_weights,
    float* __restrict__ out_f32, int topk, int N, int K) {
  ml5_turbo::exl3_moe_w2_k3_prefill_bm_body<32>(
      xh, w2_trellis, w2_svh, sorted_tok, sorted_slot, tile_expert, tile_start, tile_cnt,
      num_tiles, top_weights, out_f32, topk, N, K);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w2_k3_prefill_m64(
    const half* __restrict__ xh, const uint32_t* __restrict__ w2_trellis,
    const half* __restrict__ w2_svh, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start, const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ num_tiles, const float* __restrict__ top_weights,
    float* __restrict__ out_f32, int topk, int N, int K) {
  if (N == 1536 && K == 7168) {
    ml5_turbo::exl3_moe_w2_k3_prefill_bm_body<64, true>(
        xh, w2_trellis, w2_svh, sorted_tok, sorted_slot, tile_expert, tile_start, tile_cnt,
        num_tiles, top_weights, out_f32, topk, N, K);
    return;
  }
  ml5_turbo::exl3_moe_w2_k3_prefill_bm_body<64>(
      xh, w2_trellis, w2_svh, sorted_tok, sorted_slot, tile_expert, tile_start, tile_cnt,
      num_tiles, top_weights, out_f32, topk, N, K);
}


// The three packed kernels share the same tile list and 64-row partition.
// Each complete or partial group is stored as [K/16][rows][16].
__global__ void __launch_bounds__(256) tf_ml5_p9_rot(
    const __nv_bfloat16* __restrict__ latent_in,
    const half* __restrict__ w1_suh, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ num_tiles,
    half* __restrict__ out_xh) {
  constexpr int K = 1536;
  const int ti = blockIdx.y;
  if (ti >= num_tiles[0]) return;
  const int lane = threadIdx.x & 31;
  const int k = blockIdx.x * 128 + 4 * lane;
  const int e = tile_expert[ti], start = tile_start[ti], cnt = tile_cnt[ti];
  float s[4];
  ml5_exl3::load4_f16(w1_suh + (int64_t)e * K + k, s);
  for (int m = 0; m < cnt; m += 64) {
    const int rows = min(cnt - m, 64);
    for (int r = threadIdx.x >> 5; r < rows; r += 8) {
      const int tok = sorted_tok[start + m + r];
      float v[4];
      ml5_exl3::load4_bf16(latent_in + (int64_t)tok * K + k, v);
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] *= s[j];
      ml5_exl3::fwht128(v, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] *= ml5_exl3::HAD_SCALE;
      const int64_t dst = (int64_t)(start + m) * K + (k & ~15) * rows + r * 16 + (k & 15);
      ml5_exl3::store4_f16(out_xh + dst, v);
    }
  }
}

__global__ void __launch_bounds__(128) tf_ml5_p9_w1(
    const half* __restrict__ x_xh, const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh, const half* __restrict__ w2_suh,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ d_num_tiles,
    void* __restrict__ out_inter, int topk, int N, int K, float clamp_scale, float inv_clamp_scale) {
    ml5_turbo::exl3_moe_w1_prefill_bm_body<3, 64, true, true>(
        x_xh, w1_trellis, w1_svh, w2_suh, sorted_tok, sorted_slot, tile_expert, tile_start,
        tile_cnt, d_num_tiles, out_inter, topk, N, K, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(128) tf_ml5_p9_w2(
    const half* __restrict__ xh, const uint32_t* __restrict__ w2_trellis,
    const half* __restrict__ w2_svh, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start, const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ num_tiles, const float* __restrict__ top_weights,
    float* __restrict__ out_f32, int topk, int N, int K) {
    ml5_turbo::exl3_moe_w2_k3_prefill_bm_body<64, true, true>(
        xh, w2_trellis, w2_svh, sorted_tok, sorted_slot, tile_expert, tile_start, tile_cnt,
        num_tiles, top_weights, out_f32, topk, N, K);
}

__global__ void __launch_bounds__(128) tf_ml5_ordered_w2(
    const half* __restrict__ xh, const uint32_t* __restrict__ w2_trellis,
    const half* __restrict__ w2_svh, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start, const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ num_tiles, const float* __restrict__ top_weights,
    float* __restrict__ out_f32, int topk, int N, int K) {
    ml5_turbo::exl3_moe_w2_k3_prefill_bm_body<64, true, true, true>(
        xh, w2_trellis, w2_svh, sorted_tok, sorted_slot, tile_expert, tile_start, tile_cnt,
        num_tiles, top_weights, out_f32, topk, N, K);
}


// One row per (token,route) in scratch, zero for routes sent to the other rank.
// Reuse the decode scratch capacity of 32*4 routes per expert selection.
// Deterministic active-slot float4 reducer: skips peer-rank (top_ids < 0) slots -> zero memset, 50% DRAM reads!
// Grid: (B, 1, 1), Block: (384, 1, 1) for latent=1536 (1536/4 = 384 float4 cols/token).
__global__ void __launch_bounds__(384) tf_ml5_ordered_reduce_active_vec(
    const float* __restrict__ src,
    const int32_t* __restrict__ top_ids,
    __nv_bfloat16* __restrict__ out,
    int B, int topk, int latent) {
  const int tok = blockIdx.x;
  const int c4 = threadIdx.x;
  const int l4 = latent >> 2;
  if (tok >= B || c4 >= l4) return;
  __shared__ uint32_t active_mask;
  if (threadIdx.x == 0) {
    uint32_t m = 0u;
    const int base = tok * topk;
    for (int j = 0; j < topk; ++j) {
      if (top_ids[base + j] >= 0) m |= (1u << j);
    }
    active_mask = m;
  }
  __syncthreads();
  uint32_t m = active_mask;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const float4* base4 = reinterpret_cast<const float4*>(src + (int64_t)tok * topk * latent) + c4;
  while (m) {
    const int j = __ffs(m) - 1;
    m &= (m - 1u);
    const float4 v = __ldg(base4 + (int64_t)j * l4);
    acc.x = __fadd_rn(acc.x, v.x);
    acc.y = __fadd_rn(acc.y, v.y);
    acc.z = __fadd_rn(acc.z, v.z);
    acc.w = __fadd_rn(acc.w, v.w);
  }
  uint2* dst4 = reinterpret_cast<uint2*>(out + (int64_t)tok * latent);
  store_bf16_4(dst4 + c4, acc);
}

__global__ void tf_ml5_ordered_reduce(const float* __restrict__ src,
    __nv_bfloat16* __restrict__ out, int64_t n, int topk, int latent) {
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t token = i / latent, col = i - token * latent;
  float acc = 0.f;
  for (int j=0;j<topk;j++) {
    acc=__fadd_rn(acc,src[(token * topk + j) * latent + col]);
  }
  out[i]=__float2bfloat16(acc);
}

// Calibration Hessian accumulator: H[K, K] (FP32) += X[B, K]^T @ X[B, K] (BF16).
// Only invoked during offline Hessian calibration (when TF_M5_HESSIAN_DIR is set); 0 production overhead.
// Grid: (K / 16, K / 16, 1), Block: (16, 16, 1).
__global__ void __launch_bounds__(256) tf_ml5_accum_hessian_bf16(
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ H,
    int B, int K) {
  const int r0 = blockIdx.y * 16;
  const int c0 = blockIdx.x * 16;
  const int ty = threadIdx.y;
  const int tx = threadIdx.x;
  const int r = r0 + ty;
  const int c = c0 + tx;
  if (r >= K || c >= K) return;

  __shared__ float sA[16][16];
  __shared__ float sB[16][16];
  float acc = 0.0f;
  for (int b0 = 0; b0 < B; b0 += 16) {
    const int br = b0 + tx;
    const int bc = b0 + ty;
    sA[ty][tx] = (br < B) ? __bfloat162float(X[(int64_t)br * K + r]) : 0.0f;
    sB[ty][tx] = (bc < B) ? __bfloat162float(X[(int64_t)bc * K + c]) : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) acc = fmaf(sA[ty][k], sB[k][tx], acc);
    __syncthreads();
  }
  H[(int64_t)r * K + c] += acc;
}

} // extern "C"

// ============================================================================
// P25: OCP MXFP8 (mma.m16n8k32.kind::mxf8f6f4) EXL3 K=3 MoE Prefill Kernels!
// K-permuted E4M3 activations + per-32 UE8M0 scales + sfb=0x78787878 (2^-7).
// ============================================================================
namespace ml5_p25 {

__device__ __forceinline__ uint32_t window16_k3(uint32_t hi, uint32_t mid, int d) {
  if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
  return __funnelshift_l(mid, hi, d) >> 16;
}

__device__ __forceinline__ uint16_t decode2_mul1_e4m3_x128(uint32_t s0, uint32_t s1) {
  const uint32_t x0 = s0 * 0x83DCD12Du;
  const uint32_t x1 = s1 * 0x83DCD12Du;
  const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
  const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
  const uint32_t hh = __byte_perm(h0, h1, 0x5410u);
  const half2 r = __hfma2(
      *reinterpret_cast<const half2*>(&hh),
      __half2half2(__ushort_as_half(0x3aee)),
      __half2half2(__ushort_as_half(0xe531)));
  const uint32_t h2 = *reinterpret_cast<const uint32_t*>(&r);
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(h2));
  return out;
}

__device__ __forceinline__ void decode_raw_k3_e4m3(uint32_t w0, uint32_t w1, int offset, uint32_t& b0, uint32_t& b1) {
  const uint32_t hi = __funnelshift_l(w1, w0, offset);
  const uint32_t mid = w1 << offset;
  const uint16_t a0 = decode2_mul1_e4m3_x128(window16_k3(hi, mid, 0), window16_k3(hi, mid, 3));
  const uint16_t a1 = decode2_mul1_e4m3_x128(window16_k3(hi, mid, 6), window16_k3(hi, mid, 9));
  const uint16_t c0 = decode2_mul1_e4m3_x128(window16_k3(hi, mid, 12), window16_k3(hi, mid, 15));
  const uint16_t c1 = decode2_mul1_e4m3_x128(window16_k3(hi, mid, 18), window16_k3(hi, mid, 21));
  b0 = __byte_perm((uint32_t)a0, (uint32_t)a1, 0x5410u);
  b1 = __byte_perm((uint32_t)c0, (uint32_t)c1, 0x5410u);
}

template <int BID_A>
__device__ __forceinline__ void mma16832_mxfp8(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {%12, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "r"(sfb), "n"(BID_A));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void quant_perm128_mxfp8(
    const float (&v)[4], int lane,
    uint32_t* __restrict__ dst_e4m3_u32, uint32_t* __restrict__ dst_sf_u32) {
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  const float need = amax * (1.0f / 448.0f);
  uint32_t ue8m0;
  float inv_scale;
  if (need <= 0.0f) {
    ue8m0 = 127u;
    inv_scale = 1.0f;
  } else {
    const uint32_t bits = __float_as_uint(need);
    int exp = (int)((bits >> 23) & 0xffu);
    if (bits & 0x7fffffu) exp += 1;
    exp = max(1, min(254, exp));
    ue8m0 = (uint32_t)exp;
    inv_scale = __uint_as_float((uint32_t)(254 - exp) << 23);
  }
  uint16_t q01, q23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q01) : "f"(v[0] * inv_scale), "f"(v[1] * inv_scale));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q23) : "f"(v[2] * inv_scale), "f"(v[3] * inv_scale));
  const uint32_t q_self = __byte_perm((uint32_t)q01, (uint32_t)q23, 0x5410u);
  const int grp4 = lane & ~3;
  const int t = lane & 3;
  const uint32_t lo = __shfl_sync(0xffffffffu, q_self, grp4 | (t >> 1));
  const uint32_t hi = __shfl_sync(0xffffffffu, q_self, grp4 | ((t >> 1) + 2));
  dst_e4m3_u32[lane] = (t & 1) ? __byte_perm(lo, hi, 0x7632u) : __byte_perm(lo, hi, 0x5410u);
  const uint32_t s0 = __shfl_sync(0xffffffffu, ue8m0, 0);
  const uint32_t s1 = __shfl_sync(0xffffffffu, ue8m0, 8);
  const uint32_t s2 = __shfl_sync(0xffffffffu, ue8m0, 16);
  const uint32_t s3 = __shfl_sync(0xffffffffu, ue8m0, 24);
  if (lane == 0) *dst_sf_u32 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

template <bool Ordered>
__device__ __forceinline__ void p25_w2_mxfp8_body(
    const uint8_t* __restrict__ x_e4m3,
    const uint32_t* __restrict__ x_sf,
    const uint32_t* __restrict__ w2_trellis,
    const half* __restrict__ w2_svh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    const float* __restrict__ top_weights,
    float* __restrict__ out_f32,
    int topk) {
  constexpr int TW = 24;
  constexpr int N = 1536;
  constexpr int K = 7168;
  constexpr int K_TILES = K >> 4;     // 448
  constexpr int N_TILES = N >> 4;     // 96
  constexpr int K128_TILES = K >> 7;  // 56
  constexpr int64_t STRIDE_K = (int64_t)N_TILES * TW;

  const int nb = blockIdx.x;
  const int tile_idx = blockIdx.y;
  if (nb >= 12 || tile_idx >= d_num_tiles[0]) return;
  const int cnt = tile_cnt[tile_idx];
  if (cnt <= 0) return;

  const int e = tile_expert[tile_idx];
  const int start = tile_start[tile_idx];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col0 = nb * 128;

  const int first = (8 * lane + 1) * 3 - 16 + 256 * 3;
  const int word = (first >> 5) % 24;
  const int word1 = (word + 1) % 24;
  const int offset = first & 31;

  const uint32_t* T = w2_trellis + (int64_t)e * K_TILES * STRIDE_K + (int64_t)(nb * 8 + warp) * TW;
  const uint32_t sfb = 0x78787878u;

  __shared__ union {
    struct {
      __align__(16) uint8_t sA[2][128][128];
      uint32_t sSF[2][128];
    } pipe;
    __align__(16) float red64[64][128];
  } smem;
  __shared__ int32_t s_tok[128];
  __shared__ float s_wt[128];

  const int R = (cnt <= 128) ? cnt : 128;
  if (tid < R) {
    const int idx = start + tid;
    const int tok = sorted_tok[idx];
    const int p = tok * topk + sorted_slot[idx];
    s_tok[tid] = Ordered ? p : tok;
    s_wt[tid] = __ldg(top_weights + p);
  }
  __syncthreads();

  const int sf_row_off = g + ((lane & 1) << 3);
  float sv[4];
  ml5_exl3::load4_f16(w2_svh + (int64_t)e * N + col0 + 4 * lane, sv);

  auto run_bm = [&]<int M_ACT>() {
    constexpr int BM_CUR = M_ACT * 16;
    auto stage_k128 = [&](int st, int k128) {
      const int n_vec = BM_CUR * 8;
#pragma unroll
      for (int idx = tid; idx < n_vec; idx += 256) {
        const int r = idx >> 3;
        const int sr = (r < R) ? r : (R - 1);
        const int v = idx & 7;
        const int pv = v ^ (r & 7);
        cp_async_16(&smem.pipe.sA[st][r][pv << 4], x_e4m3 + (int64_t)(start + sr) * K + k128 * 128 + (v << 4));
      }
      if (tid < BM_CUR) {
        const int sr = (tid < R) ? tid : (R - 1);
        smem.pipe.sSF[st][tid] = __ldg(x_sf + (int64_t)(start + sr) * K128_TILES + k128);
      }
      cp_async_commit();
    };

    stage_k128(0, 0);
    uint32_t rw0_0 = __ldg(T + word), rw0_1 = __ldg(T + word1);
    uint32_t rw1_0 = __ldg(T + STRIDE_K + word), rw1_1 = __ldg(T + STRIDE_K + word1);

    float acc[M_ACT][2][4];
#pragma unroll
    for (int mi = 0; mi < M_ACT; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[mi][h][q] = 0.0f;

    for (int k128 = 0; k128 < K128_TILES; ++k128) {
      const int st = k128 & 1;
      if (k128 + 1 < K128_TILES) {
        stage_k128(st ^ 1, k128 + 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      uint32_t sfa[M_ACT];
#pragma unroll
      for (int mi = 0; mi < M_ACT; ++mi) sfa[mi] = smem.pipe.sSF[st][mi * 16 + sf_row_off];

      auto step32 = [&]<int BID>() {
        const int nxt_kt = k128 * 8 + BID * 2 + 2;
        uint32_t nw0_0 = 0, nw0_1 = 0, nw1_0 = 0, nw1_1 = 0;
        if (nxt_kt < K_TILES) {
          const uint32_t* nt0 = T + (int64_t)nxt_kt * STRIDE_K;
          nw0_0 = __ldg(nt0 + word); nw0_1 = __ldg(nt0 + word1);
          nw1_0 = __ldg(nt0 + STRIDE_K + word); nw1_1 = __ldg(nt0 + STRIDE_K + word1);
        }
        const int v0 = BID * 2, v1 = v0 + 1;
        const int pv0 = (v0 ^ (g & 7)) << 4;
        const int pv1 = (v1 ^ (g & 7)) << 4;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        decode_raw_k3_e4m3(rw0_0, rw0_1, offset, b0_0, b1_0);
        decode_raw_k3_e4m3(rw1_0, rw1_1, offset, b0_1, b1_1);
#pragma unroll
        for (int mi = 0; mi < M_ACT; ++mi) {
          const int r0 = mi * 16 + g, r1 = r0 + 8;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r0][pv0 + 4 * t]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r1][pv0 + 4 * t]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r0][pv1 + 4 * t]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r1][pv1 + 4 * t]);
          mma16832_mxfp8<BID>(acc[mi][0], a0, a1, a2, a3, b0_0, b0_1, sfa[mi], sfb);
          mma16832_mxfp8<BID>(acc[mi][1], a0, a1, a2, a3, b1_0, b1_1, sfa[mi], sfb);
        }
        if (nxt_kt < K_TILES) {
          rw0_0 = nw0_0; rw0_1 = nw0_1; rw1_0 = nw1_0; rw1_1 = nw1_1;
        }
      };
      step32.template operator()<0>();
      step32.template operator()<1>();
      step32.template operator()<2>();
      step32.template operator()<3>();
      __syncthreads();
    }

    constexpr int PASSES = (M_ACT + 3) / 4;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
      const int mi0 = pass * 4;
      const int r_base = mi0 * 16;
      if (r_base >= R) break;
      const int rn = min(64, R - r_base);
      if (pass > 0) __syncthreads();
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int mi = mi0 + dm;
        if (mi < M_ACT) {
          const int sr0 = dm * 16 + g;
          const int sr1 = sr0 + 8;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col = warp * 16 + h * 8 + 2 * t;
            *reinterpret_cast<float2*>(&smem.red64[sr0][col]) = make_float2(acc[mi][h][0], acc[mi][h][1]);
            *reinterpret_cast<float2*>(&smem.red64[sr1][col]) = make_float2(acc[mi][h][2], acc[mi][h][3]);
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < rn; r += 8) {
        const float4 s = *reinterpret_cast<const float4*>(&smem.red64[r][4 * lane]);
        float v[4] = { s.x, s.y, s.z, s.w };
        ml5_exl3::fwht128(v, lane);
        const float wt = s_wt[r_base + r] * ml5_exl3::HAD_SCALE;
        float* dst = out_f32 + (int64_t)s_tok[r_base + r] * N + col0 + 4 * lane;
        if constexpr (Ordered) {
          *reinterpret_cast<float4*>(dst) = make_float4(
              v[0] * wt * sv[0], v[1] * wt * sv[1], v[2] * wt * sv[2], v[3] * wt * sv[3]);
        } else {
#pragma unroll
          for (int q = 0; q < 4; ++q) atomicAdd(dst + q, v[q] * wt * sv[q]);
        }
      }
    }
  };

  if (R > 96) {
    run_bm.template operator()<8>();
  } else if (R > 64) {
    run_bm.template operator()<6>();
  } else if (R > 48) {
    run_bm.template operator()<4>();
  } else if (R > 32) {
    run_bm.template operator()<3>();
  } else if (R > 16) {
    run_bm.template operator()<2>();
  } else {
    run_bm.template operator()<1>();
  }
}

} // namespace ml5_p25

extern "C" {

// P25 MXFP8 input rotation: latent_in[tok, 1536] * w1_suh[e, 1536] -> fwht128 -> K-permuted E4M3 + UE8M0 scales.
// Grid: (12, max_t, 1), Block: (256, 1, 1) (8 warps).
__global__ void __launch_bounds__(256) tf_ml5_p25_rot_mxfp8(
    const __nv_bfloat16* __restrict__ latent_in,
    const half* __restrict__ w1_suh,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    uint8_t* __restrict__ out_e4m3,
    uint32_t* __restrict__ out_sf) {
  const int k128 = blockIdx.x;
  const int tile_idx = blockIdx.y;
  if (k128 >= 12 || tile_idx >= d_num_tiles[0]) return;
  const int cnt = tile_cnt[tile_idx];
  if (cnt <= 0) return;

  const int e = tile_expert[tile_idx];
  const int start = tile_start[tile_idx];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int k0 = k128 * 128 + 4 * lane;

  float s[4];
  ml5_exl3::load4_f16(w1_suh + (int64_t)e * 1536 + k0, s);

  for (int r = warp; r < cnt; r += 8) {
    const int tok = sorted_tok[start + r];
    float v[4];
    ml5_exl3::load4_bf16(latent_in + (int64_t)tok * 1536 + k0, v);
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] *= s[q];
    ml5_exl3::fwht128(v, lane);
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] *= ml5_exl3::HAD_SCALE;
    uint32_t* dst_e = reinterpret_cast<uint32_t*>(out_e4m3 + (int64_t)(start + r) * 1536 + k128 * 128);
    uint32_t* dst_s = out_sf + (int64_t)(start + r) * 12 + k128;
    ml5_p25::quant_perm128_mxfp8(v, lane, dst_e, dst_s);
  }
}

// P25 MXFP8 MoE W1 (BM=128, 8 warps, <=128 regs, 35.8 KB SMEM): K=1536, N=7168 -> Clamped ReLU^2 -> Fused W2 rot_in -> MXFP8!
// Grid: (56, max_t, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) tf_ml5_p25_w1_mxfp8(
    const uint8_t* __restrict__ x_e4m3,
    const uint32_t* __restrict__ x_sf,
    const uint32_t* __restrict__ w1_trellis,
    const half* __restrict__ w1_svh,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    uint8_t* __restrict__ out_inter_e4m3,
    uint32_t* __restrict__ out_inter_sf,
    float clamp_scale, float inv_clamp_scale) {
  constexpr int TW = 24;
  constexpr int K = 1536;
  constexpr int N = 7168;
  constexpr int K_TILES = 96;
  constexpr int N_TILES = 448;
  constexpr int K128_TILES = 12;
  constexpr int64_t STRIDE_K = (int64_t)N_TILES * TW;
  constexpr int64_t EXP_WORDS = (int64_t)K_TILES * STRIDE_K;

  const int nb_col = blockIdx.x;
  const int tile_idx = blockIdx.y;
  if (nb_col >= 56 || tile_idx >= d_num_tiles[0]) return;
  const int R = tile_cnt[tile_idx];
  if (R <= 0) return;

  const int e = tile_expert[tile_idx];
  const int base_row = tile_start[tile_idx];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col0 = nb_col * 128;

  const int first = (8 * lane + 1) * 3 - 16 + 256 * 3;
  const int word = (first >> 5) % 24;
  const int word1 = (word + 1) % 24;
  const int offset = first & 31;

  const uint32_t* T = w1_trellis + (int64_t)e * EXP_WORDS + (int64_t)(nb_col * 8 + warp) * TW;
  const uint32_t sfb = 0x78787878u;

  __shared__ union {
    struct {
      __align__(16) uint8_t sA[2][128][128];
      uint32_t sSF[2][128];
    } pipe;
    __align__(16) float red64[64][128];
  } smem;

  const int sf_row_off = g + ((lane & 1) << 3);

  auto run_bm = [&]<int M_ACT>() {
    constexpr int BM_CUR = M_ACT * 16;
    auto stage_k128 = [&](int st, int k128) {
      const int n_vec = BM_CUR * 8;
#pragma unroll
      for (int idx = tid; idx < n_vec; idx += 256) {
        const int r = idx >> 3;
        const int sr = (r < R) ? r : (R - 1);
        const int v = idx & 7;
        const int pv = v ^ (r & 7);
        ml5_p25::cp_async_16(&smem.pipe.sA[st][r][pv << 4], x_e4m3 + (int64_t)(base_row + sr) * K + k128 * 128 + (v << 4));
      }
      if (tid < BM_CUR) {
        const int sr = (tid < R) ? tid : (R - 1);
        smem.pipe.sSF[st][tid] = __ldg(x_sf + (int64_t)(base_row + sr) * K128_TILES + k128);
      }
      ml5_p25::cp_async_commit();
    };

    stage_k128(0, 0);
    uint32_t rw0_0 = __ldg(T + word), rw0_1 = __ldg(T + word1);
    uint32_t rw1_0 = __ldg(T + STRIDE_K + word), rw1_1 = __ldg(T + STRIDE_K + word1);

    float acc[M_ACT][2][4];
#pragma unroll
    for (int mi = 0; mi < M_ACT; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[mi][h][q] = 0.0f;

    for (int k128 = 0; k128 < K128_TILES; ++k128) {
      const int st = k128 & 1;
      if (k128 + 1 < K128_TILES) {
        stage_k128(st ^ 1, k128 + 1);
        ml5_p25::cp_async_wait<1>();
      } else {
        ml5_p25::cp_async_wait<0>();
      }
      __syncthreads();

      uint32_t sfa[M_ACT];
#pragma unroll
      for (int mi = 0; mi < M_ACT; ++mi) sfa[mi] = smem.pipe.sSF[st][mi * 16 + sf_row_off];

      auto step32 = [&]<int BID>() {
        const int nxt_kt = k128 * 8 + BID * 2 + 2;
        uint32_t nw0_0 = 0, nw0_1 = 0, nw1_0 = 0, nw1_1 = 0;
        if (nxt_kt < K_TILES) {
          const uint32_t* nt0 = T + (int64_t)nxt_kt * STRIDE_K;
          nw0_0 = __ldg(nt0 + word); nw0_1 = __ldg(nt0 + word1);
          nw1_0 = __ldg(nt0 + STRIDE_K + word); nw1_1 = __ldg(nt0 + STRIDE_K + word1);
        }
        const int v0 = BID * 2, v1 = v0 + 1;
        const int pv0 = (v0 ^ (g & 7)) << 4;
        const int pv1 = (v1 ^ (g & 7)) << 4;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ml5_p25::decode_raw_k3_e4m3(rw0_0, rw0_1, offset, b0_0, b1_0);
        ml5_p25::decode_raw_k3_e4m3(rw1_0, rw1_1, offset, b0_1, b1_1);
#pragma unroll
        for (int mi = 0; mi < M_ACT; ++mi) {
          const int r0 = mi * 16 + g, r1 = r0 + 8;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r0][pv0 + 4 * t]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r1][pv0 + 4 * t]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r0][pv1 + 4 * t]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r1][pv1 + 4 * t]);
          ml5_p25::mma16832_mxfp8<BID>(acc[mi][0], a0, a1, a2, a3, b0_0, b0_1, sfa[mi], sfb);
          ml5_p25::mma16832_mxfp8<BID>(acc[mi][1], a0, a1, a2, a3, b1_0, b1_1, sfa[mi], sfb);
        }
        if (nxt_kt < K_TILES) {
          rw0_0 = nw0_0; rw0_1 = nw0_1; rw1_0 = nw1_0; rw1_1 = nw1_1;
        }
      };
      step32.template operator()<0>();
      step32.template operator()<1>();
      step32.template operator()<2>();
      step32.template operator()<3>();
      __syncthreads();
    }

    float sv[4], su2[4];
    ml5_exl3::load4_f16(w1_svh + (int64_t)e * N + col0 + 4 * lane, sv);
    ml5_exl3::load4_f16(w2_suh + (int64_t)e * N + col0 + 4 * lane, su2);

    constexpr int PASSES = (M_ACT + 3) / 4;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
      const int mi0 = pass * 4;
      const int r_base = mi0 * 16;
      if (r_base >= R) break;
      const int rn = min(64, R - r_base);
      if (pass > 0) __syncthreads();
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int mi = mi0 + dm;
        if (mi < M_ACT) {
          const int sr0 = dm * 16 + g;
          const int sr1 = sr0 + 8;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col = warp * 16 + h * 8 + 2 * t;
            *reinterpret_cast<float2*>(&smem.red64[sr0][col]) = make_float2(acc[mi][h][0], acc[mi][h][1]);
            *reinterpret_cast<float2*>(&smem.red64[sr1][col]) = make_float2(acc[mi][h][2], acc[mi][h][3]);
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < rn; r += 8) {
        const float4 s = *reinterpret_cast<const float4*>(&smem.red64[r][4 * lane]);
        float v[4] = { s.x, s.y, s.z, s.w };
        ml5_exl3::fwht128(v, lane);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float pre = v[q] * (ml5_exl3::HAD_SCALE * sv[q]);
          const float c = clamp_scale * tanhf(pre * inv_clamp_scale);
          const float rv = c > 0.0f ? c : 0.0f;
          v[q] = __bfloat162float(__float2bfloat16(rv * rv)) * su2[q];
        }
        ml5_exl3::fwht128(v, lane);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] *= ml5_exl3::HAD_SCALE;
        const int out_r = base_row + r_base + r;
        uint32_t* dst_e = reinterpret_cast<uint32_t*>(out_inter_e4m3 + (int64_t)out_r * N + col0);
        uint32_t* dst_s = out_inter_sf + (int64_t)out_r * 56 + nb_col;
        ml5_p25::quant_perm128_mxfp8(v, lane, dst_e, dst_s);
      }
    }
  };

  if (R > 96) {
    run_bm.template operator()<8>();
  } else if (R > 64) {
    run_bm.template operator()<6>();
  } else if (R > 48) {
    run_bm.template operator()<4>();
  } else if (R > 32) {
    run_bm.template operator()<3>();
  } else if (R > 16) {
    run_bm.template operator()<2>();
  } else {
    run_bm.template operator()<1>();
  }
}

__global__ void __launch_bounds__(256) tf_ml5_p25_w2_mxfp8(
    const uint8_t* __restrict__ x_e4m3, const uint32_t* __restrict__ x_sf,
    const uint32_t* __restrict__ w2_trellis, const half* __restrict__ w2_svh,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ d_num_tiles,
    const float* __restrict__ top_weights, float* __restrict__ out_f32, int topk) {
  ml5_p25::p25_w2_mxfp8_body<false>(
      x_e4m3, x_sf, w2_trellis, w2_svh, sorted_tok, sorted_slot, tile_expert,
      tile_start, tile_cnt, d_num_tiles, top_weights, out_f32, topk);
}

__global__ void __launch_bounds__(256) tf_ml5_p25_w2_mxfp8_ordered(
    const uint8_t* __restrict__ x_e4m3, const uint32_t* __restrict__ x_sf,
    const uint32_t* __restrict__ w2_trellis, const half* __restrict__ w2_svh,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ d_num_tiles,
    const float* __restrict__ top_weights, float* __restrict__ out_f32, int topk) {
  ml5_p25::p25_w2_mxfp8_body<true>(
      x_e4m3, x_sf, w2_trellis, w2_svh, sorted_tok, sorted_slot, tile_expert,
      tile_start, tile_cnt, d_num_tiles, top_weights, out_f32, topk);
}

// Fast MXFP4 shortlist draft logits for lossless sampled MTP rejection sampling!
// Grid: (num_parts, B, 1), Block: (128, 1, 1) (4 warps).
__global__ void __launch_bounds__(128) tf_ml5_mxfp4_lm_head_logits(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ out_logits,
    int B, int N, int K, int num_parts) {
  const int part = blockIdx.x;
  const int b = blockIdx.y;
  if (b >= B || part >= num_parts) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ __align__(16) half sX[5632];
  const uint4* x_src = reinterpret_cast<const uint4*>(X + (int64_t)b * K);
  const int n_vec8 = K >> 3;
  for (int i = tid; i < n_vec8; i += 128) {
    const uint4 xb = __ldg(x_src + i);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xb);
    half2 hp[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(bp[q]);
      hp[q] = __floats2half2_rn(f.x, f.y);
    }
    *reinterpret_cast<uint4*>(sX + i * 8) = *reinterpret_cast<const uint4*>(hp);
  }
  __syncthreads();

  const int rows_per_part = (N + num_parts - 1) / num_parts;
  const int r_begin = part * rows_per_part;
  const int r_end = (r_begin + rows_per_part < N) ? (r_begin + rows_per_part) : N;
  const int n_blocks = K >> 5;

  for (int row = r_begin + warp; row < r_end; row += 4) {
    const uint4* codes16 = reinterpret_cast<const uint4*>(w_codes + (int64_t)row * (K >> 1));
    const uint8_t* scales = w_scales + (int64_t)row * n_blocks;
    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
      const uint4 packed = ml5_turbo::ld_noalloc_v4(codes16 + blk);
      const float sc = e8m0_to_f32(ml5_turbo::ld_noalloc_u8(scales + blk));
      const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
      const uint4* xv = reinterpret_cast<const uint4*>(sX + blk * 32);
      half2 d0 = __float2half2_rn(0.0f);
      half2 d1 = __float2half2_rn(0.0f);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 xq = xv[g];
        const half2* xp = reinterpret_cast<const half2*>(&xq);
        d0 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 0]), xp[0], d0);
        d1 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 1]), xp[1], d1);
        d0 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 2]), xp[2], d0);
        d1 = __hfma2(ml5_turbo::cvt_e2m1x2_f16x2(pb[g * 4 + 3]), xp[3], d1);
      }
      const float2 f0 = __half22float2(__hadd2(d0, d1));
      acc = fmaf(f0.x + f0.y, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      out_logits[(int64_t)b * N + row] = __float2bfloat16(acc);
    }
  }
}

__global__ void tf_ml5_fill_bf16(__nv_bfloat16* __restrict__ dst, uint16_t raw_val, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) reinterpret_cast<uint16_t*>(dst)[i] = raw_val;
}

// Scatter gathered shortlist logits [rank0(B, loc_n) | rank1(B, loc_n)] into full vocab [B, vocab].
__global__ void tf_ml5_scatter_shortlist_bf16(
    const __nv_bfloat16* __restrict__ gathered,
    const int32_t* __restrict__ all_ids,
    __nv_bfloat16* __restrict__ out_full,
    int B, int loc_n, int tp_size, int vocab) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total_n = (int64_t)loc_n * tp_size;
  if (idx >= (int64_t)B * total_n) return;
  const int b = (int)(idx / total_n);
  const int pos = (int)(idx - (int64_t)b * total_n);
  const int r = pos / loc_n;
  const int j = pos - r * loc_n;
  const int32_t gid = __ldg(all_ids + pos);
  if (gid >= 0 && gid < vocab) {
    const int64_t src_i = ((int64_t)r * B + b) * loc_n + j;
    out_full[(int64_t)b * vocab + gid] = __ldg(gathered + src_i);
  }
}

} // extern "C"

// Q43: Zero-atomic deterministic grouped MXFP4 MoE W2 (SK=4) for compacted sparse layers (B=1..31).
// Supports any K % 128 == 0, K <= 4224, N % 128 == 0. Reads each active expert ONCE per 8 tokens.
// Grid: (N / 128, 4, max_tiles), Block: 256 (16 half-warps). Static smem: 17 KiB, 0 spills.
extern "C" __global__ __launch_bounds__(256) void tf_ml5_mxfp4_moe_w2_v3_sk4(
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
  const int tile_id = blockIdx.z;
  if (tile_id >= d_num_tiles[0]) return;
  const int row0_blk = blockIdx.x * 128;
  if (row0_blk >= N) return;
  const int sk = blockIdx.y; // 0..3

  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;

  const int e = tile_expert[tile_id];
  const int start = tile_start[tile_id];
  const int nb = tile_cnt[tile_id];
  const int k_part = K >> 2;             // K / 4 (always multiple of 32, <= 1056)
  const int k_off = sk * k_part;
  const int blk_start = k_off >> 5;
  const int blk_cnt = k_part >> 5;       // 14..33 blocks of 32
  const int n_blocks_total = K >> 5;
  const int k_half = K >> 1;

  __shared__ __align__(16) half sX[8][1056];
  __shared__ int32_t s_tok[8];
  __shared__ int32_t s_slot[8];
  __shared__ float s_wt[8];

  for (int m0 = 0; m0 < nb; m0 += 8) {
    const int rn = (nb - m0 < 8) ? (nb - m0) : 8;
    if (tid < rn) {
      const int tk = sorted_tok[start + m0 + tid];
      const int sl = sorted_slot[start + m0 + tid];
      s_tok[tid] = tk;
      s_slot[tid] = sl;
      s_wt[tid] = top_weights[(int64_t)tk * topk + sl];
    }
    __syncthreads();

    const int n_vec8 = k_part >> 3;
    for (int idx = tid; idx < rn * n_vec8; idx += 256) {
      const int m = idx / n_vec8;
      const int v = idx - m * n_vec8;
      const int64_t row_base = ((int64_t)s_tok[m] * topk + s_slot[m]) * K + k_off;
      const uint4 xb = __ldg(reinterpret_cast<const uint4*>(inter + row_base) + v);
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xb);
      half2 hp[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(bp[q]);
        hp[q] = __floats2half2_rn(f.x, f.y);
      }
      *reinterpret_cast<uint4*>(sX[m] + v * 8) = *reinterpret_cast<const uint4*>(hp);
    }
    __syncthreads();

    for (int p = 0; p < 8; ++p) {
      const int row = row0_blk + p * 16 + hw;
      const int64_t ridx = (int64_t)e * N + row;
      const uint4* w_ptr = reinterpret_cast<const uint4*>(w2_codes + ridx * k_half) + blk_start;
      const uint8_t* s_ptr = w2_scales + ridx * n_blocks_total + blk_start;
      float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
      for (int blk = hlane; blk < blk_cnt; blk += 16) {
        const uint4 packed = ml5_turbo::ld_noalloc_v4(w_ptr + blk);
        const float sc = e8m0_to_f32(ml5_turbo::ld_noalloc_u8(s_ptr + blk));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
        half2 w[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = ml5_turbo::cvt_e2m1x2_f16x2(pb[i]);
        const int sx_off = blk * 32;
        for (int m = 0; m < rn; ++m) {
          const uint4* xv = reinterpret_cast<const uint4*>(sX[m] + sx_off);
          half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const uint4 xq = xv[g];
            const half2* xp = reinterpret_cast<const half2*>(&xq);
            d0 = __hfma2(w[g * 4 + 0], xp[0], d0);
            d1 = __hfma2(w[g * 4 + 1], xp[1], d1);
            d0 = __hfma2(w[g * 4 + 2], xp[2], d0);
            d1 = __hfma2(w[g * 4 + 3], xp[3], d1);
          }
          const float2 f0 = __half22float2(__hadd2(d0, d1));
          acc[m] = fmaf(f0.x + f0.y, sc, acc[m]);
        }
      }
      for (int m = 0; m < rn; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hlane == 0) {
          const int64_t dst_row = ((int64_t)s_tok[m] * topk + s_slot[m]) * 4 + sk;
          out_f32[dst_row * N + row] = v * s_wt[m];
        }
      }
    }
    __syncthreads();
  }
}

// Q43: Split fused [B, nh + nb] BF16 cuBLASLt output into decay[B, nh] and beta[B, nb].
extern "C" __global__ void tf_ml5_split_decay_beta_bf16(
    const __nv_bfloat16* __restrict__ fused,
    __nv_bfloat16* __restrict__ decay_out,
    __nv_bfloat16* __restrict__ beta_out,
    int B, int nh, int nb) {
  const int b = blockIdx.x * blockDim.y + threadIdx.y;
  if (b >= B) return;
  const int tot = nh + nb;
  const __nv_bfloat16* src = fused + (int64_t)b * tot;
  __nv_bfloat16* d = decay_out + (int64_t)b * nh;
  __nv_bfloat16* bt = beta_out + (int64_t)b * nb;
  for (int i = threadIdx.x; i < tot; i += blockDim.x) {
    const __nv_bfloat16 v = src[i];
    if (i < nh) d[i] = v;
    else bt[i - nh] = v;
  }
}

// ============================================================================
// Q44: Blackwell sm_121a 181-TFLOPS MXFP8 x MXFP4 Tensor Core MoE Prefill!
// Bit-exact E2M1 -> E4M3 weight conversion (zero weight error) + hardware UE8M0
// block scaling for BOTH activations (sfa) and MXFP4 weights (sfb)!
// ============================================================================
namespace ml5_q44 {

// 100% bit-exact E2M1 nibble (4-bit) -> FP8 E4M3 byte:
// 0->0x00, 0.5->0x30, 1->0x38, 1.5->0x3c, 2->0x40, 3->0x44, 4->0x48, 6->0x4c, plus sign bit.
__device__ __forceinline__ uint32_t e2m1_to_e4m3_byte(uint32_t nib) {
  const uint32_t mag = nib & 7u;
  const uint32_t lut = (mag < 4u) ? 0x3c383000u : 0x4c484440u;
  const uint32_t val = (lut >> ((mag & 3u) << 3)) & 0xffu;
  return val | ((nib & 8u) << 4);
}

// Convert 2 packed E2M1 bytes (4 FP4 elements) -> 1 uint32_t (4 E4M3 bytes, exact).
__device__ __forceinline__ uint32_t cvt_e2m1x4_e4m3x4(uint16_t packed2) {
  const uint32_t b0 = e2m1_to_e4m3_byte((uint32_t)(packed2 & 0xfu));
  const uint32_t b1 = e2m1_to_e4m3_byte((uint32_t)((packed2 >> 4) & 0xfu));
  const uint32_t b2 = e2m1_to_e4m3_byte((uint32_t)((packed2 >> 8) & 0xfu));
  const uint32_t b3 = e2m1_to_e4m3_byte((uint32_t)((packed2 >> 12) & 0xfu));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <int BID>
__device__ __forceinline__ void mma16832_mxfp8_ab(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {%12, 0}, %11, {%12, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "r"(sfb), "n"(BID));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Quantize 128 linear floats (4 per lane across 32 threads) -> linear E4M3[128] + 4 UE8M0 scales.
__device__ __forceinline__ void quant_linear128_mxfp8(
    const float (&v)[4], int lane,
    uint32_t* __restrict__ dst_e4m3_u32, uint32_t* __restrict__ dst_sf_u32) {
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  const float need = amax * (1.0f / 448.0f);
  uint32_t ue8m0;
  float inv_scale;
  if (need <= 0.0f) {
    ue8m0 = 127u;
    inv_scale = 1.0f;
  } else {
    const uint32_t bits = __float_as_uint(need);
    int exp = (int)((bits >> 23) & 0xffu);
    if (bits & 0x7fffffu) exp += 1;
    exp = max(1, min(254, exp));
    ue8m0 = (uint32_t)exp;
    inv_scale = __uint_as_float((uint32_t)(254 - exp) << 23);
  }
  uint16_t q01, q23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q01) : "f"(v[0] * inv_scale), "f"(v[1] * inv_scale));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q23) : "f"(v[2] * inv_scale), "f"(v[3] * inv_scale));
  dst_e4m3_u32[lane] = __byte_perm((uint32_t)q01, (uint32_t)q23, 0x5410u);
  const uint32_t s0 = __shfl_sync(0xffffffffu, ue8m0, 0);
  const uint32_t s1 = __shfl_sync(0xffffffffu, ue8m0, 8);
  const uint32_t s2 = __shfl_sync(0xffffffffu, ue8m0, 16);
  const uint32_t s3 = __shfl_sync(0xffffffffu, ue8m0, 24);
  if (lane == 0) *dst_sf_u32 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

} // namespace ml5_q44

extern "C" {

// Quantize BF16 latent_in[B, K] (K % 128 == 0) -> linear E4M3[B, K] + UE8M0[B, K/128].
// Grid: (K / 128, (B + 7) / 8, 1), Block: (256, 1, 1) (8 warps).
__global__ void __launch_bounds__(256) tf_ml5_q44_quant_mxfp8(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ out_e4m3,
    uint32_t* __restrict__ out_sf,
    int B, int K) {
  const int k128 = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.y * 8 + warp;
  const int k128_tiles = K >> 7;
  if (tok >= B || k128 >= k128_tiles) return;
  float v[4];
  ml5_exl3::load4_bf16(X + (int64_t)tok * K + k128 * 128 + 4 * lane, v);
  uint32_t* dst_e = reinterpret_cast<uint32_t*>(out_e4m3 + (int64_t)tok * K + k128 * 128);
  uint32_t* dst_s = out_sf + (int64_t)tok * k128_tiles + k128;
  ml5_q44::quant_linear128_mxfp8(v, lane, dst_e, dst_s);
}

// Q44 Blackwell 181-TFLOPS MXFP4 MoE W1 (BM=128, BN=128, BK=128, 8 warps, 0 spills):
// Reads linear E4M3 latent_in[sorted_tok] + MXFP4 w1_codes/w1_scales -> Clamped ReLU^2 -> linear E4M3+UE8M0 moe_inter!
// Supports any N % 128 == 0, K == 1536. Grid: (N / 128, max_t, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_q44_mxfp4_w1_mxfp8_tc(
    const uint8_t* __restrict__ x_e4m3,
    const uint32_t* __restrict__ x_sf,
    const uint8_t* __restrict__ w1_codes,
    const uint8_t* __restrict__ w1_scales,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    uint8_t* __restrict__ out_inter_e4m3,
    uint32_t* __restrict__ out_inter_sf,
    int N, int K, float clamp_scale, float inv_clamp_scale) {
  const int nb_col = blockIdx.x;
  const int tile_idx = blockIdx.y;
  const int n128_tiles = N >> 7;
  if (nb_col >= n128_tiles || tile_idx >= d_num_tiles[0]) return;
  const int R = tile_cnt[tile_idx];
  if (R <= 0) return;

  const int e = tile_expert[tile_idx];
  const int base_row = tile_start[tile_idx];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col0 = nb_col * 128;
  const int k128_tiles = K >> 7;
  const int k_half = K >> 1;

  __shared__ union {
    struct {
      __align__(16) uint8_t sA[2][128][128];
      uint32_t sSF[2][128];
      __align__(16) uint8_t sW[128][64];
      uint32_t sSW[128];
    } pipe;
    __align__(16) float red64[64][128];
  } smem;
  __shared__ int32_t s_tok[128];

  if (tid < 128) {
    const int sr = (tid < R) ? tid : (R - 1);
    s_tok[tid] = sorted_tok[base_row + sr];
  }
  __syncthreads();

  const int sf_row_off = g + ((lane & 1) << 3);
  const uint8_t* w_base_c = w1_codes + ((int64_t)e * N + col0) * k_half;
  const uint32_t* w_base_s = reinterpret_cast<const uint32_t*>(w1_scales) + ((int64_t)e * N + col0) * k128_tiles;

  auto run_bm = [&]<int M_ACT>() {
    constexpr int BM_CUR = M_ACT * 16;
    auto stage_a = [&](int st, int k128) {
      const int n_vec = BM_CUR * 8;
#pragma unroll
      for (int idx = tid; idx < n_vec; idx += 256) {
        const int r = idx >> 3;
        const int v = idx & 7;
        const int pv = v ^ (r & 7);
        ml5_p25::cp_async_16(&smem.pipe.sA[st][r][pv << 4], x_e4m3 + (int64_t)s_tok[r] * K + k128 * 128 + (v << 4));
      }
      if (tid < BM_CUR) {
        smem.pipe.sSF[st][tid] = __ldg(x_sf + (int64_t)s_tok[tid] * k128_tiles + k128);
      }
      ml5_p25::cp_async_commit();
    };

    stage_a(0, 0);

    float acc[M_ACT][2][4];
#pragma unroll
    for (int mi = 0; mi < M_ACT; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[mi][h][q] = 0.0f;

    for (int k128 = 0; k128 < k128_tiles; ++k128) {
      const int st = k128 & 1;
      // Load 128 x 64 bytes of MXFP4 w1_codes + 128 x 4B scales into sW/sSW while waiting on sA[st]
#pragma unroll
      for (int idx = tid; idx < 512; idx += 256) {
        const int r = idx >> 2;
        const int v = idx & 3;
        const int pv = v ^ (r & 3);
        *reinterpret_cast<uint4*>(&smem.pipe.sW[r][pv << 4]) =
            __ldg(reinterpret_cast<const uint4*>(w_base_c + (int64_t)r * k_half + k128 * 64 + (v << 4)));
      }
      if (tid < 128) {
        smem.pipe.sSW[tid] = __ldg(w_base_s + (int64_t)tid * k128_tiles + k128);
      }
      if (k128 + 1 < k128_tiles) {
        stage_a(st ^ 1, k128 + 1);
        ml5_p25::cp_async_wait<1>();
      } else {
        ml5_p25::cp_async_wait<0>();
      }
      __syncthreads();

      uint32_t sfa[M_ACT];
#pragma unroll
      for (int mi = 0; mi < M_ACT; ++mi) sfa[mi] = smem.pipe.sSF[st][mi * 16 + sf_row_off];
      const int nw0 = warp * 16 + g;
      const int nw1 = nw0 + 8;
      const uint32_t sfb0 = smem.pipe.sSW[nw0];
      const uint32_t sfb1 = smem.pipe.sSW[nw1];

      auto step32 = [&]<int BID>() {
        const int v0 = BID * 2, v1 = v0 + 1;
        const int pv0 = (v0 ^ (g & 7)) << 4;
        const int pv1 = (v1 ^ (g & 7)) << 4;
        const int wpv = (BID ^ (g & 3)) << 4;
        const uint16_t w0_lo = *reinterpret_cast<const uint16_t*>(&smem.pipe.sW[nw0][wpv + 2 * t]);
        const uint16_t w0_hi = *reinterpret_cast<const uint16_t*>(&smem.pipe.sW[nw0][wpv + 8 + 2 * t]);
        const uint16_t w1_lo = *reinterpret_cast<const uint16_t*>(&smem.pipe.sW[nw1][wpv + 2 * t]);
        const uint16_t w1_hi = *reinterpret_cast<const uint16_t*>(&smem.pipe.sW[nw1][wpv + 8 + 2 * t]);
        const uint32_t b0_0 = ml5_q44::cvt_e2m1x4_e4m3x4(w0_lo);
        const uint32_t b0_1 = ml5_q44::cvt_e2m1x4_e4m3x4(w0_hi);
        const uint32_t b1_0 = ml5_q44::cvt_e2m1x4_e4m3x4(w1_lo);
        const uint32_t b1_1 = ml5_q44::cvt_e2m1x4_e4m3x4(w1_hi);
#pragma unroll
        for (int mi = 0; mi < M_ACT; ++mi) {
          const int r0 = mi * 16 + g, r1 = r0 + 8;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r0][pv0 + 4 * t]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r1][pv0 + 4 * t]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r0][pv1 + 4 * t]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r1][pv1 + 4 * t]);
          ml5_q44::mma16832_mxfp8_ab<BID>(acc[mi][0], a0, a1, a2, a3, b0_0, b0_1, sfa[mi], sfb0);
          ml5_q44::mma16832_mxfp8_ab<BID>(acc[mi][1], a0, a1, a2, a3, b1_0, b1_1, sfa[mi], sfb1);
        }
      };
      step32.template operator()<0>();
      step32.template operator()<1>();
      step32.template operator()<2>();
      step32.template operator()<3>();
      __syncthreads();
    }

    constexpr int PASSES = (M_ACT + 3) / 4;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
      const int mi0 = pass * 4;
      const int r_base = mi0 * 16;
      if (r_base >= R) break;
      const int rn = min(64, R - r_base);
      if (pass > 0) __syncthreads();
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int mi = mi0 + dm;
        if (mi < M_ACT) {
          const int sr0 = dm * 16 + g;
          const int sr1 = sr0 + 8;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col = warp * 16 + h * 8 + 2 * t;
            *reinterpret_cast<float2*>(&smem.red64[sr0][col]) = make_float2(acc[mi][h][0], acc[mi][h][1]);
            *reinterpret_cast<float2*>(&smem.red64[sr1][col]) = make_float2(acc[mi][h][2], acc[mi][h][3]);
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < rn; r += 8) {
        const float4 s = *reinterpret_cast<const float4*>(&smem.red64[r][4 * lane]);
        float v[4] = { s.x, s.y, s.z, s.w };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float c = clamp_scale * tanhf(v[q] * inv_clamp_scale);
          const float rv = c > 0.0f ? c : 0.0f;
          v[q] = __bfloat162float(__float2bfloat16(rv * rv));
        }
        const int out_r = base_row + r_base + r;
        uint32_t* dst_e = reinterpret_cast<uint32_t*>(out_inter_e4m3 + (int64_t)out_r * N + col0);
        uint32_t* dst_s = out_inter_sf + (int64_t)out_r * n128_tiles + nb_col;
        ml5_q44::quant_linear128_mxfp8(v, lane, dst_e, dst_s);
      }
    }
  };

  if (R > 96) {
    run_bm.template operator()<8>();
  } else if (R > 64) {
    run_bm.template operator()<6>();
  } else if (R > 48) {
    run_bm.template operator()<4>();
  } else if (R > 32) {
    run_bm.template operator()<3>();
  } else if (R > 16) {
    run_bm.template operator()<2>();
  } else {
    run_bm.template operator()<1>();
  }
}

// Q44 Blackwell 181-TFLOPS MXFP4 MoE W2 (ordered, zero-atomic, BM=128, BN=128, BK=128, 8 warps, 0 spills):
// Reads contiguous linear E4M3+UE8M0 moe_inter[start+r, K] + MXFP4 w2_codes/w2_scales -> weighted FP32 out_f32[tok*topk+slot, N].
// Supports any K % 128 == 0, N == 1536. Grid: (12, max_t, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_q44_mxfp4_w2_mxfp8_tc_ordered(
    const uint8_t* __restrict__ x_e4m3,
    const uint32_t* __restrict__ x_sf,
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
  const int nb = blockIdx.x;
  const int tile_idx = blockIdx.y;
  const int n128_tiles = N >> 7;
  if (nb >= n128_tiles || tile_idx >= d_num_tiles[0]) return;
  const int R = tile_cnt[tile_idx];
  if (R <= 0) return;

  const int e = tile_expert[tile_idx];
  const int start = tile_start[tile_idx];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col0 = nb * 128;
  const int k128_tiles = K >> 7;
  const int k_half = K >> 1;

  __shared__ union {
    struct {
      __align__(16) uint8_t sA[2][128][128];
      uint32_t sSF[2][128];
      __align__(16) uint8_t sW[128][64];
      uint32_t sSW[128];
    } pipe;
    __align__(16) float red64[64][128];
  } smem;
  __shared__ int32_t s_dst[128];
  __shared__ float s_wt[128];

  if (tid < R) {
    const int idx = start + tid;
    const int p = sorted_tok[idx] * topk + sorted_slot[idx];
    s_dst[tid] = p;
    s_wt[tid] = __ldg(top_weights + p);
  }
  __syncthreads();

  const int sf_row_off = g + ((lane & 1) << 3);
  const uint8_t* w_base_c = w2_codes + ((int64_t)e * N + col0) * k_half;
  const uint32_t* w_base_s = reinterpret_cast<const uint32_t*>(w2_scales) + ((int64_t)e * N + col0) * k128_tiles;

  auto run_bm = [&]<int M_ACT>() {
    constexpr int BM_CUR = M_ACT * 16;
    auto stage_a = [&](int st, int k128) {
      const int n_vec = BM_CUR * 8;
#pragma unroll
      for (int idx = tid; idx < n_vec; idx += 256) {
        const int r = idx >> 3;
        const int sr = (r < R) ? r : (R - 1);
        const int v = idx & 7;
        const int pv = v ^ (r & 7);
        ml5_p25::cp_async_16(&smem.pipe.sA[st][r][pv << 4], x_e4m3 + (int64_t)(start + sr) * K + k128 * 128 + (v << 4));
      }
      if (tid < BM_CUR) {
        const int sr = (tid < R) ? tid : (R - 1);
        smem.pipe.sSF[st][tid] = __ldg(x_sf + (int64_t)(start + sr) * k128_tiles + k128);
      }
      ml5_p25::cp_async_commit();
    };

    stage_a(0, 0);

    float acc[M_ACT][2][4];
#pragma unroll
    for (int mi = 0; mi < M_ACT; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[mi][h][q] = 0.0f;

    for (int k128 = 0; k128 < k128_tiles; ++k128) {
      const int st = k128 & 1;
#pragma unroll
      for (int idx = tid; idx < 512; idx += 256) {
        const int r = idx >> 2;
        const int v = idx & 3;
        const int pv = v ^ (r & 3);
        *reinterpret_cast<uint4*>(&smem.pipe.sW[r][pv << 4]) =
            __ldg(reinterpret_cast<const uint4*>(w_base_c + (int64_t)r * k_half + k128 * 64 + (v << 4)));
      }
      if (tid < 128) {
        smem.pipe.sSW[tid] = __ldg(w_base_s + (int64_t)tid * k128_tiles + k128);
      }
      if (k128 + 1 < k128_tiles) {
        stage_a(st ^ 1, k128 + 1);
        ml5_p25::cp_async_wait<1>();
      } else {
        ml5_p25::cp_async_wait<0>();
      }
      __syncthreads();

      uint32_t sfa[M_ACT];
#pragma unroll
      for (int mi = 0; mi < M_ACT; ++mi) sfa[mi] = smem.pipe.sSF[st][mi * 16 + sf_row_off];
      const int nw0 = warp * 16 + g;
      const int nw1 = nw0 + 8;
      const uint32_t sfb0 = smem.pipe.sSW[nw0];
      const uint32_t sfb1 = smem.pipe.sSW[nw1];

      auto step32 = [&]<int BID>() {
        const int v0 = BID * 2, v1 = v0 + 1;
        const int pv0 = (v0 ^ (g & 7)) << 4;
        const int pv1 = (v1 ^ (g & 7)) << 4;
        const int wpv = (BID ^ (g & 3)) << 4;
        const uint16_t w0_lo = *reinterpret_cast<const uint16_t*>(&smem.pipe.sW[nw0][wpv + 2 * t]);
        const uint16_t w0_hi = *reinterpret_cast<const uint16_t*>(&smem.pipe.sW[nw0][wpv + 8 + 2 * t]);
        const uint16_t w1_lo = *reinterpret_cast<const uint16_t*>(&smem.pipe.sW[nw1][wpv + 2 * t]);
        const uint16_t w1_hi = *reinterpret_cast<const uint16_t*>(&smem.pipe.sW[nw1][wpv + 8 + 2 * t]);
        const uint32_t b0_0 = ml5_q44::cvt_e2m1x4_e4m3x4(w0_lo);
        const uint32_t b0_1 = ml5_q44::cvt_e2m1x4_e4m3x4(w0_hi);
        const uint32_t b1_0 = ml5_q44::cvt_e2m1x4_e4m3x4(w1_lo);
        const uint32_t b1_1 = ml5_q44::cvt_e2m1x4_e4m3x4(w1_hi);
#pragma unroll
        for (int mi = 0; mi < M_ACT; ++mi) {
          const int r0 = mi * 16 + g, r1 = r0 + 8;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r0][pv0 + 4 * t]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r1][pv0 + 4 * t]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r0][pv1 + 4 * t]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.pipe.sA[st][r1][pv1 + 4 * t]);
          ml5_q44::mma16832_mxfp8_ab<BID>(acc[mi][0], a0, a1, a2, a3, b0_0, b0_1, sfa[mi], sfb0);
          ml5_q44::mma16832_mxfp8_ab<BID>(acc[mi][1], a0, a1, a2, a3, b1_0, b1_1, sfa[mi], sfb1);
        }
      };
      step32.template operator()<0>();
      step32.template operator()<1>();
      step32.template operator()<2>();
      step32.template operator()<3>();
      __syncthreads();
    }

    constexpr int PASSES = (M_ACT + 3) / 4;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
      const int mi0 = pass * 4;
      const int r_base = mi0 * 16;
      if (r_base >= R) break;
      const int rn = min(64, R - r_base);
      if (pass > 0) __syncthreads();
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int mi = mi0 + dm;
        if (mi < M_ACT) {
          const int sr0 = dm * 16 + g;
          const int sr1 = sr0 + 8;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col = warp * 16 + h * 8 + 2 * t;
            *reinterpret_cast<float2*>(&smem.red64[sr0][col]) = make_float2(acc[mi][h][0], acc[mi][h][1]);
            *reinterpret_cast<float2*>(&smem.red64[sr1][col]) = make_float2(acc[mi][h][2], acc[mi][h][3]);
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < rn; r += 8) {
        const float4 s = *reinterpret_cast<const float4*>(&smem.red64[r][4 * lane]);
        const float wt = s_wt[r_base + r];
        float* dst = out_f32 + (int64_t)s_dst[r_base + r] * N + col0 + 4 * lane;
        *reinterpret_cast<float4*>(dst) = make_float4(s.x * wt, s.y * wt, s.z * wt, s.w * wt);
      }
    }
  };

  if (R > 96) {
    run_bm.template operator()<8>();
  } else if (R > 64) {
    run_bm.template operator()<6>();
  } else if (R > 48) {
    run_bm.template operator()<4>();
  } else if (R > 32) {
    run_bm.template operator()<3>();
  } else if (R > 16) {
    run_bm.template operator()<2>();
  } else {
    run_bm.template operator()<1>();
  }
}

} // extern "C"
