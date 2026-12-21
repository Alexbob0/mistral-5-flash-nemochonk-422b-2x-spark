// Modified for Q36 on 2026-12-20. Portions from palmsnipe 176fe07 (Apache-2.0).
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
// Mistral 5 EXL3 mul1 (K=3/4/5/6/8) + OCP MXFP8 CUDA kernels for sm_121 (Blackwell GB10).
// Codebook mul1 (0x83DCD12D), trellis bit-windowing, and FWHT-128 follow TensorFold exl3_decode.cuh.
#pragma once

#include <cuda_fp16.h>

namespace ml5_exl3 {

constexpr float HAD_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float HAD_SCALE2 = 0.0078125f;           // 1 / 128

template <int K_BITS>
__host__ __device__ constexpr int tile_words() {
  return 8 * K_BITS;  // 24 (K=3), 48 (K=6), 64 (K=8)
}

template <int K_BITS>
__host__ __device__ constexpr int lane_words() {
  return (K_BITS <= 3) ? 2 : 3;
}

template <int K_BITS>
__device__ __forceinline__ void lane_start(int lane, int& word, int& offset) {
  const int first = (8 * lane + 1) * K_BITS - 16 + 256 * K_BITS;
  word = (first >> 5) % tile_words<K_BITS>();
  offset = first & 31;
}

__device__ __forceinline__ uint32_t window16(uint32_t hi, uint32_t mid, uint32_t lo, int d) {
  if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
  if (d < 32) return __funnelshift_l(mid, hi, d) >> 16;
  if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
  return __funnelshift_l(lo, mid, d - 32) >> 16;
}

// Exact mul1 codebook decode: 2 x 16-bit trellis states -> packed half2 in uint32.
__device__ __forceinline__ uint32_t decode2_mul1(uint32_t s0, uint32_t s1) {
  const uint32_t x0 = s0 * 0x83DCD12Du;
  const uint32_t x1 = s1 * 0x83DCD12Du;
  const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
  const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
  const uint32_t hh = (h0 & 0xffffu) | (h1 << 16);
  const half2 r = __hfma2(
      *reinterpret_cast<const half2*>(&hh),
      __half2half2(__ushort_as_half(0x1eee)),
      __half2half2(__ushort_as_half(0xc931)));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Streaming L1-bypass load for single-use EXL3 trellis weights (MiaAI exl3_decode.cuh: +2.3% on GB10).
__device__ __forceinline__ uint32_t ld_nc_noalloc_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

template <int K_BITS>
__device__ __forceinline__ void ldg_decode_lane(
    const uint32_t* __restrict__ tile,
    int lane,
    uint32_t (&b0)[2],
    uint32_t (&b1)[2], int j=0) {
  constexpr int TW = tile_words<K_BITS>();
  if constexpr(K_BITS==5) {
    const uint32_t* base=tile-j*TW;
    const uint32_t hi=ld_nc_noalloc_u32(base+j*32+lane);
    const uint32_t tail=ld_nc_noalloc_u32(base+256+(j/4)*32+lane)>>(8*(j%4));
    const uint32_t next=__shfl_sync(0xffffffffu,hi,(lane+1)&31);
    const uint32_t mid=(tail<<24)|(next>>8);
    uint32_t st[8];
#pragma unroll
    for(int q=0;q<8;++q) st[q]=window16(hi,mid,0u,q*5);
    b0[0]=decode2_mul1(st[0],st[1]);b0[1]=decode2_mul1(st[2],st[3]);
    b1[0]=decode2_mul1(st[4],st[5]);b1[1]=decode2_mul1(st[6],st[7]);
    return;
  }
  constexpr int LW = lane_words<K_BITS>();
  int word, offset;
  lane_start<K_BITS>(lane, word, offset);
  uint32_t w[LW];
#pragma unroll
  for (int i = 0; i < LW; ++i) {
    w[i] = ld_nc_noalloc_u32(tile + ((word + i) % TW));
  }
  const uint32_t c = (LW > 2) ? w[LW > 2 ? 2 : 0] : 0u;
  const uint32_t hi = __funnelshift_l(w[1], w[0], offset);
  const uint32_t mid = __funnelshift_l(c, w[1], offset);
  const uint32_t lo = c << offset;
  uint32_t s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    s[j] = window16(hi, mid, lo, j * K_BITS);
  }
  b0[0] = decode2_mul1(s[0], s[1]);
  b0[1] = decode2_mul1(s[2], s[3]);
  b1[0] = decode2_mul1(s[4], s[5]);
  b1[1] = decode2_mul1(s[6], s[7]);
}

__device__ __forceinline__ void mma16816_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Unscaled 128-point Walsh-Hadamard transform (4 fp32 values per lane across 32 lanes).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
  const float a = v[0] + v[1];
  const float b = v[0] - v[1];
  const float c = v[2] + v[3];
  const float d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
    }
  }
}

__device__ __forceinline__ void store4_bf16(__nv_bfloat16* dst, const float (&v)[4]) {
  __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
  __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
  uint2 u;
  u.x = *reinterpret_cast<uint32_t*>(&a);
  u.y = *reinterpret_cast<uint32_t*>(&b);
  *reinterpret_cast<uint2*>(dst) = u;
}

__device__ __forceinline__ void store4_f16(half* dst, const float (&v)[4]) {
  half2 a = __floats2half2_rn(v[0], v[1]);
  half2 b = __floats2half2_rn(v[2], v[3]);
  uint2 u;
  u.x = *reinterpret_cast<uint32_t*>(&a);
  u.y = *reinterpret_cast<uint32_t*>(&b);
  *reinterpret_cast<uint2*>(dst) = u;
}

__device__ __forceinline__ void load4_bf16(const __nv_bfloat16* src, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(src);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void load4_f16(const half* src, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(src);
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

// Grouped decode only. 0 baseline, 1 X0, 2 X, 3 WX, 4 WX_hoist.
#ifndef TF_M5_L2
#define TF_M5_L2 0
#endif
static_assert(TF_M5_L2 >= 0 && TF_M5_L2 <= 4, "invalid L2 profile");
template<int Mode>
struct CachePolicy {
  uint64_t first, last;

  __device__ __forceinline__ CachePolicy() {
    if constexpr (Mode == 4) {
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(first));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(last));
    }
  }

  __device__ __forceinline__ uint32_t weight(const uint32_t* p) const {
    if constexpr (Mode < 3) return ld_nc_noalloc_u32(p);
    uint64_t policy;
    if constexpr (Mode == 4) policy = first;
    else asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(policy));
    return v;
  }

  __device__ __forceinline__ uint32_t activation(const uint32_t* p) const {
    uint32_t v;
    if constexpr (Mode == 0) v = __ldg(p);
    else if constexpr (Mode == 1)
      asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    else if constexpr (Mode == 4)
      asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(last));
    else {
      uint64_t policy;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
      asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(policy) : "memory");
    }
    return v;
  }
};

template <int K_BITS, int Mode = 0>
__device__ __forceinline__ void load_step_words(
    const uint32_t* __restrict__ step_base,
    int lane,
    uint32_t (&raw)[8 * lane_words<K_BITS>()], const CachePolicy<Mode>& policy = {}) {
  constexpr int TW = tile_words<K_BITS>();
  constexpr int LW = lane_words<K_BITS>();

  if constexpr (Mode==0 && K_BITS==5) {
#pragma unroll
    for(int p=0;p<2*K_BITS;++p)raw[p]=ld_nc_noalloc_u32(step_base+p*32+lane);
    return;
  }
  int word, offset;
  lane_start<K_BITS>(lane, word, offset);
  // K3 grouped decode: neighboring lanes overlap on the 24 packed
  // words of each tile. Reuse these through the read-only cache instead
  // of issuing two no-allocate loads. Only word 23 wraps at the seam.
  if constexpr (K_BITS == 3 && Mode == 4) {
    // Keep overlapping words in the read-only cache. The caller chooses
    // the L2 eviction hint once for the whole expert tile.
    auto load = [&](const uint32_t* p) {
      uint32_t v;
      asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(policy.first));
      return v;
    };
    const int next = word == 23 ? 0 : word + 1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      raw[2 * j] = load(step_base + j * TW + word);
      raw[2 * j + 1] = load(step_base + j * TW + next);
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int q = 0; q < LW; ++q) {
      const auto* p = step_base + (int64_t)j * TW + ((word + q) % TW);
      // Neighboring K5 lanes reuse trellis words. Allow the read-only L1
      // path for this projection, retaining the existing policy elsewhere.
      if constexpr (K_BITS == 5 && Mode == 0) raw[j * LW + q] = __ldg(p);
      else raw[j * LW + q] = policy.weight(p);
    }
  }
}

template <int K_BITS>
__device__ __forceinline__ void decode_lane_from_raw(
    const uint32_t (&raw)[8 * lane_words<K_BITS>()],
    int j,
    int lane,
    uint32_t (&b0)[2],
    uint32_t (&b1)[2]) {
  constexpr int LW = lane_words<K_BITS>();

  if constexpr(K_BITS==5) {
    const uint32_t hi=raw[j];
    const uint32_t next=__shfl_sync(0xffffffffu,hi,(lane+1)&31);
    uint32_t tail=0;
    if constexpr(K_BITS==5) tail=(raw[8+j/4]>>(8*(j%4)))&255u;
    if constexpr(K_BITS==6) tail=(raw[8+j/2]>>(16*(j%2)))&65535u;
    uint32_t mid=next;
    if constexpr(K_BITS==5) mid=(tail<<24)|(next>>8);
    if constexpr(K_BITS==6) mid=(tail<<16)|(next>>16);
    uint32_t s[8];
#pragma unroll
    for(int i=0;i<8;i++)s[i]=window16(hi,mid,0u,i*K_BITS);
    b0[0]=decode2_mul1(s[0],s[1]);b0[1]=decode2_mul1(s[2],s[3]);
    b1[0]=decode2_mul1(s[4],s[5]);b1[1]=decode2_mul1(s[6],s[7]);
    return;
  }
  int word, offset;
  lane_start<K_BITS>(lane, word, offset);
  const uint32_t w0 = raw[j * LW + 0];
  const uint32_t w1 = raw[j * LW + 1];
  const uint32_t c = (LW > 2) ? raw[j * LW + (LW > 2 ? 2 : 0)] : 0u;
  const uint32_t hi = __funnelshift_l(w1, w0, offset);
  const uint32_t mid = __funnelshift_l(c, w1, offset);
  const uint32_t lo = c << offset;
  uint32_t s[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    s[q] = window16(hi, mid, lo, q * K_BITS);
  }
  b0[0] = decode2_mul1(s[0], s[1]);
  b0[1] = decode2_mul1(s[2], s[3]);
  b1[0] = decode2_mul1(s[4], s[5]);
  b1[1] = decode2_mul1(s[6], s[7]);
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// High-occupancy Self-Resetting Split-K + software-pipelined EXL3 mul1 GEMV for decode / small batch (M <= 8).
// Grid: (N / 128, SK, 1), Block: 128 (4 warps). Static smem: 16 KiB.
// When SK == 1: writes final BF16 directly to y.
// When SK > 1: writes F32 partials to z, last split atomically self-resets counters[nb]=0, sums 0..SK-1 in
// deterministic order via L2-coherent ld.global.cg, applies FWHT-128 * HAD_SCALE * svh, and writes BF16 to y!
template <int K_BITS>
__device__ __forceinline__ void exl3_linear_sk_body(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  constexpr int TW = tile_words<K_BITS>();
  constexpr int LW = lane_words<K_BITS>();
  constexpr int WK = 4;
  __shared__ __align__(16) float red[WK][8][128];

  const int nb = blockIdx.x;
  const int split = blockIdx.y;
  if (nb * 128 >= N || split >= SK) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_tiles = K >> 4;
  const int n_tiles = N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int col0 = nb * 128;

  // Contiguous K-range per (split, warp) for streaming DRAM access.
  const int total_workers = SK * WK;
  const int worker_id = split * WK + warp;
  const int kt_begin = (worker_id * k_tiles) / total_workers;
  const int kt_end = ((worker_id + 1) * k_tiles) / total_workers;

  const int r0 = (g < M) ? g : (M - 1);
  const half* x0 = xh + (int64_t)r0 * K;

  constexpr bool transposed = K_BITS == 5;
  float acc[8][transposed ? 1 : 2][4] = {};

  const uint32_t* nb_base = trellis + (int64_t)(nb * 8) * TW;
  if (kt_begin < kt_end) {
    if constexpr (K_BITS != 3) {
      uint32_t cur[8 * LW], nxt[8 * LW];
      load_step_words<K_BITS>(nb_base + (int64_t)kt_begin * stride_k, lane, cur);
#pragma unroll 1
      for (int kt = kt_begin; kt < kt_end; ++kt) {
        if (kt + 1 < kt_end) {
          load_step_words<K_BITS>(nb_base + (int64_t)(kt + 1) * stride_k, lane, nxt);
        }
        const uint32_t x_lo = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
        const uint32_t x_hi = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
        const uint32_t a[4] = { x_lo, x_lo, x_hi, x_hi };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b0[2], b1[2];
          decode_lane_from_raw<K_BITS>(cur, j, lane, b0, b1);
          if constexpr (transposed) {
            // Weights use all 16 rows of the MMA. Decode has at most 8 inputs.
            const uint32_t w[4] = { b0[0], b1[0], b0[1], b1[1] };
            const uint32_t x[2] = { x_lo, x_hi };
            mma16816_f16(acc[j][0], w, x);
          } else {
            mma16816_f16(acc[j][0], a, b0);
            mma16816_f16(acc[j][1], a, b1);
          }
        }
#pragma unroll
        for (int q = 0; q < 8 * LW; ++q) cur[q] = nxt[q];
      }
    } else {
      for (int kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t x_lo = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
        const uint32_t x_hi = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
        const uint32_t a[4] = { x_lo, x_lo, x_hi, x_hi };
        const uint32_t* t_row = nb_base + (int64_t)kt * stride_k;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b0[2], b1[2];
          ldg_decode_lane<3>(t_row + (int64_t)j * TW, lane, b0, b1);
          mma16816_f16(acc[j][0], a, b0);
          mma16816_f16(acc[j][1], a, b1);
        }
      }
    }
  }

  if constexpr (transposed) {
    // Restore input-major order. XOR keeps each warp's stores on distinct banks.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = (j * 16 + h * 8 + g) ^ (t * 8);
        red[warp][2*t][col] = acc[j][0][2*h];
        red[warp][2*t+1][col] = acc[j][0][2*h+1];
      }
    }
  } else if (g < M) {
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

  for (int r = warp; r < M; r += WK) {
    float4 s = *reinterpret_cast<const float4*>(&red[0][r][(4 * lane) ^ (transposed ? ((r >> 1) * 8) : 0)]);
#pragma unroll
    for (int w = 1; w < WK; ++w) {
      const float4 q = *reinterpret_cast<const float4*>(&red[w][r][(4 * lane) ^ (transposed ? ((r >> 1) * 8) : 0)]);
      s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
    }
    if (SK == 1) {
      float v[4] = { s.x, s.y, s.z, s.w };
      fwht128(v, lane);
      float sv[4];
      load4_f16(svh + col0 + 4 * lane, sv);
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] *= HAD_SCALE * sv[q];
      store4_bf16(y + (int64_t)r * y_stride + col0 + 4 * lane, v);
    } else {
      *reinterpret_cast<float4*>(z + ((int64_t)split * M + r) * N + col0 + 4 * lane) = s;
    }
  }
  if (SK > 1) {
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = (atomicAdd(counters + nb, 1) + 1 == SK) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
      if (threadIdx.x == 0) {
        asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(counters + nb) : "memory");
      }
      for (int r = warp; r < M; r += WK) {
        const int64_t off = (int64_t)r * N + col0 + 4 * lane;
        float4 sum = ld_cg_f4(reinterpret_cast<const float4*>(z + off));
        for (int sp = 1; sp < SK; ++sp) {
          const float4 u = ld_cg_f4(reinterpret_cast<const float4*>(z + (int64_t)sp * M * N + off));
          sum.x += u.x; sum.y += u.y; sum.z += u.z; sum.w += u.w;
        }
        float v[4] = { sum.x, sum.y, sum.z, sum.w };
        fwht128(v, lane);
        float sv[4];
        load4_f16(svh + col0 + 4 * lane, sv);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] *= HAD_SCALE * sv[q];
        store4_bf16(y + (int64_t)r * y_stride + col0 + 4 * lane, v);
      }
    }
  }
}

// Sixteen-row verification uses the whole m16n8k16 fragment and streams
// each trellis tile once. K splitting improves occupancy without changing
// the ordered reduction for each row. The eight-row kernel stays separate.
template <int K_BITS>
__device__ __forceinline__ void exl3_linear_sk16_body(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  constexpr int TW = tile_words<K_BITS>();
  constexpr int LW = lane_words<K_BITS>();
  constexpr int WK = 4;
  __shared__ __align__(16) float red[WK][8][128];

  const int nb = blockIdx.x, split = blockIdx.y;
  if (M < 9 || M > 16 || nb * 128 >= N || split >= SK) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int k_tiles = K >> 4, n_tiles = N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int col0 = nb * 128;
  const int worker = split * WK + warp, workers = SK * WK;
  const int kt_begin = (worker * k_tiles) / workers;
  const int kt_end = ((worker + 1) * k_tiles) / workers;

  const half* x0 = xh + (int64_t)g * K;
  const half* x1 = xh + (int64_t)min(g + 8, M - 1) * K;
  const uint32_t* nb_base = trellis + (int64_t)(nb * 8) * TW;
  float acc[8][2][4] = {};

  if (kt_begin < kt_end) {
    if constexpr (K_BITS != 3) {
      uint32_t cur[8 * LW], nxt[8 * LW];
      load_step_words<K_BITS>(nb_base + (int64_t)kt_begin * stride_k, lane, cur);
#pragma unroll 1
      for (int kt = kt_begin; kt < kt_end; ++kt) {
        if (kt + 1 < kt_end) {
          load_step_words<K_BITS>(nb_base + (int64_t)(kt + 1) * stride_k, lane, nxt);
        }
        const uint32_t a[4] = {
          __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t)),
          __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t)),
          __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8)),
          __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8))};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b0[2], b1[2];
          decode_lane_from_raw<K_BITS>(cur, j, lane, b0, b1);
          mma16816_f16(acc[j][0], a, b0);
          mma16816_f16(acc[j][1], a, b1);
        }
#pragma unroll
        for (int q = 0; q < 8 * LW; ++q) cur[q] = nxt[q];
      }
    } else {
      for (int kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t a[4] = {
          __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t)),
          __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t)),
          __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8)),
          __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8))};
        const uint32_t* tr = nb_base + (int64_t)kt * stride_k;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b0[2], b1[2];
          ldg_decode_lane<K_BITS>(tr + (int64_t)j * TW, lane, b0, b1, j);
          mma16816_f16(acc[j][0], a, b0);
          mma16816_f16(acc[j][1], a, b1);
        }
      }
    }
  }

  // Reuse eight rows of shared reduction scratch for the upper half.
  for (int rlo = 0; rlo < M; rlo += 8) {
    const int rn = min(M - rlo, 8);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = j * 16 + h * 8 + 2 * t;
        *reinterpret_cast<float2*>(&red[warp][g][col]) =
            rlo ? make_float2(acc[j][h][2], acc[j][h][3])
                : make_float2(acc[j][h][0], acc[j][h][1]);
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
      const int row = rlo + r;
      if (SK == 1) {
        float v[4] = { s.x, s.y, s.z, s.w };
        fwht128(v, lane);
        float sv[4];
        load4_f16(svh + col0 + 4 * lane, sv);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] *= HAD_SCALE * sv[q];
        store4_bf16(y + (int64_t)row * y_stride + col0 + 4 * lane, v);
      } else {
        *reinterpret_cast<float4*>(z + ((int64_t)split * M + row) * N + col0 + 4 * lane) = s;
      }
    }
  }

  if (SK > 1) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      last = atomicAdd(counters + nb, 1) + 1 == SK;
    }
    __syncthreads();
    if (last) {
      if (threadIdx.x == 0)
        asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(counters + nb) : "memory");
      for (int r = warp; r < M; r += WK) {
        const int64_t off = (int64_t)r * N + col0 + 4 * lane;
        float4 sum = ld_cg_f4(reinterpret_cast<const float4*>(z + off));
        for (int sp = 1; sp < SK; ++sp) {
          const float4 u = ld_cg_f4(reinterpret_cast<const float4*>(z + (int64_t)sp * M * N + off));
          sum.x += u.x; sum.y += u.y; sum.z += u.z; sum.w += u.w;
        }
        float v[4] = { sum.x, sum.y, sum.z, sum.w };
        fwht128(v, lane);
        float sv[4];
        load4_f16(svh + col0 + 4 * lane, sv);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] *= HAD_SCALE * sv[q];
        store4_bf16(y + (int64_t)r * y_stride + col0 + 4 * lane, v);
      }
    }
  }
}

// Generic EXL3 mul1 Tensor Core GEMM/GEMV: y[M, N] (bf16) = (xh[M, K] @ Q) @ H_128 * HAD_SCALE * svh[N].
// Grid: (N / 128, (M + 15) / 16, 1), Block: 128 (4 warps). Static smem: 16 KiB.
template <int K_BITS>
__device__ __forceinline__ void exl3_linear_body(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K, int y_stride) {
  constexpr int TW = tile_words<K_BITS>();
  constexpr int WK = 4;
  __shared__ __align__(16) float red[WK][8][128];

  const int nb = blockIdx.x;
  const int m0 = blockIdx.y * 16;
  if (m0 >= M || nb * 128 >= N) return;
  const int R = (M - m0 < 16) ? (M - m0) : 16;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_tiles = K >> 4;
  const int n_tiles = N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int col0 = nb * 128;

  const int r0 = m0 + (g < R ? g : R - 1);
  const int r1 = m0 + (g + 8 < R ? g + 8 : R - 1);
  const half* x0 = xh + (int64_t)r0 * K;
  const half* x1 = xh + (int64_t)r1 * K;

  float acc[8][2][4];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][h][c] = 0.0f;

  for (int kt = warp; kt < k_tiles; kt += WK) {
    uint32_t a[4];
    a[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
    a[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
    a[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
    a[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));

    const uint32_t* t_row = trellis + (int64_t)kt * stride_k + (int64_t)(nb * 8) * TW;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t b0[2], b1[2];
      ldg_decode_lane<K_BITS>(t_row + (int64_t)j * TW, lane, b0, b1, j);
      mma16816_f16(acc[j][0], a, b0);
      mma16816_f16(acc[j][1], a, b1);
    }
  }

  for (int rlo = 0; rlo < R; rlo += 8) {
    const int rn = (R - rlo < 8) ? (R - rlo) : 8;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = j * 16 + h * 8 + 2 * t;
        *reinterpret_cast<float2*>(&red[warp][g][col]) =
            rlo ? make_float2(acc[j][h][2], acc[j][h][3])
                : make_float2(acc[j][h][0], acc[j][h][1]);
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
      fwht128(v, lane);
      float sv[4];
      load4_f16(svh + col0 + 4 * lane, sv);
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] *= HAD_SCALE * sv[q];
      store4_bf16(y + (int64_t)(m0 + rlo + r) * y_stride + col0 + 4 * lane, v);
    }
  }
}

__device__ __forceinline__ uint16_t pack2_f16_to_fp8_x128(uint32_t h2_raw) {
  const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2_raw));
  const __nv_fp8_e4m3 a = __nv_fp8_e4m3(f.x * 128.0f);
  const __nv_fp8_e4m3 b = __nv_fp8_e4m3(f.y * 128.0f);
  return (uint16_t)a.__x | ((uint16_t)b.__x << 8);
}

__device__ __forceinline__ uint32_t pack2_f16_to_bf16(uint32_t h2_raw) {
  const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2_raw));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&b);
}

// One-shot EXL3 trellis slice decode -> row-major FP8 E4M3 [N_tile, K] scaled by 128.0f (exact codebook range [-442, +429]).
// Grid: (K / 16, (N_tile + 63) / 64, 1), Block: 128 (4 warps x 16x16 tile).
template <int K_BITS>
__device__ __forceinline__ void exl3_dequant_to_fp8_body(
    const uint32_t* __restrict__ trellis,
    uint8_t* __restrict__ out_fp8,
    int n0, int N_tile, int N_total, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nt_loc = blockIdx.y * 4 + warp;
  const int kt = blockIdx.x;
  if (nt_loc * 16 >= N_tile || kt * 16 >= K) return;
  constexpr int TW = tile_words<K_BITS>();
  const int n_tiles_total = N_total >> 4;
  const int nt = (n0 >> 4) + nt_loc;
  const uint32_t* tile = trellis + ((int64_t)kt * n_tiles_total + nt) * TW;
  uint32_t b0[2], b1[2];
  ldg_decode_lane<K_BITS>(tile, lane, b0, b1, nt&7);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = nt_loc * 16 + g;
  const int r1 = r0 + 8;
  const int c0 = kt * 16 + 2 * t;
  *reinterpret_cast<uint16_t*>(out_fp8 + (int64_t)r0 * K + c0) = pack2_f16_to_fp8_x128(b0[0]);
  *reinterpret_cast<uint16_t*>(out_fp8 + (int64_t)r0 * K + c0 + 8) = pack2_f16_to_fp8_x128(b0[1]);
  *reinterpret_cast<uint16_t*>(out_fp8 + (int64_t)r1 * K + c0) = pack2_f16_to_fp8_x128(b1[0]);
  *reinterpret_cast<uint16_t*>(out_fp8 + (int64_t)r1 * K + c0 + 8) = pack2_f16_to_fp8_x128(b1[1]);
}

// One-shot EXL3 trellis slice decode -> row-major BF16 [N_tile, K] (unscaled, for cuBLASLt BF16 reference/fallback).
// Grid: (K / 16, (N_tile + 63) / 64, 1), Block: 128 (4 warps x 16x16 tile).
template <int K_BITS>
__device__ __forceinline__ void exl3_dequant_to_bf16_body(
    const uint32_t* __restrict__ trellis,
    __nv_bfloat16* __restrict__ out_bf16,
    int n0, int N_tile, int N_total, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nt_loc = blockIdx.y * 4 + warp;
  const int kt = blockIdx.x;
  if (nt_loc * 16 >= N_tile || kt * 16 >= K) return;
  constexpr int TW = tile_words<K_BITS>();
  const int n_tiles_total = N_total >> 4;
  const int nt = (n0 >> 4) + nt_loc;
  const uint32_t* tile = trellis + ((int64_t)kt * n_tiles_total + nt) * TW;
  uint32_t b0[2], b1[2];
  ldg_decode_lane<K_BITS>(tile, lane, b0, b1, nt&7);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = nt_loc * 16 + g;
  const int r1 = r0 + 8;
  const int c0 = kt * 16 + 2 * t;
  *reinterpret_cast<uint32_t*>(out_bf16 + (int64_t)r0 * K + c0) = pack2_f16_to_bf16(b0[0]);
  *reinterpret_cast<uint32_t*>(out_bf16 + (int64_t)r0 * K + c0 + 8) = pack2_f16_to_bf16(b0[1]);
  *reinterpret_cast<uint32_t*>(out_bf16 + (int64_t)r1 * K + c0) = pack2_f16_to_bf16(b1[0]);
  *reinterpret_cast<uint32_t*>(out_bf16 + (int64_t)r1 * K + c0 + 8) = pack2_f16_to_bf16(b1[1]);
}

}  // namespace ml5_exl3

extern "C" {

// Input rotation: xh[M, K] (f16) = ((bf16(x[M, K]) * f16(suh[K])) @ H_128) * HAD_SCALE.
// Grid: ((K + 511) / 512, M, 1), Block: 128 (4 warps x 128 cols).
__global__ void __launch_bounds__(128) tf_ml5_exl3_rot_in_bf16(
    const __nv_bfloat16* __restrict__ x,
    const half* __restrict__ suh,
    half* __restrict__ xh,
    int M, int K) {
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int row = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (row >= M || blk * 128 >= K) return;
  const int k = blk * 128 + 4 * lane;
  float v[4], s[4];
  ml5_exl3::load4_bf16(x + (int64_t)row * K + k, v);
  ml5_exl3::load4_f16(suh + k, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= s[j];
  ml5_exl3::fwht128(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= ml5_exl3::HAD_SCALE;
  ml5_exl3::store4_f16(xh + (int64_t)row * K + k, v);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_k3(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K, int y_stride) {
  ml5_exl3::exl3_linear_body<3>(xh, trellis, svh, y, M, N, K, y_stride);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_k4(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K, int y_stride) {
  ml5_exl3::exl3_linear_body<4>(xh, trellis, svh, y, M, N, K, y_stride);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_k5(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K, int y_stride) {
  ml5_exl3::exl3_linear_body<5>(xh, trellis, svh, y, M, N, K, y_stride);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_k6(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K, int y_stride) {
  ml5_exl3::exl3_linear_body<6>(xh, trellis, svh, y, M, N, K, y_stride);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_k8(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K, int y_stride) {
  ml5_exl3::exl3_linear_body<8>(xh, trellis, svh, y, M, N, K, y_stride);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk_k3(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk_body<3>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk_k4(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk_body<4>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128, 5) tf_ml5_exl3_linear_sk_k5(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk_body<5>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk_k6(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk_body<6>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk_k8(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk_body<8>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk16_k3(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk16_body<3>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk16_k4(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk16_body<4>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk16_k5(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk16_body<5>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk16_k6(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk16_body<6>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk16_k8(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_sk16_body<8>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

// Deterministic Split-K epilogue: sums SK F32 partials -> FWHT-128 * HAD_SCALE * svh -> BF16.
// Grid: (N / 128, M, 1), Block: 32 (1 warp per 128 cols).
__global__ void __launch_bounds__(32) tf_ml5_exl3_split_finish_bf16(
    const float* __restrict__ z,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int y_stride, int SK) {
  const int nb = blockIdx.x;
  const int r = blockIdx.y;
  const int lane = threadIdx.x;
  if (r >= M || nb * 128 >= N) return;
  const int col0 = nb * 128;
  const int64_t off = (int64_t)r * N + col0 + 4 * lane;
  float4 s = *reinterpret_cast<const float4*>(z + off);
  for (int sp = 1; sp < SK; ++sp) {
    const float4 u = *reinterpret_cast<const float4*>(z + (int64_t)sp * M * N + off);
    s.x += u.x; s.y += u.y; s.z += u.z; s.w += u.w;
  }
  float v[4] = { s.x, s.y, s.z, s.w };
  ml5_exl3::fwht128(v, lane);
  float sv[4];
  ml5_exl3::load4_f16(svh + col0 + 4 * lane, sv);
#pragma unroll
  for (int q = 0; q < 4; ++q) v[q] *= ml5_exl3::HAD_SCALE * sv[q];
  ml5_exl3::store4_bf16(y + (int64_t)r * y_stride + col0 + 4 * lane, v);
}

// In-place MoE w2 input rotation (BF16 -> F16 inside moe_inter; zero extra buffer!).
// w2_suh[e, k] already has K3 zero-column masks applied at load time (suh[c] == 0 for dead cols).
// Grid: ((K + 511) / 512, routes_per_page, pages), Block: 128.
__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w2_rot_in_inplace(
    void* __restrict__ moe_inter,
    const half* __restrict__ w2_suh,
    const int32_t* __restrict__ top_ids,
    int total_slots, int K) {
  const int p = blockIdx.y + blockIdx.z * gridDim.y;
  if (p >= total_slots) return;
  const int e = top_ids[p];
  if (e < 0) return;
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk * 128 >= K) return;
  const int k = blk * 128 + 4 * lane;
  const int64_t off = (int64_t)p * K + k;
  float v[4], s[4];
  ml5_exl3::load4_bf16(reinterpret_cast<const __nv_bfloat16*>(moe_inter) + off, v);
  ml5_exl3::load4_f16(w2_suh + (int64_t)e * K + k, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= s[j];
  ml5_exl3::fwht128(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= ml5_exl3::HAD_SCALE;
  ml5_exl3::store4_f16(reinterpret_cast<half*>(moe_inter) + off, v);
}

// EXL3 K=3 MoE w2 decode / small-batch (B < 32): WK=4 + SK=2 software-pipelined, zero atomics!
// Grid: (N / 128, 2, B * topk), Block: 128 (4 warps). Writes weighted F32 partial to partials[(p * 2 + sp) * N + col].
__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w2_k3_vec(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ w2_trellis,
    const half* __restrict__ w2_svh,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ partials_f32,
    int B, int topk, int N, int K) {
  constexpr int TW = ml5_exl3::tile_words<3>();
  constexpr int LW = ml5_exl3::lane_words<3>();
  constexpr int WK = 4;
  constexpr int SK = 2;
  __shared__ __align__(16) float red[WK][128];

  const int nb = blockIdx.x;
  const int sp = blockIdx.y;
  const int p = blockIdx.z;
  if (p >= B * topk || sp >= SK || nb * 128 >= N) return;
  const int e = top_ids[p];
  if (e < 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_tiles = K >> 4;
  const int n_tiles = N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int64_t expert_words = (int64_t)k_tiles * stride_k;
  const uint32_t* nb_base = w2_trellis + (int64_t)e * expert_words + (int64_t)(nb * 8) * TW;
  const half* xp = xh + (int64_t)p * K;
  const int col0 = nb * 128;

  const int worker_id = sp * WK + warp;
  const int kt_begin = (worker_id * k_tiles) / (SK * WK);
  const int kt_end = ((worker_id + 1) * k_tiles) / (SK * WK);

  float acc[8][2][4];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][h][c] = 0.0f;

  if (kt_begin < kt_end) {
    uint32_t cur[8 * LW], nxt[8 * LW];
    ml5_exl3::load_step_words<3>(nb_base + (int64_t)kt_begin * stride_k, lane, cur);
#pragma unroll 1
    for (int kt = kt_begin; kt < kt_end; ++kt) {
      if (kt + 1 < kt_end) {
        ml5_exl3::load_step_words<3>(nb_base + (int64_t)(kt + 1) * stride_k, lane, nxt);
      }
      const uint32_t x_lo = __ldg(reinterpret_cast<const uint32_t*>(xp + kt * 16 + 2 * t));
      const uint32_t x_hi = __ldg(reinterpret_cast<const uint32_t*>(xp + kt * 16 + 2 * t + 8));
      const uint32_t a[4] = { x_lo, x_lo, x_hi, x_hi };
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b0[2], b1[2];
        ml5_exl3::decode_lane_from_raw<3>(cur, j, lane, b0, b1);
        ml5_exl3::mma16816_f16(acc[j][0], a, b0);
        ml5_exl3::mma16816_f16(acc[j][1], a, b1);
      }
#pragma unroll
      for (int q = 0; q < 8 * LW; ++q) cur[q] = nxt[q];
    }
  }

  // Only row 0 (g == 0) is needed for single-row GEMV.
  if (g == 0) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = j * 16 + h * 8 + 2 * t;
        *reinterpret_cast<float2*>(&red[warp][col]) = make_float2(acc[j][h][0], acc[j][h][1]);
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    float4 s = *reinterpret_cast<const float4*>(&red[0][4 * lane]);
#pragma unroll
    for (int w = 1; w < WK; ++w) {
      const float4 q = *reinterpret_cast<const float4*>(&red[w][4 * lane]);
      s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
    }
    float v[4] = { s.x, s.y, s.z, s.w };
    ml5_exl3::fwht128(v, lane);
    float sv[4];
    ml5_exl3::load4_f16(w2_svh + (int64_t)e * N + col0 + 4 * lane, sv);
    const float wt = __ldg(top_weights + p) * ml5_exl3::HAD_SCALE;
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] *= wt * sv[q];
    *reinterpret_cast<float4*>(partials_f32 + (int64_t)(p * SK + sp) * N + col0 + 4 * lane) =
        make_float4(v[0], v[1], v[2], v[3]);
  }
}

// Deterministic atomic-free reduction of active local MoE slot partials [B, topk, SK, N] (f32) -> out[B, N] (bf16).
__global__ void tf_ml5_moe_reduce_slots_f32_to_bf16(
    const float* __restrict__ partials_f32,
    const int32_t* __restrict__ top_ids,
    __nv_bfloat16* __restrict__ out,
    int B, int topk, int N, int SK) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int tok = blockIdx.y;
  if (tok >= B || col >= N) return;
  float sum = 0.0f;
  const int base = tok * topk;
  // Native decode uses ten routes, four fixed splits, 1536 columns.
  // Hoist the masks and expose independent loads without changing the
  // FP32 sum order. Negative routes are absent on this rank.
  if (B <= 32 && topk == 10 && SK == 4 && N == 1536) {
    const float* p = partials_f32 + base * 4 * 1536 + col;
#pragma unroll
    for (int s = 0; s < 10; ++s) {
      if (top_ids[base + s] >= 0) {
#pragma unroll
        for (int sp = 0; sp < 4; ++sp)
          sum = __fadd_rn(sum, p[(s * 4 + sp) * 1536]);
      }
    }
    out[tok * 1536 + col] = __float2bfloat16(sum);
    return;
  }
  for (int s = 0; s < topk; ++s) {
    if (top_ids[base + s] >= 0) {
      const int64_t p_sk = (int64_t)(base + s) * SK;
      for (int sp = 0; sp < SK; ++sp) {
        sum += partials_f32[(p_sk + sp) * N + col];
      }
    }
  }
  out[(int64_t)tok * N + col] = __float2bfloat16(sum);
}

// EXL3 K=3 MoE w2 prefill (B >= 32): reuses moe_build_tiles (up to 64 items per expert tile).
// Grid: (N / 128, max_t, 1), Block: 128 (4 warps). Accumulates weighted F32 into out_f32[tok, col].
__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_w2_k3_tc(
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
  constexpr int WK = 4;
  __shared__ __align__(16) float red[WK][8][128];
  __shared__ int s_tok[16];
  __shared__ int s_p[16];
  __shared__ float s_wt[16];

  const int nb = blockIdx.x;
  const int tile_idx = blockIdx.y;
  if (nb * 128 >= N || tile_idx >= num_tiles[0]) return;

  const int e = tile_expert[tile_idx];
  const int start = tile_start[tile_idx];
  const int cnt = tile_cnt[tile_idx];
  if (cnt <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_tiles = K >> 4;
  const int n_tiles = N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const uint32_t* T = w2_trellis + (int64_t)e * (int64_t)k_tiles * stride_k;
  const int col0 = nb * 128;

  for (int m0 = 0; m0 < cnt; m0 += 16) {
    const int R = (cnt - m0 < 16) ? (cnt - m0) : 16;
    if (threadIdx.x < 16) {
      const int idx = start + m0 + ((threadIdx.x < R) ? threadIdx.x : (R - 1));
      const int tok = sorted_tok[idx];
      const int sl = sorted_slot[idx];
      const int p = tok * topk + sl;
      s_tok[threadIdx.x] = tok;
      s_p[threadIdx.x] = p;
      s_wt[threadIdx.x] = __ldg(top_weights + p);
    }
    __syncthreads();

    const half* x0 = xh + (int64_t)s_p[g] * K;
    const half* x1 = xh + (int64_t)s_p[g + 8] * K;

    float acc[8][2][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][h][c] = 0.0f;

    for (int kt = warp; kt < k_tiles; kt += WK) {
      uint32_t a[4];
      a[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
      a[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
      a[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
      a[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));

      const uint32_t* t_row = T + (int64_t)kt * stride_k + (int64_t)(nb * 8) * TW;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b0[2], b1[2];
        ml5_exl3::ldg_decode_lane<3>(t_row + (int64_t)j * TW, lane, b0, b1);
        ml5_exl3::mma16816_f16(acc[j][0], a, b0);
        ml5_exl3::mma16816_f16(acc[j][1], a, b1);
      }
    }

    for (int rlo = 0; rlo < R; rlo += 8) {
      const int rn = (R - rlo < 8) ? (R - rlo) : 8;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = j * 16 + h * 8 + 2 * t;
          *reinterpret_cast<float2*>(&red[warp][g][col]) =
              rlo ? make_float2(acc[j][h][2], acc[j][h][3])
                  : make_float2(acc[j][h][0], acc[j][h][1]);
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
        const float wt = s_wt[rlo + r] * ml5_exl3::HAD_SCALE;
        const int tok = s_tok[rlo + r];
        float* dst = out_f32 + (int64_t)tok * N + col0 + 4 * lane;
#pragma unroll
        for (int q = 0; q < 4; ++q) atomicAdd(dst + q, v[q] * wt * sv[q]);
      }
    }
    __syncthreads();
  }
}

// Vocab-parallel OCP MXFP8 embedding lookup: writes BF16 row for owned tokens, 0.0 for remote tokens.
// Grid: ((dim + 255) / 256, B, 1), Block: 256.
__global__ void tf_ml5_embed_lookup_vp_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scales,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ out,
    int B, int dim, int vocab_offset, int local_vocab) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (row >= B || col >= dim) return;
  const int local_id = tok_ids[row] - vocab_offset;
  if (local_id >= 0 && local_id < local_vocab) {
    __nv_fp8_e4m3 q;
    q.__x = __ldg(w_fp8 + (int64_t)local_id * dim + col);
    const float sc = e8m0_to_f32(__ldg(w_scales + (int64_t)local_id * (dim >> 5) + (col >> 5)));
    out[(int64_t)row * dim + col] = __float2bfloat16((float)q * sc);
  } else {
    out[(int64_t)row * dim + col] = __float2bfloat16(0.0f);
  }
}

// Vocab-parallel EXL3 K=8 sliced embedding lookup using exact (-1)^popc(r & r_out) + FWHT-128.
// Grid: (dim / 128, B, 1), Block: 32 (1 warp per 128-col block). Smem: 512 bytes.
__global__ void __launch_bounds__(32) tf_ml5_embed_lookup_vp_exl3_k8(
    const uint32_t* __restrict__ trellis_slices,
    const half* __restrict__ suh_slices,
    const half* __restrict__ svh_slices,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ out,
    int B, int dim, int vocab_offset, int local_vocab, int slice_rows) {
  constexpr int TW = ml5_exl3::tile_words<8>();
  __shared__ float kbuf[128];

  const int kb = blockIdx.x;
  const int row = blockIdx.y;
  const int lane = threadIdx.x;
  if (row >= B || kb * 128 >= dim) return;

  const int local_id = tok_ids[row] - vocab_offset;
  if (local_id < 0 || local_id >= local_vocab) {
    float z[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    ml5_exl3::store4_bf16(out + (int64_t)row * dim + kb * 128 + 4 * lane, z);
    return;
  }

  const int sl = local_id / slice_rows;
  const int row_in_sl = local_id - sl * slice_rows;
  const int nb = row_in_sl >> 7;
  const int r_out = row_in_sl & 127;

  const int k_tiles = dim >> 4;
  const int n_tiles = slice_rows >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int64_t slice_words = (int64_t)k_tiles * stride_k;
  const uint32_t* T = trellis_slices + (int64_t)sl * slice_words;

  const int g = lane >> 2;
  const int t = lane & 3;

  for (int kt = 0; kt < 8; ++kt) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const uint32_t* t_row = T + (int64_t)(kb * 8 + kt) * stride_k + (int64_t)(nb * 8) * TW;
    for (int nt = 0; nt < 8; ++nt) {
      uint32_t b0[2], b1[2];
      ml5_exl3::ldg_decode_lane<8>(t_row + (int64_t)nt * TW, lane, b0, b1);
      const float sign0 = (__popc((nt * 16 + g) & r_out) & 1) ? -1.0f : 1.0f;
      const float sign1 = (__popc((nt * 16 + g + 8) & r_out) & 1) ? -1.0f : 1.0f;
      const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&b0[0]));
      const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&b0[1]));
      const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&b1[0]));
      const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&b1[1]));
      s0 += sign0 * f00.x + sign1 * f10.x;
      s1 += sign0 * f00.y + sign1 * f10.y;
      s2 += sign0 * f01.x + sign1 * f11.x;
      s3 += sign0 * f01.y + sign1 * f11.y;
    }
    // Reduce across the 8 groups g=0..7 (same t = lane & 3).
#pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
      s0 += __shfl_xor_sync(0xffffffffu, s0, off);
      s1 += __shfl_xor_sync(0xffffffffu, s1, off);
      s2 += __shfl_xor_sync(0xffffffffu, s2, off);
      s3 += __shfl_xor_sync(0xffffffffu, s3, off);
    }
    if (g == 0) {
      kbuf[kt * 16 + 2 * t] = s0;
      kbuf[kt * 16 + 2 * t + 1] = s1;
      kbuf[kt * 16 + 2 * t + 8] = s2;
      kbuf[kt * 16 + 2 * t + 9] = s3;
    }
  }
  __syncwarp();

  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = kbuf[4 * lane + j];
  ml5_exl3::fwht128(v, lane);
  float su[4];
  ml5_exl3::load4_f16(suh_slices + (int64_t)sl * dim + kb * 128 + 4 * lane, su);
  const float sv = __half2float(__ldg(svh_slices + (int64_t)sl * slice_rows + row_in_sl)) * ml5_exl3::HAD_SCALE2;
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= sv * su[j];
  ml5_exl3::store4_bf16(out + (int64_t)row * dim + kb * 128 + 4 * lane, v);
}

// Vectorized OCP MXFP8 GEMV/GEMM: y[B, N] (bf16) = (W_e4m3[N, K] * e8m0[N, K/32]) @ x[B, K].
// Grid: ((N + 3) / 4, B, 1), Block: 128 (4 warps x 1 row each). K % 32 == 0.
// Multi-row OCP MXFP8 linear GEMM/GEMV: reads each MXFP8 weight row ONCE for up to 8 input rows!
// Grid: ((N + 3) / 4, (B + 7) / 8, 1), Block: 128 (4 warps, 1 output row per warp).
__global__ void __launch_bounds__(128) tf_ml5_mxfp8_gemm_bf16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int B, int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int b0 = blockIdx.y * 8;
  if (row >= N || b0 >= B) return;
  const int rn = (B - b0 < 8) ? (B - b0) : 8;

  const int n_blocks = K >> 5;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const uint8_t* s_row = scales + (int64_t)row * n_blocks;
  const int half_blocks = n_blocks << 1;

  float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
  for (int hb = lane; hb < half_blocks; hb += 32) {
    const float sc = e8m0_to_f32(__ldg(s_row + (hb >> 1)));
    const uint4 wv = __ldg(w16 + hb);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
    float wf[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      __nv_fp8_e4m3 q;
      q.__x = wb[i];
      wf[i] = (float)q * sc;
    }
    const int x_off = hb << 1;
    for (int m = 0; m < rn; ++m) {
      const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)(b0 + m) * K);
      const uint4 xv0 = __ldg(x8 + x_off);
      const uint4 xv1 = __ldg(x8 + x_off + 1);
      const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float sub = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xp0[j]);
        sub = fmaf(wf[2 * j], xf.x, sub);
        sub = fmaf(wf[2 * j + 1], xf.y, sub);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xp1[j]);
        sub = fmaf(wf[8 + 2 * j], xf.x, sub);
        sub = fmaf(wf[8 + 2 * j + 1], xf.y, sub);
      }
      acc[m] += sub;
    }
  }
  for (int m = 0; m < rn; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) y[(int64_t)(b0 + m) * N + row] = __float2bfloat16(v);
  }
}

// Local rank argmax pair extraction from BF16 logits [B, loc_v] -> (out_vals[B], out_ids[B]) with vocab_offset.
// Deterministic lower-ID tie-breaking. Grid: (B, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_argmax_local_pair_bf16(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int B, int loc_v, int vocab_offset) {
  const int row = blockIdx.x;
  if (row >= B) return;
  __shared__ float sv[256];
  __shared__ int32_t si[256];
  const __nv_bfloat16* lr = logits + (int64_t)row * loc_v;

  float best_v = -1e30f;
  int32_t best_i = 0x7fffffff;
  for (int i = threadIdx.x; i < loc_v; i += 256) {
    const float v = __bfloat162float(lr[i]);
    const int32_t gid = vocab_offset + i;
    if (v > best_v || (v == best_v && gid < best_i)) {
      best_v = v;
      best_i = gid;
    }
  }
  sv[threadIdx.x] = best_v;
  si[threadIdx.x] = best_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      const float ov = sv[threadIdx.x + s];
      const int32_t oi = si[threadIdx.x + s];
      if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out_vals[row] = sv[0];
    out_ids[row] = si[0];
  }
}

// B1: EXL3 prefill dequantization + FP16->FP8 row quantization + in-place FWHT128 epilogue.
__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k3_to_fp8(
    const uint32_t* __restrict__ trellis, uint8_t* __restrict__ out_fp8, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_fp8_body<3>(trellis, out_fp8, n0, N_tile, N_total, K);
}
__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k4_to_fp8(
    const uint32_t* __restrict__ trellis, uint8_t* __restrict__ out_fp8, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_fp8_body<4>(trellis, out_fp8, n0, N_tile, N_total, K);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k5_to_fp8(
    const uint32_t* __restrict__ trellis, uint8_t* __restrict__ out_fp8, int n0, int N_tile, int N_total, int K) {
  // Four warps decode neighboring K tiles, then the CTA stores full rows
  // in 8-byte vectors. This keeps the [N, K] layout and FP8 rounding.
  // Original grid (K/16, ceil(N_tile/64)). Each group of four CTAs
  // covers one 64x64 square. Keep the scalar stores for partial tiles.
  if ((K & 63) == 0 && (N_tile & 63) == 0 &&
      (reinterpret_cast<uintptr_t>(out_fp8) & 7) == 0) {
    // Four extra halfwords per row stagger the shared memory banks.
    __shared__ __align__(16) uint16_t staging[16][36];
    const int row = blockIdx.y * 64 + (blockIdx.x & 3) * 16;
    const int col = (blockIdx.x >> 2) * 64;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tile_k = (col >> 4) + warp;
    const int tile_n = (n0 + row) >> 4;
    const uint32_t* tile = trellis + ((int64_t)tile_k * (N_total >> 4) + tile_n) * ml5_exl3::tile_words<5>();
    uint32_t b0[2], b1[2];
    ml5_exl3::ldg_decode_lane<5>(tile, lane, b0, b1, tile_n&7);
    const int g = lane >> 2, t = warp * 8 + (lane & 3);
    staging[g][t]     = ml5_exl3::pack2_f16_to_fp8_x128(b0[0]);
    staging[g][t+4]   = ml5_exl3::pack2_f16_to_fp8_x128(b0[1]);
    staging[g+8][t]   = ml5_exl3::pack2_f16_to_fp8_x128(b1[0]);
    staging[g+8][t+4] = ml5_exl3::pack2_f16_to_fp8_x128(b1[1]);
    __syncthreads();
    const int r = threadIdx.x >> 3, c = threadIdx.x & 7;
    reinterpret_cast<uint2*>(out_fp8 + (int64_t)(row + r) * K + col)[c] =
        reinterpret_cast<const uint2*>(&staging[r][0])[c];
    return;
  }
  ml5_exl3::exl3_dequant_to_fp8_body<5>(trellis, out_fp8, n0, N_tile, N_total, K);
}
__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k6_to_fp8(
    const uint32_t* __restrict__ trellis, uint8_t* __restrict__ out_fp8, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_fp8_body<6>(trellis, out_fp8, n0, N_tile, N_total, K);
}
__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k8_to_fp8(
    const uint32_t* __restrict__ trellis, uint8_t* __restrict__ out_fp8, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_fp8_body<8>(trellis, out_fp8, n0, N_tile, N_total, K);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k3_to_bf16(
    const uint32_t* __restrict__ trellis, __nv_bfloat16* __restrict__ out_bf16, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_bf16_body<3>(trellis, out_bf16, n0, N_tile, N_total, K);
}
__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k4_to_bf16(
    const uint32_t* __restrict__ trellis, __nv_bfloat16* __restrict__ out_bf16, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_bf16_body<4>(trellis, out_bf16, n0, N_tile, N_total, K);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k5_to_bf16(
    const uint32_t* __restrict__ trellis, __nv_bfloat16* __restrict__ out_bf16, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_bf16_body<5>(trellis, out_bf16, n0, N_tile, N_total, K);
}
__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k6_to_bf16(
    const uint32_t* __restrict__ trellis, __nv_bfloat16* __restrict__ out_bf16, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_bf16_body<6>(trellis, out_bf16, n0, N_tile, N_total, K);
}
__global__ void __launch_bounds__(128) tf_ml5_exl3_dequant_k8_to_bf16(
    const uint32_t* __restrict__ trellis, __nv_bfloat16* __restrict__ out_bf16, int n0, int N_tile, int N_total, int K) {
  ml5_exl3::exl3_dequant_to_bf16_body<8>(trellis, out_bf16, n0, N_tile, N_total, K);
}

// Input rotation writing BF16 directly (for cuBLASLt BF16 prefill path).
// Grid: ((K + 511) / 512, M, 1), Block: 128.
__global__ void __launch_bounds__(128) tf_ml5_exl3_rot_in_to_bf16(
    const __nv_bfloat16* __restrict__ x,
    const half* __restrict__ suh,
    __nv_bfloat16* __restrict__ xh_bf16,
    int M, int K) {
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int row = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (row >= M || blk * 128 >= K) return;
  const int k = blk * 128 + 4 * lane;
  float v[4], s[4];
  ml5_exl3::load4_bf16(x + (int64_t)row * K + k, v);
  ml5_exl3::load4_f16(suh + k, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= s[j];
  ml5_exl3::fwht128(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= ml5_exl3::HAD_SCALE;
  ml5_exl3::store4_bf16(xh_bf16 + (int64_t)row * K + k, v);
}

// Dynamic per-row FP16 -> FP8 E4M3 quantization (consumes exl3_rot_in_bf16 FP16 output).
// Grid: (m_pad, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_quant_f16_to_fp8_row(
    const half* __restrict__ xh,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ row_scales,
    int M, int m_pad, int K) {
  const int row = blockIdx.x;
  if (row >= m_pad) return;
  uint8_t* out = dst_fp8 + (int64_t)row * K;
  if (row >= M) {
    for (int i = threadIdx.x; i < K; i += 256) out[i] = 0;
    if (threadIdx.x == 0) row_scales[row] = 0.0f;
    return;
  }
  const half* src = xh + (int64_t)row * K;
  float amax = 0.0f;
  for (int i = threadIdx.x; i < K; i += 256) {
    const float v = fabsf(__half2float(src[i]));
    if (v > amax) amax = v;
  }
  __shared__ float sm[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  if (lane == 0) sm[warp] = amax;
  __syncthreads();
  if (threadIdx.x == 0) {
    float g = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]);
    const float sc = (g > 1e-12f) ? (g / 448.0f) : 1.0f;
    sm[0] = (g > 1e-12f) ? (448.0f / g) : 0.0f;
    row_scales[row] = (g > 1e-12f) ? sc : 0.0f;
  }
  __syncthreads();
  const float inv = sm[0];
  for (int i = threadIdx.x; i < K; i += 256) {
    out[i] = __nv_fp8_e4m3(__half2float(src[i]) * inv).__x;
  }
}

// In-place fused EXL3 output epilogue on y[0..M-1, n0..n0+N_tile-1]:
// y <- ((y @ H_128) * HAD_SCALE * svh * (x_scale ? x_scale[row]/128 : 1)).
// Grid: ((N_tile + 511) / 512, M, 1), Block: 128 (4 warps x 128 cols).
__global__ void __launch_bounds__(128) tf_ml5_exl3_epilogue_fwht_bf16(
    __nv_bfloat16* __restrict__ y,
    const half* __restrict__ svh,
    const float* __restrict__ x_scale,
    int M, int n0, int N_tile, int y_stride) {
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int row = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (row >= M || blk * 128 >= N_tile) return;
  const int col = n0 + blk * 128 + 4 * lane;
  float v[4], sv[4];
  ml5_exl3::load4_bf16(y + (int64_t)row * y_stride + col, v);
  ml5_exl3::fwht128(v, lane);
  ml5_exl3::load4_f16(svh + col, sv);
  const float rs = (x_scale != nullptr) ? (x_scale[row] * (ml5_exl3::HAD_SCALE / 128.0f)) : ml5_exl3::HAD_SCALE;
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= rs * sv[j];
  ml5_exl3::store4_bf16(y + (int64_t)row * y_stride + col, v);
}

__global__ void __launch_bounds__(128) tf_ml5_exl3_epilogue_fwht_relu2(
    __nv_bfloat16* __restrict__ y,
    const half* __restrict__ svh,
    const float* __restrict__ x_scale,
    int M, int n0, int N_tile, int y_stride, float scale, float inv_scale) {
  const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int row = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (row >= M || blk * 128 >= N_tile) return;
  const int col = n0 + blk * 128 + 4 * lane;
  float v[4], sv[4];
  ml5_exl3::load4_bf16(y + (int64_t)row * y_stride + col, v);
  ml5_exl3::fwht128(v, lane);
  ml5_exl3::load4_f16(svh + col, sv);
  const float rs = (x_scale != nullptr) ? (x_scale[row] * (ml5_exl3::HAD_SCALE / 128.0f)) : ml5_exl3::HAD_SCALE;
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= rs * sv[j];
  // Preserve the intermediate BF16 rounding of clamped_relu2.
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x = __bfloat162float(__float2bfloat16(v[j]));
    const float c = scale * tanhf(x * inv_scale);
    const float r = c > 0.0f ? c : 0.0f;
    v[j] = r * r;
  }
  ml5_exl3::store4_bf16(y + (int64_t)row * y_stride + col, v);
}

// One-shot tiled OCP MXFP8 -> BF16 weight dequantizer for cuBLASLt prefill GEMM (100% lossless!).
// W: [N, K] FP8 E4M3, scales: [N, K/32] E8M0, out_bf16: [N_tile, K] BF16 for rows [n0 .. n0 + N_tile - 1].
// Grid: (K / 32, (N_tile + 7) / 8, 1), Block: 128 (8 rows x 16 threads, each thread decodes 2 elements).
__global__ void __launch_bounds__(128) tf_ml5_mxfp8_dequant_to_bf16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int n0, int N_tile, int N, int K) {
  const int blk32 = blockIdx.x;
  const int r_local = blockIdx.y * 8 + (threadIdx.x >> 4);
  const int t = threadIdx.x & 15;
  if (r_local >= N_tile) return;
  const int row = n0 + r_local;
  if (row >= N) return;
  const int n_blocks = K >> 5;
  const float sc = e8m0_to_f32(__ldg(scales + (int64_t)row * n_blocks + blk32));
  const int k_off = (blk32 << 5) + (t << 1);
  const uint16_t raw2 = __ldg(reinterpret_cast<const uint16_t*>(W + (int64_t)row * K + k_off));
  __nv_fp8_e4m3 q0, q1;
  q0.__x = static_cast<uint8_t>(raw2 & 0xffu);
  q1.__x = static_cast<uint8_t>(raw2 >> 8);
  const __nv_bfloat162 out2 = __floats2bfloat162_rn((float)q0 * sc, (float)q1 * sc);
  *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (int64_t)r_local * K + k_off) = out2;
}

// Fused EXL3 input rotation + dynamic per-row FP8 E4M3 quantization (eliminates exl3_xh DRAM round-trip!).
// Grid: (M_pad, 1, 1), Block: 256 (8 warps), dynamic smem: K * sizeof(half) bytes (K <= 15360, K % 128 == 0).
__global__ void __launch_bounds__(256) tf_ml5_exl3_rot_in_to_fp8_row(
    const __nv_bfloat16* __restrict__ x,
    const half* __restrict__ suh,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ row_scales,
    int B, int M_pad, int K) {
  const int row = blockIdx.x;
  if (row >= M_pad) return;
  uint8_t* dst = out_fp8 + (int64_t)row * K;
  if (row >= B) {
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(dst)[i] = 0;
    if (threadIdx.x == 0) row_scales[row] = 0.0f;
    return;
  }
  extern __shared__ __align__(8) half sm_row[];
  __shared__ float sm_max[8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float amax = 0.0f;
  for (int blk = warp; blk * 128 < K; blk += 8) {
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    ml5_exl3::load4_bf16(x + (int64_t)row * K + k, v);
    ml5_exl3::load4_f16(suh + k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    ml5_exl3::fwht128(v, lane);
    alignas(8) half h4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      h4[j] = __float2half_rn(v[j] * ml5_exl3::HAD_SCALE);
      const float av = fabsf(__half2float(h4[j]));
      if (av > amax) amax = av;
    }
    *reinterpret_cast<uint2*>(sm_row + k) = *reinterpret_cast<const uint2*>(h4);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  if (lane == 0) sm_max[warp] = amax;
  __syncthreads();
  if (threadIdx.x == 0) {
    float g = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) g = fmaxf(g, sm_max[w]);
    const float sc = (g > 1e-12f) ? (g / 448.0f) : 1.0f;
    sm_max[0] = (g > 1e-12f) ? (448.0f / g) : 0.0f;
    row_scales[row] = (g > 1e-12f) ? sc : 0.0f;
  }
  __syncthreads();
  const float inv = sm_max[0];
  // K is a multiple of 128. Vectorized 4-byte FP8 stores preserve exact FP32 scaling before E4M3 conversion.
  for (int i = 4 * threadIdx.x; i < K; i += 4 * blockDim.x) {
    float v[4];
    ml5_exl3::load4_f16(sm_row + i, v);
    const float4 q = make_float4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    *reinterpret_cast<uint32_t*>(dst + i) = __nv_fp8x4_e4m3(q).__x;
  }
}

// B1 Unrotated Weight Cache: transform W_rot[N, K] (BF16) in-place into W_true = diag(svh)*(HAD*H128)*W_rot*(HAD*H128)*diag(suh).
// Grid: (K/128, N/128, 1), Block: 256 (8 warps). SMEM: half[128][132] = 33.8 KB.
__global__ void __launch_bounds__(256) tf_ml5_exl3_unrotate_bf16_inplace(
    __nv_bfloat16* __restrict__ W,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int N, int K) {
  const int k0 = blockIdx.x * 128;
  const int n0 = blockIdx.y * 128;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  __shared__ __align__(16) half sB[128][132];
  __shared__ float s_suh[128];
  __shared__ float s_svh[128];
  if (threadIdx.x < 128) {
    s_suh[threadIdx.x] = __half2float(suh[k0 + threadIdx.x]);
    s_svh[threadIdx.x] = __half2float(svh[n0 + threadIdx.x]);
  }
  __syncthreads();

  const float su[4] = { s_suh[4 * lane + 0], s_suh[4 * lane + 1], s_suh[4 * lane + 2], s_suh[4 * lane + 3] };
  for (int r = warp; r < 128; r += 8) {
    float v[4];
    ml5_exl3::load4_bf16(W + (int64_t)(n0 + r) * K + k0 + 4 * lane, v);
    ml5_exl3::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sB[4 * lane + j][r] = __float2half_rn(v[j] * ml5_exl3::HAD_SCALE * su[j]);
    }
  }
  __syncthreads();

  const float sv[4] = { s_svh[4 * lane + 0], s_svh[4 * lane + 1], s_svh[4 * lane + 2], s_svh[4 * lane + 3] };
  for (int c = warp; c < 128; c += 8) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(sB[c][4 * lane + j]);
    ml5_exl3::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sB[c][4 * lane + j] = __float2half_rn(v[j] * ml5_exl3::HAD_SCALE * sv[j]);
    }
  }
  __syncthreads();

  for (int r = warp; r < 128; r += 8) {
    float v[4] = {
      __half2float(sB[4 * lane + 0][r]), __half2float(sB[4 * lane + 1][r]),
      __half2float(sB[4 * lane + 2][r]), __half2float(sB[4 * lane + 3][r]),
    };
    ml5_exl3::store4_bf16(W + (int64_t)(n0 + r) * K + k0 + 4 * lane, v);
  }
}

// Fast non-FWHT BF16 -> per-row FP8 E4M3 quantization (zero smem row buffer, 2 vectorized uint4 passes).
// Grid: (M_pad, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_quant_bf16_to_fp8_row(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ row_scales,
    int M, int M_pad, int K) {
  const int row = blockIdx.x;
  if (row >= M_pad) return;
  uint8_t* dst = out_fp8 + (int64_t)row * K;
  if (row >= M) {
    for (int i = threadIdx.x; i < (K >> 2); i += 256) reinterpret_cast<uint32_t*>(dst)[i] = 0u;
    if (threadIdx.x == 0) row_scales[row] = 0.0f;
    return;
  }
  const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)row * K);
  const int k8 = K >> 3;
  float amax = 0.0f;
  for (int i = threadIdx.x; i < k8; i += 256) {
    const uint4 raw = __ldg(x8 + i);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(p2[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  __shared__ float sm[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  if (lane == 0) sm[warp] = amax;
  __syncthreads();
  if (threadIdx.x == 0) {
    float g = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]);
    const float sc = (g > 1e-12f) ? (g * (1.0f / 448.0f)) : 1.0f;
    sm[0] = (g > 1e-12f) ? (448.0f / g) : 0.0f;
    row_scales[row] = (g > 1e-12f) ? sc : 0.0f;
  }
  __syncthreads();
  const float inv = sm[0];
  uint2* d8 = reinterpret_cast<uint2*>(dst);
  for (int i = threadIdx.x; i < k8; i += 256) {
    const uint4 raw = __ldg(x8 + i);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p2[0]);
    const float2 f1 = __bfloat1622float2(p2[1]);
    const float2 f2 = __bfloat1622float2(p2[2]);
    const float2 f3 = __bfloat1622float2(p2[3]);
    uint2 out;
    out.x = __nv_fp8x4_e4m3(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv)).__x;
    out.y = __nv_fp8x4_e4m3(make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv)).__x;
    d8[i] = out;
  }
}

// Fast per-tensor BF16 absmax reduction into uint32_t (caller zeros d_amax_u32 first).
// Grid: (min((n8 + 255) / 256, 256), 1, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_amax_bf16_tensor(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ d_amax_u32,
    int64_t total_elems) {
  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  const int64_t n8 = total_elems >> 3;
  float amax = 0.0f;
  for (int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x; i < n8; i += (int64_t)gridDim.x * 256) {
    const uint4 raw = __ldg(x8 + i);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(p2[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  __shared__ float sm[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  if (lane == 0) sm[warp] = amax;
  __syncthreads();
  if (threadIdx.x == 0) {
    float g = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) g = fmaxf(g, sm[w]);
    atomicMax(d_amax_u32, __float_as_uint(g));
  }
}

// Fast per-tensor BF16 -> FP8 E4M3 quantization using precomputed d_amax_u32 (writes 1 float to out_scale).
// Grid: (min((m_pad*k8 + 255)/256, 2048), 1, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_quant_bf16_to_fp8_tensor(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ d_amax_u32,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int M, int M_pad, int K) {
  const float g = __uint_as_float(*d_amax_u32);
  const float inv = (g > 1e-12f) ? (448.0f / g) : 0.0f;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    out_scale[0] = (g > 1e-12f) ? (g * (1.0f / 448.0f)) : 0.0f;
  }
  const int64_t valid8 = ((int64_t)M * K) >> 3;
  const int64_t tot8 = ((int64_t)M_pad * K) >> 3;
  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  uint2* d8 = reinterpret_cast<uint2*>(out_fp8);
  for (int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x; i < tot8; i += (int64_t)gridDim.x * 256) {
    if (i < valid8) {
      const uint4 raw = __ldg(x8 + i);
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(p2[0]);
      const float2 f1 = __bfloat1622float2(p2[1]);
      const float2 f2 = __bfloat1622float2(p2[2]);
      const float2 f3 = __bfloat1622float2(p2[3]);
      uint2 out;
      out.x = __nv_fp8x4_e4m3(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv)).__x;
      out.y = __nv_fp8x4_e4m3(make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv)).__x;
      d8[i] = out;
    } else {
      d8[i] = make_uint2(0u, 0u);
    }
  }
}

// Vectorized 8x BF16 in-place row/col scale epilogue (ZERO FWHT, ZERO svh).
// Grid: ((N + 2047) / 2048, M, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_epilogue_scale_bf16(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ w_scale,
    const float* __restrict__ x_scale,
    int M, int N) {
  const int row = blockIdx.y;
  const int col = (blockIdx.x * 256 + threadIdx.x) * 8;
  if (row >= M || col >= N) return;
  const float xs = __ldg(x_scale + row);
  uint4* yp = reinterpret_cast<uint4*>(y + (int64_t)row * N + col);
  const float4 ws0 = __ldg(reinterpret_cast<const float4*>(w_scale + col));
  const float4 ws1 = __ldg(reinterpret_cast<const float4*>(w_scale + col + 4));
  uint4 raw = *yp;
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(p2[0]);
  const float2 f1 = __bfloat1622float2(p2[1]);
  const float2 f2 = __bfloat1622float2(p2[2]);
  const float2 f3 = __bfloat1622float2(p2[3]);
  p2[0] = __floats2bfloat162_rn(f0.x * xs * ws0.x, f0.y * xs * ws0.y);
  p2[1] = __floats2bfloat162_rn(f1.x * xs * ws0.z, f1.y * xs * ws0.w);
  p2[2] = __floats2bfloat162_rn(f2.x * xs * ws1.x, f2.y * xs * ws1.y);
  p2[3] = __floats2bfloat162_rn(f3.x * xs * ws1.z, f3.y * xs * ws1.w);
  *yp = raw;
}

__global__ void __launch_bounds__(256) tf_ml5_epilogue_scale_relu2_bf16(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ w_scale,
    const float* __restrict__ x_scale,
    int M, int N, float scale, float inv_scale) {
  const int row = blockIdx.y;
  const int col = (blockIdx.x * 256 + threadIdx.x) * 8;
  if (row >= M || col >= N) return;
  const float xs = __ldg(x_scale + row);
  uint4* yp = reinterpret_cast<uint4*>(y + (int64_t)row * N + col);
  const float4 ws0 = __ldg(reinterpret_cast<const float4*>(w_scale + col));
  const float4 ws1 = __ldg(reinterpret_cast<const float4*>(w_scale + col + 4));
  uint4 raw = *yp;
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&raw);
  auto act = [&](float v) -> float {
    const float x = __bfloat162float(__float2bfloat16(v));
    const float c = scale * tanhf(x * inv_scale);
    const float r = c > 0.0f ? c : 0.0f;
    return r * r;
  };
  const float2 f0 = __bfloat1622float2(p2[0]);
  const float2 f1 = __bfloat1622float2(p2[1]);
  const float2 f2 = __bfloat1622float2(p2[2]);
  const float2 f3 = __bfloat1622float2(p2[3]);
  p2[0] = __floats2bfloat162_rn(act(f0.x * xs * ws0.x), act(f0.y * xs * ws0.y));
  p2[1] = __floats2bfloat162_rn(act(f1.x * xs * ws0.z), act(f1.y * xs * ws0.w));
  p2[2] = __floats2bfloat162_rn(act(f2.x * xs * ws1.x), act(f2.y * xs * ws1.y));
  p2[3] = __floats2bfloat162_rn(act(f3.x * xs * ws1.z), act(f3.y * xs * ws1.w));
  *yp = raw;
}

// Fast read-only max(0, max_i x[i]) over BF16 tensor into uint32_t (caller zeros d_amax_u32 first).
// Used for monotonic clampedRelu2: max_i clampedRelu2(x_i) == clampedRelu2(max(0, max_i x_i))!
// Grid: (min((n8 + 255) / 256, 256), 1, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_amax_bf16_pos(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ d_amax_u32,
    int64_t total_elems) {
  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  const int64_t n8 = total_elems >> 3;
  uint32_t pos_u16 = 0u;
  auto pos2 = [](uint32_t r) -> uint32_t {
    const uint32_t lo = (r & 0x8000u) ? 0u : (r & 0x7fffu);
    const uint32_t hi = (r & 0x80000000u) ? 0u : ((r >> 16) & 0x7fffu);
    return max(lo, hi);
  };
  for (int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x; i < n8; i += (int64_t)gridDim.x * 256) {
    const uint4 raw = __ldg(x8 + i);
    pos_u16 = max(pos_u16, max(max(pos2(raw.x), pos2(raw.y)), max(pos2(raw.z), pos2(raw.w))));
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t wmax = __reduce_max_sync(0xffffffffu, pos_u16);
  __shared__ uint32_t sm[8];
  if (lane == 0) sm[warp] = wmax;
  __syncthreads();
  if (warp == 0) {
    uint32_t bmax = (lane < 8) ? sm[lane] : 0u;
    bmax = __reduce_max_sync(0xffffffffu, bmax);
    if (lane == 0 && bmax != 0u) atomicMax(d_amax_u32, bmax << 16);
  }
}

// Fused clampedRelu2 (BF16 -> FP8 E4M3 direct into clt.fp8_x) with EXACT dynamic per-tensor scale!
// Uses precomputed max_pos = max(0, max_i x[i]) from tf_ml5_amax_bf16_pos -> bit-exact match with
// clampedRelu2 -> amax_bf16_tensor -> quant_bf16_to_fp8_tensor while saving 44% DRAM traffic!
// Grid: (min((m_pad*n8 + 255)/256, 2048), 1, 1), Block: 256.
__global__ void __launch_bounds__(256) tf_ml5_clamped_relu2_to_fp8(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ d_amax_pos_u32,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int M, int M_pad, int N,
    float clamp_scale, float inv_clamp_scale) {
  const float max_x = __uint_as_float(*d_amax_pos_u32);
  float g = 0.0f;
  if (max_x > 0.0f) {
    const float cm = clamp_scale * tanhf(max_x * inv_clamp_scale);
    g = __bfloat162float(__float2bfloat16(cm * cm));
  }
  const float inv = (g > 1e-12f) ? (448.0f / g) : 0.0f;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    out_scale[0] = (g > 1e-12f) ? (g * (1.0f / 448.0f)) : 0.0f;
  }
  const int64_t valid8 = ((int64_t)M * N) >> 3;
  const int64_t tot8 = ((int64_t)M_pad * N) >> 3;
  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  uint2* d8 = reinterpret_cast<uint2*>(out_fp8);
  auto act_s = [&](float v) -> float {
    if (v <= 0.0f) return 0.0f;
    const float c = clamp_scale * tanhf(v * inv_clamp_scale);
    return __bfloat162float(__float2bfloat16(c * c)) * inv;
  };
  for (int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x; i < tot8; i += (int64_t)gridDim.x * 256) {
    if (i < valid8) {
      const uint4 raw = __ldg(x8 + i);
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(p2[0]);
      const float2 f1 = __bfloat1622float2(p2[1]);
      const float2 f2 = __bfloat1622float2(p2[2]);
      const float2 f3 = __bfloat1622float2(p2[3]);
      uint2 out;
      out.x = __nv_fp8x4_e4m3(make_float4(act_s(f0.x), act_s(f0.y), act_s(f1.x), act_s(f1.y))).__x;
      out.y = __nv_fp8x4_e4m3(make_float4(act_s(f2.x), act_s(f2.y), act_s(f3.x), act_s(f3.y))).__x;
      d8[i] = out;
    } else {
      d8[i] = make_uint2(0u, 0u);
    }
  }
}

}  // extern "C"

// Within 8 contiguous EXL3 tiles, rotate the cyclic bitstream so that lane i
// starts with the first 16-bit decoder window. A lane owns exactly 8*K bits.
// The remaining 16-K bits of its last window are the prefix of lane i+1.
// Each warp reads a complete supertile before publishing any word.
template<int K, bool Group>
__device__ __forceinline__ void q10_pack(uint32_t* data,int blocks) {
    constexpr int TW=8*K,tail=8*K-32;
    const int block=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
    if(block>=blocks)return;
    const int lane=threadIdx.x&31;
    uint32_t* base=data+uint64_t(block)*8*TW;
    uint32_t first[8],last[8]={};
    const int bit=(lane*8+1)*K-16+256*K;
    const int word=(bit>>5)%TW,shift=bit&31;
#pragma unroll
    for(int j=0;j<8;++j){
        uint32_t a=base[j*TW+word],b=base[j*TW+((word+1)%TW)];
        first[j]=__funnelshift_l(b,a,shift);
        if constexpr(K!=4){
            uint32_t c=base[j*TW+((word+2)%TW)];
            last[j]=__funnelshift_l(c,b,shift)>>(32-tail);
        }
    }
    __syncwarp();
#pragma unroll
    for(int j=0;j<8;++j){
        base[j*(Group?32:TW)+lane]=first[j];
        if constexpr(!Group && K==5)reinterpret_cast<uint8_t*>(base+j*TW+32)[lane]=uint8_t(last[j]);
        if constexpr(!Group && K==6)reinterpret_cast<uint16_t*>(base+j*TW+32)[lane]=uint16_t(last[j]);
    }
    if constexpr(Group && K>4) {
        constexpr int per=32/tail;
#pragma unroll
        for(int j=0;j<8/per;++j){
            uint32_t t=0;
#pragma unroll
            for(int i=0;i<per;++i)t|=last[j*per+i]<<(i*tail);
            base[256+j*32+lane]=t;
        }
    }
}

extern "C" __global__ void tf_ml5_q12_pack5(uint32_t* data,int blocks){
    q10_pack<5,true>(data,blocks);
}

namespace ml5_exl3 {
template <int K_BITS,int R>
__device__ __forceinline__ void exl3_linear_skw_body(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  constexpr int TW = tile_words<K_BITS>();
  constexpr int LW = lane_words<K_BITS>();
  constexpr int WK = 4;
  __shared__ __align__(16) float red[WK][8][128];

  const int nb = blockIdx.x, split = blockIdx.y;
  if (M < 17 || M > R*8 || nb * 128 >= N || split >= SK) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int k_tiles = K >> 4, n_tiles = N >> 4;
  const int64_t stride_k = (int64_t)n_tiles * TW;
  const int col0 = nb * 128;
  const int worker = split * WK + warp, workers = SK * WK;
  const int kt_begin = (worker * k_tiles) / workers;
  const int kt_end = ((worker + 1) * k_tiles) / workers;


  static_assert(R==3||R==4,"register tiles");
  const uint32_t* nb_base=trellis+(int64_t)(nb*8)*TW;
  const half* x[R];
#pragma unroll
  for(int m=0;m<R;m++) x[m]=xh+(int64_t)min(g+8*m,M-1)*K;
  float acc[8][R][4]={};
  if(kt_begin<kt_end){
    uint32_t cur[8*LW],nxt[8*LW];
    load_step_words<K_BITS>(nb_base+(int64_t)kt_begin*stride_k,lane,cur);
#pragma unroll 1
    for(int kt=kt_begin;kt<kt_end;++kt){
      if(kt+1<kt_end)load_step_words<K_BITS>(nb_base+(int64_t)(kt+1)*stride_k,lane,nxt);
      uint32_t act[R][2];
#pragma unroll
      for(int m=0;m<R;m++){
        act[m][0]=__ldg(reinterpret_cast<const uint32_t*>(x[m]+kt*16+2*t));
        act[m][1]=__ldg(reinterpret_cast<const uint32_t*>(x[m]+kt*16+2*t+8));
      }
#pragma unroll
      for(int j=0;j<8;j++){
        uint32_t b0[2],b1[2];
        decode_lane_from_raw<K_BITS>(cur,j,lane,b0,b1);
        const uint32_t w[4]={b0[0],b1[0],b0[1],b1[1]};
#pragma unroll
        for(int m=0;m<R;m++)mma16816_f16(acc[j][m],w,act[m]);
      }
      if(kt+1<kt_end){
#pragma unroll
        for(int q=0;q<8*LW;q++)cur[q]=nxt[q];
      }
    }
  }
#pragma unroll
  for(int m=0;m<R;m++){
    const int rlo=m*8;
    const int rn=min(8,M-rlo);
    __syncthreads();
#pragma unroll
    for(int j=0;j<8;j++){
#pragma unroll
      for(int h=0;h<2;h++){
        const int col=(j*16+h*8+g)^(t*8);
        red[warp][2*t][col]=acc[j][m][2*h];
        red[warp][2*t+1][col]=acc[j][m][2*h+1];
      }
    }
    __syncthreads();
    for (int r = warp; r < rn; r += WK) {
      float4 s = *reinterpret_cast<const float4*>(&red[0][r][(4*lane)^((r>>1)*8)]);
#pragma unroll
      for (int w = 1; w < WK; ++w) {
        const float4 q = *reinterpret_cast<const float4*>(&red[w][r][(4*lane)^((r>>1)*8)]);
        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
      }
      const int row = rlo + r;
      if (SK == 1) {
        float v[4] = { s.x, s.y, s.z, s.w };
        fwht128(v, lane);
        float sv[4];
        load4_f16(svh + col0 + 4 * lane, sv);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] *= HAD_SCALE * sv[q];
        store4_bf16(y + (int64_t)row * y_stride + col0 + 4 * lane, v);
      } else {
        *reinterpret_cast<float4*>(z + ((int64_t)split * M + row) * N + col0 + 4 * lane) = s;
      }
    }
  }

  if (SK > 1) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      last = atomicAdd(counters + nb, 1) + 1 == SK;
    }
    __syncthreads();
    if (last) {
      if (threadIdx.x == 0)
        asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(counters + nb) : "memory");
      for (int r = warp; r < M; r += WK) {
        const int64_t off = (int64_t)r * N + col0 + 4 * lane;
        float4 sum = ld_cg_f4(reinterpret_cast<const float4*>(z + off));
        for (int sp = 1; sp < SK; ++sp) {
          const float4 u = ld_cg_f4(reinterpret_cast<const float4*>(z + (int64_t)sp * M * N + off));
          sum.x += u.x; sum.y += u.y; sum.z += u.z; sum.w += u.w;
        }
        float v[4] = { sum.x, sum.y, sum.z, sum.w };
        fwht128(v, lane);
        float sv[4];
        load4_f16(svh + col0 + 4 * lane, sv);
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] *= HAD_SCALE * sv[q];
        store4_bf16(y + (int64_t)r * y_stride + col0 + 4 * lane, v);
      }
    }
  }
}


}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk24_k3(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<3,3>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk24_k4(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<4,3>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk24_k5(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<5,3>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk24_k6(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<6,3>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk24_k8(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<8,3>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}

extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk32_k3(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<3,4>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk32_k4(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<4,4>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk32_k5(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<5,4>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk32_k6(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<6,4>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
extern "C" __global__ void __launch_bounds__(128) tf_ml5_exl3_linear_sk32_k8(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ z,
    int* __restrict__ counters,
    int M, int N, int K, int y_stride, int SK) {
  ml5_exl3::exl3_linear_skw_body<8,4>(xh, trellis, svh, y, z, counters, M, N, K, y_stride, SK);
}
