// Modified for Q9 on 2026-12-20.
// Mistral 5 core CUDA kernels (Wide Residual, norms, Clamped ReLU^2, GDP) for sm_121.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

// OCP FP4 E2M1 lookup table (4-bit signed magnitude).
__device__ __forceinline__ float fp4_e2m1(uint32_t nib) {
  static constexpr float lut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return lut[nib & 0xFu];
}

// Fast BF16x2 unpack of packed MXFP4 byte (2 E2M1 nibbles) multiplied by E8M0 scale via 1 HMUL2 instruction.
__device__ __forceinline__ uint32_t ml5_fp4x2_scaled_bf16(uint8_t packed, __nv_bfloat162 sc2) {
  static constexpr uint16_t bf16_lut[16] = {
      0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0,
      0x8000, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0,
  };
  const uint32_t raw = (uint32_t)bf16_lut[packed & 0xFu] | ((uint32_t)bf16_lut[packed >> 4] << 16);
  const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&raw);
  const __nv_bfloat162 prod = __hmul2(v, sc2);
  return *reinterpret_cast<const uint32_t*>(&prod);
}

__device__ __forceinline__ __nv_bfloat162 ml5_e8m0_to_bf16x2(uint8_t s) {
  const uint16_t bits = (s == 0) ? 0x0000 : (uint16_t)((uint16_t)s << 7);
  const uint32_t pair = (uint32_t)bits | ((uint32_t)bits << 16);
  return *reinterpret_cast<const __nv_bfloat162*>(&pair);
}

// E8M0 unsigned 8-bit exponent to float32 power-of-two scale.
__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
  if (s == 0) return ldexpf(1.0f, -127);
  uint32_t bits = static_cast<uint32_t>(s) << 23;
  return __uint_as_float(bits);
}

}  // namespace

extern "C" {

// Indirect embed_init reading token_id from d_meta[0] into FP32 wide residual streams.
__global__ void tf_ml5_embed_init_indirect(
    const __nv_bfloat16* __restrict__ tok_emb,
    float* __restrict__ streams,
    const int32_t* __restrict__ d_meta,
    int num_res, int dim) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  const int token_id = d_meta[0];
  const float v = __bfloat162float(tok_emb[(int64_t)token_id * dim + c]);
  for (int r = 0; r < num_res; ++r) {
    streams[(int64_t)r * dim + c] = v;
  }
}

// Wide Residual read (FP32 streams) fused with RMSNorm (BF16 output) - vectorized float4, zero smem mix!
__global__ void tf_ml5_wide_read_rms_norm(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int rows, int num_res, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float red[256];
  __shared__ float factors[8];
  if (threadIdx.x < num_res) {
    factors[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit[threadIdx.x]));
  }
  __syncthreads();

  const int d4 = dim >> 2;
  const float4* base4 = reinterpret_cast<const float4*>(streams + (int64_t)row * num_res * dim);
  float4 loc[8];
  int cnt = 0;
  float sum_sq = 0.0f;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < num_res; ++r) {
      const float f = factors[r];
      const float4 s = __ldg(base4 + (int64_t)r * d4 + c4);
      a.x = fmaf(f, s.x, a.x);
      a.y = fmaf(f, s.y, a.y);
      a.z = fmaf(f, s.z, a.z);
      a.w = fmaf(f, s.w, a.w);
    }
    a.x = __bfloat162float(__float2bfloat16(a.x));
    a.y = __bfloat162float(__float2bfloat16(a.y));
    a.z = __bfloat162float(__float2bfloat16(a.z));
    a.w = __bfloat162float(__float2bfloat16(a.w));
    sum_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sum_sq))));
    if (cnt < 8) loc[cnt] = a;
    cnt++;
  }
  red[threadIdx.x] = sum_sq;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(red[0] / (float)dim + eps);
  const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
  uint2* dst4 = reinterpret_cast<uint2*>(out + (int64_t)row * dim);
  int idx = 0;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    const float4 a = loc[idx++];
    const uint2 nw = __ldg(nw4 + c4);
    const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw);
    const float2 w0 = __bfloat1622float2(nwp[0]);
    const float2 w1 = __bfloat1622float2(nwp[1]);
    uint2 out_v;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
    op[0] = __floats2bfloat162_rn(a.x * inv_rms * w0.x, a.y * inv_rms * w0.y);
    op[1] = __floats2bfloat162_rn(a.z * inv_rms * w1.x, a.w * inv_rms * w1.y);
    dst4[c4] = out_v;
  }
}

// Wide Residual in-place write on FP32 streams - vectorized float4, cached sigmoid factors!
__global__ void tf_ml5_wide_write(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int rows, int num_res, int dim, float max_forget) {
  __shared__ float sw[8];
  __shared__ float sr[8];
  if (threadIdx.x < num_res) {
    sw[threadIdx.x] = 2.0f * sigmoid_f32(__bfloat162float(write_logit[threadIdx.x]));
    sr[threadIdx.x] = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[threadIdx.x]));
  }
  __syncthreads();

  const int d4 = dim >> 2;
  const int64_t gidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total4 = (int64_t)rows * d4;
  if (gidx >= total4) return;
  const int row = (int)(gidx / d4);
  const int c4 = (int)(gidx - (int64_t)row * d4);

  const uint2 uv = __ldg(reinterpret_cast<const uint2*>(update) + gidx);
  const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
  const float2 u0 = __bfloat1622float2(up[0]);
  const float2 u1 = __bfloat1622float2(up[1]);

  float4* base4 = reinterpret_cast<float4*>(streams + (int64_t)row * num_res * dim) + c4;
  for (int r = 0; r < num_res; ++r) {
    const float w = sw[r];
    const float ret = sr[r];
    float4 s = base4[(int64_t)r * d4];
    s.x = fmaf(s.x, ret, u0.x * w);
    s.y = fmaf(s.y, ret, u0.y * w);
    s.z = fmaf(s.z, ret, u1.x * w);
    s.w = fmaf(s.w, ret, u1.y * w);
    base4[(int64_t)r * d4] = s;
  }
}

// Fused Wide Residual dual-read (shortcut + attn) + RMSNorm: reads FP32 streams ONCE instead of twice!
__global__ void tf_ml5_wide_read_dual_rms_norm(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit0,
    const __nv_bfloat16* __restrict__ norm_w0,
    __nv_bfloat16* __restrict__ out0,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    int rows, int num_res, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float red0[256];
  __shared__ float red1[256];
  __shared__ float f0[8], f1[8];
  if (threadIdx.x < num_res) {
    f0[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit0[threadIdx.x]));
    f1[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit1[threadIdx.x]));
  }
  __syncthreads();

  const int d4 = dim >> 2;
  const float4* base4 = reinterpret_cast<const float4*>(streams + (int64_t)row * num_res * dim);
  float4 loc0[8], loc1[8];
  int cnt = 0;
  float sq0 = 0.0f, sq1 = 0.0f;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < num_res; ++r) {
      const float4 s = __ldg(base4 + (int64_t)r * d4 + c4);
      const float k0 = f0[r], k1 = f1[r];
      a0.x = fmaf(k0, s.x, a0.x); a0.y = fmaf(k0, s.y, a0.y); a0.z = fmaf(k0, s.z, a0.z); a0.w = fmaf(k0, s.w, a0.w);
      a1.x = fmaf(k1, s.x, a1.x); a1.y = fmaf(k1, s.y, a1.y); a1.z = fmaf(k1, s.z, a1.z); a1.w = fmaf(k1, s.w, a1.w);
    }
    a0.x = __bfloat162float(__float2bfloat16(a0.x)); a0.y = __bfloat162float(__float2bfloat16(a0.y));
    a0.z = __bfloat162float(__float2bfloat16(a0.z)); a0.w = __bfloat162float(__float2bfloat16(a0.w));
    a1.x = __bfloat162float(__float2bfloat16(a1.x)); a1.y = __bfloat162float(__float2bfloat16(a1.y));
    a1.z = __bfloat162float(__float2bfloat16(a1.z)); a1.w = __bfloat162float(__float2bfloat16(a1.w));
    sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
    sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
    if (cnt < 8) { loc0[cnt] = a0; loc1[cnt] = a1; }
    cnt++;
  }
  red0[threadIdx.x] = sq0;
  red1[threadIdx.x] = sq1;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      red0[threadIdx.x] += red0[threadIdx.x + stride];
      red1[threadIdx.x] += red1[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv0 = rsqrtf(red0[0] / (float)dim + eps);
  const float inv1 = rsqrtf(red1[0] / (float)dim + eps);
  const uint2* nw0_4 = reinterpret_cast<const uint2*>(norm_w0);
  const uint2* nw1_4 = reinterpret_cast<const uint2*>(norm_w1);
  uint2* dst0_4 = reinterpret_cast<uint2*>(out0 + (int64_t)row * dim);
  uint2* dst1_4 = reinterpret_cast<uint2*>(out1 + (int64_t)row * dim);
  int idx = 0;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    const float4 a0 = loc0[idx];
    const float4 a1 = loc1[idx++];
    const uint2 n0 = __ldg(nw0_4 + c4), n1 = __ldg(nw1_4 + c4);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&n0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&n1);
    const float2 w0a = __bfloat1622float2(p0[0]), w0b = __bfloat1622float2(p0[1]);
    const float2 w1a = __bfloat1622float2(p1[0]), w1b = __bfloat1622float2(p1[1]);
    uint2 ov0, ov1;
    __nv_bfloat162* op0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
    __nv_bfloat162* op1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
    op0[0] = __floats2bfloat162_rn(a0.x * inv0 * w0a.x, a0.y * inv0 * w0a.y);
    op0[1] = __floats2bfloat162_rn(a0.z * inv0 * w0b.x, a0.w * inv0 * w0b.y);
    op1[0] = __floats2bfloat162_rn(a1.x * inv1 * w1a.x, a1.y * inv1 * w1a.y);
    op1[1] = __floats2bfloat162_rn(a1.z * inv1 * w1b.x, a1.w * inv1 * w1b.y);
    dst0_4[c4] = ov0;
    dst1_4[c4] = ov1;
  }
}

// Flash prefill only. Write the previous FFN and feed both reads of the next mixer.
__global__ void tf_ml5_wide_write_dual_rms_norm(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit0,
    const __nv_bfloat16* __restrict__ norm_w0,
    __nv_bfloat16* __restrict__ out0,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    int rows, float max_forget, float eps) {
  constexpr int num_res = 3, dim = 5632;
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float red0[256];
  __shared__ float red1[256];
  __shared__ float f0[8], f1[8];
  __shared__ float sw[3], sr[3];
  if (threadIdx.x < num_res) {
    sw[threadIdx.x] = 2.0f * sigmoid_f32(__bfloat162float(write_logit[threadIdx.x]));
    sr[threadIdx.x] = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[threadIdx.x]));
    f0[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit0[threadIdx.x]));
    f1[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit1[threadIdx.x]));
  }
  __syncthreads();

  const int d4 = dim >> 2;
  float4* base4 = reinterpret_cast<float4*>(streams + (int64_t)row * num_res * dim);
  const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)row * dim);
  float4 loc0[6], loc1[6];
  int cnt = 0;
  float sq0 = 0.0f, sq1 = 0.0f;
#pragma unroll
  for (int c4 = threadIdx.x; c4 < d4; c4 += 256) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint2 uv = __ldg(up4 + c4);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    const float2 u0 = __bfloat1622float2(up[0]), u1 = __bfloat1622float2(up[1]);
#pragma unroll
    for (int r = 0; r < num_res; ++r) {
      float4 s = base4[r * d4 + c4];
      const float w = sw[r], ret = sr[r];
      s.x = fmaf(s.x, ret, u0.x * w);
      s.y = fmaf(s.y, ret, u0.y * w);
      s.z = fmaf(s.z, ret, u1.x * w);
      s.w = fmaf(s.w, ret, u1.y * w);
      base4[r * d4 + c4] = s;
      const float k0 = f0[r], k1 = f1[r];
      a0.x = fmaf(k0, s.x, a0.x); a0.y = fmaf(k0, s.y, a0.y); a0.z = fmaf(k0, s.z, a0.z); a0.w = fmaf(k0, s.w, a0.w);
      a1.x = fmaf(k1, s.x, a1.x); a1.y = fmaf(k1, s.y, a1.y); a1.z = fmaf(k1, s.z, a1.z); a1.w = fmaf(k1, s.w, a1.w);
    }
    a0.x = __bfloat162float(__float2bfloat16(a0.x)); a0.y = __bfloat162float(__float2bfloat16(a0.y));
    a0.z = __bfloat162float(__float2bfloat16(a0.z)); a0.w = __bfloat162float(__float2bfloat16(a0.w));
    a1.x = __bfloat162float(__float2bfloat16(a1.x)); a1.y = __bfloat162float(__float2bfloat16(a1.y));
    a1.z = __bfloat162float(__float2bfloat16(a1.z)); a1.w = __bfloat162float(__float2bfloat16(a1.w));
    sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
    sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
    loc0[cnt] = a0; loc1[cnt] = a1;
    cnt++;
  }
  red0[threadIdx.x] = sq0;
  red1[threadIdx.x] = sq1;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      red0[threadIdx.x] += red0[threadIdx.x + stride];
      red1[threadIdx.x] += red1[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv0 = rsqrtf(red0[0] / (float)dim + eps);
  const float inv1 = rsqrtf(red1[0] / (float)dim + eps);
  const uint2* nw0_4 = reinterpret_cast<const uint2*>(norm_w0);
  const uint2* nw1_4 = reinterpret_cast<const uint2*>(norm_w1);
  uint2* dst0_4 = reinterpret_cast<uint2*>(out0 + (int64_t)row * dim);
  uint2* dst1_4 = reinterpret_cast<uint2*>(out1 + (int64_t)row * dim);
  int idx = 0;
#pragma unroll
  for (int c4 = threadIdx.x; c4 < d4; c4 += 256) {
    const float4 a0 = loc0[idx];
    const float4 a1 = loc1[idx++];
    const uint2 n0 = __ldg(nw0_4 + c4), n1 = __ldg(nw1_4 + c4);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&n0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&n1);
    const float2 w0a = __bfloat1622float2(p0[0]), w0b = __bfloat1622float2(p0[1]);
    const float2 w1a = __bfloat1622float2(p1[0]), w1b = __bfloat1622float2(p1[1]);
    uint2 ov0, ov1;
    __nv_bfloat162* op0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
    __nv_bfloat162* op1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
    op0[0] = __floats2bfloat162_rn(a0.x * inv0 * w0a.x, a0.y * inv0 * w0a.y);
    op0[1] = __floats2bfloat162_rn(a0.z * inv0 * w0b.x, a0.w * inv0 * w0b.y);
    op1[0] = __floats2bfloat162_rn(a1.x * inv1 * w1a.x, a1.y * inv1 * w1a.y);
    op1[1] = __floats2bfloat162_rn(a1.z * inv1 * w1b.x, a1.w * inv1 * w1b.y);
    dst0_4[c4] = ov0;
    dst1_4[c4] = ov1;
  }
}

__global__ void tf_ml5_wide_moe_dual_rms_norm(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit0,
    const __nv_bfloat16* __restrict__ norm_w0,
    __nv_bfloat16* __restrict__ out0,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    int rows, float max_forget, float eps) {
  constexpr int num_res = 3, dim = 5632;
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float red0[256];
  __shared__ float red1[256];
  __shared__ float f0[8], f1[8];
  __shared__ float sw[3], sr[3];
  if (threadIdx.x < num_res) {
    sw[threadIdx.x] = 2.0f * sigmoid_f32(__bfloat162float(write_logit[threadIdx.x]));
    sr[threadIdx.x] = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[threadIdx.x]));
    f0[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit0[threadIdx.x]));
    f1[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit1[threadIdx.x]));
  }
  __syncthreads();

  const int d4 = dim >> 2;
  float4* base4 = reinterpret_cast<float4*>(streams + (int64_t)row * num_res * dim);
  const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)row * dim);
  float4 loc0[6], loc1[6];
  int cnt = 0;
  float sq0 = 0.0f, sq1 = 0.0f;
#pragma unroll
  for (int c4 = threadIdx.x; c4 < d4; c4 += 256) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint2 uv = __ldg(up4 + c4);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    // Match add_bf16's FP32 sum followed by one BF16 rounding.
    const uint2 rv = __ldg(reinterpret_cast<const uint2*>(routed + (int64_t)row * dim) + c4);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const float2 x0 = __bfloat1622float2(up[0]), x1 = __bfloat1622float2(up[1]);
    const float2 y0 = __bfloat1622float2(rp[0]), y1 = __bfloat1622float2(rp[1]);
    const float2 u0 = __bfloat1622float2(__floats2bfloat162_rn(x0.x + y0.x, x0.y + y0.y));
    const float2 u1 = __bfloat1622float2(__floats2bfloat162_rn(x1.x + y1.x, x1.y + y1.y));
#pragma unroll
    for (int r = 0; r < num_res; ++r) {
      float4 s = base4[r * d4 + c4];
      const float w = sw[r], ret = sr[r];
      s.x = fmaf(s.x, ret, u0.x * w);
      s.y = fmaf(s.y, ret, u0.y * w);
      s.z = fmaf(s.z, ret, u1.x * w);
      s.w = fmaf(s.w, ret, u1.y * w);
      base4[r * d4 + c4] = s;
      const float k0 = f0[r], k1 = f1[r];
      a0.x = fmaf(k0, s.x, a0.x); a0.y = fmaf(k0, s.y, a0.y); a0.z = fmaf(k0, s.z, a0.z); a0.w = fmaf(k0, s.w, a0.w);
      a1.x = fmaf(k1, s.x, a1.x); a1.y = fmaf(k1, s.y, a1.y); a1.z = fmaf(k1, s.z, a1.z); a1.w = fmaf(k1, s.w, a1.w);
    }
    a0.x = __bfloat162float(__float2bfloat16(a0.x)); a0.y = __bfloat162float(__float2bfloat16(a0.y));
    a0.z = __bfloat162float(__float2bfloat16(a0.z)); a0.w = __bfloat162float(__float2bfloat16(a0.w));
    a1.x = __bfloat162float(__float2bfloat16(a1.x)); a1.y = __bfloat162float(__float2bfloat16(a1.y));
    a1.z = __bfloat162float(__float2bfloat16(a1.z)); a1.w = __bfloat162float(__float2bfloat16(a1.w));
    sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
    sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
    loc0[cnt] = a0; loc1[cnt] = a1;
    cnt++;
  }
  red0[threadIdx.x] = sq0;
  red1[threadIdx.x] = sq1;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      red0[threadIdx.x] += red0[threadIdx.x + stride];
      red1[threadIdx.x] += red1[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv0 = rsqrtf(red0[0] / (float)dim + eps);
  const float inv1 = rsqrtf(red1[0] / (float)dim + eps);
  const uint2* nw0_4 = reinterpret_cast<const uint2*>(norm_w0);
  const uint2* nw1_4 = reinterpret_cast<const uint2*>(norm_w1);
  uint2* dst0_4 = reinterpret_cast<uint2*>(out0 + (int64_t)row * dim);
  uint2* dst1_4 = reinterpret_cast<uint2*>(out1 + (int64_t)row * dim);
  int idx = 0;
#pragma unroll
  for (int c4 = threadIdx.x; c4 < d4; c4 += 256) {
    const float4 a0 = loc0[idx];
    const float4 a1 = loc1[idx++];
    const uint2 n0 = __ldg(nw0_4 + c4), n1 = __ldg(nw1_4 + c4);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&n0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&n1);
    const float2 w0a = __bfloat1622float2(p0[0]), w0b = __bfloat1622float2(p0[1]);
    const float2 w1a = __bfloat1622float2(p1[0]), w1b = __bfloat1622float2(p1[1]);
    uint2 ov0, ov1;
    __nv_bfloat162* op0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
    __nv_bfloat162* op1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
    op0[0] = __floats2bfloat162_rn(a0.x * inv0 * w0a.x, a0.y * inv0 * w0a.y);
    op0[1] = __floats2bfloat162_rn(a0.z * inv0 * w0b.x, a0.w * inv0 * w0b.y);
    op1[0] = __floats2bfloat162_rn(a1.x * inv1 * w1a.x, a1.y * inv1 * w1a.y);
    op1[1] = __floats2bfloat162_rn(a1.z * inv1 * w1b.x, a1.w * inv1 * w1b.y);
    dst0_4[c4] = ov0;
    dst1_4[c4] = ov1;
  }
}

// Fused Wide Residual write + immediate next sub-layer read & RMSNorm in ONE pass over streams!
__global__ void tf_ml5_wide_write_read_rms_norm(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int rows, int num_res, int dim, float max_forget, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float red[256];
  __shared__ float sw[8], sr[8], sf[8];
  if (threadIdx.x < num_res) {
    sw[threadIdx.x] = 2.0f * sigmoid_f32(__bfloat162float(write_logit[threadIdx.x]));
    sr[threadIdx.x] = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[threadIdx.x]));
    sf[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit[threadIdx.x]));
  }
  __syncthreads();

  const int d4 = dim >> 2;
  float4* base4 = reinterpret_cast<float4*>(streams + (int64_t)row * num_res * dim);
  const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)row * dim);
  float4 loc[8];
  int cnt = 0;
  float sum_sq = 0.0f;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    const uint2 uv = __ldg(up4 + c4);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    const float2 u0 = __bfloat1622float2(up[0]), u1 = __bfloat1622float2(up[1]);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < num_res; ++r) {
      float4 s = base4[(int64_t)r * d4 + c4];
      const float w = sw[r], ret = sr[r], f = sf[r];
      s.x = fmaf(s.x, ret, u0.x * w);
      s.y = fmaf(s.y, ret, u0.y * w);
      s.z = fmaf(s.z, ret, u1.x * w);
      s.w = fmaf(s.w, ret, u1.y * w);
      base4[(int64_t)r * d4 + c4] = s;
      a.x = fmaf(f, s.x, a.x); a.y = fmaf(f, s.y, a.y); a.z = fmaf(f, s.z, a.z); a.w = fmaf(f, s.w, a.w);
    }
    a.x = __bfloat162float(__float2bfloat16(a.x)); a.y = __bfloat162float(__float2bfloat16(a.y));
    a.z = __bfloat162float(__float2bfloat16(a.z)); a.w = __bfloat162float(__float2bfloat16(a.w));
    sum_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sum_sq))));
    if (cnt < 8) loc[cnt] = a;
    cnt++;
  }
  red[threadIdx.x] = sum_sq;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(red[0] / (float)dim + eps);
  const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
  uint2* dst4 = reinterpret_cast<uint2*>(out + (int64_t)row * dim);
  int idx = 0;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    const float4 a = loc[idx++];
    const uint2 nw = __ldg(nw4 + c4);
    const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw);
    const float2 w0 = __bfloat1622float2(nwp[0]), w1 = __bfloat1622float2(nwp[1]);
    uint2 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(a.x * inv_rms * w0.x, a.y * inv_rms * w0.y);
    op[1] = __floats2bfloat162_rn(a.z * inv_rms * w1.x, a.w * inv_rms * w1.y);
    dst4[c4] = ov;
  }
}

// ============================================================================
// BF16 Wide Residual Streams (prefill-only B >= 256, 2x less DRAM traffic!)
// ============================================================================
__device__ __forceinline__ float4 load_bf16_4(const uint2* p) {
  const uint2 raw = __ldg(p);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(bp[0]);
  const float2 f1 = __bfloat1622float2(bp[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void store_bf16_4(uint2* p, float4 v) {
  uint2 raw;
  __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&raw);
  bp[0] = __floats2bfloat162_rn(v.x, v.y);
  bp[1] = __floats2bfloat162_rn(v.z, v.w);
  *p = raw;
}

__device__ __forceinline__ uint32_t bf16x2_absmax_u16(__nv_bfloat162 v) {
  const uint32_t r = *reinterpret_cast<const uint32_t*>(&v);
  return max(r & 0x7fffu, (r >> 16) & 0x7fffu);
}

__device__ __forceinline__ uint32_t bf16x4_absmax_u16(uint2 raw) {
  const uint32_t a0 = raw.x & 0x7fffu;
  const uint32_t a1 = (raw.x >> 16) & 0x7fffu;
  const uint32_t a2 = raw.y & 0x7fffu;
  const uint32_t a3 = (raw.y >> 16) & 0x7fffu;
  return max(max(a0, a1), max(a2, a3));
}

__device__ __forceinline__ void store_bf16_4_amax(uint2* p, float4 v, uint32_t& amax_u16) {
  uint2 raw;
  __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&raw);
  bp[0] = __floats2bfloat162_rn(v.x, v.y);
  bp[1] = __floats2bfloat162_rn(v.z, v.w);
  *p = raw;
  amax_u16 = max(amax_u16, bf16x4_absmax_u16(raw));
}

__device__ __forceinline__ void block_update_amax_u16(uint32_t local_u16, uint32_t* d_amax) {
  if (!d_amax) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  uint32_t wmax = __reduce_max_sync(0xffffffffu, local_u16);
  __shared__ uint32_t s_am[32];
  if (lane == 0) s_am[warp] = wmax;
  __syncthreads();
  if (warp == 0) {
    uint32_t bmax = (lane < nwarps) ? s_am[lane] : 0u;
    bmax = __reduce_max_sync(0xffffffffu, bmax);
    if (lane == 0 && bmax != 0u) atomicMax(d_amax, bmax << 16);
  }
}

__device__ __forceinline__ void block_update_amax_u16_dual(
    uint32_t local_u16_0, uint32_t* d_amax0,
    uint32_t local_u16_1, uint32_t* d_amax1) {
  if (!d_amax0 && !d_amax1) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  __shared__ uint32_t s_am0[32];
  __shared__ uint32_t s_am1[32];
  if (d_amax0) {
    uint32_t w0 = __reduce_max_sync(0xffffffffu, local_u16_0);
    if (lane == 0) s_am0[warp] = w0;
  }
  if (d_amax1) {
    uint32_t w1 = __reduce_max_sync(0xffffffffu, local_u16_1);
    if (lane == 0) s_am1[warp] = w1;
  }
  __syncthreads();
  if (warp == 0) {
    if (d_amax0) {
      uint32_t b0 = (lane < nwarps) ? s_am0[lane] : 0u;
      b0 = __reduce_max_sync(0xffffffffu, b0);
      if (lane == 0 && b0 != 0u) atomicMax(d_amax0, b0 << 16);
    }
    if (d_amax1) {
      uint32_t b1 = (lane < nwarps) ? s_am1[lane] : 0u;
      b1 = __reduce_max_sync(0xffffffffu, b1);
      if (lane == 0 && b1 != 0u) atomicMax(d_amax1, b1 << 16);
    }
  }
}

__global__ void tf_ml5_streams_from_bf16_bf16(
    const __nv_bfloat16* __restrict__ in_bf16,
    __nv_bfloat16* __restrict__ streams,
    int B, int num_res, int dim) {
  const int b = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || c >= dim) return;
  const __nv_bfloat16 v = in_bf16[(int64_t)b * dim + c];
  __nv_bfloat16* dst = streams + (int64_t)b * num_res * dim + c;
  for (int r = 0; r < num_res; ++r) dst[(int64_t)r * dim] = v;
}

__global__ void tf_ml5_wide_read_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int rows, int num_res, int dim, float eps,
    uint32_t* __restrict__ d_amax) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float wsm[8], factors[8];
  if (threadIdx.x < num_res) factors[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit[threadIdx.x]));
  __syncthreads();
  const int d4 = dim >> 2;
  const uint2* base4 = reinterpret_cast<const uint2*>(streams + (int64_t)row * num_res * dim);
  float4 loc[8];
  int cnt = 0;
  float sum_sq = 0.0f;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < num_res; ++r) {
      const float f = factors[r];
      const float4 s = load_bf16_4(base4 + (int64_t)r * d4 + c4);
      a.x = fmaf(f, s.x, a.x); a.y = fmaf(f, s.y, a.y); a.z = fmaf(f, s.z, a.z); a.w = fmaf(f, s.w, a.w);
    }
    a.x = __bfloat162float(__float2bfloat16(a.x)); a.y = __bfloat162float(__float2bfloat16(a.y));
    a.z = __bfloat162float(__float2bfloat16(a.z)); a.w = __bfloat162float(__float2bfloat16(a.w));
    sum_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sum_sq))));
    if (cnt < 8) loc[cnt] = a;
    cnt++;
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane == 0) wsm[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? wsm[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) wsm[0] = rsqrtf(tot / (float)dim + eps);
  }
  __syncthreads();
  const float inv_rms = wsm[0];
  const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
  uint2* dst4 = reinterpret_cast<uint2*>(out + (int64_t)row * dim);
  int idx = 0;
  uint32_t amax_u16 = 0u;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    const float4 a = loc[idx++];
    const float4 w = load_bf16_4(nw4 + c4);
    store_bf16_4_amax(dst4 + c4, make_float4(a.x * inv_rms * w.x, a.y * inv_rms * w.y, a.z * inv_rms * w.z, a.w * inv_rms * w.w), amax_u16);
  }
  block_update_amax_u16(amax_u16, d_amax);
}

__global__ void tf_ml5_wide_write_bf16(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int rows, int num_res, int dim, float max_forget) {
  __shared__ float sw[8], sr[8];
  if (threadIdx.x < num_res) {
    sw[threadIdx.x] = 2.0f * sigmoid_f32(__bfloat162float(write_logit[threadIdx.x]));
    sr[threadIdx.x] = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[threadIdx.x]));
  }
  __syncthreads();
  const int d4 = dim >> 2;
  const int64_t gidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gidx >= (int64_t)rows * d4) return;
  const int row = (int)(gidx / d4);
  const int c4 = (int)(gidx - (int64_t)row * d4);
  const float4 u = load_bf16_4(reinterpret_cast<const uint2*>(update) + gidx);
  uint2* base4 = reinterpret_cast<uint2*>(streams + (int64_t)row * num_res * dim) + c4;
  for (int r = 0; r < num_res; ++r) {
    const float w = sw[r], ret = sr[r];
    float4 s = load_bf16_4(base4 + (int64_t)r * d4);
    s.x = fmaf(s.x, ret, u.x * w); s.y = fmaf(s.y, ret, u.y * w);
    s.z = fmaf(s.z, ret, u.z * w); s.w = fmaf(s.w, ret, u.w * w);
    store_bf16_4(base4 + (int64_t)r * d4, s);
  }
}

__global__ void tf_ml5_wide_read_dual_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit0,
    const __nv_bfloat16* __restrict__ norm_w0,
    __nv_bfloat16* __restrict__ out0,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    int rows, int num_res, int dim, float eps,
    uint32_t* __restrict__ d_amax0,
    uint32_t* __restrict__ d_amax1) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float f0[8], f1[8];
  if (threadIdx.x < num_res) {
    f0[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit0[threadIdx.x]));
    f1[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit1[threadIdx.x]));
  }
  __syncthreads();
  const int d4 = dim >> 2;
  const uint2* base4 = reinterpret_cast<const uint2*>(streams + (int64_t)row * num_res * dim);
  float4 loc0[8], loc1[8];
  int cnt = 0;
  float sq0 = 0.0f, sq1 = 0.0f;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < num_res; ++r) {
      const float4 s = load_bf16_4(base4 + (int64_t)r * d4 + c4);
      const float k0 = f0[r], k1 = f1[r];
      a0.x = fmaf(k0, s.x, a0.x); a0.y = fmaf(k0, s.y, a0.y); a0.z = fmaf(k0, s.z, a0.z); a0.w = fmaf(k0, s.w, a0.w);
      a1.x = fmaf(k1, s.x, a1.x); a1.y = fmaf(k1, s.y, a1.y); a1.z = fmaf(k1, s.z, a1.z); a1.w = fmaf(k1, s.w, a1.w);
    }
    a0.x = __bfloat162float(__float2bfloat16(a0.x)); a0.y = __bfloat162float(__float2bfloat16(a0.y));
    a0.z = __bfloat162float(__float2bfloat16(a0.z)); a0.w = __bfloat162float(__float2bfloat16(a0.w));
    a1.x = __bfloat162float(__float2bfloat16(a1.x)); a1.y = __bfloat162float(__float2bfloat16(a1.y));
    a1.z = __bfloat162float(__float2bfloat16(a1.z)); a1.w = __bfloat162float(__float2bfloat16(a1.w));
    sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
    sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
    if (cnt < 8) { loc0[cnt] = a0; loc1[cnt] = a1; }
    cnt++;
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ float wsm0[8], wsm1[8];
  sq0 = warp_reduce_sum(sq0);
  sq1 = warp_reduce_sum(sq1);
  if (lane == 0) { wsm0[warp] = sq0; wsm1[warp] = sq1; }
  __syncthreads();
  if (warp == 0) {
    float t0 = (lane < 8) ? wsm0[lane] : 0.0f;
    float t1 = (lane < 8) ? wsm1[lane] : 0.0f;
    t0 = warp_reduce_sum(t0);
    t1 = warp_reduce_sum(t1);
    if (lane == 0) { wsm0[0] = rsqrtf(t0 / (float)dim + eps); wsm1[0] = rsqrtf(t1 / (float)dim + eps); }
  }
  __syncthreads();
  const float inv0 = wsm0[0], inv1 = wsm1[0];
  const uint2* nw0_4 = reinterpret_cast<const uint2*>(norm_w0);
  const uint2* nw1_4 = reinterpret_cast<const uint2*>(norm_w1);
  uint2* dst0_4 = reinterpret_cast<uint2*>(out0 + (int64_t)row * dim);
  uint2* dst1_4 = reinterpret_cast<uint2*>(out1 + (int64_t)row * dim);
  int idx = 0;
  uint32_t am0 = 0u, am1 = 0u;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    const float4 a0 = loc0[idx], a1 = loc1[idx++];
    const float4 w0 = load_bf16_4(nw0_4 + c4), w1 = load_bf16_4(nw1_4 + c4);
    store_bf16_4_amax(dst0_4 + c4, make_float4(a0.x * inv0 * w0.x, a0.y * inv0 * w0.y, a0.z * inv0 * w0.z, a0.w * inv0 * w0.w), am0);
    store_bf16_4_amax(dst1_4 + c4, make_float4(a1.x * inv1 * w1.x, a1.y * inv1 * w1.y, a1.z * inv1 * w1.z, a1.w * inv1 * w1.w), am1);
  }
  block_update_amax_u16_dual(am0, d_amax0, am1, d_amax1);
}

__global__ void tf_ml5_wide_write_read_rms_norm_bf16(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int rows, int num_res, int dim, float max_forget, float eps,
    uint32_t* __restrict__ d_amax) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float sw[8], sr[8], sf[8];
  if (threadIdx.x < num_res) {
    sw[threadIdx.x] = 2.0f * sigmoid_f32(__bfloat162float(write_logit[threadIdx.x]));
    sr[threadIdx.x] = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[threadIdx.x]));
    sf[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit[threadIdx.x]));
  }
  __syncthreads();
  const int d4 = dim >> 2;
  uint2* base4 = reinterpret_cast<uint2*>(streams + (int64_t)row * num_res * dim);
  const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)row * dim);
  float4 loc[8];
  int cnt = 0;
  float sum_sq = 0.0f;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    const float4 u = load_bf16_4(up4 + c4);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < num_res; ++r) {
      float4 s = load_bf16_4(base4 + (int64_t)r * d4 + c4);
      const float w = sw[r], ret = sr[r], f = sf[r];
      s.x = fmaf(s.x, ret, u.x * w); s.y = fmaf(s.y, ret, u.y * w);
      s.z = fmaf(s.z, ret, u.z * w); s.w = fmaf(s.w, ret, u.w * w);
      store_bf16_4(base4 + (int64_t)r * d4 + c4, s);
      a.x = fmaf(f, s.x, a.x); a.y = fmaf(f, s.y, a.y); a.z = fmaf(f, s.z, a.z); a.w = fmaf(f, s.w, a.w);
    }
    a.x = __bfloat162float(__float2bfloat16(a.x)); a.y = __bfloat162float(__float2bfloat16(a.y));
    a.z = __bfloat162float(__float2bfloat16(a.z)); a.w = __bfloat162float(__float2bfloat16(a.w));
    sum_sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sum_sq))));
    if (cnt < 8) loc[cnt] = a;
    cnt++;
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ float wsm[8];
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane == 0) wsm[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? wsm[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) wsm[0] = rsqrtf(tot / (float)dim + eps);
  }
  __syncthreads();
  const float inv_rms = wsm[0];
  const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
  uint2* dst4 = reinterpret_cast<uint2*>(out + (int64_t)row * dim);
  int idx = 0;
  uint32_t amax_u16 = 0u;
  for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
    const float4 a = loc[idx++];
    const float4 w = load_bf16_4(nw4 + c4);
    store_bf16_4_amax(dst4 + c4, make_float4(a.x * inv_rms * w.x, a.y * inv_rms * w.y, a.z * inv_rms * w.z, a.w * inv_rms * w.w), amax_u16);
  }
  block_update_amax_u16(amax_u16, d_amax);
}

__global__ void tf_ml5_wide_write_dual_rms_norm_bf16(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit0,
    const __nv_bfloat16* __restrict__ norm_w0,
    __nv_bfloat16* __restrict__ out0,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    int rows, float max_forget, float eps,
    uint32_t* __restrict__ d_amax0,
    uint32_t* __restrict__ d_amax1) {
  constexpr int num_res = 3, dim = 5632;
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float f0[8], f1[8], sw[3], sr[3];
  if (threadIdx.x < num_res) {
    sw[threadIdx.x] = 2.0f * sigmoid_f32(__bfloat162float(write_logit[threadIdx.x]));
    sr[threadIdx.x] = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[threadIdx.x]));
    f0[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit0[threadIdx.x]));
    f1[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit1[threadIdx.x]));
  }
  __syncthreads();
  const int d4 = dim >> 2;
  uint2* base4 = reinterpret_cast<uint2*>(streams + (int64_t)row * num_res * dim);
  const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)row * dim);
  float4 loc0[6], loc1[6];
  int cnt = 0;
  float sq0 = 0.0f, sq1 = 0.0f;
#pragma unroll
  for (int c4 = threadIdx.x; c4 < d4; c4 += 256) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 u = load_bf16_4(up4 + c4);
#pragma unroll
    for (int r = 0; r < num_res; ++r) {
      float4 s = load_bf16_4(base4 + r * d4 + c4);
      const float w = sw[r], ret = sr[r];
      s.x = fmaf(s.x, ret, u.x * w); s.y = fmaf(s.y, ret, u.y * w);
      s.z = fmaf(s.z, ret, u.z * w); s.w = fmaf(s.w, ret, u.w * w);
      store_bf16_4(base4 + r * d4 + c4, s);
      const float k0 = f0[r], k1 = f1[r];
      a0.x = fmaf(k0, s.x, a0.x); a0.y = fmaf(k0, s.y, a0.y); a0.z = fmaf(k0, s.z, a0.z); a0.w = fmaf(k0, s.w, a0.w);
      a1.x = fmaf(k1, s.x, a1.x); a1.y = fmaf(k1, s.y, a1.y); a1.z = fmaf(k1, s.z, a1.z); a1.w = fmaf(k1, s.w, a1.w);
    }
    a0.x = __bfloat162float(__float2bfloat16(a0.x)); a0.y = __bfloat162float(__float2bfloat16(a0.y));
    a0.z = __bfloat162float(__float2bfloat16(a0.z)); a0.w = __bfloat162float(__float2bfloat16(a0.w));
    a1.x = __bfloat162float(__float2bfloat16(a1.x)); a1.y = __bfloat162float(__float2bfloat16(a1.y));
    a1.z = __bfloat162float(__float2bfloat16(a1.z)); a1.w = __bfloat162float(__float2bfloat16(a1.w));
    sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
    sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
    loc0[cnt] = a0; loc1[cnt] = a1;
    cnt++;
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ float wsm0[8], wsm1[8];
  sq0 = warp_reduce_sum(sq0);
  sq1 = warp_reduce_sum(sq1);
  if (lane == 0) { wsm0[warp] = sq0; wsm1[warp] = sq1; }
  __syncthreads();
  if (warp == 0) {
    float t0 = (lane < 8) ? wsm0[lane] : 0.0f;
    float t1 = (lane < 8) ? wsm1[lane] : 0.0f;
    t0 = warp_reduce_sum(t0);
    t1 = warp_reduce_sum(t1);
    if (lane == 0) { wsm0[0] = rsqrtf(t0 / (float)dim + eps); wsm1[0] = rsqrtf(t1 / (float)dim + eps); }
  }
  __syncthreads();
  const float inv0 = wsm0[0], inv1 = wsm1[0];
  const uint2* nw0_4 = reinterpret_cast<const uint2*>(norm_w0);
  const uint2* nw1_4 = reinterpret_cast<const uint2*>(norm_w1);
  uint2* dst0_4 = reinterpret_cast<uint2*>(out0 + (int64_t)row * dim);
  uint2* dst1_4 = reinterpret_cast<uint2*>(out1 + (int64_t)row * dim);
  int idx = 0;
  uint32_t am0 = 0u, am1 = 0u;
#pragma unroll
  for (int c4 = threadIdx.x; c4 < d4; c4 += 256) {
    const float4 a0 = loc0[idx], a1 = loc1[idx++];
    const float4 w0 = load_bf16_4(nw0_4 + c4), w1 = load_bf16_4(nw1_4 + c4);
    store_bf16_4_amax(dst0_4 + c4, make_float4(a0.x * inv0 * w0.x, a0.y * inv0 * w0.y, a0.z * inv0 * w0.z, a0.w * inv0 * w0.w), am0);
    store_bf16_4_amax(dst1_4 + c4, make_float4(a1.x * inv1 * w1.x, a1.y * inv1 * w1.y, a1.z * inv1 * w1.z, a1.w * inv1 * w1.w), am1);
  }
  block_update_amax_u16_dual(am0, d_amax0, am1, d_amax1);
}

__global__ void tf_ml5_wide_moe_dual_rms_norm_bf16(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    const __nv_bfloat16* __restrict__ read_logit0,
    const __nv_bfloat16* __restrict__ norm_w0,
    __nv_bfloat16* __restrict__ out0,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    int rows, float max_forget, float eps,
    uint32_t* __restrict__ d_amax0,
    uint32_t* __restrict__ d_amax1) {
  constexpr int num_res = 3, dim = 5632;
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float f0[8], f1[8], sw[3], sr[3];
  if (threadIdx.x < num_res) {
    sw[threadIdx.x] = 2.0f * sigmoid_f32(__bfloat162float(write_logit[threadIdx.x]));
    sr[threadIdx.x] = 1.0f - max_forget * sigmoid_f32(-__bfloat162float(retention_logit[threadIdx.x]));
    f0[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit0[threadIdx.x]));
    f1[threadIdx.x] = sigmoid_f32(__bfloat162float(read_logit1[threadIdx.x]));
  }
  __syncthreads();
  const int d4 = dim >> 2;
  uint2* base4 = reinterpret_cast<uint2*>(streams + (int64_t)row * num_res * dim);
  const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)row * dim);
  const uint2* rp4 = reinterpret_cast<const uint2*>(routed + (int64_t)row * dim);
  float4 loc0[6], loc1[6];
  int cnt = 0;
  float sq0 = 0.0f, sq1 = 0.0f;
#pragma unroll
  for (int c4 = threadIdx.x; c4 < d4; c4 += 256) {
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 x = load_bf16_4(up4 + c4);
    const float4 y = load_bf16_4(rp4 + c4);
    const float2 u0 = __bfloat1622float2(__floats2bfloat162_rn(x.x + y.x, x.y + y.y));
    const float2 u1 = __bfloat1622float2(__floats2bfloat162_rn(x.z + y.z, x.w + y.w));
#pragma unroll
    for (int r = 0; r < num_res; ++r) {
      float4 s = load_bf16_4(base4 + r * d4 + c4);
      const float w = sw[r], ret = sr[r];
      s.x = fmaf(s.x, ret, u0.x * w); s.y = fmaf(s.y, ret, u0.y * w);
      s.z = fmaf(s.z, ret, u1.x * w); s.w = fmaf(s.w, ret, u1.y * w);
      store_bf16_4(base4 + r * d4 + c4, s);
      const float k0 = f0[r], k1 = f1[r];
      a0.x = fmaf(k0, s.x, a0.x); a0.y = fmaf(k0, s.y, a0.y); a0.z = fmaf(k0, s.z, a0.z); a0.w = fmaf(k0, s.w, a0.w);
      a1.x = fmaf(k1, s.x, a1.x); a1.y = fmaf(k1, s.y, a1.y); a1.z = fmaf(k1, s.z, a1.z); a1.w = fmaf(k1, s.w, a1.w);
    }
    a0.x = __bfloat162float(__float2bfloat16(a0.x)); a0.y = __bfloat162float(__float2bfloat16(a0.y));
    a0.z = __bfloat162float(__float2bfloat16(a0.z)); a0.w = __bfloat162float(__float2bfloat16(a0.w));
    a1.x = __bfloat162float(__float2bfloat16(a1.x)); a1.y = __bfloat162float(__float2bfloat16(a1.y));
    a1.z = __bfloat162float(__float2bfloat16(a1.z)); a1.w = __bfloat162float(__float2bfloat16(a1.w));
    sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
    sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
    loc0[cnt] = a0; loc1[cnt] = a1;
    cnt++;
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ float wsm0[8], wsm1[8];
  sq0 = warp_reduce_sum(sq0);
  sq1 = warp_reduce_sum(sq1);
  if (lane == 0) { wsm0[warp] = sq0; wsm1[warp] = sq1; }
  __syncthreads();
  if (warp == 0) {
    float t0 = (lane < 8) ? wsm0[lane] : 0.0f;
    float t1 = (lane < 8) ? wsm1[lane] : 0.0f;
    t0 = warp_reduce_sum(t0);
    t1 = warp_reduce_sum(t1);
    if (lane == 0) { wsm0[0] = rsqrtf(t0 / (float)dim + eps); wsm1[0] = rsqrtf(t1 / (float)dim + eps); }
  }
  __syncthreads();
  const float inv0 = wsm0[0], inv1 = wsm1[0];
  const uint2* nw0_4 = reinterpret_cast<const uint2*>(norm_w0);
  const uint2* nw1_4 = reinterpret_cast<const uint2*>(norm_w1);
  uint2* dst0_4 = reinterpret_cast<uint2*>(out0 + (int64_t)row * dim);
  uint2* dst1_4 = reinterpret_cast<uint2*>(out1 + (int64_t)row * dim);
  int idx = 0;
  uint32_t am0 = 0u, am1 = 0u;
#pragma unroll
  for (int c4 = threadIdx.x; c4 < d4; c4 += 256) {
    const float4 a0 = loc0[idx], a1 = loc1[idx++];
    const float4 w0 = load_bf16_4(nw0_4 + c4), w1 = load_bf16_4(nw1_4 + c4);
    store_bf16_4_amax(dst0_4 + c4, make_float4(a0.x * inv0 * w0.x, a0.y * inv0 * w0.y, a0.z * inv0 * w0.z, a0.w * inv0 * w0.w), am0);
    store_bf16_4_amax(dst1_4 + c4, make_float4(a1.x * inv1 * w1.x, a1.y * inv1 * w1.y, a1.z * inv1 * w1.z, a1.w * inv1 * w1.w), am1);
  }
  block_update_amax_u16_dual(am0, d_amax0, am1, d_amax1);
}

// Standalone BF16 RMSNorm (used for routed_expert_norm).
__global__ void tf_ml5_rms_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows, int dim, float eps,
    uint32_t* __restrict__ d_amax) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float red[];
  const __nv_bfloat16* src = x + (int64_t)row * dim;
  __nv_bfloat16* dst = out + (int64_t)row * dim;
  float sum_sq = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = __bfloat162float(src[c]);
    sum_sq += v * v;
  }
  red[threadIdx.x] = sum_sq;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(red[0] / (float)dim + eps);
  uint32_t amax_u16 = 0u;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const __nv_bfloat16 bv = __float2bfloat16(__bfloat162float(src[c]) * inv_rms * __bfloat162float(w[c]));
    dst[c] = bv;
    if (d_amax) {
      const uint16_t raw = *reinterpret_cast<const uint16_t*>(&bv);
      amax_u16 = max(amax_u16, (uint32_t)(raw & 0x7fffu));
    }
  }
  block_update_amax_u16(amax_u16, d_amax);
}

// Standalone BF16 LayerNorm with weight and bias (DSA indexer norms).
__global__ void tf_ml5_layer_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int rows, int dim, float eps,
    uint32_t* __restrict__ d_amax) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float red[];
  float* s_sum = red;
  float* s_sq = red + blockDim.x;
  const __nv_bfloat16* src = x + (int64_t)row * dim;
  __nv_bfloat16* dst = out + (int64_t)row * dim;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) sum += __bfloat162float(src[c]);
  s_sum[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = s_sum[0] / (float)dim;
  float var_sum = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float d = __bfloat162float(src[c]) - mean;
    var_sum += d * d;
  }
  s_sq[threadIdx.x] = var_sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_sq[0] / (float)dim + eps);
  uint32_t amax_u16 = 0u;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = (__bfloat162float(src[c]) - mean) * inv_std;
    const __nv_bfloat16 bv = __float2bfloat16(v * __bfloat162float(w[c]) + __bfloat162float(b[c]));
    dst[c] = bv;
    if (d_amax) {
      const uint16_t raw = *reinterpret_cast<const uint16_t*>(&bv);
      amax_u16 = max(amax_u16, (uint32_t)(raw & 0x7fffu));
    }
  }
  block_update_amax_u16(amax_u16, d_amax);
}

// Non-gated Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2.
__global__ void tf_ml5_clamped_relu2(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n, float scale, float inv_scale) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float c = scale * tanhf(__bfloat162float(x[i]) * inv_scale);
  float r = c > 0.0f ? c : 0.0f;
  out[i] = __float2bfloat16(r * r);
}

// GDP causal depthwise conv1d (kernel_size=4) fused with SiLU.
__global__ void tf_ml5_gdp_conv1d_silu(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  __nv_bfloat16* st = state + (int64_t)c * 3;
  const __nv_bfloat16* wc = w + (int64_t)c * 4;
  const float acc = __bfloat162float(st[0]) * __bfloat162float(wc[0])
                  + __bfloat162float(st[1]) * __bfloat162float(wc[1])
                  + __bfloat162float(st[2]) * __bfloat162float(wc[2])
                  + __bfloat162float(x[c]) * __bfloat162float(wc[3]);
  st[0] = st[1];
  st[1] = st[2];
  st[2] = x[c];
  out[c] = __float2bfloat16(silu_f32(acc));
}

// GDP softplus log-decay: g[h] = max(-exp(A_log[h]) * softplus(decay_logit[h] + dt_bias[h]), decay_lb).
__global__ void tf_ml5_gdp_log_decay(
    const __nv_bfloat16* __restrict__ decay_logit,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ g_out,
    int n_heads, float decay_lb) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n_heads) return;
  const float x = __bfloat162float(decay_logit[h]) + __bfloat162float(dt_bias[h]);
  const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
  g_out[h] = fmaxf(-expf(__bfloat162float(a_log[h])) * sp, decay_lb);
}

// Gated Delta Product single-token decode (num_householder=3, Q/K L2-norm + q_scale).
__global__ void tf_ml5_gdp_decode(
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const __nv_bfloat16* __restrict__ beta_logit,
    __nv_bfloat16* __restrict__ out,
    int n_heads, int qk_dim, int v_dim, int num_h) {
  const int hd = blockIdx.x;
  if (hd >= n_heads) return;

  extern __shared__ float smem[];
  float* q_s = smem;
  float* k_s = smem + qk_dim;
  float* red = k_s + num_h * qk_dim;

  const __nv_bfloat16* q_ptr = q + (int64_t)hd * qk_dim;
  const __nv_bfloat16* k_base = k + (int64_t)hd * num_h * qk_dim;
  const __nv_bfloat16* v_base = v + (int64_t)hd * num_h * v_dim;
  const __nv_bfloat16* beta_base = beta_logit + (int64_t)hd * num_h;

  float q_sq = 0.0f;
  for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
    float qv = __bfloat162float(q_ptr[dk]);
    q_s[dk] = qv;
    q_sq += qv * qv;
  }
  red[threadIdx.x] = q_sq;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float q_inv = rsqrtf(red[0] + 1e-6f) * rsqrtf((float)qk_dim);
  for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) q_s[dk] *= q_inv;
  __syncthreads();

  for (int h = 0; h < num_h; ++h) {
    const __nv_bfloat16* kh = k_base + h * qk_dim;
    float* dst = k_s + h * qk_dim;
    float k_sq = 0.0f;
    for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) {
      float kv = __bfloat162float(kh[dk]);
      dst[dk] = kv;
      k_sq += kv * kv;
    }
    red[threadIdx.x] = k_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
      __syncthreads();
    }
    const float k_inv = rsqrtf(red[0] + 1e-6f);
    for (int dk = threadIdx.x; dk < qk_dim; dk += blockDim.x) dst[dk] *= k_inv;
    __syncthreads();
  }

  float* S = state + (int64_t)hd * qk_dim * v_dim;
  const float decay = expf(g[hd]);

  for (int dv = threadIdx.x; dv < v_dim; dv += blockDim.x) {
    for (int dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] *= decay;
    for (int h = 0; h < num_h; ++h) {
      const float* kh = k_s + h * qk_dim;
      const float vh = __bfloat162float(v_base[h * v_dim + dv]);
      const float bh = sigmoid_f32(__bfloat162float(beta_base[h]));
      float pred = 0.0f;
      for (int dk = 0; dk < qk_dim; ++dk) pred += S[dk * v_dim + dv] * kh[dk];
      const float delta = bh * (vh - pred);
      for (int dk = 0; dk < qk_dim; ++dk) S[dk * v_dim + dv] += delta * kh[dk];
    }
    float acc = 0.0f;
    for (int dk = 0; dk < qk_dim; ++dk) acc += S[dk * v_dim + dv] * q_s[dk];
    out[(int64_t)hd * v_dim + dv] = __float2bfloat16(acc);
  }
}

// GDP Gated RMSNorm (group_size=64, norm_before_gate=False, activation=silu).
__global__ void tf_ml5_gdp_gated_rms_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int n_groups, int group_size, float eps) {
  const int g = blockIdx.x;
  if (g >= n_groups) return;
  extern __shared__ float smem[];
  float* y = smem;
  float* red = smem + group_size;
  const int base = g * group_size;
  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    float v = __bfloat162float(x[base + i]) * silu_f32(__bfloat162float(gate[base + i]));
    y[i] = v;
    sum_sq += v * v;
  }
  red[threadIdx.x] = sum_sq;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(red[0] / (float)group_size + eps);
  for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    out[base + i] = __float2bfloat16(y[i] * inv_rms * __bfloat162float(weight[base + i]));
  }
}

// ============================================================================
// Block-64 BF16-Scaled FP8 E4M3 2-Rank AllReduce Kernels (0 SMEM, 0 barriers!)
// Packet layout for `half_elems` (multiple of 64):
//   [fp8_bytes: half_elems bytes | bf16_scales: (half_elems/64)*2 bytes]
//   Total packet size = half_elems * 33 / 32 bytes (0.5156x BF16 wire traffic).
// ============================================================================
__device__ __forceinline__ float warp_reduce_max_xor(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__global__ void __launch_bounds__(256) tf_ml5_ar_fp8_quant(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ pkt,
    int64_t half_elems) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t blk = (int64_t)blockIdx.x * 8 + warp;
  const int64_t n_blks = half_elems >> 6;
  if (blk >= n_blks) return;

  const int64_t off = blk * 64 + lane * 2;
  const __nv_bfloat162 bv = __ldg(reinterpret_cast<const __nv_bfloat162*>(src + off));
  const float2 f = __bfloat1622float2(bv);
  const float amax = warp_reduce_max_xor(fmaxf(fabsf(f.x), fabsf(f.y)));
  const __nv_bfloat16 sc_bf = __float2bfloat16(amax * (1.005f / 448.0f));
  const float sc = __bfloat162float(sc_bf);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(make_float2(f.x * inv, f.y * inv), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint16_t*>(pkt + off) = static_cast<uint16_t>(q2);
  if (lane == 0) {
    reinterpret_cast<__nv_bfloat16*>(pkt + half_elems)[blk] = sc_bf;
  }
}

// Fused local BF16 + received FP8 sum -> bit-identical requantized BF16 writeback + FP8 packet for AllGather!
__global__ void __launch_bounds__(256) tf_ml5_ar_fp8_add_requant(
    __nv_bfloat16* __restrict__ my_half,
    const uint8_t* __restrict__ recv_pkt,
    uint8_t* __restrict__ send_pkt,
    int64_t half_elems) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t blk = (int64_t)blockIdx.x * 8 + warp;
  const int64_t n_blks = half_elems >> 6;
  if (blk >= n_blks) return;

  const int64_t off = blk * 64 + lane * 2;
  const __nv_bfloat162 loc_b = *reinterpret_cast<const __nv_bfloat162*>(my_half + off);
  const float2 loc = __bfloat1622float2(loc_b);
  const uint16_t r_q2 = __ldg(reinterpret_cast<const uint16_t*>(recv_pkt + off));
  const float r_sc = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(recv_pkt + half_elems) + blk));
  const float2 rf = __half22float2(__nv_cvt_fp8x2_to_halfraw2(r_q2, __NV_E4M3));
  const float sx = fmaf(rf.x, r_sc, loc.x);
  const float sy = fmaf(rf.y, r_sc, loc.y);

  const float amax = warp_reduce_max_xor(fmaxf(fabsf(sx), fabsf(sy)));
  const __nv_bfloat16 sc_bf = __float2bfloat16(amax * (1.005f / 448.0f));
  const float sc = __bfloat162float(sc_bf);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(make_float2(sx * inv, sy * inv), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint16_t*>(send_pkt + off) = static_cast<uint16_t>(q2);
  if (lane == 0) {
    reinterpret_cast<__nv_bfloat16*>(send_pkt + half_elems)[blk] = sc_bf;
  }
  // Write EXACT same dequantized BF16 value as peer's tf_ml5_ar_fp8_dequant -> 100% bit-identical TP ranks!
  const float2 dq = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(q2), __NV_E4M3));
  *reinterpret_cast<__nv_bfloat162*>(my_half + off) = __floats2bfloat162_rn(dq.x * sc, dq.y * sc);
}

__global__ void __launch_bounds__(256) tf_ml5_ar_fp8_dequant(
    __nv_bfloat16* __restrict__ dst_half,
    const uint8_t* __restrict__ recv_pkt,
    int64_t half_elems) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t blk = (int64_t)blockIdx.x * 8 + warp;
  const int64_t n_blks = half_elems >> 6;
  if (blk >= n_blks) return;

  const int64_t off = blk * 64 + lane * 2;
  const uint16_t r_q2 = __ldg(reinterpret_cast<const uint16_t*>(recv_pkt + off));
  const float r_sc = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(recv_pkt + half_elems) + blk));
  const float2 dq = __half22float2(__nv_cvt_fp8x2_to_halfraw2(r_q2, __NV_E4M3));
  *reinterpret_cast<__nv_bfloat162*>(dst_half + off) = __floats2bfloat162_rn(dq.x * r_sc, dq.y * r_sc);
}

}  // extern "C"

__device__ __forceinline__ int64_t ml5_slot_base(int sl, int max_seq) {
  return sl < 0 ? (int64_t)(-(sl + 1)) : (int64_t)sl * (int64_t)max_seq;
}
#include "mistral5_moe.cuh"
#include "mistral5_batch.cuh"
#include "mistral5_fast.cuh"
#include "mistral5_prefill.cuh"
#include "mistral5_moe_tc.cuh"
#include "mistral5_mqa_tc.cuh"
#include "mistral5_tp.cuh"
#include "mistral5_exl3.cuh"
#include "mistral5_dsa.cuh"
#include "mistral5_turbo.cuh"
#include "mistral5_roce.cuh"

#include "q9_mqa.cuh"
#include "q9_dot.cuh"

#include "q17_select.cuh"

#include "q21_draft.cuh"

#include "q35_sparse.cuh"
#include "q58_dsa.cuh"
