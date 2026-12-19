// Mistral 5 TP=2 helper CUDA kernels (vocab-parallel embed/lm_head, expert remap, logit unstack) for sm_121.
#pragma once

extern "C" {

// Vocab-parallel embedding lookup: writes BF16 row if token_id in [vocab_offset, vocab_offset + local_vocab), else 0.
__global__ void tf_ml5_embed_lookup_vp_bf16(
    const __nv_bfloat16* __restrict__ tok_emb,
    __nv_bfloat16* __restrict__ out_bf16,
    const int32_t* __restrict__ d_token_ids,
    int B, int dim, int vocab_offset, int local_vocab) {
  const int b = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || c >= dim) return;
  const int tid = d_token_ids[b] - vocab_offset;
  __nv_bfloat16 v = __float2bfloat16(0.0f);
  if (tid >= 0 && tid < local_vocab) {
    v = tok_emb[(int64_t)tid * dim + c];
  }
  out_bf16[(int64_t)b * dim + c] = v;
}

// Broadcasts AllReduced BF16 embeddings [B, dim] into FP32 wide residual streams [B, num_res, dim].
__global__ void tf_ml5_streams_from_bf16(
    const __nv_bfloat16* __restrict__ in_bf16,
    float* __restrict__ streams,
    int B, int num_res, int dim) {
  const int b = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || c >= dim) return;
  const float v = __bfloat162float(in_bf16[(int64_t)b * dim + c]);
  float* dst = streams + (int64_t)b * num_res * dim + c;
  for (int r = 0; r < num_res; ++r) dst[(int64_t)r * dim] = v;
}

// MTP input prep using pre-gathered BF16 embeddings [B, dim]: concat(rms_norm(emb, norm_e), rms_norm(h, norm_h)).
__global__ void tf_ml5_mtp_prep_input_emb(
    const __nv_bfloat16* __restrict__ emb_in,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ out,
    int B, int dim, float eps) {
  const int b = blockIdx.x;
  if (b >= B) return;
  extern __shared__ float smem[];
  float* re = smem;
  float* rh = smem + blockDim.x;
  const __nv_bfloat16* emb = emb_in + (int64_t)b * dim;
  const __nv_bfloat16* hr = h_in + (int64_t)b * dim;
  float se = 0.0f, sh = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float ev = __bfloat162float(emb[c]);
    const float hv = __bfloat162float(hr[c]);
    se += ev * ev;
    sh += hv * hv;
  }
  re[threadIdx.x] = se;
  rh[threadIdx.x] = sh;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      re[threadIdx.x] += re[threadIdx.x + s];
      rh[threadIdx.x] += rh[threadIdx.x + s];
    }
    __syncthreads();
  }
  const float inv_e = rsqrtf(re[0] / (float)dim + eps);
  const float inv_h = rsqrtf(rh[0] / (float)dim + eps);
  __nv_bfloat16* dst = out + (int64_t)b * (2 * dim);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    dst[c] = __float2bfloat16(__bfloat162float(emb[c]) * inv_e * __bfloat162float(norm_e[c]));
    dst[dim + c] = __float2bfloat16(__bfloat162float(hr[c]) * inv_h * __bfloat162float(norm_h[c]));
  }
}

// Remaps global MoE top_ids[0..n) into rank-local [0..local_experts) or -1 if owned by peer rank.
__global__ void tf_ml5_tp_remap_experts(
    int32_t* __restrict__ top_ids,
    int n, int expert_offset, int local_experts, const int32_t* __restrict__ local_map) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (local_map) {
    const unsigned id = (unsigned)top_ids[i];
    top_ids[i] = id < 512u ? local_map[id] : -1;
    return;
  }
  const int loc = top_ids[i] - expert_offset;
  top_ids[i] = (loc >= 0 && loc < local_experts) ? loc : -1;
}

// Reduces partial LM-head argmax into (out_vals[B], out_ids[B] + vocab_offset) with lower-ID tie-breaking.
__global__ void tf_ml5_argmax_reduce_pair(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int B, int num_parts, int vocab_offset) {
  const int b = blockIdx.x;
  if (b >= B) return;
  __shared__ float sv[256];
  __shared__ int32_t si[256];
  float bv = -1e30f;
  int32_t bi = 0x7fffffff;
  for (int p = threadIdx.x; p < num_parts; p += blockDim.x) {
    const float v = part_vals[(int64_t)b * num_parts + p];
    const int32_t id = part_ids[(int64_t)b * num_parts + p] + vocab_offset;
    if (v > bv || (v == bv && id < bi)) {
      bv = v;
      bi = id;
    }
  }
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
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
    out_vals[b] = sv[0];
    out_ids[b] = si[0];
  }
}

// Merges AllGathered per-rank argmax pairs [tp_size, B] into global out_ids[B] (lower-ID tie-break).
__global__ void tf_ml5_tp_argmax_merge(
    const float* __restrict__ gathered_vals,
    const int32_t* __restrict__ gathered_ids,
    int32_t* __restrict__ out_ids,
    int B, int tp_size) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  float bv = gathered_vals[b];
  int32_t bi = gathered_ids[b];
  for (int r = 1; r < tp_size; ++r) {
    const float ov = gathered_vals[(int64_t)r * B + b];
    const int32_t oi = gathered_ids[(int64_t)r * B + b];
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  out_ids[b] = bi;
}

// Reorders AllGathered BF16 logits [tp_size, B, local_vocab] -> contiguous [B, tp_size * local_vocab].
__global__ void tf_ml5_tp_unstack_vocab(
    const __nv_bfloat16* __restrict__ gathered,
    __nv_bfloat16* __restrict__ out,
    int B, int local_vocab, int tp_size) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total_vocab = (int64_t)local_vocab * tp_size;
  const int64_t total = (int64_t)B * total_vocab;
  if (idx >= total) return;
  const int b = (int)(idx / total_vocab);
  const int v = (int)(idx - (int64_t)b * total_vocab);
  const int r = v / local_vocab;
  const int lv = v - r * local_vocab;
  out[idx] = gathered[((int64_t)r * B + b) * local_vocab + lv];
}

}  // extern "C"
