// Modified for Q35 on 2026-12-20. Portions from palmsnipe 176fe07 (Apache-2.0).
extern "C" {
__device__ __forceinline__ uint32_t q35_ml5_f32_to_ordered_u32(float f) {
  if (!isfinite(f)) f = (f > 0.0f) ? 3.4028234e38f : -3.4028234e38f;
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// FP8 Tensor Core (m16n8k32) DSA indexer scoring: 16 queries x 8 heads, 64 keys per step.
// Grid: (grid_x, (row_cnt + 7) / 8, 1), Block: 256 (8 warps, one query pair per warp).
__device__ __forceinline__ void ml5_dsa_index_score_tc_fp8_impl(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk, uint32_t* __restrict__ histogram) {
  // A block now handles two adjacent 8-row tiles, reusing each
  // FP8 key across 16 queries. Keep the existing graph launch ABI.
  const int base = blockIdx.y * 16;
  if (base >= row_cnt) return;
  const int first = base + row_offset;
  bool uniform_slot = true;
#pragma unroll
  for (int j = 1; j < 16; ++j)
    if (base + j < row_cnt && slot_ids[first + j] != slot_ids[first]) uniform_slot = false;
  // The histogram entry point is restricted to single-slot, eight-head tiles.
  if (!uniform_slot || n_heads != 8) {
    for (int j = 0; j < 16 && base + j < row_cnt; ++j) {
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

  int p[16];
  int last = -1;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    p[j] = (base + j < row_cnt) ? positions[first + j] : -1;
    last = max(last, p[j]);
  }
  if (last < topk || blockIdx.x * 64 > last) return;
  const int64_t slot = ml5_slot_base(slot_ids[first], max_seq);

  __shared__ uint32_t sQ[128][33];
  __shared__ float sWQ[128];
  __shared__ uint32_t sK[64][33];
  __shared__ float sKs[64];

  for (int row = warp; row < 128; row += 8) {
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

  const int wm = warp;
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
    for (int nb = 0; nb < 4; ++nb) {
      const int k_off = nb * 16;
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
      // Fuse the head reduction, key scaling and causal store. Split
      // ownership at each butterfly step, retaining the original FP32
      // addition tree (XOR 4, 8, 16) with 4 + 2 + 1 shuffles per lane.
      // Each group of four lanes now owns one of the eight outputs.
      const bool second = (g & 1) != 0;
      const bool high = (g & 2) != 0;
      const bool odd = (g & 4) != 0;
      const float a = (second ? s02 : s00) +
          __shfl_xor_sync(0xffffffffu, second ? s00 : s02, 4);
      const float b = (second ? s03 : s01) +
          __shfl_xor_sync(0xffffffffu, second ? s01 : s03, 4);
      const float c = (second ? s12 : s10) +
          __shfl_xor_sync(0xffffffffu, second ? s10 : s12, 4);
      const float d = (second ? s13 : s11) +
          __shfl_xor_sync(0xffffffffu, second ? s11 : s13, 4);
      const float even_sum = (high ? c : a) +
          __shfl_xor_sync(0xffffffffu, high ? a : c, 8);
      const float odd_sum = (high ? d : b) +
          __shfl_xor_sync(0xffffffffu, high ? b : d, 8);
      const float sum = (odd ? odd_sum : even_sum) +
          __shfl_xor_sync(0xffffffffu, odd ? even_sum : odd_sum, 16);
      const int col = k_off + tid4 * 2 + int(odd) + (high ? 8 : 0);
      const int pos = second ? p1 : p0;
      const int row = base + (second ? q1 : q0);
      if (pos >= topk && t0 + col <= pos) {
        const float result = sum * sKs[col];
        scores_out[(int64_t)row * max_seq + t0 + col] = result;
        if (histogram) atomicAdd(&histogram[row * 4096 + (q35_ml5_f32_to_ordered_u32(result) >> 20)], 1u);
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) q35_tf_ml5_dsa_index_score_tc_fp8(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk) {
  ml5_dsa_index_score_tc_fp8_impl(q_idx, w_idx, k_idx_pool, ks_idx_pool, slot_ids, positions, scores_out,
      row_offset, row_cnt, max_seq, n_heads, topk, nullptr);
}

__global__ void __launch_bounds__(256) q35_tf_ml5_dsa_index_score_tc_fp8_hist(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const uint8_t* __restrict__ k_idx_pool,
    const float* __restrict__ ks_idx_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    int row_offset, int row_cnt, int max_seq, int n_heads, int topk, uint32_t* __restrict__ histogram) {
  ml5_dsa_index_score_tc_fp8_impl(q_idx, w_idx, k_idx_pool, ks_idx_pool, slot_ids, positions, scores_out,
      row_offset, row_cnt, max_seq, n_heads, topk, histogram);
}

// Exact deterministic Top-K selection over causal scores[0..pos] via three-pass 12/12/8-bit radix selection.
// Tie-breaks strictly by recency (largest t first), guaranteeing bit-identical Top-K across TP ranks.
// Early-exits when pos < topk (CUDA Graph safe).
// Grid: (row_cnt, 1, 1), Block: 512 (16 warps).
__device__ __forceinline__ void ml5_dsa_topk_select_impl(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ topk_out,
    int row_offset, int row_cnt, int max_seq, int topk, uint32_t* __restrict__ histogram) {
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

  __shared__ uint32_t s_hist[4096];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_warp_cnt[16];
  __shared__ uint32_t s_warp_off[16];
  __shared__ uint32_t s_total;

  uint32_t prefix = 0u;
  uint32_t mask = 0u;
  uint32_t rem = (uint32_t)topk;

  // In the second pass pack a count and the sum of the remaining low bits
  // into one unsigned atomic. At most 2^20 keys, so no count carry.
  // The sum wraps, but we only use it for a singleton winning bin.
  // For collisions keep the full third pass, including all ties.
  constexpr uint32_t count_mask = (1u << 24) - 1;
  // Keep all 32 key bits and the original deterministic emission below.
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = pass == 0 ? 20 : (pass == 1 ? 8 : 0);
    const uint32_t bins = pass == 2 ? 256u : 4096u;
    const uint32_t digit_mask = bins - 1;
    if (histogram && pass == 0) {
      for (uint32_t bin = tid; bin < bins; bin += 512)
        s_hist[bin] = histogram[r_local * 4096 + bin];
    } else {
      for (uint32_t bin = tid; bin < bins; bin += 512) s_hist[bin] = 0;
      __syncthreads();

      const bool aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
      const int n4 = aligned ? ((pos + 1) / 4) : 0;
      const float4* scores4 = reinterpret_cast<const float4*>(scores);
      for (int j = tid; j < n4; j += 512) {
        const float4 f = __ldg(scores4 + j);
        const uint32_t keys[4] = {q35_ml5_f32_to_ordered_u32(f.x),
                                  q35_ml5_f32_to_ordered_u32(f.y),
                                  q35_ml5_f32_to_ordered_u32(f.z),
                                  q35_ml5_f32_to_ordered_u32(f.w)};
  #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t key = keys[k];
          if ((key & mask) == prefix) {
            const uint32_t increment = pass == 1 ? (1u | (key << 24)) : 1u;
            atomicAdd(&s_hist[(key >> shift) & digit_mask], increment);
          }
        }
      }
      for (int j = 4 * n4 + tid; j <= pos; j += 512) {
        const uint32_t key = q35_ml5_f32_to_ordered_u32(__ldg(scores + j));
        if ((key & mask) == prefix) {
          const uint32_t increment = pass == 1 ? (1u | (key << 24)) : 1u;
          atomicAdd(&s_hist[(key >> shift) & digit_mask], increment);
        }
      }
    }
    __syncthreads();

    // Each thread searches a descending group of up to 8 bins.
    const uint32_t per_thread = (bins + 511) / 512;
    const uint32_t hi = bins - 1u - tid * per_thread;
    uint32_t count = 0;
    if (tid * per_thread < bins) {
      for (uint32_t j = 0; j < per_thread; ++j) count += s_hist[hi - j] & count_mask;
    }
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
        const uint32_t bin = s_hist[hi - j];
        const uint32_t value = bin & count_mask;
        if (before + value >= rem) {
          s_prefix = prefix | ((hi - j) << shift);
          s_rem = rem - before;
          if (pass == 1 && value == 1) {
            s_prefix |= bin >> 24;
            s_rem = 0;  // Uniform early exit. One threshold key is owed.
          }
          break;
        }
        before += value;
      }
    }
    __syncthreads();
    prefix = s_prefix;
    rem = s_rem;
    if (!rem) {
      rem = 1;
      break;
    }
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
      const uint32_t key = t <= pos ? q35_ml5_f32_to_ordered_u32(__ldg(scores + t)) : 0u;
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
    const bool hit = (t <= pos) && (q35_ml5_f32_to_ordered_u32(__ldg(scores + t)) > thresh);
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
      const bool hit = (t <= pos) && (q35_ml5_f32_to_ordered_u32(__ldg(scores + t)) == thresh);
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

__global__ void __launch_bounds__(512) q35_tf_ml5_dsa_topk_select(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ topk_out,
    int row_offset, int row_cnt, int max_seq, int topk) {
  ml5_dsa_topk_select_impl(scores_in, positions, topk_out, row_offset, row_cnt, max_seq, topk, nullptr);
}

__global__ void __launch_bounds__(512) q35_tf_ml5_dsa_topk_select_hist(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ topk_out,
    int row_offset, int row_cnt, int max_seq, int topk, uint32_t* __restrict__ histogram) {
  ml5_dsa_topk_select_impl(scores_in, positions, topk_out, row_offset, row_cnt, max_seq, topk, histogram);
}

} // extern "C"
