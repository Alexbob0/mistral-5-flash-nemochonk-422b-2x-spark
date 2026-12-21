// Modified for Q6 on 2026-12-20.
// Modified for Q5 on 2026-12-20.
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! Tensor-parallel sharding plan (TP=1/TP=2) and exact weight-slice math for Mistral 5 (Nano & Flash).
const std = @import("std");
const config_mod = @import("config.zig");
const Config = config_mod.Config;

// Preserve the original solo window, but allow four linear MTP-3
// chains (one current token plus three drafts per sequence).
pub const solo_verify_rows: usize = 8;
pub const max_verify_rows: usize = 24;
const MAX_SHARED_MTP_BYTES: u64 = 64;

/// How a checkpoint tensor is partitioned across TP ranks.
pub const ShardRule = enum {
    /// Identical copy on every rank (norms, wide residual logits, router, DSA wk/wv, latent down/up proj, mtp_linear).
    replicated,
    /// Split along axis 0 (rows / output channels / heads / vocab): rank owns `[rank*N/tp .. (rank+1)*N/tp)`.
    row_slice,
    /// Split along axis 1 (cols / input channels) of a 2D `[N, K]` matrix: rank owns `[rank*K/tp .. (rank+1)*K/tp)`.
    col_slice,
};

pub const TpConfig = struct {
    rank: u32 = 0,
    size: u32 = 1,

    pub const single: TpConfig = .{ .rank = 0, .size = 1 };

    pub fn isDistributed(self: TpConfig) bool {
        return self.size > 1;
    }

    pub fn validate(self: TpConfig, cfg: *const Config) !void {
        if (self.size == 0 or self.size > 2) return error.UnsupportedTpSize;
        if (self.rank >= self.size) return error.InvalidTpRank;
        if (self.size == 1) return;
        const s = self.size;
        if (cfg.vocab_size % s != 0) return error.BadTpSplit;
        if (cfg.hidden_dim % s != 0) return error.BadTpSplit;
        if (cfg.n_heads % s != 0) return error.BadTpSplit;
        if (cfg.gdp.n_qk_heads % s != 0 or cfg.gdp.n_v_heads % s != 0) return error.BadTpSplit;
        if (cfg.gdp.n_qk_heads != cfg.gdp.n_v_heads) return error.BadTpSplit;
        if (cfg.moe.num_experts % s != 0) return error.BadTpSplit;
        if (cfg.moe.expert_hidden_dim % s != 0) return error.BadTpSplit;
        // FP8 GEMV/cuBLASLt kernels require K % 16 == 0 on row-parallel col-sliced matrices.
        if ((cfg.hidden_dim / s) % 16 != 0) return error.BadTpAlignment;
        if ((cfg.moe.expert_hidden_dim / s) % 16 != 0) return error.BadTpAlignment;
        if (((cfg.n_heads / s) * cfg.head_dim) % 16 != 0) return error.BadTpAlignment;
        if (((cfg.gdp.n_v_heads / s) * cfg.gdp.v_head_dim) % 16 != 0) return error.BadTpAlignment;
    }

    pub fn localVocab(self: TpConfig, cfg: *const Config) u32 {
        return cfg.vocab_size / self.size;
    }

    pub fn vocabOffset(self: TpConfig, cfg: *const Config) u32 {
        return self.rank * self.localVocab(cfg);
    }

    pub fn localDenseHidden(self: TpConfig, cfg: *const Config) u32 {
        return cfg.hidden_dim / self.size;
    }

    pub fn localMqaHeads(self: TpConfig, cfg: *const Config) u32 {
        return cfg.n_heads / self.size;
    }

    pub fn localGdpQkHeads(self: TpConfig, cfg: *const Config) u32 {
        return cfg.gdp.n_qk_heads / self.size;
    }

    pub fn localGdpVHeads(self: TpConfig, cfg: *const Config) u32 {
        return cfg.gdp.n_v_heads / self.size;
    }

    pub fn localExperts(self: TpConfig, cfg: *const Config) u32 {
        return cfg.moe.num_experts / self.size;
    }

    pub fn expertOffset(self: TpConfig, cfg: *const Config) u32 {
        return self.rank * self.localExperts(cfg);
    }

    pub fn localSharedHidden(self: TpConfig, cfg: *const Config) u32 {
        return cfg.moe.expert_hidden_dim / self.size;
    }

    /// Maps global expert index `e` into `[0, localExperts)` if owned by this rank, else null.
    pub fn localExpertIndex(self: TpConfig, cfg: *const Config, global_e: usize) ?usize {
        const base: usize = self.expertOffset(cfg);
        const cnt: usize = self.localExperts(cfg);
        if (global_e < base or global_e >= base + cnt) return null;
        return global_e - base;
    }
};

pub const MemoryBudget = struct {
    weight_bytes: u64,
    kv_bytes: u64,
    runtime_buffer_bytes: u64,
    reserve_bytes: u64,
    total_bytes: u64,
    host_ram_bytes: u64,

    pub fn fits(self: MemoryBudget) bool {
        return self.total_bytes <= self.host_ram_bytes;
    }
};

/// Exact per-rank GPU/unified memory estimate for the FP8-trunk + MXFP4-experts engine before allocation.
/// Prevents OOM on unified-memory 121 GiB DGX Sparks (e.g. rejects 8x512K default before allocating).
pub const EXL3_MUL1_MAGIC: u32 = 0x83DCD12D;

pub fn estimateRankMemoryBytes(
    cfg: *const Config,
    tp: TpConfig,
    max_seq: u32,
    num_slots: u32,
    mtp_enabled: bool,
    max_prefill_chunk: usize,
    host_ram_bytes: u64,
    reserve_bytes: u64,
) MemoryBudget {
    return estimateRankMemoryBytesMode(cfg, tp, max_seq, num_slots, mtp_enabled, false, max_prefill_chunk, host_ram_bytes, reserve_bytes);
}

pub fn estimateRankMemoryBytesMode(
    cfg: *const Config,
    tp: TpConfig,
    max_seq: u32,
    num_slots: u32,
    mtp_enabled: bool,
    exl3_hybrid: bool,
    max_prefill_chunk: usize,
    host_ram_bytes: u64,
    reserve_bytes: u64,
) MemoryBudget {
    return estimateRankMemoryProfile(cfg, tp, max_seq, num_slots, mtp_enabled, exl3_hybrid, max_prefill_chunk, host_ram_bytes, reserve_bytes, .{});
}

// Rotate ownership by sparse-layer ordinal, independent of the intervening GDP layers.
// The native MTP head has its own cache, replicated on both ranks.
pub fn ownsPool(sharded: bool, rank: u32, ordinal: usize) bool {
    return !sharded or ordinal % 2 == rank;
}

pub fn localPools(sharded: bool, rank: u32, count: u64) u64 {
    if (!sharded) return count;
    return count / 2 + @intFromBool(rank == 0 and count % 2 != 0);
}

test "every sharded sparse KV layer has one owner and the budget counts its allocation" {
    for (0..33) |n| {
        var counts = [_]u64{ 0, 0 };
        for (0..n) |i| {
            try std.testing.expect(ownsPool(true, 0, i) != ownsPool(true, 1, i));
            for (0..2) |r| {
                if (ownsPool(true, @intCast(r), i)) counts[r] += 1;
                try std.testing.expect(ownsPool(false, @intCast(r), i));
            }
        }
        for (0..2) |r| {
            try std.testing.expectEqual(counts[r], localPools(true, @intCast(r), n));
            try std.testing.expectEqual(@as(u64, n), localPools(false, @intCast(r), n));
        }
    }
}

// Large single-slot prefill batches can distribute both the sparse index
// and the attention heads. Do not stream long histories for short tool calls.
pub fn stagePrefill(enabled: bool, prefill: bool, single: bool, rows: i32, offset: usize) bool {
    return enabled and prefill and single and rows >= 1024 and offset <= @as(usize, @intCast(rows)) * 256;
}

test "only stage sizeable single-slot prefill, never verify or decode" {
    try std.testing.expect(stagePrefill(true, true, true, 6144, 1048576 - 6144));
    try std.testing.expect(stagePrefill(true, true, true, 1024, 131072));
    try std.testing.expect(!stagePrefill(true, true, true, 1024, 524288));
    try std.testing.expect(!stagePrefill(true, true, true, 1023, 0));
    try std.testing.expect(!stagePrefill(true, false, true, 6144, 0));
    try std.testing.expect(!stagePrefill(true, true, false, 6144, 0));
    try std.testing.expect(!stagePrefill(false, true, true, 6144, 0));
}

pub const WeightProfile = struct {
    idle_cache: bool = false,
    fp8_reduce: bool = false,
    prefill_stage: bool = false,
    shared_kv: bool = false,
    kv_shard: bool = false,
    prefix_stride: usize = 0,
    w1: []const u8 = &.{},
    w2: []const bool = &.{},
    mtp_k: u8 = 0,
    mtp_w2: bool = false,
    trunk_exl3: ?bool = null,
    hessians: bool = false,
    exl3_prefill_dequant: bool = false,
    astra: @import("astra.zig").Options = .{},
};

pub fn estimateRankMemoryProfile(
    cfg: *const Config,
    tp: TpConfig,
    max_seq: u32,
    num_slots: u32,
    mtp_enabled: bool,
    exl3_hybrid: bool,
    max_prefill_chunk: usize,
    host_ram_bytes: u64,
    reserve_bytes: u64,
    profile: WeightProfile,
) MemoryBudget {
    const dim: u64 = cfg.dim;
    const loc_v: u64 = tp.localVocab(cfg);
    const loc_dense_h: u64 = tp.localDenseHidden(cfg);
    const loc_shared_h: u64 = tp.localSharedHidden(cfg);
    const loc_mqa_h: u64 = tp.localMqaHeads(cfg);
    const loc_gdp_qk: u64 = tp.localGdpQkHeads(cfg);
    const loc_gdp_v: u64 = tp.localGdpVHeads(cfg);
    const loc_E: u64 = tp.localExperts(cfg);
    const hidden_e: u64 = cfg.moe.expert_hidden_dim;
    const latent: u64 = cfg.moe.expert_latent_dim;
    const hd: u64 = cfg.head_dim;
    const n_gdp: u64 = cfg.countKind(.gdp);
    const n_mqa: u64 = cfg.countKind(.sparse_mqa);
    const n_moe: u64 = cfg.countKind(.moe);
    const n_dense: u64 = cfg.countKind(.dense_ffn);

    const linMat = struct {
        fn b(rows: u64, cols: u64, is_exl3: bool) u64 {
            if (is_exl3) {
                // EXL3 K=4: 4 bits/weight + f16 suh[cols] + f16 svh[rows]
                return (rows * cols * 4) / 8 + (rows + cols) * 2;
            }
            return rows * cols + rows * 4;
        }
    }.b;

    var w: u64 = 0;
    if (exl3_hybrid) {
        // tok_embeddings (MXFP8 or EXL3 K=8) + lm_head (EXL3 K=8) + final norm + readout
        const embed_b: u64 = loc_v * dim + loc_v * (dim / 32);
        const head_b: u64 = loc_v * dim + loc_v * 2 + 8 * dim * 2;
        w += embed_b + head_b + dim * 2 + cfg.wide_residual.num_residuals * 2;
    } else {
        // tok_embeddings (BF16 row-sliced) + lm_head (FP8 row-sliced) + final norm + readout
        w += loc_v * dim * 2 + linMat(loc_v, dim, false) + dim * 2 + cfg.wide_residual.num_residuals * 2;
    }
    const trunk = profile.trunk_exl3 orelse exl3_hybrid;
    // GDP layers
    const q_dim: u64 = loc_gdp_qk * cfg.gdp.qk_head_dim;
    const k_dim: u64 = q_dim * cfg.gdp.num_householder;
    const v_dim: u64 = loc_gdp_v * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
    const o_dim: u64 = loc_gdp_v * cfg.gdp.v_head_dim;
    const gdp_w = linMat(q_dim, dim, trunk) + linMat(k_dim, dim, trunk) +
        linMat(v_dim, dim, trunk) + linMat(o_dim, dim, trunk) + linMat(dim, o_dim, trunk) +
        (loc_gdp_v * dim + loc_gdp_v * cfg.gdp.num_householder * dim + (q_dim + k_dim + v_dim) * 4 + loc_gdp_v * 2 + o_dim) * 2 +
        dim * 2 + cfg.wide_residual.num_residuals * 3 * 2;
    w += n_gdp * gdp_w;
    // Sparse MQA layers
    const mqa_w = linMat(loc_mqa_h * hd, dim, trunk) + 2 * linMat(hd, dim, trunk) +
        linMat(dim, loc_mqa_h * hd, trunk) + dim * 2 + cfg.wide_residual.num_residuals * 3 * 2;
    w += n_mqa * mqa_w;
    // Dense FFN layers
    const dense_w = linMat(loc_dense_h, dim, trunk) + linMat(dim, loc_dense_h, trunk) +
        dim * 2 + cfg.wide_residual.num_residuals * 3 * 2;
    w += n_dense * dense_w;
    // Shortcut Latent MoE layers (MXFP4 w1 + (EXL3 K=3 or MXFP4) w2 + shared + latent down/up + BF16 gate/norms)
    const w1_exp_b: u64 = hidden_e * (latent / 2) + hidden_e * (latent / 32);
    const w2_exp_b: u64 = if (exl3_hybrid)
        (latent * hidden_e * 3) / 8 + (latent + hidden_e) * 2
    else
        latent * (hidden_e / 2) + latent * (hidden_e / 32);
    const exp_w = loc_E * (w1_exp_b + w2_exp_b);
    const moe_w = exp_w + linMat(loc_shared_h, dim, trunk) + linMat(dim, loc_shared_h, trunk) +
        linMat(latent, dim, trunk) + linMat(dim, latent, trunk) +
        @as(u64, cfg.moe.num_experts) * dim * 2 + @as(u64, cfg.moe.num_experts) * 4 +
        (dim * 2 + latent) * 2 + cfg.wide_residual.num_residuals * 4 * 2;
    w += n_moe * moe_w;
    if (mtp_enabled) {
        w += linMat(dim, 2 * dim, trunk) + mqa_w + moe_w + dim * 3 * 2;
    }

    // Replace the default MXFP4 w1 and hybrid w2 charge once per declared MoE.
    if (profile.w1.len != 0) {
        const expert = struct {
            fn bytes(rows: u64, cols: u64, k: u64) u64 {
                return if (k == 0) rows * (cols / 2 + cols / 32) else rows * cols * k / 8 + (rows + cols) * 2;
            }
        }.bytes;
        for (cfg.layers, 0..) |layer, i| {
            if (layer.ffn != .moe) continue;
            const lh: u64 = cfg.moe.hiddenDimForLayer(layer.ckpt_index);
            w = w - exp_w + loc_E * (expert(lh, latent, profile.w1[i]) + expert(latent, lh, if (profile.w2[i]) 3 else 0));
        }
        if (mtp_enabled) w = w - exp_w + loc_E * (expert(hidden_e, latent, profile.mtp_k) + expert(latent, hidden_e, if (profile.mtp_w2) 3 else 0));
    }

    // KV pools (FP8 K + FP32 ks + FP8 V + FP32 vs = 2*hd + 8 B/tok/layer)
    // Plus DSA Lightning Indexer FP8 k_idx + FP32 ks_idx (dsa.head_dim + 4 = 132 B/tok/layer) when long-context or hybrid.
    const ns: u64 = num_slots;
    const ms: u64 = max_seq;
    const attention_layers: u64 = n_mqa + (if (mtp_enabled) @as(u64, 1) else 0);
    const idx_kv_per_tok: u64 = if (exl3_hybrid or max_seq > cfg.dsa.topk) (@as(u64, cfg.dsa.head_dim) + 4) else 0;
    const kv_layers = localPools(profile.kv_shard, tp.rank, n_mqa) + @as(u64, @intFromBool(mtp_enabled));
    const kv_tokens: u64 = if (profile.shared_kv) ms else ns * ms;
    const kv: u64 = kv_layers * kv_tokens * (2 * hd + 8 + idx_kv_per_tok);

    // GDP pools + prefix snaps + activation scratch buffers
    const mb: u64 = max_prefill_chunk;
    const s_bytes: u64 = loc_gdp_qk * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4;
    const conv_bytes: u64 = (q_dim + k_dim + v_dim) * 3 * 2;
    var rt: u64 = n_gdp * ns * (s_bytes + conv_bytes) * 2; // live pools + prefix snaps
    const snap_size = n_gdp * (s_bytes + conv_bytes) + dim * 2;
    const points = @import("cuda_prefix.zig").extraStates(true, snap_size, ns, ms, profile.prefix_stride);
    rt += ns * (dim * 2 + points * snap_size);
    if (profile.idle_cache) {
        const idle = @import("retire.zig").Layout{ .kv_rows = attention_layers, .hd = hd, .idx = cfg.dsa.head_dim, .state = snap_size };
        rt += idle.total();
    }
    rt += mb * (cfg.wide_residual.num_residuals * dim * 4 + dim * 16 + (dim + latent) * 2 +
        @max(loc_dense_h, loc_shared_h) * 2 + (q_dim + k_dim + v_dim) * 4 + o_dim * 6 +
        loc_mqa_h * hd * 4 + @as(u64, cfg.moe.num_experts) * 4 +
        @as(u64, cfg.moe.num_experts_per_tok) * hidden_e * 2 + latent * 8);
    if (exl3_hybrid) {
        const max_exl3_k: u64 = @max(2 * dim, loc_dense_h, loc_shared_h, loc_mqa_h * hd, hidden_e, cfg.moe.num_experts_per_tok * latent);
        rt += mb * max_exl3_k * 2; // exl3_xh F16 rotation scratch
        const split_rows = if (mtp_enabled) max_verify_rows else solo_verify_rows;
        rt += 8 * split_rows * 8192 * 4 + 4096 * 4; // split-K partials and counters
    }
    const logits_rows = @max(ns, if (mtp_enabled) max_verify_rows else solo_verify_rows);
    rt += logits_rows * @as(u64, cfg.vocab_size) * 2 * (if (tp.isDistributed()) @as(u64, 3) else 1);
    if (mtp_enabled) {
        rt += n_gdp * (max_verify_rows * (s_bytes + conv_bytes) + 64) + max_verify_rows * @as(u64, cfg.vocab_size) * 2 + MAX_SHARED_MTP_BYTES + mb * dim * 12;
    }

    if (idx_kv_per_tok != 0) {
        const idx: u64 = cfg.dsa.head_dim;
        const heads: u64 = cfg.dsa.n_heads;
        rt += @as(u64, profile.astra.tile) * ms * 4 + mb * (dim * 2 + idx * heads * 2 + idx * 4 + heads * 4 + @as(u64, cfg.dsa.topk) * 4);
        w += attention_layers * (linMat(idx * heads, dim, trunk) + 2 * (dim * 2 + idx * dim + idx * 2 + heads * dim));
    }
    // One query bank for the other rank. Keep all projection and indexer weights budgeted.
    // Also allow for four extra short verification graphs at two/three clients.
    if (profile.kv_shard) rt += mb * loc_mqa_h * hd * 2 + (256 << 20);
    // Graph executables at depths 1..3, including greedy draft chains.
    if (ns == 4 and mtp_enabled) rt += (2560 << 20);
    // One layer, one slot, no persistent copy. Include the zero slot IDs.
    if (profile.prefill_stage) rt += ms * (2 * hd + 8 + idx_kv_per_tok) + mb * 4;
    // P25 allocates a send and a receive packet with 256-byte alignment.
    if (profile.fp8_reduce) rt += 2 * (((mb * (dim + latent) / 2) * 33 / 32 + 255) & ~@as(u64, 255));
    if (profile.hessians) rt += (n_moe + 1) * latent * latent * 4;
    if (profile.exl3_prefill_dequant) rt += 96 * 1024 * 1024;
    rt += profile.astra.cacheBytes();
    const cols: u64 = @max(2 * dim, loc_dense_h);
    rt += 32 * 1024 * 1024 + mb * (cols + 4);
    if (profile.astra.overlap != 0) {
        const route_k = @max(cols, latent * cfg.moe.num_experts_per_tok);
        rt += 128 * 1024 * 1024 + mb * (3 * route_k + 4);
    }
    const total = w + kv + rt + reserve_bytes;
    return .{
        .weight_bytes = w,
        .kv_bytes = kv,
        .runtime_buffer_bytes = rt,
        .reserve_bytes = reserve_bytes,
        .total_bytes = total,
        .host_ram_bytes = host_ram_bytes,
    };
}

pub fn checkMemoryBudget(b: MemoryBudget) !void {
    if (!b.fits()) return error.InsufficientMemoryBudget;
}

/// Slices a contiguous raw tensor buffer according to `rule` and `tp` into `out_buf`.
/// Returns `{ slice, local_n, local_k }` where `elem_bytes` is the byte size per element (2 for BF16, 4 for F32).
pub const SlicedTensor = struct {
    bytes: []const u8,
    n: usize,
    k: usize,
};

pub fn sliceTensorBytes(
    a: std.mem.Allocator,
    scratch: *std.ArrayList(u8),
    raw: []const u8,
    shape: []const usize,
    elem_bytes: usize,
    rule: ShardRule,
    tp: TpConfig,
) !SlicedTensor {
    const n: usize = if (shape.len >= 1) shape[0] else 1;
    const k: usize = if (shape.len >= 2) shape[1] else 1;
    var tail: usize = 1;
    if (shape.len > 2) {
        for (shape[2..]) |d| tail *= d;
    }
    const expected_bytes = n * k * tail * elem_bytes;
    if (raw.len != expected_bytes) return error.BadTensorByteLen;

    if (!tp.isDistributed() or rule == .replicated) {
        return .{ .bytes = raw, .n = n, .k = k };
    }

    switch (rule) {
        .replicated => unreachable,
        .row_slice => {
            if (n % tp.size != 0) return error.BadTpSplit;
            const loc_n = n / tp.size;
            const row_bytes = k * tail * elem_bytes;
            const start = @as(usize, tp.rank) * loc_n * row_bytes;
            const len = loc_n * row_bytes;
            return .{ .bytes = raw[start .. start + len], .n = loc_n, .k = k };
        },
        .col_slice => {
            if (shape.len != 2) return error.BadTpColSliceRank;
            if (k % tp.size != 0) return error.BadTpSplit;
            const loc_k = k / tp.size;
            const src_row_bytes = k * elem_bytes;
            const dst_row_bytes = loc_k * elem_bytes;
            const col_off_bytes = @as(usize, tp.rank) * dst_row_bytes;
            const out_len = n * dst_row_bytes;
            try scratch.resize(a, out_len);
            for (0..n) |r| {
                const src = raw[r * src_row_bytes + col_off_bytes ..][0..dst_row_bytes];
                @memcpy(scratch.items[r * dst_row_bytes ..][0..dst_row_bytes], src);
            }
            return .{ .bytes = scratch.items[0..out_len], .n = n, .k = loc_k };
        },
    }
}

pub const SlicedExl3Trellis = struct {
    bytes: []const u8,
    k_tiles: usize,
    n_tiles: usize,
    k_bits: u8,
};

/// Slices an EXL3 trellis tensor `I16 [K_tiles, N_tiles, K_bits*16]` across TP ranks.
/// Enforces Hadamard-128 alignment (`local_tiles % 8 == 0`) so block-diagonal H_128 is never split.
/// - `row_slice` (output N sharding): slices axis 1 (`N_tiles`).
/// - `col_slice` (input K sharding): slices axis 0 (`K_tiles`).
pub fn sliceExl3TrellisBytes(
    a: std.mem.Allocator,
    scratch: *std.ArrayList(u8),
    raw: []const u8,
    shape: []const usize,
    rule: ShardRule,
    tp: TpConfig,
) !SlicedExl3Trellis {
    if (shape.len != 3) return error.BadExl3TrellisRank;
    const k_tiles = shape[0];
    const n_tiles = shape[1];
    const tile_i16s = shape[2];
    if (tile_i16s % 16 != 0) return error.BadExl3TrellisBits;
    const k_bits_usize = tile_i16s / 16;
    if (k_bits_usize != 3 and k_bits_usize != 4 and k_bits_usize != 5 and k_bits_usize != 6 and k_bits_usize != 8) return error.UnsupportedExl3Bits;
    const tile_bytes = tile_i16s * 2;
    if (raw.len != k_tiles * n_tiles * tile_bytes) return error.BadTensorByteLen;

    if (!tp.isDistributed() or rule == .replicated) {
        return .{ .bytes = raw, .k_tiles = k_tiles, .n_tiles = n_tiles, .k_bits = @intCast(k_bits_usize) };
    }

    switch (rule) {
        .replicated => unreachable,
        .col_slice => {
            if (k_tiles % tp.size != 0) return error.BadTpSplit;
            const loc_kt = k_tiles / tp.size;
            if (loc_kt % 8 != 0) return error.BadExl3HadamardAlign;
            const row_bytes = n_tiles * tile_bytes;
            const start = @as(usize, tp.rank) * loc_kt * row_bytes;
            const len = loc_kt * row_bytes;
            return .{ .bytes = raw[start .. start + len], .k_tiles = loc_kt, .n_tiles = n_tiles, .k_bits = @intCast(k_bits_usize) };
        },
        .row_slice => {
            if (n_tiles % tp.size != 0) return error.BadTpSplit;
            const loc_nt = n_tiles / tp.size;
            if (loc_nt % 8 != 0) return error.BadExl3HadamardAlign;
            const src_row_bytes = n_tiles * tile_bytes;
            const dst_row_bytes = loc_nt * tile_bytes;
            const col_off_bytes = @as(usize, tp.rank) * dst_row_bytes;
            const out_len = k_tiles * dst_row_bytes;
            try scratch.resize(a, out_len);
            for (0..k_tiles) |kt| {
                const src = raw[kt * src_row_bytes + col_off_bytes ..][0..dst_row_bytes];
                @memcpy(scratch.items[kt * dst_row_bytes ..][0..dst_row_bytes], src);
            }
            return .{ .bytes = scratch.items[0..out_len], .k_tiles = k_tiles, .n_tiles = loc_nt, .k_bits = @intCast(k_bits_usize) };
        },
    }
}

/// Applies an offline K3 zero-column bitmask (LSB-first, 1 bit per input col) to F16 `suh` in-place.
/// Whenever bit `c == 1` (dead column in native MXFP4), zeroes `suh[c] = 0x0000` (+0.0 in FP16)
/// BEFORE FWHT-128 rotation, exact-cancelling K3 dead-column quantization noise at zero runtime cost.
pub fn applyK3ZeroColMask(suh_f16_bytes: []u8, mask_u8: []const u8) !usize {
    if (suh_f16_bytes.len != mask_u8.len * 8 * 2) return error.BadK3MaskLen;
    var zeroed: usize = 0;
    for (mask_u8, 0..) |byte, bi| {
        if (byte == 0) continue;
        var bit: u3 = 0;
        while (true) : (bit += 1) {
            if (((byte >> bit) & 1) != 0) {
                const c = bi * 8 + @as(usize, bit);
                suh_f16_bytes[c * 2] = 0;
                suh_f16_bytes[c * 2 + 1] = 0;
                zeroed += 1;
            }
            if (bit == 7) break;
        }
    }
    return zeroed;
}

fn refClampedRelu2(x: f32) f32 {
    const c = 16.0 * std.math.tanh(x / 16.0);
    if (c <= 0.0) return 0.0;
    return c * c;
}

fn refRmsNorm(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
    var sq: f32 = 0.0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w, out) |v, wi, *o| o.* = v * inv * wi;
}

test "tp_plan: Flash 422B TP=2 geometry and expert ownership" {
    const a = std.testing.allocator;
    const flash =
        \\{"dim":5632,"n_layers":92,"head_dim":256,"hidden_dim":22528,"n_heads":32,"n_kv_heads":1,
        \\"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
        \\"squared_relu_tanh_clamp_scale":16.0,
        \\"gdp":{"n_qk_heads":40,"n_v_heads":40,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3,"decay":{"lower_bound":-20.0}},
        \\"dsa":{"topk":2048,"n_heads":8,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":true},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":7168,"num_shared_experts":1,"expert_latent_dim":1536,"router_bias_space":"logit"},
        \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        \\"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true}}
    ;
    var cfg = try Config.parse(a, flash);
    defer cfg.deinit(a);

    const r0 = TpConfig{ .rank = 0, .size = 2 };
    const r1 = TpConfig{ .rank = 1, .size = 2 };
    try r0.validate(&cfg);
    try r1.validate(&cfg);

    try std.testing.expectEqual(@as(u32, 131072), r0.localVocab(&cfg));
    try std.testing.expectEqual(@as(u32, 0), r0.vocabOffset(&cfg));
    try std.testing.expectEqual(@as(u32, 131072), r1.vocabOffset(&cfg));
    // Flash 32 Q heads split into 16/rank -> matches 16x256 Tensor Core MQA kernel natively!
    try std.testing.expectEqual(@as(u32, 16), r0.localMqaHeads(&cfg));
    try std.testing.expectEqual(@as(u32, 20), r0.localGdpQkHeads(&cfg));
    try std.testing.expectEqual(@as(u32, 11264), r0.localDenseHidden(&cfg));
    try std.testing.expectEqual(@as(u32, 3584), r0.localSharedHidden(&cfg));
    try std.testing.expectEqual(@as(u32, 256), r0.localExperts(&cfg));

    try std.testing.expectEqual(@as(?usize, 0), r0.localExpertIndex(&cfg, 0));
    try std.testing.expectEqual(@as(?usize, 255), r0.localExpertIndex(&cfg, 255));
    try std.testing.expectEqual(@as(?usize, null), r0.localExpertIndex(&cfg, 256));
    try std.testing.expectEqual(@as(?usize, null), r1.localExpertIndex(&cfg, 255));
    try std.testing.expectEqual(@as(?usize, 0), r1.localExpertIndex(&cfg, 256));
    try std.testing.expectEqual(@as(?usize, 255), r1.localExpertIndex(&cfg, 511));

    // Pre-allocation memory budget guard: 8x512K default MUST be rejected on 121 GiB Spark!
    const host_121_gib: u64 = 121 * (@as(u64, 1) << 30);
    const reserve_10_gib: u64 = 10 * (@as(u64, 1) << 30);
    const oom_budget = estimateRankMemoryBytes(&cfg, r0, 524288, 8, true, 4096, host_121_gib, reserve_10_gib);
    try std.testing.expect(!oom_budget.fits());
    try std.testing.expectError(error.InsufficientMemoryBudget, checkMemoryBudget(oom_budget));
    // Verify 8x512K FP8+MXFP4 without OS reserve exceeds 121 GiB (audit measured 141.2 GiB).
    try std.testing.expect(oom_budget.weight_bytes + oom_budget.kv_bytes + oom_budget.runtime_buffer_bytes > host_121_gib);
    // Reassign only the backbone KV. MTP, all weights and startup reserve survive.
    for ([_]TpConfig{ r0, r1 }) |rank| {
        const plain = estimateRankMemoryProfile(&cfg, rank, 1048576, 4, true, true, 6144, host_121_gib, reserve_10_gib, .{});
        const split = estimateRankMemoryProfile(&cfg, rank, 1048576, 4, true, true, 6144, host_121_gib, reserve_10_gib, .{ .kv_shard = true });
        const stage = estimateRankMemoryProfile(&cfg, rank, 1048576, 4, true, true, 6144, host_121_gib, reserve_10_gib, .{ .kv_shard = true, .prefill_stage = true });
        try std.testing.expectEqual(split.runtime_buffer_bytes + 1048576 * 652 + 6144 * 4, stage.runtime_buffer_bytes);
        try std.testing.expectEqual(split.kv_bytes, stage.kv_bytes);
        try std.testing.expectEqual(reserve_10_gib, stage.reserve_bytes);
        try std.testing.expectEqual(plain.weight_bytes, split.weight_bytes);
        try std.testing.expectEqual(plain.reserve_bytes, split.reserve_bytes);
        try std.testing.expectEqual(plain.runtime_buffer_bytes + 6144 * 16 * 256 * 2 + (256 << 20), split.runtime_buffer_bytes);
        const bytes_per_layer: u64 = @as(u64, 4) * 1048576 * (2 * 256 + 8 + 128 + 4);
        try std.testing.expectEqual(bytes_per_layer * (localPools(true, rank.rank, cfg.countKind(.sparse_mqa)) + 1), split.kv_bytes);
    }
    // Disabling MTP saves > 2.5 GiB of experts + snaps/KV.
    const no_mtp = estimateRankMemoryBytes(&cfg, r0, 2048, 1, false, 4096, host_121_gib, 0);
    const with_mtp = estimateRankMemoryBytes(&cfg, r0, 2048, 1, true, 4096, host_121_gib, 0);
    try std.testing.expect(with_mtp.weight_bytes > no_mtp.weight_bytes + (2 * (@as(u64, 1) << 30)));
}

test "tp_plan: row_slice and col_slice exactness and TP=2 vs TP=1 matmul/MoE equivalence" {
    const a = std.testing.allocator;
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(a);

    // 1. Dense FFN: W1[8, 4] (row_slice) -> clampedRelu2 -> W2[4, 8] (col_slice) + AllReduce == TP=1
    const D = 4;
    const H = 8;
    const x = [D]f32{ 0.5, -0.3, 0.8, 0.2 };
    var w1: [H * D]f32 = undefined;
    var w2: [D * H]f32 = undefined;
    for (&w1, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.7) * 0.4;
    for (&w2, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i + 3)) * 0.5) * 0.3;

    // TP=1 reference
    var ref_inter: [H]f32 = undefined;
    for (0..H) |r| {
        var acc: f32 = 0.0;
        for (0..D) |c| acc += w1[r * D + c] * x[c];
        ref_inter[r] = refClampedRelu2(acc);
    }
    var ref_out: [D]f32 = @splat(0.0);
    for (0..D) |r| {
        var acc: f32 = 0.0;
        for (0..H) |c| acc += w2[r * H + c] * ref_inter[c];
        ref_out[r] = acc;
    }

    // TP=2 simulation using sliceTensorBytes
    var tp2_out: [D]f32 = @splat(0.0);
    for ([_]u32{ 0, 1 }) |rank| {
        const tp = TpConfig{ .rank = rank, .size = 2 };
        const s1 = try sliceTensorBytes(a, &scratch, std.mem.sliceAsBytes(&w1), &.{ H, D }, 4, .row_slice, tp);
        const w1_loc: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, s1.bytes));
        var loc_inter: [H / 2]f32 = undefined;
        for (0..s1.n) |r| {
            var acc: f32 = 0.0;
            for (0..s1.k) |c| acc += w1_loc[r * s1.k + c] * x[c];
            loc_inter[r] = refClampedRelu2(acc);
        }
        const s2 = try sliceTensorBytes(a, &scratch, std.mem.sliceAsBytes(&w2), &.{ D, H }, 4, .col_slice, tp);
        const w2_loc: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, s2.bytes));
        for (0..s2.n) |r| {
            var acc: f32 = 0.0;
            for (0..s2.k) |c| acc += w2_loc[r * s2.k + c] * loc_inter[c];
            tp2_out[r] += acc; // AllReduce sum
        }
    }
    for (ref_out, tp2_out) |r, t| try std.testing.expectApproxEqAbs(r, t, 1e-6);

    // 2. Shortcut Latent MoE with fused [shared_out | latent_out] AllReduce BEFORE expert_norm:
    //    Test both balanced routing AND skewed routing (all active experts on rank 1 -> rank 0 gets 0 experts!).
    const L = 4;
    const E = 8;
    const expert_norm_w = [L]f32{ 1.1, 0.9, 1.05, 0.95 };
    const latent_in = [L]f32{ 0.4, -0.2, 0.6, 0.1 };
    var exp_w: [E][L]f32 = undefined;
    for (0..E) |e| {
        for (0..L) |j| exp_w[e][j] = @sin(@as(f32, @floatFromInt(e * 7 + j + 1))) * 0.5;
    }

    const cases = [_][3]usize{
        .{ 1, 5, 6 }, // mixed across rank 0 (e=1) and rank 1 (e=5,6)
        .{ 4, 5, 7 }, // ALL on rank 1 (rank 0 gets 0 experts!)
        .{ 0, 2, 3 }, // ALL on rank 0 (rank 1 gets 0 experts!)
    };
    const wts = [3]f32{ 1.2, 1.0, 0.96 };

    for (cases) |active_e| {
        var ref_lat: [L]f32 = @splat(0.0);
        for (active_e, wts) |e, wt| {
            for (0..L) |j| ref_lat[j] += wt * exp_w[e][j] * latent_in[j];
        }
        var ref_norm: [L]f32 = undefined;
        refRmsNorm(&ref_lat, &expert_norm_w, &ref_norm, 1e-5);

        // TP=2: each rank accumulates ONLY its owned experts, then AllReduce sums BEFORE RMSNorm!
        var r0_buf: [D + L]f32 = @splat(0.0);
        var r1_buf: [D + L]f32 = @splat(0.0);
        for (active_e, wts) |e, wt| {
            if (e < E / 2) {
                for (0..L) |j| r0_buf[D + j] += wt * exp_w[e][j] * latent_in[j];
            } else {
                for (0..L) |j| r1_buf[D + j] += wt * exp_w[e][j] * latent_in[j];
            }
        }
        // Single fused AllReduce on [shared_out (D) | latent_out (L)]
        var fused_sum: [D + L]f32 = undefined;
        for (0..D + L) |i| fused_sum[i] = r0_buf[i] + r1_buf[i];
        var tp2_norm: [L]f32 = undefined;
        refRmsNorm(fused_sum[D .. D + L], &expert_norm_w, &tp2_norm, 1e-5);

        for (ref_norm, tp2_norm) |r, t| try std.testing.expectApproxEqAbs(r, t, 1e-6);
    }

    // 3. Vocab-parallel distributed argmax with deterministic lower-ID tie-breaking
    const vals_r0 = [2]f32{ 3.5, 2.0 };
    const ids_r0 = [2]i32{ 42, 100 };
    const vals_r1 = [2]f32{ 3.5, 4.1 };
    const ids_r1 = [2]i32{ 131100, 131200 };
    for (0..2) |b| {
        const best_id = if (vals_r1[b] > vals_r0[b] or (vals_r1[b] == vals_r0[b] and ids_r1[b] < ids_r0[b])) ids_r1[b] else ids_r0[b];
        if (b == 0) try std.testing.expectEqual(@as(i32, 42), best_id); // tie breaks to lower ID
        if (b == 1) try std.testing.expectEqual(@as(i32, 131200), best_id);
    }
}

test "tp_plan: EXL3 mul1 trellis TP=2 slicing, K3 zero-col mask, and hybrid memory budget" {
    const a = std.testing.allocator;
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(a);

    // 1. Trellis [K_tiles=16, N_tiles=16, K_bits*16=96] (K=256, N=256, K_bits=6 -> 192 bytes/tile)
    const kt: usize = 16;
    const nt: usize = 16;
    const tile_i16s: usize = 96; // K=6
    const tile_bytes: usize = tile_i16s * 2;
    const raw = try a.alloc(u8, kt * nt * tile_bytes);
    defer a.free(raw);
    for (0..kt) |ki| {
        for (0..nt) |ni| {
            const off = (ki * nt + ni) * tile_bytes;
            raw[off] = @intCast(ki);
            raw[off + 1] = @intCast(ni);
            @memset(raw[off + 2 .. off + tile_bytes], @intCast((ki * 17 + ni) & 0xff));
        }
    }
    const shape = [_]usize{ kt, nt, tile_i16s };
    const r0 = TpConfig{ .rank = 0, .size = 2 };
    const r1 = TpConfig{ .rank = 1, .size = 2 };

    // row_slice (output N split -> axis 1)
    const rs0 = try sliceExl3TrellisBytes(a, &scratch, raw, &shape, .row_slice, r0);
    try std.testing.expectEqual(@as(usize, 16), rs0.k_tiles);
    try std.testing.expectEqual(@as(usize, 8), rs0.n_tiles);
    try std.testing.expectEqual(@as(u8, 6), rs0.k_bits);
    try std.testing.expectEqual(@as(u8, 3), rs0.bytes[(3 * 8 + 5) * tile_bytes]);
    try std.testing.expectEqual(@as(u8, 5), rs0.bytes[(3 * 8 + 5) * tile_bytes + 1]);

    const rs1 = try sliceExl3TrellisBytes(a, &scratch, raw, &shape, .row_slice, r1);
    try std.testing.expectEqual(@as(u8, 3), rs1.bytes[(3 * 8 + 5) * tile_bytes]);
    try std.testing.expectEqual(@as(u8, 13), rs1.bytes[(3 * 8 + 5) * tile_bytes + 1]);

    // col_slice (input K split -> axis 0)
    const cs1 = try sliceExl3TrellisBytes(a, &scratch, raw, &shape, .col_slice, r1);
    try std.testing.expectEqual(@as(usize, 8), cs1.k_tiles);
    try std.testing.expectEqual(@as(usize, 16), cs1.n_tiles);
    try std.testing.expectEqual(@as(u8, 10), cs1.bytes[(2 * 16 + 7) * tile_bytes]);
    try std.testing.expectEqual(@as(u8, 7), cs1.bytes[(2 * 16 + 7) * tile_bytes + 1]);

    // Hadamard-128 misalignment must be rejected (N_tiles=8 -> loc_nt=4 not divisible by 8)
    const bad_shape = [_]usize{ 16, 8, 96 };
    try std.testing.expectError(
        error.BadExl3HadamardAlign,
        sliceExl3TrellisBytes(a, &scratch, raw[0 .. 16 * 8 * tile_bytes], &bad_shape, .row_slice, r0),
    );

    // 2. K3 zero-column bitmask (LSB-first): bit 0, bit 7, bit 9 set
    var suh: [16 * 2]u8 = undefined;
    for (0..16) |c| {
        suh[c * 2] = 0x00;
        suh[c * 2 + 1] = 0x3c; // +1.0 in FP16
    }
    const mask = [_]u8{ 0b1000_0001, 0b0000_0010 };
    const zeroed = try applyK3ZeroColMask(&suh, &mask);
    try std.testing.expectEqual(@as(usize, 3), zeroed);
    for (0..16) |c| {
        const is_zero = (suh[c * 2] == 0 and suh[c * 2 + 1] == 0);
        try std.testing.expectEqual(c == 0 or c == 7 or c == 9, is_zero);
    }

    // 3. EXL3 hybrid memory budget on Flash 422B TP=2: 1x256K fits comfortably on 121 GiB Spark!
    const flash =
        \\{"dim":5632,"n_layers":92,"head_dim":256,"hidden_dim":22528,"n_heads":32,"n_kv_heads":1,
        \\"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
        \\"squared_relu_tanh_clamp_scale":16.0,
        \\"gdp":{"n_qk_heads":40,"n_v_heads":40,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3,"decay":{"lower_bound":-20.0}},
        \\"dsa":{"topk":2048,"n_heads":8,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":true},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":7168,"num_shared_experts":1,"expert_latent_dim":1536,"router_bias_space":"logit"},
        \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        \\"mtp":{"n_layers":1,"depth":3,"is_moe":true,"dsa":{"fp8_kv_cache":false}}}
    ;
    var cfg = try Config.parse(a, flash);
    defer cfg.deinit(a);
    const host_121: u64 = 121 * (@as(u64, 1) << 30);
    const res_10: u64 = 10 * (@as(u64, 1) << 30);
    const b_exl3_256k = estimateRankMemoryBytesMode(&cfg, r0, 262144, 1, false, true, 4096, host_121, res_10);
    try std.testing.expect(b_exl3_256k.fits());
    // EXL3 hybrid weights must be < 96 GiB/rank (vs ~109 GiB raw FP8+MXFP4)
    try std.testing.expect(b_exl3_256k.weight_bytes < 96 * (@as(u64, 1) << 30));
}
