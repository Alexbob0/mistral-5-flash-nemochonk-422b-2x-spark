// Modified for Q6 on 2026-12-20.
// Modified for Q5 on 2026-12-20.
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! Mistral 5 built-in MTP-3 speculative drafter, batched verify, and GDP snapshot rollback.
const std = @import("std");
const copy = @import("verified_copy.zig");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const types = @import("cuda_types.zig");
const tp_plan = @import("tp_plan.zig");
const CUdeviceptr = cuda_api.CUdeviceptr;

pub const MTP_DEPTH: usize = 4;
pub const VERIFY_K: usize = MTP_DEPTH + 1;
pub const NGRAM_MAX_DRAFT: usize = tp_plan.solo_verify_rows - 1;
pub const NGRAM_VERIFY_K: usize = NGRAM_MAX_DRAFT + 1;
pub const MAX_VERIFY_SEQS: usize = 4;
pub const MAX_SHARED_DRAFTS: usize = MTP_DEPTH;
pub const CATCHUP_MAX: usize = copy.rows;
comptime {
    if (MAX_VERIFY_SEQS * (MAX_SHARED_DRAFTS + 1) > tp_plan.max_verify_rows)
        @compileError("Shared MTP chain exceeds verification arena");
}
pub const LM_ARGMAX_PARTS: i32 = 256;

// Shared rounds use linear draft chains, bounded by the actual twenty-four-row
// verification arena (including one target row per sequence).
pub fn sharedDepth(seqs: usize, cap: usize) usize {
    if (seqs < 2 or seqs > MAX_VERIFY_SEQS or cap == 0) return 0;
    return @min(cap, MAX_SHARED_DRAFTS, tp_plan.max_verify_rows / seqs -| 1);
}

// All target positions (including the last proposed token) must remain
// below topk. No score selection is needed when all causal keys fit.
pub fn sharedShort(positions: []const i32, depth: usize, topk: u32) bool {
    for (positions) |pos| {
        if (pos < 1 or @as(u64, @intCast(pos)) + depth >= topk) return false;
    }
    return positions.len != 0;
}

test "shared short window excludes threshold crossings and mixed long slots" {
    try std.testing.expect(sharedShort(&.{ 10, 2045, 21, 54 }, 2, 2048));
    try std.testing.expect(!sharedShort(&.{ 10, 2045, 21, 54 }, 3, 2048));
    try std.testing.expect(!sharedShort(&.{ 10, 21, 8192, 54 }, 1, 2048));
    try std.testing.expect(!sharedShort(&.{}, 1, 2048));
}

pub const SharedWire = extern struct {
    slots: [MAX_VERIFY_SEQS]i32,
    tokens: [MAX_VERIFY_SEQS]i32,
    positions: [MAX_VERIFY_SEQS]i32,
    temps: [MAX_VERIFY_SEQS]f32,
    top_ps: [MAX_VERIFY_SEQS]f32,
    min_ps: [MAX_VERIFY_SEQS]f32,
    seeds: [MAX_VERIFY_SEQS]u64,
};

pub fn validateShared(wire: *const SharedWire, seqs: usize, depth: usize, cap: usize, num_slots: usize, max_seq: u32, vocab: u32) !bool {
    if (depth == 0 or depth > sharedDepth(seqs, cap)) return error.VerifyBatchTooLarge;
    var greedy = true;
    for (0..seqs) |i| {
        const sl = wire.slots[i];
        if (sl < 0 or @as(usize, @intCast(sl)) >= num_slots) return error.InvalidDraft;
        for (wire.slots[0..i]) |previous| if (previous == sl) return error.InvalidDraft;
        if (wire.positions[i] < 1 or @as(u64, @intCast(wire.positions[i])) + depth >= max_seq) return error.InvalidDraft;
        if (wire.tokens[i] < 0 or @as(u32, @intCast(wire.tokens[i])) >= vocab) return error.InvalidDraft;
        if (!std.math.isFinite(wire.temps[i]) or !std.math.isFinite(wire.top_ps[i]) or !std.math.isFinite(wire.min_ps[i])) return error.InvalidDraft;
        if (wire.temps[i] > 0) {
            greedy = false;
            if (wire.top_ps[i] <= 0 or wire.top_ps[i] > 1) return error.InvalidDraft;
        }
    }
    return greedy;
}

test "shared linear windows respect verification arena and unique slots" {
    try std.testing.expectEqual(@as(usize, 0), sharedDepth(1, 3));
    try std.testing.expectEqual(@as(usize, 3), sharedDepth(2, 3));
    for (2..5) |n| try std.testing.expectEqual(@as(usize, 4), sharedDepth(n, 4));
    try std.testing.expectEqual(@as(usize, 4), sharedDepth(2, 7));
    try std.testing.expectEqual(@as(usize, 3), sharedDepth(3, 3));
    try std.testing.expectEqual(@as(usize, 3), sharedDepth(4, 3));
    try std.testing.expectEqual(@as(usize, 2), sharedDepth(4, 2));
    try std.testing.expectEqual(@as(usize, 1), sharedDepth(4, 1));
    try std.testing.expectEqual(@as(usize, 8), NGRAM_VERIFY_K);
    try std.testing.expectEqual(@as(usize, 24), CATCHUP_MAX);
    try std.testing.expectEqual(@as(usize, 24), tp_plan.max_verify_rows);
    try std.testing.expectEqual(@as(usize, 1), sharedDepth(2, 1));
    try std.testing.expectEqual(@as(usize, 0), sharedDepth(4, 0));
    var wire: SharedWire = std.mem.zeroes(SharedWire);
    wire.slots = .{ 2, 0, 3, 1 };
    wire.positions = .{ 10, 2048, 524284, 3 };
    wire.temps = @splat(1);
    wire.top_ps = .{ 0.95, 0.9, 1, 0.7 };
    try std.testing.expect(!try validateShared(&wire, 4, 3, 3, 4, 524288, 262144));
    try std.testing.expect(!try validateShared(&wire, 4, 2, 2, 4, 524288, 262144));
    try std.testing.expect(!try validateShared(&wire, 4, 1, 3, 4, 524288, 262144));
    try std.testing.expectError(error.VerifyBatchTooLarge, validateShared(&wire, 4, 0, 3, 4, 524288, 262144));
    try std.testing.expectError(error.VerifyBatchTooLarge, validateShared(&wire, 4, 4, 3, 4, 524288, 262144));
    wire.temps = @splat(0);
    try std.testing.expect(try validateShared(&wire, 4, 2, 3, 4, 524288, 262144));
    wire.temps[3] = 0.6;
    try std.testing.expect(!try validateShared(&wire, 4, 2, 3, 4, 524288, 262144));
    wire.top_ps[3] = 0;
    try std.testing.expectError(error.InvalidDraft, validateShared(&wire, 4, 2, 3, 4, 524288, 262144));
    wire.top_ps[3] = 1;
    wire.positions[2] = 524285;
    try std.testing.expectError(error.InvalidDraft, validateShared(&wire, 4, 3, 3, 4, 524288, 262144));
    wire.positions[2] = 10;
    wire.slots[3] = 2;
    try std.testing.expectError(error.InvalidDraft, validateShared(&wire, 4, 3, 3, 4, 524288, 262144));
}

pub const MtpWeights = struct {
    linear: types.Fp8Linear = .{},
    norm: CUdeviceptr = 0,
    norm_e: CUdeviceptr = 0,
    norm_h: CUdeviceptr = 0,
    attn_norm: CUdeviceptr = 0,
    mqa: types.SparseMqaWeights = .{},
    ffn_norm: CUdeviceptr = 0,
    moe: types.MoeWeights = .{},
    loaded: bool = false,
};

pub const GdpSnaps = struct {
    s_snaps: CUdeviceptr = 0,
    q_conv_snaps: CUdeviceptr = 0,
    k_conv_snaps: CUdeviceptr = 0,
    v_conv_snaps: CUdeviceptr = 0,
};

pub const MtpRuntime = struct {
    w: MtpWeights = .{},
    kv: types.MqaPool = .{},
    rollback_table: CUdeviceptr = 0,
    snaps: []GdpSnaps = &.{},
    // Per-slot last accepted base hidden state [num_slots, dim] (bf16).
    slot_base_h: CUdeviceptr = 0,
    // Scratch for MTP forward [max_verify_rows, ...].
    concat_in: CUdeviceptr = 0,
    res_buf: CUdeviceptr = 0,
    attn_norm_buf: CUdeviceptr = 0,
    h_cur: CUdeviceptr = 0,
    h_next: CUdeviceptr = 0,
    // Saved base hidden states from a verify pass [max_verify_rows, dim] (bf16).
    verify_base_h: CUdeviceptr = 0,
    // Fused LM-head partial argmax buffers [max_verify_rows, LM_ARGMAX_PARTS].
    part_vals: CUdeviceptr = 0,
    part_ids: CUdeviceptr = 0,
    part_vals2: CUdeviceptr = 0,
    part_ids2: CUdeviceptr = 0,
    part_sumexp: CUdeviceptr = 0,
    d_conf_id: CUdeviceptr = 0,
    d_conf_prob: CUdeviceptr = 0,
    // Device buffers for MTP step inputs.
    d_mtp_tids: CUdeviceptr = 0,
    d_mtp_slots: CUdeviceptr = 0,
    d_mtp_pos: CUdeviceptr = 0,
    d_mtp_out_ids: CUdeviceptr = 0,
    d_all_drafts: CUdeviceptr = 0,
    draft_logits: CUdeviceptr = 0,
    d_sample_out: CUdeviceptr = 0,
    d_sample_nacc: CUdeviceptr = 0,
    prev_chunk_h: CUdeviceptr = 0,
    // A speculative catch-up can still be queued when the next ordinary decode is submitted.
    verify_inputs: CatchupInputs = .{},
    decode_inputs: CatchupInputs = .{},
};

const CatchupInputs = struct {
    tids: [CATCHUP_MAX]i32 = undefined,
    slots: [CATCHUP_MAX]i32 = undefined,
    pos: [CATCHUP_MAX]i32 = undefined,
};

pub fn resolveMtpTarget(mtp: *MtpRuntime, cfg: *const config_mod.Config, tp: tp_plan.TpConfig, name: []const u8) ?types.Target {
    if (std.mem.endsWith(u8, name, ".qscale_weight")) return null;
    if (types.resolveLinearSuffix(name, "mtp_linear", &mtp.w.linear, .replicated)) |t| {
        mtp.w.loaded = true;
        return t;
    }
    if (std.mem.eql(u8, name, "mtp_norm.weight")) return .{ .alloc_into = .{ .ptr = &mtp.w.norm } };
    if (std.mem.eql(u8, name, "mtp_norm_e.weight")) return .{ .alloc_into = .{ .ptr = &mtp.w.norm_e } };
    if (std.mem.eql(u8, name, "mtp_norm_h.weight")) return .{ .alloc_into = .{ .ptr = &mtp.w.norm_h } };

    if (!std.mem.startsWith(u8, name, "mtp_layers.0.")) return null;
    const sub = name["mtp_layers.0.".len..];

    if (std.mem.startsWith(u8, sub, "experts.")) {
        const erest = sub["experts.".len..];
        const edot = std.mem.indexOfScalar(u8, erest, '.') orelse return null;
        const global_e = @import("expert_scan.zig").canonical(erest[0..edot]) catch return null;
        const e = tp.localExpertIndex(cfg, global_e) orelse return null;
        const esub = erest[edot + 1 ..];
        const hidden_e: usize = cfg.moe.expert_hidden_dim;
        const latent: usize = cfg.moe.expert_latent_dim;
        if (mtp.w.moe.w1_is_exl3) {
            const w1_trellis_bytes: usize = (latent / 16) * (hidden_e / 16) * (@as(usize, mtp.w.moe.w1_k_bits) * 16) * 2;
            if (std.mem.eql(u8, esub, "w1.trellis")) return .{ .checked_copy = .{ .dst = mtp.w.moe.w1_trellis + e * w1_trellis_bytes, .expected_bytes = w1_trellis_bytes, .expected_dtype = "I16", .counter = &mtp.w.moe.w1_trellis_count } };
            if (std.mem.eql(u8, esub, "w1.suh")) return .{ .checked_copy = .{ .dst = mtp.w.moe.w1_suh + e * latent * 2, .expected_bytes = latent * 2, .expected_dtype = "F16", .counter = &mtp.w.moe.w1_suh_count } };
            if (std.mem.eql(u8, esub, "w1.svh")) return .{ .checked_copy = .{ .dst = mtp.w.moe.w1_svh + e * hidden_e * 2, .expected_bytes = hidden_e * 2, .expected_dtype = "F16", .counter = &mtp.w.moe.w1_svh_count } };
            if (std.mem.eql(u8, esub, "w1.mul1")) return .{ .exl3_w2_mul1 = &mtp.w.moe.w1_mul1_count };
        } else {
            if (std.mem.eql(u8, esub, "w1.weight")) return .{ .copy_at = mtp.w.moe.w1_codes + e * hidden_e * (latent / 2) };
            if (std.mem.eql(u8, esub, "w1.weight_scale")) return .{ .copy_at = mtp.w.moe.w1_scales + e * hidden_e * (latent / 32) };
        }
        if (mtp.w.moe.w2_is_exl3) {
            const w2_trellis_bytes: usize = (hidden_e / 16) * (latent / 16) * (3 * 16) * 2;
            if (std.mem.eql(u8, esub, "w2.trellis")) return .{ .checked_copy = .{ .dst = mtp.w.moe.w2_trellis + e * w2_trellis_bytes, .expected_bytes = w2_trellis_bytes, .expected_dtype = "I16", .counter = &mtp.w.moe.w2_trellis_count } };
            if (std.mem.eql(u8, esub, "w2.suh")) return .{ .exl3_w2_suh = .{ .dst = mtp.w.moe.w2_suh + e * hidden_e * 2, .expected_bytes = hidden_e * 2, .expected_dtype = "F16", .counter = &mtp.w.moe.w2_suh_count } };
            if (std.mem.eql(u8, esub, "w2.svh")) return .{ .checked_copy = .{ .dst = mtp.w.moe.w2_svh + e * latent * 2, .expected_bytes = latent * 2, .expected_dtype = "F16", .counter = &mtp.w.moe.w2_svh_count } };
            if (std.mem.eql(u8, esub, "w2.mul1")) return .{ .exl3_w2_mul1 = &mtp.w.moe.w2_mul1_count };
            return null;
        } else {
            if (std.mem.eql(u8, esub, "w2.weight")) return .{ .copy_at = mtp.w.moe.w2_codes + e * latent * (hidden_e / 2) };
            if (std.mem.eql(u8, esub, "w2.weight_scale")) return .{ .copy_at = mtp.w.moe.w2_scales + e * latent * (hidden_e / 32) };
            return null;
        }
    }

    if (std.mem.eql(u8, sub, "attention_norm.weight")) return .{ .alloc_into = .{ .ptr = &mtp.w.attn_norm } };
    if (types.resolveLinearSuffix(sub, "attention.wq", &mtp.w.mqa.wq, .row_slice)) |t| return t;
    if (types.resolveLinearSuffix(sub, "attention.wk", &mtp.w.mqa.wk, .replicated)) |t| return t;
    if (types.resolveLinearSuffix(sub, "attention.wv", &mtp.w.mqa.wv, .replicated)) |t| return t;
    if (types.resolveLinearSuffix(sub, "attention.wo", &mtp.w.mqa.wo, .col_slice)) |t| return t;
    if (types.resolveDsaIndexerSuffix(sub, &mtp.w.mqa.indexer)) |t| return t;
    if (std.mem.eql(u8, sub, "ffn_norm.weight")) return .{ .alloc_into = .{ .ptr = &mtp.w.ffn_norm } };
    if (std.mem.eql(u8, sub, "shortcut_moe_pre_norm.weight")) return .{ .alloc_into = .{ .ptr = &mtp.w.moe.shortcut_pre_norm } };
    if (std.mem.eql(u8, sub, "gate.weight")) return .{ .alloc_into = .{ .ptr = &mtp.w.moe.gate } };
    if (std.mem.eql(u8, sub, "router_biases")) return .{ .alloc_into = .{ .ptr = &mtp.w.moe.router_biases } };
    if (types.resolveLinearSuffix(sub, "routed_expert_down_proj", &mtp.w.moe.down_proj, .replicated)) |t| return t;
    if (std.mem.eql(u8, sub, "routed_expert_norm.weight")) return .{ .alloc_into = .{ .ptr = &mtp.w.moe.expert_norm } };
    if (types.resolveLinearSuffix(sub, "routed_expert_up_proj", &mtp.w.moe.up_proj, .replicated)) |t| return t;
    if (types.resolveLinearSuffix(sub, "shared_experts.w1", &mtp.w.moe.shared_w1, .row_slice)) |t| return t;
    if (types.resolveLinearSuffix(sub, "shared_experts.w2", &mtp.w.moe.shared_w2, .col_slice)) |t| return t;
    return null;
}

pub fn preallocExperts(eng: anytype, w1_exl3_k: u8, w2_is_exl3: bool) !void {
    const cfg = &eng.cfg;
    const E: usize = eng.tp.localExperts(cfg);
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;
    if (w1_exl3_k == 2 or w1_exl3_k == 3) {
        eng.mtp.w.moe.w1_is_exl3 = true;
        eng.mtp.w.moe.w1_k_bits = w1_exl3_k;
        const w1_trellis_bytes: usize = (latent / 16) * (hidden_e / 16) * (@as(usize, w1_exl3_k) * 16) * 2;
        eng.mtp.w.moe.w1_trellis = try eng.trackAlloc(E * w1_trellis_bytes);
        eng.mtp.w.moe.w1_suh = try eng.trackAlloc(E * latent * 2);
        eng.mtp.w.moe.w1_svh = try eng.trackAlloc(E * hidden_e * 2);
    } else {
        eng.mtp.w.moe.w1_codes = try eng.trackAlloc(E * hidden_e * (latent / 2));
        eng.mtp.w.moe.w1_scales = try eng.trackAlloc(E * hidden_e * (latent / 32));
    }
    if (w2_is_exl3) {
        eng.mtp.w.moe.w2_is_exl3 = true;
        const w2_trellis_bytes: usize = (hidden_e / 16) * (latent / 16) * (3 * 16) * 2;
        eng.mtp.w.moe.w2_trellis = try eng.trackAlloc(E * w2_trellis_bytes);
        eng.mtp.w.moe.w2_suh = try eng.trackAlloc(E * hidden_e * 2);
        eng.mtp.w.moe.w2_svh = try eng.trackAlloc(E * latent * 2);
    } else {
        eng.mtp.w.moe.w2_codes = try eng.trackAlloc(E * latent * (hidden_e / 2));
        eng.mtp.w.moe.w2_scales = try eng.trackAlloc(E * latent * (hidden_e / 32));
    }
}

pub fn allocRuntime(eng: anytype) !void {
    const cfg = &eng.cfg;
    const tp = eng.tp;
    const ns: usize = eng.num_slots;
    const max_b: usize = tp_plan.max_verify_rows;
    const max_m: usize = @max(max_b, eng.options.capacity());
    const dim: usize = cfg.dim;
    const loc_gdp_qk: usize = tp.localGdpQkHeads(cfg);
    const loc_gdp_v: usize = tp.localGdpVHeads(cfg);

    const kv_rows: usize = if (eng.kv_pool.enabled) @as(usize, eng.max_seq) else ns * @as(usize, eng.max_seq);
    eng.mtp.kv.k_pool = try eng.trackAlloc(kv_rows * cfg.head_dim);
    eng.mtp.kv.ks_pool = try eng.trackAlloc(kv_rows * 4);
    eng.mtp.kv.v_pool = try eng.trackAlloc(kv_rows * cfg.head_dim);
    eng.mtp.kv.vs_pool = try eng.trackAlloc(kv_rows * 4);
    if (eng.mtp_dsa_indexer_enabled) {
        eng.mtp.kv.k_idx_pool = try eng.trackAlloc(kv_rows * cfg.dsa.head_dim);
        eng.mtp.kv.ks_idx_pool = try eng.trackAlloc(kv_rows * 4);
    }

    eng.mtp.snaps = try eng.a.alloc(GdpSnaps, eng.gdp_pools.len);
    const q_dim: usize = loc_gdp_qk * cfg.gdp.qk_head_dim;
    const k_dim: usize = q_dim * cfg.gdp.num_householder;
    const v_dim: usize = loc_gdp_v * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
    const s_elems: usize = loc_gdp_qk * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim;
    const Work = @import("workspace.zig");
    const layer = Work.Layer.make(.{ max_b * s_elems * 4, max_b * q_dim * 3 * 2, max_b * k_dim * 3 * 2, max_b * v_dim * 3 * 2 });
    const layout = Work.Replay.init(max_m, dim, cfg.wide_residual.num_residuals, max_b, eng.mtp.snaps.len, layer);
    for (eng.mtp.snaps, 0..) |*sn, index| {
        if (layout) |plan| {
            const base = eng.streams + try plan.at(index);
            sn.s_snaps = layer.slices[0].at(base);
            sn.q_conv_snaps = layer.slices[1].at(base);
            sn.k_conv_snaps = layer.slices[2].at(base);
            sn.v_conv_snaps = layer.slices[3].at(base);
            continue;
        }
        sn.s_snaps = try eng.trackAlloc(max_b * s_elems * 4);
        sn.q_conv_snaps = try eng.trackAlloc(max_b * q_dim * 3 * 2);
        sn.k_conv_snaps = try eng.trackAlloc(max_b * k_dim * 3 * 2);
        sn.v_conv_snaps = try eng.trackAlloc(max_b * v_dim * 3 * 2);
    }

    if (eng.fused_rollback and eng.gdp_pools.len != 0) {
        const table = try eng.a.alloc([8]CUdeviceptr, eng.gdp_pools.len);
        defer eng.a.free(table);
        for (table, eng.gdp_pools, eng.mtp.snaps) |*row, gp, sn| {
            row.* = .{ gp.s_pool, gp.q_conv_pool, gp.k_conv_pool, gp.v_conv_pool, sn.s_snaps, sn.q_conv_snaps, sn.k_conv_snaps, sn.v_conv_snaps };
        }
        const data = std.mem.sliceAsBytes(table);
        eng.mtp.rollback_table = try eng.trackAlloc(data.len);
        try eng.cuda.htod(eng.mtp.rollback_table, data);
    }

    eng.mtp.slot_base_h = try eng.trackAlloc(ns * dim * 2);
    if (layout) |plan| {
        const unit = plan.unit;
        eng.mtp.concat_in = eng.streams;
        eng.mtp.res_buf = eng.streams + unit * 2;
        eng.mtp.attn_norm_buf = eng.streams + unit * 3;
        eng.mtp.h_cur = eng.streams + unit * 4;
        eng.mtp.h_next = eng.streams + unit * 5;
        std.debug.print("[scratch] MTP avoids {d} bytes for {d} layers, {d} per plane\n", .{ plan.avoided(), plan.count, plan.per });
    } else {
        eng.mtp.concat_in = try eng.trackAlloc(max_m * 2 * dim * 2);
        eng.mtp.res_buf = try eng.trackAlloc(max_m * dim * 2);
        eng.mtp.attn_norm_buf = try eng.trackAlloc(max_m * dim * 2);
        eng.mtp.h_cur = try eng.trackAlloc(max_m * dim * 2);
        eng.mtp.h_next = try eng.trackAlloc(max_m * dim * 2);
    }
    eng.mtp.verify_base_h = try eng.trackAlloc(max_b * dim * 2);
    eng.mtp.part_vals = try eng.trackAlloc(max_b * @as(usize, @intCast(LM_ARGMAX_PARTS)) * 4);
    eng.mtp.part_ids = try eng.trackAlloc(max_b * @as(usize, @intCast(LM_ARGMAX_PARTS)) * 4);
    eng.mtp.part_vals2 = try eng.trackAlloc(@as(usize, @intCast(LM_ARGMAX_PARTS)) * 4);
    eng.mtp.part_ids2 = try eng.trackAlloc(@as(usize, @intCast(LM_ARGMAX_PARTS)) * 4);
    eng.mtp.part_sumexp = try eng.trackAlloc(@as(usize, @intCast(LM_ARGMAX_PARTS)) * 4);
    eng.mtp.d_conf_id = try eng.trackAlloc(2 * 4);
    eng.mtp.d_conf_prob = try eng.trackAlloc(2 * 4);
    eng.mtp.d_mtp_tids = try eng.trackAlloc(max_m * 4);
    eng.mtp.d_mtp_slots = try eng.trackAlloc(max_m * 4);
    eng.mtp.d_mtp_pos = try eng.trackAlloc(max_m * 4);
    eng.mtp.d_mtp_out_ids = try eng.trackAlloc(max_m * 4);
    eng.mtp.d_all_drafts = try eng.trackAlloc(MTP_DEPTH * MAX_VERIFY_SEQS * 4);
    eng.mtp.draft_logits = try eng.trackAlloc(max_b * @as(usize, cfg.vocab_size) * 2);
    eng.mtp.d_sample_out = try eng.trackAlloc(max_b * 4);
    eng.mtp.d_sample_nacc = try eng.trackAlloc(MAX_VERIFY_SEQS * 4);
    eng.mtp.prev_chunk_h = try eng.trackAlloc(dim * 2);
}

pub fn launchFusedLmHeadArgmax(eng: anytype, x_ptr: CUdeviceptr, out_ids_ptr: CUdeviceptr, B: i32) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const loc_vocab: i32 = @intCast(eng.tp.localVocab(&eng.cfg));
    if (eng.lm_head.kind == .exl3 or eng.lm_head.kind == .mxfp8) {
        if (!eng.tp.isDistributed()) {
            try types.gemmFp8(eng, eng.lm_head, x_ptr, eng.logits_buf, B, loc_vocab, dim);
            var pl = eng.logits_buf;
            var po = out_ids_ptr;
            var pb = B;
            var pv = loc_vocab;
            var args = [_]?*anyopaque{ &pl, &po, &pb, &pv };
            try eng.cuda.launchOn(eng.stream, eng.k.argmax_bf16_batch, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            return;
        }
        try types.gemmFp8(eng, eng.lm_head, x_ptr, eng.tp_logits_local, B, loc_vocab, dim);
        var pl = eng.tp_logits_local;
        var plv = eng.tp_argmax_local_vals;
        var pli = eng.tp_argmax_local_ids;
        var pb = B;
        var pv = loc_vocab;
        var pvoff: i32 = @intCast(eng.tp.vocabOffset(&eng.cfg));
        var args_loc = [_]?*anyopaque{ &pl, &plv, &pli, &pb, &pv, &pvoff };
        try eng.cuda.launchOn(eng.stream, eng.k.argmax_local_pair_bf16, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args_loc);
        try eng.comm.allGatherArgmaxPairs(
            &eng.cuda,
            eng.stream,
            eng.tp_argmax_local_vals,
            eng.tp_argmax_local_ids,
            eng.tp_argmax_all_vals,
            eng.tp_argmax_all_ids,
            @intCast(B),
        );
        var pav = eng.tp_argmax_all_vals;
        var pai = eng.tp_argmax_all_ids;
        var po = out_ids_ptr;
        var ptp: i32 = @intCast(eng.tp.size);
        var args_m = [_]?*anyopaque{ &pav, &pai, &po, &pb, &ptp };
        try eng.cuda.launchOn(eng.stream, eng.k.tp_argmax_merge, .{ @intCast(@divTrunc(B + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args_m);
        return;
    }
    var pw = eng.lm_head.w;
    var psc = eng.lm_head.scale;
    var px = x_ptr;
    var pv = eng.mtp.part_vals;
    var pi = eng.mtp.part_ids;
    var pb = B;
    var pvoc = loc_vocab;
    var pk = dim;
    var pnp = LM_ARGMAX_PARTS;
    var args1 = [_]?*anyopaque{ &pw, &psc, &px, &pv, &pi, &pb, &pvoc, &pk, &pnp };
    const gy: u32 = @intCast(@divTrunc(B + 7, 8));
    try eng.cuda.launchOn(eng.stream, eng.k.fp8_lm_head_argmax_part, .{ @intCast(LM_ARGMAX_PARTS), gy, 1 }, .{ 128, 1, 1 }, 0, &args1);

    if (!eng.tp.isDistributed()) {
        var po = out_ids_ptr;
        var args2 = [_]?*anyopaque{ &pv, &pi, &po, &pb, &pnp };
        try eng.cuda.launchOn(eng.stream, eng.k.argmax_reduce, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args2);
        return;
    }

    var plv = eng.tp_argmax_local_vals;
    var pli = eng.tp_argmax_local_ids;
    var pvoff: i32 = @intCast(eng.tp.vocabOffset(&eng.cfg));
    var args2 = [_]?*anyopaque{ &pv, &pi, &plv, &pli, &pb, &pnp, &pvoff };
    try eng.cuda.launchOn(eng.stream, eng.k.argmax_reduce_pair, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args2);

    try eng.comm.allGatherArgmaxPairs(
        &eng.cuda,
        eng.stream,
        eng.tp_argmax_local_vals,
        eng.tp_argmax_local_ids,
        eng.tp_argmax_all_vals,
        eng.tp_argmax_all_ids,
        @intCast(B),
    );
    var pav = eng.tp_argmax_all_vals;
    var pai = eng.tp_argmax_all_ids;
    var po = out_ids_ptr;
    var ptp: i32 = @intCast(eng.tp.size);
    var args3 = [_]?*anyopaque{ &pav, &pai, &po, &pb, &ptp };
    try eng.cuda.launchOn(eng.stream, eng.k.tp_argmax_merge, .{ @intCast(@divTrunc(B + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args3);
}

/// Fast fused MXFP4 shortlist draft lm_head argmax (141,824 Latin+ASCII+Code+Special tokens -> 70,912 rows/rank = ~0.9ms/step!).
/// Used ONLY by the MTP drafter; base verify ALWAYS uses the full 262,144-token EXL3 K=8 lm_head -> 100% lossless!
pub fn launchDraftLmHeadArgmax(eng: anytype, x_ptr: CUdeviceptr, out_ids_ptr: CUdeviceptr, B: i32) !void {
    if (eng.draft_lm_w == 0 or eng.draft_lm_scale == 0 or eng.draft_lm_ids == 0 or eng.draft_lm_rows == 0) {
        return launchFusedLmHeadArgmax(eng, x_ptr, out_ids_ptr, B);
    }
    const dim: i32 = @intCast(eng.cfg.dim);
    var pw = eng.draft_lm_w;
    var psc = eng.draft_lm_scale;
    var ptids = eng.draft_lm_ids;
    var px = x_ptr;
    var pv = eng.mtp.part_vals;
    var pi = eng.mtp.part_ids;
    var pb = B;
    var pn: i32 = @intCast(eng.draft_lm_rows);
    var pk = dim;
    var pnp = LM_ARGMAX_PARTS;
    var args1 = [_]?*anyopaque{ &pw, &psc, &ptids, &px, &pv, &pi, &pb, &pn, &pk, &pnp };
    if (dim == 5632 and B >= 2 and B <= 4) {
        const fnc = switch (B) {
            2 => eng.k.q21_g2,
            3 => eng.k.q21_g3,
            else => eng.k.q21_g4,
        };
        const threads: u32 = if (B == 4) 512 else 256;
        try eng.cuda.launchOn(eng.stream, fnc, .{ @intCast(LM_ARGMAX_PARTS), 1, 1 }, .{ threads, 1, 1 }, 0, &args1);
    } else {
        try eng.cuda.launchOn(eng.stream, eng.k.mxfp4_lm_head_argmax_part, .{ @intCast(LM_ARGMAX_PARTS), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &args1);
    }

    if (!eng.tp.isDistributed()) {
        var po = out_ids_ptr;
        var args2 = [_]?*anyopaque{ &pv, &pi, &po, &pb, &pnp };
        try eng.cuda.launchOn(eng.stream, eng.k.argmax_reduce, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args2);
        return;
    }

    // part_ids already contain GLOBAL Tekken token IDs -> vocab_offset = 0!
    var plv = eng.tp_argmax_local_vals;
    var pli = eng.tp_argmax_local_ids;
    var pvoff: i32 = 0;
    var args2 = [_]?*anyopaque{ &pv, &pi, &plv, &pli, &pb, &pnp, &pvoff };
    try eng.cuda.launchOn(eng.stream, eng.k.argmax_reduce_pair, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args2);

    try eng.comm.allGatherArgmaxPairs(
        &eng.cuda,
        eng.stream,
        eng.tp_argmax_local_vals,
        eng.tp_argmax_local_ids,
        eng.tp_argmax_all_vals,
        eng.tp_argmax_all_ids,
        @intCast(B),
    );
    var pav = eng.tp_argmax_all_vals;
    var pai = eng.tp_argmax_all_ids;
    var po = out_ids_ptr;
    var ptp: i32 = @intCast(eng.tp.size);
    var args3 = [_]?*anyopaque{ &pav, &pai, &po, &pb, &ptp };
    try eng.cuda.launchOn(eng.stream, eng.k.tp_argmax_merge, .{ @intCast(@divTrunc(B + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args3);
}

/// MiaAI KV-Only MTP Absorption (docs/optimization-ledger.md #525):
/// Populates MTP's KV cache (k_pool, v_pool, and DSA k_idx_pool) WITHOUT computing wasted wq, MQA attention,
/// wo, RoCE AllReduces, or the 250 MB mtp_layers.0 MoE! 100% mathematically bit-identical to full catch-up,
/// cutting catch-up time from ~4.5 ms/round down to ~0.35 ms/round (-4+ ms/round free win!).
pub fn recordMtpKvOnly(eng: anytype, h_in_ptr: CUdeviceptr, B: i32) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const w = &eng.mtp.w;
    // 1. concat(rms_norm(emb[tid], norm_e), rms_norm(h, norm_h)) -> concat_in [B, 2*dim]
    if (!eng.tp.isDistributed() and eng.embed_kind == .none) {
        var pe = eng.tok_embeddings;
        var ph = h_in_ptr;
        var pne = w.norm_e;
        var pnh = w.norm_h;
        var po = eng.mtp.concat_in;
        var pt = eng.mtp.d_mtp_tids;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pe, &ph, &pne, &pnh, &po, &pt, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.mtp_prep_input, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 2 * 256 * 4, &args);
    } else {
        var pnb = eng.mtp.attn_norm_buf;
        var pt = eng.mtp.d_mtp_tids;
        var pb = B;
        var pd = dim;
        var pvoff: i32 = @intCast(eng.tp.vocabOffset(&eng.cfg));
        var plv: i32 = @intCast(eng.tp.localVocab(&eng.cfg));
        switch (eng.embed_kind) {
            .mxfp8 => {
                var p_w = eng.tok_embeddings;
                var p_sc = eng.embed_mxfp8_scale;
                var l_args = [_]?*anyopaque{ &p_w, &p_sc, &pt, &pnb, &pb, &pd, &pvoff, &plv };
                try eng.cuda.launchOn(eng.stream, eng.k.embed_lookup_vp_mxfp8, .{ (eng.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &l_args);
            },
            .exl3 => {
                var p_tr = eng.embed_exl3.trellis;
                var psu = eng.embed_exl3.suh;
                var psv = eng.embed_exl3.svh;
                var psr: i32 = @intCast(eng.embed_exl3.slice_rows);
                var l_args = [_]?*anyopaque{ &p_tr, &psu, &psv, &pt, &pnb, &pb, &pd, &pvoff, &plv, &psr };
                try eng.cuda.launchOn(eng.stream, eng.k.embed_lookup_vp_exl3_k8, .{ eng.cfg.dim / 128, @intCast(B), 1 }, .{ 32, 1, 1 }, 0, &l_args);
            },
            else => {
                var pe = eng.tok_embeddings;
                var l_args = [_]?*anyopaque{ &pe, &pnb, &pt, &pb, &pd, &pvoff, &plv };
                try eng.cuda.launchOn(eng.stream, eng.k.embed_lookup_vp_bf16, .{ (eng.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &l_args);
            },
        }
        if (eng.tp.isDistributed()) {
            try eng.comm.allReduceSumBf16(&eng.cuda, eng.stream, eng.mtp.attn_norm_buf, @as(usize, @intCast(B)) * eng.cfg.dim);
        }
        var ph = h_in_ptr;
        var pne = w.norm_e;
        var pnh = w.norm_h;
        var po = eng.mtp.concat_in;
        var peps: f32 = eng.cfg.norm_eps;
        var p_args = [_]?*anyopaque{ &pnb, &ph, &pne, &pnh, &po, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.mtp_prep_input_emb, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 2 * 256 * 4, &p_args);
    }
    // 2. res_buf = mtp_linear(concat_in) [B, dim]
    try types.gemmFp8(eng, w.linear, eng.mtp.concat_in, eng.mtp.res_buf, B, dim, 2 * dim);
    // 3. attn_norm_buf = rms_norm(res_buf, attn_norm)
    {
        var px = eng.mtp.res_buf;
        var pw = w.attn_norm;
        var po = eng.mtp.attn_norm_buf;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var dam: CUdeviceptr = 0;
        var args = [_]?*anyopaque{ &px, &pw, &po, &pb, &pd, &peps, &dam };
        try eng.cuda.launchOn(eng.stream, eng.k.rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }
    // 4. Write ONLY K, V, and DSA indexer K into MTP's KV cache (skip wq, MQA, wo, MoE completely!).
    const hd: i32 = @intCast(eng.cfg.head_dim);
    try types.gemmFp8(eng, w.mqa.wk, eng.mtp.attn_norm_buf, eng.mqa_k, B, hd, dim);
    try types.gemmFp8Reuse(eng, w.mqa.wv, eng.mtp.attn_norm_buf, eng.mqa_v, B, hd, dim);
    if (eng.mtp_dsa_indexer_enabled) {
        try types.recordDsaKvAndIndexer(
            eng,
            &w.mqa.indexer,
            &eng.mtp.kv,
            eng.mtp.attn_norm_buf,
            eng.mqa_k,
            eng.mqa_v,
            eng.mtp.d_mtp_slots,
            eng.mtp.d_mtp_pos,
            B,
            dim,
            hd,
            false,
            false, // KV + indexer K only, skip topk!
        );
    } else {
        var pk = eng.mqa_k;
        var pv = eng.mqa_v;
        var pkc = eng.mtp.kv.k_pool;
        var pks = eng.mtp.kv.ks_pool;
        var pvc = eng.mtp.kv.v_pool;
        var pvs = eng.mtp.kv.vs_pool;
        var psl = eng.mtp.d_mtp_slots;
        var ppos = eng.mtp.d_mtp_pos;
        var pB = B;
        var pms: i32 = @intCast(eng.max_seq);
        var phd = hd;
        var args = [_]?*anyopaque{ &pk, &pv, &pkc, &pks, &pvc, &pvs, &psl, &ppos, &pB, &pms, &phd };
        try eng.cuda.launchOn(eng.stream, eng.k.kv_write_fp8_batch, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
}

/// Runs one batched MTP layer step on B rows: (d_mtp_tids, h_in_ptr) at (d_mtp_slots, d_mtp_pos) -> h_out_ptr.
pub fn recordMtpLayer(eng: anytype, h_in_ptr: CUdeviceptr, h_out_ptr: CUdeviceptr, B: i32, compute_argmax: bool) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const w = &eng.mtp.w;
    // 1. concat(rms_norm(emb[tid], norm_e), rms_norm(h, norm_h)) -> concat_in [B, 2*dim]
    if (!eng.tp.isDistributed() and eng.embed_kind == .none) {
        var pe = eng.tok_embeddings;
        var ph = h_in_ptr;
        var pne = w.norm_e;
        var pnh = w.norm_h;
        var po = eng.mtp.concat_in;
        var pt = eng.mtp.d_mtp_tids;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pe, &ph, &pne, &pnh, &po, &pt, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.mtp_prep_input, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 2 * 256 * 4, &args);
    } else {
        var pnb = eng.mtp.attn_norm_buf;
        var pt = eng.mtp.d_mtp_tids;
        var pb = B;
        var pd = dim;
        var pvoff: i32 = @intCast(eng.tp.vocabOffset(&eng.cfg));
        var plv: i32 = @intCast(eng.tp.localVocab(&eng.cfg));
        switch (eng.embed_kind) {
            .mxfp8 => {
                var p_w = eng.tok_embeddings;
                var p_sc = eng.embed_mxfp8_scale;
                var l_args = [_]?*anyopaque{ &p_w, &p_sc, &pt, &pnb, &pb, &pd, &pvoff, &plv };
                try eng.cuda.launchOn(eng.stream, eng.k.embed_lookup_vp_mxfp8, .{ (eng.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &l_args);
            },
            .exl3 => {
                var p_tr = eng.embed_exl3.trellis;
                var psu = eng.embed_exl3.suh;
                var psv = eng.embed_exl3.svh;
                var psr: i32 = @intCast(eng.embed_exl3.slice_rows);
                var l_args = [_]?*anyopaque{ &p_tr, &psu, &psv, &pt, &pnb, &pb, &pd, &pvoff, &plv, &psr };
                try eng.cuda.launchOn(eng.stream, eng.k.embed_lookup_vp_exl3_k8, .{ eng.cfg.dim / 128, @intCast(B), 1 }, .{ 32, 1, 1 }, 0, &l_args);
            },
            else => {
                var pe = eng.tok_embeddings;
                var l_args = [_]?*anyopaque{ &pe, &pnb, &pt, &pb, &pd, &pvoff, &plv };
                try eng.cuda.launchOn(eng.stream, eng.k.embed_lookup_vp_bf16, .{ (eng.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &l_args);
            },
        }
        if (eng.tp.isDistributed()) {
            try eng.comm.allReduceSumBf16(&eng.cuda, eng.stream, eng.mtp.attn_norm_buf, @as(usize, @intCast(B)) * eng.cfg.dim);
        }
        var ph = h_in_ptr;
        var pne = w.norm_e;
        var pnh = w.norm_h;
        var po = eng.mtp.concat_in;
        var peps: f32 = eng.cfg.norm_eps;
        var p_args = [_]?*anyopaque{ &pnb, &ph, &pne, &pnh, &po, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.mtp_prep_input_emb, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 2 * 256 * 4, &p_args);
    }
    // 2. res_buf = mtp_linear(concat_in) [B, dim]
    try types.gemmFp8(eng, w.linear, eng.mtp.concat_in, eng.mtp.res_buf, B, dim, 2 * dim);

    // 3. Pre-norms on res_buf BEFORE attention (uses dedicated `mtp.attn_norm_buf` so base `eng.norm_buf` is NEVER clobbered!)
    {
        var px = eng.mtp.res_buf;
        var pw = w.attn_norm;
        var po = eng.mtp.attn_norm_buf;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var dam: CUdeviceptr = 0;
        var args = [_]?*anyopaque{ &px, &pw, &po, &pb, &pd, &peps, &dam };
        try eng.cuda.launchOn(eng.stream, eng.k.rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }
    const use_shortcut_moe = (if (eng.cfg.mtp) |mc| mc.shortcut_moe else false) and w.moe.shortcut_pre_norm != 0;
    if (use_shortcut_moe) {
        var px = eng.mtp.res_buf;
        var pw = w.moe.shortcut_pre_norm;
        var po = eng.shortcut_buf;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var dam: CUdeviceptr = 0;
        var args = [_]?*anyopaque{ &px, &pw, &po, &pb, &pd, &peps, &dam };
        try eng.cuda.launchOn(eng.stream, eng.k.rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }

    // 4. Sparse MQA with MTP's own FP8 KV cache (head-parallel in TP=2; 16x256 TC kernel hits natively on Flash!)
    const loc_mqa_h: u32 = eng.tp.localMqaHeads(&eng.cfg);
    const q_total: i32 = @intCast(loc_mqa_h * eng.cfg.head_dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    try types.gemmFp8(eng, w.mqa.wq, eng.mtp.attn_norm_buf, eng.mqa_q, B, q_total, dim);
    try types.gemmFp8Reuse(eng, w.mqa.wk, eng.mtp.attn_norm_buf, eng.mqa_k, B, hd, dim);
    try types.gemmFp8Reuse(eng, w.mqa.wv, eng.mtp.attn_norm_buf, eng.mqa_v, B, hd, dim);
    const use_dsa = eng.mtp_dsa_indexer_enabled;
    const run_topk = use_dsa and !eng.prefill_skip_dsa_topk;
    if (use_dsa) {
        try types.recordDsaKvAndIndexer(
            eng,
            &w.mqa.indexer,
            &eng.mtp.kv,
            eng.mtp.attn_norm_buf,
            eng.mqa_k,
            eng.mqa_v,
            eng.mtp.d_mtp_slots,
            eng.mtp.d_mtp_pos,
            B,
            dim,
            hd,
            run_topk,
            B == 1,
        );
    } else {
        var pk = eng.mqa_k;
        var pv = eng.mqa_v;
        var pkc = eng.mtp.kv.k_pool;
        var pks = eng.mtp.kv.ks_pool;
        var pvc = eng.mtp.kv.v_pool;
        var pvs = eng.mtp.kv.vs_pool;
        var psl = eng.mtp.d_mtp_slots;
        var ppos = eng.mtp.d_mtp_pos;
        var pB = B;
        var pms: i32 = @intCast(eng.max_seq);
        var phd = hd;
        var args = [_]?*anyopaque{ &pk, &pv, &pkc, &pks, &pvc, &pvs, &psl, &ppos, &pB, &pms, &phd };
        try eng.cuda.launchOn(eng.stream, eng.k.kv_write_fp8_batch, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pq = eng.mqa_q;
        var pkc = eng.mtp.kv.k_pool;
        var pks = eng.mtp.kv.ks_pool;
        var pvc = eng.mtp.kv.v_pool;
        var pvs = eng.mtp.kv.vs_pool;
        var ptki: CUdeviceptr = if (run_topk) eng.dsa_topk_idx else 0;
        var po = eng.mqa_out;
        var psl = eng.mtp.d_mtp_slots;
        var ppos = eng.mtp.d_mtp_pos;
        var pB = B;
        var pms: i32 = @intCast(eng.max_seq);
        var pnh: i32 = @intCast(loc_mqa_h);
        var phd = hd;
        var ptk: i32 = @intCast(eng.cfg.dsa.topk);
        var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
        if (B >= 32 and !run_topk and loc_mqa_h == 16 and eng.cfg.head_dim == 256) {
            var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &po, &psl, &ppos, &pB, &pms, &pnh, &ptk, &pscale };
            try eng.cuda.launchOn(eng.stream, eng.k.sparse_mqa_fp8_tc, .{ @intCast(@divTrunc(B + 1, 2)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        } else {
            var psib: i32 = 0;
            var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptki, &po, &psl, &ppos, &pB, &pms, &pnh, &phd, &ptk, &pscale, &psib };
            if (!eng.is_prefill and B <= @as(i32, tp_plan.max_verify_rows) and hd == 256) {
                try types.launchMqaSmall(eng, loc_mqa_h, B, &args);
            } else {
                try eng.cuda.launchOn(eng.stream, eng.k.sparse_mqa_fp8_tiled, .{ (loc_mqa_h + 7) / 8, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
            }
        }
    }
    try types.gemmFp8(eng, w.mqa.wo, eng.mqa_out, eng.mixer_out, B, dim, q_total);
    if (eng.tp.isDistributed()) {
        try eng.comm.allReduceSumBf16(&eng.cuda, eng.stream, eng.mixer_out, @as(usize, @intCast(B)) * eng.cfg.dim);
    }

    // 5. Fused residual add + post-attention ffn_norm: res_buf += mixer_out; ffn_in = rms_norm(res_buf)
    {
        var pr = eng.mtp.res_buf;
        var px = eng.mixer_out;
        var pw = w.ffn_norm;
        var po = eng.ffn_in;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pr, &px, &pw, &po, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.add_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }
    // Sequential MTP (Flash: shortcut_moe=false): routed MoE reads post-attention ffn_in (no shortcut_pre_norm).
    if (!use_shortcut_moe) {
        try eng.cuda.dtodAsync(eng.shortcut_buf, eng.ffn_in, @as(usize, @intCast(B)) * eng.cfg.dim * 2, eng.stream);
    }

    // 6. Shortcut Latent MXFP4/EXL3 MoE + shared expert
    if (eng.is_prefill and B >= 8 and eng.w1_hessians != 0) eng.cur_moe_idx = 36;
    defer eng.cur_moe_idx = -1;
    try eng.recordMoeWeights(&w.moe, B, dim);

    // 7. Fused final residual add + mtp_norm -> h_out_ptr
    {
        var pr = eng.mtp.res_buf;
        var px = eng.ffn_out;
        var pw = w.norm;
        var po = h_out_ptr;
        var pb = B;
        var pd = dim;
        var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pr, &px, &pw, &po, &pb, &pd, &peps };
        try eng.cuda.launchOn(eng.stream, eng.k.add_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }

    if (compute_argmax) {
        try launchDraftLmHeadArgmax(eng, h_out_ptr, eng.mtp.d_mtp_out_ids, B);
    }
}

/// Restores GDP state + conv pools for `slot` from snapshot `accept_idx` (0..steps_per_seq-1).
pub fn rollbackSlotSteps(eng: anytype, slot: usize, seq_idx: usize, accept_idx: usize, steps_per_seq: usize) !void {
    if (steps_per_seq == 0 or steps_per_seq > tp_plan.max_verify_rows or
        seq_idx >= tp_plan.max_verify_rows / steps_per_seq or accept_idx >= steps_per_seq) return error.InvalidDraft;
    if (accept_idx + 1 == steps_per_seq) return;
    const loc_gdp_qk: u32 = eng.tp.localGdpQkHeads(&eng.cfg);
    const nh: i32 = @intCast(loc_gdp_qk);
    const total: u32 = @intCast(@as(usize, loc_gdp_qk) * 64 * 128);
    const gx: u32 = (total + 255) / 256;
    if (eng.mtp.rollback_table != 0) {
        var table = eng.mtp.rollback_table;
        var psl: i32 = @intCast(slot);
        var pseq: i32 = @intCast(seq_idx);
        var pacc: i32 = @intCast(accept_idx);
        var pst: i32 = @intCast(steps_per_seq);
        var pnh = nh;
        var args = [_]?*anyopaque{ &table, &psl, &pseq, &pacc, &pst, &pnh };
        return eng.cuda.launchOn(eng.stream, eng.k.gdp_rollback_all, .{ gx, @intCast(eng.gdp_pools.len), 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    for (eng.gdp_pools, eng.mtp.snaps) |gp, sn| {
        var ps = gp.s_pool;
        var pq = gp.q_conv_pool;
        var pk = gp.k_conv_pool;
        var pv = gp.v_conv_pool;
        var pss = sn.s_snaps;
        var pqs = sn.q_conv_snaps;
        var pks = sn.k_conv_snaps;
        var pvs = sn.v_conv_snaps;
        var psl: i32 = @intCast(slot);
        var pseq: i32 = @intCast(seq_idx);
        var pacc: i32 = @intCast(accept_idx);
        var pst: i32 = @intCast(steps_per_seq);
        var pnh = nh;
        var args = [_]?*anyopaque{ &ps, &pq, &pk, &pv, &pss, &pqs, &pks, &pvs, &psl, &pseq, &pacc, &pst, &pnh };
        try eng.cuda.launchOn(eng.stream, eng.k.gdp_rollback_snap, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
}

pub fn rollbackSlot(eng: anytype, slot: usize, seq_idx: usize, accept_idx: usize) !void {
    return rollbackSlotSteps(eng, slot, seq_idx, accept_idx, VERIFY_K);
}

pub fn catchUpDecode(self: anytype, slots: []const i32, tokens: []const i32, positions: []const i32) !void {
    const stride: usize = self.cfg.dim * 2;
    if (slots.len > NGRAM_VERIFY_K) return error.VerifyBatchTooLarge;
    const inputs = &self.mtp.decode_inputs;
    var n: usize = 0;
    for (slots, tokens, positions) |slot, token, p| {
        if (p < 1) continue;
        const sl: usize = @intCast(slot);
        try self.cuda.dtodAsync(self.mtp.h_cur + n * stride, self.mtp.slot_base_h + sl * stride, stride, self.stream);
        inputs.tids[n] = token;
        inputs.slots[n] = slot;
        inputs.pos[n] = p - 1;
        n += 1;
    }
    if (n != 0) try launchCatchup(self, inputs, n);
}

fn launchMtpCatchupAsync(self: anytype, r_tids: []const i32, r_slots: []const i32, r_pos: []const i32) !void {
    const r_cnt = r_tids.len;
    if (r_cnt == 0) return;
    if (r_cnt > CATCHUP_MAX or r_slots.len != r_cnt or r_pos.len != r_cnt) return error.VerifyBatchTooLarge;
    const inputs = &self.mtp.verify_inputs;
    @memcpy(inputs.tids[0..r_cnt], r_tids);
    @memcpy(inputs.slots[0..r_cnt], r_slots);
    @memcpy(inputs.pos[0..r_cnt], r_pos);
    try launchCatchup(self, inputs, r_cnt);
}

fn launchCatchup(self: anytype, inputs: *const CatchupInputs, r_cnt: usize) !void {
    try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(inputs.tids[0..r_cnt]), self.stream);
    try self.uploadMtpSlotIds(inputs.slots[0..r_cnt]);
    try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(inputs.pos[0..r_cnt]), self.stream);
    if (self.mtp_catchup_graphs[r_cnt - 1]) |cg| {
        try cuda_api.check(self.cuda.cuGraphLaunch(cg, self.stream));
        return;
    }
    try recordMtpKvOnly(self, self.mtp.h_cur, @intCast(r_cnt));
}

/// Runs fused multi-step MTP draft + base verify in one CUDA Graph launch for S<=4 greedy slots.
pub fn forwardMtpBatch(
    self: anytype,
    slots: []const i32,
    cur_tokens: []const i32,
    positions: []const i32,
    out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
    out_counts: *[MAX_VERIFY_SEQS]usize,
) !void {
    return forwardMtpBatchDepth(self, slots, cur_tokens, positions, MTP_DEPTH, out_tokens, out_counts);
}

/// Depth-parameterized batched MTP verify (`1 <= depth <= MTP_DEPTH`, `S * (depth + 1) <= max_verify_rows`).
/// Enables `S = 2` with `depth = 2` (6 rows) or `depth = 3` (8 rows) within the existing 8-row verify budget.
pub fn forwardMtpBatchDepth(
    self: anytype,
    slots: []const i32,
    cur_tokens: []const i32,
    positions: []const i32,
    depth: usize,
    out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
    out_counts: *[MAX_VERIFY_SEQS]usize,
) !void {
    const S = slots.len;
    if (S == 0 or S > MAX_VERIFY_SEQS or depth == 0 or depth > MTP_DEPTH) return error.VerifyBatchTooLarge;
    const vk: usize = depth + 1;
    if (S * vk > tp_plan.max_verify_rows) return error.VerifyBatchTooLarge;
    const dim_bytes: usize = self.cfg.dim * 2;
    var step_pos: [MAX_VERIFY_SEQS]i32 = undefined;
    var v_tids: [tp_plan.max_verify_rows]i32 = @splat(0);
    var v_slots: [tp_plan.max_verify_rows]i32 = undefined;
    var v_pos: [tp_plan.max_verify_rows]i32 = undefined;

    for (0..S) |i| {
        const sl: usize = @intCast(slots[i]);
        try self.cuda.dtodAsync(self.mtp.h_cur + i * dim_bytes, self.mtp.slot_base_h + sl * dim_bytes, dim_bytes, self.stream);
        step_pos[i] = positions[i] - 1;
        v_tids[i * vk] = cur_tokens[i];
        for (0..vk) |k| {
            v_slots[i * vk + k] = slots[i];
            v_pos[i * vk + k] = positions[i] + @as(i32, @intCast(k));
        }
    }
    const total = S * vk;
    try self.uploadMtpSlotIds(slots);
    try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(cur_tokens), self.stream);
    try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(step_pos[0..S]), self.stream);
    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(slots), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(v_tids[0..total]), self.stream);
    try self.uploadSlotIds(v_slots[0..total]);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(v_pos[0..total]), self.stream);

    var max_vpos: i32 = 0;
    for (0..S) |i| {
        const vp = positions[i] + @as(i32, @intCast(vk - 1));
        if (vp > max_vpos) max_vpos = vp;
    }
    const use_short = max_vpos < @as(i32, @intCast(self.cfg.dsa.topk));
    const vgraph: ?cuda_api.CUgraphExec = if (S == 2 and depth < MTP_DEPTH)
        (if (use_short and self.verify_b2_graphs_short[depth] != null) self.verify_b2_graphs_short[depth] else self.verify_b2_graphs[depth])
    else if (depth == MTP_DEPTH)
        (if (use_short and self.verify_graphs_short[S - 1] != null) self.verify_graphs_short[S - 1] else self.verify_graphs[S - 1])
    else
        null;
    if (vgraph) |g| {
        try cuda_api.check(self.cuda.cuGraphLaunch(g, self.stream));
    } else {
        try self.runVerifyStepEagerDepth(@intCast(S), depth, true);
    }

    var all_drafts: [MTP_DEPTH * MAX_VERIFY_SEQS]i32 = undefined;
    var preds: [tp_plan.max_verify_rows]i32 = undefined;
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(all_drafts[0 .. depth * S]), self.mtp.d_all_drafts, self.stream);
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(preds[0..total]), self.argmax_buf, self.stream);
    try self.cuda.syncStream(self.stream);
    try self.comm.checkRoceHealth();
    try self.comm.confirmRoce();

    // Authoritative Rank 0 decision broadcast prevents any rollback/collective desync across TP ranks.
    if (self.tp.isDistributed()) {
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(all_drafts[0 .. depth * S]));
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(preds[0..total]));
    }

    var r_tids: [tp_plan.max_verify_rows]i32 = undefined;
    var r_slots: [tp_plan.max_verify_rows]i32 = undefined;
    var r_pos: [tp_plan.max_verify_rows]i32 = undefined;
    var r_cnt: usize = 0;

    for (0..S) |i| {
        const sl: usize = @intCast(slots[i]);
        var n_acc: usize = 0;
        while (n_acc < depth) : (n_acc += 1) {
            const d_tok = all_drafts[n_acc * S + i];
            if (preds[i * vk + n_acc] != d_tok) break;
            out_tokens[i][n_acc] = @intCast(d_tok);
        }
        out_tokens[i][n_acc] = @intCast(preds[i * vk + n_acc]);
        out_counts[i] = n_acc + 1;

        try rollbackSlotSteps(self, sl, i, n_acc, vk);
        const base_h_src = self.mtp.verify_base_h + (i * vk + n_acc) * dim_bytes;
        try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, base_h_src, dim_bytes, self.stream);

        if (n_acc != 0) try self.cuda.dtodAsync(
            self.mtp.h_cur + r_cnt * dim_bytes,
            self.mtp.verify_base_h + i * vk * dim_bytes,
            n_acc * dim_bytes,
            self.stream,
        );
        for (0..n_acc) |j| {
            r_tids[r_cnt] = all_drafts[j * S + i];
            r_slots[r_cnt] = slots[i];
            r_pos[r_cnt] = positions[i] + @as(i32, @intCast(j));
            r_cnt += 1;
        }
    }
    if (r_cnt > 0) {
        try launchMtpCatchupAsync(self, r_tids[0..r_cnt], r_slots[0..r_cnt], r_pos[0..r_cnt]);
    }
}

// Q31. Same order and alignment as Ml5SampleParams in mistral5_prefill.cuh.
// Arguments are passed by value to avoid separate GPU metadata transfers.
const Samplers = extern struct {
    seeds: [4]u64 = @splat(0),
    temps: [4]f32 = @splat(0),
    top_ps: [4]f32 = @splat(0),
    min_ps: [4]f32 = @splat(0),
    comptime {
        if (@sizeOf(@This()) != 80 or @offsetOf(@This(), "min_ps") != 64 or MAX_VERIFY_SEQS != 4)
            @compileError("CUDA sampler parameter layout mismatch");
    }
};

fn launchParallelSampler(self: anytype, n: usize, depth: usize, ids: CUdeviceptr, opts: *Samplers, step_major: bool) !void {
    var pdl = self.mtp.draft_logits;
    var pbl = self.logits_buf;
    var pdi = ids;
    var pot = self.mtp.d_sample_out;
    var pv: i32 = @intCast(self.cfg.vocab_size);
    var pd: i32 = @intCast(depth);
    var layout: i32 = @intFromBool(step_major);
    var args = [_]?*anyopaque{ &pdl, &pbl, &pdi, opts, &pot, &pv, &pd, &layout };
    try self.cuda.launchOn(self.stream, self.k.mtp_verify_sample_parallel, .{ @intCast(depth + 1), @intCast(n), 1 }, .{ 256, 1, 1 }, 0, &args);
}

fn finalizeSampler(tokens: []i32) i32 {
    const depth = tokens.len - 1;
    for (tokens[0..depth], 0..) |v, i| {
        if (v < 0) {
            tokens[i] = ~v;
            @memset(tokens[i + 1 ..], 0);
            return @intCast(i);
        }
    }
    return @intCast(depth);
}

test "parallel sampler accepts only proposals before the first rejection" {
    for (1..MTP_DEPTH + 1) |depth| {
        for (0..depth + 1) |accepted| {
            for ([_]i32{ 0, 1, 6, 123456, 262143 }) |residual| {
                var out: [VERIFY_K]i32 = @splat(-7);
                for (0..accepted) |j| out[j] = @intCast(j + 8);
                out[accepted] = if (accepted == depth) residual else ~residual;
                try std.testing.expectEqual(@as(i32, @intCast(accepted)), finalizeSampler(out[0 .. depth + 1]));
                for (0..accepted) |j| try std.testing.expectEqual(@as(i32, @intCast(j + 8)), out[j]);
                try std.testing.expectEqual(residual, out[accepted]);
                for (out[accepted + 1 .. depth + 1]) |v| try std.testing.expectEqual(@as(i32, 0), v);
                for (out[depth + 1 ..]) |v| try std.testing.expectEqual(@as(i32, -7), v);
            }
        }
    }
}

fn greedyMatches(target: []const i32, packed_ids: []const i32) i32 {
    std.debug.assert(target.len == packed_ids.len and target.len > 0);
    var j: usize = 0;
    while (j + 1 < target.len and target[j] == packed_ids[j + 1]) : (j += 1) {}
    return @intCast(j);
}

test "a greedy row in a mixed batch always stops at the first mismatch" {
    const ids = [_]i32{ 42, 43, 44, 45 };
    const pred = [_]i32{ 43, 44, 45, 46 };
    for (2..5) |k| {
        for (0..k) |j| {
            var out = pred;
            out[j] = 77;
            try std.testing.expectEqual(@as(i32, @intCast(j)), greedyMatches(out[0..k], ids[0..k]));
        }
    }
}

/// Eager draft chains, one shared target graph and rank-zero acceptance.
/// Every slot gets an independent sampler and GDP/conv rollback.
pub fn forwardSharedMtp(
    self: anytype,
    wire: *const SharedWire,
    n: usize,
    depth: usize,
    greedy: bool,
    out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
    out_counts: *[MAX_VERIFY_SEQS]usize,
) !void {
    const k = depth + 1;
    const rows = n * k;
    const dim_bytes: usize = self.cfg.dim * 2;
    const vocab_bytes: usize = @as(usize, self.cfg.vocab_size) * 2;
    const slots = wire.slots[0..n];
    var step_pos: [MAX_VERIFY_SEQS]i32 = undefined;
    var v_tids: [tp_plan.max_verify_rows]i32 = @splat(0);
    var v_slots: [tp_plan.max_verify_rows]i32 = undefined;
    var v_pos: [tp_plan.max_verify_rows]i32 = undefined;
    var seeds: [MTP_DEPTH][MAX_VERIFY_SEQS]u64 = undefined;
    for (0..n) |i| {
        const slot: usize = @intCast(slots[i]);
        try self.cuda.dtodAsync(self.mtp.h_cur + i * dim_bytes, self.mtp.slot_base_h + slot * dim_bytes, dim_bytes, self.stream);
        step_pos[i] = wire.positions[i] - 1;
        v_tids[i * k] = wire.tokens[i];
        for (0..k) |j| {
            v_slots[i * k + j] = slots[i];
            v_pos[i * k + j] = wire.positions[i] + @as(i32, @intCast(j));
        }
        for (0..depth) |j| seeds[j][i] = wire.seeds[i] ^ (@as(u64, j) *% 0x9E3779B97F4A7C15);
    }
    try self.uploadMtpSlotIds(slots);
    try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(wire.tokens[0..n]), self.stream);
    try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(step_pos[0..n]), self.stream);
    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(slots), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(v_tids[0..rows]), self.stream);
    try self.uploadSlotIds(v_slots[0..rows]);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(v_pos[0..rows]), self.stream);

    // The short path still writes every indexer key. Mixed or long slots
    // keep the normal sparse projection and score selection kernels.
    const short = self.short_decode and self.dsa_indexer_enabled and sharedShort(wire.positions[0..n], depth, self.cfg.dsa.topk);
    self.prefill_skip_dsa_topk = short;
    defer self.prefill_skip_dsa_topk = false;
    if (!greedy) {
        for (0..depth) |j| {
            const h_in = if (j % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
            const h_out = if (j % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
            try recordMtpLayer(self, h_in, h_out, @intCast(n), greedy);
            if (!greedy) {
                // Q56d: Write draft logits directly in step-major [j * n + i] order (zero 6 MiB dtodAsync copies!)
                const dl_step = self.mtp.draft_logits + j * n * vocab_bytes;
                if (self.sampled_shortlist) {
                    try types.launchDraftLmHeadShortlistLogits(self, h_out, dl_step, @intCast(n));
                } else {
                    try types.launchLmHeadFullLogits(self, h_out, dl_step, @intCast(n));
                }
                try types.launchSampleTopp(self, dl_step, wire.temps[0..n], wire.top_ps[0..n], wire.min_ps[0..n], seeds[j][0..n], self.mtp.d_mtp_out_ids, @intCast(n));
            }
            var pdo = self.mtp.d_mtp_out_ids;
            var pmt = self.mtp.d_mtp_tids;
            var pmp = self.mtp.d_mtp_pos;
            var pvt = self.d_token_ids;
            var pad = self.mtp.d_all_drafts;
            var pS: i32 = @intCast(n);
            var pst: i32 = @intCast(j);
            var pvk: i32 = @intCast(k);
            var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst, &pvk };
            try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
        }
    }

    self.prefill_skip_dsa_topk = false;
    const short_graph = if (short) self.shared_short_graphs[n - 1][depth - 1][@intFromBool(!greedy)] else null;
    const graph = short_graph orelse self.shared_target_graphs[n - 1][depth - 1][@intFromBool(!greedy)];
    if (graph) |g| {
        try cuda_api.check(self.cuda.cuGraphLaunch(g, self.stream));
    } else {
        self.prefill_skip_dsa_topk = short;
        if (greedy) try recordGreedyChain(self, n, depth);
        try self.recordBatch(@intCast(n), @intCast(k), true, true, greedy);
        self.prefill_skip_dsa_topk = false;
    }

    var h_toks: [tp_plan.max_verify_rows]i32 = @splat(0);
    var h_nacc: [MAX_VERIFY_SEQS]i32 = @splat(0);
    if (greedy) {
        var drafts: [tp_plan.max_verify_rows]i32 = undefined;
        var predictions: [tp_plan.max_verify_rows]i32 = undefined;
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(drafts[0 .. n * depth]), self.mtp.d_all_drafts, self.stream);
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(predictions[0..rows]), self.argmax_buf, self.stream);
        try self.cuda.syncStream(self.stream);
        for (0..n) |i| {
            var accepted: usize = 0;
            while (accepted < depth and predictions[i * k + accepted] == drafts[accepted * n + i]) : (accepted += 1) {
                h_toks[i * k + accepted] = drafts[accepted * n + i];
            }
            h_toks[i * k + accepted] = predictions[i * k + accepted];
            h_nacc[i] = @intCast(accepted);
        }
    } else {
        var mixed = false;
        var mixed_inputs: [tp_plan.max_verify_rows]i32 = undefined;
        var opts: Samplers = .{};
        for (0..n) |i| {
            if (wire.temps[i] <= 0) {
                mixed = true;
                var pbl = self.logits_buf + i * k * vocab_bytes;
                var pot = self.mtp.d_sample_out + i * k * @sizeOf(i32);
                var pv: i32 = @intCast(self.cfg.vocab_size);
                var pb: i32 = @intCast(k);
                var argmax_args = [_]?*anyopaque{ &pbl, &pot, &pb, &pv };
                try self.cuda.launchOn(self.stream, self.k.argmax_bf16_batch, .{ @intCast(k), 1, 1 }, .{ 256, 1, 1 }, 0, &argmax_args);
                continue;
            }
            opts.temps[i] = wire.temps[i];
            opts.top_ps[i] = wire.top_ps[i];
            opts.min_ps[i] = wire.min_ps[i];
            opts.seeds[i] = wire.seeds[i] ^ (@as(u64, depth) *% 0x9E3779B97F4A7C15);
        }
        try launchParallelSampler(self, n, depth, self.d_token_ids + @sizeOf(i32), &opts, true);
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(h_toks[0..rows]), self.mtp.d_sample_out, self.stream);
        if (mixed) try self.cuda.dtohAsync(std.mem.sliceAsBytes(mixed_inputs[0..rows]), self.d_token_ids, self.stream);
        try self.cuda.syncStream(self.stream);
        for (0..n) |i| {
            const row = h_toks[i * k ..][0..k];
            h_nacc[i] = if (wire.temps[i] <= 0) greedyMatches(row, mixed_inputs[i * k ..][0..k]) else finalizeSampler(row);
        }
    }
    try self.comm.checkRoceHealth();
    try self.comm.confirmRoce();
    if (self.tp.isDistributed()) {
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(h_toks[0..rows]));
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(h_nacc[0..n]));
    }

    var catch_tokens: [tp_plan.max_verify_rows]i32 = undefined;
    var catch_slots: [tp_plan.max_verify_rows]i32 = undefined;
    var catch_pos: [tp_plan.max_verify_rows]i32 = undefined;
    var catch_count: usize = 0;
    for (0..n) |i| {
        const slot: usize = @intCast(slots[i]);
        if (h_nacc[i] < 0 or h_nacc[i] > depth) return error.InvalidDraft;
        var accepted: usize = @intCast(h_nacc[i]);
        // EOS is the final output, even when it was a matched draft. Keep the
        // state just before EOS so a later prefix lookup sees the real history.
        for (0..accepted + 1) |j| {
            const token = h_toks[i * k + j];
            if (token < 0 or token >= self.cfg.vocab_size) return error.InvalidDraft;
            out_tokens[i][j] = @intCast(token);
            if (token == @import("chat.zig").Special.eos) {
                accepted = j;
                break;
            }
        }
        out_counts[i] = accepted + 1;
        try rollbackSlotSteps(self, slot, i, accepted, k);
        const base_h = self.mtp.verify_base_h + i * k * dim_bytes;
        try self.cuda.dtodAsync(self.mtp.slot_base_h + slot * dim_bytes, base_h + accepted * dim_bytes, dim_bytes, self.stream);
        if (accepted > 0) {
            try self.cuda.dtodAsync(self.mtp.h_cur + catch_count * dim_bytes, base_h, accepted * dim_bytes, self.stream);
        }
        for (0..accepted) |j| {
            catch_tokens[catch_count] = h_toks[i * k + j];
            catch_slots[catch_count] = slots[i];
            catch_pos[catch_count] = wire.positions[i] + @as(i32, @intCast(j));
            catch_count += 1;
        }
    }
    if (catch_count != 0) {
        try launchMtpCatchupAsync(self, catch_tokens[0..catch_count], catch_slots[0..catch_count], catch_pos[0..catch_count]);
    }
}

/// Copies 1 FP8 KV + DSA indexer K token from src_pos -> dst_pos across all Sparse MQA pools (Tree-2 win).
pub fn copyMqaKvPos(eng: anytype, slot: i32, src_pos: i32, dst_pos: i32) !void {
    if (src_pos == dst_pos) return;
    const ms: i32 = @intCast(eng.max_seq);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const id: i32 = @intCast(eng.cfg.dsa.head_dim);
    for (eng.mqa_pools, 0..) |mp, i| {
        if (!tp_plan.ownsPool(eng.kv_shard, eng.tp.rank, i)) continue;
        var pk = mp.k_pool;
        var pks = mp.ks_pool;
        var pv = mp.v_pool;
        var pvs = mp.vs_pool;
        var pki = mp.k_idx_pool;
        var pkis = mp.ks_idx_pool;
        var psl = eng.kv_pool.slotArg(slot);
        var psrc = src_pos;
        var pdst = dst_pos;
        var pms = ms;
        var phd = hd;
        var pid = id;
        var args = [_]?*anyopaque{ &pk, &pks, &pv, &pvs, &pki, &pkis, &psl, &psrc, &pdst, &pms, &phd, &pid };
        try eng.cuda.launchOn(eng.stream, eng.k.mqa_copy_kv_pos, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
}

/// Runs one B==1 MTP layer + MXFP4 shortlist draft lm_head + 1-shot RoCE ([id1, id2], [p1, p2]) merge.
pub fn recordMtpStepConf(eng: anytype, h_in_ptr: CUdeviceptr, h_out_ptr: CUdeviceptr) !void {
    try recordMtpLayer(eng, h_in_ptr, h_out_ptr, 1, false);
    const dim: i32 = @intCast(eng.cfg.dim);
    var pw = eng.draft_lm_w;
    var psc = eng.draft_lm_scale;
    var ptids = eng.draft_lm_ids;
    var px = h_out_ptr;
    var pv = eng.mtp.part_vals;
    var pi = eng.mtp.part_ids;
    var pv2 = eng.mtp.part_vals2;
    var pi2 = eng.mtp.part_ids2;
    var pse = eng.mtp.part_sumexp;
    var pb: i32 = 1;
    var pn: i32 = @intCast(eng.draft_lm_rows);
    var pk = dim;
    var pnp = LM_ARGMAX_PARTS;
    var args1 = [_]?*anyopaque{ &pw, &psc, &ptids, &px, &pv, &pi, &pv2, &pi2, &pse, &pb, &pn, &pk, &pnp };
    try eng.cuda.launchOn(eng.stream, eng.k.mxfp4_lm_head_argmax_conf_part, .{ @intCast(LM_ARGMAX_PARTS), 1, 1 }, .{ 128, 1, 1 }, 0, &args1);
    const r = eng.comm.roce.?;
    try r.draftConfMerge(&eng.cuda, eng.stream, pv, pi, pv2, pi2, pse, pnp, eng.mtp.d_conf_id, eng.mtp.d_conf_prob);
}

pub fn readAdaptiveConfThresh() f32 {
    if (std.c.getenv("TF_M5_MTP_CONF")) |v| {
        if (std.fmt.parseFloat(f32, std.mem.span(v))) |f| {
            if (f >= 0.0 and f <= 1.0) return f;
        } else |_| {}
    }
    return 0.36;
}

pub fn readAdaptiveConfCal() f32 {
    if (std.c.getenv("TF_M5_MTP_CAL")) |v| {
        if (std.fmt.parseFloat(f32, std.mem.span(v))) |f| {
            if (f > 0.1 and f <= 1.0) return f;
        } else |_| {}
    }
    return 0.78;
}

pub fn readTree2P2Thresh() f32 {
    if (std.c.getenv("TF_M5_TREE2_P2")) |v| {
        if (std.fmt.parseFloat(f32, std.mem.span(v))) |f| {
            if (f >= 0.0 and f <= 2.0) return f;
        } else |_| {}
    }
    return 0.32;
}

pub fn readTree2MaxP1() f32 {
    if (std.c.getenv("TF_M5_TREE2_MAXP1")) |v| {
        if (std.fmt.parseFloat(f32, std.mem.span(v))) |f| {
            if (f >= 0.0 and f <= 1.0) return f;
        } else |_| {}
    }
    return 0.65;
}

/// Confidence-Gated Adaptive MTP + Tree-2 Free Sibling Speculative Decode (depth 1..7, B=2..8 verify via CUDA Graphs!).
/// Appends root's top-2 sibling at index K-1 (0ms extra draft cost) when p2 >= tree2_p2 and p1 <= tree2_max_p1.
/// 100% lossless greedy verification!
pub fn forwardMtpAdaptive(
    self: anytype,
    slot: i32,
    cur_token: i32,
    pos: i32,
    max_drafts_cap: usize,
    thresh: f32,
    cal: f32,
    tree2_p2: f32,
    tree2_max_p1: f32,
    out_tokens: *[NGRAM_VERIFY_K]u32,
    out_count: *usize,
    out_drafted: *usize,
) !void {
    const sl: usize = @intCast(slot);
    const dim_bytes: usize = self.cfg.dim * 2;
    const max_d: usize = @min(max_drafts_cap, NGRAM_MAX_DRAFT);
    if (max_d == 0 or pos < 1 or @as(usize, @intCast(pos)) + max_d >= self.max_seq) return error.InvalidDraft;

    try self.cuda.dtodAsync(self.mtp.h_cur, self.mtp.slot_base_h + sl * dim_bytes, dim_bytes, self.stream);

    var drafts: [NGRAM_MAX_DRAFT]i32 = @splat(0);
    var v_tids: [NGRAM_VERIFY_K]i32 = @splat(0);
    var v_slots: [NGRAM_VERIFY_K]i32 = @splat(slot);
    var v_pos: [NGRAM_VERIFY_K]i32 = @splat(0);
    v_tids[0] = cur_token;

    var cur_d_tok: i32 = cur_token;
    var cur_d_pos: i32 = pos - 1;
    var num_drafts: usize = 0;
    var p_cum: f32 = 1.0;
    var sib_id: i32 = -1;
    var sib_p2: f32 = 0.0;
    var root_p1: f32 = 1.0;

    for (0..max_d) |d| {
        const t_arr = [_]i32{cur_d_tok};
        const s_arr = [_]i32{slot};
        const p_arr = [_]i32{cur_d_pos};
        try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(&t_arr), self.stream);
        try self.uploadMtpSlotIds(&s_arr);
        try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(&p_arr), self.stream);

        const step_short = cur_d_pos < @as(i32, @intCast(self.cfg.dsa.topk));
        const par: usize = d & 1;
        const g_opt = if (step_short and self.mtp_step_conf_graphs_short[par] != null)
            self.mtp_step_conf_graphs_short[par]
        else
            self.mtp_step_conf_graphs[par];
        if (g_opt) |g| {
            try cuda_api.check(self.cuda.cuGraphLaunch(g, self.stream));
        } else {
            const h_in = if (par == 0) self.mtp.h_cur else self.mtp.h_next;
            const h_out = if (par == 0) self.mtp.h_next else self.mtp.h_cur;
            try recordMtpStepConf(self, h_in, h_out);
        }

        var d_ids: [2]i32 = .{ 0, -1 };
        var d_probs: [2]f32 = .{ 0.0, 0.0 };
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(&d_ids), self.mtp.d_conf_id, self.stream);
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(&d_probs), self.mtp.d_conf_prob, self.stream);
        try self.cuda.syncStream(self.stream);
        try self.comm.checkRoceHealth();
        if (self.draft_confirm) {
            const start = if (self.profile_draft) monotonicNs() else 0;
            try self.comm.confirmRoce();
            if (self.profile_draft) self.draft_wait_ns += monotonicNs() -| start;
        }

        const d_id = d_ids[0];
        const d_prob = d_probs[0];
        if (d == 0) {
            root_p1 = d_prob;
            sib_id = d_ids[1];
            sib_p2 = d_probs[1];
        }

        drafts[d] = d_id;
        v_tids[d + 1] = d_id;
        num_drafts = d + 1;
        p_cum *= d_prob * cal;

        // Marginal tok/ms early stop: stop chaining once cumulative probability falls below threshold.
        if (p_cum < thresh) break;
        cur_d_tok = d_id;
        cur_d_pos += 1;
    }

    const can_tree = (num_drafts < max_d) and (sib_id >= 0) and (sib_id != drafts[0]) and
        (sib_p2 >= tree2_p2) and (root_p1 <= tree2_max_p1) and
        ((pos + @as(i32, @intCast(num_drafts + 1))) < @as(i32, @intCast(self.cfg.dsa.topk))) and
        (self.verify_tree_graphs_short[num_drafts + 1] != null);

    self.adaptive_used_tree = can_tree;
    const K: usize = if (can_tree) (num_drafts + 2) else (num_drafts + 1); // 2..8
    if (can_tree) {
        v_tids[K - 1] = sib_id;
    }
    for (0..K) |k| {
        v_slots[k] = slot;
        v_pos[k] = pos + @as(i32, @intCast(k));
    }
    const sl_arr = [_]i32{slot};
    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&sl_arr), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(v_tids[0..K]), self.stream);
    try self.uploadSlotIds(v_slots[0..K]);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(v_pos[0..K]), self.stream);

    if (can_tree) {
        try cuda_api.check(self.cuda.cuGraphLaunch(self.verify_tree_graphs_short[K - 1].?, self.stream));
    } else {
        const use_short = (pos + @as(i32, @intCast(K - 1))) < @as(i32, @intCast(self.cfg.dsa.topk));
        const vg = if (use_short and self.verify_k_graphs_short[K - 1] != null)
            self.verify_k_graphs_short[K - 1]
        else
            self.verify_k_graphs[K - 1];
        if (vg) |g| {
            try cuda_api.check(self.cuda.cuGraphLaunch(g, self.stream));
        } else {
            try self.recordBatch(1, @intCast(K), true, true, true);
        }
    }

    var preds: [NGRAM_VERIFY_K]i32 = undefined;
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(preds[0..K]), self.argmax_buf, self.stream);
    try self.cuda.syncStream(self.stream);
    try self.comm.checkRoceHealth();
    try self.comm.confirmRoce();

    if (self.tp.isDistributed()) {
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(preds[0..K]));
    }

    // Tree-2 sibling rescue: top-1 missed at root, but FREE top-2 sibling matched!
    if (can_tree and preds[0] == sib_id) {
        out_tokens[0] = @intCast(sib_id);
        out_tokens[1] = @intCast(preds[K - 1]);
        out_count.* = 2;
        out_drafted.* = num_drafts + 1;
        // GDP pools already hold the live final state (state after [root, sib_id]); copy 1 MQA KV entry K-1 -> 1.
        try copyMqaKvPos(self, slot, pos + @as(i32, @intCast(K - 1)), pos + 1);
        try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, self.mtp.verify_base_h + (K - 1) * dim_bytes, dim_bytes, self.stream);
        try self.cuda.dtodAsync(self.mtp.h_cur, self.mtp.verify_base_h, dim_bytes, self.stream);
        const rt = [_]i32{sib_id};
        const rs = [_]i32{slot};
        const rp = [_]i32{pos};
        try launchMtpCatchupAsync(self, &rt, &rs, &rp);
        return;
    }

    var n_acc: usize = 0;
    while (n_acc < num_drafts) : (n_acc += 1) {
        if (preds[n_acc] != drafts[n_acc]) break;
        out_tokens[n_acc] = @intCast(drafts[n_acc]);
    }
    out_tokens[n_acc] = @intCast(preds[n_acc]);
    out_count.* = n_acc + 1;
    out_drafted.* = if (can_tree) (num_drafts + 1) else num_drafts;

    try rollbackSlotSteps(self, sl, 0, n_acc, K);
    try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, self.mtp.verify_base_h + n_acc * dim_bytes, dim_bytes, self.stream);

    if (n_acc > 0) {
        var r_tids: [NGRAM_MAX_DRAFT]i32 = undefined;
        var r_slots: [NGRAM_MAX_DRAFT]i32 = undefined;
        var r_pos: [NGRAM_MAX_DRAFT]i32 = undefined;
        for (0..n_acc) |j| {
            r_tids[j] = drafts[j];
            r_slots[j] = slot;
            r_pos[j] = pos + @as(i32, @intCast(j));
        }
        try self.cuda.dtodAsync(self.mtp.h_cur, self.mtp.verify_base_h, n_acc * dim_bytes, self.stream);
        try launchMtpCatchupAsync(self, r_tids[0..n_acc], r_slots[0..n_acc], r_pos[0..n_acc]);
    }
}
/// Verify only the proposed continuation. The target supplies every emitted token.
pub fn forwardNgramVerify(
    self: anytype,
    slot: i32,
    cur_token: i32,
    draft_tokens: []const i32,
    pos: i32,
    out_tokens: *[NGRAM_VERIFY_K]u32,
    out_count: *usize,
) !void {
    if (draft_tokens.len < 2 or draft_tokens.len > NGRAM_MAX_DRAFT) return error.InvalidDraft;
    const K = draft_tokens.len + 1;
    if (pos < 1 or @as(usize, @intCast(pos)) + K > self.max_seq) return error.InvalidDraft;
    const sl: usize = @intCast(slot);
    const dim_bytes: usize = self.cfg.dim * 2;
    const sl_arr = [_]i32{slot};
    var v_tids: [NGRAM_VERIFY_K]i32 = undefined;
    var v_slots: [NGRAM_VERIFY_K]i32 = undefined;
    var v_pos: [NGRAM_VERIFY_K]i32 = undefined;
    v_tids[0] = cur_token;
    for (0..draft_tokens.len) |k| v_tids[k + 1] = draft_tokens[k];
    for (0..K) |k| {
        v_slots[k] = slot;
        v_pos[k] = pos + @as(i32, @intCast(k));
    }

    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&sl_arr), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(v_tids[0..K]), self.stream);
    try self.uploadSlotIds(v_slots[0..K]);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(v_pos[0..K]), self.stream);

    const use_short = (pos + @as(i32, @intCast(K - 1))) < @as(i32, @intCast(self.cfg.dsa.topk));
    const ngraph = if (use_short and self.verify_k_graphs_short[K - 1] != null)
        self.verify_k_graphs_short[K - 1]
    else
        self.verify_k_graphs[K - 1];
    if (ngraph) |ng| {
        try cuda_api.check(self.cuda.cuGraphLaunch(ng, self.stream));
    } else {
        try self.recordBatch(1, @intCast(K), true, true, true);
    }

    var preds: [NGRAM_VERIFY_K]i32 = undefined;
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(preds[0..K]), self.argmax_buf, self.stream);
    try self.cuda.syncStream(self.stream);
    try self.comm.checkRoceHealth();
    try self.comm.confirmRoce();

    if (self.tp.isDistributed()) {
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(preds[0..K]));
    }

    var n_acc: usize = 0;
    while (n_acc < draft_tokens.len) : (n_acc += 1) {
        if (preds[n_acc] != draft_tokens[n_acc]) break;
        out_tokens[n_acc] = @intCast(draft_tokens[n_acc]);
    }
    out_tokens[n_acc] = @intCast(preds[n_acc]);
    out_count.* = n_acc + 1;

    try rollbackSlotSteps(self, sl, 0, n_acc, K);
    // Keep MTP's KV + slot_base_h 100% synchronized in case the next round uses MTP-5!
    if (self.mtp_enabled and self.mtp.w.loaded) {
        // Token `cur_token` at pos-1 (using old slot_base_h) + accepted drafts j=0..n_acc-1 at pos+j (using verify_base_h[j]).
        var r_tids: [NGRAM_VERIFY_K]i32 = undefined;
        var r_slots: [NGRAM_VERIFY_K]i32 = undefined;
        var r_pos: [NGRAM_VERIFY_K]i32 = undefined;
        r_tids[0] = cur_token;
        r_slots[0] = slot;
        r_pos[0] = pos - 1;
        try self.cuda.dtodAsync(self.mtp.h_cur, self.mtp.slot_base_h + sl * dim_bytes, dim_bytes, self.stream);
        for (0..n_acc) |j| {
            r_tids[j + 1] = draft_tokens[j];
            r_slots[j + 1] = slot;
            r_pos[j + 1] = pos + @as(i32, @intCast(j));
        }
        if (n_acc != 0) try self.cuda.dtodAsync(self.mtp.h_cur + dim_bytes, self.mtp.verify_base_h, n_acc * dim_bytes, self.stream);
        try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, self.mtp.verify_base_h + n_acc * dim_bytes, dim_bytes, self.stream);
        try launchMtpCatchupAsync(self, r_tids[0 .. n_acc + 1], r_slots[0 .. n_acc + 1], r_pos[0 .. n_acc + 1]);
    }
}

/// Lossless sampled MTP-3 speculative decode for B==1 using explicit deterministic seeds[4] (lockstep across TP ranks).
pub fn forwardMtpSampledWithSeeds(
    self: anytype,
    slot: i32,
    cur_token: i32,
    pos: i32,
    temp: f32,
    top_p: f32,
    min_p: f32,
    seeds: [VERIFY_K]u64,
    depth_in: usize,
    out_tokens: *[VERIFY_K]u32,
    out_count: *usize,
) !void {
    const depth: usize = if (depth_in == 0 or depth_in > MTP_DEPTH) MTP_DEPTH else depth_in;
    const vk: usize = depth + 1;
    const sl: usize = @intCast(slot);
    const dim_bytes: usize = self.cfg.dim * 2;
    const vocab: usize = self.cfg.vocab_size;
    const vocab_bytes: usize = vocab * 2;

    try self.cuda.dtodAsync(self.mtp.h_cur, self.mtp.slot_base_h + sl * dim_bytes, dim_bytes, self.stream);
    const step_pos = [_]i32{pos - 1};
    const sl_arr = [_]i32{slot};
    const ct_arr = [_]i32{cur_token};
    var v_tids: [VERIFY_K]i32 = @splat(0);
    var v_slots: [VERIFY_K]i32 = @splat(slot);
    var v_pos: [VERIFY_K]i32 = undefined;
    v_tids[0] = cur_token;
    for (0..vk) |k| v_pos[k] = pos + @as(i32, @intCast(k));

    try self.uploadMtpSlotIds(&sl_arr);
    try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(&ct_arr), self.stream);
    try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(&step_pos), self.stream);
    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&sl_arr), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(v_tids[0..vk]), self.stream);
    try self.uploadSlotIds(v_slots[0..vk]);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(v_pos[0..vk]), self.stream);

    const use_short = self.short_decode and pos + @as(i32, @intCast(depth)) < self.cfg.dsa.topk;
    self.prefill_skip_dsa_topk = use_short;
    defer self.prefill_skip_dsa_topk = false;
    // 1. Draft `depth` tokens on GPU with sampled logits saved in mtp.draft_logits[0..depth-1].
    const t_arr = [_]f32{temp};
    const tp_arr = [_]f32{top_p};
    const mp_arr = [_]f32{min_p};
    var sd_arrs: [MTP_DEPTH][1]u64 = undefined;
    for (0..depth) |d| sd_arrs[d] = .{seeds[d]};
    for (0..depth) |d| {
        const h_in = if (d % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
        const h_out = if (d % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
        try recordMtpLayer(self, h_in, h_out, 1, false);
        const dl_ptr = self.mtp.draft_logits + d * vocab_bytes;
        if (self.sampled_shortlist and self.draft_lm_w != 0 and self.draft_lm_all_ids != 0) {
            try types.launchDraftLmHeadShortlistLogits(self, h_out, dl_ptr, 1);
        } else {
            try types.launchLmHeadFullLogits(self, h_out, dl_ptr, 1);
        }
        try types.launchSampleTopp(self, dl_ptr, &t_arr, &tp_arr, &mp_arr, &sd_arrs[d], self.mtp.d_mtp_out_ids, 1);
        var pdo = self.mtp.d_mtp_out_ids;
        var pmt = self.mtp.d_mtp_tids;
        var pmp = self.mtp.d_mtp_pos;
        var pvt = self.d_token_ids;
        var pad = self.mtp.d_all_drafts;
        var pS: i32 = 1;
        var pst: i32 = @intCast(d);
        var pvk: i32 = @intCast(vk);
        var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst, &pvk };
        try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
    }

    // 2. Run (depth+1)-token base verify (pre-captured CUDA Graph for depth=1..MTP_DEPTH).
    const sampled_g = if (depth == MTP_DEPTH)
        (if (use_short and self.sampled_short != null) self.sampled_short else self.verify_sampled_graph)
    else if (use_short and self.shared_short_graphs[0][depth - 1][1] != null)
        self.shared_short_graphs[0][depth - 1][1]
    else
        self.shared_target_graphs[0][depth - 1][1];
    if (sampled_g) |sg| {
        try cuda_api.check(self.cuda.cuGraphLaunch(sg, self.stream));
    } else {
        try self.recordBatch(1, @intCast(vk), true, true, false);
    }

    // Exact independent rejection decisions and a single read of the token IDs.
    var opts: Samplers = .{};
    opts.temps[0] = temp;
    opts.top_ps[0] = top_p;
    opts.min_ps[0] = min_p;
    opts.seeds[0] = seeds[MTP_DEPTH];
    try launchParallelSampler(self, 1, depth, self.mtp.d_all_drafts, &opts, false);
    var h_toks: [VERIFY_K]i32 = @splat(0);
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(h_toks[0..vk]), self.mtp.d_sample_out, self.stream);
    try self.cuda.syncStream(self.stream);
    var h_nacc = finalizeSampler(h_toks[0..vk]);
    try self.comm.checkRoceHealth();
    try self.comm.confirmRoce();

    // Authoritative Rank 0 decision broadcast guarantees identical rollback and MTP catch-up on both ranks.
    if (self.tp.isDistributed()) {
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(h_toks[0..vk]));
        try self.comm.broadcastDecision(std.mem.asBytes(&h_nacc));
    }

    const n_acc: usize = @intCast(@max(0, @min(h_nacc, @as(i32, @intCast(depth)))));
    for (0..n_acc + 1) |k| out_tokens[k] = @intCast(h_toks[k]);
    out_count.* = n_acc + 1;

    try rollbackSlotSteps(self, sl, 0, n_acc, vk);
    try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, self.mtp.verify_base_h + n_acc * dim_bytes, dim_bytes, self.stream);
    if (n_acc > 0) {
        var r_tids: [MTP_DEPTH]i32 = undefined;
        var r_slots: [MTP_DEPTH]i32 = undefined;
        var r_pos: [MTP_DEPTH]i32 = undefined;
        for (0..n_acc) |j| {
            r_tids[j] = h_toks[j];
            r_slots[j] = slot;
            r_pos[j] = pos + @as(i32, @intCast(j));
        }
        try self.cuda.dtodAsync(self.mtp.h_cur, self.mtp.verify_base_h, n_acc * dim_bytes, self.stream);
        try launchMtpCatchupAsync(self, r_tids[0..n_acc], r_slots[0..n_acc], r_pos[0..n_acc]);
    }
}

/// Lossless batched B=2 sampled MTP (depth=3 -> vk=4, 8 verify rows) with exact temp + top_p + min_p.
/// Lockstep across TP ranks via deterministic seeds and authoritative Rank 0 decision broadcast.
pub fn forwardMtpSampledB2WithSeeds(
    self: anytype,
    slots: [2]i32,
    cur_tokens: [2]i32,
    positions: [2]i32,
    temps: [2]f32,
    top_ps: [2]f32,
    min_ps: [2]f32,
    seeds: [2][4]u64,
    out_tokens: *[2][VERIFY_K]u32,
    out_counts: *[2]usize,
) !void {
    const depth: usize = 3;
    const vk: usize = 4; // 2 * 4 = 8 <= max_verify_rows
    const dim_bytes: usize = self.cfg.dim * 2;
    const vocab: usize = self.cfg.vocab_size;
    const vocab_bytes: usize = vocab * 2;

    var step_pos: [2]i32 = undefined;
    var v_tids: [2 * vk]i32 = @splat(0);
    var v_slots: [2 * vk]i32 = undefined;
    var v_pos: [2 * vk]i32 = undefined;
    var max_end_pos: i32 = 0;
    for (0..2) |s| {
        const sl: usize = @intCast(slots[s]);
        try self.cuda.dtodAsync(self.mtp.h_cur + s * dim_bytes, self.mtp.slot_base_h + sl * dim_bytes, dim_bytes, self.stream);
        step_pos[s] = positions[s] - 1;
        v_tids[s * vk] = cur_tokens[s];
        for (0..vk) |k| {
            v_slots[s * vk + k] = slots[s];
            const pk = positions[s] + @as(i32, @intCast(k));
            v_pos[s * vk + k] = pk;
            if (pk > max_end_pos) max_end_pos = pk;
        }
    }

    try self.uploadMtpSlotIds(&slots);
    try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(&cur_tokens), self.stream);
    try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(&step_pos), self.stream);
    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&slots), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(&v_tids), self.stream);
    try self.uploadSlotIds(&v_slots);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(&v_pos), self.stream);

    const use_short = self.short_decode and max_end_pos < @as(i32, @intCast(self.cfg.dsa.topk));
    self.prefill_skip_dsa_topk = use_short;
    defer self.prefill_skip_dsa_topk = false;

    // 1. Draft depth=3 tokens for both sequences in parallel (interleaved draft_logits[d * 2 + s]).
    for (0..depth) |d| {
        const h_in = if (d % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
        const h_out = if (d % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
        try recordMtpLayer(self, h_in, h_out, 2, false);
        const dl_ptr = self.mtp.draft_logits + (d * 2) * vocab_bytes;
        if (self.sampled_shortlist and self.draft_lm_w != 0 and self.draft_lm_all_ids != 0) {
            try types.launchDraftLmHeadShortlistLogits(self, h_out, dl_ptr, 2);
        } else {
            try types.launchLmHeadFullLogits(self, h_out, dl_ptr, 2);
        }
        const d_seeds = [_]u64{ seeds[0][d], seeds[1][d] };
        try types.launchSampleTopp(self, dl_ptr, &temps, &top_ps, &min_ps, &d_seeds, self.mtp.d_mtp_out_ids, 2);
        var pdo = self.mtp.d_mtp_out_ids;
        var pmt = self.mtp.d_mtp_tids;
        var pmp = self.mtp.d_mtp_pos;
        var pvt = self.d_token_ids;
        var pad = self.mtp.d_all_drafts;
        var pS: i32 = 2;
        var pst: i32 = @intCast(d);
        var pvk: i32 = @intCast(vk);
        var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst, &pvk };
        try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
    }

    // 2. Run 2x4=8 token base verify (CUDA Graph when captured) writing full logits_buf[0..7].
    const sampled_g = if (use_short and self.verify_b2_sampled_short != null)
        self.verify_b2_sampled_short
    else
        self.verify_b2_sampled_graph;
    if (sampled_g) |sg| {
        try cuda_api.check(self.cuda.cuGraphLaunch(sg, self.stream));
    } else {
        try self.recordBatch(2, @intCast(vk), true, true, false);
    }

    // 3. Batched lossless GPU speculative rejection sampling (2 CTAs in parallel!).
    const v_seeds = [_]u64{ seeds[0][depth], seeds[1][depth] };
    try self.cuda.htodAsync(self.d_seeds, std.mem.sliceAsBytes(&v_seeds), self.stream);
    {
        var pdl = self.mtp.draft_logits;
        var pbl = self.logits_buf;
        var pdi = self.mtp.d_all_drafts;
        var pt = self.d_temps;
        var ptp = self.d_top_ps;
        var pmp = self.d_min_ps;
        var psd = self.d_seeds;
        var pot = self.mtp.d_sample_out;
        var pna = self.mtp.d_sample_nacc;
        var pS: i32 = 2;
        var pv: i32 = @intCast(vocab);
        var pd: i32 = @intCast(depth);
        var args = [_]?*anyopaque{ &pdl, &pbl, &pdi, &pt, &ptp, &pmp, &psd, &pot, &pna, &pS, &pv, &pd };
        try self.cuda.launchOn(self.stream, self.k.mtp_verify_sample_batch, .{ 2, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    var h_toks: [2 * vk]i32 = undefined;
    var h_nacc: [2]i32 = .{ 0, 0 };
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(&h_toks), self.mtp.d_sample_out, self.stream);
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(&h_nacc), self.mtp.d_sample_nacc, self.stream);
    try self.cuda.syncStream(self.stream);
    try self.comm.checkRoceHealth();
    try self.comm.confirmRoce();

    if (self.tp.isDistributed()) {
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(&h_toks));
        try self.comm.broadcastDecision(std.mem.sliceAsBytes(&h_nacc));
    }

    var r_tids: [NGRAM_VERIFY_K]i32 = undefined;
    var r_slots: [NGRAM_VERIFY_K]i32 = undefined;
    var r_pos: [NGRAM_VERIFY_K]i32 = undefined;
    var r_cnt: usize = 0;

    for (0..2) |s| {
        const sl: usize = @intCast(slots[s]);
        const n_acc: usize = @intCast(@max(0, @min(h_nacc[s], @as(i32, @intCast(depth)))));
        for (0..n_acc + 1) |k| out_tokens[s][k] = @intCast(h_toks[s * vk + k]);
        out_counts[s] = n_acc + 1;
        try rollbackSlotSteps(self, sl, s, n_acc, vk);
        try self.cuda.dtodAsync(
            self.mtp.slot_base_h + sl * dim_bytes,
            self.mtp.verify_base_h + (s * vk + n_acc) * dim_bytes,
            dim_bytes,
            self.stream,
        );
        for (0..n_acc) |j| {
            try self.cuda.dtodAsync(
                self.mtp.h_cur + r_cnt * dim_bytes,
                self.mtp.verify_base_h + (s * vk + j) * dim_bytes,
                dim_bytes,
                self.stream,
            );
            r_tids[r_cnt] = h_toks[s * vk + j];
            r_slots[r_cnt] = slots[s];
            r_pos[r_cnt] = positions[s] + @as(i32, @intCast(j));
            r_cnt += 1;
        }
    }
    if (r_cnt > 0) {
        try launchMtpCatchupAsync(self, r_tids[0..r_cnt], r_slots[0..r_cnt], r_pos[0..r_cnt]);
    }
}

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts) != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn recordGreedyChain(self: anytype, n: usize, depth: usize) !void {
    const k = depth + 1;
    for (0..depth) |j| {
        const h_in = if (j % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
        const h_out = if (j % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
        try recordMtpLayer(self, h_in, h_out, @intCast(n), true);
        var pdo = self.mtp.d_mtp_out_ids;
        var pmt = self.mtp.d_mtp_tids;
        var pmp = self.mtp.d_mtp_pos;
        var pvt = self.d_token_ids;
        var pad = self.mtp.d_all_drafts;
        var pS: i32 = @intCast(n);
        var pst: i32 = @intCast(j);
        var pvk: i32 = @intCast(k);
        var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst, &pvk };
        try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
    }
}

pub fn verifyCopy(self: anytype, batch: *const copy.Batch, n: usize, k: usize) !copy.Output {
    const total = n * k;
    const dim_bytes: usize = self.cfg.dim * 2;
    var slots: [copy.rows]i32 = undefined;
    var positions: [copy.rows]i32 = undefined;
    for (0..n) |i| {
        for (0..k) |j| {
            slots[i * k + j] = batch.slots[i];
            positions[i * k + j] = batch.pos[i] + @as(i32, @intCast(j));
        }
    }
    try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(batch.slots[0..n]), self.stream);
    try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(batch.ids[0..total]), self.stream);
    try self.uploadSlotIds(slots[0..total]);
    try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(positions[0..total]), self.stream);
    const short = self.short_decode and self.dsa_indexer_enabled and sharedShort(batch.pos[0..n], k - 1, self.cfg.dsa.topk);
    const graph = self.copy_targets[n - 1][@intFromBool(short)] orelse return error.InvalidDraft;
    try cuda_api.check(self.cuda.cuGraphLaunch(graph, self.stream));
    var preds: [copy.rows]i32 = undefined;
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(preds[0..total]), self.argmax_buf, self.stream);
    try self.cuda.syncStream(self.stream);
    try self.comm.checkRoceHealth();
    try self.comm.confirmRoce();
    if (self.tp.isDistributed()) try self.comm.broadcastDecision(std.mem.sliceAsBytes(preds[0..total]));
    const out = try copy.accept(batch, preds[0..total], n, k, self.cfg.vocab_size);
    var ct: [copy.rows]i32 = undefined;
    var cs: [copy.rows]i32 = undefined;
    var cp: [copy.rows]i32 = undefined;
    var cursor: usize = 0;
    for (0..n) |i| {
        const sl: usize = @intCast(batch.slots[i]);
        const matched = out.len[i] - 1;
        try rollbackSlotSteps(self, sl, i, matched, k);
        // No neural draft has executed. Include the current token in the
        // MTP catch-up using the old slot hidden vector before replacing it.
        const h = self.mtp.verify_base_h + i * k * dim_bytes;
        const old_h = self.mtp.slot_base_h + sl * dim_bytes;
        try self.cuda.dtodAsync(self.mtp.h_cur + cursor * dim_bytes, old_h, dim_bytes, self.stream);
        if (matched > 0) try self.cuda.dtodAsync(self.mtp.h_cur + (cursor + 1) * dim_bytes, h, matched * dim_bytes, self.stream);
        try self.cuda.dtodAsync(old_h, h + matched * dim_bytes, dim_bytes, self.stream);
        for (0..out.len[i]) |j| {
            ct[cursor] = batch.ids[i * k + j];
            cs[cursor] = batch.slots[i];
            cp[cursor] = batch.pos[i] - 1 + @as(i32, @intCast(j));
            cursor += 1;
        }
    }
    try launchMtpCatchupAsync(self, ct[0..cursor], cs[0..cursor], cp[0..cursor]);
    return out;
}
