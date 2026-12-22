// Modified for Q7 on 2026-12-20.
// Modified for Q6 on 2026-12-20.
// Modified for Q5 on 2026-12-20.
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! Mistral 5 batched M=B continuous decode, chunked prefill, and MTP-3 verify CUDA engine.
const std = @import("std");
const copy = @import("verified_copy.zig");
const kv_pool_mod = @import("kv_pool.zig");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const astra = @import("astra.zig");
const types = @import("cuda_types.zig");
const mtp_mod = @import("cuda_mtp.zig");
const cublas_mod = @import("cuda_cublas.zig");
const prefix_mod = @import("cuda_prefix.zig");
const tp_plan = @import("tp_plan.zig");
const tp_comm = @import("tp_comm.zig");
const Allocator = std.mem.Allocator;
const Cuda = cuda_api.Cuda;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUstream = cuda_api.CUstream;

pub const Fp8Linear = types.Fp8Linear;
pub const Kernels = types.Kernels;
pub const WideConnWeights = types.WideConnWeights;
pub const LayerWeights = types.LayerWeights;
pub const GdpPool = types.GdpPool;
pub const MqaPool = types.MqaPool;
pub const MAX_PREFILL_CHUNK = types.MAX_PREFILL_CHUNK;
pub const MAX_DECODE_SLOTS = types.MAX_DECODE_SLOTS;
pub const MTP_DEPTH = mtp_mod.MTP_DEPTH;
pub const VERIFY_K = mtp_mod.VERIFY_K;
pub const NGRAM_MAX_DRAFT = mtp_mod.NGRAM_MAX_DRAFT;
pub const NGRAM_VERIFY_K = mtp_mod.NGRAM_VERIFY_K;
pub const MAX_VERIFY_SEQS = mtp_mod.MAX_VERIFY_SEQS;

pub const LoadOptions = struct {
    enable_mtp: bool = true,
    allow_sliding_window: bool = false,
    check_memory_budget: bool = true,
    host_ram_bytes: u64 = 121 * (@as(u64, 1) << 30),
    ram_reserve_bytes: u64 = 10 * (@as(u64, 1) << 30),
    manifest_path: ?[]const u8 = null,
    k3_masks_path: ?[]const u8 = null,
};

pub const MAX_PROF_SPANS: usize = 2048;

pub const EventProfPool = struct {
    chunk_start: cuda_api.CUevent = null,
    chunk_end: cuda_api.CUevent = null,
    starts: []cuda_api.CUevent = &.{},
    ends: []cuda_api.CUevent = &.{},
    accs: []?*u64 = &.{},
    layers: [MAX_PROF_SPANS]u8 = @splat(0),
    count: usize = 0,
    dropped: usize = 0,

    pub fn init(a: Allocator, cuda: *const Cuda) !EventProfPool {
        var pool = EventProfPool{};
        errdefer pool.deinit(a, cuda);
        try cuda_api.check(cuda.cuEventCreate(&pool.chunk_start, 0));
        try cuda_api.check(cuda.cuEventCreate(&pool.chunk_end, 0));
        pool.starts = try a.alloc(cuda_api.CUevent, MAX_PROF_SPANS);
        @memset(pool.starts, null);
        pool.ends = try a.alloc(cuda_api.CUevent, MAX_PROF_SPANS);
        @memset(pool.ends, null);
        pool.accs = try a.alloc(?*u64, MAX_PROF_SPANS);
        @memset(pool.accs, null);
        for (0..MAX_PROF_SPANS) |i| {
            try cuda_api.check(cuda.cuEventCreate(&pool.starts[i], 0));
            try cuda_api.check(cuda.cuEventCreate(&pool.ends[i], 0));
        }
        return pool;
    }

    pub fn deinit(self: *EventProfPool, a: Allocator, cuda: *const Cuda) void {
        if (self.chunk_start != null) _ = cuda.cuEventDestroy_v2(self.chunk_start);
        if (self.chunk_end != null) _ = cuda.cuEventDestroy_v2(self.chunk_end);
        for (self.starts) |ev| if (ev != null) {
            _ = cuda.cuEventDestroy_v2(ev);
        };
        for (self.ends) |ev| if (ev != null) {
            _ = cuda.cuEventDestroy_v2(ev);
        };
        if (self.starts.len > 0) a.free(self.starts);
        if (self.ends.len > 0) a.free(self.ends);
        if (self.accs.len > 0) a.free(self.accs);
        self.* = .{};
    }

    pub fn reset(self: *EventProfPool) void {
        if (self.count > 0) @memset(self.accs[0..self.count], null);
        self.count = 0;
        self.dropped = 0;
    }
};

pub const LayerSample = struct {
    routed: PrefillProf = .{},
    route_ns: u64 = 0,
    join_ns: u64 = 0,
    ar1_ns: u64 = 0,
    ar2_ns: u64 = 0,
};

pub const PrefillProf = struct {
    active: bool = false,
    use_events: bool = false,
    exl3_b1_ns: u64 = 0,
    exl3_leg_ns: u64 = 0,
    mxfp8_ns: u64 = 0,
    bf16_gemm_ns: u64 = 0,
    gdp_core_ns: u64 = 0,
    dsa_idx_ns: u64 = 0,
    mqa_attn_ns: u64 = 0,
    moe_prep_ns: u64 = 0,
    moe_w1_ns: u64 = 0,
    moe_w2_ns: u64 = 0,
    moe_join_ns: u64 = 0,
    nccl_ar1_ns: u64 = 0,
    nccl_ar2_ns: u64 = 0,
    mtp_ns: u64 = 0,
};

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts) != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub const Engine = struct {
    a: Allocator,
    cuda: Cuda,
    stream: CUstream,
    k: Kernels,
    cfg: config_mod.Config,
    tp: tp_plan.TpConfig = tp_plan.TpConfig.single,
    comm: tp_comm.TpComm,
    mtp_enabled: bool = false,
    has_exl3: bool = false,
    dsa_indexer_enabled: bool = false,
    mtp_dsa_indexer_enabled: bool = false,
    dsa_nq: i32 = 1,
    fused_rollback: bool = false,
    short_decode: bool = false,
    short_decode_b2: bool = true,
    tail_guard: u8 = 0,
    mark_base: CUdeviceptr = 0,
    mark_len: i32 = 0,
    mark_layers: usize = 0,
    interleave: bool = false,
    prefill_chunk: usize = 4096,
    options: astra.Options = .{},
    cache: astra.WeightCache = .{},
    branch: astra.Branch = .{},
    dsa_start: usize = 0,
    route_layer: usize = 0,
    layer_samples: [128]LayerSample = @splat(.{}),
    sample_routes: bool = false,
    capture_routes: bool = false,

    draft_confirm: bool = true,
    profile_draft: bool = false,
    profile_prefill: u8 = 0, // 0=off, 1=legacy syncStream, 2=zero-sync CUDA events
    prof: PrefillProf = .{},
    prof_events: EventProfPool = .{},
    exl3_prefill_mode: u8 = 0, // 0=legacy, 1=FP8 cuBLASLt, 2=BF16 cuBLASLt
    exl3_prefill_min_b: i32 = 64,
    moe_prefill_tile: u8 = 0, // 0=legacy (M=8/M=16), 32=B2-b M=32, 64=B2-b M=64
    moe_mxfp8: bool = false,
    moe_ordered_all: bool = true,
    wide_bf16: bool = false,
    dsa_tc_fp8: bool = false,
    b1_unrot: u8 = 0,
    b1_fused_act: bool = false,
    b1_fused_amax: bool = false,
    b1_autotune: bool = false,
    mqa_f16: bool = false,
    gdp_fused: bool = false,
    gdp_wy: bool = false,
    ar2_overlap: bool = false,
    stream_prio: bool = false,
    ar_fp8: bool = false,
    ar_fp8_send: CUdeviceptr = 0,
    ar_fp8_recv: CUdeviceptr = 0,
    ar_fp8_cap: usize = 0,
    sampled_shortlist: bool = true,
    draft_wait_ns: u64 = 0,
    adaptive_used_tree: bool = false,
    decode_short: [MAX_DECODE_SLOTS][2]?cuda_api.CUgraphExec = @splat(@splat(null)),
    sampled_short: ?cuda_api.CUgraphExec = null,
    prefill_skip_dsa_topk: bool = false,
    verify_sib_last: bool = false,
    embed_kind: types.LinearKind = .none,
    max_seq: u32,
    num_slots: u32,

    tok_embeddings: CUdeviceptr = 0,
    embed_mxfp8_scale: CUdeviceptr = 0,
    embed_exl3: Fp8Linear = .{},
    readout_logit: CUdeviceptr = 0,
    final_norm: CUdeviceptr = 0,
    lm_head: Fp8Linear = .{},
    // Fast MXFP4 Latin+Code shortlist draft lm_head (used ONLY by MTP drafter; base verify uses full lm_head!)
    draft_lm_w: CUdeviceptr = 0,
    draft_lm_scale: CUdeviceptr = 0,
    draft_lm_ids: CUdeviceptr = 0,
    draft_lm_all_ids: CUdeviceptr = 0,
    draft_lm_rows: u32 = 0,

    layers: []LayerWeights,
    gdp_pools: []GdpPool,
    mqa_pools: []MqaPool,
    decode_graphs: []?cuda_api.CUgraphExec,
    decode_greedy_graphs: []?cuda_api.CUgraphExec,
    verify_graphs: [MAX_VERIFY_SEQS]?cuda_api.CUgraphExec = @splat(null),
    verify_graphs_short: [MAX_VERIFY_SEQS]?cuda_api.CUgraphExec = @splat(null),
    verify_b2_graphs: [MTP_DEPTH]?cuda_api.CUgraphExec = @splat(null),
    verify_b2_graphs_short: [MTP_DEPTH]?cuda_api.CUgraphExec = @splat(null),
    verify_sampled_graph: ?cuda_api.CUgraphExec = null,
    copy_targets: [copy.lanes][2]?cuda_api.CUgraphExec = @splat(@splat(null)),
    shared_mtp_cap: u8 = 0,
    shared_target_graphs: [MAX_VERIFY_SEQS][mtp_mod.MAX_SHARED_DRAFTS][2]?cuda_api.CUgraphExec = @splat(@splat(@splat(null))),
    shared_short_graphs: [MAX_VERIFY_SEQS][mtp_mod.MAX_SHARED_DRAFTS][2]?cuda_api.CUgraphExec = @splat(@splat(@splat(null))),
    verify_b2_sampled_graph: ?cuda_api.CUgraphExec = null,
    verify_b2_sampled_short: ?cuda_api.CUgraphExec = null,
    verify_k_graphs: [NGRAM_VERIFY_K]?cuda_api.CUgraphExec = @splat(null),
    verify_k_graphs_short: [NGRAM_VERIFY_K]?cuda_api.CUgraphExec = @splat(null),
    verify_tree_graphs_short: [NGRAM_VERIFY_K]?cuda_api.CUgraphExec = @splat(null),
    mtp_step_conf_graphs: [2]?cuda_api.CUgraphExec = @splat(null),
    mtp_step_conf_graphs_short: [2]?cuda_api.CUgraphExec = @splat(null),
    mtp_catchup_graphs: [mtp_mod.CATCHUP_MAX]?cuda_api.CUgraphExec = @splat(null),
    mtp: mtp_mod.MtpRuntime = .{},
    cublas: ?cublas_mod.CublasLt = null,
    prefix: prefix_mod.PrefixCache = .{},
    retired: @import("retire.zig").Cache = .{},
    allocs: std.ArrayList(CUdeviceptr) = .empty,

    d_token_ids: CUdeviceptr = 0,
    d_slot_ids: CUdeviceptr = 0,
    d_seq_slots: CUdeviceptr = 0,
    d_positions: CUdeviceptr = 0,
    streams: CUdeviceptr = 0,
    vision_ids: []const u32 = &.{},
    norm_buf: CUdeviceptr = 0,
    shortcut_buf: CUdeviceptr = 0,
    mixer_out: CUdeviceptr = 0,
    ffn_in: CUdeviceptr = 0,
    ffn_out: CUdeviceptr = 0,
    tp_moe_buf: CUdeviceptr = 0,
    shared_out: CUdeviceptr = 0,
    routed_out: CUdeviceptr = 0,
    dense_inter: CUdeviceptr = 0,
    gdp_q: CUdeviceptr = 0,
    gdp_k: CUdeviceptr = 0,
    gdp_v: CUdeviceptr = 0,
    gdp_q_c: CUdeviceptr = 0,
    gdp_k_c: CUdeviceptr = 0,
    gdp_v_c: CUdeviceptr = 0,
    gdp_gate: CUdeviceptr = 0,
    gdp_decay_logit: CUdeviceptr = 0,
    gdp_beta_logit: CUdeviceptr = 0,
    gdp_g: CUdeviceptr = 0,
    gdp_out: CUdeviceptr = 0,
    gdp_norm_out: CUdeviceptr = 0,
    kv_shard: bool = false,
    kv_pool: kv_pool_mod.KvPool = .{},
    prefill_stage: bool = false,
    group_kv: bool = false,
    expert_pipeline: u8 = 0,
    adaptive_shared: bool = false,
    prefill_slot: usize = 0,
    stage_pool: MqaPool = .{},
    stage_ids: CUdeviceptr = 0,
    peer_q: CUdeviceptr = 0,
    mqa_q: CUdeviceptr = 0,
    mqa_k: CUdeviceptr = 0,
    mqa_v: CUdeviceptr = 0,
    mqa_out: CUdeviceptr = 0,
    router_logits: CUdeviceptr = 0,
    top_ids: CUdeviceptr = 0,
    top_weights: CUdeviceptr = 0,
    latent_in: CUdeviceptr = 0,
    moe_inter: CUdeviceptr = 0,
    latent_out: CUdeviceptr = 0,
    latent_out_f32: CUdeviceptr = 0,
    latent_norm: CUdeviceptr = 0,
    moe_offsets: CUdeviceptr = 0,
    moe_sorted_tok: CUdeviceptr = 0,
    moe_sorted_slot: CUdeviceptr = 0,
    moe_tile_expert: CUdeviceptr = 0,
    moe_tile_start: CUdeviceptr = 0,
    moe_tile_cnt: CUdeviceptr = 0,
    moe_num_tiles: CUdeviceptr = 0,
    logits_buf: CUdeviceptr = 0,
    argmax_buf: CUdeviceptr = 0,
    tp_logits_local: CUdeviceptr = 0,
    tp_logits_gathered: CUdeviceptr = 0,
    tp_argmax_local_vals: CUdeviceptr = 0,
    tp_argmax_local_ids: CUdeviceptr = 0,
    tp_argmax_all_vals: CUdeviceptr = 0,
    tp_argmax_all_ids: CUdeviceptr = 0,
    d_temps: CUdeviceptr = 0,
    d_top_ps: CUdeviceptr = 0,
    d_min_ps: CUdeviceptr = 0,
    d_seeds: CUdeviceptr = 0,
    exl3_xh: CUdeviceptr = 0,
    exl3_split_f32: CUdeviceptr = 0,
    exl3_counters: CUdeviceptr = 0,
    w1_hessians: CUdeviceptr = 0,
    is_prefill: bool = false,
    hessian_failed: bool = false,
    w1_hessian_tokens: u64 = 0,
    cur_moe_idx: i32 = -1,
    w1_hessian_dir: ?[]const u8 = null,
    dsa_q_in: CUdeviceptr = 0,
    dsa_q: CUdeviceptr = 0,
    dsa_k_raw: CUdeviceptr = 0,
    dsa_k: CUdeviceptr = 0,
    dsa_w: CUdeviceptr = 0,
    dsa_scores: CUdeviceptr = 0,
    dsa_topk_idx: CUdeviceptr = 0,

    pub fn blas(self: *Engine) ?*cublas_mod.CublasLt {
        return if (self.cublas) |*clt| clt else null;
    }

    pub fn trackAlloc(self: *Engine, bytes: usize) !CUdeviceptr {
        const ptr = try self.cuda.alloc(bytes);
        errdefer self.cuda.free(ptr);
        try self.allocs.append(self.a, ptr);
        return ptr;
    }

    pub fn load(io: std.Io, a: Allocator, dir: []const u8, cubin_path: []const u8, max_seq: u32) !Engine {
        return loadWithSlots(io, a, dir, cubin_path, max_seq, 1);
    }

    pub fn loadWithSlots(io: std.Io, a: Allocator, dir: []const u8, cubin_path: []const u8, max_seq: u32, num_slots: u32) !Engine {
        return loadWithTpOpts(io, a, dir, cubin_path, max_seq, num_slots, tp_plan.TpConfig.single, tp_comm.TpComm.initSingle(a), .{});
    }

    pub fn loadWithTp(
        io: std.Io,
        a: Allocator,
        dir: []const u8,
        cubin_path: []const u8,
        max_seq: u32,
        num_slots: u32,
        tp: tp_plan.TpConfig,
        comm_in: tp_comm.TpComm,
    ) !Engine {
        return loadWithTpOpts(io, a, dir, cubin_path, max_seq, num_slots, tp, comm_in, .{});
    }

    pub fn loadWithTpOpts(
        io: std.Io,
        a: Allocator,
        dir: []const u8,
        cubin_path: []const u8,
        max_seq: u32,
        num_slots: u32,
        tp: tp_plan.TpConfig,
        comm_in: tp_comm.TpComm,
        opts: LoadOptions,
    ) !Engine {
        // Explicit ownership handoff flag: prevents double-free once resources move into `self`.
        var owned_by_self = false;
        var comm = comm_in;
        errdefer if (!owned_by_self) comm.deinit();

        const clamped_slots = @min(@max(num_slots, 1), @as(u32, MAX_DECODE_SLOTS));
        var cfg = try config_mod.Config.load(io, a, dir);
        errdefer if (!owned_by_self) cfg.deinit(a);
        try tp.validate(&cfg);

        // Scan manifest.json (if present or explicit) or consolidated.safetensors.index.json once up front.
        var scan = try types.scanIndexOrManifest(a, io, dir, opts.manifest_path, opts.k3_masks_path, &cfg, tp);
        defer scan.deinit(a);
        const has_exl3 = scan.anyExl3();
        const dsa_indexer_enabled = scan.has_dsa_indexer;

        // Enforce exact causal window unless DSA Lightning Indexer is loaded or caller opts into sliding-window.
        if (!dsa_indexer_enabled and !opts.allow_sliding_window and max_seq > cfg.dsa.topk) {
            std.debug.print("Refusing max_seq={d} > dsa.topk={d} without DSA indexer (pass --allow-sliding-window to override)\n", .{
                max_seq, cfg.dsa.topk,
            });
            return error.ContextExceedsExactWindow;
        }

        // Enable MTP whenever config declares MTP and all required sequential/shortcut tensors exist in the manifest.
        const mtp_cfg_ok = if (cfg.mtp) |mc| (mc.n_layers > 0) else false;
        const mtp_enabled = opts.enable_mtp and mtp_cfg_ok and scan.mtp_compatible;
        const mtp_dsa_indexer_enabled = mtp_enabled and scan.mtp_has_dsa_indexer;
        if (dsa_indexer_enabled) {
            std.debug.print("DSA Lightning Indexer enabled (topk={d}, heads={d}, head_dim={d}, mtp_indexer={any})\n", .{
                cfg.dsa.topk, cfg.dsa.n_heads, cfg.dsa.head_dim, mtp_dsa_indexer_enabled,
            });
        }
        if (opts.enable_mtp and cfg.mtp != null and !mtp_enabled) {
            std.debug.print("Disabling MTP: manifest does not include required MTP weights (safe base mode)\n", .{});
        }

        // Verify peer rank geometry, slots, max_seq, and mtp_enabled BEFORE any GPU allocation or capture!
        const nq = try envChoice("TF_M5_DSA_NQ", 1);
        if (nq != 1 and nq != 2 and nq != 4) return error.BadDsaWidth;
        const fused = try envChoice("TF_M5_FUSED_ROLLBACK", 0);
        const short = try envChoice("TF_M5_SHORT_DECODE", 0);
        const guard = try envChoice("TF_M5_TAIL_GUARD", 1);
        if (guard > 5) return error.BadExperimentFlag;
        const short_b2 = try envChoice("TF_M5_SHORT_DECODE_B2", 1);
        const exact = try envChoice("TF_M5_EXACT_PROMPT", 0);
        const interleave = try envChoice("TF_M5_INTERLEAVE", 0);
        const chunk = try prefillChunk();
        const confirm = try envChoice("TF_M5_DRAFT_CONFIRM", 1);
        const shared_cap = try envChoice("TF_M5_SHARED_MTP_DEPTH", 2);
        if (shared_cap > mtp_mod.MAX_SHARED_DRAFTS) return error.BadExperimentFlag;
        const profile = try envChoice("TF_M5_PROFILE_DRAFT", 0);
        const profile_prefill = try envChoice("TF_M5_PROFILE_PREFILL", 0);
        const exl3_prefill_mode = try parseExl3PrefillMode(envSlice("TF_M5_EXL3_PREFILL"));
        const exl3_prefill_min_b = try parseExl3PrefillMinB(envSlice("TF_M5_EXL3_PREFILL_MIN_B"));
        const moe_prefill_tile = try parseMoePrefillTile(envSlice("TF_M5_MOE_PREFILL"));
        const moe_mxfp8 = try envChoice("TF_M5_MOE_MXFP8", 0);
        const moe_ordered_all = try envChoice("TF_M5_MOE_ORDERED_ALL", 1);
        const wide_bf16 = try envChoice("TF_M5_WIDE_BF16", 0);
        const dsa_tc_fp8 = try envChoice("TF_M5_DSA_TC_FP8", 0);
        const b1_unrot = try envChoice("TF_M5_B1_UNROT", 0);
        const b1_fused_act = try envChoice("TF_M5_B1_FUSED_ACT", 0);
        const b1_fused_amax = try envChoice("TF_M5_B1_FUSED_AMAX", 0);
        const b1_autotune = try envChoice("TF_M5_B1_AUTOTUNE", 0);
        const mqa_f16 = try envChoice("TF_M5_MQA_F16", 0);
        const gdp_fused = try envChoice("TF_M5_GDP_FUSED", 0);
        const gdp_wy = try envChoice("TF_M5_GDP_WY", 0);
        const ar2_overlap = try envChoice("TF_M5_AR2_OVERLAP", 0);
        const stream_prio = try envChoice("TF_M5_STREAM_PRIO", 0);
        const ar_fp8 = try envChoice("TF_M5_AR_FP8", 0);
        const sampled_shortlist = try envChoice("TF_M5_SAMPLED_SHORTLIST", 1);
        if (fused > 1 or short > 1 or short_b2 > 1 or exact > 1 or interleave > 1 or confirm > 1 or profile > 1 or profile_prefill > 2 or moe_ordered_all > 1 or moe_mxfp8 > 1 or wide_bf16 > 1 or dsa_tc_fp8 > 1 or b1_unrot > 2 or b1_fused_act > 1 or b1_fused_amax > 1 or b1_autotune > 1 or mqa_f16 > 1 or gdp_fused > 1 or gdp_wy > 1 or ar2_overlap > 1 or stream_prio > 1 or ar_fp8 > 1 or sampled_shortlist > 1) return error.BadExperimentFlag;

        const shared_kv = try envChoice("TF_M5_SHARED_KV", 0);
        const shard = try envChoice("TF_M5_KV_SHARD", 0);
        const stage = try envChoice("TF_M5_PREFILL_STAGE", 0);
        const group_kv = try envChoice("TF_M5_GROUP_KV", 0);
        const pipeline = try envChoice("TF_M5_EXPERT_PIPELINE", 0);
        const adaptive_shared = try envChoice("TF_M5_ADAPTIVE_SHARED", 0);
        if (shared_kv > 1 or shard > 1 or stage > 1 or stage > shard or group_kv > 1 or group_kv > stage or pipeline > 2 or adaptive_shared > 1) return error.BadExperimentFlag;
        if (shared_kv != 0 and (shard != 0 or stage != 0)) return error.BadExperimentFlag;
        if (shard == 0 and shared_kv == 0 and max_seq > 262144) return error.UnsupportedShardProfile;
        const idle_cache = try envChoice("TF_M5_IDLE_CACHE", 0);
        if (idle_cache > 1 or (idle_cache != 0 and ((shard == 0 and max_seq != 262144 and shared_kv == 0) or (shard != 0 and (max_seq != 524288 or group_kv != 1)) or clamped_slots != 4 or !mtp_dsa_indexer_enabled or !opts.check_memory_budget)))
            return error.BadIdleCacheConfig;
        if ((tp.size != 2 or comm.backend != .nccl or !dsa_indexer_enabled or
            !mtp_dsa_indexer_enabled or !mtp_enabled or !opts.check_memory_budget or
            max_seq > cfg.max_position_embeddings or clamped_slots != 4 or cfg.countKind(.sparse_mqa) != 12))
            return error.UnsupportedShardProfile;
        const rebalance = try envChoice("TF_M5_REBALANCE", 0);
        if (rebalance > 1 or (rebalance == 1 and (tp.size != 2 or std.c.getenv("TF_M5_HESSIAN_DIR") != null))) return error.BadExperimentFlag;
        if (rebalance != 0) {
            for (cfg.moe.layer_hidden_dims) |width| {
                if (width != 0 and (width > 7168 or (width % 64) != 0)) return error.UnsupportedExpertGeometry;
            }
        }
        const options = astra.Options{
            .rows = @intCast(chunk),
            .tile = try envChoice("TF_M5_DSA_TILE", 16),
            .producers = try envChoice("TF_M5_MQA_PRODUCERS", 0),
            .split_dsa = try envChoice("TF_M5_DSA_SPLIT", 0),
            .cache = try astra.cacheUnits(try envChoice("TF_M5_B1_CACHE", 0), envSlice("TF_M5_PROJECTION_CACHE_MIB")),
            .overlap = try envChoice("TF_M5_SHORTCUT_OVERLAP", 0),
            .trace = try envChoice("TF_M5_ROUTE_TRACE", 0),
        };
        try options.validate(exl3_prefill_mode, tp.size, comm.backend == .nccl, profile_prefill == 1);
        if (shared_kv != 0 and options.tile != 64) return error.BadDsaTile;
        if (options.overlap != 0 and std.c.getenv("TF_M5_HESSIAN_DIR") != null) return error.BadOverlapConfig;

        // Read cubin on CPU BEFORE peer handshake so both ranks verify identical cubin + P5 options before GPU alloc!
        const cubin = try std.Io.Dir.cwd().readFileAlloc(io, cubin_path, a, .limited(16 << 20));
        defer a.free(cubin);
        const cubin_hash_lo = std.hash.Wyhash.hash(0, cubin);

        const effective_fp8 = ar_fp8 != 0 and comm.supportsP2p();
        const startup = try envChoice("TF_M5_VALIDATE_STARTUP", 0);
        if (startup > 1) return error.BadExperimentFlag;
        try comm.verifyPeerConfigV4(.{
            .dim = cfg.dim,
            .n_layers = cfg.n_layers,
            .vocab_size = cfg.vocab_size,
            .max_seq = max_seq,
            .num_slots = clamped_slots,
            .mtp_enabled = if (mtp_enabled) 1 else 0,
            .protocol = sharedProtocol(idle_cache, shared_cap, group_kv, pipeline, adaptive_shared),
            .nq = nq,
            .experiments = fused | (short << 1) | (exact << 2) | (interleave << 3) | (confirm << 4) | (moe_ordered_all << 7) | ((shared_cap & 3) << 5),
        }, .{
            .exl3_prefill_mode = exl3_prefill_mode,
            .moe_prefill_tile = moe_prefill_tile,
            .shortcut_overlap = options.overlap,
            .reserved0 = rebalance | (if (shared_kv != 0) @as(u8, 4) else ((shard << 1) | (stage << 2))) | (short_b2 << 3) | (guard << 4) | (sampled_shortlist << 7),
            .fast_paths = tp_comm.pathFlags(.{
                effective_fp8,  ar2_overlap != 0,  startup != 0,       ar_fp8 != 0,
                gdp_wy != 0,    gdp_fused != 0,    stream_prio != 0,   moe_mxfp8 != 0,
                wide_bf16 != 0, dsa_tc_fp8 != 0,   mqa_f16 != 0,       b1_unrot == 1,
                b1_unrot == 2,  b1_fused_act != 0, b1_fused_amax != 0, b1_autotune != 0,
            }),
            .exl3_prefill_min_b = @intCast(exl3_prefill_min_b),
            .cubin_hash_lo = cubin_hash_lo,
        });

        try comm.verifyAstra(options);
        if (ar_fp8 != 0 and !effective_fp8) return error.NcclP2pUnavailable;
        if (startup != 0 and (options.overlap != 3 or profile_prefill != 2 or chunk != 12288 or !effective_fp8 or ar2_overlap != 0 or moe_mxfp8 == 0 or cfg.dim != 5632 or cfg.moe.expert_latent_dim != 1536 or cfg.moe.num_experts_per_tok != 10)) return error.BadValidationRecipe;
        std.debug.print("Astra rank={d} options={any}\n", .{ tp.rank, options });

        // Pre-allocation unified memory guard (rejects OOM configs like 8x512K before allocating GPU memory).
        if (opts.check_memory_budget) {
            const budget = tp_plan.estimateRankMemoryProfile(
                &cfg,
                tp,
                max_seq,
                clamped_slots,
                mtp_enabled,
                has_exl3,
                options.capacity(),
                opts.host_ram_bytes,
                opts.ram_reserve_bytes,
                .{
                    .fp8_reduce = effective_fp8,
                    .idle_cache = idle_cache != 0,
                    .kv_shard = shard != 0,
                    .prefill_stage = stage != 0,
                    .shared_kv = shared_kv != 0,
                    .astra = options,
                    .prefix_stride = if (!mtp_enabled or mtp_dsa_indexer_enabled) chunk else 0,
                    .w1 = scan.layer_w1_exl3_k,
                    .w2 = scan.layer_w2_exl3,
                    .mtp_k = scan.mtp_w1_exl3_k,
                    .mtp_w2 = scan.mtp_w2_exl3,
                    .trunk_exl3 = scan.has_exl3_trunk,
                    .hessians = std.c.getenv("TF_M5_HESSIAN_DIR") != null,
                    .exl3_prefill_dequant = exl3_prefill_mode != 0,
                },
            );
            const gib_bytes: f64 = 1073741824;
            std.debug.print("[KV] rank={d} shared_1M={} sharded={} trunk_pools={d} replicated_mtp={} kv_GiB={d:.3} budget_including_reserve_GiB={d:.3}\n", .{
                tp.rank,                                              shared_kv != 0,                                          shard != 0, tp_plan.localPools(shard != 0, tp.rank, cfg.countKind(.sparse_mqa)), mtp_enabled,
                @as(f64, @floatFromInt(budget.kv_bytes)) / gib_bytes, @as(f64, @floatFromInt(budget.total_bytes)) / gib_bytes,
            });
            tp_plan.checkMemoryBudget(budget) catch |err| {
                const gib: f64 = @floatFromInt(@as(u64, 1) << 30);
                std.debug.print("Memory budget exceeded on rank {d}: weights={d:.2} GiB + kv={d:.2} GiB + rt={d:.2} GiB + reserve={d:.2} GiB = {d:.2} GiB > {d:.2} GiB\n", .{
                    tp.rank,
                    @as(f64, @floatFromInt(budget.weight_bytes)) / gib,
                    @as(f64, @floatFromInt(budget.kv_bytes)) / gib,
                    @as(f64, @floatFromInt(budget.runtime_buffer_bytes)) / gib,
                    @as(f64, @floatFromInt(budget.reserve_bytes)) / gib,
                    @as(f64, @floatFromInt(budget.total_bytes)) / gib,
                    @as(f64, @floatFromInt(budget.host_ram_bytes)) / gib,
                });
                return err;
            };
        }

        var cuda = try Cuda.init(0);
        errdefer if (!owned_by_self) cuda.deinit();
        const stream = if (stream_prio != 0) try cuda.createStreamWithPriority(true) else try cuda.createStream();
        errdefer if (!owned_by_self and stream != null) {
            _ = cuda.cuStreamDestroy_v2(stream);
        };

        const kernels = try Kernels.load(&cuda, cubin);

        const layers = try a.alloc(LayerWeights, cfg.layers.len);
        errdefer if (!owned_by_self) a.free(layers);
        var n_gdp: usize = 0;
        var n_mqa: usize = 0;
        for (cfg.layers, 0..) |spec, i| {
            layers[i] = .{ .spec = spec };
            if (spec.mixer == .gdp) {
                layers[i].gdp_pool_idx = n_gdp;
                n_gdp += 1;
            } else if (spec.mixer == .sparse_mqa) {
                layers[i].mqa_pool_idx = n_mqa;
                n_mqa += 1;
            }
        }

        const gdp_pools = try a.alloc(GdpPool, n_gdp);
        errdefer if (!owned_by_self) a.free(gdp_pools);
        const mqa_pools = try a.alloc(MqaPool, n_mqa);
        errdefer if (!owned_by_self) a.free(mqa_pools);
        const decode_graphs = try a.alloc(?cuda_api.CUgraphExec, clamped_slots);
        errdefer if (!owned_by_self) a.free(decode_graphs);
        @memset(decode_graphs, null);
        const decode_greedy_graphs = try a.alloc(?cuda_api.CUgraphExec, clamped_slots);
        errdefer if (!owned_by_self) a.free(decode_greedy_graphs);
        @memset(decode_greedy_graphs, null);

        var self = Engine{
            .options = options,
            .a = a,
            .cuda = cuda,
            .stream = stream,
            .k = kernels,
            .cfg = cfg,
            .tp = tp,
            .comm = comm,
            .mtp_enabled = mtp_enabled,
            .shared_mtp_cap = shared_cap,
            .kv_shard = shard != 0,
            .kv_pool = try kv_pool_mod.KvPool.init(shared_kv != 0, max_seq, clamped_slots),
            .prefill_stage = stage != 0,
            .group_kv = group_kv != 0,
            .expert_pipeline = pipeline,
            .adaptive_shared = adaptive_shared != 0,
            .dsa_nq = nq,
            .fused_rollback = fused != 0,
            .short_decode = short != 0,
            .short_decode_b2 = short_b2 != 0,
            .tail_guard = guard,
            .stream_prio = stream_prio != 0,
            .has_exl3 = has_exl3,
            .dsa_indexer_enabled = dsa_indexer_enabled,
            .mtp_dsa_indexer_enabled = mtp_dsa_indexer_enabled,
            .embed_kind = if (scan.embed_sliced_exl3) .exl3 else if (scan.embed_mxfp8) .mxfp8 else .none,
            .max_seq = max_seq,
            .num_slots = clamped_slots,
            .layers = layers,
            .gdp_pools = gdp_pools,
            .mqa_pools = mqa_pools,
            .decode_graphs = decode_graphs,
            .decode_greedy_graphs = decode_greedy_graphs,
        };
        owned_by_self = true;
        errdefer self.deinit();

        const E: usize = tp.localExperts(&self.cfg);
        const latent: usize = self.cfg.moe.expert_latent_dim;
        for (self.layers, 0..) |*l, li| {
            if (l.spec.ffn == .moe) {
                const hidden_e: usize = self.cfg.moe.hiddenDimForLayer(l.spec.ckpt_index);
                l.moe.hidden_dim = @intCast(hidden_e);
                const w1_k = scan.layer_w1_exl3_k[li];
                if (w1_k == 2 or w1_k == 3) {
                    l.moe.w1_is_exl3 = true;
                    l.moe.w1_k_bits = w1_k;
                    const w1_trellis_bytes: usize = (latent / 16) * (hidden_e / 16) * (@as(usize, w1_k) * 16) * 2;
                    l.moe.w1_trellis = try self.trackAlloc(E * w1_trellis_bytes);
                    l.moe.w1_suh = try self.trackAlloc(E * latent * 2);
                    l.moe.w1_svh = try self.trackAlloc(E * hidden_e * 2);
                } else {
                    l.moe.w1_codes = try self.trackAlloc(E * hidden_e * (latent / 2));
                    l.moe.w1_scales = try self.trackAlloc(E * hidden_e * (latent / 32));
                }
                if (scan.layer_w2_exl3[li]) {
                    l.moe.w2_is_exl3 = true;
                    const w2_trellis_bytes: usize = (hidden_e / 16) * (latent / 16) * (3 * 16) * 2;
                    l.moe.w2_trellis = try self.trackAlloc(E * w2_trellis_bytes);
                    l.moe.w2_suh = try self.trackAlloc(E * hidden_e * 2);
                    l.moe.w2_svh = try self.trackAlloc(E * latent * 2);
                } else {
                    l.moe.w2_codes = try self.trackAlloc(E * latent * (hidden_e / 2));
                    l.moe.w2_scales = try self.trackAlloc(E * latent * (hidden_e / 32));
                }
            }
        }
        if (scan.lm_head_sliced_exl3) {
            const total_slices: usize = 8;
            if (total_slices % tp.size != 0 or self.cfg.vocab_size % total_slices != 0) return error.BadTpSplit;
            const loc_slices: usize = total_slices / tp.size;
            const sr: usize = self.cfg.vocab_size / total_slices;
            const sl_trellis_bytes: usize = (self.cfg.dim / 16) * (sr / 16) * (8 * 16) * 2;
            self.lm_head = .{
                .kind = .exl3,
                .trellis = try self.trackAlloc(loc_slices * sl_trellis_bytes),
                .suh = try self.trackAlloc(loc_slices * self.cfg.dim * 2),
                .svh = try self.trackAlloc(loc_slices * sr * 2),
                .k_bits = 8,
                .n_slices = @intCast(loc_slices),
                .slice_rows = @intCast(sr),
                .mul1_count = 0,
            };
        }
        if (scan.embed_sliced_exl3) {
            const total_slices: usize = 8;
            if (total_slices % tp.size != 0 or self.cfg.vocab_size % total_slices != 0) return error.BadTpSplit;
            const loc_slices: usize = total_slices / tp.size;
            const sr: usize = self.cfg.vocab_size / total_slices;
            const sl_trellis_bytes: usize = (self.cfg.dim / 16) * (sr / 16) * (8 * 16) * 2;
            self.embed_exl3 = .{
                .kind = .exl3,
                .trellis = try self.trackAlloc(loc_slices * sl_trellis_bytes),
                .suh = try self.trackAlloc(loc_slices * self.cfg.dim * 2),
                .svh = try self.trackAlloc(loc_slices * sr * 2),
                .k_bits = 8,
                .n_slices = @intCast(loc_slices),
                .slice_rows = @intCast(sr),
                .mul1_count = 0,
            };
        }
        if (self.mtp_enabled) {
            try mtp_mod.preallocExperts(&self, scan.mtp_w1_exl3_k, scan.mtp_w2_exl3);
        }
        try types.loadScanned(&self, io, dir, &scan);
        try self.validateLoadedWeights();
        {
            const nh: usize = self.tp.localGdpVHeads(&self.cfg);
            const nb: usize = nh * self.cfg.gdp.num_householder;
            const dim: usize = self.cfg.dim;
            if (((nh + nb) & 7) == 0 and (dim & 7) == 0) {
                const b_d = nh * dim * 2;
                const b_b = nb * dim * 2;
                for (self.layers) |*l| {
                    if (l.spec.mixer != .gdp) continue;
                    l.gdp.w_decay_beta = try self.trackAlloc(b_d + b_b);
                    try self.cuda.dtodAsync(l.gdp.w_decay_beta, l.gdp.w_decay, b_d, self.stream);
                    try self.cuda.dtodAsync(l.gdp.w_decay_beta + b_d, l.gdp.w_beta, b_b, self.stream);
                }
                try self.cuda.syncStream(self.stream);
            }
        }
        if (rebalance != 0) try @import("placement.zig").install(&self);
        if (self.draft_lm_rows > 0) {
            std.debug.print("Loaded fast MXFP4 draft lm_head shortlist: {d} local rows/rank (MTP_DEPTH={d}, NGRAM_K={d})\n", .{
                self.draft_lm_rows, MTP_DEPTH, NGRAM_VERIFY_K,
            });
        }
        try types.allocRuntimeBuffers(&self);
        if (self.tp.rank == 0) {
            if (std.c.getenv("TF_M5_HESSIAN_DIR")) |hdir_ptr| {
                const hdir = std.mem.span(hdir_ptr);
                if (hdir.len > 0) {
                    const n_moe_total: usize = 37;
                    const h_bytes: usize = n_moe_total * latent * latent * 4;
                    self.w1_hessians = try self.trackAlloc(h_bytes);
                    try self.cuda.zero(self.w1_hessians, h_bytes);
                    self.w1_hessian_dir = hdir;
                    std.debug.print("W1 Hessian calibration collector active ({d} MiB) -> {s}\n", .{ h_bytes >> 20, hdir });
                }
            }
        }
        self.d_seq_slots = try self.trackAlloc(options.capacity() * 4);
        if (self.mtp_enabled) {
            try mtp_mod.allocRuntime(&self);
        } else {
            // Base greedy argmax (`launchFusedLmHeadArgmax`) only needs the tiny 16 KiB partial argmax buffers.
            const max_b: usize = @max(@as(usize, clamped_slots), mtp_mod.MAX_VERIFY_SEQS * mtp_mod.VERIFY_K);
            self.mtp.part_vals = try self.trackAlloc(max_b * @as(usize, @intCast(mtp_mod.LM_ARGMAX_PARTS)) * 4);
            self.mtp.part_ids = try self.trackAlloc(max_b * @as(usize, @intCast(mtp_mod.LM_ARGMAX_PARTS)) * 4);
        }
        self.cublas = cublas_mod.CublasLt.tryInit(&self.cuda, options.capacity(), @max(tp.localDenseHidden(&self.cfg), self.cfg.dim * 2));
        if (exl3_prefill_mode != 0) {
            if (self.cublas) |*clt| {
                if (!clt.ensureDequantBuf(&self.cuda)) return error.Exl3PrefillUnavailable;
            } else {
                return error.Exl3PrefillUnavailable;
            }
        }
        if (options.cache != 0) {
            self.cache.limit = options.cacheBytes();
            self.cache.slab = try self.trackAlloc(self.cache.limit);
            std.debug.print("[Q40] projection_cache_mib={d} group_kv={d} expert_pipeline={d} adaptive_shared={d}\n", .{ self.cache.limit >> 20, group_kv, pipeline, adaptive_shared });
        }
        if (options.overlap != 0) {
            const route_k = @max(self.cfg.dim * 2, tp.localDenseHidden(&self.cfg), self.cfg.moe.num_experts_per_tok * latent);
            try self.branch.setup(&self, options.capacity(), route_k);
        }
        try self.comm.verifyPeerRuntimeReady(.{
            .cublas_ready = if (self.cublas != null) 1 else 0,
            .dequant_ready = if (self.cublas) |clt| (if (clt.exl3_dequant_w != 0) 1 else 0) else 0,
        });
        self.interleave = interleave != 0;
        self.prefill_chunk = chunk;
        self.prefix = try prefix_mod.PrefixCache.init(&self);
        if (idle_cache != 0) {
            self.retired = try @import("retire.zig").Cache.init(&self);
            self.prefix.idle_cache = true;
        }
        self.prefix.exact_prompt = exact != 0;
        self.draft_confirm = confirm != 0;
        self.profile_draft = profile != 0 and tp.rank == 0;
        self.profile_prefill = profile_prefill;
        if (profile_prefill == 2) {
            self.prof_events = try EventProfPool.init(a, &self.cuda);
        }
        self.exl3_prefill_mode = exl3_prefill_mode;
        self.exl3_prefill_min_b = exl3_prefill_min_b;
        self.moe_prefill_tile = moe_prefill_tile;
        self.moe_mxfp8 = moe_mxfp8 != 0;
        self.moe_ordered_all = moe_ordered_all != 0;
        self.wide_bf16 = wide_bf16 != 0;
        self.dsa_tc_fp8 = dsa_tc_fp8 != 0;
        self.b1_unrot = b1_unrot;
        self.b1_fused_act = b1_fused_act != 0;
        self.b1_fused_amax = b1_fused_amax != 0;
        self.b1_autotune = b1_autotune != 0;
        if (self.cublas) |*c| c.autotune = self.b1_autotune;
        if (self.branch.clt) |b| b.autotune = self.b1_autotune;
        self.mqa_f16 = mqa_f16 != 0;
        self.gdp_fused = gdp_fused != 0;
        self.gdp_wy = gdp_wy != 0;
        self.ar2_overlap = ar2_overlap != 0;
        self.ar_fp8 = effective_fp8;
        if (self.ar_fp8) {
            const max_ar_elems = options.capacity() * (@as(usize, self.cfg.dim) + self.cfg.moe.expert_latent_dim);
            const pkt_bytes = ((max_ar_elems / 2) * 33 / 32 + 255) & ~@as(usize, 255);
            self.ar_fp8_send = try self.trackAlloc(pkt_bytes);
            self.ar_fp8_recv = try self.trackAlloc(pkt_bytes);
            self.ar_fp8_cap = pkt_bytes;
            // Warm up NCCL P2P send/recv channels at startup to avoid ~700ms lazy init on first long prefill!
            try self.cuda.zeroAsync(self.ar_fp8_send, 256, self.stream);
            try self.comm.sendRecvBytes(self.stream, self.ar_fp8_send, self.ar_fp8_recv, 256);
            try self.cuda.syncStream(self.stream);
        }
        self.sampled_shortlist = sampled_shortlist != 0;
        if (exl3_prefill_mode != 0 or moe_prefill_tile != 0 or self.moe_mxfp8 or self.wide_bf16 or self.dsa_tc_fp8 or self.b1_unrot != 0 or self.b1_fused_act or self.b1_fused_amax or self.b1_autotune or self.mqa_f16 or self.gdp_fused or self.gdp_wy or self.ar2_overlap or self.stream_prio or self.ar_fp8) {
            std.debug.print("Prefill fast paths active on rank {d}: exl3_mode={d} (min_b={d}), moe_tile={d}, moe_mxfp8={}, wide_bf16={}, dsa_tc_fp8={}, b1_unrot={d}, b1_fused_act={}, b1_fused_amax={}, b1_autotune={}, mqa_f16={}, gdp_fused={}, gdp_wy={}, ar2_overlap={}, stream_prio={}, ar_fp8={}, sampled_shortlist={}\n", .{
                tp.rank, exl3_prefill_mode, exl3_prefill_min_b, moe_prefill_tile, self.moe_mxfp8, self.wide_bf16, self.dsa_tc_fp8, self.b1_unrot, self.b1_fused_act, self.b1_fused_amax, self.b1_autotune, self.mqa_f16, self.gdp_fused, self.gdp_wy, self.ar2_overlap, self.stream_prio, self.ar_fp8, self.sampled_shortlist,
            });
        }
        try self.resetState();
        if (self.draft_lm_ids != 0 and self.draft_lm_rows > 0) {
            self.draft_lm_all_ids = try self.trackAlloc(@as(usize, self.draft_lm_rows) * self.tp.size * 4);
            if (self.tp.isDistributed()) {
                try self.comm.allGatherBf16(&self.cuda, self.stream, self.draft_lm_ids, self.draft_lm_all_ids, @as(usize, self.draft_lm_rows) * 2);
            } else {
                try self.cuda.dtodAsync(self.draft_lm_all_ids, self.draft_lm_ids, @as(usize, self.draft_lm_rows) * 4, self.stream);
            }
        }
        if (self.comm.isDistributed() and self.comm.backend == .nccl) {
            try self.comm.enableRoce(
                &self.cuda,
                self.k.roce_allreduce_bf16,
                self.k.roce_allreduce_wide_write_bf16,
                self.k.roce_allgather_argmax,
                self.k.roce_draft_conf_merge,
            );
        }
        // Finish default-stream uploads and counter initialization before replay on the non-blocking stream.
        try self.cuda.sync();
        if (self.comm.supportsGraphCapture()) {
            try self.captureGraphs();
        }
        return self;
    }

    fn validateLoadedWeights(self: *const Engine) !void {
        const embed_ok = switch (self.embed_kind) {
            .none => self.tok_embeddings != 0,
            .mxfp8 => self.tok_embeddings != 0 and self.embed_mxfp8_scale != 0,
            .exl3 => self.embed_exl3.isLoaded(),
            .fp8 => false,
        };
        if (!embed_ok or self.readout_logit == 0 or self.final_norm == 0 or !self.lm_head.isLoaded()) {
            return error.MissingRequiredWeight;
        }
        const loc_E: u32 = self.tp.localExperts(&self.cfg);
        for (self.layers) |l| {
            if (l.spec.mixer != null and (l.attn_norm == 0 or l.attn_conn.read_logit == 0 or l.attn_conn.write_logit == 0 or l.attn_conn.retention_logit == 0)) {
                return error.MissingRequiredWeight;
            }
            if (l.spec.mixer == .gdp) {
                if (!l.gdp.wq.isLoaded() or !l.gdp.wk.isLoaded() or !l.gdp.wv.isLoaded() or !l.gdp.wo_gate.isLoaded() or !l.gdp.wo.isLoaded()) {
                    return error.MissingRequiredWeight;
                }
            } else if (l.spec.mixer == .sparse_mqa) {
                if (!l.mqa.wq.isLoaded() or !l.mqa.wk.isLoaded() or !l.mqa.wv.isLoaded() or !l.mqa.wo.isLoaded()) {
                    return error.MissingRequiredWeight;
                }
                if (self.dsa_indexer_enabled and !l.mqa.indexer.isLoaded()) {
                    return error.MissingRequiredWeight;
                }
            }
            if (l.spec.ffn == .dense_ffn) {
                if (!l.dense_ffn.w1.isLoaded() or !l.dense_ffn.w2.isLoaded()) return error.MissingRequiredWeight;
            } else if (l.spec.ffn == .moe) {
                if (l.moe.shortcut_read_logit == 0 or l.moe.shortcut_pre_norm == 0 or l.moe.gate == 0 or l.moe.expert_norm == 0) {
                    return error.MissingRequiredWeight;
                }
                if (!l.moe.down_proj.isLoaded() or !l.moe.up_proj.isLoaded() or !l.moe.shared_w1.isLoaded() or !l.moe.shared_w2.isLoaded()) {
                    return error.MissingRequiredWeight;
                }
                if (l.moe.w1_is_exl3 and (l.moe.w1_trellis_count != loc_E or l.moe.w1_suh_count != loc_E or l.moe.w1_svh_count != loc_E or l.moe.w1_mul1_count != loc_E)) {
                    return error.IncompleteExl3ExpertWeights;
                }
                if (l.moe.w2_is_exl3 and (l.moe.w2_trellis_count != loc_E or l.moe.w2_suh_count != loc_E or l.moe.w2_svh_count != loc_E or l.moe.w2_mul1_count != loc_E)) {
                    return error.IncompleteExl3ExpertWeights;
                }
            }
        }
        if (self.mtp_enabled) {
            const w = &self.mtp.w;
            const need_sc = if (self.cfg.mtp) |mc| mc.shortcut_moe else false;
            if (!w.loaded or !w.linear.isLoaded() or w.norm == 0 or w.norm_e == 0 or w.norm_h == 0 or w.attn_norm == 0 or w.ffn_norm == 0 or (need_sc and w.moe.shortcut_pre_norm == 0) or w.moe.gate == 0 or w.moe.expert_norm == 0) {
                return error.MissingRequiredMtpWeight;
            }
            if (!w.mqa.wq.isLoaded() or !w.mqa.wk.isLoaded() or !w.mqa.wv.isLoaded() or !w.mqa.wo.isLoaded() or !w.moe.down_proj.isLoaded() or !w.moe.up_proj.isLoaded() or !w.moe.shared_w1.isLoaded() or !w.moe.shared_w2.isLoaded()) {
                return error.MissingRequiredMtpWeight;
            }
            if (w.moe.w1_is_exl3 and (w.moe.w1_trellis_count != loc_E or w.moe.w1_suh_count != loc_E or w.moe.w1_svh_count != loc_E or w.moe.w1_mul1_count != loc_E)) {
                return error.IncompleteExl3ExpertWeights;
            }
            if (w.moe.w2_is_exl3 and (w.moe.w2_trellis_count != loc_E or w.moe.w2_suh_count != loc_E or w.moe.w2_svh_count != loc_E or w.moe.w2_mul1_count != loc_E)) {
                return error.IncompleteExl3ExpertWeights;
            }
            if (self.mtp_dsa_indexer_enabled and !w.mqa.indexer.isLoaded()) {
                return error.MissingRequiredMtpWeight;
            }
        }
    }

    pub fn deinit(self: *Engine) void {
        if (self.branch.stream != null) {
            self.cuda.syncStream(self.stream) catch {};
            self.branch.release(self);
        }
        for (self.decode_short) |pair| {
            for (pair) |mg| if (mg) |g| {
                _ = self.cuda.cuGraphExecDestroy(g);
            };
        }
        if (self.sampled_short) |g| _ = self.cuda.cuGraphExecDestroy(g);
        if (self.verify_b2_sampled_short) |g| _ = self.cuda.cuGraphExecDestroy(g);
        self.retired.deinit(self.a);
        self.prefix.deinit(self.a);
        self.prof_events.deinit(self.a, &self.cuda);
        if (self.cublas) |*clt| clt.deinit(&self.cuda);
        if (self.verify_sampled_graph) |g| _ = self.cuda.cuGraphExecDestroy(g);
        if (self.verify_b2_sampled_graph) |g| _ = self.cuda.cuGraphExecDestroy(g);
        for (self.verify_k_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.verify_k_graphs_short) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.verify_tree_graphs_short) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.mtp_step_conf_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.mtp_step_conf_graphs_short) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.mtp_catchup_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.decode_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.decode_greedy_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.copy_targets) |pair| {
            for (pair) |mg| if (mg) |g| {
                _ = self.cuda.cuGraphExecDestroy(g);
            };
        }
        for (self.shared_short_graphs) |depths| {
            for (depths) |pair| {
                for (pair) |mg| if (mg) |g| {
                    _ = self.cuda.cuGraphExecDestroy(g);
                };
            }
        }
        for (self.shared_target_graphs) |depths| {
            for (depths) |pair| {
                for (pair) |mg| if (mg) |g| {
                    _ = self.cuda.cuGraphExecDestroy(g);
                };
            }
        }
        for (self.verify_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.verify_graphs_short) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.verify_b2_graphs) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        for (self.verify_b2_graphs_short) |mg| if (mg) |g| {
            _ = self.cuda.cuGraphExecDestroy(g);
        };
        if (self.mtp.snaps.len > 0) self.a.free(self.mtp.snaps);
        self.a.free(self.decode_greedy_graphs);
        self.a.free(self.decode_graphs);
        self.a.free(self.gdp_pools);
        self.a.free(self.mqa_pools);
        if (self.stream != null) _ = self.cuda.cuStreamDestroy_v2(self.stream);
        for (self.allocs.items) |ptr| self.cuda.free(ptr);
        self.allocs.deinit(self.a);
        self.a.free(self.layers);
        self.cfg.deinit(self.a);
        self.comm.deinitRoce(&self.cuda);
        self.comm.deinit();
        self.cuda.deinit();
        self.* = undefined;
    }

    pub fn resetState(self: *Engine) !void {
        for (0..self.num_slots) |s| try self.resetSlot(s);
    }

    pub fn resetSlot(self: *Engine, slot: usize) !void {
        if (slot >= self.num_slots) return error.InvalidBatch;
        const loc_gdp_qk: usize = self.tp.localGdpQkHeads(&self.cfg);
        const loc_gdp_v: usize = self.tp.localGdpVHeads(&self.cfg);
        const q_dim: usize = loc_gdp_qk * self.cfg.gdp.qk_head_dim;
        const k_dim: usize = q_dim * self.cfg.gdp.num_householder;
        const v_dim: usize = loc_gdp_v * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder;
        const s_bytes: usize = loc_gdp_qk * self.cfg.gdp.qk_head_dim * self.cfg.gdp.v_head_dim * 4;
        for (self.gdp_pools) |gp| {
            try self.cuda.zeroAsync(gp.s_pool + slot * s_bytes, s_bytes, self.stream);
            try self.cuda.zeroAsync(gp.q_conv_pool + slot * q_dim * 3 * 2, q_dim * 3 * 2, self.stream);
            try self.cuda.zeroAsync(gp.k_conv_pool + slot * k_dim * 3 * 2, k_dim * 3 * 2, self.stream);
            try self.cuda.zeroAsync(gp.v_conv_pool + slot * v_dim * 3 * 2, v_dim * 3 * 2, self.stream);
        }
    }

    pub fn runVerifyStepEager(self: *Engine, ns: i32, fused_argmax: bool) !void {
        return self.runVerifyStepEagerDepth(ns, MTP_DEPTH, fused_argmax);
    }

    pub fn runVerifyStepEagerDepth(self: *Engine, ns: i32, depth: usize, fused_argmax: bool) !void {
        const vk: i32 = @intCast(depth + 1);
        if (ns < 1 or depth == 0 or depth > MTP_DEPTH or @as(usize, @intCast(ns)) * (depth + 1) > tp_plan.max_verify_rows) return error.VerifyBatchTooLarge;
        if (fused_argmax) {
            for (0..depth) |d| {
                const h_in = if (d % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
                const h_out = if (d % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
                try mtp_mod.recordMtpLayer(self, h_in, h_out, ns, true);
                var pdo = self.mtp.d_mtp_out_ids;
                var pmt = self.mtp.d_mtp_tids;
                var pmp = self.mtp.d_mtp_pos;
                var pvt = self.d_token_ids;
                var pad = self.mtp.d_all_drafts;
                var pS: i32 = ns;
                var pst: i32 = @intCast(d);
                var pvk: i32 = vk;
                var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst, &pvk };
                try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
            }
            try self.recordBatch(ns, vk, true, true, true);
        } else {
            try self.recordBatch(ns, vk, true, true, false);
        }
    }

    fn shortGraph(self: *Engine, n_seqs: i32, steps: i32, greedy: bool) !cuda_api.CUgraphExec {
        self.prefill_skip_dsa_topk = true;
        defer self.prefill_skip_dsa_topk = false;
        try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
        try self.recordBatch(n_seqs, steps, steps > 1, true, greedy);
        var graph: cuda_api.CUgraph = undefined;
        try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
        defer _ = self.cuda.cuGraphDestroy(graph);
        var exec: cuda_api.CUgraphExec = undefined;
        try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
        return exec;
    }

    fn captureMtpVerifyGraph(self: *Engine, ns: i32, depth: usize) !cuda_api.CUgraphExec {
        try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
        try self.runVerifyStepEagerDepth(ns, depth, true);
        var graph: cuda_api.CUgraph = undefined;
        try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
        defer _ = self.cuda.cuGraphDestroy(graph);
        var exec: cuda_api.CUgraphExec = undefined;
        try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
        return exec;
    }

    fn captureSharedTarget(self: *Engine, ns: usize, depth: usize, greedy: bool, short: bool) !cuda_api.CUgraphExec {
        self.prefill_skip_dsa_topk = short;
        defer self.prefill_skip_dsa_topk = false;
        try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
        if (greedy) try mtp_mod.recordGreedyChain(self, ns, depth);
        try self.recordBatch(@intCast(ns), @intCast(depth + 1), true, true, greedy);
        var graph: cuda_api.CUgraph = undefined;
        try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
        defer _ = self.cuda.cuGraphDestroy(graph);
        var exec: cuda_api.CUgraphExec = undefined;
        try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
        return exec;
    }

    fn captureCopy(self: *Engine, n: usize, k: usize, short: bool) !cuda_api.CUgraphExec {
        self.prefill_skip_dsa_topk = short;
        defer self.prefill_skip_dsa_topk = false;
        try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
        try self.recordBatch(@intCast(n), @intCast(k), true, true, true);
        var graph: cuda_api.CUgraph = undefined;
        try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
        defer _ = self.cuda.cuGraphDestroy(graph);
        var exec: cuda_api.CUgraphExec = undefined;
        try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
        return exec;
    }

    pub fn execCopy(self: *Engine, batch: *const copy.Batch, n: usize, k: usize) !copy.Output {
        try batch.validate(n, k, self.num_slots, self.max_seq, self.cfg.vocab_size);
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.copy_batch),
                .flags = @intCast(k),
                .count = @intCast(n),
            }, std.mem.asBytes(batch));
        }
        const out = try mtp_mod.verifyCopy(self, batch, n, k);
        for (0..n) |i| {
            const sl: usize = @intCast(batch.slots[i]);
            for (batch.ids[i * k ..][0..out.len[i]]) |tid| self.prefix.appendLiveToken(self.a, sl, @intCast(tid));
        }
        return out;
    }

    fn captureGraphs(self: *Engine) !void {
        if (self.short_decode and self.dsa_indexer_enabled) {
            for (1..self.num_slots + 1) |bs| {
                self.decode_short[bs - 1][0] = try self.shortGraph(@intCast(bs), 1, true);
                self.decode_short[bs - 1][1] = try self.shortGraph(@intCast(bs), 1, false);
            }
            if (self.mtp_enabled) self.sampled_short = try self.shortGraph(1, VERIFY_K, false);
            if (self.mtp_enabled and self.num_slots == 2 and 8 <= tp_plan.max_verify_rows) {
                self.verify_b2_sampled_short = try self.shortGraph(2, 4, false);
            }
        }
        for (1..self.num_slots + 1) |bs| {
            // Sampled decode graph (writes full logits_buf for top_p / min_p sampling)
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            try self.recordBatch(@intCast(bs), 1, false, true, false);
            var graph: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
            defer _ = self.cuda.cuGraphDestroy(graph);
            var exec: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
            self.decode_graphs[bs - 1] = exec;

            // Greedy decode graph (fused_argmax=true: exchanges only 8 bytes/row/rank in TP=2!)
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            try self.recordBatch(@intCast(bs), 1, false, true, true);
            var ggraph: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &ggraph));
            defer _ = self.cuda.cuGraphDestroy(ggraph);
            var gexec: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&gexec, ggraph, 0));
            self.decode_greedy_graphs[bs - 1] = gexec;
        }
        if (!self.mtp_enabled) return;
        for (copy.widths, 1..) |k, n| {
            self.copy_targets[n - 1][0] = try self.captureCopy(n, k, false);
            if (self.short_decode and self.dsa_indexer_enabled)
                self.copy_targets[n - 1][1] = try self.captureCopy(n, k, true);
        }
        // Q56c: Pre-capture C1 sampled verify graphs for depth=1..MTP_DEPTH-1 in unused slot [0][d-1][1]
        for (1..MTP_DEPTH) |depth| {
            self.shared_target_graphs[0][depth - 1][1] = try self.captureSharedTarget(1, depth, false, false);
            if (self.short_decode and self.dsa_indexer_enabled)
                self.shared_short_graphs[0][depth - 1][1] = try self.captureSharedTarget(1, depth, false, true);
        }
        if (self.shared_mtp_cap != 0) {
            for (2..@min(@as(usize, self.num_slots), MAX_VERIFY_SEQS) + 1) |ns| {
                const cap = mtp_mod.sharedDepth(ns, self.shared_mtp_cap);
                for (1..cap + 1) |depth| {
                    for (0..2) |i| {
                        self.shared_target_graphs[ns - 1][depth - 1][i] = try self.captureSharedTarget(ns, depth, i == 0, false);
                        if (self.short_decode and self.dsa_indexer_enabled)
                            self.shared_short_graphs[ns - 1][depth - 1][i] = try self.captureSharedTarget(ns, depth, i == 0, true);
                    }
                }
            }
        }
        const max_vs = @min(@as(usize, self.num_slots), MAX_VERIFY_SEQS, tp_plan.solo_verify_rows / VERIFY_K);
        for (1..max_vs + 1) |ns| {
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            // Capture all 3 MTP draft steps + on-GPU advance + 4-token base verify into ONE graph!
            for (0..MTP_DEPTH) |d| {
                const h_in = if (d % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
                const h_out = if (d % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
                try mtp_mod.recordMtpLayer(self, h_in, h_out, @intCast(ns), true);
                var pdo = self.mtp.d_mtp_out_ids;
                var pmt = self.mtp.d_mtp_tids;
                var pmp = self.mtp.d_mtp_pos;
                var pvt = self.d_token_ids;
                var pad = self.mtp.d_all_drafts;
                var pS: i32 = @intCast(ns);
                var pst: i32 = @intCast(d);
                var pvk: i32 = @intCast(VERIFY_K);
                var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst, &pvk };
                try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
            }
            try self.recordBatch(@intCast(ns), @intCast(VERIFY_K), true, true, true);
            var graph: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
            defer _ = self.cuda.cuGraphDestroy(graph);
            var exec: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
            self.verify_graphs[ns - 1] = exec;
        }
        // Four-slot builds reuse the variable-width shared graphs, including at B=2.
        // Dedicated B=2 speculative verify graphs (depth 2 -> 6 rows, depth 3 -> 8 rows) within max_verify_rows=8.
        if (self.num_slots == 2) {
            for ([_]usize{ 2, 3 }) |d| {
                if (2 * (d + 1) <= tp_plan.max_verify_rows) {
                    self.verify_b2_graphs[d] = try self.captureMtpVerifyGraph(2, d);
                }
            }
        }
        // Sampled B==1 MTP-5 verify graph: VERIFY_K-token base forward writing full logits_buf.
        try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
        try self.recordBatch(1, @intCast(VERIFY_K), true, true, false);
        var sg: cuda_api.CUgraph = undefined;
        try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &sg));
        defer _ = self.cuda.cuGraphDestroy(sg);
        var sexec: cuda_api.CUgraphExec = undefined;
        try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&sexec, sg, 0));
        self.verify_sampled_graph = sexec;
        if (self.num_slots == 2 and 8 <= tp_plan.max_verify_rows) {
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            try self.recordBatch(2, 4, true, true, false);
            var sg2: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &sg2));
            defer _ = self.cuda.cuGraphDestroy(sg2);
            var sexec2: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&sexec2, sg2, 0));
            self.verify_b2_sampled_graph = sexec2;
        }

        // Zero-draft-cost Suffix N-gram B==1 verify graph (8 tokens in one shot!) + Adaptive verify graphs K=2..8!
        for (2..NGRAM_VERIFY_K + 1) |k| {
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            try self.recordBatch(1, @intCast(k), true, true, true);
            var kg: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &kg));
            defer _ = self.cuda.cuGraphDestroy(kg);
            var kexec: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&kexec, kg, 0));
            self.verify_k_graphs[k - 1] = kexec;
        }
        if (self.comm.roce != null and self.draft_lm_rows > 0) {
            for (0..2) |par| {
                const h_in = if (par == 0) self.mtp.h_cur else self.mtp.h_next;
                const h_out = if (par == 0) self.mtp.h_next else self.mtp.h_cur;
                try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
                try mtp_mod.recordMtpStepConf(self, h_in, h_out);
                var sg_c: cuda_api.CUgraph = undefined;
                try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &sg_c));
                defer _ = self.cuda.cuGraphDestroy(sg_c);
                var sexec_c: cuda_api.CUgraphExec = undefined;
                try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&sexec_c, sg_c, 0));
                self.mtp_step_conf_graphs[par] = sexec_c;
            }
        }

        // Include the largest possible accepted shared chain, twelve tokens
        // across four sessions. Preserve the original solo graphs.
        const catchup_rows = @max(copy.rows, @min(@as(usize, self.num_slots), MAX_VERIFY_SEQS) * @as(usize, self.shared_mtp_cap));
        for (1..catchup_rows + 1) |rc| {
            try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
            try mtp_mod.recordMtpKvOnly(self, self.mtp.h_cur, @intCast(rc));
            var cg: cuda_api.CUgraph = undefined;
            try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &cg));
            defer _ = self.cuda.cuGraphDestroy(cg);
            var cexec: cuda_api.CUgraphExec = undefined;
            try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&cexec, cg, 0));
            self.mtp_catchup_graphs[rc - 1] = cexec;
        }

        // Dual Short-Context (< dsa.topk) CUDA Graphs: keeps k_idx_pool 100% populated while skipping
        // all 100+ DSA scoring/wq_b/topk kernels when pos < 2048 (-12 to -14 ms/round, 100% exact!).
        if (self.dsa_indexer_enabled) {
            self.prefill_skip_dsa_topk = true;
            defer self.prefill_skip_dsa_topk = false;
            for (1..max_vs + 1) |ns| {
                try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
                for (0..MTP_DEPTH) |d| {
                    const h_in = if (d % 2 == 0) self.mtp.h_cur else self.mtp.h_next;
                    const h_out = if (d % 2 == 0) self.mtp.h_next else self.mtp.h_cur;
                    try mtp_mod.recordMtpLayer(self, h_in, h_out, @intCast(ns), true);
                    var pdo = self.mtp.d_mtp_out_ids;
                    var pmt = self.mtp.d_mtp_tids;
                    var pmp = self.mtp.d_mtp_pos;
                    var pvt = self.d_token_ids;
                    var pad = self.mtp.d_all_drafts;
                    var pS: i32 = @intCast(ns);
                    var pst: i32 = @intCast(d);
                    var pvk: i32 = @intCast(VERIFY_K);
                    var args = [_]?*anyopaque{ &pdo, &pmt, &pmp, &pvt, &pad, &pS, &pst, &pvk };
                    try self.cuda.launchOn(self.stream, self.k.mtp_advance_step, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
                }
                try self.recordBatch(@intCast(ns), @intCast(VERIFY_K), true, true, true);
                var graph: cuda_api.CUgraph = undefined;
                try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &graph));
                defer _ = self.cuda.cuGraphDestroy(graph);
                var exec: cuda_api.CUgraphExec = undefined;
                try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
                self.verify_graphs_short[ns - 1] = exec;
            }
            if (self.num_slots == 2) {
                for ([_]usize{ 2, 3 }) |d| {
                    if (2 * (d + 1) <= tp_plan.max_verify_rows) {
                        self.verify_b2_graphs_short[d] = try self.captureMtpVerifyGraph(2, d);
                    }
                }
            }
            for (2..NGRAM_VERIFY_K + 1) |k| {
                try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
                try self.recordBatch(1, @intCast(k), true, true, true);
                var kg_s: cuda_api.CUgraph = undefined;
                try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &kg_s));
                defer _ = self.cuda.cuGraphDestroy(kg_s);
                var kexec_s: cuda_api.CUgraphExec = undefined;
                try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&kexec_s, kg_s, 0));
                self.verify_k_graphs_short[k - 1] = kexec_s;
            }
            // Pre-captured Tree-2 short-context verify graphs (K = 3..8, last token = root's top-2 sibling!).
            {
                self.verify_sib_last = true;
                defer self.verify_sib_last = false;
                for (3..NGRAM_VERIFY_K + 1) |k| {
                    try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
                    try self.recordBatch(1, @intCast(k), true, true, true);
                    var tg_s: cuda_api.CUgraph = undefined;
                    try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &tg_s));
                    defer _ = self.cuda.cuGraphDestroy(tg_s);
                    var texec_s: cuda_api.CUgraphExec = undefined;
                    try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&texec_s, tg_s, 0));
                    self.verify_tree_graphs_short[k - 1] = texec_s;
                }
            }
            if (self.comm.roce != null and self.draft_lm_rows > 0) {
                for (0..2) |par| {
                    const h_in = if (par == 0) self.mtp.h_cur else self.mtp.h_next;
                    const h_out = if (par == 0) self.mtp.h_next else self.mtp.h_cur;
                    try cuda_api.check(self.cuda.cuStreamBeginCapture_v2(self.stream, 0));
                    try mtp_mod.recordMtpStepConf(self, h_in, h_out);
                    var sg_cs: cuda_api.CUgraph = undefined;
                    try cuda_api.check(self.cuda.cuStreamEndCapture(self.stream, &sg_cs));
                    defer _ = self.cuda.cuGraphDestroy(sg_cs);
                    var sexec_cs: cuda_api.CUgraphExec = undefined;
                    try cuda_api.check(self.cuda.cuGraphInstantiateWithFlags(&sexec_cs, sg_cs, 0));
                    self.mtp_step_conf_graphs_short[par] = sexec_cs;
                }
            }
        }
    }

    fn findLayerByCkpt(self: *Engine, ckpt_idx: usize) ?*LayerWeights {
        for (self.layers) |*l| {
            if (l.spec.ckpt_index == ckpt_idx) return l;
        }
        return null;
    }

    fn resolveSlicedExl3Target(self: *Engine, lin: *Fp8Linear, prefix: []const u8, name: []const u8) ?types.Target {
        if (!std.mem.startsWith(u8, name, prefix)) return null;
        if (lin.trellis == 0 or lin.slice_rows == 0) return null;
        const rest = name[prefix.len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const global_sl = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        const loc_slices: usize = lin.n_slices;
        const sl_off: usize = @as(usize, self.tp.rank) * loc_slices;
        if (global_sl < sl_off or global_sl >= sl_off + loc_slices) return null;
        const local_sl = global_sl - sl_off;
        const suf = rest[dot + 1 ..];
        const sr: usize = lin.slice_rows;
        const dim: usize = self.cfg.dim;
        const sl_trellis_bytes: usize = (dim / 16) * (sr / 16) * (@as(usize, lin.k_bits) * 16) * 2;
        if (std.mem.eql(u8, suf, "trellis")) return .{ .exl3_slice_copy = .{ .ptr = lin, .dst = lin.trellis + local_sl * sl_trellis_bytes } };
        if (std.mem.eql(u8, suf, "suh")) return .{ .exl3_slice_copy = .{ .ptr = lin, .dst = lin.suh + local_sl * dim * 2 } };
        if (std.mem.eql(u8, suf, "svh")) return .{ .exl3_slice_copy = .{ .ptr = lin, .dst = lin.svh + local_sl * sr * 2 } };
        if (std.mem.eql(u8, suf, "mul1")) return .{ .exl3_mul1 = lin };
        return null;
    }

    pub fn resolveTarget(self: *Engine, name: []const u8) ?types.Target {
        if (std.mem.eql(u8, name, "tok_embeddings.weight")) return .{ .alloc_into = .{ .ptr = &self.tok_embeddings, .rule = .row_slice } };
        if (std.mem.eql(u8, name, "tok_embeddings.weight_scale")) return .{ .alloc_into = .{ .ptr = &self.embed_mxfp8_scale, .rule = .row_slice } };
        if (self.resolveSlicedExl3Target(&self.embed_exl3, "tok_embeddings.slice.", name)) |t| return t;
        if (std.mem.eql(u8, name, "wide_residual_readout.read_logit")) return .{ .alloc_into = .{ .ptr = &self.readout_logit } };
        if (std.mem.eql(u8, name, "norm.weight")) return .{ .alloc_into = .{ .ptr = &self.final_norm } };
        if (self.resolveSlicedExl3Target(&self.lm_head, "output.slice.", name)) |t| return t;
        if (types.resolveLinearSuffix(name, "output", &self.lm_head, .row_slice)) |t| return t;
        if (std.mem.eql(u8, name, "output_draft.weight")) return .{ .alloc_into = .{ .ptr = &self.draft_lm_w } };
        if (std.mem.eql(u8, name, "output_draft.weight_scale")) return .{ .alloc_into = .{ .ptr = &self.draft_lm_scale } };
        if (std.mem.eql(u8, name, "output_draft.token_ids")) return .{ .alloc_into = .{ .ptr = &self.draft_lm_ids, .rows_out = &self.draft_lm_rows } };
        if (std.mem.startsWith(u8, name, "mtp")) {
            if (!self.mtp_enabled) return null;
            return mtp_mod.resolveMtpTarget(&self.mtp, &self.cfg, self.tp, name);
        }

        if (!std.mem.startsWith(u8, name, "layers.")) return null;
        const rest = name["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const ckpt_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        const l = self.findLayerByCkpt(ckpt_idx) orelse return null;
        return types.resolveLayerTarget(&self.cfg, self.tp, l, rest[dot + 1 ..]);
    }

    pub fn profBegin(self: *Engine) u64 {
        return self.profBeginOn(self.stream);
    }

    pub fn profBeginOn(self: *Engine, stream: CUstream) u64 {
        if (!self.prof.active) return 0;
        if (self.prof.use_events) {
            if (self.prof_events.count >= self.prof_events.starts.len) {
                self.prof_events.dropped += 1;
                return 0;
            }
            const idx = self.prof_events.count;
            self.prof_events.count += 1;
            _ = self.cuda.cuEventRecord(self.prof_events.starts[idx], stream);
            return @as(u64, idx) + 1;
        }
        self.cuda.syncStream(self.stream) catch {};
        return monotonicNs();
    }

    pub fn profEnd(self: *Engine, acc: *u64, t0: u64) void {
        self.profEndOn(self.stream, acc, t0);
    }

    pub fn profEndOn(self: *Engine, stream: CUstream, acc: *u64, t0: u64) void {
        if (!self.prof.active or t0 == 0) return;
        if (self.prof.use_events) {
            const idx: usize = @intCast(t0 - 1);
            if (idx < self.prof_events.ends.len) {
                _ = self.cuda.cuEventRecord(self.prof_events.ends[idx], stream);
                self.prof_events.accs[idx] = acc;
                if (self.sample_routes) self.prof_events.layers[idx] = @intCast(self.route_layer);
            }
            return;
        }
        self.cuda.syncStream(self.stream) catch {};
        acc.* += monotonicNs() -| t0;
    }

    pub inline fn useWideBf16(self: *const Engine, B: i32) bool {
        return self.wide_bf16 and self.is_prefill and B >= 256 and self.tp.isDistributed();
    }

    pub fn recordBatch(self: *Engine, n_seqs: i32, steps_per_seq: i32, write_snaps: bool, compute_logits: bool, fused_argmax: bool) !void {
        if (write_snaps and (n_seqs < 1 or steps_per_seq < 1 or
            @as(i64, n_seqs) * steps_per_seq > tp_plan.max_verify_rows)) return error.VerifyBatchTooLarge;
        const B: i32 = n_seqs * steps_per_seq;
        const dim: i32 = @intCast(self.cfg.dim);
        if (!self.tp.isDistributed() and self.embed_kind == .none) {
            var p_emb = self.tok_embeddings;
            var p_st = self.streams;
            var p_tids = self.d_token_ids;
            var pb = B;
            var nres: i32 = @intCast(self.cfg.wide_residual.num_residuals);
            var d = dim;
            var args = [_]?*anyopaque{ &p_emb, &p_st, &p_tids, &pb, &nres, &d };
            try self.cuda.launchOn(self.stream, self.k.embed_init_batch, .{ (self.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
        } else {
            var p_nb = self.norm_buf;
            var p_tids = self.d_token_ids;
            var pb = B;
            var d = dim;
            var pvoff: i32 = @intCast(self.tp.vocabOffset(&self.cfg));
            var plv: i32 = @intCast(self.tp.localVocab(&self.cfg));
            switch (self.embed_kind) {
                .mxfp8 => {
                    var p_w = self.tok_embeddings;
                    var p_sc = self.embed_mxfp8_scale;
                    var l_args = [_]?*anyopaque{ &p_w, &p_sc, &p_tids, &p_nb, &pb, &d, &pvoff, &plv };
                    try self.cuda.launchOn(self.stream, self.k.embed_lookup_vp_mxfp8, .{ (self.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &l_args);
                },
                .exl3 => {
                    var pt = self.embed_exl3.trellis;
                    var psu = self.embed_exl3.suh;
                    var psv = self.embed_exl3.svh;
                    var psr: i32 = @intCast(self.embed_exl3.slice_rows);
                    var l_args = [_]?*anyopaque{ &pt, &psu, &psv, &p_tids, &p_nb, &pb, &d, &pvoff, &plv, &psr };
                    try self.cuda.launchOn(self.stream, self.k.embed_lookup_vp_exl3_k8, .{ self.cfg.dim / 128, @intCast(B), 1 }, .{ 32, 1, 1 }, 0, &l_args);
                },
                else => {
                    var p_emb = self.tok_embeddings;
                    var l_args = [_]?*anyopaque{ &p_emb, &p_nb, &p_tids, &pb, &d, &pvoff, &plv };
                    try self.cuda.launchOn(self.stream, self.k.embed_lookup_vp_bf16, .{ (self.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &l_args);
                },
            }
            if (self.tp.isDistributed()) {
                if (self.vision_ids.len != 0) try @import("images.zig").inject(self, self.vision_ids);
                try self.comm.allReduceSumBf16(&self.cuda, self.stream, self.norm_buf, @as(usize, @intCast(B)) * self.cfg.dim);
            }
            var p_st = self.streams;
            var nres: i32 = @intCast(self.cfg.wide_residual.num_residuals);
            var s_args = [_]?*anyopaque{ &p_nb, &p_st, &pb, &nres, &d };
            const k_sinit = if (self.useWideBf16(B)) self.k.streams_from_bf16_bf16 else self.k.streams_from_bf16;
            try self.cuda.launchOn(self.stream, k_sinit, .{ (self.cfg.dim + 255) / 256, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &s_args);
        }

        var moe_idx: i32 = 0;
        // Only defer a write if its very next consumer is the fused dual read.
        const fuse_dual = self.is_prefill and B >= 32 and dim == 5632 and
            self.cfg.wide_residual.num_residuals == 3;
        var pending: ?WideConnWeights = null;
        var pending_sum = false;
        for (self.layers, 0..) |*l, li| {
            const has_mixer = (l.spec.mixer != null);
            const has_ffn = (l.spec.ffn != null);
            if (pending) |conn| {
                try types.wideWriteDualNorm(self, pending_sum, conn, l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, self.shortcut_buf, l.attn_conn.read_logit, l.attn_norm, self.norm_buf, B);
                pending = null;
            } else if (l.spec.ffn == .moe and has_mixer) {
                try types.wideReadDualNorm(self, l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, self.shortcut_buf, l.attn_conn.read_logit, l.attn_norm, self.norm_buf, B);
            } else {
                if (l.spec.ffn == .moe) try types.wideReadNorm(self, l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, self.shortcut_buf, B);
                if (has_mixer) try types.wideReadNorm(self, l.attn_conn.read_logit, l.attn_norm, self.norm_buf, B);
            }
            // The branch forks after the previous fused read (overlap=1), right before ar1 (overlap=2), or right before GDP/MQA core (overlap=3).
            const can_overlap = self.is_prefill and B >= 64 and
                !write_snaps and !compute_logits and has_mixer and l.spec.ffn == .moe and
                l.moe.w1_is_exl3 and l.moe.w1_k_bits == 3 and l.moe.w2_is_exl3;
            const overlap_pre = self.options.overlap == 1 and can_overlap;
            const overlap_ar1 = self.options.overlap == 2 and can_overlap;
            const overlap_mid = (self.options.overlap == 3 or self.options.overlap == 4) and can_overlap;
            const overlap = overlap_pre or overlap_ar1 or overlap_mid;
            self.route_layer = l.spec.ckpt_index;
            errdefer if (overlap) self.cuda.syncStream(self.branch.stream) catch {};
            if (overlap_pre) try types.beginRouted(self, &l.moe, B, dim);
            if (l.spec.mixer) |mixer| {
                const fuse_conn: ?WideConnWeights = if (!has_ffn) l.attn_conn else null;
                const ar1_moe: ?*const types.MoeWeights = if (overlap_ar1) &l.moe else null;
                const mid_moe: ?*const types.MoeWeights = if (overlap_mid) &l.moe else null;
                const fused_ww = switch (mixer) {
                    .gdp => try self.recordGdp(l, n_seqs, steps_per_seq, dim, write_snaps, fuse_conn, ar1_moe, mid_moe),
                    .sparse_mqa => try self.recordSparseMqa(l, B, dim, fuse_conn, n_seqs == 1, ar1_moe, mid_moe),
                    else => false,
                };
                if (has_ffn) {
                    try types.wideWriteReadNorm(self, self.mixer_out, l.attn_conn, l.ffn_conn.read_logit, l.ffn_norm, self.ffn_in, B);
                } else if (!fused_ww) {
                    try types.wideWrite(self, self.mixer_out, l.attn_conn, B);
                }
            }
            if (l.spec.ffn) |ffn| {
                if (!has_mixer) try types.wideReadNorm(self, l.ffn_conn.read_logit, l.ffn_norm, self.ffn_in, B);
                const combine_next = fuse_dual and li + 1 < self.layers.len and
                    self.layers[li + 1].spec.mixer != null and self.layers[li + 1].spec.ffn == .moe;
                var ffn_fused_ww = false;
                switch (ffn) {
                    .dense_ffn => {
                        const inter: i32 = @intCast(self.tp.localDenseHidden(&self.cfg));
                        try types.gemmW1ActivatedForW2(self, l.dense_ffn.w1, l.dense_ffn.w2, self.ffn_in, self.dense_inter, B, inter, dim);
                        try types.gemmFp8(self, l.dense_ffn.w2, self.dense_inter, self.ffn_out, B, dim, inter);
                        if (self.tp.isDistributed()) {
                            ffn_fused_ww = try self.comm.tryRoceAllReduceWideWriteBf16(
                                &self.cuda,
                                self.stream,
                                self.ffn_out,
                                self.streams,
                                l.ffn_conn.write_logit,
                                l.ffn_conn.retention_logit,
                                B,
                                @intCast(self.cfg.wide_residual.num_residuals),
                                dim,
                                self.cfg.wide_residual.max_forget,
                            );
                            if (!ffn_fused_ww) {
                                const t_ar20 = self.profBegin();
                                try self.allReducePrefillBf16(self.ffn_out, @as(usize, @intCast(B)) * self.cfg.dim);
                                self.profEnd(&self.prof.nccl_ar2_ns, t_ar20);
                            }
                        }
                    },
                    .moe => {
                        if (self.is_prefill and B >= 8 and self.w1_hessians != 0) self.cur_moe_idx = moe_idx;
                        defer self.cur_moe_idx = -1;
                        try types.finishMoe(self, &l.moe, B, dim, overlap, combine_next);
                        moe_idx += 1;
                    },
                    else => {},
                }
                if (!ffn_fused_ww) {
                    if (combine_next) {
                        pending_sum = ffn == .moe;
                        pending = l.ffn_conn;
                    } else {
                        try types.wideWrite(self, self.ffn_out, l.ffn_conn, B);
                    }
                }
            }
        }

        // Always compute final readout + norm into norm_buf [B, dim] (needed for MTP hidden states).
        try types.wideReadNorm(self, self.readout_logit, self.final_norm, self.norm_buf, B);
        if (write_snaps) {
            try self.cuda.dtodAsync(self.mtp.verify_base_h, self.norm_buf, @as(usize, @intCast(B)) * self.cfg.dim * 2, self.stream);
        }
        if (!compute_logits) return;

        if (fused_argmax) {
            try mtp_mod.launchFusedLmHeadArgmax(self, self.norm_buf, self.argmax_buf, B);
        } else {
            try types.launchLmHeadFullLogits(self, self.norm_buf, self.logits_buf, B);
        }
    }

    fn recordGdp(self: *Engine, l: *const LayerWeights, n_seqs: i32, steps_per_seq: i32, dim: i32, write_snaps: bool, fuse_ww: ?WideConnWeights, ar1_moe: ?*const types.MoeWeights, mid_moe: ?*const types.MoeWeights) !bool {
        const B: i32 = n_seqs * steps_per_seq;
        const g = &l.gdp;
        const gp = &self.gdp_pools[l.gdp_pool_idx];
        const sn: ?*const mtp_mod.GdpSnaps = if (write_snaps) &self.mtp.snaps[l.gdp_pool_idx] else null;
        const loc_gdp_qk: u32 = self.tp.localGdpQkHeads(&self.cfg);
        const loc_gdp_v: u32 = self.tp.localGdpVHeads(&self.cfg);
        const q_dim: i32 = @intCast(loc_gdp_qk * self.cfg.gdp.qk_head_dim);
        const k_dim: i32 = q_dim * @as(i32, @intCast(self.cfg.gdp.num_householder));
        const v_dim: i32 = @intCast(loc_gdp_v * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder);
        const o_dim: i32 = @intCast(loc_gdp_v * self.cfg.gdp.v_head_dim);
        const nh: i32 = @intCast(loc_gdp_v);
        const nb: i32 = nh * @as(i32, @intCast(self.cfg.gdp.num_householder));

        try types.gemmFp8(self, g.wq, self.norm_buf, self.gdp_q, B, q_dim, dim);
        try types.gemmFp8Reuse(self, g.wk, self.norm_buf, self.gdp_k, B, k_dim, dim);
        try types.gemmFp8Reuse(self, g.wv, self.norm_buf, self.gdp_v, B, v_dim, dim);
        try types.gemmFp8Reuse(self, g.wo_gate, self.norm_buf, self.gdp_gate, B, o_dim, dim);
        if (self.is_prefill and B >= 16 and g.w_decay_beta != 0 and self.blas() != null and
            self.blas().?.runBf16(g.w_decay_beta, self.norm_buf, self.gdp_out, @intCast(B), @intCast(nh + nb), @intCast(dim), false, self.stream))
        {
            var pf = self.gdp_out;
            var pd = self.gdp_decay_logit;
            var pb_out = self.gdp_beta_logit;
            var pB = B;
            var pnh = nh;
            var pnb = nb;
            var sargs = [_]?*anyopaque{ &pf, &pd, &pb_out, &pB, &pnh, &pnb };
            try self.cuda.launchOn(self.stream, self.k.split_decay_beta_bf16, .{ @intCast(@divTrunc(B + 3, 4)), 1, 1 }, .{ 32, 4, 1 }, 0, &sargs);
        } else {
            try types.gemmBf16(self, g.w_decay, self.norm_buf, self.gdp_decay_logit, B, nh, dim);
            try types.gemmBf16(self, g.w_beta, self.norm_buf, self.gdp_beta_logit, B, nb, dim);
        }
        if (mid_moe) |moe_w| try types.beginRouted(self, moe_w, B, dim);
        if (n_seqs == 1 and steps_per_seq >= 32 and !write_snaps) {
            const t_gdp0 = self.profBegin();
            const dense_cap: usize = @max(self.tp.localDenseHidden(&self.cfg), self.tp.localSharedHidden(&self.cfg));
            const wy_ok = self.gdp_wy and B >= 64 and
                self.cfg.gdp.qk_head_dim == 128 and self.cfg.gdp.v_head_dim == 64 and
                self.cfg.gdp.num_householder == 3 and loc_gdp_qk == loc_gdp_v and
                @as(usize, loc_gdp_qk) * 432 <= dense_cap;
            if (wy_ok) {
                const n_chunks: i32 = @divTrunc(B + 15, 16);
                const w_bytes: usize = @as(usize, loc_gdp_qk) * @as(usize, @intCast(n_chunks)) * 48 * 128 * 2;
                var pqst = gp.q_conv_pool;
                var pkst = gp.k_conv_pool;
                var pvst = gp.v_conv_pool;
                var pq = self.gdp_q;
                var pk = self.gdp_k;
                var pv = self.gdp_v;
                var pqw = g.q_conv1d;
                var pkw = g.k_conv1d;
                var pvw = g.v_conv1d;
                var pdl = self.gdp_decay_logit;
                var pal = g.a_log;
                var pdtb = g.dt_bias;
                var pbet = self.gdp_beta_logit;
                var psl = self.d_seq_slots;
                var pw_buf = self.gdp_k_c;
                var pkdec = self.dense_inter;
                var pqdec = self.gdp_q_c;
                var pu_buf = self.gdp_v_c;
                var pa_buf = self.dense_inter + w_bytes;
                var pgend = self.gdp_g;
                var pm = B;
                var pnh = nh;
                var plb: f32 = self.cfg.gdp.decay_lower_bound;
                var a1 = [_]?*anyopaque{
                    &pqst,   &pkst,  &pvst, &pq,   &pk,  &pv,     &pqw,   &pkw,   &pvw,
                    &pdl,    &pal,   &pdtb, &pbet, &psl, &pw_buf, &pkdec, &pqdec, &pu_buf,
                    &pa_buf, &pgend, &pm,   &pnh,  &plb,
                };
                try self.cuda.launchOn(self.stream, self.k.gdp_wy_stage1, .{ @intCast(n_chunks), loc_gdp_qk, 1 }, .{ 256, 1, 1 }, 0, &a1);
                var ps = gp.s_pool;
                var po = self.gdp_out;
                const marked = self.mark_base != 0;
                var pm_ptr = self.mark_base + self.prefix.layerBytes() * l.gdp_pool_idx;
                var pm_len = self.mark_len;
                if (marked) {
                    if (self.mark_layers != l.gdp_pool_idx or pm_len < 16 or pm_len >= B or @mod(pm_len, 16) != 0) return error.BadPrefix;
                    self.mark_layers += 1;
                }
                var a2 = [_]?*anyopaque{
                    &ps,     &pqst,  &pkst,  &pvst,   &pq,     &pk,    &pv,
                    &pw_buf, &pkdec, &pqdec, &pu_buf, &pa_buf, &pgend, &po,
                    &psl,    &pm,    &pnh,   &pm_ptr, &pm_len,
                };
                try self.cuda.launchOn(self.stream, if (marked) self.k.gdp_wy_stage2_mark else self.k.gdp_wy_stage2, .{ loc_gdp_qk * 2, 1, 1 }, .{ 256, 1, 1 }, 77824, &a2);
            } else if (self.gdp_fused) {
                var ps = gp.s_pool;
                var pqst = gp.q_conv_pool;
                var pkst = gp.k_conv_pool;
                var pvst = gp.v_conv_pool;
                var pq = self.gdp_q;
                var pk = self.gdp_k;
                var pv = self.gdp_v;
                var pqw = g.q_conv1d;
                var pkw = g.k_conv1d;
                var pvw = g.v_conv1d;
                var pdl = self.gdp_decay_logit;
                var pal = g.a_log;
                var pdtb = g.dt_bias;
                var pbet = self.gdp_beta_logit;
                var po = self.gdp_out;
                var psl = self.d_seq_slots;
                var pm = B;
                var pnh = nh;
                var plb: f32 = self.cfg.gdp.decay_lower_bound;
                var args = [_]?*anyopaque{ &ps, &pqst, &pkst, &pvst, &pq, &pk, &pv, &pqw, &pkw, &pvw, &pdl, &pal, &pdtb, &pbet, &po, &psl, &pm, &pnh, &plb };
                try self.cuda.launchOn(self.stream, self.k.gdp_prefill_fused, .{ loc_gdp_qk * 2, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            } else {
                const gy_m: u32 = @intCast(@divTrunc(B + 63, 64));
                {
                    var px = self.gdp_q;
                    var pst = gp.q_conv_pool;
                    var pw = g.q_conv1d;
                    var po = self.gdp_q_c;
                    var psl = self.d_seq_slots;
                    var pB = B;
                    var pc = q_dim;
                    var a1 = [_]?*anyopaque{ &px, &pst, &pw, &po, &psl, &pB, &pc };
                    try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_silu_prefill, .{ @intCast(@divTrunc(q_dim + 255, 256)), gy_m, 1 }, .{ 256, 1, 1 }, 0, &a1);
                    var a2 = [_]?*anyopaque{ &px, &pst, &psl, &pB, &pc };
                    try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_save_state, .{ @intCast(@divTrunc(q_dim + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &a2);
                }
                {
                    var px = self.gdp_k;
                    var pst = gp.k_conv_pool;
                    var pw = g.k_conv1d;
                    var po = self.gdp_k_c;
                    var psl = self.d_seq_slots;
                    var pB = B;
                    var pc = k_dim;
                    var a1 = [_]?*anyopaque{ &px, &pst, &pw, &po, &psl, &pB, &pc };
                    try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_silu_prefill, .{ @intCast(@divTrunc(k_dim + 255, 256)), gy_m, 1 }, .{ 256, 1, 1 }, 0, &a1);
                    var a2 = [_]?*anyopaque{ &px, &pst, &psl, &pB, &pc };
                    try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_save_state, .{ @intCast(@divTrunc(k_dim + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &a2);
                }
                {
                    var px = self.gdp_v;
                    var pst = gp.v_conv_pool;
                    var pw = g.v_conv1d;
                    var po = self.gdp_v_c;
                    var psl = self.d_seq_slots;
                    var pB = B;
                    var pc = v_dim;
                    var a1 = [_]?*anyopaque{ &px, &pst, &pw, &po, &psl, &pB, &pc };
                    try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_silu_prefill, .{ @intCast(@divTrunc(v_dim + 255, 256)), gy_m, 1 }, .{ 256, 1, 1 }, 0, &a1);
                    var a2 = [_]?*anyopaque{ &px, &pst, &psl, &pB, &pc };
                    try self.cuda.launchOn(self.stream, self.k.gdp_conv1d_save_state, .{ @intCast(@divTrunc(v_dim + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &a2);
                }
                {
                    var pdl = self.gdp_decay_logit;
                    var pal = g.a_log;
                    var pdtb = g.dt_bias;
                    var pgo = self.gdp_g;
                    var pB = B;
                    var pnh = nh;
                    var plb: f32 = self.cfg.gdp.decay_lower_bound;
                    var args = [_]?*anyopaque{ &pdl, &pal, &pdtb, &pgo, &pB, &pnh, &plb };
                    const tot: u32 = @intCast(@as(usize, @intCast(B)) * @as(usize, @intCast(nh)));
                    try self.cuda.launchOn(self.stream, self.k.gdp_log_decay_batch, .{ (tot + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
                {
                    var ps = gp.s_pool;
                    var pq = self.gdp_q_c;
                    var pk = self.gdp_k_c;
                    var pv = self.gdp_v_c;
                    var pg = self.gdp_g;
                    var pbet = self.gdp_beta_logit;
                    var po = self.gdp_out;
                    var psl = self.d_seq_slots;
                    var pm = B;
                    var pnh = nh;
                    var args = [_]?*anyopaque{ &ps, &pq, &pk, &pv, &pg, &pbet, &po, &psl, &pm, &pnh };
                    try self.cuda.launchOn(self.stream, self.k.gdp_prefill_recur, .{ loc_gdp_qk * 2, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }
            {
                var px = self.gdp_out;
                var pg = self.gdp_gate;
                var pw = g.o_norm;
                var po = self.gdp_norm_out;
                var pB = B;
                var png = nh;
                var pgs: i32 = @intCast(self.cfg.gdp.v_head_dim);
                var peps: f32 = self.cfg.norm_eps;
                var dam: CUdeviceptr = if (pgs == 64) try types.prepareFusedAmax(self, self.gdp_norm_out, @as(i64, B) * o_dim) else 0;
                var args = [_]?*anyopaque{ &px, &pg, &pw, &po, &pB, &png, &pgs, &peps, &dam };
                if (pgs == 64) {
                    const tot_g: u32 = @intCast(@as(usize, @intCast(B)) * @as(usize, @intCast(nh)));
                    try self.cuda.launchOn(self.stream, self.k.gdp_gated_rms_norm_batch, .{ (tot_g + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                } else {
                    try self.cuda.launchOn(self.stream, self.k.gdp_gated_rms_norm_batch, .{ @intCast(nh), @intCast(B), 1 }, .{ 64, 1, 1 }, (64 + 64) * 4, &args);
                }
            }
            self.profEnd(&self.prof.gdp_core_ns, t_gdp0);
        } else {
            var ps = gp.s_pool;
            var pqc = gp.q_conv_pool;
            var pkc = gp.k_conv_pool;
            var pvc = gp.v_conv_pool;
            var pss: CUdeviceptr = if (sn) |s| s.s_snaps else 0;
            var pqs: CUdeviceptr = if (sn) |s| s.q_conv_snaps else 0;
            var pks: CUdeviceptr = if (sn) |s| s.k_conv_snaps else 0;
            var pvs: CUdeviceptr = if (sn) |s| s.v_conv_snaps else 0;
            var pq = self.gdp_q;
            var pk = self.gdp_k;
            var pv = self.gdp_v;
            var pgate = self.gdp_gate;
            var pdec = self.gdp_decay_logit;
            var pbet = self.gdp_beta_logit;
            var pqcw = g.q_conv1d;
            var pkcw = g.k_conv1d;
            var pvcw = g.v_conv1d;
            var palog = g.a_log;
            var pdtb = g.dt_bias;
            var ponw = g.o_norm;
            var po = self.gdp_norm_out;
            var psl = self.d_seq_slots;
            var pns = n_seqs;
            var pst = steps_per_seq;
            var pnh = nh;
            var peps: f32 = self.cfg.norm_eps;
            var plb: f32 = self.cfg.gdp.decay_lower_bound;
            var psib: i32 = if (self.verify_sib_last) 1 else 0;
            var args = [_]?*anyopaque{ &ps, &pqc, &pkc, &pvc, &pss, &pqs, &pks, &pvs, &pq, &pk, &pv, &pgate, &pdec, &pbet, &pqcw, &pkcw, &pvcw, &palog, &pdtb, &ponw, &po, &psl, &pns, &pst, &pnh, &peps, &plb, &psib };
            try self.cuda.launchOn(self.stream, self.k.gdp_chain_fused, .{ loc_gdp_qk, @intCast(n_seqs), 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        try types.gemmFp8(self, g.wo, self.gdp_norm_out, self.mixer_out, B, dim, o_dim);
        if (self.tp.isDistributed()) {
            if (fuse_ww) |conn| {
                if (try self.comm.tryRoceAllReduceWideWriteBf16(
                    &self.cuda,
                    self.stream,
                    self.mixer_out,
                    self.streams,
                    conn.write_logit,
                    conn.retention_logit,
                    B,
                    @intCast(self.cfg.wide_residual.num_residuals),
                    dim,
                    self.cfg.wide_residual.max_forget,
                )) return true;
            }
            if (ar1_moe) |moe_w| try types.beginRouted(self, moe_w, B, dim);
            const t_ar10 = self.profBegin();
            try self.allReducePrefillBf16(self.mixer_out, @as(usize, @intCast(B)) * self.cfg.dim);
            self.profEnd(&self.prof.nccl_ar1_ns, t_ar10);
        }
        return false;
    }

    fn writeOwnedKv(self: *Engine, m: *const types.SparseMqaWeights, mp: *const MqaPool, slots: CUdeviceptr, B: i32, dim: i32, hd: i32, run_topk: bool, single_slot: bool) !void {
        try types.gemmFp8Reuse(self, m.wk, self.norm_buf, self.mqa_k, B, hd, dim);
        try types.gemmFp8Reuse(self, m.wv, self.norm_buf, self.mqa_v, B, hd, dim);
        if (self.dsa_indexer_enabled) {
            const t_dsa0 = self.profBegin();
            try types.recordDsaKvAndIndexer(
                self,
                &m.indexer,
                mp,
                self.norm_buf,
                self.mqa_k,
                self.mqa_v,
                slots,
                self.d_positions,
                B,
                dim,
                hd,
                run_topk,
                single_slot,
            );
            self.profEnd(&self.prof.dsa_idx_ns, t_dsa0);
        } else {
            var pk = self.mqa_k;
            var pv = self.mqa_v;
            var pkc = mp.k_pool;
            var pks = mp.ks_pool;
            var pvc = mp.v_pool;
            var pvs = mp.vs_pool;
            var psl = slots;
            var ppos = self.d_positions;
            var pB = B;
            var pms: i32 = @intCast(self.max_seq);
            var phd = hd;
            var args = [_]?*anyopaque{ &pk, &pv, &pkc, &pks, &pvc, &pvs, &psl, &ppos, &pB, &pms, &phd };
            try self.cuda.launchOn(self.stream, self.k.kv_write_fp8_batch, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    }

    fn attendOwned(self: *Engine, mp: *const MqaPool, slots: CUdeviceptr, B: i32, hd: i32, loc_mqa_h: u32, run_topk: bool, query: CUdeviceptr) !void {
        {
            const t_mqa0 = self.profBegin();
            var pq = query;
            var pkc = mp.k_pool;
            var pks = mp.ks_pool;
            var pvc = mp.v_pool;
            var pvs = mp.vs_pool;
            var ptki: CUdeviceptr = if (run_topk) self.dsa_topk_idx else 0;
            var po = self.mqa_out;
            var psl = slots;
            var ppos = self.d_positions;
            var pB = B;
            var pms: i32 = @intCast(self.max_seq);
            var pnh: i32 = @intCast(loc_mqa_h);
            var phd = hd;
            var ptk: i32 = @intCast(self.cfg.dsa.topk);
            var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
            if (B >= 32 and !run_topk and loc_mqa_h == 16 and self.cfg.head_dim == 256) {
                var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &po, &psl, &ppos, &pB, &pms, &pnh, &ptk, &pscale };
                try self.cuda.launchOn(self.stream, self.k.sparse_mqa_fp8_tc, .{ @intCast(@divTrunc(B + 1, 2)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
            } else if (B >= 32 and run_topk and self.mqa_f16 and !self.verify_sib_last and loc_mqa_h == 16 and self.cfg.head_dim == 256) {
                var dam = try types.prepareFusedAmax(self, self.mqa_out, @as(i64, B) * @as(i64, loc_mqa_h) * hd);
                var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptki, &po, &psl, &ppos, &pB, &pms, &pnh, &ptk, &pscale, &dam };
                try self.cuda.launchOn(self.stream, self.k.sparse_mqa_f16_fast, .{ @intCast(B), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
            } else if (B >= 32 and run_topk and self.options.producers != 0 and !self.verify_sib_last and loc_mqa_h == 16 and self.cfg.head_dim == 256) {
                var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptki, &po, &psl, &ppos, &pB, &pms, &pnh, &ptk, &pscale };
                const kernel = switch (self.options.producers) {
                    1 => self.k.sparse_mqa_fp8_tc_indexed_single,
                    2 => self.k.sparse_mqa_fp8_tc_indexed_pair,
                    else => self.k.sparse_mqa_fp8_tc_indexed,
                };
                try self.cuda.launchOn(self.stream, kernel, .{ @intCast(B), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
            } else {
                var psib: i32 = if (self.verify_sib_last) 1 else 0;
                var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptki, &po, &psl, &ppos, &pB, &pms, &pnh, &phd, &ptk, &pscale, &psib };
                if (self.is_prefill and B >= 32 and run_topk and !self.verify_sib_last and loc_mqa_h == 16 and self.cfg.head_dim == 256) {
                    try self.cuda.launchOn(self.stream, self.k.mqa_strict_quad, .{ 1, @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &args);
                } else {
                    if (!self.is_prefill and B <= @as(i32, tp_plan.max_verify_rows) and hd == 256) {
                        try types.launchMqaSmall(self, loc_mqa_h, B, &args);
                    } else {
                        try self.cuda.launchOn(self.stream, self.k.sparse_mqa_fp8_tiled, .{ (loc_mqa_h + 7) / 8, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
                    }
                }
            }
            self.profEnd(&self.prof.mqa_attn_ns, t_mqa0);
        }
    }

    fn recordSparseMqa(self: *Engine, l: *const LayerWeights, B: i32, dim: i32, fuse_ww: ?WideConnWeights, single_slot: bool, ar1_moe: ?*const types.MoeWeights, mid_moe: ?*const types.MoeWeights) !bool {
        const m = &l.mqa;
        const mp = &self.mqa_pools[l.mqa_pool_idx];
        const loc_mqa_h: u32 = self.tp.localMqaHeads(&self.cfg);
        const q_total: i32 = @intCast(loc_mqa_h * self.cfg.head_dim);
        const hd: i32 = @intCast(self.cfg.head_dim);
        try types.gemmFp8(self, m.wq, self.norm_buf, self.mqa_q, B, q_total, dim);
        if (mid_moe) |moe_w| try types.beginRouted(self, moe_w, B, dim);
        const run_topk = self.dsa_indexer_enabled and !self.prefill_skip_dsa_topk;
        const owns = tp_plan.ownsPool(self.kv_shard, self.tp.rank, l.mqa_pool_idx);
        const staged = tp_plan.stagePrefill(self.prefill_stage, self.is_prefill, single_slot, B, self.dsa_start);
        if (staged) {
            // Only the owner retains the full history. Broadcast just the old
            // rows on this stream before both ranks project the new keys and
            // values. Absolute positions stay unchanged, the slot view is 0.
            const owner: u32 = @intCast(l.mqa_pool_idx % 2);
            const off = self.dsa_start;
            if (self.prefill_slot >= self.num_slots or off + @as(usize, @intCast(B)) > self.max_seq) return error.BadPrefix;
            const dim_k: usize = self.cfg.head_dim;
            const dim_i: usize = self.cfg.dsa.head_dim;
            const view = if (owns) mp.region(self.prefill_slot * self.max_seq, dim_k, dim_i) else self.stage_pool;
            try self.comm.broadcastKv(self.stream, owner, self.group_kv, .{
                .{ .ptr = view.k_pool, .bytes = off * dim_k },
                .{ .ptr = view.v_pool, .bytes = off * dim_k },
                .{ .ptr = view.k_idx_pool, .bytes = off * dim_i },
                .{ .ptr = view.ks_pool, .bytes = off * 4 },
                .{ .ptr = view.vs_pool, .bytes = off * 4 },
                .{ .ptr = view.ks_idx_pool, .bytes = off * 4 },
            });
            try self.writeOwnedKv(m, &view, self.stage_ids, B, dim, hd, run_topk, single_slot);
            try self.attendOwned(&view, self.stage_ids, B, hd, loc_mqa_h, run_topk, self.mqa_q);
        } else if (self.kv_shard) {
            // Transfer only the peer's query slice and its answer. Both projections stay
            // TP-sliced and the existing output reduction keeps its original order.
            const owner: u32 = @intCast(l.mqa_pool_idx % 2);
            const count = @as(usize, @intCast(B)) * @as(usize, @intCast(q_total));
            try self.comm.broadcastMqa(self.stream, if (owns) self.peer_q else self.mqa_q, count, 1 - owner);
            if (owns) {
                try self.writeOwnedKv(m, mp, self.d_slot_ids, B, dim, hd, run_topk, single_slot);
                try self.attendOwned(mp, self.d_slot_ids, B, hd, loc_mqa_h, run_topk, self.peer_q);
            }
            try self.comm.broadcastMqa(self.stream, self.mqa_out, count, owner);
        } else {
            try self.writeOwnedKv(m, mp, self.d_slot_ids, B, dim, hd, run_topk, single_slot);
        }
        // Same-stream order keeps the peer response live through its broadcast.
        if (owns and !staged) try self.attendOwned(mp, self.d_slot_ids, B, hd, loc_mqa_h, run_topk, self.mqa_q);
        try types.gemmFp8(self, m.wo, self.mqa_out, self.mixer_out, B, dim, q_total);
        if (self.tp.isDistributed()) {
            if (fuse_ww) |conn| {
                if (try self.comm.tryRoceAllReduceWideWriteBf16(
                    &self.cuda,
                    self.stream,
                    self.mixer_out,
                    self.streams,
                    conn.write_logit,
                    conn.retention_logit,
                    B,
                    @intCast(self.cfg.wide_residual.num_residuals),
                    dim,
                    self.cfg.wide_residual.max_forget,
                )) return true;
            }
            if (ar1_moe) |moe_w| try types.beginRouted(self, moe_w, B, dim);
            const t_ar1m = self.profBegin();
            try self.allReducePrefillBf16(self.mixer_out, @as(usize, @intCast(B)) * self.cfg.dim);
            self.profEnd(&self.prof.nccl_ar1_ns, t_ar1m);
        }
        return false;
    }

    pub fn usesFp8Reduction(self: *const Engine, count: usize) bool {
        return self.ar_fp8 and self.is_prefill and self.ar_fp8_send != 0 and
            count >= 512 * @as(usize, self.cfg.dim) and (count & 127) == 0 and
            count / 2 + count / 64 <= self.ar_fp8_cap;
    }

    pub fn allReducePrefillBf16(self: *Engine, dev_ptr: CUdeviceptr, count: usize) !void {
        if (self.usesFp8Reduction(count)) {
            return self.reduceFp8Pair(dev_ptr, count / 2, count / 2);
        }
        try self.comm.allReduceSumBf16(&self.cuda, self.stream, dev_ptr, count);
    }

    pub fn reduceFp8Pair(self: *Engine, dev_ptr: CUdeviceptr, stride: usize, half: usize) !void {
        const n_blks = half >> 6;
        const pkt_bytes = half + n_blks * 2;
        if (half == 0 or half > stride or half % 64 != 0 or pkt_bytes > self.ar_fp8_cap)
            return error.InvalidReductionRange;
        const gx: u32 = @intCast((n_blks + 7) >> 3);
        const my_off: usize = @as(usize, self.tp.rank) * stride * 2;
        const peer_off: usize = @as(usize, 1 - self.tp.rank) * stride * 2;
        var phalf: i64 = @intCast(half);
        {
            var psrc = dev_ptr + peer_off;
            var ppkt = self.ar_fp8_send;
            var args = [_]?*anyopaque{ &psrc, &ppkt, &phalf };
            try self.cuda.launchOn(self.stream, self.k.ar_fp8_quant, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        try self.comm.sendRecvBytes(self.stream, self.ar_fp8_send, self.ar_fp8_recv, pkt_bytes);
        {
            var pmy = dev_ptr + my_off;
            var precv = self.ar_fp8_recv;
            var psend = self.ar_fp8_send;
            var args = [_]?*anyopaque{ &pmy, &precv, &psend, &phalf };
            try self.cuda.launchOn(self.stream, self.k.ar_fp8_add_requant, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        try self.comm.sendRecvBytes(self.stream, self.ar_fp8_send, self.ar_fp8_recv, pkt_bytes);
        {
            var pdst = dev_ptr + peer_off;
            var precv = self.ar_fp8_recv;
            var args = [_]?*anyopaque{ &pdst, &precv, &phalf };
            try self.cuda.launchOn(self.stream, self.k.ar_fp8_dequant, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    }

    pub fn recordMoeWeights(self: *Engine, m: *const types.MoeWeights, B: i32, dim: i32) !void {
        return types.recordMoeWeights(self, m, B, dim);
    }

    pub fn dumpW1Hessians(self: *Engine, io: std.Io) !usize {
        const dir = self.w1_hessian_dir orelse return 0;
        if (self.w1_hessians == 0) return 0;
        if (self.hessian_failed) return error.InvalidHessianCollection;
        try cuda_api.check(self.cuda.cuCtxSetCurrent(self.cuda.ctx));
        try self.cuda.syncStream(self.stream);
        try self.comm.checkRoceHealth();
        const latent: usize = self.cfg.moe.expert_latent_dim;
        const h_bytes: usize = latent * latent * 4;
        const host = try self.a.alloc(u8, h_bytes);
        defer self.a.free(host);

        var written: usize = 0;
        var moe_idx: usize = 0;
        var pbuf: [256]u8 = undefined;
        var meta_list: std.ArrayList(u8) = .empty;
        defer meta_list.deinit(self.a);
        try meta_list.appendSlice(self.a, "{\"latent_dim\":");
        {
            var nb: [32]u8 = undefined;
            try meta_list.appendSlice(self.a, try std.fmt.bufPrint(&nb, "{d},\"tokens\":{d},\"layers\":[", .{ latent, self.w1_hessian_tokens }));
        }
        for (self.layers) |l| {
            if (l.spec.ffn != .moe) continue;
            try self.cuda.dtoh(host, self.w1_hessians + moe_idx * h_bytes);
            const path = try std.fmt.bufPrint(&pbuf, "{s}/layer_{d}.f32", .{ dir, l.spec.ckpt_index });
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = host });
            if (written > 0) try meta_list.append(self.a, ',');
            var lb: [32]u8 = undefined;
            try meta_list.appendSlice(self.a, try std.fmt.bufPrint(&lb, "{d}", .{l.spec.ckpt_index}));
            moe_idx += 1;
            written += 1;
        }
        if (self.mtp_enabled and moe_idx < 37) {
            try self.cuda.dtoh(host, self.w1_hessians + 36 * h_bytes);
            const path = try std.fmt.bufPrint(&pbuf, "{s}/mtp_0.f32", .{dir});
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = host });
            written += 1;
        }
        try meta_list.appendSlice(self.a, "]}\n");
        const mpath = try std.fmt.bufPrint(&pbuf, "{s}/meta.json", .{dir});
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = mpath, .data = meta_list.items });
        return written;
    }

    pub fn poolTokens(self: *const Engine) u64 {
        return self.kv_pool.poolTokens();
    }

    pub fn kvSlotCap(self: *const Engine, slot: usize) usize {
        return self.kv_pool.slotCap(slot);
    }

    pub fn uploadSlotIds(self: *Engine, slots: []const i32) !void {
        if (!self.kv_pool.enabled) {
            try self.cuda.htodAsync(self.d_slot_ids, std.mem.sliceAsBytes(slots), self.stream);
            return;
        }
        var mapped: [MAX_PREFILL_CHUNK]i32 = undefined;
        self.kv_pool.mapSlots(mapped[0..slots.len], slots);
        try self.cuda.htodAsync(self.d_slot_ids, std.mem.sliceAsBytes(mapped[0..slots.len]), self.stream);
    }

    pub fn uploadMtpSlotIds(self: *Engine, slots: []const i32) !void {
        if (!self.kv_pool.enabled) {
            try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(slots), self.stream);
            return;
        }
        var mapped: [MAX_PREFILL_CHUNK]i32 = undefined;
        self.kv_pool.mapSlots(mapped[0..slots.len], slots);
        try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(mapped[0..slots.len]), self.stream);
    }

    pub fn kvRebalance(self: *Engine, wire: kv_pool_mod.RebalanceWire) !void {
        if (!self.kv_pool.enabled) return;
        try self.kv_pool.validateWire(wire);
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            try self.comm.sendCtrl(.{ .op = @backingInt(tp_comm.CtrlOp.kv_rebalance), .flags = 0 }, std.mem.asBytes(&wire));
        }
        try self.kv_pool.applyGpu(self, wire);
        std.debug.print("[KvPool r={d}] rebalanced bases={any} caps={any} keep={any}\n", .{
            self.tp.rank, wire.new_base, wire.new_cap, wire.keep,
        });
    }

    pub fn prepareRetired(self: *Engine, slot: usize, prompt: []const u32, matched: usize, allow_sibling: bool) !usize {
        const sibling = @import("sibling.zig");
        const branch = if (allow_sibling) sibling.choose(self.prefix.slots, slot, prompt, matched, self.prefix.exact_prompt) else null;
        const best: usize = if (branch) |candidate| candidate.count else matched;
        if (self.prefix.idle_cache) {
            if (self.retired.choose(&self.prefix.slots[slot], slot, prompt, best, self.prefix.exact_prompt)) |cmd| {
                if (self.tp.isDistributed() and self.tp.rank == 0) try self.comm.sendCtrl(cmd, &.{});
                if (cmd.op == @backingInt(tp_comm.CtrlOp.nvme_load)) {
                    const restored = try self.retired.applyNvmeLoad(self, cmd);
                    if (restored != 0) return restored;
                } else {
                    try self.retired.apply(self, cmd);
                    if (cmd.start_pos != 0) return cmd.start_pos;
                }
            }
        }
        if (branch) |cmd| {
            if (self.tp.isDistributed() and self.tp.rank == 0) try self.comm.sendCtrl(cmd, &.{});
            try sibling.apply(self, cmd);
            return cmd.count;
        }
        return 0;
    }

    pub fn forwardPrefill(
        self: *Engine,
        slot: usize,
        tokens: []const u32,
        temperature: f32,
        top_p: f32,
        rng: ?*std.Random.DefaultPrng,
    ) !u32 {
        return self.forwardPrefillFrom(slot, tokens, 0, .none, temperature, top_p, 0.0, rng);
    }

    pub fn forwardPrefillFrom(
        self: *Engine,
        slot: usize,
        tokens: []const u32,
        start_pos: usize,
        match_kind: prefix_mod.MatchKind,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng: ?*std.Random.DefaultPrng,
    ) !u32 {
        return self.prefillPiece(slot, tokens, start_pos, match_kind, temperature, top_p, min_p, rng, false);
    }

    pub fn prefillPiece(
        self: *Engine,
        slot: usize,
        tokens: []const u32,
        start_pos: usize,
        match_kind: prefix_mod.MatchKind,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng: ?*std.Random.DefaultPrng,
        partial: bool,
    ) !u32 {
        if (tokens.len == 0 or start_pos > tokens.len or slot >= self.num_slots or tokens.len > self.max_seq or
            (start_pos == 0) != (match_kind == .none) or
            (start_pos == tokens.len and (partial or match_kind != .snap or !self.prefix.exact_prompt))) return error.BadPrefix;
        const use_sample = (!partial and temperature > 0.0 and rng != null);
        const seed: u64 = if (use_sample) rng.?.random().int(u64) else 0;
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            const flags: u8 = (if (partial) @as(u8, 0x40) else 0) | @as(u8, @backingInt(match_kind)) | (if (use_sample) @as(u8, 0x80) else 0);
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.prefill_from),
                .flags = flags,
                .slot = @intCast(slot),
                .count = @intCast(tokens.len),
                .start_pos = @intCast(start_pos),
                .temp = temperature,
                .top_p = top_p,
                .min_p = min_p,
                .seed0 = seed,
                .seed1 = if (partial) 0 else prefix_mod.prefixTag(tokens, start_pos),
            }, std.mem.sliceAsBytes(tokens[start_pos..]));
        }
        return self.execPrefillFrom(slot, tokens, start_pos, match_kind, temperature, top_p, min_p, use_sample, seed, partial);
    }

    // Both ranks call this directly before the HTTP listener exists.
    pub fn validationPrefill(self: *Engine, tokens: []const u32) !u32 {
        return self.execPrefillFrom(0, tokens, 0, .none, 0, 1, 0, false, 42, false);
    }

    fn execPrefillFrom(
        self: *Engine,
        slot: usize,
        tokens: []const u32,
        start_pos: usize,
        match_kind: prefix_mod.MatchKind,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        use_sample: bool,
        seed: u64,
        partial: bool,
    ) !u32 {
        const dim_bytes: usize = self.cfg.dim * 2;
        self.prefill_slot = slot;
        self.is_prefill = true;
        defer self.is_prefill = false;
        var collected: usize = 0;
        errdefer if (self.w1_hessians != 0) {
            self.hessian_failed = true;
        };
        errdefer self.prefix.invalidateSlot(slot);
        if (tokens.len == 0 or start_pos > tokens.len or tokens.len > self.kv_pool.slotCap(slot)) return error.BadPrefix;
        if (start_pos == tokens.len) {
            const sp = &self.prefix.slots[slot];
            if (partial or match_kind != .snap or !self.prefix.exact_prompt or !sp.snap_valid or
                !std.mem.eql(u32, sp.snap_tokens.items, tokens)) return error.BadPrefix;
            const sh = try self.prefix.restorePromptSnap(self, slot, start_pos);
            if (self.mtp_enabled) try self.cuda.dtodAsync(self.mtp.slot_base_h + slot * dim_bytes, sh, dim_bytes, self.stream);
            try self.prefix.setLivePrompt(self.a, slot, tokens);
            return self.finishPrompt(sh, temperature, top_p, min_p, use_sample, seed);
        }
        if (match_kind == .none or start_pos == 0) {
            try self.resetSlot(slot);
            self.prefix.invalidateSlot(slot);
        } else if (match_kind == .snap) {
            const sh = try self.prefix.restorePromptSnap(self, slot, start_pos);
            if (self.mtp_enabled) try self.cuda.dtodAsync(self.mtp.prev_chunk_h, sh, dim_bytes, self.stream);
        } else if (match_kind == .live) {
            if (self.mtp_enabled) try self.cuda.dtodAsync(self.mtp.prev_chunk_h, self.mtp.slot_base_h + slot * dim_bytes, dim_bytes, self.stream);
        }

        const slot_prefix = &self.prefix.slots[slot];
        slot_prefix.discardAfter(start_pos);
        slot_prefix.snap_valid = false;
        const grid = slot_prefix.points.len > 0;
        const mark_ok = grid and !partial and tokens.len >= 4096 and self.gdp_wy and self.tail_guard >= 3 and
            self.cfg.gdp.qk_head_dim == 128 and self.cfg.gdp.v_head_dim == 64 and
            self.cfg.gdp.num_householder == 3 and self.tp.localGdpQkHeads(&self.cfg) == self.tp.localGdpVHeads(&self.cfg) and
            self.tp.localGdpQkHeads(&self.cfg) * 432 <= @max(self.tp.localDenseHidden(&self.cfg), self.tp.localSharedHidden(&self.cfg));
        const fuse_tail = mark_ok and self.tail_guard >= 4 and tokens.len - start_pos >= 128 and
            tokens.len - start_pos <= self.prefill_chunk - start_pos % self.prefill_chunk;
        const tail = if (grid and !partial and !fuse_tail) prefix_mod.beforeThinkEnd(tokens) else 0;
        const backup = if (grid and !partial and self.tail_guard < 3) prefix_mod.tailGuard(tokens.len, start_pos, tail, self.tail_guard) else 0;
        var off: usize = if (match_kind == .none) 0 else start_pos;
        var last_tok: u32 = 0;
        var h_tids: [MAX_PREFILL_CHUNK]i32 = undefined;
        var h_slots: [MAX_PREFILL_CHUNK]i32 = undefined;
        var h_pos: [MAX_PREFILL_CHUNK]i32 = undefined;
        const seq_slot = [_]i32{@intCast(slot)};
        try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&seq_slot), self.stream);

        while (off < tokens.len) {
            const mark = if (off < backup) backup else tail;
            const n = prefix_mod.nextCount(off, tokens.len, self.prefill_chunk, mark, grid);
            self.dsa_start = off;
            const is_last = (off + n == tokens.len);
            for (0..n) |i| {
                const id = tokens[off + i];
                if (@import("images.zig").imageToken(id)) {
                    h_tids[i] = 10;
                    if (self.tp.rank == 0) self.vision_ids = tokens[off..][0..n];
                } else h_tids[i] = @intCast(id);
                h_slots[i] = self.kv_pool.slotArg(@intCast(slot));
                h_pos[i] = @intCast(off + i);
            }
            try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(h_tids[0..n]), self.stream);
            try self.cuda.htodAsync(self.d_slot_ids, std.mem.sliceAsBytes(h_slots[0..n]), self.stream);
            try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(h_pos[0..n]), self.stream);
            self.prefill_skip_dsa_topk = (off + n <= self.cfg.dsa.topk);
            defer self.prefill_skip_dsa_topk = false;
            if (self.w1_hessians != 0 and n >= 8) collected += n;
            const do_prof = self.profile_prefill != 0 and n >= 512;
            const use_ev = do_prof and self.profile_prefill == 2 and self.prof_events.chunk_start != null;
            self.prof = .{ .active = do_prof, .use_events = use_ev };
            defer self.prof.active = false;
            if (use_ev) {
                self.prof_events.reset();
                if (self.sample_routes) @memset(&self.layer_samples, .{});
                _ = self.cuda.cuEventRecord(self.prof_events.chunk_start, self.stream);
            }
            const t_chunk0 = if (do_prof and !use_ev) blk: {
                self.cuda.syncStream(self.stream) catch {};
                break :blk monotonicNs();
            } else 0;
            const relative = if (mark_ok and (is_last or off + n == tail)) prefix_mod.internalAnchor(self.tail_guard, n) else 0;
            const checkpoint = if (relative != 0) slot_prefix.pointFor(off + relative, self.prefill_chunk, off + relative) else null;
            self.mark_base = if (checkpoint) |cp| cp.base else 0;
            self.mark_len = @intCast(relative);
            self.mark_layers = 0;
            defer self.mark_base = 0;
            defer self.vision_ids = &.{};
            try self.recordBatch(1, @intCast(n), false, false, false);
            if (checkpoint) |cp| {
                if (self.mark_layers != self.prefix.n_gdp) return error.BadPrefix;
                const dest = cp.base + self.mark_layers * self.prefix.layerBytes();
                try self.cuda.dtodAsync(dest, self.norm_buf + (relative - 1) * dim_bytes, dim_bytes, self.stream);
                cp.pos = off + relative;
                self.mark_base = 0;
            }

            // Save final base hidden state & prompt snapshot BEFORE MTP warm-up (belt-and-suspenders alongside mtp.attn_norm_buf).
            const last_h = self.norm_buf + (n - 1) * dim_bytes;
            if (is_last) {
                if (self.mtp_enabled) {
                    try self.cuda.dtodAsync(self.mtp.slot_base_h + slot * dim_bytes, last_h, dim_bytes, self.stream);
                }
                if (!partial) {
                    try self.prefix.savePromptSnap(self, slot, tokens, last_h);
                    try self.prefix.setLivePrompt(self.a, slot, tokens);
                }
            }

            if (grid and (!is_last or partial)) {
                if (slot_prefix.pointFor(off + n, self.prefill_chunk, mark)) |point| {
                    try self.prefix.savePoint(self, slot, point, off + n, last_h);
                }
            }
            // Warm MTP KV + indexer K cache: full prompt when MTP DSA indexer is active, else last topk positions.
            if (self.mtp_enabled and self.mtp.w.loaded) {
                const mtp_win_start: usize = if (self.mtp_dsa_indexer_enabled) 0 else if (tokens.len > self.cfg.dsa.topk) tokens.len - self.cfg.dsa.topk else 0;
                if (off + n > mtp_win_start) {
                    const local_start: usize = if (off < mtp_win_start) (mtp_win_start - off) else 0;
                    if (local_start == 0 and off > 0) {
                        const b_tid = [_]i32{h_tids[0]};
                        const b_sl = [_]i32{self.kv_pool.slotArg(@intCast(slot))};
                        const b_pos = [_]i32{@intCast(off - 1)};
                        try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(&b_tid), self.stream);
                        try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(&b_sl), self.stream);
                        try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(&b_pos), self.stream);
                        try self.cuda.dtodAsync(self.mtp.h_cur, self.mtp.prev_chunk_h, dim_bytes, self.stream);
                        try mtp_mod.recordMtpKvOnly(self, self.mtp.h_cur, 1);
                    }
                    if (n > local_start + 1) {
                        const m_cnt = n - 1 - local_start;
                        const t_mtp0 = self.profBegin();
                        try self.cuda.htodAsync(self.mtp.d_mtp_tids, std.mem.sliceAsBytes(h_tids[local_start + 1 .. n]), self.stream);
                        try self.cuda.htodAsync(self.mtp.d_mtp_slots, std.mem.sliceAsBytes(h_slots[local_start .. local_start + m_cnt]), self.stream);
                        try self.cuda.htodAsync(self.mtp.d_mtp_pos, std.mem.sliceAsBytes(h_pos[local_start .. local_start + m_cnt]), self.stream);
                        try self.cuda.dtodAsync(self.mtp.h_cur, self.norm_buf + local_start * dim_bytes, m_cnt * dim_bytes, self.stream);
                        try mtp_mod.recordMtpKvOnly(self, self.mtp.h_cur, @intCast(m_cnt));
                        self.profEnd(&self.prof.mtp_ns, t_mtp0);
                    }
                }
                if (!is_last and off + n >= mtp_win_start) {
                    try self.cuda.dtodAsync(self.mtp.prev_chunk_h, last_h, dim_bytes, self.stream);
                }
            }
            if (self.options.trace != 0 or do_prof or self.options.overlap != 0 or self.options.cache != 0) {
                std.debug.print("[P6 r={d} off={d} B={d}] cache_bytes={d} hits={d} forks={d}\n", .{ self.tp.rank, off, n, self.cache.used, self.cache.hits, self.branch.calls });
            }
            if (do_prof) {
                if (use_ev) _ = self.cuda.cuEventRecord(self.prof_events.chunk_end, self.stream);
                self.cuda.syncStream(self.stream) catch {};
                var tot_ms: f64 = 0.0;
                if (use_ev) {
                    var total_f32: f32 = 0.0;
                    _ = self.cuda.cuEventElapsedTime(&total_f32, self.prof_events.chunk_start, self.prof_events.chunk_end);
                    tot_ms = @floatCast(total_f32);
                    for (0..self.prof_events.count) |si| {
                        const acc_ptr = self.prof_events.accs[si] orelse continue;
                        var span_ms: f32 = 0.0;
                        if (self.cuda.cuEventElapsedTime(&span_ms, self.prof_events.starts[si], self.prof_events.ends[si]) == 0 and span_ms > 0.0) {
                            const ns: u64 = @intFromFloat(@as(f64, @floatCast(span_ms)) * 1e6);
                            acc_ptr.* += ns;
                            if (self.sample_routes) {
                                if (acc_ptr == &self.prof.moe_join_ns) self.layer_samples[self.prof_events.layers[si]].join_ns += ns;
                                if (acc_ptr == &self.prof.nccl_ar1_ns) self.layer_samples[self.prof_events.layers[si]].ar1_ns += ns;
                                if (acc_ptr == &self.prof.nccl_ar2_ns) self.layer_samples[self.prof_events.layers[si]].ar2_ns += ns;
                            }
                        }
                    }
                } else {
                    tot_ms = @as(f64, @floatFromInt(monotonicNs() -| t_chunk0)) / 1e6;
                }
                if (self.sample_routes and use_ev) {
                    if (self.prof_events.dropped != 0) return error.ProfileOverflow;
                    for (&self.layer_samples, 0..) |*m, li| {
                        if (m.route_ns == 0) continue;
                        const r = m.routed;
                        std.debug.print("[MOE_NS rank={d} layer={d} off={d} B={d}] route={d} gate_down={d} prep_rot={d} w1={d} w2_reduce={d} join={d} ar1={d} ar2={d}\n", .{
                            self.tp.rank,  li,          off,         n,         m.route_ns, r.bf16_gemm_ns + r.exl3_b1_ns + r.exl3_leg_ns + r.mxfp8_ns,
                            r.moe_prep_ns, r.moe_w1_ns, r.moe_w2_ns, m.join_ns, m.ar1_ns,   m.ar2_ns,
                        });
                    }
                }
                const p = self.prof;
                const sum_ms = @as(f64, @floatFromInt(p.exl3_b1_ns + p.exl3_leg_ns + p.mxfp8_ns + p.bf16_gemm_ns + p.gdp_core_ns + p.dsa_idx_ns + p.mqa_attn_ns + p.moe_prep_ns + p.moe_w1_ns + p.moe_w2_ns + p.moe_join_ns + p.nccl_ar1_ns + p.nccl_ar2_ns + p.mtp_ns)) / 1e6;
                std.debug.print(
                    "[{s} r={d} off={d} B={d} spans={d} drop={d}] total={d:.1}ms | exl3_b1={d:.1} exl3_leg={d:.1} mxfp8={d:.1} bf16={d:.1} gdp={d:.1} dsa={d:.1} mqa={d:.1} moe_prep={d:.1} w1={d:.1} w2={d:.1} join={d:.1} ar1={d:.1} ar2={d:.1} mtp={d:.1} other={d:.1}\n",
                    .{
                        if (use_ev) "PREFILL_PROF_EV" else "PREFILL_PROF",
                        self.tp.rank,
                        off,
                        n,
                        self.prof_events.count,
                        self.prof_events.dropped,
                        tot_ms,
                        @as(f64, @floatFromInt(p.exl3_b1_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.exl3_leg_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.mxfp8_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.bf16_gemm_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.gdp_core_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.dsa_idx_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.mqa_attn_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.moe_prep_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.moe_w1_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.moe_w2_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.moe_join_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.nccl_ar1_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.nccl_ar2_ns)) / 1e6,
                        @as(f64, @floatFromInt(p.mtp_ns)) / 1e6,
                        tot_ms - sum_ms,
                    },
                );
            }

            if (is_last) {
                if (partial) {
                    try self.cuda.syncStream(self.stream);
                    try self.comm.checkRoceHealth();
                    try self.comm.confirmRoce();
                } else {
                    last_tok = try self.finishPrompt(last_h, temperature, top_p, min_p, use_sample, seed);
                    if (tokens.len >= 64 or self.prefix.exact_prompt) self.prefix.slots[slot].snap_valid = true;
                }
            }
            off += n;
        }
        self.w1_hessian_tokens += collected;
        return last_tok;
    }

    fn finishPrompt(self: *Engine, last_h: CUdeviceptr, temperature: f32, top_p: f32, min_p: f32, use_sample: bool, seed: u64) !u32 {
        if (!use_sample) {
            try mtp_mod.launchFusedLmHeadArgmax(self, last_h, self.argmax_buf, 1);
        } else {
            try types.launchLmHeadFullLogits(self, last_h, self.logits_buf, 1);
            const t_a = [_]f32{temperature};
            const tp_a = [_]f32{top_p};
            const mp_a = [_]f32{min_p};
            const sd_a = [_]u64{seed};
            try types.launchSampleTopp(self, self.logits_buf, &t_a, &tp_a, &mp_a, &sd_a, self.argmax_buf, 1);
        }
        var next_id: i32 = 0;
        try self.cuda.dtohAsync(std.mem.asBytes(&next_id), self.argmax_buf, self.stream);
        try self.cuda.syncStream(self.stream);
        try self.comm.checkRoceHealth();
        try self.comm.confirmRoce();
        return @intCast(next_id);
    }

    pub fn forwardMtpBatch(
        self: *Engine,
        slots: []const i32,
        cur_tokens: []const i32,
        positions: []const i32,
        out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
        out_counts: *[MAX_VERIFY_SEQS]usize,
    ) !void {
        return self.forwardMtpBatchDepth(slots, cur_tokens, positions, MTP_DEPTH, out_tokens, out_counts);
    }

    pub fn forwardMtpBatchDepth(
        self: *Engine,
        slots: []const i32,
        cur_tokens: []const i32,
        positions: []const i32,
        depth: usize,
        out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
        out_counts: *[MAX_VERIFY_SEQS]usize,
    ) !void {
        const vk = depth + 1;
        if (slots.len == 0 or slots.len > MAX_VERIFY_SEQS or depth == 0 or depth > MTP_DEPTH or slots.len * vk > tp_plan.max_verify_rows) return error.VerifyBatchTooLarge;
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            var payload: [MAX_VERIFY_SEQS * 3]i32 = undefined;
            const S = slots.len;
            @memcpy(payload[0..S], slots);
            @memcpy(payload[S .. 2 * S], cur_tokens);
            @memcpy(payload[2 * S .. 3 * S], positions);
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.mtp_batch_greedy),
                .flags = @intCast(depth),
                .count = @intCast(S),
            }, std.mem.sliceAsBytes(payload[0 .. 3 * S]));
        }
        try self.execMtpBatchDepth(slots, cur_tokens, positions, depth, out_tokens, out_counts);
    }

    fn execMtpBatchDepth(
        self: *Engine,
        slots: []const i32,
        cur_tokens: []const i32,
        positions: []const i32,
        depth: usize,
        out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
        out_counts: *[MAX_VERIFY_SEQS]usize,
    ) !void {
        try mtp_mod.forwardMtpBatchDepth(self, slots, cur_tokens, positions, depth, out_tokens, out_counts);
        for (0..slots.len) |i| {
            const sl: usize = @intCast(slots[i]);
            self.prefix.appendLiveToken(self.a, sl, @intCast(cur_tokens[i]));
            for (0..out_counts[i] - 1) |k| {
                self.prefix.appendLiveToken(self.a, sl, out_tokens[i][k]);
            }
        }
    }

    pub fn supportsAdaptiveMtp(self: *const Engine) bool {
        return self.mtp_enabled and self.mtp.w.loaded and self.comm.roce != null and self.draft_lm_rows > 0;
    }

    pub fn forwardMtpAdaptive(
        self: *Engine,
        slot: i32,
        cur_token: i32,
        pos: i32,
        max_drafts_cap: usize,
        conf_override: ?f32,
        out_tokens: *[NGRAM_VERIFY_K]u32,
        out_count: *usize,
        out_drafted: *usize,
    ) !void {
        const thresh: f32 = conf_override orelse mtp_mod.readAdaptiveConfThresh();
        const cal: f32 = mtp_mod.readAdaptiveConfCal();
        const tree2_p2: f32 = mtp_mod.readTree2P2Thresh();
        const tree2_max_p1: f32 = mtp_mod.readTree2MaxP1();
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.mtp_adaptive),
                .flags = @intCast(@min(max_drafts_cap, NGRAM_MAX_DRAFT)),
                .slot = slot,
                .count = @intCast(cur_token),
                .start_pos = @intCast(pos),
                .temp = thresh,
                .top_p = cal,
                .min_p = tree2_p2,
                .seed0 = @as(u64, @as(u32, @bitCast(tree2_max_p1))),
            }, &.{});
        }
        try self.execMtpAdaptive(slot, cur_token, pos, max_drafts_cap, thresh, cal, tree2_p2, tree2_max_p1, out_tokens, out_count, out_drafted);
    }

    fn execMtpAdaptive(
        self: *Engine,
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
        try mtp_mod.forwardMtpAdaptive(self, slot, cur_token, pos, max_drafts_cap, thresh, cal, tree2_p2, tree2_max_p1, out_tokens, out_count, out_drafted);
        const sl: usize = @intCast(slot);
        self.prefix.appendLiveToken(self.a, sl, @intCast(cur_token));
        for (0..out_count.* - 1) |k| {
            self.prefix.appendLiveToken(self.a, sl, out_tokens[k]);
        }
    }

    pub fn forwardNgramVerify(
        self: *Engine,
        slot: i32,
        cur_token: i32,
        draft_tokens: []const i32,
        pos: i32,
        out_tokens: *[NGRAM_VERIFY_K]u32,
        out_count: *usize,
    ) !void {
        if (draft_tokens.len < 2 or draft_tokens.len > NGRAM_MAX_DRAFT) return error.InvalidDraft;
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.ngram_verify),
                .flags = @intCast(draft_tokens.len + 1),
                .slot = slot,
                .count = @intCast(cur_token),
                .start_pos = @intCast(pos),
            }, std.mem.sliceAsBytes(draft_tokens));
        }
        try self.execNgramVerify(slot, cur_token, draft_tokens, pos, out_tokens, out_count);
    }

    fn execNgramVerify(
        self: *Engine,
        slot: i32,
        cur_token: i32,
        draft_tokens: []const i32,
        pos: i32,
        out_tokens: *[NGRAM_VERIFY_K]u32,
        out_count: *usize,
    ) !void {
        try mtp_mod.forwardNgramVerify(self, slot, cur_token, draft_tokens, pos, out_tokens, out_count);
        const sl: usize = @intCast(slot);
        self.prefix.appendLiveToken(self.a, sl, @intCast(cur_token));
        for (0..out_count.* - 1) |k| {
            self.prefix.appendLiveToken(self.a, sl, out_tokens[k]);
        }
    }

    fn deriveVerifySeeds(base_seed: u64) [VERIFY_K]u64 {
        var seeds: [VERIFY_K]u64 = undefined;
        for (0..VERIFY_K) |i| {
            seeds[i] = base_seed ^ (@as(u64, i) *% 0x9E3779B97F4A7C15);
        }
        return seeds;
    }

    pub fn forwardMtpSampled(
        self: *Engine,
        slot: i32,
        cur_token: i32,
        pos: i32,
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: *std.Random.DefaultPrng,
        depth: usize,
        out_tokens: *[VERIFY_K]u32,
        out_count: *usize,
    ) !void {
        const eff_depth: usize = if (depth == 0 or depth > MTP_DEPTH) MTP_DEPTH else depth;
        const base_seed = rng.random().int(u64);
        const seeds = deriveVerifySeeds(base_seed);
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.mtp_sampled),
                .flags = @intCast(eff_depth),
                .slot = slot,
                .count = @intCast(cur_token),
                .start_pos = @intCast(pos),
                .temp = temp,
                .top_p = top_p,
                .min_p = min_p,
                .seed0 = base_seed,
            }, &.{});
        }
        try self.execMtpSampled(slot, cur_token, pos, temp, top_p, min_p, seeds, eff_depth, out_tokens, out_count);
    }

    fn execMtpSampled(
        self: *Engine,
        slot: i32,
        cur_token: i32,
        pos: i32,
        temp: f32,
        top_p: f32,
        min_p: f32,
        seeds: [VERIFY_K]u64,
        depth: usize,
        out_tokens: *[VERIFY_K]u32,
        out_count: *usize,
    ) !void {
        try mtp_mod.forwardMtpSampledWithSeeds(self, slot, cur_token, pos, temp, top_p, min_p, seeds, depth, out_tokens, out_count);
        const sl: usize = @intCast(slot);
        self.prefix.appendLiveToken(self.a, sl, @intCast(cur_token));
        for (0..out_count.* - 1) |k| {
            self.prefix.appendLiveToken(self.a, sl, out_tokens[k]);
        }
    }

    pub fn sharedDepth(self: *const Engine, seqs: usize) usize {
        if (!self.mtp_enabled or !self.mtp.w.loaded) return 0;
        return mtp_mod.sharedDepth(seqs, self.shared_mtp_cap);
    }

    pub fn forwardSharedMtp(
        self: *Engine,
        slots: []const i32,
        tokens: []const i32,
        positions: []const i32,
        temps: []const f32,
        top_ps: []const f32,
        min_ps: []const f32,
        rngs: []*std.Random.DefaultPrng,
        depth: usize,
        out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32,
        out_counts: *[MAX_VERIFY_SEQS]usize,
    ) !void {
        const n = slots.len;
        if (depth == 0 or depth > self.sharedDepth(n)) return error.VerifyBatchTooLarge;
        var wire: mtp_mod.SharedWire = std.mem.zeroes(mtp_mod.SharedWire);
        @memcpy(wire.slots[0..n], slots);
        @memcpy(wire.tokens[0..n], tokens);
        @memcpy(wire.positions[0..n], positions);
        @memcpy(wire.temps[0..n], temps);
        @memcpy(wire.top_ps[0..n], top_ps);
        @memcpy(wire.min_ps[0..n], min_ps);
        for (0..n) |i| {
            if (temps[i] > 0) wire.seeds[i] = rngs[i].random().int(u64);
        }
        const greedy = try mtp_mod.validateShared(&wire, n, depth, self.shared_mtp_cap, self.num_slots, self.max_seq, self.cfg.vocab_size);
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.mtp_shared),
                .flags = @intCast(depth),
                .count = @intCast(n),
            }, std.mem.asBytes(&wire));
        }
        try self.execSharedMtp(&wire, n, depth, greedy, out_tokens, out_counts);
    }

    fn execSharedMtp(self: *Engine, wire: *const mtp_mod.SharedWire, n: usize, depth: usize, greedy: bool, out_tokens: *[MAX_VERIFY_SEQS][VERIFY_K]u32, out_counts: *[MAX_VERIFY_SEQS]usize) !void {
        try mtp_mod.forwardSharedMtp(self, wire, n, depth, greedy, out_tokens, out_counts);
        for (0..n) |i| {
            const sl: usize = @intCast(wire.slots[i]);
            self.prefix.appendLiveToken(self.a, sl, @intCast(wire.tokens[i]));
            for (out_tokens[i][0 .. out_counts[i] - 1]) |token| self.prefix.appendLiveToken(self.a, sl, token);
        }
    }

    const B2SampledWire = extern struct {
        slots: [2]i32,
        cur_tokens: [2]i32,
        positions: [2]i32,
        temps: [2]f32,
        top_ps: [2]f32,
        min_ps: [2]f32,
        base_seeds: [2]u64,
    };

    fn deriveB2VerifySeeds(base_seeds: [2]u64) [2][4]u64 {
        var seeds: [2][4]u64 = undefined;
        for (0..2) |s| {
            for (0..4) |i| {
                seeds[s][i] = base_seeds[s] ^ (@as(u64, i) *% 0x9E3779B97F4A7C15);
            }
        }
        return seeds;
    }

    pub fn forwardMtpSampledB2(
        self: *Engine,
        slots: [2]i32,
        cur_tokens: [2]i32,
        positions: [2]i32,
        temps: [2]f32,
        top_ps: [2]f32,
        min_ps: [2]f32,
        rngs: [2]*std.Random.DefaultPrng,
        out_tokens: *[2][VERIFY_K]u32,
        out_counts: *[2]usize,
    ) !void {
        const base_seeds = [2]u64{ rngs[0].random().int(u64), rngs[1].random().int(u64) };
        const seeds = deriveB2VerifySeeds(base_seeds);
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            const wire = B2SampledWire{
                .slots = slots,
                .cur_tokens = cur_tokens,
                .positions = positions,
                .temps = temps,
                .top_ps = top_ps,
                .min_ps = min_ps,
                .base_seeds = base_seeds,
            };
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.mtp_batch_sampled),
                .flags = 3,
                .count = 2,
            }, std.mem.asBytes(&wire));
        }
        try self.execMtpSampledB2(slots, cur_tokens, positions, temps, top_ps, min_ps, seeds, out_tokens, out_counts);
    }

    fn execMtpSampledB2(
        self: *Engine,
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
        try mtp_mod.forwardMtpSampledB2WithSeeds(self, slots, cur_tokens, positions, temps, top_ps, min_ps, seeds, out_tokens, out_counts);
        for (0..2) |s| {
            const sl: usize = @intCast(slots[s]);
            self.prefix.appendLiveToken(self.a, sl, @intCast(cur_tokens[s]));
            for (0..out_counts[s] - 1) |k| {
                self.prefix.appendLiveToken(self.a, sl, out_tokens[s][k]);
            }
        }
    }

    pub fn forwardDecodeBatch(
        self: *Engine,
        slots: []const i32,
        token_ids: []const i32,
        positions: []const i32,
        temps: []const f32,
        top_ps: []const f32,
        min_ps: []const f32,
        rngs: []*std.Random.DefaultPrng,
        out_tokens: []u32,
    ) !void {
        const B = slots.len;
        if (B == 0) return;
        if (B > self.num_slots or B > MAX_DECODE_SLOTS) return error.InvalidBatch;
        var any_sampled = false;
        for (temps) |t| if (t > 0.0) {
            any_sampled = true;
            break;
        };
        var seeds: [MAX_DECODE_SLOTS]u64 = @splat(0);
        if (any_sampled) {
            for (0..B) |i| seeds[i] = rngs[i].random().int(u64);
        }
        if (self.tp.isDistributed() and self.tp.rank == 0) {
            const DecodeWire = extern struct {
                slots: [MAX_DECODE_SLOTS]i32,
                token_ids: [MAX_DECODE_SLOTS]i32,
                positions: [MAX_DECODE_SLOTS]i32,
                temps: [MAX_DECODE_SLOTS]f32,
                top_ps: [MAX_DECODE_SLOTS]f32,
                min_ps: [MAX_DECODE_SLOTS]f32,
                seeds: [MAX_DECODE_SLOTS]u64,
            };
            var wire: DecodeWire = std.mem.zeroes(DecodeWire);
            @memcpy(wire.slots[0..B], slots);
            @memcpy(wire.token_ids[0..B], token_ids);
            @memcpy(wire.positions[0..B], positions);
            @memcpy(wire.temps[0..B], temps);
            @memcpy(wire.top_ps[0..B], top_ps);
            @memcpy(wire.min_ps[0..B], min_ps);
            @memcpy(wire.seeds[0..B], seeds[0..B]);
            try self.comm.sendCtrl(.{
                .op = @backingInt(tp_comm.CtrlOp.decode_batch),
                .flags = if (any_sampled) 1 else 0,
                .count = @intCast(B),
            }, std.mem.asBytes(&wire));
        }
        try self.execDecodeBatch(slots, token_ids, positions, temps, top_ps, min_ps, seeds[0..B], any_sampled, out_tokens);
    }

    pub fn useShortDecodeGraph(short_decode: bool, short_decode_b2: bool, positions: []const i32, topk: u32) bool {
        if (!short_decode or positions.len == 0) return false;
        if (positions.len > 1 and !short_decode_b2) return false;
        const limit: i32 = @intCast(topk);
        for (positions) |p| {
            if (p >= limit) return false;
        }
        return true;
    }

    fn execDecodeBatch(
        self: *Engine,
        slots: []const i32,
        token_ids: []const i32,
        positions: []const i32,
        temps: []const f32,
        top_ps: []const f32,
        min_ps: []const f32,
        seeds: []const u64,
        any_sampled: bool,
        out_tokens: []u32,
    ) !void {
        const B = slots.len;
        if (B == 0) return;
        try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(slots), self.stream);
        try self.uploadSlotIds(slots);
        try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(token_ids), self.stream);
        try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(positions), self.stream);
        const short_graph = if (useShortDecodeGraph(self.short_decode, self.short_decode_b2, positions[0..B], self.cfg.dsa.topk))
            self.decode_short[B - 1][@intFromBool(any_sampled)]
        else
            null;
        const target_graph = short_graph orelse if (any_sampled) self.decode_graphs[B - 1] else self.decode_greedy_graphs[B - 1];
        if (target_graph) |g| {
            try cuda_api.check(self.cuda.cuGraphLaunch(g, self.stream));
        } else {
            try self.recordBatch(@intCast(B), 1, false, true, !any_sampled);
        }

        // A later turn can resume MTP on any of these slots. Consume the old
        // base hidden state before replacing it with this step's readout.
        if (self.mtp_enabled and self.mtp.w.loaded) {
            try mtp_mod.catchUpDecode(self, slots, token_ids, positions);
        }
        const dim_bytes: usize = self.cfg.dim * 2;
        for (0..B) |i| {
            const sl: usize = @intCast(slots[i]);
            if (self.mtp_enabled) {
                try self.cuda.dtodAsync(self.mtp.slot_base_h + sl * dim_bytes, self.norm_buf + i * dim_bytes, dim_bytes, self.stream);
            }
            self.prefix.appendLiveToken(self.a, sl, @intCast(token_ids[i]));
        }

        if (any_sampled) {
            try types.launchSampleTopp(self, self.logits_buf, temps, top_ps, min_ps, seeds[0..B], self.argmax_buf, @intCast(B));
        }
        var h_out: [MAX_DECODE_SLOTS]i32 = undefined;
        try self.cuda.dtohAsync(std.mem.sliceAsBytes(h_out[0..B]), self.argmax_buf, self.stream);
        try self.cuda.syncStream(self.stream);
        try self.comm.checkRoceHealth();
        try self.comm.confirmRoce();
        for (0..B) |i| out_tokens[i] = @intCast(h_out[i]);
    }

    /// Wake blocked peer reads before tearing down graphs or transport resources.
    pub fn abortTpSession(self: *Engine, reason: anyerror) void {
        self.comm.abortSession();
        self.hessian_failed = true;
        for (0..self.prefix.slots.len) |i| self.prefix.invalidateSlot(i);
        std.debug.print("TP_SESSION_ABORT rank={d} error={s}\n", .{ self.tp.rank, @errorName(reason) });
    }

    pub fn runTpWorkerLoop(self: *Engine) !void {
        self.workerLoop() catch |err| {
            self.abortTpSession(err);
            return err;
        };
    }

    fn workerLoop(self: *Engine) !void {
        var prompts: [MAX_DECODE_SLOTS]prefix_mod.PromptReceiver = @splat(.{});
        defer for (&prompts) |*buf| buf.tokens.deinit(self.a);
        while (true) {
            const hdr = try self.comm.recvCtrlHeader();
            if (hdr.op > @backingInt(tp_comm.CtrlOp.drain)) return error.InvalidControlOp;
            const op: tp_comm.CtrlOp = @fromBackingInt(@intCast(hdr.op));
            switch (op) {
                .shutdown => return,
                .reset_slot => try self.resetSlot(@intCast(hdr.slot)),
                .prefill_from => {
                    const partial = (hdr.flags & 0x40) != 0;
                    if (hdr.slot < 0 or hdr.slot >= self.num_slots or hdr.count > self.max_seq or
                        (hdr.flags & 0x3c) != 0 or (hdr.flags & 3) == 3) return error.BadPrefix;
                    const slot: usize = @intCast(hdr.slot);
                    const mk: prefix_mod.MatchKind = @fromBackingInt(@intCast(hdr.flags & 0x03));
                    const use_sample = (hdr.flags & 0x80) != 0;
                    if (partial and (use_sample or hdr.start_pos == hdr.count)) return error.BadPrefix;
                    const buf = &prompts[slot];
                    const suffix = try buf.prepare(self.a, &self.prefix.slots[slot], mk, hdr.start_pos, hdr.count);
                    try self.comm.recvCtrlPayload(std.mem.sliceAsBytes(suffix));
                    if (!partial) try buf.check(hdr.start_pos, hdr.seed1);
                    _ = try self.execPrefillFrom(
                        slot,
                        buf.tokens.items,
                        hdr.start_pos,
                        mk,
                        hdr.temp,
                        hdr.top_p,
                        hdr.min_p,
                        use_sample,
                        hdr.seed0,
                        partial,
                    );
                    if (!partial) buf.tokens.clearRetainingCapacity();
                },
                .decode_batch => {
                    const DecodeWire = extern struct {
                        slots: [MAX_DECODE_SLOTS]i32,
                        token_ids: [MAX_DECODE_SLOTS]i32,
                        positions: [MAX_DECODE_SLOTS]i32,
                        temps: [MAX_DECODE_SLOTS]f32,
                        top_ps: [MAX_DECODE_SLOTS]f32,
                        min_ps: [MAX_DECODE_SLOTS]f32,
                        seeds: [MAX_DECODE_SLOTS]u64,
                    };
                    var wire: DecodeWire = undefined;
                    try self.comm.recvCtrlPayload(std.mem.asBytes(&wire));
                    const B: usize = hdr.count;
                    if (B == 0 or B > self.num_slots) return error.InvalidBatch;
                    var out_toks: [MAX_DECODE_SLOTS]u32 = undefined;
                    try self.execDecodeBatch(
                        wire.slots[0..B],
                        wire.token_ids[0..B],
                        wire.positions[0..B],
                        wire.temps[0..B],
                        wire.top_ps[0..B],
                        wire.min_ps[0..B],
                        wire.seeds[0..B],
                        hdr.flags != 0,
                        out_toks[0..B],
                    );
                },
                .mtp_batch_greedy => {
                    const S: usize = hdr.count;
                    const depth: usize = if (hdr.flags == 0) MTP_DEPTH else hdr.flags;
                    const vk: usize = depth + 1;
                    if (S == 0 or S > MAX_VERIFY_SEQS or depth == 0 or depth > MTP_DEPTH or S * vk > tp_plan.max_verify_rows) return error.VerifyBatchTooLarge;
                    var payload: [MAX_VERIFY_SEQS * 3]i32 = undefined;
                    try self.comm.recvCtrlPayload(std.mem.sliceAsBytes(payload[0 .. 3 * S]));
                    var out_toks: [MAX_VERIFY_SEQS][VERIFY_K]u32 = undefined;
                    var out_cnts: [MAX_VERIFY_SEQS]usize = undefined;
                    try self.execMtpBatchDepth(
                        payload[0..S],
                        payload[S .. 2 * S],
                        payload[2 * S .. 3 * S],
                        depth,
                        &out_toks,
                        &out_cnts,
                    );
                },
                .mtp_sampled => {
                    var out_toks: [VERIFY_K]u32 = undefined;
                    var out_cnt: usize = 0;
                    const seeds = deriveVerifySeeds(hdr.seed0);
                    const depth: usize = if (hdr.flags == 0 or hdr.flags > MTP_DEPTH) MTP_DEPTH else hdr.flags;
                    try self.execMtpSampled(
                        hdr.slot,
                        @intCast(hdr.count),
                        @intCast(hdr.start_pos),
                        hdr.temp,
                        hdr.top_p,
                        hdr.min_p,
                        seeds,
                        depth,
                        &out_toks,
                        &out_cnt,
                    );
                },
                .ngram_verify => {
                    var draft_toks: [NGRAM_MAX_DRAFT]i32 = undefined;
                    if (hdr.flags < 3 or hdr.flags > NGRAM_VERIFY_K) return error.InvalidDraft;
                    const draft = draft_toks[0 .. hdr.flags - 1];
                    try self.comm.recvCtrlPayload(std.mem.sliceAsBytes(draft));
                    var out_toks: [NGRAM_VERIFY_K]u32 = undefined;
                    var out_cnt: usize = 0;
                    try self.execNgramVerify(
                        hdr.slot,
                        @intCast(hdr.count),
                        draft,
                        @intCast(hdr.start_pos),
                        &out_toks,
                        &out_cnt,
                    );
                },
                .prefix_copy => {
                    try @import("sibling.zig").apply(self, hdr);
                    prompts[@intCast(hdr.slot)].tokens.clearRetainingCapacity();
                },
                .kv_rebalance => {
                    var wire: kv_pool_mod.RebalanceWire = undefined;
                    try self.comm.recvCtrlPayload(std.mem.asBytes(&wire));
                    try self.kv_pool.applyGpu(self, wire);
                    for (0..self.num_slots) |s| {
                        if (wire.keep[s] == 0) prompts[s].tokens.clearRetainingCapacity();
                    }
                },
                .idle_swap => {
                    try self.retired.apply(self, hdr);
                    if (hdr.start_pos != 0) prompts[@intCast(hdr.slot)].tokens.clearRetainingCapacity();
                },
                .drain => {
                    _ = try self.retired.drain(self);
                },
                .checkpoint => {
                    _ = try self.retired.checkpoint(self, hdr);
                },
                .nvme_load => {
                    const restored = try self.retired.applyNvmeLoad(self, hdr);
                    if (restored != 0) prompts[@intCast(hdr.slot)].tokens.clearRetainingCapacity();
                },
                .copy_batch => {
                    var batch: copy.Batch = undefined;
                    try self.comm.recvCtrlPayload(std.mem.asBytes(&batch));
                    _ = try self.execCopy(&batch, hdr.count, hdr.flags);
                },
                .mtp_shared => {
                    const n: usize = hdr.count;
                    const depth: usize = hdr.flags;
                    if (depth == 0 or depth > self.sharedDepth(n)) return error.VerifyBatchTooLarge;
                    var wire: mtp_mod.SharedWire = undefined;
                    try self.comm.recvCtrlPayload(std.mem.asBytes(&wire));
                    const greedy = try mtp_mod.validateShared(&wire, n, depth, self.shared_mtp_cap, self.num_slots, self.max_seq, self.cfg.vocab_size);
                    var out_tokens: [MAX_VERIFY_SEQS][VERIFY_K]u32 = undefined;
                    var out_counts: [MAX_VERIFY_SEQS]usize = undefined;
                    try self.execSharedMtp(&wire, n, depth, greedy, &out_tokens, &out_counts);
                },
                .mtp_adaptive => {
                    var out_toks: [NGRAM_VERIFY_K]u32 = undefined;
                    var out_cnt: usize = 0;
                    var out_dr: usize = 0;
                    const t2_max_p1: f32 = @bitCast(@as(u32, @truncate(hdr.seed0)));
                    try self.execMtpAdaptive(
                        hdr.slot,
                        @intCast(hdr.count),
                        @intCast(hdr.start_pos),
                        @intCast(hdr.flags),
                        hdr.temp,
                        hdr.top_p,
                        hdr.min_p,
                        t2_max_p1,
                        &out_toks,
                        &out_cnt,
                        &out_dr,
                    );
                },
                .mtp_batch_sampled => {
                    var wire: B2SampledWire = undefined;
                    try self.comm.recvCtrlPayload(std.mem.asBytes(&wire));
                    const seeds = deriveB2VerifySeeds(wire.base_seeds);
                    var out_toks: [2][VERIFY_K]u32 = undefined;
                    var out_cnts: [2]usize = undefined;
                    try self.execMtpSampledB2(
                        wire.slots,
                        wire.cur_tokens,
                        wire.positions,
                        wire.temps,
                        wire.top_ps,
                        wire.min_ps,
                        seeds,
                        &out_toks,
                        &out_cnts,
                    );
                },
            }
        }
    }

    pub fn forwardToken(self: *Engine, token_id: u32, pos: u32, compute_logits: bool) !u32 {
        const sl = [_]i32{0};
        const tid = [_]i32{@intCast(token_id)};
        const p = [_]i32{@intCast(pos)};
        const t = [_]f32{0.0};
        const tp = [_]f32{1.0};
        const mp = [_]f32{0.0};
        var dummy_rng = std.Random.DefaultPrng.init(1);
        var rngs = [_]*std.Random.DefaultPrng{&dummy_rng};
        var out = [_]u32{0};
        if (!compute_logits) {
            if (self.tp.isDistributed()) return error.UnsupportedInTp2;
            try self.cuda.htodAsync(self.d_seq_slots, std.mem.sliceAsBytes(&sl), self.stream);
            try self.uploadSlotIds(&sl);
            try self.cuda.htodAsync(self.d_token_ids, std.mem.sliceAsBytes(&tid), self.stream);
            try self.cuda.htodAsync(self.d_positions, std.mem.sliceAsBytes(&p), self.stream);
            try self.recordBatch(1, 1, false, false, false);
            return 0;
        }
        try self.forwardDecodeBatch(&sl, &tid, &p, &t, &tp, &mp, &rngs, &out);
        return out[0];
    }
};

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    return std.mem.span(raw);
}

fn envChoice(name: [*:0]const u8, fallback: u8) !u8 {
    const raw = envSlice(name) orelse return fallback;
    return try std.fmt.parseInt(u8, raw, 10);
}

fn parseExl3PrefillMode(raw_opt: ?[]const u8) !u8 {
    const raw = raw_opt orelse return 0;
    const v = try std.fmt.parseInt(u8, raw, 10);
    if (v > 2) return error.BadExperimentFlag;
    return v;
}

fn parseExl3PrefillMinB(raw_opt: ?[]const u8) !i32 {
    const raw = raw_opt orelse return 64;
    const v = try std.fmt.parseInt(i32, raw, 10);
    if (v < 16 or v > @as(i32, @intCast(MAX_PREFILL_CHUNK))) return error.BadExperimentFlag;
    return v;
}

fn parseMoePrefillTile(raw_opt: ?[]const u8) !u8 {
    const raw = raw_opt orelse return 0;
    const v = try std.fmt.parseInt(u8, raw, 10);
    if (v != 0 and v != 32 and v != 64) return error.BadExperimentFlag;
    return v;
}

fn prefillChunk() !usize {
    const raw = std.c.getenv("TF_M5_PREFILL_CHUNK") orelse return 4096;
    return parsePrefillChunk(std.mem.span(raw));
}

fn parsePrefillChunk(raw: []const u8) !usize {
    const n = try std.fmt.parseInt(usize, raw, 10);
    if (n == 0 or n > MAX_PREFILL_CHUNK) return error.BadPrefillChunk;
    return n;
}

test "interleave step is bounded by the device scratch capacity" {
    try std.testing.expectError(error.BadPrefillChunk, parsePrefillChunk("0"));
    try std.testing.expectError(error.BadPrefillChunk, parsePrefillChunk("12289"));
    try std.testing.expectEqual(512, try parsePrefillChunk("512"));
    try std.testing.expectEqual(1024, try parsePrefillChunk("1024"));
    try std.testing.expectEqual(MAX_PREFILL_CHUNK, try parsePrefillChunk("12288"));
}

test "prefill B1 and B2-b option parsers and scratch tile bounds" {
    try std.testing.expectEqual(@as(u8, 0), try parseExl3PrefillMode(null));
    try std.testing.expectEqual(@as(u8, 1), try parseExl3PrefillMode("1"));
    try std.testing.expectEqual(@as(u8, 2), try parseExl3PrefillMode("2"));
    try std.testing.expectError(error.BadExperimentFlag, parseExl3PrefillMode("3"));

    try std.testing.expectEqual(@as(i32, 64), try parseExl3PrefillMinB(null));
    try std.testing.expectEqual(@as(i32, 16), try parseExl3PrefillMinB("16"));
    try std.testing.expectEqual(@as(i32, 4096), try parseExl3PrefillMinB("4096"));
    try std.testing.expectError(error.BadExperimentFlag, parseExl3PrefillMinB("15"));
    try std.testing.expectError(error.BadExperimentFlag, parseExl3PrefillMinB("12289"));

    try std.testing.expectEqual(@as(u8, 0), try parseMoePrefillTile(null));
    try std.testing.expectEqual(@as(u8, 32), try parseMoePrefillTile("32"));
    try std.testing.expectEqual(@as(u8, 64), try parseMoePrefillTile("64"));
    try std.testing.expectError(error.BadExperimentFlag, parseMoePrefillTile("16"));

    // Verify dynamic N_tile stays <= 96 MiB and multiple of 128 for every Mistral 5 trunk shape.
    const shapes = [_][2]i32{
        .{ 11264, 5632 }, // dense_ffn w1
        .{ 5632, 11264 }, // dense_ffn w2
        .{ 8192, 5632 }, // shared/mqa q
        .{ 4096, 5632 }, // gdp q/k/v
        .{ 5632, 4096 }, // mqa wo
        .{ 1536, 5632 }, // moe down_proj
        .{ 5632, 1536 }, // moe up_proj
        .{ 5632, 1280 }, // gdp wo
    };
    for (shapes) |sh| {
        const N = sh[0];
        const K = sh[1];
        for ([_]bool{ true, false }) |is_fp8| {
            const nt = types.exl3PrefillTileN(N, K, is_fp8);
            try std.testing.expect(nt >= 128 and nt <= N);
            try std.testing.expectEqual(@as(i32, 0), @rem(nt, 128));
            const elem_b: usize = if (is_fp8) 1 else 2;
            try std.testing.expect(@as(usize, @intCast(nt)) * @as(usize, @intCast(K)) * elem_b <= cublas_mod.DEQUANT_BYTES);
        }
    }
    try std.testing.expectEqual(@as(i32, 96), types.bucketMPrefill(70));
    try std.testing.expectEqual(@as(i32, 4096), types.bucketMPrefill(4096));
}

test "short-context decode graph handles 2047/2048 boundary, mixed B=2 positions and rollback" {
    try std.testing.expect(Engine.useShortDecodeGraph(true, true, &.{2047}, 2048));
    try std.testing.expect(!Engine.useShortDecodeGraph(true, true, &.{2048}, 2048));
    try std.testing.expect(Engine.useShortDecodeGraph(true, true, &.{ 512, 2047 }, 2048));
    try std.testing.expect(!Engine.useShortDecodeGraph(true, true, &.{ 512, 2048 }, 2048));
    try std.testing.expect(!Engine.useShortDecodeGraph(true, false, &.{ 512, 2047 }, 2048));
    try std.testing.expect(Engine.useShortDecodeGraph(true, false, &.{2047}, 2048));
    try std.testing.expect(!Engine.useShortDecodeGraph(false, true, &.{100}, 2048));
}

test "fused AR2 FP8 decision covers split threshold and ownership changes" {
    var e: Engine = undefined;
    e.cfg.dim = 5632;
    e.is_prefill = true;
    e.ar_fp8 = true;
    e.ar_fp8_send = 1;
    e.ar_fp8_cap = 12288 * 7168 * 33 / 64;
    try std.testing.expect(!e.usesFp8Reduction(256 * 7168));
    for ([_]usize{ 512, 1024, 2048, 4096, 12288 }) |b| {
        try std.testing.expect(e.usesFp8Reduction(b * 7168));
        try std.testing.expectEqual(b >= 2048, e.usesFp8Reduction(b * 1536));
    }
    e.is_prefill = false;
    try std.testing.expect(!e.usesFp8Reduction(12288 * 7168));
}

// The fourth depth does not fit in the two free experiment bits (5 and 6).
// Distinguish it in the protocol, preserving bit 7 for ordered MoE reduction.
fn sharedProtocol(idle: u8, cap: u8, group_kv: u8, pipeline: u8, adaptive: u8) u8 {
    return 192 + idle + ((cap >> 2) << 1) + (group_kv << 2) + (pipeline << 3) + (adaptive << 5);
}
test "Q40 protocol flags never collide across all peer combinations" {
    var seen: [65536]bool = @splat(false);
    for (0..2) |idle| for (0..5) |cap| for (0..2) |gkv| for (0..3) |pipe| for (0..2) |adap| for (0..2) |ordered| {
        const proto: usize = sharedProtocol(@intCast(idle), @intCast(cap), @intCast(gkv), @intCast(pipe), @intCast(adap));
        try std.testing.expect(proto < 256);
        const tag = ((proto - 128) << 8) | ((cap & 3) << 5) | (ordered << 7);
        try std.testing.expect(!seen[tag]);
        seen[tag] = true;
    };
}
test "pipelined FP8 preserves all fused block owners and isolates the routed tail" {
    for ([_]usize{ 512, 1024, 6144, 6145 }) |b| {
        const stride = b * 3584;
        const ready = types.readyPairs(stride, b * 1536);
        try std.testing.expectEqual(b * 5632, stride + ready);
    }
    try std.testing.expectEqual(@as(usize, 0), types.readyPairs(128, 129));
}
