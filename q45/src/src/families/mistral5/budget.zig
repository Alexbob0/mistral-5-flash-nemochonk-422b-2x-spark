const std = @import("std");
const config = @import("config.zig");
const plan = @import("tp_plan.zig");
const gib: u64 = 1 << 30;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    var cfg = try config.Config.load(init.io, a, std.mem.span(std.c.getenv("Q45_CONFIG") orelse return error.MissingQ45Config));
    if (cfg.max_position_embeddings < 1048576) return error.ContextUnsupported;
    for (0..2) |r| {
        const tp = plan.TpConfig{ .size = 2, .rank = @intCast(r) };
        try tp.validate(&cfg);
        var w1: [128]u8 = @splat(3);
        var w2: [128]bool = @splat(true);
        if (cfg.layers.len > w1.len) return error.UnexpectedLayerCount;
        for (cfg.layers, 0..) |l, i| {
            if (l.ffn == .moe and cfg.moe.hiddenDimForLayer(l.ckpt_index) != cfg.moe.expert_hidden_dim) {
                w1[i] = 0; // Fixed-width MXFP4 sparse layer (L05/L12/L16)
                w2[i] = false;
            }
        }
        // Q45: Shared 1M KV pool, 3 fixed-width MXFP4 layers (-3.49 GiB/rank relative to Q42),
        // Blackwell MXFP8xMXFP4 TC prefill, CACHE=6656 MiB, CHUNK=12256,
        // 4 RAM IDLE_CACHE banks (8 hot projects in GPU RAM) + NVMe session persistence!
        const profile = plan.WeightProfile{
            .fp8_reduce = true,
            .idle_cache = true,
            .kv_shard = false,
            .prefill_stage = false,
            .shared_kv = true,
            .astra = .{ .tile = 64, .cache = 13, .overlap = 3, .split_dsa = 1, .rows = 12256 },
            .prefix_stride = 12256,
            .w1 = &w1,
            .w2 = &w2,
            .mtp_k = 0,
            .mtp_w2 = true,
            .trunk_exl3 = true,
            .exl3_prefill_dequant = true,
        };
        try profile.astra.validate(1, 2, true, false);
        const b = plan.estimateRankMemoryProfile(&cfg, tp, 1048576, 4, true, true, profile.astra.capacity(), 121 * gib, 10 * gib, profile);
        std.debug.print("rank {d}: weights {d:.3} + KV {d:.3} + rt {d:.3} + 10G reserve = {d:.3} GiB (cache={d} MiB, 3L_mxfp4_fp8tc=1, idle_4banks+nvme=1)\n", .{
            r,
            @as(f64, @floatFromInt(b.weight_bytes)) / gib,
            @as(f64, @floatFromInt(b.kv_bytes)) / gib,
            @as(f64, @floatFromInt(b.runtime_buffer_bytes)) / gib,
            @as(f64, @floatFromInt(b.total_bytes)) / gib,
            profile.astra.cacheBytes() >> 20,
        });
        try plan.checkMemoryBudget(b);
    }
}
