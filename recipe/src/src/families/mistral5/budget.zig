const std = @import("std");
const config = @import("config.zig");
const plan = @import("tp_plan.zig");
const gib: u64 = 1 << 30;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const path = std.c.getenv("FLASH_DIR") orelse return error.MissingFlashDir;
    var cfg = try config.Config.load(init.io, a, std.mem.span(path));
    if (cfg.max_position_embeddings < 1048576) return error.ContextUnsupported;
    for (0..2) |r| {
        const tp = plan.TpConfig{ .size = 2, .rank = @intCast(r) };
        try tp.validate(&cfg);
        var w1: [128]u8 = @splat(3);
        var w2: [128]bool = @splat(true);
        if (cfg.layers.len > w1.len) return error.UnexpectedLayerCount;
        for (cfg.layers, 0..) |l, i| {
            if (l.ffn == .moe and cfg.moe.hiddenDimForLayer(l.ckpt_index) != cfg.moe.expert_hidden_dim) {
                w1[i] = 0;
                w2[i] = false;
            }
        }
        // Q58: Q56 base + B=2 lo=3 dynamic depth fix + Q58 bit-exact 1-pass DSA prefill (zero extra weight RAM!).
        const profile = plan.WeightProfile{
            .fp8_reduce = true,
            .idle_cache = true,
            .kv_shard = true,
            .prefill_stage = true,
            .shared_kv = false,
            .astra = .{ .tile = 64, .cache = 10, .overlap = 3, .split_dsa = 1, .rows = 12256 },
            .prefix_stride = 12256,
            .w1 = &w1,
            .w2 = &w2,
            .mtp_k = 0,
            .mtp_w2 = true,
            .trunk_exl3 = true,
            .exl3_prefill_dequant = true,
        };
        try profile.astra.validate(1, 2, true, false);
        const b = plan.estimateRankMemoryProfile(&cfg, tp, 524288, 4, true, true, profile.astra.capacity(), 121 * gib, 10 * gib, profile);
        std.debug.print("rank {d}: weights {d:.3} + KV {d:.3} + rt {d:.3} + 10G reserve = {d:.3} GiB (cache={d} MiB, q58_dsa=1)\n", .{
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
