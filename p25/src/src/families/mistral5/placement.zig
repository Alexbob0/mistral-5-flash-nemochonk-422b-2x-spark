//! Optional one-time exchange of whole K3 experts after loading and applying masks.
const std = @import("std");
const tp = @import("tp_comm.zig");
const swaps = @import("swaps.zig").swaps;
const Ptr = @import("cuda_api.zig").CUdeviceptr;
const latent = 1536;
const hidden = 7168;
const trellis_bytes = latent * hidden * 3 / 8;
const sizes = [_]usize{ trellis_bytes, trellis_bytes, latent * 2, hidden * 2, hidden * 2, latent * 2 };
const bytes = 2 * trellis_bytes + 4 * (latent + hidden);

fn mapping(rank: usize, pairs: []const [2]u8) ![512]i32 {
    var table: [512]i32 = @splat(-1);
    for (0..256) |i| table[256 * rank + i] = @intCast(i);
    for (pairs) |pair| {
        const a = @as(usize, pair[0]);
        const b = 256 + @as(usize, pair[1]);
        if (table[a] != (if (rank == 0) @as(i32, pair[0]) else -1) or
            table[b] != (if (rank == 1) @as(i32, pair[1]) else -1)) return error.DuplicateExpertSwap;
        std.mem.swap(i32, &table[a], &table[b]);
    }
    return table;
}

fn verify(eng: anytype, value: u64) !void {
    var peer: u64 = 0;
    try tp.exchangeBytes(eng.comm.ctrl_fd, eng.tp.rank, std.mem.asBytes(&value), std.mem.asBytes(&peer));
    if (peer != value) return error.TpConfigMismatch;
}

pub fn install(eng: anytype) !void {
    if (eng.tp.size != 2 or eng.cfg.moe.num_experts != 512 or eng.cfg.moe.expert_hidden_dim != hidden or
        eng.cfg.moe.expert_latent_dim != latent or eng.cfg.moe.num_experts_per_tok != 10) return error.UnsupportedExpertGeometry;
    var plan: u64 = 0;
    var layers: usize = 0;
    for (eng.layers) |*l| {
        if (l.spec.ffn != .moe) continue;
        if (!l.moe.w1_is_exl3 or l.moe.w1_k_bits != 3 or !l.moe.w2_is_exl3) return error.UnsupportedExl3Bits;
        const pairs = swaps(l.spec.ckpt_index) orelse return error.UnsupportedExpertGeometry;
        plan = std.hash.Wyhash.hash(plan ^ l.spec.ckpt_index, std.mem.sliceAsBytes(pairs));
        layers += 1;
    }
    if (layers != 36) return error.UnsupportedExpertGeometry;
    try verify(eng, plan);
    const send = try eng.a.alloc(u8, bytes);
    defer eng.a.free(send);
    const recv = try eng.a.alloc(u8, bytes);
    defer eng.a.free(recv);
    try eng.cuda.sync();
    var moved: usize = 0;
    for (eng.layers) |*l| {
        if (l.spec.ffn != .moe) continue;
        const pairs = swaps(l.spec.ckpt_index).?;
        const m = &l.moe;
        const bases = [_]Ptr{ m.w1_trellis, m.w2_trellis, m.w1_suh, m.w1_svh, m.w2_suh, m.w2_svh };
        const table = try mapping(eng.tp.rank, pairs);
        for (pairs) |pair| {
            const slot: usize = pair[eng.tp.rank];
            var off: usize = 0;
            for (bases, sizes) |ptr, n| {
                try eng.cuda.dtoh(send[off..][0..n], ptr + n * slot);
                off += n;
            }
            const fingerprint = std.hash.Wyhash.hash(0, send);
            try tp.exchangeBytes(eng.comm.ctrl_fd, eng.tp.rank, send, recv);
            off = 0;
            for (bases, sizes) |ptr, n| {
                try eng.cuda.htod(ptr + n * slot, recv[off..][0..n]);
                try eng.cuda.dtoh(send[off..][0..n], ptr + n * slot);
                off += n;
            }
            if (!std.mem.eql(u8, send, recv)) return error.ExpertCopyFailed;
            var remote: u64 = 0;
            try tp.exchangeBytes(eng.comm.ctrl_fd, eng.tp.rank, std.mem.asBytes(&fingerprint), std.mem.asBytes(&remote));
            if (remote != std.hash.Wyhash.hash(0, recv)) return error.ExpertTransferFailed;
            moved += 1;
        }
        m.local_map = try eng.trackAlloc(@sizeOf(@TypeOf(table)));
        try eng.cuda.htod(m.local_map, std.mem.asBytes(&table));
    }
    try verify(eng, moved);
    std.debug.print("[P6 placement] rank={d} layers={d} pairs={d} bytes={d} verified\n", .{ eng.tp.rank, layers, moved, moved * bytes });
}

test "every original expert has exactly one owner and matches its transferred slot" {
    var moved: usize = 0;
    var layers: usize = 0;
    for (0..92) |l| {
        const pairs = swaps(l) orelse continue;
        const a = try mapping(0, pairs);
        const b = try mapping(1, pairs);
        for (0..512) |i| try std.testing.expect((a[i] == -1) != (b[i] == -1));
        for (pairs) |p| {
            try std.testing.expectEqual(@as(i32, p[1]), b[p[0]]);
            try std.testing.expectEqual(@as(i32, p[0]), a[256 + @as(usize, p[1])]);
        }
        moved += pairs.len;
        layers += 1;
    }
    try std.testing.expectEqual(36, layers);
    try std.testing.expectEqual(61, moved);
    try std.testing.expectError(error.DuplicateExpertSwap, mapping(0, &.{ .{ 7, 9 }, .{ 7, 1 } }));
}
