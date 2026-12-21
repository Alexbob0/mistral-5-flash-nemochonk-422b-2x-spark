//! Optional one-time exchange of whole MoE experts (EXL3 K=3 or compacted MXFP4) after loading.
const std = @import("std");
const tp = @import("tp_comm.zig");
const swaps = @import("swaps.zig").swaps;
const Ptr = @import("cuda_api.zig").CUdeviceptr;
const latent = 1536;
const max_hidden = 7168;
const max_trellis_bytes = latent * max_hidden * 3 / 8;
const max_exl3_bytes = 2 * max_trellis_bytes + 4 * (latent + max_hidden);
const max_mxfp4_bytes = 2 * (latent * max_hidden / 2 + latent * max_hidden / 32);
const max_buf_bytes = @max(max_exl3_bytes, max_mxfp4_bytes);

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
    if (eng.tp.size != 2 or eng.cfg.moe.num_experts != 512 or eng.cfg.moe.expert_hidden_dim != max_hidden or
        eng.cfg.moe.expert_latent_dim != latent or eng.cfg.moe.num_experts_per_tok != 10) return error.UnsupportedExpertGeometry;
    var plan: u64 = 0;
    var layers: usize = 0;
    for (eng.layers) |*l| {
        if (l.spec.ffn != .moe) continue;
        const is_exl3 = l.moe.w1_is_exl3 and l.moe.w1_k_bits == 3 and l.moe.w2_is_exl3;
        const is_mxfp4 = !l.moe.w1_is_exl3 and !l.moe.w2_is_exl3;
        if (!is_exl3 and !is_mxfp4) return error.UnsupportedExl3Bits;
        const h: usize = if (l.moe.hidden_dim != 0) l.moe.hidden_dim else max_hidden;
        if (h == 0 or h > max_hidden or (h % 64) != 0) return error.UnsupportedExpertGeometry;
        const pairs = swaps(l.spec.ckpt_index) orelse return error.UnsupportedExpertGeometry;
        plan = std.hash.Wyhash.hash(plan ^ l.spec.ckpt_index ^ (h << 8) ^ @as(usize, @intFromBool(is_mxfp4)), std.mem.sliceAsBytes(pairs));
        layers += 1;
    }
    if (layers != 36) return error.UnsupportedExpertGeometry;
    try verify(eng, plan);
    const send = try eng.a.alloc(u8, max_buf_bytes);
    defer eng.a.free(send);
    const recv = try eng.a.alloc(u8, max_buf_bytes);
    defer eng.a.free(recv);
    try eng.cuda.sync();
    var moved: usize = 0;
    var moved_bytes: usize = 0;
    for (eng.layers) |*l| {
        if (l.spec.ffn != .moe) continue;
        const pairs = swaps(l.spec.ckpt_index).?;
        const m = &l.moe;
        const h: usize = if (m.hidden_dim != 0) m.hidden_dim else max_hidden;
        const table = try mapping(eng.tp.rank, pairs);
        const is_mxfp4 = !m.w1_is_exl3 and !m.w2_is_exl3;
        const n_bufs: usize = if (is_mxfp4) 4 else 6;
        const bases = if (is_mxfp4)
            [6]Ptr{ m.w1_codes, m.w1_scales, m.w2_codes, m.w2_scales, 0, 0 }
        else
            [6]Ptr{ m.w1_trellis, m.w2_trellis, m.w1_suh, m.w1_svh, m.w2_suh, m.w2_svh };
        const tb = latent * h * 3 / 8;
        const sizes = if (is_mxfp4)
            [6]usize{ h * (latent / 2), h * (latent / 32), latent * (h / 2), latent * (h / 32), 0, 0 }
        else
            [6]usize{ tb, tb, latent * 2, h * 2, h * 2, latent * 2 };
        var total_b: usize = 0;
        for (sizes[0..n_bufs]) |n| total_b += n;
        for (pairs) |pair| {
            const slot: usize = pair[eng.tp.rank];
            var off: usize = 0;
            for (bases[0..n_bufs], sizes[0..n_bufs]) |ptr, n| {
                try eng.cuda.dtoh(send[off..][0..n], ptr + n * slot);
                off += n;
            }
            const s_slice = send[0..total_b];
            const r_slice = recv[0..total_b];
            const fingerprint = std.hash.Wyhash.hash(0, s_slice);
            try tp.exchangeBytes(eng.comm.ctrl_fd, eng.tp.rank, s_slice, r_slice);
            off = 0;
            for (bases[0..n_bufs], sizes[0..n_bufs]) |ptr, n| {
                try eng.cuda.htod(ptr + n * slot, r_slice[off..][0..n]);
                try eng.cuda.dtoh(s_slice[off..][0..n], ptr + n * slot);
                off += n;
            }
            if (!std.mem.eql(u8, s_slice, r_slice)) return error.ExpertCopyFailed;
            var remote: u64 = 0;
            try tp.exchangeBytes(eng.comm.ctrl_fd, eng.tp.rank, std.mem.asBytes(&fingerprint), std.mem.asBytes(&remote));
            if (remote != std.hash.Wyhash.hash(0, r_slice)) return error.ExpertTransferFailed;
            moved += 1;
            moved_bytes += total_b;
        }
        m.local_map = try eng.trackAlloc(@sizeOf(@TypeOf(table)));
        try eng.cuda.htod(m.local_map, std.mem.asBytes(&table));
    }
    try verify(eng, moved);
    std.debug.print("[P6 placement] rank={d} layers={d} pairs={d} bytes={d} verified\n", .{ eng.tp.rank, layers, moved, moved_bytes });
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
