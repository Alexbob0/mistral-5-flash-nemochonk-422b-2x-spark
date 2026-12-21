const std = @import("std");
const pref = @import("cuda_prefix.zig");
const sibling = @import("sibling.zig");
const Addr = @import("cuda_api.zig").CUdeviceptr;
test "checked read-only branch copies the exact KV length on every plane and publishes no future checkpoint" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mp = @import("cuda_types.zig").MqaPool;
    const fake = struct {
        pub fn dtodAsync(_: @This(), dst: Addr, src: Addr, n: usize, _: usize) !void {
            const out: [*]u8 = @ptrFromInt(dst);
            const in: [*]const u8 = @ptrFromInt(src);
            @memcpy(out[0..n], in[0..n]);
        }
    };
    const size = 9241;
    const fork = 8192;
    const bytes = 2 * size;
    const width = 18;
    const all = try a.alloc(u8, 2 * width * bytes);
    for (all, 0..) |*v, i| v.* = @truncate(i * 37);
    const gold = try a.dupe(u8, all);
    var mps: [2]mp = undefined;
    for (&mps, 0..) |*m, i| {
        const p = @intFromPtr(all.ptr) + i * width * bytes;
        m.* = .{ .k_pool = p, .ks_pool = p + 2 * bytes, .v_pool = p + 6 * bytes, .vs_pool = p + 8 * bytes, .k_idx_pool = p + 12 * bytes, .ks_idx_pool = p + 14 * bytes };
    }
    const h = 32;
    var marks: [8 * h]u8 = undefined;
    for (&marks, 0..) |*v, i| v.* = @intCast(i / h + 41);
    const base = @intFromPtr(&marks);
    var points: [2][3]pref.Checkpoint = undefined;
    var slots: [2]pref.SlotPrefix = undefined;
    for (&slots, 0..) |*sp, i| {
        for (&points[i], 0..) |*pt, j| pt.* = .{ .pos = ([_]usize{ 4096, fork, 8901 })[j], .base = base + (4 * i + 1 + j) * h };
        sp.* = .{ .points = &points[i], .snap = .{ .base = base + 4 * i * h, .pos = size }, .snap_valid = true };
        const seq = try a.alloc(u32, size);
        @memset(seq, @intCast(10 + i));
        try sp.snap_tokens.appendSlice(a, seq);
        try sp.live_tokens.appendSlice(a, seq);
    }
    var eng = .{ .a = a, .cuda = fake{}, .stream = @as(usize, 0), .prefix = pref.PrefixCache{ .slots = &slots, .idle_cache = true }, .max_seq = @as(usize, size), .num_slots = @as(usize, 2), .mqa_pools = mps[0..1], .mtp = .{ .kv = mps[1] }, .retired = .{ .device = @as(usize, 1), .layout = .{ .hd = @as(usize, 2), .idx = @as(usize, 2), .state = @as(usize, h) } } };
    const request = try a.dupe(u32, slots[0].snap_tokens.items);
    request[fork] = 100;
    const cmd = sibling.choose(&slots, 1, request, 0, true).?;
    try t.expectEqual(@as(u32, fork), cmd.count);
    var bad = cmd;
    bad.slot = 0;
    try t.expectError(error.BadPrefix, sibling.apply(&eng, bad));
    bad = cmd;
    bad.start_pos = 2;
    try t.expectError(error.BadPrefix, sibling.apply(&eng, bad));
    bad = cmd;
    bad.seed0 ^= 77;
    try t.expectError(error.BadPrefix, sibling.apply(&eng, bad));
    bad = cmd;
    bad.count = size + 1;
    try t.expectError(error.BadPrefix, sibling.apply(&eng, bad));
    try t.expectEqualSlices(u8, gold, all);
    try sibling.apply(&eng, cmd);
    for (0..2) |i| {
        var x = i * width * bytes;
        for ([_]usize{ 2, 4, 2, 4, 2, 4 }) |w| {
            const mid = x + size * w;
            try t.expectEqualSlices(u8, gold[x..mid], all[x..mid]);
            try t.expectEqualSlices(u8, gold[x..][0 .. fork * w], all[mid..][0 .. fork * w]);
            try t.expectEqualSlices(u8, gold[mid + fork * w .. mid + size * w], all[mid + fork * w .. mid + size * w]);
            x = mid + size * w;
        }
    }
    try t.expectEqualSlices(u8, marks[2 * h .. 3 * h], marks[4 * h .. 5 * h]);
    try t.expectEqualSlices(u8, marks[h .. 2 * h], marks[5 * h .. 6 * h]);
    try t.expectEqualSlices(u32, request[0..fork], slots[1].snap_tokens.items);
    try t.expect(slots[1].saved(4096) != null and slots[1].saved(fork) != null and slots[1].saved(8901) == null);
    try t.expect(slots[1].live_tokens.items.len == 0 and slots[0].live_tokens.items.len == size);
    slots[1].snap_tokens.items[0] = 4123;
    try t.expectEqual(@as(u32, 10), slots[0].snap_tokens.items[0]);
}
