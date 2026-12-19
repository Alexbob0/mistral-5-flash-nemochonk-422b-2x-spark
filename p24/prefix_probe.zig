const std = @import("std");
const chat = @import("src/src/families/mistral5/chat.zig");
const cache = @import("src/src/families/mistral5/cuda_prefix.zig");
const Tekken = @import("tekken").Tekken;

test "synthetic repeated tools, actual P24 formatter and cache matcher" {
    const a = std.testing.allocator;
    var tk = try Tekken.load(std.testing.io, a, ".");
    defer tk.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const obj = (try std.json.parseFromSliceLeaky(std.json.Value, alloc,
        \\{"tools":[{"type":"function","function":{"name":"check","parameters":{"type":"object"}}}],"messages":[
        \\{"role":"system","content":"Fixed."},{"role":"user","content":"Example"},
        \\{"role":"assistant","content":null,"tool_calls":[{"id":"one","type":"function","function":{"name":"check","arguments":"{}"}}]},
        \\{"role":"tool","tool_call_id":"one","content":"42"},
        \\{"role":"assistant","content":null,"tool_calls":[{"id":"two","type":"function","function":{"name":"check","arguments":"{}"}}]},
        \\{"role":"tool","tool_call_id":"two","content":"43"}]}
    , .{})).object;
    const msgs = obj.get("messages").?.array.items;
    const filler = try alloc.alloc(u8, 91000 * 6);
    for (0..91000) |i| @memcpy(filler[i * 6 ..][0..6], " hello");
    msgs[1].object.getPtr("content").?.* = .{ .string = filler };
    var opt = try chat.Options.parse(alloc, obj);
    for ([_]bool{ false, true }) |disabled| {
        opt.no_think = disabled;
        var slot = [_]cache.SlotPrefix{.{}};
        var points: [22]cache.Checkpoint = @splat(.{});
        slot[0].points = &points;
        var c = cache.PrefixCache{ .slots = &slot, .exact_prompt = true };
        var prev = try chat.formatMessages(alloc, &tk, msgs[0..2], opt);
        for ([_]usize{ 4, 6 }) |n| {
            const next = try chat.formatMessages(alloc, &tk, msgs[0..n], opt);
            var lcp: usize = 0;
            while (lcp < prev.len and prev[lcp] == next[lcp]) : (lcp += 1) {}
            const tail = cache.beforeThinkEnd(prev);
            var off: usize = 0;
            while (off < prev.len) {
                const batch = cache.nextCount(off, prev.len, 12288, tail, true);
                try std.testing.expect(batch > 0 and batch <= 12288);
                off += batch;
                if (off < prev.len) if (slot[0].pointFor(off, 12288, tail)) |pt| {
                    pt.pos = off;
                };
            }
            slot[0].snap_valid = true;
            slot[0].snap_tokens.clearRetainingCapacity();
            try slot[0].snap_tokens.appendSlice(alloc, prev);
            try c.setLivePrompt(alloc, 0, prev);
            c.appendLiveToken(alloc, 0, chat.Special.calls);
            const matched = c.findBestIdle(&.{true}, next).?.matched;
            std.debug.print("no_think={} previous={} next={} common={} reused={}\n", .{ disabled, prev.len, next.len, lcp, matched });
            try std.testing.expectEqual(if (disabled) prev.len - 2 else prev.len, lcp);
            if (disabled) try std.testing.expectEqual(lcp, matched) else try std.testing.expect(matched >= prev.len);
            const exact = c.findBestIdle(&.{true}, prev).?;
            try std.testing.expectEqual(prev.len, exact.matched);
            try std.testing.expectEqual(cache.MatchKind.snap, exact.kind);
            const m = c.findBestIdle(&.{true}, next).?;
            var recv: cache.PromptReceiver = .{};
            const rest = try recv.prepare(alloc, &slot[0], m.kind, matched, next.len);
            @memcpy(rest, next[matched..]);
            try recv.check(matched, cache.prefixTag(next, matched));
            try std.testing.expectEqualSlices(u32, next, recv.tokens.items);
            const modified = try alloc.dupe(u32, next);
            modified[86022] += 1;
            const cut = c.findBestIdle(&.{true}, modified).?;
            try std.testing.expectEqual(86022, cut.common);
            try std.testing.expectEqual(86016, cut.matched);
            try std.testing.expectEqual(0, c.findBestIdle(&.{true}, modified[1..]).?.matched);
            slot[0].discardAfter(73728);
            try std.testing.expect(slot[0].saved(86016) == null);
            c.invalidateSlot(0);
            try std.testing.expectEqual(0, c.findBestIdle(&.{true}, prev).?.matched);
            prev = next;
        }
    }
}

test "CPU emulation of GPU copies restores all GDP pools and hidden state at the selected checkpoint" {
    const Ram = struct {
        buf: [512]u8 = @splat(0),
        pub fn dtodAsync(self: *@This(), dst: usize, src: usize, len: usize, _: usize) !void {
            @memcpy(self.buf[dst..][0..len], self.buf[src..][0..len]);
        }
    };
    const Pool = struct { s_pool: usize, q_conv_pool: usize, k_conv_pool: usize, v_conv_pool: usize };
    var e = struct {
        cuda: Ram = .{},
        gdp_pools: [2]Pool = .{ .{ .s_pool = 0, .q_conv_pool = 16, .k_conv_pool = 24, .v_conv_pool = 48 }, .{ .s_pool = 64, .q_conv_pool = 80, .k_conv_pool = 88, .v_conv_pool = 112 } },
        stream: usize = 0,
    }{};
    var points = [_]cache.Checkpoint{ .{ .base = 160 }, .{ .base = 240 } };
    var slots = [_]cache.SlotPrefix{ .{}, .{ .points = &points, .snap = .{ .base = 320 } } };
    var c = cache.PrefixCache{ .slots = &slots, .s_bytes = 8, .q_bytes = 4, .k_bytes = 12, .v_bytes = 8, .dim_bytes = 4 };
    const a = std.testing.allocator;
    defer slots[1].snap_tokens.deinit(a);
    try slots[1].snap_tokens.appendSlice(a, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 });
    for (0..2) |i| {
        for (0..132) |j| e.cuda.buf[j] = @intCast(j + 1 + 50 * i);
        try c.savePoint(&e, 1, &points[i], 5 + i * 4, 128);
    }
    try std.testing.expectError(error.BadPrefix, c.restorePromptSnap(&e, 1, 5));
    slots[1].snap_valid = true;
    for (0..2) |i| {
        @memset(e.cuda.buf[0..132], 0);
        const h = try c.restorePromptSnap(&e, 1, 5 + i * 4);
        for (0..4) |j| try std.testing.expectEqual(129 + j + 50 * i, @as(usize, e.cuda.buf[h + j]));
        for (0..128) |j| {
            const local = j % 64;
            const active = (local >= 8 and local < 16) or (local >= 20 and local < 24) or (local >= 36 and local < 48) or local >= 56;
            try std.testing.expectEqual(if (active) j + 1 + 50 * i else 0, @as(usize, e.cuda.buf[j]));
        }
    }
}

test "all prompt sizes and exact grid boundaries advance without crossing a suffix" {
    for (3..300) |n| {
        for (0..n) |start| {
            var pos = start;
            while (pos < n) {
                const count = cache.nextCount(pos, n, 16, n - 2, true);
                try std.testing.expect(count > 0 and count <= 16);
                if (pos < n - 2) try std.testing.expect(pos + count <= n - 2);
                pos += count;
            }
            try std.testing.expectEqual(n, pos);
        }
    }
}
