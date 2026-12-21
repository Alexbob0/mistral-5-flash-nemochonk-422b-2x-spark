// Optional two-entry cache for idle, displaced conversations.
// A saved entry always combines the exact token sequence, all MQA rows,
// indexed MTP rows, the GDP & convolution state and the final hidden vector.
// Only the scheduler thread can issue these operations. The two ranks validate
// the same command before copying any GPU data. No cache is persisted on disk.
const std = @import("std");
const pref = @import("cuda_prefix.zig");
const comm = @import("tp_comm.zig");
const Addr = @import("cuda_api.zig").CUdeviceptr;
const Allocator = std.mem.Allocator;
pub const limit: usize = 147456;
pub const minimum: usize = 16384;
pub const banks: usize = 2;
const points: usize = 3;
pub const max_delta: usize = 2048;
pub const Layout = struct {
    kv_rows: usize,
    hd: usize,
    idx: usize,
    state: usize,
    pub fn width(self: Layout) usize {
        return self.hd * 2 + self.idx + 12;
    }
    pub fn keyBytes(self: Layout) usize {
        return self.kv_rows * self.width() * limit;
    }
    pub fn stride(self: Layout) usize {
        return self.keyBytes() + points * self.state;
    }
    pub fn scratch(self: Layout) usize {
        return @max((points - 1) * self.state, limit * @max(self.hd, self.idx, 4));
    }
    pub fn total(self: Layout) usize {
        return self.stride() * banks + self.scratch();
    }
};
pub const Entry = struct {
    tokens: std.ArrayList(u32) = .empty,
    marks: [points]usize = @splat(0),
    epoch: u64 = 0,
    fn match(self: *const Entry, prompt: []const u32, exact: bool) usize {
        if (self.tokens.items.len == 0) return 0;
        var common: usize = 0;
        while (common < @min(prompt.len, self.tokens.items.len) and prompt[common] == self.tokens.items[common]) : (common += 1) {}
        var best: usize = 0;
        for (self.marks) |v| if (v > best and v <= common and (v < prompt.len or exact)) {
            best = v;
        };
        return best;
    }
};
fn bestMarks(sp: *const pref.SlotPrefix) [points]usize {
    const len = sp.snap_tokens.items.len;
    if (!sp.snap_valid or len < minimum or len > limit) return @splat(0);
    var out = [_]usize{ len, 0, 0 };
    for (sp.points) |cp| {
        const v = cp.pos;
        if (v == 0 or v >= len or v == out[1]) continue;
        if (v > out[1]) {
            out[2] = out[1];
            out[1] = v;
        } else if (v > out[2]) out[2] = v;
    }
    return out;
}
pub const Cache = struct {
    entries: [banks]Entry = @splat(.{}),
    generation: u64 = 0,
    device: Addr = 0,
    layout: Layout = .{
        .kv_rows = 0,
        .hd = 0,
        .idx = 0,
        .state = 0,
    },

    pub fn init(eng: anytype) !Cache {
        if (!eng.mtp_enabled or !eng.mtp_dsa_indexer_enabled or eng.kv_shard or
            eng.num_slots != 4 or eng.max_seq != 262144 or !eng.dsa_indexer_enabled or
            eng.cfg.head_dim != 256 or eng.cfg.dsa.head_dim != 128) return error.BadIdleCacheConfig;
        const l = Layout{
            .kv_rows = eng.mqa_pools.len + 1,
            .hd = eng.cfg.head_dim,
            .idx = eng.cfg.dsa.head_dim,
            .state = eng.prefix.n_gdp * eng.prefix.layerBytes() + eng.prefix.dim_bytes,
        };
        std.debug.print("[Idle] capacity={d} tokens={d} reserved={d} bytes\n", .{ banks, limit, l.total() });
        return .{ .layout = l, .device = try eng.trackAlloc(l.total()) };
    }
    pub fn deinit(self: *Cache, a: Allocator) void {
        for (&self.entries) |*e| e.tokens.deinit(a);
    }
    pub fn choose(self: *const Cache, sp: *const pref.SlotPrefix, slot: usize, prompt: []const u32, matched: usize, exact: bool) ?comm.CtrlHeader {
        if (self.device == 0) return null;
        var which: usize = 0;
        var take: usize = 0;
        for (&self.entries, 0..) |*e, i| {
            const n = e.match(prompt, exact);
            if (n >= 4096 and n > matched and n > take) {
                take = n;
                which = i;
            }
            if (take == 0 and e.epoch < self.entries[which].epoch) which = i;
        }
        const marks = bestMarks(sp);
        var put = marks[0];
        if (put != 0 and take == 0 and matched + max_delta >= put) put = 0;
        if (put != 0 and take == 0) {
            // A long append with a coarse grid fallback is the same conversation.
            const n = @min(put, prompt.len);
            if (n + max_delta >= put and std.mem.eql(u32, prompt[0 .. put - max_delta], sp.snap_tokens.items[0 .. put - max_delta])) put = 0;
        }
        if (put == 0 and take == 0) return null;
        return .{ .op = @backingInt(comm.CtrlOp.idle_swap), .flags = @intCast(which), .slot = @intCast(slot), .count = @intCast(put), .start_pos = @intCast(take), .seed0 = if (put != 0) pref.prefixTag(sp.snap_tokens.items, put) else 0, .seed1 = if (take != 0) pref.prefixTag(prompt, take) else 0, .seed2 = if (put != 0) marks[1] else 0, .seed3 = if (put != 0) marks[2] else 0 };
    }

    fn exchange(eng: anytype, active: Addr, stored: Addr, scratch: Addr, put: usize, take: usize) !void {
        if (put > 0 and take > 0) try eng.cuda.dtodAsync(scratch, active, put, eng.stream);
        if (take > 0) try eng.cuda.dtodAsync(active, stored, take, eng.stream);
        if (put > 0) try eng.cuda.dtodAsync(stored, if (take > 0) scratch else active, put, eng.stream);
    }
    fn pool(self: *const Cache, eng: anytype, mp: anytype, offset: usize, stored: Addr, scratch: Addr, put: usize, take: usize) !void {
        const l = self.layout;
        var dest = stored;
        for ([_]Addr{ mp.k_pool, mp.ks_pool, mp.v_pool, mp.vs_pool, mp.k_idx_pool, mp.ks_idx_pool }, [_]usize{ l.hd, 4, l.hd, 4, l.idx, 4 }) |src, width| {
            if (src == 0 or width * limit > l.scratch()) return error.BadPrefix;
            try exchange(eng, src + offset * width, dest, scratch, put * width, take * width);
            dest += width * limit;
        }
        if (dest != stored + l.width() * limit) return error.BadPrefix;
    }
    pub fn apply(self: *Cache, eng: anytype, cmd: comm.CtrlHeader) !void {
        if (self.device == 0 or cmd.flags >= banks or cmd.slot < 0 or cmd.slot >= eng.num_slots or cmd.count > limit or
            cmd.start_pos > limit or (cmd.count == 0 and cmd.start_pos == 0)) return error.BadPrefix;
        const slot: usize = @intCast(cmd.slot);
        const sp = &eng.prefix.slots[slot];
        const e = &self.entries[cmd.flags];
        const put: usize = cmd.count;
        const take: usize = cmd.start_pos;
        const marks = bestMarks(sp);
        if (put != 0 and (marks[0] != put or marks[1] != cmd.seed2 or marks[2] != cmd.seed3 or
            sp.snap.pos != put or pref.prefixTag(sp.snap_tokens.items, put) != cmd.seed0)) return error.BadPrefix;
        if (take != 0 and (take > e.tokens.items.len or pref.prefixTag(e.tokens.items, take) != cmd.seed1)) return error.BadPrefix;
        const selected = if (take != 0) std.mem.indexOfScalar(usize, &e.marks, take) orelse return error.BadPrefix else 0;
        if (put != 0 and take == 0) try e.tokens.ensureTotalCapacity(eng.a, put);
        const l = self.layout;
        const scratch = self.device + banks * l.stride();
        const bank = self.device + @as(usize, cmd.flags) * l.stride();
        const stride = l.width() * limit;
        const offset = slot * eng.max_seq;
        for (eng.mqa_pools, 0..) |mp, i| try self.pool(eng, mp, offset, bank + i * stride, scratch, put, take);
        try self.pool(eng, eng.mtp.kv, offset, bank + eng.mqa_pools.len * stride, scratch, put, take);

        // Exchange the active prompt-end state before changing any point or metadata.
        const first = bank + l.keyBytes();
        if (take != 0 and put != 0) try eng.cuda.dtodAsync(scratch, sp.snap.base, l.state, eng.stream);
        if (take != 0) try eng.cuda.dtodAsync(sp.snap.base, first + selected * l.state, l.state, eng.stream);
        if (put != 0) try eng.cuda.dtodAsync(first, if (take != 0) scratch else sp.snap.base, l.state, eng.stream);
        // Keep the older boundaries across an exact return followed by a suffix edit.
        // Copy both before the bank is overwritten, including during a swap.
        if (take != 0) {
            for (1..points) |j| {
                if (e.marks[j] == 0 or e.marks[j] >= take) continue;
                try eng.cuda.dtodAsync(scratch + (j - 1) * l.state, first + j * l.state, l.state, eng.stream);
            }
        }
        if (put != 0) {
            for (1..points) |j| {
                if (marks[j] == 0) continue;
                const cp = sp.saved(marks[j]) orelse return error.BadPrefix;
                try eng.cuda.dtodAsync(first + j * l.state, cp.base, l.state, eng.stream);
            }
        }
        // Every transfer is ordered on the inference stream, including the following
        // prefill. The slot is reserved by the scheduler. No iterator aliases it.
        if (take != 0) {
            std.mem.swap(std.ArrayList(u32), &sp.snap_tokens, &e.tokens);
            sp.snap_tokens.shrinkRetainingCapacity(take);
            sp.snap.pos = take;
            sp.snap_valid = true;
            sp.live_tokens.clearRetainingCapacity();
            sp.discardAfter(0);
            for (1..points) |j| {
                if (e.marks[j] == 0 or e.marks[j] >= take) continue;
                const cp = sp.pointFor(e.marks[j], eng.prefill_chunk, e.marks[j]) orelse return error.BadPrefix;
                try eng.cuda.dtodAsync(cp.base, scratch + (j - 1) * l.state, l.state, eng.stream);
                cp.pos = e.marks[j];
            }
        } else if (put != 0) {
            e.tokens.clearRetainingCapacity();
            e.tokens.appendSliceAssumeCapacity(sp.snap_tokens.items);
        }
        if (put != 0) {
            self.generation += 1;
            e.epoch = self.generation;
            e.marks = marks;
        } else {
            e.tokens.clearRetainingCapacity();
            e.marks = @splat(0);
            e.epoch = 0;
        }
        std.debug.print("[Idle] slot={d} index={d} saved={d} restored={d}\n", .{ slot, cmd.flags, put, take });
    }
};

test "exact layouts reserve all pools, three states and one scratch field" {
    const l = Layout{ .kv_rows = 13, .hd = 256, .idx = 128, .state = 40 * 739840 + 11264 };
    const t = std.testing;
    try t.expectEqual(652, l.width());
    try t.expectEqual(13 * 652 * limit, l.keyBytes());
    try t.expectEqual(2 * l.state, l.scratch());
    try t.expectEqual(2 * (l.keyBytes() + 3 * l.state) + l.scratch(), l.total());
    try t.expect(l.total() < 3 * 1024 * 1024 * 1024);
}

test "an entry matches every token, admits only published marks and handles a short tail" {
    const t = std.testing;
    var c = Cache{ .device = 1 };
    defer c.deinit(t.allocator);
    const data = try t.allocator.alloc(u32, minimum + 19);
    defer t.allocator.free(data);
    @memset(data, 12);
    const sp = pref.SlotPrefix{};
    try t.expect(c.choose(&sp, 0, data, 0, true) == null);
    try c.entries[1].tokens.appendSlice(t.allocator, data[0..minimum]);
    c.entries[1].marks = .{ minimum, minimum - 64, minimum - 512 };
    try t.expectEqual(minimum, c.choose(&sp, 0, data, 0, true).?.start_pos);
    try t.expectEqual(minimum, c.choose(&sp, 0, data[0..minimum], 0, true).?.start_pos);
    try t.expectEqual(minimum - 64, c.choose(&sp, 0, data[0..minimum], 0, false).?.start_pos);
    data[minimum - 33] = 4;
    try t.expectEqual(minimum - 64, c.choose(&sp, 0, data, 0, true).?.start_pos);
    data[minimum - 65] = 4;
    try t.expectEqual(minimum - 512, c.choose(&sp, 0, data, 0, true).?.start_pos);
    try t.expect(c.choose(&sp, 0, data, minimum - 512, true) == null);
    data[1] = 7;
    try t.expect(c.choose(&sp, 0, data, 0, true) == null);
}

test "swap two histories on a fake stream, exchange every field, reject stale tags" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mp = @import("cuda_types.zig").MqaPool;
    const fake = struct {
        fn dtodAsync(_: @This(), dst: Addr, src: Addr, n: usize, _: usize) !void {
            const out: [*]u8 = @ptrFromInt(dst);
            const in: [*]const u8 = @ptrFromInt(src);
            @memcpy(out[0..n], in[0..n]);
        }
    };
    const l = Layout{ .kv_rows = 2, .hd = 2, .idx = 2, .state = 24 };
    const size = minimum + 37;
    const bytes = try a.alloc(u8, l.total());
    @memset(bytes, 0);
    var c = Cache{ .device = @intFromPtr(bytes.ptr), .layout = l };
    const pools = try a.alloc(u8, 2 * l.width() * size);
    var mps: [2]mp = undefined;
    for (&mps, 0..) |*m, i| {
        const p = @intFromPtr(pools.ptr) + i * l.width() * size;
        m.* = .{ .k_pool = p, .ks_pool = p + 2 * size, .v_pool = p + 6 * size, .vs_pool = p + 8 * size, .k_idx_pool = p + 12 * size, .ks_idx_pool = p + 14 * size };
    }
    const marks = try a.alloc(u8, 3 * l.state);
    @memset(marks[0..l.state], 7);
    @memset(marks[l.state .. 2 * l.state], 8);
    @memset(marks[2 * l.state ..], 9);
    const base = @intFromPtr(marks.ptr);
    var cps = [_]pref.Checkpoint{ .{ .base = base + l.state, .pos = size - 64 }, .{ .base = base + 2 * l.state, .pos = size - 512 } };
    var slots = [_]pref.SlotPrefix{.{ .points = &cps, .tail_count = 2, .snap = .{ .base = base, .pos = size }, .snap_valid = true }};
    const sp = &slots[0];
    const p0 = try a.alloc(u32, size);
    @memset(p0, 12);
    const p1 = try a.alloc(u32, size);
    @memset(p1, 44);
    try sp.snap_tokens.appendSlice(a, p0);
    try sp.live_tokens.appendSlice(a, p0);
    var eng = .{ .a = a, .cuda = fake{}, .stream = @as(usize, 0), .prefill_chunk = @as(usize, 6144), .prefix = pref.PrefixCache{ .slots = &slots }, .max_seq = @as(usize, size), .num_slots = @as(usize, 1), .mqa_pools = mps[0..1], .mtp = .{ .kv = mps[1] } };
    for (pools, 0..) |*b, i| b.* = @truncate(i * 37);
    const gold = try a.dupe(u8, pools);
    const first = c.choose(sp, 0, p1, 0, true).?;
    var stale = first;
    stale.seed0 += 1;
    try t.expectError(error.BadPrefix, c.apply(&eng, stale));
    try c.apply(&eng, first);
    try t.expectEqualSlices(u32, p0, c.entries[0].tokens.items);
    @memset(pools, 17);
    @memset(marks, 42);
    @memcpy(sp.snap_tokens.items, p1);
    const second = c.choose(sp, 0, p0, 0, true).?;
    stale = second;
    stale.seed1 += 1;
    try t.expectError(error.BadPrefix, c.apply(&eng, stale));
    try c.apply(&eng, second);
    try t.expectEqualSlices(u32, p0, sp.snap_tokens.items);
    try t.expectEqualSlices(u32, p1, c.entries[0].tokens.items);
    try t.expectEqualSlices(u8, gold, pools);
    try t.expectEqual(7, marks[0]);
    try t.expectEqual(0, sp.live_tokens.items.len);
    try t.expectEqual(size - 64, cps[0].pos);
    try t.expectEqual(size - 512, cps[1].pos);
    try t.expectEqual(8, marks[l.state]);
    try t.expectEqual(9, marks[2 * l.state]);
    sp.snap_valid = false;
    p1[size - 33] = 88;
    const third = c.choose(sp, 0, p1, 0, true).?;
    try t.expectEqual(size - 64, third.start_pos);
    try c.apply(&eng, third);
    try t.expectEqual(size - 64, sp.snap_tokens.items.len);
    try t.expectEqual(42, marks[0]);
    try t.expectEqual(17, pools[0]);
    try t.expectEqual(17, pools[pools.len - 4 * 65]);
    try t.expectEqual(gold[pools.len - 1], pools[pools.len - 1]);
    try t.expectEqual(0, c.entries[0].tokens.items.len);
}
