// Modified for Q7 on 2026-12-20.
// Modified for Q5 on 2026-12-20.
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! Per-slot prefix KV/GDP state cache for zero-recompute multi-turn and shared-prompt prefill.
const std = @import("std");
const cuda_api = @import("cuda_api.zig");
const types = @import("cuda_types.zig");
const Allocator = std.mem.Allocator;
const CUdeviceptr = cuda_api.CUdeviceptr;

// Limit the total allocation across slots, including the rolling tail points.
pub fn extraStates(enabled: bool, size: usize, ns: usize, seq: usize, stride: usize) usize {
    if (!enabled or seq == 0 or stride == 0 or ns == 0 or size == 0) return 0;
    const extended = ns == 4 and seq <= 262144;
    // Q56b: 1536 MiB budget on 1M profile yields 13 states/slot (10 full grid + 3 rolling edit tails!)
    const mib: usize = if (extended) 5248 else if (ns == 4 and seq == 1048576) 1536 else 1280;
    const budget = (mib * 1024 * 1024) / size / ns;
    const tails: usize = if (extended) 4 else if (ns == 4 and seq == 1048576) 3 else 1;
    return @min(budget, (seq - 1) / stride + tails);
}

// Leave the final control pair in one scheduler slice, even across a grid line.
// The device still splits every slice into launches of at most stride rows.
pub fn pieceEnd(len: usize, start: usize, stride: usize) usize {
    const end = start + (stride - start % stride);
    return if (len <= end + 1) len else end;
}

// Adaptive interleave slice: aligns to the nearer of `slice` and `grid_stride`
// so active decoding gets short prefill quanta while absolute grid checkpoints
// (`grid_stride`) and the final two-token thinking pair are always preserved.
pub fn relativePieceEnd(len: usize, start: usize, slice: usize, grid_stride: usize) usize {
    if (slice == 0 or slice >= grid_stride) return pieceEnd(len, start, grid_stride);
    const shift = start % grid_stride;
    const take = @min(grid_stride - shift, slice - shift % slice);
    return if (len <= start + take + 1) len else start + take;
}

pub fn pieceEndGrid(len: usize, start: usize, slice: usize, grid_stride: usize) usize {
    if (slice == 0 or slice >= grid_stride) return pieceEnd(len, start, grid_stride);
    const next_s = start + (slice - start % slice);
    const next_g = start + (grid_stride - start % grid_stride);
    const end = @min(next_s, next_g);
    return if (len <= end + 1) len else end;
}

pub const SlotPrefix = struct {
    last_used: u64 = 0,
    // Live token sequence currently reflected in slot's GDP + MQA + MTP caches.
    live_tokens: std.ArrayList(u32) = .empty,
    // Prompt-end checkpoint (saved right after prefill when prompt >= 64 tokens).
    snap_tokens: std.ArrayList(u32) = .empty,
    snap: Checkpoint = .{},
    snap_valid: bool = false,
    // Absolute grid followed by recent boundaries before each no-thinking suffix.
    tail_count: usize = 1,
    points: []Checkpoint = &.{},

    pub fn saved(self: *const SlotPrefix, pos: usize) ?Checkpoint {
        if (!self.snap_valid or pos == 0 or pos > self.snap_tokens.items.len) return null;
        if (pos == self.snap_tokens.items.len) return self.snap;
        for (self.points) |cp| if (cp.pos == pos) return cp;
        return null;
    }

    pub fn discardAfter(self: *SlotPrefix, pos: usize) void {
        for (self.points) |*cp| if (cp.pos > pos) {
            cp.pos = 0;
        };
    }

    pub fn pointFor(self: *SlotPrefix, pos: usize, stride: usize, tail: usize) ?*Checkpoint {
        if (self.points.len == 0 or pos == 0) return null;
        const grids = self.points.len -| self.tail_count;
        if (grids != 0 and stride != 0 and pos % stride == 0) {
            const chunk = pos / stride;
            if (chunk <= grids) return &self.points[chunk - 1];
            // Retain chunk 1, even chunks and the old grid limit; rotate the odd interior slots
            // so long 100K..1M sessions always keep recent grid boundaries within 1 chunk.
            var oldest: ?*Checkpoint = null;
            for (self.points[0..grids], 1..) |*cp, index| {
                if (grids >= 4 and (index == 1 or index % 2 == 0 or index == grids)) continue;
                if (cp.pos == pos) return cp;
                if (oldest == null or cp.pos < oldest.?.pos) oldest = cp;
            }
            return oldest;
        }
        if (pos == tail and grids < self.points.len) {
            var oldest = &self.points[grids];
            for (self.points[grids..]) |*cp| {
                if (cp.pos == pos) return cp;
                if (cp.pos < oldest.pos) oldest = cp;
            }
            return oldest;
        }
        return null;
    }
};

pub const Checkpoint = struct {
    pos: usize = 0,
    base: CUdeviceptr = 0,
};

// Do not change the token stream. Only split the last batch so a recurrent state
// is available before the two control tokens which disappear on a tool return.
pub fn beforeThinkEnd(tokens: []const u32) usize {
    const S = @import("chat.zig").Special;
    if (tokens.len > 2 and tokens[tokens.len - 2] == S.think and tokens[tokens.len - 1] == S.think_end)
        return tokens.len - 2;
    return 0;
}

pub fn nextCount(off: usize, end: usize, chunk: usize, tail: usize, grid: bool) usize {
    const limit = if (off < tail) tail else end;
    const capacity = if (grid) chunk - off % chunk else chunk;
    return @min(limit - off, capacity);
}

fn commonPrefix(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    for (a[0..n], b[0..n], 0..) |x, y, i| if (x != y) return i;
    return n;
}

pub const MatchKind = enum { none, live, snap };

pub const PrefixMatch = struct {
    slot: usize = 0,
    kind: MatchKind = .none,
    matched: usize = 0,
    common: usize = 0,
};

pub const PrefixCache = struct {
    idle_cache: bool = false,
    exact_prompt: bool = false,
    slots: []SlotPrefix = &.{},
    n_gdp: usize = 0,
    s_bytes: usize = 0,
    q_bytes: usize = 0,
    k_bytes: usize = 0,
    v_bytes: usize = 0,
    dim_bytes: usize = 0,

    pub fn init(eng: anytype) !PrefixCache {
        const cfg = &eng.cfg;
        const tp = eng.tp;
        const ns: usize = eng.num_slots;
        const n_gdp = eng.gdp_pools.len;
        const loc_gdp_qk: usize = tp.localGdpQkHeads(cfg);
        const loc_gdp_v: usize = tp.localGdpVHeads(cfg);
        const q_dim: usize = loc_gdp_qk * cfg.gdp.qk_head_dim;
        const k_dim: usize = q_dim * cfg.gdp.num_householder;
        const v_dim: usize = loc_gdp_v * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
        const s_bytes: usize = loc_gdp_qk * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4;
        const q_bytes: usize = q_dim * 3 * 2;
        const k_bytes: usize = k_dim * 3 * 2;
        const v_bytes: usize = v_dim * 3 * 2;
        const dim_bytes: usize = cfg.dim * 2;

        // The non-indexed MTP path only warms a sliding tail. Earlier KV is
        // incomplete there. During prefill only completed prompts are published.
        const enabled = !eng.mtp_enabled or eng.mtp_dsa_indexer_enabled;
        const size = n_gdp * (s_bytes + q_bytes + k_bytes + v_bytes) + dim_bytes;
        const count = extraStates(enabled, size, ns, eng.max_seq, eng.prefill_chunk);
        const slots = try eng.a.alloc(SlotPrefix, ns);
        @memset(slots, .{});
        errdefer {
            for (slots) |*sp| if (sp.points.len != 0) eng.a.free(sp.points);
            eng.a.free(slots);
        }
        for (slots) |*sp| {
            const base = try eng.trackAlloc(size * (count + 1));
            sp.snap.base = base;
            if (ns == 4 and eng.max_seq <= 262144 and count >= 4) sp.tail_count = 4;
            if (ns == 4 and eng.max_seq >= 524288 and count >= 8) {
                var tc: usize = 3;
                if (std.c.getenv("TF_M5_TAIL_POINTS")) |raw| {
                    if (std.fmt.parseInt(usize, std.mem.span(raw), 10)) |v| {
                        tc = @min(@max(v, 1), 4);
                    } else |_| {}
                }
                sp.tail_count = @min(tc, count -| 1);
            }
            if (count != 0) {
                sp.points = try eng.a.alloc(Checkpoint, count);
                for (sp.points, 1..) |*cp, i| cp.* = .{ .base = base + size * i };
            }
        }
        std.debug.print("[Prefix] extra_states_per_slot={d} extra_bytes={d} stride={d}\n", .{ count, size * count * ns, eng.prefill_chunk });
        return .{
            .slots = slots,
            .n_gdp = n_gdp,
            .s_bytes = s_bytes,
            .q_bytes = q_bytes,
            .k_bytes = k_bytes,
            .v_bytes = v_bytes,
            .dim_bytes = dim_bytes,
        };
    }

    pub fn layerBytes(self: *const PrefixCache) usize {
        return self.s_bytes + self.q_bytes + self.k_bytes + self.v_bytes;
    }

    pub fn deinit(self: *PrefixCache, a: Allocator) void {
        for (self.slots) |*sp| {
            sp.live_tokens.deinit(a);
            sp.snap_tokens.deinit(a);
            if (sp.points.len != 0) a.free(sp.points);
        }
        if (self.slots.len > 0) a.free(self.slots);
        self.slots = &.{};
    }

    /// Only published checkpoints can restore the recurrent state. A matching
    /// KV prefix on its own is insufficient. Full replay needs the final hidden state.
    pub fn findBestIdle(self: *const PrefixCache, idle_mask: []const bool, prompt: []const u32) ?PrefixMatch {
        if (prompt.len == 0) return null;
        var best: ?PrefixMatch = null;
        var best_empty: ?usize = null;
        var transient: ?usize = null;
        for (self.slots, 0..) |*sp, sl| {
            if (!idle_mask[sl]) continue;
            const live = sp.live_tokens.items;
            const cached = sp.snap_tokens.items;
            if (self.idle_cache and @max(live.len, cached.len) < 4096 and
                (transient == null or sp.last_used < self.slots[transient.?].last_used)) transient = sl;
            const common_live = commonPrefix(live, prompt);
            const common_snap = if (sp.snap_valid) commonPrefix(cached, prompt) else 0;
            var m = PrefixMatch{ .slot = sl, .common = @max(common_live, common_snap) };
            if (live.len > 0 and live.len < prompt.len and common_live == live.len) {
                m.kind = .live;
                m.matched = live.len;
            }
            if (common_snap > 0) {
                if (common_snap == cached.len and (cached.len < prompt.len or self.exact_prompt) and cached.len > m.matched) {
                    m.kind = .snap;
                    m.matched = cached.len;
                }
                for (sp.points) |cp| {
                    if (cp.pos > m.matched and cp.pos <= common_snap and cp.pos < prompt.len) {
                        m.kind = .snap;
                        m.matched = cp.pos;
                    }
                }
            }
            // A common prefix without a restorable state saves no computation.
            // Choosing it evicts a recent conversation on every cold sibling.
            if (best) |prev| {
                const older = sp.last_used < self.slots[prev.slot].last_used;
                const wins_tie = if (m.matched == 0 or m.common == prev.common)
                    older
                else
                    m.common > prev.common;
                if (m.matched > prev.matched or (m.matched == prev.matched and wins_tie)) best = m;
            } else best = m;
            if (best_empty == null and live.len == 0 and !sp.snap_valid) best_empty = sl;
        }
        if (best) |b| {
            if (self.idle_cache) {
                if (b.matched == 0) {
                    if (best_empty) |sl| return .{ .slot = sl };
                    if (transient) |sl| return .{ .slot = sl };
                }
                // A branch can use this checkpoint now. prepareRetired preserves
                // the longer conversation before the first destructive prefill.
                if (b.matched >= 4096 and self.slots[b.slot].snap_tokens.items.len >= @import("retire.zig").minimum and
                    self.slots[b.slot].snap_tokens.items.len <= @import("retire.zig").limit) return b;
            }
            // Do not evict a longer history for a separate branch sharing
            // only its initial instructions. Keep real continuations in place.
            if (best_empty) |es| {
                const sp = &self.slots[b.slot];
                const previous = sp.snap_tokens.items;
                if (b.kind == .none or (b.kind == .snap and b.matched < previous.len and
                    b.matched != beforeThinkEnd(previous) and
                    !(b.matched >= 4096 and previous.len - b.matched <= 512))) return .{ .slot = es };
            }
        }
        return best;
    }

    // One contiguous allocation per slot. Each point stores all GDP and conv
    // state, plus the hidden vector needed by MTP at the first new position.
    fn transfer(self: *PrefixCache, eng: anytype, slot: usize, cp: Checkpoint, comptime restore: bool) !CUdeviceptr {
        var ptr = cp.base;
        for (eng.gdp_pools) |gp| {
            inline for (.{ gp.s_pool, gp.q_conv_pool, gp.k_conv_pool, gp.v_conv_pool }, .{ self.s_bytes, self.q_bytes, self.k_bytes, self.v_bytes }) |pool, size| {
                const addr = pool + slot * size;
                if (restore) {
                    try eng.cuda.dtodAsync(addr, ptr, size, eng.stream);
                } else {
                    try eng.cuda.dtodAsync(ptr, addr, size, eng.stream);
                }
                ptr += size;
            }
        }
        return ptr;
    }

    pub fn savePoint(self: *PrefixCache, eng: anytype, slot: usize, cp: *Checkpoint, pos: usize, last_h: CUdeviceptr) !void {
        const h = try self.transfer(eng, slot, cp.*, false);
        try eng.cuda.dtodAsync(h, last_h, self.dim_bytes, eng.stream);
        cp.pos = pos;
    }

    pub fn savePromptSnap(self: *PrefixCache, eng: anytype, slot: usize, prompt: []const u32, last_h: CUdeviceptr) !void {
        const sp = &self.slots[slot];
        sp.snap_valid = false;
        if (prompt.len < 64 and !self.exact_prompt) return;
        try self.savePoint(eng, slot, &sp.snap, prompt.len, last_h);
        sp.snap_tokens.clearRetainingCapacity();
        try sp.snap_tokens.appendSlice(eng.a, prompt);
        // Published only after KV warmup, sampling and the health check.
    }

    pub fn restorePromptSnap(self: *PrefixCache, eng: anytype, slot: usize, pos: usize) !CUdeviceptr {
        const sp = &self.slots[slot];
        const cp = sp.saved(pos) orelse return error.BadPrefix;
        return self.transfer(eng, slot, cp, true);
    }

    pub fn setLivePrompt(self: *PrefixCache, a: Allocator, slot: usize, prompt: []const u32) !void {
        const sp = &self.slots[slot];
        sp.live_tokens.clearRetainingCapacity();
        try sp.live_tokens.appendSlice(a, prompt);
    }

    pub fn appendLiveToken(self: *PrefixCache, a: Allocator, slot: usize, tok: u32) void {
        if (self.slots[slot].live_tokens.items.len == 0) return;
        self.slots[slot].live_tokens.append(a, tok) catch self.slots[slot].live_tokens.clearRetainingCapacity();
    }

    pub fn invalidateSlot(self: *PrefixCache, slot: usize) void {
        self.slots[slot].live_tokens.clearRetainingCapacity();
        self.slots[slot].snap_valid = false;
        self.slots[slot].discardAfter(0);
        self.slots[slot].snap_tokens.clearRetainingCapacity();
    }
};

/// Rank 1 keeps unfinished prompts separate from published slot snapshots.
pub const PromptReceiver = struct {
    tokens: std.ArrayList(u32) = .empty,

    pub fn prepare(self: *PromptReceiver, a: Allocator, slot: *const SlotPrefix, kind: MatchKind, start: usize, count: usize) ![]u32 {
        if (count == 0 or start > count or (kind == .none) != (start == 0)) return error.BadPrefix;
        const continuing = kind == .live and self.tokens.items.len != 0;
        if (continuing) {
            if (self.tokens.items.len != start) return error.BadPrefix;
        } else {
            const cached: []const u32 = switch (kind) {
                .none => &.{},
                .live => slot.live_tokens.items,
                .snap => if (slot.saved(start) != null) slot.snap_tokens.items[0..start] else return error.BadPrefix,
            };
            if (cached.len != start) return error.BadPrefix;
            self.tokens.clearRetainingCapacity();
            try self.tokens.appendSlice(a, cached);
        }
        try self.tokens.resize(a, count);
        return self.tokens.items[start..];
    }

    pub fn check(self: *const PromptReceiver, start: usize, tag: u64) !void {
        if (prefixTag(self.tokens.items, start) != tag) return error.BadPrefix;
    }
};

pub fn prefixTag(tokens: []const u32, start: usize) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens[0..start]));
}

test "TP prompt deltas survive interleaved chunks, exact reuse, cancellation and stale prefixes" {
    const a = std.testing.allocator;
    var x: PromptReceiver = .{};
    var y: PromptReceiver = .{};
    defer x.tokens.deinit(a);
    defer y.tokens.deinit(a);
    var slot: SlotPrefix = .{};
    defer slot.snap_tokens.deinit(a);
    defer slot.live_tokens.deinit(a);
    const prompt = [_]u32{ 1, 2, 3, 4, 5 };
    @memcpy(try x.prepare(a, &slot, .none, 0, 3), prompt[0..3]);
    @memcpy(try y.prepare(a, &slot, .none, 0, 2), prompt[3..]);
    try std.testing.expectError(error.BadPrefix, x.prepare(a, &slot, .live, 2, 5));
    @memcpy(try x.prepare(a, &slot, .live, 3, 5), prompt[3..]);
    try x.check(3, prefixTag(&prompt, 3));
    try std.testing.expectError(error.BadPrefix, x.check(3, prefixTag(&.{ 1, 9, 3 }, 3)));
    try std.testing.expectEqualSlices(u32, &prompt, x.tokens.items);
    try std.testing.expectEqualSlices(u32, prompt[3..], y.tokens.items);
    @memcpy(try y.prepare(a, &slot, .none, 0, 1), prompt[0..1]);
    try std.testing.expectEqualSlices(u32, prompt[0..1], y.tokens.items);
    try slot.snap_tokens.appendSlice(a, &prompt);
    try std.testing.expectError(error.BadPrefix, x.prepare(a, &slot, .snap, 5, 5));
    slot.snap_valid = true;
    try std.testing.expectEqual(0, (try x.prepare(a, &slot, .snap, 5, 5)).len);
    try x.check(5, prefixTag(&prompt, 5));
    x.tokens.clearRetainingCapacity();
    try slot.live_tokens.appendSlice(a, prompt[0..4]);
    @memcpy(try x.prepare(a, &slot, .live, 4, 5), prompt[4..]);
    try std.testing.expectEqualSlices(u32, &prompt, x.tokens.items);
}

test "branching histories stay in separate slots while real tool returns keep the original" {
    const S = @import("chat.zig").Special;
    const a = std.testing.allocator;
    var slots: [2]SlotPrefix = @splat(.{});
    var cache = PrefixCache{ .slots = &slots, .exact_prompt = true };
    var p = [_]Checkpoint{ .{ .pos = 3 }, .{ .pos = 4 } };
    slots[0].points = &p;
    const x = [_]u32{ 1, 2, 3, 10, S.think, S.think_end };
    const y = [_]u32{ 1, 2, 3, 20, S.think, S.think_end };
    const idle = &.{ true, true };
    try slots[0].snap_tokens.appendSlice(a, &x);
    defer slots[0].snap_tokens.deinit(a);
    slots[0].snap_valid = true;
    slots[0].last_used = 2;
    try std.testing.expectEqual(1, cache.findBestIdle(idle, &y).?.slot);
    const tool = cache.findBestIdle(idle, &.{ 1, 2, 3, 10, 90 }).?;
    try std.testing.expectEqual(0, tool.slot);
    try std.testing.expectEqual(4, tool.matched);
    try slots[1].snap_tokens.appendSlice(a, &y);
    defer slots[1].snap_tokens.deinit(a);
    slots[1].snap_valid = true;
    slots[1].last_used = 1;
    var q = p;
    slots[1].points = &q;
    try std.testing.expectEqual(0, cache.findBestIdle(idle, &x).?.slot);
    try std.testing.expectEqual(1, cache.findBestIdle(idle, &y).?.slot);
    try std.testing.expectEqual(1, cache.findBestIdle(idle, &.{ 1, 2, 3, 30 }).?.slot);
    try std.testing.expectEqual(1, cache.findBestIdle(&.{ false, true }, &x).?.slot);
    try std.testing.expect(cache.findBestIdle(&.{ false, false }, &x) == null);
}

test "partial slices maintain absolute grid and keep final thinking pair together" {
    try std.testing.expectEqual(22, extraStates(true, 29604864, 2, 262144, 12288));
    for (3..100) |len| {
        for (0..len - 2) |initial| {
            var start = initial;
            while (start < len) {
                const end = pieceEnd(len, start, 8);
                try std.testing.expect(end > start and end <= len);
                if (end < len) try std.testing.expect(end % 8 == 0 and end <= len - 2);
                while (start < end) {
                    const n = nextCount(start, end, 8, if (end == len) len - 2 else 0, true);
                    try std.testing.expect(n > 0 and n <= 8);
                    start += n;
                }
            }
        }
    }
}

test "cold siblings with a shared header evict stale histories before new ones" {
    const a = std.testing.allocator;
    var slots: [4]SlotPrefix = @splat(.{});
    defer for (&slots) |*slot| slot.snap_tokens.deinit(a);
    const cache = PrefixCache{ .slots = &slots, .exact_prompt = true };
    for (&slots, 0..) |*slot, i| {
        try slot.snap_tokens.appendSlice(a, &.{ 1, 2, 99, @intCast(i) });
        slot.snap_valid = true;
        slot.last_used = i + 1;
    }
    const idle: [4]bool = @splat(true);
    for (0..4) |i| {
        const prompt = [_]u32{ 1, 2, 3, 4, @intCast(i) };
        const pick = cache.findBestIdle(&idle, &prompt).?;
        try std.testing.expectEqual(i, pick.slot);
        try std.testing.expectEqual(0, pick.matched);
        slots[i].snap_tokens.clearRetainingCapacity();
        try slots[i].snap_tokens.appendSlice(a, &prompt);
        slots[i].last_used = i + 5;
    }
    for (0..4) |i| {
        const reply = [_]u32{ 1, 2, 3, 4, @intCast(i), 42 };
        const hit = cache.findBestIdle(&idle, &reply).?;
        try std.testing.expectEqual(i, hit.slot);
        try std.testing.expectEqual(5, hit.matched);
    }
    try std.testing.expectEqual(1, cache.findBestIdle(&.{ false, true, true, true }, &.{ 1, 2, 3, 4, 0 }).?.slot);
}

test "adaptive active-decode slice preserves grid checkpoints and final thinking pair" {
    // Test both exact divisor (slice=4, grid=12) and non-divisor (slice=5, grid=12).
    for ([_]usize{ 4, 5, 12, 0 }) |slice| {
        for (3..40) |len| {
            for (0..len - 2) |initial| {
                var start = initial;
                var hit_grid: usize = 0;
                while (start < len) {
                    const end = pieceEndGrid(len, start, slice, 12);
                    try std.testing.expect(end > start and end <= len);
                    if (end < len) {
                        try std.testing.expect(end <= len - 2);
                        if (slice != 0 and slice < 12) {
                            try std.testing.expect(end % slice == 0 or end % 12 == 0);
                        } else {
                            try std.testing.expect(end % 12 == 0);
                        }
                    }
                    if (end % 12 == 0 and end < len) hit_grid += 1;
                    while (start < end) {
                        const n = nextCount(start, end, 12, if (end == len) len - 2 else 0, true);
                        try std.testing.expect(n > 0 and n <= 12);
                        start += n;
                    }
                }
                // Every interior multiple of 12 (up to len - 2) must be landed on cleanly.
                var want: usize = 0;
                var g: usize = ((initial / 12) + 1) * 12;
                while (g + 1 < len) : (g += 12) want += 1;
                try std.testing.expectEqual(want, hit_grid);
            }
        }
    }
}

test "2 idle slots with a common header but no restorable tokens" {
    const a = std.testing.allocator;
    var slots: [2]SlotPrefix = @splat(.{});
    defer for (&slots) |*s| s.snap_tokens.deinit(a);
    const cache = PrefixCache{ .slots = &slots, .exact_prompt = true };
    const idle = &.{ true, true };
    var older: [100]u32 = @splat(35);
    older[0] = 1;
    var recent: [100]u32 = @splat(32);
    recent[0] = 1;
    var cold = recent;
    cold[75] = 36;
    try slots[0].snap_tokens.appendSlice(a, &older);
    try slots[1].snap_tokens.appendSlice(a, &recent);
    for (&slots, 0..) |*s, i| {
        s.snap_valid = true;
        s.last_used = i + 1;
    }
    const pick = cache.findBestIdle(idle, &cold).?;
    const victim = &slots[pick.slot];
    victim.snap_tokens.clearRetainingCapacity();
    try victim.snap_tokens.appendSlice(a, &cold);
    victim.last_used = 3;
    const hit = cache.findBestIdle(idle, &recent).?;
    std.debug.print("victim={d} reused={d} next_hit={d}/100\n", .{ pick.slot, pick.matched, hit.matched });
    try std.testing.expectEqual(0, pick.matched);
    try std.testing.expectEqual(100, hit.matched);
}

test "Q5 bounded grid spans the full 256k slot, rolling tool tails never alias grid" {
    const t = std.testing;
    const count = extraStates(true, 29604864, 4, 262144, 6144);
    try t.expectEqual(46, count);
    try t.expect(count * 29604864 * 4 <= 5248 * 1024 * 1024);
    var points: [46]Checkpoint = @splat(.{});
    var slot = SlotPrefix{ .points = &points, .tail_count = 4 };
    for (1..43) |i| slot.pointFor(i * 6144, 6144, 0).?.pos = i * 6144;
    for (0..10) |i| {
        const pos = 260000 + i;
        slot.pointFor(pos, 6144, pos).?.pos = pos;
    }
    for (1..43) |i| try t.expectEqual(i * 6144, points[i - 1].pos);
    for (points[42..]) |point| try t.expect(point.pos >= 260006 and point.pos <= 260009);
    slot.discardAfter(125000);
    for (points) |point| try t.expect(point.pos <= 125000);
    try t.expect(slot.pointFor(130000, 6144, 0) == null);
    // Chunk 43 (> 42 grids) rotates an expendable odd grid slot rather than giving up!
    const rot = slot.pointFor(43 * 6144, 6144, 0).?;
    rot.pos = 43 * 6144;
    try t.expectEqual(@as(usize, 43 * 6144), slot.pointFor(43 * 6144, 6144, 0).?.pos);
    try t.expectEqual(0, extraStates(false, 29604864, 4, 262144, 6144));
}

// Save a recent state before a mutable end of prompt. Avoid extra splits on
// very short increments, or if the last piece already starts close enough.
pub fn tailGuard(end: usize, start: usize, tail: usize, mode: u8) usize {
    if (mode == 0 or end < 4096) return 0;
    const gap: usize = if (mode == 1) 320 else 96;
    const before = if (tail > 0) tail else end;
    if (before -| start < gap + 128) return 0;
    return before - gap;
}

test "Q6 tail anchor never cuts controls or loops across a grid line" {
    const t = std.testing;
    try t.expectEqual(0, tailGuard(8000, 0, 7998, 0));
    try t.expectEqual(0, tailGuard(124000, 123900, 123998, 1));
    try t.expectEqual(123678, tailGuard(124000, 122900, 123998, 1));
    for ([_]usize{ 6144, 12288 }) |stride| {
        for (0..700) |delta| {
            const len = stride * 10 + delta;
            const tail = len - 2;
            var off = stride * 10 - 1024;
            const guard = tailGuard(len, off, tail, 1);
            var anchors: usize = 0;
            while (off < len) {
                const mark = if (off < guard) guard else tail;
                const count = nextCount(off, len, stride, mark, true);
                try t.expect(count >= 1 and count <= stride);
                off += count;
                if (off == tail or off == guard) anchors += 1;
            }
            try t.expectEqual(len, off);
            try t.expectEqual(2, anchors);
        }
    }
}

// 3 keeps the exact pre-control cut, 4 and 5 fuse the final pair into prefill.
// Align relative to the beginning of the CUDA batch, not to the start of the slot.
pub fn internalAnchor(mode: u8, rows: usize) usize {
    if (mode < 3 or rows < 128) return 0;
    const distance: usize = if (mode == 5 and rows >= 448) 320 else 64;
    return (rows - distance) / 16 * 16;
}

test "Q7 complete WY marks with no uninitialised convolution rows" {
    const t = std.testing;
    for (0..12289) |n| {
        for ([_]u8{ 0, 1, 2, 3, 4, 5 }) |mode| {
            const pos = internalAnchor(mode, n);
            if (n < 128 or mode < 3) {
                try t.expectEqual(0, pos);
                continue;
            }
            try t.expect(pos >= 16 and pos % 16 == 0 and pos < n);
            try t.expect(n - pos >= 64 and n - pos < 336);
        }
    }
}

test "Q7 near-tail edit restores a long checkpoint even with a free slot" {
    const t = std.testing;
    var slots: [2]SlotPrefix = @splat(.{});
    defer slots[0].snap_tokens.deinit(t.allocator);
    const cache = PrefixCache{ .slots = &slots };
    var points = [_]Checkpoint{.{ .pos = 4936 }};
    slots[0].points = &points;
    slots[0].snap_valid = true;
    var data: [5000]u32 = @splat(177);
    try slots[0].snap_tokens.appendSlice(t.allocator, &data);
    data[4967] = 4;
    const result = cache.findBestIdle(&.{ true, true }, &data).?;
    try t.expectEqual(0, result.slot);
    try t.expectEqual(4936, result.matched);
    data[100] = 25;
    try t.expectEqual(1, cache.findBestIdle(&.{ true, true }, &data).?.slot);
}

test "Q56b keeps 10 full grid points plus 3 rolling suffix edit boundaries" {
    var marks: [13]Checkpoint = @splat(.{});
    var sp = SlotPrefix{ .points = &marks, .tail_count = 3 };
    sp.pointFor(8176, 12256, 8176).?.pos = 8176;
    sp.pointFor(8178, 12256, 8178).?.pos = 8178;
    sp.pointFor(8180, 12256, 8180).?.pos = 8180;
    try std.testing.expectEqual(@as(usize, 8176), marks[10].pos);
    try std.testing.expectEqual(@as(usize, 8178), marks[11].pos);
    try std.testing.expectEqual(@as(usize, 8180), marks[12].pos);
    try std.testing.expect(sp.pointFor(12256, 12256, 0).? == &marks[0]);
    try std.testing.expect(sp.pointFor(122560, 12256, 0).? == &marks[9]);
}
