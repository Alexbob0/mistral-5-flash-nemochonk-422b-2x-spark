//! Dynamic shared 1M KV pool manager across 4 active lanes (Q42).
//! Allocates a single contiguous `max_seq` (1,048,576) token pool per attention layer
//! on both TP ranks (no KV sharding, no RoCE staging) and dynamically partitions it
//! into 4 non-overlapping contiguous slot regions `[base[s], base[s] + cap[s])`.
//!
//! Default idle layout: 4 x 262,144 tokens (zero movement for all <=262K traffic).
//! When a request exceeds its slot's current cap (up to full 1,048,576 tokens),
//! idle slots are evicted LRU if needed and kept slots are compacted via GPU dtodAsync
//! using `dsa_scores` (256 MiB scratch, 0 extra VRAM) in lockstep across both TP ranks.
const std = @import("std");
const Addr = @import("cuda_api.zig").CUdeviceptr;

pub const granularity: u32 = 16_384;
pub const max_slots: usize = 4;

pub const RebalanceWire = extern struct {
    new_base: [max_slots]u32 = @splat(0),
    new_cap: [max_slots]u32 = @splat(0),
    keep: [max_slots]u32 = @splat(0),
};

pub const KvPool = struct {
    enabled: bool = false,
    total_tokens: u32 = 0,
    max_seq: u32 = 0,
    num_slots: usize = 0,
    base: [max_slots]u32 = @splat(0),
    cap: [max_slots]u32 = @splat(0),

    pub fn init(enabled: bool, max_seq: u32, num_slots: u32) !KvPool {
        if (num_slots == 0 or num_slots > max_slots) return error.InvalidSlotCount;
        var p = KvPool{
            .enabled = enabled,
            .max_seq = max_seq,
            .num_slots = num_slots,
        };
        if (!enabled) {
            p.total_tokens = max_seq * num_slots;
            for (0..num_slots) |i| {
                p.base[i] = @as(u32, @intCast(i)) * max_seq;
                p.cap[i] = max_seq;
            }
            return p;
        }
        if (num_slots != max_slots) return error.UnsupportedSharedKvConfig;
        if (max_seq < max_slots * granularity or (max_seq % (max_slots * granularity)) != 0)
            return error.UnsupportedSharedKvConfig;
        p.total_tokens = max_seq;
        const share: u32 = max_seq / @as(u32, max_slots);
        for (0..max_slots) |i| {
            p.base[i] = @as(u32, @intCast(i)) * share;
            p.cap[i] = share;
        }
        return p;
    }

    pub fn alignUp(n: usize) u32 {
        if (n == 0) return granularity;
        const g: usize = granularity;
        return @intCast(((n + g - 1) / g) * g);
    }

    /// Encodes a logical slot index for CUDA MQA/DSA/MTP KV kernels.
    /// Legacy mode: returns `slot` (>= 0) -> kernel computes `slot * max_seq`.
    /// Shared mode: returns `-1 - base[slot]` (< 0) -> kernel computes `-(sl + 1) == base[slot]`.
    pub fn slotArg(self: *const KvPool, slot: i32) i32 {
        if (!self.enabled) return slot;
        const idx: usize = @intCast(slot);
        return -1 - @as(i32, @intCast(self.base[idx]));
    }

    pub fn mapSlots(self: *const KvPool, dst: []i32, src: []const i32) void {
        std.debug.assert(dst.len == src.len);
        if (!self.enabled) {
            @memcpy(dst, src);
            return;
        }
        for (src, 0..) |s, i| {
            dst[i] = -1 - @as(i32, @intCast(self.base[@intCast(s)]));
        }
    }

    pub fn slotBase(self: *const KvPool, slot: usize) usize {
        return self.base[slot];
    }

    pub fn slotCap(self: *const KvPool, slot: usize) usize {
        return self.cap[slot];
    }

    pub fn poolTokens(self: *const KvPool) u64 {
        return self.total_tokens;
    }

    /// Returns true if a new request needing `need_tokens` (unaligned prompt_len + 1)
    /// can fit alongside all currently active slots.
    pub fn canAdmit(self: *const KvPool, active_min: [max_slots]u32, need_tokens: usize) bool {
        if (!self.enabled) return need_tokens <= self.max_seq;
        if (need_tokens > self.total_tokens) return false;
        const need = @min(self.total_tokens, alignUp(need_tokens));
        var sum: u64 = need;
        for (active_min) |m| sum += m;
        return sum <= self.total_tokens;
    }

    /// Plans a dynamic repartition of the shared KV pool so `target_slot` has at least
    /// `target_min` (and up to `target_want`) contiguous tokens while preserving all other
    /// active slots' live tokens (`active_used`) and as many LRU idle prefixes as fit.
    /// Returns `null` if the current partition already satisfies `target_min` and all active needs.
    pub fn plan(
        self: *const KvPool,
        active_mask: [max_slots]bool,
        active_used: [max_slots]u32,
        active_min: [max_slots]u32,
        idle_used: [max_slots]u32,
        idle_lru: [max_slots]u64,
        target_slot: usize,
        target_keep: u32,
        target_min: u32,
        target_want: u32,
    ) !?RebalanceWire {
        if (!self.enabled) return null;
        if (target_slot >= max_slots) return error.InvalidSlotCount;
        const t_min: u32 = @min(self.total_tokens, alignUp(@max(target_keep, target_min)));
        const t_want: u32 = @min(self.total_tokens, @max(t_min, alignUp(target_want)));

        // Fast path: current layout already satisfies target_min and every active slot's min.
        var ok = self.cap[target_slot] >= t_min;
        if (ok) {
            for (0..max_slots) |i| {
                if (active_mask[i] and self.cap[i] < active_min[i]) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) return null;

        var req_cap: [max_slots]u32 = @splat(0);
        var keep: [max_slots]u32 = @splat(0);

        // 1. Reserve mandatory minimum for all active slots (including target).
        var active_sum: u64 = 0;
        for (0..max_slots) |i| {
            if (i == target_slot) {
                req_cap[i] = t_min;
                keep[i] = target_keep;
                active_sum += req_cap[i];
            } else if (active_mask[i]) {
                req_cap[i] = @min(self.total_tokens, alignUp(@max(active_used[i], active_min[i])));
                keep[i] = active_used[i];
                active_sum += req_cap[i];
            }
        }
        if (active_sum > self.total_tokens) return error.PoolFull;

        // 2. Give target_slot up to its desired `t_want` from remaining pool headroom.
        if (t_want > req_cap[target_slot]) {
            const room: u32 = @intCast(self.total_tokens - active_sum);
            const extra = @min(t_want - req_cap[target_slot], room);
            req_cap[target_slot] += extra;
            active_sum += extra;
        }

        // 3. Keep cached idle prefixes (most recently used first) if they fit in remaining room.
        var used_sum: u64 = active_sum;
        var idle_order: [max_slots]usize = .{ 0, 1, 2, 3 };
        // Sort descending by idle_lru (keep MRU idle prefixes, evict LRU first).
        for (0..max_slots) |i| {
            for (i + 1..max_slots) |j| {
                if (idle_lru[idle_order[j]] > idle_lru[idle_order[i]]) {
                    const tmp = idle_order[i];
                    idle_order[i] = idle_order[j];
                    idle_order[j] = tmp;
                }
            }
        }
        for (idle_order) |i| {
            if (i == target_slot or active_mask[i]) continue;
            if (idle_used[i] == 0) continue;
            const need = alignUp(idle_used[i]);
            if (used_sum + need <= self.total_tokens) {
                req_cap[i] = need;
                keep[i] = idle_used[i];
                used_sum += need;
            }
        }

        // 4. Distribute any leftover granularity blocks fairly:
        //    first to empty/idle slots (so future concurrent requests start without rebalancing),
        //    then to active slots up to max_seq.
        var rem: u32 = @intCast(self.total_tokens - used_sum);
        while (rem >= granularity) {
            var gave = false;
            // Give active slots headroom first if they are below 262K (or target below t_want).
            for (0..max_slots) |i| {
                if (rem < granularity) break;
                if ((i == target_slot or active_mask[i]) and req_cap[i] < self.total_tokens) {
                    req_cap[i] += granularity;
                    rem -= granularity;
                    gave = true;
                }
            }
            // Also give non-active slots headroom if active slots are already full.
            if (!gave) {
                for (0..max_slots) |i| {
                    if (rem < granularity) break;
                    if (req_cap[i] < self.total_tokens) {
                        req_cap[i] += granularity;
                        rem -= granularity;
                        gave = true;
                    }
                }
            }
            if (!gave) break;
        }

        // 5. Pack non-zero slots contiguously from 0, preserving ascending order of old `base`
        //    among slots with `keep > 0` to minimize movement.
        var order: [max_slots]usize = .{ 0, 1, 2, 3 };
        for (0..max_slots) |i| {
            for (i + 1..max_slots) |j| {
                const a = order[i];
                const b = order[j];
                const a_key: u64 = if (keep[a] > 0) self.base[a] else (1 << 32) + a;
                const b_key: u64 = if (keep[b] > 0) self.base[b] else (1 << 32) + b;
                if (b_key < a_key) {
                    order[i] = b;
                    order[j] = a;
                }
            }
        }
        var w = RebalanceWire{ .new_cap = req_cap, .keep = keep };
        var cursor: u32 = 0;
        for (order) |s| {
            if (w.new_cap[s] == 0) {
                w.new_base[s] = 0;
                continue;
            }
            w.new_base[s] = cursor;
            cursor += w.new_cap[s];
        }
        try self.validateWire(w);
        return w;
    }

    pub fn validateWire(self: *const KvPool, w: RebalanceWire) !void {
        if (!self.enabled) return error.UnsupportedSharedKvConfig;
        var total_cap: u64 = 0;
        for (0..max_slots) |i| {
            if (w.new_cap[i] % granularity != 0 or w.new_base[i] % granularity != 0) return error.InvalidRebalance;
            if (w.keep[i] > self.cap[i] or w.keep[i] > w.new_cap[i]) return error.InvalidRebalance;
            if (@as(u64, w.new_base[i]) + w.new_cap[i] > self.total_tokens) return error.InvalidRebalance;
            total_cap += w.new_cap[i];
            if (w.new_cap[i] == 0) continue;
            for (i + 1..max_slots) |j| {
                if (w.new_cap[j] == 0) continue;
                const a0 = w.new_base[i];
                const a1 = a0 + w.new_cap[i];
                const b0 = w.new_base[j];
                const b1 = b0 + w.new_cap[j];
                if (a0 < b1 and b0 < a1) return error.InvalidRebalance;
            }
        }
        if (total_cap > self.total_tokens) return error.InvalidRebalance;
    }

    fn relocatePool(self: *const KvPool, eng: anytype, mp: anytype, w: RebalanceWire, scratch: Addr) !void {
        const hd: usize = eng.cfg.head_dim;
        const idx: usize = eng.cfg.dsa.head_dim;
        const arrs = [_]Addr{ mp.k_pool, mp.ks_pool, mp.v_pool, mp.vs_pool, mp.k_idx_pool, mp.ks_idx_pool };
        const widths = [_]usize{ hd, 4, hd, 4, idx, 4 };
        for (arrs, widths) |arr, width| {
            if (arr == 0) continue;
            // Stage 1: copy all moved slots into scratch at their destination offsets (guaranteed non-overlapping!).
            for (0..max_slots) |s| {
                if (w.keep[s] == 0 or w.new_base[s] == self.base[s]) continue;
                const src = arr + @as(usize, self.base[s]) * width;
                const tmp = scratch + @as(usize, w.new_base[s]) * width;
                try eng.cuda.dtodAsync(tmp, src, @as(usize, w.keep[s]) * width, eng.stream);
            }
            // Stage 2: copy back from scratch to final destinations in the KV pool array.
            for (0..max_slots) |s| {
                if (w.keep[s] == 0 or w.new_base[s] == self.base[s]) continue;
                const tmp = scratch + @as(usize, w.new_base[s]) * width;
                const dst = arr + @as(usize, w.new_base[s]) * width;
                try eng.cuda.dtodAsync(dst, tmp, @as(usize, w.keep[s]) * width, eng.stream);
            }
        }
    }

    pub fn applyGpu(self: *KvPool, eng: anytype, w: RebalanceWire) !void {
        try self.validateWire(w);
        // Require scratch (dsa_scores) >= total_tokens * head_dim (256 MiB for 1M * 256).
        const scratch_bytes = @as(usize, eng.options.tile) * @as(usize, eng.max_seq) * 4;
        const need_scratch = @as(usize, self.total_tokens) * @as(usize, eng.cfg.head_dim);
        var any_move = false;
        for (0..max_slots) |s| {
            if (w.keep[s] > 0 and w.new_base[s] != self.base[s]) any_move = true;
        }
        if (any_move) {
            if (eng.dsa_scores == 0 or scratch_bytes < need_scratch) return error.ScratchTooSmall;
            for (eng.mqa_pools) |mp| {
                if (mp.k_pool == 0) continue;
                try self.relocatePool(eng, mp, w, eng.dsa_scores);
            }
            if (eng.mtp_enabled and eng.mtp.kv.k_pool != 0) {
                try self.relocatePool(eng, eng.mtp.kv, w, eng.dsa_scores);
            }
        }
        // Keep prefix metadata strictly consistent with what survived in KV on both ranks!
        for (0..max_slots) |s| {
            if (s >= eng.prefix.slots.len) break;
            if (w.keep[s] == 0) {
                if (w.new_base[s] != self.base[s] or w.new_cap[s] == 0 or
                    eng.prefix.slots[s].live_tokens.items.len > w.new_cap[s] or
                    eng.prefix.slots[s].snap_tokens.items.len > w.new_cap[s])
                {
                    eng.prefix.invalidateSlot(s);
                }
            } else {
                eng.prefix.slots[s].discardAfter(w.keep[s]);
            }
        }
        self.base = w.new_base;
        self.cap = w.new_cap;
    }
};

test "init shared 1M pool and slotArg encoding" {
    const t = std.testing;
    const p = try KvPool.init(true, 1_048_576, 4);
    try t.expectEqual(@as(u32, 1_048_576), p.total_tokens);
    try t.expectEqual([4]u32{ 0, 262_144, 524_288, 786_432 }, p.base);
    try t.expectEqual([4]u32{ 262_144, 262_144, 262_144, 262_144 }, p.cap);
    try t.expectEqual(@as(i32, -1), p.slotArg(0));
    try t.expectEqual(@as(i32, -262_145), p.slotArg(1));
    try t.expectEqual(@as(i32, -524_289), p.slotArg(2));
    try t.expectEqual(@as(i32, -786_433), p.slotArg(3));
    // Verify inverse formula -(sl + 1) == base
    for (0..4) |s| {
        const arg = p.slotArg(@intCast(s));
        try t.expect(arg < 0);
        try t.expectEqual(@as(i64, p.base[s]), -(@as(i64, arg) + 1));
    }
}

test "fast path avoids rebalance for <=262K requests" {
    const t = std.testing;
    const p = try KvPool.init(true, 1_048_576, 4);
    const w = try p.plan(
        .{ true, false, false, false },
        .{ 0, 0, 0, 0 },
        .{ 200_000, 0, 0, 0 },
        .{ 0, 100_000, 80_000, 50_000 },
        .{ 1, 2, 3, 4 },
        0,
        0,
        200_000,
        250_000,
    );
    try t.expect(w == null);
}

test "1M request evicts idle slots and claims entire 1,048,576 pool" {
    const t = std.testing;
    var p = try KvPool.init(true, 1_048_576, 4);
    const w = (try p.plan(
        .{ false, true, false, false },
        .{ 0, 0, 0, 0 },
        .{ 0, 1_048_576, 0, 0 },
        .{ 100_000, 50_000, 100_000, 100_000 },
        .{ 10, 20, 30, 40 },
        1,
        50_000,
        1_048_576,
        1_048_576,
    )).?;
    try t.expectEqual(@as(u32, 0), w.new_base[1]);
    try t.expectEqual(@as(u32, 1_048_576), w.new_cap[1]);
    try t.expectEqual(@as(u32, 50_000), w.keep[1]);
    try t.expectEqual(@as(u32, 0), w.new_cap[0]);
    try t.expectEqual(@as(u32, 0), w.new_cap[2]);
    try t.expectEqual(@as(u32, 0), w.new_cap[3]);
    p.base = w.new_base;
    p.cap = w.new_cap;

    // Now slot 1 finishes (becomes idle with 512K), and slot 0 needs 300K -> both fit!
    const w2 = (try p.plan(
        .{ true, false, false, false },
        .{ 0, 0, 0, 0 },
        .{ 300_000, 0, 0, 0 },
        .{ 0, 512_000, 0, 0 },
        .{ 50, 40, 0, 0 },
        0,
        0,
        300_000,
        350_000,
    )).?;
    try t.expect(w2.new_cap[0] >= 350_000);
    try t.expect(w2.new_cap[1] >= 512_000);
    try t.expectEqual(@as(u32, 512_000), w2.keep[1]);
    try p.validateWire(w2);
}

test "PoolFull when active slots exceed 1M and MRU idle kept over LRU" {
    const t = std.testing;
    const p = try KvPool.init(true, 1_048_576, 4);
    try t.expectError(error.PoolFull, p.plan(
        .{ true, true, false, false },
        .{ 600_000, 0, 0, 0 },
        .{ 600_000, 500_000, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 1, 2, 0, 0 },
        1,
        0,
        500_000,
        500_000,
    ));
    // Active slot 0 wants 600K; idle slots 1 (200K, lru=10), 2 (200K, lru=30), 3 (200K, lru=20)
    // Only 2 of the 3 idle slots fit -> slot 1 (oldest lru=10) must be evicted, slots 2 & 3 kept!
    const w = (try p.plan(
        .{ true, false, false, false },
        .{ 0, 0, 0, 0 },
        .{ 600_000, 0, 0, 0 },
        .{ 0, 200_000, 200_000, 200_000 },
        .{ 50, 10, 30, 20 },
        0,
        0,
        600_000,
        600_000,
    )).?;
    try t.expectEqual(@as(u32, 0), w.keep[1]);
    try t.expectEqual(@as(u32, 200_000), w.keep[2]);
    try t.expectEqual(@as(u32, 200_000), w.keep[3]);
    try t.expect(w.new_cap[0] >= 600_000);
    try p.validateWire(w);
}

test "GPU relocation preserves exact bytes even with overlapping shifts" {
    const t = std.testing;
    const a = t.allocator;
    const ms: usize = 65_536;
    const hd: usize = 4;
    const idx: usize = 2;
    const k_buf = try a.alloc(u8, ms * hd);
    defer a.free(k_buf);
    const scratch = try a.alloc(u8, ms * hd);
    defer a.free(scratch);
    @memset(k_buf, 0);
    @memset(scratch, 0);

    // Fill slot 1 [16384..16384+100] with marker 0xA1, slot 2 [32768..32768+200] with marker 0xB2
    @memset(k_buf[16384 * hd .. (16384 + 100) * hd], 0xA1);
    @memset(k_buf[32768 * hd .. (32768 + 200) * hd], 0xB2);

    const FakeCuda = struct {
        pub fn dtodAsync(_: @This(), dst: Addr, src: Addr, n: usize, _: usize) !void {
            const d: [*]u8 = @ptrFromInt(dst);
            const s: [*]const u8 = @ptrFromInt(src);
            @memcpy(d[0..n], s[0..n]);
        }
    };
    const Pool = struct { k_pool: Addr = 0, ks_pool: Addr = 0, v_pool: Addr = 0, vs_pool: Addr = 0, k_idx_pool: Addr = 0, ks_idx_pool: Addr = 0 };
    const FakeSlot = struct {
        live_tokens: std.ArrayList(u32) = .empty,
        snap_tokens: std.ArrayList(u32) = .empty,
        pub fn discardAfter(_: *@This(), _: usize) void {}
    };
    const FakePrefix = struct {
        slots: []FakeSlot,
        pub fn invalidateSlot(_: *@This(), _: usize) void {}
    };
    var fslots = [_]FakeSlot{ .{}, .{}, .{}, .{} };
    var pools = [_]Pool{.{ .k_pool = @intFromPtr(k_buf.ptr) }};
    var eng = .{
        .cuda = FakeCuda{},
        .stream = @as(usize, 0),
        .max_seq = @as(u32, ms),
        .options = .{ .tile = @as(u8, 64) },
        .cfg = .{ .head_dim = @as(u32, hd), .dsa = .{ .head_dim = @as(u32, idx) } },
        .dsa_scores = @intFromPtr(scratch.ptr),
        .mqa_pools = pools[0..],
        .mtp_enabled = false,
        .mtp = .{ .kv = Pool{} },
        .prefix = FakePrefix{ .slots = fslots[0..] },
    };

    var p = try KvPool.init(true, ms, 4);
    // Shift slot 1 -> base 0, slot 2 -> base 16384 (overlapping with old slot 1!)
    const w = RebalanceWire{
        .new_base = .{ 32768, 0, 16384, 49152 },
        .new_cap = .{ 16384, 16384, 16384, 16384 },
        .keep = .{ 0, 100, 200, 0 },
    };
    try p.applyGpu(&eng, w);
    try t.expectEqual([4]u32{ 32768, 0, 16384, 49152 }, p.base);
    for (0..100 * hd) |i| try t.expectEqual(@as(u8, 0xA1), k_buf[i]);
    for (0..200 * hd) |i| try t.expectEqual(@as(u8, 0xB2), k_buf[16384 * hd + i]);
}
