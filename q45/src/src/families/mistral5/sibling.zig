// Reuse an already published recurrent checkpoint without taking ownership
// of its source. All GPU work is ordered on the inference stream on each rank.
const std = @import("std");
const pref = @import("cuda_prefix.zig");
const comm = @import("tp_comm.zig");
const Addr = @import("cuda_api.zig").CUdeviceptr;
const Op = comm.CtrlHeader;
pub const min_gain = 4096;

fn common(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    for (a[0..n], b[0..n], 0..) |x, y, i| if (x != y) return i;
    return n;
}

// A fresh request may wait for a related request already making progress.
// A producer cannot itself wait for another request. Avoid blocking a short
// request behind a much longer one, or delaying a substantial existing hit.
pub fn waitForConsumer(r: anytype, active: anytype, stride: usize) bool {
    if (r.prefill_offset != r.prefix_matched or r.prompt_ids.len < stride or stride == 0) return false;
    for (active) |item| {
        const other = item orelse continue;
        if (other == r or other.decode_start_ns != 0 or other.prefill_offset <= other.prefix_matched) continue;
        if (other.prompt_ids.len > r.prompt_ids.len + stride) continue;
        const n = common(r.prompt_ids, other.prompt_ids);
        const guaranteed = n - n % stride;
        if (guaranteed >= r.prefix_matched + min_gain and n + stride >= other.prompt_ids.len and
            other.prompt_ids.len - other.prefill_offset < r.prompt_ids.len - r.prefix_matched) return true;
    }
    return false;
}

pub fn choose(slots: []const pref.SlotPrefix, dst: usize, ids: []const u32, matched: usize, exact: bool) ?Op {
    if (ids.len < matched + min_gain or dst >= slots.len) return null;
    var best: usize = matched + min_gain - 1;
    var result: ?Op = null;
    for (slots, 0..) |*sp, src| {
        if (src == dst or !sp.snap_valid or sp.snap.pos != sp.snap_tokens.items.len or sp.snap.pos <= best) continue;
        const n = common(ids, sp.snap_tokens.items);
        if (n <= best) continue;
        var count: usize = 0;
        if (sp.snap.pos == n and (n < ids.len or exact)) count = n;
        for (sp.points) |cp| {
            // A grid point may lack the final hidden state required for
            // an exact-prompt completion. Only a full snap may serve it.
            if (cp.pos <= n and cp.pos < ids.len and cp.pos > count) count = cp.pos;
        }
        if (count > best) {
            best = count;
            result = .{ .op = @backingInt(comm.CtrlOp.prefix_copy), .flags = 0, .slot = @intCast(dst), .start_pos = @intCast(src), .count = @intCast(count), .seed0 = pref.prefixTag(ids, count) };
        }
    }
    return result;
}

fn kvSlotBase(eng: anytype, slot: usize) usize {
    if (@hasField(@TypeOf(eng.*), "kv_pool")) return eng.kv_pool.slotBase(slot);
    return slot * eng.max_seq;
}

fn kvSlotCap(eng: anytype, slot: usize) usize {
    if (@hasField(@TypeOf(eng.*), "kv_pool")) return eng.kv_pool.slotCap(slot);
    return eng.max_seq;
}

fn pool(eng: anytype, mp: anytype, src: usize, dst: usize, count: usize) !void {
    const hd: usize = eng.cfg.head_dim;
    const idx: usize = eng.cfg.dsa.head_dim;
    const src_off = kvSlotBase(eng, src);
    const dst_off = kvSlotBase(eng, dst);
    for ([_]Addr{ mp.k_pool, mp.ks_pool, mp.v_pool, mp.vs_pool, mp.k_idx_pool, mp.ks_idx_pool }, [_]usize{ hd, 4, hd, 4, idx, 4 }) |base, width| {
        if (base == 0 or width == 0) return error.BadPrefix;
        try eng.cuda.dtodAsync(base + dst_off * width, base + src_off * width, count * width, eng.stream);
    }
}

pub fn apply(eng: anytype, cmd: Op) !void {
    const bytes: usize = eng.prefix.n_gdp * eng.prefix.layerBytes() + eng.prefix.dim_bytes;
    if (!eng.dsa_indexer_enabled or !eng.mtp_enabled or !eng.mtp_dsa_indexer_enabled or
        cmd.op != @backingInt(comm.CtrlOp.prefix_copy) or
        cmd.flags != 0 or cmd.reserved != 0 or cmd.slot < 0 or cmd.slot >= eng.num_slots or cmd.start_pos >= eng.num_slots or
        cmd.count < min_gain or cmd.count > eng.max_seq or bytes == 0) return error.BadPrefix;
    const slot: usize = @intCast(cmd.slot);
    const src: usize = cmd.start_pos;
    if (src == slot) return error.BadPrefix;
    const from = &eng.prefix.slots[src];
    const to = &eng.prefix.slots[slot];
    const n: usize = cmd.count;
    if (n > kvSlotCap(eng, src) or n > kvSlotCap(eng, slot)) return error.BadPrefix;
    const cp = from.saved(n) orelse return error.BadPrefix;
    if (from.snap.pos != from.snap_tokens.items.len or cp.pos != n or cp.base == 0 or to.snap.base == 0 or
        pref.prefixTag(from.snap_tokens.items, n) != cmd.seed0 or from.points.len != to.points.len) return error.BadPrefix;
    try to.snap_tokens.ensureTotalCapacity(eng.a, n);
    errdefer eng.prefix.invalidateSlot(slot);
    const plan = @import("tp_plan.zig");
    for (eng.mqa_pools, 0..) |mp, i| {
        if (!plan.ownsPool(eng.kv_shard, eng.tp.rank, i)) continue;
        try pool(eng, mp, src, slot, n);
    }
    try pool(eng, eng.mtp.kv, src, slot, n);
    try eng.cuda.dtodAsync(to.snap.base, cp.base, bytes, eng.stream);
    to.discardAfter(0);
    // Keep the grid and the recent edit points, so a later short edit still
    // benefits from checkpointing. Their backing allocations are slot-local.
    for (from.points, to.points) |a, *b| {
        if (a.pos == 0 or a.pos >= n) continue;
        try eng.cuda.dtodAsync(b.base, a.base, bytes, eng.stream);
        b.pos = a.pos;
    }
    to.snap_tokens.clearRetainingCapacity();
    to.snap_tokens.appendSliceAssumeCapacity(from.snap_tokens.items[0..n]);
    to.live_tokens.clearRetainingCapacity();
    to.snap.pos = n;
    to.snap_valid = true;
    std.debug.print("[Sibling] src={d} dst={d} restored={d}\n", .{ src, slot, n });
}

test "a pending sibling only waits when another long prompt is advancing" {
    const t = std.testing;
    const R = struct { prompt_ids: []const u32, prefill_offset: usize = 0, prefix_matched: usize = 0, decode_start_ns: usize = 0 };
    var ids: [24578]u32 = @splat(1);
    var a = R{ .prompt_ids = ids[0..24577] };
    var b = R{ .prompt_ids = &ids };
    const active = [_]?*R{ &a, &b, null };
    try t.expect(!waitForConsumer(&b, &active, 12256));
    a.prefill_offset = 2048;
    try t.expect(waitForConsumer(&b, &active, 12256));
    try t.expect(!waitForConsumer(&a, &active, 12256));
    b.prefill_offset = 2048;
    try t.expect(!waitForConsumer(&b, &active, 12256));
    b.prefill_offset = 0;
    a.decode_start_ns = 1;
    try t.expect(!waitForConsumer(&b, &active, 12256));
    a.decode_start_ns = 0;
    b.prompt_ids = ids[0..12256];
    try t.expect(!waitForConsumer(&b, &active, 12256));
}

test "no borrowing beyond the exact common checkpoint and no destructive source changes" {
    const t = std.testing;
    const a = t.allocator;
    var ids: [9411]u32 = @splat(12);
    var pts = [_]pref.Checkpoint{ .{ .pos = 4096, .base = 932 }, .{ .pos = 8192, .base = 978 } };
    var slots = [_]pref.SlotPrefix{ .{ .snap_valid = true, .snap = .{ .pos = ids.len, .base = 515 }, .points = &pts }, .{} };
    try slots[0].snap_tokens.appendSlice(a, &ids);
    defer slots[0].snap_tokens.deinit(a);
    try t.expectEqual(@as(u32, 9411), choose(&slots, 1, &ids, 0, true).?.count);
    try t.expectEqual(@as(u32, 8192), choose(&slots, 1, &ids, 0, false).?.count);
    try t.expect(choose(&slots, 0, &ids, 0, true) == null);
    ids[8205] = 1;
    try t.expectEqual(@as(u32, 8192), choose(&slots, 1, &ids, 0, true).?.count);
    try t.expect(choose(&slots, 1, &ids, 4097, true) == null);
    ids[4095] = 2;
    try t.expect(choose(&slots, 1, &ids, 0, true) == null);
    try t.expectEqual(@as(u32, 12), slots[0].snap_tokens.items[4095]);
    slots[0].snap_valid = false;
    try t.expect(choose(&slots, 1, slots[0].snap_tokens.items, 0, true) == null);
}

test "sibling apply copies only owned MQA pools when kv_shard=true and idle_cache=false" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mp = @import("cuda_types.zig").MqaPool;
    const plan = @import("tp_plan.zig");
    const fake = struct {
        fn dtodAsync(_: @This(), dst: Addr, src: Addr, n: usize, _: usize) !void {
            const out: [*]u8 = @ptrFromInt(dst);
            const in: [*]const u8 = @ptrFromInt(src);
            @memcpy(out[0..n], in[0..n]);
        }
    };
    const ms: usize = 8192;
    const hd: usize = 2;
    const idx: usize = 2;
    const width: usize = 2 * hd + idx + 12;
    const state: usize = 32;
    // Rank 0 owns pool 0; pool 1 is unowned (zero pointers!)
    const p0_mem = try a.alloc(u8, 2 * ms * width);
    const mtp_mem = try a.alloc(u8, 2 * ms * width);
    for (p0_mem, 0..) |*b, i| b.* = @truncate(i * 13 + 7);
    for (mtp_mem, 0..) |*b, i| b.* = @truncate(i * 19 + 3);
    const makePool = struct {
        fn mk(buf: []u8) mp {
            const p = @intFromPtr(buf.ptr);
            return .{
                .k_pool = p,
                .ks_pool = p + 2 * ms * hd,
                .v_pool = p + 2 * ms * (hd + 4),
                .vs_pool = p + 2 * ms * (2 * hd + 4),
                .k_idx_pool = p + 2 * ms * (2 * hd + 8),
                .ks_idx_pool = p + 2 * ms * (2 * hd + 8 + idx),
            };
        }
    }.mk;
    var mps = [_]mp{ makePool(p0_mem), .{} };
    const snap_mem = try a.alloc(u8, 2 * state);
    @memset(snap_mem[0..state], 0x5A);
    @memset(snap_mem[state..], 0);
    const base = @intFromPtr(snap_mem.ptr);
    var slots = [_]pref.SlotPrefix{
        .{ .snap = .{ .base = base, .pos = 4096 }, .snap_valid = true },
        .{ .snap = .{ .base = base + state, .pos = 0 }, .snap_valid = false },
    };
    const ids = try a.alloc(u32, 4096);
    @memset(ids, 42);
    try slots[0].snap_tokens.appendSlice(a, ids);
    var eng = .{
        .a = a,
        .cuda = fake{},
        .stream = @as(usize, 0),
        .cfg = .{ .head_dim = hd, .dsa = .{ .head_dim = idx } },
        .tp = plan.TpConfig{ .rank = 0, .size = 2 },
        .kv_shard = true,
        .dsa_indexer_enabled = true,
        .mtp_enabled = true,
        .mtp_dsa_indexer_enabled = true,
        .num_slots = @as(usize, 2),
        .max_seq = ms,
        .mqa_pools = mps[0..],
        .mtp = .{ .kv = makePool(mtp_mem) },
        .prefix = pref.PrefixCache{ .slots = &slots, .idle_cache = false, .n_gdp = 1, .s_bytes = 24, .dim_bytes = 8 },
    };
    const cmd = choose(&slots, 1, ids, 0, true).?;
    try apply(&eng, cmd);
    try t.expect(slots[1].snap_valid);
    try t.expectEqual(@as(usize, 4096), slots[1].snap.pos);
    try t.expectEqualSlices(u32, ids, slots[1].snap_tokens.items);
    try t.expectEqual(@as(u8, 0x5A), snap_mem[state]);
    try t.expectEqualSlices(u8, p0_mem[0 .. 4096 * hd], p0_mem[ms * hd .. ms * hd + 4096 * hd]);
    try t.expectEqualSlices(u8, mtp_mem[0 .. 4096 * hd], mtp_mem[ms * hd .. ms * hd + 4096 * hd]);
}
