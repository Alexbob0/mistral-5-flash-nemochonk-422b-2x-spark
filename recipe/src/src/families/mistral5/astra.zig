// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! Experimental eager prefill for the two-rank Mistral server.
const std = @import("std");
const cuda = @import("cuda_api.zig");
const blas = @import("cuda_cublas.zig");
const Ptr = cuda.CUdeviceptr;

pub const Options = extern struct {
    rows: u16 = 4096,
    tile: u8 = 16,
    producers: u8 = 0,
    split_dsa: u8 = 0,
    overlap: u8 = 0,
    cache: u8 = 0, // 512 MiB units (0, or 2..13 = 1024..6656 MiB)
    trace: u8 = 0,

    pub fn validate(o: Options, mode: u8, ranks: u32, nccl: bool, profile: bool) !void {
        if (o.rows == 0 or o.rows > 12288) return error.BadPrefillChunk;
        if (o.tile != 16 and o.tile != 32 and o.tile != 64) return error.BadDsaTile;
        if (o.producers != 0 and o.producers != 1 and o.producers != 2 and o.producers != 4)
            return error.BadProducerCount;
        if (o.split_dsa > 1 or o.overlap > 4 or (o.cache != 0 and (o.cache < 2 or o.cache > 13)) or o.trace > 1) return error.BadExperimentFlag;
        if ((o.split_dsa != 0 or o.overlap != 0) and (ranks != 2 or !nccl)) return error.RequireTwoNcclRanks;
        if (o.cache != 0 and mode != 1) return error.RequireFp8Prefill;
        if (o.overlap != 0 and (mode != 1 or (profile and o.overlap == 1) or o.trace != 0)) return error.BadOverlapConfig;
    }

    pub fn cacheBytes(o: Options) usize {
        return @as(usize, o.cache) << 29;
    }

    pub fn capacity(o: Options) usize {
        return @intCast(largeBucket(@max(4096, @as(i32, o.rows))));
    }
};

// Only the GEMMs round to 256 rows. Allocation sizes remain unchanged.
pub fn gemmRows(b: i32) i32 {
    return @divTrunc(b + 255, 256) * 256;
}

test "GEMM rounding fits every prefill allocation and both buffer layouts" {
    for (2049..12289) |n| {
        const b: i32 = @intCast(n);
        const m = gemmRows(b);
        try std.testing.expect(m >= b and m - b < 256 and @rem(m, 256) == 0);
        try std.testing.expect(m <= largeBucket(b));
    }
}

pub fn largeBucket(b: i32) i32 {
    if (b <= 4096) return 4096;
    if (b <= 6144) return 6144;
    if (b <= 8192) return 8192;
    if (b <= 10240) return 10240;
    return 12288;
}

pub fn routeGrid(k: i32, routes: i32) [3]u32 {
    const n: u32 = @intCast(routes);
    const pages = (n + 65534) / 65535;
    return .{ @intCast(@divTrunc(k + 511, 512)), (n + pages - 1) / pages, pages };
}

pub const DsaPlan = struct {
    first: i32,
    half: i32,
    shared_end: i32,

    pub fn owns(p: DsaPlan, row: i32, rank: u32) bool {
        if (row >= p.shared_end) return true;
        const split = p.first + p.half;
        return if (rank == 0) row < split else row >= split;
    }
};

// Skip only whole causal tiles. A tile crossing topk runs on both ranks.
// Gather the two adjacent equal slabs, leaving the short tail replicated.
pub fn dsaPlan(o: Options, rows: i32, offset: usize, topk: u32, eager: bool) DsaPlan {
    const tile: i32 = o.tile;
    const prefix: i32 = if (eager) @intCast(@min(topk -| offset, @as(usize, @intCast(rows)))) else 0;
    const first = @min(rows, @divTrunc(prefix + tile - 1, tile) * tile);
    const half = if (eager and o.split_dsa != 0 and rows - first >= 1024)
        @divTrunc(rows - first, 2 * tile) * tile
    else
        0;
    return .{ .first = first, .half = half, .shared_end = first + 2 * half };
}

// Local TP2: preserve 2M KV tokens with the original RAM reserve.
// Leave room for the sharded four-slot pool and both watchdogs.
pub fn cacheUnits(enabled: u8, raw: ?[]const u8) !u8 {
    if (enabled == 0) return 0;
    if (enabled != 1) return error.BadExperimentFlag;
    const value = raw orelse "6144";
    if (std.mem.eql(u8, value, "1024")) return 2;
    if (std.mem.eql(u8, value, "1536")) return 3;
    if (std.mem.eql(u8, value, "2048")) return 4;
    if (std.mem.eql(u8, value, "2560")) return 5;
    if (std.mem.eql(u8, value, "3072")) return 6;
    if (std.mem.eql(u8, value, "4096")) return 8;
    if (std.mem.eql(u8, value, "5120")) return 10;
    if (std.mem.eql(u8, value, "6144")) return 12;
    if (std.mem.eql(u8, value, "6656")) return 13;
    return error.BadProjectionCache;
}
const Key = struct { source: Ptr, n: i32, k: i32, bits: u8 };
const Entry = struct { key: Key, ptr: Ptr, scale_ptr: Ptr = 0 };
pub const Tile = struct { ptr: Ptr, scale_ptr: Ptr = 0, fill: bool };

pub const WeightCache = struct {
    slab: Ptr = 0,
    limit: usize = 0,
    used: usize = 0,
    count: usize = 0,
    entries: [512]Entry = undefined,
    hits: usize = 0,

    // W1 may omit its BF16 activation only when W2 can consume its FP8 result.
    pub fn canFusePair(c: *const WeightCache, w2: Ptr, n: i32, k: i32, bits: u8) bool {
        if (c.slab == 0 or n <= 0 or k <= 0 or c.used > c.limit) return false;
        const key = Key{ .source = w2, .n = n, .k = k, .bits = bits };
        for (c.entries[0..c.count]) |entry| {
            if (std.meta.eql(key, entry.key)) return entry.scale_ptr != 0;
        }
        const tile = @as(usize, @intCast(n)) * @as(usize, @intCast(k)) + 256;
        return c.entries.len - c.count >= 2 and (c.limit - c.used) / 2 >= tile;
    }

    // The host schedules both streams serially. Commit only after the dequant launch succeeds.
    pub fn lookup(c: *WeightCache, source: Ptr, n: i32, k: i32, bits: u8, scratch: Ptr) Tile {
        return c.lookupScaled(source, n, k, bits, 0, scratch);
    }

    pub fn lookupScaled(c: *WeightCache, source: Ptr, n: i32, k: i32, bits: u8, scale_bytes: usize, scratch: Ptr) Tile {
        if (c.slab == 0) return .{ .ptr = scratch, .scale_ptr = 0, .fill = true };
        const key = Key{ .source = source, .n = n, .k = k, .bits = bits };
        for (c.entries[0..c.count]) |entry| {
            if (std.meta.eql(key, entry.key)) {
                c.hits += 1;
                return .{ .ptr = entry.ptr, .scale_ptr = entry.scale_ptr, .fill = false };
            }
        }
        const bytes = @as(usize, @intCast(n)) * @as(usize, @intCast(k));
        const sb_aligned = (scale_bytes + 255) & ~@as(usize, 255);
        if (c.count == c.entries.len or bytes + sb_aligned > c.limit - c.used) {
            return .{ .ptr = scratch, .scale_ptr = 0, .fill = true };
        }
        const base = c.slab + c.used;
        return .{ .ptr = base, .scale_ptr = if (scale_bytes > 0) base + bytes else 0, .fill = true };
    }

    pub fn commit(c: *WeightCache, source: Ptr, n: i32, k: i32, bits: u8, ptr: Ptr) void {
        c.commitScaled(source, n, k, bits, ptr, 0, 0);
    }

    pub fn commitScaled(c: *WeightCache, source: Ptr, n: i32, k: i32, bits: u8, ptr: Ptr, scale_ptr: Ptr, scale_bytes: usize) void {
        if (c.slab == 0 or ptr != c.slab + c.used) return;
        const bytes = @as(usize, @intCast(n)) * @as(usize, @intCast(k));
        const sb_aligned = (scale_bytes + 255) & ~@as(usize, 255);
        if (c.count == c.entries.len or bytes + sb_aligned > c.limit - c.used) return;
        c.entries[c.count] = .{ .key = .{ .source = source, .n = n, .k = k, .bits = bits }, .ptr = ptr, .scale_ptr = scale_ptr };
        c.count += 1;
        c.used += bytes + sb_aligned;
    }
};

pub const Branch = struct {
    stream: cuda.CUstream = null,
    ready: cuda.CUevent = null,
    done: cuda.CUevent = null,
    xh: Ptr = 0,
    clt: ?*blas.CublasLt = null,
    calls: u64 = 0,

    pub fn setup(s: *Branch, eng: anytype, rows: usize, k: usize) !void {
        s.stream = if (eng.stream_prio) try eng.cuda.createStreamWithPriority(false) else try eng.cuda.createStream();
        try cuda.check(eng.cuda.cuEventCreate(&s.ready, 2));
        try cuda.check(eng.cuda.cuEventCreate(&s.done, 2));
        s.xh = try eng.trackAlloc(rows * k * 2);
        const b = try eng.a.create(blas.CublasLt);
        b.* = blas.CublasLt.tryInit(&eng.cuda, rows, k) orelse {
            eng.a.destroy(b);
            return error.Exl3PrefillUnavailable;
        };
        s.clt = b;
        if (!b.ensureDequantBuf(&eng.cuda)) return error.Exl3PrefillUnavailable;
    }

    pub fn release(s: *Branch, eng: anytype) void {
        if (s.stream) |stream| {
            eng.cuda.syncStream(stream) catch {};
            if (s.done != null) _ = eng.cuda.cuEventDestroy_v2(s.done);
            if (s.ready != null) _ = eng.cuda.cuEventDestroy_v2(s.ready);
            _ = eng.cuda.cuStreamDestroy_v2(stream);
        }
        if (s.clt) |b| {
            b.deinit(&eng.cuda);
            eng.a.destroy(b);
        }
    }

    pub fn fork(s: *Branch, eng: anytype) !void {
        try cuda.check(eng.cuda.cuEventRecord(s.ready, eng.stream));
        try cuda.check(eng.cuda.cuStreamWaitEvent(s.stream, s.ready, 0));
    }

    pub fn join(s: *Branch, eng: anytype) !void {
        try cuda.check(eng.cuda.cuStreamWaitEvent(eng.stream, s.done, 0));
        s.calls += 1;
    }
};

test "all prompt sizes fit both rotation grids and padded runtime buffers" {
    for (1..12289) |n| {
        const rows: i32 = @intCast(n);
        const grid = routeGrid(1536, rows * 10);
        try std.testing.expect(grid[1] <= 65535 and grid[1] * grid[2] >= n * 10);
        try std.testing.expect(grid[1] * grid[2] < n * 10 + grid[2]);
        const o = Options{ .rows = @intCast(rows) };
        try std.testing.expect(o.capacity() >= n and o.capacity() <= 12288);
    }
}

test "DSA gather excludes the causal prefix and replicates partial tiles" {
    for ([_]u8{ 16, 32, 64 }) |tile| {
        const opt = Options{ .tile = tile, .split_dsa = 1 };
        for ([_]usize{ 0, 1, 2029, 2047, 2048, 262143 }) |off| {
            for (1..12289) |n| {
                const b: i32 = @intCast(n);
                const plan = dsaPlan(opt, b, off, 2048, true);
                try std.testing.expect(plan.first >= 0 and plan.first <= plan.shared_end and plan.shared_end <= b);
                if (plan.half > 0) {
                    try std.testing.expect(off + @as(usize, @intCast(plan.first)) >= 2048);
                    try std.testing.expect(@rem(plan.half, tile) == 0 and @rem(plan.first, tile) == 0);
                    try std.testing.expect(b - plan.shared_end < 2 * @as(i32, tile));
                    for ([_]i32{ plan.first, plan.first + plan.half - 1, plan.first + plan.half, plan.shared_end - 1 }) |row| {
                        try std.testing.expect(plan.owns(row, 0) != plan.owns(row, 1));
                    }
                }
                try std.testing.expect(plan.owns(plan.shared_end, 0) and plan.owns(plan.shared_end, 1));
                try std.testing.expect(dsaPlan(opt, b, off, 2048, false).half == 0);
                try std.testing.expect(dsaPlan(.{ .tile = tile }, b, off, 2048, true).half == 0);
            }
        }
    }
}

test "B1 tiles never alias on a missed lookup or reuse a different shape" {
    var c = WeightCache{ .limit = 1 << 30 };
    try std.testing.expectEqual(8, c.lookup(1, 128, 256, 4, 8).ptr);
    c.slab = 1024;
    const t = c.lookup(1, 128, 256, 4, 8);
    try std.testing.expect(t.fill and t.ptr == 1024);
    c.commit(1, 128, 256, 4, t.ptr);
    try std.testing.expect(!c.lookup(1, 128, 256, 4, 8).fill);
    try std.testing.expect(c.lookup(1, 256, 128, 4, 8).fill and c.lookup(1, 128, 256, 6, 8).fill);
    c.used = c.limit;
    try std.testing.expectEqual(8, c.lookup(2, 128, 256, 4, 8).ptr);
}

test "moe_inter tail fits zero-atomic ordered W2 scratch for all prefill sizes" {
    const topk: usize = 10;
    const hidden_e: usize = 7168;
    const latent: usize = 1536;
    for ([_]usize{ 32, 128, 512, 1024, 2048, 4096, 12288 }) |b| {
        const cap = (Options{ .rows = @intCast(b) }).capacity();
        const total_bytes = cap * topk * hidden_e * 2;
        const routes_tot = b * topk;
        const inter_used = ((routes_tot * 7168 + 255) & ~@as(usize, 255)) + ((routes_tot * 56 * 4 + 255) & ~@as(usize, 255));
        const ord_bytes = routes_tot * latent * 4;
        try std.testing.expect(inter_used + ord_bytes <= total_bytes);
    }
}

test "overlap=4 is accepted with profile and two NCCL ranks" {
    const o4 = Options{ .overlap = 4, .cache = 2, .split_dsa = 1 };
    try o4.validate(1, 2, true, true);
    try std.testing.expectError(error.BadExperimentFlag, (Options{ .overlap = 5 }).validate(1, 2, true, false));
}

test "parallel experiments reject unsupported or ambiguous settings" {
    const o = Options{ .overlap = 1, .cache = 2, .split_dsa = 1 };
    try o.validate(1, 2, true, false);
    try std.testing.expectError(error.RequireTwoNcclRanks, o.validate(1, 1, false, false));
    try std.testing.expectError(error.BadOverlapConfig, o.validate(1, 2, true, true));
    try std.testing.expectError(error.RequireFp8Prefill, o.validate(2, 2, true, false));
    try std.testing.expectError(error.BadProducerCount, (Options{ .producers = 3 }).validate(1, 2, true, false));
    try std.testing.expectError(error.BadPrefillChunk, (Options{ .rows = 12289 }).validate(1, 2, true, false));
    try std.testing.expectEqual(8, @sizeOf(Options));
}

test "projection cache supports 1024..3072 MiB and guards partial W1/W2 fusion" {
    try std.testing.expectEqual(@as(u8, 0), try cacheUnits(0, null));
    try std.testing.expectEqual(@as(u8, 12), try cacheUnits(1, null));
    try std.testing.expectEqual(@as(u8, 13), try cacheUnits(1, "6656"));
    try std.testing.expectError(error.BadProjectionCache, cacheUnits(1, "8192"));
    for ([_][]const u8{ "1024", "1536", "2048", "2560", "3072" }, 2..) |raw, units| {
        const opts = Options{ .cache = try cacheUnits(1, raw) };
        try opts.validate(1, 2, true, false);
        try std.testing.expectEqual(units << 29, opts.cacheBytes());
    }
    var c = WeightCache{ .slab = 4096, .limit = 4096 };
    try std.testing.expect(c.canFusePair(2, 32, 32, 4));
    c.used = 2560;
    try std.testing.expect(!c.canFusePair(2, 32, 32, 4));
}
