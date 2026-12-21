// Scratch storage of the two TP ranks. All views are issued on one computation
// stream. The simultaneous routed-expert branch has dedicated storage.
// No persistent KV, recurrent states or saved prefix points live here.
const std = @import("std");

pub const Slice = struct {
    offset: usize,
    bytes: usize,
    fn end(s: Slice) usize {
        return s.offset + s.bytes;
    }
    pub fn at(s: Slice, base: u64) u64 {
        return base + s.offset;
    }
    fn overlaps(x: Slice, y: Slice) bool {
        return x.offset < y.end() and y.offset < x.end();
    }
};

// One layer has either GDP or sparse MQA. The latter includes the indexer.
// The MTP layer has only MQA and never calls GDP. Rounding is explicit to
// preserve the alignment of the former separate allocations.
pub fn Slots(comptime N: usize) type {
    return struct {
        slices: [N]Slice = undefined,
        total: usize = 0,
        pub fn make(sizes: [N]usize) @This() {
            var out = @This(){};
            for (sizes, 0..) |n, i| {
                out.slices[i] = .{ .offset = out.total, .bytes = n };
                out.total += (n + 255) & ~@as(usize, 255);
            }
            return out;
        }
    };
}

pub const Layer = Slots(4);
pub const Replay = struct {
    unit: usize,
    batch: usize,
    layer: Layer,
    count: usize,
    per: usize,
    // These are the starts of the 6 BF16 planes in 3 FP32 residual streams.
    // concat_in occupies planes 0 and 1, res, norm, current and next one each.
    pub const protect: usize = 8 << 20;
    const units = 6;

    // Target forward writes the wide residuals, emits the normalized hidden
    // values to a separate buffer and finishes. Then MTP fills its own views.
    // Verification uses at most 24 rows, so the larger unused tails can hold
    // rollback snapshots. A large prefill does not produce or restore them.
    pub fn init(rows: usize, dim: usize, streams: usize, batch: usize, layers: usize, layer: Layer) ?Replay {
        if (streams != 3 or batch == 0 or rows < batch or layer.total == 0 or layers == 0) return null;
        const u = rows * dim * 2;
        if (u <= protect or u % 256 != 0 or batch * dim * 12 > protect) return null;
        const per = (u - protect) / layer.total;
        if (per == 0 or per * units < layers) return null;
        return .{ .unit = u, .batch = batch, .count = layers, .per = per, .layer = layer };
    }
    pub fn at(self: Replay, id: usize) !usize {
        if (id >= self.count) return error.BadRollbackRange;
        const base = (id / self.per) * self.unit + protect + (id % self.per) * self.layer.total;
        if (base + self.layer.total > (id / self.per + 1) * self.unit or base + self.layer.total > self.unit * units) return error.BadRollbackRange;
        return base;
    }
    pub fn avoided(self: Replay) usize {
        return self.unit * units + self.layer.total * self.count;
    }
};

test "every simultaneous attention field is distinct and aligned" {
    const t = std.testing;
    const layout = Slots(6).make(.{ 345, 4096, 18, 17, 99, 2 });
    for (layout.slices, 0..) |sl, i| {
        try t.expect(sl.offset % 256 == 0 and sl.end() <= layout.total);
        for (layout.slices[i + 1 ..]) |after| try t.expect(!sl.overlaps(after));
    }
}

test "all 40 rollback records are disjoint from all verification and draft writes" {
    const t = std.testing;
    const batch = 24;
    const layer = Layer.make(.{ batch * 20 * 128 * 64 * 4, batch * 2560 * 6, batch * 7680 * 6, batch * 3840 * 6 });
    const p = Replay.init(12288, 5632, 3, batch, 40, layer).?;
    const u = p.unit;
    try t.expectEqual(@as(usize, 7), p.per);
    const full = Slots(5).make(.{ 2 * u, u, u, u, u });
    try t.expectEqual(full.total, 12288 * 5632 * 3 * 4);
    for (0..40) |i| {
        const slot = Slice{ .offset = try p.at(i), .bytes = layer.total };
        try t.expect(slot.offset % 256 == 0 and slot.end() <= full.total);
        for (0..i) |j| try t.expect(!slot.overlaps(.{ .offset = try p.at(j), .bytes = layer.total }));
        for (1..batch + 1) |b| {
            try t.expect(!slot.overlaps(.{ .offset = 0, .bytes = b * 5632 * 12 }));
            for (full.slices, 0..) |v, n| try t.expect(!slot.overlaps(.{ .offset = v.offset, .bytes = b * 5632 * 2 * (if (n == 0) @as(usize, 2) else 1) }));
        }
    }
    try t.expectError(error.BadRollbackRange, p.at(40));
    try t.expect(Replay.init(8192, 5632, 3, batch, 40, layer) == null);
    try t.expect(Replay.init(12288, 5632, 2, batch, 40, layer) == null);
    try t.expect(Replay.init(12288, 5632, 3, batch, 43, layer) == null);
}
