//! One allocation-free policy per request. Observe complete neural rounds only.
const std = @import("std");

pub const Policy = struct {
    const Slot = struct {
        reached: f64 = 0,
        hits: f64 = 0,
        ns: f64 = 0,
        weight: f64 = 0,
    };

    slots: [7]Slot = @splat(.{}),
    baseline: f64 = 0,
    last: usize = 3,
    rounds: u8 = 0,

    // Fixed verification work plus a modest marginal draft cost. This is
    // only a prior for missing or stale timings, not a measured cost curve.
    fn scale(depth: usize) f64 {
        return 1.0 + 0.16 * @as(f64, @floatFromInt(depth));
    }

    pub fn observe(self: *Policy, depth: usize, matched: usize, elapsed_ns: u64) void {
        if (depth == 0 or depth > 7 or matched > depth or elapsed_ns == 0) return;

        for (&self.slots, 0..) |*s, i| {
            s.reached *= 0.90;
            s.hits *= 0.90;
            // Only the first mismatch is a failure. Later positions were
            // never reached, and a full match says nothing about depth+1.
            if (i < depth and i <= matched) {
                s.reached += 1;
                if (i < matched) s.hits += 1;
            }
            s.weight *= 0.94;
        }

        const ns: f64 = @floatFromInt(elapsed_ns);
        const normalized = ns / scale(depth);
        if (self.rounds == 0) self.baseline = normalized;
        self.baseline += 0.15 * (normalized - self.baseline);

        const timed = &self.slots[depth - 1];
        timed.weight += 1;
        timed.ns += (ns - timed.ns) / timed.weight;
        self.last = depth;
        self.rounds +|= 1;
    }

    pub fn choose(self: *const Policy, limit: usize) usize {
        const cap = @min(limit, 7);
        if (cap == 0 or self.rounds < 2) return @min(cap, 3);

        // Pool a small prior across positions so shallow full matches can
        // reopen deeper choices without periodic forced probes.
        var hits: f64 = 1;
        var trials: f64 = 2;
        for (self.slots) |s| {
            hits += s.hits;
            trials += s.reached;
        }
        const prior = hits / trials;
        var survival: f64 = 1;
        var tokens: f64 = 1; // verifier bonus, even on a first-token miss
        var best: usize = 1;
        var best_rate: f64 = 0;
        for (self.slots[0..cap], 1..) |s, depth| {
            survival *= (s.hits + 2 * prior) / (s.reached + 2);
            tokens += survival;
            const predicted = self.baseline * scale(depth);
            const cost = (s.ns * s.weight + 0.5 * predicted) / (s.weight + 0.5);
            var rate = tokens / cost;
            if (depth == self.last) rate *= 1.025;
            if (rate > best_rate) {
                best_rate = rate;
                best = depth;
            }
        }
        return best;
    }
};

test "cold and warm choices respect the caller and verifier bounds" {
    var p: Policy = .{};
    for (0..12) |limit| {
        try std.testing.expectEqual(@as(usize, 0), p.choose(0));
        if (limit == 0) continue;
        const d = p.choose(limit);
        try std.testing.expect(d >= 1 and d <= @min(limit, 7));
        p.observe(d, d, 100);
    }
}

test "high acceptance, sustained misses, then recovery without forced probes" {
    var p: Policy = .{};
    for ([_]bool{ true, false, true }) |full| {
        for (0..64) |_| {
            const d = p.choose(7);
            p.observe(d, if (full) d else 0, 100 + 16 * d);
        }
        if (full) {
            try std.testing.expect(p.choose(7) >= 6);
        } else {
            try std.testing.expectEqual(@as(usize, 1), p.choose(7));
        }
    }
}

test "bonus makes two tokens in 100 ns better than three in 170 ns" {
    var p: Policy = .{};
    for (0..24) |_| {
        p.observe(1, 1, 100);
        p.observe(2, 2, 170);
    }
    try std.testing.expectEqual(@as(usize, 1), p.choose(2));
}
