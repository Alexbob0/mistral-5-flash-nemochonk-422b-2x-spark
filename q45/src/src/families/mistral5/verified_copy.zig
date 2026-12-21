// Modified for Q6 on 2026-12-20.
// Every candidate is evaluated by the same target graph as a generated draft.
// Rows include the previously emitted token. No prediction bypasses argmax.
const std = @import("std");
const chat = @import("chat.zig");
const plan = @import("tp_plan.zig");
pub const rows = plan.max_verify_rows;
pub const lanes = 4;
pub const widths = [_]usize{ 24, 12, 8, 6 };
comptime {
    for (widths, 1..) |width, n| if (n * width > rows) @compileError("invalid verification width");
}

pub const Batch = extern struct {
    slots: [lanes]i32 = @splat(-1),
    pos: [lanes]i32 = @splat(0),
    ids: [rows]i32 = @splat(0),

    pub fn validate(self: *const Batch, n: usize, k: usize, slot_count: usize, max_seq: usize, vocab: usize) !void {
        if (n == 0 or n > lanes or k != widths[n - 1]) return error.VerifyBatchTooLarge;
        for (0..n) |s| {
            const sl = self.slots[s];
            if (sl < 0 or sl >= slot_count or self.pos[s] < 1 or @as(usize, @intCast(self.pos[s])) + k > max_seq) return error.InvalidDraft;
            for (self.slots[0..s]) |prev| if (prev == sl) return error.InvalidDraft;
        }
        for (self.ids[0 .. n * k]) |v| if (v < 0 or v >= vocab) return error.InvalidDraft;
    }
};

pub const Output = struct {
    tokens: [rows]u32 = undefined,
    len: [lanes]usize = @splat(0),
};

// Stop on EOS even if it matches a draft, keeping the state immediately
// before it and never advancing live_tokens past the visible completion.
pub fn accept(input: *const Batch, preds: []const i32, n: usize, k: usize, vocab: usize) !Output {
    var output: Output = .{};
    for (0..n) |i| {
        for (0..k) |j| {
            const at = i * k + j;
            const token = preds[at];
            if (token < 0 or token >= vocab) return error.InvalidDraft;
            output.tokens[at] = @intCast(token);
            output.len[i] = j + 1;
            if (j + 1 == k or token == chat.Special.eos or token != input.ids[at + 1]) break;
        }
    }
    return output;
}

// Continue only a verbatim suffix. The newest matching 8-token suffix
// with enough lookahead wins. Search both prompt and generated text, and
// avoid quadratic rescans of large histories by checking the final ID first.
pub fn continuation(prompt: []const u32, generated: []const u32, dest: []i32) bool {
    if (generated.len < 8 or dest.len == 0 or dest.len >= rows) return false;
    const tail = generated[generated.len - 8 ..];
    for ([_][]const u32{ prompt, generated }) |src| {
        if (src.len < 8 + dest.len) continue;
        var end = src.len - dest.len;
        while (end >= 8) : (end -= 1) {
            if (src[end - 1] != tail[7] or !std.mem.eql(u32, tail, src[end - 8 .. end])) continue;
            for (dest, src[end..][0..dest.len]) |*d, v| d.* = @intCast(v);
            return true;
        }
    }
    return false;
}

test "all widths fit, reject a duplicate, bad position, invalid token or shape" {
    const t = std.testing;
    var b = Batch{ .slots = .{ 3, 2, 1, 0 }, .pos = .{ 100, 140, 200, 50 } };
    for (widths, 1..) |k, n| try b.validate(n, k, 4, 256, 512);
    try t.expectError(error.VerifyBatchTooLarge, b.validate(5, 3, 4, 256, 512));
    try t.expectError(error.VerifyBatchTooLarge, b.validate(3, 6, 4, 256, 512));
    try t.expectError(error.VerifyBatchTooLarge, b.validate(0, 0, 4, 256, 512));
    b.slots[2] = 3;
    try t.expectError(error.InvalidDraft, b.validate(4, 6, 4, 256, 512));
    b.slots[2] = 1;
    b.pos[1] = 245;
    try t.expectError(error.InvalidDraft, b.validate(2, 12, 4, 256, 512));
    b.pos[1] = 244;
    try b.validate(2, 12, 4, 256, 512);
    b.ids[23] = 512;
    try t.expectError(error.InvalidDraft, b.validate(2, 12, 4, 256, 512));
}

test "verify every rejection location independently and never emit past EOS" {
    const t = std.testing;
    var b = Batch{};
    for (&b.ids, 0..) |*v, i| v.* = @intCast(100 + i);
    for (widths, 1..) |k, n| {
        for (0..k) |cut| {
            var preds: [rows]i32 = @splat(-1);
            for (0..n) |i| {
                const end = (i + cut) % k;
                for (0..end) |j| preds[i * k + j] = b.ids[i * k + j + 1];
                preds[i * k + end] = 777;
            }
            const result = try accept(&b, &preds, n, k, 1024);
            for (0..n) |i| {
                const count = (i + cut) % k + 1;
                try t.expectEqual(count, result.len[i]);
                try t.expectEqual(777, result.tokens[i * k + count - 1]);
            }
        }
    }
    var preds: [rows]i32 = @splat(-1);
    preds[0] = chat.Special.eos;
    b.ids[1] = chat.Special.eos;
    const result = try accept(&b, &preds, 1, 24, 1024);
    try t.expectEqual(1, result.len[0]);
    preds[0] = 1024;
    try t.expectError(error.InvalidDraft, accept(&b, &preds, 1, 24, 1024));
}

test "find a verified suffix outside the old 8k window, ignoring incomplete matches" {
    const t = std.testing;
    var p: [9000]u32 = @splat(0);
    for (p[12..36], 1..) |*v, i| v.* = @intCast(i);
    @memcpy(p[8992..], p[12..20]);
    var buf: [15]i32 = undefined;
    try t.expect(continuation(&p, p[12..20], &buf));
    for (buf, 9..) |v, i| try t.expectEqual(i, @as(usize, @intCast(v)));
    try t.expect(!continuation(&p, p[12..19], &buf));
    try t.expect(!continuation(&p, &.{ 1, 2, 3, 4, 5, 6, 7, 9 }, &buf));
}

pub fn strongPrompt(prompt: []const u32, generated: []const u32, look: usize) bool {
    const anchor = 16;
    if (generated.len < anchor or prompt.len < anchor or look > prompt.len - anchor) return false;
    const tail = generated[generated.len - anchor ..];
    var end = prompt.len - look;
    while (end >= anchor) : (end -= 1) {
        if (prompt[end - 1] == tail[anchor - 1] and std.mem.eql(u32, tail, prompt[end - anchor .. end])) return true;
    }
    return false;
}

test "a partial copy must have a longer anchor inside this request only" {
    const t = std.testing;
    var seq: [64]u32 = undefined;
    for (&seq, 0..) |*v, i| v.* = @intCast(100 + i);
    try t.expect(strongPrompt(&seq, seq[0..16], 5));
    try t.expect(strongPrompt(&seq, seq[2..59], 5));
    try t.expect(!strongPrompt(&seq, seq[0..15], 5));
    try t.expect(!strongPrompt(&seq, seq[2..60], 5));
    try t.expect(!strongPrompt(seq[0..8], seq[0..20], 0));
    try t.expect(!strongPrompt(&seq, seq[0..20], 9999));
    var other = seq;
    other[45] = 999;
    try t.expect(!strongPrompt(&seq, other[0..61], 2));
}
