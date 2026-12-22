const std = @import("std");

/// Official Mistral 5 Flash maximum output token ceiling (256K).
pub const max_output_tokens: u32 = 262144;

pub const Limit = struct {
    source: enum { server_default, max_tokens, max_completion_tokens } = .server_default,
    requested: u32 = max_output_tokens,

    pub fn parse(o: std.json.ObjectMap) !Limit {
        inline for (.{ .max_tokens, .max_completion_tokens }) |key| {
            if (o.get(@tagName(key))) |v| {
                if (v != .null) {
                    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32))
                        return error.InvalidOutputLimit;
                    const val: u32 = @intCast(v.integer);
                    if (val > max_output_tokens)
                        return error.OutputExceedsMaxLimit;
                    return .{ .source = key, .requested = val };
                }
            }
        }
        return .{};
    }

    pub fn effective(self: Limit, prompt: usize, context: u32) !u32 {
        if (prompt >= context) return error.ContextFull;
        const room = context - @as(u32, @intCast(prompt));
        if (self.source != .server_default and self.requested > room)
            return error.OutputExceedsContext;
        return @min(self.requested, room);
    }
};

pub fn thinking(o: std.json.ObjectMap) bool {
    if (o.get("enable_thinking")) |et| {
        if (et == .bool) return et.bool;
    }
    if (o.get("chat_template_kwargs")) |kw| {
        if (kw == .object) {
            if (kw.object.get("enable_thinking")) |et| {
                if (et == .bool) return et.bool;
            }
        }
    }
    if (o.get("reasoning_effort")) |effort| {
        if (effort == .string) {
            for ([_][]const u8{ "minimal", "low", "medium", "high", "xhigh", "max" }) |level| {
                if (std.mem.eql(u8, effort.string, level)) return true;
            }
        }
    }
    return false;
}

fn read(s: []const u8) !Limit {
    const json = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, s, .{});
    defer json.deinit();
    return Limit.parse(json.value.object);
}

test "defaults preserve room up to the last token of a 1M context" {
    const l = try read("{}");
    try std.testing.expect(l.source == .server_default);
    try std.testing.expectEqual(max_output_tokens, try l.effective(4096, 1048576));
    try std.testing.expectEqual(max_output_tokens, try l.effective(786432, 1048576));
    try std.testing.expectEqual(148576, try l.effective(900000, 1048576));
    try std.testing.expectEqual(1, try l.effective(1048575, 1048576));
    try std.testing.expectError(error.ContextFull, l.effective(1048576, 1048576));
}

test "explicit agent limit honors independent 256K cap and precedence" {
    const l = try read("{\"max_tokens\":1024,\"max_completion_tokens\":4096}");
    try std.testing.expect(l.source == .max_tokens);
    try std.testing.expectEqual(1024, try l.effective(12, 1048576));
    try std.testing.expectError(error.OutputExceedsContext, l.effective(1048000, 1048576));

    const cap = try read("{\"max_tokens\":262144}");
    try std.testing.expectEqual(262144, try cap.effective(786432, 1048576));
    try std.testing.expectError(error.OutputExceedsContext, cap.effective(786433, 1048576));

    try std.testing.expectError(error.OutputExceedsMaxLimit, read("{\"max_tokens\":262145}"));
    try std.testing.expectError(error.OutputExceedsMaxLimit, read("{\"max_completion_tokens\":262145}"));

    const alt = try read("{\"max_tokens\":null,\"max_completion_tokens\":32768}");
    try std.testing.expect(alt.source == .max_completion_tokens);
    try std.testing.expectEqual(32768, alt.requested);
    try std.testing.expectError(error.InvalidOutputLimit, read("{\"max_tokens\":0}"));
    try std.testing.expectError(error.InvalidOutputLimit, read("{\"max_tokens\":-1}"));
    try std.testing.expectError(error.InvalidOutputLimit, read("{\"max_tokens\":4294967296}"));
}

test "chat thinking defaults off, explicit flags and effort work" {
    for ([_][]const u8{ "{}", "{\"reasoning_effort\":\"none\"}", "{\"enable_thinking\":false,\"reasoning_effort\":\"high\"}", "{\"enable_thinking\":true}", "{\"chat_template_kwargs\":{\"enable_thinking\":true}}", "{\"reasoning_effort\":\"high\"}" }, 0..) |s, i| {
        const json = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, s, .{});
        defer json.deinit();
        try std.testing.expectEqual(i >= 3, thinking(json.value.object));
    }
}
