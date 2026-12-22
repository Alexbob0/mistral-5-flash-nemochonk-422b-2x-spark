//! Tekken v15 prompt formatter with control tokens inserted only by the server.
const std = @import("std");
const Tekken = @import("tekken").Tekken;
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Ids = std.ArrayList(u32);

pub const Special = struct {
    pub const bos: u32 = 1;
    pub const eos: u32 = 2;
    pub const inst: u32 = 3;
    pub const inst_end: u32 = 4;
    pub const tools: u32 = 5;
    pub const tools_end: u32 = 6;
    pub const results: u32 = 7;
    pub const results_end: u32 = 8;
    pub const calls: u32 = 9;
    pub const system: u32 = 17;
    pub const system_end: u32 = 18;
    pub const args: u32 = 32;
    pub const think: u32 = 34;
    pub const think_end: u32 = 35;
    pub const settings: u32 = 36;
    pub const settings_end: u32 = 37;
};

const Function = struct {
    name: []const u8,
    description: []const u8,
    parameters: Value,
};
pub const Tool = struct {
    type: []const u8 = "function",
    function: Function,
};

pub const Options = struct {
    tools: []const Tool = &.{},
    parallel: bool = true,
    no_think: bool = false,
    lab_effort: ?[]const u8 = null,

    pub fn parse(arena: Allocator, request: std.json.ObjectMap) !Options {
        const no_think = !@import("limits.zig").thinking(request);
        if (request.get("tool_choice")) |choice| {
            if (choice == .string and eq(choice.string, "none")) return .{ .no_think = no_think };
            if (choice != .null and (choice != .string or !eq(choice.string, "auto")))
                return error.UnsupportedToolChoice;
        }
        const tools = request.get("tools") orelse return .{ .no_think = no_think };
        if (tools == .null) return .{ .no_think = no_think };
        if (tools != .array) return error.InvalidTools;
        const list = try arena.alloc(Tool, tools.array.items.len);
        for (tools.array.items, 0..) |tool, i| {
            if (!eq(try field(tool, "type"), "function")) return error.InvalidTools;
            const f = tool.object.get("function") orelse return error.InvalidTools;
            const name = try field(f, "name");
            if (name.len == 0) return error.InvalidTools;
            const description = if (f.object.get("description")) |d| switch (d) {
                .string => d.string,
                .null => "",
                else => return error.InvalidTools,
            } else "";
            const params = f.object.get("parameters") orelse Value{ .object = .empty };
            if (params != .object) return error.InvalidTools;
            list[i] = .{ .function = .{ .name = name, .description = description, .parameters = params } };
        }
        const parallel = request.get("parallel_tool_calls") orelse Value{ .bool = true };
        if (parallel != .bool and parallel != .null) return error.InvalidTools;
        return .{ .tools = list, .parallel = parallel == .null or parallel.bool, .no_think = no_think };
    }

    pub fn allows(self: Options, name: []const u8) bool {
        for (self.tools) |tool| if (eq(tool.function.name, name)) return true;
        return false;
    }
};

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn field(obj: Value, key: []const u8) ![]const u8 {
    if (obj != .object) return error.InvalidMessage;
    const v = obj.object.get(key) orelse return error.InvalidMessage;
    if (v != .string) return error.InvalidMessage;
    return v.string;
}

fn content(arena: Allocator, msg: Value) ![]const u8 {
    const v = msg.object.get("content") orelse return "";
    if (v == .string) return v.string;
    if (v == .null) return "";
    if (v != .array) return error.InvalidMessage;
    var joined: std.ArrayList(u8) = .empty;
    for (v.array.items) |part| {
        if (part == .object and part.object.contains("text"))
            try joined.appendSlice(arena, try field(part, "text"));
    }
    return joined.items;
}

// Match json.dumps(..., ensure_ascii=False) separators without altering strings.
fn promptJson(arena: Allocator, value: anytype) ![]const u8 {
    const compact = try std.json.Stringify.valueAlloc(arena, value, .{});
    var out: std.ArrayList(u8) = .empty;
    var quoted = false;
    var escape = false;
    for (compact) |c| {
        try out.append(arena, c);
        if (escape) {
            escape = false;
        } else if (c == '\\') {
            escape = true;
        } else if (c == '"') {
            quoted = !quoted;
        } else if (!quoted and (c == ',' or c == ':')) {
            try out.append(arena, ' ');
        }
    }
    return out.items;
}

fn text(a: Allocator, tk: *const Tekken, ids: *Ids, s: []const u8) !void {
    const enc = try tk.encode(s, false);
    defer tk.a.free(enc);
    try ids.appendSlice(a, enc);
}

fn block(a: Allocator, tk: *const Tekken, ids: *Ids, start: u32, end: u32, s: []const u8) !void {
    try ids.append(a, start);
    try text(a, tk, ids, s);
    try ids.append(a, end);
}

/// V15 uses positional results, so restore call order from API IDs before omitting them.
fn history(a: Allocator, arena: Allocator, tk: *const Tekken, ids: *Ids, calls: []const Value, following: []const Value) !void {
    if (following.len < calls.len) return error.MissingToolResult;
    var results: std.StringHashMapUnmanaged(Value) = .empty;
    for (following[0..calls.len]) |result| {
        if (!eq(try field(result, "role"), "tool")) return error.MissingToolResult;
        const id = try field(result, "tool_call_id");
        if (id.len == 0 or results.contains(id)) return error.InvalidToolId;
        try results.put(arena, id, result);
    }
    for (calls) |call| {
        if (!eq(try field(call, "type"), "function")) return error.InvalidToolCall;
        const f = call.object.get("function") orelse return error.InvalidToolCall;
        const name = try field(f, "name");
        const raw = f.object.get("arguments") orelse return error.InvalidToolCall;
        const args = if (raw == .string) try std.json.parseFromSliceLeaky(Value, arena, raw.string, .{}) else raw;
        if (name.len == 0 or args != .object) return error.InvalidToolCall;
        try ids.append(a, Special.calls);
        try text(a, tk, ids, name);
        try ids.append(a, Special.args);
        try text(a, tk, ids, try promptJson(arena, args));
    }
    try ids.append(a, Special.eos);
    for (calls) |call| {
        const pair = results.fetchRemove(try field(call, "id")) orelse return error.InvalidToolId;
        try block(a, tk, ids, Special.results, Special.results_end, try content(arena, pair.value));
    }
}

pub fn formatMessages(a: Allocator, tk: *const Tekken, messages: []const Value, opts: Options) ![]u32 {
    var scratch = std.heap.ArenaAllocator.init(a);
    defer scratch.deinit();
    const arena = scratch.allocator();
    var ids: Ids = .empty;
    errdefer ids.deinit(a);
    try ids.append(a, Special.bos);
    var first_user = true;
    var settings_pending = opts.lab_effort;
    var i: usize = 0;
    while (i < messages.len) : (i += 1) {
        const m = messages[i];
        const role = try field(m, "role");
        const body = try content(arena, m);
        if (!eq(role, "system") and !eq(role, "developer")) {
            if (settings_pending) |effort| {
                if (!eq(effort, "low") and !eq(effort, "high") and !eq(effort, "max")) return error.InvalidMessage;
                try block(a, tk, &ids, Special.settings, Special.settings_end, try promptJson(arena, .{ .reasoning_effort = effort }));
                settings_pending = null;
            }
        }
        if (eq(role, "system") or eq(role, "developer")) {
            try block(a, tk, &ids, Special.system, Special.system_end, body);
        } else if (eq(role, "assistant")) {
            try text(a, tk, &ids, body);
            if (m.object.get("tool_calls")) |calls| {
                if (calls != .null) {
                    if (calls != .array) return error.InvalidToolCall;
                    try history(a, arena, tk, &ids, calls.array.items, messages[i + 1 ..]);
                    i += calls.array.items.len;
                    continue;
                }
            }
            try ids.append(a, Special.eos);
        } else if (eq(role, "tool")) {
            return error.UnmatchedToolResult;
        } else {
            if (first_user and opts.tools.len > 0)
                try block(a, tk, &ids, Special.tools, Special.tools_end, try promptJson(arena, opts.tools));
            first_user = false;
            const parts = m.object.get("content");
            if (parts != null and parts.? == .array) {
                try ids.append(a, Special.inst);
                for (parts.?.array.items) |part| {
                    if (part != .object) return error.InvalidMessage;
                    if (part.object.get("text") != null) {
                        try text(a, tk, &ids, try field(part, "text"));
                    } else if (eq(try field(part, "type"), "q45_pixels")) {
                        try @import("images.zig").append(a, &ids, part);
                    } else return error.InvalidMessage;
                }
                try ids.append(a, Special.inst_end);
            } else try block(a, tk, &ids, Special.inst, Special.inst_end, body);
        }
    }
    if (first_user and opts.tools.len != 0) return error.MissingUser;
    if (opts.no_think) {
        try ids.append(a, Special.think);
        try ids.append(a, Special.think_end);
    }
    return ids.toOwnedSlice(a);
}

test "v15 private settings match the reference token for token" {
    const t = std.testing;
    const a = t.allocator;
    const path = std.c.getenv("FLASH_TEST_MODEL") orelse return error.SkipZigTest;
    var tk = try Tekken.load(std.testing.io, a, std.mem.span(path));
    defer tk.deinit();
    const src = try std.json.parseFromSlice(Value, a,
        \\[{"role":"system","content":"System."},{"role":"user","content":"Hello."}]
    , .{});
    defer src.deinit();
    const m = src.value.array.items;
    {
        const ids = try formatMessages(a, &tk, m, .{ .lab_effort = "low" });
        defer a.free(ids);
        try t.expectEqualSlices(u32, &.{ 1, 17, 7293, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 21424, 1046, 4 }, ids);
    }
    {
        const ids = try formatMessages(a, &tk, m[1..], .{ .lab_effort = "low" });
        defer a.free(ids);
        try t.expectEqualSlices(u32, &.{ 1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 21424, 1046, 4 }, ids);
    }
    {
        const ids = try formatMessages(a, &tk, m, .{ .lab_effort = "high" });
        defer a.free(ids);
        try t.expectEqualSlices(u32, &.{ 1, 17, 7293, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 1046, 4 }, ids);
    }
    {
        const ids = try formatMessages(a, &tk, m[1..], .{ .lab_effort = "high" });
        defer a.free(ids);
        try t.expectEqualSlices(u32, &.{ 1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 1046, 4 }, ids);
    }
    {
        const ids = try formatMessages(a, &tk, m, .{ .lab_effort = "max" });
        defer a.free(ids);
        try t.expectEqualSlices(u32, &.{ 1, 17, 7293, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 21424, 1046, 4 }, ids);
    }
    {
        const ids = try formatMessages(a, &tk, m[1..], .{ .lab_effort = "max" });
        defer a.free(ids);
        try t.expectEqualSlices(u32, &.{ 1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 21424, 1046, 4 }, ids);
    }
}
