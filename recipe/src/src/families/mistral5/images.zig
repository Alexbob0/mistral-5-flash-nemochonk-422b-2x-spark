//! Private patch IDs encode (unique cache entry, row). Both ranks retain them
//! for prefix comparison. Only real vocabulary IDs enter the CUDA lookup.
const std = @import("std");
const Value = std.json.Value;
const base: u32 = 0x40000000;
const row_bytes = 5632 * 2;
extern "c" fn fopen([*:0]const u8, [*:0]const u8) ?*anyopaque;
extern "c" fn fclose(*anyopaque) c_int;
extern "c" fn fseek(*anyopaque, c_long, c_int) c_int;
extern "c" fn ftell(*anyopaque) c_long;
extern "c" fn fread(*anyopaque, usize, usize, *anyopaque) usize;

fn open(id: u32) !*anyopaque {
    var buf: [80]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "recipe/runtime/vision-cache/{d}.bf16\x00", .{id});
    return fopen(@ptrCast(name.ptr), "rb") orelse error.MissingEmbedding;
}
fn number(part: Value, key: []const u8, max: i64) !u32 {
    const value = part.object.get(key) orelse return error.InvalidImage;
    if (value != .integer or value.integer < 1 or value.integer > max) return error.InvalidImage;
    return @intCast(value.integer);
}
pub fn append(a: std.mem.Allocator, ids: *std.ArrayList(u32), part: Value) !void {
    const id = try number(part, "entry", 1048575);
    const w = try number(part, "cols", 32);
    const h = try number(part, "rows", 32);
    const file = try open(id);
    defer _ = fclose(file);
    if (fseek(file, 0, 2) != 0 or ftell(file) != w * h * row_bytes) return error.InvalidImage;
    for (0..h) |y| {
        for (0..w) |x| try ids.append(a, base + id * 1024 + @as(u32, @intCast(y * w + x)));
        try ids.append(a, if (y + 1 == h) 13 else 12);
    }
}
pub fn imageToken(id: u32) bool {
    return id >= base;
}

// The vocabulary is row-sharded. Rank 0 owns IMG=10, so inject the full
// projected embedding there before the existing TP sum. Rank 1 contributes zero.
pub fn inject(engine: anytype, ids: []const u32) !void {
    if (engine.cfg.dim != 5632 or engine.tp.rank != 0) return error.BadVisionRank;
    var i: usize = 0;
    while (i < ids.len) {
        if (!imageToken(ids[i])) { i += 1; continue; }
        const key = ids[i] - base;
        const f = try open(key / 1024);
        defer _ = fclose(f);
        if (fseek(f, @intCast((key % 1024) * row_bytes), 0) != 0) return error.InvalidImage;
        var end = i + 1;
        while (end < ids.len and ids[end] == ids[i] + end - i and end - i < 32) end += 1;
        const tmp = try std.heap.c_allocator.alloc(u8, (end-i) * row_bytes);
        defer std.heap.c_allocator.free(tmp);
        if (fread(tmp.ptr, 1, tmp.len, f) != tmp.len) return error.InvalidImage;
        try engine.cuda.htodAsync(engine.norm_buf + i * row_bytes, tmp, engine.stream);
        try engine.cuda.syncStream(engine.stream);
        i = end;
    }
}
