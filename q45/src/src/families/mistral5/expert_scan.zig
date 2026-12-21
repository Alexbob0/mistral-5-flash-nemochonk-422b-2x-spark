//! CPU-only validation of all local expert tensors before any device allocation.
const std = @import("std");
const Config = @import("config.zig").Config;
const plan = @import("tp_plan.zig");
const Value = std.json.Value;
fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}
pub fn digest(data: []const u8) [32]u8 {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &hash, .{});
    return hash;
}

pub fn canonical(s: []const u8) !usize {
    const n = std.fmt.parseInt(usize, s, 10) catch return error.BadExpertName;
    var buf: [32]u8 = undefined;
    if (!eq(s, try std.fmt.bufPrint(&buf, "{d}", .{n}))) return error.BadExpertName;
    return n;
}
const Part = enum { trellis, suh, svh, mul1, weight, weight_scale };
const Projection = struct {
    seen: [6]bool = @splat(false),
    fn complete(self: Projection) !bool {
        const ex = self.seen[0];
        for (self.seen, 0..) |present, i| if (present != ((i < 4) == ex)) return error.IncompleteExpertWeights;
        return ex;
    }
};
const Span = struct {
    lo: i64,
    hi: i64,
    fn less(_: void, l: Span, r: Span) bool {
        return l.lo < r.lo;
    }
};
const Expected = struct {
    input: usize,
    output: usize,
    k: usize,
    part: Part,
    fn check(self: Expected, file: std.Io.File, io: std.Io, base: u64, size: u64, entry: Value) !Span {
        const x = self.input;
        const y = self.output;
        const dtype: []const u8 = switch (self.part) {
            .trellis => "I16",
            .suh, .svh => "F16",
            .mul1 => "I32",
            .weight, .weight_scale => "U8",
        };
        const shape: []const usize = switch (self.part) {
            .trellis => &.{ x / 16, y / 16, self.k * 16 },
            .suh => &.{x},
            .svh => &.{y},
            .mul1 => &.{},
            .weight => &.{ y, x / 2 },
            .weight_scale => &.{ y, x / 32 },
        };
        if (entry != .object) return error.BadExpertHeader;
        const ty = entry.object.get("dtype") orelse return error.BadExpertHeader;
        if (ty != .string or !eq(ty.string, dtype)) return error.BadExpertDtype;
        const dims = entry.object.get("shape") orelse return error.BadExpertHeader;
        if (dims != .array or dims.array.items.len != shape.len) return error.BadExpertShape;
        var bytes: usize = switch (self.part) {
            .mul1 => 4,
            .weight, .weight_scale => 1,
            else => 2,
        };
        for (dims.array.items, shape) |d, n| {
            if (d != .integer or d.integer != n) return error.BadExpertShape;
            bytes *= n;
        }
        const offsets = entry.object.get("data_offsets") orelse return error.BadExpertHeader;
        if (offsets != .array or offsets.array.items.len != 2) return error.BadExpertOffsets;
        const o = offsets.array.items;
        if (o[0] != .integer or o[1] != .integer or o[0].integer < 0 or o[1].integer < o[0].integer or
            o[1].integer > size - base or o[1].integer - o[0].integer != bytes) return error.BadExpertOffsets;
        if (self.part == .mul1) {
            var word: [4]u8 = undefined;
            if (try file.readPositionalAll(io, &word, base + @as(u64, @intCast(o[0].integer))) != 4 or
                std.mem.readInt(u32, &word, .little) != plan.EXL3_MUL1_MAGIC) return error.BadExl3Mul1Magic;
        }
        return .{ .lo = o[0].integer, .hi = o[1].integer };
    }
};

fn layerIndex(cfg: *const Config, s: []const u8) !usize {
    if (eq(s, "mtp_layers.0")) return cfg.layers.len;
    if (!std.mem.startsWith(u8, s, "layers.")) return error.BadExpertLayer;
    const id = try canonical(s[7..]);
    for (cfg.layers, 0..) |l, i| if (l.ffn == .moe and l.ckpt_index == id) return i;
    return error.BadExpertLayer;
}

pub fn validate(a: std.mem.Allocator, io: std.Io, dir: []const u8, root: std.json.ObjectMap, cfg: *const Config, tp: plan.TpConfig, scan: anytype) !void {
    if (root.get("rank")) |r| if (r != .integer or r.integer != tp.rank) return error.BadManifestRank;
    const wm = root.get("weight_map").?.object;
    const count: usize = tp.localExperts(cfg);
    if (count == 0) return error.BadExpertCount;
    const mtp = cfg.layers.len;
    const seen = try a.alloc([2]Projection, (mtp + 1) * count);
    defer a.free(seen);
    @memset(seen, @splat(.{}));
    const bits = try a.alloc(u8, mtp + 1);
    defer a.free(bits);
    @memset(bits, 0);
    const w2_declared = try a.alloc(bool, mtp + 1);
    defer a.free(w2_declared);
    @memset(w2_declared, false);
    for ([_][]const u8{ "w1_k_bits", "w2_k_bits" }, 0..) |key, j| {
        const m = root.get(key) orelse continue;
        if (m != .object) return error.BadExpertK;
        var it = m.object.iterator();
        while (it.next()) |e| {
            var buf: [64]u8 = undefined;
            const i = if (eq(e.key_ptr.*, "mtp_0")) mtp else try layerIndex(cfg, try std.fmt.bufPrint(&buf, "layers.{s}", .{e.key_ptr.*}));
            const v = e.value_ptr.*;
            if (v != .integer or (v.integer != 2 and v.integer != 3)) return error.BadExpertK;
            if (j == 0) bits[i] = @intCast(v.integer) else {
                if (v.integer != 3) return error.BadExpertK;
                w2_declared[i] = true;
            }
        }
    }
    const Entries = std.ArrayList(struct { name: []const u8, expected: Expected });
    var files: std.StringHashMapUnmanaged(Entries) = .empty;
    defer {
        var vals = files.valueIterator();
        while (vals.next()) |v| v.deinit(a);
        files.deinit(a);
    }
    var has_mtp = scan.mtp_compatible or bits[mtp] != 0 or w2_declared[mtp];
    var it = wm.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const split = std.mem.indexOf(u8, name, ".experts.") orelse continue;
        const i = try layerIndex(cfg, name[0..split]);
        if (i == mtp) has_mtp = true;
        var parts = std.mem.splitScalar(u8, name[split + 9 ..], '.');
        const id = try canonical(parts.next().?);
        if (id >= cfg.moe.num_experts) return error.BadExpertName;
        const local = tp.localExpertIndex(cfg, id) orelse continue;
        const proj = parts.next() orelse return error.BadExpertName;
        const j: usize = if (eq(proj, "w1")) 0 else if (eq(proj, "w2")) 1 else return error.BadExpertName;
        const part = std.meta.stringToEnum(Part, parts.next() orelse return error.BadExpertName) orelse return error.BadExpertName;
        if (parts.next() != null or e.value_ptr.* != .string) return error.BadExpertName;
        const flag = &seen[i * count + local][j].seen[@backingInt(part)];
        if (flag.*) return error.DuplicateExpertWeight;
        flag.* = true;
        const g = try files.getOrPut(a, e.value_ptr.string);
        if (!g.found_existing) g.value_ptr.* = .empty;
        const layer_hidden: u32 = if (i == mtp) cfg.moe.expert_hidden_dim else cfg.moe.hiddenDimForLayer(cfg.layers[i].ckpt_index);
        try g.value_ptr.append(a, .{ .name = name, .expected = .{
            .input = if (j == 0) cfg.moe.expert_latent_dim else layer_hidden,
            .output = if (j == 0) layer_hidden else cfg.moe.expert_latent_dim,
            .k = if (j == 0 and bits[i] != 0) bits[i] else 3,
            .part = part,
        } });
    }
    for (0..mtp + 1) |i| {
        if (if (i == mtp) !has_mtp else cfg.layers[i].ffn != .moe) continue;
        const group = seen[i * count ..][0..count];
        const ex1 = try group[0][0].complete();
        const ex2 = try group[0][1].complete();
        for (group) |p| if (try p[0].complete() != ex1 or try p[1].complete() != ex2) return error.MixedExpertFormat;
        if ((!ex1 and bits[i] != 0) or (!ex2 and w2_declared[i])) return error.BadExpertK;
        const k: u8 = if (!ex1) 0 else if (bits[i] == 0) 3 else bits[i];
        if (i == mtp) {
            scan.mtp_w1_exl3_k = k;
            scan.mtp_w2_exl3 = ex2;
        } else {
            scan.layer_w1_exl3_k[i] = k;
            scan.layer_w2_exl3[i] = ex2;
        }
        scan.has_exl3_w1 = scan.has_exl3_w1 or ex1;
        scan.has_exl3_w2 = scan.has_exl3_w2 or ex2;
    }
    var shards = files.iterator();
    while (shards.next()) |shard| {
        const key = shard.key_ptr.*;
        const path = if (std.fs.path.isAbsolute(key)) try a.dupe(u8, key) else try std.fs.path.join(a, &.{ dir, key });
        defer a.free(path);
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = (try file.stat(io)).size;
        var len: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &len, 0) != 8) return error.BadSafetensors;
        const n = std.mem.readInt(u64, &len, .little);
        if (n == 0 or n > 128 << 20 or n + 8 > size) return error.BadSafetensors;
        const buf = try a.alloc(u8, @intCast(n));
        defer a.free(buf);
        if (try file.readPositionalAll(io, buf, 8) != n) return error.BadSafetensors;
        try scan.headers.put(a, digest(key), digest(buf));
        const hdr = std.json.parseFromSlice(Value, a, buf, .{}) catch |err| switch (err) {
            error.DuplicateField => return error.DuplicateExpertWeight,
            else => return err,
        };
        defer hdr.deinit();
        if (hdr.value != .object) return error.BadSafetensors;
        const spans = try a.alloc(Span, shard.value_ptr.items.len);
        defer a.free(spans);
        for (shard.value_ptr.items, spans) |item, *span| {
            const entry = hdr.value.object.get(item.name) orelse return error.MissingExpertWeight;
            span.* = try item.expected.check(file, io, n + 8, size, entry);
        }
        std.mem.sort(Span, spans, {}, Span.less);
        for (spans[1..], spans[0 .. spans.len - 1]) |cur, prev| if (cur.lo < prev.hi) return error.OverlappingExpertWeights;
    }
}
