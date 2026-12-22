//! Offline-only pre-service scoring. Both ranks consume the same fixed input.
const std = @import("std");
const engine_mod = @import("cuda_engine.zig");
const Allocator = std.mem.Allocator;
const types21 = @import("cuda_types.zig");
extern "c" fn fopen([*:0]const u8, [*:0]const u8) ?*anyopaque;
extern "c" fn fread(*anyopaque, usize, usize, *anyopaque) usize;
extern "c" fn fwrite(*const anyopaque, usize, usize, *anyopaque) usize;
extern "c" fn fclose(*anyopaque) c_int;

fn score21(eng: *engine_mod.Engine, a: Allocator, input_name: [*:0]const u8, output_name: [*:0]const u8, extended: bool) !void {
    const input = fopen(input_name, "rb") orelse return error.OpenCases;
    defer _ = fclose(input);
    const output = fopen(if (eng.tp.rank == 0) output_name else "/dev/null", "wb") orelse return error.OpenScores;
    var output_open = true;
    errdefer if (output_open) {
        _ = fclose(output);
    };
    const logits = try a.alloc(u8, 2 * @as(usize, eng.cfg.vocab_size));
    defer a.free(logits);
    const ids = try a.alloc(i32, eng.prefill_chunk);
    defer a.free(ids);
    const pos = try a.alloc(i32, eng.prefill_chunk);
    defer a.free(pos);
    for (pos, 0..) |*v, i| v.* = @intCast(i);
    var cases: usize = 0;
    var total: usize = 0;
    while (true) {
        var header: [2]u32 = undefined;
        const got = fread(&header, 4, 2, input);
        if (got == 0) break;
        if (got != 2) return error.BadCase;
        const n: usize = header[0];
        const start: usize = header[1];
        if (n > ids.len or start < 1 or start >= n) return error.BadLength;
        if (fread(@ptrCast(ids.ptr), 4, n, input) != n) return error.Truncated;
        for (ids[0..n]) |v| if (v < 0 or v >= eng.cfg.vocab_size) return error.BadToken;
        try eng.resetSlot(0);
        try eng.cuda.zeroAsync(eng.d_seq_slots, 4, eng.stream);
        try eng.cuda.zeroAsync(eng.d_slot_ids, n * 4, eng.stream);
        try eng.cuda.htodAsync(eng.d_token_ids, std.mem.sliceAsBytes(ids[0..n]), eng.stream);
        try eng.cuda.htodAsync(eng.d_positions, std.mem.sliceAsBytes(pos[0..n]), eng.stream);
        eng.dsa_start = 0;
        eng.is_prefill = true;
        eng.prefill_skip_dsa_topk = n <= eng.cfg.dsa.topk;
        try eng.recordBatch(1, @intCast(n), false, false, false);
        eng.prefill_skip_dsa_topk = false;
        eng.is_prefill = false;
        for (start..n) |j| {
            const h = eng.norm_buf + (j - 1) * eng.cfg.dim * 2;
            try types21.launchLmHeadFullLogits(eng, h, eng.logits_buf, 1);
            try eng.cuda.syncStream(eng.stream);
            if (eng.tp.rank == 0) {
                try eng.cuda.dtoh(logits, eng.logits_buf);
                if (fwrite(@ptrCast(logits.ptr), 1, logits.len, output) != logits.len) return error.WriteFailed;
            }
            total += 1;
        }

        cases += 1;
        if (cases % 10 == 0 or cases == 1) std.debug.print("[KL21] {d} cases {d} tokens\n", .{ cases, total });
    }
    try eng.resetSlot(0);
    try eng.cuda.syncStream(eng.stream);
    if (extended) {
        if (cases != 8 or total != 64) return error.BadExtendedTotal;
    } else if (cases != 204 or total != 6536) return error.BadTotal;
    output_open = false;
    if (fclose(output) != 0) return error.FlushFailed;
    std.debug.print("[KL21] done {d} cases {d} tokens\n", .{ cases, total });
}

// Only run on the fixed calibration stream before the listener starts.
// Synchronous capture is deliberately separate from every timed iteration.
pub fn capture(eng: *engine_mod.Engine, dst: u64, b: i32) !void {
    if (b != 12288 or eng.route_layer >= 128) return error.BadCapture;
    const li = eng.route_layer;
    try eng.cuda.syncStream(eng.branch.stream);
    const n: usize = @intCast(b);
    const routes = n * 10;
    const full = li == 12 or li == 16;
    const bytes = 4 * routes + @as(usize, if (full) 4 * routes + n * 1536 * 4 else 0);
    const data = try eng.a.alloc(u8, bytes);
    defer eng.a.free(data);
    try eng.cuda.dtoh(data[0 .. routes * 4], eng.top_ids);
    if (full) {
        try eng.cuda.dtoh(data[4 * routes .. 8 * routes], eng.top_weights);
        try eng.cuda.dtoh(data[8 * routes ..][0 .. n * 3072], eng.latent_in);
        try eng.cuda.dtoh(data[8 * routes + n * 3072 ..], dst);
    }
    var buf: [128]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "/scores/r{d}-l{d}.bin\x00", .{ eng.tp.rank, li });
    const f = fopen(@ptrCast(name.ptr), "wb") orelse return error.OpenCapture;
    const ok = fwrite(data.ptr, 1, data.len, f) == data.len;
    if (fclose(f) != 0 or !ok) return error.CaptureWrite;
}

pub fn validate(eng: *engine_mod.Engine, a: Allocator, io: std.Io) !void {
    if (!eng.gdp_wy or !eng.stream_prio or !eng.moe_mxfp8 or eng.num_slots != 2 or eng.cfg.n_layers > 128) return error.BadValidationRecipe;
    try score21(eng, a, "/build23/cases.bin", "/scores/7d.bf16", false);
    try score21(eng, a, "/build23/edges.bin", "/scores/edges.bf16", true);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, "/build23/profile.bin", a, .limited(60000));
    defer a.free(text);
    var ids: [12288]u32 = undefined;
    if (text.len != @sizeOf(@TypeOf(ids))) return error.BadCapture;
    @memcpy(std.mem.asBytes(&ids), text);
    for (ids) |id| if (id >= eng.cfg.vocab_size) return error.BadToken;
    eng.profile_prefill = 0;
    eng.capture_routes = true;
    _ = try eng.validationPrefill(&ids);
    eng.capture_routes = false;
    eng.profile_prefill = 2;
    for (0..6) |i| {
        eng.sample_routes = i % 2 == 1;
        const token = try eng.validationPrefill(&ids);
        std.debug.print("[W8 profile] rank={d} trial={d} detailed={} token={d}\n", .{ eng.tp.rank, i, eng.sample_routes, token });
    }
    eng.sample_routes = false;
    eng.profile_prefill = 0;
    eng.prefix.invalidateSlot(0);
    try eng.resetState();
    try eng.cuda.sync();
    std.debug.print("[W8 validated] rank={d} production tracing disabled\n", .{eng.tp.rank});
}
