// CPU-only entry point for the same checks that precede CUDA allocation.
const std = @import("std");
const config = @import("config.zig");
const plan = @import("tp_plan.zig");
const types = @import("cuda_types.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const dir = args.next() orelse return error.MissingModelDir;
    const manifest = args.next() orelse return error.MissingManifest;
    const rank = try std.fmt.parseInt(u32, args.next() orelse return error.MissingRank, 10);
    const tp = plan.TpConfig{ .size = 2, .rank = rank };
    var cfg = try config.Config.load(init.io, a, dir);
    defer cfg.deinit(a);
    try tp.validate(&cfg);
    var scan = try types.scanIndexOrManifest(a, init.io, dir, manifest, null, &cfg, tp);
    defer scan.deinit(a);
    if (!scan.anyExl3() or !scan.has_dsa_indexer) return error.ExpectedExl3AndDSA;
    std.debug.print("rank {d}: {d} blocks, expert geometry OK, EXL3 and DSA present, MTP compatible={}\n", .{ rank, cfg.layers.len, scan.mtp_compatible });
}
