//! One-shot dual-HCA ConnectX-7 RoCEv2 RDMA AllReduce & Argmax exchange for Mistral 5 Flash TP=2.
//! Adapted directly from TensorFold's b12x "RoCEnante" exchange (zig/src/cuda/roce.zig, Apache-2.0).
//! Dynamically loads libibverbs.so.1 at runtime; probes both HCAs at init and fails closed to NCCL if unavailable.
const std = @import("std");
const cuda_api = @import("cuda_api.zig");
const Allocator = std.mem.Allocator;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUfunction = cuda_api.CUfunction;
const CUstream = cuda_api.CUstream;
const c = std.c;

pub const MAX_HCAS: usize = 2;
const SLOTS: usize = 2;
const FLAG_STRIDE: usize = 128;
const SEND_DEPTH: u32 = 256;
const PORT_NUM: u8 = 1;
const IDLE_SPINS: u64 = 20_000_000;
const SPIN_LIMIT: u32 = 100_000_000;
const PROBE_NAPS: u32 = 250_000;

// Control word indices inside ctrl[] (u32):
const C_SEQ: usize = 0;
const C_NBYTES: usize = 1; // + slot (0 or 1)
const C_ERROR: usize = 3;
const C_HCA: usize = 4;
const C_PROBE: usize = 8; // + hca (0 or 1)

// -- libibverbs ABI (rdma-core verbs.h, identical layout to zig/src/cuda/roce_verbs.zig) --
const Device = opaque {};
const Context = opaque {};
const Pd = opaque {};
const Cq = extern struct { context: *Context };
const Mr = extern struct { context: *Context, pd: *Pd, addr: ?*anyopaque, length: usize, handle: u32, lkey: u32, rkey: u32 };
const Qp = extern struct { context: *Context, qp_context: ?*anyopaque, pd: *Pd, send_cq: *Cq, recv_cq: *Cq, srq: ?*anyopaque, handle: u32, qp_num: u32 };
const QpCap = extern struct { max_send_wr: u32 = 0, max_recv_wr: u32 = 0, max_send_sge: u32 = 0, max_recv_sge: u32 = 0, max_inline_data: u32 = 0 };
const QpInitAttr = extern struct { qp_context: ?*anyopaque = null, send_cq: ?*Cq = null, recv_cq: ?*Cq = null, srq: ?*anyopaque = null, cap: QpCap = .{}, qp_type: c_int = 0, sq_sig_all: c_int = 0 };
const GlobalRoute = extern struct { dgid: [16]u8 = @splat(0), flow_label: u32 = 0, sgid_index: u8 = 0, hop_limit: u8 = 0, traffic_class: u8 = 0 };
const AhAttr = extern struct { grh: GlobalRoute = .{}, dlid: u16 = 0, sl: u8 = 0, src_path_bits: u8 = 0, static_rate: u8 = 0, is_global: u8 = 0, port_num: u8 = 0 };
const QpAttr = extern struct {
    qp_state: u32 = 0,
    cur_qp_state: u32 = 0,
    path_mtu: u32 = 0,
    path_mig_state: u32 = 0,
    qkey: u32 = 0,
    rq_psn: u32 = 0,
    sq_psn: u32 = 0,
    dest_qp_num: u32 = 0,
    qp_access_flags: u32 = 0,
    cap: QpCap = .{},
    ah_attr: AhAttr = .{},
    alt_ah_attr: AhAttr = .{},
    pkey_index: u16 = 0,
    alt_pkey_index: u16 = 0,
    en_sqd_async_notify: u8 = 0,
    sq_draining: u8 = 0,
    max_rd_atomic: u8 = 0,
    max_dest_rd_atomic: u8 = 0,
    min_rnr_timer: u8 = 0,
    port_num: u8 = 0,
    timeout: u8 = 0,
    retry_cnt: u8 = 0,
    rnr_retry: u8 = 0,
    alt_port_num: u8 = 0,
    alt_timeout: u8 = 0,
    rate_limit: u32 = 0,
    _tail: u32 = 0,
};
const Sge = extern struct { addr: u64, length: u32, lkey: u32 };
const SendWr = extern struct {
    wr_id: u64 = 0,
    next: ?*SendWr = null,
    sg_list: ?*Sge = null,
    num_sge: c_int = 0,
    opcode: u32 = 0,
    send_flags: u32 = 0,
    imm_data: u32 = 0,
    remote_addr: u64 = 0,
    rkey: u32 = 0,
    _tail: [128 - 52]u8 = @splat(0),
};
const Wc = extern struct { wr_id: u64, status: u32, opcode: u32, vendor_err: u32, _rest: [48 - 20]u8 };
const PortAttr = extern struct { bytes: [56]u8 align(8) };

comptime {
    std.debug.assert(@sizeOf(QpInitAttr) == 64 and @offsetOf(QpInitAttr, "cap") == 32 and @offsetOf(QpInitAttr, "qp_type") == 52);
    std.debug.assert(@sizeOf(AhAttr) == 32 and @offsetOf(AhAttr, "dlid") == 24 and @offsetOf(AhAttr, "port_num") == 30);
    std.debug.assert(@sizeOf(QpAttr) == 144 and @offsetOf(QpAttr, "ah_attr") == 56 and @offsetOf(QpAttr, "pkey_index") == 120);
    std.debug.assert(@offsetOf(QpAttr, "rnr_retry") == 132 and @offsetOf(QpAttr, "qp_access_flags") == 32);
    std.debug.assert(@sizeOf(SendWr) == 128 and @offsetOf(SendWr, "remote_addr") == 40 and @offsetOf(SendWr, "rkey") == 48);
    std.debug.assert(@sizeOf(Wc) == 48 and @offsetOf(Mr, "lkey") == 36 and @offsetOf(Qp, "qp_num") == 52);
}

const OPS_POLL_CQ: usize = 96;
const OPS_POST_SEND: usize = 208;
const PollCq = *const fn (*Cq, c_int, [*]Wc) callconv(.c) c_int;
const PostSend = *const fn (*Qp, *SendWr, *?*SendWr) callconv(.c) c_int;

const WR_RDMA_WRITE: u32 = 0;
const SEND_SIGNALED: u32 = 2;
const SEND_INLINE: u32 = 8;
const QPT_RC: c_int = 2;
const QPS_INIT: u32 = 1;
const QPS_RTR: u32 = 2;
const QPS_RTS: u32 = 3;
const PORT_ACTIVE: u32 = 4;
const ACCESS_LOCAL_WRITE: c_int = 1;
const ACCESS_REMOTE_WRITE: c_int = 2;
const QP_STATE: c_int = 1;
const QP_ACCESS_FLAGS: c_int = 8;
const QP_PKEY_INDEX: c_int = 16;
const QP_PORT: c_int = 32;
const QP_AV: c_int = 128;
const QP_PATH_MTU: c_int = 256;
const QP_TIMEOUT: c_int = 512;
const QP_RETRY_CNT: c_int = 1024;
const QP_RNR_RETRY: c_int = 2048;
const QP_RQ_PSN: c_int = 4096;
const QP_MAX_QP_RD_ATOMIC: c_int = 8192;
const QP_MIN_RNR_TIMER: c_int = 32768;
const QP_SQ_PSN: c_int = 65536;
const QP_MAX_DEST_RD_ATOMIC: c_int = 131072;
const QP_DEST_QPN: c_int = 1048576;

const VerbsApi = struct {
    ibv_get_device_list: *const fn (?*c_int) callconv(.c) ?[*]?*Device,
    ibv_free_device_list: *const fn ([*]?*Device) callconv(.c) void,
    ibv_get_device_name: *const fn (*Device) callconv(.c) ?[*:0]const u8,
    ibv_open_device: *const fn (*Device) callconv(.c) ?*Context,
    ibv_close_device: *const fn (*Context) callconv(.c) c_int,
    ibv_query_port: *const fn (*Context, u8, *PortAttr) callconv(.c) c_int,
    ibv_query_gid: *const fn (*Context, u8, c_int, *[16]u8) callconv(.c) c_int,
    ibv_alloc_pd: *const fn (*Context) callconv(.c) ?*Pd,
    ibv_dealloc_pd: *const fn (*Pd) callconv(.c) c_int,
    ibv_reg_mr: *const fn (*Pd, ?*anyopaque, usize, c_int) callconv(.c) ?*Mr,
    ibv_dereg_mr: *const fn (*Mr) callconv(.c) c_int,
    ibv_create_cq: *const fn (*Context, c_int, ?*anyopaque, ?*anyopaque, c_int) callconv(.c) ?*Cq,
    ibv_destroy_cq: *const fn (*Cq) callconv(.c) c_int,
    ibv_create_qp: *const fn (*Pd, *QpInitAttr) callconv(.c) ?*Qp,
    ibv_destroy_qp: *const fn (*Qp) callconv(.c) c_int,
    ibv_modify_qp: *const fn (*Qp, *QpAttr, c_int) callconv(.c) c_int,
    ibv_wc_status_str: *const fn (u32) callconv(.c) ?[*:0]const u8,
};

inline fn opsCall(comptime T: type, ctx: *Context, offset: usize) T {
    const slot: *const T = @ptrFromInt(@intFromPtr(ctx) + offset);
    return slot.*;
}

const Hca = struct {
    ctx: ?*Context = null,
    pd: ?*Pd = null,
    mr: ?*Mr = null,
    cq: ?*Cq = null,
    qp: ?*Qp = null,
    gid: [16]u8 = @splat(0),
    gid_index: c_int = 0,
    lid: u16 = 0,
    mtu: u32 = 0,
    outstanding: u32 = 0,
};

const HandshakeBlob = extern struct {
    ok: u32,
    n_hca: u32,
    slot_bytes: u64,
    max_bytes: u64,
    addr: u64,
    rkey: [MAX_HCAS]u32,
    mtu: [MAX_HCAS]u32,
    lid: [MAX_HCAS]u16,
    pad: [2]u16 = .{ 0, 0 },
    gid: [MAX_HCAS][16]u8,
    qpn: [MAX_HCAS]u32,
};

pub const Layout = struct {
    slot_bytes: usize,
    recv_off: usize,
    flags_off: usize,
    send_off: usize,
    ctrl_off: usize,
    total_bytes: usize,

    pub fn of(max_bytes: usize) Layout {
        const s = std.mem.alignForward(usize, max_bytes, 4096);
        const recv_off: usize = 0;
        const flags_off: usize = SLOTS * s;
        const send_off: usize = flags_off + SLOTS * MAX_HCAS * FLAG_STRIDE;
        const ctrl_off: usize = send_off + SLOTS * s;
        const total_bytes: usize = ctrl_off + 256;
        return .{
            .slot_bytes = s,
            .recv_off = recv_off,
            .flags_off = flags_off,
            .send_off = send_off,
            .ctrl_off = ctrl_off,
            .total_bytes = total_bytes,
        };
    }

    pub inline fn flagAt(self: Layout, slot: usize, hca: usize, n_hca: usize) usize {
        return self.flags_off + (slot * n_hca + hca) * FLAG_STRIDE;
    }
};

fn sleepUs(us: u32) void {
    var ts = c.timespec{ .sec = 0, .nsec = @as(isize, us) * 1000 };
    _ = c.nanosleep(&ts, null);
}

fn readSmallSysfs(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    const fd = c.open(path_z, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = c.close(fd);
    const n = c.read(fd, buf.ptr, buf.len);
    if (n <= 0) return null;
    return buf[0..@intCast(n)];
}

fn findGidIndex(hca_name: []const u8) !c_int {
    if (c.getenv("TF_ROCE_GID_INDEX") orelse c.getenv("NCCL_IB_GID_INDEX")) |env| {
        const s = std.mem.span(env);
        if (std.fmt.parseInt(c_int, s, 10)) |idx| return idx else |_| {}
    }
    var pbuf: [192]u8 = undefined;
    var rbuf: [64]u8 = undefined;
    var i: c_int = 0;
    while (i < 16) : (i += 1) {
        const ts = std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "/sys/class/infiniband/{s}/ports/1/gid_attrs/types/{d}", .{ hca_name, i }) catch continue;
        pbuf[ts.len] = 0;
        const t = readSmallSysfs(@ptrCast(pbuf[0..ts.len :0]), &rbuf) orelse continue;
        if (!std.mem.startsWith(u8, t, "RoCE v2")) continue;
        const gs = std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "/sys/class/infiniband/{s}/ports/1/gids/{d}", .{ hca_name, i }) catch continue;
        pbuf[gs.len] = 0;
        const g = readSmallSysfs(@ptrCast(pbuf[0..gs.len :0]), &rbuf) orelse continue;
        if (std.mem.startsWith(u8, g, "0000:0000:0000:0000:0000:ffff:")) return i;
    }
    return error.NoGid;
}

fn parseHcaNames(names: *[MAX_HCAS][64]u8, lens: *[MAX_HCAS]usize) u32 {
    const raw_ptr = c.getenv("TF_ROCE_HCA") orelse c.getenv("NCCL_IB_HCA") orelse return 0;
    const raw = std.mem.span(raw_ptr);
    var n: u32 = 0;
    var it = std.mem.tokenizeScalar(u8, raw, ',');
    while (it.next()) |w| {
        if (n == MAX_HCAS) break;
        var s = std.mem.trimStart(u8, std.mem.trim(u8, w, " "), "=^");
        if (std.mem.indexOfScalar(u8, s, ':')) |colon| s = s[0..colon];
        if (s.len == 0 or s.len > 63) continue;
        @memcpy(names[n][0..s.len], s);
        lens[n] = s.len;
        n += 1;
    }
    return n;
}

pub const RoceTp = struct {
    a: Allocator,
    lib: std.DynLib,
    api: VerbsApi,
    rank: u32,
    hcas: [MAX_HCAS]Hca = @splat(.{}),
    n_hca: u32 = 0,
    layout: Layout,
    region: cuda_api.Cuda.MappedHost,
    counters: CUdeviceptr = 0,
    max_bytes: usize = 0,
    peer_addr: u64 = 0,
    peer_rkey: [MAX_HCAS]u32 = @splat(0),
    fn_allreduce_bf16: CUfunction = undefined,
    fn_allreduce_wide_write_bf16: CUfunction = undefined,
    fn_allgather_argmax: CUfunction = undefined,
    fn_draft_conf_merge: CUfunction = undefined,
    last_seq: u32 = 0,
    running: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    thread: ?std.Thread = null,

    pub fn tryInit(
        a: Allocator,
        cuda: *const cuda_api.Cuda,
        rank: u32,
        ctrl_fd: c_int,
        exchange_fn: *const fn (c_int, u32, []const u8, []u8) anyerror!void,
        fn_allreduce_bf16: CUfunction,
        fn_allreduce_wide_write_bf16: CUfunction,
        fn_allgather_argmax: CUfunction,
        fn_draft_conf_merge: CUfunction,
        max_bytes: usize,
    ) !?*RoceTp {
        // EOF wakes a peer still in negotiation, including failures before the first exchange.
        errdefer if (ctrl_fd >= 0) {
            _ = std.c.shutdown(ctrl_fd, std.os.linux.SHUT.RDWR);
        };
        const disabled_env = blk: {
            if (c.getenv("TF_M5_ROCE")) |v| {
                if (std.mem.eql(u8, std.mem.span(v), "0")) break :blk true;
            }
            break :blk false;
        };
        const self = try a.create(RoceTp);
        var mine: HandshakeBlob = std.mem.zeroes(HandshakeBlob);
        var peer: HandshakeBlob = std.mem.zeroes(HandshakeBlob);

        // Symmetric handshake: even if TF_M5_ROCE=0 on ONE rank, exchange mine.ok=0 so BOTH ranks fall back cleanly to NCCL!
        const local_ok = if (disabled_env) false else blk: {
            self.setupLocal(a, cuda, rank, fn_allreduce_bf16, fn_allreduce_wide_write_bf16, fn_allgather_argmax, fn_draft_conf_merge, max_bytes) catch |err| {
                switch (err) {
                    error.NoIbVerbs, error.MissingVerbSymbol, error.NoHcaConfigured, error.NoHca, error.HcaNotFound, error.PortNotActive, error.NoGid => {},
                    else => {
                        a.destroy(self);
                        return err;
                    },
                }
                std.debug.print("RoCE TP=2 init skipped ({s}); using NCCL\n", .{@errorName(err)});
                break :blk false;
            };
            break :blk true;
        };
        if (local_ok) self.fillBlob(&mine);

        exchange_fn(ctrl_fd, rank, std.mem.asBytes(&mine), std.mem.asBytes(&peer)) catch |err| {
            if (local_ok) self.teardownLocal(cuda);
            a.destroy(self);
            return err;
        };
        if (!local_ok or peer.ok == 0 or peer.n_hca != mine.n_hca or peer.slot_bytes != mine.slot_bytes) {
            if (local_ok) self.teardownLocal(cuda);
            a.destroy(self);
            return null;
        }
        self.max_bytes = @min(self.max_bytes, @as(usize, @intCast(peer.max_bytes)));

        const conn_ok: u32 = blk: {
            self.connectPeer(&peer) catch |err| {
                std.debug.print("RoCE TP=2 connect failed ({s}); using NCCL\n", .{@errorName(err)});
                break :blk 0;
            };
            break :blk 1;
        };
        var peer_conn: u32 = 0;
        exchange_fn(ctrl_fd, rank, std.mem.asBytes(&conn_ok), std.mem.asBytes(&peer_conn)) catch |err| {
            self.teardownLocal(cuda);
            a.destroy(self);
            return err;
        };
        if (conn_ok == 0 or peer_conn == 0) {
            self.teardownLocal(cuda);
            a.destroy(self);
            return null;
        }

        const probe_ok: u32 = blk: {
            self.runProbe() catch |err| {
                std.debug.print("RoCE TP=2 probe failed ({s}); using NCCL\n", .{@errorName(err)});
                break :blk 0;
            };
            break :blk 1;
        };
        var peer_probe: u32 = 0;
        exchange_fn(ctrl_fd, rank, std.mem.asBytes(&probe_ok), std.mem.asBytes(&peer_probe)) catch |err| {
            self.teardownLocal(cuda);
            a.destroy(self);
            return err;
        };
        if (probe_ok == 0 or peer_probe == 0) {
            self.teardownLocal(cuda);
            a.destroy(self);
            return null;
        }

        // Spawn proxy thread BEFORE final symmetric ready agreement so spawn failure on one rank falls back on BOTH!
        self.running.store(true, .release);
        const spawn_ok: u32 = blk: {
            self.thread = std.Thread.spawn(.{}, proxyLoop, .{self}) catch {
                self.running.store(false, .release);
                break :blk 0;
            };
            break :blk 1;
        };
        var peer_spawn: u32 = 0;
        exchange_fn(ctrl_fd, rank, std.mem.asBytes(&spawn_ok), std.mem.asBytes(&peer_spawn)) catch |err| {
            if (self.running.swap(false, .acq_rel)) {
                if (self.thread) |t| t.join();
            }
            self.teardownLocal(cuda);
            a.destroy(self);
            return err;
        };
        if (spawn_ok == 0 or peer_spawn == 0) {
            if (self.running.swap(false, .acq_rel)) {
                if (self.thread) |t| t.join();
            }
            self.teardownLocal(cuda);
            a.destroy(self);
            return null;
        }
        std.debug.print(
            "RoCE TP=2 direct RDMA active: rank={d}, {d} HCA(s), shards <= {d} KiB (CUDA-Graph capturable)\n",
            .{ rank, self.n_hca, self.max_bytes >> 10 },
        );
        return self;
    }

    pub fn deinit(self: *RoceTp, cuda: *const cuda_api.Cuda) void {
        if (self.running.swap(false, .acq_rel)) {
            if (self.thread) |t| t.join();
        }
        self.teardownLocal(cuda);
        self.a.destroy(self);
    }

    fn setupLocal(
        self: *RoceTp,
        a: Allocator,
        cuda: *const cuda_api.Cuda,
        rank: u32,
        fn_ar: CUfunction,
        fn_ar_ww: CUfunction,
        fn_ag: CUfunction,
        fn_conf: CUfunction,
        max_bytes: usize,
    ) !void {
        self.* = .{
            .a = a,
            .lib = undefined,
            .api = undefined,
            .rank = rank,
            .layout = Layout.of(max_bytes),
            .region = undefined,
            .max_bytes = max_bytes,
            .fn_allreduce_bf16 = fn_ar,
            .fn_allreduce_wide_write_bf16 = fn_ar_ww,
            .fn_allgather_argmax = fn_ag,
            .fn_draft_conf_merge = fn_conf,
        };
        self.lib = std.DynLib.open("libibverbs.so.1") catch return error.NoIbVerbs;
        errdefer self.lib.close();

        const info = @typeInfo(VerbsApi).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(self.api, name) = self.lib.lookup(T, name) orelse return error.MissingVerbSymbol;
        }

        var names: [MAX_HCAS][64]u8 = undefined;
        var lens: [MAX_HCAS]usize = undefined;
        self.n_hca = parseHcaNames(&names, &lens);
        if (self.n_hca == 0) return error.NoHcaConfigured;

        self.region = try cuda.allocMappedHost(self.layout.total_bytes);
        errdefer cuda.freeMappedHost(self.region);
        @memset(self.region.host, 0);

        self.counters = try cuda.alloc(64 * 4);
        errdefer cuda.free(self.counters);
        try cuda.zero(self.counters, 64 * 4);

        errdefer self.closeHcas();
        for (0..self.n_hca) |h| {
            try self.openHca(h, names[h][0..lens[h]]);
        }
    }

    fn closeHcas(self: *RoceTp) void {
        for (&self.hcas) |*x| {
            if (x.qp) |q| _ = self.api.ibv_destroy_qp(q);
            if (x.cq) |q| _ = self.api.ibv_destroy_cq(q);
            if (x.mr) |m| _ = self.api.ibv_dereg_mr(m);
            if (x.pd) |p| _ = self.api.ibv_dealloc_pd(p);
            if (x.ctx) |ctx| _ = self.api.ibv_close_device(ctx);
            x.* = .{};
        }
    }

    fn teardownLocal(self: *RoceTp, cuda: *const cuda_api.Cuda) void {
        self.closeHcas();
        cuda.free(self.counters);
        cuda.freeMappedHost(self.region);
        self.lib.close();
    }

    fn openHca(self: *RoceTp, h: usize, name: []const u8) !void {
        const api = &self.api;
        var num: c_int = 0;
        const list = api.ibv_get_device_list(&num) orelse return error.NoHca;
        defer api.ibv_free_device_list(list);
        var dev: ?*Device = null;
        for (0..@intCast(num)) |i| {
            const dn = api.ibv_get_device_name(list[i].?) orelse continue;
            if (std.mem.eql(u8, std.mem.span(dn), name)) dev = list[i];
        }
        const x = &self.hcas[h];
        x.ctx = api.ibv_open_device(dev orelse return error.HcaNotFound) orelse return error.HcaOpenFailed;
        var port: PortAttr = std.mem.zeroes(PortAttr);
        if (api.ibv_query_port(x.ctx.?, PORT_NUM, &port) != 0) return error.QueryPortFailed;
        if (std.mem.readInt(u32, port.bytes[0..4], .little) != PORT_ACTIVE) return error.PortNotActive;
        x.mtu = std.mem.readInt(u32, port.bytes[8..12], .little);
        x.lid = std.mem.readInt(u16, port.bytes[34..36], .little);
        x.gid_index = try findGidIndex(name);
        if (api.ibv_query_gid(x.ctx.?, PORT_NUM, x.gid_index, &x.gid) != 0) return error.QueryGidFailed;
        x.pd = api.ibv_alloc_pd(x.ctx.?) orelse return error.AllocPdFailed;
        x.mr = api.ibv_reg_mr(x.pd.?, @ptrCast(self.region.host.ptr), self.region.host.len, ACCESS_LOCAL_WRITE | ACCESS_REMOTE_WRITE) orelse return error.RegMrFailed;
        x.cq = api.ibv_create_cq(x.ctx.?, @intCast(SEND_DEPTH), null, null, 0) orelse return error.CreateCqFailed;
        var qia = QpInitAttr{
            .send_cq = x.cq,
            .recv_cq = x.cq,
            .qp_type = QPT_RC,
            .cap = .{ .max_send_wr = SEND_DEPTH, .max_recv_wr = 1, .max_send_sge = 1, .max_recv_sge = 1, .max_inline_data = 16 },
        };
        x.qp = api.ibv_create_qp(x.pd.?, &qia) orelse return error.CreateQpFailed;
        var ia = QpAttr{ .qp_state = QPS_INIT, .port_num = PORT_NUM, .qp_access_flags = @intCast(ACCESS_REMOTE_WRITE) };
        if (api.ibv_modify_qp(x.qp.?, &ia, QP_STATE | QP_PKEY_INDEX | QP_PORT | QP_ACCESS_FLAGS) != 0) return error.QpInitFailed;
    }

    fn fillBlob(self: *const RoceTp, b: *HandshakeBlob) void {
        b.ok = 1;
        b.n_hca = self.n_hca;
        b.slot_bytes = self.layout.slot_bytes;
        b.max_bytes = self.max_bytes;
        b.addr = @intFromPtr(self.region.host.ptr);
        for (0..self.n_hca) |h| {
            const x = &self.hcas[h];
            b.rkey[h] = x.mr.?.rkey;
            b.mtu[h] = x.mtu;
            b.lid[h] = x.lid;
            b.gid[h] = x.gid;
            b.qpn[h] = x.qp.?.qp_num;
        }
    }

    fn connectPeer(self: *RoceTp, peer: *const HandshakeBlob) !void {
        self.peer_addr = peer.addr;
        for (0..self.n_hca) |h| {
            const x = &self.hcas[h];
            self.peer_rkey[h] = peer.rkey[h];
            var rtr = QpAttr{
                .qp_state = QPS_RTR,
                .path_mtu = @min(peer.mtu[h], x.mtu),
                .dest_qp_num = peer.qpn[h],
                .max_dest_rd_atomic = 1,
                .min_rnr_timer = 12,
                .ah_attr = .{
                    .is_global = 1,
                    .dlid = peer.lid[h],
                    .port_num = PORT_NUM,
                    .grh = .{ .dgid = peer.gid[h], .sgid_index = @intCast(x.gid_index), .hop_limit = 64 },
                },
            };
            if (self.api.ibv_modify_qp(x.qp.?, &rtr, QP_STATE | QP_AV | QP_PATH_MTU | QP_DEST_QPN | QP_RQ_PSN | QP_MAX_DEST_RD_ATOMIC | QP_MIN_RNR_TIMER) != 0)
                return error.QpRtrFailed;
            var rts = QpAttr{ .qp_state = QPS_RTS, .timeout = 14, .retry_cnt = 7, .rnr_retry = 7, .max_rd_atomic = 1 };
            if (self.api.ibv_modify_qp(x.qp.?, &rts, QP_STATE | QP_TIMEOUT | QP_RETRY_CNT | QP_RNR_RETRY | QP_SQ_PSN | QP_MAX_QP_RD_ATOMIC) != 0)
                return error.QpRtsFailed;
        }
    }

    inline fn ctrlPtr(self: *RoceTp) [*]u32 {
        return @ptrCast(@alignCast(self.region.host.ptr + self.layout.ctrl_off));
    }

    fn drainHca(self: *RoceTp, h: usize) !void {
        const x = &self.hcas[h];
        var wc: [32]Wc = undefined;
        const n = opsCall(PollCq, x.ctx.?, OPS_POLL_CQ)(x.cq.?, wc.len, &wc);
        if (n < 0) return error.PollCqFailed;
        for (wc[0..@intCast(n)]) |w| {
            if (w.status != 0) return error.RdmaWriteFailed;
            x.outstanding -= 1;
        }
    }

    fn runProbe(self: *RoceTp) !void {
        const ctrl = self.ctrlPtr();
        var token: u32 = self.rank + 1;
        const peer_token: u32 = (1 - self.rank) + 1;
        for (0..self.n_hca) |h| {
            const x = &self.hcas[h];
            var sge = Sge{ .addr = @intFromPtr(&token), .length = 4, .lkey = 0 };
            var wr = SendWr{
                .wr_id = h,
                .sg_list = &sge,
                .num_sge = 1,
                .opcode = WR_RDMA_WRITE,
                .send_flags = SEND_SIGNALED | SEND_INLINE,
                .remote_addr = self.peer_addr + self.layout.ctrl_off + 4 * (C_PROBE + h),
                .rkey = self.peer_rkey[h],
            };
            var bad: ?*SendWr = null;
            if (opsCall(PostSend, x.ctx.?, OPS_POST_SEND)(x.qp.?, &wr, &bad) != 0) return error.ProbePostFailed;
            x.outstanding += 1;
        }
        var naps: u32 = 0;
        while (true) {
            var pending: u32 = 0;
            for (0..self.n_hca) |h| {
                try self.drainHca(h);
                pending += self.hcas[h].outstanding;
            }
            var all_seen = true;
            for (0..self.n_hca) |h| {
                if (@atomicLoad(u32, &ctrl[C_PROBE + h], .acquire) != peer_token) all_seen = false;
            }
            if (pending == 0 and all_seen) return;
            if (naps >= PROBE_NAPS) return error.ProbeTimeout;
            sleepUs(20);
            naps += 1;
        }
    }

    fn postSequence(self: *RoceTp, seq: u32, nbytes: u32) !void {
        if (nbytes == 0 or (nbytes & 15) != 0 or nbytes > self.layout.slot_bytes) return error.BadSize;
        const slot: usize = seq & 1;
        const base = @intFromPtr(self.region.host.ptr);
        const packs: u32 = nbytes >> 4;
        var seq_copy: u32 = seq;
        var offset: u64 = 0;
        const nh: u32 = self.n_hca;
        for (0..nh) |h| {
            while (self.hcas[h].outstanding + 2 > SEND_DEPTH / 4) {
                try self.drainHca(h);
                if (!self.running.load(.monotonic)) return error.Stopped;
            }
            var n = packs / nh;
            if (h < (packs % nh)) n += 1;
            const bytes: u32 = n * 16;
            const x = &self.hcas[h];
            var flag_sge = Sge{ .addr = @intFromPtr(&seq_copy), .length = 4, .lkey = 0 };
            var flag_wr = SendWr{
                .wr_id = h,
                .sg_list = &flag_sge,
                .num_sge = 1,
                .opcode = WR_RDMA_WRITE,
                .send_flags = SEND_SIGNALED | SEND_INLINE,
                .remote_addr = self.peer_addr + self.layout.flagAt(slot, h, nh),
                .rkey = self.peer_rkey[h],
            };
            var data_sge = Sge{
                .addr = base + self.layout.send_off + slot * self.layout.slot_bytes + offset,
                .length = bytes,
                .lkey = x.mr.?.lkey,
            };
            var data_wr = SendWr{
                .wr_id = h,
                .next = &flag_wr,
                .sg_list = &data_sge,
                .num_sge = 1,
                .opcode = WR_RDMA_WRITE,
                .remote_addr = self.peer_addr + self.layout.recv_off + slot * self.layout.slot_bytes + offset,
                .rkey = self.peer_rkey[h],
            };
            var bad: ?*SendWr = null;
            const first: *SendWr = if (bytes != 0) &data_wr else &flag_wr;
            if (opsCall(PostSend, x.ctx.?, OPS_POST_SEND)(x.qp.?, first, &bad) != 0) return error.PostSendFailed;
            x.outstanding += 1;
            offset += bytes;
        }
        for (0..nh) |h| try self.drainHca(h);
    }

    fn proxyLoop(self: *RoceTp) void {
        const ctrl = self.ctrlPtr();
        var idle: u64 = 0;
        while (self.running.load(.monotonic)) {
            const seq = @atomicLoad(u32, &ctrl[C_SEQ], .acquire);
            if (seq == self.last_seq) {
                idle += 1;
                if ((idle & 63) == 0) {
                    for (0..self.n_hca) |h| self.drainHca(h) catch {
                        self.failed.store(true, .release);
                        return;
                    };
                }
                if (idle >= IDLE_SPINS) sleepUs(20);
                continue;
            }
            idle = 0;
            var pending = seq -% self.last_seq;
            if (pending > SLOTS) {
                self.failed.store(true, .release);
                return;
            }
            var s = self.last_seq +% 1;
            while (pending > 0) : ({
                s +%= 1;
                pending -= 1;
            }) {
                const nbytes = @atomicLoad(u32, &ctrl[C_NBYTES + (s & 1)], .acquire);
                self.postSequence(s, nbytes) catch {
                    self.failed.store(true, .release);
                    return;
                };
                self.last_seq = s;
            }
        }
    }

    pub inline fn fits(self: *const RoceTp, bytes: usize) bool {
        return bytes > 0 and bytes <= self.max_bytes and (bytes & 15) == 0;
    }

    /// Fails closed if either the host RDMA proxy failed or any GPU kernel timed out (C_ERROR / K_POISON).
    pub fn checkHealth(self: *const RoceTp) !void {
        if (self.failed.load(.acquire)) return error.RoceProxyFailed;
        const ctrl: [*]u32 = @ptrCast(@alignCast(self.region.host.ptr + self.layout.ctrl_off));
        const err_seq = @atomicLoad(u32, &ctrl[C_ERROR], .acquire);
        if (err_seq != 0) return error.RoceGpuTimeout;
    }

    fn gridAndClass(bytes: usize) struct { grid: u32, klass: i32 } {
        const packs = bytes >> 4;
        const need = @max(@as(usize, 1), (packs + 1023) / 1024);
        const grid: u32 = if (need <= 1) 1 else if (need <= 2) 2 else if (need <= 4) 4 else 8;
        const klass: i32 = if (grid == 1) 0 else if (grid == 2) 1 else if (grid == 4) 2 else 3;
        return .{ .grid = grid, .klass = klass };
    }

    /// In-place deterministic BF16 AllReduce over RoCEv2 (CUDA-Graph capturable!).
    pub fn allReduceBf16(self: *const RoceTp, cuda: *const cuda_api.Cuda, stream: CUstream, ptr: CUdeviceptr, bytes: usize) !void {
        try self.checkHealth();
        const sc = gridAndClass(bytes);
        var p_data = ptr;
        var p_packs: i32 = @intCast(bytes >> 4);
        var p_rank: i32 = @intCast(self.rank);
        var p_recv: CUdeviceptr = self.region.dev + self.layout.recv_off;
        var p_flags: CUdeviceptr = self.region.dev + self.layout.flags_off;
        var p_send: CUdeviceptr = self.region.dev + self.layout.send_off;
        var p_ctrl: CUdeviceptr = self.region.dev + self.layout.ctrl_off;
        var p_slot_b: i64 = @intCast(self.layout.slot_bytes);
        var p_cnt = self.counters;
        var p_klass = sc.klass;
        var p_spin: u32 = SPIN_LIMIT;
        var p_nhca: i32 = @intCast(self.n_hca);
        var args = [_]?*anyopaque{
            &p_data, &p_packs,  &p_rank, &p_recv,  &p_flags, &p_send,
            &p_ctrl, &p_slot_b, &p_cnt,  &p_klass, &p_spin,  &p_nhca,
        };
        try cuda.launchOn(stream, self.fn_allreduce_bf16, .{ sc.grid, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
    }

    /// Fused deterministic BF16 AllReduce + Wide Residual FP32 stream write over RoCEv2 (CUDA-Graph capturable!).
    pub fn allReduceWideWriteBf16(
        self: *const RoceTp,
        cuda: *const cuda_api.Cuda,
        stream: CUstream,
        ptr: CUdeviceptr,
        streams: CUdeviceptr,
        write_logit: CUdeviceptr,
        retention_logit: CUdeviceptr,
        rows: i32,
        num_res: i32,
        dim: i32,
        max_forget: f32,
    ) !void {
        try self.checkHealth();
        const bytes: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(dim)) * 2;
        const sc = gridAndClass(bytes);
        var p_data = ptr;
        var p_st = streams;
        var p_wl = write_logit;
        var p_rl = retention_logit;
        var p_rows = rows;
        var p_nres = num_res;
        var p_dim = dim;
        var p_mf = max_forget;
        var p_rank: i32 = @intCast(self.rank);
        var p_recv: CUdeviceptr = self.region.dev + self.layout.recv_off;
        var p_flags: CUdeviceptr = self.region.dev + self.layout.flags_off;
        var p_send: CUdeviceptr = self.region.dev + self.layout.send_off;
        var p_ctrl: CUdeviceptr = self.region.dev + self.layout.ctrl_off;
        var p_slot_b: i64 = @intCast(self.layout.slot_bytes);
        var p_cnt = self.counters;
        var p_klass = sc.klass;
        var p_spin: u32 = SPIN_LIMIT;
        var p_nhca: i32 = @intCast(self.n_hca);
        var args = [_]?*anyopaque{
            &p_data, &p_st,   &p_wl,    &p_rl,   &p_rows, &p_nres,   &p_dim, &p_mf,
            &p_rank, &p_recv, &p_flags, &p_send, &p_ctrl, &p_slot_b, &p_cnt, &p_klass,
            &p_spin, &p_nhca,
        };
        try cuda.launchOn(stream, self.fn_allreduce_wide_write_bf16, .{ sc.grid, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
    }

    /// One-shot RoCEv2 AllGather for (val[B], id[B]) argmax pairs (replaces 2x ncclAllGather!).
    pub fn allGatherArgmax(
        self: *const RoceTp,
        cuda: *const cuda_api.Cuda,
        stream: CUstream,
        local_vals: CUdeviceptr,
        local_ids: CUdeviceptr,
        all_vals: CUdeviceptr,
        all_ids: CUdeviceptr,
        B: usize,
    ) !void {
        try self.checkHealth();
        var plv = local_vals;
        var pli = local_ids;
        var pav = all_vals;
        var pai = all_ids;
        var pB: i32 = @intCast(B);
        var p_rank: i32 = @intCast(self.rank);
        var p_recv: CUdeviceptr = self.region.dev + self.layout.recv_off;
        var p_flags: CUdeviceptr = self.region.dev + self.layout.flags_off;
        var p_send: CUdeviceptr = self.region.dev + self.layout.send_off;
        var p_ctrl: CUdeviceptr = self.region.dev + self.layout.ctrl_off;
        var p_slot_b: i64 = @intCast(self.layout.slot_bytes);
        var p_cnt = self.counters;
        var p_spin: u32 = SPIN_LIMIT;
        var p_nhca: i32 = @intCast(self.n_hca);
        var args = [_]?*anyopaque{
            &plv,    &pli,    &pav,      &pai,   &pB,     &p_rank, &p_recv, &p_flags,
            &p_send, &p_ctrl, &p_slot_b, &p_cnt, &p_spin, &p_nhca,
        };
        try cuda.launchOn(stream, self.fn_allgather_argmax, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, &args);
    }

    /// One-shot RoCEv2 exchange of (top1, top2, sum_exp) -> global ([id1, id2], [p1, p2]) for Adaptive MTP + Tree-2!
    pub fn draftConfMerge(
        self: *const RoceTp,
        cuda: *const cuda_api.Cuda,
        stream: CUstream,
        part_vals: CUdeviceptr,
        part_ids: CUdeviceptr,
        part_vals2: CUdeviceptr,
        part_ids2: CUdeviceptr,
        part_sumexp: CUdeviceptr,
        num_parts: i32,
        out_ids: CUdeviceptr,
        out_probs: CUdeviceptr,
    ) !void {
        try self.checkHealth();
        var pv = part_vals;
        var pi = part_ids;
        var pv2 = part_vals2;
        var pi2 = part_ids2;
        var ps = part_sumexp;
        var pnp = num_parts;
        var poi = out_ids;
        var pop = out_probs;
        var p_rank: i32 = @intCast(self.rank);
        var p_recv: CUdeviceptr = self.region.dev + self.layout.recv_off;
        var p_flags: CUdeviceptr = self.region.dev + self.layout.flags_off;
        var p_send: CUdeviceptr = self.region.dev + self.layout.send_off;
        var p_ctrl: CUdeviceptr = self.region.dev + self.layout.ctrl_off;
        var p_slot_b: i64 = @intCast(self.layout.slot_bytes);
        var p_cnt = self.counters;
        var p_spin: u32 = SPIN_LIMIT;
        var p_nhca: i32 = @intCast(self.n_hca);
        var args = [_]?*anyopaque{
            &pv,      &pi,     &pv2,    &pi2,      &ps,    &pnp,    &poi,    &pop, &p_rank, &p_recv,
            &p_flags, &p_send, &p_ctrl, &p_slot_b, &p_cnt, &p_spin, &p_nhca,
        };
        try cuda.launchOn(stream, self.fn_draft_conf_merge, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
    }
};
