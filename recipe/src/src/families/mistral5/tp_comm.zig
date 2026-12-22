// Modified for Q6 on 2026-12-20.
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! TP=2 collective & control-plane transport for Mistral 5 (NCCL CUDA-Graph-capturable + TCP_NODELAY fallback).
const std = @import("std");
const cuda_api = @import("cuda_api.zig");
const tp_plan = @import("tp_plan.zig");
const roce_tp = @import("roce_tp.zig");
const Allocator = std.mem.Allocator;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUstream = cuda_api.CUstream;
const c = std.c;
const posix = std.posix;

pub const BackendKind = enum(u8) {
    none = 0,
    nccl = 1,
    tcp = 2,
};

pub const BackendChoice = enum {
    auto,
    nccl,
    tcp,
};

// NCCL C ABI constants (stable across NCCL 2.x on Linux x86_64/aarch64).
const NcclResult = c_int;
const NcclComm = ?*opaque {};
const NcclUniqueId = extern struct { internal: [128]u8 };
const NCCL_UINT8: c_int = 1;
const NCCL_INT32: c_int = 2;
const NCCL_FLOAT32: c_int = 7;
const NCCL_BFLOAT16: c_int = 9;
const NCCL_SUM: c_int = 0;

const NcclApi = struct {
    lib: std.DynLib,
    comm: NcclComm = null,
    ncclGetUniqueId: *const fn (*NcclUniqueId) callconv(.c) NcclResult,
    ncclCommInitRank: *const fn (*NcclComm, c_int, NcclUniqueId, c_int) callconv(.c) NcclResult,
    ncclCommDestroy: *const fn (NcclComm) callconv(.c) NcclResult,
    ncclAllReduce: *const fn (CUdeviceptr, CUdeviceptr, usize, c_int, c_int, NcclComm, CUstream) callconv(.c) NcclResult,
    ncclBroadcast: *const fn (CUdeviceptr, CUdeviceptr, usize, c_int, c_int, NcclComm, CUstream) callconv(.c) NcclResult,
    ncclAllGather: *const fn (CUdeviceptr, CUdeviceptr, usize, c_int, NcclComm, CUstream) callconv(.c) NcclResult,
    ncclSend: ?*const fn (CUdeviceptr, usize, c_int, c_int, NcclComm, CUstream) callconv(.c) NcclResult = null,
    ncclRecv: ?*const fn (CUdeviceptr, usize, c_int, c_int, NcclComm, CUstream) callconv(.c) NcclResult = null,
    ncclGroupStart: *const fn () callconv(.c) NcclResult,
    ncclGroupEnd: *const fn () callconv(.c) NcclResult,

    fn tryLoad() ?NcclApi {
        const names = [_][]const u8{
            "libnccl.so.2",
            "/usr/lib/aarch64-linux-gnu/libnccl.so.2",
            "/usr/local/cuda/lib64/libnccl.so.2",
            "libnccl.so",
        };
        var lib: std.DynLib = undefined;
        var opened = false;
        for (names) |name| {
            if (std.DynLib.open(name)) |l| {
                lib = l;
                opened = true;
                break;
            } else |_| {}
        }
        if (!opened) return null;
        return .{
            .lib = lib,
            .ncclGetUniqueId = lib.lookup(@TypeOf(@as(NcclApi, undefined).ncclGetUniqueId), "ncclGetUniqueId") orelse {
                lib.close();
                return null;
            },
            .ncclCommInitRank = lib.lookup(@TypeOf(@as(NcclApi, undefined).ncclCommInitRank), "ncclCommInitRank") orelse {
                lib.close();
                return null;
            },
            .ncclCommDestroy = lib.lookup(@TypeOf(@as(NcclApi, undefined).ncclCommDestroy), "ncclCommDestroy") orelse {
                lib.close();
                return null;
            },
            .ncclAllReduce = lib.lookup(@TypeOf(@as(NcclApi, undefined).ncclAllReduce), "ncclAllReduce") orelse {
                lib.close();
                return null;
            },
            .ncclBroadcast = lib.lookup(@TypeOf(@as(NcclApi, undefined).ncclBroadcast), "ncclBroadcast") orelse {
                lib.close();
                return null;
            },
            .ncclAllGather = lib.lookup(@TypeOf(@as(NcclApi, undefined).ncclAllGather), "ncclAllGather") orelse {
                lib.close();
                return null;
            },
            .ncclSend = lib.lookup(*const fn (CUdeviceptr, usize, c_int, c_int, NcclComm, CUstream) callconv(.c) NcclResult, "ncclSend"),
            .ncclRecv = lib.lookup(*const fn (CUdeviceptr, usize, c_int, c_int, NcclComm, CUstream) callconv(.c) NcclResult, "ncclRecv"),
            .ncclGroupStart = lib.lookup(@TypeOf(@as(NcclApi, undefined).ncclGroupStart), "ncclGroupStart") orelse {
                lib.close();
                return null;
            },
            .ncclGroupEnd = lib.lookup(@TypeOf(@as(NcclApi, undefined).ncclGroupEnd), "ncclGroupEnd") orelse {
                lib.close();
                return null;
            },
        };
    }

    fn deinit(self: *NcclApi) void {
        if (self.comm != null) _ = self.ncclCommDestroy(self.comm);
        self.lib.close();
        self.* = undefined;
    }
};

/// Control-plane opcodes broadcast from Rank 0 (HTTP server) to Rank 1 (TP worker) in lockstep.
pub const CtrlOp = enum(u8) {
    shutdown = 0,
    prefill_from = 1,
    decode_batch = 2,
    mtp_batch_greedy = 3,
    mtp_sampled = 4,
    reset_slot = 5,
    ngram_verify = 6,
    mtp_adaptive = 7,
    mtp_shared = 8,
    mtp_batch_sampled = 9,
    copy_batch = 10,
    idle_swap = 11,
    prefix_copy = 12,
    kv_rebalance = 13,
    nvme_load = 14,
    checkpoint = 15,
    drain = 16,
};

pub const CtrlHeader = extern struct {
    op: u8,
    flags: u8, // bit 0: has_rng / match_kind low bits
    reserved: u16 = 0,
    slot: i32 = 0,
    count: u32 = 0,
    start_pos: u32 = 0,
    temp: f32 = 0.0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
    seed0: u64 = 0,
    seed1: u64 = 0,
    seed2: u64 = 0,
    seed3: u64 = 0,
};

pub const SyncProfile = extern struct {
    dim: u32,
    n_layers: u32,
    vocab_size: u32,
    max_seq: u32,
    num_slots: u32,
    mtp_enabled: u8,
    protocol: u8 = 4,
    nq: u8 = 1,
    experiments: u8 = 0,
};

pub const SyncProfileExtV4 = extern struct {
    exl3_prefill_mode: u8 = 0,
    moe_prefill_tile: u8 = 0,
    shortcut_overlap: u8 = 0,
    reserved0: u8 = 0,
    exl3_prefill_min_b: u16 = 64,
    fast_paths: u16 = 0,
    cubin_hash_lo: u64 = 0,
};

pub const RuntimeReadyPacket = extern struct {
    cublas_ready: u8 = 0,
    dequant_ready: u8 = 0,
    reserved: u16 = 0,
};

const HANDSHAKE_MAGIC = [8]u8{ 'T', 'F', 'M', '5', 'T', 'P', '0', '2' };

const HandshakePacket = extern struct {
    magic: [8]u8 = HANDSHAKE_MAGIC,
    rank: u32,
    size: u32,
    has_nccl: u8,
    choice: u8,
    pad: [6]u8 = .{ 0, 0, 0, 0, 0, 0 },
};

pub const TpComm = struct {
    a: Allocator,
    tp: tp_plan.TpConfig = tp_plan.TpConfig.single,
    backend: BackendKind = .none,
    ctrl_fd: c_int = -1,
    nccl: ?NcclApi = null,
    roce: ?*roce_tp.RoceTp = null,
    host_send: []u8 = &.{},
    host_recv: []u8 = &.{},

    pub fn initSingle(a: Allocator) TpComm {
        return .{ .a = a, .tp = tp_plan.TpConfig.single, .backend = .none };
    }

    pub fn supportsGraphCapture(self: *const TpComm) bool {
        return self.backend == .none or self.backend == .nccl;
    }

    pub fn isDistributed(self: *const TpComm) bool {
        return self.tp.isDistributed();
    }

    /// Initializes a TP=2 communicator over `peer_host:peer_port` (Rank 0 listens on `peer_port`, Rank 1 connects).
    pub fn initPair(
        a: Allocator,
        tp: tp_plan.TpConfig,
        peer_host: []const u8,
        peer_port: u16,
        choice: BackendChoice,
    ) !TpComm {
        if (tp.size == 1) return initSingle(a);
        if (tp.size != 2 or tp.rank >= 2) return error.InvalidTpConfig;

        const fd = if (tp.rank == 0)
            try listenAndAccept(peer_host, peer_port)
        else
            try connectWithRetry(peer_host, peer_port, 600);
        errdefer _ = c.close(fd);

        return initFromFd(a, tp, fd, choice);
    }

    /// Completes handshake + optional NCCL initialization on an already-connected TCP socket (used by both prod and tests).
    pub fn initFromFd(
        a: Allocator,
        tp: tp_plan.TpConfig,
        fd: c_int,
        choice: BackendChoice,
    ) !TpComm {
        var nodelay: c_int = 1;
        _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, @ptrCast(&nodelay), @sizeOf(c_int));

        var nccl_opt: ?NcclApi = if (choice != .tcp) NcclApi.tryLoad() else null;
        errdefer if (nccl_opt) |*n| n.deinit();

        const local_hs = HandshakePacket{
            .rank = tp.rank,
            .size = tp.size,
            .has_nccl = if (nccl_opt != null) 1 else 0,
            .choice = @backingInt(choice),
        };
        var peer_hs: HandshakePacket = undefined;
        try exchangeBytes(fd, tp.rank, std.mem.asBytes(&local_hs), std.mem.asBytes(&peer_hs));

        if (!std.mem.eql(u8, &peer_hs.magic, &HANDSHAKE_MAGIC)) return error.BadTpHandshake;
        if (peer_hs.size != tp.size or peer_hs.rank == tp.rank or peer_hs.rank >= tp.size) return error.BadTpPeerRank;

        const both_have_nccl = (local_hs.has_nccl == 1 and peer_hs.has_nccl == 1);
        const want_nccl = (choice == .nccl) or (choice == .auto and both_have_nccl);
        if (choice == .nccl and !both_have_nccl) return error.NcclUnavailableOnPeer;

        var chosen: BackendKind = .tcp;
        if (want_nccl and both_have_nccl) {
            var uid: NcclUniqueId = std.mem.zeroes(NcclUniqueId);
            if (tp.rank == 0) {
                if (nccl_opt.?.ncclGetUniqueId(&uid) != 0) return error.NcclUniqueIdFailed;
                try writeAll(fd, std.mem.asBytes(&uid));
            } else {
                try readAll(fd, std.mem.asBytes(&uid));
            }
            if (nccl_opt.?.ncclCommInitRank(&nccl_opt.?.comm, @intCast(tp.size), uid, @intCast(tp.rank)) != 0) {
                return error.NcclCommInitFailed;
            }
            chosen = .nccl;
        } else if (nccl_opt) |*n| {
            n.deinit();
            nccl_opt = null;
        }

        return .{
            .a = a,
            .tp = tp,
            .backend = chosen,
            .ctrl_fd = fd,
            .nccl = nccl_opt,
        };
    }

    pub fn enableRoce(
        self: *TpComm,
        cuda: *const cuda_api.Cuda,
        fn_ar: cuda_api.CUfunction,
        fn_ar_ww: cuda_api.CUfunction,
        fn_ag: cuda_api.CUfunction,
        fn_conf: cuda_api.CUfunction,
    ) !void {
        if (!self.isDistributed() or self.backend != .nccl or self.ctrl_fd < 0 or self.roce != null) return;
        self.roce = try roce_tp.RoceTp.tryInit(
            self.a,
            cuda,
            self.tp.rank,
            self.ctrl_fd,
            exchangeBytes,
            fn_ar,
            fn_ar_ww,
            fn_ag,
            fn_conf,
            512 * 1024,
        );
    }

    pub fn deinitRoce(self: *TpComm, cuda: *const cuda_api.Cuda) void {
        if (self.roce) |r| {
            r.deinit(cuda);
            self.roce = null;
        }
    }

    /// Checks RoCE proxy/GPU health after stream sync so stale/poisoned outputs are never consumed.
    pub fn checkRoceHealth(self: *const TpComm) !void {
        if (self.roce) |r| try r.checkHealth();
    }

    // A worker must confirm a healthy sync before rank zero can publish a token.
    // The reverse direction carries decisions. EOF is fatal in either direction.
    pub fn confirmRoce(self: *const TpComm) !void {
        if (self.roce == null or !self.isDistributed()) return;
        const ready = "R";
        if (self.tp.rank == 1) return writeAll(self.ctrl_fd, ready);
        var b: [1]u8 = undefined;
        try readAll(self.ctrl_fd, &b);
        if (b[0] != ready[0]) return error.TpSessionAborted;
    }

    pub fn abortSession(self: *TpComm) void {
        if (self.ctrl_fd >= 0) _ = c.shutdown(self.ctrl_fd, std.os.linux.SHUT.RDWR);
        if (self.nccl) |*n| {
            if (n.comm != null) {
                if (n.lib.lookup(@TypeOf(n.ncclCommDestroy), "ncclCommAbort")) |abort| {
                    _ = abort(n.comm);
                    n.comm = null;
                }
            }
        }
    }

    pub fn deinit(self: *TpComm) void {
        if (self.ctrl_fd >= 0) _ = c.close(self.ctrl_fd);
        if (self.nccl) |*n| n.deinit();
        if (self.host_send.len > 0) self.a.free(self.host_send);
        if (self.host_recv.len > 0) self.a.free(self.host_recv);
        self.* = undefined;
    }

    fn ensureHostScratch(self: *TpComm, bytes: usize) !void {
        if (self.host_send.len < bytes) {
            const new_send = try self.a.alloc(u8, bytes);
            if (self.host_send.len > 0) self.a.free(self.host_send);
            self.host_send = new_send;
        }
        if (self.host_recv.len < bytes) {
            const new_recv = try self.a.alloc(u8, bytes);
            if (self.host_recv.len > 0) self.a.free(self.host_recv);
            self.host_recv = new_recv;
        }
    }

    /// Exchanges and asserts identical engine geometry/slots/max_seq/MTP config across TP ranks before capture.
    /// Checks `protocol` on the fixed 24-byte header first so mismatched peers fail immediately without hanging.
    pub fn verifyPeerConfig(self: *TpComm, local: SyncProfile) !void {
        if (!self.isDistributed()) return;
        var peer: SyncProfile = undefined;
        try exchangeBytes(self.ctrl_fd, self.tp.rank, std.mem.asBytes(&local), std.mem.asBytes(&peer));
        if (peer.protocol != local.protocol) {
            return error.TpProtocolMismatch;
        }
        if (!std.mem.eql(u8, std.mem.asBytes(&local), std.mem.asBytes(&peer))) {
            return error.TpConfigMismatch;
        }
    }

    /// Versioned Protocol-4 config handshake: negotiates fixed 24-byte header first (never hangs against v3 peers),
    /// then exchanges the 16-byte P5/P6 extension (B1 mode/min_b, B2-b tile, overlap flag, and cubin hash).
    pub fn verifyPeerConfigV4(self: *TpComm, local: SyncProfile, ext: SyncProfileExtV4) !void {
        if (!self.isDistributed()) return;
        try self.verifyPeerConfig(local);
        var peer_ext: SyncProfileExtV4 = undefined;
        try exchangeBytes(self.ctrl_fd, self.tp.rank, std.mem.asBytes(&ext), std.mem.asBytes(&peer_ext));
        if (!std.mem.eql(u8, std.mem.asBytes(&ext), std.mem.asBytes(&peer_ext))) {
            return error.TpConfigMismatch;
        }
    }

    pub fn verifyAstra(self: *TpComm, opts: @import("astra.zig").Options) !void {
        if (!self.isDistributed()) return;
        var peer: @TypeOf(opts) = undefined;
        try exchangeBytes(self.ctrl_fd, self.tp.rank, std.mem.asBytes(&opts), std.mem.asBytes(&peer));
        if (!std.meta.eql(peer, opts)) return error.TpConfigMismatch;
    }

    pub fn gatherIndices(self: *TpComm, stream: CUstream, base: CUdeviceptr, count: usize) !void {
        if (self.backend != .nccl or self.tp.size != 2) return error.RequireTwoNcclRanks;
        const n = &self.nccl.?;
        const send = base + self.tp.rank * count * 4;
        if (n.ncclAllGather(send, base, count, NCCL_INT32, n.comm, stream) != 0) return error.NcclAllGatherFailed;
    }

    /// Confirms both ranks initialized identical runtime acceleration resources (cuBLASLt + B1 96 MiB dequant scratch).
    pub fn verifyPeerRuntimeReady(self: *TpComm, local: RuntimeReadyPacket) !void {
        if (!self.isDistributed()) return;
        var peer: RuntimeReadyPacket = undefined;
        try exchangeBytes(self.ctrl_fd, self.tp.rank, std.mem.asBytes(&local), std.mem.asBytes(&peer));
        if (!std.mem.eql(u8, std.mem.asBytes(&local), std.mem.asBytes(&peer))) {
            return error.TpRuntimeMismatch;
        }
    }

    /// Authoritative Rank 0 -> Rank 1 broadcast of arbitrary small decision bytes (e.g. MTP accepted counts/tokens).
    pub fn broadcastDecision(self: *TpComm, buf: []u8) !void {
        if (!self.isDistributed() or buf.len == 0) return;
        if (self.tp.rank == 0) {
            try writeAll(self.ctrl_fd, buf);
        } else {
            try readAll(self.ctrl_fd, buf);
        }
    }

    /// Sends a control header + optional payload bytes from Rank 0 to Rank 1.
    pub fn sendCtrl(self: *TpComm, hdr: CtrlHeader, payload: []const u8) !void {
        if (!self.isDistributed()) return;
        try writeAll(self.ctrl_fd, std.mem.asBytes(&hdr));
        if (payload.len > 0) try writeAll(self.ctrl_fd, payload);
    }

    /// Receives a control header on Rank 1.
    pub fn recvCtrlHeader(self: *TpComm) !CtrlHeader {
        var hdr: CtrlHeader = undefined;
        try readAll(self.ctrl_fd, std.mem.asBytes(&hdr));
        return hdr;
    }

    pub fn recvCtrlPayload(self: *TpComm, dst: []u8) !void {
        if (dst.len > 0) try readAll(self.ctrl_fd, dst);
    }

    /// Symmetric 2-rank P2P byte exchange via fused ncclGroupStart(ncclSend + ncclRecv)ncclGroupEnd.
    pub fn supportsP2p(self: *const TpComm) bool {
        if (self.backend != .nccl or self.tp.size != 2) return false;
        const n = &(self.nccl orelse return false);
        return n.ncclSend != null and n.ncclRecv != null;
    }

    pub fn sendRecvBytes(
        self: *TpComm,
        stream: CUstream,
        send_ptr: CUdeviceptr,
        recv_ptr: CUdeviceptr,
        nbytes: usize,
    ) !void {
        if (self.backend != .nccl or self.tp.size != 2 or nbytes == 0) return error.RequireTwoNcclRanks;
        const n = &self.nccl.?;
        const send_fn = n.ncclSend orelse return error.NcclP2pUnavailable;
        const recv_fn = n.ncclRecv orelse return error.NcclP2pUnavailable;
        const peer: c_int = @intCast(1 - self.tp.rank);
        if (n.ncclGroupStart() != 0) return error.NcclGroupFailed;
        const r1 = send_fn(send_ptr, nbytes, NCCL_UINT8, peer, n.comm, stream);
        const r2 = recv_fn(recv_ptr, nbytes, NCCL_UINT8, peer, n.comm, stream);
        const r3 = n.ncclGroupEnd();
        if (r1 != 0 or r2 != 0 or r3 != 0) return error.NcclSendRecvFailed;
    }

    /// In-place elementwise BF16 sum across both TP ranks (`dev_ptr[0..count]`).
    pub fn allReduceSumBf16(
        self: *TpComm,
        cuda: *const cuda_api.Cuda,
        stream: CUstream,
        dev_ptr: CUdeviceptr,
        count: usize,
    ) !void {
        if (self.backend == .none or count == 0) return;
        switch (self.backend) {
            .none => return,
            .nccl => {
                const bytes = count * 2;
                if (self.roce) |r| {
                    if (r.fits(bytes) and (dev_ptr & 15) == 0) {
                        try r.allReduceBf16(cuda, stream, dev_ptr, bytes);
                        return;
                    }
                }
                const n = &self.nccl.?;
                if (n.ncclAllReduce(dev_ptr, dev_ptr, count, NCCL_BFLOAT16, NCCL_SUM, n.comm, stream) != 0) {
                    return error.NcclAllReduceFailed;
                }
            },
            .tcp => {
                const bytes = count * 2;
                try self.ensureHostScratch(bytes);
                try cuda.dtohAsync(self.host_send[0..bytes], dev_ptr, stream);
                try cuda.syncStream(stream);
                try exchangeBytes(self.ctrl_fd, self.tp.rank, self.host_send[0..bytes], self.host_recv[0..bytes]);
                addBf16InPlace(self.host_send[0..bytes], self.host_recv[0..bytes]);
                try cuda.htodAsync(dev_ptr, self.host_send[0..bytes], stream);
            },
        }
    }

    /// Fused RoCEv2 BF16 AllReduce + Wide Residual FP32 stream write when RoCE is active and payload fits.
    /// Returns true if fused kernel ran (caller skips both allReduceSumBf16 and wideWrite), false otherwise.
    pub fn tryRoceAllReduceWideWriteBf16(
        self: *TpComm,
        cuda: *const cuda_api.Cuda,
        stream: CUstream,
        dev_ptr: CUdeviceptr,
        streams: CUdeviceptr,
        write_logit: CUdeviceptr,
        retention_logit: CUdeviceptr,
        rows: i32,
        num_res: i32,
        dim: i32,
        max_forget: f32,
    ) !bool {
        if (self.backend != .nccl or rows <= 0 or (dim & 7) != 0) return false;
        const r = self.roce orelse return false;
        const bytes: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(dim)) * 2;
        if (!r.fits(bytes) or (dev_ptr & 15) != 0) return false;
        try r.allReduceWideWriteBf16(cuda, stream, dev_ptr, streams, write_logit, retention_logit, rows, num_res, dim, max_forget);
        return true;
    }

    /// AllGathers `local_count` BF16 elements per rank into `global_ptr` (`[rank0_slice | rank1_slice]`).
    // In-place broadcast on the model stream preserves BF16 bit patterns, including signed zero.
    pub const KvRegion = struct { ptr: CUdeviceptr, bytes: usize };

    pub fn broadcastKv(self: *TpComm, stream: CUstream, root: u32, grouped: bool, regions: [6]KvRegion) !void {
        if (self.backend != .nccl or self.tp.size != 2 or root >= 2) return error.RequireTwoNcclRanks;
        const n = &(self.nccl orelse return error.RequireTwoNcclRanks);
        try enqueueKv(n, stream, root, grouped, regions);
    }

    fn enqueueKv(n: anytype, stream: CUstream, root: u32, grouped: bool, regions: [6]KvRegion) !void {
        if (regions[0].bytes == 0) {
            for (regions) |r| if (r.bytes != 0) return error.BadKvRegion;
            return;
        }
        for (regions) |r| {
            if (r.ptr == 0 or r.bytes == 0 or r.bytes % 4 != 0) return error.BadKvRegion;
        }
        if (grouped and n.ncclGroupStart() != 0) return error.NcclGroupFailed;
        var failed = false;
        for (regions) |r| {
            if (n.ncclBroadcast(r.ptr, r.ptr, r.bytes / 4, NCCL_INT32, @intCast(root), n.comm, stream) != 0) {
                failed = true;
                break;
            }
        }
        if (grouped and n.ncclGroupEnd() != 0) return error.NcclGroupFailed;
        if (failed) return error.NcclBroadcastFailed;
    }

    pub fn broadcastMqa(self: *TpComm, stream: CUstream, ptr: CUdeviceptr, count: usize, root: u32) !void {
        if (self.backend != .nccl or self.tp.size != 2 or root >= 2) return error.RequireTwoNcclRanks;
        const n = &self.nccl.?;
        if (n.ncclBroadcast(ptr, ptr, count, NCCL_BFLOAT16, @intCast(root), n.comm, stream) != 0)
            return error.NcclBroadcastFailed;
    }

    pub fn allGatherBf16(
        self: *TpComm,
        cuda: *const cuda_api.Cuda,
        stream: CUstream,
        local_ptr: CUdeviceptr,
        global_ptr: CUdeviceptr,
        local_count: usize,
    ) !void {
        if (self.backend == .none or local_count == 0) return;
        switch (self.backend) {
            .none => return,
            .nccl => {
                const n = &self.nccl.?;
                if (n.ncclAllGather(local_ptr, global_ptr, local_count, NCCL_BFLOAT16, n.comm, stream) != 0) {
                    return error.NcclAllGatherFailed;
                }
            },
            .tcp => {
                const bytes = local_count * 2;
                try self.ensureHostScratch(bytes);
                try cuda.dtohAsync(self.host_send[0..bytes], local_ptr, stream);
                try cuda.syncStream(stream);
                try exchangeBytes(self.ctrl_fd, self.tp.rank, self.host_send[0..bytes], self.host_recv[0..bytes]);
                const my_off = @as(usize, self.tp.rank) * bytes;
                const peer_off = @as(usize, 1 - self.tp.rank) * bytes;
                try cuda.htodAsync(global_ptr + my_off, self.host_send[0..bytes], stream);
                try cuda.htodAsync(global_ptr + peer_off, self.host_recv[0..bytes], stream);
            },
        }
    }

    /// AllGathers per-rank `(max_val[B] f32, max_id[B] i32)` pairs for vocab-parallel greedy argmax.
    pub fn allGatherArgmaxPairs(
        self: *TpComm,
        cuda: *const cuda_api.Cuda,
        stream: CUstream,
        local_vals: CUdeviceptr,
        local_ids: CUdeviceptr,
        gathered_vals: CUdeviceptr,
        gathered_ids: CUdeviceptr,
        B: usize,
    ) !void {
        if (self.backend == .none or B == 0) return;
        switch (self.backend) {
            .none => return,
            .nccl => {
                if (self.roce) |r| {
                    if (B <= 64) {
                        try r.allGatherArgmax(cuda, stream, local_vals, local_ids, gathered_vals, gathered_ids, B);
                        return;
                    }
                }
                const n = &self.nccl.?;
                if (n.ncclGroupStart() != 0) return error.NcclGroupFailed;
                const rc1 = n.ncclAllGather(local_vals, gathered_vals, B, NCCL_FLOAT32, n.comm, stream);
                const rc2 = n.ncclAllGather(local_ids, gathered_ids, B, NCCL_INT32, n.comm, stream);
                const rc3 = n.ncclGroupEnd();
                if (rc1 != 0 or rc2 != 0 or rc3 != 0) return error.NcclAllGatherFailed;
            },
            .tcp => {
                const vbytes = B * 4;
                const total = vbytes * 2;
                try self.ensureHostScratch(total);
                try cuda.dtohAsync(self.host_send[0..vbytes], local_vals, stream);
                try cuda.dtohAsync(self.host_send[vbytes..total], local_ids, stream);
                try cuda.syncStream(stream);
                try exchangeBytes(self.ctrl_fd, self.tp.rank, self.host_send[0..total], self.host_recv[0..total]);
                const my_off = @as(usize, self.tp.rank) * vbytes;
                const peer_off = @as(usize, 1 - self.tp.rank) * vbytes;
                try cuda.htodAsync(gathered_vals + my_off, self.host_send[0..vbytes], stream);
                try cuda.htodAsync(gathered_vals + peer_off, self.host_recv[0..vbytes], stream);
                try cuda.htodAsync(gathered_ids + my_off, self.host_send[vbytes..total], stream);
                try cuda.htodAsync(gathered_ids + peer_off, self.host_recv[vbytes..total], stream);
            },
        }
    }
};

// Exact IEEE-754 BF16 <-> FP32 round-to-nearest-even conversion for CPU TCP AllReduce fallback.
pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040); // NaN -> quiet NaN
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

pub fn addBf16InPlace(dst_bytes: []u8, peer_bytes: []const u8) void {
    std.debug.assert(dst_bytes.len == peer_bytes.len and (dst_bytes.len & 1) == 0);
    const n = dst_bytes.len >> 1;
    for (0..n) |i| {
        const a = std.mem.readInt(u16, dst_bytes[i * 2 ..][0..2], .little);
        const b = std.mem.readInt(u16, peer_bytes[i * 2 ..][0..2], .little);
        const s = f32ToBf16(bf16ToF32(a) + bf16ToF32(b));
        std.mem.writeInt(u16, dst_bytes[i * 2 ..][0..2], s, .little);
    }
}

fn writeAll(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = c.send(fd, data.ptr + off, data.len - off, std.os.linux.MSG.NOSIGNAL);
        if (n <= 0) return error.TpWriteFailed;
        off += @intCast(n);
    }
}

fn readAll(fd: c_int, dst: []u8) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const n = c.read(fd, dst.ptr + off, dst.len - off);
        if (n <= 0) return error.TpReadFailed;
        off += @intCast(n);
    }
}

/// Deadlock-free symmetric exchange over a single TCP stream in chunks <= 256 KiB.
pub fn exchangeBytes(fd: c_int, rank: u32, send_buf: []const u8, recv_buf: []u8) !void {
    std.debug.assert(send_buf.len == recv_buf.len);
    const chunk_max: usize = 256 * 1024;
    var off: usize = 0;
    while (off < send_buf.len) {
        const n = @min(chunk_max, send_buf.len - off);
        if (rank == 0) {
            try writeAll(fd, send_buf[off .. off + n]);
            try readAll(fd, recv_buf[off .. off + n]);
        } else {
            try readAll(fd, recv_buf[off .. off + n]);
            try writeAll(fd, send_buf[off .. off + n]);
        }
        off += n;
    }
}

fn parseIpv4(ip: []const u8) !u32 {
    var octets: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, ip, '.');
    for (0..4) |i| {
        const part = it.next() orelse return error.InvalidIpv4;
        octets[i] = try std.fmt.parseInt(u8, part, 10);
    }
    if (it.next() != null) return error.InvalidIpv4;
    return @bitCast(octets);
}

fn listenAndAccept(host: []const u8, port: u16) !c_int {
    const lfd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (lfd < 0) return error.TpSocketFailed;
    defer _ = c.close(lfd);

    var yes: c_int = 1;
    _ = c.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr: posix.sockaddr.in = std.mem.zeroes(posix.sockaddr.in);
    addr.family = posix.AF.INET;
    addr.addr = try parseIpv4(host);
    addr.port = std.mem.nativeToBig(u16, port);
    if (c.bind(lfd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) < 0) return error.TpBindFailed;
    if (c.listen(lfd, 4) < 0) return error.TpListenFailed;

    const fd = c.accept(lfd, null, null);
    if (fd < 0) return error.TpAcceptFailed;
    return fd;
}

fn connectWithRetry(host: []const u8, port: u16, max_attempts: usize) !c_int {
    const ip_addr = try parseIpv4(host);
    var addr: posix.sockaddr.in = std.mem.zeroes(posix.sockaddr.in);
    addr.family = posix.AF.INET;
    addr.addr = ip_addr;
    addr.port = std.mem.nativeToBig(u16, port);

    for (0..max_attempts) |_| {
        const fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (fd < 0) return error.TpSocketFailed;
        if (c.connect(fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) == 0) {
            return fd;
        }
        _ = c.close(fd);
        var ts = c.timespec{ .sec = 0, .nsec = 100 * std.time.ns_per_ms };
        _ = c.nanosleep(&ts, null);
    }
    return error.TpConnectTimeout;
}

test "tp_comm: exact BF16 round-to-nearest-even and TCP socketpair handshake/allreduce/ctrl" {
    const a = std.testing.allocator;

    // 1. BF16 conversion & in-place sum exactness
    var b0: [8]u8 = undefined;
    var b1: [8]u8 = undefined;
    const v0 = [4]f32{ 1.5, -2.25, 0.0, 3.75 };
    const v1 = [4]f32{ 0.5, 1.25, -4.5, 0.25 };
    for (0..4) |i| {
        std.mem.writeInt(u16, b0[i * 2 ..][0..2], f32ToBf16(v0[i]), .little);
        std.mem.writeInt(u16, b1[i * 2 ..][0..2], f32ToBf16(v1[i]), .little);
    }
    addBf16InPlace(&b0, &b1);
    const expected = [4]f32{ 2.0, -1.0, -4.5, 4.0 };
    for (0..4) |i| {
        const got = bf16ToF32(std.mem.readInt(u16, b0[i * 2 ..][0..2], .little));
        try std.testing.expectEqual(expected[i], got);
    }

    // 2. Live AF_UNIX socketpair handshake + control framing + symmetric byte exchange across two threads
    var fds: [2]c_int = .{ -1, -1 };
    if (c.socketpair(posix.AF.UNIX, posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketpairFailed;

    const WorkerCtx = struct {
        fd: c_int,
        ok: bool = false,
        mismatch_caught: bool = false,
        fn run(ctx: *@This()) void {
            var comm = TpComm.initFromFd(std.testing.allocator, .{ .rank = 1, .size = 2 }, ctx.fd, .tcp) catch return;
            defer comm.deinit();
            const prof_ok = SyncProfile{ .dim = 5632, .n_layers = 92, .vocab_size = 262144, .max_seq = 2048, .num_slots = 1, .mtp_enabled = 0 };
            comm.verifyPeerConfig(prof_ok) catch return;
            const prof_bad = SyncProfile{ .dim = 5632, .n_layers = 92, .vocab_size = 262144, .max_seq = 4096, .num_slots = 1, .mtp_enabled = 0 };
            if (comm.verifyPeerConfig(prof_bad)) |_| return else |err| {
                if (err == error.TpConfigMismatch) ctx.mismatch_caught = true;
            }
            var dec = [4]u8{ 0, 0, 0, 0 };
            comm.broadcastDecision(&dec) catch return;
            if (!std.mem.eql(u8, &dec, &.{ 2, 0, 0, 0 })) return;
            const hdr = comm.recvCtrlHeader() catch return;
            if (hdr.op != @backingInt(CtrlOp.decode_batch) or hdr.count != 4) return;
            var payload: [16]u8 = undefined;
            comm.recvCtrlPayload(&payload) catch return;
            var mine = [4]u8{ 10, 20, 30, 40 };
            var peer: [4]u8 = undefined;
            exchangeBytes(comm.ctrl_fd, 1, &mine, &peer) catch return;
            if (std.mem.eql(u8, &peer, &.{ 1, 2, 3, 4 })) ctx.ok = true;
        }
    };
    var wctx = WorkerCtx{ .fd = fds[1] };
    const th = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});

    var c0 = try TpComm.initFromFd(a, .{ .rank = 0, .size = 2 }, fds[0], .tcp);
    defer c0.deinit();
    try std.testing.expectEqual(BackendKind.tcp, c0.backend);
    try std.testing.expect(!c0.supportsGraphCapture());

    const prof0 = SyncProfile{ .dim = 5632, .n_layers = 92, .vocab_size = 262144, .max_seq = 2048, .num_slots = 1, .mtp_enabled = 0 };
    try c0.verifyPeerConfig(prof0);
    try std.testing.expectError(error.TpConfigMismatch, c0.verifyPeerConfig(prof0));
    var dec0 = [4]u8{ 2, 0, 0, 0 };
    try c0.broadcastDecision(&dec0);

    const send_payload = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    try c0.sendCtrl(.{ .op = @backingInt(CtrlOp.decode_batch), .flags = 0, .count = 4 }, &send_payload);
    const mine0 = [4]u8{ 1, 2, 3, 4 };
    var peer0: [4]u8 = undefined;
    try exchangeBytes(c0.ctrl_fd, 0, &mine0, &peer0);
    th.join();

    try std.testing.expect(wctx.mismatch_caught);
    try std.testing.expect(wctx.ok);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30, 40 }, &peer0);
}

test "TP abort wakes control, decision and health reads on either rank" {
    const Worker = struct {
        peer: TpComm,
        mode: u8,
        seen: bool = false,

        fn run(self: *@This()) void {
            var decision = [_]u8{42};
            switch (self.mode) {
                0 => {
                    _ = self.peer.recvCtrlHeader() catch |err| {
                        self.seen = err == error.TpReadFailed;
                        return;
                    };
                },
                1 => self.peer.broadcastDecision(&decision) catch |err| {
                    self.seen = err == error.TpReadFailed and decision[0] == 42;
                },
                else => self.peer.confirmRoce() catch |err| {
                    self.seen = err == error.TpReadFailed;
                },
            }
        }
    };
    for ([_]u8{ 0, 1, 2 }) |mode| {
        var fds: [2]c_int = undefined;
        if (c.socketpair(posix.AF.UNIX, posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketpairFailed;
        var local = TpComm.initSingle(std.testing.allocator);
        local.ctrl_fd = fds[0];
        defer local.deinit();
        var mock: roce_tp.RoceTp = undefined;
        var worker = Worker{ .peer = .{ .a = std.testing.allocator, .tp = .{ .rank = if (mode == 2) 0 else 1, .size = 2 }, .ctrl_fd = fds[1], .roce = &mock }, .mode = mode };
        defer worker.peer.deinit();
        const th = try std.Thread.spawn(.{}, Worker.run, .{&worker});
        local.abortSession();
        th.join();
        try std.testing.expect(worker.seen);
        try std.testing.expectError(error.TpWriteFailed, writeAll(fds[1], "no SIGPIPE"));
    }
}

test "Protocol 4 handshake rejects v3 peers without hanging and catches every P5/P6 field mismatch" {
    const base_prof = SyncProfile{
        .dim = 5632,
        .n_layers = 92,
        .vocab_size = 262144,
        .max_seq = 262144,
        .num_slots = 1,
        .mtp_enabled = 1,
        .protocol = 4,
    };
    const base_ext = SyncProfileExtV4{
        .exl3_prefill_mode = 1,
        .moe_prefill_tile = 32,
        .shortcut_overlap = 0,
        .exl3_prefill_min_b = 64,
        .cubin_hash_lo = 0x1122334455667788,
    };
    const base_rt = RuntimeReadyPacket{ .cublas_ready = 1, .dequant_ready = 1 };

    const Case = struct {
        p1: SyncProfile,
        e1: SyncProfileExtV4,
        r1: RuntimeReadyPacket,
        expect_proto_err: bool = false,
        expect_cfg_err: bool = false,
        expect_rt_err: bool = false,
    };
    const cases = [_]Case{
        // 0. Full match
        .{ .p1 = base_prof, .e1 = base_ext, .r1 = base_rt },
        // 1. Legacy v3 peer vs v4 (must return TpProtocolMismatch without hanging on ext bytes!)
        .{
            .p1 = .{ .dim = 5632, .n_layers = 92, .vocab_size = 262144, .max_seq = 262144, .num_slots = 1, .mtp_enabled = 1, .protocol = 3 },
            .e1 = base_ext,
            .r1 = base_rt,
            .expect_proto_err = true,
        },
        // Q3: bit 7 protects deterministic MoE across ranks.
        .{ .p1 = .{ .dim = 5632, .n_layers = 92, .vocab_size = 262144, .max_seq = 262144, .num_slots = 1, .mtp_enabled = 1, .protocol = 4, .experiments = 128 }, .e1 = base_ext, .r1 = base_rt, .expect_cfg_err = true },
        // 2. exl3_prefill_mode mismatch
        .{ .p1 = base_prof, .e1 = .{ .exl3_prefill_mode = 2, .moe_prefill_tile = 32, .shortcut_overlap = 0, .exl3_prefill_min_b = 64, .cubin_hash_lo = 0x1122334455667788 }, .r1 = base_rt, .expect_cfg_err = true },
        // 3. moe_prefill_tile mismatch
        .{ .p1 = base_prof, .e1 = .{ .exl3_prefill_mode = 1, .moe_prefill_tile = 64, .shortcut_overlap = 0, .exl3_prefill_min_b = 64, .cubin_hash_lo = 0x1122334455667788 }, .r1 = base_rt, .expect_cfg_err = true },
        // 4. shortcut_overlap mismatch
        .{ .p1 = base_prof, .e1 = .{ .exl3_prefill_mode = 1, .moe_prefill_tile = 32, .shortcut_overlap = 1, .exl3_prefill_min_b = 64, .cubin_hash_lo = 0x1122334455667788 }, .r1 = base_rt, .expect_cfg_err = true },
        // 5. exl3_prefill_min_b mismatch
        .{ .p1 = base_prof, .e1 = .{ .exl3_prefill_mode = 1, .moe_prefill_tile = 32, .shortcut_overlap = 0, .exl3_prefill_min_b = 128, .cubin_hash_lo = 0x1122334455667788 }, .r1 = base_rt, .expect_cfg_err = true },
        // 6. cubin_hash_lo mismatch
        .{ .p1 = base_prof, .e1 = .{ .exl3_prefill_mode = 1, .moe_prefill_tile = 32, .shortcut_overlap = 0, .exl3_prefill_min_b = 64, .cubin_hash_lo = 0x9988776655443322 }, .r1 = base_rt, .expect_cfg_err = true },
        // A disagreement about P2P, split reductions or the startup run must fail before warm-up.
        .{ .p1 = base_prof, .e1 = withPaths(base_ext, 1), .r1 = base_rt, .expect_cfg_err = true },
        .{ .p1 = base_prof, .e1 = withPaths(base_ext, 2), .r1 = base_rt, .expect_cfg_err = true },
        .{ .p1 = base_prof, .e1 = withPaths(base_ext, 4), .r1 = base_rt, .expect_cfg_err = true },
        // 7. runtime readiness mismatch (cublas_ready)
        .{ .p1 = base_prof, .e1 = base_ext, .r1 = .{ .cublas_ready = 0, .dequant_ready = 1 }, .expect_rt_err = true },
        // 8. runtime readiness mismatch (dequant_ready)
        .{ .p1 = base_prof, .e1 = base_ext, .r1 = .{ .cublas_ready = 1, .dequant_ready = 0 }, .expect_rt_err = true },
    };

    for (cases) |tc| {
        var fds: [2]c_int = .{ -1, -1 };
        if (c.socketpair(posix.AF.UNIX, posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketpairFailed;

        const Worker = struct {
            fd: c_int,
            tc: Case,
            done: bool = false,
            fn run(w: *@This()) void {
                var comm = TpComm.initFromFd(std.testing.allocator, .{ .rank = 1, .size = 2 }, w.fd, .tcp) catch return;
                defer comm.deinit();
                if (w.tc.p1.protocol == 3) {
                    // Simulate legacy v3 worker calling verifyPeerConfig only!
                    if (comm.verifyPeerConfig(w.tc.p1)) |_| return else |err| {
                        w.done = (err == error.TpProtocolMismatch);
                    }
                    return;
                }
                if (comm.verifyPeerConfigV4(w.tc.p1, w.tc.e1)) |_| {
                    if (w.tc.expect_cfg_err) return;
                } else |err| {
                    w.done = w.tc.expect_cfg_err and (err == error.TpConfigMismatch);
                    return;
                }
                if (comm.verifyPeerRuntimeReady(w.tc.r1)) |_| {
                    w.done = !w.tc.expect_rt_err;
                } else |err| {
                    w.done = w.tc.expect_rt_err and (err == error.TpRuntimeMismatch);
                }
            }
        };
        var worker = Worker{ .fd = fds[1], .tc = tc };
        const th = try std.Thread.spawn(.{}, Worker.run, .{&worker});

        var c0 = try TpComm.initFromFd(std.testing.allocator, .{ .rank = 0, .size = 2 }, fds[0], .tcp);
        defer c0.deinit();

        if (tc.expect_proto_err) {
            try std.testing.expectError(error.TpProtocolMismatch, c0.verifyPeerConfigV4(base_prof, base_ext));
        } else if (tc.expect_cfg_err) {
            try std.testing.expectError(error.TpConfigMismatch, c0.verifyPeerConfigV4(base_prof, base_ext));
        } else {
            try c0.verifyPeerConfigV4(base_prof, base_ext);
            if (tc.expect_rt_err) {
                try std.testing.expectError(error.TpRuntimeMismatch, c0.verifyPeerRuntimeReady(base_rt));
            } else {
                try c0.verifyPeerRuntimeReady(base_rt);
            }
        }
        th.join();
        try std.testing.expect(worker.done);
    }
}

fn withPaths(ext: SyncProfileExtV4, flags: u16) SyncProfileExtV4 {
    var copy = ext;
    copy.fast_paths = flags;
    return copy;
}

pub fn pathFlags(bits: [16]bool) u16 {
    var v: u16 = 0;
    for (bits, 0..) |on, i| if (on) {
        v |= @as(u16, 1) << @intCast(i);
    };
    return v;
}

test "fast path flags are distinct and keep the extension at 16 bytes" {
    try std.testing.expectEqual(16, @sizeOf(SyncProfileExtV4));
    for (0..16) |i| {
        var bits: [16]bool = @splat(false);
        bits[i] = true;
        try std.testing.expectEqual(@as(u16, 1) << @intCast(i), pathFlags(bits));
    }
}
