// Modified for Q6 on 2026-12-20.
// Modified for Q5 on 2026-12-20.
// Modified for Q4, 2026-12-20.
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! Continuous batching GPU scheduler for Mistral 5 (batched prefill + M=B decode).
const std = @import("std");
const copy = @import("verified_copy.zig");
const kv_pool_mod = @import("kv_pool.zig");
const engine_mod = @import("cuda_engine.zig");
const prefix_mod = @import("cuda_prefix.zig");
const chat_mod = @import("chat.zig");
const Allocator = std.mem.Allocator;

pub const ReqState = struct {
    a: Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    prediction: Prediction = .{},
    speed_policy: bool = false,
    speed: @import("speed-policy.zig").Policy = .{},
    // Q56c: Exact geometric step-acceptance MLE tracker (hits_ema / trials_ema)
    acc_hits_ema: f32 = 2.1,
    acc_trials_ema: f32 = 3.0,
    prompt_ids: []const u32,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    min_p: f32 = 0.0,
    rng: std.Random.DefaultPrng,
    tokens: std.ArrayList(u32) = .empty,
    read_idx: usize = 0,
    done: bool = false,
    failed: bool = false,
    cancelled: bool = false,
    client_fd: c_int = -1,
    http_id: u64 = 0,
    draft_limit: usize = 7,
    conf_override: ?f32 = null,
    shared_limit: usize = 4,
    no_copy: bool = false,
    wide_copy: bool = true,
    wide_prediction: bool = true,
    partial_copy_gap: u8 = 1,
    allow_sibling: bool = false,
    trace: bool = false,
    peer_events: i16 = 0,
    finish_reason: []const u8 = "length",
    submit_ns: i64 = 0,
    prefill_ns: i64 = 0,
    decode_start_ns: i64 = 0,
    decode_end_ns: i64 = 0,
    admission: u64 = 0,
    slot: usize = 0,
    prefix_kind: prefix_mod.MatchKind = .none,
    prefix_matched: usize = 0,
    prefill_offset: usize = 0,
    pos: u32 = 0,
    next_tok: u32 = 0,
    generated: u32 = 0,

    fn isCancelled(self: *ReqState, check_peer: bool) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        // The HTTP worker owns this descriptor until markDone wakes it.
        if (check_peer and !self.cancelled and self.client_fd >= 0) {
            const rdhup = std.os.linux.EPOLL.RDHUP;
            const poll = std.c.POLL;
            var fds = [_]std.c.pollfd{.{ .fd = self.client_fd, .events = rdhup, .revents = 0 }};
            if (std.c.poll(&fds, 1, 0) > 0 and fds[0].revents & (rdhup | poll.ERR | poll.HUP | poll.NVAL) != 0) {
                self.peer_events = fds[0].revents;
                self.cancelled = true;
            }
        }
        return self.cancelled;
    }

    fn outputBudget(self: *const ReqState, max_seq: u32) usize {
        return @min(self.max_tokens -| self.generated, max_seq -| self.pos);
    }

    pub fn pushToken(self: *ReqState, tok: u32) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cancelled) return error.Cancelled;
        try self.tokens.append(self.a, tok);
        self.cond.signal(self.io);
    }

    pub fn markDone(self: *ReqState, reason: []const u8, failed: bool) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.http_id != 0 and std.mem.eql(u8, reason, "cancelled")) {
            const elapsed = @divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds - self.submit_ns, std.time.ns_per_ms);
            const offset = if (self.decode_start_ns == 0) self.prefill_offset else self.prompt_ids.len;
            std.debug.print("[cancel] req={d} elapsed_ms={d} offset={d} cached={d} gen={d} revents=0x{x}\n", .{ self.http_id, elapsed, offset, self.prefix_matched, self.generated, self.peer_events });
        }
        self.finish_reason = reason;
        self.failed = failed;
        self.done = true;
        self.cond.signal(self.io);
    }

    // An absolute deadline survives spurious wakeups. The caller handles
    // writes after dropping mu, so a slow client cannot hold the GPU thread.
    pub fn popUntil(self: *ReqState, deadline: i96) std.Io.Condition.WaitTimeoutError!?u32 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.read_idx >= self.tokens.items.len and !self.done) {
            try self.cond.waitTimeout(self.io, &self.mu, .{ .deadline = .{ .clock = .awake, .raw = .fromNanoseconds(deadline) } });
        }
        if (self.read_idx == self.tokens.items.len) return null;
        self.read_idx += 1;
        return self.tokens.items[self.read_idx - 1];
    }

    pub fn popToken(self: *ReqState) ?u32 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.read_idx >= self.tokens.items.len and !self.done) {
            self.cond.waitUncancelable(self.io, &self.mu);
        }
        if (self.read_idx < self.tokens.items.len) {
            const t = self.tokens.items[self.read_idx];
            self.read_idx += 1;
            return t;
        }
        return null;
    }

    pub fn cancel(self: *ReqState) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.cancelled = true;
    }
};

pub const Scheduler = struct {
    a: Allocator,
    io: std.Io,
    eng: *engine_mod.Engine,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    pending: std.ArrayList(*ReqState) = .empty,
    active: []?*ReqState,
    ngram_enabled: bool = true,
    speed_rounds: u64 = 0,
    speed_limited: u64 = 0,
    /// Enable lossless sampled MTP speculation when top_p < 1.0 (TF_M5_SAMPLED_TOPP_SPEC=0 to revert to P24).
    sampled_topp_spec: bool = true,
    /// Enable lossless B=2 batched sampled MTP speculation (depth=3, 8 verify rows; TF_M5_SAMPLED_B2=0 to revert).
    sampled_b2_spec: bool = true,
    /// Draft depth for B=2 greedy MTP verification (0=disabled/P24, 2=6 rows, 3=8 rows; TF_M5_MTP_B2_DEPTH).
    mtp_b2_depth: usize = 3,
    /// Smaller prefill interleave quantum used only while another slot is actively decoding (0 = disabled, use prefill_chunk).
    prefill_slice_active: usize = 2048,
    stop_flag: bool = false,
    maintenance: bool = false,
    listen_fd: c_int = -1,
    prompt_tokens_total: u64 = 0,
    prefill_cache_tokens_total: u64 = 0,
    prefill_ns_total: u64 = 0,
    completion_tokens_total: u64 = 0,
    decode_ns_total: u64 = 0,
    drafted_total: u64 = 0,
    accepted_total: u64 = 0,
    draft_wait_ns: u64 = 0,
    adaptive_rounds: u64 = 0,
    shared_mtp_rounds: u64 = 0,
    shared_plain_rounds: u64 = 0,
    requests_started: u64 = 0,
    prefilling_count: usize = 0,
    prefill_cursor: usize = 0,
    prefill_latency: bool = false,
    priority_left: u8 = 3,
    decode_credit: u8 = 0,
    partial_copy_credit: u8 = 0,
    /// Decode rounds of the last 2 s (tokens landed, and when): the live decode rate is their sum over the window.
    marks: [512]Mark = @splat(.{}),
    mark_head: usize = 0,
    /// Computed (not cache-restored) prompt tokens per second of the last finished prefill, shown for one window.
    prefill_rate: f64 = 0.0,
    prefill_at: i96 = 0,

    /// Totals over finished requests only, the shape upstream TensorFold's /metrics publishes and dashboards difference.
    fin: Finished = .{},
    decode_rounds_total: u64 = 0,

    pub const Finished = struct {
        requests: u64 = 0,
        prompt_tokens: u64 = 0,
        cached_tokens: u64 = 0,
        generation_tokens: u64 = 0,
        prefill_ns: u64 = 0,
        decode_ns: u64 = 0,
        ttft_ns: u64 = 0,
        latency_ns: u64 = 0,
        /// Sum over requests of their mean seconds per output token.
        tpot_seconds: f64 = 0,
    };

    const Mark = struct { at: i96 = 0, tokens: u64 = 0 };
    const window_ns: i96 = 2 * std.time.ns_per_s;

    fn markDecode(self: *Scheduler, at: i96, tokens: u64) void {
        self.marks[self.mark_head] = .{ .at = at, .tokens = tokens };
        self.mark_head = (self.mark_head + 1) % self.marks.len;
    }

    pub const Stats = struct {
        running: usize,
        prefilling: usize,
        decoding: usize,
        waiting: usize,
        requests_started: u64,
        used_kv_tokens: u64,
        prompt_tokens_total: u64,
        prefill_cache_tokens_total: u64,
        prefill_seconds_total: f64,
        completion_tokens_total: u64,
        decode_seconds_total: f64,
        drafted_total: u64,
        accepted_total: u64,
        draft_wait_ns: u64,
        adaptive_rounds: u64,
        shared_mtp_rounds: u64,
        shared_plain_rounds: u64,
        speed_rounds: u64,
        speed_limited: u64,
        live_decode_tps: f64,
        live_prefill_tps: f64,
        generation_tokens_running: u64,
        decode_rounds_total: u64,
        fin: Finished,
    };

    pub fn snapshotStats(self: *Scheduler) Stats {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var running: usize = 0;
        var used_kv: u64 = 0;
        var gen_running: u64 = 0;
        for (self.active) |mreq| if (mreq) |r| {
            running += 1;
            used_kv += r.pos;
            gen_running += r.generated;
        };
        const pref = self.prefilling_count;
        const dec = if (running > pref) running - pref else 0;
        const now: i96 = std.Io.Clock.awake.now(self.io).nanoseconds;
        var window_toks: u64 = 0;
        for (self.marks) |m| {
            if (m.tokens > 0 and m.at >= now - window_ns) window_toks += m.tokens;
        }
        return .{
            .running = running,
            .prefilling = pref,
            .decoding = dec,
            .waiting = self.pending.items.len,
            .requests_started = self.requests_started,
            .used_kv_tokens = used_kv,
            .prompt_tokens_total = self.prompt_tokens_total,
            .prefill_cache_tokens_total = self.prefill_cache_tokens_total,
            .prefill_seconds_total = @as(f64, @floatFromInt(self.prefill_ns_total)) / 1e9,
            .completion_tokens_total = self.completion_tokens_total,
            .decode_seconds_total = @as(f64, @floatFromInt(self.decode_ns_total)) / 1e9,
            .drafted_total = self.drafted_total,
            .accepted_total = self.accepted_total,
            .draft_wait_ns = self.draft_wait_ns,
            .adaptive_rounds = self.adaptive_rounds,
            .shared_mtp_rounds = self.shared_mtp_rounds,
            .shared_plain_rounds = self.shared_plain_rounds,
            .speed_rounds = self.speed_rounds,
            .speed_limited = self.speed_limited,
            .live_decode_tps = @as(f64, @floatFromInt(window_toks)) / 2.0,
            .generation_tokens_running = gen_running,
            .decode_rounds_total = self.decode_rounds_total,
            .fin = self.fin,
            .live_prefill_tps = if (self.prefill_at != 0 and now - self.prefill_at <= window_ns) self.prefill_rate else 0.0,
        };
    }

    pub fn init(a: Allocator, io: std.Io, eng: *engine_mod.Engine) !Scheduler {
        const active = try a.alloc(?*ReqState, eng.num_slots);
        @memset(active, null);
        const enabled = if (std.c.getenv("TF_M5_NGRAM")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const latency = if (std.c.getenv("TF_M5_PREFILL_LATENCY")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        const sampled_topp = if (std.c.getenv("TF_M5_SAMPLED_TOPP_SPEC")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const sampled_b2 = if (std.c.getenv("TF_M5_SAMPLED_B2")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const mtp_b2_depth = try parseMtpB2Depth(if (std.c.getenv("TF_M5_MTP_B2_DEPTH")) |v| std.mem.span(v) else null);
        const slice_active = try parsePrefillSliceActive(if (std.c.getenv("TF_M5_PREFILL_SLICE_ACTIVE")) |v| std.mem.span(v) else null);
        return .{ .a = a, .io = io, .eng = eng, .active = active, .ngram_enabled = enabled, .prefill_latency = latency, .sampled_topp_spec = sampled_topp, .sampled_b2_spec = sampled_b2, .mtp_b2_depth = mtp_b2_depth, .prefill_slice_active = slice_active };
    }

    pub fn parseMtpB2Depth(raw_opt: ?[]const u8) !usize {
        const raw = raw_opt orelse return 3;
        const d = try std.fmt.parseInt(usize, raw, 10);
        if (d != 0 and d != 2 and d != 3) return error.BadExperimentFlag;
        return d;
    }

    pub fn parsePrefillSliceActive(raw_opt: ?[]const u8) !usize {
        const raw = raw_opt orelse return 2048;
        const n = try std.fmt.parseInt(usize, raw, 10);
        if (n > engine_mod.MAX_PREFILL_CHUNK) return error.BadPrefillChunk;
        return n;
    }

    fn hasDecodingSlot(self: *Scheduler) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.active) |mreq| {
            if (mreq) |r| if (r.decode_start_ns != 0) return true;
        }
        return false;
    }

    fn prefillPieceEnd(self: *Scheduler, len: usize, start: usize) usize {
        if (!self.eng.interleave) return len;
        if (self.prefill_latency and start == 0 and len >= self.eng.prefill_chunk and self.prefill_slice_active != 0) {
            return prefix_mod.pieceEndGrid(len, start, @min(2048, self.prefill_slice_active), self.eng.prefill_chunk);
        }
        if (self.prefill_slice_active != 0 and self.hasDecodingSlot()) {
            return prefix_mod.relativePieceEnd(len, start, self.prefill_slice_active, self.eng.prefill_chunk);
        }
        return prefix_mod.pieceEnd(len, start, self.eng.prefill_chunk);
    }

    pub fn deinit(self: *Scheduler) void {
        self.a.free(self.active);
        self.pending.deinit(self.a);
    }

    pub fn submit(self: *Scheduler, req: *ReqState) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.stop_flag) return error.TpSessionAborted;
        if (self.maintenance) return error.Maintenance;
        req.submit_ns = @intCast(std.Io.Clock.awake.now(self.io).nanoseconds);
        try self.pending.append(self.a, req);
        self.cond.signal(self.io);
    }

    fn stopLocked(self: *Scheduler, err: anyerror) void {
        if (self.stop_flag) return;
        self.stop_flag = true;
        self.eng.abortTpSession(err);
        if (self.listen_fd >= 0) _ = std.c.shutdown(self.listen_fd, std.os.linux.SHUT.RDWR);
        for (self.active) |*slot| {
            const req = slot.* orelse continue;
            slot.* = null;
            req.markDone("tp_session_abort", true);
        }
        for (self.pending.items) |req| req.markDone("tp_session_abort", true);
        self.pending.clearRetainingCapacity();
        self.prefilling_count = 0;
        self.cond.signal(self.io);
    }

    fn fatal(self: *Scheduler, err: anyerror) bool {
        if (!self.eng.tp.isDistributed() and err != error.RoceGpuTimeout and err != error.RoceProxyFailed) return false;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.stopLocked(err);
        return true;
    }

    // Explicit, local maintenance only. Never overlap inference or other control packets.
    pub fn resumeAdmissions(self: *Scheduler) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.maintenance = false;
    }

    pub fn checkpointIdle(self: *Scheduler) !u64 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.stop_flag or self.pending.items.len != 0) return error.SchedulerBusy;
        for (self.active) |slot| if (slot != null) return error.SchedulerBusy;
        const eng = self.eng;
        if (eng.retired.session_dir == null) return error.CheckpointNotSaved;
        var saved = true;
        try @import("cuda_api.zig").check(eng.cuda.cuCtxSetCurrent(eng.cuda.ctx));
        for (eng.prefix.slots, 0..) |*sp, i| {
            const cmd = eng.retired.checkpointCommand(sp, i) orelse continue;
            eng.comm.sendCtrl(cmd, &.{}) catch |err| {
                self.stopLocked(err);
                return err;
            };
            const ok = eng.retired.checkpoint(eng, cmd) catch |err| {
                self.stopLocked(err);
                return err;
            };
            if (!ok) saved = false;
        }
        // Fence both writers even when all four prompts are outside the persistence range.
        const comm = @import("tp_comm.zig");
        eng.comm.sendCtrl(.{ .op = @backingInt(comm.CtrlOp.drain), .flags = 0 }, &.{}) catch |err| {
            self.stopLocked(err);
            return err;
        };
        const drained = eng.retired.drain(eng) catch |err| {
            self.stopLocked(err);
            return err;
        };
        if (!drained or !saved) return error.CheckpointNotSaved;
        self.maintenance = true;
        return self.requests_started;
    }

    pub fn dumpIdle(self: *Scheduler) !struct { files: usize, tokens: u64 } {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.stop_flag) return error.TpSessionAborted;
        for (self.active) |slot| if (slot != null) return error.SchedulerBusy;
        const n = self.eng.dumpW1Hessians(self.io) catch |err| {
            if (err == error.RoceGpuTimeout or err == error.RoceProxyFailed or err == error.CudaError) self.stopLocked(err);
            return err;
        };
        return .{ .files = n, .tokens = self.eng.w1_hessian_tokens };
    }

    pub fn runLoop(self: *Scheduler) void {
        var policy: SharedPolicy = .{};
        _ = self.eng.cuda.cuCtxSetCurrent(self.eng.cuda.ctx);
        while (true) {
            // 1. Admit pending requests into free slots and run batched prefill.
            while (self.nextPrefill()) |req| {
                const t0 = std.Io.Clock.awake.now(self.io);
                if (self.eng.kv_pool.enabled and req.prefill_offset == req.prefix_matched) {
                    const need_min = @min(@as(usize, self.eng.max_seq), req.prompt_ids.len + 1);
                    const need_want = @min(@as(usize, self.eng.max_seq), req.prompt_ids.len + @min(req.max_tokens, 65536));
                    self.ensureSlotCapacity(req.slot, req.prefix_matched, need_min, need_want) catch |err| {
                        if (self.fatal(err)) return;
                        self.mu.lockUncancelable(self.io);
                        self.prefilling_count -= 1;
                        self.mu.unlock(self.io);
                        self.releaseSlot(req.slot);
                        req.markDone("error", true);
                        continue;
                    };
                }
                if (req.prefill_offset == req.prefix_matched and (self.eng.prefix.idle_cache or req.allow_sibling)) {
                    const reuse = self.eng.prepareRetired(req.slot, req.prompt_ids, req.prefix_matched, req.allow_sibling) catch |err| {
                        self.mu.lockUncancelable(self.io);
                        self.stopLocked(err);
                        self.mu.unlock(self.io);
                        return;
                    };
                    if (reuse > 0) {
                        req.prefix_kind = .snap;
                        req.prefix_matched = reuse;
                        req.prefill_offset = reuse;
                    }
                }
                const start = req.prefill_offset;
                const end = self.prefillPieceEnd(req.prompt_ids.len, start);
                const partial = end < req.prompt_ids.len;
                const first_tok = self.eng.prefillPiece(
                    req.slot,
                    req.prompt_ids[0..end],
                    start,
                    if (start == req.prefix_matched) req.prefix_kind else .live,
                    req.temperature,
                    req.top_p,
                    req.min_p,
                    &req.rng,
                    partial,
                ) catch |err| {
                    if (self.fatal(err)) return;
                    self.mu.lockUncancelable(self.io);
                    self.prefilling_count -= 1;
                    self.mu.unlock(self.io);
                    self.releaseSlot(req.slot);
                    req.markDone("error", true);
                    continue;
                };
                const t1 = std.Io.Clock.awake.now(self.io);
                req.prefill_ns += @intCast(t1.nanoseconds - t0.nanoseconds);
                if (partial) {
                    req.prefill_offset = end;
                    break;
                }
                req.decode_start_ns = @intCast(t1.nanoseconds);

                {
                    self.mu.lockUncancelable(self.io);
                    defer self.mu.unlock(self.io);
                    self.prefilling_count -= 1;
                    self.prompt_tokens_total += req.prompt_ids.len;
                    self.prefill_cache_tokens_total += req.prefix_matched;
                    self.prefill_ns_total += @intCast(@max(req.prefill_ns, 1));
                    req.pos = @intCast(req.prompt_ids.len);
                    const computed = req.prompt_ids.len - @min(req.prefix_matched, req.prompt_ids.len);
                    self.prefill_rate = @as(f64, @floatFromInt(computed)) / (@as(f64, @floatFromInt(@max(req.prefill_ns, 1))) / 1e9);
                    self.prefill_at = t1.nanoseconds;
                    self.deliverLocked(req, &.{first_tok}, true, t1.nanoseconds);
                }
                if (self.eng.interleave) break;
            }

            // 2. Gather all active decoding slots.
            var slots: [engine_mod.MAX_DECODE_SLOTS]i32 = undefined;
            var tids: [engine_mod.MAX_DECODE_SLOTS]i32 = undefined;
            var pos_arr: [engine_mod.MAX_DECODE_SLOTS]i32 = undefined;
            var temps: [engine_mod.MAX_DECODE_SLOTS]f32 = undefined;
            var top_ps: [engine_mod.MAX_DECODE_SLOTS]f32 = undefined;
            var min_ps: [engine_mod.MAX_DECODE_SLOTS]f32 = undefined;
            var rngs: [engine_mod.MAX_DECODE_SLOTS]*std.Random.DefaultPrng = undefined;
            var reqs: [engine_mod.MAX_DECODE_SLOTS]*ReqState = undefined;
            var out_toks: [engine_mod.MAX_DECODE_SLOTS]u32 = undefined;
            var B: usize = 0;

            {
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                for (self.active, 0..) |mreq, sl| {
                    if (mreq) |r| {
                        if (r.isCancelled(r.decode_start_ns == 0)) {
                            self.cancelLocked(r);
                            continue;
                        }
                        if (r.decode_start_ns == 0) continue;
                        slots[B] = @intCast(sl);
                        tids[B] = @intCast(r.next_tok);
                        pos_arr[B] = @intCast(r.pos);
                        temps[B] = r.temperature;
                        top_ps[B] = r.top_p;
                        min_ps[B] = r.min_p;
                        rngs[B] = &r.rng;
                        reqs[B] = r;
                        B += 1;
                    }
                }
                if (B == 0 and self.pending.items.len == 0 and self.prefilling_count == 0) {
                    if (self.stop_flag) return;
                    self.cond.waitUncancelable(self.io, &self.mu);
                    continue;
                }
            }
            if (B == 0) continue;
            if (self.eng.kv_pool.enabled) {
                self.ensureDecodeCapacity(reqs[0..B]) catch |err| {
                    if (self.fatal(err)) return;
                };
            }

            const copied = self.copyOrSubset(reqs[0..B]) catch |err| {
                if (self.fatal(err)) return;
                for (reqs[0..B]) |r| {
                    self.releaseSlot(r.slot);
                    r.markDone("error", true);
                }
                continue;
            };
            if (copied) continue;
            if (B == 1 and self.eng.mtp_enabled and self.eng.mtp.w.loaded) {
                const r = reqs[0];
                const used = self.speculate(r, slots[0], tids[0], pos_arr[0]) catch |err| {
                    if (self.fatal(err)) return;
                    self.releaseSlot(r.slot);
                    r.markDone("error", true);
                    continue;
                };
                if (used) continue;
            }

            var shared_depth = self.eng.sharedDepth(B);
            for (reqs[0..B]) |r| shared_depth = @min(shared_depth, r.shared_limit, r.outputBudget(@intCast(@min(self.eng.max_seq, self.eng.kvSlotCap(r.slot)))) -| 1);
            if (shared_depth > 2) shared_depth = chooseDynamicDepth(reqs[0..B], shared_depth, false);
            const eligible = shared_depth != 0 and sharedEligible(reqs[0..B], self.eng.max_seq, shared_depth, self.sampled_topp_spec);
            const adapt = self.eng.adaptive_shared and eligible;
            if (adapt) policy.select(reqs[0..B]);
            const plain = adapt and policy.remaining != 0;
            if (eligible and !plain) {
                var outputs: [engine_mod.MAX_VERIFY_SEQS][engine_mod.VERIFY_K]u32 = undefined;
                var counts: [engine_mod.MAX_VERIFY_SEQS]usize = undefined;
                const t0 = std.Io.Clock.awake.now(self.io);
                self.eng.forwardSharedMtp(slots[0..B], tids[0..B], pos_arr[0..B], temps[0..B], top_ps[0..B], min_ps[0..B], rngs[0..B], shared_depth, &outputs, &counts) catch |err| {
                    if (self.fatal(err)) return;
                    for (0..B) |i| {
                        self.releaseSlot(reqs[i].slot);
                        reqs[i].markDone("error", true);
                    }
                    continue;
                };
                const t1 = std.Io.Clock.awake.now(self.io);
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                self.decode_ns_total += @intCast(@max(t1.nanoseconds - t0.nanoseconds, 1));
                self.decode_rounds_total += 1;
                if (reqs[0].trace) {
                    var total: usize = 0;
                    for (counts[0..B]) |v| total += v;
                    std.debug.print("[round] id={d} mode=shared n={d} pos={d} depth={d} tokens={d} us={d}\n", .{ reqs[0].http_id, B, pos_arr[0], shared_depth, total, @divTrunc(t1.nanoseconds - t0.nanoseconds, 1000) });
                }
                self.shared_mtp_rounds += 1;
                self.drafted_total += B * shared_depth;
                if (adapt) policy.speculative(counts[0..B], shared_depth, @intCast(@max(t1.nanoseconds - t0.nanoseconds, 1)));
                for (0..B) |i| {
                    observeAcceptance(reqs[i], shared_depth, counts[i] - 1);
                    self.accepted_total += counts[i] - 1;
                    self.deliverLocked(reqs[i], outputs[i][0..counts[i]], false, t1.nanoseconds);
                }
                continue;
            }

            // Fallback: plain batched M=B CUDA Graph decode step across all active slots.
            const tp_s = std.Io.Clock.awake.now(self.io);
            self.eng.forwardDecodeBatch(
                slots[0..B],
                tids[0..B],
                pos_arr[0..B],
                temps[0..B],
                top_ps[0..B],
                min_ps[0..B],
                rngs[0..B],
                out_toks[0..B],
            ) catch |err| {
                if (self.fatal(err)) return;
                for (0..B) |i| {
                    self.releaseSlot(reqs[i].slot);
                    reqs[i].markDone("error", true);
                }
                continue;
            };

            const tp_e = std.Io.Clock.awake.now(self.io);
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (plain) {
                self.shared_plain_rounds += 1;
                policy.ordinary(@intCast(@max(tp_e.nanoseconds - tp_s.nanoseconds, 1)));
            }
            self.decode_ns_total += @intCast(@max(tp_e.nanoseconds - tp_s.nanoseconds, 1));
            self.decode_rounds_total += 1;
            for (0..B) |i| self.deliverLocked(reqs[i], out_toks[i..][0..1], false, tp_e.nanoseconds);
        }
    }

    fn dynamicDepthEnabled() bool {
        if (std.c.getenv("TF_M5_DYNAMIC_DEPTH")) |raw| {
            if (std.mem.eql(u8, std.mem.span(raw), "0")) return false;
        }
        return true;
    }

    fn observeAcceptance(r: *ReqState, drafted: usize, accepted: usize) void {
        if (drafted == 0) return;
        const trials: f32 = @floatFromInt(@min(accepted + 1, drafted));
        const hits: f32 = @floatFromInt(accepted);
        r.acc_hits_ema = r.acc_hits_ema * 0.85 + hits;
        r.acc_trials_ema = r.acc_trials_ema * 0.85 + trials;
    }

    fn reqAcceptProb(r: *const ReqState) f32 {
        if (r.acc_trials_ema <= 1e-4) return 0.70;
        return std.math.clamp(r.acc_hits_ema / r.acc_trials_ema, 0.05, 0.96);
    }

    // Q56c: Choose depth d in [2..cap] maximizing expected tokens / round_ms(B, d).
    // Latency model calibrated directly from Q48 6,814-round measurements on 2x GB10.
    pub fn chooseDynamicDepth(reqs: []const *ReqState, cap: usize, sampled_c1: bool) usize {
        if (cap <= 2 or !dynamicDepthEnabled()) return cap;
        const B = reqs.len;
        const times: [5]f32 = if (sampled_c1)
            .{ 0.0, 48.0, 54.0, 61.0, 68.5 }
        else switch (B) {
            2 => .{ 0.0, 60.0, 67.0, 75.0, 83.0 },
            3 => .{ 0.0, 70.0, 77.8, 87.5, 97.5 },
            else => .{ 0.0, 76.0, 85.4, 99.3, 114.0 },
        };
        // Q58: At B=2, d=2->d=3 costs only +7.1 ms (+10.8%) and correlated text makes d=3 beat d=2 even on prose.
        const lo: usize = if (B == 2 and !sampled_c1) @min(@as(usize, 3), cap) else 2;
        const hi: usize = @min(cap, 4);
        var best_d: usize = lo;
        var best_rate: f32 = -1.0;
        var d: usize = lo;
        while (d <= hi) : (d += 1) {
            var exp_toks: f32 = 0.0;
            for (reqs) |r| {
                const p = reqAcceptProb(r);
                var pow: f32 = 1.0;
                var sum: f32 = 1.0;
                for (0..d) |_| {
                    pow *= p;
                    sum += pow;
                }
                exp_toks += sum;
            }
            const rate = exp_toks / times[d];
            if (rate > best_rate) {
                best_rate = rate;
                best_d = d;
            }
        }
        return best_d;
    }

    pub fn sampledSpecEligible(self: *const Scheduler, temperature: f32, top_p: f32, budget: usize) bool {
        if (temperature <= 0 or budget < engine_mod.VERIFY_K) return false;
        if (self.sampled_topp_spec) return top_p > 0.0;
        return top_p >= 0.9999;
    }

    pub fn b2GreedySpecEligible(reqs: []const *ReqState, pos_arr: []const i32, depth: usize, max_seq: u32) bool {
        if (reqs.len != 2 or pos_arr.len != 2) return false;
        if (depth != 2 and depth != 3) return false;
        const vk: usize = depth + 1;
        for (reqs, pos_arr) |r, pos| {
            if (r.temperature > 0) return false;
            if (pos < 1) return false;
            if (@as(usize, @intCast(pos)) + vk > max_seq) return false;
            if (r.outputBudget(max_seq) < 2) return false;
        }
        return true;
    }

    fn speculateB2Greedy(self: *Scheduler, reqs: []const *ReqState, slots: []const i32, tids: []const i32, pos_arr: []const i32) !bool {
        const depth = self.mtp_b2_depth;
        var rows: [engine_mod.MAX_VERIFY_SEQS][engine_mod.VERIFY_K]u32 = undefined;
        var counts: [engine_mod.MAX_VERIFY_SEQS]usize = undefined;
        const start = std.Io.Clock.awake.now(self.io);
        try self.eng.forwardMtpBatchDepth(slots, tids, pos_arr, depth, &rows, &counts);
        const end = std.Io.Clock.awake.now(self.io);
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.decode_ns_total += @intCast(@max(end.nanoseconds - start.nanoseconds, 1));
        self.decode_rounds_total += 1;
        self.drafted_total += 2 * depth;
        self.accepted_total += (counts[0] - 1) + (counts[1] - 1);
        for (0..2) |i| self.deliverLocked(reqs[i], rows[i][0..counts[i]], false, end.nanoseconds);
        return true;
    }

    pub fn b2SampledSpecEligible(reqs: []const *ReqState, pos_arr: []const i32, sampled_topp_spec: bool, max_seq: u32) bool {
        if (reqs.len != 2 or pos_arr.len != 2) return false;
        const vk: usize = 4; // depth=3 -> 2*4 = 8 verify rows
        for (reqs, pos_arr) |r, pos| {
            if (r.temperature <= 0) return false;
            if (sampled_topp_spec) {
                if (r.top_p <= 0.0) return false;
            } else {
                if (r.top_p < 0.9999) return false;
            }
            if (pos < 1) return false;
            if (@as(usize, @intCast(pos)) + vk > max_seq) return false;
            if (r.outputBudget(max_seq) < vk) return false;
        }
        return true;
    }

    fn speculateB2Sampled(self: *Scheduler, reqs: []const *ReqState, slots: []const i32, tids: []const i32, pos_arr: []const i32) !bool {
        var rows: [2][engine_mod.VERIFY_K]u32 = undefined;
        var counts: [2]usize = undefined;
        const start = std.Io.Clock.awake.now(self.io);
        try self.eng.forwardMtpSampledB2(
            .{ slots[0], slots[1] },
            .{ tids[0], tids[1] },
            .{ pos_arr[0], pos_arr[1] },
            .{ reqs[0].temperature, reqs[1].temperature },
            .{ reqs[0].top_p, reqs[1].top_p },
            .{ reqs[0].min_p, reqs[1].min_p },
            .{ &reqs[0].rng, &reqs[1].rng },
            &rows,
            &counts,
        );
        const end = std.Io.Clock.awake.now(self.io);
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.decode_ns_total += @intCast(@max(end.nanoseconds - start.nanoseconds, 1));
        self.decode_rounds_total += 1;
        self.drafted_total += 6; // 2 * depth(3)
        self.accepted_total += (counts[0] - 1) + (counts[1] - 1);
        for (0..2) |i| self.deliverLocked(reqs[i], rows[i][0..counts[i]], false, end.nanoseconds);
        return true;
    }

    // A strict subset with a strong 16-token anchor or prediction may use a wide
    // verified-copy graph between full rounds of shared decode (gap >= 1).
    fn copyOrSubset(self: *Scheduler, reqs: []*ReqState) !bool {
        if (try self.copyRound(reqs)) {
            self.partial_copy_credit = 0;
            return true;
        }
        if (reqs.len < 2 or reqs.len > copy.lanes or !self.ngram_enabled or !self.eng.mtp_enabled or !self.eng.mtp.w.loaded) return false;
        if (self.partial_copy_credit != 0) {
            self.partial_copy_credit -= 1;
            return false;
        }
        var gap: u8 = 1;
        var ready: [copy.lanes]*ReqState = undefined;
        var count: usize = 0;
        for (reqs) |r| {
            if (r.partial_copy_gap == 0) return false;
            gap = @max(gap, r.partial_copy_gap);
            if (r.temperature > 0 or r.no_copy or !r.wide_copy or r.pos < 1) continue;
            const gen = r.tokens.items;
            var tmp: [copy.rows]i32 = undefined;
            const explicit = r.wide_prediction and r.prediction.wide(gen, tmp[0..5]) != null;
            if (explicit or copy.strongPrompt(r.prompt_ids, gen, 5)) {
                ready[count] = r;
                count += 1;
            }
        }
        if (count == 0 or count == reqs.len) return false;
        if (try self.copyRound(ready[0..count])) {
            self.partial_copy_credit = gap;
            return true;
        }
        return false;
    }

    fn copyRound(self: *Scheduler, reqs: []*ReqState) !bool {
        const n = reqs.len;
        if (!self.ngram_enabled or !self.eng.mtp_enabled or !self.eng.mtp.w.loaded or n == 0 or n > copy.lanes) return false;
        const k = copy.widths[n - 1];
        var batch = copy.Batch{};
        var cursors: [copy.lanes]?usize = @splat(null);
        for (reqs, 0..) |r, i| {
            if (r.temperature > 0 or r.no_copy or !r.wide_copy or r.pos < 1 or r.outputBudget(@intCast(@min(self.eng.max_seq, self.eng.kvSlotCap(r.slot)))) < k) return false;
            batch.slots[i] = @intCast(r.slot);
            batch.pos[i] = @intCast(r.pos);
            batch.ids[i * k] = @intCast(r.next_tok);
            const dest = batch.ids[i * k + 1 ..][0 .. k - 1];
            if (r.wide_prediction and r.prediction.ids.len > 0) {
                cursors[i] = r.prediction.wide(r.tokens.items, dest);
                if (cursors[i] != null) continue;
            }
            if (!copy.continuation(r.prompt_ids, r.tokens.items, dest)) return false;
            for (dest) |id| if (id < 0 or id >= self.eng.cfg.vocab_size) return false;
        }
        const start = std.Io.Clock.awake.now(self.io);
        const out = try self.eng.execCopy(&batch, n, k);
        const end = std.Io.Clock.awake.now(self.io);
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.decode_rounds_total += 1;
        self.decode_ns_total += @intCast(@max(end.nanoseconds - start.nanoseconds, 1));
        self.drafted_total += n * (k - 1);
        if (reqs[0].trace) {
            var total: usize = 0;
            for (out.len[0..n]) |v| total += v;
            std.debug.print("[round] id={d} mode=widecopy n={d} pos={d} depth={d} tokens={d} us={d}\n", .{ reqs[0].http_id, n, reqs[0].pos, k - 1, total, @divTrunc(end.nanoseconds - start.nanoseconds, 1000) });
        }
        for (reqs, 0..) |r, i| {
            if (cursors[i]) |cur| {
                r.prediction.cursor = cur;
                r.prediction.previous_len = r.tokens.items.len;
            }
            self.accepted_total += out.len[i] - 1;
            self.deliverLocked(r, out.tokens[i * k ..][0..out.len[i]], false, end.nanoseconds);
        }
        return true;
    }

    fn speculate(self: *Scheduler, r: *ReqState, slot: i32, tid: i32, pos: i32) !bool {
        const budget = r.outputBudget(@intCast(@min(self.eng.max_seq, self.eng.kvSlotCap(r.slot))));
        if (pos < 1 or budget < 2) return false;
        const greedy = r.temperature <= 0;
        if (!greedy and !self.sampledSpecEligible(r.temperature, r.top_p, budget)) return false;
        const cap = @min(engine_mod.NGRAM_MAX_DRAFT, budget - 1);
        var draft: [engine_mod.NGRAM_MAX_DRAFT]i32 = undefined;
        var n: usize = 0;
        if (greedy and self.ngram_enabled and !r.no_copy and cap >= 2) {
            n = r.prediction.draft(r.tokens.items, &draft);
            if (n < 2) n = findSuffixNgramDraft(r.prompt_ids, r.tokens.items, &draft);
            n = @min(n, cap);
            for (draft[0..n]) |id| {
                if (id < 0 or id >= self.eng.cfg.vocab_size) { n = 0; break; }
            }
        }
        var limit: usize = cap;
        const adaptive = greedy and n < 2 and self.eng.supportsAdaptiveMtp();
        if (n < 2 and !adaptive and budget < engine_mod.VERIFY_K) return false;

        var out: [engine_mod.NGRAM_VERIFY_K]u32 = undefined;
        var count: usize = 0;
        var drafted: usize = 0;
        const start = std.Io.Clock.awake.now(self.io);
        if (n >= 2) {
            drafted = n;
            try self.eng.forwardNgramVerify(slot, tid, draft[0..n], pos, &out, &count);
        } else if (adaptive) {
            // Rank 0 sends the chosen bound to rank 1 in the existing adaptive control.
            // Confidence gating can still stop earlier.
            limit = if (r.speed_policy) r.speed.choose(cap) else cap;
            limit = @min(limit, r.draft_limit);
            try self.eng.forwardMtpAdaptive(slot, tid, pos, limit, r.conf_override, &out, &count, &drafted);
        } else if (greedy) {
            var rows: [engine_mod.MAX_VERIFY_SEQS][engine_mod.VERIFY_K]u32 = undefined;
            var counts: [engine_mod.MAX_VERIFY_SEQS]usize = undefined;
            try self.eng.forwardMtpBatch(&.{slot}, &.{tid}, &.{pos}, &rows, &counts);
            count = counts[0];
            drafted = engine_mod.MTP_DEPTH;
            @memcpy(out[0..count], rows[0][0..count]);
        } else {
            const s_cap = @min(engine_mod.MTP_DEPTH, r.shared_limit, budget -| 1);
            const s_depth = chooseDynamicDepth(&.{r}, s_cap, true);
            drafted = s_depth;
            try self.eng.forwardMtpSampled(slot, tid, pos, r.temperature, r.top_p, r.min_p, &r.rng, s_depth, out[0..engine_mod.VERIFY_K], &count);
            observeAcceptance(r, drafted, count - 1);
        }
        const end = std.Io.Clock.awake.now(self.io);
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.decode_ns_total += @intCast(@max(end.nanoseconds - start.nanoseconds, 1));
        self.decode_rounds_total += 1;
        if (r.trace) std.debug.print("[round] id={d} mode={s} n=1 pos={d} depth={d} tokens={d} us={d}\n", .{ r.http_id, if (n >= 2) "copy" else if (adaptive) "adaptive" else "fixed", pos, drafted, count, @divTrunc(end.nanoseconds - start.nanoseconds, 1000) });
        self.drafted_total += drafted;
        self.accepted_total += count - 1;
        if (adaptive) {
            // A sibling is not the next step on the linear draft. Do not train on trees.
            if (r.speed_policy) {
                self.speed_rounds += 1;
                if (limit < cap) self.speed_limited += 1;
                if (!self.eng.adaptive_used_tree)
                    r.speed.observe(drafted, count - 1, @intCast(@max(end.nanoseconds - start.nanoseconds, 1)));
            }
            self.adaptive_rounds += 1;
            self.draft_wait_ns = self.eng.draft_wait_ns;
        }
        self.deliverLocked(r, out[0..count], false, end.nanoseconds);
        return true;
    }

    // Only successful queue writes count towards served throughput. Caller holds mu.
    fn deliverLocked(self: *Scheduler, r: *ReqState, tokens: []const u32, first: bool, at: i96) void {
        var queued: usize = 0;
        defer if (queued != 0) {
            self.completion_tokens_total += queued;
            self.markDecode(at, queued);
        };
        var reason: []const u8 = "length";
        var failed = false;
        for (tokens) |tok| {
            if (first and r.isCancelled(true)) {
                reason = "cancelled";
                break;
            }
            if (!first) r.pos += 1;
            if (tok == chat_mod.Special.eos or r.max_tokens == 0) {
                reason = "stop";
                break;
            }
            r.pushToken(tok) catch |err| {
                failed = err != error.Cancelled;
                reason = if (failed) "error" else "cancelled";
                break;
            };
            r.next_tok = tok;
            r.generated += 1;
            queued += 1;
            if (r.generated >= r.max_tokens or r.pos >= self.eng.max_seq or r.pos >= self.eng.kvSlotCap(r.slot)) break;
        } else return;
        r.decode_end_ns = @intCast(at);
        self.accountFinished(r);
        self.active[r.slot] = null;
        r.markDone(reason, failed);
    }

    fn cancelLocked(self: *Scheduler, r: *ReqState) void {
        if (r.decode_start_ns == 0) {
            self.prefilling_count -= 1;
            if (r.prefill_offset > r.prefix_matched) self.eng.prefix.invalidateSlot(r.slot);
        }
        self.active[r.slot] = null;
        r.markDone("cancelled", false);
    }

    fn nextPrefill(self: *Scheduler) ?*ReqState {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.stop_flag) return null;
        if (!self.eng.interleave) return self.admitOne();
        _ = self.admitOne();
        if (self.prefill_latency) return self.latencyPrefillLocked();
        for (0..self.active.len) |_| {
            const sl = self.prefill_cursor;
            self.prefill_cursor = (sl + 1) % self.active.len;
            const r = self.active[sl] orelse continue;
            if (r.decode_start_ns != 0) continue;
            if (!r.isCancelled(true)) return r;
            self.cancelLocked(r);
        }
        return null;
    }

    // Rank 0 only. Choose the least remaining *uncached* input for three
    // slices, then advance an independent round-robin cursor for fairness.
    // Keep all CUDA and TP operations, checkpoint boundaries and slot IDs intact.
    fn latencyPrefillLocked(self: *Scheduler) ?*ReqState {
        var oldest: ?*ReqState = null;
        var smallest: ?*ReqState = null;
        var decoding = false;
        for (0..self.active.len) |i| {
            const r = self.active[(self.prefill_cursor + i) % self.active.len] orelse continue;
            if (r.decode_start_ns != 0) {
                decoding = true;
                continue;
            }
            if (r.isCancelled(true)) {
                self.cancelLocked(r);
                continue;
            }
            if (r.allow_sibling and @import("sibling.zig").waitForConsumer(r, self.active, self.eng.prefill_chunk)) continue;
            if (oldest == null) oldest = r;
            if (smallest == null or r.prompt_ids.len - r.prefill_offset <
                smallest.?.prompt_ids.len - smallest.?.prefill_offset) smallest = r;
        }
        const best = smallest orelse {
            self.priority_left = 3;
            self.decode_credit = 0;
            return null;
        };
        // The caller decodes once after every slice. Give active streams
        // up to seven extra rounds between expensive slices. An exact hit
        // or a short tool return doesn't need to wait for that burst.
        if (decoding and self.decode_credit > 0 and best.prompt_ids.len - best.prefill_offset > 256) {
            self.decode_credit -= 1;
            return null;
        }
        const pick = if (self.priority_left == 0) oldest.? else best;
        if (self.priority_left == 0) {
            self.prefill_cursor = (pick.slot + 1) % self.active.len;
            self.priority_left = 3;
        } else self.priority_left -= 1;
        self.decode_credit = if (pick.prompt_ids.len - pick.prefill_offset > 256) 7 else 0;
        return pick;
    }

    // Caller holds mu.
    fn admitOne(self: *Scheduler) ?*ReqState {
        if (self.stop_flag or self.pending.items.len == 0) return null;
        var idle_mask: [engine_mod.MAX_DECODE_SLOTS]bool = @splat(false);
        var any_idle = false;
        for (self.active, 0..) |mreq, sl| {
            if (mreq == null) {
                idle_mask[sl] = true;
                any_idle = true;
            }
        }
        if (!any_idle) return null;
        // Drop cancelled heads first, then check shared KV pool capacity before admitting!
        while (self.pending.items.len != 0 and self.pending.items[0].isCancelled(true)) {
            const c = self.pending.orderedRemove(0);
            c.markDone("cancelled", false);
        }
        if (self.pending.items.len == 0) return null;
        if (self.eng.kv_pool.enabled) {
            var active_min: [kv_pool_mod.max_slots]u32 = @splat(0);
            for (self.active, 0..) |mreq, sl| {
                if (mreq) |ar| {
                    const live_len = @max(@as(usize, ar.pos), ar.prompt_ids.len) + 32;
                    active_min[sl] = @min(self.eng.max_seq, kv_pool_mod.KvPool.alignUp(live_len));
                }
            }
            const head = self.pending.items[0];
            if (!self.eng.kv_pool.canAdmit(active_min, head.prompt_ids.len + 1)) return null;
        }
        const req = self.pending.orderedRemove(0);
        const match = self.eng.prefix.findBestIdle(idle_mask[0..self.active.len], req.prompt_ids).?;
        std.debug.print("[Prefix] prompt={d} common={d} reused={d} compute={d} source={s} slot={d}\n", .{
            req.prompt_ids.len, match.common, match.matched, req.prompt_ids.len - match.matched, @tagName(match.kind), match.slot,
        });
        req.slot = match.slot;
        req.prefix_kind = match.kind;
        req.prefix_matched = match.matched;
        req.prefill_offset = match.matched;
        self.prefilling_count += 1;
        self.requests_started += 1;
        req.admission = self.requests_started;
        self.eng.prefix.slots[match.slot].last_used = self.requests_started;
        self.active[match.slot] = req;
        return req;
    }

    fn ensureSlotCapacity(self: *Scheduler, target_slot: usize, target_keep: usize, target_min: usize, target_want: usize) !void {
        var active_mask: [kv_pool_mod.max_slots]bool = @splat(false);
        var active_used: [kv_pool_mod.max_slots]u32 = @splat(0);
        var active_min: [kv_pool_mod.max_slots]u32 = @splat(0);
        var idle_used: [kv_pool_mod.max_slots]u32 = @splat(0);
        var idle_lru: [kv_pool_mod.max_slots]u64 = @splat(0);
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (0..self.active.len) |sl| {
                const sp = &self.eng.prefix.slots[sl];
                idle_lru[sl] = sp.last_used;
                if (self.active[sl]) |ar| {
                    active_mask[sl] = true;
                    const u = if (ar.decode_start_ns != 0) @as(usize, ar.pos) else ar.prefill_offset;
                    active_used[sl] = @intCast(@min(u, self.eng.kvSlotCap(sl)));
                    active_min[sl] = @min(self.eng.max_seq, kv_pool_mod.KvPool.alignUp(@max(u, ar.prompt_ids.len) + 32));
                } else {
                    const cached = @max(sp.live_tokens.items.len, if (sp.snap_valid) sp.snap_tokens.items.len else 0);
                    idle_used[sl] = @intCast(@min(cached, self.eng.kvSlotCap(sl)));
                }
            }
        }
        const wire_opt = try self.eng.kv_pool.plan(
            active_mask,
            active_used,
            active_min,
            idle_used,
            idle_lru,
            target_slot,
            @intCast(@min(target_keep, self.eng.kvSlotCap(target_slot))),
            @intCast(target_min),
            @intCast(target_want),
        );
        if (wire_opt) |wire| try self.eng.kvRebalance(wire);
    }

    fn ensureDecodeCapacity(self: *Scheduler, reqs: []*ReqState) !void {
        for (reqs) |r| {
            const cap = self.eng.kvSlotCap(r.slot);
            if (cap >= self.eng.max_seq) continue;
            if (r.pos + 32 > cap and r.generated < r.max_tokens) {
                const need_min = @min(@as(usize, self.eng.max_seq), r.pos + kv_pool_mod.granularity);
                const need_want = @min(@as(usize, self.eng.max_seq), r.pos + 65536);
                self.ensureSlotCapacity(r.slot, r.pos, need_min, need_want) catch |err| switch (err) {
                    error.PoolFull => {},
                    else => return err,
                };
            }
        }
    }

    fn releaseSlot(self: *Scheduler, slot: usize) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.active[slot]) |r| self.accountFinished(r);
        self.active[slot] = null;
    }

    /// A request left its slot: fold it into the finished-request totals. Caller holds `mu`.
    fn accountFinished(self: *Scheduler, r: *const ReqState) void {
        if (r.decode_start_ns == 0) return; // failed before its prompt pass ended: nothing measured
        const end = @max(r.decode_end_ns, r.decode_start_ns);
        const decode_ns: u64 = @intCast(end - r.decode_start_ns);
        if (r.http_id != 0) std.debug.print("[timing] id={d} slot={d} in={d} reused={d} out={d} ttft_us={d} prefill_us={d} decode_us={d}\n", .{ r.http_id, r.slot, r.prompt_ids.len, r.prefix_matched, r.generated, @divTrunc(r.decode_start_ns - r.submit_ns, 1000), @divTrunc(r.prefill_ns, 1000), decode_ns / 1000 });
        const f = &self.fin;
        f.requests += 1;
        f.prompt_tokens += r.prompt_ids.len;
        f.cached_tokens += @min(r.prefix_matched, r.prompt_ids.len);
        f.generation_tokens += r.generated;
        f.prefill_ns += @intCast(@max(r.prefill_ns, 0));
        f.decode_ns += decode_ns;
        f.ttft_ns += @intCast(@max(r.decode_start_ns - r.submit_ns, 0));
        f.latency_ns += @intCast(@max(end - r.submit_ns, 0));
        if (r.generated > 1) f.tpot_seconds += (@as(f64, @floatFromInt(decode_ns)) / 1e9) / @as(f64, @floatFromInt(r.generated - 1));
    }
};

// A uniform linear window remains within the bounded verification arena.
// Unsupported sampling policies and near-end streams use the plain batch.
const SharedPolicy = struct {
    ids: [engine_mod.MAX_DECODE_SLOTS]u64 = @splat(0),
    rounds: usize = 0,
    tokens: usize = 0,
    spec_ns: u64 = 0,
    plain_ns: u64 = 0,
    remaining: usize = 0,

    fn select(self: *SharedPolicy, reqs: []*ReqState) void {
        var ids: @TypeOf(self.ids) = @splat(0);
        for (reqs) |r| ids[r.slot] = r.admission;
        if (!std.mem.eql(u64, &ids, &self.ids)) self.* = .{ .ids = ids };
    }

    fn speculative(self: *SharedPolicy, counts: []const usize, depth: usize, ns: u64) void {
        self.rounds += 1;
        self.spec_ns += ns;
        for (counts) |count| self.tokens += count;
        if (self.rounds < 8) return;
        const base = self.rounds * counts.len;
        if ((self.tokens - base) * 10 < base * depth * (if (counts.len >= 3) @as(usize, 5) else 4)) {
            self.remaining = 4;
        } else self.* = .{ .ids = self.ids };
    }

    fn ordinary(self: *SharedPolicy, ns: u64) void {
        self.remaining -= 1;
        if (self.tokens == 0) return;
        self.plain_ns += ns;
        if (self.remaining != 0) return;
        const idle = std.mem.countScalar(u64, &self.ids, 0);
        const plain_tokens = 4 * (self.ids.len - idle);
        const won = self.tokens != 0 and self.plain_ns * self.tokens * 100 <= self.spec_ns * plain_tokens * 95;
        self.* = .{ .ids = self.ids, .remaining = if (won) 12 else 0 };
    }
};

fn sharedEligible(reqs: []*ReqState, max_seq: u32, depth: usize, sampled_topp: bool) bool {
    if (reqs.len < 2 or depth == 0) return false;
    for (reqs) |r| {
        const greedy = r.temperature <= 0;
        if (r.pos < 1 or r.outputBudget(max_seq) < depth + 1) return false;
        if (!std.math.isFinite(r.temperature) or !std.math.isFinite(r.top_p) or !std.math.isFinite(r.min_p)) return false;
        if (!greedy and (r.top_p <= 0 or r.top_p > 1 or (!sampled_topp and r.top_p < 0.9999))) return false;
    }
    return true;
}

fn seqTokAt(prompt_ids: []const u32, gen_ids: []const u32, idx: usize) u32 {
    return if (idx < prompt_ids.len) prompt_ids[idx] else gen_ids[idx - prompt_ids.len];
}

/// Zero-overhead Suffix N-gram matcher over the last 8192 tokens of (prompt ++ generated).
/// Tries 5-gram, 4-gram (single match), and corroborated 3-gram (2 agreeing occurrences, MiaAI indexed-suffix rule).
fn findSuffixNgramDraft(
    prompt_ids: []const u32,
    gen_ids: []const u32,
    out_draft: *[engine_mod.NGRAM_MAX_DRAFT]i32,
) usize {
    const total = prompt_ids.len + gen_ids.len;
    const min_lookahead: usize = 2;
    if (total < 7) return 0;
    const win_start: usize = if (total > 8192) total - 8192 else 0;
    const n_lens = [_]usize{ 5, 4 };
    for (n_lens) |n| {
        if (total < n + min_lookahead + 1) continue;
        const tail_start = total - n;
        var pos: usize = total - n - min_lookahead;
        while (true) {
            var matched = true;
            for (0..n) |k| {
                if (seqTokAt(prompt_ids, gen_ids, pos + k) != seqTokAt(prompt_ids, gen_ids, tail_start + k)) {
                    matched = false;
                    break;
                }
            }
            if (matched) {
                const src = pos + n;
                const avail = @min(engine_mod.NGRAM_MAX_DRAFT, total - src);
                for (0..avail) |k| {
                    out_draft[k] = @intCast(seqTokAt(prompt_ids, gen_ids, src + k));
                }
                return avail;
            }
            if (pos <= win_start) break;
            pos -= 1;
        }
    }
    // Corroborated 3-gram: require 2 distinct prior occurrences that agree on the next 4 tokens!
    if (total >= 12) {
        const n: usize = 3;
        const tail_start = total - n;
        var first_src: ?usize = null;
        var pos: usize = total - n - 4;
        while (true) {
            var matched = true;
            for (0..n) |k| {
                if (seqTokAt(prompt_ids, gen_ids, pos + k) != seqTokAt(prompt_ids, gen_ids, tail_start + k)) {
                    matched = false;
                    break;
                }
            }
            if (matched) {
                const src = pos + n;
                if (first_src) |fsrc| {
                    var agree = true;
                    for (0..4) |k| {
                        if (seqTokAt(prompt_ids, gen_ids, src + k) != seqTokAt(prompt_ids, gen_ids, fsrc + k)) {
                            agree = false;
                            break;
                        }
                    }
                    if (agree) {
                        const avail = @min(engine_mod.NGRAM_MAX_DRAFT, total - fsrc);
                        for (0..avail) |k| out_draft[k] = @intCast(seqTokAt(prompt_ids, gen_ids, fsrc + k));
                        return avail;
                    }
                } else {
                    first_src = src;
                }
            }
            if (pos <= win_start) break;
            pos -= 1;
        }
    }
    return 0;
}

pub fn predictionText(v: std.json.Value) ![]const u8 {
    if (v != .object) return error.BadPrediction;
    const kind = v.object.get("type") orelse return error.BadPrediction;
    const content = v.object.get("content") orelse return error.BadPrediction;
    if (kind != .string or !std.mem.eql(u8, kind.string, "content") or content != .string or content.string.len > 65536) return error.BadPrediction;
    return content.string;
}

/// Request-local index. A mismatch can only reduce acceptance, never bypass verification.
pub const Prediction = struct {
    ids: []const u32 = &.{},
    suffixes: std.AutoHashMapUnmanaged([3]u32, usize) = .empty,
    cursor: usize = 0,
    previous_len: usize = 0,

    pub fn init(arena: Allocator, ids: []const u32) !Prediction {
        var result = Prediction{ .ids = ids };
        if (ids.len >= 5) for (3..ids.len - 1) |i| {
            try result.suffixes.put(arena, ids[i - 3 ..][0..3].*, i);
        };
        return result;
    }

    // The local cursor is speculative. Commit only after the entire batch has
    // been selected and successfully verified. Suffixes are immutable.
    fn wide(self: *const Prediction, gen: []const u32, out: []i32) ?usize {
        if (gen.len == 0 or self.ids.len <= out.len or self.previous_len > gen.len or out.len == 0) return null;
        var probe = self.*;
        if (probe.draft(gen, out) != out.len) return null;
        const expected = self.cursor + gen.len - self.previous_len;
        const n = @min(gen.len, 8);
        if (probe.cursor < n or (probe.cursor != expected and n < 8) or
            !std.mem.eql(u32, gen[gen.len - n ..], self.ids[probe.cursor - n .. probe.cursor])) return null;
        return probe.cursor;
    }

    fn draft(self: *Prediction, gen: []const u32, out: []i32) usize {
        if (self.ids.len < 3 or gen.len == 0) return 0;
        const n = @min(gen.len, 3);
        const tail = gen[gen.len - n ..];
        const expected = self.cursor + gen.len - self.previous_len;
        const start = if (expected >= n and expected <= self.ids.len and std.mem.eql(u32, tail, self.ids[expected - n .. expected]))
            expected
        else if (n == 3) self.suffixes.get(tail[0..3].*) orelse return 0 else return 0;
        self.cursor = start;
        self.previous_len = gen.len;
        const avail = @min(out.len, self.ids.len - start);
        for (0..avail) |i| out[i] = @intCast(self.ids[start + i]);
        return avail;
    }
};

test "prediction realigns on verified suffix and short ngrams leave tail untouched" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var prediction = try Prediction.init(arena.allocator(), &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    var out: [7]i32 = @splat(-1);
    try std.testing.expectEqual(7, prediction.draft(&.{1}, &out));
    try std.testing.expectEqual(0, prediction.draft(&.{ 1, 33, 44 }, &out));
    try std.testing.expectEqual(3, prediction.draft(&.{ 1, 33, 44, 4, 5, 6 }, &out));
    try std.testing.expectEqualSlices(i32, &.{ 7, 8, 9 }, out[0..3]);
    out = @splat(-1);
    try std.testing.expectEqual(2, findSuffixNgramDraft(&.{ 9, 8, 1, 2, 1, 2 }, &.{ 1, 2 }, &out));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, -1 }, out[0..3]);
}

test "fatal TP stops admissions, wakes pending and active callers and invalidates every prefix" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var eng: engine_mod.Engine = undefined;
    eng.tp = .{ .rank = 0, .size = 2 };
    eng.num_slots = 2;
    eng.comm = @import("tp_comm.zig").TpComm.initSingle(a);
    eng.interleave = true;
    var slots = [_]prefix_mod.SlotPrefix{ .{ .snap_valid = true }, .{ .snap_valid = true } };
    eng.prefix = .{ .slots = &slots };
    var sched = try Scheduler.init(a, io, &eng);
    defer sched.deinit();
    var r = ReqState{ .a = a, .io = io, .prompt_ids = &.{1}, .max_tokens = 10, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(42) };
    var other = r;
    var pending = r;
    try sched.submit(&r);
    try sched.submit(&other);
    try sched.submit(&pending);
    try std.testing.expect(sched.nextPrefill().? == &r);
    try std.testing.expect(sched.nextPrefill().? == &other);
    try std.testing.expect(sched.nextPrefill().? == &r);
    try std.testing.expect(sched.fatal(error.RoceGpuTimeout));
    try std.testing.expect(!slots[0].snap_valid and !slots[1].snap_valid);
    try std.testing.expect(r.failed and other.failed and pending.failed and pending.done);
    try std.testing.expect(sched.nextPrefill() == null);
    try std.testing.expectError(error.TpSessionAborted, sched.submit(&pending));
}

test "cancelled admissions and interrupted prefill leave no runnable GPU work" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var eng: engine_mod.Engine = undefined;
    eng.num_slots = 1;
    eng.interleave = true;
    var slots = [_]prefix_mod.SlotPrefix{.{ .snap_valid = true }};
    eng.prefix = .{ .slots = &slots };
    var sched = try Scheduler.init(a, io, &eng);
    defer sched.deinit();
    var pending = ReqState{ .a = a, .io = io, .prompt_ids = &.{ 1, 2, 3 }, .max_tokens = 2, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(42) };
    var active = pending;
    try sched.submit(&pending);
    pending.cancel();
    try sched.submit(&active);
    try std.testing.expect(sched.nextPrefill().? == &active);
    try std.testing.expect(pending.done and sched.requests_started == 1 and slots[0].snap_valid);
    active.prefill_offset = 2;
    active.cancel();
    try std.testing.expect(sched.nextPrefill() == null);
    try std.testing.expect(active.done and !slots[0].snap_valid and sched.prefilling_count == 0);
    try std.testing.expect(sched.active[0] == null);
}

test "peer close during a prompt is visible before a token is written" {
    var fds: [2]c_int = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketpairFailed;
    defer _ = std.c.close(fds[0]);
    var r = ReqState{ .a = std.testing.allocator, .io = std.testing.io, .prompt_ids = &.{1}, .max_tokens = 2, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(1), .client_fd = fds[0] };
    const open = !r.isCancelled(true);
    _ = std.c.close(fds[1]);
    try std.testing.expect(open and r.isCancelled(true));
}

test "only queued output counts at EOS, zero budget and speculative cutoff" {
    const a = std.testing.allocator;
    var eng: engine_mod.Engine = undefined;
    eng.num_slots = 1;
    eng.max_seq = 64;
    var sched = try Scheduler.init(a, std.testing.io, &eng);
    defer sched.deinit();
    for ([_]u32{ 0, 1, 2, 8 }, [_]usize{ 0, 1, 2, 2 }) |limit, want| {
        var r = ReqState{ .a = a, .io = std.testing.io, .prompt_ids = &.{1}, .max_tokens = limit, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(42), .decode_start_ns = 1, .pos = 1 };
        defer r.tokens.deinit(a);
        sched.active[0] = &r;
        const before = sched.completion_tokens_total;
        try std.testing.expectEqual(@min(limit, 2), r.outputBudget(3));
        sched.deliverLocked(&r, &.{11}, true, 1);
        if (!r.done) sched.deliverLocked(&r, &.{ 12, chat_mod.Special.eos, 13 }, false, 2);
        try std.testing.expect(r.done and sched.active[0] == null);
        try std.testing.expectEqual(want, r.tokens.items.len);
        try std.testing.expectEqual(want, sched.completion_tokens_total - before);
    }
    try std.testing.expectEqual(5, sched.fin.generation_tokens);
}

test "latency scheduling bounds long-request starvation and counts cache hits" {
    const a = std.testing.allocator;
    var eng: engine_mod.Engine = undefined;
    eng.num_slots = 4;
    eng.interleave = true;
    var sched = try Scheduler.init(a, std.testing.io, &eng);
    defer sched.deinit();
    sched.prefill_latency = true;
    const ids: [2048]u32 = @splat(1);
    var reqs: [4]ReqState = undefined;
    for (&reqs, 0..) |*r, i| {
        r.* = .{ .a = a, .io = std.testing.io, .prompt_ids = &ids, .max_tokens = 2, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(42), .slot = i };
        sched.active[i] = r;
    }
    reqs[3].prefill_offset = ids.len;
    for (0..16) |i| {
        const want = if (i % 4 == 3) i / 4 else 3;
        try std.testing.expectEqual(want, sched.nextPrefill().?.slot);
    }
    reqs[3].decode_start_ns = 1;
    try std.testing.expect(sched.nextPrefill() != null);
    for (0..7) |_| try std.testing.expect(sched.nextPrefill() == null);
    try std.testing.expect(sched.nextPrefill() != null);
    reqs[1].prefill_offset = ids.len - 12;
    try std.testing.expectEqual(@as(usize, 1), sched.nextPrefill().?.slot);
}

test "latency replay four 128K ledgers with bounded TTFT" {
    const a = std.testing.allocator;
    var eng: engine_mod.Engine = undefined;
    eng.num_slots = 4;
    eng.interleave = true;
    var sched = try Scheduler.init(a, std.testing.io, &eng);
    defer sched.deinit();
    const ids = try a.alloc(u32, 131072);
    defer a.free(ids);
    for ([_]bool{ false, true }) |policy| {
        sched.prefill_latency = policy;
        sched.prefill_cursor = 0;
        var reqs: [4]ReqState = undefined;
        for (&reqs, 0..) |*r, i| {
            r.* = .{ .a = a, .io = std.testing.io, .prompt_ids = ids, .max_tokens = 2, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(42), .slot = i };
            sched.active[i] = r;
        }
        var slices: usize = 0;
        var total: usize = 0;
        while (sched.nextPrefill()) |r| {
            slices += 1;
            r.prefill_offset = prefix_mod.pieceEnd(ids.len, r.prefill_offset, 6144);
            if (r.prefill_offset == ids.len) {
                total += slices;
                sched.active[r.slot] = null;
            }
        }
        try std.testing.expectEqual(@as(usize, 88), slices);
        if (policy) try std.testing.expect(total < 270) else try std.testing.expectEqual(@as(usize, 346), total);
        std.debug.print(" latency={} sum of finish slices={d} ", .{ policy, total });
    }
}

test "adaptive prefill slice shrinks only while another slot is decoding" {
    const a = std.testing.allocator;
    var eng: engine_mod.Engine = undefined;
    eng.num_slots = 2;
    eng.interleave = true;
    eng.prefill_chunk = 12288;
    var sched = try Scheduler.init(a, std.testing.io, &eng);
    defer sched.deinit();
    sched.prefill_slice_active = 2048;

    // Pure prefill (no decoding slot): full 12288 chunk preserved (0% cold prefill regression).
    try std.testing.expectEqual(@as(usize, 12288), sched.prefillPieceEnd(20000, 0));
    var prefilling = ReqState{ .a = a, .io = std.testing.io, .prompt_ids = &.{1}, .max_tokens = 16, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(1), .decode_start_ns = 0 };
    sched.active[0] = &prefilling;
    try std.testing.expectEqual(@as(usize, 12288), sched.prefillPieceEnd(20000, 0));

    sched.prefill_latency = true;
    try std.testing.expectEqual(@as(usize, 2048), sched.prefillPieceEnd(20000, 0));
    try std.testing.expectEqual(@as(usize, 12288), sched.prefillPieceEnd(20000, 2048));
    try std.testing.expectEqual(@as(usize, 5800), sched.prefillPieceEnd(5800, 0));
    try std.testing.expectEqual(@as(usize, 12289), sched.prefillPieceEnd(12289, 2048));
    sched.prefill_latency = false;

    // Concurrent decoding active on slot 1: prefill slices into 2048-token quanta.
    var decoding = prefilling;
    decoding.decode_start_ns = 12345;
    sched.active[1] = &decoding;
    try std.testing.expectEqual(@as(usize, 2048), sched.prefillPieceEnd(20000, 0));
    try std.testing.expectEqual(@as(usize, 12288), sched.prefillPieceEnd(20000, 10240));
    try std.testing.expectEqual(@as(usize, 14336), sched.prefillPieceEnd(20000, 12288));

    // Explicit rollback (TF_M5_PREFILL_SLICE_ACTIVE=0) restores exact 12288 P24 behavior.
    sched.prefill_slice_active = 0;
    try std.testing.expectEqual(@as(usize, 12288), sched.prefillPieceEnd(20000, 0));
    try std.testing.expectEqual(@as(usize, 0), try Scheduler.parsePrefillSliceActive("0"));
    try std.testing.expectEqual(@as(usize, 2048), try Scheduler.parsePrefillSliceActive(null));
    try std.testing.expectError(error.BadPrefillChunk, Scheduler.parsePrefillSliceActive("12289"));
}

test "sampled top_p speculation gate enables top_p=0.95 and preserves P24 rollback" {
    const a = std.testing.allocator;
    var eng: engine_mod.Engine = undefined;
    eng.num_slots = 2;
    var sched = try Scheduler.init(a, std.testing.io, &eng);
    defer sched.deinit();

    // Enabled by default: T=0.7, top_p=0.95 is eligible when budget >= VERIFY_K.
    sched.sampled_topp_spec = true;
    try std.testing.expect(sched.sampledSpecEligible(0.7, 0.95, engine_mod.VERIFY_K));
    try std.testing.expect(!sched.sampledSpecEligible(0.7, 0.95, engine_mod.VERIFY_K - 1));
    try std.testing.expect(!sched.sampledSpecEligible(0.7, 0.0, engine_mod.VERIFY_K));
    try std.testing.expect(!sched.sampledSpecEligible(0.0, 0.95, engine_mod.VERIFY_K));

    // Rollback (TF_M5_SAMPLED_TOPP_SPEC=0): restores exact P24 top_p >= 0.9999 gate.
    sched.sampled_topp_spec = false;
    try std.testing.expect(!sched.sampledSpecEligible(0.7, 0.95, engine_mod.VERIFY_K));
    try std.testing.expect(sched.sampledSpecEligible(0.7, 1.0, engine_mod.VERIFY_K));
}

test "B=2 greedy MTP gate enforces depth, budget, position bounds and homogeneous greedy mode" {
    const a = std.testing.allocator;
    var r0 = ReqState{ .a = a, .io = std.testing.io, .prompt_ids = &.{1}, .max_tokens = 16, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(1), .pos = 100 };
    var r1 = ReqState{ .a = a, .io = std.testing.io, .prompt_ids = &.{1}, .max_tokens = 16, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(2), .pos = 2047 };
    const reqs = [_]*ReqState{ &r0, &r1 };

    // Valid B=2 greedy at depth 2 (6 rows) and depth 3 (8 rows).
    try std.testing.expect(Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 2047 }, 2, 4096));
    try std.testing.expect(Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 2047 }, 3, 4096));
    // Rollback depth=0 or invalid depth=4 rejected.
    try std.testing.expect(!Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 2047 }, 0, 4096));
    try std.testing.expect(!Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 2047 }, 4, 4096));
    // Near max_seq boundary: pos + (depth + 1) > max_seq must fall back safely!
    try std.testing.expect(Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 4092 }, 3, 4096));
    try std.testing.expect(!Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 4093 }, 3, 4096));
    try std.testing.expect(Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 4093 }, 2, 4096));
    // Mixed greedy + sampled falls back to ordinary B=2 decode.
    r1.temperature = 0.7;
    try std.testing.expect(!Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 2047 }, 3, 4096));
    r1.temperature = 0;
    // Unequal output budget: 1 token remaining disables speculation for that final step.
    r0.generated = 15;
    try std.testing.expect(!Scheduler.b2GreedySpecEligible(&reqs, &.{ 100, 2047 }, 3, 4096));
    // Parser validation.
    try std.testing.expectEqual(@as(usize, 3), try Scheduler.parseMtpB2Depth(null));
    try std.testing.expectEqual(@as(usize, 0), try Scheduler.parseMtpB2Depth("0"));
    try std.testing.expectEqual(@as(usize, 2), try Scheduler.parseMtpB2Depth("2"));
    try std.testing.expectError(error.BadExperimentFlag, Scheduler.parseMtpB2Depth("4"));
}

test "B=2 sampled MTP gate enforces temperature, top_p, budget and position bounds" {
    const a = std.testing.allocator;
    var r0 = ReqState{ .a = a, .io = std.testing.io, .prompt_ids = &.{1}, .max_tokens = 16, .temperature = 0.7, .top_p = 0.95, .rng = std.Random.DefaultPrng.init(1), .pos = 100 };
    var r1 = ReqState{ .a = a, .io = std.testing.io, .prompt_ids = &.{1}, .max_tokens = 16, .temperature = 0.7, .top_p = 0.95, .rng = std.Random.DefaultPrng.init(2), .pos = 2047 };
    const reqs = [_]*ReqState{ &r0, &r1 };

    try std.testing.expect(Scheduler.b2SampledSpecEligible(&reqs, &.{ 100, 2047 }, true, 4096));
    try std.testing.expect(!Scheduler.b2SampledSpecEligible(&reqs, &.{ 100, 2047 }, false, 4096));
    // Boundary pos + 4 <= max_seq.
    try std.testing.expect(Scheduler.b2SampledSpecEligible(&reqs, &.{ 100, 4092 }, true, 4096));
    try std.testing.expect(!Scheduler.b2SampledSpecEligible(&reqs, &.{ 100, 4093 }, true, 4096));
    // Mixed greedy + sampled rejected.
    r1.temperature = 0.0;
    try std.testing.expect(!Scheduler.b2SampledSpecEligible(&reqs, &.{ 100, 2047 }, true, 4096));
    r1.temperature = 0.7;
    // Budget < 4 rejected.
    r0.generated = 13;
    try std.testing.expect(!Scheduler.b2SampledSpecEligible(&reqs, &.{ 100, 2047 }, true, 4096));
}

test "four shared nucleus requests honor each budget and independent top-p" {
    var states: [4]ReqState = undefined;
    var ptrs: [4]*ReqState = undefined;
    for (&states, 0..) |*r, i| {
        r.* = .{ .a = std.testing.allocator, .io = std.testing.io, .prompt_ids = &.{1}, .max_tokens = 32, .temperature = 0.7, .top_p = 0.95, .rng = std.Random.DefaultPrng.init(i), .slot = i, .pos = 1048573 };
        ptrs[i] = r;
    }
    states[1].top_p = 0.5;
    try std.testing.expect(sharedEligible(&ptrs, 1048576, 2, true));
    try std.testing.expect(!sharedEligible(&ptrs, 1048576, 2, false));
    states[3].pos += 1;
    try std.testing.expect(!sharedEligible(&ptrs, 1048576, 2, true));
    states[3].pos -= 1;
    states[2].temperature = 0;
    try std.testing.expect(sharedEligible(&ptrs, 1048576, 2, true));
    try std.testing.expect(!sharedEligible(&ptrs, 1048576, 2, false));
    states[2].temperature = 0.3;
    states[0].top_p = 0;
    try std.testing.expect(!sharedEligible(&ptrs, 1048576, 2, true));
}

test "wide request-local proposals preserve cursor on miss and check every suffix before realigning" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var ids: [52]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(100 + i);
    var pred = try Prediction.init(arena.allocator(), &ids);
    var out: [23]i32 = undefined;
    for (copy.widths) |k| {
        const len = k - 1;
        try t.expectEqual(@as(?usize, 1), pred.wide(ids[0..1], out[0..len]));
        for (out[0..len], 1..) |v, i| try t.expectEqual(@as(i32, @intCast(ids[i])), v);
        try t.expectEqual(@as(?usize, null), pred.wide(ids[0 .. ids.len - len + 1], out[0..len]));
        try t.expectEqual(@as(?usize, null), pred.wide(&.{ 100, 9999, 102 }, out[0..len]));
        try t.expectEqual(@as(?usize, null), pred.wide(&.{ 901, 113, 114, 115 }, out[0..len]));
        try t.expectEqual(@as(?usize, 16), pred.wide(&.{ 901, 108, 109, 110, 111, 112, 113, 114, 115 }, out[0..len]));
        try t.expectEqual(@as(i32, 116), out[0]);
        try t.expectEqual(@as(usize, 0), pred.cursor);
        try t.expectEqual(@as(usize, 0), pred.previous_len);
    }
    pred.cursor = 16;
    pred.previous_len = 9;
    try t.expectEqual(@as(?usize, null), pred.wide(ids[0..8], &out));
    try t.expectEqual(@as(?usize, 17), pred.wide(&.{ 901, 108, 109, 110, 111, 112, 113, 114, 115, 116 }, &out));
    try t.expectEqual(@as(i32, 117), out[0]);
}

test "Q56c dynamic depth selects d=2 for prose, d=3 for medium code, d=4 for JSON at B=4" {
    var rs: [4]ReqState = undefined;
    var ptrs: [4]*ReqState = undefined;
    for (&rs, 0..) |*r, i| {
        r.* = .{ .a = std.testing.allocator, .io = std.testing.io, .prompt_ids = &.{}, .max_tokens = 128, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(1) };
        ptrs[i] = r;
    }
    // Prose p=0.50 -> d=2 wins!
    for (&rs) |*r| {
        r.acc_hits_ema = 5.0;
        r.acc_trials_ema = 10.0;
    }
    try std.testing.expectEqual(@as(usize, 2), Scheduler.chooseDynamicDepth(&ptrs, 4, false));
    // Easy Python p=0.74 -> d=3 wins!
    for (&rs) |*r| {
        r.acc_hits_ema = 7.4;
        r.acc_trials_ema = 10.0;
    }
    try std.testing.expectEqual(@as(usize, 3), Scheduler.chooseDynamicDepth(&ptrs, 4, false));
    // JSON p=0.88 -> d=4 wins!
    for (&rs) |*r| {
        r.acc_hits_ema = 8.8;
        r.acc_trials_ema = 10.0;
    }
    try std.testing.expectEqual(@as(usize, 4), Scheduler.chooseDynamicDepth(&ptrs, 4, false));
    // C1 sampled prose p=0.45 -> d=2 wins over fixed d=4!
    rs[0].acc_hits_ema = 4.5;
    rs[0].acc_trials_ema = 10.0;
    try std.testing.expectEqual(@as(usize, 2), Scheduler.chooseDynamicDepth(ptrs[0..1], 4, true));
    // Q58: B=2 prose keeps d=3, B=2 JSON unlocks d=4!
    rs[0].acc_hits_ema = 5.0;
    rs[0].acc_trials_ema = 10.0;
    rs[1].acc_hits_ema = 5.0;
    rs[1].acc_trials_ema = 10.0;
    try std.testing.expectEqual(@as(usize, 3), Scheduler.chooseDynamicDepth(ptrs[0..2], 4, false));
    rs[0].acc_hits_ema = 8.8;
    rs[1].acc_hits_ema = 8.8;
    try std.testing.expectEqual(@as(usize, 4), Scheduler.chooseDynamicDepth(ptrs[0..2], 4, false));
}

test "Q60 final drain with no eligible slots checks both ranks and seals admissions only on success" {
    const t = std.testing;
    const transport = @import("tp_comm.zig");
    const Peer = struct {
        eng: *engine_mod.Engine,
        ack: bool = false,
        fn set(_: @import("cuda_api.zig").CUcontext) callconv(.c) c_int {
            return 0;
        }
        fn run(self: *@This()) void {
            const hdr = self.eng.comm.recvCtrlHeader() catch unreachable;
            if (hdr.op != @backingInt(transport.CtrlOp.drain)) unreachable;
            self.ack = self.eng.retired.drain(self.eng) catch unreachable;
        }
    };
    var fds: [2]c_int = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketpairFailed;
    defer _ = std.c.close(fds[0]);
    defer _ = std.c.close(fds[1]);
    var engines = try t.allocator.alloc(engine_mod.Engine, 2);
    defer t.allocator.free(engines);
    var slots = [_]prefix_mod.SlotPrefix{ .{ .snap_valid = true }, .{}, .{}, .{} };
    var dir = "/tmp".*;
    for (engines, 0..) |*eng, i| {
        eng.a = t.allocator;
        eng.tp = .{ .rank = @intCast(i), .size = 2 };
        eng.num_slots = 4;
        eng.comm = transport.TpComm.initSingle(t.allocator);
        eng.comm.tp = eng.tp;
        eng.comm.ctrl_fd = fds[i];
        eng.cuda.ctx = eng;
        eng.cuda.cuCtxSetCurrent = Peer.set;
        eng.prefix = .{ .slots = &slots };
        eng.retired = .{ .session_dir = &dir, .rank = @intCast(i) };
    }
    var sched = try Scheduler.init(t.allocator, t.io, &engines[0]);
    defer sched.deinit();
    var peer = Peer{ .eng = &engines[1] };
    engines[1].retired.failed_writes = 1;
    const first = try std.Thread.spawn(.{}, Peer.run, .{&peer});
    const result = sched.checkpointIdle();
    first.join();
    try t.expectError(error.CheckpointNotSaved, result);
    try t.expect(!peer.ack and !sched.maintenance);
    const second = try std.Thread.spawn(.{}, Peer.run, .{&peer});
    const seq = try sched.checkpointIdle();
    second.join();
    try t.expect(peer.ack and seq == 0);
    var req = ReqState{ .a = t.allocator, .io = t.io, .prompt_ids = &.{1}, .max_tokens = 10, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(42) };
    try t.expectError(error.Maintenance, sched.submit(&req));
    sched.resumeAdmissions();
    try sched.submit(&req);
    try t.expectError(error.SchedulerBusy, sched.checkpointIdle());
}
