//! Continuous batching GPU scheduler for Mistral 5 (batched prefill + M=B decode).
const std = @import("std");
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
    finish_reason: []const u8 = "length",
    submit_ns: i64 = 0,
    prefill_ns: i64 = 0,
    decode_start_ns: i64 = 0,
    decode_end_ns: i64 = 0,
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
            if (std.c.poll(&fds, 1, 0) > 0 and fds[0].revents & (rdhup | poll.ERR | poll.HUP | poll.NVAL) != 0)
                self.cancelled = true;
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
        self.finish_reason = reason;
        self.failed = failed;
        self.done = true;
        self.cond.signal(self.io);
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
    requests_started: u64 = 0,
    prefilling_count: usize = 0,
    prefill_cursor: usize = 0,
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
        const sampled_topp = if (std.c.getenv("TF_M5_SAMPLED_TOPP_SPEC")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const sampled_b2 = if (std.c.getenv("TF_M5_SAMPLED_B2")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const mtp_b2_depth = try parseMtpB2Depth(if (std.c.getenv("TF_M5_MTP_B2_DEPTH")) |v| std.mem.span(v) else null);
        const slice_active = try parsePrefillSliceActive(if (std.c.getenv("TF_M5_PREFILL_SLICE_ACTIVE")) |v| std.mem.span(v) else null);
        return .{ .a = a, .io = io, .eng = eng, .active = active, .ngram_enabled = enabled, .sampled_topp_spec = sampled_topp, .sampled_b2_spec = sampled_b2, .mtp_b2_depth = mtp_b2_depth, .prefill_slice_active = slice_active };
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
        if (self.prefill_slice_active != 0 and self.hasDecodingSlot()) {
            return prefix_mod.pieceEndGrid(len, start, self.prefill_slice_active, self.eng.prefill_chunk);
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
        _ = self.eng.cuda.cuCtxSetCurrent(self.eng.cuda.ctx);
        while (true) {
            // 1. Admit pending requests into free slots and run batched prefill.
            while (self.nextPrefill()) |req| {
                const t0 = std.Io.Clock.awake.now(self.io);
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

            if (B == 2 and self.eng.mtp_enabled and self.eng.mtp.w.loaded and
                b2GreedySpecEligible(reqs[0..2], pos_arr[0..2], self.mtp_b2_depth, self.eng.max_seq))
            {
                const used = self.speculateB2Greedy(reqs[0..2], slots[0..2], tids[0..2], pos_arr[0..2]) catch |err| {
                    if (self.fatal(err)) return;
                    for (0..2) |i| {
                        self.releaseSlot(reqs[i].slot);
                        reqs[i].markDone("error", true);
                    }
                    continue;
                };
                if (used) continue;
            }

            if (B == 2 and self.eng.mtp_enabled and self.eng.mtp.w.loaded and self.sampled_b2_spec and
                b2SampledSpecEligible(reqs[0..2], pos_arr[0..2], self.sampled_topp_spec, self.eng.max_seq))
            {
                const used = self.speculateB2Sampled(reqs[0..2], slots[0..2], tids[0..2], pos_arr[0..2]) catch |err| {
                    if (self.fatal(err)) return;
                    for (0..2) |i| {
                        self.releaseSlot(reqs[i].slot);
                        reqs[i].markDone("error", true);
                    }
                    continue;
                };
                if (used) continue;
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
            self.decode_ns_total += @intCast(@max(tp_e.nanoseconds - tp_s.nanoseconds, 1));
            self.decode_rounds_total += 1;
            for (0..B) |i| self.deliverLocked(reqs[i], out_toks[i..][0..1], false, tp_e.nanoseconds);
        }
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

    fn speculate(self: *Scheduler, r: *ReqState, slot: i32, tid: i32, pos: i32) !bool {
        const budget = r.outputBudget(self.eng.max_seq);
        if (pos < 1 or budget < 2) return false;
        const greedy = r.temperature <= 0;
        if (!greedy and !self.sampledSpecEligible(r.temperature, r.top_p, budget)) return false;
        const cap = @min(engine_mod.NGRAM_MAX_DRAFT, budget - 1);
        var draft: [engine_mod.NGRAM_MAX_DRAFT]i32 = undefined;
        var n: usize = 0;
        if (greedy and self.ngram_enabled and cap >= 2) {
            n = r.prediction.draft(r.tokens.items, &draft);
            if (n < 2) n = findSuffixNgramDraft(r.prompt_ids, r.tokens.items, &draft);
            n = @min(n, cap);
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
            try self.eng.forwardMtpAdaptive(slot, tid, pos, limit, &out, &count, &drafted);
        } else if (greedy) {
            var rows: [engine_mod.MAX_VERIFY_SEQS][engine_mod.VERIFY_K]u32 = undefined;
            var counts: [engine_mod.MAX_VERIFY_SEQS]usize = undefined;
            try self.eng.forwardMtpBatch(&.{slot}, &.{tid}, &.{pos}, &rows, &counts);
            count = counts[0];
            drafted = engine_mod.MTP_DEPTH;
            @memcpy(out[0..count], rows[0][0..count]);
        } else {
            drafted = engine_mod.MTP_DEPTH;
            try self.eng.forwardMtpSampled(slot, tid, pos, r.temperature, r.top_p, r.min_p, &r.rng, out[0..engine_mod.VERIFY_K], &count);
        }
        const end = std.Io.Clock.awake.now(self.io);
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.decode_ns_total += @intCast(@max(end.nanoseconds - start.nanoseconds, 1));
        self.decode_rounds_total += 1;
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
            if (r.generated >= r.max_tokens or r.pos >= self.eng.max_seq) break;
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
        const req = while (self.pending.items.len != 0) {
            const pending = self.pending.orderedRemove(0);
            if (!pending.isCancelled(true)) break pending;
            pending.markDone("cancelled", false);
        } else return null;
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
        self.eng.prefix.slots[match.slot].last_used = self.requests_started;
        self.active[match.slot] = req;
        return req;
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

    fn draft(self: *Prediction, gen: []const u32, out: *[engine_mod.NGRAM_MAX_DRAFT]i32) usize {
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
