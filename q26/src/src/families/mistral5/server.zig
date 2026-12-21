// Modified for Q6 on 2026-12-20.
// Modified for Q5 on 2026-12-20.
// Modified for Q4, 2026-12-20.
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! OpenAI-compatible HTTP/1.1 inference server for Mistral 5 on CUDA.
const std = @import("std");
const engine_mod = @import("cuda_engine.zig");
const sched_mod = @import("scheduler.zig");
const chat_mod = @import("chat.zig");
const tool_calls = @import("tool_calls.zig");
const tp_plan = @import("tp_plan.zig");
const tp_comm = @import("tp_comm.zig");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;

fn servedModelId(dim: u32) []const u8 {
    return if (dim >= 5120) "NemoChonk-Flash-422B-A24B-Preview" else "NemoChonk-Nano-95B-A7B-Preview";
}

fn servedModelIdFor(eng: anytype) []const u8 {
    const T = @TypeOf(eng);
    const Inner = if (@typeInfo(T) == .pointer) @typeInfo(T).pointer.child else T;
    if (@hasField(Inner, "cfg")) {
        return servedModelId(eng.cfg.dim);
    }
    return "NemoChonk-Flash-422B-A24B-Preview";
}

const model_alias = "dgx-spark";
const model_entry = "{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"mistral5\",\"context_length\":{d},\"max_model_len\":{d}}}";

fn responseModelId(canonical: []const u8, requested: ?std.json.Value) []const u8 {
    if (requested) |v| {
        if (v == .string and std.mem.eql(u8, v.string, model_alias)) return model_alias;
    }
    // Preserve the canonical response for clients that omit the ID or use legacy names.
    return canonical;
}

const c = std.c;
const posix = std.posix;

fn parseHostPort(spec: []const u8) !struct { host: []const u8, port: u16 } {
    if (std.mem.lastIndexOfScalar(u8, spec, ':')) |colon| {
        return .{
            .host = spec[0..colon],
            .port = try std.fmt.parseInt(u16, spec[colon + 1 ..], 10),
        };
    }
    return .{ .host = spec, .port = 29500 };
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();

    var pos_args: [5][]const u8 = undefined;
    var pos_cnt: usize = 0;
    var tp_size: u32 = 1;
    var tp_rank: u32 = 0;
    var peer_spec: []const u8 = "127.0.0.1:29500";
    var tp_choice: tp_comm.BackendChoice = .auto;
    var load_opts: engine_mod.LoadOptions = .{};

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--tp")) {
            tp_size = try std.fmt.parseInt(u32, args.next() orelse return error.MissingTpArg, 10);
        } else if (std.mem.eql(u8, arg, "--rank")) {
            tp_rank = try std.fmt.parseInt(u32, args.next() orelse return error.MissingRankArg, 10);
        } else if (std.mem.eql(u8, arg, "--peer")) {
            peer_spec = args.next() orelse return error.MissingPeerArg;
        } else if (std.mem.eql(u8, arg, "--tp-backend")) {
            const b = args.next() orelse return error.MissingBackendArg;
            if (std.mem.eql(u8, b, "nccl")) {
                tp_choice = .nccl;
            } else if (std.mem.eql(u8, b, "tcp")) {
                tp_choice = .tcp;
            } else if (std.mem.eql(u8, b, "auto")) {
                tp_choice = .auto;
            } else return error.BadTpBackend;
        } else if (std.mem.eql(u8, arg, "--no-mtp")) {
            load_opts.enable_mtp = false;
        } else if (std.mem.eql(u8, arg, "--allow-sliding-window")) {
            load_opts.allow_sliding_window = true;
        } else if (std.mem.eql(u8, arg, "--no-mem-check")) {
            load_opts.check_memory_budget = false;
        } else if (std.mem.eql(u8, arg, "--ram-budget-gib")) {
            const gib = try std.fmt.parseInt(u64, args.next() orelse return error.MissingRamBudgetArg, 10);
            load_opts.host_ram_bytes = gib * (@as(u64, 1) << 30);
        } else if (std.mem.eql(u8, arg, "--manifest")) {
            load_opts.manifest_path = args.next() orelse return error.MissingManifestArg;
        } else if (std.mem.eql(u8, arg, "--k3-masks")) {
            load_opts.k3_masks_path = args.next() orelse return error.MissingK3MasksArg;
        } else if (pos_cnt < pos_args.len) {
            pos_args[pos_cnt] = arg;
            pos_cnt += 1;
        }
    }

    if (pos_cnt == 0) return error.MissingModelDir;
    const model_dir = pos_args[0];
    const cubin_path = if (pos_cnt >= 2) pos_args[1] else "mistral5_ops.cubin";
    const port: u16 = if (pos_cnt >= 3) try std.fmt.parseInt(u16, pos_args[2], 10) else 30000;
    // Safe bring-up defaults: 2048 exact causal window and 1 slot (avoids 141 GiB OOM on DGX Spark).
    const max_seq: u32 = if (pos_cnt >= 4) try std.fmt.parseInt(u32, pos_args[3], 10) else 2048;
    const num_slots: u32 = if (pos_cnt >= 5) try std.fmt.parseInt(u32, pos_args[4], 10) else 1;

    const tp = tp_plan.TpConfig{ .rank = tp_rank, .size = tp_size };
    const hp = try parseHostPort(peer_spec);
    if (tp.isDistributed()) {
        std.debug.print("Initializing Mistral 5 TP={d} rank={d} (peer={s}:{d}, backend={s})...\n", .{
            tp.size, tp.rank, hp.host, hp.port, @tagName(tp_choice),
        });
    }
    const comm = if (tp.isDistributed())
        try tp_comm.TpComm.initPair(a, tp, hp.host, hp.port, tp_choice)
    else
        tp_comm.TpComm.initSingle(a);

    std.debug.print("Loading Mistral 5 CUDA engine (TP={d} rank={d} backend={s}, max_seq={d}, slots={d}, FP8 KV)...\n", .{
        tp.size, tp.rank, @tagName(comm.backend), max_seq, num_slots,
    });
    const t0 = std.Io.Clock.awake.now(io);
    var eng = try engine_mod.Engine.loadWithTpOpts(io, a, model_dir, cubin_path, max_seq, num_slots, tp, comm, load_opts);
    defer eng.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    const load_s = @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e9;
    const model_id = servedModelId(eng.cfg.dim);
    if (std.c.getenv("TF_M5_VALIDATE_STARTUP")) |v| {
        if (std.mem.eql(u8, std.mem.span(v), "1")) try @import("score25.zig").validate(&eng, a, io);
    }

    if (tp.isDistributed() and tp.rank > 0) {
        std.debug.print("{s} TP worker rank={d} ready in {d:.2}s — entering lockstep loop\n", .{ model_id, tp.rank, load_s });
        try eng.runTpWorkerLoop();
        return;
    }

    std.debug.print("Loading Tekken v15 tokenizer from {s}...\n", .{model_dir});
    var tk = try tekken.Tekken.load(io, a, model_dir);
    defer tk.deinit();
    std.debug.print("{s} ready in {d:.2}s on port {d} (TP={d}, max_seq={d}, slots={d}, mtp={any})\n", .{
        model_id, load_s, port, tp.size, max_seq, num_slots, eng.mtp_enabled,
    });

    const listen_fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (listen_fd < 0) return error.SocketFailed;
    defer _ = c.close(listen_fd);

    var yes: c_int = 1;
    _ = c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr: posix.sockaddr.in = std.mem.zeroes(posix.sockaddr.in);
    addr.family = posix.AF.INET;
    addr.addr = std.mem.nativeToBig(u32, 0x7f000001); // Public recipe binds HTTP to loopback.
    addr.port = std.mem.nativeToBig(u16, port);

    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) < 0) return error.BindFailed;
    if (c.listen(listen_fd, 64) < 0) return error.ListenFailed;

    var sched = try sched_mod.Scheduler.init(a, io, &eng);
    defer sched.deinit();
    sched.listen_fd = listen_fd;
    const sched_th = try std.Thread.spawn(.{}, sched_mod.Scheduler.runLoop, .{&sched});
    defer sched_th.join();

    var shared = SharedState{ .a = a, .io = io, .eng = &eng, .sched = &sched, .tk = &tk };

    defer shared.drain();
    var req_counter: u64 = 1;
    while (true) {
        const fd = c.accept(listen_fd, null, null);
        {
            sched.mu.lockUncancelable(io);
            defer sched.mu.unlock(io);
            if (sched.stop_flag) {
                if (fd >= 0) _ = c.close(fd);
                return error.TpSessionAborted;
            }
        }
        if (fd < 0) continue;
        shared.add(fd) catch {
            _ = c.close(fd);
            continue;
        };
        var nodelay: c_int = 1;
        _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, @ptrCast(&nodelay), @sizeOf(c_int));

        const id = req_counter;
        req_counter += 1;
        const th = std.Thread.spawn(.{}, workerEntry, .{ &shared, fd, id }) catch {
            shared.remove(fd);
            continue;
        };
        th.detach();
    }
}

const SharedState = struct {
    a: Allocator,
    io: std.Io,
    eng: *engine_mod.Engine,
    sched: *sched_mod.Scheduler,
    tk: *const tekken.Tekken,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    clients: std.ArrayList(c_int) = .empty,
    fn add(self: *SharedState, fd: c_int) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        try self.clients.append(self.a, fd);
    }
    fn remove(self: *SharedState, fd: c_int) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        _ = self.clients.swapRemove(std.mem.indexOfScalar(c_int, self.clients.items, fd).?);
        _ = c.close(fd);
        self.cond.signal(self.io);
    }
    fn drain(self: *SharedState) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.clients.items) |fd| _ = c.shutdown(fd, std.os.linux.SHUT.RDWR);
        while (self.clients.items.len != 0) self.cond.waitUncancelable(self.io, &self.mu);
        self.clients.deinit(self.a);
    }
};

fn workerEntry(shared: *SharedState, fd: c_int, req_id: u64) void {
    defer shared.remove(fd);
    var rng = std.Random.DefaultPrng.init(0x5eed1234abcd5678 ^ req_id);
    handleConn(shared, fd, &rng, req_id) catch |err| {
        std.debug.print("Request #{d} error: {s}\n", .{ req_id, @errorName(err) });
    };
}

fn writeAll(fd: c_int, data: []const u8) !void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = c.send(fd, data.ptr + sent, data.len - sent, std.os.linux.MSG.NOSIGNAL);
        if (n <= 0) return error.WriteFailed;
        sent += @intCast(n);
    }
}

fn readHttpRequest(a: Allocator, fd: c_int) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    var tmp: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var content_len: usize = 0;

    while (true) {
        const n = c.read(fd, &tmp, tmp.len);
        if (n <= 0) break;
        try buf.appendSlice(a, tmp[0..@intCast(n)]);
        if (header_end == null) {
            if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
                header_end = idx + 4;
                content_len = parseContentLength(buf.items[0..idx]);
            }
        }
        if (header_end) |he| {
            if (buf.items.len >= he + content_len) break;
        }
        if (buf.items.len > 16 * 1024 * 1024) return error.RequestTooLarge;
    }
    return buf.toOwnedSlice(a);
}

fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len > 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn sendJson(a: Allocator, fd: c_int, status: []const u8, body: []const u8) !void {
    const hdr = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body.len },
    );
    defer a.free(hdr);
    try writeAll(fd, hdr);
    try writeAll(fd, body);
}

fn sendText(a: Allocator, fd: c_int, status: []const u8, body: []const u8) !void {
    const hdr = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 {s}\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body.len },
    );
    defer a.free(hdr);
    try writeAll(fd, hdr);
    try writeAll(fd, body);
}

fn sendSseHeaders(fd: c_int) !void {
    try writeAll(
        fd,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    );
}

fn appendJsonEscaped(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => {
                var b: [6]u8 = undefined;
                const esc = try std.fmt.bufPrint(&b, "\\u{x:0>4}", .{ch});
                try out.appendSlice(a, esc);
            },
            else => try out.append(a, ch),
        }
    }
    try out.append(a, '"');
}

fn handleConn(
    shared: *SharedState,
    fd: c_int,
    rng: *std.Random.DefaultPrng,
    req_id: u64,
) !void {
    const a = shared.a;
    const raw = try readHttpRequest(a, fd);
    defer a.free(raw);
    if (raw.len == 0) return;

    const line_end = std.mem.indexOf(u8, raw, "\r\n") orelse return;
    const req_line = raw[0..line_end];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return;
    const path_raw = parts.next() orelse return;
    const path = if (std.mem.indexOfScalar(u8, path_raw, '?')) |q| path_raw[0..q] else path_raw;

    const body_start = (std.mem.indexOf(u8, raw, "\r\n\r\n") orelse raw.len) + 4;
    const body = if (body_start <= raw.len) raw[body_start..] else "";

    const model_id = servedModelIdFor(shared.eng);
    // No cumulative totals here, as upstream: a dashboard that finds them in /health skips the /metrics scrape.
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/healthz"))) {
        const st = shared.sched.snapshotStats();
        const pool_toks: u64 = @as(u64, shared.eng.num_slots) * shared.eng.max_seq;
        const free_toks: u64 = if (pool_toks > st.used_kv_tokens) pool_toks - st.used_kv_tokens else 0;
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"status\":\"ok\",\"model\":\"{s}\",\"model_ids\":[\"{s}\",\"{s}\"],\"max_batch_size\":{d},\"warming\":false,\"backend\":\"cuda\",\"device\":\"NVIDIA GB10\",\"context_length\":{d},\"max_model_len\":{d},\"lanes\":{d},\"requests_running\":{d},\"requests_waiting\":{d},\"streams\":{{\"decoding\":{d},\"prefilling\":{d},\"paused\":0}},\"pool_tokens\":{d},\"pool_free_tokens\":{d},\"live\":{{\"connections\":{d},\"waiting\":{d},\"decode_tokens_per_second\":{d:.1},\"prefill_tokens_per_second\":{d:.1}}}}}",
            .{ model_id, model_id, model_alias, shared.eng.num_slots, shared.eng.max_seq, shared.eng.max_seq, shared.eng.num_slots, st.running, st.waiting, st.decoding, st.prefilling, pool_toks, free_toks, st.running, st.waiting, st.live_decode_tps, st.live_prefill_tps },
        );
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/load")) {
        const st = shared.sched.snapshotStats();
        const pf_comp = st.prompt_tokens_total -| st.prefill_cache_tokens_total;
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"model\":\"{s}\",\"parked\":false,\"lanes\":{d},\"running\":{d},\"waiting\":{d},\"requests_started\":{d},\"tokens\":{{\"prefill_compute\":{d},\"prefill_cache\":{d},\"decode\":{d}}},\"busy_us\":{{\"prefill\":{d},\"decode\":{d}}}}}",
            .{ model_id, shared.eng.num_slots, st.running, st.waiting, st.requests_started, pf_comp, st.prefill_cache_tokens_total, st.completion_tokens_total, @as(u64, @intFromFloat(st.prefill_seconds_total * 1e6)), @as(u64, @intFromFloat(st.decode_seconds_total * 1e6)) },
        );
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/dump_hessians")) {
        const dump = shared.sched.dumpIdle() catch return sendJson(a, fd, "409 Conflict", "{\"error\":\"Hessian dump unavailable\"}");
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"ok\":true,\"files\":{d},\"tokens\":{d}}}",
            .{ dump.files, dump.tokens },
        );
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/metrics") or std.mem.eql(u8, path, "/v1/metrics"))) {
        const st = shared.sched.snapshotStats();
        const pool_toks: f64 = @floatFromInt(@as(u64, shared.eng.num_slots) * shared.eng.max_seq);
        const kv_ratio: f64 = if (pool_toks > 0.0) @as(f64, @floatFromInt(st.used_kv_tokens)) / pool_toks else 0.0;
        const pf_comp = st.prompt_tokens_total -| st.prefill_cache_tokens_total;
        const f = st.fin;
        const sec = struct {
            fn of(ns: u64) f64 {
                return @as(f64, @floatFromInt(ns)) / 1e9;
            }
        }.of;
        // Upstream TensorFold's series names and meanings: the token and time totals move when a request finishes,
        // scheduler_tokens_total as the work happens, and the two rates are the 2 s live figures /health reports.
        var clt_st = if (shared.eng.cublas) |clt| clt.stats else @import("cuda_cublas.zig").CublasStats{};
        if (shared.eng.branch.clt) |side| {
            clt_st.b1_hits +%= side.stats.b1_hits;
            clt_st.b1_plan_creates +%= side.stats.b1_plan_creates;
            clt_st.b1_plan_fails +%= side.stats.b1_plan_fails;
            clt_st.b1_cache_full +%= side.stats.b1_cache_full;
            clt_st.b1_exec_fails +%= side.stats.b1_exec_fails;
            clt_st.general_evictions +%= side.stats.general_evictions;
        }
        const base_txt = try std.fmt.allocPrint(
            a,
            "tensorfold:lanes {d}\ntensorfold:requests_running {d}\ntensorfold:requests_waiting {d}\ntensorfold:requests_started_total {d}\n" ++
                "tensorfold:generation_tokens_running {d}\ntensorfold:generation_tokens_total {d}\n" ++
                "tensorfold:prompt_tokens_total {d}\ntensorfold:prompt_tokens_cached_total {d}\n" ++
                "tensorfold:request_prefill_seconds_sum {d:.6}\ntensorfold:request_prefill_seconds_count {d}\n" ++
                "tensorfold:request_decode_seconds_sum {d:.6}\ntensorfold:request_decode_seconds_count {d}\n" ++
                "tensorfold:request_time_per_output_token_seconds_sum {d:.6}\ntensorfold:request_time_per_output_token_seconds_count {d}\n" ++
                "tensorfold:time_to_first_token_seconds_sum {d:.6}\ntensorfold:time_to_first_token_seconds_count {d}\n" ++
                "tensorfold:request_latency_seconds_sum {d:.6}\ntensorfold:request_latency_seconds_count {d}\n" ++
                "tensorfold:decode_rounds_total {d}\n" ++
                "tensorfold:scheduler_tokens_total{{mode=\"prefill_compute\"}} {d}\ntensorfold:scheduler_tokens_total{{mode=\"prefill_cache\"}} {d}\ntensorfold:scheduler_tokens_total{{mode=\"decode\"}} {d}\n" ++
                "tensorfold:prefill_busy_seconds_total {d:.6}\ntensorfold:decode_tokens_per_second {d:.1}\ntensorfold:prefill_tokens_per_second {d:.1}\n" ++
                "tensorfold:mtp_drafted_total {d}\ntensorfold:mtp_accepted_total {d}\n" ++
                "tensorfold:mtp_draft_confirm_wait_ns_total {d}\ntensorfold:mtp_adaptive_rounds_total {d}\n" ++
                "tensorfold:num_requests_running {d}\ntensorfold:num_requests_waiting {d}\ntensorfold:kv_cache_usage_ratio {d:.6}\n",
            .{
                shared.eng.num_slots,          st.running,                 st.waiting,               st.requests_started,
                st.generation_tokens_running,  f.generation_tokens,        f.prompt_tokens,          f.cached_tokens,
                sec(f.prefill_ns),             f.requests,                 sec(f.decode_ns),         f.requests,
                f.tpot_seconds,                f.requests,                 sec(f.ttft_ns),           f.requests,
                sec(f.latency_ns),             f.requests,                 st.decode_rounds_total,   pf_comp,
                st.prefill_cache_tokens_total, st.completion_tokens_total, st.prefill_seconds_total, st.live_decode_tps,
                st.live_prefill_tps,           st.drafted_total,           st.accepted_total,        st.draft_wait_ns,
                st.adaptive_rounds,            st.running,                 st.waiting,               kv_ratio,
            },
        );
        defer a.free(base_txt);
        const body_txt = try std.fmt.allocPrint(
            a,
            "{s}tensorfold:mtp_shared_rounds_total {d}\ntensorfold:mtp_speed_rounds_total {d}\ntensorfold:mtp_speed_limited_total {d}\ntensorfold:mtp_speed_default {d}\ntensorfold:m5_b1_hits_total {d}\ntensorfold:m5_b1_plan_creates_total {d}\ntensorfold:m5_b1_plan_fails_total {d}\ntensorfold:m5_b1_cache_full_total {d}\ntensorfold:m5_b1_exec_fails_total {d}\ntensorfold:m5_general_plan_evictions_total {d}\n",
            .{ base_txt, st.shared_mtp_rounds, st.speed_rounds, st.speed_limited, @as(u8, @intFromBool(speedDefault())), clt_st.b1_hits, clt_st.b1_plan_creates, clt_st.b1_plan_fails, clt_st.b1_cache_full, clt_st.b1_exec_fails, clt_st.general_evictions },
        );
        defer a.free(body_txt);
        return sendText(a, fd, "200 OK", body_txt);
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
        const ctx = shared.eng.max_seq;
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"object\":\"list\",\"data\":[" ++ model_entry ++ "," ++ model_entry ++ "]}}",
            .{ model_id, ctx, ctx, model_alias, ctx, ctx },
        );
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    const model_prefix = "/v1/models/";
    if (std.mem.eql(u8, method, "GET") and std.mem.startsWith(u8, path, model_prefix)) {
        const id = path[model_prefix.len..];
        if (!std.mem.eql(u8, id, model_id) and !std.mem.eql(u8, id, model_alias))
            return sendJson(a, fd, "404 Not Found", "{\"error\":\"model not found\"}");
        const resp = try std.fmt.allocPrint(a, model_entry, .{ id, shared.eng.max_seq, shared.eng.max_seq });
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/tokenize")) {
        return handleTokenize(a, fd, shared.tk, body);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/completions")) {
        return handleCompletions(shared, fd, rng, req_id, body, false);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) {
        return handleCompletions(shared, fd, rng, req_id, body, true);
    }
    return sendJson(a, fd, "404 Not Found", "{\"error\":\"not found\"}");
}

fn handleTokenize(a: Allocator, fd: c_int, tk: *const tekken.Tekken, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
    };
    defer parsed.deinit();
    const o = parsed.value.object;
    const prompt = if (o.get("prompt")) |v| (if (v == .string) v.string else "") else "";
    const add_spec = if (o.get("add_special_tokens")) |v| (if (v == .bool) v.bool else true) else true;
    const enc = try tk.encode(prompt, false);
    defer a.free(enc);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"tokens\":[");
    var first = true;
    if (add_spec) {
        try out.appendSlice(a, "1");
        first = false;
    }
    for (enc) |id| {
        if (!first) try out.append(a, ',');
        first = false;
        var b: [16]u8 = undefined;
        try out.appendSlice(a, try std.fmt.bufPrint(&b, "{d}", .{id}));
    }
    try out.appendSlice(a, "]}");
    return sendJson(a, fd, "200 OK", out.items);
}

fn getJsonF32(o: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    const v = o.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

fn getJsonU32(o: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = o.get(key) orelse return default;
    return if (v == .integer and v.integer > 0) @intCast(v.integer) else default;
}

fn getJsonBool(o: std.json.ObjectMap, key: []const u8, default: bool) bool {
    const v = o.get(key) orelse return default;
    return if (v == .bool) v.bool else default;
}

const SseSink = struct {
    fd: c_int,

    pub fn send(self: SseSink, frame: []const u8) !void {
        try writeAll(self.fd, frame);
    }
};

// Only rank 0 handles requests. Sample the deployment default once per request.
// An explicit JSON setting never changes the default or another request.
extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;
fn speedDefault() bool {
    const raw = std.mem.span(std.c.getenv("TF_M5_SPEED_POLICY") orelse return false);
    if (std.mem.eql(u8, raw, "auto")) return access("/build23/speed-policy.enabled", 0) == 0;
    return std.mem.eql(u8, raw, "1");
}

fn requestPolicy(value: ?std.json.Value, fallback: bool) !bool {
    const v = value orelse return fallback;
    return switch (v) {
        .null => fallback,
        .bool => v.bool,
        else => error.InvalidPolicy,
    };
}

test "per-request policy takes precedence and rejects ambiguous options" {
    try std.testing.expect(try requestPolicy(null, true));
    try std.testing.expect(!try requestPolicy(.null, false));
    try std.testing.expect(!try requestPolicy(.{ .bool = false }, true));
    try std.testing.expect(try requestPolicy(.{ .bool = true }, false));
    try std.testing.expectError(error.InvalidPolicy, requestPolicy(.{ .integer = 1 }, false));
}

fn requestRng(value: ?std.json.Value, fallback: std.Random.DefaultPrng) !std.Random.DefaultPrng {
    const v = value orelse return fallback;
    return switch (v) {
        .null => fallback,
        .integer => std.Random.DefaultPrng.init(@bitCast(v.integer)),
        else => error.InvalidSeed,
    };
}

test "request seeds override request id including zero and negative seed" {
    const PRNG = std.Random.DefaultPrng;
    var a = try requestRng(.{ .integer = 0 }, PRNG.init(2));
    var b = try requestRng(.{ .integer = 0 }, PRNG.init(8));
    var negative = try requestRng(.{ .integer = -1 }, PRNG.init(8));
    var d = try requestRng(null, PRNG.init(2));
    var e = try requestRng(.null, PRNG.init(2));
    try std.testing.expectEqual(a.next(), b.next());
    try std.testing.expect(a.next() != negative.next());
    try std.testing.expectEqual(d.next(), e.next());
    try std.testing.expectError(error.InvalidSeed, requestRng(.{ .float = 1.5 }, PRNG.init(0)));
}

// One writer per stream. Silence is measured from the last successful socket
// write, including while tool arguments accumulate without a client event.
const StreamClock = struct {
    period_ns: i96,
    next_ns: i96 = 0,
    pings: usize = 0,

    fn restart(self: *StreamClock, io: std.Io) void {
        if (self.period_ns != 0) self.next_ns = std.Io.Clock.awake.now(io).nanoseconds + self.period_ns;
    }

    fn next(self: *StreamClock, req: *sched_mod.ReqState, fd: c_int) !?u32 {
        if (self.period_ns == 0) return req.popToken();
        while (true) {
            if (std.Io.Clock.awake.now(req.io).nanoseconds >= self.next_ns) {
                try writeAll(fd, ": ping\n\n");
                self.pings += 1;
                self.restart(req.io);
            }
            return req.popUntil(self.next_ns) catch |err| switch (err) {
                error.Timeout => continue,
                error.Canceled => return err,
            };
        }
    }
};

fn pingInterval() i96 {
    const raw = std.c.getenv("TF_M5_SSE_PING_SECONDS") orelse return 15 * std.time.ns_per_s;
    const seconds = std.fmt.parseInt(u16, std.mem.span(raw), 10) catch return 15 * std.time.ns_per_s;
    return @as(i96, seconds) * std.time.ns_per_s;
}

test "SSE silence timer covers waiting, buffered tokens and closed peers" {
    const t = std.testing;
    var req = sched_mod.ReqState{ .a = t.allocator, .io = t.io, .prompt_ids = &.{}, .max_tokens = 8, .temperature = 0, .top_p = 1, .rng = std.Random.DefaultPrng.init(42) };
    defer req.tokens.deinit(t.allocator);
    const when = std.Io.Clock.awake.now(t.io).nanoseconds + std.time.ns_per_ms;
    try t.expectError(error.Timeout, req.popUntil(when));
    var fds: [2]std.c.fd_t = undefined;
    try t.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds) == 0);
    defer _ = std.c.close(fds[1]);
    var timer = StreamClock{ .period_ns = 15 * std.time.ns_per_s };
    try req.pushToken(17);
    try req.pushToken(18);
    try t.expectEqual(@as(?u32, 17), try timer.next(&req, fds[1]));
    var frame: [8]u8 = undefined;
    try t.expectEqual(@as(isize, 8), std.c.read(fds[0], &frame, frame.len));
    try t.expectEqualStrings(": ping\n\n", &frame);
    try t.expectEqual(@as(?u32, 18), try timer.next(&req, fds[1]));
    try t.expectEqual(@as(usize, 1), timer.pings);
    _ = std.c.close(fds[0]);
    timer.next_ns = 0;
    try t.expectError(error.WriteFailed, timer.next(&req, fds[1]));
    req.markDone("stop", false);
    timer.period_ns = 0;
    try t.expectEqual(@as(?u32, null), try timer.next(&req, fds[1]));
}

fn handleCompletions(
    shared: anytype,
    fd: c_int,
    rng: *std.Random.DefaultPrng,
    req_id: u64,
    body: []const u8,
    is_chat: bool,
) !void {
    const a = shared.a;
    const io = shared.io;
    const eng = shared.eng;
    const tk = shared.tk;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
    };
    defer parsed.deinit();
    if (parsed.value != .object) return sendJson(a, fd, "400 Bad Request", "{\"error\":\"expected object\"}");
    const o = parsed.value.object;

    const model_id = responseModelId(servedModelIdFor(eng), o.get("model"));
    const max_tokens = getJsonU32(o, "max_tokens", getJsonU32(o, "max_completion_tokens", 1024));
    const temperature = getJsonF32(o, "temperature", 0.0);
    const top_p = getJsonF32(o, "top_p", 0.95);
    const min_p = getJsonF32(o, "min_p", 0.0);
    const stream = getJsonBool(o, "stream", false);

    // Encode prompt / messages into Tekken v15 token IDs
    var request_arena = std.heap.ArenaAllocator.init(a);
    defer request_arena.deinit();
    const arena = request_arena.allocator();
    var tools = tool_calls.Parser{ .arena = arena, .options = .{}, .request = req_id };
    var in_ids: []u32 = undefined;
    if (is_chat) {
        const msgs = o.get("messages") orelse return sendJson(a, fd, "400 Bad Request", "{\"error\":\"missing messages\"}");
        if (msgs != .array) return sendJson(a, fd, "400 Bad Request", "{\"error\":\"messages must be array\"}");
        tools.options = chat_mod.Options.parse(arena, o) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.UnsupportedToolChoice => return sendJson(a, fd, "400 Bad Request", "{\"error\":\"supported tool_choice values are auto and none\"}"),
            else => return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid function tools\"}"),
        };
        if (std.c.getenv("TF_M5_LAB")) |value| {
            if (std.mem.eql(u8, std.mem.span(value), "1")) {
                if (o.get("lab_effort")) |v| {
                    if (v == .string) tools.options.lab_effort = v.string;
                }
            }
        }
        in_ids = chat_mod.formatMessages(a, tk, msgs.array.items, tools.options) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid chat messages or unmatched tool results\"}"),
        };
    } else {
        const prompt = if (o.get("prompt")) |v| (if (v == .string) v.string else "") else "";
        const raw_enc = try tk.encode(prompt, false);
        defer a.free(raw_enc);
        in_ids = try a.alloc(u32, raw_enc.len + 1);
        in_ids[0] = chat_mod.Special.bos;
        @memcpy(in_ids[1..], raw_enc);
    }
    defer a.free(in_ids);

    if (in_ids.len + 1 >= eng.max_seq) {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"prompt exceeds max_seq\"}");
    }
    const effective_max_tokens: u32 = @min(max_tokens, @as(u32, @intCast(eng.max_seq - in_ids.len)));

    // Submit to continuous batching scheduler (batched prefill + M=B decode).
    var prediction: sched_mod.Prediction = .{};
    var reference: []u32 = &.{};
    defer if (reference.len != 0) a.free(reference);
    if (o.get("prediction")) |pred| {
        if (pred != .null) {
            const content = sched_mod.predictionText(pred) catch
                return sendJson(a, fd, "400 Bad Request", "{\"error\":\"prediction requires type content and text up to 65536 bytes\"}");
            reference = try tk.encode(content, false);
            if (reference.len > 16384) return sendJson(a, fd, "400 Bad Request", "{\"error\":\"prediction exceeds 16384 tokens\"}");
            prediction = try sched_mod.Prediction.init(arena, reference);
        }
    }
    var req_state = sched_mod.ReqState{
        .prediction = prediction,
        .allow_sibling = true,
        .client_fd = fd,
        .http_id = req_id,
        .a = a,
        .io = io,
        .prompt_ids = in_ids,
        .max_tokens = effective_max_tokens,
        .temperature = temperature,
        .top_p = top_p,
        .min_p = min_p,
        .speed_policy = requestPolicy(o.get("tf_m5_speed_policy"), speedDefault()) catch return sendJson(a, fd, "400 Bad Request", "{\"error\":\"tf_m5_speed_policy must be boolean or null\"}"),
        .rng = requestRng(o.get("seed"), rng.*) catch return sendJson(a, fd, "400 Bad Request", "{\"error\":\"seed must be a signed 64-bit integer or null\"}"),
    };
    if (std.c.getenv("TF_M5_LAB")) |value| {
        if (std.mem.eql(u8, std.mem.span(value), "1")) {
            req_state.draft_limit = std.math.clamp(getJsonU32(o, "lab_draft", 7), 1, 7);
            req_state.shared_limit = @min(4, getJsonU32(o, "lab_shared", 3));
            if (o.get("lab_shared")) |limit| {
                if (limit == .integer and limit.integer == 0) req_state.shared_limit = 0;
            }
            const conf = getJsonF32(o, "lab_conf", -1);
            if (conf >= 0 and conf <= 1) req_state.conf_override = conf;
            req_state.wide_copy = getJsonBool(o, "lab_wide_copy", true);
            req_state.wide_prediction = getJsonBool(o, "lab_wide_prediction", true);
            req_state.allow_sibling = getJsonBool(o, "lab_fork", true);
            req_state.no_copy = getJsonBool(o, "lab_no_copy", false);
            req_state.trace = getJsonBool(o, "lab_trace", false);
        }
    }
    try shared.sched.submit(&req_state);
    defer {
        req_state.cancel();
        // Wait for scheduler to release req_state before stack unwind.
        while (true) {
            req_state.mu.lockUncancelable(io);
            const is_done = req_state.done;
            if (!is_done) req_state.cond.waitUncancelable(io, &req_state.mu);
            req_state.mu.unlock(io);
            if (is_done) break;
        }
        req_state.tokens.deinit(a);
    }

    if (stream) try sendSseHeaders(fd);
    var timer = StreamClock{ .period_ns = if (stream) pingInterval() else 0 };
    timer.restart(io);
    defer if (timer.pings != 0) {
        std.debug.print("[SSE] req={d} pings={d}\n", .{ req_id, timer.pings });
    };

    var gen_content: std.ArrayList(u8) = .empty;
    defer gen_content.deinit(a);
    var gen_reason: std.ArrayList(u8) = .empty;
    defer gen_reason.deinit(a);

    var comp_tokens: u32 = 0;
    while (try timer.next(&req_state, fd)) |tok| {
        comp_tokens += 1;
        if (is_chat and try tools.control(tok)) continue;
        const single = [_]u32{tok};
        const piece = try tk.decode(&single, true);
        defer a.free(piece);
        if (is_chat and try tools.consume(piece)) continue;
        const in_think = tools.reasoning();
        if (stream) {
            var chunk: std.ArrayList(u8) = .empty;
            defer chunk.deinit(a);
            if (is_chat) {
                const field = if (in_think) "reasoning_content" else "content";
                try chunk.appendSlice(a, "data: {\"id\":\"cmpl-");
                var idb: [24]u8 = undefined;
                try chunk.appendSlice(a, try std.fmt.bufPrint(&idb, "{d}", .{req_id}));
                try chunk.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                try chunk.appendSlice(a, model_id);
                try chunk.appendSlice(a, "\",\"choices\":[{\"index\":0,\"delta\":{\"");
                try chunk.appendSlice(a, field);
                try chunk.appendSlice(a, "\":");
                try appendJsonEscaped(a, &chunk, piece);
                try chunk.appendSlice(a, "},\"finish_reason\":null}]}\n\n");
            } else {
                try chunk.appendSlice(a, "data: {\"id\":\"cmpl-");
                var idb: [24]u8 = undefined;
                try chunk.appendSlice(a, try std.fmt.bufPrint(&idb, "{d}", .{req_id}));
                try chunk.appendSlice(a, "\",\"object\":\"text_completion\",\"model\":\"");
                try chunk.appendSlice(a, model_id);
                try chunk.appendSlice(a, "\",\"choices\":[{\"index\":0,\"text\":");
                try appendJsonEscaped(a, &chunk, piece);
                try chunk.appendSlice(a, ",\"finish_reason\":null}]}\n\n");
            }
            writeAll(fd, chunk.items) catch {
                req_state.cancel();
                return;
            };
            timer.restart(io);
        } else {
            if (in_think) {
                try gen_reason.appendSlice(a, piece);
            } else {
                try gen_content.appendSlice(a, piece);
            }
        }
    }
    const finish_reason = try tools.finish(req_state.finish_reason);
    const pref_s = @as(f64, @floatFromInt(req_state.prefill_ns)) / 1e9;
    const dec_s = @as(f64, @floatFromInt(@max(req_state.decode_end_ns - req_state.decode_start_ns, 1))) / 1e9;
    const tok_s = if (comp_tokens > 1) @as(f64, @floatFromInt(comp_tokens - 1)) / dec_s else 0.0;
    std.debug.print("Req #{d}: prompt={d} ({d:.3}s) gen={d} ({d:.2} tok/s) finish={s}\n", .{
        req_id,
        in_ids.len,
        pref_s,
        comp_tokens,
        tok_s,
        finish_reason,
    });

    if (stream) {
        try tool_calls.streamCalls(a, SseSink{ .fd = fd }, req_id, model_id, tools.calls.items);
        const obj_type = if (is_chat) "chat.completion.chunk" else "text_completion";
        const body_chunk = try std.fmt.allocPrint(
            a,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"{s}\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
            .{ req_id, obj_type, model_id, finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens, req_state.prefix_matched },
        );
        defer a.free(body_chunk);
        try writeAll(fd, body_chunk);
        return;
    }

    var resp: std.ArrayList(u8) = .empty;
    defer resp.deinit(a);
    if (is_chat) {
        const hdr = try std.fmt.allocPrint(
            a,
            "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":",
            .{ req_id, model_id },
        );
        defer a.free(hdr);
        try resp.appendSlice(a, hdr);
        if (tools.calls.items.len != 0 and gen_content.items.len == 0)
            try resp.appendSlice(a, "null")
        else
            try appendJsonEscaped(a, &resp, gen_content.items);
        try tool_calls.appendCalls(a, &resp, tools.calls.items);
        if (gen_reason.items.len > 0) {
            try resp.appendSlice(a, ",\"reasoning_content\":");
            try appendJsonEscaped(a, &resp, gen_reason.items);
        }
        const tail = try std.fmt.allocPrint(
            a,
            "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
            .{ finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens, req_state.prefix_matched },
        );
        defer a.free(tail);
        try resp.appendSlice(a, tail);
    } else {
        const hdr = try std.fmt.allocPrint(
            a,
            "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
            .{ req_id, model_id },
        );
        defer a.free(hdr);
        try resp.appendSlice(a, hdr);
        try appendJsonEscaped(a, &resp, gen_content.items);
        const tail = try std.fmt.allocPrint(
            a,
            ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}",
            .{ finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens, req_state.prefix_matched },
        );
        defer a.free(tail);
        try resp.appendSlice(a, tail);
    }
    return sendJson(a, fd, "200 OK", resp.items);
}

test "chat completion HTTP response with tools, both transports" {
    try @import("tool_calls_test.zig").checkHttp(handleCompletions);
}

test "alias, default and legacy model identifiers" {
    const name = servedModelId(5632);
    try std.testing.expectEqualStrings(model_alias, responseModelId(name, .{ .string = "dgx-spark" }));
    try std.testing.expectEqualStrings(name, responseModelId(name, null));
    try std.testing.expectEqualStrings(name, responseModelId(name, .{ .string = "mistral-5-flash" }));
    try std.testing.expectEqualStrings(name, responseModelId(name, .{ .string = name }));
}
