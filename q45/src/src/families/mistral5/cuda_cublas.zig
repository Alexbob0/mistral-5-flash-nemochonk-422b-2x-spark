//! Minimal cuBLASLt runtime loader for Mistral 5 FP8 & BF16 Tensor Core prefill GEMMs.
const std = @import("std");
const cuda_api = @import("cuda_api.zig");
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUstream = cuda_api.CUstream;

const Status = c_int;
const Handle = ?*opaque {};
const MatmulDesc = ?*opaque {};
const Layout = ?*opaque {};
const Preference = ?*opaque {};

const Algo = extern struct { data: [8]u64 };
const Heuristic = extern struct {
    algo: Algo,
    workspace_size: usize,
    state: Status,
    waves_count: f32,
    reserved: [4]c_int,
};

const R_32F: c_int = 0;
const R_16BF: c_int = 14;
const R_8F_E4M3: c_int = 28;
const COMPUTE_32F: c_int = 68;
const OP_N: c_int = 0;
const OP_T: c_int = 1;

const DESC_TRANSA: c_int = 3;
const DESC_TRANSB: c_int = 4;
const DESC_A_SCALE_POINTER: c_int = 17;
const DESC_B_SCALE_POINTER: c_int = 18;
const DESC_A_SCALE_MODE: c_int = 31;
const DESC_B_SCALE_MODE: c_int = 32;
const SCALE_OUTER_VEC_32F: c_int = 3;
const PREF_MAX_WORKSPACE_BYTES: c_int = 1;

const WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
pub const DEQUANT_BYTES: usize = 144 * 1024 * 1024;
const MAX_GENERAL_PLANS: usize = 512;
// 11 small buckets plus 40 multiples of 256, budget 40 shape keys per bucket.
const MAX_B1_PLANS: usize = 2048;

pub const CublasStats = struct {
    b1_hits: u64 = 0,
    b1_plan_creates: u64 = 0,
    b1_plan_fails: u64 = 0,
    b1_cache_full: u64 = 0,
    b1_exec_fails: u64 = 0,
    general_hits: u64 = 0,
    general_plan_creates: u64 = 0,
    general_plan_fails: u64 = 0,
    general_evictions: u64 = 0,
};

const PlanKey = struct {
    m_pad: u32,
    n: u32,
    k: u32,
    ldd: u32,
    kind: u8, // 1=fp8_scalar_f32, 2=bf16_bf16, 3=bf16_f32
};

const CachedPlan = struct {
    key: PlanKey,
    ok: bool,
    desc: MatmulDesc = null,
    a_lay: Layout = null,
    b_lay: Layout = null,
    c_lay: Layout = null,
    algo: Algo = undefined,
    ws_need: usize = 0,
};

pub const CublasLt = struct {
    lib: std.DynLib,
    handle: Handle = null,
    pref: Preference = null,
    workspace: CUdeviceptr = 0,
    fp8_x: CUdeviceptr = 0,
    fp8_x_scale: CUdeviceptr = 0,
    exl3_dequant_w: CUdeviceptr = 0,
    f32_out: CUdeviceptr = 0,
    d_one: CUdeviceptr = 0,
    d_amax: CUdeviceptr = 0,
    general_plans: [MAX_GENERAL_PLANS]CachedPlan = undefined,
    num_general_plans: usize = 0,
    general_evict_idx: usize = 0,
    b1_plans: [MAX_B1_PLANS]CachedPlan = undefined,
    num_b1_plans: usize = 0,
    fp8_x_dirty_by_b1: bool = false,
    fp8_x_unrot_mode: u8 = 0,
    fp8_x_prequant_ptr: CUdeviceptr = 0,
    fp8_x_prequant_m_pad: i32 = 0,
    fp8_x_prequant_k: i32 = 0,
    fp8_x_amax_ptr: CUdeviceptr = 0,
    fp8_x_amax_elems: i64 = 0,
    autotune: bool = false,
    stats: CublasStats = .{},
    loaded: bool = false,

    cublasLtCreate: *const fn (*Handle) callconv(.c) Status,
    cublasLtDestroy: *const fn (Handle) callconv(.c) Status,
    cublasLtMatmulDescCreate: *const fn (*MatmulDesc, c_int, c_int) callconv(.c) Status,
    cublasLtMatmulDescDestroy: *const fn (MatmulDesc) callconv(.c) Status,
    cublasLtMatmulDescSetAttribute: *const fn (MatmulDesc, c_int, ?*const anyopaque, usize) callconv(.c) Status,
    cublasLtMatrixLayoutCreate: *const fn (*Layout, c_int, u64, u64, i64) callconv(.c) Status,
    cublasLtMatrixLayoutDestroy: *const fn (Layout) callconv(.c) Status,
    cublasLtMatmulPreferenceCreate: *const fn (*Preference) callconv(.c) Status,
    cublasLtMatmulPreferenceDestroy: *const fn (Preference) callconv(.c) Status,
    cublasLtMatmulPreferenceSetAttribute: *const fn (Preference, c_int, ?*const anyopaque, usize) callconv(.c) Status,
    cublasLtMatmulAlgoGetHeuristic: *const fn (
        Handle,
        MatmulDesc,
        Layout,
        Layout,
        Layout,
        Layout,
        Preference,
        c_int,
        [*]Heuristic,
        *c_int,
    ) callconv(.c) Status,
    cublasLtMatmul: *const fn (
        Handle,
        MatmulDesc,
        ?*const anyopaque,
        CUdeviceptr,
        Layout,
        CUdeviceptr,
        Layout,
        ?*const anyopaque,
        CUdeviceptr,
        Layout,
        CUdeviceptr,
        Layout,
        ?*const Algo,
        CUdeviceptr,
        usize,
        CUstream,
    ) callconv(.c) Status,

    pub fn tryInit(cuda: *const cuda_api.Cuda, max_chunk: usize, max_cols: usize) ?CublasLt {
        const names = [_][]const u8{
            "libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "libcublasLt.so.12",
            "libcublasLt.so",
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

        var self = CublasLt{
            .lib = lib,
            .cublasLtCreate = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtCreate), "cublasLtCreate") orelse return failClose(&lib),
            .cublasLtDestroy = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtDestroy), "cublasLtDestroy") orelse return failClose(&lib),
            .cublasLtMatmulDescCreate = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulDescCreate), "cublasLtMatmulDescCreate") orelse return failClose(&lib),
            .cublasLtMatmulDescDestroy = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulDescDestroy), "cublasLtMatmulDescDestroy") orelse return failClose(&lib),
            .cublasLtMatmulDescSetAttribute = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulDescSetAttribute), "cublasLtMatmulDescSetAttribute") orelse return failClose(&lib),
            .cublasLtMatrixLayoutCreate = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatrixLayoutCreate), "cublasLtMatrixLayoutCreate") orelse return failClose(&lib),
            .cublasLtMatrixLayoutDestroy = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatrixLayoutDestroy), "cublasLtMatrixLayoutDestroy") orelse return failClose(&lib),
            .cublasLtMatmulPreferenceCreate = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulPreferenceCreate), "cublasLtMatmulPreferenceCreate") orelse return failClose(&lib),
            .cublasLtMatmulPreferenceDestroy = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulPreferenceDestroy), "cublasLtMatmulPreferenceDestroy") orelse return failClose(&lib),
            .cublasLtMatmulPreferenceSetAttribute = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulPreferenceSetAttribute), "cublasLtMatmulPreferenceSetAttribute") orelse return failClose(&lib),
            .cublasLtMatmulAlgoGetHeuristic = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmulAlgoGetHeuristic), "cublasLtMatmulAlgoGetHeuristic") orelse return failClose(&lib),
            .cublasLtMatmul = lib.lookup(@TypeOf(@as(CublasLt, undefined).cublasLtMatmul), "cublasLtMatmul") orelse return failClose(&lib),
        };

        if (self.cublasLtCreate(&self.handle) != 0) return failClose(&self.lib);
        if (self.cublasLtMatmulPreferenceCreate(&self.pref) != 0) {
            _ = self.cublasLtDestroy(self.handle);
            return failClose(&self.lib);
        }
        const ws_lim: u64 = WORKSPACE_BYTES;
        _ = self.cublasLtMatmulPreferenceSetAttribute(self.pref, PREF_MAX_WORKSPACE_BYTES, &ws_lim, @sizeOf(u64));

        self.workspace = cuda.alloc(WORKSPACE_BYTES) catch return failInit(&self, cuda);
        self.fp8_x = cuda.alloc(max_chunk * max_cols) catch return failInit(&self, cuda);
        self.fp8_x_scale = cuda.alloc(max_chunk * 4) catch return failInit(&self, cuda);
        self.d_one = cuda.alloc(4) catch return failInit(&self, cuda);
        self.d_amax = cuda.alloc(4) catch return failInit(&self, cuda);
        const one: f32 = 1.0;
        cuda.htod(self.d_one, std.mem.asBytes(&one)) catch return failInit(&self, cuda);
        self.loaded = true;
        return self;
    }

    fn failClose(lib: *std.DynLib) ?CublasLt {
        lib.close();
        return null;
    }

    fn failInit(self: *CublasLt, cuda: *const cuda_api.Cuda) ?CublasLt {
        self.deinit(cuda);
        return null;
    }

    fn destroyPlanHandles(self: *const CublasLt, p: CachedPlan) void {
        if (p.c_lay != null) _ = self.cublasLtMatrixLayoutDestroy(p.c_lay);
        if (p.b_lay != null) _ = self.cublasLtMatrixLayoutDestroy(p.b_lay);
        if (p.a_lay != null) _ = self.cublasLtMatrixLayoutDestroy(p.a_lay);
        if (p.desc != null) _ = self.cublasLtMatmulDescDestroy(p.desc);
    }

    pub fn deinit(self: *CublasLt, cuda: *const cuda_api.Cuda) void {
        if (!self.loaded and self.handle == null) return;
        for (self.general_plans[0..self.num_general_plans]) |p| self.destroyPlanHandles(p);
        for (self.b1_plans[0..self.num_b1_plans]) |p| self.destroyPlanHandles(p);
        if (self.pref != null) _ = self.cublasLtMatmulPreferenceDestroy(self.pref);
        if (self.handle != null) _ = self.cublasLtDestroy(self.handle);
        cuda.free(self.d_amax);
        cuda.free(self.d_one);
        cuda.free(self.f32_out);
        cuda.free(self.exl3_dequant_w);
        cuda.free(self.fp8_x_scale);
        cuda.free(self.fp8_x);
        cuda.free(self.workspace);
        self.lib.close();
        self.loaded = false;
        self.handle = null;
    }

    pub fn ensureDequantBuf(self: *CublasLt, cuda: *const cuda_api.Cuda) bool {
        if (self.exl3_dequant_w != 0) return true;
        self.exl3_dequant_w = cuda.alloc(DEQUANT_BYTES) catch return false;
        return true;
    }

    fn buildPlan(
        self: *CublasLt,
        key: PlanKey,
        cuda: ?*const cuda_api.Cuda,
        w_fp8: CUdeviceptr,
        y_bf16: CUdeviceptr,
        a_scale: CUdeviceptr,
        b_scale: CUdeviceptr,
        stream: CUstream,
    ) ?CachedPlan {
        var plan = CachedPlan{ .key = key, .ok = false };
        const in_dt: c_int = if (key.kind <= 1) R_8F_E4M3 else R_16BF;
        const out_dt: c_int = if (key.kind == 1 or key.kind == 2) R_16BF else R_32F;

        if (self.cublasLtMatmulDescCreate(&plan.desc, COMPUTE_32F, R_32F) != 0) {
            self.destroyPlanHandles(plan);
            return null;
        }
        const ta: c_int = OP_T;
        const tb: c_int = OP_N;
        _ = self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_TRANSA, &ta, @sizeOf(c_int));
        _ = self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_TRANSB, &tb, @sizeOf(c_int));
        if (key.kind == 0) {
            const sm: c_int = SCALE_OUTER_VEC_32F;
            if (self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_A_SCALE_MODE, &sm, @sizeOf(c_int)) != 0 or
                self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_B_SCALE_MODE, &sm, @sizeOf(c_int)) != 0)
            {
                self.destroyPlanHandles(plan);
                return null;
            }
        } else if (key.kind == 1) {
            var p1 = if (a_scale != 0) a_scale else self.d_one;
            var p2 = if (b_scale != 0) b_scale else self.d_one;
            _ = self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_A_SCALE_POINTER, &p1, @sizeOf(CUdeviceptr));
            _ = self.cublasLtMatmulDescSetAttribute(plan.desc, DESC_B_SCALE_POINTER, &p2, @sizeOf(CUdeviceptr));
        }

        // Col-major: A = W[n, k] stored (k x n) OP_T -> (n x k); B = X[m, k] stored (k x m) OP_N; D = Y[m, n] (n x m) with stride ldd.
        if (self.cublasLtMatrixLayoutCreate(&plan.a_lay, in_dt, key.k, key.n, @intCast(key.k)) != 0 or
            self.cublasLtMatrixLayoutCreate(&plan.b_lay, in_dt, key.k, key.m_pad, @intCast(key.k)) != 0 or
            self.cublasLtMatrixLayoutCreate(&plan.c_lay, out_dt, key.n, key.m_pad, @intCast(key.ldd)) != 0)
        {
            self.destroyPlanHandles(plan);
            return null;
        }

        const want_tune = self.autotune and cuda != null and key.kind == 1 and key.m_pad >= 4096 and w_fp8 != 0 and y_bf16 != 0;
        var h: [8]Heuristic = undefined;
        var cnt: c_int = 0;
        const req_n: c_int = if (want_tune) 8 else 1;
        const st = self.cublasLtMatmulAlgoGetHeuristic(
            self.handle,
            plan.desc,
            plan.a_lay,
            plan.b_lay,
            plan.c_lay,
            plan.c_lay,
            self.pref,
            req_n,
            &h,
            &cnt,
        );
        if (st != 0 or cnt < 1) {
            self.destroyPlanHandles(plan);
            return null;
        }
        var best_idx: ?usize = null;
        const n_cand: usize = @intCast(cnt);
        for (0..n_cand) |i| {
            if (h[i].state == 0 and h[i].workspace_size <= WORKSPACE_BYTES) {
                best_idx = i;
                break;
            }
        }
        if (best_idx == null) {
            self.destroyPlanHandles(plan);
            return null;
        }
        if (want_tune and n_cand > 1) {
            const c = cuda.?;
            var ev_s: cuda_api.CUevent = null;
            var ev_e: cuda_api.CUevent = null;
            if (c.cuEventCreate(&ev_s, 0) == 0 and c.cuEventCreate(&ev_e, 0) == 0) {
                defer _ = c.cuEventDestroy_v2(ev_s);
                defer _ = c.cuEventDestroy_v2(ev_e);
                const one: f32 = 1.0;
                const zero: f32 = 0.0;
                var best_ms: f32 = 1e30;
                for (0..n_cand) |i| {
                    if (h[i].state != 0 or h[i].workspace_size > WORKSPACE_BYTES) continue;
                    // 1 warmup + 3 timed runs
                    if (self.cublasLtMatmul(self.handle, plan.desc, &one, w_fp8, plan.a_lay, self.fp8_x, plan.b_lay, &zero, y_bf16, plan.c_lay, y_bf16, plan.c_lay, &h[i].algo, self.workspace, WORKSPACE_BYTES, stream) != 0) continue;
                    _ = c.cuEventRecord(ev_s, stream);
                    var ok_run = true;
                    for (0..3) |_| {
                        if (self.cublasLtMatmul(self.handle, plan.desc, &one, w_fp8, plan.a_lay, self.fp8_x, plan.b_lay, &zero, y_bf16, plan.c_lay, y_bf16, plan.c_lay, &h[i].algo, self.workspace, WORKSPACE_BYTES, stream) != 0) {
                            ok_run = false;
                            break;
                        }
                    }
                    if (!ok_run) continue;
                    _ = c.cuEventRecord(ev_e, stream);
                    c.syncStream(stream) catch continue;
                    var ms: f32 = 1e30;
                    if (c.cuEventElapsedTime(&ms, ev_s, ev_e) == 0 and ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                    }
                }
            } else {
                if (ev_s != null) _ = c.cuEventDestroy_v2(ev_s);
                if (ev_e != null) _ = c.cuEventDestroy_v2(ev_e);
            }
        }
        const bi = best_idx.?;
        plan.algo = h[bi].algo;
        plan.ws_need = h[bi].workspace_size;
        plan.ok = true;
        return plan;
    }

    fn getOrCreateGeneralPlan(self: *CublasLt, key: PlanKey) ?*CachedPlan {
        for (self.general_plans[0..self.num_general_plans]) |*p| {
            if (p.key.m_pad == key.m_pad and p.key.n == key.n and p.key.k == key.k and p.key.ldd == key.ldd and p.key.kind == key.kind) {
                return if (p.ok) p else null;
            }
        }
        const plan = self.buildPlan(key, null, 0, 0, 0, 0, null) orelse {
            self.stats.general_plan_fails += 1;
            return null;
        };
        self.stats.general_plan_creates += 1;
        if (self.num_general_plans < MAX_GENERAL_PLANS) {
            self.general_plans[self.num_general_plans] = plan;
            self.num_general_plans += 1;
            return &self.general_plans[self.num_general_plans - 1];
        }
        // Bounded FIFO ring eviction keeps general plans live across arbitrary prompt lengths.
        const slot = self.general_evict_idx;
        self.destroyPlanHandles(self.general_plans[slot]);
        self.general_plans[slot] = plan;
        self.general_evict_idx = (slot + 1) % MAX_GENERAL_PLANS;
        self.stats.general_evictions += 1;
        return &self.general_plans[slot];
    }

    fn getOrCreateB1Plan(
        self: *CublasLt,
        key: PlanKey,
        cuda: ?*const cuda_api.Cuda,
        w_fp8: CUdeviceptr,
        y_bf16: CUdeviceptr,
        a_scale: CUdeviceptr,
        b_scale: CUdeviceptr,
        stream: CUstream,
    ) ?*CachedPlan {
        for (self.b1_plans[0..self.num_b1_plans]) |*p| {
            if (p.key.m_pad == key.m_pad and p.key.n == key.n and p.key.k == key.k and p.key.ldd == key.ldd and p.key.kind == key.kind) {
                return if (p.ok) p else null;
            }
        }
        if (self.num_b1_plans >= MAX_B1_PLANS) {
            self.stats.b1_cache_full += 1;
            return null;
        }
        const plan = self.buildPlan(key, cuda, w_fp8, y_bf16, a_scale, b_scale, stream) orelse {
            self.stats.b1_plan_fails += 1;
            return null;
        };
        self.stats.b1_plan_creates += 1;
        self.b1_plans[self.num_b1_plans] = plan;
        self.num_b1_plans += 1;
        return &self.b1_plans[self.num_b1_plans - 1];
    }

    /// Runs FP8 Tensor Core GEMM (X_fp8 already quantized in self.fp8_x with scales in self.fp8_x_scale).
    /// Returns 1 if FP8 wrote unscaled BF16 directly into y_bf16, 0 on fallback.
    pub fn runFp8(
        self: *CublasLt,
        w_fp8: CUdeviceptr,
        w_scale: CUdeviceptr,
        y_bf16: CUdeviceptr,
        m_pad: u32,
        n: u32,
        k: u32,
        stream: CUstream,
    ) u8 {
        _ = w_scale;
        if (!self.loaded or (n & 15) != 0 or (k & 15) != 0) return 0;
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        if (self.getOrCreateGeneralPlan(.{ .m_pad = m_pad, .n = n, .k = k, .ldd = n, .kind = 1 })) |p| {
            if (self.cublasLtMatmul(
                self.handle,
                p.desc,
                &one,
                w_fp8,
                p.a_lay,
                self.fp8_x,
                p.b_lay,
                &zero,
                y_bf16,
                p.c_lay,
                y_bf16,
                p.c_lay,
                &p.algo,
                self.workspace,
                WORKSPACE_BYTES,
                stream,
            ) == 0) {
                self.stats.general_hits += 1;
                return 1;
            }
        }
        return 0;
    }

    /// Dedicated B1 strided FP8 GEMM using isolated `b1_plans` cache.
    pub fn runFp8Strided(
        self: *CublasLt,
        w_fp8: CUdeviceptr,
        y_bf16: CUdeviceptr,
        m_pad: u32,
        n: u32,
        k: u32,
        ldd: u32,
        stream: CUstream,
    ) u8 {
        return self.runFp8StridedScaled(w_fp8, y_bf16, self.d_one, self.d_one, m_pad, n, k, ldd, stream);
    }

    pub fn runFp8StridedScaled(
        self: *CublasLt,
        w_fp8: CUdeviceptr,
        y_bf16: CUdeviceptr,
        a_scale: CUdeviceptr,
        b_scale: CUdeviceptr,
        m_pad: u32,
        n: u32,
        k: u32,
        ldd: u32,
        stream: CUstream,
    ) u8 {
        return self.runFp8StridedScaledTuned(w_fp8, y_bf16, a_scale, b_scale, m_pad, n, k, ldd, null, stream);
    }

    pub fn runFp8StridedScaledTuned(
        self: *CublasLt,
        w_fp8: CUdeviceptr,
        y_bf16: CUdeviceptr,
        a_scale: CUdeviceptr,
        b_scale: CUdeviceptr,
        m_pad: u32,
        n: u32,
        k: u32,
        ldd: u32,
        cuda: ?*const cuda_api.Cuda,
        stream: CUstream,
    ) u8 {
        if (!self.loaded or (n & 15) != 0 or (k & 15) != 0 or ldd < n) return 0;
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        const p = self.getOrCreateB1Plan(.{ .m_pad = m_pad, .n = n, .k = k, .ldd = ldd, .kind = 1 }, cuda, w_fp8, y_bf16, a_scale, b_scale, stream) orelse return 0;
        var pa = a_scale;
        var pb = b_scale;
        _ = self.cublasLtMatmulDescSetAttribute(p.desc, DESC_A_SCALE_POINTER, &pa, @sizeOf(CUdeviceptr));
        _ = self.cublasLtMatmulDescSetAttribute(p.desc, DESC_B_SCALE_POINTER, &pb, @sizeOf(CUdeviceptr));
        if (self.cublasLtMatmul(
            self.handle,
            p.desc,
            &one,
            w_fp8,
            p.a_lay,
            self.fp8_x,
            p.b_lay,
            &zero,
            y_bf16,
            p.c_lay,
            y_bf16,
            p.c_lay,
            &p.algo,
            self.workspace,
            WORKSPACE_BYTES,
            stream,
        ) == 0) {
            self.stats.b1_hits += 1;
            return 1;
        }
        self.stats.b1_exec_fails += 1;
        return 0;
    }

    /// Runs BF16 Tensor Core GEMM (Y = X @ W^T) writing BF16 or FP32 using general cache. Returns true on success.
    pub fn runBf16(
        self: *CublasLt,
        w_bf16: CUdeviceptr,
        x_bf16: CUdeviceptr,
        y_out: CUdeviceptr,
        m_pad: u32,
        n: u32,
        k: u32,
        out_f32: bool,
        stream: CUstream,
    ) bool {
        if (!self.loaded or (n & 7) != 0 or (k & 7) != 0) return false;
        const kind: u8 = if (out_f32) 3 else 2;
        const p = self.getOrCreateGeneralPlan(.{ .m_pad = m_pad, .n = n, .k = k, .ldd = n, .kind = kind }) orelse return false;
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        if (self.cublasLtMatmul(
            self.handle,
            p.desc,
            &one,
            w_bf16,
            p.a_lay,
            x_bf16,
            p.b_lay,
            &zero,
            y_out,
            p.c_lay,
            y_out,
            p.c_lay,
            &p.algo,
            self.workspace,
            WORKSPACE_BYTES,
            stream,
        ) == 0) {
            self.stats.general_hits += 1;
            return true;
        }
        return false;
    }

    /// Dedicated B1 strided BF16 GEMM using isolated `b1_plans` cache.
    pub fn runBf16Strided(
        self: *CublasLt,
        w_bf16: CUdeviceptr,
        x_bf16: CUdeviceptr,
        y_out: CUdeviceptr,
        m_pad: u32,
        n: u32,
        k: u32,
        ldd: u32,
        out_f32: bool,
        stream: CUstream,
    ) bool {
        if (!self.loaded or (n & 7) != 0 or (k & 7) != 0 or ldd < n) return false;
        const kind: u8 = if (out_f32) 3 else 2;
        const p = self.getOrCreateB1Plan(.{ .m_pad = m_pad, .n = n, .k = k, .ldd = ldd, .kind = kind }, null, 0, 0, 0, 0, null) orelse return false;
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        if (self.cublasLtMatmul(
            self.handle,
            p.desc,
            &one,
            w_bf16,
            p.a_lay,
            x_bf16,
            p.b_lay,
            &zero,
            y_out,
            p.c_lay,
            y_out,
            p.c_lay,
            &p.algo,
            self.workspace,
            WORKSPACE_BYTES,
            stream,
        ) == 0) {
            self.stats.b1_hits += 1;
            return true;
        }
        self.stats.b1_exec_fails += 1;
        return false;
    }

    /// Exact-B strided BF16 GEMM using the FIFO-evicting general plan cache (for tiled MXFP8 prefill dequant).
    pub fn runBf16StridedGeneral(
        self: *CublasLt,
        w_bf16: CUdeviceptr,
        x_bf16: CUdeviceptr,
        y_out: CUdeviceptr,
        m_exact: u32,
        n: u32,
        k: u32,
        ldd: u32,
        out_f32: bool,
        stream: CUstream,
    ) bool {
        if (!self.loaded or (n & 7) != 0 or (k & 7) != 0 or ldd < n) return false;
        const kind: u8 = if (out_f32) 3 else 2;
        const p = self.getOrCreateGeneralPlan(.{ .m_pad = m_exact, .n = n, .k = k, .ldd = ldd, .kind = kind }) orelse return false;
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        if (self.cublasLtMatmul(
            self.handle,
            p.desc,
            &one,
            w_bf16,
            p.a_lay,
            x_bf16,
            p.b_lay,
            &zero,
            y_out,
            p.c_lay,
            y_out,
            p.c_lay,
            &p.algo,
            self.workspace,
            WORKSPACE_BYTES,
            stream,
        ) == 0) {
            self.stats.general_hits += 1;
            return true;
        }
        return false;
    }
};

test "cuBLASLt B1 cache is isolated from exact-B general traffic and general cache evicts cleanly" {
    const Mock = struct {
        var fail_general: bool = false;
        var destroyed_descs: usize = 0;
        var destroyed_layouts: usize = 0;

        fn create(_: *Handle) callconv(.c) Status {
            return 0;
        }
        fn destroy(_: Handle) callconv(.c) Status {
            return 0;
        }
        fn descCreate(out: *MatmulDesc, _: c_int, _: c_int) callconv(.c) Status {
            out.* = @ptrFromInt(0x1000);
            return 0;
        }
        fn descDestroy(_: MatmulDesc) callconv(.c) Status {
            destroyed_descs += 1;
            return 0;
        }
        fn descSet(_: MatmulDesc, _: c_int, _: ?*const anyopaque, _: usize) callconv(.c) Status {
            return 0;
        }
        fn layCreate(out: *Layout, _: c_int, _: u64, _: u64, _: i64) callconv(.c) Status {
            out.* = @ptrFromInt(0x2000);
            return 0;
        }
        fn layDestroy(_: Layout) callconv(.c) Status {
            destroyed_layouts += 1;
            return 0;
        }
        fn prefCreate(_: *Preference) callconv(.c) Status {
            return 0;
        }
        fn prefDestroy(_: Preference) callconv(.c) Status {
            return 0;
        }
        fn prefSet(_: Preference, _: c_int, _: ?*const anyopaque, _: usize) callconv(.c) Status {
            return 0;
        }
        fn heuristic(_: Handle, _: MatmulDesc, _: Layout, _: Layout, _: Layout, _: Layout, _: Preference, _: c_int, out: [*]Heuristic, cnt: *c_int) callconv(.c) Status {
            if (fail_general) {
                cnt.* = 0;
                return 1;
            }
            out[0] = .{ .algo = .{ .data = @splat(0) }, .workspace_size = 1024, .state = 0, .waves_count = 1.0, .reserved = @splat(0) };
            cnt.* = 1;
            return 0;
        }
        fn matmul(_: Handle, _: MatmulDesc, _: ?*const anyopaque, _: CUdeviceptr, _: Layout, _: CUdeviceptr, _: Layout, _: ?*const anyopaque, _: CUdeviceptr, _: Layout, _: CUdeviceptr, _: Layout, _: ?*const Algo, _: CUdeviceptr, _: usize, _: CUstream) callconv(.c) Status {
            return 0;
        }
    };

    Mock.fail_general = false;
    Mock.destroyed_descs = 0;
    Mock.destroyed_layouts = 0;

    var clt = CublasLt{
        .lib = undefined,
        .loaded = true,
        .cublasLtCreate = Mock.create,
        .cublasLtDestroy = Mock.destroy,
        .cublasLtMatmulDescCreate = Mock.descCreate,
        .cublasLtMatmulDescDestroy = Mock.descDestroy,
        .cublasLtMatmulDescSetAttribute = Mock.descSet,
        .cublasLtMatrixLayoutCreate = Mock.layCreate,
        .cublasLtMatrixLayoutDestroy = Mock.layDestroy,
        .cublasLtMatmulPreferenceCreate = Mock.prefCreate,
        .cublasLtMatmulPreferenceDestroy = Mock.prefDestroy,
        .cublasLtMatmulPreferenceSetAttribute = Mock.prefSet,
        .cublasLtMatmulAlgoGetHeuristic = Mock.heuristic,
        .cublasLtMatmul = Mock.matmul,
    };

    // Reproduce counter-audit scenario: B=16..300 for DSA wk (N=128) and router gate (N=512) -> 570 distinct general plans > 512!
    for (16..301) |b| {
        try std.testing.expect(clt.runBf16(1, 2, 3, @intCast(b), 128, 5632, false, null));
        try std.testing.expect(clt.runBf16(1, 2, 3, @intCast(b), 512, 5632, true, null));
    }
    try std.testing.expectEqual(@as(usize, MAX_GENERAL_PLANS), clt.num_general_plans);
    try std.testing.expectEqual(@as(u64, 570 - MAX_GENERAL_PLANS), clt.stats.general_evictions);
    try std.testing.expectEqual(@as(usize, 570 - MAX_GENERAL_PLANS), Mock.destroyed_descs);
    try std.testing.expectEqual(@as(usize, 3 * (570 - MAX_GENERAL_PLANS)), Mock.destroyed_layouts);

    // B1 plans MUST remain completely unaffected and succeed for both FP8 and BF16!
    try std.testing.expectEqual(@as(usize, 0), clt.num_b1_plans);
    try std.testing.expectEqual(@as(u8, 1), clt.runFp8Strided(1, 3, 4096, 2560, 5632, 2560, null));
    try std.testing.expect(clt.runBf16Strided(1, 2, 3, 4096, 2560, 5632, 2560, false, null));
    try std.testing.expectEqual(@as(usize, 2), clt.num_b1_plans);
    try std.testing.expectEqual(@as(u64, 2), clt.stats.b1_hits);
    try std.testing.expectEqual(@as(u64, 0), clt.stats.b1_cache_full);

    // Failed plan creations MUST NOT consume B1 cache slots!
    Mock.fail_general = true;
    for (0..100) |i| {
        try std.testing.expectEqual(@as(u8, 0), clt.runFp8Strided(1, 3, 128, @intCast(128 + i * 16), 5632, 5632, null));
    }
    try std.testing.expectEqual(@as(usize, 2), clt.num_b1_plans);
    try std.testing.expectEqual(@as(u64, 100), clt.stats.b1_plan_fails);
    Mock.fail_general = false;
    try std.testing.expectEqual(@as(u8, 1), clt.runFp8Strided(1, 3, 4096, 5632, 5632, 5632, null));
    try std.testing.expectEqual(@as(usize, 3), clt.num_b1_plans);
}
