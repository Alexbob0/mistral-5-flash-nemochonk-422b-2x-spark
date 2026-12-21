// Q45. A disk load lands in a replaceable bank. No active KV changes until
// both ranks have validated the entire snapshot and agreed on its checkpoints.
const std = @import("std");
const pref = @import("cuda_prefix.zig");
const comm = @import("tp_comm.zig");
const Addr = @import("cuda_api.zig").CUdeviceptr;
const Allocator = std.mem.Allocator;

const c = std.c;
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*c.FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *c.FILE) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *c.FILE) usize;
extern "c" fn fclose(stream: *c.FILE) c_int;
extern "c" fn fseeko(stream: *c.FILE, offset: i64, whence: c_int) c_int;
extern "c" fn ftello(stream: *c.FILE) i64;
extern "c" fn fflush(stream: *c.FILE) c_int;
extern "c" fn fileno(stream: *c.FILE) c_int;
extern "c" fn fdatasync(fd: c_int) c_int;
extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn mkdir(path: [*:0]const u8, mode: u32) c_int;
extern "c" fn opendir(name: [*:0]const u8) ?*anyopaque;
extern "c" fn closedir(dirp: *anyopaque) c_int;

// Linux aarch64/x86_64 dirent layout (d_ino u64, d_off i64, d_reclen u16, d_type u8, d_name [256]u8)
const Dirent = extern struct {
    d_ino: u64,
    d_off: i64,
    d_reclen: u16,
    d_type: u8,
    d_name: [256]u8,
};
extern "c" fn readdir(dirp: *anyopaque) ?*Dirent;

pub const limit: usize = 147456;
pub const minimum: usize = 16384;
pub const banks: usize = 4; // Q44: doubled from 2 -> 4 (8 simultaneous hot projects in GPU RAM!)
const points: usize = 3;
pub const max_delta: usize = 2048;
const disk_magic: [8]u8 = "M5SESS02".*;
const disk_version: u32 = 2;
const model_id: u64 = 0xffaf1b577373754a;
const Digest = std.hash.Wyhash;
const io_chunk_bytes: usize = 4 * 1024 * 1024;

pub const DiskHeader = extern struct {
    magic: [8]u8 = disk_magic,
    version: u32 = disk_version,
    rank: u32 = 0,
    kv_rows: u32 = 0,
    width: u32 = 0,
    state_bytes: u64 = 0,
    n_tokens: u64 = 0,
    marks: [points]u64 = @splat(0),
    tag0: u64 = 0,
    file_bytes: u64 = 0,
    epoch: u64 = 0,
    model: u64 = model_id,
    checksum: u64 = 0,
};

pub const Layout = struct {
    kv_rows: usize,
    hd: usize,
    idx: usize,
    state: usize,
    pub fn width(self: Layout) usize {
        return self.hd * 2 + self.idx + 12;
    }
    pub fn keyBytes(self: Layout) usize {
        return self.kv_rows * self.width() * limit;
    }
    pub fn stride(self: Layout) usize {
        return self.keyBytes() + points * self.state;
    }
    pub fn scratch(self: Layout) usize {
        return @max((points - 1) * self.state, limit * @max(self.hd, self.idx, 4));
    }
    pub fn total(self: Layout) usize {
        return self.stride() * banks + self.scratch();
    }
    pub fn diskFileBytes(self: Layout, n_tokens: usize, n_marks: usize) u64 {
        return @sizeOf(DiskHeader) +
            @as(u64, n_tokens) * 4 +
            @as(u64, self.kv_rows) * @as(u64, self.width()) * @as(u64, n_tokens) +
            @as(u64, n_marks) * @as(u64, self.state);
    }
};

pub const Entry = struct {
    tokens: std.ArrayList(u32) = .empty,
    marks: [points]usize = @splat(0),
    epoch: u64 = 0,
    fn match(self: *const Entry, prompt: []const u32, exact: bool) usize {
        if (self.tokens.items.len == 0) return 0;
        var common: usize = 0;
        while (common < @min(prompt.len, self.tokens.items.len) and prompt[common] == self.tokens.items[common]) : (common += 1) {}
        var best: usize = 0;
        for (self.marks) |v| if (v > best and v <= common and (v < prompt.len or exact)) {
            best = v;
        };
        return best;
    }
};

pub const DiskEntry = struct {
    tokens: std.ArrayList(u32) = .empty,
    marks: [points]usize = @splat(0),
    tag0: u64 = 0,
    file_bytes: u64 = 0,
    epoch: u64 = 0,
    fn match(self: *const DiskEntry, prompt: []const u32, exact: bool) usize {
        if (self.tokens.items.len == 0) return 0;
        var common: usize = 0;
        while (common < @min(prompt.len, self.tokens.items.len) and prompt[common] == self.tokens.items[common]) : (common += 1) {}
        var best: usize = 0;
        for (self.marks) |v| if (v > best and v <= common and (v < prompt.len or exact)) {
            best = v;
        };
        return best;
    }
};

fn bestMarks(sp: *const pref.SlotPrefix) [points]usize {
    const len = sp.snap_tokens.items.len;
    if (!sp.snap_valid or len < minimum or len > limit) return @splat(0);
    var out = [_]usize{ len, 0, 0 };
    for (sp.points) |cp| {
        const v = cp.pos;
        if (v == 0 or v >= len or v == out[1]) continue;
        if (v > out[1]) {
            out[2] = out[1];
            out[1] = v;
        } else if (v > out[2]) out[2] = v;
    }
    return out;
}

fn countMarks(marks: [points]usize) usize {
    var n: usize = 0;
    for (marks) |m| if (m != 0) {
        n += 1;
    };
    return n;
}

fn bufPrintZ(buf: *[512]u8, comptime fmt: []const u8, args: anytype) ![*:0]const u8 {
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0].ptr;
}

fn formatPath(buf: *[512]u8, dir: []const u8, tag0: u64, tmp: bool) ![*:0]const u8 {
    return if (tmp)
        try bufPrintZ(buf, "{s}/{x:0>16}.m5s.tmp", .{ dir, tag0 })
    else
        try bufPrintZ(buf, "{s}/{x:0>16}.m5s", .{ dir, tag0 });
}

fn readExact(f: *c.FILE, dst: []u8) bool {
    if (dst.len == 0) return true;
    return fread(dst.ptr, 1, dst.len, f) == dst.len;
}

fn writeExact(f: *c.FILE, src: []const u8) bool {
    if (src.len == 0) return true;
    return fwrite(src.ptr, 1, src.len, f) == src.len;
}

pub const Cache = struct {
    entries: [banks]Entry = @splat(.{}),
    disk_entries: std.ArrayList(DiskEntry) = .empty,
    disk_bytes_used: u64 = 0,
    disk_max_bytes: u64 = 16 * 1024 * 1024 * 1024,
    session_dir: ?[]u8 = null,
    rank: u32 = 0,
    generation: u64 = 0,
    // At 2,500 tokens/s, a 200 ms restore costs about 500 recomputed tokens.
    disk_penalty: usize = 512,
    device: Addr = 0,
    layout: Layout = .{
        .kv_rows = 0,
        .hd = 0,
        .idx = 0,
        .state = 0,
    },

    fn kvSlotBase(eng: anytype, slot: usize) usize {
        if (@hasField(@TypeOf(eng.*), "kv_pool")) return eng.kv_pool.slotBase(slot);
        return slot * eng.max_seq;
    }
    fn kvSlotCap(eng: anytype, slot: usize) usize {
        if (@hasField(@TypeOf(eng.*), "kv_pool")) return eng.kv_pool.slotCap(slot);
        return eng.max_seq;
    }

    pub fn init(eng: anytype) !Cache {
        const shared_ok = if (@hasField(@TypeOf(eng.*), "kv_pool")) eng.kv_pool.enabled else false;
        if (!eng.mtp_enabled or !eng.mtp_dsa_indexer_enabled or eng.kv_shard or
            eng.num_slots != 4 or (eng.max_seq != 262144 and !shared_ok) or !eng.dsa_indexer_enabled or
            eng.cfg.head_dim != 256 or eng.cfg.dsa.head_dim != 128) return error.BadIdleCacheConfig;
        const l = Layout{
            .kv_rows = eng.mqa_pools.len + 1,
            .hd = eng.cfg.head_dim,
            .idx = eng.cfg.dsa.head_dim,
            .state = eng.prefix.n_gdp * eng.prefix.layerBytes() + eng.prefix.dim_bytes,
        };
        var self = Cache{
            .layout = l,
            .device = try eng.trackAlloc(l.total()),
            .rank = eng.tp.rank,
        };
        if (std.c.getenv("TF_M5_SESSION_MAX_GIB")) |raw| {
            const s = std.mem.span(raw);
            if (std.fmt.parseInt(u64, s, 10)) |gib| {
                const clamped: u64 = @min(@max(gib, 1), 64);
                self.disk_max_bytes = clamped * 1024 * 1024 * 1024;
            } else |_| {}
        }
        if (std.c.getenv("TF_M5_DISK_PENALTY_TOKENS")) |raw|
            self.disk_penalty = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 512;
        if (std.c.getenv("TF_M5_SESSION_DIR")) |raw| {
            const dir = std.mem.span(raw);
            if (dir.len > 0 and dir.len < 440) {
                self.session_dir = try eng.a.dupe(u8, dir);
                var zbuf: [512]u8 = undefined;
                if (bufPrintZ(&zbuf, "{s}", .{dir})) |zdir| {
                    _ = mkdir(zdir, 0o700);
                } else |_| {}
                self.scanDisk(eng.a);
                self.enforceDiskCap(eng.a);
            }
        }
        std.debug.print("[Idle] banks={d} tokens={d} reserved={d} bytes nvme_dir={s} nvme_loaded={d} ({d} MiB / {d} GiB)\n", .{
            banks,
            limit,
            l.total(),
            self.session_dir orelse "off",
            self.disk_entries.items.len,
            self.disk_bytes_used >> 20,
            self.disk_max_bytes >> 30,
        });
        return self;
    }

    pub fn deinit(self: *Cache, a: Allocator) void {
        for (&self.entries) |*e| e.tokens.deinit(a);
        for (self.disk_entries.items) |*de| de.tokens.deinit(a);
        self.disk_entries.deinit(a);
        if (self.session_dir) |d| a.free(d);
    }

    fn validHeader(self: *const Cache, hdr: *const DiskHeader, f: *c.FILE) bool {
        if (!std.mem.eql(u8, &hdr.magic, &disk_magic) or hdr.version != disk_version or
            hdr.model != model_id or hdr.rank != self.rank or hdr.kv_rows != self.layout.kv_rows or
            hdr.width != self.layout.width() or hdr.state_bytes != self.layout.state or
            hdr.n_tokens < minimum or hdr.n_tokens > limit or hdr.marks[0] != hdr.n_tokens or
            hdr.epoch >= (1 << 63)) return false;
        for (1..points) |j| {
            if (hdr.marks[j] != 0 and hdr.marks[j] >= hdr.marks[j - 1]) return false;
        }
        const bytes = self.layout.diskFileBytes(hdr.n_tokens, countMarks(hdr.marks));
        return hdr.file_bytes == bytes and fseeko(f, 0, 2) == 0 and ftello(f) == bytes and
            fseeko(f, @sizeOf(DiskHeader), 0) == 0;
    }

    pub fn scanDisk(self: *Cache, a: Allocator) void {
        const dir = self.session_dir orelse return;
        var zdir_buf: [512]u8 = undefined;
        const zdir = bufPrintZ(&zdir_buf, "{s}", .{dir}) catch return;
        const dp = opendir(zdir) orelse return;
        defer _ = closedir(dp);
        while (readdir(dp)) |ent| {
            const name = std.mem.sliceTo(&ent.d_name, 0);
            if (!std.mem.endsWith(u8, name, ".m5s")) continue;
            var pbuf: [512]u8 = undefined;
            const path = bufPrintZ(&pbuf, "{s}/{s}", .{ dir, name }) catch continue;
            const f = fopen(path, "rb") orelse continue;
            defer _ = fclose(f);
            var hdr: DiskHeader = undefined;
            if (!readExact(f, std.mem.asBytes(&hdr))) continue;
            if (!self.validHeader(&hdr, f)) continue;
            var canonical: [512]u8 = undefined;
            const expected = formatPath(&canonical, dir, hdr.tag0, false) catch continue;
            if (!std.mem.eql(u8, std.mem.span(path), std.mem.span(expected))) continue;
            const n_tok: usize = hdr.n_tokens;
            const marks = hdr.marks;
            var toks: std.ArrayList(u32) = .empty;
            toks.resize(a, n_tok) catch {
                toks.deinit(a);
                continue;
            };
            if (!readExact(f, std.mem.sliceAsBytes(toks.items))) {
                toks.deinit(a);
                continue;
            }
            if (pref.prefixTag(toks.items, n_tok) != hdr.tag0) {
                toks.deinit(a);
                continue;
            }
            if (self.findDiskByTag(hdr.tag0) != null) {
                toks.deinit(a);
                continue;
            }
            self.disk_entries.append(a, .{
                .tokens = toks,
                .marks = marks,
                .tag0 = hdr.tag0,
                .file_bytes = hdr.file_bytes,
                .epoch = hdr.epoch,
            }) catch {
                toks.deinit(a);
                continue;
            };
            self.disk_bytes_used += hdr.file_bytes;
            if (hdr.epoch > self.generation) self.generation = hdr.epoch;
        }
    }

    fn findDiskByTag(self: *const Cache, tag0: u64) ?usize {
        for (self.disk_entries.items, 0..) |*de, i| {
            if (de.tag0 == tag0) return i;
        }
        return null;
    }

    fn enforceDiskCap(self: *Cache, a: Allocator) void {
        const dir = self.session_dir orelse return;
        while (self.disk_bytes_used > self.disk_max_bytes and self.disk_entries.items.len > 0) {
            var oldest: usize = 0;
            for (self.disk_entries.items, 0..) |*de, i| {
                if (de.epoch < self.disk_entries.items[oldest].epoch) oldest = i;
            }
            var rem = self.disk_entries.orderedRemove(oldest);
            var pbuf: [512]u8 = undefined;
            if (formatPath(&pbuf, dir, rem.tag0, false)) |path| {
                _ = unlink(path);
            } else |_| {}
            if (self.disk_bytes_used >= rem.file_bytes) {
                self.disk_bytes_used -= rem.file_bytes;
            } else {
                self.disk_bytes_used = 0;
            }
            rem.tokens.deinit(a);
        }
    }

    fn saveBankToDisk(self: *Cache, eng: anytype, bank_idx: usize) void {
        const dir = self.session_dir orelse return;
        const e = &self.entries[bank_idx];
        const n_tok = e.tokens.items.len;
        if (n_tok < minimum or n_tok > limit) return;
        const tag0 = pref.prefixTag(e.tokens.items, n_tok);
        if (self.findDiskByTag(tag0)) |di| {
            self.disk_entries.items[di].epoch = e.epoch;
            return;
        }
        const n_marks = countMarks(e.marks);
        const l = self.layout;
        const fbytes = l.diskFileBytes(n_tok, n_marks);
        if (fbytes > self.disk_max_bytes) return;

        var tmp_buf: [512]u8 = undefined;
        var fin_buf: [512]u8 = undefined;
        const tmp_path = formatPath(&tmp_buf, dir, tag0, true) catch return;
        const fin_path = formatPath(&fin_buf, dir, tag0, false) catch return;

        const host = eng.a.alloc(u8, io_chunk_bytes) catch return;
        defer eng.a.free(host);

        // Ensure bank GPU copies have landed before DtoH
        if (@hasDecl(@TypeOf(eng.cuda), "syncStream")) {
            eng.cuda.syncStream(eng.stream) catch return;
        }

        const f = fopen(tmp_path, "wb") orelse return;
        var ok = true;
        var hdr = DiskHeader{
            .rank = self.rank,
            .kv_rows = @intCast(l.kv_rows),
            .width = @intCast(l.width()),
            .state_bytes = l.state,
            .n_tokens = n_tok,
            .tag0 = tag0,
            .file_bytes = fbytes,
            .epoch = e.epoch,
        };
        for (0..points) |j| hdr.marks[j] = e.marks[j];
        var digest = Digest.init(0);
        digest.update(std.mem.asBytes(&hdr));
        digest.update(std.mem.sliceAsBytes(e.tokens.items));
        if (ok) ok = writeExact(f, std.mem.asBytes(&hdr));
        if (ok) ok = writeExact(f, std.mem.sliceAsBytes(e.tokens.items));

        const bank_base = self.device + bank_idx * l.stride();
        const pool_stride = l.width() * limit;
        const widths = [_]usize{ l.hd, 4, l.hd, 4, l.idx, 4 };
        for (0..l.kv_rows) |pi| {
            if (!ok) break;
            var src = bank_base + pi * pool_stride;
            for (widths) |w| {
                if (!ok) break;
                const bytes = n_tok * w;
                var off: usize = 0;
                while (off < bytes and ok) {
                    const chunk = @min(bytes - off, host.len);
                    eng.cuda.dtoh(host[0..chunk], src + off) catch {
                        ok = false;
                        break;
                    };
                    digest.update(host[0..chunk]);
                    ok = writeExact(f, host[0..chunk]);
                    off += chunk;
                }
                src += w * limit;
            }
        }

        const state_base = bank_base + l.keyBytes();
        for (0..points) |j| {
            if (!ok) break;
            if (e.marks[j] == 0) continue;
            const src = state_base + j * l.state;
            var off: usize = 0;
            while (off < l.state and ok) {
                const chunk = @min(l.state - off, host.len);
                eng.cuda.dtoh(host[0..chunk], src + off) catch {
                    ok = false;
                    break;
                };
                digest.update(host[0..chunk]);
                ok = writeExact(f, host[0..chunk]);
                off += chunk;
            }
        }

        hdr.checksum = digest.final();
        if (ok) ok = fseeko(f, 0, 0) == 0 and writeExact(f, std.mem.asBytes(&hdr)) and
            fflush(f) == 0 and fdatasync(fileno(f)) == 0;
        const close_rc = fclose(f);
        if (!ok or close_rc != 0) {
            _ = unlink(tmp_path);
            return;
        }
        if (rename(tmp_path, fin_path) != 0) {
            _ = unlink(tmp_path);
            return;
        }

        var toks: std.ArrayList(u32) = .empty;
        toks.appendSlice(eng.a, e.tokens.items) catch {
            toks.deinit(eng.a);
            _ = unlink(fin_path);
            return;
        };
        self.disk_entries.append(eng.a, .{
            .tokens = toks,
            .marks = e.marks,
            .tag0 = tag0,
            .file_bytes = fbytes,
            .epoch = e.epoch,
        }) catch {
            toks.deinit(eng.a);
            _ = unlink(fin_path);
            return;
        };
        self.disk_bytes_used += fbytes;
        self.enforceDiskCap(eng.a);
        std.debug.print("[NVMe r={d}] saved tag={x:0>16} tokens={d} size={d}MiB total={d}MiB\n", .{
            self.rank, tag0, n_tok, fbytes >> 20, self.disk_bytes_used >> 20,
        });
    }

    pub fn choose(self: *const Cache, sp: *const pref.SlotPrefix, slot: usize, prompt: []const u32, matched: usize, exact: bool) ?comm.CtrlHeader {
        if (self.device == 0) return null;
        var which: usize = 0;
        var take: usize = 0;
        for (&self.entries, 0..) |*e, i| {
            const n = e.match(prompt, exact);
            if (n >= 4096 and n > matched and n > take) {
                take = n;
                which = i;
            }
            if (take == 0 and e.epoch < self.entries[which].epoch) which = i;
        }
        // For a partial RAM hit compare the saved prefill to the disk transfer.
        // Never displace the RAM candidate before the disk choice commits.
        if (self.session_dir != null and self.disk_entries.items.len > 0) {
            var best_di: ?usize = null;
            var best_dn: usize = 0;
            for (self.disk_entries.items, 0..) |*de, i| {
                const n = de.match(prompt, exact);
                if (n >= 4096 and n -| @max(matched, take) > self.disk_penalty and n > best_dn) {
                    best_dn = n;
                    best_di = i;
                }
            }
            if (best_di) |di| {
                const de = &self.disk_entries.items[di];
                if (take != 0) {
                    const avoid = which;
                    which = (avoid + 1) % banks;
                    for (&self.entries, 0..) |*e, i| {
                        if (i != avoid and e.epoch < self.entries[which].epoch) which = i;
                    }
                }
                return .{
                    .op = @backingInt(comm.CtrlOp.nvme_load),
                    .flags = @intCast(which), // LRU RAM bank if we want to save displaced slot first
                    .slot = @intCast(slot),
                    .count = @intCast(bestMarks(sp)[0]),
                    .start_pos = @intCast(best_dn),
                    .seed0 = de.tag0,
                    .seed1 = pref.prefixTag(prompt, best_dn),
                    .seed2 = if (bestMarks(sp)[0] != 0) bestMarks(sp)[1] else 0,
                    .seed3 = if (bestMarks(sp)[0] != 0) bestMarks(sp)[2] else 0,
                };
            }
        }
        const marks = bestMarks(sp);
        var put = marks[0];
        if (put != 0 and take == 0 and matched + max_delta >= put) put = 0;
        if (put != 0 and take == 0) {
            // A long append with a coarse grid fallback is the same conversation.
            const n = @min(put, prompt.len);
            if (n + max_delta >= put and std.mem.eql(u32, prompt[0 .. put - max_delta], sp.snap_tokens.items[0 .. put - max_delta])) put = 0;
        }
        if (put == 0 and take == 0) return null;
        return .{
            .op = @backingInt(comm.CtrlOp.idle_swap),
            .flags = @intCast(which),
            .slot = @intCast(slot),
            .count = @intCast(put),
            .start_pos = @intCast(take),
            .seed0 = if (put != 0) pref.prefixTag(sp.snap_tokens.items, put) else 0,
            .seed1 = if (take != 0) pref.prefixTag(prompt, take) else 0,
            .seed2 = if (put != 0) marks[1] else 0,
            .seed3 = if (put != 0) marks[2] else 0,
        };
    }

    fn exchange(eng: anytype, active: Addr, stored: Addr, scratch: Addr, put: usize, take: usize) !void {
        if (put > 0 and take > 0) try eng.cuda.dtodAsync(scratch, active, put, eng.stream);
        if (take > 0) try eng.cuda.dtodAsync(active, stored, take, eng.stream);
        if (put > 0) try eng.cuda.dtodAsync(stored, if (take > 0) scratch else active, put, eng.stream);
    }

    fn pool(self: *const Cache, eng: anytype, mp: anytype, offset: usize, stored: Addr, scratch: Addr, put: usize, take: usize) !void {
        const l = self.layout;
        var dest = stored;
        for ([_]Addr{ mp.k_pool, mp.ks_pool, mp.v_pool, mp.vs_pool, mp.k_idx_pool, mp.ks_idx_pool }, [_]usize{ l.hd, 4, l.hd, 4, l.idx, 4 }) |src, width| {
            if (src == 0 or width * limit > l.scratch()) return error.BadPrefix;
            try exchange(eng, src + offset * width, dest, scratch, put * width, take * width);
            dest += width * limit;
        }
        if (dest != stored + l.width() * limit) return error.BadPrefix;
    }

    pub fn apply(self: *Cache, eng: anytype, cmd: comm.CtrlHeader) !void {
        if (self.device == 0 or cmd.flags >= banks or cmd.slot < 0 or cmd.slot >= eng.num_slots or cmd.count > limit or
            cmd.start_pos > limit or (cmd.count == 0 and cmd.start_pos == 0)) return error.BadPrefix;
        const slot: usize = @intCast(cmd.slot);
        const sp = &eng.prefix.slots[slot];
        const e = &self.entries[cmd.flags];
        const put: usize = cmd.count;
        const take: usize = cmd.start_pos;
        const marks = bestMarks(sp);
        if (put != 0 and (marks[0] != put or marks[1] != cmd.seed2 or marks[2] != cmd.seed3 or
            sp.snap.pos != put or pref.prefixTag(sp.snap_tokens.items, put) != cmd.seed0)) return error.BadPrefix;
        if (take != 0 and (take > e.tokens.items.len or pref.prefixTag(e.tokens.items, take) != cmd.seed1)) return error.BadPrefix;
        const selected = if (take != 0) std.mem.indexOfScalar(usize, &e.marks, take) orelse return error.BadPrefix else 0;
        if (put != 0 and take == 0) try e.tokens.ensureTotalCapacity(eng.a, put);
        const l = self.layout;
        const scratch = self.device + banks * l.stride();
        const bank = self.device + @as(usize, cmd.flags) * l.stride();
        const stride = l.width() * limit;
        if (put > kvSlotCap(eng, slot) or take > kvSlotCap(eng, slot)) return error.BadPrefix;
        const offset = kvSlotBase(eng, slot);
        for (eng.mqa_pools, 0..) |mp, i| try self.pool(eng, mp, offset, bank + i * stride, scratch, put, take);
        try self.pool(eng, eng.mtp.kv, offset, bank + eng.mqa_pools.len * stride, scratch, put, take);

        const first = bank + l.keyBytes();
        if (take != 0 and put != 0) try eng.cuda.dtodAsync(scratch, sp.snap.base, l.state, eng.stream);
        if (take != 0) try eng.cuda.dtodAsync(sp.snap.base, first + selected * l.state, l.state, eng.stream);
        if (put != 0) try eng.cuda.dtodAsync(first, if (take != 0) scratch else sp.snap.base, l.state, eng.stream);
        if (take != 0) {
            for (1..points) |j| {
                if (e.marks[j] == 0 or e.marks[j] >= take) continue;
                try eng.cuda.dtodAsync(scratch + (j - 1) * l.state, first + j * l.state, l.state, eng.stream);
            }
        }
        if (put != 0) {
            for (1..points) |j| {
                if (marks[j] == 0) continue;
                const cp = sp.saved(marks[j]) orelse return error.BadPrefix;
                try eng.cuda.dtodAsync(first + j * l.state, cp.base, l.state, eng.stream);
            }
        }
        if (take != 0) {
            std.mem.swap(std.ArrayList(u32), &sp.snap_tokens, &e.tokens);
            sp.snap_tokens.shrinkRetainingCapacity(take);
            sp.snap.pos = take;
            sp.snap_valid = true;
            sp.live_tokens.clearRetainingCapacity();
            sp.discardAfter(0);
            for (1..points) |j| {
                if (e.marks[j] == 0 or e.marks[j] >= take) continue;
                const cp = sp.pointFor(e.marks[j], eng.prefill_chunk, e.marks[j]) orelse return error.BadPrefix;
                try eng.cuda.dtodAsync(cp.base, scratch + (j - 1) * l.state, l.state, eng.stream);
                cp.pos = e.marks[j];
            }
        } else if (put != 0) {
            e.tokens.clearRetainingCapacity();
            e.tokens.appendSliceAssumeCapacity(sp.snap_tokens.items);
        }
        if (put != 0) {
            self.generation += 1;
            e.epoch = self.generation;
            e.marks = marks;
            // Write-through to NVMe so session survives eviction & restarts (no-op if already persisted!)
            self.saveBankToDisk(eng, cmd.flags);
        } else {
            e.tokens.clearRetainingCapacity();
            e.marks = @splat(0);
            e.epoch = 0;
        }
        std.debug.print("[Idle] slot={d} index={d} saved={d} restored={d}\n", .{ slot, cmd.flags, put, take });
    }

    fn agree(eng: anytype, local: [5]u64) !bool {
        if (@hasField(@TypeOf(eng.*), "tp") and eng.tp.isDistributed()) {
            var peer: [5]u64 = undefined;
            try comm.exchangeBytes(eng.comm.ctrl_fd, eng.tp.rank, std.mem.asBytes(&local), std.mem.asBytes(&peer));
            if (!std.mem.eql(u64, &local, &peer)) return false;
        }
        return local[0] == 1;
    }

    // One control packet per eligible active slot. Both ranks verify the same
    // displaced prompt and report successful persistence before shutdown.
    pub fn checkpointCommand(self: *const Cache, sp: *const pref.SlotPrefix, slot: usize) ?comm.CtrlHeader {
        const marks = bestMarks(sp);
        if (self.session_dir == null or marks[0] == 0) return null;
        var which: usize = 0;
        for (&self.entries, 0..) |*e, i| {
            if (e.epoch < self.entries[which].epoch) which = i;
        }
        return .{ .op = @backingInt(comm.CtrlOp.checkpoint), .flags = @intCast(which), .slot = @intCast(slot), .count = @intCast(marks[0]), .seed0 = pref.prefixTag(sp.snap_tokens.items, marks[0]), .seed2 = marks[1], .seed3 = marks[2] };
    }

    pub fn checkpoint(self: *Cache, eng: anytype, cmd: comm.CtrlHeader) !bool {
        if (cmd.slot < 0 or cmd.slot >= eng.num_slots or cmd.count < minimum or cmd.start_pos != 0) return error.BadPrefix;
        const sp = &eng.prefix.slots[@intCast(cmd.slot)];
        if (sp.snap_tokens.items.len != cmd.count or pref.prefixTag(sp.snap_tokens.items, cmd.count) != cmd.seed0) return error.BadPrefix;
        // The bank transition must occur on both peers even if only one file was absent.
        try self.apply(eng, cmd);
        const ok = self.findDiskByTag(cmd.seed0) != null;
        return agree(eng, .{ @intFromBool(ok), cmd.seed0, cmd.count, cmd.seed2, cmd.seed3 });
    }

    fn stageField(eng: anytype, f: *c.FILE, buf: []u8, dest: Addr, size: usize, digest: *Digest) !bool {
        var off: usize = 0;
        while (off < size) {
            const chunk = buf[0..@min(size - off, buf.len)];
            if (!readExact(f, chunk)) return false;
            digest.update(chunk);
            try eng.cuda.htod(dest + off, chunk);
            off += chunk.len;
        }
        return true;
    }

    fn stage(self: *Cache, eng: anytype, cmd: comm.CtrlHeader) !bool {
        const dir = self.session_dir orelse return false;
        const di = self.findDiskByTag(cmd.seed0) orelse return false;
        const de = &self.disk_entries.items[di];
        const e = &self.entries[cmd.flags];
        const n = de.tokens.items.len;
        const take = cmd.start_pos;
        if (take > n or pref.prefixTag(de.tokens.items, take) != cmd.seed1 or
            std.mem.indexOfScalar(usize, &de.marks, take) == null) return false;
        var path: [512]u8 = undefined;
        const fp = formatPath(&path, dir, cmd.seed0, false) catch return false;
        const f = fopen(fp, "rb") orelse return false;
        defer _ = fclose(f);
        var hdr: DiskHeader = undefined;
        if (!readExact(f, std.mem.asBytes(&hdr)) or !self.validHeader(&hdr, f) or
            hdr.tag0 != cmd.seed0 or hdr.n_tokens != n or !std.mem.eql(usize, &hdr.marks, &de.marks)) return false;
        const expected = hdr.checksum;
        hdr.checksum = 0;
        var digest = Digest.init(0);
        digest.update(std.mem.asBytes(&hdr));
        e.tokens.resize(eng.a, n) catch return false;
        const raw = std.mem.sliceAsBytes(e.tokens.items);
        if (!readExact(f, raw) or !std.mem.eql(u32, e.tokens.items, de.tokens.items)) return false;
        digest.update(raw);
        const host = eng.a.alloc(u8, io_chunk_bytes) catch return false;
        defer eng.a.free(host);
        if (@hasDecl(@TypeOf(eng.cuda), "syncStream")) try eng.cuda.syncStream(eng.stream);
        const l = self.layout;
        var dst = self.device + @as(usize, cmd.flags) * l.stride();
        for (0..l.kv_rows) |_| {
            for ([_]usize{ l.hd, 4, l.hd, 4, l.idx, 4 }) |w| {
                if (!try stageField(eng, f, host, dst, n * w, &digest)) return false;
                dst += limit * w;
            }
        }
        for (de.marks) |mark| {
            if (mark != 0 and !try stageField(eng, f, host, dst, l.state, &digest)) return false;
            dst += l.state;
        }
        if (expected != digest.final()) return false;
        e.marks = de.marks;
        return true;
    }

    fn clearBank(e: *Entry) void {
        e.tokens.clearRetainingCapacity();
        e.marks = @splat(0);
        e.epoch = 0;
    }

    pub fn applyNvmeLoad(self: *Cache, eng: anytype, cmd: comm.CtrlHeader) !usize {
        if (self.device == 0 or cmd.flags >= banks or cmd.slot < 0 or cmd.slot >= eng.num_slots or
            cmd.start_pos == 0 or cmd.start_pos > limit or cmd.count > limit) return error.BadPrefix;
        const slot: usize = @intCast(cmd.slot);
        const sp = &eng.prefix.slots[slot];
        const e = &self.entries[cmd.flags];
        clearBank(e);
        const displaced = if (cmd.count == 0) 0 else if (sp.snap_tokens.items.len == cmd.count)
            pref.prefixTag(sp.snap_tokens.items, cmd.count)
        else
            return error.BadPrefix;
        const ok = cmd.start_pos <= kvSlotCap(eng, slot) and try self.stage(eng, cmd);
        if (!try agree(eng, .{ @intFromBool(ok), displaced, e.marks[0], e.marks[1], e.marks[2] })) {
            clearBank(e);
            // Forget a failed local index so a later valid save can replace the file.
            if (!ok) {
                if (self.findDiskByTag(cmd.seed0)) |di| {
                    var removed = self.disk_entries.orderedRemove(di);
                    self.disk_bytes_used -|= removed.file_bytes;
                    removed.tokens.deinit(eng.a);
                }
            }
            std.debug.print("[NVMe r={d}] cache miss, slot untouched, local_ok={}\n", .{ self.rank, ok });
            return 0;
        }
        // No pointer into disk_entries survives apply(), which may evict or reallocate.
        self.generation += 1;
        self.disk_entries.items[self.findDiskByTag(cmd.seed0).?].epoch = self.generation;
        var swap = cmd;
        swap.op = @backingInt(comm.CtrlOp.idle_swap);
        swap.seed0 = displaced;
        try self.apply(eng, swap);
        std.debug.print("[NVMe r={d}] restored slot={d} tokens={d}\n", .{ self.rank, slot, cmd.start_pos });
        return cmd.start_pos;
    }
};

test "exact layouts reserve all pools, 4 banks, three states and one scratch field" {
    const l = Layout{ .kv_rows = 13, .hd = 256, .idx = 128, .state = 40 * 739840 + 11264 };
    const t = std.testing;
    try t.expectEqual(652, l.width());
    try t.expectEqual(13 * 652 * limit, l.keyBytes());
    try t.expectEqual(2 * l.state, l.scratch());
    try t.expectEqual(4 * (l.keyBytes() + 3 * l.state) + l.scratch(), l.total());
    try t.expect(l.total() < 6 * 1024 * 1024 * 1024);
}

test "an entry matches every token, admits only published marks and handles a short tail" {
    const t = std.testing;
    var c_cache = Cache{ .device = 1 };
    defer c_cache.deinit(t.allocator);
    const data = try t.allocator.alloc(u32, minimum + 19);
    defer t.allocator.free(data);
    @memset(data, 12);
    const sp = pref.SlotPrefix{};
    try t.expect(c_cache.choose(&sp, 0, data, 0, true) == null);
    try c_cache.entries[1].tokens.appendSlice(t.allocator, data[0..minimum]);
    c_cache.entries[1].marks = .{ minimum, minimum - 64, minimum - 512 };
    try t.expectEqual(minimum, c_cache.choose(&sp, 0, data, 0, true).?.start_pos);
    try t.expectEqual(minimum, c_cache.choose(&sp, 0, data[0..minimum], 0, true).?.start_pos);
    try t.expectEqual(minimum - 64, c_cache.choose(&sp, 0, data[0..minimum], 0, false).?.start_pos);
    data[minimum - 33] = 4;
    try t.expectEqual(minimum - 64, c_cache.choose(&sp, 0, data, 0, true).?.start_pos);
    data[minimum - 65] = 4;
    try t.expectEqual(minimum - 512, c_cache.choose(&sp, 0, data, 0, true).?.start_pos);
    try t.expect(c_cache.choose(&sp, 0, data, minimum - 512, true) == null);
    data[1] = 7;
    try t.expect(c_cache.choose(&sp, 0, data, 0, true) == null);
}

test "Q45 swap, full quota, active checkpoint, restart, corruption and short reads" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mp = @import("cuda_types.zig").MqaPool;
    const fake = struct {
        fn dtodAsync(_: @This(), dst: Addr, src: Addr, n: usize, _: usize) !void {
            const out: [*]u8 = @ptrFromInt(dst);
            const in: [*]const u8 = @ptrFromInt(src);
            @memcpy(out[0..n], in[0..n]);
        }
        fn dtoh(_: @This(), dst: []u8, src: Addr) !void {
            const in: [*]const u8 = @ptrFromInt(src);
            @memcpy(dst, in[0..dst.len]);
        }
        fn htod(_: @This(), dst: Addr, src: []const u8) !void {
            const out: [*]u8 = @ptrFromInt(dst);
            @memcpy(out[0..src.len], src);
        }
    };
    const l = Layout{ .kv_rows = 2, .hd = 2, .idx = 2, .state = 24 };
    const size = minimum + 37;
    const bytes = try a.alloc(u8, l.total());
    @memset(bytes, 0);
    const temp = struct {
        extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
        extern "c" fn rmdir(name: [*:0]const u8) c_int;
    };
    var template = "/tmp/m5-q45-XXXXXX".*;
    const tmpdir = std.mem.span(temp.mkdtemp(&template) orelse return error.OpenFailed);
    defer _ = temp.rmdir(tmpdir.ptr);
    var c_cache = Cache{ .device = @intFromPtr(bytes.ptr), .layout = l, .session_dir = try a.dupe(u8, tmpdir) };
    const pools = try a.alloc(u8, 2 * l.width() * size);
    var mps: [2]mp = undefined;
    for (&mps, 0..) |*m, i| {
        const p = @intFromPtr(pools.ptr) + i * l.width() * size;
        m.* = .{ .k_pool = p, .ks_pool = p + 2 * size, .v_pool = p + 6 * size, .vs_pool = p + 8 * size, .k_idx_pool = p + 12 * size, .ks_idx_pool = p + 14 * size };
    }
    const marks = try a.alloc(u8, 3 * l.state);
    @memset(marks[0..l.state], 7);
    @memset(marks[l.state .. 2 * l.state], 8);
    @memset(marks[2 * l.state ..], 9);
    const base = @intFromPtr(marks.ptr);
    var cps = [_]pref.Checkpoint{ .{ .base = base + l.state, .pos = size - 64 }, .{ .base = base + 2 * l.state, .pos = size - 512 } };
    var slots = [_]pref.SlotPrefix{.{ .points = &cps, .tail_count = 2, .snap = .{ .base = base, .pos = size }, .snap_valid = true }};
    const sp = &slots[0];
    const p0 = try a.alloc(u32, size);
    @memset(p0, 12);
    const p1 = try a.alloc(u32, size);
    @memset(p1, 44);
    try sp.snap_tokens.appendSlice(a, p0);
    try sp.live_tokens.appendSlice(a, p0);
    var eng = .{ .a = a, .cuda = fake{}, .stream = @as(usize, 0), .prefill_chunk = @as(usize, 6144), .prefix = pref.PrefixCache{ .slots = &slots }, .max_seq = @as(usize, size), .num_slots = @as(usize, 1), .mqa_pools = mps[0..1], .mtp = .{ .kv = mps[1] } };
    for (pools, 0..) |*b, i| b.* = @truncate(i * 37);
    const gold = try a.dupe(u8, pools);

    // Save p0 -> bank 0 + NVMe
    const first = c_cache.choose(sp, 0, p1, 0, true).?;
    var stale = first;
    stale.seed0 += 1;
    try t.expectError(error.BadPrefix, c_cache.apply(&eng, stale));
    try c_cache.apply(&eng, first);
    try t.expectEqualSlices(u32, p0, c_cache.entries[0].tokens.items);
    try t.expectEqual(@as(usize, 1), c_cache.disk_entries.items.len);

    // Simulate full server restart: wipe GPU RAM & RAM banks, scanDisk(), reload p0 from NVMe!
    @memset(pools, 99);
    @memset(marks, 55);
    sp.snap_tokens.clearRetainingCapacity();
    sp.snap_valid = false;
    var c2 = Cache{ .device = @intFromPtr(bytes.ptr), .layout = l, .session_dir = try a.dupe(u8, tmpdir) };
    c2.scanDisk(a);
    try t.expectEqual(@as(usize, 1), c2.disk_entries.items.len);
    const load_cmd = c2.choose(sp, 0, p0, 0, true).?;
    try t.expectEqual(@backingInt(comm.CtrlOp.nvme_load), load_cmd.op);
    const restored = try c2.applyNvmeLoad(&eng, load_cmd);
    try t.expectEqual(size, restored);
    try t.expectEqualSlices(u32, p0, sp.snap_tokens.items);
    try t.expectEqualSlices(u8, gold, pools);
    try t.expectEqual(@as(u8, 7), marks[0]);
    try t.expectEqual(@as(u8, 8), marks[l.state]);
    try t.expectEqual(@as(u8, 9), marks[2 * l.state]);

    // Q45 regression. A cold write of p1 may evict p0 only after p0 is staged.
    var pbuf: [512]u8 = undefined;
    const path0 = try formatPath(&pbuf, tmpdir, c2.disk_entries.items[0].tag0, false);
    defer _ = unlink(path0);
    @memcpy(sp.snap_tokens.items, p1);
    @memset(pools, 99);
    const tag0 = c2.disk_entries.items[0].tag0;
    c2.disk_max_bytes = c2.disk_bytes_used;
    const full_cmd = c2.choose(sp, 0, p0, 0, true).?;
    try t.expectEqual(size, full_cmd.count);
    try t.expectEqual(size, try c2.applyNvmeLoad(&eng, full_cmd));
    try t.expectEqualSlices(u8, gold, pools);
    try t.expect(c2.findDiskByTag(tag0) == null);
    try t.expectEqual(1, c2.disk_entries.items.len);
    const tag1 = pref.prefixTag(p1, size);
    var pbuf1: [512]u8 = undefined;
    const path1 = try formatPath(&pbuf1, tmpdir, tag1, false);
    defer _ = unlink(path1);
    try t.expect(c2.findDiskByTag(tag1) != null);
    // Persist the active slot and restore it from an empty RAM cache.
    c2.disk_max_bytes *= 2;
    try t.expect(try c2.checkpoint(&eng, c2.checkpointCommand(sp, 0).?));
    var fresh = Cache{ .device = c2.device, .layout = l, .session_dir = try a.dupe(u8, tmpdir) };
    fresh.scanDisk(a);
    try t.expectEqual(2, fresh.disk_entries.items.len);
    const cmd1 = fresh.choose(sp, 0, p1, 0, true).?;
    // Corruption of the very last state byte must leave all live bytes alone.
    const flip = fopen(path1, "r+b") orelse return error.OpenFailed;
    try t.expectEqual(0, fseeko(flip, -1, 2));
    try t.expect(writeExact(flip, &.{0xff}));
    try t.expectEqual(0, fclose(flip));
    const before_marks = try a.dupe(u8, marks);
    try t.expectEqual(0, try fresh.applyNvmeLoad(&eng, cmd1));
    try t.expectEqualSlices(u8, gold, pools);
    try t.expectEqualSlices(u8, before_marks, marks);
    try t.expectEqualSlices(u32, p0, sp.snap_tokens.items);
    try t.expectEqual(0, fresh.entries[cmd1.flags].tokens.items.len);
    // Shorten the file after indexing and repeat with a cold scan.
    const cmd0 = fresh.choose(sp, 0, p0, 0, true).?;
    const trunc = struct {
        extern "c" fn truncate(filename: [*:0]const u8, len: i64) c_int;
    };
    try t.expectEqual(0, trunc.truncate(path0, @sizeOf(DiskHeader) + size * 4 + size * 2));
    try t.expectEqual(0, try fresh.applyNvmeLoad(&eng, cmd0));
    try t.expectEqualSlices(u8, gold, pools);
    try t.expectEqualSlices(u8, before_marks, marks);
    var cold = Cache{ .device = c2.device, .layout = l, .session_dir = try a.dupe(u8, tmpdir) };
    cold.scanDisk(a);
    try t.expect(cold.findDiskByTag(tag0) == null);
}

test "Q45 disk takes precedence only when it saves enough prefill" {
    const t = std.testing;
    const a = t.allocator;
    var cache = Cache{ .device = 1, .session_dir = try a.dupe(u8, "unused") };
    defer cache.deinit(a);
    const tokens = try a.alloc(u32, minimum);
    defer a.free(tokens);
    @memset(tokens, 42);
    const sp = pref.SlotPrefix{};
    try cache.entries[0].tokens.appendSlice(a, tokens);
    cache.entries[0].marks = .{ 4096, 0, 0 };
    try cache.disk_entries.append(a, .{ .marks = .{ minimum, 0, 0 }, .tag0 = pref.prefixTag(tokens, minimum) });
    try cache.disk_entries.items[0].tokens.appendSlice(a, tokens);
    const cmd = cache.choose(&sp, 0, tokens, 0, true).?;
    try t.expectEqual(@backingInt(comm.CtrlOp.nvme_load), cmd.op);
    try t.expect(cmd.flags != 0);
    cache.entries[0].marks[0] = minimum - 128;
    try t.expectEqual(@backingInt(comm.CtrlOp.idle_swap), cache.choose(&sp, 0, tokens, 0, true).?.op);
}

test "Q45 peer with missing or different checkpoint prevents commit" {
    const TestPeer = struct {
        const TP = struct {
            rank: u32,
            pub fn isDistributed(_: @This()) bool {
                return true;
            }
        };
        tp: TP,
        comm: struct { ctrl_fd: c_int },
        decision: bool = true,
        fn run(self: *@This()) void {
            self.decision = Cache.agree(self, .{ 0, 7, 0, 0, 0 }) catch unreachable;
        }
    };
    var fds: [2]c_int = undefined;
    if (c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketpairFailed;
    defer _ = c.close(fds[0]);
    defer _ = c.close(fds[1]);
    var left = TestPeer{ .tp = .{ .rank = 0 }, .comm = .{ .ctrl_fd = fds[0] } };
    var right = TestPeer{ .tp = .{ .rank = 1 }, .comm = .{ .ctrl_fd = fds[1] } };
    const th = try std.Thread.spawn(.{}, TestPeer.run, .{&right});
    left.decision = try Cache.agree(&left, .{ 1, 7, minimum, 0, 0 });
    th.join();
    try std.testing.expect(!left.decision and !right.decision);
}
