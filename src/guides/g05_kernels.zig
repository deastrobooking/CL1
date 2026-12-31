//! Source of docs/Zig_CPU_Kernels.md (engineering guide 05), kept in-tree
//! as a tested reference implementation. Ported to Zig 0.17.1: the worker
//! team uses std.Io.Mutex/Condition (std.Thread.Mutex is gone), and the
//! OpenBLAS benchmark `main` is removed; `zig build bench` covers that role.
//! The unified engine's packed matmul (src/ops/gemm.zig) is this Engine.
const std = @import("std");
const T = std.testing;
const A = std.mem.Allocator;
pub const Shape = struct { m: usize, k: usize, n: usize };
pub const Options = struct {
    accumulate: bool = false,
    bias: ?[]const f32 = null,
    relu: bool = false,
};
fn count(x: usize, y: usize) !usize {
    const n = try std.math.mul(usize, x, y);
    _ = try std.math.mul(usize, n, @sizeOf(f32));
    return n;
}
fn overlap(a: []const f32, b: []const f32) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len * 4 else x - y < b.len * 4;
}
fn ceiling(n: usize, d: usize) usize {
    return n / d + @as(usize, @intFromBool(n % d != 0));
}
pub const Job = struct {
    s: Shape,
    a: []const f32,
    p: []const f32,
    c: []f32,
    opts: Options,
    runRange: *const fn (*const Job, usize, usize) void,
    pub fn run(j: *const Job) void {
        j.runRange(j, 0, j.s.m);
    }
};
pub fn Engine(comptime lanes: usize, comptime mr: usize, comptime mc: usize, comptime kc: usize, comptime nc: usize) type {
    const nr = 2 * lanes;
    if ((lanes != 4 and lanes != 8 and lanes != 16) or mr == 0 or mc == 0 or kc == 0 or nc == 0 or mc % mr != 0 or nc % nr != 0)
        @compileError("invalid tiling");
    return struct {
        const V = @Vector(lanes, f32);
        pub const Packed = struct { data: []f32, k: usize, n: usize, revision: u64 };
        pub fn packedLen(k: usize, n: usize) !usize {
            return count(try count(ceiling(n, nr), k), nr);
        }
        pub fn pack(dst: []f32, b: []const f32, k: usize, n: usize, revision: u64) !Packed {
            if (b.len != try count(k, n) or dst.len != try packedLen(k, n)) return error.Size;
            if (overlap(dst, b)) return error.Alias;
            if (dst.len != 0) for (0..ceiling(n, nr)) |panel| {
                const col = panel * nr;
                const width = @min(nr, n - col);
                for (0..k) |h| {
                    const off = (panel * k + h) * nr;
                    @memcpy(dst[off..][0..width], b[h * n + col ..][0..width]);
                    @memset(dst[off + width .. off + nr], 0);
                }
            };
            return .{ .data = dst, .k = k, .n = n, .revision = revision };
        }
        pub fn bind(s: Shape, a: []const f32, w: Packed, revision: u64, c: []f32, o: Options) !Job {
            if (w.revision != revision) return error.Stale;
            if (w.k != s.k or w.n != s.n or w.data.len != try packedLen(s.k, s.n) or a.len != try count(s.m, s.k) or c.len != try count(s.m, s.n)) return error.Size;
            if (overlap(c, a) or overlap(c, w.data)) return error.Alias;
            if (o.bias) |b| {
                if (b.len != s.n) return error.Size;
                if (overlap(c, b)) return error.Alias;
            }
            return .{ .s = s, .a = a, .p = w.data, .c = c, .opts = o, .runRange = blocked };
        }
        fn load(ptr: [*]const f32) V {
            return ptr[0..lanes].*;
        }
        fn partial(x: []const f32, width: usize) V {
            var buf: [lanes]f32 = @splat(0);
            @memcpy(buf[0..width], x[0..width]);
            return buf;
        }
        fn tile(comptime rows: usize, comptime full: bool, j: *const Job, i: usize, col: usize, start: usize, stop: usize) void {
            const n = j.s.n;
            const k = j.s.k;
            const read_old = start != 0 or j.opts.accumulate;
            const last = stop == k;
            var acc: [rows][2]V = undefined;
            inline for (0..rows) |r| inline for (0..2) |q| {
                const off = col + q * lanes;
                acc[r][q] = @splat(0);
                if (read_old and (full or off < n)) {
                    const src = j.c[(i + r) * n + off ..];
                    acc[r][q] = if (full) load(src.ptr) else partial(src, @min(lanes, n - off));
                }
            };
            const base = (col / nr * k + start) * nr;
            var h = start;
            while (h < stop) : (h += 1) {
                const w = j.p.ptr + base + (h - start) * nr;
                const b0 = load(w);
                const b1 = load(w + lanes);
                inline for (0..rows) |r| {
                    const x: V = @splat(j.a[(i + r) * k + h]);
                    acc[r][0] = @mulAdd(V, x, b0, acc[r][0]);
                    acc[r][1] = @mulAdd(V, x, b1, acc[r][1]);
                }
            }
            inline for (0..rows) |r| inline for (0..2) |q| {
                const off = col + q * lanes;
                if (full or off < n) {
                    const width = if (full) lanes else @min(lanes, n - off);
                    var v = acc[r][q];
                    if (last) {
                        if (j.opts.bias) |b| v += if (full) load(b.ptr + off) else partial(b[off..], width);
                        if (j.opts.relu) {
                            const z: V = @splat(0);
                            v = @select(f32, v > z, v, z);
                        }
                    }
                    const dst = j.c[(i + r) * n + off ..];
                    if (full) dst[0..lanes].* = v else {
                        const buf: [lanes]f32 = v;
                        @memcpy(dst[0..width], buf[0..width]);
                    }
                }
            };
        }
        fn blocked(j: *const Job, lo: usize, hi: usize) void {
            if (j.c.len == 0 or lo == hi) return;
            const n = j.s.n;
            const k = j.s.k;
            var jc: usize = 0;
            while (jc < n) {
                const je = jc + @min(nc, n - jc);
                var pc: usize = 0;
                while (true) {
                    const pe = pc + @min(kc, k - pc);
                    var ic = lo;
                    while (ic < hi) {
                        const ie = ic + @min(mc, hi - ic);
                        var col = jc;
                        while (col < je) : (col += nr) {
                            var i = ic;
                            if (je - col >= nr) {
                                while (ie - i >= mr) : (i += mr) tile(mr, true, j, i, col, pc, pe);
                                while (i < ie) : (i += 1) tile(1, true, j, i, col, pc, pe);
                            } else {
                                while (i < ie) : (i += 1) tile(1, false, j, i, col, pc, pe);
                            }
                        }
                        ic = ie;
                    }
                    if (pe == k) break;
                    pc = pe;
                }
                jc = je;
            }
        }
    };
}
pub const Narrow = Engine(4, 4, 64, 128, 128);
pub const Mid = Engine(8, 6, 60, 128, 128);
pub const Wide = Engine(16, 8, 64, 128, 128);
pub const Team = struct {
    const max_workers = 8;
    members: usize = 1,
    threads: [max_workers - 1]std.Thread = undefined,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    ready: std.Io.Condition = .init,
    done: std.Io.Condition = .init,
    generation: u64 = 0,
    stop: bool = false,
    left: usize = 0,
    job: ?*const Job = null,
    // Initialize once at its final address. The caller is lane 0.
    pub fn start(t: *Team, io: std.Io, n: usize) !void {
        if (n == 0 or n > max_workers) return error.ThreadCount;
        t.* = .{ .members = n, .io = io };
        var created: usize = 0;
        errdefer t.shutdown(created);
        for (1..n) |i| {
            t.threads[i - 1] = try std.Thread.spawn(.{}, worker, .{ t, i });
            created += 1;
        }
    }
    fn shutdown(t: *Team, n: usize) void {
        t.mu.lockUncancelable(t.io);
        t.stop = true;
        t.ready.broadcast(t.io);
        t.mu.unlock(t.io);
        for (t.threads[0..n]) |th| th.join();
    }
    pub fn deinit(t: *Team) void {
        t.shutdown(t.members - 1);
    }
    fn part(j: *const Job, id: usize, total: usize) void {
        const tiles = ceiling(j.s.m, 8);
        const a = tiles / total;
        const b = tiles % total;
        const first = id * a + @min(id, b);
        const last = first + a + @as(usize, @intFromBool(id < b));
        const lo = if (first == tiles) j.s.m else first * 8;
        const hi = if (last == tiles) j.s.m else last * 8;
        j.runRange(j, lo, hi);
    }
    fn worker(t: *Team, id: usize) void {
        var seen: u64 = 0;
        t.mu.lockUncancelable(t.io);
        while (true) {
            while (!t.stop and t.generation == seen) t.ready.waitUncancelable(t.io, &t.mu);
            if (t.stop) {
                t.mu.unlock(t.io);
                return;
            }
            seen = t.generation;
            const j = t.job.?;
            t.mu.unlock(t.io);
            part(j, id, t.members);
            t.mu.lockUncancelable(t.io);
            t.left -= 1;
            if (t.left == 0) t.done.signal(t.io);
        }
    }
    // Single submitting thread. No concurrent destruction.
    pub fn run(t: *Team, j: *const Job) void {
        if (t.members == 1) {
            j.run();
            return;
        }
        t.mu.lockUncancelable(t.io);
        t.left = t.members - 1;
        t.job = j;
        t.generation +%= 1;
        t.ready.broadcast(t.io);
        t.mu.unlock(t.io);
        part(j, 0, t.members);
        t.mu.lockUncancelable(t.io);
        while (t.left != 0) t.done.waitUncancelable(t.io, &t.mu);
        t.job = null;
        t.mu.unlock(t.io);
    }
};

// Direct row-major comparator. No packing, alpha=1, beta=0.
fn direct(s: Shape, a: []const f32, b: []const f32, c: []f32) void {
    const V = @Vector(8, f32);
    for (0..s.m) |i| {
        var col: usize = 0;
        while (s.n - col >= 8) : (col += 8) {
            var sum: V = @splat(0);
            for (0..s.k) |h| {
                const x: V = @splat(a[i * s.k + h]);
                const y: V = b[h * s.n + col ..][0..8].*;
                sum = @mulAdd(V, x, y, sum);
            }
            c[i * s.n + col ..][0..8].* = sum;
        }
        while (col < s.n) : (col += 1) {
            var sum: f32 = 0;
            for (0..s.k) |h| sum = @mulAdd(f32, a[i * s.k + h], b[h * s.n + col], sum);
            c[i * s.n + col] = sum;
        }
    }
}
fn fill(r: std.Random, x: []f32) void {
    for (x) |*v| v.* = r.float(f32) - 0.5;
}
fn check(s: Shape, x: []const f32, y: []const f32, z: []const f32, old: []const f32, o: Options) !void {
    for (0..s.m) |i| for (0..s.n) |j| {
        var v: f64 = if (o.accumulate) old[i * s.n + j] else 0;
        var scale = @abs(v);
        for (0..s.k) |h| {
            const prod = @as(f64, x[i * s.k + h]) * y[h * s.n + j];
            v += prod;
            scale += @abs(prod);
        }
        if (o.bias) |b| {
            v += b[j];
            scale += @abs(b[j]);
        }
        if (o.relu and !(v > 0)) v = 0;
        const actual = z[i * s.n + j];
        const tol = 1e-6 + (@as(f64, @floatFromInt(s.k)) + 3) * 0x1p-23 * scale;
        if (!std.math.isFinite(actual) or @abs(actual - v) > tol) return error.NumericMismatch;
    };
}
fn fixture(comptime E: type, s: Shape, o0: Options) !void {
    const a = T.allocator;
    const x = try a.alloc(f32, s.m * s.k);
    defer a.free(x);
    const y = try a.alloc(f32, s.k * s.n);
    defer a.free(y);
    const old = try a.alloc(f32, s.m * s.n);
    defer a.free(old);
    const out = try a.alloc(f32, old.len + 2);
    defer a.free(out);
    const c = out[1 .. out.len - 1];
    const b = try a.alloc(f32, s.n);
    defer a.free(b);
    const buf = try a.alloc(f32, try E.packedLen(s.k, s.n));
    defer a.free(buf);
    var rng = std.Random.DefaultPrng.init(444);
    const r = rng.random();
    fill(r, x);
    fill(r, y);
    fill(r, old);
    fill(r, b);
    var o = o0;
    if (o.relu) o.bias = b;
    @memset(out, 113);
    if (o.accumulate) @memcpy(c, old) else @memset(c, std.math.nan(f32));
    const p = try E.pack(buf, y, s.k, s.n, 9);
    const job = try E.bind(s, x, p, 9, c, o);
    job.run();
    try T.expect(out[0] == 113 and out[out.len - 1] == 113);
    try check(s, x, y, c, old, o);
}
test "SIMD widths and row/column tails against f64" {
    inline for (.{ Narrow, Mid, Wide }) |E| {
        for ([_]usize{ 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65 }) |n| {
            try fixture(E, .{ .m = 11, .k = 23, .n = n }, .{});
        }
    }
}
test "multiple MC NC KC blocks with bias relu and beta one" {
    inline for (.{ Narrow, Mid, Wide }) |E| try fixture(E, .{ .m = 67, .k = 257, .n = 131 }, .{ .accumulate = true, .relu = true });
}
test "empty reduction, columns and rows" {
    try fixture(Mid, .{ .m = 3, .k = 0, .n = 17 }, .{ .relu = true });
    try fixture(Wide, .{ .m = 2, .k = 4, .n = 0 }, .{});
    try fixture(Narrow, .{ .m = 0, .k = 3, .n = 5 }, .{});
}
test "alias, version, shape and overflow checks" {
    var buf: [16]f32 = undefined;
    var c = [_]f32{4};
    try T.expectError(error.Alias, Mid.pack(&buf, buf[0..1], 1, 1, 0));
    const p = try Mid.pack(&buf, &.{2}, 1, 1, 3);
    const s = Shape{ .m = 1, .k = 1, .n = 1 };
    try T.expectError(error.Alias, Mid.bind(s, &c, p, 3, &c, .{}));
    try T.expectError(error.Alias, Mid.bind(s, &.{3}, p, 3, buf[0..1], .{}));
    try T.expectError(error.Alias, Mid.bind(s, &.{3}, p, 3, &c, .{ .bias = &c }));
    try T.expectError(error.Stale, Mid.bind(s, &.{3}, p, 4, &c, .{}));
    try T.expectError(error.Size, Mid.bind(s, &.{}, p, 3, &c, .{}));
    try T.expectError(error.Overflow, Mid.packedLen(std.math.maxInt(usize), 32));
    try T.expect(c[0] == 4);
}
test "packing layout, tail padding and source independence" {
    var y = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var buf: [16]f32 = undefined;
    const p = try Narrow.pack(&buf, &y, 2, 3, 1);
    @memset(&y, 0);
    try T.expectEqualSlices(f32, &.{ 1, 2, 3, 0, 0, 0, 0, 0, 4, 5, 6, 0, 0, 0, 0, 0 }, &buf);
    var c: [3]f32 = undefined;
    const j = try Narrow.bind(.{ .m = 1, .k = 2, .n = 3 }, &.{ 1, 2 }, p, 1, &c, .{});
    j.run();
    try T.expectEqualSlices(f32, &.{ 9, 12, 15 }, &c);
}
test "persistent workers repeat odd shapes and idle workers" {
    var team: Team = undefined;
    try T.expectError(error.ThreadCount, team.start(T.io, 0));
    try team.start(T.io, 4);
    defer team.deinit();
    var x: [71 * 17]f32 = undefined;
    var y: [17 * 39]f32 = undefined;
    var buf: [17 * 64]f32 = undefined;
    var c: [71 * 39]f32 = undefined;
    var ref: [71 * 39]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    fill(rng.random(), &x);
    fill(rng.random(), &y);
    const p = try Wide.pack(&buf, &y, 17, 39, 0);
    for ([_]usize{ 1, 8, 9, 31, 71 }) |m| {
        const s = Shape{ .m = m, .k = 17, .n = 39 };
        direct(s, x[0 .. 17 * m], &y, &ref);
        const j = try Wide.bind(s, x[0 .. 17 * m], p, 0, c[0 .. 39 * m], .{});
        for (0..32) |_| {
            @memset(&c, std.math.nan(f32));
            team.run(&j);
            try T.expectEqualSlices(f32, ref[0 .. 39 * m], c[0 .. 39 * m]);
        }
    }
}
test "one full replay with allocator exhausted" {
    var data: [128]u8 align(64) = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&data);
    const buf = try fixed.allocator().alloc(f32, 32);
    try T.expectError(error.OutOfMemory, fixed.allocator().alloc(u8, 1));
    const p = try Mid.pack(buf, &.{ 1, 2, 3, 4 }, 2, 2, 1);
    var c: [2]f32 = undefined;
    const j = try Mid.bind(.{ .m = 1, .k = 2, .n = 2 }, &.{ 1, 2 }, p, 1, &c, .{});
    for (0..1024) |_| j.run();
    try T.expectEqualSlices(f32, &.{ 7, 10 }, &c);
}
