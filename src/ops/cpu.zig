//! CPU kernels. Scalar and single-threaded, policy `strict`.
//!
//! Three tiers per elementwise op, all checked against each other:
//!   oracle  - mixed-radix `Layout.pos` per element, any layout
//!   runs    - divisions hoisted out of the innermost axis, any layout
//!   dense   - plain slice loop the compiler can vectorize
//! The op switch is resolved once outside the loop (`inline else`).
const std = @import("std");
const core = @import("../core/tensor.zig");
const clifford = @import("clifford.zig");
const gemm = @import("gemm.zig");

const Tensor = core.Tensor;
const Layout = core.Layout;
pub const Error = core.Error;

pub const Binary = enum { add, sub, mul };
pub const Unary = enum { neg, relu, tanh };

inline fn apply2(comptime op: Binary, a: f32, b: f32) f32 {
    return switch (op) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
    };
}
inline fn apply1(comptime op: Unary, a: f32) f32 {
    return switch (op) {
        .neg => -a,
        .relu => if (a > 0) a else 0,
        .tanh => std.math.tanh(a),
    };
}

/// Validated operand maps for one broadcast binary call.
pub const BinaryPlan = struct {
    x: Layout,
    y: Layout,
    out: Layout,

    pub fn init(x: Tensor, y: Tensor) Error!BinaryPlan {
        const out = try x.l.join(y.l);
        const a = try x.l.expand(out);
        const b = try y.l.expand(out);
        try a.check(x.st.data.len);
        try b.check(y.st.data.len);
        return .{ .x = a, .y = b, .out = out };
    }
};

fn denseSpan(data: []const f32, l: Layout, out: Layout, n: usize) ?[]const f32 {
    for (0..out.rank) |i| if (out.d[i] > 1 and l.s[i] != out.s[i]) return null;
    return data[@intCast(l.origin)..][0..n];
}

/// Reference path. Never optimized; everything else is tested against it.
pub fn binaryOracle(op: Binary, p: BinaryPlan, x: Tensor, y: Tensor, dst: []f32) void {
    const xd = x.st.data;
    const yd = y.st.data;
    switch (op) {
        inline else => |o| for (dst, 0..) |*v, j| {
            v.* = apply2(o, xd[p.x.pos(j)], yd[p.y.pos(j)]);
        },
    }
}

/// dst must hold exactly count(p.out) elements and must not alias x or y.
pub fn binary(op: Binary, p: BinaryPlan, x: Tensor, y: Tensor, dst: []f32) void {
    const n = dst.len;
    if (n == 0) return;
    const xd = x.st.data;
    const yd = y.st.data;
    switch (op) {
        inline else => |o| {
            if (denseSpan(xd, p.x, p.out, n)) |xs| if (denseSpan(yd, p.y, p.out, n)) |ys| {
                for (dst, xs, ys) |*v, a, b| v.* = apply2(o, a, b);
                return;
            };
            // Walk whole innermost runs: one position decode per run.
            const inner: usize = if (p.out.rank == 0) 1 else p.out.d[p.out.rank - 1];
            const sx: isize = if (p.out.rank == 0) 0 else p.x.s[p.out.rank - 1];
            const sy: isize = if (p.out.rank == 0) 0 else p.y.s[p.out.rank - 1];
            var j: usize = 0;
            while (j < n) : (j += inner) {
                var px: isize = @intCast(p.x.pos(j));
                var py: isize = @intCast(p.y.pos(j));
                const run = dst[j..][0..inner];
                if (sx == 1 and sy == 0) {
                    const b = yd[@intCast(py)];
                    for (run, xd[@intCast(px)..][0..inner]) |*v, a| v.* = apply2(o, a, b);
                } else if (sx == 1 and sy == 1) {
                    for (run, xd[@intCast(px)..][0..inner], yd[@intCast(py)..][0..inner]) |*v, a, b| v.* = apply2(o, a, b);
                } else {
                    for (run) |*v| {
                        v.* = apply2(o, xd[@intCast(px)], yd[@intCast(py)]);
                        px += sx;
                        py += sy;
                    }
                }
            }
        },
    }
}

pub fn unary(op: Unary, x: Tensor, dst: []f32) void {
    const xd = x.st.data;
    // A dense operand needs no index map.
    if (x.span() catch null) |xs| {
        switch (op) {
            inline else => |o| for (dst, xs) |*v, a| {
                v.* = apply1(o, a);
            },
        }
        return;
    }
    switch (op) {
        inline else => |o| for (dst, 0..) |*v, j| {
            v.* = apply1(o, xd[x.l.pos(j)]);
        },
    }
}

/// Sum of all logical elements, accumulated in f64 in logical index order.
/// Serial and order-fixed, so it is deterministic under `strict`.
pub fn sum(x: Tensor) Error!f32 {
    const n = try x.l.count();
    var acc: f64 = 0;
    for (0..n) |j| acc += x.st.data[x.l.pos(j)];
    return @floatCast(acc);
}

/// A row with this target takes no part: no loss, no gradient, and it does
/// not count in the mean. For the unused rows of a short final batch.
pub const ignore_label = std.math.maxInt(u32);

/// Mean softmax cross-entropy over a batch of logits [batch, classes] with
/// integer class targets. Fused and stable: log-sum-exp with the row
/// maximum removed, and no probability tensor is materialized.
/// When `dlogits` is given, accumulates upstream * (softmax - onehot) / batch
/// into it (dense, logical shape of `logits`).
pub fn softmaxCrossEntropy(logits: Tensor, targets: []const u32, dlogits: ?[]f32, upstream: f32) Error!f32 {
    if (logits.l.rank != 2) return error.Shape;
    const batch = logits.l.d[0];
    const classes = logits.l.d[1];
    if (batch == 0 or classes == 0 or targets.len != batch) return error.Shape;
    var active: usize = 0;
    for (targets) |t| {
        if (t == ignore_label) continue;
        if (t >= classes) return error.Bounds;
        active += 1;
    }
    // A mean over no rows has no value.
    if (active == 0) return error.Shape;
    const xd = logits.st.data;
    const inv: f64 = 1.0 / @as(f64, @floatFromInt(active));
    var loss: f64 = 0;
    for (0..batch) |b| {
        if (targets[b] == ignore_label) continue;
        var peak = -std.math.inf(f32);
        for (0..classes) |j| peak = @max(peak, xd[at2(logits.l, b, j)]);
        var total: f64 = 0;
        for (0..classes) |j| total += @exp(@as(f64, xd[at2(logits.l, b, j)] - peak));
        const lse = @as(f64, peak) + @log(total);
        loss += lse - xd[at2(logits.l, b, targets[b])];
        if (dlogits) |d| {
            const row = d[b * classes ..][0..classes];
            for (row, 0..) |*v, j| {
                const p = @exp(@as(f64, xd[at2(logits.l, b, j)]) - lse);
                const hot: f64 = if (j == targets[b]) 1 else 0;
                v.* += @floatCast(upstream * inv * (p - hot));
            }
        }
    }
    return @floatCast(loss * inv);
}

pub const MatmulShape = struct { m: usize, k: usize, n: usize };

pub fn matmulShape(x: Tensor, y: Tensor) Error!MatmulShape {
    if (x.l.rank != 2 or y.l.rank != 2 or x.l.d[1] != y.l.d[0]) return error.Shape;
    return .{ .m = x.l.d[0], .k = x.l.d[1], .n = y.l.d[1] };
}

/// dst[m,n] = x[m,k] y[k,n], any strides on either input. i-p-j order so
/// the inner loop streams a row of y and a row of dst.
pub fn matmul(x: Tensor, y: Tensor, dst: []f32) Error!void {
    return matmulEpilogue(x, y, null, false, dst);
}

/// `matmul`, then add the dense row `bias` and apply relu, each row as soon
/// as it is complete. Same operations in the same order as the separate
/// kernels, so the bits are the same.
pub fn matmulEpilogue(x: Tensor, y: Tensor, bias: ?[]const f32, relu: bool, dst: []f32) Error!void {
    const sh = try matmulShape(x, y);
    std.debug.assert(dst.len == sh.m * sh.n);
    if (bias) |b| std.debug.assert(b.len == sh.n);
    @memset(dst, 0);
    if (dst.len == 0) return;
    const xd = x.st.data;
    const yd = y.st.data;
    for (0..sh.m) |i| {
        const row = dst[i * sh.n ..][0..sh.n];
        for (0..sh.k) |p| {
            const a = xd[at2(x.l, i, p)];
            const yb: isize = @intCast(at2(y.l, p, 0));
            const sy = y.l.s[1];
            if (sy == 1) {
                for (row, yd[@intCast(yb)..][0..sh.n]) |*v, b| v.* += a * b;
            } else {
                var q = yb;
                for (row) |*v| {
                    v.* += a * yd[@intCast(q)];
                    q += sy;
                }
            }
        }
        if (bias) |b| for (row, b) |*v, c| {
            v.* += c;
        };
        if (relu) for (row) |*v| {
            v.* = apply1(.relu, v.*);
        };
    }
}

/// dst = x y + z, rounded twice (guide 04's `strict` multiply-add): the
/// product must have the output's shape, and z broadcasts to it.
pub fn mulAdd(x: Tensor, y: Tensor, z: Tensor, dst: []f32) Error!void {
    const p = try BinaryPlan.init(x, y);
    const lz = try z.l.expand(p.out);
    try lz.check(z.st.data.len);
    const n = dst.len;
    if (n == 0) return;
    if (denseSpan(x.st.data, p.x, p.out, n)) |xs| if (denseSpan(y.st.data, p.y, p.out, n)) |ys| if (denseSpan(z.st.data, lz, p.out, n)) |zs| {
        for (dst, xs, ys, zs) |*v, a, b, c| {
            const product = a * b;
            v.* = product + c;
        }
        return;
    };
    // Any other layout: the product, then the addend in place.
    binary(.mul, p, x, y, dst);
    for (dst, 0..) |*v, j| v.* += z.st.data[lz.pos(j)];
}

/// Accumulating pullback of c = x y under `strict`.
pub fn matmulPull(x: Tensor, y: Tensor, g: []const f32, dx: ?[]f32, dy: ?[]f32) Error!void {
    const sh = try matmulShape(x, y);
    if (dx) |d| {
        // dA[i,p] += sum_j G[i,j] B[p,j]
        for (0..sh.m) |i| for (0..sh.k) |p| {
            var acc: f32 = 0;
            for (0..sh.n) |j| acc += g[i * sh.n + j] * y.st.data[at2(y.l, p, j)];
            d[i * sh.k + p] += acc;
        };
    }
    if (dy) |d| {
        // dB[p,j] += sum_i A[i,p] G[i,j]
        for (0..sh.m) |i| for (0..sh.k) |p| {
            const a = x.st.data[at2(x.l, i, p)];
            for (0..sh.n) |j| d[p * sh.n + j] += a * g[i * sh.n + j];
        };
    }
}

/// Row-major elements of a tensor: borrowed when the layout is already
/// dense, otherwise an explicit packed copy the caller must free.
pub const Dense = struct {
    data: []const f32,
    owned: ?[]f32 = null,

    pub fn of(gpa: std.mem.Allocator, t: Tensor) !Dense {
        if (try t.span()) |s| return .{ .data = s };
        const buf = try gpa.alloc(f32, try t.l.count());
        for (buf, 0..) |*v, j| v.* = t.st.data[t.l.pos(j)];
        return .{ .data = buf, .owned = buf };
    }
    pub fn deinit(d: Dense, gpa: std.mem.Allocator) void {
        if (d.owned) |o| gpa.free(o);
    }
};

/// Packed FMA product (guide 05). Only legal under `fma_allowed`: results
/// differ from `matmul` in the last bits. Strided operands are packed first.
pub fn matmulFast(gpa: std.mem.Allocator, team: ?*gemm.Team, x: Tensor, y: Tensor, dst: []f32) !void {
    const sh = try matmulShape(x, y);
    const a = try Dense.of(gpa, x);
    defer a.deinit(gpa);
    const b = try Dense.of(gpa, y);
    defer b.deinit(gpa);
    try gemm.mul(gpa, team, .{ .m = sh.m, .k = sh.k, .n = sh.n }, a.data, b.data, dst, false);
}

/// Accumulating pullback of c = x y under `fma_allowed`:
/// dx += g y^T and dy += x^T g, each as one packed product.
pub fn matmulPullFast(gpa: std.mem.Allocator, team: ?*gemm.Team, x: Tensor, y: Tensor, g: []const f32, dx: ?[]f32, dy: ?[]f32) !void {
    const sh = try matmulShape(x, y);
    if (dx) |d| {
        const b = try Dense.of(gpa, y);
        defer b.deinit(gpa);
        const bt = try gpa.alloc(f32, b.data.len);
        defer gpa.free(bt);
        gemm.transpose(b.data, sh.k, sh.n, bt);
        try gemm.mul(gpa, team, .{ .m = sh.m, .k = sh.n, .n = sh.k }, g, bt, d, true);
    }
    if (dy) |d| {
        const a = try Dense.of(gpa, x);
        defer a.deinit(gpa);
        const at = try gpa.alloc(f32, a.data.len);
        defer gpa.free(at);
        gemm.transpose(a.data, sh.m, sh.k, at);
        try gemm.mul(gpa, team, .{ .m = sh.k, .k = sh.m, .n = sh.n }, at, g, d, true);
    }
}

pub inline fn at2(l: Layout, i: usize, j: usize) usize {
    return @intCast(l.origin + @as(isize, @intCast(i)) * l.s[0] + @as(isize, @intCast(j)) * l.s[1]);
}

/// Shapes must match exactly and end in the 8-wide coefficient axis. That
/// axis is protected: it is never broadcast.
pub fn geometricCheck(x: Tensor, y: Tensor) Error!usize {
    if (x.l.rank == 0 or !x.l.sameShape(y.l) or x.l.d[x.l.rank - 1] != clifford.width) return error.Shape;
    return (try x.l.count()) / clifford.width;
}

fn loadBlade(t: Tensor, site: usize) [clifford.width]f32 {
    var v: [clifford.width]f32 = undefined;
    for (0..clifford.width) |c| v[c] = t.st.data[t.l.pos(site * clifford.width + c)];
    return v;
}

pub fn geometric(x: Tensor, y: Tensor, dst: []f32) Error!void {
    const sites = try geometricCheck(x, y);
    for (0..sites) |s| {
        const a = loadBlade(x, s);
        const b = loadBlade(y, s);
        clifford.product(&a, &b, dst[s * clifford.width ..][0..clifford.width]);
    }
}

/// g, dx and dy are dense logical buffers of the operand shape.
pub fn geometricPull(x: Tensor, y: Tensor, g: []const f32, dx: ?[]f32, dy: ?[]f32) Error!void {
    const sites = try geometricCheck(x, y);
    const w = clifford.width;
    for (0..sites) |s| {
        const a = loadBlade(x, s);
        const b = loadBlade(y, s);
        clifford.pull(&a, &b, g[s * w ..][0..w], if (dx) |d| d[s * w ..][0..w] else null, if (dy) |d| d[s * w ..][0..w] else null);
    }
}

const T = std.testing;
const alloc = T.allocator;

fn iota(shape: []const usize, scale: f32) !Tensor {
    const t = try Tensor.zeros(alloc, shape);
    for (t.st.data, 0..) |*v, i| v.* = scale * (@as(f32, @floatFromInt(i % 13)) - 6);
    return t;
}

test "runs and dense paths equal the oracle across layouts and widths" {
    const widths = [_]usize{ 1, 7, 8, 9, 31, 32, 33 };
    for (widths) |w| {
        var x = try iota(&.{ 3, w }, 0.5);
        defer x.deinit();
        var y = try iota(&.{ 3, w }, -0.25);
        defer y.deinit();
        var row = try iota(&.{w}, 2);
        defer row.deinit();
        var col = try iota(&.{ 3, 1 }, 3);
        defer col.deinit();
        var sc = try Tensor.from(alloc, &.{}, &.{1.5});
        defer sc.deinit();
        var rev = try x.reverse(1);
        defer rev.deinit();
        var wide = try iota(&.{ 3, 2 * w }, 0.125);
        defer wide.deinit();
        var step2 = try wide.slice(1, 0, w, 2);
        defer step2.deinit();
        var tr_src = try iota(&.{ w, 3 }, 0.75);
        defer tr_src.deinit();
        var tr = try tr_src.permute2(0, 1);
        defer tr.deinit();
        const pairs = [_][2]Tensor{ .{ x, y }, .{ x, row }, .{ x, col }, .{ x, sc }, .{ sc, x }, .{ rev, y }, .{ step2, row }, .{ tr, x }, .{ col, row }, .{ x, x } };
        for (pairs) |pr| {
            const p = try BinaryPlan.init(pr[0], pr[1]);
            const n = try p.out.count();
            const want = try alloc.alloc(f32, n);
            defer alloc.free(want);
            const got = try alloc.alloc(f32, n);
            defer alloc.free(got);
            for ([_]Binary{ .add, .sub, .mul }) |op| {
                binaryOracle(op, p, pr[0], pr[1], want);
                @memset(got, std.math.nan(f32));
                binary(op, p, pr[0], pr[1], got);
                try T.expectEqualSlices(f32, want, got);
            }
        }
    }
}

test "empty and scalar binary" {
    var e = try Tensor.zeros(alloc, &.{ 0, 3 });
    defer e.deinit();
    var s = try Tensor.from(alloc, &.{}, &.{2});
    defer s.deinit();
    const p = try BinaryPlan.init(e, s);
    try T.expectEqual(@as(usize, 0), try p.out.count());
    binary(.add, p, e, s, &.{});
    const q = try BinaryPlan.init(s, s);
    var one: [1]f32 = undefined;
    binary(.mul, q, s, s, &one);
    try T.expectEqual(@as(f32, 4), one[0]);
}

test "NaN and infinity pass through unchanged" {
    var x = try Tensor.from(alloc, &.{3}, &.{ std.math.nan(f32), std.math.inf(f32), -0.0 });
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{3}, &.{ 1, -1, 0.0 });
    defer y.deinit();
    const p = try BinaryPlan.init(x, y);
    var out: [3]f32 = undefined;
    binary(.mul, p, x, y, &out);
    try T.expect(std.math.isNan(out[0]));
    try T.expectEqual(-std.math.inf(f32), out[1]);
    try T.expect(std.math.signbit(out[2]));
}

test "matmul on strided operands equals the packed product" {
    var a = try iota(&.{ 3, 4 }, 0.5);
    defer a.deinit();
    var b = try iota(&.{ 5, 4 }, 0.25);
    defer b.deinit();
    var bt = try b.permute2(0, 1); // [4,5], column-major in memory
    defer bt.deinit();
    var ar = try a.reverse(1);
    defer ar.deinit();
    var got: [15]f32 = undefined;
    try matmul(ar, bt, &got);
    var arp = try ar.copy(alloc);
    defer arp.deinit();
    var btp = try bt.copy(alloc);
    defer btp.deinit();
    for (0..3) |i| for (0..5) |j| {
        var acc: f32 = 0;
        for (0..4) |k| acc += arp.st.data[i * 4 + k] * btp.st.data[k * 5 + j];
        try T.expectEqual(acc, got[i * 5 + j]);
    };
    var want: [15]f32 = undefined;
    try matmul(arp, btp, &want);
    try T.expectEqualSlices(f32, &want, &got);
    try T.expectError(error.Shape, matmul(a, b, &got));
}

test "packed matmul and its pullback track the strict kernels on strided operands" {
    var a = try iota(&.{ 9, 20 }, 0.125);
    defer a.deinit();
    var b = try iota(&.{ 11, 20 }, 0.0625);
    defer b.deinit();
    var ar = try a.reverse(1);
    defer ar.deinit();
    var bt = try b.permute2(0, 1); // [20,11]
    defer bt.deinit();
    var want: [99]f32 = undefined;
    var got: [99]f32 = undefined;
    try matmul(ar, bt, &want);
    try matmulFast(alloc, null, ar, bt, &got);
    for (want, got) |w, g| try T.expectApproxEqAbs(w, g, 1e-4 * @max(1, @abs(w)));
    // Pullback against the definition, with g = want as the cotangent.
    var dx: [180]f32 = @splat(1);
    var dy: [220]f32 = @splat(-1);
    try matmulPullFast(alloc, null, ar, bt, &want, &dx, &dy);
    var arp = try ar.copy(alloc);
    defer arp.deinit();
    var btp = try bt.copy(alloc);
    defer btp.deinit();
    for (0..9) |i| for (0..20) |p| {
        var acc: f64 = 1;
        for (0..11) |j| acc += @as(f64, want[i * 11 + j]) * btp.st.data[p * 11 + j];
        try T.expectApproxEqRel(acc, @as(f64, dx[i * 20 + p]), 1e-4);
    };
    for (0..20) |p| for (0..11) |j| {
        var acc: f64 = -1;
        for (0..9) |i| acc += @as(f64, arp.st.data[i * 20 + p]) * want[i * 11 + j];
        try T.expectApproxEqRel(acc, @as(f64, dy[p * 11 + j]), 1e-4);
    };
}

test "softmax cross-entropy: known values, stability, and argument checks" {
    var z = try Tensor.zeros(alloc, &.{ 2, 4 });
    defer z.deinit();
    try T.expectApproxEqAbs(@as(f32, @log(4.0)), try softmaxCrossEntropy(z, &.{ 0, 3 }, null, 1), 1e-6);
    var d: [8]f32 = @splat(0);
    _ = try softmaxCrossEntropy(z, &.{ 0, 3 }, &d, 1);
    try T.expectEqualSlices(f32, &.{ -0.375, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, -0.375 }, &d);
    // Huge logits must not overflow: the correct class dominates, loss ~ 0.
    var big = try Tensor.from(alloc, &.{ 1, 3 }, &.{ 1000, -1000, 999 });
    defer big.deinit();
    const l = try softmaxCrossEntropy(big, &.{0}, null, 1);
    try T.expectApproxEqAbs(@as(f32, @log(1.0 + @exp(-1.0))), l, 1e-6);
    try T.expectError(error.Bounds, softmaxCrossEntropy(z, &.{ 0, 4 }, null, 1));
    try T.expectError(error.Shape, softmaxCrossEntropy(z, &.{0}, null, 1));
}

test "sum uses logical elements of a view" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer x.deinit();
    var v = try x.slice(1, 2, 2, -2);
    defer v.deinit();
    try T.expectEqual(@as(f32, 3 + 1 + 6 + 4), try sum(v));
    var e = try Tensor.zeros(alloc, &.{0});
    defer e.deinit();
    try T.expectEqual(@as(f32, 0), try sum(e)); // empty sum is the additive identity
}
