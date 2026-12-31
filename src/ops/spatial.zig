//! Convolution and pooling over dense NHWC images, with HWIO filters
//! (engineering guide 09). Output channels and pooled channels are the
//! contiguous axis, so they are what gets vectorized.
//!
//! Zero padding is not materialized: each kernel loops only over the taps
//! that land inside the image. Gradients accumulate into their destination.
//! `fused` selects a contracted multiply-add (`fma_allowed`) over a separate
//! multiply and add (`strict`).
const std = @import("std");
const layout = @import("../core/layout.zig");
const Layout = layout.Layout;

/// Lanes per vector; a shorter last block is done one channel at a time.
const lanes = 8;

pub const Error = error{ Shape, Overflow };

/// The same stride, padding and dilation on both spatial axes.
pub const ConvOptions = struct { stride: usize = 1, padding: usize = 0, dilation: usize = 1 };

pub const PoolKind = enum { max, average };
/// Square windows over valid positions only: there is no pooling padding.
pub const PoolOptions = struct { kind: PoolKind = .max, size: usize, stride: usize };

/// The one place output sizes are computed, for forward and backward alike.
fn outputSize(input: usize, kernel: usize, stride: usize, padding: usize, dilation: usize) Error!usize {
    if (input == 0 or kernel == 0 or stride == 0 or dilation == 0) return error.Shape;
    const span = try std.math.add(usize, 1, try std.math.mul(usize, kernel - 1, dilation));
    const wide = try std.math.add(usize, input, try std.math.mul(usize, padding, 2));
    if (span > wide) return error.Shape;
    return (wide - span) / stride + 1;
}

pub const Conv = struct {
    n: usize,
    h: usize,
    w: usize,
    ci: usize,
    kh: usize,
    kw: usize,
    co: usize,
    oh: usize,
    ow: usize,
    o: ConvOptions,

    /// `x` is [n, h, w, ci] and `k` is [kh, kw, ci, co].
    pub fn init(x: Layout, k: Layout, o: ConvOptions) Error!Conv {
        if (x.rank != 4 or k.rank != 4 or x.d[3] != k.d[2] or k.d[2] == 0 or k.d[3] == 0) return error.Shape;
        return .{
            .n = x.d[0],
            .h = x.d[1],
            .w = x.d[2],
            .ci = x.d[3],
            .kh = k.d[0],
            .kw = k.d[1],
            .co = k.d[3],
            .oh = try outputSize(x.d[1], k.d[0], o.stride, o.padding, o.dilation),
            .ow = try outputSize(x.d[2], k.d[1], o.stride, o.padding, o.dilation),
            .o = o,
        };
    }

    pub fn shape(c: Conv) [4]usize {
        return .{ c.n, c.oh, c.ow, c.co };
    }
};

const Range = struct { lo: usize, hi: usize };

/// The k in [0, count) with 0 <= base + k * step - padding < size.
fn inside(base: usize, step: usize, padding: usize, size: usize, count: usize) Range {
    const lo = if (base >= padding) 0 else std.math.divCeil(usize, padding - base, step) catch unreachable;
    const end = size + padding;
    const hi = if (base >= end) 0 else std.math.divCeil(usize, end - base, step) catch unreachable;
    return .{ .lo = @min(lo, count), .hi = @min(hi, count) };
}

inline fn mulAdd(comptime fused: bool, comptime V: type, a: V, b: V, c: V) V {
    return if (fused) @mulAdd(V, a, b, c) else a * b + c;
}

/// y[n, oh, ow, co] = the cross-correlation of x with w. No filter flip.
pub fn conv(comptime fused: bool, c: Conv, x: []const f32, w: []const f32, y: []f32) void {
    var f: usize = 0;
    while (f + lanes <= c.co) : (f += lanes) convBlock(fused, lanes, f, c, x, w, y);
    while (f < c.co) : (f += 1) convBlock(fused, 1, f, c, x, w, y);
}

fn convBlock(comptime fused: bool, comptime L: usize, f: usize, c: Conv, x: []const f32, w: []const f32, y: []f32) void {
    const V = @Vector(L, f32);
    const s = c.o.stride;
    const p = c.o.padding;
    const d = c.o.dilation;
    for (0..c.n) |sample| {
        for (0..c.oh) |i| {
            const rows = inside(i * s, d, p, c.h, c.kh);
            for (0..c.ow) |j| {
                const cols = inside(j * s, d, p, c.w, c.kw);
                var acc: V = @splat(0);
                for (rows.lo..rows.hi) |r| {
                    const ih = i * s + r * d - p;
                    for (cols.lo..cols.hi) |q| {
                        const iw = j * s + q * d - p;
                        const pixel = x[((sample * c.h + ih) * c.w + iw) * c.ci ..][0..c.ci];
                        const taps = w[(r * c.kw + q) * c.ci * c.co + f ..];
                        for (pixel, 0..) |v, channel| {
                            const k: V = taps[channel * c.co ..][0..L].*;
                            acc = mulAdd(fused, V, @splat(v), k, acc);
                        }
                    }
                }
                y[((sample * c.oh + i) * c.ow + j) * c.co + f ..][0..L].* = acc;
            }
        }
    }
}

/// Adds to dw the gradient of the filter, from the input and the output
/// gradient g: the sum over every position that used a tap.
pub fn convWeightPull(comptime fused: bool, c: Conv, x: []const f32, g: []const f32, dw: []f32) void {
    var f: usize = 0;
    while (f + lanes <= c.co) : (f += lanes) weightBlock(fused, lanes, f, c, x, g, dw);
    while (f < c.co) : (f += 1) weightBlock(fused, 1, f, c, x, g, dw);
}

fn weightBlock(comptime fused: bool, comptime L: usize, f: usize, c: Conv, x: []const f32, g: []const f32, dw: []f32) void {
    const V = @Vector(L, f32);
    const s = c.o.stride;
    const p = c.o.padding;
    const d = c.o.dilation;
    for (0..c.n) |sample| {
        for (0..c.kh) |r| {
            const rows = inside(r * d, s, p, c.h, c.oh);
            for (0..c.kw) |q| {
                const cols = inside(q * d, s, p, c.w, c.ow);
                for (0..c.ci) |channel| {
                    const at = ((r * c.kw + q) * c.ci + channel) * c.co + f;
                    var acc: V = dw[at..][0..L].*;
                    for (rows.lo..rows.hi) |i| {
                        const ih = i * s + r * d - p;
                        for (cols.lo..cols.hi) |j| {
                            const iw = j * s + q * d - p;
                            const v = x[((sample * c.h + ih) * c.w + iw) * c.ci + channel];
                            const gv: V = g[((sample * c.oh + i) * c.ow + j) * c.co + f ..][0..L].*;
                            acc = mulAdd(fused, V, @splat(v), gv, acc);
                        }
                    }
                    dw[at..][0..L].* = acc;
                }
            }
        }
    }
}

/// Adds to dx the gradient of the input: the adjoint of `conv`, which adds
/// every window's contribution back onto the pixels it read.
pub fn convInputPull(comptime fused: bool, c: Conv, g: []const f32, w: []const f32, dx: []f32) void {
    const s = c.o.stride;
    const p = c.o.padding;
    const d = c.o.dilation;
    for (0..c.n) |sample| {
        for (0..c.oh) |i| {
            const rows = inside(i * s, d, p, c.h, c.kh);
            for (0..c.ow) |j| {
                const cols = inside(j * s, d, p, c.w, c.kw);
                const gv = g[((sample * c.oh + i) * c.ow + j) * c.co ..][0..c.co];
                for (rows.lo..rows.hi) |r| {
                    const ih = i * s + r * d - p;
                    for (cols.lo..cols.hi) |q| {
                        const iw = j * s + q * d - p;
                        const pixel = dx[((sample * c.h + ih) * c.w + iw) * c.ci ..][0..c.ci];
                        for (pixel, 0..) |*out, channel| {
                            const k = w[((r * c.kw + q) * c.ci + channel) * c.co ..][0..c.co];
                            var sum: f32 = 0;
                            for (k, gv) |a, b| sum = mulAdd(fused, f32, a, b, sum);
                            out.* += sum;
                        }
                    }
                }
            }
        }
    }
}

pub const Pool = struct {
    n: usize,
    h: usize,
    w: usize,
    c: usize,
    oh: usize,
    ow: usize,
    o: PoolOptions,

    /// `x` is [n, h, w, c].
    pub fn init(x: Layout, o: PoolOptions) Error!Pool {
        if (x.rank != 4 or x.d[3] == 0) return error.Shape;
        return .{
            .n = x.d[0],
            .h = x.d[1],
            .w = x.d[2],
            .c = x.d[3],
            .oh = try outputSize(x.d[1], o.size, o.stride, 0, 1),
            .ow = try outputSize(x.d[2], o.size, o.stride, 0, 1),
            .o = o,
        };
    }

    pub fn shape(p: Pool) [4]usize {
        return .{ p.n, p.oh, p.ow, p.c };
    }

    /// Start of the input pixel at tap t of the window at (i, j).
    fn tap(p: Pool, sample: usize, i: usize, j: usize, t: usize) usize {
        const row = i * p.o.stride + t / p.o.size;
        const col = j * p.o.stride + t % p.o.size;
        return ((sample * p.h + row) * p.w + col) * p.c;
    }
};

pub fn pool(p: Pool, x: []const f32, y: []f32) void {
    var f: usize = 0;
    while (f + lanes <= p.c) : (f += lanes) poolBlock(lanes, f, p, x, y);
    while (f < p.c) : (f += 1) poolBlock(1, f, p, x, y);
}

/// The window's maximum or sum for L channels starting at f.
inline fn reduce(comptime L: usize, comptime kind: PoolKind, f: usize, p: Pool, x: []const f32, sample: usize, i: usize, j: usize) @Vector(L, f32) {
    var acc: @Vector(L, f32) = x[p.tap(sample, i, j, 0) + f ..][0..L].*;
    for (1..p.o.size * p.o.size) |t| {
        const v: @Vector(L, f32) = x[p.tap(sample, i, j, t) + f ..][0..L].*;
        acc = if (kind == .max) @max(acc, v) else acc + v;
    }
    return acc;
}

fn poolBlock(comptime L: usize, f: usize, p: Pool, x: []const f32, y: []f32) void {
    const area: @Vector(L, f32) = @splat(@floatFromInt(p.o.size * p.o.size));
    for (0..p.n) |sample| {
        for (0..p.oh) |i| {
            for (0..p.ow) |j| {
                const out = y[((sample * p.oh + i) * p.ow + j) * p.c + f ..][0..L];
                out.* = switch (p.o.kind) {
                    .max => reduce(L, .max, f, p, x, sample, i, j),
                    .average => reduce(L, .average, f, p, x, sample, i, j) / area,
                };
            }
        }
    }
}

/// Adds to dx the pooling gradient. For max pooling the whole gradient of a
/// window goes to its first maximum in row-major order, recomputed from x;
/// for average pooling every tap gets an equal share.
pub fn poolPull(p: Pool, x: []const f32, g: []const f32, dx: []f32) void {
    var f: usize = 0;
    while (f + lanes <= p.c) : (f += lanes) pullBlock(lanes, f, p, x, g, dx);
    while (f < p.c) : (f += 1) pullBlock(1, f, p, x, g, dx);
}

fn pullBlock(comptime L: usize, f: usize, p: Pool, x: []const f32, g: []const f32, dx: []f32) void {
    const V = @Vector(L, f32);
    const zero: V = @splat(0);
    const area: V = @splat(@floatFromInt(p.o.size * p.o.size));
    for (0..p.n) |sample| {
        for (0..p.oh) |i| {
            for (0..p.ow) |j| {
                const gv: V = g[((sample * p.oh + i) * p.ow + j) * p.c + f ..][0..L].*;
                switch (p.o.kind) {
                    .average => for (0..p.o.size * p.o.size) |t| {
                        const at = p.tap(sample, i, j, t) + f;
                        dx[at..][0..L].* = @as(V, dx[at..][0..L].*) + gv / area;
                    },
                    .max => {
                        const best = reduce(L, .max, f, p, x, sample, i, j);
                        var left = gv;
                        for (0..p.o.size * p.o.size) |t| {
                            const at = p.tap(sample, i, j, t) + f;
                            const hit = @as(V, x[at..][0..L].*) == best;
                            dx[at..][0..L].* = @as(V, dx[at..][0..L].*) + @select(f32, hit, left, zero);
                            left = @select(f32, hit, zero, left);
                        }
                    },
                }
            }
        }
    }
}

const T = std.testing;

fn dims(shape: []const usize) Layout {
    return Layout.dense(shape) catch unreachable;
}

fn pattern(buf: []f32, step: usize, mod: usize, scale: f32) void {
    for (buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * step) % mod)) * scale - scale * @as(f32, @floatFromInt(mod / 2));
}

fn dot(a: []const f32, b: []const f32) f64 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += @as(f64, x) * y;
    return sum;
}

test "output sizes, including stride, padding and dilation" {
    const Case = struct { in: usize, k: usize, s: usize, p: usize, d: usize, out: usize };
    for ([_]Case{
        .{ .in = 28, .k = 5, .s = 1, .p = 2, .d = 1, .out = 28 },
        .{ .in = 28, .k = 5, .s = 1, .p = 0, .d = 1, .out = 24 },
        .{ .in = 28, .k = 5, .s = 2, .p = 2, .d = 1, .out = 14 },
        .{ .in = 28, .k = 3, .s = 1, .p = 2, .d = 2, .out = 28 },
        .{ .in = 5, .k = 2, .s = 2, .p = 1, .d = 2, .out = 3 },
    }) |c| try T.expectEqual(c.out, try outputSize(c.in, c.k, c.s, c.p, c.d));
    try T.expectError(error.Shape, outputSize(3, 5, 1, 0, 1));
    try T.expectError(error.Shape, outputSize(3, 2, 0, 0, 1));
    try T.expectError(error.Overflow, outputSize(3, 2, 1, std.math.maxInt(usize), 1));
}

// Every value here is a small dyadic number, so f32 is exact and each check
// can ask for equality.
test "convolution matches explicit unfolding, and both pulls are its adjoints" {
    const Case = struct { h: usize, w: usize, ci: usize, kh: usize, kw: usize, co: usize, o: ConvOptions };
    for ([_]Case{
        .{ .h = 5, .w = 5, .ci = 2, .kh = 2, .kw = 2, .co = 3, .o = .{ .stride = 2, .padding = 1, .dilation = 2 } },
        .{ .h = 6, .w = 4, .ci = 1, .kh = 3, .kw = 2, .co = 11, .o = .{ .padding = 2 } },
        .{ .h = 4, .w = 7, .ci = 3, .kh = 1, .kw = 3, .co = 8, .o = .{ .stride = 3 } },
        // Padding wider than the filter: some windows see no pixel at all.
        .{ .h = 2, .w = 2, .ci = 1, .kh = 2, .kw = 2, .co = 1, .o = .{ .padding = 3 } },
    }) |case| {
        const c = try Conv.init(dims(&.{ 2, case.h, case.w, case.ci }), dims(&.{ case.kh, case.kw, case.ci, case.co }), case.o);
        const nx = 2 * case.h * case.w * case.ci;
        const nw = case.kh * case.kw * case.ci * case.co;
        const ny = 2 * c.oh * c.ow * c.co;
        const a = T.allocator;
        const x = try a.alloc(f32, nx);
        defer a.free(x);
        const w = try a.alloc(f32, nw);
        defer a.free(w);
        const g = try a.alloc(f32, ny);
        defer a.free(g);
        const y = try a.alloc(f32, ny);
        defer a.free(y);
        const dx = try a.alloc(f32, nx);
        defer a.free(dx);
        const dw = try a.alloc(f32, nw);
        defer a.free(dw);
        pattern(x, 5, 13, 0.0625);
        pattern(w, 3, 11, 0.125);
        pattern(g, 1, 7, 0.125);
        inline for (.{ false, true }) |fused| {
            conv(fused, c, x, w, y);
            // The oracle gathers each patch with its own index arithmetic.
            for (0..2) |n| for (0..c.oh) |i| for (0..c.ow) |j| for (0..c.co) |f| {
                var want: f64 = 0;
                for (0..c.kh) |r| for (0..c.kw) |q| for (0..c.ci) |ch| {
                    const ih = @as(isize, @intCast(i * case.o.stride + r * case.o.dilation)) - @as(isize, @intCast(case.o.padding));
                    const iw = @as(isize, @intCast(j * case.o.stride + q * case.o.dilation)) - @as(isize, @intCast(case.o.padding));
                    if (ih < 0 or iw < 0 or ih >= case.h or iw >= case.w) continue;
                    const px = x[((n * case.h + @as(usize, @intCast(ih))) * case.w + @as(usize, @intCast(iw))) * case.ci + ch];
                    want += @as(f64, px) * w[((r * c.kw + q) * c.ci + ch) * c.co + f];
                };
                try T.expectEqual(want, @as(f64, y[((n * c.oh + i) * c.ow + j) * c.co + f]));
            };
            @memset(dx, 0);
            @memset(dw, 0);
            convInputPull(fused, c, g, w, dx);
            convWeightPull(fused, c, x, g, dw);
            // <conv(x, w), g> = <x, dx> = <w, dw> for a bilinear operator.
            try T.expectEqual(dot(y, g), dot(x, dx));
            try T.expectEqual(dot(y, g), dot(w, dw));
        }
        // A second pull adds to the first.
        const once = try a.dupe(f32, dw);
        defer a.free(once);
        convWeightPull(true, c, x, g, dw);
        for (once, dw) |p, q| try T.expectEqual(2 * p, q);
    }
}

test "asymmetric filter: orientation and overlapping input gradients" {
    const c = try Conv.init(dims(&.{ 1, 3, 3, 1 }), dims(&.{ 2, 2, 1, 1 }), .{});
    const w = [_]f32{ 1, 2, 3, 4 };
    var y: [4]f32 = undefined;
    conv(true, c, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, &w, &y);
    try T.expectEqualSlices(f32, &.{ 37, 47, 67, 77 }, &y);
    var dx: [9]f32 = @splat(0);
    convInputPull(true, c, &.{ 1, 1, 1, 1 }, &w, &dx);
    try T.expectEqualSlices(f32, &.{ 1, 3, 2, 4, 10, 6, 3, 7, 4 }, &dx);
}

test "pooling: overlapping winners, first tie, and average shares" {
    const x = [_]f32{ 1, 2, 3, 4, 9, 5, 6, 7, 8 };
    var y: [4]f32 = undefined;
    var dx: [9]f32 = @splat(0);
    const max = try Pool.init(dims(&.{ 1, 3, 3, 1 }), .{ .size = 2, .stride = 1 });
    pool(max, &x, &y);
    try T.expectEqualSlices(f32, &.{ 9, 9, 9, 9 }, &y);
    poolPull(max, &x, &.{ 1, 2, 3, 4 }, &dx);
    try T.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 10, 0, 0, 0, 0 }, &dx);

    const tie = try Pool.init(dims(&.{ 1, 2, 2, 1 }), .{ .size = 2, .stride = 2 });
    var four: [4]f32 = @splat(0);
    poolPull(tie, &.{ 3, 3, 1, 2 }, &.{7}, &four);
    try T.expectEqualSlices(f32, &.{ 7, 0, 0, 0 }, &four);

    const avg = try Pool.init(dims(&.{ 1, 3, 3, 1 }), .{ .kind = .average, .size = 2, .stride = 1 });
    pool(avg, &x, &y);
    try T.expectEqualSlices(f32, &.{ 4, 4.75, 6.5, 7.25 }, &y);
    @memset(&dx, 0);
    poolPull(avg, &x, &.{ 1, 1, 1, 1 }, &dx);
    try T.expectEqualSlices(f32, &.{ 0.25, 0.5, 0.25, 0.5, 1, 0.5, 0.25, 0.5, 0.25 }, &dx);
}

test "pooling keeps channels apart, in vector blocks and in the tail" {
    const a = T.allocator;
    for ([_]PoolKind{ .max, .average }) |kind| {
        const p = try Pool.init(dims(&.{ 2, 4, 6, 11 }), .{ .kind = kind, .size = 2, .stride = 2 });
        const x = try a.alloc(f32, 2 * 4 * 6 * 11);
        defer a.free(x);
        pattern(x, 7, 31, 0.25);
        var y: [2 * 2 * 3 * 11]f32 = undefined;
        pool(p, x, &y);
        for (0..2) |n| for (0..2) |i| for (0..3) |j| for (0..11) |ch| {
            var want: f32 = if (kind == .max) -std.math.inf(f32) else 0;
            for (0..2) |r| for (0..2) |q| {
                const v = x[((n * 4 + i * 2 + r) * 6 + j * 2 + q) * 11 + ch];
                want = if (kind == .max) @max(want, v) else want + v / 4;
            };
            try T.expectEqual(want, y[((n * 2 + i) * 3 + j) * 11 + ch]);
        };
    }
}
