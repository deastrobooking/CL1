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
const gemm = @import("gemm.zig");
const Layout = layout.Layout;

/// Lanes per vector; a shorter last block is done one channel at a time.
const lanes = 8;

pub const Error = error{ Shape, Overflow };

/// Shared stride. A temporal kernel can pad the past and future independently.
/// `padding` and `dilation` apply to both axes unless the width is given its
/// own, as a temporal kernel of width one needs.
pub const ConvOptions = struct {
    stride: usize = 1,
    padding: usize = 0,
    dilation: usize = 1,
    padding_bottom: ?usize = null,
    padding_w: ?usize = null,
    dilation_w: ?usize = null,

    pub fn padW(o: ConvOptions) usize {
        return o.padding_w orelse o.padding;
    }
    pub fn dilW(o: ConvOptions) usize {
        return o.dilation_w orelse o.dilation;
    }
};

pub const PoolKind = enum { max, average };
/// Square windows over valid positions only: there is no pooling padding.
pub const PoolOptions = struct { kind: PoolKind = .max, size: usize, stride: usize };

/// The one place output sizes are computed, for forward and backward alike.
fn outputSize(input: usize, kernel: usize, stride: usize, padding: usize, after: usize, dilation: usize) Error!usize {
    if (input == 0 or kernel == 0 or stride == 0 or dilation == 0) return error.Shape;
    const span = try std.math.add(usize, 1, try std.math.mul(usize, kernel - 1, dilation));
    const wide = try std.math.add(usize, input, try std.math.add(usize, padding, after));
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
            .oh = try outputSize(x.d[1], k.d[0], o.stride, o.padding, o.padding_bottom orelse o.padding, o.dilation),
            .ow = try outputSize(x.d[2], k.d[1], o.stride, o.padW(), o.padW(), o.dilW()),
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
    const pw = c.o.padW();
    const dw_ = c.o.dilW();
    for (0..c.n) |sample| {
        for (0..c.oh) |i| {
            const rows = inside(i * s, d, p, c.h, c.kh);
            for (0..c.ow) |j| {
                const cols = inside(j * s, dw_, pw, c.w, c.kw);
                var acc: V = @splat(0);
                for (rows.lo..rows.hi) |r| {
                    const ih = i * s + r * d - p;
                    for (cols.lo..cols.hi) |q| {
                        const iw = j * s + q * dw_ - pw;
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
    const pw = c.o.padW();
    const dw_ = c.o.dilW();
    for (0..c.n) |sample| {
        for (0..c.kh) |r| {
            const rows = inside(r * d, s, p, c.h, c.oh);
            for (0..c.kw) |q| {
                const cols = inside(q * dw_, s, pw, c.w, c.ow);
                for (0..c.ci) |channel| {
                    const at = ((r * c.kw + q) * c.ci + channel) * c.co + f;
                    var acc: V = dw[at..][0..L].*;
                    for (rows.lo..rows.hi) |i| {
                        const ih = i * s + r * d - p;
                        for (cols.lo..cols.hi) |j| {
                            const iw = j * s + q * dw_ - pw;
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
    const pw = c.o.padW();
    const dw_ = c.o.dilW();
    for (0..c.n) |sample| {
        for (0..c.oh) |i| {
            const rows = inside(i * s, d, p, c.h, c.kh);
            for (0..c.ow) |j| {
                const cols = inside(j * s, dw_, pw, c.w, c.kw);
                const gv = g[((sample * c.oh + i) * c.ow + j) * c.co ..][0..c.co];
                for (rows.lo..rows.hi) |r| {
                    const ih = i * s + r * d - p;
                    for (cols.lo..cols.hi) |q| {
                        const iw = j * s + q * dw_ - pw;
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

// The matrix route: one patch row per output position, so a convolution and
// both its pullbacks are packed products (guide 05), threaded by the team.
// Under `fma_allowed` it replaces the direct kernels when there are many
// input channels, where those loop one scalar at a time.

/// Whether a `fma_allowed` convolution takes the matrix route.
pub fn useMatrix(c: Conv) bool {
    return c.ci >= 8;
}

/// Patch rows aimed for in one product.
const rows_per_product = 4096;

fn imagesPerProduct(c: Conv) usize {
    return @max(1, @min(c.n, rows_per_product / (c.oh * c.ow)));
}

/// Upper bound, in f32 elements, on what the matrix route takes from scratch.
pub fn matrixScratch(c: Conv) !usize {
    const rows = imagesPerProduct(c) * c.oh * c.ow;
    const k = c.kh * c.kw * c.ci;
    const slack = 8 * 16;
    return 3 * rows * k + k * c.co + slack +
        try gemm.packedLen(k, c.co) + try gemm.packedLen(rows, c.co) + try gemm.packedLen(c.co, k);
}

const Copy = struct { c: Conv, first: usize, count: usize, from: []const f32, to: []f32 };

/// Rows [lo, hi) of col[rows, kh*kw*ci], the patches of `count` images
/// starting at `first`.
fn gatherRows(a: Copy, lo: usize, hi: usize) void {
    const c = a.c;
    const s = c.o.stride;
    const d = c.o.dilation;
    const pad = c.o.padding;
    const pad_w = c.o.padW();
    const d_w = c.o.dilW();
    var at = lo * c.kh * c.kw * c.ci;
    for (lo..hi) |row| {
        const sample = a.first + row / (c.oh * c.ow);
        const i = row / c.ow % c.oh;
        const j = row % c.ow;
        for (0..c.kh) |r| {
            const ih = i * s + r * d;
            for (0..c.kw) |q| {
                const iw = j * s + q * d_w;
                const to = a.to[at..][0..c.ci];
                if (ih >= pad and ih - pad < c.h and iw >= pad_w and iw - pad_w < c.w) {
                    @memcpy(to, a.from[((sample * c.h + ih - pad) * c.w + iw - pad_w) * c.ci ..][0..c.ci]);
                } else @memset(to, 0);
                at += c.ci;
            }
        }
    }
}

fn gather(team: ?*gemm.Team, c: Conv, first: usize, count: usize, x: []const f32, col: []f32) void {
    const rows = count * c.oh * c.ow;
    gemm.forRange(team, rows, rows * c.kh * c.kw * c.ci, Copy{ .c = c, .first = first, .count = count, .from = x, .to = col }, gatherRows);
}

/// The adjoint of `gather`, for input rows [lo, hi) counted across the
/// images: adds back every patch element read from them. Each pixel receives
/// its terms in the order of the patch rows, whatever the split.
fn scatterRows(a: Copy, lo: usize, hi: usize) void {
    const c = a.c;
    const s = c.o.stride;
    const d = c.o.dilation;
    const pad = c.o.padding;
    const pad_w = c.o.padW();
    const d_w = c.o.dilW();
    const k = c.kh * c.kw * c.ci;
    for (lo..hi) |unit| {
        const image = unit / c.h;
        const ih = unit % c.h + pad;
        const pixels = a.to[(a.first + image) * c.h * c.w * c.ci + unit % c.h * c.w * c.ci ..][0 .. c.w * c.ci];
        // A later filter row means an earlier patch, so rows run backwards.
        var r = c.kh;
        while (r > 0) {
            r -= 1;
            if (ih < r * d or (ih - r * d) % s != 0) continue;
            const i = (ih - r * d) / s;
            if (i >= c.oh) continue;
            for (0..c.ow) |j| {
                const patch = a.from[((image * c.oh + i) * c.ow + j) * k + r * c.kw * c.ci ..][0 .. c.kw * c.ci];
                for (0..c.kw) |q| {
                    const iw = j * s + q * d_w;
                    if (iw < pad_w or iw - pad_w >= c.w) continue;
                    for (pixels[(iw - pad_w) * c.ci ..][0..c.ci], patch[q * c.ci ..][0..c.ci]) |*o, v| o.* += v;
                }
            }
        }
    }
}

fn scatter(team: ?*gemm.Team, c: Conv, first: usize, count: usize, col: []const f32, dx: []f32) void {
    gemm.forRange(team, count * c.h, col.len, Copy{ .c = c, .first = first, .count = count, .from = col, .to = dx }, scatterRows);
}

const Flip = struct { src: []const f32, rows: usize, cols: usize, dst: []f32 };

/// Columns [lo, hi) of src[rows, cols] become rows of dst[cols, rows].
fn flipColumns(f: Flip, lo: usize, hi: usize) void {
    var top: usize = 0;
    while (top < f.rows) : (top += 64) {
        const bottom = @min(top + 64, f.rows);
        for (lo..hi) |j| {
            for (top..bottom) |i| f.dst[j * f.rows + i] = f.src[i * f.cols + j];
        }
    }
}

pub fn convMatrix(gpa: std.mem.Allocator, team: ?*gemm.Team, c: Conv, x: []const f32, w: []const f32, y: []f32) !void {
    const k = c.kh * c.kw * c.ci;
    const per = c.oh * c.ow;
    const col = try gpa.alloc(f32, imagesPerProduct(c) * per * k);
    defer gpa.free(col);
    var first: usize = 0;
    while (first < c.n) {
        const count = @min(imagesPerProduct(c), c.n - first);
        const m = count * per;
        gather(team, c, first, count, x, col[0 .. m * k]);
        try gemm.mul(gpa, team, .{ .m = m, .k = k, .n = c.co }, col[0 .. m * k], w, y[first * per * c.co ..][0 .. m * c.co], false);
        first += count;
    }
}

/// Accumulates the input gradient, the filter gradient, or both.
pub fn convMatrixPull(gpa: std.mem.Allocator, team: ?*gemm.Team, c: Conv, x: []const f32, w: []const f32, g: []const f32, dx: ?[]f32, dw: ?[]f32) !void {
    const k = c.kh * c.kw * c.ci;
    const per = c.oh * c.ow;
    const most = imagesPerProduct(c) * per;
    var first: usize = 0;
    if (dw) |d| {
        const col = try gpa.alloc(f32, most * k);
        defer gpa.free(col);
        const flipped = try gpa.alloc(f32, most * k);
        defer gpa.free(flipped);
        while (first < c.n) {
            const count = @min(imagesPerProduct(c), c.n - first);
            const m = count * per;
            gather(team, c, first, count, x, col[0 .. m * k]);
            gemm.forRange(team, k, m * k, Flip{ .src = col[0 .. m * k], .rows = m, .cols = k, .dst = flipped[0 .. m * k] }, flipColumns);
            try gemm.mul(gpa, team, .{ .m = k, .k = m, .n = c.co }, flipped[0 .. m * k], g[first * per * c.co ..][0 .. m * c.co], d, true);
            first += count;
        }
    }
    if (dx) |d| {
        const wt = try gpa.alloc(f32, k * c.co);
        defer gpa.free(wt);
        gemm.transpose(w, k, c.co, wt);
        const col = try gpa.alloc(f32, most * k);
        defer gpa.free(col);
        first = 0;
        while (first < c.n) {
            const count = @min(imagesPerProduct(c), c.n - first);
            const m = count * per;
            try gemm.mul(gpa, team, .{ .m = m, .k = c.co, .n = k }, g[first * per * c.co ..][0 .. m * c.co], wt, col[0 .. m * k], false);
            scatter(team, c, first, count, col[0 .. m * k], d);
            first += count;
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
            .oh = try outputSize(x.d[1], o.size, o.stride, 0, 0, 1),
            .ow = try outputSize(x.d[2], o.size, o.stride, 0, 0, 1),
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

/// Convolution, channel bias, 2x2 max pooling and ReLU as one kernel
/// (the high-performance CNN guide). Outputs are computed in 2x4 tiles of
/// eight channels, so each tile holds two whole pooling windows, and the raw
/// feature map is never stored. Each window keeps one byte per channel naming
/// the tap that won, which is all the backward pass needs besides its output.
///
/// The bits equal those of `conv`, a broadcast add, `pool` and relu run one
/// after another: the tap order, the point where the bias is added and the
/// first-winner rule are the same.
pub const ConvPool = struct {
    c: Conv,

    const V = @Vector(lanes, f32);
    const Id = @Vector(lanes, u8);

    /// Null unless the channel count and the output grid fit the tiles.
    pub fn init(c: Conv) ?ConvPool {
        if (c.co % lanes != 0 or c.oh % 2 != 0 or c.ow % 4 != 0) return null;
        // The tiled kernel takes one padding and dilation for both axes.
        if ((c.o.padding_bottom orelse c.o.padding) != c.o.padding) return null;
        if (c.o.padW() != c.o.padding or c.o.dilW() != c.o.dilation) return null;
        return .{ .c = c };
    }

    /// [n, ph, pw, co].
    pub fn shape(p: ConvPool) [4]usize {
        return .{ p.c.n, p.c.oh / 2, p.c.ow / 2, p.c.co };
    }

    pub fn outputs(p: ConvPool) usize {
        return p.c.n * (p.c.oh / 2) * (p.c.ow / 2) * p.c.co;
    }

    /// Elements of the zero-padded copy of one image.
    pub fn tileLen(p: ConvPool) usize {
        return (p.c.h + 2 * p.c.o.padding) * (p.c.w + 2 * p.c.o.padding) * p.c.ci;
    }

    /// Elements of one image's reconstructed feature-map gradient.
    pub fn gradLen(p: ConvPool) usize {
        return p.c.oh * p.c.ow * p.c.co;
    }

    fn pad(p: ConvPool, sample: usize, x: []const f32, tile: []f32) void {
        const c = p.c;
        const row = c.w * c.ci;
        const wide = (c.w + 2 * c.o.padding) * c.ci;
        @memset(tile, 0);
        for (0..c.h) |r| {
            const to = (r + c.o.padding) * wide + c.o.padding * c.ci;
            @memcpy(tile[to..][0..row], x[(sample * c.h + r) * row ..][0..row]);
        }
    }

    /// `winners` is null when no backward pass will follow.
    pub fn forward(p: ConvPool, comptime fused: bool, x: []const f32, w: []const f32, bias: []const f32, out: []f32, winners: ?[]u8, tile: []f32) void {
        const c = p.c;
        const s = c.o.stride;
        const d = c.o.dilation;
        const wide = c.w + 2 * c.o.padding;
        const down = s * wide * c.ci;
        const right = s * c.ci;
        const pw = c.ow / 2;
        for (0..c.n) |sample| {
            p.pad(sample, x, tile);
            for (0..c.oh / 2) |u| {
                for (0..c.ow / 4) |v| {
                    var f: usize = 0;
                    while (f < c.co) : (f += lanes) {
                        var acc: [8]V = @splat(@splat(0));
                        for (0..c.kh) |r| {
                            for (0..c.kw) |q| {
                                for (0..c.ci) |channel| {
                                    const k: V = w[((r * c.kw + q) * c.ci + channel) * c.co + f ..][0..lanes].*;
                                    const base = ((2 * u * s + r * d) * wide + 4 * v * s + q * d) * c.ci + channel;
                                    inline for (0..8) |t| {
                                        const pixel: V = @splat(tile[base + (t / 4) * down + (t % 4) * right]);
                                        acc[t] = mulAdd(fused, V, pixel, k, acc[t]);
                                    }
                                }
                            }
                        }
                        const shift: V = bias[f..][0..lanes].*;
                        inline for (0..2) |half| {
                            var best = acc[2 * half] + shift;
                            var id: Id = @splat(0);
                            inline for (.{ 1, 4, 5 }, 1..) |offset, tap| {
                                const next = acc[2 * half + offset] + shift;
                                const gt = next > best;
                                best = @select(f32, gt, next, best);
                                id = @select(u8, gt, @as(Id, @splat(tap)), id);
                            }
                            const at = ((sample * (c.oh / 2) + u) * pw + 2 * v + half) * c.co + f;
                            const zero: V = @splat(0);
                            out[at..][0..lanes].* = @select(f32, best > zero, best, zero);
                            if (winners) |ids| ids[at..][0..lanes].* = id;
                        }
                    }
                }
            }
        }
    }

    /// Adds the filter and bias gradients, from the gradient `dp` of the
    /// pooled output. One image's feature-map gradient is rebuilt at a time.
    pub fn backward(p: ConvPool, comptime fused: bool, x: []const f32, out: []const f32, winners: []const u8, dp: []const f32, dw: ?[]f32, db: ?[]f32, tile: []f32, grad: []f32) void {
        const c = p.c;
        const ph = c.oh / 2;
        const pw = c.ow / 2;
        const zero: V = @splat(0);
        for (0..c.n) |sample| {
            // The windows are disjoint and cover the map, so every element is
            // written and nothing needs to be cleared first.
            for (0..ph) |i| {
                for (0..pw) |j| {
                    var f: usize = 0;
                    while (f < c.co) : (f += lanes) {
                        const at = ((sample * ph + i) * pw + j) * c.co + f;
                        const active = @as(V, out[at..][0..lanes].*) > zero;
                        const id: Id = winners[at..][0..lanes].*;
                        const g: V = dp[at..][0..lanes].*;
                        const routed = @select(f32, active, g, zero);
                        inline for (0..4) |tap| {
                            const to = ((2 * i + tap / 2) * c.ow + 2 * j + tap % 2) * c.co + f;
                            grad[to..][0..lanes].* = @select(f32, id == @as(Id, @splat(tap)), routed, zero);
                        }
                    }
                }
            }
            if (dw) |d| {
                p.pad(sample, x, tile);
                for (0..c.kh) |r| {
                    var f: usize = 0;
                    while (f < c.co) : (f += lanes) {
                        for (0..c.ci) |channel| {
                            var q: usize = 0;
                            while (q < c.kw) {
                                // Adjacent filter columns share each gradient load.
                                const width = @min(c.kw - q, 5);
                                switch (width) {
                                    inline 1...5 => |count| p.columns(fused, count, r, q, channel, f, tile, grad, d),
                                    else => unreachable,
                                }
                                q += width;
                            }
                        }
                    }
                }
            }
            if (db) |d| {
                for (0..c.oh * c.ow) |position| {
                    const g = grad[position * c.co ..][0..c.co];
                    for (d, g) |*sum, value| sum.* += value;
                }
            }
        }
    }

    fn columns(p: ConvPool, comptime fused: bool, comptime count: usize, r: usize, q: usize, channel: usize, f: usize, tile: []const f32, grad: []const f32, dw: []f32) void {
        const c = p.c;
        const s = c.o.stride;
        const d = c.o.dilation;
        const wide = c.w + 2 * c.o.padding;
        var acc: [count]V = undefined;
        inline for (0..count) |t| acc[t] = dw[((r * c.kw + q + t) * c.ci + channel) * c.co + f ..][0..lanes].*;
        for (0..c.oh) |i| {
            for (0..c.ow) |j| {
                const g: V = grad[(i * c.ow + j) * c.co + f ..][0..lanes].*;
                const base = ((i * s + r * d) * wide + j * s + q * d) * c.ci + channel;
                inline for (0..count) |t| {
                    const pixel: V = @splat(tile[base + t * d * c.ci]);
                    acc[t] = mulAdd(fused, V, pixel, g, acc[t]);
                }
            }
        }
        inline for (0..count) |t| dw[((r * c.kw + q + t) * c.ci + channel) * c.co + f ..][0..lanes].* = acc[t];
    }
};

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
    }) |c| try T.expectEqual(c.out, try outputSize(c.in, c.k, c.s, c.p, c.p, c.d));
    try T.expectError(error.Shape, outputSize(3, 5, 1, 0, 0, 1));
    try T.expectError(error.Shape, outputSize(3, 2, 0, 0, 0, 1));
    try T.expectError(error.Overflow, outputSize(3, 2, 1, std.math.maxInt(usize), 0, 1));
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

// The unfused kernels, one after another, are the oracle.
test "fused convolution and pooling equals the separate kernels bit for bit" {
    const Case = struct { h: usize, w: usize, ci: usize, kh: usize, kw: usize, co: usize, o: ConvOptions };
    const a = T.allocator;
    for ([_]Case{
        .{ .h = 4, .w = 8, .ci = 1, .kh = 3, .kw = 3, .co = 8, .o = .{ .padding = 1 } },
        // Two channel blocks, several input channels, more than five columns.
        .{ .h = 6, .w = 8, .ci = 3, .kh = 1, .kw = 7, .co = 16, .o = .{ .padding = 3 } },
        .{ .h = 7, .w = 13, .ci = 2, .kh = 3, .kw = 2, .co = 8, .o = .{ .stride = 2, .padding = 2, .dilation = 2 } },
    }) |case| {
        const conv_shape = try Conv.init(dims(&.{ 3, case.h, case.w, case.ci }), dims(&.{ case.kh, case.kw, case.ci, case.co }), case.o);
        const p = ConvPool.init(conv_shape).?;
        const c = p.c;
        const pooled = try Pool.init(dims(&c.shape()), .{ .size = 2, .stride = 2 });
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const m = arena.allocator();
        const nx = 3 * case.h * case.w * case.ci;
        const nw = case.kh * case.kw * case.ci * case.co;
        const x = try m.alloc(f32, nx);
        const w = try m.alloc(f32, nw);
        const bias = try m.alloc(f32, case.co);
        const dp = try m.alloc(f32, p.outputs());
        var prng = std.Random.DefaultPrng.init(case.co * 31 + case.h);
        const r = prng.random();
        for (x) |*v| v.* = r.floatNorm(f32);
        // One image of zeros: every window ties, at positive, zero and
        // negative biases.
        @memset(x[0 .. nx / 3], 0);
        for (w) |*v| v.* = r.floatNorm(f32);
        for (bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 3)) - 1;
        for (dp) |*v| v.* = r.floatNorm(f32);

        inline for (.{ false, true }) |fused| {
            const ny = 3 * c.oh * c.ow * c.co;
            const y = try m.alloc(f32, ny);
            conv(fused, c, x, w, y);
            for (y, 0..) |*v, i| v.* += bias[i % c.co];
            const want = try m.alloc(f32, p.outputs());
            pool(pooled, y, want);
            for (want) |*v| v.* = if (v.* > 0) v.* else 0;
            const gated = try m.dupe(f32, dp);
            for (gated, want) |*g, v| g.* = if (v > 0) g.* else 0;
            const dy = try m.alloc(f32, ny);
            @memset(dy, 0);
            poolPull(pooled, y, gated, dy);
            const dw = try m.alloc(f32, nw);
            const db = try m.alloc(f32, case.co);
            @memset(dw, 0);
            @memset(db, 0);
            convWeightPull(fused, c, x, dy, dw);
            for (dy, 0..) |g, i| db[i % c.co] += g;

            const tile = try m.alloc(f32, p.tileLen());
            const grad = try m.alloc(f32, p.gradLen());
            const out = try m.alloc(f32, p.outputs());
            const winners = try m.alloc(u8, p.outputs());
            const got_w = try m.alloc(f32, nw);
            const got_b = try m.alloc(f32, case.co);
            @memset(got_w, 0);
            @memset(got_b, 0);
            p.forward(fused, x, w, bias, out, winners, tile);
            try T.expectEqualSlices(f32, want, out);
            p.backward(fused, x, out, winners, dp, got_w, got_b, tile, grad);
            try T.expectEqualSlices(f32, dw, got_w);
            try T.expectEqualSlices(f32, db, got_b);
            // Without a backward pass nothing is recorded, same output.
            p.forward(fused, x, w, bias, out, null, tile);
            try T.expectEqualSlices(f32, want, out);
        }
    }
}

test "the bias is added before the winner is chosen" {
    // Raw values 0 and 1 both round to 2^24 once biased: the first must win.
    const c = try Conv.init(dims(&.{ 1, 2, 4, 1 }), dims(&.{ 1, 1, 1, 8 }), .{});
    const p = ConvPool.init(c).?;
    const x = [_]f32{ 0, 1, 0, 0, 0, 0, 0, 0 };
    var out: [16]f32 = undefined;
    var ids: [16]u8 = undefined;
    var tile: [8]f32 = undefined;
    p.forward(true, &x, &@as([8]f32, @splat(1)), &@as([8]f32, @splat(1 << 24)), &out, &ids, &tile);
    try T.expectEqual(@as(f32, 1 << 24), out[0]);
    try T.expectEqual(@as(u8, 0), ids[0]);
}

test "shapes the tiles cannot cover are not fused" {
    const odd = try Conv.init(dims(&.{ 1, 3, 8, 1 }), dims(&.{ 1, 1, 1, 8 }), .{});
    const narrow = try Conv.init(dims(&.{ 1, 4, 6, 1 }), dims(&.{ 1, 1, 1, 8 }), .{});
    const channels = try Conv.init(dims(&.{ 1, 4, 8, 1 }), dims(&.{ 1, 1, 1, 6 }), .{});
    for ([_]Conv{ odd, narrow, channels }) |c| try T.expect(ConvPool.init(c) == null);
}

// Small dyadic values keep every partial sum exact, so the matrix route must
// give the very same results as the direct kernels in any summation order.
test "scatter adds each pixel's terms in patch order" {
    const a = T.allocator;
    const c = try Conv.init(dims(&.{ 3, 7, 6, 2 }), dims(&.{ 3, 3, 2, 1 }), .{ .padding = 1 });
    const k = c.kh * c.kw * c.ci;
    const col = try a.alloc(f32, c.n * c.oh * c.ow * k);
    defer a.free(col);
    var prng = std.Random.DefaultPrng.init(9);
    // Magnitudes far enough apart that another order gives other bits.
    for (col) |*v| v.* = (prng.random().float(f32) - 0.5) * @as(f32, if (prng.random().boolean()) 1024 else 0.001);
    var want: [3 * 7 * 6 * 2]f32 = @splat(0);
    var got: [want.len]f32 = @splat(0);
    var at: usize = 0;
    for (0..c.n) |sample| for (0..c.oh) |i| for (0..c.ow) |j| for (0..c.kh) |r| for (0..c.kw) |q| {
        if (i + r >= 1 and i + r - 1 < c.h and j + q >= 1 and j + q - 1 < c.w) {
            const to = want[((sample * c.h + i + r - 1) * c.w + j + q - 1) * c.ci ..][0..c.ci];
            for (to, col[at..][0..c.ci]) |*o, v| o.* += v;
        }
        at += c.ci;
    };
    scatter(null, c, 0, c.n, col, &got);
    try T.expectEqualSlices(f32, &want, &got);
}

test "width padding and dilation can differ: a temporal kernel keeps its length" {
    // [batch 2, time 11, width 1, channels 9], kernel 3x1, dilation 4 in time.
    const o = ConvOptions{ .padding = 4, .dilation = 4, .padding_w = 0, .dilation_w = 1 };
    const c = try Conv.init(dims(&.{ 2, 11, 1, 9 }), dims(&.{ 3, 1, 9, 5 }), o);
    try T.expectEqual([4]usize{ 2, 11, 1, 5 }, c.shape());
    var x: [2 * 11 * 9]f32 = undefined;
    var w: [3 * 9 * 5]f32 = undefined;
    var g: [2 * 11 * 5]f32 = undefined;
    pattern(&x, 5, 13, 0.0625);
    pattern(&w, 3, 11, 0.125);
    pattern(&g, 1, 7, 0.125);
    var direct: [g.len]f32 = undefined;
    var matrix: [g.len]f32 = undefined;
    conv(true, c, &x, &w, &direct);
    try convMatrix(T.allocator, null, c, &x, &w, &matrix);
    try T.expectEqualSlices(f32, &direct, &matrix);
    for (0..11) |t| {
        var want: f32 = 0;
        for (0..3) |r| {
            if (t + r * 4 < 4 or t + r * 4 - 4 >= 11) continue;
            for (0..9) |ch| want += x[(t + r * 4 - 4) * 9 + ch] * w[(r * 9 + ch) * 5];
        }
        try T.expectApproxEqAbs(want, direct[t * 5], 1e-5);
    }
    var dx: [2 * x.len]f32 = @splat(0);
    var dk: [2 * w.len]f32 = @splat(0);
    convInputPull(true, c, &g, &w, dx[0..x.len]);
    convWeightPull(true, c, &x, &g, dk[0..w.len]);
    try convMatrixPull(T.allocator, null, c, &x, &w, &g, dx[x.len..], dk[w.len..]);
    try T.expectEqualSlices(f32, dx[0..x.len], dx[x.len..]);
    try T.expectEqualSlices(f32, dk[0..w.len], dk[w.len..]);
    try T.expectApproxEqRel(dot(&g, &direct), dot(&x, dx[0..x.len]), 1e-6);
    try T.expect(ConvPool.init(try Conv.init(dims(&.{ 1, 4, 8, 1 }), dims(&.{ 3, 1, 1, 8 }), .{ .padding = 1, .padding_w = 0 })) == null);
}

test "the matrix route equals the direct kernels, across product chunks" {
    const a = T.allocator;
    const c = try Conv.init(dims(&.{ 70, 9, 8, 9 }), dims(&.{ 3, 2, 9, 5 }), .{ .stride = 2, .padding = 2, .dilation = 2 });
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const m = arena.allocator();
    const nx = 70 * 9 * 8 * 9;
    const nw = 3 * 2 * 9 * 5;
    const ny = 70 * c.oh * c.ow * 5;
    const x = try m.alloc(f32, nx);
    const w = try m.alloc(f32, nw);
    const g = try m.alloc(f32, ny);
    pattern(x, 5, 13, 0.0625);
    pattern(w, 3, 11, 0.125);
    pattern(g, 1, 7, 0.125);
    const want = try m.alloc(f32, ny);
    const got = try m.alloc(f32, ny);
    conv(true, c, x, w, want);
    try convMatrix(a, null, c, x, w, got);
    try T.expectEqualSlices(f32, want, got);
    const dx = try m.alloc(f32, 2 * nx);
    const dw = try m.alloc(f32, 2 * nw);
    pattern(dx[0..nx], 1, 5, 0.25);
    pattern(dw[0..nw], 1, 5, 0.25);
    @memcpy(dx[nx..], dx[0..nx]);
    @memcpy(dw[nw..], dw[0..nw]);
    convInputPull(true, c, g, w, dx[0..nx]);
    convWeightPull(true, c, x, g, dw[0..nw]);
    try convMatrixPull(a, null, c, x, w, g, dx[nx..], dw[nw..]);
    try T.expectEqualSlices(f32, dx[0..nx], dx[nx..]);
    try T.expectEqualSlices(f32, dw[0..nw], dw[nw..]);
    // Worker threads split the copies and the products; the bits stay.
    var team: gemm.Team = undefined;
    try team.start(T.io, 5);
    defer team.deinit();
    for ([_]ConvOptions{ c.o, .{ .padding = 1 } }) |o| {
        const d = try Conv.init(dims(&.{ 70, 9, 8, 9 }), dims(&.{ 3, 2, 9, 5 }), o);
        const out = 70 * d.oh * d.ow * 5;
        const alone = try m.alloc(f32, out);
        const shared = try m.alloc(f32, out);
        const back = try m.alloc(f32, out);
        pattern(back, 1, 7, 0.125);
        conv(true, d, x, w, alone);
        try convMatrix(a, &team, d, x, w, shared);
        try T.expectEqualSlices(f32, alone, shared);
        @memset(dx, 0);
        @memset(dw, 0);
        convInputPull(true, d, back, w, dx[0..nx]);
        convWeightPull(true, d, x, back, dw[0..nw]);
        try convMatrixPull(a, &team, d, x, w, back, dx[nx..], dw[nw..]);
        try T.expectEqualSlices(f32, dx[0..nx], dx[nx..]);
        try T.expectEqualSlices(f32, dw[0..nw], dw[nw..]);
    }
    // The planner's bound covers it.
    const room = try a.alloc(f32, try matrixScratch(c));
    defer a.free(room);
    var fixed = std.heap.FixedBufferAllocator.init(std.mem.sliceAsBytes(room));
    try convMatrix(fixed.allocator(), null, c, x, w, got);
    fixed.reset();
    try convMatrixPull(fixed.allocator(), null, c, x, w, g, dx[nx..], dw[nw..]);
}
