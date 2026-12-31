//! What every operation computes, forward and backward.
//!
//! Eager recording (tape.zig) and planned execution (compile/) both call
//! these two functions, so there is exactly one derivative rule per op.
//!
//! Operands are tensors because the kernels read layouts from them. `reads`
//! says which payloads `pull` loads. `Tape.seal` releases the rest and the
//! planner reuses their bytes, so it must change together with `pull`.
//!
//! `Context.scratch` serves temporary copies (strided operands, transposes,
//! packed panels). Allocations are freed before the call returns.
const std = @import("std");
const core = @import("../core/tensor.zig");
const cpu = @import("../ops/cpu.zig");
const quant = @import("../quant/quant.zig");
const schema = @import("../ops/schema.zig");
const gemm = @import("../ops/gemm.zig");
const spatial = @import("../ops/spatial.zig");
const norm = @import("../ops/norm.zig");
const rows = @import("../ops/rows.zig");

const A = std.mem.Allocator;
const Tensor = core.Tensor;
const Layout = core.Layout;

pub const Op = union(enum) {
    binary: cpu.Binary,
    unary: cpu.Unary,
    matmul,
    sum,
    geometric,
    /// Images in the first operand, filters in the second.
    conv2d: spatial.ConvOptions,
    pool2d: spatial.PoolOptions,
    /// Normalization of the last axis over everything else; `eps`.
    batch_norm: f32,
    /// Channel means and variances, [2, c]. Not differentiated.
    batch_moments,
    /// Integer class targets, one per batch row.
    softmax_ce: []u32,
    fake_quant: quant.Params,
    /// Softmax over the last axis.
    softmax,
    /// Normalization over the last axis; the attribute is epsilon.
    layer_norm: f32,
    /// h[t] = a[t] * h[t-1] + b[t] along the last axis, with a in the first
    /// operand and b in the second; the attribute is h[-1].
    scan: f32,
    /// The view expressed over a dense parent: `map.pos(j)` is the parent's
    /// logical index for view element j.
    view: Layout,

    pub fn isBinary(op: Op) bool {
        return switch (op) {
            .binary, .matmul, .geometric, .conv2d, .scan => true,
            .pool2d, .batch_norm, .batch_moments, .unary, .sum, .view, .softmax_ce, .fake_quant, .softmax, .layer_norm => false,
        };
    }
};

/// How to run a rule, as opposed to what it computes.
pub const Context = struct {
    scratch: A,
    policy: schema.NumericPolicy,
    /// Used by the packed matmul under `fma_allowed`; never changes results.
    team: ?*gemm.Team = null,
};

pub const Reads = struct { x: bool = false, y: bool = false, out: bool = false };

/// Payloads `pull` loads when `dx` and `dy` are the derivatives wanted.
pub fn reads(op: Op, dx: bool, dy: bool) Reads {
    if (!dx and !dy) return .{};
    return switch (op) {
        .binary => |b| if (b == .mul) .{ .x = dy, .y = dx } else .{},
        .matmul, .conv2d => .{ .x = dy, .y = dx },
        // Max pooling finds its winners again; an average needs nothing.
        .pool2d => |p| .{ .x = p.kind == .max },
        .batch_norm => .{ .x = true },
        .batch_moments => .{},
        .unary => |u| .{ .out = u != .neg },
        .geometric => .{ .x = true, .y = true },
        .softmax_ce, .fake_quant, .layer_norm => .{ .x = true },
        .softmax => .{ .out = true },
        // The carried cotangent is multiplied by a; da also reads the states.
        .scan => .{ .x = true, .out = dx },
        .sum, .view => .{},
    };
}

/// Writes the dense logical result into `out`. Unary ops ignore `y`.
/// Views share storage and are never evaluated.
pub fn eval(cx: Context, op: Op, x: Tensor, y: Tensor, out: []f32) !void {
    switch (op) {
        .binary => |b| cpu.binary(b, try cpu.BinaryPlan.init(x, y), x, y, out),
        .unary => |u| cpu.unary(u, x, out),
        .matmul => switch (cx.policy) {
            .strict => try cpu.matmul(x, y, out),
            .fma_allowed => try cpu.matmulFast(cx.scratch, cx.team, x, y, out),
        },
        .sum => out[0] = try cpu.sum(x),
        .geometric => try cpu.geometric(x, y, out),
        .conv2d => |o| {
            const c = try spatial.Conv.init(x.l, y.l, o);
            const a = try cpu.Dense.of(cx.scratch, x);
            defer a.deinit(cx.scratch);
            const w = try cpu.Dense.of(cx.scratch, y);
            defer w.deinit(cx.scratch);
            switch (cx.policy) {
                .strict => spatial.conv(false, c, a.data, w.data, out),
                .fma_allowed => if (spatial.useMatrix(c))
                    try spatial.convMatrix(cx.scratch, cx.team, c, a.data, w.data, out)
                else
                    spatial.conv(true, c, a.data, w.data, out),
            }
        },
        .pool2d => |o| {
            const p = try spatial.Pool.init(x.l, o);
            const a = try cpu.Dense.of(cx.scratch, x);
            defer a.deinit(cx.scratch);
            spatial.pool(p, a.data, out);
        },
        .batch_norm, .batch_moments => {
            const a = try cpu.Dense.of(cx.scratch, x);
            defer a.deinit(cx.scratch);
            const channels = x.l.d[x.l.rank - 1];
            if (op == .batch_norm) norm.batchNorm(a.data, channels, op.batch_norm, out) else norm.moments(a.data, channels, out);
        },
        .softmax_ce => |targets| out[0] = try cpu.softmaxCrossEntropy(x, targets, null, 1),
        .fake_quant => |p| {
            const src = try cpu.Dense.of(cx.scratch, x);
            defer src.deinit(cx.scratch);
            quant.fakeQuant(src.data, out, p);
        },
        .softmax => {
            const src = try cpu.Dense.of(cx.scratch, x);
            defer src.deinit(cx.scratch);
            rows.softmax(src.data, lastAxis(x.l), out);
        },
        .layer_norm => |eps| {
            const src = try cpu.Dense.of(cx.scratch, x);
            defer src.deinit(cx.scratch);
            rows.layerNorm(src.data, lastAxis(x.l), eps, out);
        },
        .scan => |h0| {
            const a = try cpu.Dense.of(cx.scratch, x);
            defer a.deinit(cx.scratch);
            const b = try cpu.Dense.of(cx.scratch, y);
            defer b.deinit(cx.scratch);
            rows.scan(a.data, b.data, lastAxis(x.l), h0, out);
        },
        .view => unreachable,
    }
}

/// Row length of the last-axis kernels. Recording rejects rank 0.
fn lastAxis(l: Layout) usize {
    return l.d[l.rank - 1];
}

/// True if `operand` is dense and its shape is the output's trailing axes.
fn repeats(operand: Layout, out: Layout) !bool {
    return operand.rank <= out.rank and try operand.contiguous() and try operand.count() != 0 and
        std.mem.eql(usize, operand.d[0..operand.rank], out.d[out.rank - operand.rank .. out.rank]);
}

/// d[map.pos(j)] += sign * g[j]. An operand whose shape is the output's
/// trailing axes, such as a channel bias, repeats every `d.len` elements and
/// needs no index arithmetic. Both orders add in ascending j.
fn reduceInto(d: []f32, operand: Layout, out: Layout, map: Layout, g: []const f32, sign: f32) void {
    const suffix = operand.rank <= out.rank and
        std.mem.eql(usize, operand.d[0..operand.rank], out.d[out.rank - operand.rank .. out.rank]);
    if (suffix and d.len != 0) {
        var at: usize = 0;
        while (at < g.len) : (at += d.len) {
            for (d, g[at..][0..d.len]) |*v, gj| v.* += sign * gj;
        }
    } else for (g, 0..) |gj, j| d[map.pos(j)] += sign * gj;
}

/// Accumulates the vector-Jacobian product of `op` into `dx` and `dy`, which
/// are dense buffers in the operands' logical shapes. `g` is the gradient of
/// the output. A null destination means that derivative was not requested.
/// `dx` and `dy` may be the same buffer (the same value in both slots).
pub fn pull(cx: Context, op: Op, x: Tensor, y: Tensor, out: Tensor, g: []const f32, dx: ?[]f32, dy: ?[]f32) !void {
    switch (op) {
        .binary => |b| {
            // Logical destination of output element j in each operand:
            // reduces broadcast axes without materializing anything.
            const lx = try (try Layout.dense(x.dims())).expand(out.l);
            const ly = try (try Layout.dense(y.dims())).expand(out.l);
            switch (b) {
                .add, .sub => {
                    if (dx) |d| reduceInto(d, x.l, out.l, lx, g, 1);
                    const sgn: f32 = if (b == .add) 1 else -1;
                    if (dy) |d| reduceInto(d, y.l, out.l, ly, g, sgn);
                },
                // Only the other operand is read, so the one being
                // differentiated may already have been released.
                .mul => {
                    // Dense operands that cover the output or its trailing
                    // axes, such as a per-channel gain, need no index maps.
                    if (try repeats(x.l, out.l) and try repeats(y.l, out.l)) {
                        // As below, only the other operand's payload exists.
                        const nx = try x.l.count();
                        const ny = try y.l.count();
                        if (dx) |d| {
                            const yd = (try y.span()).?;
                            for (g, 0..) |gj, j| d[j % nx] += gj * yd[j % ny];
                        }
                        if (dy) |d| {
                            const xd = (try x.span()).?;
                            for (g, 0..) |gj, j| d[j % ny] += gj * xd[j % nx];
                        }
                        return;
                    }
                    if (dx) |d| {
                        const py = try y.l.expand(out.l);
                        for (g, 0..) |gj, j| d[lx.pos(j)] += gj * y.st.data[py.pos(j)];
                    }
                    if (dy) |d| {
                        const px = try x.l.expand(out.l);
                        for (g, 0..) |gj, j| d[ly.pos(j)] += gj * x.st.data[px.pos(j)];
                    }
                },
            }
        },
        .unary => |u| {
            const d = dx orelse return;
            // relu and tanh read the output, which is fresh and dense.
            switch (u) {
                .neg => for (d, g) |*v, gj| {
                    v.* -= gj;
                },
                .relu => for (d, g, out.st.data[0..d.len]) |*v, gj, oj| {
                    if (oj > 0) v.* += gj;
                },
                .tanh => for (d, g, out.st.data[0..d.len]) |*v, gj, oj| {
                    v.* += gj * (1 - oj * oj);
                },
            }
        },
        .matmul => switch (cx.policy) {
            .strict => try cpu.matmulPull(x, y, g, dx, dy),
            .fma_allowed => try cpu.matmulPullFast(cx.scratch, cx.team, x, y, g, dx, dy),
        },
        .sum => {
            const d = dx orelse return;
            for (d) |*v| v.* += g[0];
        },
        .geometric => if (dx != null and dy != null and dx.?.ptr == dy.?.ptr) {
            // Same buffer in both slots: accumulate one side at a time.
            try cpu.geometricPull(x, y, g, dx, null);
            try cpu.geometricPull(x, y, g, null, dy);
        } else {
            try cpu.geometricPull(x, y, g, dx, dy);
        },
        .conv2d => |o| {
            const c = try spatial.Conv.init(x.l, y.l, o);
            const fused = cx.policy == .fma_allowed;
            if (fused and spatial.useMatrix(c)) {
                // As below, only the operand each derivative reads exists.
                if (dx) |d| {
                    const w = try cpu.Dense.of(cx.scratch, y);
                    defer w.deinit(cx.scratch);
                    try spatial.convMatrixPull(cx.scratch, cx.team, c, &.{}, w.data, g, d, null);
                }
                if (dy) |d| {
                    const a = try cpu.Dense.of(cx.scratch, x);
                    defer a.deinit(cx.scratch);
                    try spatial.convMatrixPull(cx.scratch, cx.team, c, a.data, &.{}, g, null, d);
                }
                return;
            }
            // Each derivative reads only the other operand.
            if (dx) |d| {
                const w = try cpu.Dense.of(cx.scratch, y);
                defer w.deinit(cx.scratch);
                if (fused) spatial.convInputPull(true, c, g, w.data, d) else spatial.convInputPull(false, c, g, w.data, d);
            }
            if (dy) |d| {
                const a = try cpu.Dense.of(cx.scratch, x);
                defer a.deinit(cx.scratch);
                if (fused) spatial.convWeightPull(true, c, a.data, g, d) else spatial.convWeightPull(false, c, a.data, g, d);
            }
        },
        .pool2d => |o| {
            const d = dx orelse return;
            const p = try spatial.Pool.init(x.l, o);
            // An average reads no input, which may have been released.
            if (o.kind == .average) return spatial.poolPull(p, &.{}, g, d);
            const a = try cpu.Dense.of(cx.scratch, x);
            defer a.deinit(cx.scratch);
            spatial.poolPull(p, a.data, g, d);
        },
        .batch_norm => |eps| {
            const d = dx orelse return;
            const a = try cpu.Dense.of(cx.scratch, x);
            defer a.deinit(cx.scratch);
            norm.batchNormPull(a.data, x.l.d[x.l.rank - 1], eps, g, d);
        },
        .batch_moments => {},
        .softmax_ce => |targets| _ = try cpu.softmaxCrossEntropy(x, targets, dx orelse return, g[0]),
        .fake_quant => |p| {
            const d = dx orelse return;
            const src = try cpu.Dense.of(cx.scratch, x);
            defer src.deinit(cx.scratch);
            quant.fakeQuantPull(src.data, g, d, p);
        },
        // The output is fresh and dense, like relu's.
        .softmax => {
            const d = dx orelse return;
            rows.softmaxPull(out.st.data[0..d.len], lastAxis(x.l), g, d);
        },
        .layer_norm => |eps| {
            const d = dx orelse return;
            const src = try cpu.Dense.of(cx.scratch, x);
            defer src.deinit(cx.scratch);
            rows.layerNormPull(src.data, lastAxis(x.l), eps, g, d);
        },
        .scan => |h0| {
            if (dx == null and dy == null) return;
            const a = try cpu.Dense.of(cx.scratch, x);
            defer a.deinit(cx.scratch);
            const h: []const f32 = if (dx != null) out.st.data[0..g.len] else &.{};
            rows.scanPull(a.data, h, lastAxis(x.l), h0, g, dx, dy);
        },
        .view => |map| {
            const d = dx orelse return;
            for (g, 0..) |gj, j| d[map.pos(j)] += gj;
        },
    }
}
