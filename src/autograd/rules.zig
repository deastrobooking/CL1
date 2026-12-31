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

const A = std.mem.Allocator;
const Tensor = core.Tensor;
const Layout = core.Layout;

pub const Op = union(enum) {
    binary: cpu.Binary,
    unary: cpu.Unary,
    matmul,
    sum,
    geometric,
    /// Integer class targets, one per batch row.
    softmax_ce: []u32,
    fake_quant: quant.Params,
    /// The view expressed over a dense parent: `map.pos(j)` is the parent's
    /// logical index for view element j.
    view: Layout,

    pub fn isBinary(op: Op) bool {
        return switch (op) {
            .binary, .matmul, .geometric => true,
            .unary, .sum, .view, .softmax_ce, .fake_quant => false,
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
        .matmul => .{ .x = dy, .y = dx },
        .unary => |u| .{ .out = u != .neg },
        .geometric => .{ .x = true, .y = true },
        .softmax_ce, .fake_quant => .{ .x = true },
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
        .softmax_ce => |targets| out[0] = try cpu.softmaxCrossEntropy(x, targets, null, 1),
        .fake_quant => |p| {
            const src = try cpu.Dense.of(cx.scratch, x);
            defer src.deinit(cx.scratch);
            quant.fakeQuant(src.data, out, p);
        },
        .view => unreachable,
    }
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
                    if (dx) |d| for (g, 0..) |gj, j| {
                        d[lx.pos(j)] += gj;
                    };
                    const sgn: f32 = if (b == .add) 1 else -1;
                    if (dy) |d| for (g, 0..) |gj, j| {
                        d[ly.pos(j)] += sgn * gj;
                    };
                },
                // Only the other operand is read, so the one being
                // differentiated may already have been released.
                .mul => {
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
        .softmax_ce => |targets| _ = try cpu.softmaxCrossEntropy(x, targets, dx orelse return, g[0]),
        .fake_quant => |p| {
            const d = dx orelse return;
            const src = try cpu.Dense.of(cx.scratch, x);
            defer src.deinit(cx.scratch);
            quant.fakeQuantPull(src.data, g, d, p);
        },
        .view => |map| {
            const d = dx orelse return;
            for (g, 0..) |gj, j| d[map.pos(j)] += gj;
        },
    }
}
