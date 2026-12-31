//! Minimal building blocks for a training loop on top of the tape.
//!
//! Parameters are ordinary tensors owned by the model. Each step binds them
//! to a fresh tape as trainable leaves; after `tape.deinit()` they are
//! uniquely owned again and an optimizer may write to them.
const std = @import("std");
const core = @import("../core/tensor.zig");
const autograd = @import("../autograd/tape.zig");

const A = std.mem.Allocator;
const Tensor = core.Tensor;
const Tape = autograd.Tape;
const ValueId = autograd.ValueId;

/// Uniform in [-scale, scale). Deterministic for a given generator state.
pub fn initUniform(t: Tensor, rng: std.Random, scale: f32) !void {
    for (try t.writable()) |*v| v.* = (rng.float(f32) * 2 - 1) * scale;
}

/// y = x W + b with x [batch, in], W [in, out], b [out].
pub const Linear = struct {
    w: Tensor,
    b: Tensor,

    pub const Bound = struct { w: ValueId, b: ValueId };

    pub fn init(a: A, in: usize, out: usize, rng: std.Random) !Linear {
        var w = try Tensor.zeros(a, &.{ in, out });
        errdefer w.deinit();
        try initUniform(w, rng, 1.0 / @sqrt(@as(f32, @floatFromInt(@max(in, 1)))));
        const b = try Tensor.zeros(a, &.{out});
        return .{ .w = w, .b = b };
    }
    pub fn deinit(l: *Linear) void {
        l.b.deinit();
        l.w.deinit();
    }
    pub fn bind(l: *const Linear, tape: *Tape) !Bound {
        return .{ .w = try tape.leaf(l.w, true), .b = try tape.leaf(l.b, true) };
    }
    pub fn forward(tape: *Tape, p: Bound, x: ValueId) !ValueId {
        return tape.add(try tape.matmul(x, p.w), p.b);
    }
};

/// Mean squared error over every element.
pub fn mse(tape: *Tape, pred: ValueId, target: ValueId) !ValueId {
    const err = try tape.sub(pred, target);
    return tape.mean(try tape.mul(err, err));
}

const T = std.testing;
const alloc = T.allocator;

test "linear regression recovers W and b from a noncontiguous input" {
    // Guide section 15's first integrated training proof: XW+b, MSE, SGD,
    // with a strided input and a bias that must be reduced over the batch.
    const optim = @import("optim.zig");
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    const n = 16;
    var wide = try Tensor.zeros(alloc, &.{ n, 4 });
    defer wide.deinit();
    try initUniform(wide, rng, 1);
    var x = try wide.slice(1, 3, 2, -2); // columns 3 and 1: stride -2
    defer x.deinit();
    const true_w = [_]f32{ 2, -1, 0.5, 3 }; // [2,2]
    const true_b = [_]f32{ 0.25, -0.75 };
    var y = try Tensor.zeros(alloc, &.{ n, 2 });
    defer y.deinit();
    for (0..n) |i| for (0..2) |j| {
        const x0 = try x.get(i * 2);
        const x1 = try x.get(i * 2 + 1);
        try y.set(i * 2 + j, x0 * true_w[j] + x1 * true_w[2 + j] + true_b[j]);
    };
    var lin = try Linear.init(alloc, 2, 2, rng);
    defer lin.deinit();
    const sgd = optim.Sgd{ .lr = 0.2 };
    var last: f32 = 0;
    for (0..400) |_| {
        var p: Linear.Bound = undefined;
        var g = step: {
            var tape = Tape.init(alloc);
            defer tape.deinit(); // unpins the parameters before the update
            p = try lin.bind(&tape);
            const pred = try Linear.forward(&tape, p, try tape.leaf(x, false));
            const loss = try mse(&tape, pred, try tape.leaf(y, false));
            last = try (try tape.value(loss)).get(0);
            break :step try tape.backward(alloc, loss);
        };
        defer g.deinit();
        try sgd.step(lin.w, g.get(p.w).?);
        try sgd.step(lin.b, g.get(p.b).?);
    }
    try T.expect(last < 1e-6);
    for (true_w, lin.w.st.data) |want, got| try T.expectApproxEqAbs(want, got, 2e-3);
    for (true_b, lin.b.st.data) |want, got| try T.expectApproxEqAbs(want, got, 2e-3);
}
