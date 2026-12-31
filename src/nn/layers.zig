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

/// He initialization: normal with standard deviation sqrt(2 / fan_in), for
/// weights that feed a ReLU.
pub fn initHe(t: Tensor, rng: std.Random, fan_in: usize) !void {
    const sd: f32 = @sqrt(2.0 / @as(f32, @floatFromInt(@max(fan_in, 1))));
    for (try t.writable()) |*v| v.* = rng.floatNorm(f32) * sd;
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

/// Normalization over the last axis with a learned scale and shift.
pub const LayerNorm = struct {
    gain: Tensor,
    shift: Tensor,
    eps: f32 = 1e-5,

    pub const Bound = struct { gain: ValueId, shift: ValueId, eps: f32 };

    pub fn init(a: A, width: usize) !LayerNorm {
        var gain = try Tensor.zeros(a, &.{width});
        errdefer gain.deinit();
        try gain.fill(1);
        return .{ .gain = gain, .shift = try Tensor.zeros(a, &.{width}) };
    }
    pub fn deinit(l: *LayerNorm) void {
        l.shift.deinit();
        l.gain.deinit();
    }
    pub fn bind(l: *const LayerNorm, tape: *Tape) !Bound {
        return .{ .gain = try tape.leaf(l.gain, true), .shift = try tape.leaf(l.shift, true), .eps = l.eps };
    }
    pub fn forward(tape: *Tape, p: Bound, x: ValueId) !ValueId {
        return tape.add(try tape.mul(try tape.layerNorm(x, p.eps), p.gain), p.shift);
    }
};

/// Scaled dot-product attention for one sequence: queries [s, d], keys
/// [t, d] and values [t, e] give [s, e]. A composite of matmul, softmax and
/// matmul, so the [s, t] weights are recorded; there is no batch axis yet.
pub fn attention(tape: *Tape, q: ValueId, k: ValueId, v: ValueId) !ValueId {
    const ql = (try tape.value(q)).l;
    if (ql.rank != 2 or ql.d[1] == 0) return error.Shape;
    const scale = try tape.constant(&.{}, &.{1 / @sqrt(@as(f32, @floatFromInt(ql.d[1])))});
    const scores = try tape.mul(try tape.matmul(q, try tape.permute2(k, 0, 1)), scale);
    return tape.matmul(try tape.softmax(scores), v);
}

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

fn attentionLoss(q: Tensor, k: Tensor, v: Tensor, w: Tensor, grads: ?*[3][]f32) !f32 {
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const on = grads != null;
    const ids = [3]ValueId{ try tape.leaf(q, on), try tape.leaf(k, on), try tape.leaf(v, on) };
    const out = try attention(&tape, ids[0], ids[1], ids[2]);
    const loss = try tape.sum(try tape.mul(out, try tape.leaf(w, false)));
    if (grads) |dst| {
        var g = try tape.backward(alloc, loss);
        defer g.deinit();
        for (ids, dst) |id, *d| d.* = try alloc.dupe(f32, g.get(id).?);
    }
    return (try tape.value(loss)).get(0);
}

test "attention: a two-token case by hand, then finite differences" {
    {
        var eye = try Tensor.from(alloc, &.{ 2, 2 }, &.{ 1, 0, 0, 1 });
        defer eye.deinit();
        var v = try Tensor.from(alloc, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
        defer v.deinit();
        var tape = Tape.init(alloc);
        defer tape.deinit();
        const e = try tape.leaf(eye, false);
        const out = try attention(&tape, e, e, try tape.leaf(v, false));
        // Scores are [[s, 0], [0, s]] with s = 1/sqrt(2).
        const s = @exp(@as(f32, 1) / @sqrt(@as(f32, 2)));
        const p = s / (s + 1);
        const want = [_]f32{ p + 3 * (1 - p), 2 * p + 4 * (1 - p), (1 - p) + 3 * p, 2 * (1 - p) + 4 * p };
        for (want, (try tape.value(out)).st.data) |a, b| try T.expectApproxEqAbs(a, b, 1e-6);
    }
    // Queries [3,4], keys [2,4], values [2,3].
    var q = try Tensor.from(alloc, &.{ 3, 4 }, &.{ 0.5, -1, 0.25, 0.75, -0.5, 1.5, 1, -0.25, 0.125, 0.5, -0.75, 0.375 });
    defer q.deinit();
    var k = try Tensor.from(alloc, &.{ 2, 4 }, &.{ 0.25, -0.5, 0.75, 0.125, -0.25, 0.5, 0.375, -0.625 });
    defer k.deinit();
    var v = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, -0.5, 0.25, -0.75, 0.5, 1.25 });
    defer v.deinit();
    var w = try Tensor.from(alloc, &.{ 3, 3 }, &.{ 0.5, -1, 0.75, 1, 0.25, -0.5, -0.25, 0.5, 1 });
    defer w.deinit();
    var g: [3][]f32 = undefined;
    _ = try attentionLoss(q, k, v, w, &g);
    defer for (g) |s| alloc.free(s);
    const h: f32 = 1.0 / 256.0;
    for ([_]Tensor{ q, k, v }, g) |t, an| for (an, 0..) |a, j| {
        const old = try t.get(j);
        try t.set(j, old + h);
        const up = try attentionLoss(q, k, v, w, null);
        try t.set(j, old - h);
        const dn = try attentionLoss(q, k, v, w, null);
        try t.set(j, old);
        try T.expectApproxEqAbs(a, (up - dn) / (2 * h), 2e-3);
    };
}

test "layer norm layer starts as plain normalization and trains its scale" {
    var ln = try LayerNorm.init(alloc, 3);
    defer ln.deinit();
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, -4, 0, 4 });
    defer x.deinit();
    var p: LayerNorm.Bound = undefined;
    var g = step: {
        var tape = Tape.init(alloc);
        defer tape.deinit();
        p = try ln.bind(&tape);
        const y = try LayerNorm.forward(&tape, p, try tape.leaf(x, false));
        const r = @sqrt(@as(f32, 1.5));
        for ([_]f32{ -r, 0, r, -r, 0, r }, (try tape.value(y)).st.data) |a, b| try T.expectApproxEqAbs(a, b, 1e-4);
        break :step try tape.backward(alloc, try tape.sum(try tape.mul(y, y)));
    };
    defer g.deinit();
    // Per column, over both rows: d/d gain = 2 * sum(n^2), d/d shift = 2 * sum(n).
    const r4 = 4 * @sqrt(@as(f32, 1.5));
    for ([_]f32{ 6, 0, 6 }, g.get(p.gain).?) |a, b| try T.expectApproxEqAbs(a, b, 1e-3);
    for ([_]f32{ -r4, 0, r4 }, g.get(p.shift).?) |a, b| try T.expectApproxEqAbs(a, b, 1e-3);
}
