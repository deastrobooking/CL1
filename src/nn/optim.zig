//! Optimizers. Every update is a checked, versioned, unique write, so a
//! parameter still pinned by a live tape cannot be stepped by mistake.
const std = @import("std");
const core = @import("../core/tensor.zig");

const A = std.mem.Allocator;
const Tensor = core.Tensor;

pub const Sgd = struct {
    lr: f32,

    /// `grad` is the dense logical gradient from `Grads.get`.
    pub fn step(o: Sgd, param: Tensor, grad: []const f32) !void {
        try param.axpy(-o.lr, grad);
    }
};

/// Adam with bias correction and optional decoupled weight decay (AdamW). One slot of moments per parameter, FP32:
/// with weights and gradients that is the 16 bytes/parameter of guide 6.4.
pub const Adam = struct {
    gpa: A,
    lr: f32,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    /// Decoupled (AdamW): applied to the weight directly, not to the gradient.
    weight_decay: f32 = 0,
    t: u32 = 0,
    m: [][]f32,
    v: [][]f32,

    pub fn init(gpa: A, params: []const Tensor, lr: f32) !Adam {
        const m = try gpa.alloc([]f32, params.len);
        errdefer gpa.free(m);
        const v = try gpa.alloc([]f32, params.len);
        errdefer gpa.free(v);
        var done: usize = 0;
        errdefer for (0..done) |i| {
            gpa.free(m[i]);
            gpa.free(v[i]);
        };
        for (params, 0..) |p, i| {
            const n = try p.count();
            m[i] = try gpa.alloc(f32, n);
            errdefer gpa.free(m[i]);
            v[i] = try gpa.alloc(f32, n);
            @memset(m[i], 0);
            @memset(v[i], 0);
            done += 1;
        }
        return .{ .gpa = gpa, .lr = lr, .m = m, .v = v };
    }
    pub fn deinit(o: *Adam) void {
        for (o.m, o.v) |m, v| {
            o.gpa.free(m);
            o.gpa.free(v);
        }
        o.gpa.free(o.m);
        o.gpa.free(o.v);
        o.* = undefined;
    }

    /// Call once per optimization step, before the per-parameter updates.
    pub fn begin(o: *Adam) void {
        o.t += 1;
    }

    /// `slot` is the parameter's index in the list given to `init`.
    pub fn step(o: *Adam, slot: usize, param: Tensor, grad: []const f32) !void {
        const m = o.m[slot];
        if (grad.len != m.len or try param.count() != m.len) return error.Shape;
        o.apply(slot, try param.writable(), grad);
    }

    /// The update rule on raw buffers, for a caller that already owns the
    /// write path (a planned session). Lengths must match the slot.
    pub fn apply(o: *Adam, slot: usize, dst: []f32, grad: []const f32) void {
        const m = o.m[slot];
        const v = o.v[slot];
        const tf: f32 = @floatFromInt(o.t);
        const c1 = 1 - std.math.pow(f32, o.beta1, tf);
        const c2 = 1 - std.math.pow(f32, o.beta2, tf);
        for (dst, grad, m, v) |*w, g, *mi, *vi| {
            mi.* = o.beta1 * mi.* + (1 - o.beta1) * g;
            vi.* = o.beta2 * vi.* + (1 - o.beta2) * g * g;
            w.* -= o.lr * ((mi.* / c1) / (@sqrt(vi.* / c2) + o.eps) + o.weight_decay * w.*);
        }
    }
};

const T = std.testing;
const alloc = T.allocator;

test "sgd refuses a parameter that is still pinned" {
    var w = try Tensor.from(alloc, &.{2}, &.{ 1, 1 });
    defer w.deinit();
    var pin = try w.retain();
    try T.expectError(error.Shared, (Sgd{ .lr = 1 }).step(w, &.{ 1, 1 }));
    pin.deinit();
    try (Sgd{ .lr = 0.5 }).step(w, &.{ 1, -1 });
    try T.expectEqualSlices(f32, &.{ 0.5, 1.5 }, w.st.data);
}

test "adam first step moves each weight by lr against the gradient sign" {
    var w = try Tensor.from(alloc, &.{3}, &.{ 1, 1, 1 });
    defer w.deinit();
    var opt = try Adam.init(alloc, &.{w}, 0.1);
    defer opt.deinit();
    opt.begin();
    try opt.step(0, w, &.{ 4, -0.01, 0 });
    try T.expectApproxEqAbs(@as(f32, 0.9), w.st.data[0], 1e-5);
    try T.expectApproxEqAbs(@as(f32, 1.1), w.st.data[1], 1e-5);
    try T.expectEqual(@as(f32, 1), w.st.data[2]);
    try T.expectError(error.Shape, opt.step(0, w, &.{1}));
}

test "adamw decays the weight even with a zero gradient" {
    var w = try Tensor.from(alloc, &.{2}, &.{ 2, -4 });
    defer w.deinit();
    var opt = try Adam.init(alloc, &.{w}, 0.1);
    defer opt.deinit();
    opt.weight_decay = 0.5;
    opt.begin();
    try opt.step(0, w, &.{ 0, 0 });
    try T.expectApproxEqAbs(@as(f32, 1.9), w.st.data[0], 1e-6); // 2 - 0.1 * 0.5 * 2
    try T.expectApproxEqAbs(@as(f32, -3.8), w.st.data[1], 1e-6);
}

fn adamLifecycle(a: A) !void {
    var w = try Tensor.zeros(a, &.{2});
    defer w.deinit();
    var b = try Tensor.zeros(a, &.{3});
    defer b.deinit();
    var opt = try Adam.init(a, &.{ w, b }, 0.1);
    defer opt.deinit();
}

test "adam init unwinds on allocation failure" {
    try T.checkAllAllocationFailures(alloc, adamLifecycle, .{});
}
