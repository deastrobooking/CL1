//! The eager tape is the oracle: a lowered program must reproduce its values
//! and gradients bit for bit, on poisoned memory, without allocating.
const std = @import("std");
const core = @import("../core/tensor.zig");
const autograd = @import("../autograd/tape.zig");
const layers = @import("../nn/layers.zig");
const optim = @import("../nn/optim.zig");
const program = @import("program.zig");
const session = @import("session.zig");
const schema = @import("../ops/schema.zig");
const gemm = @import("../ops/gemm.zig");

const Tensor = core.Tensor;
const Tape = autograd.Tape;
const ValueId = autograd.ValueId;
const Program = program.Program;
const Session = session.Session;
const Port = session.Port;
const T = std.testing;
const alloc = T.allocator;

fn filled(shape: []const usize, seed: usize) !Tensor {
    const t = try Tensor.zeros(alloc, shape);
    for (t.st.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 7 + seed * 3) % 17)) * 0.125 - 1;
    return t;
}

const Graph = struct { loss: ValueId, leaves: usize };
const Build = *const fn (*Tape, []const ValueId) anyerror!ValueId;

fn mlp(t: *Tape, v: []const ValueId) !ValueId {
    // { x[5,3], w1[3,9], b1[9], w2[9,4], b2[1,4], target[5,4] }
    const xr = try t.reverse(v[0], 0);
    const h = try t.relu(try t.add(try t.matmul(xr, v[1]), v[2]));
    const y = try t.add(v[4], try t.matmul(h, v[3])); // bias on the left
    return layers.mse(t, y, v[5]);
}
const mlp_shapes: []const []const usize = &.{ &.{ 5, 3 }, &.{ 3, 9 }, &.{9}, &.{ 9, 4 }, &.{ 1, 4 }, &.{ 5, 4 } };

fn views(t: *Tape, v: []const ValueId) !ValueId {
    // { x[2,4], c[2,1] }: views of leaves and of computed values.
    const tr = try t.permute2(v[0], 0, 1);
    const s = try t.slice(tr, 0, 3, 2, -2);
    const prod = try t.mul(s, try t.broadcast(v[1], &.{ 2, 2 }));
    const sq = try t.mul(prod, prod); // one value in both slots
    const flat = try t.reshape(sq, &.{4});
    return t.sum(try t.tanh(try t.sub(try t.reverse(flat, 0), try t.neg(flat))));
}
const view_shapes: []const []const usize = &.{ &.{ 2, 4 }, &.{ 2, 1 } };

fn structured(t: *Tape, v: []const ValueId) !ValueId {
    // { a[2,8], b[2,8], x[2,3], w[3,3] }
    const ab = try t.geometric(v[0], v[1]);
    const sq = try t.geometric(ab, ab);
    const logits = try t.matmul(try t.fakeQuant(try t.reverse(v[2], 1), .{ .scale = 0.25 }), v[3]);
    const ce = try t.softmaxCrossEntropy(logits, &.{ 2, 0 });
    return t.add(try t.mean(sq), ce);
}
const structured_shapes: []const []const usize = &.{ &.{ 2, 8 }, &.{ 2, 8 }, &.{ 2, 3 }, &.{ 3, 3 } };

fn tied(t: *Tape, v: []const ValueId) !ValueId {
    // { w[7,7] }: the same matrix in both slots, then again.
    const ww = try t.matmul(v[0], v[0]);
    return t.sum(try t.matmul(ww, try t.permute2(v[0], 0, 1)));
}
const tied_shapes: []const []const usize = &.{&.{ 7, 7 }};

/// Records, lowers with the chosen targets, destroys the recording tape's
/// claim on the tensors, and compares a planned run against the eager one.
fn parity(build: Build, shapes: []const []const usize, pick: []const usize, policy: schema.NumericPolicy, fused: usize) !void {
    var tensors: [8]Tensor = undefined;
    for (shapes, 0..) |sh, i| tensors[i] = try filled(sh, i);
    defer for (tensors[0..shapes.len]) |*t| t.deinit();

    var ids: [8]ValueId = undefined;
    var targets: [8]ValueId = undefined;
    var want: [8][]f32 = undefined;
    var got: usize = 0;
    defer for (want[0..got]) |w| alloc.free(w);
    var eager_loss: f32 = 0;
    var p = lowered: {
        var tape = Tape.init(alloc);
        defer tape.deinit();
        tape.policy = policy;
        for (tensors[0..shapes.len], 0..) |t, i| ids[i] = try tape.leaf(t, std.mem.indexOfScalar(usize, pick, i) != null);
        const loss = try build(&tape, ids[0..shapes.len]);
        eager_loss = try (try tape.value(loss)).get(0);
        var g = try tape.backward(alloc, loss);
        defer g.deinit();
        for (pick, 0..) |i, k| {
            targets[k] = ids[i];
            want[k] = try alloc.dupe(f32, g.get(ids[i]).?);
            got += 1;
        }
        break :lowered try Program.lower(alloc, &tape, .{ .loss = loss, .targets = targets[0..pick.len] });
    };
    defer p.deinit();
    try T.expectEqual(fused, p.fused);
    try T.expect(p.peak_bytes >= p.lower_bound_bytes);

    var ports: [8]Port = undefined;
    for (tensors[0..shapes.len], 0..) |t, i| ports[i] = .{ .id = ids[i], .t = t };
    var counting = T.FailingAllocator.init(alloc, .{});
    var s = try Session.bind(counting.allocator(), &p, ports[0..shapes.len]);
    defer s.deinit();
    const allocations = counting.allocations;
    for ([_]bool{ false, true }) |audit| {
        s.poison_dead = audit;
        @memset(s.work, std.math.nan(f32));
        const r = try s.run();
        try T.expectEqual(eager_loss, r.loss);
        for (targets[0..pick.len], want[0..pick.len]) |id, w| try T.expectEqualSlices(f32, w, try r.grad(id));
    }
    try T.expectEqual(allocations, counting.allocations);
}

test "strict programs equal the eager tape bit for bit" {
    try parity(mlp, mlp_shapes, &.{ 1, 2, 3, 4 }, .strict, 2);
    try parity(views, view_shapes, &.{ 0, 1 }, .strict, 0);
    try parity(structured, structured_shapes, &.{ 0, 1, 2, 3 }, .strict, 1);
    try parity(tied, tied_shapes, &.{0}, .strict, 0);
}

test "fma programs, with fused epilogues, equal the eager fma tape" {
    try parity(mlp, mlp_shapes, &.{ 1, 2, 3, 4 }, .fma_allowed, 2);
    try parity(views, view_shapes, &.{ 0, 1 }, .fma_allowed, 0);
    try parity(structured, structured_shapes, &.{ 0, 1, 2, 3 }, .fma_allowed, 1);
    try parity(tied, tied_shapes, &.{0}, .fma_allowed, 0);
}

fn affine(t: *Tape, v: []const ValueId) !ValueId {
    // { x[3,4], y[3,4], c[4], d[4,3] }
    const dense = try t.add(try t.mul(v[0], v[1]), v[2]); // broadcast addend
    const strided = try t.add(try t.reshape(v[2], &.{ 1, 4 }), try t.mul(try t.reverse(v[0], 1), try t.permute2(v[3], 0, 1)));
    const squared = try t.add(try t.mul(dense, dense), strided); // one value in both slots
    // The addend is recorded after the product, so this pair must not fuse.
    const late = try t.mul(squared, v[1]);
    return t.sum(try t.add(late, try t.tanh(v[0])));
}
const affine_shapes: []const []const usize = &.{ &.{ 3, 4 }, &.{ 3, 4 }, &.{4}, &.{ 4, 3 } };

test "fused multiply-add equals the eager tape, whatever the layouts" {
    for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
        try parity(affine, affine_shapes, &.{ 0, 1, 2, 3 }, policy, 3);
        try parity(affine, affine_shapes, &.{2}, policy, 3);
    }
}

test "a packed operand is reused until the session changes it" {
    var x = try Tensor.from(alloc, &.{ 1, 3 }, &.{ 1, 2, 3 });
    defer x.deinit();
    var frozen = try filled(&.{ 3, 20 }, 1);
    defer frozen.deinit();
    var w = try filled(&.{ 20, 2 }, 2);
    defer w.deinit();
    var ids: [3]ValueId = undefined;
    var loss: ValueId = undefined;
    var p = lowered: {
        var tape = Tape.init(alloc);
        defer tape.deinit();
        tape.policy = .fma_allowed;
        ids = .{ try tape.leaf(x, false), try tape.leaf(frozen, false), try tape.leaf(w, true) };
        loss = try tape.sum(try tape.matmul(try tape.matmul(ids[0], ids[1]), ids[2]));
        break :lowered try Program.lower(alloc, &tape, .{ .loss = loss, .targets = ids[2..] });
    };
    defer p.deinit();
    var s = try Session.bind(alloc, &p, &.{ .{ .id = ids[0], .t = x }, .{ .id = ids[1], .t = frozen }, .{ .id = ids[2], .t = w } });
    defer s.deinit();

    const first = (try s.run()).loss;
    try T.expectEqual(@as(u64, 2), s.packs);
    _ = try s.run();
    (try s.input(ids[0]))[0] = 4; // a left operand is never packed
    _ = try s.run();
    try T.expectEqual(@as(u64, 2), s.packs);
    _ = try s.train(.{ .sgd = .{ .lr = 0.1 } }); // its step changes w ...
    _ = try s.run();
    try T.expectEqual(@as(u64, 3), s.packs); // ... so w alone is repacked
    const before = (try s.run()).loss;
    for (try s.input(ids[1])) |*v| v.* = -v.*;
    const after = (try s.run()).loss;
    try T.expectEqual(@as(u64, 4), s.packs);
    try T.expectApproxEqAbs(-before, after, 1e-4);
    try T.expect(first != before);
}

test "partial targets differentiate only the paths to them" {
    try parity(mlp, mlp_shapes, &.{3}, .strict, 2);
    try parity(mlp, mlp_shapes, &.{1}, .fma_allowed, 2);
    try parity(structured, structured_shapes, &.{3}, .strict, 1);
}

test "training after the tape is destroyed matches eager training exactly" {
    for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
        var eager: [6]Tensor = undefined;
        var planned: [6]Tensor = undefined;
        for (mlp_shapes, 0..) |sh, i| {
            eager[i] = try filled(sh, i);
            planned[i] = try filled(sh, i);
        }
        defer for (&eager, &planned) |*a, *b| {
            a.deinit();
            b.deinit();
        };
        var eopt = try optim.Adam.init(alloc, eager[1..5], 0.01);
        defer eopt.deinit();
        var popt = try optim.Adam.init(alloc, planned[1..5], 0.01);
        defer popt.deinit();

        var ids: [6]ValueId = undefined;
        var p = lowered: {
            var tape = Tape.init(alloc);
            defer tape.deinit();
            tape.policy = policy;
            for (planned, 0..) |t, i| ids[i] = try tape.leaf(t, i >= 1 and i <= 4);
            const loss = try mlp(&tape, &ids);
            // Held by the tape: the session must refuse to write to them.
            var early = try Program.lower(alloc, &tape, .{ .loss = loss, .targets = ids[1..5] });
            defer early.deinit();
            var ports: [6]Port = undefined;
            for (&ports, ids, planned) |*port, id, t| port.* = .{ .id = id, .t = t };
            try T.expectError(error.Shared, Session.bind(alloc, &early, &ports));
            break :lowered try Program.lower(alloc, &tape, .{ .loss = loss, .targets = ids[1..5] });
        };
        defer p.deinit();
        var ports: [6]Port = undefined;
        for (&ports, ids, planned) |*port, id, t| port.* = .{ .id = id, .t = t };
        var s = try Session.bind(alloc, &p, &ports);
        defer s.deinit();
        try T.expectError(error.Shared, planned[1].set(0, 0));

        var first: f32 = 0;
        var last: f32 = 0;
        for (0..40) |step| {
            var e: [6]ValueId = undefined;
            var g = blk: {
                var tape = Tape.init(alloc);
                defer tape.deinit();
                tape.policy = policy;
                for (eager, 0..) |t, i| e[i] = try tape.leaf(t, i >= 1 and i <= 4);
                const loss = try mlp(&tape, &e);
                break :blk try tape.backward(alloc, loss);
            };
            defer g.deinit();
            eopt.begin();
            for (eager[1..5], 0..) |t, slot| try eopt.step(slot, t, g.get(e[slot + 1]).?);
            last = (try s.train(.{ .adam = &popt })).loss;
            if (step == 0) first = last;
            for (eager[1..5], planned[1..5]) |a, b| try T.expectEqualSlices(f32, a.st.data, b.st.data);
        }
        try T.expect(last < first);
    }
}

test "session owns the write path: inputs, labels, expiry and bad updates" {
    var x = try Tensor.from(alloc, &.{ 2, 2 }, &.{ 1, 0, 0, 1 });
    defer x.deinit();
    var w = try Tensor.from(alloc, &.{ 2, 2 }, &.{ 0, 0, 0, 0 });
    defer w.deinit();
    var ids: [2]ValueId = undefined;
    var loss: ValueId = undefined;
    var p = lowered: {
        var tape = Tape.init(alloc);
        defer tape.deinit();
        ids = .{ try tape.leaf(x, false), try tape.leaf(w, true) };
        loss = try tape.softmaxCrossEntropy(try tape.matmul(ids[0], ids[1]), &.{ 0, 1 });
        break :lowered try Program.lower(alloc, &tape, .{ .loss = loss, .targets = ids[1..] });
    };
    defer p.deinit();
    try T.expectError(error.Missing, Session.bind(alloc, &p, &.{.{ .id = ids[0], .t = x }}));
    try T.expectError(error.Aliased, Session.bind(alloc, &p, &.{ .{ .id = ids[0], .t = w }, .{ .id = ids[1], .t = w } }));
    var s = try Session.bind(alloc, &p, &.{ .{ .id = ids[0], .t = x }, .{ .id = ids[1], .t = w } });
    defer s.deinit();

    const a = try s.run();
    try T.expectApproxEqAbs(@as(f32, @log(2.0)), a.loss, 1e-6);
    const before = (try a.grad(ids[1]))[0];
    (try s.labels(loss))[0] = 1;
    const b = try s.run();
    try T.expectError(error.Expired, a.grad(ids[1]));
    try T.expect((try b.grad(ids[1]))[0] != before);
    try T.expectError(error.BadTarget, b.grad(ids[0]));
    try T.expectError(error.BadPort, s.input(ids[1])); // parameters are the optimizer's

    (try s.input(ids[0]))[0] = std.math.inf(f32);
    try T.expectError(error.NonFinite, s.train(.{ .sgd = .{ .lr = 1 } }));
    try T.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, w.st.data);
    (try s.input(ids[0]))[0] = 1;
    (try s.labels(loss))[0] = 9;
    try T.expectError(error.Bounds, s.train(.{ .sgd = .{ .lr = 1 } }));
    (try s.labels(loss))[0] = 0;
    _ = try s.train(.{ .sgd = .{ .lr = 1 } });
    try T.expect(w.st.data[0] > 0);
}

test "forward-only program with fused output, and lowering rejections" {
    var x = try Tensor.from(alloc, &.{ 1, 2 }, &.{ 1, -1 });
    defer x.deinit();
    var w = try Tensor.from(alloc, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
    defer w.deinit();
    var b = try Tensor.from(alloc, &.{2}, &.{ 3, 1 });
    defer b.deinit();
    var tape = Tape.init(alloc);
    var held = true;
    defer if (held) tape.deinit();
    tape.policy = .fma_allowed;
    const vx = try tape.leaf(x, false);
    const vw = try tape.leaf(w, true);
    const vb = try tape.leaf(b, true);
    const y = try tape.relu(try tape.add(try tape.matmul(vx, vw), vb));
    const loss = try tape.sum(y);
    const dead = try tape.leaf(b, true);
    try T.expectError(error.NotScalar, Program.lower(alloc, &tape, .{ .loss = y }));
    try T.expectError(error.NoRoot, Program.lower(alloc, &tape, .{}));
    try T.expectError(error.BadTarget, Program.lower(alloc, &tape, .{ .loss = loss, .targets = &.{dead} }));
    try T.expectError(error.BadTarget, Program.lower(alloc, &tape, .{ .loss = loss, .targets = &.{y} }));
    try T.expectError(error.Duplicate, Program.lower(alloc, &tape, .{ .loss = loss, .targets = &.{ vw, vw } }));

    var p = try Program.lower(alloc, &tape, .{ .outputs = &.{y} });
    defer p.deinit();
    tape.deinit();
    held = false;
    try T.expectEqual(@as(usize, 1), p.code.len); // matmul, bias and relu in one
    try T.expectEqual(@as(usize, 2 * @sizeOf(f32)), p.peak_bytes);
    var s = try Session.bind(alloc, &p, &.{ .{ .id = vx, .t = x }, .{ .id = vw, .t = w }, .{ .id = vb, .t = b } });
    defer s.deinit();
    const r = try s.run();
    try T.expectEqualSlices(f32, &.{ 1, 0 }, try r.value(y));
}

test "a worker team changes no bits" {
    const shapes: []const []const usize = &.{ &.{ 96, 64 }, &.{ 64, 72 }, &.{72} };
    var tensors: [3]Tensor = undefined;
    for (shapes, 0..) |sh, i| tensors[i] = try filled(sh, i);
    defer for (&tensors) |*t| t.deinit();
    comptime std.debug.assert(96 * 64 * 72 >= gemm.team_threshold);

    var team: gemm.Team = undefined;
    try team.start(T.io, 4);
    defer team.deinit();

    var ids: [3]ValueId = undefined;
    var p = lowered: {
        var tape = Tape.init(alloc);
        defer tape.deinit();
        tape.policy = .fma_allowed;
        for (tensors, 0..) |t, i| ids[i] = try tape.leaf(t, i != 0);
        const h = try tape.relu(try tape.add(try tape.matmul(ids[0], ids[1]), ids[2]));
        const loss = try tape.mean(try tape.mul(h, h));
        break :lowered try Program.lower(alloc, &tape, .{ .loss = loss, .targets = ids[1..] });
    };
    defer p.deinit();
    var s = try Session.bind(alloc, &p, &.{ .{ .id = ids[0], .t = tensors[0] }, .{ .id = ids[1], .t = tensors[1] }, .{ .id = ids[2], .t = tensors[2] } });
    defer s.deinit();

    const serial = try s.run();
    const loss = serial.loss;
    const w = try alloc.dupe(f32, try serial.grad(ids[1]));
    defer alloc.free(w);
    s.team = &team;
    for (0..8) |_| {
        const r = try s.run();
        try T.expectEqual(loss, r.loss);
        try T.expectEqualSlices(f32, w, try r.grad(ids[1]));
    }
    // The eager tape takes the same team.
    var tape = Tape.init(alloc);
    defer tape.deinit();
    tape.policy = .fma_allowed;
    tape.team = &team;
    const x = try tape.leaf(tensors[0], false);
    const v = try tape.leaf(tensors[1], true);
    const b = try tape.leaf(tensors[2], false);
    const h = try tape.relu(try tape.add(try tape.matmul(x, v), b));
    var g = try tape.backward(alloc, try tape.mean(try tape.mul(h, h)));
    defer g.deinit();
    try T.expectEqualSlices(f32, w, g.get(v).?);
}

test "accumulated micro-batches step like the whole batch" {
    // Mean loss over 4 rows, against two passes of 2 rows with half the rate.
    const xs = [_]f32{ 1, 0.5, -1, 2, 0.25, -0.5, 1.5, 1 };
    const ys = [_]f32{ 1, -1, 0.5, 2 };
    var weights: [2]Tensor = undefined;
    for (&weights) |*w| w.* = try Tensor.from(alloc, &.{ 2, 1 }, &.{ 0.25, -0.5 });
    defer for (&weights) |*w| w.deinit();

    var steps: [2][]const usize = .{ &.{4}, &.{ 2, 2 } };
    for (&steps, &weights) |batches, w| {
        var x = try Tensor.zeros(alloc, &.{ batches[0], 2 });
        defer x.deinit();
        var y = try Tensor.zeros(alloc, &.{ batches[0], 1 });
        defer y.deinit();
        var ids: [3]ValueId = undefined;
        var p = lowered: {
            var tape = Tape.init(alloc);
            defer tape.deinit();
            ids = .{ try tape.leaf(w, true), try tape.leaf(x, false), try tape.leaf(y, false) };
            const loss = try layers.mse(&tape, try tape.matmul(ids[1], ids[0]), ids[2]);
            break :lowered try Program.lower(alloc, &tape, .{ .loss = loss, .targets = ids[0..1] });
        };
        defer p.deinit();
        var s = try Session.bind(alloc, &p, &.{ .{ .id = ids[0], .t = w }, .{ .id = ids[1], .t = x }, .{ .id = ids[2], .t = y } });
        defer s.deinit();
        const sgd = session.Update{ .sgd = .{ .lr = 0.5 / @as(f32, @floatFromInt(batches.len)) } };
        try T.expectError(error.NothingAccumulated, s.apply(sgd));
        var row: usize = 0;
        for (batches) |n| {
            @memcpy(try s.input(ids[1]), xs[row * 2 ..][0 .. n * 2]);
            @memcpy(try s.input(ids[2]), ys[row..][0..n]);
            _ = try s.accumulate();
            row += n;
        }
        // A failing pass adds nothing.
        const before = try alloc.dupe(f32, try s.summed(ids[0]));
        defer alloc.free(before);
        (try s.input(ids[1]))[0] = std.math.nan(f32);
        try T.expectError(error.NonFinite, s.accumulate());
        try T.expectEqualSlices(f32, before, try s.summed(ids[0]));
        try s.apply(sgd);
        try T.expectEqual(@as(usize, 0), s.accumulated);
    }
    for (weights[0].st.data, weights[1].st.data) |a, b| try T.expectApproxEqAbs(a, b, 1e-6);
}

test "ids from another recording are rejected by programs and sessions" {
    var x = try Tensor.from(alloc, &.{2}, &.{ 1, 2 });
    defer x.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const old = try tape.leaf(x, true);
    tape.reset();
    const v = try tape.leaf(x, true);
    const loss = try tape.sum(v);
    try T.expectError(error.InvalidId, Program.lower(alloc, &tape, .{ .loss = loss, .targets = &.{old} }));
    // A sealed recording still lowers.
    try tape.seal();
    var p = try Program.lower(alloc, &tape, .{ .loss = loss, .targets = &.{v} });
    defer p.deinit();
    tape.reset();
    try T.expectError(error.InvalidId, Session.bind(alloc, &p, &.{.{ .id = old, .t = x }}));
    var s = try Session.bind(alloc, &p, &.{.{ .id = v, .t = x }});
    defer s.deinit();
    const r = try s.run();
    try T.expectError(error.InvalidId, r.grad(old));
    try T.expectEqualSlices(f32, &.{ 1, 1 }, try r.grad(v));
}

test "disjoint slices of one flat buffer train like separate tensors" {
    const init = [_]f32{ 0.25, -0.5, 0.75, 0.125, -0.25, 0.5, 0.1, -0.2 };
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 0.5, -1, 2, 0.25, -0.5 });
    defer x.deinit();
    var flat = try Tensor.from(alloc, &.{8}, &init);
    var w: Tensor = undefined;
    var b: Tensor = undefined;
    {
        defer flat.deinit(); // the session needs every handle to be a port
        var head = try flat.slice(0, 0, 6, 1);
        defer head.deinit();
        w = try head.reshape(&.{ 3, 2 });
        errdefer w.deinit();
        b = try flat.slice(0, 6, 2, 1);
    }
    defer w.deinit();
    defer b.deinit();
    var w2 = try Tensor.from(alloc, &.{ 3, 2 }, init[0..6]);
    defer w2.deinit();
    var b2 = try Tensor.from(alloc, &.{2}, init[6..]);
    defer b2.deinit();

    var trained: [2][2]Tensor = .{ .{ w, b }, .{ w2, b2 } };
    for (&trained) |params| {
        var ids: [3]ValueId = undefined;
        var p = lowered: {
            var tape = Tape.init(alloc);
            defer tape.deinit();
            ids = .{ try tape.leaf(x, false), try tape.leaf(params[0], true), try tape.leaf(params[1], true) };
            const y = try tape.add(try tape.matmul(ids[0], ids[1]), ids[2]);
            const loss = try tape.mean(try tape.mul(y, y));
            break :lowered try Program.lower(alloc, &tape, .{ .loss = loss, .targets = ids[1..] });
        };
        defer p.deinit();
        const ports = [_]Port{ .{ .id = ids[0], .t = x }, .{ .id = ids[1], .t = params[0] }, .{ .id = ids[2], .t = params[1] } };
        {
            // One handle too many on the parameter's storage.
            var extra = try params[0].retain();
            defer extra.deinit();
            try T.expectError(error.Shared, Session.bind(alloc, &p, &ports));
        }
        var s = try Session.bind(alloc, &p, &ports);
        defer s.deinit();
        for (0..10) |_| _ = try s.train(.{ .sgd = .{ .lr = 0.1 } });
    }
    try T.expectEqualSlices(f32, w2.st.data, w.st.data[0..6]);
    try T.expectEqualSlices(f32, b2.st.data, w.st.data[6..]);
}

test "overlapping trainable ports are rejected" {
    var flat = try Tensor.from(alloc, &.{4}, &.{ 1, 2, 3, 4 });
    var a: Tensor = undefined;
    var b: Tensor = undefined;
    {
        defer flat.deinit();
        a = try flat.slice(0, 0, 3, 1);
        errdefer a.deinit();
        b = try flat.slice(0, 1, 3, 1);
    }
    defer a.deinit();
    defer b.deinit();
    var ids: [2]ValueId = undefined;
    var p = lowered: {
        var tape = Tape.init(alloc);
        defer tape.deinit();
        ids = .{ try tape.leaf(a, true), try tape.leaf(b, true) };
        break :lowered try Program.lower(alloc, &tape, .{ .loss = try tape.sum(try tape.mul(ids[0], ids[1])), .targets = &ids });
    };
    defer p.deinit();
    try T.expectError(error.Aliased, Session.bind(alloc, &p, &.{ .{ .id = ids[0], .t = a }, .{ .id = ids[1], .t = b } }));
}

fn lifecycle(a: std.mem.Allocator) !void {
    var x = try Tensor.from(a, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
    defer x.deinit();
    var ids: [1]ValueId = undefined;
    var p = lowered: {
        var tape = Tape.init(a);
        defer tape.deinit();
        ids[0] = try tape.leaf(x, true);
        const logits = try tape.matmul(ids[0], try tape.constant(&.{ 2, 2 }, &.{ 1, 0, 0, 1 }));
        const loss = try tape.softmaxCrossEntropy(logits, &.{ 0, 1 });
        break :lowered try Program.lower(a, &tape, .{ .loss = loss, .targets = &ids });
    };
    defer p.deinit();
    var s = try Session.bind(a, &p, &.{.{ .id = ids[0], .t = x }});
    defer s.deinit();
    _ = try s.run();
}

test "lower and bind unwind on every allocation failure" {
    try T.checkAllAllocationFailures(alloc, lifecycle, .{});
}

fn convnet(t: *Tape, v: []const ValueId) !ValueId {
    // { x[2,6,6,2], k1[3,3,2,3], b[3], k2[2,2,3,4], w[16,5] }: two layers, so
    // the second needs the input pullback, with both kinds of pooling.
    const u = try t.add(try t.conv2d(v[0], v[1], .{ .padding = 1 }), v[2]);
    const p = try t.relu(try t.pool2d(u, .{ .size = 2, .stride = 2 }));
    const q = try t.pool2d(try t.conv2d(p, v[3], .{}), .{ .kind = .average, .size = 2, .stride = 1 });
    // A transposed image is a strided operand: copied through scratch.
    const r = try t.pool2d(try t.permute2(v[0], 1, 2), .{ .size = 3, .stride = 3 });
    const flat = try t.reshape(q, &.{ 2, 4 });
    const joined = try t.matmul(flat, try t.slice(v[4], 0, 0, 4, 1));
    const ce = try t.softmaxCrossEntropy(joined, &.{ 4, 1 });
    return t.add(try t.sum(r), ce);
}
const convnet_shapes: []const []const usize = &.{ &.{ 2, 6, 6, 2 }, &.{ 3, 3, 2, 3 }, &.{3}, &.{ 2, 2, 3, 4 }, &.{ 16, 5 } };

test "convolution and pooling programs equal the eager tape" {
    for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
        try parity(convnet, convnet_shapes, &.{ 0, 1, 2, 3, 4 }, policy, 0);
        // A frozen image: the input pullback of the first layer is pruned.
        try parity(convnet, convnet_shapes, &.{ 1, 3 }, policy, 0);
        // Only the second filter: its pullback reads a computed image, which
        // must therefore outlive the forward pass.
        try parity(convnet, convnet_shapes, &.{3}, policy, 0);
        try parity(stridedConv, strided_shapes, &.{1}, policy, 0);
    }
}

fn stridedConv(t: *Tape, v: []const ValueId) !ValueId {
    // { x[1,5,4,2], k[2,2,2,3] }: nothing else needs scratch, so the plan
    // must reserve it for the dense copy of the transposed image.
    return t.sum(try t.conv2d(try t.permute2(v[0], 1, 2), v[1], .{}));
}
const strided_shapes: []const []const usize = &.{ &.{ 1, 5, 4, 2 }, &.{ 2, 2, 2, 3 } };

fn convChain(t: *Tape, v: []const ValueId) !ValueId {
    // { x[1,4,4,1], k[3,3,1,2], b[2] }
    const u = try t.add(try t.conv2d(v[0], v[1], .{ .padding = 1 }), v[2]);
    return t.sum(try t.tanh(try t.pool2d(u, .{ .size = 2, .stride = 2 })));
}

test "gradients through convolution, bias and pooling match finite differences" {
    const shapes: []const []const usize = &.{ &.{ 1, 4, 4, 1 }, &.{ 3, 3, 1, 2 }, &.{2} };
    var tensors: [3]Tensor = undefined;
    for (shapes, &tensors, 0..) |sh, *t, i| t.* = try filled(sh, i + 1);
    defer for (&tensors) |*t| t.deinit();
    const eval = struct {
        fn loss(ts: *const [3]Tensor, grads: ?*autograd.Grads, ids: *[3]ValueId) !f32 {
            var tape = Tape.init(alloc);
            defer tape.deinit();
            for (ids, ts) |*id, t| id.* = try tape.leaf(t, true);
            const out = try convChain(&tape, ids);
            if (grads) |g| g.* = try tape.backward(alloc, out);
            return (try tape.value(out)).st.data[0];
        }
    }.loss;
    var ids: [3]ValueId = undefined;
    var grads: autograd.Grads = undefined;
    _ = try eval(&tensors, &grads, &ids);
    defer grads.deinit();
    var saved: [3][]f32 = undefined;
    for (&saved, ids) |*s, id| s.* = @constCast(grads.get(id).?);
    const h = 1.0 / 256.0;
    for (&tensors, saved) |*t, g| {
        for (t.st.data, g) |*v, want| {
            const old = v.*;
            var other: [3]ValueId = undefined;
            v.* = old + h;
            const hi = try eval(&tensors, null, &other);
            v.* = old - h;
            const lo = try eval(&tensors, null, &other);
            v.* = old;
            try T.expectApproxEqAbs((hi - lo) / (2 * h), want, 2e-3);
        }
    }
}

fn sequence(t: *Tape, v: []const ValueId) !ValueId {
    // { x[3,4], gain[4], w[4,4], a[3,4] }: the row maps and the scan.
    const n = try t.mul(try t.layerNorm(try t.reverse(v[0], 1), 1e-5), v[1]);
    const p = try t.softmax(try t.permute2(try t.matmul(n, v[2]), 0, 1));
    const h = try t.scan(try t.permute2(p, 0, 1), try t.tanh(v[3]), 0.25);
    return t.sum(try t.mul(try t.scan(h, h, 0), v[0]));
}
const sequence_shapes: []const []const usize = &.{ &.{ 3, 4 }, &.{4}, &.{ 4, 4 }, &.{ 3, 4 } };

test "layer norm, softmax and scan programs equal the eager tape" {
    for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
        try parity(sequence, sequence_shapes, &.{ 0, 1, 2, 3 }, policy, 0);
        try parity(sequence, sequence_shapes, &.{3}, policy, 0);
        try parity(sequence, sequence_shapes, &.{1}, policy, 0);
    }
}

// { x[2,4,8,2], k[3,3,2,8], b[8], w[64,5] }
const block_shapes: []const []const usize = &.{ &.{ 2, 4, 8, 2 }, &.{ 3, 3, 2, 8 }, &.{8}, &.{ 64, 5 } };

fn blockOf(t: *Tape, v: []const ValueId, x: ValueId) !ValueId {
    const u = try t.add(try t.conv2d(x, v[1], .{ .padding = 1 }), v[2]);
    return t.relu(try t.pool2d(u, .{ .size = 2, .stride = 2 }));
}

fn classify(t: *Tape, v: []const ValueId, p: ValueId) !ValueId {
    return t.softmaxCrossEntropy(try t.matmul(try t.reshape(p, &.{ 2, 64 }), v[3]), &.{ 4, 1 });
}

fn block(t: *Tape, v: []const ValueId) !ValueId {
    return classify(t, v, try blockOf(t, v, v[0]));
}

fn blockOfStrided(t: *Tape, v: []const ValueId) !ValueId {
    // A transposed image is strided, so the block reads a copy from scratch.
    return classify(t, v, try blockOf(t, v, try t.permute2(v[0], 1, 2)));
}

fn sharedBias(t: *Tape, v: []const ValueId) !ValueId {
    // The bias has a second use, so the block stays unfused.
    return t.add(try block(t, v), try t.sum(v[2]));
}

test "a fused convolution block equals the eager tape" {
    for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
        try parity(block, block_shapes, &.{ 1, 2, 3 }, policy, 1);
        // Only one of the two gradients wanted.
        try parity(block, block_shapes, &.{1}, policy, 1);
        try parity(block, block_shapes, &.{2}, policy, 1);
        // Neither: the block runs forward only and keeps no winners.
        try parity(block, block_shapes, &.{3}, policy, 1);
        try parity(blockOfStrided, block_shapes, &.{ 1, 2 }, policy, 1);
        // An image that needs a gradient, or a second use, prevents fusion.
        try parity(block, block_shapes, &.{ 0, 1, 2 }, policy, 0);
        try parity(sharedBias, block_shapes, &.{ 1, 2 }, policy, 0);
    }
}

// { x[3,4,4,9], k1[3,3,9,8], k2[1,1,8,8], gain[8], shift[8], w[8,5] }: a small
// residual block with batch norm, a matrix-route convolution under fma, and
// global average pooling.
const residual_shapes: []const []const usize = &.{ &.{ 3, 4, 4, 9 }, &.{ 3, 3, 9, 8 }, &.{ 1, 1, 8, 8 }, &.{8}, &.{8}, &.{ 8, 5 } };

fn residual(t: *Tape, v: []const ValueId) !ValueId {
    const a = try t.conv2d(v[0], v[1], .{ .padding = 1 });
    const n = try t.add(try t.mul(try t.batchNorm(a, 1e-5), v[3]), v[4]);
    const b = try t.conv2d(try t.relu(n), v[2], .{});
    const joined = try t.relu(try t.add(b, a));
    const pooled = try t.reshape(try t.pool2d(joined, .{ .kind = .average, .size = 4, .stride = 4 }), &.{ 3, 8 });
    return t.softmaxCrossEntropy(try t.matmul(pooled, v[5]), &.{ 1, 4, 0 });
}

test "a residual block with batch norm equals the eager tape" {
    // The one fusion is the gain and shift of the norm, as mul + add.
    for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
        try parity(residual, residual_shapes, &.{ 0, 1, 2, 3, 4, 5 }, policy, 1);
        try parity(residual, residual_shapes, &.{1}, policy, 1);
        try parity(residual, residual_shapes, &.{ 2, 3 }, policy, 1);
    }
}

fn causalStack(t: *Tape, v: []const ValueId) !ValueId {
    const h = try t.conv1d(v[0], v[1], .{ .padding = .causal, .dilation = 2 });
    const y = try t.conv1d(try t.relu(h), v[2], .{ .padding = .same, .stride = 2 });
    return t.sum(try t.mul(y, y));
}

test "temporal stack lowers with both gradients and no execution allocations" {
    const shapes: []const []const usize = &.{ &.{ 2, 11, 3 }, &.{ 3, 3, 9 }, &.{ 2, 9, 2 } };
    try parity(causalStack, shapes, &.{ 0, 1, 2 }, .strict, 0);
    try parity(causalStack, shapes, &.{ 1, 2 }, .fma_allowed, 0);
}

test "causal dilated time taps, input and parameter adjoints and streaming agree" {
    const temporal = @import("../ops/temporal.zig");
    const input = [_]f32{ 1, 2, 3, 4, 5 };
    const taps = [_]f32{ 2, 3, 4 };
    var x = try Tensor.from(alloc, &.{ 1, 5, 1 }, &input);
    defer x.deinit();
    var w = try Tensor.from(alloc, &.{ 3, 1, 1 }, &taps);
    defer w.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const a = try tape.leaf(x, true);
    const b = try tape.leaf(w, true);
    const y = try tape.conv1d(a, b, .{ .padding = .causal, .dilation = 2 });
    const data = (try (try tape.value(y)).span()).?;
    try T.expectEqualSlices(f32, &.{ 4, 8, 15, 22, 31 }, data);
    var g = try tape.backwardSeeded(alloc, y, &input);
    defer g.deinit();
    try T.expectEqualSlices(f32, &.{ 23, 20, 27, 16, 20 }, g.get(a).?);
    try T.expectEqualSlices(f32, &.{ 5, 26, 55 }, g.get(b).?);
    var memory: [10]f32 = undefined;
    var stream = try temporal.Stream.init(3, 1, 1, 2, &taps, &memory);
    var out: [5]f32 = undefined;
    try stream.process(&input, &out);
    try T.expectEqualSlices(f32, data, &out);
}
