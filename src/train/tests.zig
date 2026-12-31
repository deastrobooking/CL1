//! Guide 07's module is the oracle for the engine optimizer: the same
//! gradients must give the same checkpoint bytes, before and after a step.
const std = @import("std");
const guide = @import("../guides/g07_optim.zig");
const optimizer = @import("optimizer.zig");
const autograd = @import("../autograd/tape.zig");
const program = @import("../compile/program.zig");
const session = @import("../compile/session.zig");
const core = @import("../core/tensor.zig");
const cpu = @import("../ops/cpu.zig");

const Optimizer = optimizer.Optimizer;
const T = std.testing;
const alloc = T.allocator;

const groups = [_]optimizer.Group{ .{ .key = 11, .len = 5, .decay = 0.02 }, .{ .key = 12, .len = 2, .lr_mul = 0.5 }, .{ .key = 13, .len = 1 } };
const Oracle = guide.Optimizer(8, 3);

fn config(algorithm: optimizer.Algorithm, curve: optimizer.Curve) optimizer.Config {
    return .{
        .schema = 909,
        .algorithm = algorithm,
        .schedule = .{ .curve = curve, .peak = 0.05, .floor = 0.001, .warm = 3, .span = 11 },
        .groups = &groups,
        .momentum = 0.7,
        .clip = 0.9,
    };
}

fn oracleConfig(algorithm: optimizer.Algorithm, curve: optimizer.Curve) Oracle.Config {
    const c = config(algorithm, curve);
    var out: [3]guide.Group = undefined;
    var end: usize = 0;
    for (groups, &out) |g, *o| {
        end += g.len;
        o.* = .{ .key = g.key, .end = end, .lr_mul = g.lr_mul, .decay = g.decay };
    }
    const s = c.schedule;
    return .{
        .schema = c.schema,
        .algorithm = @fromBackingInt(@backingInt(algorithm)),
        .schedule = .{ .curve = @fromBackingInt(@backingInt(curve)), .peak = s.peak, .floor = s.floor, .warm = s.warm, .span = s.span, .gamma = s.gamma },
        .groups = out,
        .momentum = c.momentum,
        .clip = c.clip,
    };
}

fn split(theta: *[8]f32) [3][]f32 {
    return .{ theta[0..5], theta[5..7], theta[7..] };
}

fn expectSame(o: *Optimizer, params: []const []const f32, oracle: *const Oracle) !void {
    var want: [Oracle.bytes]u8 = undefined;
    var got: [Oracle.bytes]u8 = undefined;
    try oracle.encode(&want);
    try T.expectEqual(@as(usize, Oracle.bytes), o.encodedLen());
    try o.encode(params, &got);
    try T.expectEqualSlices(u8, &want, &got);
}

test "checkpoint bytes match the guide for every algorithm and curve" {
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    for (std.enums.values(optimizer.Algorithm)) |algorithm| {
        for (std.enums.values(optimizer.Curve)) |curve| {
            var theta: [8]f32 = .{ 1, -2, 0.5, 3, -0.25, 1.5, -1, 0 };
            var parts = split(&theta);
            var o = try Optimizer.init(alloc, config(algorithm, curve), 5);
            defer o.deinit();
            var oracle = try Oracle.init(oracleConfig(algorithm, curve), theta, 5);
            for (0..25) |k| {
                for (0..1 + k % 3) |micro| {
                    var g: [8]f32 = undefined;
                    for (&g) |*x| x.* = r.floatNorm(f32);
                    const grads = split(&g);
                    try o.add(&grads, micro + 1, k);
                    try oracle.add(.{ grads[0], grads[1], grads[2] }, micro + 1, k);
                }
                try expectSame(&o, &parts, &oracle);
                const a = try o.step(&parts);
                const b = try oracle.step();
                try T.expect(a.step == b.step and a.samples == b.samples and a.lr == b.lr and a.norm == b.norm and a.scale == b.scale);
                try T.expectEqualSlices(f32, &oracle.theta, &theta);
                try expectSame(&o, &parts, &oracle);
            }
        }
    }
}

test "a rejected update, gradient or checkpoint changes nothing" {
    var theta: [8]f32 = .{ 1, -2, 0.5, 3, -0.25, 1.5, -1, 0 };
    var parts = split(&theta);
    var cfg = config(.adamw, .constant);
    cfg.clip = 0;
    cfg.schedule.peak = 2;
    var o = try Optimizer.init(alloc, cfg, 5);
    defer o.deinit();
    try T.expectError(error.Empty, o.step(&parts));

    var g: [8]f32 = @splat(1);
    var grads = split(&g);
    g[7] = std.math.nan(f32);
    try T.expectError(error.NonFinite, o.add(&grads, 1, 9));
    g[7] = 1;
    try T.expectError(error.BadCount, o.add(&grads, 0, 9));
    try T.expectError(error.Shape, o.add(grads[0..2], 1, 9));
    try T.expect(o.pending == 0 and o.cursor == 0 and o.rng == 5 and o.sum[0] == 0);

    try o.add(&grads, 1, 9);
    _ = try o.step(&parts);
    try o.add(&grads, 2, 10);
    const good = try alloc.alloc(u8, o.encodedLen());
    defer alloc.free(good);
    try o.encode(&parts, good);
    const kept = theta;

    // The last weight overflows f32 only after the earlier ones are staged.
    theta[7] = std.math.floatMax(f32);
    g = @splat(0);
    g[7] = -std.math.floatMax(f32);
    cfg.schedule.peak = 1e39;
    var huge = try Optimizer.init(alloc, cfg, 5);
    defer huge.deinit();
    try huge.add(&grads, 1, 0);
    const before = theta;
    try T.expectError(error.NonFinite, huge.step(&parts));
    try T.expectEqualSlices(f32, &before, &theta);
    try T.expect(huge.steps == 0 and huge.pending == 1 and huge.m[0] == 0);
    theta = kept;

    const bad = try alloc.dupe(u8, good);
    defer alloc.free(bad);
    bad[5] ^= 1;
    try T.expectError(error.Checksum, o.restore(bad, &parts));
    try T.expectError(error.Length, o.restore(good[0 .. good.len - 1], &parts));
    // A negative second moment under a valid checksum: the last element, so
    // a restore that checked as it copied would already have written.
    @memcpy(bad, good);
    const v_last = o.head.len + 32 + 4 * 8 + 8 * 8 + 7 * 8;
    std.mem.writeInt(u64, bad[v_last..][0..8], @bitCast(@as(f64, -1)), .little);
    std.mem.writeInt(u32, bad[bad.len - 4 ..][0..4], std.hash.Crc32.hash(bad[0 .. bad.len - 4]), .little);
    theta[0] = 77;
    o.m[0] = 66;
    try T.expectError(error.BadState, o.restore(bad, &parts));
    try T.expect(theta[0] == 77 and o.m[0] == 66);
    var other = try Optimizer.init(alloc, config(.sgd, .constant), 0);
    defer other.deinit();
    try T.expectError(error.Incompatible, other.restore(good, &parts));
    try o.restore(good, &parts);
    try T.expectEqualSlices(f32, &kept, &theta);
    try T.expect(o.pending == 2 and o.cursor == 3 and o.steps == 1 and o.rng == 10);
}

test "a session steps, saves and restores a fused model without allocating" {
    var x = try core.Tensor.zeros(alloc, &.{ 3, 4 });
    defer x.deinit();
    for (x.st.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.25 - 0.5;
    var w = try core.Tensor.zeros(alloc, &.{ 4, 3 });
    defer w.deinit();
    for (w.st.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.125 - 0.25;
    var b = try core.Tensor.zeros(alloc, &.{3});
    defer b.deinit();

    var p: program.Program = undefined;
    var ids: [3]autograd.ValueId = undefined;
    var logits: autograd.ValueId = undefined;
    var loss: autograd.ValueId = undefined;
    {
        var tape = autograd.Tape.init(alloc);
        defer tape.deinit();
        tape.policy = .fma_allowed;
        const xv = try tape.leaf(x, false);
        ids = .{ xv, try tape.leaf(w, true), try tape.leaf(b, true) };
        logits = try tape.add(try tape.matmul(ids[0], ids[1]), ids[2]);
        loss = try tape.softmaxCrossEntropy(logits, &.{ 0, 1, 2 });
        p = try program.Program.lower(alloc, &tape, .{ .loss = loss, .targets = ids[1..], .outputs = &.{logits} });
    }
    defer p.deinit();
    var s = try session.Session.bind(alloc, &p, &.{ .{ .id = ids[0], .t = x }, .{ .id = ids[1], .t = w }, .{ .id = ids[2], .t = b } });
    defer s.deinit();

    const named = [_]optimizer.Group{ .{ .key = 1, .len = 12 }, .{ .key = 2, .len = 3 } };
    var opt = try Optimizer.init(alloc, .{ .schema = 1, .algorithm = .adam, .schedule = .{ .peak = 0.1 }, .groups = &named }, 0);
    defer opt.deinit();

    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();

    // The forward pass alone: same loss and outputs, no gradients.
    const full = try s.run();
    var want: [9]f32 = undefined;
    @memcpy(&want, try full.value(logits));
    const full_loss = full.loss;
    const fwd = try s.forward();
    try T.expectEqual(full_loss, fwd.loss);
    try T.expectEqualSlices(f32, &want, try fwd.value(logits));
    try T.expectError(error.NotReadable, fwd.grad(ids[1]));
    try T.expectError(error.Expired, full.grad(ids[1]));

    // After bind, neither the program nor the optimizer allocates.
    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    const held = s.arena.child_allocator;
    s.arena.child_allocator = failing.allocator();
    defer s.arena.child_allocator = held;

    const update = struct {
        fn once(se: *session.Session, o: *Optimizer, all: []const autograd.ValueId) !f32 {
            const r = try se.run();
            try o.add(&.{ try r.grad(all[1]), try r.grad(all[2]) }, 3, 0);
            _ = try se.step(o, all[1..]);
            return r.loss;
        }
    }.once;
    const first = try update(&s, &opt, &ids);
    const packs = s.packs;
    try s.save(&opt, ids[1..], T.io, tmp.dir, "state.bin");
    const second = try update(&s, &opt, &ids);
    const third = try update(&s, &opt, &ids);
    try T.expect(second < first and third < second);
    // The weights changed, so the packed copy was redone.
    try T.expect(s.packs > packs);
    var moved: [9]f32 = undefined;
    @memcpy(&moved, try (try s.forward()).value(logits));

    // Restoring replays the same two updates bit for bit, which also shows
    // that no stale packed weights survive a restore.
    try s.load(&opt, ids[1..], T.io, tmp.dir, "state.bin");
    try T.expectEqual(second, try update(&s, &opt, &ids));
    try T.expectEqual(third, try update(&s, &opt, &ids));
    try T.expectEqualSlices(f32, &moved, try (try s.forward()).value(logits));

    try T.expectError(error.Duplicate, s.step(&opt, &.{ ids[1], ids[1] }));
    try T.expectError(error.BadTarget, s.step(&opt, &.{ ids[0], ids[2] }));
    try T.expectError(error.Shape, s.step(&opt, &.{ ids[2], ids[1] }));
}

test "ignored rows give the loss and gradients of the shorter batch" {
    const full = [_]f32{ 1, 2, -1, 0.5, 0, 3, 9, -9, 4, 2, 2, 2 };
    var losses: [2]f32 = undefined;
    var grads: [2][12]f32 = @splat(@splat(0));
    for ([_]usize{ 4, 2 }, 0..) |rows, k| {
        var t = try core.Tensor.zeros(alloc, &.{ rows, 3 });
        defer t.deinit();
        @memcpy(t.st.data, full[0 .. rows * 3]);
        const targets = [_]u32{ 2, 0, cpu.ignore_label, cpu.ignore_label };
        losses[k] = try cpu.softmaxCrossEntropy(t, targets[0..rows], grads[k][0 .. rows * 3], 1);
    }
    try T.expectEqual(losses[1], losses[0]);
    try T.expectEqualSlices(f32, &grads[1], &grads[0]);
    var t = try core.Tensor.zeros(alloc, &.{ 1, 3 });
    defer t.deinit();
    try T.expectError(error.Shape, cpu.softmaxCrossEntropy(t, &.{cpu.ignore_label}, null, 1));
}
