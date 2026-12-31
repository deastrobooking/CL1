//! Three-class classifier on synthetic 2-D clusters, then an int8 check.
//! Run: zig build classify
//!
//! Exercises lowering to a prepared program, fused softmax cross-entropy,
//! AdamW, the packed FMA matmul, and the shared quantizer.
const std = @import("std");
const cl1 = @import("cl1");

const Tensor = cl1.Tensor;
const Tape = cl1.Tape;
const Linear = cl1.nn.layers.Linear;
const quant = cl1.quant;

const n = 300;
const classes = 3;

fn logits(tape: *Tape, l1: Linear, l2: Linear, x: Tensor, ids: ?*[4]cl1.ValueId, xid: ?*cl1.ValueId) !cl1.ValueId {
    const p1 = try l1.bind(tape);
    const p2 = try l2.bind(tape);
    if (ids) |out| out.* = .{ p1.w, p1.b, p2.w, p2.b };
    const input = try tape.leaf(x, false);
    if (xid) |out| out.* = input;
    const hidden = try tape.relu(try Linear.forward(tape, p1, input));
    return Linear.forward(tape, p2, hidden);
}

fn accuracy(gpa: std.mem.Allocator, l1: Linear, l2: Linear, x: Tensor, y: []const u32) !f32 {
    var tape = Tape.init(gpa);
    defer tape.deinit();
    tape.policy = .fma_allowed;
    const out = try tape.value(try logits(&tape, l1, l2, x, null, null));
    var hits: usize = 0;
    for (y, 0..) |want, i| {
        var best: u32 = 0;
        for (1..classes) |c| {
            if (try out.get(i * classes + c) > try out.get(i * classes + best)) best = @intCast(c);
        }
        hits += @intFromBool(best == want);
    }
    return @as(f32, @floatFromInt(hits)) / @as(f32, @floatFromInt(y.len));
}

/// Replaces a weight tensor by its int8 quantize-dequantize image.
fn quantizeInPlace(t: Tensor) !quant.Params {
    var lo = std.math.inf(f32);
    var hi = -std.math.inf(f32);
    quant.observe(t.st.data, &lo, &hi);
    const p = quant.Params.symmetric(lo, hi);
    const dst = try t.writable();
    quant.fakeQuant(dst, dst, p);
    return p;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var prng = std.Random.DefaultPrng.init(1);
    const rng = prng.random();

    var x = try Tensor.zeros(gpa, &.{ n, 2 });
    defer x.deinit();
    var y: [n]u32 = undefined;
    const centers = [classes][2]f32{ .{ -1.5, -1 }, .{ 1.5, -1 }, .{ 0, 1.5 } };
    for (0..n) |i| {
        const c = i % classes;
        y[i] = @intCast(c);
        try x.set(i * 2, centers[c][0] + 0.6 * rng.floatNorm(f32));
        try x.set(i * 2 + 1, centers[c][1] + 0.6 * rng.floatNorm(f32));
    }

    var l1 = try Linear.init(gpa, 2, 16, rng);
    defer l1.deinit();
    var l2 = try Linear.init(gpa, 16, classes, rng);
    defer l2.deinit();
    const params = [_]Tensor{ l1.w, l1.b, l2.w, l2.b };
    var opt = try cl1.nn.optim.Adam.init(gpa, &params, 0.02);
    defer opt.deinit();
    opt.weight_decay = 1e-3;

    // Record the step once, lower it, and drop the tape. Every later step
    // replays the same program on the same memory.
    var ids: [4]cl1.ValueId = undefined;
    var xid: cl1.ValueId = undefined;
    var program = lowered: {
        var tape = Tape.init(gpa);
        defer tape.deinit();
        tape.policy = .fma_allowed;
        const out = try logits(&tape, l1, l2, x, &ids, &xid);
        const loss = try tape.softmaxCrossEntropy(out, &y);
        break :lowered try cl1.Program.lower(gpa, &tape, .{ .loss = loss, .targets = &ids });
    };
    defer program.deinit();
    {
        // The session holds the parameters until the end of this block.
        var session = try cl1.Session.bind(gpa, &program, &.{
            .{ .id = xid, .t = x },
            .{ .id = ids[0], .t = l1.w },
            .{ .id = ids[1], .t = l1.b },
            .{ .id = ids[2], .t = l2.w },
            .{ .id = ids[3], .t = l2.b },
        });
        defer session.deinit();
        for (0..201) |epoch| {
            const r = try session.train(.{ .adam = &opt });
            if (epoch % 50 == 0) std.debug.print("epoch {d:>3}  loss {d:.4}\n", .{ epoch, r.loss });
        }
    }
    std.debug.print("program: {d} instructions, {d} fused, {d} bytes planned\n", .{ program.code.len, program.fused, program.peak_bytes });

    const float_acc = try accuracy(gpa, l1, l2, x, &y);
    const p1 = try quantizeInPlace(l1.w);
    const p2 = try quantizeInPlace(l2.w);
    const int8_acc = try accuracy(gpa, l1, l2, x, &y);
    std.debug.print("\naccuracy, f32 weights          {d:.3}\n", .{float_acc});
    std.debug.print("accuracy, int8 weights (PTQ)   {d:.3}   scales {d:.5} {d:.5}\n", .{ int8_acc, p1.scale, p2.scale });
    if (float_acc < 0.9 or int8_acc < float_acc - 0.02) return error.QualityGate;
}
