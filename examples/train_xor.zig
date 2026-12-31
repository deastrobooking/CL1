//! Trains a 2-8-1 tanh MLP on XOR with Adam.  Run: zig build example
//!
//! Shows the whole loop: bind parameters to a tape, run forward, take
//! gradients, release the tape (which unpins the parameters), then step.
const std = @import("std");
const cl1 = @import("cl1");

const Tensor = cl1.Tensor;
const Tape = cl1.Tape;
const Linear = cl1.nn.layers.Linear;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    var x = try Tensor.from(gpa, &.{ 4, 2 }, &.{ 0, 0, 0, 1, 1, 0, 1, 1 });
    defer x.deinit();
    var y = try Tensor.from(gpa, &.{ 4, 1 }, &.{ 0, 1, 1, 0 });
    defer y.deinit();

    var l1 = try Linear.init(gpa, 2, 8, rng);
    defer l1.deinit();
    var l2 = try Linear.init(gpa, 8, 1, rng);
    defer l2.deinit();
    const params = [_]Tensor{ l1.w, l1.b, l2.w, l2.b };
    var opt = try cl1.nn.optim.Adam.init(gpa, &params, 0.05);
    defer opt.deinit();

    var loss_value: f32 = 0;
    for (0..401) |epoch| {
        var ids: [4]cl1.ValueId = undefined;
        var grads = step: {
            var tape = Tape.init(gpa);
            defer tape.deinit();
            const p1 = try l1.bind(&tape);
            const p2 = try l2.bind(&tape);
            ids = .{ p1.w, p1.b, p2.w, p2.b };
            const hidden = try tape.tanh(try Linear.forward(&tape, p1, try tape.leaf(x, false)));
            const pred = try Linear.forward(&tape, p2, hidden);
            const loss = try cl1.nn.layers.mse(&tape, pred, try tape.leaf(y, false));
            loss_value = try (try tape.value(loss)).get(0);
            break :step try tape.backward(gpa, loss);
        };
        defer grads.deinit();
        opt.begin();
        for (params, ids, 0..) |p, id, slot| try opt.step(slot, p, grads.get(id).?);
        if (epoch % 50 == 0) std.debug.print("epoch {d:>3}  loss {d:.6}\n", .{ epoch, loss_value });
    }

    var tape = Tape.init(gpa);
    defer tape.deinit();
    const p1 = try l1.bind(&tape);
    const p2 = try l2.bind(&tape);
    const out = try Linear.forward(&tape, p2, try tape.tanh(try Linear.forward(&tape, p1, try tape.leaf(x, false))));
    std.debug.print("\n  x0 x1   target   prediction\n", .{});
    for (0..4) |i| {
        std.debug.print("   {d}  {d}      {d}      {d:.4}\n", .{ try x.get(i * 2), try x.get(i * 2 + 1), try y.get(i), try (try tape.value(out)).get(i) });
    }
    if (loss_value > 1e-2) return error.DidNotConverge;
}
