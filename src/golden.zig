//! The engine against an outside reference.
//!
//! `testdata/golden.bin` holds inputs and outputs computed by NumPy
//! (tools/golden.py). Nothing in that script shares code or derivations with
//! the engine: products and losses are float64 NumPy, gradients are float64
//! central differences, integer paths are Python integers. Float results are
//! compared with a tolerance; quantizer and int8 results must be equal.
//!
//! NumPy is not PyTorch. Agreement here covers arithmetic and conventions
//! (rounding, layouts, the published AdamW rule), not a framework's kernels.
const std = @import("std");
const core = @import("core/tensor.zig");
const autograd = @import("autograd/tape.zig");
const cpu = @import("ops/cpu.zig");
const optim = @import("nn/optim.zig");
const quant = @import("quant/quant.zig");
const idx = @import("data/idx.zig");
const schema = @import("ops/schema.zig");

const Tensor = core.Tensor;
const Tape = autograd.Tape;
const T = std.testing;
const alloc = T.allocator;

/// Reads the records in file order into one arena.
const Reader = struct {
    bytes: []const u8 = @embedFile("testdata/golden.bin"),
    at: usize = 0,
    arena: std.heap.ArenaAllocator = .init(alloc),

    fn take(r: *Reader, comptime E: type, kind: u32) ![]E {
        if (r.bytes.len - r.at < 8) return error.EndOfGolden;
        if (std.mem.readInt(u32, r.bytes[r.at..][0..4], .little) != kind) return error.GoldenOrder;
        const n = std.mem.readInt(u32, r.bytes[r.at + 4 ..][0..4], .little);
        const out = try r.arena.allocator().alloc(E, n);
        for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, r.bytes[r.at + 8 + 4 * i ..][0..4], .little));
        r.at += 8 + 4 * @as(usize, n);
        return out;
    }
    fn floats(r: *Reader) ![]f32 {
        return r.take(f32, 0);
    }
    fn ints(r: *Reader) ![]i32 {
        return r.take(i32, 1);
    }
    fn tensor(r: *Reader, shape: []const usize) !Tensor {
        return Tensor.from(r.arena.allocator(), shape, try r.floats());
    }
};

fn close(want: []const f32, got: []const f32, tol: f32) !void {
    try T.expectEqual(want.len, got.len);
    for (want, got) |a, b| try T.expectApproxEqAbs(a, b, tol);
}

test "golden: every kernel and convention against NumPy" {
    var r = Reader{};
    defer r.arena.deinit();
    const arena = r.arena.allocator();

    // 1. Matrix product, both numeric policies.
    {
        const a = try r.tensor(&.{ 5, 7 });
        const b = try r.tensor(&.{ 7, 3 });
        const want = try r.floats();
        for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
            var tape = Tape.init(alloc);
            defer tape.deinit();
            tape.policy = policy;
            const c = try tape.matmul(try tape.leaf(a, false), try tape.leaf(b, false));
            try close(want, (try tape.value(c)).st.data, 1e-5);
        }
    }

    // 2. Softmax cross-entropy: value and gradient.
    {
        const logits = try r.tensor(&.{ 4, 5 });
        const targets = try r.ints();
        const loss = try r.floats();
        const grad = try r.floats();
        var tape = Tape.init(alloc);
        defer tape.deinit();
        const z = try tape.leaf(logits, true);
        const ce = try tape.softmaxCrossEntropy(z, @ptrCast(targets));
        try T.expectApproxEqAbs(loss[0], try (try tape.value(ce)).get(0), 1e-6);
        var g = try tape.backward(alloc, ce);
        defer g.deinit();
        try close(grad, g.get(z).?, 1e-6);
    }

    // 3. Softmax, layer norm, and the layer-norm gradient.
    {
        const x = try r.tensor(&.{ 3, 6 });
        const w = try r.tensor(&.{ 3, 6 });
        const soft = try r.floats();
        const norm = try r.floats();
        const grad = try r.floats();
        var tape = Tape.init(alloc);
        defer tape.deinit();
        const vx = try tape.leaf(x, true);
        try close(soft, (try tape.value(try tape.softmax(vx))).st.data, 1e-6);
        const n = try tape.layerNorm(vx, 1e-5);
        try close(norm, (try tape.value(n)).st.data, 1e-5);
        var g = try tape.backward(alloc, try tape.sum(try tape.mul(n, try tape.leaf(w, false))));
        defer g.deinit();
        try close(grad, g.get(vx).?, 1e-4);
    }

    // 4. Quantizer: exact, ties included.
    {
        const x = try r.floats();
        for (0..2) |_| {
            const p = quant.Params{ .scale = (try r.floats())[0], .zero_point = (try r.ints())[0] };
            const codes = try r.ints();
            const back = try r.floats();
            const fake = try arena.alloc(f32, x.len);
            quant.fakeQuant(x, fake, p);
            for (x, codes, back, fake) |v, q, d, f| {
                try T.expectEqual(q, quant.quantize(v, p));
                try T.expectEqual(d, f);
            }
        }
    }

    // 5. Int8 product and fixed-point rescale: exact.
    {
        const a = try r.ints();
        const b = try r.ints();
        const acc = try r.ints();
        const qa = try arena.alloc(i8, a.len);
        const qb = try arena.alloc(i8, b.len);
        for (a, qa) |v, *q| q.* = @intCast(v);
        for (b, qb) |v, *q| q.* = @intCast(v);
        const got = try arena.alloc(i32, acc.len);
        quant.gemmI8(5, 37, 6, qa, qb, got);
        try T.expectEqualSlices(i32, acc, got);
        for (0..4) |_| {
            const real = (try r.floats())[0];
            const ms = try r.ints();
            const out = try r.ints();
            // The file holds the factor as f32; that f32 is what both sides scale by
            // only when it is exact, so compare the multiplier of the f64 literal.
            const literal: f64 = switch (@as(u32, @bitCast(real))) {
                @as(u32, @bitCast(@as(f32, 0.0123))) => 0.0123,
                @as(u32, @bitCast(@as(f32, 0.5))) => 0.5,
                @as(u32, @bitCast(@as(f32, 0.74))) => 0.74,
                @as(u32, @bitCast(@as(f32, 3.1e-5))) => 3.1e-5,
                else => return error.GoldenOrder,
            };
            const m = try quant.Multiplier.from(literal);
            try T.expectEqual(ms[0], m.mult);
            try T.expectEqual(ms[1], @as(i32, m.shift));
            for (acc, out) |v, want| try T.expectEqual(want, @as(i32, m.apply(v)));
        }
    }

    // 6. Convolution with and without stride and padding, both policies.
    {
        const img = try r.tensor(&.{ 2, 6, 5, 3 });
        const flt = try r.tensor(&.{ 3, 2, 3, 4 });
        const plain = try r.floats();
        const strided = try r.floats();
        for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
            var tape = Tape.init(alloc);
            defer tape.deinit();
            tape.policy = policy;
            const x = try tape.leaf(img, false);
            const w = try tape.leaf(flt, false);
            try close(plain, (try tape.value(try tape.conv2d(x, w, .{}))).st.data, 1e-5);
            try close(strided, (try tape.value(try tape.conv2d(x, w, .{ .stride = 2, .padding = 1 }))).st.data, 1e-5);
        }
    }

    // 7. Three AdamW steps.
    {
        var w = try r.tensor(&.{10});
        var opt = try optim.Adam.init(alloc, &.{w}, 0.01);
        defer opt.deinit();
        opt.weight_decay = 0.1;
        for (0..3) |_| {
            const g = try r.floats();
            const want = try r.floats();
            opt.begin();
            try opt.step(0, w, g);
            try close(want, w.st.data, 1e-6);
        }
        w.deinit();
    }

    // 8. Trajectory: sixty SGD steps of a small network, loss by loss.
    {
        const x = try r.tensor(&.{ 32, 4 });
        const y = try r.ints();
        const params = [4]Tensor{ try r.tensor(&.{ 4, 8 }), try Tensor.zeros(arena, &.{8}), try r.tensor(&.{ 8, 3 }), try Tensor.zeros(arena, &.{3}) };
        const losses = try r.floats();
        const sgd = optim.Sgd{ .lr = 0.2 };
        for (losses) |want| {
            var ids: [4]autograd.ValueId = undefined;
            var g = step: {
                var tape = Tape.init(alloc);
                defer tape.deinit();
                for (params, &ids) |p, *id| id.* = try tape.leaf(p, true);
                const h = try tape.relu(try tape.add(try tape.matmul(try tape.leaf(x, false), ids[0]), ids[1]));
                const z = try tape.add(try tape.matmul(h, ids[2]), ids[3]);
                const loss = try tape.softmaxCrossEntropy(z, @ptrCast(y));
                const got = try (try tape.value(loss)).get(0);
                // The notes ask for 0.15%; two float32 implementations of the
                // same steps stay far inside that.
                try T.expect(@abs(got - want) <= 1e-4 * @abs(want));
                break :step try tape.backward(alloc, loss);
            };
            defer g.deinit();
            for (params, ids) |p, id| try sgd.step(p, g.get(id).?);
        }
        try T.expect(losses[losses.len - 1] < 0.7 * losses[0]); // random labels, yet it did train
    }

    // 9. Data rendering: IDX files written by NumPy, floats as pixel / 255.
    {
        const image_file = try r.ints();
        const label_file = try r.ints();
        const picked = try r.ints();
        const labels = try r.ints();
        const want = try r.floats();
        const images = try arena.alloc(u8, image_file.len);
        const label_bytes = try arena.alloc(u8, label_file.len);
        for (image_file, images) |v, *b| b.* = @intCast(v);
        for (label_file, label_bytes) |v, *b| b.* = @intCast(v);
        const set = try idx.Images.parse(images, label_bytes, .{ .count = 6, .rows = 3, .cols = 4, .classes = 10 });
        var ids: [3]usize = undefined;
        for (picked, &ids) |v, *id| id.* = @intCast(v);
        var x: [3 * 12]f32 = undefined;
        var y: [3]u32 = undefined;
        try set.gather(&ids, &x, &y);
        for (labels, y) |a, b| try T.expectEqual(@as(u32, @intCast(a)), b);
        // The loader multiplies by 1/255 where the reference divides by 255:
        // the same value to within one unit in the last place.
        try close(want, &x, 1e-7);
    }

    try T.expectEqual(r.bytes.len, r.at); // every record was read
}
