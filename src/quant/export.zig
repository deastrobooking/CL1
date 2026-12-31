//! Writes the int8 model blob that `runtime/infer.zig` runs.
//!
//! Post-training quantization of a stack of linear layers: one symmetric
//! scale per weight matrix, activation ranges from a calibration pass
//! (`quant.Calibrator`), biases at the accumulator's scale, and a fixed-point
//! multiplier per layer. Weights are written transposed, one contiguous row
//! per output, which is what the runtime's inner loop reads.
const std = @import("std");
const quant = @import("quant.zig");
const infer = @import("../runtime/infer.zig");

const A = std.mem.Allocator;

pub const Dense = struct {
    /// [in, out] row-major, the layout of `nn.layers.Linear`.
    w: []const f32,
    b: []const f32,
    relu: bool = false,
    /// Quantization of this layer's output, after the ReLU if there is one.
    out: quant.Params,
};

pub const Error = error{ Shape, Range };

fn put(list: *std.ArrayList(u8), gpa: A, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(gpa, &b);
}

fn i8Range(p: quant.Params) bool {
    return p.qmin == -128 and p.qmax == 127 and p.zero_point >= -128 and p.zero_point <= 127 and p.scale > 0 and std.math.isFinite(p.scale);
}

/// The caller owns the returned bytes. `error.Range` means a layer's
/// rescale factor input_scale * weight_scale / output_scale is not below 1:
/// the output range is too narrow for what the layer can produce.
pub fn mlp(gpa: A, input: quant.Params, layers: []const Dense) ![]u8 {
    if (layers.len == 0 or layers.len > std.math.maxInt(u16) or !i8Range(input)) return error.Shape;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const width = layers[0].w.len / @max(layers[0].b.len, 1);
    try put(&out, gpa, infer.magic);
    try put(&out, gpa, @as(u32, infer.version) | @as(u32, @intCast(layers.len)) << 16);
    try put(&out, gpa, 0); // total length, patched below
    try put(&out, gpa, 0); // checksum, patched below
    try put(&out, gpa, std.math.cast(u32, width) orelse return error.Shape);
    try put(&out, gpa, @bitCast(input.zero_point));
    try put(&out, gpa, @bitCast(input.scale));

    var in = width;
    var in_scale: f64 = input.scale;
    for (layers) |l| {
        const n = l.b.len;
        if (n == 0 or in == 0 or l.w.len != in * n or !i8Range(l.out)) return error.Shape;
        if (in > infer.max_width or n > infer.max_width) return error.Shape;
        var amax: f32 = 0;
        for (l.w) |v| amax = @max(amax, @abs(v));
        const wp = quant.Params.symmetric(-amax, amax);
        const acc_scale = in_scale * wp.scale;
        const m = quant.Multiplier.from(acc_scale / l.out.scale) catch return error.Range;
        try put(&out, gpa, @intCast(in));
        try put(&out, gpa, @intCast(n));
        try put(&out, gpa, @bitCast(m.mult));
        try put(&out, gpa, m.shift);
        try put(&out, gpa, @bitCast(l.out.zero_point));
        try put(&out, gpa, @intFromBool(l.relu));
        try put(&out, gpa, @bitCast(l.out.scale));
        for (0..n) |j| for (0..in) |i| {
            const q: i8 = @intCast(quant.quantize(l.w[i * n + j], wp));
            try out.append(gpa, @bitCast(q));
        };
        while (out.items.len % 4 != 0) try out.append(gpa, 0);
        for (l.b) |v| {
            const q = @round(@as(f64, v) / acc_scale);
            if (std.math.isNan(q)) return error.Range;
            const sat: i32 = @intFromFloat(std.math.clamp(q, -2147483648.0, 2147483647.0));
            try put(&out, gpa, @bitCast(sat));
        }
        in = n;
        in_scale = l.out.scale;
    }
    std.mem.writeInt(u32, out.items[8..12], std.math.cast(u32, out.items.len) orelse return error.Shape, .little);
    std.mem.writeInt(u32, out.items[12..16], infer.checksum(out.items[16..]), .little);
    return out.toOwnedSlice(gpa);
}

/// Quantizes a float input vector with the model's input parameters.
pub fn encode(m: infer.Model, x: []const f32, out: []i8) void {
    const p = quant.Params{ .scale = @bitCast(m.in_scale_bits), .zero_point = m.in_zero };
    for (x, out) |v, *o| o.* = @intCast(quant.quantize(v, p));
}

/// Turns the model's output codes back into floats.
pub fn decode(m: infer.Model, y: []const i8, out: []f32) void {
    const p = quant.Params{ .scale = @bitCast(m.out_scale_bits), .zero_point = m.out_zero };
    for (y, out) |v, *o| o.* = quant.dequantize(v, p);
}

const T = std.testing;

fn forward(w: []const f32, b: []const f32, relu: bool, x: []const f32, y: []f32) void {
    const n = b.len;
    for (y, 0..) |*o, j| {
        var acc: f32 = b[j];
        for (x, 0..) |v, i| acc += v * w[i * n + j];
        o.* = if (relu) @max(acc, 0) else acc;
    }
}

test "an exported network tracks the float network it came from" {
    const gpa = T.allocator;
    var prng = std.Random.DefaultPrng.init(21);
    const rng = prng.random();
    const d = 6;
    const h = 12;
    const c = 4;
    const samples = 256;
    var w1: [d * h]f32 = undefined;
    var b1: [h]f32 = undefined;
    var w2: [h * c]f32 = undefined;
    var b2: [c]f32 = undefined;
    for (&w1) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (&b1) |*v| v.* = rng.floatNorm(f32) * 0.2;
    for (&w2) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (&b2) |*v| v.* = rng.floatNorm(f32) * 0.2;
    var xs: [samples * d]f32 = undefined;
    for (&xs) |*v| v.* = rng.floatNorm(f32);

    // Calibration: ranges of the input and of each layer's output.
    var cin = quant.Calibrator{};
    var chid = quant.Calibrator{};
    var cout = quant.Calibrator{};
    var hid: [h]f32 = undefined;
    var ref: [samples * c]f32 = undefined;
    for (0..samples) |s| {
        const x = xs[s * d ..][0..d];
        forward(&w1, &b1, true, x, &hid);
        forward(&w2, &b2, false, &hid, ref[s * c ..][0..c]);
        cin.add(x);
        chid.add(&hid);
        cout.add(ref[s * c ..][0..c]);
    }
    const blob = try mlp(gpa, try cin.affine(), &.{
        .{ .w = &w1, .b = &b1, .relu = true, .out = try chid.affine() },
        .{ .w = &w2, .b = &b2, .out = try cout.affine() },
    });
    defer gpa.free(blob);
    const m = try infer.Model.parse(blob);
    try T.expectEqual(@as(usize, d), m.in_width);
    try T.expectEqual(@as(usize, c), m.out_width);

    const step: f32 = @bitCast(m.out_scale_bits);
    var agree: usize = 0;
    var worst: f32 = 0;
    var scratch: [2 * h]i8 = undefined;
    for (0..samples) |s| {
        var qx: [d]i8 = undefined;
        var got: [c]f32 = undefined;
        encode(m, xs[s * d ..][0..d], &qx);
        decode(m, try m.run(&qx, &scratch), &got);
        const want = ref[s * c ..][0..c];
        for (want, got) |a, b| worst = @max(worst, @abs(a - b));
        agree += @intFromBool(std.mem.indexOfMax(f32, want) == std.mem.indexOfMax(f32, &got));
    }
    // Eight-bit inputs, weights and hidden activations: a few output steps.
    try T.expect(worst < 6 * step);
    try T.expect(agree * 100 >= samples * 95);

    // An output range far too narrow for the layer cannot be encoded.
    try T.expectError(error.Range, mlp(gpa, .{ .scale = 1 }, &.{.{ .w = &w2, .b = &b2, .out = .{ .scale = 1e-6 } }}));
    try T.expectError(error.Shape, mlp(gpa, .{ .scale = 1 }, &.{.{ .w = w2[0..5], .b = &b2, .out = .{ .scale = 1 } }}));
    try T.expectError(error.Shape, mlp(gpa, .{ .scale = 1 }, &.{}));
}

test "export unwinds on every allocation failure" {
    const run = struct {
        fn f(gpa: A) !void {
            const blob = try mlp(gpa, .{ .scale = 0.1 }, &.{.{ .w = &.{ 0.5, -0.25, 1, 0.75 }, .b = &.{ 0.1, -0.1 }, .out = .{ .scale = 0.1 } }});
            gpa.free(blob);
        }
    }.f;
    try T.checkAllAllocationFailures(T.allocator, run, .{});
}
