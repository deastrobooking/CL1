//! Quantization core shared by training (fake-quant) and deployment (int8).
//!
//! One rounding function serves both paths. If the training-side fake
//! quantizer and the runtime quantizer round differently, outputs drift by
//! one step on roughly half of all ties, so `roundHalfEven` is the only
//! float-to-integer rounding in this file.
const std = @import("std");

/// IEEE 754 round-half-to-even, the convention of PyTorch and NumPy.
/// Zig's `@round` rounds halves away from zero and must not be used here.
pub fn roundHalfEven(x: f32) f32 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) != 0.5) return r;
    return if (@mod(r, 2) == 0) r else r - std.math.sign(x);
}

pub const Params = struct {
    scale: f32,
    zero_point: i32 = 0,
    qmin: i32 = -128,
    qmax: i32 = 127,

    /// Symmetric per-tensor scale from an observed range: max|x| maps to qmax.
    pub fn symmetric(lo: f32, hi: f32) Params {
        const amax = @max(@abs(lo), @abs(hi));
        return .{ .scale = if (amax == 0) 1 else amax / 127 };
    }
};

/// Integer code before clamping, as an f32 so huge inputs cannot overflow.
inline fn code(x: f32, p: Params) f32 {
    return roundHalfEven(x / p.scale) + @as(f32, @floatFromInt(p.zero_point));
}

pub fn quantize(x: f32, p: Params) i32 {
    const lo: f32 = @floatFromInt(p.qmin);
    const hi: f32 = @floatFromInt(p.qmax);
    const c = code(x, p);
    if (std.math.isNan(c)) return p.zero_point;
    return @intFromFloat(std.math.clamp(c, lo, hi));
}

pub fn dequantize(q: i32, p: Params) f32 {
    return @as(f32, @floatFromInt(q - p.zero_point)) * p.scale;
}

/// Forward of the straight-through quantizer: quantize then dequantize.
pub fn fakeQuant(x: []const f32, out: []f32, p: Params) void {
    for (x, out) |v, *o| o.* = dequantize(quantize(v, p), p);
}

/// Backward of the straight-through quantizer. The gradient passes
/// unchanged where the input landed inside [qmin, qmax] and is zero where
/// it was clamped, matching torch.fake_quantize_per_tensor_affine.
pub fn fakeQuantPull(x: []const f32, g: []const f32, dx: []f32, p: Params) void {
    const lo: f32 = @floatFromInt(p.qmin);
    const hi: f32 = @floatFromInt(p.qmax);
    for (x, g, dx) |v, gj, *d| {
        const c = code(v, p);
        if (c >= lo and c <= hi) d.* += gj;
    }
}

/// Running min/max for calibration. Start from +inf / -inf.
pub fn observe(x: []const f32, lo: *f32, hi: *f32) void {
    for (x) |v| {
        lo.* = @min(lo.*, v);
        hi.* = @max(hi.*, v);
    }
}

/// Fixed-point multiplier: real ~= mult / 2^shift with mult in [2^30, 2^31).
pub const Multiplier = struct {
    mult: i32,
    shift: u6,

    /// `real` must be in (0, 1): the usual case s_a * s_b / s_out.
    pub fn from(real: f64) error{Range}!Multiplier {
        if (!(real > 0 and real < 1)) return error.Range;
        var shift: u6 = 31;
        var r = real;
        while (r < 0.5 and shift < 62) : (shift += 1) r *= 2;
        var m: i64 = @intFromFloat(@round(r * 2147483648.0));
        if (m == 2147483648) {
            m = 1073741824;
            shift -= 1;
        }
        return .{ .mult = @intCast(m), .shift = shift };
    }

    /// round-half-up(acc * mult / 2^shift), saturated to i8. Integer only.
    pub fn apply(q: Multiplier, acc: i32) i8 {
        const prod: i64 = @as(i64, acc) * q.mult;
        const rounded = (prod + (@as(i64, 1) << (q.shift - 1))) >> q.shift;
        return @intCast(std.math.clamp(rounded, -128, 127));
    }
};

/// c[m,n] = a[m,k] . bt[n,k]^T with i32 accumulation. The second operand is
/// stored transposed so both inner reads are contiguous; an exporter must
/// emit weights in that layout. i8*i8 summed over k fits i32 for k < 2^16.
pub fn gemmI8(m: usize, k: usize, n: usize, a: []const i8, bt: []const i8, c: []i32) void {
    std.debug.assert(a.len == m * k and bt.len == n * k and c.len == m * n and k < 65536);
    for (0..m) |i| for (0..n) |j| {
        var acc: i32 = 0;
        for (a[i * k ..][0..k], bt[j * k ..][0..k]) |x, y| acc += @as(i32, x) * y;
        c[i * n + j] = acc;
    };
}

const T = std.testing;

test "round half to even on ties, ordinary rounding elsewhere" {
    const cases = [_][2]f32{ .{ 0.5, 0 }, .{ 1.5, 2 }, .{ 2.5, 2 }, .{ 3.5, 4 }, .{ -0.5, 0 }, .{ -1.5, -2 }, .{ -2.5, -2 }, .{ 2.4999, 2 }, .{ 2.5001, 3 }, .{ -7.3, -7 }, .{ 0, 0 } };
    for (cases) |c| try T.expectEqual(c[1], roundHalfEven(c[0]));
    try T.expect(@round(@as(f32, 2.5)) == 3); // why @round is not used
}

test "quantize clamps, survives extremes, and fake-quant is idempotent" {
    const p = Params{ .scale = 0.5 };
    try T.expectEqual(@as(i32, 3), quantize(1.5, p));
    try T.expectEqual(@as(i32, 2), quantize(1.25, p)); // 2.5 -> 2
    try T.expectEqual(@as(i32, 127), quantize(1e30, p));
    try T.expectEqual(@as(i32, -128), quantize(-std.math.inf(f32), p));
    try T.expectEqual(@as(i32, 0), quantize(std.math.nan(f32), p));
    const x = [_]f32{ -100, -0.74, 0.26, 0.75, 63.4, 100 };
    var once: [6]f32 = undefined;
    var twice: [6]f32 = undefined;
    fakeQuant(&x, &once, p);
    fakeQuant(&once, &twice, p);
    try T.expectEqualSlices(f32, &.{ -64, -0.5, 0.5, 1, 63.5, 63.5 }, &once); // 0.75 -> 1.5 -> code 2
    try T.expectEqualSlices(f32, &once, &twice);
}

test "straight-through gradient is masked where the input was clamped" {
    const p = Params{ .scale = 0.5 };
    var dx: [4]f32 = @splat(0);
    fakeQuantPull(&.{ -100, 0.3, 63.5, 64.5 }, &.{ 1, 2, 3, 4 }, &dx, p);
    try T.expectEqualSlices(f32, &.{ 0, 2, 3, 0 }, &dx);
}

test "calibration and symmetric scale" {
    var lo = std.math.inf(f32);
    var hi = -std.math.inf(f32);
    observe(&.{ 0.5, -2.54, 1 }, &lo, &hi);
    observe(&.{0.25}, &lo, &hi);
    const p = Params.symmetric(lo, hi);
    try T.expectApproxEqAbs(@as(f32, 0.02), p.scale, 1e-6);
    try T.expectEqual(@as(i32, -127), quantize(-2.54, p));
    try T.expectEqual(@as(f32, 1), Params.symmetric(0, 0).scale);
}

test "fixed-point multiplier matches real-valued rescaling" {
    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();
    for ([_]f64{ 0.9999, 0.5, 0.25, 0.0123, 3.1e-5 }) |real| {
        const q = try Multiplier.from(real);
        try T.expect(q.mult >= 1 << 30);
        for (0..2000) |_| {
            const acc = rng.intRangeAtMost(i32, -200000, 200000);
            const exact = @as(f64, @floatFromInt(acc)) * real;
            const want = std.math.clamp(@floor(exact + 0.5), -128, 127);
            const got: f64 = @floatFromInt(q.apply(acc));
            // The 31-bit multiplier can move a value sitting on a tie by one step.
            try T.expect(@abs(got - want) <= 1);
            if (@abs(exact - @floor(exact) - 0.5) > 1e-3) try T.expectEqual(want, got);
        }
    }
    try T.expectError(error.Range, Multiplier.from(1.5));
    try T.expectError(error.Range, Multiplier.from(0));
}

test "int8 product equals a wide reference, and the full pipeline tracks float" {
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    const m = 5;
    const k = 37;
    const n = 6;
    var af: [m * k]f32 = undefined;
    var bf: [n * k]f32 = undefined; // already transposed: [n,k]
    for (&af) |*v| v.* = rng.float(f32) * 2 - 1;
    for (&bf) |*v| v.* = rng.float(f32) * 0.5 - 0.25;
    const pa = Params.symmetric(-1, 1);
    const pb = Params.symmetric(-0.25, 0.25);
    var a: [m * k]i8 = undefined;
    var b: [n * k]i8 = undefined;
    for (af, &a) |v, *q| q.* = @intCast(quantize(v, pa));
    for (bf, &b) |v, *q| q.* = @intCast(quantize(v, pb));
    var acc: [m * n]i32 = undefined;
    gemmI8(m, k, n, &a, &b, &acc);
    var out_max: f32 = 0;
    var ref: [m * n]f32 = undefined;
    for (0..m) |i| for (0..n) |j| {
        var wide: i64 = 0;
        var real: f32 = 0;
        for (0..k) |h| {
            wide += @as(i64, a[i * k + h]) * b[j * k + h];
            real += af[i * k + h] * bf[j * k + h];
        }
        try T.expectEqual(wide, @as(i64, acc[i * n + j]));
        ref[i * n + j] = real;
        out_max = @max(out_max, @abs(real));
    };
    const po = Params.symmetric(-out_max, out_max);
    const q = try Multiplier.from(@as(f64, pa.scale) * pb.scale / po.scale);
    for (acc, ref) |v, real| {
        const got = dequantize(q.apply(v), po);
        // Input quantization error dominates: k products, each off by at most
        // half a step in either operand, plus one output step.
        try T.expectApproxEqAbs(real, got, 0.05 * out_max + po.scale);
    }
}
