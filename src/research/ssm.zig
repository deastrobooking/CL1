//! State-space recurrences: exact discretization, a streaming one-pole
//! filter, and an affine scan with a checkpointed reverse pass.
//! Stage: research reference with a tested adjoint. Lowering a scan into
//! the tape is roadmap increment 4.5; this file fixes its contract first.
const std = @import("std");

/// Zero-order hold for h' = -rate h + u over dt, finite nonnegative rate and
/// dt. Series form near rate*dt = 0 avoids cancellation (guide 13.1).
pub fn hold(h: f64, u: f64, rate: f64, dt: f64) f64 {
    const t = rate * dt;
    const gain = if (t < 1e-5) dt * (1 - t / 2 + t * t / 6) else (1 - @exp(-t)) / rate;
    return @exp(-t) * h + gain * u;
}

/// One-pole smoother h' = lambda (x - h), lambda = 2 pi fc. Coefficients
/// are shared; the state is owned by the stream, one per channel.
pub const OnePole = struct {
    a: f32,

    pub fn init(cutoff_hz: f64, sample_rate: f64) OnePole {
        return .{ .a = @floatCast(@exp(-2 * std.math.pi * cutoff_hz / sample_rate)) };
    }
    /// No allocation, no branches on data: callable from an audio callback.
    pub fn process(f: OnePole, state: *f32, in: []const f32, out: []f32) void {
        var h = state.*;
        for (in, out) |x, *y| {
            h = f.a * h + (1 - f.a) * x;
            y.* = h;
        }
        state.* = h;
    }
};

/// Checkpoints needed for a scan of n steps at the given stride.
pub fn checkpointCount(n: usize, stride: usize) usize {
    return if (n == 0) 0 else (n - 1) / stride + 1;
}

/// h_t = a_t h_(t-1) + b_t for t in [0,n), entering with h0.
/// `ckpt[i]` receives the state *entering* step i*stride. `out` may be null
/// when only the final state is wanted. Returns the final state.
pub fn scanForward(a: []const f32, b: []const f32, h0: f32, out: ?[]f32, ckpt: []f32, stride: usize) f32 {
    std.debug.assert(a.len == b.len and stride > 0 and ckpt.len == checkpointCount(a.len, stride));
    var h = h0;
    for (a, b, 0..) |at, bt, t| {
        if (t % stride == 0) ckpt[t / stride] = h;
        h = at * h + bt;
        if (out) |o| o[t] = h;
    }
    return h;
}

/// Reverse recurrence. `gout[t]` is dL/dh_t from direct consumers of h_t.
/// Recomputes each segment's states from its checkpoint into `scratch`
/// (len >= stride), so saved memory is n/stride + stride instead of n.
/// Accumulates into da and db and returns dL/dh0.
pub fn scanBackward(a: []const f32, b: []const f32, ckpt: []const f32, stride: usize, scratch: []f32, gout: []const f32, da: []f32, db: []f32) f32 {
    const n = a.len;
    std.debug.assert(scratch.len >= stride and gout.len == n and da.len == n and db.len == n);
    var carry: f32 = 0;
    var seg = ckpt.len;
    while (seg > 0) {
        seg -= 1;
        const lo = seg * stride;
        const hi = @min(n, lo + stride);
        // scratch[k] = state entering step lo+k
        var h = ckpt[seg];
        for (lo..hi) |t| {
            scratch[t - lo] = h;
            h = a[t] * h + b[t];
        }
        var t = hi;
        while (t > lo) {
            t -= 1;
            const g = gout[t] + carry;
            db[t] += g;
            da[t] += g * scratch[t - lo];
            carry = g * a[t];
        }
    }
    return carry;
}

const T = std.testing;

test "hold: integrator limit and half-step composition" {
    try T.expectEqual(@as(f64, 7), hold(1, 3, 0, 2));
    try T.expectApproxEqAbs(hold(1, 3, 2, 1), hold(hold(1, 3, 2, 0.5), 3, 2, 0.5), 1e-12);
}

test "one-pole: impulse split at every block boundary is bit-identical" {
    const f = OnePole.init(1000, 48000);
    var in: [64]f32 = @splat(0);
    in[0] = 1;
    in[17] = -0.5;
    var whole: [64]f32 = undefined;
    var s0: f32 = 0;
    f.process(&s0, &in, &whole);
    for (0..65) |cut| {
        var parts: [64]f32 = undefined;
        var s: f32 = 0;
        f.process(&s, in[0..cut], parts[0..cut]);
        f.process(&s, in[cut..], parts[cut..]);
        try T.expectEqualSlices(f32, &whole, &parts);
        try T.expectEqual(s0, s);
    }
    // DC gain is one: a constant input converges to itself.
    var dc: [4096]f32 = @splat(0.25);
    var s: f32 = 0;
    f.process(&s, &dc, &dc);
    try T.expectApproxEqAbs(@as(f32, 0.25), s, 1e-6);
}

test "one-pole: streams keep independent state" {
    const f = OnePole.init(500, 48000);
    var l: f32 = 0;
    var r: f32 = 0;
    var buf: [8]f32 = undefined;
    f.process(&l, &@as([8]f32, @splat(1)), &buf);
    try T.expect(l > 0);
    try T.expectEqual(@as(f32, 0), r);
    f.process(&r, &@as([8]f32, @splat(0)), &buf);
    try T.expectEqual(@as(f32, 0), r);
}

fn fill(a: []f32, b: []f32) void {
    for (a, b, 0..) |*x, *y, i| {
        x.* = 0.5 + 0.0625 * @as(f32, @floatFromInt(i % 7));
        y.* = 0.25 * @as(f32, @floatFromInt(i % 5)) - 0.5;
    }
}

test "scan: chunked evaluation carries state exactly" {
    var a: [23]f32 = undefined;
    var b: [23]f32 = undefined;
    fill(&a, &b);
    var whole: [23]f32 = undefined;
    var ck: [23]f32 = undefined;
    const end = scanForward(&a, &b, 0.75, &whole, &ck, 1);
    for (0..24) |cut| {
        var parts: [23]f32 = undefined;
        const mid = scanForward(a[0..cut], b[0..cut], 0.75, parts[0..cut], ck[0..cut], 1);
        const fin = scanForward(a[cut..], b[cut..], mid, parts[cut..], ck[0 .. 23 - cut], 1);
        try T.expectEqualSlices(f32, &whole, &parts);
        try T.expectEqual(end, fin);
    }
}

fn lossOf(a: []const f32, b: []const f32, h0: f32, w: []const f32) f64 {
    var h: f64 = h0;
    var total: f64 = 0;
    for (a, b, w) |at, bt, wt| {
        h = @as(f64, at) * h + bt;
        total += wt * h;
    }
    return total;
}

test "scan backward: every checkpoint stride gives the same gradient, matching differences" {
    const n = 23;
    var a: [n]f32 = undefined;
    var b: [n]f32 = undefined;
    fill(&a, &b);
    var w: [n]f32 = undefined; // upstream cotangent: L = sum_t w_t h_t
    for (&w, 0..) |*x, i| x.* = 0.125 * @as(f32, @floatFromInt(i % 4)) - 0.125;
    const h0: f32 = 0.75;

    var ref_da: [n]f32 = @splat(0);
    var ref_db: [n]f32 = @splat(0);
    var ref_dh: f32 = 0;
    for ([_]usize{ 1, 2, 3, 5, 8, 23, 64 }, 0..) |stride, k| {
        var ck: [n]f32 = undefined;
        var scratch: [64]f32 = undefined;
        const nck = checkpointCount(n, stride);
        _ = scanForward(&a, &b, h0, null, ck[0..nck], stride);
        var da: [n]f32 = @splat(0);
        var db: [n]f32 = @splat(0);
        const dh = scanBackward(&a, &b, ck[0..nck], stride, scratch[0..stride], &w, &da, &db);
        if (k == 0) {
            ref_da = da;
            ref_db = db;
            ref_dh = dh;
        } else {
            // Recomputation replays the same float operations: bit-exact.
            try T.expectEqualSlices(f32, &ref_da, &da);
            try T.expectEqualSlices(f32, &ref_db, &db);
            try T.expectEqual(ref_dh, dh);
        }
    }
    const h: f32 = 1.0 / 256.0;
    for (0..n) |i| {
        const old = a[i];
        a[i] = old + h;
        const up = lossOf(&a, &b, h0, &w);
        a[i] = old - h;
        const dn = lossOf(&a, &b, h0, &w);
        a[i] = old;
        try T.expectApproxEqRel((up - dn) / (2 * @as(f64, h)), @as(f64, ref_da[i]), 2e-3);
        const oldb = b[i];
        b[i] = oldb + h;
        const upb = lossOf(&a, &b, h0, &w);
        b[i] = oldb - h;
        const dnb = lossOf(&a, &b, h0, &w);
        b[i] = oldb;
        try T.expectApproxEqRel((upb - dnb) / (2 * @as(f64, h)), @as(f64, ref_db[i]), 2e-3);
    }
    const dh_num = (lossOf(&a, &b, h0 + h, &w) - lossOf(&a, &b, h0 - h, &w)) / (2 * @as(f64, h));
    try T.expectApproxEqRel(dh_num, @as(f64, ref_dh), 2e-3);
}
