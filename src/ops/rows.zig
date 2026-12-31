//! Kernels over the last axis: every row of `d` elements is independent.
//!
//! Operands are dense row-major slices. Reductions accumulate in f64 in
//! index order, so results are deterministic and the same under both numeric
//! policies. Pullbacks accumulate (`+=`) into their destinations.
const std = @import("std");

/// Stable softmax of each row: the row maximum is removed first.
pub fn softmax(x: []const f32, d: usize, out: []f32) void {
    if (d == 0) return;
    var at: usize = 0;
    while (at < x.len) : (at += d) {
        const row = x[at..][0..d];
        var m: f32 = -std.math.inf(f32);
        for (row) |v| m = @max(m, v);
        var s: f64 = 0;
        for (row, out[at..][0..d]) |v, *o| {
            o.* = @exp(v - m);
            s += o.*;
        }
        const inv: f32 = @floatCast(1 / s);
        for (out[at..][0..d]) |*o| o.* *= inv;
    }
}

/// dx += p * (g - sum(g * p)) per row, where `p` is the forward output.
pub fn softmaxPull(p: []const f32, d: usize, g: []const f32, dx: []f32) void {
    if (d == 0) return;
    var at: usize = 0;
    while (at < p.len) : (at += d) {
        var dot: f64 = 0;
        for (p[at..][0..d], g[at..][0..d]) |pv, gv| dot += @as(f64, pv) * gv;
        const c: f32 = @floatCast(dot);
        for (p[at..][0..d], g[at..][0..d], dx[at..][0..d]) |pv, gv, *o| o.* += pv * (gv - c);
    }
}

const Moments = struct { mean: f32, rstd: f32 };

fn moments(row: []const f32, eps: f32) Moments {
    const n: f64 = @floatFromInt(row.len);
    var s: f64 = 0;
    for (row) |v| s += v;
    const mu = s / n;
    var q: f64 = 0;
    for (row) |v| q += (v - mu) * (v - mu);
    return .{ .mean = @floatCast(mu), .rstd = @floatCast(1 / @sqrt(q / n + eps)) };
}

/// (x - mean) / sqrt(var + eps) per row, with the biased variance. Scale
/// and shift are ordinary `mul` and `add` nodes on top of this.
pub fn layerNorm(x: []const f32, d: usize, eps: f32, out: []f32) void {
    if (d == 0) return;
    var at: usize = 0;
    while (at < x.len) : (at += d) {
        const row = x[at..][0..d];
        const m = moments(row, eps);
        for (row, out[at..][0..d]) |v, *o| o.* = (v - m.mean) * m.rstd;
    }
}

/// dx += rstd * (g - mean(g) - xhat * mean(g * xhat)) per row. The moments
/// are recomputed from `x`, so nothing but the input is saved.
pub fn layerNormPull(x: []const f32, d: usize, eps: f32, g: []const f32, dx: []f32) void {
    if (d == 0) return;
    const n: f64 = @floatFromInt(d);
    var at: usize = 0;
    while (at < x.len) : (at += d) {
        const row = x[at..][0..d];
        const m = moments(row, eps);
        var s1: f64 = 0;
        var s2: f64 = 0;
        for (row, g[at..][0..d]) |v, gv| {
            s1 += gv;
            s2 += @as(f64, gv) * ((v - m.mean) * m.rstd);
        }
        const a: f32 = @floatCast(s1 / n);
        const b: f32 = @floatCast(s2 / n);
        for (row, g[at..][0..d], dx[at..][0..d]) |v, gv, *o| {
            o.* += m.rstd * (gv - a - (v - m.mean) * m.rstd * b);
        }
    }
}

/// The linear recurrence h[t] = a[t] * h[t-1] + b[t] along each row, with
/// h[-1] = h0. One multiply and one add per step, in order.
pub fn scan(a: []const f32, b: []const f32, d: usize, h0: f32, out: []f32) void {
    if (d == 0) return;
    var at: usize = 0;
    while (at < a.len) : (at += d) {
        var h = h0;
        for (a[at..][0..d], b[at..][0..d], out[at..][0..d]) |av, bv, *o| {
            h = av * h + bv;
            o.* = h;
        }
    }
}

/// Reverse sweep of `scan`. `h` is the forward output; it is read only when
/// `da` is wanted. `da` and `db` may be the same buffer.
pub fn scanPull(a: []const f32, h: []const f32, d: usize, h0: f32, g: []const f32, da: ?[]f32, db: ?[]f32) void {
    if (d == 0) return;
    var at: usize = 0;
    while (at < a.len) : (at += d) {
        var lam: f32 = 0;
        var t = d;
        while (t > 0) {
            t -= 1;
            lam += g[at + t];
            if (db) |o| o[at + t] += lam;
            if (da) |o| o[at + t] += lam * (if (t == 0) h0 else h[at + t - 1]);
            lam *= a[at + t];
        }
    }
}

const T = std.testing;

test "softmax rows sum to one and survive large logits" {
    const x = [_]f32{ 1, 2, 3, 1000, 1000, -1000 };
    var p: [6]f32 = undefined;
    softmax(&x, 3, &p);
    try T.expectApproxEqAbs(@as(f32, 1), p[0] + p[1] + p[2], 1e-6);
    try T.expectApproxEqAbs(@as(f32, 0.66524096), p[2], 1e-6);
    try T.expectEqualSlices(f32, &.{ 0.5, 0.5, 0 }, p[3..]);
    // The pullback of a constant cotangent is zero: rows sum to a constant.
    var dx: [6]f32 = @splat(0);
    softmaxPull(&p, 3, &.{ 2, 2, 2, 2, 2, 2 }, &dx);
    for (dx) |v| try T.expectApproxEqAbs(@as(f32, 0), v, 1e-6);
}

test "layer norm gives zero mean and unit variance per row" {
    const x = [_]f32{ 1, 2, 3, 4, -10, 0, 10, 40 };
    var y: [8]f32 = undefined;
    layerNorm(&x, 4, 0, &y);
    for (0..2) |r| {
        var s: f32 = 0;
        var q: f32 = 0;
        for (y[r * 4 ..][0..4]) |v| {
            s += v;
            q += v * v;
        }
        try T.expectApproxEqAbs(@as(f32, 0), s, 1e-5);
        try T.expectApproxEqAbs(@as(f32, 4), q, 1e-4);
    }
    // A constant row has no variance: eps keeps the result finite.
    var z: [3]f32 = undefined;
    layerNorm(&.{ 5, 5, 5 }, 3, 1e-5, &z);
    try T.expectEqualSlices(f32, &.{ 0, 0, 0 }, &z);
}

test "scan and its reverse sweep on a hand-checked row" {
    const a = [_]f32{ 0.5, 2, -1 };
    const b = [_]f32{ 1, 3, 4 };
    var h: [3]f32 = undefined;
    scan(&a, &b, 3, 10, &h);
    try T.expectEqualSlices(f32, &.{ 6, 15, -11 }, &h);
    // Loss = h[2]: dh2/db = [a2*a1, a2, 1], dh2/da = [a2*a1*h0, a2*h0', h1].
    var da: [3]f32 = @splat(0);
    var db: [3]f32 = @splat(0);
    scanPull(&a, &h, 3, 10, &.{ 0, 0, 1 }, &da, &db);
    try T.expectEqualSlices(f32, &.{ -2, -1, 1 }, &db);
    try T.expectEqualSlices(f32, &.{ -20, -6, 15 }, &da);
}
