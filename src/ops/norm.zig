//! Batch normalization over the last axis: every channel is normalized by its
//! mean and variance over all other elements, i.e. over the batch and any
//! spatial axes. Scale and shift are ordinary `mul` and `add` nodes, and the
//! running statistics used at inference belong to the model, which reads them
//! from `moments`. Sums accumulate in f64 in index order.
const std = @import("std");

pub const max_channels = 1024;

const Stats = struct { mean: [max_channels]f64, var_: [max_channels]f64 };

fn statistics(x: []const f32, channels: usize, s: *Stats) void {
    const rows: f64 = @floatFromInt(x.len / channels);
    @memset(s.mean[0..channels], 0);
    @memset(s.var_[0..channels], 0);
    var at: usize = 0;
    while (at < x.len) : (at += channels) {
        for (s.mean[0..channels], x[at..][0..channels]) |*m, v| m.* += v;
    }
    for (s.mean[0..channels]) |*m| m.* /= rows;
    at = 0;
    while (at < x.len) : (at += channels) {
        for (s.var_[0..channels], s.mean[0..channels], x[at..][0..channels]) |*q, m, v| q.* += (v - m) * (v - m);
    }
    for (s.var_[0..channels]) |*q| q.* /= rows;
}

/// out[0..c] = channel means, out[c..2c] = biased channel variances.
pub fn moments(x: []const f32, channels: usize, out: []f32) void {
    var s: Stats = undefined;
    statistics(x, channels, &s);
    for (out[0..channels], s.mean[0..channels]) |*o, v| o.* = @floatCast(v);
    for (out[channels..][0..channels], s.var_[0..channels]) |*o, v| o.* = @floatCast(v);
}

/// (x - mean) / sqrt(var + eps) per channel.
pub fn batchNorm(x: []const f32, channels: usize, eps: f32, out: []f32) void {
    var s: Stats = undefined;
    statistics(x, channels, &s);
    var mean: [max_channels]f32 = undefined;
    var rstd: [max_channels]f32 = undefined;
    for (0..channels) |c| {
        mean[c] = @floatCast(s.mean[c]);
        rstd[c] = @floatCast(1 / @sqrt(s.var_[c] + eps));
    }
    var at: usize = 0;
    while (at < x.len) : (at += channels) {
        for (out[at..][0..channels], x[at..][0..channels], mean[0..channels], rstd[0..channels]) |*o, v, m, r| o.* = (v - m) * r;
    }
}

/// dx += rstd * (g - mean(g) - xhat * mean(g * xhat)) per channel: the
/// gradient flows through the mean and variance as well as through x.
pub fn batchNormPull(x: []const f32, channels: usize, eps: f32, g: []const f32, dx: []f32) void {
    var s: Stats = undefined;
    statistics(x, channels, &s);
    var mean: [max_channels]f32 = undefined;
    var rstd: [max_channels]f32 = undefined;
    for (0..channels) |c| {
        mean[c] = @floatCast(s.mean[c]);
        rstd[c] = @floatCast(1 / @sqrt(s.var_[c] + eps));
    }
    var sum_g: [max_channels]f64 = undefined;
    var sum_gx: [max_channels]f64 = undefined;
    @memset(sum_g[0..channels], 0);
    @memset(sum_gx[0..channels], 0);
    var at: usize = 0;
    while (at < x.len) : (at += channels) {
        for (0..channels) |c| {
            const gv = g[at + c];
            sum_g[c] += gv;
            sum_gx[c] += @as(f64, gv) * ((x[at + c] - mean[c]) * rstd[c]);
        }
    }
    const rows: f64 = @floatFromInt(x.len / channels);
    var a: [max_channels]f32 = undefined;
    var b: [max_channels]f32 = undefined;
    for (0..channels) |c| {
        a[c] = @floatCast(sum_g[c] / rows);
        b[c] = @floatCast(sum_gx[c] / rows);
    }
    at = 0;
    while (at < x.len) : (at += channels) {
        for (0..channels) |c| {
            const xhat = (x[at + c] - mean[c]) * rstd[c];
            dx[at + c] += rstd[c] * (g[at + c] - a[c] - xhat * b[c]);
        }
    }
}

const T = std.testing;

test "channels are normalized independently over all other elements" {
    const x = [_]f32{ 1, 10, 3, 10, 5, 40, 7, 40 };
    var m: [4]f32 = undefined;
    moments(&x, 2, &m);
    try T.expectEqualSlices(f32, &.{ 4, 25, 5, 225 }, &m);
    var y: [8]f32 = undefined;
    batchNorm(&x, 2, 0, &y);
    try T.expectApproxEqAbs(@as(f32, -3.0 / 2.2360679), y[0], 1e-6);
    try T.expectEqual(@as(f32, -1), y[1]);
}

test "batch norm gradient matches finite differences, one channel apart" {
    var x = [_]f32{ 0.5, -1, 2, 0.25, -0.5, 1.5, 1, -2, 0.75, 0, -1.25, 1 };
    const g = [_]f32{ 1, -0.5, 0.25, 2, -1, 0.5, 0, 1, -0.25, 0.75, 1, -1 };
    var dx: [12]f32 = @splat(0);
    batchNormPull(&x, 3, 1e-5, &g, &dx);
    const h = 1.0 / 512.0;
    for (&x, dx) |*v, got| {
        const old = v.*;
        var y: [12]f32 = undefined;
        var sides: [2]f64 = .{ 0, 0 };
        for (&sides, [_]f32{ h, -h }) |*side, step| {
            v.* = old + step;
            batchNorm(&x, 3, 1e-5, &y);
            for (y, g) |a, b| side.* += @as(f64, a) * b;
        }
        v.* = old;
        try T.expectApproxEqAbs((sides[0] - sides[1]) / (2 * h), @as(f64, got), 2e-3);
    }
}
