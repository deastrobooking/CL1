//! Tensor-train (matrix product operator) reference contraction.
//! Stage: research reference. Not yet a tape op; see docs/ROADMAP.md.
//!
//! Two cores A[o0,i0,r] and B[r,o1,i1], all extents 2, act on a 2x2 input
//! without ever forming the virtual 4x4 matrix (guide section 11.2).
const std = @import("std");

pub const Cube = [2][2][2]f32;
pub const Mat = [2][2]f32;

pub fn apply(a: Cube, b: Cube, x: Mat) Mat {
    var tmp: Cube = std.mem.zeroes(Cube); // U[r,i,q] = sum_j B[r,q,j] X[i,j]
    var out: Mat = std.mem.zeroes(Mat);
    for (0..2) |r| for (0..2) |i| for (0..2) |q| for (0..2) |j| {
        tmp[r][i][q] += b[r][q][j] * x[i][j];
    };
    for (0..2) |p| for (0..2) |q| for (0..2) |i| for (0..2) |r| {
        out[p][q] += a[p][i][r] * tmp[r][i][q];
    };
    return out;
}

/// The dense operator the train represents: W[(p,q),(i,j)] = sum_r A[p,i,r] B[r,q,j].
pub fn reconstruct(a: Cube, b: Cube) [4][4]f32 {
    var w: [4][4]f32 = std.mem.zeroes([4][4]f32);
    for (0..2) |p| for (0..2) |q| for (0..2) |i| for (0..2) |j| for (0..2) |r| {
        w[p * 2 + q][i * 2 + j] += a[p][i][r] * b[r][q][j];
    };
    return w;
}

const T = std.testing;

test "identity plus twice a row swap" {
    var a: Cube = std.mem.zeroes(Cube);
    var b = a;
    for (0..2) |i| {
        a[i][i][0] = 1;
        b[0][i][i] = 1;
        a[i][1 - i][1] = 2;
        b[1][i][i] = 1;
    }
    try T.expectEqualDeep(@as(Mat, .{ .{ 7, 10 }, .{ 5, 8 } }), apply(a, b, .{ .{ 1, 2 }, .{ 3, 4 } }));
}

test "contraction equals the independently reconstructed dense matrix" {
    var a: Cube = undefined;
    var b: Cube = undefined;
    for (0..8) |n| {
        a[n >> 2][(n >> 1) & 1][n & 1] = @floatFromInt(@as(i32, @intCast((n * 3) % 5)) - 2);
        b[n >> 2][(n >> 1) & 1][n & 1] = @floatFromInt(@as(i32, @intCast((n * 5) % 7)) - 3);
    }
    const x = Mat{ .{ 1, -2 }, .{ 3, 4 } };
    const w = reconstruct(a, b);
    const y = apply(a, b, x);
    for (0..2) |p| for (0..2) |q| {
        var acc: f32 = 0;
        for (0..2) |i| for (0..2) |j| {
            acc += w[p * 2 + q][i * 2 + j] * x[i][j];
        };
        try T.expectEqual(acc, y[p][q]); // small integers: exact
    };
}
