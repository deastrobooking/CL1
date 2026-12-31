//! Geometric product for Euclidean Cl(3,0) over a trailing coefficient axis.
//!
//! Blade order by bitmask: [1, e1, e2, e12, e3, e13, e23, e123].
//! e_a e_b = sign(a,b) e_(a xor b). The 64 signs are a comptime table; the
//! bit-counting formula below is kept as the independent oracle
//! (docs/ZML_Tensor_Runtime.md section 10).
const std = @import("std");

pub const width = 8;

/// Reference sign: count basis-vector crossings needed to sort a then b.
pub fn signRef(a: usize, b: usize) f32 {
    var s: f32 = 1;
    for (0..3) |k| {
        const bit = @as(usize, 1) << @intCast(k);
        if (a & bit != 0 and @popCount(b & (bit - 1)) % 2 == 1) s = -s;
    }
    return s;
}

pub const sign: [width][width]f32 = blk: {
    var t: [width][width]f32 = undefined;
    for (0..width) |a| for (0..width) |b| {
        var n: usize = 0;
        for (0..3) |i| {
            if (a & (1 << i) == 0) continue;
            for (0..i) |j| {
                if (b & (1 << j) != 0) n += 1;
            }
        }
        t[a][b] = if (n % 2 == 0) 1 else -1;
    };
    break :blk t;
};

/// c = a b for one multivector.
pub fn product(a: *const [width]f32, b: *const [width]f32, c: *[width]f32) void {
    c.* = @splat(0);
    for (0..width) |i| for (0..width) |j| {
        c[i ^ j] += sign[i][j] * a[i] * b[j];
    };
}

/// Accumulates the pullback of c = a b:
///   da[i] += sum_j sign[i][j] b[j] g[i^j]
///   db[j] += sum_i sign[i][j] a[i] g[i^j]
pub fn pull(a: *const [width]f32, b: *const [width]f32, g: *const [width]f32, da: ?*[width]f32, db: ?*[width]f32) void {
    for (0..width) |i| for (0..width) |j| {
        const sg = sign[i][j] * g[i ^ j];
        if (da) |p| p[i] += sg * b[j];
        if (db) |p| p[j] += sg * a[i];
    };
}

const T = std.testing;

fn blade(i: usize) [width]f32 {
    var v: [width]f32 = @splat(0);
    v[i] = 1;
    return v;
}

test "sign table equals the bit-counting oracle for all 64 pairs" {
    for (0..width) |a| for (0..width) |b| try T.expectEqual(signRef(a, b), sign[a][b]);
}

test "every basis blade product and both derivatives" {
    // The structured-op gate: each of the 64 products hits exactly one
    // destination blade with the tabulated sign, and both pullbacks agree.
    for (0..width) |i| for (0..width) |j| {
        const a = blade(i);
        const b = blade(j);
        var c: [width]f32 = undefined;
        product(&a, &b, &c);
        for (0..width) |k| {
            const want: f32 = if (k == i ^ j) signRef(i, j) else 0;
            try T.expectEqual(want, c[k]);
        }
        const g = blade(i ^ j);
        var da: [width]f32 = @splat(0);
        var db: [width]f32 = @splat(0);
        pull(&a, &b, &g, &da, &db);
        // d c[i^j] / d a[i] = sign * b[j] = sign, and likewise for b[j].
        try T.expectEqual(signRef(i, j), da[i]);
        try T.expectEqual(signRef(i, j), db[j]);
    };
}

test "vector product splits into dot and wedge" {
    var u: [width]f32 = @splat(0);
    var v: [width]f32 = @splat(0);
    u[1] = 1;
    u[2] = 2;
    v[1] = 3;
    v[4] = 4;
    var c: [width]f32 = undefined;
    product(&u, &v, &c);
    try T.expectEqualSlices(f32, &.{ 3, 0, 0, -6, 0, 4, 8, 0 }, &c);
    var r: [width]f32 = undefined;
    product(&v, &u, &r);
    try T.expectEqualSlices(f32, &.{ 3, 0, 0, 6, 0, -4, -8, 0 }, &r);
}

test "associativity on dense multivectors" {
    var a: [width]f32 = undefined;
    var b: [width]f32 = undefined;
    var c: [width]f32 = undefined;
    for (0..width) |i| {
        a[i] = @floatFromInt(@as(i32, @intCast(i)) - 3);
        b[i] = @floatFromInt(@as(i32, @intCast((i * 5) % 7)) - 2);
        c[i] = @floatFromInt(@as(i32, @intCast((i * 3) % 5)) - 1);
    }
    var ab: [width]f32 = undefined;
    var bc: [width]f32 = undefined;
    var l: [width]f32 = undefined;
    var r: [width]f32 = undefined;
    product(&a, &b, &ab);
    product(&ab, &c, &l);
    product(&b, &c, &bc);
    product(&a, &bc, &r);
    try T.expectEqualSlices(f32, &l, &r); // small integers: exact in f32
}
