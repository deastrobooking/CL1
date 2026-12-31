//! Packed, register-blocked matrix product: the engine from guide 05
//! (docs/Zig_CPU_Kernels.md), bound to the unified engine's kernels.
//!
//! This path uses fused multiply-add, so its results differ from the scalar
//! kernel in the last bits. It is selected only under
//! `NumericPolicy.fma_allowed`; `cpu.matmul` remains the strict oracle.
const std = @import("std");
const g05 = @import("../guides/g05_kernels.zig");

const A = std.mem.Allocator;
pub const Shape = g05.Shape;
pub const Narrow = g05.Narrow; // 4 lanes: one NEON / SSE register
pub const Mid = g05.Mid; // 8 lanes: AVX2
pub const Wide = g05.Wide; // 16 lanes: AVX-512

/// Default tile. Chosen by measurement, not by native register width: on an
/// Apple M3 (128-bit NEON) the 8-lane tile reaches about 80 GFLOP/s against
/// 35-55 for the 4- and 16-lane tiles. Re-measure with `zig build bench`
/// before changing it for another target.
pub const Kernel = Mid;

/// c[m,n] (+)= a[m,k] b[k,n], all dense row-major. Packs b on every call,
/// which is the eager-mode cost; a prepared plan would keep the packed copy.
pub fn mulWith(comptime E: type, gpa: A, s: Shape, a: []const f32, b: []const f32, c: []f32, accumulate: bool) !void {
    const buf = try gpa.alloc(f32, try E.packedLen(s.k, s.n));
    defer gpa.free(buf);
    const p = try E.pack(buf, b, s.k, s.n, 0);
    const job = try E.bind(s, a, p, 0, c, .{ .accumulate = accumulate });
    job.run();
}

pub fn mul(gpa: A, s: Shape, a: []const f32, b: []const f32, c: []f32, accumulate: bool) !void {
    return mulWith(Kernel, gpa, s, a, b, c, accumulate);
}

/// dst[cols,rows] = transpose of src[rows,cols].
pub fn transpose(src: []const f32, rows: usize, cols: usize, dst: []f32) void {
    std.debug.assert(src.len == rows * cols and dst.len == src.len);
    for (0..rows) |i| for (0..cols) |j| {
        dst[j * rows + i] = src[i * cols + j];
    };
}

const T = std.testing;

test "packed product agrees with an f64 reference on awkward shapes" {
    var prng = std.Random.DefaultPrng.init(5);
    const rng = prng.random();
    for ([_]Shape{ .{ .m = 1, .k = 1, .n = 1 }, .{ .m = 7, .k = 13, .n = 9 }, .{ .m = 33, .k = 130, .n = 65 }, .{ .m = 4, .k = 0, .n = 3 }, .{ .m = 0, .k = 3, .n = 3 } }) |s| {
        const a = try T.allocator.alloc(f32, s.m * s.k);
        defer T.allocator.free(a);
        const b = try T.allocator.alloc(f32, s.k * s.n);
        defer T.allocator.free(b);
        const c = try T.allocator.alloc(f32, s.m * s.n);
        defer T.allocator.free(c);
        for (a) |*v| v.* = rng.float(f32) * 2 - 1;
        for (b) |*v| v.* = rng.float(f32) * 2 - 1;
        inline for (.{ Narrow, Mid, Wide }) |E| {
            @memset(c, 1);
            try mulWith(E, T.allocator, s, a, b, c, false);
            try mulWith(E, T.allocator, s, a, b, c, true); // accumulate: now 2ab
            for (0..s.m) |i| for (0..s.n) |j| {
                var acc: f64 = 0;
                for (0..s.k) |h| acc += @as(f64, a[i * s.k + h]) * b[h * s.n + j];
                try T.expectApproxEqAbs(2 * acc, @as(f64, c[i * s.n + j]), 1e-4);
            };
        }
    }
}

test "transpose round trip" {
    const src = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var t: [6]f32 = undefined;
    var back: [6]f32 = undefined;
    transpose(&src, 2, 3, &t);
    try T.expectEqualSlices(f32, &.{ 1, 4, 2, 5, 3, 6 }, &t);
    transpose(&t, 3, 2, &back);
    try T.expectEqualSlices(f32, &src, &back);
}
