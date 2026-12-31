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

/// Persistent workers (guide 05). Lanes take disjoint row ranges, so a
/// product is bit-identical at any thread count. One submitting thread.
pub const Team = g05.Team;

/// Below this many multiply-adds, waking the team costs more than it saves.
/// A starting value, not a tuned one.
pub const team_threshold = 1 << 18;

fn dispatch(team: ?*Team, job: *const g05.Job) void {
    const s = job.s;
    if (team) |t| if (s.m * s.k * s.n >= team_threshold) return t.run(job);
    job.run();
}

/// Runs `body(context, lo, hi)` over disjoint ranges covering [0, units), on
/// the team's threads when `work`, in elements touched, repays waking them.
/// The body may only write what its own range owns.
pub fn forRange(team: ?*Team, units: usize, work: usize, context: anytype, comptime body: fn (@TypeOf(context), usize, usize) void) void {
    const Context = @TypeOf(context);
    const Run = struct {
        job: g05.Job,
        context: Context,
        // The team hands out rows in eights; one unit is one eight.
        fn range(job: *const g05.Job, lo: usize, hi: usize) void {
            const run: *const @This() = @fieldParentPtr("job", job);
            body(run.context, lo / 8, hi / 8);
        }
    };
    const run = Run{ .context = context, .job = .{ .s = .{ .m = units * 8, .k = 0, .n = 0 }, .a = &.{}, .p = &.{}, .c = &.{}, .opts = .{}, .runRange = Run.range } };
    if (team) |t| if (work >= 1 << 14) return t.run(&run.job);
    run.job.run();
}

/// Default tile. Chosen by measurement, not by native register width: on an
/// Apple M3 (128-bit NEON) the 8-lane tile reaches about 80 GFLOP/s against
/// 35-55 for the 4- and 16-lane tiles. Re-measure with `zig build bench`
/// before changing it for another target.
pub const Kernel = Mid;

fn product(comptime E: type, gpa: A, team: ?*Team, s: Shape, a: []const f32, b: []const f32, c: []f32, opts: g05.Options) !void {
    const buf = try gpa.alloc(f32, try E.packedLen(s.k, s.n));
    defer gpa.free(buf);
    const p = try E.pack(buf, b, s.k, s.n, 0);
    const job = try E.bind(s, a, p, 0, c, opts);
    dispatch(team, &job);
}

/// A packed right operand, tagged with the revision it was packed from.
pub const Packed = Kernel.Packed;

pub fn packedLen(k: usize, n: usize) !usize {
    return Kernel.packedLen(k, n);
}

/// Packs b[k,n] into `buf`, which holds `packedLen(k, n)` elements.
pub fn pack(buf: []f32, b: []const f32, k: usize, n: usize, revision: u64) !Packed {
    return Kernel.pack(buf, b, k, n, revision);
}

/// c = relu?(a packed + bias). `error.Stale` if `w` is not from `revision`.
pub fn mulPacked(team: ?*Team, s: Shape, a: []const f32, w: Packed, revision: u64, bias: ?[]const f32, relu: bool, c: []f32) !void {
    const job = try Kernel.bind(s, a, w, revision, c, .{ .bias = bias, .relu = relu });
    dispatch(team, &job);
}

/// c[m,n] (+)= a[m,k] b[k,n], all dense row-major. Packs b on every call,
/// which is the eager-mode cost; a session keeps the packed copy instead.
pub fn mulWith(comptime E: type, gpa: A, s: Shape, a: []const f32, b: []const f32, c: []f32, accumulate: bool) !void {
    return product(E, gpa, null, s, a, b, c, .{ .accumulate = accumulate });
}

pub fn mul(gpa: A, team: ?*Team, s: Shape, a: []const f32, b: []const f32, c: []f32, accumulate: bool) !void {
    return product(Kernel, gpa, team, s, a, b, c, .{ .accumulate = accumulate });
}

/// c = relu?(a b + bias), with the bias row and relu applied inside the last
/// kernel pass, so the intermediates are never written to memory.
pub fn mulFused(gpa: A, team: ?*Team, s: Shape, a: []const f32, b: []const f32, bias: []const f32, relu: bool, c: []f32) !void {
    return product(Kernel, gpa, team, s, a, b, c, .{ .bias = bias, .relu = relu });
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
