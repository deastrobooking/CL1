//! Finite-record STFT and its overlap-add inverse for one channel, ported from
//! the audio DSP guide: every hop-aligned frame touching a sample is kept, the
//! signal is zero outside the clip, and a dual window makes analysis followed
//! by synthesis the identity. The gradients of the guide are not ported yet.
const std = @import("std");
const A = std.mem.Allocator;

pub fn Stft(comptime n: usize, comptime hop: usize) type {
    if (n < 2 or n & (n - 1) != 0 or hop == 0 or hop > n / 2) @compileError("invalid FFT size or hop");
    return struct {
        const Self = @This();
        pub const bins = n / 2 + 1;
        /// Padding before the first sample.
        pub const pad = (n - 1) / hop * hop;
        pub const C = struct { r: f32 = 0, i: f32 = 0 };
        pub const Work = [n]C;

        roots: [n / 2]C,
        analysis: [n]f32,
        dual: [n]f32,

        /// The sine window.
        pub fn init() Self {
            var p: Self = undefined;
            var power: [hop]f64 = @splat(0);
            for (0..n) |j| {
                const a = @sin(std.math.pi * (@as(f64, @floatFromInt(j)) + 0.5) / n);
                p.analysis[j] = @floatCast(a);
                power[j % hop] += a * a;
            }
            for (&p.dual, p.analysis, 0..) |*b, a, j| b.* = @floatCast(a / power[j % hop]);
            for (&p.roots, 0..) |*v, k| {
                const angle = -2 * std.math.pi * @as(f64, @floatFromInt(k)) / n;
                v.* = .{ .r = @floatCast(@cos(angle)), .i = @floatCast(@sin(angle)) };
            }
            return p;
        }

        pub fn frames(len: usize) usize {
            return if (len == 0) 0 else 1 + (len - 1 + pad) / hop;
        }

        pub fn fft(p: *const Self, z: *Work, back: bool) void {
            var j: usize = 0;
            for (1..n) |i| {
                var bit: usize = n / 2;
                while (j & bit != 0) : (bit >>= 1) j ^= bit;
                j ^= bit;
                if (i < j) std.mem.swap(C, &z[i], &z[j]);
            }
            var width: usize = 2;
            while (width <= n) : (width *= 2) {
                const half = width / 2;
                var base: usize = 0;
                while (base < n) : (base += width) {
                    for (0..half) |k| {
                        const root = p.roots[k * (n / width)];
                        const im = if (back) -root.i else root.i;
                        const a = z[base + k];
                        const v = z[base + k + half];
                        const b = C{ .r = v.r * root.r - v.i * im, .i = v.r * im + v.i * root.r };
                        z[base + k] = .{ .r = a.r + b.r, .i = a.i + b.i };
                        z[base + k + half] = .{ .r = a.r - b.r, .i = a.i - b.i };
                    }
                }
            }
            if (back) for (z) |*v| {
                v.r /= n;
                v.i /= n;
            };
        }

        /// z holds `frames(x.len) * bins` values.
        pub fn forward(p: *const Self, x: []const f32, z: []C, work: *Work) void {
            std.debug.assert(z.len == frames(x.len) * bins);
            for (0..frames(x.len)) |m| {
                for (work, p.analysis, 0..) |*v, w, j| {
                    const t = m * hop + j;
                    v.* = .{ .r = if (t >= pad and t - pad < x.len) x[t - pad] * w else 0 };
                }
                p.fft(work, false);
                @memcpy(z[m * bins ..][0..bins], work[0..bins]);
                z[m * bins].i = 0;
                z[m * bins + bins - 1].i = 0;
            }
        }

        pub fn inverse(p: *const Self, z: []const C, x: []f32, work: *Work) void {
            std.debug.assert(z.len == frames(x.len) * bins);
            @memset(x, 0);
            for (0..frames(x.len)) |m| {
                for (0..bins) |k| {
                    var v = z[m * bins + k];
                    if (k == 0 or k == n / 2) v.i = 0;
                    work[k] = v;
                    if (k > 0 and k < n / 2) work[n - k] = .{ .r = v.r, .i = -v.i };
                }
                p.fft(work, true);
                for (work, p.dual, 0..) |v, w, j| {
                    const t = m * hop + j;
                    if (t >= pad and t - pad < x.len) x[t - pad] += v.r * w;
                }
            }
        }
    };
}

const T = std.testing;

test "a unit transform pair returns the signal, edges included" {
    const S = Stft(2048, 512);
    const p = S.init();
    var work: S.Work = undefined;
    var prng = std.Random.DefaultPrng.init(1);
    for ([_]usize{ 1, 7, 511, 512, 513, 5000 }) |len| {
        const x = try T.allocator.alloc(f32, len);
        defer T.allocator.free(x);
        const y = try T.allocator.alloc(f32, len);
        defer T.allocator.free(y);
        const z = try T.allocator.alloc(S.C, S.frames(len) * S.bins);
        defer T.allocator.free(z);
        for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
        p.forward(x, z, &work);
        p.inverse(z, y, &work);
        for (x, y) |a, b| try T.expectApproxEqAbs(a, b, 1e-5);
    }
}

test "forward agrees with a direct transform of the first whole frame" {
    const S = Stft(16, 4);
    const p = S.init();
    var work: S.Work = undefined;
    var x: [20]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(0.7 * @as(f32, @floatFromInt(i)));
    var z: [S.frames(20) * S.bins]S.C = undefined;
    p.forward(&x, &z, &work);
    // Frame pad / hop starts at sample zero.
    for (z[S.pad / 4 * S.bins ..][0..S.bins], 0..) |got, k| {
        var r: f64 = 0;
        var i: f64 = 0;
        for (0..16) |j| {
            const angle = -2 * std.math.pi * @as(f64, @floatFromInt(j * k)) / 16;
            const v = @as(f64, x[j]) * p.analysis[j];
            r += v * @cos(angle);
            i += v * @sin(angle);
        }
        try T.expectApproxEqAbs(r, @as(f64, got.r), 1e-5);
        try T.expectApproxEqAbs(i, @as(f64, got.i), 1e-5);
    }
}
