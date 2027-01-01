//! The correlation baseline of the music model plan, for one pitched source:
//! 16 kHz analysis, a 1536-sample window centred on each 10 ms grid point,
//! normalized autocorrelation and a parabolic peak. A learned pitch model is
//! to be judged against this.
const std = @import("std");
const A = std.mem.Allocator;

pub const rate = 16000;
pub const hop = rate / 100;
pub const window = 1536;
/// MIDI notes searched.
pub const lowest = 24;
pub const highest = 96;
const min_lag: usize = @intFromFloat(@floor(period(highest)));
const max_lag: usize = @intFromFloat(@ceil(period(lowest)));
/// Samples of the shorter window that gives level: longer than one cycle of
/// the lowest note, so a steady bass note has a steady level, and short
/// enough that onsets stay within a couple of frames.
const level_window = 4 * hop;

fn period(midi: f64) f64 {
    return rate / (440 * std.math.pow(f64, 2, (midi - 69) / 12.0));
}

pub const Frame = struct {
    /// Fractional MIDI note; zero when unvoiced.
    pitch: f32,
    /// The correlation peak in [0, 1].
    confidence: f32,
    /// RMS of the 40 ms around the grid point.
    level: f32,
};

pub const Options = struct {
    /// The least a peak must reach to count as pitched.
    voicing: f32 = 0.6,
    /// Below this level nothing is pitched.
    silence: f32 = 0.003,
};

pub fn frameCount(samples: usize) usize {
    return if (samples == 0) 0 else (samples - 1) / hop + 1;
}

fn dot(a: []const f32, b: []const f32) f64 {
    const V = @Vector(8, f32);
    var sum: V = @splat(0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) sum += @as(V, a[i..][0..8].*) * @as(V, b[i..][0..8].*);
    var total: f64 = @reduce(.Add, sum);
    while (i < a.len) : (i += 1) total += a[i] * b[i];
    return total;
}

/// The frame centred on sample `centre` of 16 kHz audio.
pub fn analyze(x: []const f32, centre: usize, o: Options) Frame {
    var buf: [window]f32 = @splat(0);
    // Valid positions of the window; the rest stays zero.
    const lo = (window / 2) -| centre;
    const hi = @min(window, x.len + window / 2 -| centre);
    var mean: f64 = 0;
    for (lo..hi) |j| mean += x[centre + j - window / 2];
    if (hi > lo) mean /= @floatFromInt(hi - lo);
    for (lo..hi) |j| buf[j] = x[centre + j - window / 2] - @as(f32, @floatCast(mean));

    var power: f64 = 0;
    const from = centre -| level_window / 2;
    const to = @min(x.len, centre + level_window / 2);
    for (from..to) |i| power += @as(f64, x[i]) * x[i];
    const level: f32 = @floatCast(@sqrt(power / level_window));
    var out = Frame{ .pitch = 0, .confidence = 0, .level = level };
    if (level < o.silence) return out;

    // energy[i] = sum of squares of the first i samples.
    var energy: [window + 1]f64 = undefined;
    energy[0] = 0;
    for (buf, 0..) |v, i| energy[i + 1] = energy[i] + @as(f64, v) * v;
    var r: [max_lag + 2]f32 = undefined;
    var best: f32 = 0;
    for (min_lag - 1..max_lag + 2) |d| {
        const den = @sqrt((energy[window] - energy[d]) * energy[window - d] + 1e-12);
        r[d] = @floatCast(dot(buf[d..], buf[0 .. window - d]) / den);
    }
    for (min_lag..max_lag + 1) |d| {
        if (r[d] >= r[d - 1] and r[d] > r[d + 1]) best = @max(best, r[d]);
    }
    if (best < o.voicing) return out;
    // The shortest period about as good as the best avoids octave-down errors.
    for (min_lag..max_lag + 1) |d| {
        if (!(r[d] >= r[d - 1] and r[d] > r[d + 1] and r[d] >= 0.9 * best)) continue;
        const bend = r[d - 1] - 2 * r[d] + r[d + 1];
        const shift: f32 = if (bend < 0) 0.5 * (r[d - 1] - r[d + 1]) / bend else 0;
        const lag = @as(f64, @floatFromInt(d)) + shift;
        const midi = 69 + 12 * std.math.log2(rate / lag / 440.0);
        if (midi < lowest or midi > highest) return out;
        out.pitch = @floatCast(midi);
        out.confidence = std.math.clamp(r[d], 0, 1);
        return out;
    }
    return out;
}

/// One frame per 10 ms; the caller frees them.
pub fn track(gpa: A, x: []const f32, o: Options) ![]Frame {
    const out = try gpa.alloc(Frame, frameCount(x.len));
    for (out, 0..) |*f, m| f.* = analyze(x, m * hop, o);
    return out;
}

const T = std.testing;

fn tone(x: []f32, midi: f64, partials: []const f32) void {
    const hz = 440 * std.math.pow(f64, 2, (midi - 69) / 12.0);
    for (x, 0..) |*v, i| {
        var sum: f64 = 0;
        for (partials, 1..) |amp, h| sum += amp * @sin(2 * std.math.pi * hz * @as(f64, @floatFromInt(h * i)) / rate);
        v.* = @floatCast(0.3 * sum);
    }
}

test "pitch across the range, with harmonics and a missing fundamental" {
    var x: [rate / 2]f32 = undefined;
    for ([_]f64{ 28, 33, 45.5, 57, 69, 76.25, 84 }) |midi| {
        for ([_][]const f32{ &.{1}, &.{ 1, 0.6, 0.4 }, &.{ 0, 1, 0.8 } }) |partials| {
            tone(&x, midi, partials);
            const f = analyze(&x, x.len / 2, .{});
            try T.expectApproxEqAbs(midi, @as(f64, f.pitch), 0.15);
            try T.expect(f.confidence > 0.9);
        }
    }
}

test "the level of a steady lowest note is steady" {
    var x: [rate / 2]f32 = undefined;
    tone(&x, lowest, &.{1});
    var least: f32 = 1;
    var most: f32 = 0;
    var m: usize = 10 * hop;
    while (m < 40 * hop) : (m += hop) {
        const level = analyze(&x, m, .{}).level;
        least = @min(least, level);
        most = @max(most, level);
    }
    // Far from the halving that reads as a new attack.
    try T.expect(least > 0.8 * most);
}

test "silence and noise are unvoiced" {
    var x: [rate / 2]f32 = @splat(0);
    try T.expect(analyze(&x, 4000, .{}).pitch == 0);
    var prng = std.Random.DefaultPrng.init(3);
    for (&x) |*v| v.* = prng.random().float(f32) - 0.5;
    var m: usize = 0;
    while (m < x.len) : (m += hop) try T.expect(analyze(&x, m, .{}).pitch == 0);
    try T.expectEqual(@as(usize, 50), frameCount(x.len));
}
