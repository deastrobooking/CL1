//! CL1 Pitch: 260 correlation features, a 128-96 network and 290 classes, 73,922
//! parameters. Classes 0..288 are MIDI 24..96 in quarter semitones and 289 is
//! unvoiced.
const std = @import("std");
const net = @import("net.zig");
const fixtures = @import("fixtures.zig");
const pitch = @import("../audio/pitch.zig");
const gemm = @import("../ops/gemm.zig");
const cpu = @import("../ops/cpu.zig");
const training = @import("../train/optimizer.zig");

const A = std.mem.Allocator;

pub const architecture = 0x50495401;
pub const lags = 256;
pub const features = lags + 4;
pub const classes = 290;
pub const unvoiced = classes - 1;

/// Features of the frame centred on sample `centre` of 16 kHz audio.
/// `previous` is the log level of the frame before, updated here.
pub fn describe(x: []const f32, centre: usize, previous: *?f32, out: *[features]f32) void {
    var r: pitch.Lags = undefined;
    var buf: [pitch.window]f32 = undefined;
    const valid = pitch.correlate(x, centre, &r, &buf);
    // Logarithmically spaced periods from the highest note to the lowest.
    for (out[0..lags], 0..) |*v, k| {
        const note = @as(f64, pitch.highest) - @as(f64, @floatFromInt(k)) * (pitch.highest - pitch.lowest) / (lags - 1);
        const lag = pitch.period(note);
        const d: usize = @intFromFloat(lag);
        const part: f32 = @floatCast(lag - @floor(lag));
        v.* = r[d] + part * (r[d + 1] - r[d]);
    }
    var power: f64 = 0;
    var crossings: usize = 0;
    for (buf, 0..) |v, i| {
        power += @as(f64, v) * v;
        if (i > 0) crossings += @intFromBool((v < 0) != (buf[i - 1] < 0));
    }
    const level: f32 = @floatCast(std.math.log10(@max(1e-6, @sqrt(power / pitch.window))));
    out[lags] = level;
    out[lags + 1] = level - (previous.* orelse level);
    out[lags + 2] = @as(f32, @floatFromInt(crossings)) / pitch.window;
    out[lags + 3] = valid;
    previous.* = level;
}

/// The class of a measured pitch; zero pitch is unvoiced, and a pitch outside
/// the range is left out of training.
pub fn classOf(midi: f32) u32 {
    if (midi == 0) return unvoiced;
    const bin = @round((midi - pitch.lowest) * 4);
    return if (bin < 0 or bin >= unvoiced) cpu.ignore_label else @intFromFloat(bin);
}

const Shape = struct { batch: usize, training: bool };

fn build(s: Shape, g: *net.Graph) anyerror!?net.ValueId {
    const t = g.tape;
    const x = try g.input(&.{ s.batch, features });
    var h = try t.relu(try g.dense(x, features, 128, .{ .he = features }));
    h = try t.relu(try g.dense(h, 128, 96, .{ .he = 128 }));
    const logits = try g.dense(h, 96, classes, .{ .small = 96 });
    try g.output(logits);
    return if (s.training) try g.crossEntropy(logits, s.batch) else null;
}

/// Labeled frames, and the statistics that standardize their features.
pub const Data = struct {
    x: []f32,
    y: []u32,

    pub fn deinit(d: *Data, gpa: A) void {
        gpa.free(d.x);
        gpa.free(d.y);
    }

    pub fn labeled(t: fixtures.Take) usize {
        const known = t.known orelse return t.contour.len;
        return std.mem.countScalar(bool, known, true);
    }

    pub fn fromTakes(gpa: A, takes: []const fixtures.Take) !Data {
        var n: usize = 0;
        for (takes) |t| n += labeled(t);
        if (n == 0) return error.NoData;
        const x = try gpa.alloc(f32, n * features);
        errdefer gpa.free(x);
        const y = try gpa.alloc(u32, n);
        var at: usize = 0;
        for (takes) |t| {
            var previous: ?f32 = null;
            for (t.contour, 0..) |p, m| {
                if (t.known) |known| {
                    if (!known[m]) {
                        previous = null;
                        continue;
                    }
                }
                describe(t.audio, m * pitch.hop, &previous, x[at * features ..][0..features]);
                y[at] = classOf(p);
                at += 1;
            }
        }
        return .{ .x = x, .y = y };
    }
};

/// Mean and scale of every feature, as the model stores them.
fn statistics(x: []const f32, out: *[2 * features]f32) void {
    const n: f64 = @floatFromInt(x.len / features);
    for (0..features) |f| {
        var mean: f64 = 0;
        var square: f64 = 0;
        var i = f;
        while (i < x.len) : (i += features) mean += x[i];
        mean /= n;
        i = f;
        while (i < x.len) : (i += features) square += (x[i] - mean) * (x[i] - mean);
        out[f] = @floatCast(mean);
        out[features + f] = @floatCast(1 / @max(1e-3, @sqrt(square / n)));
    }
}

fn standardize(stats: []const f32, row: []f32) void {
    for (row, stats[0..features], stats[features..]) |*v, mean, scale| v.* = (v.* - mean) * scale;
}

pub const Train = struct {
    steps: u64 = 1500,
    batch: usize = 512,
    rate: f64 = 2e-3,
    seed: u64 = 7,
};

/// The batch of step `step`: a pure function of the seed, so a resumed run
/// sees what an uninterrupted one would have.
pub fn fillBatch(data: Data, stats: []const f32, set: Train, step: u64, x: []f32, y: []u32) void {
    var prng = std.Random.DefaultPrng.init(set.seed +% step *% 0x9e3779b97f4a7c15);
    const r = prng.random();
    for (y, 0..) |*label, i| {
        const k = r.uintLessThan(usize, data.y.len);
        const row = x[i * features ..][0..features];
        @memcpy(row, data.x[k * features ..][0..features]);
        standardize(stats, row);
        label.* = data.y[k];
    }
}

/// Returns the mean loss over the last tenth of the steps.
pub fn fit(gpa: A, weights: *net.Weights, data: Data, set: Train, team: ?*gemm.Team) !f32 {
    var stats: [2 * features]f32 = undefined;
    statistics(data.x, &stats);
    try weights.setExtra(&stats);
    var runner = try net.Runner.init(gpa, weights, team, Shape{ .batch = set.batch, .training = true }, build);
    defer runner.deinit();
    var opt = try runner.optimizer(weights, set.rate, set.steps);
    defer opt.deinit();
    var total: f64 = 0;
    const tail = @max(1, set.steps / 10);
    for (0..set.steps) |step| {
        fillBatch(data, &stats, set, step, try runner.input(0), try runner.labels(0));
        const loss = try runner.step(&opt, set.batch);
        if (step + tail >= set.steps) total += loss;
    }
    return @floatCast(total / @as(f64, @floatFromInt(tail)));
}

/// What one frame's posterior says.
pub const Estimate = struct {
    /// Fractional MIDI note; zero when unvoiced.
    pitch: f32,
    voiced: f32,
    /// Probability within two bins of the chosen one.
    mass: f32,
    /// Normalized entropy of the posterior.
    entropy: f32,
    /// Probability an octave away, the runner-up to watch.
    octave: f32,
    level: f32,

    pub fn frame(e: Estimate) pitch.Frame {
        return .{ .pitch = e.pitch, .confidence = if (e.pitch > 0) e.voiced else 0, .level = e.level };
    }
};

fn around(p: []const f32, bin: usize) struct { mass: f32, centre: f32 } {
    const lo = bin -| 2;
    const hi = @min(unvoiced, bin + 3);
    var mass: f32 = 0;
    var weighted: f32 = 0;
    for (lo..hi) |i| {
        mass += p[i];
        weighted += p[i] * @as(f32, @floatFromInt(i));
    }
    return .{ .mass = mass, .centre = if (mass > 0) weighted / mass else @floatFromInt(bin) };
}

/// Decodes one row of logits. Only the bins beside the peak are averaged: a
/// mean over the whole posterior can land between two octaves.
pub fn decode(logits: []const f32, level: f32) Estimate {
    var p: [classes]f32 = undefined;
    var peak: f32 = logits[0];
    for (logits) |v| peak = @max(peak, v);
    var sum: f32 = 0;
    for (&p, logits) |*v, l| {
        v.* = @exp(l - peak);
        sum += v.*;
    }
    var entropy: f32 = 0;
    var best: usize = 0;
    for (&p, 0..) |*v, i| {
        v.* /= sum;
        if (v.* > 0) entropy -= v.* * @log(v.*);
        if (i < unvoiced and v.* > p[best]) best = i;
    }
    const local = around(&p, best);
    var octave: f32 = 0;
    if (best >= 48) octave = around(&p, best - 48).mass;
    if (best + 48 < unvoiced) octave = @max(octave, around(&p, best + 48).mass);
    const voiced = 1 - p[unvoiced];
    const pitched = voiced >= 0.5 and local.mass >= 0.15;
    return .{
        .pitch = if (pitched) pitch.lowest + local.centre / 4 else 0,
        .voiced = voiced,
        .mass = local.mass,
        .entropy = entropy / @log(@as(f32, classes)),
        .octave = octave,
        .level = level,
    };
}

/// The neural decoder owns voicing and register. Trust the interpolated
/// period only when both estimates agree to within half a semitone.
pub fn refine(estimate: f32, peak: pitch.Frame) f32 {
    if (estimate > 0 and peak.pitch > 0 and peak.confidence >= 0.9 and @abs(estimate - peak.pitch) <= 0.5)
        return peak.pitch;
    return estimate;
}

test "correlation refines pitch without changing voicing or following octave jumps" {
    var peak = pitch.Frame{ .pitch = 60.07, .confidence = 0.96, .level = 0.1 };
    try std.testing.expectEqual(peak.pitch, refine(60, peak));
    try std.testing.expectEqual(@as(f32, 0), refine(0, peak));
    try std.testing.expectEqual(@as(f32, 72), refine(72, peak));
    peak.confidence = 0.3;
    try std.testing.expectEqual(@as(f32, 60), refine(60, peak));
}

const batch_frames = 256;

/// One estimate per 10 ms of 16 kHz audio; the caller frees them.
pub fn track(gpa: A, weights: *net.Weights, x: []const f32, team: ?*gemm.Team) ![]Estimate {
    if (weights.extra.len != 2 * features) return error.Architecture;
    var runner = try net.Runner.init(gpa, weights, team, Shape{ .batch = batch_frames, .training = false }, build);
    defer runner.deinit();
    const out = try gpa.alloc(Estimate, pitch.frameCount(x.len));
    errdefer gpa.free(out);
    var previous: ?f32 = null;
    var first: usize = 0;
    while (first < out.len) : (first += batch_frames) {
        const count = @min(batch_frames, out.len - first);
        const input = try runner.input(0);
        @memset(input, 0);
        for (0..count) |i| {
            const row = input[i * features ..][0..features];
            describe(x, (first + i) * pitch.hop, &previous, row[0..features]);
            standardize(weights.extra, row);
        }
        const logits = try (try runner.session.forward()).value(runner.outputs[0]);
        for (out[first..][0..count], 0..) |*e, i| e.* = decode(logits[i * classes ..][0..classes], pitch.levelAt(x, (first + i) * pitch.hop));
    }
    return out;
}

const T = std.testing;

test "the class grid and the decoder" {
    try T.expectEqual(@as(u32, 0), classOf(24));
    try T.expectEqual(@as(u32, 288), classOf(96));
    try T.expectEqual(unvoiced, classOf(0));
    try T.expectEqual(cpu.ignore_label, classOf(100));
    var logits: [classes]f32 = @splat(0);
    logits[180] = 12; // MIDI 69
    logits[181] = 12;
    logits[132] = 9; // an octave below
    const e = decode(&logits, 0.1);
    try T.expectApproxEqAbs(@as(f32, 69.125), e.pitch, 0.01);
    try T.expect(e.voiced > 0.99 and e.octave > 0.01 and e.mass > 0.9);
    logits = @splat(0);
    logits[unvoiced] = 20;
    try T.expectEqual(@as(f32, 0), decode(&logits, 0).pitch);
}

test "the network has the planned size, learns, and resumes exactly" {
    var takes: [3]fixtures.Take = undefined;
    for (&takes, 0..) |*t, i| t.* = try fixtures.take(T.allocator, i, .instrument, 200, false);
    defer for (&takes) |*t| t.deinit(T.allocator);
    var data = try Data.fromTakes(T.allocator, &takes);
    defer data.deinit(T.allocator);
    const set = Train{ .steps = 6, .batch = 32 };
    var stats: [2 * features]f32 = undefined;
    statistics(data.x, &stats);
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();

    var losses: [2][3]f32 = undefined;
    for (0..2) |run| {
        var w = net.Weights.init(T.allocator, 1);
        defer w.deinit();
        var runner = try net.Runner.init(T.allocator, &w, null, Shape{ .batch = set.batch, .training = true }, build);
        defer runner.deinit();
        try T.expectEqual(@as(usize, 73_922), w.count());
        var opt = try runner.optimizer(&w, set.rate, set.steps);
        defer opt.deinit();
        // The second run starts from the checkpoint of the first.
        var step: usize = 0;
        if (run == 1) {
            try runner.session.load(&opt, runner.params, T.io, tmp.dir, "resume.bin");
            step = 3;
        }
        while (step < 6) : (step += 1) {
            fillBatch(data, &stats, set, step, try runner.input(0), try runner.labels(0));
            const loss = try runner.step(&opt, set.batch);
            if (step >= 3) losses[run][step - 3] = loss;
            if (run == 0 and step == 2) try runner.session.save(&opt, runner.params, T.io, tmp.dir, "resume.bin");
        }
    }
    try T.expectEqualSlices(f32, &losses[0], &losses[1]);
}
