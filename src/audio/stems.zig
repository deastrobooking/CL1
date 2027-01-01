//! Two-stem prints and their scores: the session manifest, the null check of
//! the exports against the premaster, the linked real oracle mask and the
//! baselines a separator has to beat. Sample zero, length and channel order
//! are the source's, and the remainder is always mix minus target.
const std = @import("std");
const wav = @import("wav.zig");
const stft = @import("stft.zig");
const A = std.mem.Allocator;

pub const Transform = stft.Stft(2048, 512);

/// The fields of the plan's manifest that separation needs.
pub const Split = enum { train, validation, test_locked };

pub const Manifest = struct {
    schema: u32,
    family: []const u8,
    take: []const u8,
    split: Split,
    sample_rate: u32,
    length_samples: u64,
    audio: struct {
        premaster: ?[]const u8 = null,
        drums: []const u8,
        rest: []const u8,
    },
};

/// Exported files live beside the manifest: a name with a path in it is
/// refused.
fn plain(name: []const u8) !void {
    if (name.len == 0 or std.mem.indexOfAny(u8, name, "/\\\x00") != null or std.mem.eql(u8, name, "..") or std.mem.eql(u8, name, ".")) return error.FileName;
}

pub const Session = struct {
    split: Split,

    rate: u32,
    drums: wav.Sound,
    rest: wav.Sound,
    mix: wav.Sound,
    /// The premaster against drums + rest, when the manifest names one.
    null_check: ?Residual,

    /// Inspection can open any split. Check this before copying data into training.
    pub fn checkTraining(s: *const Session) !void {
        if (s.split != .train) return error.NotTrainingSplit;
        if (s.rate != 48000) return error.SampleRate;
        if (s.null_check) |r| {
            if (!std.math.isFinite(r.peak) or !std.math.isFinite(r.relative) or r.peak > 1e-4 or r.relative > -60 and r.peak > 1e-7)
                return error.PremasterMismatch;
        }
    }

    pub fn deinit(s: *Session, gpa: A) void {
        s.drums.deinit(gpa);
        s.rest.deinit(gpa);
        s.mix.deinit(gpa);
    }

    /// Reads `session.json` in `dir` and its exports, refusing pairs that
    /// differ in rate, channels or length from what the manifest states.
    pub fn open(gpa: A, io: std.Io, dir: std.Io.Dir) !Session {
        const text = try dir.readFileAlloc(io, "session.json", gpa, .limited(1 << 20));
        defer gpa.free(text);
        const parsed = try std.json.parseFromSlice(Manifest, gpa, text, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const m = parsed.value;
        if (m.schema != 1) return error.Schema;
        const read = struct {
            fn f(a: A, i: std.Io, d: std.Io.Dir, name: []const u8, want: Manifest) !wav.Sound {
                try plain(name);
                var s = try wav.load(a, i, d, name);
                errdefer s.deinit(a);
                if (s.rate != want.sample_rate) return error.SampleRate;
                if (s.channels != 2) return error.Channels;
                if (s.frames() != want.length_samples) return error.Length;
                return s;
            }
        }.f;
        var drums = try read(gpa, io, dir, m.audio.drums, m);
        errdefer drums.deinit(gpa);
        var rest = try read(gpa, io, dir, m.audio.rest, m);
        errdefer rest.deinit(gpa);
        const data = try gpa.alloc(f32, drums.data.len);
        errdefer gpa.free(data);
        for (data, drums.data, rest.data) |*x, d, r| x.* = d + r;
        var check: ?Residual = null;
        if (m.audio.premaster) |name| {
            var reference = try read(gpa, io, dir, name, m);
            defer reference.deinit(gpa);
            check = residual(reference.data, data);
        }
        return .{ .split = m.split, .rate = m.sample_rate, .drums = drums, .rest = rest, .mix = .{ .rate = m.sample_rate, .channels = 2, .data = data }, .null_check = check };
    }
};

pub const Residual = struct {
    peak: f32,
    /// Error energy over reference energy, in dB.
    relative: f64,
};

pub fn residual(reference: []const f32, estimate: []const f32) Residual {
    std.debug.assert(reference.len == estimate.len);
    var peak: f32 = 0;
    var err: f64 = 0;
    var ref: f64 = 0;
    for (reference, estimate) |x, y| {
        peak = @max(peak, @abs(x - y));
        err += @as(f64, x - y) * (x - y);
        ref += @as(f64, x) * x;
    }
    return .{ .peak = peak, .relative = 10 * std.math.log10((err + 1e-20) / (ref + 1e-20)) };
}

/// Signal-to-error ratio in dB with no gain fitting; null for a silent
/// reference, which has to be judged by its leakage instead.
pub fn score(reference: []const f32, estimate: []const f32) ?f64 {
    var ref: f64 = 0;
    var err: f64 = 0;
    for (reference, estimate) |s, e| {
        ref += @as(f64, s) * s;
        err += @as(f64, s - e) * (s - e);
    }
    return if (ref == 0) null else 10 * std.math.log10(ref / (err + 1e-12));
}

/// The target estimate of the best per-bin real gain in [0, 1], shared by
/// both channels and computed from the true target: a bound on what such a
/// mask can do for that per-bin error, not something a model can see.
/// With no target, every gain is one.
pub fn oracle(gpa: A, mix: wav.Sound, target: ?wav.Sound) !wav.Sound {
    if (target) |t| if (t.data.len != mix.data.len or t.channels != mix.channels or t.rate != mix.rate) return error.Pair;
    const len = mix.frames();
    const count = try std.math.mul(usize, Transform.frames(len), Transform.bins);
    const plan = try gpa.create(Transform);
    defer gpa.destroy(plan);
    plan.* = Transform.init();
    var work: Transform.Work = undefined;
    const audio = try gpa.alloc(f32, len);
    defer gpa.free(audio);
    const x = try gpa.alloc(Transform.C, try std.math.mul(usize, count, mix.channels));
    defer gpa.free(x);
    const d = try gpa.alloc(Transform.C, count);
    defer gpa.free(d);
    const cross = try gpa.alloc(f64, count);
    defer gpa.free(cross);
    const power = try gpa.alloc(f64, count);
    defer gpa.free(power);
    @memset(cross, 0);
    @memset(power, 0);
    for (0..mix.channels) |c| {
        const bins = x[c * count ..][0..count];
        mix.channel(c, audio);
        plan.forward(audio, bins, &work);
        const t = target orelse continue;
        t.channel(c, audio);
        plan.forward(audio, d, &work);
        for (bins, d, cross, power) |a, b, *num, *den| {
            num.* += @as(f64, a.r) * b.r + @as(f64, a.i) * b.i;
            den.* += @as(f64, a.r) * a.r + @as(f64, a.i) * a.i;
        }
    }
    const out = try gpa.alloc(f32, mix.data.len);
    errdefer gpa.free(out);
    for (0..mix.channels) |c| {
        const bins = x[c * count ..][0..count];
        if (target != null) for (bins, cross, power) |*v, num, den| {
            const gain: f32 = if (den > 0) @floatCast(std.math.clamp(num / den, 0, 1)) else 0;
            v.r *= gain;
            v.i *= gain;
        };
        plan.inverse(bins, audio, &work);
        for (audio, 0..) |v, i| out[i * mix.channels + c] = v;
    }
    return .{ .rate = mix.rate, .channels = mix.channels, .data = out };
}

/// remainder = mix - target.
pub fn remainder(gpa: A, mix: wav.Sound, target: wav.Sound) !wav.Sound {
    if (target.data.len != mix.data.len or target.channels != mix.channels) return error.Pair;
    const out = try gpa.alloc(f32, mix.data.len);
    for (out, mix.data, target.data) |*r, x, d| r.* = x - d;
    return .{ .rate = mix.rate, .channels = mix.channels, .data = out };
}

const T = std.testing;

fn noise(buf: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (buf) |*v| v.* = prng.random().float(f32) - 0.5;
}

test "unit mask and complementary print null; the oracle separates disjoint tones" {
    const frames = 12000;
    var low: [2 * frames]f32 = undefined;
    var high: [2 * frames]f32 = undefined;
    var sum: [2 * frames]f32 = undefined;
    for (0..frames) |i| {
        const t: f32 = @floatFromInt(i);
        for (0..2) |c| {
            low[2 * i + c] = 0.4 * @sin(2 * std.math.pi * 120 * t / 48000);
            high[2 * i + c] = (if (c == 0) @as(f32, 0.3) else 0.1) * @sin(2 * std.math.pi * 5000 * t / 48000);
            sum[2 * i + c] = low[2 * i + c] + high[2 * i + c];
        }
    }
    const mix = wav.Sound{ .rate = 48000, .channels = 2, .data = &sum };
    var unit = try oracle(T.allocator, mix, null);
    defer unit.deinit(T.allocator);
    for (sum, unit.data) |a, b| try T.expectApproxEqAbs(a, b, 1e-5);
    var est = try oracle(T.allocator, mix, .{ .rate = 48000, .channels = 2, .data = &low });
    defer est.deinit(T.allocator);
    var rest = try remainder(T.allocator, mix, est);
    defer rest.deinit(T.allocator);
    try T.expect(score(&low, est.data).? > 25);
    try T.expect(score(&high, rest.data).? > 20);
    for (sum, est.data, rest.data) |x, d, r| try T.expectApproxEqAbs(x, d + r, 1e-6);
    try T.expect(score(&.{ 0, 0 }, &.{ 1, 1 }) == null);
}

test "a session loads, nulls against its premaster and refuses bad pairs" {
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    var drums: [64]f32 = undefined;
    var rest: [64]f32 = undefined;
    var pre: [64]f32 = undefined;
    noise(&drums, 1);
    noise(&rest, 2);
    for (&pre, drums, rest) |*v, d, r| v.* = d + r;
    for ([_]struct { name: []const u8, data: []f32 }{ .{ .name = "d.wav", .data = &drums }, .{ .name = "r.wav", .data = &rest }, .{ .name = "p.wav", .data = &pre }, .{ .name = "short.wav", .data = rest[0..62] } }) |f| {
        try wav.save(T.allocator, T.io, tmp.dir, f.name, .{ .rate = 48000, .channels = 2, .data = f.data });
    }
    const manifest =
        \\{{"schema":1,"family":"f","take":"t","split":"train","sample_rate":48000,"length_samples":32,
        \\"audio":{{"premaster":"p.wav","drums":"d.wav","rest":"{s}"}}}}
    ;
    var buf: [512]u8 = undefined;
    const write = struct {
        fn f(dir: std.Io.Dir, data: []const u8) !void {
            try dir.writeFile(T.io, .{ .sub_path = "session.json", .data = data });
        }
    }.f;
    try write(tmp.dir, try std.fmt.bufPrint(&buf, manifest, .{"r.wav"}));
    var s = try Session.open(T.allocator, T.io, tmp.dir);
    defer s.deinit(T.allocator);
    try T.expectEqual(@as(f32, 0), s.null_check.?.peak);
    try s.checkTraining();
    s.split = .validation;
    try T.expectError(error.NotTrainingSplit, s.checkTraining());
    s.split = .test_locked;
    try T.expectError(error.NotTrainingSplit, s.checkTraining());
    s.split = .train;
    s.null_check = .{ .peak = 0.01, .relative = -20 };
    try T.expectError(error.PremasterMismatch, s.checkTraining());
    try write(tmp.dir, try std.fmt.bufPrint(&buf, manifest, .{"short.wav"}));
    try T.expectError(error.Length, Session.open(T.allocator, T.io, tmp.dir));
    try write(tmp.dir, try std.fmt.bufPrint(&buf, manifest, .{"../r.wav"}));
    try T.expectError(error.FileName, Session.open(T.allocator, T.io, tmp.dir));
    // A print never replaces a file.
    try T.expectError(error.PathAlreadyExists, wav.save(T.allocator, T.io, tmp.dir, "d.wav", s.mix));
}
