//! S3. Fit an isolated harmonic patch from labelled mono renders.
const std = @import("std");
const s = @import("synth_model.zig");
const net = @import("net.zig");
const wav = @import("../audio/wav.zig");
const Team = @import("../ops/gemm.zig").Team;
const A = std.mem.Allocator;
pub const architecture = 0x53594e03;
pub const tail = 24000;
const hop = 480;
const H = s.harmonics;
const O = s.outputs;
const rate = s.sample_rate;
const tau = 2 * std.math.pi;
const Target = [O]f32;

pub fn condition(c: s.Controls) s.Controls {
    var x = c;
    // No expression labels in isolated notes. Keep these inputs neutral.
    x.pressure = 0;
    x.timbre = 0.5;
    x.wheel = 0;
    x.since_on = @min(2.5, x.since_on);
    return x;
}

fn frequency(pitch: f32) f64 {
    return 440 * std.math.pow(f64, 2, (@as(f64, pitch) - 69) / 12);
}

// Four periods, rounded to a whole number of samples. Project onto sine
// and cosine quadratures and measure the energy left after resynthesis.
fn analyze(audio: []const f32, center: usize, hz: f64) Target {
    const n: usize = @intFromFloat(@round(4 * rate / hz));
    const start = @min(center -| n / 2, audio.len - n);
    const window = audio[start..][0..n];
    var re: [H]f64 = @splat(0);
    var im: [H]f64 = @splat(0);
    const size: f64 = @floatFromInt(n);
    var residual: f64 = 0;
    for (0..2) |pass| {
        for (window, 0..) |x, i| {
            const t: f64 = @floatFromInt(i);
            const weight = 1 - @cos(tau * t / size);
            const phase = tau * hz * t / rate;
            const cs = @cos(phase);
            const sn = @sin(phase);
            var a = cs;
            var b = sn;
            var err: f64 = x;
            for (&re, &im) |*r, *q| {
                if (pass == 0) {
                    r.* += 2 * weight * x * a / size;
                    q.* += 2 * weight * x * b / size;
                } else err -= r.* * a + q.* * b;
                const next = a * cs - b * sn;
                b = b * cs + a * sn;
                a = next;
            }
            if (pass == 1) residual += weight * err * err / size;
        }
    }
    var out: Target = undefined;
    var level: f32 = 0;
    for (out[0..H], re, im) |*o, r, q| {
        o.* = @floatCast(@sqrt(r * r + q * q));
        level += o.*;
    }
    // Uniform noise in [-1,1] has RMS 1/sqrt(3).
    const noise: f32 = @floatCast(@sqrt(3 * residual));
    level = @max(level, noise);
    for (out[0..H]) |*o| o.* = @log(o.* / @max(level, 1e-6) + 1e-4);
    out[H] = @log(noise / @max(level, 1e-6) + 1e-4);
    out[H + 1] = @log(level + 1e-4);
    return out;
}

const Note = struct {
    held: bool,
    pitch: f32,
    velocity: f32,
    off: usize,
    file: []const u8,

    fn parse(line: []const u8) !Note {
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        const split = it.next() orelse return error.Manifest;
        const held = std.mem.eql(u8, split, "test");
        if (!held and !std.mem.eql(u8, split, "train")) return error.Manifest;
        const p = try std.fmt.parseFloat(f32, it.next() orelse return error.Manifest);
        const v = try std.fmt.parseFloat(f32, it.next() orelse return error.Manifest);
        const off = try std.fmt.parseInt(usize, it.next() orelse return error.Manifest, 10);
        const path = it.next() orelse return error.Manifest;
        if (it.next() != null or !(p >= 36 and p <= 76 and v >= 0.05 and v <= 1) or off < 4800 or off > 96000 or
            !std.mem.endsWith(u8, path, ".wav") or std.mem.indexOfAny(u8, path, "/\\") != null) return error.Manifest;
        return .{ .held = held, .pitch = p, .velocity = v, .off = off, .file = path };
    }

    fn controls(n: Note, at: usize) s.Controls {
        return .{ .pitch = n.pitch, .velocity = n.velocity, .gate = if (at < n.off) 1 else 0, .since_on = @as(f32, @floatFromInt(at)) / rate, .since_off = @as(f32, @floatFromInt(at -| n.off)) / rate };
    }
};

const Frame = struct { x: s.Controls, y: Target };
const Take = struct { note: Note, first: usize, len: usize, hash: u64 };
pub const Dataset = struct {
    frames: std.ArrayList(Frame) = .empty,
    takes: std.ArrayList(Take) = .empty,
    train: std.ArrayList(usize) = .empty,

    pub fn deinit(d: *Dataset, a: A) void {
        d.frames.deinit(a);
        d.takes.deinit(a);
        d.train.deinit(a);
    }

    pub fn load(a: A, io: std.Io, dir: std.Io.Dir) !Dataset {
        var d = Dataset{};
        errdefer d.deinit(a);
        const bytes = try dir.readFileAlloc(io, "patch.tsv", a, .limited(1 << 20));
        defer a.free(bytes);
        var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
        while (lines.next()) |line| {
            if (line[0] == '#') continue;
            var n = try Note.parse(line);
            var audio = try wav.load(a, io, dir, n.file);
            defer audio.deinit(a);
            if (audio.channels != 1 or audio.rate != rate or audio.data.len < n.off + tail) return error.PatchAudio;
            const samples = audio.data[0 .. n.off + tail];
            var peak: f32 = 0;
            for (samples) |v| peak = @max(peak, @abs(v));
            if (peak < 1e-5 or peak > 1) return error.PatchLevel;
            const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(audio.data));
            for (d.takes.items) |old| {
                if (old.hash == hash or (old.note.held != n.held and old.note.pitch == n.pitch and old.note.velocity == n.velocity)) return error.DuplicateTake;
            }
            n.file = "";
            const first = d.frames.items.len;
            var at: usize = 0;
            while (at < samples.len) : (at += hop) {
                if (!n.held) try d.train.append(a, d.frames.items.len);
                try d.frames.append(a, .{ .x = n.controls(at), .y = analyze(samples, at, frequency(n.pitch)) });
            }
            try d.takes.append(a, .{ .note = n, .first = first, .len = d.frames.items.len - first, .hash = hash });
        }
        if (d.train.items.len == 0 or d.train.items.len == d.frames.items.len) return error.MissingSplit;
        return d;
    }
};

pub fn fit(a: A, w: *net.Weights, d: Dataset, steps: u64, team: ?*Team) !void {
    var stats: [2 * O]f32 = @splat(0);
    var sums: [O]f64 = @splat(0);
    var square: [O]f64 = @splat(0);
    const n: f64 = @floatFromInt(d.train.items.len);
    for (d.train.items) |i| {
        for (d.frames.items[i].y, &sums, &square) |v, *sum, *sq| {
            sum.* += v / n;
            sq.* += @as(f64, v) * v / n;
        }
    }
    for (sums, square, 0..) |m, q, i| {
        stats[i] = @floatCast(m);
        stats[O + i] = @floatCast(@sqrt(@max(0.01, q - m * m)));
    }
    try w.setExtra(&stats);
    const batch = 128;
    var run = try net.Runner.init(a, w, team, s.Shape{ .batch = batch, .training = true }, s.build);
    defer run.deinit();
    var opt = try run.optimizer(w, 0.008, steps);
    defer opt.deinit();
    var prng = std.Random.DefaultPrng.init(354);
    for (0..steps) |_| {
        const x = try run.input(0);
        const y = try run.input(1);
        for (0..batch) |b| {
            const f = d.frames.items[d.train.items[prng.random().uintLessThan(usize, d.train.items.len)]];
            x[b * s.inputs ..][0..s.inputs].* = condition(f.x).encode();
            for (y[b * O ..][0..O], f.y, stats[0..O], stats[O..]) |*o, v, m, dev| o.* = (v - m) / dev;
        }
        _ = try run.step(&opt, batch);
    }
}

// Original isolated test notes. No training access to oscillator parameters.
pub fn fixture(a: A, io: std.Io, dir: std.Io.Dir) !void {
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(a);
    const off = 28800;
    const samples = try a.alloc(f32, off + tail);
    defer a.free(samples);
    for (0..13) |i| {
        const pitch = 40 + 2 * i;
        const hz = frequency(@floatFromInt(pitch));
        for ([_]f32{ 0.25, 0.5, 0.625, 0.75, 1 }) |velocity| {
            if (velocity == 0.625 and i % 4 == 2) continue;
            const held = i % 4 == 2 or velocity == 0.625;
            var name: [64]u8 = undefined;
            const path = try std.fmt.bufPrint(&name, "pluck-{d}-{d:.3}.wav", .{ pitch, velocity });
            @memset(samples, 0);
            for (1..17) |k| {
                const h: f64 = @floatFromInt(k);
                const amp = 0.38 * velocity * @sin(h * 0.71) / h * @exp(-h / (3 + 9 * velocity));
                const decay = @exp(-(1.3 + 0.22 * h + 0.0007 * hz) / rate);
                const damp = @exp(@as(f64, -12.0) / rate);
                const omega = tau * h * hz / rate;
                var gain: f64 = amp;
                for (samples, 0..) |*v, j| {
                    const t: f64 = @floatFromInt(j);
                    v.* += @floatCast(gain * @sin(omega * t));
                    gain *= decay;
                    if (j >= off) gain *= damp;
                }
            }
            var rng = std.Random.DefaultPrng.init(pitch);
            for (samples, 0..) |*v, j| {
                const t: f32 = @floatFromInt(j);
                v.* = (v.* + 0.014 * velocity * (2 * rng.random().float(f32) - 1) * @exp(-t / 650)) * @min(1, t / 96);
            }
            try wav.save(a, io, dir, path, .{ .rate = rate, .channels = 1, .data = samples });
            const row = try std.fmt.allocPrint(a, "{s}\t{d}\t{d:.3}\t{d}\t{s}\n", .{ if (held) "test" else "train", pitch, velocity, off, path });
            defer a.free(row);
            try list.appendSlice(a, row);
        }
    }
    try dir.writeFile(io, .{ .sub_path = "patch.tsv", .data = list.items, .flags = .{ .exclusive = true } });
}

// Compare absolute partial and noise amplitudes after running the full DSP.
// A nearest training note provides a pitch/velocity lookup baseline.
pub const Score = struct { notes: usize = 0, lookup: f64 = 0, controller: f64 = 0, playback: f64 = 0 };
fn distance(x: Target, y: Target) f64 {
    var sum: f64 = 0;
    for (x[0 .. H + 1], y[0 .. H + 1]) |p, q| {
        const diff: f64 = (@exp(p) - 1e-4) * (@exp(x[H + 1]) - 1e-4) - (@exp(q) - 1e-4) * (@exp(y[H + 1]) - 1e-4);
        sum += diff * diff;
    }
    return sum;
}
pub fn score(a: A, d: Dataset, c: *const s.Controller, known_velocity: bool) !Score {
    var result = Score{};
    var total: usize = 0;
    for (d.takes.items) |take| {
        const n = take.note;
        if (!n.held) continue;
        var seen = false;
        for (d.takes.items) |other| {
            if (!other.note.held and other.note.velocity == n.velocity) seen = true;
        }
        if (seen != known_velocity) continue;
        result.notes += 1;
        var nearest: Take = undefined;
        var best: f32 = std.math.inf(f32);
        for (d.takes.items) |other| {
            if (other.note.held) continue;
            const delta = @abs(other.note.pitch - n.pitch) + 12 * @abs(other.note.velocity - n.velocity);
            if (delta < best) {
                best = delta;
                nearest = other;
            }
        }
        const samples = try a.alloc(f32, n.off + tail);
        defer a.free(samples);
        var v = s.Voice{ .controller = c, .sampled_patch = true };
        var queue: []const s.Event = &.{
            .{ .at = 0, .kind = .{ .on = .{ .pitch = n.pitch, .velocity = n.velocity } } },
            .{ .at = n.off, .kind = .off },
        };
        v.render(samples, &queue);
        for (samples) |x| if (!std.math.isFinite(x)) return error.BadRender;
        for (d.frames.items[take.first..][0..take.len], 0..) |f, j| {
            const at = j * hop;
            const ref = if (at < n.off) @min(at, nearest.note.off - 1) else nearest.note.off + (at - n.off);
            result.lookup += distance(f.y, d.frames.items[nearest.first + ref / hop].y);
            result.controller += distance(f.y, c.eval(condition(f.x)));
            result.playback += distance(f.y, analyze(samples, at, frequency(n.pitch)));
            total += H + 1;
        }
    }
    if (total == 0) return result;
    const count: f64 = @floatFromInt(total);
    result.lookup = @sqrt(result.lookup / count);
    result.controller = @sqrt(result.controller / count);
    result.playback = @sqrt(result.playback / count);
    return result;
}

test "quadrature recovers two known partials and separates gain" {
    var x: [4800]f32 = undefined;
    for (&x, 0..) |*v, i| {
        const t = tau * @as(f64, @floatFromInt(i)) / 200;
        v.* = @floatCast(0.3 * @sin(t) + 0.1 * @cos(2 * t));
    }
    const y = analyze(&x, 2400, 240);
    for ([_]f32{ 0.75, 0.25 }, y[0..2]) |wanted, o| try std.testing.expectApproxEqAbs(wanted, @exp(o) - 1e-4, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), @exp(y[H + 1]) - 1e-4, 1e-5);
    try std.testing.expect(@exp(y[H]) < 0.00011);
}

test "patch manifest rejects traversal, invalid split and aliased pitches" {
    for ([_][]const u8{ "train 50 0.5 10000 ../x.wav", "unknown 50 0.5 10000 x.wav", "train 90 0.5 10000 x.wav", "test 40 nan 9600 x.wav" }) |line|
        try std.testing.expectError(error.Manifest, Note.parse(line));
}

test "patch loader excludes held-out frames and rejects duplicate audio across splits" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const x = try t.allocator.alloc(f32, 4800 + tail);
    defer t.allocator.free(x);
    for (x, 0..) |*v, i| v.* = 0.1 * @sin(@as(f32, @floatFromInt(i)) * 0.06);
    const sound = wav.Sound{ .channels = 1, .rate = rate, .data = x };
    try wav.save(t.allocator, t.io, tmp.dir, "a.wav", sound);
    try wav.save(t.allocator, t.io, tmp.dir, "copy.wav", sound);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "patch.tsv", .data = "train 69 1 4800 a.wav\ntest 69 0.5 4800 copy.wav\n" });
    try t.expectError(error.DuplicateTake, Dataset.load(t.allocator, t.io, tmp.dir));
    for (x) |*v| v.* *= 0.5;
    try wav.save(t.allocator, t.io, tmp.dir, "b.wav", sound);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "patch.tsv", .data = "test 69 0.5 4800 b.wav\ntrain 69 1 4800 a.wav\n" });
    var d = try Dataset.load(t.allocator, t.io, tmp.dir);
    defer d.deinit(t.allocator);
    try t.expectEqual(60, d.train.items.len);
    for (d.train.items) |i| try t.expectEqual(@as(f32, 1), d.frames.items[i].x.velocity);
}
