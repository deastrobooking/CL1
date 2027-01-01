//! Offline identification experiment. Uses generated probes and two synthetic
//! part variations. No audio files, measured hardware data or saved weights.
//! See C1.md for the command and limitations.
const std = @import("std");
const Profile = @import("cl1").music.circuit.Profile;
const net = @import("cl1").music.net;
const Filter = @import("ir3109");
const rate = 48000;
const taps = [_]usize{ 7, 15, 23, 31, 47, 63 };
const widths = [_]f64{ 0.20, 0.25 };
const train_count = 9 * 9;
const test_count = 8 * 8;
const hidden = 12;
const steps = 1500;
const Point = [2]f64; // centered, scaled, bounded to [-1, 1] on each axis
const nominal = Point{ 0, 0 };

fn fl(i: usize) f64 {
    return @floatFromInt(i);
}

fn parts(p: Point) Filter.Parts {
    return .{
        .farads = @splat(1 + widths[0] * p[0]),
        .share = @splat(0.0081017 * (1 + widths[1] * p[1])),
    };
}

// Two step responses. The observable version uses just the final output.
// The optional four-stage version also sees internal capacitor voltages.
fn probe(p: Point, comptime stages: usize) [12 * stages]f64 {
    const part = parts(p);
    var result: [12 * stages]f64 = undefined;
    for ([_]f64{ 0.2, 10.0 }, 0..) |drive, k| {
        var f = Filter{};
        var i: usize = 0;
        for (taps, 0..) |at, j| {
            while (i <= at) : (i += 1) {
                _ = f.tick(&part, drive, Filter.tune(1200, rate), Filter.Wire{ .gain = 1.5 });
            }
            inline for (0..stages) |s| result[(k * taps.len + j) * stages + s] = f.y[4 - stages + s] / drive;
        }
    }
    return result;
}

// A conventional solver gets the same twelve output observations as
// the first network. Estimate the two local derivatives by finite differences.
fn fitPhysical(target: [12]f64, start: Point, iterations: usize) Point {
    var p = start;
    const h = 0.0001;
    for (0..iterations) |_| {
        const cur = probe(p, 1);
        const a = probe(.{ p[0] + h, p[1] }, 1);
        const b = probe(.{ p[0], p[1] + h }, 1);
        var aa: f64 = 1e-10;
        var bb: f64 = 1e-10;
        var ab: f64 = 0;
        var ar: f64 = 0;
        var br: f64 = 0;
        for (target, cur, a, b) |t, y, u, v| {
            const da = (u - y) / h;
            const db = (v - y) / h;
            aa += da * da;
            bb += db * db;
            ab += da * db;
            ar += da * (t - y);
            br += db * (t - y);
        }
        const det = aa * bb - ab * ab;
        p[0] = std.math.clamp(p[0] + (bb * ar - ab * br) / det, -1, 1);
        p[1] = std.math.clamp(p[1] + (aa * br - ab * ar) / det, -1, 1);
    }
    return p;
}

const Score = struct {
    mae: Point = .{ 0, 0 },
    signal: f64 = 0,
    error_power: f64 = 0,
    worst: f64 = 0,

    // Validate on a different excitation, resonance and changing cutoff.
    // Every candidate drives a fresh copy of the original circuit solver.
    fn add(self: *Score, truth: Point, guess: Point) !void {
        const ref = parts(truth);
        const est = parts(guess);
        for (0..2) |j| self.mae[j] += widths[j] * @abs(truth[j] - guess[j]) / test_count;
        var a = Filter{};
        var b = Filter{};
        var s: f64 = 0;
        var e: f64 = 0;
        for (0..2048) |i| {
            const x = if (i < 1536) 6 * @sin(0.094 * fl(i)) + 3 * @sin(0.213 * fl(i)) else 0;
            const tuning = Filter.tune(400 + 4000 * fl(i) / 2048, rate);
            const wire = Filter.Wire{ .gain = 2.7 };
            const y = a.tick(&ref, x, tuning, wire);
            const z = b.tick(&est, x, tuning, wire);
            if (!std.math.isFinite(y) or !std.math.isFinite(z)) return error.NonFinite;
            s += y * y;
            e += (z - y) * (z - y);
        }
        self.signal += s;
        self.error_power += e;
        self.worst = @max(self.worst, @sqrt(e / s));
    }

    fn addSaved(self: *Score, truth: Point, profile: Profile) !void {
        try self.add(truth, .{
            @as(f64, @floatFromInt(profile.cap_bp)) / 2000,
            @as(f64, @floatFromInt(profile.divider_bp)) / 2500,
        });
    }

    fn show(self: Score, method: []const u8) void {
        std.debug.print("{s}   cap {d:.4} pp   share {d:.4} pp   error {d:.6}%   worst {d:.6}%\n", .{
            method, 100 * self.mae[0], 100 * self.mae[1], 100 * @sqrt(self.error_power / self.signal), 100 * self.worst,
        });
    }
};

fn training(i: usize) Point {
    return .{ fl(i % 9) / 4 - 1, fl(i / 9) / 4 - 1 };
}
fn held(i: usize) Point {
    return .{ (fl(i % 8) + 0.5) / 4 - 1, (fl(i / 8) + 0.5) / 4 - 1 };
}

// Same held-out observations for every estimator and seed. Perturb only
// the calibration measurements, never the waveform used for scoring.
fn observations(i: usize, comptime stages: usize, noisy: bool) [12 * stages]f64 {
    var x = probe(held(i), stages);
    if (noisy) {
        var rng = std.Random.DefaultPrng.init(1000 + i);
        for (&x) |*v| v.* += (2 * rng.random().float(f64) - 1) * 0.001;
    }
    return x;
}

const Shape = struct { inputs: usize, rows: usize, fit: bool };
fn graph(s: Shape, g: *net.Graph) anyerror!?net.ValueId {
    const x = try g.input(&.{ s.rows, s.inputs });
    const activation = try g.tape.tanh(try g.dense(x, s.inputs, hidden, .{ .he = s.inputs }));
    const out = try g.dense(activation, hidden, 2, .{ .small = hidden });
    try g.output(out);
    if (!s.fit) return null;
    const d = try g.tape.sub(out, try g.input(&.{ s.rows, 2 }));
    return try g.tape.mean(try g.tape.mul(d, d));
}

// The offline experiment can export one held-out synthetic calibration.
// Use ordinary Symbiosis settings so the rack needs no model or file access.
fn savePreset(init: std.process.Init, path: []const u8, profile: Profile) !void {
    const Setting = struct { name: []const u8, value: i32 };
    const settings = [_]Setting{
        .{ .name = "MODE", .value = 0 },                    .{ .name = "CUTOFF", .value = 1200 },       .{ .name = "RESO", .value = 30 },
        .{ .name = "CV AMT", .value = 40 },                 .{ .name = "KEY", .value = 30 },            .{ .name = "DRIVE DB", .value = 0 },
        .{ .name = "CHARACTER", .value = 100 },             .{ .name = "SPREAD", .value = 0 },          .{ .name = "CAP BP", .value = profile.cap_bp },
        .{ .name = "DIV BP", .value = profile.divider_bp }, .{ .name = "SEED", .value = profile.seed },
    };
    const preset = .{ .symbiosis_preset = @as(u8, 1), .device = .{ .id = @as(u8, 0), .kind = "ir3109", .row = @as(u8, 0), .track = @as(u8, 0), .off = false, .settings = settings, .pads = [0]u16{}, .plugin = null, .sample = null, .protein = null, .device = "" } };
    const data = try std.json.Stringify.valueAlloc(init.arena.allocator(), preset, .{});
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = path, .data = data, .flags = .{ .exclusive = true } });
}

fn experiment(init: std.process.Init, comptime stages: usize, seed: u64, export_path: ?[]const u8) !void {
    const a = init.gpa;
    const columns = 12 * stages;
    var mean: [columns]f64 = @splat(0);
    var scale: [columns]f64 = @splat(0);
    var rows: [train_count][columns]f64 = undefined;
    for (&rows, 0..) |*row, i| {
        row.* = probe(training(i), stages);
        for (0..columns) |j| mean[j] += row[j] / train_count;
    }
    for (rows) |row| {
        for (0..columns) |j| scale[j] += (row[j] - mean[j]) * (row[j] - mean[j]) / train_count;
    }
    for (&scale) |*v| v.* = @sqrt(@max(v.*, 1e-12));

    var w = net.Weights.init(a, seed);
    defer w.deinit();
    {
        var run = try net.Runner.init(a, &w, null, Shape{ .inputs = columns, .rows = train_count, .fit = true }, graph);
        defer run.deinit();
        var opt = try run.optimizer(&w, 0.01, steps);
        defer opt.deinit();
        const x = try run.input(0);
        const y = try run.input(1);
        for (rows, 0..) |row, i| {
            for (row, 0..) |v, j| x[i * columns + j] = @floatCast((v - mean[j]) / scale[j]);
            for (training(i), 0..) |v, j| y[i * 2 + j] = @floatCast(v);
        }
        for (0..steps) |_| _ = try run.step(&opt, train_count);
    }
    var run = try net.Runner.init(a, &w, null, Shape{ .inputs = columns, .rows = test_count, .fit = false }, graph);
    defer run.deinit();
    for ([_]bool{ false, true }) |noisy| {
        if (stages != 1 and noisy) continue;
        const x = try run.input(0);
        for (0..test_count) |i| {
            for (observations(i, stages, noisy), 0..) |v, j| x[i * columns + j] = @floatCast((v - mean[j]) / scale[j]);
        }
        const result = try (try run.session.forward()).value(run.outputs[0]);
        var score = Score{};
        var refined = Score{};
        var saved = Score{};
        for (0..test_count) |i| {
            var guess: Point = undefined;
            for (&guess, 0..) |*v, j| {
                const y = result[2 * i + j];
                if (!std.math.isFinite(y)) return error.BadPrediction;
                v.* = std.math.clamp(y, -1, 1);
            }
            try score.add(held(i), guess);
            if (stages == 1) {
                const fit = fitPhysical(observations(i, 1, noisy), guess, 1);
                try refined.add(held(i), fit);
                const profile = try Profile.fromFit(fit, @intCast(seed));
                try saved.addSaved(held(i), profile);
                if (seed == 7 and !noisy and i == 22) if (export_path) |path| try savePreset(init, path, profile);
            }
        }
        std.debug.print("{s}, {d} inputs, {d} params, seed {d}: ", .{ if (noisy) "Noisy" else "Clean", columns, w.count(), seed });
        score.show("CL1");
        if (stages == 1) saved.show("Saved integer profile in reference simulator");
        if (stages == 1) refined.show("Output model + one solver step");
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 2) return error.ExpectedOptionalPresetPath;
    const path: ?[]const u8 = if (args.len == 2) args[1] else null;
    var stock = Score{};
    for (0..test_count) |i| try stock.add(held(i), nominal);
    stock.show("Nominal");
    for ([_]bool{ false, true }) |noisy| {
        std.debug.print("{s} measurements\n", .{if (noisy) "Noisy" else "Clean"});
        var saved = Score{};
        var fitted: [3]Score = @splat(.{});
        for (0..test_count) |i| {
            const truth = held(i);
            const target = observations(i, 1, noisy);
            for (&fitted, 1..) |*f, n| {
                const estimate = fitPhysical(target, nominal, n);
                try f.add(truth, estimate);
                if (n == 3) try saved.addSaved(truth, try Profile.fromFit(estimate, 7));
            }
        }
        for (fitted, [_][]const u8{ "One solver step", "Two solver steps", "Three solver steps" }) |f, name| f.show(name);
        saved.show("Three solver steps saved in integer profile");
    }
    for ([_]u64{ 7, 19, 43 }) |seed| {
        try experiment(init, 1, seed, path);
        try experiment(init, 4, seed, path);
    }
}
