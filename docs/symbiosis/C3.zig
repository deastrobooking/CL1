//! Offline C3 experiment. No session input or device access.
const std = @import("std");
const music = @import("cl1").music;
const net = music.net;
const sat = music.saturation;
const c3 = music.c3;
const Point = [3]f32;
const Pair = c3.Pair;
const Readings = [8]f32;
const rows = 125;
const steps = 1800;
const hidden = 16;
const rate = 48000;
const profile = sat.Profile{ .kind = .transistor, .positive = .{ 646, 366 }, .negative = .{ 319, 199 } };
fn amounts(p: Point) c3.Amounts {
    return c3.Amounts.init(p[0], p[1], p[2]);
}
fn saved(p: Point) Point {
    var out: Point = undefined;
    for (p, &out) |v, *x| x.* = @round(100 * std.math.clamp(v, 0, 1)) / 100;
    return out;
}
fn f(i: usize) f32 {
    return @floatFromInt(i);
}

// Constant preconditioning followed by a rest. Closed forms are independent
// of the audio-rate integrator. Each reading begins with a fresh circuit.
fn step(x: f64, seconds: f64, rest: f64) c3.State {
    return .{
        .charge = @splat(x * (1 - @exp(-seconds / c3.Times.capacitor)) * @exp(-rest / c3.Times.capacitor)),
        .rail = x * x * (1 - @exp(-seconds / c3.Times.attack)) * @exp(-rest / c3.Times.release),
        .heat = x * x * (1 - @exp(-seconds / c3.Times.thermal)) * @exp(-rest / c3.Times.thermal),
    };
}
fn probes(p: Point) Readings {
    var y: Readings = undefined;
    const curve = profile.prepare(1);
    for ([_]c3.State{ step(0.35, 0.03, 0.002), step(-0.40, 0.02, 0.007), step(1, 0.15, 0.05), step(1, 5, 0.7) }, 0..) |state, i| {
        const level: f32 = if (i < 2) 0.18 else 0.92;
        const pair = state.response(curve, amounts(p), .{ level, -level });
        y[2 * i] = pair[0];
        y[2 * i + 1] = pair[1];
    }
    return y;
}
const Task = struct { count: usize, training: bool };
fn graph(task: Task, g: *net.Graph) anyerror!?net.ValueId {
    const x = try g.input(&.{ task.count, 8 });
    const h = try g.tape.tanh(try g.dense(x, 8, hidden, .{ .he = 8 }));
    const y = try g.dense(h, hidden, 3, .{ .small = hidden });
    try g.output(y);
    if (!task.training) return null;
    const e = try g.tape.sub(y, try g.input(&.{ task.count, 3 }));
    return try g.tape.mean(try g.tape.mul(e, e));
}
fn fixture(i: usize) Point {
    return .{ f(i % 5) / 4, f(i / 5 % 5) / 4, f(i / 25) / 4 };
}
fn nearest(x: Readings) Point {
    var distance: f32 = std.math.inf(f32);
    var best: Point = undefined;
    for (0..rows) |i| {
        var d: f32 = 0;
        for (x, probes(fixture(i))) |v, w| d += (v - w) * (v - w);
        if (d < distance) {
            distance = d;
            best = fixture(i);
        }
    }
    return best;
}
// Distinct from the step test. A bipolar conditioning burst with a small
// offset leaves charge, supply droop and heat. Replay one identical probe.
const Probe = struct { state: c3.State, x: Pair };
const length = 1024;
fn repeats() [4][length]Probe {
    const rates = c3.Rates.init(rate);
    var state = c3.State{};
    for (0..2 * rate) |i| {
        const v = 0.82 * @sin(0.037 * f(i)) + 0.15;
        state.advance(rates, @splat(v));
    }
    var all: [4][length]Probe = undefined;
    for ([_]usize{ 0, rate / 20, rate / 2, rate * 3 }, &all) |rest, *block| {
        var s = state;
        for (0..rest) |_| s.advance(rates, @splat(0));
        for (block, 0..) |*probe, i| {
            const v = 0.74 * @sin(0.053 * f(i)) + 0.19 * @sin(0.137 * f(i));
            probe.* = .{ .state = s, .x = @splat(v) };
            s.advance(rates, probe.x);
        }
    }
    return all;
}
// Coordinate Gauss-Newton. Match the same eight readings and round
// every estimated control to the nearest one percent before scoring.
fn refine(observed: Readings, start: Point, iterations: usize) Point {
    var p = start;
    for (&p) |*x| x.* = std.math.clamp(x.*, 0, 1);
    for (0..iterations) |_| for (0..3) |axis| {
        const base = probes(p);
        var next = p;
        const delta: f32 = if (p[axis] > 0.5) -0.001 else 0.001;
        next[axis] += delta;
        var norm: f64 = 1e-10;
        var residual: f64 = 0;
        for (base, probes(next), observed) |v, w, t| {
            const slope: f64 = (w - v) / delta;
            norm += slope * slope;
            residual += slope * (t - v);
        }
        p[axis] = std.math.clamp(p[axis] + @as(f32, @floatCast(residual / norm)), 0, 1);
    };
    return saved(p);
}

fn exportPreset(init: std.process.Init, path: []const u8, p: Point) !void {
    const Setting = struct { name: []const u8, value: i32 };
    const values = [_]Setting{
        .{ .name = "CIRCUIT", .value = 0 },
        .{ .name = "DRIVE DB", .value = 12 },
        .{ .name = "CHARACTER", .value = 100 },
        .{ .name = "POS START", .value = profile.positive[0] },
        .{ .name = "POS KNEE", .value = profile.positive[1] },
        .{ .name = "NEG START", .value = profile.negative[0] },
        .{ .name = "NEG KNEE", .value = profile.negative[1] },
        .{ .name = "OUT DB", .value = -8 },
        .{ .name = "MEMORY", .value = @intFromFloat(@round(100 * p[0])) },
        .{ .name = "SAG", .value = @intFromFloat(@round(100 * p[1])) },
        .{ .name = "HEAT", .value = @intFromFloat(@round(100 * p[2])) },
        .{ .name = "MIX", .value = 100 },
    };
    const preset = .{ .symbiosis_preset = @as(u8, 1), .device = .{ .id = @as(u8, 0), .kind = "c3_dynamics", .row = @as(u8, 0), .track = @as(u8, 0), .off = false, .settings = values, .pads = [0]u16{}, .plugin = null, .sample = null, .protein = null, .device = "" } };
    const bytes = try std.json.Stringify.valueAlloc(init.arena.allocator(), preset, .{});
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = path, .data = bytes, .flags = .{ .exclusive = true } });
}
fn score(sequence: *const [4][length]Probe, truth: Point, estimate: Point, observed: Readings, errors: *[5]f64, energy: *f64) void {
    const curve = profile.prepare(1);
    const options = [5]c3.Amounts{ .{}, amounts(nearest(observed)), amounts(saved(estimate)), amounts(refine(observed, @splat(0.5), 3)), amounts(refine(observed, estimate, 1)) };
    for (sequence) |*block| for (block) |sample| {
        const y: f64 = sample.state.response(curve, amounts(truth), sample.x)[0];
        energy.* += y * y;
        for (options, errors) |a, *sum| {
            const z: f64 = sample.state.response(curve, a, sample.x)[0];
            sum.* += (y - z) * (y - z);
        }
    };
}
fn decode(result: []const f32) !Point {
    var estimate: Point = undefined;
    for (&estimate, result) |*v, y| {
        v.* = (1 + y) / 2;
        if (!std.math.isFinite(v.*)) return error.InvalidFit;
    }
    return estimate;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 2 and args.len != 10) return error.ExpectedPathAndEightReadings;
    var external: Readings = undefined;
    if (args.len == 10) for (args[2..], &external) |word, *v| {
        v.* = try std.fmt.parseFloat(f32, word);
        if (!std.math.isFinite(v.*) or @abs(v.*) > 1) return error.InvalidObservation;
    };
    var preset: ?Point = null;
    const a = init.gpa;
    var w = net.Weights.init(a, 73);
    defer w.deinit();
    var avg: Readings = @splat(0);
    var scale: Readings = @splat(0);
    for (0..rows) |i| for (probes(fixture(i)), 0..) |v, j| {
        avg[j] += v / rows;
    };
    for (0..rows) |i| for (probes(fixture(i)), 0..) |v, j| {
        scale[j] += (v - avg[j]) * (v - avg[j]) / rows;
    };
    for (&scale) |*v| v.* = @sqrt(@max(1e-8, v.*));
    {
        var run = try net.Runner.init(a, &w, null, Task{ .count = rows, .training = true }, graph);
        defer run.deinit();
        var opt = try run.optimizer(&w, 0.01, steps);
        defer opt.deinit();
        const x = try run.input(0);
        const y = try run.input(1);
        for (0..rows) |i| {
            const p = fixture(i);
            for (probes(p), 0..) |v, j| x[8 * i + j] = (v - avg[j]) / scale[j];
            for (p, 0..) |v, j| y[3 * i + j] = 2 * v - 1;
        }
        for (0..steps) |_| _ = try run.step(&opt, rows);
    }
    if (args.len == 10) {
        var single = try net.Runner.init(a, &w, null, Task{ .count = 1, .training = false }, graph);
        defer single.deinit();
        const input = try single.input(0);
        for (external, 0..) |v, j| input[j] = (v - avg[j]) / scale[j];
        const prediction = try (try single.session.forward()).value(single.outputs[0]);
        const fit = refine(external, try decode(prediction), 1);
        for (probes(fit), external) |v, y| if (@abs(v - y) > 0.005) return error.PoorFit;
        return exportPreset(init, args[1], fit);
    }
    var run = try net.Runner.init(a, &w, null, Task{ .count = 64, .training = false }, graph);
    defer run.deinit();
    const sequence = repeats();
    for ([_]bool{ false, true }) |noisy| {
        var rng = std.Random.DefaultPrng.init(331);
        var noise = std.Random.DefaultPrng.init(51);
        var cases: [64]Point = undefined;
        const input = try run.input(0);
        var observations: [64]Readings = undefined;
        for (&cases, 0..) |*p, i| {
            for (p, [_]usize{ i % 4, i / 4 % 4, i / 16 }) |*v, cell| v.* = (f(cell) + 0.1 + 0.8 * rng.random().float(f32)) / 4;
            observations[i] = probes(p.*);
            for (&observations[i], 0..) |*v, j| {
                if (noisy) v.* += 0.0002 * (2 * noise.random().float(f32) - 1);
                input[8 * i + j] = (v.* - avg[j]) / scale[j];
            }
        }
        const result = try (try run.session.forward()).value(run.outputs[0]);
        var errors: [5]f64 = @splat(0);
        var energy: f64 = 0;
        var mae: Point = @splat(0);
        for (cases, 0..) |p, i| {
            const estimate = try decode(result[3 * i ..][0..3]);
            for (saved(estimate), p, &mae) |v, u, *e| e.* += 100 * @abs(v - u) / 64;
            score(&sequence, p, estimate, observations[i], &errors, &energy);
            if (!noisy and i == 62) {
                preset = refine(observations[i], estimate, 1);
                std.debug.print("Readings {any}\n", .{observations[i]});
                std.debug.print("Fixture 62 target {any} saved {any}\n", .{ p, preset.? });
            }
        }
        std.debug.print("{d} parameters noisy={} mean absolute control errors {any} pp\n", .{ w.count(), noisy, mae });
        for (errors, [_][]const u8{ "C2", "nearest", "network", "solver3", "corrected" }) |e, name| std.debug.print("{s} {d:.5}%\n", .{ name, 100 * @sqrt(e / energy) });
        if (!(errors[2] < errors[0] and errors[2] < errors[1] and errors[4] < errors[1])) return error.PoorRecovery;
    }
    if (args.len == 2) try exportPreset(init, args[1], preset.?);
}
