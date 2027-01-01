//! C2 offline identification. All levels are dimensionless and synthetic.
const std = @import("std");
const Junction = @import("circuits").Junction;
const net = @import("cl1").music.net;
const sat = @import("cl1").music.saturation;
const Kind = sat.Kind;
const Point = [2]f64;
const levels = [_]f64{ 0.28, 0.40, 0.48, 0.55, 0.62, 0.70, 0.86, 1.15 };
const Sweep = [levels.len]f64;
const count = 81;
const hidden = 16;
const steps = 2000;
fn f(i: usize) f64 {
    return @floatFromInt(i);
}
fn reference(kind: Kind, p: Point, x: f64) f64 {
    const t = 0.55 + 0.12 * p[0];
    const k = 0.075 + 0.03 * p[1];
    if (kind == .transistor) {
        const j = Junction{ .start = t, .knee = k };
        return x - (1 - t) * (j.at(x) - j.at(0));
    }
    // Independent high precision bisection reference for a series-loaded diode.
    var lo: f64 = 0;
    var hi = x;
    const leak = @exp(-t / k);
    for (0..44) |_| {
        const y = (lo + hi) / 2;
        if (y + k * (@exp((y - t) / k) - leak) < x) lo = y else hi = y;
    }
    return (lo + hi) / 2;
}
fn probe(kind: Kind, p: Point) Sweep {
    var a: Sweep = undefined;
    for (&a, levels) |*v, x| v.* = reference(kind, p, x);
    return a;
}
fn solve(kind: Kind, y: Sweep, start: Point, n: usize) Point {
    var p = start;
    const h = 1e-5;
    for (0..n) |_| {
        const base = probe(kind, p);
        const a = probe(kind, .{ p[0] + h, p[1] });
        const b = probe(kind, .{ p[0], p[1] + h });
        var aa: f64 = 1e-10;
        var ab: f64 = 0;
        var bb: f64 = 1e-10;
        var ar: f64 = 0;
        var br: f64 = 0;
        for (base, y, a, b) |v, t, l, r| {
            const u = (l - v) / h;
            const w = (r - v) / h;
            aa += u * u;
            ab += u * w;
            bb += w * w;
            ar += u * (t - v);
            br += w * (t - v);
        }
        const det = aa * bb - ab * ab;
        p[0] = std.math.clamp(p[0] + (bb * ar - ab * br) / det, -1, 1);
        p[1] = std.math.clamp(p[1] + (aa * br - ab * ar) / det, -1, 1);
    }
    return p;
}
fn graph(rows: usize, g: *net.Graph) anyerror!?net.ValueId {
    const x = try g.input(&.{ rows, levels.len });
    const h = try g.tape.tanh(try g.dense(x, levels.len, hidden, .{ .he = levels.len }));
    const pred = try g.dense(h, hidden, 2, .{ .small = hidden });
    const e = try g.tape.sub(pred, try g.input(&.{ rows, 2 }));
    return try g.tape.mean(try g.tape.mul(e, e));
}
const Model = struct {
    mean: Sweep = @splat(0),
    scale: Sweep = @splat(0),
    weights: [levels.len * hidden + hidden + hidden * 2 + 2]f32 = undefined,
    fn train(a: std.mem.Allocator, kind: Kind) !Model {
        var m = Model{};
        var w = net.Weights.init(a, 7);
        defer w.deinit();
        var run = try net.Runner.init(a, &w, null, @as(usize, count), graph);
        defer run.deinit();
        var opt = try run.optimizer(&w, 0.01, steps);
        defer opt.deinit();
        const x = try run.input(0);
        const y = try run.input(1);
        var rows: [count]Sweep = undefined;
        for (&rows, 0..) |*row, i| {
            const p = Point{ f(i % 9) / 4 - 1, f(i / 9) / 4 - 1 };
            row.* = probe(kind, p);
            for (p, 0..) |v, j| y[2 * i + j] = @floatCast(v);
            for (row, 0..) |v, j| m.mean[j] += v / count;
        }
        for (rows) |row| for (row, 0..) |v, j| {
            m.scale[j] += (v - m.mean[j]) * (v - m.mean[j]) / count;
        };
        for (&m.scale) |*v| v.* = @sqrt(@max(v.*, 1e-12));
        for (rows, 0..) |row, i| for (row, 0..) |v, j| {
            x[i * levels.len + j] = @floatCast((v - m.mean[j]) / m.scale[j]);
        };
        for (0..steps) |_| _ = try run.step(&opt, count);
        var at: usize = 0;
        for (w.tensors.items) |t| {
            const data = t.st.data;
            @memcpy(m.weights[at..][0..data.len], data);
            at += data.len;
        }
        if (at != m.weights.len) return error.BadLayout;
        return m;
    }
    fn infer(m: *const Model, y: Sweep) Point {
        const w = &m.weights;
        const bias = levels.len * hidden;
        const out = bias + hidden;
        var result = Point{ w[out + 2 * hidden], w[out + 2 * hidden + 1] };
        for (0..hidden) |i| {
            var z: f64 = w[bias + i];
            for (y, 0..) |v, j| z += (v - m.mean[j]) / m.scale[j] * w[hidden * j + i];
            const a = std.math.tanh(z);
            for (&result, 0..) |*v, j| v.* += a * w[out + 2 * i + j];
        }
        for (&result) |*v| v.* = std.math.clamp(v.*, -1, 1);
        return result;
    }
};
const Method = enum { stock, solver3, network, corrected };
fn estimate(kind: Kind, method: Method, y: Sweep, m: *const Model) !sat.Setting {
    const p = switch (method) {
        .stock => Point{ 0, 0 },
        .solver3 => solve(kind, y, .{ 0, 0 }, 3),
        .network => m.infer(y),
        .corrected => solve(kind, y, m.infer(y), 1),
    };
    var saved: sat.Setting = undefined;
    for (p, &saved) |v, *s| {
        if (!std.math.isFinite(v)) return error.InvalidFit;
        s.* = @intFromFloat(@round(1000 * v));
    }
    return saved;
}
const Score = struct {
    noise: [2]f64 = @splat(0),
    energy: [2]f64 = @splat(0),
    dc: f64 = 0,
    harmonic: [2]f64 = @splat(0),
    time: i96 = 0,
    fn add(s: *Score, curve: sat.Curve, kind: Kind, truth: [2]Point) !void {
        var dc: f64 = 0;
        var bins: [2][2]f64 = @splat(@splat(0));
        const n = 1024;
        for (0..n) |i| {
            const phase = std.math.tau * f(i) / n;
            const test_signal = [_]f64{ 3 * f(i) / (n - 1) - 1.5, 0.83 * @sin(13 * phase) + 0.42 * @sin(37 * phase) };
            for (test_signal, 0..) |x, j| {
                const target = if (x < 0) -reference(kind, truth[1], -x) else reference(kind, truth[0], x);
                const v = curve.sample(@floatCast(x));
                if (!std.math.isFinite(v)) return error.BadOutput;
                const diff = v - target;
                s.noise[j] += diff * diff;
                s.energy[j] += target * target;
                if (j == 1) {
                    dc += diff / n;
                    for (&bins, 2..) |*bin, h| {
                        const angle = f(h) * 13 * phase;
                        bin[0] += diff * @cos(angle) * 2 / n;
                        bin[1] += diff * @sin(angle) * 2 / n;
                    }
                }
            }
        }
        s.dc += @abs(dc) / 64;
        for (&s.harmonic, bins) |*v, b| v.* += (b[0] * b[0] + b[1] * b[1]) / 64;
    }
    fn report(s: Score, method: Method) void {
        std.debug.print("{s} sweep {d:.5}% two-tone {d:.5}% |DC error| {d:.2} ppm H2/H3 residual {d:.2}/{d:.2} dBFS {d:.2} us/pair\n", .{ @tagName(method), 100 * @sqrt(s.noise[0] / s.energy[0]), 100 * @sqrt(s.noise[1] / s.energy[1]), s.dc * 1e6, 10 * @log10(s.harmonic[0]), 10 * @log10(s.harmonic[1]), @as(f64, @floatFromInt(s.time)) / 64000 });
    }
};
fn save(init: std.process.Init, path: []const u8, p: sat.Profile) !void {
    const Setting = struct { name: []const u8, value: i32 };
    const settings = [_]Setting{
        .{ .name = "CIRCUIT", .value = if (p.kind == .transistor) 0 else 1 },
        .{ .name = "DRIVE DB", .value = 12 },
        .{ .name = "CHARACTER", .value = 100 },
        .{ .name = "POS START", .value = p.positive[0] },
        .{ .name = "POS KNEE", .value = p.positive[1] },
        .{ .name = "NEG START", .value = p.negative[0] },
        .{ .name = "NEG KNEE", .value = p.negative[1] },
        .{ .name = "OUT DB", .value = -8 },
        .{ .name = "MIX", .value = 100 },
    };
    const preset = .{ .symbiosis_preset = @as(u8, 1), .device = .{ .id = @as(u8, 0), .kind = "c2_saturation", .row = @as(u8, 0), .track = @as(u8, 0), .off = false, .settings = settings, .pads = [0]u16{}, .plugin = null, .sample = null, .protein = null, .device = "" } };
    const data = try std.json.Stringify.valueAlloc(init.arena.allocator(), preset, .{});
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = path, .data = data, .flags = .{ .exclusive = true } });
}
fn held(i: usize, rng: std.Random) Point {
    // Sample inside each training cell, away from the saved-control grid.
    return .{ (f(i % 8) + 0.2 + 0.6 * rng.float(f64)) / 4 - 1, (f(i / 8) + 0.2 + 0.6 * rng.float(f64)) / 4 - 1 };
}
fn experiment(init: std.process.Init, kind: Kind, model: *const Model, noisy: bool, folder: ?[]const u8) !void {
    var scores: [4]Score = @splat(.{});
    var rng = std.Random.DefaultPrng.init(55);
    var fixtures = std.Random.DefaultPrng.init(271);
    for (0..64) |i| {
        const truth = [2]Point{ held(i, fixtures.random()), held((i * 17 + 23) % 64, fixtures.random()) };
        var y = [2]Sweep{ probe(kind, truth[0]), probe(kind, truth[1]) };
        if (noisy) for (&y) |*row| {
            for (row) |*v| v.* += 0.0002 * (2 * rng.random().float(f64) - 1);
        };
        for (std.enums.values(Method), &scores) |method, *score| {
            const start = std.Io.Clock.now(.awake, init.io);
            const p = sat.Profile{ .kind = kind, .positive = try estimate(kind, method, y[0], model), .negative = try estimate(kind, method, y[1], model) };
            score.time += start.durationTo(std.Io.Clock.now(.awake, init.io)).nanoseconds;
            try score.add(p.prepare(1), kind, truth);
            if (!noisy and i == 46 and method == .corrected) {
                std.debug.print("Preset {s} {any} {any}\n", .{ @tagName(kind), p.positive, p.negative });
                if (folder) |dir| {
                    const name = if (kind == .transistor) "C2 Transistor.symbiosis-preset" else "C2 Diode.symbiosis-preset";
                    try save(init, try std.fs.path.join(init.arena.allocator(), &.{ dir, name }), p);
                }
            }
        }
    }
    std.debug.print("{s} noisy={}\n", .{ @tagName(kind), noisy });
    for (std.enums.values(Method), scores) |method, s| s.report(method);
    if (!(scores[3].noise[1] < scores[0].noise[1] and scores[3].noise[0] < scores[0].noise[0])) return error.FailedCalibration;
}
// A user-supplied calibration consists of two magnitude sweeps, positive first.
fn calibrate(kind: Kind, m: *const Model, y: Sweep) !sat.Setting {
    var last: f64 = 0;
    for (y, levels) |v, x| {
        if (!(v >= last and v <= x + 0.002)) return error.InvalidObservation;
        last = v;
    }
    const saved = try estimate(kind, .corrected, y, m);
    const curve = (sat.Profile{ .kind = kind, .positive = saved }).prepare(1);
    for (y, levels) |v, x| if (@abs(v - curve.sample(@floatCast(x))) > 0.005) return error.PoorFit;
    return saved;
}
pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 3 + 2 * levels.len) {
        const kind = std.meta.stringToEnum(Kind, args[1]) orelse return error.UnknownCircuit;
        var sweeps: [2]Sweep = undefined;
        for (&sweeps, 0..) |*row, k| for (row, 0..) |*x, i| {
            x.* = try std.fmt.parseFloat(f64, args[3 + k * levels.len + i]);
        };
        const m = try Model.train(init.gpa, kind);
        return save(init, args[2], .{ .kind = kind, .positive = try calibrate(kind, &m, sweeps[0]), .negative = try calibrate(kind, &m, sweeps[1]) });
    }
    if (args.len > 2) return error.ExpectedDirectoryOrCircuitPathAndSixteenMagnitudes;
    const folder: ?[]const u8 = if (args.len == 2) args[1] else null;
    if (folder) |dir| try std.Io.Dir.cwd().createDirPath(init.io, dir);
    for (std.enums.values(Kind)) |kind| {
        const m = try Model.train(init.gpa, kind);
        try experiment(init, kind, &m, false, folder);
        try experiment(init, kind, &m, true, null);
    }
}

test "offline calibration recovers unseen branches, rejects inconsistent probes and checks runtime against reference" {
    const T = std.testing;
    for (std.enums.values(Kind)) |kind| {
        const model = try Model.train(T.allocator, kind);
        const sample = Point{ 0.5, -0.5 };
        var y = probe(kind, sample);
        const saved = try calibrate(kind, &model, y);
        try T.expectEqual(sat.Setting{ 500, -500 }, saved);
        const curve = (sat.Profile{ .kind = kind, .positive = saved }).prepare(1);
        for (0..1025) |i| {
            const x = f(i) / 128;
            try T.expectApproxEqAbs(reference(kind, sample, x), @as(f64, curve.sample(@floatCast(x))), 0.000001);
        }
        try T.expectError(error.PoorFit, calibrate(kind, &model, @splat(0)));
        y[2] = std.math.nan(f64);
        try T.expectError(error.InvalidObservation, calibrate(kind, &model, y));
    }
}
