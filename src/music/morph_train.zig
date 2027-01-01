//! External S4 teacher. Evaluate periodic functions, then project each
//! complete cycle onto signed sine coefficients, without a window.
const std = @import("std");
const m = @import("morph.zig");
const net = @import("net.zig");
const Team = @import("../ops/gemm.zig").Team;
const A = std.mem.Allocator;
const size = 1024;
const FFT = @import("../audio/stft.zig").Stft(size, size / 2);
const pi = std.math.pi;
const H = m.H;
const W = m.W;

// Four phase-registered single-cycle keyframes: hollow, reed, formant, glass.
fn wave(phase: f64, color: f64) f64 {
    const t = 3 * color;
    const i: usize = @intFromFloat(@min(2, @floor(t)));
    const x = t - @as(f64, @floatFromInt(i));
    const u = x * x * (3 - 2 * x);
    const keys = [_]f64{
        @sin(phase) - 0.28 * @sin(3 * phase) + 0.09 * @sin(5 * phase),
        0.72 * @sin(phase) + 0.52 * @sin(2 * phase) + 0.3 * @sin(4 * phase) + 0.15 * @sin(6 * phase),
        0.56 * @sin(phase) + 0.35 * @sin(4 * phase) - 0.61 * @sin(5 * phase) + 0.4 * @sin(6 * phase),
        0.65 * @sin(phase) + 0.56 * @sin(7 * phase) - 0.45 * @sin(11 * phase) + 0.22 * @sin(15 * phase),
    };
    return keys[i] + u * (keys[i + 1] - keys[i]);
}

// A saw-to-square oscillator with a moving resonant low-pass magnitude
// and a memoryless saturator. The teacher retains odd phase symmetry.
fn analog(phase: f64, partials: *const [H]f64, drive: f64) f64 {
    var y: f64 = 0;
    var prev: f64 = 0;
    var now = @sin(phase);
    const twice = 2 * @cos(phase);
    for (partials) |v| {
        y += v * now;
        const next = twice * now - prev;
        prev = now;
        now = next;
    }
    return std.math.tanh(y * drive);
}

pub fn teacher(plan: *const FFT, c: f64) m.Bank {
    const cut = 2.5 + 22 * c * c;
    var partials: [H]f64 = undefined;
    for (&partials, 1..) |*v, i| {
        const k: f64 = @floatFromInt(i);
        const r = k / cut;
        const pole = 1 - r * r;
        const response = 1 / @sqrt(pole * pole + 0.32 * r * r);
        v.* = response * (if (i % 2 == 0) 1 - c else 1 + c) / k;
    }
    var work: [m.N]FFT.Work = undefined;
    for (0..size) |i| {
        const p = 2 * pi * @as(f64, @floatFromInt(i)) / size;
        const mod = @sin(2 * p);
        const a = analog(p, &partials, 0.75 + 0.9 * c);
        const t = wave(p, c);
        const f = @sin(p + (0.25 + 4 * c) * mod);
        const at = std.math.tanh(1.1 * a + 1.35 * t + 0.6 * @sin(3 * p) * t * t);
        const af = analog(p + (0.12 + 0.65 * c) * mod, &partials, 1.25);
        const tf = wave(p + (0.08 + 0.36 * c) * mod, c);
        const all = std.math.tanh(0.8 * af + 0.8 * tf + 0.7 * f + 1.3 * a * t * f);
        for ([_]f64{ a, t, f, at, af, tf, all }, &work) |y, *row| row[i] = .{ .r = @floatCast(y), .i = 0 };
    }
    var bank: m.Bank = undefined;
    for (&work, 0..) |*row, j| {
        plan.fft(row, false);
        const dest = bank[j * H ..][0..H];
        var power: f32 = 0;
        for (dest, row[1 .. H + 1]) |*o, v| {
            o.* = -2 * v.i / size;
            power += o.* * o.*;
        }
        for (dest) |*v| v.* /= @sqrt(power);
    }
    return bank;
}

fn build(batch: usize, g: *net.Graph) anyerror!?net.ValueId {
    const t = g.tape;
    const x = try g.input(&.{ batch, m.I });
    const h = try t.tanh(try g.dense(x, m.I, W, .{ .he = m.I }));
    const h2 = try t.tanh(try g.dense(h, W, W, .{ .he = W }));
    const y = try g.dense(h2, W, m.O, .{ .small = W });
    try g.output(y);
    const d = try t.sub(y, try g.input(&.{ batch, m.O }));
    return try t.mean(try t.mul(d, d));
}

const intervals = 512;
pub fn fit(a: A, w: *net.Weights, steps: u64, team: ?*Team) !void {
    const plan = FFT.init();
    const targets = try a.alloc(m.Bank, intervals + 1);
    defer a.free(targets);
    for (targets, 0..) |*y, i| y.* = teacher(&plan, @as(f64, @floatFromInt(i)) / intervals);
    const batch = 64;
    var run = try net.Runner.init(a, w, team, @as(usize, batch), build);
    defer run.deinit();
    var opt = try run.optimizer(w, 0.003, steps);
    defer opt.deinit();
    var r = std.Random.DefaultPrng.init(4404);
    for (0..steps) |_| {
        const x = try run.input(0);
        const y = try run.input(1);
        for (0..batch) |b| {
            const i = r.random().uintLessThan(usize, targets.len);
            x[b * m.I ..][0..m.I].* = m.features(@as(f32, @floatFromInt(i)) / intervals);
            y[b * m.O ..][0..m.O].* = targets[i];
        }
        _ = try run.step(&opt, batch);
    }
}

const Metric = struct {
    error_power: f64 = 0,
    reference: f64 = 0,
    fn add(s: *Metric, actual: m.Spectrum, ref: m.Spectrum) void {
        for (actual, ref) |x, y| {
            const d: f64 = x - y;
            s.error_power += d * d;
            s.reference += @as(f64, y) * y;
        }
    }
    fn db(s: Metric) f64 {
        return 10 * @log10(s.reference / @max(s.error_power, 1e-20));
    }
};
pub const Scores = struct { snr: [9]f64, worst_step: f32 };
pub fn score(model: *const m.Model) Scores {
    var metrics: [9]Metric = @splat(.{});
    const plan = FFT.init();
    var rng = std.Random.DefaultPrng.init(4994);
    const r = rng.random();
    for (0..intervals) |i| {
        const color = (@as(f32, @floatFromInt(i)) + 0.5) / intervals;
        const ref = teacher(&plan, color);
        const actual = model.eval(color);
        for (0..m.N) |j| metrics[j].add(actual[j * H ..][0..H].*, ref[j * H ..][0..H].*);
        for (0..8) |_| {
            var p = m.Patch{ .analog = r.float(f32), .table = r.float(f32), .fm = r.float(f32), .color = color };
            const target = m.mix(&ref, p);
            metrics[7].add(m.mix(&actual, p), target);
            p.interaction = 0;
            metrics[8].add(m.mix(&ref, p), target);
        }
    }
    var result = Scores{ .snr = undefined, .worst_step = 0 };
    for (&result.snr, metrics) |*o, s| o.* = s.db();
    // Largest L2 coefficient change along a continuous 4096-step sweep.
    var last = model.eval(0);
    for (1..4097) |i| {
        const y = model.eval(@as(f32, @floatFromInt(i)) / 4096);
        for (0..m.N) |j| {
            var q: f32 = 0;
            for (y[j * H ..][0..H], last[j * H ..][0..H]) |v, u| q += (v - u) * (v - u);
            result.worst_step = @max(result.worst_step, @sqrt(q));
        }
        last = y;
    }
    return result;
}

test "S4 inference matches graph output for the same six tensors" {
    const t = std.testing;
    var w = net.Weights.init(t.allocator, 1);
    defer w.deinit();
    var run = try net.Runner.init(t.allocator, &w, null, @as(usize, 1), build);
    defer run.deinit();
    var model: m.Model = undefined;
    var at: usize = 0;
    for (w.tensors.items) |v| {
        @memcpy(model.data[at..][0..v.st.data.len], v.st.data);
        at += v.st.data.len;
    }
    try t.expectEqual(m.count, at);
    (try run.input(0))[0..m.I].* = m.features(0.612);
    @memset(try run.input(1), 0);
    const y = try (try run.session.forward()).value(run.outputs[0]);
    for (y, model.eval(0.612)) |x, z| try t.expectApproxEqAbs(x, z, 2e-5);
}
