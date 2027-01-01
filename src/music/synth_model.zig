//! S1 of the plan: a tiny controller (8 -> 32 -> 32 -> 34, tanh, 2,466
//! parameters) that sets 32 harmonics, a noise gain and a level every 16
//! samples, driving a native oscillator bank. Nothing in the render path
//! allocates, locks or blocks.
const std = @import("std");
pub const instrument = @import("synth_instrument.zig");
pub const temporal = @import("synth_temporal.zig");
const net = @import("net.zig");
const gemm = @import("../ops/gemm.zig");

const A = std.mem.Allocator;

pub const architecture = 0x53594e01;
pub const inputs = 8;
pub const harmonics = 32;
/// Harmonic amplitudes, noise gain, level.
pub const outputs = harmonics + 2;
const hidden = 32;
pub const sample_rate = 48_000;
pub const control_period = 16;

/// What a player does to one note.
pub const Controls = struct {
    pitch: f32 = 48,
    velocity: f32 = 0.8,
    gate: f32 = 1,
    /// Seconds.
    since_on: f32 = 0,
    since_off: f32 = 0,
    pressure: f32 = 0,
    timbre: f32 = 0.5,
    wheel: f32 = 0,

    pub fn encode(c: Controls) [inputs]f32 {
        return .{ (c.pitch - 48) / 24, 2 * c.velocity - 1, c.gate, std.math.log1p(20 * c.since_on) / 3 - 0.5, std.math.log1p(20 * c.since_off) / 3, c.pressure, 2 * c.timbre - 1, c.wheel };
    }
};

/// The target, in the log domain the controller is fitted in: a spectral
/// shape with unit sum, the noise gain and the master level.
pub fn patch(c: Controls) [outputs]f32 {
    var a: [harmonics]f32 = undefined;
    const cut = 1.5 + 10 * c.velocity * @exp(-c.since_on / 0.25) + 5 * c.timbre + 2 * c.pressure;
    var sum: f32 = 0;
    for (&a, 1..) |*v, h| {
        const k: f32 = @floatFromInt(h);
        const odd: f32 = if (h % 2 == 0) 1 - 0.8 * c.wheel else 1;
        v.* = odd / k * @exp(-k / cut);
        sum += v.*;
    }
    var out: [outputs]f32 = undefined;
    for (out[0..harmonics], a) |*o, v| o.* = @log(v / sum + 1e-4);
    out[harmonics] = @log(0.15 * c.velocity * @exp(-c.since_on / 0.03) + 1e-4);
    const release = @exp(-c.since_off / 0.08);
    out[harmonics + 1] = @log(0.5 * c.velocity * (0.5 + 0.5 * @exp(-c.since_on / 0.6)) * (1 + 0.3 * c.pressure) * release + 1e-4);
    return out;
}

/// A random point of a performance, times weighted towards the attack.
pub fn sample(r: std.Random) Controls {
    const released = r.uintLessThan(u8, 4) == 0;
    const t = r.float(f32);
    return .{
        .pitch = 28 + 40 * r.float(f32),
        .velocity = 0.1 + 0.9 * r.float(f32),
        .gate = if (released) 0 else 1,
        .since_on = 2 * t * t * t,
        .since_off = if (released) 0.3 * r.float(f32) else 0,
        .pressure = r.float(f32),
        .timbre = r.float(f32),
        .wheel = r.float(f32),
    };
}

pub const Shape = struct { batch: usize, training: bool };

pub fn build(s: Shape, g: *net.Graph) anyerror!?net.ValueId {
    const t = g.tape;
    const x = try g.input(&.{ s.batch, inputs });
    var h = try t.tanh(try g.dense(x, inputs, hidden, .{ .he = inputs }));
    h = try t.tanh(try g.dense(h, hidden, hidden, .{ .he = hidden }));
    const y = try g.dense(h, hidden, outputs, .{ .small = hidden });
    try g.output(y);
    if (!s.training) return null;
    const d = try t.sub(y, try g.input(&.{ s.batch, outputs }));
    return try t.mean(try t.mul(d, d));
}

pub const Train = struct { steps: u64 = 4000, batch: usize = 256, rate: f64 = 1e-2, seed: u64 = 23 };

/// The extra numbers are the mean and deviation of each target.
pub fn fit(gpa: A, weights: *net.Weights, set: Train, team: ?*gemm.Team) !f32 {
    var stats: [2 * outputs]f32 = @splat(0);
    {
        var prng = std.Random.DefaultPrng.init(set.seed);
        var square: [outputs]f64 = @splat(0);
        var mean: [outputs]f64 = @splat(0);
        const n = 4000;
        for (0..n) |_| {
            const y = patch(sample(prng.random()));
            for (&mean, &square, y) |*m, *q, v| {
                m.* += @as(f64, v) / n;
                q.* += @as(f64, v) * v / n;
            }
        }
        for (0..outputs) |i| {
            stats[i] = @floatCast(mean[i]);
            stats[outputs + i] = @floatCast(@max(0.1, @sqrt(@max(0, square[i] - mean[i] * mean[i]))));
        }
    }
    try weights.setExtra(&stats);
    var runner = try net.Runner.init(gpa, weights, team, Shape{ .batch = set.batch, .training = true }, build);
    defer runner.deinit();
    var opt = try runner.optimizer(weights, set.rate, set.steps);
    defer opt.deinit();
    var total: f64 = 0;
    const tail = @max(1, set.steps / 10);
    for (0..set.steps) |step| {
        var prng = std.Random.DefaultPrng.init(set.seed +% (step + 1) *% 0x9e3779b97f4a7c15);
        const x = try runner.input(0);
        const y = try runner.input(1);
        for (0..set.batch) |b| {
            const c = sample(prng.random());
            x[b * inputs ..][0..inputs].* = c.encode();
            for (y[b * outputs ..][0..outputs], patch(c), stats[0..outputs], stats[outputs..]) |*o, v, mean, dev| o.* = (v - mean) / dev;
        }
        const loss = try runner.step(&opt, set.batch);
        if (step + tail >= set.steps) total += loss;
    }
    return @floatCast(total / @as(f64, @floatFromInt(tail)));
}

/// The trained weights copied into fixed arrays, for the audio thread.
pub const Controller = struct {
    w1: [inputs * hidden]f32,
    b1: [hidden]f32,
    w2: [hidden * hidden]f32,
    b2: [hidden]f32,
    w3: [hidden * outputs]f32,
    b3: [outputs]f32,
    stats: [2 * outputs]f32,

    pub fn init(gpa: A, weights: *net.Weights) !Controller {
        // Building the graph once creates, or takes from a file, the tensors.
        var runner = try net.Runner.init(gpa, weights, null, Shape{ .batch = 1, .training = false }, build);
        runner.deinit();
        var c: Controller = undefined;
        if (weights.extra.len != c.stats.len or weights.tensors.items.len != 6) return error.Architecture;
        inline for (.{ "w1", "b1", "w2", "b2", "w3", "b3" }, 0..) |name, i| @memcpy(&@field(c, name), weights.tensors.items[i].st.data);
        @memcpy(&c.stats, weights.extra);
        return c;
    }

    fn layer(comptime in: usize, comptime out: usize, x: [in]f32, w: *const [in * out]f32, b: *const [out]f32) [out]f32 {
        var y = b.*;
        for (x, 0..) |v, i| for (&y, w[i * out ..][0..out]) |*o, k| {
            o.* += v * k;
        };
        return y;
    }

    /// Log-domain outputs, as `patch` gives them. 2,368 multiply-adds.
    pub fn eval(c: *const Controller, controls: Controls) [outputs]f32 {
        var h = layer(inputs, hidden, controls.encode(), &c.w1, &c.b1);
        for (&h) |*v| v.* = std.math.tanh(v.*);
        var h2 = layer(hidden, hidden, h, &c.w2, &c.b2);
        for (&h2) |*v| v.* = std.math.tanh(v.*);
        var y = layer(hidden, outputs, h2, &c.w3, &c.b3);
        for (&y, c.stats[0..outputs], c.stats[outputs..]) |*v, mean, dev| v.* = v.* * dev + mean;
        return y;
    }
};

/// The comparison the plan asks for: interpolated tables from the same patch,
/// over velocity, time, pressure, timbre and wheel.
pub const Table = struct {
    const velocity = [_]f32{ 0.1, 0.4, 0.7, 1 };
    const time = [_]f32{ 0, 0.02, 0.06, 0.15, 0.3, 0.6, 1.2, 2 };
    const control = [_]f32{ 0, 0.5, 1 };
    pub const entries = velocity.len * time.len * control.len * control.len * control.len;

    data: [][outputs]f32,

    pub fn init(gpa: A) !Table {
        const data = try gpa.alloc([outputs]f32, entries);
        var at: usize = 0;
        for (velocity) |v| for (time) |t| for (control) |p| for (control) |m| for (control) |w| {
            data[at] = patch(.{ .velocity = v, .since_on = t, .pressure = p, .timbre = m, .wheel = w });
            at += 1;
        };
        return .{ .data = data };
    }
    pub fn deinit(t: *Table, gpa: A) void {
        gpa.free(t.data);
    }

    fn place(grid: []const f32, v: f32) struct { at: usize, part: f32 } {
        var i: usize = 0;
        while (i + 2 < grid.len and v >= grid[i + 1]) i += 1;
        return .{ .at = i, .part = std.math.clamp((v - grid[i]) / (grid[i + 1] - grid[i]), 0, 1) };
    }

    /// Held notes only; the table has no release axis.
    pub fn eval(t: Table, c: Controls) [outputs]f32 {
        const axes = .{ place(&velocity, c.velocity), place(&time, c.since_on), place(&control, c.pressure), place(&control, c.timbre), place(&control, c.wheel) };
        const sizes = [_]usize{ velocity.len, time.len, control.len, control.len, control.len };
        var out: [outputs]f32 = @splat(0);
        for (0..32) |corner| {
            var weight: f32 = 1;
            var at: usize = 0;
            inline for (0..5) |d| {
                const high = (corner >> d) & 1;
                weight *= if (high == 1) axes[d].part else 1 - axes[d].part;
                at = at * sizes[d] + axes[d].at + high;
            }
            if (weight == 0) continue;
            for (&out, t.data[at]) |*o, v| o.* += weight * v;
        }
        return out;
    }
};

/// RMS error of the log outputs over held notes never used to fit either.
pub fn heldError(c: *const Controller, table: Table) struct { network: f64, table: f64 } {
    var prng = std.Random.DefaultPrng.init(991);
    var a: f64 = 0;
    var b: f64 = 0;
    const n = 2000;
    for (0..n) |_| {
        var controls = sample(prng.random());
        controls.gate = 1;
        controls.since_off = 0;
        const want = patch(controls);
        for (want, c.eval(controls), table.eval(controls)) |w, x, y| {
            a += @as(f64, x - w) * (x - w);
            b += @as(f64, y - w) * (y - w);
        }
    }
    return .{ .network = @sqrt(a / (n * outputs)), .table = @sqrt(b / (n * outputs)) };
}

/// A note event at an absolute sample position.
pub const Event = struct {
    at: u64,
    kind: union(enum) { on: struct { pitch: f32, velocity: f32 }, off, pressure: f32, timbre: f32, wheel: f32 },
};

/// One monophonic voice. The control clock and the oscillator phase run in
/// samples, so how a host cuts its blocks changes nothing.
pub const Voice = struct {
    controller: *const Controller,
    residual: ?*const temporal.Model = null,
    sampled_patch: bool = false,
    history: temporal.State = .{},
    controls: Controls = .{ .gate = 0, .velocity = 0 },
    clock: u64 = 0,
    /// Samples until the next regular control update.
    countdown: u32 = 0,
    on_at: u64 = 0,
    off_at: u64 = 0,
    sounding: bool = false,
    phase: f64 = 0,
    frequency: f32 = 0,
    amplitudes: [harmonics]f32 = @splat(0),
    slopes: [harmonics]f32 = @splat(0),
    noise: f32 = 0,
    noise_slope: f32 = 0,
    level: f32 = 0,
    level_slope: f32 = 0,
    ramp: u32 = 0,
    /// A deterministic attack and release that does not wait for the network.
    envelope: f32 = 0,
    seed: u32 = 0x9e3779b9,

    const attack_step = 1.0 / (0.002 * sample_rate);
    const release_step = 1.0 / (0.08 * sample_rate);

    fn update(v: *Voice) void {
        v.controls.since_on = @as(f32, @floatFromInt(v.clock - v.on_at)) / sample_rate;
        v.controls.since_off = if (v.controls.gate > 0) 0 else @as(f32, @floatFromInt(v.clock - v.off_at)) / sample_rate;
        var y = v.controller.eval(if (v.sampled_patch) instrument.condition(v.controls) else v.controls);
        if (v.sampled_patch) {
            // Stay inside the decoded amplitude range on extrapolated notes.
            for (&y) |*value| value.* = @min(value.*, 0);
        }
        if (v.residual) |model| {
            for (&y, v.history.step(model, v.controls.encode())) |*o, d| o.* += d;
        }
        for (&v.slopes, v.amplitudes, y[0..harmonics], 1..) |*s, now, log, h| {
            // Partials fade out before they reach Nyquist.
            const f = v.frequency * @as(f32, @floatFromInt(h));
            const fade = std.math.clamp((0.5 * sample_rate - f) / (0.05 * sample_rate), 0, 1);
            s.* = (fade * @max(0, @exp(log) - 1e-4) - now) / control_period;
        }
        v.noise_slope = (@max(0, @exp(y[harmonics]) - 1e-4) - v.noise) / control_period;
        v.level_slope = (@max(0, @exp(y[harmonics + 1]) - 1e-4) - v.level) / control_period;
        v.ramp = control_period;
        v.countdown = control_period;
    }

    fn apply(v: *Voice, e: Event) void {
        switch (e.kind) {
            .on => |n| {
                v.controls.pitch = n.pitch;
                v.controls.velocity = n.velocity;
                v.controls.gate = 1;
                v.on_at = v.clock;
                v.sounding = true;
                v.frequency = 440 * std.math.pow(f32, 2, (n.pitch - 69) / 12);
            },
            .off => {
                v.controls.gate = 0;
                v.off_at = v.clock;
            },
            .pressure => |x| v.controls.pressure = x,
            .timbre => |x| v.controls.timbre = x,
            .wheel => |x| v.controls.wheel = x,
        }
        // Coalesce simultaneous events before advancing the history.
        v.countdown = 0;
    }

    fn tick(v: *Voice) f32 {
        if (v.countdown == 0) v.update();
        v.countdown -= 1;
        v.clock += 1;
        if (v.ramp > 0) {
            for (&v.amplitudes, v.slopes) |*a, s| a.* += s;
            v.noise += v.noise_slope;
            v.level += v.level_slope;
            v.ramp -= 1;
        }
        if (v.sampled_patch and v.controls.gate == 0) {
            // S3 learns the release itself. Fade only the final 20 ms.
            const left = instrument.tail -| (v.clock - v.off_at);
            v.envelope = @min(v.envelope, @as(f32, @floatFromInt(left)) / 960);
        } else v.envelope = if (v.controls.gate > 0) @min(1, v.envelope + attack_step) else @max(0, v.envelope - release_step);
        if (v.envelope == 0 and (v.residual != null or v.sampled_patch)) {
            v.* = .{ .controller = v.controller, .sampled_patch = v.sampled_patch, .residual = v.residual, .clock = v.clock, .controls = v.controls };
            return 0;
        }
        v.phase += v.frequency / sample_rate;
        v.phase -= @floor(v.phase);
        // sin(h x) from the two before it: one sine and cosine per sample.
        const x: f32 = @floatCast(2 * std.math.pi * v.phase);
        const twice = 2 * @cos(x);
        var before: f32 = 0;
        var now = @sin(x);
        var sum: f32 = 0;
        for (v.amplitudes) |a| {
            sum += a * now;
            const next = twice * now - before;
            before = now;
            now = next;
        }
        v.seed ^= v.seed << 13;
        v.seed ^= v.seed >> 17;
        v.seed ^= v.seed << 5;
        const hiss = @as(f32, @floatFromInt(@as(i32, @bitCast(v.seed)))) / 2147483648.0;
        return v.envelope * v.level * (sum + v.noise * hiss);
    }

    /// Fills `out` with the next samples. `events` are sorted and consumed as
    /// their sample is reached: a block is split at each one.
    pub fn render(v: *Voice, out: []f32, events: *[]const Event) void {
        for (out) |*o| {
            while (events.len > 0 and events.*[0].at <= v.clock) {
                v.apply(events.*[0]);
                events.* = events.*[1..];
            }
            o.* = if (v.sounding) v.tick() else blk: {
                v.clock += 1;
                break :blk 0;
            };
        }
    }
};

pub const Timing = struct { p999_us: f64, worst_us: f64, budget_us: f64 };

/// Renders 64-sample blocks of `count` held voices and times each. This is a
/// loop on a normal thread: it measures render cost, not callback safety.
pub fn timing(io: std.Io, gpa: A, c: *const Controller, count: usize, blocks: usize) !Timing {
    return timeModel(io, gpa, c, null, count, blocks);
}

pub fn timeModel(io: std.Io, gpa: A, c: *const Controller, model: ?*const temporal.Model, count: usize, blocks: usize) !Timing {
    var voices: [8]Voice = undefined;
    if (count == 0 or count > voices.len or blocks == 0) return error.Size;
    const times = try gpa.alloc(u64, blocks);
    defer gpa.free(times);
    for (voices[0..count], 0..) |*v, i| {
        v.* = .{ .controller = c, .residual = model };
        var on: []const Event = &.{.{ .at = 0, .kind = .{ .on = .{ .pitch = @floatFromInt(36 + 5 * i), .velocity = 0.8 } } }};
        var warm: [64]f32 = undefined;
        v.render(&warm, &on);
    }
    var block: [64]f32 = undefined;
    var none: []const Event = &.{};
    var sink: f32 = 0;
    for (times) |*t| {
        const began = std.Io.Clock.now(.awake, io);
        for (voices[0..count]) |*v| {
            v.render(&block, &none);
            sink += block[63];
        }
        t.* = @intCast(began.durationTo(std.Io.Clock.now(.awake, io)).nanoseconds);
    }
    std.mem.doNotOptimizeAway(sink);
    std.mem.sort(u64, times, {}, std.sort.asc(u64));
    const us = struct {
        fn f(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / 1000;
        }
    }.f;
    return .{ .p999_us = us(times[(blocks - 1) * 999 / 1000]), .worst_us = us(times[blocks - 1]), .budget_us = 0.25 * 64.0 / @as(f64, sample_rate) * 1e6 };
}

const T = std.testing;

test "planned size, native evaluation equals the graph, and it learns" {
    var w = net.Weights.init(T.allocator, 3);
    defer w.deinit();
    _ = try fit(T.allocator, &w, .{ .steps = 150, .batch = 64 }, null);
    try T.expectEqual(@as(usize, 2_466), w.count());
    const c = try Controller.init(T.allocator, &w);
    var runner = try net.Runner.init(T.allocator, &w, null, Shape{ .batch = 1, .training = false }, build);
    defer runner.deinit();
    const controls = Controls{ .pitch = 40, .velocity = 0.6, .since_on = 0.1, .pressure = 0.3 };
    (try runner.input(0))[0..inputs].* = controls.encode();
    const graph = try (try runner.session.forward()).value(runner.outputs[0]);
    for (graph, c.eval(controls), c.stats[0..outputs], c.stats[outputs..]) |g, n, mean, dev| try T.expectApproxEqAbs(g * dev + mean, n, 1e-4);
    var table = try Table.init(T.allocator);
    defer table.deinit(T.allocator);
    const err = heldError(&c, table);
    // Better than predicting the mean, which is about one deviation.
    try T.expect(err.network < 1);
    try T.expect(err.table < 1);
}

test "block size does not change the sound; an off-grid note starts on its sample" {
    var w = net.Weights.init(T.allocator, 3);
    defer w.deinit();
    _ = try fit(T.allocator, &w, .{ .steps = 20, .batch = 32 }, null);
    const c = try Controller.init(T.allocator, &w);
    const events = [_]Event{
        .{ .at = 63, .kind = .{ .on = .{ .pitch = 45, .velocity = 0.9 } } },
        .{ .at = 500, .kind = .{ .wheel = 0.7 } },
        .{ .at = 1001, .kind = .off },
    };
    var whole: [6000]f32 = undefined;
    var pieces: [6000]f32 = undefined;
    var v = Voice{ .controller = &c };
    var queue: []const Event = &events;
    v.render(&whole, &queue);
    for ([_]usize{ 1, 37, 64 }) |size| {
        v = .{ .controller = &c };
        queue = &events;
        var at: usize = 0;
        while (at < pieces.len) : (at += size) v.render(pieces[at..@min(pieces.len, at + size)], &queue);
        try T.expectEqualSlices(f32, &whole, &pieces);
    }
    for (whole[0..63]) |s| try T.expectEqual(@as(f32, 0), s);
    try T.expect(whole[66] != 0);
    // Released, it falls silent.
    try T.expectEqual(@as(f32, 0), whole[5999]);
}
