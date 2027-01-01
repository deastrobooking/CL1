//! S2. Frozen S1 plus a causal correction in log-amplitude space.
const std = @import("std");
const net = @import("net.zig");
const s = @import("synth_model.zig");
const Team = @import("../ops/gemm.zig").Team;
const A = std.mem.Allocator;
pub const architecture = 0x53594e02;
const I = s.inputs;
const O = s.outputs;
const H = 16;
const frames = 32;
const base_fields = .{ "w1", "b1", "w2", "b2", "w3", "b3", "stats" };
const fields = .{ "w1", "b1", "w2", "b2", "w3", "b3", "head", "bias" };
pub const extra = 2466 + 2 * O;
pub const count = 3 * I * H + 6 * H * H + 3 * H + H * O + O;

fn build(batch: usize, g: *net.Graph) anyerror!?net.ValueId {
    const t = g.tape;
    var x = try g.input(&.{ batch, frames, I });
    inline for (.{ 1, 2, 4 }) |d| {
        const ci = if (d == 1) I else H;
        x = try t.relu(try g.conv1d(x, 3, ci, H, .{ .padding = .causal, .dilation = d }, .{ .he = 3 * ci }));
    }
    const y = try g.conv1d(x, 1, H, O, .{}, .{ .small = H });
    try g.output(y);
    const diff = try t.sub(y, try g.input(&.{ batch, frames, O }));
    return try t.mean(try t.mul(diff, diff));
}

pub const Model = struct {
    base: s.Controller,
    w1: [3 * I * H]f32,
    b1: [H]f32,
    w2: [3 * H * H]f32,
    b2: [H]f32,
    w3: [3 * H * H]f32,
    b3: [H]f32,
    head: [H * O]f32,
    bias: [O]f32,

    pub fn decode(w: *const net.Weights) !Model {
        if (w.pending.len != count or w.extra.len != extra) return error.Architecture;
        var m: Model = undefined;
        var at: usize = 0;
        inline for (base_fields) |name| {
            const a = &@field(m.base, name);
            @memcpy(a, w.extra[at..][0..a.len]);
            at += a.len;
        }
        at = 0;
        inline for (fields) |name| {
            const a = &@field(m, name);
            @memcpy(a, w.pending[at..][0..a.len]);
            at += a.len;
        }
        return m;
    }
};

// Fixed-size specialization of the graph's oldest-first cross-correlation.
// Value-owned state can move with a voice, including during voice stealing.
fn History(comptime channels: usize, comptime d: usize) type {
    const n = 2 * d + 1;
    return struct {
        ring: [n][channels]f32 = @splat(@splat(0)),
        pos: usize = 0,
        fn step(h: *@This(), x: [channels]f32, w: *const [3 * channels * H]f32, b: [H]f32) [H]f32 {
            h.ring[h.pos] = x;
            h.pos = (h.pos + 1) % n;
            var y = b;
            inline for (0..3) |k| {
                for (h.ring[(h.pos + k * d) % n], 0..) |v, i| {
                    for (&y, w[(k * channels + i) * H ..][0..H]) |*a, p| a.* += v * p;
                }
            }
            for (&y) |*a| a.* = @max(0, a.*);
            return y;
        }
    };
}

pub const State = struct {
    a: History(I, 1) = .{},
    b: History(H, 2) = .{},
    c: History(H, 4) = .{},

    pub fn step(h: *State, m: *const Model, x: [I]f32) [O]f32 {
        const a = h.a.step(x, &m.w1, m.b1);
        const b = h.b.step(a, &m.w2, m.b2);
        const c = h.c.step(b, &m.w3, m.b3);
        var y = m.bias;
        for (c, 0..) |v, i| for (&y, m.head[i * O ..][0..O]) |*o, p| {
            o.* += v * p;
        };
        return y;
    }
};

const Example = struct { controls: s.Controls, target: [O]f32 };
const Kind = enum { attack, legato, expression, release };

// A programmed teacher. Smooth the three expression controls over five
// updates. A held gate before a new note softens its noise burst.
fn sequence(r: std.Random, kind: Kind) [frames]Example {
    var seq: [frames]Example = undefined;
    var c = s.sample(r);
    c.gate = 1;
    c.since_off = 0;
    if (kind == .attack) c.since_on = 0;
    const change = 14 + r.uintLessThan(usize, 8);
    for (&seq, 0..) |*e, i| {
        if (i == change) switch (kind) {
            .legato => {
                c.pitch = 28 + 40 * r.float(f32);
                c.velocity = 0.1 + 0.9 * r.float(f32);
                c.since_on = 0;
            },
            .release => c.gate = 0,
            else => {},
        };
        if (i == change or (i > 0 and r.uintLessThan(u8, 9) == 0)) {
            c.timbre = r.float(f32);
            c.pressure = r.float(f32);
            c.wheel = r.float(f32);
        }
        e.controls = c;
        var smooth = c;
        for (1..5) |lag| {
            const p = seq[i -| lag].controls;
            smooth.timbre += (p.timbre - c.timbre) * 0.2;
            smooth.pressure += (p.pressure - c.pressure) * 0.2;
            smooth.wheel += (p.wheel - c.wheel) * 0.2;
        }
        e.target = s.patch(smooth);
        if (kind == .legato and i >= change and i - change < 10)
            e.target[s.harmonics] -= 0.6 * (1 - @as(f32, @floatFromInt(i - change)) / 10);
        c.since_on += @as(f32, s.control_period) / s.sample_rate;
        if (c.gate == 0) c.since_off += @as(f32, s.control_period) / s.sample_rate;
    }
    return seq;
}

pub fn fit(a: A, w: *net.Weights, base: *const s.Controller, steps: u64, team: ?*Team) !void {
    var frozen: [extra]f32 = undefined;
    var at: usize = 0;
    inline for (base_fields) |name| {
        const v = &@field(base, name);
        @memcpy(frozen[at..][0..v.len], v);
        at += v.len;
    }
    try w.setExtra(&frozen);
    const batch = 8;
    var run = try net.Runner.init(a, w, team, @as(usize, batch), build);
    defer run.deinit();
    var opt = try run.optimizer(w, 0.004, steps);
    defer opt.deinit();
    var rng = std.Random.DefaultPrng.init(781);
    for (0..steps) |_| {
        const x = try run.input(0);
        const y = try run.input(1);
        for (0..batch) |b| {
            for (sequence(rng.random(), @fromBackingInt(@intCast(b % 4))), 0..) |e, i| {
                const j = b * frames + i;
                x[j * I ..][0..I].* = e.controls.encode();
                for (y[j * O ..][0..O], e.target, base.eval(e.controls)) |*o, t, p| o.* = t - p;
            }
        }
        _ = try run.step(&opt, batch);
    }
}

pub const Score = struct { name: []const u8, s1: f64, s2: f64, reset: f64 };
pub fn score(m: *const Model) [5]Score {
    var burst = [_]f64{ 0, 0, 0 };
    var samples: usize = 0;
    var rng = std.Random.DefaultPrng.init(91824);
    var result: [5]Score = undefined;
    for (result[0..4], 0..) |*row, k| {
        const kind: Kind = @fromBackingInt(@intCast(k));
        var sums = [_]f64{ 0, 0, 0 };
        const n = 256;
        for (0..n) |_| {
            var state = State{};
            var left: usize = 0;
            for (sequence(rng.random(), kind)) |e| {
                if (kind == .legato and e.controls.since_on == 0) left = 10;
                var cold = State{};
                const x = e.controls.encode();
                for (e.target, m.base.eval(e.controls), state.step(m, x), cold.step(m, x), 0..) |t, p, d, z, j| {
                    const err: f64 = p - t;
                    const errors = [_]f64{ err, err + d, err + z };
                    for (&sums, errors) |*v, a| v.* += a * a;
                    if (left > 0 and j == s.harmonics) {
                        for (&burst, errors) |*v, a| v.* += a * a;
                        samples += 1;
                        left -= 1;
                    }
                }
            }
        }
        for (&sums) |*v| v.* = @sqrt(v.* / (n * frames * O));
        row.* = .{ .name = @tagName(kind), .s1 = sums[0], .s2 = sums[1], .reset = sums[2] };
    }
    for (&burst) |*v| v.* = @sqrt(v.* / @as(f64, @floatFromInt(samples)));
    result[4] = .{ .name = "legato burst noise only", .s1 = burst[0], .s2 = burst[1], .reset = burst[2] };
    return result;
}

test "S2 fixed rings agree with the training graph across wraps and independent batches" {
    const t = std.testing;
    var w = net.Weights.init(t.allocator, 405);
    defer w.deinit();
    var run = try net.Runner.init(t.allocator, &w, null, @as(usize, 2), build);
    defer run.deinit();
    try t.expectEqual(count, w.count());
    var m: Model = undefined;
    inline for (fields, 0..) |name, i| @memcpy(&@field(m, name), w.tensors.items[i].st.data);
    const x = try run.input(0);
    @memset(try run.input(1), 0);
    var rng = std.Random.DefaultPrng.init(777);
    for (x) |*v| v.* = 2 * rng.random().float(f32) - 1;
    const graph = try (try run.session.forward()).value(run.outputs[0]);
    var states = [_]State{ .{}, .{} };
    for (0..frames) |i| for (&states, 0..) |*state, b| {
        const j = b * frames + i;
        const y = state.step(&m, x[j * I ..][0..I].*);
        for (graph[j * O ..][0..O], y) |a, v| try t.expectApproxEqAbs(a, v, 1e-5);
    };
}
