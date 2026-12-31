//! Source of docs/Zig_Optimizers_and_Training_State.md (engineering guide 07),
//! kept in-tree as a tested reference implementation. Ported to Zig 0.17.1:
//! only `save` and `load` changed, to the std.Io file API. The unified engine's
//! src/train/optimizer.zig is checked against this file byte for byte.
const std = @import("std");
const T = std.testing;
const finite = std.math.isFinite;
const exact: u64 = 1 << 53;
fn real(n: u64) f64 {
    return @floatFromInt(n);
}

pub const Algorithm = enum(u64) { sgd = 1, adam = 2, adamw = 3 };
pub const Curve = enum(u64) { constant = 1, linear = 2, cosine = 3, staircase = 4 };
pub const Schedule = struct {
    curve: Curve = .constant,
    peak: f64 = 0.001,
    floor: f64 = 0,
    warm: u64 = 0,
    span: u64 = 1000,
    gamma: f64 = 0.5,
    fn check(s: Schedule) !void {
        if (!finite(s.peak) or s.peak <= 0 or !finite(s.floor) or s.floor < 0 or s.floor > s.peak or
            s.span == 0 or s.span > exact or s.warm > exact or !finite(s.gamma) or s.gamma <= 0 or s.gamma > 1)
            return error.BadSchedule;
    }
    // k is the number of updates already committed.
    pub fn rate(s: Schedule, k: u64) f64 {
        if (k < s.warm) return s.peak * (real(k + 1) / real(s.warm));
        const j = k - s.warm;
        if (s.curve == .constant) return s.peak;
        if (s.curve == .staircase) return @max(s.floor, s.peak * std.math.pow(f64, s.gamma, real(j / s.span)));
        if (j >= s.span) return s.floor;
        if (j == 0) return s.peak;
        const f = real(j) / real(s.span);
        const blend = if (s.curve == .linear) 1 - f else 0.5 * (1 + @cos(std.math.pi * f));
        return s.floor + (s.peak - s.floor) * blend;
    }
};
pub const Group = struct {
    key: u64, // stable semantic tensor ID
    end: usize, // exclusive, cumulative
    lr_mul: f64 = 1,
    decay: f64 = 0,
};
pub const Report = struct { step: u64, samples: u64, lr: f64, norm: f64, scale: f64 };

fn correction(beta: f64, t: u64) f64 {
    return if (beta == 0) 1 else -std.math.expm1(real(t) * @log(beta));
}
const Writer = struct {
    b: []u8,
    i: usize = 0,
    fn word(w: *Writer, n: u64) void {
        std.mem.writeInt(u64, w.b[w.i..][0..8], n, .little);
        w.i += 8;
    }
    fn number(w: *Writer, x: f64) void {
        w.word(@bitCast(x));
    }
};
const Reader = struct {
    b: []const u8,
    i: usize,
    fn word(r: *Reader) u64 {
        const n = std.mem.readInt(u64, r.b[r.i..][0..8], .little);
        r.i += 8;
        return n;
    }
    fn number(r: *Reader) f64 {
        return @bitCast(r.word());
    }
};
fn checksum(data: []const u8) u32 {
    return std.hash.Crc32.hash(data);
}

pub fn Optimizer(comptime N: usize, comptime G: usize) type {
    if (N == 0 or G == 0 or G > N) @compileError("invalid optimizer dimensions");
    return struct {
        const Self = @This();
        pub const Config = struct {
            schema: u64,
            algorithm: Algorithm,
            schedule: Schedule,
            groups: [G]Group,
            momentum: f64 = 0,
            beta1: f64 = 0.9,
            beta2: f64 = 0.999,
            eps: f64 = 1e-8,
            clip: f64 = 0, // zero disables clipping
            fn check(c: *const Config) !void {
                try c.schedule.check();
                for ([_]f64{ c.momentum, c.beta1, c.beta2 }) |b| if (!finite(b) or b < 0 or b >= 1) return error.BadConfig;
                if (!finite(c.eps) or c.eps <= 0 or !finite(c.clip) or c.clip < 0 or c.schema == 0) return error.BadConfig;
                var lo: usize = 0;
                for (c.groups, 0..) |g, j| {
                    if (g.key == 0 or g.end <= lo or g.end > N or !finite(g.lr_mul) or g.lr_mul <= 0 or
                        !finite(g.decay) or g.decay < 0 or !finite(c.schedule.peak * g.lr_mul)) return error.BadGroup;
                    for (c.groups[0..j]) |prev| if (prev.key == g.key) return error.BadGroup;
                    lo = g.end;
                }
                if (lo != N) return error.BadGroup;
            }
        };
        cfg: Config,
        theta: [N]f32,
        m: [N]f64 = @splat(0),
        v: [N]f64 = @splat(0),
        sum: [N]f64 = @splat(0),
        steps: u64 = 0,
        pending: u64 = 0,
        cursor: u64 = 0,
        rng: u64,

        pub fn init(cfg: Config, theta: [N]f32, seed: u64) !Self {
            const o = Self{ .cfg = cfg, .theta = theta, .rng = seed };
            try o.validate();
            return o;
        }
        fn validate(o: *const Self) !void {
            try o.cfg.check();
            if (o.pending > exact or o.pending > o.cursor or o.steps > o.cursor - o.pending or
                (o.steps == 0 and o.cursor != o.pending)) return error.BadState;
            for (o.theta, o.m, o.v, o.sum) |x, m, v, a| {
                if (!finite(x) or !finite(m) or !finite(v) or v < 0 or !finite(a) or
                    @abs(a) > real(o.pending) * @as(f64, std.math.floatMax(f32)) * (1 + 1e-6) or
                    (o.steps == 0 and (m != 0 or v != 0)) or (o.cfg.algorithm == .sgd and v != 0))
                    return error.BadState;
            }
        }
        // One slice per group, each containing a mean gradient.
        pub fn add(o: *Self, grads: [G][]const f32, count: u64, next_rng: u64) !void {
            if (count == 0 or count > exact - o.pending) return error.BadCount;
            const cursor = try std.math.add(u64, o.cursor, count);
            var lo: usize = 0;
            for (o.cfg.groups, grads) |g, values| {
                if (values.len != g.end - lo) return error.Shape;
                for (values) |x| if (!finite(x)) return error.NonFinite;
                lo = g.end;
            }
            lo = 0;
            for (o.cfg.groups, grads) |g, values| {
                for (o.sum[lo..g.end], values) |*a, x| a.* += real(count) * @as(f64, x);
                lo = g.end;
            }
            o.pending += count;
            o.cursor = cursor;
            o.rng = next_rng;
        }
        pub fn collect(o: *Self, result: anytype, slots: [G]usize, count: u64, next_rng: u64) !void {
            var grads: [G][]const f32 = undefined;
            for (slots, 0..) |slot, j| {
                for (slots[0..j]) |prev| if (prev == slot) return error.Duplicate;
                grads[j] = try result.grad(slot);
            }
            try o.add(grads, count, next_rng);
        }
        pub fn step(o: *Self) !Report {
            if (o.pending == 0) return error.Empty;
            const t = try std.math.add(u64, o.steps, 1);
            const n = real(o.pending);
            const c = &o.cfg;
            const lr = c.schedule.rate(o.steps);
            var sq: f64 = 0;
            for (o.sum) |a| {
                const d = a / n;
                sq += d * d;
            }
            const norm = @sqrt(sq);
            if (!finite(norm) or !finite(lr)) return error.NonFinite;
            const scale = if (c.clip > 0 and norm > c.clip) c.clip / norm else 1;
            const bc1 = correction(c.beta1, t);
            const bc2 = correction(c.beta2, t);
            // Stage all three arrays. No writes to persistent state until every
            // group passes, including the final f32 representability check.
            var weights: [N]f32 = undefined;
            var first: [N]f64 = undefined;
            var second: [N]f64 = undefined;
            var lo: usize = 0;
            for (c.groups) |g| {
                const eta = lr * g.lr_mul;
                for (lo..g.end) |i| {
                    const x: f64 = o.theta[i];
                    const clipped = (o.sum[i] / n) * scale;
                    const d = if (c.algorithm == .adamw) clipped else clipped + g.decay * x;
                    var direction: f64 = undefined;
                    if (c.algorithm == .sgd) {
                        first[i] = c.momentum * o.m[i] + d;
                        second[i] = 0;
                        direction = first[i];
                    } else {
                        first[i] = c.beta1 * o.m[i] + (1 - c.beta1) * d;
                        second[i] = c.beta2 * o.v[i] + (1 - c.beta2) * d * d;
                        direction = (first[i] / bc1) / (@sqrt(second[i] / bc2) + c.eps);
                        if (c.algorithm == .adamw) direction += g.decay * x;
                    }
                    const y = x - eta * direction;
                    if (!finite(first[i]) or !finite(second[i]) or !finite(direction) or !finite(y) or @abs(y) > std.math.floatMax(f32))
                        return error.NonFinite;
                    weights[i] = @floatCast(y);
                }
                lo = g.end;
            }
            const rep = Report{ .step = t, .samples = o.pending, .lr = lr, .norm = norm, .scale = scale };
            o.theta = weights;
            o.m = first;
            o.v = second;
            o.steps = t;
            o.pending = 0;
            @memset(&o.sum, 0);
            return rep;
        }

        const prefix = (17 + 4 * G) * 8;
        pub const bytes = prefix + 32 + 28 * N + 4;
        fn header(c: *const Config) [prefix]u8 {
            var data: [prefix]u8 = undefined;
            var w = Writer{ .b = &data };
            w.word(0x3154504f47495a); // ZIGOPT1 followed by zero
            w.word(1);
            w.word(N);
            w.word(G);
            w.word(c.schema);
            w.word(@intFromEnum(c.algorithm));
            const s = c.schedule;
            w.word(@intFromEnum(s.curve));
            w.number(s.peak);
            w.number(s.floor);
            w.word(s.warm);
            w.word(s.span);
            w.number(s.gamma);
            for ([_]f64{ c.momentum, c.beta1, c.beta2, c.eps, c.clip }) |x| w.number(x);
            for (c.groups) |g| {
                w.word(g.key);
                w.word(g.end);
                w.number(g.lr_mul);
                w.number(g.decay);
            }
            std.debug.assert(w.i == prefix);
            return data;
        }
        pub fn encode(o: *const Self, out: *[bytes]u8) !void {
            try o.validate();
            out[0..prefix].* = header(&o.cfg);
            var w = Writer{ .b = out, .i = prefix };
            w.word(o.steps);
            w.word(o.pending);
            w.word(o.cursor);
            w.word(o.rng);
            for (o.theta) |x| {
                std.mem.writeInt(u32, out[w.i..][0..4], @bitCast(x), .little);
                w.i += 4;
            }
            for (o.m) |x| w.number(x);
            for (o.v) |x| w.number(x);
            for (o.sum) |x| w.number(x);
            std.debug.assert(w.i == bytes - 4);
            std.mem.writeInt(u32, out[bytes - 4 ..], checksum(out[0 .. bytes - 4]), .little);
        }
        pub fn restore(o: *Self, data: []const u8) !void {
            if (data.len != bytes) return error.Length;
            if (checksum(data[0 .. bytes - 4]) != std.mem.readInt(u32, data[bytes - 4 ..][0..4], .little)) return error.Checksum;
            if (!std.mem.eql(u8, data[0..prefix], &header(&o.cfg))) return error.Incompatible;
            var r = Reader{ .b = data, .i = prefix };
            var tmp = Self{ .cfg = o.cfg, .theta = undefined, .rng = 0 };
            tmp.steps = r.word();
            tmp.pending = r.word();
            tmp.cursor = r.word();
            tmp.rng = r.word();
            for (&tmp.theta) |*x| {
                x.* = @bitCast(std.mem.readInt(u32, data[r.i..][0..4], .little));
                r.i += 4;
            }
            for (&tmp.m) |*x| x.* = r.number();
            for (&tmp.v) |*x| x.* = r.number();
            for (&tmp.sum) |*x| x.* = r.number();
            try tmp.validate();
            o.* = tmp;
        }
        pub fn save(o: *const Self, io: std.Io, dir: std.Io.Dir, path: []const u8) !void {
            var data: [bytes]u8 = undefined;
            try o.encode(&data);
            var af = try dir.createFileAtomic(io, path, .{ .replace = true });
            defer af.deinit(io);
            try af.file.writeStreamingAll(io, &data);
            try af.file.sync(io);
            try af.replace(io);
        }
        pub fn load(o: *Self, io: std.Io, dir: std.Io.Dir, path: []const u8) !void {
            var data: [bytes + 1]u8 = undefined;
            try o.restore(try dir.readFile(io, path, &data));
        }
    };
}

const Pair = Optimizer(2, 2);
fn settings(algo: Algorithm) Pair.Config {
    return .{ .schema = 71, .algorithm = algo, .schedule = .{ .peak = 0.1 }, .groups = .{ .{ .key = 101, .end = 1 }, .{ .key = 102, .end = 2 } } };
}
fn pairAdd(o: *Pair, a: f32, b: f32, n: u64) !void {
    try o.add(.{ &.{a}, &.{b} }, n, o.rng);
}
fn snap(o: *const Pair) ![Pair.bytes]u8 {
    var out: [Pair.bytes]u8 = undefined;
    try o.encode(&out);
    return out;
}
test "weighted microbatches, global norm and momentum" {
    var c = settings(.sgd);
    c.momentum = 0.5;
    c.clip = 2.5;
    c.groups[1].lr_mul = 0.5;
    var o = try Pair.init(c, .{ 1, 2 }, 7);
    try pairAdd(&o, 0, 4, 1);
    try pairAdd(&o, 4, 4, 3);
    const r = try o.step();
    try T.expect(r.norm == 5 and r.scale == 0.5 and r.samples == 4);
    try T.expect(o.m[0] == 1.5 and o.m[1] == 2);
    try T.expectApproxEqAbs(@as(f32, 0.85), o.theta[0], 1e-6);
    try T.expectApproxEqAbs(@as(f32, 1.9), o.theta[1], 1e-6);
    try pairAdd(&o, 0, 0, 1);
    _ = try o.step();
    try T.expect(o.m[0] == 0.75 and o.m[1] == 1);
    try T.expectError(error.Empty, o.step());
}
test "Adam two steps and bias correction" {
    var c = settings(.adam);
    c.beta1 = 0.5;
    c.beta2 = 0.75;
    c.eps = 0.01;
    var o = try Pair.init(c, .{ 1, 0 }, 0);
    try pairAdd(&o, 2, 0, 1);
    _ = try o.step();
    const x1: f32 = @floatCast(1.0 - 0.1 * 2.0 / 2.01);
    try T.expectEqual(x1, o.theta[0]);
    try pairAdd(&o, -1, 0, 1);
    _ = try o.step();
    try T.expect(o.m[0] == 0 and o.v[0] == 1 and o.theta[0] == x1);
    try T.expectApproxEqAbs(@as(f64, 0.4375), correction(0.75, 2), 1e-15);
    try T.expect(o.theta[1] == 0);
}
test "Adam L2 enters moments and AdamW decay bypasses them" {
    for ([_]Algorithm{ .adam, .adamw }) |algo| {
        var c = settings(algo);
        c.groups[0].decay = 0.2;
        var o = try Pair.init(c, .{ 2, 2 }, 0);
        try pairAdd(&o, 0, 0, 1);
        _ = try o.step();
        try T.expect(o.theta[1] == 2);
        if (algo == .adamw) {
            try T.expect(o.m[0] == 0 and o.v[0] == 0);
            try T.expectApproxEqAbs(@as(f32, 1.96), o.theta[0], 1e-6);
        } else {
            try T.expect(o.m[0] > 0 and o.v[0] > 0);
            try T.expectApproxEqAbs(@as(f32, 1.9), o.theta[0], 1e-6);
        }
    }
}
test "curve boundaries" {
    var s = Schedule{ .peak = 1, .floor = 0.125, .warm = 2, .span = 4 };
    try s.check();
    try T.expect(s.rate(0) == 0.5 and s.rate(1) == 1 and s.rate(99) == 1);
    s.curve = .linear;
    try T.expect(s.rate(2) == 1 and s.rate(3) == 0.78125 and s.rate(6) == 0.125);
    s.curve = .cosine;
    try T.expectApproxEqAbs(@as(f64, 0.5625), s.rate(4), 1e-15);
    try T.expect(s.rate(7) == 0.125);
    s.curve = .staircase;
    try T.expect(s.rate(5) == 1 and s.rate(6) == 0.5 and s.rate(999) == 0.125);
}
test "reject invalid inputs and prevent partial writes" {
    var c = settings(.sgd);
    c.schedule.peak = 2;
    var o = try Pair.init(c, .{ 1, 2 }, 9);
    const before = try snap(&o);
    try T.expectError(error.NonFinite, pairAdd(&o, 1, std.math.nan(f32), 1));
    try T.expectError(error.BadCount, pairAdd(&o, 1, 2, 0));
    try T.expectError(error.Shape, o.add(.{ &.{1}, &.{} }, 1, 123));
    try T.expectEqualSlices(u8, &before, &try snap(&o));
    try pairAdd(&o, 1, std.math.floatMax(f32), 1);
    const pending = try snap(&o);
    try T.expectError(error.NonFinite, o.step());
    try T.expectEqualSlices(u8, &pending, &try snap(&o));
    c.groups[1].key = 101;
    try T.expectError(error.BadGroup, Pair.init(c, .{ 1, 2 }, 9));
    c = settings(.adam);
    c.beta2 = 1;
    try T.expectError(error.BadConfig, Pair.init(c, .{ 1, 2 }, 9));
}

test "restore rejects damage and incompatible semantics without mutation" {
    var o = try Pair.init(settings(.adamw), .{ 1, 2 }, 11);
    try pairAdd(&o, 1, 2, 1);
    _ = try o.step();
    const good = try snap(&o);
    var bad = good;
    bad[5] ^= 1;
    try T.expectError(error.Checksum, o.restore(&bad));
    try T.expectError(error.Length, o.restore(good[0 .. good.len - 1]));
    const longer = good ++ [_]u8{0};
    try T.expectError(error.Length, o.restore(&longer));
    var c = settings(.adamw);
    c.groups[0].key = 789;
    const other = try Pair.init(c, .{ 0, 0 }, 0);
    try T.expectError(error.Incompatible, o.restore(&try snap(&other)));
    bad = good;
    const v_start = Pair.prefix + 32 + 2 * 4 + 2 * 8;
    std.mem.writeInt(u64, bad[v_start..][0..8], @bitCast(@as(f64, -1)), .little);
    std.mem.writeInt(u32, bad[Pair.bytes - 4 ..], checksum(bad[0 .. Pair.bytes - 4]), .little);
    try T.expectError(error.BadState, o.restore(&bad));
    try T.expectEqualSlices(u8, &good, &try snap(&o));
}

// Tiny replayable data source. One RNG transition per sample.
fn batch(o: *Pair, count: u64) !void {
    var state = o.rng;
    var dw: f64 = 0;
    var db: f64 = 0;
    for (0..@as(usize, @intCast(count))) |_| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const x = real(state >> 40) / 8388608.0 - 1;
        const e = (@as(f64, o.theta[0]) - 2) * x + (@as(f64, o.theta[1]) - 1);
        dw += 2 * e * x;
        db += 2 * e;
    }
    try o.add(.{ &.{@floatCast(dw / real(count))}, &.{@floatCast(db / real(count))} }, count, state);
}
fn trainFrom(o: *Pair, stop: u64) !void {
    while (o.steps < stop) {
        if (o.pending == 0) try batch(o, 3);
        try batch(o, 5);
        _ = try o.step();
    }
}
test "disk replay inside accumulation and on update boundaries" {
    var dir = T.tmpDir(.{});
    defer dir.cleanup();
    for ([_]Algorithm{ .sgd, .adam, .adamw }) |algo| {
        var c = settings(algo);
        c.momentum = 0.8;
        c.schedule = .{ .curve = .cosine, .peak = 0.05, .floor = 0.002, .warm = 5, .span = 195 };
        c.clip = 1;
        if (algo == .adamw) c.groups[0].decay = 0.01;
        var a = try Pair.init(c, .{ 0, 0 }, 42);
        var b = try Pair.init(c, .{ 9, 9 }, 999);
        try trainFrom(&a, 37);
        try a.save(T.io, dir.dir, "state.bin");
        try b.load(T.io, dir.dir, "state.bin");
        try T.expectEqualSlices(u8, &try snap(&a), &try snap(&b));
        try batch(&a, 3);
        try a.save(T.io, dir.dir, "state.bin");
        try b.load(T.io, dir.dir, "state.bin");
        try T.expect(b.pending == 3 and b.cursor == 299 and b.steps == 37);
        var baseline = try Pair.init(c, .{ 0, 0 }, 42);
        try trainFrom(&baseline, 37);
        for (38..201) |j| {
            try trainFrom(&baseline, j);
            try trainFrom(&b, j);
            try T.expectEqualSlices(u8, &try snap(&baseline), &try snap(&b));
        }
        const ew = @as(f64, b.theta[0]) - 2;
        const eb = @as(f64, b.theta[1]) - 1;
        const loss = ew * ew / 3 + eb * eb;
        std.debug.print("\n{s}: w={d:.8} b={d:.8} loss={e} bytes={d}\n", .{ @tagName(algo), b.theta[0], b.theta[1], loss, Pair.bytes });
        try T.expect(loss < 0.001);
    }
}
test "nonzero second Adam step and tiny beta correction" {
    var c = settings(.adam);
    c.beta1 = 0.5;
    c.beta2 = 0.75;
    c.eps = 0.01;
    var o = try Pair.init(c, .{ 0, 0 }, 0);
    try pairAdd(&o, 2, 0, 1);
    _ = try o.step();
    const x1: f64 = o.theta[0];
    try pairAdd(&o, 1, 0, 1);
    _ = try o.step();
    const want = x1 - 0.1 * (4.0 / 3.0) / (@sqrt(@as(f64, 16.0 / 7.0)) + 0.01);
    try T.expectApproxEqAbs(want, @as(f64, o.theta[0]), 1e-7);
    try T.expect(correction(0, 1) == 1);
    const beta: f64 = 1 - 0x1p-50;
    try T.expectApproxEqRel(1 - beta, correction(beta, 1), 1e-14);
}
