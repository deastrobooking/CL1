//! Full training state (engineering guide 07): parameter groups, learning-rate
//! schedules, sgd with momentum, Adam and AdamW, global norm clipping,
//! weighted micro-batch accumulation and binary checkpoints.
//!
//! The optimizer owns moments, sums and counters but not the parameters: the
//! caller passes one mutable slice per group. With a prepared program use
//! `Session.step`, `Session.save` and `Session.load`, which also version the
//! parameters. `init` does all the allocating. The checkpoint bytes are the
//! guide's ZIGOPT1 format, and src/guides/g07_optim.zig is the oracle for
//! both the arithmetic and the bytes (see tests.zig).
const std = @import("std");
const A = std.mem.Allocator;
const finite = std.math.isFinite;

/// Largest count that f64 holds exactly.
const exact: u64 = 1 << 53;

fn real(n: u64) f64 {
    return @floatFromInt(n);
}

pub const Algorithm = enum(u64) { sgd = 1, adam = 2, adamw = 3 };
pub const Curve = enum(u64) { constant = 1, linear = 2, cosine = 3, staircase = 4 };

/// Linear warmup to `peak`, then the curve.
pub const Schedule = struct {
    curve: Curve = .constant,
    peak: f64 = 0.001,
    floor: f64 = 0,
    warm: u64 = 0,
    span: u64 = 1000,
    gamma: f64 = 0.5,

    fn check(s: Schedule) error{BadSchedule}!void {
        if (!finite(s.peak) or s.peak <= 0 or !finite(s.floor) or s.floor < 0 or s.floor > s.peak or
            s.span == 0 or s.span > exact or s.warm > exact or !finite(s.gamma) or s.gamma <= 0 or s.gamma > 1)
            return error.BadSchedule;
    }

    /// The rate for the update after `k` committed ones.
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
    /// Stable semantic tensor ID, stored in checkpoints.
    key: u64,
    len: usize,
    lr_mul: f64 = 1,
    decay: f64 = 0,
};

pub const Config = struct {
    /// Names the model: a checkpoint only loads under the same value.
    schema: u64,
    algorithm: Algorithm,
    schedule: Schedule,
    groups: []const Group,
    momentum: f64 = 0,
    beta1: f64 = 0.9,
    beta2: f64 = 0.999,
    eps: f64 = 1e-8,
    /// Global gradient norm limit; zero disables it.
    clip: f64 = 0,

    /// Returns the total parameter count.
    fn check(c: Config) error{ BadSchedule, BadConfig, BadGroup }!usize {
        try c.schedule.check();
        for ([_]f64{ c.momentum, c.beta1, c.beta2 }) |b| if (!finite(b) or b < 0 or b >= 1) return error.BadConfig;
        if (!finite(c.eps) or c.eps <= 0 or !finite(c.clip) or c.clip < 0 or c.schema == 0) return error.BadConfig;
        if (c.groups.len == 0) return error.BadGroup;
        var total: usize = 0;
        for (c.groups, 0..) |g, j| {
            if (g.key == 0 or g.len == 0 or !finite(g.lr_mul) or g.lr_mul <= 0 or
                !finite(g.decay) or g.decay < 0 or !finite(c.schedule.peak * g.lr_mul)) return error.BadGroup;
            for (c.groups[0..j]) |prev| if (prev.key == g.key) return error.BadGroup;
            total = std.math.add(usize, total, g.len) catch return error.BadGroup;
        }
        return total;
    }
};

pub const Report = struct { step: u64, samples: u64, lr: f64, norm: f64, scale: f64 };

fn correction(beta: f64, t: u64) f64 {
    return if (beta == 0) 1 else -std.math.expm1(real(t) * @log(beta));
}

const magic: u64 = 0x3154504f47495a; // "ZIGOPT1" and a zero byte
const fixed_words = 17;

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
    fn single(w: *Writer, x: f32) void {
        std.mem.writeInt(u32, w.b[w.i..][0..4], @bitCast(x), .little);
        w.i += 4;
    }
};

const Reader = struct {
    b: []const u8,
    i: usize = 0,

    fn word(r: *Reader) u64 {
        const n = std.mem.readInt(u64, r.b[r.i..][0..8], .little);
        r.i += 8;
        return n;
    }
    fn number(r: *Reader) f64 {
        return @bitCast(r.word());
    }
    fn single(r: *Reader) f32 {
        const n = std.mem.readInt(u32, r.b[r.i..][0..4], .little);
        r.i += 4;
        return @bitCast(n);
    }
};

fn header(c: Config, n: usize, out: []u8) void {
    var w = Writer{ .b = out };
    w.word(magic);
    w.word(1);
    w.word(n);
    w.word(c.groups.len);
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
    var end: usize = 0;
    for (c.groups) |g| {
        end += g.len;
        w.word(g.key);
        w.word(end);
        w.number(g.lr_mul);
        w.number(g.decay);
    }
    std.debug.assert(w.i == out.len);
}

pub const Optimizer = struct {
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    m: []f64,
    v: []f64,
    /// Gradient sum weighted by sample count.
    sum: []f64,
    steps: u64 = 0,
    /// Samples accumulated and not yet stepped on.
    pending: u64 = 0,
    /// Samples ever accumulated.
    cursor: u64 = 0,
    /// Carried for the data source, so a checkpoint can replay it.
    rng: u64,
    next_theta: []f32,
    next_m: []f64,
    next_v: []f64,
    /// The fixed first bytes of every checkpoint of this configuration.
    head: []u8,
    /// One byte longer than a checkpoint, to notice a longer file.
    io_buf: []u8,

    pub fn init(gpa: A, cfg: Config, seed: u64) !Optimizer {
        const n = try cfg.check();
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var own = cfg;
        own.groups = try a.dupe(Group, cfg.groups);
        const m = try a.alloc(f64, n);
        const v = try a.alloc(f64, n);
        const sum = try a.alloc(f64, n);
        @memset(m, 0);
        @memset(v, 0);
        @memset(sum, 0);
        const next_theta = try a.alloc(f32, n);
        const next_m = try a.alloc(f64, n);
        const next_v = try a.alloc(f64, n);
        const head = try a.alloc(u8, (fixed_words + 4 * cfg.groups.len) * 8);
        header(own, n, head);
        const len = head.len + 32 + try std.math.mul(usize, n, 28) + 4;
        const io_buf = try a.alloc(u8, len + 1);
        return .{ .arena = arena, .cfg = own, .m = m, .v = v, .sum = sum, .rng = seed, .next_theta = next_theta, .next_m = next_m, .next_v = next_v, .head = head, .io_buf = io_buf };
    }

    pub fn deinit(o: *Optimizer) void {
        o.arena.deinit();
        o.* = undefined;
    }

    /// Total parameter count.
    pub fn count(o: *const Optimizer) usize {
        return o.m.len;
    }

    /// Exact size of a checkpoint.
    pub fn encodedLen(o: *const Optimizer) usize {
        return o.io_buf.len - 1;
    }

    fn shapes(o: *const Optimizer, slices: anytype) error{Shape}!void {
        if (slices.len != o.cfg.groups.len) return error.Shape;
        for (o.cfg.groups, slices) |g, s| if (s.len != g.len) return error.Shape;
    }

    /// Adds one micro-batch: `grads[i]` is the mean gradient of group i over
    /// `samples` samples. All or nothing.
    pub fn add(o: *Optimizer, grads: []const []const f32, samples: u64, next_rng: u64) !void {
        if (samples == 0 or samples > exact - o.pending) return error.BadCount;
        const cursor = try std.math.add(u64, o.cursor, samples);
        try o.shapes(grads);
        for (grads) |values| {
            for (values) |x| if (!finite(x)) return error.NonFinite;
        }
        var i: usize = 0;
        for (grads) |values| {
            for (values) |x| {
                o.sum[i] += real(samples) * @as(f64, x);
                i += 1;
            }
        }
        o.pending += samples;
        o.cursor = cursor;
        o.rng = next_rng;
    }

    /// One update from the accumulated mean gradient. Every new weight and
    /// moment is computed and checked first: on an error nothing changes.
    pub fn step(o: *Optimizer, params: []const []f32) !Report {
        try o.shapes(params);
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
        var i: usize = 0;
        for (c.groups, params) |g, theta| {
            const eta = lr * g.lr_mul;
            for (theta) |weight| {
                const x: f64 = weight;
                const clipped = (o.sum[i] / n) * scale;
                const d = if (c.algorithm == .adamw) clipped else clipped + g.decay * x;
                var direction: f64 = undefined;
                if (c.algorithm == .sgd) {
                    o.next_m[i] = c.momentum * o.m[i] + d;
                    o.next_v[i] = 0;
                    direction = o.next_m[i];
                } else {
                    o.next_m[i] = c.beta1 * o.m[i] + (1 - c.beta1) * d;
                    o.next_v[i] = c.beta2 * o.v[i] + (1 - c.beta2) * d * d;
                    direction = (o.next_m[i] / bc1) / (@sqrt(o.next_v[i] / bc2) + c.eps);
                    if (c.algorithm == .adamw) direction += g.decay * x;
                }
                const y = x - eta * direction;
                if (!finite(o.next_m[i]) or !finite(o.next_v[i]) or !finite(direction) or !finite(y) or @abs(y) > std.math.floatMax(f32))
                    return error.NonFinite;
                o.next_theta[i] = @floatCast(y);
                i += 1;
            }
        }
        const report = Report{ .step = t, .samples = o.pending, .lr = lr, .norm = norm, .scale = scale };
        i = 0;
        for (params) |theta| {
            @memcpy(theta, o.next_theta[i..][0..theta.len]);
            i += theta.len;
        }
        @memcpy(o.m, o.next_m);
        @memcpy(o.v, o.next_v);
        @memset(o.sum, 0);
        o.steps = t;
        o.pending = 0;
        return report;
    }

    const Counters = struct {
        steps: u64,
        pending: u64,
        cursor: u64,

        fn check(c: Counters) error{BadState}!void {
            if (c.pending > exact or c.pending > c.cursor or c.steps > c.cursor - c.pending or
                (c.steps == 0 and c.cursor != c.pending)) return error.BadState;
        }

        /// The invariants one parameter's state must satisfy.
        fn element(c: Counters, algorithm: Algorithm, x: f32, m: f64, v: f64, a: f64) error{BadState}!void {
            if (!finite(x) or !finite(m) or !finite(v) or v < 0 or !finite(a) or
                @abs(a) > real(c.pending) * @as(f64, std.math.floatMax(f32)) * (1 + 1e-6) or
                (c.steps == 0 and (m != 0 or v != 0)) or (algorithm == .sgd and v != 0))
                return error.BadState;
        }
    };

    /// Writes the checkpoint of this state and `params` into `out`, which
    /// must be `encodedLen()` long.
    pub fn encode(o: *const Optimizer, params: []const []const f32, out: []u8) !void {
        try o.shapes(params);
        if (out.len != o.encodedLen()) return error.Length;
        const c = Counters{ .steps = o.steps, .pending = o.pending, .cursor = o.cursor };
        try c.check();
        var i: usize = 0;
        for (params) |theta| {
            for (theta) |x| {
                try c.element(o.cfg.algorithm, x, o.m[i], o.v[i], o.sum[i]);
                i += 1;
            }
        }
        @memcpy(out[0..o.head.len], o.head);
        var w = Writer{ .b = out, .i = o.head.len };
        w.word(o.steps);
        w.word(o.pending);
        w.word(o.cursor);
        w.word(o.rng);
        for (params) |theta| {
            for (theta) |x| w.single(x);
        }
        for ([_][]const f64{ o.m, o.v, o.sum }) |array| {
            for (array) |x| w.number(x);
        }
        std.debug.assert(w.i == out.len - 4);
        std.mem.writeInt(u32, out[w.i..][0..4], std.hash.Crc32.hash(out[0..w.i]), .little);
    }

    /// Replaces the state and `params` from a checkpoint. The whole image is
    /// checked first: on an error nothing changes.
    pub fn restore(o: *Optimizer, data: []const u8, params: []const []f32) !void {
        try o.shapes(params);
        if (data.len != o.encodedLen()) return error.Length;
        const body = data[0 .. data.len - 4];
        if (std.hash.Crc32.hash(body) != std.mem.readInt(u32, data[body.len..][0..4], .little)) return error.Checksum;
        if (!std.mem.eql(u8, data[0..o.head.len], o.head)) return error.Incompatible;
        var r = Reader{ .b = data, .i = o.head.len };
        const c = Counters{ .steps = r.word(), .pending = r.word(), .cursor = r.word() };
        const rng = r.word();
        try c.check();
        const n = o.count();
        const theta_at = r.i;
        const m_at = theta_at + 4 * n;
        var th = Reader{ .b = data, .i = theta_at };
        var m = Reader{ .b = data, .i = m_at };
        var v = Reader{ .b = data, .i = m_at + 8 * n };
        var a = Reader{ .b = data, .i = m_at + 16 * n };
        for (0..n) |_| try c.element(o.cfg.algorithm, th.single(), m.number(), v.number(), a.number());

        r.i = theta_at;
        for (params) |theta| {
            for (theta) |*x| x.* = r.single();
        }
        for ([_][]f64{ o.m, o.v, o.sum }) |array| {
            for (array) |*x| x.* = r.number();
        }
        o.steps = c.steps;
        o.pending = c.pending;
        o.cursor = c.cursor;
        o.rng = rng;
    }

    /// Atomically replaces `path`: the old file survives a failed write.
    pub fn save(o: *Optimizer, io: std.Io, dir: std.Io.Dir, path: []const u8, params: []const []const f32) !void {
        const data = o.io_buf[0..o.encodedLen()];
        try o.encode(params, data);
        var file = try dir.createFileAtomic(io, path, .{ .replace = true });
        defer file.deinit(io);
        try file.file.writeStreamingAll(io, data);
        try file.file.sync(io);
        try file.replace(io);
    }

    pub fn load(o: *Optimizer, io: std.Io, dir: std.Io.Dir, path: []const u8, params: []const []f32) !void {
        try o.restore(try dir.readFile(io, path, o.io_buf), params);
    }
};

test "tiny beta correction does not cancel" {
    const beta: f64 = 1 - 0x1p-50;
    try std.testing.expect(correction(0, 1) == 1);
    try std.testing.expectApproxEqRel(1 - beta, correction(beta, 1), 1e-14);
}

test {
    _ = @import("tests.zig");
}
