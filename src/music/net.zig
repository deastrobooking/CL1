//! What the music models share: named-by-order weights with a checked file
//! format, a graph builder over the tape, and a runner that lowers a graph
//! once and executes it from then on without allocating.
const std = @import("std");
const Tensor = @import("../core/tensor.zig").Tensor;
const autograd = @import("../autograd/tape.zig");
const spatial = @import("../ops/spatial.zig");
const gemm = @import("../ops/gemm.zig");
const program = @import("../compile/program.zig");
const runtime = @import("../compile/session.zig");
const training = @import("../train/optimizer.zig");
const layers = @import("../nn/layers.zig");

const A = std.mem.Allocator;
pub const ValueId = autograd.ValueId;

const magic = "CL1M";

/// Trainable tensors in the order a graph asks for them, and `extra`, fixed
/// numbers such as feature normalization that belong to the model.
pub const Weights = struct {
    gpa: A,
    prng: std.Random.DefaultPrng,
    tensors: std.ArrayList(Tensor) = .empty,
    decays: std.ArrayList(f64) = .empty,
    extra: []f32 = &.{},
    /// Values read from a file, taken as the tensors are created.
    pending: []f32 = &.{},
    taken: usize = 0,

    pub fn init(gpa: A, seed: u64) Weights {
        return .{ .gpa = gpa, .prng = std.Random.DefaultPrng.init(seed) };
    }
    pub fn deinit(w: *Weights) void {
        for (w.tensors.items) |*t| t.deinit();
        w.tensors.deinit(w.gpa);
        w.decays.deinit(w.gpa);
        w.gpa.free(w.extra);
        w.gpa.free(w.pending);
    }

    pub fn count(w: Weights) usize {
        var n: usize = 0;
        for (w.tensors.items) |t| n += t.st.data.len;
        return n;
    }

    pub fn setExtra(w: *Weights, values: []const f32) !void {
        const copy = try w.gpa.dupe(f32, values);
        w.gpa.free(w.extra);
        w.extra = copy;
    }

    /// `architecture` names the model; a file only loads into its own kind.
    pub fn save(w: *Weights, io: std.Io, dir: std.Io.Dir, path: []const u8, architecture: u32) !void {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(w.gpa);
        const word = struct {
            fn f(list: *std.ArrayList(u8), a: A, v: u32) !void {
                var b: [4]u8 = undefined;
                std.mem.writeInt(u32, &b, v, .little);
                try list.appendSlice(a, &b);
            }
        }.f;
        try out.appendSlice(w.gpa, magic);
        try word(&out, w.gpa, architecture);
        try word(&out, w.gpa, @intCast(w.extra.len));
        try word(&out, w.gpa, @intCast(w.count()));
        for (w.extra) |v| try word(&out, w.gpa, @bitCast(v));
        for (w.tensors.items) |*t| for (t.st.data) |v| try word(&out, w.gpa, @bitCast(v));
        try word(&out, w.gpa, std.hash.Crc32.hash(out.items));
        try dir.writeFile(io, .{ .sub_path = path, .data = out.items });
    }

    /// Before any graph is built.
    pub fn load(w: *Weights, io: std.Io, dir: std.Io.Dir, path: []const u8, architecture: u32) !void {
        if (w.tensors.items.len != 0) return error.AlreadyBuilt;
        const bytes = try dir.readFileAlloc(io, path, w.gpa, .limited(64 << 20));
        defer w.gpa.free(bytes);
        try w.loadBytes(bytes, architecture);
    }

    /// Decode a host-owned checkpoint without retaining the source bytes.
    pub fn loadBytes(w: *Weights, bytes: []const u8, architecture: u32) !void {
        if (w.tensors.items.len != 0) return error.AlreadyBuilt;
        if (bytes.len > 64 << 20 or bytes.len < 20 or bytes.len % 4 != 0 or !std.mem.eql(u8, bytes[0..4], magic)) return error.Format;
        const at = struct {
            fn f(b: []const u8, i: usize) u32 {
                return std.mem.readInt(u32, b[i * 4 ..][0..4], .little);
            }
        }.f;
        const words = bytes.len / 4;
        if (std.hash.Crc32.hash(bytes[0 .. bytes.len - 4]) != at(bytes, words - 1)) return error.Checksum;
        if (at(bytes, 1) != architecture) return error.Architecture;
        const extra: usize = at(bytes, 2);
        const total: usize = at(bytes, 3);
        if (total == 0 or extra > words - 5 or total != words - 5 - extra) return error.Format;
        const e = try w.gpa.alloc(f32, extra);
        errdefer w.gpa.free(e);
        const p = try w.gpa.alloc(f32, total);
        errdefer w.gpa.free(p);
        for (e, 0..) |*v, i| v.* = @bitCast(at(bytes, 4 + i));
        for (p, 0..) |*v, i| v.* = @bitCast(at(bytes, 4 + extra + i));
        for (e) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        for (p) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        w.gpa.free(w.extra);
        w.gpa.free(w.pending);
        w.extra = e;
        w.pending = p;
    }
};

pub const Init = union(enum) {
    /// He normal with this fan-in.
    he: usize,
    constant: f32,
    /// He normal scaled down: a head that starts near zero.
    small: usize,
};

const Input = struct { id: ValueId, tensor: Tensor };

/// One recording. A `build` function creates inputs and parameters through it
/// in a fixed order, and names the outputs to keep.
pub const Graph = struct {
    weights: *Weights,
    tape: *autograd.Tape,
    training: bool,
    next: usize = 0,
    params: std.ArrayList(ValueId) = .empty,
    inputs: std.ArrayList(Input) = .empty,
    outputs: std.ArrayList(ValueId) = .empty,
    /// Cross-entropy nodes, whose labels the caller sets.
    targets: std.ArrayList(ValueId) = .empty,

    pub fn input(g: *Graph, shape: []const usize) !ValueId {
        var t = try Tensor.zeros(g.weights.gpa, shape);
        errdefer t.deinit();
        const id = try g.tape.leaf(t, false);
        try g.inputs.append(g.weights.gpa, .{ .id = id, .tensor = t });
        return id;
    }

    pub fn output(g: *Graph, id: ValueId) !void {
        try g.outputs.append(g.weights.gpa, id);
    }

    pub fn param(g: *Graph, shape: []const usize, how: Init, decay: f64) !ValueId {
        const w = g.weights;
        if (g.next == w.tensors.items.len) {
            var t = try Tensor.zeros(w.gpa, shape);
            errdefer t.deinit();
            if (w.pending.len != 0) {
                const n = t.st.data.len;
                if (w.taken + n > w.pending.len) return error.Architecture;
                @memcpy(try t.writable(), w.pending[w.taken..][0..n]);
                w.taken += n;
            } else switch (how) {
                .he => |fan| try layers.initHe(t, w.prng.random(), fan),
                .small => |fan| {
                    try layers.initHe(t, w.prng.random(), fan);
                    for (try t.writable()) |*v| v.* *= 0.05;
                },
                .constant => |v| try t.fill(v),
            }
            try w.decays.append(w.gpa, decay);
            try w.tensors.append(w.gpa, t);
        }
        const id = try g.tape.leaf(w.tensors.items[g.next], g.training);
        g.next += 1;
        try g.params.append(w.gpa, id);
        return id;
    }

    /// x [rows, in] to [rows, out], with a bias.
    pub fn dense(g: *Graph, x: ValueId, in: usize, out: usize, how: Init) !ValueId {
        const w = try g.param(&.{ in, out }, how, 0);
        const b = try g.param(&.{out}, .{ .constant = 0 }, 0);
        return g.tape.add(try g.tape.matmul(x, w), b);
    }

    /// Time-major within each batch. Flat checkpoint order matches [k,1,ci,co].
    pub fn conv1d(g: *Graph, x: ValueId, taps: usize, ci: usize, co: usize, o: @import("../ops/temporal.zig").Options, how: Init) !ValueId {
        const w = try g.param(&.{ taps, ci, co }, how, 0);
        const b = try g.param(&.{co}, .{ .constant = 0 }, 0);
        return g.tape.add(try g.tape.conv1d(x, w, o), b);
    }

    /// x [n, h, w, ci] through [kh, kw, ci, co] filters, with a bias.
    pub fn conv(g: *Graph, x: ValueId, kh: usize, kw: usize, ci: usize, co: usize, o: spatial.ConvOptions, how: Init) !ValueId {
        const w = try g.param(&.{ kh, kw, ci, co }, how, 0);
        const b = try g.param(&.{co}, .{ .constant = 0 }, 0);
        return g.tape.add(try g.tape.conv2d(x, w, o), b);
    }

    /// A softmax cross-entropy node over logits [rows, classes].
    pub fn crossEntropy(g: *Graph, logits: ValueId, rows: usize) !ValueId {
        const zero = try g.weights.gpa.alloc(u32, rows);
        defer g.weights.gpa.free(zero);
        @memset(zero, 0);
        const id = try g.tape.softmaxCrossEntropy(logits, zero);
        try g.targets.append(g.weights.gpa, id);
        return id;
    }

    /// x times the same number everywhere.
    pub fn scaled(g: *Graph, x: ValueId, value: f32) !ValueId {
        const dims = (try g.tape.value(x)).dims();
        const k = try g.tape.constant(&.{}, &.{value});
        return g.tape.mul(x, if (dims.len == 0) k else try g.tape.broadcast(k, dims));
    }

    /// x plus the same number everywhere.
    pub fn shifted(g: *Graph, x: ValueId, value: f32) !ValueId {
        const dims = (try g.tape.value(x)).dims();
        const k = try g.tape.constant(&.{}, &.{value});
        return g.tape.add(x, if (dims.len == 0) k else try g.tape.broadcast(k, dims));
    }

    fn deinit(g: *Graph) void {
        const gpa = g.weights.gpa;
        g.params.deinit(gpa);
        g.outputs.deinit(gpa);
        g.targets.deinit(gpa);
        for (g.inputs.items) |*i| i.tensor.deinit();
        g.inputs.deinit(gpa);
    }
};

/// A lowered graph with its session. A training runner must be bound before
/// any other over the same weights, and no other may outlive an update.
pub const Runner = struct {
    gpa: A,
    program: *program.Program,
    session: runtime.Session,
    params: []ValueId,
    inputs: []ValueId,
    outputs: []ValueId,
    targets: []ValueId,

    /// `build(context, graph)` returns the loss, or null for inference.
    pub fn init(gpa: A, weights: *Weights, team: ?*gemm.Team, context: anytype, comptime build: fn (@TypeOf(context), *Graph) anyerror!?ValueId) !Runner {
        var tape = autograd.Tape.init(gpa);
        var open = true;
        defer if (open) tape.deinit();
        tape.policy = .fma_allowed;
        tape.team = team;
        // Whether parameters are trainable is decided by the loss, which the
        // build function knows: record them so, and lower without targets
        // for inference.
        var g = Graph{ .weights = weights, .tape = &tape, .training = true };
        defer g.deinit();
        const loss = try build(context, &g);
        const lowered = try gpa.create(program.Program);
        errdefer gpa.destroy(lowered);
        lowered.* = try program.Program.lower(gpa, &tape, .{ .loss = loss, .targets = if (loss != null) g.params.items else &.{}, .outputs = g.outputs.items });
        errdefer lowered.deinit();

        var ports: std.ArrayList(runtime.Port) = .empty;
        defer ports.deinit(gpa);
        for (g.inputs.items) |i| try ports.append(gpa, .{ .id = i.id, .t = i.tensor });
        for (g.params.items, weights.tensors.items[0..g.params.items.len]) |id, t| try ports.append(gpa, .{ .id = id, .t = t });

        const inputs = try gpa.alloc(ValueId, g.inputs.items.len);
        errdefer gpa.free(inputs);
        for (inputs, g.inputs.items) |*id, i| id.* = i.id;
        const params = try gpa.dupe(ValueId, g.params.items);
        errdefer gpa.free(params);
        const outputs = try gpa.dupe(ValueId, g.outputs.items);
        errdefer gpa.free(outputs);
        const targets = try gpa.dupe(ValueId, g.targets.items);
        errdefer gpa.free(targets);
        // The tape pins the weights; a session must be their only holder.
        tape.deinit();
        open = false;
        var session = try runtime.Session.bind(gpa, lowered, ports.items);
        session.team = team;
        return .{ .gpa = gpa, .program = lowered, .session = session, .params = params, .inputs = inputs, .outputs = outputs, .targets = targets };
    }

    pub fn deinit(r: *Runner) void {
        r.session.deinit();
        r.program.deinit();
        r.gpa.destroy(r.program);
        r.gpa.free(r.params);
        r.gpa.free(r.inputs);
        r.gpa.free(r.outputs);
        r.gpa.free(r.targets);
    }

    pub fn input(r: *Runner, i: usize) ![]f32 {
        return r.session.input(r.inputs[i]);
    }

    /// Labels of the i-th cross-entropy node.
    pub fn labels(r: *Runner, i: usize) ![]u32 {
        return r.session.labels(r.targets[i]);
    }

    /// AdamW with clipping at 1 and a short warmup into a cosine decay.
    pub fn optimizer(r: *Runner, weights: *Weights, rate: f64, steps: u64) !training.Optimizer {
        const groups = try r.gpa.alloc(training.Group, r.params.len);
        defer r.gpa.free(groups);
        for (groups, weights.tensors.items[0..r.params.len], weights.decays.items[0..r.params.len], 1..) |*g, t, decay, key| g.* = .{ .key = key, .len = t.st.data.len, .decay = decay };
        const warm = @max(1, steps / 20);
        return training.Optimizer.init(r.gpa, .{
            .schema = 0x434c314d,
            .algorithm = .adamw,
            .clip = 1,
            .schedule = .{ .curve = .cosine, .peak = rate, .floor = rate / 20, .warm = warm, .span = @max(1, steps -| warm) },
            .groups = groups,
        }, 313);
    }

    /// One update; returns the loss before it.
    pub fn step(r: *Runner, opt: *training.Optimizer, samples: u64) !f32 {
        const result = try r.session.run();
        const grads = try r.gpa.alloc([]const f32, r.params.len);
        defer r.gpa.free(grads);
        for (grads, r.params) |*g, id| g.* = try result.grad(id);
        try opt.add(grads, samples, opt.rng);
        _ = try r.session.step(opt, r.params);
        return result.loss;
    }
};

const T = std.testing;

fn line(_: void, g: *Graph) anyerror!?ValueId {
    const x = try g.input(&.{ 8, 1 });
    const want = try g.input(&.{ 8, 1 });
    const y = try g.dense(x, 1, 1, .{ .constant = 0 });
    try g.output(y);
    const d = try g.tape.sub(y, want);
    return try g.tape.mean(try g.tape.mul(d, d));
}

test "a runner fits a line, and weights reload into the same kind only" {
    var w = Weights.init(T.allocator, 1);
    defer w.deinit();
    {
        var r = try Runner.init(T.allocator, &w, null, {}, line);
        defer r.deinit();
        var opt = try r.optimizer(&w, 0.1, 300);
        defer opt.deinit();
        for (0..300) |_| {
            for (try r.input(0), 0..) |*v, i| v.* = @floatFromInt(i);
            for (try r.input(1), 0..) |*v, i| v.* = 2 * @as(f32, @floatFromInt(i)) + 1;
            _ = try r.step(&opt, 8);
        }
    }
    try T.expectApproxEqAbs(@as(f32, 2), w.tensors.items[0].st.data[0], 0.05);
    try T.expectApproxEqAbs(@as(f32, 1), w.tensors.items[1].st.data[0], 0.2);
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    try w.setExtra(&.{ 5, 6 });
    try w.save(T.io, tmp.dir, "m.cl1m", 7);
    var other = Weights.init(T.allocator, 2);
    defer other.deinit();
    try T.expectError(error.Architecture, other.load(T.io, tmp.dir, "m.cl1m", 8));
    try other.load(T.io, tmp.dir, "m.cl1m", 7);
    var r = try Runner.init(T.allocator, &other, null, {}, line);
    defer r.deinit();
    try T.expectEqual(w.tensors.items[0].st.data[0], other.tensors.items[0].st.data[0]);
    try T.expectEqualSlices(f32, &.{ 5, 6 }, other.extra);
}

test "in-memory checkpoint rejects empty parameters, corrupt data and nonfinite weights" {
    var w = Weights.init(T.allocator, 1);
    defer w.deinit();
    var bytes: [24]u8 = @splat(0);
    @memcpy(bytes[0..4], magic);
    std.mem.writeInt(u32, bytes[4..8], 7, .little);
    std.mem.writeInt(u32, bytes[16..20], std.hash.Crc32.hash(bytes[0..16]), .little);
    try T.expectError(error.Format, w.loadBytes(bytes[0..20], 7));
    std.mem.writeInt(u32, bytes[12..16], 1, .little);
    std.mem.writeInt(u32, bytes[16..20], @bitCast(std.math.nan(f32)), .little);
    std.mem.writeInt(u32, bytes[20..24], std.hash.Crc32.hash(bytes[0..20]), .little);
    try T.expectError(error.NonFinite, w.loadBytes(&bytes, 7));
    bytes[16] ^= 1;
    try T.expectError(error.Checksum, w.loadBytes(&bytes, 7));
    try T.expectEqual(@as(usize, 0), w.pending.len);
}
