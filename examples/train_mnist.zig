//! The applications of engineering guides 08 and 09 on the engine: a 784-64-10
//! tanh network, or with --cnn a convolutional one (5x5 convolution to 8
//! channels, max pooling, ReLU, a linear classifier). Both use AdamW with warmup and cosine decay, a shuffled 55000/5000 split,
//! the best validation checkpoint kept, and the test set opened only after it.
//!
//!   zig build mnist -- [data directory] [--cnn] [--strict | --fma]
//!
//! The directory (default data/mnist) holds the four unpacked IDX files. The
//! seeds, split and schedule are the guides'. Each model defaults to the
//! numeric policy its guide was measured with: strict for the dense network,
//! fma_allowed for the convolutional one.
const std = @import("std");
const cl1 = @import("cl1");

const A = std.mem.Allocator;
const Images = cl1.data.idx.Images;
const Tensor = cl1.Tensor;
const ValueId = cl1.ValueId;

const hidden = 64;
const channels = 8;
const max_classes = 10;

pub const Kind = enum {
    dense,
    conv,

    fn checkpoint(k: Kind) []const u8 {
        return if (k == .dense) "mnist-best.bin" else "cnn-best.bin";
    }
    fn schema(k: Kind) u64 {
        return if (k == .dense) 784641008 else 28582108;
    }
};

pub const Settings = struct {
    model: Kind = .dense,
    batch: usize = 128,
    fit: usize = 55000,
    dev: usize = 5000,
    epochs: usize = 8,
    warm: u64 = 100,
    peak: f64 = 0.003,
    floor: f64 = 0.0002,
    policy: cl1.schema.NumericPolicy = .strict,
    log: bool = true,
};

const Stats = struct {
    total: f64 = 0,
    n: usize = 0,
    correct: usize = 0,
    cm: [max_classes][max_classes]usize = @splat(@splat(0)),

    /// Adds the first `labels.len` rows of `logits`; later rows are padding.
    /// Ties go to the smallest class. In f64 with the row maximum removed.
    fn count(s: *Stats, logits: []const f32, classes: usize, labels: []const u32) !void {
        for (labels, 0..) |label, i| {
            const row = logits[i * classes ..][0..classes];
            var best: usize = 0;
            for (row, 0..) |v, j| {
                if (!std.math.isFinite(v)) return error.NonFinite;
                if (v > row[best]) best = j;
            }
            const peak: f64 = row[best];
            var den: f64 = 0;
            for (row) |v| den += @exp(@as(f64, v) - peak);
            s.total += (peak - @as(f64, row[label])) + @log(den);
            s.cm[label][best] += 1;
            s.correct += @intFromBool(label == best);
        }
        s.n += labels.len;
    }

    pub fn mean(s: *const Stats) f64 {
        return s.total / @as(f64, @floatFromInt(s.n));
    }

    pub fn accuracy(s: *const Stats) f64 {
        return @as(f64, @floatFromInt(s.correct)) / @as(f64, @floatFromInt(s.n));
    }

    fn print(s: *const Stats, name: []const u8) void {
        std.debug.print("{s} CE={d:.6} acc={d:.3}% {d}/{d}  ", .{ name, s.mean(), 100 * s.accuracy(), s.correct, s.n });
    }
};

/// The prepared model. Weights live in the tensors the session holds.
const Model = struct {
    program: cl1.Program,
    session: cl1.Session,
    weights: [4]Tensor,
    x: Tensor,
    x_id: ValueId,
    /// w1, b1, w2, b2: the order of the optimizer groups.
    params: [4]ValueId,
    logits: ValueId,
    loss: ValueId,
    classes: usize,

    fn init(m: *Model, gpa: A, kind: Kind, image: cl1.data.idx.Shape, batch: usize, policy: cl1.schema.NumericPolicy) !void {
        const width = image.rows * image.cols;
        const classes = image.classes;
        // The classifier's inputs: hidden units, or pooled feature cells.
        const features = if (kind == .dense) hidden else (image.rows / 2) * (image.cols / 2) * channels;
        m.classes = classes;
        const image_dims: []const usize = if (kind == .dense) &.{ batch, width } else &.{ batch, image.rows, image.cols, 1 };
        m.x = try Tensor.zeros(gpa, image_dims);
        errdefer m.x.deinit();
        const first: []const usize = if (kind == .dense) &.{ width, hidden } else &.{ 5, 5, 1, channels };
        const bias: []const usize = if (kind == .dense) &.{hidden} else &.{channels};
        const shapes = [4][]const usize{ first, bias, &.{ features, classes }, &.{classes} };
        var made: usize = 0;
        errdefer for (m.weights[0..made]) |*w| w.deinit();
        for (shapes, &m.weights) |shape, *w| {
            w.* = try Tensor.zeros(gpa, shape);
            made += 1;
        }
        // Xavier uniform weights, zero biases.
        var prng = std.Random.DefaultPrng.init(313);
        // A filter's fan is its area times the channels on either side.
        xavier(m.weights[0].st.data, if (kind == .dense) width + hidden else 25 * (1 + channels), prng.random());
        xavier(m.weights[2].st.data, features + classes, prng.random());
        {
            var tape = cl1.Tape.init(gpa);
            defer tape.deinit();
            tape.policy = policy;
            m.x_id = try tape.leaf(m.x, false);
            for (&m.params, m.weights) |*id, w| id.* = try tape.leaf(w, true);
            const h = switch (kind) {
                .dense => try tape.tanh(try tape.add(try tape.matmul(m.x_id, m.params[0]), m.params[1])),
                .conv => conv: {
                    const u = try tape.add(try tape.conv2d(m.x_id, m.params[0], .{ .padding = 2 }), m.params[1]);
                    // ReLU after the maximum gives the same values and
                    // gradients as before it, on a quarter of the elements.
                    const pooled = try tape.relu(try tape.pool2d(u, .{ .size = 2, .stride = 2 }));
                    break :conv try tape.reshape(pooled, &.{ batch, features });
                },
            };
            m.logits = try tape.add(try tape.matmul(h, m.params[2]), m.params[3]);
            const placeholder = try gpa.alloc(u32, batch);
            defer gpa.free(placeholder);
            @memset(placeholder, 0);
            m.loss = try tape.softmaxCrossEntropy(m.logits, placeholder);
            m.program = try cl1.Program.lower(gpa, &tape, .{ .loss = m.loss, .targets = &m.params, .outputs = &.{m.logits} });
        }
        errdefer m.program.deinit();
        var ports: [5]cl1.compile.session.Port = undefined;
        ports[0] = .{ .id = m.x_id, .t = m.x };
        for (ports[1..], m.params, m.weights) |*port, id, w| port.* = .{ .id = id, .t = w };
        m.session = try cl1.Session.bind(gpa, &m.program, &ports);
    }

    fn deinit(m: *Model) void {
        m.session.deinit();
        m.program.deinit();
        for (&m.weights) |*w| w.deinit();
        m.x.deinit();
    }

    /// One pass over `ids` in order. With an optimizer it trains, one update
    /// per batch; without one it only measures.
    fn pass(m: *Model, data: Images, ids: []const usize, opt: ?*cl1.Optimizer) !Stats {
        var stats = Stats{};
        const batch = m.x.dims()[0];
        var start: usize = 0;
        while (start < ids.len) : (start += batch) {
            const rows = ids[start..@min(start + batch, ids.len)];
            const s = &m.session;
            const labels = try s.labels(m.loss);
            try data.gather(rows, try s.input(m.x_id), labels);
            const r = if (opt != null) try s.run() else try s.forward();
            try stats.count(try r.value(m.logits), m.classes, labels[0..rows.len]);
            if (opt) |o| {
                var grads: [4][]const f32 = undefined;
                for (&grads, m.params) |*g, id| g.* = try r.grad(id);
                try o.add(&grads, rows.len, o.rng);
                _ = try s.step(o, &m.params);
            }
        }
        return stats;
    }
};

fn xavier(dst: []f32, fan: usize, random: std.Random) void {
    const bound: f32 = @sqrt(6.0 / @as(f32, @floatFromInt(fan)));
    for (dst) |*x| x.* = (2 * random.float(f32) - 1) * bound;
}

fn identity(ids: []usize) void {
    for (ids, 0..) |*id, i| id.* = i;
}

pub const Outcome = struct { chosen: usize, validation: Stats, held: Stats };

/// Trains on `fit` samples of `train`, keeps the checkpoint with the lowest
/// validation loss in `dir`, restores it, and only then calls `openTest`.
pub fn fit(gpa: A, io: std.Io, dir: std.Io.Dir, train: Images, test_split: anytype, set: Settings) !Outcome {
    if (train.labels.len != set.fit + set.dev) return error.RecordCount;
    if (train.shape.classes > max_classes) return error.Label;
    const steps = try std.math.divCeil(usize, set.fit, set.batch);

    const ids = try gpa.alloc(usize, set.fit + set.dev);
    defer gpa.free(ids);
    identity(ids);
    var split = std.Random.DefaultPrng.init(2026);
    split.random().shuffle(usize, ids);
    const order = try gpa.alloc(usize, set.fit);
    defer gpa.free(order);

    var model: Model = undefined;
    try model.init(gpa, set.model, train.shape, set.batch, set.policy);
    defer model.deinit();

    const c = train.shape.classes;
    const w = &model.weights;
    var opt = try cl1.Optimizer.init(gpa, .{
        .schema = set.model.schema(),
        .algorithm = .adamw,
        .clip = 5,
        .schedule = .{ .curve = .cosine, .peak = set.peak, .floor = set.floor, .warm = set.warm, .span = set.epochs * steps -| (set.warm + 1) },
        .groups = &.{
            .{ .key = 101, .len = w[0].st.data.len, .decay = 0.01 },
            .{ .key = 102, .len = w[1].st.data.len },
            .{ .key = 201, .len = w[2].st.data.len, .decay = 0.01 },
            .{ .key = 202, .len = c },
        },
    }, 777);
    defer opt.deinit();
    if (set.log) std.debug.print("params={d} instructions={d} workspace={d} floats, checkpoint={d} bytes\n", .{ opt.count(), model.program.code.len, model.program.workspace_len, opt.encodedLen() });

    var best = std.math.inf(f64);
    var chosen: usize = 0;
    for (0..set.epochs) |epoch| {
        @memcpy(order, ids[0..set.fit]);
        var sampler = std.Random.DefaultPrng.init(opt.rng + epoch);
        sampler.random().shuffle(usize, order);
        const trained = try model.pass(train, order, &opt);
        const validated = try model.pass(train, ids[set.fit..], null);
        if (set.log) {
            std.debug.print("epoch {d}  ", .{epoch + 1});
            trained.print("fit");
            validated.print("val");
            std.debug.print("\n", .{});
        }
        if (validated.mean() < best) {
            try model.session.save(&opt, &model.params, io, dir, set.model.checkpoint());
            best = validated.mean();
            chosen = epoch + 1;
        }
    }

    try model.session.load(&opt, &model.params, io, dir, set.model.checkpoint());
    const validation = try model.pass(train, ids[set.fit..], null);
    if (validation.mean() != best or opt.steps != chosen * steps or opt.cursor != chosen * set.fit) return error.Restore;

    const held = try test_split.open();
    const test_ids = try gpa.alloc(usize, held.labels.len);
    defer gpa.free(test_ids);
    identity(test_ids);
    return .{ .chosen = chosen, .validation = validation, .held = try model.pass(held, test_ids, null) };
}

const mnist_shape = cl1.data.idx.Shape{ .count = 60000, .rows = 28, .cols = 28, .classes = 10 };

/// Reads the test files on demand, so nothing sees them before selection.
const TestFiles = struct {
    gpa: A,
    io: std.Io,
    dir: std.Io.Dir,
    files: ?cl1.data.idx.Files = null,

    pub fn open(t: *TestFiles) !Images {
        var want = mnist_shape;
        want.count = 10000;
        t.files = try cl1.data.idx.Files.open(t.gpa, t.io, t.dir, "t10k", want);
        return t.files.?.data;
    }
};

pub fn main(init: std.process.Init) !void {
    var path: []const u8 = "data/mnist";
    var set = Settings{};
    var policy: ?cl1.schema.NumericPolicy = null;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--cnn")) {
            set.model = .conv;
        } else if (std.mem.eql(u8, arg, "--fma")) {
            policy = .fma_allowed;
        } else if (std.mem.eql(u8, arg, "--strict")) {
            policy = .strict;
        } else if (std.mem.startsWith(u8, arg, "--")) {
            std.debug.print("unknown option {s}\n", .{arg});
            return error.BadArgument;
        } else path = arg;
    }
    set.policy = policy orelse if (set.model == .conv) .fma_allowed else .strict;
    var dir = std.Io.Dir.cwd().openDir(init.io, path, .{}) catch |err| {
        std.debug.print("cannot open the data directory {s}: {t}\n", .{ path, err });
        return err;
    };
    defer dir.close(init.io);
    var train = try cl1.data.idx.Files.open(init.gpa, init.io, dir, "train", mnist_shape);
    defer train.close(init.gpa);
    var held = TestFiles{ .gpa = init.gpa, .io = init.io, .dir = dir };
    defer if (held.files) |*f| f.close(init.gpa);

    const out = try fit(init.gpa, init.io, dir, train.data, &held, set);
    std.debug.print("selected={d}  ", .{out.chosen});
    out.held.print("test");
    std.debug.print("\n", .{});
    for (out.held.cm) |row| std.debug.print("{any}\n", .{row});
}

const T = std.testing;

// Each class lights its own row of a 4x4 image, over small noise.
const Synthetic = struct {
    pixels: [480 * 16]u8,
    labels: [480]u8,

    fn fill(s: *Synthetic, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (&s.labels, 0..) |*y, i| {
            y.* = r.uintLessThan(u8, 4);
            for (s.pixels[i * 16 ..][0..16], 0..) |*p, j| p.* = r.uintLessThan(u8, 60) + @as(u8, if (j / 4 == y.*) 180 else 0);
        }
    }
    fn images(s: *const Synthetic) Images {
        return .{ .shape = .{ .count = 480, .rows = 4, .cols = 4, .classes = 4 }, .pixels = &s.pixels, .labels = &s.labels };
    }
    pub fn open(s: *const Synthetic) !Images {
        return s.images();
    }
};

test "one lit pixel through the convolutional network and its four gradients" {
    // Guide 09's impulse: the upper-left filter tap moves pixel (0, 0) to
    // output (2, 2), pooled cell (1, 1), which only class 0 reads.
    var model: Model = undefined;
    try model.init(T.allocator, .conv, mnist_shape, 128, .fma_allowed);
    defer model.deinit();
    const feature = (1 * 14 + 1) * channels;
    for (model.weights) |w| @memset(w.st.data, 0);
    model.weights[0].st.data[0] = 1;
    model.weights[2].st.data[feature * 10] = 1;
    const s = &model.session;
    const x = try s.input(model.x_id);
    @memset(x, 0);
    x[0] = 1;
    // One active row; the other 127 are padding.
    const labels = try s.labels(model.loss);
    @memset(labels, cl1.cpu.ignore_label);
    labels[0] = 0;
    const r = try s.run();
    try T.expectApproxEqAbs(@log(1 + 9 / @as(f32, std.math.e)), r.loss, 1e-6);
    const want: f32 = -9.0 / (std.math.e + 9.0);
    for (model.params, [_]usize{ 0, 0, feature * 10, 0 }) |id, at| try T.expectApproxEqAbs(want, (try r.grad(id))[at], 1e-6);
    try T.expectEqual(@as(f32, 0), (try r.grad(model.params[0]))[8]);
    try T.expectEqual(@as(f32, 0), (try r.grad(model.params[2]))[0]);
}

test "both networks learn a small synthetic set and restore their best epoch" {
    var train: Synthetic = undefined;
    train.fill(1);
    var held: Synthetic = undefined;
    held.fill(2);
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    for ([_]Kind{ .dense, .conv }) |kind| {
        // 400 = 12 batches of 32 and one of 16, so short batches occur.
        const out = try fit(T.allocator, T.io, tmp.dir, train.images(), &held, .{ .model = kind, .batch = 32, .fit = 400, .dev = 80, .epochs = 3, .warm = 5, .peak = 0.02, .policy = if (kind == .conv) .fma_allowed else .strict, .log = false });
        try T.expect(out.chosen >= 1);
        try T.expectEqual(@as(usize, 80), out.validation.n);
        try T.expectEqual(@as(usize, 480), out.held.n);
        try T.expect(out.held.accuracy() > 0.98);
    }
}

test "statistics skip padding rows and give ties to the first class" {
    var s = Stats{};
    try s.count(&.{ 0, 0, 0, 5, 1, 1 }, 3, &.{1});
    try T.expect(s.n == 1 and s.correct == 0 and s.cm[1][0] == 1);
    try T.expectApproxEqAbs(@log(@as(f64, 3)), s.mean(), 1e-12);
    try T.expectError(error.NonFinite, s.count(&.{ std.math.nan(f32), 0, 0 }, 3, &.{0}));
}
