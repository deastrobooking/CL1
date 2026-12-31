//! The application of engineering guide 08 on the engine: a 784-64-10 tanh
//! network, AdamW with warmup and cosine decay, a shuffled 55000/5000 split,
//! the best validation checkpoint kept, and the test set opened only after it.
//!
//!   zig build mnist -- [data directory] [--fma]
//!
//! The directory (default data/mnist) holds the four unpacked IDX files. The
//! seeds, split and schedule are the guide's.
const std = @import("std");
const cl1 = @import("cl1");

const A = std.mem.Allocator;
const Images = cl1.data.idx.Images;
const Tensor = cl1.Tensor;
const ValueId = cl1.ValueId;

const hidden = 64;
const max_classes = 10;
const checkpoint = "mnist-best.bin";

pub const Settings = struct {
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

    fn init(m: *Model, gpa: A, width: usize, classes: usize, batch: usize, policy: cl1.schema.NumericPolicy) !void {
        m.classes = classes;
        m.x = try Tensor.zeros(gpa, &.{ batch, width });
        errdefer m.x.deinit();
        const shapes = [4][]const usize{ &.{ width, hidden }, &.{hidden}, &.{ hidden, classes }, &.{classes} };
        var made: usize = 0;
        errdefer for (m.weights[0..made]) |*w| w.deinit();
        for (shapes, &m.weights) |shape, *w| {
            w.* = try Tensor.zeros(gpa, shape);
            made += 1;
        }
        // Xavier uniform weights, zero biases.
        var prng = std.Random.DefaultPrng.init(313);
        xavier(m.weights[0].st.data, width + hidden, prng.random());
        xavier(m.weights[2].st.data, hidden + classes, prng.random());
        {
            var tape = cl1.Tape.init(gpa);
            defer tape.deinit();
            tape.policy = policy;
            m.x_id = try tape.leaf(m.x, false);
            for (&m.params, m.weights) |*id, w| id.* = try tape.leaf(w, true);
            const h = try tape.tanh(try tape.add(try tape.matmul(m.x_id, m.params[0]), m.params[1]));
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
    const width = train.shape.rows * train.shape.cols;
    const steps = try std.math.divCeil(usize, set.fit, set.batch);

    const ids = try gpa.alloc(usize, set.fit + set.dev);
    defer gpa.free(ids);
    identity(ids);
    var split = std.Random.DefaultPrng.init(2026);
    split.random().shuffle(usize, ids);
    const order = try gpa.alloc(usize, set.fit);
    defer gpa.free(order);

    var model: Model = undefined;
    try model.init(gpa, width, train.shape.classes, set.batch, set.policy);
    defer model.deinit();

    const c = train.shape.classes;
    var opt = try cl1.Optimizer.init(gpa, .{
        .schema = 784641008,
        .algorithm = .adamw,
        .clip = 5,
        .schedule = .{ .curve = .cosine, .peak = set.peak, .floor = set.floor, .warm = set.warm, .span = set.epochs * steps -| (set.warm + 1) },
        .groups = &.{
            .{ .key = 101, .len = width * hidden, .decay = 0.01 },
            .{ .key = 102, .len = hidden },
            .{ .key = 201, .len = hidden * c, .decay = 0.01 },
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
            try model.session.save(&opt, &model.params, io, dir, checkpoint);
            best = validated.mean();
            chosen = epoch + 1;
        }
    }

    try model.session.load(&opt, &model.params, io, dir, checkpoint);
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
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--fma")) set.policy = .fma_allowed else path = arg;
    }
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

test "the whole application learns a small synthetic set and restores its best epoch" {
    var train: Synthetic = undefined;
    train.fill(1);
    var held: Synthetic = undefined;
    held.fill(2);
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    // 400 = 12 batches of 32 and one of 16, so short batches occur.
    const out = try fit(T.allocator, T.io, tmp.dir, train.images(), &held, .{ .batch = 32, .fit = 400, .dev = 80, .epochs = 3, .warm = 5, .peak = 0.02, .log = false });
    try T.expect(out.chosen >= 1);
    try T.expectEqual(@as(usize, 80), out.validation.n);
    try T.expectEqual(@as(usize, 480), out.held.n);
    try T.expect(out.held.accuracy() > 0.98);
}

test "statistics skip padding rows and give ties to the first class" {
    var s = Stats{};
    try s.count(&.{ 0, 0, 0, 5, 1, 1 }, 3, &.{1});
    try T.expect(s.n == 1 and s.correct == 0 and s.cm[1][0] == 1);
    try T.expectApproxEqAbs(@log(@as(f64, 3)), s.mean(), 1e-12);
    try T.expectError(error.NonFinite, s.count(&.{ std.math.nan(f32), 0, 0 }, 3, &.{0}));
}
