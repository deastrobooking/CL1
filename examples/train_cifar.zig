//! A deep residual network on CIFAR-10: a 3x3 stem, three stages of residual
//! blocks (width w, 2w, 4w; the later two halve the image), batch norm,
//! global average pooling and a linear classifier. `--blocks n` gives a
//! network of depth 6n+2. SGD with momentum, warmup and cosine decay, random
//! shifts and mirroring, the best validation epoch kept, and the test set
//! read only after that choice.
//!
//!   zig build cifar -- [directory] [--epochs N] [--blocks N] [--width N]
//!                      [--fit N] [--threads N]
//!
//! The directory holds the unpacked binary batches of CIFAR-10.
//!
//! Batch norm normalizes a training batch by its own statistics. Inference
//! uses running averages of them, in a second program over the same weights.
//! A short final training batch is dropped, so padding never enters them.
const std = @import("std");
const cl1 = @import("cl1");

const A = std.mem.Allocator;
const Tensor = cl1.Tensor;
const ValueId = cl1.ValueId;
const Split = cl1.data.cifar.Split;
const classes = cl1.data.cifar.classes;

const eps = 1e-5;
/// Weight of the newest batch in the running statistics.
const stat_rate = 0.1;

pub const Settings = struct {
    blocks: usize = 1,
    width: usize = 16,
    batch: usize = 128,
    fit: usize = 45000,
    dev: usize = 5000,
    epochs: usize = 10,
    peak: f64 = 0.1,
    floor: f64 = 0.001,
    decay: f64 = 5e-4,
    threads: usize = 8,
    log: bool = true,
};

const Stat = struct {
    mean: Tensor,
    /// 1 / sqrt(running variance + eps), what inference multiplies by.
    rstd: Tensor,
    variance: []f32,
};

/// The weights and running statistics, created by the first graph built.
const Net = struct {
    gpa: A,
    set: Settings,
    side: usize,
    prng: std.Random.DefaultPrng,
    params: std.ArrayList(Tensor) = .empty,
    decays: std.ArrayList(f64) = .empty,
    stats: std.ArrayList(Stat) = .empty,

    fn deinit(n: *Net) void {
        for (n.params.items) |*p| p.deinit();
        for (n.stats.items) |*s| {
            s.mean.deinit();
            s.rstd.deinit();
            n.gpa.free(s.variance);
        }
        n.params.deinit(n.gpa);
        n.decays.deinit(n.gpa);
        n.stats.deinit(n.gpa);
    }

    fn statsLen(n: *const Net) usize {
        var len: usize = 0;
        for (n.stats.items) |s| len += 2 * s.variance.len;
        return len;
    }

    /// Copies the running statistics out, or back in.
    fn move(n: *Net, buf: []f32, comptime way: enum { keep, restore }) !void {
        var at: usize = 0;
        for (n.stats.items) |*s| {
            const c = s.variance.len;
            const mean = try s.mean.writable();
            if (way == .keep) {
                @memcpy(buf[at..][0..c], mean);
                @memcpy(buf[at + c ..][0..c], s.variance);
            } else {
                @memcpy(mean, buf[at..][0..c]);
                @memcpy(s.variance, buf[at + c ..][0..c]);
            }
            at += 2 * c;
        }
    }

    fn refreshScales(n: *Net) !void {
        for (n.stats.items) |*s| {
            for (try s.rstd.writable(), s.variance) |*r, v| r.* = 1 / @sqrt(v + eps);
        }
    }
};

/// One graph over a `Net`: for training, or for inference.
const Graph = struct {
    net: *Net,
    tape: *cl1.Tape,
    training: bool,
    next_param: usize = 0,
    next_stat: usize = 0,
    /// Leaves in port order, without the images.
    params: std.ArrayList(ValueId) = .empty,
    stat_leaves: std.ArrayList(ValueId) = .empty,
    moments: std.ArrayList(ValueId) = .empty,

    fn deinit(g: *Graph) void {
        g.params.deinit(g.net.gpa);
        g.stat_leaves.deinit(g.net.gpa);
        g.moments.deinit(g.net.gpa);
    }

    const Init = union(enum) { he: usize, constant: f32 };

    fn param(g: *Graph, shape: []const usize, init: Init, decay: f64) !ValueId {
        const n = g.net;
        if (g.next_param == n.params.items.len) {
            var t = try Tensor.zeros(n.gpa, shape);
            errdefer t.deinit();
            switch (init) {
                .he => |fan| try cl1.nn.layers.initHe(t, n.prng.random(), fan),
                .constant => |v| try t.fill(v),
            }
            try n.decays.append(n.gpa, decay);
            try n.params.append(n.gpa, t);
        }
        const id = try g.tape.leaf(n.params.items[g.next_param], g.training);
        g.next_param += 1;
        try g.params.append(n.gpa, id);
        return id;
    }

    fn conv(g: *Graph, x: ValueId, in: usize, out: usize, size: usize, stride: usize) !ValueId {
        const w = try g.param(&.{ size, size, in, out }, .{ .he = size * size * in }, g.net.set.decay);
        return g.tape.conv2d(x, w, .{ .stride = stride, .padding = size / 2 });
    }

    fn norm(g: *Graph, x: ValueId, channels: usize) !ValueId {
        const n = g.net;
        const t = g.tape;
        if (g.next_stat == n.stats.items.len) {
            var mean = try Tensor.zeros(n.gpa, &.{channels});
            errdefer mean.deinit();
            var rstd = try Tensor.zeros(n.gpa, &.{channels});
            errdefer rstd.deinit();
            try rstd.fill(1);
            const variance = try n.gpa.alloc(f32, channels);
            errdefer n.gpa.free(variance);
            @memset(variance, 1);
            try n.stats.append(n.gpa, .{ .mean = mean, .rstd = rstd, .variance = variance });
        }
        const s = n.stats.items[g.next_stat];
        g.next_stat += 1;
        const unit = if (g.training) unit: {
            try g.moments.append(n.gpa, try t.batchMoments(x));
            break :unit try t.batchNorm(x, eps);
        } else unit: {
            const mean = try t.leaf(s.mean, false);
            const rstd = try t.leaf(s.rstd, false);
            try g.stat_leaves.appendSlice(n.gpa, &.{ mean, rstd });
            break :unit try t.mul(try t.sub(x, mean), rstd);
        };
        const gain = try g.param(&.{channels}, .{ .constant = 1 }, 0);
        const shift = try g.param(&.{channels}, .{ .constant = 0 }, 0);
        return t.add(try t.mul(unit, gain), shift);
    }

    fn block(g: *Graph, x: ValueId, in: usize, out: usize, stride: usize) !ValueId {
        const t = g.tape;
        var h = try t.relu(try g.norm(try g.conv(x, in, out, 3, stride), out));
        h = try g.norm(try g.conv(h, out, out, 3, 1), out);
        // Where the shape changes, a 1x1 convolution carries the shortcut.
        const skip = if (in == out and stride == 1) x else try g.norm(try g.conv(x, in, out, 1, stride), out);
        return t.relu(try t.add(h, skip));
    }

    /// Logits [batch, classes] of the images [batch, side, side, 3].
    fn logits(g: *Graph, images: ValueId) !ValueId {
        const t = g.tape;
        const set = g.net.set;
        var channels = set.width;
        var x = try t.relu(try g.norm(try g.conv(images, 3, channels, 3, 1), channels));
        for (0..3) |stage| {
            const out = set.width << @intCast(stage);
            for (0..set.blocks) |b| {
                x = try g.block(x, channels, out, if (stage > 0 and b == 0) 2 else 1);
                channels = out;
            }
        }
        const last = g.net.side / 4;
        const pooled = try t.pool2d(x, .{ .kind = .average, .size = last, .stride = last });
        const flat = try t.reshape(pooled, &.{ set.batch, channels });
        const w = try g.param(&.{ channels, classes }, .{ .he = channels }, set.decay);
        const bias = try g.param(&.{classes}, .{ .constant = 0 }, 0);
        return t.add(try t.matmul(flat, w), bias);
    }
};

/// A prepared program over the net, with its own image buffer.
const Model = struct {
    x: Tensor,
    program: cl1.Program,
    session: cl1.Session,
    x_id: ValueId,
    logits: ValueId,
    loss: ValueId,
    params: []ValueId,
    moments: []ValueId,

    fn init(m: *Model, net: *Net, training: bool, team: ?*cl1.gemm.Team) !void {
        const gpa = net.gpa;
        const set = net.set;
        m.x = try Tensor.zeros(gpa, &.{ set.batch, net.side, net.side, 3 });
        errdefer m.x.deinit();
        var tape = cl1.Tape.init(gpa);
        var open = true;
        defer if (open) tape.deinit();
        tape.policy = .fma_allowed;
        // Shapes are all that lowering needs from this eager pass.
        tape.team = team;
        var g = Graph{ .net = net, .tape = &tape, .training = training };
        defer g.deinit();
        m.x_id = try tape.leaf(m.x, false);
        m.logits = try g.logits(m.x_id);
        const placeholder = try gpa.alloc(u32, set.batch);
        defer gpa.free(placeholder);
        @memset(placeholder, 0);
        m.loss = try tape.softmaxCrossEntropy(m.logits, placeholder);

        const outputs = try gpa.alloc(ValueId, 1 + g.moments.items.len);
        defer gpa.free(outputs);
        outputs[0] = m.logits;
        @memcpy(outputs[1..], g.moments.items);
        m.program = try cl1.Program.lower(gpa, &tape, .{ .loss = m.loss, .targets = if (training) g.params.items else &.{}, .outputs = outputs });
        errdefer m.program.deinit();

        var ports: std.ArrayList(cl1.compile.session.Port) = .empty;
        defer ports.deinit(gpa);
        try ports.append(gpa, .{ .id = m.x_id, .t = m.x });
        for (g.params.items, net.params.items) |id, t| try ports.append(gpa, .{ .id = id, .t = t });
        if (!training) for (net.stats.items, 0..) |s, i| {
            try ports.append(gpa, .{ .id = g.stat_leaves.items[2 * i], .t = s.mean });
            try ports.append(gpa, .{ .id = g.stat_leaves.items[2 * i + 1], .t = s.rstd });
        };
        m.params = try gpa.dupe(ValueId, g.params.items);
        errdefer gpa.free(m.params);
        m.moments = try gpa.dupe(ValueId, g.moments.items);
        errdefer gpa.free(m.moments);
        // The tape pins the weights; a session must be their only holder.
        tape.deinit();
        open = false;
        m.session = try cl1.Session.bind(gpa, &m.program, ports.items);
        m.session.team = team;
    }

    fn deinit(m: *Model, gpa: A) void {
        m.session.deinit();
        m.program.deinit();
        m.x.deinit();
        gpa.free(m.params);
        gpa.free(m.moments);
    }
};

pub const Stats = struct {
    total: f64 = 0,
    n: usize = 0,
    correct: usize = 0,

    fn count(s: *Stats, logits: []const f32, labels: []const u32) !void {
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
            s.correct += @intFromBool(label == best);
        }
        s.n += labels.len;
    }

    pub fn mean(s: Stats) f64 {
        return s.total / @as(f64, @floatFromInt(s.n));
    }
    pub fn accuracy(s: Stats) f64 {
        return @as(f64, @floatFromInt(s.correct)) / @as(f64, @floatFromInt(s.n));
    }
};

/// One epoch of updates over the whole batches of `ids`.
fn train(net: *Net, m: *Model, opt: *cl1.Optimizer, data: Split, ids: []const usize, augment: std.Random) !Stats {
    var stats = Stats{};
    const batch = net.set.batch;
    const grads = try net.gpa.alloc([]const f32, m.params.len);
    defer net.gpa.free(grads);
    var start: usize = 0;
    while (start + batch <= ids.len) : (start += batch) {
        const s = &m.session;
        const labels = try s.labels(m.loss);
        try data.gather(ids[start..][0..batch], try s.input(m.x_id), labels, augment);
        const r = try s.run();
        try stats.count(try r.value(m.logits), labels);
        for (net.stats.items, m.moments) |*stat, id| {
            const found = try r.value(id);
            const c = stat.variance.len;
            for (try stat.mean.writable(), found[0..c]) |*running, v| running.* += stat_rate * (v - running.*);
            for (stat.variance, found[c..]) |*running, v| running.* += stat_rate * (v - running.*);
        }
        for (grads, m.params) |*g, id| g.* = try r.grad(id);
        try opt.add(grads, batch, opt.rng);
        _ = try s.step(opt, m.params);
    }
    return stats;
}

/// Loss and accuracy with the running statistics. Binds its own program.
fn evaluate(net: *Net, data: Split, ids: []const usize, team: ?*cl1.gemm.Team) !Stats {
    try net.refreshScales();
    var m: Model = undefined;
    try m.init(net, false, team);
    defer m.deinit(net.gpa);
    var stats = Stats{};
    var start: usize = 0;
    while (start < ids.len) : (start += net.set.batch) {
        const rows = ids[start..@min(start + net.set.batch, ids.len)];
        const labels = try m.session.labels(m.loss);
        try data.gather(rows, try m.session.input(m.x_id), labels, null);
        const r = try m.session.forward();
        try stats.count(try r.value(m.logits), labels[0..rows.len]);
    }
    return stats;
}

fn identity(ids: []usize) void {
    for (ids, 0..) |*id, i| id.* = i;
}

pub const Outcome = struct { chosen: usize, validation: Stats, held: Stats };

/// The first `fit` ids of a seeded shuffle train, the last `dev` validate.
/// `test_split.open()` is called only after an epoch has been chosen.
pub fn fit(gpa: A, io: std.Io, dir: std.Io.Dir, data: Split, test_split: anytype, set: Settings) !Outcome {
    if (set.fit < set.batch or set.fit + set.dev > data.count() or set.dev == 0 or set.epochs == 0) return error.RecordCount;
    if (data.side < 4 or data.side % 4 != 0 or set.blocks == 0 or set.width == 0) return error.Shape;

    var team: cl1.gemm.Team = undefined;
    try team.start(io, set.threads);
    defer team.deinit();

    const ids = try gpa.alloc(usize, data.count());
    defer gpa.free(ids);
    identity(ids);
    var split = std.Random.DefaultPrng.init(2026);
    split.random().shuffle(usize, ids);
    const validation = ids[ids.len - set.dev ..];
    const order = try gpa.alloc(usize, set.fit);
    defer gpa.free(order);

    var net = Net{ .gpa = gpa, .set = set, .side = data.side, .prng = std.Random.DefaultPrng.init(313) };
    defer net.deinit();
    var model: Model = undefined;
    try model.init(&net, true, &team);
    defer model.deinit(gpa);

    const groups = try gpa.alloc(cl1.train.Group, net.params.items.len);
    defer gpa.free(groups);
    for (groups, net.params.items, net.decays.items, 1..) |*g, p, decay, key| g.* = .{ .key = key, .len = p.st.data.len, .decay = decay };
    const steps: u64 = set.fit / set.batch;
    var opt = try cl1.Optimizer.init(gpa, .{
        .schema = 510_000 + 1000 * set.blocks + set.width,
        .algorithm = .sgd,
        .momentum = 0.9,
        .schedule = .{ .curve = .cosine, .peak = set.peak, .floor = set.floor, .warm = steps, .span = @max(1, set.epochs * steps -| (steps + 1)) },
        .groups = groups,
    }, 777);
    defer opt.deinit();
    if (set.log) std.debug.print("ResNet-{d} width {d}: {d} parameters, {d} instructions, {d} fused, workspace {d:.1} MB, {d} threads\n", .{
        6 * set.blocks + 2,                                                             set.width,         opt.count(), model.program.code.len, model.program.fused,
        @as(f64, @floatFromInt(model.program.workspace_len * @sizeOf(f32))) / 1048576.0, team.members,
    });

    // The best epoch's running statistics, kept beside its checkpoint.
    const best_stats = try gpa.alloc(f32, net.statsLen());
    defer gpa.free(best_stats);

    var best = std.math.inf(f64);
    var chosen: usize = 0;
    var chosen_stats: Stats = .{};
    for (0..set.epochs) |epoch| {
        const began = std.Io.Clock.now(.awake, io);
        identity(order);
        for (order, ids[0..set.fit]) |*o, id| o.* = id;
        var sampler = std.Random.DefaultPrng.init(opt.rng + epoch);
        sampler.random().shuffle(usize, order);
        var augment = std.Random.DefaultPrng.init(0x5eed + epoch);
        const trained = try train(&net, &model, &opt, data, order, augment.random());
        const checked = try evaluate(&net, data, validation, &team);
        if (set.log) std.debug.print("epoch {d:>3}  fit CE={d:.4} acc={d:.2}%  val CE={d:.4} acc={d:.2}%  {d:.1}s\n", .{
            epoch + 1,      trained.mean(),           100 * trained.accuracy(),
            checked.mean(), 100 * checked.accuracy(), @as(f64, @floatFromInt(began.durationTo(std.Io.Clock.now(.awake, io)).nanoseconds)) / 1e9,
        });
        if (checked.mean() < best) {
            best = checked.mean();
            chosen = epoch + 1;
            chosen_stats = checked;
            try model.session.save(&opt, model.params, io, dir, "cifar-best.bin");
            try net.move(best_stats, .keep);
            try dir.writeFile(io, .{ .sub_path = "cifar-best.stats", .data = std.mem.sliceAsBytes(best_stats) });
        }
    }

    try model.session.load(&opt, model.params, io, dir, "cifar-best.bin");
    try net.move(best_stats, .restore);
    const restored = try evaluate(&net, data, validation, &team);
    if (restored.mean() != best or opt.steps != chosen * steps) return error.Restore;

    const held = try test_split.open();
    const test_ids = try gpa.alloc(usize, held.count());
    defer gpa.free(test_ids);
    identity(test_ids);
    return .{ .chosen = chosen, .validation = chosen_stats, .held = try evaluate(&net, held, test_ids, &team) };
}

const train_files = [_][]const u8{ "data_batch_1.bin", "data_batch_2.bin", "data_batch_3.bin", "data_batch_4.bin", "data_batch_5.bin" };

/// Reads the test file on demand, so nothing sees it before selection.
const TestFile = struct {
    gpa: A,
    io: std.Io,
    dir: std.Io.Dir,
    split: ?Split = null,

    pub fn open(t: *TestFile) !Split {
        t.split = try Split.open(t.gpa, t.io, t.dir, &.{"test_batch.bin"}, 10000, 32);
        return t.split.?;
    }
};

pub fn main(init: std.process.Init) !void {
    var path: []const u8 = "data/cifar/cifar-10-batches-bin";
    var set = Settings{ .threads = @min(8, std.Thread.getCpuCount() catch 1) };
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (!std.mem.startsWith(u8, arg, "--")) {
            path = arg;
            continue;
        }
        const field: *usize = if (std.mem.eql(u8, arg, "--epochs")) &set.epochs else if (std.mem.eql(u8, arg, "--blocks")) &set.blocks else if (std.mem.eql(u8, arg, "--width")) &set.width else if (std.mem.eql(u8, arg, "--fit")) &set.fit else if (std.mem.eql(u8, arg, "--threads")) &set.threads else {
            std.debug.print("unknown option {s}\n", .{arg});
            return error.BadArgument;
        };
        i += 1;
        if (i == args.len) return error.BadArgument;
        field.* = try std.fmt.parseInt(usize, args[i], 10);
    }
    var dir = std.Io.Dir.cwd().openDir(init.io, path, .{}) catch |err| {
        std.debug.print("cannot open the data directory {s}: {t}\n", .{ path, err });
        return err;
    };
    defer dir.close(init.io);
    var data = try Split.open(init.gpa, init.io, dir, &train_files, 10000, 32);
    defer data.close(init.gpa);
    var held = TestFile{ .gpa = init.gpa, .io = init.io, .dir = dir };
    defer if (held.split) |*s| s.close(init.gpa);

    const out = try fit(init.gpa, init.io, dir, data, &held, set);
    std.debug.print("selected={d}  test CE={d:.4} acc={d:.2}% {d}/{d}\n", .{ out.chosen, out.held.mean(), 100 * out.held.accuracy(), out.held.correct, out.held.n });
}

const T = std.testing;

// Each class lights one quadrant of an 8x8 image in one colour, over noise.
const Synthetic = struct {
    bytes: [160 * Split.record(8)]u8,

    fn fill(s: *Synthetic, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (0..160) |i| {
            const record = s.bytes[i * Split.record(8) ..][0..Split.record(8)];
            const label = r.uintLessThan(u8, 3);
            record[0] = label;
            for (record[1..], 0..) |*p, j| p.* = r.uintLessThan(u8, 40) + @as(u8, if (j / 64 == label) 190 else 0);
        }
    }
    fn split(s: *Synthetic) Split {
        return .{ .side = 8, .bytes = &s.bytes };
    }
    pub fn open(s: *Synthetic) !Split {
        return s.split();
    }
};

test "running statistics are kept and restored" {
    var net = Net{ .gpa = T.allocator, .set = .{ .batch = 2, .width = 2 }, .side = 8, .prng = std.Random.DefaultPrng.init(1) };
    defer net.deinit();
    var m: Model = undefined;
    try m.init(&net, true, null);
    defer m.deinit(T.allocator);
    const kept = try T.allocator.alloc(f32, net.statsLen());
    defer T.allocator.free(kept);
    const mean = try net.stats.items[1].mean.writable();
    mean[0] = 0.25;
    net.stats.items[1].variance[1] = 4;
    try net.move(kept, .keep);
    mean[0] = 9;
    net.stats.items[1].variance[1] = 9;
    try net.move(kept, .restore);
    try T.expectEqual(@as(f32, 0.25), mean[0]);
    try T.expectEqual(@as(f32, 4), net.stats.items[1].variance[1]);
    try net.refreshScales();
    try T.expectApproxEqAbs(@as(f32, 0.5), (try net.stats.items[1].rstd.writable())[1], 1e-5);
}

test "a small residual network learns colours and restores its best epoch" {
    var data: Synthetic = undefined;
    data.fill(1);
    var held: Synthetic = undefined;
    held.fill(2);
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    // Width 8 puts the wider stages on the matrix route.
    const out = try fit(T.allocator, T.io, tmp.dir, data.split(), &held, .{ .width = 8, .batch = 16, .fit = 128, .dev = 32, .epochs = 3, .peak = 0.05, .threads = 2, .log = false });
    try T.expect(out.chosen >= 1);
    try T.expectEqual(@as(usize, 32), out.validation.n);
    try T.expectEqual(@as(usize, 160), out.held.n);
    try T.expect(out.held.accuracy() > 0.9);
}
