//! Increment 0: the performance-debt baseline.  Run: zig build bench
//!
//! Measures where the scalar engine stands today so that "SIMD later" is a
//! quantified tradeoff. Best of several repetitions, single thread,
//! ReleaseFast. Compare runs only on the same machine and build.
const std = @import("std");
const builtin = @import("builtin");
const cl1 = @import("cl1");
const options = @import("build_options");

const Tensor = cl1.Tensor;
const Tape = cl1.Tape;
const cpu = cl1.cpu;
const Io = std.Io;

extern fn cblas_sgemm(order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c: [*]f32, ldc: c_int) void;

var io: Io = undefined;

fn now() i96 {
    return Io.Timestamp.now(io, .awake).nanoseconds;
}

/// Best-of-`reps` wall time in nanoseconds.
fn best(reps: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx)) anyerror!void) !f64 {
    var lo: i96 = std.math.maxInt(i96);
    for (0..reps) |_| {
        const t0 = now();
        try f(ctx);
        lo = @min(lo, now() - t0);
    }
    return @floatFromInt(lo);
}

const Bin = struct {
    p: cpu.BinaryPlan,
    x: Tensor,
    y: Tensor,
    dst: []f32,
    fn kernel(c: Bin) !void {
        cpu.binary(.add, c.p, c.x, c.y, c.dst);
        std.mem.doNotOptimizeAway(c.dst.ptr);
    }
    fn oracle(c: Bin) !void {
        cpu.binaryOracle(.add, c.p, c.x, c.y, c.dst);
        std.mem.doNotOptimizeAway(c.dst.ptr);
    }
};

fn fillSeq(t: Tensor) void {
    for (t.st.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 251)) * 0.01 - 1;
}

fn layoutRow(name: []const u8, x: Tensor, y: Tensor, dst: []f32) !void {
    const p = try cpu.BinaryPlan.init(x, y);
    const n: f64 = @floatFromInt(dst.len);
    const c = Bin{ .p = p, .x = x, .y = y, .dst = dst };
    const tk = try best(7, c, Bin.kernel);
    const to = try best(3, c, Bin.oracle);
    std.debug.print("  {s:<26} {d:>9.1} {d:>9.1} {d:>8.1}x {d:>8.2}\n", .{ name, n / tk * 1e3, n / to * 1e3, to / tk, 12.0 * n / tk });
}

const Mm = struct {
    x: Tensor,
    y: Tensor,
    dst: []f32,
    n: usize,
    gpa: std.mem.Allocator,
    fn scalar(c: Mm) !void {
        try cpu.matmul(c.x, c.y, c.dst);
        std.mem.doNotOptimizeAway(c.dst.ptr);
    }
    fn narrow(c: Mm) !void {
        try cl1.gemm.mulWith(cl1.gemm.Narrow, c.gpa, .{ .m = c.n, .k = c.n, .n = c.n }, c.x.st.data, c.y.st.data, c.dst, false);
        std.mem.doNotOptimizeAway(c.dst.ptr);
    }
    fn mid(c: Mm) !void {
        try cl1.gemm.mulWith(cl1.gemm.Mid, c.gpa, .{ .m = c.n, .k = c.n, .n = c.n }, c.x.st.data, c.y.st.data, c.dst, false);
        std.mem.doNotOptimizeAway(c.dst.ptr);
    }
    fn wide(c: Mm) !void {
        try cl1.gemm.mulWith(cl1.gemm.Wide, c.gpa, .{ .m = c.n, .k = c.n, .n = c.n }, c.x.st.data, c.y.st.data, c.dst, false);
        std.mem.doNotOptimizeAway(c.dst.ptr);
    }
    fn blas(c: Mm) !void {
        const n: c_int = @intCast(c.n);
        cblas_sgemm(101, 111, 111, n, n, n, 1, c.x.st.data.ptr, n, c.y.st.data.ptr, n, 0, c.dst.ptr, n);
        std.mem.doNotOptimizeAway(c.dst.ptr);
    }
};

const Train = struct {
    gpa: std.mem.Allocator,
    x: Tensor,
    w1: Tensor,
    w2: Tensor,
    t: Tensor,
    phase: enum { forward, both },
    policy: cl1.schema.NumericPolicy = .strict,
    grad_bytes: *usize,
    fn run(c: Train) !void {
        var tape = Tape.init(c.gpa);
        defer tape.deinit();
        tape.policy = c.policy;
        const vx = try tape.leaf(c.x, false);
        const v1 = try tape.leaf(c.w1, true);
        const v2 = try tape.leaf(c.w2, true);
        const h = try tape.tanh(try tape.matmul(vx, v1));
        const loss = try cl1.nn.layers.mse(&tape, try tape.matmul(h, v2), try tape.leaf(c.t, false));
        if (c.phase == .forward) return;
        var g = try tape.backward(c.gpa, loss);
        defer g.deinit();
        c.grad_bytes.* = g.bytes();
    }
};

const Planned = struct {
    s: *cl1.Session,
    fn run(c: Planned) !void {
        std.mem.doNotOptimizeAway((try c.s.run()).loss);
    }
};

/// The Train graph lowered once, then replayed with and without workers.
fn planned(gpa: std.mem.Allocator, tensors: [4]Tensor) !void {
    var team: cl1.gemm.Team = undefined;
    try team.start(io, 4);
    defer team.deinit();
    for ([_]cl1.schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
        var ids: [4]cl1.ValueId = undefined;
        var program = lowered: {
            var tape = Tape.init(gpa);
            defer tape.deinit();
            tape.policy = policy;
            for (tensors, 0..) |t, i| ids[i] = try tape.leaf(t, i == 1 or i == 2);
            const h = try tape.tanh(try tape.matmul(ids[0], ids[1]));
            const loss = try cl1.nn.layers.mse(&tape, try tape.matmul(h, ids[2]), ids[3]);
            break :lowered try cl1.Program.lower(gpa, &tape, .{ .loss = loss, .targets = ids[1..3] });
        };
        defer program.deinit();
        var ports: [4]cl1.compile.session.Port = undefined;
        for (&ports, ids, tensors) |*port, id, t| port.* = .{ .id = id, .t = t };
        var s = try cl1.Session.bind(gpa, &program, &ports);
        defer s.deinit();
        const one = try best(9, Planned{ .s = &s }, Planned.run);
        std.debug.print("  planned, {s:<11}          {d:>9.3} ms\n", .{ @tagName(policy), one / 1e6 });
        if (policy == .fma_allowed) {
            s.team = &team;
            const four = try best(9, Planned{ .s = &s }, Planned.run);
            std.debug.print("  planned, fma, 4 lanes        {d:>9.3} ms\n", .{four / 1e6});
            std.debug.print("  planned workspace            {d:>9} bytes\n", .{program.workspace_len * 4});
        }
    }
}

/// One-row inference, where packing the weights is a large share of a run.
fn inference(gpa: std.mem.Allocator) !void {
    var x = try Tensor.zeros(gpa, &.{ 1, 512 });
    defer x.deinit();
    var w = try Tensor.zeros(gpa, &.{ 512, 512 });
    defer w.deinit();
    fillSeq(x);
    fillSeq(w);
    var ids: [2]cl1.ValueId = undefined;
    var out: cl1.ValueId = undefined;
    var program = lowered: {
        var tape = Tape.init(gpa);
        defer tape.deinit();
        tape.policy = .fma_allowed;
        ids = .{ try tape.leaf(x, false), try tape.leaf(w, false) };
        out = try tape.matmul(ids[0], ids[1]);
        break :lowered try cl1.Program.lower(gpa, &tape, .{ .outputs = &.{out} });
    };
    defer program.deinit();
    var s = try cl1.Session.bind(gpa, &program, &.{ .{ .id = ids[0], .t = x }, .{ .id = ids[1], .t = w } });
    defer s.deinit();
    const Run = struct {
        s: *cl1.Session,
        repack: ?cl1.ValueId,
        fn run(c: @This()) !void {
            for (0..100) |_| {
                if (c.repack) |id| _ = try c.s.input(id);
                std.mem.doNotOptimizeAway((try c.s.run()).loss);
            }
        }
    };
    const fresh = try best(9, Run{ .s = &s, .repack = ids[1] }, Run.run);
    const cached = try best(9, Run{ .s = &s, .repack = null }, Run.run);
    std.debug.print("\ninference, 1 x 512 by 512 x 512, fma\n", .{});
    std.debug.print("  packing every run            {d:>9.1} us\n", .{fresh / 100 / 1e3});
    std.debug.print("  packed once                  {d:>9.1} us  ({d:.1}x faster)\n", .{ cached / 100 / 1e3, fresh / cached });
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    io = init.io;
    std.debug.print("CL1 baseline  {s}  {s}  zig {s}  engine: single thread, BLAS: its own threading\n", .{ @tagName(builtin.cpu.arch), builtin.cpu.model.name, builtin.zig_version_string });

    // Elementwise add across layouts, 2^20 output elements.
    std.debug.print("\nadd, 1,048,576 f32 outputs      kernel    oracle  speedup   GB/s*\n", .{});
    std.debug.print("  layout                        Melem/s   Melem/s\n", .{});
    const rows = 1024;
    const cols = 1024;
    var a = try Tensor.zeros(gpa, &.{ rows, cols });
    defer a.deinit();
    var b = try Tensor.zeros(gpa, &.{ rows, cols });
    defer b.deinit();
    var bias = try Tensor.zeros(gpa, &.{cols});
    defer bias.deinit();
    var one = try Tensor.from(gpa, &.{}, &.{1.5});
    defer one.deinit();
    fillSeq(a);
    fillSeq(b);
    fillSeq(bias);
    var rev = try a.reverse(1);
    defer rev.deinit();
    var tr = try a.permute2(0, 1);
    defer tr.deinit();
    var wide = try Tensor.zeros(gpa, &.{ rows, 2 * cols });
    defer wide.deinit();
    fillSeq(wide);
    var step2 = try wide.slice(1, 0, cols, 2);
    defer step2.deinit();
    const dst = try gpa.alloc(f32, rows * cols);
    defer gpa.free(dst);
    try layoutRow("contiguous + contiguous", a, b, dst);
    try layoutRow("contiguous + row bias", a, bias, dst);
    try layoutRow("contiguous + scalar", a, one, dst);
    try layoutRow("reversed + contiguous", rev, b, dst);
    try layoutRow("stride-2 + contiguous", step2, b, dst);
    try layoutRow("transposed + contiguous", tr, b, dst);
    std.debug.print("  * effective payload bandwidth of the kernel at 12 bytes per add\n", .{});

    // Matrix product against the platform BLAS.
    std.debug.print("\nmatmul n x n, f32               scalar       BLAS    ratio\n", .{});
    std.debug.print("  n                              GFLOP/s    GFLOP/s\n", .{});
    for ([_]usize{ 64, 128, 256, 512 }) |n| {
        var x = try Tensor.zeros(gpa, &.{ n, n });
        defer x.deinit();
        var y = try Tensor.zeros(gpa, &.{ n, n });
        defer y.deinit();
        fillSeq(x);
        fillSeq(y);
        const out = try gpa.alloc(f32, n * n);
        defer gpa.free(out);
        const c = Mm{ .x = x, .y = y, .dst = out, .n = n, .gpa = gpa };
        const flops: f64 = 2.0 * @as(f64, @floatFromInt(n * n * n));
        const t4 = try best(9, c, Mm.narrow);
        const t8 = try best(9, c, Mm.mid);
        const t16 = try best(9, c, Mm.wide);
        std.debug.print("  {d:<5} packed incl. pack: 4-lane {d:.1}  8-lane {d:.1}  16-lane {d:.1} GFLOP/s\n", .{ n, flops / t4, flops / t8, flops / t16 });
        const ts = try best(5, c, Mm.scalar);
        if (options.blas) {
            const ref = try gpa.dupe(f32, out);
            defer gpa.free(ref);
            const tb = try best(9, c, Mm.blas);
            var worst: f32 = 0;
            for (ref, out) |r, o| worst = @max(worst, @abs(r - o) / @max(1, @abs(r)));
            std.debug.print("  {d:<28} {d:>9.2} {d:>10.2} {d:>7.1}x   (max rel diff {e:.1})\n", .{ n, flops / ts, flops / tb, ts / tb, worst });
        } else {
            std.debug.print("  {d:<28} {d:>9.2}        n/a\n", .{ n, flops / ts });
        }
    }

    // One training step of a 64-256-16 tanh MLP on batch 128.
    var x = try Tensor.zeros(gpa, &.{ 128, 64 });
    defer x.deinit();
    var w1 = try Tensor.zeros(gpa, &.{ 64, 256 });
    defer w1.deinit();
    var w2 = try Tensor.zeros(gpa, &.{ 256, 16 });
    defer w2.deinit();
    var t = try Tensor.zeros(gpa, &.{ 128, 16 });
    defer t.deinit();
    fillSeq(x);
    fillSeq(w1);
    fillSeq(w2);
    fillSeq(t);
    var grad_bytes: usize = 0;
    var tc = Train{ .gpa = gpa, .x = x, .w1 = w1, .w2 = w2, .t = t, .phase = .forward, .grad_bytes = &grad_bytes };
    const tf = try best(9, tc, Train.run);
    tc.phase = .both;
    const tb = try best(9, tc, Train.run);
    std.debug.print("\ntraining step, MLP 64-256-16, batch 128 (record + teardown included)\n", .{});
    std.debug.print("  forward                      {d:>9.3} ms\n", .{tf / 1e6});
    std.debug.print("  forward + backward           {d:>9.3} ms\n", .{tb / 1e6});
    std.debug.print("  backward / forward           {d:>9.2}x\n", .{(tb - tf) / tf});
    tc.policy = .fma_allowed;
    const tfast = try best(9, tc, Train.run);
    std.debug.print("  forward + backward, fma      {d:>9.3} ms  ({d:.1}x faster)\n", .{ tfast / 1e6, tb / tfast });
    try planned(gpa, .{ x, w1, w2, t });
    std.debug.print("  eager gradient payload       {d:>9} bytes  (parameters: {d} bytes)\n", .{ grad_bytes, (64 * 256 + 256 * 16) * 4 });
    try inference(gpa);
}
