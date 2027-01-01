//! Eager reverse-mode tape with logical gradients.
//!
//! Fixes the two findings in docs/Zig_Engine_Source_Audit.md section 2:
//!
//!  * Forward identity. Every value the tape touches is retained and its
//!    storage version recorded. `backward` verifies all of them before it
//!    writes a single gradient, so it can only differentiate the evaluation
//!    that actually ran.
//!  * Logical gradients. A gradient belongs to a `ValueId` and has that
//!    value's logical shape. A two-element view of a million-element parent
//!    gets a two-element gradient. The parent's gradient is allocated only
//!    if the walk reaches it, and each view's adjoint is applied exactly once.
//!
//! The tape is append-only and every input id precedes its output, so one
//! descending walk is a valid reverse topological order. Fan-in (a value
//! used twice, even twice by the same node) is a plain `+=` on one buffer.
//!
//! The tape is the eager path and the recording that `compile/` lowers into
//! a prepared, allocation-free program. Derivative rules live in rules.zig.
//!
//! From guide 02 (docs/Zig_Autograd_Tape.md): every id names one recording,
//! so ids from another tape or from before `reset` are rejected; `seal`
//! releases every payload no derivative reads; `backwardTargets` computes
//! and keeps only the requested gradients, all or nothing.
//!
//! A first-order scan is one node (`scan`); general loops are not recorded.
const std = @import("std");
const core = @import("../core/tensor.zig");
const cpu = @import("../ops/cpu.zig");
const schema = @import("../ops/schema.zig");
const quant = @import("../quant/quant.zig");
const rules = @import("rules.zig");
const gemm = @import("../ops/gemm.zig");
const spatial = @import("../ops/spatial.zig");
const norm = @import("../ops/norm.zig");

const A = std.mem.Allocator;
const Tensor = core.Tensor;
const Layout = core.Layout;

/// One value of one recording. Distinct from storage identity: a view and
/// its parent share bytes but are different values.
pub const ValueId = struct {
    recording: u64,
    index: u32,
};

pub const Error = error{ InvalidId, Sealed, Modified, Shape, NoTargets, Frozen, Duplicate, Disconnected };

/// Unique across all tapes, and renewed by `reset`. Never 0.
var recordings: std.atomic.Value(u64) = .init(1);

fn newRecording() u64 {
    return recordings.fetchAdd(1, .monotonic);
}

pub const Node = struct {
    op: rules.Op,
    in: [2]u32,
    out: u32,
};

pub const Value = struct {
    /// Layout and, until released by `seal`, a pin on the payload.
    l: Layout,
    t: ?Tensor,
    version: u64,
    requires: bool,
    /// A tape-owned constant rather than an external tensor.
    constant: bool = false,
};

pub const Grads = struct {
    gpa: A,
    recording: u64,
    bufs: []?[]f32,

    /// Dense, row-major, in the value's logical shape. Null when the value
    /// has no gradient here, or the id belongs to another recording.
    pub fn get(g: *const Grads, id: ValueId) ?[]const f32 {
        if (id.recording != g.recording or id.index >= g.bufs.len) return null;
        return g.bufs[id.index];
    }
    /// Total gradient payload held, for memory accounting.
    pub fn bytes(g: *const Grads) usize {
        var n: usize = 0;
        for (g.bufs) |b| if (b) |s| {
            n += s.len * @sizeOf(f32);
        };
        return n;
    }
    /// Accumulates another pass over the same recording. Both must hold the
    /// same set of gradients; nothing changes if they do not.
    pub fn add(g: *Grads, other: *const Grads) Error!void {
        if (g.recording != other.recording) return error.InvalidId;
        if (g.bufs.len != other.bufs.len) return error.Shape;
        for (g.bufs, other.bufs) |a, b| {
            if ((a == null) != (b == null)) return error.Shape;
        }
        for (g.bufs, other.bufs) |a, b| if (a) |dst| {
            for (dst, b.?) |*d, v| d.* += v;
        };
    }
    pub fn deinit(g: *Grads) void {
        for (g.bufs) |b| if (b) |s| g.gpa.free(s);
        g.gpa.free(g.bufs);
        g.* = undefined;
    }
};

pub const Tape = struct {
    gpa: A,
    recording: u64,
    sealed: bool = false,
    values: std.ArrayList(Value) = .empty,
    nodes: std.ArrayList(Node) = .empty,
    /// `strict` uses the scalar kernels everywhere and is bit-reproducible.
    /// `fma_allowed` lets matmul and its pullback use the packed FMA engine:
    /// about an order of magnitude faster, different in the last bits.
    policy: schema.NumericPolicy = schema.default_policy,
    /// Optional workers for large matmuls under `fma_allowed`.
    team: ?*gemm.Team = null,

    pub fn init(gpa: A) Tape {
        return .{ .gpa = gpa, .recording = newRecording() };
    }

    /// Releases every pinned value and recorded node, keeping list capacity.
    fn release(tape: *Tape) void {
        for (tape.values.items) |*v| if (v.t) |*t| t.deinit();
        for (tape.nodes.items) |n| switch (n.op) {
            .softmax_ce => |t| tape.gpa.free(t),
            else => {},
        };
        tape.values.clearRetainingCapacity();
        tape.nodes.clearRetainingCapacity();
    }

    /// Starts a new recording. Every id and `Grads` from before is stale.
    /// `policy` and `team` are kept.
    pub fn reset(tape: *Tape) void {
        tape.release();
        tape.sealed = false;
        tape.recording = newRecording();
    }

    /// Releases every pinned value. Parameters become uniquely owned again,
    /// which is what lets the optimizer write to them.
    pub fn deinit(tape: *Tape) void {
        tape.release();
        tape.values.deinit(tape.gpa);
        tape.nodes.deinit(tape.gpa);
        tape.* = undefined;
    }

    /// The position of `id` in this recording, or `error.InvalidId`.
    pub fn index(tape: *const Tape, id: ValueId) Error!u32 {
        if (id.recording != tape.recording or id.index >= tape.values.items.len) return error.InvalidId;
        return id.index;
    }

    /// Borrowed. Valid until `seal`, `reset` or `deinit`; see `exportValue`.
    pub fn value(tape: *const Tape, id: ValueId) Error!Tensor {
        const k = try tape.index(id);
        if (tape.sealed) return error.Sealed;
        return tape.values.items[k].t.?;
    }

    /// An owned handle that outlives the tape. Call before `seal`.
    pub fn exportValue(tape: *const Tape, id: ValueId) !Tensor {
        const t = try tape.value(id);
        if (tape.values.items[id.index].version != t.st.version) return error.Modified;
        return t.retain();
    }

    /// Ends the forward pass: releases every payload that no derivative
    /// reads (`rules.reads`). Nothing can be recorded or read
    /// afterwards, but `backward` and lowering still work.
    pub fn seal(tape: *Tape) Error!void {
        if (tape.sealed) return error.Sealed;
        const vals = tape.values.items;
        // Constants are tape-owned and lowering copies them, so they stay.
        // `version` doubles as the keep mark: released values need none.
        const unmarked = std.math.maxInt(u64);
        const mark = unmarked - 1;
        for (vals) |*v| {
            if (v.t.?.st.version != v.version) return error.Modified;
        }
        for (vals) |*v| v.version = if (v.constant) mark else unmarked;
        for (tape.nodes.items) |n| {
            const x = n.in[0];
            const y = n.in[1];
            const dx = vals[x].requires;
            const dy = n.op.isBinary() and vals[y].requires;
            const need = rules.reads(n.op, dx, dy);
            if (need.x) vals[x].version = mark;
            if (need.y) vals[y].version = mark;
            if (need.out) vals[n.out].version = mark;
        }
        for (vals) |*v| {
            if (v.version == mark) {
                v.version = v.t.?.st.version;
            } else {
                v.t.?.deinit();
                v.t = null;
            }
        }
        tape.sealed = true;
    }

    /// Registers an external tensor. `requires_grad` marks a trainable leaf.
    pub fn leaf(tape: *Tape, t: Tensor, requires_grad: bool) !ValueId {
        if (tape.sealed) return error.Sealed;
        var own = try t.retain();
        errdefer own.deinit();
        return tape.pushValue(own, requires_grad);
    }

    /// A tape-owned constant, e.g. the 1/n of a mean.
    pub fn constant(tape: *Tape, shape: []const usize, data: []const f32) !ValueId {
        if (tape.sealed) return error.Sealed;
        var own = try Tensor.from(tape.gpa, shape, data);
        errdefer own.deinit();
        const id = try tape.pushValue(own, false);
        tape.values.items[id.index].constant = true;
        return id;
    }

    pub fn add(tape: *Tape, a: ValueId, b: ValueId) !ValueId {
        return tape.binaryOp(.add, a, b);
    }
    pub fn sub(tape: *Tape, a: ValueId, b: ValueId) !ValueId {
        return tape.binaryOp(.sub, a, b);
    }
    pub fn mul(tape: *Tape, a: ValueId, b: ValueId) !ValueId {
        return tape.binaryOp(.mul, a, b);
    }
    pub fn neg(tape: *Tape, a: ValueId) !ValueId {
        return tape.unaryOp(.neg, a);
    }
    pub fn relu(tape: *Tape, a: ValueId) !ValueId {
        return tape.unaryOp(.relu, a);
    }
    pub fn tanh(tape: *Tape, a: ValueId) !ValueId {
        return tape.unaryOp(.tanh, a);
    }

    pub fn matmul(tape: *Tape, a: ValueId, b: ValueId) !ValueId {
        const sh = try cpu.matmulShape(try tape.value(a), try tape.value(b));
        return tape.apply(.matmul, a, b, &.{ sh.m, sh.n });
    }

    /// Sum of every element, as a rank-0 value.
    pub fn sum(tape: *Tape, a: ValueId) !ValueId {
        return tape.apply(.sum, a, a, &.{});
    }

    /// Mean of every element. Composite: sum, then multiply by 1/n.
    pub fn mean(tape: *Tape, a: ValueId) !ValueId {
        const n = try (try tape.value(a)).count();
        const s = try tape.sum(a);
        const k = try tape.constant(&.{}, &.{1.0 / @as(f32, @floatFromInt(@max(n, 1)))});
        return tape.mul(s, k);
    }

    /// Mean softmax cross-entropy of logits [batch, classes] against integer
    /// class targets. One fused node: no probability tensor is recorded.
    pub fn softmaxCrossEntropy(tape: *Tape, logits: ValueId, targets: []const u32) !ValueId {
        const own = try tape.gpa.dupe(u32, targets);
        errdefer tape.gpa.free(own);
        return tape.apply(.{ .softmax_ce = own }, logits, logits, &.{});
    }

    /// Quantize-dequantize for quantization-aware training. Forward applies
    /// the real rounding and clamp; backward is the straight-through
    /// estimator, zero where the input was clamped.
    pub fn fakeQuant(tape: *Tape, a: ValueId, p: quant.Params) !ValueId {
        const x = try tape.value(a);
        return tape.apply(.{ .fake_quant = p }, a, a, x.dims());
    }

    /// Softmax over the last axis. For a loss on class targets prefer
    /// `softmaxCrossEntropy`, which never forms the probabilities.
    pub fn softmax(tape: *Tape, a: ValueId) !ValueId {
        const x = try tape.value(a);
        if (x.l.rank == 0) return error.Shape;
        return tape.apply(.softmax, a, a, x.dims());
    }

    /// (x - mean) / sqrt(variance + eps) over the last axis. Multiply by a
    /// scale and add a shift for the usual affine layer (`nn.layers.LayerNorm`).
    pub fn layerNorm(tape: *Tape, a: ValueId, eps: f32) !ValueId {
        const x = try tape.value(a);
        if (x.l.rank == 0 or !(eps >= 0)) return error.Shape;
        return tape.apply(.{ .layer_norm = eps }, a, a, x.dims());
    }

    /// The recurrence h[t] = a[t] * h[t-1] + b[t] along the last axis, with
    /// h[-1] = h0: a state-space scan as one node. Both operands must have
    /// the same shape.
    pub fn scan(tape: *Tape, a: ValueId, b: ValueId, h0: f32) !ValueId {
        const x = try tape.value(a);
        const y = try tape.value(b);
        if (x.l.rank == 0 or !x.l.sameShape(y.l)) return error.Shape;
        return tape.apply(.{ .scan = h0 }, a, b, x.dims());
    }

    /// Cl(3,0) geometric product over a protected trailing axis of 8.
    pub fn geometric(tape: *Tape, a: ValueId, b: ValueId) !ValueId {
        const x = try tape.value(a);
        _ = try cpu.geometricCheck(x, try tape.value(b));
        return tape.apply(.geometric, a, b, x.dims());
    }

    /// Dense [batch,time,input] and [tap,input,output]. The singleton
    /// width is a view, so eager and planned execution share the Conv2D VJP.
    pub fn conv1d(tape: *Tape, x: ValueId, w: ValueId, options: @import("../ops/temporal.zig").Options) !ValueId {
        const a = (try tape.value(x)).l;
        const k = (try tape.value(w)).l;
        if (a.rank != 3 or k.rank != 3 or a.d[0] == 0 or a.d[2] != k.d[1]) return error.Shape;
        const o = try options.spatialOptions(k.d[0]);
        const input = try tape.reshape(x, &.{ a.d[0], a.d[1], 1, a.d[2] });
        const kernel = try tape.reshape(w, &.{ k.d[0], 1, k.d[1], k.d[2] });
        const y = try tape.conv2d(input, kernel, o);
        const shape = (try tape.value(y)).l;
        return tape.reshape(y, &.{ shape.d[0], shape.d[1], shape.d[3] });
    }

    /// Cross-correlation of images [n, h, w, ci] with filters
    /// [kh, kw, ci, co], giving [n, oh, ow, co]. Add a [co] value for a bias.
    pub fn conv2d(tape: *Tape, x: ValueId, w: ValueId, o: spatial.ConvOptions) !ValueId {
        const c = try spatial.Conv.init((try tape.value(x)).l, (try tape.value(w)).l, o);
        return tape.apply(.{ .conv2d = o }, x, w, &c.shape());
    }

    /// Normalizes the last axis by its mean and variance over every other
    /// element. Add `mul` and `add` nodes for scale and shift.
    pub fn batchNorm(tape: *Tape, a: ValueId, eps: f32) !ValueId {
        const x = try tape.value(a);
        if (x.l.rank < 2 or x.l.d[x.l.rank - 1] > norm.max_channels or try x.l.count() == 0) return error.Shape;
        return tape.apply(.{ .batch_norm = eps }, a, a, x.dims());
    }

    /// [2, c]: the means and variances `batchNorm` would use, for the
    /// running statistics of a model. Carries no gradient.
    pub fn batchMoments(tape: *Tape, a: ValueId) !ValueId {
        const x = try tape.value(a);
        if (x.l.rank < 2 or x.l.d[x.l.rank - 1] > norm.max_channels or try x.l.count() == 0) return error.Shape;
        return tape.apply(.batch_moments, a, a, &.{ 2, x.l.d[x.l.rank - 1] });
    }

    /// Max or average pooling of images [n, h, w, c].
    pub fn pool2d(tape: *Tape, a: ValueId, o: spatial.PoolOptions) !ValueId {
        const p = try spatial.Pool.init((try tape.value(a)).l, o);
        return tape.apply(.{ .pool2d = o }, a, a, &p.shape());
    }

    // Views share the parent's storage. Each records its own index map so
    // backward can scatter-add through it exactly once.

    pub fn permute2(tape: *Tape, a: ValueId, i: usize, j: usize) !ValueId {
        const x = try tape.value(a);
        return tape.pushView(a, try x.l.permute2(i, j), try (try Layout.dense(x.dims())).permute2(i, j));
    }
    pub fn slice(tape: *Tape, a: ValueId, axis: usize, start: usize, len: usize, step: isize) !ValueId {
        const x = try tape.value(a);
        return tape.pushView(a, try x.l.slice(axis, start, len, step), try (try Layout.dense(x.dims())).slice(axis, start, len, step));
    }
    pub fn reverse(tape: *Tape, a: ValueId, axis: usize) !ValueId {
        const x = try tape.value(a);
        return tape.pushView(a, try x.l.reverse(axis), try (try Layout.dense(x.dims())).reverse(axis));
    }
    pub fn reshape(tape: *Tape, a: ValueId, shape: []const usize) !ValueId {
        const x = try tape.value(a);
        return tape.pushView(a, try x.l.reshape(shape), try (try Layout.dense(x.dims())).reshape(shape));
    }
    pub fn broadcast(tape: *Tape, a: ValueId, shape: []const usize) !ValueId {
        const x = try tape.value(a);
        const target = try Layout.dense(shape);
        return tape.pushView(a, try x.l.expand(target), try (try Layout.dense(x.dims())).expand(target));
    }

    /// d(root)/d(everything reachable), root must hold exactly one element.
    pub fn backward(tape: *const Tape, gpa: A, root: ValueId) !Grads {
        if (try tape.values.items[try tape.index(root)].l.count() != 1) return error.Shape;
        return tape.backwardSeeded(gpa, root, &.{1});
    }

    /// Vector-Jacobian product with an explicit upstream cotangent, given
    /// as a dense buffer in the root's logical shape.
    pub fn backwardSeeded(tape: *const Tape, gpa: A, root: ValueId, seed: []const f32) !Grads {
        return tape.sweep(gpa, try tape.index(root), seed, null);
    }

    /// Gradients for `targets` only. Work is limited to paths that reach
    /// them, and intermediate gradients are freed as soon as they have been
    /// used. A null seed requires a scalar root. Either every gradient is
    /// returned or an error is.
    pub fn backwardTargets(tape: *const Tape, gpa: A, root: ValueId, seed: ?[]const f32, targets: []const ValueId) !Grads {
        const r = try tape.index(root);
        const vals = tape.values.items;
        if (seed == null and try vals[r].l.count() != 1) return error.Shape;
        if (targets.len == 0) return error.NoTargets;

        const marks = try gpa.alloc(Mark, vals.len);
        defer gpa.free(marks);
        @memset(marks, .{});
        for (targets) |id| {
            const k = try tape.index(id);
            if (!vals[k].requires) return error.Frozen;
            if (marks[k].target) return error.Duplicate;
            marks[k] = .{ .target = true, .path = true };
        }
        for (tape.nodes.items) |n| {
            if (marks[n.in[0]].path or marks[n.in[1]].path) marks[n.out].path = true;
        }
        marks[r].active = marks[r].path;
        var i = tape.nodes.items.len;
        while (i > 0) {
            i -= 1;
            const n = tape.nodes.items[i];
            if (!marks[n.out].active) continue;
            for (n.in) |s| if (marks[s].path) {
                marks[s].active = true;
            };
        }
        for (targets) |id| if (!marks[id.index].active) return error.Disconnected;
        return tape.sweep(gpa, r, seed orelse &.{1}, marks);
    }

    const Mark = struct { target: bool = false, path: bool = false, active: bool = false };

    /// The descending walk. Without `marks`, every value that requires a
    /// gradient gets one and keeps it.
    fn sweep(tape: *const Tape, gpa: A, r: u32, seed: []const f32, marks: ?[]const Mark) !Grads {
        const vals = tape.values.items;
        if (seed.len != try vals[r].l.count()) return error.Shape;
        // Verify every retained payload before touching any gradient.
        for (vals) |v| if (v.t) |t| {
            if (t.st.version != v.version) return error.Modified;
        };

        const bufs = try gpa.alloc(?[]f32, vals.len);
        @memset(bufs, null);
        var grads = Grads{ .gpa = gpa, .recording = tape.recording, .bufs = bufs };
        errdefer grads.deinit();
        if (!vals[r].requires) return grads;
        bufs[r] = try gpa.dupe(f32, seed);

        // Released payloads are never read; rules only need their layouts.
        var none = core.Storage{ .allocator = gpa, .data = &.{} };
        const operand = struct {
            fn of(v: Value, empty: *core.Storage) Tensor {
                return v.t orelse .{ .st = empty, .l = v.l };
            }
        }.of;
        const cx = rules.Context{ .scratch = gpa, .policy = tape.policy, .team = tape.team };

        var i = tape.nodes.items.len;
        while (i > 0) {
            i -= 1;
            const node = tape.nodes.items[i];
            if (marks) |m| if (!m[node.out].active) continue;
            const g: []const f32 = bufs[node.out] orelse continue;
            const slots: usize = if (node.op.isBinary()) 2 else 1;
            var dst: [2]?[]f32 = .{ null, null };
            for (0..slots) |s| {
                const id = node.in[s];
                if (!vals[id].requires) continue;
                if (marks) |m| if (!m[id].path) continue;
                if (bufs[id] == null) {
                    const z = try gpa.alloc(f32, try vals[id].l.count());
                    @memset(z, 0);
                    bufs[id] = z;
                }
                dst[s] = bufs[id];
            }
            try rules.pull(cx, node.op, operand(vals[node.in[0]], &none), operand(vals[node.in[1]], &none), operand(vals[node.out], &none), g, dst[0], dst[1]);
            if (marks) |m| if (!m[node.out].target) {
                gpa.free(bufs[node.out].?);
                bufs[node.out] = null;
            };
        }
        // A seeded root that was not asked for and has no producer node.
        if (marks) |m| for (bufs, m) |*b, mark| {
            if (!mark.target) if (b.*) |s| {
                gpa.free(s);
                b.* = null;
            };
        };
        return grads;
    }

    fn binaryOp(tape: *Tape, op: cpu.Binary, a: ValueId, b: ValueId) !ValueId {
        const p = try cpu.BinaryPlan.init(try tape.value(a), try tape.value(b));
        return tape.apply(.{ .binary = op }, a, b, p.out.dims());
    }

    fn unaryOp(tape: *Tape, op: cpu.Unary, a: ValueId) !ValueId {
        const x = try tape.value(a);
        return tape.apply(.{ .unary = op }, a, a, x.dims());
    }

    /// Evaluates one op into fresh dense storage and records it.
    fn apply(tape: *Tape, op: rules.Op, a: ValueId, b: ValueId, shape: []const usize) !ValueId {
        var out = try Tensor.zeros(tape.gpa, shape);
        errdefer out.deinit();
        try rules.eval(.{ .scratch = tape.gpa, .policy = tape.policy, .team = tape.team }, op, try tape.value(a), try tape.value(b), out.st.data);
        return tape.pushNode(op, .{ a, b }, out);
    }

    fn pushView(tape: *Tape, a: ValueId, l: Layout, map: Layout) !ValueId {
        var out = try (try tape.value(a)).view(l);
        errdefer out.deinit();
        return tape.pushNode(.{ .view = map }, .{ a, a }, out);
    }

    /// Takes ownership of `out` on success only. Every node is recorded, also
    /// those off every gradient path: a lowered program replays the forward.
    fn pushNode(tape: *Tape, op: rules.Op, in: [2]ValueId, out: Tensor) !ValueId {
        const a = try tape.index(in[0]);
        const b = try tape.index(in[1]);
        const vals = tape.values.items;
        const requires = vals[a].requires or vals[b].requires;
        try tape.nodes.ensureUnusedCapacity(tape.gpa, 1);
        const id = try tape.pushValue(out, requires);
        tape.nodes.appendAssumeCapacity(.{ .op = op, .in = .{ a, b }, .out = id.index });
        return id;
    }

    fn pushValue(tape: *Tape, t: Tensor, requires: bool) !ValueId {
        const n = std.math.cast(u32, tape.values.items.len) orelse return error.Overflow;
        try tape.values.append(tape.gpa, .{ .l = t.l, .t = t, .version = t.st.version, .requires = requires });
        return .{ .recording = tape.recording, .index = n };
    }
};

comptime {
    // Every tape operation must have a semantic registry entry.
    for (@typeInfo(cpu.Binary).@"enum".field_names ++ @typeInfo(cpu.Unary).@"enum".field_names) |name| {
        if (!@hasField(schema.OpId, name)) @compileError("kernel without schema entry: " ++ name);
    }
}

const T = std.testing;
const alloc = T.allocator;

test "audit 8.3 trace: reverse, multiply, doubled fan-in, sum" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer x.deinit();
    var b = try Tensor.from(alloc, &.{3}, &.{ 10, 20, 30 });
    defer b.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const v0 = try tape.leaf(x, true);
    const v1 = try tape.leaf(b, true);
    const v2 = try tape.reverse(v0, 1);
    const v3 = try tape.mul(v2, v1);
    const v4 = try tape.add(v3, v3);
    const v5 = try tape.sum(v4);
    try T.expectEqualSlices(f32, &.{ 30, 40, 30, 60, 100, 120 }, (try tape.value(v3)).st.data);
    try T.expectEqual(@as(f32, 760), try (try tape.value(v5)).get(0));
    var g = try tape.backward(alloc, v5);
    defer g.deinit();
    try T.expectEqualSlices(f32, &.{ 18, 14, 10 }, g.get(v1).?);
    try T.expectEqualSlices(f32, &.{ 60, 40, 20, 60, 40, 20 }, g.get(v0).?);
    // The view's own gradient is in view coordinates: reversed once, not twice.
    try T.expectEqualSlices(f32, &.{ 20, 40, 60, 20, 40, 60 }, g.get(v2).?);
}

test "forward identity: backward differentiates the evaluation that ran" {
    var x = try Tensor.from(alloc, &.{}, &.{2});
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{}, &.{3});
    defer y.deinit();
    var tape = Tape.init(alloc);
    const vx = try tape.leaf(x, true);
    const vy = try tape.leaf(y, true);
    const f = try tape.mul(vx, vy);
    // The audit's probe: a checked write between forward and backward is refused.
    try T.expectError(error.Shared, x.set(0, 7));
    {
        var g = try tape.backward(alloc, f);
        defer g.deinit();
        try T.expectEqual(@as(f32, 2), g.get(vy).?[0]);
        try T.expectEqual(@as(f32, 3), g.get(vx).?[0]);
    }
    // A sanctioned write that got past the uniqueness rule is caught by version.
    try x.st.bump();
    try T.expectError(error.Modified, tape.backward(alloc, f));
    tape.deinit();
    try x.set(0, 7); // unique again once the tape lets go
}

test "tiny view of a large parent gets a tiny gradient" {
    var x = try Tensor.zeros(alloc, &.{1 << 20});
    defer x.deinit();
    {
        // Parent frozen: nothing parent-sized is ever allocated.
        var tape = Tape.init(alloc);
        defer tape.deinit();
        const p = try tape.leaf(x, false);
        const v = try tape.slice(p, 0, 0, 2, 1);
        const w = try tape.leaf(try tape.value(v), true);
        const s = try tape.add(w, w);
        var g = try tape.backwardSeeded(alloc, s, &.{ 3, 4 });
        defer g.deinit();
        try T.expectEqualSlices(f32, &.{ 6, 8 }, g.get(w).?);
        try T.expect(g.get(p) == null);
        try T.expectEqual(@as(usize, 16), g.bytes());
    }
    {
        // Parent trainable: exactly one parent gradient, scattered once.
        var tape = Tape.init(alloc);
        defer tape.deinit();
        const p = try tape.leaf(x, true);
        const v = try tape.slice(p, 0, 0, 2, 1);
        const s = try tape.add(v, v);
        var g = try tape.backwardSeeded(alloc, s, &.{ 3, 4 });
        defer g.deinit();
        try T.expectEqualSlices(f32, &.{ 6, 8 }, g.get(v).?);
        try T.expectEqualSlices(f32, &.{ 6, 8, 0 }, g.get(p).?[0..3]);
        try T.expectEqual(@as(usize, (1 << 20) * 4 + 16), g.bytes());
    }
}

test "frozen weight is still read, but receives no gradient" {
    var x = try Tensor.from(alloc, &.{2}, &.{ 1, 2 });
    defer x.deinit();
    var w = try Tensor.from(alloc, &.{2}, &.{ 5, 7 });
    defer w.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const vx = try tape.leaf(x, true);
    const vw = try tape.leaf(w, false);
    const z = try tape.sum(try tape.mul(vx, vw));
    var g = try tape.backward(alloc, z);
    defer g.deinit();
    try T.expectEqualSlices(f32, &.{ 5, 7 }, g.get(vx).?);
    try T.expect(g.get(vw) == null);
}

test "diamond and repeated operand" {
    var x = try Tensor.from(alloc, &.{2}, &.{ 3, -2 });
    defer x.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const vx = try tape.leaf(x, true);
    const sq = try tape.mul(vx, vx); // x^2
    const a = try tape.neg(sq);
    const b = try tape.mul(sq, vx); // x^3
    const z = try tape.sum(try tape.add(a, b)); // x^3 - x^2
    var g = try tape.backward(alloc, z);
    defer g.deinit();
    // 3x^2 - 2x
    try T.expectEqualSlices(f32, &.{ 27 - 6, 12 + 4 }, g.get(vx).?);
}

test "add pullback never loads operand payloads" {
    // Review 2.5: poison the saved data behind the tape's back. Addition's
    // derivative needs shapes only, so the gradient must stay finite.
    var x = try Tensor.from(alloc, &.{ 2, 1 }, &.{ 1, 2 });
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{3}, &.{ 1, 2, 3 });
    defer y.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const vx = try tape.leaf(x, true);
    const vy = try tape.leaf(y, true);
    const s = try tape.sub(try tape.add(vx, vy), vy);
    @memset(x.st.data, std.math.nan(f32));
    @memset(y.st.data, std.math.nan(f32));
    var g = try tape.backwardSeeded(alloc, s, &.{ 1, 1, 1, 1, 1, 1 });
    defer g.deinit();
    try T.expectEqualSlices(f32, &.{ 3, 3 }, g.get(vx).?);
    try T.expectEqualSlices(f32, &.{ 0, 0, 0 }, g.get(vy).?);
}

test "strided upstream path: gradient through permute, stepped slice, broadcast" {
    var x = try Tensor.from(alloc, &.{ 2, 4 }, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    defer x.deinit();
    var c = try Tensor.from(alloc, &.{ 2, 1 }, &.{ 10, 100 });
    defer c.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const vx = try tape.leaf(x, true);
    const vc = try tape.leaf(c, true);
    const t = try tape.permute2(vx, 0, 1); // [4,2]
    const s = try tape.slice(t, 0, 3, 2, -2); // rows 3 and 1 -> [2,2]: [[4,8],[2,6]]
    const bc = try tape.broadcast(vc, &.{ 2, 2 }); // [[10,10],[100,100]]
    const z = try tape.sum(try tape.mul(s, bc));
    try T.expectEqual(@as(f32, 40 + 80 + 200 + 600), try (try tape.value(z)).get(0));
    var g = try tape.backward(alloc, z);
    defer g.deinit();
    try T.expectEqualSlices(f32, &.{ 0, 100, 0, 10, 0, 100, 0, 10 }, g.get(vx).?);
    try T.expectEqualSlices(f32, &.{ 12, 8 }, g.get(vc).?);
}

test "empty tensors flow through forward and backward" {
    var e = try Tensor.zeros(alloc, &.{ 0, 3 });
    defer e.deinit();
    var b = try Tensor.from(alloc, &.{ 1, 3 }, &.{ 1, 2, 3 });
    defer b.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const ve = try tape.leaf(e, true);
    const vb = try tape.leaf(b, true);
    const z = try tape.sum(try tape.mul(ve, vb));
    try T.expectEqual(@as(f32, 0), try (try tape.value(z)).get(0));
    var g = try tape.backward(alloc, z);
    defer g.deinit();
    try T.expectEqual(@as(usize, 0), g.get(ve).?.len);
    try T.expectEqualSlices(f32, &.{ 0, 0, 0 }, g.get(vb).?); // empty reduction identity
}

// Centered differences against every op the tape exposes.
const Builder = *const fn (*Tape, []const ValueId) anyerror!ValueId;

fn evalLoss(build: Builder, leaves: []const Tensor) !f64 {
    var tape = Tape.init(alloc);
    defer tape.deinit();
    var ids: [4]ValueId = undefined;
    for (leaves, 0..) |t, i| ids[i] = try tape.leaf(t, false);
    const root = try build(&tape, ids[0..leaves.len]);
    return try (try tape.value(root)).get(0);
}

fn checkGradients(build: Builder, leaves: []const Tensor, h: f32, tol: f64) !void {
    var analytic: [4][]f32 = undefined;
    var filled: usize = 0;
    defer for (analytic[0..filled]) |s| alloc.free(s);
    {
        var tape = Tape.init(alloc);
        defer tape.deinit();
        var ids: [4]ValueId = undefined;
        for (leaves, 0..) |t, i| ids[i] = try tape.leaf(t, true);
        const root = try build(&tape, ids[0..leaves.len]);
        var g = try tape.backward(alloc, root);
        defer g.deinit();
        for (leaves, 0..) |_, i| {
            analytic[i] = try alloc.dupe(f32, g.get(ids[i]).?);
            filled += 1;
        }
    }
    for (leaves, 0..) |t, i| for (analytic[i], 0..) |an, j| {
        const old = try t.get(j);
        try t.set(j, old + h);
        const up = try evalLoss(build, leaves);
        try t.set(j, old - h);
        const dn = try evalLoss(build, leaves);
        try t.set(j, old);
        try T.expectApproxEqAbs(@as(f64, an), (up - dn) / (2 * @as(f64, h)), tol);
    };
}

fn mlpGraph(tape: *Tape, v: []const ValueId) !ValueId {
    // v = { X[3,2], W[2,4], b[4], target[3,4] }
    const xr = try tape.reverse(v[0], 0); // noncontiguous input
    const hid = try tape.tanh(try tape.add(try tape.matmul(xr, v[1]), v[2]));
    const err = try tape.sub(hid, v[3]);
    return tape.mean(try tape.mul(err, err));
}

test "finite differences: matmul, bias broadcast, tanh, mse on a reversed input" {
    var x = try Tensor.from(alloc, &.{ 3, 2 }, &.{ 0.5, -1, 0.25, 0.75, -0.5, 1.5 });
    defer x.deinit();
    var w = try Tensor.from(alloc, &.{ 2, 4 }, &.{ 0.25, -0.5, 0.75, 0.125, -0.25, 0.5, 0.375, -0.625 });
    defer w.deinit();
    var b = try Tensor.from(alloc, &.{4}, &.{ 0.125, -0.25, 0.0625, 0.5 });
    defer b.deinit();
    var t = try Tensor.from(alloc, &.{ 3, 4 }, &.{ 0.5, 0, -0.5, 0.25, 0.125, -0.25, 0.75, 0, -0.125, 0.5, 0.25, -0.75 });
    defer t.deinit();
    try checkGradients(mlpGraph, &.{ x, w, b, t }, 1.0 / 128.0, 2e-3);
}

fn reluGraph(tape: *Tape, v: []const ValueId) !ValueId {
    const tr = try tape.permute2(v[0], 0, 1);
    const act = try tape.relu(try tape.sub(tr, v[1]));
    return tape.sum(try tape.mul(act, try tape.neg(act)));
}

test "finite differences: relu, neg, transpose away from the kink" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, -2, 3, -4, 5, -6 });
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{2}, &.{ 0.5, -0.5 });
    defer y.deinit();
    try checkGradients(reluGraph, &.{ x, y }, 1.0 / 64.0, 1e-3);
}

fn cliffordGraph(tape: *Tape, v: []const ValueId) !ValueId {
    const ab = try tape.geometric(v[0], v[1]);
    const sq = try tape.geometric(ab, ab); // same value in both slots
    return tape.sum(try tape.mul(sq, v[2]));
}

test "structured-op gate: geometric product differentiates through the tape" {
    var a = try Tensor.zeros(alloc, &.{ 2, 8 });
    defer a.deinit();
    var b = try Tensor.zeros(alloc, &.{ 2, 8 });
    defer b.deinit();
    var wgt = try Tensor.zeros(alloc, &.{ 2, 8 });
    defer wgt.deinit();
    for (0..16) |i| {
        try a.set(i, @as(f32, @floatFromInt(i % 5)) * 0.25 - 0.5);
        try b.set(i, @as(f32, @floatFromInt((i * 3) % 7)) * 0.125 - 0.375);
        try wgt.set(i, @as(f32, @floatFromInt((i * 5) % 4)) * 0.5 - 0.75);
    }
    try checkGradients(cliffordGraph, &.{ a, b, wgt }, 1.0 / 64.0, 2e-3);
    var bad = try Tensor.zeros(alloc, &.{ 2, 4 });
    defer bad.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const vb = try tape.leaf(bad, true);
    try T.expectError(error.Shape, tape.geometric(vb, vb));
}

fn ceGraph(tape: *Tape, v: []const ValueId) !ValueId {
    const logits = try tape.add(try tape.matmul(try tape.permute2(v[0], 0, 1), v[1]), v[2]);
    return tape.softmaxCrossEntropy(logits, &.{ 2, 0, 1 });
}

test "finite differences: softmax cross-entropy through a linear layer" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 0.5, -1, 0.25, 0.75, -0.5, 1.5 }); // used transposed: [3,2]
    defer x.deinit();
    var w = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 0.25, -0.5, 0.75, 0.125, -0.25, 0.5 });
    defer w.deinit();
    var b = try Tensor.from(alloc, &.{3}, &.{ 0.125, -0.25, 0.0625 });
    defer b.deinit();
    try checkGradients(ceGraph, &.{ x, w, b }, 1.0 / 128.0, 2e-3);
}

test "fake-quant node: real rounding forward, masked straight-through backward" {
    var x = try Tensor.from(alloc, &.{4}, &.{ -100, 0.3, 0.74, 100 });
    defer x.deinit();
    var w = try Tensor.from(alloc, &.{4}, &.{ 1, 2, 3, 4 });
    defer w.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const vx = try tape.leaf(x, true);
    const q = try tape.fakeQuant(try tape.reverse(vx, 0), .{ .scale = 0.5 }); // strided input
    try T.expectEqualSlices(f32, &.{ 63.5, 0.5, 0.5, -64 }, (try tape.value(q)).st.data);
    const z = try tape.sum(try tape.mul(q, try tape.leaf(w, false)));
    var g = try tape.backward(alloc, z);
    defer g.deinit();
    // Clamped ends get no gradient; the middle two pass w through, un-reversed.
    try T.expectEqualSlices(f32, &.{ 0, 3, 2, 0 }, g.get(vx).?);
}

fn lossLifecycle(a: A) !void {
    var x = try Tensor.from(a, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
    defer x.deinit();
    var tape = Tape.init(a);
    defer tape.deinit();
    const vx = try tape.leaf(x, true);
    const q = try tape.fakeQuant(try tape.permute2(vx, 0, 1), .{ .scale = 0.25 });
    const z = try tape.softmaxCrossEntropy(q, &.{ 1, 0 });
    var g = try tape.backward(a, z);
    defer g.deinit();
}

test "loss and quantizer nodes unwind on allocation failure" {
    try T.checkAllAllocationFailures(alloc, lossLifecycle, .{});
}

fn lifecycleFast(a: A) !void {
    return lifecycleWith(a, .fma_allowed);
}
fn lifecycle(a: A) !void {
    return lifecycleWith(a, .strict);
}
fn lifecycleWith(a: A, policy: schema.NumericPolicy) !void {
    var x = try Tensor.from(a, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
    defer x.deinit();
    var tape = Tape.init(a);
    defer tape.deinit();
    tape.policy = policy;
    const vx = try tape.leaf(x, true);
    const t = try tape.permute2(vx, 0, 1);
    const m = try tape.matmul(vx, t);
    const z = try tape.mean(try tape.tanh(try tape.add(m, vx)));
    var g = try tape.backward(a, z);
    defer g.deinit();
}

test "every allocation failure in record and backward unwinds cleanly" {
    try T.checkAllAllocationFailures(alloc, lifecycle, .{});
    try T.checkAllAllocationFailures(alloc, lifecycleFast, .{});
}

test "fma_allowed policy matches strict gradients to rounding" {
    var x = try Tensor.zeros(alloc, &.{ 5, 7 });
    defer x.deinit();
    var w = try Tensor.zeros(alloc, &.{ 7, 7 });
    defer w.deinit();
    for (0..35) |i| try x.set(i, @as(f32, @floatFromInt(i % 9)) * 0.125 - 0.5);
    for (0..49) |i| try w.set(i, @as(f32, @floatFromInt((i * 5) % 11)) * 0.0625 - 0.25);
    var ref: [2][49]f32 = undefined;
    for ([_]schema.NumericPolicy{ .strict, .fma_allowed }, 0..) |policy, k| {
        var tape = Tape.init(alloc);
        defer tape.deinit();
        tape.policy = policy;
        const vx = try tape.leaf(x, false);
        const vw = try tape.leaf(w, true);
        const wt = try tape.permute2(vw, 0, 1); // strided operand
        const h = try tape.tanh(try tape.matmul(vx, wt));
        const z = try tape.mean(try tape.matmul(try tape.matmul(h, vw), vw)); // w used three times
        var g = try tape.backward(alloc, z);
        defer g.deinit();
        @memcpy(&ref[k], g.get(vw).?);
    }
    for (ref[0], ref[1]) |s, f| try T.expectApproxEqAbs(s, f, 1e-5);
}

test "stale and foreign ids are rejected, and reset reuses the tape" {
    var x = try Tensor.from(alloc, &.{2}, &.{ 1, 2 });
    defer x.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    var other = Tape.init(alloc);
    defer other.deinit();
    const a = try tape.leaf(x, true);
    const b = try other.leaf(x, true);
    try T.expectError(error.InvalidId, tape.value(b));
    try T.expectError(error.InvalidId, tape.add(a, b));
    var old = try tape.backwardSeeded(alloc, a, &.{ 1, 1 });
    defer old.deinit();
    try T.expect(old.get(b) == null);
    other.reset();
    try T.expectError(error.InvalidId, other.value(b));
    tape.reset();
    other.reset();
    try x.set(0, 5); // no tape holds it any more
    try T.expectError(error.InvalidId, tape.sum(a));
    const c = try tape.leaf(x, true);
    try T.expect(old.get(c) == null);
    var new = try tape.backwardSeeded(alloc, c, &.{ 1, 1 });
    defer new.deinit();
    try T.expectError(error.InvalidId, old.add(&new));
}

test "partial targets and accumulation, on the audit trace" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer x.deinit();
    var b = try Tensor.from(alloc, &.{3}, &.{ 10, 20, 30 });
    defer b.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const vx = try tape.leaf(x, true);
    const vb = try tape.leaf(b, true);
    const v = try tape.reverse(vx, 1);
    const p = try tape.mul(v, vb);
    const loss = try tape.sum(try tape.add(p, p));
    var all = try tape.backwardTargets(alloc, loss, null, &.{ vx, vb, v, p });
    defer all.deinit();
    try T.expectEqualSlices(f32, &.{ 2, 2, 2, 2, 2, 2 }, all.get(p).?);
    try T.expectEqualSlices(f32, &.{ 20, 40, 60, 20, 40, 60 }, all.get(v).?);
    try T.expectEqualSlices(f32, &.{ 60, 40, 20, 60, 40, 20 }, all.get(vx).?);
    try T.expectEqualSlices(f32, &.{ 18, 14, 10 }, all.get(vb).?);

    var only = try tape.backwardTargets(alloc, loss, null, &.{vb});
    defer only.deinit();
    try T.expectEqual(@as(usize, 3 * @sizeOf(f32)), only.bytes()); // nothing else retained
    try T.expect(only.get(vx) == null and only.get(p) == null);
    var again = try tape.backwardTargets(alloc, loss, null, &.{vb});
    defer again.deinit();
    try only.add(&again);
    try T.expectEqualSlices(f32, &.{ 36, 28, 20 }, only.get(vb).?);
    try T.expectError(error.Shape, only.add(&all));
    try T.expectEqualSlices(f32, &.{ 36, 28, 20 }, only.get(vb).?);
}

test "target errors, and a root that is its own target" {
    var x = try Tensor.from(alloc, &.{}, &.{2});
    defer x.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const a = try tape.leaf(x, true);
    const frozen = try tape.leaf(x, false);
    const stray = try tape.leaf(x, true);
    const l = try tape.mul(a, frozen);
    try T.expectError(error.NoTargets, tape.backwardTargets(alloc, l, null, &.{}));
    try T.expectError(error.Frozen, tape.backwardTargets(alloc, l, null, &.{frozen}));
    try T.expectError(error.Duplicate, tape.backwardTargets(alloc, l, null, &.{ a, a }));
    try T.expectError(error.Disconnected, tape.backwardTargets(alloc, l, null, &.{stray}));
    var g = try tape.backwardTargets(alloc, a, &.{7}, &.{a});
    defer g.deinit();
    try T.expectEqualSlices(f32, &.{7}, g.get(a).?);
}

test "seal releases what no derivative reads and keeps the rest pinned" {
    var x = try Tensor.from(alloc, &.{}, &.{2});
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{}, &.{3});
    defer y.deinit();
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const a = try tape.leaf(x, true);
    const b = try tape.leaf(y, false);
    const l = try tape.mul(a, b);
    var out = try tape.exportValue(l);
    defer out.deinit();
    try tape.seal();
    try T.expectError(error.Sealed, tape.value(l));
    try T.expectError(error.Sealed, tape.leaf(x, true));
    try T.expectError(error.Sealed, tape.seal());
    // d(ab)/da reads b only: x is free again, y is still pinned.
    try x.set(0, 7);
    try T.expectError(error.Shared, y.set(0, 7));
    var g = try tape.backwardTargets(alloc, l, null, &.{a});
    defer g.deinit();
    try T.expectEqualSlices(f32, &.{3}, g.get(a).?);
    try y.st.bump();
    try T.expectError(error.Modified, tape.backward(alloc, l));
    try T.expectEqual(@as(f32, 6), try out.get(0));
}

/// Seal and target-only backward over every kind of saved payload.
fn sealedGraph(a: A, policy: schema.NumericPolicy, seal: bool) !Grads {
    var x = try Tensor.from(a, &.{ 2, 8 }, &.{ 0.5, -1, 0.25, 0.75, -0.5, 1.5, -0.75, 0.125, 1, -0.25, 0.5, -1.5, 0.375, 0.625, -0.125, 0.875 });
    defer x.deinit();
    var tape = Tape.init(a);
    defer tape.deinit();
    tape.policy = policy;
    const v = try tape.leaf(x, true);
    const q = try tape.fakeQuant(try tape.geometric(v, v), .{ .scale = 0.125 });
    const h = try tape.relu(try tape.matmul(try tape.tanh(q), try tape.permute2(v, 0, 1)));
    const m = try tape.mul(h, try tape.neg(try tape.add(h, h)));
    const l = try tape.add(try tape.mean(m), try tape.softmaxCrossEntropy(m, &.{ 1, 0 }));
    if (seal) try tape.seal();
    var g = try tape.backwardTargets(a, l, null, &.{v});
    // Only `v` keeps a buffer, so index 0 identifies it for the caller.
    g.recording = 0;
    return g;
}

test "sealing changes no gradient, and unwinds on every allocation failure" {
    const v = ValueId{ .recording = 0, .index = 0 };
    for ([_]schema.NumericPolicy{ .strict, .fma_allowed }) |policy| {
        var open_tape = try sealedGraph(alloc, policy, false);
        defer open_tape.deinit();
        var sealed = try sealedGraph(alloc, policy, true);
        defer sealed.deinit();
        try T.expectEqualSlices(f32, open_tape.get(v).?, sealed.get(v).?);
    }
    const run = struct {
        fn f(a: A) !void {
            var g = try sealedGraph(a, .strict, true);
            g.deinit();
        }
    }.f;
    try T.checkAllAllocationFailures(alloc, run, .{});
}

fn rowsGraph(tape: *Tape, v: []const ValueId) !ValueId {
    // v = { x[2,3], gain[3], w[3,2] }: strided input, then both row maps.
    const n = try tape.mul(try tape.layerNorm(try tape.reverse(v[0], 1), 1e-5), v[1]);
    const p = try tape.softmax(try tape.permute2(try tape.matmul(n, v[2]), 0, 1));
    return tape.sum(try tape.mul(p, try tape.tanh(try tape.slice(v[2], 0, 2, 2, -1))));
}

test "finite differences: layer norm and softmax over strided inputs" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 0.5, -1, 0.25, 0.75, -0.5, 1.5 });
    defer x.deinit();
    var gain = try Tensor.from(alloc, &.{3}, &.{ 1.5, -0.5, 0.75 });
    defer gain.deinit();
    var w = try Tensor.from(alloc, &.{ 3, 2 }, &.{ 0.25, -0.5, 0.75, 0.125, -0.25, 0.5 });
    defer w.deinit();
    try checkGradients(rowsGraph, &.{ x, gain, w }, 1.0 / 256.0, 2e-3);
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const s = try tape.sum(try tape.leaf(x, true));
    try T.expectError(error.Shape, tape.softmax(s));
    try T.expectError(error.Shape, tape.layerNorm(s, 1e-5));
}

fn scanGraph(tape: *Tape, v: []const ValueId) !ValueId {
    // v = { a[2,4], b[2,4], w[2,4] }; the second scan has one value in both slots.
    const h = try tape.scan(try tape.reverse(v[0], 1), v[1], 0.5);
    const hh = try tape.scan(h, h, 0);
    return tape.sum(try tape.mul(try tape.add(h, hh), v[2]));
}

test "finite differences: scan as a tape node" {
    var a = try Tensor.from(alloc, &.{ 2, 4 }, &.{ 0.5, -0.25, 0.75, 0.9, -0.6, 0.3, 0.8, -0.4 });
    defer a.deinit();
    var b = try Tensor.from(alloc, &.{ 2, 4 }, &.{ 1, -0.5, 0.25, 0.75, -1, 0.5, 0.125, -0.25 });
    defer b.deinit();
    var w = try Tensor.from(alloc, &.{ 2, 4 }, &.{ 0.25, 0.5, -0.75, 1, -0.5, 0.75, 0.25, -1 });
    defer w.deinit();
    try checkGradients(scanGraph, &.{ a, b, w }, 1.0 / 256.0, 2e-3);
    var tape = Tape.init(alloc);
    defer tape.deinit();
    const va = try tape.leaf(a, true);
    try T.expectError(error.Shape, tape.scan(va, try tape.reshape(va, &.{ 4, 2 }), 0));
}
