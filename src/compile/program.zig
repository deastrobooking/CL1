//! Lowers a recorded tape into an immutable program: one joint forward and
//! backward schedule over one preplanned workspace. The tape can be destroyed
//! afterwards.
//!
//! This is where three guides meet the unified engine:
//!   06  joint schedule, seed, explicit gradient zeroing, partial targets
//!   03  lifetimes derived from the schedule, never supplied by hand
//!   04  dead-code elimination; matmul + bias (+ relu) and mul + add fusion
//! Placement and its independent verifier are memory/plan.zig. Derivative
//! rules are autograd/rules.zig, the same ones the eager tape runs.
//!
//! Under either policy a program's results equal the eager tape's bit for
//! bit: fusion removes buffers and passes, never a rounding step.
const std = @import("std");
const core = @import("../core/tensor.zig");
const cpu = @import("../ops/cpu.zig");
const gemm = @import("../ops/gemm.zig");
const spatial = @import("../ops/spatial.zig");
const schema = @import("../ops/schema.zig");
const memory = @import("../memory/plan.zig");
const autograd = @import("../autograd/tape.zig");
const rules = @import("../autograd/rules.zig");

const A = std.mem.Allocator;
const Layout = core.Layout;
const Tape = autograd.Tape;
const ValueId = autograd.ValueId;

pub const Error = error{ BadTarget, Duplicate, Disconnected, NotScalar, NotContiguous, NoRoot };

/// Workspace alignment of every planned buffer, in bytes.
pub const alignment = 64;

pub const Options = struct {
    /// Scalar to differentiate. Null lowers a forward-only program.
    loss: ?ValueId = null,
    /// Trainable leaves that need gradients. Only paths to these are
    /// differentiated; parameter order here is optimizer slot order.
    targets: []const ValueId = &.{},
    /// Values that must survive the run so they can be read.
    outputs: []const ValueId = &.{},
    /// Fold bias and relu into matmul, and an add into the mul before it.
    fusion: bool = true,
};

pub const Kind = enum {
    /// Not reachable from the loss or an output.
    dead,
    /// Bound to a caller's tensor.
    leaf,
    constant,
    computed,
    /// Another layout over its root's buffer.
    view,
    /// Folded into a fused matmul: never materialized.
    elided,
};

pub const Value = struct {
    kind: Kind = .dead,
    /// Value whose buffer holds the bytes (itself unless a view).
    root: u32 = 0,
    /// This value's layout relative to the root buffer.
    l: Layout = .{},
    count: usize = 0,
    /// Constant payload.
    data: []const f32 = &.{},
    /// Workspace offsets in f32 elements.
    primal_at: ?usize = null,
    grad_at: ?usize = null,
    target: bool = false,
    output: bool = false,
};

pub const Node = struct {
    op: rules.Op,
    in: [2]u32,
    out: u32,
};

/// The derived lifetime of one planned buffer, in instruction steps.
pub const Lifetime = struct {
    value: u32,
    grad: bool,
    /// The pooling winners of node `value`, not a value's payload.
    winners: bool = false,
    birth: u32,
    /// Exclusive: the bytes may be reused from this step on.
    end: u32,
};

pub const Instr = union(enum) {
    eval: u32,
    /// matmul `node`, then add the dense row `bias`, then optionally relu,
    /// all in the last kernel pass, writing straight into value `out`.
    fused: struct { node: u32, bias: u32, relu: bool, out: u32 },
    /// mul `node`, plus `addend`, in one pass into value `out`.
    mul_add: struct { node: u32, addend: u32, out: u32 },
    zero: u32,
    seed: u32,
    pull: u32,
    /// conv2d, channel bias, 2x2 max pooling and ReLU into `out`.
    conv_pool: ConvPool,
    /// The filter and bias gradients of one `conv_pool`.
    conv_pool_pull: ConvPool,
};

/// `node` is the convolution; `bias` and `out` are values.
pub const ConvPool = struct { node: u32, bias: u32, out: u32 };

pub const Program = struct {
    arena: std.heap.ArenaAllocator,
    policy: schema.NumericPolicy,
    loss: ?u32,
    /// The recording the program was lowered from; ids are checked against it.
    recording: u64,
    values: []Value,
    nodes: []Node,
    code: []Instr,
    /// The instructions before the backward pass: `code[0..forward]`.
    forward: usize,
    lifetimes: []Lifetime,
    /// Per node: where a `conv_pool` keeps its one byte per pooled element,
    /// in f32 elements of the workspace. Null without a backward pass.
    winners_at: []?usize,
    targets: []u32,
    /// f32 elements a session must provide: planned buffers, then scratch.
    workspace_len: usize,
    scratch_at: usize,
    /// Bytes of planned buffers, and the live-sum bound they were packed against.
    peak_bytes: usize,
    lower_bound_bytes: usize,
    fused: usize,

    pub fn deinit(p: *Program) void {
        p.arena.deinit();
        p.* = undefined;
    }

    /// The position of a recorded value, or `error.InvalidId`.
    pub fn index(p: *const Program, id: ValueId) error{InvalidId}!u32 {
        if (id.recording != p.recording or id.index >= p.values.len) return error.InvalidId;
        return id.index;
    }

    pub fn lower(gpa: A, tape: *const Tape, opts: Options) !Program {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var tmp = std.heap.ArenaAllocator.init(gpa);
        defer tmp.deinit();
        const t = tmp.allocator();

        const tv = tape.values.items;
        const tn = tape.nodes.items;
        const values = try a.alloc(Value, tv.len);
        @memset(values, .{});
        const nodes = try a.alloc(Node, tn.len);
        const producer = try t.alloc(?u32, tv.len);
        @memset(producer, null);
        for (tn, nodes, 0..) |n, *dst, i| {
            dst.* = .{ .op = n.op, .in = n.in, .out = n.out };
            if (n.op == .softmax_ce) dst.op = .{ .softmax_ce = try a.dupe(u32, n.op.softmax_ce) };
            producer[n.out] = @intCast(i);
        }

        // Roots, then everything they depend on.
        const live = try t.alloc(bool, tv.len);
        @memset(live, false);
        var loss: ?u32 = null;
        if (opts.loss) |id| {
            loss = try tape.index(id);
            if (try tv[loss.?].l.count() != 1) return error.NotScalar;
            live[loss.?] = true;
            values[loss.?].output = true;
        } else if (opts.outputs.len == 0 or opts.targets.len != 0) return error.NoRoot;
        for (opts.outputs) |id| {
            const k = try tape.index(id);
            live[k] = true;
            values[k].output = true;
        }
        var i = tn.len;
        while (i > 0) {
            i -= 1;
            if (!live[tn[i].out]) continue;
            for (tn[i].in) |s| live[s] = true;
        }

        // Partial targets: `path` is "depends on a target", `active` is
        // "the loss depends on it through such a path".
        const targets = try a.alloc(u32, opts.targets.len);
        const path = try t.alloc(bool, tv.len);
        @memset(path, false);
        for (opts.targets, targets) |id, *slot| {
            const k = try tape.index(id);
            if (!live[k] or !tv[k].requires or tv[k].constant or producer[k] != null) return error.BadTarget;
            if (values[k].target) return error.Duplicate;
            values[k].target = true;
            path[k] = true;
            slot.* = k;
        }
        for (tn) |n| {
            if (path[n.in[0]] or path[n.in[1]]) path[n.out] = true;
        }
        const active = try t.alloc(bool, tv.len);
        @memset(active, false);
        if (loss) |l| active[l] = path[l];
        i = tn.len;
        while (i > 0) {
            i -= 1;
            if (!active[tn[i].out]) continue;
            for (tn[i].in) |s| if (path[s]) {
                active[s] = true;
            };
        }
        for (targets) |k| if (!active[k]) return error.Disconnected;

        // Where each value's bytes live.
        for (values, tv, 0..) |*v, src, k| {
            if (!live[k]) continue;
            v.root = @intCast(k);
            v.count = try src.l.count();
            v.l = try Layout.dense(src.l.dims());
            if (producer[k]) |p| {
                v.kind = .computed;
                if (nodes[p].op == .view) {
                    v.kind = .view;
                    v.root = values[nodes[p].in[0]].root;
                    // Node outputs are dense at origin 0; leaves may not be.
                    v.l = src.l;
                    v.l.origin -= tv[v.root].l.origin;
                }
            } else {
                if (!try src.l.contiguous()) return error.NotContiguous;
                if (src.constant) {
                    v.kind = .constant;
                    const c = try a.alloc(f32, v.count);
                    const held = src.t.?; // `seal` keeps constants
                    for (c, 0..) |*dst, j| dst.* = held.st.data[held.l.pos(j)];
                    v.data = c;
                } else v.kind = .leaf;
            }
        }

        // Forward, with fusion.
        var code: std.ArrayList(Instr) = .empty;
        const uses = try t.alloc(u32, tv.len);
        @memset(uses, 0);
        const consumer = try t.alloc(u32, tv.len);
        for (nodes, 0..) |n, j| {
            if (!live[n.out]) continue;
            const arity: usize = if (n.op.isBinary()) 2 else 1;
            for (n.in[0..arity]) |s| {
                uses[s] += 1;
                consumer[s] = @intCast(j);
            }
        }
        const done = try t.alloc(bool, nodes.len);
        @memset(done, false);
        var fused: usize = 0;
        // At the ReLU that ends a fused convolution: what to pull through it.
        const tail = try t.alloc(?ConvPool, nodes.len);
        @memset(tail, null);
        const folded = try t.alloc(bool, nodes.len);
        @memset(folded, false);
        for (nodes, 0..) |n, j| {
            if (!live[n.out] or n.op == .view or done[j]) continue;
            // The image may not need a gradient: that path is not fused.
            if (opts.fusion and n.op == .conv2d and !path[n.in[0]]) {
                if (matchConvPool(tape.policy, nodes, values, uses, consumer, n)) |m| {
                    if (producer[m.bias] == null or producer[m.bias].? < j) {
                        for ([_]u32{ n.out, nodes[m.add].out, nodes[m.pool].out }) |v| values[v].kind = .elided;
                        for ([_]u32{ m.add, m.pool, m.relu }) |k| done[k] = true;
                        const op = ConvPool{ .node = @intCast(j), .bias = m.bias, .out = nodes[m.relu].out };
                        tail[m.relu] = op;
                        for ([_]u32{ @intCast(j), m.add, m.pool }) |k| folded[k] = true;
                        try code.append(a, .{ .conv_pool = op });
                        fused += 1;
                        continue;
                    }
                }
            }
            if (opts.fusion and n.op == .binary and n.op.binary == .mul) {
                if (matchAddend(nodes, values, uses, consumer, n)) |m| {
                    // The addend must already exist where the mul runs.
                    if (producer[m.addend] == null or producer[m.addend].? < j) {
                        values[n.out].kind = .elided;
                        done[m.add] = true;
                        try code.append(a, .{ .mul_add = .{ .node = @intCast(j), .addend = m.addend, .out = nodes[m.add].out } });
                        fused += 1;
                        continue;
                    }
                }
            }
            if (opts.fusion and n.op == .matmul) {
                if (matchBias(nodes, values, uses, consumer, n)) |m| {
                    // The bias must already exist where the matmul runs.
                    const bias_ready = producer[m.bias] == null or producer[m.bias].? < j;
                    if (bias_ready) {
                        values[n.out].kind = .elided;
                        var out = nodes[m.add].out;
                        done[m.add] = true;
                        if (m.relu) |r| {
                            values[out].kind = .elided;
                            out = nodes[r].out;
                            done[r] = true;
                        }
                        try code.append(a, .{ .fused = .{ .node = @intCast(j), .bias = m.bias, .relu = m.relu != null, .out = out } });
                        fused += 1;
                        continue;
                    }
                }
            }
            try code.append(a, .{ .eval = @intCast(j) });
        }

        const forward = code.items.len;

        // Backward: descending node order is reverse topological.
        if (loss) |l| if (targets.len != 0) {
            const defined = try t.alloc(bool, tv.len);
            @memset(defined, false);
            try code.append(a, .{ .seed = l });
            defined[l] = true;
            i = nodes.len;
            while (i > 0) {
                i -= 1;
                const n = nodes[i];
                if (!active[n.out] or folded[i]) continue;
                if (tail[i]) |op| {
                    for ([_]u32{ nodes[op.node].in[1], op.bias }) |s| {
                        if (!path[s] or defined[s]) continue;
                        defined[s] = true;
                        try code.append(a, .{ .zero = s });
                    }
                    try code.append(a, .{ .conv_pool_pull = op });
                    continue;
                }
                const arity: usize = if (n.op.isBinary()) 2 else 1;
                for (n.in[0..arity]) |s| {
                    if (!path[s] or defined[s]) continue;
                    defined[s] = true;
                    try code.append(a, .{ .zero = s });
                }
                try code.append(a, .{ .pull = @intCast(i) });
            }
        };

        const lifetimes = try a.alloc(Lifetime, 2 * tv.len + nodes.len);
        const winners_at = try a.alloc(?usize, nodes.len);
        @memset(winners_at, null);
        var p = Program{
            .arena = arena,
            .policy = tape.policy,
            .recording = tape.recording,
            .loss = loss,
            .values = values,
            .nodes = nodes,
            .code = code.items,
            .forward = forward,
            .lifetimes = lifetimes,
            .winners_at = winners_at,
            .targets = targets,
            .workspace_len = 0,
            .scratch_at = 0,
            .peak_bytes = 0,
            .lower_bound_bytes = 0,
            .fused = fused,
        };
        try p.place(gpa, t, path); // allocates from `gpa` and `t`, never `arena`
        return p;
    }

    const Addend = struct { add: u32, addend: u32 };

    /// mul -> add, the product used exactly once and already the sum's shape.
    fn matchAddend(nodes: []const Node, values: []const Value, uses: []const u32, consumer: []const u32, mul: Node) ?Addend {
        const m = mul.out;
        if (uses[m] != 1 or values[m].output) return null;
        const add_i = consumer[m];
        const add = nodes[add_i];
        if (add.op != .binary or add.op.binary != .add) return null;
        if (!values[add.out].l.sameShape(values[m].l)) return null;
        return .{ .add = add_i, .addend = if (add.in[0] == m) add.in[1] else add.in[0] };
    }

    const Block = struct { add: u32, bias: u32, pool: u32, relu: u32 };

    /// conv2d -> add(channel bias) -> 2x2 max pool -> relu, with no other use
    /// of anything in between, on a shape the fused kernel covers. The filter
    /// and bias must be used only here, so gradients accumulate in one order.
    fn matchConvPool(policy: schema.NumericPolicy, nodes: []const Node, values: []const Value, uses: []const u32, consumer: []const u32, c: Node) ?Block {
        const single = struct {
            fn of(vs: []const Value, us: []const u32, v: u32) bool {
                return us[v] == 1 and !vs[v].output;
            }
        }.of;
        if (!single(values, uses, c.out) or uses[c.in[1]] != 1) return null;
        const add_i = consumer[c.out];
        const add = nodes[add_i];
        if (add.op != .binary or add.op.binary != .add or !single(values, uses, add.out)) return null;
        const bias = if (add.in[0] == c.out) add.in[1] else add.in[0];
        const b = values[bias].l;
        const raw = values[c.out].l;
        if (bias == c.out or bias == c.in[1] or uses[bias] != 1 or b.rank != 1 or b.d[0] != raw.d[3]) return null;
        if (!values[add.out].l.sameShape(raw)) return null;
        const pool_i = consumer[add.out];
        const pool = nodes[pool_i];
        if (pool.op != .pool2d or pool.op.pool2d.kind != .max or pool.op.pool2d.size != 2 or pool.op.pool2d.stride != 2) return null;
        if (!single(values, uses, pool.out)) return null;
        const relu_i = consumer[pool.out];
        const relu = nodes[relu_i];
        if (relu.op != .unary or relu.op.unary != .relu) return null;
        const shape = spatial.Conv.init(values[c.in[0]].l, values[c.in[1]].l, c.op.conv2d) catch return null;
        if (spatial.ConvPool.init(shape) == null) return null;
        // The eager tape would take the matrix route, with other rounding.
        if (policy == .fma_allowed and spatial.useMatrix(shape)) return null;
        return .{ .add = add_i, .bias = bias, .pool = pool_i, .relu = relu_i };
    }

    /// The kernel of the fused convolution at `op.node`.
    pub fn convPool(p: *const Program, op: ConvPool) !spatial.ConvPool {
        const node = p.nodes[op.node];
        const c = try spatial.Conv.init(p.values[node.in[0]].l, p.values[node.in[1]].l, node.op.conv2d);
        return spatial.ConvPool.init(c).?;
    }

    const Match = struct { add: u32, bias: u32, relu: ?u32 };

    /// matmul -> add(row) [-> relu], each intermediate used exactly once.
    fn matchBias(nodes: []const Node, values: []const Value, uses: []const u32, consumer: []const u32, mm: Node) ?Match {
        const m = mm.out;
        if (uses[m] != 1 or values[m].output) return null;
        const add_i = consumer[m];
        const add = nodes[add_i];
        if (add.op != .binary or add.op.binary != .add) return null;
        const bias = if (add.in[0] == m) add.in[1] else add.in[0];
        const out = values[add.out];
        const b = values[bias];
        if (bias == m or out.l.rank != 2 or !out.l.sameShape(values[m].l)) return null;
        const cols = out.l.d[1];
        const row = (b.l.rank == 1 and b.l.d[0] == cols) or (b.l.rank == 2 and b.l.d[0] == 1 and b.l.d[1] == cols);
        if (!row) return null;
        var match = Match{ .add = add_i, .bias = bias, .relu = null };
        if (uses[add.out] == 1 and !out.output) {
            const r = nodes[consumer[add.out]];
            if (r.op == .unary and r.op.unary == .relu) match.relu = consumer[add.out];
        }
        return match;
    }

    const Buffer = struct { value: u32, grad: bool, winners: bool = false };

    /// Derives every buffer's lifetime from the schedule, places them, checks
    /// the placement independently, and sizes the scratch region.
    fn place(p: *Program, gpa: A, t: A, path: []const bool) !void {
        const n = p.values.len;
        const primal = try t.alloc(?u32, n);
        const grad = try t.alloc(?u32, n);
        @memset(primal, null);
        @memset(grad, null);
        var items: std.ArrayList(memory.Interval) = .empty;
        var owners: std.ArrayList(Buffer) = .empty;

        const Life = struct {
            p: *Program,
            t: A,
            items: *std.ArrayList(memory.Interval),
            owners: *std.ArrayList(Buffer),
            primal: []?u32,
            grad: []?u32,
            step: u32 = 0,

            fn touch(s: *@This(), value: u32, is_grad: bool) !void {
                const k = if (is_grad) value else s.p.values[value].root;
                const v = s.p.values[k];
                if (!is_grad and v.kind != .computed) return; // ports, constants, elided
                const slot = if (is_grad) &s.grad[k] else &s.primal[k];
                if (slot.*) |at| {
                    s.items.items[at].end = @max(s.items.items[at].end, s.step + 1);
                    return;
                }
                slot.* = @intCast(s.items.items.len);
                const bytes = try std.math.mul(usize, v.count, @sizeOf(f32));
                try s.items.append(s.t, .{ .birth = s.step, .end = s.step + 1, .size = bytes, .alignment = alignment });
                try s.owners.append(s.t, .{ .value = k, .grad = is_grad });
            }
        };
        var life = Life{ .p = p, .t = t, .items = &items, .owners = &owners, .primal = primal, .grad = grad };
        // Winners are kept only for a convolution that is pulled through.
        const winners = try t.alloc(?u32, p.nodes.len);
        @memset(winners, null);
        const pulled = try t.alloc(bool, p.nodes.len);
        @memset(pulled, false);
        for (p.code) |instr| switch (instr) {
            .conv_pool_pull => |op| pulled[op.node] = true,
            else => {},
        };

        var scratch: usize = 0;
        for (p.code, 0..) |instr, step| {
            life.step = std.math.cast(u32, step) orelse return error.Overflow;
            switch (instr) {
                .eval => |j| {
                    const node = p.nodes[j];
                    try life.touch(node.in[0], false);
                    if (node.op.isBinary()) try life.touch(node.in[1], false);
                    try life.touch(node.out, false);
                },
                .fused => |f| {
                    const node = p.nodes[f.node];
                    try life.touch(node.in[0], false);
                    try life.touch(node.in[1], false);
                    try life.touch(f.bias, false);
                    try life.touch(f.out, false);
                },
                .mul_add => |f| {
                    const node = p.nodes[f.node];
                    try life.touch(node.in[0], false);
                    try life.touch(node.in[1], false);
                    try life.touch(f.addend, false);
                    try life.touch(f.out, false);
                },
                .conv_pool => |op| {
                    const node = p.nodes[op.node];
                    try life.touch(node.in[0], false);
                    try life.touch(node.in[1], false);
                    try life.touch(op.bias, false);
                    try life.touch(op.out, false);
                    if (pulled[op.node]) {
                        winners[op.node] = @intCast(items.items.len);
                        const bytes = (try p.convPool(op)).outputs();
                        try items.append(t, .{ .birth = life.step, .end = life.step + 1, .size = std.mem.alignForward(usize, bytes, @sizeOf(f32)), .alignment = alignment });
                        try owners.append(t, .{ .value = op.node, .grad = false, .winners = true });
                    }
                },
                .conv_pool_pull => |op| {
                    const node = p.nodes[op.node];
                    try life.touch(op.out, true);
                    for ([_]u32{ node.in[1], op.bias }) |v| if (path[v]) try life.touch(v, true);
                    try life.touch(node.in[0], false);
                    try life.touch(op.out, false);
                    items.items[winners[op.node].?].end = life.step + 1;
                },
                .zero => |k| try life.touch(k, true),
                .seed => |k| try life.touch(k, true),
                .pull => |j| {
                    const node = p.nodes[j];
                    const x = node.in[0];
                    const y = node.in[1];
                    const binary = node.op.isBinary();
                    const dx = path[x];
                    const dy = binary and path[y];
                    try life.touch(node.out, true);
                    if (dx) try life.touch(x, true);
                    if (dy) try life.touch(y, true);
                    const need = rules.reads(node.op, dx, dy);
                    if (need.x) try life.touch(x, false);
                    if (need.y) try life.touch(y, false);
                    if (need.out) try life.touch(node.out, false);
                },
            }
            scratch = @max(scratch, try p.scratchFor(instr, path));
        }
        // Results stay readable after the last instruction.
        const end = std.math.cast(u32, p.code.len + 1) orelse return error.Overflow;
        for (p.values, 0..) |v, k| {
            if (v.output) if (primal[v.root]) |at| {
                items.items[at].end = end;
            };
            if (v.target) if (grad[k]) |at| {
                items.items[at].end = end;
            };
        }

        var placement = try memory.plan(gpa, items.items, null);
        defer placement.deinit();
        try memory.verify(items.items, placement.offsets, placement.peak);
        p.lifetimes = p.lifetimes[0..items.items.len];
        for (p.lifetimes, owners.items, items.items) |*l, o, it| {
            l.* = .{ .value = o.value, .grad = o.grad, .winners = o.winners, .birth = it.birth, .end = it.end };
        }
        for (owners.items, placement.offsets) |o, at| {
            const elems = at / @sizeOf(f32);
            if (o.winners) p.winners_at[o.value] = elems else if (o.grad) p.values[o.value].grad_at = elems else p.values[o.value].primal_at = elems;
        }
        const step = alignment / @sizeOf(f32);
        p.peak_bytes = placement.peak;
        p.lower_bound_bytes = placement.lower_bound;
        p.scratch_at = std.mem.alignForward(usize, placement.peak / @sizeOf(f32), step);
        p.workspace_len = try std.math.add(usize, p.scratch_at, scratch);
    }

    /// Upper bound, in f32 elements, on the temporaries one instruction
    /// takes from scratch.
    fn scratchFor(p: *const Program, instr: Instr, path: []const bool) !usize {
        const slack = 16; // per allocation: alignment inside the scratch region
        const pack = gemm.Kernel.packedLen;
        switch (instr) {
            .eval, .pull => |j| {
                const node = p.nodes[j];
                const x = p.values[node.in[0]];
                const y = p.values[node.in[1]];
                if (node.op == .fake_quant or node.op == .pool2d) return x.count + slack;
                if (node.op == .batch_norm or node.op == .batch_moments) return x.count + slack;
                if (node.op == .softmax or node.op == .layer_norm) return x.count + slack;
                if (node.op == .scan) return x.count + y.count + 2 * slack;
                // Dense copies of strided operands.
                if (node.op == .conv2d) {
                    const copies = x.count + y.count + 2 * slack;
                    if (p.policy != .fma_allowed) return copies;
                    const c = try spatial.Conv.init(x.l, y.l, node.op.conv2d);
                    return if (spatial.useMatrix(c)) copies + try spatial.matrixScratch(c) else copies;
                }
                if (node.op != .matmul or p.policy != .fma_allowed) return 0;
                const m = x.l.d[0];
                const k = x.l.d[1];
                const n = y.l.d[1];
                const xs = m * k;
                const ys = k * n;
                if (instr == .eval) return xs + ys + try pack(k, n) + 3 * slack;
                var total: usize = 0;
                if (path[node.in[0]]) total += 2 * ys + try pack(n, k) + 3 * slack;
                if (path[node.in[1]]) total += 2 * xs + try pack(m, n) + 3 * slack;
                return total;
            },
            .fused => |f| {
                const x = p.values[p.nodes[f.node].in[0]];
                const y = p.values[p.nodes[f.node].in[1]];
                const k = x.l.d[1];
                const n = y.l.d[1];
                if (p.policy == .strict) return n + slack;
                return x.count + y.count + n + try pack(k, n) + 4 * slack;
            },
            .conv_pool, .conv_pool_pull => |op| {
                const node = p.nodes[op.node];
                const x = p.values[node.in[0]];
                const kernel = try p.convPool(op);
                // Dense copies of strided operands, then one image's tiles.
                const tile = x.count + kernel.tileLen() + 2 * slack;
                if (instr == .conv_pool) return tile + p.values[node.in[1]].count + p.values[op.bias].count + 2 * slack;
                return tile + kernel.gradLen() + slack;
            },
            .mul_add, .zero, .seed => return 0,
        }
    }
};
